#include "HyperbolicPolicy_base.h"

#include "enums.h"
#include "utils/misc/dyablo_tuple.h"
#include "states/State_Ops.h"
#include "passive_scalars/passive_scalar_type.h"

#pragma once

namespace dyablo {

template< typename State_t, int N_passive_scalars >
struct HyperbolicPolicy_State_passive_scalar : public State_t
{
  constexpr static int max_scalars = N_passive_scalars;

  real_t rho_scalar[max_scalars];
};

template< typename State_t, int N_passive_scalars >
struct State_traits< HyperbolicPolicy_State_passive_scalar<State_t, N_passive_scalars> >
{
  static constexpr bool is_state = true;
  static constexpr int nvars = State_traits<State_t>::nvars + N_passive_scalars;
  static constexpr int nfields = State_traits<State_t>::nfields + 1;
};

template< State State_t, int N_passive_scalars >
KOKKOS_INLINE_FUNCTION
auto as_dyablo_tuple( HyperbolicPolicy_State_passive_scalar<State_t, N_passive_scalars>& s )
{
  auto base_tuple = as_dyablo_tuple( static_cast<State_t&>(s) );
  auto scalars_tuple = dyablo_tuple_tie(s.rho_scalar);
  return dyablo_tuple_cat( base_tuple, scalars_tuple );
}

template< typename State_t, int N_passive_scalars >
struct State_traits< const HyperbolicPolicy_State_passive_scalar<State_t, N_passive_scalars> >
{
  static constexpr bool is_state = true;
  static constexpr int nvars = State_traits<State_t>::nvars + N_passive_scalars;
  static constexpr int nfields = State_traits<State_t>::nfields + 1;
};

template< State State_t, int N_passive_scalars >
KOKKOS_INLINE_FUNCTION
auto as_dyablo_tuple( const HyperbolicPolicy_State_passive_scalar<State_t, N_passive_scalars>& s )
{
  auto base_tuple = as_dyablo_tuple( static_cast<const State_t&>(s) );
  auto scalars_tuple = dyablo_tuple_tie(s.rho_scalar);
  return dyablo_tuple_cat( base_tuple, scalars_tuple );
}

template<typename Policy_t>
struct Policy_has_riemann_solver_ustar : protected Policy_t
{
  auto riemann_solver( typename Policy_t::PrimState& q, ComponentIndex3D dir, real_t& ustar )
  {
    return Policy_t::riemann_solver(q, q, dir, ustar);
  }
};

template<typename Policy_t>
concept PassiveScalar_policy = 
requires (const Policy_t& p, const typename Policy_t::PrimState& q, ComponentIndex3D dir, real_t& ustar) 
{
  // riemann solver must allow to extract ustar
  // -> p.riemann_solver(qL, qR, dir, ustar);
  typename Policy_has_riemann_solver_ustar<Policy_t>;  
};

template< PassiveScalar_policy BasePolicy, int N_passive_scalars >
class HyperbolicPolicy_passive_scalars_impl 
  : protected BasePolicy
{
private:
  using CellIndex = BasePolicy::CellIndex;

protected:
  std::vector<std::string> passive_scalars_list;
  int nscalars;
  using BasePrimState = BasePolicy::PrimState;
  using BaseConsState = BasePolicy::ConsState;
  using CellMetaData = ForeachCell::CellMetaData;
public:
  using PrimState = HyperbolicPolicy_State_passive_scalar<BasePrimState, N_passive_scalars>;
  using ConsState = HyperbolicPolicy_State_passive_scalar<BaseConsState, N_passive_scalars>;

  /// Accessor to the fields of BasePolicy, with the passive scalars which have another type
  struct FieldAccessor : public UserData::FieldAccessor
  {
    UserData::FieldAccessor_t<passive_scalar_t> scalars;
  };

  struct Params 
  {
    BasePolicy::Params hydro_params;
    std::vector<std::string> passive_scalars_list;
  };

  static Params getParams( ConfigMap& configMap )
  {
    return Params{
      .hydro_params = BasePolicy::getParams(configMap),
      .passive_scalars_list = configMap.getValue<std::vector<std::string>>("run", "passive_scalars_names"),
    };
  }

  HyperbolicPolicy_passive_scalars_impl( const Params& params, const ScalarSimulationData& scalar_data )
  : BasePolicy(params.hydro_params, scalar_data),
    passive_scalars_list( params.passive_scalars_list ),
    nscalars(params.passive_scalars_list.size())
    {
    DYABLO_ASSERT_HOST_RELEASE(
       nscalars <= N_passive_scalars, 
       "Number of passive scalars in run/passive_scalars_names (" << nscalars << ") does is bigger than N_passive_scalars (" << N_passive_scalars << ")"
    ); 
  }

  FieldAccessor getUin( UserData& U ) const
  {
    std::vector<UserData::FieldAccessor::FieldInfo> fieldinfo;
    int nvars = State_traits<BaseConsState>::nvars;
    for ( int i=0; i<this->passive_scalars_list.size(); i++ ) 
    {
      const std::string name = this->passive_scalars_list[i];
      fieldinfo.push_back({name, nvars + i});
    }
    return { BasePolicy::getUin(U), U.getAccessor<passive_scalar_t>( fieldinfo ) };
  }

  FieldAccessor getUout( UserData& U ) const
  {
    std::vector<UserData::FieldAccessor::FieldInfo> fieldinfo;
    int nvars = State_traits<BaseConsState>::nvars;
    for ( int i=0; i<this->passive_scalars_list.size(); i++ ) 
    {
      const std::string name = this->passive_scalars_list[i];
      fieldinfo.push_back({name, nvars + i});
    }
    for (auto &v: fieldinfo)
      v.name += "_next";
    return { BasePolicy::getUout(U), U.getAccessor<passive_scalar_t>( fieldinfo ) };
  }

  template < typename Array_t >
  KOKKOS_INLINE_FUNCTION
  ConsState getConsState( const Array_t& U, const CellIndex& iCell ) const
  {
    ConsState u = {BasePolicy::getConsState( U, iCell )};
    constexpr int scalar0_ivar = State_traits<BaseConsState>::nvars;
    for (int i=0; i < N_passive_scalars; ++i)
      if( i<nscalars )
        u.rho_scalar[i] = U.scalars.at(iCell, scalar0_ivar + i);
    return u;
  }

  template < typename Array_t >
  KOKKOS_INLINE_FUNCTION
  void setConsState( const Array_t& U, const CellIndex& iCell, const ConsState& u ) const
  {
    BasePolicy::setConsState( U, iCell, u );
    constexpr int scalar0_ivar = State_traits<BaseConsState>::nvars;
    for (int i=0; i < N_passive_scalars; ++i)
      if( i<nscalars )
        U.scalars.at(iCell, scalar0_ivar + i) = u.rho_scalar[i];
  }

  template < typename Array_t >
  KOKKOS_INLINE_FUNCTION
  void atomic_addConsState( const Array_t& U, const CellIndex& iCell, const ConsState& u ) const
  {
    BasePolicy::atomic_addConsState( U, iCell, u );
    constexpr int scalar0_ivar = State_traits<BaseConsState>::nvars;
    for (int i=0; i < N_passive_scalars; ++i)
      if( i<nscalars )
        Kokkos::atomic_add(&U.scalars.at(iCell, scalar0_ivar + i), u.rho_scalar[i]);
  }

  template < typename Array_t >
  KOKKOS_INLINE_FUNCTION
  PrimState getPrimState( const Array_t& Q, const CellIndex& iCell ) const
  {
    PrimState q = { BasePolicy::getPrimState(Q, iCell) };
    constexpr int scalar0_ivar = State_traits<BasePrimState>::nvars;
    for (int i=0; i < N_passive_scalars; ++i)
      if( i<nscalars )
        q.rho_scalar[i] = Q.at(iCell, scalar0_ivar + i);
    return q;
  }

  template < typename Array_t >
  KOKKOS_INLINE_FUNCTION
  void setPrimState( const Array_t& Q, const CellIndex& iCell, const PrimState& q ) const
  {
    BasePolicy::setPrimState( Q, iCell, q );
    constexpr int scalar0_ivar = State_traits<BasePrimState>::nvars;
    for (int i=0; i < N_passive_scalars; ++i)
      if( i<nscalars )
        Q.at(iCell, scalar0_ivar + i) = q.rho_scalar[i];
  }

  KOKKOS_INLINE_FUNCTION
  PrimState consToPrim( const ConsState& U ) const
  {
    PrimState Q = { BasePolicy::consToPrim( U ) };
    for (int i=0; i < N_passive_scalars; ++i)
      if( i<nscalars )
        Q.rho_scalar[i] = U.rho_scalar[i] / U.rho;
    return Q;
  }

  KOKKOS_INLINE_FUNCTION
  ConsState primToCons( const PrimState& Q ) const
  {
    ConsState U = {BasePolicy::primToCons( Q )};
    for (int i=0; i < N_passive_scalars; ++i)
      if( i<nscalars )
        U.rho_scalar[i] = Q.rho_scalar[i] * U.rho;
    return U;
  }

  KOKKOS_INLINE_FUNCTION
  ConsState riemann_solver( PrimState qL, PrimState qR, ComponentIndex3D dir ) const
  {
    real_t ustar = 0;
    ConsState flux = {BasePolicy::riemann_solver(qL, qR, dir, ustar)};
    auto &qref = (ustar > 0 ? qL : qR);
    for (int i=0; i < N_passive_scalars; ++i)
      if( i<nscalars )
        flux.rho_scalar[i] = flux.rho * qref.rho_scalar[i];
    return flux;
  }

  KOKKOS_INLINE_FUNCTION
  PrimState compute_slope( PrimState qL, PrimState qC, PrimState qR, real_t dL, real_t dR) const
  {
    PrimState slope = {BasePolicy::compute_slope(qL,qC,qR,dL,dR)}; // Slopes are set to 0 for passive scalars since they are not needed
    return slope;
  }

  template < typename Array_t, typename Policy_t>
  KOKKOS_INLINE_FUNCTION
  ConsState getBoundaryValue( const Policy_t      &policy, 
                              const Array_t       &U, 
                              const CellIndex     &iCell_boundary, 
                              const CellMetaData  &metadata) const 
  {
    ConsState boundary_value = {BasePolicy::getBoundaryValue(static_cast<const BasePolicy&>(policy.get_impl()), U, iCell_boundary, metadata)};
    // passive scalars are never accessed out of domain
    return boundary_value;
  }

  template < typename Array_t, typename Policy_t>
  KOKKOS_INLINE_FUNCTION
  ConsState getBoundaryFlux(  const Policy_t      &policy, 
                              const Array_t       &U, 
                              const CellIndex     &iCell_boundary, 
                              const PrimState     &q_in_reconstructed,
                              const CellMetaData  &metadata) const 
  {
    ConsState boundary_flux = {BasePolicy::getBoundaryFlux(static_cast<const BasePolicy&>(policy.get_impl()), U, iCell_boundary, q_in_reconstructed, metadata)};
    for (int i=0; i < N_passive_scalars; ++i)
      if( i<nscalars )
        boundary_flux.rho_scalar[i] = q_in_reconstructed.rho_scalar[i] * boundary_flux.rho;
    return boundary_flux;
  }

  using BasePolicy::has_postProcess;
  KOKKOS_INLINE_FUNCTION
  ConsState postProcess( const ConsState &u ) const
  {
    if constexpr (has_postProcess())
    {
      ConsState res = {BasePolicy::postProcess(u)};
      for (int i=0; i < N_passive_scalars; ++i)
      if( i<nscalars )
        res.rho_scalar[i] = u.rho_scalar[i];
      return res;
    }
    else 
      return u;
  }
  using BasePolicy::printWarnings;
};

} // namespace dyablo