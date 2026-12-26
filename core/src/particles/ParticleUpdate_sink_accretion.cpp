#include "ParticleUpdate_base.h"

#include "ForeachParticle.h"
#include "hyperbolic/policy/HyperbolicPolicy_Hydro.h"
#include "mpi/GhostCommunicator.h"
#include "passive_scalars/passive_scalar_type.h"
#include "user_data/ParticleAccessor.h"
#include "utils/units/Units.h"

namespace dyablo {

namespace {

using CellIndex = ForeachCell::CellIndex;
using ConsState = HyperbolicPolicy_ConsHydroState;
using pos_t = Kokkos::Array<real_t, 3>;
using FieldsAccessor = UserData::FieldAccessor_impl<DYNAMIC_FIELD_COUNT, passive_scalar_t>;
using G_units = decltype(Units::NEWTON_G());

/***
 * @brief The cell covering the slot at offset (di,dj,dk) from the sink's cell (invalid outside
 * the domain). The sink's cell is at level_max, so this cell is same-size or coarser.
 ***/
KOKKOS_INLINE_FUNCTION
CellIndex slot_cell( const CellIndex& iCell_sink, int di, int dj, int dk, const LightOctree& lmesh )
{
  const ForeachCell::SearchMode_neighbor search_neighbor( lmesh, ForeachCell::SearchMode_neighbor::ASSERT );
  return iCell_sink.getNeighbor( di, dj, dk, search_neighbor );
}

/***
 * @brief B-spline stencil (CIC/TSC/PCS)
 * order^3 slots of the sink's cell size (weights summing to 1).
 * u is the sink's offset from its cell center.
 ***/
struct SinkBSplineStencil
{
  int order;
  pos_t u;
  Kokkos::Array<int,3> first;

  KOKKOS_INLINE_FUNCTION
  SinkBSplineStencil( int order, const pos_t& u )
  : order(order), u(u)
  {
    for( int d=0; d<3; d++ )
      first[d] = ( order == 3 ) ? -1 : ( ( u[d] < 0 ) ? -1 : 0 ) - ( order == 4 ? 1 : 0 );
  }

  /// 1D weight of a slot <dist> cells from the sink
  KOKKOS_INLINE_FUNCTION
  real_t weight_1d( real_t dist ) const
  {
    const real_t a = FABS( dist );
    if( order == 2 )
      return ( a < 1 ) ? 1 - a : 0;
    if( order == 3 )
      return ( a < 0.5 ) ? 0.75 - a*a : ( ( a < 1.5 ) ? 0.5*(1.5-a)*(1.5-a) : 0 );
    return ( a < 1 ) ? ( 4 - 6*a*a + 3*a*a*a ) / 6 : ( ( a < 2 ) ? (2-a)*(2-a)*(2-a) / 6 : 0 );
  }

  /// apply(di, dj, dk, w) for every slot, w its weight
  template< typename Apply >
  KOKKOS_INLINE_FUNCTION
  void foreach_slot( const Apply& apply ) const
  {
    for( int k = first[IZ] ; k < first[IZ] + order ; k++ )
    for( int j = first[IY] ; j < first[IY] + order ; j++ )
    for( int i = first[IX] ; i < first[IX] + order ; i++ )
      apply( i, j, k, weight_1d( i - u[IX] ) * weight_1d( j - u[IY] ) * weight_1d( k - u[IZ] ) );
  }
};

/// The sink's cell and its stencil
struct SinkLocation
{
  CellIndex iCell;
  real_t dx;          //!< cell size = slot size
  SinkBSplineStencil stencil;
};

KOKKOS_INLINE_FUNCTION
SinkLocation locate_sink( const ForeachCell::CellMetaData& cells, const pos_t& pos, int order )
{
  const CellIndex iCell = cells.getCellFromPos( pos );
  const real_t dx = cells.getCellSize( iCell )[IX];
  const pos_t center = cells.getCellCenter( iCell );
  const pos_t u = { ( pos[IX] - center[IX] ) / dx,
                    ( pos[IY] - center[IY] ) / dx,
                    ( pos[IZ] - center[IZ] ) / dx };
  return { iCell, dx, SinkBSplineStencil( order, u ) };
}

/// Domain box, with periodic minimum image
struct SinkBox
{
  pos_t min;
  pos_t len;
  Kokkos::Array<bool,3> periodic;

  static SinkBox from_configMap( ConfigMap& configMap, const AMRmesh& pmesh )
  {
    const real_t xmin = configMap.getValue<real_t>("mesh", "xmin", 0.0);
    const real_t xmax = configMap.getValue<real_t>("mesh", "xmax", 1.0);
    const real_t ymin = configMap.getValue<real_t>("mesh", "ymin", 0.0);
    const real_t ymax = configMap.getValue<real_t>("mesh", "ymax", 1.0);
    const real_t zmin = configMap.getValue<real_t>("mesh", "zmin", 0.0);
    const real_t zmax = configMap.getValue<real_t>("mesh", "zmax", 1.0);
    return { { xmin, ymin, zmin },
             { xmax-xmin, ymax-ymin, zmax-zmin },
             { pmesh.getPeriodic(IX), pmesh.getPeriodic(IY), pmesh.getPeriodic(IZ) } };
  }

  /// a-b along <dir> (minimum image if periodic)
  KOKKOS_INLINE_FUNCTION
  real_t delta( real_t a, real_t b, int dir ) const
  {
    real_t d = a - b;
    if( periodic[dir] )
    {
      if( d >  0.5*len[dir] ) d -= len[dir];
      if( d < -0.5*len[dir] ) d += len[dir];
    }
    return d;
  }

  /// x wrapped into the box along <dir> (if periodic)
  KOKKOS_INLINE_FUNCTION
  real_t wrap( real_t x, int dir ) const
  {
    if( !periodic[dir] )
      return x;
    return fmod( ( x - min[dir] ) + len[dir], len[dir] ) + min[dir];
  }
};

} // anonymous namespace

/**
 * @brief Sink flux accretion (Bleuler & Teyssier 2014) until m_acc reaches m_target.
 *
 * Per growing sink, over its stencil of weights w:
 *   - Mdot  = -∑(div(rho*v - max(rho,smallr)*v_sink) * dx^3) * max(0, 1 + 0.1*ln(rho_gas/rho_J))
 *   - d_acc = Mdot*dt*w/dx^3 (*d/rho_gas if mass_weighting)
 *
 * NOTE: A sink coarser than level_max doesn't accrete until RefineCondition_sink refines its cell.
 */
class ParticleUpdate_sink_accretion : public ParticleUpdate {
public:
  ParticleUpdate_sink_accretion(
          ConfigMap& configMap,
          ForeachCell& foreach_cell,
          Timers& timers)
  : foreach_cell       ( foreach_cell ),
    foreach_particle   ( foreach_cell.get_amr_mesh(), configMap ),
    timers             ( timers ),
    sink_arr_name      ( configMap.getValue<std::string>("sink", "array_name", "sinks") ),
    n_jeans            ( configMap.getValue<real_t>("sink", "n_jeans", 4.0) ),
    m_target_physical  ( configMap.getValue_in_code_unit<Units::Mass>("sink", "m_target") ),
    b_spline_order     ( configMap.getValue<int>("sink", "b_spline_order", 4) ),
    mass_weighting     ( configMap.getValue<bool>("sink", "mass_weighting", true) ),
    smallr             ( configMap.getValue<real_t>("hydro", "smallr", 1e-10) ),
    gamma0             ( configMap.getValue<real_t>("hydro", "gamma0", 1.4) ),
    four_pi_G_physical ( configMap.getValue_in_code_unit<G_units>("gravity", "4_Pi_G", 1.0) ),
    passive_scalars    ( configMap.getValue<std::vector<std::string>>("run", "passive_scalars_names", {}) ),
    level_max          ( configMap.getValue<uint32_t>("amr", "level_max") ),
    box                ( SinkBox::from_configMap(configMap, foreach_cell.get_amr_mesh()) )
  {
    DYABLO_ASSERT_HOST_RELEASE( foreach_cell.getDim() == 3, "Sink particles are only implemented in 3D" );

    const std::string hydro_update = configMap.getValue<std::string>("hydro", "update", "HydroUpdate_euler");
    DYABLO_ASSERT_HOST_RELEASE( hydro_update.find("MHD") == std::string::npos && hydro_update.find("GLM") == std::string::npos,
      "Sink particles don't support MHD, but hydro/update is " << hydro_update );

    const Kokkos::Array<uint32_t, 3> bs = foreach_cell.blockSize();
    const real_t min_dx = box.len[IX] / ((1 << level_max) * bs[IX]);
    const real_t min_dy = box.len[IY] / ((1 << level_max) * bs[IY]);
    const real_t min_dz = box.len[IZ] / ((1 << level_max) * bs[IZ]);
    DYABLO_ASSERT_HOST_RELEASE( min_dx == min_dy && min_dx == min_dz,
      "Sink particles only support cubic cells, but dx/dy/dz at level_max are "
      << min_dx << "/" << min_dy << "/" << min_dz );

    DYABLO_ASSERT_HOST_RELEASE( n_jeans > 0, "sink/n_jeans must be positive" );
    DYABLO_ASSERT_HOST_RELEASE( b_spline_order >= 2 && b_spline_order <= 4,
      "sink/b_spline_order (" << b_spline_order << ") must be 2 (CIC), 3 (TSC) or 4 (PCS)" );
    DYABLO_ASSERT_HOST_RELEASE( (uint32_t)( b_spline_order / 2 + 1 ) <= std::min( { bs[IX], bs[IY], bs[IZ] } ),
      "sink/b_spline_order (" << b_spline_order << ") needs an AMR block size of at least " << b_spline_order / 2 + 1 );
  }

  void update(UserData& U, ScalarSimulationData& scalar_data)
  {
    timers.get("ParticleUpdate_sink_accretion").start();

    // Lx,Ly,Lz : accreted angular momentum, dm_acc : mass accreted this step
    if( !U.has_ParticleArray( sink_arr_name ) )
      U.new_ParticleArray( sink_arr_name, 0 );
    for( const char* attr : { "mass", "m_acc", "vx", "vy", "vz", "Lx", "Ly", "Lz", "id", "birth_time", "dm_acc" } )
      if( !U.has_ParticleAttribute( sink_arr_name, attr ) )
        U.new_ParticleAttribute( sink_arr_name, attr );

    // exit if no sinks in domain
    const int n_loc = U.getParticleArray( sink_arr_name ).getNumParticles();
    const MpiComm comm = foreach_cell.get_amr_mesh().getMpiComm();
    int n_glob = 0;
    comm.MPI_Allreduce( &n_loc, &n_glob, 1, MpiComm::MPI_Op_t::SUM );
    if( n_glob == 0 ) {
      timers.get("ParticleUpdate_sink_accretion").stop();
      return;
    }

    const real_t aexp = scalar_data.hasValue<real_t>("aexp") ? scalar_data.get<real_t>("aexp") : 1;
    const real_t m_target = Units::physical_to_supercomoving<Units::Mass>( m_target_physical, aexp );
    const real_t G = Units::physical_to_supercomoving<G_units>( four_pi_G_physical, aexp ) / ( 4 * M_PI );
    const real_t dt = scalar_data.get<real_t>("dt");
    const int order = b_spline_order;

    const real_t smallr = this->smallr;
    const real_t gamma0 = this->gamma0;
    const real_t n_jeans = this->n_jeans;
    const uint32_t level_max = this->level_max;
    const bool mass_weighting = this->mass_weighting;

    // Before taking any accessor : new_fields() can reallocate the field array
    enum VarIndex_acc{ IREQ, IFAC };
    U.new_fields( {"sink_acc_request", "sink_acc_factor"} );   // zero-initialized incl. ghosts
    auto Uacc = U.getAccessor( { {"sink_acc_request", IREQ}, {"sink_acc_factor", IFAC} } );

    const UserData::FieldAccessor Uin = U.getAccessor( ConsState::getFieldsInfo() );

    FieldsAccessor Upassive;
    if( passive_scalars.empty() ) {
      Upassive = {};
    }
    else {
      std::vector<UserData::FieldAccessor_FieldInfo> fields_info;
      for( size_t i=0; i<passive_scalars.size(); i++ )
        fields_info.push_back( {passive_scalars[i], (VarIndex)i} );
      Upassive = U.getAccessor<passive_scalar_t, DYNAMIC_FIELD_COUNT>( fields_info );
    }

    // Comm the ghosts : order/2 for the stencil, +1 for its divergence
    GhostCommunicator ghost_comm( foreach_cell.get_amr_mesh(), U.getShape(), order / 2 + 1 );
    ghost_comm.exchange_ghosts( Uin );

    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

    Kokkos::View<real_t*> macc_dt_view( "sink_macc_dt", n_loc );
    Kokkos::View<real_t*> rho_gas_view( "sink_rho_gas", n_loc );

    // P1
    // ---------------------------------------------------------------
    // growing sinks compute Mdot and add their requests
    int n_coarse = 0;
    if( n_loc > 0 ) {
      enum VarIndex_particle{ IM_ACC, IVX, IVY, IVZ };
      auto Ppos = U.getParticleArray( sink_arr_name );
      auto Pdata = U.getParticleAccessor( sink_arr_name,
        { {"m_acc",IM_ACC}, {"vx",IVX}, {"vy",IVY}, {"vz",IVZ} } );

      foreach_particle.reduce_particle( "sink_accretion_request", Ppos,
        KOKKOS_LAMBDA( const ForeachParticle::ParticleIndex& iPart, int& coarse_count )
      {
        const real_t m_acc = Pdata.at(iPart, IM_ACC);
        macc_dt_view(iPart) = 0;
        // Same test as sink_formation and RefineCondition_sink
        if( !(m_acc < ( 1 - 1e-6 ) * m_target) )
          return;

        const LightOctree& lmesh = cells.getLightOctree();
        const pos_t part_pos = { Ppos.pos(iPart, IX), Ppos.pos(iPart, IY), Ppos.pos(iPart, IZ) };
        const SinkLocation loc = locate_sink( cells, part_pos, order );

        // A coarser sink waits to be refined : its stencil would reach finer cells past the ghosts
        if( lmesh.getLevel( loc.iCell.iOct() ) < level_max ) {
          coarse_count++;
          return;
        }

        const real_t Vc = loc.dx * loc.dx * loc.dx;
        const real_t v_sink[3] = { Pdata.at(iPart, IVX), Pdata.at(iPart, IVY), Pdata.at(iPart, IVZ) };

        // Mass flux along d relative to the sink; false outside the domain
        auto slot_flux = [&]( int di, int dj, int dk, int d, real_t& F )
        {
          const CellIndex iT = slot_cell( loc.iCell, di, dj, dk, lmesh );
          if( !iT.is_valid() )
            return false;
          F = Uin.at( iT, ConsState::VarIndex::Irho_vx + d )
              - FMAX( Uin.at( iT, ConsState::VarIndex::Irho ), smallr ) * v_sink[d];
          return true;
        };

        real_t rho_gas = 0, div_sum = 0;
        loc.stencil.foreach_slot( [&]( int di, int dj, int dk, real_t w )
        {
          const CellIndex iT = slot_cell( loc.iCell, di, dj, dk, lmesh );
          if( !iT.is_valid() )
            return;
          rho_gas += w * FMAX( Uin.at( iT, ConsState::VarIndex::Irho ), smallr );
          for( int d = 0 ; d < 3 ; d++ )
          {
            const int ox = (d == IX), oy = (d == IY), oz = (d == IZ);
            real_t F_right, F_left;
            if( slot_flux( di+ox, dj+oy, dk+oz, d, F_right ) && slot_flux( di-ox, dj-oy, dk-oz, d, F_left ) )
              div_sum += ( F_right - F_left ) / ( 2 * loc.dx );
          }
        });

        // Jeans 👖 length (squared) of the sink's cell
        const real_t rho      = Uin.at( loc.iCell, ConsState::VarIndex::Irho );
        const real_t mx       = Uin.at( loc.iCell, ConsState::VarIndex::Irho_vx );
        const real_t my       = Uin.at( loc.iCell, ConsState::VarIndex::Irho_vy );
        const real_t mz       = Uin.at( loc.iCell, ConsState::VarIndex::Irho_vz );
        const real_t e_th     = Uin.at( loc.iCell, ConsState::VarIndex::Ie_tot ) - 0.5 * ( mx*mx + my*my + mz*mz ) / rho;
        const real_t sink_cs2 = gamma0 * ( gamma0 - 1 ) * e_th / rho;
        const real_t rho_J = FMAX( M_PI * sink_cs2 / ( G * n_jeans*n_jeans * loc.dx*loc.dx ), smallr );

        real_t Mdot = -div_sum * Vc;
        Mdot *= FMAX( 1 + 0.1 * log( rho_gas / rho_J ), 0 );
        Mdot  = FMIN( Mdot, 0.75 * rho_gas * Vc * Kokkos::pow( order, 3 ) / dt );
        const real_t macc_dt = FMIN( Mdot * dt, m_target - m_acc );

        macc_dt_view(iPart) = macc_dt;
        rho_gas_view(iPart) = rho_gas;

        loc.stencil.foreach_slot( [&]( int di, int dj, int dk, real_t w )
        {
          const CellIndex iT = slot_cell( loc.iCell, di, dj, dk, lmesh );
          if( !iT.is_valid() )
            return;

          // Gas density the sink takes from this cell
          const real_t d_cell = FMAX( Uin.at( iT, ConsState::VarIndex::Irho ), smallr );
          real_t d_acc = macc_dt * w / Vc;
          if( mass_weighting )
            d_acc *= d_cell / rho_gas;
          d_acc = FMIN( FMAX( d_acc, 0 ), 0.75 * d_cell );

          if( d_acc > 0 )
            Kokkos::atomic_add( &Uacc.at( iT, IREQ ), d_acc * Vc );
        });
      }, n_coarse);
    }
    int n_coarse_glob = 0;
    comm.MPI_Allreduce( &n_coarse, &n_coarse_glob, 1, MpiComm::MPI_Op_t::SUM );
    // if( n_coarse_glob > 0 && comm.MPI_Comm_rank() == 0 )
    //   std::cout << "WARNING : " << n_coarse_glob << " growing sink(s) sit in cells coarser than level_max"
    //                " and don't accrete until refined (add RefineCondition_sink to [amr] markers_kernel)" << std::endl;

    // P2
    // ---------------------------------------------------------------
    // owners sum the requests and cap them at 0.75 of the cell's gas
    ghost_comm.reduce_ghosts( Uacc );
    foreach_cell.foreach_cell( "sink_accretion_limit", U.getShape(),
      CELL_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      const real_t req = Uacc.at( iCell, IREQ );
      if( req <= 0 ) return;
      const pos_t cell_size = cells.getCellSize( iCell );
      const real_t Vcell = cell_size[IX]*cell_size[IY]*cell_size[IZ];
      const real_t m_avail = 0.75 * Uin.at( iCell, ConsState::VarIndex::Irho ) * Vcell;
      Uacc.at( iCell, IFAC ) = FMIN( 1., m_avail / req );
    });

    // Need to exchange ghosts again
    ghost_comm.exchange_ghosts( Uacc );

    // P3
    // ---------------------------------------------------------------
    // sinks gain their settled share (Uin is still pre-removal)
    if( n_loc > 0 ) {
      enum VarIndex_particle{ IM_ACC, IVX, IVY, IVZ, ILX, ILY, ILZ, IDM_ACC };
      auto Ppos = U.getParticleArray( sink_arr_name );
      auto Pdata = U.getParticleAccessor( sink_arr_name,
        { {"m_acc",IM_ACC}, {"vx",IVX}, {"vy",IVY}, {"vz",IVZ},
          {"Lx",ILX}, {"Ly",ILY}, {"Lz",ILZ}, {"dm_acc",IDM_ACC} } );

      const SinkBox box = this->box;

      foreach_particle.foreach_particle( "sink_accretion_gain", Ppos,
        KOKKOS_LAMBDA( const ForeachParticle::ParticleIndex& iPart )
      {
        Pdata.at(iPart, IDM_ACC) = 0;
        const real_t macc_dt = macc_dt_view(iPart);
        if( macc_dt <= 0 )
          return;

        const LightOctree& lmesh = cells.getLightOctree();
        const pos_t part_pos = { Ppos.pos(iPart, IX), Ppos.pos(iPart, IY), Ppos.pos(iPart, IZ) };
        const SinkLocation loc = locate_sink( cells, part_pos, order );
        const real_t Vc = loc.dx * loc.dx * loc.dx;
        const real_t rho_gas = rho_gas_view(iPart);
        const real_t v_sink[3] = { Pdata.at(iPart, IVX), Pdata.at(iPart, IVY), Pdata.at(iPart, IVZ) };

        // Accreted mass and its moments relative to the sink
        // dX = ∑m*r | dP = ∑m*u | dL = ∑m*(r x u)
        real_t dM = 0, dX[3] = {0,0,0}, dP[3] = {0,0,0}, dL[3] = {0,0,0};
        loc.stencil.foreach_slot( [&]( int di, int dj, int dk, real_t w )
        {
          const CellIndex iT = slot_cell( loc.iCell, di, dj, dk, lmesh );
          if( !iT.is_valid() )
            return;

          const real_t rho_t = Uin.at( iT, ConsState::VarIndex::Irho );

          // Same d_acc as the request in P1
          const real_t d_cell = FMAX( rho_t, smallr );
          real_t d_acc = macc_dt * w / Vc;
          if( mass_weighting )
            d_acc *= d_cell / rho_gas;
          d_acc = FMIN( FMAX( d_acc, 0 ), 0.75 * d_cell );

          const real_t m = d_acc * Vc * Uacc.at( iT, IFAC );
          if( m <= 0 ) return;

          const auto tpos = cells.getCellCenter( iT );
          real_t r[3], u[3];
          for( int d = 0 ; d < 3 ; d++ )
          {
            r[d] = box.delta( tpos[d], part_pos[d], d );
            u[d] = Uin.at( iT, ConsState::VarIndex::Irho_vx + d ) / rho_t - v_sink[d];
            dX[d] += m * r[d];
            dP[d] += m * u[d];
          }
          dM += m;
          dL[IX] += m * ( r[IY]*u[IZ] - r[IZ]*u[IY] );
          dL[IY] += m * ( r[IZ]*u[IX] - r[IX]*u[IZ] );
          dL[IZ] += m * ( r[IX]*u[IY] - r[IY]*u[IX] );
        });
        if( dM <= 0 )
          return;

        // Merge at the center of mass dX/M_new
        // the angular momentum about it is dL - dX*dP/M_new
        const real_t M_new = Pdata.at(iPart, IM_ACC) + dM;
        Pdata.at(iPart, IM_ACC) = M_new;
        Pdata.at(iPart, IDM_ACC) = dM;
        for( int d = 0 ; d < 3 ; d++ )
        {
          Pdata.at(iPart, IVX + d) = v_sink[d] + dP[d] / M_new;
          Ppos.pos(iPart, (ComponentIndex3D)d) = box.wrap( part_pos[d] + dX[d] / M_new, d );
        }
        Pdata.at(iPart, ILX) += dL[IX] - ( dX[IY]*dP[IZ] - dX[IZ]*dP[IY] ) / M_new;
        Pdata.at(iPart, ILY) += dL[IY] - ( dX[IZ]*dP[IX] - dX[IX]*dP[IZ] ) / M_new;
        Pdata.at(iPart, ILZ) += dL[IZ] - ( dX[IX]*dP[IY] - dX[IY]*dP[IX] ) / M_new;
      });
    }

    // P4
    // ---------------------------------------------------------------
    // cells need to remove *exactly* what the sinks gained
    foreach_cell.foreach_cell( "sink_accretion_remove", U.getShape(),
      CELL_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      const real_t m_rem = Uacc.at( iCell, IFAC ) * Uacc.at( iCell, IREQ );
      if( m_rem <= 0 ) return;
      const pos_t cell_size = cells.getCellSize( iCell );
      const real_t Vcell = cell_size[IX]*cell_size[IY]*cell_size[IZ];
      const real_t rho = Uin.at( iCell, ConsState::VarIndex::Irho );

      // Remove the gas at its local state
      const real_t factor = 1 - m_rem / ( rho * Vcell );
      for( int ivar = 0 ; ivar < Uin.nbFields() ; ivar++ )
        Uin.at_ivar( iCell, ivar ) *= factor;
      for( int ivar = 0 ; ivar < Upassive.nbFields() ; ivar++ )
        Upassive.at_ivar( iCell, ivar ) *= factor;
    });

    U.delete_field( "sink_acc_request" );
    U.delete_field( "sink_acc_factor" );

    // The center-of-mass shift can move a sink to another rank
    U.distributeParticles( sink_arr_name );

    timers.get("ParticleUpdate_sink_accretion").stop();
  }

private:
  ForeachCell& foreach_cell;
  ForeachParticle foreach_particle;
  Timers& timers;

  std::string sink_arr_name;
  real_t n_jeans;
  real_t m_target_physical;
  int b_spline_order;
  bool mass_weighting;
  real_t smallr;
  real_t gamma0;
  real_t four_pi_G_physical;
  std::vector<std::string> passive_scalars;
  uint32_t level_max;
  SinkBox box;
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::ParticleUpdateFactory,
                  dyablo::ParticleUpdate_sink_accretion,
                  "ParticleUpdate_sink_accretion")
