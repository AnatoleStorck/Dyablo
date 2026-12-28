#include "hyperbolic/HyperbolicUpdate_base.h"
#include "foreach_cell/ForeachCell_utils.h"
#include "misc/Dyablo_assert.h"
#include "mpi/GhostCommunicator_partial_blocks.h"

#include "policy/HyperbolicPolicy_Hydro.h"
#include "policy/HyperbolicPolicy_GLMMHD.h"
#include "passive_scalars/passive_scalar_type.h"
#include "real_type.h"
#include "utils/misc/CellRandom.h"

namespace dyablo {


/**
 * @brief Updating passive scalars using the Hydro/MHD policy
 *
 * The scalars are stored in single precision, and rounded without bias (see stochastic_round())
 */
template <typename Policy>
class HyperbolicUpdate_passive_scalars : public HyperbolicUpdate {
private:
  ForeachCell& foreach_cell;
  Timers& timers;  
  int ndim;

  std::vector<std::string> passive_scalars_list;
  int n_passive_scalars;

public:
  HyperbolicUpdate_passive_scalars(
          ConfigMap& configMap,
          ForeachCell& foreach_cell,
          Timers& timers) 
  : foreach_cell(foreach_cell),
    timers(timers),
    ndim(configMap.getValue<int>("mesh", "ndim", 3))
  {
    passive_scalars_list = configMap.getValue<std::vector<std::string>>("run", "passive_scalars_names");
    n_passive_scalars = passive_scalars_list.size();
  }

  void update( UserData& U, ScalarSimulationData& scalar_data)
  {
    using FieldAccessor = UserData::FieldAccessor;
    using CellIndex = ForeachCell::CellIndex;

    auto cellmetadata = foreach_cell.getCellMetaData();

    int ndim = this->ndim;
    int n_passive_scalars = this->n_passive_scalars;

    enum FluxVarIndex : int {
      Irho,
      IFlux_UL,
      IFlux_UR,
      IFlux_VL,
      IFlux_VR,
      IFlux_WL,
      IFlux_WR
    };
   
    DYABLO_ASSERT_HOST_RELEASE(U.has_field("Flux_uL"), "Rho fluxes not present in user data : did you activate hydro/store_rho_fluxes and use a compatible hydro solver?");

    std::vector<FieldAccessor::FieldInfo> UFlux_fields {
      {{"rho", Irho},
       {"Flux_uL", IFlux_UL},
       {"Flux_uR", IFlux_UR},
       {"Flux_vL", IFlux_VL},
       {"Flux_vR", IFlux_VR}}
    };
    std::set<std::string> field_names{"Flux_uL", "Flux_uR", "Flux_vL", "Flux_vR"};
  
    if (ndim == 3) {
      field_names.insert({"Flux_wL", "Flux_wR"});
      UFlux_fields.push_back({"Flux_wL", IFlux_WL});
      UFlux_fields.push_back({"Flux_wR", IFlux_WR});
    }      

    auto Uflux = U.getAccessor(UFlux_fields);

    timers.get("HyperbolicUpdate_passive_scalars").start(); 

    std::vector<FieldAccessor::FieldInfo> Uin_ps_fields;
    std::vector<FieldAccessor::FieldInfo> Uout_ps_fields;
    for (int i=0; i < n_passive_scalars; ++i) {
      std::string field_name = passive_scalars_list[i];
      Uin_ps_fields.push_back({field_name, i});
      Uout_ps_fields.push_back({field_name+"_next", i});
    }

    auto Uin_ps = U.getAccessor<passive_scalar_t, DYNAMIC_FIELD_COUNT>( Uin_ps_fields );
    auto Uout_ps = U.getAccessor<passive_scalar_t, DYNAMIC_FIELD_COUNT>( Uout_ps_fields );

    real_t dt = scalar_data.get<real_t>("dt");

    // Setting the output to 0 to accumulate fluxes : the scalars are added at the end, to round them only once
    foreach_cell.foreach_cell( "HydroUpdate_passive_scalars::init",
      Uout_ps.getShape(),
      KOKKOS_LAMBDA(const CellIndex &iCell) 
    {
      for (int i=0; i < n_passive_scalars; ++i)
        Uout_ps.at(iCell, i) = 0.0;
    });

    // Setting the ghosts to 0 to accumulate fluxes
    foreach_cell.foreach_ghost_cell( "HydroUpdate_passive_scalars::init_ghosts",
      Uout_ps.getShape(),
      KOKKOS_LAMBDA(const CellIndex &iCell) 
    {
      for (int i=0; i < n_passive_scalars; ++i)
        Uout_ps.at(iCell, i) = 0.0;
    });

    foreach_cell.foreach_cell( "HydroUpdate_passive_scalars::update", 
        Uin_ps.getShape(), 
        KOKKOS_LAMBDA(const CellIndex& iCell)
    {
      auto size = cellmetadata.getCellSize(iCell);

      auto process_dir = [&](const CellIndex &iCell, ComponentIndex3D dir)
      {
        using StatusFilter_iCell_up = CellIndex::StatusFilter<
              CellIndex::Status::BIGGER, 
              CellIndex::Status::LOCAL_TO_BLOCK, 
              CellIndex::Status::SAME_SIZE 
            >;
        ForeachCell::SearchMode_neighbor search_neighbor( cellmetadata.getLightOctree(), ForeachCell::SearchMode_neighbor::ORIGIN);

        real_t size_C = size[dir];
        real_t dim_fac = (ndim == 2 ? 0.5 : 0.25);
        FluxVarIndex id_cur_flux = static_cast<FluxVarIndex>(IFlux_UL+dir*2);

        // Compute left side flux
        {
          CellIndex::Status iCell_m_status = iCell.getNeighborStatus(-(dir==IX), -(dir==IY), -(dir==IZ), search_neighbor);
          int Ldiff = CellIndex::level_diff(iCell_m_status);
          if (Ldiff >= 0) 
          { 
            const real_t fluxL = Uflux.at(iCell, id_cur_flux);

            CellIndex iCell_m;
            if( (fluxL >= 0.0 && !CellIndex::is_boundary(iCell_m_status)) || Ldiff == 1 )
            {
              iCell_m = iCell.getNeighbor<StatusFilter_iCell_up>(-(dir==IX), -(dir==IY), -(dir==IZ), search_neighbor, iCell_m_status);
            }

            // Getting upwind density to properly divide the flux by the gas density
            const auto iCell_up = ((fluxL < 0.0 || CellIndex::is_boundary(iCell_m_status)) 
              ? iCell 
              : iCell_m );
                        
            const real_t inv_rho_up = 1.0 / Uflux.at(iCell_up, Irho);

            for (int i=0; i < n_passive_scalars; ++i) {
              const real_t rho = Uin_ps.at(iCell_up, i) * inv_rho_up;
              const real_t drho = rho * fluxL * (dt / size_C);
              Kokkos::atomic_add(&Uout_ps.at(iCell, i), drho);

              // Adding flux to the neighbor if it is bigger
              if (Ldiff == 1) 
              {
                const real_t drho_n = (-dim_fac/2) * drho;
                Kokkos::atomic_add(&Uout_ps.at(iCell_m, i), drho_n);
              }
            }
          } // If smaller we skip
        }

        // Compute right side flux
        {
          CellIndex::Status iCell_p_status = iCell.getNeighborStatus((dir==IX), (dir==IY), (dir==IZ), search_neighbor);
          int Rdiff = CellIndex::level_diff(iCell_p_status);
          if (Rdiff >= 0) 
          { 
            const real_t fluxR = Uflux.at(iCell, id_cur_flux+1);

            CellIndex iCell_p;
            if( (fluxR <= 0 && !CellIndex::is_boundary(iCell_p_status)) || Rdiff == 1 )
            {
              iCell_p = iCell.getNeighbor<StatusFilter_iCell_up>((dir==IX), (dir==IY), (dir==IZ), search_neighbor, iCell_p_status);
            }

            // Getting upwind density to properly divide the flux by the gas density
            const auto iCell_up = ((fluxR > 0 || CellIndex::is_boundary(iCell_p_status)) 
              ? iCell 
              : iCell_p );
                        
            const real_t inv_rho_up = 1.0 / Uflux.at(iCell_up, Irho);

            for (int i=0; i < n_passive_scalars; ++i) {
              const real_t rho = Uin_ps.at(iCell_up, i) * inv_rho_up;
              const real_t drho = -rho * fluxR * (dt / size_C);
              Kokkos::atomic_add(&Uout_ps.at(iCell, i), drho);

              // Adding flux to the neighbor if it is bigger
              if (Rdiff == 1) 
              {
                const real_t drho_n = (-dim_fac/2) * drho;
                Kokkos::atomic_add(&Uout_ps.at(iCell_p, i), drho_n);
              }
            }
          }
        }
      };
      
      process_dir(iCell, IX);
      process_dir(iCell, IY);
      if (ndim == 3)
        process_dir(iCell, IZ);
    });

    // Summing fluxes in the ghosts
    int ghost_count = 1;
    GhostCommunicator_partial_blocks ghost_comm ( 
      foreach_cell.get_amr_mesh(),
      Uout_ps.getShape(),
      ghost_count );
    ghost_comm.reduce_ghosts( Uout_ps );

    // Add the fluxes to the scalars
    const uint64_t seed = rand::hash("HyperbolicUpdate_passive_scalars") + uint64_t(scalar_data.get<int>("iter"));
    foreach_cell.foreach_cell( "HydroUpdate_passive_scalars::add_fluxes",
      Uout_ps.getShape(),
      KOKKOS_LAMBDA(const CellIndex &iCell)
    {
      rand::CellRandom rand_gen( seed, iCell, cellmetadata.getLightOctree() );
      for (int i=0; i < n_passive_scalars; ++i)
        Uout_ps.at(iCell, i) = stochastic_round( static_cast<double>(Uin_ps.at(iCell, i)) + Uout_ps.at(iCell, i), rand_gen.drand() );
    });

    timers.get("HyperbolicUpdate_passive_scalars").stop();

    // Removing additional fields from memory
    for (auto &fn: field_names)
      U.delete_field(fn);
    if( U.has_field("thinc_faces") ) // Only used by HyperbolicUpdate_passive_scalars_CMA
      U.delete_field("thinc_faces");
  }

};

class HydroUpdate_passive_scalars : public HyperbolicUpdate_passive_scalars<HyperbolicPolicy_Hydro> {
public:
  using HyperbolicUpdate_passive_scalars<HyperbolicPolicy_Hydro>::HyperbolicUpdate_passive_scalars;
};

class GLMMHDUpdate_passive_scalars : public HyperbolicUpdate_passive_scalars<HyperbolicPolicy_GLMMHD> {
public:
  using HyperbolicUpdate_passive_scalars<HyperbolicPolicy_GLMMHD>::HyperbolicUpdate_passive_scalars;
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::HyperbolicUpdateFactory, 
                  dyablo::HydroUpdate_passive_scalars, 
                  "HydroUpdate_passive_scalars")

FACTORY_REGISTER( dyablo::HyperbolicUpdateFactory, 
                  dyablo::GLMMHDUpdate_passive_scalars, 
                  "GLMMHDUpdate_passive_scalars")
