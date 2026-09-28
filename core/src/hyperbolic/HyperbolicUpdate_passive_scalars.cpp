#include "hyperbolic/HyperbolicUpdate_base.h"
#include "foreach_cell/ForeachCell_utils.h"
#include "mpi/GhostCommunicator_partial_blocks.h"

#include "policy/HyperbolicPolicy_Hydro.h"
#include "policy/HyperbolicPolicy_GLMMHD.h"
#include "real_type.h"

namespace dyablo {


/**
 * @brief Updating passive scalars using the Hydro/MHD policy
 */
template <typename Policy>
class HyperbolicUpdate_passive_scalars : public HyperbolicUpdate {
private:
  ForeachCell& foreach_cell;
  Timers& timers;  
  int ndim;

  real_t gamma0;
  real_t smallr, smallp, smallc;
  bool slope_enabled;
  bool compute_rho_fluxes;

  Policy::Params policy_params;

  std::vector<std::string> passive_scalars_list;
  int n_passive_scalars;
  int max_vector_size;

public:
  HyperbolicUpdate_passive_scalars(
          ConfigMap& configMap,
          ForeachCell& foreach_cell,
          Timers& timers) 
  : foreach_cell(foreach_cell),
    timers(timers),
    ndim(configMap.getValue<int>("mesh", "ndim", 3)),
    gamma0(configMap.getValue<real_t>("hydro", "gamma0", 1.66666667)),
    smallr(configMap.getValue<real_t>("hydro", "smallr", 1e-10)),
    smallp(configMap.getValue<real_t>("hydro", "smallp", 1e-10)),
    smallc(configMap.getValue<real_t>("hydro", "smallc", 1e-10)),
    slope_enabled(configMap.getValue<bool>("hydro", "slope_enabled", true)),
    compute_rho_fluxes(configMap.getValue<bool>("passive_scalars", "compute_rho_fluxes", true)),
    policy_params(Policy::getParams(configMap))
  {
    passive_scalars_list = configMap.getValue<std::vector<std::string>>("run", "passive_scalars_names");
    n_passive_scalars = passive_scalars_list.size();
    max_vector_size = configMap.getValue<int>("passive_scalars", "max_vector_size", 256);
  }

  void update( UserData& U, ScalarSimulationData& scalar_data)
  {
    using FieldAccessor = UserData::FieldAccessor;
    using CellIndex = ForeachCell::CellIndex;
    using PrimState = Policy::PrimState;
    using ConsState = Policy::ConsState;
    using offset_t  = CellIndex::offset_t;

    auto cellmetadata = foreach_cell.getCellMetaData();

    Policy policy{ policy_params, scalar_data };
    bool slope_enabled = this->slope_enabled;
    int ndim = this->ndim;

    FieldAccessor Uin = policy.getUin(U);

    enum FluxVarIndex : int {
      IFlux_UL,
      IFlux_UR,
      IFlux_VL,
      IFlux_VR,
      IFlux_WL,
      IFlux_WR
    };
   
    std::vector<FieldAccessor::FieldInfo> UFlux_fields {
      {{"Flux_uL", IFlux_UL},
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

    if(this->compute_rho_fluxes)
      U.new_fields(field_names);

    auto Uflux = U.getAccessor(UFlux_fields);

    timers.get("HyperbolicUpdate_passive_scalars").start();

    if(this->compute_rho_fluxes)
    {
      // Calculating fluxes by solving Riemann problem at interfaces
      foreach_cell.foreach_cell("HydroUpdate_passive_scalars::flux_storage", 
        Uflux.getShape(),
        KOKKOS_LAMBDA(const CellIndex &iCell) 
        {
          const auto& lmesh = cellmetadata.getLightOctree();
          ForeachCell::SearchMode_neighbor search_neighbor( lmesh, ForeachCell::SearchMode_neighbor::CLOSEST );

        // Return Slope at position iCell
        auto get_slope = [&](const CellIndex &iCell, ComponentIndex3D dir, int fine_side, const PrimState &q_fine) { 
          if(!slope_enabled || iCell.is_boundary())
              return PrimState{};       

            auto get_neighbor_prim_value = [&]( const CellIndex& iCell_n, const CellIndex::offset_t& off )
            {
              ConsState u {};
              int level_diff = iCell_n.level_diff();
              if (iCell_n.is_boundary())
                u = policy.getBoundaryValue(Uin, iCell_n, cellmetadata);
              else if (level_diff < 0) {
                int subcell_count = 
                foreach_smaller_neighbor_scattered(ndim, iCell_n, off, lmesh,
                  [&](const CellIndex& iCell_neigh) {
                    ConsState uloc = policy.getConsState(Uin, iCell_neigh);
                    u += uloc;
                  });
                u /= subcell_count;
              }
              else
                u = policy.getConsState(Uin, iCell_n);

              return policy.consToPrim(u);
            };

          ConsState uC = policy.getConsState(Uin, iCell);
          const PrimState qC = policy.consToPrim( uC );
          offset_t off_m{}; off_m[dir] = -1;
          CellIndex iCell_L = iCell.getNeighbor(off_m, search_neighbor);
          const PrimState qL = (fine_side == -1) ? q_fine : get_neighbor_prim_value(iCell_L, off_m);
          offset_t off_p{}; off_p[dir] =  1;
          CellIndex iCell_R = iCell.getNeighbor(off_p, search_neighbor);
          const PrimState qR = (fine_side == 1) ? q_fine : get_neighbor_prim_value(iCell_R, off_p);    

            // Getting the length right and left
            constexpr real_t sizes[] = {0.75, 1.0, 1.5};
            const real_t dL = sizes[iCell_L.level_diff()+1];
            const real_t dR = sizes[iCell_R.level_diff()+1];  

            // Computing minmod slope for the direction
            PrimState slope = policy.compute_slope( qL, qC, qR, dL, dR);
            return slope;
          }; // get_slope

        auto process_dir = [&](const CellIndex &iCell, ComponentIndex3D dir) {
          // Getting centered value and slope
          ConsState uC = policy.getConsState( Uin, iCell );
          PrimState qC0 = policy.consToPrim(uC);
          PrimState slope_C = get_slope(iCell, dir, 0, qC0);
          
          FluxVarIndex id_cur_flux = static_cast<FluxVarIndex>(dir*2);

            // Compute left side flux
            {
              PrimState qC = qC0 - 0.5 * slope_C;

              offset_t off_m{}; 
              off_m[dir] = -1;
              const CellIndex iCell_m = iCell.getNeighbor(off_m, search_neighbor);
              int Ldiff = iCell_m.level_diff();

            if (Ldiff >= 0) 
            { 
              ConsState uL;
              if (iCell_m.is_boundary())
                uL = policy.getBoundaryValue( Uin, iCell_m, cellmetadata );
              else 
                uL = policy.getConsState( Uin, iCell_m );
              PrimState qL0 = policy.consToPrim(uL);
              PrimState slope_L = get_slope(iCell_m, dir, Ldiff, qC0);

                // Reconstructing
                PrimState qL = qL0 + 0.5 * slope_L;

                // Solving
                real_t fluxL = policy.riemann_solver(qL, qC, dir).rho;
                  Uflux.at(iCell, id_cur_flux) = fluxL;
              } // If smaller we skip
            }

            // Compute right side flux
            {      
              id_cur_flux = static_cast<FluxVarIndex>(dir*2+1);

              PrimState qC = qC0 + 0.5 * slope_C;

              offset_t off_p{}; 
              off_p[dir] = 1;
              const CellIndex iCell_p = iCell.getNeighbor(off_p, search_neighbor);

              int Rdiff = iCell_p.level_diff();
              if (Rdiff >= 0) 
              {
                ConsState uR;
                if (iCell_p.is_boundary())
                  uR = policy.getBoundaryValue( Uin, iCell_p, cellmetadata );
                else
                  uR = policy.getConsState( Uin, iCell_p );

              PrimState qR0 = policy.consToPrim(uR);
              PrimState slope_R = get_slope(iCell_p, dir, -Rdiff, qC0);

                // Reconstructing
                PrimState qR = qR0 - 0.5 * slope_R;

                // Solving
                real_t fluxR = policy.riemann_solver(qC, qR, dir).rho;
                Uflux.at(iCell, id_cur_flux) = fluxR;
              }
            } 
          };

          process_dir(iCell, IX);
          process_dir(iCell, IY);
          if (ndim == 3)
            process_dir(iCell, IZ);
        });
    }

 
    
    /** 
      * "Vectoring" this to avoid the problem of FieldAccessor limit
      * and to avoid overloading the GPU
      */
    std::vector<FieldAccessor::FieldInfo> Uin_ps_fields;
    std::vector<FieldAccessor::FieldInfo> Uout_ps_fields;
    int n_ite = std::ceil((float)n_passive_scalars / max_vector_size);
    for (int sub_ite=0; sub_ite < n_ite; sub_ite++) {
      int start_ps_id = sub_ite * max_vector_size;
      int end_ps_id   = std::min(n_passive_scalars, start_ps_id + max_vector_size);
      int n_passive_scalars = end_ps_id - start_ps_id;
    
      Uin_ps_fields.clear();
      Uout_ps_fields.clear();
      for (int i=0; i < n_passive_scalars; ++i) {
        std::string field_name = passive_scalars_list[start_ps_id + i];
        Uin_ps_fields.push_back({field_name, i});
        Uout_ps_fields.push_back({field_name+"_next", i});
      }

      FieldAccessor Uin_ps  = U.getAccessor(Uin_ps_fields);
      FieldAccessor Uout_ps = U.getAccessor(Uout_ps_fields);
      real_t dt = scalar_data.get<real_t>("dt");


      // Setting passive scalar density to 0 by default
      foreach_cell.foreach_cell( "HydroUpdate_passive_scalars::init",
        Uout_ps.getShape(),
        KOKKOS_LAMBDA(const CellIndex &iCell) 
      {
        for (int i=0; i < n_passive_scalars; ++i)
          Uout_ps.at(iCell, i) = Uin_ps.at(iCell, i);
      });

      // Setting the ghosts to 0 to accumulate fluxes
      foreach_cell.foreach_ghost_cell( "HydroUpdate_passive_scalars::init_ghosts",
        Uout_ps.getShape(),
        KOKKOS_LAMBDA(const CellIndex &iCell) 
      {
        for (int i=0; i < n_passive_scalars; ++i)
          Uout_ps.at(iCell, i) = 0.0;
      });

      constexpr int IRHO = 0;

      // Now updating
      foreach_cell.foreach_cell( "HydroUpdate_passive_scalars::update", 
        Uin_ps.getShape(), 
        KOKKOS_LAMBDA(const CellIndex& iCell)
      { 
        ForeachCell::SearchMode_neighbor search_neighbor( cellmetadata.getLightOctree(), ForeachCell::SearchMode_neighbor::CLOSEST );

        auto process_dir = [&](const CellIndex &iCell, ComponentIndex3D dir) {
          real_t size_C = cellmetadata.getCellSize(iCell)[dir];

          real_t dim_fac = (ndim == 2 ? 0.5 : 0.25);
          FluxVarIndex id_cur_flux = static_cast<FluxVarIndex>(dir*2);

          // Compute left side flux
          {
            offset_t off_m{}; 
            off_m[dir] = -1;
            const CellIndex iCell_m = iCell.getNeighbor(off_m, search_neighbor);
            int Ldiff = iCell_m.level_diff();
            if (Ldiff >= 0) 
            { 
              const real_t fluxL = Uflux.at(iCell, id_cur_flux);

              // Getting upwind density to properly divide the flux by the gas density
              const auto iCell_up = ((fluxL < 0.0 || iCell_m.is_boundary()) ? iCell : iCell_m);
              const real_t inv_rho_up = 1.0 / Uin.at(iCell_up, IRHO);

              for (int i=0; i < n_passive_scalars; ++i) {
                const real_t rho = Uin_ps.at(iCell_up, i) * inv_rho_up;
                const real_t drho = rho * fluxL * dt / size_C;
                Kokkos::atomic_add(&Uout_ps.at(iCell, i), drho);

                // Adding flux to the neighbor if it is bigger
                if (Ldiff == 1) 
                {
                  const real_t size_L = size_C * 2.0;
                  const real_t drho_n = fluxL * rho * - dim_fac * dt / size_L;
                  Kokkos::atomic_add(&Uout_ps.at(iCell_m, i), drho_n);
                }
              }
            } // If smaller we skip
          }

          // Compute right side flux
          {      
            id_cur_flux = static_cast<FluxVarIndex>(dir*2+1);

            offset_t off_p{}; 
            off_p[dir] = 1;
            const CellIndex iCell_p = iCell.getNeighbor(off_p, search_neighbor);

            int Rdiff = iCell_p.level_diff();
            if (Rdiff >= 0) 
            {
              // Solving
              const real_t fluxR = Uflux.at(iCell, id_cur_flux);

              // Getting upwind density to properly divide the flux by the gas density
              const auto iCell_up = ((fluxR > 0.0 || iCell_p.is_boundary()) ? iCell : iCell_p);
              const real_t inv_rho_up = 1.0 / Uin.at(iCell_up, IRHO);

              for (int i=0; i < n_passive_scalars; ++i) {
                const real_t rho = Uin_ps.at(iCell_up, i) * inv_rho_up; 
                const real_t drho = -rho * fluxR * dt / size_C;
                Kokkos::atomic_add(&Uout_ps.at(iCell, i), drho);
                
                // Adding flux to the neighbor if it is bigger
                if (Rdiff == 1) 
                {
                  const real_t size_R = size_C * 2.0;
                  const real_t drho_n = fluxR * rho * dim_fac * dt / size_R;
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
    
    }
    timers.get("HyperbolicUpdate_passive_scalars").stop();

    // Removing additional fields from memory
    for (auto &fn: field_names)
      U.delete_field(fn);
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
