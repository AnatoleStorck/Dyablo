#pragma once

// Reuses has_rho and the type aliases (CellIndex, FieldAccessor, PatchArray...) defined there
#include "hyperbolic/scheme/Hyperbolic_euler.h"
#include "Cosmo.h"

namespace dyablo {

/**
 * @brief Euler update algorithm with the dual-energy formalism
 *
 * Same as Hyperbolic_euler, but also evolves the internal energy e_int
 * non-conservatively (advection + P div(u) source term). At the end of the step,
 * each cell keeps either e_int or the conservative E_tot - E_kin
 * (Teyssier 2015, sec. 6.6).
 *
 * @tparam Policy the hyperbolic policy, its states must carry e_int (Policy::has_dual_energy())
 */
template<typename Policy>
class Hyperbolic_euler_dual_energy : public HyperbolicUpdate {
  static_assert( is_HyperbolicPolicy_v<Policy>,
  "Policy must be wrapped in HyperbolicPolicy_base");
  static_assert( Policy::has_dual_energy(),
  "Policy must carry the dual-energy internal energy e_int");

public:
  using PrimState = typename Policy::PrimState;
  using ConsState = typename Policy::ConsState;

public:
  Hyperbolic_euler_dual_energy(
          ConfigMap& configMap,
          ForeachCell& foreach_cell,
          Timers& timers)
  : foreach_cell(foreach_cell),
    timers(timers),
    policy_params(Policy::getParams(configMap)),
    ndim(configMap.getValue<int>("mesh", "ndim", 3)),
    gamma0( configMap.getValue<real_t>("hydro","gamma0", 1.4) ),
    smallr( configMap.getValue<real_t>("hydro","smallr", 1e-10) ),
    smallp( configMap.getValue<real_t>("hydro","smallp", 1e-10) ),
    slope_enabled( configMap.getValue<bool>("hydro","slope_enabled", true) ),
    store_rho_fluxes( configMap.getValue<bool>("hydro","store_rho_fluxes", false) ),
    dual_energy_beta( configMap.getValue<real_t>("hydro","dual_energy_beta", 0.01) ),
    cosmo_manager( configMap ),
    thinc( configMap, "hydro" )
  {
    DYABLO_ASSERT_HOST_RELEASE( !thinc.enabled() || slope_enabled, "hydro/thinc needs hydro/slope_enabled" );
  }

  /**
   * @brief Solves hydro for one step using the euler method
   *
   * @param U the input/output global array
   * @param scalar_data input scalar data
   */
  void update( UserData& U, ScalarSimulationData& scalar_data)
  {
    real_t dt = scalar_data.get<real_t>("dt");
    int ndim = this->ndim;
    bool slope_enabled = this->slope_enabled;
    bool store_rho_fluxes = this->store_rho_fluxes;
    const THINC thinc = this->thinc;
    real_t gamma0 = this->gamma0;
    real_t smallp = this->smallp;
    real_t dual_energy_beta = this->dual_energy_beta;
    real_t hexp = cosmo_manager.cosmo_run ? cosmo_manager.compute_hubble_rate( scalar_data.get<real_t>("aexp") ) : 0;

    DYABLO_ASSERT_HOST_RELEASE(! (store_rho_fluxes && !has_rho<ConsState>) , "Can't enable store_rho_fluxes if rho is not in ConsState")

    const Policy policy( this->policy_params, scalar_data );
    Timers& timers = this->timers;
    ForeachCell& foreach_cell = this->foreach_cell;

    enum FluxVarIndex : int {
      IFlux_UL,
      IFlux_UR,
      IFlux_VL,
      IFlux_VR,
      IFlux_WL,
      IFlux_WR,
      IThinc_faces
    };

    FieldAccessor Urho_flux;
    if( has_rho<ConsState> && store_rho_fluxes )
    {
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
      if( thinc.enabled() ) { // Faces where THINC was used, for the passive scalars
        field_names.insert("thinc_faces");
        UFlux_fields.push_back({"thinc_faces", IThinc_faces});
      }

      U.new_fields(field_names);

      Urho_flux = U.getAccessor(UFlux_fields);
    }

    FieldAccessor Uin = policy.getUin(U);
    FieldAccessor Uout = policy.getUout(U);

    timers.get("HyperbolicUpdate_euler_dual_energy").start();

    ForeachCell::CellMetaData cellmetadata = foreach_cell.getCellMetaData();

    ForeachCell::SearchMode_neighbor search_neighbor( this->foreach_cell.get_amr_mesh().getLightOctree(), ForeachCell::SearchMode_neighbor::ORIGIN );
    ForeachCell::SearchMode_local search_local( ForeachCell::SearchMode_local::ASSERT );

    // Initializing output array
    // TODO : remove this and copy Uin->Uout in timeloop or field creation logic
    foreach_cell.foreach_cell( "Hyperbolic_euler_dual_energy::init",
      Uout.getShape(),
      KOKKOS_LAMBDA(const CellIndex &iCell)
    {
      ConsState uC = policy.getConsState(Uin, iCell);
      policy.setConsState(Uout, iCell, uC);
    });

    // Setting the ghosts to 0 to accumulate fluxes
    foreach_cell.foreach_ghost_cell( "Hyperbolic_euler_dual_energy::resetting_ghosts",
      Uout.getShape(),
      KOKKOS_LAMBDA(const CellIndex &iCell)
    {
      ConsState empty_state{};
      policy.setConsState(Uout, iCell, empty_state);
    });

    int nb_ghosts = slope_enabled ? 2 : 1;
    PatchArray::Ref Qpatch_ = foreach_cell.reserve_patch_tmp("Qpatch", nb_ghosts, nb_ghosts, (ndim == 3)?nb_ghosts:0, State_traits<PrimState>::nvars);
    PatchArray::Ref Rho_, Profiles_; // Density of the cells and its profile for THINC
    if( thinc.enabled() )
      Rho_ = foreach_cell.reserve_patch_tmp("Rho", 2, 2, (ndim == 3)?2:0, 1);
    if( thinc.is_QQ() )
      Profiles_ = foreach_cell.reserve_patch_tmp("Profiles", 1, 1, (ndim == 3)?1:0, THINC::Profile_nvars);

    foreach_cell.foreach_patch( "Hyperbolic_euler_dual_energy::update",
      PATCH_LAMBDA( const ForeachCell::Patch& patch )
    {
      PatchArray Qpatch = patch.allocate_tmp(Qpatch_);
      PatchArray Rho, Profiles;
      if( thinc.enabled() )
        Rho = patch.allocate_tmp(Rho_);
      if( thinc.is_QQ() )
        Profiles = patch.allocate_tmp(Profiles_);

      patch.foreach_cell( Qpatch,
        CELL_LAMBDA( const CellIndex& iCell_Qpatch )
      {
        ForeachCell::SearchMode_neighbor search_neighbor_closest( cellmetadata.getLightOctree(), ForeachCell::SearchMode_neighbor::CLOSEST);
        ForeachCell::SearchMode_local search_neighbor_local( ForeachCell::SearchMode_local::ASSERT );
        auto shape = Uin.getShape();
        CellIndex::Status iCell_Uin_status = shape.convert_index_status(iCell_Qpatch, search_neighbor_closest);
        int level_diff = CellIndex::level_diff(iCell_Uin_status);
        ConsState u = {};
        if (CellIndex::is_boundary(iCell_Uin_status))
        {
          CellIndex iCell_Uin = shape.convert_index<CellIndex::Status::BOUNDARY>( iCell_Qpatch, search_neighbor_closest );
          u = policy.getBoundaryValue(Uin, iCell_Uin, cellmetadata);
        }
        else if( level_diff==0 )
        {
          using StatusFilter_t = CellIndex::StatusFilter<CellIndex::Status::LOCAL_TO_BLOCK, CellIndex::Status::SAME_SIZE>;
          CellIndex iCell_Uin = shape.convert_index<StatusFilter_t>( iCell_Qpatch, search_neighbor_closest, iCell_Uin_status );
          u = policy.getConsState(Uin, iCell_Uin);
        }
        else
        {
          int32_t gx = -nb_ghosts;
          int32_t gy = -nb_ghosts;
          int32_t gz = (ndim == 3)?-nb_ghosts:0;
          int32_t i = (int32_t)iCell_Qpatch.i() + gx;
          int32_t j = (int32_t)iCell_Qpatch.j() + gy;
          int32_t k = (int32_t)iCell_Qpatch.k() + gz;
          int32_t bx = (int32_t)Uin.getShape().bx;
          int32_t by = (int32_t)Uin.getShape().by;
          int32_t bz = (int32_t)Uin.getShape().bz;
          int32_t offset_x = i<0 ? i : i>=bx ? i-(bx-1) : 0;
          int32_t offset_y = j<0 ? j : j>=by ? j-(by-1) : 0;
          int32_t offset_z = k<0 ? k : k>=bz ? k-(bz-1) : 0;
          bool second_ghost_x = offset_x==2 || offset_x==-2;
          bool second_ghost_y = offset_y==2 || offset_y==-2;
          bool second_ghost_z = offset_z==2 || offset_z==-2;
          if (level_diff < 0)
          {
            // Only first ghosts
            // Second ghosts are not needed because we skip big->small flux, we need 1st ghost for slopes
            // corners are skipped
            bool first_ghost_x = offset_x==1 || offset_x==-1;
            bool first_ghost_y = offset_y==1 || offset_y==-1;
            bool first_ghost_z = offset_z==1 || offset_z==-1;
            if( first_ghost_x + first_ghost_y + first_ghost_z == 1 && !second_ghost_x && !second_ghost_y && !second_ghost_z )
            {
              CellIndex iCell_Uin = shape.convert_index<CellIndex::Status::SMALLER>( iCell_Qpatch, search_neighbor_closest );
              int neighbor_count =
              foreach_smaller_neighbor_gathered(ndim, iCell_Uin, {offset_x,offset_y,offset_z},
                [&](const CellIndex& iCell_neigh) {
                  ConsState uloc = policy.getConsState(Uin, iCell_neigh);
                  u += uloc;
                });
              u /= neighbor_count;
            }
          }
          else //if (level_diff > 0)
          {
            CellIndex iCell_Uin = shape.convert_index<CellIndex::Status::BIGGER>( iCell_Qpatch, search_neighbor_closest );
            // If neighbor cell is bigger, store bigger cell value in first neighbor and second bigger neighbor value in second ghost
            //  ___________
            // |  a  |  b  |[c1]... -> [a][b][c1]...
            // |_____|_____|[c2]...    [a][b][c2]...
            // So we can compute the gradient a/b from Qpatch for slopes
            if( second_ghost_x + second_ghost_y + second_ghost_z == 1 ) // 2nd ghosts, skip corners
            {
              constexpr bool allow_ghost = true;
              iCell_Uin = iCell_Uin.getNeighbor<CellIndex::Status::LOCAL_TO_BLOCK, allow_ghost>(offset_x/2,offset_y/2,offset_z/2,search_neighbor_local);
            }
            u = policy.getConsState(Uin, iCell_Uin);
          }
        }

        const PrimState q = policy.consToPrim( u );
        policy.setPrimState( Qpatch, iCell_Qpatch, q );
        if( thinc.enabled() )
          thinc.set_rho( Rho, iCell_Qpatch, q, level_diff==0 && !CellIndex::is_boundary(iCell_Uin_status) );
      });

      if( thinc.is_QQ() )
        patch.foreach_cell( Profiles,
          CELL_LAMBDA( const CellIndex& iCell_Profiles )
        {
          thinc.fit_rho( Rho, Profiles, iCell_Profiles );
        });

      patch.foreach_cell( Uout.getShape(),
        KOKKOS_LAMBDA( const CellIndex& iCell_Uout )
      {
        ForeachCell::SearchMode_neighbor search_neighbor( cellmetadata.getLightOctree(), ForeachCell::SearchMode_neighbor::CLOSEST );
        ForeachCell::SearchMode_local search_local( ForeachCell::SearchMode_local::INVALID );

        // Return Slope at position iCell
        auto get_slope = [&](int level_diff_L, int level_diff_R, const CellIndex &iCell_Qpatch, ComponentIndex3D dir)
        {
          if(!slope_enabled)
            return PrimState{};

          const PrimState qC = policy.getPrimState(Qpatch, iCell_Qpatch );
          const PrimState qL = policy.getPrimState(Qpatch, iCell_Qpatch.getNeighbor( -(dir==IX), -(dir==IY), -(dir==IZ), search_local, CellIndex::Status::LOCAL_TO_BLOCK ));
          const PrimState qR = policy.getPrimState(Qpatch, iCell_Qpatch.getNeighbor(  (dir==IX),  (dir==IY),  (dir==IZ), search_local, CellIndex::Status::LOCAL_TO_BLOCK ));

          // Getting the length right and left
          // Smaller -> use averaged 4 neighbors -> dx/2 + dx/4
          // Bigger -> same-size cell in Qpatch has vame value as actual bigger cell -> dx/2 + dx
          const real_t dL = level_diff_L > 0 ? 1.5 : level_diff_L< 0 ? 0.75 : 1;
          const real_t dR = level_diff_R > 0 ? 1.5 : level_diff_R< 0 ? 0.75 : 1;

          // Computing minmod slope for the direction
          PrimState slope = policy.compute_slope( qL, qC, qR, dL, dR);
          return slope;
        }; // get_slope

        // Velocity normal to the interface
        auto normal_velocity = [](const PrimState &q, ComponentIndex3D dir) -> real_t {
          return dir==IX ? q.u : (dir==IY ? q.v : q.w);
        };

        CellIndex iCell_Qpatch = Qpatch.getShape().convert_index(iCell_Uout, search_local, CellIndex::Status::LOCAL_TO_BLOCK);
        PrimState qC0 = policy.getPrimState( Qpatch, iCell_Qpatch );
        auto size_C0 = cellmetadata.getCellSize(iCell_Uout);

        int thinc_faces = 0; // Faces where THINC was used : bit 2*dir for the left face, 2*dir+1 for the right one

        // Use THINC for the density at the face between iCell_L and its right neighbor, see THINC::reconstruct_rho()
        auto reconstruct_thinc = [&]( const CellIndex& iCell_L, ComponentIndex3D dir,
                                      const PrimState& qL0, const PrimState& qR0, PrimState& qL, PrimState& qR ) -> bool
        {
          const THINC::pos_t dtdx{ dt/size_C0[IX], dt/size_C0[IY], dt/size_C0[IZ] };
          if( !thinc.reconstruct_rho( Rho, Profiles, iCell_L, dir, dtdx, qL0, qR0, qL, qR ) )
            return false;

          // e_int must be consistent with the pressure and the new density
          qL.eint = qL.p / ((gamma0 - 1.0) * qL.rho);
          qR.eint = qR.p / ((gamma0 - 1.0) * qR.rho);
          return true;
        };

        auto process_dir = [&](const CellIndex &iCell_Uin, const CellIndex &iCell_Qpatch, ComponentIndex3D dir) {
          // Getting centered value and slope
          auto iCell_Uin_m_status = iCell_Uin.getNeighborStatus(-(dir==IX), -(dir==IY), -(dir==IZ), search_neighbor);
          auto iCell_Uin_p_status = iCell_Uin.getNeighborStatus( (dir==IX),  (dir==IY),  (dir==IZ), search_neighbor);
          int Ldiff = CellIndex::level_diff(iCell_Uin_m_status);
          int Rdiff = CellIndex::level_diff(iCell_Uin_p_status);

          PrimState slope_C = get_slope(Ldiff, Rdiff, iCell_Qpatch, dir);
          real_t size_C = size_C0[dir];

          real_t dim_fac = (ndim == 2 ? 0.5 : 0.25);

          // Contact velocity at each interface, for the P div(u) term
          real_t ustarL = 0, ustarR = 0;

          // Compute left side flux
          ConsState fluxL {};
          {
            PrimState qC = qC0 - 0.5 * slope_C;
            ustarL = normal_velocity(qC, dir); // fallback (boundary / smaller neighbor faces)

            if( CellIndex::is_boundary(iCell_Uin_m_status) )
            {
              const CellIndex iCell_Uin_m = iCell_Uin.getNeighbor<CellIndex::Status::BOUNDARY>(-(dir==IX), -(dir==IY), -(dir==IZ), search_neighbor);
              fluxL = policy.getBoundaryFlux(Uin, iCell_Uin_m, qC, cellmetadata);
            }
            else
            {
              if (Ldiff >= 0)
              {
                CellIndex iCell_Qpatch_m = iCell_Qpatch.getNeighbor<CellIndex::Status::LOCAL_TO_BLOCK>( -(dir==IX), -(dir==IY), -(dir==IZ), search_local );
                PrimState qL0 = policy.getPrimState( Qpatch, iCell_Qpatch_m );

                //R neighbor is center cell, smaller if iCell_Uin_m was bigger
                int level_diff_m_R = -Ldiff;
                int level_diff_m_L;
                if( CellIndex::is_local(iCell_Uin_m_status) )
                { //L neighbor can be non-local, compute level_diff with 2*offset
                  auto iCell_Uin_mm_status = iCell_Uin.getNeighborStatus(-2*(dir==IX), -2*(dir==IY), -2*(dir==IZ), search_neighbor);
                  level_diff_m_L = CellIndex::level_diff(iCell_Uin_mm_status);
                }
                else
                { //iCell_Uin_m is in a different block
                  // We assume (bx>=2), LL neighbor is in same block as L
                  level_diff_m_L = 0;
                }
                PrimState slope_L = get_slope(level_diff_m_L, level_diff_m_R, iCell_Qpatch_m, dir);

                // Reconstructing
                PrimState qL = qL0 + 0.5 * slope_L;
                if( thinc.enabled() && reconstruct_thinc( iCell_Qpatch_m, dir, qL0, qC0, qL, qC ) )
                  thinc_faces |= 1 << (2*dir);

                // Solving
                fluxL = policy.riemann_solver(qL, qC, dir, ustarL);

                // Adding flux to the neighbor if it is bigger
                if (Ldiff == 1)
                {
                  real_t size_L = 2 * size_C;
                  ConsState du_n = fluxL * (- dim_fac * dt / size_L);
                  const CellIndex iCell_Uin_m = iCell_Uin.getNeighbor<CellIndex::Status::BIGGER>(-(dir==IX), -(dir==IY), -(dir==IZ), search_neighbor);
                  policy.atomic_addConsState(Uout, iCell_Uin_m, du_n);
                }
              } // If smaller we skip
            }
          }

          // Compute right side flux
          ConsState fluxR {};
          {
            PrimState qC = qC0 + 0.5 * slope_C;
            ustarR = normal_velocity(qC, dir); // fallback (boundary / smaller neighbor faces)

            if( CellIndex::is_boundary(iCell_Uin_p_status) )
            {
              const CellIndex iCell_Uin_p = iCell_Uin.getNeighbor<CellIndex::Status::BOUNDARY>( (dir==IX),  (dir==IY),  (dir==IZ), search_neighbor);
              fluxR = policy.getBoundaryFlux(Uin, iCell_Uin_p, qC, cellmetadata);
            }
            else
            {
              if (Rdiff >= 0)
              {
                CellIndex iCell_Qpatch_p = iCell_Qpatch.getNeighbor<CellIndex::Status::LOCAL_TO_BLOCK>(  (dir==IX),  (dir==IY),  (dir==IZ), search_local );
                PrimState qR0 = policy.getPrimState( Qpatch, iCell_Qpatch_p );

                //L neighbor is center cell, smaller if iCell_Uin_p was bigger
                int level_diff_p_L = -Rdiff;
                int level_diff_p_R;
                if( CellIndex::is_local(iCell_Uin_p_status) )
                { //L neighbor can be non-local, compute level_diff with 2*offset
                  auto iCell_Uin_pp_status = iCell_Uin.getNeighborStatus(2*(dir==IX), 2*(dir==IY), 2*(dir==IZ), search_neighbor);
                  level_diff_p_R = CellIndex::level_diff(iCell_Uin_pp_status);
                }
                else
                { //iCell_Uin_m is in a different block
                  // We assume (bx>=2), LL neighbor is in same block as L
                  level_diff_p_R = 0;
                }
                PrimState slope_R = get_slope(level_diff_p_L, level_diff_p_R, iCell_Qpatch_p, dir);

                // Reconstructing
                PrimState qR = qR0 - 0.5 * slope_R;
                if( thinc.enabled() && reconstruct_thinc( iCell_Qpatch, dir, qC0, qR0, qC, qR ) )
                  thinc_faces |= 1 << (2*dir+1);

                // Solving
                fluxR = policy.riemann_solver(qC, qR, dir, ustarR);

                // Adding flux to the neighbor if it is bigger
                if (Rdiff == 1)
                {
                  real_t size_R = 2 * size_C;
                  ConsState du_n = fluxR * (dim_fac * dt / size_R);
                  CellIndex iCell_Uin_p = iCell_Uin.getNeighbor<CellIndex::Status::BIGGER>( (dir==IX),  (dir==IY),  (dir==IZ), search_neighbor);
                  policy.atomic_addConsState(Uout, iCell_Uin_p, du_n);
                }
              }
            }
          }

          auto& Urho_flux_local = Urho_flux;
          bool store_rho_fluxes_local = store_rho_fluxes;

          if constexpr ( has_rho<decltype(fluxL)> )
            if(store_rho_fluxes_local)
            {
              if(dir==IX)
              {
                Urho_flux_local.at(iCell_Uout, IFlux_UL) = fluxL.rho;
                Urho_flux_local.at(iCell_Uout, IFlux_UR) = fluxR.rho;
              }
              else if(dir==IY)
              {
                Urho_flux_local.at(iCell_Uout, IFlux_VL) = fluxL.rho;
                Urho_flux_local.at(iCell_Uout, IFlux_VR) = fluxR.rho;
              }
              else if(dir==IZ)
              {
                Urho_flux_local.at(iCell_Uout, IFlux_WL) = fluxL.rho;
                Urho_flux_local.at(iCell_Uout, IFlux_WR) = fluxR.rho;
              }
            }

          ConsState du = (fluxL-fluxR) * (dt / size_C);
          // Non-conservative source term of the internal energy equation : -P div(u) * dt
          du.e_int -= qC0.p * (ustarR - ustarL) * (dt / size_C);
          return du;
        };


        ConsState du{};
        du += process_dir(iCell_Uout, iCell_Qpatch, IX);
        du += process_dir(iCell_Uout, iCell_Qpatch, IY);
        if (ndim == 3)
           du += process_dir(iCell_Uout, iCell_Qpatch, IZ);
        policy.atomic_addConsState(Uout, iCell_Uout, du);
        if( store_rho_fluxes && thinc.enabled() )
          Urho_flux.at(iCell_Uout, IThinc_faces) = thinc_faces;
      });
    });


    // Reducing the ghosts to accumulate the flux in the data arrays
    int ghost_count = 1;
    GhostCommunicator_partial_blocks ghost_comm (
      foreach_cell.get_amr_mesh(),
      Uout.getShape(),
      ghost_count );
    ghost_comm.reduce_ghosts( Uout );

    // Dual-energy finalization (Teyssier 2015, sec. 6.6) :
    //  - e_cons  = E_tot - E_kin  (conservative internal energy, large truncation error
    //              in cold supersonic flows but reproduces shock/reconnection heating)
    //  - e_prim  = the non-conservatively-evolved internal energy carried in e_int
    //  - e_trunc = beta rho max(du, dv_hubble)^2 estimate of the local truncation error
    // Keep e_prim and reset E_tot when e_cons < e_trunc, otherwise pick e_cons
    foreach_cell.foreach_cell( "Hyperbolic_euler_dual_energy::finalize", Uout.getShape(),
      KOKKOS_LAMBDA(  const ForeachCell::CellIndex& iCell)
    {
      ConsState u = policy.getConsState(Uout, iCell);

      const real_t inv_rho = (u.rho != 0 ? 1.0/u.rho : 0.0);
      const real_t ekin = 0.5 * (u.rho_u*u.rho_u + u.rho_v*u.rho_v + u.rho_w*u.rho_w) * inv_rho;
      const real_t e_cons = u.e_tot - ekin;
      const real_t e_int_min = smallp / (gamma0 - 1.0);

      // Truncation error estimate : largest velocity jump with the neighbors at the start of the step
      ForeachCell::SearchMode_neighbor search_neighbor( cellmetadata.getLightOctree(), ForeachCell::SearchMode_neighbor::CLOSEST );
      auto velocity = [&]( const ConsState& s, ComponentIndex3D dir ) -> real_t {
        const real_t ir = (s.rho != 0 ? 1.0/s.rho : 0.0);
        return (dir==IX ? s.rho_u : (dir==IY ? s.rho_v : s.rho_w)) * ir;
      };

      const ConsState u_old = policy.getConsState(Uin, iCell);

      real_t du2 = 0;
      auto accumulate_dir = [&]( ComponentIndex3D dir ) {
        const real_t vC = velocity(u_old, dir);
        const CellIndex iCell_m = iCell.getNeighbor( -(dir==IX), -(dir==IY), -(dir==IZ), search_neighbor );
        const CellIndex iCell_p = iCell.getNeighbor(  (dir==IX),  (dir==IY),  (dir==IZ), search_neighbor );
        real_t dm = 0, dp = 0;
        if( !iCell_m.is_boundary() )
          dm = fabs( vC - velocity(policy.getConsState(Uin, iCell_m), dir) );
        if( !iCell_p.is_boundary() )
          dp = fabs( velocity(policy.getConsState(Uin, iCell_p), dir) - vC );
        const real_t dv = fmax(dm, dp);
        du2 += dv*dv;
      };
      accumulate_dir(IX);
      accumulate_dir(IY);
      if( ndim == 3 )
        accumulate_dir(IZ);

      const auto size = cellmetadata.getCellSize(iCell);
      const real_t dv_hubble = hexp * (size[IX] + size[IY] + (ndim == 3 ? size[IZ] : 0));

      //                                                              Hubble-flow floor
      const real_t e_trunc = dual_energy_beta * u_old.rho * fmax(du2, dv_hubble*dv_hubble);

      if( e_cons >= e_trunc )
      {
        // Conservative branch : trust E_tot (shocks, reconnection layers, smooth flow).
        u.e_int = fmax(e_cons, e_int_min);
      }
      else
      {
        // Non-conservative branch : keep e_prim and reset E_tot = E_kin + e_prim.
        u.e_int = fmax(u.e_int, e_int_min);
        u.e_tot = ekin + u.e_int;
      }

      if constexpr ( Policy::has_postProcess() )
        u = policy.postProcess( u );

      policy.setConsState( Uout, iCell, u );
    });

    policy.printWarnings();

    timers.get("HyperbolicUpdate_euler_dual_energy").stop();
  }

private:
  ForeachCell& foreach_cell;

  Timers& timers;
  typename Policy::Params policy_params;

  int ndim;
  real_t gamma0;
  real_t smallr, smallp;
  bool slope_enabled;
  bool store_rho_fluxes;
  real_t dual_energy_beta;
  CosmoManager cosmo_manager;
  THINC thinc;
};

} // namespace dyablo
