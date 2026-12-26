#pragma once

#include <csignal>

#include "utils/config/ConfigMap.h"
#include "utils/monitoring/Timers.h"
#include "ScalarSimulationData.h"
#include "amr/AMRmesh.h"
#include "foreach_cell/ForeachCell.h"

#include "compute_dt/Compute_dt.h"
#include "refine_condition/RefineCondition.h"
#include "init/InitialConditions.h"
#include "io/IOManager.h"
#include "gravity/GravitySolver.h"
#include "hyperbolic/HyperbolicUpdate.h"
#include "particles/ParticleUpdate.h"
#include "amr/MapUserData.h"
#include "parabolic/ParabolicUpdate.h"
#include "source_terms/SourceUpdate.h"
#include "user_data/UserData.h"
#include "user_data/FieldAccessor.h"
#include "Cosmo.h"
#include "mpi/GhostCommunicator.h"
#include "passive_scalars/passive_scalar_type.h"

namespace dyablo {


/***
 * Triggers when variable <var> has increased more than <interval> since last trigger
 * (last trigger is rounded to a multiple of <interval> to avoid drifting)
 ***/
template< typename T >
struct Interval_trigger
{
private:
  std::string var;
  bool enabled = false;
  T interval;
  T last_trigger;

public:
  Interval_trigger() = default;
  Interval_trigger(const Interval_trigger&) = default;
  Interval_trigger& operator=(const Interval_trigger&) = default;

  Interval_trigger( const std::string& var, T interval, const ScalarSimulationData& scalar_data  )
    : var(var),
      enabled( interval > 0 ),
      interval(interval),
      last_trigger( std::floor(scalar_data.get<T>(var)/interval) * interval )
  {}

  bool trigger( const ScalarSimulationData& scalar_data )
  {
    if( !enabled )
      return false;

    T val = scalar_data.get<T>(var);
    if( val - last_trigger >= interval )
    {
      last_trigger = std::floor(val/interval) * interval;
      return true;
    }
    else
      return false;
  }
};


/***
 * Contains information to determine is specific operations must be executed or not at each timestep
 * ( output, checkpoint, end, ... )
 ***/
class IterationHandler
{
public:
  Interval_trigger<int> output_frequency, checkpoint_frequency;
  std::string output_slice_var;
  Interval_trigger<real_t> output_timeslice, checkpoint_timeslice;
  Interval_trigger<int> loadbalance_frequency, amr_frequency;

  bool output_first_iter = true;

  int iter_end; // max iteration count (negative => ignored)
  std::string t_end_var; // scalar_data variable used to test for simulation end ("time" by default, but could be "aexp")
  real_t t_end; // End value for selected scalar_data variable t_end_var
  bool use_t_end; // enable/disable termination when end value is attaigned (default on t_end is positive, but can be overriden )
  real_t t_end_epsilon = 0;
  CosmoManager cosmo_manager;

  IterationHandler(ConfigMap& configMap, const ScalarSimulationData& scalar_data )
  : output_frequency     ( "iter", configMap.getValue<int>("run", "output_frequency",       -1), scalar_data ),
    checkpoint_frequency    ( "iter", configMap.getValue<int>("run", "checkpoint_frequency",   -1), scalar_data ),
    loadbalance_frequency( "iter", configMap.getValue<int>("amr", "load_balancing_frequency",1000), scalar_data ),
    amr_frequency        ( "iter", configMap.getValue<int>("amr", "cycle_frequency",         1), scalar_data),
    iter_end             ( configMap.getValue<int>("run", "nstepmax",                1000) ),
    t_end_var            ( configMap.getValue<std::string>("run", "t_end_var", "time") ),
    t_end                ( configMap.getValue<real_t>("run", "tEnd", 0.0) ),
    use_t_end            ( configMap.getValue<bool>("run", "use_tEnd", t_end > 0) ),
    cosmo_manager        ( configMap )
  {
    // Translate output/checkpoint_expslice into
    if( configMap.hasValue("run", "output_expslice") || configMap.hasValue("run", "checkpoint_expslice")  )
    {
      real_t output_expslice = configMap.getValue<real_t>("run", "output_expslice", -1);
      real_t checkpoint_expslice = configMap.getValue<real_t>("run", "checkpoint_expslice", -1);
      if( output_expslice > 0 || checkpoint_expslice > 0)
      {
        std::string slice_var = configMap.getValue<std::string>("run", "output_slice_var", "aexp");
        if( slice_var != "aexp" )
          std::cout << "WARNING : run/checkpoint_expslice is set but run/output_slice_var != aexp. output/checkpoint_expslice ignored" << std::endl;
        else
        {
          real_t output_timeslice = configMap.getValue<real_t>("run", "output_timeslice", output_expslice);
          if( output_timeslice != output_expslice )
            std::cout << "WARNING : output_expslice ("<<output_expslice<<") is set but run/output_timeslice was already set to a different value. Using run/output_timeslice = " << output_timeslice << std::endl;

          real_t checkpoint_timeslice = configMap.getValue<real_t>("run", "checkpoint_timeslice", checkpoint_expslice);
          if( checkpoint_timeslice != checkpoint_expslice )
            std::cout << "WARNING : checkpoint_expslice ("<<checkpoint_expslice<<") is set but run/checkpoint_timeslice was already set to a different value. Using run/checkpoint_timeslice = " << checkpoint_timeslice << std::endl;
        }
      }
    }
    this->output_slice_var = configMap.getValue<std::string>("run", "output_slice_var", "time");
    this->output_timeslice     = Interval_trigger(output_slice_var, configMap.getValue<real_t>("run", "output_timeslice", -1), scalar_data);
    this->checkpoint_timeslice = Interval_trigger(output_slice_var, configMap.getValue<real_t>("run", "checkpoint_timeslice", -1), scalar_data);

    if( t_end_var == "aexp" )
    {
      this->t_end_var = "time";
      real_t aexp_end = this->t_end;
      this->t_end = cosmo_manager.expansionToTime( aexp_end );
    }
    else if( t_end_var != "time" )
      std::cout << "WARNING : can't correct dt to match t_end, possible overshoot. var=" << t_end_var << std::endl;

  }

  /// return true if end of simulation
  bool stop_criterion( const ScalarSimulationData& scalar_data )
  {
    int iter = scalar_data.get<int>("iter");
    real_t time = scalar_data.get<real_t>(t_end_var); // time may not be time, can be some other variable user for end

    bool stop_iter = iter_end > 0 && iter >= iter_end;
    bool stop_time = use_t_end    && time >= t_end - t_end_epsilon;

    return stop_iter || stop_time;
  }

  /// return true if snapshot output should be executed at this timestep
  bool output_trigger( const ScalarSimulationData& scalar_data )
  {
    // Always output first iteration
    bool first_iter = output_first_iter;
    output_first_iter = false;
    // Output at fixed frequency set by 'm_output_frequency'
    bool frequency_trigger = output_frequency.trigger( scalar_data );
    bool timeslice_trigger = output_timeslice.trigger( scalar_data );

    return first_iter || frequency_trigger || timeslice_trigger;
  }

  /// return true if checkpoint output should be executed at this timestep
  bool checkpoint_trigger( const ScalarSimulationData& scalar_data )
  {
    // Output at fixed frequency set by 'm_output_frequency'
    bool frequency_trigger = checkpoint_frequency.trigger( scalar_data );
    bool timeslice_trigger = checkpoint_timeslice.trigger( scalar_data );

    return frequency_trigger || timeslice_trigger;
  }

  /// return true if amr cycle should be executed at this timestep
  bool amr_cycle_trigger( const ScalarSimulationData& scalar_data )
  {
    return amr_frequency.trigger(scalar_data);
  }

  /// return true if loadbalancing should be executed at this timestep
  bool loadbalance_trigger( const ScalarSimulationData& scalar_data )
  {
    return loadbalance_frequency.trigger(scalar_data);
  }

  /// Correct dt value to avoid overshooting t_end
  void correct_dt_end( ScalarSimulationData& scalar_data )
  {
    if( use_t_end )
    {
      if( t_end_var == "time" ) // Keep check in constructor updated when adding cases
      {
        real_t time = scalar_data.get<real_t>("time");
        if (use_t_end && time + scalar_data.get<real_t>("dt") > t_end)
            scalar_data.get<real_t>("dt") = t_end - time;
      }
    }
  }

  /// Apply defore going to next iteration
  void next_iter( ScalarSimulationData& scalar_data )
  {
    scalar_data.get<int>("iter")++;
    scalar_data.get<real_t>("time")+=scalar_data.get<real_t>("dt");
    if( cosmo_manager.cosmo_run )
    {
      scalar_data.get<real_t>("aexp") = cosmo_manager.timeToExpansion(scalar_data.get<real_t>("time"));
      scalar_data.set<real_t>("time_physical", cosmo_manager.compute_physical_t(scalar_data.get<real_t>("aexp")));
    }
  }
};

/**
 * Main class to run Dyablo simulation
 **/
class DyabloTimeLoop{
private:
  std::shared_ptr<AMRmesh> init_amr_mesh( ConfigMap& configMap )
  {
    AMRmesh::Parameters p = AMRmesh::parse_parameters(configMap);
    return std::make_shared<AMRmesh>( p.dim, p.periodic, p.level_min, p.level_max,
                                      p.coarse_grid_size );
  }
public:
  /// Initialize e_int = e_tot - e_kin for the dual-energy formulation.
  void init_e_int_field( ConfigMap& configMap )
  {
    const int ndim_e_int = configMap.getValue<int>("mesh", "ndim", 3);
    enum VarIndex_eint { Irho, Ie_tot, Ie_int, Irho_vx, Irho_vy, Irho_vz };
    std::vector<UserData::FieldAccessor::FieldInfo> finfo = {
      {"rho", Irho}, {"e_tot", Ie_tot}, {"e_int", Ie_int},
      {"rho_vx", Irho_vx}, {"rho_vy", Irho_vy} };
    if( ndim_e_int == 3 ) finfo.push_back({"rho_vz", Irho_vz});
    UserData::FieldAccessor Ueint = U.getAccessor(finfo);
    m_foreach_cell.foreach_cell( "init_e_int", U.getShape(),
      KOKKOS_LAMBDA(const ForeachCell::CellIndex& iCell)
    {
      const real_t rho  = Ueint.at(iCell, Irho);
      const real_t rhou = Ueint.at(iCell, Irho_vx);
      const real_t rhov = Ueint.at(iCell, Irho_vy);
      const real_t rhow = (ndim_e_int == 3 ? Ueint.at(iCell, Irho_vz) : 0.0);
      const real_t ekin = (rho != 0 ? 0.5*(rhou*rhou + rhov*rhov + rhow*rhow)/rho : 0.0);
      Ueint.at(iCell, Ie_int) = Ueint.at(iCell, Ie_tot) - ekin;
    });
  }

  /**
   * Create ans initialize a simulation
   **/
  DyabloTimeLoop( ConfigMap& configMap )
  : m_communicator( GlobalMpiSession::get_comm_world() ),
    m_amr_mesh( init_amr_mesh( configMap ) ),
    m_foreach_cell( *m_amr_mesh, configMap ),
    U(configMap, m_foreach_cell)
  {
    timers.get("Init").start();

    // .ini : report legacy hydro/problem to run/initial_conditions
    if( configMap.hasValue("hydro", "problem") )
    {
      std::string hydro_problem = configMap.getValue<std::string>("hydro", "problem", "undefined");
      std::cout << "WARNING : hydro/problem is deprecated in .ini, use run/initial_conditions instead" << std::endl;
      configMap.getValue<std::vector<std::string>>("run", "initial_conditions", {hydro_problem});
    }

    // Passive scalars
    // Needs to be first so that n_passive_scalars is defined for the policies
    std::string passive_scalars_update_id = configMap.getValue<std::string>("passive_scalars", "update", "none");
    passive_scalars_names = configMap.getValue<std::vector<std::string>>("run", "passive_scalars_names", {});
    n_passive_scalars = configMap.getValue<int>("run", "n_passive_scalars", passive_scalars_names.size());
    if (n_passive_scalars == 0 && passive_scalars_update_id != "none") {
      std::cout << "WARNING : passive_scalars/update is not none but n_passive_scalars=0 ! Deactivating passive-scalars update" << std::endl;
      passive_scalars_update_id = "none";
    }
    this->passive_scalars_update = HyperbolicUpdateFactory::make_instance( passive_scalars_update_id,
      configMap,
      m_foreach_cell,
      timers
    );
    

    timers.get("initial_conditions").start();
    // Get initial conditions ids
    std::vector<std::string> initial_conditions_ids = configMap.getValue<std::vector<std::string>>("run", "initial_conditions");
    // Initialize cells
    {
      // Handle legacy run/restart_enabled option
      if( configMap.hasValue("run","restart_enabled") )
      {
        std::cout << "WARNING : run/restart_enabled is deprecated, use run/initial_conditions=restart,... instead" << std::endl;
        DYABLO_ASSERT_HOST_RELEASE( !configMap.getValue<bool>("run","restart_enabled") || initial_conditions_ids.end() != std::find( initial_conditions_ids.begin(), initial_conditions_ids.end(), "restart" ),
                                    "run/restart_enabled=ON but 'restart' is not in run/initial_conditions list" );
      }

      for( std::string init_name : initial_conditions_ids )
      {
        auto [init_name_base, configMap_copy] = getPluginIdAndConfigMap(init_name, configMap);

        std::unique_ptr<InitialConditions> initial_conditions =
          InitialConditionsFactory::make_instance(init_name_base,
            configMap_copy,
            m_foreach_cell,
            timers);
        initial_conditions->init( U );
      }
    }

    if( !U.has_field("rho") )
      U.new_fields({"rho"});
    timers.get("initial_conditions").stop();

    configMap.getValue<int>("mesh", "ndim", 3);

    this->m_nlog = configMap.getValue<int>("run", "nlog", 10);
    this->m_enable_output = configMap.getValue<bool>("run", "enable_output", true);
    this->m_enable_checkpoint = configMap.getValue<bool>("run", "enable_checkpoint", true);
    this->m_iter_start = configMap.getValue<int>("run", "iter_start", 0);

    this->cosmo_manager = std::make_unique<CosmoManager>( configMap );
    real_t t0_default = 0;
    if( cosmo_manager->cosmo_run )
    {
      t0_default = cosmo_manager->expansionToTime( cosmo_manager->a_start );
      m_scalar_data.set("aexp", cosmo_manager->a_start);
      m_scalar_data.set<real_t>("time_physical", cosmo_manager->compute_physical_t(m_scalar_data.get<real_t>("aexp")));
    }
    else
    {
      m_scalar_data.set("aexp", 1.0);
      real_t astart = configMap.getValue<real_t>("cosmology",  "aStart",  1.0);
      DYABLO_ASSERT_HOST_RELEASE( astart == 1.0, "cosmology is disabled but cosmology/astart = " << astart << " != 1" );
    }

    this->m_scalar_data.set("iter", m_iter_start);
    {
      real_t t0 = configMap.getValue<real_t>("run", "tStart", t0_default);
      this->m_scalar_data.set("time", t0);
    }

    this->m_loadbalance_coherent_levels = configMap.getValue<int>("amr", "loadbalance_coherent_levels", 3);

    std::string gravity_solver_id = configMap.getValue<std::string>("gravity", "solver", "none");
    {
      auto [id_base, configMap_copy] = getPluginIdAndConfigMap(gravity_solver_id, configMap);
      this->gravity_solver = GravitySolverFactory::make_instance( id_base,
          configMap_copy,
          m_foreach_cell,
          timers
        );
    }
    if( this->gravity_solver )
      m_gravity_type = configMap.getValue<GravityType>("gravity", "gravity_type", GRAVITY_NONE);
    else
      m_gravity_type = GRAVITY_NONE;

    std::string gravity_update_id = configMap.getValue<std::string>("gravity", "hydro_update", m_gravity_type==GRAVITY_NONE?"none":"HydroUpdate_gravity");
    {
      auto [id_base, configMap_copy] = getPluginIdAndConfigMap(gravity_update_id, configMap);
      this->gravity_update = HyperbolicUpdateFactory::make_instance( id_base,
          configMap_copy,
          m_foreach_cell,
          timers
        );
    }

    this->m_iteration_handler = std::make_unique<IterationHandler>(configMap, m_scalar_data);

    std::string godunov_updater_id = configMap.getValue<std::string>("hydro", "update", "HydroUpdate_hancock");
    this->has_mhd = godunov_updater_id.find("MHD") != std::string::npos;
    this->is_glm  = godunov_updater_id.find("GLM") != std::string::npos;


    {
      int hydro_ghost_count;
      if( godunov_updater_id.find("oneneighbor") != std::string::npos )
        hydro_ghost_count = 2; // Could be 1 but other kernels may need 2
      else if( godunov_updater_id.find("hancock") != std::string::npos )
        hydro_ghost_count = 4;
      else
        hydro_ghost_count = 2;

      this->ghost_count = std::min( {U.getShape().bx, U.getShape().by, (uint32_t)hydro_ghost_count} );
    }



    {
      auto [id_base, configMap_copy] = getPluginIdAndConfigMap(godunov_updater_id, configMap);
      this->godunov_updater = HyperbolicUpdateFactory::make_instance( id_base,
        configMap_copy,
        this->m_foreach_cell,
        timers
      );
    }

    // Dual-energy formulation : the Hydro states carry the internal energy e_int.
    // Create it if it does not exist, and initialize it to E_tot - E_kin unless it comes from a restart.
    if( this->godunov_updater && !this->has_mhd )
    {
      const bool has_restart_ic =
        initial_conditions_ids.end() != std::find(initial_conditions_ids.begin(), initial_conditions_ids.end(), "restart") ||
        initial_conditions_ids.end() != std::find(initial_conditions_ids.begin(), initial_conditions_ids.end(), "tiled_restart");

      const bool need_create = !U.has_field("e_int");
      if( need_create )
        U.new_fields({"e_int"});

      if( !has_restart_ic || need_create )
        init_e_int_field( configMap );
    }

    const auto& make_and_push = [&]( const std::string& id, auto& container) {
      auto [id_base, configMap_copy] = getPluginIdAndConfigMap(id, configMap);

      container.push_back(ParticleUpdateFactory::make_instance( id_base,
        configMap_copy,
        this->m_foreach_cell,
        timers
      ));
    };

    std::vector<std::string> particle_position_updater_ids = configMap.getValue<std::vector<std::string>>("particles", "update_position", {});
    for (auto &particle_position_updater_id: particle_position_updater_ids)
      make_and_push(particle_position_updater_id, this->particle_position_updaters);

    std::vector<std::string> particle_update_density_ids = configMap.getValue<std::vector<std::string>>("particles", "update_density", {});
    for (auto &particle_update_density_id: particle_update_density_ids)
      make_and_push(particle_update_density_id, this->particle_update_densities);


    std::vector<std::string> particle_spawn_ids = configMap.getValue<std::vector<std::string>>("particles", "spawn", {});
    for (auto &particle_spawn_id: particle_spawn_ids)
        make_and_push(particle_spawn_id, this->particle_spawns);

    std::vector<std::string> particle_update_source_term_ids = configMap.getValue<std::vector<std::string>>("particles", "source_term", {});
    for (auto &particle_update_source_term_id: particle_update_source_term_ids)
      make_and_push(particle_update_source_term_id, this->particle_source_updaters);

    std::string mapUserData_id = configMap.getValue<std::string>("amr", "remap", "MapUserData_mean");
    {
      auto [id_base, configMap_copy] = getPluginIdAndConfigMap(mapUserData_id, configMap);
      this->mapUserData = MapUserDataFactory::make_instance( id_base,
        configMap_copy,
        this->m_foreach_cell,
        timers
      );
    }

    std::string iomanager_id = configMap.getValue<std::string>("output", "backend", "IOManager_hdf5");
    if( m_enable_output )
    {
      auto [id_base, configMap_copy] = getPluginIdAndConfigMap(iomanager_id, configMap);
      this->io_manager = IOManagerFactory::make_instance( id_base,
        configMap_copy,
        m_foreach_cell,
        timers
      );
    }

    std::string iomanager_checkpoint_id = configMap.getValue<std::string>("output", "checkpoint", "IOManager_checkpoint");
    if( m_enable_checkpoint )
    {
      auto [id_base, configMap_copy] = getPluginIdAndConfigMap(iomanager_checkpoint_id, configMap);
      this->io_manager_checkpoint = IOManagerFactory::make_instance( id_base,
        configMap_copy,
        m_foreach_cell,
        timers
      );
    }

    std::vector<std::string> compute_dt_ids = configMap.getValue<std::vector<std::string>>("dt", "dt_kernel", {"Compute_dt_hydro"});
    DYABLO_ASSERT_HOST_RELEASE(compute_dt_ids.size() > 0, "dt_kernel should not be empty !");
    for (auto &compute_dt_id: compute_dt_ids) {
      auto [compute_dt_id_base, configMap_copy] = getPluginIdAndConfigMap(compute_dt_id, configMap);

      this->compute_dt.push_back(Compute_dtFactory::make_instance( compute_dt_id_base,
        configMap_copy,
        m_foreach_cell,
        timers
      ));
    }
    m_scalar_data.set<real_t>("dt", 1.0); // Setting initial value for dt to avoid problems with MHD kernels

    // Timestep of the radiation and of the source terms, to subcycle them during the hydro timestep
    std::string rad_compute_dt_id = configMap.getValue<std::string>("rad", "dt_kernel", "none");
    {
      auto [id_base, configMap_copy] = getPluginIdAndConfigMap(rad_compute_dt_id, configMap);
      this->rad_compute_dt = Compute_dtFactory::make_instance( id_base,
        configMap_copy,
        m_foreach_cell,
        timers
      );
    }
    // Limits the hydro timestep
    this->rad_max_substeps = configMap.getValue<int>("rad", "max_substeps", 10);
    // Particle updates to run before each radiation substep (emission of photons)
    std::vector<std::string> rad_particle_source_ids = configMap.getValue<std::vector<std::string>>("rad", "particle_source_term", {});
    for (auto &rad_particle_source_id: rad_particle_source_ids)
      make_and_push(rad_particle_source_id, this->rad_particle_source_updaters);

    std::vector<std::string> refine_condition_ids = configMap.getValue<std::vector<std::string>>("amr", "markers_kernel", {"RefineCondition_second_derivative_error"});
    if (!(refine_condition_ids.size() == 1 && refine_condition_ids[0] == "none")) {
      auto [id_base, configMap_copy] = getPluginIdAndConfigMap("RefineCondition_multiple", configMap);
      // Instanciates and merges every condition listed in amr/markers_kernel
      this->refine_condition = RefineConditionFactory::make_instance( id_base,
        configMap_copy,
        m_foreach_cell,
        timers
      );
    } else {
      this->refine_condition = RefineConditionFactory::make_instance( "none",
        configMap,
        m_foreach_cell,
        timers
      );
    }

    std::string viscosity_updater_id = configMap.getValue<std::string>("viscosity", "update", "none");
    if (viscosity_updater_id != "none") {
      auto [id_base, configMap_copy] = getPluginIdAndConfigMap(viscosity_updater_id, configMap);
      this->viscosity_updater = ParabolicUpdateFactory::make_instance( id_base,
        configMap_copy,
        m_foreach_cell,
        timers,
        PARABOLIC_VISCOSITY
      );
    }
    std::string tc_updater_id = configMap.getValue<std::string>("thermal_conduction", "update", "none");
    if (tc_updater_id != "none") {
      auto [id_base, configMap_copy] = getPluginIdAndConfigMap(tc_updater_id, configMap);
      this->thermal_conduction_updater = ParabolicUpdateFactory::make_instance( id_base,
        configMap_copy,
        m_foreach_cell,
        timers,
        PARABOLIC_THERMAL_CONDUCTION
      );
    }

    std::vector<std::string> source_updater_ids = configMap.getValue<std::vector<std::string>>("source_terms", "updates", {});
    for (auto source_updater_id: source_updater_ids) {
      auto [id_base, configMap_copy] = getPluginIdAndConfigMap(source_updater_id, configMap);
      this->source_updaters.push_back(SourceUpdateFactory::make_instance( id_base,
        configMap_copy,
        m_foreach_cell,
        timers
      ));
    }

    {
      std::vector<std::string> rad_updaters_ids = configMap.getValue<std::vector<std::string>>("rad", "update", {});
      std::set<std::string> all_groups;
      for (auto rad_updater_id: rad_updaters_ids) {
        auto [id_base, configMap_copy] = getPluginIdAndConfigMap(rad_updater_id, configMap);
        std::string group_name = configMap_copy.getValue<std::string>("rad", "group_name", "rad");
        this->rad_updaters.push_back({
          group_name,
          HyperbolicUpdateFactory::make_instance( id_base,
            configMap_copy,
            m_foreach_cell,
          timers)
        });
        DYABLO_ASSERT_HOST_RELEASE( all_groups.find(group_name) == all_groups.end(), "Multiple rad updaters have the same group_name=`" << group_name << "`. Please set a different [rad:<uid>]/group_name for each rad updater." );
        all_groups.insert(group_name);
      }

      // Make sure none is called `rad`, unless there is only one
      if (all_groups.size() > 1)
        DYABLO_ASSERT_HOST_RELEASE( all_groups.find("rad") == all_groups.end(), "Multiple rad updaters defined but one of them has no group_name. Please set [rad:<uid>]/group_name for each rad updater." );
    }


    // Sanity check : No sense in doing parabolic update without hydro
    DYABLO_ASSERT_HOST_RELEASE(godunov_updater || !viscosity_updater, "Cannot have viscosity without hydro !");
    DYABLO_ASSERT_HOST_RELEASE(godunov_updater || !thermal_conduction_updater, "Cannot have thermal conduction without hydro !");

    int rank = m_communicator.MPI_Comm_rank();
    if (rank==0) {
      std::cout << "##########################" << "\n";
      std::cout << "Godunov updater    : " << godunov_updater_id << std::endl;
      std::cout << "IO Manager         : " << iomanager_id << std::endl;
      std::cout << "Gravity solver     : " << gravity_solver_id << std::endl;
      std::cout << "Initial conditions : " ;
        for( const std::string& id : initial_conditions_ids )
          std::cout << "`" << id << "` ";
      std::cout << std::endl;
      std::cout << "Refine condition   : ";
        for( const std::string& id : refine_condition_ids )
          std::cout << "`" << id << "` ";
        std::cout << std::endl;
      std::cout << "Compute dt         : ";
        for( const std::string& id : compute_dt_ids )
          std::cout << "`" << id << "` ";
        std::cout << std::endl;
      if (viscosity_updater_id != "none")
        std::cout << std::endl << "Viscosity solver : " << viscosity_updater_id << std::endl;
      if (tc_updater_id != "none")
        std::cout << "Thermal conduction solver : " << tc_updater_id << std::endl;
      std::cout << "Source Terms : ";
      for(const std::string &id : source_updater_ids )
        std::cout << "`" << id << "` ";
      std::cout << std::endl;
      if (n_passive_scalars > 0)
        std::cout << "Passive scalars in simulation : " << n_passive_scalars << std::endl;
      std::cout << "##########################" << std::endl;
    }

    std::ofstream out_ini("last.ini" );
    configMap.output( out_ini );

    timers.get("Init").stop();
  }

  static int interrupted;
  static void interrupt_handler( int sig )
  {
    if( !interrupted )
    {
      std::cout << "Signal " << sig << " : ending simulation..." << std::endl;
      interrupted = true;
    }
    else
    {
      std::cout << "Signal " << sig << " : killing simulation!" << std::endl;
      raise(SIGABRT);
    }
  }

  void timer_file(Timers& timers)
  {
    dyablo::MpiComm mpi_comm = dyablo::GlobalMpiSession::get_comm_world();
    int tag = 10;

    std::vector<std::string> names;
    std::vector<real_t> cpu_times_local;

    timers.get_timers( names, cpu_times_local );

    if( mpi_comm.MPI_Comm_rank() != 0 )
      mpi_comm.MPI_Send(cpu_times_local.data(), cpu_times_local.size(), 0, tag);
    else
    {
      std::ofstream out("timers.txt");
      out << "Rank";
      for( const std::string& name : names )
      {
        out << " ; " << name;
      }
      out << std::endl;
      out << 0;
      for( real_t time : cpu_times_local )
      {
        out << " ; " << time;
      }
      out << std::endl;
      for( int r=1; r<mpi_comm.MPI_Comm_size(); r++ )
      {
        std::vector<real_t> cpu_times_remote(cpu_times_local.size());
        mpi_comm.MPI_Recv(cpu_times_remote.data(), cpu_times_remote.size(), r, tag);
        out << r;
        for( real_t time : cpu_times_remote )
        {
          out << " ; " << time;
        }
        out << std::endl;
      }
    }
  }

  /**
   * Run the simulation for multiple timesteps until a stop condition is met
   **/
  void run()
  {
    

    // Stop simulation when recieving SIGINT
    // NOTE : mpirun catches SIGINT and forwards SIGTERM to child process
    // NOTE : scancel sends SIGTERM by default, you can use 'scancel -s INT'
    signal( SIGINT, interrupt_handler );
    bool finished = false;
    while( !finished )
    {
      timers.get("TimeLoop").start();
      step();      
      timers.get("TimeLoop").stop();
      int any_interrupted;
      m_communicator.MPI_Allreduce(&interrupted, &any_interrupted, 1, MpiComm::MPI_Op_t::LOR);
      finished = m_iteration_handler->stop_criterion( m_scalar_data ) || any_interrupted;
    }
    signal( SIGINT, SIG_DFL );

    

    // Always output after last iteration
    timers.get("outputs").start();
    if( m_enable_output )
      io_manager->save_snapshot(U, m_scalar_data);
    timers.get("outputs").stop();
    timers.get("checkpoint").start();
    if( m_enable_checkpoint )
      io_manager_checkpoint->save_snapshot(U, m_scalar_data);
    timers.get("checkpoint").stop();

    int rank = m_communicator.MPI_Comm_rank();
    if ( rank == 0 )
    {
      std::cout << "Final ";
      m_scalar_data.print();

      timers.print();

      // Todo : count cell updates
      //real_t t_tot   = timers.get("total").elapsed(Timers::Timer::Elapsed_mode_t::ELAPSED_CPU);
      // printf("Perf             : %5.3f number of Mcell-updates/s\n",
      //       1.0 * m_total_num_cell_updates * (bx*by*bz) / t_tot * 1e-6);

      // printf("Total number of cell-updates : %ld\n",
      //       m_total_num_cell_updates * (bx*by*bz));
    }
    timer_file(timers);

  }

  /**
   * Run one timestep of the simulation
   **/
  void step()
  {
    // Write output files
    {
      timers.get("outputs").start();
      if( m_enable_output && m_iteration_handler->output_trigger(m_scalar_data) )
      {
        int rank = m_communicator.MPI_Comm_rank();
        if( rank == 0 )
        {
          std::cout << "Output: ";
          m_scalar_data.print();
        }
        io_manager->save_snapshot(U, m_scalar_data);
      }
      timers.get("outputs").stop();
    }

    // Write checkpoint
    {
      timers.get("checkpoint").start();
      if( m_enable_checkpoint && m_iteration_handler->checkpoint_trigger(m_scalar_data) )
      {
        int rank = m_communicator.MPI_Comm_rank();
        if( rank == 0 )
        {
          std::cout << "Checkpoint: ";
          m_scalar_data.print();
        }
        io_manager_checkpoint->save_snapshot(U, m_scalar_data);
      }
      timers.get("checkpoint").stop();
    }

    // Compute new dt
    int n_rad_substeps = 1;
    {
      timers.get("dt").start();
      // Getting the smallest timestep according to all the given kernels
      real_t dt = std::numeric_limits<real_t>::max();
      for (auto &dt_kernel: compute_dt) {
        dt_kernel->compute_dt( U, m_scalar_data );
        const real_t loc_dt = m_scalar_data.get<real_t>("dt");
        dt = std::min(dt, loc_dt);
      }

      m_scalar_data.set("dt", dt);

      // correct dt if end of simulation
      m_iteration_handler->correct_dt_end(m_scalar_data);
      dt = m_scalar_data.get<real_t>("dt");

      // Split the timestep in substeps for the radiation and the source terms
      if( rad_compute_dt )
      {
        rad_compute_dt->compute_dt( U, m_scalar_data );
        const real_t dt_rad = m_scalar_data.get<real_t>("dt");
        n_rad_substeps = std::min<real_t>( rad_max_substeps, std::ceil( dt / dt_rad ) );
        dt = std::min( dt, n_rad_substeps * dt_rad );
        m_scalar_data.set("dt", dt);
      }

      timers.get("dt").stop();
    }

    // Log iteration
    { // Todo make a logger
      int rank = m_communicator.MPI_Comm_rank();
      if( m_scalar_data.get<int>("iter") % m_nlog == 0 )
      {
        if( rank == 0 )
        {
          m_scalar_data.print();
          if( rad_compute_dt )
            std::cout << "Radiation substeps : " << n_rad_substeps << std::endl;
        }

        uint32_t nbOcts = m_amr_mesh->getNumOctants();
        uint32_t nbGhosts = m_amr_mesh->getNumGhosts();
        std::cout << "Mesh - rank " << rank << " octs : " << nbOcts << " (" << nbGhosts << ")" << std::endl;
      }
    }


    GhostCommunicator ghost_comm(*m_amr_mesh, U.getShape(), ghost_count, false, m_communicator);

    auto communicate_ghosts = [&]<typename T = real_t>(std::vector< std::string > exchange_vars, T = {})
    {
      std::vector<UserData::FieldAccessor::FieldInfo> field_info;
      int nvars = exchange_vars.size();
      if (nvars == 0)
        return;
      for(int i=0; i<nvars; i++)
        field_info.push_back( {exchange_vars[i],i} );
      auto Uexchange = U.getAccessor<T, DYNAMIC_FIELD_COUNT>(field_info);
      ghost_comm.exchange_ghosts( Uexchange );
    };


    if (m_gravity_type & GRAVITY_FIELD) {
      if( !U.has_field("gx") )
        U.new_fields({"gx", "gy", "gz"});
      if( !U.has_field("gphi") )
        U.new_fields({"gphi"});
    }

    //U.exchange_ghosts( ghost_comm );
    std::vector<std::string> fields_to_exchange;
    if( godunov_updater )
    {
      fields_to_exchange.push_back("rho");
      fields_to_exchange.push_back("e_tot");
      if( !this->has_mhd )
        fields_to_exchange.push_back("e_int"); // dual-energy internal energy (Hydro state)
      fields_to_exchange.push_back("rho_vx");
      fields_to_exchange.push_back("rho_vy");
      fields_to_exchange.push_back("rho_vz");
    }
    if( this->has_mhd )
    {
      fields_to_exchange.push_back("Bx");
      fields_to_exchange.push_back("By");
      fields_to_exchange.push_back("Bz");
      if (this->is_glm)
        fields_to_exchange.push_back({"psi"});
    }
    if (m_gravity_type & GRAVITY_FIELD)
    {
      fields_to_exchange.push_back("gphi");
    }

    // Exchanged at each radiation substep
    std::vector<std::string> rad_fields;
    for (auto &[group_name, rad_updater] : rad_updaters) {
      const std::string suffix = (group_name == "rad" ? "" : "_" + group_name);
      rad_fields.push_back("e_rad" + suffix);
      rad_fields.push_back("fx_rad" + suffix);
      rad_fields.push_back("fy_rad" + suffix);
      rad_fields.push_back("fz_rad" + suffix);
    }

    timers.get("MPI ghosts").start();
    communicate_ghosts( fields_to_exchange );
    communicate_ghosts( passive_scalars_names, passive_scalar_t{} );
    timers.get("MPI ghosts").stop();

    // Update gravity
    if( gravity_solver )
    {
      if( !particle_update_densities.empty() )
      {
        // Create new field containing total mass
        U.new_fields({"rho_g"});

        enum VarIndex_density { IRho, IRhoG };
        auto Urho = U.getAccessor({{"rho", IRho}, {"rho_g", IRhoG}});
        m_foreach_cell.foreach_cell("DyabloTimeLoop::copy_gas_density", U.getShape(),
          KOKKOS_LAMBDA(const ForeachCell::CellIndex& iCell)
        {
          Urho.at(iCell, IRhoG) = Urho.at(iCell, IRho);
        });

        for (auto &particle_update_density : particle_update_densities)
          particle_update_density->update( U, m_scalar_data );

        U.move_field("rho_bak", "rho");
        U.move_field("rho", "rho_g");
        timers.get("MPI ghosts").start();
        communicate_ghosts({"rho"});
        timers.get("MPI ghosts").stop();
      }

      gravity_solver->update_gravity_field(U, m_scalar_data);

      // Maybe put this only in CIC move since we don't need it for NGP
      timers.get("MPI ghosts").start();
      communicate_ghosts( {"gx", "gy", "gz"} );
      timers.get("MPI ghosts").stop();

      // Restore rho before projection (only if particle projection)
      if( !particle_update_densities.empty() )
      {
        U.move_field("rho_g", "rho");
        U.move_field("rho", "rho_bak");
        U.delete_field("rho_g");
      }
    }

    // Move particles
    if( !particle_position_updaters.empty() )
    {
      for (auto &updater : particle_position_updaters)
        updater->update( U, m_scalar_data );
      // Each updater can move a different array (e.g. ParticleUpdate_CIC_move:<uid>)
      U.distributeAllParticles();
    }

    // Update hydro
    if( godunov_updater )
    {
      U.new_fields({"rho_next", "e_tot_next", "rho_vx_next", "rho_vy_next", "rho_vz_next"});
      if( !this->has_mhd )
        U.new_fields({"e_int_next"}); // dual-energy internal energy (Hydro state)
      // TODO automatic new fields according to kernel
      if( this->has_mhd ) {
        U.new_fields({"Bx_next", "By_next", "Bz_next"});
        if (this->is_glm)
          U.new_fields({"psi_next"});
      }

      if ( n_passive_scalars > 0 ) 
      {
        std::set<std::string> passive_set;
        for (auto &name: passive_scalars_names)
          passive_set.insert(name + "_next");
        U.new_fields<passive_scalar_t>(passive_set);
      }

      godunov_updater->update( U, m_scalar_data );

      if (passive_scalars_update && n_passive_scalars > 0) 
      {        
        passive_scalars_update->update(U,m_scalar_data);
      }

      if(gravity_update)
        gravity_update->update( U, m_scalar_data );

      if ( viscosity_updater )
        viscosity_updater->update( U, m_scalar_data );
      if ( thermal_conduction_updater )
        thermal_conduction_updater->update( U, m_scalar_data );

      // Radiation and source terms, starting from the hydro state at the end of the timestep
      const real_t dt = m_scalar_data.get<real_t>("dt");
      m_scalar_data.set<real_t>("dt", dt/n_rad_substeps);
      for (int substep=0; substep < n_rad_substeps; ++substep)
      {
        m_scalar_data.set<int>("rad_substep", substep);

        for (auto &rad_particle_source_updater : rad_particle_source_updaters)
          rad_particle_source_updater->update( U, m_scalar_data );

        timers.get("MPI ghosts").start();
        communicate_ghosts( rad_fields );
        timers.get("MPI ghosts").stop();

        std::set<std::string> rad_fields_next;
        for (auto &name : rad_fields)
          rad_fields_next.insert(name + "_next");
        U.new_fields(rad_fields_next);

        for (auto &[group_name, rad_updater] : rad_updaters)
          rad_updater->update( U, m_scalar_data );

        for (auto &source_updater : source_updaters)
          source_updater->update( U, m_scalar_data );

        for (auto &name : rad_fields)
          U.move_field( name, name + "_next" );
      }
      m_scalar_data.set<real_t>("dt", dt);

      U.move_field( "rho", "rho_next" );
      U.move_field( "e_tot", "e_tot_next" );
      if( !this->has_mhd )
        U.move_field( "e_int", "e_int_next" ); // dual-energy internal energy (Hydro state)
      U.move_field( "rho_vx", "rho_vx_next" );
      U.move_field( "rho_vy", "rho_vy_next" );
      U.move_field( "rho_vz", "rho_vz_next" );
      if( this->has_mhd )
      {
        U.move_field( "Bx", "Bx_next" );
        U.move_field( "By", "By_next" );
        U.move_field( "Bz", "Bz_next" );
        if (this->is_glm)
          U.move_field( "psi", "psi_next" );
      }

      if ( n_passive_scalars > 0 ) {
        for (auto &name : passive_scalars_names)
          U.move_field<passive_scalar_t>( name, name + "_next");
      }
    }

    for (auto &particle_spawn : particle_spawns)
      particle_spawn->update( U, m_scalar_data );

    // Particle source terms
    for (auto &particle_source_updater : particle_source_updaters)
      particle_source_updater->update( U, m_scalar_data );

    m_iteration_handler->next_iter(m_scalar_data);

    if (m_gravity_type & GRAVITY_FIELD)
    {
      // U.delete_field("gx");
      // U.delete_field("gy");
      // U.delete_field("gz");
    }

    // AMR cycle
    {
      if( m_iteration_handler->amr_cycle_trigger(m_scalar_data) )
      {
        timers.get("AMR").start();

        timers.get("MPI ghosts").start();
        std::vector<std::string> all_fields;
        for (auto field : U.getEnabledFields())
          all_fields.push_back(field);
        communicate_ghosts( all_fields );
        if( !std::is_same_v<real_t, float> && U.nbFields<float>() > 0 ) // float fields also need ghosts to be remapped (MapUserData_linear)
        {
          std::vector<UserData::FieldAccessor::FieldInfo> float_fields;
          for (auto field : U.getEnabledFields<float>())
            float_fields.push_back( {field, (int)float_fields.size()} );
          ghost_comm.exchange_ghosts( U.getAccessor<float, DYNAMIC_FIELD_COUNT>(float_fields) );
        }
        timers.get("MPI ghosts").stop();

        if (refine_condition) {
          timers.get("AMR: Mark cells").start();
          refine_condition->mark_cells( U, m_scalar_data );
          timers.get("AMR: Mark cells").stop();
        }

        // Backup old mesh
        mapUserData->save_old_mesh(U);

        timers.get("AMR: adapt").start();
        // 1. adapt mesh with mapper enabled
        m_amr_mesh->adapt();
        // Verify that adapt() doesn't need another iteration (expensive : only debug)
        timers.get("AMR: adapt").stop();

        // Resize and fill U with copied/interpolated/extrapolated data
        timers.get("AMR: remap userdata").start();
        mapUserData->remap(U);
        
        timers.get("AMR: remap userdata").stop();

        U.distributeAllParticles();

        timers.get("AMR").stop();
      }
    }

    //Load Balancing
    {
      if( m_iteration_handler->loadbalance_trigger(m_scalar_data)  )
      {
        timers.get("AMR: load-balance").start();

        m_amr_mesh->loadBalance_userdata(m_loadbalance_coherent_levels, U);
        U.distributeAllParticles();

        timers.get("AMR: load-balance").stop();
      }
    }
  }

private:
  // Simulation parameters
  int m_nlog; //! Timestep log frequency
  bool m_enable_output; //! Enable vizualization output and output at least at beginning and end of simulation
  bool m_enable_checkpoint; //! Enable checkpoint output and output at least at beginning and end of simulation

  GravityType m_gravity_type;

  int m_iter_start; //! First iteration (for restart)

  ScalarSimulationData m_scalar_data;

  MpiComm m_communicator;
  std::shared_ptr<AMRmesh> m_amr_mesh;
  ForeachCell m_foreach_cell;
  UserData U;
  int m_loadbalance_coherent_levels;

  using CellArray = ForeachCell::CellArray_global_ghosted;

  std::unique_ptr<IterationHandler> m_iteration_handler;
  std::vector<std::unique_ptr<Compute_dt>> compute_dt;
  std::unique_ptr<RefineCondition> refine_condition;
  std::unique_ptr<HyperbolicUpdate> godunov_updater;
  std::vector<std::pair<std::string, std::unique_ptr<HyperbolicUpdate>>> rad_updaters;
  std::unique_ptr<Compute_dt> rad_compute_dt;
  int rad_max_substeps;
  std::vector<std::unique_ptr<ParticleUpdate>> rad_particle_source_updaters;
  std::unique_ptr<HyperbolicUpdate> passive_scalars_update;
  bool has_mhd, is_glm; // TODO : remove this
  int ghost_count; // TODO : remove this
  std::vector<std::unique_ptr<ParticleUpdate>> particle_position_updaters;
  std::vector<std::unique_ptr<ParticleUpdate>> particle_update_densities;
  std::vector<std::unique_ptr<ParticleUpdate>> particle_spawns;
  std::unique_ptr<MapUserData> mapUserData;
  std::unique_ptr<IOManager> io_manager, io_manager_checkpoint;
  std::unique_ptr<GravitySolver> gravity_solver;
  std::unique_ptr<HyperbolicUpdate> gravity_update;

  std::unique_ptr<CosmoManager> cosmo_manager;

  std::unique_ptr<ParabolicUpdate> thermal_conduction_updater;
  std::unique_ptr<ParabolicUpdate> viscosity_updater;
  std::vector<std::unique_ptr<SourceUpdate>> source_updaters;
  std::vector<std::unique_ptr<ParticleUpdate>> particle_source_updaters;

  int n_passive_scalars;
  std::vector<std::string> passive_scalars_names;

  Timers timers;
};

int DyabloTimeLoop::interrupted = false;


} // namespace dyablo
