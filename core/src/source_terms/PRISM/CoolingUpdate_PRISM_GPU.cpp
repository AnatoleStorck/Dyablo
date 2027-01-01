#include "../SourceUpdate_base.h"
#include "hyperbolic/policy/HyperbolicPolicy_Hydro.h"
#include "utils/misc/CellRandom.h"
#include "utils/units/Units.h"
#include "utils/config/rad_groups.h"
#include "passive_scalars/passive_scalar_type.h"
#include "passive_scalars/ion_network.h"
#include <Kokkos_Sort.hpp>

#if defined(__APPLE__)
// gizmo_rtz calls exp10, a glibc extension: macOS's libm only has __exp10
inline double exp10(double x) { return __exp10(x); }
#endif

#include "gizmo_rtz/dyablo_api_GPU.cpp"

using namespace prism_gpu;


namespace dyablo {
constexpr bool constant_temperature = false;
constexpr bool include_H2 = true;
constexpr bool include_CO = true;
constexpr bool rt_advect = true;
constexpr bool include_self_shielding = true;

using RTZ_type = RTZ<constant_temperature,include_H2,include_CO,rt_advect,include_self_shielding>;

// Per-cell solver state persisted in global memory between the split
// step-kernels of the subcycle driver (one slot per cell of the current
// batch; the larger CompactIonData part lives in its own pool).
struct PrismCellState {
  SubcycleState sub;
  std::array<double, N_GROUPS> N_PHOT;     // committed photon densities
  std::array<double, N_GROUPS> N_PHOT0;    // photon densities at hydro-step start
                                           // (reference scale for rad_residual_floor)
  Array2D_RT F_PHOT;                       // committed photon fluxes
  std::array<double, N_GROUPS> N_phot_new; // radiation step -> commit
  std::array<double, N_GROUPS> phot_att;   // radiation step -> commit (flux attenuation)
  std::array<double, N_GROUPS> dNpdt;      // rt_smooth: operator-split RT increments,
  Array2D_RT dFpdt;                        // injected during the subcycle (zero when off)
  double nCO;        // committed CO number density
  double loc_rho;    // pre-depletion mass density [amu/cm^3]
  double dx_cm;      // cell size [cm]
  double dust_ratio; // dust-to-gas mass ratio over the MW value
  double ss_factor;  // self-shielding factor
  double cool_rate_pair[2]; // slots for the two all_cooling evaluations
                            // (cooling_rate_lane in the main loop; the
                            // team-shared cooling_step_team in the tail)
};

/**
 * @brief PRISM cooling module (https://arxiv.org/abs/2211.04626)
 *
 * Split-kernel variant: the thermochemistry subcycle loop runs on the host,
 * and each physics step (prep+radiation, cooling, molecules, ions, commit) is
 * launched as its own kernel over the still-active cells, so each step gets
 * compiled and optimized independently instead of as one monolithic kernel.
 * Each cell keeps its own adaptive subcycle timestep; cells that have
 * integrated to the full hydro dt are compacted out of the active list.
 */
template< typename Policy >
class CoolingUpdate_PRISM_GPU : public SourceUpdate
{
private:
  using PhotonNumberDensity = Units::PhotonNumberDensity;
  using PhotonFlux          = Units::PhotonFlux;

  ForeachCell& foreach_cell;
  Timers& timers;

  typename Policy::Params policy_params;
  bool dual_energy; // if true, thermal pressure comes from e_int

  bool cosmo_run;
  std::string data_path;

  // Information about network
  std::vector<std::string> ions;
  std::vector<std::string> passive_fields; // f<ion> mass density of each ion, indexed by ions2passive
  std::array<int, MAX_ELEMENTS> nions_and_molecules{};
  std::array<int, MAX_ELEMENTS> ions2passive{};

  // RT groups : photon density field of each radiation updater of rad/update
  std::vector<std::string> e_rad_fields;

  real_t c_rad;
  real_t c_tilde;

  real_t T_blackbody;

  bool include_HM12_UVB;
  real_t UV_background_G0;

  bool sort_cells_by_cost;
  int tail_pass_cfg;
  bool verbose;
  int max_substeps;
  int batch_size;
  real_t rad_residual_floor;
  bool rt_smooth;

  // Solver-state pools for the split-kernel driver, cached across update() calls
  Kokkos::View<PrismCellState*> cell_state_pool;
  Kokkos::View<CompactIonData*> ion_state_pool;
  Kokkos::View<double*> ddt_pool, total_time_pool;
  Kokkos::View<int*> iterations_pool;
  Kokkos::View<uint8_t*> done_pool;
  Kokkos::View<uint32_t*> active_list_pool, active_list_next_pool;

  // Straggler pools. Cells that survive handoff_pass split passes are copied
  // out of their batch's pools into these, so the long sparse tail of the
  // subcycle is run ONCE over the survivors of every batch instead of being
  // re-run per batch. Only a few percent of cells get this far, so these are
  // small next to the per-batch pools.
  Kokkos::View<PrismCellState*> str_cell_state;
  Kokkos::View<CompactIonData*> str_ion_state;
  Kokkos::View<double*> str_ddt, str_total_time;
  Kokkos::View<int*> str_iterations;
  Kokkos::View<uint8_t*> str_done;
  Kokkos::View<uint32_t*> str_active, str_active_next;
  Kokkos::View<ForeachCell::CellIndex*> str_cells;
  uint32_t str_capacity = 0;
  int handoff_pass_cfg;
  int ions_team_threshold_cfg;
  int ions_team_size_cfg;

  RTZ_type rtz_solver;

public:
  using PrimState = typename Policy::PrimState;
  using ConsState = typename Policy::ConsState;

  CoolingUpdate_PRISM_GPU(
        ConfigMap& configMap,
        ForeachCell& foreach_cell,
        Timers& timers
  ) :
        foreach_cell    ( foreach_cell),
        timers          ( timers),
        policy_params   ( Policy::getParams(configMap)),
        dual_energy     ( configMap.getValue<std::string>("hydro", "update", "HydroUpdate_hancock").find("dual_energy") != std::string::npos),
        cosmo_run       ( configMap.getValue<bool>("cosmology", "active", false)),
        data_path       ( configMap.getValue<std::string>("cooling", "data_path")),
        ions            ( configMap.getValue<std::vector<std::string>>("cooling", "ions" ) ),
        e_rad_fields    ( get_e_rad_fields(configMap) ),
        rtz_solver(data_path)
  {
    auto code_velocity = Units::code_units().getUnit<Units::Velocity>();
    c_rad              = configMap.getValue_in_code_unit<Units::Velocity>("rad", "c_rad", "speedoflight");
    c_tilde = (c_rad * code_velocity).convert_to(Units::SPEEDOFLIGHT());
    T_blackbody        = configMap.getValue<real_t>("cooling", "T_blackbody", 1e4);
    // Cells that took many iterations last step are scheduled first, so
    // expensive cells share batches instead of straggling behind cheap ones
    sort_cells_by_cost = configMap.getValue<bool>("cooling", "sort_cells_by_cost", true);
    // Number of split passes before the remaining stragglers are handed to the
    // fused on-device tail kernel. The dense split path has the better
    // throughput while most cells are still active; the tail is far better once
    // the survivors are few, since it keeps per-cell state in registers across
    // all remaining iterations instead of round-tripping it through global
    // memory five times per iteration.
    // Default: never cut over on GPU. With the doubling compaction schedule the
    // dense split path keeps shrinking its grid, so the launch overhead the
    // fused tail existed to avoid has gone; measured on the G8 testbed the tail
    // is a net loss at every cutover tried, in both the single-batch and the
    // multi-batch regime. Lower this to re-enable it. Host builds ignore the
    // value and always take the fused path, where it IS the monolithic loop.
    tail_pass_cfg      = configMap.getValue<int>("cooling", "tail_pass", 1000000000);
    verbose            = configMap.getValue<bool>("cooling", "verbose", false);
    // Split passes run per batch before the survivors are consolidated into the
    // straggler pools. Small values move more cells (and more copying) into the
    // shared pool; large values make each batch re-run more of the sparse tail.
    handoff_pass_cfg   = configMap.getValue<int>("cooling", "handoff_pass", 2);
    // Sparse-regime formulation switch. Once the active list drops to this many
    // cells the fused molecules/ions/commit kernel is launched as one team per
    // cell instead of one thread per cell, so the metal ionization stages run in
    // parallel across the team. Thread-per-cell wins while the grid is full (it
    // keeps ~32x more cells resident); a team only pays off once there are too
    // few cells to fill the GPU at all. 0 disables it.
    ions_team_threshold_cfg = configMap.getValue<int>("cooling", "ions_team_threshold", 0);
    ions_team_size_cfg      = configMap.getValue<int>("cooling", "ions_team_size", 32);
    // Safety cap on the number of subcycle iterations per cell
    max_substeps       = configMap.getValue<int>("cooling", "max_substeps", 100000);
    // Cells are processed in batches of at most this many, sized to bound the
    // per-cell solver-state pools (CompactIonData alone is ~1.2 kB/cell in the
    // reduced-precision float build, RTZ_REDUCED_PRECISION; ~2.4 kB in double)
    batch_size         = configMap.getValue<int>("cooling", "batch_size", 1048576);
    rad_residual_floor = configMap.getValue<real_t>("cooling", "rad_residual_floor", 1e-3);
    rt_smooth          = configMap.getValue<bool>("cooling", "rt_smooth", true);
    include_HM12_UVB   = configMap.getValue<bool>("cooling", "include_HM12_UVB", true);
    UV_background_G0   = configMap.getValue<real_t>("cooling", "UV_background_G0", 0.0070977);
    parse_ion_network(
      ions, include_H2,
      this->ions2passive, this->nions_and_molecules, this->passive_fields
    );
    // CompactIonData's flat arrays are bounded at compile time by MAX_TOTAL_IONS,
    // so a network larger than the build was configured for would silently write
    // past them. Check it here, where the network is known.
    {
      // Must mirror init_offsets, which reserves elements[i].n_ions + n_mol
      // slots per active element -- the element's FULL ionization ladder
      // (n_ions = atomic number + 1, as in initialize_elements), not however
      // many stages the .ini happens to list.
      int total_slots = 0;
      for (int i = 1; i < MAX_ELEMENTS; ++i) {
        if (ions2passive[i] == -1) continue;
        total_slots += (i + 1) + ((i == 1 && include_H2) ? 1 : 0);
      }
      DYABLO_ASSERT_HOST_RELEASE( total_slots <= MAX_TOTAL_IONS,
        "The configured ion network needs " << total_slots << " ion/molecule slots but this build "
        "of PRISM was compiled with MAX_TOTAL_IONS=" << MAX_TOTAL_IONS
        << ". Reconfigure with -DDYABLO_PRISM_MAX_TOTAL_IONS=" << total_slots << " (or larger)." );
    }
    // One photon group per radiation updater of rad/update, with the energy range of its [rad:<uid>] section
    DYABLO_ASSERT_HOST_RELEASE(e_rad_fields.size() == N_GROUPS,
      "PRISM: rad/update must list N_GROUPS=" << N_GROUPS << " radiation updaters (one per photon group), got " << e_rad_fields.size());
    auto [E_min, E_max] = get_rad_energy_ranges_eV(configMap);
    rtz_solver.set_reduced_speed_of_light_factor(c_tilde);
    rtz_solver.set_UV_background_G0(UV_background_G0);
    std::array<double, N_GROUPS> E_min_tmp;
    std::array<double, N_GROUPS> E_max_tmp;
    for (int i = 0; i < N_GROUPS; ++i) {
      DYABLO_ASSERT_HOST_RELEASE(E_min[i] < E_max[i], "PRISM: " << e_rad_fields[i] << " energy_range lower bound must be less than its upper bound");
      E_min_tmp[i] = E_min[i];
      E_max_tmp[i] = E_max[i];
    }
    rtz_solver.set_photon_groups(E_min_tmp, E_max_tmp);

    timers.get("CoolingUpdate_PRISM:cross_section").start();
    rtz_solver.need_to_update_cross_sections(T_blackbody);
    timers.get("CoolingUpdate_PRISM:cross_section").stop();

  };

  void update( UserData &U,
                ScalarSimulationData& scalar_data)
  {
    // Subcycle iterations of each cell at the last step, to schedule the expensive cells first.
    // Created before any accessor since adding a field can reallocate them all.
    if( !U.has_field("PRISM_iter") )
      U.new_fields({"PRISM_iter"});

    const Policy policy( this->policy_params, scalar_data );
    // Get simulation state
    const real_t aexp = cosmo_run ? scalar_data.get<real_t>("aexp") : 1;
    const real_t redshift = 1e0/aexp - 1e0;
    const real_t dt = scalar_data.get<real_t>("dt");

    // Update UV background if needed
    rtz_solver.need_to_update_UVB(redshift);

    // Hydro state accessors
    dyablo::UserData::FieldAccessor Uin = policy.getUout(U);

    // Ion mass densities accessors (passive scalars after this step's advection)
    std::vector<UserData::FieldAccessor::FieldInfo> passive_in;
    std::vector<UserData::FieldAccessor::FieldInfo> passive_out;
    for (size_t i = 0; i < passive_fields.size(); i++) {
      passive_in.push_back({passive_fields[i] + "_next", (int)i});
      passive_out.push_back({passive_fields[i] + "_next", (int)i});
    }
    // The network can have more ions than DEFAULT_MAX_FIELD_COUNT
    auto Uin_passive = U.getAccessor<passive_scalar_t, DYNAMIC_FIELD_COUNT>( passive_in );
    auto Uout_passive = U.getAccessor<passive_scalar_t, DYNAMIC_FIELD_COUNT>( passive_out );

    // CO mass density : the mass of the C and O atoms that the solver moves from the ions
    // to CO, so that the sum of the ions and CO is conserved
    std::vector<UserData::FieldAccessor::FieldInfo> CO_in;
    std::vector<UserData::FieldAccessor::FieldInfo> CO_out;
    if (include_CO) {
      std::string field_name = "fCO_next";
      CO_in.push_back({field_name.c_str(), 0});
      CO_out.push_back({field_name.c_str(), 0});
    }
    auto Uin_CO = U.getAccessor<passive_scalar_t>( CO_in );
    auto Uout_CO = U.getAccessor<passive_scalar_t>( CO_out );

    // Photon fields of each group : e_rad<suffix>, fx_rad<suffix>, ... (see utils/config/rad_groups.h)
    std::vector<UserData::FieldAccessor::FieldInfo> rt_fields;
    rt_fields.reserve(4 * N_GROUPS);
    for (int g = 0; g < N_GROUPS; ++g) {
      const int off = 4 * g;
      const std::string rad = e_rad_fields[g].substr(1); // "_rad" or "_rad_<group_name>"
      rt_fields.push_back({"e"  + rad + "_next", off + 0});
      rt_fields.push_back({"fx" + rad + "_next", off + 1});
      rt_fields.push_back({"fy" + rad + "_next", off + 2});
      rt_fields.push_back({"fz" + rad + "_next", off + 3});
    }
    auto Uin_rt = U.getAccessor<real_t, 4*N_GROUPS>(rt_fields);
    auto Uout_rt = U.getAccessor<real_t, 4*N_GROUPS>(rt_fields);

    // Pre-transport photon fields for rt_smooth
    std::vector<UserData::FieldAccessor::FieldInfo> rt_fields_old;
    rt_fields_old.reserve(4 * N_GROUPS);
    for (int g = 0; g < N_GROUPS; ++g) {
      const int off = 4 * g;
      const std::string rad = e_rad_fields[g].substr(1);
      rt_fields_old.push_back({"e"  + rad, off + 0});
      rt_fields_old.push_back({"fx" + rad, off + 1});
      rt_fields_old.push_back({"fy" + rad, off + 2});
      rt_fields_old.push_back({"fz" + rad, off + 3});
    }
    auto Uin_rt_old = U.getAccessor<real_t, 4*N_GROUPS>(rt_fields_old);

    UserData::FieldAccessor Uout_debug = U.getAccessor({{"PRISM_iter", 0}});

    auto mp_over_kb    = Units::PROTON_MASS() / Units::KBOLTZ();
    auto K = Units::Kelvin();
    auto code_density  = Units::code_units().getUnit<Units::Density>();
    auto code_pressure = Units::code_units().getUnit<Units::Pressure>();
    auto code_time     = Units::code_units().getUnit<Units::Time>();
    auto code2cm = Units::supercomoving_to_physical<Units::Length>(
      (1 * Units::code_units().getUnit<Units::Length>()).convert_to(Units::cm()),
      aexp
    );

    real_t dt_s = Units::supercomoving_to_physical<Units::Time>( (dt * code_time).convert_to(Units::second()), aexp );

    // Fields are in (supercomoving) code units, the solver works in physical cgs units :
    // mass densities [amu/cm^3], photon densities [1/cm^3] and photon fluxes [1/cm^2/s]
    const real_t code2amu_cc = Units::supercomoving_to_physical<Units::Density>(
      code_density.convert_to(Units::amu() / Units::cm3()), aexp );
    const real_t code2phot_cc = Units::supercomoving_to_physical<PhotonNumberDensity>(
      Units::code_units().getUnit<PhotonNumberDensity>().convert_to(Units::photon() / Units::cm3()), aexp );
    const real_t code2phot_flux = Units::supercomoving_to_physical<PhotonFlux>(
      Units::code_units().getUnit<PhotonFlux>().convert_to(Units::photon() / (Units::cm2() * Units::s())), aexp );

    const real_t gamma0 = this->policy_params.policy_params.gamma0;
    const bool dual_energy = this->dual_energy;

    // Different random numbers at each iteration and radiation substep
    const uint64_t rounding_seed = rand::hash("CoolingUpdate_PRISM") + uint64_t(scalar_data.get<int>("iter"))
                                 + (uint64_t(scalar_data.get<int>("rad_substep")) << 32);

    const std::array<int, MAX_ELEMENTS> &nions_and_molecules = this->nions_and_molecules;
    const std::array<int, MAX_ELEMENTS> &ions2passive = this->ions2passive;
    const RTZ_type& rtz_solver = this->rtz_solver;
    const bool include_HM12_UVB = this->include_HM12_UVB;

    timers.get("CoolingUpdate_PRISM").start();

    using exec_space = Kokkos::DefaultExecutionSpace;

    Kokkos::View<int> max_iter_reached_device("PRISM_max_iter_reached");

    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();
    const LightOctree lmesh = cells.getLightOctree();

    // Solver data shared by all kernels
    const TabulatedData tabData = rtz_solver.get_tabData();
    const Element* elements = rtz_solver.elements_d.data();

    // Work list for the team metal-ion sweep: one entry per (element, stage) of
    // every metal in the network, packed as (element << 8 | stage). Metals only
    // (Z >= 3) -- H and He are updated sequentially by HandHe_ions_step. The
    // stage count is the element's FULL ladder (n_ions = Z + 1), matching
    // init_offsets. Only read when ions_team_threshold > 0.
    Kokkos::View<uint16_t*> ion_map_d( Kokkos::view_alloc( "PRISM_ion_map", Kokkos::WithoutInitializing ),
                                       (size_t)MAX_TOTAL_IONS );
    int n_ion_work = 0;
    {
      auto ion_map_h = Kokkos::create_mirror_view( ion_map_d );
      for( int i = 3; i < MAX_ELEMENTS; ++i )
      {
        if( this->ions2passive[i] == -1 ) continue;   // element not in the network
        const int n_ions = i + 1;
        for( int j = 0; j < n_ions; ++j )
          ion_map_h( n_ion_work++ ) = (uint16_t)( (i << 8) | j );
      }
      Kokkos::deep_copy( ion_map_d, ion_map_h );
    }
    const uint16_t* ion_map_ptr = ion_map_d.data();
    const double UV_G0 = rtz_solver.get_UV_background_G0();
    const double primary_cr_rate = rtz_solver.get_generic_cosmic_ray_ionization_rate();

    // Physics flags
    const PhysicsFlags flags {
        .include_collisional_ionization = true,
        .include_photoionization        = true,
        .include_cosmic_ray_ionization  = true,
        .include_HM12_UVB               = include_HM12_UVB,
        .include_dust_recombination     = true,
        .include_charge_exchange        = true,
    };

    // ------ Build the (optionally cost-sorted) list of local cells ------
    const auto shape = Uin.getShape();
    const uint32_t nbCells = shape.bx * shape.by * shape.bz * shape.nbOcts;

    Kokkos::View<ForeachCell::CellIndex*> all_cells(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "PRISM_all_cells"), nbCells );
    {
      Kokkos::View<float*> keys(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "PRISM_cost"), nbCells );
      foreach_cell.foreach_cell( "PRISM_index", shape,
        KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
      {
        uint32_t flat = iCell.iOct().iOct * (iCell.bx()*iCell.by()*iCell.bz()) + iCell.iCell();
        all_cells(flat) = iCell;
        // Cells that took many iterations last step get scheduled first, so
        // expensive cells share batches instead of straggling behind cheap ones
        keys(flat) = -static_cast<float>( Uout_debug.at(iCell, 0) );
      });
      if( sort_cells_by_cost )
        Kokkos::Experimental::sort_by_key( exec_space(), keys, all_cells );
    }

    // ------ Per-cell solver-state pools, persisted across the step kernels ------
    // CompactIonData alone is ~1.2 kB per cell in the reduced-precision float
    // build (RTZ_REDUCED_PRECISION; ~2.4 kB in double), so the pools are sized
    // for at most batch_size cells and the cell list is processed in batches.
    const uint32_t pool_size = std::min<uint32_t>( batch_size, nbCells );
    if( ion_state_pool.extent(0) < pool_size )
    {
      cell_state_pool       = Kokkos::View<PrismCellState*>(  Kokkos::view_alloc(Kokkos::WithoutInitializing, "PRISM_cell_state"),  pool_size );
      ion_state_pool        = Kokkos::View<CompactIonData*>(  Kokkos::view_alloc(Kokkos::WithoutInitializing, "PRISM_ion_state"),   pool_size );
      ddt_pool              = Kokkos::View<double*>(          Kokkos::view_alloc(Kokkos::WithoutInitializing, "PRISM_ddt"),         pool_size );
      total_time_pool       = Kokkos::View<double*>(          Kokkos::view_alloc(Kokkos::WithoutInitializing, "PRISM_total_time"),  pool_size );
      iterations_pool       = Kokkos::View<int*>(             Kokkos::view_alloc(Kokkos::WithoutInitializing, "PRISM_iterations"),  pool_size );
      done_pool             = Kokkos::View<uint8_t*>(         Kokkos::view_alloc(Kokkos::WithoutInitializing, "PRISM_done"),        pool_size );
      active_list_pool      = Kokkos::View<uint32_t*>(        Kokkos::view_alloc(Kokkos::WithoutInitializing, "PRISM_active"),      pool_size );
      active_list_next_pool = Kokkos::View<uint32_t*>(        Kokkos::view_alloc(Kokkos::WithoutInitializing, "PRISM_active_next"), pool_size );
    }
    // Local handles for device-lambda capture (KOKKOS_LAMBDA must not capture this)
    auto cell_state      = this->cell_state_pool;
    auto ion_state       = this->ion_state_pool;
    auto ddt_pool        = this->ddt_pool;
    auto total_time_pool = this->total_time_pool;
    auto iterations_pool = this->iterations_pool;
    auto done_pool       = this->done_pool;
    auto active          = this->active_list_pool;
    auto active_next     = this->active_list_next_pool;

    const int max_substeps = this->max_substeps;
    const double rad_residual_floor = this->rad_residual_floor;
    const bool rt_smooth = this->rt_smooth;


    constexpr bool is_gpu = !std::is_same_v<Kokkos::DefaultExecutionSpace,
                                            Kokkos::DefaultHostExecutionSpace>;
    const int tail_pass = is_gpu ? this->tail_pass_cfg : 0;

    // ---- Straggler pools: sized on demand, grown geometrically ----
    // Only cells that survive handoff_passes split passes land here, which on
    // the G8 testbed is a couple of percent of the grid.
    const int handoff_passes = is_gpu ? this->handoff_pass_cfg : max_substeps;
    const int ions_team_threshold = is_gpu ? this->ions_team_threshold_cfg : 0;
    const int ions_team_size      = this->ions_team_size_cfg;
    Kokkos::View<uint32_t> str_count_d("PRISM_str_count");
    uint32_t str_count = 0;
    auto ensure_str_capacity = [&]( uint32_t need ) -> void
    {
      if( str_capacity >= need ) return;
      uint32_t cap = std::max<uint32_t>( need, std::max<uint32_t>( 2*str_capacity, 65536u ) );
      Kokkos::resize( str_cell_state, cap );
      Kokkos::resize( str_ion_state, cap );
      Kokkos::resize( str_ddt, cap );
      Kokkos::resize( str_total_time, cap );
      Kokkos::resize( str_iterations, cap );
      Kokkos::resize( str_done, cap );
      Kokkos::resize( str_active, cap );
      Kokkos::resize( str_active_next, cap );
      Kokkos::resize( str_cells, cap );
      str_capacity = cap;
    };

    // ---- The split subcycle, driven over an arbitrary pool set ----
    // Runs at most `max_passes` passes over `n_active` cells and returns how
    // many are still unfinished. Used twice: once per batch (bounded by
    // handoff_pass) and once over the consolidated stragglers.
    auto run_subcycle = [&](
        Kokkos::View<PrismCellState*> cell_state,
        Kokkos::View<CompactIonData*> ion_state,
        Kokkos::View<double*> ddt_pool,
        Kokkos::View<double*> total_time_pool,
        Kokkos::View<int*> iterations_pool,
        Kokkos::View<uint8_t*> done_pool,
        Kokkos::View<uint32_t*>& active,
        Kokkos::View<uint32_t*>& active_next,
        uint32_t n_active,
        int max_passes ) -> uint32_t
    {
      int pass = 0;
      int next_compact = 1;

        while( n_active > 0 && pass < max_passes )
        {
          // After tail_pass split passes (immediately on host builds), finish the
          // remaining cells in one on-device kernel: ONE THREAD per cell runs the
          // whole remaining subcycle serially.
          //
          // This replaces a one-team-per-cell formulation. That version spent 3 of
          // its 5 phases inside Kokkos::single (1 of 32 lanes busy), used 2 lanes
          // for cooling and 16 of 32 for the metal ions -- about 2.6 useful lanes
          // per warp -- while its 250-register footprint capped it at 8 blocks/SM,
          // i.e. 8 *cells* resident per SM. At one thread per cell the same
          // register budget puts 256 cells/SM in flight: ~32x more cells for ~2.6x
          // less per-cell parallelism. Measured at 71% of the whole PRISM solve,
          // this kernel is where the time goes.
          //
          // ddt / total_time / iterations stay in registers for the whole loop and
          // are written back once at the end; nothing else reads those pools while
          // the tail runs.
          if( pass >= tail_pass )
          {
            auto active_tail = active;

            if( verbose )
              std::cout << "[PRISM] tail entered at pass " << pass
                        << " with " << n_active << " active cells" << std::endl;

            // Cost-sorted cells put the expensive stragglers first, so the host
            // needs dynamic scheduling (a blocked static partition would hand one
            // thread all of them); CUDA hardware-schedules blocks and ignores it
            Kokkos::parallel_for( "PRISM_tail",
              Kokkos::RangePolicy<Kokkos::Schedule<Kokkos::Dynamic>>(0, n_active),
              KOKKOS_LAMBDA( uint32_t idx )
            {
              const uint32_t s = active_tail(idx);
              if( done_pool(s) ) return;
              CompactIonData& n_and_ion_fracs_loc = ion_state(s);
              PrismCellState& cs = cell_state(s);

              int    iterations = iterations_pool(s);
              double ddt        = ddt_pool(s);
              double total_time = total_time_pool(s);

              while( iterations < max_substeps )
              {
                iterations += 1;

                subcycle_prep_iteration<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                    elements, n_and_ion_fracs_loc, cs.nCO, dt_s, total_time,
                    primary_cr_rate, ddt, cs.sub );

                radiation_step<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                    ddt, elements, n_and_ion_fracs_loc, tabData, cs.nCO, cs.dx_cm,
                    cs.dust_ratio, cs.N_PHOT, cs.N_phot_new, cs.phot_att, cs.sub,
                    rad_residual_floor, &cs.N_PHOT0,
                    rt_smooth, cs.dNpdt );

                cooling_rate_lane<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                    0, cs.cool_rate_pair, aexp, elements, n_and_ion_fracs_loc, tabData, flags,
                    cs.nCO, cs.dust_ratio, primary_cr_rate, cs.ss_factor, UV_G0,
                    cs.N_phot_new, cs.sub );
                cooling_rate_lane<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                    1, cs.cool_rate_pair, aexp, elements, n_and_ion_fracs_loc, tabData, flags,
                    cs.nCO, cs.dust_ratio, primary_cr_rate, cs.ss_factor, UV_G0,
                    cs.N_phot_new, cs.sub );
                cooling_update<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                    cs.cool_rate_pair, ddt, cs.loc_rho, cs.sub );

                molecular_step<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                    ddt, elements, n_and_ion_fracs_loc, tabData, cs.nCO,
                    cs.dust_ratio, UV_G0, cs.N_phot_new, cs.sub );

                HandHe_ions_step<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                    ddt, elements, n_and_ion_fracs_loc, tabData, flags,
                    cs.dust_ratio, UV_G0, primary_cr_rate, cs.ss_factor,
                    cs.N_phot_new, cs.sub );
                metal_ions_step<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                    ddt, elements, n_and_ion_fracs_loc, tabData, flags,
                    cs.dust_ratio, UV_G0, primary_cr_rate, cs.ss_factor,
                    cs.N_phot_new, cs.sub );

                subcycle_commit_and_control<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                    elements, tabData, n_and_ion_fracs_loc, cs.nCO, cs.N_PHOT, cs.F_PHOT,
                    cs.N_phot_new, cs.phot_att, ddt, total_time, cs.sub,
                    rt_smooth, cs.dFpdt );

                if( fabs(total_time - dt_s)/dt_s < 1e-6 )
                  break;
              }

              iterations_pool(s) = iterations;
              ddt_pool(s)        = ddt;
              total_time_pool(s) = total_time;
              done_pool(s)       = 1;
            });

            break;
          }

          // (1) prep + radiation: one thread per cell
          Kokkos::parallel_for( "PRISM_prep_rad", Kokkos::RangePolicy<>(0, n_active),
            KOKKOS_LAMBDA( uint32_t idx )
          {
            const uint32_t s = active(idx);
            if( done_pool(s) ) return;
            CompactIonData& n_and_ion_fracs_loc = ion_state(s);
            PrismCellState& cs = cell_state(s);

            iterations_pool(s) += 1;

            double ddt = ddt_pool(s);
            subcycle_prep_iteration<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                elements, n_and_ion_fracs_loc, cs.nCO, dt_s, total_time_pool(s),
                primary_cr_rate, ddt, cs.sub );
            ddt_pool(s) = ddt; // prep may clamp ddt to the remaining time

            radiation_step<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                ddt, elements, n_and_ion_fracs_loc, tabData, cs.nCO, cs.dx_cm,
                cs.dust_ratio, cs.N_PHOT, cs.N_phot_new, cs.phot_att, cs.sub,
                rad_residual_floor, &cs.N_PHOT0,
                rt_smooth, cs.dNpdt );
          });

          // (2a) cooling rate pair: two threads per cell (lane 0 -> T, lane 1 ->
          // 1.001*T). Packed flat so a 32-lane warp evaluates 16 cells with no
          // idle lanes; a RangePolicy has no intra-warp barrier, so the Newton
          // step that consumes the pair is the separate kernel (2b).
          Kokkos::parallel_for( "PRISM_cooling_rates", Kokkos::RangePolicy<>(0, 2*n_active),
            KOKKOS_LAMBDA( uint32_t t )
          {
            const uint32_t s = active(t/2);
            if( done_pool(s) ) return;
            PrismCellState& cs = cell_state(s);

            cooling_rate_lane<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                t%2, cs.cool_rate_pair, aexp, elements, ion_state(s), tabData, flags,
                cs.nCO, cs.dust_ratio, primary_cr_rate, cs.ss_factor, UV_G0,
                cs.N_phot_new, cs.sub );
          });

          // (2b) cooling Newton step from the pair: one thread per cell
          // (3) molecules: one thread per cell
          // (4a) H/He ions: one thread per cell. Hydrogen and helium updated sequentially
          if( ions_team_threshold > 0 && n_active <= (uint32_t)ions_team_threshold )
          {
            // Sparse regime. Thread-per-cell is the right shape while the grid is
            // full, but the deep straggler tail runs a handful of blocks across
            // 132 SMs, so the machine sits idle on a few hundred cells. There the
            // only parallelism left is *inside* the cell: the metal sweep is
            // Jacobi over a frozen snapshot, so its stages are independent, and
            // the full network has ~107 of them -- enough to saturate a 32-lane
            // team. (The formulation was dropped when the network had 16 metal
            // stages and half of every warp idled; that no longer holds.) The
            // sequential phases stay on lane 0.
            using xion_t = CompactIonData::xion_t;
            using team_policy_t = Kokkos::TeamPolicy<>;
            const size_t snap_bytes = (size_t)MAX_TOTAL_IONS * sizeof(xion_t);
            team_policy_t policy( (int)n_active, ions_team_size );
            policy.set_scratch_size( 0, Kokkos::PerTeam( snap_bytes ) );
            Kokkos::parallel_for( "PRISM_molecules_ions_commit_team", policy,
              KOKKOS_LAMBDA( const team_policy_t::member_type& team )
            {
              const uint32_t s = active( team.league_rank() );
              if( done_pool(s) ) return;
              PrismCellState& cs = cell_state(s);
              xion_t* x_snap = (xion_t*) team.team_shmem().get_shmem( snap_bytes );

              Kokkos::single( Kokkos::PerTeam(team), [&]() {
                cooling_update<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                    cs.cool_rate_pair, ddt_pool(s), cs.loc_rho, cs.sub );

                molecular_step<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                    ddt_pool(s), elements, ion_state(s), tabData, cs.nCO,
                    cs.dust_ratio, UV_G0, cs.N_phot_new, cs.sub );
              });
              team.team_barrier();

              // team overload: sequential H/He on lane 0, then a barrier
              HandHe_ions_step<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                  team, ddt_pool(s), elements, ion_state(s), tabData, flags,
                  cs.dust_ratio, UV_G0, primary_cr_rate, cs.ss_factor,
                  cs.N_phot_new, cs.sub );

              metal_ions_step<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                  team, ddt_pool(s), elements, ion_state(s), tabData, flags,
                  cs.dust_ratio, UV_G0, primary_cr_rate, cs.ss_factor,
                  cs.N_phot_new, ion_map_ptr, n_ion_work, x_snap, cs.sub );
              team.team_barrier();

              Kokkos::single( Kokkos::PerTeam(team), [&]() {
                double ddt = ddt_pool(s);
                double total_time = total_time_pool(s);
                subcycle_commit_and_control<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                    elements, tabData, ion_state(s), cs.nCO, cs.N_PHOT, cs.F_PHOT,
                    cs.N_phot_new, cs.phot_att, ddt, total_time, cs.sub,
                    rt_smooth, cs.dFpdt );
                ddt_pool(s) = ddt;
                total_time_pool(s) = total_time;

                if( fabs(total_time - dt_s)/dt_s < 1e-6 )
                  done_pool(s) = 1;
              });
            });
          }
          else
          {
          Kokkos::parallel_for( "PRISM_molecules_ions_commit", Kokkos::RangePolicy<>(0, n_active),
            KOKKOS_LAMBDA( uint32_t idx )
          {
            const uint32_t s = active(idx);
            if( done_pool(s) ) return;
            PrismCellState& cs = cell_state(s);

            cooling_update<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                cs.cool_rate_pair, ddt_pool(s), cs.loc_rho, cs.sub );

            molecular_step<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                ddt_pool(s), elements, ion_state(s), tabData, cs.nCO,
                cs.dust_ratio, UV_G0, cs.N_phot_new, cs.sub );

            HandHe_ions_step<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                ddt_pool(s), elements, ion_state(s), tabData, flags,
                cs.dust_ratio, UV_G0, primary_cr_rate, cs.ss_factor,
                cs.N_phot_new, cs.sub );

            // (4b) metal ions, serial per cell. This used to be its own
            // TeamPolicy kernel with one 32-lane team per cell, but the network
            // has only 16 metal stages (C 7 + O 9), so half of every warp idled
            // while 4 team barriers and 3 team reductions were paid for 16 units
            // of work. One thread per cell fills the warp and lets the update
            // fuse into this kernel, removing a launch per pass.
            metal_ions_step<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                ddt_pool(s), elements, ion_state(s), tabData, flags,
                cs.dust_ratio, UV_G0, primary_cr_rate, cs.ss_factor,
                cs.N_phot_new, cs.sub );

            // (5) commit + timestep control, fused into the same thread. Both
            // steps are one thread per cell over the same active list and run
            // back to back, so keeping them in one kernel saves a launch per
            // pass -- ~2000 per step -- and one round trip of the subcycle
            // state through global memory.
            double ddt = ddt_pool(s);
            double total_time = total_time_pool(s);
            subcycle_commit_and_control<constant_temperature, include_H2, include_CO, rt_advect, include_self_shielding>(
                elements, tabData, ion_state(s), cs.nCO, cs.N_PHOT, cs.F_PHOT,
                cs.N_phot_new, cs.phot_att, ddt, total_time, cs.sub,
                rt_smooth, cs.dFpdt );
            ddt_pool(s) = ddt;
            total_time_pool(s) = total_time;

            // Stop subcycling once the full hydro timestep has been integrated
            if( fabs(total_time - dt_s)/dt_s < 1e-6 )
              done_pool(s) = 1;
          });
          }

          ++pass;

          // Compact the active list on a doubling schedule (1, 2, 4, 8, ...).
          // The parallel_scan's returned count is the only host sync per pass, so
          // compacting every pass would be wasteful, but a fixed short schedule
          // leaves the grid sized to a stale count for long stretches -- with the
          // cutover to the fused tail configurable, the dense path can now run far
          // past the old hardcoded 30 passes, and must keep shrinking its grid.
          if( pass == next_compact )
          {
            next_compact *= 2;
            uint32_t n_alive = 0;
            Kokkos::parallel_scan( "PRISM_compact", Kokkos::RangePolicy<>(0, n_active),
              KOKKOS_LAMBDA( uint32_t idx, uint32_t& count, bool final )
            {
              const uint32_t s = active(idx);
              if( !done_pool(s) )
              {
                if( final )
                  active_next(count) = s;
                ++count;
              }
            }, n_alive );
            std::swap( active, active_next );
            n_active = n_alive;
          }

        } // End subcycle pass loop

      return n_active;
    };

    // ---- Store: write a finished pool's solver state back to field data ----
    // Shared by the per-batch store and the straggler store; `cells` maps a pool
    // slot to its mesh cell. Cells with done == 2 were handed off and will be
    // written by the straggler phase instead -- the hydro energy update below is
    // a read-modify-write and must run exactly once per cell.
    auto store_pool = [&](
        Kokkos::View<ForeachCell::CellIndex*> cells,
        Kokkos::View<PrismCellState*> cell_state,
        Kokkos::View<CompactIonData*> ion_state,
        Kokkos::View<int*> iterations_pool,
        Kokkos::View<uint8_t*> done_pool,
        uint32_t count ) -> void
    {
      Kokkos::parallel_for( "PRISM_store", Kokkos::RangePolicy<>(0, count),
        KOKKOS_LAMBDA( uint32_t s )
      {
        if( done_pool(s) == 2 ) return; // handed off; stored by the straggler phase
        // Read outside of `if constexpr` so that it is captured by the device lambda
        [[maybe_unused]] const bool dual_energy_on = dual_energy;
        const real_t gamma_m1 = gamma0 - 1.0;
        const ForeachCell::CellIndex iCell = cells(s);
        CompactIonData& n_and_ion_fracs_loc = ion_state(s);
        PrismCellState& cs = cell_state(s);

        // Epilogue of solve_chemistry_and_cooling: the committed T/µ is the
        // result; undo the dust depletion applied by the load kernel
        const real_t out_T_over_mu = cs.sub.Tmu_old;
        remove_dust_depletion(elements, cs.dust_ratio, n_and_ion_fracs_loc, cs.nCO);

        const int iters = iterations_pool(s);
        Uout_debug.at(iCell, 0) = iters;

        if( iters > max_iter_reached_device() )
          Kokkos::atomic_max(&max_iter_reached_device(), iters);

        // Hydro fields are untouched while the solver runs, so p_thermal and
        // rho_physical can be recomputed exactly as in the load kernel
        ConsState u = policy.getConsState(Uin, iCell);
        PrimState q = policy.consToPrim(u);

        real_t p_thermal = q.p;
        if constexpr ( Policy::has_dual_energy() )
          if( dual_energy_on )
            p_thermal = gamma_m1 * u.e_int;

        auto rho_physical = Units::supercomoving_to_physical<Units::Density>(q.rho, aexp) * code_density;

        // Write back the ion mass densities. The element's mass density follows its number density,
        // which the solver only changes for C and O (atoms exchanged with CO). The ion fractions are
        // renormalized over the advected ions so that a reduced network keeps the element's mass.
        // Unbiased rounding : slow reactions can be under the precision of the ions during a timestep.
        rand::CellRandom rand_gen(rounding_seed, iCell, lmesh);
        for (int i = 1; i < MAX_ELEMENTS; ++i) {
          if (ions2passive[i] == -1) continue; // Skip elements not in network
          if (n_and_ion_fracs_loc.n_element[i] == 0) continue; // Element absent from the cell
          const real_t rho_elem = n_and_ion_fracs_loc.n_element[i] * elements[i].atomic_mass / code2amu_cc;
          real_t x_sum = 0;
          for (int j = 0; j < nions_and_molecules[i]; ++j)
            x_sum += n_and_ion_fracs_loc[i].ion_fracs[j];
          for (int j = 0; j < nions_and_molecules[i]; ++j) {
            int index = ions2passive[i] + j;
            Uout_passive.at(iCell, index) = stochastic_round(rho_elem * n_and_ion_fracs_loc[i].ion_fracs[j] / x_sum, rand_gen.drand());
          }
        }

        for (int g = 0; g < N_GROUPS; ++g) {
          int index = 4 * g; // TODO: don't hardcode this
          Uout_rt.at(iCell, index) = cs.N_PHOT[g] / code2phot_cc;
          for (int d = 0; d < 3; ++d) {
            Uout_rt.at(iCell, index + d + 1) = cs.F_PHOT[g][d] / code2phot_flux;
          }
        }

        if (include_CO) {
          Uout_CO.at(iCell, 0) = stochastic_round(cs.nCO * (elements[6].atomic_mass + elements[8].atomic_mass) / code2amu_cc, rand_gen.drand());
        }

        const real_t p_thermal_new = Units::physical_to_supercomoving<Units::Pressure>(
          (out_T_over_mu * Units::Kelvin() * rho_physical / mp_over_kb).convert_to(code_pressure), aexp );
        const real_t delta_e_int = (p_thermal_new - p_thermal) / gamma_m1;

        u.e_tot += delta_e_int;
        if constexpr ( Policy::has_dual_energy() )
          u.e_int += delta_e_int;
        policy.setConsState(Uin, iCell, u);
      });
    };

    for( uint32_t batch_start = 0; batch_start < nbCells; batch_start += pool_size )
    {
      const uint32_t n_batch = std::min( pool_size, nbCells - batch_start );
      auto batch_cells = Kokkos::subview( all_cells, std::make_pair(batch_start, batch_start+n_batch) );

      // ------ Load: initialize the solver state from field data ------
      Kokkos::parallel_for( "PRISM_load", Kokkos::RangePolicy<>(0, n_batch),
        KOKKOS_LAMBDA( uint32_t s )
      {
        // Read outside of `if constexpr` so that it is captured by the device lambda
        [[maybe_unused]] const bool dual_energy_on = dual_energy;
        const real_t gamma_m1 = gamma0 - 1.0;
        const ForeachCell::CellIndex iCell = batch_cells(s);
        CompactIonData& n_and_ion_fracs_loc = ion_state(s);
        PrismCellState& cs = cell_state(s);

        // Get local hydro quantities
        ConsState u = policy.getConsState(Uin, iCell);
        PrimState q = policy.consToPrim(u);

        real_t p_thermal = q.p;
        if constexpr ( Policy::has_dual_energy() )
          if( dual_energy_on )
            p_thermal = gamma_m1 * u.e_int;

        // Initial state
        auto rho_physical = Units::supercomoving_to_physical<Units::Density>(q.rho, aexp) * code_density;
        auto P_physical = Units::supercomoving_to_physical<Units::Pressure>(p_thermal, aexp) * code_pressure;

        auto cell_size = cells.getCellSize(iCell);
        cs.dx_cm = cell_size[IX] * code2cm;

        // Compute T/µ
        real_t T_over_mu = (P_physical / rho_physical * mp_over_kb).convert_to(K);

        if (T_over_mu < 1) {
          // Gas can't physically cool too far below the CMB floor.
          // Don't let it get too low, or the solver won't converge.
          T_over_mu = 2.727e0;
        }

        // Initialize CompactIonData from field data
        n_and_ion_fracs_loc = CompactIonData{};
        n_and_ion_fracs_loc.init_offsets(elements, ions2passive.data());

        for (int i = 1; i < MAX_ELEMENTS; ++i) {
          if (ions2passive[i] == -1) continue; // Skip elements not in network
          // The ions are transported as mass densities : the element's is their sum
          real_t rho_elem = 0;
          for (int j = 0; j < nions_and_molecules[i]; ++j)
            rho_elem += Uin_passive.at(iCell, ions2passive[i] + j);
          if (rho_elem <= 0) continue; // Element absent from the cell : n_element stays 0 and the solver skips it
          n_and_ion_fracs_loc.n_element[i] = rho_elem * code2amu_cc / elements[i].atomic_mass;
          // Set ion fractions
          for (int j = 0; j < nions_and_molecules[i]; ++j) {
            int index = ions2passive[i] + j;
            n_and_ion_fracs_loc[i].ion_fracs[j] = Uin_passive.at(iCell, index) / rho_elem;
          }
        }

        cs.dNpdt = {};
        cs.dFpdt = {};
        for (int g = 0; g < N_GROUPS; ++g) {
          int index = 4 * g; // TODO: don't hardcode this
          cs.N_PHOT[g] = Uin_rt.at(iCell, index) * code2phot_cc;
          for (int d = 0; d < 3; ++d) {
            cs.F_PHOT[g][d] = Uin_rt.at(iCell, index + d + 1) * code2phot_flux;
          }
          cs.N_PHOT0[g] = cs.N_PHOT[g];
          if (rt_smooth) {
            const double N_old = Uin_rt_old.at(iCell, index) * code2phot_cc;
            cs.N_PHOT0[g] = fmax(N_old, cs.N_PHOT[g]);
            // Only a gain is smoothed : the subcycle sweeps from the pre- to the post-transport values.
            // After a loss, the group starts from its post-transport values (dNpdt = dFpdt = 0) : the
            // photons that left the cell are already in its neighbors, so sweeping down from N_old would
            // let the gas absorb them a second time and drive the photon density negative.
            if (cs.N_PHOT[g] > N_old) {
              cs.dNpdt[g] = (cs.N_PHOT[g] - N_old) / dt_s;
              cs.N_PHOT[g] = N_old;
              for (int d = 0; d < 3; ++d) {
                const double F_old = Uin_rt_old.at(iCell, index + d + 1) * code2phot_flux;
                cs.dFpdt[g][d] = (cs.F_PHOT[g][d] - F_old) / dt_s;
                cs.F_PHOT[g][d] = F_old;
              }
            }
          }
        }
        cs.N_phot_new = {};
        cs.phot_att = {};

        if (include_CO)
          cs.nCO = Uin_CO.at(iCell, 0) * code2amu_cc / (elements[6].atomic_mass + elements[8].atomic_mass);
        else
          cs.nCO = 0;

        // Preamble of solve_chemistry_and_cooling
        cs.dust_ratio = get_dust_mass_and_depletion(
          elements, n_and_ion_fracs_loc.n_element[8], n_and_ion_fracs_loc.n_element[1], cs.nCO );
        cs.loc_rho = get_rho(elements, n_and_ion_fracs_loc);
        apply_dust_depletion(elements, cs.dust_ratio, n_and_ion_fracs_loc, cs.nCO);

        // Entry of subcycle_chemistry
        cs.ss_factor = 1.0;
        if (include_self_shielding)
          cs.ss_factor = exp(-1.0 * n_and_ion_fracs_loc.n_element[1] / 1E-2);

        cs.sub = SubcycleState{};
        cs.sub.success_counter = 0;
        cs.sub.Tmu_old = T_over_mu;
        cs.sub.Tmu_new = T_over_mu;
        cs.sub.ne_initial = get_ne(elements, n_and_ion_fracs_loc, false);

        // Per-cell driver state
        ddt_pool(s) = dt_s; // first try a single step over the full dt
        total_time_pool(s) = 0.0;
        iterations_pool(s) = 0;
        done_pool(s) = 0;
        active(s) = s;
      });

      // ------ Host-side subcycle loop: one pass = one subcycle iteration per active cell ------
      uint32_t n_active = 0;
      // Each pass launches the physics steps as separate kernels over the
      // still-active cells (per-cell adaptive ddt, no host sync between
      // launches). The active list is compacted only after passes 1 and 10 —
      // the vast majority of cells finish in the first iteration — and after
      // tail_pass iterations the stiff stragglers are finished in one on-device
      // kernel instead of thousands more per-pass launches.

      n_active = run_subcycle( cell_state, ion_state, ddt_pool, total_time_pool,
                               iterations_pool, done_pool, active, active_next,
                               n_batch, handoff_passes );

      // ------ Handoff: move this batch's survivors into the straggler pools ------
      // Their state travels with them (the CellIndex too, so the straggler store
      // can write back), and they are marked done_pool == 2 so this batch's store
      // skips them -- the hydro energy update there is a read-modify-write and
      // must happen exactly once per cell.
      if( n_active > 0 )
      {
        ensure_str_capacity( str_count + n_active );
        auto str_cs = str_cell_state; auto str_ion = str_ion_state;
        auto str_dd = str_ddt;        auto str_tt  = str_total_time;
        auto str_it = str_iterations; auto str_dn  = str_done;
        auto str_ac = str_active;     auto str_cl  = str_cells;
        const uint32_t base = str_count;
        Kokkos::parallel_for( "PRISM_handoff", Kokkos::RangePolicy<>(0, n_active),
          KOKKOS_LAMBDA( uint32_t idx )
        {
          const uint32_t s = active(idx);
          if( done_pool(s) ) return;
          const uint32_t d = base + Kokkos::atomic_fetch_add( &str_count_d(), 1u );
          str_cs(d)  = cell_state(s);
          str_ion(d) = ion_state(s);
          str_dd(d)  = ddt_pool(s);
          str_tt(d)  = total_time_pool(s);
          str_it(d)  = iterations_pool(s);
          str_dn(d)  = 0;
          str_ac(d)  = d;
          str_cl(d)  = batch_cells(s);
          done_pool(s) = 2; // handed off: this batch's store must skip it
        });
        uint32_t moved = 0;
        Kokkos::deep_copy( moved, str_count_d );
        Kokkos::deep_copy( str_count_d, 0u );
        str_count = base + moved;
        if( verbose )
          std::cout << "[PRISM] batch@" << batch_start << " handed off " << moved
                    << " stragglers (total " << str_count << ")" << std::endl;
      }

      store_pool( batch_cells, cell_state, ion_state, iterations_pool, done_pool, n_batch );
    } // End batch loop

    // ------ Finish the consolidated stragglers ------
    // Every batch's survivors now share one active list, so the long sparse tail
    // of the subcycle -- a thousand passes over a handful of cells -- is paid
    // once for the whole grid instead of once per batch.
    if( str_count > 0 )
    {
      if( verbose )
        std::cout << "[PRISM] finishing " << str_count << " consolidated stragglers" << std::endl;
      Kokkos::View<uint32_t*>& sa = str_active;
      Kokkos::View<uint32_t*>& sn = str_active_next;
      run_subcycle( str_cell_state, str_ion_state, str_ddt, str_total_time,
                    str_iterations, str_done, sa, sn, str_count, max_substeps );
      store_pool( str_cells, str_cell_state, str_ion_state,
                  str_iterations, str_done, str_count );
    }

    int max_iter_reached = 0;
    Kokkos::deep_copy(max_iter_reached, max_iter_reached_device);
    scalar_data.set("PRISM_max_iterations_reached", max_iter_reached);

    Kokkos::fence(); // Make sure all updates are finished before stopping timer
    timers.get("CoolingUpdate_PRISM").stop();
  }
};
} // namespace dyablo

FACTORY_REGISTER( dyablo::SourceUpdateFactory,
                  dyablo::CoolingUpdate_PRISM_GPU<dyablo::HyperbolicPolicy_Hydro>,
                  "CoolingUpdate_PRISM_GPU_hydro");
