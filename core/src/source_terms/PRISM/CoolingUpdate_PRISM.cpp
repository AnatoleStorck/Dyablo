#include <math.h>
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

#include "gizmo_rtz/dyablo_api.hpp"
// Include the implementation so that CUDA device functions (KOKKOS_FUNCTION)
// are visible within this translation unit, avoiding the need for
// relocatable device code (-rdc=true).
#include "gizmo_rtz/dyablo_api.cpp"


namespace dyablo {
constexpr bool constant_temperature = false;
constexpr bool include_H2 = true;
constexpr bool include_CO = true;
constexpr bool rt_advect = true;
constexpr bool include_self_shielding = true;

using RTZ_type = RTZ<constant_temperature,include_H2,include_CO,rt_advect,include_self_shielding>;
/**
 * @brief PRISM cooling module (https://arxiv.org/abs/2211.04626)
 */
template< typename Policy >
class CoolingUpdate_PRISM : public SourceUpdate
{
private:
  using PhotonNumberDensity = Units::PhotonNumberDensity;
  using PhotonFlux          = Units::PhotonFlux;

  ForeachCell& foreach_cell;
  Timers& timers;

  typename Policy::Params policy_params;
  bool dual_energy; // if true, thermal pressure comes from e_int

  real_t smallr;
  real_t smallc;
  real_t smallp;
  bool cosmo_run;
  std::string data_path;

  // Information about network
  std::vector<std::string> ions;
  std::vector<std::string> passive_fields; // f<ion> mass density of each ion, indexed by ions2passive
  std::array<int, MAX_ELEMENTS> nions_and_molecules{};
  std::array<int, MAX_ELEMENTS> ions2passive{};
  int ion_counts_total = 0;

  // RT groups : photon density field of each radiation updater of rad/update
  std::vector<std::string> e_rad_fields;

  real_t c_rad;
  real_t c_tilde;

  real_t T_blackbody;

  bool include_HM12_UVB;
  real_t UV_background_G0;

  int reduce_chunk_size;
  bool sort_cells_by_cost;
  bool rt_smooth;

  RTZ_type rtz_solver;

public:
  using PrimState = typename Policy::PrimState;
  using ConsState = typename Policy::ConsState;

  CoolingUpdate_PRISM(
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
    reduce_chunk_size  = configMap.getValue<int>("cooling", "reduce_chunk_size", 16);
    sort_cells_by_cost = configMap.getValue<bool>("cooling", "sort_cells_by_cost", true);
    rt_smooth          = configMap.getValue<bool>("cooling", "rt_smooth", false);
    include_HM12_UVB   = configMap.getValue<bool>("cooling", "include_HM12_UVB", true);
    UV_background_G0   = configMap.getValue<real_t>("cooling", "UV_background_G0", 0.0070977);
    parse_ion_network(
      ions, include_H2,
      this->ions2passive, this->nions_and_molecules, this->passive_fields
    );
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
    for (int i = 0; i < MAX_ELEMENTS; ++i)
      ion_counts_total += nions_and_molecules[i];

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
    const bool rt_smooth = this->rt_smooth;

    timers.get("CoolingUpdate_PRISM").start();

    // Important note here:
    // GPUs have a limited amount of shared memory (typically on the order of
    // 1kB per thread). CompactIonData takes 2352 bytes, so we cannot store one
    // per thread on the stack. Instead, we use a shared pool of CompactIonData
    // objects, and each thread acquires one when needed. The UniqueToken
    // mechanism, by default, has a .size() equal to the hardware concurrency
    // (the number of simultaneous active threads), and allows generating unique
    // indices in the range [0, .size()) that can be used to index into shared
    // memory without conflicts.
    using exec_space = Kokkos::DefaultExecutionSpace;
    Kokkos::Experimental::UniqueToken<exec_space> token;
    Kokkos::View<CompactIonData*> compact_data("PRISM_compact_data", token.size());

    Kokkos::View<int> max_iter_reached_device("PRISM_max_iter_reached");

    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();
    const LightOctree lmesh = cells.getLightOctree();

    // ------ Call PRISM cooling update on each cell ------
    // Dynamic scheduling (vs the default static, contiguous-per-thread split)
    // is essential when using OpenMP: the cooling solve is far more expensive in
    // localized, spatially-clustered regions, which under static scheduling strand
    // a few threads while the rest go idle.
    // Cells that took many iterations last step are scheduled first.
    const auto shape = Uin.getShape();
    const uint32_t nbCellsPerBlock = shape.bx * shape.by * shape.bz;
    const uint32_t nbCells = nbCellsPerBlock * shape.nbOcts;
    Kokkos::View<ForeachCell::CellIndex*> cells_by_cost(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "PRISM_cells_by_cost"), nbCells );
    {
      Kokkos::View<float*> keys(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "PRISM_cost"), nbCells );
      foreach_cell.foreach_cell( "PRISM_cost", shape,
        KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
      {
        uint32_t flat = iCell.iOct().iOct * nbCellsPerBlock + iCell.iCell();
        cells_by_cost(flat) = iCell;
        keys(flat) = -static_cast<float>( Uout_debug.at(iCell, 0) ); // The larger the cost, the earlier it is scheduled
      });
      if( sort_cells_by_cost )
        Kokkos::Experimental::sort_by_key( exec_space(), keys, cells_by_cost );
    }

    auto cells_policy = Kokkos::RangePolicy<Kokkos::Schedule<Kokkos::Dynamic>, Kokkos::LaunchBounds<256, 2>>(0, nbCells);
    if( reduce_chunk_size > 0 )
      cells_policy.set_chunk_size(reduce_chunk_size);

    Kokkos::parallel_for( "CoolingUpdate_PRISM", cells_policy,
      KOKKOS_LAMBDA( uint32_t index_sorted ) {

        const ForeachCell::CellIndex iCell = cells_by_cost(index_sorted);
        // Read outside of `if constexpr` so that it is captured by the device lambda
        [[maybe_unused]] const bool dual_energy_on = dual_energy;
        const real_t gamma_m1 = gamma0 - 1.0;

        Kokkos::Experimental::AcquireUniqueToken<exec_space> slot(token);
        CompactIonData& n_and_ion_fracs_loc = compact_data(slot.value());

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
        real_t cell_dx_cm = cell_size[IX] * code2cm;

        // Compute T/µ
        real_t T_over_mu = (P_physical / rho_physical * mp_over_kb).convert_to(K);

        // Initialize CompactIonData from field data
        const Element* elements = rtz_solver.elements_d.data();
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

        // Get Photon Stuff
        std::array<double, N_GROUPS> N_PHOT{};
        std::array<std::array<double, 3>, N_GROUPS> F_PHOT{};
        std::array<double, N_GROUPS> dNpdt{};
        Array2D_RT dFpdt{};
        for (auto i = 0; i < N_GROUPS; ++i) {
          int index = 4 * i; // TODO: don't hardcode this
          N_PHOT[i] = Uin_rt.at(iCell, index) * code2phot_cc;
          for (auto j = 0; j < 3; ++j) {
            F_PHOT[i][j] = Uin_rt.at(iCell, index + j + 1) * code2phot_flux;
          }
          if (rt_smooth) {
            const double N_old = Uin_rt_old.at(iCell, index) * code2phot_cc;
            dNpdt[i] = (N_PHOT[i] - N_old) / dt_s;
            N_PHOT[i] = N_old;
            for (auto j = 0; j < 3; ++j) {
              const double F_old = Uin_rt_old.at(iCell, index + j + 1) * code2phot_flux;
              dFpdt[i][j] = (F_PHOT[i][j] - F_old) / dt_s;
              F_PHOT[i][j] = F_old;
            }
          }
        }

        real_t nCO;
        if (include_CO)
          nCO = Uin_CO.at(iCell, 0) * code2amu_cc / (elements[6].atomic_mass + elements[8].atomic_mass);
        else
          nCO = 0;

        real_t out_T_over_mu, out_mu;
        int conv_its = 20'000, max_its = 40'000;
        int total_iter_reached;

        // Physics flags
        PhysicsFlags flags {
            .include_collisional_ionization = true,
            .include_photoionization        = true,
            .include_cosmic_ray_ionization  = true,
            .include_HM12_UVB               = include_HM12_UVB,
            .include_dust_recombination     = true,
            .include_charge_exchange        = true,
        };

        if (T_over_mu < 2.727e0) {
          // Can't have gas cool below the CMB temperature floor, and
          // it will alsonheavily slow down the chemistry solver
          T_over_mu = 2.727e0;
        }

        rtz_solver.solve_chemistry_and_cooling(
          T_over_mu,
          cell_dx_cm, aexp, dt_s,
          n_and_ion_fracs_loc, nCO,
          N_PHOT, F_PHOT,
          out_T_over_mu, out_mu,
          conv_its, max_its, total_iter_reached,
          flags,
          rt_smooth, dNpdt, dFpdt
        );

        Uout_debug.at(iCell, 0) = total_iter_reached;

        if( total_iter_reached > max_iter_reached_device() )
          Kokkos::atomic_max(&max_iter_reached_device(), total_iter_reached);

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

        for (auto i = 0; i < N_GROUPS; ++i) {
          int index = 4 * i; // TODO: don't hardcode this
          Uout_rt.at(iCell, index) = N_PHOT[i] / code2phot_cc;
          for (auto j = 0; j < 3; ++j) {
            Uout_rt.at(iCell, index + j + 1) = F_PHOT[i][j] / code2phot_flux;
          }
        }

        if (include_CO) {
          Uout_CO.at(iCell, 0) = stochastic_round(nCO * (elements[6].atomic_mass + elements[8].atomic_mass) / code2amu_cc, rand_gen.drand());
        }

        const real_t p_thermal_new = Units::physical_to_supercomoving<Units::Pressure>(
          (out_T_over_mu * Units::Kelvin() * rho_physical / mp_over_kb).convert_to(code_pressure), aexp );
        const real_t delta_e_int = (p_thermal_new - p_thermal) / gamma_m1;

        u.e_tot += delta_e_int;
        if constexpr ( Policy::has_dual_energy() )
          u.e_int += delta_e_int;
        policy.setConsState(Uin, iCell, u);
      }
    );

    int max_iter_reached = 0;
    Kokkos::deep_copy(max_iter_reached, max_iter_reached_device);
    scalar_data.set("PRISM_max_iterations_reached", max_iter_reached);

    Kokkos::fence(); // Make sure all updates are finished before stopping timer
    timers.get("CoolingUpdate_PRISM").stop();
  }
};
} // namespace dyablo

FACTORY_REGISTER( dyablo::SourceUpdateFactory,
                  dyablo::CoolingUpdate_PRISM<dyablo::HyperbolicPolicy_Hydro>,
                  "CoolingUpdate_PRISM_hydro");
