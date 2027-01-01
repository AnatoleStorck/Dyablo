#include "SourceUpdate_base.h"
#include "user_data/FieldAccessor.h"
#include "utils/units/Units.h"
#include "utils/misc/Dyablo_assert.h"
#include "utils/config/rad_groups.h"

namespace dyablo {

namespace {

// Planck constant, to convert the tabulated spectrum to photon densities.
constexpr double H_ERG_S = Units::HPLANCK().convert_to(Units::erg() * Units::s());

// Capacity of the per-group array passed by value to the device kernel.
constexpr int MAX_UVB_GROUPS = 8;

// Parse the FG20 UVB spectrum file fg20_spec_lambda.dat
// (Faucher-Giguère+20, https://galaxies.northwestern.edu/uvb)
// λ [Å] , J_ν [erg/s/cm²/Hz/sr] at each sampling redshift.
void parse_fg20_file(
  const std::string& path,
  std::vector<real_t>& z_out,
  std::vector<real_t>& wvls_out,
  std::vector<real_t>& J_out)
{
  std::ifstream f(path);
  DYABLO_ASSERT_HOST_RELEASE(f.is_open(), "UVB: cannot open " << path);

  // grab the header
  std::string header[9];
  for (std::string& h : header)
    f >> h;
  DYABLO_ASSERT_HOST_RELEASE(header[3] == "z" && header[6] == "lambda" && header[8] == "F_nu",
    "UVB: " << path << " is not in the FG20 fg20_spec_lambda.dat format");
  const size_t n_z   = std::stoul(header[4]);
  const size_t n_wvl = std::stoul(header[5]);

  // grab the data
  z_out.resize(n_z);
  wvls_out.resize(n_wvl);
  J_out.resize(n_wvl * n_z);
  for (real_t& z : z_out)
    f >> z;
  for (size_t i = 0; i < n_wvl; ++i) {
    f >> wvls_out[i];
    for (size_t iz = 0; iz < n_z; ++iz)
      f >> J_out[i * n_z + iz];
  }
  DYABLO_ASSERT_HOST_RELEASE(!f.fail(),
    "UVB: " << path << " holds fewer values than the " << n_z << " redshifts and "
      << n_wvl << " wavelengths announced in its header");
  for (size_t i = 1; i < n_z; ++i)
    DYABLO_ASSERT_HOST_RELEASE(z_out[i] > z_out[i-1],
      "UVB: sampling redshifts not increasing in " << path);
}

} // anonymous namespace

/**
 * @brief Inject the redshift-dependent UV background of Faucher-Giguère+20
 *        into cells on the box boundary (fg20_spec_lambda.dat)
 *
 *   N_g = uvb_boost × 4π/(c·c_frac) × ∫_group J_ν/(hν) dν
 */
class SourceUpdate_UV_Background : public SourceUpdate
{
private:

  ForeachCell& foreach_cell;
  Timers& timers;

  std::vector<std::string> e_rad_fields;
  int n_groups;
  bool cosmo_run;
  real_t fixed_redshift;
  bool initial_fill;
  bool first_call = true;

  real_t xmin, xmax, ymin, ymax, zmin, zmax;
  Kokkos::Array<bool, 3> inject_min, inject_max;

  std::vector<real_t> z_table;  // redshifts    [n_z]
  std::vector<real_t> N_table;  // photons/cm^3 [n_z][n_groups]

  real_t per_cm3_in_code;

  // Interpolate N_table[z][g] to the given redshift z, returning an array of size n_groups.
  Kokkos::Array<real_t, MAX_UVB_GROUPS> interp_Ng(real_t z) const
  {
    Kokkos::Array<real_t, MAX_UVB_GROUPS> Ng {};
    const size_t n_z = z_table.size();
    size_t i0 = 0, i1 = 0;
    real_t f = 0.0;
    if (z <= z_table.front())
      i0 = i1 = 0;
    else if (z >= z_table.back())
      i0 = i1 = n_z - 1;
    else {
      while (z_table[i0 + 1] < z) ++i0;
      i1 = i0 + 1;
      f = (z - z_table[i0]) / (z_table[i1] - z_table[i0]);
    }
    for (int g = 0; g < n_groups; ++g)
      Ng[g] = (1.0 - f) * N_table[i0 * n_groups + g] + f * N_table[i1 * n_groups + g];
    return Ng;
  }

public:
  SourceUpdate_UV_Background(
        ConfigMap& configMap,
        ForeachCell& foreach_cell,
        Timers& timers )
  : foreach_cell    (foreach_cell),
    timers          (timers),
    e_rad_fields     (get_e_rad_fields(configMap)),
    n_groups        (e_rad_fields.size()),
    cosmo_run       (configMap.getValue<bool>("cosmology", "active", false)),
    fixed_redshift   (configMap.getValue<real_t>("rad", "uvb_redshift", 0.0)),
    initial_fill     (configMap.getValue<bool>("rad", "uvb_initial_fill", false)),
    // Could potentially use coco's (🥥) get_domain_bounds() here or whatever its called
    xmin(configMap.getValue<real_t>("mesh", "xmin", 0.0)),
    xmax(configMap.getValue<real_t>("mesh", "xmax", 1.0)),
    ymin(configMap.getValue<real_t>("mesh", "ymin", 0.0)),
    ymax(configMap.getValue<real_t>("mesh", "ymax", 1.0)),
    zmin(configMap.getValue<real_t>("mesh", "zmin", 0.0)),
    zmax(configMap.getValue<real_t>("mesh", "zmax", 1.0))
  {
    DYABLO_ASSERT_HOST_RELEASE(n_groups > 0 && n_groups <= MAX_UVB_GROUPS,
      "SourceUpdate_UV_Background: rad/update must list between 1 and " << MAX_UVB_GROUPS
        << " radiation updaters, got " << n_groups);

    // Energy band of each radiation group, from its [rad:<uid>] section
    auto [bin_lo_eV, bin_hi_eV] = get_rad_energy_ranges_eV(configMap);
    for (int g = 0; g < n_groups; ++g)
      DYABLO_ASSERT_HOST_RELEASE(bin_lo_eV[g] < bin_hi_eV[g],
        "SourceUpdate_UV_Background: "
        << e_rad_fields[g] <<
        " energy_range lower bound must be strictly less than its upper bound");

    auto code_velocity = Units::code_units().getUnit<Units::Velocity>();

    const real_t c_rad = configMap.getValue_in_code_unit<Units::Velocity>("rad", "c_rad", "speedoflight");
    const real_t c_frac = (c_rad * code_velocity).convert_to(Units::SPEEDOFLIGHT());
    const real_t c_rad_cgs = (c_rad * code_velocity).convert_to(Units::cm_per_s());

    real_t boost = configMap.getValue<real_t>("rad", "uvb_boost", 1.0);

    // Optionally deposit only the sub-ionizing (< 13.6 eV) part of the
    // spectrum (e.g. turbulent boxes that just want the G0 background)
    const bool sub_ionizing_only =
      configMap.getValue<bool>("rad", "uvb_sub_ionizing_only", false);

    // Faces to inject through (don't inject through periodic faces)
    const BoundaryConditionType bc_min[3] = {
      configMap.getValue<BoundaryConditionType>("mesh", "boundary_type_xmin", BC_ABSORBING),
      configMap.getValue<BoundaryConditionType>("mesh", "boundary_type_ymin", BC_ABSORBING),
      configMap.getValue<BoundaryConditionType>("mesh", "boundary_type_zmin", BC_ABSORBING)};
    const BoundaryConditionType bc_max[3] = {
      configMap.getValue<BoundaryConditionType>("mesh", "boundary_type_xmax", BC_ABSORBING),
      configMap.getValue<BoundaryConditionType>("mesh", "boundary_type_ymax", BC_ABSORBING),
      configMap.getValue<BoundaryConditionType>("mesh", "boundary_type_zmax", BC_ABSORBING)};
    bool any_face = false;
    for (int d = 0; d < 3; ++d) {
      inject_min[d] = (bc_min[d] != BC_PERIODIC);
      inject_max[d] = (bc_max[d] != BC_PERIODIC);
      any_face = any_face || inject_min[d] || inject_max[d];
    }

    // Load the spectrum and integrate each group band at each redshift
    std::string uvb_file = configMap.getValue<std::string>("rad", "uvb_spectrum_file");
    std::vector<real_t> wvls, Jtab;

    parse_fg20_file(uvb_file, z_table, wvls, Jtab);
    const size_t n_z   = z_table.size();
    const size_t n_wvl = wvls.size();

    // Effective per-group bands (clipped when sub-ionizing only)
    std::vector<real_t> E_hi_eff = bin_hi_eV;
    if (sub_ionizing_only)
      for (int g = 0; g < n_groups; ++g)
        E_hi_eff[g] = (bin_lo_eV[g] >= 13.6 * (1 - 1e-6)) // small tolerance to avoid floating-point issues
                    ? bin_lo_eV[g]
                    : std::min<real_t>(bin_hi_eV[g], 13.6);

    N_table.assign(n_z * n_groups, 0.0);
    std::vector<real_t> spec(n_wvl);
    const real_t prefactor = boost * 4.0 * M_PI / c_rad_cgs;
    for (size_t iz = 0; iz < n_z; ++iz) {
      // J_ν/(hλ) [photons/s/cm²/sr/Å]: its integral over λ is ∫ J_ν/(hν) dν
      for (size_t i = 0; i < n_wvl; ++i)
        spec[i] = Jtab[i * n_z + iz] / (H_ERG_S * wvls[i]);
      std::vector<real_t> photon_flux = integrate_spectrum_over_rad_groups(
        wvls, spec, true, bin_lo_eV, E_hi_eff); // <- note uses the effective upper bound
      for (int g = 0; g < n_groups; ++g)
        N_table[iz * n_groups + g] = prefactor * photon_flux[g];
    }

    per_cm3_in_code = Units::constant_to_code_units( Units::photon()/Units::cm3() );

    if (foreach_cell.get_amr_mesh().getMpiComm().MPI_Comm_rank() == 0) {
      if (!any_face)
        printf("WARNING: SourceUpdate_UV_Background: all boundaries are periodic, no UVB will be injected\n");

      const real_t z_print = cosmo_run ? z_table.front() : fixed_redshift;
      auto Ng = interp_Ng(z_print);
      printf("SourceUpdate_UV_Background: %s (%zu wavelengths x %zu redshifts,  z=%.2f..%.2f)\n",
             uvb_file.c_str(), n_wvl, n_z, z_table.front(), z_table.back());
      if (sub_ionizing_only)
        printf("SourceUpdate_UV_Background: sub-ionizing only, group bands clipped at 13.6 eV\n");
      printf("SourceUpdate_UV_Background: injected densities at z=%.3f "
             "(incl. RSLA boost 1/c_frac=%.4g, uvb_boost=%.4g):\n",
             z_print, 1.0 / c_frac, boost);
      for (int g = 0; g < n_groups; ++g)
        printf("  %-12s [%7.2f, %7.2f] eV : N = %.6e photons/cm^3\n",
               e_rad_fields[g].c_str(), bin_lo_eV[g], bin_hi_eV[g], Ng[g]);
    }
  }

  void update( UserData &U, ScalarSimulationData& scalar_data)
  {
    timers.get("SourceUpdate_UV_Background").start();

    const real_t aexp = scalar_data.get<real_t>("aexp");
    const real_t z = cosmo_run ? 1.0 / aexp - 1.0 : fixed_redshift;

    // Background densities in supercomoving code units
    Kokkos::Array<real_t, MAX_UVB_GROUPS> Ng = interp_Ng(z);
    for (int g = 0; g < n_groups; ++g)
      Ng[g] = Units::physical_to_supercomoving<Units::PhotonNumberDensity>(Ng[g] * per_cm3_in_code, aexp);


    std::vector<UserData::FieldAccessor_FieldInfo> Uout_infos;
    for (int g = 0; g < n_groups; ++g)
      Uout_infos.push_back({e_rad_fields[g] + "_next", g});
    auto Uout = U.getAccessor(Uout_infos);

    std::vector<UserData::FieldAccessor_FieldInfo> Urho_infos;
    Urho_infos.push_back({"rho", 0});
    auto Urho = U.getAccessor(Urho_infos);

    real_t n_ss = Units::physical_to_supercomoving<Units::Density>(
      (1e-3 * Units::PROTON_MASS()/Units::cm3()).convert_to(Units::code_units().getUnit<Units::Density>()), aexp);

    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

    const int ndim = foreach_cell.getDim();
    const bool do_fill = initial_fill && first_call;
    first_call = false;

    const int n_groups = this->n_groups;
    const real_t xmin = this->xmin, xmax = this->xmax;
    const real_t ymin = this->ymin, ymax = this->ymax;
    const real_t zmin = this->zmin, zmax = this->zmax;
    const auto inject_min = this->inject_min;
    const auto inject_max = this->inject_max;

    foreach_cell.foreach_cell( "SourceUpdate_UV_Background", Uout.getShape(),
      KOKKOS_LAMBDA(const ForeachCell::CellIndex& iCell)
    {
      auto pos  = cells.getCellCenter(iCell);
      auto size = cells.getCellSize(iCell);

      // Cells whose center is within one own-size of an injecting face are
      // exactly the outermost leaf layer, at any AMR level.
      bool bdy = (inject_min[IX] && pos[IX] < xmin + size[IX])
              || (inject_max[IX] && pos[IX] > xmax - size[IX])
              || (inject_min[IY] && pos[IY] < ymin + size[IY])
              || (inject_max[IY] && pos[IY] > ymax - size[IY]);
      if (ndim == 3)
        bdy = bdy || (inject_min[IZ] && pos[IZ] < zmin + size[IZ])
                  || (inject_max[IZ] && pos[IZ] > zmax - size[IZ]);

      if (!bdy && !do_fill) return;

      if (Urho.at(iCell, 0) > n_ss) return;

      // The implementation:
      // only top up, don't remove locally-produced photons
      for (int g = 0; g < n_groups; ++g) {
        if (Ng[g] <= 0.0) continue; // z >= 10, or an ionizing group with uvb_sub_ionizing_only
        Uout.at(iCell, g) = FMAX(Ng[g], Uout.at(iCell, g));
      }
    });

    timers.get("SourceUpdate_UV_Background").stop();
  }
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::SourceUpdateFactory,
                  dyablo::SourceUpdate_UV_Background,
                  "SourceUpdate_UV_Background" );
