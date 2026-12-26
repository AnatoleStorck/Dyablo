/**
 * Run on a 2D (rho, T) grid where the density and temperature vary across the domain
 *  and each ion field is compared to its expected value rho * X_elem * x_ion, where
 * - X_elem is the mass fraction of the element : (n_elem/n_H) * A_elem from the solar abundances
 *   (metals scaled by Z_over_Zsun), normalized over the listed elements,
 * - x_ion is the ionization fraction of the ion : either constant (constant_metallicity/ion_fracs)
 *   or linearly interpolated in T in hand-made CIE tables written by the test.
 * The ion fields must also sum to rho in every cell.
 **/
#include "gtest/gtest.h"

// Are these needed?
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>

#include "amr/AMRmesh.h"
#include "foreach_cell/ForeachCell.h"
#include "init/InitialConditions.h"
#include "passive_scalars/passive_scalar_type.h"
#include "user_data/UserData.h"
#include "user_data/FieldAccessor.h"
#include "utils/config/ConfigMap.h"
#include "utils/monitoring/Timers.h"
#include "utils/units/Units.h"

namespace dyablo {

namespace {

using CellIndex = ForeachCell::CellIndex;

constexpr real_t tolerance = 3e-7; // Single precision ion fields

// Mesh and hydro parameters of all the tests
constexpr real_t gamma0 = 5.0/3.0;
const std::string base_config = R"ini(
[mesh]
ndim=2
[amr]
bx=4
by=4
bz=1
[hydro]
gamma0=1.6666666666666667
)ini";

// Set metallicity for thes tests
constexpr real_t Z_over_Zsun = 0.3;
const std::string metallicity_section = "[constant_metallicity]\nZ_over_Zsun=0.3\n";

// Metadata of elements and abundances used in the tests
struct ElementData { real_t abundance; real_t atomic_mass; };
const std::map<std::string, ElementData> element_data = {
  {"H",  {1.0,     1.008  }},
  {"He", {8.51e-2, 4.0026 }},
  {"O",  {4.90e-4, 15.9994}},
  {"Fe", {3.16e-5, 55.854 }},
};

/**
 * Hand-made CIE tables, laid out like the cie_<element>.dat files
 * rows are a different temperature of T_grid
 **/
const std::array<real_t, 3> T_grid = {1e4, 1e5, 1e6};
const std::map<std::string, std::vector<std::vector<real_t>>> cie_tables = {
  // Columns : H_I, H_II, H2
  {"H",  {{0.9, 0.0, 0.1},
          {0.5, 0.5, 0.0},
          {0.0, 1.0, 0.0}}},
  // Columns : He_I, He_II, He_III
  {"He", {{1.0, 0.0, 0.0},
          {0.2, 0.7, 0.1},
          {0.0, 0.1, 0.9}}},
  // Columns : O_I to O_IX
  {"O",  {{1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
          {0.0, 0.4, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
          {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.0, 0.7}}},
};

// An ion of constant_metallicity/ions, with its ionization fraction x at each temperature of T_grid
struct Ion
{
  std::string name;        // e.g. "fO_III"
  std::string element;     // e.g. "O"
  std::array<real_t, 3> x;
};

// Name of the field of ionization state `state` (0 = neutral) of `element` : fH_I, fO_IX, ... and fH2
std::string ion_name( const std::string& element, int state )
{
  if( element == "H" && state == 2 )
    return "fH2";
  std::string roman;
  int n = state + 1;
  for( auto [value, numeral] : std::vector<std::pair<int, std::string>>{{10,"X"}, {9,"IX"}, {5,"V"}, {4,"IV"}, {1,"I"}} )
    for( ; n >= value; n -= value )
      roman += numeral;
  return "f" + element + "_" + roman;
}

// Ion with the same ionization fraction at every temperature (constant_metallicity/ion_fracs)
Ion constant_ion( const std::string& element, int state, real_t x )
{
  return {ion_name(element, state), element, {x, x, x}};
}

// Ion with its ionization fractions from cie_tables
Ion cie_ion( const std::string& element, int state )
{
  const auto& rows = cie_tables.at(element);
  return {ion_name(element, state), element, {rows[0][state], rows[1][state], rows[2][state]}};
}

// "ions=..." .ini line
std::string ions_line( const std::vector<Ion>& ions )
{
  std::ostringstream line;
  line << "ions=";
  for( size_t i = 0; i < ions.size(); i++ )
    line << (i ? "," : "") << ions[i].name;
  return line.str() + "\n";
}

// "ion_fracs=..." .ini line, for ions made with constant_ion()
std::string ion_fracs_line( const std::vector<Ion>& ions )
{
  std::ostringstream line;
  line << "ion_fracs=";
  for( size_t i = 0; i < ions.size(); i++ )
    line << (i ? "," : "") << ions[i].x[0];
  return line.str() + "\n";
}

// Write cie_tables to the <data_path>/CIE_init/cie_<element>.dat files read by the IC
void write_cie_tables( const std::string& data_path )
{
  std::filesystem::create_directories( data_path + "/CIE_init" );
  for( const auto& [element, rows] : cie_tables )
  {
    std::ofstream file( data_path + "/CIE_init/cie_" + element + ".dat" );
    // The IC counts the columns from the header
    file << "# T_K";
    for( size_t state = 0; state < rows[0].size(); state++ )
      file << " " << element << "_" << state+1;
    file << "\n" << std::setprecision(17);
    for( size_t j = 0; j < T_grid.size(); j++ )
    {
      file << T_grid[j];
      for( real_t x : rows[j] )
        file << " " << x;
      file << "\n";
    }
  }
}

// Expected mass fraction of each entry of the ions
// (n_elem/n_H) * A_elem, normalized so that they sum to 1
std::map<std::string, real_t> expected_mass_fractions( const std::vector<Ion>& ions )
{
  std::map<std::string, real_t> X;
  for( const Ion& ion : ions )
  {
    const ElementData& data = element_data.at(ion.element);
    const bool is_metal = (ion.element != "H" && ion.element != "He");
    X[ion.element] = data.abundance * (is_metal ? Z_over_Zsun : 1.0) * data.atomic_mass;
  }
  real_t total = 0;
  for( const auto& [element, X_elem] : X )
    total += X_elem;
  for( auto& [element, X_elem] : X )
    X_elem /= total;
  return X;
}

// Map index x in [0,1] to a temperature in [1e3.5, 1e6.5] K
KOKKOS_INLINE_FUNCTION
real_t gas_temperature( real_t x )
{
  return Kokkos::pow( 10.0, 3.5 + 3.0*x );
}
  
real_t T_over_mu_factor()
{
  return ( Units::PROTON_MASS() / Units::KBOLTZ() * Units::m() * Units::m() / (Units::s() * Units::s()) ).convert_to( Units::Kelvin() );
}

// Largest deviations of the ion fields from their expected values, over all cells
struct IonFieldErrors
{
  real_t mass_fraction; // max over ions of |field/rho - X_elem*x_ion(T)| / X_elem
  real_t sum;           // max of |sum of the ion fields / rho - 1|
};

// Mesh and UserData holding a non-uniform gas state, with the IC configured by `ic_config` (.ini sections)
struct TestSetup
{
  ConfigMap configMap;
  AMRmesh amr_mesh;
  ForeachCell foreach_cell;
  UserData U;
  Timers timers;

  TestSetup( const std::string& ic_config )
  : configMap( base_config + ic_config ),
    amr_mesh( 2, std::array<bool, 3>{true, true, true}, 3, 3 ), // 2D, periodic, uniform level 3 : 32x32 cells
    foreach_cell( amr_mesh, configMap ),
    U( configMap, foreach_cell )
  {
    Units::code_units_init( Units::UnitSystem() ); // SI code units
    fill_hydro();
  }

  void run_ic()
  {
    auto initial_conditions = InitialConditionsFactory::make_instance( "constant_metallicity", configMap, foreach_cell, timers );
    initial_conditions->init( U );
  }

  // set density to be increasing along y, temperature to be increasing along x, and uniform velocity
  void fill_hydro()
  {
    enum VarIndex_hydro { ID, IU, IV, IW, IE };
    U.new_fields( {"rho", "rho_vx", "rho_vy", "rho_vz", "e_tot"} );
    auto Uh = U.getAccessor( {{"rho", ID}, {"rho_vx", IU}, {"rho_vy", IV}, {"rho_vz", IW}, {"e_tot", IE}} );
    auto cells = foreach_cell.getCellMetaData();
    // p/rho [m^2/s^2] for a gas with T/mu = 1 K (code units are SI)
    const real_t p_over_rho_per_K = 1.0 / T_over_mu_factor();
    const real_t gamma_m1 = gamma0 - 1.0;
    // NOTE: The kinetic energy is not negligible compared to the internal energy at the lowest T
    const real_t vx = 3e3, vy = -2e3, vz = 1e3;

    foreach_cell.foreach_cell( "fill_hydro", U.getShape(),
      KOKKOS_LAMBDA( const CellIndex& iCell )
    {
      auto pos = cells.getCellCenter(iCell);
      const real_t rho = 1.0 + pos[IY];
      Uh.at(iCell, ID) = rho;
      Uh.at(iCell, IU) = rho*vx;
      Uh.at(iCell, IV) = rho*vy;
      Uh.at(iCell, IW) = rho*vz;
      Uh.at(iCell, IE) = rho*gas_temperature(pos[IX])*p_over_rho_per_K/gamma_m1 + 0.5*rho*(vx*vx + vy*vy + vz*vz);
    });
  }

  IonFieldErrors ion_field_errors( const std::vector<Ion>& ions )
  {
    // For each ion : expected mass fraction of its element, and ionization fraction at each temperature of T_grid
    const std::map<std::string, real_t> X = expected_mass_fractions( ions );
    const int n_ions = ions.size();
    Kokkos::View<real_t*>  X_elem( "X_elem", n_ions );
    Kokkos::View<real_t**> x_ion( "x_ion", n_ions, T_grid.size() );
    auto X_elem_h = Kokkos::create_mirror_view( X_elem );
    auto x_ion_h  = Kokkos::create_mirror_view( x_ion );
    std::vector<UserData::FieldAccessor::FieldInfo> fields_info;
    for( int i = 0; i < n_ions; i++ )
    {
      X_elem_h(i) = X.at(ions[i].element);
      for( size_t j = 0; j < T_grid.size(); j++ )
        x_ion_h(i, j) = ions[i].x[j];
      fields_info.push_back( {ions[i].name, i} );
    }
    Kokkos::deep_copy( X_elem, X_elem_h );
    Kokkos::deep_copy( x_ion, x_ion_h );

    auto Urho = U.getAccessor( {{"rho", 0}} );
    auto Uions = U.getAccessor<passive_scalar_t, DYNAMIC_FIELD_COUNT>( fields_info );
    auto cells = foreach_cell.getCellMetaData();
    const Kokkos::Array<real_t, 3> T = {T_grid[0], T_grid[1], T_grid[2]};

    real_t max_mass_fraction_error = 0, max_sum_error = 0;
    foreach_cell.reduce_cell( "ion_field_errors", U.getShape(),
      KOKKOS_LAMBDA( const CellIndex& iCell, real_t& mass_fraction_error, real_t& sum_error )
    {
      // Linear interpolation weight between T[j] and T[j+1], clamped to the ends of the grid
      const real_t T_cell = gas_temperature( cells.getCellCenter(iCell)[IX] );
      const int j = (T_cell < T[1]) ? 0 : 1;
      const real_t w = Kokkos::fmin( Kokkos::fmax( (T_cell - T[j]) / (T[j+1] - T[j]), 0.0 ), 1.0 );

      const real_t rho = Urho.at(iCell, 0);
      real_t sum = 0;
      for( int i = 0; i < n_ions; i++ )
      {
        const real_t f = Uions.at(iCell, i) / rho;
        const real_t f_expected = X_elem(i) * ( (1-w)*x_ion(i, j) + w*x_ion(i, j+1) );
        mass_fraction_error = Kokkos::fmax( mass_fraction_error, Kokkos::fabs(f - f_expected) / X_elem(i) );
        sum += f;
      }
      sum_error = Kokkos::fmax( sum_error, Kokkos::fabs(sum - 1.0) );
    }, Kokkos::Max<real_t>(max_mass_fraction_error), Kokkos::Max<real_t>(max_sum_error) );

    return {max_mass_fraction_error, max_sum_error};
  }
};

} // namespace


// setup the test, Claude helped with this a bit because I'm new to tests and it looks
// like wizardry (unashamed excuse to use this emoji --> 🧙)
TEST( Test_PassiveScalar_IC_constant_metallicity, cie_initialization )
{
  const std::string data_path = "./PassiveScalar_IC_test_data";
  write_cie_tables( data_path );

  // Every state of the elements of cie_tables, in reverse order : the IC must find
  // the table column of an ion from its name, not from its position in the list
  std::vector<Ion> ions;
  for( const auto& [element, rows] : cie_tables )
    for( size_t state = 0; state < rows[0].size(); state++ )
      ions.push_back( cie_ion(element, state) );
  std::reverse( ions.begin(), ions.end() );

  TestSetup setup( metallicity_section
                   + "cie_initialization=true\n"
                   + ions_line(ions)
                   + "[cooling]\n"
                     "data_path=" + data_path + "\n" );
  setup.run_ic();

  const IonFieldErrors errors = setup.ion_field_errors( ions );
  EXPECT_LT( errors.mass_fraction, tolerance );
  EXPECT_LT( errors.sum, tolerance );
  EXPECT_FALSE( setup.U.has_field<passive_scalar_t>("fCO") ); // not in run/passive_scalars_names
}

TEST( Test_PassiveScalar_IC_constant_metallicity, ion_fracs )
{
  // Constant ionization fractions, summing to 1 for each element
  std::vector<Ion> ions = {
    constant_ion("H",  0, 0.25), constant_ion("H",  1, 0.75),                               // H_I, H_II
    constant_ion("He", 0, 0.5 ), constant_ion("He", 1, 0.5 ), constant_ion("He", 2, 0.0),   // He_I, He_II, He_III
  };
  // All 27 states of Fe, only Fe_XIII and Fe_XIV populated : there are more
  // ion fields than a FieldAccessor with the default field count can hold
  for( int state = 0; state < 27; state++ )
    ions.push_back( constant_ion("Fe", state, state == 12 ? 0.6 : state == 13 ? 0.4 : 0.0) );
  ASSERT_GT( (int)ions.size(), DEFAULT_MAX_FIELD_COUNT );

  TestSetup setup( metallicity_section
                   + ions_line(ions)
                   + ion_fracs_line(ions)
                   + "[run]\n"
                     "passive_scalars_names=fCO\n" );
  setup.run_ic();

  const IonFieldErrors errors = setup.ion_field_errors( ions );
  EXPECT_LT( errors.mass_fraction, tolerance );
  EXPECT_LT( errors.sum, tolerance );
  EXPECT_TRUE( setup.U.has_field<passive_scalar_t>("fCO") ); // listed in run/passive_scalars_names
}

TEST( Test_PassiveScalar_IC_constant_metallicity, invalid_inputs )
{
  auto run_ic = []( const std::string& ic_config ) { TestSetup( ic_config ).run_ic(); };

  // The ionization fractions of O do not sum to 1
  EXPECT_THROW( run_ic( metallicity_section + "ions=fH_I,fH_II,fO_I,fO_II\n"
                                              "ion_fracs=0.5,0.5,0.5,0.4\n" ), std::runtime_error );
  // Not one ionization fraction per ion
  EXPECT_THROW( run_ic( metallicity_section + "ions=fH_I,fH_II\n"
                                              "ion_fracs=1\n" ), std::runtime_error );
  // Ion names have an 'f' prefix (mass fractions), not 'x'
  EXPECT_THROW( run_ic( metallicity_section + "ions=xH_I,xH_II\n"
                                              "ion_fracs=0.5,0.5\n" ), std::runtime_error );
  // Nothing to initialize
  EXPECT_THROW( run_ic( metallicity_section ), std::runtime_error );
}

} // namespace dyablo
