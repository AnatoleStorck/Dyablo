/**
 * Test HydroUpdate_passive_scalars_CMA along with HydroUpdate_euler
 *
 * - blast : AMR blast (2D/3D) with patches of metallicity and ionization, and a dye that is not in cma_species.
 *   The species must sum to rho, stay positive, and keep a uniform abundance of He. All the scalars must be conserved.
 *   With all the types of passive_scalars/thinc.
 * - clump : a dense clump of H advected in He must be less mixed with passive_scalars/thinc, and keep its shape
 * - advection : a dye advected by a uniform flow must be less diffused than with HydroUpdate_passive_scalars
 * - invalid_inputs : wrong cma_species, or a remap that does not conserve the sum
 * - invalid_thinc : passive_scalars/thinc without hydro/thinc
 * - invalid_sum : species that do not sum to rho
 * - stochastic_round : the rounding of the scalars must be unbiased
 **/
#include "gtest/gtest.h"

#include "amr/AMRmesh.h"
#include "compute_dt/Compute_dt.h"
#include "foreach_cell/ForeachCell.h"
#include "hyperbolic/HyperbolicUpdate.h"
#include "init/InitialConditions.h"
#include "mpi/GhostCommunicator.h"
#include "passive_scalars/passive_scalar_type.h"
#include "user_data/UserData.h"
#include "user_data/FieldAccessor.h"
#include "utils/config/ConfigMap.h"
#include "utils/misc/CellRandom.h"
#include "utils/monitoring/Timers.h"
#include "utils/mpi/GlobalMpiSession.h"

namespace dyablo {

namespace {

using CellIndex = ForeachCell::CellIndex;

// The dye is in the middle of the list : the order of the scalars must not matter
const std::string base_config =
  "[hydro]\n"
  "store_rho_fluxes=true\n"
  "[run]\n"
  "passive_scalars_names=fO_I,fH_I,fHe_I,dye,fH_II,fCO,fH2,fHe_II,fO_II\n"
  "[passive_scalars]\n"
  "cma_species=fH_I,fH_II,fH2,fHe_I,fHe_II,fO_I,fO_II,fCO\n";
enum VarIndex_scalars { IO_I, IH_I, IHE_I, IDYE, IH_II, ICO, IH2, IHE_II, IO_II, NB_SCALARS };
constexpr real_t X_HE = 0.24; // Uniform mass fraction of He

struct TestSetup
{
  ConfigMap configMap;
  AMRmesh amr_mesh;
  ForeachCell foreach_cell;
  UserData U;
  Timers timers;
  std::vector<std::string> names;
  std::vector<std::string> hydro_names = {"rho", "e_tot", "rho_vx", "rho_vy", "rho_vz", "e_int"};

  TestSetup( int ndim, int level_min, int level_max, const std::string& extra_config = "" )
  : configMap( base_config + extra_config + ( ndim == 2 ? "[mesh]\nndim=2\n[amr]\nbx=4\nby=4\nbz=1\n"
                                         : "[mesh]\nndim=3\n[amr]\nbx=4\nby=4\nbz=4\n" ) ),
    amr_mesh( ndim, std::array<bool,3>{true, true, true}, level_min, level_max ), // Periodic
    foreach_cell( amr_mesh, configMap ),
    U( configMap, foreach_cell ),
    names( configMap.getValue<std::vector<std::string>>("run", "passive_scalars_names") )
  {}

  auto get_scalars() const
  {
    std::vector<UserData::FieldAccessor::FieldInfo> fields_info;
    for( size_t i=0; i<names.size(); i++ )
      fields_info.push_back( {names[i], (VarIndex)i} );
    return U.getAccessor<passive_scalar_t, DYNAMIC_FIELD_COUNT>( fields_info );
  }

  // Run hydro + passive scalars during nsteps timesteps
  // @returns the simulated time
  real_t run( const std::string& updater_id, int nsteps )
  {
    auto compute_dt = Compute_dtFactory::make_instance( "Compute_dt_hydro", configMap, foreach_cell, timers );
    auto hydro = HyperbolicUpdateFactory::make_instance( "HydroUpdate_euler", configMap, foreach_cell, timers );
    auto passive_scalars = HyperbolicUpdateFactory::make_instance( updater_id, configMap, foreach_cell, timers );
    GhostCommunicator ghost_comm( amr_mesh, U.getShape(), 2 );

    ScalarSimulationData scalar_data;
    real_t time = 0;
    scalar_data.set<int>( "iter", 0 );
    scalar_data.set<real_t>( "time", time );
    for( int step=0; step<nsteps; step++ )
    {
      compute_dt->compute_dt( U, scalar_data );
      std::vector<UserData::FieldAccessor::FieldInfo> hydro_fields;
      for( const std::string& name : hydro_names )
      {
        hydro_fields.push_back( {name, (VarIndex)hydro_fields.size()} );
        U.new_fields( {name + "_next"} );
      }
      for( const std::string& name : names )
        U.new_fields<passive_scalar_t>( {name + "_next"} );
      ghost_comm.exchange_ghosts( U.getAccessor(hydro_fields) );
      ghost_comm.exchange_ghosts( get_scalars() );
      hydro->update( U, scalar_data );
      passive_scalars->update( U, scalar_data );
      for( const std::string& name : hydro_names )
        U.move_field( name, name + "_next" );
      for( const std::string& name : names )
        U.move_field<passive_scalar_t>( name, name + "_next" );
      time += scalar_data.get<real_t>("dt");
      scalar_data.set<int>( "iter", step+1 );
      scalar_data.set<real_t>( "time", time );
    }
    return time;
  }

  // Total mass of scalar i
  real_t total_mass( int i )
  {
    auto Us = get_scalars();
    auto cells = foreach_cell.getCellMetaData();
    const int ndim = foreach_cell.getDim();
    real_t mass_local = 0, mass = 0;
    foreach_cell.reduce_cell( "total_mass", U.getShape(),
      KOKKOS_LAMBDA( const CellIndex& iCell, real_t& sum )
    {
      auto size = cells.getCellSize(iCell);
      sum += Us.at(iCell, i) * size[IX]*size[IY]*(ndim==3 ? size[IZ] : 1.0);
    }, mass_local );
    GlobalMpiSession::get_comm_world().MPI_Allreduce( &mass_local, &mass, 1, MpiComm::MPI_Op_t::SUM );
    return mass;
  }
};

// Enable THINC for rho and for the passive scalars
std::string thinc_config( const std::string& type )
{
  return "[hydro]\nthinc=" + type + "\n[passive_scalars]\nthinc=" + type + "\n";
}

void test_blast( int ndim, const std::string& thinc = "none" )
{
  TestSetup setup( ndim, 3, 5, thinc_config(thinc) );
  UserData& U = setup.U;
  InitialConditionsFactory::make_instance( "blast", setup.configMap, setup.foreach_cell, setup.timers )->init( U );

  U.new_fields<passive_scalar_t>( std::set<std::string>(setup.names.begin(), setup.names.end()) );
  {
    auto Us = setup.get_scalars();
    auto Uh = U.getAccessor( {{"rho", 0}} );
    auto cells = setup.foreach_cell.getCellMetaData();
    setup.foreach_cell.foreach_cell( "init_scalars", U.getShape(),
      KOKKOS_LAMBDA( const CellIndex& iCell )
    {
      const auto pos = cells.getCellCenter(iCell);
      // Patches of metallicity along y (1/10 in CO) and of ionization along x, with sharp edges and trace species
      const int patch_Z = (int)Kokkos::floor(pos[IY]*8) % 3;
      const int patch_x = (int)Kokkos::floor(pos[IX]*5) % 3;
      const real_t Z = patch_Z == 0 ? 1e-6 : patch_Z == 1 ? 1e-2 : 3e-2;
      const real_t x_H2  = patch_x == 0 ? 0.1 : patch_x == 1 ? 1e-12 : 0.2;
      const real_t x_HII = patch_x == 0 ? 1e-8 : patch_x == 1 ? 1 - 1e-4 : 0.3;
      const real_t x_HeII = patch_x == 0 ? 1e-10 : patch_x == 1 ? 0.95 : 0.4;
      const real_t x_OII = patch_x == 0 ? 0.0 : patch_x == 1 ? 1 - 1e-3 : 0.6;

      const real_t rho = Uh.at(iCell, 0);
      const real_t X_H = 1 - X_HE - Z;
      Us.at(iCell, IH_I)   = rho * X_H * (1 - x_HII - x_H2);
      Us.at(iCell, IH_II)  = rho * X_H * x_HII;
      Us.at(iCell, IH2)    = rho * X_H * x_H2;
      Us.at(iCell, IHE_I)  = rho * X_HE * (1 - x_HeII);
      Us.at(iCell, IHE_II) = rho * X_HE * x_HeII;
      Us.at(iCell, IO_I)   = rho * 0.9*Z * (1 - x_OII);
      Us.at(iCell, IO_II)  = rho * 0.9*Z * x_OII;
      Us.at(iCell, ICO)    = rho * 0.1*Z;
      Us.at(iCell, IDYE)   = ( pos[IX] > 0.3 && pos[IX] < 0.62 ) ? rho : 0.0;
    });
  }

  std::array<real_t, NB_SCALARS> mass_init;
  for( int i=0; i<NB_SCALARS; i++ )
    mass_init[i] = setup.total_mass(i);

  setup.run( "HydroUpdate_passive_scalars_CMA", 20 );

  auto Us = setup.get_scalars();
  auto Uh = U.getAccessor( {{"rho", 0}} );
  real_t sum_error = 0, He_error = 0, X_min = 1, rho_max = 0;
  setup.foreach_cell.reduce_cell( "check_scalars", U.getShape(),
    KOKKOS_LAMBDA( const CellIndex& iCell, real_t& sum_error, real_t& He_error, real_t& X_min, real_t& rho_max )
  {
    const real_t rho = Uh.at(iCell, 0);
    real_t sum = 0;
    for( int i=0; i<NB_SCALARS; i++ )
    {
      const real_t X = Us.at(iCell, i) / rho;
      X_min = Kokkos::fmin( X_min, X );
      if( i != IDYE )
        sum += X;
    }
    const real_t He = ( Us.at(iCell, IHE_I) + Us.at(iCell, IHE_II) ) / rho;
    sum_error = Kokkos::fmax( sum_error, Kokkos::fabs(sum - 1) );
    He_error = Kokkos::fmax( He_error, Kokkos::fabs(He/X_HE - 1) );
    rho_max = Kokkos::fmax( rho_max, rho );
  }, Kokkos::Max<real_t>(sum_error), Kokkos::Max<real_t>(He_error), Kokkos::Min<real_t>(X_min), Kokkos::Max<real_t>(rho_max) );

  // The tolerances are the round-off of single precision scalars
  EXPECT_LT( sum_error, 3e-7 ) << "The species do not sum to rho";
  EXPECT_LT( He_error, 3e-6 ) << "The uniform abundance of He has changed";
  EXPECT_GE( X_min, -1e-7 ) << "Negative scalars";
  for( int i=0; i<NB_SCALARS; i++ )
    EXPECT_NEAR( setup.total_mass(i)/mass_init[i], 1, 1e-6 ) << setup.names[i] << " is not conserved";

  // Check that the blast is moving the gas : the test is trivial otherwise
  real_t rho_max_global = 0;
  GlobalMpiSession::get_comm_world().MPI_Allreduce( &rho_max, &rho_max_global, 1, MpiComm::MPI_Op_t::MAX );
  EXPECT_GT( rho_max_global, 1.5 );
}

// Mean error on a dye advected along the diagonal of a periodic 2D box by a uniform flow
real_t advection_error( const std::string& updater_id )
{
  TestSetup setup( 2, 4, 4 ); // 64x64 cells
  UserData& U = setup.U;
  U.new_fields( std::set<std::string>(setup.hydro_names.begin(), setup.hydro_names.end()) );
  U.new_fields<passive_scalar_t>( std::set<std::string>(setup.names.begin(), setup.names.end()) );

  const real_t v = 1;
  auto cells = setup.foreach_cell.getCellMetaData();
  auto dye = KOKKOS_LAMBDA( real_t x, real_t y )
  {
    return 1 + 0.5 * Kokkos::sin(2*M_PI*x) * Kokkos::sin(2*M_PI*y);
  };
  {
    auto Us = setup.get_scalars();
    auto Uh = U.getAccessor( {{"rho", 0}, {"e_tot", 1}, {"rho_vx", 2}, {"rho_vy", 3}, {"rho_vz", 4}, {"e_int", 5}} );
    setup.foreach_cell.foreach_cell( "init_advection", U.getShape(),
      KOKKOS_LAMBDA( const CellIndex& iCell )
    {
      const auto pos = cells.getCellCenter(iCell);
      Uh.at(iCell, 0) = 1;
      Uh.at(iCell, 1) = 1 + v*v; // e_int + e_kin
      Uh.at(iCell, 2) = v;
      Uh.at(iCell, 3) = v;
      Uh.at(iCell, 4) = 0;
      Uh.at(iCell, 5) = 1;
      for( int i=0; i<NB_SCALARS; i++ )
        Us.at(iCell, i) = i == IDYE ? dye(pos[IX], pos[IY]) : 1.0/(NB_SCALARS-1);
    });
  }

  const real_t shift = v * setup.run( updater_id, 100 );

  auto Us = setup.get_scalars();
  real_t error_local = 0, error = 0;
  setup.foreach_cell.reduce_cell( "advection_error", U.getShape(),
    KOKKOS_LAMBDA( const CellIndex& iCell, real_t& sum )
  {
    const auto pos = cells.getCellCenter(iCell);
    sum += Kokkos::fabs( Us.at(iCell, IDYE) - dye(pos[IX]-shift, pos[IY]-shift) );
  }, error_local );
  GlobalMpiSession::get_comm_world().MPI_Allreduce( &error_local, &error, 1, MpiComm::MPI_Op_t::SUM );
  return error / (64*64);
}

struct ClumpErrors
{
  real_t mixing;  // Mean of X_He in H
  real_t density; // Relative L1 error on rho, compared to the clump moved without deformation
};

// Advect a dense clump of H in He at constant pressure
ClumpErrors clump_errors( const std::string& thinc )
{
  const real_t vx = 2, vy = 1;
  TestSetup setup( 2, 4, 4, thinc_config(thinc) ); // 64x64 cells
  UserData& U = setup.U;
  U.new_fields( std::set<std::string>(setup.hydro_names.begin(), setup.hydro_names.end()) );
  U.new_fields<passive_scalar_t>( std::set<std::string>(setup.names.begin(), setup.names.end()) );

  auto cells = setup.foreach_cell.getCellMetaData();
  {
    auto Us = setup.get_scalars();
    auto Uh = U.getAccessor( {{"rho", 0}, {"e_tot", 1}, {"rho_vx", 2}, {"rho_vy", 3}, {"rho_vz", 4}, {"e_int", 5}} );
    setup.foreach_cell.foreach_cell( "init_clump", U.getShape(),
      KOKKOS_LAMBDA( const CellIndex& iCell )
    {
      const auto pos = cells.getCellCenter(iCell);
      const real_t r = Kokkos::hypot( pos[IX]-0.5, pos[IY]-0.5 );
      const bool in_clump = r < 0.15;
      const real_t rho = in_clump ? 100 : 1, e_int = 1;
      Uh.at(iCell, 0) = rho;
      Uh.at(iCell, 1) = e_int + 0.5*rho*(vx*vx + vy*vy);
      Uh.at(iCell, 2) = rho*vx;
      Uh.at(iCell, 3) = rho*vy;
      Uh.at(iCell, 4) = 0;
      Uh.at(iCell, 5) = e_int;
      for( int i=0; i<NB_SCALARS; i++ )
        Us.at(iCell, i) = 0;
      Us.at(iCell, in_clump ? IH_I : IHE_I) = rho;
      Us.at(iCell, IDYE) = in_clump ? rho : 0;
    });
  }

  const real_t time = setup.run( "HydroUpdate_passive_scalars_CMA", 300 );

  auto Us = setup.get_scalars();
  auto Uh = U.getAccessor( {{"rho", 0}} );
  real_t mixed_local = 0, mixed = 0, drho_local = 0, drho = 0, rho_local = 0, rho_tot = 0, sum_error = 0;
  setup.foreach_cell.reduce_cell( "clump_errors", U.getShape(),
    KOKKOS_LAMBDA( const CellIndex& iCell, real_t& mixed, real_t& drho, real_t& rho_tot, real_t& sum_error )
  {
    const real_t rho = Uh.at(iCell, 0);
    const real_t X_H = Us.at(iCell, IH_I)/rho, X_He = Us.at(iCell, IHE_I)/rho;
    mixed += rho*X_H*X_He / (64*64);
    sum_error = Kokkos::fmax( sum_error, Kokkos::fabs(X_H + X_He - 1) );
    sum_error = Kokkos::fmax( sum_error, Kokkos::fmax(-X_H, -X_He) );

    // Distance to the center of the clump, in the periodic box
    const auto pos = cells.getCellCenter(iCell);
    const real_t dx = pos[IX] - 0.5 - vx*time, dy = pos[IY] - 0.5 - vy*time;
    const real_t r = Kokkos::hypot( dx - Kokkos::round(dx), dy - Kokkos::round(dy) );
    drho += Kokkos::fabs( rho - (r < 0.15 ? 100 : 1) );
    rho_tot += rho;
  }, Kokkos::Sum<real_t>(mixed_local), Kokkos::Sum<real_t>(drho_local), Kokkos::Sum<real_t>(rho_local), Kokkos::Max<real_t>(sum_error) );
  EXPECT_LT( sum_error, 3e-7 ) << "The species do not sum to rho, or are negative";

  const MpiComm& comm = GlobalMpiSession::get_comm_world();
  comm.MPI_Allreduce( &mixed_local, &mixed, 1, MpiComm::MPI_Op_t::SUM );
  comm.MPI_Allreduce( &drho_local, &drho, 1, MpiComm::MPI_Op_t::SUM );
  comm.MPI_Allreduce( &rho_local, &rho_tot, 1, MpiComm::MPI_Op_t::SUM );
  return { mixed / setup.total_mass(IH_I), drho / rho_tot };
}

} // namespace

TEST( Test_PassiveScalars_CMA, blast_2D ) { test_blast( 2 ); }
TEST( Test_PassiveScalars_CMA, blast_3D ) { test_blast( 3 ); }

TEST( Test_PassiveScalars_CMA, blast_2D_thinc_1D ) { test_blast( 2, "1D" ); }
TEST( Test_PassiveScalars_CMA, blast_3D_thinc_1D ) { test_blast( 3, "1D" ); }
TEST( Test_PassiveScalars_CMA, blast_2D_thinc_QQ ) { test_blast( 2, "QQ" ); }
TEST( Test_PassiveScalars_CMA, blast_3D_thinc_QQ ) { test_blast( 3, "QQ" ); }

TEST( Test_PassiveScalars_CMA, clump )
{
  const ClumpErrors none = clump_errors( "none" );
  for( const std::string& thinc : {"1D", "QQ"} )
  {
    const ClumpErrors errors = clump_errors( thinc );
    std::cout << "THINC " << thinc << " : mean X_He in H " << errors.mixing << " (without THINC " << none.mixing << ")"
              << ", error on rho " << errors.density << " (without THINC " << none.density << ")" << std::endl;
    EXPECT_LT( errors.mixing, 0.5 * none.mixing );
    // Fails if the motion along the face is ignored : the clump is cut into sharp stripes
    EXPECT_LT( errors.density, 0.6 * none.density );
  }
}

TEST( Test_PassiveScalars_CMA, advection )
{
  const real_t error_first_order = advection_error( "HydroUpdate_passive_scalars" );
  const real_t error_CMA = advection_error( "HydroUpdate_passive_scalars_CMA" );
  std::cout << "Mean error : first order " << error_first_order << ", CMA " << error_CMA << std::endl;
  EXPECT_LT( error_CMA, 0.25 * error_first_order );
}

TEST( Test_PassiveScalars_CMA, invalid_inputs )
{
  auto make_updater = []( const std::string& config )
  {
    ConfigMap configMap( "[mesh]\nndim=2\n[amr]\nbx=4\nby=4\nbz=1\n" + config );
    AMRmesh amr_mesh( 2, std::array<bool,3>{true, true, true}, 2, 2 );
    ForeachCell foreach_cell( amr_mesh, configMap );
    Timers timers;
    HyperbolicUpdateFactory::make_instance( "HydroUpdate_passive_scalars_CMA", configMap, foreach_cell, timers );
  };
  const std::string names = "[run]\npassive_scalars_names=fH_I,fH_II,dye\n";

  EXPECT_NO_THROW( make_updater( names + "[passive_scalars]\ncma_species=fH_I,fH_II\n" ) );
  // No list of species
  EXPECT_THROW( make_updater( names ), std::runtime_error );
  // Species that is not a passive scalar
  EXPECT_THROW( make_updater( names + "[passive_scalars]\ncma_species=fH_I,fH_II,fH2\n" ), std::runtime_error );
  // Species listed twice
  EXPECT_THROW( make_updater( names + "[passive_scalars]\ncma_species=fH_I,fH_II,fH_I\n" ), std::runtime_error );
  // Unrelated scalar in the species
  EXPECT_THROW( make_updater( names + "[passive_scalars]\ncma_species=fH_I,fH_II,dye\n" ), std::runtime_error );
  // The linear remap does not conserve the sum of the species
  EXPECT_THROW( make_updater( names + "[passive_scalars]\ncma_species=fH_I,fH_II\n[amr]\nremap=MapUserData_linear\n" ), std::runtime_error );
}

TEST( Test_PassiveScalars_CMA, invalid_thinc )
{
  TestSetup setup( 2, 3, 3, "[passive_scalars]\nthinc=QQ\n" );
  InitialConditionsFactory::make_instance( "blast", setup.configMap, setup.foreach_cell, setup.timers )->init( setup.U );
  setup.U.new_fields<passive_scalar_t>( std::set<std::string>(setup.names.begin(), setup.names.end()) );
  EXPECT_THROW( setup.run( "HydroUpdate_passive_scalars_CMA", 1 ), std::runtime_error );
}

TEST( Test_PassiveScalars_CMA, invalid_sum )
{
  TestSetup setup( 2, 3, 3 );
  InitialConditionsFactory::make_instance( "blast", setup.configMap, setup.foreach_cell, setup.timers )->init( setup.U );
  setup.U.new_fields<passive_scalar_t>( std::set<std::string>(setup.names.begin(), setup.names.end()) );
  auto Us = setup.get_scalars();
  auto Uh = setup.U.getAccessor( {{"rho", 0}} );
  setup.foreach_cell.foreach_cell( "init_scalars", setup.U.getShape(),
    KOKKOS_LAMBDA( const CellIndex& iCell )
  {
    for( int i=0; i<NB_SCALARS; i++ )
      Us.at(iCell, i) = 0.9 * Uh.at(iCell, 0) / (NB_SCALARS-1); // 10% of the mass is not in the species
  });
  EXPECT_THROW( setup.run( "HydroUpdate_passive_scalars_CMA", 1 ), std::runtime_error );
}

TEST( Test_PassiveScalars_CMA, stochastic_round )
{
  rand::CellRandom rand_gen( 42, 0, 0, 0, 0 );

  // Values that are exact in single precision are not modified
  for( float x : {0.f, 1.f, -0.1f, 3e-30f, 1e20f} )
    for( int n=0; n<100; n++ )
      EXPECT_EQ( stochastic_round( x, rand_gen.drand() ), x );

  if( std::is_same_v<passive_scalar_t, double> )
    GTEST_SKIP() << "Nothing to round with passive scalars in double precision";

  // Other values are rounded to one of the two enclosing floats, and preserved on average
  for( double x : {0.1, -0.1, 1 + 1e-8, 1 - 1e-9, 3e-30, 1e20 + 1e12} )
  {
    const double spacing = std::nextafter( std::fabs((float)x), INFINITY ) - std::fabs((float)x);
    const int N = 1000000;
    double mean_error = 0;
    for( int n=0; n<N; n++ )
    {
      const double error = stochastic_round( x, rand_gen.drand() ) - x;
      ASSERT_LT( std::fabs(error), spacing );
      mean_error += error/N;
    }
    EXPECT_LT( std::fabs(mean_error), 5 * 0.5*spacing / std::sqrt(N) ) << "Biased rounding of " << x;
  }

  // Variations under the precision are not lost
  float sum_nearest = 1, sum_stochastic = 1;
  for( int n=0; n<1000000; n++ )
  {
    sum_nearest = static_cast<double>(sum_nearest) + 1e-8;
    sum_stochastic = stochastic_round( static_cast<double>(sum_stochastic) + 1e-8, rand_gen.drand() );
  }
  EXPECT_EQ( sum_nearest, 1 );
  EXPECT_NEAR( sum_stochastic, 1.01, 2e-4 );
}

} // namespace dyablo
