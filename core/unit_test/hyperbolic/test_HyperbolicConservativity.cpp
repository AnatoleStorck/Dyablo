/**
 * Test all HyperbolicUpdate implementations for conservativity
 * 
 * For each HyperbolicUpdate registered in the factory int 2d/3d :
 * - Generate a low resolution blast with a few AMR levels in 2d / 3d,
 * - Execute HyperbolicUpdate for a few iterations
 * - Check that the total mass and energy are conserved
 * 
 * Same for the solvers with hydro/thinc, on a dense supersonic clump moving through the AMR levels.
 * The density must also stay above the one of the surrounding gas.
 * 
 * Target conservativity for each HyperbolicUpdate kernel can be 
 * personalized in expected_conservativity_percent()
 * Generate vizualization output files with the same name for 
 * each HyperbolicUpdate/dim pair : use --gtest_filter to run a 
 * specific Kernel/dim and view the result
 **/
#include "hyperbolic/HyperbolicUpdate.h"

#include "gtest/gtest.h"

#include "utils/mpi/GlobalMpiSession.h"
#include "utils/monitoring/Timers.h"
#include "foreach_cell/ForeachCell.h"
#include "compute_dt/Compute_dt.h"
#include "init/InitialConditions.h"
#include "io/IOManager.h"
#include "mpi/GhostCommunicator.h"
#include "user_data/UserData.h"
#include "user_data/FieldAccessor.h"

using blockSize_t    = Kokkos::Array<uint32_t, 3>;

using Device = Kokkos::DefaultExecutionSpace;

namespace dyablo {

real_t expected_conservativity_percent( const std::string& HyperbolicUpdate_id )
{
  static std::map<std::string, real_t> expected_map =
  {
    {"HydroUpdate_hancock", 1},
    {"MHDUpdate_hancock", 1},
    // Add custom conservativity target for non-conservative Solvers
  };
  real_t expected_default = 1e-10;

  auto it = expected_map.find( HyperbolicUpdate_id );
  if(it == expected_map.end() )
    return expected_default;
  else
    return it->second;
}

using DiagArray = std::array<real_t, 2>;

struct DiagosticsFunctor {
  DiagosticsFunctor(ForeachCell& foreach_cell)
    : foreach_cell(foreach_cell) 
    {}

  DiagArray compute(const UserData &U_) {
    int ndim = foreach_cell.getDim();

    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

    enum VarIndex_diag{ ID, IE, IU, IV, IW };

    UserData::FieldAccessor U = U_.getAccessor( {
      {"rho", ID},
      {"e_tot", IE},
      {"rho_vx", IU},
      {"rho_vy", IV},
      {"rho_vz", IW}
    } );

    real_t mass = 0.0, energy = 0.0;
    foreach_cell.reduce_cell( "compute_diagnostics", U.getShape(),
    KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell, real_t& mass, real_t &energy)
    {
      auto cell_size = cells.getCellSize(iCell);
      real_t dx = cell_size[IX];
      real_t dy = cell_size[IY];
      real_t dz = cell_size[IZ];
      real_t dV = dx*dy*(ndim==3 ? dz : 1.0);
      
      real_t rho = U.at(iCell,ID);
      real_t e_tot = U.at(iCell,IE);

      mass   += dV * rho;
      energy += dV * e_tot;

    }, Kokkos::Sum<real_t>(mass), Kokkos::Sum<real_t>(energy) );

    DiagArray res_local {mass, energy};
    DiagArray res;
    auto m_communicator = GlobalMpiSession::get_comm_world();
    m_communicator.MPI_Allreduce(res_local.data(), res.data(), 2, MpiComm::MPI_Op_t::SUM);
    return res;    
  }

  ForeachCell &foreach_cell;
};


std::shared_ptr<AMRmesh> init_amr_mesh( ConfigMap& configMap )
{
  int ndim = configMap.getValue<int>("mesh", "ndim", -1); // ndim was set prior to calling init_amr_mesh()
  BoundaryConditionType bxmin  = configMap.getValue<BoundaryConditionType>("mesh","boundary_type_xmin", BC_PERIODIC);
  BoundaryConditionType bxmax  = configMap.getValue<BoundaryConditionType>("mesh","boundary_type_xmax", BC_PERIODIC);
  BoundaryConditionType bymin  = configMap.getValue<BoundaryConditionType>("mesh","boundary_type_ymin", BC_PERIODIC);
  BoundaryConditionType bymax  = configMap.getValue<BoundaryConditionType>("mesh","boundary_type_ymax", BC_PERIODIC);
  BoundaryConditionType bzmin  = configMap.getValue<BoundaryConditionType>("mesh","boundary_type_zmin", BC_PERIODIC);
  BoundaryConditionType bzmax  = configMap.getValue<BoundaryConditionType>("mesh","boundary_type_zmax", BC_PERIODIC);
  std::array<bool,3> periodic = {
    bxmin == BC_PERIODIC || bxmax == BC_PERIODIC,
    bymin == BC_PERIODIC || bymax == BC_PERIODIC,
    bzmin == BC_PERIODIC || bzmax == BC_PERIODIC
  };
  int amr_level_min = configMap.getValue<int>("amr","level_min", 2);
  int amr_level_max = configMap.getValue<int>("amr","level_max", 4);
  return std::make_shared<AMRmesh>( ndim, periodic, amr_level_min, amr_level_max );
}

void run_test(int ndim, std::string HyperbolicUpdate_id, const std::string& thinc = "none" ) {
  std::cout << "// =========================================\n";
  std::cout << "// Testing " << HyperbolicUpdate_id << "\n";
  std::cout << "// =========================================\n";

  bool has_mhd = HyperbolicUpdate_id.find("MHD") != std::string::npos;
  bool is_glm  = HyperbolicUpdate_id.find("GLM") != std::string::npos;
  bool is_gravity = HyperbolicUpdate_id.find("gravity") != std::string::npos;
  bool is_rhd = HyperbolicUpdate_id.find("Rad") != std::string::npos;
  bool is_passive = HyperbolicUpdate_id.find("passive_scalar") != std::string::npos;

  if( is_gravity )
    GTEST_SKIP();
  
  if( is_rhd )
    GTEST_SKIP();

  if ( is_passive )
    GTEST_SKIP();

  // Content of .ini file used to configure configmap and HydroParams
  std::string configmap_str;
  if (has_mhd) {
    configmap_str = 
        "[output]\n"
        "outputPrefix=test_Conservativity\n"
        "write_variables=rho,e_tot,Bx,By,Bz,level,rank\n"
        "enable_hdf5=on\n"
        "[amr]\n"
        "use_block_data=yes\n"
        "\n";
  }
  else {
    configmap_str = 
        "[output]\n"
        "outputPrefix=test_Conservativity\n"
        "write_variables=rho,e_tot,level,rank\n"
        "enable_hdf5=on\n"
        "[amr]\n"
        "use_block_data=yes\n"
        "\n";
  }

  if( thinc != "none" )
    configmap_str +=
        "[hydro]\n"
        "thinc=" + thinc + "\n"
        "store_rho_fluxes=true\n"
        "[blast]\n"
        "density_in=100\n"
        "density_out=1\n"
        "pressure_in=1\n"
        "pressure_out=1\n"
        "velocity_in=40,40,40\n"
        "velocity_out=40,40,40\n";

  ConfigMap configMap(configmap_str);

  // Set ndim in configmap
  configMap.getValue<int>("mesh", "ndim", ndim);
  // block sizes with ghosts
  configMap.getValue<uint32_t>("amr", "bx", 4);
  configMap.getValue<uint32_t>("amr", "by", 4);
  configMap.getValue<uint32_t>("amr", "bz", (ndim == 2 ? 1 : 4));

  auto amr_mesh = init_amr_mesh(configMap);
  ForeachCell foreach_cell(*amr_mesh, configMap);
  Timers timers;  
  
  // Initializing kernels
  std::cout << " . Initializing kernels" << std::endl;
  std::unique_ptr<Compute_dt> compute_dt;
  std::unique_ptr<HyperbolicUpdate> updater;
  std::unique_ptr<IOManager> iomanager;
  {
    std::string compute_dt_id = configMap.getValue<std::string>("dt", "dt_kernel", "Compute_dt_hydro");
    compute_dt = Compute_dtFactory::make_instance("Compute_dt_hydro",
                                                  configMap,
                                                  foreach_cell, 
                                                  timers);

    updater = HyperbolicUpdateFactory::make_instance(HyperbolicUpdate_id, 
                                                configMap, 
                                                foreach_cell,
                                                timers);

    iomanager = IOManagerFactory::make_instance("IOManager_hdf5", 
                                                configMap, 
                                                foreach_cell,
                                                timers);
  }

  // Initializing data (U + amr_mesh)
  std::cout << " . Initializing data" << std::endl;
  UserData U( configMap, foreach_cell );
  {
    std::string init_name = configMap.getValue<std::string>("hydro", "problem", "blast");
    if (has_mhd)
      init_name = "MHD_" + init_name;

    auto initial_conditions = InitialConditionsFactory::make_instance(
                                init_name, 
                                configMap,
                                foreach_cell,
                                timers);

    initial_conditions->init(U);

    // Compute_dt_hydro is also used for MHD : it reads the Hydro state, which includes e_int
    // TODO: also add dual energy to MHD policy so this is not needed anymore 🗿
    if( has_mhd && !U.has_field("e_int") )
      U.new_fields({"e_int"});
  }

  int hydro_ghost_count;
  {          
    if( HyperbolicUpdate_id.find("oneneighbor") != std::string::npos )
      hydro_ghost_count = 2; // Could be 1 but other kernels may need 2
    else if( HyperbolicUpdate_id.find("hancock") != std::string::npos )
      hydro_ghost_count = 4;
    else
      hydro_ghost_count = 2;

    hydro_ghost_count = std::min( {U.getShape().bx, U.getShape().by, (uint32_t)hydro_ghost_count} );
  }

  GhostCommunicator ghost_comm(*amr_mesh, U.getShape(), hydro_ghost_count);

  auto exchange_ghosts = [&](const UserData& U)
  {  
    std::vector< UserData::FieldAccessor::FieldInfo > fields_to_exchange;
    int i=0;
    for( const std::string& field : U.getEnabledFields() )
    {
      fields_to_exchange.push_back( {field, i} );
      i++;
    }
    auto Uin = U.getAccessor( fields_to_exchange );
    ghost_comm.exchange_ghosts(Uin);
  };
  exchange_ghosts( U );


  DiagosticsFunctor diags(foreach_cell);
  real_t nb_thinc_faces = 0;
  {
    // Computing initial mass and energy
    std::cout << " . Computing initial quantities" << std::endl;
    DiagArray diag0 = diags.compute(U);
    
    ScalarSimulationData scalar_data;

    // Advancing a few steps
    std::cout << " . Running hydro solver" << std::endl;
    constexpr int nsteps = 10;
    real_t time = 0;
    scalar_data.set<int>("iter", 0);
    scalar_data.set<real_t>("time", time);
    iomanager->save_snapshot(U, scalar_data);
    for (int i=0; i < nsteps; ++i) {
      compute_dt->compute_dt(U, scalar_data);
      exchange_ghosts( U );

      // TODO automatic new fields according to kernel
      U.new_fields({"rho_next", "e_tot_next", "rho_vx_next", "rho_vy_next", "rho_vz_next"});
      if( !has_mhd )
        U.new_fields({"e_int_next"}); // dual-energy internal energy (Hydro state)
      if( has_mhd ) {
        U.new_fields({"Bx_next", "By_next", "Bz_next"});
        if ( is_glm ) {
          if (!U.has_field("psi"))
            U.new_fields({"psi"});
          U.new_fields({"psi_next"});
        }
      }

      updater->update(U, scalar_data); 

      if( thinc != "none" )
      {
        auto Uthinc = U.getAccessor( {{"thinc_faces", 0}} );
        foreach_cell.reduce_cell( "count_thinc_faces", Uthinc.getShape(),
          KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell, real_t& count )
        {
          for( int faces = Uthinc.at(iCell, 0); faces > 0; faces /= 2 )
            count += faces % 2;
        }, nb_thinc_faces );
        for( const std::string& field : U.getEnabledFields() )
          if( field.starts_with("Flux_") || field == "thinc_faces" )
            U.delete_field( field );
      }

      U.move_field( "rho", "rho_next" ); 
      U.move_field( "e_tot", "e_tot_next" ); 
      if( !has_mhd )
        U.move_field( "e_int", "e_int_next" );
      U.move_field( "rho_vx", "rho_vx_next" ); 
      U.move_field( "rho_vy", "rho_vy_next" ); 
      U.move_field( "rho_vz", "rho_vz_next" );
      if( has_mhd )
      {
        U.move_field( "Bx", "Bx_next" ); 
        U.move_field( "By", "By_next" ); 
        U.move_field( "Bz", "Bz_next" );
        if ( is_glm )
          U.move_field( "psi", "psi_next" );
      }         
      
      time += scalar_data.get<real_t>("dt");
      scalar_data.set<int>("iter", i+1);
      scalar_data.set<real_t>("time",time);
      iomanager->save_snapshot(U, scalar_data);
      
      std::cout << "   Iteration #" << i << std::endl;
    }

    // 4- Computing final mass and energy
    std::cout << " . Computing final quantities" << std::endl;
    DiagArray diag1 = diags.compute(U);

    // 5- Checking values
    std::cout << " . Final conservation :" << std::endl;
    std::cout << "Quantity\tInitial\tFinal\tVariation\tPercent" << std::endl;
    real_t dM = diag1[0] - diag0[0];
    real_t dE = diag1[1] - diag0[1];
    real_t pct_M = 100.0*dM/diag0[0];
    real_t pct_E = 100.0*dE/diag0[1];
    std::cout << "Mass\t" << diag0[0] << "\t" << diag1[0] << "\t" << dM << "\t" << pct_M << std::endl;
    std::cout << "Energy\t" << diag0[1] << "\t" << diag1[1] << "\t" << dE << "\t" << pct_E << std::endl;

    real_t percent_threshold = expected_conservativity_percent(HyperbolicUpdate_id);
    EXPECT_LT(fabs(pct_M), percent_threshold) << "Mass is not conserved at less than " << percent_threshold << "% !";
    EXPECT_LT(fabs(pct_E), percent_threshold) << "Energy is not conserved at less than " << percent_threshold << "% !";
    if( thinc != "none" )
    {
      real_t nb_thinc_faces_tot = 0;
      GlobalMpiSession::get_comm_world().MPI_Allreduce(&nb_thinc_faces, &nb_thinc_faces_tot, 1, MpiComm::MPI_Op_t::SUM);
      EXPECT_GT(nb_thinc_faces_tot, 0) << "THINC was not used";

      auto Urho = U.getAccessor( {{"rho", 0}} );
      real_t rho_min = 1;
      foreach_cell.reduce_cell( "rho_min", Urho.getShape(),
        KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell, real_t& rho_min )
      {
        rho_min = Kokkos::fmin( rho_min, Urho.at(iCell, 0) );
      }, Kokkos::Min<real_t>(rho_min) );
      EXPECT_GT(rho_min, 1 - 1e-6) << "The density went under the initial minimum";
    }
  }

}

}

class Test_Conservativity 
  : public testing::TestWithParam<std::tuple<int, std::string>> 
{};

TEST_P(Test_Conservativity, mass_and_energy_conserved)
{
  int ndim = std::get<0>(GetParam());
  std::string id = std::get<1>(GetParam());
  dyablo::run_test(ndim, id );
}

INSTANTIATE_TEST_SUITE_P(
    Test_Conservativity, Test_Conservativity,
    testing::Combine(
        testing::Values(2,3),
        testing::ValuesIn( dyablo::HyperbolicUpdateFactory::get_available_ids() )
    ),
    [](const testing::TestParamInfo<Test_Conservativity::ParamType>& info) {
      std::string name = 
          (std::get<0>(info.param) == 2 ? std::string("2D") : std::string("3D"))
          + "_" + std::get<1>(info.param);
      return name;
    }
);

class Test_Conservativity_THINC
  : public testing::TestWithParam<std::tuple<int, std::string, std::string>>
{};

TEST_P(Test_Conservativity_THINC, mass_and_energy_conserved)
{
  auto [ndim, id, thinc] = GetParam();
  dyablo::run_test(ndim, id, thinc);
}

INSTANTIATE_TEST_SUITE_P(
    Test_Conservativity_THINC, Test_Conservativity_THINC,
    testing::Combine(
        testing::Values(2,3),
        testing::Values("HydroUpdate_euler", "HydroUpdate_euler_dual_energy"),
        testing::Values("1D", "QQ")
    ),
    [](const testing::TestParamInfo<Test_Conservativity_THINC::ParamType>& info) {
      return std::to_string(std::get<0>(info.param)) + "D_" + std::get<1>(info.param) + "_" + std::get<2>(info.param);
    }
);
