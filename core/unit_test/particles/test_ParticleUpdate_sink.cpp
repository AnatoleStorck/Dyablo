#include "gtest/gtest.h"

#include "amr/AMRmesh.h"
#include "particles/ForeachParticle.h"
#include "particles/ParticleUpdate.h"
#include "passive_scalars/passive_scalar_type.h"
#include "refine_condition/RefineCondition.h"
#include "user_data/FieldAccessor.h"
#include "user_data/ParticleAccessor.h"

namespace dyablo
{

namespace {

using pos_t = Kokkos::Array<real_t, 3>;

constexpr real_t dx = 1.0/32;     // cell size of the level-2 meshes below (8^3 blocks)
constexpr real_t gamma0 = 1.4;
constexpr real_t n_jeans = 4;     // [sink] n_jeans default
constexpr real_t G = 1;           // [gravity] 4_Pi_G of every test

/// Uniform pressure at which, in cells of size dx, gas denser than rho_crit is Jeans-unstable :
/// rho_J = pi*gamma0*P/(rho*G*(n_jeans*dx)^2) = rho_crit^2/rho
real_t jeans_pressure( real_t rho_crit )
{
  return G * (n_jeans*dx*rho_crit) * (n_jeans*dx*rho_crit) / ( M_PI * gamma0 );
}

/// Jeans density (see sink_jeans_density()) of gas of density rho and pressure P, in cells of size dx
real_t jeans_density( real_t rho, real_t P )
{
  return M_PI * gamma0 * P / rho / ( G * n_jeans*n_jeans * dx*dx );
}

std::string to_string_exact( real_t x )
{
  std::ostringstream s;
  s << std::setprecision(17) << x;
  return s.str();
}

/// Periodic 3D mesh at level `level` (8^3 blocks) + the sink test config, with G = 1.
/// refine_first_octant : refine the first octant (x,y,z in [0,0.25)) once, so that
/// level_max = level+1 there.
/// extra_config is appended inside the [sink] section (it may open other sections).
struct SinkTestSetup
{
  std::shared_ptr<AMRmesh> amr_mesh;
  std::unique_ptr<ConfigMap> configMap;
  std::unique_ptr<ForeachCell> foreach_cell;
  std::unique_ptr<UserData> U;

  SinkTestSetup( int level, const std::string& extra_config = "", bool refine_first_octant = false,
                 const std::string& mass_sink_seed = "1e-4", const std::string& m_target = "1" )
  {
    const int level_max = refine_first_octant ? level+1 : level;
    amr_mesh = std::make_shared<AMRmesh>( 3, std::array<bool,3>{true,true,true}, level, level_max );
    if( refine_first_octant )
    {
      if( GlobalMpiSession::get_comm_world().MPI_Comm_rank() == 0 )
        amr_mesh->setMarker(0, 1);
      amr_mesh->adapt();
    }
    amr_mesh->loadBalance();

    std::string config_str =
      "[amr]\n"
      "use_block_data=true\n"
      "bx=8\n"
      "by=8\n"
      "bz=8\n"
      "level_max=" + std::to_string(level_max) + "\n"
      "[mesh]\n"
      "ndim=3\n"
      "[hydro]\n"
      "gamma0=1.4\n"
      "[gravity]\n"
      "4_Pi_G=12.566370614359172\n"     // G = 1 in code units
      "[sink]\n"
      "mass_sink_seed=" + mass_sink_seed + "\n"
      "m_target=" + m_target + "\n"
      + extra_config;
    configMap = std::make_unique<ConfigMap>(config_str);

    foreach_cell = std::make_unique<ForeachCell>( *amr_mesh, *configMap );
    U = std::make_unique<UserData>( *configMap, *foreach_cell );
  }
};

enum VarIndex_hydro{ IRho, IE_tot, IRho_vx, IRho_vy, IRho_vz, IE_int };

/// e_int (dual energy) is part of the hydro state read by the sink plugins
UserData::FieldAccessor hydro_accessor( UserData& U )
{
  U.new_fields( {"rho", "e_tot", "rho_vx", "rho_vy", "rho_vz", "e_int"} );
  return U.getAccessor( { {"rho",IRho}, {"e_tot",IE_tot},
                          {"rho_vx",IRho_vx}, {"rho_vy",IRho_vy}, {"rho_vz",IRho_vz},
                          {"e_int",IE_int} } );
}

/// Gas mass, momentum and angular momentum about `center` of the cells within half_width of
/// `center` along every axis (no periodic wrap : keep the window inside the domain).
/// Takes UserData rather than an accessor : the accretion module calls new_fields()
/// for its scratch fields, which reallocates the field storage and invalidates every
/// accessor taken before it, so this must fetch a fresh one on each call.
struct GasMoments { real_t m; real_t p[3]; real_t L[3]; };
GasMoments gas_moments( ForeachCell& foreach_cell, UserData& U, const pos_t& center, real_t half_width )
{
  auto Uin = U.getAccessor( { {"rho",IRho}, {"rho_vx",IRho_vx}, {"rho_vy",IRho_vy}, {"rho_vz",IRho_vz} } );
  ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();
  real_t loc[7] = {0,0,0,0,0,0,0};
  foreach_cell.reduce_cell( "gas_moments", Uin.getShape(),
    CELL_LAMBDA( const ForeachCell::CellIndex& iCell, real_t& m, real_t& px, real_t& py, real_t& pz,
                                                      real_t& Lx, real_t& Ly, real_t& Lz )
  {
    const pos_t c = cells.getCellCenter( iCell );
    const real_t r[3] = { c[IX]-center[IX], c[IY]-center[IY], c[IZ]-center[IZ] };
    if( FABS(r[0]) > half_width || FABS(r[1]) > half_width || FABS(r[2]) > half_width )
      return;
    const pos_t size = cells.getCellSize( iCell );
    const real_t V = size[IX]*size[IY]*size[IZ];
    const real_t p[3] = { Uin.at(iCell, IRho_vx)*V, Uin.at(iCell, IRho_vy)*V, Uin.at(iCell, IRho_vz)*V };
    m  += Uin.at(iCell, IRho) * V;
    px += p[0]; py += p[1]; pz += p[2];
    Lx += r[1]*p[2] - r[2]*p[1];
    Ly += r[2]*p[0] - r[0]*p[2];
    Lz += r[0]*p[1] - r[1]*p[0];
  }, loc[0], loc[1], loc[2], loc[3], loc[4], loc[5], loc[6]);
  real_t glob[7];
  GlobalMpiSession::get_comm_world().MPI_Allreduce( loc, glob, 7, MpiComm::MPI_Op_t::SUM );
  return { glob[0], {glob[1], glob[2], glob[3]}, {glob[4], glob[5], glob[6]} };
}

/// Global gas mass and momentum
GasMoments gas_totals( ForeachCell& foreach_cell, UserData& U )
{
  return gas_moments( foreach_cell, U, {0.5, 0.5, 0.5}, 1.0 );
}

/// Gas of density rho0*(1 + grad_x*(x-center_x)) and pressure P0,
/// velocity v = (v0,0,0) - a*(r-center) + omega*z x (r-center)
void init_flow( ForeachCell& foreach_cell, UserData& U, real_t rho0, real_t P0, real_t v0,
                const pos_t& center, real_t a, real_t omega, real_t grad_x = 0 )
{
  auto Uin = hydro_accessor( U );
  ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();
  foreach_cell.foreach_cell( "init_hydro", Uin.getShape(),
    CELL_LAMBDA( const ForeachCell::CellIndex& iCell )
  {
    const pos_t c = cells.getCellCenter( iCell );
    const real_t rx = c[IX]-center[IX], ry = c[IY]-center[IY], rz = c[IZ]-center[IZ];
    const real_t u = v0 - a*rx - omega*ry;
    const real_t v = -a*ry + omega*rx;
    const real_t w = -a*rz;
    const real_t rho = rho0 * ( 1 + grad_x*rx );
    Uin.at(iCell, IRho) = rho;
    Uin.at(iCell, IRho_vx) = rho*u;
    Uin.at(iCell, IRho_vy) = rho*v;
    Uin.at(iCell, IRho_vz) = rho*w;
    Uin.at(iCell, IE_tot) = P0/(gamma0-1) + 0.5*rho*(u*u+v*v+w*w);
    Uin.at(iCell, IE_int) = P0/(gamma0-1);
  });
}

/// Gaussian density peak (max 10, background 1) at the cell center `peak`, in a converging
/// flow v = -0.05*(r-peak) at uniform pressure jeans_pressure(rho_crit) : only the cells denser
/// than rho_crit are Jeans-unstable, and the peak is the only local density maximum.
void init_collapsing_peak( ForeachCell& foreach_cell, UserData& U, const pos_t& peak, real_t rho_crit = 5 )
{
  auto Uin = hydro_accessor( U );
  ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();
  const real_t P0 = jeans_pressure( rho_crit );
  const real_t sigma2 = 2.0 * (2*dx)*(2*dx);
  foreach_cell.foreach_cell( "init_hydro", Uin.getShape(),
    CELL_LAMBDA( const ForeachCell::CellIndex& iCell )
  {
    const pos_t c = cells.getCellCenter( iCell );
    const real_t r2 = (c[IX]-peak[IX])*(c[IX]-peak[IX])
                    + (c[IY]-peak[IY])*(c[IY]-peak[IY])
                    + (c[IZ]-peak[IZ])*(c[IZ]-peak[IZ]);
    const real_t rho = 1.0 + 9.0 * Kokkos::exp( -r2 / sigma2 );
    const real_t u = -0.05*(c[IX]-peak[IX]);
    const real_t v = -0.05*(c[IY]-peak[IY]);
    const real_t w = -0.05*(c[IZ]-peak[IZ]);
    Uin.at(iCell, IRho) = rho;
    Uin.at(iCell, IRho_vx) = rho*u;
    Uin.at(iCell, IRho_vy) = rho*v;
    Uin.at(iCell, IRho_vz) = rho*w;
    Uin.at(iCell, IE_tot) = P0/(gamma0-1) + 0.5*rho*(u*u+v*v+w*w);
    Uin.at(iCell, IE_int) = P0/(gamma0-1);
  });
}

struct SinkInit
{
  pos_t pos;
  real_t m_acc;
  real_t id;
  pos_t v = {0, 0, 0};
};

/// Particle array `name` with `n` local particles and every attribute a sink carries
/// (the attributes ParticleUpdate_sink_formation gives the sink array)
void new_sink_array( UserData& U, const std::string& name, uint32_t n )
{
  U.new_ParticleArray( name, n );
  for( const char* attr : { "mass", "m_acc", "vx", "vy", "vz", "Lx", "Ly", "Lz", "id", "birth_time", "dm_acc" } )
    U.new_ParticleAttribute( name, attr );
}

/// Sinks of gravitational mass m_target, created on rank 0 then distributed
void init_sinks( UserData& U, ForeachParticle& foreach_particle, const std::string& array_name,
                 const std::vector<SinkInit>& sinks, real_t m_target )
{
  const int rank = GlobalMpiSession::get_comm_world().MPI_Comm_rank();
  const uint32_t n = (rank==0) ? sinks.size() : 0;
  new_sink_array( U, array_name, n );
  if( n > 0 )
  {
    Kokkos::View<real_t**> values( "sink_values", n, 8 );
    auto values_h = Kokkos::create_mirror_view( values );
    for( uint32_t i=0; i<n; i++ )
    {
      for( int d=0; d<3; d++ )
      {
        values_h(i, d) = sinks[i].pos[d];
        values_h(i, 3+d) = sinks[i].v[d];
      }
      values_h(i, 6) = sinks[i].m_acc;
      values_h(i, 7) = sinks[i].id;
    }
    Kokkos::deep_copy( values, values_h );

    auto Ppos = U.getParticleArray( array_name );
    auto Pdata = U.getParticleAccessor( array_name, {{"vx",0},{"vy",1},{"vz",2},{"m_acc",3},{"id",4},{"mass",5}} );
    foreach_particle.foreach_particle( "init_sinks", Ppos,
      PARTICLE_LAMBDA( ParticleData::ParticleIndex iPart )
    {
      Ppos.pos(iPart, IX) = values(iPart, 0);
      Ppos.pos(iPart, IY) = values(iPart, 1);
      Ppos.pos(iPart, IZ) = values(iPart, 2);
      for( int c=0; c<5; c++ )
        Pdata.at(iPart, c) = values(iPart, 3+c);
      Pdata.at(iPart, 5) = m_target;
    });
  }
  U.distributeParticles( array_name );
}

/// Every sink of the simulation, on every rank, sorted by id
enum SinkCol { MASS, M_ACC, X, Y, Z, VX, VY, VZ, LX, LY, LZ, ID, BIRTH_TIME, DM_ACC, NCOL };
using SinkRow = std::array<real_t, NCOL>;
std::vector<SinkRow> gather_sinks( UserData& U, ForeachParticle& foreach_particle, const std::string& array_name )
{
  const MpiComm& comm = GlobalMpiSession::get_comm_world();
  const int n_loc = U.has_ParticleArray( array_name ) ? U.getParticleArray( array_name ).getNumParticles() : 0;

  Kokkos::View<real_t**> pack( "sink_pack", n_loc, (int)NCOL );
  if( n_loc > 0 )
  {
    auto Ppos = U.getParticleArray( array_name );
    auto Pdata = U.getParticleAccessor( array_name, {
      {"mass",MASS}, {"m_acc",M_ACC}, {"vx",VX}, {"vy",VY}, {"vz",VZ}, {"Lx",LX}, {"Ly",LY}, {"Lz",LZ},
      {"id",ID}, {"birth_time",BIRTH_TIME}, {"dm_acc",DM_ACC} } );
    foreach_particle.foreach_particle( "sink_pack", Ppos,
      PARTICLE_LAMBDA( ParticleData::ParticleIndex iPart )
    {
      for( int c = 0 ; c < NCOL ; c++ )
        if( c != X && c != Y && c != Z )
          pack(iPart, c) = Pdata.at(iPart, c);
      pack(iPart, X) = Ppos.pos(iPart, IX);
      pack(iPart, Y) = Ppos.pos(iPart, IY);
      pack(iPart, Z) = Ppos.pos(iPart, IZ);
    });
  }
  auto pack_h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), pack );

  int n_incl = 0, n_tot = 0;
  comm.MPI_Scan( &n_loc, &n_incl, 1, MpiComm::MPI_Op_t::SUM );
  comm.MPI_Allreduce( &n_loc, &n_tot, 1, MpiComm::MPI_Op_t::SUM );
  std::vector<real_t> buf( (size_t)n_tot*NCOL, 0 );
  for( int i=0; i<n_loc; i++ )
    for( int c=0; c<NCOL; c++ )
      buf[ (size_t)(n_incl - n_loc + i)*NCOL + c ] = pack_h(i, c);
  if( n_tot > 0 )
    comm.MPI_Allgatherv_inplace( buf.data(), n_loc*NCOL );

  std::vector<SinkRow> rows( n_tot );
  for( int i=0; i<n_tot; i++ )
    for( int c=0; c<NCOL; c++ )
      rows[i][c] = buf[ (size_t)i*NCOL + c ];
  std::sort( rows.begin(), rows.end(), []( const SinkRow& a, const SinkRow& b ) { return a[ID] < b[ID]; } );
  return rows;
}

/// Run one update of plugin `name` (built from `configMap`) at time `time`, dt = 1e-3
void run_plugin( const std::string& name, ConfigMap& configMap, ForeachCell& foreach_cell, UserData& U, real_t time = 0 )
{
  Timers timers;
  auto plugin = ParticleUpdateFactory::make_instance( name, configMap, foreach_cell, timers );
  ScalarSimulationData scalar_data;
  scalar_data.set<real_t>( "time", time );
  scalar_data.set<real_t>( "dt", 1e-3 );
  scalar_data.set<int>( "iter", 0 );
  plugin->update( U, scalar_data );
}

/// AMR level, across all ranks, of the octant at position pos
int level_at( AMRmesh& amr_mesh, const pos_t& pos )
{
  const LightOctree& lmesh = amr_mesh.getLightOctree();
  int level_loc = -1;
  Kokkos::parallel_reduce( "level_at", amr_mesh.getNumOctants(),
    KOKKOS_LAMBDA( uint32_t iOct, int& level )
  {
    const LightOctree::OctantIndex iOct_l = { iOct, false };
    const auto corner = lmesh.getCorner( iOct_l );
    const auto size = lmesh.getSize( iOct_l );
    bool inside = true;
    for( int d=0; d<3; d++ )
      inside = inside && corner[d] <= pos[d] && pos[d] < corner[d] + size[d];
    if( inside )
      level = Kokkos::max( level, (int)lmesh.getLevel( iOct_l ) );
  }, Kokkos::Max<int>( level_loc ) );
  int level = -1;
  GlobalMpiSession::get_comm_world().MPI_Allreduce( &level_loc, &level, 1, MpiComm::MPI_Op_t::MAX );
  return level;
}

} // anonymous namespace

// ===========================================================================
void run_formation_single_peak()
{
  SinkTestSetup s( 2 );                       // uniform 32^3 cells
  UserData& U = *s.U;
  ForeachCell& foreach_cell = *s.foreach_cell;
  ForeachParticle foreach_particle( *s.amr_mesh, *s.configMap );

  const pos_t peak = { 16.5*dx, 16.5*dx, 16.5*dx };   // a cell center
  init_collapsing_peak( foreach_cell, U, peak );

  const real_t gas_mass_before = gas_totals( foreach_cell, U ).m;

  run_plugin( "ParticleUpdate_sink_formation", *s.configMap, foreach_cell, U );

  // Exactly one sink, at the peak cell, holding the seed mass, with the target as gravitational mass
  std::vector<SinkRow> sinks = gather_sinks( U, foreach_particle, "sinks" );
  ASSERT_EQ( sinks.size(), 1u );
  EXPECT_NEAR( sinks[0][X], peak[IX], 1e-12 );
  EXPECT_NEAR( sinks[0][Y], peak[IY], 1e-12 );
  EXPECT_NEAR( sinks[0][Z], peak[IZ], 1e-12 );
  EXPECT_EQ( sinks[0][ID], 1.0 );
  EXPECT_EQ( sinks[0][M_ACC], 1e-4 );
  EXPECT_EQ( sinks[0][MASS], 1.0 );
  EXPECT_EQ( sinks[0][DM_ACC], 0.0 );
  // seed velocity = peak cell gas velocity = 0 at the peak (no gravity : no half kick)
  for( int c : { VX, VY, VZ, LX, LY, LZ } )
    EXPECT_NEAR( sinks[0][c], 0.0, 1e-12 );

  // Gas + accreted mass is conserved
  const real_t gas_mass_after = gas_totals( foreach_cell, U ).m;
  EXPECT_NEAR( gas_mass_after + sinks[0][M_ACC], gas_mass_before, 1e-12*gas_mass_before );

  // A second call forms nothing : the neighbors (the next densest cells) are in the
  // accretion stencil of the growing sink
  run_plugin( "ParticleUpdate_sink_formation", *s.configMap, foreach_cell, U );
  EXPECT_EQ( gather_sinks( U, foreach_particle, "sinks" ).size(), 1u );
}

/// The formation criteria : Jeans length (in units of n_jeans cells), seed mass at most 75%
/// of the cell's gas, level_max only.
void run_formation_criteria()
{
  auto count_formed = []( SinkTestSetup& s, real_t rho_crit )
  {
    ForeachParticle foreach_particle( *s.amr_mesh, *s.configMap );
    init_collapsing_peak( *s.foreach_cell, *s.U, { 16.5*dx, 16.5*dx, 16.5*dx }, rho_crit );
    run_plugin( "ParticleUpdate_sink_formation", *s.configMap, *s.foreach_cell, *s.U );
    return gather_sinks( *s.U, foreach_particle, "sinks" ).size();
  };

  // Peak density 10 : Jeans-unstable for rho_crit < 10 only
  { SinkTestSetup s( 2 ); EXPECT_EQ( count_formed( s, 9.9 ), 1u ); }
  { SinkTestSetup s( 2 ); EXPECT_EQ( count_formed( s, 10.1 ), 0u ); }

  // rho_crit scales as 1/n_jeans : 5*4/2.1 = 9.5 < 10, 5*4/1.9 = 10.5 > 10
  { SinkTestSetup s( 2, "n_jeans=2.1\n" ); EXPECT_EQ( count_formed( s, 5 ), 1u ); }
  { SinkTestSetup s( 2, "n_jeans=1.9\n" ); EXPECT_EQ( count_formed( s, 5 ), 0u ); }

  // Peak cell gas mass 10*dx^3 = 3.05e-4 : a seed of 2.2e-4 is below 75% of it, 2.4e-4 above
  { SinkTestSetup s( 2, "", false, "2.2e-4" ); EXPECT_EQ( count_formed( s, 5 ), 1u ); }
  { SinkTestSetup s( 2, "", false, "2.4e-4" ); EXPECT_EQ( count_formed( s, 5 ), 0u ); }

  // The peak is at level 2, but level_max is 3
  { SinkTestSetup s( 2, "", true ); EXPECT_EQ( count_formed( s, 5 ), 0u ); }
}

/// Only growing sinks mask their accretion stencil, and new ids continue from the largest
/// existing one.
void run_formation_mask_and_ids()
{
  const pos_t peak = { 16.5*dx, 16.5*dx, 16.5*dx };
  const pos_t far = { 0.1, 0.1, 0.1 };

  // A growing sink at the peak : no formation
  {
    SinkTestSetup s( 2 );
    ForeachParticle foreach_particle( *s.amr_mesh, *s.configMap );
    init_collapsing_peak( *s.foreach_cell, *s.U, peak );
    init_sinks( *s.U, foreach_particle, "sinks", { { peak, 0.5, 1 } }, 1.0 );
    run_plugin( "ParticleUpdate_sink_formation", *s.configMap, *s.foreach_cell, *s.U );
    EXPECT_EQ( gather_sinks( *s.U, foreach_particle, "sinks" ).size(), 1u );
  }

  // Sinks that reached m_target : a sink forms at the peak, with the next id
  {
    SinkTestSetup s( 2 );
    ForeachParticle foreach_particle( *s.amr_mesh, *s.configMap );
    init_collapsing_peak( *s.foreach_cell, *s.U, peak );
    init_sinks( *s.U, foreach_particle, "sinks", { { peak, 1.0, 5 }, { far, 1.0, 1 } }, 1.0 );
    run_plugin( "ParticleUpdate_sink_formation", *s.configMap, *s.foreach_cell, *s.U );
    std::vector<SinkRow> sinks = gather_sinks( *s.U, foreach_particle, "sinks" );
    ASSERT_EQ( sinks.size(), 3u );
    EXPECT_EQ( sinks[2][ID], 6.0 );
    EXPECT_EQ( sinks[2][M_ACC], 1e-4 );
    EXPECT_NEAR( sinks[2][X], peak[IX], 1e-12 );
  }
}

/// The formation mask of a growing sink covers its accretion stencil (as in
/// ParticleUpdate_sink_accretion) : `order` cells per axis starting at offset `first` from the
/// sink's cell, {-1,0} or {0,1} (CIC), {-1,0,1} (TSC), {-2,..,1} or {-1,..,2} (PCS) depending on
/// which side of its cell center the sink is.
/// Density 10 in the cells whose indices are all even, each of them a Jeans-unstable local
/// maximum, and 1 elsewhere : without the mask, a sink forms in every even cell.
void run_formation_mask_footprint( int order )
{
  SinkTestSetup s( 2, "b_spline_order=" + std::to_string(order) + "\n" );
  UserData& U = *s.U;
  ForeachCell& foreach_cell = *s.foreach_cell;
  ForeachParticle foreach_particle( *s.amr_mesh, *s.configMap );

  {
    auto Uin = hydro_accessor( U );
    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();
    const real_t P0 = jeans_pressure( 5 );
    foreach_cell.foreach_cell( "init_even_peaks", Uin.getShape(),
      CELL_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      const pos_t c = cells.getCellCenter( iCell );
      const bool even = (int)( c[IX]/dx ) % 2 == 0 && (int)( c[IY]/dx ) % 2 == 0 && (int)( c[IZ]/dx ) % 2 == 0;
      Uin.at(iCell, IRho) = even ? 10 : 1;
      Uin.at(iCell, IRho_vx) = 0;
      Uin.at(iCell, IRho_vy) = 0;
      Uin.at(iCell, IRho_vz) = 0;
      Uin.at(iCell, IE_tot) = P0/(gamma0-1);
      Uin.at(iCell, IE_int) = P0/(gamma0-1);
    });
  }

  // Growing sinks in an even and an odd cell, on opposite sides of their cell center
  const pos_t pos_a = { 16.7*dx, 16.3*dx, 16.7*dx };
  const pos_t pos_b = { 5.3*dx, 5.7*dx, 5.3*dx };
  init_sinks( U, foreach_particle, "sinks", { { pos_a, 0.5, 1 }, { pos_b, 0.5, 2 } }, 1.0 );

  run_plugin( "ParticleUpdate_sink_formation", *s.configMap, foreach_cell, U );

  // Expected : a new sink in every even cell outside both stencils
  using cell_t = std::array<int, 3>;
  auto in_stencil = [&]( const cell_t& c, const pos_t& pos )
  {
    for( int d=0; d<3; d++ )
    {
      const int ic = (int)( pos[d]/dx );
      const real_t u = pos[d]/dx - ( ic + 0.5 );
      const int first = ( order == 3 ) ? -1 : ( ( u < 0 ) ? -1 : 0 ) - ( order == 4 ? 1 : 0 );
      if( c[d] < ic + first || c[d] >= ic + first + order )
        return false;
    }
    return true;
  };
  std::set<cell_t> expected, formed;
  for( int k=0; k<32; k+=2 )
  for( int j=0; j<32; j+=2 )
  for( int i=0; i<32; i+=2 )
    if( !in_stencil( {i,j,k}, pos_a ) && !in_stencil( {i,j,k}, pos_b ) )
      expected.insert( {i,j,k} );
  for( const SinkRow& sk : gather_sinks( U, foreach_particle, "sinks" ) )
    if( sk[ID] > 2 )
      formed.insert( { (int)( sk[X]/dx ), (int)( sk[Y]/dx ), (int)( sk[Z]/dx ) } );

  EXPECT_LT( expected.size(), 16u*16u*16u );
  EXPECT_EQ( formed.size(), expected.size() );
  EXPECT_TRUE( formed == expected );
}

/// Formation into an array created by the initial conditions with only
/// mass/vx/vy/vz (e.g. simple_particles) : the missing sink attributes are added,
/// instead of being dropped when the new sinks are merged in.
void run_formation_completes_bare_array()
{
  SinkTestSetup s( 2 );
  UserData& U = *s.U;
  ForeachCell& foreach_cell = *s.foreach_cell;
  ForeachParticle foreach_particle( *s.amr_mesh, *s.configMap );

  init_collapsing_peak( foreach_cell, U, { 16.5*dx, 16.5*dx, 16.5*dx } );

  U.new_ParticleArray( "sinks", 0 );
  for( const char* attr : { "mass", "vx", "vy", "vz" } )
    U.new_ParticleAttribute( "sinks", attr );

  run_plugin( "ParticleUpdate_sink_formation", *s.configMap, foreach_cell, U );

  for( const char* attr : { "m_acc", "Lx", "Ly", "Lz", "id", "birth_time", "dm_acc" } )
    EXPECT_TRUE( U.has_ParticleAttribute( "sinks", attr ) );

  std::vector<SinkRow> sinks = gather_sinks( U, foreach_particle, "sinks" );
  ASSERT_EQ( sinks.size(), 1u );
  EXPECT_EQ( sinks[0][ID], 1.0 );
  EXPECT_EQ( sinks[0][M_ACC], 1e-4 );
}

// ===========================================================================
/// Flux accretion of a uniform flow must be zero : whatever rho*(v-v_sink) is, it
/// is the same everywhere, so its divergence vanishes.
void run_accretion_flux_uniform_flow_is_null()
{
  SinkTestSetup s( 2, "", false, "1e-4", "100" );
  UserData& U = *s.U;
  ForeachCell& foreach_cell = *s.foreach_cell;
  ForeachParticle foreach_particle( *s.amr_mesh, *s.configMap );

  const pos_t sink_pos = { 16.5*dx, 16.5*dx, 16.5*dx };
  init_flow( foreach_cell, U, 4.0, 1e-4, 0.1, sink_pos, 0, 0 );   // uniform gas, uniform velocity
  init_sinks( U, foreach_particle, "sinks", { { sink_pos, 1.0, 1 } }, 100 );

  run_plugin( "ParticleUpdate_sink_accretion", *s.configMap, foreach_cell, U );

  std::vector<SinkRow> sinks = gather_sinks( U, foreach_particle, "sinks" );
  ASSERT_EQ( sinks.size(), 1u );
  EXPECT_NEAR( sinks[0][M_ACC], 1.0, 1e-12 );
  EXPECT_EQ( sinks[0][DM_ACC], 0.0 );
}

/// Flux accretion of the uniform-density converging flow v = -a*(r-r_sink) around a
/// sink at rest at a cell center : every slot has div(rho v) = -3*rho0*a, so for every
/// B-spline order (N = order^3 slots)
///   dM = 3*rho0*a*N*dx^3 * (1 + 0.1*ln(rho0/rho_J)) * dt
/// with rho_J the Jeans density of the gas. The gas loses exactly dM and the accreted
/// momentum (zero by symmetry), at its local state : the passive scalar's mass fraction is
/// unchanged. The flow is radial : no angular momentum. The gravitational mass is unchanged.
void run_accretion_flux_converging_flow( int order )
{
  SinkTestSetup s( 2, "b_spline_order=" + std::to_string(order) + "\n[run]\npassive_scalars_names=dye\n",
                   false, "1e-4", "100" );
  UserData& U = *s.U;
  ForeachCell& foreach_cell = *s.foreach_cell;
  ForeachParticle foreach_particle( *s.amr_mesh, *s.configMap );
  const MpiComm comm = s.amr_mesh->getMpiComm();

  const pos_t sink_pos = { 16.5*dx, 16.5*dx, 16.5*dx };
  const real_t rho0 = 4.0, P0 = 1e-4, a = 0.5, dt = 1e-3;
  init_flow( foreach_cell, U, rho0, P0, 0, sink_pos, a, 0 );

  // Passive scalar stored as a density : dye = 0.5*rho
  U.new_fields<passive_scalar_t>( {"dye"} );
  {
    auto Udye = U.getAccessor<passive_scalar_t>( {{"dye", 0}} );
    foreach_cell.foreach_cell( "init_dye", Udye.getShape(),
      CELL_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      Udye.at(iCell, 0) = 0.5*rho0;
    });
  }

  const real_t m0 = 1.0;
  init_sinks( U, foreach_particle, "sinks", { { sink_pos, m0, 1 } }, 100 );

  const GasMoments gas_before = gas_totals( foreach_cell, U );

  run_plugin( "ParticleUpdate_sink_accretion", *s.configMap, foreach_cell, U );

  const int N = order*order*order;
  const real_t expected_dM = 3*rho0*a*N*dx*dx*dx * ( 1 + 0.1*std::log( rho0/jeans_density( rho0, P0 ) ) ) * dt;

  std::vector<SinkRow> sinks = gather_sinks( U, foreach_particle, "sinks" );
  ASSERT_EQ( sinks.size(), 1u );
  const real_t M = sinks[0][M_ACC];
  EXPECT_NEAR( sinks[0][DM_ACC], expected_dM, 1e-10*expected_dM );
  EXPECT_NEAR( M - m0, expected_dM, 1e-15 );   // M is rounded at m0 = 1
  EXPECT_EQ( sinks[0][MASS], 100.0 );
  // symmetric stencil (the PCS/CIC slots beyond the symmetric ones have zero weight) :
  // no momentum, no center-of-mass shift, no angular momentum
  for( int c : { VX, VY, VZ } )
    EXPECT_NEAR( sinks[0][c], 0.0, 1e-12 );
  EXPECT_NEAR( sinks[0][X], sink_pos[IX], 1e-12 );
  for( int c : { LX, LY, LZ } )
    EXPECT_NEAR( sinks[0][c], 0.0, 1e-16 );

  const GasMoments gas_after = gas_totals( foreach_cell, U );
  EXPECT_NEAR( gas_after.m + M, gas_before.m + m0, 1e-12*gas_before.m );
  EXPECT_NEAR( gas_after.p[0] + M*sinks[0][VX], gas_before.p[0], 1e-12 );

  real_t max_err_loc = 0, max_err = 0;
  {
    auto Ucheck = U.getAccessor( {{"rho", 0}} );
    auto Udye = U.getAccessor<passive_scalar_t>( {{"dye", 0}} );
    foreach_cell.reduce_cell( "check_dye", Ucheck.getShape(),
      CELL_LAMBDA( const ForeachCell::CellIndex& iCell, real_t& err )
    {
      err = FMAX( err, FABS( Udye.at(iCell, 0) / Ucheck.at(iCell, 0) - 0.5 ) );
    }, Kokkos::Max<real_t>(max_err_loc) );
  }
  comm.MPI_Allreduce( &max_err_loc, &max_err, 1, MpiComm::MPI_Op_t::MAX );
  EXPECT_LT( max_err, 1e-7 );
}

/// A growing sink in a cell coarser than level_max (level 2, next to the refined first
/// octant at level 3) doesn't accrete in a converging flow : it waits to be refined.
void run_accretion_skips_coarse_sink()
{
  SinkTestSetup s( 2, "", true, "1e-4", "100" );
  UserData& U = *s.U;
  ForeachCell& foreach_cell = *s.foreach_cell;
  ForeachParticle foreach_particle( *s.amr_mesh, *s.configMap );

  const pos_t sink_pos = { 0.25 + 0.5*dx, 4.5*dx, 4.5*dx };
  init_flow( foreach_cell, U, 4.0, 1e-4, 0, sink_pos, 0.5, 0 );
  const real_t m0 = 1.0;
  init_sinks( U, foreach_particle, "sinks", { { sink_pos, m0, 1 } }, 100 );
  ASSERT_EQ( level_at( *s.amr_mesh, sink_pos ), 2 );

  const GasMoments gas_before = gas_totals( foreach_cell, U );

  run_plugin( "ParticleUpdate_sink_accretion", *s.configMap, foreach_cell, U );

  std::vector<SinkRow> sinks = gather_sinks( U, foreach_particle, "sinks" );
  ASSERT_EQ( sinks.size(), 1u );
  EXPECT_EQ( sinks[0][M_ACC], m0 );
  EXPECT_EQ( sinks[0][DM_ACC], 0.0 );
  EXPECT_EQ( gas_totals( foreach_cell, U ).m, gas_before.m );
}

/// Accretion stops at m_target : the last step only takes what is missing, and a sink
/// holding m_target accretes nothing.
void run_accretion_stops_at_target()
{
  const pos_t sink_pos = { 16.5*dx, 16.5*dx, 16.5*dx };
  const real_t rho0 = 4.0, P0 = 1e-4, a = 0.5, dt = 1e-3, m0 = 1.0;
  const real_t dM_full = 3*rho0*a*64*dx*dx*dx * ( 1 + 0.1*std::log( rho0/jeans_density( rho0, P0 ) ) ) * dt;
  const real_t m_target = m0 + 0.5*dM_full;

  SinkTestSetup s( 2, "", false, "1e-4", to_string_exact( m_target ) );
  UserData& U = *s.U;
  ForeachCell& foreach_cell = *s.foreach_cell;
  ForeachParticle foreach_particle( *s.amr_mesh, *s.configMap );

  init_flow( foreach_cell, U, rho0, P0, 0, sink_pos, a, 0 );
  init_sinks( U, foreach_particle, "sinks", { { sink_pos, m0, 1 } }, m_target );

  const real_t gas_0 = gas_totals( foreach_cell, U ).m;
  run_plugin( "ParticleUpdate_sink_accretion", *s.configMap, foreach_cell, U );
  const real_t gas_1 = gas_totals( foreach_cell, U ).m;
  {
    std::vector<SinkRow> sinks = gather_sinks( U, foreach_particle, "sinks" );
    ASSERT_EQ( sinks.size(), 1u );
    EXPECT_NEAR( sinks[0][M_ACC], m_target, 1e-15 );
    // m_target - m0 is 0.5*dM_full rounded at m0 = 1
    EXPECT_NEAR( sinks[0][DM_ACC], 0.5*dM_full, 1e-15 );
    EXPECT_NEAR( gas_0 - gas_1, 0.5*dM_full, 1e-12*gas_0 );
  }

  run_plugin( "ParticleUpdate_sink_accretion", *s.configMap, foreach_cell, U );
  const real_t gas_2 = gas_totals( foreach_cell, U ).m;
  std::vector<SinkRow> sinks = gather_sinks( U, foreach_particle, "sinks" );
  ASSERT_EQ( sinks.size(), 1u );
  EXPECT_NEAR( sinks[0][M_ACC], m_target, 1e-15 );
  EXPECT_EQ( sinks[0][DM_ACC], 0.0 );
  EXPECT_NEAR( gas_2, gas_1, 1e-14*gas_1 );
}

/// A moving sink, off its cell center, in a converging and rotating flow centered elsewhere :
/// accretion conserves the mass, the momentum and the angular momentum (gas + sink orbit +
/// sink Lx,Ly,Lz), and the sink gains angular momentum along the rotation axis.
/// The sink holds less than it accretes, and the density gradient moves the center of mass
/// of the accreted gas away from the sink, so that the frame of the angular momentum matters.
void run_accretion_angular_momentum()
{
  SinkTestSetup s( 2, "", false, "1e-4", "100" );
  UserData& U = *s.U;
  ForeachCell& foreach_cell = *s.foreach_cell;
  ForeachParticle foreach_particle( *s.amr_mesh, *s.configMap );

  const pos_t c0 = { 16.5*dx, 16.5*dx, 16.5*dx };
  const pos_t sink_pos = { c0[IX] + 0.2*dx, c0[IY] - 0.1*dx, c0[IZ] + 0.15*dx };
  const pos_t flow_center = { c0[IX] + 0.3*dx, c0[IY] + 0.2*dx, c0[IZ] - 0.25*dx };
  const pos_t v0 = { 0.01, -0.02, 0.005 };
  const real_t m0 = 1e-6;   // accretes ~2e-6
  init_flow( foreach_cell, U, 4.0, 1e-4, 0, flow_center, 0.5, 2.0, 1.0 );
  init_sinks( U, foreach_particle, "sinks", { { sink_pos, m0, 1, v0 } }, 100 );

  // The accretion stencil (and nothing else) is well inside this window
  const real_t half_width = 5*dx;
  const GasMoments before = gas_moments( foreach_cell, U, sink_pos, half_width );

  run_plugin( "ParticleUpdate_sink_accretion", *s.configMap, foreach_cell, U );

  const GasMoments after = gas_moments( foreach_cell, U, sink_pos, half_width );
  std::vector<SinkRow> sinks = gather_sinks( U, foreach_particle, "sinks" );
  ASSERT_EQ( sinks.size(), 1u );
  const SinkRow& sk = sinks[0];
  const real_t M = sk[M_ACC];
  ASSERT_GT( M, m0 );

  EXPECT_NEAR( before.m - after.m, M - m0, 1e-9*(M - m0) );

  const real_t v[3] = { sk[VX], sk[VY], sk[VZ] };
  const real_t r[3] = { sk[X] - sink_pos[IX], sk[Y] - sink_pos[IY], sk[Z] - sink_pos[IZ] };
  for( int d=0; d<3; d++ )
    EXPECT_NEAR( before.p[d] - after.p[d], M*v[d] - m0*v0[d], 1e-14 );

  // About the sink's initial position : the gas lost (before - after) what the sink gained,
  // its orbital M*(r x v) plus Lx,Ly,Lz
  const real_t L_orb[3] = { M*( r[1]*v[2] - r[2]*v[1] ), M*( r[2]*v[0] - r[0]*v[2] ), M*( r[0]*v[1] - r[1]*v[0] ) };
  const real_t L_tol = 1e-8 * FABS( sk[LZ] );
  EXPECT_NEAR( before.L[0] - after.L[0], L_orb[0] + sk[LX], L_tol );
  EXPECT_NEAR( before.L[1] - after.L[1], L_orb[1] + sk[LY], L_tol );
  EXPECT_NEAR( before.L[2] - after.L[2], L_orb[2] + sk[LZ], L_tol );
  // rotation along +z : the sink spins along +z, much more than along x or y
  EXPECT_GT( sk[LZ], 10*FABS( sk[LX] ) );
  EXPECT_GT( sk[LZ], 10*FABS( sk[LY] ) );
}

// ===========================================================================
/// Accretion takes the gas at its local state : the specific thermal energy p/rho is
/// unchanged everywhere.
void run_accretion_keeps_thermal_state()
{
  SinkTestSetup s( 2, "", false, "1e-4", "100" );
  UserData& U = *s.U;
  ForeachCell& foreach_cell = *s.foreach_cell;
  ForeachParticle foreach_particle( *s.amr_mesh, *s.configMap );
  const MpiComm comm = s.amr_mesh->getMpiComm();

  const real_t rho0 = 4.0, P0 = 1e-4;
  const pos_t sink_pos = { 16.5*dx, 16.5*dx, 16.5*dx };
  init_flow( foreach_cell, U, rho0, P0, 0, sink_pos, 0.5, 0 );

  const real_t m0 = 1.0;
  init_sinks( U, foreach_particle, "sinks", { { sink_pos, m0, 1 } }, 100 );

  run_plugin( "ParticleUpdate_sink_accretion", *s.configMap, foreach_cell, U );

  // The sink did accrete, at the rate given by the Jeans density ...
  std::vector<SinkRow> sinks = gather_sinks( U, foreach_particle, "sinks" );
  ASSERT_EQ( sinks.size(), 1u );
  const real_t expected_dM = 3*rho0*0.5*64*dx*dx*dx * ( 1 + 0.1*std::log( rho0/jeans_density( rho0, P0 ) ) ) * 1e-3;
  EXPECT_NEAR( sinks[0][M_ACC] - m0, expected_dM, 1e-6*expected_dM );

  // ... and p/rho is unchanged everywhere
  real_t max_err_loc = 0, max_err = 0;
  {
    auto Ucheck = U.getAccessor( { {"rho",0}, {"e_tot",1}, {"rho_vx",2}, {"rho_vy",3}, {"rho_vz",4} } );
    foreach_cell.reduce_cell( "check_thermal_state", Ucheck.getShape(),
      CELL_LAMBDA( const ForeachCell::CellIndex& iCell, real_t& err )
    {
      const real_t rho = Ucheck.at(iCell, 0);
      real_t ek = 0;
      for( int d=0; d<3; d++ )
        ek += 0.5 * Ucheck.at(iCell, 2+d) * Ucheck.at(iCell, 2+d) / rho;
      const real_t p = ( gamma0 - 1 ) * ( Ucheck.at(iCell, 1) - ek );
      err = FMAX( err, FABS( (p/rho) / (P0/rho0) - 1 ) );
    }, Kokkos::Max<real_t>(max_err_loc) );
  }
  comm.MPI_Allreduce( &max_err_loc, &max_err, 1, MpiComm::MPI_Op_t::MAX );
  // e_tot ~ 1e3 * e_int : allow for the cancellation in e_tot - ek
  EXPECT_LT( max_err, 1e-8 );
}

// ===========================================================================
/// RefineCondition_sink merged (RefineCondition_multiple) with a condition that coarsens everything
/// (RefineCondition_mass with its default thresholds, on gas of density 1) : the octant of a growing
/// sink is refined to level_max, or kept there; a sink that reached m_target doesn't stop coarsening.
void run_refine_condition_sink()
{
  const pos_t p_coarse = { 16.5*dx, 16.5*dx, 16.5*dx };   // level 2
  const pos_t p_fine = { 0.1, 0.1, 0.1 };                 // in the refined first octant (level 3)

  auto levels_after_adapt = [&]( const std::string& markers_kernel, real_t m_acc )
  {
    SinkTestSetup s( 2, "[amr]\nmarkers_kernel=" + markers_kernel + "\n", true );
    ForeachParticle foreach_particle( *s.amr_mesh, *s.configMap );
    init_flow( *s.foreach_cell, *s.U, 1.0, 1e-4, 0, p_coarse, 0, 0 );
    init_sinks( *s.U, foreach_particle, "sinks", { { p_coarse, m_acc, 1 }, { p_fine, m_acc, 2 } }, 1.0 );

    Timers timers;
    auto refine_condition = RefineConditionFactory::make_instance( "RefineCondition_multiple", *s.configMap, *s.foreach_cell, timers );
    ScalarSimulationData scalar_data;
    refine_condition->mark_cells( *s.U, scalar_data );
    s.amr_mesh->adapt();

    return std::make_pair( level_at( *s.amr_mesh, p_coarse ), level_at( *s.amr_mesh, p_fine ) );
  };

  // Both orders : the first condition initializes the merged markers
  for( const std::string markers_kernel : { "RefineCondition_mass,RefineCondition_sink", "RefineCondition_sink,RefineCondition_mass" } )
  {
    EXPECT_EQ( levels_after_adapt( markers_kernel, 0.5 ), std::make_pair( 3, 3 ) ) << markers_kernel;   // growing
    EXPECT_EQ( levels_after_adapt( markers_kernel, 1.0 ), std::make_pair( 2, 2 ) ) << markers_kernel;   // reached m_target
  }
}

/// Sinks holding m_target become stars, added to the existing ones with new ids.
/// Growing sinks are left untouched.
void run_transmutation()
{
  const real_t time = 2.5, m_target = 1.0, id_old_star = 7;
  const pos_t old_star_pos = { 20.5*dx, 20.5*dx, 20.5*dx };
  const std::vector<SinkInit> init = {
    { {  4.5*dx,  4.5*dx,  4.5*dx }, 0.5,      1, { 1, 2, 3 } },    // growing
    { { 28.5*dx,  4.5*dx,  4.5*dx }, 1.0,      2, { 4, 5, 6 } },    // full
    { {  4.5*dx, 28.5*dx, 28.5*dx }, 0.999,    3, { 7, 8, 9 } },    // growing
    { { 28.5*dx, 28.5*dx, 28.5*dx }, 1 - 1e-7, 4, { -1, -2, -3 } }  // full (within the 1e-6 tolerance)
  };
  const std::vector<SinkInit> full = { init[1], init[3] };

  SinkTestSetup s( 2 );
  UserData& U = *s.U;
  ForeachCell& foreach_cell = *s.foreach_cell;
  ForeachParticle foreach_particle( *s.amr_mesh, *s.configMap );
  const MpiComm& comm = GlobalMpiSession::get_comm_world();

  // Gas of metallicity Z = 0.01*(1+x)
  init_flow( foreach_cell, U, 4.0, 1e-4, 0, { 0.5, 0.5, 0.5 }, 0, 0 );
  U.new_fields<passive_scalar_t>( {"metallicity"} );
  {
    auto Uin = U.getAccessor( {{"rho", 0}} );
    auto UrhoZ = U.getAccessor<passive_scalar_t>( {{"metallicity", 0}} );
    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();
    foreach_cell.foreach_cell( "init_metallicity", Uin.getShape(),
      CELL_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      UrhoZ.at(iCell, 0) = Uin.at(iCell, 0) * 0.01 * ( 1 + cells.getCellCenter(iCell)[IX] );
    });
  }

  init_sinks( U, foreach_particle, "sinks", init, m_target );
  const std::vector<SinkRow> sinks_0 = gather_sinks( U, foreach_particle, "sinks" );
  ASSERT_EQ( sinks_0.size(), 4u );

  // One existing star, with an attribute that the plugin doesn't know
  U.new_ParticleArray( "stars", comm.MPI_Comm_rank() == 0 ? 1 : 0 );
  for( const char* attr : { "mass", "birth_mass", "vx", "vy", "vz", "birth_time", "id", "metallicity", "other" } )
    U.new_ParticleAttribute( "stars", attr );
  {
    auto Ppos = U.getParticleArray( "stars" );
    auto Pdata = U.getParticleAccessor( "stars", { {"id",0}, {"other",1} } );
    foreach_particle.foreach_particle( "init_star", Ppos, PARTICLE_LAMBDA( ParticleData::ParticleIndex iPart )
    {
      for( ComponentIndex3D d : { IX, IY, IZ } )
        Ppos.pos(iPart, d) = old_star_pos[d];
      Pdata.at(iPart, 0) = id_old_star;
      Pdata.at(iPart, 1) = 42;
    });
  }
  U.distributeParticles( "stars" );

  run_plugin( "ParticleUpdate_sink_transmutation", *s.configMap, foreach_cell, U, time );
  EXPECT_FALSE( U.has_ParticleArray( "transmuted_sinks" ) );

  // The growing sinks keep all their attributes
  const std::vector<SinkRow> sinks_1 = gather_sinks( U, foreach_particle, "sinks" );
  ASSERT_EQ( sinks_1.size(), 2u );
  EXPECT_EQ( sinks_1[0], sinks_0[0] );
  EXPECT_EQ( sinks_1[1], sinks_0[2] );

  // Check the stars of this rank
  auto check_stars = [&]()
  {
    enum { SX, SY, SZ, SVX, SVY, SVZ, SMASS, SBIRTH_MASS, SBIRTH_TIME, SID, SMETAL, SOTHER, NSTAR };
    auto Ppos = U.getParticleArray( "stars" );
    auto Pdata = U.getParticleAccessor( "stars", { {"vx",SVX}, {"vy",SVY}, {"vz",SVZ}, {"mass",SMASS}, {"birth_mass",SBIRTH_MASS},
      {"birth_time",SBIRTH_TIME}, {"id",SID}, {"metallicity",SMETAL}, {"other",SOTHER} } );
    const int n_loc = Ppos.getNumParticles();
    Kokkos::View<real_t**> pack( "star_pack", n_loc, (int)NSTAR );
    foreach_particle.foreach_particle( "star_pack", Ppos, PARTICLE_LAMBDA( ParticleData::ParticleIndex iPart )
    {
      for( ComponentIndex3D d : { IX, IY, IZ } )
        pack(iPart, d) = Ppos.pos(iPart, d);
      for( int c = SVX ; c < NSTAR ; c++ )
        pack(iPart, c) = Pdata.at(iPart, c);
    });
    auto stars = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), pack );

    int n_new_loc = 0;
    real_t id_sum_loc = 0;
    for( int i=0; i<n_loc; i++ )
    {
      id_sum_loc += stars(i, SID);
      if( stars(i, SID) == id_old_star )
      {
        EXPECT_EQ( stars(i, SX), old_star_pos[IX] );
        EXPECT_EQ( stars(i, SOTHER), 42.0 );
        continue;
      }
      n_new_loc++;
      EXPECT_TRUE( stars(i, SID) == id_old_star+1 || stars(i, SID) == id_old_star+2 ) << stars(i, SID);
      const SinkInit& sink = ( stars(i, SY) == full[0].pos[IY] ) ? full[0] : full[1];
      for( int d=0; d<3; d++ )
      {
        EXPECT_EQ( stars(i, SX+d), sink.pos[d] );
        EXPECT_EQ( stars(i, SVX+d), sink.v[d] );
      }
      EXPECT_EQ( stars(i, SMASS), sink.m_acc );
      EXPECT_EQ( stars(i, SBIRTH_MASS), sink.m_acc );
      EXPECT_EQ( stars(i, SBIRTH_TIME), time );
      EXPECT_NEAR( stars(i, SMETAL), 0.01*(1 + sink.pos[IX]), 1e-9 );
      EXPECT_EQ( stars(i, SOTHER), 0.0 );
    }
    int n_tot = 0, n_new = 0;
    real_t id_sum = 0;
    comm.MPI_Allreduce( &n_loc, &n_tot, 1, MpiComm::MPI_Op_t::SUM );
    comm.MPI_Allreduce( &n_new_loc, &n_new, 1, MpiComm::MPI_Op_t::SUM );
    comm.MPI_Allreduce( &id_sum_loc, &id_sum, 1, MpiComm::MPI_Op_t::SUM );
    EXPECT_EQ( n_tot, 3 );
    EXPECT_EQ( n_new, 2 );
    EXPECT_EQ( id_sum, 3*id_old_star + 3 );   // the new ids are distinct
  };
  check_stars();

  // Nothing left to do
  run_plugin( "ParticleUpdate_sink_transmutation", *s.configMap, foreach_cell, U, 2*time );
  EXPECT_EQ( gather_sinks( U, foreach_particle, "sinks" ), sinks_1 );
  check_stars();
}

} // namespace dyablo

// gtest TEST bodies are private member functions, and nvcc forbids extended
// __host__ __device__ lambdas there : the Kokkos code lives in free functions above.
TEST(Test_ParticleUpdate_sink, formation_single_peak)    { dyablo::run_formation_single_peak(); }
TEST(Test_ParticleUpdate_sink, formation_criteria)       { dyablo::run_formation_criteria(); }
TEST(Test_ParticleUpdate_sink, formation_mask_and_ids)   { dyablo::run_formation_mask_and_ids(); }
TEST(Test_ParticleUpdate_sink, formation_mask_cic)       { dyablo::run_formation_mask_footprint( 2 ); }
TEST(Test_ParticleUpdate_sink, formation_mask_tsc)       { dyablo::run_formation_mask_footprint( 3 ); }
TEST(Test_ParticleUpdate_sink, formation_mask_pcs)       { dyablo::run_formation_mask_footprint( 4 ); }
TEST(Test_ParticleUpdate_sink, formation_bare_array)     { dyablo::run_formation_completes_bare_array(); }
TEST(Test_ParticleUpdate_sink, accretion_flux_uniform)   { dyablo::run_accretion_flux_uniform_flow_is_null(); }
TEST(Test_ParticleUpdate_sink, accretion_flux_cic)       { dyablo::run_accretion_flux_converging_flow( 2 ); }
TEST(Test_ParticleUpdate_sink, accretion_flux_tsc)       { dyablo::run_accretion_flux_converging_flow( 3 ); }
TEST(Test_ParticleUpdate_sink, accretion_flux_pcs)       { dyablo::run_accretion_flux_converging_flow( 4 ); }
TEST(Test_ParticleUpdate_sink, accretion_skips_coarse)   { dyablo::run_accretion_skips_coarse_sink(); }
TEST(Test_ParticleUpdate_sink, accretion_stops_at_target) { dyablo::run_accretion_stops_at_target(); }
TEST(Test_ParticleUpdate_sink, accretion_angular_momentum) { dyablo::run_accretion_angular_momentum(); }
TEST(Test_ParticleUpdate_sink, accretion_thermal_state)  { dyablo::run_accretion_keeps_thermal_state(); }
TEST(Test_ParticleUpdate_sink, refine_condition)         { dyablo::run_refine_condition_sink(); }
TEST(Test_ParticleUpdate_sink, transmutation)            { dyablo::run_transmutation(); }
