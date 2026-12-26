#include "ParticleUpdate_base.h"

#include "ForeachParticle.h"
#include "foreach_cell/ForeachCell_utils.h"
#include "hyperbolic/policy/HyperbolicPolicy_Hydro.h"
#include "mpi/GhostCommunicator.h"
#include "passive_scalars/passive_scalar_type.h"
#include "user_data/ParticleAccessor.h"
#include "utils/units/Units.h"

namespace dyablo {

namespace {

using CellIndex = ForeachCell::CellIndex;
using ConsState = HyperbolicPolicy_ConsHydroState;
using pos_t = Kokkos::Array<real_t, 3>;
using FieldsAccessor = UserData::FieldAccessor_impl<DYNAMIC_FIELD_COUNT, passive_scalar_t>;
using G_units = decltype(Units::NEWTON_G());


/***
 * @brief apply(iCell) for every cell of the accretion stencil of a sink
 *   The stencil is order^3 slots of the size of the sink's cell
 *   B-spline with order = 2 : CIC, order = 3 : TSC, order = 4 : PCS
 ***/
template< typename Apply >
KOKKOS_INLINE_FUNCTION // <- lambda gets inlined into the particle kernel
void foreach_stencil_cell( const ForeachCell::CellMetaData& cells, const pos_t& pos, int order, const Apply& apply )
{
  const LightOctree& lmesh = cells.getLightOctree();
  const CellIndex iCell = cells.getCellFromPos( pos );
  const pos_t center = cells.getCellCenter( iCell );
  int first[3];
  for( int d=0; d<3; d++ )
    first[d] = ( order == 3 ) ? -1 : ( ( pos[d] < center[d] ) ? -1 : 0 ) - ( order == 4 ? 1 : 0 );

  const ForeachCell::SearchMode_neighbor search_neighbor( 
    lmesh, 
    ForeachCell::SearchMode_neighbor::ORIGIN // a refined slot is returned as the first of the 8 subcells covering it
  );
  for( int k = first[IZ] ; k < first[IZ] + order ; k++ )
  for( int j = first[IY] ; j < first[IY] + order ; j++ )
  for( int i = first[IX] ; i < first[IX] + order ; i++ )
  {
    const CellIndex iN = iCell.getNeighbor( i, j, k, search_neighbor );
    if( !iN.is_valid() )
      continue;
    if( iN.level_diff() >= 0 )
      apply( iN );
    else
      foreach_sibling_scattered( 3, iN, lmesh, apply );
  }
}


/**
 * @brief Checks if the following sink formation conditions are met
 *   1. The cell is at level_max
 *   2. It is not in the accretion radius of another *growing* sink
 *   3. The local Jeans length is shorter than n_jeans cells
 *   4. The seed mass is at most 75% of its gas mass
 *   5. It is the density maximum of its 26 neighbors (see code for tie-breaking)
 */
KOKKOS_INLINE_FUNCTION
bool sink_forms_in( const UserData::FieldAccessor Uin, const UserData::FieldAccessor Umask, 
                    const ForeachCell::CellMetaData cells, const CellIndex& iCell, 
                    uint32_t level_max, real_t n_jeans, real_t G, real_t gamma0, real_t mass_seed )
{
  const LightOctree& lmesh = cells.getLightOctree();

  // 1. level_max only
  if( lmesh.getLevel( iCell.iOct() ) != level_max )
    return false;

  // 2. outside the accretion radius of any growing sink
  if( Umask.at( iCell, 0 ) > 0 )
    return false;

  // 3. Jeans length unresolved : sqrt(pi*cs2/(G*rho)) < n_jeans*dx
  // (I compare the squares here)
  const real_t dx     = cells.getCellSize( iCell )[IX];
  const real_t rho    = Uin.at( iCell, ConsState::VarIndex::Irho );
  const real_t mx     = Uin.at( iCell, ConsState::VarIndex::Irho_vx );
  const real_t my     = Uin.at( iCell, ConsState::VarIndex::Irho_vy );
  const real_t mz     = Uin.at( iCell, ConsState::VarIndex::Irho_vz );
  const real_t e_th   = Uin.at( iCell, ConsState::VarIndex::Ie_tot ) - 0.5 * ( mx*mx + my*my + mz*mz ) / rho;
  const real_t sink_cs2 =  gamma0 * ( gamma0 - 1 ) * e_th / rho;

  const real_t rho_J = M_PI * sink_cs2 / ( G * n_jeans*n_jeans * dx*dx );
  if( rho <= rho_J )
    return false;

  // 4. 75% gas cell ceiling
  if( mass_seed > 0.75 * rho * dx*dx*dx )
    return false;

  // 5. local density maximum
  const ForeachCell::SearchMode_neighbor search_neighbor( lmesh, ForeachCell::SearchMode_neighbor::ORIGIN );
  for( int32_t dk = -1 ; dk <= 1 ; dk++ )
  for( int32_t dj = -1 ; dj <= 1 ; dj++ )
  for( int32_t di = -1 ; di <= 1 ; di++ )
  {
    if( di == 0 && dj == 0 && dk == 0 ) continue;
    const CellIndex iN = iCell.getNeighbor( di, dj, dk, search_neighbor );
    if( !iN.is_valid() ) continue;
    const real_t rho_n = Uin.at( iN, ConsState::VarIndex::Irho );
    const bool n_first = ( dk < 0 ) || ( dk == 0 && ( dj < 0 || ( dj == 0 && di < 0 ) ) );
    if( rho_n > rho || ( rho_n == rho && n_first ) )
      return false;
  }

  return true;
}

} // anonymous namespace

/**
 * @brief Sink particle formation   (Cell-based).
 *                               // TODO: add a peak / clump finder
 *
 * Sinks are formed according to a Jeans criterion, and are seeded with a mass of sink/mass_sink_seed,
 * the sink's mass is then grown by accreting gas from its surroundings (see ParticleUpdate_sink_accretion).
 */
class ParticleUpdate_sink_formation : public ParticleUpdate {
public:
  ParticleUpdate_sink_formation(
          ConfigMap& configMap,
          ForeachCell& foreach_cell,
          Timers& timers)
  : foreach_cell            ( foreach_cell ),
    foreach_particle        ( foreach_cell.get_amr_mesh(), configMap ),
    timers                  ( timers ),
    sink_arr_name           ( configMap.getValue<std::string>("sink", "array_name", "sinks") ),
    n_jeans                 ( configMap.getValue<real_t>("sink", "n_jeans", 4.0) ),
    mass_sink_seed_physical ( configMap.getValue_in_code_unit<Units::Mass>("sink", "mass_sink_seed") ),
    m_target_physical       ( configMap.getValue_in_code_unit<Units::Mass>("sink", "m_target") ),
    b_spline_order          ( configMap.getValue<int>("sink", "b_spline_order", 4) ),
    gamma0                  ( configMap.getValue<real_t>("hydro", "gamma0", 1.4) ),
    four_pi_G_physical      ( configMap.getValue_in_code_unit<G_units>("gravity", "4_Pi_G", 1.0) ),
    passive_scalars         ( configMap.getValue<std::vector<std::string>>("run", "passive_scalars_names", {}) ),
    level_max               ( configMap.getValue<uint32_t>("amr", "level_max") ),
    cosmology               ( configMap.getValue<bool>("cosmology", "active", false) )
  {
    DYABLO_ASSERT_HOST_RELEASE( foreach_cell.getDim() == 3, "Sink particles are only implemented in 3D" );

    const std::string hydro_update = configMap.getValue<std::string>("hydro", "update", "HydroUpdate_euler");
    DYABLO_ASSERT_HOST_RELEASE( hydro_update.find("MHD") == std::string::npos && hydro_update.find("GLM") == std::string::npos,
      "Sink particles don't support MHD, but hydro/update is " << hydro_update );

    const Kokkos::Array<uint32_t, 3> bs = foreach_cell.blockSize();
    const real_t min_dx = ( configMap.getValue<real_t>("mesh", "xmax", 1.0) - configMap.getValue<real_t>("mesh", "xmin", 0.0) ) / ((1 << level_max) * bs[IX]);
    const real_t min_dy = ( configMap.getValue<real_t>("mesh", "ymax", 1.0) - configMap.getValue<real_t>("mesh", "ymin", 0.0) ) / ((1 << level_max) * bs[IY]);
    const real_t min_dz = ( configMap.getValue<real_t>("mesh", "zmax", 1.0) - configMap.getValue<real_t>("mesh", "zmin", 0.0) ) / ((1 << level_max) * bs[IZ]);
    DYABLO_ASSERT_HOST_RELEASE( min_dx == min_dy && min_dx == min_dz,
      "Sink particles only support cubic cells, but dx/dy/dz at level_max are "
      << min_dx << "/" << min_dy << "/" << min_dz );

    DYABLO_ASSERT_HOST_RELEASE( n_jeans > 0, "sink/n_jeans must be positive" );
    DYABLO_ASSERT_HOST_RELEASE( mass_sink_seed_physical > 0 && mass_sink_seed_physical <= m_target_physical,
      "sink/mass_sink_seed must be positive and at most sink/m_target" );
    DYABLO_ASSERT_HOST_RELEASE( b_spline_order >= 2 && b_spline_order <= 4,
      "sink/b_spline_order (" << b_spline_order << ") must be 2 (CIC), 3 (TSC) or 4 (PCS)" );
    DYABLO_ASSERT_HOST_RELEASE( (uint32_t)( 2 * ( b_spline_order / 2 ) ) <= std::min( { bs[IX], bs[IY], bs[IZ] } ),
      "sink/b_spline_order (" << b_spline_order << ") needs an AMR block size of at least " << 2 * ( b_spline_order / 2 ) );
  }

  void update(UserData& U, ScalarSimulationData& scalar_data)
  {
    timers.get("ParticleUpdate_sink_formation").start();

    const real_t aexp = scalar_data.hasValue<real_t>("aexp") ? scalar_data.get<real_t>("aexp") : 1;
    const real_t time = cosmology ? scalar_data.get<real_t>("time_physical") : scalar_data.get<real_t>("time");
    const real_t dt = scalar_data.get<real_t>("dt");
    const bool has_gravity = U.has_field("gx");

    const real_t mass_seed = Units::physical_to_supercomoving<Units::Mass>( mass_sink_seed_physical, aexp );
    const real_t m_target = Units::physical_to_supercomoving<Units::Mass>( m_target_physical, aexp );
    const real_t G = Units::physical_to_supercomoving<G_units>( four_pi_G_physical, aexp ) / ( 4 * M_PI );
    const int order = b_spline_order;

    const uint32_t level_max = this->level_max;
    const real_t n_jeans = this->n_jeans;
    const real_t gamma0 = this->gamma0;


    // mass is the immediate gravitational mass of the sink (m_target), m_acc the gas mass it holds
    if( !U.has_ParticleArray( sink_arr_name ) )
      U.new_ParticleArray( sink_arr_name, 0 );
    for( const char* attr : { "mass", "m_acc", "vx", "vy", "vz", "Lx", "Ly", "Lz", "id", "birth_time", "dm_acc" } )
      if( !U.has_ParticleAttribute( sink_arr_name, attr ) )
        U.new_ParticleAttribute( sink_arr_name, attr );

    const int n_loc = U.getParticleArray( sink_arr_name ).getNumParticles();

    // Before taking any accessor : new_fields() can reallocate the field array
    U.new_fields( {"sink_mask"} );
    UserData::FieldAccessor Umask = U.getAccessor( { {"sink_mask", 0} } );

    const UserData::FieldAccessor Uin = U.getAccessor( ConsState::getFieldsInfo() );

    FieldsAccessor Upassive;
    if( passive_scalars.empty() ) {
      Upassive = {};
    }
    else {
      std::vector<UserData::FieldAccessor_FieldInfo> fields_info;
      for( size_t i=0; i<passive_scalars.size(); i++ )
        fields_info.push_back( {passive_scalars[i], (VarIndex)i} );
      Upassive = U.getAccessor<passive_scalar_t, DYNAMIC_FIELD_COUNT>( fields_info );
    }

    enum VarIndex_g{ IGX, IGY, IGZ };
    UserData::FieldAccessor Ug;
    if( has_gravity )
      Ug = U.getAccessor( { {"gx",IGX}, {"gy",IGY}, {"gz",IGZ} } );

    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();
    const MpiComm comm = foreach_cell.get_amr_mesh().getMpiComm();

    // Comm the ghosts
    GhostCommunicator ghost_comm( foreach_cell.get_amr_mesh(), U.getShape(), 2 * ( order / 2 ) );
    ghost_comm.exchange_ghosts( U.getAccessor( { {"rho", 0} } ) );

    // -------------------------------------------------------------------
    // Mask 😷 the accretion stencil of every growing sink and find the largest sink id
    real_t id_max_loc = 0;
    if( n_loc > 0 ) {
      enum VarIndex_particle{ IM_ACC, IID };
      auto Ppos = U.getParticleArray( sink_arr_name );
      auto Pdata = U.getParticleAccessor( sink_arr_name, { {"m_acc",IM_ACC}, {"id",IID} } );

      foreach_particle.reduce_particle( "sink_formation_mask", Ppos,
        KOKKOS_LAMBDA( const ForeachParticle::ParticleIndex& iPart, real_t& id_max )
      {
        id_max = FMAX( id_max, Pdata.at(iPart, IID) );
        if( !(Pdata.at(iPart, IM_ACC) < ( 1 - 1e-6 ) * m_target) )
          return;
        foreach_stencil_cell( cells, { Ppos.pos(iPart, IX), Ppos.pos(iPart, IY), Ppos.pos(iPart, IZ) }, order,
          [&]( const CellIndex& iT )
        {
          Kokkos::atomic_add( &Umask.at( iT, 0 ), 1 );
        });
      }, Kokkos::Max<real_t>( id_max_loc ));
    }
    // Comm ghosts such that a sink in a ghost octant can prevent formation of a sink in the local rank's octant
    ghost_comm.reduce_ghosts( Umask );

    // -------------------------------------------------------------------
    // Pass 1 : count the local formation cells
    uint32_t n_new_loc32 = 0;
    foreach_cell.reduce_cell( "count_sink_formation_cells", U.getShape(),
      CELL_LAMBDA(const ForeachCell::CellIndex& iCell, uint32_t& count)
    {
      count += sink_forms_in( Uin, Umask, cells, iCell, level_max, n_jeans, G, gamma0, mass_seed ) ? 1 : 0;
    }, n_new_loc32);
    const int n_new_loc = n_new_loc32;

    // -------------------------------------------------------------------
    // Pass 2 : store them
    Kokkos::View< ForeachCell::CellIndex* > new_cells( "sink_formation_cells", n_new_loc );
    Kokkos::View<uint32_t> new_counter( "sink_formation_counter" );
    foreach_cell.foreach_cell( "store_sink_formation_cells", U.getShape(),
      CELL_LAMBDA(const ForeachCell::CellIndex& iCell)
    {
      if( sink_forms_in( Uin, Umask, cells, iCell, level_max, n_jeans, G, gamma0, mass_seed ) )
        new_cells( Kokkos::atomic_fetch_add( &new_counter(), 1 ) ) = iCell;
    });

    // New ids continue from the largest existing id, rank after rank
    real_t id_max = 0;
    comm.MPI_Allreduce( &id_max_loc, &id_max, 1, MpiComm::MPI_Op_t::MAX );
    int n_new_incl = 0, n_new_glob = 0;
    comm.MPI_Scan( &n_new_loc, &n_new_incl, 1, MpiComm::MPI_Op_t::SUM );
    comm.MPI_Allreduce( &n_new_loc, &n_new_glob, 1, MpiComm::MPI_Op_t::SUM );
    const real_t id_first = id_max + 1 + ( n_new_incl - n_new_loc );

    // -------------------------------------------------------------------
    // Pass 3 : spawn the sinks and take the seed mass out of their cell
    U.new_ParticleArray( "spawned_sinks", n_new_loc );
    for( const char* attr : { "mass", "m_acc", "vx", "vy", "vz", "Lx", "Ly", "Lz", "id", "birth_time", "dm_acc" } )
      if( !U.has_ParticleAttribute( "spawned_sinks", attr ) )
        U.new_ParticleAttribute( "spawned_sinks", attr );

    { // scope guard for "spawned_sinks"
      enum VarIndex_particle{ IMASS, IM_ACC, IVX, IVY, IVZ, ILX, ILY, ILZ, IID, IBIRTH_TIME, IDM_ACC };
      UserData::ParticleAccessor Pnew_data = U.getParticleAccessor( "spawned_sinks", {
        {"mass", IMASS}, {"m_acc", IM_ACC},
        {"vx", IVX}, {"vy", IVY}, {"vz", IVZ},
        {"Lx", ILX}, {"Ly", ILY}, {"Lz", ILZ}, // we will accrete angular momentum later
        {"id", IID},
        {"birth_time", IBIRTH_TIME},
        {"dm_acc", IDM_ACC}
      } );
      auto Pnew = U.getParticleArray( "spawned_sinks" );

      foreach_particle.foreach_particle( "fill_spawned_sinks", Pnew,
        KOKKOS_LAMBDA( const ForeachParticle::ParticleIndex& iPart )
      {
        const CellIndex iCell = new_cells(iPart);
        const auto cell_size  = cells.getCellSize( iCell );
        const auto cell_pos   = cells.getCellCenter( iCell );

        const real_t Vcell = cell_size[IX]*cell_size[IY]*cell_size[IZ];
        const real_t rho = Uin.at( iCell, ConsState::VarIndex::Irho );

        Pnew.pos(iPart, IX) = cell_pos[IX];
        Pnew.pos(iPart, IY) = cell_pos[IY];
        Pnew.pos(iPart, IZ) = cell_pos[IZ];
        Pnew_data.at(iPart, IMASS)  = m_target;
        Pnew_data.at(iPart, IM_ACC) = mass_seed;

        // velocity half a kick behind the gas (look into why this is needed)
        // (v - g*dt/2)
        for( int d=0; d<3; d++ )
        {
          const real_t g = has_gravity ? Ug.at( iCell, IGX + d ) : 0;
          Pnew_data.at(iPart, IVX + d) = Uin.at( iCell, ConsState::VarIndex::Irho_vx + d ) / rho - 0.5 * g * dt;
          Pnew_data.at(iPart, ILX + d) = 0;
        }
        Pnew_data.at(iPart, IID) = id_first + iPart;
        Pnew_data.at(iPart, IBIRTH_TIME) = time;
        Pnew_data.at(iPart, IDM_ACC) = 0;

        // Take the seed out of the host cell
        // (one sink per cell, so no atomics needed)
        real_t factor = 1 - mass_seed / ( rho * Vcell );
        for( int ivar = 0 ; ivar < Uin.nbFields() ; ivar++ )
          Uin.at_ivar( iCell, ivar ) *= factor;
        for( int ivar = 0 ; ivar < Upassive.nbFields() ; ivar++ )
          Upassive.at_ivar( iCell, ivar ) *= factor;

      });
    }

    U.delete_field( "sink_mask" );

    // Every new sink has mass = m_target > 0 : they are all merged in
    U.merge_particles_if( sink_arr_name, "spawned_sinks", "mass" );

    if( n_new_glob > 0 && comm.MPI_Comm_rank() == 0 )
      std::cout << "Formed " << n_new_glob << " sink particles" << std::endl;

    timers.get("ParticleUpdate_sink_formation").stop();
  }

private:
  ForeachCell& foreach_cell;
  ForeachParticle foreach_particle;
  Timers& timers;

  std::string sink_arr_name;
  real_t n_jeans;                   //!< a cell forms a sink when its Jeans length is shorter than n_jeans cells
  real_t mass_sink_seed_physical;   //!< gas mass a new sink takes from its cell
  real_t m_target_physical;         //!< gravitational mass of every sink, and the m_acc at which it stops growing
  int b_spline_order;               //!< accretion stencil of 2 (CIC), 3 (TSC) or 4 (PCS) cells per axis
  real_t gamma0;
  real_t four_pi_G_physical;
  std::vector<std::string> passive_scalars;
  uint32_t level_max;
  bool cosmology;
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::ParticleUpdateFactory,
                  dyablo::ParticleUpdate_sink_formation,
                  "ParticleUpdate_sink_formation")
