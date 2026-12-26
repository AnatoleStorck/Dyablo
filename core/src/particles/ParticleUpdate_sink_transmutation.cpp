#include "ParticleUpdate_base.h"

#include "ForeachParticle.h"
#include "foreach_cell/ForeachCell.h"
#include "passive_scalars/passive_scalar_type.h"
#include "user_data/FieldAccessor.h"
#include "user_data/ParticleAccessor.h"
#include "utils/units/Units.h"

namespace dyablo {

/**
 * @brief Turns every sink that has reached its accretion limit (m_acc = m_target) into a star particle.
 *
 * The star is born now, at the position and velocity of the sink, with the gas mass the sink holds (m_acc).
 * The sink is removed, and its angular momentum with it (stars don't carry any).
 *
 * NOTE: Run it after ParticleUpdate_sink_accretion, and set sink/star_array_name to the array
 *       used by the star plugins (star_formation/array_name, star_feedback/array_name).
 */
class ParticleUpdate_sink_transmutation : public ParticleUpdate {
public:
  ParticleUpdate_sink_transmutation(
          ConfigMap& configMap,
          ForeachCell& foreach_cell,
          Timers& timers)
  : foreach_cell      ( foreach_cell ),
    foreach_particle  ( foreach_cell.get_amr_mesh(), configMap ),
    timers            ( timers ),
    sink_arr_name     ( configMap.getValue<std::string>("sink", "array_name", "sinks") ),
    star_arr_name     ( configMap.getValue<std::string>("sink", "star_array_name", "stars") ),
    m_target_physical ( configMap.getValue_in_code_unit<Units::Mass>("sink", "m_target") ),
    Z_over_Zsun       ( configMap.getValue<real_t>("constant_metallicity", "Z_over_Zsun", 1.0) ), // used if no metallicity field
    cosmology         ( configMap.getValue<bool>("cosmology", "active", false) )
  {
    DYABLO_ASSERT_HOST_RELEASE( sink_arr_name != star_arr_name,
      "sink/array_name and sink/star_array_name must differ, but both are " << sink_arr_name );
  }

  void update(UserData& U, ScalarSimulationData& scalar_data)
  {
    timers.get("ParticleUpdate_sink_transmutation").start();
    transmute( U, scalar_data );
    timers.get("ParticleUpdate_sink_transmutation").stop();
  }

  void transmute(UserData& U, ScalarSimulationData& scalar_data)
  {
    // Same attributes as ParticleUpdate_star_formation
    if( !U.has_ParticleArray( star_arr_name ) )
      U.new_ParticleArray( star_arr_name, 0 );
    for( const char* attr : { "mass", "birth_mass", "vx", "vy", "vz", "birth_time", "id", "metallicity" } )
      if( !U.has_ParticleAttribute( star_arr_name, attr ) )
        U.new_ParticleAttribute( star_arr_name, attr );

    if( !U.has_ParticleArray( sink_arr_name ) )
      return;

    const real_t aexp = scalar_data.hasValue<real_t>("aexp") ? scalar_data.get<real_t>("aexp") : 1;
    const real_t time = cosmology ? scalar_data.get<real_t>("time_physical") : scalar_data.get<real_t>("time");
    const real_t m_target = Units::physical_to_supercomoving<Units::Mass>( m_target_physical, aexp );
    const MpiComm comm = foreach_cell.get_amr_mesh().getMpiComm();

    // These keep the current sinks alive when the sink array is replaced below
    enum VarIndex_sink{ IM_ACC, IVX, IVY, IVZ };
    const auto Psink = U.getParticleArray( sink_arr_name );
    const auto Psink_data = U.getParticleAccessor( sink_arr_name, { {"m_acc",IM_ACC}, {"vx",IVX}, {"vy",IVY}, {"vz",IVZ} } );

    // Same test as sink_formation, sink_accretion and RefineCondition_sink
    auto is_full = KOKKOS_LAMBDA( const ForeachParticle::ParticleIndex& iPart )
    {
      return !( Psink_data.at(iPart, IM_ACC) < ( 1 - 1e-6 ) * m_target );
    };

    // -------------------------------------------------------------------
    // Count the sinks to transmute
    int n_new_loc = 0;
    foreach_particle.reduce_particle( "count_full_sinks", Psink,
      KOKKOS_LAMBDA( const ForeachParticle::ParticleIndex& iPart, int& count )
    {
      count += is_full( iPart ) ? 1 : 0;
    }, n_new_loc);

    int n_new_incl = 0, n_new_glob = 0;
    comm.MPI_Scan( &n_new_loc, &n_new_incl, 1, MpiComm::MPI_Op_t::SUM );
    comm.MPI_Allreduce( &n_new_loc, &n_new_glob, 1, MpiComm::MPI_Op_t::SUM );
    if( n_new_glob == 0 )
      return;

    // -------------------------------------------------------------------
    // New ids continue from the largest star id, rank after rank
    // (sink ids are numbered separately, so keeping them could duplicate a star id)
    real_t id_max_loc = 0, id_max = 0;
    {
      const auto Pstar = U.getParticleArray( star_arr_name );
      const auto Pstar_id = U.getParticleAccessor( star_arr_name, { {"id", 0} } );
      foreach_particle.reduce_particle( "max_star_id", Pstar,
        KOKKOS_LAMBDA( const ForeachParticle::ParticleIndex& iPart, real_t& m )
      {
        m = FMAX( m, Pstar_id.at(iPart, 0) );
      }, Kokkos::Max<real_t>( id_max_loc ));
    }
    comm.MPI_Allreduce( &id_max_loc, &id_max, 1, MpiComm::MPI_Op_t::MAX );
    const real_t id_first = FMAX( id_max + 1, 0 ) + ( n_new_incl - n_new_loc );

    // -------------------------------------------------------------------
    // Replace the sink array by one with only the growing sinks
    std::vector<UserData::ParticleAccessor_AttributeInfo> sink_attrs;
    for( const std::string& attr : U.getEnabledParticleAttributes( sink_arr_name ) )
      sink_attrs.push_back( {attr, (VarIndex)sink_attrs.size()} );
    const auto Psink_all = U.getParticleAccessor( sink_arr_name, sink_attrs );

    U.delete_ParticleArray( sink_arr_name );
    U.new_ParticleArray( sink_arr_name, Psink.getNumParticles() - n_new_loc );
    for( const auto& attr : sink_attrs )
      U.new_ParticleAttribute( sink_arr_name, attr.name );

    // merge_particles_if() needs every attribute of the star array
    U.new_ParticleArray( "transmuted_sinks", n_new_loc );
    for( const std::string& attr : U.getEnabledParticleAttributes( star_arr_name ) )
      U.new_ParticleAttribute( "transmuted_sinks", attr );

    // -------------------------------------------------------------------
    // Sort each sink into the stars or the remaining sinks
    {
      enum VarIndex_star{ IMASS, IBIRTH_MASS, ISTAR_VX, ISTAR_VY, ISTAR_VZ, IBIRTH_TIME, IID, IMETALLICITY };
      const auto Pnew = U.getParticleArray( "transmuted_sinks" );
      const auto Pnew_data = U.getParticleAccessor( "transmuted_sinks", {
        {"mass", IMASS}, {"birth_mass", IBIRTH_MASS},
        {"vx", ISTAR_VX}, {"vy", ISTAR_VY}, {"vz", ISTAR_VZ},
        {"birth_time", IBIRTH_TIME},
        {"id", IID},
        {"metallicity", IMETALLICITY}
      } );
      const auto Pkept = U.getParticleArray( sink_arr_name );
      const auto Pkept_all = U.getParticleAccessor( sink_arr_name, sink_attrs );

      // Sinks don't track the metallicity of what they accrete : use the gas around them (like star_formation)
      const bool has_metallicity = U.has_field<passive_scalar_t>("metallicity");
      const UserData::FieldAccessor Urho = U.getAccessor( {{"rho", 0}} );
      UserData::FieldAccessor_t<passive_scalar_t> UrhoZ;
      if( has_metallicity )
        UrhoZ = U.getAccessor<passive_scalar_t>( {{"metallicity", 0}} );
      const real_t Z_constant = this->Z_over_Zsun * 0.0134;

      const ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

      foreach_particle.scan_particle( "transmute_sinks", Psink,
        KOKKOS_LAMBDA( const ForeachParticle::ParticleIndex& iPart, uint32_t& n_full, const bool final )
      {
        const bool full = is_full( iPart );
        if( final && full )
        {
          const uint32_t iNew = n_full;
          for( ComponentIndex3D d : { IX, IY, IZ } )
            Pnew.pos(iNew, d) = Psink.pos(iPart, d);
          Pnew_data.at(iNew, ISTAR_VX)    = Psink_data.at(iPart, IVX);
          Pnew_data.at(iNew, ISTAR_VY)    = Psink_data.at(iPart, IVY);
          Pnew_data.at(iNew, ISTAR_VZ)    = Psink_data.at(iPart, IVZ);
          Pnew_data.at(iNew, IMASS)       = Psink_data.at(iPart, IM_ACC);
          Pnew_data.at(iNew, IBIRTH_MASS) = Psink_data.at(iPart, IM_ACC);
          Pnew_data.at(iNew, IBIRTH_TIME) = time;
          Pnew_data.at(iNew, IID)         = id_first + iNew;

          real_t Z = Z_constant;
          if( has_metallicity )
          {
            const ForeachCell::CellIndex iCell = cells.getCellFromPos( { Psink.pos(iPart, IX), Psink.pos(iPart, IY), Psink.pos(iPart, IZ) } );
            Z = UrhoZ.at(iCell, 0) / Urho.at(iCell, 0);
          }
          Pnew_data.at(iNew, IMETALLICITY) = Z;
        }
        else if( final )
        {
          const uint32_t iKept = iPart - n_full;
          for( ComponentIndex3D d : { IX, IY, IZ } )
            Pkept.pos(iKept, d) = Psink.pos(iPart, d);
          for( int ivar = 0 ; ivar < Psink_all.nbFields() ; ivar++ )
            Pkept_all.at_ivar(iKept, ivar) = Psink_all.at_ivar(iPart, ivar);
        }
        if( full )
          n_full++;
      });
    }

    // Every new star has mass = m_acc > 0 : they are all merged in
    U.merge_particles_if( star_arr_name, "transmuted_sinks", "mass" );

    if( comm.MPI_Comm_rank() == 0 )
      std::cout << "Turned " << n_new_glob << " sink particles into stars" << std::endl;
  }

private:
  ForeachCell& foreach_cell;
  ForeachParticle foreach_particle;
  Timers& timers;

  std::string sink_arr_name;
  std::string star_arr_name;
  real_t m_target_physical;   //!< m_acc at which a sink stops growing and becomes a star
  real_t Z_over_Zsun;
  bool cosmology;
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::ParticleUpdateFactory,
                  dyablo::ParticleUpdate_sink_transmutation,
                  "ParticleUpdate_sink_transmutation")
