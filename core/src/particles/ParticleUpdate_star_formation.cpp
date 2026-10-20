#include "ParticleUpdate_base.h"

#include "ForeachParticle.h"
#include "foreach_cell/ForeachCell.h"
#include "utils/units/Units.h"
#include "hyperbolic/policy/HyperbolicPolicy_Hydro.h"
#include "user_data/ParticleAccessor.h"
#include "user_data/FieldAccessor.h"

#include "utils/misc/CellRandom.h"

namespace dyablo {

namespace rand {
    // ! Draw from a Poisson distribution
    template<typename real_t>
    KOKKOS_INLINE_FUNCTION
    uint32_t poisson(const real_t lambda, CellRandom& rand_gen) {
        // Adapted from https://github.com/ramses-organisation/ramses/blob/3ef7f32e8a194cb73d337d27dcef759bf0a2277d/amr/random.f90#L61

        const uint32_t NPoissonLimit = 10;
        const uint32_t NpoissonLimitx10 = 10 * NPoissonLimit;

        uint32_t PoissNum;

        if (lambda <= NPoissonLimit) {
            const real_t Norm = exp(-lambda);
            real_t Repar = 1;
            real_t Proba = 1;
            PoissNum = 0;

            const real_t RandNum = rand_gen.drand();

            while ((Repar * Norm <= RandNum) & (PoissNum <= NpoissonLimitx10)) {
                ++PoissNum;
                Proba *= lambda / PoissNum;
                Repar += Proba;
            }
        } else {
            const real_t GaussNum = FMAX(
                rand_gen.normal() * SQRT(lambda) - 0.5 + lambda,
                0.
            );
            PoissNum = std::round(GaussNum);
        }

        return PoissNum;
    }
}

class ParticleUpdate_star_formation : public ParticleUpdate {
public:
  using Policy = HyperbolicPolicy_State_Hydro;
  using Policy_Params = HyperbolicPolicy_Hydro_Params;

  ParticleUpdate_star_formation(
          ConfigMap& configMap,
          ForeachCell& foreach_cell,
          Timers& timers)
  : foreach_cell          ( foreach_cell ),
    foreach_particle      ( foreach_cell.get_amr_mesh(), configMap ),
    timers                ( timers ),
    policy_params         ( Policy_Params::from_configMap(configMap) ),
    cosmology             ( configMap.getValue<bool>("cosmology", "active", false) ),
    particle_array_name   ( configMap.getValue<std::string>("star_formation", "array_name") ),
    rho_threshold_physical( configMap.getValue_in_code_unit<Units::Density>("star_formation", "density_threshold", "10 proton_mass/cm**3") ),
    Z_over_Zsun           ( configMap.getValue<real_t>("constant_metallicity", "Z_over_Zsun", 1.0) ), // used if no metallicity field
    epsilon_star          ( configMap.getValue<real_t>("star_formation", "epsilon_star") ),
    passive_scalars_names ( configMap.getValue<std::vector<std::string>>("run", "passive_scalars_names", {}) ),
    seed                  ( 100 ),
    rand_pool             ( seed*GlobalMpiSession::get_comm_world().MPI_Comm_rank()+1 ),
    P_over_rho_threshold_physical(
      configMap.getValue_in_code_unit<Units::Temperature>("star_formation", "temperature_threshold", "1e4 K") *
      Units::constant_to_code_units(Units::KBOLTZ() / Units::PROTON_MASS())
    ),
    rho_m([&]() {
      using Inv_Time = decltype(1 / Units::s());
      using G_units = decltype(Units::NEWTON_G());
      // Set it to zero if not cosmological run
      if (!cosmology)
        return 0.0;

      // How much above the mean matter density should the threshold be?
      const real_t Delta = configMap.getValue<real_t>("star_formation", "mean_overdensity_threshold", 200);

      // Compute mean matter density
      const auto H0 = configMap.getValue_in_code_unit<Inv_Time>("cosmology", "H0");
      const auto four_pi_G = configMap.getValue_in_code_unit<G_units>( "gravity", "4_Pi_G" );
      const auto rhoc = 3.0 * H0 * H0 /( 2 * four_pi_G );
      const real_t omegam = configMap.getValue<real_t>("cosmology", "omegam", 0.3);

      return rhoc * omegam * Delta;
    }()),
    random_stream   ( 100 * uint64_t(GlobalMpiSession::get_comm_world().MPI_Comm_rank()) + 1)
  {
    const uint32_t level_max = configMap.getValue<uint32_t>("amr", "level_max");

    const real_t xmin = configMap.getValue<real_t>("mesh", "xmin", 0.0);
    const real_t xmax = configMap.getValue<real_t>("mesh", "xmax", 1.0);
    const real_t ymin = configMap.getValue<real_t>("mesh", "ymin", 0.0);
    const real_t ymax = configMap.getValue<real_t>("mesh", "ymax", 1.0);
    const real_t zmin = configMap.getValue<real_t>("mesh", "zmin", 0.0);
    const real_t zmax = configMap.getValue<real_t>("mesh", "zmax", 1.0);

    // Get length units
    const real_t Lx = (xmax - xmin);
    const real_t Ly = (ymax - ymin);
    const real_t Lz = (zmax - zmin);

    const uint32_t bx = configMap.getValue<uint32_t>("amr", "bx", 0);
    const uint32_t by = configMap.getValue<uint32_t>("amr", "by", 0);
    const uint32_t bz = configMap.getValue<uint32_t>("amr", "bz", 1);

    const real_t min_dx = Lx / ((1 << level_max) * bx);
    const real_t min_dy = Ly / ((1 << level_max) * by);
    const real_t min_dz = Lz / ((1 << level_max) * bz);

    this->vol_min = min_dx * min_dy * min_dz;
  }

  void update(UserData& U, ScalarSimulationData& scalar_data)
  {
    timers.get("ParticleUpdate_star_formation").start();

    const Policy policy( this->policy_params );

    UserData::FieldAccessor Uin = policy.getUin(U);

    const real_t dt = scalar_data.get<real_t>("dt");
    const real_t aexp = scalar_data.hasValue<real_t>("aexp") ? scalar_data.get<real_t>("aexp") : 1;

    const real_t time = cosmology ?
      scalar_data.get<real_t>("time_physical")
      : scalar_data.get<real_t>("time");

    // Star formation parameters
    const real_t rho_threshold = FMAX(
      Units::physical_to_supercomoving<Units::Density>(this->rho_threshold_physical, aexp),
      this->rho_m
    );
    using P_over_rho_u = decltype(Units::m2() / Units::s2());
    const real_t P_over_rho_threshold = Units::physical_to_supercomoving<P_over_rho_u>(this->P_over_rho_threshold_physical, aexp);

    const real_t Mstar = rho_threshold * this->vol_min;
    const real_t epsilon_star = this->epsilon_star;

    // Gravitational constant in supercomoving units
    using G_unit = decltype(Units::NEWTON_G());
    const real_t G = Units::physical_to_supercomoving<G_unit>(Units::constant_to_code_units(Units::NEWTON_G()), aexp);

    // Optionally use the metallicity (if present)
    bool has_metallicity = U.has_field("metallicity");
    UserData::FieldAccessor UinZ;
    if (has_metallicity)
      UinZ = U.getAccessor( {{"metallicity", 0}} );

    // scale the passive scalars with the gas density
    std::set<std::string> depleted_names( passive_scalars_names.begin(), passive_scalars_names.end() );
    if (has_metallicity)
      depleted_names.insert( "metallicity" );
    std::vector<UserData::FieldAccessor_FieldInfo> depleted_fields;
    for (const std::string& name : depleted_names)
      depleted_fields.push_back( {name, (int)depleted_fields.size()} );
    UserData::FieldAccessor_impl<DYNAMIC_FIELD_COUNT> Uin_depleted;
    if (!depleted_fields.empty())
      Uin_depleted = U.getAccessor<real_t, DYNAMIC_FIELD_COUNT>( depleted_fields );

    auto isStarFormingCell = KOKKOS_LAMBDA( real_t rho, real_t P )
    {
      return (rho > rho_threshold) & ((P / rho) < P_over_rho_threshold);
    };

    uint32_t n_star_forming_cells = 0;

    // -------------------------------------------------------------------
    // First pass, count number of star forming cells
    foreach_cell.reduce_cell( "count_star_forming_cells", U.getShape(),
      CELL_LAMBDA(const ForeachCell::CellIndex& iCell, uint32_t& count)
    {
      auto u = policy.getConsState( Uin, iCell );
      auto q = policy.consToPrim( u );

      bool starForming = isStarFormingCell(q.rho, q.p);
      count += starForming ? 1 : 0;
    }, n_star_forming_cells);

    Kokkos::View< ForeachCell::CellIndex* > star_forming_cells("star_forming_cells", n_star_forming_cells);
    Kokkos::View<uint32_t> star_forming_cell_id("star_forming_cell_id");

    // -------------------------------------------------------------------
    // Second pass, store star forming cell ids
    foreach_cell.foreach_cell( "store_star_forming_cells", U.getShape(),
      CELL_LAMBDA(const ForeachCell::CellIndex& iCell)
    {
      auto u = policy.getConsState( Uin, iCell );
      auto q = policy.consToPrim( u );

      bool starForming = isStarFormingCell(q.rho, q.p);

      if( starForming )
      {
        uint32_t id = Kokkos::atomic_fetch_add(&star_forming_cell_id(), 1);
        star_forming_cells(id) = iCell;
      }
    });

    // -------------------------------------------------------------------
    // Third pass, spawn star particles in star forming cells
    U.new_ParticleArray("spawned_particles", n_star_forming_cells);
    U.new_ParticleAttribute("spawned_particles", "mass");
    U.new_ParticleAttribute("spawned_particles", "birth_mass");
    U.new_ParticleAttribute("spawned_particles", "vx");
    U.new_ParticleAttribute("spawned_particles", "vy");
    U.new_ParticleAttribute("spawned_particles", "vz");
    U.new_ParticleAttribute("spawned_particles", "birth_time");
    U.new_ParticleAttribute("spawned_particles", "id");
    U.new_ParticleAttribute("spawned_particles", "metallicity");

    // Ensure the destination particle array exists
    if( !U.has_ParticleArray( particle_array_name ) )
    {
      U.new_ParticleArray( particle_array_name, 0 );
      for( const char* attr : { "mass", "birth_mass", "vx", "vy", "vz", "birth_time", "id", "metallicity" } )
        U.new_ParticleAttribute( particle_array_name, attr );
    }

    { // scope guard important to avoid keeping references to "spawned_particles" array
      enum VarIndex_particle{
        IMASS, IBIRTHMASS, IVX, IVY, IVZ, IBIRTH_TIME, IID, IMETALLICITY
      };
      UserData::ParticleAccessor Pnew_data = U.getParticleAccessor( "spawned_particles", {
        {"mass", IMASS},
        {"birth_mass", IBIRTHMASS},
        {"vx", IVX},
        {"vy", IVY},
        {"vz", IVZ},
        {"birth_time", IBIRTH_TIME},
        {"id", IID},
        {"metallicity", IMETALLICITY}
      } );

      auto Pnew = U.getParticleArray( "spawned_particles" );

      ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

      const uint64_t step = scalar_data.get<int>("iter");
      const uint64_t random_stream = this->random_stream;

      int Nstar_formed = 0;

      const real_t Z_over_Zsun = this->Z_over_Zsun;

      foreach_particle.reduce_particle( "fill_spawned_particles", Pnew,
        KOKKOS_LAMBDA (ParticleData::ParticleIndex iPart, int& Nstar_formed)
      {
        auto iCell = star_forming_cells(iPart);

        const auto cell_size = cells.getCellSize( iCell );
        const auto cell_pos = cells.getCellCenter( iCell );

        const real_t Vcell = cell_size[IX]*cell_size[IY]*cell_size[IZ];

        auto u_in = policy.getConsState( Uin, iCell );
        auto q = policy.consToPrim( u_in );

        Pnew.pos(iPart, IX) = cell_pos[IX];
        Pnew.pos(iPart, IY) = cell_pos[IY];
        Pnew.pos(iPart, IZ) = cell_pos[IZ];
        Pnew_data.at(iPart, IVX) = q.u;
        Pnew_data.at(iPart, IVY) = q.v;
        Pnew_data.at(iPart, IVZ) = q.w;
        Pnew_data.at(iPart, IBIRTH_TIME) = time;

        real_t Mparticle = 0;
        {
          real_t Mcell = Vcell * q.rho;

          // Free fall time of an homogenous sphere
          const real_t tstar = 0.5427 * SQRT(1 / (G * q.rho));
          // Gas mass to be converted into stars
          real_t Mgas = dt * epsilon_star * Mcell / tstar;

          const real_t Nstar_mean = Mgas / Mstar;
          rand::CellRandom rand_gen(step, iCell, random_stream);
          const uint32_t Nstar = rand::poisson(Nstar_mean, rand_gen);

          Nstar_formed += Nstar > 0 ? 1 : 0;

          Mparticle = FMIN(Nstar * Mstar, 0.9 * Mcell);
        }

        Pnew_data.at(iPart, IMASS)      = Mparticle;
        Pnew_data.at(iPart, IBIRTHMASS) = Mparticle;
        if (has_metallicity)
          Pnew_data.at(iPart, IMETALLICITY) = UinZ.at_ivar(iCell, 0) / q.rho;
        else
          Pnew_data.at(iPart, IMETALLICITY) = Z_over_Zsun * 0.0134; // Assuming constant metallicity

        // Deplete the gas, passive scalars and metallicity following SF
        const real_t rho_old = q.rho;
        q.rho -= Mparticle / Vcell;
        if (Mparticle > 0) {
          const real_t rho_factor = q.rho / rho_old;
          for (int ivar = 0; ivar < Uin_depleted.nbFields(); ++ivar)
            Uin_depleted.at_ivar(iCell, ivar) *= rho_factor;
        }

        auto u_out = policy.primToCons( q );
        policy.setConsState( Uin, iCell, u_out );

      }, Nstar_formed);

      if (Nstar_formed > 0)
        std::cout << "Formed " << Nstar_formed << " star particles" << std::endl;

      // Give unique ids to the new stars if the 'id' attribute exists
      if( U.has_ParticleAttribute( particle_array_name, "id" ) )
      {
        auto P = U.getParticleArray( particle_array_name );
        UserData::ParticleAccessor Pid = U.getParticleAccessor( particle_array_name, {{"id", 0}} );

        real_t id_max;
        foreach_particle.reduce_particle( "max_star_id", P,
          KOKKOS_LAMBDA( ParticleData::ParticleIndex iPart, real_t& m )
        {
          m = FMAX( m, Pid.at(iPart, 0) );
        }, Kokkos::Max<real_t>(id_max) );

        // Get the global maximum id across all ranks
        const MpiComm& comm = GlobalMpiSession::get_comm_world();
        real_t id_max_global;
        comm.MPI_Allreduce( &id_max, &id_max_global, 1, MpiComm::MPI_Op_t::MAX );

        // Number of new stars formed on this rank, and up to this rank (inclusive)
        const uint64_t n_formed = Nstar_formed;
        uint64_t n_formed_upto_rank;
        comm.MPI_Scan( &n_formed, &n_formed_upto_rank, 1, MpiComm::MPI_Op_t::SUM );

        // Starting id for the new stars on this rank
        const real_t id_first = FMAX( id_max_global + 1, 0 ) + (n_formed_upto_rank - n_formed);

        // Assign unique ids through a scan (only assigned if particle formed, i.e mass > 0)
        foreach_particle.scan_particle( "assign_star_ids", Pnew,
          KOKKOS_LAMBDA( ParticleData::ParticleIndex iPart, uint64_t& index, const bool final )
        {
          const bool formed = Pnew_data.at(iPart, IMASS) != 0;
          if( final && formed ) // only assign the ID on the final pass
            Pnew_data.at(iPart, IID) = id_first + index;
          if( formed )
            index++;
        });
      }
    }

    // Merge spawned_particles to particles ignoring particles with mass=0
    U.merge_particles_if( particle_array_name, "spawned_particles", "mass" );

    timers.get("ParticleUpdate_star_formation").stop();
  }

private:
  ForeachCell& foreach_cell;
  ForeachParticle foreach_particle;
  Timers& timers;
  Policy_Params policy_params;
  bool cosmology;
  std::string particle_array_name;

  real_t rho_threshold_physical;
  real_t Z_over_Zsun;
  real_t epsilon_star;
  std::vector<std::string> passive_scalars_names;
  real_t vol_min;
  int seed;
  real_t P_over_rho_threshold_physical;
  real_t rho_m;
  uint64_t random_stream;

};

} // namespace dyablo

FACTORY_REGISTER( dyablo::ParticleUpdateFactory,
                  dyablo::ParticleUpdate_star_formation,
                  "ParticleUpdate_star_formation")


