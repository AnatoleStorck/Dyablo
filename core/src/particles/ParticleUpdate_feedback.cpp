#include "ParticleUpdate_base.h"
#include "utils/units/Units.h"
#include "ForeachParticle.h"
#include "user_data/ParticleAccessor.h"
#include "states/State_hydro.h"
#include "mpi/GhostCommunicator.h"
#include "passive_scalars/passive_scalar_type.h"

#include <Kokkos_Core.hpp>

#include "utils/misc/CellRandom.h"

namespace timedelay_SNII {

  // Raiteri et al. (1996)
  KOKKOS_INLINE_FUNCTION
  real_t raiteri_ms_mass( real_t t, real_t Z ) {

    // clip metallicity
    real_t Z_eff;
    if (Z < 7e-5)       Z_eff = 7e-5;
    else if (Z > 3e-2)  Z_eff = 3e-2;
    else                Z_eff = Z;

    real_t log_Z  = Kokkos::log10(Z_eff);
    real_t log_Z2 = log_Z * log_Z;
    real_t a0 =  10.13 + 0.07547 * log_Z - 0.008084 * log_Z2;
    real_t a1 = -4.424 - 0.7939  * log_Z - 0.1187   * log_Z2;
    real_t a2 =  1.262 + 0.3385  * log_Z + 0.05417  * log_Z2;

    real_t c = a0 - Kokkos::log10(t);
    real_t b = a1;
    real_t a = a2;

    real_t discriminant = b*b - 4*a*c;

    real_t mass;
    if (discriminant > 0) {
      real_t log_mass = (-b - Kokkos::sqrt(discriminant)) / (2*a);
      mass = Kokkos::pow(10, log_mass);
    }
    else {
      mass = 120.0;
    }
    return mass;
  }

  // Kroupa (2001), 0.1-100 Msun
  KOKKOS_INLINE_FUNCTION
  real_t kroupa_imf( real_t m1, real_t m2) {
    real_t A = 0.2244557;
    real_t ind = -2.3;
    return (-A/(ind + 1)) * ( Kokkos::pow(m2, ind+1) - Kokkos::pow(m1, ind+1) );
  }
}



namespace dyablo {

class ParticleUpdate_feedback : public ParticleUpdate {
public:
  using pos_t = Kokkos::Array<real_t, 3>;

  ParticleUpdate_feedback(
    ConfigMap& configMap,
    ForeachCell& foreach_cell,
    Timers& timers)
  : foreach_cell          ( foreach_cell ),
    foreach_particle      ( foreach_cell.get_amr_mesh(), configMap ),
    timers                ( timers ),
    particle_array_name   ( configMap.getValue<std::string>("star_feedback", "array_name") ),
    E_SNII_physical       ( configMap.getValue_in_code_unit<Units::Energy>("star_feedback", "E_SNII", "1e51 erg") ),
    cosmology             ( configMap.getValue<bool>("cosmology", "active", false) ),
    passive_scalars_names ( configMap.getValue<std::vector<std::string>>("run", "passive_scalars_names", {}) ),
    feedback_radius       ( configMap.getValue<int>("star_feedback", "feedback_radius", 0) ),
    hydro_update          ( configMap.getValue<std::string>("hydro", "update") )
  {
    // The injection stencil can't be larger than the AMR block size
    const Kokkos::Array<uint32_t, 3> block_size = foreach_cell.blockSize();
    uint32_t block_size_min = std::min( block_size[IX], block_size[IY] );
    if( foreach_cell.getDim() == 3 )
      block_size_min = std::min( block_size_min, block_size[IZ] );

    DYABLO_ASSERT_HOST_RELEASE( feedback_radius >= 0
                             && (uint32_t)feedback_radius <= block_size_min,
      "star_feedback/feedback_radius (" << feedback_radius << ") must be between 0 and "
      "the AMR block size (" << block_size_min << ")" );

    // Depth of the ghost cells the sphere can reach
    ghost_count = std::max( std::min( 2*(uint32_t)feedback_radius, block_size_min ), 1u );
  }

  ~ParticleUpdate_feedback() {}

  void update(UserData& U, ScalarSimulationData& scalar_data)
  {

    const real_t t = cosmology ? scalar_data.get<real_t>("time_physical") : scalar_data.get<real_t>("time");
    const real_t dt = scalar_data.get<real_t>("dt");

    const real_t t_phys_yr = (t * Units::code_units().getUnit<Units::Time>()).convert_to(Units::yr());

    real_t aexp = scalar_data.get<real_t>("aexp");

    const auto code_time = Units::code_units().getUnit<Units::Time>();
    const auto code_mass = Units::code_units().getUnit<Units::Mass>();

    real_t dt_phys_yr = Units::supercomoving_to_physical<Units::Time>(
      (dt * code_time).convert_to(Units::yr()),
      aexp
    );

    enum VarIndex {
      IRho, IE_tot, IE_int, IRho_vx, IRho_vy, IRho_vz,
    };
    enum VarIndex_particle {
      IMASS, IBIRTHMASS, IVX, IVY, IVZ, IBIRTH, IMETAL
    };

    timers.get("ParticleUpdate_feedback").start();

    if( !U.has_ParticleArray( particle_array_name ) ) {
      timers.get("ParticleUpdate_feedback").stop();
      return;
    }

    // See if dual energy is enabled (does hydro update include "dual_energy"?)
    const bool use_e_int = (hydro_update.find("dual_energy") != std::string::npos);
    std::vector<UserData::FieldAccessor_FieldInfo>
      Uin_infos = {{"rho", IRho}, {"e_tot", IE_tot}, {"rho_vx", IRho_vx}, {"rho_vy", IRho_vy}, {"rho_vz", IRho_vz}};
    if (use_e_int)
      Uin_infos.push_back( {"e_int", IE_int} );

    // "feedback_d<field>" scratch fields to accumulate the deposits in the ghost cells.
    // TODO: This communication will probably need to be optimized once the passive scalars
    // can't simply be scaled with the density due to enrichment.
    std::vector<UserData::FieldAccessor_FieldInfo> Udep_infos;
    std::set<std::string> Udep_names;
    for( const auto& info : Uin_infos )
    {
      Udep_infos.push_back( {"feedback_d" + info.name, info.id} );
      Udep_names.insert( "feedback_d" + info.name );
    }
    U.new_fields( Udep_names );
    std::vector<UserData::ParticleAccessor_AttributeInfo>
      pinfos = {{"mass", IMASS}, {"birth_mass", IBIRTHMASS}, {"vx", IVX}, {"vy", IVY}, {"vz", IVZ}, {"birth_time", IBIRTH}, {"metallicity", IMETAL}};

    // passive scalars need to be scaled with the gas density
    std::set<std::string> scaled_names( passive_scalars_names.begin(), passive_scalars_names.end() );
    if( U.has_field<passive_scalar_t>("metallicity") )
      scaled_names.insert( "metallicity" );
    std::vector<UserData::FieldAccessor_FieldInfo> scaled_fields;
    for (const std::string& name : scaled_names)
      scaled_fields.push_back( {name, (int)scaled_fields.size()} );
    UserData::FieldAccessor_impl<DYNAMIC_FIELD_COUNT, passive_scalar_t> Uin_scaled;
    if (!scaled_fields.empty())
      Uin_scaled = U.getAccessor<passive_scalar_t, DYNAMIC_FIELD_COUNT>( scaled_fields );

    // Get accessors
    auto Ppos = U.getParticleArray( particle_array_name );
    auto Pdata = U.getParticleAccessor( particle_array_name, pinfos );
    auto Uin = U.getAccessor( Uin_infos );
    auto Udep = U.getAccessor( Udep_infos );

    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();


    // Gather SN feedback parameters
    const real_t E_SNII = Units::physical_to_supercomoving<Units::Energy>(E_SNII_physical, aexp);

    Kokkos::View<int> N_supernovae_view("N_supernovae");
    Kokkos::deep_copy(N_supernovae_view, 0);

    const int ndim = foreach_cell.getDim();
    const int R    = feedback_radius;
    const int R_k  = (ndim == 3) ? R : 0;

    // UID of the plugin to seed the RNG with iteration
    const uint64_t plugin_uid = (
      (
        rand::hash("ParticleUpdate_star_feedback") ^
        rand::hash(particle_array_name)
      ) + 
      uint64_t(scalar_data.get<int>("iter"))
    );

    foreach_particle.foreach_particle( "particles_update_feedback", Ppos,
      KOKKOS_LAMBDA( const ForeachParticle::ParticleIndex& iPart )
    {
      real_t part_birth_time_phys_yr = (Pdata.at(iPart, IBIRTH) * code_time).convert_to(Units::yr());
      real_t part_age_phys_yr = t_phys_yr - part_birth_time_phys_yr;
      if (part_age_phys_yr <= 0) // decide whether this is actually needed
        return;

      // get mass of stars that leave MS in current time step based on
      // Raiteri et al. 1996 and assuming a Salpeter IMF.
      // Check if M1-M2 mass range is within CCSN progenitor mass range (8-40 solar masses)
      real_t particle_metallicity = Pdata.at(iPart, IMETAL);

      // get upper and lower mass limits of stars that die in current timestep based on Raiteri et al. (1996)
      real_t M1 = timedelay_SNII::raiteri_ms_mass(part_age_phys_yr, particle_metallicity);
      real_t M2 = timedelay_SNII::raiteri_ms_mass(part_age_phys_yr + dt_phys_yr, particle_metallicity);

      // If the entire mass range is outside the SNII progenitor mass range, skip
      if (M1 < 8.0 || M2 > 40.0) return;
      M1 = std::min(M1, 40.0);
      M2 = std::max(M2, 8.0);

      real_t part_birth_mass_phys_Msun = Units::supercomoving_to_physical<Units::Mass>(
        (Pdata.at(iPart, IBIRTHMASS) * code_mass).convert_to(Units::solar_mass()),
        aexp
      );
                                                              // Note:    upper  lower
      real_t num = part_birth_mass_phys_Msun * timedelay_SNII::kroupa_imf(M1,    M2);
      real_t num_residual = num - int(num);
      num = int(num);

      // get random number between 0 and 1
      rand::CellRandom rand_gen(plugin_uid, iPart);
      real_t rand_num = rand_gen.drand();

      if (rand_num < num_residual)
        num = num + 1;

      // If we have a SNII explosion
      if ( num > 0 ) {

        real_t meanmass = Units::physical_to_supercomoving<Units::Mass>(
          (0.5 * (M1 + M2) * Units::solar_mass()).convert_to(code_mass),
          aexp
        );
        real_t Mloss = num * meanmass;

        pos_t part_pos = {Ppos.pos(iPart, IX),  Ppos.pos(iPart, IY),  Ppos.pos(iPart, IZ)};
        pos_t part_vel = {Pdata.at(iPart, IVX), Pdata.at(iPart, IVY), Pdata.at(iPart, IVZ)};

        ForeachCell::CellIndex iCell = cells.getCellFromPos( part_pos );

        ForeachCell::SearchMode_neighbor search_neighbor(
          cells.getLightOctree(), ForeachCell::SearchMode_neighbor::CLOSEST );

        // The deposit below is uniform in density
        auto foreach_target_cell = [&]( auto&& apply )
        {
          for( int dk = -R_k ; dk <= R_k ; dk++ )
          for( int dj = -R   ; dj <= R   ; dj++ )
          for( int di = -R   ; di <= R   ; di++ )
          {
            if( di*di + dj*dj + dk*dk > R*R ) continue;

            ForeachCell::CellIndex iCell_n = iCell.getNeighbor(
              { (int16_t)di, (int16_t)dj, (int16_t)dk }, search_neighbor 
            );

            // If outside domain, skip the slot
            if( !iCell_n.is_valid() ) continue;

            if( iCell_n.level_diff() >= 0 )
              apply( iCell_n, 1.0 );
            else
            { // Neighbor is finer
              const int sub_k_count = (ndim == 3) ? 2 : 1;
              const real_t w = 1.0 / ( 2 * 2 * sub_k_count );
              for( int16_t sk = 0 ; sk < sub_k_count ; sk++ )
              for( int16_t sj = 0 ; sj < 2           ; sj++ )
              for( int16_t si = 0 ; si < 2           ; si++ )
              {
                ForeachCell::CellIndex iCell_s = iCell_n.getNeighbor( {si,sj,sk}, search_neighbor );
                if( !iCell_s.is_valid() ) continue;
                apply( iCell_s, w );
              }
            }
          }
        };

        // Normlize by how much of the sphere lands in valid cells
        real_t weight_tot = 0;
        foreach_target_cell( [&]( const ForeachCell::CellIndex&, real_t w ) { weight_tot += w; } );
        if( weight_tot <= 0 ) return;

        const real_t Mloss_per_weight = Mloss / weight_tot;
        const real_t E_per_weight     = E_SNII * num / weight_tot;

        // Per-volume deposits in the cells of the sphere (incl. ghosts)
        foreach_target_cell( [&]( const ForeachCell::CellIndex& iCell_n, real_t w )
        {
          pos_t cell_size = cells.getCellSize( iCell_n );
          real_t inv_cell_volume = w / ( cell_size[IX] * cell_size[IY] * cell_size[IZ] );

          real_t rho_loss = Mloss_per_weight * inv_cell_volume;

          real_t ethermal = E_per_weight * inv_cell_volume;
          real_t ekin = 0.5 * rho_loss * (
            SQR(part_vel[IX]) + SQR(part_vel[IY]) + SQR(part_vel[IZ])
          );

          // Atomics since multiple particles can explode in the same cell
          Kokkos::atomic_add(&Udep.at(iCell_n, IRho), rho_loss);
          Kokkos::atomic_add(&Udep.at(iCell_n, IE_tot), ethermal + ekin);
          if (use_e_int)
            Kokkos::atomic_add(&Udep.at(iCell_n, IE_int), ethermal);
          Kokkos::atomic_add(&Udep.at(iCell_n, IRho_vx), rho_loss * part_vel[IX]);
          Kokkos::atomic_add(&Udep.at(iCell_n, IRho_vy), rho_loss * part_vel[IY]);
          Kokkos::atomic_add(&Udep.at(iCell_n, IRho_vz), rho_loss * part_vel[IZ]);
        });

        // Update particle properties
        Pdata.at(iPart, IMASS) -= Mloss;

        Kokkos::atomic_add(&N_supernovae_view(), int(num));
      }
    });

    // Send the deposits made in ghost cells back to the rank owning them
    GhostCommunicator ghost_comm( foreach_cell.get_amr_mesh(), U.getShape(), ghost_count );
    ghost_comm.reduce_ghosts( Udep );

    // Add the deposits to the gas.
    // Lacking per-element SNII yields, the ejecta is assumed to carry the ambient
    // cell composition, so every intensive passive scalar scale with the gas density
    // (field_new = field_old * rho_new / rho_old)
    foreach_cell.foreach_cell( "feedback_apply_deposits", U.getShape(),
      CELL_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      const real_t rho_added = Udep.at(iCell, IRho);
      if (rho_added > 0) {
        const real_t rho_old = Uin.at(iCell, IRho);
        const real_t rho_new = rho_old + rho_added;
        Uin.at(iCell, IRho) = rho_new;
        Uin.at(iCell, IE_tot)  += Udep.at(iCell, IE_tot);
        if (use_e_int)
          Uin.at(iCell, IE_int) += Udep.at(iCell, IE_int);
        Uin.at(iCell, IRho_vx) += Udep.at(iCell, IRho_vx);
        Uin.at(iCell, IRho_vy) += Udep.at(iCell, IRho_vy);
        Uin.at(iCell, IRho_vz) += Udep.at(iCell, IRho_vz);

        const real_t factor = rho_new / rho_old;
        for (int ivar = 0; ivar < Uin_scaled.nbFields(); ++ivar)
          Uin_scaled.at_ivar(iCell, ivar) *= factor;
      }
    });

    for( const std::string& name : Udep_names )
      U.delete_field( name );

    int N_supernovae = 0;
    Kokkos::deep_copy(N_supernovae, N_supernovae_view);

    if (N_supernovae > 0)
      std::cout << "Feedback: " << N_supernovae << " supernovae exploded" << std::endl;

    timers.get("ParticleUpdate_feedback").stop();
  }

private:
  ForeachCell& foreach_cell;
  ForeachParticle foreach_particle;
  Timers& timers;
  std::string particle_array_name;
  real_t E_SNII_physical;
  bool cosmology;
  std::vector<std::string> passive_scalars_names;
  int feedback_radius;
  std::string hydro_update;
  uint32_t ghost_count;
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::ParticleUpdateFactory,
                  dyablo::ParticleUpdate_feedback,
                  "ParticleUpdate_feedback")
