#include "ParticleUpdate_base.h"
#include "utils/units/Units.h"
#include "ForeachParticle.h"
#include "user_data/ParticleAccessor.h"
#include "states/State_hydro.h"

#include <Kokkos_Core.hpp>

namespace dyablo {

class ParticleUpdate_feedback : public ParticleUpdate {
public:
  using pos_t = Kokkos::Array<real_t, 3>;

  ParticleUpdate_feedback(
    ConfigMap& configMap,
    ForeachCell& foreach_cell,
    Timers& timers)
  : foreach_cell    ( foreach_cell ),
    foreach_particle( foreach_cell.get_amr_mesh(), configMap ),
    timers          ( timers ),
    particle_array_name(configMap.getValue<std::string>("particles", "current_array_name")),
    eta_SNII        ( configMap.getValue<real_t>("star_feedback:" + particle_array_name, "eta_SNII", 0.1) ),
    yield_SNII      ( configMap.getValue<real_t>("star_feedback:" + particle_array_name, "yield_SNII", 0.1) ),
    E_SNII_physical ( configMap.getValue_in_code_unit<Units::Energy>("star_feedback:" + particle_array_name, "E_SNII", "1e51 erg") ),
    M_SNII_physical ( configMap.getValue_in_code_unit<Units::Mass>  ("star_feedback:" + particle_array_name, "M_SNII", "10 Msun") ),
    t_SNII_physical ( configMap.getValue_in_code_unit<Units::Time>  ("star_feedback:" + particle_array_name, "t_SNII", "10 Myr") ),
    cosmology       ( configMap.getValue<bool>("cosmology", "active", false) )
  {
  }

  ~ParticleUpdate_feedback() {}

  void update(UserData& U, ScalarSimulationData& scalar_data)
  {

    const real_t t = cosmology ? scalar_data.get<real_t>("time_physical") : scalar_data.get<real_t>("time");
    const real_t dt = scalar_data.get<real_t>("dt");

    enum VarIndex {
      IRho, IE_tot, IRho_vx, IRho_vy, IRho_vz, IRho_Z, IE_int,
    };
    enum VarIndex_particle {
      IMASS, IVX, IVY, IVZ, IBIRTH, IMETAL
    };

    timers.get("ParticleUpdate_feedback").start();

    std::vector<UserData::FieldAccessor_FieldInfo>
      Uin_infos = {{"rho", IRho},    {"e_tot", IE_tot},    {"rho_vx", IRho_vx},    {"rho_vy", IRho_vy},    {"rho_vz", IRho_vz}};
    std::vector<UserData::ParticleAccessor_AttributeInfo>
      pinfos = {{"mass", IMASS}, {"vx", IVX}, {"vy", IVY}, {"vz", IVZ}, {"birth_time", IBIRTH}};

    bool has_metallicity = U.has_field("metallicity");
    if (has_metallicity) {
      Uin_infos.push_back( {"metallicity", IRho_Z} );
      pinfos.push_back( {"metallicity", IMETAL} );
    }

    // Dual-energy internal energy, if present
    const bool has_e_int = U.has_field("e_int");
    if (has_e_int)
      Uin_infos.push_back( {"e_int", IE_int} );

    // Get accessors
    auto Ppos = U.getParticleArray( particle_array_name );
    auto Pdata = U.getParticleAccessor( particle_array_name, pinfos );
    auto Uin = U.getAccessor( Uin_infos );

    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

    real_t aexp = scalar_data.get<real_t>("aexp");

    // Gather SN feedback parameters
    const real_t eta_SNII = this->eta_SNII;
    const real_t yield_SNII = this->yield_SNII;
    const real_t E_SNII = Units::physical_to_supercomoving<Units::Energy>(E_SNII_physical, aexp);
    const real_t M_SNII = Units::physical_to_supercomoving<Units::Mass>(M_SNII_physical, aexp);
    const real_t E_per_M_SNII = E_SNII / M_SNII;
    const real_t t_SNII_physical = this->t_SNII_physical;
    const real_t dt_physical = Units::supercomoving_to_physical<Units::Time>(dt, aexp);

    foreach_particle.foreach_particle( "particles_update_feedback", Ppos,
      KOKKOS_LAMBDA( const ForeachParticle::ParticleIndex& iPart )
    {
      // Age of the particle
      real_t age_physical = t - Pdata.at(iPart, IBIRTH);

      // If the SN will explode in this time step
      if ((age_physical < t_SNII_physical) & ((age_physical + dt_physical) > t_SNII_physical)) {
        pos_t part_pos = {Ppos.pos(iPart, IX), Ppos.pos(iPart, IY), Ppos.pos(iPart, IZ)};
        pos_t part_vel = {Pdata.at(iPart, IVX), Pdata.at(iPart, IVY), Pdata.at(iPart, IVZ)};

        ForeachCell::CellIndex iCell = cells.getCellFromPos( part_pos );

        pos_t cell_size = cells.getCellSize( iCell );
        real_t cell_volume = cell_size[IX] * cell_size[IY] * cell_size[IZ];

        // Compute ejecta mass, thermal energy + kinetic energy
        real_t Mstar = Pdata.at(iPart, IMASS);
        real_t Mloss = Mstar * eta_SNII;
        real_t rho_loss = Mloss / cell_volume;

        real_t ethermal = E_per_M_SNII * rho_loss;
        real_t ekin = 0.5 * rho_loss * (
          SQR(part_vel[IX]) + SQR(part_vel[IY]) + SQR(part_vel[IZ])
        );

        // Atomic are mandatory since multiple particles can explode in the same cell
        Kokkos::atomic_add(&Uin.at(iCell, IRho), rho_loss);
        Kokkos::atomic_add(&Uin.at(iCell, IE_tot), ethermal + ekin);
        if (has_e_int)
          Kokkos::atomic_add(&Uin.at(iCell, IE_int), ethermal);
        Kokkos::atomic_add(&Uin.at(iCell, IRho_vx), rho_loss * part_vel[IX]);
        Kokkos::atomic_add(&Uin.at(iCell, IRho_vy), rho_loss * part_vel[IY]);
        Kokkos::atomic_add(&Uin.at(iCell, IRho_vz), rho_loss * part_vel[IZ]);
        if (has_metallicity) {
          real_t Z_loss = yield_SNII + (1 - yield_SNII) * Pdata.at(iPart, IMETAL);
          Kokkos::atomic_add(&Uin.at(iCell, IRho_Z), rho_loss * Z_loss);
        }

        // Update particle properties
        Pdata.at(iPart, IMASS) -= Mloss;
      }
    });

    timers.get("ParticleUpdate_feedback").stop();
  }

private:
  ForeachCell& foreach_cell;
  ForeachParticle foreach_particle;
  Timers& timers;
  std::string particle_array_name;

  real_t eta_SNII;
  real_t yield_SNII;
  real_t E_SNII_physical;
  real_t M_SNII_physical;
  real_t t_SNII_physical;

  bool cosmology;
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::ParticleUpdateFactory,
                  dyablo::ParticleUpdate_feedback,
                  "ParticleUpdate_feedback")
