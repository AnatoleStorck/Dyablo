#include "refine_condition/RefineCondition_helper.h"

#include "particles/ForeachParticle.h"
#include "user_data/ParticleAccessor.h"
#include "utils/units/Units.h"

namespace dyablo {

namespace {


} // anonymous namespace

/**
 * @brief Keeps the octant holding each growing sink (m_acc < m_target) at level_max.
 *
 * Every other octant is marked COARSEN, so that it doesn't prevent coarsening once merged
 *
 *  ** Use as [amr]
 *            markers_kernel=<other conditions>,RefineCondition_sink **
 */
class RefineCondition_sink : public RefineCondition
{
public:
  RefineCondition_sink( ConfigMap& configMap,
                        ForeachCell& foreach_cell,
                        Timers& timers )
  : foreach_cell(foreach_cell),
    foreach_particle(foreach_cell.get_amr_mesh(), configMap),
    array_name( configMap.getValue<std::string>("sink", "array_name", "sinks") ),
    m_target_physical( configMap.getValue_in_code_unit<Units::Mass>("sink", "m_target") )
  {}

  void mark_cells( UserData& U, ScalarSimulationData& scalar_data )
  {
    AMRmesh& pmesh = foreach_cell.get_amr_mesh();

    // Always set markers for every octant
    Kokkos::View<int*> markers( "RefineCondition_sink::markers", pmesh.getNumOctants() );
    Kokkos::deep_copy( markers, (int)COARSEN );

    if( U.has_ParticleArray( array_name ) && U.getParticleArray( array_name ).getNumParticles() > 0 )
    {
      const real_t aexp = scalar_data.hasValue<real_t>("aexp") ? scalar_data.get<real_t>("aexp") : 1;
      const real_t m_target = Units::physical_to_supercomoving<Units::Mass>( m_target_physical, aexp );

      ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

      enum VarIndex_particle{ IM_ACC };
      auto Ppos = U.getParticleArray( array_name );
      auto Pdata = U.getParticleAccessor( array_name, { {"m_acc", IM_ACC} } );

      foreach_particle.foreach_particle( "RefineCondition_sink", Ppos,
        KOKKOS_LAMBDA( const ForeachParticle::ParticleIndex& iPart )
      {
        if( !(Pdata.at(iPart, IM_ACC) < ( 1 - 1e-6 ) * m_target) )
          return;
        const ForeachCell::CellIndex iCell = cells.getCellFromPos( { Ppos.pos(iPart, IX), Ppos.pos(iPart, IY), Ppos.pos(iPart, IZ) } );
        DYABLO_ASSERT_KOKKOS_DEBUG( !iCell.iOct().isGhost, "Sinks must be distributed to the rank owning their octant" );
        markers( iCell.iOct().iOct ) = REFINE;
      });
    }

    // REFINE becomes NOCHANGE at level_max
    RefineCondition_utils::set_markers( pmesh, markers );
  }

private:
  ForeachCell& foreach_cell;
  ForeachParticle foreach_particle;
  std::string array_name;
  real_t m_target_physical;
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::RefineConditionFactory, dyablo::RefineCondition_sink, "RefineCondition_sink" );
