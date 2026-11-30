#include "refine_condition/RefineCondition.h"

#include "particles/ForeachParticle.h"
#include "user_data/ParticleAccessor.h"
#include "utils/units/Units.h"

namespace dyablo {

namespace {


} // anonymous namespace

/**
 * @brief Keeps the octant holding each growing sink (m_acc < m_target) at level_max
 * (on top of another refinement condition.)
 * 
 * // TODO: this will probably be changed once I add my multiple refinement conditions framework
 *
 *  ** Use as [amr]
 *            markers_kernel=RefineCondition_sink **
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
    m_target_physical( configMap.getValue_in_code_unit<Units::Mass>("sink", "m_target") ),
    level_max( configMap.getValue<uint32_t>("amr", "level_max") )
  {
    const std::string base_id = configMap.getValue<std::string>("sink", "markers_kernel");
    DYABLO_ASSERT_HOST_RELEASE( base_id != "RefineCondition_sink",
      "sink/markers_kernel is the refinement condition RefineCondition_sink adds to : it can't be RefineCondition_sink" );
    base = RefineConditionFactory::make_instance( base_id, configMap, foreach_cell, timers );
    DYABLO_ASSERT_HOST_RELEASE( base, "sink/markers_kernel can't be none" );
  }

  void mark_cells( UserData& U, ScalarSimulationData& scalar_data )
  {
    base->mark_cells( U, scalar_data );

    if( !U.has_ParticleArray( array_name ) || U.getParticleArray( array_name ).getNumParticles() == 0 )
      return;

    const real_t aexp = scalar_data.hasValue<real_t>("aexp") ? scalar_data.get<real_t>("aexp") : 1;
    const real_t m_target = Units::physical_to_supercomoving<Units::Mass>( m_target_physical, aexp );
    const uint32_t level_max = this->level_max;

    AMRmesh& pmesh = foreach_cell.get_amr_mesh();
    Kokkos::View<int*> markers = pmesh.getMarkers();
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
      const int marker = ( cells.getLightOctree().getLevel( iCell.iOct() ) < level_max ) ? REFINE : NOCHANGE;
      Kokkos::atomic_max( &markers( iCell.iOct().iOct ), marker );
    });

    pmesh.setMarkers( markers );
  }

private:
  ForeachCell& foreach_cell;
  ForeachParticle foreach_particle;
  std::string array_name;
  real_t m_target_physical;
  uint32_t level_max;
  std::unique_ptr<RefineCondition> base;
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::RefineConditionFactory, dyablo::RefineCondition_sink, "RefineCondition_sink" );
