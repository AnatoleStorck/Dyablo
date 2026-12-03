#include "refine_condition/RefineCondition_helper.h"
#include "refine_condition/RefineCondition.h" // RefineConditionFactory::init() specialization (needed to instanciate sub-conditions)

#include "foreach_cell/ForeachCell.h"

namespace dyablo {

/**
 * @brief Combines several refine conditions into a single one.
 *
 * Each sub-condition is run in turn and its per-octant markers are merged with
 * an "OR for refinement" rule. 
 * 
 * An octant is refined if *any* sub-condition asks
 * for refinement, and only coarsened when *all* sub-conditions agree to coarsen.
 * This is achieved by taking the element-wise maximum of the markers produced by
 * each condition (REFINE=1 > NOCHANGE=0 > COARSEN=-1).
 *
 */
class RefineCondition_multiple : public RefineCondition
{
public:
  RefineCondition_multiple( ConfigMap& configMap,
                            ForeachCell& foreach_cell,
                            Timers& timers )
    : foreach_cell(foreach_cell)
  {
    std::vector<std::string> condition_ids =
      configMap.getValue<std::vector<std::string>>("amr", "markers_kernel",
        {"RefineCondition_second_derivative_error"});

    for( const std::string& condition_id : condition_ids )
    {
      DYABLO_ASSERT_HOST_RELEASE( condition_id != "RefineCondition_multiple",
        "RefineCondition_multiple cannot list itself in amr/markers_kernel" );
      auto [id_base, configMap_copy] = dyablo::getPluginIdAndConfigMap(condition_id, configMap);
      std::unique_ptr<RefineCondition> condition = RefineConditionFactory::make_instance( condition_id,
        configMap_copy,
        foreach_cell,
        timers
      );
      DYABLO_ASSERT_HOST_RELEASE( condition != nullptr,
        "'none' is not allowed in amr/markers_kernel" );

      if( condition->is_refinement_mask() )
        masks.push_back( std::move(condition) );
      else
        conditions.push_back( std::move(condition) );
    }

    DYABLO_ASSERT_HOST_RELEASE( !conditions.empty(),
      "amr/markers_kernel must contain at least one non-mask refine condition "
      "(mask conditions such as RefineCondition_passive_scalar only veto refinement)" );
  }

  void mark_cells( UserData& U, ScalarSimulationData& scalar_data ) override
  {
    AMRmesh& pmesh = foreach_cell.get_amr_mesh();
    uint32_t nbOcts = pmesh.getNumOctants();

    // Each condition writes its markers into the mesh ; read them back and merge.
    // The first condition initializes the merged markers.
    conditions[0]->mark_cells( U, scalar_data );
    Kokkos::View<int*> combined_markers = pmesh.getMarkers();

    for( size_t i=1; i<conditions.size(); i++ )
    {
      conditions[i]->mark_cells( U, scalar_data );
      Kokkos::View<int*> markers = pmesh.getMarkers();

      Kokkos::parallel_for( "RefineCondition_multiple::merge", nbOcts,
        KOKKOS_LAMBDA( uint32_t iOct )
      {
        combined_markers(iOct) = Kokkos::max( combined_markers(iOct), markers(iOct) );
      });
    }

    RefineCondition_utils::set_markers( pmesh, combined_markers );

    // Mask pass
    for( auto& mask : masks )
      mask->mark_cells( U, scalar_data );
  }

private:
  ForeachCell& foreach_cell;
  std::vector<std::unique_ptr<RefineCondition>> conditions; ///< Non-mask conditions, merged with max()
  std::vector<std::unique_ptr<RefineCondition>> masks;      ///< Mask conditions, applied after the merge
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::RefineConditionFactory, dyablo::RefineCondition_multiple, "RefineCondition_multiple" );
