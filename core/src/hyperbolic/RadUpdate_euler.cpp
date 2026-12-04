#include "hyperbolic/policy/HyperbolicPolicy_Rad.h"

#include "hyperbolic/scheme/Hyperbolic_euler.h"

namespace dyablo{

class RadUpdate_euler 
  : public Hyperbolic_euler<HyperbolicPolicy_Rad>
{
  using Policy = HyperbolicPolicy_Rad;
  using Base = Hyperbolic_euler<HyperbolicPolicy_Rad>;

public:
  RadUpdate_euler(
          ConfigMap& configMap,
          ForeachCell& foreach_cell,
          Timers& timers) 
  : Base(configMap, foreach_cell, timers),
    group_name( configMap.getValue<std::string>("rad", "group_name", "rad") )
  {
    DYABLO_ASSERT_HOST_RELEASE( !group_name.empty(), "group_name cannot be empty for RadUpdate_euler" );
  }

  void update( UserData& U, ScalarSimulationData& scalar_data ) override
  {
    const std::string suffix = (group_name == "rad" ? "" : "_" + group_name);

    // We rename the radiation fields to that the solver
    // doesn't need to know about groups and can operate on the standard
    // "e_rad", "fx_rad", ... variables. This also allows to reuse the
    // same solver for different groups.
    // NOTE: we assume here that "e_rad" doesn't exist if we
    //       have multiple groups!
    if (!suffix.empty()) {
      // Rename variables for the current group so the solver operates on the correct group data
      U.move_field("e_rad", "e_rad" + suffix);
      U.move_field("fx_rad", "fx_rad" + suffix);
      U.move_field("fy_rad", "fy_rad" + suffix);
      U.move_field("fz_rad", "fz_rad" + suffix);

      U.move_field("e_rad_next", "e_rad" + suffix + "_next");
      U.move_field("fx_rad_next", "fx_rad" + suffix + "_next");
      U.move_field("fy_rad_next", "fy_rad" + suffix + "_next");
      U.move_field("fz_rad_next", "fz_rad" + suffix + "_next");
    }

    Base::update(U, scalar_data);

    if (!suffix.empty()) {
      // Rename back for consistency with the next group iteration
      U.move_field("e_rad" + suffix, "e_rad");
      U.move_field("fx_rad" + suffix, "fx_rad");
      U.move_field("fy_rad" + suffix, "fy_rad");
      U.move_field("fz_rad" + suffix, "fz_rad");

      U.move_field("e_rad" + suffix + "_next", "e_rad_next");
      U.move_field("fx_rad" + suffix + "_next", "fx_rad_next");
      U.move_field("fy_rad" + suffix + "_next", "fy_rad_next");
      U.move_field("fz_rad" + suffix + "_next", "fz_rad_next");
    }
  }
private:
  std::string group_name;
};

} //namespace dyablo

FACTORY_REGISTER( dyablo::HyperbolicUpdateFactory, 
                  dyablo::RadUpdate_euler, 
                  "RadUpdate_euler_M1")