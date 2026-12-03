#include "hyperbolic/policy/HyperbolicPolicy_Hydro.h"

#include "hyperbolic/scheme/Hyperbolic_euler_dual_energy.h"

namespace dyablo{

class HydroUpdate_euler_dual_energy
  : public Hyperbolic_euler_dual_energy<HyperbolicPolicy_Hydro>
{
public:
  using Hyperbolic_euler_dual_energy<HyperbolicPolicy_Hydro>::Hyperbolic_euler_dual_energy;
};

} //namespace dyablo

FACTORY_REGISTER( dyablo::HyperbolicUpdateFactory,
                  dyablo::HydroUpdate_euler_dual_energy,
                  "HydroUpdate_euler_dual_energy")
