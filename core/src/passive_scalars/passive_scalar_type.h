#pragma once

#include <Kokkos_Core.hpp>
#include <Kokkos_MathematicalFunctions.hpp>
#include <Kokkos_NumericTraits.hpp>

#include <set>
#include <string>
#include <vector>

#include "utils/config/ConfigMap.h"

namespace dyablo {

/// Type of all the passive scalars, which are created by the initial conditions (see get_passive_scalars())
using passive_scalar_t = float;

/// Fields that initial conditions must create as passive_scalar_t : run/passive_scalars_names, and the metallicity
/// (even if it is not listed, i.e. not advected)
inline std::set<std::string> get_passive_scalars( ConfigMap& configMap )
{
  const auto names = configMap.getValue<std::vector<std::string>>("run", "passive_scalars_names", {});
  std::set<std::string> passive_scalars( names.begin(), names.end() );
  passive_scalars.insert( "metallicity" );
  return passive_scalars;
}

/**
 * @brief Round x to the type of the passive scalars, without bias
 *
 * When a scalar changes by much less than its value during a timestep, rounding to the nearest float makes the same
 * error at every step : the errors add up, and changes under half the spacing between two floats are lost.
 * Here x is rounded up or down at random, with probabilities that preserve x on average, so the errors mostly cancel.
 *
 * @param u random number in (0,1), different for each scalar, cell and timestep (see rand::CellRandom)
 **/
KOKKOS_INLINE_FUNCTION
passive_scalar_t stochastic_round( double x, double u )
{
  const passive_scalar_t nearest = static_cast<passive_scalar_t>(x);
  const double error = x - nearest;
  constexpr passive_scalar_t inf = Kokkos::Experimental::infinity_v<passive_scalar_t>;
  const passive_scalar_t other = Kokkos::nextafter( nearest, error > 0 ? inf : -inf ); // x is between nearest and other
  const double spacing = static_cast<double>(other) - nearest;
  return u < error/spacing ? other : nearest;
}

} // namespace dyablo
