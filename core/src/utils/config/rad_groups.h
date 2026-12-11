#pragma once

#include "utils/config/ConfigMap.h"
#include "utils/units/UnitParser.hpp"
#include "utils/misc/Dyablo_assert.h"

#include <algorithm>

namespace dyablo {

/**
 * uid of each radiation updater in rad/update, in order ("" when the id has no `:<uid>`).
 **/
inline std::vector<std::string> get_rad_uids( ConfigMap& configMap )
{
  std::vector<std::string> uids;
  for( const std::string& id : configMap.getValue<std::vector<std::string>>("rad", "update", {}) )
  {
    size_t pos = id.find(':');
    uids.push_back( (pos == std::string::npos) ? "" : id.substr(pos+1) );
  }
  return uids;
}

/**
 * Names of the photon density fields, one per radiation group, in the order of rad/update.
 **/
inline std::vector<std::string> get_e_rad_fields( ConfigMap& configMap )
{
  std::vector<std::string> fields;
  for( const std::string& uid : get_rad_uids(configMap) )
  {
    std::string group_name = configMap.with_uid(uid).getValue<std::string>("rad", "group_name", "rad");
    fields.push_back( group_name == "rad" ? "e_rad" : "e_rad_" + group_name );
  }
  return fields;
}

/**
 * Energy range of each radiation group in eV, as {lower bounds, upper bounds}, in the order of rad/update.
 * written `<lo>-<hi> <unit>` (e.g. `13.6-24.6 eV`). The unit applies to both bounds.
 **/
inline std::pair<std::vector<real_t>, std::vector<real_t>> get_rad_energy_ranges_eV( ConfigMap& configMap )
{
  std::vector<real_t> lo_eV, hi_eV;
  for( const std::string& uid : get_rad_uids(configMap) )
  {
    std::string range = configMap.with_uid(uid).getValue<std::string>("rad", "energy_range");

    // TODO: The delimiter could be a comma instead of a dash.
    // Problem with dash is you can't use "1e-1-1e2 eV" for example
    size_t dash = range.find('-');
    DYABLO_ASSERT_HOST_RELEASE(dash != std::string::npos,
      "rad/energy_range must be `<lo>-<hi> <unit>`, got `" << range << "`");
    // Apply the unit to the lower bound too
    std::string hi = range.substr(dash + 1);
    size_t hi_number_len = 0;
    std::stod(hi, &hi_number_len);
    std::string unit = hi.substr(hi_number_len);
    lo_eV.push_back( Units::parse_unit<Units::Energy>(range.substr(0, dash) + unit).convert_to(Units::eV()) );
    hi_eV.push_back( Units::parse_unit<Units::Energy>(hi).convert_to(Units::eV()) );
  }
  return {lo_eV, hi_eV};
}

constexpr real_t HC_EV_A = (Units::HPLANCK() * Units::SPEEDOFLIGHT()).convert_to(Units::eV() * Units::angstrom());

/**
 * Integrate a spectrum over each radiation group's (g) energy range -> [lo_eV[g], hi_eV[g]].
 *
 * The spectrum (spec) is sampled at the increasing points x.
 *
 * !! spec is per unit x !!
 *    --> pass a photon spectrum (e.g. photons/s/Å) to get photon rates (e.g. photons/s).
 **/
inline std::vector<real_t> integrate_spectrum_over_rad_groups(
  const std::vector<real_t>& x, const std::vector<real_t>& spec, bool x_is_wavelength,
  const std::vector<real_t>& lo_eV, const std::vector<real_t>& hi_eV )
{
  const size_t n = spec.size();
  DYABLO_ASSERT_HOST_RELEASE(n >= 2 && x.size() == n,
    "integrate_spectrum_over_rad_groups: need at least 2 samples and one x per sample");

  // integral of spec from x[0] to x[i]
  std::vector<real_t> cumul(n, 0.0);
  for( size_t i = 1; i < n; ++i )
  {
    DYABLO_ASSERT_HOST_RELEASE(x[i] > x[i-1], "integrate_spectrum_over_rad_groups: x must be increasing");
    cumul[i] = cumul[i-1] + 0.5 * (spec[i-1] + spec[i]) * (x[i] - x[i-1]);
  }

  // Integral from x[0] to xx  (clamped to [x[0], x[n-1]])
  auto integral_to = [&]( real_t xx )
  {
    xx = std::clamp( xx, x.front(), x.back() );
    // Interval [x[i], x[i+1]] holding xx
    size_t i = std::min( size_t(std::upper_bound(x.begin(), x.end(), xx) - x.begin()), n - 1 ) - 1;
    real_t d = xx - x[i];
    real_t f = d / (x[i+1] - x[i]);
    return cumul[i] + d * (spec[i] + 0.5 * f * (spec[i+1] - spec[i])); // trapezoid rule
  };

  std::vector<real_t> res( lo_eV.size() );
  for( size_t g = 0; g < res.size(); ++g )
  {
    // High energy -> short wavelength
    real_t a = x_is_wavelength ? HC_EV_A / hi_eV[g] : lo_eV[g];
    real_t b = x_is_wavelength ? HC_EV_A / lo_eV[g] : hi_eV[g];
    res[g] = integral_to(b) - integral_to(a);
  }
  return res;
}

/**
 * Same as above, for a spectrum sampled uniformly over [x_min, x_max].
 **/
inline std::vector<real_t> integrate_spectrum_over_rad_groups(
  const std::vector<real_t>& spec, real_t x_min, real_t x_max, bool x_is_wavelength,
  const std::vector<real_t>& lo_eV, const std::vector<real_t>& hi_eV )
{
  const size_t n = spec.size();
  DYABLO_ASSERT_HOST_RELEASE(n >= 2 && x_max > x_min,
    "integrate_spectrum_over_rad_groups: need at least 2 samples and x_max > x_min");
  std::vector<real_t> x( n );
  for( size_t i = 0; i < n; ++i )
    x[i] = x_min + i * (x_max - x_min) / (n - 1);
  return integrate_spectrum_over_rad_groups( x, spec, x_is_wavelength, lo_eV, hi_eV );
}

} // namespace dyablo
