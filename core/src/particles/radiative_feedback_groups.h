#pragma once

#include "utils/config/ConfigMap.h"

namespace dyablo {

/**
 * Names of the photon density fields, one per radiation group, in the order of rad/update.
 * Same naming as in DyabloTimeLoop : each updater's rad/group_name, read from its [rad:<uid>] section
 * (falling back to [rad]). "e_rad" when group_name is "rad" (the default), "e_rad_<group_name>" otherwise.
 **/
inline std::vector<std::string> get_e_rad_fields( ConfigMap& configMap )
{
  std::vector<std::string> fields;
  for( const std::string& id : configMap.getValue<std::vector<std::string>>("rad", "update", {}) )
  {
    size_t pos = id.find(':');
    std::string uid = (pos == std::string::npos) ? "" : id.substr(pos+1);
    std::string group_name = configMap.with_uid(uid).getValue<std::string>("rad", "group_name", "rad");
    fields.push_back( group_name == "rad" ? "e_rad" : "e_rad_" + group_name );
  }
  return fields;
}

} // namespace dyablo
