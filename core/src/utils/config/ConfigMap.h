#pragma once

#include <string>
#include <map>
#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <limits>
#include <algorithm>
#include <type_traits>
#include <cassert>
#include <list>
#include <ranges>

#include "utils/mpi/GlobalMpiSession.h"
#include "utils/config/inih/ini.h"
#include "utils/misc/Dyablo_assert.h"
#include "utils/units/UnitParser.hpp"
#include "named_enum.h"


namespace Impl{

/// Template wrapper class for partial specialization of convert_to
template< typename T >
struct convert_to_t
{
  static T convert( const std::string& str )
  {
    static_assert( !std::is_same<T, unsigned char>::value && !std::is_same<T, signed char>::value, 
                    "char is not be used as variable type in configMap because its output in an ascii file is confusing" );

    if constexpr ( std::is_same_v<T, std::string> )
    { // For string just return unmodified
      return str;
    }
    else if constexpr ( std::is_same_v<T, bool> )
    { // For bool : also parse 1/0, yes/no, true/false, on/off as bool
      if (!str.compare("1") or 
          !str.compare("yes") or 
          !str.compare("true") or
          !str.compare("on"))
        return true;
      else if (!str.compare("0") or 
          !str.compare("no") or 
          !str.compare("false") or
          !str.compare("off"))
        return false;
      else
        DYABLO_ASSERT_HOST_RELEASE( false, "Could not parse to boolean. Input : `" << str << "`" );
    }
    else if constexpr ( std::is_enum_v<T> )
    { // For enumerations : Parse numbers and names listed in named_enum<T> to enum type T 
      try { // Try parsing integer
        return static_cast<T>(convert_to_t<typename std::underlying_type<T>::type>::convert(str));
      } 
      catch(...) {} // Ignore and try other conversion
      
      try { // Try parsing named enum
        return named_enum<T>::from_string(str);
      } 
      catch(...) 
      {
        std::ostringstream sst;
        sst << "Could not parse enum. typeid : " << typeid(T).name() << ", Input : `" << str << "`";
        auto names = named_enum<T>::available_names();
        sst << "Possible values (" << names.size() << ") are :" << std::endl;
        for( const std::string& name : names )
        {
          sst << "- `" << name << "` -> " << named_enum<T>::from_string( name ) << std::endl; 
        }
        DYABLO_ASSERT_HOST_RELEASE( false, sst.str() );
      }
    }
    else if constexpr ( dyablo::Units::is_unit<T> )
    {
      return dyablo::Units::parse_unit<T>(str);
    }
    else
    {
      // Default : use std::ostringstream::operator<< to parse string. 
      // throws std::runtime_error if there is a parsing error (either << fails or stream contains too many tokens) 

      std::istringstream value_stream( str );
      T res;
      value_stream >> res;

      DYABLO_ASSERT_HOST_RELEASE( !value_stream.fail(), "Parse error. typeid : " << typeid(T).name() << ", Input : `" << str << "` -> " << res );
      DYABLO_ASSERT_HOST_RELEASE( value_stream.eof(), "Trailing junk on parse. typeid : " << typeid(T).name() << ", Input : `" << str << "` -> " << res );

      return res;
    }
  }
};

/// Specialization for std::vector with multiple tokens
template< typename T >
struct convert_to_t<std::vector<T>>
{
  static std::vector<T> convert(const std::string& str)
  {
    std::istringstream str_stream( str );

    std::vector<T> res;
    std::string token;
    while( std::getline( str_stream, token, ',' ) )
    {
        T value = convert_to_t<T>::convert(token);
        res.push_back( value );
    }
    return res;
  }
};

/**
 * Parse string to type T
 * @tparam Type to convert to
 * @param str string to parse into type T
 **/
template< typename T >
T convert_to( const std::string& str )
{
  return convert_to_t<T>::convert( str );
}



/// Template wrapper class for partial specialization of to_string
template< typename T >
struct to_string_t
{
  static std::string convert( const T& t )
  {
    if constexpr( std::is_enum_v<T> )
    { // When enum : use named_enum<T>::to_string() to convert.
      // throws runtime_error if no name has been defined for t
      try{
        return named_enum<T>::to_string( t ); 
      } catch(...) {
        std::ostringstream sst;
        sst << "Could not find name for enum value. typeid : " << typeid(T).name() << ", Input : `" << t << "`" << std::endl;
        auto names = named_enum<T>::available_names();
        sst << "Possible values (" << names.size() << ") are :" << std::endl;
        for( const std::string& name : names )
        {
          sst << "- `" << name << "` -> " << named_enum<T>::from_string( name ) << std::endl; 
        }
        DYABLO_ASSERT_HOST_RELEASE( false, sst.str() );
      } 
    }
    else
    { // Default : use std::istringstream::operator<< to convert.
      std::ostringstream sst;
      sst << std::boolalpha; // write true/false for bool
      if constexpr( std::is_floating_point_v<T> )
      {
        sst << std::setprecision(std::numeric_limits<T>::max_digits10);
      }
      sst << t;
      return sst.str();
    }
  }
};

template< typename T >
struct to_string_t<std::vector<T>>
{
  static std::string convert( const std::vector<T>& v_t )
  {
    std::string res;
    for( const T& v : v_t )
    {
      res += to_string_t<T>::convert(v) + ",";
    }
    if(!res.empty())
      res.pop_back(); // Remove last ','
    return res;
  }
};

template< int... Dims >
struct to_string_t<dyablo::Units::Unit<Dims...>>
{
  static std::string convert( const dyablo::Units::Unit<Dims...>& u )
  {
    real_t u_code = u.convert_to( dyablo::Units::code_units().getUnit<dyablo::Units::Unit<Dims...>>() );
    return to_string_t<real_t>::convert( u_code );
  }
};

template< typename T >
std::string to_string( const T& v )
{
  return to_string_t<T>::convert(v);
}

} // namespace Impl

class ConfigMap_container
{
protected:
  /// ConfigMap_container cannot be copied to ensure default values are registered in original ConfigMap
  ConfigMap_container( const ConfigMap_container& ) = default;

public:
  ConfigMap_container( const std::string& str )
    : ConfigMap_container(str.c_str())
  {}

  /// Read configmap from string (null terminated)
  ConfigMap_container(const char* str)
  {
    int error = ini_parse_string(str, valueHandler, this);
    DYABLO_ASSERT_HOST_RELEASE( error == 0, "Error in .ini file line " << error );
  }

  ConfigMap_container( ConfigMap_container&& ) = default;

  /// Read configmap from file and broadcast : 
  ///   this is an MPI collective that create the same ConfigMap on every process
  static ConfigMap_container broadcast_parameters(std::string filename)
  {
    const dyablo::MpiComm& mpi_comm = dyablo::GlobalMpiSession::get_comm_world();
    int myRank = mpi_comm.MPI_Comm_rank();
    
    char* buffer = nullptr;
    int buffer_size = 0;
    
    // MPI rank 0 reads parameter file
    if (myRank == 0) {
      
      // open file and go to the end to get file size in bytes
      std::ifstream filein(filename.c_str(), std::ifstream::ate);
      DYABLO_ASSERT_HOST_RELEASE(filein, "Could not open .ini file : `" + filename + "`");
      int file_size = filein.tellg();
      
      filein.seekg(0); // rewind
      
      buffer_size = file_size;
      buffer = new char[buffer_size+1];
      
      filein.read(buffer, buffer_size);
      buffer[buffer_size] = '\0';
    }
    
    // broacast buffer size (collective)
    mpi_comm.MPI_Bcast(&buffer_size, 1, 0);

    // all other MPI task need to allocate buffer
    if (myRank>0) {
      //printf("I'm rank %d allocating buffer of size %d\n",myRank,buffer_size);
      buffer = new char[buffer_size+1];
    }

    // broastcast buffer itself (collective)
    mpi_comm.MPI_Bcast(&buffer[0], buffer_size+1, 0);
    
    // now all MPI rank should have buffer filled, try to build a ConfigMap
    ConfigMap_container configMap(buffer);

    if (buffer)
      delete [] buffer;

    return configMap;
      
  } // broadcast_parameters

  /**
   * Read the value from configMap corresponding to 
   * ```
   * [section]
   * name=<value>
   * ```
   * Value is then parsed to type T and returned. 
   * Case is ignored in section and name.
   * If parameter is not present, it is added to the configmap
   * Throws std::runtime_error if value cannot be parsed to type T 
   * or if there is still something left in <value> after parsing
   * ( e.g if "2.5" is parsed as integer, ".5" will remain )
   * 
   * Most types are parsed using std::ostream::operator<<, but some types are parsed differently:
   * - bool : allowed values are 1/0, yes/no, true/false, on/off 
   * - std::string : are returned without modification until end of line
   * - enumerations : are parsed using named_enum<T>. Names for enum values must be registered in 
   *                  named_enum<T>. Integers can be used for enum values in .ini, but a name must be 
   *                  configured to write default values to last.ini
   * 
   * Note : getValue can be called for different types with the same section/name. 
   * This is not recommended and may have unpredictable beahavior (especially concerning rounding errors)
   **/
  template< typename T >
  T getValue( std::string section, std::string name, const T& default_value )
  {
    bool is_present = hasValue(section, name);
    if( !is_present )
    {
      section = tolower(section);
      name = tolower(name);
      _values[section][name].value = Impl::to_string( default_value );
    }

    T res = getValue<T>( section, name );
    DYABLO_ASSERT_HOST_RELEASE( is_present || default_value == res, 
      "Rounding error when writing defaut value in .ini. default was " << Impl::to_string( default_value ) << "but ended up `" << _values[section][name].value << "` in .ini"  );

    return res;
  }
  
  /**
   * Same as getValue(section, name, default) but value must exist
   **/
  template< typename T >
  T getValue( std::string section, std::string name)
  {
    bool is_present = hasValue(section, name);
    DYABLO_ASSERT_HOST_RELEASE( is_present, "Error while parsing .ini " << section << "/" << name << " -- Value not found and no default was provided." )
    
    section = tolower(section);
    name = tolower(name);
    value_container& val = _values[section][name];
    val.used = true;
    std::unique_ptr<T> res_ptr;
    try {        
      res_ptr = std::make_unique<T>(Impl::convert_to<T>(val.value));
    }
    catch (const std::exception& e)
    {
      DYABLO_ASSERT_HOST_RELEASE( false, "Error while parsing .ini " << section << "/" << name << " -- " << e.what())
    }
    T& res = *res_ptr;    

    if( ConfigMap_container::print_config() )
    {
      std::cout << ".ini ";
      if( is_present ) 
        std::cout << " found   : ";
      else            
        std::cout << " default : ";
      std::cout << std::left << std::boolalpha;
      std::cout << std::setw( 25 ) << section;
      std::cout << std::setw( 25 ) << name;
      std::cout << std::setw( 25 ) << std::string("'")+val.value+"'" ;
      std::cout << " -> " << Impl::to_string(res);
      std::cout << std::endl;
    }

    return res;
  }

  /// Implementation details
  template<typename Unit_t, typename F>
  real_t getValue_in_unit_aux(std::string section, std::string name, const F& unit)
  {
    bool is_present = hasValue(section, name);
    DYABLO_ASSERT_HOST_RELEASE( is_present, "Error while parsing .ini " << section << "/" << name << " -- Value not found and no default was provided." )
    
    real_t value;
    try{
      value = this->getValue<real_t>(section, name);
    }
    catch(...)
    {
      Unit_t value_u = this->getValue<Unit_t>(section, name);
      //unit is deduced here to avoid triggering "code units not set" when raw float is given in getValue_in_code_unit
      value = value_u.convert_to( unit() ); 

      if( ConfigMap_container::convert_units() )
      {
        section = tolower(section);
        name = tolower(name);
        value_container& val = _values.at(section).at(name);
        val.value = Impl::to_string( value );
      }
    }
    return value;    
  }

  /**
   * Read a floating point value from configMap corresponding to 
   * ```
   * [section]
   * name=<value>
   * ```
   * and convert it to the specified unit.
   * 
   * Value can either be :
   * - a raw floating point value : the value is supposed to already be in the specified unit, 
   *    the string is parsed using getValue<real_t>()
   * - a value with a unit string (e.g. "10 km/s") : the value is then parsed using getValue<Unit_t>()
   *    and then converted to the specified unit ( `getValue<Unit_t>().convert_to(unit)` )
   * 
   * Case is ignored in section and name.
   * If parameter is not present, it is added to the configmap
   * Throws std::runtime_error if value cannot be parsed 
   * or if there is still something left in <value> after parsing
   * ( e.g if "2.5" is parsed as integer, ".5" will remain )
   * 
   * Note : getValue functions can be called for different types with the same section/name. 
   * This is not recommended and may have unpredictable beahavior (especially concerning rounding errors)
   **/
  template<typename Unit_t>
  real_t getValue_in_unit(std::string section, std::string name, const Unit_t& unit, const std::string& default_value_str)
  {
    section = tolower(section);
    name = tolower(name);

    if( !hasValue(section, name) )
    {
      _values[section][name].value = default_value_str;
    }

    return getValue_in_unit<Unit_t>(section, name, unit);
  }

  /// Same as getValue_in_unit(section, name, unit, default_str) but default_value is converted first
  template<typename Unit_t>
  real_t getValue_in_unit(std::string section, std::string name, const Unit_t& unit, real_t default_value)
  {
    section = tolower(section);
    name = tolower(name);

    return getValue_in_unit<Unit_t>(section, name, unit, Impl::to_string(default_value));
  }

  /// Same as getValue_in_unit(section, name, unit, default) but value must exist
  template<typename Unit_t>
  real_t getValue_in_unit(std::string section, std::string name, const Unit_t& unit)
  {
    return getValue_in_unit_aux<Unit_t>(section, name, [&](){return unit;});
  }

  /// Same as getValue_in_code_unit(section, name, default) but value must exist
  template<typename Unit_t>
  real_t getValue_in_code_unit(std::string section, std::string name)
  {
    return getValue_in_unit_aux<Unit_t>(section, name, [&](){return dyablo::Units::code_units().getUnit<Unit_t>();});
  }

  /// Same as getValue_in_unit(section, name, unit, default) but `unit` is the code unit corresponding to Unit_t
  template<typename Unit_t>
  real_t getValue_in_code_unit(std::string section, std::string name, const std::string& default_value_str)
  {
    section = tolower(section);
    name = tolower(name);

    if( !hasValue(section, name) )
    {
      _values[section][name].value = default_value_str;
    }

    return getValue_in_code_unit<Unit_t>(section, name);
  }

  /// Same as getValue_in_code_unit(section, name, default_str) but default_value is converted to string first
  template<typename Unit_t>
  real_t getValue_in_code_unit(std::string section, std::string name, real_t default_value)
  {
    section = tolower(section);
    name = tolower(name);

    return getValue_in_code_unit<Unit_t>(section, name, Impl::to_string(default_value));
  }

  bool hasValue( std::string section, std::string name )
  {
    section = tolower(section);
    name = tolower(name);
    return (_values.count(section) != 0) && (_values.at(section).count(name) != 0);
  }

  /**
   * Write configured .ini in o
   * 
   * Variables are printed in the order they are stored in the ConfigMap
   * Comments are added to help understand which variables are defined in .ini file but unused in dyablo, 
   * and which variables have been defaulted because they were not present in original ini file
   * 
   * NOTE : variables present in original .ini files are left as they were defined originally. 
   * ex : enum values set as 1 appear as 1 in last.ini, and will not be replaced by the name in named_enum<T>
   **/
  void output(std::ostream& o)
  {
    constexpr std::string::size_type name_width = 20;
    constexpr std::string::size_type value_width = 20;
    auto initial_format = o.flags();
    o << std::left;
    for( auto p_section : _values )
    {
      const std::string& section_name = p_section.first;
      const std::map<std::string, value_container>& map_section = p_section.second;

      o << "[" << section_name << "]" << std::endl;
      for( auto p_var : map_section )
      {
        const std::string& var_name = p_var.first;
        const value_container& val = p_var.second;

        o << std::setw(std::max(var_name.length(),name_width)) << var_name << " = " << std::setw(std::max(val.value.length(), value_width)) << val.value;
        if( !val.used )
          o << " ; Unused";
        if( !val.from_file )
          o << " ; Default";
        o << std::endl; 
      }
    }
    o.flags(initial_format);
  }

  /// Global value : enable printing result of getValue in console in all ConfigMaps
  static bool& print_config()
  {
    static bool val = false;
    return val;
  }

  /// Global value : enable storing values in code units in all ConfigMaps
  static bool& convert_units()
  {
    static bool val = false;
    return val;
  }

protected:
  struct value_container{
    std::string value;
    bool from_file = false;
    bool used = false;
  };

  std::map<std::string, std::map< std::string, value_container> > _values;
  static int valueHandler( void* user, const char* section_cstr, const char* name_cstr,
                            const char* value_cstr )
  {
    ConfigMap_container* reader = (ConfigMap_container*)user;
    std::string section = tolower(section_cstr);
    std::string name = tolower(name_cstr);
    std::string value (value_cstr);
    if( reader->_values.contains(section) && reader->_values[section].contains(name) )
      std::cout << "Warning (.ini) : " << section << "/" << name << " already exists, taking last value : " <<  reader->_values[section][name].value << " -> " << std::string(value) << std::endl;
    reader->_values[section][name] = value_container{std::string(value), true};
    return 1;
  }

  static std::string tolower(std::string str)
  {
    std::transform( str.begin(), str.end(), str.begin(), ::tolower );
    return str;
  }
};

class ConfigMap
{
protected:
  std::shared_ptr<ConfigMap_container> root;
  std::list<std::shared_ptr<ConfigMap_container>> overrides;

  std::string suffix_section;

  /// ConfigMap cannot be copied to ensure default values are registered in original ConfigMap
  ConfigMap( const ConfigMap& ) = default;

public:
  ConfigMap( ConfigMap&& ) = default;
  ConfigMap( ConfigMap_container&& container, std::string suffix_section )
    : root(std::make_shared<ConfigMap_container>( std::move(container) )),
      suffix_section(suffix_section)
  {
    ConfigMap_container::print_config() = this->getValue<bool>( "ini", "print_config", ConfigMap_container::print_config() );
    // Call twice to actually print config for ini/print_config if needed
    ConfigMap_container::print_config() = this->getValue<bool>( "ini", "print_config", ConfigMap_container::print_config() );
    ConfigMap_container::convert_units() = this->getValue<bool>( "ini", "convert_units", ConfigMap_container::convert_units() );
  }

  ConfigMap( ConfigMap_container&& container )
    : ConfigMap( std::move(container), "" )
  {}

  ConfigMap( ConfigMap&& parent, std::string suffix_section )
     : ConfigMap( std::move(parent) )
  { this->suffix_section = suffix_section; }

  ConfigMap( const ConfigMap& parent, std::string suffix_section )
     : ConfigMap( parent )
  { this->suffix_section = suffix_section; }

  ConfigMap override( ConfigMap_container&& overrides ) const
  {
    ConfigMap res( *this );
    res.overrides.emplace_front( std::make_shared<ConfigMap_container>( std::move(overrides) ) );
    return res;
  } 

  template< typename T >
  T getValue( std::string section, std::string name, const T& default_value )
  {
    // If we have overriden sections, return the first `getValue`
    if (!suffix_section.empty()) {
      // std::cout << "Trying to get " << section << ":" << suffix_section << "/" << name << std::endl;
      if (root->hasValue( section + ":" + suffix_section, name ))
        return root->getValue<T>( section + ":" + suffix_section, name );
    }

    for( auto& c : overrides )
    {
      if( c->hasValue( section, name ) )
        return c->getValue<T>( section, name );
    }
    return root->getValue<T>( section, name, default_value );
  }

  template< typename T >
  T getValue( std::string section, std::string name)
  {
    if (!suffix_section.empty()) {
      if (root->hasValue( section + ":" + suffix_section, name ))
        return root->getValue<T>( section + ":" + suffix_section, name );
    }

    for( auto& c : overrides )
    {
      if( c->hasValue( section, name ) )
        return c->getValue<T>( section, name );
    }
    return root->getValue<T>( section, name );
  }
  
  template<typename Unit_t>
  real_t getValue_in_unit(std::string section, std::string name, const Unit_t& unit, const std::string& default_value_str)
  {
    if (!suffix_section.empty()) {
      if ( root->hasValue(section + ":" + suffix_section, name) )
        return root->getValue_in_unit<Unit_t>( section + ":" + suffix_section, name, unit );
    }

    for( auto& c : overrides )
    {
      if( c->hasValue( section, name ) )
        return c->getValue_in_unit<Unit_t>( section, name, unit );
    }

    return root->getValue_in_unit<Unit_t>( section, name, unit, default_value_str );
  }

  template<typename Unit_t>
  real_t getValue_in_unit(std::string section, std::string name, const Unit_t& unit, real_t default_value)
  {
    if (!suffix_section.empty()) {
      if ( root->hasValue(section + ":" + suffix_section, name) )
        return root->getValue_in_unit<Unit_t>( section + ":" + suffix_section, name, unit );
    }

    for( auto& c : overrides )
    {
      if( c->hasValue( section, name ) )
        return c->getValue_in_unit<Unit_t>( section, name, unit );
    }
    return root->getValue_in_unit<Unit_t>( section, name, unit, default_value );
  }

  template<typename Unit_t>
  real_t getValue_in_unit(std::string section, std::string name, const Unit_t& unit)
  {
    if (!suffix_section.empty()) {
      if (root->hasValue(section + ":" + suffix_section, name))
        return root->getValue_in_unit<Unit_t>(section + ":" + suffix_section, name, unit);
    }

    for( auto& c : overrides )
    {
      if( c->hasValue( section, name ) )
        return c->getValue_in_unit<Unit_t>( section, name, unit );
    }
    return root->getValue_in_unit<Unit_t>( section, name, unit );
  }

  template<typename Unit_t>
  real_t getValue_in_code_unit(std::string section, std::string name)
  {
    if (!suffix_section.empty()) {
      if (root->hasValue(section + ":" + suffix_section, name))
        return root->getValue_in_code_unit<Unit_t>(section + ":" + suffix_section, name);
    }

    for( auto& c : overrides )
    {
      if( c->hasValue( section, name ) )
        return c->getValue_in_code_unit<Unit_t>( section, name );
    }
    return root->getValue_in_code_unit<Unit_t>( section, name );
  }

  template<typename Unit_t>
  real_t getValue_in_code_unit(std::string section, std::string name, const std::string& default_value_str)
  {
    if (!suffix_section.empty()) {
      if (root->hasValue(section + ":" + suffix_section, name))
        return root->getValue_in_code_unit<Unit_t>(section + ":" + suffix_section, name);
    }

    for( auto& c : overrides )
    {      
      if( c->hasValue( section, name ) )
        return c->getValue_in_code_unit<Unit_t>( section, name );
    }
    return root->getValue_in_code_unit<Unit_t>( section, name, default_value_str );
  }

  template<typename Unit_t>
  real_t getValue_in_code_unit(std::string section, std::string name, real_t default_value)
  {
    if (!suffix_section.empty()) {
      if (root->hasValue(section + ":" + suffix_section, name))
        return root->getValue_in_code_unit<Unit_t>(section + ":" + suffix_section, name);
    }

    for( auto& c : overrides )
    {      
      if( c->hasValue( section, name ) )
        return c->getValue_in_code_unit<Unit_t>( section, name );
    }
    return root->getValue_in_code_unit<Unit_t>( section, name, default_value );
  }

  bool hasValue( std::string section, std::string name )
  {
    if (!suffix_section.empty()) {
      if (root->hasValue(section + ":" + suffix_section, name))
        return true;
    }

    for( auto& c : overrides )
    {
      if( c->hasValue( section, name ) )
        return true;
    }
    return root->hasValue( section, name );
  }

  void output(std::ostream& o)
  {
    root->output(o);

    for( auto& c : overrides )
    {
      o << "# Overrides" << std::endl;
      c->output(o);
    }
  }

  ConfigMap with_uid( const std::string uid ) {
    ConfigMap res ( *this, uid );
    return res;
  }

  /// Create a copy that shares the same root (so getValue defaults are registered in the original)
  ConfigMap clone() const {
    return ConfigMap( *this );
  }
};

namespace dyablo {

  /***
  * Helper function to parse plugin id with optional uid (format : "id:uid")
  * and return corresponding {plugin_id, uid} pair
  */
  inline std::pair<std::string, std::string> getPluginIdAndUid( const std::string& raw_id ) {
    size_t pos = raw_id.find(':');
    if( pos == std::string::npos ) {
      return {raw_id, ""};
    } else {
      std::string id = raw_id.substr(0,pos);
      std::string uid = raw_id.substr(pos+1);
      return {id, uid};
    }
  }

  /***
  * Helper function to parse plugin id with optional uid (format : "id:uid")
  * and return corresponding {plugin_id, ConfigMap} pair.
  * 
  * The ConfigMap is overriden so that accessing [section].var
  * will first look for [section:uid].var before looking for [section].var 
  * in original configMap.
  */
  inline std::pair<std::string, ConfigMap> getPluginIdAndConfigMap( const std::string& raw_id, ConfigMap& configMap ) {
    const auto [id, uid] = getPluginIdAndUid( raw_id );
    if( uid.empty() ) {
      return {id, configMap.clone()};
    } else {
      return {id, configMap.with_uid( uid )};
    }
  }

} // namespace dyablo