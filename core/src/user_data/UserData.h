#pragma once

#include <set>

#include "foreach_cell/ForeachCell.h"
#include "particles/ParticleArray.h"
#include "mpi/ViewCommunicator.h"

namespace dyablo {

/**
 * MAX_FIELD_COUNT of FieldAccessors with a dynamic number of fields
 * (e.g. UserData::FieldAccessor_impl<DYNAMIC_FIELD_COUNT>, UserData::getAccessor<real_t, DYNAMIC_FIELD_COUNT>())
 * Any number of fields, field indices are stored in Kokkos::Views instead of Kokkos::Arrays
 **/
inline constexpr int DYNAMIC_FIELD_COUNT = -1;

///Default MAX_FIELD_COUNT of FieldAccessors (UserData::FieldAccessor, UserData::FieldAccessor_fulltree)
inline constexpr int DEFAULT_MAX_FIELD_COUNT = 20;

namespace UserData_Impl{
  template< typename T >
  struct UserData_Fields_Pdata;
  template< bool has_intermediates, int MAX_FIELD_COUNT, typename T >
  class UserData_FieldAccessor_impl;
  struct UserData_FieldAccessor_FieldInfo;

  struct UserData_Particles_Pdata;
  class UserData_ParticleAccessor;
  struct UserData_ParticleAccessor_AttributeInfo;
} //namespace UserData_Impl

class UserData
{
public:
  UserData( ConfigMap& configMap, ForeachCell& foreach_cell )
  : fields(configMap, foreach_cell),
    particles(configMap, foreach_cell)
  {}

  //########################
  // Fields Management 
  //########################

  using FieldView_t = ForeachCell::CellArray_global_ghosted;

  /***
   * @brief Return a CellArray_global_ghosted::Shape_t instance 
   * with the same size as all fields in current UserData
   * UserData must have at least one active field
   ***/
  const FieldView_t::Shape_t getShape() const;

  /***
   * @brief Add new fields with unique identifiers 
   * names should not be already present, whatever the type of the existing field
   * T is double or float (real_t is one of them)
   * WARNING : Invalidates all field accessors if reallocation happens
   ***/
  template<typename T = real_t>
  void new_fields( const std::set<std::string>& names);

  /***
   * @brief Allocate intermediate octants for existing field
   * WARNING : Invalidates all field accessors that have intermediates if reallocation happens
   ***/
  template<typename T = real_t>
  void new_intermediate_fields(const std::set<std::string>& names);

  /***
   * @brief Check if field exists
   ***/
  template<typename T = real_t>
  bool has_field(const std::string& name) const;

  /***
   * @brief Get identifier strings for all enabled fields
   ***/
  template<typename T = real_t>
  std::set<std::string> getEnabledFields() const;

  /***
   * @brief Get View associated with field name
   * Note : this creates a copy, you can't update fields that way
   ***/
  template<typename T = real_t>
  const ForeachCell::CellArray_global_t<T> getFieldCopy(const std::string& name) const;

  /***
   * @brief Change name of a field from `src` to `dest`
   * NOTE : order of parameters is dest, src like in Kokkos deep_copy
   * WARNING : Invalidates all accessors containing source field
   ***/
  template<typename T = real_t>
  void move_field( const std::string& dest, const std::string& src );

  /***
   * @brief Delete a field
   * WARNING : Invalidates all accessors containing this field
   ***/
  template<typename T = real_t>
  void delete_field( const std::string& name );

  /***
   * @brief Delete an intermediate field
   * WARNING : Invalidates all accessors containing this field
   ***/
  template<typename T = real_t>
  void clear_intermediates();

  void exchange_loadbalance( const ViewCommunicator& ghost_comm );

  /***
   * @brief Get the number of active fields in UserData
   ***/
  template<typename T = real_t>
  int nbFields() const;

  using FieldAccessor_FieldInfo = UserData_Impl::UserData_FieldAccessor_FieldInfo;

  template< int MAX_FIELD_COUNT, typename T = real_t>
  using FieldAccessor_impl = UserData_Impl::UserData_FieldAccessor_impl<false, MAX_FIELD_COUNT, T>;
  template<typename T = real_t>
  using FieldAccessor_t = FieldAccessor_impl<DEFAULT_MAX_FIELD_COUNT, T>;
  using FieldAccessor = FieldAccessor_impl<DEFAULT_MAX_FIELD_COUNT>; /// FieldAccessor with only leaves
  using FieldAccessor_leaves = FieldAccessor; /// FieldAccessor with only leaves

  template< int MAX_FIELD_COUNT, typename T = real_t >
  using FieldAccessor_fulltree_impl = UserData_Impl::UserData_FieldAccessor_impl<true, MAX_FIELD_COUNT, T>;
  template< typename T = real_t >
  using FieldAccessor_fulltree_t = FieldAccessor_fulltree_impl<DEFAULT_MAX_FIELD_COUNT, T>;
  using FieldAccessor_fulltree = FieldAccessor_fulltree_impl<DEFAULT_MAX_FIELD_COUNT>; /// FieldAccessor with leaves and intermediates
  using FieldAccessor_intermediates [[deprecated]] = FieldAccessor_fulltree; /// Replaced by FieldAccessor_fulltree

  /***
   * @brief create a FieldAccessor to access fields listed in `fields_info`
   * NOTE : Accessors may be invalidated by some methods from UserData (e.g. deleting or moving a field, reallocating, ...)
   * Do not keep invalidated accessors since live accessors may prevent Kokkos::View deallocation and create memory leaks
   ***/
  template< typename T = real_t, int MAX_FIELD_COUNT = DEFAULT_MAX_FIELD_COUNT >
  FieldAccessor_impl<MAX_FIELD_COUNT, T> getAccessor( const std::vector<FieldAccessor_FieldInfo>& fields_info ) const
  {
    return FieldAccessor_impl<MAX_FIELD_COUNT, T>( this->fields.pdata<T>(), fields_info );
  }

  /***
   * @brief create a FieldAccessor to access fields listed in `fields_info` and allow access to intermediate cells
   ***/
  template< typename T = real_t, int MAX_FIELD_COUNT = DEFAULT_MAX_FIELD_COUNT >
  FieldAccessor_fulltree_impl<MAX_FIELD_COUNT, T> getAccessor_fulltree( const std::vector<FieldAccessor_FieldInfo>& fields_info ) const
  {
    return FieldAccessor_fulltree_impl<MAX_FIELD_COUNT, T>( this->fields.pdata<T>(), fields_info );
  }

  /***
   * @copydoc getAccessor_fulltree
   * @note Deprecated : replaced by getAccessor_fulltree
   ***/
   [[deprecated]] FieldAccessor_fulltree getAccessor_intermediates( const std::vector<FieldAccessor_FieldInfo>& fields_info ) const;

  /***
   * @brief Reallocate Userdata to fit new AMRmesh size
   * @returns a FieldAccessor with old data (all fields of type T, dynamic number of fields)
   * AMRmesh is contained in ForeachCell instance that was used to construct this UserData
   * Old data will be deallocated when the returned FieldAccessor is destroyed
   ***/
  template<typename T = real_t>
  FieldAccessor_impl<DYNAMIC_FIELD_COUNT, T> backup_and_realloc();

  template<typename T = real_t>
  void extend_fields();

  //########################
  // Particles Management 
  //########################

  /***
   * @brief Create a new particle array with `num_particles` particles
   ***/
  void new_ParticleArray( const std::string& name, uint32_t num_particles );

  /***
   * @brief Create a new attribute for particle array `array_name` (must exist)
   ***/
  void new_ParticleAttribute( const std::string& array_name, const std::string& attribute_name );

  /***
   * @brief Check if UserData contains a ParticleArray with this name
   ***/
  bool has_ParticleArray(const std::string& name) const;

  /***
   * @brief Check if ParticleArray `array_name` (must exist) has an attribute with this name
   ***/
  bool has_ParticleAttribute(const std::string& array_name, const std::string& attribute_name ) const;

  /***
   * @brief Get identifier strings for all enabled particle arrays
   ***/
  std::set<std::string> getEnabledParticleArrays() const;

  /***
   * @brief Get identifier strings for all enabled attributes of particle array `array_name`
   ***/
  std::set<std::string> getEnabledParticleAttributes( const std::string& array_name ) const;

  using ParticleArray_t = ParticleArray;
  /***
   * @brief Get particle array associated with name
   ***/
  ParticleArray_t getParticleArray( const std::string& array_name ) const;

  using ParticleAttribute_t = ParticleData;
  /***
   * @brief Get particle attribute `array_name`/`attribute_name`
   * Note : this will create a copy of the data, you can't modify attributes from there
   ***/
  ParticleAttribute_t getParticleAttribute( const std::string& array_name, const std::string& attribute_name ) const;
    
  /***
   * @brief Change name of particle attribute from `array_name`/`attr_src` to `array_name`/`attr_dest`
   * NOTE : order of parameters is dest, src like in Kokkos deep_copy
   * WARNING : Invalidates all accessors containing source attribute 
   ***/
  void move_ParticleAttribute( const std::string& array_name, const std::string& attr_dest, const std::string& attr_src );
   
  /***
   * @brief Delete attribte `array_name`/`attribute_name` from user data
   * WARNING : Invalidates all accessors containing this attribute
   ***/
  void delete_ParticleAttribute(const std::string& array_name, const std::string& attribute_name);
  
  using ParticleAccessor = UserData_Impl::UserData_ParticleAccessor; 
  using ParticleAccessor_AttributeInfo = UserData_Impl::UserData_ParticleAccessor_AttributeInfo;
  /***
   * @brief create a ParticleAccessor to access attributes listed in `attribute_info` from particle array `array_name`
   * NOTE : Accessors may be invalidated by some methods from UserData (e.g. deleting or moving an attribute or an array, reallocating, ...)
   * Do not keep invalidated accessors since live accessors may prevent Kokkos::View deallocation and create memory leaks
   ***/
  ParticleAccessor getParticleAccessor( const std::string& array_name, const std::vector<ParticleAccessor_AttributeInfo>& attribute_info ) const;
    
  /***
   * @brief Distribute position array and attributes for particle array `array_name`
   * WARNING : Invalidates all accessors containing this particle array
   ***/
  void distributeParticles( const std::string& array_name );
    
  void distributeAllParticles();

  /***
   * @brief Delete particle array `name` from user data
   ***/
  void delete_ParticleArray( const std::string& name );

  /**
   * Merge particle arrays id_dest <- [id_dest,id_to_merge]
   * Particles are only merged if attribute id_to_merge/mask_field is not 0
   * Particle id_to_merge should have all attributes from id_dest, other attributes are ignored
   **/
  void merge_particles_if( const std::string& id_dest, const std::string& id_to_merge, const std::string& mask_field );

private:
  struct Fields
  {
    Fields(ConfigMap& configMap, ForeachCell& foreach_cell);
    ~Fields();
    // One store per type, real_t is one of them
    std::unique_ptr<UserData_Impl::UserData_Fields_Pdata<double>> pdata_double;
    std::unique_ptr<UserData_Impl::UserData_Fields_Pdata<float>> pdata_float;
    template< typename T >
    UserData_Impl::UserData_Fields_Pdata<T>& pdata() const
    {
      static_assert( std::is_same_v<T, double> || std::is_same_v<T, float>, "UserData fields are double or float" );
      if constexpr ( std::is_same_v<T, double> ) return *pdata_double.get();
      else return *pdata_float.get();
    }
  };
  Fields fields;
  struct Particles
  {
    Particles(ConfigMap& configMap, ForeachCell& foreach_cell);
    ~Particles();
    std::unique_ptr<UserData_Impl::UserData_Particles_Pdata> pdata;
  };
  Particles particles;
};


} //namespace dyablo