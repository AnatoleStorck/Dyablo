#pragma once

#include <type_traits>

#include "user_data/UserData.h" // IWYU pragma: export
#include "utils/misc/dyablo_tuple.h"

namespace dyablo {

class GhostCommunicator_full_blocks;

namespace UserData_Impl{

struct UserData_FieldAccessor_FieldInfo
{
  std::string name; /// Name as in VarIndex.h
  VarIndex id; /// id to use to access with at()
};

template<typename T>
void FieldAccessor_init(const UserData_Fields_Pdata<T>& user_data, const std::vector<UserData_FieldAccessor_FieldInfo>& fields_info,
                        int max_field_count, bool has_intermediates,
                        ForeachCell::CellArray_global_ghosted_t<T>& fields,
                        ForeachCell::CellArray_global_ghosted_t<T>& fields_intermediates
                      );

template<typename T>
void FieldAccessor_FieldManager_init_static( const UserData_Fields_Pdata<T>& user_data, const std::vector<UserData_FieldAccessor_FieldInfo>& fields_info,
                        int max_field_count, bool has_intermediates,
                        int& _nbFields,
                        int* var_to_arrayindex,
                        int* ivar_to_arrayindex
                      );

template< int MAX_FIELD_COUNT_, typename T >
class FieldAccessor_FieldManager
{
    template< int, typename > friend class FieldAccessor_FieldManager; // For conversions from/to FieldAccessor_FieldManager<DYNAMIC_FIELD_COUNT, T>
private:
    static constexpr int MAX_FIELD_COUNT = MAX_FIELD_COUNT_;
    using FieldInfo = UserData_FieldAccessor_FieldInfo;

    int _nbFields;
    Kokkos::Array<int, MAX_FIELD_COUNT> var_to_arrayindex; // Index conversion for at()
    Kokkos::Array<int, MAX_FIELD_COUNT> ivar_to_arrayindex; // Index conversion for at_ivar()

public:
    FieldAccessor_FieldManager() = default;
    FieldAccessor_FieldManager(const FieldAccessor_FieldManager& ) = default;
    FieldAccessor_FieldManager(FieldAccessor_FieldManager& ) = default;
    FieldAccessor_FieldManager& operator=(const FieldAccessor_FieldManager& ) = default;
    FieldAccessor_FieldManager& operator=(FieldAccessor_FieldManager& ) = default;

    FieldAccessor_FieldManager(const UserData_Fields_Pdata<T>& user_data, const std::vector<FieldInfo>& fields_info, bool has_intermediates)
    {
        FieldAccessor_FieldManager_init_static<T>( user_data, fields_info, 
                                                MAX_FIELD_COUNT, has_intermediates,
                                                this->_nbFields,
                                                this->var_to_arrayindex.data(),
                                                this->ivar_to_arrayindex.data() );
    }

    /**
     * Conversion from a FieldAccessor_FieldManager with a dynamic number of fields
     * Checks (DYABLO_ASSERT_HOST_RELEASE) that the number of fields and every VarIndex fit in MAX_FIELD_COUNT
     * Defined after FieldAccessor_FieldManager<DYNAMIC_FIELD_COUNT, T>
     **/
    explicit FieldAccessor_FieldManager(const FieldAccessor_FieldManager<DYNAMIC_FIELD_COUNT, T>& o);

    /**
     * FieldManager for all the fields of a CellArray : VarIndex i and ivar i are field i of the array
     * Checks (DYABLO_ASSERT_HOST_RELEASE) that nbFields fits in MAX_FIELD_COUNT
     **/
    static FieldAccessor_FieldManager identity( int nbFields )
    {
        DYABLO_ASSERT_HOST_RELEASE( nbFields <= MAX_FIELD_COUNT,
            "Too many fields to convert to FieldAccessor : " << nbFields << " fields, MAX_FIELD_COUNT is " << MAX_FIELD_COUNT );
        FieldAccessor_FieldManager res;
        res._nbFields = nbFields;
        for( int i=0; i<MAX_FIELD_COUNT; i++ )
        {
            res.ivar_to_arrayindex[i] = ( i < nbFields ) ? i : 0;
            res.var_to_arrayindex[i] = ( i < nbFields ) ? i : -1;
        }
        return res;
    }

    KOKKOS_INLINE_FUNCTION
    int nbFields() const
    {
        return _nbFields;
    }

    KOKKOS_INLINE_FUNCTION
    int get_index_from_varindex(VarIndex var) const
    {
        return var_to_arrayindex[var];
    }

    KOKKOS_INLINE_FUNCTION
    int get_index_from_ivar_device(int ivar) const
    {
        return ivar_to_arrayindex[ivar];
    }

    int get_index_from_ivar_host(int ivar) const
    {
        return ivar_to_arrayindex[ivar];
    }
};

template<typename T>
class FieldAccessor_FieldManager<DYNAMIC_FIELD_COUNT, T>
{
    template< int, typename > friend class FieldAccessor_FieldManager; // For conversions from/to FieldAccessor_FieldManager<MAX_FIELD_COUNT, T>
private:
    static constexpr int MAX_FIELD_COUNT = 3;
    using FieldInfo = UserData_FieldAccessor_FieldInfo;

    Kokkos::View<int*> var_to_arrayindex; // Index conversion for at()
    Kokkos::View<int*> ivar_to_arrayindex_device; // Index conversion for at_ivar()
    Kokkos::View<int*>::host_mirror_type ivar_to_arrayindex_host;

public:
    FieldAccessor_FieldManager() = default;
    FieldAccessor_FieldManager(const FieldAccessor_FieldManager& ) = default;
    FieldAccessor_FieldManager(FieldAccessor_FieldManager& ) = default;
    FieldAccessor_FieldManager& operator=(const FieldAccessor_FieldManager& ) = default;
    FieldAccessor_FieldManager& operator=(FieldAccessor_FieldManager& ) = default;

    FieldAccessor_FieldManager(const UserData_Fields_Pdata<T>& user_data, const std::vector<FieldInfo>& fields_info, bool has_intermediates);

    /// Conversion from a FieldAccessor_FieldManager with a static number of fields
    template< int MAX_FIELD_COUNT_o >
    requires ( MAX_FIELD_COUNT_o >= 0 )
    FieldAccessor_FieldManager(const FieldAccessor_FieldManager<MAX_FIELD_COUNT_o, T>& o)
      : var_to_arrayindex("var_to_arrayindex", MAX_FIELD_COUNT_o),
        ivar_to_arrayindex_device("ivar_to_arrayindex", o.nbFields()),
        ivar_to_arrayindex_host( Kokkos::create_mirror_view(ivar_to_arrayindex_device) )
    {
        auto var_to_arrayindex_host = Kokkos::create_mirror_view(var_to_arrayindex);
        for( int i=0; i<MAX_FIELD_COUNT_o; i++ )
            var_to_arrayindex_host(i) = o.var_to_arrayindex[i];
        for( int i=0; i<o.nbFields(); i++ )
            ivar_to_arrayindex_host(i) = o.ivar_to_arrayindex[i];
        Kokkos::deep_copy( var_to_arrayindex, var_to_arrayindex_host );
        Kokkos::deep_copy( ivar_to_arrayindex_device, ivar_to_arrayindex_host );
    }

    /// FieldManager for all the fields of a CellArray : VarIndex i and ivar i are field i of the array
    static FieldAccessor_FieldManager identity( int nbFields )
    {
        FieldAccessor_FieldManager res;
        res.var_to_arrayindex = Kokkos::View<int*>("var_to_arrayindex", nbFields);
        res.ivar_to_arrayindex_device = Kokkos::View<int*>("ivar_to_arrayindex", nbFields);
        res.ivar_to_arrayindex_host = Kokkos::create_mirror_view(res.ivar_to_arrayindex_device);
        for( int i=0; i<nbFields; i++ )
            res.ivar_to_arrayindex_host(i) = i;
        Kokkos::deep_copy( res.ivar_to_arrayindex_device, res.ivar_to_arrayindex_host );
        Kokkos::deep_copy( res.var_to_arrayindex, res.ivar_to_arrayindex_host );
        return res;
    }

    KOKKOS_INLINE_FUNCTION
    int nbFields() const
    {
        return ivar_to_arrayindex_device.size();
    }

    KOKKOS_INLINE_FUNCTION
    int get_index_from_varindex(VarIndex var) const
    {
        return var_to_arrayindex(var);
    }

    KOKKOS_INLINE_FUNCTION
    int get_index_from_ivar_device(int ivar) const
    {
        return ivar_to_arrayindex_device(ivar);
    }

    int get_index_from_ivar_host(int ivar) const
    {
        return ivar_to_arrayindex_host(ivar);
    }
};

template< int MAX_FIELD_COUNT, typename T >
FieldAccessor_FieldManager<MAX_FIELD_COUNT, T>::FieldAccessor_FieldManager(const FieldAccessor_FieldManager<DYNAMIC_FIELD_COUNT, T>& o)
  : _nbFields( o.nbFields() )
{
    DYABLO_ASSERT_HOST_RELEASE( _nbFields <= MAX_FIELD_COUNT,
        "Too many fields to convert to FieldAccessor : " << _nbFields << " fields, MAX_FIELD_COUNT is " << MAX_FIELD_COUNT );

    for( int i=0; i<MAX_FIELD_COUNT; i++ )
    {
        ivar_to_arrayindex[i] = 0;
        var_to_arrayindex[i] = -1;
    }

    for( int i=0; i<_nbFields; i++ )
        ivar_to_arrayindex[i] = o.ivar_to_arrayindex_host(i);

    auto var_to_arrayindex_host = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), o.var_to_arrayindex );
    for( int var=0; var<(int)var_to_arrayindex_host.size(); var++ )
    {
        if( var < MAX_FIELD_COUNT )
            var_to_arrayindex[var] = var_to_arrayindex_host(var);
        else
            DYABLO_ASSERT_HOST_RELEASE( var_to_arrayindex_host(var) == -1,
                "VarIndex " << var << " is used and cannot be converted to FieldAccessor : VarIndex must be in [0," << MAX_FIELD_COUNT << "[" );
    }
}

template< bool has_intermediates, int MAX_FIELD_COUNT, typename T >
class UserData_FieldAccessor_impl
{
friend GhostCommunicator_full_blocks;
template< typename > friend struct UserData_Fields_Pdata;
template< bool, int, typename > friend class UserData_FieldAccessor_impl; // For conversions between static and dynamic number of fields
public:
    using FieldInfo = UserData_FieldAccessor_FieldInfo;
    using FieldView_t = ForeachCell::CellArray_global_ghosted_t<T>;
    using FieldManager = FieldAccessor_FieldManager<MAX_FIELD_COUNT, T>;

    UserData_FieldAccessor_impl() = default;
    UserData_FieldAccessor_impl(const UserData_FieldAccessor_impl& ) = default;
    UserData_FieldAccessor_impl(UserData_FieldAccessor_impl& ) = default;
    UserData_FieldAccessor_impl& operator=(const UserData_FieldAccessor_impl& ) = default;
    UserData_FieldAccessor_impl& operator=(UserData_FieldAccessor_impl& ) = default;

    KOKKOS_INLINE_FUNCTION
    int nbFields() const
    {
        return fm.nbFields();
    }

    UserData_FieldAccessor_impl(const UserData_Fields_Pdata<T>& user_data, const std::vector<FieldInfo>& fields_info)
        : fm( user_data, fields_info, false )
    {
        if constexpr (has_intermediates)
            fm_intermediates = FieldManager( user_data, fields_info, true );

        UserData_Impl::FieldAccessor_init(
            user_data, fields_info,
            MAX_FIELD_COUNT, has_intermediates,
            this->fields, this->fields_intermediates
        );
    }

    /**
     * Conversion from an accessor with a static number of fields to an accessor with a dynamic
     * number of fields (MAX_FIELD_COUNT == DYNAMIC_FIELD_COUNT)
     * Copies field indices to device : avoid in performance-critical loops
     **/
    template< int MAX_FIELD_COUNT_o >
    requires ( MAX_FIELD_COUNT == DYNAMIC_FIELD_COUNT && MAX_FIELD_COUNT_o >= 0 )
    UserData_FieldAccessor_impl(const UserData_FieldAccessor_impl<has_intermediates, MAX_FIELD_COUNT_o, T>& o)
        : fm( o.fm ),
          fields( o.fields ),
          fields_intermediates( o.fields_intermediates )
    {
        if constexpr (has_intermediates)
            fm_intermediates = FieldManager( o.fm_intermediates );
    }

    /**
     * Conversion from an accessor with a dynamic number of fields (MAX_FIELD_COUNT_o == DYNAMIC_FIELD_COUNT) to an accessor
     * with a static number of fields
     * Undefined behavior if the number of fields or the biggest ivar is too big (usually DYABLO_ASSERT)
     **/
    template< int MAX_FIELD_COUNT_o >
    requires ( MAX_FIELD_COUNT >= 0 && MAX_FIELD_COUNT_o == DYNAMIC_FIELD_COUNT )
    explicit UserData_FieldAccessor_impl(const UserData_FieldAccessor_impl<has_intermediates, MAX_FIELD_COUNT_o, T>& o)
        : fm( o.fm ),
          fields( o.fields ),
          fields_intermediates( o.fields_intermediates )
    {
        if constexpr (has_intermediates)
            fm_intermediates = FieldManager( o.fm_intermediates );
    }

    /**
     * Accessor for all the fields of a CellArray : VarIndex i and ivar i are field i of the array
     * With a static number of fields, checks (DYABLO_ASSERT_HOST_RELEASE) that the fields fit in MAX_FIELD_COUNT
     **/
    explicit UserData_FieldAccessor_impl(const FieldView_t& U)
    requires ( !has_intermediates )
        : fm( FieldManager::identity( U.nbFields() ) ),
          fields( U )
    {}

    template< typename ... VarIndex_s >
    KOKKOS_INLINE_FUNCTION
    decltype(auto) at( const ForeachCell::CellIndex& iCell, VarIndex varindex_0, VarIndex_s... varindex_s) const
    {
        bool is_intermediate = has_intermediates && iCell.iOct().isIntermediate;

        T* origin = this->at( iCell );
        auto value = [&]( VarIndex varindex ) -> T&
        {
            auto offset = is_intermediate ?
                  fields_intermediates.get_offset_ivar( get_index_from_varindex_intermediates(varindex) )
                : fields.get_offset_ivar( get_index_from_varindex(varindex) ) ;

            return origin[offset];
        };

        if constexpr ( sizeof...(VarIndex_s) == 0 )
            return (value(varindex_0)); // Parenthesis are important here to keep real_t& reference
        else
            return dyablo_tuple_tie( value(varindex_0), value(varindex_s)... );
    }

    template< typename ... Int_t >
    KOKKOS_INLINE_FUNCTION
    decltype(auto) at_ivar( const ForeachCell::CellIndex& iCell, int ivar0, Int_t... ivars) const
    {
        bool is_intermediate = has_intermediates && iCell.iOct().isIntermediate;

        T* origin = this->at( iCell );
        auto value = [&]( int ivar ) -> T&
        {
            auto offset = is_intermediate ?
                  fields_intermediates.get_offset_ivar( get_index_from_ivar_device_intermediates(ivar) )
                : fields.get_offset_ivar( get_index_from_ivar_device(ivar) ) ;

            return origin[offset];
        };

        if constexpr ( sizeof...(Int_t) == 0 )
            return (value(ivar0));  // Parenthesis are important here to keep real_t& reference
        else
            return dyablo_tuple_tie( value(ivar0), value(ivars)... );
    }
    

    KOKKOS_INLINE_FUNCTION
    typename FieldView_t::Shape_t getShape() const
    {
        DYABLO_ASSERT_KOKKOS_DEBUG(nbFields() > 0, "Cannot getShape() of an empty UserData_fields" );
        auto iter_space = fields.getShape();
        auto iter_space_inter = fields_intermediates.getShape();
        return typename FieldView_t::Shape_t{
            .bx = iter_space.bx,
            .by = iter_space.by,
            .bz = iter_space.bz,
            .nbFields = (uint32_t)nbFields(),
            .nbOcts = iter_space.nbOcts,
            .nbGhosts = iter_space.nbGhosts,
            .nbIntermediateOcts = iter_space_inter.nbOcts,
            .nbIntermediateGhosts = iter_space_inter.nbGhosts,
        };
    }

private:    
    KOKKOS_INLINE_FUNCTION
    int get_index_from_varindex(VarIndex var) const
    {
        return fm.get_index_from_varindex(var);
    }

    KOKKOS_INLINE_FUNCTION
    int get_index_from_varindex_intermediates(VarIndex var) const
    {
        return fm_intermediates.get_index_from_varindex(var);
    }
protected:
    FieldAccessor_FieldManager<MAX_FIELD_COUNT, T> fm;
    FieldAccessor_FieldManager<MAX_FIELD_COUNT, T> fm_intermediates;

    KOKKOS_INLINE_FUNCTION
    int get_index_from_ivar_device(int ivar) const
    {
        return fm.get_index_from_ivar_device(ivar);
    }
    int get_index_from_ivar_host(int ivar) const
    {
        return fm.get_index_from_ivar_host(ivar);
    }
    FieldView_t fields;

    KOKKOS_INLINE_FUNCTION
    int get_index_from_ivar_device_intermediates(int ivar) const
    {
        return fm_intermediates.get_index_from_ivar_device(ivar);
    }
    int get_index_from_ivar_host_intermediates(int ivar) const
    {
        return fm_intermediates.get_index_from_ivar_host(ivar);
    }
    FieldView_t fields_intermediates;

    KOKKOS_INLINE_FUNCTION
    T* at( const ForeachCell::CellIndex& iCell ) const
    {
        if constexpr ( has_intermediates )
        {
            if( iCell.iOct().isIntermediate )
            {
                // Remove isIntermediate flag from iCell
                auto iOct_intermediate = iCell.iOct();
                iOct_intermediate.isIntermediate=false;
                ForeachCell::CellIndex iCell_intermediate = iCell;
                iCell_intermediate.set_iOct(iOct_intermediate);
                return fields_intermediates.at( iCell_intermediate );
            }
        }
        DYABLO_ASSERT_KOKKOS_DEBUG( !iCell.iOct().isIntermediate, "Accessing intermediates in array without intermediates" );
        return fields.at( iCell );
    }
};

/// Accessor with a dynamic number of fields : UserData::FieldAccessor_impl<DYNAMIC_FIELD_COUNT, T> or UserData::FieldAccessor_fulltree_impl<DYNAMIC_FIELD_COUNT, T>
template< bool has_intermediates, typename T >
using FieldAccessor_dynamic = UserData_FieldAccessor_impl<has_intermediates, DYNAMIC_FIELD_COUNT, T>;

template< typename Array_t, bool has_intermediates, typename T >
inline constexpr bool converts_to_FieldAccessor_dynamic = std::is_constructible_v<FieldAccessor_dynamic<has_intermediates, T>, const Array_t&>;

template< typename Array_t, typename T >
inline constexpr bool converts_to_FieldAccessor_dynamic_of_type = converts_to_FieldAccessor_dynamic<Array_t, false, T>
                                                               || converts_to_FieldAccessor_dynamic<Array_t, true, T>;

/// Field type (double or float) of the accessor with a dynamic number of fields Array_t converts to (conversions never change the field type)
template< typename Array_t >
using FieldAccessor_dynamic_value_t = std::conditional_t< converts_to_FieldAccessor_dynamic_of_type<Array_t, double>, double, float >;

} //namespace UserData_Impl

/**
 * Arrays that can be converted (explicitly or not) to an accessor with a dynamic number of fields :
 * UserData::FieldAccessor_impl<DYNAMIC_FIELD_COUNT, T> or UserData::FieldAccessor_fulltree_impl<DYNAMIC_FIELD_COUNT, T>
 * (e.g. FieldAccessor_impl<N, T>, FieldAccessor_fulltree_impl<N, T>, CellArray_global_ghosted_t<T>)
 * T is double or float (real_t is one of them)
 **/
template< typename Array_t >
concept FieldAccessor_dynamic_convertible = UserData_Impl::converts_to_FieldAccessor_dynamic_of_type<Array_t, double>
                                         || UserData_Impl::converts_to_FieldAccessor_dynamic_of_type<Array_t, float>;

/// Accessor with a dynamic number of fields to convert Array_t to (same field type, with intermediates when possible)
template< FieldAccessor_dynamic_convertible Array_t >
using FieldAccessor_dynamic_t = UserData_Impl::FieldAccessor_dynamic<
    UserData_Impl::converts_to_FieldAccessor_dynamic<Array_t, true, UserData_Impl::FieldAccessor_dynamic_value_t<Array_t>>,
    UserData_Impl::FieldAccessor_dynamic_value_t<Array_t> >;

} //namespace dyablo