#pragma once

#include "InitialConditions_base.h"

#include "passive_scalars/passive_scalar_type.h"
#include "user_data/FieldAccessor.h"

namespace dyablo{

class InitialConditions_uniform : public InitialConditions
{
protected:
    ForeachCell& foreach_cell;
    std::vector<std::string> fields;
    std::vector<real_t> values;
    std::set<std::string> passive_scalars;

    /// Simple Constructor to build deriverd InitialConditions with static values with static fields and values
    InitialConditions_uniform(ForeachCell& foreach_cell)
    : foreach_cell(foreach_cell)
    {}

public:
    InitialConditions_uniform(
        ConfigMap& configMap, 
        ForeachCell& foreach_cell,  
        Timers& timers )
        :  InitialConditions_uniform(foreach_cell)
    {
        this->fields = configMap.getValue<std::vector<std::string>>( "InitialConditions_uniform", "fields" );
        this->values = configMap.getValue<std::vector<real_t>>( "InitialConditions_uniform", "values" );
        this->passive_scalars = get_passive_scalars( configMap );
    }


    void init( UserData& U )
    {
        DYABLO_ASSERT_HOST_RELEASE( values.size() >= fields.size(), "InitialConditions_uniform : too many fields, not enough values" );

        init_fields<real_t>( U, false );
        init_fields<passive_scalar_t>( U, true );
    }

    /// Create and fill the fields that are passive scalars, or the other ones
    template< typename T >
    void init_fields( UserData& U, bool is_passive_scalar )
    {
        std::vector<real_t> values;
        std::vector<UserData::FieldAccessor::FieldInfo> fields_info;
        std::set<std::string> new_fields;
        for( size_t i=0; i<fields.size(); i++ )
        {
            const std::string& field = fields[i];
            if( bool(passive_scalars.count(field)) != is_passive_scalar )
                continue;
            if( U.has_field<T>(field) )
            {
                U.delete_field<T>(field);
                std::cout << "WARNING : field " <<  field << " exists but will be overwritten by InitialConditions_uniform" << std::endl;
            }
            new_fields.insert(field); 
            VarIndex ivar = fields_info.size();
            fields_info.push_back({field,ivar});
            values.push_back(this->values[i]);
        }
        if( fields_info.empty() )
            return;
        U.new_fields<T>( new_fields ); 

        auto Uout = U.getAccessor<T, DYNAMIC_FIELD_COUNT>( fields_info );
        
        Kokkos::View<real_t*> values_view("InitialConditions_uniform::values", values.size());
        {
            Kokkos::View<real_t*> values_view_cpu( values.data(), values.size() );
            Kokkos::deep_copy(values_view, values_view_cpu);
        }

        foreach_cell.foreach_cell( "InitialConditions_uniform::fill", Uout.getShape(),
            KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
        {
            for( size_t i=0; i<values_view.size(); i++ )
            {
                Uout.at(iCell, i) = values_view(i);
            };
        });
    }
};

} // namespace dyablo
