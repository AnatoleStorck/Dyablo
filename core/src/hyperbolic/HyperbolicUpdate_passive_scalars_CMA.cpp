#include "hyperbolic/HyperbolicUpdate_base.h"
#include "hyperbolic/scheme/THINC.h"
#include "foreach_cell/ForeachCell_utils.h"
#include "misc/Dyablo_assert.h"
#include "mpi/GhostCommunicator_partial_blocks.h"
#include "passive_scalars/ion_network.h"
#include "passive_scalars/passive_scalar_type.h"
#include "real_type.h"
#include "utils/misc/CellRandom.h"

#include <map>
#include <set>

namespace dyablo {

namespace {

/// Mass fraction X = rho_scalar/rho of a scalar in a cell (C) and in its left and right neighbors
struct CMA_MassFractions
{
  real_t L, C, R;
};

} // namespace

/**
 * @brief Second-order update of the passive scalars, with Consistent Multi-fluid Advection (CMA)
 *
 * The flux of a scalar is the rho flux stored by the hydro solver (hydro/store_rho_fluxes) times the mass
 * fraction X = rho_scalar/rho of the gas crossing the face. HyperbolicUpdate_passive_scalars uses the mean X
 * of the upwind cell. Here, X is reconstructed at the face with a minmod slope.
 *
 * With passive_scalars/thinc, X is reconstructed with a sharp THINC profile (see scheme/THINC.h) at the faces where the
 * hydro solver used one for rho. Otherwise the gas on both sides of a sharp jump of density is still mixed.
 *
 * The slopes are limited independently, so the reconstructed X of the ions do not sum to 1 anymore.
 * CMA (Plewa & Muller 1999, A&A 342, 179) renormalizes them, for the species in passive_scalars/cma_species :
 *  1. the ions of an element are rescaled to sum to the reconstructed X of the element
 *  2. the elements are rescaled to have the same sum as in the upwind cell
 * The sum of the species then follows rho to round-off.
 *
 * The scalars are stored in single precision. To limit the accumulation of round-off, the species are rescaled to sum
 * to rho at the end of the update, and the scalars are rounded without bias (see stochastic_round()).
 *
 * passive_scalars/cma_species must list all the species of the gas, so that they sum to rho : the ions f<Elem>_<Roman>,
 * fH2 (in element H) and fCO (its own element). The other passive scalars are advected independently, without
 * renormalization.
 */
class HyperbolicUpdate_passive_scalars_CMA : public HyperbolicUpdate {
private:
  static constexpr int MAX_SCALARS = 128; // Size of the temporary array in update()

  ForeachCell& foreach_cell;
  Timers& timers;
  int ndim;
  THINC thinc;

  std::vector<std::string> scalars; // Species sorted by element, then the other scalars
  int n_elements;
  Kokkos::View<int*> elem_begin;    // The species of element e are scalars elem_begin(e) to elem_begin(e+1)-1

public:
  HyperbolicUpdate_passive_scalars_CMA(
          ConfigMap& configMap,
          ForeachCell& foreach_cell,
          Timers& timers)
  : foreach_cell(foreach_cell),
    timers(timers),
    ndim(configMap.getValue<int>("mesh", "ndim", 3)),
    thinc(configMap, "passive_scalars")
  {
    const auto passive_scalars_names = configMap.getValue<std::vector<std::string>>("run", "passive_scalars_names");
    const auto cma_species = configMap.getValue<std::vector<std::string>>("passive_scalars", "cma_species");

    const std::string remap = configMap.getValue<std::string>("amr", "remap", "MapUserData_mean");
    DYABLO_ASSERT_HOST_RELEASE( remap.find("MapUserData_linear") == std::string::npos,
      "HydroUpdate_passive_scalars_CMA : amr/remap=" << remap << " does not conserve the sum of passive_scalars/cma_species, use MapUserData_mean" );

    // Group the species by element
    std::map<std::string, std::vector<std::string>> elements;
    std::set<std::string> other_scalars( passive_scalars_names.begin(), passive_scalars_names.end() );
    for( const std::string& name : cma_species )
    {
      const bool found = other_scalars.erase(name);
      DYABLO_ASSERT_HOST_RELEASE( found,
        "HydroUpdate_passive_scalars_CMA : `" << name << "` of passive_scalars/cma_species is not in run/passive_scalars_names, or is listed twice" );

      std::string element = "CO"; // The atoms of fCO are not counted in the ions of C and O
      int state;
      if( name != "fCO" )
        parse_ion_name( name, element, state );
      elements[element].push_back( name );
    }

    // Sort the scalars : species of each element, then the other scalars
    n_elements = elements.size();
    elem_begin = Kokkos::View<int*>( "HyperbolicUpdate_passive_scalars_CMA::elem_begin", n_elements+1 );
    auto elem_begin_host = Kokkos::create_mirror_view( elem_begin );
    int e = 0;
    std::cout << "HydroUpdate_passive_scalars_CMA : species";
    for( const auto& [element, species] : elements )
    {
      std::cout << " " << element << "(" << species.size() << ")";
      scalars.insert( scalars.end(), species.begin(), species.end() );
      elem_begin_host(++e) = scalars.size();
    }
    Kokkos::deep_copy( elem_begin, elem_begin_host );

    std::cout << ", other scalars";
    for( const std::string& name : other_scalars )
    {
      std::cout << " " << name;
      scalars.push_back( name );
    }
    std::cout << std::endl;

    DYABLO_ASSERT_HOST_RELEASE( scalars.size() <= MAX_SCALARS,
      "HydroUpdate_passive_scalars_CMA : " << scalars.size() << " passive scalars, MAX_SCALARS is " << MAX_SCALARS );
  }

  void update( UserData& U, ScalarSimulationData& scalar_data)
  {
    using FieldAccessor = UserData::FieldAccessor;
    using CellIndex = ForeachCell::CellIndex;
    using offset_t = CellIndex::offset_t;

    const real_t dt = scalar_data.get<real_t>("dt");
    const int ndim = this->ndim;
    const int n_scalars = this->scalars.size();
    const int n_elements = this->n_elements;
    const auto elem_begin = this->elem_begin;
    const THINC thinc = this->thinc;
    const auto cellmetadata = foreach_cell.getCellMetaData();

    DYABLO_ASSERT_HOST_RELEASE(U.has_field("Flux_uL"), "Rho fluxes not present in user data : did you activate hydro/store_rho_fluxes and use a compatible hydro solver?");
    DYABLO_ASSERT_HOST_RELEASE(!thinc.enabled() || U.has_field("thinc_faces"), "passive_scalars/thinc needs hydro/thinc");

    timers.get("HyperbolicUpdate_passive_scalars_CMA").start();

    // Must be created before the accessors : new_fields() invalidates them
    U.new_fields({"passive_scalars_outflow"});
    auto Uoutflow = U.getAccessor( {{"passive_scalars_outflow", 0}} );
    enum VarIndex_rho { Irho, Irho_next, Irho_vx, Irho_vy, Irho_vz };
    auto Urho = U.getAccessor( {{"rho", Irho}, {"rho_next", Irho_next}, {"rho_vx", Irho_vx}, {"rho_vy", Irho_vy}, {"rho_vz", Irho_vz}} );

    // Flux on the left (side=-1) or right (side=1) face in direction dir is 2*dir+(side>0)
    enum VarIndex_flux { IFlux_UL, IFlux_UR, IFlux_VL, IFlux_VR, IFlux_WL, IFlux_WR, IThinc_faces };
    std::vector<FieldAccessor::FieldInfo> flux_fields {
      {"Flux_uL", IFlux_UL},
      {"Flux_uR", IFlux_UR},
      {"Flux_vL", IFlux_VL},
      {"Flux_vR", IFlux_VR}
    };
    if( ndim == 3 )
    {
      flux_fields.push_back({"Flux_wL", IFlux_WL});
      flux_fields.push_back({"Flux_wR", IFlux_WR});
    }
    if( U.has_field("thinc_faces") )
      flux_fields.push_back({"thinc_faces", IThinc_faces});
    auto Uflux = U.getAccessor( flux_fields );

    std::vector<FieldAccessor::FieldInfo> Uin_fields, Uout_fields;
    for( int i=0; i<n_scalars; i++ )
    {
      Uin_fields.push_back( {scalars[i], i} );
      Uout_fields.push_back( {scalars[i]+"_next", i} );
    }
    auto Uin  = U.getAccessor<passive_scalar_t, DYNAMIC_FIELD_COUNT>( Uin_fields );
    auto Uout = U.getAccessor<passive_scalar_t, DYNAMIC_FIELD_COUNT>( Uout_fields );

    // Volume of a cell / volume of a bigger neighbor
    const real_t volume_ratio = (ndim == 2) ? 0.25 : 0.125;

    // Setting the output to 0 to accumulate fluxes : the scalars are added at the end, to round them only once
    auto init_output = KOKKOS_LAMBDA( const CellIndex& iCell )
    {
      for( int i=0; i<n_scalars; i++ )
        Uout.at(iCell, i) = 0;
      Uoutflow.at(iCell, 0) = 0;
    };
    foreach_cell.foreach_cell( "HyperbolicUpdate_passive_scalars_CMA::init", Uout.getShape(), init_output );
    foreach_cell.foreach_ghost_cell( "HyperbolicUpdate_passive_scalars_CMA::init_ghosts", Uout.getShape(), init_output );

    int ghost_count = 1;
    GhostCommunicator_partial_blocks ghost_comm(
      foreach_cell.get_amr_mesh(),
      Uout.getShape(),
      ghost_count );

    // Compute the total rho leaving each cell during dt, for the positivity limiter
    foreach_cell.foreach_cell( "HyperbolicUpdate_passive_scalars_CMA::outflow", Uout.getShape(),
      KOKKOS_LAMBDA( const CellIndex& iCell )
    {
      ForeachCell::SearchMode_neighbor search_neighbor( cellmetadata.getLightOctree(), ForeachCell::SearchMode_neighbor::CLOSEST );
      auto size = cellmetadata.getCellSize(iCell);

      for( int dir=0; dir<ndim; dir++ )
      for( int side=-1; side<=1; side+=2 )
      {
        offset_t off{};
        off[dir] = side;
        const CellIndex iCell_n = iCell.getNeighbor( off, search_neighbor );
        if( iCell_n.level_diff() < 0 )
          continue; // If smaller we skip

        // rho leaving iCell through the face (entering if negative)
        const real_t drho = side * Uflux.at(iCell, 2*dir+(side>0)) * dt / size[dir];
        if( drho > 0 )
          Kokkos::atomic_add( &Uoutflow.at(iCell, 0), drho );
        else if( iCell_n.level_diff() == 1 ) // Same-size neighbors add their own outflow
          Kokkos::atomic_add( &Uoutflow.at(iCell_n, 0), -drho*volume_ratio );
      }
    });
    ghost_comm.reduce_ghosts( Uoutflow );
    ghost_comm.exchange_ghosts( Uoutflow );

    // Compute the fluxes of the scalars
    foreach_cell.foreach_cell( "HyperbolicUpdate_passive_scalars_CMA::update", Uout.getShape(),
      KOKKOS_LAMBDA( const CellIndex& iCell )
    {
      ForeachCell::SearchMode_neighbor search_neighbor( cellmetadata.getLightOctree(), ForeachCell::SearchMode_neighbor::CLOSEST );
      auto size = cellmetadata.getCellSize(iCell);

      for( int dir=0; dir<ndim; dir++ )
      for( int side=-1; side<=1; side+=2 )
      {
        offset_t off{};
        off[dir] = side;
        const CellIndex iCell_n = iCell.getNeighbor( off, search_neighbor );
        if( iCell_n.level_diff() < 0 )
          continue; // If smaller we skip

        const real_t flux = Uflux.at(iCell, 2*dir+(side>0));

        // Upwind cell, and side of the face in this cell
        const bool is_upwind = ( flux*side > 0 || iCell_n.is_boundary() );
        const CellIndex iCell_up = is_upwind ? iCell : iCell_n;
        const int side_up = is_upwind ? side : -side;
        const real_t rho_up = Urho.at(iCell_up, Irho);

        // Neighbors of the upwind cell
        constexpr bool accept_ghosts = true;
        offset_t off_m{}; off_m[dir] = -1;
        offset_t off_p{}; off_p[dir] =  1;
        const CellIndex iCell_L = iCell_up.getNeighbor<accept_ghosts>( off_m[IX], off_m[IY], off_m[IZ], search_neighbor );
        const CellIndex iCell_R = iCell_up.getNeighbor<accept_ghosts>( off_p[IX], off_p[IY], off_p[IZ], search_neighbor );

        // Mass fraction of scalar i in the upwind cell
        auto get_X = [&]( int i )
        {
          return Uin.at(iCell_up, i) / rho_up;
        };

        // Mass fraction of scalar i in a neighbor of the upwind cell
        auto get_X_neighbor = [&]( int i, const CellIndex& iCell_neigh, const offset_t& off_neigh )
        {
          if( iCell_neigh.is_boundary() )
            return get_X(i); // No slope at the boundaries

          real_t rho_scalar = 0, rho = 0;
          auto add_cell = [&]( const CellIndex& iCell_add )
          {
            rho_scalar += Uin.at(iCell_add, i);
            rho += Urho.at(iCell_add, Irho);
          };
          if( iCell_neigh.level_diff() < 0 )
            foreach_smaller_neighbor_gathered( ndim, iCell_neigh, off_neigh, add_cell );
          else
            add_cell( iCell_neigh );
          return rho_scalar / rho;
        };

        auto get_mass_fractions = [&]( int i )
        {
          return CMA_MassFractions{ get_X_neighbor(i, iCell_L, off_m), get_X(i), get_X_neighbor(i, iCell_R, off_p) };
        };

        // Getting the length right and left
        constexpr real_t sizes[] = {0.75, 1.0, 1.5};
        const real_t dL = sizes[iCell_L.level_diff()+1];
        const real_t dR = sizes[iCell_R.level_diff()+1];

        // Reconstruct a mass fraction at the center of the gas that crosses the face during dt
        const real_t courant = Kokkos::fabs(flux) * dt / ( rho_up * cellmetadata.getCellSize(iCell_up)[dir] );
        auto reconstruct = [&]( const CMA_MassFractions& X )
        {
          const real_t dXp = (X.R - X.C) / dR;
          const real_t dXm = (X.C - X.L) / dL;
          return X.C + 0.5 * side_up * (1-courant) * THINC::minmod( dXm, dXp );
        };

        // Reconstructed mass fraction of each scalar at the face
        real_t X_face[MAX_SCALARS];

        // Positivity : the upwind cell could lose more of scalar i than it contains if outflow*X_face > X
        // @returns the largest theta in [0,1] that avoids it when using X + theta*(X_face-X) instead of X_face
        const real_t outflow = Kokkos::fmin( Uoutflow.at(iCell_up, 0) / rho_up, 1.0 ); // Fraction of the mass leaving the cell
        auto limiter = [&]( int i ) -> real_t
        {
          const real_t X = get_X(i);
          if( outflow * Kokkos::fabs(X_face[i]) <= Kokkos::fabs(X) )
            return 1;
          return (1/outflow - 1) * X / (X_face[i]-X);
        };

        // rho leaving iCell through the face (entering if negative)
        const real_t drho = side * flux * dt / size[dir];
        auto apply_flux = [&]( int i, real_t theta )
        {
          const real_t X = get_X(i);
          const real_t drho_scalar = drho * ( X + theta*(X_face[i]-X) );
          Kokkos::atomic_sub( &Uout.at(iCell, i), drho_scalar );
          // Adding flux to the neighbor if it is bigger
          if( iCell_n.level_diff() == 1 )
            Kokkos::atomic_add( &Uout.at(iCell_n, i), drho_scalar*volume_ratio );
        };

        // Neighborhoods of the cells on the left ([0]) and right ([1]) of the face, for THINC. The cells must have the same size
        CellIndex iCell_thinc[2][3][3][3];
        bool use_thinc = thinc.enabled() && ( int(Uflux.at(iCell, IThinc_faces)) >> (2*dir+(side>0)) ) % 2;
        for( int c=0; c<2 && use_thinc; c++ )
        for( int k=0; k<3; k++ )
        for( int j=0; j<3; j++ )
        for( int i=0; i<3; i++ )
        {
          if( !thinc.in_stencil( {i-1, j-1, k-1}, (ComponentIndex3D)dir ) )
            continue;
          const CellIndex& iCell_c = ( (c==0) == (side>0) ) ? iCell : iCell_n;
          const CellIndex iCell_neigh = iCell_c.getNeighbor<accept_ghosts>( i-1, j-1, k-1, search_neighbor );
          iCell_thinc[c][i][j][k] = iCell_neigh;
          use_thinc = use_thinc && !iCell_neigh.is_boundary() && iCell_neigh.level_diff() == 0;
        }

        // Same as reconstruct() with THINC, for the sum of scalars i_begin to i_end-1
        auto reconstruct_thinc = [&]( const CMA_MassFractions& X, int i_begin, int i_end )
        {
          const ComponentIndex3D dir_c = (ComponentIndex3D)dir;

          // Mass fraction in the neighborhood of the left (c=0) or right (c=1) cell
          auto get_X_thinc = [&]( int c, int i, int j, int k )
          {
            const CellIndex& iCell_neigh = iCell_thinc[c][i+1][j+1][k+1];
            real_t rho_scalar = 0;
            for( int n=i_begin; n<i_end; n++ )
              rho_scalar += Uin.at(iCell_neigh, n);
            return rho_scalar / Urho.at(iCell_neigh, Irho);
          };

          THINC::Profile p[2];
          real_t X_slope[2]; // Mass fraction at the face with a minmod slope
          for( int c=0; c<2; c++ )
          {
            const real_t XL = get_X_thinc( c, off_m[IX], off_m[IY], off_m[IZ] );
            const real_t XC = get_X_thinc( c, 0, 0, 0 );
            const real_t XR = get_X_thinc( c, off_p[IX], off_p[IY], off_p[IZ] );
            X_slope[c] = XC + (c==0 ? 0.5 : -0.5) * THINC::minmod( XC-XL, XR-XC );
            if( thinc.is_QQ() )
              p[c] = thinc.fit_QQ( [&]( int i, int j, int k ) { return get_X_thinc(c, i, j, k); } );
            else
              p[c] = thinc.fit_1D( XL, XC, XR, dir_c, thinc.beta2 );
          }

          const THINC::Profile& p_up = p[side_up>0 ? 0 : 1]; // The upwind cell is on the left if the face is on its right
          const bool reduces_jump = thinc.face_jump( p[0], p[1], dir_c, X_slope[0], X_slope[1] ) < Kokkos::fabs(X_slope[1]-X_slope[0]);
          if( !reduces_jump || !p_up.is_valid() )
            return reconstruct(X);

          THINC::pos_t shift{};
          for( int a=0; a<ndim; a++ )
            shift[a] = 0.5 * Urho.at(iCell_up, Irho_vx+a)/rho_up * dt/size[a];
          const real_t X_thinc = thinc.face_value( p_up, dir_c, side_up, shift );
          return thinc.limit_outflow( X_thinc, p_up, X.C, outflow );
        };

        // CMA 1. : rescale the ions of each element to sum to the reconstructed element
        real_t sum = 0, sum_face = 0; // Sum of the elements in the upwind cell, and at the face
        for( int e=0; e<n_elements; e++ )
        {
          CMA_MassFractions X_elem{};
          real_t sum_ions_face = 0;
          for( int i=elem_begin(e); i<elem_begin(e+1); i++ )
          {
            const CMA_MassFractions X = get_mass_fractions(i);
            X_elem.L += X.L;
            X_elem.C += X.C;
            X_elem.R += X.R;
            X_face[i] = use_thinc ? reconstruct_thinc( X, i, i+1 ) : reconstruct(X);
            sum_ions_face += X_face[i];
          }
          real_t X_elem_face = sum_ions_face;
          if( elem_begin(e+1) - elem_begin(e) > 1 )
            X_elem_face = use_thinc ? reconstruct_thinc( X_elem, elem_begin(e), elem_begin(e+1) ) : reconstruct(X_elem);
          if( sum_ions_face > 0 ) // X_face is 0 for all the ions if the element is absent from the upwind cell
            for( int i=elem_begin(e); i<elem_begin(e+1); i++ )
              X_face[i] *= X_elem_face / sum_ions_face;

          sum += X_elem.C;
          sum_face += X_elem_face;
        }

        // CMA 2. : rescale the elements to have the same sum as in the upwind cell
        const int n_species = elem_begin(n_elements);
        if( sum_face > 0 )
          for( int i=0; i<n_species; i++ )
            X_face[i] *= sum / sum_face;

        // The species must have the same theta to keep their sum
        real_t theta = 1;
        for( int i=0; i<n_species; i++ )
          theta = Kokkos::fmin( theta, limiter(i) );
        for( int i=0; i<n_species; i++ )
          apply_flux( i, theta );

        // Other scalars
        for( int i=n_species; i<n_scalars; i++ )
        {
          const CMA_MassFractions X = get_mass_fractions(i);
          X_face[i] = use_thinc ? reconstruct_thinc( X, i, i+1 ) : reconstruct(X);
          apply_flux( i, limiter(i) );
        }
      }
    });

    // Summing fluxes in the ghosts
    ghost_comm.reduce_ghosts( Uout );

    // Add the fluxes to the scalars, and rescale the species to sum to rho
    const uint64_t seed = rand::hash("HyperbolicUpdate_passive_scalars_CMA") + uint64_t(scalar_data.get<int>("iter"));
    real_t sum_error = 0; // Largest deviation of the sum from rho before it is rescaled
    foreach_cell.reduce_cell( "HyperbolicUpdate_passive_scalars_CMA::add_fluxes", Uout.getShape(),
      KOKKOS_LAMBDA( const CellIndex& iCell, real_t& sum_error )
    {
      // Always in double : the fluxes can be under the precision of the scalars
      auto get_rho_scalar = [&]( int i ) -> double
      {
        return static_cast<double>(Uin.at(iCell, i)) + Uout.at(iCell, i);
      };

      const int n_species = elem_begin(n_elements);
      double sum = 0;
      for( int i=0; i<n_species; i++ )
        sum += Kokkos::fmax( get_rho_scalar(i), 0.0 ); // Can be negative by round-off if the cell was emptied
      const double rho = Urho.at(iCell, Irho_next);

      rand::CellRandom rand_gen( seed, iCell, cellmetadata.getLightOctree() );
      for( int i=0; i<n_species; i++ )
        Uout.at(iCell, i) = stochastic_round( Kokkos::fmax( get_rho_scalar(i), 0.0 ) * rho/sum, rand_gen.drand() );
      for( int i=n_species; i<n_scalars; i++ )
        Uout.at(iCell, i) = stochastic_round( get_rho_scalar(i), rand_gen.drand() );

      sum_error = Kokkos::fmax( sum_error, Kokkos::fabs(sum/rho - 1) );
    }, Kokkos::Max<real_t>(sum_error) );

    timers.get("HyperbolicUpdate_passive_scalars_CMA").stop();

    DYABLO_ASSERT_HOST_RELEASE( sum_error < 1e-3,
      "HydroUpdate_passive_scalars_CMA : passive_scalars/cma_species must sum to rho, relative error is " << sum_error );

    // Removing additional fields from memory
    U.delete_field("passive_scalars_outflow");
    for( const auto& field : flux_fields )
      U.delete_field( field.name );
  }
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::HyperbolicUpdateFactory,
                  dyablo::HyperbolicUpdate_passive_scalars_CMA,
                  "HydroUpdate_passive_scalars_CMA")
