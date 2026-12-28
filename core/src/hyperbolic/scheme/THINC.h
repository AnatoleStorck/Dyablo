#pragma once

#include <concepts>

#include "foreach_cell/ForeachCell.h"
#include "states/State_hydro.h"
#include "utils/config/ConfigMap.h"
#include "utils/config/named_enum.h"
#include "utils/misc/Dyablo_assert.h"
#include "utils/misc/dyablo_tuple.h"

/// Profile of the density inside the cells, see class THINC
enum THINCType
{
  THINC_NONE,
  THINC_1D,
  THINC_QQ
};

template<>
inline named_enum<THINCType>::init_list named_enum<THINCType>::names()
{
  return{
    {THINCType::THINC_NONE, "none"},
    {THINCType::THINC_1D, "1D"},
    {THINCType::THINC_QQ, "QQ"}
  };
}

namespace dyablo {

/// Primitive states THINC can be used with : hydro, with or without passive scalars
template<typename PrimState>
concept THINC_PrimState = std::derived_from<PrimState, PrimHydroState>;

/**
 * @brief Sharp reconstruction of the density at contact discontinuities
 *
 * THINC (Xiao et al. 2005) replaces the linear profile of the density inside a cell by a tanh :
 *  - THINC_1D : along the normal of the face. The best of 2 steepnesses is used : thinc_beta and thinc_beta2
 *  - THINC_QQ : across a quadratic surface fitted on the 3^ndim neighborhood (Xie & Xiao 2017, JCP 349), with thinc_beta2
 *
 * At each face, THINC is only used if it reduces the jump of density compared to the slopes (BVD, Sun et al. 2016),
 * and if this jump is a contact discontinuity. The density at these faces is then centered in time, unlike the slopes of
 * the euler solvers : it is the one of the gas that crosses the face at dt/2, with the motion along all the directions.
 *
 * The slopes are kept near the AMR level changes and the boundaries of the domain (see set_rho()).
 **/
class THINC
{
public:
  using PatchArray = ForeachCell::CellArray_patch;
  using CellIndex  = ForeachCell::CellIndex;
  using offset_t   = CellIndex::offset_t;
  using pos_t      = ForeachCell::CellMetaData::pos_t;

  /**
   * Profile of a variable inside a cell : q(x) = qmin + dq * ( 1 + tanh( beta*(P(x)+d) ) )/2, with P(x) = n.x + x.K.x/2
   * x is the position from the center of the cell, in units of the cell size : the faces are at +-0.5
   **/
  struct Profile
  {
    real_t qmin = 0;
    real_t dq = 0;    // 0 if there is no profile in this cell
    real_t beta = 0;  // Steepness
    real_t d = 0;     // Position of the interface
    pos_t n{};        // Normal of the interface
    real_t K[6] = {}; // Curvature of the interface : xx, yy, zz, xy, xz, yz

    KOKKOS_INLINE_FUNCTION
    bool is_valid() const
    {
      return dq > 0;
    }

    /// References to the variables stored in the patch array `Profiles` : all of them except beta
    KOKKOS_INLINE_FUNCTION
    auto stored_vars()
    {
      return dyablo_tuple_tie( qmin, dq, d, n[IX], n[IY], n[IZ], K[0], K[1], K[2], K[3], K[4], K[5] );
    }

    KOKKOS_INLINE_FUNCTION
    real_t P( const pos_t& x ) const
    {
      return n[IX]*x[IX] + n[IY]*x[IY] + n[IZ]*x[IZ]
           + 0.5*( K[0]*x[IX]*x[IX] + K[1]*x[IY]*x[IY] + K[2]*x[IZ]*x[IZ] )
           + K[3]*x[IX]*x[IY] + K[4]*x[IX]*x[IZ] + K[5]*x[IY]*x[IZ];
    }

    KOKKOS_INLINE_FUNCTION
    real_t value( const pos_t& x ) const
    {
      return qmin + 0.5*dq*( 1 + Kokkos::tanh( beta*(P(x)+d) ) );
    }
  };

  static constexpr int Profile_nvars = 12; // Number of variables in the patch array `Profiles`

  /// Variables of a profile in the patch array `Profiles`, in the same order as Profile::stored_vars()
  KOKKOS_INLINE_FUNCTION
  static auto stored_profile( const PatchArray& Profiles, const CellIndex& iCell_Profiles )
  {
    return Profiles.at( iCell_Profiles, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 );
  }

  /// @param section where to read the type of profile and its steepness
  THINC( ConfigMap& configMap, const std::string& section )
  : type( configMap.getValue<THINCType>(section, "thinc", THINC_NONE) ),
    ndim( configMap.getValue<int>("mesh", "ndim", 3) )
  {
    if( enabled() )
    {
      beta1 = configMap.getValue<real_t>(section, "thinc_beta", 1.1);
      beta2 = configMap.getValue<real_t>(section, "thinc_beta2", 1.6);
      contact_eps = configMap.getValue<real_t>("hydro", "thinc_contact_eps", 0.2);
      shock_pjump = configMap.getValue<real_t>("hydro", "thinc_shock_pjump", 0.5);
      DYABLO_ASSERT_HOST_RELEASE( beta1 > 0 && beta2 > 0, section << "/thinc_beta and thinc_beta2 must be > 0" );
    }
  }

  KOKKOS_INLINE_FUNCTION
  bool enabled() const
  {
    return type != THINC_NONE;
  }

  KOKKOS_INLINE_FUNCTION
  bool is_QQ() const
  {
    return type == THINC_QQ;
  }

  /**
   * Fit the profile of a cell for THINC_1D
   * @param qL, qC, qR values in the cell and its neighbors along dir
   **/
  KOKKOS_INLINE_FUNCTION
  Profile fit_1D( real_t qL, real_t qC, real_t qR, ComponentIndex3D dir, real_t beta ) const
  {
    const real_t qmin = Kokkos::fmin(qL, qR);
    const real_t qmax = Kokkos::fmax(qL, qR);
    if( !has_profile(qC, qmin, qmax) )
      return {};

    Profile p;
    p.qmin = qmin;
    p.dq = qmax-qmin;
    p.beta = beta;
    p.n[dir] = (qR > qL) ? 1 : -1;

    // d is such that the average of the profile is qC
    const real_t C = (qC-qmin)/p.dq;
    p.d = C - 0.5 + Kokkos::log( Kokkos::expm1(-2*beta*C) / Kokkos::expm1(-2*beta*(1-C)) ) / (2*beta);
    return p;
  }

  /**
   * Fit the profile of a cell for THINC_QQ
   * @param get_q (i,j,k) -> value in the neighbor at this offset in {-1,0,1}. k is always 0 in 2D
   **/
  template< typename Function >
  KOKKOS_INLINE_FUNCTION
  Profile fit_QQ( const Function& get_q ) const
  {
    real_t s[3][3][3];
    real_t qmin = get_q(0,0,0), qmax = qmin;
    for( int k=0; k<3; k++ )
    for( int j=0; j<3; j++ )
    for( int i=0; i<3; i++ )
    {
      s[i][j][k] = get_q( i-1, j-1, ndim==3 ? k-1 : 0 );
      qmin = Kokkos::fmin( qmin, s[i][j][k] );
      qmax = Kokkos::fmax( qmax, s[i][j][k] );
    }
    if( !has_profile(s[1][1][1], qmin, qmax) )
      return {};

    Profile p;
    p.qmin = qmin;
    p.dq = qmax-qmin;
    p.beta = beta2;

    // Normalize the values between 0 and 1
    for( int k=0; k<3; k++ )
    for( int j=0; j<3; j++ )
    for( int i=0; i<3; i++ )
      s[i][j][k] = (s[i][j][k]-qmin)/p.dq;
    const real_t C = s[1][1][1];

    // Normal : gradient averaged over the neighborhood
    pos_t g{};
    for( int a=0; a<3; a++ )
    for( int b=0; b<3; b++ )
    {
      const real_t weight = (a==1 ? 2 : 1) * (b==1 ? 2 : 1) / 32.0;
      g[IX] += weight*( s[2][a][b] - s[0][a][b] );
      g[IY] += weight*( s[a][2][b] - s[a][0][b] );
      g[IZ] += weight*( s[a][b][2] - s[a][b][0] );
    }
    const real_t g_norm = Kokkos::sqrt( g[IX]*g[IX] + g[IY]*g[IY] + g[IZ]*g[IZ] );
    if( g_norm <= 1e-12 )
      return {};
    for( int a=0; a<3; a++ )
      p.n[a] = g[a]/g_norm;

    // Curvature : second derivatives H projected on the plane tangent to the interface
    const real_t Hxx = s[2][1][1] - 2*C + s[0][1][1];
    const real_t Hyy = s[1][2][1] - 2*C + s[1][0][1];
    const real_t Hzz = s[1][1][2] - 2*C + s[1][1][0];
    const real_t Hxy = 0.25*( s[2][2][1] - s[2][0][1] - s[0][2][1] + s[0][0][1] );
    const real_t Hxz = 0.25*( s[2][1][2] - s[2][1][0] - s[0][1][2] + s[0][1][0] );
    const real_t Hyz = 0.25*( s[1][2][2] - s[1][2][0] - s[1][0][2] + s[1][0][0] );
    const pos_t& n = p.n;
    const pos_t Hn{ Hxx*n[IX] + Hxy*n[IY] + Hxz*n[IZ],
                    Hxy*n[IX] + Hyy*n[IY] + Hyz*n[IZ],
                    Hxz*n[IX] + Hyz*n[IY] + Hzz*n[IZ] };
    const real_t nHn = n[IX]*Hn[IX] + n[IY]*Hn[IY] + n[IZ]*Hn[IZ];
    auto curvature = [&]( real_t H_ab, int a, int b ) -> real_t
    {
      const real_t K_ab = ( H_ab - n[a]*Hn[b] - n[b]*Hn[a] + n[a]*n[b]*nHn ) / g_norm;
      return Kokkos::fmax( -2.0, Kokkos::fmin( 2.0, K_ab ) );
    };
    p.K[0] = curvature( Hxx, IX, IX );
    p.K[1] = curvature( Hyy, IY, IY );
    p.K[2] = curvature( Hzz, IZ, IZ );
    p.K[3] = curvature( Hxy, IX, IY );
    p.K[4] = curvature( Hxz, IX, IZ );
    p.K[5] = curvature( Hyz, IY, IZ );

    // d is such that the average of the profile (at the Gauss points) is the value of the cell
    // Newton-Raphson, always in double : single precision is not enough for the tolerance
    const int nb_points = (ndim == 3) ? 8 : 4;
    double d = Kokkos::atanh( 2.0*C-1 )/beta2 - ( p.K[0]+p.K[1]+p.K[2] )/24;
    double error = 1;
    for( int iter=0; iter<6; iter++ )
    {
      error = -C;
      double derivative = 0;
      for( int i=0; i<nb_points; i++ )
      {
        const double t = Kokkos::tanh( beta2*( p.P({gauss(i%2), gauss(i/2%2), gauss(i/4)}) + d ) );
        error += 0.5*(1+t)/nb_points;
        derivative += 0.5*beta2*(1-t*t)/nb_points;
      }
      if( Kokkos::fabs(error) < 1e-10 )
        break;
      d -= Kokkos::fmax( -2.0, Kokkos::fmin( 2.0, error/derivative ) );
    }
    if( !(Kokkos::fabs(error) < 1e-8) ) // Not converged
      return {};
    p.d = d;

    return p;
  }

  /**
   * Average of a profile over the face at the left (side=-1) or at the right (side=1) of the cell
   * @param shift distance traveled by the gas during dt/2, in units of the cell size.
   *              The value at the face is the one of the gas that crosses it at dt/2
   **/
  KOKKOS_INLINE_FUNCTION
  real_t face_value( const Profile& p, ComponentIndex3D dir, int side, const pos_t& shift ) const
  {
    const int nb_points = !is_QQ() ? 1 : (ndim == 2) ? 2 : 4; // Gauss points. The profile is uniform on the face in 1D
    real_t sum = 0;
    for( int i=0; i<nb_points; i++ )
    {
      pos_t x;
      x[dir] = 0.5*side;
      x[dir==IX ? IY : IX] = gauss(i%2);
      x[dir==IZ ? IY : IZ] = gauss(i/2);
      for( int c=0; c<3; c++ )
        x[c] = Kokkos::fmax( -0.5, Kokkos::fmin( 0.5, x[c]-shift[c] ) );
      sum += p.value(x);
    }
    return sum/nb_points;
  }

  /**
   * Limit the value at a face : it must be above the minimum of the profile, and the gas that stays in the cell must stay
   * between the bounds of the profile
   *
   * With THINC_1D, the profile along a direction ignores the gas that goes out along the other ones : without this,
   * the density can be negative in supersonic flows. This is not in the original scheme.
   *
   * @param q_face, q values at the face and in the cell
   * @param outflow fraction of the cell that goes out during dt, through all the faces
   **/
  KOKKOS_INLINE_FUNCTION
  real_t limit_outflow( real_t q_face, const Profile& p, real_t q, real_t outflow ) const
  {
    if( is_QQ() || outflow == 0 )
      return q_face;

    const real_t qmax = p.qmin + p.dq;
    const real_t lower = Kokkos::fmax( p.qmin, qmax - (qmax-q)/outflow );
    const real_t upper = p.qmin + (q-p.qmin)/outflow;
    return Kokkos::fmax( lower, Kokkos::fmin( upper, q_face ) );
  }

  /**
   * Jump at the face between two cells with profiles pL and pR. THINC must only be used if it reduces the jump (BVD)
   * @param qL_slope, qR_slope values at the face reconstructed with slopes, for the cells without profile
   **/
  KOKKOS_INLINE_FUNCTION
  real_t face_jump( const Profile& pL, const Profile& pR, ComponentIndex3D dir, real_t qL_slope, real_t qR_slope ) const
  {
    const real_t qL = pL.is_valid() ? face_value( pL, dir,  1, pos_t{} ) : qL_slope;
    const real_t qR = pR.is_valid() ? face_value( pR, dir, -1, pos_t{} ) : qR_slope;
    return Kokkos::fabs( qR-qL );
  }

  /**
   * Write the density of a cell in Rho, to use fit_rho() and reconstruct_rho()
   * @param is_valid false if the cell is not at the AMR level of the block, or is outside of the domain. THINC is then
   *                 disabled in its neighbors. It only depends on the position of the cells : two blocks compute the
   *                 same flux at their interface
   **/
  template< typename PrimState >
  KOKKOS_INLINE_FUNCTION
  void set_rho( const PatchArray& Rho, const CellIndex& iCell, const PrimState& q, bool is_valid ) const
  {
    if constexpr( THINC_PrimState<PrimState> )
      Rho.at(iCell, 0) = is_valid ? q.rho : -1; // There is no profile next to a negative value, see has_profile()
  }

  /// Fit the profile of the density in a cell and write it in Profiles (THINC_QQ only)
  KOKKOS_INLINE_FUNCTION
  void fit_rho( const PatchArray& Rho, const PatchArray& Profiles, const CellIndex& iCell_Profiles ) const
  {
    // Skip the ghosts on the edges and corners of the block : they have no face in common with it
    auto is_ghost = []( uint32_t i, uint32_t size ) { return i == 0 || i == size-1; };
    if( is_ghost( iCell_Profiles.i(), iCell_Profiles.bx() ) + is_ghost( iCell_Profiles.j(), iCell_Profiles.by() )
      + ( ndim == 3 && is_ghost( iCell_Profiles.k(), iCell_Profiles.bz() ) ) > 1 )
      return;

    ForeachCell::SearchMode_local search_local( ForeachCell::SearchMode_local::ASSERT );
    const CellIndex iCell_Rho = Rho.getShape().convert_index( iCell_Profiles, search_local );
    Profile p = fit_QQ( [&]( int i, int j, int k ) { return Rho.at( iCell_Rho + offset_t{i,j,k}, 0 ); } );
    stored_profile( Profiles, iCell_Profiles ) = p.stored_vars();
  }

  /**
   * Reconstruct the density at the face between iCell_L and its right neighbor along dir
   * @param Rho, iCell_L density of the cells written by set_rho(), and index of the left cell in this array
   * @param Profiles written by fit_rho() (THINC_QQ only)
   * @param dtdx dt / size of the cells in each direction
   * @param qL0, qR0 states of the left and right cells
   * @param qL, qR states at the face, reconstructed with the slopes. THINC replaces their density
   * @returns true if THINC was used, false if qL and qR were not modified
   **/
  template< typename PrimState >
  KOKKOS_INLINE_FUNCTION
  bool reconstruct_rho( const PatchArray& Rho, const PatchArray& Profiles, const CellIndex& iCell_L,
                        ComponentIndex3D dir, const pos_t& dtdx,
                        const PrimState& qL0, const PrimState& qR0, PrimState& qL, PrimState& qR ) const
  {
    if constexpr( !THINC_PrimState<PrimState> )
      return false;
    else
    {
      real_t jump = Kokkos::fabs( qR.rho-qL.rho );
      if( jump == 0 || !is_contact( qL0, qR0, dir ) )
        return false;

      // Keep the profiles with the smallest jump
      Profile pL, pR;
      bool use_thinc = false;
      auto try_profiles = [&]( const Profile& pL_try, const Profile& pR_try )
      {
        const real_t jump_try = face_jump( pL_try, pR_try, dir, qL.rho, qR.rho );
        if( jump_try < jump )
        {
          jump = jump_try;
          pL = pL_try;
          pR = pR_try;
          use_thinc = true;
        }
      };

      offset_t off{}; off[dir] = 1;
      const CellIndex iCell_R = iCell_L + off;
      if( is_QQ() )
        try_profiles( read_profile( Profiles, iCell_L ), read_profile( Profiles, iCell_R ) );
      else
      {
        const real_t rho_R = Rho.at( iCell_R + off, 0 ); // Right neighbor of the right cell
        off[dir] = -1;
        const real_t rho_L = Rho.at( iCell_L + off, 0 ); // Left neighbor of the left cell
        const real_t rhoL0 = Rho.at( iCell_L, 0 ), rhoR0 = Rho.at( iCell_R, 0 );
        for( real_t beta : {beta1, beta2} )
          try_profiles( fit_1D( rho_L, rhoL0, rhoR0, dir, beta ), fit_1D( rhoL0, rhoR0, rho_R, dir, beta ) );
      }

      if( use_thinc )
      {
        qL.rho = face_rho( Rho, iCell_L, pL, dir,  1, dtdx, qL0, qL.rho );
        qR.rho = face_rho( Rho, iCell_R, pR, dir, -1, dtdx, qR0, qR.rho );
      }
      return use_thinc;
    }
  }

  /// Check if the neighbor of a cell at this offset is needed to fit its profile, for the faces along dir
  KOKKOS_INLINE_FUNCTION
  bool in_stencil( const offset_t& off, ComponentIndex3D dir ) const
  {
    if( is_QQ() )
      return ndim == 3 || off[IZ] == 0;
    return off[IX]*off[IX] + off[IY]*off[IY] + off[IZ]*off[IZ] == off[dir]*off[dir];
  }

  /// Slope from the differences with the left and right neighbors
  KOKKOS_INLINE_FUNCTION
  static real_t minmod( real_t dqm, real_t dqp )
  {
    if( dqm * dqp <= 0 )
      return 0;
    return Kokkos::fabs(dqp) > Kokkos::fabs(dqm) ? dqm : dqp;
  }

  real_t beta1 = 0, beta2 = 0; // thinc_beta and thinc_beta2

private:
  THINCType type;
  int ndim;
  real_t contact_eps = 0, shock_pjump = 0; // See is_contact()

  /// Position of the 2 Gauss points along a direction : +-1/(2*sqrt(3))
  KOKKOS_INLINE_FUNCTION
  static real_t gauss( int i )
  {
    return (i == 0) ? -0.2886751345948129 : 0.2886751345948129;
  }

  /// Check if there is an interface in a cell with value q, between neighbors with values from qmin to qmax
  KOKKOS_INLINE_FUNCTION
  static bool has_profile( real_t q, real_t qmin, real_t qmax )
  {
    const real_t dq = qmax-qmin;
    return qmin >= 0 && dq > 1e-12*qmax && q-qmin > 1e-4*dq && qmax-q > 1e-4*dq;
  }

  KOKKOS_INLINE_FUNCTION
  Profile read_profile( const PatchArray& Profiles, const CellIndex& iCell_Rho ) const
  {
    ForeachCell::SearchMode_local search_local( ForeachCell::SearchMode_local::ASSERT );
    Profile p;
    p.beta = beta2;
    p.stored_vars() = stored_profile( Profiles, Profiles.getShape().convert_index( iCell_Rho, search_local ) );
    return p;
  }

  /**
   * Density of the gas of a cell that crosses its left (side=-1) or right (side=1) face at dt/2
   * @param p profile of the cell. If it is not valid, the slope is used
   * @param q0 state of the cell
   * @param rho_slope density at the face reconstructed with the slope
   * See reconstruct_rho() for the other parameters
   **/
  KOKKOS_INLINE_FUNCTION
  real_t face_rho( const PatchArray& Rho, const CellIndex& iCell, const Profile& p, ComponentIndex3D dir, int side,
                   const pos_t& dtdx, const PrimHydroState& q0, real_t rho_slope ) const
  {
    const pos_t shift{ 0.5*q0.u*dtdx[IX], 0.5*q0.v*dtdx[IY], 0.5*q0.w*dtdx[IZ] };
    if( is_QQ() && p.is_valid() )
      return face_value( p, dir, side, shift );

    // The slope and the 1D profile only depend on the position along dir : add the motion along the other directions
    real_t drho_transverse = 0;
    for( int a=0; a<ndim; a++ )
    {
      if( a == dir )
        continue;
      offset_t off_m{}; off_m[a] = -1;
      offset_t off_p{}; off_p[a] =  1;
      const real_t rho_m = Rho.at( iCell + off_m, 0 );
      const real_t rho_p = Rho.at( iCell + off_p, 0 );
      if( rho_m >= 0 && rho_p >= 0 ) // See set_rho()
        drho_transverse -= shift[a] * minmod( q0.rho-rho_m, rho_p-q0.rho );
    }

    if( p.is_valid() )
    {
      const real_t outflow = 2*( Kokkos::fabs(shift[IX]) + Kokkos::fabs(shift[IY]) + Kokkos::fabs(shift[IZ]) );
      return limit_outflow( face_value( p, dir, side, shift ) + drho_transverse, p, q0.rho, outflow );
    }

    const real_t x = Kokkos::fmax( -0.5, Kokkos::fmin( 0.5, 0.5*side - shift[dir] ) );
    const real_t slope = 2*side*( rho_slope-q0.rho );
    const real_t rho = q0.rho + x*slope + drho_transverse;
    return rho > 0 ? rho : q0.rho;
  }

  /**
   * Check if the jump between two cells is a contact discontinuity : not a shock, and the relative jump of pressure
   * is small compared to the one of density
   **/
  KOKKOS_INLINE_FUNCTION
  bool is_contact( const PrimHydroState& qL, const PrimHydroState& qR, ComponentIndex3D dir ) const
  {
    const real_t dp = Kokkos::fabs( qR.p-qL.p );
    const real_t p_min = Kokkos::fmin( qL.p, qR.p );
    const real_t du = (dir==IX) ? qR.u-qL.u : (dir==IY) ? qR.v-qL.v : qR.w-qL.w;
    const bool is_shock = dp > shock_pjump*p_min && du < 0;

    const real_t drho_rel = Kokkos::fabs( qR.rho-qL.rho ) / Kokkos::fmin( qL.rho, qR.rho );
    const bool is_isobaric = contact_eps <= 0 || dp <= Kokkos::fmax( contact_eps*drho_rel, 1e-6 )*p_min;

    return !is_shock && is_isobaric;
  }
};

} // namespace dyablo
