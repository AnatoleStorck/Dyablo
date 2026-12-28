/**
 * Test the THINC profiles used to reconstruct the density and the passive scalars (hyperbolic/scheme/THINC.h)
 *
 * - average : the average of a profile over the cell must be the value of the cell
 * - bounds : a profile must stay between the values of the neighbors
 * - symmetry : mirroring or swapping the axes of the neighborhood must do the same to the profile
 * - no_profile : cells with no interface, or next to an invalid cell (negative value), must not have a profile
 **/
#include "gtest/gtest.h"

#include "hyperbolic/scheme/THINC.h"

#include <random>

namespace dyablo {

namespace {

constexpr real_t gauss = 0.2886751345948129; // 1/(2*sqrt(3))

using Neighborhood = std::array<real_t, 27>;

THINC make_thinc( int ndim, const std::string& type )
{
  ConfigMap configMap( "[mesh]\nndim=" + std::to_string(ndim) + "\n[hydro]\nthinc=" + type + "\n" );
  return THINC( configMap, "hydro" );
}

THINC::Profile fit_1D( real_t qL, real_t qC, real_t qR, ComponentIndex3D dir )
{
  return make_thinc( 3, "1D" ).fit_1D( qL, qC, qR, dir, 1.6 );
}

THINC::Profile fit_QQ( int ndim, const Neighborhood& q )
{
  return make_thinc( ndim, "QQ" ).fit_QQ( [&]( int i, int j, int k ) { return q[(i+1) + 3*(j+1) + 9*(k+1)]; } );
}

// Neighborhood of an interface between values 1 and 100 with a random position, normal and curvature, with some noise
Neighborhood random_interface( int ndim, std::mt19937& gen )
{
  std::uniform_real_distribution<real_t> u(-1, 1);
  const real_t n[3] = { u(gen), u(gen), ndim == 3 ? u(gen) : 0 };
  const real_t d = 0.5*u(gen), curvature = 0.3*u(gen);
  Neighborhood q;
  for( int k=-1; k<=1; k++ )
  for( int j=-1; j<=1; j++ )
  for( int i=-1; i<=1; i++ )
  {
    const real_t P = n[0]*i + n[1]*j + n[2]*k + curvature*(i*i + j*j + (ndim==3)*k*k) + d;
    q[(i+1) + 3*(j+1) + 9*(k+1)] = 1 + 99*0.5*(1 + std::tanh(2*P)) + 0.1*u(gen);
  }
  return q;
}

} // namespace

TEST( Test_THINC, average_1D )
{
  std::mt19937 gen(42);
  std::uniform_real_distribution<real_t> u(0, 1);
  for( int n=0; n<1000; n++ )
  {
    const real_t qL = u(gen), qR = u(gen), qC = qL + (0.001 + 0.998*u(gen))*(qR-qL);
    const THINC::Profile p = fit_1D( qL, qC, qR, IY );
    ASSERT_TRUE( p.is_valid() );

    constexpr int N = 1000;
    real_t average = 0;
    for( int i=0; i<N; i++ )
    {
      const real_t q = p.value( {0, (i+0.5)/N - 0.5, 0} );
      ASSERT_GE( q, std::min(qL, qR) );
      ASSERT_LE( q, std::max(qL, qR) );
      average += q/N;
    }
    EXPECT_NEAR( average, qC, 1e-6 );
  }
}

TEST( Test_THINC, average_QQ )
{
  std::mt19937 gen(42);
  for( int ndim : {2, 3} )
  {
    int nb_valid = 0;
    for( int n=0; n<1000; n++ )
    {
      const Neighborhood q = random_interface( ndim, gen );
      const THINC::Profile p = fit_QQ( ndim, q );
      if( !p.is_valid() )
        continue;
      nb_valid++;

      // The average is computed at the Gauss points
      real_t average = 0;
      for( int c=0; c<8; c++ )
        average += p.value( {(c&1) ? gauss : -gauss, (c&2) ? gauss : -gauss, (c&4) ? gauss : -gauss} )/8;
      EXPECT_NEAR( average, q[13], 1e-6*p.dq );
      EXPECT_GE( p.qmin, 0 );
      EXPECT_LE( p.qmin + p.dq, 100.2 );
    }
    EXPECT_GT( nb_valid, 900 );
  }
}

TEST( Test_THINC, symmetry_QQ )
{
  std::mt19937 gen(42);
  std::uniform_real_distribution<real_t> u(-0.5, 0.5);
  for( int ndim : {2, 3} )
    for( int n=0; n<100; n++ )
    {
      const Neighborhood q = random_interface( ndim, gen );
      Neighborhood q_mirror, q_swap;
      for( int k=0; k<3; k++ )
      for( int j=0; j<3; j++ )
      for( int i=0; i<3; i++ )
      {
        q_mirror[(2-i) + 3*j + 9*k] = q[i + 3*j + 9*k];
        q_swap[j + 3*i + 9*k] = q[i + 3*j + 9*k];
      }
      const THINC::Profile p = fit_QQ( ndim, q ), p_mirror = fit_QQ( ndim, q_mirror ), p_swap = fit_QQ( ndim, q_swap );
      const real_t x = u(gen), y = u(gen), z = ndim==3 ? u(gen) : 0;
      ASSERT_EQ( p.is_valid(), p_mirror.is_valid() );
      ASSERT_EQ( p.is_valid(), p_swap.is_valid() );
      EXPECT_NEAR( p.value({x, y, z}), p_mirror.value({-x, y, z}), 1e-6*p.dq );
      EXPECT_NEAR( p.value({x, y, z}), p_swap.value({y, x, z}), 1e-6*p.dq );
    }
}

TEST( Test_THINC, no_profile )
{
  EXPECT_TRUE( fit_1D( 1, 2, 4, IX ).is_valid() );
  EXPECT_FALSE( fit_1D( 1, 1, 1, IX ).is_valid() );  // Uniform
  EXPECT_FALSE( fit_1D( 1, 3, 2, IX ).is_valid() );  // Extremum
  EXPECT_FALSE( fit_1D( -1, 1, 2, IX ).is_valid() ); // Invalid neighbor

  std::mt19937 gen(42);
  Neighborhood q = random_interface( 3, gen );
  ASSERT_TRUE( fit_QQ( 3, q ).is_valid() );
  q[0] = -1; // Invalid neighbor
  EXPECT_FALSE( fit_QQ( 3, q ).is_valid() );
  q.fill( 1 ); // Uniform
  EXPECT_FALSE( fit_QQ( 3, q ).is_valid() );
  q[13] = 2; // Extremum
  EXPECT_FALSE( fit_QQ( 3, q ).is_valid() );
}

} // namespace dyablo
