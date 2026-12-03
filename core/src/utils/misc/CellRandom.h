#pragma once

#include <Kokkos_Core.hpp>
#include <Kokkos_MathematicalFunctions.hpp>
#include <cstdint>
#include <string_view>


namespace dyablo { namespace rand {

/** Convenience function to generate a hash from a string.
  * This can e.g. be used to initializeXYZL one random number generator
  * per plugin (given the plugin name)

  * This implements the Fowler–Noll–Vo hash function
  * (https://en.wikipedia.org/wiki/Fowler%E2%80%93Noll%E2%80%93Vo_hash_function)
*/
inline uint64_t hash(const std::string_view s)
{
    uint64_t h = uint64_t(0xcbf29ce484222325ULL);
    for (unsigned char c : s)
        h = (h ^ c) * uint64_t(0x100000001b3ULL);
    return h;
}

/** Per-cell random stream, independent of execution order, backend and MPI partition.
 * Construct once per cell and step; repeated draws advance a private counter.
 * Keys use global integer cell coordinates at the cell's refinement level.
 * Use stream to distinguish independent stochastic processes, never MPI ranks.
 */
class CellRandom
{
public:
  KOKKOS_INLINE_FUNCTION
  CellRandom(uint64_t seed, uint64_t x, uint64_t y, uint64_t z,
             uint32_t level)
    : key(mix(seed))
  {
    initializeXYZL(x, y, z, level);
  }

  template<class CellIndex, class LightOctree>
  KOKKOS_INLINE_FUNCTION
  CellRandom(uint64_t seed, const CellIndex& cell, const LightOctree& mesh)
    : key(mix(seed))
  {
    const auto oct = mesh.get_logical_coords(cell.iOct());
    // Widen before multiplying: block coordinates and dimensions are uint32_t.
    initializeXYZL(uint64_t(oct[0]) * cell.bx() + cell.i(),
               uint64_t(oct[1]) * cell.by() + cell.j(),
               uint64_t(oct[2]) * cell.bz() + cell.k(),
               mesh.getLevel(cell.iOct()));
  }

  template<class ParticleIndex>
  KOKKOS_INLINE_FUNCTION
  CellRandom(uint64_t seed, const ParticleIndex& iPart)
  {
    key = mix(seed);
    key = mix(key ^ iPart);
  }

  KOKKOS_INLINE_FUNCTION
  uint64_t next_uint64()
  {
    // 0x9e3779b97f4a7c15 = 2^64 / golden_ratio, from SplitMix64
    return mix(key + uint64_t(0x9e3779b97f4a7c15ULL) * (++counter));
  }

  // Open interval (0,1), with exactly representable conversion on CPU and GPU.
  KOKKOS_INLINE_FUNCTION
  double drand()
  {
    return (double(next_uint64() >> 12) + 0.5) * 0x1p-52;
  }

  /** Draw from a unit-variance zero-mean normal distribution.
   *
   * NOTE: transcendental functions may round differently across backends.
  */

  KOKKOS_INLINE_FUNCTION
  double normal()
  {
    const double u = drand();
    const double v = drand();
    return Kokkos::sqrt(-2.0 * Kokkos::log(u)) *
           Kokkos::cos(2 * Kokkos::numbers::pi * v);
  }

  /** Draw from a Poisson distribution with mean lambda
   *
   * NOTE: for large values of lambda (>100), we instead draw
   * from a normal distribution for performance reasons.
  */
  KOKKOS_INLINE_FUNCTION
  int poisson(const double lambda)
  {
    constexpr double LAMBDA_THRESHOLD = 100.0;  // Threshold for switching to Gaussian approximation
    const double L = Kokkos::exp(-lambda);
    double p = 1.0;
    int k = 0;

    // Large values of lambda: use Gaussian approximation
    if (lambda > LAMBDA_THRESHOLD) {
      const double x = lambda + Kokkos::sqrt(lambda) * normal();
      return static_cast<std::int64_t>(Kokkos::max(0.0, Kokkos::round(x)));
    }

    // Small values of lambda: use Knuth's algorithm
    do {
        ++k;
        p *= drand();
    } while (p > L);

    return k - 1;
  }

private:
  KOKKOS_INLINE_FUNCTION
  void initializeXYZL(uint64_t x, uint64_t y, uint64_t z, uint32_t level)
  {
    key = mix(key ^ x);
    key = mix(key ^ y);
    key = mix(key ^ z);
    key = mix(key ^ level);
  }

  // SplitMix64's unsigned integer mixer; overflow is intentional and defined.
  KOKKOS_INLINE_FUNCTION
  static uint64_t mix(uint64_t x)
  {
    x = (x ^ (x >> 30)) * uint64_t(0xbf58476d1ce4e5b9ULL);
    x = (x ^ (x >> 27)) * uint64_t(0x94d049bb133111ebULL);
    return x ^ (x >> 31);
  }

  uint64_t key;
  uint64_t counter = 0;
};

}} // namespace dyablo::rand
