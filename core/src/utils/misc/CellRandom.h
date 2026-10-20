#pragma once

#include <Kokkos_Core.hpp>
#include <Kokkos_MathematicalFunctions.hpp>
#include <cstdint>

namespace dyablo { namespace rand {

/** Per-cell random stream, independent of execution order and backend.
 * Construct once per cell and step; repeated draws advance a private counter.
 * Block IDs are rank-local: streams are reproducible for a fixed mesh partition.
 * Use stream to distinguish MPI ranks or independent stochastic processes.
 */
class CellRandom
{
public:
  template<class CellIndex>
  KOKKOS_INLINE_FUNCTION
  CellRandom(uint64_t step, const CellIndex& cell, uint64_t stream = 0)
    : key(mix(step))
  {
    key = mix(key ^ stream);
    key = mix(key ^ cell.iOct().iOct);
    key = mix(key ^ cell.i());
    key = mix(key ^ cell.j());
    key = mix(key ^ cell.k());
  }

  KOKKOS_INLINE_FUNCTION
  uint64_t next_uint64()
  {
    return mix(key + uint64_t(0x9e3779b97f4a7c15ULL) * (++counter));
  }

  // Open interval (0,1), with exactly representable conversion on CPU and GPU.
  KOKKOS_INLINE_FUNCTION
  double drand()
  {
    return (double(next_uint64() >> 12) + 0.5) * 0x1p-52;
  }

  // Transcendental functions may round differently across backends.
  KOKKOS_INLINE_FUNCTION
  double normal()
  {
    const double u = drand();
    const double v = drand();
    return Kokkos::sqrt(-2.0 * Kokkos::log(u)) *
           Kokkos::cos(6.2831853071795864769 * v);
  }

private:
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
