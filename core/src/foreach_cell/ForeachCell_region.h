#pragma once

#include "ForeachCell.h"
#include "morton_utils.h"

#include <limits>
#include <stdexcept>

namespace dyablo {

/** Allocation-free device traversal of owned leaf cells intersecting a cube.
 * Uses the EXISTING Morton-ordered local leaves in LightOctree: the metadata
 * below only retains their shared handles. No AMR data is copied or indexed.
 * All searches, spatial rejection and cell callbacks run on the calling device.
 *
 * A (Morton prefix, level) cursor represents the pending spatial region. It
 * descends only if that region intersects the cube and contains local leaves.
 * After processing a leaf or rejecting a region, it advances to the next
 * sibling, climbing ancestors as necessary. Each leaf has exactly one cursor
 * position, so no cell can be visited twice. There is no recursion or stack.
 *
 * Positive-volume intersections only; z is ignored in 2D, without periodic
 * images. Recreate metadata after a mesh change, as for other ForeachCell tools.
 */
class ForeachCell_region
{
public:
  using pos_t = ForeachCell::CellMetaData::pos_t;
  using CellIndex = ForeachCell::CellIndex;

  struct QueryStats
  {
    std::size_t nodes = 0;
    std::size_t blocks = 0;
    std::size_t cells = 0;
    std::size_t cell_tests = 0;
  };

  explicit ForeachCell_region(ForeachCell& foreach_cell)
    : ForeachCell_region(foreach_cell, foreach_cell.getCellMetaData())
  {}

  // Allow a different coordinate scale over the SAME device-resident mesh.
  // This copies only metadata scalars and shared handles, never AMR arrays.
  ForeachCell_region(ForeachCell& foreach_cell, ForeachCell::CellMetaData geometry)
    : cells(geometry), block_size(foreach_cell.blockSize()),
      ndim(foreach_cell.getDim()), max_level(foreach_cell.get_amr_mesh().get_level_max()),
      mesh(&foreach_cell.get_amr_mesh()), topology_epoch(mesh->getTopologyEpoch())
  {
    // Only scalar checks here. In particular, no traversal, allocations,
    // device kernels, mirrors, or host copies of mesh arrays are needed.
    for (int a = 0; a < 3; ++a) {
      if (block_size[a] == 0) {
        throw std::invalid_argument("Region traversal requires nonzero block dimensions");
      }
    }
    uint64_t plane = uint64_t(block_size[0]) * block_size[1];
    if (plane > std::numeric_limits<uint32_t>::max() / block_size[2]) {
      throw std::invalid_argument("Region block cell count exceeds CellIndex precision");
    }
    // AMRmesh uses three interleaved coordinate bits even in 2D. Its supported
    // depth is 20; reject depths beyond the 21 bits per axis of morton_utils.
    if (max_level < 0 || max_level > 21) {
      throw std::invalid_argument("Region traversal exceeds 64-bit Morton precision");
    }

    // These depend only on scalar mesh geometry. Cache them once, especially
    // the reciprocal coarse-grid sizes otherwise recomputed at every node.
    finest_block_size = cells.getLightOctree().getSize(max_level);
    auto lower = cells.getDomainLower();
    auto upper = cells.getDomainUpper();
    auto smallest_cell = cells.getCellSize(max_level);
    point_lookup_safe = true;
    exact_cell_boundaries = true;
    for (int a = 0; a < ndim; ++a) {
      real_t length = upper[a] - lower[a];
      rounding_margin[a] = 16 * std::numeric_limits<real_t>::epsilon() *
                           (FABS(lower[a]) + FABS(upper[a]) + FABS(length));
      point_lookup_safe &= length > 0 && std::isfinite(length) &&
                           std::isfinite(rounding_margin[a]) &&
                           smallest_cell[a] >= std::numeric_limits<real_t>::min();
      // On a zero-origin binary lattice all intermediate centers and faces
      // are exactly representable. Then equality with a block face is safe:
      // the neighbouring cells only touch the cube, without overlapping it.
      // Keep the guard for other origins, nonbinary grids, and extreme scales.
      int exponent;
      exact_cell_boundaries &= point_lookup_safe && lower[a] == 0 &&
          (block_size[a] & (block_size[a] - 1)) == 0 &&
          std::frexp(upper[a], &exponent) == real_t(.5) &&
          std::frexp(finest_block_size[a], &exponent) == real_t(.5) &&
          upper[a] / smallest_cell[a] <=
              std::ldexp(real_t(1), std::numeric_limits<real_t>::digits - 1);
    }
  }

  void validate() const
  {
    if (topology_epoch != mesh->getTopologyEpoch()) {
      throw std::runtime_error("Refresh region metadata after adaptation or load balancing");
    }
  }

  template <typename Function>
  KOKKOS_INLINE_FUNCTION
  QueryStats foreach_cell_in_cube(pos_t center, real_t half_width, const Function& function) const
  {
    QueryStats stats;
    const auto& lmesh = cells.getLightOctree();
    if (!(half_width > 0) || lmesh.getNumOctants() == 0) {
      return stats;
    }
    for (int a = 0; a < ndim; ++a) {
      if (!Kokkos::isfinite(center[a])) {
        return stats;
      }
    }

    // Most small source cubes fit strictly inside one destination block. One
    // point lookup then replaces the walk from the root. Only accept a cube
    // separated from every block face by the roundoff guard, except where
    // the geometry guarantees exact shared faces. Remote centers and extreme
    // coordinates use the general walk below.
    uint32_t containing_block = block_containing_cube(center, half_width);
    if (containing_block < lmesh.getNumOctants()) {
      ++stats.nodes;
      visit_block(containing_block, center, half_width, function, stats);
      return stats;
    }

    uint64_t prefix = 0;
    int level = 0;
    bool done = false;
    while (!done) {
      ++stats.nodes;
      bool descend = false;
      if (intersects_region(prefix, level, center, half_width)) {
        // Only owned leaves participate. A binary search also handles regions
        // whose intermediate AMR octant lives on another MPI rank or is absent
        // locally: no remote position or parent/child lookup is performed.
        uint32_t block = lower_bound_leaf(prefix);
        int tail_bits = 3 * (max_level - level);
        uint64_t last = prefix | ((uint64_t(1) << tail_bits) - 1);
        if (block < lmesh.getNumOctants() && leaf_key(block) <= last) {
          if (int(lmesh.getLevel({block, false})) == level) {
            visit_block(block, center, half_width, function, stats);
          } else {
            descend = level < max_level;
          }
        }
      }

      if (descend) {
        // First child shares its parent's first key. The remaining children
        // will be reached by advance(), after this child's subtree is finished.
        ++level;
      } else {
        done = !advance(prefix, level);
      }
    }
    return stats;
  }

private:
  ForeachCell::CellMetaData cells;
  Kokkos::Array<uint32_t, 3> block_size;
  int ndim;
  int max_level;
  pos_t finest_block_size{};
  pos_t rounding_margin{};
  bool point_lookup_safe;
  bool exact_cell_boundaries;
  const AMRmesh* mesh;
  int topology_epoch;

  KOKKOS_INLINE_FUNCTION
  uint64_t leaf_key(uint32_t block) const
  {
    const auto& lmesh = cells.getLightOctree();
    auto coordinates = lmesh.get_logical_coords({block, false});
    int shift = 3 * (max_level - int(lmesh.getLevel({block, false})));
    return compute_morton_key(coordinates[0], coordinates[1], coordinates[2]) << shift;
  }

  KOKKOS_INLINE_FUNCTION
  uint32_t lower_bound_leaf(uint64_t key) const
  {
    uint32_t begin = 0, end = cells.getLightOctree().getNumOctants();
    while (begin < end) {
      uint32_t middle = begin + (end - begin) / 2;
      if (leaf_key(middle) < key) {
        begin = middle + 1;
      } else {
        end = middle;
      }
    }
    return begin;
  }

  KOKKOS_INLINE_FUNCTION
  uint32_t block_containing_cube(pos_t center, real_t radius) const
  {
    const auto& lmesh = cells.getLightOctree();
    uint32_t not_found = lmesh.getNumOctants();
    if (!point_lookup_safe || !Kokkos::isfinite(radius)) {
      return not_found;
    }
    auto lower = cells.getDomainLower();
    auto upper = cells.getDomainUpper();
    Kokkos::Array<uint32_t, 3> coordinate = {0, 0, 0};
    for (int a = 0; a < ndim; ++a) {
      real_t position = (center[a] - lower[a]) / (upper[a] - lower[a]);
      if (!(position > 0 && position < 1)) {
        return not_found;
      }
      coordinate[a] = uint32_t(position / finest_block_size[a]);
    }
    uint64_t key = compute_morton_key(coordinate[0], coordinate[1], coordinate[2]);
    // Search only owned leaves. The center may belong to a remote rank whose
    // octant is absent locally, with part of its support intersecting our mesh.
    uint32_t block = lower_bound_leaf(key + 1);
    if (block == 0) {
      return not_found;
    }
    --block;
    int tail_bits = 3 * (max_level - int(lmesh.getLevel({block, false})));
    uint64_t last = leaf_key(block) | ((uint64_t(1) << tail_bits) - 1);
    if (key > last) {
      return not_found;
    }

    CellIndex first = {{block, false}, 0, 0, 0, 0,
                       block_size[0], block_size[1], block_size[2]};
    auto size = cells.getCellSize(first);
    auto first_center = cells.getCellCenter(first);
    uint32_t bx = block_size[0], by = block_size[1], bz = block_size[2];
    CellIndex last_cell = {{block, false}, bx * by * bz - 1,
                           bx - 1, by - 1, bz - 1, bx, by, bz};
    auto last_center = cells.getCellCenter(last_cell);
    for (int a = 0; a < ndim; ++a) {
      real_t lo = first_center[a] - size[a] / 2;
      real_t hi = last_center[a] + size[a] / 2;
      if (exact_cell_boundaries) {
        if (difference_less_than(center[a], lo, radius) ||
            difference_less_than(hi, center[a], radius)) {
          return not_found;
        }
        continue;
      }
      // TwoDiff works for negative thresholds too. These strict comparisons
      // express lo + margin < center - radius, center + radius < hi - margin
      // without first forming the possibly overflowing/collapsed cube bounds.
      if (!difference_less_than(lo + rounding_margin[a], center[a], -radius) ||
          !difference_less_than(center[a], hi - rounding_margin[a], -radius)) {
        return not_found;
      }
    }
    return block;
  }

  KOKKOS_INLINE_FUNCTION
  bool advance(uint64_t& prefix, int& level) const
  {
    while (level > 0) {
      int shift = 3 * (max_level - level);
      uint32_t child = (prefix >> shift) & 7U;
      if (child + 1 < uint32_t(1 << ndim)) {
        prefix += uint64_t(1) << shift;
        return true;
      }
      // This subtree is finished. Restore its parent's first key and look for
      // that parent's next sibling. In 2D the four z=0 children are slots 0..3.
      prefix &= ~(uint64_t(7) << shift);
      --level;
    }
    // Never form a one-past-the-end key: the highest supported key is valid.
    return false;
  }

  // Exact floating-point endpoint difference comparison (TwoDiff). This avoids
  // overflow in center +/- radius and preserves tiny positive cubes on faces.
  KOKKOS_INLINE_FUNCTION
  static bool difference_less_than(real_t a, real_t b, real_t radius)
  {
    if (radius == std::numeric_limits<real_t>::infinity()) {
      return true;
    }
    real_t difference = a - b;
    if (difference != radius) {
      return difference < radius;
    }
    real_t b_virtual = a - difference;
    real_t a_virtual = difference + b_virtual;
    return (a - a_virtual) + (b_virtual - b) < 0;
  }

  KOKKOS_INLINE_FUNCTION
  bool intersects_region(uint64_t prefix, int level, pos_t center, real_t radius) const
  {
    auto lower = cells.getDomainLower();
    auto upper = cells.getDomainUpper();
    Kokkos::Array<uint32_t, 3> corner = {
        morton_extract_coord<IX>(3, prefix), morton_extract_coord<IY>(3, prefix),
        morton_extract_coord<IZ>(3, prefix)};
    for (int a = 0; a < ndim; ++a) {
      // Virtual ancestors below level_min also work for rectangular coarse
      // grids: their normalized extent can exceed one. Clip to the domain.
      real_t width = Kokkos::ldexp(finest_block_size[a], max_level - level);
      uint32_t coordinate = corner[a] >> (max_level - level);
      real_t lo = FMIN(real_t(1), coordinate * width);
      real_t hi = FMIN(real_t(1), (real_t(coordinate) + 1) * width);
      real_t length = upper[a] - lower[a];
      lo = lower[a] + lo * length;
      hi = lower[a] + hi * length;

      // Spatial rejection must be conservative with respect to the physical
      // centers/sizes computed by CellMetaData. Roundoff is allowed here only;
      // the final cell intersection below uses the unpadded cell endpoints.
      real_t padding = rounding_margin[a];
      if (!Kokkos::isfinite(padding)) {
        continue;
      }
      if (!difference_less_than(lo - padding, center[a], radius) ||
          !difference_less_than(center[a], hi + padding, radius)) {
        return false;
      }
    }
    return true;
  }

  template <typename Function>
  KOKKOS_INLINE_FUNCTION
  void visit_block(uint32_t block, pos_t center, real_t half_width,
                   const Function& function, QueryStats& stats) const
  {
    ++stats.blocks;
    uint32_t bx = block_size[0], by = block_size[1], bz = block_size[2];
    CellIndex first = {{block, false}, 0, 0, 0, 0, bx, by, bz};
    auto size = cells.getCellSize(first);
    if (bx == 1 && by == 1 && bz == 1) {
      // There is no cell range to search in a one-cell block. Evaluate its
      // endpoints once instead of running six single-element binary searches.
      auto position = cells.getCellCenter(first);
      for (int a = 0; a < ndim; ++a) {
        ++stats.cell_tests;
        if (!difference_less_than(position[a] - size[a] / 2, center[a], half_width) ||
            !difference_less_than(center[a], position[a] + size[a] / 2, half_width)) {
          return;
        }
      }
      ++stats.cells;
      function(first);
      return;
    }
    Kokkos::Array<uint32_t, 3> begin = {0, 0, 0};
    auto end = block_size;

    // A block is a Cartesian product of monotone cell intervals. Find the
    // intersecting interval on each axis instead of testing every block cell.
    // Use the actual metadata endpoints and TwoDiff comparisons: subtracting
    // center +/- radius first would lose sub-ULP cubes or overflow.
    for (int a = 0; a < ndim; ++a) {
      uint32_t low = 0, high = block_size[a];
      while (low < high) {
        ++stats.cell_tests;
        uint32_t middle = low + (high - low) / 2;
        auto position = cell_position_on_axis(block, a, middle);
        if (difference_less_than(center[a], position + size[a] / 2, half_width)) {
          high = middle;
        } else {
          low = middle + 1;
        }
      }
      begin[a] = low;

      high = block_size[a];
      while (low < high) {
        ++stats.cell_tests;
        uint32_t middle = low + (high - low) / 2;
        auto position = cell_position_on_axis(block, a, middle);
        if (difference_less_than(position - size[a] / 2, center[a], half_width)) {
          low = middle + 1;
        } else {
          high = middle;
        }
      }
      end[a] = low;
      if (begin[a] == end[a]) {
        return;
      }
    }

    for (uint32_t k = begin[2]; k < end[2]; ++k)
    for (uint32_t j = begin[1]; j < end[1]; ++j)
    for (uint32_t i = begin[0]; i < end[0]; ++i) {
      uint32_t index = i + bx * (j + by * k);
      CellIndex cell = {{block, false}, index, i, j, k, bx, by, bz};
      ++stats.cells;
      function(cell);
    }
  }

  KOKKOS_INLINE_FUNCTION
  real_t cell_position_on_axis(uint32_t block, int axis, uint32_t coordinate) const
  {
    Kokkos::Array<uint32_t, 3> p = {0, 0, 0};
    p[axis] = coordinate;
    uint32_t bx = block_size[0], by = block_size[1], bz = block_size[2];
    uint32_t index = p[0] + bx * (p[1] + by * p[2]);
    CellIndex cell = {{block, false}, index, p[0], p[1], p[2], bx, by, bz};
    return cells.getCellCenter(cell)[axis];
  }
};
} // namespace dyablo
