#pragma once

#include "ForeachCell.h"
#include "morton_utils.h"

namespace dyablo {

/** Allocation-free device traversal of the owned leaf cells that overlap an
 * axis-aligned cube with positive volume.
 *
 * The cube is converted to a range of level_max block coordinates. A
 * (Morton prefix, level) cursor then walks the Morton-ordered local leaves of
 * the existing LightOctree: it descends while a region overlaps that range and
 * contains a local leaf, and otherwise advances to the next sibling, climbing
 * ancestors as needed. Each leaf has exactly one cursor position, so no cell
 * is visited twice.
 *
 * z is ignored in 2D, and there are no periodic images. Recreate the object
 * after any mesh change, as for other ForeachCell tools.
 */
class ForeachCell_region
{
public:
  using pos_t = ForeachCell::CellMetaData::pos_t;
  using CellIndex = ForeachCell::CellIndex;
  using index_t = Kokkos::Array<uint32_t, 3>;

  // `geometry` may use a different coordinate scale over the same mesh.
  ForeachCell_region(ForeachCell& foreach_cell, ForeachCell::CellMetaData geometry)
    : cells(geometry), block_size(foreach_cell.blockSize()),
      ndim(foreach_cell.getDim()), max_level(foreach_cell.get_amr_mesh().get_level_max())
  {
    auto normalized_size = cells.getLightOctree().getSize(max_level);
    auto cell_size = cells.getCellSize(LightOctree::level_t(max_level));
    for (int a = 0; a < 3; ++a) {
      block_count[a] = std::lround(1 / normalized_size[a]);
      block_width[a] = cell_size[a] * block_size[a];
    }
  }

  template <typename Function>
  KOKKOS_INLINE_FUNCTION
  void foreach_cell_in_cube(pos_t center, real_t half_width, const Function& function) const
  {
    // Inclusive range [first, last] of level_max blocks overlapped by the cube.
    auto lower = cells.getDomainLower();
    index_t first = {0, 0, 0}, last = {0, 0, 0};
    for (int a = 0; a < ndim; ++a) {
      if (!overlap((center[a] - half_width - lower[a]) / block_width[a],
                   (center[a] + half_width - lower[a]) / block_width[a],
                   block_count[a], first[a], last[a])) {
        return;
      }
      --last[a];
    }

    // Fast path: the last local leaf starting at or before `first` contains
    // the whole (aligned) range if it also contains `last`.
    uint32_t block = lower_bound_leaf(morton(first) + 1);
    if (block > 0 && morton(last) <= region_end(leaf_key(block - 1), leaf_level(block - 1))) {
      visit_block(block - 1, center, half_width, function);
      return;
    }

    const uint32_t nbOcts = cells.getLightOctree().getNumOctants();
    uint64_t prefix = 0;
    int level = 0;
    while (true) {
      uint32_t width = 1U << (max_level - level);
      index_t corner = {morton_extract_coord<IX>(3, prefix), morton_extract_coord<IY>(3, prefix),
                        morton_extract_coord<IZ>(3, prefix)};
      bool overlaps = true;
      for (int a = 0; a < ndim; ++a) {
        overlaps &= corner[a] <= last[a] && first[a] < corner[a] + width;
      }
      if (overlaps) {
        // Only owned leaves participate: a binary search also handles regions
        // whose octants live on another MPI rank.
        uint32_t block = lower_bound_leaf(prefix);
        if (block < nbOcts && leaf_key(block) <= region_end(prefix, level)) {
          if (leaf_level(block) > level) {
            // The first child shares its parent's key. advance() reaches the
            // other children once this child's subtree is finished.
            ++level;
            continue;
          }
          visit_block(block, center, half_width, function);
        }
      }
      if (!advance(prefix, level)) {
        return;
      }
    }
  }

private:
  ForeachCell::CellMetaData cells;
  index_t block_size;
  int ndim;
  int max_level;
  index_t block_count; // level_max blocks along each axis
  pos_t block_width;   // width of a level_max block

  /// Indices [begin, end) of the unit intervals of [0, count) that (lo, hi)
  /// overlaps with positive length. False if there are none.
  KOKKOS_INLINE_FUNCTION
  static bool overlap(real_t lo, real_t hi, uint32_t count, uint32_t& begin, uint32_t& end)
  {
    lo = FMAX(real_t(0), lo);
    hi = FMIN(real_t(count), hi);
    if (!(lo < hi)) {
      return false;
    }
    begin = uint32_t(lo);
    end = uint32_t(Kokkos::ceil(hi));
    return true;
  }

  KOKKOS_INLINE_FUNCTION
  static uint64_t morton(index_t i)
  {
    return compute_morton_key(i[0], i[1], i[2]);
  }

  /// Last level_max key of the region starting at `key` at `level`
  KOKKOS_INLINE_FUNCTION
  uint64_t region_end(uint64_t key, int level) const
  {
    return key | ((uint64_t(1) << 3 * (max_level - level)) - 1);
  }

  KOKKOS_INLINE_FUNCTION
  int leaf_level(uint32_t block) const
  {
    return cells.getLightOctree().getLevel({block, false});
  }

  KOKKOS_INLINE_FUNCTION
  uint64_t leaf_key(uint32_t block) const
  {
    auto coordinates = cells.getLightOctree().get_logical_coords({block, false});
    return morton({coordinates[0], coordinates[1], coordinates[2]}) << 3 * (max_level - leaf_level(block));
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
  bool advance(uint64_t& prefix, int& level) const
  {
    for (; level > 0; --level) {
      int shift = 3 * (max_level - level);
      // In 2D the four z=0 children are slots 0..3.
      if (((prefix >> shift) & 7U) + 1 < (1U << ndim)) {
        prefix += uint64_t(1) << shift;
        return true;
      }
      // Subtree finished: restore the parent's first key and climb.
      prefix &= ~(uint64_t(7) << shift);
    }
    return false;
  }

  template <typename Function>
  KOKKOS_INLINE_FUNCTION
  void visit_block(uint32_t block, pos_t center, real_t half_width, const Function& function) const
  {
    uint32_t bx = block_size[0], by = block_size[1], bz = block_size[2];
    CellIndex first_cell = {{block, false}, 0, 0, 0, 0, bx, by, bz};
    pos_t size = cells.getCellSize(first_cell);
    pos_t first_center = cells.getCellCenter(first_cell);
    index_t begin = {0, 0, 0};
    index_t end = block_size;
    for (int a = 0; a < ndim; ++a) {
      real_t corner = first_center[a] - size[a] / 2;
      if (!overlap((center[a] - half_width - corner) / size[a],
                   (center[a] + half_width - corner) / size[a],
                   block_size[a], begin[a], end[a])) {
        return;
      }
    }

    for (uint32_t k = begin[2]; k < end[2]; ++k)
    for (uint32_t j = begin[1]; j < end[1]; ++j)
    for (uint32_t i = begin[0]; i < end[0]; ++i) {
      function(CellIndex{{block, false}, i + bx * (j + by * k), i, j, k, bx, by, bz});
    }
  }
};
} // namespace dyablo
