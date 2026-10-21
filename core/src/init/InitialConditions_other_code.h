#pragma once

#include "InitialConditions_base.h"
#include "foreach_cell/ForeachCell_region.h"
#include "user_data/FieldAccessor.h"
#include "mpi/GhostCommunicator.h"
#include "refine_condition/RefineCondition_helper.h"
#include <algorithm>
#include <cmath>
#include <set>
#include <utility>
#include <vector>
#include <limits>
#include <exception>
#include <string>
#include <functional>
#include <type_traits>

namespace dyablo {
namespace other_code {

// Input chunks use one row per source and one column per coordinate/quantity.
using pos_t = Kokkos::Array<real_t, 3>;
using Chunk_h = Kokkos::View<real_t**, Kokkos::LayoutRight, Kokkos::HostSpace>;
using Chunk_d = Kokkos::View<real_t**, Kokkos::LayoutRight>;

/** Replayable, in-memory source. Only rank zero supplies chunks. Rows contain
 * (x,y,z,size,q0,...). Quantities are EXTENSIVE (mass, momentum, energy, ...),
 * in destination units; output fields are their densities per cell volume.
 * Convert RAMSES densities to cell integrals before supplying them.
 */
struct ArrayChunks
{
  std::vector<Chunk_h> chunks;

  std::size_t get_Nchunk() const
  {
    return chunks.size();
  }

  Chunk_h read_chunk(std::size_t i) const
  {
    return chunks.at(i);
  }
};

/** Axis-aligned cubic source cells: size is the full side length. */
struct AMRDepos_t
{
  KOKKOS_INLINE_FUNCTION
  real_t support_half_width(real_t size) const
  {
    return size / 2;
  }

  KOKKOS_INLINE_FUNCTION
  real_t compute_intersection_volume(pos_t d, pos_t cell, real_t size, int ndim) const
  {
    // Intersect each axis interval, then divide by the source volume.
    // Summing this fraction over a partition of the source gives one.
    real_t fraction = 1;
    for (int a = 0; a < ndim; ++a) {
      real_t lo = FMAX(-size / 2, d[a] - cell[a] / 2);
      real_t hi = FMIN(size / 2, d[a] + cell[a] / 2);
      fraction *= FMAX(real_t(0), hi - lo) / size;
    }

    return fraction;
  }

  KOKKOS_INLINE_FUNCTION
  real_t resolution(real_t size) const
  {
    return size;
  }
};

/** Gadget cubic spline, with size = compact support radius (not half-radius).
 * Integrates the normalized kernel with midpoint quadrature over the clipped
 * support bounding box. Increase Samples for accuracy; this is approximate,
 * and does not renormalize mass lost outside the physical domain. Fractions
 * are not discretely renormalized: even a fully contained source conserves
 * its integrals only to quadrature accuracy.
 */
template <int Samples = 8>
struct SPHDepos_t
{
  static_assert(Samples > 0, "Need positive quadrature order");
  KOKKOS_INLINE_FUNCTION
  real_t support_half_width(real_t size) const
  {
    return size;
  }

  KOKKOS_INLINE_FUNCTION
  real_t resolution(real_t size) const
  {
    return size / 2;
  }

  KOKKOS_INLINE_FUNCTION
  real_t compute_intersection_volume(pos_t d, pos_t cell, real_t h, int ndim) const
  {
    // Clip the quadrature domain to the intersection of the destination
    // cell and the kernel support box. Coordinates are relative to the source.
    pos_t lo{}, step{};
    real_t volume = 1;
    for (int a = 0; a < ndim; ++a) {
      lo[a] = FMAX(-h, d[a] - cell[a] / 2);
      real_t hi = FMIN(h, d[a] + cell[a] / 2);
      if (hi <= lo[a])
        return 0;
      step[a] = (hi - lo[a]) / Samples;
      volume *= step[a] / h;
    }

    // Evaluate the radial cubic spline at quadrature midpoints.
    real_t sum = 0;
    real_t inv_h = 1. / h;
    for (int k = 0; k < (ndim == 3 ? Samples : 1); ++k)
      for (int j = 0; j < Samples; ++j)
        for (int i = 0; i < Samples; ++i) {
          real_t x = (lo[0] + (i + .5) * step[0]) * inv_h;
          real_t y = (lo[1] + (j + .5) * step[1]) * inv_h;
          real_t z = ndim == 3 ? (lo[2] + (k + .5) * step[2]) * inv_h : 0;
          real_t q = Kokkos::sqrt(x * x + y * y + z * z);
          if (q < .5)
            sum += 1 - 6 * q * q + 6 * q * q * q;
          else if (q < 1)
            sum += 2 * (1 - q) * (1 - q) * (1 - q);
        }

    // Normalize the radial spline in two or three dimensions.
    return sum * volume *
           (ndim == 3 ? 8 / real_t(Kokkos::numbers::pi)
                      : 40 / real_t(7 * Kokkos::numbers::pi));
  }
};
} // namespace other_code

/** Two-pass importer. Source needs get_Nchunk() and replayable read_chunk(i)
 * returning a rank-2 Kokkos view. The explicit-source constructor needs no I/O.
 * The factory constructor additionally requires Source(ConfigMap&) and
 * Source::config_section, from which the ordered field list is read.
 * Depos_t policies return a dimensionless source fraction, despite the
 * historical compute_intersection_volume name, and a target resolution.
 * All ranks call init; chunks are broadcast from mesh communicator rank zero.
 * Nonperiodic clipping is used, even if the mesh has periodic boundaries.
 * Source items are parallelized; queries traverse the existing device AMR.
 * Each source visits an owned leaf cell at most once, and additions are atomic.
 */
template <class Source, class Depos_t = other_code::AMRDepos_t>
class InitialConditions_other_code : public InitialConditions
{
  ForeachCell& foreach_cell;
  Source source;
  Depos_t depos_t;
  std::vector<UserData::FieldAccessor_FieldInfo> fields;
  bool snap_to_amr_lattice;

  ForeachCell::CellMetaData geometry_metadata() const
  {
    if (!snap_to_amr_lattice) return foreach_cell.getCellMetaData();
    auto block = foreach_cell.blockSize();
    AMRBlockForeachCell_CData geometry{
        uint32_t(foreach_cell.getDim()), block[0], block[1], block[2],
        0, 0, 0, 1, 1, 1, 1};
    return ForeachCell::CellMetaData(geometry, foreach_cell.get_amr_mesh());
  }

  void normalize_amr_chunk(other_code::Chunk_h chunk) const
  {
    // Opt-in for aligned AMR input only. Recover its exact logical lattice
    // after physical-unit conversion; otherwise rounded shared faces produce
    // artificial overlaps, refinement and contamination by neighbouring cells.
    // Quantities remain physical integrals, unchanged by this coordinate map.
    auto physical = foreach_cell.getCellMetaData();
    auto lower = physical.getDomainLower();
    auto upper = physical.getDomainUpper();
    real_t length = upper[0] - lower[0];
    DYABLO_ASSERT_HOST_RELEASE(length > 0 && std::isfinite(length),
                               "AMR lattice requires a finite cubic domain");
    for (int a = 1; a < foreach_cell.getDim(); ++a)
      DYABLO_ASSERT_HOST_RELEASE(upper[a] - lower[a] == length,
                                 "AMR lattice requires a cubic domain");

    const real_t tolerance = 32 * std::numeric_limits<real_t>::epsilon();
    for (std::size_t i = 0; i < chunk.extent(0); ++i) {
      real_t width = chunk(i, 3) / length;
      real_t snapped = std::exp2(std::nearbyint(std::log2(width)));
      DYABLO_ASSERT_HOST_RELEASE(snapped > 0 && std::isfinite(snapped) &&
                                 FABS(width - snapped) <= tolerance * snapped,
                                 "Input width is not on the AMR lattice at row " << i);
      for (int a = 0; a < foreach_cell.getDim(); ++a) {
        real_t position = (chunk(i, a) - lower[a]) / length;
        real_t center = (std::nearbyint(position / snapped - .5) + .5) * snapped;
        DYABLO_ASSERT_HOST_RELEASE(std::isfinite(center) &&
            FABS(position - center) <= tolerance * FMAX(real_t(1), FABS(position)),
            "Input center is not on the AMR lattice at row " << i << ", axis " << a);
        chunk(i, a) = center;
      }
      chunk(i, 3) = snapped;
    }
  }

  KOKKOS_INLINE_FUNCTION
  static real_t support_half_width(const Depos_t& policy, real_t size)
  {
    // Policies may provide their exact support box. Retain the documented
    // conservative bound for custom policies implementing only the old API.
    if constexpr (requires { policy.support_half_width(size); }) {
      return policy.support_half_width(size);
    } else {
      return size;
    }
  }

  // Factory-enabled sources declare their configuration section and accept
  // ConfigMap& in their constructor. Explicit in-memory sources can continue
  // to use the constructor taking a source object and a field mapping.
  static std::vector<UserData::FieldAccessor_FieldInfo> fields_from_config(ConfigMap& configMap)
  {
    auto names = configMap.getValue<std::vector<std::string>>(Source::config_section, "fields");
    std::vector<UserData::FieldAccessor_FieldInfo> fields;
    for (const auto& name : names) {
      fields.push_back({name, VarIndex(fields.size())});
    }
    return fields;
  }

  static Depos_t depos_from_config(ConfigMap& configMap)
  {
    // Stateless policies need no configuration. A policy with parameters can
    // provide the same ConfigMap constructor as the source.
    if constexpr (std::is_constructible_v<Depos_t, ConfigMap&>) {
      return Depos_t(configMap);
    } else {
      return Depos_t{};
    }
  }

  void for_chunks(std::function<void(other_code::Chunk_d, int)> function)
  {
    // Every rank participates, even though only rank zero reads the source.
    // Broadcast validation failures before throwing, so peers do not hang
    // waiting for the next collective.
    const auto& comm = foreach_cell.get_amr_mesh().getMpiComm();
    const bool is_root = comm.MPI_Comm_rank() == 0;

    // Source methods may throw only on the reader rank. Propagate their
    // diagnostic first, then fail with the same release assertion on all ranks.
    auto check_source_error = [&](std::string error) {
      int length = std::min(error.size(), std::size_t(std::numeric_limits<int>::max()));
      comm.MPI_Bcast(&length, 1, 0);
      if (length != 0) {
        error.resize(length);
        comm.MPI_Bcast(error.data(), length, 0);
      }
      DYABLO_ASSERT_HOST_RELEASE(length == 0, error);
    };

    int Nchunk = 0;
    std::string error;
    if (is_root) {
      try {
        auto chunk_count = source.get_Nchunk();
        DYABLO_ASSERT_HOST_RELEASE(
            chunk_count <= std::size_t(std::numeric_limits<int>::max()),
            "External source has too many chunks: " << chunk_count);
        Nchunk = static_cast<int>(chunk_count);
      } catch (const std::exception& exception) {
        error = std::string("Cannot count external source chunks: ") + exception.what();
      } catch (...) {
        error = "Cannot count external source chunks: unknown non-standard exception";
      }
    }

    check_source_error(error);
    comm.MPI_Bcast(&Nchunk, 1, 0);

    // Stage one chunk at a time; the source must be replayable for both passes.
    for (int ichunk = 0; ichunk < Nchunk; ++ichunk) {
      other_code::Chunk_h chunk_host;
      int chunk_size = 0;
      const int Ncolumns = 4 + fields.size();
      if (is_root) {
        try {
          auto input = source.read_chunk(ichunk);
          DYABLO_ASSERT_HOST_RELEASE(input.extent(1) == std::size_t(Ncolumns),
              "External chunk has " << input.extent(1) << " columns; expected " << Ncolumns);
          DYABLO_ASSERT_HOST_RELEASE(
              input.extent(0) <= std::size_t(std::numeric_limits<int>::max() / Ncolumns),
              "External chunk is too large to broadcast: " << input.extent(0) << " rows");
          chunk_size = input.extent(0);
          chunk_host = other_code::Chunk_h("external chunk", chunk_size, Ncolumns);
          Kokkos::deep_copy(chunk_host, input);
          // Check values on the host before broadcasting the chunk.
          int invalid_entries = 0;
          Kokkos::parallel_reduce("verify_chunk",
            Kokkos::MDRangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Rank<2>>(
              {0, 0}, {chunk_size, Ncolumns}),
            [=](const int i, const int j, int& invalid_count) {
              if (!std::isfinite(chunk_host(i, j)) || chunk_host(i, 3) <= 0) {
                ++invalid_count;
              }
            }, invalid_entries);
          DYABLO_ASSERT_HOST_RELEASE(invalid_entries == 0,
              "External chunk must contain finite (x,y,z,positive size,quantities) rows");
          if (snap_to_amr_lattice) normalize_amr_chunk(chunk_host);
        } catch (const std::exception& exception) {
          error = "Cannot read external chunk " + std::to_string(ichunk) + ": " + exception.what();
        } catch (...) {
          error = "Cannot read external chunk " + std::to_string(ichunk) +
                  ": unknown non-standard exception";
        }
      }
      check_source_error(error);
      comm.MPI_Bcast(&chunk_size, 1, 0);
      if (!is_root)
        chunk_host = other_code::Chunk_h("external chunk", chunk_size, Ncolumns);

      comm.MPI_Bcast(chunk_host.data(), chunk_size * Ncolumns, 0);

      other_code::Chunk_d chunk_device("external chunk device", chunk_size,
                           Ncolumns);
      Kokkos::deep_copy(chunk_device, chunk_host);

      function(chunk_device, chunk_size);
      // The next iteration may release the views used by asynchronous kernels.
      Kokkos::fence();
    }
  }

public:
  // Standard InitialConditionsFactory signature. A specialization can be
  // registered directly, or used as a base with an inherited constructor.
  InitialConditions_other_code(ConfigMap& configMap, ForeachCell& cells, Timers&)
    : InitialConditions_other_code(cells, Source(configMap), fields_from_config(configMap),
          depos_from_config(configMap),
          configMap.getValue<bool>(Source::config_section, "snap_to_amr_lattice", false))
  {}

  InitialConditions_other_code(ForeachCell& cells, Source source,
                               std::vector<UserData::FieldAccessor_FieldInfo> fields,
                               Depos_t depos_t = {}, bool snap_to_amr_lattice = false)
      : foreach_cell(cells), source(std::move(source)), depos_t(depos_t),
        fields(std::move(fields)), snap_to_amr_lattice(snap_to_amr_lattice)
  {
    DYABLO_ASSERT_HOST_RELEASE(!this->fields.empty() && this->fields.size() <= 20,
                               "External initial conditions require 1 to 20 fields");

    std::set<std::string> names;
    std::set<int> ids;
    for (const auto& f : this->fields)
      DYABLO_ASSERT_HOST_RELEASE(
          !f.name.empty() && f.id >= 0 && f.id < 20 && names.insert(f.name).second &&
          ids.insert(f.id).second,
          "Invalid or duplicate external field name or id (ids must be in [0,20)): " << f.name);
  }

  void init(UserData& U) override
  {
    auto& mesh = foreach_cell.get_amr_mesh();
    const int ndim = foreach_cell.getDim();
    const auto policy = depos_t;

    /*******************************************************
     * Pass 1: create AMR structure
     ****************************************************** */
    // Union markers over ALL chunks before adapting. Refresh metadata after
    // every adaptation; never retain cell indices across mesh changes.
    for (int level = mesh.get_level_min(); level < mesh.get_level_max(); ++level) {
      auto cells = geometry_metadata();
      Kokkos::View<int*> markers("external refinement", mesh.getNumOctants());
      ForeachCell_region region_cells(foreach_cell, cells);

      for_chunks([&](other_code::Chunk_d chunk, int chunk_size) {
        region_cells.validate();
        // Source items are the outer parallel loop. Each item traverses local
        // blocks/cells in its support box, including mixed refinement levels.
        Kokkos::parallel_for("external refinement", chunk_size,
        KOKKOS_LAMBDA(const int i) {
          other_code::pos_t position = {chunk(i, 0), chunk(i, 1), chunk(i, 2)};
          real_t source_size = chunk(i, 3);

          region_cells.foreach_cell_in_cube(position, support_half_width(policy, source_size),
          [&](const ForeachCell::CellIndex& cell) {
            auto cell_size = cells.getCellSize(cell);
            bool refine = false;
            for (int a = 0; a < ndim; ++a) {
              refine |= cell_size[a] > policy.resolution(source_size);
            }
            if (refine) {
              Kokkos::atomic_exchange(&markers(cell.getOct()), 1);
            }
          });
        });
      });

      RefineCondition_utils::set_markers(mesh, markers);
      mesh.adapt();
      mesh.loadBalance();
    }

    /*******************************************************
     * Pass 2: actual depos_t on the final grid
     ****************************************************** */
    // Allocate only after refinement; cell indices and shapes from pass 1
    // no longer describe the adapted and load-balanced mesh.
    std::set<std::string> names;
    for (const auto& field : fields) {
      if (!U.has_field(field.name)) {
        names.insert(field.name);
      }
    }
    U.new_fields(names);
    U.backup_and_realloc();

    auto output = U.getAccessor(fields);
    auto cells = geometry_metadata();
    auto physical = foreach_cell.getCellMetaData();
    const real_t geometry_scale = snap_to_amr_lattice ?
        physical.getDomainUpper()[0] - physical.getDomainLower()[0] : real_t(1);
    const int Nquantities = fields.size();
    // at_ivar(q) follows accessor construction order, independently of the
    // named VarIndex IDs used by at(). This is also the chunk column order.

    // Clear once, then accumulate contributions from every source chunk.
    foreach_cell.foreach_cell("external zero", output.getShape(),
    KOKKOS_LAMBDA(const ForeachCell::CellIndex& cell) {
      for (int q = 0; q < Nquantities; ++q) {
        output.at_ivar(cell, q) = 0;
      }
    });

    ForeachCell_region region_cells(foreach_cell, cells);
    for_chunks([&](other_code::Chunk_d chunk, int chunk_size) {
      region_cells.validate();
      Kokkos::parallel_for("external deposition", chunk_size,
      KOKKOS_LAMBDA(const int i) {
        other_code::pos_t position = {chunk(i, 0), chunk(i, 1), chunk(i, 2)};
        real_t source_size = chunk(i, 3);

        region_cells.foreach_cell_in_cube(position, support_half_width(policy, source_size),
        [&](const ForeachCell::CellIndex& cell) {
          auto center = cells.getCellCenter(cell);
          auto cell_size = cells.getCellSize(cell);
          real_t cell_volume = 1;
          other_code::pos_t delta{};
          for (int a = 0; a < ndim; ++a) {
            cell_volume *= cell_size[a] * geometry_scale;
            delta[a] = center[a] - position[a];
          }

          // Input quantities are integrals, output fields are densities.
          // Several source items can overlap a cell, so all additions must be
          // atomic. Only owned leaf cells participate, never MPI ghost copies.
          real_t fraction = policy.compute_intersection_volume(
              delta, cell_size, source_size, ndim);
          real_t weight = fraction / cell_volume;
          for (int q = 0; q < Nquantities; ++q) {
            Kokkos::atomic_add(&output.at_ivar(cell, q), weight * chunk(i, 4 + q));
          }
        });
      });
    });

    // Populate ghost copies only after depos_t; they are never included
    // in the conservative sum over owned destination cells.
    int ghost_count = std::min({U.getShape().bx, U.getShape().by, uint32_t(4)});
    GhostCommunicator ghosts(mesh, U.getShape(), ghost_count);
    ghosts.exchange_ghosts(output);
  }
};
} // namespace dyablo
