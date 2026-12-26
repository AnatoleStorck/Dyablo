#pragma once

#include "InitialConditions_base.h"
#include "amr/MapUserData.h"
#include "foreach_cell/ForeachCell_region.h"
#include "user_data/FieldAccessor.h"
#include "mpi/GhostCommunicator.h"
#include "passive_scalars/passive_scalar_type.h"
#include "refine_condition/RefineCondition_helper.h"

namespace dyablo {
namespace other_code {

using pos_t = Kokkos::Array<real_t, 3>;
// One row per source: (x, y, z, size, q0, q1, ...)
using Chunk_h = Kokkos::View<real_t**, Kokkos::LayoutRight, Kokkos::HostSpace>;
using Chunk_d = Kokkos::View<real_t**, Kokkos::LayoutRight>;

/** How a source spreads over destination cells. `size` is the side length of
 * an axis-aligned cubic AMR cell (amr), or the compact support radius h of a
 * Gadget cubic-spline kernel (sph).
 */
struct Deposition
{
  bool sph = false;

  KOKKOS_INLINE_FUNCTION
  real_t support_half_width(real_t size) const
  {
    return sph ? size : size / 2;
  }

  /// Destination cells larger than this are refined
  KOKKOS_INLINE_FUNCTION
  real_t resolution(real_t size) const
  {
    return sph ? size / 2 : size;
  }

  /// Fraction of the source integral in a cell of size `cell` whose center is
  /// at offset `d` from the source. Over a partition of the source support it
  /// sums to one for amr, and to one up to quadrature accuracy for sph.
  KOKKOS_INLINE_FUNCTION
  real_t fraction(pos_t d, pos_t cell, real_t size, int ndim) const
  {
    // Clip the cell to the support box, in units of the support half-width.
    real_t r = support_half_width(size);
    pos_t lo{}, width{};
    real_t volume = 1;
    for (int a = 0; a < ndim; ++a) {
      lo[a] = FMAX(real_t(-1), (d[a] - cell[a] / 2) / r);
      width[a] = FMIN(real_t(1), (d[a] + cell[a] / 2) / r) - lo[a];
      if (width[a] <= 0) return 0;
      volume *= width[a];
    }
    if (!sph) return volume / (1 << ndim); // the source cube has volume 2^ndim

    // Midpoint quadrature of the normalized radial spline over the clipped box.
    constexpr int N = 2;
    real_t sum = 0;
    for (int k = 0; k < (ndim == 3 ? N : 1); ++k)
    for (int j = 0; j < N; ++j)
    for (int i = 0; i < N; ++i) {
      real_t x = lo[0] + (i + .5) * width[0] / N;
      real_t y = lo[1] + (j + .5) * width[1] / N;
      real_t z = ndim == 3 ? lo[2] + (k + .5) * width[2] / N : 0;
      real_t q = Kokkos::sqrt(x * x + y * y + z * z);
      sum += q < .5 ? 1 - 6 * q * q + 6 * q * q * q : q < 1 ? 2 * (1 - q) * (1 - q) * (1 - q) : 0;
    }
    real_t norm = ndim == 3 ? 8 / real_t(Kokkos::numbers::pi) : 40 / (7 * real_t(Kokkos::numbers::pi));
    return norm * volume * sum / (ndim == 3 ? N * N * N : N * N);
  }

  KOKKOS_INLINE_FUNCTION
  real_t cell_average_weight(pos_t d, pos_t cell, real_t size, int ndim) const
  {
    real_t source_volume = 1;
    real_t destination_volume = 1;
    for (int idim = 0; idim < ndim; ++idim) {
      source_volume *= size;
      destination_volume *= cell[idim];
    }
    return fraction(d, cell, size, ndim) * source_volume / destination_volume;
  }
};
} // namespace other_code

/** Two-pass importer of external ("other code") data.
 *
 * Source must provide Source(ConfigMap&), Source::config_section, get_Nchunk()
 * and a replayable read_chunk(i) returning a new other_code::Chunk_h of at most
 * INT_MAX / (4 + Nfields) rows. In AMR mode, quantities are cell-averaged
 * primitive values (density, momentum density, energy density, ...) in
 * destination units; each source value is assumed uniform over its source cell.
 *
 * Pass 1 refines every cell overlapping a source until it is no coarser than
 * the source resolution; pass 2 deposits each source on the owned leaf cells
 * it overlaps. Only rank zero reads; chunks are broadcast to all ranks.
 * Nonperiodic clipping is used, even if the mesh has periodic boundaries.
 *
 * Configuration in [Source::config_section]:
 * - fields: output field names, in the order of the quantity columns
 * - deposition: amr (default) or sph, see other_code::Deposition
 * - snap_to_amr_lattice (default true for amr, must be false for sph): snap
 *   rows to the exact AMR lattice of a cubic domain, see snap_chunk()
 *
 * Existing fields are remapped across mesh adaptation using the configured
 * amr/remap strategy; imported quantities are then added to those fields.
 * Existing particles are redistributed after adaptation and load balancing.
 */
template <class Source>
class InitialConditions_other_code : public InitialConditions
{
  ForeachCell& foreach_cell;
  Source source;
  std::unique_ptr<MapUserData> mapUserData;
  std::vector<UserData::FieldAccessor_FieldInfo> fields;
  std::set<std::string> passive_scalars;
  other_code::Deposition deposition;
  bool snap_to_amr_lattice;

public:
  InitialConditions_other_code(ConfigMap& configMap, ForeachCell& foreach_cell, Timers& timers)
    : foreach_cell(foreach_cell),
      source(configMap),
      mapUserData(MapUserDataFactory::make_instance(
          configMap.getValue<std::string>("amr", "remap", "MapUserData_mean"),
          configMap, foreach_cell, timers)),
      passive_scalars(get_passive_scalars(configMap))
  {
    const std::string section = Source::config_section;
    auto names = configMap.getValue<std::vector<std::string>>(section, "fields");
    DYABLO_ASSERT_HOST_RELEASE(std::set<std::string>(names.begin(), names.end()).size() == names.size(),
                               "Duplicate field name in " << section << "/fields");
    for (const auto& name : names) {
      fields.push_back({name, VarIndex(fields.size())});
    }

    auto deposition_name = configMap.getValue<std::string>(section, "deposition", "amr");
    DYABLO_ASSERT_HOST_RELEASE(deposition_name == "amr" || deposition_name == "sph",
                               section << "/deposition must be amr or sph");
    deposition.sph = deposition_name == "sph";
    snap_to_amr_lattice = configMap.getValue<bool>(section, "snap_to_amr_lattice", !deposition.sph);
    DYABLO_ASSERT_HOST_RELEASE(!(deposition.sph && snap_to_amr_lattice),
                               "snap_to_amr_lattice requires amr deposition");
    if (snap_to_amr_lattice) {
      auto physical = foreach_cell.getCellMetaData();
      auto length = physical.getDomainUpper()[0] - physical.getDomainLower()[0];
      for (int a = 1; a < foreach_cell.getDim(); ++a)
        DYABLO_ASSERT_HOST_RELEASE(physical.getDomainUpper()[a] - physical.getDomainLower()[a] == length,
                                   "AMR lattice requires a cubic domain: set snap_to_amr_lattice=false otherwise");
    }
  }

  void init(UserData& U) override
  {
    auto& mesh = foreach_cell.get_amr_mesh();
    const int ndim = foreach_cell.getDim();
    const auto deposition = this->deposition;

    // Create the fields before the mesh changes, as InitialConditions_analytical
    // does: new_fields() requires existing fields to match the current mesh.
    std::set<std::string> new_names, new_scalars;
    for (const auto& field : fields) {
      if (!U.has_field(field.name) && !U.has_field<passive_scalar_t>(field.name)) {
        (passive_scalars.count(field.name) ? new_scalars : new_names).insert(field.name);
      }
    }
    U.new_fields(new_names);
    U.new_fields<passive_scalar_t>(new_scalars);
    const bool remap_fields = U.nbFields<real_t>() > 0;
    auto exchange_ghosts = [&]() {
      if (!remap_fields) return;
      const auto shape = U.getShape();
      const int ghost_count =
          std::min({shape.bx, shape.by, shape.bz, uint32_t(4)});
      GhostCommunicator ghost_comm(mesh, shape, ghost_count);

      std::vector<UserData::FieldAccessor::FieldInfo> real_fields;
      for (const auto& name : U.getEnabledFields<real_t>()) {
        real_fields.push_back({name, static_cast<int>(real_fields.size())});
      }
      ghost_comm.exchange_ghosts(U.getAccessor<real_t>(real_fields));

      if (!std::is_same_v<real_t, float> && U.nbFields<float>() > 0) {
        std::vector<UserData::FieldAccessor::FieldInfo> float_fields;
        for (const auto& name : U.getEnabledFields<float>()) {
          float_fields.push_back({name, static_cast<int>(float_fields.size())});
        }
        ghost_comm.exchange_ghosts(U.getAccessor<float>(float_fields));
      }
    };

    MpiComm comm = mesh.getMpiComm();
    auto rank = comm.MPI_Comm_rank();

    // Pass 1: refine. Markers are merged over all chunks before each adapt().
    for (int level = mesh.get_level_min(); level < mesh.get_level_max(); ++level) {
      if (rank == 0)
        std::cout << " ICs: refining level " << level << "... ";

      auto cells = geometry();
      Kokkos::View<int*> markers("external refinement", mesh.getNumOctants());

      foreach_source_cell(cells,
      KOKKOS_LAMBDA(const other_code::Chunk_d& chunk, int i, const ForeachCell::CellIndex& cell) {
        // We can skip the oct if it's already been marked
        if (markers(cell.getOct()) > 0) return;
  
        auto cell_size = cells.getCellSize(cell);
        bool refine = false;
        for (int idim = 0; idim < ndim; ++idim) {
          refine |= cell_size[idim] > deposition.resolution(chunk(i, 3));
        }
        if (refine) {
          Kokkos::atomic_store(&markers(cell.getOct()), 1);
        }
      });

      {
        uint32_t refined_count_loc = 0;
        Kokkos::parallel_reduce("count refined cells", mesh.getNumOctants(), KOKKOS_LAMBDA(const int i, uint32_t& sum) {
          sum += markers(i);
        }, refined_count_loc);

        uint32_t refined_count_all;

        comm.MPI_Allreduce(&refined_count_loc, &refined_count_all, 1, MpiComm::MPI_Op_t::SUM);

        if (rank == 0)
          std::cout << refined_count_all << " blocks need to be refined" << std::endl;

        // We haven't refined anything, so we can just break here.
        if (refined_count_all == 0) break;
      }

      RefineCondition_utils::set_markers(mesh, markers);
      if (remap_fields) {
        exchange_ghosts();
        mapUserData->save_old_mesh(U);
      }
      mesh.adapt();
      if (remap_fields) mapUserData->remap(U);
      mesh.loadBalance_userdata(0, U);
      U.distributeAllParticles();
    }

    // Pass 2: add imported quantities to the remapped fields on the final mesh.
    if (rank == 0)
        std::cout << " ICs: deposing data... " << std::endl;
    std::vector<UserData::FieldAccessor_FieldInfo> output_info, scalars_info;
    Kokkos::Array<bool, DEFAULT_MAX_FIELD_COUNT> is_passive_scalar{};
    for (const auto& field : fields) {
      is_passive_scalar[field.id] = passive_scalars.count(field.name);
      (is_passive_scalar[field.id] ? scalars_info : output_info).push_back(field);
    }
    UserData::FieldAccessor output;
    if (!output_info.empty()) output = U.getAccessor(output_info);
    UserData::FieldAccessor_t<passive_scalar_t> output_scalars;
    if (!scalars_info.empty()) output_scalars = U.getAccessor<passive_scalar_t>(scalars_info);
    auto cells = geometry();
    const int Nquantities = fields.size();
    foreach_source_cell(cells,
    KOKKOS_LAMBDA(const other_code::Chunk_d& chunk, int i, const ForeachCell::CellIndex& cell) {
      auto center = cells.getCellCenter(cell);
      other_code::pos_t delta{};
      for (int a = 0; a < ndim; ++a) {
        delta[a] = center[a] - chunk(i, a);
      }

      auto cell_size = cells.getCellSize(cell);
      real_t weight = deposition.cell_average_weight(delta, cell_size, chunk(i, 3), ndim);
      for (int q = 0; q < Nquantities; ++q) {
        if (is_passive_scalar[q])
          Kokkos::atomic_add(&output_scalars.at(cell, q), weight * chunk(i, 4 + q));
        else
          Kokkos::atomic_add(&output.at(cell, q), weight * chunk(i, 4 + q));
      }
    });

    exchange_ghosts();
  }

  /** Calls function(chunk, i, cell) on device for every owned leaf cell
   * overlapping the support of every source row i, one chunk at a time.
   * Public only because CUDA forbids extended lambdas in private members.
   */
  template <typename Function>
  void foreach_source_cell(const ForeachCell::CellMetaData& cells, const Function& function)
  {
    // A failed assertion on rank zero terminates it, and mpirun the job.
    const auto& comm = foreach_cell.get_amr_mesh().getMpiComm();
    const bool is_root = comm.MPI_Comm_rank() == 0;
    const int Ncolumns = 4 + fields.size();
    const auto deposition = this->deposition;
    ForeachCell_region region(foreach_cell, cells);

    int Nchunk = is_root ? static_cast<int>(source.get_Nchunk()) : 0;
    comm.MPI_Bcast(&Nchunk, 1, 0);
    // The source is replayed by both passes, one chunk at a time.
    for (int ichunk = 0; ichunk < Nchunk; ++ichunk) {
      other_code::Chunk_h chunk_host;
      int chunk_size = 0;
      if (is_root) {
        chunk_host = read_chunk(ichunk, Ncolumns);
        chunk_size = chunk_host.extent(0);
      }
      comm.MPI_Bcast(&chunk_size, 1, 0);
      if (!is_root)
        chunk_host = other_code::Chunk_h("external chunk", chunk_size, Ncolumns);
      comm.MPI_Bcast(chunk_host.data(), chunk_size * Ncolumns, 0);
      other_code::Chunk_d chunk("external chunk device", chunk_size, Ncolumns);
      Kokkos::deep_copy(chunk, chunk_host);

      Kokkos::parallel_for("external sources", chunk_size, KOKKOS_LAMBDA(const int i) {
        other_code::pos_t position = {chunk(i, 0), chunk(i, 1), chunk(i, 2)};
        region.foreach_cell_in_cube(position, deposition.support_half_width(chunk(i, 3)),
            [&](const ForeachCell::CellIndex& cell) { function(chunk, i, cell); });
      });
      // The next chunk may release the views used by this asynchronous kernel.
      Kokkos::fence();
    }
  }

private:
  /// Unit-cube geometry over the same mesh when snapping (exact lattice
  /// arithmetic), the physical geometry otherwise.
  ForeachCell::CellMetaData geometry() const
  {
    if (!snap_to_amr_lattice) return foreach_cell.getCellMetaData();
    auto b = foreach_cell.blockSize();
    return ForeachCell::CellMetaData({uint32_t(foreach_cell.getDim()), b[0], b[1], b[2], 0, 0, 0, 1, 1, 1, 1},
                                     foreach_cell.get_amr_mesh());
  }

  /// Rank zero: read and validate one chunk, then snap it if enabled.
  other_code::Chunk_h read_chunk(int ichunk, int Ncolumns)
  {
    other_code::Chunk_h chunk = source.read_chunk(ichunk);
    DYABLO_ASSERT_HOST_RELEASE(chunk.extent(1) == std::size_t(Ncolumns),
        "External chunk has " << chunk.extent(1) << " columns; expected " << Ncolumns);
    for (std::size_t i = 0; i < chunk.extent(0); ++i) {
      bool valid = chunk(i, 3) > 0;
      for (int j = 0; j < Ncolumns; ++j) {
        valid &= std::isfinite(chunk(i, j));
      }
      DYABLO_ASSERT_HOST_RELEASE(valid, "External chunk " << ichunk << ", row " << i
          << " must contain finite (x,y,z,positive size,quantities)");
    }
    if (snap_to_amr_lattice) snap_chunk(chunk);
    return chunk;
  }

  /// Map mesh-coordinate rows to the exact AMR lattice of the unit cube used
  /// by geometry(). Normalization avoids floating-point mismatches at shared
  /// faces; source field values are unchanged by this coordinate map.
  void snap_chunk(other_code::Chunk_h chunk) const
  {
    auto physical = foreach_cell.getCellMetaData();
    auto lower = physical.getDomainLower();
    const real_t length = physical.getDomainUpper()[0] - lower[0];
    const real_t tolerance = 32 * std::numeric_limits<real_t>::epsilon();
    for (std::size_t i = 0; i < chunk.extent(0); ++i) {
      real_t width = chunk(i, 3) / length;
      real_t snapped = std::exp2(std::nearbyint(std::log2(width)));
      bool aligned = FABS(width - snapped) <= tolerance * snapped;
      for (int idim = 0; idim < foreach_cell.getDim(); ++idim) {
        real_t position = (chunk(i, idim) - lower[idim]) / length;
        real_t center = (std::nearbyint(position / snapped - .5) + .5) * snapped;
        bool aligned2 = FABS(position - center) <= tolerance * FMAX(real_t(1), FABS(position));
        aligned &= aligned2;

        DYABLO_ASSERT_HOST_RELEASE(aligned2, "Input row " << i << ", dim " << idim << " is not a cell of the AMR lattice: "
                                  "set snap_to_amr_lattice=false for unaligned input"
                                  ", position=" << position <<
                                   ", center=" << center                                  );


        chunk(i, idim) = center;
      }
      chunk(i, 3) = snapped;
    }
  }
};
} // namespace dyablo
