#include "InitialConditions_other_code.h"

#include <fstream>

namespace dyablo {
namespace other_code {

/** Read a raw float64 struct of arrays written by numpy.ndarray.tofile().
 * The payload is all x entries, all y entries, all z entries, all dx entries,
 * then one array per configured field. There is no header or padding.
 * Only the importer on MPI rank zero opens the file.
 */
class NumpySource
{
  std::string filename;
  std::size_t chunk_size;
  std::size_t Ncolumns;
  std::size_t Nentries = 0;
  int64_t configured_nentries = -1;
  std::streamoff expected_file_size = -1;

public:
  static constexpr const char* config_section = "other_code_numpy";

  explicit NumpySource(ConfigMap& configMap)
    : NumpySource(configMap.getValue<std::string>(config_section, "filename"),
                  configMap.getValue<std::vector<std::string>>(config_section, "fields").size(),
                  configMap.getValue<int>(config_section, "chunk_size", 10000))
  {
    if (configMap.hasValue(config_section, "nentries")) {
      configured_nentries = configMap.getValue<int64_t>(config_section, "nentries");
      DYABLO_ASSERT_HOST_RELEASE(configured_nentries >= 0,
                                "NumPy nentries must be nonnegative");
    }
  }

  NumpySource(std::string filename, std::size_t Nfields, int chunk_size)
      : filename(std::move(filename)), chunk_size(chunk_size), Ncolumns(4 + Nfields)
  {
    DYABLO_ASSERT_HOST_RELEASE(
        chunk_size > 0 &&
            std::size_t(chunk_size) <= std::size_t(std::numeric_limits<int>::max()) / Ncolumns,
        "Invalid NumPy chunk_size");
  }

  std::size_t get_Nchunk()
  {
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    DYABLO_ASSERT_HOST_RELEASE(file.is_open(), "Cannot open NumPy binary file: " << filename);
    const std::streamoff file_size = file.tellg();
    std::size_t bytes_per_entry = Ncolumns * sizeof(double);
    DYABLO_ASSERT_HOST_RELEASE(
        file_size >= 0 && std::size_t(file_size) % bytes_per_entry == 0,
        "NumPy binary size must equal Nentries * (4 + Nfields) * 8: " << filename);
    // Compare entry counts after the divisibility check instead of multiplying
    // the configured count, which could overflow for an invalid large value.
    const std::size_t file_nentries = std::size_t(file_size) / bytes_per_entry;
    DYABLO_ASSERT_HOST_RELEASE(
        configured_nentries < 0 || file_nentries == std::size_t(configured_nentries),
        "NumPy binary size does not match configured nentries: " << filename);
    DYABLO_ASSERT_HOST_RELEASE(expected_file_size < 0 || file_size == expected_file_size,
                              "NumPy binary file size changed while importing: " << filename);
    expected_file_size = file_size;
    Nentries = file_nentries;
    return Nentries / chunk_size + (Nentries % chunk_size != 0);
  }

  Chunk_h read_chunk(std::size_t ichunk) const
  {
    DYABLO_ASSERT_HOST_RELEASE(
        Nentries > 0 && ichunk <= (Nentries - 1) / chunk_size, "Invalid NumPy chunk index");
    std::size_t first = ichunk * chunk_size;
    std::size_t count = std::min(chunk_size, Nentries - first);
    Chunk_h chunk("NumPy chunk", count, Ncolumns);
    std::vector<double> buffer(count);
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    DYABLO_ASSERT_HOST_RELEASE(file.is_open(), "Cannot open NumPy binary file: " << filename);
    // Refinement and deposition replay the source. Reject both truncation and
    // appended data rather than silently importing a different file on replay.
    DYABLO_ASSERT_HOST_RELEASE(file.tellg() == expected_file_size,
                              "NumPy binary file size changed while importing: " << filename);

    for (std::size_t column = 0; column < Ncolumns; ++column) {
      // Skip the preceding arrays and read just this chunk's contiguous slice.
      auto offset = std::streamoff((column * Nentries + first) * sizeof(double));
      file.seekg(offset);
      const auto bytes = std::streamsize(count * sizeof(double));
      file.read(reinterpret_cast<char*>(buffer.data()), bytes);
      DYABLO_ASSERT_HOST_RELEASE(file.good() && file.gcount() == bytes,
                                "Cannot read complete NumPy chunk: " << filename);
      for (std::size_t i = 0; i < count; ++i) {
        chunk(i, column) = buffer[i];
      }
    }
    return chunk;
  }
};

/** Device-copyable policy retaining the amr/sph configuration choice.
 * Only the overlap calculation varies; the IC remains a single template
 * specialization owning its source and policy directly.
 */
struct NumpyDepos
{
  bool use_sph;

  explicit NumpyDepos(ConfigMap& configMap)
  {
    auto name = configMap.getValue<std::string>(NumpySource::config_section, "deposition", "amr");
    DYABLO_ASSERT_HOST_RELEASE(name == "amr" || name == "sph",
                              "other_code_numpy/deposition must be amr or sph");
    use_sph = name == "sph";
    DYABLO_ASSERT_HOST_RELEASE(
        !use_sph || !configMap.getValue<bool>(NumpySource::config_section,
                                            "snap_to_amr_lattice", false),
        "snap_to_amr_lattice requires amr deposition");
  }

  KOKKOS_INLINE_FUNCTION
  real_t support_half_width(real_t size) const
  {
    return use_sph ? SPHDepos_t<>{}.support_half_width(size) : AMRDepos_t{}.support_half_width(size);
  }

  KOKKOS_INLINE_FUNCTION
  real_t resolution(real_t size) const
  {
    return use_sph ? SPHDepos_t<>{}.resolution(size) : AMRDepos_t{}.resolution(size);
  }

  KOKKOS_INLINE_FUNCTION
  real_t compute_intersection_volume(pos_t delta, pos_t cell_size, real_t size, int ndim) const
  {
    if (use_sph) {
      return SPHDepos_t<>{}.compute_intersection_volume(delta, cell_size, size, ndim);
    }
    return AMRDepos_t{}.compute_intersection_volume(delta, cell_size, size, ndim);
  }
};
} // namespace other_code

/** Initial-condition plugin registered as `other_code_numpy`.
 *
 * Configure `filename` and the ordered `fields` list in [other_code_numpy].
 * The file contains native-endian float64 arrays, with no header or padding:
 * x[0:N], y[0:N], z[0:N], dx[0:N], quantity0[0:N], ..., quantityM[0:N].
 * Write a C-contiguous NumPy array of shape (4 + len(fields), N) with tofile();
 * this is a raw .bin payload, not a .npy file. All arrays have the same length.
 * The reader infers N from the exact file size, so a partial record is invalid.
 * Set optional `nentries=N` to also reject extra or missing complete records;
 * without that count, complete records cannot be distinguished from valid data.
 *
 * Positions are cell/particle centers in the same length units as the mesh.
 * For deposition=amr, dx is the cubic cell width; for deposition=sph, it is the
 * compact kernel support radius. Quantities are EXTENSIVE:
 * for fields=rho,rho_vx,rho_vy,rho_vz,e_tot, supply mass, the three momentum
 * components, and total (thermal + kinetic) energy, in consistent mesh units.
 * Deposition divides by the target cell volume to obtain the named densities.
 *
 * `chunk_size` (default 10000) bounds the number of entries read at once.
 * `snap_to_amr_lattice=true` can recover exact AMR alignment after physical
 * unit conversion; it is valid only for deposition=amr.
 */
using InitialConditions_other_code_numpy =
    InitialConditions_other_code<other_code::NumpySource, other_code::NumpyDepos>;
} // namespace dyablo

FACTORY_REGISTER(dyablo::InitialConditionsFactory, dyablo::InitialConditions_other_code_numpy,
                 "other_code_numpy");
