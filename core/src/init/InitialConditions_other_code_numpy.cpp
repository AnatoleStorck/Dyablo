#include "InitialConditions_other_code.h"

namespace dyablo {
namespace other_code {

/// Raw float64 struct of arrays written by numpy.ndarray.tofile()
class NumpySource
{
  std::string filename;
  std::size_t chunk_size;
  std::size_t Ncolumns;
  int64_t expected_nentries;
  std::size_t Nentries = 0;

public:
  static constexpr const char* config_section = "other_code_numpy";

  explicit NumpySource(ConfigMap& configMap)
    : filename(configMap.getValue<std::string>(config_section, "filename")),
      chunk_size(configMap.getValue<int>(config_section, "chunk_size", 10000)),
      Ncolumns(4 + configMap.getValue<std::vector<std::string>>(config_section, "fields").size()),
      expected_nentries(configMap.getValue<int64_t>(config_section, "nentries", -1))
  {
    // Rows of a chunk are broadcast with an int count.
    DYABLO_ASSERT_HOST_RELEASE(
        chunk_size > 0 && chunk_size <= std::size_t(std::numeric_limits<int>::max()) / Ncolumns,
        "Invalid NumPy chunk_size");
  }

  std::size_t get_Nchunk()
  {
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    DYABLO_ASSERT_HOST_RELEASE(file.is_open(), "Cannot open NumPy binary file: " << filename);
    const std::size_t file_size = file.tellg();
    const std::size_t bytes_per_entry = Ncolumns * sizeof(double);
    Nentries = file_size / bytes_per_entry;
    DYABLO_ASSERT_HOST_RELEASE(file_size % bytes_per_entry == 0 &&
                               (expected_nentries < 0 || Nentries == std::size_t(expected_nentries)),
                               "NumPy binary size must equal nentries * (4 + Nfields) * 8: " << filename);
    return (Nentries + chunk_size - 1) / chunk_size;
  }

  Chunk_h read_chunk(std::size_t ichunk) const
  {
    std::size_t first = ichunk * chunk_size;
    std::size_t count = std::min(chunk_size, Nentries - first);
    Chunk_h chunk("NumPy chunk", count, Ncolumns);
    std::vector<double> buffer(count);
    std::ifstream file(filename, std::ios::binary);
    for (std::size_t column = 0; column < Ncolumns; ++column) {
      // Read this chunk's contiguous slice of each array.
      file.seekg(std::streamoff((column * Nentries + first) * sizeof(double)));
      file.read(reinterpret_cast<char*>(buffer.data()), std::streamsize(count * sizeof(double)));
      DYABLO_ASSERT_HOST_RELEASE(file.good(), "Cannot read NumPy binary file: " << filename);
      for (std::size_t i = 0; i < count; ++i) {
        chunk(i, column) = buffer[i];
      }
    }
    return chunk;
  }
};
} // namespace other_code

/** Initial-condition plugin `other_code_numpy`, configured in [other_code_numpy]:
 * - filename: native-endian float64 arrays without header or padding,
 *   x[0:N], y[0:N], z[0:N], dx[0:N], q0[0:N], ...: a C-contiguous NumPy array
 *   of shape (4 + len(fields), N) written with tofile() (not a .npy file).
 *   N is inferred from the file size.
 * - fields: output field names, one per quantity array
 * - nentries (optional): expected N, which also catches a wrong field count
 * - chunk_size (default 10000): entries read and broadcast at once
 * - deposition, snap_to_amr_lattice: see InitialConditions_other_code
 *
 * Positions are cell/particle centers in mesh length units. dx is the cubic
 * cell width (deposition=amr) or the SPH compact support radius (sph).
 * Quantities are EXTENSIVE: for fields=rho,rho_vx,rho_vy,rho_vz,e_tot, supply
 * mass, the three momentum components and total (thermal + kinetic) energy.
 *
 * List other_code_numpy FIRST in run/initial_conditions: it adapts the mesh and
 * reallocates fields without remapping data set by earlier initial conditions.
 */
using InitialConditions_other_code_numpy = InitialConditions_other_code<other_code::NumpySource>;
} // namespace dyablo

FACTORY_REGISTER(dyablo::InitialConditionsFactory, dyablo::InitialConditions_other_code_numpy,
                 "other_code_numpy");
