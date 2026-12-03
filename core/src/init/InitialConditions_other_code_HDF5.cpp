#include "InitialConditions_other_code.h"

#ifdef DYABLO_USE_HDF5
#include "utils/io/HDF5ViewWriter.h"

namespace dyablo {
namespace other_code {

/// HDF5 arrays storing one value per source: x, y, z, dx, then one per field.
class HDF5Source
{
  std::string filename;
  std::string group;
  std::vector<std::string> datasets{"x", "y", "z", "dx"};
  std::size_t chunk_size;
  int64_t expected_nentries;
  std::size_t Nentries = 0;
  hid_t hdf5_file = -1;
  std::vector<hid_t> dataset_ids;

  std::string dataset_path(const std::string& name) const
  {
    if (group.empty() || group == "/") return name;
    return group.back() == '/' ? group + name : group + "/" + name;
  }

public:
  static constexpr const char* config_section = "other_code_HDF5";

  explicit HDF5Source(ConfigMap& configMap)
    : filename(configMap.getValue<std::string>(config_section, "filename")),
      group(configMap.getValue<std::string>(config_section, "group", "")),
      chunk_size(configMap.getValue<int>(config_section, "chunk_size", 10000)),
      expected_nentries(configMap.getValue<int64_t>(config_section, "nentries", -1))
  {
    const auto fields = configMap.getValue<std::vector<std::string>>(config_section, "fields");
    datasets.insert(datasets.end(), fields.begin(), fields.end());
    DYABLO_ASSERT_HOST_RELEASE(
        chunk_size > 0 && chunk_size <= std::size_t(std::numeric_limits<int>::max()) / datasets.size(),
        "Invalid HDF5 chunk_size");
  }

  ~HDF5Source()
  {
    for (hid_t dataset : dataset_ids) H5Dclose(dataset);
    if (hdf5_file >= 0) H5Fclose(hdf5_file);
  }

  std::size_t get_Nchunk()
  {
    if (hdf5_file < 0) {
      hdf5_file = H5Fopen(filename.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
      DYABLO_ASSERT_HOST_RELEASE(hdf5_file >= 0, "Cannot open HDF5 file: " << filename);
      for (const auto& name : datasets) {
        const auto path = dataset_path(name);
        hid_t dataset = H5Dopen2(hdf5_file, path.c_str(), H5P_DEFAULT);
        DYABLO_ASSERT_HOST_RELEASE(dataset >= 0, "Cannot open HDF5 dataset " << path);

        hid_t filespace = H5Dget_space(dataset);
        DYABLO_ASSERT_HOST_RELEASE(filespace >= 0, "Cannot get dataspace for HDF5 dataset " << path);
        const int rank = H5Sget_simple_extent_ndims(filespace);
        DYABLO_ASSERT_HOST_RELEASE(rank == 1, "HDF5 dataset " << path << " must be rank 1");
        hsize_t dims[1];
        const int status = H5Sget_simple_extent_dims(filespace, dims, nullptr);
        H5Sclose(filespace);
        DYABLO_ASSERT_HOST_RELEASE(status == 1 &&
                                       dims[0] <= std::numeric_limits<std::size_t>::max(),
                                   "Invalid size for HDF5 dataset " << path);
        if (dataset_ids.empty()) {
          Nentries = dims[0];
        } else {
          DYABLO_ASSERT_HOST_RELEASE(dims[0] == Nentries,
                                     "HDF5 dataset " << path << " has " << dims[0]
                                     << " entries; expected " << Nentries);
        }
        dataset_ids.push_back(dataset);
      }
      DYABLO_ASSERT_HOST_RELEASE(expected_nentries < 0 ||
                                     Nentries == std::size_t(expected_nentries),
                                 "HDF5 datasets have " << Nentries
                                 << " entries; expected " << expected_nentries);
    }
    return Nentries / chunk_size + (Nentries % chunk_size != 0);
  }

  Chunk_h read_chunk(std::size_t ichunk) const
  {
    const std::size_t first = ichunk * chunk_size;
    DYABLO_ASSERT_HOST_RELEASE(first < Nentries, "Invalid HDF5 chunk index " << ichunk);
    const std::size_t count = std::min(chunk_size, Nentries - first);
    Chunk_h chunk("HDF5 chunk", count, datasets.size());
    const hsize_t offset[1] = {first};
    const hsize_t extent[1] = {count};
    const hsize_t memdims[2] = {count, datasets.size()};
    hid_t memspace = H5Screate_simple(2, memdims, nullptr);
    DYABLO_ASSERT_HOST_RELEASE(memspace >= 0, "Cannot create HDF5 chunk dataspace");
    const hsize_t mem_count[2] = {count, 1};

    for (std::size_t column = 0; column < dataset_ids.size(); ++column) {
      hid_t filespace = H5Dget_space(dataset_ids[column]);
      DYABLO_ASSERT_HOST_RELEASE(filespace >= 0, "Cannot get HDF5 chunk dataspace");

      herr_t status = H5Sselect_hyperslab(filespace, H5S_SELECT_SET, offset, nullptr, extent, nullptr);
      DYABLO_ASSERT_HOST_RELEASE(status >= 0, "Cannot select HDF5 chunk " << ichunk);

      const hsize_t mem_offset[2] = {0, column};
      status = H5Sselect_hyperslab(memspace, H5S_SELECT_SET, mem_offset, nullptr, mem_count, nullptr);
      DYABLO_ASSERT_HOST_RELEASE(status >= 0, "Cannot select destination column " << column);

      status = H5Dread(dataset_ids[column], hdf5_type_id<real_t>(), memspace, filespace,
                       H5P_DEFAULT, chunk.data());
      DYABLO_ASSERT_HOST_RELEASE(status >= 0, "Cannot read HDF5 chunk " << ichunk);

      H5Sclose(filespace);
    }
    H5Sclose(memspace);
    return chunk;
  }
};
} // namespace other_code

/** Initial-condition plugin `other_code_HDF5`, configured in [other_code_HDF5]:
 * - filename: HDF5 file containing rank-1 datasets x, y, z, dx, and one dataset
 *   per field. `group` optionally selects a group containing these datasets.
 * - fields: output field names and corresponding HDF5 dataset names
 * - nentries (optional): expected N
 * - chunk_size (default 10000): entries read and broadcast at once
 * - deposition, snap_to_amr_lattice: see InitialConditions_other_code
 *
 * Positions are cell/particle centers in mesh length units. dx is the cubic
 * cell width (deposition=amr) or the SPH compact support radius (sph).
 * Quantities are EXTENSIVE: for fields=rho,rho_vx,rho_vy,rho_vz,e_tot, supply
 * mass, the three momentum components and total (thermal + kinetic) energy.
 *
 * List other_code_HDF5 FIRST in run/initial_conditions: it adapts the mesh and
 * reallocates fields without remapping data set by earlier initial conditions.
 */
using InitialConditions_other_code_HDF5 = InitialConditions_other_code<other_code::HDF5Source>;
} // namespace dyablo

FACTORY_REGISTER(dyablo::InitialConditionsFactory, dyablo::InitialConditions_other_code_HDF5,
                 "other_code_HDF5");
#endif
