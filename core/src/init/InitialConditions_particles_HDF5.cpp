#include "InitialConditions_base.h"

#ifdef DYABLO_USE_HDF5
#include <cmath>
#include <limits>
#include <set>

#include "particles/ForeachParticle.h"
#include "user_data/ParticleAccessor.h"
#include "utils/io/HDF5ViewWriter.h"

namespace dyablo {
namespace {

/// Owns an HDF5 identifier and releases it with `close` when destroyed.
class H5Handle
{
  hid_t id;
  herr_t (*close)(hid_t);

public:
  H5Handle(hid_t id, herr_t (*close)(hid_t)) : id(id), close(close) {}
  H5Handle(H5Handle&& other) noexcept : id(other.id), close(other.close) { other.id = -1; }
  H5Handle(const H5Handle&) = delete;
  H5Handle& operator=(const H5Handle&) = delete;
  H5Handle& operator=(H5Handle&&) = delete;
  ~H5Handle() { if (id >= 0) close(id); }
  operator hid_t() const { return id; }
};

} // namespace

/** Initial-condition plugin `particles_HDF5`: creates one particle array from
 * rank-1 HDF5 datasets that all hold one value per particle.
 *
 * To import several species, list the plugin once per species as
 * `particles_HDF5:<uid>`. Each instance reads [particles_HDF5:<uid>] first and
 * falls back to [particles_HDF5] for keys missing there, so shared keys such as
 * filename can go in [particles_HDF5]:
 *
 *   [run]
 *   initial_conditions = other_code_HDF5,particles_HDF5:dm,particles_HDF5:stars
 *
 *   [particles_HDF5]
 *   filename = ICs.h5
 *
 *   [particles_HDF5:dm]
 *   group = dm
 *   array_name = particles
 *   datasets = vx,vy,vz,m_dm
 *
 *   [particles_HDF5:stars]
 *   group = stars
 *   array_name = stars
 *   attributes = vx,vy,vz,mass,metallicity
 *
 * Configuration:
 * - filename: HDF5 file.
 * - group (default: file root): HDF5 group holding the datasets.
 * - array_name (default particles): particle array to create; it must not
 *   exist yet. Defaults are shared by all instances, so give each species its
 *   own array_name.
 * - positions (default x,y,z): datasets holding the particle positions.
 * - attributes (default vx,vy,vz,mass): particle attributes to create.
 * - datasets (default: same as attributes): dataset read into each attribute,
 *   in the order of attributes.
 * - wrap_periodic (default false): wrap positions periodically into the mesh
 *   domain, as the particle move kernels do. Otherwise a position outside the
 *   domain is an error.
 *
 * Values are stored as read, so they must already be in code units, with
 * positions in the same units as the mesh bounds. Each rank reads its own
 * contiguous slice of the datasets, and particles are then sent to the ranks
 * owning their cells. The mesh is not refined around the particles.
 */
class InitialConditions_particles_HDF5 : public InitialConditions
{
  static constexpr const char* section = "particles_HDF5";

  ForeachParticle foreach_particle;
  std::string filename;
  std::string group;
  std::string array_name;
  std::vector<std::string> positions;
  std::vector<std::string> attributes;
  std::vector<std::string> datasets;
  bool wrap_periodic;
  real_t domain_min[3];
  real_t domain_max[3];

  std::string dataset_path(const std::string& name) const
  {
    if (group.empty() || group == "/") return name;
    return group.back() == '/' ? group + name : group + "/" + name;
  }

public:
  InitialConditions_particles_HDF5(ConfigMap& configMap, ForeachCell& foreach_cell, Timers& timers)
    : foreach_particle(foreach_cell.get_amr_mesh(), configMap),
      filename(configMap.getValue<std::string>(section, "filename")),
      group(configMap.getValue<std::string>(section, "group", "")),
      array_name(configMap.getValue<std::string>(section, "array_name", "particles")),
      positions(configMap.getValue<std::vector<std::string>>(section, "positions", {"x", "y", "z"})),
      attributes(configMap.getValue<std::vector<std::string>>(section, "attributes", {"vx", "vy", "vz", "mass"})),
      // The default is empty, not `attributes`: defaults are written to the
      // [particles_HDF5] section shared by every instance.
      datasets(configMap.getValue<std::vector<std::string>>(section, "datasets", {})),
      wrap_periodic(configMap.getValue<bool>(section, "wrap_periodic", false)),
      domain_min{configMap.getValue<real_t>("mesh", "xmin", 0.0),
                 configMap.getValue<real_t>("mesh", "ymin", 0.0),
                 configMap.getValue<real_t>("mesh", "zmin", 0.0)},
      domain_max{configMap.getValue<real_t>("mesh", "xmax", 1.0),
                 configMap.getValue<real_t>("mesh", "ymax", 1.0),
                 configMap.getValue<real_t>("mesh", "zmax", 1.0)}
  {
    if (datasets.empty()) datasets = attributes;
    DYABLO_ASSERT_HOST_RELEASE(positions.size() == 3,
        section << "/positions must name 3 datasets (x,y,z) for array " << array_name);
    DYABLO_ASSERT_HOST_RELEASE(datasets.size() == attributes.size(),
        section << "/datasets has " << datasets.size() << " entries but attributes has "
        << attributes.size() << " for array " << array_name);
    DYABLO_ASSERT_HOST_RELEASE(std::set<std::string>(attributes.begin(), attributes.end()).size() == attributes.size(),
        "Duplicate attribute name in " << section << "/attributes for array " << array_name);
  }

  void init(UserData& U) override
  {
    DYABLO_ASSERT_HOST_RELEASE(!U.has_ParticleArray(array_name),
        "particles_HDF5: particle array `" << array_name << "` already exists; set a distinct array_name");

    const auto& comm = GlobalMpiSession::get_comm_world();
    const uint64_t rank = comm.MPI_Comm_rank();
    const uint64_t nranks = comm.MPI_Comm_size();

    // Columns 0-2 are positions, then one column per attribute.
    std::vector<std::string> names = positions;
    names.insert(names.end(), datasets.begin(), datasets.end());

    H5Handle file(H5Fopen(filename.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
    DYABLO_ASSERT_HOST_RELEASE(file >= 0, "Cannot open HDF5 file: " << filename);

    std::vector<H5Handle> dataset_ids;
    hsize_t Nparticles = 0;
    for (const auto& name : names) {
      const auto path = dataset_path(name);
      H5Handle dataset(H5Dopen2(file, path.c_str(), H5P_DEFAULT), H5Dclose);
      DYABLO_ASSERT_HOST_RELEASE(dataset >= 0, "Cannot open HDF5 dataset `" << path << "` in " << filename);

      H5Handle filespace(H5Dget_space(dataset), H5Sclose);
      DYABLO_ASSERT_HOST_RELEASE(filespace >= 0, "Cannot get dataspace for HDF5 dataset " << path);
      DYABLO_ASSERT_HOST_RELEASE(H5Sget_simple_extent_ndims(filespace) == 1,
                                 "HDF5 dataset " << path << " must be rank 1");
      hsize_t dims[1];
      H5Sget_simple_extent_dims(filespace, dims, nullptr);
      if (dataset_ids.empty()) {
        Nparticles = dims[0];
      } else {
        DYABLO_ASSERT_HOST_RELEASE(dims[0] == Nparticles, "HDF5 dataset " << path << " has " << dims[0]
                                   << " entries; expected " << Nparticles);
      }
      dataset_ids.push_back(std::move(dataset));
    }

    // Read this rank's slice, one contiguous LayoutLeft column per dataset.
    const hsize_t first = Nparticles * rank / nranks;
    const hsize_t count = Nparticles * (rank + 1) / nranks - first;
    DYABLO_ASSERT_HOST_RELEASE(count <= std::numeric_limits<uint32_t>::max(),
        "Too many particles per rank (" << count << ") in array " << array_name << ": use more ranks");
    using Columns_h = Kokkos::View<real_t**, Kokkos::LayoutLeft, Kokkos::HostSpace>;
    Columns_h columns("particles_HDF5 columns", count, names.size());
    if (count > 0) {
      H5Handle memspace(H5Screate_simple(1, &count, nullptr), H5Sclose);
      DYABLO_ASSERT_HOST_RELEASE(memspace >= 0, "Cannot create HDF5 memory dataspace");
      for (std::size_t column = 0; column < names.size(); ++column) {
        H5Handle filespace(H5Dget_space(dataset_ids[column]), H5Sclose);
        herr_t status = H5Sselect_hyperslab(filespace, H5S_SELECT_SET, &first, nullptr, &count, nullptr);
        DYABLO_ASSERT_HOST_RELEASE(status >= 0, "Cannot select slice of HDF5 dataset " << dataset_path(names[column]));
        status = H5Dread(dataset_ids[column], hdf5_type_id<real_t>(), memspace, filespace, H5P_DEFAULT,
                         &columns(0, column));
        DYABLO_ASSERT_HOST_RELEASE(status >= 0, "Cannot read HDF5 dataset " << dataset_path(names[column]));
      }
    }

    // Validate, and wrap if enabled. The domain check uses the same arithmetic
    // as ForeachParticle::get_distribute_communicator().
    for (hsize_t i = 0; i < count; ++i) {
      for (std::size_t column = 0; column < names.size(); ++column) {
        DYABLO_ASSERT_HOST_RELEASE(std::isfinite(columns(i, column)),
            "Particle " << first + i << " has non-finite " << dataset_path(names[column])
            << " = " << columns(i, column));
      }
      for (int idim = 0; idim < 3; ++idim) {
        real_t& x = columns(i, idim);
        const real_t xmin = domain_min[idim];
        const real_t length = domain_max[idim] - xmin;
        if (wrap_periodic) {
          x = std::fmod(std::fmod(x - xmin, length) + length, length) + xmin;
          // Rounding can land exactly on the upper bound, i.e. on the lower one.
          if (!((x - xmin) / length < 1)) x = xmin;
        }
        const real_t x01 = (x - xmin) / length;
        DYABLO_ASSERT_HOST_RELEASE(x01 >= 0 && x01 < 1,
            "Particle " << first + i << " position " << dataset_path(names[idim]) << " = " << x
            << " is outside the mesh domain [" << xmin << ", " << domain_max[idim] << "). "
            "Check that positions use the units of the mesh bounds, or set wrap_periodic=true");
      }
    }

    U.new_ParticleArray(array_name, static_cast<uint32_t>(count));
    std::vector<UserData::ParticleAccessor::AttributeInfo> attribute_info;
    for (const auto& name : attributes) {
      U.new_ParticleAttribute(array_name, name);
      attribute_info.push_back({name, VarIndex(attribute_info.size())});
    }

    const UserData::ParticleArray_t P = U.getParticleArray(array_name);
    Kokkos::deep_copy(P.particle_position,
                      Kokkos::subview(columns, Kokkos::ALL(), std::make_pair(0, 3)));
    if (!attributes.empty()) {
      auto values = Kokkos::create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace::memory_space(),
          Kokkos::subview(columns, Kokkos::ALL(), std::make_pair(std::size_t(3), names.size())));
      const UserData::ParticleAccessor Pdata = U.getParticleAccessor(array_name, attribute_info);
      const int Nattributes = attributes.size();
      foreach_particle.foreach_particle("InitialConditions_particles_HDF5::copy_attributes", P,
        KOKKOS_LAMBDA(const ForeachParticle::ParticleIndex& iPart)
      {
        for (int ivar = 0; ivar < Nattributes; ++ivar) {
          Pdata.at_ivar(iPart, ivar) = values(iPart, ivar);
        }
      });
    }

    U.distributeParticles(array_name);

    if (rank == 0)
      std::cout << " ICs: read " << Nparticles << " particles from " << filename << ":"
                << (group.empty() ? "/" : group) << " into particle array '" << array_name << "'" << std::endl;
  }
};

} // namespace dyablo

FACTORY_REGISTER(dyablo::InitialConditionsFactory, dyablo::InitialConditions_particles_HDF5,
                 "particles_HDF5");
#endif
