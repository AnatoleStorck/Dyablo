import h5py
import numpy as np

# Fill successively finer x-slabs with cells covering the full y-z plane.
columns = ["rho", "rho_vx", "rho_vy", "rho_vz", "e_tot"]
Ncolumns = len(columns)

all_pos, all_dx, data = [], [], []
for ilvl in range(1, 8):
    cells_per_axis = 2**ilvl
    dx = 1 / cells_per_axis
    x_lower = 1 - 2 ** (1 - ilvl)
    yz = (np.arange(cells_per_axis) + 0.5) / cells_per_axis
    y, z = np.meshgrid(yz, yz, indexing="ij")
    n_cells = cells_per_axis**2

    all_pos.append(np.column_stack((
        np.full(n_cells, x_lower + dx / 2),
        y.ravel(),
        z.ravel(),
    )))
    all_dx.append(np.full(n_cells, dx))
    data.append(np.broadcast_to(ilvl, (n_cells, Ncolumns)).copy())

# Repeat the last entries once so that we have a full domain
all_pos.append(np.column_stack((
    np.full(n_cells, x_lower + 3 * dx / 2),
    y.ravel(),
    z.ravel(),
)))
all_dx.append(np.full(n_cells, dx))
data.append(np.broadcast_to(ilvl, (n_cells, Ncolumns)).copy())


all_pos = np.concatenate(all_pos).astype(np.float64, copy=False)
all_dx = np.concatenate(all_dx).astype(np.float64, copy=False)
data = np.concatenate(data).astype(np.float64, copy=False)

# Make sure total energy is larger than kinetic energy
data[:, columns.index("e_tot")] = 1/2 * ilvl ** 2 * ilvl * 10
data[:, columns.index("rho")] += 1e-10

# Make sure the positions are unique
_, idx, counts = np.unique(all_pos, axis=0, return_index=True, return_counts=True)
np.testing.assert_array_equal(counts, np.ones(len(counts)))

with h5py.File("fake_it.h5", "w") as f:
    f["x"] = np.ascontiguousarray(all_pos[:, 0])
    f["y"] = np.ascontiguousarray(all_pos[:, 1])
    f["z"] = np.ascontiguousarray(all_pos[:, 2])
    f["dx"] = np.ascontiguousarray(all_dx)
    for icol, col_name in enumerate(columns):
        f[col_name] = np.ascontiguousarray(data[:, icol])

