import h5py
import numpy as np

# Create a bunch of "cells" with different resolutions
# these are aligned with the grid

np.random.seed(16052026)

Npt_per_level = 5
columns = ["rho", "rho_vx", "rho_vy", "rho_vz", "e_tot"]
Ncolumns = len(columns)

all_pos, all_dx, data = [], [], []
for ilvl in range(4, 12):
    i, j, k = np.random.randint(0, 2**ilvl, size=(3, Npt_per_level))

    xcell = (np.array([i, j, k]) + 0.5) / 2**ilvl

    all_pos.extend(xcell.T)
    all_dx.extend(np.ones(Npt_per_level) / 2**ilvl)
    data.extend(np.full((Npt_per_level, Ncolumns), ilvl+np.arange(Ncolumns), dtype=np.float64))

all_pos, all_dx, data = (np.array(_, dtype=np.float64) for _ in (all_pos, all_dx, data))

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
