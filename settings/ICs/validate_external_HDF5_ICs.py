import yt_dyablo
import yt
import numpy as np

ds = yt.load("external_HDF5_ICs_iter0000000.h5")

dx, counts = np.unique(ds.r["dx"], return_counts=True)
for d, c in zip(dx, counts):
    print(f"dx = {d:.2e}, count = {c}")

# Make sure all "dye" are exactly equal to 1234
np.testing.assert_allclose(ds.r["dye"], 1234)

# Densities should be between 0 and 7
assert all(ds.r["density"].value <= 7 + 1e-10)
assert all(1e-10 <= ds.r["density"].value)

# Include x in the slice plane to show the level-dependent x-slabs.
p = yt.SlicePlot(ds, "y", "density")
p.set_log("density", False)
p.annotate_cell_edges()
p.save()