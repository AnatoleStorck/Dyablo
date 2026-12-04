import sys

import numpy as np
import pyablo
import yt
import yt_dyablo

xmf_filename = sys.argv[1]  # "test_sod_2D_main.xmf"
png_filename = sys.argv[2]

reader = pyablo.XdmfReader()
amr_series = reader.readTimeSeries(xmf_filename)
amr_file = amr_series[0]

ds = yt.load(amr_file)

dx, counts = np.unique(ds.r["dx"], return_counts=True)
for d, c in zip(dx, counts):
    print(f"dx = {d:.2e}, count = {c}")

np.testing.assert_array_equal(counts, [65536, 8192, 2048, 512, 384])

# Make sure all "dye" are exactly equal to 1234
np.testing.assert_allclose(ds.r["dye"], 1234)

# Densities should be between 0 and 7
rho = ds.r["density"].to("code_density")
np.testing.assert_array_less(rho, 7 + 1e-10)
np.testing.assert_array_less(1e-10, rho)

# Include x in the slice plane to show the level-dependent x-slabs.
p = yt.SlicePlot(ds, "y", "density")
p.set_log("density", False)
p.annotate_cell_edges()
p.save(png_filename)
