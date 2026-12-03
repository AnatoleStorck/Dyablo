import yt_dyablo
import yt

ds = yt.load("external_HDF5_ICs_iter0000000.h5")
p = yt.ProjectionPlot(ds, "x", "density")
p.save()