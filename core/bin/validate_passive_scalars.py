import pyablo
import numpy as np
import sys

xmf_filename = sys.argv[1]
tol   = sys.argv[2] if len(sys.argv) > 2 else 1.0e-7 ## Default tolerance is single precision

print("Validate passive scalars")
print(f"XMF filename : {xmf_filename}")

reader = pyablo.XdmfReader()
series = reader.readTimeSeries(xmf_filename)
snap = reader.readSnapshot(series[-1])

## Reading density and passive scalar density from snapshot
rho  = np.array(snap.readAllFloat("rho"))
dye1 = np.array(snap.readAllFloat("dye1"))
dye2 = np.array(snap.readAllFloat("dye2"))

## Converting to fraction
frac1 = dye1/rho
frac2 = dye2/rho
frac  = frac1+frac2

## Fraction should be one everywhere
ones = np.ones_like(frac)
if not np.all(np.isclose(ones, frac, rtol=tol)):
    print( f"Validation failed: fraction is not equal to one everywhere in the domain !")
    exit(1)

## Dye should also bre exactly equal to rho
if not np.all(np.isclose(dye1+dye2, rho, rtol=tol)):
    print( f"Validation failed: dyes do not follow exactly density as they should !" )
    exit()

print("Validation is OK")
