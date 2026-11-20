import glob
import sys

import h5py
import numpy as np

xmf_filename = sys.argv[1]  # e.g. "dual_energy_cold_flow_main.xmf"
max_heating = float(sys.argv[2])

print("Validate dual energy (cold supersonic flow)")
print(f"XMF filename : {xmf_filename}")
print(f"Max median heating : {max_heating}")

prefix = xmf_filename.removesuffix("_main.xmf")
snapshots = sorted(glob.glob(f"{prefix}_iter*.h5"))
if len(snapshots) < 2:
    raise FileNotFoundError(f"Need the initial and final snapshots {prefix}_iter*.h5, found {snapshots}")


def read(path):
    with h5py.File(path, "r") as f:
        return {k: f[k][...].astype(np.float64) for k in ("rho", "rho_vx", "rho_vy", "e_tot", "e_int")}


initial = read(snapshots[0])
final = read(snapshots[-1])
print(f"Initial snapshot : {snapshots[0]}")
print(f"Final snapshot   : {snapshots[-1]}")

errors = []

not_finite = [k for k, v in final.items() if not np.isfinite(v).all()]
if not_finite:
    errors.append(f"Non-finite values in {not_finite}")

# Check no negatitve pressure
e_int_min = final["e_int"].min()
print(f"min(e_int) = {e_int_min:.4e}")
if not e_int_min > 0:
    errors.append(f"e_int is not strictly positive : min(e_int) = {e_int_min:.4e}")

# Check heating
e_int0 = np.median(initial["e_int"])
e_kin = 0.5 * (final["rho_vx"] ** 2 + final["rho_vy"] ** 2) / final["rho"]
heating = np.median(final["e_tot"] - e_kin) / e_int0
print(f"median(E_tot - E_kin) / initial e_int = {heating:.4e}")
if not heating < max_heating:
    errors.append(f"Cold gas spuriously heated : median heating {heating:.4e} >= {max_heating:.4e}")

for e in errors:
    print(f"FAILED : {e}")
sys.exit(1 if errors else 0)
