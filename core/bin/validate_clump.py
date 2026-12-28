import pyablo
import numpy as np
import sys

xmf_filename = sys.argv[1]
min_cold = float(sys.argv[2])     # Minimum mass that must stay in the cold clump, relative to its initial mass
tol_pressure = float(sys.argv[3]) # Maximum relative error on the pressure (which must stay equal to 1)

gamma0 = 5/3

print("Validate clump advection")
print(f"XMF filename : {xmf_filename}")

reader = pyablo.XdmfReader()
series = reader.readTimeSeries(xmf_filename)

def read_snapshot(filename):
  snap = reader.readSnapshot(filename)
  rho, rho_vx, rho_vy, e_tot = [np.array(snap.readAllFloat(name)) for name in ("rho", "rho_vx", "rho_vy", "e_tot")]
  pressure = (gamma0-1) * (e_tot - 0.5*(rho_vx**2 + rho_vy**2)/rho)
  return rho, pressure

rho_init, _ = read_snapshot(series[0])
rho, pressure = read_snapshot(series[-1])
temperature = pressure/rho # 0.01 in the clump, 1 outside

# The cells all have the same size
mass_clump = rho_init[rho_init > 50].sum()
cold = rho[temperature < 0.02].sum() / mass_clump
mixed = rho[(temperature >= 0.02) & (temperature <= 0.5)].sum() / mass_clump
error_mass = abs(rho.sum()/rho_init.sum() - 1)
error_pressure = abs(pressure - 1).max()

print(f"Cold gas : {cold} (minimum {min_cold}), mixed gas : {mixed}")
print(f"Error on the mass : {error_mass}, on the pressure : {error_pressure} (maximum {tol_pressure})")

if cold < min_cold or error_mass > 1e-6 or error_pressure > tol_pressure:
  print("Validation failed !")
  exit(1)

print("Validation is OK")
