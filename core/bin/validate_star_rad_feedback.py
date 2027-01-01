import os
import pyablo
import numpy as np
import sys
from configparser import ConfigParser

import h5py

xmf_filename = sys.argv[1]
rtol = float(sys.argv[2])
ini_filename = sys.argv[3] if len(sys.argv) > 3 else "last.ini"

print("Validate Star Radiative Feedback")
print(f"XMF filename : {xmf_filename}")
print(f"ini filename : {ini_filename}")
print(f"Target Precision : {rtol}")

if not os.path.exists(xmf_filename):
    raise FileNotFoundError(f"File {xmf_filename} not found")

# last.ini holds photon_rate already converted to code units
config = ConfigParser(inline_comment_prefixes=("#", ";"))
config.read(ini_filename)
source_term, feedback_uid = config.get("particles", "source_term").split(":")
# One e_rad field per rad/update entry (name is e_rad_<group_name>)
rad_uids = [u.split(":")[1] for u in config.get("rad", "update").split(",")]
e_rad_fields = [f"e_rad_{config.get(f'rad:{uid}', 'group_name')}" for uid in rad_uids]
if source_term == "ParticleUpdate_radiative_feedback_BPASS":
    # Mock spectra from create_mock_BPASS_spectra.py, for the single star of the .ini
    from create_mock_BPASS_spectra import photon_rates_per_Msun
    assert config.get("units", "time").split() == ["1", "kyr"] and config.get("units", "mass").split() == ["1", "solarmass"]
    KYR_S = 1e3 * 365 * 86400  # A year is 365 days in dyablo
    stars = "simple_particles:1"
    photon_rate_groups = photon_rates_per_Msun(config.getfloat(stars, "metallicity")) * config.getfloat(stars, "birth_mass") * KYR_S
    # Photons are counted in units of photon_rate * 1 kyr
    value, unit = config.get("units", "photon_rate").split()
    assert unit == "/s"
    photon_rate_groups = photon_rate_groups / (float(value) * KYR_S)
else:
    # The photon rate is split evenly between the radiation groups
    photon_rate = config.getfloat(f"star_feedback:{feedback_uid}", "photon_rate")
    photon_rate_groups = [photon_rate / len(e_rad_fields)] * len(e_rad_fields)

reader = pyablo.XdmfReader()
amr_series = reader.readTimeSeries(xmf_filename)

t0, N0 = None, {}
for amr_fname in amr_series:
    snap = reader.readSnapshot(amr_fname)
    vol = np.asarray(snap.getCellsVolume(range(snap.getNCells())))
    # Use exact time from the h5 file
    with h5py.File(amr_fname.replace(".xmf", ".h5")) as h5:
        t = h5["scalar_data"].attrs["time"]
    if t0 is None:
        t0 = t

    for field, photon_rate_group in zip(e_rad_fields, photon_rate_groups):
        e_rad = np.asarray(snap.readAllFloat(field))
        N = (e_rad * vol).sum()
        N0.setdefault(field, N)

        ################ PHOTON BUDGET ################
        # Every injected photon is still in the box: sum(e_rad * V) = N(t0) + photon_rate_group * (t - t0)
        N_expected = N0[field] + photon_rate_group * (t - t0)
        print(f"t = {t:.6g} {field} : N = {N:.6e} expected = {N_expected:.6e}")
        np.testing.assert_allclose(N, N_expected, rtol=rtol, err_msg=f"{field} at t={t}")

        ################ PROPAGATION ################
        if t == t0:
            continue
        # Look at the source cell (largest e_rad)
        i_src = int(np.argmax(e_rad))
        # Most photons have left the source cell...
        np.testing.assert_array_less(
            e_rad[i_src] * vol[i_src], 0.5 * N,
            err_msg=f"{field} at t={t}: radiation stayed in the source cell",
        )
        # ...and reached its 6 neighbors
        center = np.asarray(snap.getCellsCenter([i_src])[0])
        size = np.asarray(snap.getCellsSize([i_src])[0])
        for offset in np.vstack([np.eye(3), -np.eye(3)]):
            i_nb = snap.getCellFromPosition(list(center + offset * size))
            np.testing.assert_array_less(
                1e-2 * e_rad[i_src], e_rad[i_nb],
                err_msg=f"{field} at t={t}: radiation did not reach the neighbour in direction {offset}",
            )
