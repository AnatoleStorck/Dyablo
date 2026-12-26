import os
import pyablo
import numpy as np
import sys

import h5py

xmf_filename = sys.argv[1]
rtol = float(sys.argv[2])
rtol_metal = max(rtol, 1e-6)

print("Validate Star Feedback")
print(f"XMF filename : {xmf_filename}")
print(f"Target Precision : {rtol}")

if not os.path.exists(xmf_filename):
    raise FileNotFoundError(f"File {xmf_filename} not found")

reader = pyablo.XdmfReader()
amr_series = reader.readTimeSeries(xmf_filename)
part_series = reader.readTimeSeries(
    xmf_filename.replace("main", "particles_stars_main")
)

m_gas, m_part = [], []
m_gas_all, m_part_all, m_birth_all = [], [], []
v_part_all = []
p_gas, p_part = [], []
e_gas, e_part = [], []
M_metal_gas, M_metal_part = [], []
t = []

for amr_fname, part_fname in zip(amr_series, part_series):
    snap = reader.readSnapshot(amr_fname)
    mg = snap.getTotalMass()
    Ncells = snap.getNCells()
    cells = range(Ncells)
    vol_g = np.asarray(snap.getCellsVolume(cells))
    rhov_g = np.asarray(snap.getMomentum(cells))
    pg = (rhov_g * vol_g[:, None]).sum(axis=0)
    eg = snap.getTotalEnergy()
    Zg = np.array(snap.readAllFloat("metallicity")) / np.array(snap.getDensity(cells))

    # Gas metallicity should be constant: the ejecta carry the ambient composition
    np.testing.assert_allclose(Zg, 1, rtol=rtol_metal)

    t.append(snap.getTime())
    with h5py.File(part_fname.replace(".xmf", ".h5")) as part_snap:
        mm = part_snap["mass"][:]
        vv = np.stack(
            [part_snap[f"v{k}"][:] for k in "xyz"],
            axis=-1,
        )
        mp = mm.sum()
        pp = (mm[:, None] * vv).sum(axis=0)
        ep = (0.5 * mm * (vv**2).sum(axis=1)).sum()

        Zp = part_snap["metallicity"][:]
        tp = part_snap["birth_time"][:]
        mb = part_snap["birth_mass"][:]

        # Particle metallicity should be constant
        np.testing.assert_allclose(Zp, 1, rtol=rtol)

    m_gas.append(mg)
    m_gas_all.append(vol_g * np.asarray(snap.getDensity(cells)))
    m_part.append(mp)
    m_part_all.append(mm)
    m_birth_all.append(mb)
    v_part_all.append(vv)
    p_gas.append(pg)
    p_part.append(pp)
    e_gas.append(eg)
    e_part.append(ep)
    M_metal_part.append((mm * Zp).sum())
    M_metal_gas.append((vol_g * np.asarray(snap.getDensity(cells)) * Zg).sum())

# Convert to numpy arrays
m_gas = np.asarray(m_gas)
m_part = np.asarray(m_part)
p_gas = np.asarray(p_gas)
p_part = np.asarray(p_part)
e_gas = np.asarray(e_gas)
e_part = np.asarray(e_part)
M_metal_gas = np.asarray(M_metal_gas)
M_metal_part = np.asarray(M_metal_part)
t = np.asarray(t)
m_gas_all = np.asarray(m_gas_all)
m_part_all = np.asarray(m_part_all)
m_birth_all = np.asarray(m_birth_all)
v_part_all = np.asarray(v_part_all)

################ SNII MODEL ################
# Same model as ParticleUpdate_feedback.cpp

def raiteri_ms_mass(t_yr, Z):
    """The mass (Msun) of the stars leaving the main sequence at age t_yr"""
    lZ = np.log10(np.clip(Z, 7e-5, 3e-2))
    a0 =  10.13 + 0.07547 * lZ - 0.008084 * lZ**2
    a1 = -4.424 - 0.7939  * lZ - 0.1187   * lZ**2
    a2 =  1.262 + 0.3385  * lZ + 0.05417  * lZ**2
    disc = a1**2 - 4 * a2 * (a0 - np.log10(t_yr))
    if disc <= 0:
        return 120.0
    return 10 ** ((-a1 - np.sqrt(disc)) / (2 * a2))

def raiteri_lifetime(m, Z):
    """The lifetime (yr) of a star of mass m (Msun)"""
    lZ = np.log10(np.clip(Z, 7e-5, 3e-2))
    a0 =  10.13 + 0.07547 * lZ - 0.008084 * lZ**2
    a1 = -4.424 - 0.7939 *  lZ  - 0.1187  * lZ**2
    a2 =  1.262 + 0.3385  * lZ + 0.05417  * lZ**2
    return 10 ** (a0 + a1 * np.log10(m) + a2 * np.log10(m) ** 2)


def kroupa_imf(m1, m2):
    """The number of stars between m2 and m1 (Msun) per solar mass formed"""
    A   = 0.2244557
    ind = -2.3
    return (-A / (ind + 1)) * (m2 ** (ind + 1) - m1 ** (ind + 1))


# Code units of test_star_feedback.ini
Msun = 1.9884e30                 # kg
tenkpc = 10 * 1e3 * 3.085678e16  # m
Myr = 1e6 * 8760 * 3600          # s
E_SNII = 1e51 * 1e-7 / (Msun * (tenkpc / Myr) ** 2)  # code units
t_yr = t * 1e6
Z_star = Zp[0]

################ CONSERVATION ################
# Mass is conserved
np.testing.assert_allclose(m_gas + m_part, m_gas[0] + m_part[0], rtol=rtol)
for i in range(3):
    # Total momentum should be conserved
    np.testing.assert_allclose(p_gas[:, i] + p_part[:, i], p_gas[0, i] + p_part[0, i], rtol=rtol)
# Total metal mass should be conserved
np.testing.assert_allclose(M_metal_gas + M_metal_part, M_metal_gas[0] + M_metal_part[0], rtol=rtol_metal)
# Each supernova injects exactly E_SNII
N_SN = np.round((e_gas + e_part - e_gas[0] - e_part[0]) / E_SNII)
print(f"Number of supernovae : {N_SN[-1]:.0f}")
np.testing.assert_allclose(e_gas + e_part, e_gas[0] + e_part[0] + N_SN * E_SNII, rtol=rtol)
assert np.all(np.diff(N_SN) >= 0), "Number of supernovae should never decrease"

################ STELLAR POPULATION ################
# Velocities and birth masses never change
np.testing.assert_allclose(v_part_all,  np.broadcast_to(v_part_all[0],  v_part_all.shape),  rtol=rtol)
np.testing.assert_allclose(m_birth_all, np.broadcast_to(m_birth_all[0], m_birth_all.shape), rtol=rtol)
# Stars only lose mass
assert np.all(np.diff(m_part_all, axis=0) <= 0), "Stellar mass should never increase"
# First star should never explode (too old)
np.testing.assert_allclose(m_part_all[:, 0], m_part_all[0, 0], rtol=rtol)
# Second star is inside the SNII window from the start
assert m_part_all[-1, 1] < m_part_all[0, 1], "Second star should have exploded"
# Third star doesn't explode before its most massive (40 Msun) progenitors die
t40 = raiteri_lifetime(40, Z_star) / 1e6 + tp[2]
before_t40 = t <= t40
assert before_t40.sum() > 1 and not before_t40.all(), "Outputs should straddle the first SNII of the third star"
np.testing.assert_allclose(m_part_all[before_t40, 2], m_part_all[0, 2], rtol=rtol)
assert m_part_all[-1, 2] < m_part_all[0, 2], "Third star should have exploded"

# Each supernova ejects the mean mass of its 8-40 Msun progenitors (code mass unit is 1 Msun)
dM = -np.diff(m_part)
dN =  np.diff(N_SN)
assert np.all(dM >= 8 * dN * (1 - 1e-6)) and np.all(dM <= 40 * dN * (1 + 1e-6)), \
    "Ejected mass per supernova should be within 8-40 Msun"

# Expected number of supernovae is birth_mass * IMF fraction of the SN window covered by the time window of the run.
N_expected = 0
for mb_i, tp_i in zip(m_birth_all[0], tp):
    age_start, age_end = t_yr[0] - tp_i * 1e6, t_yr[-1] - tp_i * 1e6
    M1 = 120.0 if age_start <= 0 else raiteri_ms_mass(age_start, Z_star)
    M2 = raiteri_ms_mass(age_end, Z_star)
    M1, M2 = min(M1, 40.0), max(M2, 8.0)
    if M1 > M2:
        N_expected += mb_i * kroupa_imf(M1, M2)
print(f"Expected number of supernovae : {N_expected:.1f}")
# Check expected number of supernovae is within 5 sigma of the observed count
assert abs(N_SN[-1] - N_expected) < 5 * np.sqrt(N_expected), \
    f"Number of supernovae {N_SN[-1]} too far from the expected {N_expected:.1f}"
