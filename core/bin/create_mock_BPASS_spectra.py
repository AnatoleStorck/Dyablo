"""
Generate a dummy spectra file in the format of a real BPASS spectra file to test ParticleUpdate_radiative_feedback_BPASS.

    one (n_wvl, n_age) dataset of L_λ [erg/s/Å/Msun] per metallicity tag.

L_λ is a straight line inside each radiation group of the .ini, from one group edge to the other.
Its the same at every age, and scaled by 1 + (metallicity index) to test the metallicity interpolation.
"""

import numpy as np
import h5py

HC_EV_A  = 12398.419     # h*c [eV  * Å]
HC_ERG_A = 1.9864458e-8  # h*c [erg * Å]

METAL_NAMES = ["zem5", "zem4", "z001", "z002", "z003", "z004",
               "z006", "z008", "z010", "z014", "z020", "z030", "z040"]
METAL_VALS  = np.array([1e-5, 1e-4, 1e-3, 2e-3,  3e-3,  4e-3,
                        6e-3, 8e-3, 1e-2, 1.4e-2, 2e-2, 3e-2, 4e-2])
N_AGES = 51
WVLS_A      = np.arange(int(24.796838), int(2214.0034) + 1)      # 1 Å spacing

EDGES_EV = np.array([11.2, 13.6, 15.2, 24.59, 54.42])       # eV
L_EDGES  = np.array([1.0,  3.0,  2.0,  4.0,   1.0]) * 1e24  # erg/s/Å/Msun

def straight_line_go_brrr(wvl):
    """Create a straight line spectrum in each radiation group, from one group edge to the other, for the given wavelengths [Å]"""
    return np.interp(wvl, HC_EV_A / EDGES_EV[::-1], L_EDGES[::-1])

def photon_rates_per_Msun(Z):

    """Photon rate [photons/s/Msun] in each group, for metallicity Z"""
    amp = np.interp(Z, METAL_VALS, 1 + np.arange(len(METAL_VALS)))

    lo = HC_EV_A / EDGES_EV[1:]
    hi = HC_EV_A / EDGES_EV[:-1]

    f = lambda w: straight_line_go_brrr(w) * w / HC_ERG_A

    return amp * (hi - lo) / 6 * (f(lo) + 4 * f((lo + hi) / 2) + f(hi)) # <- Simpson's rule for the integral of f(w) dw from lo to hi

if __name__ == "__main__":
    with h5py.File("reduced_spectra-bin-imf_300.C3K.a+00.5.6to500eV.h5", "w") as f:
        for im, m in enumerate(METAL_NAMES):
            f.create_dataset(m, data=np.tile((1 + im) * straight_line_go_brrr(WVLS_A)[:, None], (1, N_AGES)))
