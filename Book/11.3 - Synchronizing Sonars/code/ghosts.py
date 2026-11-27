"""Ghost images from a second sonar (note 14, Synchronizing Sonars). Imported by make_figures.py.

Two eRTIS-like sonars stand side by side, s apart along y, both looking along x. Sonar A records from its own emission
time. Sonar B emits delta seconds later. An echo of B's call off a reflector P reaches A at
    t = delta + (|P - B| + |P - A|) / c,
so A, which converts time to range with r = c t / 2, sees it at
    r_ghost = (|P - A| + |P - B|) / 2 + c delta / 2,
at the true azimuth of P as seen from A. If delta changes from ping to ping (no synchronization), the ghost moves in
range. If delta is fixed and known (synchronized emission), the ghost stays put.

The image is a simple energyscape model, as in note 12: at every echo, a Gaussian range blur times the broadband PSF
of the horizontal eRTIS layout (incoherent mean of |B|^2 over 20 to 80 kHz), which is shift-invariant in sin(theta).
"""
from pathlib import Path

import numpy as np
import scipy.io

C = 343.0
BAND = np.linspace(20e3, 80e3, 61)
S = 0.30                                            # spacing of the two sonars (m)
A_POS = np.array([0.0, -S / 2])                     # (x, y) of sonar A (B is on its left)
B_POS = np.array([0.0, +S / 2])
REFL = np.array([[1.4, 0.35], [2.3, -0.55], [3.1, 0.75], [2.7, -1.6]])     # (x, y) of the reflectors
R_MAX = 4.0
SIG_R = 0.02                                        # range blur (m), wider than real for visibility


def ertis_py(path):
    m = scipy.io.loadmat(path)["mic_pos_final_pos"] / 1e3
    m = m - m.mean(0)
    return m[:, 0]


class PSF:
    """Broadband delay-and-sum PSF of a horizontal line layout, as a function of du = sin(theta) - sin(theta0)."""

    def __init__(self, py):
        self.du = np.linspace(-2, 2, 4001)
        k = 2 * np.pi * BAND / C
        ph = np.exp(1j * np.einsum("f,u,i->fui", k, self.du, py))
        self.p = np.mean(np.abs(ph.mean(2)) ** 2, 0)

    def __call__(self, du):
        return np.interp(du, self.du, self.p)


def echoes(delta):
    """(range seen by A, azimuth from A in deg, label) of the true echoes and of the ghosts from B's call."""
    out = []
    for P in REFL:
        dA, dB = np.linalg.norm(P - A_POS), np.linalg.norm(P - B_POS)
        th = np.degrees(np.arctan2(P[1] - A_POS[1], P[0] - A_POS[0]))
        out.append((dA, th, "true"))
        out.append(((dA + dB) / 2 + C * delta / 2, th, "ghost"))
    return out


def image(psf, delta, ra, az):
    img = np.zeros((len(ra), len(az)))
    sa = np.sin(np.radians(az))
    for r, th, _ in echoes(delta):
        if 0 < r < ra[-1] + 0.1:
            img += np.exp(-0.5 * ((ra[:, None] - r) / SIG_R) ** 2) * psf(sa - np.sin(np.radians(th)))[None, :]
    return img


def offsets(kind, n, rng, period=0.1):
    """Emission offset delta (s) of sonar B with respect to sonar A, per ping, for four kinds of synchronization."""
    k = np.arange(n)
    if kind == "random":            # independent sonars: any offset within the listening time
        return rng.uniform(-0.002, 0.012, n)
    if kind == "rate":              # free-running sonars with slightly different ping periods (100 ms and 100.4 ms)
        return (0.002 + k * 0.0004 + 0.012) % 0.026 - 0.004
    if kind == "ntp":               # triggered from software clocks synchronized with NTP, 0.5 ms rms
        return 0.008 + 0.0005 * rng.standard_normal(n)
    if kind == "sync":              # synchronized, fixed offset of 8 ms, 1 us rms
        return 0.008 + 1e-6 * rng.standard_normal(n)
    raise ValueError(kind)
