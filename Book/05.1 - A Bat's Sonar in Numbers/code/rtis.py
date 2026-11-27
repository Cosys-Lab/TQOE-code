"""Sensor constants and microphone layouts of the RTIS family, as fixed by book note 1.2.

The plan (`Book Plan/plan.md`, roadmap) wants these constants in `common/` so that all later figure code imports
them. Book agents may not write to `common/`, so this module lives in the note folder for now. Move it to
`common/rtis.py` (and the layout file to `common/data/`) when Jan agrees.

Frame (Note 7): x forward, y to the left, z up. The microphones lie in the YZ-plane, and a layout is returned as an
array [N, 2] of (p_y, p_z) in meters, centered on the mean position of the microphones.

Sources of the numbers:
  eRTIS   `data/mic_coordinates.mat` (copied from `14 - Synchronizing Sonars/data/`, the same file as Notes 7 and 11),
          Notes 3 and 7 (PDM rate, decimation, record length), Note 9 and the book plan (the call, 80 to 20 kHz).
  uRTIS   pick-and-place list `uSonar_MIC_V1_1_Parlist.txt` (2019) in `Work/Projects/2025 - RTIS Consolidation/
          Sensors/RTIS_HW_DESIGNS/uRTIS/` (read only): 6 x 5 microphones, pitch 3.85 mm.
  HiRIS   pick-and-place list `CPL_MicBoard_1024Element.txt` (2020), same folder, `1024_Mic_Array/`: 32 x 32
          microphones, pitch 3.9 mm.
  nRTIS   board file `nRTIS_Mic_V1A.brd`, same folder, `nRTIS/`: 16 microphones on a circle of radius 8.25 mm around a
          10 mm hole for the emitter (the simulation script of `Work/Projects/2025 - nRTIS` uses 8.32 mm). The lecture
          slide says "a 30 mm circle". TODO (Jan): which one is the nRTIS of the photo?
All arrays use the Knowles SPH0641LU4H-1 PDM MEMS microphone (Note 3 for the eRTIS, the part lists for the others).
"""
from pathlib import Path

import numpy as np
import scipy.io

HERE = Path(__file__).resolve().parents[1]

C = 343.0                 # speed of sound (m/s)
F_PDM = 4.5e6             # PDM clock of the microphones (Hz), Note 3
DECIM = 10                # decimation factor, Note 3
FS = F_PDM / DECIM        # sample rate after decimation (Hz), 450 kHz
BAND = (20e3, 80e3)       # the eRTIS call band of the book (Hz), fixed by Jan on 2026-11-19
CALL_T = 2.5e-3           # duration of the eRTIS call (s), Notes 7 and 9
RECORD_BITS = 163_840     # bits per microphone in one eRTIS measurement, Note 7
RAMP = 0.05               # raised-cosine ramps over 5 % of the call at both ends, Note 9 (TODO Jan: the real ramp)

URTIS_PITCH = 3.85e-3
HIRIS_PITCH = 3.9e-3
NRTIS_RADIUS = 8.25e-3


def grid(ny, nz, dy, dz=None):
    """Regular rectangular grid of ny (along y) by nz (along z) microphones, centered."""
    dz = dy if dz is None else dz
    y = (np.arange(ny) - (ny - 1) / 2) * dy
    z = (np.arange(nz) - (nz - 1) / 2) * dz
    Y, Z = np.meshgrid(y, z)
    return np.c_[Y.ravel(), Z.ravel()]


def ertis():
    """The 32 eRTIS microphones, (p_y, p_z) in m, centered (Note 7, Fig. 2b and Note 11)."""
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    return m - m.mean(0)


def urtis():
    """The 30 uRTIS microphones: 6 along y by 5 along z, pitch 3.85 mm."""
    return grid(6, 5, URTIS_PITCH)


def hiris():
    """The 1024 HiRIS microphones: 32 by 32, pitch 3.9 mm."""
    return grid(32, 32, HIRIS_PITCH)


def nrtis():
    """The 16 nRTIS microphones on a circle around the emitter (radius from the board file, see the TODO above)."""
    a = 2 * np.pi * np.arange(16) / 16
    return NRTIS_RADIUS * np.c_[np.cos(a), np.sin(a)]


def taper(t, T, frac=RAMP):
    """Raised-cosine ramps over frac of the duration at both ends (1 inside, 0 outside [0, T]), as in Note 9."""
    r = frac * T
    a = np.clip(t / r, 0, 1) * np.clip((T - t) / r, 0, 1)
    a = np.where((t < 0) | (t > T), 0.0, a)
    return np.where(a < 1, 0.5 - 0.5 * np.cos(np.pi * a), 1.0)


def call(t, f0=BAND[1], f1=BAND[0], T=CALL_T):
    """The eRTIS call: a hyperbolic sweep from f0 down to f1 in T (the period grows linearly in time, Note 9)."""
    b = (1 / f1 - 1 / f0) / T
    tt = np.clip(t, 0, T)
    return taper(t, T) * np.cos(2 * np.pi / b * np.log1p(b * f0 * tt))


def call_freq(t, f0=BAND[1], f1=BAND[0], T=CALL_T):
    """Instantaneous frequency of the eRTIS call (Hz)."""
    b = (1 / f1 - 1 / f0) / T
    return f0 / (1 + b * f0 * t)
