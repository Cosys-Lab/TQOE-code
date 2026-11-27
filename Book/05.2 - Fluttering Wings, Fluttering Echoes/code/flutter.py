"""A 2D model of a fluttering insect: a flat wing hinged at a weakly reflecting body, flapping sinusoidally.

Top view, sonar at the origin facing +x, insect body at (R0, 0). The wing is a flat strip of length L, hinged at the
body, made of N_EL point elements (spacing well below a quarter wavelength, so their coherent sum behaves like a
physical-optics plate: a strong specular glint when the wing faces the sonar, little otherwise). Wing angle
    beta(t) = BETA0 sin(2 pi F_W t) + BETA_OFF,   beta = 0: wing perpendicular to the line of sight.
The echo is computed in the time domain, without approximations: every element returns the call delayed by its
two-way travel time at the moment of reflection, so glints and micro-Doppler both follow from the geometry.
"""
import numpy as np

C = 343.0
FS = 500e3                   # Hz, simulation sampling rate
R0 = 1.0                     # m, range of the insect
L = 0.02                     # m, wing length
N_EL = 60                    # elements along the wing (0.33 mm apart)
F_W = 47.0                   # Hz, wingbeat rate
BETA0 = np.radians(60.0)     # flapping amplitude
BETA_OFF = np.radians(10.0)  # asymmetry of the stroke
BODY = 0.1                   # body echo amplitude relative to one element x N_EL (-20 dB re a full glint)


def beta(t):
    return BETA0 * np.sin(2 * np.pi * F_W * t) + BETA_OFF


def elements(t):
    """Element positions [len(t), N_EL, 2] at times t (body at (R0, 0), wing along (-sin b, cos b))."""
    t = np.atleast_1d(t)
    b = beta(t)[:, None]
    x = np.linspace(L / N_EL, L, N_EL)[None, :]
    return np.stack([R0 - x * np.sin(b), x * np.cos(b)], -1)


def echo(call, t0, fs=FS):
    """Received echo of `call` (samples at fs) emitted at time t0. Each element at its position at the time of
    reflection (iterated once), delayed by its two-way travel time, amplitude 1 (no spreading differences)."""
    n = len(call)
    t_emit = t0 + np.arange(n) / fs
    # reflection happens about R0/c after emission: positions at that time
    p = elements(t_emit + R0 / C)                                   # [n, N_EL, 2]
    r = np.hypot(p[..., 0], p[..., 1])                              # [n, N_EL]
    # received sample k: sum over elements of call(t_rx - 2 r / c). Build on a receive grid.
    tc = np.arange(n) / fs
    out = np.zeros(n)
    for i in range(N_EL):
        tau = 2 * r[:, i] / C - 2 * R0 / C                          # extra delay of element i (relative)
        out += np.interp(tc - tau, tc, call, left=0, right=0)
    return out + BODY * N_EL * call                                 # the body sits at R0 and does not move


def cf_call(duration, f0, fs=FS):
    t = np.arange(int(duration * fs)) / fs
    w = np.ones_like(t)
    nr = int(0.002 * fs)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(nr) / nr)
    w[:nr] = ramp; w[-nr:] = ramp[::-1]
    return np.sin(2 * np.pi * f0 * t) * w


def hfm_call(duration=2.5e-3, f0=80e3, f1=20e3, fs=FS):
    """Hyperbolic FM downsweep f0 -> f1 (eRTIS-like), Hann-tapered 5 % at both ends."""
    n = int(duration * fs)
    t = np.arange(n) / fs
    a, b = 1 / f0, (1 / f1 - 1 / f0) / duration
    x = np.sin(2 * np.pi / b * np.log1p(b * t / a))
    rn = int(0.05 * n)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(rn) / rn)
    x[:rn] *= ramp; x[-rn:] *= ramp[::-1]
    return x


def matched_peak(call, rx):
    """Peak of the matched-filter output (envelope), normalized so that a full glint (N_EL elements in phase) = N_EL."""
    from scipy.signal import fftconvolve, hilbert
    mf = fftconvolve(rx, call[::-1], mode="full")
    return np.abs(hilbert(mf)).max() / np.sum(call ** 2)


def set_insect(L=None, f_w=None, beta0_deg=None, beta_off_deg=None, n_el=None):
    """Change the insect (module-level parameters). Returns the previous values, to restore them."""
    global L_, F_W, BETA0, BETA_OFF, N_EL
    g = globals()
    old = dict(L=g["L"], f_w=g["F_W"], beta0_deg=np.degrees(g["BETA0"]), beta_off_deg=np.degrees(g["BETA_OFF"]),
               n_el=g["N_EL"])
    if L is not None: g["L"] = L
    if f_w is not None: g["F_W"] = f_w
    if beta0_deg is not None: g["BETA0"] = np.radians(beta0_deg)
    if beta_off_deg is not None: g["BETA_OFF"] = np.radians(beta_off_deg)
    if n_el is not None: g["N_EL"] = n_el
    return old
