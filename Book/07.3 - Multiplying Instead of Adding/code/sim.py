"""A 2D eRTIS-like simulation in the horizontal plane, and four beamformers: DAS, DMAS2, DMAS3 and DMAS3 x CF.

The array: the 32 real eRTIS microphone positions (data/mic_coordinates.mat, copied from
`03 - PDM Microphones and Decimation/data/pdm_noise_2026-10-31/`), projected onto the horizontal axis y (the in-plane
coordinate along the array's long side, p_y(i)), centred. Emitter at the origin. Point reflectors at (r, theta),
azimuth theta positive to the left (horizontal plane, elevation varphi = 0). Signals at 450 kHz, a hyperbolic FM call
80 -> 20 kHz (2.5 ms), white sensor noise. N = 32 microphones, index i.

The beamformers follow the lab's implementation, `2026 - Sonar Deconvolution/sondec/dmas.py` (after Jansen, Daems and
Steckel, "Delay-Multiply-And-Sum Beamforming for Real-Time In-Air Acoustic Imaging", arXiv 2511.09165):
matched filter -> far-field steering delays tau_i(psi) = sin(theta) p_y(i) / c (exact, in the frequency domain) ->
beamformer -> envelope (|.| and a low-pass) -> mean power per range cell, P(r, psi).
With the aligned matched-filtered signals s~_i[k] = s_MF_i[k - fs tau_i(psi)] (`xd` below):
    DAS          sum_i s~_i (the note writes the mean, 1/N sum_i, the images are normalized anyway)
    DMAS order n signed n-th roots s^_i = sgn(s~_i)|s~_i|^(1/n), then the n-th elementary symmetric polynomial of the
                 s^_i (all products of n different channels), from the power sums p_q = sum_i s^_i^q:
                 e2 = (p1^2 - p2)/2,   e3 = (p1^3 + 2 p3 - 3 p1 p2)/6
    CF           (sum_i s~_i)^2 / (N sum_i s~_i^2)
"""
from pathlib import Path

import numpy as np
import scipy.io
from scipy import signal

HERE = Path(__file__).resolve().parents[1]
C = 343.0
FS = 450e3
F_HI, F_LO, T_CALL = 80e3, 20e3, 2.5e-3
LP_HZ = 30e3                 # envelope low-pass (as sondec/dmas.py)
R_MAX = 4.0
DR = 0.01                    # range cells
TH = np.radians(np.arange(-90, 90.01, 0.5))


def mics():
    p = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"][:, 0] / 1e3   # mm -> m
    return p - p.mean()


def call():
    n = int(round(T_CALL * FS)); t = np.arange(n) / FS
    a, b = 1 / F_HI, (1 / F_LO - 1 / F_HI) / T_CALL
    x = np.sin(2 * np.pi / b * np.log1p(b * t / a))
    return x * signal.windows.tukey(n, 0.1)


def record(targets, noise=0.0, seed=0):
    """targets: list of (r [m], theta [deg], amplitude at 1 m). -> microphone signals s_M_i [N mics, samples] at FS."""
    y = mics(); s = call()
    n = int(2 * R_MAX / C * FS) + len(s) + 64
    f = np.fft.rfftfreq(n, 1 / FS); S = np.fft.rfft(s, n)
    X = np.zeros((len(y), len(f)), complex)
    for r, th, a in targets:
        q = r * np.array([np.cos(np.radians(th)), np.sin(np.radians(th))])
        d_back = np.hypot(q[0], q[1] - y)                         # reflector -> each microphone
        tau = (r + d_back) / C
        X += (a / r ** 2) * S[None] * np.exp(-2j * np.pi * f[None] * tau[:, None])
    x = np.fft.irfft(X, n)
    rng = np.random.default_rng(seed)
    return x + noise * rng.standard_normal(x.shape)


def elementary(sr, n):
    """n-th elementary symmetric polynomial over axis 1 of sr, from the power sums (Newton's identities):
    e_0 = 1,  e_q = (1/q) sum_{l=1..q} (-1)^(l-1) e_(q-l) p_l,  p_l = sum_i s^_i^l.  O(N n) instead of O(N^n)."""
    P = [None] + [(sr ** i).sum(1) for i in range(1, n + 1)]
    e = [np.ones_like(P[1])]
    for k in range(1, n + 1):
        e.append(sum((-1) ** (i - 1) * e[k - i] * P[i] for i in range(1, k + 1)) / k)
    return e[n]


def images(x, methods=("DAS", "DMAS2", "DMAS3", "DMAS3CF", "DMAS5", "DMAS5CF"), th=TH, chunk=40):
    """Microphone signals [N mics, samples] -> {method: power image P(r, psi) [n_r, n_theta]} and the range axis."""
    y = mics(); n_mic, n = x.shape
    nf = 2 * n
    f = np.fft.rfftfreq(nf, 1 / FS)
    s = call()
    MF = np.conj(np.fft.rfft(s, nf)) / np.sum(s ** 2)
    band = (f >= 15e3) & (f <= 80e3)
    X = np.fft.rfft(x, nf) * MF[None] * band[None]                # matched filter, band-limited
    lp = (f <= LP_HZ).astype(float)
    t = np.arange(nf) / FS
    r_edges = np.arange(0.2, R_MAX + 1e-9, DR)
    cell = np.digitize(C * t / 2, r_edges) - 1
    ok = (cell >= 0) & (cell < len(r_edges) - 1)
    out = {m: np.zeros((len(r_edges) - 1, len(th))) for m in methods}
    counts = np.bincount(cell[ok], minlength=len(r_edges) - 1)
    for j0 in range(0, len(th), chunk):
        thc = th[j0:j0 + chunk]
        # steering: a source at theta reaches mic i earlier by y_i sin(theta)/c: delay it by that amount
        st = np.exp(-2j * np.pi * f[None, None, :] * (y[None, :, None] * np.sin(thc)[:, None, None] / C))
        xd = np.fft.irfft(X[None] * st, nf, axis=-1)              # [directions, N mics, T] aligned real signals
        das = xd.sum(1)
        res = {}
        if "DAS" in methods:
            res["DAS"] = das
        for order in (2, 3, 4, 5):
            if any(m.startswith(f"DMAS{order}") for m in methods):
                sr = np.sign(xd) * np.abs(xd) ** (1.0 / order)
                S_ = elementary(sr, order)
                if f"DMAS{order}" in methods:
                    res[f"DMAS{order}"] = S_
                if f"DMAS{order}CF" in methods:
                    cf = das ** 2 / (n_mic * (xd ** 2).sum(1) + 1e-30)
                    res[f"DMAS{order}CF"] = S_ * cf
        for m, v in res.items():
            env = np.fft.irfft(np.fft.rfft(np.abs(v), axis=-1) * lp, nf, axis=-1).clip(0)
            pw = env ** 2
            img = np.stack([np.bincount(cell[ok], weights=p[ok], minlength=len(r_edges) - 1) for p in pw], 1)
            out[m][:, j0:j0 + chunk] = img / np.maximum(counts, 1)[:, None]
    return out, 0.5 * (r_edges[1:] + r_edges[:-1])
