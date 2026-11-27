"""Wideband (scale) ambiguity functions of four calls: a CW tone, a linear FM sweep, a hyperbolic FM sweep (the eRTIS
call) and a multisine (a sum of tones with random phases). All calls last 2.5 ms, the duration of the eRTIS call that
4.1 and 4.3 use, and have raised-cosine ramps over 5% of their duration.

A reflector moving with radial velocity v (positive: approaching) returns the call time-compressed by the Doppler
factor eta = (c + v) / (c - v): e(t) = sqrt(eta) s(eta (t - T/2) + T/2), compressed about the middle of the call, so
that delays refer to the position of the reflector at mid-call (pure range-Doppler coupling, no motion during the
call). The matched filter correlates the echo with the emitted call. Its envelope over delay, for each velocity, is
the wideband ambiguity function |chi(tau, v)|, normalized to the peak at v = 0. Calls are defined analytically
(complex analytic signals), so the scaled echo is exact.
"""
import numpy as np

C = 343.0
FS = 1.0e6
T0 = 2.5e-3                                                     # duration of all calls (the eRTIS call)
V = np.linspace(-10.0, 10.0, 161)


def taper(t, T, frac=0.05):
    """Raised-cosine ramps over frac of the duration at both ends (1 inside, 0 outside [0, T])."""
    r = frac * T
    a = np.clip(t / r, 0, 1) * np.clip((T - t) / r, 0, 1)
    a = np.where((t < 0) | (t > T), 0.0, a)
    return np.where(a < 1, 0.5 - 0.5 * np.cos(np.pi * a), 1.0)


def cw(t, f0=50e3, T=T0):
    return taper(t, T) * np.exp(2j * np.pi * f0 * t)


def lfm(t, f0=80e3, f1=20e3, T=T0):
    k = (f1 - f0) / T
    return taper(t, T) * np.exp(2j * np.pi * (f0 * t + 0.5 * k * t ** 2))


def hfm(t, f0=80e3, f1=20e3, T=T0):
    """Hyperbolic FM: the period 1/f grows linearly in time (linear-period modulation)."""
    b = (1 / f1 - 1 / f0) / T
    tt = np.clip(t, 0, T)
    return taper(t, T) * np.exp(2j * np.pi / b * np.log1p(b * f0 * tt))


# Multisine: tones on a grid of 1/T from 20 to 80 kHz, each with a random phase. The tones and phases are the same as
# those of the multisine of 4.3 (seed 3), so both chapters show the same call. With a spacing of exactly 1/T, the
# tones are orthogonal over the call, and the call is one period of a periodic signal, so the matched filter has no
# repeated peaks.
MS_T = T0
MS_F = np.arange(np.ceil(20e3 * MS_T), np.floor(80e3 * MS_T) + 1) / MS_T
MS_PH = np.random.default_rng(3).uniform(0, 2 * np.pi, len(MS_F))


def multisine(t, T=MS_T):
    """Sum of the tones MS_F with phases MS_PH, normalized to unit mean power."""
    t = np.asarray(t, dtype=float)
    out = np.zeros(t.shape, complex)
    for f, p in zip(MS_F, MS_PH):
        out += np.exp(1j * (2 * np.pi * f * t + p))
    return taper(t, T) * out / np.sqrt(len(MS_F))


CALLS = {"CW": (cw, T0), "LFM": (lfm, T0), "HFM": (hfm, T0), "MS": (multisine, MS_T)}


def inst_freq(name, n=2000):
    """Instantaneous frequency of a call, from its phase."""
    fn, T = CALLS[name]
    t = np.linspace(0.01 * T, 0.99 * T, n)                  # inside the ramps
    s = fn(t)
    f = np.gradient(np.unwrap(np.angle(s)), t) / (2 * np.pi)
    return t, f


def ambiguity(name, v=V, fs=FS):
    """-> delay axis (s), |chi(tau, v)| [len(v), len(tau)] normalized to the peak at v = 0."""
    fn, T = CALLS[name]
    n = int(round(1.4 * T * fs))
    t = np.arange(n) / fs
    s = fn(t)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    S = np.conj(np.fft.fft(s, nfft))
    out = []
    for vk in v:
        eta = (C + vk) / (C - vk)
        e = np.sqrt(eta) * fn(eta * (t - T / 2) + T / 2)
        r = np.fft.ifft(np.fft.fft(e, nfft) * S)
        out.append(np.abs(np.fft.fftshift(r)))
    A = np.array(out)
    i0 = np.argmin(abs(v))
    A /= A[i0].max()
    tau = (np.arange(nfft) - nfft // 2) / fs
    return tau, A


def width3(tau, a):
    """-3 dB width (s) of the main lobe of the envelope a around its maximum, with linear interpolation of the two
    crossings (the same measure as width3() of 4.1)."""
    p = (a / a.max()) ** 2
    k = int(np.argmax(p))
    lo = k
    while p[lo] >= 0.5:
        lo -= 1
    hi = k
    while p[hi] >= 0.5:
        hi += 1
    left = lo + (0.5 - p[lo]) / (p[lo + 1] - p[lo])
    right = hi - 1 + (p[hi - 1] - 0.5) / (p[hi - 1] - p[hi])
    return (right - left) * (tau[1] - tau[0])


def measures(name, tau, A, v=V):
    """Range resolution (-3 dB width, mm), peak loss and range bias of the matched-filter peak vs velocity."""
    i0 = np.argmin(abs(v))
    res_mm = width3(tau, A[i0]) * C / 2 * 1e3
    peak = A.max(1)
    pos = tau[A.argmax(1)]
    # sub-sample peak position (parabolic)
    for k in range(len(v)):
        j = A[k].argmax()
        if 0 < j < len(tau) - 1:
            y0, y1, y2 = A[k, j - 1], A[k, j], A[k, j + 1]
            d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
            pos[k] = tau[j] + d * (tau[1] - tau[0])
    bias_mm = (pos - pos[i0]) * C / 2 * 1e3
    return dict(res_mm=float(res_mm), peak=peak, bias_mm=bias_mm)
