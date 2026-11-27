"""A 1-bit sigma-delta modulator, as inside a PDM MEMS microphone, in error-feedback form.

The noise transfer function NTF(z) is a Butterworth high-pass of order L with all its zeros at z = 1 (DC), scaled so
that NTF(inf) = 1 (a causal loop). Its cutoff sets the out-of-band gain, here about 1.5 (Lee's rule for stable 1-bit
modulators). Then
    u[n] = x[n] + w[n],   w = (NTF - 1) e   (strictly causal),   y[n] = 0.5 sgn(u[n]),   e[n] = y[n] - u[n],
so that y = x + NTF e: the signal passes unchanged, the quantization error e is pushed to high frequencies.
"""
import numpy as np
from scipy import signal

FS = 4.5e6


def ntf(order=4, fc=None, oob_gain=1.5):
    """-> (b, a) of NTF(z), with b[0] = a[0] = 1. If fc is None, it is chosen for the requested out-of-band gain."""
    def make(f):
        b, a = signal.butter(order, f, btype="high", fs=FS)
        return b / b[0], a / a[0]
    if fc is None:
        lo, hi = 1e3, FS / 2 * 0.99
        for _ in range(60):                       # out-of-band gain 1/b0_original grows with fc
            mid = np.sqrt(lo * hi)
            b, a = make(mid)
            g = abs(np.polyval(b, -1) / np.polyval(a, -1))       # |NTF| at fs/2
            lo, hi = (mid, hi) if g < oob_gain else (lo, mid)
        fc = np.sqrt(lo * hi)
    return make(fc) + (fc,)


def modulate(x, order=4, oob_gain=1.5):
    """x: input (|x| < ~0.35 for stability) at 4.5 MHz -> 1-bit stream y in {-0.5, +0.5}."""
    b, a, _ = ntf(order, oob_gain=oob_gain)
    c = (b - a)[1:]                                # NTF - 1 = (b - a) / a, strictly causal
    d = a[1:]
    L = len(c)
    e_hist = np.zeros(L); w_hist = np.zeros(L)
    y = np.empty(len(x))
    for n, xn in enumerate(x):
        w = c @ e_hist - d @ w_hist
        u = xn + w
        yn = 0.5 if u >= 0 else -0.5
        e = yn - u
        y[n] = yn
        e_hist = np.roll(e_hist, 1); e_hist[0] = e
        w_hist = np.roll(w_hist, 1); w_hist[0] = w
    return y
