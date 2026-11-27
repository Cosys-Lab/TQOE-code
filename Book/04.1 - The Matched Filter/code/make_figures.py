"""Figures and numbers for book note 4.1, "The Matched Filter". Writes figures/*.pdf and figures/numbers.tex.

One microphone throughout (no array, no direction). Built up from simple to complex:
  1. the message figure: two reflectors 12 mm apart, seen with four sweeps of 2.5 ms whose bandwidths and center
     frequencies differ, and the -3 dB width of a single echo against center frequency for four bandwidths,
  2. one echo in noise: a short tone, a long tone and a linear sweep with the same peak amplitude (pulse compression),
  3. bandwidth, not frequency: two sweeps of 10 kHz at 25 and 75 kHz, spectrum and matched-filter output,
  4. the gain T * Delta f, measured by simulation for several durations and bandwidths,
  5. sidelobes and windows (weighting G_rx(f) in the frequency domain on receive), with a table of numbers,
  6. the eRTIS call (hyperbolic, 2.5 ms, 80 to 20 kHz): its tilted spectrum, the matched filter, an equalized and
     windowed (mismatched) filter, and a simulated scene with three reflectors in noise.

Signals are real, sampled at f_s = 450 kHz (the eRTIS rate). The matched filter is computed in the frequency domain,
S_MF(jw) = S_M(jw) S_b^*(jw), keeping only the positive frequencies (analytic output, its magnitude is the envelope),
and the output is upsampled 8 times by zero padding so that widths can be read to a fraction of a millimeter.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
C = 343.0
FS = 450e3
UP = 8                         # upsampling of the matched-filter output
INK = "#252D32"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
NUM = {}


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


# ------------------------------------------------------------------ calls
def taper(t, T, frac=0.05):
    """Raised-cosine ramps over frac of the duration at both ends (1 inside, 0 outside [0, T]), as in Note 9."""
    r = frac * T
    a = np.clip(t / r, 0, 1) * np.clip((T - t) / r, 0, 1)
    a = np.where((t < 0) | (t > T), 0.0, a)
    return np.where(a < 1, 0.5 - 0.5 * np.cos(np.pi * a), 1.0)


def tone(t, f=50e3, T=2.5e-3):
    return taper(t, T) * np.cos(2 * np.pi * f * t)


def lfm(t, f0=80e3, f1=20e3, T=2.5e-3):
    k = (f1 - f0) / T
    return taper(t, T) * np.cos(2 * np.pi * (f0 * t + 0.5 * k * t ** 2))


def hfm(t, f0=80e3, f1=20e3, T=2.5e-3):
    """Hyperbolic FM: the period 1/f grows linearly in time. The eRTIS call of Note 9, with the band 80 to 20 kHz."""
    b = (1 / f1 - 1 / f0) / T
    tt = np.clip(t, 0, T)
    return taper(t, T) * np.cos(2 * np.pi / b * np.log1p(b * f0 * tt))


def record(call, delays, amps, n):
    """Microphone signal of n samples: delayed and scaled copies of the call (exact fractional delays)."""
    t = np.arange(n) / FS
    return sum(a * call(t - d) for d, a in zip(delays, amps))


def reference(call, n):
    return call(np.arange(n) / FS)


def mf(x, s, G=None):
    """Analytic matched-filter output (upsampled UP times) of the signal x with the call s (both length n).
    G: optional spectral weighting G(f) on receive (f in Hz, positive frequencies). Returns (lag in s, output)."""
    n = len(x)
    f = np.fft.fftfreq(n, 1 / FS)
    Y = np.fft.fft(x) * np.conj(np.fft.fft(s)) * 2 * (f > 0)
    if G is not None:
        Y = Y * G(np.abs(f))
    Yu = np.zeros(UP * n, complex)
    Yu[: n // 2] = Y[: n // 2]
    return np.arange(UP * n) / (UP * FS), np.fft.ifft(Yu) * UP


def width3(lag, y):
    """-3 dB width (s) of the main lobe of |y| around its maximum, with linear interpolation."""
    p = np.abs(y) ** 2
    p = p / p.max()
    k = int(np.argmax(p))
    lo = k
    while p[lo] >= 0.5:
        lo -= 1
    hi = k
    while p[hi] >= 0.5:
        hi += 1
    dt = lag[1] - lag[0]
    left = lo + (0.5 - p[lo]) / (p[lo + 1] - p[lo])
    right = hi - 1 + (p[hi - 1] - 0.5) / (p[hi - 1] - p[hi])
    return (right - left) * dt


def psl(y):
    """Peak sidelobe level (dB) of |y|: the highest value outside the main lobe (between its first minima)."""
    a = np.abs(y) / np.abs(y).max()
    k = int(np.argmax(a))
    lo = k
    while lo > 0 and a[lo - 1] < a[lo]:
        lo -= 1
    hi = k
    while hi < len(a) - 1 and a[hi + 1] < a[hi]:
        hi += 1
    side = np.concatenate([a[:lo], a[hi + 1:]])
    return 20 * np.log10(side.max())


def mismatch_loss(s, G):
    """SNR loss (dB, positive) of the weighted filter S_b^* G against the matched filter S_b^*, in white noise."""
    n = len(s)
    f = np.fft.fftfreq(n, 1 / FS)
    pos = f > 0
    P = np.abs(np.fft.fft(s)[pos]) ** 2
    g = G(f[pos])
    return -10 * np.log10(np.sum(g * P) ** 2 / (np.sum(P) * np.sum(g ** 2 * P)))


def band_window(kind, flo=20e3, fhi=80e3):
    """Spectral weighting G(f) over the band [flo, fhi], zero outside."""
    def G(f):
        u = (f - flo) / (fhi - flo)
        inside = (u >= 0) & (u <= 1)
        if kind == "hann":
            w = 0.5 - 0.5 * np.cos(2 * np.pi * u)
        elif kind == "hamming":
            w = 0.54 - 0.46 * np.cos(2 * np.pi * u)
        elif kind == "blackman":
            w = 0.42 - 0.5 * np.cos(2 * np.pi * u) + 0.08 * np.cos(4 * np.pi * u)
        else:
            w = np.ones_like(u)
        return np.where(inside, w, 0.0)
    return G


def mm(lag_s):
    return lag_s * C / 2 * 1e3


def db(y, ref=None):
    a = np.abs(y)
    return 20 * np.log10(a / (a.max() if ref is None else ref) + 1e-12)


def legend_below(fig, handles=None, labels=None, ncol=4, y=-0.02):
    if handles is None:
        handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **LEG)


# ------------------------------------------------------------------ figure 1: the message
def fig_message():
    T = 2.5e-3
    calls = [((80e3, 20e3), MAGENTA, "-"), ((60e3, 40e3), AMBER, "-"), ((80e3, 70e3), GREY, "-"),
             ((30e3, 20e3), GREY, "--")]
    r1, sep = 1.0, 0.012
    n = 4500
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.0), gridspec_kw=dict(width_ratios=[1.15, 1]))
    for (f0, f1), col, ls in calls:
        call = lambda t, f0=f0, f1=f1: lfm(t, f0, f1, T)
        x = record(call, [2 * r1 / C, 2 * (r1 + sep) / C], [1, 0.7], n)   # the second reflector is weaker
        lag, y = mf(x, reference(call, n))
        rr = mm(lag) - r1 * 1e3
        sel = (rr > -40) & (rr < 55)
        a.plot(rr[sel], np.abs(y[sel]) / np.abs(y).max(), color=col, lw=1.4, ls=ls,
               label=f"{f0/1e3:.0f} to {f1/1e3:.0f} kHz ($\\Delta f$ = {abs(f0-f1)/1e3:.0f} kHz)")
    for r, fill in ((0, INK), (sep * 1e3, "white")):
        a.axvline(r, color=INK, lw=0.6, ls=":", zorder=0)
        a.plot(r, -0.06, marker="^", color=INK, mfc=fill, ms=6, mew=0.9, clip_on=False, ls="none")
    a.set_ylim(-0.08, 1.05)
    a.set_xlim(-40, 55)
    a.set_xlabel("Range $r - 1$ m (mm)")
    a.set_ylabel("Envelope (normalized)")
    a.set_title("a) Two Reflectors 12 mm Apart", loc="left", fontsize=10)
    num("sepMm", sep * 1e3)

    # b) -3 dB width of one echo against center frequency, for four bandwidths
    widths = {}
    for df, col in [(60e3, MAGENTA), (40e3, TEAL), (20e3, AMBER), (10e3, GREY)]:
        fc = np.arange(20e3, 80.1e3, 2.5e3)
        fc = fc[(fc - df / 2 >= 15e3) & (fc + df / 2 <= 85e3)]
        w = []
        for f in fc:
            call = lambda t, f=f: lfm(t, f + df / 2, f - df / 2, T)
            x = record(call, [3e-3], [1], 2400)
            lag, y = mf(x, reference(call, 2400))
            w.append(mm(width3(lag, y)))
        w = np.array(w)
        widths[df] = (fc, w)
        b.plot(fc / 1e3, w, "o-", color=col, ms=2.5, lw=1.2, label=f"$\\Delta f$ = {df/1e3:.0f} kHz")
        b.axhline(C / (2 * df) * 1e3, color=col, lw=0.8, ls="--")
    b.set_xlabel("Center frequency $f_c$ (kHz)")
    b.set_ylabel("$-3$ dB width (mm)")
    b.set_ylim(0, 20)
    b.set_xlim(15, 85)
    b.set_title("b) Width of One Echo", loc="left", fontsize=10)
    fig.tight_layout()
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, **LEG)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, **LEG)
    print_lines(fig).savefig(FIG / "message.pdf")
    plt.close(fig)
    # ratio of the -3 dB width to c/(2 Delta f), and its spread over center frequency
    ratios = np.concatenate([w / (C / (2 * df) * 1e3) for df, (fc, w) in widths.items()])
    num("widthRatio", ratios.mean(), "{:.2f}")
    spread = max(np.ptp(w) for fc, w in widths.values())
    num("widthSpreadMm", spread, "{:.2f}")
    num("wSixty", widths[60e3][1].mean(), "{:.1f}")
    num("wTen", widths[10e3][1].mean(), "{:.1f}")
    num("resSixty", C / (2 * 60e3) * 1e3, "{:.1f}")
    num("resForty", C / (2 * 40e3) * 1e3, "{:.1f}")
    num("resTwenty", C / (2 * 20e3) * 1e3, "{:.1f}")
    num("resTen", C / (2 * 10e3) * 1e3, "{:.1f}")


# ------------------------------------------------------------------ figure 2: one echo in noise, pulse compression
def fig_compress():
    rng = np.random.default_rng(4)
    r0 = 1.0
    n = 6000
    sigma = 2.0
    noise = sigma * rng.standard_normal(n)
    calls = [("a) Short Tone, 0.1 ms", lambda t: tone(t, 50e3, 0.1e-3), GREY, 0.1e-3),
             ("b) Long Tone, 2.5 ms", lambda t: tone(t, 50e3, 2.5e-3), AMBER, 2.5e-3),
             ("c) Sweep, 2.5 ms, 80 to 20 kHz", lambda t: lfm(t, 80e3, 20e3, 2.5e-3), MAGENTA, 2.5e-3)]
    fig, ax = plt.subplots(2, 3, figsize=(6.3, 3.5), sharex=True)
    t = np.arange(n) / FS
    out = {}
    for j, (title, call, col, Tc) in enumerate(calls):
        x = record(call, [2 * r0 / C], [1], n) + noise
        s = reference(call, n)
        lag, y = mf(x, s)
        _, yn = mf(noise, s)
        floor = np.sqrt(np.mean(np.abs(yn) ** 2))
        rt = t * C / 2
        ax[0, j].axvspan(r0, r0 + Tc * C / 2, color="#e6e6ea", zorder=0)   # where the echo is in the signal
        ax[0, j].plot(rt, x, color=col, lw=0.4)
        ax[0, j].plot(r0, -9, marker="^", color=INK, ms=6, clip_on=False)
        ax[0, j].set_ylim(-9, 9)
        ax[0, j].set_title(title, loc="left", fontsize=9)
        rl = lag * C / 2
        ax[1, j].plot(rl, db(y, floor), color=col, lw=0.9)
        ax[1, j].axhline(0, color=INK, lw=0.6, ls=":")
        ax[1, j].set_ylim(-15, 30)
        ax[1, j].set_xlim(0.5, 1.6)
        ax[1, j].set_xlabel("Range $r$ (m)")
        ax[1, j].plot(r0, -15, marker="^", color=INK, ms=6, clip_on=False)
        _, yc = mf(record(call, [2 * r0 / C], [1], n), s)          # the echo alone: its peak against the noise
        out[j] = (20 * np.log10(np.abs(yc).max() / floor), mm(width3(lag, yc)))
    ax[0, 0].set_ylabel("Microphone signal\nbefore the filter")
    ax[1, 0].set_ylabel("Envelope above the\nnoise (dB)")
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    fig.savefig(FIG / "compress.pdf")
    plt.close(fig)
    num("snrShort", out[0][0])
    num("snrLongTone", out[1][0])
    num("snrSweep", out[2][0])
    num("wShortMm", out[0][1])
    num("wLongToneCm", out[1][1] / 10)
    num("wSweepMm", out[2][1], "{:.1f}")
    num("energyRatioDb", 10 * np.log10(2.5 / 0.1), "{:.0f}")
    num("toneLongCm", C * 2.5e-3 / 2 * 100, "{:.0f}")
    num("toneShortMm", C * 0.1e-3 / 2 * 1e3, "{:.0f}")


# ------------------------------------------------------------------ figure 3: bandwidth, not frequency
def fig_carrier():
    T = 2.5e-3
    calls = [("b) 30 to 20 kHz", (30e3, 20e3), GREY), ("c) 80 to 70 kHz", (80e3, 70e3), AMBER)]
    n = 2400
    fig, ax = plt.subplots(1, 3, figsize=(9.2, 2.7), gridspec_kw=dict(width_ratios=[1.1, 1, 1]))
    for title, (f0, f1), col in calls:
        call = lambda t, f0=f0, f1=f1: lfm(t, f0, f1, T)
        s = reference(call, n)
        f = np.fft.rfftfreq(8 * n, 1 / FS)
        P = np.abs(np.fft.rfft(s, 8 * n)) ** 2
        ax[0].plot(f / 1e3, 10 * np.log10(P / P.max() + 1e-12), color=col, lw=1.2,
                   label=f"{f0/1e3:.0f} to {f1/1e3:.0f} kHz")
        x = record(call, [3e-3], [1], n)
        lag, y = mf(x, s)
        rr = mm(lag - 3e-3)
        sel = np.abs(rr) < 40
        j = 1 if f0 < 50e3 else 2
        ax[j].plot(rr[sel], np.real(y[sel]) / np.abs(y).max(), color=col, lw=0.7)
        ax[j].plot(rr[sel], np.abs(y[sel]) / np.abs(y).max(), color=INK, lw=1.2, label="envelope")
        ax[j].set_title(title, loc="left", fontsize=10)
        ax[j].set_xlabel("Range offset (mm)")
        ax[j].set_ylim(-1.1, 1.1)
    ax[0].set_xlim(0, 100)
    ax[0].set_ylim(-40, 3)
    ax[0].set_xlabel("Frequency $f$ (kHz)")
    ax[0].set_ylabel("$|S_b(j\\omega)|^2$ (dB)")
    ax[0].set_title("a) Spectra", loc="left", fontsize=10)
    ax[1].set_ylabel("Matched filter (normalized)")
    h = ax[0].get_legend_handles_labels()
    h2 = ax[1].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h[0] + h2[0][:1], h[1] + h2[1][:1], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, **LEG)
    print_lines(fig).savefig(FIG / "carrier.pdf")
    plt.close(fig)
    num("periodLowMm", C / 25e3 / 2 * 1e3, "{:.1f}")
    num("periodHighMm", C / 75e3 / 2 * 1e3, "{:.1f}")


# ------------------------------------------------------------------ figure 4: the gain T * Delta f
def fig_gain():
    rng = np.random.default_rng(7)
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    dev = []
    for df, col in [(60e3, MAGENTA), (20e3, TEAL), (5e3, AMBER)]:
        g_meas, tb = [], []
        for T in [0.25e-3, 0.5e-3, 1e-3, 2.5e-3, 5e-3]:
            if df * T < 2:
                continue
            fc = 50e3
            call = lambda t: lfm(t, fc + df / 2, fc - df / 2, T)
            n = 2 ** 16
            s = reference(call, n)
            E = np.sum(s ** 2)
            p_in = E / (T * FS)                         # mean power of the echo over its duration
            f = np.fft.fftfreq(n, 1 / FS)
            mask = (np.abs(f) >= fc - df / 2) & (np.abs(f) <= fc + df / 2)
            acc_in, acc_out = 0.0, 0.0
            for _ in range(8):
                w = np.real(np.fft.ifft(np.fft.fft(rng.standard_normal(n)) * mask))
                acc_in += np.mean(w ** 2)
                _, yn = mf(w, s)
                acc_out += np.mean(np.abs(yn) ** 2)
            snr_in = p_in / (acc_in / 8)
            _, ys = mf(s, s)
            snr_out = np.abs(ys).max() ** 2 / (acc_out / 8)
            g_meas.append(10 * np.log10(snr_out / snr_in))
            tb.append(10 * np.log10(T * df))
        g_meas, tb = np.array(g_meas), np.array(tb)
        dev.append(np.max(np.abs(g_meas - tb)))
        ax.plot(tb, g_meas, "o", color=col, ms=5, label=f"$\\Delta f$ = {df/1e3:.0f} kHz")
    xx = np.array([0, 30])
    ax.plot(xx, xx, color=INK, lw=0.8, ls="--", label="$10 \\log_{10}(T \\cdot \\Delta f)$")
    ax.set_xlim(0, 27)
    ax.set_ylim(0, 27)
    ax.set_xlabel("$10 \\log_{10}(T \\cdot \\Delta f)$ (dB)")
    ax.set_ylabel("Measured gain (dB)")
    ax.legend(loc="upper left", **LEG)
    fig.tight_layout()
    fig.savefig(FIG / "gain.pdf")
    plt.close(fig)
    num("gainDev", max(dev), "{:.1f}")
    num("tbErtis", 2.5e-3 * 60e3, "{:.0f}")
    num("tbErtisDb", 10 * np.log10(2.5e-3 * 60e3), "{:.1f}")


# ------------------------------------------------------------------ figure 5: sidelobes and windows
def fig_windows():
    T = 2.5e-3
    call = lambda t: lfm(t, 80e3, 20e3, T)
    n = 4500
    s = reference(call, n)
    r1, r2, weak_db = 1.0, 1.02, -40.0
    x = record(call, [2 * r1 / C, 2 * r2 / C], [1, 10 ** (weak_db / 20)], n)
    xs = record(call, [2 * r1 / C], [1], n)
    kinds = [("rect", "no window (matched filter)", GREY), ("hann", "Hann", MAGENTA), ("blackman", "Blackman", TEAL)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.0), gridspec_kw=dict(width_ratios=[0.8, 1.4]))
    f = np.linspace(0, 100e3, 1001)
    rows = []
    for kind, lab, col in kinds + [("hamming", "Hamming", None)]:
        G = None if kind == "rect" else band_window(kind)
        lag, y = mf(xs, s, G)
        w = mm(width3(lag, y))
        p = psl(y)
        loss = 0.0 if G is None else mismatch_loss(s, G)
        rows.append((kind, w, p, loss))
        if col is None:
            continue
        a.plot(f / 1e3, np.ones_like(f) * ((f >= 20e3) & (f <= 80e3)) if G is None else G(f), color=col, lw=1.3,
               label=lab)
        lag, y = mf(x, s, G)
        _, y1 = mf(xs, s, G)
        rr = mm(lag) - r1 * 1e3
        sel = (rr > -30) & (rr < 50)
        b.plot(rr[sel], db(y[sel], np.abs(y1).max()), color=col, lw=1.0, label=lab)
    for r, ms in [(0, "^"), ((r2 - r1) * 1e3, "^")]:
        b.plot(r, -78, marker=ms, color=INK, ms=5.5, clip_on=False, mfc=INK if r == 0 else "white")
    # guide lines that can be seen (Jan, v3: 'still no visible vert line'): dashed, on top, labelled
    for r, lab in ((0, "strong echo"), ((r2 - r1) * 1e3, "weak echo")):
        b.axvline(r, color=AMBER if r else INK, lw=1.3, ls="--", zorder=5)
        b.text(r + 1.0, -8, lab, fontsize=8.5, color=AMBER if r else INK, ha="left", va="top", zorder=6,
               bbox=dict(fc="white", ec="none", pad=0.4))
    b.set_ylim(-78, 3)
    b.set_xlim(-30, 50)
    b.set_xlabel("Range $r - 1$ m (mm)")
    b.set_ylabel("Envelope (dB)")
    b.set_title("b) A Strong and a Weak Echo", loc="left", fontsize=10)
    for fe in (20, 80):
        a.axvline(fe, color=AMBER, lw=1.3, ls="--", zorder=5)
    a.text(50, 1.05, "band of the call", fontsize=8.5, color=AMBER, ha="center", va="bottom")
    a.set_xlim(0, 100)
    a.set_ylim(0, 1.1)
    a.set_xlabel("Frequency $f$ (kHz)")
    a.set_ylabel("Weighting $G_{\\mathrm{rx}}(j\\omega)$")
    a.set_title("a) Spectral Weighting", loc="left", fontsize=10)
    fig.tight_layout()
    h, l = b.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=9.5, frameon=False,
               handlelength=2.5)
    print_lines(fig).savefig(FIG / "windows.pdf")
    plt.close(fig)
    names = {"rect": "Rect", "hann": "Hann", "blackman": "Black", "hamming": "Hamm"}
    for kind, w, p, loss in rows:
        num(f"w{names[kind]}", w, "{:.1f}")
        num(f"psl{names[kind]}", p, "{:.1f}")
        num(f"loss{names[kind]}", loss, "{:.2f}")
    num("weakDb", weak_db)
    num("weakSepMm", (r2 - r1) * 1e3)


# ------------------------------------------------------------------ figure 6: the eRTIS call
def fig_ertis():
    T = 2.5e-3
    n = 4500
    he = reference(lambda t: hfm(t, 80e3, 20e3, T), n)
    le = reference(lambda t: lfm(t, 80e3, 20e3, T), n)
    f = np.fft.rfftfreq(8 * n, 1 / FS)
    Ph = np.abs(np.fft.rfft(he, 8 * n)) ** 2
    Pl = np.abs(np.fft.rfft(le, 8 * n)) ** 2
    ref = Ph.max()
    # equalized + Hann: G = Hann / |S_b|^2 over the band (normalized), a mismatched filter with a Hann-shaped output
    fh = np.fft.fftfreq(n, 1 / FS)
    Sh = np.abs(np.fft.fft(he)) ** 2
    hann = band_window("hann")

    rect = band_window("rect")

    def G_eq(ff):
        P = np.interp(ff, np.abs(fh[: n // 2]), Sh[: n // 2])
        return hann(ff) / np.maximum(P, 1e-9 * P.max())

    def G_flat(ff):
        P = np.interp(ff, np.abs(fh[: n // 2]), Sh[: n // 2])
        return rect(ff) / np.maximum(P, 1e-3 * P.max())

    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.0), gridspec_kw=dict(width_ratios=[1, 1.25]))
    a.plot(f / 1e3, 10 * np.log10(Ph / ref + 1e-12), color=TEAL, lw=1.3, label="hyperbolic (eRTIS)")
    a.plot(f / 1e3, 10 * np.log10(Pl / ref + 1e-12), color=GREY, lw=1.3, label="linear")
    a.set_xlim(0, 100)
    a.set_ylim(-30, 3)
    a.set_xlabel("Frequency $f$ (kHz)")
    a.set_ylabel("$|S_b(j\\omega)|^2$ (dB)")
    a.set_title("a) Spectra, 80 to 20 kHz, 2.5 ms", loc="left", fontsize=10)
    tilt = 10 * np.log10(np.mean(Ph[(f > 24e3) & (f < 26e3)]) / np.mean(Ph[(f > 64e3) & (f < 66e3)]))
    num("tiltDb", tilt, "{:.1f}")
    num("tiltTheoryDb", 20 * np.log10(65 / 25), "{:.1f}")
    b_h = (1 / 20e3 - 1 / 80e3) / T                  # the frequency the sweep reaches at the end of its start ramp
    num("rampTopKHz", 1 / (1 / 80e3 + b_h * 0.05 * T) / 1e3, "{:.0f}")
    num("rampBotKHz", 1 / (1 / 80e3 + b_h * 0.95 * T) / 1e3, "{:.0f}")
    num("rampLinTopKHz", 80 - 60 * 0.05, "{:.0f}")

    x = record(lambda t: hfm(t, 80e3, 20e3, T), [3e-3], [1], n)
    xl = record(lambda t: lfm(t, 80e3, 20e3, T), [3e-3], [1], n)
    res = {}
    for key, xx, ss, G, col, lab in [("lin", xl, le, None, GREY, "linear sweep, matched filter"),
                                     ("hyp", x, he, None, TEAL, "eRTIS call, matched filter"),
                                     ("flat", x, he, G_flat, AMBER, "eRTIS call, equalized"),
                                     ("eq", x, he, G_eq, MAGENTA, "eRTIS call, equalized and Hann")]:
        lag, y = mf(xx, ss, G)
        rr = mm(lag - 3e-3)
        sel = np.abs(rr) < 25
        b.plot(rr[sel], db(y[sel]), color=col, lw=1.2, label=lab)
        res[key] = (mm(width3(lag, y)), psl(y), 0.0 if G is None else mismatch_loss(he, G))
    b.set_ylim(-60, 3)
    b.set_xlim(-25, 25)
    b.set_xlabel("Range offset (mm)")
    b.set_ylabel("Envelope (dB)")
    b.set_title("b) Matched-Filter Output, One Echo", loc="left", fontsize=10)
    fig.tight_layout()
    h = a.get_legend_handles_labels()
    h2 = b.get_legend_handles_labels()
    fig.legend(h2[0], h2[1], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, **LEG)
    print_lines(fig).savefig(FIG / "ertis.pdf")
    plt.close(fig)
    for key, nm in [("lin", "Lin"), ("hyp", "Hyp"), ("flat", "Flat"), ("eq", "Eq")]:
        num(f"wErtis{nm}", res[key][0], "{:.1f}")
        num(f"pslErtis{nm}", res[key][1], "{:.1f}")
        num(f"lossErtis{nm}", res[key][2], "{:.1f}")
    return G_eq


# ------------------------------------------------------------------ figure 7: a scene with one microphone
def fig_scene(G_eq):
    rng = np.random.default_rng(11)
    T = 2.5e-3
    call = lambda t: hfm(t, 80e3, 20e3, T)
    n = 6000
    s = reference(call, n)
    refl = [("cable", 0.80, 10 ** (-15 / 20)), ("leg", 1.20, 1.0), ("wall", 1.25, 1.5)]
    clean = record(call, [2 * r / C for _, r, _ in refl], [a for *_, a in refl], n)
    # in-band SNR of the table leg echo: 10 dB (noise band-limited to the call band)
    f = np.fft.fftfreq(n, 1 / FS)
    mask = (np.abs(f) >= 20e3) & (np.abs(f) <= 80e3)
    w = np.real(np.fft.ifft(np.fft.fft(rng.standard_normal(n)) * mask))
    p_leg = np.sum(s ** 2) / (T * FS)
    snr_leg = 10.0
    w *= np.sqrt(p_leg / 10 ** (snr_leg / 10) / np.mean(w ** 2))
    x = clean + w
    num("snrLegIn", snr_leg)
    num("snrCableIn", snr_leg - 15)
    num("cableDb", -15)
    num("wallDb", 20 * np.log10(1.5), "{:.1f}")
    fig, (a, b) = plt.subplots(2, 1, figsize=(9.2, 4.6), sharex=True)
    t = np.arange(n) / FS
    a.plot(t * C / 2, x, color=GREY, lw=0.4, label="microphone signal")
    a.plot(t * C / 2, clean, color=INK, lw=0.4, label="echoes without noise")
    a.set_ylabel("Microphone signal")
    a.set_title("a) One Microphone, Three Reflectors", loc="left", fontsize=10)
    a.set_ylim(-4, 4)
    for key, G, col, lab in [("mf", None, TEAL, "matched filter"), ("eq", G_eq, MAGENTA, "equalized and Hann")]:
        lag, y = mf(x, s, G)
        _, yn = mf(w, s, G)
        floor = np.sqrt(np.mean(np.abs(yn) ** 2))
        b.plot(lag * C / 2, db(y, floor), color=col, lw=0.9, label=lab)
        if key == "mf":
            k = np.argmin(np.abs(lag * C / 2 - 0.80))
            num("snrCableOut", 20 * np.log10(np.abs(y[k - 40:k + 40]).max() / floor))
            k = np.argmin(np.abs(lag * C / 2 - 1.20))
            num("snrLegOut", 20 * np.log10(np.abs(y[k - 40:k + 40]).max() / floor))
    b.axhline(0, color=INK, lw=0.6, ls=":")
    for _, r, _ in refl:
        b.plot(r, -10, marker="^", color=INK, ms=5, clip_on=False)
        a.plot(r, -4, marker="^", color=INK, ms=5, clip_on=False)
    b.set_ylim(-10, 40)
    b.set_xlim(0.6, 1.9)
    b.set_xlabel("Range $r$ (m)")
    b.set_ylabel("Envelope above the noise (dB)")
    b.set_title("b) After the Matched Filter", loc="left", fontsize=10)
    fig.tight_layout()
    h1 = a.get_legend_handles_labels()
    h2 = b.get_legend_handles_labels()
    lg = fig.legend(h1[0] + h2[0], h1[1] + h2[1], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, **LEG)
    for ln in lg.get_lines():                     # the traces are hairlines: thicker handles, so their colors read
        ln.set_linewidth(1.6)
    print_lines(fig).savefig(FIG / "scene.pdf")
    plt.close(fig)
    num("echoLenCm", C * T / 2 * 100, "{:.0f}")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    fig_message()
    fig_compress()
    fig_carrier()
    fig_gain()
    fig_windows()
    G_eq = fig_ertis()
    fig_scene(G_eq)
    with open(FIG / "numbers.tex", "w") as fh:
        fh.write("% generated by code/make_figures.py, do not edit\n")
        for k, v in NUM.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    for k, v in NUM.items():
        print(f"{k:16s} {v}")


if __name__ == "__main__":
    main()
