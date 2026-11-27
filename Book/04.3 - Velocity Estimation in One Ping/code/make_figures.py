"""Figures and numbers for book note 4.3, "Velocity Estimation in One Ping". Writes figures/*.pdf and figures/numbers.tex.

One emitter and one microphone throughout (no array, no direction). Built up from simple to complex:
  1. the message figure: a range-velocity map from one ping, with the eRTIS sweep and with a multisine,
  2. one tone, then the band: the Doppler shift 2vf/c against frequency, and the velocity cut of the matched filter
     for calls whose bandwidth and center frequency differ (velocity resolution is set by frequency and duration),
  3. the bank of matched filters with four calls (hyperbolic sweep, linear sweep, up-down sweep, multisine),
  4. how well and what limits it: RMS error against SNR (Monte Carlo), and two reflectors at the same range,
  5. the eRTIS band in a scene: a robot that drives, static reflectors, a walker, one ping, one microphone.

Signals are real, sampled at f_s = 450 kHz. The echo of a reflector with radial speed v (positive when it approaches)
is sqrt(eta) s_b(eta (t - tau_0)), with eta = (c + v)/(c - v) (Note 9), computed exactly from the analytic expression
of each call (no resampling). The bank holds one template per velocity v_g, sqrt(eta_g) s_b(eta_g t), and every
filter is a matched filter in the frequency domain on positive frequencies (analytic output, envelope = magnitude).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401
from frames import scene_axes, triad_top  # noqa: E402

FIG = HERE / "figures"
C = 343.0
FS = 450e3
T0 = 2.5e-3                    # call duration of the eRTIS
FLO, FHI = 20e3, 80e3          # the eRTIS band
INK = "#252D32"
ARROW_S = 0.6                  # seconds of motion drawn as arrows in the scene
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
NUM = {}


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


def eta_of(v):
    return (C + v) / (C - v)


# ------------------------------------------------------------------ calls (functions of time, start at t = 0)
def taper(t, T, frac=0.05):
    """Raised-cosine ramps over frac of the duration at both ends (1 inside, 0 outside [0, T]), as in Note 9."""
    r = frac * T
    a = np.clip(t / r, 0, 1) * np.clip((T - t) / r, 0, 1)
    a = np.where((t < 0) | (t > T), 0.0, a)
    return np.where(a < 1, 0.5 - 0.5 * np.cos(np.pi * a), 1.0)


def tone(f=50e3, T=T0):
    return lambda t: taper(t, T) * np.cos(2 * np.pi * f * t)


def lfm(f0=FHI, f1=FLO, T=T0):
    k = (f1 - f0) / T
    return lambda t: taper(t, T) * np.cos(2 * np.pi * (f0 * t + 0.5 * k * t ** 2))


def hfm(f0=FHI, f1=FLO, T=T0):
    """Hyperbolic FM, the eRTIS call (Note 9, 4.1): the period 1/f grows linearly in time."""
    b = (1 / f1 - 1 / f0) / T
    return lambda t: taper(t, T) * np.cos(2 * np.pi / b * np.log1p(b * f0 * np.clip(t, 0, T)))


def vsweep(flo=FLO, fhi=FHI, T=T0):
    """Up-down sweep: linear from flo to fhi in T/2, then back down to flo in T/2 (continuous phase)."""
    h = T / 2
    k = (fhi - flo) / h

    def s(t):
        t1 = np.clip(t, 0, h)
        t2 = np.clip(t - h, 0, h)
        p1 = flo * t1 + 0.5 * k * t1 ** 2
        p2 = flo * h + 0.5 * k * h ** 2 + fhi * t2 - 0.5 * k * t2 ** 2
        return taper(t, T) * np.cos(2 * np.pi * np.where(t < h, p1, p2))
    return s


def multisine(flo=FLO, fhi=FHI, T=T0, seed=3):
    """Tones 1/T apart over [flo, fhi] with random phases (Note 9)."""
    fk = np.arange(np.ceil(flo * T), np.floor(fhi * T) + 1) / T
    ph = np.random.default_rng(seed).uniform(0, 2 * np.pi, len(fk))

    def s(t):
        t = np.asarray(t, float)
        out = np.zeros_like(t)
        for f, p in zip(fk, ph):
            out += np.cos(2 * np.pi * f * t + p)
        return taper(t, T) * out / np.sqrt(len(fk))
    s.ntones = len(fk)
    return s


def echo(call, r, v, t, a=1.0):
    """Echo of a point reflector at range r (m), approaching at v (m/s): a sqrt(eta) s_b(eta (t - 2r/c))."""
    e = eta_of(v)
    return a * np.sqrt(e) * call(e * (t - 2 * r / C))


# ------------------------------------------------------------------ the bank of matched filters
class Bank:
    """One matched filter per velocity v_g, with template sqrt(eta_g) s_b(eta_g t). Spectra stored once."""

    def __init__(self, call, vgrid, n):
        self.v = np.asarray(vgrid)
        self.n = n
        t = np.arange(n) / FS
        f = np.fft.fftfreq(n, 1 / FS)
        self.pos = 2.0 * (f > 0)
        self.Sc = np.array([np.conj(np.fft.fft(echo(call, 0.0, vl, t))) for vl in self.v])

    def run(self, x, up=1):
        """|s_MF^(l)[k]| for all filters, shape [N_v, up*n]. Lag k corresponds to range c k / (2 up FS)."""
        X = np.fft.fft(x) * self.pos
        Y = X[None, :] * self.Sc
        if up > 1:
            Yu = np.zeros((len(self.v), up * self.n), complex)
            Yu[:, : self.n // 2] = Y[:, : self.n // 2]
            return np.abs(np.fft.ifft(Yu, axis=1)) * up
        return np.abs(np.fft.ifft(Y, axis=1))


def band_noise(n, rng):
    """White Gaussian noise limited to the band of the call, unit power."""
    f = np.fft.rfftfreq(n, 1 / FS)
    Z = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) * ((f >= FLO) & (f <= FHI))
    z = np.fft.irfft(Z, n)
    return z / z.std()


def call_power(call, T):
    t = np.arange(int(T * FS)) / FS
    return np.mean(call(t) ** 2)


def vcut(call, vs, n=4096, tau=1e-3):
    """Peak of the matched filter (tuned to v = 0) over the lag, for an echo at each velocity, normalized at v = 0."""
    t = np.arange(n) / FS
    f = np.fft.fftfreq(n, 1 / FS)
    S = np.conj(np.fft.fft(call(t))) * 2 * (f > 0)
    out = np.array([np.abs(np.fft.ifft(np.fft.fft(echo(call, tau * C / 2, v, t)) * S)).max() for v in vs])
    return out / out[np.argmin(np.abs(vs))]


def width3(x, p):
    """-3 dB full width of the main lobe of the power curve p (normalized to its maximum) around its maximum."""
    p = p / p.max()
    k = int(np.argmax(p))
    lo, hi = k, k
    while lo > 0 and p[lo] >= 0.5:
        lo -= 1
    while hi < len(p) - 1 and p[hi] >= 0.5:
        hi += 1
    left = x[lo] + (0.5 - p[lo]) / (p[lo + 1] - p[lo]) * (x[lo + 1] - x[lo])
    right = x[hi - 1] + (p[hi - 1] - 0.5) / (p[hi - 1] - p[hi]) * (x[hi] - x[hi - 1])
    return right - left


def frms(flo, fhi):
    """RMS frequency of a flat spectrum over [flo, fhi]."""
    return np.sqrt((fhi ** 3 - flo ** 3) / (3 * (fhi - flo)))


def legend_below(fig, handles, labels, ncol=4, y=-0.02):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **LEG)


def pool_range(m, r, dr):
    """Max-pool a map [N_v, len(r)] along range into bins of dr (m), for display."""
    edges = np.arange(r[0], r[-1] + dr, dr)
    idx = np.digitize(r, edges) - 1
    out = np.full((m.shape[0], len(edges) - 1), 0.0)
    for j in range(len(edges) - 1):
        sel = idx == j
        if sel.any():
            out[:, j] = m[:, sel].max(axis=1)
    return out, 0.5 * (edges[:-1] + edges[1:])


def show_map(ax, m, r, v, rng_db=25, ref=None):
    ref = m.max() if ref is None else ref
    img = 20 * np.log10(m / ref + 1e-12)
    h = ax.imshow(img.T, origin="lower", aspect="auto", cmap=CMAP, vmin=-rng_db, vmax=0,
                  extent=[v[0], v[-1], r[0], r[-1]], interpolation="nearest", rasterized=True)
    ax.grid(False)
    return h


def mark(ax, v, r, filled=True, color="white"):
    ax.plot(v, r, marker="o", ms=8, mfc="none", mec=color, mew=1.0, ls="none")


# ------------------------------------------------------------------ figure 1: the message
def fig_message(rng):
    T = T0
    n = 8192
    t = np.arange(n) / FS
    vgrid = np.arange(-2.5, 2.5001, 0.05)
    refl = [(1.60, 1.0, 1.0), (1.85, -0.6, 0.7), (2.00, 0.0, 1.0)]   # (range m, v m/s, amplitude): walker, box, wall
    calls = [("a) eRTIS Sweep", hfm(T=T)), ("b) Multisine", multisine(T=T))]
    fig = plt.figure(figsize=(9.6, 3.3))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.05, 0.75, 1.15], wspace=0.12)
    cuts = {}
    snr_in = 5.0
    for j, (title, call) in enumerate(calls):
        x = sum(echo(call, r, v, t, a) for r, v, a in refl)
        p = call_power(call, T)
        x = x + band_noise(n, rng) * np.sqrt(p) * 10 ** (-snr_in / 20)
        bank = Bank(call, vgrid, n)
        m = bank.run(x, up=2)
        rr = np.arange(m.shape[1]) * C / (2 * 2 * FS)
        sel = (rr > 1.45) & (rr < 2.15)
        mp, rp = pool_range(m[:, sel], rr[sel], 0.008)
        ax = fig.add_subplot(gs[0, j])
        h = show_map(ax, mp, rp, vgrid)
        for r, v, a in refl:
            mark(ax, v, r)
        ax.set_xlabel("Velocity $v$ (m/s)")
        if j == 0:
            ax.set_ylabel("Range $r$ (m)")
        else:
            ax.set_yticklabels([])
        ax.set_title(title, loc="left", fontsize=10)
        # velocity cuts at the range of each reflector (max over +-5 mm)
        cuts[j] = [m[:, np.abs(rr - r) < 0.005].max(axis=1) / m.max() for r, v, a in refl]
    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(h, cax=cax)
    cb.set_label("Bank output (dB)")
    ax = fig.add_subplot(gs[0, 4])
    names = ["walker", "box", "wall"]
    styles = ["-", "--", ":"]
    hs, ls = [], []
    for k in range(3):
        a1, = ax.plot(vgrid, 20 * np.log10(cuts[1][k]), color=MAGENTA, ls=styles[k], lw=1.4)
        a0, = ax.plot(vgrid, 20 * np.log10(cuts[0][k]), color=GREY, ls=styles[k], lw=1.2)
        ax.plot(refl[k][1], -24, marker="^", color=INK, ms=4.5, ls="none", clip_on=False)
        hs += [a1]
        ls += [f"multisine, {names[k]}"]
    hs += [a0]
    ls += ["eRTIS sweep (all three)"]
    ax.set_ylim(-25, 1)
    ax.set_xlim(vgrid[0], vgrid[-1])
    ax.set_xlabel("Velocity $v$ (m/s)")
    ax.set_ylabel("Bank output (dB)")
    ax.set_title("c) At the Range of Each Reflector", loc="left", fontsize=10)
    legend_below(fig, hs, ls, ncol=4, y=-0.04)
    print_lines(fig).savefig(FIG / "message.pdf", bbox_inches="tight")
    plt.close(fig)
    num("msgSnr", snr_in)
    num("msgWalkR", refl[0][0], "{:.2f}")
    num("msgWalkV", refl[0][1], "{:.1f}")
    num("msgBoxR", refl[1][0], "{:.2f}")
    num("msgBoxV", -refl[1][1], "{:.1f}")
    num("msgWallR", refl[2][0], "{:.2f}")
    num("msgBoxDb", 20 * np.log10(refl[1][2]), "{:.0f}")


# ------------------------------------------------------------------ figure 2: frequency and duration, not bandwidth
def fig_resolution():
    T = T0
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.3), gridspec_kw=dict(wspace=0.5))
    # a) the Doppler shift across the band
    ax = axs[0]
    f = np.linspace(FLO, FHI, 50)
    for v, col in [(2.0, MAGENTA), (1.0, TEAL), (0.5, AMBER)]:
        ax.plot(f / 1e3, 2 * v * f / C, color=col, lw=1.5, label=f"$v$ = {v:g} m/s")
    ax.axhline(1 / T, color=GREY, ls="--", lw=1.0, label="$1/T$")
    ax.set_xlabel("Frequency $f$ (kHz)")
    ax.set_ylabel("Doppler shift $f_D$ (Hz)")
    ax.set_title("a) Doppler Shift Across the Band", loc="left", fontsize=10)
    ax.set_xlim(20, 80)
    ax.set_ylim(0, 1000)
    ax.legend(loc="upper left", borderaxespad=0.2, labelspacing=0.2, **LEG)
    num("fdTopOne", 2 * 1.0 * FHI / C)
    num("fdBotOne", 2 * 1.0 * FLO / C)
    num("binHz", 1 / T)
    num("fdFiftyOne", 2 * 1.0 * 50e3 / C)

    # b) velocity cut for calls of different band and center
    ax = axs[1]
    vs = np.linspace(-3, 3, 241)
    specs = [("20 to 80 kHz", multisine(FLO, FHI, T), MAGENTA, "-"),
             ("60 to 80 kHz", multisine(60e3, 80e3, T, seed=4), TEAL, "-"),
             ("40 to 60 kHz", multisine(40e3, 60e3, T, seed=5), AMBER, "-"),
             ("20 to 40 kHz", multisine(20e3, 40e3, T, seed=6), GREY, "-"),
             ("tone 50 kHz", tone(50e3, T), INK, ":")]
    w = {}
    h2, l2 = [], []
    for lab, call, col, ls in specs:
        c = vcut(call, vs)
        w[lab] = width3(vs, c ** 2)
        hh, = ax.plot(vs, 20 * np.log10(c), color=col, ls=ls, lw=1.4)
        h2.append(hh)
        l2.append(lab)
    ax.set_ylim(-20, 1)
    ax.set_xlim(-3, 3)
    ax.set_xlabel("Velocity $v$ (m/s)")
    ax.set_ylabel("Peak of the matched filter (dB)")
    ax.set_title("b) Peak of the Matched Filter Against Velocity", loc="left", fontsize=10)
    ax.legend(h2, l2, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=5, columnspacing=1.0, **LEG)   # one row
    num("wFull", w["20 to 80 kHz"], "{:.2f}")
    num("wHigh", w["60 to 80 kHz"], "{:.2f}")
    num("wMid", w["40 to 60 kHz"], "{:.2f}")
    num("wLow", w["20 to 40 kHz"], "{:.2f}")
    num("wTone", w["tone 50 kHz"], "{:.2f}")

    # c) -3 dB velocity width against center frequency, for three bandwidths
    ax = axs[2]
    vs = np.linspace(-4, 4, 161)
    for df, col in [(40e3, MAGENTA), (20e3, TEAL), (10e3, AMBER)]:
        fcs = np.arange(25e3, 75.1e3, 5e3)
        fcs = fcs[(fcs - df / 2 >= 20e3 - 1) & (fcs + df / 2 <= 80e3 + 1)]
        ww = [width3(vs, vcut(multisine(fc - df / 2, fc + df / 2, T, seed=10), vs) ** 2) for fc in fcs]
        ax.plot(fcs / 1e3, ww, "o-", color=col, ms=3.5, lw=1.2)
    fc = np.linspace(20e3, 80e3, 100)
    ax.plot(fc / 1e3, 0.886 * C / (2 * T * fc), color=GREY, ls="--", lw=1.0)
    ax.set_xlabel("Center frequency $f_c$ (kHz)")
    ax.set_ylabel("$-3$ dB width (m/s)")
    ax.set_title("c) Width Against $f_c$", loc="left", fontsize=10)
    ax.set_xlim(20, 80)
    ax.set_ylim(0, 4.6)
    handles = [plt.Line2D([], [], color=c, marker="o", ms=3.5, lw=1.2) for c in (MAGENTA, TEAL, AMBER)] + \
        [plt.Line2D([], [], color=GREY, ls="--")]
    labels = [r"$\Delta f$ = 40 kHz", r"$\Delta f$ = 20 kHz", r"$\Delta f$ = 10 kHz",
                        r"$0.89 \cdot c/(2 T f_c)$"]
    ax.legend(handles, labels, loc="upper right", borderaxespad=0.2, labelspacing=0.2, **LEG)
    fig.savefig(FIG / "resolution.pdf", bbox_inches="tight")
    plt.close(fig)
    num("dvErtis", C / (2 * T * 50e3), "{:.2f}")
    num("dvRms", C / (2 * T * frms(FLO, FHI)), "{:.2f}")
    num("frmsK", frms(FLO, FHI) / 1e3, "{:.1f}")
    num("dvRuleEightFour", C / (2 * T * (FHI - FLO)), "{:.2f}")
    num("dvTone", C / (2 * T * 50e3), "{:.2f}")
    num("rangeTone", C * T / 2 * 100, "{:.0f}")


# ------------------------------------------------------------------ figure 3: the bank with four calls
def fig_bank():
    T = T0
    n = 4096
    t = np.arange(n) / FS
    vgrid = np.arange(-3, 3.0001, 0.05)
    r0, v0 = 1.0, 1.0
    calls = [("a) Hyperbolic Sweep", hfm(T=T)), ("b) Linear Sweep", lfm(T=T)),
             ("c) Up-Down Sweep", vsweep(T=T)), ("d) Multisine", multisine(T=T))]
    fig = plt.figure(figsize=(10.0, 3.0))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.06], wspace=0.15)
    stats = {}
    for j, (title, call) in enumerate(calls):
        bank = Bank(call, vgrid, n)
        m = bank.run(echo(call, r0, v0, t), up=4)
        rr = np.arange(m.shape[1]) * C / (2 * 4 * FS)
        sel = (rr > r0 - 0.015) & (rr < r0 + 0.015)
        ax = fig.add_subplot(gs[0, j])
        h = show_map(ax, m[:, sel], (rr[sel] - r0) * 1e3, vgrid, rng_db=30)
        ax.plot(v0, 0, marker="o", ms=8, mfc="none", mec="white", mew=1.0)
        ax.set_xlabel("Velocity $v$ (m/s)")
        if j == 0:
            ax.set_ylabel("Range $r - 1$ m (mm)")
        else:
            ax.set_yticklabels([])
        ax.set_title(title, loc="left", fontsize=10)
        cut = m.max(axis=1) / m.max()
        stats[j] = (cut, vgrid[np.argmax(cut)], m)
    cax = fig.add_subplot(gs[0, 4])
    cb = fig.colorbar(h, cax=cax)
    cb.set_label("Bank output (dB)")
    print_lines(fig).savefig(FIG / "bank.pdf", bbox_inches="tight")
    plt.close(fig)
    # numbers: the loss at the far end of the bank for each call, the up-down floor
    for j, key in enumerate(["Hfm", "Lfm", "Vee", "Ms"]):
        cut = stats[j][0]
        num(f"edge{key}", -20 * np.log10(cut[np.argmin(np.abs(vgrid - (v0 - 3.0 + 1.0)))]), "{:.1f}")
        num(f"far{key}", -20 * np.log10(cut[0]), "{:.1f}")
    # range shift per m/s of the linear sweep ridge (the peak range of the filter tuned to rest)
    m = stats[1][2]
    rr = np.arange(m.shape[1]) * C / (2 * 4 * FS)
    i0 = np.argmin(np.abs(vgrid - 0.0))
    num("lfmShiftMm", (rr[np.argmax(m[i0])] - r0) * 1e3, "{:.1f}")
    num("bankR", r0, "{:.0f}")
    num("bankV", v0, "{:.0f}")
    # the up-down sweep: floor of its velocity cut (two half peaks)
    cut = stats[2][0]
    num("veeFloor", -20 * np.log10(np.median(cut[np.abs(vgrid - v0) > 1.5])), "{:.0f}")
    # coupling of the linear sweep: delay shift f_D / k at the center frequency, in mm of range per m/s
    k = (FHI - FLO) / T
    num("lfmCouplingMm", (2 * 1.0 * 50e3 / C) / k * C / 2 * 1e3, "{:.1f}")


# ------------------------------------------------------------------ figure 4: accuracy and limits
def v_estimate(m, vgrid):
    """Peak of the range-velocity map, refined by a parabola through the log power of the velocity cut."""
    cut = m.max(axis=1)
    k = int(np.argmax(cut))
    if 0 < k < len(cut) - 1:
        a, b, c = np.log(cut[k - 1:k + 2] ** 2)
        den = a - 2 * b + c
        d = 0.5 * (a - c) / den if den < 0 else 0.0
        return vgrid[k] + np.clip(d, -1, 1) * (vgrid[1] - vgrid[0])
    return vgrid[k]


def fig_limits(rng):
    vgrid = np.arange(-3, 3.0001, 0.05)
    snrs = np.arange(-25, 6, 3.0)
    trials = 120
    t_long = 4000 / FS                                 # the length of the Kerstens calls, 4000 samples
    cfg = [("multisine, 2.5 ms", multisine(T=T0), T0, MAGENTA, "o-"),
           (f"multisine, {t_long*1e3:.1f} ms", multisine(T=t_long, seed=7), t_long, TEAL, "s-"),
           ("up-down sweep, 2.5 ms", vsweep(T=T0), T0, AMBER, "d-"),
           ("eRTIS sweep, 2.5 ms", hfm(T=T0), T0, GREY, "v-")]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.2), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.3))
    ax = axs[0]
    res = {}
    for lab, call, T, col, mk in cfg:
        n = 6144 if T < 5e-3 else 8192
        t = np.arange(n) / FS
        bank = Bank(call, vgrid, n)
        p = call_power(call, T)
        rmse = []
        for s in snrs:
            err = []
            for _ in range(trials):
                v = rng.uniform(-2, 2)
                r = rng.uniform(0.8, 1.2)
                x = echo(call, r, v, t) + band_noise(n, rng) * np.sqrt(p) * 10 ** (-s / 20)
                m = bank.run(x)
                rr = np.arange(n) * C / (2 * FS)
                m = m[:, (rr > 0.6) & (rr < 1.4)]
                err.append(v_estimate(m, vgrid) - v)
            rmse.append(np.sqrt(np.mean(np.square(err))))
        rmse = np.array(rmse)
        res[lab] = rmse
        ax.semilogy(snrs, rmse, mk, color=col, ms=3.5, lw=1.3, label=lab)
        if lab.startswith("multisine"):
            tbp = T * (FHI - FLO)
            bound = np.sqrt(3) / np.pi * C / (2 * T * frms(FLO, FHI)) / np.sqrt(2 * tbp * 10 ** (snrs / 10))
            ax.semilogy(snrs, bound, ls="--", color=col, lw=0.9)
    ax.semilogy([], [], ls="--", color=INK, lw=0.9, label="approximate bound")
    ax.set_xlabel(r"SNR of the echo in one microphone, $\mathrm{SNR}_{\mathrm{in}}$ (dB)")
    ax.set_ylabel("RMS error of $v$ (m/s)")
    ax.set_title("a) Accuracy Against SNR", loc="left", fontsize=10)
    ax.set_ylim(3e-3, 3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=3, **LEG)

    def snr_at(rm, level):
        ok = np.where(rm < level)[0]
        return snrs[ok[0]] if len(ok) else np.nan
    num("errLevel", 0.1, "{:.1f}")
    num("snrMsShort", -snr_at(res["multisine, 2.5 ms"], 0.1))
    num("snrMsLong", -snr_at(res[f"multisine, {t_long*1e3:.1f} ms"], 0.1))
    num("snrVee", snr_at(res["up-down sweep, 2.5 ms"], 0.1))
    i0 = np.argmin(np.abs(snrs - 0))
    num("errMsZero", res["multisine, 2.5 ms"][i0] * 100, "{:.1f}")
    num("errLongZero", res[f"multisine, {t_long*1e3:.1f} ms"][i0] * 100, "{:.1f}")
    num("errHfmZero", res["eRTIS sweep, 2.5 ms"][i0], "{:.1f}")
    num("errVeeZero", res["up-down sweep, 2.5 ms"][i0] * 100, "{:.0f}")
    bnd0 = np.sqrt(3) / np.pi * C / (2 * T0 * frms(FLO, FHI)) / np.sqrt(2 * T0 * (FHI - FLO))
    num("bndZero", bnd0 * 100, "{:.1f}")
    num("gainLongDb", 10 * np.log10(t_long / T0), "{:.1f}")
    hi = snrs >= -7
    bnd = np.sqrt(3) / np.pi * C / (2 * T0 * frms(FLO, FHI)) / np.sqrt(2 * T0 * (FHI - FLO) * 10 ** (snrs / 10))
    num("bndRatio", np.mean(res["multisine, 2.5 ms"][hi] / bnd[hi]), "{:.1f}")
    num("tLongMs", t_long * 1e3, "{:.1f}")

    # threshold SNR of the two multisines: the lowest SNR from which on the error stays within 3 times the bound
    def threshold(lab, T):
        b = np.sqrt(3) / np.pi * C / (2 * T * frms(FLO, FHI)) / np.sqrt(2 * T * (FHI - FLO) * 10 ** (snrs / 10))
        ok = res[lab] < 3 * b
        k = len(ok)
        while k > 0 and ok[k - 1]:
            k -= 1
        return snrs[k] if k < len(snrs) else np.nan
    num("thrMsShort", threshold("multisine, 2.5 ms", T0), "{:.0f}")
    num("thrMsLong", threshold(f"multisine, {t_long*1e3:.1f} ms", t_long), "{:.0f}")
    num("dvLong", C / (2 * t_long * 50e3), "{:.2f}")
    num("snrGrid", snrs[1] - snrs[0], "{:.0f}")
    num("trials", trials)
    num("blindLong", C * t_long / 2, "{:.2f}")
    num("blindShort", C * T0 / 2 * 100, "{:.0f}")

    # b) two reflectors at the same range, velocities a fraction of Delta v apart
    ax = axs[1]
    dv = C / (2 * T0 * 50e3)
    n = 4096
    t = np.arange(n) / FS
    call = multisine(T=T0)
    vfine = np.arange(-3, 3.0001, 0.02)
    bank = Bank(call, vfine, n)
    h2, l2 = [], []
    for frac, col in [(1.5, MAGENTA), (1.0, TEAL), (0.5, GREY)]:
        va, vb = -frac * dv / 2, frac * dv / 2
        x = echo(call, 1.0, va, t) + echo(call, 1.0 + 0.0, vb, t)
        m = bank.run(x)
        rr = np.arange(n) * C / (2 * FS)
        cut = m[:, np.abs(rr - 1.0) < 0.004].max(axis=1)
        hh, = ax.plot(vfine, 20 * np.log10(cut / cut.max()), color=col, lw=1.4)
        cdb = 20 * np.log10(cut / cut.max())
        num(f"dip{['Half', 'One', 'OneHalf'][[0.5, 1.0, 1.5].index(frac)]}",
            -cdb[np.argmin(np.abs(vfine))], "{:.0f}")
        h2.append(hh)
        l2.append(f"{frac:g} $\\Delta v$ apart")
        for vv in (va, vb):
            ax.plot(vv, -20.5, marker="^", color=col, ms=4, ls="none", clip_on=False)
    ax.set_ylim(-20, 1)
    ax.set_xlim(-2.5, 2.5)
    ax.set_xlabel("Velocity $v$ (m/s)")
    ax.set_ylabel("Bank output (dB)")
    ax.set_title("b) Two Reflectors at the Same Range", loc="left", fontsize=10)
    ax.legend(h2, l2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, **LEG)
    print_lines(fig).savefig(FIG / "limits.pdf", bbox_inches="tight")
    plt.close(fig)

    # the sidelobe floor of the multisine map, and the crest factor
    m = bank.run(echo(call, 1.0, 0.5, t))
    rr = np.arange(n) * C / (2 * FS)
    peak = m.max()
    far = m[:, (np.abs(rr - 1.0) > 0.02) & (rr > 0.3) & (rr < 1.7)]
    num("msFloorRms", 10 * np.log10(np.mean(far ** 2) / peak ** 2), "{:.0f}")
    num("msFloorMax", 20 * np.log10(far.max() / peak), "{:.0f}")
    num("tbErtisDb", 10 * np.log10(T0 * (FHI - FLO)), "{:.1f}")
    tt = np.arange(int(T0 * FS)) / FS
    s = call(tt)
    core = (tt > 0.05 * T0) & (tt < 0.95 * T0)
    num("crestMs", 20 * np.log10(np.abs(s).max() / np.sqrt(np.mean(s[core] ** 2))), "{:.1f}")
    num("ntones", call.ntones)
    num("nvBank", len(vgrid))


# ------------------------------------------------------------------ figure 5: the eRTIS band in a scene
def fig_scene(rng):
    T = 4000 / FS                                      # the call length of Kerstens and colleagues
    n = 16384
    t = np.arange(n) / FS
    v_robot = 0.5
    # reflectors in the robot frame (x forward, y left): (x, y, own velocity vx, vy, amplitude, label)
    objs = [(3.2, 0.0, 0.0, 0.0, 1.0, "wall"),
            (1.3, 1.3, 0.0, 0.0, 0.6, "pillar"),
            (2.3, -0.6, -1.1, 0.25, 0.5, "walker"),
            (1.8, 0.9, 0.0, 0.0, 0.35, "chair"),
            (2.7, 1.6, 0.5, -0.2, 0.4, "cart")]
    rows = []
    for x, y, vx, vy, a, lab in objs:
        r = np.hypot(x, y)
        u = np.array([x, y]) / r
        # radial speed of approach: robot moves +x at v_robot, object moves (vx, vy)
        v = v_robot * u[0] - (vx * u[0] + vy * u[1])
        rows.append((x, y, vx, vy, a, lab, r, v, np.degrees(np.arctan2(y, x))))
    call = multisine(T=T, seed=7)
    p = call_power(call, T)
    snr_in = 5.0
    sig = sum(echo(call, r, v, t, a) for x, y, vx, vy, a, lab, r, v, th in rows)
    sig = sig + band_noise(n, rng) * np.sqrt(p) * 10 ** (-snr_in / 20)
    vgrid = np.arange(-1.5, 2.5001, 0.05)
    bank = Bank(call, vgrid, n)
    m = bank.run(sig, up=2)
    rr = np.arange(m.shape[1]) * C / (2 * 2 * FS)
    sel = (rr > 1.0) & (rr < 3.6)
    mp, rp = pool_range(m[:, sel], rr[sel], 0.025)

    fig = plt.figure(figsize=(6.3, 2.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.3], wspace=0.3)
    ax = fig.add_subplot(gs[0, 0])
    # top view: x up the page, y to the left, plotted as (y, x) on scene_axes (frames.py). Until 2026-11-25 this
    # panel plotted -y on an inverted axis, which drew y to the right (Fable review of Part 2).
    scene_axes(ax, fs=9)
    ax.set_aspect("equal", adjustable="datalim")          # as tall as b), titles at one height
    triad_top(ax, L=0.45, lw=1.5)
    for x, y, vx, vy, a, lab, r, v, th in rows:
        ax.plot(y, x, "s" if lab in ("wall", "pillar", "chair") else "o", color=INK, ms=5)
        if vx or vy:
            ax.annotate("", xy=(y + vy * ARROW_S, x + vx * ARROW_S), xytext=(y, x),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0))
        if lab == "cart":                              # its arrow points up and to the right: label below it
            ax.text(y, x - 0.15, lab, fontsize=8, ha="center", va="top")
        else:
            ax.text(y - 0.12, x + 0.1, lab, fontsize=8, ha="left")
    ax.annotate("", xy=(-0.75, 0.6), xytext=(-0.75, 0.0), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.0))
    ax.text(-0.85, 0.15, f"{v_robot:g} m/s", fontsize=8, color=GREY, ha="left")
    ax.set_xlim(2.1, -2.1)
    ax.set_ylim(-0.3, 3.6)
    ax.set_title("a) The Scene, Seen From Above", loc="left", fontsize=10)

    ax = fig.add_subplot(gs[0, 1])
    h = show_map(ax, mp, rp, vgrid, rng_db=25)
    # the band of radial velocities a static reflector can have, for bearings up to 60 degrees
    ax.axvspan(v_robot * np.cos(np.radians(60)), v_robot, color="white", alpha=0.18, lw=0)
    for x, y, vx, vy, a, lab, r, v, th in rows:
        ax.plot(v, r, marker="o", ms=11, mfc="none", mec="white", mew=1.2)
        if lab == "cart":                              # next to the wall: label to the left of its circle
            ax.text(v - 0.15, r - 0.02, lab, color="white", fontsize=8, ha="right", va="center")
        elif lab in ("pillar", "chair"):               # close together: labels to the right, level with the circle
            ax.text(v + 0.16, r, lab, color="white", fontsize=8, ha="left", va="center")
        else:
            ax.text(v + 0.13, r + 0.05, lab, color="white", fontsize=8)
    ax.set_xlabel("Velocity $v$ (m/s)")
    ax.set_ylabel("Range $r$ (m)")
    ax.set_title("b) One Ping, One Microphone", loc="left", fontsize=10)
    cb = fig.colorbar(h, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Bank output (dB)")
    fig.savefig(FIG / "scene.pdf", bbox_inches="tight")
    plt.close(fig)

    # estimates per reflector: peak of the map within +-3 cm of the true range
    rr_all = rr
    for x, y, vx, vy, a, lab, r, v, th in rows:
        sub = m[:, np.abs(rr_all - r) < 0.03]
        est = v_estimate(sub, vgrid)
        key = lab.capitalize()
        num(f"sc{key}V", v, "{:.2f}")
        num(f"sc{key}Est", est, "{:.2f}")
        num(f"sc{key}R", r, "{:.2f}")
        num(f"sc{key}Th", abs(th), "{:.0f}")
    num("scRobotV", v_robot, "{:.1f}")
    num("scSnr", snr_in)
    num("scStaticLo", v_robot * np.cos(np.radians(60)), "{:.2f}")
    num("scNv", len(vgrid))
    num("scStep", vgrid[1] - vgrid[0], "{:.2f}")
    num("scT", T * 1e3, "{:.1f}")
    num("arrowS", ARROW_S, "{:.1f}")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    rng = np.random.default_rng(2026)
    fig_message(rng)
    fig_resolution()
    fig_bank()
    fig_limits(rng)
    fig_scene(rng)
    num("etaOne", eta_of(1.0), "{:.4f}")
    num("cfK", 50, "{:.0f}")
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in NUM.items()]
    (FIG / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
