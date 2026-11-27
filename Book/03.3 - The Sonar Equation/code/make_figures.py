"""Figures and numbers for book note 3.3, "The Sonar Equation". Writes figures/*.pdf and figures/numbers.tex.

Built up from simple to complex:
  1. the message figure: the echo of a wall, a pole, an edge and a ball against range, first without absorption
     (the spreading laws 20, 30 and 40 log r), then as the SNR after processing, with absorption, at one frequency
     (50 kHz), against the detection threshold,
  2. the budget at one frequency as a staircase in dB, for a pole at 5 m,
  3. the spreading law per reflector: the curvature formula for walls, poles and balls, an edge and a small plate
     computed with physical optics (PO), and the range 2 D^2 / lambda beyond which every finite reflector is a point,
  4. bandwidth: the echo spectrum of the eRTIS call after spreading and absorption at several ranges, and the range
     resolution that is left,
  5. the eRTIS: the broadband budget with the hyperbolic call (2.5 ms, 80 to 20 kHz), the noise spectrum measured on
     the eRTIS microphones (Note 3 data), the plain matched filter and the array gain of 32 microphones. Maximum
     range of each reflector, and its dependence on the source level.

The source level (110 dB SPL at 1 m, from the HiRIS paper for the same transducer) and the microphone sensitivity
(-26 dBFS at 94 dB SPL) are values that Jan
has to confirm (TODO in the text). The noise spectrum is measured, in full-scale units, from the raw PDM recording
of Note 3 (`03 - PDM Microphones and Decimation/data/pdm_noise_2026-10-31`), and cached in data/noise_psd.csv.
The absorption function (ISO 9613-1) is copied from `Drafts/Sonar Is Loud/code/make_figures.py`, and the hyperbolic
call (taper, hfm) from `Book/04.1 - The Matched Filter/code/make_figures.py`.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.stats import ncx2

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
DATA = HERE / "data"
RAW = ROOT / "Book" / "10.4 - From One Bit at 4.5 MHz to 450 kHz" / "data" / "pdm_noise_2026-10-31" / "pdm_emitter_off_2s_uint32.npy"
C = 343.0
FS = 450e3
P_REF = 20e-6
INK = "#252D32"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
NUM = {}

# ------------------------------------------------------------------ the sonar (assumed values marked)
SL = 110.0          # dB SPL at 1 m: the SensComp 7000 at 200 V on a 200 V bias, "approximately 110 dB SPL at 1 m" (HiRIS paper, Laurijssen 2024). rms or peak not stated, TODO Jan
SENS_DBFS = -26.0   # microphone sensitivity in dBFS for 94 dB SPL: ASSUMPTION (datasheet at 1 kHz), TODO Jan
N_MIC = 32
T_CALL = 2.5e-3
F0, F1 = 80e3, 20e3
FC = 50e3           # the one frequency of the narrowband budget
PFA, PD = 1e-6, 0.9

# reflectors
A_POLE = 0.025      # pole radius (m), a table leg or a rack upright
A_BALL = 0.025      # ball radius (m)
BETA_EDGE = np.deg2rad(45.0)   # angle between the line of sight and the normal of the plate whose edge we see
D_PLATE = 0.10      # side of the small square plate (m)

SHAPES = [  # (key, label, color, linestyle)
    ("wall", "wall", MAGENTA, "-"),
    ("pole", r"pole, $a = 2.5$ cm", TEAL, "-"),
    ("edge", r"edge, $45^\circ$", AMBER, "-"),
    ("ball", r"ball, $a = 2.5$ cm", GREY, "-"),
]


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


def db(x):
    return 10 * np.log10(x)


# ------------------------------------------------------------------ air
def absorption_db_per_m(f, temperature_c=20.0, humidity_pct=50.0, pressure_kpa=101.325):
    """ISO 9613-1 absorption of air in dB/m (copied from Drafts/Sonar Is Loud/code/make_figures.py)."""
    f = np.asarray(f, float)
    T, T0, T01 = temperature_c + 273.15, 293.15, 273.16
    pa = pressure_kpa / 101.325
    h = humidity_pct * 10 ** (-6.8346 * (T01 / T) ** 1.261 + 4.6151) / pa
    fro = pa * (24 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    frn = pa * (T / T0) ** -0.5 * (9 + 280 * h * np.exp(-4.170 * ((T / T0) ** (-1 / 3) - 1)))
    return 8.686 * f ** 2 * (1.84e-11 / pa * (T / T0) ** 0.5 + (T / T0) ** -2.5 * (
        0.01275 * np.exp(-2239.1 / T) / (fro + f ** 2 / fro) + 0.1068 * np.exp(-3352.0 / T) / (frn + f ** 2 / frn)))


# ------------------------------------------------------------------ echo amplitudes (pressure re the call at 1 m)
def curved(r, R1, R2, gamma=1.0):
    """Specular echo of a surface with principal radii of curvature R1, R2 (np.inf for flat), seen head-on."""
    f1 = 1.0 if np.isinf(R1) else 1 + r / R1
    f2 = 1.0 if np.isinf(R2) else 1 + r / R2
    return gamma / (2 * r) / np.sqrt(f1 * f2)


def edge_po(r, f, beta=BETA_EDGE):
    """Physical-optics echo of a long straight edge of a flat plate, seen broadside (stationary phase)."""
    lam = C / f
    return np.sqrt(lam / 2) / (4 * np.pi * np.tan(beta) * r ** 1.5)


def echo(key, r, f=FC):
    r = np.asarray(r, float)
    if key == "wall":
        return curved(r, np.inf, np.inf) * np.ones_like(np.asarray(f, float))
    if key == "pole":
        return curved(r, A_POLE, np.inf) * np.ones_like(np.asarray(f, float))
    if key == "ball":
        return curved(r, A_BALL, A_BALL) * np.ones_like(np.asarray(f, float))
    if key == "edge":
        return edge_po(r, f)
    raise ValueError(key)


# ------------------------------------------------------------------ physical optics
def po_sum(X, n, w, dA, k):
    """Monostatic physical-optics echo (rigid surface), sensor at the origin: p/p0 at the sensor."""
    R = np.linalg.norm(X, axis=1)
    cosb = np.abs(np.sum(X * n, axis=1)) / R
    return np.abs(-1j * k / (2 * np.pi) * np.sum(w * cosb * np.exp(-2j * k * R) / R ** 2) * dA)


def po_plate(r, f, side=D_PLATE, h=0.25e-3):
    """Square plate of the given side, centered at range r on the x axis, facing the sensor."""
    k = 2 * np.pi * f / C
    g = np.arange(-side / 2 + h / 2, side / 2, h)
    Y, Z = np.meshgrid(g, g)
    X = np.c_[np.full(Y.size, r), Y.ravel(), Z.ravel()]
    n = np.array([1.0, 0, 0])
    return po_sum(X, n, 1.0, h * h, k)


def po_edge(r, f, beta=BETA_EDGE, length=0.6, depth=0.3, h=0.4e-3):
    """Edge of a plate tilted by beta, at range r, extending away from the sensor. The plate is tapered smoothly at
    the far side and at both ends, so that only the near edge (the one we look at) reflects."""
    k = 2 * np.pi * f / C
    t = np.array([np.sin(beta), -np.cos(beta), 0.0])     # in-plane direction away from the sensor
    nrm = np.array([np.cos(beta), np.sin(beta), 0.0])     # plate normal
    s = np.arange(h / 2, depth, h)
    z = np.arange(-length / 2 + h / 2, length / 2, h)

    def ramp(x, a, b):
        return np.where(x < a, 1.0, np.where(x > b, 0.0, 0.5 + 0.5 * np.cos(np.pi * (x - a) / (b - a))))

    ws = ramp(s, depth / 3, depth)
    wz = ramp(np.abs(z), length / 6, length / 2)
    out = 0.0
    for zi, wzi in zip(z, wz):
        if wzi == 0:
            continue
        X = np.array([r, 0, zi]) + s[:, None] * t
        R = np.linalg.norm(X, axis=1)
        cosb = np.abs(X @ nrm) / R
        out = out + np.sum(ws * wzi * cosb * np.exp(-2j * k * R) / R ** 2)
    return np.abs(-1j * k / (2 * np.pi) * out * h * h)


# ------------------------------------------------------------------ the call (copied from 4.1)
def taper(t, T, frac=0.05):
    r = frac * T
    a = np.clip(t / r, 0, 1) * np.clip((T - t) / r, 0, 1)
    a = np.where((t < 0) | (t > T), 0.0, a)
    return np.where(a < 1, 0.5 - 0.5 * np.cos(np.pi * a), 1.0)


def hfm(t, f0=F0, f1=F1, T=T_CALL):
    """Hyperbolic FM, the eRTIS call of Note 9 over 80 to 20 kHz."""
    b = (1 / f1 - 1 / f0) / T
    tt = np.clip(t, 0, T)
    return taper(t, T) * np.cos(2 * np.pi / b * np.log1p(b * f0 * tt))


NFFT = 2 ** 14


def call_esd(sl=SL):
    """One-sided energy spectral density of the call at 1 m (Pa^2 s / Hz), scaled to the rms level sl during T."""
    t = np.arange(NFFT) / FS
    s = hfm(t)
    inside = (t >= 0) & (t <= T_CALL)
    s = s / np.sqrt(np.mean(s[inside] ** 2)) * P_REF * 10 ** (sl / 20)
    S = np.fft.rfft(s) / FS
    f = np.fft.rfftfreq(NFFT, 1 / FS)
    return f, 2 * np.abs(S) ** 2, s


# ------------------------------------------------------------------ noise
def noise_psd_fs():
    """Noise PSD of the eRTIS microphones in full-scale units (FS^2/Hz, one-sided), 10 to 100 kHz, 250 Hz bins,
    median over 4 microphones and over 5 kHz to remove the narrow lab tones. Cached in data/noise_psd.csv."""
    cache = DATA / "noise_psd.csv"
    if cache.exists():
        d = np.loadtxt(cache, delimiter=",", skiprows=1)
        return d[:, 0], 10 ** (d[:, 1] / 10)
    from scipy.signal import medfilt, welch
    w = np.load(RAW, mmap_mode="r")
    psds = []
    for ch in (0, 5, 17, 26):
        x = ((np.asarray(w) >> np.uint32(ch)) & 1).astype(np.float32) * 2 - 1
        f, p = welch(x, fs=4.5e6, nperseg=18000, scaling="density")   # 250 Hz bins
        psds.append(p)
    p = np.median(np.array(psds), axis=0)
    sel = (f >= 10e3) & (f <= 100e3)
    f, p = f[sel], p[sel]
    p = 10 ** (medfilt(10 * np.log10(p), 21) / 10)          # 5 kHz median
    DATA.mkdir(exist_ok=True)
    np.savetxt(cache, np.c_[f, 10 * np.log10(p)], delimiter=",", fmt="%.1f,%.3f",
               header="frequency (Hz), noise PSD (dB re FS^2/Hz), eRTIS emitter off, Note 3 data", comments="")
    return f, p


def noise_psd_pa(f):
    """One-sided noise PSD in Pa^2/Hz at the frequencies f, through the assumed sensitivity."""
    fn, pn = noise_psd_fs()
    p_fs_sine = 0.5 * 10 ** (SENS_DBFS / 10)          # power of the sine that gives SENS_DBFS (0 dBFS: amplitude 1)
    p94 = (P_REF * 10 ** (94 / 20)) ** 2
    return np.interp(f, fn, pn) * p94 / p_fs_sine


# ------------------------------------------------------------------ detection
def detection_threshold(pfa=PFA, pd=PD):
    """SNR (|s|^2 / E|n|^2, envelope detector, one cell, nonfluctuating echo) that reaches pd at pfa."""
    eta = -np.log(pfa)
    return db(brentq(lambda snr: ncx2.sf(2 * eta, 2, 2 * snr) - pd, 1e-3, 1e4))


# ------------------------------------------------------------------ narrowband budget
def narrowband():
    dfb = F0 - F1
    nsl = db(noise_psd_pa(FC) / P_REF ** 2)            # noise spectrum level at FC, dB re (20 uPa)^2/Hz
    nl = nsl + db(dfb)
    g_mf = db(T_CALL * dfb)
    g_arr = db(N_MIC)
    alpha = float(absorption_db_per_m(FC))
    return dict(nsl=nsl, nl=nl, g_mf=g_mf, g_arr=g_arr, alpha=alpha)


def snr_nb(key, r, nb, sl=SL):
    el = sl + 20 * np.log10(echo(key, r)) - 2 * nb["alpha"] * r
    return el - nb["nl"] + nb["g_mf"] + nb["g_arr"]


def max_range(fun, dt, lo=0.2, hi=200.0):
    g = lambda r: fun(r) - dt  # noqa: E731
    if g(hi) > 0:
        return hi
    return brentq(g, lo, hi)


# ------------------------------------------------------------------ broadband budget
def snr_bb(key, r, sl=SL, whitened=False, array=True):
    f, e1, _ = call_esd(sl)
    sel = (f > 5e3) & (f < 120e3)
    f, e1 = f[sel], e1[sel]
    phi = noise_psd_pa(f)
    H = echo(key, r, f) * 10 ** (-absorption_db_per_m(f) * 2 * r / 20)
    df = f[1] - f[0]
    if whitened:
        snr = np.sum(e1 * H ** 2 / phi) * df
    else:
        snr = (np.sum(e1 * H) * df) ** 2 / (np.sum(e1 * phi) * df)
    return db(snr) + (db(N_MIC) if array else 0.0)


def mf_width_mm(key, r):
    """-3 dB width (mm of range) of the matched-filter envelope of the echo, plain matched filter."""
    f, e1, _ = call_esd()
    H = echo(key, r, np.maximum(f, 1.0)) * 10 ** (-absorption_db_per_m(f) * 2 * r / 20)
    X = e1 * H
    X[f < 5e3] = 0
    up = 16
    y = np.abs(np.fft.ifft(np.r_[X, np.zeros(NFFT * up - X.size)]))
    y = np.fft.fftshift(y)
    y = y / y.max()
    i0 = np.argmax(y)
    above = y >= 10 ** (-3 / 20)
    a = i0
    while above[a - 1]:
        a -= 1
    b = i0
    while above[b + 1]:
        b += 1
    dt = 1 / (FS * up)
    return (b - a + 1) * dt * C / 2 * 1e3


# ------------------------------------------------------------------ figures
def fig_message(nb, dt):
    r = np.logspace(np.log10(0.2), np.log10(50), 400)
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.2))
    ax = axs[0]
    for key, lab, col, ls in SHAPES:
        ax.semilogx(r, 20 * np.log10(echo(key, r)), color=col, ls=ls, label=lab)
    # slopes per doubling of the range, as in the text (Fable review, 2026-11-25), each label above its line
    for key, x, dy, txt, col in [("wall", 15, 11, "6 dB per doubling", MAGENTA), ("pole", 15, 13, "9 dB per doubling", TEAL),
                                 ("edge", 0.5, -18, "9 dB per doubling", AMBER), ("ball", 2.6, -20, "12 dB per doubling", GREY)]:
        ax.text(x, 20 * np.log10(echo(key, x)) + dy, txt, fontsize=8, color=col, ha="center",
                bbox=dict(fc="white", ec="none", pad=0.3))
    ax.set_xlabel(r"Range $r$ (m)")
    ax.set_ylabel("Echo level re call at 1 m (dB)")
    ax.set_title("a) Spreading Only", fontsize=11)
    ax.set_ylim(-110, 0)
    ax.set_xlim(0.2, 50)

    ax = axs[1]
    rl = np.linspace(0.2, 40, 600)
    for key, lab, col, ls in SHAPES:
        y = snr_nb(key, rl, nb)
        ax.plot(rl, y, color=col, ls=ls)
        rm = max_range(lambda x: snr_nb(key, x, nb), dt)
        ax.plot([rm], [dt], "v", color=INK, ms=5, zorder=5)
    ax.axhline(dt, color=INK, ls="--", lw=0.9)
    ax.text(39, dt + 2, "detection threshold", fontsize=8, ha="right", color=INK)
    ax.set_xlabel(r"Range $r$ (m)")
    ax.set_ylabel("SNR after processing (dB)")
    ax.set_title("b) With Absorption, Noise and Gains", fontsize=11)
    ax.set_xlim(0, 40)
    ax.set_ylim(-20, 120)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06), **LEG)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    print_lines(fig).savefig(FIG / "message.pdf")
    plt.close(fig)


def fig_budget(nb, dt, r=5.0):
    """Staircase of the narrowband budget for a pole at r."""
    a = 20 * np.log10(echo("pole", r))
    spread_out = -20 * np.log10(r)
    spread_back = a - spread_out              # the rest of the spreading and the reflection, one term
    absorb = -nb["alpha"] * r
    steps = [("source\nlevel", SL, "abs"), ("spreading\nout", spread_out, "d"), ("absorption\nout", absorb, "d"),
             ("pole echo\nand way back", spread_back, "d"), ("absorption\nback", absorb, "d"),
             ("noise level", -nb["nl"], "n"), ("matched\nfilter", nb["g_mf"], "d"), ("array", nb["g_arr"], "d")]
    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    level = 0.0
    xs = []
    for i, (lab, v, kind) in enumerate(steps):
        if kind == "abs":
            ax.bar(i, v, bottom=0, color=GREY, width=0.6)
            level = v
        elif kind == "n":
            new = level + v
            ax.bar(i, -v, bottom=new, color=GREY, width=0.6, hatch="///", fill=False, edgecolor=GREY)
            level = new
        else:
            new = level + v
            col = TEAL if v > 0 else AMBER
            ax.bar(i, abs(v), bottom=min(level, new), color=col, width=0.6)
            level = new
        ax.text(i, max(level, level - v if kind != "abs" else level) + 3 if kind != "n" else level + (-v) + 3,
                f"${v:+.0f}$" if kind != "abs" else f"{v:.0f}", ha="center", fontsize=8)
        xs.append(lab)
        if i < len(steps) - 1:
            ax.plot([i + 0.3, i + 0.7], [level, level], color=INK, lw=0.6)
    ax.bar(len(steps), level, bottom=0, color=MAGENTA, width=0.6)
    ax.text(len(steps), level + 3, f"{level:.0f}", ha="center", fontsize=8)
    xs.append("SNR")
    ax.axhline(dt, color=INK, ls="--", lw=0.9)
    ax.text(1.5, dt + 2, "detection threshold", fontsize=8, ha="center", va="bottom")
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(xs, fontsize=8)
    ax.set_ylabel("Level (dB)")
    ax.set_ylim(-5, 135)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    print_lines(fig).savefig(FIG / "budget.pdf")
    plt.close(fig)
    num("bgR", r)
    num("bgSpreadOut", -spread_out)
    num("bgEchoBack", -spread_back)
    num("bgAbs", -absorb, "{:.1f}")
    num("bgSNR", level)
    num("bgSNRin", level - nb["g_mf"] - nb["g_arr"])


def fig_shapes():
    r = np.logspace(np.log10(0.3), np.log10(30), 400)
    rp = np.logspace(np.log10(0.3), np.log10(30), 28)
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.3))
    ax = axs[0]
    for key, lab, col, ls in SHAPES:
        ax.semilogx(r, 20 * np.log10(echo(key, r)), color=col, label=lab)
    # PO check of the edge at 50 kHz
    pe = np.array([po_edge(x, FC) for x in rp[rp >= 0.5][::2]])
    ax.semilogx(rp[rp >= 0.5][::2], 20 * np.log10(pe), "o", color=AMBER, mfc="white", ms=4, label="edge, PO")
    rr = np.array(rp[rp >= 0.5][::2])
    dev = 20 * np.log10(pe) - 20 * np.log10(echo("edge", rr))
    num("edgePoDev", np.max(np.abs(dev)), "{:.1f}")
    # pole and ball near and far asymptotes
    ax.semilogx(r, 20 * np.log10(np.sqrt(A_POLE) / (2 * r ** 1.5)), color=TEAL, ls=":", lw=0.9)
    ax.semilogx(r, 20 * np.log10(A_BALL / (2 * r ** 2)), color=GREY, ls=":", lw=0.9)
    ax.set_xlabel(r"Range $r$ (m)")
    ax.set_ylabel("Echo level re call at 1 m (dB)")
    ax.set_title("a) Shapes Without an End", fontsize=11)
    ax.set_ylim(-100, 0)

    ax = axs[1]
    lam = C / FC
    A = D_PLATE ** 2
    rt = 2 * A / lam
    pp = np.array([po_plate(x, FC) for x in rp])
    ax.semilogx(r, 20 * np.log10(1 / (2 * r)), color=MAGENTA, ls="--", lw=0.9, label=r"wall, $1/(2r)$")
    ax.semilogx(r, 20 * np.log10(A / (lam * r ** 2)), color=GREY, ls="--", lw=0.9,
                label=r"point, $S/(\lambda r^2)$")
    ax.semilogx(rp, 20 * np.log10(pp), "o-", color=TEAL, ms=3.5, lw=1, label="10 cm plate, PO")
    ax.axvline(rt, color=INK, ls=":", lw=0.9)
    ax.text(rt * 1.08, -12, r"$2D^2/\lambda$", fontsize=9)
    ax.set_xlabel(r"Range $r$ (m)")
    ax.set_title("b) A Small Plate Becomes a Point", fontsize=11)
    ax.set_ylim(-80, 0)
    h0, l0 = axs[0].get_legend_handles_labels()
    h1, l1 = axs[1].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1), **LEG)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "shapes.pdf")
    plt.close(fig)
    num("plateRt", rt, "{:.1f}")
    num("plateTS", 20 * np.log10(A / lam), "{:.0f}")
    num("lamFifty", lam * 1e3, "{:.1f}")
    num("poleRt", 2 * 1.0 ** 2 / lam, "{:.0f}")
    num("wallRt", 2 * 2.0 ** 2 / lam, "{:.0f}")
    # pole and ball crossover ranges and numbers at 1 m and 10 m
    for key, nm in [("wall", "Wall"), ("pole", "Pole"), ("edge", "Edge"), ("ball", "Ball")]:
        num(f"el{nm}One", -20 * np.log10(echo(key, 1.0)), "{:.0f}")
        num(f"el{nm}Ten", -20 * np.log10(echo(key, 10.0)), "{:.0f}")
    num("tsBall", -20 * np.log10(A_BALL / 2), "{:.0f}")
    num("edgeBallCross", brentq(lambda x: echo("edge", x) - echo("ball", x), 1.0, 50.0), "{:.0f}")
    num("aEdgeMm", (np.sqrt(C / FC / 2) / (2 * np.pi * np.tan(BETA_EDGE))) ** 2 * 1e3, "{:.2f}")


def fig_band():
    f = np.linspace(15e3, 90e3, 600)
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.2))
    ax = axs[0]
    fc, e1, _ = call_esd()
    sel = (fc > 15e3) & (fc < 90e3)
    fc, e1 = fc[sel], e1[sel]
    phi = noise_psd_pa(fc)
    ranges = [1.0, 3.0, 6.0, 12.0]
    cols = [MAGENTA, TEAL, AMBER, GREY]
    for rr, col in zip(ranges, cols):
        H = echo("pole", rr, fc) * 10 ** (-absorption_db_per_m(fc) * 2 * rr / 20)
        dens = db(e1 * H ** 2 / phi)
        ax.plot(fc / 1e3, dens, color=col, label=f"pole at {rr:.0f} m")
    ax.set_xlabel(r"Frequency $f$ (kHz)")
    ax.set_ylabel("Echo energy / noise PSD (dB)")
    ax.set_title("a) The Top of the Band Goes First", fontsize=11)
    ax.set_xlim(15, 90)
    ax.set_ylim(-50, 60)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.3), **LEG)

    ax = axs[1]
    rr = np.linspace(0.5, 20, 40)
    for key, lab, col, ls in [SHAPES[1], SHAPES[2]]:
        w = [mf_width_mm(key, x) for x in rr]
        ax.plot(rr, w, color=col, label=lab)
    ax.axhline(C / (2 * (F0 - F1)) * 1e3 * 0.89, color=INK, ls="--", lw=0.9)
    ax.text(19.5, C / (2 * (F0 - F1)) * 1e3 * 0.89 - 0.6, r"$0.89\,c/(2\Delta f)$", fontsize=8, ha="right", va="top")
    ax.set_xlabel(r"Range $r$ (m)")
    ax.set_ylabel(r"$-3$ dB width of the echo (mm)")
    ax.set_title("b) Range Resolution Is Lost", fontsize=11)
    ax.set_ylim(0, None)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.3), **LEG)
    fig.tight_layout()
    fig.savefig(FIG / "band.pdf")
    plt.close(fig)
    num("absTwenty", absorption_db_per_m(20e3), "{:.1f}")
    num("absFifty", absorption_db_per_m(50e3), "{:.1f}")
    num("absEighty", absorption_db_per_m(80e3), "{:.1f}")
    num("absDiffSix", 2 * 6 * (absorption_db_per_m(80e3) - absorption_db_per_m(20e3)), "{:.0f}")
    num("wPoleOne", mf_width_mm("pole", 1.0), "{:.1f}")
    num("wPoleTen", mf_width_mm("pole", 10.0), "{:.1f}")
    num("wPoleTwenty", mf_width_mm("pole", 20.0), "{:.1f}")
    num("wEdgeOne", mf_width_mm("edge", 1.0), "{:.1f}")


def fig_ertis(nb, dt):
    rr = np.linspace(0.3, 45, 200)
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.3))
    ax = axs[0]
    res = {}
    for key, lab, col, ls in SHAPES:
        y = [snr_bb(key, x) for x in rr]
        ax.plot(rr, y, color=col, label=lab)
        rm = max_range(lambda x: snr_bb(key, x), dt, lo=0.3, hi=100)
        res[key] = rm
        ax.plot([rm], [dt], "v", color=INK, ms=5, zorder=5)
    ax.axhline(dt, color=INK, ls="--", lw=0.9)
    ax.text(44, dt + 2, "detection threshold", fontsize=8, ha="right")
    ax.set_xlabel(r"Range $r$ (m)")
    ax.set_ylabel("SNR after processing (dB)")
    ax.set_title("a) The eRTIS Budget", fontsize=11)
    ax.set_xlim(0, 45)
    ax.set_ylim(-20, 120)

    ax = axs[1]
    sls = np.arange(90, 131, 5.0)
    for key, lab, col, ls in SHAPES:
        rm = [max_range(lambda x: snr_bb(key, x, sl=s), dt, lo=0.05, hi=100) for s in sls]
        ax.plot(sls, rm, "o-", color=col, ms=3, label=lab)
    ax.axvline(SL, color=INK, ls=":", lw=0.9)
    ax.set_xlabel("Source level (dB SPL at 1 m)")
    ax.set_ylabel(r"Maximum range $r_{\max}$ (m)")
    ax.set_title("b) What a Louder Call Buys", fontsize=11)
    ax.set_yscale("log")
    ax.set_ylim(1, 100)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06), **LEG)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "ertis.pdf")
    plt.close(fig)

    for key, nm in [("wall", "Wall"), ("pole", "Pole"), ("edge", "Edge"), ("ball", "Ball")]:
        rnb = max_range(lambda x: snr_nb(key, x, nb), dt)
        num(f"rNb{nm}", rnb, "{:.1f}")
        num(f"rBb{nm}", res[key], "{:.1f}")
        num(f"rWh{nm}", max_range(lambda x: snr_bb(key, x, whitened=True), dt, lo=0.3, hi=100), "{:.1f}")
        num(f"rLow{nm}", max_range(lambda x: snr_bb(key, x, sl=SL - 20), dt, lo=0.05, hi=100), "{:.1f}")
    num("mismatchPoleFive", snr_bb("pole", 5.0, whitened=True) - snr_bb("pole", 5.0), "{:.1f}")
    # rounded broadband ranges for the text (an order of magnitude only, Fable review 2026-11-25)
    num("rBbBallRound", res["ball"], "{:.0f}")
    num("rBbPoleFactor", res["pole"] / res["ball"], "{:.0f}")
    num("rBbWallFactor", res["wall"] / res["ball"], "{:.0f}")
    num("rNbWallBallFactor", max_range(lambda x: snr_nb("wall", x, nb), dt) / max_range(lambda x: snr_nb("ball", x, nb), dt),
        "{:.0f}")
    # length of one record of the eRTIS: 36.4 ms (1.2), echoes up to c (T_rec - T) / 2
    num("recRange", C * (36.4e-3 - T_CALL) / 2, "{:.0f}")
    # gain per 10 dB of source level around SL, for the pole
    r1 = max_range(lambda x: snr_bb("pole", x, sl=SL), dt, lo=0.05, hi=100)
    r2 = max_range(lambda x: snr_bb("pole", x, sl=SL + 10), dt, lo=0.05, hi=100)
    num("poleGainTen", r2 - r1, "{:.1f}")
    num("poleSnrFive", snr_bb("pole", 5.0), "{:.0f}")


def write_numbers(nb, dt):
    fn, pn = noise_psd_fs()
    f = np.linspace(F1, F0, 400)
    phi = noise_psd_pa(f)
    nl_bb = db(np.trapezoid(phi, f) / P_REF ** 2) if hasattr(np, "trapezoid") else db(np.trapz(phi, f) / P_REF ** 2)
    num("SL", SL)
    num("sensDbfs", SENS_DBFS)
    num("nMic", N_MIC)
    num("gArr", nb["g_arr"], "{:.0f}")
    num("gMf", nb["g_mf"], "{:.1f}")   # 21.8 dB, as in 1.2 and 4.1 (audit item 32)
    num("gProc", nb["g_mf"] + nb["g_arr"], "{:.0f}")   # matched filter and array together
    num("tb", T_CALL * (F0 - F1))
    num("nslFifty", nb["nsl"], "{:.1f}")
    num("nslThirty", db(noise_psd_pa(30e3) / P_REF ** 2), "{:.0f}")
    num("nslSeventy", db(noise_psd_pa(70e3) / P_REF ** 2), "{:.0f}")
    num("psdFsFifty", db(np.interp(50e3, fn, pn)), "{:.0f}")
    num("nlNb", nb["nl"], "{:.0f}")
    num("nlBb", nl_bb, "{:.0f}")
    num("bandDb", db(F0 - F1), "{:.1f}")
    num("alphaFifty", nb["alpha"], "{:.1f}")
    num("DT", dt, "{:.1f}")
    num("DTRound", dt, "{:.0f}")
    # range that one dB buys once absorption dominates (two-way absorption at 50 kHz)
    num("mPerDb", 1 / (2 * nb["alpha"]), "{:.1f}")
    num("pfaExp", np.log10(1 / PFA))
    num("pdPct", PD * 100)
    num("blindCm", C * T_CALL / 2 * 100)
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in NUM.items()]
    (FIG / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    nb = narrowband()
    dt = detection_threshold()
    fig_message(nb, dt)
    fig_budget(nb, dt)
    fig_shapes()
    fig_band()
    fig_ertis(nb, dt)
    write_numbers(nb, dt)


if __name__ == "__main__":
    main()
