"""Figures and numbers for book note 8.3, "Sizing an Array". Writes figures/*.pdf and figures/numbers.tex.

Built up from simple to complex, all far field, delay-and-sum with unit weights, ideal omnidirectional microphones:
  1. message: the three real points on the curve (uRTIS, eRTIS, HiRIS), their layouts at one scale and their
     horizontal beam patterns over the band,
  2. cost: the design chart (number of microphones against aperture, with the Nyquist lines, the resolution and the
     1/N floor), and the numbers of what extra array gain buys in range, with A_air(f).
paper_figures.py makes tro2013.pdf and hiris_psf.pdf (redrawn from the published figures).

The sensor layouts and constants are in rtis.py, copied from book note 1.2 (`Book/01.2 - The RTIS Family/code/`),
with the eRTIS layout in data/mic_coordinates.mat (copied from the same note).
"""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.spatial.distance import pdist

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from laeap import disk, laeap_grid  # noqa: E402
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401
import rtis  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
C = rtis.C
F_LO, F_HI = rtis.BAND
F_NB = 40e3
FREQS = np.linspace(F_LO, F_HI, 31)        # the call band, 2 kHz steps, for incoherent sums
FREQS_MC = np.linspace(F_LO, F_HI, 13)     # coarser, for the Monte Carlo runs
N_S = rtis.RECORD_BITS // rtis.DECIM       # samples per microphone in one eRTIS measurement (16,384)
M_ERTIS = 100                              # directions for -3 dB coverage of the hemisphere, eRTIS (Reijniers 2020)
NUM = {}
RNG = np.random.default_rng(83)

COL = {"urtis": AMBER, "ertis": MAGENTA, "hiris": TEAL}
SENSORS = {  # key: (name, layout [N, 2] in m, grid (ny, nz, pitch) or None)
    "urtis": (r"$\mu$RTIS", rtis.urtis(), (6, 5, rtis.URTIS_PITCH)),
    "ertis": ("eRTIS", rtis.ertis(), None),
    "hiris": ("HiRIS", rtis.hiris(), (32, 32, rtis.HIRIS_PITCH)),
}
ORDER = ["urtis", "ertis", "hiris"]


WORDS = {8: "Eight", 16: "Sixteen", 32: "ThirtyTwo", 64: "SixtyFour", 128: "OneTwentyEight", 256: "TwoFiftySix"}


def num(name, value, fmt="{:.0f}"):
    for n, w in WORDS.items():
        name = name.replace(f"{{{n}}}", w)
    assert name.isalpha(), name
    s = value if isinstance(value, str) else fmt.format(value)
    NUM[name] = s.replace("-", "$-$", 1) if s.startswith("-") else s


def lam(f):
    return C / f


def db(p, floor=-60.0):
    return np.maximum(10 * np.log10(np.maximum(p, 1e-30)), floor)


# ------------------------------------------------------------------ beam patterns
def af_line(n, d, u, f):
    """|B| of a centered regular line of n microphones with spacing d, steered broadside, against u."""
    p = (np.arange(n) - (n - 1) / 2) * d
    return np.abs(np.exp(1j * 2 * np.pi * f / C * np.asarray(u)[..., None] * p).mean(-1))


def power(pos, uy, uz, freqs, grid=None, chunk=2048):
    """Mean over freqs of B^2 (delay-and-sum, steered straight ahead) at direction cosines (uy, uz)."""
    uy = np.asarray(uy, float)
    uz = np.broadcast_to(np.asarray(uz, float), uy.shape)
    freqs = np.atleast_1d(freqs)
    if grid is not None:
        ny, nz, d = grid
        return np.mean([(af_line(ny, d, uy, f) * af_line(nz, d, uz, f)) ** 2 for f in freqs], 0)
    shape = uy.shape
    a, b = uy.ravel(), uz.ravel()
    out = np.zeros(a.size)
    for f in freqs:
        k = 2 * np.pi * f / C
        for s in range(0, a.size, chunk):
            ph = k * (np.outer(a[s:s + chunk], pos[:, 0]) + np.outer(b[s:s + chunk], pos[:, 1]))
            out[s:s + chunk] += np.cos(ph).mean(1) ** 2 + np.sin(ph).mean(1) ** 2
    return (out / len(freqs)).reshape(shape)


THETA = np.linspace(-90, 90, 3601)


def cut(pos, freqs, plane="az", grid=None):
    s = np.sin(np.radians(THETA))
    z = np.zeros_like(s)
    return power(pos, s, z, freqs, grid) if plane == "az" else power(pos, z, s, freqs, grid)


def width3(P, x=THETA):
    """-3 dB width of the main lobe around the center of x (linear interpolation)."""
    P = P / P.max()
    i0 = len(x) // 2
    lo = i0
    while lo > 0 and P[lo - 1] >= 0.5:
        lo -= 1
    hi = i0
    while hi < len(x) - 1 and P[hi + 1] >= 0.5:
        hi += 1
    left = x[lo - 1] + (0.5 - P[lo - 1]) / (P[lo] - P[lo - 1]) * (x[lo] - x[lo - 1]) if lo > 0 else x[0]
    right = x[hi] + (P[hi] - 0.5) / (P[hi] - P[hi + 1]) * (x[hi + 1] - x[hi]) if hi < len(x) - 1 else x[-1]
    return right - left


def first_null(P, x=THETA):
    """Distance from the center of x to the first local minimum (smallest of both sides)."""
    i0 = len(x) // 2
    out = []
    for step in (1, -1):
        i = i0
        while 0 < i + step < len(x) - 1 and P[i + step] < P[i]:
            i += step
        out.append(abs(x[i] - x[i0]))
    return min(out)


def psl_line(P, x):
    """Peak sidelobe (dB) of a 1D power pattern P(x), outside the main lobe between its first minima."""
    P = P / P.max()
    i0 = len(x) // 2
    lo = i0
    while lo > 0 and P[lo - 1] < P[lo]:
        lo -= 1
    hi = i0
    while hi < len(x) - 1 and P[hi + 1] < P[hi]:
        hi += 1
    side = np.concatenate([P[:lo], P[hi + 1:]])
    return 10 * np.log10(side.max())


def psl_plane(pos, freqs, u, inside, grid=None, P=None):
    """Peak sidelobe (dB) on the hemisphere: the maximum outside the ellipse (in direction cosines) through the first
    nulls of the azimuth and elevation cuts (the method of book note 1.2)."""
    na = np.sin(np.radians(first_null(cut(pos, freqs, "az", grid))))
    ne = np.sin(np.radians(first_null(cut(pos, freqs, "el", grid))))
    if P is None:
        P = power(pos, u[..., 1], u[..., 2], freqs, grid)
    main = (u[..., 1] / na) ** 2 + (u[..., 2] / ne) ** 2 < 1
    return 10 * np.log10(np.max(np.where(inside & ~main, P, 0))), P


# ------------------------------------------------------------------ layouts
def poisson_ellipse(n, a, b, rng, frac=0.72):
    """n points in an ellipse with semi-axes a, b, by dart throwing with a minimum distance (Poisson disc)."""
    r = frac * np.sqrt(np.pi * a * b / n)
    while True:
        pts = []
        for _ in range(60 * n):
            y, z = rng.uniform(-a, a), rng.uniform(-b, b)
            if (y / a) ** 2 + (z / b) ** 2 > 1:
                continue
            if all((y - q[0]) ** 2 + (z - q[1]) ** 2 >= r * r for q in pts):
                pts.append((y, z))
                if len(pts) == n:
                    p = np.array(pts)
                    return p - p.mean(0)
        r *= 0.95


def hex_ellipse(n, a, b):
    """A hexagonal lattice in an ellipse with semi-axes a, b, with the spacing that gives the count closest to n."""
    def pts(d):
        k = int(np.ceil(max(a, b) / d)) + 2
        i, j = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1))
        y, z = (i + 0.5 * (j % 2)) * d, j * d * np.sqrt(3) / 2
        keep = (y / a) ** 2 + (z / b) ** 2 <= 1
        p = np.c_[y[keep], z[keep]]
        return p - p.mean(0)
    best = None
    for d in np.geomspace(0.5e-3, 40e-3, 600):
        p = pts(d)
        if best is None or abs(len(p) - n) < abs(len(best[1]) - n):
            best = (d, p)
    return best


# ------------------------------------------------------------------ figure 1
def sensor_numbers():
    """Widths, PSL, gains and costs of the three sensors over the band (and at 40 kHz)."""
    X, Y, u, inside = laeap_grid(201)
    out = {}
    for k in ORDER:
        name, pos, g = SENSORS[k]
        wa = width3(cut(pos, FREQS, "az", g))
        we = width3(cut(pos, FREQS, "el", g))
        psl, _ = psl_plane(pos, FREQS, u, inside, g)
        ext = np.ptp(pos, 0)
        out[k] = dict(N=len(pos), wa=wa, we=we, psl=psl, Dy=ext[0], Dz=ext[1])
    for k in ORDER:
        o = out[k]
        o["M"] = M_ERTIS * out["ertis"]["wa"] * out["ertis"]["we"] / (o["wa"] * o["we"])
        o["adds"] = o["N"] * o["M"] * N_S
        o["rate"] = o["N"] * rtis.F_PDM
        o["ga"] = 10 * np.log10(o["N"])
        key = k.capitalize()
        num(f"n{key}", o["N"])
        num(f"wAz{key}", o["wa"], "{:.1f}")
        num(f"wEl{key}", o["we"], "{:.1f}")
        num(f"psl{key}", o["psl"])
        num(f"apY{key}", o["Dy"] * 1e3, "{:.0f}")
        num(f"apZ{key}", o["Dz"] * 1e3, "{:.0f}")
        num(f"ga{key}", o["ga"], "{:.0f}")
        num(f"dirs{key}", round(o["M"], -1) if o["M"] > 50 else o["M"])
        num(f"rate{key}", o["rate"] / 1e6, "{:,.0f}")
        num(f"rateG{key}", o["rate"] / 1e9, "{:.1f}")
        a = o["adds"]
        num(f"adds{key}", a / 1e6, "{:,.0f}" if a >= 1e7 else "{:.0f}")
        num(f"addsG{key}", a / 1e9, "{:.1f}")
        num(f"floor{key}", -10 * np.log10(o["N"]), "{:.0f}")
    num("nS", f"{N_S:,}".replace(",", "{,}"))
    num("dirsBase", M_ERTIS)
    num("addRatio", out["hiris"]["adds"] / out["ertis"]["adds"], "{:.0f}")
    num("gaDiff", out["hiris"]["ga"] - out["ertis"]["ga"], "{:.0f}")
    num("fPdm", rtis.F_PDM / 1e6, "{:.1f}")
    return out


def fig_message(out):
    """a) The three layouts at one scale. b) Their horizontal beam patterns over the band."""
    fig = plt.figure(figsize=(7.2, 2.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], wspace=0.25)
    ax = fig.add_subplot(gs[0])
    x0, gap = 0.0, 16.0
    for k in ORDER:
        name, pos, _ = SENSORS[k]
        p = pos * 1e3
        w = np.ptp(p[:, 0])
        cx = x0 + w / 2
        ax.plot(cx - p[:, 0], p[:, 1], "o", color=COL[k], ms=1.6 if k == "hiris" else 2.8, mew=0)
        ax.text(cx, -66, f"{name}\n$N = {len(p)}$", ha="center", va="top", fontsize=8, color=INK)
        x0 += w + gap
    ax.plot([x0 - gap - 50, x0 - gap], [72, 72], color=INK, lw=1.2)
    ax.text(x0 - gap - 25, 75, "50 mm", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-4, x0 - gap + 4); ax.set_ylim(-85, 85)
    ax.set_title("a) Three Arrays, One Scale", loc="left", fontsize=10)

    ax = fig.add_subplot(gs[1])
    for k in ORDER:
        name, pos, g = SENSORS[k]
        ax.plot(THETA, db(cut(pos, FREQS, "az", g)), color=COL[k], lw=1.0, label=name,
                zorder=3 if k == "ertis" else 2)
    ax.set_xlim(-90, 90); ax.set_ylim(-40, 2); ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)"); ax.set_ylabel("Beam pattern (dB)")
    ax.set_title("b) Over the Band, 20 to 80 kHz", loc="left", fontsize=10)
    ax.legend(loc="lower center", ncol=3, columnspacing=1.0, borderaxespad=0.1, **LEG)   # in the empty band below -30 dB
    fig.subplots_adjust(bottom=0.17)
    fig.savefig(FIG / "message.pdf"); plt.close(fig)


# ------------------------------------------------------------------ figure 2
def range_factor(dg, f, r1):
    """Range r2 at which a ball echo has lost dg dB more than at r1 (two-way spreading 40 log r and absorption)."""
    A = rtis_abs(f)
    g = lambda r2: 40 * np.log10(r2 / r1) + 2 * A * (r2 - r1) - dg  # noqa: E731
    return brentq(g, r1, 100 * r1)


def rtis_abs(f, temperature_c=20.0, humidity_pct=50.0, pressure_kpa=101.325):
    """ISO 9613-1 absorption of air A_air(f) in dB/m (copied from book note 3.3, code/make_figures.py)."""
    f = np.asarray(f, float)
    T, T0, T01 = temperature_c + 273.15, 293.15, 273.16
    pa = pressure_kpa / 101.325
    h = humidity_pct * 10 ** (-6.8346 * (T01 / T) ** 1.261 + 4.6151) / pa
    fro = pa * (24 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    frn = pa * (T / T0) ** -0.5 * (9 + 280 * h * np.exp(-4.170 * ((T / T0) ** (-1 / 3) - 1)))
    return 8.686 * f ** 2 * (1.84e-11 / pa * (T / T0) ** 0.5 + (T / T0) ** -2.5 * (
        0.01275 * np.exp(-2239.1 / T) / (fro + f ** 2 / fro) + 0.1068 * np.exp(-3352.0 / T) / (frn + f ** 2 / frn)))


def fig_cost(out):
    """The design chart: number of microphones against aperture, with the Nyquist lines of a regular grid, the main
    lobe (top axis) and the 1/N floor (right axis). The range numbers of the text are computed below."""
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    D = np.geomspace(8, 300, 200)                  # mm
    for f, ls, lab in ((80e3, "--", "regular grid at $\lambda/2$, 80 kHz"),
                       (40e3, ":", "regular grid at $\lambda/2$, 40 kHz")):
        h = lam(f) / 2 * 1e3
        ax.loglog(D, (D / h + 1) ** 2, ls, color=GREY, lw=1.2, label=lab)
    for k in ORDER:
        o = out[k]
        Dk = max(o["Dy"], o["Dz"]) * 1e3
        ax.loglog([Dk], [o["N"]], "o", color=COL[k], ms=7, mec=INK, mew=0.5, zorder=4, label=SENSORS[k][0])
    ax.set_xlim(8, 300); ax.set_ylim(4, 1e4)
    ax.set_xlabel("Extent of the array (mm)"); ax.set_ylabel("Number of microphones $N$")
    top = ax.secondary_xaxis("top", functions=(lambda d: np.degrees(0.886 * lam(F_NB) * 1e3 / np.maximum(d, 1e-3)),
                                               lambda w: 0.886 * lam(F_NB) * 1e3 / np.radians(np.maximum(w, 1e-3))))
    top.set_xlabel(r"Main lobe at 40 kHz ($^\circ$)")
    top.set_xticks([40, 20, 10, 5, 2])
    top.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    top.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    right = ax.twinx()
    right.set_yscale("log"); right.set_ylim(ax.get_ylim()); right.grid(False)
    right.spines["right"].set_visible(True)
    right.set_yticks([10, 100, 1000, 10000]); right.set_yticklabels(["$-10$", "$-20$", "$-30$", "$-40$"])
    right.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    right.set_ylabel("$1/N$ floor (dB)")
    ax.legend(loc="upper left", **LEG)
    fig.tight_layout()
    print_lines(fig).savefig(FIG / "cost.pdf"); plt.close(fig)

    r1 = 4.0
    g15 = out["hiris"]["ga"] - out["ertis"]["ga"]
    num("rOne", r1, "{:.0f}")
    num("rSpread", r1 * 10 ** (g15 / 40), "{:.1f}")
    for f, tag in ((20e3, "Twenty"), (40e3, "Forty"), (80e3, "Eighty")):
        num(f"rAbs{tag}", range_factor(g15, f, r1), "{:.1f}")
        num(f"aAir{tag}", rtis_abs(f), "{:.1f}")
    num("rThree", r1 * 10 ** (3 / 40), "{:.2f}")
    he = lam(F_HI) / 2
    # grid points that fit in the extent of the eRTIS, the counting rule of 8.1
    ne = (np.floor(out["ertis"]["Dy"] / he) + 1) * (np.floor(out["ertis"]["Dz"] / he) + 1)
    num("nyqErtis", ne)
    num("nyqErtisRate", ne * rtis.F_PDM / 1e9, "{:.1f}")
    hh = lam(F_HI) / 2
    nh = (out["hiris"]["Dy"] / hh + 1) * (out["hiris"]["Dz"] / hh + 1)
    num("nyqHiris", round(nh, -2), "{:,.0f}")


def write_numbers():
    with open(FIG / "numbers.tex", "w", encoding="utf-8") as fh:
        for k, v in NUM.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    out = sensor_numbers()
    fig_message(out)
    fig_cost(out)
    write_numbers()


if __name__ == "__main__":
    main()
