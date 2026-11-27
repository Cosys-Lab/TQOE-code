"""Figures and numbers for book note 8.1, "Spatial Sampling, Part 1: The Aperture". Writes figures/*.pdf and
figures/numbers.tex.

Built up from simple to complex, all far field, delay-and-sum, unit weights:
  1. message: sampling a tone in time and a plane wave in space are the same operation, and an alias in time is a
     grating lobe in space (16 time samples / 8 microphones),
  2. dircos: the beam pattern of a ULA against the direction cosine u_y, periodic with period lambda/d, and the
     visible region |u_y| <= 1, broadside and steered, with the limit d < lambda / (1 + sin theta_0),
  3. lattice: a square and a hexagonal lattice filling the same circular aperture at the largest spacing that keeps
     grating lobes out of view for every look direction, their beam patterns in (u_y, u_z), the replicas of the
     visible disc, and the microphone count,
  4. ertis: the real eRTIS layout (data/mic_coordinates.mat), its nearest-neighbor spacings against lambda/2, and
     the number of microphones a Nyquist lattice would need over its aperture.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from matplotlib.lines import Line2D
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
C = 343.0
F_LO, F_HI = 20e3, 80e3                    # eRTIS band, fixed for new notes
FREQS = np.linspace(F_LO, F_HI, 121)       # band, 0.5 kHz steps
INK = "#252D32"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
NUM = {}
FLOOR = -40.0


def num(name, value, fmt="{:.0f}"):
    NUM[name] = value if isinstance(value, str) else fmt.format(value)


def lam(f):
    return C / f


def db(p, floor=FLOOR):
    """Power (already |B|^2) to dB, clipped at floor."""
    return np.maximum(10 * np.log10(np.maximum(p, 1e-30)), floor)


def ula(n, d):
    """Centered ULA along y: p_y(i) = (i - (N+1)/2) d, i = 1..N."""
    return (np.arange(1, n + 1) - (n + 1) / 2) * d


def bp_line(py, uy, f, uy0=0.0):
    """|B|^2 of delay-and-sum on a line array, against the direction cosine uy (any range, also |u| > 1)."""
    ph = 2 * np.pi * f / C * np.outer(np.atleast_1d(uy) - uy0, py)
    return np.abs(np.exp(1j * ph).mean(1)) ** 2


def bp_band(py, uy, freqs, uy0=0.0):
    return np.mean([bp_line(py, uy, f, uy0) for f in freqs], 0)


def bp_plane(pos, uy, uz, f, u0=(0.0, 0.0)):
    """|B|^2 of a planar array, pos [N, 2] = (p_y, p_z), on a grid of direction cosines (uy, uz)."""
    ph = 2 * np.pi * f / C * ((uy.ravel() - u0[0])[:, None] * pos[:, 0] + (uz.ravel() - u0[1])[:, None] * pos[:, 1])
    return (np.abs(np.exp(1j * ph).mean(1)) ** 2).reshape(uy.shape)


def width3(x, p, x0=None):
    """-3 dB width of the main lobe of the power p(x) around its global maximum, or around the peak nearest to x0
    (linear interpolation)."""
    p = p / p.max()
    k = int(np.argmax(p)) if x0 is None else int(np.argmin(np.abs(x - x0)))
    lo = k
    while lo > 0 and p[lo] >= 0.5:
        lo -= 1
    hi = k
    while hi < len(p) - 1 and p[hi] >= 0.5:
        hi += 1
    left = x[lo] + (0.5 - p[lo]) / (p[lo + 1] - p[lo]) * (x[lo + 1] - x[lo])
    right = x[hi - 1] + (p[hi - 1] - 0.5) / (p[hi - 1] - p[hi]) * (x[hi] - x[hi - 1])
    return right - left


def psl(x, p):
    """Peak sidelobe level (dB) of the power p(x): highest value outside the main lobe (between its first minima)."""
    p = p / p.max()
    k = int(np.argmax(p))
    lo = k
    while lo > 0 and p[lo - 1] < p[lo]:
        lo -= 1
    hi = k
    while hi < len(p) - 1 and p[hi + 1] < p[hi]:
        hi += 1
    side = np.concatenate([p[:lo], p[hi + 1:]])
    return 10 * np.log10(side.max()) if side.size else -np.inf


def lattice_in_disc(kind, d, radius):
    """Microphone positions [N, 2] of a square or hexagonal (triangular) lattice of spacing d inside a disc."""
    n = int(np.ceil(radius / d)) + 2
    i, j = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1))
    if kind == "square":
        y, z = i * d, j * d
    else:
        y, z = (i + 0.5 * j) * d, j * d * np.sqrt(3) / 2
    keep = y ** 2 + z ** 2 <= radius ** 2 + 1e-12
    return np.stack([y[keep], z[keep]], 1)


def lattice_in_rect(kind, d, w, h):
    """Number of lattice points of spacing d inside a w x h rectangle, maximized over a few offsets."""
    best = 0
    for oy in np.linspace(0, d, 5, endpoint=False):
        for oz in np.linspace(0, d, 5, endpoint=False):
            n = int(np.ceil(max(w, h) / d)) + 4
            i, j = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1))
            if kind == "square":
                y, z = i * d + oy, j * d + oz
            else:
                y, z = (i + 0.5 * j) * d + oy, j * d * np.sqrt(3) / 2 + oz
            best = max(best, int(np.sum((np.abs(y) <= w / 2) & (np.abs(z) <= h / 2))))
    return best


def legend_below(fig, handles, labels, ncol=4, y=0.0):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **LEG)


def tri(ax, x, y=None, filled=True, size=7):
    """True direction marker in neutral ink."""
    ax.plot([x], [y if y is not None else 0], marker="v", ms=size, color=INK,
            mfc=INK if filled else "white", mec=INK, ls="none", clip_on=False, zorder=5)


# ------------------------------------------------------------------ 1. message
def fig_message():
    f1, fs_ok, fs_bad, nt = 30e3, 100e3, 40e3, 16
    fa = abs(f1 - fs_bad)                                  # alias frequency
    num("fTone", f1 / 1e3); num("fsOk", fs_ok / 1e3); num("fsBad", fs_bad / 1e3); num("fAlias", fa / 1e3)
    num("nTime", nt)

    fmic, nmic, th1 = 40e3, 8, 20.0
    lm = lam(fmic)
    d_ok, d_bad = lm / 2, 10e-3
    u1 = np.sin(np.radians(th1))
    ua = u1 - lm / d_bad                                   # alias direction cosine, n = 1
    num("fMic", fmic / 1e3); num("nMic", nmic); num("thSrc", th1)
    num("lamForty", lm * 1e3, "{:.2f}"); num("dHalfForty", d_ok * 1e3, "{:.2f}"); num("dBad", d_bad * 1e3)
    num("ghostDeg", np.degrees(np.arcsin(ua)))

    fig, ax = plt.subplots(2, 2, figsize=(9.2, 5.0))
    # a) time
    a = ax[0, 0]
    t = np.linspace(0, 0.2e-3, 2000)
    a.plot(t * 1e3, np.cos(2 * np.pi * f1 * t), color="#c9ced3", lw=1.0, zorder=1)
    a.plot(t * 1e3, np.cos(2 * np.pi * fa * t), color=GREY, lw=1.0, ls="--", zorder=1)
    tk = np.arange(0, 0.2e-3 + 1e-12, 1 / fs_ok)
    a.plot(tk * 1e3, np.cos(2 * np.pi * f1 * tk), "o", color=MAGENTA, ms=4.5, zorder=3)
    tk = np.arange(0, 0.2e-3 + 1e-12, 1 / fs_bad)
    a.plot(tk * 1e3, np.cos(2 * np.pi * f1 * tk), "s", color=GREY, ms=5.5, mfc="none", mew=1.3, zorder=4)
    a.set_xlabel("Time $t$ (ms)"); a.set_ylabel("Pressure (a.u.)")
    a.set_title("a) Sampling in Time", loc="left", fontsize=11)
    a.set_ylim(-1.25, 1.25)

    # b) space: pressure along y at one instant, plane wave from theta_1
    b = ax[0, 1]
    y = np.linspace(-0.04, 0.04, 2000)
    b.plot(y * 1e3, np.cos(2 * np.pi / lm * u1 * y), color="#c9ced3", lw=1.0)
    b.plot(y * 1e3, np.cos(2 * np.pi / lm * ua * y), color=GREY, lw=1.0, ls="--")
    pk = ula(nmic, d_ok)
    b.plot(pk * 1e3, np.cos(2 * np.pi / lm * u1 * pk), "o", color=MAGENTA, ms=4.5, zorder=3)
    pk = ula(nmic, d_bad)
    b.plot(pk * 1e3, np.cos(2 * np.pi / lm * u1 * pk), "s", color=GREY, ms=5.5, mfc="none", mew=1.3, zorder=4)
    b.set_xlabel("Position along the array $p_y$ (mm)"); b.set_ylabel("Pressure (a.u.)")
    b.set_title("b) Sampling in Space", loc="left", fontsize=11)
    b.set_ylim(-1.25, 1.25)
    b.set_xlim(40, -40)                                    # y to the left, seen from behind the sensor

    # c) spectrum of the sampled tone (DTFT of nt samples), periodic in fs
    c = ax[1, 0]
    f = np.linspace(0, 50e3, 2001)
    for fs, col, ls, lab in ((fs_ok, MAGENTA, "-", "ok"), (fs_bad, GREY, "-", "bad")):
        k = np.arange(nt)
        x = np.cos(2 * np.pi * f1 * k / fs)
        X = np.abs(np.exp(-2j * np.pi * np.outer(f, k) / fs) @ x) ** 2
        c.plot(f / 1e3, db(X / X.max(), -30), color=col, lw=1.4 if col == MAGENTA else 1.2, ls=ls)
    c.axvline(f1 / 1e3, color=INK, lw=0.6, ls=":")
    tri(c, f1 / 1e3, 0.0)
    c.set_xlim(0, 50); c.set_ylim(-30, 2)
    c.set_xlabel("Frequency $f$ (kHz)"); c.set_ylabel("Spectrum (dB)")
    c.set_title("c) An Alias at a Wrong Frequency", loc="left", fontsize=11)

    # d) beam pattern against the look direction
    e = ax[1, 1]
    th = np.linspace(-90, 90, 1801)
    u = np.sin(np.radians(th))
    for d, col in ((d_ok, MAGENTA), (d_bad, GREY)):
        # PSF: scan the look direction for a fixed source; |B| is the same function of u - u1
        p = bp_line(ula(nmic, d), u, fmic, u1)
        e.plot(th, db(p, -30), color=col, lw=1.4 if col == MAGENTA else 1.2)
    e.axvline(th1, color=INK, lw=0.6, ls=":")
    tri(e, th1, 0.0)
    e.set_xlim(-90, 90); e.set_ylim(-30, 2); e.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    e.set_xlabel(r"Look direction $\theta_0$ ($^\circ$)"); e.set_ylabel("Beamformer output (dB)")
    e.set_title("d) A Grating Lobe in a Wrong Direction", loc="left", fontsize=11)

    fig.tight_layout(h_pad=1.2)
    h = [Line2D([], [], color=MAGENTA, marker="o", ms=4.5, lw=1.4),
         Line2D([], [], color=GREY, marker="s", ms=5, mfc="none", lw=1.2),
         Line2D([], [], color=GREY, ls="--", lw=1.0),
         Line2D([], [], color=INK, marker="v", ls="none", ms=7)]
    lab = [f"fine: $f_s$ = {fs_ok / 1e3:.0f} kHz, $d = \\lambda/2$ = {d_ok * 1e3:.2f} mm",
           f"coarse: $f_s$ = {fs_bad / 1e3:.0f} kHz, $d$ = {d_bad * 1e3:.0f} mm",
           "the alias that fits the coarse samples", "true frequency / direction"]
    legend_below(fig, h, lab, ncol=2, y=0.01)
    print_lines(fig).savefig(FIG / "message.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 2. direction cosines and the visible region
def fig_dircos():
    n = 12
    f = 40e3
    lm = lam(f)
    th0 = 40.0
    u0 = np.sin(np.radians(th0))
    cases = [(0.5, 0.0, MAGENTA, r"a) $d = 0.5\lambda$, Broadside"),
             (0.75, 0.0, TEAL, r"b) $d = 0.75\lambda$, Broadside"),
             (0.75, u0, GREY, r"c) $d = 0.75\lambda$, Steered to $\theta_0 = %d^\circ$" % th0)]
    num("nDircos", n); num("thSteer", th0); num("uSteer", u0, "{:.2f}")
    num("dMaxSteer", 1 / (1 + u0), "{:.2f}")
    num("glThreeQuarter", 1 / 0.75, "{:.2f}")
    num("glSteeredU", u0 - 1 / 0.75, "{:.2f}")
    num("glSteeredDeg", np.degrees(np.arcsin(u0 - 1 / 0.75)))

    fig = plt.figure(figsize=(9.2, 4.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.9, 1], hspace=0.55, wspace=0.28)
    uu = np.linspace(-3, 3, 3001)
    for r, (dl, uc, col, title) in enumerate(cases):
        a = fig.add_subplot(gs[r, 0])
        p = bp_line(ula(n, dl * lm), uu, f, uc)
        a.axvspan(-3, -1, color="#eef0f2", lw=0, zorder=0)
        a.axvspan(1, 3, color="#eef0f2", lw=0, zorder=0)
        a.plot(uu, db(p, -30), color=col, lw=1.3)
        a.axvline(-1, color=INK, lw=0.7); a.axvline(1, color=INK, lw=0.7)
        a.set_xlim(-3, 3); a.set_ylim(-30, 3)
        a.set_yticks([0, -15, -30])
        a.set_title(title, loc="left", fontsize=10)
        if r == 0:
            for xx in (2.6, -2.6):
                a.text(xx, -14, "invisible", ha="center", va="center", fontsize=7, color=INK, rotation=90,
                       bbox=dict(fc="#eef0f2", ec="none", pad=1.0), zorder=6)
        if r == 1:
            a.set_ylabel("Beam pattern (dB)")
        if r < 2:
            a.set_xticklabels([])
        else:
            a.set_xlabel(r"Direction cosine $u_y = \sin\theta$")
        # mark the period lambda/d
        if r == 1:
            a.annotate("", xy=(0, -26), xytext=(1 / dl, -26),
                       arrowprops=dict(arrowstyle="<->", color=INK, lw=0.7))
            a.text(0.5 / dl, -24.5, r"$\lambda/d$", ha="center", va="bottom", fontsize=9,
                   bbox=dict(fc="white", ec="none", pad=0.5), zorder=6)
    b = fig.add_subplot(gs[:, 1])
    t0 = np.linspace(0, 90, 400)
    b.plot(t0, 1 / (1 + np.sin(np.radians(t0))), color=INK, lw=1.3)
    b.fill_between(t0, 1 / (1 + np.sin(np.radians(t0))), 1.1, color="#eef0f2", lw=0)
    b.plot([0], [0.5], "o", color=MAGENTA, ms=6, zorder=4)
    b.plot([0], [0.75], "o", color=TEAL, ms=6, zorder=4)
    b.plot([th0], [0.75], "o", color=GREY, ms=6, zorder=4)
    b.text(45, 0.93, "grating lobe in view", ha="center", fontsize=8, color=GREY)
    b.text(30, 0.36, r"$d < \lambda/(1+\sin\theta_0)$", ha="center", fontsize=9)
    b.set_xlim(0, 90); b.set_ylim(0.3, 1.05); b.set_xticks([0, 30, 60, 90])
    b.set_xlabel(r"Steering angle $\theta_0$ ($^\circ$)"); b.set_ylabel(r"Largest spacing $d/\lambda$")
    b.set_title("d) The Spacing Limit", loc="left", fontsize=10)
    print_lines(fig).savefig(FIG / "dircos.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 3. square against hexagonal lattices
def fig_lattice():
    f = 40e3
    lm = lam(f)
    R = 3 * lm
    d_sq, d_hx = lm / 2, lm / np.sqrt(3)
    sq = lattice_in_disc("square", d_sq, R)
    hx = lattice_in_disc("hex", d_hx, R)
    num("radLat", R / lm); num("nSq", len(sq)); num("nHex", len(hx))
    num("hexSave", 100 * (1 - len(hx) / len(sq)))
    num("hexSaveTheory", 100 * (1 - np.sqrt(3) / 2), "{:.1f}")
    num("dHexOverLam", 1 / np.sqrt(3), "{:.3f}")

    g = np.linspace(-2.7, 2.7, 361)
    UY, UZ = np.meshgrid(g, g)
    P_sq = bp_plane(sq, UY, UZ, f)
    P_hx = bp_plane(hx, UY, UZ, f)
    # widths through broadside, in u
    num("wSq", width3(g, P_sq[180, :]), "{:.3f}")
    num("wHx", width3(g, P_hx[180, :]), "{:.3f}")

    fig, ax = plt.subplots(2, 2, figsize=(8.0, 7.6), gridspec_kw=dict(height_ratios=[1, 1.15]))
    for a, pos, col, title in ((ax[0, 0], sq, TEAL, r"a) Square Lattice, $d = \lambda/2$"),
                               (ax[0, 1], hx, MAGENTA, r"b) Hexagonal Lattice, $d = \lambda/\sqrt{3}$")):
        a.add_patch(plt.Circle((0, 0), R / lm, fill=False, color=INK, lw=0.8, ls="--"))
        a.plot(pos[:, 0] / lm, pos[:, 1] / lm, "o", color=col, ms=3.2)
        a.set_aspect("equal"); a.set_xlim(3.4, -3.4); a.set_ylim(-3.4, 3.4)
        a.set_xlabel(r"$p_y/\lambda$"); a.set_ylabel(r"$p_z/\lambda$")
        a.set_title(f"{title}\n$N$ = {len(pos)}", loc="left", fontsize=10)

    # reciprocal lattice points (in u units: lambda * b)
    def recip(kind):
        if kind == "square":
            b1, b2 = np.array([1, 0]) / 0.5, np.array([0, 1]) / 0.5
        else:
            dd = 1 / np.sqrt(3)
            b1, b2 = np.array([1, -1 / np.sqrt(3)]) / dd, np.array([0, 2 / np.sqrt(3)]) / dd
        pts = [i * b1 + j * b2 for i in range(-3, 4) for j in range(-3, 4) if (i, j) != (0, 0)]
        return np.array(pts)

    for a, P, kind, title in ((ax[1, 0], P_sq, "square", "c) Square: Beam Pattern\nin $(u_y, u_z)$"),
                              (ax[1, 1], P_hx, "hex", "d) Hexagonal: Beam Pattern\nin $(u_y, u_z)$")):
        im = a.imshow(db(P, -30), extent=[g[0], g[-1], g[0], g[-1]], origin="lower", cmap=CMAP, vmin=-30, vmax=0,
                      rasterized=True)
        a.add_patch(plt.Circle((0, 0), 1, fill=False, color="white", lw=1.3))
        for q in recip(kind):
            if np.hypot(*q) < 3.5:
                a.add_patch(plt.Circle(q, 1, fill=False, color="white", lw=0.8, ls="--"))
        a.grid(False)
        a.set_aspect("equal"); a.set_xlim(2.7, -2.7); a.set_ylim(-2.7, 2.7)
        a.set_xlabel(r"$u_y$"); a.set_ylabel(r"$u_z$")
        a.set_title(title, loc="left", fontsize=10)
    fig.tight_layout(h_pad=1.0)
    cb = fig.colorbar(im, ax=ax[1, :], orientation="horizontal", fraction=0.04, pad=0.22, aspect=40)
    cb.set_label("Beam pattern (dB)")
    print_lines(fig).savefig(FIG / "lattice.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 6. the eRTIS
def fig_ertis():
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3   # m, (p_y, p_z)
    m = m - m.mean(0)
    w, h = np.ptp(m[:, 0]), np.ptp(m[:, 1])
    D = cdist(m, m)
    np.fill_diagonal(D, np.inf)
    nn = D.min(1)
    num("nErtis", len(m)); num("apW", w * 1e3); num("apH", h * 1e3)
    num("nnMin", nn.min() * 1e3, "{:.1f}"); num("nnMax", nn.max() * 1e3, "{:.1f}"); num("nnMean", nn.mean() * 1e3, "{:.1f}")
    num("fNyqNN", C / (2 * nn.mean()) / 1e3, "{:.0f}")
    num("nnRatioMin", nn.min() / (lam(F_HI) / 2), "{:.1f}"); num("nnRatioMax", nn.max() / (lam(F_HI) / 2), "{:.1f}")
    num("halfLamLo", lam(F_LO) / 2 * 1e3, "{:.2f}"); num("halfLamHi", lam(F_HI) / 2 * 1e3, "{:.2f}")
    num("hexLamHi", lam(F_HI) / np.sqrt(3) * 1e3, "{:.2f}")
    num("dForty", lam(40e3) / 2 * 1e3, "{:.2f}")
    for f, tag in ((F_HI, "Hi"), (40e3, "Mid"), (F_LO, "Lo")):
        num(f"nSqErtis{tag}", lattice_in_rect("square", lam(f) / 2, w, h))
        num(f"nHxErtis{tag}", lattice_in_rect("hex", lam(f) / np.sqrt(3), w, h))
    num("ratioHexErtis", lattice_in_rect("hex", lam(F_HI) / np.sqrt(3), w, h) / len(m), "{:.0f}")
    # frequency up to which 32 microphones on a hexagonal lattice fill the aperture
    fgrid = np.linspace(5e3, 90e3, 341)
    nsq = np.array([lattice_in_rect("square", lam(f) / 2, w, h) for f in fgrid])
    nhx = np.array([lattice_in_rect("hex", lam(f) / np.sqrt(3), w, h) for f in fgrid])
    num("fFullHex", fgrid[np.where(nhx <= len(m))[0].max()] / 1e3, "{:.0f}")
    num("fFullSq", fgrid[np.where(nsq <= len(m))[0].max()] / 1e3, "{:.0f}")

    fig, ax = plt.subplots(1, 3, figsize=(9.2, 2.9), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
    a = ax[0]
    d = lam(F_HI) / np.sqrt(3)
    n_ = int(np.ceil(w / d)) + 4
    i, j = np.meshgrid(np.arange(-n_, n_ + 1), np.arange(-n_, n_ + 1))
    y, z = (i + 0.5 * j) * d, j * d * np.sqrt(3) / 2
    k = (np.abs(y) <= w / 2) & (np.abs(z) <= h / 2)
    a.plot(y[k] * 1e3, z[k] * 1e3, ".", color="#c9ced3", ms=1.6, zorder=1)
    a.plot(m[:, 0] * 1e3, m[:, 1] * 1e3, "o", color=MAGENTA, ms=4.5, zorder=3)
    a.set_aspect("equal"); a.set_xlim(w / 2 * 1e3 + 4, -w / 2 * 1e3 - 4); a.set_ylim(-h / 2 * 1e3 - 4, h / 2 * 1e3 + 4)
    a.set_xlabel("$p_y$ (mm)"); a.set_ylabel("$p_z$ (mm)")
    a.set_title("a) eRTIS Layout, From Behind", loc="left", fontsize=10)

    b = ax[1]
    b.hist(nn * 1e3, bins=np.arange(0, 11, 0.5), color=MAGENTA, alpha=0.85, rwidth=0.9)
    for f, ls in ((F_HI, "-"), (40e3, "--"), (F_LO, ":")):
        b.axvline(lam(f) / 2 * 1e3, color=INK, lw=0.9, ls=ls)
        b.text(lam(f) / 2 * 1e3 - 0.15, 11.5, f"$\\lambda/2$ at {f / 1e3:.0f} kHz", rotation=90, fontsize=7,
               ha="right", va="top")
    b.set_xlim(0, 11); b.set_ylim(0, 12)
    b.set_xlabel("Nearest-neighbor spacing (mm)"); b.set_ylabel("Microphones")
    b.set_title("b) Spacings", loc="left", fontsize=10)

    c = ax[2]
    c.semilogy(fgrid / 1e3, nhx, color=MAGENTA, lw=1.4, label="hexagonal")
    c.semilogy(fgrid / 1e3, nsq, color=GREY, lw=1.3, label="square")
    c.axhline(len(m), color=INK, lw=0.8, ls=":", label="eRTIS (32)")
    c.axvspan(F_LO / 1e3, F_HI / 1e3, color="#eef0f2", lw=0, zorder=0)
    c.set_xlim(5, 90); c.set_ylim(0.5, 1500)
    c.set_xlabel(r"Highest frequency $f_{\max}$ (kHz)"); c.set_ylabel("Microphones needed")
    c.set_title("c) Nyquist Count", loc="left", fontsize=10)
    fig.tight_layout(w_pad=1.0)
    c.legend(loc="lower right", ncol=1, **LEG)
    print_lines(fig).savefig(FIG / "ertis.pdf")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    num("hexDensityRatio", np.sqrt(3) / 2, "{:.3f}")
    fig_message()
    fig_dircos()
    fig_lattice()
    fig_ertis()
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in NUM.items()]
    (FIG / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(NUM)} numbers")


if __name__ == "__main__":
    main()
