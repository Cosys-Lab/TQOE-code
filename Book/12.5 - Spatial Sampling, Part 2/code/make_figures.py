"""Figures and numbers for book note 9.1, "Spatial Sampling, Part 2: The Directions". Writes figures/*.pdf and
figures/numbers.tex.

The beamformer samples the image in its look directions. Everything here is simulated (far field, delay-and-sum,
unit weights, power beam patterns), built up from simple to complex:
  1. message: an 8 x 8 URA at 40 kHz, the smallest set of look directions that covers the frontal hemisphere at
     -3 dB, for a regular azimuth/elevation grid, an equal-area grid and a hexagonal lattice in direction cosines,
     on LAEAP discs, and the worst-case coverage against the number of directions,
  2. ula: a ULA of 16 microphones at 40 kHz in the horizontal plane, beams uniform in azimuth against beams uniform
     in u_y = sin(theta), for the same -3 dB coverage,
  3. lattice: covering the direction-cosine disc with the -3 dB spots of the URA, square against hexagonal, and the
     elongated hexagonal lattice for a rectangular aperture (12 x 6),
  4. laeap: the hexagonal direction-cosine samples and an equal-area set on one LAEAP disc, and the number of beams
     per PSF against the off-axis angle,
  5. (interp, removed in the style pass of 2026-11-24): interpolating a sampled image of three reflectors for display, nearest and linear, at the -3 dB
     density and at the Nyquist density of the image,
  6. ertis: the eRTIS layout, its PSF over the band 20 to 80 kHz in direction cosines, the elongated lattice, and
     the coverage of the three strategies,
  7. confusion: the cone of confusion of a ULA, front against back for a planar array, and the rim.

The coverage of a set of look directions psi_0(m), m = 1..M, is C(psi) = max_m B^2_{psi_0(m)}(psi), and its worst
case C_min = min over the frontal hemisphere (Reijniers, Kerstens and Steckel 2020 call it the sensitivity). For a
planar array the PSF is shift-invariant in (u_y, u_z), so B^2 is evaluated as a function of u - u_0.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from matplotlib.lines import Line2D
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401
import laeap  # noqa: E402

FIG = HERE / "figures"
C = 343.0
F0 = 40e3
LAM0 = C / F0
F_LO, F_HI = 20e3, 80e3                    # eRTIS band, fixed for new notes
INK = "#252D32"
LIGHT = "#c9ced3"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
NUM = {}
R2 = np.sqrt(2)


def num(name, value, fmt="{:.0f}"):
    NUM[name] = value if isinstance(value, str) else fmt.format(value)


def thousands(n):
    return f"{int(round(n)):,}".replace(",", "{,}")


def db(p, floor=-40.0):
    return np.maximum(10 * np.log10(np.maximum(p, 1e-30)), floor)


# ------------------------------------------------------------------ arrays and PSFs
def ula(n, d):
    return (np.arange(1, n + 1) - (n + 1) / 2) * d


def ura(ny, nz, d):
    Y, Z = np.meshgrid(ula(ny, d), ula(nz, d))
    return np.stack([Y.ravel(), Z.ravel()], 1)


def dirichlet2(n, d, f, du):
    """|B|^2 of a centered ULA of n microphones, spacing d, at frequency f, against the direction-cosine offset du."""
    x = np.pi * d * f / C * np.asarray(du, float)
    s = np.sin(x)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(np.abs(s) < 1e-12, 1.0, np.sin(n * x) / (n * s))
    return r ** 2


def ura_psf(ny, nz, d, f):
    """Power PSF of a URA as a function of (du_y, du_z), closed form."""
    return lambda dy, dz: dirichlet2(ny, d, f, dy) * dirichlet2(nz, d, f, dz)


def call_weights(freqs, T=2.5e-3, fs=450e3):
    """Call-weighted band (6.3): |S_b(f)|^4 of the hyperbolic eRTIS call (80 to 20 kHz, 5% cosine ramps)."""
    n = int(round(T * fs))
    t = np.arange(n) / fs
    a, b = 1 / F_HI, (1 / F_LO - 1 / F_HI) / T
    x = np.sin(2 * np.pi / b * np.log1p(b * t / a))
    rn = int(0.05 * n)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(rn) / rn)
    x[:rn] *= ramp
    x[-rn:] *= ramp[::-1]
    f = np.fft.rfftfreq(1 << 16, 1 / fs)
    S = np.abs(np.fft.rfft(x, 1 << 16)) ** 2
    return np.interp(freqs, f, S) ** 2


def grid_psf(pos, freqs, half=0.6, n=241, weights=None):
    """Power PSF of an arbitrary planar layout pos [N, 2] (p_y, p_z), averaged over freqs (with weights, flat by
    default), on a grid of (du_y, du_z), returned as an interpolating function."""
    g = np.linspace(-half, half, n)
    UY, UZ = np.meshgrid(g, g, indexing="ij")
    P = np.zeros(UY.size)
    a, b = UY.ravel(), UZ.ravel()
    wts = np.ones(len(freqs)) if weights is None else np.asarray(weights, float)
    for f, wt in zip(freqs, wts):
        k = 2 * np.pi * f / C
        for s in range(0, a.size, 8000):
            ph = k * (a[s:s + 8000, None] * pos[:, 0] + b[s:s + 8000, None] * pos[:, 1])
            P[s:s + 8000] += wt * np.abs(np.exp(1j * ph).mean(1)) ** 2
    P = (P / P.max()).reshape(UY.shape)
    it = RegularGridInterpolator((g, g), P, bounds_error=False, fill_value=0.0)
    return lambda dy, dz: it(np.stack([np.ravel(dy), np.ravel(dz)], 1)).reshape(np.shape(dy)), g, P


def half_width(psf, axis):
    """-3 dB half-width of the main lobe along u_y (axis 0) or u_z (axis 1), by bisection."""
    lo, hi = 0.0, 0.5
    for _ in range(50):
        m = 0.5 * (lo + hi)
        v = psf(m, 0.0) if axis == 0 else psf(0.0, m)
        lo, hi = (m, hi) if v >= 0.5 else (lo, m)
    return 0.5 * (lo + hi)


# ------------------------------------------------------------------ sampling strategies, all as (u_y, u_z) [M, 2]
def u_of(az, el):
    az, el = np.radians(az), np.radians(el)
    return np.stack([np.sin(az) * np.cos(el), np.sin(el)], -1)


def to_laeap(U):
    ux = np.sqrt(np.clip(1 - U[:, 0] ** 2 - U[:, 1] ** 2, 0, 1))
    az = np.degrees(np.arctan2(U[:, 0], ux))
    el = np.degrees(np.arcsin(np.clip(U[:, 1], -1, 1)))
    return laeap.laeap_xy(az, el)


def azel(delta):
    a = np.arange(-90, 90 + 1e-9, delta)
    A, E = np.meshgrid(a, a)
    return u_of(A.ravel(), E.ravel())


def equal_area(m):
    """m directions on the frontal hemisphere with equal solid angle each: a Fibonacci spiral, uniform in
    u_x = cos(zeta) (Archimedes), golden angle around the axis."""
    k = np.arange(m) + 0.5
    ux = 1 - k / m
    w = np.pi * (3 - np.sqrt(5)) * k
    s = np.sqrt(1 - ux ** 2)
    return np.stack([s * np.cos(w), s * np.sin(w)], 1)


def lattice(gy, gz, kind="hex", pull=0.6):
    """Square or (elongated) hexagonal lattice in (u_y, u_z) with spacings gy, gz, one point at broadside. Points
    just outside the unit disc (within pull lattice spacings) are moved onto the rim, which is a real direction
    (zeta = 90 deg), and near-duplicates on the rim are removed."""
    n = int(2.2 / min(gy, gz)) + 3
    i, j = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1))
    if kind == "square":
        y, z = gy * i, gz * j
    else:
        y, z = gy * (i + 0.5 * (j % 2)), gz * np.sqrt(3) / 2 * j
    U = np.stack([y.ravel(), z.ravel()], 1)
    r = np.hypot(U[:, 0], U[:, 1])
    U, r = U[r <= 1 + pull * np.sqrt(gy * gz)], r[r <= 1 + pull * np.sqrt(gy * gz)]
    inside = r <= 1
    rim = U[~inside] / r[~inside, None]
    keep = list(U[inside])
    s = np.array([gy, gz])
    for p in rim[np.argsort(np.arctan2(rim[:, 1], rim[:, 0]))]:
        q = np.array(keep)
        if np.min(np.linalg.norm((q - p) / s, axis=1)) > 0.5:
            keep.append(p)
    return np.array(keep)


class Coverage:
    """Worst-case coverage C_min (dB) of a set of look directions over the frontal hemisphere, for a PSF that is
    shift-invariant in (u_y, u_z)."""

    def __init__(self, psf, hy, hz, n=201):
        self.psf, self.s = psf, np.array([hy, hz])
        UY, UZ = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
        k = UY ** 2 + UZ ** 2 <= 1
        t = np.linspace(0, 2 * np.pi, 721)[:-1]
        self.E = np.vstack([np.stack([UY[k], UZ[k]], 1), np.stack([np.cos(t), np.sin(t)], 1)])

    def field(self, U, E=None, k=12):
        E = self.E if E is None else E
        _, idx = cKDTree(U / self.s).query(E / self.s, k=min(k, len(U)))
        idx = idx.reshape(len(E), -1)
        d = E[:, None, :] - U[idx]
        return self.psf(d[..., 0], d[..., 1]).max(1)

    def worst(self, U):
        return 10 * np.log10(max(self.field(U).min(), 1e-12))


def sweep(cov, gen, params):
    """Evaluate C_min for every parameter, return the list of (M, C_min, U) sorted by M."""
    out = []
    for p in params:
        U = gen(p)
        out.append((len(U), cov.worst(U), U))
    return sorted(out, key=lambda t: t[0])


def smallest(res, level=-3.0):
    ok = [r for r in res if r[1] >= level]
    return min(ok, key=lambda t: t[0]) if ok else None


def envelope(res):
    """Best C_min reachable with at most M directions, against M."""
    m = np.array([r[0] for r in res]); c = np.array([r[1] for r in res])
    return m, np.maximum.accumulate(c)


def strategies(cov, hy, hz, sizes):
    """Sweep the three strategies (and the square lattice) around the expected -3 dB density."""
    a = hz / hy
    g0 = np.sqrt(3) * hy                                   # hexagonal covering spacing of a circle of radius hy
    res = {
        "hex": sweep(cov, lambda g: lattice(g, g * a), np.linspace(0.5 * g0, 1.8 * g0, sizes[0])),
        "square": sweep(cov, lambda g: lattice(g, g * a, "square"), np.linspace(0.45 * g0, 1.5 * g0, sizes[0])),
        "ea": sweep(cov, equal_area, np.unique(np.geomspace(sizes[1], sizes[2], 2 * sizes[3]).astype(int))),
        "azel": sweep(cov, azel, np.geomspace(np.degrees(0.3 * hy), np.degrees(2.5 * hy), 2 * sizes[3])),
    }
    return res


def tri(ax, x, y, filled=True, size=7):
    ax.plot([x], [y], marker="v", ms=size, color=INK, mfc=INK if filled else "white", mec=INK, ls="none",
            clip_on=False, zorder=6)


def blank_disc(ax):
    laeap.graticule(ax, lines=GREY)
    ax.text(-1.25, 0.06, "L", ha="left", va="bottom", fontsize=7, color=GREY, fontweight="bold")
    ax.text(1.25, 0.06, "R", ha="right", va="bottom", fontsize=7, color=GREY, fontweight="bold")


def disc_contour(ax, psf, u0, color, lw=0.7, n=181, level=0.5):
    """Draw the -3 dB contour of the beam steered to u0 on a LAEAP disc."""
    X, Y, u, inside = laeap.laeap_grid(n)
    v = psf(u[..., 1] - u0[0], u[..., 2] - u0[1])
    v = np.where(inside, v, 0.0)
    ax.contour(X, Y, v, [level], colors=[color], linewidths=lw)


# ------------------------------------------------------------------ 1. the message, 8 x 8 URA at 40 kHz
def setup_ura():
    psf = ura_psf(8, 8, LAM0 / 2, F0)
    h = half_width(psf, 0)
    return psf, h, Coverage(psf, h, h)


def fig_message(psf, h, cov, res):
    num("nUra", 8); num("hUra", h, "{:.3f}"); num("wUraDeg", 2 * np.degrees(np.arcsin(h)), "{:.1f}")
    best = {k: smallest(v) for k, v in res.items()}
    for k, tag in (("hex", "Hex"), ("square", "Sq"), ("ea", "Ea"), ("azel", "Azel")):
        num(f"m{tag}", best[k][0])
    num("ratioAzelHex", best["azel"][0] / best["hex"][0], "{:.1f}")
    num("ratioEaHex", best["ea"][0] / best["hex"][0], "{:.1f}")
    nrow = int(round(np.sqrt(best["azel"][0])))
    num("deltaAzel", 180 / (nrow - 1), "{:.1f}")
    num("hexTheory", np.pi / (1.5 * np.sqrt(3) * h ** 2))
    num("sqTheory", np.pi / (2 * h ** 2))
    num("eaTheory", 2 * np.pi / (1.5 * np.sqrt(3) * h ** 2))

    fig = plt.figure(figsize=(9.2, 5.7))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.82], hspace=0.26, wspace=0.08)
    rows = (("azel", GREY, "a) Regular in $\\theta$ and $\\varphi$"), ("ea", TEAL, "b) Equal Area"),
            ("hex", MAGENTA, "c) Hexagonal in $(u_y, u_z)$"))
    for c, (k, col, title) in enumerate(rows):
        a = fig.add_subplot(gs[0, c])
        blank_disc(a)
        x, y = to_laeap(best[k][2])
        a.plot(x, y, "o", color=col, ms=1.8 if k != "hex" else 2.4, zorder=4)   # small: print_lines scales them
        a.set_title(f"{title}\n$M$ = {best[k][0]}", loc="left", fontsize=10)
    b = fig.add_subplot(gs[1, :])
    for k, col, lab in (("hex", MAGENTA, "hexagonal in $(u_y, u_z)$"), ("ea", TEAL, "equal area"),
                        ("azel", GREY, r"regular in $\theta$ and $\varphi$")):
        m, cm = envelope(res[k])
        b.semilogx(m, cm, color=col, lw=1.5 if k == "hex" else 1.3, label=lab, drawstyle="steps-post")
        b.plot([best[k][0]], [best[k][1]], "o", color=col, ms=5, zorder=4)
    b.axhline(-3, color=INK, lw=0.7, ls=":")
    b.set_xlim(30, 1500); b.set_ylim(-12, 0)
    b.set_xlabel("Number of look directions $M$"); b.set_ylabel(r"Worst coverage $C_{\min}$ (dB)")
    b.set_title("d) Worst Coverage Against the Number of Look Directions", loc="left", fontsize=10)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, **LEG)
    print_lines(fig).savefig(FIG / "message.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 2. one line, one frequency
def fig_ula():
    n, d = 16, LAM0 / 2
    th = np.linspace(-90, 90, 3601)
    u = np.sin(np.radians(th))
    # -3 dB half width in u
    lo, hi = 0.0, 0.3
    for _ in range(50):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if dirichlet2(n, d, F0, m) >= 0.5 else (lo, m)
    h = 0.5 * (lo + hi)
    # uniform in u: spacing 2h, symmetric about broadside, ends at +-1
    mu = int(np.ceil(1 / h)) + 1
    U0 = np.linspace(-1, 1, mu if mu % 2 else mu + 1)
    # uniform in theta: spacing set by broadside, 2 asin(h)
    dth = 2 * np.degrees(np.arcsin(h))
    mt = int(np.ceil(180 / dth)) + 1
    T0 = np.linspace(-90, 90, mt if mt % 2 else mt + 1)
    cu = np.max([dirichlet2(n, d, F0, u - x) for x in U0], 0)
    ct = np.max([dirichlet2(n, d, F0, u - np.sin(np.radians(x))) for x in T0], 0)
    num("nUla", n); num("mUlaU", len(U0)); num("mUlaTh", len(T0)); num("dthUla", dth, "{:.1f}")
    num("hUla", h, "{:.3f}"); num("ratioUla", len(T0) / len(U0), "{:.2f}")
    num("cminUlaU", db(cu.min()), "{:.1f}"); num("cminUlaTh", db(ct.min()), "{:.1f}")
    # beams within the main lobe at 80 deg for the theta grid
    w80 = 2 * h / np.cos(np.radians(80))                   # -3 dB width in theta at 80 deg, in rad (first order)
    num("beamsSeventy", 2 * h / np.cos(np.radians(70)) / np.radians(dth), "{:.0f}")
    del w80

    fig, ax = plt.subplots(2, 1, figsize=(9.2, 4.6), sharex=True)
    for a, cen, cv, col, title in ((ax[0], T0, ct, GREY, r"a) Uniform in Azimuth, $M$ = %d" % len(T0)),
                                   (ax[1], np.degrees(np.arcsin(U0)), cu, MAGENTA,
                                    r"b) Uniform in $u_y = \sin\theta$, $M$ = %d" % len(U0))):
        for x in cen:
            a.plot(th, db(dirichlet2(n, d, F0, u - np.sin(np.radians(x))), -20), color=LIGHT, lw=0.6)
        a.plot(th, db(cv, -20), color=col, lw=1.5)
        a.plot(cen, np.zeros_like(cen) + 0.9, "|", color=col, ms=6, mew=1.0, clip_on=False)
        a.axhline(-3, color=INK, lw=0.6, ls=":")
        a.set_ylim(-12, 1.5); a.set_yticks([0, -3, -6, -9, -12])
        a.set_ylabel("Coverage (dB)")
        a.set_title(title, loc="left", fontsize=10)
    ax[1].set_xlim(-90, 90); ax[1].set_xticks([-90, -60, -30, 0, 30, 60, 90])
    ax[1].set_xlabel(r"Azimuth $\theta$ ($^\circ$)")
    fig.tight_layout(h_pad=0.6)
    h_ = [Line2D([], [], color=LIGHT, lw=0.8), Line2D([], [], color=MAGENTA, lw=1.5),
          Line2D([], [], color=GREY, lw=1.5), Line2D([], [], color=INK, lw=0.6, ls=":")]
    fig.legend(h_, ["the beam of one look direction", r"coverage $C(\theta)$, uniform in $u_y$",
                    r"coverage $C(\theta)$, uniform in $\theta$", "$-3$ dB"],
               loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, **LEG)
    print_lines(fig).savefig(FIG / "ula.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 3. covering the disc
def fig_lattice(psf, h, res):
    sq, hx = smallest(res["square"]), smallest(res["hex"])
    num("hexCoverSave", 100 * (1 - 2 / (1.5 * np.sqrt(3))), "{:.0f}")
    num("hexSave", 100 * (1 - hx[0] / sq[0]), "{:.0f}")
    # rectangular aperture 12 x 6
    pr = ura_psf(12, 6, LAM0 / 2, F0)
    hy, hz = half_width(pr, 0), half_width(pr, 1)
    cr = Coverage(pr, hy, hz)
    rr = sweep(cr, lambda g: lattice(g, g * hz / hy), np.linspace(0.6, 1.15, 45) * np.sqrt(3) * hy)
    ri = sweep(cr, lambda g: lattice(g, g), np.linspace(0.6, 1.15, 45) * np.sqrt(3) * hy)
    be, bi = smallest(rr), smallest(ri)
    num("hyRect", hy, "{:.3f}"); num("hzRect", hz, "{:.3f}"); num("aspRect", hz / hy, "{:.2f}")
    num("mRectEl", be[0]); num("mRectIso", bi[0]); num("rectSave", 100 * (1 - be[0] / bi[0]))

    fig, ax = plt.subplots(1, 3, figsize=(9.2, 3.5))
    g = np.linspace(-0.3, 0.3, 121)
    GY, GZ = np.meshgrid(g, g)
    for a, (M, cm, U), P, col, title in ((ax[0], sq, psf, TEAL, "a) Square, 8 x 8 URA"),
                                         (ax[1], hx, psf, MAGENTA, "b) Hexagonal, 8 x 8 URA"),
                                         (ax[2], be, pr, MAGENTA, "c) Elongated, 12 x 6 URA")):
        V = P(GY, GZ)
        for p in U:
            a.contour(GY + p[0], GZ + p[1], V, [0.5], colors=[col], linewidths=0.5)
        a.plot(U[:, 0], U[:, 1], ".", color=col, ms=2.5)
        t = np.linspace(0, 2 * np.pi, 300)
        a.plot(np.cos(t), np.sin(t), color=INK, lw=0.9)
        a.set_aspect("equal"); a.set_xlim(1.08, -1.08); a.set_ylim(-1.08, 1.08)
        a.set_xticks([1, 0, -1]); a.set_yticks([-1, 0, 1])
        a.set_xlabel("$u_y$")
        a.set_title(f"{title}\n$M$ = {M}", loc="left", fontsize=10)
    ax[0].set_ylabel("$u_z$")
    fig.tight_layout(w_pad=0.8)
    print_lines(fig).savefig(FIG / "lattice.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 4. two grids on one LAEAP disc
def fig_laeap(psf, h, res):
    hx = smallest(res["hex"])
    M = hx[0]
    U = hx[2]
    ea = equal_area(M)
    zeta = np.degrees(np.arcsin(np.clip(np.hypot(U[:, 0], U[:, 1]), 0, 1)))
    num("fracBeamsSixty", 100 * np.mean(zeta > 60)); num("fracSkySixty", 100 * np.cos(np.radians(60)))
    num("fracBeamsSixtyTheory", 100 * (1 - np.sin(np.radians(60)) ** 2))

    fig = plt.figure(figsize=(9.2, 4.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15], wspace=0.18)
    a = fig.add_subplot(gs[0])
    blank_disc(a)
    xe, ye = to_laeap(ea)
    a.plot(xe, ye, "o", color=TEAL, ms=2.4, mfc="none", mew=0.7, zorder=3)
    x, y = to_laeap(U)
    a.plot(x, y, "o", color=MAGENTA, ms=2.6, zorder=4)
    for z0 in (0, 30, 50, 65, 80):
        for w0 in (0, 120, 240) if z0 else (0,):
            u0 = np.sin(np.radians(z0)) * np.array([np.cos(np.radians(w0 + 15)), np.sin(np.radians(w0 + 15))])
            disc_contour(a, psf, u0, INK, lw=0.6)
    a.set_title(f"a) Hexagonal and Equal-Area Grids, $M$ = {M}", loc="left", fontsize=10)
    a.set_anchor("N")                       # title level with the title of panel b

    b = fig.add_subplot(gs[1])
    z = np.linspace(0, 85, 300)
    cz = np.cos(np.radians(z))
    best = {k: smallest(v) for k, v in res.items()}
    nrow = int(round(np.sqrt(best["azel"][0])))
    dl = np.radians(180 / (nrow - 1))
    A = np.pi * h ** 2                                     # area of the -3 dB spot in (u_y, u_z)
    b.semilogy(z, np.full_like(z, best["hex"][0] / np.pi * A), color=MAGENTA, lw=1.6,
               label="hexagonal in $(u_y, u_z)$")
    b.semilogy(z, best["ea"][0] / (2 * np.pi) * A / cz, color=TEAL, lw=1.4, label="equal area")
    b.semilogy(z, A / dl ** 2 / cz, color=GREY, lw=1.3, label=r"regular in $\theta$, $\varphi$: horizontal")
    b.semilogy(z, A / dl ** 2 / cz ** 2, color=GREY, lw=1.3, ls="--", label=r"regular in $\theta$, $\varphi$: vertical")
    b.set_xlim(0, 85); b.set_ylim(0.5, 300); b.set_xticks([0, 15, 30, 45, 60, 75, 85])
    b.set_xlabel(r"Off-axis angle $\zeta$ ($^\circ$)"); b.set_ylabel("Look directions per main lobe")
    b.set_title("b) Look Directions in One Main Lobe", loc="left", fontsize=10)
    b.legend(loc="upper left", **LEG)        # the empty upper left of the panel
    num("perLobeHex", best["hex"][0] / np.pi * A, "{:.1f}")
    num("perLobeEaEighty", best["ea"][0] / (2 * np.pi) * A / np.cos(np.radians(80)), "{:.0f}")
    num("perLobeAzelEighty", A / dl ** 2 / np.cos(np.radians(80)) ** 2, "{:.0f}")
    print_lines(fig).savefig(FIG / "laeap.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# ------------------------------------------------------------------ 6. the eRTIS and its call
def fig_ertis():
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    m = m - m.mean(0)
    num("nCoarrayErtis", len(m) * (len(m) - 1) + 1)
    num("nErtis", len(m)); num("apW", np.ptp(m[:, 0]) * 1e3); num("apH", np.ptp(m[:, 1]) * 1e3)
    freqs = np.linspace(F_LO, F_HI, 31)
    psf, g, P = grid_psf(m, freqs, half=0.45, n=181)
    hy, hz = half_width(psf, 0), half_width(psf, 1)
    num("hyErtis", hy, "{:.3f}"); num("hzErtis", hz, "{:.3f}"); num("aspErtis", hz / hy, "{:.2f}")
    num("wAzErtis", 2 * np.degrees(np.arcsin(hy)), "{:.1f}"); num("wElErtis", 2 * np.degrees(np.arcsin(hz)), "{:.1f}")
    # the lowest frequency alone, for the text
    p20, _, _ = grid_psf(m, [F_LO], half=0.45, n=121)
    num("hyErtisLo", half_width(p20, 0), "{:.3f}")
    # the same lattice for the call-weighted PSF of 6.3 (Fable review, Part 4: how the counts of 11.2, 12.3 and
    # this chapter relate)
    pcw, _, _ = grid_psf(m, freqs, half=0.45, n=181, weights=call_weights(freqs))
    hyc, hzc = half_width(pcw, 0), half_width(pcw, 1)
    num("wAzErtisCall", 2 * np.degrees(np.arcsin(hyc)), "{:.1f}"); num("wElErtisCall", 2 * np.degrees(np.arcsin(hzc)), "{:.1f}")
    covc = Coverage(pcw, hyc, hzc, n=181)
    g0c = np.sqrt(3) * hyc
    bc = smallest(sweep(covc, lambda gg: lattice(gg, gg * hzc / hyc), np.linspace(0.5 * g0c, 1.8 * g0c, 60)))
    num("mErtisHexCall", bc[0] if bc else 0)
    cov = Coverage(psf, hy, hz, n=181)
    res = strategies(cov, hy, hz, (60, 120, 4000, 40))
    res["hexIso"] = sweep(cov, lambda gg: lattice(gg, gg), np.linspace(0.6, 1.8, 50) * np.sqrt(3) * hy)
    best = {k: smallest(v) for k, v in res.items()}
    for k, tag in (("hex", "Hex"), ("ea", "Ea"), ("azel", "Azel"), ("hexIso", "HexIso")):
        num(f"mErtis{tag}", best[k][0] if best[k] else 0)
    num("ratioErtisEa", best["ea"][0] / best["hex"][0], "{:.1f}")
    num("ratioErtisAzel", best["azel"][0] / best["hex"][0], "{:.1f}")
    nrow = int(round(np.sqrt(best["azel"][0])))
    num("deltaErtis", 180 / (nrow - 1), "{:.1f}")
    # cost of delay-and-sum per image: N additions per sample and direction (10.1), 16,384 samples per microphone
    ns = 16384
    num("costSamples", thousands(ns))
    for k, tag in (("hex", "Hex"), ("ea", "Ea"), ("azel", "Azel")):
        num(f"cost{tag}", len(m) * best[k][0] * ns / 1e6)
    num("mOneDeg", thousands(181 ** 2)); num("costOneDeg", thousands(len(m) * 181 ** 2 * ns / 1e9))

    fig = plt.figure(figsize=(9.2, 6.3))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.85], hspace=0.32, wspace=0.55)
    a = fig.add_subplot(gs[0, 0])
    a.plot(m[:, 0] * 1e3, m[:, 1] * 1e3, "o", color=MAGENTA, ms=3.5)
    a.set_aspect("equal"); a.set_xlim(40, -40); a.set_ylim(-40, 40)
    a.set_xlabel("$p_y$ (mm)"); a.set_ylabel("$p_z$ (mm)")
    a.set_title("a) Array Layout", loc="left", fontsize=10)
    b = fig.add_subplot(gs[0, 1])
    im = b.imshow(db(P.T, -20), extent=[g[0], g[-1], g[0], g[-1]], origin="lower", cmap=CMAP, vmin=-20, vmax=0,
                  rasterized=True)
    b.contour(g, g, P.T, [0.5], colors="w", linewidths=0.9)
    b.grid(False); b.set_xlim(0.45, -0.45); b.set_ylim(-0.45, 0.45)
    b.set_xlabel(r"$u_y - u_{0,y}$"); b.set_ylabel(r"$u_z - u_{0,z}$")
    b.set_title("b) Flat-Band PSF", loc="left", fontsize=10)
    cb = fig.colorbar(im, ax=b, fraction=0.046, pad=0.03); cb.set_label("PSF (dB)")
    c = fig.add_subplot(gs[0, 2])
    blank_disc(c)
    U = best["hex"][2]
    x, y = to_laeap(U)
    c.plot(x, y, "o", color=MAGENTA, ms=1.5, zorder=4)
    for z0 in (0, 45, 70):
        for w0 in ((0, 90, 180, 270) if z0 else (0,)):
            u0 = np.sin(np.radians(z0)) * np.array([np.cos(np.radians(w0 + 20)), np.sin(np.radians(w0 + 20))])
            disc_contour(c, psf, u0, INK, lw=0.6)
    c.set_title(f"c) Elongated Lattice, $M$ = {best['hex'][0]}", loc="left", fontsize=10)
    d = fig.add_subplot(gs[1, :])
    for k, col, lab in (("hex", MAGENTA, "elongated hexagonal in $(u_y, u_z)$"),
                        ("hexIso", AMBER, "hexagonal in $(u_y, u_z)$, not elongated"),
                        ("ea", TEAL, "equal area"), ("azel", GREY, r"regular in $\theta$ and $\varphi$")):
        mm, cm = envelope(res[k])
        d.semilogx(mm, cm, color=col, lw=1.5 if k == "hex" else 1.3, label=lab, drawstyle="steps-post")
        if best[k]:
            d.plot([best[k][0]], [best[k][1]], "o", color=col, ms=5, zorder=4)
    d.axhline(-3, color=INK, lw=0.7, ls=":")
    d.set_xlim(100, 5000); d.set_ylim(-12, 0)
    d.set_xlabel("Number of look directions $M$"); d.set_ylabel(r"Worst coverage $C_{\min}$ (dB)")
    d.set_title("d) Worst Coverage Against the Number of Look Directions", loc="left", fontsize=10)
    d.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, **LEG)
    print_lines(fig).savefig(FIG / "ertis.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 5b. the metric of the 2017 study, redrawn
def poisson_disc_u(r_min, rng, tries=40000):
    """Dart throwing in the direction-cosine disc: points uniform in (u_y, u_z), at least r_min apart, so that
    their density on the sphere falls towards the rim as cos(zeta), as the PSF asks."""
    pts = []
    tree_pts = np.empty((0, 2))
    miss = 0
    while miss < tries:
        p = rng.uniform(-1, 1, 2)
        if p @ p > 1:
            continue
        if len(pts) and np.min(np.hypot(*(tree_pts - p).T)) < r_min:
            miss += 1
            continue
        pts.append(p)
        tree_pts = np.array(pts)
        miss = 0
    return tree_pts


def fig_metric2017():
    """The summed-PSF metric of the 2017 study (Steckel, unpublished), recomputed in the book style from the
    microphone positions of the sparse array of 2013 (data/sonar2013_mics.mat, copied from the MATLAB code of that
    study) and its method: the amplitude PSF summed over 20 to 80 kHz in steps of 10 kHz, each steered PSF
    normalized to a peak of one, summed over all look directions. Three samplings as in the study: a 5 deg grid in
    azimuth and elevation, 1000 equal-area directions, and Poisson-disc directions with a density that follows the
    PSF (here: uniform in direction cosines)."""
    mc = scipy.io.loadmat(HERE / "data" / "sonar2013_mics.mat")["mic_coordinates"][:, :2]
    mc = mc - mc.mean(0)
    pos = np.column_stack([-mc[:, 1], mc[:, 0]])          # (p_y, p_z) from the axes of the 2017 code
    freqs = np.arange(20e3, 80e3 + 1, 10e3)
    X, Y, u, inside = laeap.laeap_grid(121)
    E = u[inside][:, 1:]                                  # evaluation directions (u_y, u_z)
    a5 = np.arange(-90, 90.01, 5.0)
    A5, E5 = np.meshgrid(a5, a5)
    sets = {"grid": u_of(A5.ravel(), E5.ravel()),
            "ea": equal_area(1000),
            "pd": poisson_disc_u(0.085, np.random.default_rng(2017))}
    maps = {}
    for key, U in sets.items():
        acc = np.zeros(len(E))
        for s0 in range(0, len(U), 64):
            U0 = U[s0:s0 + 64]
            P = np.zeros((len(U0), len(E)))
            for f in freqs:
                k = 2 * np.pi * f / C
                ph_e = np.exp(1j * k * (E @ pos.T))       # [E, N]
                ph_0 = np.exp(1j * k * (U0 @ pos.T))      # [M, N]
                P += np.abs(np.conj(ph_0) @ ph_e.T) / len(pos)
            mn = P.min(1, keepdims=True)
            P = (P - mn) / (P.max(1, keepdims=True) - mn)     # normLin of the 2017 code: floor 0, peak 1
            # main lobes only (the -3 dB mask of the 2017 code), so that the sum counts the beams covering a direction
            acc += (P * (P >= 10 ** (-3 / 20))).sum(0)
        maps[key] = acc
        num(f"metric{key.capitalize()}N", len(U))
        num(f"metric{key.capitalize()}Max", acc.max(), "{:.0f}")
        num(f"metric{key.capitalize()}Center", np.median(acc[np.hypot(E[:, 0], E[:, 1]) < 0.3]), "{:.0f}")
    vmax = 8.0                                            # shared scale, the poles of the grid are clipped
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.06], hspace=0.22, wspace=0.08)
    titles = {"grid": "Grid, $5^\\circ$", "ea": "Equal Area", "pd": "Poisson Disc"}
    for k, key in enumerate(("grid", "ea", "pd")):
        a = fig.add_subplot(gs[0, k])
        img = np.full(X.shape, np.nan)
        img[inside] = maps[key]
        im = a.pcolormesh(X, Y, img, cmap=CMAP, vmin=0, vmax=vmax, shading="auto", rasterized=True)
        laeap.graticule(a, lines="w")
        a.set_title(f"{'abc'[k]}) {titles[key]}", loc="left", fontsize=10)
        b = fig.add_subplot(gs[1, k])
        blank_disc(b)
        x, y = to_laeap(sets[key])
        b.plot(x, y, "o", color=MAGENTA, ms=1.2)
        b.set_title(f"{'def'[k]}) {len(sets[key])} Directions", loc="left", fontsize=10)
    cax = fig.add_subplot(gs[0, 3])
    cb = fig.colorbar(im, cax=cax, extend="max")
    cb.set_label("Sum of the main lobes")
    num("metricClip", vmax)
    print_lines(fig).savefig(FIG / "metric2017.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 7. what sampling cannot fix
def fig_confusion(psf, h):
    n, dd = 16, LAM0 / 2
    fig = plt.figure(figsize=(9.2, 3.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 0.9, 1.25], wspace=0.35)
    a = fig.add_subplot(gs[0])
    blank_disc(a)
    X, Y, u, inside = laeap.laeap_grid(241)
    for th0, col in ((0, MAGENTA), (30, TEAL), (60, AMBER)):
        v = np.where(inside, dirichlet2(n, dd, F0, u[..., 1] - np.sin(np.radians(th0))), 0)
        a.contourf(X, Y, v, [0.5, 1.01], colors=[col], alpha=0.55)
        x, y = laeap.laeap_xy(np.array([th0]), np.array([0.0]))
        a.plot(x, y, "+", color=INK, ms=7, mew=1.2)
    a.set_title("a) Cones of a Line Array", loc="left", fontsize=10)
    a.set_anchor("N")                       # titles of a and b level with the title of c

    b = fig.add_subplot(gs[1])
    b.plot([0, 0], [-1.0, 1.0], color=INK, lw=3, solid_capstyle="butt")          # the array, edge on
    el = np.radians(35)
    for sgn, filled in ((1, True), (-1, False)):
        b.annotate("", xy=(sgn * 1.0 * np.cos(el), np.sin(el)), xytext=(0, 0),
                   arrowprops=dict(arrowstyle="-", color=INK, lw=1.0, ls="-" if filled else "--"))
        tri(b, sgn * 1.05 * np.cos(el), 1.05 * np.sin(el), filled=filled)
    b.plot([0.0, 0.0], [np.sin(el), np.sin(el)], color=GREY)
    b.plot([-np.cos(el), np.cos(el)], [np.sin(el), np.sin(el)], color=GREY, lw=0.6, ls=":")
    b.annotate("", xy=(0.55, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.4))
    b.annotate("", xy=(0, 0.55), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.4))
    b.plot([0], [0], "o", color=INK, ms=4)
    b.text(0.58, -0.06, "$x$", color=MAGENTA, va="top"); b.text(-0.12, 0.5, "$z$", color=GREY, ha="right")
    b.text(0.0, np.sin(el) + 0.42, "same $u_y$, $u_z$", ha="center", fontsize=8)
    b.text(0.62, -0.55, "front", ha="center", fontsize=8); b.text(-0.62, -0.55, "back", ha="center", fontsize=8)
    b.set_xlim(-1.25, 1.25); b.set_ylim(-1.1, 1.25); b.set_aspect("equal")
    b.set_xticks([]); b.set_yticks([]); b.grid(False)
    for s in b.spines.values():
        s.set_visible(False)
    b.set_title("b) Front and Back", loc="left", fontsize=10)
    b.set_anchor("N")

    c = fig.add_subplot(gs[2])
    z = np.linspace(0, 89.5, 600)
    s = np.sin(np.radians(z))
    wr = np.degrees(np.arcsin(np.minimum(1, s + h)) - np.arcsin(np.clip(s - h, -1, 1)))
    wt = np.full_like(z, 2 * np.degrees(np.arcsin(h)))
    zc = np.degrees(np.arcsin(1 - h))
    num("zetaRim", zc, "{:.0f}"); num("wRadRim", np.degrees(np.pi / 2 - np.arcsin(1 - h)), "{:.0f}")
    num("solidRim", 100 * np.cos(np.radians(zc)), "{:.0f}")
    c.plot(z, wr, color=MAGENTA, lw=1.5, label="radial")
    c.plot(z, wt, color=TEAL, lw=1.4, label="tangential")
    c.axvspan(zc, 90, color="#eef0f2", lw=0, zorder=0)
    c.text((zc + 90) / 2, 5, "main lobe\nreaches\nthe rim", ha="center", fontsize=7, color=INK)
    c.set_xlim(0, 90); c.set_ylim(0, 60); c.set_xticks([0, 30, 60, 90])
    c.set_xlabel(r"Off-axis angle $\zeta_0$ ($^\circ$)"); c.set_ylabel(r"$-3$ dB width ($^\circ$)")
    c.set_title("c) Main-Lobe Width Near the Rim", loc="left", fontsize=10)
    c.legend(loc="upper left", **LEG)
    print_lines(fig).savefig(FIG / "confusion.pdf")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    num("fZero", F0 / 1e3); num("lamZero", LAM0 * 1e3, "{:.2f}")
    psf, h, cov = setup_ura()
    res = strategies(cov, h, h, (70, 40, 800, 40))
    fig_message(psf, h, cov, res)
    fig_ula()
    fig_lattice(psf, h, res)
    fig_laeap(psf, h, res)
    fig_confusion(psf, h)
    fig_ertis()
    fig_metric2017()
    # Nyquist lattice of the power image of the 8 x 8 URA (exercise 3): spacing lambda / (2 D_ext) in u
    gn = LAM0 / (2 * 7 * LAM0 / 2)
    num("gNyq", gn, "{:.3f}"); num("mNyq", len(lattice(gn, gn, "square")))
    lines =[f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in NUM.items()]
    (FIG / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(NUM)} numbers")
    for k, v in NUM.items():
        print(k, v)


if __name__ == "__main__":
    main()
