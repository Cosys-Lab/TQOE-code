"""Figures and numbers for book note 16.2, "Bats Use Acoustic Mirrors". Writes figures/*.pdf and figures/numbers.tex.

Built up from simple to complex:
  1. message.pdf: a leaf with an insect, seen from 30 cm at every angle of incidence, in one narrow band (87 to
     107 kHz, one of the bands of Geipel et al. 2019): the leaf echo leaves, the insect echo stays,
  2. leafrange.pdf: the empty leaf at three ranges, and the angle at which the mirror patch leaves the leaf,
  3. mirror.pdf: the insect and its mirror image, four paths, the mirror gain against the angle of incidence,
  4. stack.pdf: the echo against range and angle over the band of M. microtis (63 to 141 kHz), the time-domain view
     of Geipel et al. 2019, Fig. 3D-E, remade by simulation,
  5. bats.pdf: what the bats did, from the flight-path data of Geipel et al. 2019 (data/geipel2019_flightpaths.npz,
     extracted by code/extract_geipel_data.py),
  6. water.pdf: a trawling bat over water, the same mirror gain at grazing incidence,
  7. ertis.pdf: the eRTIS (32 microphones, 20 to 80 kHz) looking at a small ball in front of a smooth panel,
     delay-and-sum energyscapes with the panel facing the sensor and turned by 50 degrees.

Physics: scalar waves, rigid surfaces (reflection coefficient 1), single scattering in the physical-optics (Kirchhoff)
approximation for the leaf and the panel, as in 3.1. The insect is a rigid sphere (exact modal solution, as in 3.2)
whose echo also travels over the leaf as a mirror (image source), which gives the four paths of section 4.
Amplitudes are relative to the call at 1 m from the emitter, as in Note 2 and 3.1. Emitter and receiver are
omnidirectional unless stated: the beam of the bat is left out.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch, Polygon
from scipy.special import spherical_jn, spherical_yn

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401
from frames import scene_axes, triad_top  # noqa: E402

FIG = HERE / "figures"
DATA = HERE / "data"
C = 343.0
INK = "#252D32"
LIGHT = "#c8ccd2"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
NUM = {}

# the leaf and the insect (Geipel et al. 2019: artificial leaf 21 x 11.6 cm, measured from 30 cm, dragonfly
# protruding 2 cm from the leaf). The insect is modeled as a rigid sphere, its center 1 cm above the leaf.
LEAF_B = 0.21        # length of the leaf, in the plane of incidence (m)
LEAF_H = 0.116       # width of the leaf (m)
PREY_A = 3e-3        # radius of the sphere that stands in for the insect (m)
PREY_H = 0.01        # height of its center above the leaf (m)
R0 = 0.30            # range from the bat to the insect (m)
NB = (87e3, 107e3)   # one narrow band of Geipel et al. 2019
BAT = (63e3, 141e3)  # -12 dB band of M. microtis approach calls (Geipel 2017, via 11.1)
DX = 1e-3            # facet size on the leaf (m)


def num(name, value, fmt="{:.0f}"):
    txt = fmt.format(value) if not isinstance(value, str) else value
    if txt.startswith("-"):
        txt = r"\ensuremath{-}" + txt[1:]       # a real minus sign, in text and in math
    if txt in ("\ensuremath{-}0", "\ensuremath{-}0.0"):
        txt = txt.replace("\ensuremath{-}", "")
    NUM[name] = txt


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-30))


def pdb(p):
    return 10 * np.log10(np.maximum(p, 1e-30))


# ------------------------------------------------------------------ rigid sphere (copied from 3.2)
def sphere_F(xi):
    """Complex backscatter form function of a rigid sphere (|F| -> 1 in the geometric limit), exp(-j w t) convention.
    Copied from Book 3.2, code/make_figures.py."""
    xi = np.atleast_1d(np.asarray(xi, float))
    S = np.zeros(xi.shape, complex)
    for n in range(int(np.max(xi) + 4 * np.max(xi) ** (1 / 3) + 12)):
        jp = spherical_jn(n, xi, derivative=True)
        hp = jp + 1j * spherical_yn(n, xi, derivative=True)
        with np.errstate(all="ignore"):
            term = (2 * n + 1) * (-1) ** n * jp / hp
        S += np.where(np.isfinite(term), term, 0)
    return (2j / xi) * S


def sigma_prey(f, a=PREY_A):
    """Echo length sigma_p(f) = a/2 F of the sphere, in the exp(+j w t) convention used here (conjugate)."""
    return a / 2 * np.conj(sphere_F(2 * np.pi * f * a / C))


# ------------------------------------------------------------------ the leaf: an elliptic, flat, rigid plate
def leaf_facets(b=LEAF_B, h=LEAF_H, dx=DX):
    g = np.arange(-b / 2 + dx / 2, b / 2, dx)
    q = np.arange(-h / 2 + dx / 2, h / 2, dx)
    X, Y = np.meshgrid(g, q)
    inside = (X / (b / 2)) ** 2 + (Y / (h / 2)) ** 2 <= 1
    return X[inside], Y[inside]


FACETS = leaf_facets()


def leaf_H(bat, f, facets=FACETS, dx=DX, chunk=40):
    """Echo transfer function of the leaf (in the plane z = 0, normal +z) for a bat at `bat` (3,), physical optics,
    monostatic: (j/lambda) sum cos(chi) exp(-j 2 k R) / R^2 dS, with the exact phase slope over each facet (sinc)."""
    X, Y = facets
    dxv, dyv, dz = X - bat[0], Y - bat[1], -bat[2]
    R = np.sqrt(dxv ** 2 + dyv ** 2 + dz ** 2)
    cosc = bat[2] / R
    sx, sy = dxv / R, dyv / R
    H = np.zeros(len(f), complex)
    for i in range(0, len(f), chunk):
        lm = C / f[i:i + chunk, None]
        k = 2 * np.pi / lm
        ker = (1j / lm) * cosc * dx * dx / R ** 2 * np.exp(-2j * k * R)
        ker = ker * np.sinc(2 * dx * sx / lm) * np.sinc(2 * dx * sy / lm)
        H[i:i + chunk] = ker.sum(1)
    return H


def inside_leaf(p, b=LEAF_B, h=LEAF_H):
    return (p[0] / (b / 2)) ** 2 + (p[1] / (h / 2)) ** 2 <= 1


def prey_H(bat, f, gamma=1.0, a=PREY_A, hp=PREY_H, mirror=True, b=LEAF_B, h=LEAF_H):
    """Echo of the insect (sphere at (0, 0, hp)) with its mirror paths over the leaf: sigma_p (e1 + Gamma e2)^2, where
    e1 is the direct one-way path and e2 the path over the leaf (image source at (0, 0, -hp)), if its bounce point
    lies on the leaf. Returns (H, number of image paths used)."""
    q, qi = np.array([0, 0, hp]), np.array([0, 0, -hp])
    r1, r2 = np.linalg.norm(bat - q), np.linalg.norm(bat - qi)
    k = 2 * np.pi * f / C
    e = np.exp(-1j * k * r1) / r1
    on = False
    if mirror:
        t = bat[2] / (bat[2] + hp)
        on = inside_leaf(bat + t * (qi - bat), b, h)
        if on:
            e = e + gamma * np.exp(-1j * k * r2) / r2
    return sigma_prey(f, a) * e ** 2, on


def bat_at(chi_deg, r=R0, hp=PREY_H):
    c = np.radians(chi_deg)
    return np.array([r * np.sin(c), 0.0, hp + r * np.cos(c)])


def band_level(H, f):
    return pdb(np.mean(np.abs(H) ** 2))


def fgrid(band, n=41):
    return np.linspace(band[0], band[1], n)


# ------------------------------------------------------------------ drawing helpers
def bat_marker(ax, x, y, ang, s=0.03, color=INK):
    """A small triangle pointing in direction ang (rad), the 'bat' in a side view."""
    d = np.array([np.cos(ang), np.sin(ang)])
    n = np.array([-d[1], d[0]])
    p0 = np.array([x, y])
    pts = [p0 + d * s * 0.6, p0 - d * s * 0.6 + n * s * 0.45, p0 - d * s * 0.6 - n * s * 0.45]
    ax.add_patch(Polygon(pts, closed=True, color=color, zorder=6))


def arrow(ax, p0, p1, color, lw=1.3, ls="-", head=True):
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>" if head else "-", color=color, lw=lw,
                                                      linestyle=ls, shrinkA=0, shrinkB=0))


def legend_below(fig, handles, labels, ncol, y=0.0):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **LEG)


# ------------------------------------------------------------------ figure 1: the message
CHI = np.arange(0, 88.5, 1.5)


def angle_sweep(r=R0, band=NB, n=41, with_prey=True):
    f = fgrid(band, n)
    Lleaf, Lprey, Lboth, Lfree = [], [], [], []
    for c in CHI:
        bat = bat_at(c, r)
        Hl = leaf_H(bat, f)
        Lleaf.append(band_level(Hl, f))
        if with_prey:
            Hp, _ = prey_H(bat, f)
            Hf, _ = prey_H(bat, f, mirror=False)
            Lprey.append(band_level(Hp, f))
            Lfree.append(band_level(Hf, f))
            Lboth.append(band_level(Hl + Hp, f))
    return tuple(np.array(v) for v in (Lleaf, Lprey, Lboth, Lfree))


def fig_message():
    Lleaf, Lprey, Lboth, Lfree = angle_sweep()
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.4), gridspec_kw=dict(width_ratios=[1.0, 1.35]))
    # a) side view: leaf along the horizontal axis, normal up
    a.plot([-0.105, 0.105], [0, 0], color=INK, lw=3, solid_capstyle="butt")
    a.plot(0, 0.012, "o", color=INK, ms=5, zorder=7)
    for chi, ok in ((0, False), (60, True)):
        c = np.radians(chi)
        pb = np.array([0.24 * np.sin(c), 0.012 + 0.24 * np.cos(c)])
        bat_marker(a, *pb, np.arctan2(-pb[1], -pb[0]), s=0.03)
        if not ok:
            arrow(a, pb + [0.012, -0.03], [0.012, 0.005], GREY)
            arrow(a, [0.026, 0.005], pb + [0.026, -0.03], GREY, ls="--")
            a.text(pb[0] + 0.035, pb[1] - 0.06, "leaf echo\nreturns", fontsize=9, color=GREY)
        else:
            foot = np.array([-0.06, 0.0])
            arrow(a, pb + 0.03 * (foot - pb) / np.linalg.norm(foot - pb), foot, GREY)
            refl = foot + 0.16 * np.array([-np.sin(c), np.cos(c)])
            arrow(a, foot, refl, GREY, ls="--")
            a.text(refl[0] - 0.02, refl[1] + 0.01, "leaf echo\nleaves", fontsize=9, color=GREY, ha="center")
            arrow(a, [0.008, 0.02], pb + 0.03 * (np.array([0, 0.012]) - pb) / np.linalg.norm(pb), MAGENTA, lw=1.6)
            a.text(0.15, 0.04, "insect\necho stays", fontsize=8, color=MAGENTA)
        a.plot([0, 0.25 * np.sin(c)], [0.012, 0.012 + 0.25 * np.cos(c)], ":", color=LIGHT, lw=0.8, zorder=0)
    a.annotate("", xy=(0.0, 0.11), xytext=(0.0, 0.012), arrowprops=dict(arrowstyle="-", color=LIGHT, lw=0.8))
    th = np.radians(np.linspace(0, 60, 30))
    a.plot(0.07 * np.sin(th), 0.012 + 0.07 * np.cos(th), color=INK, lw=0.8)
    a.text(0.035, 0.09, r"$\vartheta$", fontsize=10)
    a.text(-0.1, -0.025, "leaf", fontsize=8, color=INK)
    a.set_aspect("equal")
    a.set_xlim(-0.2, 0.26)
    a.set_ylim(-0.04, 0.3)
    a.axis("off")
    a.set_title("a) Side View", loc="left", fontsize=10)
    # b) levels
    b.axvspan(42, 78, color="#eeeeee", zorder=0)
    b.text(60, 7, "Bats' Preferred\nRange (Geipel)", fontsize=7.5, ha="center", va="top", color=INK,
           bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=6)
    hb, = b.plot(CHI, Lboth, color=MAGENTA, lw=2.0)
    hp, = b.plot(CHI, Lprey, color=TEAL, lw=1.3, ls="--")
    hl, = b.plot(CHI, Lleaf, color=GREY, lw=1.6)
    b.set_xlim(0, 88)
    b.set_ylim(-75, 10)
    b.set_xlabel(r"Angle of incidence $\vartheta$ ($^\circ$)")
    b.set_ylabel("Echo level (dB re 1 m)")
    b.set_title("b) Echo Level Against Angle of Incidence", loc="left", fontsize=10)
    b.legend([hb, hp, hl], ["Leaf With Insect", "Insect Alone (With Its Mirror Paths)", "Empty Leaf"], loc="lower left",
             **{**LEG, "frameon": True, "facecolor": "white", "edgecolor": "none", "framealpha": 1.0})
    fig.tight_layout()
    print_lines(fig).savefig(FIG / "message.pdf")
    plt.close(fig)
    # numbers
    num("lvlLeafZero", Lleaf[0])
    num("lvlMirrorLaw", db(1 / (2 * (R0 + PREY_H))))
    num("lvlPreyZero", Lprey[0])
    num("lvlFreeZero", Lfree[0])
    i60 = int(np.argmin(np.abs(CHI - 60)))
    num("lvlLeafSixty", Lleaf[i60])
    num("lvlPreySixty", Lprey[i60])
    num("lvlBothSixty", Lboth[i60])
    num("contrastSixty", round(Lboth[i60]) - round(Lleaf[i60]))
    num("diffZero", Lleaf[0] - Lfree[0])
    num("diffPreyZero", Lleaf[0] - Lprey[0])     # leaf against the insect with its mirror paths (teal curve)
    cross = CHI[np.argmax(Lleaf < Lprey)]
    num("chiCross", cross)
    m = (CHI >= 42) & (CHI <= 78)
    num("leafMaxOpt", np.max(Lleaf[m]))
    num("contrastMinOpt", np.min(Lboth[m] - Lleaf[m]))
    return Lleaf, Lprey, Lboth


# ------------------------------------------------------------------ figure 2: the empty leaf at three ranges
def chi_s(r, b=LEAF_B):
    """Angle beyond which the foot of the perpendicular leaves a leaf of length b, seen from range r (deg)."""
    return np.degrees(np.arcsin(np.minimum(b / (2 * r), 1.0)))


def leaf_numbers():
    """Numbers of the empty leaf quoted in the text (the leaf-range figure was cut in the style pass)."""
    for r, nm in ((0.15, "Near"), (0.30, "Mid"), (0.60, "Far")):
        num(f"chiS{nm}", chi_s(r))
    num("chiSTenFive", chi_s(0.10, 0.05))
    num("lobeHalf", np.degrees(C / 100e3 / (2 * LEAF_B)), "{:.1f}")
    num("rTrans", 2 * np.pi * LEAF_B / 2 * LEAF_H / 2 / (C / 100e3), "{:.0f}")
    num("fresnelCm", 100 * np.sqrt(C / 97e3 * R0 / 2), "{:.1f}")


# ------------------------------------------------------------------ figure 3: the insect and its mirror image
def mirror_gain(chi_deg, f, hp=PREY_H, r=R0, gamma=1.0):
    """|e1 + Gamma e2|^4 / |e1|^4 at angle chi (power gain of the four paths over the direct one)."""
    bat = bat_at(chi_deg, r, hp)
    Hm, _ = prey_H(bat, f, gamma=gamma, hp=hp)
    Hf, _ = prey_H(bat, f, mirror=False, hp=hp)
    return np.abs(Hm) ** 2 / np.abs(Hf) ** 2


def fig_mirror():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.2), gridspec_kw=dict(width_ratios=[1.15, 1.25]))
    # a) four paths
    a.plot([-0.12, 0.12], [0, 0], color=INK, lw=3, solid_capstyle="butt")
    hp = 0.03
    q, qi = np.array([0, hp]), np.array([0, -hp])
    a.plot(*q, "o", color=INK, ms=6, zorder=7)
    a.plot(*qi, "o", color=INK, ms=6, mfc="white", zorder=7)
    c = np.radians(55)
    pb = np.array([0.2 * np.sin(c), hp + 0.2 * np.cos(c)])
    bat_marker(a, *pb, np.arctan2(q[1] - pb[1], q[0] - pb[0]), s=0.025)
    arrow(a, pb, q + 0.006 * (pb - q) / np.linalg.norm(pb - q), MAGENTA, lw=1.5)
    t = pb[1] / (pb[1] + hp)
    bp = pb + t * (qi - pb)
    a.plot([pb[0], bp[0]], [pb[1], bp[1]], color=TEAL, lw=1.4)
    arrow(a, bp, q - 0.004 * (q - bp) / np.linalg.norm(q - bp), TEAL, lw=1.4)
    a.plot([bp[0], qi[0]], [bp[1], qi[1]], ":", color=TEAL, lw=1.0)
    a.text(q[0] - 0.012, q[1] + 0.012, "insect", fontsize=8, ha="right")
    a.text(qi[0] - 0.012, qi[1] - 0.022, "image", fontsize=8, ha="right")
    a.annotate("", xy=(-0.075, hp), xytext=(-0.075, 0), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8))
    a.text(-0.082, hp / 2, r"$h_p$", fontsize=9, ha="right", va="center")
    a.text(0.08, -0.012, "leaf", fontsize=8, ha="center", va="top", color=INK)
    a.set_aspect("equal")
    a.set_xlim(-0.13, 0.2)
    a.set_ylim(-0.065, 0.19)
    a.axis("off")
    a.set_title("a) Four Propagation Paths", loc="left", fontsize=10)
    # b) gain against angle
    f1 = np.array([97e3])
    fb = fgrid(BAT, 161)
    g1 = np.array([mirror_gain(cc, f1)[0] for cc in CHI])
    gb = np.array([np.mean(mirror_gain(cc, fb)) for cc in CHI])
    gw = np.array([np.mean(mirror_gain(cc, fb, hp=0.002)) for cc in CHI])
    h1, = b.plot(CHI, pdb(g1), color=GREY, lw=0.9)
    hb, = b.plot(CHI, pdb(gb), color=MAGENTA, lw=2.0)
    hw, = b.plot(CHI, pdb(gw), color=TEAL, lw=1.6, ls="--")
    b.axhline(pdb(16), color=INK, lw=0.8, ls=":")
    b.axhline(pdb(6), color=INK, lw=0.8, ls=":")
    b.text(1.01, pdb(16), "+12 dB", transform=b.get_yaxis_transform(), va="center", fontsize=7.5)
    b.text(1.01, pdb(6), "+7.8 dB", transform=b.get_yaxis_transform(), va="center", fontsize=7.5)
    b.set_xlim(0, 88)
    b.set_ylim(-25, 15)
    b.set_xlabel(r"Angle of incidence $\vartheta$ ($^\circ$)")
    b.set_ylabel(r"Mirror gain $G_{\mathrm{m}}$ (dB)")
    b.set_title("b) Mirror Gain Against Angle of Incidence", loc="left", fontsize=10)
    b.legend([h1, hb, hw], [r"$h_p = 1$ cm, 97 kHz", r"$h_p = 1$ cm, 63 to 141 kHz", r"$h_p = 2$ mm, 63 to 141 kHz"],
             loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, **LEG)
    fig.tight_layout()
    pa, pbx = a.get_position(), b.get_position()
    a.set_position([0.01, 0.06, pbx.x0 - 0.09, 0.82])   # the sketch fills its column (it was squeezed by the legend of b)
    print_lines(fig).savefig(FIG / "mirror.pdf")
    plt.close(fig)
    m = (CHI >= 42) & (CHI <= 78)
    num("gainBandOptLo", pdb(gb[m]).min(), "{:.1f}")
    num("gainBandOptHi", pdb(gb[m]).max(), "{:.1f}")
    num("gainSmallSixty", pdb(gw[int(np.argmin(np.abs(CHI - 60)))]), "{:.1f}")
    num("delayPathUs", 2 * PREY_H * np.cos(np.radians(60)) / C * 1e6, "{:.0f}")
    num("delayPathZeroUs", 2 * PREY_H / C * 1e6, "{:.0f}")


# ------------------------------------------------------------------ figure 4: echo against range and angle
def profile(H, f, rr, band):
    """Envelope of the echo against range rr: H(f) weighted by a Hann window over the band, at times 2 rr / c,
    normalized so that a point echo of amplitude A gives a peak of A."""
    u = (f - band[0]) / (band[1] - band[0])
    G = 0.5 - 0.5 * np.cos(2 * np.pi * u)
    E = np.exp(2j * np.pi * f[None, :] * 2 * rr[:, None] / C)
    return np.abs(E @ (G * H)) / G.sum()


def fig_stack():
    df = 150.0
    f = np.arange(BAT[0], BAT[1] + df, df)
    rr = np.linspace(R0 - 0.12, R0 + 0.12, 481)   # wide enough for both tips of the leaf at 60 deg (consolidation pass)
    chis = np.arange(0, 88, 3.0)
    E0, E1 = [], []
    for c in chis:
        bat = bat_at(c)
        Hl = leaf_H(bat, f)
        Hp, _ = prey_H(bat, f)
        E0.append(profile(Hl, f, rr, BAT))
        E1.append(profile(Hl + Hp, f, rr, BAT))
    E0, E1 = np.array(E0), np.array(E1)
    ref = E1.max()
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.4), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    ext = [chis[0] - 1.5, chis[-1] + 1.5, (rr[0] - R0) * 100, (rr[-1] - R0) * 100]
    for k, (E, ttl) in enumerate(((E0, "a) Empty Leaf"), (E1, "b) Leaf With Insect"))):
        im = ax[k].imshow(db(E.T / ref), origin="lower", aspect="auto", extent=ext, cmap=CMAP, vmin=-50, vmax=0,
                          interpolation="nearest", rasterized=True)
        ax[k].set_xlabel(r"Angle of incidence $\vartheta$ ($^\circ$)")
        ax[k].set_title(ttl, loc="left", fontsize=10)
        ax[k].grid(False)
    ax[0].set_ylabel(r"Range $r - r_0$ (cm)")
    ax[1].set_yticklabels([])
    cax = ax[1].inset_axes([1.03, 0.1, 0.05, 0.8])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.set_title("dB", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    i60 = int(np.argmin(np.abs(chis - 60)))
    hh = []
    for E, col, lw in ((E1, MAGENTA, 1.6), (E0, GREY, 1.2)):
        h, = ax[2].plot((rr - R0) * 100, db(E[i60]), color=col, lw=lw)
        hh.append(h)
    ax[2].plot((rr - R0) * 100, db(E1[0]), color=TEAL, lw=1.0, ls="--")
    hh.append(Line2D([], [], color=TEAL, ls="--"))
    ax[2].set_xlim((rr[0] - R0) * 100, (rr[-1] - R0) * 100)
    ax[2].set_ylim(-80, 10)
    ax[2].set_xlabel(r"Range $r - r_0$ (cm)")
    ax[2].set_ylabel("Echo level (dB re 1 m)")
    ax[2].set_title(r"c) Two Profiles", loc="left", fontsize=10)
    legend_below(fig, hh, [r"with insect, $\vartheta = 60^\circ$", r"empty leaf, $\vartheta = 60^\circ$",
                           r"with insect, $\vartheta = 0^\circ$"], 3)
    fig.tight_layout()
    fig.savefig(FIG / "stack.pdf")
    plt.close(fig)
    # numbers: peak of the insect and the strongest leaf echo at 60 degrees
    num("stackPreySixty", db(E1[i60]).max())
    num("stackLeafSixty", db(E0[i60]).max())
    j = int(np.argmax(E0[i60]))
    num("stackLeafRangeCm", (rr[j] - R0) * 100, "{:.0f}")
    num("stackLeafDelayUs", 2 * abs(rr[j] - (R0 - PREY_A)) / C * 1e6, "{:.0f}")
    num("stackZero", db(E1[0]).max())
    num("dRBatMm", C / (2 * (BAT[1] - BAT[0])) * 1e3, "{:.1f}")


# ------------------------------------------------------------------ figure 5: what the bats did (Geipel et al. 2019)
def load_bats():
    d = np.load(DATA / "geipel2019_flightpaths.npz")
    seqs = [str(s) for s in d["sequences"]]
    P = {s: dict(n=d[s + "__normal"], p=d[s + "__plane"], inc=d[s + "__incidence"], r=d[s + "__range"],
                 ind=str(d[s + "__individual"])) for s in seqs}
    return P


def fig_bats(Lleaf, Lboth):
    P = load_bats()
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.3), gridspec_kw=dict(width_ratios=[1.0, 1.25]))
    for s, v in P.items():
        a.plot(v["p"] * 100, v["n"] * 100, "-", color=GREY, lw=0.6, alpha=0.8)
        a.plot(v["p"][-1] * 100, v["n"][-1] * 100, ".", color=INK, ms=2.5)
    for ang, ls in ((30, ":"), (42, "--"), (78, "--")):
        c = np.radians(ang)
        a.plot([0, 40 * np.sin(c)], [0, 40 * np.cos(c)], ls, color=MAGENTA if ang != 30 else INK, lw=1.0)
        rl = 25 if ang != 78 else 33
        a.text(rl * np.sin(c) + 0.6, rl * np.cos(c) + 0.3, f"{ang}$^\\circ$", fontsize=7.5,
               color=MAGENTA if ang != 30 else INK)
    a.plot([-2, 30], [0, 0], color=INK, lw=2.0)
    a.plot(0, 0, "o", color=INK, ms=4)
    a.set_xlim(-2, 36)
    a.set_ylim(-8, 25)
    a.set_aspect("equal")
    a.set_xlabel("Distance along the leaf (cm)")
    a.set_ylabel("Distance from the leaf (cm)")
    a.set_title("a) Nostril Positions of the Bats", loc="left", fontsize=10)
    inc = np.concatenate([v["inc"] for v in P.values()])
    rng = np.concatenate([v["r"] for v in P.values()])
    ok = np.isfinite(inc) & (rng > 0.075) & (inc < 90)
    x = inc[ok]
    bins = np.arange(0, 93, 3)
    b.hist(x, bins=bins, weights=np.full(len(x), 100 / len(x)), color=MAGENTA, alpha=0.85, rwidth=0.9)
    b.set_xlim(0, 90)
    b.set_xlabel(r"Angle of incidence of the beam $\vartheta$ ($^\circ$)")
    b.set_ylabel("Share of calls (%)")
    b2 = b.twinx()
    b2.plot(CHI, Lboth - Lleaf, color=TEAL, lw=1.6)
    b2.set_ylabel("Simulated insect contrast (dB)", color=TEAL)
    b2.tick_params(axis="y", colors=TEAL)
    b2.spines["right"].set_visible(True)
    b2.grid(False)
    b2.set_ylim(-3, 27)
    b.set_title("b) Angle of Incidence of the Beam", loc="left", fontsize=10)
    legend_below(fig, [Line2D([], [], color=GREY, lw=0.8), Line2D([], [], color=MAGENTA, ls="--"),
                       Patch(color=MAGENTA, alpha=0.85), Line2D([], [], color=TEAL)],
                 ["flight path (nostrils, at each call)", r"42$^\circ$ and 78$^\circ$ from the normal",
                  "calls beyond 7.5 cm (measured)", "leaf with insect minus empty leaf (simulated)"], 2)
    fig.tight_layout()
    print_lines(fig).savefig(FIG / "bats.pdf")
    plt.close(fig)
    num("nPaths", len(P))
    num("nInd", len({v["ind"] for v in P.values()}))
    num("nCalls", len(x))
    num("shareOpt", 100 * np.mean((x >= 42) & (x <= 78)))
    num("shareLow", 100 * np.mean(x < 30), "{:.1f}")
    num("medianInc", np.median(x))
    pos = np.concatenate([np.degrees(np.arctan2(v["p"], v["n"])) for v in P.values()])
    num("medianPos", np.median(pos))


# ------------------------------------------------------------------ figure 6: over water
WAT = (35e3, 90e3)   # search call of Daubenton's bat, 90 to 35 kHz (11.1)


def water_levels(s, hb, hp=0.002, a=0.002, band=WAT, n=161):
    """Echo level of a sphere (radius a, center hp above an infinite water mirror) seen by a bat at height hb, at
    horizontal distance s: free field and with the two mirror paths of each way. Returns (free, mirror) in dB."""
    f = fgrid(band, n)
    k = 2 * np.pi * f / C
    sig = sigma_prey(f, a)
    r1 = np.hypot(s, hb - hp)
    r2 = np.hypot(s, hb + hp)
    e1 = np.exp(-1j * k * r1) / r1
    e2 = np.exp(-1j * k * r2) / r2
    return pdb(np.mean(np.abs(sig * e1 ** 2) ** 2)), pdb(np.mean(np.abs(sig * (e1 + e2) ** 2) ** 2))


def water_numbers():
    """Numbers of the water mirror quoted in the text (the water figure was cut in the style pass)."""
    free, mirror = water_levels(1.0, 0.15)
    num("waterGainOne", mirror - free, "{:.1f}")


# ------------------------------------------------------------------ figure 7: the eRTIS and a ball in front of a panel
E_BAND = (20e3, 80e3)
BALL_A = 0.01
BALL_R = 1.0
PANEL_W = 0.5


def ertis_pos():
    m = scipy.io.loadmat(DATA / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    return m - m.mean(0)        # columns p_y, p_z (m)


def ertis_spectra(chi_deg, f, pos, with_ball=True, panel=True, dx=1e-3):
    """Spectra H_i(f) at the 32 microphones (emitter at the array center): a tall smooth panel of width PANEL_W,
    turned by chi about the vertical through the foot of the ball (2.5D physical optics, as in 3.1, bistatic), and a
    rigid ball of radius BALL_A whose center sits BALL_A in front of the panel, with its mirror paths."""
    c = np.radians(chi_deg)
    q = np.array([BALL_R, 0.0])
    nrm = -np.array([np.cos(c), np.sin(c)])          # panel normal, towards the sensor side
    tan = np.array([-nrm[1], nrm[0]])
    foot = q - BALL_A * nrm
    s = np.arange(-PANEL_W / 2 + dx / 2, PANEL_W / 2, dx)
    P = foot[None] + s[:, None] * tan[None]
    Re = np.linalg.norm(P, axis=1)
    H = np.zeros((len(pos), len(f)), complex)
    lm = C / f[None, :]
    k = 2 * np.pi / lm
    for i, (py, pz) in enumerate(pos):
        Pi = P - np.array([0.0, py])
        Ri = np.linalg.norm(Pi, axis=1)
        cosdS = (-(P / Re[:, None]) @ nrm) * dx
        slope = (P / Re[:, None]) @ tan + (Pi / Ri[:, None]) @ tan
        Rm = (Re + Ri)[:, None] / 2
        ker = (1j / lm) * np.sqrt(lm * Rm / 2j) / Rm ** 2 * np.exp(-1j * k * (Re + Ri)[:, None])
        ker = ker * np.sinc(slope[:, None] * dx / lm)
        if panel:
            H[i] = np.sum(cosdS[:, None] * ker, 0)
        if with_ball:
            q3 = np.array([q[0], q[1], 0.0])
            qi = q3 - 2 * BALL_A * np.array([nrm[0], nrm[1], 0.0])
            em = np.array([0.0, 0.0, 0.0])
            mi = np.array([0.0, py, pz])

            def leg(src):
                e = np.exp(-1j * k[0] * np.linalg.norm(q3 - src)) / np.linalg.norm(q3 - src)
                # path over the panel: bounce point on the line from src to the image
                d = qi - src
                t = ((foot - src[:2]) @ nrm) / (d[:2] @ nrm)
                bp = src[:2] + t * d[:2]
                if panel and abs((bp - foot) @ tan) <= PANEL_W / 2:
                    e = e + np.exp(-1j * k[0] * np.linalg.norm(qi - src)) / np.linalg.norm(qi - src)
                return e

            H[i] += sigma_prey(f, BALL_A) * leg(em) * leg(mi)
    return H


def energyscape(H, f, pos, az, rr):
    u = (f - E_BAND[0]) / (E_BAND[1] - E_BAND[0])
    G = 0.5 - 0.5 * np.cos(2 * np.pi * u)
    E = np.exp(2j * np.pi * f[None, :] * 2 * rr[:, None] / C)           # [R, F]
    out = np.zeros((len(az), len(rr)))
    for j, th in enumerate(np.radians(az)):
        tau = pos[:, 0] * np.sin(th) / C
        Y = np.mean(H * np.exp(-2j * np.pi * f[None, :] * tau[:, None]), 0)
        out[j] = np.abs(E @ (G * Y)) / G.sum()
    return out


def fig_ertis():
    pos = ertis_pos()
    df = 120.0
    f = np.arange(E_BAND[0], E_BAND[1] + df, df)
    az = np.arange(-90, 90.5, 1.0)
    rr = np.linspace(0.8, 1.35, 551)
    S = {}
    for chi in (0, 50):
        S[chi] = (energyscape(ertis_spectra(chi, f, pos), f, pos, az, rr),
                  energyscape(ertis_spectra(chi, f, pos, with_ball=False), f, pos, az, rr))
    Sfree = energyscape(ertis_spectra(0, f, pos, panel=False), f, pos, az, rr)
    ref = max(S[0][0].max(), S[50][0].max())
    # a) and b) the two scenes seen from above, c) and d) their energyscapes (Jan, 19.1 v1: scene panels instead of
    # the echo-level panel)
    fig = plt.figure(figsize=(7.2, 2.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[0.62, 0.62, 1, 1], wspace=0.12)
    ax = [fig.add_subplot(gs[k]) for k in range(4)]
    for k, (chi, ttl) in enumerate(((0, r"a) Scene, $\vartheta = 0^\circ$"), (50, r"b) Scene, $\vartheta = 50^\circ$"))):
        s_ax = ax[k]
        scene_axes(s_ax, xlabel=True, ylabel=(k == 0))
        c = np.radians(chi)
        nrm = -np.array([np.cos(c), np.sin(c)])                 # (x, y), as in ertis_spectra
        tan = np.array([-nrm[1], nrm[0]])
        foot = np.array([BALL_R, 0.0]) - BALL_A * nrm
        e0, e1 = foot - PANEL_W / 2 * tan, foot + PANEL_W / 2 * tan
        s_ax.plot([e0[1], e1[1]], [e0[0], e1[0]], color=INK, lw=3, solid_capstyle="butt", zorder=4)
        s_ax.plot([0, 0], [0.04, BALL_R - 0.04], ":", color=GREY, lw=0.9, zorder=2)
        s_ax.plot(0, BALL_R, "o", color=MAGENTA, ms=5, zorder=6)
        triad_top(s_ax, L=0.22, lw=1.6)
        s_ax.text(0.04, BALL_R - 0.1, "ball", color=MAGENTA, ha="left", va="center", fontsize=8,
                  bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
        s_ax.text(e1[1] if chi else -0.02, (e1[0] + 0.07) if chi else BALL_R + 0.08, "panel", color=INK,
                  ha="center" if chi else "right", va="center", fontsize=8,
                  bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
        s_ax.set_xlim(0.38, -0.38)
        s_ax.set_ylim(-0.08, 1.25)
        s_ax.set_xticks([0.3, 0, -0.3])
        s_ax.set_yticks([0, 0.5, 1.0])
        if k:
            s_ax.set_yticklabels([])
        s_ax.set_title(ttl, loc="left", fontsize=10)
    for k, (chi, ttl) in enumerate(((0, r"c) Energyscape, $\vartheta = 0^\circ$"), (50, r"d) Energyscape, $\vartheta = 50^\circ$")), start=2):
        img = db(S[chi][0] / ref)
        im = ax[k].pcolormesh(az, rr, img.T, cmap=CMAP, vmin=-50, vmax=0, shading="auto", rasterized=True)
        ax[k].plot(0, BALL_R + 0.07, marker="v", color="w", ms=6, mfc="none", mew=1.2)
        ax[k].set_xlabel(r"Azimuth $\theta$ ($^\circ$)")
        ax[k].set_title(ttl, loc="left", fontsize=10)
        ax[k].grid(False)
        ax[k].set_xlim(-90, 90)
        ax[k].set_ylim(0.8, 1.1)          # keeps the near edge of the turned panel (0.83 m) and the ball (1 m)
        ax[k].set_xticks([-90, -45, 0, 45, 90])
    ax[2].set_ylabel(r"Range $r$ (m)")
    ax[3].set_yticklabels([])
    cax = ax[3].inset_axes([1.04, 0.0, 0.05, 1.0])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Echo level (dB)")
    fig.subplots_adjust(left=0.07, right=0.91, top=0.88, bottom=0.2)
    p2 = ax[2].get_position()
    ax[2].set_position([p2.x0 + 0.035, p2.y0, p2.width - 0.01, p2.height])     # room for c)'s range label
    p3 = ax[3].get_position()
    ax[3].set_position([p3.x0 + 0.045, p3.y0, p3.width - 0.01, p3.height])
    print_lines(fig).savefig(FIG / "ertis.pdf")
    plt.close(fig)
    j0 = int(np.argmin(np.abs(az)))
    # numbers
    inb = (rr > BALL_R - 0.03) & (rr < BALL_R + 0.0)
    num("ertisPanelZero", db(S[0][1][j0]).max())
    num("ertisMirrorLaw", db(1 / (2 * (BALL_R + BALL_A))))
    num("ertisBallFree", db(BALL_A / 2 / (BALL_R - BALL_A) ** 2))
    num("ertisBallFifty", db(S[50][0][j0][inb]).max())
    num("ertisBallFreeImg", db(Sfree[j0][inb]).max())
    num("ertisGainFifty", round(db(S[50][0][j0][inb]).max()) - round(db(Sfree[j0][inb]).max()))
    num("ertisPanelFiftyMax", db(S[50][1].max()))
    num("ertisPanelFiftyAtBall", db(S[50][1][j0][inb]).max())
    jj = np.unravel_index(np.argmax(S[50][1]), S[50][1].shape)
    num("ertisEdgeAz", az[jj[0]])
    num("ertisEdgeR", rr[jj[1]], "{:.2f}")
    # how far below the panel echo does the ball sit at chi = 0 (strongest value in the ball's range cell)
    num("ertisBallZeroBelow", db(S[0][1][j0]).max() - db(BALL_A / 2 / (BALL_R - BALL_A) ** 2))
    num("dRErtisMm", C / (2 * (E_BAND[1] - E_BAND[0])) * 1e3, "{:.1f}")


def write_numbers():
    with open(FIG / "numbers.tex", "w") as fh:
        fh.write("% generated by code/make_figures.py, do not edit\n")
        for k, v in NUM.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    num("leafB", LEAF_B * 100)
    num("leafH", LEAF_H * 100, "{:.1f}")
    num("preyAmm", PREY_A * 1e3)
    num("preyHcm", PREY_H * 100)
    num("rZeroCm", R0 * 100)
    num("lamNB", C / 97e3 * 1e3, "{:.1f}")
    num("rayleighNB", C / 97e3 / 8 * 1e3, "{:.2f}")
    num("xiPrey", 2 * np.pi * 97e3 * PREY_A / C, "{:.1f}")
    num("tsPrey", db(PREY_A / 2))
    # values from the literature, quoted in the text (Geipel et al. 2019 manuscript of 2019-06-05, Current Biology)
    num("litPositions", 541)
    num("litOptLo", 42)
    num("litOptHi", 78)
    num("litShareOpt", "79.9")
    num("litShareLow", "5.4")
    num("litCalls", 822)
    num("litBoostLo", 6)
    num("litBoostHi", 10)
    num("litSepPerpUs", 60)
    num("litSepOblUs", 200)
    num("litTrawl", 72)
    num("litFoaCm", "7.5")
    num("litBeamUp", 15)
    num("sepModelUs", 2 * (PREY_A + PREY_H) / C * 1e6)
    Lleaf, Lprey, Lboth = fig_message()
    leaf_numbers()
    fig_mirror()
    num("dRBatMm", C / (2 * (BAT[1] - BAT[0])) * 1e3, "{:.1f}")
    fig_bats(Lleaf, Lboth)
    water_numbers()
    fig_ertis()
    write_numbers()


if __name__ == "__main__":
    main()
