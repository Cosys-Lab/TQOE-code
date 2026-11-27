"""Figures and numbers for book note 13.1, "Building a Bat Head". Writes figures/*.pdf and figures/numbers.tex.

Built up from simple to complex (pebm-notes skill, section 1):
  1. the whole message (message.pdf): two bare microphones hear every direction alike, two plastic ears (a replica of
     the head of Micronycteris microtis, printed twice the size of the bat) write the direction into the level
     difference and into the spectrum of every echo,
  2. one ear, one frequency, the horizontal plane (gain.pdf): an ear is a receiving horn, its gain and directivity
     index against a bare microphone and against the baffled piston of note 5.1,
  3. the second dimension (notch.pdf): a reflecting wall behind the ear canal (a mirror image of the microphone)
     gives a spectral notch whose frequency follows the elevation,
  4. the real head (head.pdf): the micro-CT mesh of M. microtis and its left ear on LAEAP discs, scaled by two,
  5. what we built (builds.pdf): photographs from the papers (reproduced, see the README),
  6. bandwidth, noise and Monte Carlo (localize.pdf): template localization with the replica in one frequency, in the
     20 to 45 kHz band of the low-cost platform and in the eRTIS band of 20 to 80 kHz (the book call), and the cost
     of a replica that is printed slightly too small.

Notation as in the skill pebm-notes. Ear transfer functions H_L, H_R, emitter H_E (complex, relative to a free-field
point receiver), level difference dL = 20 log10 |H_L| / |H_R|, replica scale factor s (K in the code), printing error delta.

Data: data/mmicr_head.npz (code/prepare_data.py, from the Bat ERTF Meshes dataset, Zenodo 10.5281/zenodo.23729269),
figures/photo_*.jpg (from the papers, see the README).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.special import j1

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from laeap import from_azel, disk  # noqa: E402
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, available, print_lines  # noqa: E402

FIG = HERE / "figures"
DATA = HERE / "data"
C = 343.0
FS = 450e3
K = 2.0                       # the replica is printed K times the size of the bat
BAND = (20e3, 80e3)           # eRTIS band (replica frequencies)
PLAT = (20e3, 45e3)           # band of the low-cost platform (Laurijssen et al. 2019)
F1 = 50e3                     # the single frequency
INK = "#252D32"
DEG = r"$^\circ$"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
NUM = {}
RNG = np.random.default_rng(13)


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


def legend_below(fig, handles, labels, ncol=4, y=0.03):        # close under the axis labels (spacing pass)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **LEG)


# ------------------------------------------------------------------ data
D = dict(np.load(DATA / "mmicr_head.npz"))
AZ, EL = D["az"], D["el"]                         # 5 deg grid, frontal hemisphere (sensor frame)
FR = D["f"] / K                                   # replica frequencies (Hz), 10 to 80 kHz in 1 kHz steps
LL, LR, LE = (D[k].astype(float) for k in ("lev_l", "lev_r", "lev_e"))   # dB, [el, az, f]
I0 = int(np.argmin(np.abs(EL)))                   # horizontal plane


def call_spectrum(f):
    """|S_b(f)|^2 of the book call: hyperbolic sweep 80 to 20 kHz, 2.5 ms, 5 % raised-cosine ramps, f_s = 450 kHz."""
    T, f0, f1 = 2.5e-3, 80e3, 20e3
    t = np.arange(int(T * FS)) / FS
    fi = 1 / (1 / f0 + (1 / f1 - 1 / f0) * t / T)
    ph = 2 * np.pi * np.cumsum(fi) / FS
    r = 0.05 * T
    a = np.clip(t / r, 0, 1) * np.clip((T - t) / r, 0, 1)
    w = np.where(a < 1, 0.5 - 0.5 * np.cos(np.pi * a), 1.0)
    s = w * np.sin(ph)
    n = 1 << 16
    S = np.fft.rfft(s, n)
    fa = np.fft.rfftfreq(n, 1 / FS)
    P = np.interp(f, fa, np.abs(S) ** 2)
    return P / P.max()


SB2 = call_spectrum(FR)


def band(lo, hi):
    return (FR >= lo - 1) & (FR <= hi + 1)


def ild_broadband(sel, w):
    """Level difference of the matched-filtered echo energies, 10 log10 (E_L / E_R), [el, az]."""
    EL_ = (10 ** ((LL + LE) / 10))[:, :, sel] @ w
    ER_ = (10 ** ((LR + LE) / 10))[:, :, sel] @ w
    return 10 * np.log10(EL_ / ER_)


# ------------------------------------------------------------------ 1. message
def fig_message():
    sel = band(*BAND)
    w = SB2[sel] ** 2                                   # matched-filtered energy weights |S_b|^4
    dl = ild_broadband(sel, w)[I0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.0, 3.0), gridspec_kw=dict(width_ratios=[1, 1.1]))
    a.axhline(0, color=GREY, lw=1.8, ls="--")
    a.plot(AZ, dl, color=MAGENTA, lw=1.8)
    a.set_xlim(-90, 90); a.set_xticks(np.arange(-90, 91, 30))
    a.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")"); a.set_ylabel(r"Level difference $\Delta\mathcal{L}$ (dB)")
    a.set_title("a) Left Against Right, Horizontal Plane", fontsize=11)
    th = 30
    ia = int(np.argmin(np.abs(AZ - th)))
    cols = [MAGENTA, TEAL, AMBER]
    phs = [30, 0, -30]
    b.axhline(0, color=GREY, lw=1.8, ls="--")
    for ph, col in zip(phs, cols):
        ie = int(np.argmin(np.abs(EL - ph)))
        b.plot(FR[sel] / 1e3, LL[ie, ia, sel], color=col, lw=1.6)
    b.set_xlim(20, 80)
    b.set_xlabel(r"Frequency $f$ (kHz)"); b.set_ylabel(r"Left ear $G_L$ (dB)")
    b.set_title(r"b) Left Ear, $\theta = 30^\circ$, Three Elevations", fontsize=11)
    hs = [plt.Line2D([], [], color=GREY, lw=1.8, ls="--"), plt.Line2D([], [], color=MAGENTA, lw=1.8)] + \
         [plt.Line2D([], [], color=c, lw=1.6) for c in cols[1:]]
    legend_below(fig, hs, ["two bare microphones", r"plastic ears ($\varphi = 30^\circ$ in b)",
                           r"$\varphi = 0^\circ$", r"$\varphi = -30^\circ$"], ncol=4)
    fig.tight_layout()
    print_lines(fig).savefig(FIG / "message.pdf")
    plt.close(fig)
    i30, im30 = int(np.argmin(np.abs(AZ - 30))), int(np.argmin(np.abs(AZ + 30)))
    num("msgDLthirty", dl[i30], "{:.1f}")
    num("msgDLmthirty", dl[im30], "{:.1f}")
    num("msgDLmax", np.max(np.abs(dl[(AZ >= -60) & (AZ <= 60)])))
    spread = []
    for ph in phs:
        ie = int(np.argmin(np.abs(EL - ph)))
        spread.append(LL[ie, ia, sel])
    spread = np.array(spread)
    num("msgSpecSpread", np.max(spread.max(0) - spread.min(0)))
    ear = D["ear_l"] - D["ear_r"]
    num("earSpacingBat", 1e3 * np.linalg.norm(ear), "{:.1f}")
    num("earSpacingRep", 1e3 * K * np.linalg.norm(ear), "{:.0f}")
    num("itdMaxUs", 1e6 * K * np.linalg.norm(ear) / C)


# ------------------------------------------------------------------ 2. gain
def jinc(x):
    x = np.asarray(x, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.abs(x) < 1e-8, 1.0, 2 * j1(x) / x)


def piston_di(Dm, f):
    """Directivity index of a baffled piston of diameter Dm (note 5.1): Q = (pi D / lambda)^2 / R1(2 pi D / lambda)."""
    x = np.pi * Dm * f / C
    y = 2 * x
    R1 = 1 - jinc(y)
    return 10 * np.log10(x ** 2 / R1)


def fig_gain():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.0, 3.0), gridspec_kw=dict(width_ratios=[1, 1]))
    a.axhline(0, color=GREY, lw=1.8, ls="--")
    fs = [(75e3, MAGENTA), (50e3, TEAL), (25e3, AMBER)]
    for f, col in fs:
        fi = int(np.argmin(np.abs(FR - f)))
        a.plot(AZ, LL[I0, :, fi], color=col, lw=1.6)
    a.set_xlim(-90, 90); a.set_xticks(np.arange(-90, 91, 30))
    a.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")"); a.set_ylabel(r"Left ear $G_L$ (dB)")
    a.set_title("a) Left Ear, Horizontal Plane", fontsize=11)
    sel = FR >= 15e3
    di = D["di_l"][sel]
    # equivalent piston: least-squares fit of the piston directivity index to the ear over 20 to 80 kHz
    fit = band(*BAND)[sel]
    Ds = np.linspace(5e-3, 60e-3, 551)
    err = [np.sum((piston_di(d, FR[sel][fit]) - di[fit]) ** 2) for d in Ds]
    Deq = Ds[int(np.argmin(err))]
    b.plot(FR[sel] / 1e3, di, color=MAGENTA, lw=1.8)
    b.plot(FR[sel] / 1e3, D["di_e"][sel], color=TEAL, lw=1.6)
    b.plot(FR[sel] / 1e3, piston_di(Deq, FR[sel]), color=GREY, lw=1.4, ls="--")
    b.set_xlim(15, 80)
    b.set_xlabel(r"Frequency $f$ (kHz)"); b.set_ylabel("Directivity index (dB)")
    b.set_title("b) Directivity Index Over the Band", fontsize=11)
    a.legend([plt.Line2D([], [], color=GREY, lw=1.8, ls="--")] + [plt.Line2D([], [], color=c, lw=1.6) for _, c in fs],
             ["bare microphone", "75 kHz", "50 kHz", "25 kHz"], loc="upper center", bbox_to_anchor=(0.5, -0.31),
             ncol=4, **LEG)
    b.legend([plt.Line2D([], [], color=MAGENTA, lw=1.8), plt.Line2D([], [], color=TEAL, lw=1.6),
              plt.Line2D([], [], color=GREY, lw=1.4, ls="--")],
             ["left ear", "nose emitter", f"baffled piston, {1e3 * Deq:.0f} mm"], loc="upper left",
             ncol=1, **LEG)                       # inside b, above the curves (figure pass 2026-11-24)
    b.set_ylim(4, 31)
    fig.tight_layout()
    print_lines(fig).savefig(FIG / "gain.pdf")
    plt.close(fig)
    for f, nm in [(25e3, "TwentyFive"), (50e3, "Fifty"), (75e3, "SeventyFive")]:
        fi = int(np.argmin(np.abs(FR - f)))
        num("gainMax" + nm, LL[I0, :, fi].max())
        num("gainAz" + nm, AZ[int(np.argmax(LL[I0, :, fi]))])
        num("di" + nm, D["di_l"][int(np.argmin(np.abs(FR - f)))], "{:.1f}")
        num("diEm" + nm, D["di_e"][int(np.argmin(np.abs(FR - f)))], "{:.1f}")
    # the lowest level that panel a shows (its three frequencies), on the far side of the head
    num("gainBackMin", min(LL[I0, :, int(np.argmin(np.abs(FR - f)))].min() for f, _ in fs))
    num("pistonDeq", 1e3 * Deq)
    num("pistonDeqBat", 1e3 * Deq / K, "{:.1f}")


# ------------------------------------------------------------------ 3. notch
H_WALL = 3.5e-3      # distance of the wall behind the ear canal (m)
PHI_N = -50.0        # elevation of the wall normal (deg)
G_WALL = 0.7         # reflection coefficient


def wall_delta(phi, theta=0.0):
    """Extra path of the reflection, 2 h (u . n), for the wall with normal n in the median plane."""
    p, t, pn = np.radians(phi), np.radians(theta), np.radians(PHI_N)
    return 2 * H_WALL * (np.cos(p) * np.cos(t) * np.cos(pn) + np.sin(p) * np.sin(pn))


def fig_notch():
    f = np.linspace(20e3, 80e3, 601)
    phi = np.linspace(-60, 40, 201)
    Dl = wall_delta(phi)
    H = np.abs(1 + G_WALL * np.exp(-2j * np.pi * f[None, :] * Dl[:, None] / C))
    L = 20 * np.log10(H)
    fig = plt.figure(figsize=(10.0, 3.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.15, 1.0], wspace=0.5)
    # a) side view (schematic, in mm)
    a = fig.add_subplot(gs[0])
    n = np.array([np.cos(np.radians(PHI_N)), np.sin(np.radians(PHI_N))])
    tang = np.array([-n[1], n[0]])
    wall_c = -H_WALL * n * 1e3
    w0, w1 = wall_c - 4.0 * tang, wall_c + 4.0 * tang
    a.plot([w0[0], w1[0]], [w0[1], w1[1]], color=INK, lw=3, solid_capstyle="butt")
    img = -2 * H_WALL * n * 1e3
    u = np.array([1.0, 0.25]); u /= np.linalg.norm(u)              # direction of the source
    a.annotate("", xy=(0, 0), xytext=tuple(7 * u), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0))
    a.plot([0, img[0]], [0, img[1]], color=GREY, lw=0.8, ls=":")
    a.annotate("", xy=tuple(img), xytext=tuple(img + 7 * u),
               arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.0, ls="--"))
    a.plot(0, 0, "o", color=INK, ms=6, zorder=5)
    a.plot(img[0], img[1], "o", mfc="white", mec=INK, ms=6, zorder=5)
    a.annotate("", xy=tuple(2.5 * n), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
    a.text(2.5 * n[0] + 0.3, 2.5 * n[1] - 0.2, r"$\vec n_w$", fontsize=10, va="top")
    a.text(-0.6, -0.6, "ear canal", fontsize=8, va="top", ha="right")
    a.text(img[0], img[1] + 0.8, "image", fontsize=8, ha="center")
    a.text(w0[0] - 0.3, w0[1], "wall", fontsize=8, ha="right", va="center")
    a.text(7 * u[0], 7 * u[1] + 0.5, "from the source", fontsize=8, ha="right")
    o = np.array([-6.5, -6.5])
    a.annotate("", xy=tuple(o + [2.5, 0]), xytext=tuple(o), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.4))
    a.annotate("", xy=tuple(o + [0, 2.5]), xytext=tuple(o), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.4))
    a.text(o[0] + 2.8, o[1], "$x$", color=MAGENTA, fontsize=10, va="center")
    a.text(o[0], o[1] + 2.9, "$z$", color=GREY, fontsize=10, ha="center")
    a.set_xlim(-8.5, 7.5); a.set_ylim(-7.5, 7.5); a.set_aspect("equal")
    a.set_axis_off()
    a.set_title("a) Side View", fontsize=11)
    # b) image
    b = fig.add_subplot(gs[1])
    im = b.pcolormesh(f / 1e3, phi, L, cmap=CMAP, vmin=-12, vmax=5, shading="auto", rasterized=True)
    fn = 0.5 * C / Dl
    b.plot(fn / 1e3, phi, color="w", lw=1, ls="--")
    b.plot(3 * fn / 1e3, phi, color="w", lw=1, ls="--")
    b.set_xlim(20, 80); b.set_ylim(-60, 40)
    b.set_xlabel(r"Frequency $f$ (kHz)"); b.set_ylabel(r"Elevation $\varphi$ (" + DEG + ")")
    b.set_title(r"b) $20\log_{10}|H|$, $\theta = 0^\circ$", fontsize=11)
    cb = fig.colorbar(im, ax=b, pad=0.03)
    # c) spectra
    c = fig.add_subplot(gs[2])
    cols = [MAGENTA, TEAL, AMBER]
    for ph, col in zip([20, 0, -30], cols):
        Hh = np.abs(1 + G_WALL * np.exp(-2j * np.pi * f * wall_delta(ph) / C))
        c.plot(f / 1e3, 20 * np.log10(Hh), color=col, lw=1.6)
    c.set_xlim(20, 80); c.set_ylim(-12, 6)
    c.set_xlabel(r"Frequency $f$ (kHz)"); c.set_ylabel("Level (dB)")
    c.set_title("c) Three Elevations", fontsize=11)
    hs = [plt.Line2D([], [], color=col, lw=1.6) for col in cols] + [plt.Line2D([], [], color=INK, lw=1, ls="--")]
    legend_below(fig, hs, [r"$\varphi = 20^\circ$", r"$\varphi = 0^\circ$", r"$\varphi = -30^\circ$",
                           "notch frequencies (white in b)"], ncol=4, y=-0.05)
    fig.savefig(FIG / "notch.pdf")
    plt.close(fig)
    num("wallH", 1e3 * H_WALL, "{:.1f}")
    num("wallPhi", PHI_N)
    num("wallG", G_WALL, "{:.1f}")
    num("notchDepth", 20 * np.log10(1 - G_WALL), "{:.1f}")
    num("notchPeak", 20 * np.log10(1 + G_WALL), "{:.1f}")
    for ph, nm in [(-30, "MinusThirty"), (0, "Zero"), (20, "Twenty")]:
        num("notch" + nm, 0.5 * C / wall_delta(ph) / 1e3)
    num("notchTop", 0.5 * C / wall_delta(PHI_N) / 1e3, "{:.1f}")


# ------------------------------------------------------------------ 4. the real head
def render_mesh(ax):
    V, Fc = D["verts"].astype(float) * 1e3, D["faces"]
    b = np.radians(D["tilt"])                       # mount nose up as in the sensor frame
    Ry = np.array([[np.cos(b), 0, -np.sin(b)], [0, 1, 0], [np.sin(b), 0, np.cos(b)]])
    V = V @ Ry.T
    V = V - V.mean(0)
    tri = V[Fc]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    light = np.array([0.8, 0.5, 0.6]); light /= np.linalg.norm(light)
    sh = 0.35 + 0.65 * np.clip(nrm @ light, 0, 1)
    base = np.array([0.80, 0.78, 0.74])
    cols = np.clip(base[None, :] * sh[:, None], 0, 1)
    pc = Poly3DCollection(tri, facecolors=cols, edgecolors="none", linewidths=0)
    ax.add_collection3d(pc)
    r = np.abs(V).max() * 0.7
    ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_zlim(-r, r)
    ax.set_box_aspect((1, 1, 1), zoom=1.0)
    ax.view_init(elev=12, azim=25)
    ax.set_axis_off()
    ax.computed_zorder = False
    # ear markers
    for e in ("ear_l", "ear_r"):
        p = (D[e] * 1e3) @ Ry.T - D["verts"].astype(float).mean(0) @ Ry.T * 1e3
        ax.scatter(*p, color=MAGENTA, s=22, depthshade=False, zorder=10, edgecolors="w", linewidths=0.6)


def fig_head():
    fig = plt.figure(figsize=(10.0, 2.85))
    gs = fig.add_gridspec(1, 6, width_ratios=[1.5, 1, 1, 1, 1, 0.07], wspace=0.08)
    a = fig.add_subplot(gs[0], projection="3d")
    render_mesh(a)
    a.set_title("a) The Head, Ears Marked", fontsize=11, y=0.98)
    M = D["map_l"].astype(float)
    vmax = M.max()
    labels = "bcde"
    for k in range(4):
        ax = fig.add_subplot(gs[k + 1])
        X, Y, img = from_azel(M[:, :, k].T, D["az2"], D["el2"])
        im = disk(ax, X, Y, img, vmin=vmax - 30, vmax=vmax, cmap=CMAP)
        fb = D["f2"][k]
        ax.set_title(f"{labels[k]}) {fb / K / 1e3:.0f} kHz", fontsize=11)
        ax.text(0, -1.62, f"(bat: {fb / 1e3:.0f} kHz)", ha="center", fontsize=8)
    cax = fig.add_subplot(gs[5])
    # the color bar as tall as the discs, and the title of a at the height of theirs (figure pass 2026-11-24)
    ax.apply_aspect()
    p, pc = ax.get_position(), cax.get_position()
    cax.set_position([pc.x0, p.y0 + 0.019 * p.height, pc.width, 0.962 * p.height])
    fig.canvas.draw()
    yt = fig.transFigure.inverted().transform((0, ax.title.get_window_extent().y0))[1]
    pa = a.get_position()
    a.set_title("")
    fig.text(0.5 * (pa.x0 + pa.x1), yt, "a) The Head, Ears Marked", fontsize=12, ha="center", va="bottom")
    cb = fig.colorbar(im, cax=cax); cb.set_label(r"$G_L$ (dB)")
    print_lines(fig).savefig(FIG / "head.pdf")
    plt.close(fig)
    V = D["verts"].astype(float)
    ext = V.max(0) - V.min(0)
    num("headLen", ext[0] * 1e3, "{:.1f}")
    num("headWid", ext[1] * 1e3, "{:.1f}")
    num("headHgt", ext[2] * 1e3, "{:.1f}")
    num("headLenRep", K * ext[0] * 1e3)
    num("headWidRep", K * ext[1] * 1e3)
    num("headHgtRep", K * ext[2] * 1e3)
    num("nFaces", f"{len(D['faces']):,}")
    num("tilt", D["tilt"])
    num("mapMax", vmax)


# ------------------------------------------------------------------ 5. what we built
def fig_builds():
    ims = {k: plt.imread(FIG / f"photo_{k}.jpg") for k in ("platform", "p3dx", "gesture", "baffle_hole",
                                                           "baffle_ear", "radar")}
    fig = plt.figure(figsize=(10.0, 5.2))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1], hspace=0.18, wspace=0.08)
    spec = [("platform", gs[0, 0:2], "a) Plastic Ears, One Emitter"), ("p3dx", gs[0, 2:4], "b) On a Robot"),
            ("gesture", gs[0, 4:6], "c) Nine Baffled Microphones"),
            ("baffle_hole", gs[1, 0], "d) Hole"), ("baffle_ear", gs[1, 1], "e) Pinna and Tragus"),
            ("radar", gs[1, 2:4], "f) Antennas Instead of Ears")]
    for k, g, t in spec:
        ax = fig.add_subplot(g)
        ax.imshow(ims[k], interpolation="lanczos")
        ax.set_title(t, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    # f) a small block diagram of the platform in the last slot
    ax = fig.add_subplot(gs[1, 4:6])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title("g) The Processing", fontsize=10)
    boxes = [(5, 9.0, "echoes at both ears"), (5, 7.0, "matched filter"), (5, 5.0, "envelope (low-pass 2 kHz)"),
             (5, 3.0, r"energies $E_L$, $E_R$ in range gates"), (5, 1.0, "collision, obstacle, straight")]
    for i, (x, y, t) in enumerate(boxes):
        ax.text(x, y, t, ha="center", va="center", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=MAGENTA if i == 4 else INK, lw=0.8))
        if i:
            ax.annotate("", xy=(x, y + 0.55), xytext=(x, boxes[i - 1][1] - 0.55),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
    print_lines(fig).savefig(FIG / "builds.pdf", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ 6. localization
def templates(LLx, LRx, LEx, sel, bare=False):
    """Log spectra (dB) of the echo at both ears, divided by the call, [el, az, features]. For the bare microphones,
    both ears hear only the emitter."""
    if bare:
        return np.concatenate([LEx[:, :, sel], LEx[:, :, sel]], axis=2)
    return np.concatenate([LLx[:, :, sel] + LEx[:, :, sel], LRx[:, :, sel] + LEx[:, :, sel]], axis=2)


def angle_between(az1, el1, az2, el2):
    a1, e1, a2, e2 = (np.radians(x) for x in (az1, el1, az2, el2))
    c = np.cos(e1) * np.cos(e2) * np.cos(a1 - a2) + np.sin(e1) * np.sin(e2)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


AZG, ELG = np.meshgrid(AZ, EL)
AZF, ELF = AZG.ravel(), ELG.ravel()
FRONT = np.cos(np.radians(ELF)) * np.cos(np.radians(AZF)) > 1e-6
# the true directions lie between the template directions: the centers of the 5 deg cells
AZC, ELC = np.meshgrid(0.5 * (AZ[1:] + AZ[:-1]), 0.5 * (EL[1:] + EL[:-1]))
AZC, ELC = AZC.ravel(), ELC.ravel()
LE_SYM = 10 * np.log10(0.5 * (10 ** (LE / 10) + 10 ** (LE[:, ::-1] / 10)))   # emitter made left-right symmetric


def centers(X):
    """dB values [el, az, ...] on the grid -> the same at the cell centers (mean of the four corners in dB)."""
    return (0.25 * (X[1:, 1:] + X[:-1, 1:] + X[1:, :-1] + X[:-1, :-1])).reshape(-1, X.shape[-1])


def fov_mask():
    sel = band(*BAND)
    P = ((10 ** ((LL + LE) / 10) + 10 ** ((LR + LE) / 10))[:, :, sel] @ SB2[sel])
    P = centers(10 * np.log10(P / P.max())[:, :, None])[:, 0]
    front = np.cos(np.radians(ELC)) * np.cos(np.radians(AZC)) > 0
    return front & (P > -20)


FOV = fov_mask()
_w = band(*BAND)
E_REF = np.max(centers(10 * np.log10((10 ** ((LL + LE) / 10))[:, :, _w] @ SB2[_w])[:, :, None])[FOV, 0])
E_REF = 10 ** (E_REF / 10)


def localize(sel, snr_db, eps=0.0, bare=False, runs=8, flat=False):
    """Weighted median angular error (deg) of template matching on the magnitude spectra of both ears. The templates
    sit on the 5 deg grid, the echoes come from the cell centers (levels interpolated), with complex Gaussian noise."""
    le = LE_SYM if bare else LE
    T = templates(LL, LR, le, sel, bare).reshape(-1, 2 * sel.sum())[FRONT]
    if eps:
        fb = FR * K * (1 - eps)                                   # the replica is printed too small by eps
        def shift(X):
            return np.apply_along_axis(lambda v: np.interp(fb, D["f"], v), 2, X)
        TT = templates(shift(LL), shift(LR), shift(le), sel, bare)
    else:
        TT = templates(LL, LR, le, sel, bare)
    TT = centers(TT)[FOV]
    amp = 10 ** (TT / 20)                                         # |H_E H_X| of the true directions
    sb = np.sqrt(np.concatenate([SB2[sel], SB2[sel]]))
    if flat:                                                      # a call with a flat spectrum, same mean energy
        sb = np.full_like(sb, np.sqrt(SB2[band(*BAND)].mean()))
    # SNR: echo energy at one ear for the strongest direction of the field of view over the noise energy, both in
    # the 20 to 80 kHz band of the ears, so that every case sees the same noise density per frequency bin
    sig2 = E_REF / band(*BAND).sum() / 10 ** (snr_db / 10)
    # matching on the magnitude spectra with an unknown echo amplitude A: the least-squares fit of A |H_E H_X| |S_b|
    # to |Y| leaves the residual |y|^2 - (y . m)^2 / |m|^2, so the best template maximizes (y . m)^2 / |m|^2
    Mt = 10 ** (T / 20) * sb
    Mt = Mt / np.linalg.norm(Mt, axis=1, keepdims=True)
    az_t, el_t = AZF[FRONT], ELF[FRONT]
    errs = []
    for _ in range(runs):
        n = (RNG.standard_normal(amp.shape) + 1j * RNG.standard_normal(amp.shape)) * np.sqrt(sig2 / 2)
        y = np.abs(amp * sb + n)
        k = np.argmax((y @ Mt.T) ** 2, 1)
        errs.append(angle_between(AZC[FOV], ELC[FOV], az_t[k], el_t[k]))
    e = np.concatenate(errs)
    w = np.tile(np.cos(np.radians(ELC[FOV])), runs)
    o = np.argsort(e)
    cw = np.cumsum(w[o]) / w.sum()
    GROSS.append(100 * np.sum(w * (e > 20)) / w.sum())
    return e[o][np.searchsorted(cw, 0.5)]


GROSS = []   # share (%) of the solid angle of the field of view with an error above 20 deg, of the last call


def fig_localize():
    snrs = np.arange(0, 41, 5)
    ifr = int(np.argmin(np.abs(FR - F1)))
    one = np.zeros(len(FR), bool); one[ifr] = True
    cases = [("ears, 20 to 80 kHz", band(*BAND), False, MAGENTA),
             ("ears, 20 to 45 kHz", band(*PLAT), False, TEAL),
             ("ears, 50 kHz only", one, False, AMBER),
             ("bare microphones, 20 to 80 kHz", band(*BAND), True, GREY)]
    res = {}
    gross = {}
    for name, sel, bare, _ in cases:
        res[name] = np.array([localize(sel, s, bare=bare) for s in snrs])
        gross[name] = np.array(GROSS[-len(snrs):])
    epss = np.array([0, 1, 2, 3, 4, 6, 8, 10]) / 100
    res_e = {}
    for name, sel, bare, _ in cases[:2]:
        res_e[name] = np.array([localize(sel, 30, eps=e) for e in epss])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.0, 3.0))
    for name, sel, bare, col in cases:
        a.plot(snrs, res[name], marker="o", color=col, lw=1.6, ms=3, ls="--" if bare else "-")
    a.set_yscale("log"); a.set_ylim(1, 120)
    a.set_xlabel("Signal-to-noise ratio (dB)"); a.set_ylabel("Median error (" + DEG + ")")
    a.set_title("a) Error Against SNR", fontsize=11)
    for name, sel, bare, col in cases[:2]:
        b.plot(100 * epss, res_e[name], "o-", color=col, lw=1.6, ms=3)
    b.set_yscale("log"); b.set_ylim(1, 120)
    b.set_xlabel("Printed too small by (%)"); b.set_ylabel("Median error (" + DEG + ")")
    b.set_title("b) Error Against Print Scale Mismatch", fontsize=11)
    for ax in (a, b):
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    hs = [plt.Line2D([], [], color=c, lw=1.6, marker="o", ms=3, ls="--" if bare else "-")
          for _, _, bare, c in cases]
    legend_below(fig, hs, [c[0] for c in cases], ncol=4)
    fig.tight_layout()
    print_lines(fig).savefig(FIG / "localize.pdf")
    plt.close(fig)
    i20, i30 = list(snrs).index(20), list(snrs).index(30)
    num("locWideTwenty", res[cases[0][0]][i20], "{:.0f}")
    num("locWideThirty", res[cases[0][0]][i30], "{:.0f}")
    num("locPlatTwenty", res[cases[1][0]][i20], "{:.0f}")
    num("locPlatThirty", res[cases[1][0]][i30], "{:.0f}")
    num("locOneThirty", res[cases[2][0]][i30], "{:.0f}")
    num("locBareThirty", res[cases[3][0]][i30], "{:.0f}")
    num("locWideForty", res[cases[0][0]][-1], "{:.0f}")
    num("locOneForty", res[cases[2][0]][-1], "{:.0f}")
    num("grossWideThirty", gross[cases[0][0]][i30], "{:.0f}")
    num("grossPlatThirty", gross[cases[1][0]][i30], "{:.0f}")
    num("grossWideTwenty", gross[cases[0][0]][i20], "{:.0f}")
    num("grossPlatTwenty", gross[cases[1][0]][i20], "{:.0f}")
    num("grossWideForty", gross[cases[0][0]][-1], "{:.1f}")
    num("grossPlatForty", gross[cases[1][0]][-1], "{:.1f}")
    num("locWideTen", res[cases[0][0]][list(snrs).index(10)], "{:.0f}")
    num("locPlatTen", res[cases[1][0]][list(snrs).index(10)], "{:.0f}")
    sel = band(*BAND)
    cum = np.cumsum(SB2[sel]) / np.sum(SB2[sel])
    num("callHalfKHz", FR[sel][np.searchsorted(cum, 0.5)] / 1e3)
    num("callNinetyKHz", FR[sel][np.searchsorted(cum, 0.9)] / 1e3)
    num("locPlatZero", res[cases[1][0]][0], "{:.0f}")
    num("locWideZero", res[cases[0][0]][0], "{:.0f}")
    for e, nm in [(0.01, "One"), (0.02, "Two"), (0.04, "Four"), (0.06, "Six"), (0.08, "Eight"), (0.1, "Ten")]:
        j = int(np.argmin(np.abs(epss - e)))
        num("epsWide" + nm, res_e[cases[0][0]][j], "{:.0f}")
        num("epsPlat" + nm, res_e[cases[1][0]][j], "{:.0f}")
    front = np.cos(np.radians(ELC)) * np.cos(np.radians(AZC)) > 0
    wc = np.cos(np.radians(ELC))
    num("fovPct", 100 * wc[FOV].sum() / wc[front].sum())
    num("locFloor", localize(band(*BAND), 200), "{:.1f}")
    num("nDirs", int(FRONT.sum()))
    num("nFeatWide", 2 * int(band(*BAND).sum()))
    num("binKHz", (FR[1] - FR[0]) / 1e3)
    num("winMs", 1e3 / (FR[1] - FR[0]))
    num("winCm", 100 * C / (FR[1] - FR[0]) / 2)


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    num("kScale", K)
    num("radarLam", 100 * 3e8 / 6e9)
    num("bandBatLo", BAND[0] * K / 1e3)
    num("bandBatHi", BAND[1] * K / 1e3)
    num("platBatLo", PLAT[0] * K / 1e3)
    num("platBatHi", PLAT[1] * K / 1e3)
    num("kPlat", 160e3 / PLAT[1], "{:.1f}")
    num("lamBatHundred", 1e3 * C / 100e3, "{:.1f}")
    num("kRadar", (3e8 / 6e9) / (C / 100e3))
    fig_message()
    fig_gain()
    fig_notch()
    fig_head()
    if available(*(FIG / f"photo_{k}.jpg" for k in ("platform", "p3dx", "gesture", "baffle_hole", "baffle_ear",
                                                     "radar"))):
        fig_builds()
    fig_localize()
    with open(FIG / "numbers.tex", "w", encoding="utf-8") as fh:
        fh.write("% generated by code/make_figures.py, do not edit\n")
        for k, v in NUM.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


if __name__ == "__main__":
    main()
