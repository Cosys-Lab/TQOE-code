"""Figures and numbers for book chapter 8.1, "Two Ears, One Emitter". Writes figures/*.pdf and figures/numbers.tex.

Built up from simple to complex (pebm-notes skill, section 1):
  1. the whole message (idea.pdf): three directions on one cone around the interaural axis give the same interaural
     time difference for two point ears, while the simulated ears of Phyllostomus discolor give them very different
     interaural level differences,
  2. two point ears (twopoint.pdf): geometry, the interaural time difference over azimuth, the interaural phase at
     one frequency (ambiguous), and the broadband cross-correlation of the matched-filtered ear signals,
  3. the cone of confusion (cone.pdf): the interaural time difference over the front and the rear hemisphere,
  4. directional ears (directional.pdf): two pistons that point sideways, their level difference, and the two
     directions (mirror images in the horizontal plane) that time and level leave,
  5. real ears (pdisc.pdf): time and level differences of P. discolor, BEM, Bat ERTF Meshes dataset,
  6. the array as many ears (pairs.pdf): three microphones of the eRTIS, three cones, one direction,
  7. several echoes at once (twoechoes.pdf): two echoes in one range cell, P. discolor ears.

Notation as in the skill pebm-notes. Ears are microphones L (left, +y) and R (right, -y), interaural distance d,
interaural time difference dtau = tau_L - tau_R = d u_y / c for point ears, interaural level difference
dL = 20 log10 |H_L| / |H_R|. The call is the book call (hyperbolic, 80 to 20 kHz, 2.5 ms, 5 % ramps, f_s = 450 kHz),
matched-filtered energy |S_b|^4 as the weight of the cross-correlation (as in note 10.1).

Data: data/pdisc_ears.npz (code/prepare_data.py, from the Bat ERTF Meshes dataset), data/mic_coordinates.mat
(the eRTIS layout, copied from Book/10.1 - Delay-and-Sum/data, itself from note 7).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from scipy.special import j1

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from laeap import R2, from_azel, graticule, laeap_grid, laeap_xy  # noqa: E402
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402
from frames import layout_axes  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"
DEG = r"$^\circ$"
US = r"$\mu$s"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)

C = 343.0
FS = 450e3
F_HI, F_LO, T_CALL = 80e3, 20e3, 2.5e-3

EARS = np.load(HERE / "data" / "pdisc_ears.npz")
D_EAR = float(np.linalg.norm(EARS["ear_l"] - EARS["ear_r"]))      # interaural distance of P. discolor (m)

# the three directions of figure 1, on the cone u_y = sin(40 deg)
TH_A = 40.0
PHI_B = 45.0
TH_B = float(np.degrees(np.arcsin(np.sin(np.radians(TH_A)) / np.cos(np.radians(PHI_B)))))
DIRS = [("A", TH_A, 0.0, MAGENTA, "-"), ("B", TH_B, PHI_B, TEAL, "--"), ("C", 180 - TH_A, 0.0, AMBER, ":")]

# directional toy ears: pistons of radius A_P, axes at +-TH_P in azimuth
A_P = 3.5e-3
TH_P = 30.0


# ------------------------------------------------------------------ geometry
def unit(az, el):
    """u(psi) for azimuth and elevation in degrees, [..., 3]."""
    a, e = np.radians(az), np.radians(el)
    return np.stack(np.broadcast_arrays(np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)), -1)


def dtau_point(u, d=D_EAR):
    """Interaural time difference of two point ears at y = +-d/2: tau_L - tau_R = d u_y / c, in s."""
    return d * u[..., 1] / C


def rear_grid(n=241):
    """LAEAP of the rear hemisphere, centered on -x, seen through the head from behind, so that left stays left."""
    X, Y, u, inside = laeap_grid(n)
    u = u.copy()
    u[..., 0] = -u[..., 0]
    return X, Y, u, inside


def rear_xy(az, el):
    u = unit(az, el)
    k = np.sqrt(2 / (1 - u[..., 0]))
    return -k * u[..., 1], k * u[..., 2]


def call():
    n = int(round(T_CALL * FS))
    t = np.arange(n) / FS
    a, b = 1 / F_HI, (1 / F_LO - 1 / F_HI) / T_CALL
    x = np.sin(2 * np.pi / b * np.log1p(b * t / a))
    rn = int(0.05 * n)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(rn) / rn)
    x[:rn] *= ramp
    x[-rn:] *= ramp[::-1]
    return t, x


def call_weights(freqs):
    """|S_b(f)|^4, the energy of the matched-filtered echo per frequency."""
    _, s = call()
    f = np.fft.rfftfreq(1 << 16, 1 / FS)
    S = np.abs(np.fft.rfft(s, 1 << 16)) ** 2
    return np.interp(freqs, f, S) ** 2


FB = np.arange(20e3, 80e3 + 1, 250.0)             # frequency grid of the band for the cross-correlations
WB = call_weights(FB)
LAG = np.arange(-150e-6, 150e-6 + 1e-9, 0.25e-6)


def xcorr(G, f=FB):
    """Complex cross-correlation R_LR(tau) = sum_f G(f) exp(-j 2 pi f tau) on LAG, for a cross-spectrum
    G = X_L X_R^* (peaks at tau_L - tau_R)."""
    return np.exp(-2j * np.pi * LAG[:, None] * f[None, :]) @ G


def piston(u, axis, f, a=A_P):
    """Ear model: a piston of radius a with an obliquity factor (1 + cos zeta)/2, zeta the angle off its axis."""
    cz = np.clip(u @ axis, -1, 1)
    x = 2 * np.pi * f / C * a * np.sqrt(1 - cz ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where(x > 1e-6, 2 * j1(x) / x, 1.0)
    return np.abs(b) * (1 + cz) / 2


def ild_piston(u, f):
    aL = unit(TH_P, 0.0)
    aR = unit(-TH_P, 0.0)
    return 20 * np.log10(np.maximum(piston(u, aL, f), 1e-6) / np.maximum(piston(u, aR, f), 1e-6))


# ------------------------------------------------------------------ the simulated ears of P. discolor
AZ, EL = EARS["az"].astype(float), EARS["el"].astype(float)
FE = EARS["f"].astype(float)
ILD = EARS["ild"].astype(float)          # [el, az, f]
ITD = EARS["itd"].astype(float)          # [el, az]


def sample_azel(M, az, el):
    """Bilinear sample of a map M [el, az, ...] on the dataset grid (azimuth wraps around)."""
    az = (np.asarray(az, float) + 180) % 360 - 180
    fa = (az - AZ[0]) / (AZ[1] - AZ[0])
    fe = np.clip((np.asarray(el, float) - EL[0]) / (EL[1] - EL[0]), 0, len(EL) - 1 - 1e-9)
    i0 = np.floor(fa).astype(int)
    i1 = (i0 + 1) % len(AZ)
    j0 = np.floor(fe).astype(int)
    wa, we = fa - i0, fe - j0
    i0 %= len(AZ)
    if M.ndim == 3:
        wa, we = np.asarray(wa)[..., None], np.asarray(we)[..., None]
    return ((1 - wa) * (1 - we) * M[j0, i0] + wa * (1 - we) * M[j0, i1]
            + (1 - wa) * we * M[j0 + 1, i0] + wa * we * M[j0 + 1, i1])


def disc_img(M, rear=False, n=241):
    """A map M [el, az] of the dataset as a LAEAP image of the front (or rear) hemisphere."""
    X, Y, u, inside = (rear_grid if rear else laeap_grid)(n)
    a = np.degrees(np.arctan2(u[..., 1], u[..., 0]))
    e = np.degrees(np.arcsin(np.clip(u[..., 2], -1, 1)))
    img = sample_azel(M, a, e)
    return X, Y, np.where(inside, img, np.nan)


# ------------------------------------------------------------------ drawing helpers
def triad(ax, x0=0.0, y0=0.0, L=0.25, lw=1.8):
    """The sensor in a top view (x up the page, y to the left): dot, x (magenta) and y (teal)."""
    ax.annotate("", xy=(x0, y0 + L), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=lw))
    ax.annotate("", xy=(x0 - L, y0), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=lw))
    ax.plot(x0, y0, "o", color=INK, ms=4, zorder=8)


def disc(ax, X, Y, img, vmin, vmax, title="", lines="w"):
    im = ax.pcolormesh(X, Y, img, cmap=CMAP, vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
    graticule(ax, lines)
    ax.text(-1.25, 0.06, "L", fontsize=7, color=lines, fontweight="bold")
    ax.text(1.25, 0.06, "R", fontsize=7, color=lines, fontweight="bold", ha="right")
    ax.set_title(title, loc="left", fontsize=9.5)
    return im


def cbar(fig, ax, im, label):
    cax = ax.inset_axes([1.04, 0.019, 0.05, 0.962])           # as tall as the disc (radius sqrt 2 of 1.47)
    cb = fig.colorbar(im, cax=cax)
    cb.ax.set_title(label, fontsize=7)
    cb.ax.tick_params(labelsize=7)


def mark(ax, xy, color, label=None, filled=True, ms=6):
    ax.plot(*xy, "^", color=color, mfc=color if filled else "none", mec=INK if filled else color, mew=0.8, ms=ms,
            zorder=9, label=label)


# ------------------------------------------------------------------ figure 1: the whole message
def fig_idea():
    fig = plt.figure(figsize=(7.2, 2.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.42, left=0.0, right=0.98, bottom=0.25, top=0.88)
    # panel a's title at the height of the titles of b and c (figure pass 2026-11-24)
    fig.text(0.01, 0.88 + 0.025, "a) One Cone, Three Directions", fontsize=10, va="baseline")

    # a) the cone in 3D, seen from the front and above, so that the left ear (+y) is on the right of the page
    ax = fig.add_axes([-0.05, -0.01, 0.39, 0.96], projection="3d")
    t = np.linspace(0, 2 * np.pi, 181)
    uy = np.sin(np.radians(TH_A))
    rho_c = np.sqrt(1 - uy ** 2)
    cx, cz = rho_c * np.cos(t), rho_c * np.sin(t)
    # the cone as a light surface from the ears' midpoint to its circle on the unit sphere
    s = np.linspace(0, 1, 2)[:, None]
    ax.plot_surface(s * cx[None, :], s * uy * np.ones_like(cx)[None, :], s * cz[None, :], color=GREY, alpha=0.18,
                    linewidth=0, shade=False)
    ax.plot(cx, np.full_like(t, uy), cz, color=INK, lw=1.4)
    # the axis of the cone, the line through the two ears
    ax.plot([0, 0], [-1.25, 1.25], [0, 0], color=INK, lw=0.6, ls="--")
    # the three directions in ink, with end points in the colors of panels b and c
    for lab, th, ph, col, _ in DIRS:
        u = unit(th, ph)
        ax.plot([0, u[0]], [0, u[1]], [0, u[2]], color=INK, lw=1.3)
        ax.scatter(*u, color=col, edgecolors=INK, linewidths=0.6, s=40, depthshade=False, zorder=10)
        ax.text(*(u + np.array([0.0, 0.1, 0.06])), lab, color=INK, fontsize=10)
    # the angle nu between the y-axis and the direction A, in the horizontal plane
    tt = np.linspace(0, np.radians(90 - TH_A), 30)
    ax.plot(0.7 * np.sin(tt), 0.7 * np.cos(tt), 0 * tt, color=INK, lw=0.9)
    tm = 0.5 * tt[-1]
    ax.text(0.85 * np.sin(tm), 0.85 * np.cos(tm), -0.04, r"$\nu$", fontsize=11, color=INK)
    # the coordinate system of the head (short, so that it does not cover the cone)
    ax.quiver(0, 0, 0, 0.8, 0, 0, color=MAGENTA, lw=1.4, arrow_length_ratio=0.18)
    ax.quiver(0, 0, 0, 0, 0, 0.75, color=GREY, lw=1.4, arrow_length_ratio=0.18)
    ax.quiver(0, 0, 0, 0, 1.1, 0, color=TEAL, lw=1.4, arrow_length_ratio=0.12)
    ax.text(0.92, 0, -0.05, "$x$", fontsize=10, color=MAGENTA)
    ax.text(0, 1.16, 0.06, "$y$", fontsize=10, color=TEAL)
    ax.text(0, 0, 0.83, "$z$", fontsize=10, color=GREY)
    for yy, lab, zz in ((0.2, "L", 0.1), (-0.2, "R", 0.12)):      # both labels above their dots, off the arc of nu
        ax.scatter([0], [yy], [0], color=INK, s=30, depthshade=False, zorder=11)
        ax.text(-0.25, yy, zz, lab, fontsize=9, ha="center", color=INK, zorder=12)
    ax.view_init(elev=22, azim=28)
    ax.set_box_aspect((1, 1.25, 0.9), zoom=1.28)
    ax.set_xlim(-0.9, 1.1)
    ax.set_ylim(-1.2, 1.2)
    ax.set_zlim(-0.9, 0.9)
    ax.set_axis_off()

    # b) point ears: the cross-correlation of the matched-filtered ear signals
    ax = fig.add_subplot(gs[1])
    for lab, th, ph, col, ls in DIRS:
        dt = dtau_point(unit(th, ph))
        G = WB * np.exp(2j * np.pi * FB * dt)
        R = xcorr(G)
        ax.plot(LAG * 1e6, np.abs(R) / np.abs(R).max(), color=col, ls=ls, lw=1.4, label=lab)
    ax.set_xlabel(r"Lag $\tau$ (" + US + ")")
    ax.set_ylabel(r"$|R_{LR}(\tau)|$ (norm.)")
    ax.set_xlim(-100, 100)
    ax.set_ylim(0, 1.08)
    ax.set_title("b) Point Ears", loc="left", fontsize=10)

    # c) P. discolor: the level difference over frequency
    ax = fig.add_subplot(gs[2])
    out = {}
    for lab, th, ph, col, ls in real_cone_dirs():
        ild = sample_azel(ILD, th, ph)
        ax.plot(FE / 1e3, ild, color=col, ls=ls, lw=1.4, label=lab)
        out[lab] = (ild, float(sample_azel(ITD, th, ph)))
    ax.set_xlabel("Frequency $f$ (kHz)")
    ax.set_ylabel(r"$\Delta\mathcal{L}(\psi, f)$ (dB)")
    ax.set_xlim(20, 80)
    ax.set_title(r"c) Ears of $P.\ discolor$", loc="left", fontsize=10)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, ["A", "B", "C"], loc="lower center", bbox_to_anchor=(0.66, -0.04), ncol=3, **LEG)
    print_lines(fig).savefig(FIG / "idea.pdf")
    plt.close(fig)
    spread = np.ptp(np.stack([out[k][0] for k in "ABC"]), 0)
    return dict(dtA=dtau_point(unit(TH_A, 0.0)), spreadMed=float(np.median(spread)), spreadMax=float(spread.max()),
                itdA=out["A"][1], itdB=out["B"][1], itdC=out["C"][1])


def real_cone_dirs():
    """A, and the directions B and C with the same broadband ITD as A in the simulated ears of P. discolor: B at
    elevation PHI_B in the front, C in the horizontal plane behind."""
    itdA = sample_azel(ITD, TH_A, 0.0)
    az = np.linspace(0, 90, 361)
    thB = az[np.argmin(np.abs(sample_azel(ITD, az, np.full_like(az, PHI_B)) - itdA))]
    az = np.linspace(90, 180, 361)
    thC = az[np.argmin(np.abs(sample_azel(ITD, az, np.zeros_like(az)) - itdA))]
    return [("A", TH_A, 0.0, MAGENTA, "-"), ("B", float(thB), PHI_B, TEAL, "--"), ("C", float(thC), 0.0, AMBER, ":")]


# ------------------------------------------------------------------ figure 2: the BatSLAM head and the bat it copies
PHOTOS = HERE.parents[0] / "photos" / "library"
F_HEAD = 75e3          # frequency of the M. microtis maps (Hz), 50 kHz on the 1.5 times larger replica


def render_mesh(ax, tris, marks, az=30.0, el=12.0):
    """Shaded render of a triangle mesh [n, 3, 3] (m), seen from azimuth az and elevation el (deg), with landmarks
    [(points [k, 3], color)] drawn as open circles."""
    from matplotlib.collections import PolyCollection
    a, e = np.radians(az), np.radians(el)
    d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    r = np.cross([0, 0, 1.0], d)
    r /= np.linalg.norm(r)
    R = np.array([-r, np.cross(d, r), d])                   # screen x, screen y, depth (towards the camera)
    v = tris.astype(float) @ R.T * 1e3
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    vis = n[:, 2] > 0
    o = np.argsort(v[vis][:, :, 2].mean(1))
    light = np.array([0.35, 0.45, 0.82]) / np.linalg.norm([0.35, 0.45, 0.82])
    shade = 0.25 + 0.75 * np.clip(n[vis][o] @ light, 0, 1)
    ax.add_collection(PolyCollection(v[vis][o][:, :, :2], facecolors=plt.cm.Greys_r(0.12 + 0.8 * shade),
                                     edgecolors="none", antialiased=False, rasterized=True))
    for pts, col in marks:
        q = np.atleast_2d(pts) @ R.T * 1e3
        ax.plot(q[:, 0], q[:, 1], "o", color=col, ms=7, mew=1.8, mfc="none", zorder=9)
    ax.set_xlim(v[:, :, 0].min() - 1, v[:, :, 0].max() + 1)
    ax.set_ylim(v[:, :, 1].min() - 1, v[:, :, 1].max() + 1)
    ax.set_aspect("equal")
    ax.axis("off")
    # scale bar of 5 mm
    x0, y0 = ax.get_xlim()[0] + 1, ax.get_ylim()[0] + 0.5
    ax.plot([x0, x0 + 5], [y0, y0], color=INK, lw=2)
    ax.text(x0 + 2.5, y0 + 0.6, "5 mm", ha="center", va="bottom", fontsize=8)


def fig_heads():
    H = np.load(HERE / "data" / "mmicr_head.npz")
    fig = plt.figure(figsize=(7.2, 2.15))
    gs = fig.add_gridspec(1, 5, width_ratios=[0.78, 1.15, 1, 1, 0.06], wspace=0.08, left=0.0, right=0.97,
                          bottom=0.02, top=0.86)
    ax = fig.add_subplot(gs[0])
    ax.imshow(plt.imread(PHOTOS / "batslam_sonar_head.jpg"))
    ax.axis("off")
    ax.set_title("a) BatSLAM Head", loc="left", fontsize=10)
    ax.set_anchor("N")                                      # tops (and titles) level with the discs
    ax = fig.add_subplot(gs[1])
    render_mesh(ax, H["tris"], [((H["ear_l"], H["ear_r"]), TEAL), (H["nostrils"], MAGENTA)])
    ax.set_title(r"b) $M.\ microtis$ Head", loc="left", fontsize=10)
    ax.set_anchor("N")
    k = int(np.argmin(np.abs(H["f"] - F_HEAD)))
    az, el = H["az"].astype(float), H["el"].astype(float)
    for j, (key, title) in enumerate((("left", "c) Left Ear"), ("emitter", "d) Emitter"))):
        M = H[key][:, :, k].astype(float)
        M -= np.nanmax(M)
        X, Y, img = from_azel(M.T, az, el)
        ax = fig.add_subplot(gs[2 + j])
        im = disc(ax, X, Y, img, -25, 0, title + f", {H['f'][k] / 1e3:.0f} kHz")
        ax.title.set_fontsize(10)
        ax.set_anchor("N")
    cax = fig.add_subplot(gs[4])
    pos = cax.get_position()
    ax.apply_aspect()                                       # the color bar as tall as the disc
    p = ax.get_position()
    cax.set_position([pos.x0, p.y0 + 0.019 * p.height, pos.width, 0.962 * p.height])
    cb = fig.colorbar(im, cax=cax, ticks=[-25, -20, -15, -10, -5, 0])
    cb.ax.set_title("dB", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    print_lines(fig).savefig(FIG / "heads.pdf", dpi=300)
    plt.close(fig)
    return dict(fHead=float(H["f"][k]))


# ------------------------------------------------------------------ figure 3: two point ears
def fig_twopoint():
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.3), gridspec_kw=dict(hspace=0.5, wspace=0.32))

    # a) top view
    ax = axs[0, 0]
    th = np.radians(TH_A)
    ear = 0.5
    triad(ax, 0, 0, L=0.32)
    for yy, lab in ((ear, "L"), (-ear, "R")):
        ax.plot(-yy, 0, "o", mfc="w", mec=INK, ms=7, zorder=9)
        ax.text(-yy, -0.2, lab, ha="center", va="top", fontsize=8)
    # plane wave from direction theta (u = [cos, sin]); in the plot, horizontal = -y, vertical = x
    u = np.array([np.cos(th), np.sin(th)])
    n_plot = np.array([-u[1], u[0]])                       # direction of arrival in plot coordinates
    tang = np.array([n_plot[1], -n_plot[0]])
    for s in (1.25, 1.6, 1.95):
        c0 = s * n_plot
        ax.plot(*np.stack([c0 - 0.9 * tang, c0 + 0.9 * tang]).T, color=GREY, lw=0.8)
    ax.annotate("", xy=0.9 * n_plot, xytext=2.2 * n_plot, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0))
    # path difference: projection of the right-ear position onto the arrival direction
    pR = np.array([ear, 0.0])
    proj = pR + (np.dot(np.array([-ear, 0.0]) - pR, n_plot)) * n_plot
    ax.plot(*np.stack([proj, np.array([-ear, 0.0])]).T, color=INK, lw=0.6, ls=":")
    ax.plot(*np.stack([pR, proj]).T, color=MAGENTA, lw=2.0)
    ax.text(*(0.5 * (proj + pR) + np.array([0.42, 0.0])), r"$d \sin\theta$", fontsize=8, color=MAGENTA, ha="center")
    ax.annotate("", xy=(-ear, -0.45), xytext=(ear, -0.45), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.6))
    ax.text(0, -0.52, "$d$", ha="center", va="top", fontsize=8)
    ax.plot([0, 0], [0, 2.1], color=INK, lw=0.4, ls="--")
    ax.text(-0.25, 1.05, r"$\theta$", fontsize=8)
    ax.text(-0.13, 0.3, "$x$", fontsize=8, color=MAGENTA)
    ax.text(-0.3, -0.2, "$y$", fontsize=8, color=TEAL)
    ax.set_xlim(-2.05, 1.05)
    ax.set_ylim(-0.75, 2.25)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("a) Two Ears, One Plane Wave", loc="left", fontsize=10)

    # b) ITD over azimuth
    ax = axs[0, 1]
    az = np.linspace(-180, 180, 721)
    for ph, col, lab in ((0, MAGENTA, r"$\varphi = 0^\circ$"), (PHI_B, TEAL, r"$\varphi = %d^\circ$" % PHI_B)):
        ax.plot(az, dtau_point(unit(az, ph)) * 1e6, color=col, lw=1.4, label=lab)
    dA = dtau_point(unit(TH_A, 0)) * 1e6
    ax.axhline(dA, color=INK, lw=0.6, ls="--")
    for lab, th_, ph_, col, _ in DIRS:
        mark(ax, (th_, dtau_point(unit(th_, ph_)) * 1e6), col)
        ax.text(th_ + 6, dA + 4, lab, fontsize=8)
    ax.set_xlim(-180, 180)
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")")
    ax.set_ylabel(r"$\Delta\tau(\psi)$ (" + US + ")")
    ax.set_title("b) Time Difference", loc="left", fontsize=10)
    ax.set_ylim(-55, 78)
    ax.legend(loc="upper left", ncol=1, **LEG)                 # inside, in the empty upper left

    # c) interaural phase at one frequency
    ax = axs[1, 0]
    az = np.linspace(-90, 90, 721)
    nphase = {}
    for f, col in ((20e3, MAGENTA), (50e3, TEAL), (80e3, AMBER)):
        ph = np.angle(np.exp(2j * np.pi * f * dtau_point(unit(az, 0))))
        ph_plot = ph.copy()
        ph_plot[1:][np.abs(np.diff(ph)) > np.pi] = np.nan
        ax.plot(az, np.degrees(ph_plot), color=col, lw=1.2, label=f"{f / 1e3:.0f} kHz")
        # number of frontal azimuths with the same phase as A (A included): f d (sin th - sin th_A) / c = k for
        # integer k, so sin th = sin th_A + k c / (f d) must stay in [-1, 1]; counted analytically, not on the grid
        sA, step = np.sin(np.radians(TH_A)), C / (f * D_EAR)
        nphase[int(f / 1e3)] = int(np.floor((1 - sA) / step) - np.ceil((-1 - sA) / step) + 1)
    ax.set_xlim(-90, 90)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_yticks([-180, -90, 0, 90, 180])
    ax.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")")
    ax.set_ylabel(r"Interaural phase (" + DEG + ")")
    ax.set_title("c) Phase at One Frequency", loc="left", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.29), ncol=3, **LEG)

    # d) narrowband against broadband cross-correlation, theta = TH_A
    ax = axs[1, 1]
    dt = dtau_point(unit(TH_A, 0))
    R = xcorr(WB * np.exp(2j * np.pi * FB * dt))
    R /= np.abs(R).max()
    ax.plot(LAG * 1e6, np.cos(2 * np.pi * 50e3 * (dt - LAG)), color=GREY, lw=1.0, label="50 kHz only")
    ax.plot(LAG * 1e6, R.real, color=TEAL, lw=0.8, label="20 to 80 kHz")
    ax.plot(LAG * 1e6, np.abs(R), color=MAGENTA, lw=1.6, label="envelope")
    ax.plot([dt * 1e6] * 2, [-1.1, 1.1], color=INK, lw=0.6, ls="--")
    ax.set_xlim(-100, 100)
    ax.set_xlabel(r"Lag $\tau$ (" + US + ")")
    ax.set_ylabel(r"$R_{LR}(\tau)$ (norm.)")
    ax.set_title("d) Correlation Over the Band", loc="left", fontsize=10)
    ax.set_ylim(-1.1, 1.75)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.legend(loc="upper center", ncol=3, columnspacing=0.7, handlelength=1.0, handletextpad=0.4, fontsize=9.5,
              frameon=False, borderaxespad=0.2)
    fig.savefig(FIG / "twopoint.pdf")
    plt.close(fig)
    # width of the envelope (-3 dB) and of the narrowband fine structure
    e = np.abs(R)
    w = LAG[e >= np.sqrt(0.5)]
    return dict(nphase=nphase, envW=(w.max() - w.min()) * 1e6)


# ------------------------------------------------------------------ figure 3: the cone of confusion
def fig_cone():
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.9), gridspec_kw=dict(wspace=0.15))
    vmax = D_EAR / C * 1e6
    for ax, rear, title in ((axs[0], False, "a) Front Hemisphere"), (axs[1], True, "b) Rear Hemisphere")):
        X, Y, u, inside = (rear_grid if rear else laeap_grid)(241)
        img = np.where(inside, dtau_point(u) * 1e6, np.nan)
        im = disc(ax, X, Y, img, -vmax, vmax, title)
        ax.contour(X, Y, img, levels=np.arange(-40, 41, 10), colors="w", linewidths=0.5, linestyles="solid")
        ax.contour(X, Y, img, levels=[dtau_point(unit(TH_A, 0)) * 1e6], colors=MAGENTA, linewidths=1.8, linestyles="solid")
        for lab, th, ph, col, _ in DIRS:
            front = np.cos(np.radians(th)) >= 0
            if front != rear:
                xy = (rear_xy if rear else laeap_xy)(th, ph)
                mark(ax, xy, INK)
                ax.text(xy[0] + 0.08, xy[1] + 0.1, lab, color="w", fontsize=8, fontweight="bold")
    cbar(fig, axs[1], im, US)
    fig.savefig(FIG / "cone.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ figure 4: ears that point sideways
def cone_front(dt, el):
    """Front-hemisphere azimuth on the point-ear cone dtau = dt at elevation el (NaN where the cone does not reach)."""
    s = dt * C / D_EAR / np.cos(np.radians(el))
    with np.errstate(invalid="ignore"):
        return np.where(np.abs(s) <= 1, np.degrees(np.arcsin(np.clip(s, -1, 1))), np.nan)


def fig_directional():
    fig = plt.figure(figsize=(7.2, 2.75))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.06, 1.15], wspace=0.12, left=0.0, right=0.99, bottom=0.17,
                          top=0.88)
    X, Y, u, inside = laeap_grid(241)
    itd = np.where(inside, dtau_point(u) * 1e6, np.nan)
    dA = dtau_point(unit(TH_A, 0)) * 1e6
    for k, f in enumerate((30e3, 70e3)):
        ax = fig.add_subplot(gs[k])
        img = np.where(inside, ild_piston(u, f), np.nan)
        im = disc(ax, X, Y, img, -20, 20, f"{'ab'[k]}) " + r"$\Delta\mathcal{L}(\psi, f)$" + f" at {f / 1e3:.0f} kHz")
        ax.title.set_fontsize(10)
        ax.contour(X, Y, img, levels=[-10, 0, 10], colors="w", linewidths=0.6, linestyles="solid")
        ax.contour(X, Y, itd, levels=[dA], colors=MAGENTA, linewidths=2.0, linestyles="solid")
        for ph in (PHI_B, -PHI_B):
            mark(ax, laeap_xy(cone_front(dA * 1e-6, ph), ph), "w", ms=7)
    cax = fig.add_subplot(gs[2])
    pos = cax.get_position()
    ax.apply_aspect()                                       # the color bar as tall as the disc
    p = ax.get_position()
    cax.set_position([pos.x0, p.y0 + 0.019 * p.height, pos.width * 0.7, 0.962 * p.height])
    cb = fig.colorbar(im, cax=cax, ticks=[-20, -10, 0, 10, 20])
    cb.ax.set_title("dB", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    ax = fig.add_subplot(gs[3])
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.1, pos.y0 + 0.04, pos.width - 0.1, pos.height - 0.04])
    el = np.linspace(-89, 89, 357)
    az = cone_front(dA * 1e-6, el)
    out = {}
    for f, col in ((30e3, MAGENTA), (50e3, TEAL), (70e3, AMBER)):
        v = ild_piston(unit(az, el), f)
        ax.plot(el, v, color=col, lw=1.6, label=f"{f / 1e3:.0f} kHz")
        i = int(np.argmin(np.abs(el)))
        ax.text(0, v[i] + 1.2, f"{f / 1e3:.0f} kHz", color=col, ha="center", va="bottom", fontsize=9.5)
        out[int(f / 1e3)] = (float(np.nanmax(v)), float(np.nanmin(v)))
    for ph in (PHI_B, -PHI_B):
        ax.axvline(ph, color=INK, lw=0.6, ls="--")
    ax.set_xlim(-50, 50)
    ax.set_ylim(-10, 32)
    ax.set_xticks([-45, 0, 45])
    ax.set_xlabel(r"Elevation $\varphi$ on the cone of A (" + DEG + ")")
    ax.set_ylabel(r"$\Delta\mathcal{L}(\psi, f)$ (dB)")
    ax.set_title(r"c) $\Delta\mathcal{L}(\psi, f)$ Along the Cone", loc="left", fontsize=10)
    print_lines(fig).savefig(FIG / "directional.pdf")
    plt.close(fig)
    i0 = np.argmin(np.abs(el))
    return dict(ild30h=float(ild_piston(unit(az[i0], 0.0), 30e3)), ild70h=float(ild_piston(unit(az[i0], 0.0), 70e3)),
                ild30B=float(ild_piston(unit(cone_front(dA * 1e-6, PHI_B), PHI_B), 30e3)),
                ild70B=float(ild_piston(unit(cone_front(dA * 1e-6, PHI_B), PHI_B), 70e3)))


# ------------------------------------------------------------------ figure 5: the ears of P. discolor
def fig_pdisc():
    fig = plt.figure(figsize=(7.2, 5.3))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.95], hspace=0.45, wspace=0.3)
    itdA = float(sample_azel(ITD, TH_A, 0.0)) * 1e6
    X, Y, itd = disc_img(ITD * 1e6)
    Xg, Yg, ug, _ = laeap_grid(241)
    itd_up = np.where(ug[..., 2] >= np.sin(np.radians(-10)), itd, np.nan)
    ax = fig.add_subplot(gs[0, 0])
    im = disc(ax, X, Y, itd, -100, 100, r"a) Time Difference")
    ax.contour(X, Y, itd, levels=np.arange(-80, 81, 20), colors="w", linewidths=0.5, linestyles="solid")
    ax.contour(X, Y, itd_up, levels=[itdA], colors=MAGENTA, linewidths=1.6, linestyles="solid")
    mark(ax, laeap_xy(TH_A, 0.0), INK)
    cax = ax.inset_axes([0.1, -0.1, 0.8, 0.05])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=7)
    cb.set_label(US, fontsize=7, labelpad=1)
    for k, f in enumerate((30e3, 60e3)):
        ax = fig.add_subplot(gs[0, k + 1])
        kf = int(np.argmin(np.abs(FE - f)))
        X, Y, img = disc_img(ILD[:, :, kf])
        im = disc(ax, X, Y, img, -20, 20, f"{'bc'[k]}) Level Difference, {f / 1e3:.0f} kHz")
        ax.contour(X, Y, itd_up, levels=[itdA], colors=MAGENTA, linewidths=1.6, linestyles="solid")
        mark(ax, laeap_xy(TH_A, 0.0), INK)
        cax = ax.inset_axes([0.1, -0.1, 0.8, 0.05])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=7)
        cb.set_label("dB", fontsize=7, labelpad=1)
    # d) the time difference in the horizontal plane, BEM against point ears
    ax = fig.add_subplot(gs[1, :2])
    az = np.linspace(-90, 90, 181)
    bem = sample_azel(ITD, az, 0.0) * 1e6
    # effective distance: least squares over the upper front hemisphere (el 0..60, |az| <= 90)
    A, E = np.meshgrid(AZ, EL)
    sel = (np.abs(A) <= 90) & (E >= 0) & (E <= 60)
    uy = unit(A, E)[..., 1]
    d_eff = float(C * np.sum(ITD[sel] * uy[sel]) / np.sum(uy[sel] ** 2))
    res = ITD[sel] - d_eff * uy[sel] / C
    ax.plot(az, bem, color=MAGENTA, lw=1.6, label=r"$P.\ discolor$ (BEM)")
    ax.plot(az, dtau_point(unit(az, 0.0), d_eff) * 1e6, color=TEAL, lw=1.2, ls="--",
            label=r"point ears, $d_{\mathrm{eff}}$ = %.0f mm" % (d_eff * 1e3))
    ax.plot(az, dtau_point(unit(az, 0.0)) * 1e6, color=GREY, lw=1.2, label=r"point ears, $d$ = %.0f mm" % (D_EAR * 1e3))
    ax.set_xlim(-90, 90)
    ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    ax.set_xlabel(r"Azimuth $\theta$ in the horizontal plane (" + DEG + ")")
    ax.set_ylabel(r"$\Delta\tau(\psi)$ (" + US + ")")
    ax.set_title("d) Time Difference on the Horizon", loc="left", fontsize=10)
    ax.legend(loc="upper left", bbox_to_anchor=(1.03, 1.0), ncol=1, **LEG)
    fig.savefig(FIG / "pdisc.pdf")
    plt.close(fig)
    # ILD along the BEM cone of A: for every elevation in the front, the azimuth with the same ITD (nearest)
    kf30 = int(np.argmin(np.abs(FE - 30e3)))
    kf60 = int(np.argmin(np.abs(FE - 60e3)))
    els = np.arange(-30, 61, 2.5)
    azs = np.linspace(0, 90, 361)
    ild30, ild60 = [], []
    for e in els:
        it = sample_azel(ITD, azs, np.full_like(azs, e)) * 1e6
        a = azs[np.argmin(np.abs(it - itdA))]
        ild30.append(float(sample_azel(ILD[:, :, kf30], a, e)))
        ild60.append(float(sample_azel(ILD[:, :, kf60], a, e)))
    # horizon ITD range
    return dict(d_eff=d_eff, rmsRes=float(np.sqrt(np.mean(res ** 2))) * 1e6, itdMax=float(np.nanmax(bem)),
                itdMin=float(np.nanmin(bem)), itdA=itdA, coneILD30=float(np.ptp(ild30)), coneILD60=float(np.ptp(ild60)))


# ------------------------------------------------------------------ figure 6: the array as many ears
def ertis():
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    return m - m.mean(0)


PSI_S = (20.0, 15.0)


def fig_pairs():
    pos = ertis()                                             # [N, 2] = (p_y, p_z)
    i1 = int(np.argmax(pos[:, 0]))                            # leftmost
    i2 = int(np.argmin(pos[:, 0]))                            # rightmost
    i3 = int(np.argmax(pos[:, 1]))                            # top
    trio = [i1, i2, i3]
    pairs = [((i1, i2), MAGENTA), ((i1, i3), TEAL), ((i2, i3), AMBER)]
    fig = plt.figure(figsize=(6.4, 2.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.25)
    ax = fig.add_subplot(gs[0])
    ax.plot(pos[:, 0] * 1e3, pos[:, 1] * 1e3, "o", color=GREY, ms=4)
    for (a, b), col in pairs:
        ax.plot(pos[[a, b], 0] * 1e3, pos[[a, b], 1] * 1e3, color=col, lw=1.6)
    for k, i in enumerate(trio):
        ax.plot(pos[i, 0] * 1e3, pos[i, 1] * 1e3, "o", color=INK, ms=6, zorder=9)
        ax.text(pos[i, 0] * 1e3 - 2.5, pos[i, 1] * 1e3 + 1.5, str(k + 1), fontsize=8)
    ax.set_xlim(pos[:, 0].max() * 1e3 + 8, pos[:, 0].min() * 1e3 - 8)
    ax.set_ylim(pos[:, 1].min() * 1e3 - 4, pos[:, 1].max() * 1e3 + 6)
    layout_axes(ax)
    ax.set_title("a) Three Microphones of the eRTIS", loc="left", fontsize=10)
    ax.set_anchor("N")                                        # top-aligned with the disc of b: titles level

    ax = fig.add_subplot(gs[1])
    X, Y, u, inside = laeap_grid(301)
    us = unit(*PSI_S)
    graticule(ax, GREY)
    labs = ["1 and 2", "1 and 3", "2 and 3"]
    for ((a, b), col), lab in zip(pairs, labs):
        base = pos[a] - pos[b]
        val = np.where(inside, u[..., 1:] @ base, np.nan)
        cs = ax.contour(X, Y, val, levels=[us[1:] @ base], colors=col, linewidths=1.6, linestyles="solid")
        ax.plot([], [], color=col, lw=1.6, label="pair " + lab)
    mark(ax, laeap_xy(*PSI_S), INK, ms=7)
    ax.text(-1.25, 0.06, "L", fontsize=7, color=GREY, fontweight="bold")
    ax.text(1.25, 0.06, "R", fontsize=7, color=GREY, fontweight="bold", ha="right")
    ax.set_title("b) Three Cones, One Direction", loc="left", fontsize=10)
    ax.set_anchor("N")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.03), ncol=3, fontsize=9.5, frameon=False, handlelength=1.4)
    print_lines(fig).savefig(FIG / "pairs.pdf")
    plt.close(fig)
    span = np.ptp(pos, 0)
    return dict(n=len(pos), npairs=len(pos) * (len(pos) - 1) // 2, spanY=span[0] * 1e3, spanZ=span[1] * 1e3,
                b12=float(np.linalg.norm(pos[i1] - pos[i2]) * 1e3))


# ------------------------------------------------------------------ figure 7: several echoes at once
NFFT = 4096
TH1, TH2 = 30.0, -20.0
R1 = 1.0
DR_MIX = 3e-3


def ear_tf(th):
    """Complex H_L, H_R of P. discolor in the horizontal plane at azimuth th, on the FFT grid (zero outside the
    band). Interpolated over frequency after removing the propagation delay to each ear."""
    az = EARS["az"].astype(float)
    k = int(np.argmin(np.abs(az - th)))
    f0 = EARS["f0"].astype(float)
    f = np.fft.fftfreq(NFFT, 1 / FS)
    u = unit(th, 0.0)
    out = []
    for H, p in ((EARS["hl0"][k], EARS["ear_l"]), (EARS["hr0"][k], EARS["ear_r"])):
        tau = float(u @ p) / C
        h = H * np.exp(-2j * np.pi * f0 * tau)
        hi = np.interp(f, f0, h.real, left=0, right=0) + 1j * np.interp(f, f0, h.imag, left=0, right=0)
        out.append(hi * np.exp(2j * np.pi * f * tau))
    return out


def ear_signals(echoes):
    """Matched-filtered analytic ear signals for a list of (r, theta, amplitude); emitter omitted (it multiplies
    both ears alike)."""
    _, s = call()
    Sb2 = np.abs(np.fft.fft(s, NFFT)) ** 2
    f = np.fft.fftfreq(NFFT, 1 / FS)
    pos = f > 0
    XL = np.zeros(NFFT, complex)
    XR = np.zeros(NFFT, complex)
    for r, th, amp in echoes:
        HL, HR = ear_tf(th)
        ph = amp * Sb2 * np.exp(-2j * np.pi * f * 2 * r / C)
        XL += ph * HL
        XR += ph * HR
    XL[~pos] = 0
    XR[~pos] = 0
    return XL, XR, np.fft.ifft(2 * XL), np.fft.ifft(2 * XR)


def fig_twoechoes():
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6), gridspec_kw=dict(hspace=0.62, wspace=0.45))
    t = np.arange(NFFT) / FS
    t0 = 2 * R1 / C
    f = np.fft.fftfreq(NFFT, 1 / FS)
    band = (f >= 20e3) & (f <= 80e3)
    single = {}
    for th in (TH1, TH2):
        XL, XR, _, _ = ear_signals([(R1, th, 1.0)])
        R = xcorr((XL * np.conj(XR))[band], f[band])
        single[th] = (LAG[np.abs(R).argmax()] * 1e6, 20 * np.log10(np.abs(XL[band]) / np.abs(XR[band])))
    peak = None
    for ax, dr, title in ((axs[0, 0], 15e-3, "a) 15 mm Apart"), (axs[0, 1], DR_MIX, "b) %.0f mm Apart" % (DR_MIX * 1e3))):
        _, _, xl, xr = ear_signals([(R1, TH1, 1.0), (R1 + dr, TH2, 1.0)])
        if peak is None:
            peak = max(np.abs(xl).max(), np.abs(xr).max())
        win = (t - t0 > -40e-6) & (t - t0 < 140e-6)
        ax.plot((t[win] - t0) * 1e6, np.abs(xl[win]) / peak, color=MAGENTA, lw=1.4, label="left ear")
        ax.plot((t[win] - t0) * 1e6, np.abs(xr[win]) / peak, color=TEAL, lw=1.4, ls="--", label="right ear")
        ax.set_xlabel(r"Time re $2r_1/c$ (" + US + ")")
        ax.set_ylabel(r"$|s_{MF}[k]|$ (norm.)")
        ax.set_xlim(-40, 140)
        ax.set_ylim(0, 1.25)
        ax.set_title(title, loc="left", fontsize=10)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.29), ncol=2, **LEG)

    # c) the interaural cross-correlation against the range difference
    ax = axs[1, 0]
    drs = np.linspace(0, 15e-3, 121)
    M = []
    est = []
    for dr in drs:
        XL, XR, _, _ = ear_signals([(R1, TH1, 1.0), (R1 + dr, TH2, 1.0)])
        R = np.abs(xcorr((XL * np.conj(XR))[band], f[band]))
        M.append(R / R.max())
        est.append(LAG[R.argmax()] * 1e6)
    M = np.array(M)
    im = ax.pcolormesh(LAG * 1e6, drs * 1e3, 20 * np.log10(M + 1e-9), cmap=CMAP, vmin=-20, vmax=0, shading="auto",
                       rasterized=True)
    for th, ls in ((TH1, "-"), (TH2, "--")):
        ax.axvline(single[th][0], color="w", lw=0.8, ls=ls)
    # the two ghosts: echo 1 in the left ear against echo 2 in the right ear, and the other way round
    g = {}
    for a, b, sgn in ((TH1, TH2, 1), (TH2, TH1, -1)):
        XL, _, _, _ = ear_signals([(R1, a, 1.0)])
        _, XR, _, _ = ear_signals([(R1, b, 1.0)])
        g0 = LAG[np.abs(xcorr((XL * np.conj(XR))[band], f[band])).argmax()] * 1e6
        g[sgn] = g0
        ax.plot(g0 + sgn * 2 / C * drs * 1e6, drs * 1e3, color="w", lw=0.8, ls=":")
    ax.set_xlim(-150, 150)
    ax.set_xlabel(r"Lag $\tau$ (" + US + ")")
    ax.set_ylabel(r"Range difference $r_2 - r_1$ (mm)")
    ax.grid(False)
    ax.set_title(r"c) $|R_{LR}(\tau)|$ of the Mixture", loc="left", fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.03, ticks=[-20, -10, 0])
    cb.ax.set_title("dB", fontsize=7)
    cb.ax.tick_params(labelsize=7)

    # d) the level difference of the mixture
    ax = axs[1, 1]
    fb = f[band] / 1e3
    XL, XR, _, _ = ear_signals([(R1, TH1, 1.0), (R1 + DR_MIX, TH2, 1.0)])
    mix = 20 * np.log10(np.abs(XL[band]) / np.abs(XR[band]))
    ax.plot(fb, single[TH1][1], color=MAGENTA, lw=1.4, label=r"echo 1 alone, $\theta_1 = %d^\circ$" % TH1)
    ax.plot(fb, single[TH2][1], color=TEAL, lw=1.4, ls="--", label=r"echo 2 alone, $\theta_2 = %d^\circ$" % TH2)
    ax.plot(fb, mix, color=GREY, lw=1.2, label="both, %.0f mm apart" % (DR_MIX * 1e3))
    ax.set_xlim(20, 80)
    ax.set_xlabel("Frequency $f$ (kHz)")
    ax.set_ylabel(r"$\Delta\mathcal{L}$ (dB)")
    ax.set_title("d) Level Difference of the Mixture", loc="left", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.29), ncol=1, **LEG)
    fig.savefig(FIG / "twoechoes.pdf")
    plt.close(fig)
    est = np.array(est)
    k1 = int(np.argmin(np.abs(drs - DR_MIX)))
    return dict(itd1=single[TH1][0], itd2=single[TH2][0], est1mm=float(est[k1]), ghostA=g[1], ghostB=g[-1],
                mixMin=float(mix.min()),
                mixMax=float(mix.max()), dr=C / (2 * 60e3) * 1e3)


# ------------------------------------------------------------------ main
def main():
    FIG.mkdir(exist_ok=True)
    apply()
    idea = fig_idea()
    hd = fig_heads()
    tp = fig_twopoint()
    fig_cone()
    di = fig_directional()
    pd = fig_pdisc()
    pr = fig_pairs()
    te = fig_twoechoes()

    L = []

    def cmd(n, v):
        v = str(v)
        if v.startswith("-") and v[1:2].isdigit():
            v = "$-$" + v[1:]
        L.append("\\newcommand{\\" + n + "}{" + v + "}")

    cmd("dEar", f"{D_EAR * 1e3:.1f}")
    cmd("fHead", f"{hd['fHead'] / 1e3:.0f}")
    cmd("fHeadReplica", f"{hd['fHead'] / 1.5e3:.0f}")
    cmd("itdMaxPoint", f"{D_EAR / C * 1e6:.1f}")
    cmd("thA", f"{TH_A:.0f}")
    cmd("thB", f"{TH_B:.0f}")
    cmd("phB", f"{PHI_B:.0f}")
    cmd("thC", f"{180 - TH_A:.0f}")
    cmd("dtA", f"{idea['dtA'] * 1e6:.0f}")
    cmd("nuA", f"{90 - TH_A:.0f}")
    cmd("spreadMed", f"{idea['spreadMed']:.0f}")
    cmd("spreadMax", f"{idea['spreadMax']:.0f}")
    cmd("itdRealA", f"{idea['itdA'] * 1e6:.0f}")
    cmd("itdRealB", f"{idea['itdB'] * 1e6:.0f}")
    cmd("itdRealC", f"{idea['itdC'] * 1e6:.0f}")
    rc = real_cone_dirs()
    cmd("thBreal", f"{rc[1][1]:.0f}")
    cmd("thCreal", f"{rc[2][1]:.0f}")
    cmd("lamHalfLo", f"{C / 20e3 / 2 * 1e3:.1f}")
    cmd("lamHalfHi", f"{C / 80e3 / 2 * 1e3:.1f}")
    cmd("fAlias", f"{C / (2 * D_EAR) / 1e3:.1f}")
    cmd("nPhaseTwenty", tp["nphase"][20])
    cmd("nPhaseFifty", tp["nphase"][50])
    cmd("nPhaseEighty", tp["nphase"][80])
    cmd("envW", f"{tp['envW']:.0f}")
    cmd("aPiston", f"{A_P * 1e3:.1f}")
    cmd("thPinna", f"{TH_P:.0f}")
    cmd("ildHThirty", f"{di['ild30h']:.1f}")
    cmd("ildHSeventy", f"{di['ild70h']:.1f}")
    cmd("ildBThirty", f"{di['ild30B']:.1f}")
    cmd("ildBSeventy", f"{di['ild70B']:.1f}")
    cmd("dEff", f"{pd['d_eff'] * 1e3:.0f}")
    cmd("rmsRes", f"{pd['rmsRes']:.0f}")
    cmd("itdHorMax", f"{pd['itdMax']:.0f}")
    cmd("itdHorMin", f"{pd['itdMin']:.0f}")
    cmd("itdA", f"{pd['itdA']:.0f}")
    cmd("coneILDThirty", f"{pd['coneILD30']:.0f}")
    cmd("coneILDSixty", f"{pd['coneILD60']:.0f}")
    cmd("nErtis", pr["n"])
    cmd("nPairs", pr["npairs"])
    cmd("spanY", f"{pr['spanY']:.0f}")
    cmd("spanZ", f"{pr['spanZ']:.0f}")
    cmd("baseOneTwo", f"{pr['b12']:.0f}")
    cmd("thS", f"{PSI_S[0]:.0f}")
    cmd("phS", f"{PSI_S[1]:.0f}")
    cmd("thOne", f"{TH1:.0f}")
    cmd("thTwo", f"{TH2:.0f}")
    cmd("itdOne", f"{te['itd1']:.0f}")
    cmd("itdTwo", f"{te['itd2']:.0f}")
    cmd("estMix", f"{te['est1mm']:.0f}")
    cmd("drMix", f"{DR_MIX * 1e3:.0f}")
    cmd("ghostA", f"{te['ghostA']:.0f}")
    cmd("ghostB", f"{te['ghostB']:.0f}")
    cmd("ghostSlope", f"{2 / C * 1e-3 * 1e6:.1f}")
    cmd("mixMin", f"{te['mixMin']:.0f}")
    cmd("mixMax", f"{te['mixMax']:.0f}")
    cmd("rangeRes", f"{te['dr']:.1f}")
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
