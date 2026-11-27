"""Figures and numbers for the draft "Why LAEAP?": why sonar images, beam patterns and HRTFs are drawn in the Lambert
azimuthal equal-area projection (LAEAP) instead of on a rectangular azimuth/elevation grid.

Notation as in the series (SKILL.md section 2, common/laeap.py): the sensor looks along +x, y is its left, z is up.
A direction psi has azimuth theta (positive to the left, `az` in the code) and elevation varphi (positive up, `el`),
and points along
    u(psi) = (cos varphi cos theta, cos varphi sin theta, sin varphi).
The planar array lies in the YZ-plane, so only the direction cosines (u_y, u_z) enter its phases. The off-axis angle
zeta (cos zeta = u_x = cos theta cos varphi) and the LAEAP map radius q = 2 sin(zeta/2) are used in the text.
Maps are seen from behind the sensor: left is drawn on the left (the horizontal map axis points to the sensor's right).

Example array (as in the CPS array signal processing lecture, 2026-11-18): an 8 x 8 uniform rectangular array
(N = 64 microphones) with half-wavelength spacing, narrowband delay-and-sum steered to psi_0,
    B_psi0(psi) = | (1/N) sum_i exp(j pi ((u_y - u_0y) p_y(i) + (u_z - u_0z) p_z(i)) / d) |,  d = lambda/2.
Writes figures/*.pdf and figures/numbers.tex.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from scipy import ndimage

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from laeap import R2, disk, from_azel, graticule, laeap_grid, laeap_xy  # noqa: E402
from plotstyle import CMAP, GREY, MAGENTA, TEAL, apply  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"
VMIN = -30
N_AX = 8                                    # microphones along y and along z (8 x 8 URA, N = 64)
STEERS = [(0.0, 0.0), (55.0, 45.0)]         # look directions psi_0 as (theta_0, varphi_0) in degrees


# ----------------------------------------------------------------------------------------------------- geometry
def unit(az, el):
    """Unit vector u(psi) [..., 3] for azimuth theta = az and elevation varphi = el in degrees."""
    a, e = np.radians(az), np.radians(el)
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e) * np.ones_like(a)], -1)


def pattern(u, steer):
    """B_psi0(psi) of the 8 x 8 URA at d = lambda/2 for unit vectors u(psi) [..., 3], steered to psi_0 = steer."""
    u0 = unit(*steer)
    duy, duz = u[..., 1] - u0[1], u[..., 2] - u0[2]                   # u_y - u_0y and u_z - u_0z
    k = np.arange(N_AX) - (N_AX - 1) / 2                              # p_y(i) / d along one axis
    by = np.abs(np.exp(1j * np.pi * duy[..., None] * k).mean(-1))    # separable: B = B_y B_z
    bz = np.abs(np.exp(1j * np.pi * duz[..., None] * k).mean(-1))
    return by * bz


def db(B):
    return 20 * np.log10(np.maximum(B, 1e-6))


def azel_grid(n=721):
    az, el = np.linspace(-90, 90, n), np.linspace(-90, 90, n)
    AZ, EL = np.meshgrid(az, el)
    return AZ, EL, unit(AZ, EL)


def uv_grid(n=801):
    """Direction-cosine (orthographic) map: horizontal map axis = -u_y (left on the left), vertical = u_z, unit disc."""
    X, Y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    inside = X ** 2 + Y ** 2 <= 1
    x = np.sqrt(np.clip(1 - X ** 2 - Y ** 2, 0, 1))
    return X, Y, np.stack([x, -X, Y], -1), inside


def uv_xy(az, el):
    d = unit(az, el)
    return -d[..., 1], d[..., 2]


# ---------------------------------------------------------------------------------------------- mainlobe stats
def mainlobe(B, d, steer, level=-3):
    """Connected region above level dB around the steering direction."""
    lab, _ = ndimage.label(np.nan_to_num(db(B), nan=-99) > level)
    ang = np.arccos(np.clip(d @ unit(*steer), -1, 1))
    i = np.unravel_index(np.argmin(np.where(np.isnan(B), np.inf, ang)), ang.shape)
    return lab == lab[i]


def elongation(X, Y, mask):
    """Ratio of the long to the short axis of a region (from its second moments)."""
    p = np.stack([X[mask], Y[mask]], 1)
    ev = np.linalg.eigvalsh(np.cov(p.T))
    return float(np.sqrt(ev[-1] / ev[0]))


def mainlobe_stats():
    """For each steering direction: true solid angle of the -3 dB mainlobe (two independent ways), its area on each
    map, and its elongation on each map."""
    AZ, EL, Da = azel_grid(1441)
    ha = np.radians(AZ[0, 1] - AZ[0, 0])
    Xu, Yu, Du, inu = uv_grid(1201)
    hu = Xu[0, 1] - Xu[0, 0]
    Xl, Yl, Dl, inl = laeap_grid(1201)
    hl = Xl[0, 1] - Xl[0, 0]
    out = []
    for st in STEERS:
        Ba, Bl = pattern(Da, st), np.where(inl, pattern(Dl, st), np.nan)
        ma = mainlobe(Ba, Da, st)
        mu = mainlobe(np.where(inu, pattern(Du, st), np.nan), Du, st)
        ml = mainlobe(Bl, Dl, st)
        w = np.cos(np.radians(EL))                                       # solid angle per az/el pixel
        omega = float(np.sum(w[ma]) * ha ** 2)                           # solid angle, cos(el) weighted
        P, Pl = Ba ** 2, np.nan_to_num(Bl) ** 2
        side_true = float(np.sum((w * P)[~ma]) / np.sum(w * P))          # energy share outside the mainlobe
        side_azel = float(np.sum(P[~ma]) / np.sum(P))                    # as the az/el picture shows it
        side_laeap = float(np.sum(Pl[~ml]) / np.sum(Pl))                 # as the LAEAP picture shows it
        hi = np.abs(EL) > 60                                             # the polar caps
        pole_true = float(np.sum((w * P)[hi]) / np.sum(w * P))
        pole_azel = float(np.sum(P[hi]) / np.sum(P))
        out.append(dict(omega=omega, pole_true=pole_true, pole_azel=pole_azel, side_true=side_true, side_azel=side_azel, side_laeap=side_laeap,
                        area_azel=float(ma.sum() * ha ** 2), area_uv=float(mu.sum() * hu ** 2),
                        area_laeap=float(ml.sum() * hl ** 2),
                        el_azel=elongation(np.radians(AZ), np.radians(EL), ma), el_uv=elongation(Xu, Yu, mu),
                        el_laeap=elongation(Xl, Yl, ml)))
    return out


# ---------------------------------------------------------------------------------------------------- figures
def azel_axes(ax):
    ax.set_xlim(90, -90); ax.set_ylim(-90, 90); ax.set_aspect("equal")
    ax.set_xticks([90, 60, 30, 0, -30, -60, -90]); ax.set_yticks([-90, -60, -30, 0, 30, 60, 90])
    ax.tick_params(labelsize=7)
    ax.grid(True, color="w", lw=0.3, alpha=0.6)
    for sp in ax.spines.values():
        sp.set_visible(False)


def uv_graticule(ax, lines="w"):
    for a0 in (-60, -30, 0, 30, 60):
        e_ = np.linspace(-90, 90, 181); px, py = uv_xy(np.full_like(e_, a0), e_)
        ax.plot(px, py, color=lines, lw=0.3, alpha=0.6)
    for e0 in (-60, -30, 0, 30, 60):
        a_ = np.linspace(-90, 90, 181); px, py = uv_xy(a_, np.full_like(a_, e0))
        ax.plot(px, py, color=lines, lw=0.3, alpha=0.6)
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), color="#52514e", lw=0.6)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(-1.04, 1.04); ax.set_ylim(-1.04, 1.04)          # the unit disc drawn as large as the equal-area disc
    for sp in ax.spines.values():
        sp.set_visible(False)


def fig_bp2d():
    AZ, EL, Da = azel_grid(721)
    Xu, Yu, Du, inu = uv_grid(601)
    Xl, Yl, Dl, inl = laeap_grid(601)
    # all figures are drawn at about their printed size, so that the uniform text sizes of plotstyle fit the layout
    fig = plt.figure(figsize=(6.4, 4.2))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.05], hspace=0.22, wspace=0.12)
    titles = ["a) Azimuth / Elevation", "b) Direction Cosines $(u_y, u_z)$", "c) Equal-Area Map"]
    for r, st in enumerate(STEERS):
        Ba = pattern(Da, st)
        Bu = np.where(inu, pattern(Du, st), np.nan)
        Bl = np.where(inl, pattern(Dl, st), np.nan)
        ax = fig.add_subplot(gs[r, 0])
        im = ax.pcolormesh(AZ, EL, db(Ba), cmap=CMAP, vmin=VMIN, vmax=0, shading="auto", rasterized=True)
        ax.contour(AZ, EL, db(Ba), [-3], colors=MAGENTA, linewidths=0.8)
        azel_axes(ax)
        ax.set_ylabel(r"Elevation $\varphi$ ($^\circ$)", fontsize=8)
        if r == 1:
            ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$, left $+$)", fontsize=8)
        ax = fig.add_subplot(gs[r, 1])
        ax.pcolormesh(Xu, Yu, db(Bu), cmap=CMAP, vmin=VMIN, vmax=0, shading="auto", rasterized=True)
        ax.contour(Xu, Yu, np.nan_to_num(db(Bu), nan=-99), [-3], colors=MAGENTA, linewidths=0.8)
        uv_graticule(ax)
        ax.text(-0.85, 0.06, "L", ha="left", va="bottom", fontsize=7, color="w", fontweight="bold")
        ax.text(0.85, 0.06, "R", ha="right", va="bottom", fontsize=7, color="w", fontweight="bold")
        ax = fig.add_subplot(gs[r, 2])
        disk(ax, Xl, Yl, db(Bl), VMIN, 0, CMAP)
        ax.contour(Xl, Yl, np.nan_to_num(db(Bl), nan=-99), [-3], colors=MAGENTA, linewidths=0.8)
        ax.set_xlim(-1.04 * R2, 1.04 * R2); ax.set_ylim(-1.04 * R2, 1.04 * R2)
        for c in range(3):
            a_ = fig.axes[-3 + c]
            if r == 0:
                a_.set_title(titles[c], fontsize=9, loc="left")
        lab = "broadside" if st == (0, 0) else f"steered to $({st[0]:.0f}^\\circ, {st[1]:.0f}^\\circ)$"
        fig.axes[-3].text(-0.42, 0.5, lab, rotation=90, ha="center", va="center", fontsize=9, color=INK,
                          transform=fig.axes[-3].transAxes)
    cax = fig.add_subplot(gs[:, -1])                    # as tall as the two rows of maps
    cb = fig.colorbar(im, cax=cax); cb.ax.set_title("dB", fontsize=8); cb.ax.tick_params(labelsize=7)
    fig.savefig(FIG / "bp2d.pdf"); plt.close(fig)


def fig_cells():
    step = 15
    edges = np.arange(-90, 91, step)
    norm = Normalize(0, 1)
    fig = plt.figure(figsize=(6.4, 4.3))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.05], height_ratios=[1, 1.05], wspace=0.18, hspace=0.42)
    axa, axu, axl, cax = (fig.add_subplot(gs[0, i]) for i in range(4))
    axp = fig.add_subplot(gs[1, :3])
    smax = np.sin(np.radians(step))
    for k in range(len(edges) - 1):
        e0, e1 = edges[k], edges[k + 1]
        sa = abs(np.sin(np.radians(e1)) - np.sin(np.radians(e0))) / smax       # relative solid angle of the cell
        col = CMAP(norm(sa))
        for a0 in edges[:-1]:
            a1 = a0 + step
            axa.add_patch(plt.Rectangle((a0, e0), step, step, facecolor=col, edgecolor="white", lw=0.6))
            aa = np.r_[np.linspace(a0, a1, 20), np.full(20, a1), np.linspace(a1, a0, 20), np.full(20, a0)]
            ee = np.r_[np.full(20, e0), np.linspace(e0, e1, 20), np.full(20, e1), np.linspace(e1, e0, 20)]
            x, y = laeap_xy(aa, ee); axl.fill(x, y, facecolor=col, edgecolor="white", lw=0.6)
            x, y = uv_xy(aa, ee); axu.fill(x, y, facecolor=col, edgecolor="white", lw=0.6)
    axa.set_xlim(90, -90); axa.set_ylim(-90, 90); axa.set_aspect("equal")
    axa.set_xticks([90, 45, 0, -45, -90]); axa.set_yticks([-90, -45, 0, 45, 90]); axa.tick_params(labelsize=7)
    axa.set_xlabel(r"Azimuth $\theta$ ($^\circ$)", fontsize=8); axa.set_ylabel(r"Elevation $\varphi$ ($^\circ$)", fontsize=8)
    axa.grid(False)
    for sp in axa.spines.values():
        sp.set_visible(False)
    axa.set_title("a) Azimuth / Elevation", fontsize=9, loc="left")
    t = np.linspace(0, 2 * np.pi, 200)
    axl.plot(R2 * np.cos(t), R2 * np.sin(t), color="#52514e", lw=0.6)
    axl.set_xlim(-1.04 * R2, 1.04 * R2); axl.set_ylim(-1.04 * R2, 1.04 * R2); axl.set_aspect("equal"); axl.axis("off")
    axl.set_title("c) Equal-Area Map", fontsize=9, loc="left")
    axu.plot(np.cos(t), np.sin(t), color="#52514e", lw=0.6)
    axu.set_xlim(-1.04, 1.04); axu.set_ylim(-1.04, 1.04); axu.set_aspect("equal"); axu.axis("off")
    axu.set_title("b) Direction Cosines", fontsize=9, loc="left")
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=norm); sm.set_array([])
    # the color bar keeps the height of the maps next to it
    cb = fig.colorbar(sm, cax=cax, ticks=[0, 0.5, 1]); cb.ax.tick_params(labelsize=7)
    cb.set_label("solid angle of a cell (rel.)", fontsize=7)
    # d) map area per unit solid angle against elevation, straight ahead in azimuth
    e = np.linspace(0, 89.5, 400)
    axp.plot(e, 1 / np.cos(np.radians(e)), color=GREY, lw=1.6, label="azimuth / elevation, $1/\\cos\\varphi$")
    axp.plot(e, np.cos(np.radians(e)), color=TEAL, lw=1.6, label="direction cosines, $\\cos\\zeta$")
    axp.plot(e, np.ones_like(e), color=MAGENTA, lw=1.8, label="equal-area map, 1")
    axp.set_yscale("log"); axp.set_ylim(0.05, 60); axp.set_xlim(0, 90)
    axp.set_xticks([0, 15, 30, 45, 60, 75, 90])
    yt = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]
    axp.set_yticks(yt); axp.set_yticklabels([f"{v:g}" for v in yt])
    axp.tick_params(labelsize=7)
    axp.set_xlabel(r"Elevation $\varphi$ ($^\circ$), at azimuth $\theta = 0$", fontsize=8)
    axp.set_ylabel("Map area / solid angle", fontsize=8)
    axp.legend(fontsize=8.5, loc="upper left", frameon=False)
    axp.set_title("d) Area on the Map Relative to the Solid Angle", fontsize=9, loc="left")
    fig.savefig(FIG / "cells.pdf"); plt.close(fig)


def fig_radius():
    fig = plt.figure(figsize=(7.2, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 1], wspace=0.34)
    ax = fig.add_subplot(gs[0, 0])
    # a) the construction, top view (x forward, y left; drawn with y to the left)
    t0 = np.radians(70)
    c = np.linspace(-np.pi / 2, np.pi / 2, 200)
    ax.plot(-np.sin(c), np.cos(c), color=GREY, lw=0.8)                    # unit circle (front half)
    ax.plot([-1.6, 1.6], [1, 1], color=INK, lw=0.6, ls=":")               # tangent plane at boresight
    B = np.array([0, 1.0]); P = np.array([-np.sin(t0), np.cos(t0)])
    ax.plot([0, P[0]], [0, P[1]], color=GREY, lw=0.6)
    ax.plot([B[0], P[0]], [B[1], P[1]], color=MAGENTA, lw=1.6)            # chord
    r = 2 * np.sin(t0 / 2)
    ang0 = np.arctan2(P[1] - B[1], P[0] - B[0]); ang1 = -np.pi
    aa = np.linspace(ang0, ang1, 50)
    ax.plot(B[0] + r * np.cos(aa), B[1] + r * np.sin(aa), color=MAGENTA, lw=0.7, ls="--")
    ax.plot([0, -r], [1, 1], color=MAGENTA, lw=2.4, solid_capstyle="butt")
    ax.plot(-np.sin(t0), 1, "o", color=TEAL, ms=3)
    ax.plot([P[0], P[0]], [P[1], 1], color=TEAL, lw=0.7, ls="--")
    ax.plot(P[0], P[1], "o", color=INK, ms=3.5)
    ax.text(P[0] - 0.08, P[1] - 0.02, "$\\vec{u}(\\psi)$", ha="right", va="center", fontsize=8, color=INK)
    tt = np.linspace(np.pi / 2, np.pi / 2 + t0, 30)                      # off-axis angle zeta
    ax.plot(0.45 * np.cos(tt), 0.45 * np.sin(tt), color=INK, lw=0.6)
    ax.text(-0.3, 0.5, "$\\zeta$", fontsize=8, color=INK)
    ax.text(-r / 2, 1.07, "$q = 2\\sin(\\zeta/2)$", ha="center", va="bottom", fontsize=7.5, color=MAGENTA)
    ax.text(-np.sin(t0) + 0.05, 0.8, "$\\sin\\zeta$", ha="left", va="center", fontsize=7, color=TEAL)
    # sensor triad at the center: x forward (magenta), y left (teal)
    ax.annotate("", xy=(0, 0.3), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.2))
    ax.annotate("", xy=(-0.3, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.2))
    ax.plot(0, 0, "o", color=INK, ms=4)
    ax.text(0.05, 0.25, "$x$", fontsize=7, color=MAGENTA); ax.text(-0.33, -0.13, "$y$", fontsize=7, color=TEAL)
    ax.set_xlim(-1.3, 0.3); ax.set_ylim(-0.2, 1.3); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("a) Construction (Top View)", fontsize=9, loc="left")
    # b) map radius q against the off-axis angle zeta
    ax = fig.add_subplot(gs[0, 1])
    t = np.linspace(0, 90, 300); tr = np.radians(t)                     # zeta in degrees and radians
    ax.axvspan(0, 30, color=GREY, alpha=0.12, lw=0)
    ax.plot(t, tr, color=GREY, lw=1.4, label="equidistant, $\\zeta$")
    ax.plot(t, 2 * np.sin(tr / 2), color=MAGENTA, lw=1.8, label="LAEAP, $2\\sin(\\zeta/2)$")
    ax.plot(t, np.sin(tr), color=TEAL, lw=1.4, label="$(u_y,u_z)$, $\\sin\\zeta$")
    ax.set_xlim(0, 90); ax.set_ylim(0, 1.65); ax.set_xticks([0, 30, 60, 90])
    ax.set_xlabel("Off-axis angle $\\zeta$ ($^\\circ$)", fontsize=8); ax.set_ylabel("Map radius $q$", fontsize=8)
    ax.tick_params(labelsize=7); ax.legend(fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)  # below the panel
    ax.text(15, 1.55, "$\\pm 30^\\circ$", ha="center", va="top", fontsize=7, color=INK)
    ax.set_title("b) Three Azimuthal Maps", fontsize=9, loc="left")
    # c) LAEAP scale factors
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(t, 1 / np.cos(tr / 2), color=MAGENTA, lw=1.4, ls="--", label="along the circles")
    ax.plot(t, np.cos(tr / 2), color=MAGENTA, lw=1.4, ls=":", label="along the radius")
    ax.plot(t, np.ones_like(t), color=MAGENTA, lw=1.8, label="area")
    ax.set_xlim(0, 90); ax.set_ylim(0.6, 1.5); ax.set_xticks([0, 30, 60, 90])
    ax.set_xlabel("Off-axis angle $\\zeta$ ($^\\circ$)", fontsize=8); ax.set_ylabel("LAEAP scale factor", fontsize=8)
    ax.tick_params(labelsize=7); ax.legend(fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)  # below the panel
    ax.set_title("c) What LAEAP Distorts", fontsize=9, loc="left")
    fig.savefig(FIG / "radius.pdf"); plt.close(fig)


def laeap_pixels(delta):
    """Centers (x_L, y_L) of a uniform LAEAP pixel grid with spacing delta (map units = rad at the center), inside the
    disc."""
    n = int(np.floor(R2 / delta))
    g = np.arange(-n, n + 1) * delta
    X, Y = np.meshgrid(g, g)
    m = X ** 2 + Y ** 2 <= 2
    return X[m], Y[m]


def fig_sampling():
    fig = plt.figure(figsize=(6.4, 2.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.2, 1.25], wspace=0.32)
    step = 7.5
    a = np.arange(-90, 90.01, step)
    A, E = np.meshgrid(a, a)
    x, y = laeap_xy(A.ravel(), E.ravel())
    ax = fig.add_subplot(gs[0, 0])
    graticule(ax, lines=GREY)
    ax.plot(x, y, ".", color=GREY, ms=2.2)
    ax.set_title(f"a) Azimuth-Elevation Grid,\n{len(a) ** 2} Directions", fontsize=9, loc="left")
    ax.set_anchor("N")                                   # all three panels at the top: titles at one height
    ax = fig.add_subplot(gs[0, 1])
    px, py = laeap_pixels(np.radians(step))
    graticule(ax, lines=GREY)
    ax.plot(px, py, ".", color=MAGENTA, ms=2.2)
    ax.set_title(f"b) Equal-Area Grid,\n{len(px)} Directions", fontsize=9, loc="left")
    ax.set_anchor("N")
    ax = fig.add_subplot(gs[0, 2])
    ds = np.array([0.5, 1, 2, 3, 5, 7.5, 10])
    na = (180 / ds + 1) ** 2
    nl = np.array([len(laeap_pixels(np.radians(dd))[0]) for dd in ds])
    ax.loglog(ds, na, "o-", color=GREY, lw=1.4, ms=3, label="azimuth / elevation")
    ax.loglog(ds, nl, "o-", color=MAGENTA, lw=1.8, ms=3, label="equal-area map")
    ax.set_xticks([0.5, 1, 2, 5, 10]); ax.set_xticklabels(["0.5", "1", "2", "5", "10"])
    ax.set_xlabel("Resolution $\\delta$ ($^\\circ$)", fontsize=8); ax.set_ylabel("Directions to beamform", fontsize=8)
    ax.tick_params(labelsize=7); ax.legend(fontsize=9.5, loc="upper right", frameon=False)  # inside, above the lines
    ax.set_box_aspect(1)                                 # as tall as the two discs, so that the titles line up
    ax.set_ylim(150, 4e6)                                # room for the legend above the lines
    ax.set_title("c) Cost of One Image", fontsize=9, loc="left")
    ax.set_anchor("N")
    fig.savefig(FIG / "sampling.pdf"); plt.close(fig)
    return len(a), len(px)


# ------------------------------------------------------------------------------------------------ a real bat ear
# Left-ear HRTF of Phyllostomus discolor (BEM on the CT mesh, Bat ERTF Meshes dataset, Zenodo 10.5281/zenodo.23729269),
# as extracted for note 1: amp [az, el, f] on a 2.5 deg grid of the frontal hemisphere, 25-95 kHz. Read only.
HRTF_NPZ = HERE.parent / "16.2 - Why We Learn an HRTF With a Small MLP" / "data" / "pdisc_left_ertf_meshes.npz"
F_HRTF = [30.0, 50.0, 70.0, 90.0]
F_AZEL = [30.0, 50.0]
LOBE_DB = -6


def load_hrtf():
    d = np.load(HRTF_NPZ)
    return d["az"], d["el"], d["f_khz"], d["amp"].astype(float)


def hrtf_db(A, f, fk):
    """|H| at the nearest frequency, in dB relative to its own maximum at that frequency."""
    k = int(np.argmin(abs(f - fk)))
    return 20 * np.log10(np.maximum(A[:, :, k] / A[:, :, k].max(), 1e-6)), float(f[k])


def hrtf_stats(az, el, f, A):
    """Acoustic axis, solid angle of the -6 dB main lobe, its az/el map area, and the share of the energy at
    |el| > 60 deg, true (cos el weighted) and as the az/el map shows it."""
    AZ, EL = np.meshgrid(az, el, indexing="ij")
    w = np.cos(np.radians(EL))
    h = np.radians(az[1] - az[0])
    out = {}
    for fk in F_HRTF:
        M, fa = hrtf_db(A, f, fk)
        i, j = np.unravel_index(np.argmax(M), M.shape)
        lab, _ = ndimage.label(M > LOBE_DB)
        m = lab == lab[i, j]
        P, hi = 10 ** (M / 10), np.abs(EL) > 60
        out[fk] = dict(f=fa, az=float(az[i]), el=float(el[j]), omega=float(np.sum(w[m]) * h * h),
                       area=float(m.sum() * h * h), pole_true=float((w * P)[hi].sum() / (w * P).sum()),
                       pole_map=float(P[hi].sum() / P.sum()))
    return out


def fig_hrtf(az, el, f, A):
    fig = plt.figure(figsize=(6.4, 3.9))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.06], height_ratios=[1, 1.02], hspace=0.28, wspace=0.08)
    for c, fk in enumerate(F_HRTF):
        M, fa = hrtf_db(A, f, fk)
        X, Y, img = from_azel(M, az, el, n=301)
        ax = fig.add_subplot(gs[0, c])
        im = disk(ax, X, Y, img, VMIN, 0, CMAP)
        ax.contour(X, Y, np.nan_to_num(img, nan=-99), [LOBE_DB], colors=MAGENTA, linewidths=0.8)
        i, j = np.unravel_index(np.argmax(M), M.shape)
        px, py = laeap_xy(az[i], el[j]); ax.plot(px, py, "+", color="w", ms=6, mew=1.2)
        ax.set_title(f"{'abcd'[c]}) {fa:.0f} kHz", fontsize=9, loc="left")   # the caption names the map
    AZ, EL = np.meshgrid(az, el, indexing="ij")
    for c, fk in enumerate(F_AZEL):
        M, fa = hrtf_db(A, f, fk)
        ax = fig.add_subplot(gs[1, 2 * c:2 * c + 2])
        ax.pcolormesh(AZ, EL, M, cmap=CMAP, vmin=VMIN, vmax=0, shading="gouraud", rasterized=True)
        ax.contour(AZ, EL, M, [LOBE_DB], colors=MAGENTA, linewidths=0.8)
        i, j = np.unravel_index(np.argmax(M), M.shape)
        ax.plot(az[i], el[j], "+", color="w", ms=6, mew=1.2)
        azel_axes(ax)
        ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$, left $+$)", fontsize=8)
        if c == 0:
            ax.set_ylabel(r"Elevation $\varphi$ ($^\circ$)", fontsize=8)
        ax.set_title(f"{'ef'[c]}) {fa:.0f} kHz, Azimuth / Elevation", fontsize=9, loc="left")
    cax = fig.add_subplot(gs[:, -1])                    # as tall as the two rows of maps
    cb = fig.colorbar(im, cax=cax); cb.ax.set_title("dB", fontsize=8); cb.ax.tick_params(labelsize=7)
    fig.savefig(FIG / "hrtf.pdf"); plt.close(fig)


# ------------------------------------------------------------------------------------------------------- main
def main():
    apply()
    FIG.mkdir(exist_ok=True)
    fig_bp2d()
    fig_cells()
    import posing                     # the posing figure remade in the book style (6.4 v3 review)
    posing.main()
    na7, nl7 = fig_sampling()
    st = mainlobe_stats()
    hz = load_hrtf()
    fig_hrtf(*hz)
    hs = hrtf_stats(*hz)
    L = []

    def cmd(n, v):
        L.append("\\newcommand{\\" + n + "}{" + v + "}")

    # steered direction psi_0: theta_0, varphi_0, direction cosines u_0y, u_0z and off-axis angle zeta_0
    d0 = unit(*STEERS[1])
    cmd("steerAz", f"{STEERS[1][0]:.0f}"); cmd("steerEl", f"{STEERS[1][1]:.0f}")
    cmd("steerU", f"{d0[1]:.2f}"); cmd("steerV", f"{d0[2]:.2f}")
    cmd("steerT", f"{np.degrees(np.arccos(d0[0])):.0f}")
    # mainlobe statistics: solid angle in msr, map area / solid angle, elongation
    for k, nm in enumerate(("Bs", "St")):
        s = st[k]
        cmd("omega" + nm, f"{s['omega'] * 1e3:.0f}")
        cmd("omegaL" + nm, f"{s['area_laeap'] * 1e3:.0f}")
        cmd("ratioA" + nm, f"{s['area_azel'] / s['omega']:.2f}")
        cmd("ratioU" + nm, f"{s['area_uv'] / s['omega']:.2f}")
        cmd("ratioL" + nm, f"{s['area_laeap'] / s['omega']:.2f}")
        cmd("elongA" + nm, f"{s['el_azel']:.1f}")
        cmd("elongU" + nm, f"{s['el_uv']:.1f}")
        cmd("elongL" + nm, f"{s['el_laeap']:.1f}")
        cmd("sideTrue" + nm, f"{100 * s['side_true']:.0f}")
        cmd("sideAzel" + nm, f"{100 * s['side_azel']:.0f}")
        cmd("sideLaeap" + nm, f"{100 * s['side_laeap']:.0f}")
        cmd("poleTrue" + nm, f"{100 * s['pole_true']:.1f}")
        cmd("poleAzel" + nm, f"{100 * s['pole_azel']:.1f}")
    cmd("omegaGrowth", f"{st[1]['omega'] / st[0]['omega']:.1f}")
    cmd("cosT", f"{d0[0]:.2f}")
    cmd("invCosT", f"{1 / d0[0]:.1f}")                    # the first-order growth 1/cos(zeta_0) of chapter 6.2
    # cells: 15 deg cell at the horizon against one at the pole
    s15 = np.sin(np.radians(15)); sp = 1 - np.sin(np.radians(75))
    cmd("cellRatio", f"{s15 / sp:.1f}")
    cmd("cellHor", f"{np.radians(15) * s15 * 1e3:.0f}"); cmd("cellPole", f"{np.radians(15) * sp * 1e3:.1f}")
    # exaggeration factors 1/cos(el)
    for e, nm in ((30, "Thirty"), (60, "Sixty"), (80, "Eighty")):
        cmd("exag" + nm, f"{1 / np.cos(np.radians(e)):.2f}" if e == 30 else f"{1 / np.cos(np.radians(e)):.1f}")
    # pole strip: |el| > 60 deg
    cmd("mapFracSixty", f"{100 * 60 / 180:.0f}")
    cmd("solidFracSixty", f"{100 * (1 - np.sin(np.radians(60))):.0f}")
    # pole strip el > 80 deg
    cmd("mapFracEighty", f"{100 * 10 / 180:.1f}")
    cmd("solidFracEighty", f"{100 * (1 - np.sin(np.radians(80))) / 2:.2f}")
    # direction counts for 1 deg and 7.5 deg
    for dd, nm in ((1.0, "One"), (7.5, "Seven")):
        cmd("nAzel" + nm, f"{int((180 / dd + 1) ** 2):,}".replace(",", "{,}"))
        cmd("nLaeap" + nm, f"{len(laeap_pixels(np.radians(dd))[0]):,}".replace(",", "{,}"))
    nA1 = (180 + 1) ** 2; nL1 = len(laeap_pixels(np.radians(1.0))[0])
    cmd("nRatio", f"{nA1 / nL1:.2f}"); cmd("nSaved", f"{100 * (1 - nL1 / nA1):.0f}")
    cmd("piHalf", f"{np.pi / 2:.2f}")
    # radii at 30 deg and at 90 deg
    t30 = np.radians(30)
    cmd("rOrthoThirty", f"{np.sin(t30):.3f}"); cmd("rLaeapThirty", f"{2 * np.sin(t30 / 2):.3f}")
    cmd("rEquiThirty", f"{t30:.3f}")
    cmd("rDiffThirty", f"{100 * (2 * np.sin(t30 / 2) - np.sin(t30)) / np.sin(t30):.1f}")
    cmd("rimRadial", f"{np.cos(np.radians(45)):.2f}"); cmd("rimTangential", f"{1 / np.cos(np.radians(45)):.2f}")
    cmd("rimAspect", f"{1 / np.cos(np.radians(45)) ** 2:.0f}")
    cmd("thirtyRadial", f"{np.cos(np.radians(15)):.2f}"); cmd("thirtyTangential", f"{1 / np.cos(np.radians(15)):.2f}")
    cmd("rEquiNinety", f"{np.pi / 2:.2f}"); cmd("rLaeapNinety", f"{R2:.2f}")
    cmd("areaEquiRim", f"{np.pi / 2:.2f}"); cmd("areaStereoRim", f"{1 / np.cos(np.radians(45)) ** 4:.0f}")
    cmd("rStereoNinety", f"{2 * np.tan(np.radians(45)):.0f}")
    # the bat ear (P. discolor, left ear)
    f0, f1 = hz[2][0], hz[2][-1]
    cmd("hrtfFmin", f"{f0:.0f}"); cmd("hrtfFmax", f"{f1:.0f}"); cmd("hrtfLobeDb", f"$-${abs(LOBE_DB):.0f}")
    for fk, nm in zip(F_HRTF, ("A", "B", "C", "D")):
        s = hs[fk]
        cmd("hrtfF" + nm, f"{s['f']:.0f}")
        cmd("hrtfAz" + nm, f"{s['az']:g}"); cmd("hrtfEl" + nm, f"{s['el']:g}".replace("-", "$-$"))
        cmd("hrtfOmega" + nm, f"{s['omega']:.2f}"); cmd("hrtfRatio" + nm, f"{s['area'] / s['omega']:.2f}")
        cmd("hrtfPoleTrue" + nm, f"{100 * s['pole_true']:.1f}"); cmd("hrtfPoleMap" + nm, f"{100 * s['pole_map']:.1f}")
    cmd("hrtfNarrow", f"{hs[F_HRTF[0]]['omega'] / hs[F_HRTF[-1]]['omega']:.1f}")
    for fk, nm in zip(F_AZEL, ("A", "B")):
        cmd("hrtfPoleFactor" + nm, f"{hs[fk]['pole_map'] / hs[fk]['pole_true']:.1f}")
    # M. microtis posing figure (figures/posing.png, copied from the Medium post "Seven bat heads", images/03_posing.png):
    # these values are not computed here; they come from that post's make_images.py (posing(): flex -20, 0, +25 deg,
    # 40 kHz) and article.md ("moves the main lobe of the ear by up to 18 degrees at 40 kHz").
    cmd("postF", "40"); cmd("postFwd", "20"); cmd("postBack", "25"); cmd("postShift", "18")
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
