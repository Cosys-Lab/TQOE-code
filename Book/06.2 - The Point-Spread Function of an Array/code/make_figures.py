"""Figures and numbers for Note 12, "The Point-Spread Function of an Array". Writes figures/*.pdf and
figures/numbers.tex.

Notation as in Note 7 and the notes (pebm-notes skill): the sensor looks along +x, y is its left, z is up. N
microphones, index i, at (0, p_y(i), p_z(i)), on the y axis (line) or in the y-z plane (planar), centered on the
origin. A direction psi has azimuth theta and elevation varphi, unit vector u(psi), look direction psi_0, u0.
  psi_y(i) = sin(theta) cos(varphi) p_y(i),  psi_z(i) = sin(varphi) p_z(i),
  v_i(psi) = exp(j 2 pi / lambda (psi_y(i) + psi_z(i))),  w = v(psi_0) / N,
  B_psi0(psi) = |w^H v(psi)| = | (1/N) sum_i exp(j 2 pi f / c ((u_y - u0_y) p_y(i) + (u_z - u0_z) p_z(i))) |.

B depends on psi only through the direction cosines (u_y for a line, (u_y, u_z) for a plane), so the PSF is
shift-invariant in direction cosines and stretches by 1 / cos(zeta_0) in angle, radially away from broadside
(zeta_0 the off-axis angle of the look direction).

Narrowband, one frequency (40 kHz). Arrays: a uniform linear array (ULA) of 16 microphones and a 16 x 16 uniform
rectangular array (URA), both at d = 0.4 lambda (lambda/2 would put a grating lobe at the opposite endfire when the
ULA is steered to endfire). Last section only (built up to at the end): the real eRTIS layout (data/mic_coordinates.mat,
copied from note 11) over its call band, 20 to 80 kHz, as the incoherent mean of |B|^2 over the band.

Widths are -3 dB widths along great circles through the look direction: radial (through the boresight) and
tangential (perpendicular to it). They are reported only while the main lobe stays clear of the array axis (line) or
of the array plane (planar arrays, frontal hemisphere): beyond that the lobe merges with its own mirror image.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from laeap import R2, graticule, laeap_xy  # noqa: E402
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402
from frames import layout_axes, sensor_3d, crop_3d  # noqa: E402

FIG = HERE / "figures"
C = 343.0
F0 = 40e3
LAM = C / F0
N = 16                                     # microphones of the ULA (and along each side of the URA)
DSP = 0.4 * LAM                            # spacing d between neighboring microphones
APT = N * DSP                              # aperture D = N d of the line, and side of the square
BAND = np.linspace(20e3, 80e3, 61)
INK = "#252D32"
VMIN = -30
STEER = (0, 45, 65, 90)                    # steering angles of the line, deg from broadside
SCOLS = (MAGENTA, TEAL, AMBER, GREY)       # good (narrow, broadside) to bad (wide, endfire)
DEG = r"$^\circ$"


# ------------------------------------------------------------------ arrays and beampatterns
def line():
    y = (np.arange(N) - (N - 1) / 2) * DSP          # p_y(i) = (i - (N+1)/2) d
    return np.stack([y, np.zeros_like(y)], 1)


def square():
    g = (np.arange(N) - (N - 1) / 2) * DSP
    gy, gz = np.meshgrid(g, g)
    return np.stack([gy.ravel(), gz.ravel()], 1)


def ertis():
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    return m - m.mean(0)


def unit(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def offaxis(zeta, chi):
    """Unit vector u(psi) at off-axis angle zeta from x and angle chi around the boresight, in the YZ-plane from y
    towards z (chi = 0: towards +y, the left; chi = 90: up)."""
    t, p = np.radians(zeta), np.radians(chi)
    return np.array([np.cos(t), np.sin(t) * np.cos(p), np.sin(t) * np.sin(p)])


def power(pos, u, u0, freqs=(F0,)):
    """Mean of |B|^2 over freqs. pos [N, 2] holds (p_y(i), p_z(i)) in m, u [..., 3] the unit vectors u(psi)."""
    d = (u - u0)[..., 1:].reshape(-1, 2)
    P = np.zeros(d.shape[0])
    step = max(1, 2_000_000 // len(pos))                       # chunks of about 2e6 phase terms
    for i in range(0, len(d), step):
        ph = d[i:i + step] @ pos.T
        for f in freqs:
            P[i:i + step] += np.abs(np.exp(2j * np.pi * f / C * ph).mean(1)) ** 2
    return (P / len(freqs)).reshape(u.shape[:-1])


def lobe(ang, P, a0=None):
    """Edges (deg) of the contiguous -3 dB region of P (sampled at angles ang) around the look angle a0 (default: the
    maximum). Seeding at a0 keeps the search off the mirror image of the main lobe behind the array."""
    k = int(np.argmax(P)) if a0 is None else int(np.argmin(np.abs(ang - a0)))
    ok = P >= 0.5 * P[k]
    lo = k
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    hi = k
    while hi < len(P) - 1 and ok[hi + 1]:
        hi += 1
    return float(ang[lo]), float(ang[hi])


def cuts(pos, zeta0, chi=0.0, freqs=(F0,)):
    """Radial and tangential -3 dB widths (deg) of the PSF steered to off-axis angle zeta0 at angle chi around the boresight. The
    radial width is NaN once
    the lobe reaches 90 deg off axis (the array axis or plane), where it merges with its mirror image."""
    u0 = offaxis(zeta0, chi)
    t = np.linspace(zeta0 - 90, 180, 27001)
    lo, hi = lobe(t, power(pos, np.stack([offaxis(a, chi) for a in t]), u0, freqs), zeta0)
    wr = hi - lo if hi < 90 else np.nan
    e = np.array([0.0, -np.sin(np.radians(chi)), np.cos(np.radians(chi))])
    d = np.linspace(-90, 90, 18001)
    ut = np.cos(np.radians(d))[:, None] * u0 + np.sin(np.radians(d))[:, None] * e
    lo, hi = lobe(d, power(pos, ut, u0, freqs), 0.0)
    return wr, hi - lo


def endfire_width(pos):
    """Full -3 dB width of the line steered to endfire (+y), a cone around the array axis."""
    t = np.linspace(0, 180, 18001)
    lo, hi = lobe(t, power(pos, np.stack([unit(a, 0) for a in t]), unit(90, 0)), 90.0)
    return hi - lo


def u_width(pos):
    """-3 dB main-lobe width in direction cosine, broadside cut along y."""
    s = np.linspace(-0.5, 0.5, 20001)
    u = np.stack([np.sqrt(1 - s ** 2), s, np.zeros_like(s)], 1)
    lo, hi = lobe(s, power(pos, u, unit(0, 0)), 0.0)
    return hi - lo


# ------------------------------------------------------------------ figures
def align_title(fig, ref, ax):
    """Freeze the layout and stretch the box of `ax` upwards, so that its title sits at the height of the title of
    `ref` (titles in a row at one height, no empty band under the title; figure spacing pass 2026-11-24)."""
    fig.canvas.draw()
    fig.set_layout_engine("none")
    t_ref, t_ax = ref._left_title.get_window_extent(), ax._left_title.get_window_extent()
    p = ax.get_position()
    top = p.y1 + (t_ref.y0 - t_ax.y0) / fig.bbox.height
    ax.set_position([p.x0, p.y0, p.width, top - p.y0])


def fig_line(pos, du, end):
    """a) Polar beampatterns of the line steered to 0, 45, 65 and 90 deg. b) -3 dB width against steering angle."""
    # all figures are drawn at about their printed size, so that the uniform text sizes of plotstyle fit the layout
    fig = plt.figure(figsize=(6.4, 3.1), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15])
    ax = fig.add_subplot(gs[0, 0], projection="polar")
    th = np.linspace(-180, 180, 7201)
    u = np.stack([unit(a, 0) for a in th])
    for s, col in zip(STEER, SCOLS):
        P = power(pos, u, unit(s, 0))
        ax.plot(np.radians(th), np.maximum(10 * np.log10(np.maximum(P, 1e-9)), VMIN) - VMIN, color=col, lw=1.3,
                label=rf"${s}^\circ$")
    ax.set_theta_zero_location("N"); ax.set_theta_direction(1)              # x up, y (left) to the left
    ax.set_ylim(0, -VMIN); ax.set_yticks([10, 20, 30]); ax.set_yticklabels(["$-20$", "$-10$", "0 dB"], fontsize=7)
    ax.set_rlabel_position(305)
    ax.set_xticks(np.radians([0, 45, 90, 135, 180, 225, 270, 315]))
    ax.set_xticklabels([f"0{DEG} ($x$)", f"45{DEG}", f"90{DEG} ($y$)", f"135{DEG}", f"180{DEG}", "",
                        f"$-90${DEG}", ""], fontsize=8)
    ax.tick_params(axis="x", pad=6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=9.5, frameon=False,
              title="steered to", title_fontsize=9.5)
    ax.set_title(r"a) ULA, 16 at $d = 0.4\lambda$, 40 kHz", loc="left", fontsize=10, pad=14)

    ax = fig.add_subplot(gs[0, 1])
    s0 = np.linspace(0, 89, 179)
    wnum = np.array([cuts(pos, s)[0] for s in s0])
    approx = np.degrees(du / np.cos(np.radians(s0)))
    tc = np.degrees(np.arcsin(1 - du / 2))
    ax.axvspan(tc, 92, color="#eeeeee", lw=0, zorder=0)
    ax.text((tc + 90) / 2, 3, "lobe\nreaches\nthe axis", fontsize=7.5, color=INK, ha="center")
    ax.plot(s0, wnum, color=MAGENTA, lw=2, label="simulated")
    ok = s0 < tc + 4
    ax.plot(s0[ok], approx[ok], color=INK, lw=1.0, ls="--", label=r"$\Delta u / \cos\theta_0$")
    ax.plot(90, end, "o", color=GREY, ms=6, zorder=5)
    ax.annotate(rf"endfire: $2\arccos(1-\Delta u/2)$" + "\n" + rf"= {end:.0f}{DEG}", xy=(90, end), xytext=(55, end + 4),
                fontsize=8, color=INK, ha="right", arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
    for s, col in zip(STEER[:-1], SCOLS):
        ax.plot(s, np.interp(s, s0, wnum), "o", color=col, ms=5, zorder=5)
    ax.set_xlim(0, 92); ax.set_ylim(0, 55); ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax.set_xlabel(r"Steering angle $\theta_0$ ($^\circ$)"); ax.set_ylabel(r"$-3$ dB width ($^\circ$)")
    ax.legend(loc="center left", fontsize=9.5, frameon=False)
    ax.set_title("b) Width of the Main Lobe", loc="left", fontsize=10)
    align_title(fig, fig.axes[0], ax)
    fig.savefig(FIG / "line.pdf"); plt.close(fig)
    return s0, wnum, tc


def fig_sine(du):
    """Why: equal bands in u = sin(theta) map to wider bands in theta towards endfire."""
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    th = np.linspace(0, 90, 400)
    ax.plot(th, np.sin(np.radians(th)), color=INK, lw=1.4, zorder=5)
    out = {}
    for s, col in zip(STEER, SCOLS):
        u0 = np.sin(np.radians(s))
        lo, hi = max(-1.0, u0 - du / 2), min(1.0, u0 + du / 2)
        tlo, thi = np.degrees(np.arcsin(lo)), np.degrees(np.arcsin(hi))
        uu = np.linspace(lo, hi, 50)
        tt = np.degrees(np.arcsin(uu))
        ax.fill_betweenx(uu, np.full_like(uu, max(tlo, 0) * 0), tt, color=col, alpha=0.18, lw=0)   # u band
        ax.fill_between(tt, -0.1, uu, color=col, alpha=0.45, lw=0)                                 # its angles
        w = (thi - tlo) * (2 if s == 90 else 1) if s > 0 else 2 * thi
        w = round(w, 1)
        out[s] = w
        lab = rf"$\theta_0 = {s}^\circ$: {w:.1f}{DEG}" + (" (both sides of the axis)" if s == 90 else "")
        ax.plot([], [], color=col, lw=6, alpha=0.6, label=lab.replace(" (both sides of the axis)", "\n(both sides of the axis)"))
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9.5, frameon=False,
              title=r"$-3$ dB width", title_fontsize=9.5)
    ax.set_xlim(0, 92); ax.set_ylim(-0.1, 1.05)
    ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)"); ax.set_ylabel(r"$u_y = \sin\theta$")
    ax.text(16, 0.1, rf"every band is $\Delta u$ = {du:.3f} wide" + "\n" + "(the same PSF in direction cosines)",
            fontsize=8, color=INK)
    fig.savefig(FIG / "sine.pdf"); plt.close(fig)
    return out


def ortho_xy(u):
    """Orthographic map of the frontal hemisphere (direction cosines), seen from behind: (-u_y, u_z), radius 1."""
    return -u[..., 1], u[..., 2]


def lae_from_u(u):
    k = np.sqrt(2 / (1 + np.clip(u[..., 0], -1 + 1e-9, None)))
    return -k * u[..., 1], k * u[..., 2]


def grid_ortho(n):
    X, Y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    rho2 = X ** 2 + Y ** 2
    return X, Y, np.stack([np.sqrt(np.clip(1 - rho2, 0, 1)), -X, Y], -1), rho2 <= 1


def grid_laeap(n):
    X, Y = np.meshgrid(np.linspace(-R2, R2, n), np.linspace(-R2, R2, n))
    rho = np.hypot(X, Y)
    c = 2 * np.arcsin(np.clip(rho / 2, 0, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(rho > 0, np.sin(c) / rho, 1.0)
    return X, Y, np.stack([np.cos(c), -X * s, Y * s], -1), rho <= R2 + 1e-9


def rings(ax, proj, Rr, lr=True):
    """Rings of constant off-axis angle every 15 deg, the rim at 90 deg, and the two axes."""
    a = np.linspace(0, 2 * np.pi, 300)
    for t in (15, 30, 45, 60, 75, 90):
        uu = np.stack([np.full_like(a, np.cos(np.radians(t))), np.sin(np.radians(t)) * np.cos(a),
                       np.sin(np.radians(t)) * np.sin(a)], -1)
        ax.plot(*proj(uu), color=INK if t == 90 else "#c8c8c8", lw=0.8 if t == 90 else 0.5, zorder=0)
    ax.plot([-Rr, Rr], [0, 0], color="#c8c8c8", lw=0.5, zorder=0)
    ax.plot([0, 0], [-Rr, Rr], color="#c8c8c8", lw=0.5, zorder=0)
    if lr:
        ax.text(-Rr * 1.04, 0, "L", fontsize=7, color=INK, fontweight="bold", ha="right", va="center")
        ax.text(Rr * 1.04, 0, "R", fontsize=7, color=INK, fontweight="bold", ha="left", va="center")
    ax.set_aspect("equal"); ax.axis("off"); ax.grid(False)
    ax.set_xlim(-1.12 * Rr, 1.12 * Rr); ax.set_ylim(-1.05 * Rr, 1.05 * Rr)


STEER2D = [(0, 0)] + [(t, p) for t in (30, 50, 68) for p in range(0, 360, 45)]


def tcol(t):
    """Good-to-bad colors: straight ahead (narrowest) magenta, then 30 teal, 50 amber, 68 deg off axis grey."""
    return {0: MAGENTA, 30: TEAL, 50: AMBER}.get(t, GREY)


def fig_disc(lin, sq):
    """PSFs on the LAEAP disc: the line (cones) and the square (spots), steered to az 0 and to az 60, el 20."""
    X, Y, u, inside = grid_laeap(361)
    fig, axs = plt.subplots(1, 4, figsize=(6.2, 1.95), gridspec_kw=dict(wspace=0.04))
    looks = ((0, 0), (60, 20))
    for c, (pos, nm) in enumerate(((lin, "ULA"), (sq, "URA"))):
        for r, (az, el) in enumerate(looks):
            ax = axs[2 * c + r]
            P = np.where(inside, power(pos, u, unit(az, el)), np.nan)
            ax.pcolormesh(X, Y, 10 * np.log10(np.maximum(P, 1e-6)), cmap=CMAP, vmin=VMIN, vmax=0, shading="auto",
                          rasterized=True)
            graticule(ax, "w")
            ax.text(-1.25, 0.06, "L", fontsize=7, color="w", fontweight="bold")
            ax.text(1.25, 0.06, "R", fontsize=7, color="w", fontweight="bold", ha="right")
            ax.plot(*laeap_xy(az, el), "+", color="w", ms=8, mew=1.2)
            ax.set_title(f"{'abcd'[2 * c + r]}) {nm}, $\\psi_0 = ({az}^\\circ, {el}^\\circ)$", fontsize=8.5, loc="left")
    cax = axs[-1].inset_axes([1.05, 0.1, 0.05, 0.8])
    cb = fig.colorbar(axs[-1].collections[0], cax=cax); cb.ax.set_title("dB", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(FIG / "disc.pdf"); plt.close(fig)


def fig_maps(sq):
    """-3 dB regions of the URA steered over the hemisphere: a) direction cosines, b) LAEAP, c) widths."""
    fig = plt.figure(figsize=(6.4, 2.3))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.12, 1.0], wspace=0.3)
    n = 401
    for k, (proj, grid, Rr, title) in enumerate(((ortho_xy, grid_ortho, 1.0, "a) Direction Cosines"),
                                                  (lae_from_u, grid_laeap, R2, "b) LAEAP"))):
        ax = fig.add_subplot(gs[0, k])
        Xg, Yg, u, ins = grid(n)
        for t, p in STEER2D:
            P = np.where(ins, power(sq, u, offaxis(t, p)), 0)
            ax.contourf(Xg, Yg, P, levels=[0.5, 2], colors=[tcol(t)], alpha=0.8)
        rings(ax, proj, Rr)
        ax.set_anchor("N")                                # all three panels at the top: titles at one height
        ax.set_title(title, loc="left", fontsize=10)
    ax = fig.add_subplot(gs[0, 3])
    th = np.linspace(0, 89, 90)
    wr, wt = np.array([cuts(sq, t) for t in th]).T
    tc = np.degrees(np.arcsin(1 - u_width(sq) / 2))
    ax.axvspan(tc, 92, color="#eeeeee", lw=0, zorder=0)
    ax.plot(th, wr, color=MAGENTA, lw=2, label="radial")
    ax.plot(th, wt, color=TEAL, lw=2, label="tangential")
    ok = th < tc + 4
    ax.plot(th[ok], wt[0] / np.cos(np.radians(th[ok])), color=INK, ls="--", lw=1.0, label=r"$1/\cos\zeta_0$ law")
    ax.set_xlim(0, 92); ax.set_ylim(0, 45); ax.set_xticks([0, 30, 60, 90])   # room for the legend
    ax.set_xlabel(r"Off-axis angle $\zeta_0$ ($^\circ$)"); ax.set_ylabel(r"$-3$ dB width ($^\circ$)")
    ax.legend(fontsize=9.5, frameon=False, loc="upper left", handlelength=1.4)   # inside, above the curves
    ax.set_box_aspect(1)                                  # as tall as the two discs
    ax.set_anchor("N")
    ax.set_title(r"c) URA, 16 $\times$ 16", loc="left", fontsize=10)
    fig.savefig(FIG / "maps.pdf"); plt.close(fig)
    return th, wr, wt, tc


def fig_ertis(er):
    """The eRTIS layout over its call band: -3 dB regions steered over the hemisphere (LAEAP), and the widths."""
    fig = plt.figure(figsize=(6.4, 2.8), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.3])
    ax = fig.add_subplot(gs[0, 0])
    Xg, Yg, u, ins = grid_laeap(301)
    for t, p in STEER2D:
        P = np.where(ins, power(er, u, offaxis(t, p), BAND[::2]), 0)
        ax.contourf(Xg, Yg, P, levels=[0.5, 2], colors=[tcol(t)], alpha=0.8)
    rings(ax, lae_from_u, R2)
    ax.set_title("a) eRTIS, 20 to 80 kHz (LAEAP)", loc="left", fontsize=10)
    ax = fig.add_subplot(gs[0, 1])
    th = np.linspace(0, 88, 45)
    out = {}
    for p, col, lab in ((0, MAGENTA, "steered left"), (90, TEAL, "steered up")):
        wr, wt = np.array([cuts(er, t, p, BAND) for t in th]).T
        ax.plot(th, wr, color=col, lw=2, label=f"{lab}, radial")
        ax.plot(th, wt, color=col, lw=1.2, ls="--", label=f"{lab}, tangential")
        out[p] = (wr, wt)
    ax.set_xlim(0, 90); ax.set_ylim(0, 40); ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax.set_xlabel(r"Off-axis angle $\zeta_0$ ($^\circ$)"); ax.set_ylabel(r"$-3$ dB width ($^\circ$)")
    ax.legend(fontsize=9.5, frameon=False, loc="upper left")
    ax.set_title("b) Widths, Broadband", loc="left", fontsize=10)
    fig.savefig(FIG / "ertis.pdf"); plt.close(fig)
    return th, out


def triad(ax, x0=0.0, y0=0.0, L=0.8, lw=2.0):
    """The sensor in a top view (x up the page, y to the left): dot, x (magenta) and y (teal)."""
    ax.annotate("", xy=(x0, y0 + L), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=lw))
    ax.annotate("", xy=(x0 - L, y0), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=lw))
    ax.plot(x0, y0, "o", color=INK, ms=4, zorder=8)


def fig_frame(lin, sq):
    """a) The sensor frame with a direction psi (azimuth theta, elevation varphi), the array in the YZ plane. b) The ULA
    and c) the URA, seen from behind the sensor (p_y positive to the left)."""
    fig = plt.figure(figsize=(6.4, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 1], wspace=0.3)
    ax = fig.add_subplot(gs[0], projection="3d", computed_zorder=False)
    sensor_3d(ax, sq, fs=10, s=1.2)   # the shared drawing of the book's frame (common/frames.py)
    crop_3d(ax)                       # the figure ends at the drawing, not at the mostly empty 3D box
    for k, (pos, nm, col) in enumerate(((lin, "b) ULA, 16 Microphones", MAGENTA),
                                        (sq, r"c) URA, 16 $\times$ 16", TEAL)), start=1):
        ax = fig.add_subplot(gs[k])
        ax.plot(pos[:, 0] * 1e3, pos[:, 1] * 1e3, "o", color=col, ms=2.4 if k == 2 else 3.5, mec="none")
        layout_axes(ax, 32, fs=9, ylabel=(k == 1))
        ax.set_xticks([-25, 0, 25]); ax.set_yticks([-25, 0, 25]); ax.tick_params(labelsize=8)
        if k != 1:
            ax.set_yticklabels([])
        ax.set_title(nm, loc="left", fontsize=10)
    fig.text(0.02, ax.get_position().y1 + 0.02, "a) The Sensor Frame", fontsize=10, ha="left", va="bottom")
    fig.savefig(FIG / "frame.pdf"); plt.close(fig)


def fig_projection(lin):
    """Top row: a plane wave reaching the ULA from broadside and from 60 deg, with the projected aperture D cos(theta_0).
    Bottom row: the resulting PSF in azimuth, with its -3 dB width."""
    fig = plt.figure(figsize=(6.4, 4.2), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1])
    ys = np.linspace(-3.5, 3.5, 8)                                       # drawing units, +y to the left
    out = {}
    for c, t0 in enumerate((0, 60)):
        ax = fig.add_subplot(gs[0, c])
        th = np.radians(t0)
        uu = np.array([-np.sin(th), np.cos(th)])                         # u in page coordinates (left = -page x)
        tv = np.array([uu[1], -uu[0]])
        for k in range(1, 5):
            c0 = uu * (1.2 + 0.9 * k)
            ax.plot(*np.c_[c0 - 7 * tv, c0 + 7 * tv], color=GREY, lw=0.8, alpha=0.7)
        ax.annotate("", xy=uu * 1.3, xytext=uu * 3.4, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3))
        ax.text(*(uu * 3.6 + np.array([0.15, 0.1])), "plane wave", fontsize=8, color=INK, ha="center",
                bbox=dict(fc="white", ec="none", pad=0.4), zorder=6)
        ax.plot(-ys, 0 * ys, "o", color=MAGENTA, ms=4, zorder=5)
        # projection of the aperture onto the wavefront through the centre
        e0, e1 = np.array([-ys[0], 0.0]), np.array([-ys[-1], 0.0])
        p0, p1 = (e0 @ tv) * tv, (e1 @ tv) * tv
        shift = -uu * 0.9
        ax.plot(*np.c_[p0 + shift, p1 + shift], color=AMBER, lw=4, solid_capstyle="butt", zorder=4)
        for e, p in ((e0, p0), (e1, p1)):
            ax.plot(*np.c_[e, p + shift], color=AMBER, lw=0.8, ls=":")
        mid = (p0 + p1) / 2 + shift - uu * 0.3
        ax.text(*mid, r"$D$" if t0 == 0 else r"$D\cos\theta_0$", color=INK, fontsize=10, ha="center", va="top",
                bbox=dict(fc="white", ec="none", pad=0.3), zorder=6)
        triad(ax, 4.2, -2.9, L=1.4)
        ax.set_xlim(-5.2, 5.2); ax.set_ylim(-3.2, 5.0); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(rf"{'ab'[c]}) Plane Wave From $\theta_0 = {t0}^\circ$", loc="left", fontsize=10)
        ax = fig.add_subplot(gs[1, c])
        tg = np.linspace(-90, 90, 18001)
        P = power(lin, np.stack([unit(a, 0) for a in tg]), unit(t0, 0))
        lo, hi = lobe(tg, P, t0)
        out[t0] = hi - lo
        ax.axvspan(lo, hi, color=AMBER, alpha=0.3, lw=0)
        ax.plot(tg, 10 * np.log10(np.maximum(P, 1e-6)), color=MAGENTA, lw=1.3)
        if hi + 3 < 60:                                       # the width label right of the lobe, or left of it
            ax.text(hi + 3, -8, rf"{hi - lo:.1f}{DEG}", fontsize=9, color=INK)
        else:                                                 # when it would run over the right edge
            ax.text(lo - 3, -8, rf"{hi - lo:.1f}{DEG}", fontsize=9, color=INK, ha="right")
        ax.set_xlim(-90, 90); ax.set_ylim(-30, 2); ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
        ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)")
        if c == 0:
            ax.set_ylabel("PSF (dB)")
        ax.set_title(f"{'cd'[c]}) The Resulting PSF", loc="left", fontsize=10)
    fig.savefig(FIG / "projection.pdf"); plt.close(fig)
    return out


def fig_cuts(lin, sq):
    """PSFs looking straight ahead, cut in azimuth and in elevation: a) the ULA, b) the URA."""
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True, layout="constrained")
    a = np.linspace(-90, 90, 3601)
    for ax, pos, nm in zip(axs, (lin, sq), ("a) ULA", "b) URA")):
        Paz = power(pos, np.stack([unit(t, 0) for t in a]), unit(0, 0))
        Pel = power(pos, np.stack([unit(0, e) for e in a]), unit(0, 0))
        ax.plot(a, 10 * np.log10(np.maximum(Paz, 1e-6)), color=MAGENTA, lw=1.4, label=r"azimuth cut ($\varphi = 0$)")
        ax.plot(a, 10 * np.log10(np.maximum(Pel, 1e-6)), color=TEAL, lw=1.8, ls="--",
                label=r"elevation cut ($\theta = 0$)")
        ax.set_xlim(-90, 90); ax.set_ylim(-30, 3); ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
        ax.set_xlabel(r"Azimuth $\theta$ or elevation $\varphi$ ($^\circ$)")
        ax.set_title(nm + ", Looking Straight Ahead", loc="left", fontsize=10)
    axs[0].set_ylabel("PSF (dB)")
    axs[0].text(50, -3, "flat: no resolution\nin elevation", color=TEAL, fontsize=8, ha="center", va="top",
                bbox=dict(fc="white", ec="none", pad=0.5))
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=9.5, frameon=False)
    fig.savefig(FIG / "cuts.pdf"); plt.close(fig)


def fig_image(er):
    """A simulated 2D sonar image (top view) of equal point reflectors: the eRTIS layout in the horizontal plane
    (p_y only), the broadband PSF in azimuth over 20 to 80 kHz, and a range blur drawn wider than real for
    visibility."""
    targets = [(2.0, 0), (2.0, 35), (2.0, 65), (2.0, 82), (3.4, -15), (3.4, -45), (3.4, -70), (1.2, -30), (4.3, 20)]
    ra = np.linspace(0.05, 5.0, 700)
    az = np.linspace(-90, 90, 1441)
    pos = np.c_[er[:, 0], 0 * er[:, 0]]
    look = np.stack([unit(a, 0) for a in az])
    img = np.zeros((len(ra), len(az)))
    sig = 0.02
    for r, t in targets:
        A = power(pos, look, unit(t, 0), BAND)                          # symmetric in look and source direction
        img += np.exp(-0.5 * ((ra[:, None] - r) / sig) ** 2) * A[None, :]
    R, T = np.meshgrid(ra, np.radians(az), indexing="ij")
    X, Y = R * np.cos(T), R * np.sin(T)
    fig, ax = plt.subplots(figsize=(3.9, 2.3))
    im = ax.pcolormesh(-Y, X, 10 * np.log10(np.maximum(img, 1e-6)), cmap=CMAP, vmin=-30, vmax=0, shading="auto",
                       rasterized=True)
    for r, t in targets:
        ax.plot(-r * np.sin(np.radians(t)), r * np.cos(np.radians(t)), "o", mfc="none", mec="w", ms=9, mew=0.8)
    triad(ax, 0, 0, L=0.7)
    ax.set_aspect("equal"); ax.set_xlim(-5.1, 5.1); ax.set_ylim(-0.3, 5.1)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_xlabel(r"$y$ (m), left $\leftarrow$"); ax.set_ylabel("$x$ (m), forward")   # as common/frames.py
    ax.set_xticklabels(["4", "2", "0", "$-2$", "$-4$"])
    ax.grid(False)
    cax = ax.inset_axes([1.03, 0, 0.035, 1])                          # as tall as the image
    cb = fig.colorbar(im, cax=cax); cb.ax.set_title("dB", fontsize=8)
    print_lines(fig).savefig(FIG / "image.pdf"); plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    apply()
    FIG.mkdir(exist_ok=True)
    lin, sq, er = line(), square(), ertis()
    fig_frame(lin, sq)
    proj = fig_projection(lin)
    fig_cuts(lin, sq)
    fig_image(er)
    du = u_width(lin)
    end = endfire_width(lin)
    s0, wnum, tc = fig_line(lin, du, end)
    sine = fig_sine(du)
    fig_disc(lin, sq)
    th, wr, wt, tcs = fig_maps(sq)
    the, ew = fig_ertis(er)

    L = []

    def cmd(n, v):
        if v.startswith("-") and v[1:2].isdigit():
            v = "$-$" + v[1:]
        L.append("\\newcommand{\\" + n + "}{" + v + "}")
    cmd("wProjZero", f"{proj[0]:.1f}"); cmd("wProjSixty", f"{proj[60]:.1f}")
    cmd("lamF", f"{LAM * 1e3:.1f}"); cmd("dEl", f"{DSP * 1e3:.1f}"); cmd("apD", f"{APT * 1e3:.0f}")
    cmd("du", f"{du:.3f}"); cmd("duTheory", f"{0.886 * LAM / APT:.3f}")
    for s, n in zip(STEER[:-1], ("Zero", "FortyFive", "SixtyFive")):
        cmd("wLine" + n, f"{np.interp(s, s0, wnum):.1f}")
    cmd("wEnd", f"{end:.0f}"); cmd("thetaC", f"{tc:.0f}")
    cmd("ratioEnd", f"{end / np.interp(0, s0, wnum):.0f}")
    for t, n in ((0, "Zero"), (30, "Thirty"), (50, "Fifty"), (60, "Sixty"), (65, "SixtyFive")):
        cmd("wR" + n, f"{np.interp(t, th, wr):.1f}"); cmd("wT" + n, f"{np.interp(t, th, wt):.1f}")
        cmd("rat" + n, f"{np.interp(t, th, wr) / np.interp(t, th, wt):.1f}")
        cmd("inv" + n, f"{1 / np.cos(np.radians(t)):.1f}")
    cmd("thetaCsq", f"{tcs:.0f}")
    for p, k in ((0, "Az"), (90, "El")):
        wr_, wt_ = ew[p]
        w0 = np.radians(wr_[0])
        cmd(f"e{k}Last", f"{np.degrees(np.arcsin(1 - np.sin(w0 / 2))):.0f}")
        for t, n in ((0, "Zero"), (45, "FortyFive"), (60, "Sixty")):
            cmd(f"e{k}R{n}", f"{np.interp(t, the, wr_):.1f}"); cmd(f"e{k}T{n}", f"{np.interp(t, the, wt_):.1f}")
    cmd("eW", f"{np.ptp(er[:, 0]) * 1e3:.0f}"); cmd("eH", f"{np.ptp(er[:, 1]) * 1e3:.0f}")
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
