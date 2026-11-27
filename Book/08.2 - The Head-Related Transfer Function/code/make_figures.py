"""Figures and numbers for book note 12.2, "The Head-Related Transfer Function". Writes figures/*.pdf and
figures/numbers.tex.

All bat data are BEM simulations of the Bat ERTF Meshes dataset (J. Steckel, Zenodo 10.5281/zenodo.23729269), reduced
by code/extract_ertf.py into data/ertf_reduced.npz and data/sh_order.npz. Built up from simple to complex:
  1. message: the left ear of P. discolor on LAEAP discs at three frequencies, and the spectrum it gives an echo from
     three directions,
  2. horizontal: one frequency in the horizontal plane (a level is ambiguous), the level difference between two
     frequencies (the unknown echo level cancels), and the whole band against azimuth,
  3. head: the head mesh with ears and nostrils, and ear, emitter and two-way ERTF on LAEAP discs,
  4. species: the left ears and emitters of the seven species,
  5. elevation: the spectrum against elevation in the median plane (moving notches),
  6. measure: impulse responses (what an in-ear measurement records) and the spherical-harmonic degree an HRTF needs,
  7. info: spectral distance maps per band and the Cramer-Rao bound on direction per 10 kHz band, seven species,
  8. ertis: the eRTIS (data/mic_coordinates.mat, copied from note 12) against one and two bat ears, 20 to 80 kHz.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401
from laeap import disk, from_azel, laeap_grid, laeap_xy  # noqa: E402
from frames import layout_axes  # noqa: E402

CMAP_R = CMAP.reversed()
FIG = HERE / "figures"
DATA = HERE / "data"
C = 343.0
INK = "#252D32"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)
NUM = {}
SPECIES = ["pdisc", "mmicr", "mmacr", "rrouxi", "rform", "efusc", "mdaub"]
NAMES = {"pdisc": "P. discolor", "mmicr": "M. microtis", "mmacr": "M. macrophyllum", "rrouxi": "R. rouxii",
         "rform": "R. formosae", "efusc": "E. fuscus", "mdaub": "M. daubentonii"}
FLOOR = -30.0        # dB re the maximum at each frequency: levels below are clipped (deep notches, noise)
SIGMA_G = 1.0        # dB, level error per frequency channel
CH = 2.0             # kHz, width of one independent frequency channel
DIRS = [(30.0, 0.0), (30.0, -30.0), (-30.0, 0.0)]   # the three directions of the message figure (theta, phi)
PSI1 = (30.0, 0.0)   # target of the distance maps


def num(name, value, fmt="{:.0f}"):
    s = value if isinstance(value, str) else fmt.format(value)
    NUM[name] = s.replace("-", "$-$") if s.startswith("-") else s


def legend_below(fig, handles, labels, ncol=4, y=0.0):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **LEG)


# ----------------------------------------------------------------------------------------------------- data
D = np.load(DATA / "ertf_reduced.npz")
SH = np.load(DATA / "sh_order.npz")


def ear(sp, which="L"):
    """Level in dB re free field, [az, el, f] on the frontal hemisphere (2.5 deg), and az, el, f (kHz)."""
    return D[f"{sp}_{which}"].astype(float), D[f"{sp}_az"], D[f"{sp}_el"], D[f"{sp}_f"]


def at(sp, fk, which="L10"):
    """Level map [az, el] at the 10 kHz step nearest to fk."""
    f = D[f"{sp}_f10"]
    k = int(np.argmin(abs(f - fk)))
    return D[f"{sp}_{which}"][:, :, k].astype(float), float(f[k])


def rel(M):
    """Relative to its own maximum, clipped at FLOOR."""
    return np.maximum(M - M.max(), FLOOR)


def idx(az, el, a, e):
    return int(np.argmin(abs(az - a))), int(np.argmin(abs(el - e)))


def disc(ax, M, az, el, vmin=FLOOR, vmax=0, cmap=CMAP, n=241, lines="w"):
    X, Y, img = from_azel(M, az, el, n=n)
    return disk(ax, X, Y, img, vmin, vmax, cmap, lines=lines), (X, Y, img)


def mark(ax, a, e, **kw):
    px, py = laeap_xy(np.array(a), np.array(e))
    ax.plot(px, py, **kw)


def colorbar(fig, im, host, label="dB", ticks=None, ref=None):
    """Color bar in the slot `host`. With `ref` (a disc axes or a list of them), as tall as those discs (figure
    pass 2026-11-24: color bars as tall as their panel; the disc of radius sqrt 2 fills 0.962 of its +-1.47 box)."""
    host.axis("off")
    if ref is not None:
        refs = ref if isinstance(ref, (list, tuple)) else [ref]
        for r in refs:
            r.apply_aspect()
        y0 = min(r.get_position().y0 for r in refs)
        y1 = max(r.get_position().y1 for r in refs)
        h1 = refs[0].get_position().height
        y0, y1 = y0 + 0.019 * h1, y1 - 0.019 * h1
        hp = host.get_position()
        host.set_position([hp.x0, y0, hp.width, y1 - y0])
        cax = host.inset_axes([0.0, 0.0, 1.0, 1.0])
    else:
        cax = host.inset_axes([0.0, 0.18, 1.0, 0.64])
    cb = fig.colorbar(im, cax=cax, ticks=ticks)
    cb.ax.set_title(label, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    return cb


def band_levels(G, f, lo, hi):
    """Clipped relative levels of the channels in [lo, hi] kHz: [az, el, n_f]."""
    k = (f >= lo - 1e-9) & (f <= hi + 1e-9)
    R = G[:, :, k] - G[:, :, k].max(axis=(0, 1), keepdims=True)
    return np.maximum(R, FLOOR)


def spectral_distance(R, i, j):
    """rms difference (dB) between the band spectrum at every direction and at (i, j), after removing the mean
    difference over the band (the unknown echo level)."""
    d = R - R[i, j][None, None, :]
    d = d - d.mean(-1, keepdims=True)
    return np.sqrt((d ** 2).mean(-1))


def crb_map(R, az, el):
    """Cramer-Rao bound (deg, rms over both angles) on the direction from the levels R [az, el, n_f], each with an
    independent error of SIGMA_G dB and an unknown common offset (the echo level)."""
    h = np.radians(az[1] - az[0])
    cosel = np.cos(np.radians(el))[None, :, None]
    ga = np.gradient(R, h, axis=0) / np.maximum(cosel, 1e-3)     # dB per rad, along the azimuth circle
    ge = np.gradient(R, h, axis=1)                               # dB per rad, in elevation
    ga = ga - ga.mean(-1, keepdims=True)
    ge = ge - ge.mean(-1, keepdims=True)
    Jaa, Jee, Jae = (ga * ga).sum(-1), (ge * ge).sum(-1), (ga * ge).sum(-1)
    det = Jaa * Jee - Jae ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        tr = np.where(det > 0, (Jaa + Jee) / det, np.inf)
    return np.degrees(SIGMA_G * np.sqrt(tr))


def offaxis_mask(az, el, zmax=60.0):
    AZ, EL = np.meshgrid(az, el, indexing="ij")
    cz = np.cos(np.radians(AZ)) * np.cos(np.radians(EL))
    return cz >= np.cos(np.radians(zmax))


def solid_angle(mask, az, el):
    h = np.radians(az[1] - az[0])
    w = np.cos(np.radians(el))[None, :] * h * h
    return float((w * mask).sum())


# --------------------------------------------------------------------------------------------- 1. message
def fig_message():
    G, az, el, f = ear("pdisc")
    fks = [30.0, 50.0, 80.0]
    # two rows (Jan, review 8.2 v2: the plot sizes did not match): three equal discs on top, the spectra below
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.06], height_ratios=[1, 0.95], wspace=0.08, hspace=0.32)
    marks = [dict(marker="o", color=MAGENTA), dict(marker="s", color=TEAL), dict(marker="^", color=AMBER)]
    for c, fk in enumerate(fks):
        k = int(np.argmin(abs(f - fk)))
        ax = fig.add_subplot(gs[0, c])
        im, _ = disc(ax, rel(G[:, :, k]), az, el)
        for (a, e), m in zip(DIRS, marks):
            mark(ax, a, e, ms=6, mec="w", mew=0.8, ls="none", **m)
        ax.set_title(f"{'abc'[c]}) {f[k]:.0f} kHz", fontsize=9, loc="left")
    cax = fig.add_subplot(gs[0, 3])
    colorbar(fig, im, cax, ref=ax)
    ax = fig.add_subplot(gs[1, :3])
    for (a, e), m in zip(DIRS, marks):
        i, j = idx(az, el, a, e)
        ax.plot(f, G[i, j], color=m["color"], lw=1.3,
                label=rf"$\theta = {a:.0f}^\circ$, $\varphi = {e:.0f}^\circ$".replace("-", r"-"))
        ax.plot(f[::10], G[i, j, ::10], ls="none", marker=m["marker"], color=m["color"], ms=3.5, mec="w", mew=0.5)
    for fk in fks:
        ax.axvline(fk, color=GREY, lw=0.6, ls=":")
    ax.set_xlabel(r"Frequency $f$ (kHz)", fontsize=9)
    ax.set_ylabel(r"Level $G_L(f, \psi)$ (dB)", fontsize=9)
    ax.set_title("d) Spectrum of One Echo", fontsize=9, loc="left")
    ax.tick_params(labelsize=8)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 9, hi)                       # room for the legend under the curves
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="lower left")
    fig.savefig(FIG / "message.pdf")
    plt.close(fig)
    # numbers: spread between the three spectra
    S = np.array([G[idx(az, el, a, e)] for a, e in DIRS])
    num("msgFmax", f[-1])
    k50 = int(np.argmin(abs(f - 50)))
    num("msgSpreadFifty", S[:, k50].max() - S[:, k50].min())
    num("msgPeakA", S[0].max(), "{:.0f}")
    num("msgPeakAf", f[int(np.argmax(S[0]))])


# ------------------------------------------------------------------------------------------ 2. horizontal
def fig_horizontal():
    G, az, el, f = ear("pdisc")
    j0 = int(np.argmin(abs(el)))
    fks = [30.0, 50.0, 80.0]
    cols = [MAGENTA, TEAL, AMBER]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw=dict(width_ratios=[1, 1, 1.15], wspace=0.42))
    ax = axs[0]
    for fk, c in zip(fks, cols):
        k = int(np.argmin(abs(f - fk)))
        ax.plot(az, G[:, j0, k], color=c, lw=1.2, label=f"{f[k]:.0f} kHz")
    k1 = int(np.argmin(abs(f - fks[1])))
    lev = G[:, j0, k1]
    target = np.interp(0.0, az, lev) + 1e-6
    ax.axhline(target, color=INK, lw=0.6, ls="--")
    cross = np.where(np.diff(np.sign(lev - target)) != 0)[0]
    xs = [az[c0] + (target - lev[c0]) * (az[c0 + 1] - az[c0]) / (lev[c0 + 1] - lev[c0]) for c0 in cross]
    ax.plot(xs, [target] * len(xs), "v", color=INK, ms=4, ls="none")
    ax.set_xlim(-90, 90); ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)", fontsize=9)
    ax.set_ylabel(r"Level $G_L$ (dB)", fontsize=9)
    ax.set_title("a) One Frequency", fontsize=9, loc="left")
    ax.legend(loc="lower right", ncol=1, fontsize=8, frameon=False, handlelength=1.4, borderaxespad=0.2,
              labelspacing=0.25)
    num("horCross", len(xs))
    num("horCrossList", ", ".join(f"{x:.0f}" for x in xs))
    num("horTarget", target, "{:.1f}")
    # b) level difference between two frequencies
    ax = axs[1]
    ka, kb = int(np.argmin(abs(f - fks[0]))), int(np.argmin(abs(f - fks[2])))
    dl = G[:, j0, kb] - G[:, j0, ka]
    ax.plot(az, dl, color=INK, lw=1.2, label=f"{f[kb]:.0f} kHz $-$ {f[ka]:.0f} kHz")
    ax.set_xlim(-90, 90); ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)", fontsize=9)
    ax.set_ylabel("Level difference (dB)", fontsize=9)
    ax.set_title("b) Two Frequencies", fontsize=9, loc="left")
    ax.set_ylim(dl.min() - 2, dl.max() + 7)
    ax.legend(loc="upper right", fontsize=8, frameon=False, handlelength=1.4, borderaxespad=0.2)
    # c) whole band
    ax = axs[2]
    R = G[:, j0, :] - G[:, j0, :].max(0, keepdims=True)
    im = ax.pcolormesh(az, f, np.maximum(R, FLOOR).T, cmap=CMAP, vmin=FLOOR, vmax=0, shading="gouraud",
                       rasterized=True)
    ax.set_xlim(-90, 90); ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)", fontsize=9)
    ax.set_ylabel(r"Frequency $f$ (kHz)", fontsize=9)
    ax.set_title("c) The Whole Band", fontsize=9, loc="left")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.03)
    cb.ax.tick_params(labelsize=7); cb.ax.set_title("dB", fontsize=8)
    for a in axs:
        a.tick_params(labelsize=8)
    fig.savefig(FIG / "horizontal.pdf")
    plt.close(fig)
    num("horFa", f[ka]); num("horFb", f[k1]); num("horFc", f[kb])
    num("horDiffRange", dl.max() - dl.min())


# ------------------------------------------------------------------------------------------------ 3. head
def render_mesh(ax, V, F, view):
    """Flat-shaded mesh with a fixed light, V in mm."""
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = np.array([0.6, 0.5, 0.6]); light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.clip(n @ light, 0, 1)
    base = np.array([0.80, 0.78, 0.76])
    pc = Poly3DCollection(tri, facecolors=base[None, :] * shade[:, None], edgecolors="none", linewidths=0)
    pc.set_rasterized(True)
    pc.set_zorder(1)
    ax.add_collection3d(pc)
    r = np.abs(V).max() * 0.62
    ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_zlim(-r, r)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(*view)
    ax.set_axis_off()


def fig_head():
    V = D["pdisc_verts"] * 1e3
    F = D["pdisc_faces"]
    el_ = D["pdisc_ear_left"] * 1e3
    er_ = D["pdisc_ear_right"] * 1e3
    nos = D["pdisc_nostrils"] * 1e3
    fig = plt.figure(figsize=(7.2, 2.35))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.35, 1, 1, 1, 0.07], wspace=0.1)
    ax = fig.add_subplot(gs[0, 0], projection="3d", computed_zorder=False)
    render_mesh(ax, V, F, (14, 18))
    for p, c in ((el_, MAGENTA), (er_, TEAL)):
        ax.scatter([p[0]], [p[1]], [p[2]], color=c, s=26, depthshade=False, edgecolor=INK, lw=0.4, zorder=10)
    ax.scatter(nos[:, 0], nos[:, 1], nos[:, 2], color=AMBER, s=16, marker="s", depthshade=False, edgecolor=INK,
               lw=0.4, zorder=10)
    L = 14
    for v, c in (((L, 0, 0), MAGENTA), ((0, L, 0), TEAL), ((0, 0, L), GREY)):
        ax.plot([0, v[0]], [0, v[1]], [0, v[2]], color=c, lw=1.4, zorder=11)
    ax.text(L * 1.15, 0, 0, "$x$", color=MAGENTA, fontsize=8)
    ax.text(0, L * 1.15, 0, "$y$", color=TEAL, fontsize=8)
    ax.text(0, 0, L * 1.1, "$z$", color=GREY, fontsize=8)
    ax.set_title("a) Head Mesh", fontsize=9, loc="left")
    fk = 50.0
    Le, f0 = at("pdisc", fk, "L10")
    Em, _ = at("pdisc", fk, "E10")
    az, el = D["pdisc_az"], D["pdisc_el"]
    for c, (M, t) in enumerate(((Le, "b) Left Ear"), (Em, "c) Emitter"), (Le + Em, "d) Two-Way ERTF"))):
        a = fig.add_subplot(gs[0, c + 1])
        im, _ = disc(a, rel(M), az, el)
        a.set_title(t, fontsize=9, loc="left")
        i, j = np.unravel_index(np.argmax(M), M.shape)
        mark(a, az[i], el[j], marker="+", color="w", ms=6, mew=1.2)
        num(f"headAz{'LET'[c]}", az[i]); num(f"headEl{'LET'[c]}", el[j])
        num(f"headMax{'LET'[c]}", M.max(), "{:.0f}")
    colorbar(fig, im, fig.add_subplot(gs[0, 4]), ref=a)
    handles = [Line2D([], [], marker="o", color=MAGENTA, ls="none", ms=5), Line2D([], [], marker="o", color=TEAL,
               ls="none", ms=5), Line2D([], [], marker="s", color=AMBER, ls="none", ms=5)]
    legend_below(fig, handles, ["left ear (receiver patch)", "right ear", "nostrils (emitter patches)"], ncol=3,
                 y=0.15)
    # panel a's title at the height of the disc titles (figure pass 2026-11-24)
    ax0 = fig.axes[0]
    ax0.set_title("", loc="left")
    fig.text(ax0.get_position().x0 + 0.01, a.get_position().y1 + 0.035, "a) Head Mesh", fontsize=9)
    fig.savefig(FIG / "head.pdf")
    plt.close(fig)
    num("headF", f0)
    num("headEarDist", np.linalg.norm(el_ - er_), "{:.1f}")
    num("headRadius", D["pdisc_radius"] * 1e3, "{:.1f}")


# --------------------------------------------------------------------------------------------- 4. species
def fig_species():
    fks = [40.0, 70.0, 100.0]
    fig = plt.figure(figsize=(7.2, 4.1))
    gs = fig.add_gridspec(4, 9, width_ratios=[1] * 7 + [0.1, 0.08], hspace=0.12, wspace=0.05)
    for c, sp in enumerate(SPECIES):
        az, el = D[f"{sp}_az"], D[f"{sp}_el"]
        for r, fk in enumerate(fks + [70.0]):
            which = "L10" if r < 3 else "E10"
            M, f0 = at(sp, fk, which)
            ax = fig.add_subplot(gs[r, c])
            im, _ = disc(ax, rel(M), az, el, n=161)
            for t in ax.texts:
                t.set_fontsize(5)
            if r == 0:                     # a label, not a panel title, so that the seven names fit (2026-11-24)
                ax.text(0, 1.62, NAMES[sp], fontsize=7, style="italic", ha="center", va="bottom")
            if c == 0:
                lab = f"ear, {f0:.0f} kHz" if r < 3 else f"emitter, {f0:.0f} kHz"
                ax.text(-1.75, 0, lab, rotation=90, ha="center", va="center", fontsize=7)
    colorbar(fig, im, fig.add_subplot(gs[:, 8]), ref=[fig.axes[0], fig.axes[3]])
    print_lines(fig).savefig(FIG / "species.pdf")
    plt.close(fig)


# ------------------------------------------------------------------------------------------- 5. elevation
def fig_elevation():
    sps = ["pdisc", "mmicr", "efusc"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True, gridspec_kw=dict(wspace=0.12))
    out = {}
    for c, sp in enumerate(sps):
        G, az, el, f = ear(sp)
        i0 = int(np.argmin(abs(az - 0)))
        R = G[i0] - G[i0].max(0, keepdims=True)            # [el, f]
        ax = axs[c]
        im = ax.pcolormesh(f, el, np.maximum(R, FLOOR), cmap=CMAP, vmin=FLOOR, vmax=0, shading="gouraud",
                           rasterized=True)
        ax.set_ylim(-90, 90); ax.set_yticks([-90, -60, -30, 0, 30, 60, 90])
        ax.set_xlim(20, f[-1])
        ax.grid(False)
        ax.set_xlabel(r"Frequency $f$ (kHz)", fontsize=9)
        ax.set_title(f"{'abc'[c]}) {NAMES[sp]}", fontsize=9, loc="left")
        ax.tick_params(labelsize=8)
        out[sp] = (R, el, f)
    axs[0].set_ylabel(r"Elevation $\varphi$ ($^\circ$)", fontsize=9)
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02)
    cb.ax.tick_params(labelsize=7); cb.ax.set_title("dB", fontsize=8)
    fig.savefig(FIG / "elevation.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- 6. measure
def fig_measure():
    H = D["pdisc_hrir_H"]
    dirs = D["pdisc_hrir_dirs"]
    f = D["pdisc_full_f"] * 1e3
    fs = 500e3
    nfft = 2048
    fgrid = np.arange(nfft // 2 + 1) * fs / nfft
    taper = np.ones_like(f)
    nt = 10
    taper[:nt] = 0.5 - 0.5 * np.cos(np.pi * np.arange(nt) / nt)
    taper[-nt:] = taper[:nt][::-1]
    pre = 0.2e-3
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.35), gridspec_kw=dict(wspace=0.32, width_ratios=[1.1, 1]))
    ax = axs[0]
    cols = [MAGENTA, TEAL, AMBER]
    hs = []
    for (a, e), c in zip(DIRS, cols):
        k = int(np.argmin(np.hypot(dirs[:, 0] - a, dirs[:, 1] - e)))
        Hk = H[k] * taper * np.exp(-2j * np.pi * f * pre)
        Hg = np.interp(fgrid, f, Hk.real, left=0, right=0) + 1j * np.interp(fgrid, f, Hk.imag, left=0, right=0)
        hs.append(np.fft.irfft(Hg, nfft))
    t = (np.arange(nfft) / fs - pre) * 1e6
    sel = (t > -60) & (t < 200)
    sc = max(np.abs(h).max() for h in hs)
    for n_, (h, (a, e), c) in enumerate(zip(hs, DIRS, cols)):
        ax.plot(t[sel], h[sel] / sc - 1.6 * n_, color=c, lw=0.9,
                label=rf"$\theta = {a:.0f}^\circ$, $\varphi = {e:.0f}^\circ$")
        num(f"hrirPeak{'ABC'[n_]}", t[sel][int(np.argmax(np.abs(h[sel])))], "{:.0f}")
    ax.set_yticks([])
    ax.set_xlabel(r"Time $t$ ($\mu$s)", fontsize=9)
    ax.set_ylabel("Impulse response (offset)", fontsize=9)
    ax.set_title("a) Head-Related Impulse Responses", fontsize=9, loc="left")
    ax.set_xlim(-60, 200)
    # b) spherical-harmonic degree
    ax = axs[1]
    fk = None
    for sp in SPECIES:
        s = SH[sp]
        fk = s[:, 0]
        col = MAGENTA if sp == "pdisc" else (TEAL if sp == "efusc" else GREY)
        lw = 1.4 if sp in ("pdisc", "efusc") else 0.7
        ax.plot(s[:, 0], s[:, 1], color=col, lw=lw, marker="o", ms=2.5,
                label=NAMES[sp] if sp in ("pdisc", "efusc") else None)
    r = float(D["pdisc_radius"])
    kr = 2 * np.pi * fk * 1e3 / C * r
    ax.plot(fk, kr, color=INK, lw=0.7, ls=":", label=r"$2\pi \cdot a_h/\lambda$, P. discolor")   # inline: a fraction printed at 5.8 pt
    ax.set_xlabel(r"Frequency $f$ (kHz)", fontsize=9)
    ax.set_ylabel(r"Degree $\ell_{99}$", fontsize=9)
    ax.set_title("b) Spherical-Harmonic Degree", fontsize=9, loc="left")
    ax.set_ylim(0, int(SH["lmax"]) + 2)
    for a in axs:
        a.tick_params(labelsize=8)
    hb, lb = axs[1].get_legend_handles_labels()
    hb.insert(len(hb) - 1, Line2D([], [], color=GREY, lw=0.7)); lb.insert(len(lb) - 1, "other five species")
    axs[1].set_ylim(0, 80)
    axs[1].legend(hb, lb, loc="upper left", ncol=1, fontsize=8, frameon=False, handlelength=1.6, labelspacing=0.25,
                  borderaxespad=0.2)
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8, frameon=False,
                  handlelength=1.4, columnspacing=1.0)
    fig.savefig(FIG / "measure.pdf")
    plt.close(fig)
    s = SH["pdisc"]
    for fq, nm in ((40, "Forty"), (80, "Eighty")):
        k = int(np.argmin(abs(s[:, 0] - fq)))
        num(f"shEar{nm}", s[k, 2]); num(f"shOrg{nm}", s[k, 1])
        num(f"shDirs{nm}", (s[k, 1] + 1) ** 2)
    allear = np.array([SH[sp][:, 1] for sp in SPECIES])
    k = int(np.argmin(abs(fk - 80)))
    num("shEarMinEighty", np.nanmin(allear[:, k])); num("shEarMaxEighty", np.nanmax(allear[:, k]))
    num("shLmax", int(SH["lmax"]))
    num("shKrEighty", 2 * np.pi * 80e3 / C * r, "{:.0f}")


# ------------------------------------------------------------------------------------------------ 7. info
BANDS = [(20, 40), (40, 60), (60, 80), (20, None)]       # None: the top of the simulated band (msgFmax)


def fig_info():
    G, az, el, f = ear("pdisc")
    fmax = float(f[-1])
    bands = [(lo, fmax if hi is None else hi) for lo, hi in BANDS]
    i1, j1 = idx(az, el, *PSI1)
    fig = plt.figure(figsize=(7.2, 4.0))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.07], height_ratios=[1, 1.1], hspace=0.38, wspace=0.1)
    vmax = 6.0
    for c, (lo, hi) in enumerate(bands):
        R = band_levels(G, f, lo, hi)
        d = spectral_distance(R, i1, j1)
        ax = fig.add_subplot(gs[0, c])
        im, (X, Y, img) = disc(ax, np.minimum(d, vmax), az, el, vmin=0, vmax=vmax, cmap=CMAP_R)
        ax.contour(X, Y, np.nan_to_num(img, nan=99), [SIGMA_G], colors=MAGENTA, linewidths=0.8)
        mark(ax, *PSI1, marker="^", color=INK, mec="w", mew=0.6, ms=5)
        ax.set_title(f"{'abcd'[c]}) {lo:.0f}$-${hi:.0f} kHz", fontsize=9, loc="left")
        conf = solid_angle(d < SIGMA_G, az, el)
        num(f"confBand{'ABCD'[c]}", conf, "{:.2f}")
        num(f"confBand{'ABCD'[c]}Pct", 100 * conf / (2 * np.pi), "{:.0f}")
    cb = colorbar(fig, im, fig.add_subplot(gs[0, 4]), r"$\delta_G$ (dB)", ticks=[0, 2, 4, 6], ref=ax)
    cb.ax.invert_yaxis()
    # e) Cramer-Rao bound per 10 kHz band
    ax = fig.add_subplot(gs[1, :4])
    mask = offaxis_mask(az, el)
    edges = np.arange(20, 151, 10)
    res = {}
    for sp in SPECIES:
        Gs, azs, els, fs_ = ear(sp)
        m = offaxis_mask(azs, els)
        vals = []
        for lo in edges[:-1]:
            hi = lo + 10
            if hi > fs_[-1] + 1e-9:
                vals.append(np.nan); continue
            R = band_levels(Gs, fs_, lo, hi - CH / 2)     # 5 channels of 2 kHz
            vals.append(np.median(crb_map(R, azs, els)[m]))
        res[sp] = np.array(vals)
        col, lw = (TEAL, 1.3) if sp == "pdisc" else (GREY, 0.6)
        ax.plot(edges[:-1] + 5, res[sp], color=col, lw=lw, marker="o", ms=2.2,
                label=NAMES[sp] if sp == "pdisc" else None, zorder=3 if sp == "pdisc" else 2)
    allv = np.array([res[sp] for sp in SPECIES])
    med = np.nanmedian(allv, 0)
    ax.plot(edges[:-1] + 5, med, color=MAGENTA, lw=2.0, label="median of the seven species", zorder=4)
    ax.set_yscale("log")
    ax.set_xlabel(r"Band center (kHz), 10 kHz bands", fontsize=9)
    ax.set_ylabel(r"Bound on the error ($^\circ$)", fontsize=9)
    ax.set_title(r"e) Cram$\acute{\mathrm{e}}$r-Rao Bound per Band"
                 r" (median over $\zeta \leq 60^\circ$)", fontsize=9, loc="left")
    ax.tick_params(labelsize=8)
    ax.set_xlim(20, 155)
    h, l = ax.get_legend_handles_labels()
    h.append(Line2D([], [], color=GREY, lw=0.6)); l.append("other six species")
    legend_below(fig, h, l, ncol=3, y=0.012)
    print_lines(fig).savefig(FIG / "info.pdf")
    plt.close(fig)
    p = res["pdisc"]
    num("crbFirst", p[0], "{:.0f}")
    num("crbBest", np.nanmin(p), "{:.1f}")
    num("crbBestF", edges[int(np.nanargmin(p))] + 5)
    num("crbMedLow", med[0], "{:.0f}"); num("crbMedSeventy", med[5], "{:.0f}")
    num("crbMedHigh", np.nanmin(med), "{:.0f}")
    num("crbLowMin", np.nanmin(allv[:, 0]), "{:.0f}"); num("crbLowMax", np.nanmax(allv[:, 0]), "{:.0f}")
    k70 = 5  # 70-80 kHz
    num("crbSevMin", np.nanmin(allv[:, k70]), "{:.1f}"); num("crbSevMax", np.nanmax(allv[:, k70]), "{:.1f}")
    # whole bands for P. discolor, all directions within 60 deg
    for (lo, hi), nm in (((20, 80), "Ertis"), ((20, fmax), "Full")):
        R = band_levels(G, f, lo, hi)
        num(f"crb{nm}", np.median(crb_map(R, az, el)[mask]), "{:.1f}")
    num("sigmaG", SIGMA_G, "{:.0f}"); num("chKhz", CH, "{:.0f}"); num("floorDb", -FLOOR)
    num("psiTheta", PSI1[0]); num("psiPhi", PSI1[1])


# ------------------------------------------------------------------------------------------------ 8. ertis
def ertis_pos():
    m = scipy.io.loadmat(DATA / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    return m - m.mean(0)


def psf_laeap(pos, u0, freqs, n=241):
    X, Y, u, inside = laeap_grid(n)
    d = (u - u0)[..., 1:].reshape(-1, 2)
    ph = d @ pos.T
    P = np.zeros(d.shape[0])
    for fq in freqs:
        P += np.abs(np.exp(2j * np.pi * fq / C * ph).mean(1)) ** 2
    P = (P / len(freqs)).reshape(n, n)
    return X, Y, np.where(inside, 10 * np.log10(np.maximum(P, 1e-6)), np.nan), inside


def fig_ertis():
    pos = ertis_pos()
    fig = plt.figure(figsize=(7.2, 2.45))
    gs = fig.add_gridspec(1, 7, width_ratios=[1.1, 1, 0.07, 0.3, 1, 1, 0.07], wspace=0.1)
    ax = fig.add_subplot(gs[0, 0])
    ax.scatter(pos[:, 0] * 1e3, pos[:, 1] * 1e3, s=9, color=INK, zorder=3)
    layout_axes(ax, fs=8)
    ax.tick_params(labelsize=7)
    ax.set_title("a) eRTIS", fontsize=9, loc="left")
    ax.set_anchor("N")                                       # top-aligned with the discs: no gap under the title
    a, e = np.radians(PSI1)
    u0 = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    freqs = np.arange(20e3, 80.1e3, 2e3)
    X, Y, img, inside = psf_laeap(pos, u0, freqs)
    ax = fig.add_subplot(gs[0, 1])
    im = disk(ax, X, Y, np.maximum(img, -20), -20, 0, CMAP)
    ax.contour(X, Y, np.nan_to_num(img, nan=-99), [-3], colors=MAGENTA, linewidths=0.8)
    mark(ax, *PSI1, marker="^", color=INK, mec="w", mew=0.6, ms=5)
    ax.set_title("b) eRTIS, PSF", fontsize=9, loc="left")
    ax.set_anchor("N")
    cb = colorbar(fig, im, fig.add_subplot(gs[0, 2]), "dB", ref=ax)
    # psf solid angle: pixels of the LAEAP disc are equal area, the disc (radius sqrt 2) holds 2 pi sr
    pix = (X[0, 1] - X[0, 0]) ** 2
    num("confPsf", float((img >= -3).sum() * pix), "{:.3f}")
    # bat: one ear and two ears, 20-80 kHz
    G, az, el, f = ear("pdisc")
    Gr = D["pdisc_R"].astype(float) if "pdisc_R" in D else G[::-1]
    i1, j1 = idx(az, el, *PSI1)
    RL = band_levels(G, f, 20, 80)
    RR = band_levels(Gr, f, 20, 80)
    dL = spectral_distance(RL, i1, j1)
    dLR = spectral_distance(np.concatenate([RL, RR], -1), i1, j1)   # one common echo level for both ears
    for c, (d, t) in enumerate(((dL, "c) One Ear"), (dLR, "d) Two Ears"))):
        ax = fig.add_subplot(gs[0, 4 + c])
        im2, (X2, Y2, img2) = disc(ax, np.minimum(d, 6), az, el, vmin=0, vmax=6, cmap=CMAP_R)
        ax.contour(X2, Y2, np.nan_to_num(img2, nan=99), [SIGMA_G], colors=MAGENTA, linewidths=0.8)
        mark(ax, *PSI1, marker="^", color=INK, mec="w", mew=0.6, ms=5)
        ax.set_title(t + ", Bat", fontsize=9, loc="left")
        ax.set_anchor("N")
        num(f"conf{'OneTwo'[3 * c:3 * c + 3]}", solid_angle(d < SIGMA_G, az, el), "{:.3f}")
    cb2 = colorbar(fig, im2, fig.add_subplot(gs[0, 6]), "", ticks=[0, 2, 4, 6], ref=ax)
    cb2.set_label(r"$\delta_G$ (dB)", fontsize=8, labelpad=2)     # at the side: a title would touch that of d)
    cb2.ax.invert_yaxis()
    print_lines(fig).savefig(FIG / "ertis.pdf")
    plt.close(fig)
    num("ertisN", len(pos))
    num("dsStep", D["pdisc_az"][1] - D["pdisc_az"][0], "{:.1f}")
    num("dsFstep", D["pdisc_full_f"][1] - D["pdisc_full_f"][0], "{:.1f}")
    num("pdiscFmax", D["pdisc_full_f"][-1])
    num("lamThirty", C / 30e3 * 1e3, "{:.1f}")
    num("lamHundred", C / 100e3 * 1e3, "{:.1f}")
    num("ertisWidth", (pos[:, 0].max() - pos[:, 0].min()) * 1e3)


# ------------------------------------------------------------------------------------------------- main
def main():
    FIG.mkdir(exist_ok=True)
    apply()
    fig_message()
    fig_horizontal()
    fig_head()
    fig_species()
    fig_elevation()
    fig_measure()
    fig_info()
    fig_ertis()
    with open(FIG / "numbers.tex", "w", encoding="utf-8") as fh:
        fh.write("% generated by code/make_figures.py, do not edit\n")
        for k, v in NUM.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


if __name__ == "__main__":
    main()
