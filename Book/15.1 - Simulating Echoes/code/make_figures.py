"""Figures and numbers for book note 17.1, "Simulating Echoes". Writes figures/*.pdf and figures/numbers.tex.

Every signal is made with the simulator module of this note, code/echosim.py (which later notes can import).
Built up from simple to complex (pebm-notes skill, section 1):
  1. idea.pdf     the whole message: a scene in the horizontal plane (a point, two walls and their corner) becomes a
                  list of paths, a ULA of 16 microphones hears delayed and scaled copies of the call, and delay-and-sum
                  turns the simulated signals back into an image of the scene,
  2. one.pdf      one path, one microphone: the impulse response, the signal, and the error of delays rounded to
                  samples,
  3. room.pdf     image sources of a shoebox room up to order 4,
  4. plate.pdf    a finite plate three ways: image source, physical-optics facets, rough random points (diffraction),
  5. ertis.pdf    the real sensor: eRTIS layout (data/mic_coordinates.mat), call 80 to 20 kHz, a room with objects,
                  range-azimuth energyscape and a LAEAP map,
  6. real.pdf     the ideal simulator against the components measured on a real eRTIS (data/ertis_hall_profile.npz,
                  copied from `2026 - eRTIS Realistic Sim`, profiles/hall.npz, commit 73ea9da).
"""
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
sys.path.insert(0, str(HERE / "code"))
import echosim as es  # noqa: E402
from laeap import R2, graticule, laeap_grid, laeap_xy  # noqa: E402
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"
DEG = r"$^\circ$"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)
C, FS = es.C, es.FS
CALL = es.hyperbolic_call()                     # 80 -> 20 kHz, 2.5 ms, 5 % ramps
F0 = 40e3
D_ULA = C / F0 / 2                              # ULA spacing: half a wavelength at 40 kHz
NUM = {}


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


def r_of_k(k):
    return np.asarray(k) / FS * C / 2


def k_of_r(r):
    return int(round(2 * r / C * FS))


def db(x, ref=None):
    x = np.abs(x)
    return 20 * np.log10(np.maximum(x, 1e-12) / (x.max() if ref is None else ref))


def unit(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.stack(np.broadcast_arrays(np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)), -1)


def triad(ax, x0=0.0, y0=0.0, L=0.4, lw=2.4):
    """The sensor in a top view (x up the page, y to the left): dot, x (magenta) and y (teal), labelled and drawn
    on top of the markers (Jan, 15.1 v2: the triads were too small and hidden)."""
    for tip, col, lab, off in (((x0, y0 + L), MAGENTA, "$x$", (4, -2)), ((x0 - L, y0), TEAL, "$y$", (-4, 4))):
        ax.annotate("", xy=tip, xytext=(x0, y0), zorder=20,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.3", color=col, lw=lw,
                                    shrinkA=0, shrinkB=0))
        ax.annotate(lab, tip, xytext=off, textcoords="offset points", color=col, fontsize=10, zorder=21,
                    ha="left" if off[0] > 0 else "right", va="center")
    ax.plot(x0, y0, "o", color=INK, ms=5, zorder=22)


def tv(p):
    """Top-view plot coordinates of points [.., 3] or [.., 2]: (-y, x)."""
    p = np.asarray(p, float)
    return -p[..., 1], p[..., 0]


def ertis_mics():
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    return m - m.mean(0)


# ------------------------------------------------------------------ 1. the whole message
ROT = np.radians(-25.0)                          # the corner of Fig. 1 is turned by -25 deg about z
U1 = np.array([np.cos(ROT), np.sin(ROT), 0.0])    # normal direction of the front wall (away from the sensor)
U2 = np.array([-np.sin(ROT), np.cos(ROT), 0.0])   # normal direction of the left wall
D_FRONT, D_LEFT = 3.0, 1.5
Q_PT = np.array([2.2, 0.8, 0.0])
SIG_PT = 0.05


def scene_idea():
    """A point and two perpendicular walls with their corner, in the horizontal plane, turned by -25 deg."""
    front = es.wall(es.ORIGIN, D_FRONT * U1, -U1)
    left = es.wall(es.ORIGIN, D_LEFT * U2, -U2)
    corner = es.reflect(front, D_LEFT * U2, -U2)
    pt = es.points([Q_PT], sigma=SIG_PT)
    return pt, front, left, corner


def cells(env, dr=0.02, k0=0):
    """Envelope [M, K] -> maximum per range cell of dr: (cell centers r, [M, cells])."""
    kc = max(1, k_of_r(dr))
    n = (env.shape[1] - k0) // kc
    E = env[:, k0:k0 + n * kc].reshape(env.shape[0], n, kc).max(-1)
    return r_of_k(k0 + (np.arange(n) + 0.5) * kc), E


def fig_idea():
    rng = np.random.default_rng(1)
    mics = es.ula(16, D_ULA)
    pt, front, left, corner = scene_idea()
    paths = pt + front + left + corner
    ns = k_of_r(4.2)
    x = es.render(paths, mics, call=CALL, n_samples=ns)
    sig = 0.01
    x = x + es.band_noise(x.shape, sig, rng)
    th = np.arange(-90, 90.5, 1.0)
    rc, E = cells(es.das(es.matched_filter(x, CALL), mics, unit(th, 0 * th)))
    P = 20 * np.log10(E / E.max() + 1e-9)
    r = r_of_k(np.arange(ns))
    apex = D_FRONT * U1 + D_LEFT * U2
    true = {"Pt": Q_PT, "Front": D_FRONT * U1, "Left": D_LEFT * U2, "Corner": apex}
    num("nUla", 16); num("dUla", D_ULA * 1e3, "{:.1f}"); num("apUla", 16 * D_ULA * 100, "{:.1f}")
    num("nPathsIdea", len(paths))
    num("sigIdea", sig * 1e3, "{:.0f}")
    pk = {}
    for name, q in true.items():
        rr, tt = np.hypot(q[0], q[1]), np.degrees(np.arctan2(q[1], q[0]))
        ic, it = int(np.argmin(np.abs(rc - rr))), int(np.argmin(np.abs(th - tt)))
        pk[name] = P[max(0, it - 2):it + 3, max(0, ic - 2):ic + 3].max()
        num("r" + name, rr, "{:.2f}"); num("th" + name, tt, "{:.0f}")
    num("ptBelowFront", pk["Front"] - pk["Pt"], "{:.0f}")
    num("aFront", 20 * np.log10(1 / (2 * D_FRONT)), "{:.1f}")
    num("aPt", 20 * np.log10(SIG_PT / np.hypot(*Q_PT[:2]) ** 2), "{:.1f}")
    num("sigPt", SIG_PT * 100, "{:.0f}")
    num("aPtRaw", 20 * np.log10(SIG_PT / np.hypot(*Q_PT[:2]) ** 2 / sig), "{:.0f}")

    fig = plt.figure(figsize=(7.2, 2.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.2, 1.25], wspace=0.5)
    ax = fig.add_subplot(gs[0])
    ax.plot(*tv(np.array([apex - 3.8 * U2, apex, apex - 3.0 * U1])), color=INK, lw=2.2)
    ax.plot(*tv(np.array([apex, apex + 2.5 * U1])), color=INK, lw=0.8, ls=":")
    ax.plot(*tv(np.array([apex, apex + 2.5 * U2])), color=INK, lw=0.8, ls=":")
    for im_, col, lab in ((front, MAGENTA, "front wall"), (left, TEAL, "left wall"), (corner, AMBER, "corner")):
        q = im_.pos[0]
        ax.plot(*tv(q), "o", mfc="white", mec=col, mew=1.4, ms=6, label="image, " + lab)
        ax.plot(*tv(np.array([[0, 0, 0], q])), color=col, lw=0.8, ls="--")
    ax.plot(*tv(pt.pos[0]), "^", color=INK, ms=6, label="point")
    triad(ax, L=1.6)
    ax.set_xlim(-5.2, 3.0); ax.set_ylim(-0.6, 7.6); ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel(r"$y$ (m)"); ax.set_ylabel(r"$x$ (m)")
    ax.set_xticks([-4, -2, 0, 2]); ax.set_xticklabels(["4", "2", "0", "$-2$"])
    ax.set_title("a) Scene", loc="left", fontsize=9.5)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01), **LEG)
    fig.subplots_adjust(bottom=0.27, top=0.9)
    ax = fig.add_subplot(gs[1])
    ax.plot(r, x[0], color=GREY, lw=0.5)
    for name, key, yy in (("point", "Pt", -0.3), ("left wall", "Left", 0.5), ("front wall", "Front", 0.32),
                          ("corner", "Corner", -0.42)):
        q = true[key]
        ax.annotate(name, xy=(np.hypot(q[0], q[1]), 0), xytext=(np.hypot(q[0], q[1]), yy), fontsize=7.5,
                    ha="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.5))
    ax.set_xlim(0, 4.2); ax.set_ylim(-0.6, 0.6)
    ax.set_xlabel(r"Range $r = c\,t/2$ (m)"); ax.set_ylabel(r"$s_{M_1}[k]$")
    ax.set_title("b) One Microphone", loc="left", fontsize=9.5)
    ax = fig.add_subplot(gs[2])
    im = ax.pcolormesh(th, rc, P.T, cmap=CMAP, vmin=-45, vmax=0, shading="auto", rasterized=True)
    for q in true.values():
        ax.plot(np.degrees(np.arctan2(q[1], q[0])), np.hypot(q[0], q[1]) + 0.2, "v", mfc="none", mec="w", ms=5)
    # azimuth positive to the left, drawn to the left, as y in the top view of panel a) (Jan, 15.1 v3: the image
    # was the other way around)
    ax.set_xlim(90, -90); ax.set_ylim(0.3, 4.2)
    ax.set_xticks([90, 45, 0, -45, -90])
    ax.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")"); ax.set_ylabel(r"Range $r$ (m)")
    ax.set_title("c) Image of the Signals", loc="left", fontsize=9.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.03); cb.set_label("dB", fontsize=8)
    fig.savefig(FIG / "idea.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 3. image sources of a room
ROOM_LO, ROOM_HI = np.array([-1.0, -1.6, -0.4]), np.array([4.0, 2.4, 2.1])


def fig_room():
    order = 4
    paths = es.shoebox(es.ORIGIN, ROOM_LO, ROOM_HI, order, gamma=1.0)
    L, spread, _ = es.path_lengths(paths, np.zeros((1, 3)))
    a50 = es.absorption_db_per_m(50e3)
    A = 20 * np.log10(1 / L[:, 0]) - a50 * L[:, 0]
    cnt = np.bincount(paths.order, minlength=order + 1)
    for k, w in zip(range(1, 5), ("One", "Two", "Three", "Four")):
        num("nImg" + w, cnt[k])
    num("aAirFifty", a50, "{:.2f}")
    num("roomX", ROOM_HI[0] - ROOM_LO[0], "{:.0f}"); num("roomY", ROOM_HI[1] - ROOM_LO[1], "{:.0f}")
    num("roomZ", ROOM_HI[2] - ROOM_LO[2], "{:.1f}"); num("hSensor", -ROOM_LO[2], "{:.1f}")
    num("nImgTen", len(es.shoebox(es.ORIGIN, ROOM_LO, ROOM_HI, 10)))
    # within the first 6 m of range (12 m of path)
    num("nImgSixM", int(np.sum(L[:, 0] < 12)))
    full = es.shoebox(es.ORIGIN, ROOM_LO, ROOM_HI, 30)
    Lf, _, _ = es.path_lengths(full, np.zeros((1, 3)))
    num("nImgSixMAll", int(np.sum(Lf[:, 0] < 12)))
    cols = {1: MAGENTA, 2: TEAL, 3: AMBER, 4: GREY}

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(wspace=0.3, width_ratios=[1, 1.25]))
    ax = axs[0]
    hz = paths.pos[:, 2] == 0                           # images with no floor or ceiling reflection
    for k in range(order, 0, -1):
        s = hz & (paths.order == k)
        ax.plot(*tv(paths.pos[s]), "o", mfc="white" if k > 1 else cols[k], mec=cols[k], ms=4, mew=1.0,
                label=f"order {k}")
    # the room and its mirrored copies
    for nx in range(-2, 3):
        for ny in range(-2, 3):
            x0 = ROOM_LO[0] + nx * (ROOM_HI[0] - ROOM_LO[0]); y0 = ROOM_LO[1] + ny * (ROOM_HI[1] - ROOM_LO[1])
            rx = np.array([x0, x0, x0 + ROOM_HI[0] - ROOM_LO[0], x0 + ROOM_HI[0] - ROOM_LO[0], x0])
            ry = np.array([y0, y0 + ROOM_HI[1] - ROOM_LO[1], y0 + ROOM_HI[1] - ROOM_LO[1], y0, y0])
            ax.plot(-ry, rx, color=INK, lw=2.0 if nx == ny == 0 else 0.4, alpha=1 if nx == ny == 0 else 0.5)
    triad(ax, L=3.2)
    ax.set_xlim(-8, 8); ax.set_ylim(-9, 13); ax.set_aspect("equal")
    ax.set_xlabel(r"$y$ (m)"); ax.set_ylabel(r"$x$ (m)")
    ax.set_xticks([-6, 0, 6]); ax.set_xticklabels(["6", "0", "$-6$"])
    ax.set_title("a) Images in the Horizontal Plane", loc="left", fontsize=9.5)
    ax = axs[1]
    for k in range(order, 0, -1):
        s = paths.order == k
        ax.vlines(L[s, 0] / 2, -80, A[s], color=cols[k], lw=0.9)
        ax.plot(L[s, 0] / 2, A[s], "o", color=cols[k], ms=2.5, label=f"order {k}")
    ax.set_xlim(0, 10); ax.set_ylim(-50, 0)
    ax.set_xlabel(r"Range $R/2$ (m)"); ax.set_ylabel("Echo level at 50 kHz (dB)")
    ax.set_title("b) Impulse Response", loc="left", fontsize=9.5)
    h, lab = axs[1].get_legend_handles_labels()
    fig.legend(h[::-1], lab[::-1], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), **LEG)
    fig.subplots_adjust(bottom=0.24)
    fig.savefig(FIG / "room.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 4. a finite plate three ways
def fig_plate():
    rng = np.random.default_rng(4)
    r0, b, f1 = 1.5, 0.2, 50e3
    lam = C / f1
    chis = np.arange(0, 40.01, 0.25)
    d_rough = 0.005                                     # diffuse coefficient of a wall in the eRTIS simulator
    po, isrc, rough = [], [], []
    q0, n0, a0 = es.plate([0, 0, 0], [-1, 0, 0], b, b, lam / 8)
    rough_draws = [es.rough_patch([0, 0, 0], [-1, 0, 0], b, b, 2000.0, d_rough, rng, emitter=[-r0, 0, 0])
                   for _ in range(200)]
    for chi in chis:
        c, s = np.cos(np.radians(chi)), np.sin(np.radians(chi))
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])       # turn about the vertical axis
        q = q0 @ R.T + [r0, 0, 0]
        n = n0 @ R.T
        L = np.linalg.norm(q, axis=1)
        cos = np.clip(-(q * n).sum(1) / L, 0, None)
        po.append(np.abs(np.sum(1j / lam * cos * a0 * np.exp(-2j * np.pi / lam * 2 * L) / L ** 2)))
        # image source: the foot of the perpendicular from the sensor must lie on the plate
        foot = r0 * s
        isrc.append(1 / (2 * r0 * c) if abs(foot) <= b / 2 else np.nan)
        pw = []
        for pp in rough_draws:
            qr = pp.pos @ R.T + [r0, 0, 0]
            Lr = np.linalg.norm(qr, axis=1)
            nr = n0[0] @ R.T
            cosr = np.clip(-(qr @ nr) / Lr, 0, None)
            amp = np.sqrt(d_rough / 2000.0) * cosr * np.sign(np.real(pp.gain))
            pw.append(np.abs(np.sum(amp * np.exp(-2j * np.pi / lam * 2 * Lr) / Lr ** 2)) ** 2)
        rough.append(np.sqrt(np.mean(pw)))
    po, isrc, rough = (20 * np.log10(np.asarray(v)) for v in (po, isrc, rough))
    num("plateB", b * 100, "{:.0f}"); num("plateR", r0, "{:.1f}")
    num("chiImg", np.degrees(np.arcsin(b / 2 / r0)), "{:.1f}")
    num("poZero", po[0], "{:.1f}"); num("isZero", isrc[0], "{:.1f}"); num("isOverPo", isrc[0] - po[0], "{:.1f}")
    num("poTen", po[np.argmin(np.abs(chis - 10))], "{:.0f}"); num("poTwenty", po[np.argmin(np.abs(chis - 20))], "{:.0f}")
    num("roughLevel", rough[0], "{:.0f}"); num("dRough", d_rough, "{:.3f}")
    num("fresnelPlate", 2 * b ** 2 / lam, "{:.1f}")
    num("nFacetsFifty", len(q0))
    num("nFacetsWall", (1.0 / (C / 80e3 / 4)) ** 2 / 1e3, "{:.0f}")
    # broadband: matched-filtered echo of the plate at chi = 20 deg, PO facets (spacing lambda/4 at 80 kHz) and rough
    chi = 20.0
    c, s = np.cos(np.radians(chi)), np.sin(np.radians(chi))
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    qb, nb, ab = es.plate([0, 0, 0], [-1, 0, 0], b, b, C / 80e3 / 4)
    ns = k_of_r(1.75)
    band = (15e3, 85e3)
    fgrid = es.freqs(ns, len(CALL), band=band)
    mic = np.zeros((1, 3))
    xpo = es.render(es.facets(qb @ R.T + [r0, 0, 0], nb @ R.T, ab, fgrid), mic, call=CALL, n_samples=ns, band=band)
    xw = es.render(es.wall(es.ORIGIN, [r0, 0, 0], [-1, 0, 0]), mic, call=CALL,
                   n_samples=ns, band=band)                           # the plate at chi = 0 as an image source
    xr = es.render(es.rough_patch([r0, 0, 0], np.array([-1, 0, 0]) @ R.T, b, b, 2000.0, d_rough, rng),
                   mic, call=CALL, n_samples=ns, band=band)
    env = {k: np.abs(es.matched_filter(v, CALL))[0] for k, v in (("po", xpo), ("wall", xw), ("rough", xr))}
    ref = env["wall"].max()
    rr = r_of_k(np.arange(ns))
    e1 = r0 - b / 2 * s; e2 = r0 + b / 2 * s
    num("edgeNear", e1, "{:.3f}"); num("edgeFar", e2, "{:.3f}")
    pk_po = 20 * np.log10(env["po"].max() / ref)
    num("edgeBelowWall", -pk_po, "{:.0f}")

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.3))
    ax = axs[0]
    ax.plot(chis, po, color=MAGENTA, lw=1.3, label="physical-optics facets")
    ax.plot(chis, isrc, color=TEAL, lw=2.0, label="image source")
    ax.plot(chis, rough, color=AMBER, lw=1.3, label="rough random points")
    ax.set_xlim(0, 40); ax.set_ylim(-75, 0)
    ax.set_xlabel(r"Rotation $\vartheta$ (" + DEG + ")"); ax.set_ylabel("Echo level at 50 kHz (dB)")
    ax.set_title("a) Echo Against Rotation", loc="left", fontsize=9.5)
    ax = axs[1]
    ax.plot(rr, 20 * np.log10(env["po"] / ref + 1e-9), color=MAGENTA, lw=1.0)
    ax.plot(rr, 20 * np.log10(env["wall"] / ref + 1e-9), color=TEAL, lw=1.0, ls="--", label=r"image source, $\vartheta = 0$")
    ax.plot(rr, 20 * np.log10(env["rough"] / ref + 1e-9), color=AMBER, lw=1.0)
    for e in (e1, e2):
        ax.axvline(e, color=INK, lw=0.5, ls=":")
    ax.set_xlim(1.40, 1.60); ax.set_ylim(-70, 3)
    ax.set_xlabel(r"Range $r$ (m)"); ax.set_ylabel("Matched-filter envelope (dB)")
    ax.set_title(r"b) Turned by 20" + DEG + ", Whole Band", loc="left", fontsize=9.5)
    h, lab = axs[0].get_legend_handles_labels()
    h2, lab2 = axs[1].get_legend_handles_labels()
    fig.legend(h + h2, lab + lab2, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), **LEG)
    fig.subplots_adjust(bottom=0.27)
    fig.savefig(FIG / "plate.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 5. the real sensor
E_ROOM_LO, E_ROOM_HI = np.array([-0.5, -2.0, -0.4]), np.array([5.0, 2.2, 2.1])
OBJECTS = np.array([[1.8, 0.9, 0.3], [2.6, -0.8, -0.2], [3.4, 0.3, 0.7]])
EMITTER = np.array([0.0, 0.0, 0.06])                  # 6 cm above the center of the array


def ertis_scene(order=2):
    room = es.shoebox(EMITTER, E_ROOM_LO, E_ROOM_HI, order, gamma=1.0)
    obj = es.points(OBJECTS, sigma=0.025)
    return obj + room, room


def energyscape(x, mics, call, th, k0):
    """Range-azimuth energyscape in the horizontal plane, max per 2 cm cell, in dB re its maximum beyond k0."""
    rc, E = cells(es.das(es.matched_filter(x, call), mics, unit(th, 0 * th)))
    ref = E[:, rc > r_of_k(k0)].max()
    return rc, 20 * np.log10(E / ref + 1e-9)


def draw_es(ax, fig, th, rc, P, title, vmin=-45, marks=True, r0=0.25, note=None):
    im = ax.pcolormesh(th, rc, P.T, cmap=CMAP, vmin=vmin, vmax=0, shading="auto", rasterized=True)
    if marks:
        for o in OBJECTS:
            ax.plot(np.degrees(np.arctan2(o[1], o[0])), np.linalg.norm(o) + 0.3, "v", mfc="none", mec="w", ms=5)
    ax.set_xlim(90, -90); ax.set_xticks([90, 45, 0, -45, -90]); ax.set_ylim(r0, 6.0)   # left to the left
    ax.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")"); ax.set_ylabel(r"Range $r$ (m)")
    ax.set_title(title, loc="left", fontsize=9.5)
    if note:                                   # Jan, 15.1 v4: 'nothing is here???' (the objects are lost)
        o = OBJECTS[0]
        ax.annotate(note, (np.degrees(np.arctan2(o[1], o[0])), np.linalg.norm(o) + 0.5), xytext=(35, 4.75),
                    color="w", fontsize=7.5, ha="center", arrowprops=dict(arrowstyle="-", color="w", lw=0.6))
    cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.03); cb.set_label("dB", fontsize=8)


def fig_ertis():
    rng = np.random.default_rng(5)
    pyz = ertis_mics()
    mics = es.yz(pyz)
    paths, room = ertis_scene()
    D = es.piston(3e-3)
    ns = k_of_r(6.0)
    t0 = time.perf_counter()
    x = es.render(paths, mics, emitter=EMITTER, call=CALL, n_samples=ns, emitter_gain=D)
    num("renderSec", time.perf_counter() - t0, "{:.0f}" if time.perf_counter() - t0 > 3 else "{:.1f}")
    sig = 0.002
    x = x + es.band_noise(x.shape, sig, rng)
    xmf = es.matched_filter(x, CALL)
    th = np.arange(-90, 90.5, 1.0)
    k0 = k_of_r(0.25)
    rc, P = energyscape(x, mics, CALL, th, k0)
    # LAEAP: max over 0.6 to 5.5 m
    X, Y, U, inside = laeap_grid(71)
    e = es.das(xmf, mics, U[inside])
    ka, kb = k_of_r(0.6), k_of_r(5.5)
    mx = e[:, ka:kb].max(1)
    M = np.full(X.shape, np.nan); M[inside] = 20 * np.log10(mx / mx.max())
    num("nMicsE", len(pyz)); num("nPathsE", len(paths)); num("nRoomE", len(room))
    num("apEy", (pyz[:, 0].max() - pyz[:, 0].min()) * 100, "{:.1f}")
    num("apEz", (pyz[:, 1].max() - pyz[:, 1].min()) * 100, "{:.1f}")
    num("sigE", sig * 1e3, "{:.0f}")
    num("pistonA", 3, "{:.0f}")
    num("eRoomX", E_ROOM_HI[0] - E_ROOM_LO[0], "{:.1f}"); num("eRoomY", E_ROOM_HI[1] - E_ROOM_LO[1], "{:.1f}")
    num("eRoomZ", E_ROOM_HI[2] - E_ROOM_LO[2], "{:.1f}")
    num("aObj", 20 * np.log10(0.025 / np.linalg.norm(OBJECTS[0]) ** 2), "{:.0f}")
    num("aWallE", 20 * np.log10(1 / (2 * E_ROOM_HI[0])), "{:.0f}")

    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 2, wspace=0.3, hspace=0.5, width_ratios=[1, 1.15], height_ratios=[0.8, 1])
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(-pyz[:, 0] * 1e3, pyz[:, 1] * 1e3, "o", color=INK, ms=3.5, label="microphone")
    ax.plot(0, EMITTER[2] * 1e3, "s", color=MAGENTA, ms=6, label="emitter")
    ax.set_xticks([80, 40, 0, -40, -80]); ax.set_xticklabels(["80", "40", "0", "$-40$", "$-80$"])
    ax.set_aspect("equal", adjustable="datalim"); ax.set_xlim(70, -45); ax.set_ylim(-30, 85)
    ax.set_xlabel(r"$p_y(i)$ (mm)"); ax.set_ylabel(r"$p_z(i)$ (mm)")
    ax.set_title("a) The eRTIS, From Behind", loc="left", fontsize=9.5)
    ax.legend(loc="upper left", borderaxespad=0.2, handletextpad=0.3, **LEG)
    ax = fig.add_subplot(gs[0, 1])
    lo, hi = E_ROOM_LO, E_ROOM_HI
    ax.plot(-np.array([lo[1], hi[1], hi[1], lo[1], lo[1]]), [lo[0], lo[0], hi[0], hi[0], lo[0]], color=INK, lw=2)
    for o in OBJECTS:
        ax.plot(*tv(o), "^", color=INK, ms=6)
        ax.annotate(f"$z = {o[2]:.1f}$ m", tv(o), xytext=(5, 3), textcoords="offset points", fontsize=7)
    triad(ax, L=1.1)
    ax.set_xticks([-4, -2, 0, 2, 4]); ax.set_xticklabels(["4", "2", "0", "$-2$", "$-4$"])
    ax.set_aspect("equal", adjustable="datalim"); ax.set_xlim(-2.6, 2.4); ax.set_ylim(-0.8, 5.3)
    ax.set_xlabel(r"$y$ (m)"); ax.set_ylabel(r"$x$ (m)")
    ax.set_title("b) The Room, Top View", loc="left", fontsize=9.5)
    ax = fig.add_subplot(gs[1, 0])
    draw_es(ax, fig, th, rc, P, r"c) Energyscape, $\varphi = 0$")
    ax = fig.add_subplot(gs[1, 1])
    im = ax.pcolormesh(X, Y, M, cmap=CMAP, vmin=-30, vmax=0, shading="auto", rasterized=True)
    graticule(ax, "w")
    ax.text(-1.25, 0.06, "L", fontsize=7, color="w", fontweight="bold")
    ax.text(1.25, 0.06, "R", fontsize=7, color="w", fontweight="bold", ha="right")
    for o in OBJECTS:
        az, el = np.degrees(np.arctan2(o[1], o[0])), np.degrees(np.arcsin(o[2] / np.linalg.norm(o)))
        ax.plot(*laeap_xy(az, el), "^", mfc="none", mec="w", ms=7, mew=1.0)
    ax.set_xlim(-R2, R2); ax.set_ylim(-R2, R2); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("d) Strongest Echo per Direction", loc="left", fontsize=9.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label("dB", fontsize=8)
    fig.savefig(FIG / "ertis.pdf")
    plt.close(fig)
    return paths


# ------------------------------------------------------------------ 6. ideal against measured
def fig_real():
    rng = np.random.default_rng(6)
    prof = es.SensorProfile(HERE / "data" / "ertis_hall_profile.npz")
    mics = prof.mic
    em = prof.emitter
    paths = es.points(OBJECTS, sigma=0.025) + es.shoebox(em, E_ROOM_LO, E_ROOM_HI, 2, gamma=1.0)
    ns = k_of_r(6.0)
    D = es.piston(3e-3)
    f, S = es.render(paths, mics, emitter=em, call=prof.call, n_samples=ns, emitter_gain=D, spectrum=True)
    nfft = 1 << int(np.ceil(np.log2(ns + len(prof.call))))
    Sb = np.fft.rfft(prof.call, nfft)
    # realistic: fitted response H(f) and front-end latency, then background, noise, interference, lines, saturation
    X = S * Sb[None] * prof.response(f)[None] * np.exp(-2j * np.pi * f * prof.latency / FS)[None]
    xe = np.fft.irfft(X, nfft)[:, :ns]
    xn = prof.noise(ns, rng)
    xr = prof.saturate(xe + prof.background(ns) + xn)
    # ideal: one flat gain with the same in-band power as H(f), no latency, white noise in 20-80 kHz with the in-band
    # power of the measured noise and interference
    inb_f = (f >= 20e3) & (f <= 80e3)
    h_bar = np.sqrt(np.mean(prof.response(f[inb_f]) ** 2))
    xi = np.fft.irfft(S * Sb[None] * h_bar, nfft)[:, :ns]
    fb = np.fft.rfftfreq(ns, 1 / FS)
    Xn = np.fft.rfft(xn, axis=-1)
    inb = (fb >= 20e3) & (fb <= 80e3)
    sig_in = np.sqrt(np.sum(np.abs(Xn[:, inb]) ** 2) / np.sum(np.abs(Xn) ** 2)) * xn.std()
    xi_s = xi + es.band_noise(xi.shape, sig_in, rng)
    rr = r_of_k(np.arange(ns))

    def psd(x, ra, rb, nf=1024):
        seg = x[:, k_of_r(ra):k_of_r(rb)]
        W = np.hanning(nf)
        P_ = np.mean([(np.abs(np.fft.rfft(seg[:, j:j + nf] * W, axis=-1)) ** 2).mean(0)
                      for j in range(0, seg.shape[1] - nf + 1, nf // 2)], 0)
        return P_, np.fft.rfftfreq(nf, 1 / FS)
    pr, fr = psd(xr, 4.5, 6.0)
    pi_, _ = psd(xi_s, 4.5, 6.0)
    ref_n = pr.max()
    th = np.arange(-90, 90.5, 1.0)
    k0 = k_of_r(1.0)
    rc, Pi = energyscape(xi_s, mics, prof.call, th, k0)
    _, Pr = energyscape(xr, mics, prof.call, th, k0)
    num("latSamples", prof.latency, "{:.1f}"); num("latMm", prof.latency / FS * C / 2 * 1e3, "{:.0f}")
    num("clipLevel", prof.clip, "{:.1f}")
    num("bgMax", np.abs(prof.bg).max(), "{:.2f}")
    sel = (fr > 20e3) & (fr < 80e3)
    num("interfPeak", fr[sel][np.argmax(pr[sel])] / 1e3, "{:.0f}")
    num("interfAbove", 10 * np.log10(pr[sel].max() / np.median(pr[sel])), "{:.0f}")
    num("Hspan", np.ptp(prof.H_db[(prof.f >= 20e3) & (prof.f <= 80e3)]), "{:.0f}")
    m = (rc > 2.0) & (rc < 4.5)
    num("floorIdeal", np.median(Pi[:, m]), "{:.0f}"); num("floorReal", np.median(Pr[:, m]), "{:.0f}")
    near = rc < 1.0
    num("ringReal", Pr[:, near & (rc > 0.3)].max(), "{:.0f}")

    fig = plt.figure(figsize=(7.2, 4.3))
    gs = fig.add_gridspec(2, 2, wspace=0.42, hspace=0.55, width_ratios=[1, 1.1])
    ax = fig.add_subplot(gs[0, 0])
    k = slice(0, k_of_r(1.0))
    ax.plot(rr[k], xr[0, k], color=MAGENTA, lw=0.5, label="with the measured components")
    ax.plot(rr[k], xi_s[0, k], color=GREY, lw=0.5, label="ideal simulator")
    ax.axhline(prof.clip, color=INK, lw=0.5, ls=":"); ax.axhline(-prof.clip, color=INK, lw=0.5, ls=":")
    ax.set_xlim(0, 1.0); ax.set_ylim(-0.6, 0.6)
    ax.set_xlabel(r"Range $r$ (m)"); ax.set_ylabel(r"$s_{M_1}[k]$")
    ax.set_title("a) One Microphone, First Meter", loc="left", fontsize=9.5)
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(fr / 1e3, 10 * np.log10(pr / ref_n), color=MAGENTA, lw=0.9)
    ax.plot(fr / 1e3, 10 * np.log10(pi_ / ref_n), color=GREY, lw=0.9)
    Hd = prof.H_db
    fh = (prof.f >= 15e3) & (prof.f <= 85e3)
    ax.plot(prof.f[fh] / 1e3, 2 * (Hd[fh] - Hd[fh].max()), color=TEAL, lw=1.2,
            label=r"response $|H(f)|^2$")
    ax.axvspan(20, 80, color="#eeeeee", zorder=0)
    ax.set_xlim(0, 150); ax.set_ylim(-60, 5)
    ax.set_xlabel(r"Frequency $f$ (kHz)"); ax.set_ylabel("Power (dB)")
    ax.set_title("b) Noise Spectrum and Response", loc="left", fontsize=9.5)
    ax = fig.add_subplot(gs[1, 0])
    draw_es(ax, fig, th, rc, Pi, "c) Ideal Simulator", marks=True, r0=0.05, note="objects lost in the noise")
    ax = fig.add_subplot(gs[1, 1])
    draw_es(ax, fig, th, rc, Pr, "d) With Measured Components", marks=True, r0=0.05, note="objects lost in the noise")
    h, lab = fig.axes[0].get_legend_handles_labels()
    h2, lab2 = fig.axes[1].get_legend_handles_labels()
    fig.legend(h + h2, lab + lab2, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0), **LEG)
    fig.savefig(FIG / "real.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ numbers of the medium
def medium_numbers():
    a20, a50, a80 = es.absorption_db_per_m(np.array([20e3, 50e3, 80e3]))
    num("aTwenty", a20, "{:.2f}"); num("aEighty", a80, "{:.1f}")
    num("aDiffTenM", (a80 - a20) * 10, "{:.0f}")
    dc = 331.3 * (np.sqrt(1 + 30 / 273.15) - np.sqrt(1 + 20 / 273.15))
    num("dcTen", dc, "{:.1f}"); num("dRangeTen", 5 * dc / C * 100, "{:.0f}")
    num("phEighty", 180 * 80e3 / FS, "{:.0f}")
    num("lamEighty", C / 80e3 * 1e3, "{:.1f}"); num("lamTwenty", C / 20e3 * 1e3, "{:.1f}")
    num("lamEightyQuarter", C / 80e3 / 4 * 1e3, "{:.1f}")


def write_numbers():
    L = ["% generated by code/make_figures.py"]
    for n, v in NUM.items():
        L.append("\\newcommand{\\" + n + "}{" + v + "}")
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    num("callMs", len(CALL) / FS * 1e3, "{:.1f}")
    num("phEighty", 180 * 80e3 / FS, "{:.0f}")         # half a sample of phase at 80 kHz (text, section 1)
    only = sys.argv[1:]
    for name, fn in (("idea", fig_idea), ("room", fig_room), ("plate", fig_plate),
                     ("ertis", fig_ertis), ("real", fig_real), ("medium", medium_numbers)):
        if not only or name in only:
            fn()
    if only:                                            # keep the numbers of the figures not remade
        old = FIG / "numbers.tex"
        if old.exists():
            import re
            for n, v in re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", old.read_text(encoding="utf-8")):
                NUM.setdefault(n, v)
    write_numbers()


if __name__ == "__main__":
    main()
