"""Figures and numbers for book chapter 16.1, "Your Own Motion Can Be Your Teacher". Writes figures/*.pdf and figures/numbers.tex.

The note builds up the self-supervised loop (encode, warp by the own motion, render, compare) from simple to complex:
  1. the whole message (idea.pdf): the loop, and a line array driving past one reflector, whose echo follows the
     acoustic flow while its sidelobe does not,
  2. one channel per direction (directivity.pdf): a sensor with an unknown directivity B(theta) learns it from the
     echoes of a drive, because the same reflector is seen from several directions. Encoder: the peaks of the image
     divided by the current G. Warp: the exact rigid motion of the odometry. Renderer: the current G and r^-4.
     Loss: log-domain squared error. Compared: drive and turn, drive straight, shuffled odometry.
  3. the eRTIS: only the numbers of the project 2026 - Sonar Deconvolution (IEEE SPL submission), from
     data/spl_table.json (copied from papers/ieee-spl/figures/ at commit 9f6c30c). The figure is the library image.
  The two ears of a bat (hrtf.pdf, ertf_learned.pdf and their data) moved to 16.2 on 2026-11-25 (Jan: learning
     the HRTF is one chapter, 16.2).

Notation as in the skill pebm-notes: frame x forward, y left, azimuth theta positive to the left, pose of the robot
at ping t x_t = [x_w, y_w, gamma]^T (as in 15.3), range r, ULA along y with N microphones, steering vector v(psi),
weights w = v(psi_0)/N, PSF K (as in 10.6). The scene map of ping t is e_t(r, theta) (as e in 10.6).
"""
import json
import re
import sys
import time
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.ndimage import map_coordinates, maximum_filter
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply  # noqa: E402

FIG = HERE / "figures"
RES = HERE / "results"                       # cached results of the slow simulations (delete or use --fresh)
FRESH = "--fresh" in sys.argv
DATA = HERE / "data"
INK = "#252D32"
DEG = r"$^\circ$"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)
NUM = {}

C = 343.0
F0 = 40e3
LAM = C / F0
LN10 = np.log(10) / 10

# ------------------------------------------------------------------ the image grid (sensor frame, plane)
DR, DTH = 0.05, 1.0
R = np.arange(0.3, 4.0001, DR)
TH = np.arange(-80, 80.01, DTH)
NR, NT = len(R), len(TH)
RR, TT = np.meshgrid(R, TH, indexing="ij")
N0 = 1e-3                                   # noise floor of the image (arbitrary units)
STEP = 0.1                                  # one ping every 10 cm of travel


def path(n, mode="drive", turn=3.0, seed=0):
    """Poses x_t = (x_w, y_w, gamma) of a robot that pings every STEP m. mode: drive (smooth turns up to `turn`
    degrees per ping), straight."""
    rng = np.random.default_rng(seed)
    k = np.arange(n)
    dg = np.zeros(n)
    if mode == "drive":
        for _ in range(4):
            dg += rng.normal(0, 1) * np.sin(2 * np.pi * k / rng.uniform(40, 120) + rng.uniform(0, 6))
        dg = np.radians(turn) * dg / np.abs(dg).max()
    g = np.cumsum(dg)
    return np.stack([np.cumsum(STEP * np.cos(g)), np.cumsum(STEP * np.sin(g)), g], 1)


def world(poses, dens=0.6, seed=0):
    """Static point reflectors around the path, density dens per m^2, strengths over 20 dB."""
    rng = np.random.default_rng(seed + 100)
    x0, x1 = poses[:, 0].min() - 5, poses[:, 0].max() + 5
    y0, y1 = poses[:, 1].min() - 5, poses[:, 1].max() + 5
    n = rng.poisson(dens * (x1 - x0) * (y1 - y0))
    return np.stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)], 1), 10 ** rng.uniform(-1, 1, n)


def to_sensor(P, pose):
    """World points P [J, 2] into range r and azimuth theta (deg) in the sensor frame of the pose."""
    x, y, g = pose
    dx, dy = P[:, 0] - x, P[:, 1] - y
    xs = np.cos(g) * dx + np.sin(g) * dy
    ys = -np.sin(g) * dx + np.cos(g) * dy
    return np.hypot(xs, ys), np.degrees(np.arctan2(ys, xs))


def to_world(r, th, pose):
    x, y, g = pose
    xs, ys = r * np.cos(np.radians(th)), r * np.sin(np.radians(th))
    return np.stack([x + np.cos(g) * xs - np.sin(g) * ys, y + np.sin(g) * xs + np.cos(g) * ys], -1)


def warp_pts(r, th, p1, p2):
    """The warp W: a static point seen at (r, theta) from pose p1, seen from pose p2 (exact rigid motion)."""
    return to_sensor(to_world(r, th, p1), p2)


def rel_apply(poses, t, u, f):
    """Shuffled odometry: the relative motion from ping u to u+f, applied at ping t."""
    x1, y1, g1 = poses[u]
    x2, y2, g2 = poses[u + f]
    dx, dy = x2 - x1, y2 - y1
    lx, ly = np.cos(g1) * dx + np.sin(g1) * dy, -np.sin(g1) * dx + np.cos(g1) * dy
    xt, yt, gt = poses[t]
    return np.array([xt + np.cos(gt) * lx - np.sin(gt) * ly, yt + np.sin(gt) * lx + np.cos(gt) * ly, gt + g2 - g1])


def source_coords(p1, p2):
    """For every cell of the image of pose p2, its (r, theta) in the frame of pose p1."""
    r, th = to_sensor(to_world(RR.ravel(), TT.ravel(), p2), p1)
    return r.reshape(NR, NT), th.reshape(NR, NT)


# ================================================================== 1. one channel: an unknown directivity
SIG_TH, SIG_R = 2.5, 0.06                    # image blur of one echo (known): 2.5 deg, 6 cm
FLUCT_DB = 2.0                               # echo level fluctuation from ping to ping (dB rms)
NB = 8                                       # Chebyshev terms of the learned directivity


def g_true_db(th):
    """The true two-way directivity B(theta) of the sensor in dB, its axis 8 deg to the left, with a ripple."""
    return -14 * ((th - 8) / 70) ** 2 + 1.2 * np.sin(np.radians(th) * 3.5)


def basis(th):
    z = np.asarray(th) / 80.0
    return np.stack([np.polynomial.chebyshev.chebval(z, np.eye(NB + 1)[m]) for m in range(1, NB + 1)], -1)


def g_model_db(c, th):
    """Learned directivity in dB, with the gauge B(0) = 0 dB."""
    return (basis(th) - basis(np.zeros(1))) @ c


def image_onechan(Pw, a, pose, rng):
    r, th = to_sensor(Pw, pose)
    ok = (r > 0.2) & (r < 4.3) & (np.abs(th) < 90)
    amp = a[ok] * 10 ** (g_true_db(th[ok]) / 10) * r[ok] ** -4 * 10 ** (rng.normal(0, FLUCT_DB, ok.sum()) / 10)
    Lr = np.exp(-(R[:, None] - r[ok][None]) ** 2 / (2 * SIG_R ** 2))
    Lt = np.exp(-(TH[:, None] - th[ok][None]) ** 2 / (2 * SIG_TH ** 2))
    return (Lr * amp) @ Lt.T + N0 * rng.exponential(size=(NR, NT))


def peaks(img, thr=20 * N0):
    m = (img == maximum_filter(img, size=(5, 5))) & (img > thr)
    return RR[m], TT[m], img[m]


def pairs_onechan(imgs, poses, F=4, shuffle=False, seed=0):
    """Encode (peaks), warp (odometry) and collect, for every pair (t, t+f), what the renderer needs: the basis
    difference b(theta') - b(theta), the encoded level times (r/r')^4, and the measured log level at t+f."""
    rng = np.random.default_rng(seed)
    T = len(imgs)
    Pb, B, Y = [], [], []
    pk = [peaks(im) for im in imgs]
    for t in range(T - F):
        r, th, L = pk[t]
        for f in range(1, F + 1):
            p2 = rel_apply(poses, t, rng.integers(0, T - F), f) if shuffle else poses[t + f]
            r2, th2 = warp_pts(r, th, poses[t], p2)
            ok = (np.abs(th2) < 74) & (r2 > 0.4) & (r2 < 3.8) & (np.abs(th) < 74)
            if not ok.any():
                continue
            v = map_coordinates(imgs[t + f], [(r2[ok] - R[0]) / DR, (th2[ok] - TH[0]) / DTH], order=1)
            Pb.append(basis(th2[ok]) - basis(th[ok]))
            B.append(L[ok] * (r[ok] / r2[ok]) ** 4)
            Y.append(np.log(v + N0))
    return np.concatenate(Pb), np.concatenate(B), np.concatenate(Y)


def fit_directivity(Pb, B, Y):
    """Minimize the prediction loss over the directivity coefficients (L-BFGS, analytic gradient)."""
    def fg(c):
        Q = np.exp(LN10 * Pb @ c) * B
        e = np.log(Q + N0) - Y
        return (e ** 2).mean(), 2 * ((e * Q / (Q + N0))[:, None] * LN10 * Pb).mean(0)
    return minimize(fg, np.zeros(NB), jac=True, method="L-BFGS-B").x


def rms_err(c, thv=np.arange(-70, 71, 1.0)):
    d = g_model_db(c, thv) - (g_true_db(thv) - g_true_db(0))
    return np.sqrt(((d - d.mean()) ** 2).mean())


def run_onechan(n, mode, seed):
    poses = path(n, mode="straight" if mode == "straight" else "drive", seed=seed)
    Pw, a = world(poses, seed=seed)
    rng = np.random.default_rng(50 + seed)
    imgs = [image_onechan(Pw, a, p, rng) for p in poses]
    c = fit_directivity(*pairs_onechan(imgs, poses, shuffle=(mode == "shuffled"), seed=seed))
    return c, poses, Pw


def fig_directivity():
    modes = [("drive", "Drive and turn", MAGENTA, "-"), ("straight", "Drive straight", TEAL, "--"),
             ("shuffled", "Shuffled odometry", GREY, "-")]
    n_main = 400
    ns = [25, 50, 100, 200, 400]
    seeds = range(1, 6)
    cache = RES / "directivity.npz"
    if cache.exists() and not FRESH:
        z = np.load(cache)
        res = {m: (z[f"c_{m}"], z["poses"], z["Pw"]) for m, *_ in modes}
        curves = {m: list(z[f"curve_{m}"]) for m, *_ in modes}
    else:
        res = {m: run_onechan(n_main, m, seed=1) for m, *_ in modes}
        curves = {m: [np.median([rms_err(run_onechan(n, m, s)[0]) for s in seeds]) for n in ns] for m, *_ in modes}
        np.savez(cache, poses=res["drive"][1], Pw=res["drive"][2], **{f"c_{m}": res[m][0] for m, *_ in modes},
                 **{f"curve_{m}": np.array(curves[m]) for m, *_ in modes})
    thv = np.arange(-75, 76, 1.0)
    flat = np.sqrt(((g_true_db(thv[np.abs(thv) <= 70]) - g_true_db(thv[np.abs(thv) <= 70]).mean()) ** 2).mean())

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[0.95, 1.0, 1.05], wspace=0.58))
    a = ax[0]
    poses, Pw = res["drive"][1], res["drive"][2]
    near = np.min(np.hypot(Pw[:, None, 0] - poses[None, :, 0], Pw[:, None, 1] - poses[None, :, 1]), 1) < 3
    a.plot(Pw[near, 1], Pw[near, 0], "^", ms=2.5, color=INK, mfc="none", mew=0.6)
    a.plot(poses[:, 1], poses[:, 0], color=MAGENTA, lw=1.5)
    for t in (0, 200, 399):
        x, y, g = poses[t]
        a.plot(y, x, "o", color=INK, ms=3)
        a.plot([y, y + 1.8 * np.sin(g)], [x, x + 1.8 * np.cos(g)], color=MAGENTA, lw=1.5)
        a.plot([y, y + 1.8 * np.cos(g)], [x, x - 1.8 * np.sin(g)], color=TEAL, lw=1.5)
    a.set_aspect("equal", adjustable="datalim")
    a.invert_xaxis()
    a.set_xlabel(r"$y_w$ (m)")
    a.set_ylabel(r"$x_w$ (m)")
    a.set_title("a) The Drive", loc="left")

    a = ax[1]
    a.plot(thv, g_true_db(thv) - g_true_db(0), color=INK, lw=2.2, label="True $s(\\theta)$")
    a.axhline(0, color=INK, lw=0.8, ls=":", label="Flat start (not learned)")
    for m, lab, col, ls in modes:
        a.plot(thv, g_model_db(res[m][0], thv), color=col, ls=ls, lw=1.5, label=lab)
    a.set_xlim(-75, 75)
    a.set_ylim(-20, 4)
    a.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")")
    a.set_ylabel("Sensitivity $s$ (dB)")
    a.set_title("b) Sensitivity Over Azimuth", loc="left")

    a = ax[2]
    for m, lab, col, ls in modes:
        a.plot(ns, curves[m], "o", color=col, ls=ls, lw=1.5, ms=4)
    a.axhline(flat, color=INK, ls=":", lw=0.8)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xticks(ns)
    a.set_xticklabels([str(n) for n in ns])
    a.xaxis.set_minor_formatter(plt.NullFormatter())
    a.set_yticks([1, 2, 5, 10, 20])
    a.set_yticklabels(["1", "2", "5", "10", "20"])
    a.yaxis.set_minor_formatter(plt.NullFormatter())
    a.set_xlabel("Number of pings")
    a.set_ylabel("Rms error of $s$ (dB)")
    a.set_title("c) Error Over the Pings", loc="left", pad=8)
    h, lab = ax[1].get_legend_handles_labels()
    fig.subplots_adjust(left=0.08, right=0.97, top=0.9, bottom=0.34)
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False, handlelength=2.2)
    fig.savefig(FIG / "directivity.pdf")
    plt.close(fig)

    NUM["dirN"] = f"{n_main}"
    NUM["dirFluct"] = f"{FLUCT_DB:.0f}"
    NUM["dirDrive"] = f"{curves['drive'][-1]:.1f}"
    NUM["dirStraight"] = f"{curves['straight'][-1]:.1f}"
    NUM["dirShuffled"] = f"{curves['shuffled'][-1]:.0f}"
    NUM["dirFlat"] = f"{flat:.1f}"
    NUM["dirDriveShort"] = f"{curves['drive'][0]:.1f}"
    NUM["dirNshort"] = f"{ns[0]}"
    NUM["dirAxis"] = "8"
    NUM["dirEdge"] = f"{g_true_db(-75) - g_true_db(0):.0f}"
    NUM["dirEdgeLeft"] = f"{g_true_db(75) - g_true_db(0):.0f}"
    NUM["dirNb"] = f"{NB}"
    NUM["dirSeeds"] = f"{len(seeds)}"


# ================================================================== the line array of the overview figure
NM = 8                                       # microphones of the ULA
D_ULA = LAM / 2
PY = (np.arange(NM) - (NM - 1) / 2) * D_ULA


def steer(th, delta):
    """Response of the array (with phase errors delta) to a far source in direction theta, [len(th), N]."""
    return np.exp(1j * 2 * np.pi / LAM * np.outer(np.sin(np.radians(th)), PY) + 1j * delta)


# ================================================================== 0. the whole message
def fig_idea():
    # Jan, v2 review: "still so much whitespace. Can you put b next to a, same height?" -> one row, a and b side by
    # side at the same height, the legend of b in one row underneath
    # v3 review again ("still so much whitespace"): the loop fills the whole height of panel b, three-line boxes so
    # that no label runs out of its box, and the shared legend sits right under the panels
    fig = plt.figure(figsize=(7.2, 3.05))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.0], wspace=0.22, left=0.005, right=0.895, top=0.91,
                          bottom=0.2)
    a = fig.add_subplot(gs[0])
    a.set_xlim(-0.05, 9.55)
    a.set_ylim(-1.45, 5.25)
    a.axis("off")

    def box(x, y, w, h, text, ec, fc="white", lw=1.4, fs=7.5):
        a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.06,rounding_size=0.15",
                                   ec=ec, fc=fc, lw=lw))
        a.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.25)

    def arrow(p, q, col=INK, ls="-", rad=0.0):
        a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=col, lw=1.2, ls=ls,
                                    connectionstyle=f"arc3,rad={rad}"))
    y1, y2, h = 4.2, 0.9, 1.55
    xs, w = [0.85, 3.3, 5.75, 8.45], [1.7, 1.75, 1.75, 1.9]
    box(xs[0], y1, w[0], h, "Image of\nping $t$\n$P_t(r,\\theta)$", INK, "#f3f3f3")
    box(xs[1], y1, w[1], h, "Encode\n$\\mathcal{U}$", MAGENTA)
    box(xs[2], y1, w[2], h, "Scene\n$\\hat e_t(r,\\theta)$", INK, "#f3f3f3")
    box(xs[3], y1, w[3], h, "Warp\n$\\mathcal{W}_{t\\to t'}$\nacoustic flow", GREY)
    box(xs[3], y2, w[3], h, "Render\n$\\mathcal{G}$\nsensor model", MAGENTA)
    box(xs[2], y2, w[2], h, "Prediction\n$\\hat P_{t'}(r,\\theta)$", INK, "#f3f3f3")
    box(xs[1], y2, w[1], h, "Compare\n$\\mathcal{J}(P_{t'}, \\hat P_{t'})$", INK)
    box(xs[0], y2, w[0], h, "Image of\nping $t'$\n$P_{t'}(r,\\theta)$", INK, "#f3f3f3")
    g = 0.1
    for i in range(3):
        arrow((xs[i] + w[i] / 2 + g, y1), (xs[i + 1] - w[i + 1] / 2 - g, y1))
    # Jan, v4 and v5 ('these are still not good'): no box in the way any more, one straight arrow from Warp to
    # Render, with the odometry that drives the warp as a label beside it
    arrow((xs[3], y1 - h / 2 - g), (xs[3], y2 + h / 2 + g))
    arrow((xs[3] - w[3] / 2 - g, y2), (xs[2] + w[2] / 2 + g, y2))
    arrow((xs[2] - w[2] / 2 - g, y2), (xs[1] + w[1] / 2 + g, y2))
    arrow((xs[0] + w[0] / 2 + g, y2), (xs[1] - w[1] / 2 - g, y2))
    a.text(xs[3] - 0.18, (y1 + y2) / 2, "odometry\n$\\vec x_t \\rightarrow \\vec x_{t'}$", ha="right", va="center",
           fontsize=8, color=GREY, linespacing=1.3)
    arrow((xs[1], y2 + h / 2 + g), (xs[1], y1 - h / 2 - g), col=MAGENTA, ls="--")
    a.text(xs[1] - 0.15, (y1 + y2) / 2, "update $\\mathcal{U}$\nand $\\mathcal{G}$", ha="right", va="center",
           fontsize=8, color=MAGENTA)
    # Jan, v4 and v5: the update of the renderer runs under the bottom row, from Compare to Render, where it
    # crosses nothing
    a.add_patch(FancyArrowPatch((xs[1], y2 - h / 2 - g), (xs[3], y2 - h / 2 - g),
                                arrowstyle="-|>", mutation_scale=11, color=MAGENTA, lw=1.2, ls="--",
                                connectionstyle="arc3,rad=0.22"))
    a.text(4.75, -1.25, "learned: magenta frame    fixed by physics: gray frame", fontsize=8, color=INK,
           ha="center")
    a.set_title("a) Self-Supervised Loop", loc="left")

    # b) a ULA of 8 at 40 kHz drives past one reflector: the echo follows the flow, the sidelobe does not
    n = 16
    poses = np.stack([np.arange(n) * STEP, np.zeros(n), np.zeros(n)], 1)
    P1 = np.array([[2.2, 0.55]])
    thv = np.arange(-90, 90.01, 0.25)
    Wv = steer(thv, np.zeros(NM)) / NM
    wf = []
    th1 = []
    for p in poses:
        r, th = to_sensor(P1, p)
        th1.append(th[0])
        b = np.abs(Wv.conj() @ steer(th, np.zeros(NM)).T)[:, 0] ** 2
        wf.append(10 * np.log10(b + 1e-6))
    wf = np.array(wf)
    # strongest sidelobe at ping 0, on the right of the main lobe
    b0 = wf[0]
    i1 = np.argmin(np.abs(thv - th1[0]))
    cand = [i for i in range(1, len(thv) - 1) if b0[i] > b0[i - 1] and b0[i] >= b0[i + 1] and thv[i] < th1[0] - 12]
    isd = max(cand, key=lambda i: b0[i])
    r0 = to_sensor(P1, poses[0])[0][0]
    ghost_w = to_world(np.array([r0]), np.array([thv[isd]]), poses[0])
    th_ghost_pred = [to_sensor(ghost_w, p)[1][0] for p in poses]
    # where the sidelobe really is: same offset in sin(theta) as at ping 0
    du = np.sin(np.radians(thv[isd])) - np.sin(np.radians(th1[0]))
    th_side = np.degrees(np.arcsin(np.clip(np.sin(np.radians(th1)) + du, -1, 1)))
    a = fig.add_subplot(gs[1])
    k = np.arange(n)
    a.pcolormesh(thv, k, np.clip(wf, -30, 0), vmin=-30, vmax=0, cmap=CMAP, shading="nearest", rasterized=True)
    a.plot(th1, k, color=MAGENTA, ls="--", lw=1.8, label="Flow of the reflector")
    a.plot(th_ghost_pred, k, color="white", ls="--", lw=2.0, label="Flow if the sidelobe were a reflector",
           path_effects=[pe.Stroke(linewidth=3.6, foreground=INK), pe.Normal()])
    a.plot(th_side, k, color=INK, ls=":", lw=1.6, label="The sidelobe, as measured")
    a.set_xlim(-90, 90)
    a.set_ylim(-0.5, n - 0.5)
    a.set_yticks(np.arange(0, n, 3))
    a.grid(False)
    a.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")")
    a.set_ylabel(r"Ping $t$ (every 10 cm)")
    a.set_title("b) Echo and Sidelobe Over the Pings", loc="left")
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(-30, 0))
    cb = fig.colorbar(sm, ax=a, fraction=0.05, pad=0.03)
    cb.set_label("Beam power (dB)")
    h, lab = a.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=3, **LEG)
    fig.savefig(FIG / "idea.pdf")
    plt.close(fig)
    NUM["idR"] = f"{r0:.1f}"
    NUM["idThStart"] = f"{th1[0]:.0f}"
    NUM["idThEnd"] = f"{th1[-1]:.0f}"
    NUM["idSideStart"] = f"{thv[isd]:.0f}"
    NUM["idSideEnd"] = f"{th_side[-1]:.0f}"
    NUM["idGhostEnd"] = f"{th_ghost_pred[-1]:.0f}"
    NUM["idSideLev"] = f"{b0[isd] - b0[i1]:.0f}"
    NUM["idDist"] = f"{(n - 1) * STEP * 100:.0f}"
    NUM["idPings"] = f"{n}"
    NUM["psfN"] = f"{NM}"


# ================================================================== 3. the real eRTIS (replot)
def numbers_ertis():
    """Numbers of the sonar deconvolution project (the figure itself is the library image of the paper)."""
    tb = json.loads((DATA / "spl_table.json").read_text())
    NUM["splMain"] = f"{100 * tb['main']['E']:.0f}"
    NUM["splDas"] = f"{100 * tb['DAS']['E']:.0f}"
    NUM["splNoMotion"] = f"{100 * tb['nomotion']['E']:.0f}"
    NUM["splFrozen"] = f"{100 * tb['frozenfwd']['E']:.0f}"


def write_numbers():
    L = ["% generated by code/make_figures.py"]
    for k, v in NUM.items():
        assert re.fullmatch(r"[a-zA-Z]+", k), k
        L.append("\\newcommand{\\" + k + "}{" + v + "}")
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")


def main():
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    apply()
    for f in (fig_idea, numbers_ertis, fig_directivity):
        t0 = time.time()
        f()
        print(f"{f.__name__}: {time.time() - t0:.0f} s")
    write_numbers()


if __name__ == "__main__":
    main()
