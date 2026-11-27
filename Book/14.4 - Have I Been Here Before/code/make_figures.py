"""Figures and numbers for book note 15.4, "Have I Been Here Before? Data Association and Loop Closure With Sonar".
Writes figures/*.pdf, figures/numbers.tex.

Sources:
  idea.pdf      replotted from the BatSLAM 2.0 ablation runs on the development drive (route 3, seed 1), the full system
                and the naive variant (single views, no gates, no link management): data/batslam2_{full,naive}_r3.npz and
                *_summary.json, copied from `Work/Projects/2026 - BatSLAM2/results/hc_ablation/{full,naive}__r3_b0_s1/`
                (links.npz, summary.json, git commit 71cc6e1).
  ablations     data/batslam2_tab_ablation{,_hard}.tex and data/batslam2_numbers.tex, copied from
                `2026-batslam2-release/paper/generated/` (commit 2eb7769).
  numbers       data/rtisslam_real_forest_numbers.json (`2026 - RTISSLAM Real/report/forest_seq1/numbers.json`, commit
                5c0dc2c) and data/rtisslam3d_numbers.json (`2026 - RTISSLAM 3D/paper/numbers.json`, commit 40d2a83).
  everything else is simulated with code/sim.py (a 2D world of specular walls, corners and points, see there).

Notation (skill pebm-notes): azimuth theta positive to the left, pose x_t = (x_w, y_w, gamma), heading gamma.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401
import sim  # noqa: E402

FIG = HERE / "figures"
DATA = HERE / "data"
INK = "#252D32"
LIGHT = "#c9ced3"
W2 = 7.2
NUM = {}


def cmd(name, val):
    NUM[name] = val


def triad(ax, x0, y0, h=0.0, L=1.0, lw=1.4, zorder=8):
    f = np.array([np.cos(h), np.sin(h)])
    l = np.array([-f[1], f[0]])
    for vec, col in [(f, MAGENTA), (l, TEAL)]:
        ax.annotate("", (x0 + L * vec[0], y0 + L * vec[1]), (x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=8),
                    zorder=zorder)
    ax.plot(x0, y0, "o", color=INK, ms=3.5, mec="white", mew=0.7, zorder=zorder + 1)


def legend_below(fig, hs, y=0.0, ncol=4):
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=9.5, frameon=False)


# ====================================================================================================== Fig. 1, idea
def ate(a, b):
    return float(np.sqrt(np.mean(np.sum((a[:, :2] - b[:, :2]) ** 2, 1))))


def fig_idea():
    """BatSLAM 2.0 on its development drive: single views against verified sequences."""
    runs = {}
    for key in ("naive", "full"):
        d = np.load(DATA / f"batslam2_{key}_r3.npz")
        s = json.loads((DATA / f"batslam2_{key}_r3_summary.json").read_text().replace("NaN", "null"))
        runs[key] = (d, s)
    fig, axs = plt.subplots(2, 2, figsize=(W2, 4.7), gridspec_kw=dict(wspace=0.06, hspace=0.25))
    titles = {"naive": ("a) Single Views: Links", "b) Single Views: Map"),
              "full": ("c) Verified Sequences: Links", "d) Verified Sequences: Map")}
    for row, key in enumerate(("naive", "full")):
        d, s = runs[key]
        gt, est = d["gt"], d["slam"]
        q, a, ok = d["query"], d["anchor"], d["correct"]
        ax = axs[row, 0]
        ax.plot(gt[:, 0], gt[:, 1], color=LIGHT, lw=0.8, zorder=1)
        bad = np.where(~ok)[0]
        for k in bad:
            ax.plot([gt[q[k], 0], gt[a[k], 0]], [gt[q[k], 1], gt[a[k], 1]], color=GREY, lw=0.4, alpha=0.5, zorder=2)
        good = np.where(ok)[0]
        ax.plot(gt[q[good], 0], gt[q[good], 1], "o", color=MAGENTA, ms=1.4, mec="none", alpha=0.6, zorder=3)
        ax.set_title(titles[key][0], loc="left", fontsize=9)
        ax = axs[row, 1]
        ax.plot(est[:, 0], est[:, 1], color=MAGENTA if key == "full" else GREY, lw=1.0, zorder=2)
        ax.plot(gt[:, 0], gt[:, 1], color=INK, lw=0.5, zorder=3)
        ax.set_title(titles[key][1], loc="left", fontsize=9)
        for ax in axs[row]:
            ax.set_aspect("equal")
            ax.set_xlim(-4, 38); ax.set_ylim(-3, 22)
            ax.set_xticks([0, 10, 20, 30]); ax.set_yticks([0, 10, 20])
        axs[row, 0].set_ylabel(r"$y_w$ (m)")
        axs[row, 1].set_yticklabels([])
        nm = key.capitalize()
        cmd("idea" + nm + "Links", f"{s['n_links']:,}".replace(",", "{,}"))
        cmd("idea" + nm + "Wrong", f"{s['n_false_links']:d}")
        cmd("idea" + nm + "Commits", f"{s['n_hypotheses_committed']:d}")
        cmd("idea" + nm + "BadCommits", f"{s['n_bad_commits']:d}")
        cmd("idea" + nm + "Ate", f"{s['ate_slam']['rmse_m']:.1f}")
        cmd("idea" + nm + "Prec", f"{100 * s['link_precision']:.1f}")
        cmd("idea" + nm + "Ali", f"{s['ate_slam_aligned']['rmse_m']:.2f}")
    for ax in axs[1]:
        ax.set_xlabel(r"$x_w$ (m)")
    d, s = runs["full"]
    cmd("ideaOdoAte", f"{s['ate_odometry']['rmse_m']:.1f}")
    cmd("ideaPulses", f"{s['n_pulses']:,}".replace(",", "{,}"))
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(d["gt"][:, :2], axis=0), axis=1))][-1]
    cmd("ideaLen", f"{L:.0f}")
    hs = [Line2D([], [], color=MAGENTA, marker="o", ls="none", ms=3, label="correct link (at its query)"),
          Line2D([], [], color=GREY, lw=1.0, label="wrong link"),
          Line2D([], [], color=INK, lw=0.6, label="true path"),
          Line2D([], [], color=MAGENTA, lw=1.0, label="estimate, verified"),
          Line2D([], [], color=GREY, lw=1.0, ls="-", label="estimate, single views")]
    fig.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.2)
    legend_below(fig, hs, y=-0.01, ncol=3)
    fig.savefig(FIG / "idea.pdf"); plt.close(fig)


# ====================================================================================================== Fig. 2, pings
DT = 0.2                      # s between pings (5 pings per second)
V = 0.8                       # m/s
OMEGA = np.radians(45.0)      # rad/s, the robot is turning
SIG_R = 0.01                  # m, range noise of one echo
SIG_TH = np.radians(1.0)      # rad, bearing noise of one echo (a ULA of 16 at 40 kHz)
SIG_V = 0.05                  # m/s, odometry error of the speed
SIG_OM = np.radians(5.0)      # rad/s, odometry error of the turn rate
P_DET = 0.9                   # probability that an echo is detected in a ping
GATE = 9.21                   # chi-square, 2 degrees of freedom, 99 %


def move(r, th, ds, dg):
    """(r, theta) of static points after the sensor drove ds along an arc and turned by dg (sensor frame)."""
    x, y = r * np.cos(th), r * np.sin(th)
    tx, ty = ds * np.cos(dg / 2), ds * np.sin(dg / 2)
    c, s = np.cos(dg), np.sin(dg)
    xn = c * (x - tx) + s * (y - ty)
    yn = -s * (x - tx) + c * (y - ty)
    return np.hypot(xn, yn), np.arctan2(yn, xn)


def predict(r, th, ds, dg):
    """Flow prediction and its covariance [n, 2, 2] from the odometry uncertainty and the noise of both echoes."""
    rp, tp = move(r, th, ds, dg)
    e = 1e-5
    r1, t1 = move(r, th, ds + e, dg)
    r2, t2 = move(r, th, ds, dg + e)
    J = np.stack([np.stack([(r1 - rp) / e, (r2 - rp) / e], -1), np.stack([(t1 - tp) / e, (t2 - tp) / e], -1)], -2)
    Su = np.diag([(SIG_V * DT) ** 2, (SIG_OM * DT) ** 2])
    R = np.diag([SIG_R ** 2, SIG_TH ** 2])
    S = J @ Su @ J.transpose(0, 2, 1) + 2 * R
    return rp, tp, S


def maha(r_new, t_new, rp, tp, S):
    """Squared Mahalanobis distance [new, predicted]."""
    dr = r_new[:, None] - rp[None]
    dt = np.angle(np.exp(1j * (t_new[:, None] - tp[None])))
    Si = np.linalg.inv(S)[None]
    return dr ** 2 * Si[..., 0, 0] + 2 * dr * dt * Si[..., 0, 1] + dt ** 2 * Si[..., 1, 1]


def ping_pair(rng, n):
    r = np.sqrt(rng.uniform(0.5 ** 2, 4.5 ** 2, n))
    th = rng.uniform(-np.radians(80), np.radians(80), n)
    r2, t2 = move(r, th, V * DT, OMEGA * DT)
    det1, det2 = rng.random(n) < P_DET, rng.random(n) < P_DET
    det2 &= np.abs(t2) < np.radians(80)
    m1 = (r + rng.normal(0, SIG_R, n), th + rng.normal(0, SIG_TH, n))
    m2 = (r2 + rng.normal(0, SIG_R, n), t2 + rng.normal(0, SIG_TH, n))
    return m1, m2, np.where(det1)[0], np.where(det2)[0]


def associate(m1, m2, i1, i2, method, rng):
    """Returns the index (into the true points) of the old echo that each new echo is assigned to (-1: none)."""
    r1, t1 = m1[0][i1], m1[1][i1]
    r2, t2 = m2[0][i2], m2[1][i2]
    if method == "none":
        x1, y1 = r1 * np.cos(t1), r1 * np.sin(t1)
    else:
        ds = V * DT + rng.normal(0, SIG_V * DT)
        dg = OMEGA * DT + rng.normal(0, SIG_OM * DT)
        rp, tp, S = predict(r1, t1, ds, dg)
        x1, y1 = rp * np.cos(tp), rp * np.sin(tp)
    x2, y2 = r2 * np.cos(t2), r2 * np.sin(t2)
    if method in ("none", "pred"):
        d = (x2[:, None] - x1[None]) ** 2 + (y2[:, None] - y1[None]) ** 2
        return i1[np.argmin(d, 1)]
    d2 = maha(r2, t2, rp, tp, S)
    cost = np.where(d2 <= GATE, d2, 1e6)
    rows, cols = linear_sum_assignment(cost)
    out = -np.ones(len(i2), int)
    keep = cost[rows, cols] < 1e6
    out[rows[keep]] = i1[cols[keep]]
    return out


def pings_mc(qs, trials=400, seed=3):
    rng = np.random.default_rng(seed)
    res = {m: [] for m in ("none", "pred", "gate")}
    miss = []
    for q in qs:
        wrong = {m: 0 for m in res}
        tot, missed, pairs = 0, 0, 0
        for _ in range(trials):
            m1, m2, i1, i2 = ping_pair(rng, q)
            if len(i1) == 0 or len(i2) == 0:
                continue
            truth = np.where(np.isin(i2, i1), i2, -1)
            tot += len(i2)
            for m in res:
                a = associate(m1, m2, i1, i2, m, rng)
                wrong[m] += int(np.sum(a != truth))
                if m == "gate":
                    missed += int(np.sum((truth >= 0) & (a < 0)))
                    pairs += int(np.sum(truth >= 0))
        for m in res:
            res[m].append(wrong[m] / tot)
        miss.append(missed / pairs)
    return {m: np.array(v) for m, v in res.items()}, np.array(miss)


def pings_numbers():
    """Numbers of the association between pings for the text (the figure pings.pdf was removed in the style pass of
    2026-11-24, the simulation and its numbers stay)."""
    qs = np.array([6, 20])
    res, miss = pings_mc(qs)
    cmd("pgNoneTwenty", f"{100 * res['none'][1]:.0f}")
    cmd("pgPredTwenty", f"{100 * res['pred'][1]:.0f}")
    cmd("pgGateTwenty", f"{100 * res['gate'][1]:.1f}")
    cmd("pgNoneSix", f"{100 * res['none'][0]:.0f}")
    cmd("pgGateSix", f"{100 * res['gate'][0]:.1f}")


def fig_pings():
    """Not called any more (style pass 2026-11-24), kept for reference."""
    rng = np.random.default_rng(11)
    # panel a: a handful of points, a ghost and an oblique wall
    pts = np.array([[1.4, 0.9], [2.3, -0.2], [3.1, 0.6], [1.0, -0.4], [3.7, 1.6], [2.2, 1.5]])
    r, th = np.hypot(pts[:, 0], pts[:, 1]), np.arctan2(pts[:, 1], pts[:, 0])
    ds, dg = V * DT * 2, OMEGA * DT * 2        # two pings apart, so that the motion is visible
    r2, t2 = move(r, th, ds, dg)
    rp, tp, S = predict(r, th, ds, dg)
    S = S * 4                                    # the odometry error of two steps adds up roughly as 2^2 here
    fig = plt.figure(figsize=(W2, 3.0))
    ax = fig.add_axes([0.06, 0.24, 0.42, 0.66])
    # plotted as (y, x) with the y axis reversed, so that y points to the left and x up the page
    for k in range(len(r)):
        x0, y0 = r[k] * np.cos(th[k]), r[k] * np.sin(th[k])
        x1, y1 = r2[k] * np.cos(t2[k]), r2[k] * np.sin(t2[k])
        xp, yp = rp[k] * np.cos(tp[k]), rp[k] * np.sin(tp[k])
        # gate ellipse: map the (r, theta) covariance to (y, x) with the Jacobian of the polar transform
        Jp = np.array([[np.sin(tp[k]), rp[k] * np.cos(tp[k])],
                       [np.cos(tp[k]), -rp[k] * np.sin(tp[k])]])
        C = Jp @ S[k] @ Jp.T * GATE
        w, U = np.linalg.eigh(C)
        ang = np.degrees(np.arctan2(U[1, 1], U[0, 1]))
        ax.add_patch(Ellipse((yp, xp), 2 * np.sqrt(w[1]), 2 * np.sqrt(w[0]), angle=ang, fc="none",
                             ec=MAGENTA, lw=0.8, ls="--", zorder=3))
        ax.plot(y0, x0, "o", mfc="white", mec=INK, ms=4.5, zorder=4)
        ax.plot(y1, x1, "o", color=INK, ms=4, zorder=5)
        ax.annotate("", (y1, x1), (y0, x0), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.7,
                                                            mutation_scale=6, shrinkA=2.5, shrinkB=2.5), zorder=2)
    # a ghost: stands still in the sensor frame (a second sonar, synchronized, note 14)
    gx, gy = 3.0, 2.3
    ax.plot(gy, gx, "s", mfc="white", mec=INK, ms=6, zorder=4)
    ax.plot(gy, gx, "s", color=INK, ms=2.8, zorder=5)
    rg, tg = np.hypot(gx, gy), np.arctan2(gy, gx)
    rgp, tgp = move(np.array([rg]), np.array([tg]), ds, dg)
    ax.plot(rgp * np.sin(tgp), rgp * np.cos(tgp), "x", color=MAGENTA, ms=5, mew=1.0, zorder=5)
    ax.text(gy, gx + 0.25, "ghost", fontsize=7.5, color=INK, ha="center", va="bottom")
    # an oblique wall on the right: the echo is at the foot of the perpendicular, which slides along the wall
    a0, b0 = np.array([0.6, -2.6]), np.array([3.6, -1.2])

    def foot(a, b):
        sv = b - a
        return a + (-(a @ sv) / (sv @ sv)) * sv
    ends = np.array([a0, b0])
    rw, tw = move(np.hypot(ends[:, 0], ends[:, 1]), np.arctan2(ends[:, 1], ends[:, 0]), ds, dg)
    a1, b1 = np.array([rw * np.cos(tw), rw * np.sin(tw)]).T
    f0, f1 = foot(a0, b0), foot(a1, b1)
    rf, tf = move(np.array([np.hypot(*f0)]), np.array([np.arctan2(f0[1], f0[0])]), ds, dg)
    ax.plot([a0[1], b0[1]], [a0[0], b0[0]], color=LIGHT, lw=2.5, zorder=1)
    ax.plot([a1[1], b1[1]], [a1[0], b1[0]], color=GREY, lw=1.0, zorder=1)
    ax.plot(f0[1], f0[0], "D", mfc="white", mec=INK, ms=4, zorder=4)
    ax.plot(f1[1], f1[0], "D", color=INK, ms=3.5, zorder=5)
    ax.plot(rf * np.sin(tf), rf * np.cos(tf), "x", color=MAGENTA, ms=5, mew=1.0, zorder=5)
    ax.text(b0[1], b0[0] + 0.1, "wall", fontsize=7.5, color=INK, ha="center", va="bottom")
    for vec, col in [((0, 0.6), MAGENTA), ((0.6, 0), TEAL)]:
        ax.annotate("", (vec[0], vec[1]), (0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4, shrinkA=0,
                                                                  shrinkB=0, mutation_scale=8), zorder=8)
    ax.plot(0, 0, "o", color=INK, ms=3.5, mec="white", mew=0.7, zorder=9)
    ax.set_aspect("equal")
    ax.set_xlim(2.9, -2.9); ax.set_ylim(-0.3, 4.4)
    ax.set_xlabel(r"$y$ (m), sensor frame of the first ping"); ax.set_ylabel(r"$x$ (m)")
    ax.set_title("a) Prediction and Gate", loc="left", fontsize=9)
    # panel b: Monte Carlo
    qs = np.array([2, 4, 6, 8, 12, 16, 20, 30, 40])
    res, miss = pings_mc(qs)
    ax = fig.add_axes([0.6, 0.24, 0.38, 0.66])
    for m, col, mk in [("gate", MAGENTA, "o"), ("pred", TEAL, "s"), ("none", GREY, "^")]:
        ax.plot(qs, 100 * res[m], color=col, marker=mk, ms=3.5, lw=1.4)
    ax.set_xlabel("Echoes per ping"); ax.set_ylabel("Wrong associations (%)")
    ax.set_xlim(0, 41); ax.set_ylim(0, None)
    ax.set_title("b) Wrong Associations", loc="left", fontsize=9)
    hs = [Line2D([], [], marker="o", mfc="white", mec=INK, ls="none", label="echo, first ping"),
          Line2D([], [], marker="o", color=INK, ls="none", label="echo, later ping"),
          Line2D([], [], marker="x", color=MAGENTA, ls="none", label="flow prediction"),
          Line2D([], [], color=MAGENTA, ls="--", lw=0.8, label="gate (99 %)"),
          Line2D([], [], color=MAGENTA, marker="o", ms=3.5, lw=1.4, label="prediction, gate, one-to-one"),
          Line2D([], [], color=TEAL, marker="s", ms=3.5, lw=1.4, label="prediction, nearest echo"),
          Line2D([], [], color=GREY, marker="^", ms=3.5, lw=1.4, label="no prediction, nearest echo")]
    legend_below(fig, hs, y=-0.11, ncol=4)
    fig.savefig(FIG / "pings.pdf"); plt.close(fig)
    i10 = int(np.where(qs == 20)[0][0])
    i6 = int(np.where(qs == 6)[0][0])
    cmd("pgNoneTwenty", f"{100 * res['none'][i10]:.0f}")
    cmd("pgPredTwenty", f"{100 * res['pred'][i10]:.0f}")
    cmd("pgGateTwenty", f"{100 * res['gate'][i10]:.1f}")
    cmd("pgNoneSix", f"{100 * res['none'][i6]:.0f}")
    cmd("pgPredSix", f"{100 * res['pred'][i6]:.0f}")
    cmd("pgGateSix", f"{100 * res['gate'][i6]:.1f}")
    cmd("pgMissTwenty", f"{100 * miss[i10]:.1f}")
    cmd("pgPdet", f"{100 * P_DET:.0f}")
    cmd("pgOmega", f"{np.degrees(OMEGA):.0f}")
    cmd("pgSigV", f"{100 * SIG_V:.0f}")
    cmd("pgSigOm", f"{np.degrees(SIG_OM):.0f}")
    cmd("pgSigR", f"{100 * SIG_R:.0f}")
    cmd("pgSigTh", f"{np.degrees(SIG_TH):.0f}")
    cmd("pgStepCm", f"{100 * V * DT:.0f}")
    cmd("pgTurnDeg", f"{np.degrees(OMEGA * DT):.0f}")


# ====================================================================================================== the world
def setup():
    rng = np.random.default_rng(1)
    world = sim.build_world()
    poses, lap = sim.make_route(rng)
    odo, inc = sim.odometry(poses, rng)
    ech = sim.all_echoes(world, poses)
    kern = {"one": np.ones((1, len(sim.TH_GRID))),
            "ula": sim.sector_kernel(sim.bp2_ula()),
            "ertis": sim.sector_kernel(sim.bp2_ertis())}
    views = {k: sim.views(ech, K, np.random.default_rng(5)) for k, K in kern.items()}
    return dict(world=world, poses=poses, lap=lap, odo=odo, inc=inc, ech=ech, kern=kern, views=views)


def draw_world(ax, world, lw=1.0):
    for x0, y0, x1, y1 in world["walls"]:
        ax.plot([x0, x1], [y0, y1], color=INK, lw=lw, solid_capstyle="butt", zorder=2)
    p = world["points"]
    ax.plot(p[:, 0], p[:, 1], ".", color=INK, ms=2.0, zorder=2)


def sensor_metrics(W, key, ghost=None, seed=5):
    """AUC of same place against different place, and the top-1 accuracy of the lap-1 queries."""
    P, lap = W["poses"], W["lap"]
    if ghost is None:
        Vv = W["views"][key]
    else:
        Vv = sim.views(W["ech"], W["kern"][key], np.random.default_rng(seed), ghost=ghost)
    Q = np.arange(0, len(P), 3)
    S, _ = sim.similarity(Vv[Q], Vv)
    same = sim.same_place(P[Q], P)
    dist = np.linalg.norm(P[Q, None, :2] - P[None, :, :2], axis=2)
    dh = np.degrees(np.abs(sim.wrap(P[Q, None, 2] - P[None, :, 2])))
    far_t = np.abs(Q[:, None] - np.arange(len(P))[None]) > 60          # not the query's own neighborhood
    diff = ((dist > 3) | (dh > 57)) & far_t
    rng = np.random.default_rng(0)
    a = rng.choice(S[same & far_t], 20000)
    b = rng.choice(S[diff], 20000)
    order = np.argsort(np.r_[a, b])
    ranks = np.empty(40000); ranks[order] = np.arange(1, 40001)
    auc = (ranks[:20000].sum() - 20000 * 20001 / 2) / (20000 * 20000)
    # top-1 among earlier nodes > 6 m of travel back, heading gate 69 deg, lap-1 queries
    dtrav = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
    hit = []
    for qi, n in enumerate(Q):
        if lap[n] != 1:
            continue
        T = np.where(dtrav < dtrav[n] - 6)[0]
        T = T[np.abs(sim.wrap(P[T, 2] - P[n, 2])) < np.radians(69)]
        b_ = T[np.argmax(S[qi, T])]
        hit.append(np.linalg.norm(P[b_, :2] - P[n, :2]) < 1.0)
    return float(auc), float(np.mean(hit))


def fig_views(W):
    world, P, lap = W["world"], W["poses"], W["lap"]
    fig = plt.figure(figsize=(W2, 5.0))
    ax = fig.add_axes([0.08, 0.53, 0.88, 0.43])
    draw_world(ax, world)
    for L, ls in [(0, "-")]:
        sel = lap == L
        ax.plot(P[sel, 0], P[sel, 1], color=GREY, lw=0.8, ls=ls, zorder=1)
    n0 = int(np.argmin(np.linalg.norm(P[lap == 0, :2] - [9.0, 1.2], axis=1)))
    triad(ax, P[n0, 0], P[n0, 1], P[n0, 2], L=1.2)
    ax.annotate("", (14.5, 9.3), (14.5, 2.7), arrowprops=dict(arrowstyle="<->", color=GREY, lw=0.8))
    ax.text(14.7, 6.0, "same doors and pillars,\n9.6 m apart", fontsize=7.5, color=INK, va="center")
    ax.set_aspect("equal"); ax.set_xlim(-0.5, 24.5); ax.set_ylim(-0.5, 12.5)
    ax.set_xlabel(r"$x_w$ (m)"); ax.set_ylabel(r"$y_w$ (m)")
    ax.set_title("a) A Ring of Corridors", loc="left", fontsize=9)
    # the three views at the pose of the triad
    names = [("one", "One Channel"), ("ula", "ULA, 16 at 40 kHz"), ("ertis", "eRTIS, 20 to 80 kHz")]
    for k, (key, nm) in enumerate(names):
        Vv = W["views"][key][np.where(lap == 0)[0][n0]]
        if key == "one":
            axv = fig.add_axes([0.08, 0.37, 0.42, 0.03])     # b and c a little lower: clear of the x label of a
            axv.imshow(Vv, aspect="auto", origin="lower", cmap=CMAP, extent=[sim.R_MIN, sim.R_MAX, -0.5, 0.5],
                       interpolation="nearest", rasterized=True)
            axv.set_yticks([])
        else:
            axv = fig.add_axes([0.08, 0.205 - 0.16 * (k - 1), 0.42, 0.105])
            axv.imshow(Vv, aspect="auto", origin="lower", cmap=CMAP, extent=[sim.R_MIN, sim.R_MAX, -81, 81],
                       interpolation="nearest", rasterized=True)
            axv.set_yticks([-60, 0, 60])
            axv.set_ylabel(r"$\theta$ ($^\circ$)", fontsize=8)
        axv.grid(False)
        axv.tick_params(labelsize=7.5)
        axv.set_title(("b) " if k == 0 else "") + "Local View, " + nm, loc="left", fontsize=8.5)
        if k < 2:
            axv.set_xticklabels([])
        else:
            axv.set_xlabel(r"Range $r$ (m)", fontsize=8.5)
    # metrics per sensor
    met = {key: sensor_metrics(W, key) for key, _ in names}
    ghost = (1.5, 20.0, 0.25)
    met_g = sensor_metrics(W, "ertis", ghost=ghost)
    ax = fig.add_axes([0.62, 0.105, 0.36, 0.3])
    xs = np.arange(3)
    ax.bar(xs - 0.18, [met[k][0] for k, _ in names], 0.34, color=MAGENTA, label="AUC, same against other place")
    ax.bar(xs + 0.18, [met[k][1] for k, _ in names], 0.34, color=TEAL, label="top-1 accuracy, second lap")
    ax.set_xticks(xs); ax.set_xticklabels(["one\nchannel", "ULA", "eRTIS"], fontsize=8.5)
    ax.set_ylim(0, 1); ax.set_ylabel("Score")
    ax.set_title("c) Distinctiveness of a Single View", loc="left", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=9.5, frameon=False, ncol=1)
    print_lines(fig).savefig(FIG / "views.pdf"); plt.close(fig)
    for key, nm in [("one", "One"), ("ula", "Ula"), ("ertis", "Ertis")]:
        cmd("auc" + nm, f"{met[key][0]:.2f}")
        cmd("topone" + nm, f"{100 * met[key][1]:.0f}")
    cmd("aucGhost", f"{met_g[0]:.2f}")
    cmd("toponeGhost", f"{100 * met_g[1]:.0f}")
    cmd("ghostR", f"{ghost[0]:.1f}"); cmd("ghostTh", f"{ghost[1]:.0f}")
    ne = np.array([len(e["r"]) for e in W["ech"]])
    cmd("echoMean", f"{ne.mean():.1f}"); cmd("echoMax", f"{ne.max():d}")
    cmd("echoMedian", f"{np.median(ne):.0f}")
    cmd("nPoses", f"{len(P):d}")
    cmd("routeLen", f"{np.sum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1)):.0f}")
    cmd("lapLen", f"{np.sum(np.linalg.norm(np.diff(P[lap == 0, :2], axis=0), axis=1)):.0f}")
    return met


def fig_hard(W):
    world, P, lap, V = W["world"], W["poses"], W["lap"], W["views"]["ertis"]
    K = W["kern"]["ertis"]
    rng = np.random.default_rng(7)
    # a) capture region: offsets around 16 template poses of the first lap
    i0 = np.where(lap == 0)[0]
    tpl = i0[np.linspace(20, len(i0) - 20, 16).astype(int)]
    lat = np.linspace(-0.6, 0.6, 13)
    hd = np.radians(np.linspace(-60, 60, 25))
    cap = np.zeros((len(hd), len(lat)))
    for t in tpl:
        p = P[t]
        n = np.array([-np.sin(p[2]), np.cos(p[2])])
        offs = []
        for h in hd:
            for l in lat:
                offs.append([p[0] + l * n[0], p[1] + l * n[1], p[2] + h])
        ev = sim.views(sim.all_echoes(world, np.array(offs)), K, rng)
        s, _ = sim.similarity(ev, V[t][None])
        cap += s[:, 0].reshape(len(hd), len(lat))
    cap /= len(tpl)
    fig = plt.figure(figsize=(W2, 2.9))
    ax = fig.add_axes([0.07, 0.25, 0.2, 0.62])
    im = ax.imshow(cap, origin="lower", aspect="auto", cmap=CMAP, vmin=0, vmax=1,
                   extent=[lat[0] - 0.05, lat[-1] + 0.05, -62.5, 62.5], interpolation="nearest", rasterized=True)
    ax.contour(lat, np.degrees(hd), cap, levels=[S0_EV], colors="white", linewidths=0.8)
    ax.grid(False)
    ax.set_xlabel("Lateral offset (m)"); ax.set_ylabel(r"Heading offset ($^\circ$)")
    ax.set_title("a) Capture Region", loc="left", fontsize=9)
    # half widths at s = 0.9
    c0 = cap[:, len(lat) // 2]
    hh = np.degrees(hd[c0 >= S0_EV])
    cl = cap[len(hd) // 2]
    ll = lat[cl >= S0_EV]
    cmd("capHead", f"{max(abs(hh.min()), abs(hh.max())):.0f}")
    cmd("capLat", f"{100 * max(abs(ll.min()), abs(ll.max())):.0f}")
    # b, c) similarity matrices against the first lap
    i1, i2 = np.where(lap == 1)[0], np.where(lap == 2)[0]
    S1, _ = sim.similarity(V[i1[::2]], V[i0[::2]])
    S2, _ = sim.similarity(V[i2[::2]], V[i0[::2]])
    s0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[i0, :2], axis=0), axis=1))][::2]
    s1 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[i1, :2], axis=0), axis=1))][::2]
    s2 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[i2, :2], axis=0), axis=1))][::2]
    for k, (Sm, sq, title) in enumerate([(S1, s1, "b) Second Lap, Same Direction"),
                                         (S2, s2, "c) Third Lap, Opposite Direction")]):
        ax = fig.add_axes([0.355 + 0.315 * k, 0.25, 0.245, 0.62])   # room for the long titles of b and c
        ax.imshow(np.maximum(Sm, 0), origin="lower", aspect="auto", cmap=CMAP, vmin=0, vmax=1,
                  extent=[s0[0], s0[-1], sq[0], sq[-1]], interpolation="nearest", rasterized=True)
        ax.grid(False)
        ax.set_xlabel("First lap, distance (m)")
        if k == 0:
            ax.set_ylabel("Query lap, distance (m)")
        ax.set_title(title, loc="left", fontsize=9)
    cax = fig.add_axes([0.935, 0.25, 0.012, 0.62])
    fig.colorbar(im, cax=cax).set_label(r"Similarity $\rho^*$", fontsize=8.5)
    cax.tick_params(labelsize=7.5)
    print_lines(fig).savefig(FIG / "hard.pdf"); plt.close(fig)
    # numbers: true revisit similarity in lap 1, opposite direction in lap 2
    near = np.linalg.norm(P[i2[::2], None, :2] - P[None, i0[::2], :2], axis=2) < 0.6
    cmd("oppMed", f"{np.median(S2[near]):.2f}")
    near1 = sim.same_place(P[i1[::2]], P[i0[::2]])
    cmd("sameMed", f"{np.median(S1[near1]):.2f}")
    far1 = np.linalg.norm(P[i1[::2], None, :2] - P[None, i0[::2], :2], axis=2) > 3
    cmd("diffMed", f"{np.median(S1[far1]):.2f}")
    cmd("diffNine", f"{np.percentile(S1[far1], 99):.2f}")


# ====================================================================================================== Fig. 5, verifier
G_EV, S0_EV = 40.0, 0.90          # evidence curve, set by hand for the simulated world (BatSLAM 2.0: 40 and 0.70)


def fig_verifier(W):
    P, lap, odo, inc, V = W["poses"], W["lap"], W["odo"], W["inc"], W["views"]["ertis"]
    world = W["world"]
    S, D = sim.similarity(V, V)
    variants = [("single", dict(n_min=1, ev_min=4.0, margin=0.0, gate=False, risk=False)),
                ("seq", dict(gate=False)),
                ("full", dict())]
    out = {}
    for name, kw in variants:
        v = sim.Verifier(S, D, P, odo, inc, G_EV, S0_EV, **kw)
        out[name] = v.run(log_range=(940, 1110) if name == "full" else None)
    fig = plt.figure(figsize=(W2, 4.7))
    # a) evidence trace in the top corridor of the second lap
    ax = fig.add_axes([0.08, 0.64, 0.52, 0.3])
    tr = out["full"]["trace"]
    hist = {}
    for n, hs in tr.items():
        for hid, ev, com, imp, npairs in hs:
            hist.setdefault(hid, []).append((n, ev, com, imp))
    commits = {c["id"]: c for c in out["full"]["commits"]}
    xr = [940, 1110]
    for hid, h in hist.items():
        h = np.array([(n, ev, float(com), *imp) for n, ev, com, imp in h])
        if len(h) < 3:
            continue
        nodes = h[:, 0].astype(int)
        good = np.mean(np.linalg.norm(h[:, 3:5] - P[nodes, :2], axis=1) < 1.0) > 0.5
        col = MAGENTA if good else GREY
        ax.plot(h[:, 0], h[:, 1], color=col, lw=1.2 if good else 0.8, alpha=1 if good else 0.8,
                zorder=3 if good else 2)
        if hid in commits:
            c = commits[hid]
            ax.plot(c["node"], c["ev"], "v", color=INK, ms=5, zorder=5)
    ax.axhline(10, color=INK, lw=0.6, ls=":")
    ax.text(xr[0] + 2, 11, r"$\mathcal{E}_{\mathrm{hyp}} = 10$", fontsize=7.5)
    ax.set_xlim(*xr); ax.set_ylim(-5, None)
    ax.set_xlabel(r"Ping $t$"); ax.set_ylabel(r"Evidence $\mathcal{E}_{\mathrm{hyp}}$")
    ax.set_title("a) Evidence of the Hypotheses, Top Corridor", loc="left", fontsize=9)
    # b) commits per variant
    ax = fig.add_axes([0.71, 0.64, 0.27, 0.3])
    xs = np.arange(3)
    okc = [sum(c["ok"] for c in out[k]["commits"]) for k, _ in variants]
    bad = [sum(not c["ok"] for c in out[k]["commits"]) for k, _ in variants]
    ax.bar(xs - 0.18, okc, 0.34, color=MAGENTA)
    ax.bar(xs + 0.18, bad, 0.34, color=GREY)
    for x, b in zip(xs, bad):
        ax.text(x + 0.18, b + 0.8, f"{b}", ha="center", fontsize=7.5)
    ax.set_xticks(xs); ax.set_xticklabels(["evidence\nonly", "sequence", "sequence\n+ gate"], fontsize=8)
    ax.set_ylabel("Committed hypotheses")
    ax.set_title("b) Committed Hypotheses", loc="left", fontsize=9)
    # c) the map with links and the rejected alias
    ax = fig.add_axes([0.08, 0.08, 0.9, 0.38])
    draw_world(ax, world, lw=0.8)
    ax.plot(P[:, 0], P[:, 1], color=LIGHT, lw=0.6, zorder=1)
    L = out["full"]["links"]
    ax.plot(P[L[:, 0], 0], P[L[:, 0], 1], "o", color=MAGENTA, ms=1.8, mec="none", zorder=4)
    seq = out["seq"]
    alias = [c for c in seq["commits"] if not c["ok"]]
    for c in alias:
        for (q, a, _) in c["pairs"][::3]:
            ax.plot([P[q, 0], P[a, 0]], [P[q, 1], P[a, 1]], color=GREY, lw=0.6, ls="--", zorder=3)
    for c in out["full"]["commits"]:
        ax.plot(P[c["node"], 0], P[c["node"], 1], "v", color=INK, ms=4.5, zorder=5)
    ax.set_aspect("equal"); ax.set_xlim(-0.5, 24.5); ax.set_ylim(-0.5, 12.5)
    ax.set_xlabel(r"$x_w$ (m)"); ax.set_ylabel(r"$y_w$ (m)")
    ax.set_title("c) Loop Closures With and Without the Gate", loc="left", fontsize=9)
    hs = [Line2D([], [], color=MAGENTA, lw=1.2, label="hypothesis at the true place / link (dot)"),
          Line2D([], [], color=GREY, lw=0.8, label="hypothesis elsewhere"),
          Line2D([], [], marker="v", color=INK, ls="none", ms=4.5, label="commit"),
          Patch(color=MAGENTA, label="correct commits"), Patch(color=GREY, label="wrong commits"),
          Line2D([], [], color=GREY, lw=0.8, ls="--", label="aliases committed without the gate")]
    legend_below(fig, hs, y=-0.125, ncol=3)
    print_lines(fig).savefig(FIG / "verifier.pdf"); plt.close(fig)
    for k, nm in [("single", "Single"), ("seq", "Seq"), ("full", "Full")]:
        cmd("ver" + nm + "Ok", f"{sum(c['ok'] for c in out[k]['commits'])}")
        cmd("ver" + nm + "Bad", f"{sum(not c['ok'] for c in out[k]['commits'])}")
        Lk = out[k]["links"]
        prec = np.mean(np.linalg.norm(P[Lk[:, 0], :2] - P[Lk[:, 1], :2], axis=1) < 1.0) if len(Lk) else np.nan
        cmd("ver" + nm + "Links", f"{len(Lk)}")
        cmd("ver" + nm + "Prec", f"{100 * prec:.0f}")
        cmd("ver" + nm + "Ate", f"{ate(out[k]['est'], P):.1f}")
    cmd("verOdoAte", f"{ate(odo, P):.1f}")
    a = alias[0] if alias else None
    if a is not None:
        cmd("aliasPairs", f"{a['npairs']}"); cmd("aliasEv", f"{a['ev']:.0f}")
        cmd("aliasCorr", f"{a['corr']:.0f}"); cmd("aliasDsq", f"{a['d2']:.0f}")
    cmd("evSlope", f"{G_EV:.0f}"); cmd("evMid", f"{S0_EV:.2f}")
    cmd("evFloor", f"{S0_EV - 4 / G_EV:.2f}")
    lap1 = [c for c in out["full"]["commits"] if lap[c["node"]] == 1]
    cmd("verLapOneCommits", f"{len(lap1)}")
    cmd("verLapTwoCommits", f"{sum(lap[c['node']] == 2 for c in out['full']['commits'])}")
    # how many single views had their best candidate at the wrong place, lap 1
    return out


# ====================================================================================================== table, real
def table_ablation():
    """Numbers from the BatSLAM 2.0 ablation tables (standard and hard cases), from the paper's generated tables."""
    txt = (DATA / "batslam2_tab_ablation.tex").read_text()
    rows = {}
    for line in txt.splitlines():
        if "&" in line and "Variant" not in line:
            cells = [c.strip().rstrip("\\").strip() for c in line.split("&")]
            name = re.sub(r"\\textbf\{(.*)\}", r"\1", cells[0])
            rows[name] = cells[1:]
    nr = rows["No sequence verification (single views)"]
    cmd("abNoSeqWrong", nr[4].split("/")[0]); cmd("abNoSeqSurv", nr[3].split("/")[0])
    cmd("abNoSeqAte", nr[0])
    hard = {}
    for line in (DATA / "batslam2_tab_ablation_hard.tex").read_text().splitlines():
        if "&" in line and "Variant" not in line:
            cells = [c.strip().rstrip("\\").strip() for c in line.split("&")]
            hard[re.sub(r"\\textbf\{(.*)\}", r"\1", cells[0])] = cells[1:]
    cmd("hardNoGateFinal", hard["No plausibility gate"][4]); cmd("hardNoGateAll", hard["No plausibility gate"][5])
    cmd("hardFullFinal", hard["Full system (ours)"][4]); cmd("hardFullAll", hard["Full system (ours)"][5])
    cmd("hardNoRiskFinal", hard["No risk-scaled commit"][4]); cmd("hardNoRiskAll", hard["No risk-scaled commit"][5])
    bn = (DATA / "batslam2_numbers.tex").read_text()

    def get(k):
        return re.search(r"\\newcommand\{\\%s\}\{(.*)\}\s*$" % k, bn, re.M).group(1)
    cmd("bsSlope", get("LLRslope")); cmd("bsMid", get("LLRmid")); cmd("bsMin", get("Smin"))
    cmd("bsTopOne", f"{100 * float(get('TopOneFinalIndoor')):.0f}")  # in percent, as the other top-1 values
    cmd("bsCapLat", get("CaptureLateral")); cmd("bsCapHead", get("CaptureHeading"))
    cmd("bsCapAlong", get("CaptureAlong"))
    cmd("bsCommitsDes", get("CommitsDes")); cmd("bsRunsDes", get("NdesRuns"))


def real_numbers():
    f = json.loads((DATA / "rtisslam_real_forest_numbers.json").read_text())["run"]
    cmd("rfLinks", f"{f['links']:,}".replace(",", "{,}"))
    cmd("rfWrong", f"{f['links_wrong_gt_gt_1m']}")
    cmd("rfWrongPct", f"{100 * f['links_wrong_gt_gt_1m'] / f['links']:.1f}")
    cmd("rfLen", f"{f['path_m']:.0f}")
    cmd("rfAteOdo", f"{f['ate_odometry_m']:.2f}"); cmd("rfAte", f"{f['ate_final_m']:.2f}")
    cmd("rfGate", "4")
    # from the report text (2026 - RTISSLAM Real/report/forest_seq1/main.tex, section "What RTISSLAM needed"):
    cmd("rfCorrGlobal", "7 to 9"); cmd("rfCorrLocal", "69")
    d = json.loads((DATA / "rtisslam3d_numbers.json").read_text())
    ab = d["ablation"]
    cmd("rtNoLoops", f"{ab['noloops']['ate_xy_m']:.2f}")
    cmd("rtGateThree", f"{ab['gate3']['ate_xy_m']:.2f}"); cmd("rtGateTwelve", f"{ab['gate12']['ate_xy_m']:.2f}")
    cmd("rtLinksThree", f"{ab['gate3']['links']}"); cmd("rtLinksTwelve", f"{ab['gate12']['links']}")
    # from the RTISSLAM-3D paper text (results, place recognition): top-1 and top-5 without a position gate,
    # candidates accepted by the registration and how many of them were right, and the final loop closures
    cmd("rtTopOne", "68"); cmd("rtTopFive", "79"); cmd("rtAccepted", "264"); cmd("rtAccOk", "256")
    cmd("rtLoops", "233"); cmd("rtLoopMed", "7.5"); cmd("rtAte", "0.28"); cmd("rtFar", "4 to 38")
    cmd("rtGateUsed", "5"); cmd("rtBack", "20")
    # from the RTISSLAM paper text (method and results, place recognition): views recognized at 95 % precision with
    # the BatSLAM 2.0 settings (60 sectors) and with the coarse eRTIS view (20 sectors), registration acceptance
    cmd("rsRecOld", "34"); cmd("rsRecNew", "54"); cmd("rsRegCm", "6")
    # from the BatSLAM 2.0 Recognizer report (sections Pairwise Recognition and Discussion): AUC in the any-heading
    # regime on unseen floors, the heading range of each matcher, the median relative-heading error and the ATE in
    # the start frame on three 1 km drives
    cmd("lrAucEs", "0.59"); cmd("lrAucNet", "0.86"); cmd("lrWithinEs", "15"); cmd("lrWithinNet", "60")
    cmd("lrHead", "1.8"); cmd("lrAteEs", "0.81"); cmd("lrAteNet", "0.29")
    # from the BatSLAM 2.0 paper text (real-world experiment): a rotation error of 15 % instead of 10 % gives a heading
    # error of 53 deg at the first revisit, and the plausibility gate then rejects the correct loop closures
    cmd("bsCliffRot", "15"); cmd("bsCliffDeg", "53")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    fig_idea()
    pings_numbers()
    W = setup()
    fig_views(W)
    fig_hard(W)
    fig_verifier(W)
    table_ablation()
    real_numbers()
    lines = [r"\newcommand{\%s}{%s}" % (k, v) for k, v in NUM.items()]
    (FIG / "numbers.tex").write_text("\n".join(lines) + "\n")
    for k, v in NUM.items():
        print(f"{k:24s} {v}")


if __name__ == "__main__":
    main()
