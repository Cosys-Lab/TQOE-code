"""Figures and numbers for book chapter 14.5, "Two Sonar Maps: BatSLAM 2.0 and RTISSLAM". Writes figures/*.pdf and
figures/numbers.tex.

A small simulation in the spirit of RTISSLAM (Steckel, arXiv:2610.18479, 2026), built up from simple to complex:
  1. a loop corridor (16 x 10 m around a block) with specular walls, concave corners, convex edges and door frames,
     driven twice by a robot whose wheel odometry has a scale error and a heading bias,
  2. a geometric sonar: point-like reflectors (corners, edges, door frames) are detected from any direction in the
     field of view, a wall only near the foot of the perpendicular from the sensor (chapter 3.1), with occlusion,
  3. keyframe evidence in the robot frame (occupied points at the detections, free rays up to the first detection,
     and in empty directions only up to 0.6 m, the sonar rule of RTISSLAM), rendered into a log-odds grid
     (equation 14 of the RTISSLAM paper, with its constants) from any set of keyframe poses,
  4. the poses after loop closure. We do not run the pose graph of 14.3 here: we stand in for its result by the
     simplest correction there is, distributing the pose error found at each loop closure linearly over the path
     since the previous one.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
INK = "#252D32"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)
NUM = {}
RNG = np.random.default_rng(7)

# world -------------------------------------------------------------------------------------------------------------
OUTER = [(0, 0), (16, 0), (16, 10), (0, 10)]
INNER = [(3, 3), (13, 3), (13, 7), (3, 7)]
WALLS = [(OUTER[i], OUTER[(i + 1) % 4]) for i in range(4)] + [(INNER[i], INNER[(i + 1) % 4]) for i in range(4)]
DOORS = [(5.5, 0), (10.5, 0), (16, 5.0), (8, 10), (12, 10), (0, 6.5), (8, 3), (8, 7)]
POINTS = np.array(OUTER + INNER + DOORS, float)          # concave corners, convex edges, door frames
R_MAX = 4.5
FOV = np.deg2rad(90.5)
DIRS = np.deg2rad(np.arange(-90, 91, 1.0))
KEY_STEP = 0.25                                           # m between keyframes (RTISSLAM)
TPL_STEP = 0.45                                           # m between BatSLAM 2.0 templates
CELL = 0.10                                               # m, grid cell (RTISSLAM uses 5 cm)
L_O, L_F = 0.9, 0.25                                      # log-odds increments of RTISSLAM
FREE_EMPTY = 0.6                                          # m, free evidence in directions without a detection


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


# path and odometry ------------------------------------------------------------------------------------------------
def true_path(laps=2):
    corners = np.array([(1.5, 1.5), (14.5, 1.5), (14.5, 8.5), (1.5, 8.5)])
    pts = []
    for _ in range(laps):
        for i in range(4):
            a, b = corners[i], corners[(i + 1) % 4]
            n = int(round(np.linalg.norm(b - a) / KEY_STEP))
            for k in range(n):
                pts.append(a + (b - a) * k / n)
    pts.append(corners[0])
    pts = np.array(pts)
    d = np.diff(pts, axis=0)
    head = np.arctan2(d[:, 1], d[:, 0])
    head = np.r_[head, head[-1]]
    # small lateral wobble so that revisits are never exactly identical
    s = np.r_[0, np.cumsum(np.linalg.norm(d, axis=1))]
    wob = 0.12 * np.sin(2 * np.pi * s / 7.3)
    pts = pts + np.c_[-np.sin(head), np.cos(head)] * wob[:, None]
    return np.c_[pts, np.unwrap(head)], s


def odometry(path, scale=0.02, hbias=0.03, sig_h=np.deg2rad(0.3)):
    """Dead reckoning from the true increments, with a scale error, a heading bias (fraction of each rotation) and
    heading noise (as in RTISSLAM: 2 % scale, 3 % heading bias)."""
    out = [path[0].copy()]
    for k in range(1, len(path)):
        a, b = path[k - 1], path[k]
        dl = np.hypot(*(b[:2] - a[:2])) * (1 + scale)
        dh = (b[2] - a[2]) * (1 + hbias) + RNG.normal(0, sig_h) * np.sqrt(KEY_STEP)
        x, y, h = out[-1]
        h2 = h + dh
        out.append(np.array([x + dl * np.cos(h + dh / 2), y + dl * np.sin(h + dh / 2), h2]))
    return np.array(out)


def corrected(path, odo, closures):
    """Stand-in for the pose graph: at each loop-closure index the pose is set to the truth, and the error found
    there is distributed linearly over the path since the previous closure (in heading and position)."""
    est = odo.copy()
    idx = [0] + sorted(closures) + [len(path) - 1]
    for i0, i1 in zip(idx[:-1], idx[1:]):
        e0 = path[i0] - odo[i0]
        e1 = path[i1] - odo[i1]
        for k in range(i0, i1 + 1):
            w = (k - i0) / max(i1 - i0, 1)
            est[k] = odo[k] + (1 - w) * e0 + w * e1
    # the error is distributed along the chain, plus a small residual of the matching
    est[:, :2] += RNG.normal(0, 0.03, (len(est), 2))
    return est


# sonar ------------------------------------------------------------------------------------------------------------
def seg_hit(p, q, a, b):
    """True if the segment p-q crosses the segment a-b (strictly inside)."""
    d1, d2 = q - p, b - a
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-12:
        return False
    t = ((a[0] - p[0]) * d2[1] - (a[1] - p[1]) * d2[0]) / den
    u = ((a[0] - p[0]) * d1[1] - (a[1] - p[1]) * d1[0]) / den
    return 1e-6 < t < 1 - 1e-3 and -1e-9 <= u <= 1 + 1e-9


def visible(p, q):
    return not any(seg_hit(p, q, np.array(a, float), np.array(b, float)) for a, b in WALLS)


def sense(pose, spec_tol=np.deg2rad(10)):
    """Detections (range, bearing) in the robot frame. Points from all directions, walls only where the incidence
    is within spec_tol of normal (a short specular patch around the foot of the perpendicular)."""
    p, h = pose[:2], pose[2]
    det = []
    for q in POINTS:
        v = q - p
        r = np.hypot(*v)
        th = np.angle(np.exp(1j * (np.arctan2(v[1], v[0]) - h)))
        if 0.2 < r < R_MAX and abs(th) < FOV and visible(p, q - 0.02 * v / r):
            det.append((r, th))
    for a, b in WALLS:
        a, b = np.array(a, float), np.array(b, float)
        t = b - a
        L = np.linalg.norm(t)
        t = t / L
        nrm = np.array([-t[1], t[0]])
        dist = np.dot(p - a, nrm)
        if abs(dist) < 1e-6:
            continue
        foot = np.dot(p - a, t)
        half = abs(dist) * np.tan(spec_tol)
        for s in np.arange(foot - half, foot + half + 1e-9, 0.05):
            if not (0.05 < s < L - 0.05):
                continue
            q = a + s * t
            v = q - p
            r = np.hypot(*v)
            th = np.angle(np.exp(1j * (np.arctan2(v[1], v[0]) - h)))
            if 0.2 < r < R_MAX and abs(th) < FOV and visible(p, q - 0.02 * v / r):
                det.append((r, th))
    det = np.array(det) if det else np.zeros((0, 2))
    if len(det):
        det = det + np.c_[RNG.normal(0, 0.01, len(det)), RNG.normal(0, np.deg2rad(1.0), len(det))]
    return det


def evidence(det, free_empty=FREE_EMPTY):
    """Occupied and free points in the robot frame (x forward, y left)."""
    occ = det[:, 0, None] * np.c_[np.cos(det[:, 1]), np.sin(det[:, 1])] if len(det) else np.zeros((0, 2))
    free = []
    for th in DIRS:
        near = det[np.abs(np.angle(np.exp(1j * (det[:, 1] - th)))) < np.deg2rad(1.0)] if len(det) else det
        rmax = near[:, 0].min() - 0.12 if len(near) else free_empty
        for r in np.arange(0.1, min(rmax, 3.5), CELL):
            free.append((r * np.cos(th), r * np.sin(th)))
    return occ, np.array(free) if free else np.zeros((0, 2))


def to_world(pts, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return pts @ np.array([[c, s], [-s, c]]) + pose[:2]


def render(evid, poses, ext=(-1.5, 17.5, -1.5, 11.5)):
    nx, ny = int((ext[1] - ext[0]) / CELL), int((ext[3] - ext[2]) / CELL)
    No = np.zeros((ny, nx))
    Nf = np.zeros((ny, nx))
    for (occ, free), pose in zip(evid, poses):
        for pts, N in ((occ, No), (free, Nf)):
            if not len(pts):
                continue
            w = to_world(pts, pose)
            ix = ((w[:, 0] - ext[0]) / CELL).astype(int)
            iy = ((w[:, 1] - ext[2]) / CELL).astype(int)
            ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            np.add.at(N, (iy[ok], ix[ok]), 1.0)
    return np.clip(L_O * No - L_F * Nf, -3, 6), (No + Nf) > 0, ext


def wall_distance(x, y):
    d = np.full(x.shape, np.inf)
    for a, b in WALLS:
        a, b = np.array(a, float), np.array(b, float)
        t = b - a
        L2 = t @ t
        u = np.clip(((x - a[0]) * t[0] + (y - a[1]) * t[1]) / L2, 0, 1)
        d = np.minimum(d, np.hypot(x - a[0] - u * t[0], y - a[1] - u * t[1]))
    for q in POINTS:
        d = np.minimum(d, np.hypot(x - q[0], y - q[1]))
    return d


def grid_scores(lg, ext, occ_th=2.0):
    ny, nx = lg.shape
    xs = ext[0] + (np.arange(nx) + 0.5) * CELL
    ys = ext[2] + (np.arange(ny) + 0.5) * CELL
    X, Y = np.meshgrid(xs, ys)
    occ = lg >= occ_th
    d = wall_distance(X, Y)
    prec = (d[occ] < 0.15).mean() if occ.any() else 0.0
    return prec, occ


def show_grid(ax, lg, known, ext, walls=False):
    img = np.full(lg.shape, 0.86)
    img[known & (lg <= -0.5)] = 1.0
    img[lg >= 2.0] = 0.0
    ax.imshow(img, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    if walls:
        for a, b in WALLS:
            ax.plot([a[0], b[0]], [a[1], b[1]], color=TEAL, lw=0.6, ls="--", alpha=0.9)
    ax.set_aspect("equal")
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xlabel("$x_w$ (m)")


# figures ----------------------------------------------------------------------------------------------------------
def simulate():
    path, s = true_path()
    odo = odometry(path)
    n_lap = int(np.argmin(np.abs(s - s[-1] / 2)))
    # loop closures: the second lap revisits the first one, here every 4 m of the second lap
    closures = [k for k in range(n_lap, len(path)) if (s[k] - s[n_lap]) % 4.0 < KEY_STEP / 2]
    est = corrected(path, odo, closures)
    det = [sense(p) for p in path]
    evid = [evidence(d) for d in det]
    evid_naive = [evidence(d, free_empty=3.5) for d in det]
    return path, s, odo, est, n_lap, closures, det, evid, evid_naive


def fig_message(sim):
    path, s, odo, est, n_lap, closures, det, evid, _ = sim
    g_odo, k_odo, ext = render(evid, odo)
    g_est, k_est, _ = render(evid, est)
    fig, axs = plt.subplots(1, 3, figsize=(10.6, 3.0), gridspec_kw=dict(wspace=0.08))
    a = axs[0]
    for (p, q) in WALLS:
        a.plot([p[0], q[0]], [p[1], q[1]], color=GREY, lw=0.8, ls="--")
    a.plot(est[:, 0], est[:, 1], color=GREY, lw=0.6)
    tk = np.r_[0, np.where(np.diff(np.floor(s / TPL_STEP)) > 0)[0] + 1]
    tk = tk[tk < n_lap]
    a.plot(est[tk, 0], est[tk, 1], "o", ms=1.6, color=MAGENTA, label="view template")   # print_lines scales it
    for k in closures:
        j = tk[np.argmin(np.hypot(*(path[tk, :2] - path[k, :2]).T))]
        a.plot([est[k, 0], est[j, 0]], [est[k, 1], est[j, 1]], color=AMBER, lw=1.6)
    a.plot([], [], color=AMBER, lw=1.6, label="loop closure")
    a.set_aspect("equal")
    a.set_xlim(ext[0], ext[1])
    a.set_ylim(ext[2], ext[3])
    a.set_xlabel("$x_w$ (m)")
    a.set_ylabel("$y_w$ (m)")
    a.set_title("a) View Templates", loc="left", fontsize=10)
    a.legend(loc="center", bbox_to_anchor=(8.0, 5.0), bbox_transform=a.transData, ncol=1, **LEG)
    show_grid(axs[1], g_odo, k_odo, ext)
    axs[1].plot(odo[:, 0], odo[:, 1], color=GREY, lw=0.9)              # the drifting baseline in gray
    axs[1].set_title("b) Grid on the Odometry Poses", loc="left", fontsize=10)
    show_grid(axs[2], g_est, k_est, ext)
    axs[2].plot(est[:, 0], est[:, 1], color=MAGENTA, lw=0.7)
    axs[2].set_title("c) Grid on the Corrected Poses", loc="left", fontsize=10)
    for ax in axs[1:]:
        ax.set_yticklabels([])
    h = [plt.Line2D([], [], color=GREY, lw=0.9), plt.Line2D([], [], color=MAGENTA, lw=0.9),
         plt.Rectangle((0, 0), 1, 1, fc="black"), plt.Rectangle((0, 0), 1, 1, fc="white", ec=GREY),
         plt.Rectangle((0, 0), 1, 1, fc=str(0.86), ec=GREY)]
    fig.legend(h, ["odometry path", "corrected path", "occupied", "free", "unknown"], loc="upper center",
               bbox_to_anchor=(0.5, 0.04), ncol=5, **LEG)
    print_lines(fig).savefig(FIG / "message.pdf")
    plt.close(fig)

    p_odo, _ = grid_scores(g_odo, ext)
    p_est, _ = grid_scores(g_est, ext)
    ate = lambda e: np.sqrt(np.mean(np.sum((e[:, :2] - path[:, :2]) ** 2, axis=1)))
    num("pathLen", s[-1])
    num("nKey", len(path))
    num("nTpl", len(tk))
    num("nClose", len(closures))
    num("ateOdo", ate(odo), "{:.1f}")
    num("ateEst", ate(est), "{:.2f}")
    num("maxOdo", np.max(np.hypot(*(odo[:, :2] - path[:, :2]).T)), "{:.1f}")
    num("precOdo", 100 * p_odo)
    num("precEst", 100 * p_est)
    num("headDrift", np.rad2deg(abs(odo[n_lap, 2] - path[n_lap, 2])))


def fig_specular(sim):
    path, s, odo, est, n_lap, closures, det, evid, evid_naive = sim
    # one keyframe in the bottom corridor, looking along it
    k = int(np.argmin(np.hypot(path[:n_lap, 0] - 6.0, path[:n_lap, 1] - 1.5)))
    occ, free = evid[k]
    _, free_n = evid_naive[k]
    fig, axs = plt.subplots(1, 3, figsize=(10.6, 2.75), gridspec_kw=dict(wspace=0.08, width_ratios=[1, 1, 1]))
    a = axs[0]
    # robot frame view: x forward up, y left
    for (p, q) in WALLS:
        P = np.array([p, q], float)
        c, s_ = np.cos(path[k, 2]), np.sin(path[k, 2])
        R = (P - path[k, :2]) @ np.array([[c, -s_], [s_, c]])
        a.plot(R[:, 1], R[:, 0], color=GREY, lw=0.8, ls="--")
    a.plot(free_n[:, 1], free_n[:, 0], ".", ms=0.45, color=AMBER, alpha=0.6)   # small: print_lines scales them
    a.plot(free[:, 1], free[:, 0], ".", ms=0.6, color=TEAL)
    a.plot(occ[:, 1], occ[:, 0], "o", ms=2.2, color=INK)
    a.plot(0, 0, "o", ms=3, color=INK)
    a.annotate("", xy=(0, 0.6), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.2))
    a.annotate("", xy=(0.6, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.2))
    a.set_xlim(4.4, -4.4)
    a.set_ylim(-0.6, 5.4)
    a.set_aspect("equal")
    a.set_xlabel("$y$ (m)")
    a.set_ylabel("$x$ (m)")
    a.set_title("a) One Keyframe in the Corridor", loc="left", fontsize=10)
    h = [plt.Line2D([], [], marker="o", ls="", color=INK, ms=2.2),
 plt.Line2D([], [], marker=".", ls="", color=TEAL),
         plt.Line2D([], [], marker=".", ls="", color=AMBER)]
    a.legend(h, ["occupied", "free, sonar rule", "free, lidar rule"], loc="upper left",
             ncol=1, borderaxespad=0.2, **{**LEG, "frameon": True, "framealpha": 1.0, "edgecolor": "none"})
    g_n, k_n, ext = render(evid_naive, path)
    g_r, k_r, _ = render(evid, path)
    show_grid(axs[1], g_n, k_n, ext)
    axs[1].set_title("b) Grid With the Lidar Rule", loc="left", fontsize=10)
    show_grid(axs[2], g_r, k_r, ext)
    axs[2].set_title("c) Grid With the Sonar Rule", loc="left", fontsize=10)
    for ax in axs[1:]:
        ax.set_yticklabels([])
    print_lines(fig).savefig(FIG / "specular.pdf")
    plt.close(fig)

    # wall recall: fraction of true wall cells (within 5 cm of a wall, inside the driven area) that are occupied
    ny, nx = g_r.shape
    xs = ext[0] + (np.arange(nx) + 0.5) * CELL
    ys = ext[2] + (np.arange(ny) + 0.5) * CELL
    X, Y = np.meshgrid(xs, ys)
    wall = np.full(X.shape, np.inf)
    for a_, b_ in WALLS:
        a_, b_ = np.array(a_, float), np.array(b_, float)
        t = b_ - a_
        u = np.clip(((X - a_[0]) * t[0] + (Y - a_[1]) * t[1]) / (t @ t), 0, 1)
        wall = np.minimum(wall, np.hypot(X - a_[0] - u * t[0], Y - a_[1] - u * t[1]))
    wc = wall < 0.1
    # a wall counts as seen in a cell if an occupied cell lies within 10 cm
    from scipy.ndimage import binary_dilation
    occ_n = binary_dilation(g_n >= 2.0, iterations=1)
    occ_r = binary_dilation(g_r >= 2.0, iterations=1)
    num("wallRecNaive", 100 * occ_n[wc].mean())
    num("wallRecRule", 100 * occ_r[wc].mean())
    num("detPerKey", np.mean([len(d) for d in det]), "{:.0f}")
    num("specTol", 10)


def real_run_numbers():
    """First real 2D RTISSLAM run on the forest recording (internal report 2026 - RTISSLAM Real, report/forest_seq1,
    numbers.json): trajectory error after a rigid fit, F1 of the grid against the lidar grid."""
    num("realPath", 568)
    num("realOdoRigid", 2.53, "{:.1f}")
    num("realEstRigid", 0.64, "{:.1f}")
    num("realFone", 0.49, "{:.2f}")
    num("realFoneOdo", 0.25, "{:.2f}")


def write_numbers():
    real_run_numbers()
    lines = ["% generated by code/make_figures.py, do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in NUM.items()]
    (FIG / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    sim = simulate()
    fig_message(sim)
    fig_specular(sim)
    write_numbers()


if __name__ == "__main__":
    main()
