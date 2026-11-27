"""Figures and numbers for book note 15.6, "Landmark Models for Acoustics". Writes figures/*.pdf and
figures/numbers.tex.

Built up from simple to complex (pebm-notes skill, section 1):
  1. the whole message (idea.pdf): a robot drives along a wall past a pole. A small pose graph (Gauss-Newton) with the
     wall stored as a wall gives the right path. With the wall echo stored as one point landmark, the path shrinks,
     because a point that keeps its range and bearing says that the robot did not move.
  2. what one echo says about the pose (poses.pdf): the poses that agree with one point echo (a circle), one wall echo
     (a line), two parallel walls (still a line), a point and a wall (one pose).
  3. storing a wall as a point (slide.pdf): how fast the residual grows, and the end-of-drive error against the length
     of the drive, Monte Carlo, for odometry alone, the typed map and the wall-as-point map.
  4. classifying an echo from motion (classify.pdf): a wall echo and a point echo under the same drive, and the
     probability of a correct decision against the distance driven, the range and the bearing of the echo.
  5. the real sensor (ertis.pdf): the 32 microphones of the eRTIS (data/mic_coordinates.mat, copied from Book 10.1,
     which copied it from note 7), the call of 80 to 20 kHz, energyscapes in the horizontal plane along a drive through
     a simulated room (walls as image sources, corners, edges and a pole), peak detections, tracks, the classification
     test, and the typed map against the point map.

Notation (pebm-notes section 2 and Book 15.1): pose x_t = [x_w, y_w, gamma]^T (the vector called xi in 15.1), composed
with oplus and ominus. The sensor sits at the center of the axle (no lever arm) in this note. A point landmark is its
position p_q in the world, a wall landmark its normal angle vartheta_q and its distance d_q from the origin of the world
(the wall is the line e_q^T p = d_q, with e_q = [cos vartheta_q, sin vartheta_q]^T pointing from the robot to the wall).
An echo is z = [r, theta]^T with standard deviations sigma_r and sigma_theta.

Illustrative values (not measured): sigma_r = 1 cm and sigma_theta = 2 deg (as in 15.1), odometry with the random
part of the calibrated wheels of 15.2 (3 cm/sqrt(m) along the track, 1 deg/sqrt(m) in heading).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from matplotlib.lines import Line2D
from scipy.ndimage import maximum_filter

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
DATA = HERE / "data"
INK = "#252D32"
LIGHT = "#c9ced3"
DEG = r"$^\circ$"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)
TITLE = dict(loc="left", fontsize=9.5)

SIG_R = 0.01                   # range std of one detection (m), illustrative (15.1, 10.7)
SIG_TH = np.radians(2.0)       # azimuth std of one detection (rad), illustrative (15.1, 10.7)
ODO_S = 0.03                   # along-track odometry noise (m per sqrt(m)), calibrated wheels of 15.2
ODO_G = np.radians(1.0)        # heading odometry noise (rad per sqrt(m)), calibrated wheels of 15.2
ODO_LAT = 0.003                # small lateral noise per step (m), keeps the odometry information matrix regular
STEP = 0.10                    # distance between pings (m)
FOV = np.radians(90.0)         # frontal half-plane of the sensor


# ------------------------------------------------------------------ poses (15.1)
def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot(g):
    c, s = np.cos(g), np.sin(g)
    return np.array([[c, -s], [s, c]])


def compose(a, b):
    t = a[:2] + rot(a[2]) @ b[:2]
    return np.array([t[0], t[1], wrap(a[2] + b[2])])


def between(a, b):
    """(-) x_a (+) x_b: the pose b seen from the pose a."""
    t = rot(-a[2]) @ (b[:2] - a[:2])
    return np.array([t[0], t[1], wrap(b[2] - a[2])])


def unit2(a):
    return np.array([np.cos(a), np.sin(a)])


# ------------------------------------------------------------------ measurement models of the archetypes
def h_point(x, p):
    d = np.asarray(p) - x[:2]
    return np.array([np.hypot(*d), wrap(np.arctan2(d[1], d[0]) - x[2])])


def h_wall(x, w):
    th, d = w
    return np.array([d - unit2(th) @ x[:2], wrap(th - x[2])])


def wall_visible(x, w, seg):
    """The foot of the perpendicular lies on the wall segment (seg = two end points) and in the field of view."""
    r, th = h_wall(x, w)
    if r <= 0 or abs(th) > FOV:
        return False
    foot = x[:2] + r * unit2(w[0])
    a, b = np.asarray(seg[0]), np.asarray(seg[1])
    u = (foot - a) @ (b - a) / ((b - a) @ (b - a))
    return 0.0 <= u <= 1.0


def point_visible(x, p):
    return abs(h_point(x, p)[1]) <= FOV


def wall_from_segment(a, b, side_point):
    """Wall parameters (vartheta, d) of the line through a and b, with the normal pointing away from side_point."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = (b - a) / np.linalg.norm(b - a)
    n = np.array([-t[1], t[0]])
    if n @ (a - np.asarray(side_point)) < 0:
        n = -n
    return np.array([np.arctan2(n[1], n[0]), n @ a])


# ------------------------------------------------------------------ a small pose graph (Gauss-Newton, analytic Jacobians)
class Graph:
    """Poses 1..T-1 and landmarks are unknowns, pose 0 is fixed (it sets the frame). Factors: odometry between
    consecutive poses, and echoes of point or wall landmarks."""

    def __init__(self, x0, odo, odo_sd):
        self.x0 = np.asarray(x0, float)
        self.odo = [np.asarray(o, float) for o in odo]          # measured steps (-)x_{t-1} (+) x_t
        self.w_odo = 1.0 / np.asarray(odo_sd)
        self.T = len(odo) + 1
        self.lm = []                                            # (kind, initial parameters)
        self.obs = []                                           # (t, q, z)

    def add_landmark(self, kind, init):
        self.lm.append((kind, np.asarray(init, float)))
        return len(self.lm) - 1

    def add_echo(self, t, q, z):
        self.obs.append((t, q, np.asarray(z, float)))

    def dead_reckoning(self):
        X = [self.x0]
        for o in self.odo:
            X.append(compose(X[-1], o))
        return np.array(X)

    def _unpack(self, v):
        X = np.vstack([self.x0, v[:3 * (self.T - 1)].reshape(-1, 3)])
        L = []
        k = 3 * (self.T - 1)
        for _ in self.lm:
            L.append(v[k:k + 2]); k += 2
        return X, L

    def _pidx(self, t):
        return None if t == 0 else 3 * (t - 1)

    def _lidx(self, q):
        return 3 * (self.T - 1) + 2 * q

    def linearize(self, v):
        X, L = self._unpack(v)
        n = len(v)
        rows, J = [], []
        res = []
        for t in range(1, self.T):
            a, b = X[t - 1], X[t]
            c, s = np.cos(a[2]), np.sin(a[2])
            Rm = np.array([[c, s], [-s, c]])                     # R(-gamma_a)
            dRm = np.array([[-s, c], [-c, -s]])
            dt = b[:2] - a[:2]
            pred = np.r_[Rm @ dt, b[2] - a[2]]
            e = pred - self.odo[t - 1]
            e[2] = wrap(e[2])
            Jr = np.zeros((3, n))
            ia, ib = self._pidx(t - 1), self._pidx(t)
            if ia is not None:
                Jr[:2, ia:ia + 2] = -Rm
                Jr[:2, ia + 2] = dRm @ dt
                Jr[2, ia + 2] = -1.0
            Jr[:2, ib:ib + 2] = Rm
            Jr[2, ib + 2] = 1.0
            res.append(self.w_odo * e)
            J.append(self.w_odo[:, None] * Jr)
        w = np.array([1 / SIG_R, 1 / SIG_TH])
        for t, q, z in self.obs:
            x = X[t]
            kind, _ = self.lm[q]
            m = L[q]
            Jr = np.zeros((2, n))
            ip, il = self._pidx(t), self._lidx(q)
            if kind == "point":
                d = m - x[:2]
                rho = np.hypot(*d)
                pred = np.array([rho, np.arctan2(d[1], d[0]) - x[2]])
                gr = d / rho
                gb = np.array([-d[1], d[0]]) / rho ** 2
                if ip is not None:
                    Jr[0, ip:ip + 2] = -gr
                    Jr[1, ip:ip + 2] = -gb
                    Jr[1, ip + 2] = -1.0
                Jr[0, il:il + 2] = gr
                Jr[1, il:il + 2] = gb
            else:
                th, dd = m
                e_ = unit2(th)
                pred = np.array([dd - e_ @ x[:2], th - x[2]])
                if ip is not None:
                    Jr[0, ip:ip + 2] = -e_
                    Jr[1, ip + 2] = -1.0
                Jr[0, il] = -np.array([-np.sin(th), np.cos(th)]) @ x[:2]
                Jr[0, il + 1] = 1.0
                Jr[1, il] = 1.0
            e = pred - z
            e[1] = wrap(e[1])
            res.append(w * e)
            J.append(w[:, None] * Jr)
        return np.concatenate(res), np.vstack(J)

    def solve(self, X_init=None, iters=30):
        X = self.dead_reckoning() if X_init is None else X_init
        v = np.r_[X[1:].ravel(), np.concatenate([m for _, m in self.lm])] if self.lm else X[1:].ravel()
        lam = 1e-3
        r, J = self.linearize(v)
        cost = r @ r
        for _ in range(iters):
            H = J.T @ J
            g = J.T @ r
            step = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), -g)
            v_new = v + step
            r_new, J_new = self.linearize(v_new)
            c_new = r_new @ r_new
            if c_new < cost:
                v, r, J, cost = v_new, r_new, J_new, c_new
                lam = max(lam / 10, 1e-9)
                if np.linalg.norm(step) < 1e-9:
                    break
            else:
                lam *= 10
        X, L = self._unpack(v)
        return X, L, cost


def straight_drive(L, step=STEP, y=0.0):
    n = int(round(L / step))
    return np.array([[k * step, y, 0.0] for k in range(n + 1)])


def noisy_odometry(X, rng, scale=0.0):
    """Measured steps (-)x_{t-1} (+) x_t with the random part of the calibrated wheels (15.2), plus a scale error."""
    odo, sd = [], None
    for t in range(1, len(X)):
        st = between(X[t - 1], X[t])
        ds = max(np.hypot(st[0], st[1]), 1e-3)
        sd = np.array([ODO_S * np.sqrt(ds), ODO_LAT, ODO_G * np.sqrt(ds)])
        odo.append(st * np.array([1 + scale, 1, 1]) + sd * rng.standard_normal(3))
    return odo, sd


def echo(z, rng):
    return z + np.array([SIG_R, SIG_TH]) * rng.standard_normal(2)


# ------------------------------------------------------------------ figure 1: the whole message
WALL1 = np.array([np.radians(90.0), 1.0])           # a wall 1 m to the left, normal along +y_w
WALL1_SEG = ([-2.0, 1.0], [9.0, 1.0])
POLE1 = np.array([3.4, -0.9])
L1 = 4.0


def build_graphs(X, rng, wall=WALL1, seg=WALL1_SEG, points=(POLE1,), scale=0.0):
    """The same drive and the same echoes in three graphs: odometry alone, a typed map (the wall as a wall), and a
    point map (every echo track stored as a point landmark, so the wall echo becomes one point)."""
    odo, sd = noisy_odometry(X, rng, scale)
    echoes = []                                        # (t, which, z)
    for t, x in enumerate(X):
        if wall is not None and wall_visible(x, wall, seg):
            echoes.append((t, "wall", echo(h_wall(x, wall), rng)))
        for k, p in enumerate(points):
            if point_visible(x, p):
                echoes.append((t, k, echo(h_point(x, p), rng)))
    G0 = Graph(X[0], odo, sd)
    Gt = Graph(X[0], odo, sd)
    Gp = Graph(X[0], odo, sd)
    DR = G0.dead_reckoning()
    first = {}
    for t, which, z in echoes:
        if which not in first:
            p0 = DR[t][:2] + z[0] * unit2(DR[t][2] + z[1])
            first[which] = dict(point=p0, wall=np.array([DR[t][2] + z[1], unit2(DR[t][2] + z[1]) @ p0]))
    qt, qp = {}, {}
    for which, f in first.items():
        kind = "wall" if which == "wall" else "point"
        qt[which] = Gt.add_landmark(kind, f[kind])
        qp[which] = Gp.add_landmark("point", f["point"])
    for t, which, z in echoes:
        Gt.add_echo(t, qt[which], z)
        Gp.add_echo(t, qp[which], z)
    Xt, Lt, _ = Gt.solve()
    Xp, Lp, _ = Gp.solve()
    return dict(dr=DR, typed=(Xt, Lt, qt), point=(Xp, Lp, qp), echoes=echoes)


def topview(ax, xlab=r"$y_w$ (m)", ylab=r"$x_w$ (m)"):
    ax.set_aspect("equal")
    ax.invert_xaxis()
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)


def triad(ax, x, L=0.25, lw=1.4, zorder=6, alpha=1.0):
    o = x[:2]
    for e, c in ((o + L * unit2(x[2]), MAGENTA), (o + L * unit2(x[2] + np.pi / 2), TEAL)):
        ax.annotate("", xy=(e[1], e[0]), xytext=(o[1], o[0]), alpha=alpha,
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, shrinkA=0, shrinkB=0, alpha=alpha),
                    zorder=zorder)
    ax.plot(o[1], o[0], "o", color=INK, ms=3.0, zorder=zorder + 1, alpha=alpha)


def post(ax, p, ms=7, **kw):
    ax.plot(p[1], p[0], "^", color=INK, ms=ms, mfc="white", mew=1.2, zorder=9, **kw)


def draw_wall(ax, seg, **kw):
    a, b = np.asarray(seg[0]), np.asarray(seg[1])
    kw.setdefault("color", INK)
    kw.setdefault("lw", 2.2)
    ax.plot([a[1], b[1]], [a[0], b[0]], solid_capstyle="butt", **kw)


def fig_idea():
    rng = np.random.default_rng(1561)
    X = straight_drive(L1)
    res = build_graphs(X, rng, scale=0.0)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 4.4), gridspec_kw=dict(width_ratios=[1, 1]))
    # a) the drive and the echoes, carried into the world with the true poses
    ax = axs[0]
    draw_wall(ax, WALL1_SEG)
    post(ax, POLE1)
    ax.plot(X[:, 1], X[:, 0], color=LIGHT, lw=1.0, zorder=1)
    for t in (0, 20, 40):
        triad(ax, X[t], L=0.3)
        ax.text(X[t, 1] - 0.08, X[t, 0] - 0.05, f"$\\vec x_{{{t}}}$", fontsize=8.5, va="top")
    wp, pp = [], []
    for t, which, z in res["echoes"]:
        p = X[t][:2] + z[0] * unit2(X[t][2] + z[1])
        (wp if which == "wall" else pp).append(p)
    wp, pp = np.array(wp), np.array(pp)
    ax.plot(wp[:, 1], wp[:, 0], "o", color=INK, mfc="white", ms=2.8, mew=0.6, zorder=7)   # print_lines scales them
    ax.plot(pp[:, 1], pp[:, 0], "o", color=INK, ms=2.0, zorder=7)
    for t in (0, 20, 40):
        z = h_wall(X[t], WALL1)
        f = X[t][:2] + z[0] * unit2(X[t][2] + z[1])
        ax.plot([X[t, 1], f[1]], [X[t, 0], f[0]], color=INK, lw=0.6, ls=":")
    ax.text(0.88, 4.5, "wall", fontsize=8.5, ha="left", color=INK)
    ax.text(POLE1[1] - 0.12, POLE1[0] - 0.3, "pole", fontsize=8.5, color=INK)
    topview(ax)
    ax.set_xlim(1.45, -1.45)
    ax.set_ylim(-0.5, 4.8)
    ax.set_title("a) Origin of the Echoes", **TITLE)
    # b) the three estimates
    ax = axs[1]
    draw_wall(ax, WALL1_SEG, color=LIGHT)
    post(ax, POLE1)
    ax.plot(X[:, 1], X[:, 0], color=INK, lw=1.0, ls="--", zorder=3)
    Xt, Lt, qt = res["typed"]
    Xp, Lp, qp = res["point"]
    DR = res["dr"]
    ax.plot(Xt[:, 1], Xt[:, 0], "-", color=MAGENTA, lw=1.6, zorder=5)
    ax.plot(DR[:, 1], DR[:, 0], "-", color=TEAL, lw=1.3, zorder=4)
    ax.plot(Xp[:, 1], Xp[:, 0], "-", color=GREY, lw=1.6, zorder=4)
    for X_, c in ((Xt, MAGENTA), (DR, TEAL), (Xp, GREY)):
        ax.plot(X_[-1, 1], X_[-1, 0], "o", color=c, ms=5, zorder=8)
    th, d = Lt[qt["wall"]]
    e = unit2(th)
    tdir = np.array([-e[1], e[0]])
    a, b = d * e + 3.0 * tdir, d * e - 7.0 * tdir
    ax.plot([a[1], b[1]], [a[0], b[0]], color=MAGENTA, lw=1.4, zorder=4)
    ax.plot(Lt[qt[0]][1], Lt[qt[0]][0], "o", color=MAGENTA, ms=4.5, zorder=10)
    ax.plot(Lp[qp[0]][1], Lp[qp[0]][0], "s", color=GREY, ms=4.5, zorder=10)
    ax.plot(Lp[qp["wall"]][1], Lp[qp["wall"]][0], "s", color=GREY, ms=6.5, zorder=10)
    ax.annotate("the wall as\none point", xy=(Lp[qp["wall"]][1], Lp[qp["wall"]][0]),
                xytext=(0.9, -0.4), fontsize=8, color=GREY,
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6), ha="left")
    topview(ax)
    ax.set_xlim(1.45, -1.45)
    ax.set_ylim(-0.5, 4.8)
    ax.set_title("b) Three Estimates of the Same Drive", **TITLE)
    handles = [Line2D([], [], color=MAGENTA, lw=1.6, marker="o", ms=4, label="typed map (wall as a wall)"),
               Line2D([], [], color=TEAL, lw=1.3, label="odometry alone"),
               Line2D([], [], color=GREY, lw=1.6, marker="s", ms=4, label="point map (wall as a point)"),
               Line2D([], [], color=INK, lw=1.0, ls="--", label="true path"),
               Line2D([], [], color=INK, ls="", marker="o", mfc="white", ms=3, label="wall echoes"),
               Line2D([], [], color=INK, ls="", marker="o", ms=2.3, label="pole echoes")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), **LEG)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    print_lines(fig).savefig(FIG / "idea.pdf")
    plt.close(fig)
    end = lambda X_: np.linalg.norm(X_[-1, :2] - X[-1, :2])
    return dict(n_wall=len(wp), n_pole=len(pp), wall_spread=np.ptp(wp[:, 0]),
                end_typed=end(Xt), end_dr=end(DR), end_point=end(Xp),
                len_point=Xp[-1, 0] - Xp[0, 0], phantom=Lp[qp["wall"]])


# ------------------------------------------------------------------ figure 2: the poses that one echo allows
def fig_poses():
    fig, axs = plt.subplots(1, 4, figsize=(10.6, 3.5))
    P = np.array([2.6, -0.2])
    r_p, th_p = 1.6, np.radians(-25)
    WALL = np.array([np.radians(90), 1.2])
    WALL_B = np.array([np.radians(-90), 1.0])        # a second, parallel wall on the right (y_w = -1)
    r_w, th_w = 0.9, np.radians(60)
    lim = dict(xlim=(1.9, -1.95), ylim=(-0.5, 3.6))

    def circle_poses(n):
        out = []
        for a in np.linspace(-np.pi, np.pi, n, endpoint=False):
            g = a - th_p
            t = P - r_p * unit2(a)
            out.append(np.array([t[0], t[1], g]))
        return out

    def line_poses(xs):
        g = WALL[0] - th_w
        y = WALL[1] - r_w
        return [np.array([x, y, g]) for x in xs]

    # a) one point echo
    ax = axs[0]
    post(ax, P)
    cc = P[None] - r_p * np.array([unit2(a) for a in np.linspace(0, 2 * np.pi, 200)])
    ax.plot(cc[:, 1], cc[:, 0], color=LIGHT, lw=1.0)
    for x in circle_poses(10):
        triad(ax, x, L=0.28, lw=1.1)
    ax.set_title("a) One Point Echo", **TITLE)
    # b) one wall echo
    ax = axs[1]
    draw_wall(ax, ([-1, 1.2], [4, 1.2]))
    for x in line_poses(np.linspace(-0.2, 3.2, 6)):
        triad(ax, x, L=0.28, lw=1.1)
        f = x[:2] + r_w * unit2(WALL[0])
        ax.plot([x[1], f[1]], [x[0], f[0]], color=INK, lw=0.5, ls=":")
    ax.set_title("b) One Wall Echo", **TITLE)
    # c) two parallel walls
    ax = axs[2]
    draw_wall(ax, ([-1, 1.2], [4, 1.2]))
    draw_wall(ax, ([-1, -1.0], [4, -1.0]))
    for x in line_poses(np.linspace(-0.2, 3.2, 6)):
        triad(ax, x, L=0.28, lw=1.1)
    ax.set_title("c) A Corridor", **TITLE)
    # d) a point and a wall
    ax = axs[3]
    draw_wall(ax, ([-1, 1.2], [4, 1.2]))
    post(ax, P)
    g = WALL[0] - th_w
    t = P - r_p * unit2(g + th_p)
    x_true = np.array([t[0], t[1], g])
    # the wall echo that this pose would see, so that both echoes agree
    rr = WALL[1] - x_true[1]
    ax.plot(cc[:, 1], cc[:, 0], color=LIGHT, lw=1.0)
    yl = WALL[1] - rr
    ax.plot([yl, yl], [-1, 4], color=LIGHT, lw=1.0)
    triad(ax, x_true, L=0.32, lw=1.4)
    ax.plot([x_true[1], P[1]], [x_true[0], P[0]], color=INK, lw=0.5, ls=":")
    ax.plot([x_true[1], WALL[1]], [x_true[0], x_true[0]], color=INK, lw=0.5, ls=":")
    ax.set_title("d) A Point and a Wall", **TITLE)
    for k, ax in enumerate(axs):
        topview(ax)
        ax.set_xlim(*lim["xlim"])
        ax.set_ylim(*lim["ylim"])
        if k:
            ax.set_ylabel("")
    fig.tight_layout(w_pad=0.6)
    print_lines(fig).savefig(FIG / "poses.pdf")
    plt.close(fig)
    return dict(r_p=r_p, th_p=np.degrees(th_p), r_w=r_w, th_w=np.degrees(th_w), g_w=np.degrees(g))


# ------------------------------------------------------------------ figure 4: classifying an echo from motion
GATE = 9.0          # decide only when the two weighted residual sums differ by more than this (3 sigma)
CHI_MAX = 4.0       # reject both models when the better one misfits by more than 2 sigma RMS per measurement
PING = 0.05         # distance between pings in the classification test (m)


def fit_point(T, Z, iters=8):
    """Least-squares point landmark from echoes Z [K, 2] seen at poses T [K, 3]. Returns the weighted residual sum."""
    p = T[0, :2] + Z[0, 0] * unit2(T[0, 2] + Z[0, 1])
    w = np.array([1 / SIG_R, 1 / SIG_TH])
    for _ in range(iters):
        d = p[None] - T[:, :2]
        rho = np.hypot(d[:, 0], d[:, 1])
        e = np.c_[rho - Z[:, 0], wrap(np.arctan2(d[:, 1], d[:, 0]) - T[:, 2] - Z[:, 1])] * w
        J = np.stack([np.c_[d / rho[:, None]] * w[0], np.c_[-d[:, 1], d[:, 0]] / rho[:, None] ** 2 * w[1]], 1)
        J = J.reshape(-1, 2)
        e = e.reshape(-1)
        p = p + np.linalg.lstsq(J, -e, rcond=None)[0]
    d = p[None] - T[:, :2]
    rho = np.hypot(d[:, 0], d[:, 1])
    e = np.c_[(rho - Z[:, 0]) / SIG_R, wrap(np.arctan2(d[:, 1], d[:, 0]) - T[:, 2] - Z[:, 1]) / SIG_TH]
    return np.sum(e ** 2), p


def fit_wall(T, Z):
    """Least-squares wall landmark (vartheta, d): the bearing gives vartheta, the range then gives d (one pass, then
    one Gauss-Newton refinement of both)."""
    th = T[0, 2] + Z[0, 1] + np.mean(wrap(T[:, 2] + Z[:, 1] - T[0, 2] - Z[0, 1]))
    d = np.mean(Z[:, 0] + T[:, :2] @ unit2(th))
    w = np.array([1 / SIG_R, 1 / SIG_TH])
    for _ in range(3):
        e_ = unit2(th)
        res = np.c_[d - T[:, :2] @ e_ - Z[:, 0], wrap(th - T[:, 2] - Z[:, 1])] * w
        J = np.stack([np.c_[-(T[:, :2] @ np.array([-np.sin(th), np.cos(th)])), np.ones(len(T))] * w[0],
                      np.c_[np.ones(len(T)), np.zeros(len(T))] * w[1]], 1).reshape(-1, 2)
        dv = np.linalg.lstsq(J, -res.reshape(-1), rcond=None)[0]
        th, d = th + dv[0], d + dv[1]
    e_ = unit2(th)
    res = np.c_[(d - T[:, :2] @ e_ - Z[:, 0]) / SIG_R, wrap(th - T[:, 2] - Z[:, 1]) / SIG_TH]
    return np.sum(res ** 2), np.array([th, d])


def classify(T, Z):
    """Point, wall, undecided (both fit about equally well) or neither (both misfit, a ghost or a mixed track)."""
    Ep, p = fit_point(T, Z)
    Ew, w = fit_wall(T, Z)
    if min(Ep, Ew) > CHI_MAX * 2 * len(T):
        return "neither", Ep, Ew, p, w
    if Ep - Ew > GATE:
        return "wall", Ep, Ew, p, w
    if Ew - Ep > GATE:
        return "point", Ep, Ew, p, w
    return "undecided", Ep, Ew, p, w


def track(kind, r0, th0, ds, rng, step=PING):
    n = max(int(round(ds / step)), 1) + 1
    T = np.array([[k * ds / (n - 1), 0.0, 0.0] for k in range(n)])
    q = r0 * unit2(th0)
    w = np.array([th0, r0])
    Z = np.array([echo(h_point(x, q) if kind == "point" else h_wall(x, w), rng) for x in T])
    return T, Z


def p_correct(r0, th0, ds, rng, n=200):
    ok = 0
    for kind in ("wall", "point"):
        for _ in range(n):
            T, Z = track(kind, r0, th0, ds, rng)
            ok += classify(T, Z)[0] == kind
    return ok / (2 * n)


def fig_classify():
    rng = np.random.default_rng(1564)
    fig, axs = plt.subplots(1, 3, figsize=(10.6, 3.4), gridspec_kw=dict(width_ratios=[1, 1, 1]))
    out = {}
    # a) one drive, a wall echo and a point echo that start at the same place
    ax = axs[0]
    r0, th0, ds = 2.0, np.radians(60), 1.0
    for kind, c, mk in (("wall", MAGENTA, "o"), ("point", TEAL, "s")):
        T, Z = track(kind, r0, th0, ds, rng)
        ax.plot(T[:, 0], np.degrees(Z[:, 1]), mk, color=c, ms=3, mfc="white" if kind == "wall" else c, mew=0.9,
                label=f"{kind} echo")
        q = r0 * unit2(th0)
        model = np.array([h_wall(x, [th0, r0]) if kind == "wall" else h_point(x, q) for x in T])
        ax.plot(T[:, 0], np.degrees(model[:, 1]), color=c, lw=1.0)
    ax.set_xlabel(r"Distance driven $\Delta s$ (m)")
    ax.set_ylabel(r"Bearing of the echo $\theta$ (" + DEG + ")")
    ax.set_title("a) Echo Bearings", **TITLE)
    ax.legend(loc="upper left", ncol=1, **LEG)
    out["a_end_point"] = np.degrees(h_point(np.array([ds, 0, 0]), r0 * unit2(th0))[1])
    out["a_r0"], out["a_th0"], out["a_ds"] = r0, np.degrees(th0), ds
    # b) probability of a correct decision against the distance driven
    ax = axs[1]
    dss = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0])
    for r0_, c in zip((1.0, 2.0, 4.0), (MAGENTA, TEAL, AMBER)):
        P = [p_correct(r0_, th0, d, rng) for d in dss]
        ax.plot(dss, P, "o-", color=c, ms=3.5, lw=1.4, label=f"$r = {r0_:.0f}$ m")
        out[f"pc{int(r0_)}"] = dict(zip(dss, P))
    ax.set_xlabel(r"Distance driven $\Delta s$ (m)")
    ax.set_ylabel("Fraction correct")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(r"b) Effect of the Distance Driven", **TITLE)
    ax.legend(loc="lower right", ncol=1, **LEG)
    # c) against the bearing of the echo, relative to the direction of motion
    ax = axs[2]
    ths = np.array([0, 5, 10, 15, 20, 30, 45, 60, 75, 90])
    for d, c in zip((0.2, 0.5), (TEAL, MAGENTA)):
        P = [p_correct(2.0, np.radians(t), d, rng) for t in ths]
        tt = np.r_[-ths[::-1], ths[1:]]
        PP = np.r_[P[::-1], P[1:]]
        ax.plot(tt, PP, "o-", color=c, ms=3.5, lw=1.4)
        ax.text(36, 0.86 if d > 0.3 else 0.32, rf"$\Delta s = {d:.1f}$ m", color=c, ha="left", va="top")
        out[f"pth{int(round(10 * d))}"] = dict(zip(ths, P))
    ax.set_xlabel(r"Bearing of the echo $\theta$ (" + DEG + ")")
    ax.set_ylabel("Fraction correct")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(-90, 90)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_title("c) Effect of the Bearing", **TITLE)
    fig.tight_layout(w_pad=1.5)
    print_lines(fig).savefig(FIG / "classify.pdf")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ figure 5: the real sensor (eRTIS, 20 to 80 kHz)
C = 343.0
FS = 450e3
F_HI, F_LO, T_CALL = 80e3, 20e3, 2.5e-3
NFFT = 1 << 14                                  # 36 ms at 450 kHz, 6.2 m of range
AZ = np.arange(-90.0, 90.5, 1.0)
GAMMA = 0.9                                     # reflection coefficient of the walls (illustrative)
DET_FLOOR = -20.0                               # detection floor below the strongest echo (dB)
SNR_NOISE = 2e-3                                # noise level of the matched-filtered microphone signals (illustrative)


def ertis():
    """The 32 microphones of the eRTIS (data/mic_coordinates.mat), centered, (p_y, p_z) in m."""
    m = scipy.io.loadmat(DATA / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    return m - m.mean(0)


def call():
    n = int(round(T_CALL * FS))
    t = np.arange(n) / FS
    a, b = 1 / F_HI, (1 / F_LO - 1 / F_HI) / T_CALL
    x = np.sin(2 * np.pi / b * np.log1p(b * t / a))       # hyperbolic sweep from 80 to 20 kHz (as in 10.1)
    rn = int(0.05 * n)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(rn) / rn)
    x[:rn] *= ramp
    x[-rn:] *= ramp[::-1]
    return x


# The room (world frame, top view): the robot drives towards a right-angled corner of a room, seen obliquely, so that
# both walls are seen at about 45 degrees. The left wall has a door opening (its two jambs are vertical edges), and a
# round pole stands to the right of the path. Every wall is seen only at the foot of its perpendicular.
CORNER = np.array([5.0, 0.8])
_UL, _UR = np.array([-1.0, 1.0]) / np.sqrt(2), np.array([-1.0, -1.0]) / np.sqrt(2)   # along the left / right wall
ROOM_WALLS = [(CORNER, CORNER + 1.0 * _UL),            # left wall, from the corner to the door
              (CORNER + 1.8 * _UL, CORNER + 3.6 * _UL),  # left wall, beyond the door
              (CORNER, CORNER + 4.2 * _UR)]            # right wall
ROOM_CORNERS = [CORNER]
ROOM_EDGES = [CORNER + 1.0 * _UL, CORNER + 1.8 * _UL]  # door jambs, as vertical edges
POLE = (np.array([3.0, -0.6]), 0.10)                  # center and radius (m)
SIGMA_EDGE = 0.25                                                 # echo length of a door jamb (m), illustrative
DRIVE = 2.5


def room_reflections(x):
    """Image sources of everything the sensor at pose x can hear: (kind, label, path to the apparent source [2], amp).
    The apparent source is the point the echo seems to come from, in the world. Walls: the foot of the perpendicular,
    amplitude Gamma/(2r). Corners: the apex, Gamma^2/(2r). Edges: sigma/r^2. Pole: the glint, as in note 2."""
    out = []
    for k, seg in enumerate(ROOM_WALLS):
        w = wall_from_segment(*seg, x[:2])
        if wall_visible(x, w, seg):
            r = h_wall(x, w)[0]
            out.append(("wall", f"W{k}", x[:2] + r * unit2(w[0]), GAMMA / (2 * r)))
    for k, p in enumerate(ROOM_CORNERS):
        if point_visible(x, p):
            r = np.linalg.norm(p - x[:2])
            out.append(("corner", f"C{k}", p, GAMMA ** 2 / (2 * r)))
    for k, p in enumerate(ROOM_EDGES):
        if point_visible(x, p):
            r = np.linalg.norm(p - x[:2])
            out.append(("edge", f"E{k}", p, SIGMA_EDGE / r ** 2))
    c, a = POLE
    if point_visible(x, c):
        d = np.linalg.norm(c - x[:2])
        r = d - a
        g = c - a * (c - x[:2]) / d
        out.append(("pole", "P", g, 1 / (2 * r) * np.sqrt(a / (r + a))))
    return out


def energyscape(x, pos, rng):
    """P(r, theta) of the horizontal plane for the sensor at pose x: matched-filtered microphone spectra of all echoes
    (exact path from the emitter at the array center to the apparent source and on to each microphone, 2D scene at
    the height of the sensor), frequency-domain delay-and-sum over AZ, envelope."""
    Sb = np.fft.rfft(call(), NFFT)
    f = np.fft.rfftfreq(NFFT, 1 / FS)
    band = (f >= F_LO * 0.9) & (f <= F_HI * 1.05)
    fb = f[band]
    W = np.abs(Sb[band]) ** 2
    mic = np.c_[np.zeros(len(pos)), pos[:, 0]]                  # microphones in the horizontal plane (x, y) of S
    X = np.zeros((len(pos), len(fb)), complex)
    for kind, lab, p, amp in room_reflections(x):
        q = rot(-x[2]) @ (p - x[:2])                             # apparent source in the sensor frame
        r = np.hypot(*q)
        if kind in ("wall", "corner"):
            q = 2 * q                                            # the image source lies at twice the range
        back = np.hypot(q[0] - mic[:, 0], q[1] - mic[:, 1])
        out = np.hypot(*q) if kind in ("wall", "corner") else r
        delay = (out + back) / C if kind not in ("wall", "corner") else back / C
        X += amp * W[None] * np.exp(-2j * np.pi * fb[None] * delay[:, None])
    X += SNR_NOISE * np.abs(W).max() * (rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape)) / np.sqrt(2)
    # delay-and-sum in the frequency domain, far-field steering (psi_y(i) = sin(theta) p_y(i))
    th = np.radians(AZ)
    py = pos[:, 0]
    steer = np.exp(-2j * np.pi * fb[None, None, :] * (np.sin(th)[:, None, None] * py[None, :, None]) / C)
    B = np.einsum("tif,if->tf", steer, X) / len(pos)
    spec = np.zeros((len(AZ), NFFT), complex)
    spec[:, np.flatnonzero(band)] = 2 * B
    s = np.abs(np.fft.ifft(spec, axis=1))
    rr = np.arange(NFFT) * C / FS / 2
    return rr, s


def detect(rr, s, rmin=0.3, rmax=5.5, floor_db=DET_FLOOR):
    """Local maxima of the energyscape (over 21 deg of azimuth and 9 cm of range) above a floor relative to the
    strongest echo of the ping: (r, theta, level) in m, rad and dB."""
    keep = (rr >= rmin) & (rr <= rmax)
    S = s[:, keep]
    R = rr[keep]
    L = 20 * np.log10(S / S.max() + 1e-12)
    mx = maximum_filter(S, size=(21, 241), mode="nearest")
    pk = np.argwhere((S == mx) & (L > floor_db))
    return np.array([[R[j], np.radians(AZ[i]), L[i, j]] for i, j in pk])


def tracks_from(dets, X, gate_r=0.06, gate_th=np.radians(6)):
    """Greedy tracker in the world: a detection joins the track whose last echo it is closest to, if it predicts it
    (as a point or as a wall) within the gates. Returns lists of (t, z)."""
    tracks = []
    for t, D in enumerate(dets):
        used = set()
        for tr in tracks:
            tl, zl = tr[-1]
            if tl != t - 1:
                continue
            xl = X[tl]
            pw = xl[:2] + zl[0] * unit2(xl[2] + zl[1])
            pred_pt = h_point(X[t], pw)
            wl = np.array([xl[2] + zl[1], unit2(xl[2] + zl[1]) @ pw])
            pred_w = h_wall(X[t], wl)
            best, bj = np.inf, None
            for j, z in enumerate(D):
                if j in used:
                    continue
                for pr in (pred_pt, pred_w):
                    dr, dth = abs(z[0] - pr[0]) / gate_r, abs(wrap(z[1] - pr[1])) / gate_th
                    if dr < 1 and dth < 1 and dr + dth < best:
                        best, bj = dr + dth, j
            if bj is not None:
                tr.append((t, D[bj][:2]))
                used.add(bj)
        for j, z in enumerate(D):
            if j not in used:
                tracks.append([(t, z[:2])])
    return tracks


def split_track(tr, X, nmin=6):
    """A wall can end in an edge (its echo slides into the edge and stays there). Split a track once, where the best
    model of each part fits much better than the best model of the whole, and recurse."""
    def cost(part):
        T = np.array([X[t] for t, _ in part])
        Z = np.array([z for _, z in part])
        return min(fit_point(T, Z)[0], fit_wall(T, Z)[0])
    if len(tr) < 2 * nmin:
        return [tr]
    whole = cost(tr)
    best, kb = np.inf, None
    for k in range(nmin, len(tr) - nmin + 1):
        c1, c2 = cost(tr[:k]), cost(tr[k:])
        if c1 + c2 < best and c1 < CHI_MAX * 2 * k and c2 < CHI_MAX * 2 * (len(tr) - k):
            best, kb = c1 + c2, k
    if best + 2 * GATE < whole and whole > 2 * len(tr):
        return split_track(tr[:kb], X, nmin) + split_track(tr[kb:], X, nmin)
    return [tr]


def fig_ertis():
    rng = np.random.default_rng(1565)
    pos = ertis()
    X = straight_drive(DRIVE, step=0.1)
    dets, scape = [], None
    for t, x in enumerate(X):
        rr, s = energyscape(x, pos, rng)
        if t == 10:
            scape = (rr, s)
        d = detect(rr, s)
        dets.append(d)
    trs = [tr for tr in tracks_from([d[:, :2] if len(d) else np.zeros((0, 2)) for d in dets], X) if len(tr) >= 6]
    n_raw = len(trs)
    trs = [part for tr in trs for part in split_track(tr, X)]
    labels = []
    for tr in trs:
        T = np.array([X[t] for t, _ in tr])
        Z = np.array([z for _, z in tr])
        labels.append(classify(T, Z))
    fig, axs = plt.subplots(1, 3, figsize=(10.8, 4.1), gridspec_kw=dict(width_ratios=[0.95, 1.1, 1.1]))
    # a) one energyscape
    ax = axs[0]
    rr, s = scape
    keep = (rr > 0.2) & (rr < 6.0)
    L = 20 * np.log10(s[:, keep] / s[:, keep].max() + 1e-12)
    im = ax.imshow(L.T, origin="lower", aspect="auto", extent=(AZ[0] - 0.5, AZ[-1] + 0.5, rr[keep][0], rr[keep][-1]),
                   cmap=CMAP, vmin=-40, vmax=0, rasterized=True)
    d = dets[10]
    ax.plot(np.degrees(d[:, 1]), d[:, 0], "o", mfc="none", mec="white", ms=4.5, mew=0.7)   # print_lines scales them
    ax.set_xlim(-90, 90)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")")
    ax.set_ylabel(r"Range $r$ (m)")
    ax.set_title("a) Energyscape of Ping 10", **TITLE)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("Echo level (dB)")
    ax.grid(False)
    # b) every detection in the world: what a point map stores
    ax = axs[1]
    for seg in ROOM_WALLS:
        draw_wall(ax, seg, color=LIGHT, lw=2.0)
    allp = np.array([X[t][:2] + z[0] * unit2(X[t][2] + z[1]) for t, D in enumerate(dets) for z in D[:, :2]])
    ax.plot(allp[:, 1], allp[:, 0], "o", color=GREY, ms=1.5)
    ax.plot(X[:, 1], X[:, 0], color=INK, lw=0.8)
    triad(ax, X[0], L=0.35)
    triad(ax, X[-1], L=0.35)
    topview(ax)
    ax.set_xlim(3.7, -2.5)
    ax.set_ylim(-0.4, 5.5)
    ax.set_title("b) All Detections in the World", **TITLE)
    # c) the typed map
    ax = axs[2]
    for seg in ROOM_WALLS:
        draw_wall(ax, seg, color=LIGHT, lw=2.0)
    ax.plot(X[:, 1], X[:, 0], color=INK, lw=0.8)
    counts = dict(wall=0, point=0, undecided=0, neither=0)
    for tr, (lab, Ep, Ew, p, w) in zip(trs, labels):
        T = np.array([X[t] for t, _ in tr])
        Z = np.array([z for _, z in tr])
        feet = np.array([x[:2] + z[0] * unit2(x[2] + z[1]) for x, z in zip(T, Z)])
        counts[lab] += 1
        if lab == "wall":
            e = unit2(w[0])
            tdir = np.array([-e[1], e[0]])
            u = (feet - w[1] * e) @ tdir
            a, b = w[1] * e + (u.min() - 0.15) * tdir, w[1] * e + (u.max() + 0.15) * tdir
            ax.plot([a[1], b[1]], [a[0], b[0]], color=MAGENTA, lw=2.4, solid_capstyle="butt", zorder=5)
        elif lab == "point":
            ax.plot(p[1], p[0], "o", color=MAGENTA, ms=4, zorder=6)
        else:
            c = AMBER if lab == "undecided" else GREY
            ax.plot(feet[:, 1], feet[:, 0], "-", color=c, lw=1.6, zorder=5)
            ax.plot(feet[-1, 1], feet[-1, 0], "D", color=c, ms=3.0, zorder=6)
    topview(ax)
    ax.set_xlim(3.7, -2.5)
    ax.set_ylim(-0.4, 5.5)
    ax.set_ylabel("")
    ax.set_title("c) Typed Map", **TITLE)
    handles = [Line2D([], [], color=LIGHT, lw=2.0, label="true walls"),
               Line2D([], [], color=GREY, ls="", marker="o", ms=2, label="detections (true poses)"),
               Line2D([], [], color=MAGENTA, lw=2.4, label="classified as wall"),
               Line2D([], [], color=MAGENTA, ls="", marker="o", ms=4, label="classified as point"),
               Line2D([], [], color=AMBER, lw=1.6, marker="D", ms=3, label="undecided"),
               Line2D([], [], color=GREY, lw=1.6, marker="D", ms=3, label="neither model fits")]

    handles = [h for h in handles if not (h.get_label() == "undecided" and counts["undecided"] == 0)]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), **LEG)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=3.0)
    print_lines(fig).savefig(FIG / "ertis.pdf")
    plt.close(fig)
    return dict(n_ping=len(X), n_det=sum(len(d) for d in dets), n_tracks=n_raw, n_parts=len(trs), counts=counts,
                aperture=100 * np.ptp(pos[:, 0]), tracks=trs, labels=labels)


# ------------------------------------------------------------------ numbers
def main():
    FIG.mkdir(exist_ok=True)
    apply()
    L = []

    def cmd(name, val):
        L.append(rf"\newcommand{{\{name}}}{{{val}}}")

    cmd("sigR", f"{100 * SIG_R:.0f}")
    cmd("sigTh", f"{np.degrees(SIG_TH):.0f}")
    cmd("odoS", f"{100 * ODO_S:.0f}")
    cmd("odoG", f"{np.degrees(ODO_G):.0f}")
    cmd("stepCm", f"{100 * STEP:.0f}")
    idea = fig_idea()
    print("idea", idea)
    cmd("ideaL", f"{L1:.0f}")
    cmd("ideaNw", f"{idea['n_wall']}")
    cmd("ideaNp", f"{idea['n_pole']}")
    cmd("ideaSpread", f"{idea['wall_spread']:.1f}")
    cmd("ideaEndTyped", f"{100 * idea['end_typed']:.0f}")
    cmd("ideaEndDr", f"{100 * idea['end_dr']:.0f}")
    cmd("ideaEndPoint", f"{100 * idea['end_point']:.0f}")
    cmd("ideaLenPoint", f"{idea['len_point']:.1f}")
    cmd("wallD", f"{WALL1[1]:.0f}")
    po = fig_poses()
    cmd("posRp", f"{po['r_p']:.1f}"); cmd("posThp", f"{po['th_p']:.0f}")
    cmd("posRw", f"{po['r_w']:.1f}"); cmd("posThw", f"{po['th_w']:.0f}"); cmd("posGw", f"{po['g_w']:.0f}")
    cmd("threeSigOne", f"{100 * 1.0 * np.tan(3 * SIG_TH):.0f}")
    cl = fig_classify()
    print("classify", cl)
    cmd("gateE", f"{GATE:.0f}")
    cmd("pingCm", f"{100 * PING:.0f}")
    cmd("clRzero", f"{cl['a_r0']:.0f}"); cmd("clThzero", f"{cl['a_th0']:.0f}"); cmd("clDs", f"{cl['a_ds']:.0f}")
    cmd("clEndPoint", f"{cl['a_end_point']:.0f}")
    def first_above(d, lev=0.95):
        for k in sorted(d):
            if d[k] >= lev:
                return k
        return float("nan")
    def half(d):
        k = np.array(sorted(d)); v = np.array([d[x] for x in k])
        return float(np.interp(0.5, v, k)) if v[-1] >= 0.5 else float("nan")

    def ds_pred(r, th):            # equation (eq:dsmin): wall model fit to a point track, residual of a linear trend
        return (12 * GATE * r ** 2 * PING * SIG_TH ** 2 / np.sin(th) ** 2) ** (1 / 3)
    for nm, r_ in (("One", 1), ("Two", 2), ("Four", 4)):
        cmd(f"clHalf{nm}", f"{100 * half(cl[f'pc{r_}']):.0f}")
        cmd(f"clPred{nm}", f"{100 * ds_pred(r_, np.radians(60)):.0f}")
    cmd("clOneNine", f"{100 * first_above(cl['pc1']):.0f}")
    cmd("clTwoNine", f"{100 * first_above(cl['pc2']):.0f}")
    cmd("clFourNine", f"{100 * first_above(cl['pc4']):.0f}")
    cmd("clZeroBear", f"{cl['pth5'][0]:.2f}")
    cmd("clFifteenBear", f"{cl['pth5'][15]:.2f}")
    cmd("clFifteenBearShort", f"{cl['pth2'][15]:.2f}")
    er = fig_ertis()
    print("ertis", {k: v for k, v in er.items() if k not in ("tracks", "labels")})
    for tr, lab in zip(er["tracks"], er["labels"]):
        t0, z0 = tr[0]
        print(f"  track t={t0}..{tr[-1][0]} n={len(tr)} r0={z0[0]:.2f} th0={np.degrees(z0[1]):.0f} -> {lab[0]}"
              f"  Ep={lab[1]:.1f} Ew={lab[2]:.1f}")
    cmd("erPings", f"{er['n_ping']}")
    cmd("erDets", f"{er['n_det']}")
    cmd("erTracks", f"{er['n_tracks']}")
    cmd("erParts", f"{er['n_parts']}")
    cmd("erNeither", f"{er['counts']['neither']}")
    cmd("detFloor", f"{-DET_FLOOR:.0f}")
    cmd("chiMax", f"{CHI_MAX:.0f}")
    cmd("sigEdge", f"{100 * SIGMA_EDGE:.0f}")
    cmd("poleR", f"{100 * POLE[1]:.0f}")
    cmd("erWalls", f"{er['counts']['wall']}")
    cmd("erPoints", f"{er['counts']['point']}")
    cmd("erUndec", f"{er['counts']['undecided']}")
    cmd("erAperture", f"{er['aperture']:.1f}")
    cmd("erDrive", f"{DRIVE:.1f}")
    cmd("callMs", f"{1e3 * T_CALL:.1f}")
    cmd("cornerX", f"{CORNER[0]:.0f}")
    cmd("cornerY", f"{100 * CORNER[1]:.0f}")
    cmd("doorW", f"{100 * np.linalg.norm(ROOM_EDGES[1] - ROOM_EDGES[0]):.0f}")
    cmd("gammaW", f"{GAMMA:.1f}")
    cmd("nMic", f"{len(ertis())}")
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
