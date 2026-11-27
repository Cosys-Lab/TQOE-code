"""Figures and numbers for book note 15.3, "Pose Graphs". Writes figures/*.pdf and figures/numbers.tex.

Built up from simple to complex (pebm-notes skill, section 1):
  1. the whole message (idea.pdf): a robot drives one square loop, its odometry drifts, and one loop closure between
     the last and the first pose straightens the whole path,
  2. just enough least squares (numbers only): two range readings of one wall, the weighted mean,
  3. a chain of four poses on a line with one loop closure, solved by hand (chain.pdf),
  4. (removed in the style pass of 2026-11-24) the same in the plane (plane.pdf): uncertainty ellipses, the sparse matrix G, Gauss-Newton iterations,
  5. one false loop closure group between two look-alike corridors (false.pdf): plain least squares, a Huber kernel,
     and the residual check of BatSLAM 2.0 that withdraws the group,
  6. three dimensions (attitude.pdf): a 6-DoF pose graph as in RTISSLAM-3D, without and with IMU attitude factors.

Notation of the note: pose x_t = (x_w, y_w, gamma) in the plane (15.1 writes it xi, this note uses x_t), node index
t, edge (a, b) with measurement z_ab, covariance C_ab and information Omega_ab = C_ab^-1, error
e_ab = h(x_a, x_b) - z_ab with h = (-)x_a (+) x_b, Gauss-Newton matrix G = A^T Omega A. Roll, pitch, yaw are alpha, beta, gamma (about x, y, z of the body).

Parameter sources (read only):
  - BatSLAM 2.0 (2026-batslam2-release/paper, appendix table of parameters and section "Odometry model"): odometry
    sigma = (0.04, 0.02, 0.035) sqrt(d) + (0.005, 0.005, 0.003), loop-closure link sigma = (0.30, 0.30, 0.20),
    Huber threshold 1.345, residual check median chi^2 > 12, length rule 16 links, simulated odometry noise 3 %
    forward, 1 % lateral, 1 deg per sqrt(m) in heading.
  - RTISSLAM-3D (2026 - RTISSLAM 3D/paper/sections/method.tex, 6-DoF pose graph): keyframe every 1 m, odometry
    sigma 2 cm + 5 % of the distance, 0.15 deg + 0.25 deg per m, attitude factor 1.5 deg, loop closure 0.10 m
    horizontally, 0.05 m vertically, 1 deg yaw, 3 deg roll and pitch, Cauchy kernel.
All trajectories here are simulated, no data of either paper is used.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
INK = "#252D32"
LIGHT = "#b8bec6"
DEG = r"$^\circ$"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)
D2R = np.pi / 180


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ====================================================================== generic Gauss-Newton on a factor graph
class Graph:
    """A factor graph over nodes with a fixed number of parameters each. A factor is (nodes, err, Omega, kernel, k,
    tag), where err(*node_states) returns the error vector. Robust kernels by iteratively reweighted least squares."""

    def __init__(self, states, dim, retract):
        self.x = [s.copy() if isinstance(s, np.ndarray) else tuple(c.copy() for c in s) for s in states]
        self.dim = dim
        self.retract = retract
        self.f = []

    def add(self, nodes, err, Om, kernel=None, k=None, tag=None):
        self.f.append(dict(nodes=nodes, err=err, Om=np.atleast_2d(Om), kernel=kernel, k=k, tag=tag, on=True))

    def eps2(self, fac, x=None):
        x = self.x if x is None else x
        e = fac["err"](*[x[n] for n in fac["nodes"]])
        return float(e @ fac["Om"] @ e)

    @staticmethod
    def rho(e2, kernel, k):
        if kernel == "huber":
            e = np.sqrt(e2)
            return e2 / 2 if e <= k else k * (e - k / 2)
        if kernel == "cauchy":
            return k ** 2 / 2 * np.log1p(e2 / k ** 2)
        return e2 / 2

    @staticmethod
    def weight(e2, kernel, k):
        if kernel == "huber":
            e = np.sqrt(e2)
            return 1.0 if e <= k else k / e
        if kernel == "cauchy":
            return 1.0 / (1 + e2 / k ** 2)
        return 1.0

    def cost(self, x=None):
        return sum(self.rho(self.eps2(f, x), f["kernel"], f["k"]) for f in self.f if f["on"])

    def system(self):
        n, d = len(self.x), self.dim
        G = np.zeros((n * d, n * d))
        g = np.zeros(n * d)
        h = 1e-6
        for f in self.f:
            if not f["on"]:
                continue
            nodes = f["nodes"]
            xs = [self.x[i] for i in nodes]
            e0 = f["err"](*xs)
            J = np.zeros((len(e0), d * len(nodes)))
            for j, _ in enumerate(nodes):
                for c in range(d):
                    dv = np.zeros(d)
                    dv[c] = h
                    xp = list(xs)
                    xm = list(xs)
                    xp[j] = self.retract(xs[j], dv)
                    xm[j] = self.retract(xs[j], -dv)
                    J[:, j * d + c] = (f["err"](*xp) - f["err"](*xm)) / (2 * h)
            u = self.weight(float(e0 @ f["Om"] @ e0), f["kernel"], f["k"])
            W = u * f["Om"]
            idx = np.concatenate([np.arange(i * d, i * d + d) for i in nodes])
            G[np.ix_(idx, idx)] += J.T @ W @ J
            g[idx] += J.T @ W @ e0
        return G, g

    def solve(self, iters=30, tol=1e-9):
        hist = [self.cost()]
        lam = 1e-6
        for _ in range(iters):
            G, g = self.system()
            while True:
                dx = np.linalg.solve(G + lam * np.diag(np.diag(G)) + 1e-12 * np.eye(len(g)), -g)
                xn = [self.retract(s, dx[i * self.dim:(i + 1) * self.dim]) for i, s in enumerate(self.x)]
                c = self.cost(xn)
                if c <= hist[-1] or lam > 1e6:
                    break
                lam *= 10
            self.x = xn
            lam = max(lam / 10, 1e-9)
            hist.append(c)
            if abs(hist[-2] - hist[-1]) < tol * max(1.0, hist[-2]):
                break
        return hist

    def cov(self):
        G, _ = self.system()
        return np.linalg.inv(G)


# ====================================================================== the plane, SE(2)
def rot2(g):
    c, s = np.cos(g), np.sin(g)
    return np.array([[c, -s], [s, c]])


def rel2(a, b):
    """h(xi_a, xi_b): the pose of b in the frame of a."""
    return np.r_[rot2(a[2]).T @ (b[:2] - a[:2]), wrap(b[2] - a[2])]


def compose2(a, z):
    return np.r_[a[:2] + rot2(a[2]) @ z[:2], wrap(a[2] + z[2])]


def retract2(s, d):
    o = s + d
    o[2] = wrap(o[2])
    return o


def between2(z):
    def err(a, b):
        e = rel2(a, b) - z
        e[2] = wrap(e[2])
        return e
    return err


def prior2(p):
    def err(a):
        e = a - p
        e[2] = wrap(e[2])
        return e
    return err


def path2(corners, step):
    """Poses every `step` m along a polyline, heading along the segment the robot is on (it turns on the spot at a
    corner, so the corner pose already looks along the next segment)."""
    P = []
    for (p0, p1) in zip(corners[:-1], corners[1:]):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        L = np.linalg.norm(p1 - p0)
        g = np.arctan2(*(p1 - p0)[::-1])
        n = int(round(L / step))
        for k in range(n):
            P.append(np.r_[p0 + (p1 - p0) * k / n, g])
    P.append(np.r_[np.asarray(corners[-1], float), P[-1][2]])
    P = np.array(P)
    # the last pose looks along the first segment again when the polyline is closed
    return P


def odo_sigma(d):
    """BatSLAM 2.0 odometry factor sigma (x, y, gamma) for a step of d m."""
    return np.array([0.04, 0.02, 0.035]) * np.sqrt(d) + np.array([0.005, 0.005, 0.003])


def simulate_odometry(P, rng, fwd=0.03, lat=0.01, head=1.0 * D2R, bias=0.0):
    """Measured increments z_{n-1,n}: true increments with the noise of the BatSLAM 2.0 simulation (3 % forward,
    1 % lateral, 1 deg per sqrt(m) in heading, plus an optional heading bias in rad per m)."""
    Z, D = [], []
    for a, b in zip(P[:-1], P[1:]):
        z = rel2(a, b)
        d = max(np.hypot(*z[:2]), 0.05)
        zn = z + np.r_[rng.normal(0, fwd * d), rng.normal(0, lat * d), rng.normal(0, head * np.sqrt(d)) + bias * d]
        Z.append(zn)
        D.append(d)
    return np.array(Z), np.array(D)


def dead_reckon(p0, Z):
    X = [p0.copy()]
    for z in Z:
        X.append(compose2(X[-1], z))
    return np.array(X)


def true_sigma(d):
    """Odometry sigma that matches the simulated noise (3 % forward, 1 % lateral, 1 deg per sqrt(m))."""
    return np.array([0.03 * d + 0.002, 0.01 * d + 0.002, 1.0 * D2R * np.sqrt(d) + 0.001])


def build2(P, Z, D, x0=None, links=(), kernel=None, k=None, sigma=odo_sigma):
    """Pose graph: prior on node 0, odometry factors with the BatSLAM 2.0 sigmas, and loop-closure links
    (a, b, z, sigma, tag)."""
    X0 = dead_reckon(P[0], Z) if x0 is None else x0
    gr = Graph(list(X0), 3, retract2)
    gr.add([0], prior2(P[0].copy()), np.diag(1 / np.array([0.01, 0.01, 0.005]) ** 2))
    for n, (z, d) in enumerate(zip(Z, D)):
        gr.add([n, n + 1], between2(z), np.diag(1 / sigma(d) ** 2), tag="odo")
    for (a, b, z, sig, tag) in links:
        gr.add([a, b], between2(z), np.diag(1 / np.asarray(sig) ** 2), kernel=kernel, k=k, tag=tag)
    return gr


def ate(X, P):
    return float(np.sqrt(np.mean(np.sum((np.asarray(X)[:, :2] - P[:, :2]) ** 2, 1))))


def triad(ax, p, L=0.9, lw=1.6):
    """A sonar or robot in a top view: dot, x in magenta, y in teal."""
    R = rot2(p[2])
    for v, col in ((R[:, 0], MAGENTA), (R[:, 1], TEAL)):
        ax.annotate("", xy=p[:2] + L * v, xytext=p[:2],
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, mutation_scale=8))
    ax.plot(*p[:2], "o", color=INK, ms=3.5, zorder=6)


# ====================================================================== figure 1 + 4: one square loop
SQ = 8.0
STEP = 0.5
LC_SIG = np.array([0.10, 0.10, 1.0 * D2R])        # RTISSLAM-3D loop closure, horizontal part
SQ_BIAS = 0.3 * D2R                                # heading bias, rad per m (b = 0.5 in BatSLAM 2.0)


def square_case(seed):
    rng = np.random.default_rng(seed)
    corners = [(0, 0), (SQ, 0), (SQ, SQ), (0, SQ), (0, 0)]
    P = path2(corners, STEP)
    P[-1, 2] = 0.0                                  # back at the start, turned to look along the first side again
    Z, D = simulate_odometry(P, rng, bias=SQ_BIAS)
    Xo = dead_reckon(P[0], Z)
    zl = rel2(P[0], P[-1]) + rng.normal(0, LC_SIG)
    link = [(0, len(P) - 1, zl, LC_SIG, "lc")]
    go = build2(P, Z, D)                            # odometry only (its solution is the dead reckoning)
    go.solve()
    gl = build2(P, Z, D, links=link)
    hist = gl.solve()
    return dict(P=P, Z=Z, D=D, Xo=Xo, Xg=np.array(gl.x), go=go, gl=gl, hist=hist, zl=zl)


def square_mc(runs=100):
    """Monte Carlo over the odometry noise: largest position error of dead reckoning and of the pose graph."""
    eo, eg = [], []
    for seed in range(runs):
        sq = square_case(seed)
        eo.append(np.hypot(*(sq["Xo"][:, :2] - sq["P"][:, :2]).T).max())
        eg.append(np.hypot(*(sq["Xg"][:, :2] - sq["P"][:, :2]).T).max())
    eo, eg = np.array(eo), np.array(eg)
    shown = int(np.argmin(np.abs(eo - np.median(eo))))     # the run with the median odometry error, not hand-picked
    return dict(eo=eo, eg=eg, shown=shown, runs=runs)


def fig_idea(sq):
    P, Xo, Xg = sq["P"], sq["Xo"], sq["Xg"]
    eo = np.hypot(*(Xo[:, :2] - P[:, :2]).T)
    eg = np.hypot(*(Xg[:, :2] - P[:, :2]).T)
    s = np.r_[0, np.cumsum(sq["D"])]
    fig = plt.figure(figsize=(7.2, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.32)
    lim = (-2.2, SQ + 2.2)
    for j, (X, col, ttl) in enumerate(((Xo, GREY, "a) Odometry Only"), (Xg, MAGENTA, "b) One Loop Closure"))):
        ax = fig.add_subplot(gs[j])
        ax.plot(P[:, 0], P[:, 1], "--", color=INK, lw=1.0, label="True path")
        ax.plot(X[:, 0], X[:, 1], "-", color=col, lw=1.6)
        ax.plot(X[:, 0], X[:, 1], "o", color=col, ms=1.8)
        if j == 1:
            ax.plot([X[0, 0], X[-1, 0]], [X[0, 1], X[-1, 1]], color=INK, lw=0.8)
            ax.annotate("loop closure", xy=(X[-1, 0] + 0.1, X[-1, 1] + 0.2), xytext=(1.6, 1.8), fontsize=8,
                        arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
        else:
            ax.annotate("", xy=Xo[-1, :2], xytext=P[-1, :2],
                        arrowprops=dict(arrowstyle="<->", color=INK, lw=0.7, shrinkA=0, shrinkB=0))
            ax.text(Xo[-1, 0] + 0.3, Xo[-1, 1] - 1.0, f"{eo[-1]:.1f} m", fontsize=8)
            ax.plot([Xo[-1, 0], Xo[0, 0]], [Xo[-1, 1], Xo[0, 1]], color=MAGENTA, lw=1.4, ls=":")
            ax.annotate("loop closure\nevent", xy=(0.5 * (Xo[-1, 0] + Xo[0, 0]), 0.5 * (Xo[-1, 1] + Xo[0, 1])),
                        xytext=(2.0, 2.2), fontsize=8, color=MAGENTA,
                        arrowprops=dict(arrowstyle="-", color=MAGENTA, lw=0.6))
        triad(ax, P[0])
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x_w$ (m)")
        if j == 0:
            ax.set_ylabel(r"$y_w$ (m)")
        ax.set_title(ttl, loc="left")
    ax = fig.add_subplot(gs[2])
    ax.plot(s, eo, color=GREY, lw=1.4)
    ax.plot(s, eg, color=MAGENTA, lw=1.6)
    ax.set_xlabel("Distance driven (m)")
    ax.set_ylabel("Position error (m)")
    ax.set_title("c) Error Along the Loop", loc="left")
    ax.axvline(s[-1], color=MAGENTA, lw=1.0, ls=":")
    ax.text(s[-1] - 0.5, 0.5 * ax.get_ylim()[1], "loop closure", rotation=90, ha="right", va="top", fontsize=8,
            color=MAGENTA)
    ax.set_box_aspect(0.85)
    ax.set_xlim(0, s[-1])
    ax.set_xticks(np.arange(0, s[-1] + 1, 8))
    ax.set_ylim(0, None)
    h = [plt.Line2D([], [], ls="--", color=INK, lw=1.0), plt.Line2D([], [], color=GREY, lw=1.4),
         plt.Line2D([], [], color=MAGENTA, lw=1.6)]
    fig.legend(h, ["True path", "Odometry (dead reckoning)", "Pose graph with one loop closure"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07), **LEG)
    fig.savefig(FIG / "idea.pdf")
    plt.close(fig)
    return dict(eEnd=eo[-1], eoMax=eo.max(), egMax=eg.max(), ateO=ate(Xo, P), ateG=ate(Xg, P), length=s[-1],
                nodes=len(P))


def ellipse(ax, mu, C, col, nsig=1, **kw):
    w, V = np.linalg.eigh(C)
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    ax.add_patch(Ellipse(mu, 2 * nsig * np.sqrt(w[1]), 2 * nsig * np.sqrt(w[0]), angle=ang, fill=False, color=col,
                         **kw))


def chain_case():
    xt = np.array([0.0, 1.0, 2.0, 0.0])            # true positions: out 2 m, back to the start
    u = np.array([1.10, 1.10, -1.90])              # measured steps: the wheels over-read forward, under-read back
    s2o = 0.10 ** 2                                # odometry variance per meter of travel, m^2 / m
    var = s2o * np.abs(xt[1:] - xt[:-1])           # 0.01, 0.01, 0.02
    sl = 0.05                                      # loop closure sigma, m
    zl = 0.0                                       # x_3 - x_0 measured by the loop closure
    # unknowns x1, x2, x3 (x0 = 0 fixed by the prior). Rows: three odometry edges and the loop closure.
    A = np.array([[1, 0, 0], [-1, 1, 0], [0, -1, 1], [0, 0, 1]], float)
    z = np.r_[u, zl]
    Om = np.diag(1 / np.r_[var, sl ** 2])
    G = A.T @ Om @ A
    b = A.T @ Om @ z
    x = np.linalg.solve(G, b)
    C = np.linalg.inv(G)
    Ao, Omo = A[:3], Om[:3, :3]
    Go = Ao.T @ Omo @ Ao
    xo = np.linalg.solve(Go, Ao.T @ Omo @ u)
    Cc = np.linalg.inv(Go)
    mis = u.sum() - zl
    S = var.sum() + sl ** 2
    return dict(xt=xt, u=u, var=var, sl=sl, G=G, b=b, x=x, C=C, xo=xo, Co=Cc, mis=mis, S=S, Go=Go)


def fig_chain(ch):
    x, xo, xt = np.r_[0, ch["x"]], np.r_[0, ch["xo"]], ch["xt"]
    so, sg = np.r_[0, np.sqrt(np.diag(ch["Co"]))], np.r_[0, np.sqrt(np.diag(ch["C"]))]
    fig = plt.figure(figsize=(7.2, 2.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 0.95], wspace=0.42)
    ax = fig.add_subplot(gs[0])
    lev = {0: 3.0, 1: 2.0, 2: 1.0, 3: 0.0}
    for n in range(4):
        ax.plot(xt[n], lev[n], "^", mfc="none", mec=INK, ms=7, zorder=4)
        ax.errorbar(xo[n], lev[n] + 0.22, xerr=so[n], fmt="o", color=GREY, ms=5, capsize=2, lw=1)
        ax.errorbar(x[n], lev[n] - 0.22, xerr=sg[n], fmt="o", color=MAGENTA, ms=5, capsize=2, lw=1.2)
        ax.text(-0.75, lev[n], f"$x_{{w,{n}}}$", va="center")
    for n in range(3):
        ax.add_patch(FancyArrowPatch((xo[n], lev[n] + 0.22), (xo[n + 1], lev[n + 1] + 0.22), color=LIGHT,
                                     arrowstyle="-|>", mutation_scale=7, lw=0.8, connectionstyle="arc3,rad=0.0"))
    ax.add_patch(FancyArrowPatch((x[3] + 0.02, lev[3] - 0.3), (x[0] + 0.02, lev[0] - 0.3), color=INK,
                                 arrowstyle="<|-|>", mutation_scale=7, lw=0.8, ls="--",
                                 connectionstyle="arc3,rad=-0.35"))
    ax.text(0.55, 1.5, "loop\nclosure", fontsize=8, ha="center")
    ax.set_xlim(-0.9, 2.6)
    ax.set_ylim(-0.6, 3.6)
    ax.set_yticks([])
    ax.set_xlabel(r"Position $x_w$ (m)")
    ax.set_title("a) Positions of the Four Poses", loc="left")
    ax = fig.add_subplot(gs[1])
    G = ch["G"]
    ax.imshow(G, cmap="Greys", vmin=-300, vmax=600)
    for i in range(3):
        for j in range(3):
            col = "white" if G[i, j] > 300 else INK
            ax.text(j, i, f"{G[i, j]:.0f}", ha="center", va="center", fontsize=9, color=col)
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels([r"$x_{w,1}$", r"$x_{w,2}$", r"$x_{w,3}$"])
    ax.set_yticklabels([r"$x_{w,1}$", r"$x_{w,2}$", r"$x_{w,3}$"])
    ax.grid(False)
    ax.set_title(r"b) $\Omega_{\vec x}$ (1/m$^2$)", loc="left")
    ax.set_anchor("N")                      # title level with the titles of a and c
    ax = fig.add_subplot(gs[2])
    nn = np.arange(1, 4)
    ax.bar(nn - 0.18, so[1:] * 100, 0.34, color=GREY)
    ax.bar(nn + 0.18, sg[1:] * 100, 0.34, color=MAGENTA)
    ax.set_xticks(nn)
    ax.set_xticklabels([r"$x_{w,1}$", r"$x_{w,2}$", r"$x_{w,3}$"])
    ax.set_ylabel(r"Standard deviation (cm)")
    ax.set_title("c) Standard Deviations", loc="left")
    h = [plt.Line2D([], [], ls="none", marker="^", mfc="none", mec=INK, ms=7),
         plt.Line2D([], [], ls="none", marker="o", color=GREY, ms=5),
         plt.Line2D([], [], ls="none", marker="o", color=MAGENTA, ms=5)]
    fig.legend(h, ["True position", "Odometry only", "Pose graph with the loop closure"], loc="lower center",
               ncol=3, bbox_to_anchor=(0.5, -0.2), **LEG)
    fig.savefig(FIG / "chain.pdf")
    plt.close(fig)


# ====================================================================== figure 5: a false loop-closure group
LINK_SIG = np.array([0.30, 0.30, 0.20])            # BatSLAM 2.0 loop-closure link
HUBER_K = 1.345
RES_CHECK = 12.0                                   # median chi^2 above which a tentative group is withdrawn
GROUP_LEN = 16                                     # links per group (the length rule of BatSLAM 2.0)


def corridor_case():
    rng = np.random.default_rng(11)
    W, H = 10.0, 4.0
    corners = [(0, 0), (W, 0), (W, H), (0, H), (0, 0), (W, 0), (W, 2 * H), (0, 2 * H), (0, 0), (W, 0)]
    P = path2(corners, STEP)
    Z, D = simulate_odometry(P, rng)
    n = len(P)
    # segment membership: A1 = first pass along y = 0 (east), B = y = H (west), A2 = second pass along y = 0,
    # C = y = 2H (west), the look-alike of B
    seg = np.full(n, -1)
    s = 0
    lens = [W, H, W, H, W, 2 * H, W, 2 * H, W]
    for k, L in enumerate(lens):
        m = int(round(L / STEP))
        seg[s:s + m] = k
        s += m
    seg[-1] = 8
    links = []
    iA1 = [i for i in range(n) if seg[i] == 0]
    iA2 = [i for i in range(n) if seg[i] == 4]
    iB = [i for i in range(n) if seg[i] == 2]
    iC = [i for i in range(n) if seg[i] == 6]
    iA3 = [i for i in range(n) if seg[i] == 8]

    def nearest(i, cand):
        return min(cand, key=lambda j: abs(P[j, 0] - P[i, 0]))

    # correct group: second pass of A linked to the first pass, measured relative pose = true + link noise
    for i in iA2[2:2 + GROUP_LEN]:
        j = nearest(i, iA1)
        links.append((j, i, rel2(P[j], P[i]) + rng.normal(0, [0.05, 0.05, 0.02]), LINK_SIG, "good"))
    # a later correct group: the third pass of A, linked to the first pass
    for i in iA3[2:2 + GROUP_LEN]:
        j = nearest(i, iA1)
        links.append((j, i, rel2(P[j], P[i]) + rng.normal(0, [0.05, 0.05, 0.02]), LINK_SIG, "good2"))
    # false group: C looks like B (both corridors driven west), the recognizer claims the same place (z = 0)
    for i in iC[2:2 + GROUP_LEN]:
        j = nearest(i, iB)
        links.append((j, i, np.r_[rng.normal(0, 0.05), rng.normal(0, 0.05), rng.normal(0, 0.02)], LINK_SIG, "bad"))
    Xo = dead_reckon(P[0], Z)
    res = {}
    for name, kern in (("ls", None), ("huber", "huber")):
        gr = build2(P, Z, D, links=links, kernel=kern, k=HUBER_K, sigma=true_sigma)
        gr.solve(iters=60)
        res[name] = gr
    # residual check of BatSLAM 2.0: withdraw the group with the worst median chi^2 if it exceeds 12
    gr = build2(P, Z, D, links=links, kernel="huber", k=HUBER_K, sigma=true_sigma)
    gr.solve(iters=60)
    med0 = {t: float(np.median([gr.eps2(f) for f in gr.f if f["tag"] == t])) for t in ("good", "good2", "bad")}
    withdrawn = []
    while True:
        med = {t: float(np.median([gr.eps2(f) for f in gr.f if f["tag"] == t and f["on"]]))
               for t in ("good", "good2", "bad") if any(f["tag"] == t and f["on"] for f in gr.f)}
        if not med:
            break
        worst = max(med, key=med.get)
        if med[worst] <= RES_CHECK:
            break
        for f in gr.f:
            if f["tag"] == worst:
                f["on"] = False
        withdrawn.append(worst)
        gr.solve(iters=60)
    res["withdrawn"] = gr
    # the same with the loose odometry factors of BatSLAM 2.0: the map bends and the false group fits
    gl = build2(P, Z, D, links=links, kernel="huber", k=HUBER_K)
    gl.solve(iters=60)
    medLoose = float(np.median([gl.eps2(f) for f in gl.f if f["tag"] == "bad"]))
    gapLoose = None
    medAfter = float(np.median([gr.eps2(f) for f in gr.f if f["tag"] != "bad" and f["tag"] is not None and f["tag"] != "odo" and f["on"]]))
    # how far is C pulled toward B
    def gap(X):
        X = np.array(X)
        return float(np.mean([np.linalg.norm(X[i, :2] - X[nearest(i, iB), :2]) for i in iC[2:2 + GROUP_LEN]]))
    gapLoose = gap(gl.x)
    return dict(P=P, Xo=Xo, links=links, res=res, med0=med0, medLoose=medLoose, gapLoose=gapLoose, withdrawn=withdrawn, medAfter=medAfter,
                gapTrue=gap(P), gapLS=gap(res["ls"].x), gapH=gap(res["huber"].x), gapW=gap(res["withdrawn"].x),
                ateO=ate(Xo, P), ateLS=ate(res["ls"].x, P), ateH=ate(res["huber"].x, P),
                ateW=ate(res["withdrawn"].x, P), H=H, n=n)


def fig_false(cc):
    P, Xo = cc["P"], cc["Xo"]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.55), sharey=True, gridspec_kw=dict(wspace=0.08))
    panels = ((Xo, GREY, "a) Odometry, Links"), (np.array(cc["res"]["ls"].x), AMBER, "b) Plain Least Squares"),
              (np.array(cc["res"]["huber"].x), TEAL, "c) Huber Kernel"),
              (np.array(cc["res"]["withdrawn"].x), MAGENTA, "d) False Group Removed"))
    for ax, (X, col, ttl) in zip(axs, panels):
        ax.plot(P[:, 0], P[:, 1], "--", color=INK, lw=0.8)
        ax.plot(X[:, 0], X[:, 1], color=col, lw=1.4)
        for (a, b, z, sig, tag) in cc["links"]:
            if ax is axs[3] and tag == "bad":
                continue
            ax.plot([X[a, 0], X[b, 0]], [X[a, 1], X[b, 1]], color=INK, lw=0.5,
                    ls=":" if tag == "bad" else "-")
        ax.set_aspect("equal")
        ax.set_xlim(-2.5, 12.5)
        ax.set_ylim(-2.5, 11.5)
        ax.set_xlabel(r"$x_w$ (m)")
        ax.set_title(ttl, loc="left")
    axs[0].set_ylabel(r"$y_w$ (m)")
    axs[0].text(10.8, cc["H"] + 0.2, "B", fontsize=8)
    axs[0].text(10.8, 2 * cc["H"] + 0.2, "C", fontsize=8)
    axs[0].text(10.8, -0.9, "A", fontsize=8)
    h = [plt.Line2D([], [], ls="--", color=INK, lw=0.8), plt.Line2D([], [], color=INK, lw=0.5),
         plt.Line2D([], [], color=INK, lw=0.5, ls=":"),
         plt.Line2D([], [], color=GREY, lw=1.4), plt.Line2D([], [], color=AMBER, lw=1.4),
         plt.Line2D([], [], color=TEAL, lw=1.4), plt.Line2D([], [], color=MAGENTA, lw=1.4)]
    fig.legend(h, ["True path", "Correct links", "False links", "Odometry", "Least squares", "Huber",
                   "Huber, false group withdrawn"], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.15), **LEG)
    fig.savefig(FIG / "false.pdf")
    plt.close(fig)


# ====================================================================== figure 6: three dimensions
def rodrigues(w):
    th = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if th < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K


def logR(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-9:
        return v / 2
    return th / (2 * np.sin(th)) * v


def Rabg(a, b, g):
    """Body to world rotation from roll alpha (about x), pitch beta (about y), yaw gamma (about z), applied in the
    order yaw, pitch, roll: R = Rz(gamma) Ry(beta) Rx(alpha)."""
    ca, sa, cb, sb, cg, sg = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(g), np.sin(g)
    Rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    Ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    Rz = np.array([[cg, -sg, 0], [sg, cg, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def retract3(s, d):
    t, R = s
    return (t + d[:3], R @ rodrigues(d[3:]))


def between3(tz, Rz):
    def err(a, b):
        (ta, Ra), (tb, Rb) = a, b
        return np.r_[Ra.T @ (tb - ta) - tz, logR(Rz.T @ Ra.T @ Rb)]
    return err


def prior3(tp, Rp):
    def err(a):
        return np.r_[a[0] - tp, logR(Rp.T @ a[1])]
    return err


def attitude3(g_body):
    """IMU attitude factor: the measured gravity direction in the body frame, rotated to the world, should be
    vertical. Two degrees of freedom: the x and y components of R g_body (small-angle tilts in rad)."""
    def err(a):
        v = a[1] @ g_body
        return v[:2]
    return err


def terrain(x, y):
    return 0.35 * np.sin(2 * np.pi * x / 9.0) + 0.25 * np.cos(2 * np.pi * y / 7.0)


def attitude_case():
    rng = np.random.default_rng(3)
    side, laps = 10.0, 3
    corners = [(0, 0), (side, 0), (side, side), (0, side), (0, 0)]
    one = path2(corners, 1.0)[:-1]
    P2 = np.vstack([one] * laps + [one[:1]])
    n = len(P2)
    T, R = [], []
    for (x, y, g) in P2:
        z = terrain(x, y)
        e = 1e-3
        dzdx = (terrain(x + e, y) - terrain(x - e, y)) / (2 * e)
        dzdy = (terrain(x, y + e) - terrain(x, y - e)) / (2 * e)
        sl = dzdx * np.cos(g) + dzdy * np.sin(g)          # slope along the heading
        cr = -dzdx * np.sin(g) + dzdy * np.cos(g)         # slope to the left
        beta = -np.arctan(sl)                             # nose up on an upward slope is a negative pitch
        alpha = np.arctan(cr)                             # ground rising to the left rolls the robot right-side up
        T.append(np.array([x, y, z + 0.3]))
        R.append(Rabg(alpha, beta, g))
    sig_t = lambda d: 0.02 + 0.05 * d                    # noqa: E731  RTISSLAM-3D odometry factor
    sig_r = lambda d: (0.15 + 0.25 * d) * D2R           # noqa: E731
    Zt, ZR, Dd = [], [], []
    for k in range(n - 1):
        tz = R[k].T @ (T[k + 1] - T[k])
        Rz = R[k].T @ R[k + 1]
        d = np.linalg.norm(tz)
        Zt.append(tz + rng.normal(0, sig_t(d), 3))
        ZR.append(Rz @ rodrigues(rng.normal(0, sig_r(d), 3)))
        Dd.append(d)
    # dead reckoning from a start attitude that is off by 1.5 deg in pitch and 1.0 deg in roll
    R0 = R[0] @ Rabg(1.0 * D2R, 1.5 * D2R, 0.0)
    Xo = [(T[0].copy(), R0)]
    for tz, Rz in zip(Zt, ZR):
        t, Rk = Xo[-1]
        Xo.append((t + Rk @ tz, Rk @ Rz))
    # gravity measured in the body frame by the attitude filter, 1.5 deg of noise
    ez = np.array([0, 0, 1.0])
    gb = [rodrigues(rng.normal(0, 1.5 * D2R, 3)) @ (Rk.T @ ez) for Rk in R]
    # loop closures: laps 2 and 3 to the same place in lap 1
    m = len(one)
    lc = []
    for k in range(m, n):
        j = k % m
        tz = R[j].T @ (T[k] - T[j])
        Rz = R[j].T @ R[k]
        lc.append((j, k, tz + rng.normal(0, [0.1, 0.1, 0.05]), Rz @ rodrigues(rng.normal(0, [3 * D2R, 3 * D2R,
                                                                                                1 * D2R]))))

    def build(with_lc, with_att):
        gr = Graph(Xo, 6, retract3)
        gr.add([0], prior3(T[0], R0), np.diag(1 / np.r_[[0.01] * 3, [0.1 * D2R] * 3] ** 2))
        for k, (tz, Rz, d) in enumerate(zip(Zt, ZR, Dd)):
            gr.add([k, k + 1], between3(tz, Rz), np.diag(1 / np.r_[[sig_t(d)] * 3, [sig_r(d)] * 3] ** 2))
        if with_lc:
            for (j, k, tz, Rz) in lc:
                gr.add([j, k], between3(tz, Rz),
                       np.diag(1 / np.r_[0.1, 0.1, 0.05, 3 * D2R, 3 * D2R, 1 * D2R] ** 2), kernel="cauchy", k=1.0)
        if with_att:
            for k in range(n):
                gr.add([k], attitude3(gb[k]), np.eye(2) / (1.5 * D2R) ** 2)
        gr.solve(iters=25)
        return [(t.copy(), Rk.copy()) for t, Rk in gr.x]

    Xl = build(True, False)
    Xa = build(True, True)
    Tt = np.array(T)

    def stats(X):
        Tx = np.array([t for t, _ in X])
        dz = Tx[:, 2] - Tt[:, 2]
        A = np.c_[Tt[:, 0], Tt[:, 1], np.ones(n)]
        c, *_ = np.linalg.lstsq(A, dz, rcond=None)
        tilt = np.degrees(np.arctan(np.hypot(c[0], c[1])))
        xy = np.sqrt(np.mean(np.sum((Tx[:, :2] - Tt[:, :2]) ** 2, 1)))
        tl = []
        for (t, Rx_), Rt in zip(X, R):
            gz = Rx_.T @ ez
            gt = Rt.T @ ez
            tl.append(np.degrees(np.arccos(np.clip(gz @ gt, -1, 1))))
        return dict(T=Tx, dz=dz, tilt=tilt, xy=xy, z=np.sqrt(np.mean(dz ** 2)), att=np.sqrt(np.mean(np.square(tl))))

    return dict(P=P2, Tt=Tt, o=stats(Xo), l=stats(Xl), a=stats(Xa), n=n, m=m, nlc=len(lc), side=side, laps=laps)


def fig_attitude(ac):
    Tt = ac["Tt"]
    s = np.arange(ac["n"]) * 1.0
    fig = plt.figure(figsize=(7.2, 2.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.6], wspace=0.62)   # panel a as tall as panel b
    ax = fig.add_subplot(gs[0])
    xx, yy = np.meshgrid(np.linspace(-2, 12, 120), np.linspace(-2, 12, 120))
    im = ax.contourf(xx, yy, terrain(xx, yy), 12, cmap=CMAP, alpha=0.55)
    ax.plot(ac["o"]["T"][:, 0], ac["o"]["T"][:, 1], color=GREY, lw=1.0)
    ax.plot(ac["a"]["T"][:, 0], ac["a"]["T"][:, 1], color=MAGENTA, lw=1.2)
    ax.plot(Tt[:, 0], Tt[:, 1], "--", color=INK, lw=0.7, zorder=5)          # true path on top, thin and dark
    ax.set_aspect("equal")
    ax.set_xlim(-2, 12)
    ax.set_ylim(-2, 12)
    ax.set_xlabel(r"$x_w$ (m)")
    ax.set_ylabel(r"$y_w$ (m)")
    ax.set_title("a) Top View", loc="left")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=7)
    cb.set_label("Ground height (m)")
    ax = fig.add_subplot(gs[1])
    ax.axhline(0, color=INK, lw=0.6)
    ax.plot(s, ac["o"]["dz"], color=GREY, lw=1.2)
    ax.plot(s, ac["l"]["dz"], color=TEAL, lw=1.4)
    ax.plot(s, ac["a"]["dz"], color=MAGENTA, lw=1.6)
    for k in range(1, ac["laps"]):
        ax.axvline(k * ac["m"], color=LIGHT, lw=0.8, ls=":")
    ax.set_xlim(0, s[-1])
    ax.set_xlabel("Distance driven (m)")
    ax.set_ylabel("Height error (m)")
    ax.set_title("b) Height Error Along Three Laps", loc="left")
    h = [plt.Line2D([], [], ls="--", color=INK, lw=0.8), plt.Line2D([], [], color=GREY, lw=1.2),
         plt.Line2D([], [], color=TEAL, lw=1.4), plt.Line2D([], [], color=MAGENTA, lw=1.6)]
    fig.legend(h, ["True path", "Odometry only", "With loop closures", "With loop closures and attitude factors"],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.18), **LEG)
    print_lines(fig).savefig(FIG / "attitude.pdf")
    plt.close(fig)


# ====================================================================== main
def main():
    FIG.mkdir(exist_ok=True)
    apply()
    L = []

    def cmd(n, v):
        v = str(v)
        if v.startswith("-") and v[1:2].isdigit():
            v = r"\ensuremath{-}" + v[1:]
        L.append("\\newcommand{\\" + n + "}{" + v + "}")

    # least squares warm-up: two range readings of one wall
    r1, s1, r2, s2 = 2.04, 0.01, 2.10, 0.02
    wm = (r1 / s1 ** 2 + r2 / s2 ** 2) / (1 / s1 ** 2 + 1 / s2 ** 2)
    sm = 1 / np.sqrt(1 / s1 ** 2 + 1 / s2 ** 2)
    cmd("lsRa", f"{r1:.2f}"); cmd("lsSa", f"{s1 * 100:.0f}")
    cmd("lsRb", f"{r2:.2f}"); cmd("lsSb", f"{s2 * 100:.0f}")
    cmd("lsMean", f"{wm:.3f}"); cmd("lsSig", f"{sm * 1000:.1f}")
    cmd("lsWa", f"{1 / s1 ** 2:.0f}"); cmd("lsWb", f"{1 / s2 ** 2:.0f}")

    # chain
    ch = chain_case()
    fig_chain(ch)
    cmd("chUa", f"{ch['u'][0]:.2f}"); cmd("chUb", f"{ch['u'][1]:.2f}"); cmd("chUc", f"{ch['u'][2]:.2f}")
    cmd("chSo", f"{0.10:.2f}")
    cmd("chVa", f"{ch['var'][0]:.2f}"); cmd("chVc", f"{ch['var'][2]:.2f}")
    cmd("chSl", f"{ch['sl']:.2f}"); cmd("chVl", f"{ch['sl'] ** 2:.4f}")
    cmd("chMis", f"{ch['mis']:.2f}"); cmd("chS", f"{ch['S']:.4f}")
    G = ch["G"]
    cmd("chGaa", f"{G[0, 0]:.0f}"); cmd("chGab", f"{G[0, 1]:.0f}"); cmd("chGbb", f"{G[1, 1]:.0f}")
    cmd("chGbc", f"{G[1, 2]:.0f}"); cmd("chGcc", f"{G[2, 2]:.0f}")
    cmd("chGl", f"{1 / ch['sl'] ** 2:.0f}"); cmd("chGo", f"{1 / ch['var'][0]:.0f}"); cmd("chGoc", f"{1 / ch['var'][2]:.0f}")
    b = ch["b"]
    cmd("chBa", f"{b[0]:.0f}"); cmd("chBb", f"{b[1]:.0f}"); cmd("chBc", f"{b[2]:.0f}")
    cmd("chXoa", f"{ch['xo'][0]:.2f}"); cmd("chXob", f"{ch['xo'][1]:.2f}"); cmd("chXoc", f"{ch['xo'][2]:.2f}")
    cmd("chXa", f"{ch['x'][0]:.3f}"); cmd("chXb", f"{ch['x'][1]:.3f}"); cmd("chXc", f"{ch['x'][2]:.3f}")
    corr = ch["var"] / ch["S"] * ch["mis"]
    cmd("chCa", f"{corr[0] * 100:.1f}"); cmd("chCc", f"{corr[2] * 100:.1f}")
    cmd("chCl", f"{ch['sl'] ** 2 / ch['S'] * ch['mis'] * 100:.1f}")
    so, sg = np.sqrt(np.diag(ch["Co"])), np.sqrt(np.diag(ch["C"]))
    cmd("chSoc", f"{so[2] * 100:.0f}"); cmd("chSgc", f"{sg[2] * 100:.1f}")
    cmd("chSob", f"{so[1] * 100:.1f}"); cmd("chSgb", f"{sg[1] * 100:.1f}")

    # square loop
    mc = square_mc()
    sq = square_case(mc["shown"])
    cmd("mcRuns", f"{mc['runs']}")
    cmd("mcEo", f"{np.median(mc['eo']):.1f}"); cmd("mcEg", f"{np.median(mc['eg']) * 100:.0f}")
    cmd("mcEoP", f"{np.percentile(mc['eo'], 90):.1f}"); cmd("mcEgP", f"{np.percentile(mc['eg'], 90) * 100:.0f}")
    cmd("sqBias", f"{SQ_BIAS / D2R:.1f}")
    i1 = fig_idea(sq)
    cmd("sqSide", f"{SQ:.0f}"); cmd("sqLen", f"{i1['length']:.0f}"); cmd("sqNodes", f"{i1['nodes']}")
    cmd("sqStep", f"{STEP:.1f}")
    cmd("sqEnd", f"{i1['eEnd']:.1f}"); cmd("sqMaxO", f"{i1['eoMax']:.1f}"); cmd("sqMaxG", f"{i1['egMax'] * 100:.0f}")
    cmd("sqAteO", f"{i1['ateO']:.2f}"); cmd("sqAteG", f"{i1['ateG'] * 100:.0f}")
    cmd("lcSigXY", f"{LC_SIG[0] * 100:.0f}"); cmd("lcSigG", f"{LC_SIG[2] / D2R:.0f}")

    # false loop closures
    cc = corridor_case()
    fig_false(cc)
    cmd("fcLinks", f"{GROUP_LEN}"); cmd("fcGap", f"{cc['gapTrue']:.1f}")
    cmd("fcGapLS", f"{cc['gapLS']:.2f}"); cmd("fcGapH", f"{cc['gapH']:.1f}"); cmd("fcGapW", f"{cc['gapW']:.1f}")
    cmd("fcAteO", f"{cc['ateO']:.2f}"); cmd("fcAteLS", f"{cc['ateLS']:.1f}"); cmd("fcAteH", f"{cc['ateH']:.1f}")
    cmd("fcAteW", f"{cc['ateW']:.2f}")
    cmd("fcMedGood", f"{max(cc['med0']['good'], cc['med0']['good2']):.1f}"); cmd("fcMedBad", f"{cc['med0']['bad']:.0f}")
    cmd("fcMedLoose", f"{cc['medLoose']:.1f}"); cmd("fcGapLoose", f"{cc['gapLoose']:.1f}")
    cmd("fcMedAfter", f"{cc['medAfter']:.1f}")
    cmd("fcSigLink", f"{LINK_SIG[0]:.2f}"); cmd("fcSigLinkG", f"{LINK_SIG[2]:.2f}")
    cmd("fcHuber", f"{HUBER_K}"); cmd("fcResCheck", f"{RES_CHECK:.0f}")
    cmd("fcLen", f"{cc['P'].shape[0] * STEP:.0f}")
    print("withdrawn", cc["withdrawn"], cc["med0"])

    # three dimensions
    ac = attitude_case()
    fig_attitude(ac)
    cmd("adLaps", f"{ac['laps']}"); cmd("adSide", f"{ac['side']:.0f}"); cmd("adNodes", f"{ac['n']}")
    cmd("adLC", f"{ac['nlc']}"); cmd("adLen", f"{(ac['n'] - 1):.0f}")
    for k, nm in (("o", "Odo"), ("l", "Lc"), ("a", "Att")):
        cmd(f"ad{nm}Tilt", f"{ac[k]['tilt']:.2f}")
        cmd(f"ad{nm}Z", f"{ac[k]['z'] * 100:.0f}")
        cmd(f"ad{nm}XY", f"{ac[k]['xy'] * 100:.0f}")
        cmd(f"ad{nm}AttErr", f"{ac[k]['att']:.2f}")

    # numbers quoted from the two papers (read only), so that the text never types them by hand
    # BatSLAM 2.0 (2026-batslam2-release/paper, commit 2eb7769): sections results, realworld, appendix table
    for k, v in (("bsWrongNoVer", "215"), ("bsSurvNoVer", "10"), ("bsAteNoVer", "4.85"), ("bsHardCommits", "346"),
                 ("bsHardWrongNoRisk", "12"), ("bsHardWrong", "6"), ("bsBiasOk", "0.3"), ("bsRealRuns", "30"),
                 ("bsTplStep", "0.45"), ("bsTplTurn", "20"), ("bsBin", "6"), ("bsGnc", "400"),
                 ("bsBiasHeading", "45")):
        cmd(k, v)
    # RTISSLAM-3D (2026 - RTISSLAM 3D/paper, commit 40d2a83): abstract, method, results
    for k, v in (("rtDrive", "545"), ("rtLC", "233"), ("rtAteOdo", "1.74"), ("rtAte", "0.28"), ("rtAteMax", "0.64"),
                 ("rtZOdo", "2.82"), ("rtZ", "0.12"), ("rtRoll", "1.2"), ("rtPitch", "1.0"), ("rtLevel", "0.34"),
                 ("rtLcMed", "7.5"), ("rtTwoDAte", "0.68"), ("rtTwoDZ", "0.94"), ("rtTwoDTilt", "4.4"),
                 ("rtGate", "5"), ("rtBack", "20"), ("rtAteWheels", "0.81"), ("rtDirs", "2293")):
        cmd(k, v)

    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
