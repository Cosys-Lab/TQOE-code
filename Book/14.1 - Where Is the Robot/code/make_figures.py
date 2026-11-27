"""Figures and numbers for book note 15.1, "Where Is the Robot? Poses, Frames and Transforms". Writes figures/*.pdf and
figures/numbers.tex.

Built up from simple to complex (pebm-notes skill, section 1):
  1. the whole message (idea.pdf): one echo in three frames (world, robot, sensor), and a robot that drives an arc past
     two posts: with the full chain of transforms every echo lands on its post, with the lever arm forgotten or the
     mounting angle off by a few degrees the echoes smear,
  2. poses in the plane (compose.pdf): composing and inverting poses, and a robot with two sonars,
  3. uncertainty (ellipse.pdf): the ellipse of a detection in the sensor frame (linearized against Monte Carlo), carried
     to the world with the uncertainty of the robot pose, and its size against range,
  4. three dimensions (order.pdf): roll alpha, pitch beta, yaw gamma, the fixed order R_z(gamma) R_y(beta) R_x(alpha),
     and what the other order does,
  5. the real robot (tilt.pdf): when a ground robot may ignore roll and pitch, with the mounting height of the eRTIS on
     the Husky of RTISSLAM-3D.

Notation (pebm-notes section 2, plus the symbols this note adds): frames W (world), R (robot, center of the axle),
S (sensor). Pose xi = [x_w, y_w, gamma]^T, position t = [x_w, y_w]^T, heading gamma. Rotation matrices calR, homogeneous
transforms calT_AB (the pose of frame B in frame A, maps coordinates in B to coordinates in A). Mounting of the sensor on
the robot: lever arm b = [b_x, b_y]^T (b_x is the b of note 4) and mounting yaw gamma_S. A point in frame A is p^A.
Covariances C (C_S of a detection, C_xi of a pose, C_W of the point in the world).

Top views follow the series convention: x (here x_w) up the page, y (y_w) to the left. Roll alpha about x, pitch beta
about y, yaw gamma about z, right-handed. With y to the left, a positive pitch tips the nose down.

The detection uncertainties (sigma_r = 1 cm, sigma_theta = 2 deg) and the pose uncertainty (3 cm, 2 deg) are
illustrative values, to be replaced by those of 10.7 and 15.2. The mounting height (0.158 m above the axle, wheel radius
0.165 m), the IMU attitude errors (1.2 and 1.0 deg), the tilt of the lidar reference (1.5 deg over 80 m) and the tilt of
the lifted 2D map (4.4 deg) are taken from the RTISSLAM-3D paper (ProjectsAgents/2026 - RTISSLAM 3D/paper, read only).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, Polygon

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from laeap import graticule, laeap_xy  # noqa: E402
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
INK = "#252D32"
LIGHT = "#c9ced3"
DEG = r"$^\circ$"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)
LEGB = dict(fontsize=9.5, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, handlelength=1.8)
rng = np.random.default_rng(151)

# ------------------------------------------------------------------ the example robot and sensor
B_X = 0.20                     # lever arm b along x (m), as in note 4
SIG_R = 0.01                   # range std of one detection (m), illustrative (10.7)
SIG_TH = np.radians(2.0)       # azimuth std of one detection (rad), illustrative (10.7)
SIG_XY = 0.03                  # position std of the robot pose (m), illustrative (15.2)
SIG_G = np.radians(2.0)        # heading std of the robot pose (rad), illustrative (15.2)
MOUNT_ERR = 5.0                # mounting yaw error in figure 1 (deg)
# RTISSLAM-3D (Steckel, Katter, Jansen, submitted): Husky with eRTIS
H_AXLE, R_WHEEL = 0.158, 0.165  # sensor above the wheel axles, wheel radius (m)
IMU_ROLL, IMU_PITCH = 1.2, 1.0  # RMS roll and pitch errors of the IMU attitude filter (deg)
REF_TILT, REF_SITE = 1.5, 80.0  # residual tilt of the lidar reference (deg) and the size of the site (m)
MAP2D_TILT = 4.4                # tilt of the 2D RTISSLAM map lifted to 3D (deg)
H_S = H_AXLE + R_WHEEL          # height of the sensor above flat ground (m)
R_MAX = 5.0                     # range of interest for the tilt rule (m)


# ------------------------------------------------------------------ 2D poses
def rot(g):
    c, s = np.cos(g), np.sin(g)
    return np.array([[c, -s], [s, c]])


def compose(a, b):
    """xi_a (+) xi_b: the pose b, given in the frame of a, expressed in the frame in which a is given."""
    t = a[:2] + rot(a[2]) @ b[:2]
    return np.array([t[0], t[1], a[2] + b[2]])


def invert(a):
    """(-) xi_a: the pose of the parent frame seen from a."""
    t = -rot(-a[2]) @ a[:2]
    return np.array([t[0], t[1], -a[2]])


def apply_pose(a, p):
    """p^A = calR(gamma) p^B + t for a point p^B given in the frame whose pose in A is a."""
    return a[:2] + rot(a[2]) @ np.asarray(p)


def polar(r, th):
    return np.array([r * np.cos(th), r * np.sin(th)])


def cov_sensor(r, th, sr=SIG_R, st=SIG_TH):
    J = np.array([[np.cos(th), -r * np.sin(th)], [np.sin(th), r * np.cos(th)]])
    return J @ np.diag([sr ** 2, st ** 2]) @ J.T


def cov_world(xi, mount, r, th, sxy=SIG_XY, sg=SIG_G, sr=SIG_R, st=SIG_TH):
    """C_W = J_xi C_xi J_xi^T + calR C_R calR^T, for the point p^W = t + calR(gamma) p^R."""
    pS = polar(r, th)
    pR = apply_pose(mount, pS)
    CR = rot(mount[2]) @ cov_sensor(r, th, sr, st) @ rot(mount[2]).T
    Rg = rot(xi[2])
    dR = np.array([[-np.sin(xi[2]), -np.cos(xi[2])], [np.cos(xi[2]), -np.sin(xi[2])]])
    Jxi = np.column_stack([np.eye(2), dR @ pR])
    Cxi = np.diag([sxy ** 2, sxy ** 2, sg ** 2])
    return Jxi @ Cxi @ Jxi.T + Rg @ CR @ Rg.T, Rg @ CR @ Rg.T


def ell(ax, mu, C, k=3.0, **kw):
    """Ellipse of k standard deviations in a top view (plot coordinates: y to the left on the horizontal axis)."""
    w, V = np.linalg.eigh(C)
    ang = np.degrees(np.arctan2(V[0, 1], V[1, 1]))      # major axis, in (y, x) plot coordinates
    kw.setdefault("zorder", 4)
    e = Ellipse((mu[1], mu[0]), 2 * k * np.sqrt(w[1]), 2 * k * np.sqrt(w[0]), angle=ang, fill=False, **kw)
    ax.add_patch(e)
    return e


# ------------------------------------------------------------------ drawing helpers (top view: x up, y left)
def triad(ax, xi, L=0.3, lw=1.6, cx=MAGENTA, cy=TEAL, label=None, zorder=6):
    o = xi[:2]
    ex = o + L * rot(xi[2]) @ [1, 0]
    ey = o + L * rot(xi[2]) @ [0, 1]
    for e, c in ((ex, cx), (ey, cy)):
        ax.annotate("", xy=(e[1], e[0]), xytext=(o[1], o[0]),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, shrinkA=0, shrinkB=0), zorder=zorder)
    ax.plot(o[1], o[0], "o", color=INK, ms=3.5, zorder=zorder + 1)
    if label:
        ax.text(o[1] - 0.06, o[0] - 0.06, label, fontsize=8, ha="left", va="top", color=INK)


def robot(ax, xi, length=0.55, width=0.42, back=0.18):
    """Outline of a robot body around the axle center (pose xi), with two wheels."""
    pts = np.array([[-back, -width / 2], [length - back, -width / 2], [length - back, width / 2], [-back, width / 2]])
    P = np.array([apply_pose(xi, p) for p in pts])
    ax.add_patch(Polygon(P[:, ::-1], closed=True, fc="#eef0f2", ec=GREY, lw=0.8, zorder=2))
    for sgn in (-1, 1):
        w = np.array([[-0.09, sgn * (width / 2 + 0.01)], [0.09, sgn * (width / 2 + 0.01)],
                      [0.09, sgn * (width / 2 + 0.05)], [-0.09, sgn * (width / 2 + 0.05)]])
        W = np.array([apply_pose(xi, p) for p in w])
        ax.add_patch(Polygon(W[:, ::-1], closed=True, fc=GREY, ec=GREY, lw=0.5, zorder=2))


def topview(ax, xlab=r"$y_w$ (m)", ylab=r"$x_w$ (m)"):
    ax.set_aspect("equal")
    ax.invert_xaxis()
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)


def post(ax, p, **kw):
    ax.plot(p[1], p[0], "^", color=INK, ms=5.5, mfc="white", mew=1.0, zorder=9, **kw)   # print_lines scales it


# ------------------------------------------------------------------ figure 1: the whole message
POSTS = [np.array([3.0, 2.5]), np.array([1.0, 3.0])]
R_ARC = 2.0


def arc_poses(n=7):
    g = np.linspace(0, np.pi / 2, n)
    return [np.array([R_ARC * np.sin(a), R_ARC * (1 - np.cos(a)), a]) for a in g]


def detect(xi, mount, p):
    """True (r, theta) of world point p seen by the sensor mounted with `mount` on a robot at xi."""
    sens = compose(xi, mount)
    q = rot(-sens[2]) @ (p - sens[:2])
    return np.hypot(*q), np.arctan2(q[1], q[0])


def fig_idea():
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 5.0), gridspec_kw=dict(width_ratios=[1, 1.05]))
    # a) one echo in three frames
    ax = axs[0]
    xi = np.array([1.2, 0.5, np.radians(30)])
    mount = np.array([B_X, 0.0, 0.0])
    sens = compose(xi, mount)
    p = apply_pose(sens, polar(2.0, np.radians(20)))
    robot(ax, xi)
    triad(ax, np.zeros(3), L=0.45, cx=INK, cy=INK, label=r"$W$")
    triad(ax, xi, L=0.35, cx=GREY, cy=GREY)
    ax.text(xi[1] - 0.1, xi[0] - 0.3, r"$R$", fontsize=9, color=INK)
    triad(ax, sens, L=0.35)
    ax.text(sens[1] - 0.08, sens[0] + 0.28, r"$S$", fontsize=9, color=INK)
    ax.plot([sens[1], p[1]], [sens[0], p[0]], color=MAGENTA, lw=1.0, ls="--")
    post(ax, p)
    ax.annotate("", xy=(xi[1], xi[0]), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, shrinkA=0, shrinkB=3))
    ax.text(0.5 * xi[1] + 0.12, 0.5 * xi[0] + 0.05, r"$\vec t$", fontsize=10)
    ax.text(p[1] + 0.1, p[0] + 0.12, r"$\vec p^{\,W}$", fontsize=10)
    mid = 0.5 * (sens[:2] + p)
    ax.text(mid[1] + 0.05, mid[0] + 0.12, r"$(r, \theta)$ in $S$", fontsize=9, color=MAGENTA, rotation=0)
    topview(ax)
    ax.set_xlim(2.7, -0.6)
    ax.set_ylim(-0.4, 3.5)
    ax.set_title("a) One Echo, Three Frames", loc="left", fontsize=9.5)

    # b) driving an arc past two posts
    ax = axs[1]
    poses = arc_poses()
    th = np.linspace(0, np.pi / 2, 100)
    ax.plot(R_ARC * (1 - np.cos(th)), R_ARC * np.sin(th), color=LIGHT, lw=1.0, zorder=1)
    for k, xi in enumerate(poses):
        triad(ax, compose(xi, [B_X, 0, 0]), L=0.22, lw=1.0)
    out = {}
    for P in POSTS:
        post(ax, P)
    good, nob, mis, exact_n, exact_m = [], [], [], [], []
    for xi in poses:
        for P in POSTS:
            r, t = detect(xi, [B_X, 0, 0], P)
            if abs(t) > np.radians(85):
                continue
            exact_n.append(apply_pose(xi, polar(r, t)))
            exact_m.append(apply_pose(compose(xi, [B_X, 0, np.radians(MOUNT_ERR)]), polar(r, t)))
            r, t = r + SIG_R * rng.standard_normal(), t + SIG_TH * rng.standard_normal()
            g = apply_pose(compose(xi, [B_X, 0, 0]), polar(r, t))
            n = apply_pose(xi, polar(r, t))                                          # lever arm forgotten
            m = apply_pose(compose(xi, [B_X, 0, np.radians(MOUNT_ERR)]), polar(r, t))  # mounting yaw wrong
            good.append(g); nob.append(n); mis.append(m)
    good, nob, mis = map(np.array, (good, nob, mis))
    ax.plot(good[:, 1], good[:, 0], "o", color=MAGENTA, ms=2.6, zorder=8, label="full chain $W \\to R \\to S$")
    ax.plot(nob[:, 1], nob[:, 0], "s", color=TEAL, ms=2.6, zorder=8, label="lever arm $b$ forgotten")
    ax.plot(mis[:, 1], mis[:, 0], "D", color=GREY, ms=2.4, zorder=8,

            label=f"mounting yaw off by {MOUNT_ERR:.0f}" + DEG)
    ax.plot([], [], "^", color=INK, mfc="white", mew=1.2, label="post")
    topview(ax)
    ax.set_xlim(3.7, -0.5)
    ax.set_ylim(-0.4, 3.5)
    ax.set_title("b) Seven Pings on an Arc", loc="left", fontsize=9.5)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04), **LEG)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    print_lines(fig).savefig(FIG / "idea.pdf")
    plt.close(fig)
    # spreads (largest distance of an estimate from its post)
    out["n_det"] = len(good)
    out["spread_nob"] = spread(np.array(exact_n))
    out["spread_mis"] = spread(np.array(exact_m))
    out["rms_good"] = rms(good)
    return out


def rms(est):
    """RMS distance (m) between the estimates and the posts they belong to."""
    d = np.min(np.stack([np.linalg.norm(est - P, axis=1) for P in POSTS]), axis=0)
    return np.sqrt(np.mean(d ** 2))


def spread(est):
    """Largest distance (m) between an estimate and the post it belongs to."""
    d = np.min(np.stack([np.linalg.norm(est - P, axis=1) for P in POSTS]), axis=0)
    return d.max()


# ------------------------------------------------------------------ figure 2: composing poses, two sonars
def fig_compose():
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axs[0]
    xi1 = np.array([1.0, 0.4, np.radians(20)])
    xi12 = np.array([1.2, 0.5, np.radians(40)])
    xi2 = compose(xi1, xi12)
    inv12 = invert(xi12)
    triad(ax, np.zeros(3), L=0.4, cx=INK, cy=INK, label=r"$W$")
    triad(ax, xi1, L=0.35, label=None)
    triad(ax, xi2, L=0.35)
    ax.text(xi1[1] + 0.12, xi1[0] - 0.05, r"$\vec x_1$", fontsize=10)
    ax.text(xi2[1] - 0.05, xi2[0] + 0.12, r"$\vec x_2 = \vec x_1 \oplus \vec x_{12}$", fontsize=10)
    ax.annotate("", xy=(xi1[1], xi1[0]), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, shrinkA=0, shrinkB=3))
    ax.annotate("", xy=(xi2[1], xi2[0]), xytext=(xi1[1], xi1[0]),
                arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.2, shrinkA=3, shrinkB=3))
    m = 0.5 * (xi1[:2] + xi2[:2])
    ax.text(m[1] - 0.12, m[0] - 0.15, r"$\vec x_{12}$" + "\n(in frame 1)", fontsize=9, color=MAGENTA, ha="left")
    # the inverse, drawn from frame 2 back to frame 1
    back = compose(xi2, inv12)
    ax.annotate("", xy=(back[1] + 0.0, back[0]), xytext=(xi2[1], xi2[0]),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.0, ls="--", shrinkA=3, shrinkB=3,
                                connectionstyle="arc3,rad=0.35"))
    ax.text(m[1] + 0.62, m[0] - 0.05, r"$\ominus\vec x_{12}$" + "\n(in frame 2)", fontsize=9, color=TEAL,
            ha="right")
    topview(ax)
    ax.set_xlim(2.2, -0.8)
    ax.set_ylim(-0.3, 2.9)
    ax.set_title("a) Composing and Inverting Poses", loc="left", fontsize=9.5)

    ax = axs[1]
    xi = np.zeros(3)
    m1 = np.array([B_X, 0.0, 0.0])
    m2 = np.array([0.0, 0.25, np.radians(90)])
    robot(ax, xi)
    triad(ax, xi, L=0.25, cx=GREY, cy=GREY)
    ax.text(-0.04, -0.06, r"$R$", fontsize=9)
    s1, s2 = compose(xi, m1), compose(xi, m2)
    triad(ax, s1, L=0.3)
    triad(ax, s2, L=0.3)
    ax.text(s1[1] - 0.05, s1[0] + 0.33, r"$S_1$", fontsize=9)
    ax.text(s2[1] + 0.33, s2[0] - 0.02, r"$S_2$", fontsize=9, ha="right")
    P = np.array([1.4, 1.1])
    post(ax, P)
    r1, t1 = detect(xi, m1, P)
    r2, t2 = detect(xi, m2, P)
    for s, c in ((s1, MAGENTA), (s2, TEAL)):
        ax.plot([s[1], P[1]], [s[0], P[0]], color=c, lw=1.0, ls="--")
    ax.text(0.5 * (s1[1] + P[1]) - 0.05, 0.5 * (s1[0] + P[0]) + 0.1,
            f"$r = {r1:.2f}$ m\n" + r"$\theta = " + f"{np.degrees(t1):.0f}" + r"^\circ$", fontsize=8,
            color=MAGENTA, ha="left")
    ax.text(0.5 * (s2[1] + P[1]) + 0.05, 0.5 * (s2[0] + P[0]) - 0.15,
            f"$r = {r2:.2f}$ m\n" + r"$\theta = " + f"{np.degrees(t2):.0f}" + r"^\circ$", fontsize=8,
            color=TEAL, ha="right", va="top")
    topview(ax, r"$y$ of the robot (m)", r"$x$ of the robot (m)")
    ax.set_xlim(1.8, -0.6)
    ax.set_ylim(-0.4, 1.8)
    ax.set_title("b) Two Sonars, One Robot", loc="left", fontsize=9.5)
    fig.tight_layout()
    print_lines(fig).savefig(FIG / "compose.pdf")
    plt.close(fig)
    return dict(xi1=xi1, xi12=xi12, xi2=xi2, inv12=inv12, r1=r1, t1=t1, r2=r2, t2=t2, m2=m2, P=P)


# ------------------------------------------------------------------ figure 3: uncertainty ellipses
RANGES = (1.0, 2.0, 4.0)


def fig_ellipse():
    fig, axs = plt.subplots(1, 3, figsize=(10.4, 3.9), gridspec_kw=dict(width_ratios=[1, 1.15, 1.1]))
    cols = (MAGENTA, TEAL, AMBER)
    out = {}
    # a) local ellipses around three detections at theta = 30 deg, in the sensor frame (cm), Monte Carlo at 4 m
    ax = axs[0]
    th = np.radians(30)
    nmc = 4000
    for r, c in zip(RANGES, cols):
        C = cov_sensor(r, th) * 1e4                      # cm^2
        ell(ax, np.zeros(2), C, k=3, color=c, lw=1.3, label=f"$r = {r:.0f}$ m")
        if r == RANGES[-1]:
            rr = r + SIG_R * rng.standard_normal(nmc)
            tt = th + SIG_TH * rng.standard_normal(nmc)
            pts = (np.stack([rr * np.cos(tt), rr * np.sin(tt)], 1) - polar(r, th)) * 100
            ax.plot(pts[:, 1], pts[:, 0], ".", color=GREY, ms=0.8, alpha=0.5, zorder=1, rasterized=True)
            Cmc = np.cov(pts.T)
            out["mc_ratio"] = np.sqrt(np.linalg.eigvalsh(Cmc)[1] / np.linalg.eigvalsh(C)[1])
    ax.plot([], [], ".", color=GREY, ms=4, label="Monte Carlo, 4 m")
    ax.set_aspect("equal")
    ax.invert_xaxis()
    ax.set_xlim(48, -48)
    ax.set_ylim(-48, 48)
    ax.set_xlabel(r"Offset along $y$ (cm)")
    ax.set_ylabel(r"Offset along $x$ (cm)")
    ax.set_title("a) In the Sensor Frame", loc="left", fontsize=9.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, **LEG)

    # b) in the world: robot at a pose, three detections at 1, 2, 4 m, with and without pose uncertainty
    ax = axs[1]
    xi = np.array([0.0, 0.0, np.radians(0)])
    mount = np.array([B_X, 0.0, 0.0])
    robot(ax, xi)
    triad(ax, compose(xi, mount), L=0.3)
    for r, c in zip(RANGES, cols):
        t = np.radians(30)
        p = apply_pose(compose(xi, mount), polar(r, t))
        Cw, Cs = cov_world(xi, mount, r, t)
        ell(ax, p, Cs, k=3, color=MAGENTA, lw=1.0)
        ell(ax, p, Cw, k=3, color=GREY, lw=1.0)
        post(ax, p)
    ax.plot([], [], color=MAGENTA, label="echo only")
    ax.plot([], [], color=GREY, label="echo and pose")
    topview(ax)
    ax.set_xlim(2.8, -0.7)
    ax.set_ylim(-0.4, 4.2)
    ax.set_title("b) In the World, 3$\\sigma$", loc="left", fontsize=9.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, **LEG)

    # c) largest standard deviation against range
    ax = axs[2]
    r = np.linspace(0.3, 6, 100)
    sd = {"echo": [], "pose": [], "both": []}
    for rk in r:
        Cw, Cs = cov_world(xi, mount, rk, np.radians(30))
        Cp, _ = cov_world(xi, mount, rk, np.radians(30), sr=0, st=0)
        sd["echo"].append(np.sqrt(np.linalg.eigvalsh(Cs)[1]))
        sd["pose"].append(np.sqrt(np.linalg.eigvalsh(Cp)[1]))
        sd["both"].append(np.sqrt(np.linalg.eigvalsh(Cw)[1]))
    ax.plot(r, 100 * np.array(sd["echo"]), color=MAGENTA, label="echo only")
    ax.plot(r, 100 * np.array(sd["pose"]), color=TEAL, label="pose only")
    ax.plot(r, 100 * np.array(sd["both"]), color=GREY, label="echo and pose")
    ax.set_xlabel(r"Range $r$ (m)")
    ax.set_ylabel(r"Largest std. dev. (cm)")
    ax.set_xlim(0, 6)
    ax.set_ylim(0, None)
    ax.set_title("c) Growth With Range", loc="left", fontsize=9.5)
    ax.legend(loc="upper left", ncol=1, **LEGB)
    fig.tight_layout()
    print_lines(fig).savefig(FIG / "ellipse.pdf")
    plt.close(fig)

    for rk in (1.0, 4.0):
        Cw, Cs = cov_world(xi, mount, rk, np.radians(30))
        Cp, _ = cov_world(xi, mount, rk, np.radians(30), sr=0, st=0)
        out[rk] = (np.sqrt(np.linalg.eigvalsh(Cs)[1]), np.sqrt(np.linalg.eigvalsh(Cp)[1]),
                   np.sqrt(np.linalg.eigvalsh(Cw)[1]))
    return out


# ------------------------------------------------------------------ 3D rotations
def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(b):
    c, s = np.cos(b), np.sin(b)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(g):
    c, s = np.cos(g), np.sin(g)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def R_zyx(a, b, g):
    """The rotation order of this book: calR = R_z(gamma) R_y(beta) R_x(alpha)."""
    return Rz(g) @ Ry(b) @ Rx(a)


def R_xyz(a, b, g):
    return Rx(a) @ Ry(b) @ Rz(g)


def rot_angle(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


def azel(u):
    return np.degrees(np.arctan2(u[1], u[0])), np.degrees(np.arcsin(np.clip(u[2], -1, 1)))


def triad3(ax, R, L=1.0, lw=2.0, alpha=1.0, ls="-"):
    for k, c in enumerate((MAGENTA, TEAL, GREY)):
        e = R[:, k] * L
        ax.plot([0, e[0]], [0, e[1]], [0, e[2]], color=c, lw=lw, alpha=alpha, ls=ls)
        ax.scatter([e[0]], [e[1]], [e[2]], color=c, s=10, alpha=alpha)


ORD = (np.radians(30), np.radians(-30), np.radians(60))   # alpha, beta, gamma of figure 4


# ------------------------------------------------------------------ figure 5: when may a ground robot ignore it
BETAS = (2.0, 5.0, 10.0)


def fig_tilt():
    fig, axs = plt.subplots(1, 3, figsize=(10.6, 3.9), gridspec_kw=dict(width_ratios=[1.25, 0.9, 1.25]))
    out = {}
    # a) side view: x to the right, z up. The horizontal slice of the image (varphi_S = 0) of a sensor pitched down.
    ax = axs[0]
    ax.fill_between([-0.5, 6], [-0.15, -0.15], [0, 0], color="#eef0f2", lw=0)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.add_patch(plt.Rectangle((-0.4, R_WHEEL - 0.06), 0.65, 0.15, fc="#eef0f2", ec=GREY, lw=0.8))
    ax.plot([-0.25, 0.1], [R_WHEEL, R_WHEEL], "o", ms=13, mfc="white", mec=GREY, mew=0.8, zorder=3)
    ax.plot(0.25, H_S, "o", color=INK, ms=3.5, zorder=6)
    ax.annotate("", xy=(0.75, H_S), xytext=(0.25, H_S), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.4))
    ax.annotate("", xy=(0.25, H_S + 0.2), xytext=(0.25, H_S), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.4))
    for bdeg, c in zip((0.0,) + BETAS, (MAGENTA, TEAL, AMBER, GREY)):
        if bdeg == 0:
            ax.plot([0.25, 6], [H_S, H_S], color=c, lw=1.4, ls="--", label=r"$\beta = 0^\circ$")
            continue
        d = H_S / np.tan(np.radians(bdeg))
        ax.plot([0.25, 0.25 + d], [H_S, 0], color=c, lw=1.4, label=rf"$\beta = {bdeg:.0f}^\circ$")
        ax.plot(0.25 + d, 0, "o", color=c, ms=3.5)
        out[bdeg] = d
    ax.set_xlim(-0.5, 6)
    ax.set_ylim(-0.15, 0.75)
    ax.set_xlabel(r"Forward distance (m)")
    ax.set_ylabel(r"Height (m)")
    ax.set_title("a) Horizontal Slice and Ground", loc="left", fontsize=9.5)
    ax.legend(loc="upper right", ncol=2, **LEGB)

    # b) errors of a point at 4 m if the pitch is ignored
    ax = axs[1]
    b = np.linspace(0, 10, 200)
    r = 4.0
    ax.plot(b, 100 * r * np.sin(np.radians(b)), color=GREY, label=r"height, $r \sin\beta$")
    ax.plot(b, 100 * r * (1 - np.cos(np.radians(b))), color=MAGENTA, label=r"horizontal, $r(1 - \cos\beta)$")
    ax.set_xlabel(r"Pitch $\beta$ ($^\circ$)")
    ax.set_ylabel(r"Error at $r = 4$ m (cm)")
    ax.set_xlim(0, 10); ax.set_ylim(0, None)
    ax.set_title("b) Errors of an Echo at 4 m", loc="left", fontsize=9.5)
    ax.legend(loc="upper left", ncol=1, **LEGB)

    # c) the world horizon seen by a tilted sensor, LAEAP disc seen from behind the sensor
    ax = axs[2]
    graticule(ax, lines=GREY)
    thw = np.linspace(-89, 89, 300)
    uW = np.stack([np.cos(np.radians(thw)), np.sin(np.radians(thw)), 0 * thw])
    for (al, be), c, lab in (((0, 0), MAGENTA, "level"), ((0, 10), TEAL, r"$\beta = 10^\circ$"),
                             ((20, 0), AMBER, r"$\alpha = 20^\circ$"),
                             ((20, 10), GREY, r"$\alpha = 20^\circ$, $\beta = 10^\circ$")):
        Rs = R_zyx(np.radians(al), np.radians(be), 0.0)
        uS = Rs.T @ uW
        ok = uS[0] > 0
        az, el = np.degrees(np.arctan2(uS[1], uS[0])), np.degrees(np.arcsin(np.clip(uS[2], -1, 1)))
        px, py = laeap_xy(az[ok], el[ok])
        ax.plot(px, py, color=c, lw=1.4, label=lab)
    ax.text(-1.25, 0.06, "L", fontsize=7, color=INK, fontweight="bold")
    ax.text(1.25, 0.06, "R", fontsize=7, color=INK, fontweight="bold", ha="right")
    ax.set_title("c) World Horizon in the Sensor", loc="left", fontsize=9.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, **LEGB)   # below the disc, off the curves
    fig.tight_layout()
    print_lines(fig).savefig(FIG / "tilt.pdf")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ numbers
def main():
    FIG.mkdir(exist_ok=True)
    apply()
    idea = fig_idea()
    comp = fig_compose()
    el = fig_ellipse()
    tl = fig_tilt()

    L = ["% written by code/make_figures.py, do not edit"]

    def cmd(name, val):
        L.append(rf"\newcommand{{\{name}}}{{{val}}}")

    # the example of section 2 and 3: robot at (2, 1, 30 deg), sensor 20 cm ahead, echo at 2 m and 20 deg
    xi = np.array([2.0, 1.0, np.radians(30)])
    mount = np.array([B_X, 0.0, 0.0])
    r0, t0 = 2.0, np.radians(20)
    pS = polar(r0, t0)
    pR = apply_pose(mount, pS)
    pW = apply_pose(xi, pR)
    cmd("exX", f"{xi[0]:.1f}"); cmd("exY", f"{xi[1]:.1f}"); cmd("exG", f"{np.degrees(xi[2]):.0f}")
    cmd("exR", f"{r0:.1f}"); cmd("exTh", f"{np.degrees(t0):.0f}")
    cmd("exSx", f"{pS[0]:.3f}"); cmd("exSy", f"{pS[1]:.3f}")
    cmd("exRx", f"{pR[0]:.3f}"); cmd("exRy", f"{pR[1]:.3f}")
    cmd("exWx", f"{pW[0]:.2f}"); cmd("exWy", f"{pW[1]:.2f}")
    pW0 = apply_pose(xi, pS)
    cmd("exNoB", f"{100 * np.linalg.norm(pW - pW0):.0f}")
    inv = invert(xi)
    cmd("invX", f"{inv[0]:.2f}"); cmd("invY", f"{inv[1]:.2f}"); cmd("invG", f"{np.degrees(inv[2]):.0f}")
    cmd("bX", f"{100 * B_X:.0f}")
    # relative pose between two poses (figure 2a)
    x1, x12, x2, i12 = comp["xi1"], comp["xi12"], comp["xi2"], comp["inv12"]
    for nm, v in (("One", x1), ("OneTwo", x12), ("Two", x2), ("InvOneTwo", i12)):
        cmd(f"p{nm}X", f"{v[0]:.2f}"); cmd(f"p{nm}Y", f"{v[1]:.2f}"); cmd(f"p{nm}G", f"{np.degrees(v[2]):.0f}")
    # two sonars (figure 2b)
    cmd("twoRone", f"{comp['r1']:.2f}"); cmd("twoTone", f"{np.degrees(comp['t1']):.0f}")
    cmd("twoRtwo", f"{comp['r2']:.2f}"); cmd("twoTtwo", f"{np.degrees(comp['t2']):.0f}")
    cmd("twoBy", f"{100 * comp['m2'][1]:.0f}")
    cmd("twoPx", f"{comp['P'][0]:.1f}"); cmd("twoPy", f"{comp['P'][1]:.1f}")
    # mounting errors
    cmd("mountOneDegFour", f"{100 * 4.0 * np.radians(1.0):.0f}")
    cmd("mountErr", f"{MOUNT_ERR:.0f}")
    cmd("arcR", f"{R_ARC:.0f}")
    cmd("nDet", f"{idea['n_det']}")
    cmd("spreadNoB", f"{100 * idea['spread_nob']:.0f}")
    cmd("spreadMis", f"{100 * idea['spread_mis']:.0f}")
    cmd("rmsGood", f"{100 * idea['rms_good']:.0f}")
    # uncertainty
    cmd("sigR", f"{100 * SIG_R:.0f}"); cmd("sigTh", f"{np.degrees(SIG_TH):.0f}")
    cmd("sigXY", f"{100 * SIG_XY:.0f}"); cmd("sigG", f"{np.degrees(SIG_G):.0f}")
    cmd("latOne", f"{100 * el[1.0][0]:.1f}"); cmd("latFour", f"{100 * el[4.0][0]:.0f}")
    cmd("poseOne", f"{100 * el[1.0][1]:.1f}"); cmd("poseFour", f"{100 * el[4.0][1]:.0f}")
    cmd("bothOne", f"{100 * el[1.0][2]:.1f}"); cmd("bothFour", f"{100 * el[4.0][2]:.0f}")
    cmd("mcRatio", f"{el['mc_ratio']:.2f}")
    cmd("biasTwo", f"{1000 * 4.0 * (1 - np.exp(-SIG_TH ** 2 / 2)):.1f}")
    s15 = np.radians(15)
    cmd("biasWide", f"{100 * 4.0 * (1 - np.exp(-s15 ** 2 / 2)):.0f}")
    # tilt
    cmd("hAxle", f"{100 * H_AXLE:.1f}"); cmd("rWheel", f"{100 * R_WHEEL:.1f}"); cmd("hS", f"{H_S:.2f}")
    for bdeg, nm in zip(BETAS, ("Two", "Five", "Ten")):
        cmd(f"hit{nm}", f"{tl[bdeg]:.1f}")
    cmd("rMax", f"{R_MAX:.0f}")
    cmd("betaMax", f"{np.degrees(np.arctan(H_S / R_MAX)):.1f}")
    cmd("vertOneFour", f"{100 * 4.0 * np.sin(np.radians(1.0)):.0f}")
    cmd("vertFiveFour", f"{100 * 4.0 * np.sin(np.radians(5.0)):.0f}")
    cmd("horFiveFour", f"{100 * 4.0 * (1 - np.cos(np.radians(5.0))):.1f}")
    cmd("horOneFour", f"{1000 * 4.0 * (1 - np.cos(np.radians(1.0))):.1f}")
    cmd("imuRoll", f"{IMU_ROLL:.1f}"); cmd("imuPitch", f"{IMU_PITCH:.1f}")
    cmd("refTilt", f"{REF_TILT:.1f}"); cmd("refSite", f"{REF_SITE:.0f}")
    cmd("refGain", f"{REF_SITE * np.tan(np.radians(REF_TILT)):.1f}")
    cmd("mapTilt", f"{MAP2D_TILT:.1f}")
    cmd("mapTiltGain", f"{REF_SITE * np.tan(np.radians(MAP2D_TILT)):.0f}")
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
