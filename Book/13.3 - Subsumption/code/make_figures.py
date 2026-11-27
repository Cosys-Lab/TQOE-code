"""Figures and numbers for book note 14.3, "Subsumption: Layered Behaviors From Sonar". Writes figures/*.pdf and
figures/numbers.tex.

A small 2D simulator of a robot with a sonar in front, driven by the layered acoustic-flow controller of Steckel and
Peremans (IEEE Sensors J. 2017) in the form of Jansen, Laurijssen and Steckel (Sensors 2022) and of the RTISSLAM
navigator (`2026 - RTISSLAM/rtisnav/afc.py`, read only, rewritten here). Built up from simple to complex:
  1. an ideal sensor: every echo is a small spot in the energyscape P(r, theta), no sidelobes, no noise,
  2. the layers one by one: collision avoidance (CA), obstacle avoidance (OA), reactive corridor following (RCF) and
     acoustic-flow corridor following (FLOW), each reading a zone of the energyscape,
  3. the eRTIS: the broadband (20 to 80 kHz, flat band) beam pattern of its 32 microphones in the horizontal plane
     (data/mic_coordinates.mat, copied from 10.1) as the bearing PSF, random echo phases, complex noise at three SNRs,
     a CFAR-like threshold and a range-ring threshold against sidelobes, Monte Carlo,
  4. junctions with a steering command from above (a user or a planner),
  5. the real robot: the 2016 Pioneer 3DX runs (data/robot_2016, copied by import_robot_data.py).

Frames as in Notes 2 and 4 and 15.1: sensor frame x forward, y left, azimuth theta positive to the left. The robot
pose is x_t = [x_w, y_w, gamma]^T (axle center, heading gamma), the sensor sits B_ARM ahead of the axle and looks
forward. Speeds: v (m/s), turn rate gdot (rad/s, positive to the left).

Simulation results of the Monte Carlo runs are cached in results/ (delete the folder to recompute).
"""
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402

FIG = HERE / "figures"
RES = HERE / "results"
CACHE_VERSION = 10
INK = "#252D32"
DEG = r"$^\circ$"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
C = 343.0

# ------------------------------------------------------------------ robot and sensor
B_ARM = 0.15          # lever arm b: sensor ahead of the axle (m)
R_BODY = 0.25         # robot body: a disc of this radius around the axle center (m), so 0.5 m wide
V_IN = 0.5            # commanded speed (m/s)
GDOT_MAX = 1.0        # largest turn rate (rad/s)
ACC_V, ACC_G = 0.6, 3.0   # acceleration limits (m/s^2, rad/s^2)
DT = 0.02             # simulation step (s)
PING_EVERY = 5        # one ping every 5 steps: 10 Hz, as the eRTIS on a Jetson
RMAX = 4.0            # range of the energyscape (m)
SIGMA_REF = 0.05      # strength sigma_p of the reference point (m), Note 2
GAMMA_WALL = 0.9      # reflection coefficient of the walls, Note 2

# ------------------------------------------------------------------ the energyscape grid
RG = np.arange(0.1, RMAX + 1e-9, 0.025)          # range r (m)
TG = np.arange(-90.0, 90.0 + 1e-9, 2.0)          # azimuth theta (deg)
RR, TT = np.meshgrid(RG, np.radians(TG), indexing="ij")
XX, YY = RR * np.cos(TT), RR * np.sin(TT)        # sensor frame coordinates of every cell (m)
NR, NT = RR.shape

# ------------------------------------------------------------------ the zones of the four layers (sensor frame)
R_CA = 0.45                                      # CA: half disc in front
X_OA, Y_OA = 1.5, 0.45                           # OA: the collision lane, |y| < half the width + 20 cm
THETA_RCF, R_RCF = 45.0, 2.0                     # RCF: the periphery, |theta| > 45 deg, r < 2 m
FLOW_X = (0.7, 2.5)                              # FLOW: the window along x in which the flow lines are integrated
FLOW_Y = (0.3, 2.0)                              # |lateral distance| of the flow lines
FLOW_DY = 0.05
Z_CA = (RR <= R_CA).astype(float)
Z_OA = ((XX > 0) & (XX <= X_OA) & (np.abs(YY) <= Y_OA) & (RR > R_CA)).astype(float)
Z_RCF = ((np.abs(TT) >= np.radians(THETA_RCF)) & (RR <= R_RCF) & (RR > R_CA)).astype(float)
Z_FLOW = ((XX >= FLOW_X[0]) & (XX <= FLOW_X[1]) & (np.abs(YY) >= FLOW_Y[0] - FLOW_DY / 2)
          & (np.abs(YY) <= FLOW_Y[1] + FLOW_DY / 2))
FLOW_SHARE = 0.6                                 # the peak must hold this share of the energy of its side
Y_LINES = np.arange(-FLOW_Y[1], FLOW_Y[1] + 1e-9, FLOW_DY)
Y_LINES = Y_LINES[np.abs(Y_LINES) >= FLOW_Y[0] - 1e-9]
FLOW_IDX = np.where(Z_FLOW, np.argmin(np.abs(YY[..., None] - Y_LINES), -1), -1)
FLOW_CNT = np.bincount(FLOW_IDX[Z_FLOW], minlength=len(Y_LINES)).astype(float)

# ------------------------------------------------------------------ gains and thresholds
GAINS = dict(gdot_ca=0.8, g_oa=1.0, g_v=0.3, g_rcf=0.6, g_flow=0.4)
E_MIN = dict(CA=0.3, OA=0.3, RCF=0.3, FLOW=0.008)
KAPPA_DB = 10.0       # CFAR-like threshold above the noise floor (dB)
RING_DB = 8.0        # cells more than this below the strongest cell at the same range are dropped (sidelobes)
STACKS = {            # name: layers, color (good to bad)
    "CA": (("CA",), GREY),
    "CA+OA": (("CA", "OA"), AMBER),
    "CA+OA+RCF": (("CA", "OA", "RCF"), TEAL),
    "CA+OA+RCF+FLOW": (("CA", "OA", "RCF", "FLOW"), MAGENTA),
}
LAYER_COLOR = {"CA": GREY, "OA": AMBER, "RCF": TEAL, "FLOW": MAGENTA, "CMD": INK}

NUM = {}


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value)


# ------------------------------------------------------------------ eRTIS bearing PSF
def ertis_positions():
    """The 32 microphones of the eRTIS (data/mic_coordinates.mat, copied from 10.1), centered, (p_y, p_z) in m."""
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    return m - m.mean(0)


def ertis_bearing_psf():
    """Broadband delay-and-sum beam pattern of the eRTIS in the horizontal plane (varphi = 0), the power mean over a
    flat band from 20 to 80 kHz, as an amplitude [look theta_0 on TG x source theta on a 0.5 deg grid]."""
    py = ertis_positions()[:, 0]
    f = np.linspace(20e3, 80e3, 41)
    src = np.arange(-90, 90.01, 0.5)
    s = np.sin(np.radians(src))[None, :] - np.sin(np.radians(TG))[:, None]
    B2 = np.zeros_like(s)
    for fk in f:
        B2 += np.abs(np.exp(1j * 2 * np.pi * fk / C * s[..., None] * py).mean(-1)) ** 2
    return src, np.sqrt(B2 / len(f))


PSF_SRC, PSF_ERTIS = ertis_bearing_psf()


def directivity(th):
    """Round-trip directivity of emitter and array, a simple cardioid, -6 dB at the side (an assumption)."""
    return 0.5 * (1 + np.cos(th))


# ------------------------------------------------------------------ worlds
class World:
    """Walls (segments), points (position, sigma_p) and round poles (center, radius) in the world frame."""

    def __init__(self, walls, points, sig, poles=()):
        self.walls = np.array(walls, float).reshape(-1, 2, 2)
        self.points = np.array(points, float).reshape(-1, 2)
        self.sig = np.array(sig, float)
        self.poles = np.array(poles, float).reshape(-1, 3)


def wall_points(rng, walls, spacing=0.7):
    """Random strong points on the walls (door frames, pipes, signs), a Poisson process along every wall."""
    pts, sig = [], []
    for (a, b) in walls:
        a, b = np.array(a, float), np.array(b, float)
        L = np.linalg.norm(b - a)
        n = rng.poisson(L / spacing)
        s = rng.uniform(0, 1, n)
        pts.append(a + s[:, None] * (b - a))
        sig.append(rng.uniform(0.6, 1.4, n) * SIGMA_REF)
    return np.concatenate(pts), np.concatenate(sig)


def corridor(rng, pole=True, length=26.0, spacing=0.7):
    walls = [((-2, 1), (length, 1)), ((-2, -1), (length, -1))]
    p, s = wall_points(rng, walls, spacing)
    poles = [(12.0, 0.3, 0.05)] if pole else []
    return World(walls, p, s, poles)


def t_junction(rng):
    walls = [((-2, 1), (12, 1)), ((-2, -1), (12, -1)), ((12, 1), (12, 10)), ((12, -1), (12, -10)),
             ((14, -10), (14, 10))]
    p, s = wall_points(rng, walls)
    return World(walls, p, s)


def l_corner(rng):
    walls = [((-2, 1), (12, 1)), ((12, 1), (12, 10)), ((-2, -1), (14, -1)), ((14, -1), (14, 10))]
    p, s = wall_points(rng, walls)
    return World(walls, p, s)


# ------------------------------------------------------------------ echoes and energyscapes
def occluded(src, dst, walls, own=None):
    """True where the line from src [2] to dst [K x 2] crosses a wall before reaching dst."""
    if len(dst) == 0:
        return np.zeros(0, bool)
    a, b = walls[:, 0], walls[:, 1]                    # [S x 2]
    d = dst - src                                      # [K x 2]
    e = b - a                                          # [S x 2]
    den = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]
    w = a[None] - src                                  # [1 x S x 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[..., 0] * e[None, :, 1] - w[..., 1] * e[None, :, 0]) / den
        u = (w[..., 0] * d[:, None, 1] - w[..., 1] * d[:, None, 0]) / den
    hit = (np.abs(den) > 1e-12) & (t > 1e-6) & (t < 1 - 1e-4) & (u > -1e-9) & (u < 1 + 1e-9)
    if own is not None:
        hit[np.arange(len(dst)), own] = False
    return hit.any(1)


def echoes(world, pose):
    """Echoes (range r, azimuth theta in rad, amplitude relative to the call at 1 m) seen by the sensor of a robot at
    pose = (x_w, y_w, gamma). Points: sigma_p / r^2, walls (foot of the perpendicular): Gamma / 2r, poles (glint):
    sqrt(a / (r + a)) / 2r, all as in Note 2, times the directivity."""
    x, y, g = pose
    s = np.array([x + B_ARM * np.cos(g), y + B_ARM * np.sin(g)])
    out_r, out_t, out_a = [], [], []

    def add(q, amp, rng_, own=None):
        rel = q - s
        th = np.arctan2(rel[:, 1], rel[:, 0]) - g
        th = (th + np.pi) % (2 * np.pi) - np.pi
        ok = (rng_ <= RMAX) & (rng_ >= RG[0]) & (np.abs(th) <= np.pi / 2)
        if ok.any():
            occ = occluded(s, q[ok], world.walls, None if own is None else own[ok])
            keep = np.where(ok)[0][~occ]
            out_r.append(rng_[keep])
            out_t.append(th[keep])
            out_a.append(amp[keep] * directivity(th[keep]))

    if len(world.points):
        r = np.linalg.norm(world.points - s, axis=1)
        add(world.points, world.sig / np.maximum(r, 0.05) ** 2, r)
    a, b = world.walls[:, 0], world.walls[:, 1]
    e = b - a
    u = np.einsum("ij,ij->i", s - a, e) / np.einsum("ij,ij->i", e, e)
    foot = a + np.clip(u, 0, 1)[:, None] * e
    inside = (u > 0) & (u < 1)
    r = np.linalg.norm(foot - s, axis=1)
    if inside.any():
        idx = np.where(inside)[0]
        add(foot[idx], GAMMA_WALL / (2 * np.maximum(r[idx], 0.05)), r[idx], own=idx)
    if len(world.poles):
        cen, rad = world.poles[:, :2], world.poles[:, 2]
        dc = np.linalg.norm(cen - s, axis=1)
        rr = np.maximum(dc - rad, 0.02)
        glint = cen - (cen - s) / dc[:, None] * rad[:, None]
        add(glint, np.sqrt(rad / (rr + rad)) / (2 * rr), rr)
    if not out_r:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    return np.concatenate(out_r), np.concatenate(out_t), np.concatenate(out_a)


def energyscape(r, th, amp, sensor="ideal", snr_db=60.0, rng=None, raw=False):
    """Energyscape of a set of echoes on the grid (RG x TG). 'ideal': a Gaussian spot of 1.5 deg in bearing and one
    range cell, no sidelobes. 'ertis': the broadband bearing PSF of the eRTIS and random echo phases. Complex noise
    with the standard deviation that gives snr_db for the reference point (sigma_p = SIGMA_REF at 1 m straight ahead).
    Returns the controller input P~: the power, thresholded (KAPPA_DB above the noise floor, and RING_DB below the
    strongest cell at the same range), range-compensated by r^4 and divided by the power of the reference point.
    With raw=True, returns the power P itself (relative to the reference point, no compensation)."""
    rng = rng or np.random.default_rng(0)
    a_ref = SIGMA_REF
    A = np.zeros((NR, NT), complex)
    ri = np.clip(np.round((r - RG[0]) / (RG[1] - RG[0])).astype(int), 0, NR - 1)
    if sensor == "ideal":
        prof = np.exp(-0.5 * ((TG[None, :] - np.degrees(th)[:, None]) / 1.5) ** 2)
        ph = np.ones(len(r))
    else:
        k = np.clip(np.round((np.degrees(th) - PSF_SRC[0]) / 0.5).astype(int), 0, len(PSF_SRC) - 1)
        prof = PSF_ERTIS[:, k].T
        ph = np.exp(1j * rng.uniform(0, 2 * np.pi, len(r)))
    np.add.at(A, ri, (amp * ph)[:, None] * prof)
    sig_n = a_ref * 10 ** (-snr_db / 20)
    A = A + sig_n / np.sqrt(2) * (rng.standard_normal(A.shape) + 1j * rng.standard_normal(A.shape))
    P = np.abs(A) ** 2
    if raw:
        return P / a_ref ** 2
    keep = (P > 10 ** (KAPPA_DB / 10) * sig_n ** 2) & (P >= P.max(1, keepdims=True) * 10 ** (-RING_DB / 10))
    return np.where(keep, P * RR ** 4 / a_ref ** 2, 0.0)


# ------------------------------------------------------------------ the layered controller
class Layered:
    """Subsumption: every layer reads its own zone of P~ and, when its condition holds, turns the command
    (v_in, gdot_in) into its own output. The highest-priority layer that fires wins: CA, OA, FLOW, RCF, command."""

    def __init__(self, layers, gains=GAINS):
        self.layers = set(layers)
        self.g = gains
        self.ca_dir = 0.0

    @staticmethod
    def mean(Z, P, f):
        w = Z * P
        return float((w * f).sum() / max(w.sum(), 1e-12))

    def flow_profile(self, P):
        F = np.bincount(FLOW_IDX[Z_FLOW], weights=P[Z_FLOW], minlength=len(Y_LINES)) / np.maximum(FLOW_CNT, 1)
        return F

    def flow_peaks(self, F):
        out = []
        for side in (1, -1):
            idx = np.where(np.sign(Y_LINES) == side)[0]
            k = idx[np.argmax(F[idx])]
            near = idx[np.abs(Y_LINES[idx] - Y_LINES[k]) <= 0.1]
            yk = float((F[near] * Y_LINES[near]).sum() / max(F[near].sum(), 1e-12))
            share = float(F[near].sum() / max(F[idx].sum(), 1e-12))
            out.append((yk, float(F[k]) if share >= FLOW_SHARE else 0.0))
        return out          # [(y_L, F(y_L)), (y_R, F(y_R))], F = 0 when the side has no single clear peak

    def command(self, P, v_in, g_in):
        g = self.g
        if "CA" in self.layers:
            e = (Z_CA * P).sum()
            if e > E_MIN["CA"]:
                lr = (Z_CA * P * np.sign(YY)).sum()
                if self.ca_dir == 0.0:          # away from the side with more energy, or the command decides
                    self.ca_dir = -np.sign(lr) if abs(lr) > 0.25 * e else (np.sign(g_in) or 1.0)
                return 0.0, self.ca_dir * g["gdot_ca"], "CA"
        self.ca_dir = 0.0
        if "OA" in self.layers:
            e = (Z_OA * P).sum()
            if e > E_MIN["OA"]:
                turn = self.mean(Z_OA, P, np.sign(YY) * np.cos(TT) / RR)
                slow = self.mean(Z_OA, P, np.cos(TT) / RR)
                return v_in * max(0.2, 1 - g["g_v"] * slow), g_in - g["g_oa"] * turn, "OA"
        if "FLOW" in self.layers:
            (yl, fl), (yr, fr) = self.flow_peaks(self.flow_profile(P))
            if fl > E_MIN["FLOW"] and fr > E_MIN["FLOW"]:
                return v_in, g_in + g["g_flow"] * (yl + yr), "FLOW"
        if "RCF" in self.layers:
            e = (Z_RCF * P).sum()
            if e > E_MIN["RCF"]:
                return v_in, g_in - g["g_rcf"] * self.mean(Z_RCF, P, np.sin(TT) / RR), "RCF"
        return v_in, g_in, "CMD"


def collides(world, pose):
    p = np.array(pose[:2])
    a, b = world.walls[:, 0], world.walls[:, 1]
    e = b - a
    u = np.clip(np.einsum("ij,ij->i", p - a, e) / np.einsum("ij,ij->i", e, e), 0, 1)
    if (np.linalg.norm(a + u[:, None] * e - p, axis=1) < R_BODY).any():
        return True
    if len(world.poles):
        if (np.linalg.norm(world.poles[:, :2] - p, axis=1) < R_BODY + world.poles[:, 2]).any():
            return True
    return False


def run(world, ctrl, pose0, done, sensor="ideal", snr_db=60.0, seed=0, t_max=80.0, g_in=0.0, v_in=V_IN):
    """Drive the robot from pose0 until done(pose) or t_max. Returns the poses (every step), the active layer at
    every ping, the speeds and whether it collided."""
    rng = np.random.default_rng(seed)
    pose = np.array(pose0, float)
    v = gd = 0.0
    v_cmd = gd_cmd = 0.0
    poses, layers, cmds = [pose.copy()], [], []
    hit = False
    for k in range(int(t_max / DT)):
        if k % PING_EVERY == 0:
            P = energyscape(*echoes(world, pose), sensor=sensor, snr_db=snr_db, rng=rng)
            g_cmd = g_in(pose) if callable(g_in) else g_in
            v_cmd, gd_cmd, lay = ctrl.command(P, v_in, g_cmd)
            gd_cmd = float(np.clip(gd_cmd, -GDOT_MAX, GDOT_MAX))
            layers.append(lay)
            cmds.append((v_cmd, gd_cmd))
        v += np.clip(v_cmd - v, -ACC_V * DT, ACC_V * DT)
        gd += np.clip(gd_cmd - gd, -ACC_G * DT, ACC_G * DT)
        pose = pose + DT * np.array([v * np.cos(pose[2]), v * np.sin(pose[2]), gd])
        poses.append(pose.copy())
        if collides(world, pose):
            hit = True
            break
        if done(pose):
            break
    return dict(poses=np.array(poses), layers=layers, cmds=np.array(cmds), hit=hit)


def cached(name, fn):
    RES.mkdir(exist_ok=True)
    f = RES / f"{name}.pkl"
    if f.exists():
        d = pickle.loads(f.read_bytes())
        if d.get("version") == CACHE_VERSION:
            return d["data"]
    data = fn()
    f.write_bytes(pickle.dumps(dict(version=CACHE_VERSION, data=data)))
    return data


# ------------------------------------------------------------------ Monte Carlo in the corridor
def corridor_runs(stack, n, sensor="ideal", snr_db=60.0, seed0=0):
    out = []
    for k in range(n):
        rng = np.random.default_rng(1000 + k)
        w = corridor(rng)
        pose0 = (0.0, rng.uniform(-0.5, 0.5), np.radians(rng.uniform(-20, 20)))
        res = run(w, Layered(STACKS[stack][0]), pose0, lambda p: p[0] > 22.0 or abs(p[1]) > 3,
                  sensor=sensor, snr_db=snr_db, seed=seed0 + k)
        out.append(dict(poses=res["poses"][::5], layers=res["layers"], hit=res["hit"]))
    return out


def lateral_stats(runs, x_lo=2.0, x_hi=22.0):
    """Lateral offsets y_w (sampled every 10 cm of travel along x_w), the fraction of runs that reached the end,
    and the number of collisions."""
    ys = []
    for r in runs:
        p = r["poses"]
        xs = np.arange(x_lo, x_hi, 0.1)
        ok = (xs <= p[:, 0].max())
        if ok.any():
            mono = np.maximum.accumulate(p[:, 0])
            ys.append(np.interp(xs[ok], mono, p[:, 1]))
    ys = np.concatenate(ys) if ys else np.zeros(0)
    hits = sum(r["hit"] for r in runs)
    reached = sum((r["poses"][-1, 0] > 21.9) and not r["hit"] for r in runs)
    return ys, hits, reached


# ------------------------------------------------------------------ drawing helpers
def draw_walls(ax, world, lw=1.5):
    for (a, b) in world.walls:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=lw, solid_capstyle="butt")
    if len(world.points):
        ax.plot(world.points[:, 0], world.points[:, 1], "^", ms=3.2, color=INK, mfc=INK, mew=0, zorder=4)
    for (cx, cy, rad) in world.poles:
        ax.add_patch(Circle((cx, cy), max(rad, 0.06), color=INK, zorder=4))


def triad(ax, x, y, g, s=0.35, lw=1.4):
    ax.plot([x], [y], "o", color=INK, ms=3.5, zorder=6)
    ax.annotate("", (x + s * np.cos(g), y + s * np.sin(g)), (x, y),
                arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=lw, mutation_scale=7), zorder=6)
    ax.annotate("", (x - s * np.sin(g), y + s * np.cos(g)), (x, y),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=lw, mutation_scale=7), zorder=6)


def sensor_space_axes(ax, rmax=RMAX):
    ax.set_xlim(-90, 90)
    ax.set_ylim(0, rmax)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")")
    ax.set_ylabel(r"Range $r$ (m)")


# ------------------------------------------------------------------ Figure 1: the whole message
def fig_idea():
    n = 40
    stats = {}
    runs = {}
    for name in STACKS:
        runs[name] = cached(f"corr_ideal_{name}", lambda name=name: corridor_runs(name, n))
        stats[name] = lateral_stats(runs[name])
    w = corridor(np.random.default_rng(1000 + 3))
    fig = plt.figure(figsize=(10, 5.4))
    gs = fig.add_gridspec(4, 2, width_ratios=[2.6, 1], wspace=0.32, hspace=0.45)
    ex = 3
    for row, name in enumerate(STACKS):
        ax = fig.add_subplot(gs[row, 0])
        draw_walls(ax, w)
        p = runs[name][ex]["poses"]
        ax.plot(p[:, 0], p[:, 1], color=STACKS[name][1], lw=1.8)
        if runs[name][ex]["hit"]:
            ax.plot(p[-1, 0], p[-1, 1], "x", color=INK, ms=7, mew=1.6)
        if p[-1, 0] < 21.5:                     # the robot turned back: mark where
            k = int(np.argmax(p[:, 0]))
            ax.annotate("turns back", (p[k, 0], p[k, 1]), xytext=(p[k, 0] + 1.5, -0.55), fontsize=8, color=INK,
                        arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
        ax.set_xlim(-0.5, 22.5)
        ax.set_ylim(-1.15, 1.15)
        ax.set_yticks([-1, 0, 1])
        ax.text(22.4, 1.25, name.replace("+", " + ").replace("FLOW", "ACF"), ha="right", va="bottom", fontsize=9,
                color=STACKS[name][1] if name != "CA+OA" else "#b06f10")
        if row == 0:
            ax.set_title("a) One Corridor, Four Controllers", loc="left", fontsize=11, pad=12)
        if row == 3:
            ax.set_xlabel(r"$x_w$ (m)")
        else:
            ax.set_xticklabels([])
        ax.set_ylabel(r"$y_w$ (m)")
        ax.grid(False)
    ax = fig.add_subplot(gs[:, 1])
    bins = np.arange(-1.0, 1.0001, 0.05)
    for name in STACKS:
        ys, hits, reached = stats[name]
        h, _ = np.histogram(ys, bins, density=True)
        ax.step(h, 0.5 * (bins[1:] + bins[:-1]), where="mid", color=STACKS[name][1], lw=1.6,
                label=name.replace('+', ' + ').replace('FLOW', 'ACF'))
    ax.set_ylim(-1.0, 1.0)
    ax.set_xlabel("Density (1/m)")
    ax.set_ylabel(r"Lateral position $y_w$ (m)")
    ax.set_title("b) Distribution of the Lateral Position", loc="left", fontsize=11)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08), **LEG)
    print_lines(fig).savefig(FIG / "idea.pdf")
    plt.close(fig)
    num("nRuns", n)
    for name, key in zip(STACKS, ("A", "B", "C", "D")):
        ys, hits, reached = stats[name]
        num(f"rms{key}", 100 * np.sqrt(np.mean(ys ** 2)))
        num(f"hits{key}", hits)
        num(f"reach{key}", reached)
        num(f"spread{key}", 100 * np.percentile(np.abs(ys), 90))
    lays = np.concatenate([r["layers"] for r in runs["CA+OA+RCF+FLOW"]])
    num("flowOnIdeal", 100 * np.mean(lays == "FLOW"))
    return runs


# ------------------------------------------------------------------ Figure 2: architecture and zones
def fig_zones():
    fig = plt.figure(figsize=(10, 3.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.0], wspace=0.3)
    # a) the architecture
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("a) The Layers", loc="left", fontsize=11)
    names = [("RCF", "reactive corridor following"), ("FLOW", "flow corridor following"),
             ("OA", "obstacle avoidance"), ("CA", "collision avoidance")]
    ys = [7.6, 5.7, 3.8, 1.9]
    ax.text(0.0, 9.9, "sonar: " + r"$\tilde P(r, \theta)$", fontsize=8, va="center")
    ax.text(10.0, 9.9, "command " + r"$(v_{\mathrm{in}}, \dot\gamma_{\mathrm{in}})$", fontsize=8, va="center",
            ha="right")
    ax.plot([0.9, 0.9], [9.4, ys[-1]], color=INK, lw=1)
    ax.plot([8.9, 8.9], [9.4, 0.75], color=INK, lw=1)
    for (key, label), y in zip(names, ys):
        ax.add_patch(FancyBboxPatch((2.0, y - 0.6), 5.2, 1.2, boxstyle="round,pad=0.05", fc="white",
                                    ec=LAYER_COLOR[key], lw=1.8))
        ax.text(4.6, y, key.replace("FLOW", "ACF"), ha="center", va="center", fontsize=9, color=INK)
        ax.annotate("", (2.0, y), (0.9, y), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8,
                                                            mutation_scale=6))
        ax.annotate("", (8.6, y - 0.95), (7.2, y), arrowprops=dict(arrowstyle="-|>", color=LAYER_COLOR[key],
                                                                   lw=1.0, mutation_scale=6))
        ax.add_patch(Circle((8.9, y - 1.05), 0.32, fc="white", ec=INK, lw=0.8, zorder=4))
        ax.text(8.9, y - 1.05, "S", ha="center", va="center", fontsize=6.5, zorder=5)
    ax.annotate("", (8.9, -0.2), (8.9, 0.75), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1,
                                                              mutation_scale=7))
    ax.text(8.5, -0.15, "motors", ha="right", va="bottom", fontsize=8)
    # b) zones in the sensor frame (top view, x up, y left)
    ax = fig.add_subplot(gs[1])
    ax.set_title("b) Zones Around the Robot", loc="left", fontsize=11)
    ax.set_anchor("N")                      # title level with the titles of a and c
    th = np.linspace(-np.pi / 2, np.pi / 2, 100)
    ax.fill(np.r_[0, R_RCF * np.sin(np.linspace(np.radians(THETA_RCF), np.pi / 2, 30)), 0],
            np.r_[0, R_RCF * np.cos(np.linspace(np.radians(THETA_RCF), np.pi / 2, 30)), 0],
            color=TEAL, alpha=0.25, lw=0)
    ax.fill(np.r_[0, -R_RCF * np.sin(np.linspace(np.radians(THETA_RCF), np.pi / 2, 30)), 0],
            np.r_[0, R_RCF * np.cos(np.linspace(np.radians(THETA_RCF), np.pi / 2, 30)), 0],
            color=TEAL, alpha=0.25, lw=0)
    ax.add_patch(Rectangle((-Y_OA, 0), 2 * Y_OA, X_OA, color=AMBER, alpha=0.45, lw=0))
    ax.fill(R_CA * np.sin(th), R_CA * np.cos(th), color=GREY, alpha=0.9, lw=0)
    for yl in (0.7, 1.0, 1.3):
        for sgn in (1, -1):
            ax.plot([sgn * yl, sgn * yl], [FLOW_X[0], FLOW_X[1]], color=MAGENTA, lw=1.0, ls="--")
    ax.add_patch(Circle((0, -B_ARM), R_BODY, fc="none", ec=INK, lw=1.0))
    ax.plot([0], [0], "o", color=INK, ms=3)
    ax.annotate("", (0, 0.3), (0, 0), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.4, mutation_scale=7))
    ax.annotate("", (-0.3, 0), (0, 0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4, mutation_scale=7))
    ax.set_xlim(1.6, -1.6)
    ax.set_ylim(-0.5, 2.6)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$y$ (m)")
    ax.set_ylabel(r"$x$ (m)")
    # c) the same zones in sensor space, over an ideal energyscape of a corridor
    ax = fig.add_subplot(gs[2])
    ax.set_title(r"c) The Same Zones in $(r, \theta)$", loc="left", fontsize=11)
    w = corridor(np.random.default_rng(7), pole=False)
    P = energyscape(*echoes(w, (3.0, 0.25, np.radians(5))), sensor="ideal", raw=True)
    from scipy.ndimage import gaussian_filter
    Pd = gaussian_filter(P, (1.6, 1.0))                     # display only: smooth echoes at their own peak level
    Pd = Pd * (P.max() / Pd.max())
    ax.pcolormesh(TG, RG, 10 * np.log10(Pd + 1e-6), cmap=CMAP, vmin=-30, vmax=10, shading="nearest",
                  rasterized=True)
    for Z, col in ((Z_RCF, TEAL), (Z_OA, AMBER), (Z_CA, GREY)):
        ax.contour(TG, RG, Z, levels=[0.5], colors=[col], linewidths=1.6)
    r = np.linspace(0.1, RMAX, 200)
    for yl in (0.7, 1.0, 1.3):
        for sgn in (1, -1):
            s = sgn * yl / r
            ok = (np.abs(s) <= 1) & (r * np.sqrt(np.clip(1 - s ** 2, 0, 1)) >= FLOW_X[0]) & \
                 (r * np.sqrt(np.clip(1 - s ** 2, 0, 1)) <= FLOW_X[1])
            ax.plot(np.degrees(np.arcsin(np.clip(s, -1, 1)))[ok], r[ok], color=MAGENTA, lw=1.0, ls="--")
    sensor_space_axes(ax)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hd = [Patch(color=GREY, label="CA zone"), Patch(color=AMBER, alpha=0.6, label="OA zone (collision lane)"),
          Patch(color=TEAL, alpha=0.4, label="RCF zone (periphery)"),
          Line2D([], [], color=MAGENTA, ls="--", label=r"ACF: flow lines $y = r\sin\theta$")]
    fig.legend(handles=hd, loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.12), **LEG)
    print_lines(fig).savefig(FIG / "zones.pdf")
    plt.close(fig)
    num("rCA", 100 * R_CA)
    num("xOA", X_OA, "{:.1f}")
    num("yOA", 100 * Y_OA)
    num("thRCF", THETA_RCF)
    num("rRCF", R_RCF, "{:.0f}")
    num("flowXa", FLOW_X[0], "{:.1f}")
    num("flowXb", FLOW_X[1], "{:.1f}")
    num("bArm", 100 * B_ARM)
    num("robotW", 100 * 2 * R_BODY)
    num("vIn", V_IN, "{:.1f}")
    num("pingHz", 1 / (DT * PING_EVERY))
    num("gdotCA", GAINS["gdot_ca"], "{:.1f}")
    num("gOA", GAINS["g_oa"], "{:.1f}")
    num("gV", GAINS["g_v"], "{:.1f}")
    num("gRCF", GAINS["g_rcf"], "{:.1f}")
    num("gFLOW", GAINS["g_flow"], "{:.1f}")
    num("gdotMax", np.degrees(GDOT_MAX))
    num("eMin", E_MIN["CA"], "{:.1f}")
    num("eMinFlow", E_MIN["FLOW"], "{:.3f}")
    num("flowShare", 100 * FLOW_SHARE)
    num("flowDy", 100 * FLOW_DY)


# ------------------------------------------------------------------ Figure 4: the flow cue and its damping
def fig_flow():
    rng = np.random.default_rng(11)
    w = corridor(rng, pole=False, spacing=0.4)
    poses = [(5.0, 0.0, 0.0), (5.0, 0.4, 0.0), (5.0, 0.0, np.radians(12))]
    titles = ["a) Centered, Aligned", "b) 40 cm Left, Aligned", r"c) Centered, Turned 12" + DEG]
    cols = [MAGENTA, TEAL, GREY]
    ctrl = Layered(("FLOW",))
    fig = plt.figure(figsize=(11, 5.8))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.3, 0.8], width_ratios=[1, 1, 1, 0.32, 1.15], hspace=0.45,
                          wspace=0.42)
    Fs = []
    r = np.linspace(0.1, RMAX, 300)
    for k, pose in enumerate(poses):
        ax = fig.add_subplot(gs[0, k])
        er, et, ea = echoes(w, pose)
        lev = 20 * np.log10(ea * er ** 2 / SIGMA_REF)          # range-compensated level re the reference point
        sc = ax.scatter(np.degrees(et), er, c=lev, cmap=CMAP, vmin=-6, vmax=14, s=16, zorder=3, lw=0)
        ax.add_patch(Rectangle((90, 0), -180, RMAX, fc="none", ec="none"))
        for yl in (-1.0 - (pose[1] - 0.0), 1.0 - pose[1]):
            s = yl / r
            ok = np.abs(s) <= 1
            ax.plot(np.degrees(np.arcsin(s[ok])), r[ok], color=INK, lw=0.8, ls=":")
        sensor_space_axes(ax)
        ax.set_title(titles[k], loc="left", fontsize=11)
        Pt = energyscape(*echoes(w, pose), sensor="ideal")
        Fs.append(ctrl.flow_profile(Pt))
        if k == 2:
            cb = fig.colorbar(sc, cax=ax.inset_axes([1.05, 0.0, 0.06, 1.0]))
            cb.set_label("Echo level (dB)", fontsize=9)
    for k, F in enumerate(Fs):
        ax = fig.add_subplot(gs[1, k])
        ax.fill_between(Y_LINES[Y_LINES > 0], 0, F[Y_LINES > 0], color=cols[k], alpha=0.25, lw=0)
        ax.fill_between(Y_LINES[Y_LINES < 0], 0, F[Y_LINES < 0], color=cols[k], alpha=0.25, lw=0)
        ax.plot(Y_LINES[Y_LINES > 0], F[Y_LINES > 0], color=cols[k], lw=1.4)
        ax.plot(Y_LINES[Y_LINES < 0], F[Y_LINES < 0], color=cols[k], lw=1.4)
        (yl, fl), (yr, fr) = ctrl.flow_peaks(F)
        # mark each peak on top of its profile (flow_peaks returns F = 0 for a side without a single clear peak)
        ax.plot([yl, yr], np.interp([yl, yr], Y_LINES, F), "v", color=INK, ms=5)
        ax.set_xlim(-2.0, 2.0)
        ax.set_ylim(0, 0.1)
        ax.set_xlabel(r"Flow line $y$ (m)")
        if k == 0:
            ax.set_ylabel(r"Flow profile $F(y)$")
        ax.set_title(f"{'def'[k]}) Profile of {'abc'[k]})", loc="left", fontsize=11)
    # e) closed loop: lateral offset, simulated against the linear model
    ax = fig.add_subplot(gs[:, 4])
    xbar = flow_lookahead()
    la = xbar + B_ARM
    gcrit = 2 * V_IN / la ** 2
    res = cached("flow_gain", lambda: flow_gain_runs(gcrit))
    for (fac, p), col in zip(res, (TEAL, MAGENTA, GREY)):
        ax.plot(p[:, 0], 100 * p[:, 1], color=col, lw=1.6, label=rf"${fac:g}\, G^*$")
        g = fac * gcrit
        ax.plot(*linear_model(g, la, p[0, 1], p[:, 0]), color=col, lw=1.0, ls="--")
    ax.set_xlim(0, 14)
    ax.set_xlabel(r"$x_w$ (m)")
    ax.set_ylabel(r"Offset $y_w$ (cm)")
    ax.set_title("g) Closing the Loop", loc="left", fontsize=11)
    ax.legend(loc="upper right", ncol=1, handlelength=1.2, fontsize=9.5, frameon=True, framealpha=1,
              edgecolor="none")
    print_lines(fig).savefig(FIG / "flow.pdf")
    plt.close(fig)
    num("flowTurn", 12)
    num("xBar", xbar, "{:.2f}")
    num("lookAhead", la, "{:.2f}")
    num("gCrit", gcrit, "{:.2f}")
    for (fac, p), key in zip(res, ("Lo", "Mid", "Hi")):
        num(f"gFac{key}", fac, "{:g}")
        num(f"overshoot{key}", -100 * p[:, 1].min() if p[:, 1].min() < 0 else 0.0)
    (yl, _), (yr, _) = ctrl.flow_peaks(Fs[1])
    num("peakL", 100 * yl)
    num("peakR", -100 * yr)
    (yl, _), (yr, _) = ctrl.flow_peaks(Fs[2])
    num("peakTurnSum", -100 * (yl + yr))
    # linear model of eq:lin with the look-ahead from the axle, x_a = <x>_FLOW + b (the pose turns the robot about its
    # axle on the centerline, so the sensor is displaced by b * gamma as well); gamma in rad as in the model
    num("peakTurnPred", 100 * 2 * la * np.radians(12))


def flow_lookahead():
    """Energy-weighted mean x of the echoes inside the flow window, averaged over random corridors (centered,
    aligned): the look-ahead distance of the flow layer."""
    xs, ws = [], []
    for k in range(30):
        w = corridor(np.random.default_rng(500 + k), pole=False)
        Pt = energyscape(*echoes(w, (5.0, 0.0, 0.0)), sensor="ideal")
        m = Z_FLOW & (Pt > 0)
        xs.append(XX[m])
        ws.append(Pt[m])
    return float(np.average(np.concatenate(xs), weights=np.concatenate(ws)))


def flow_gain_runs(gcrit):
    out = []
    for fac in (0.25, 1.0, 4.0):
        gains = dict(GAINS, g_flow=fac * gcrit)
        w = corridor(np.random.default_rng(21), pole=False, spacing=0.5)
        r = run(w, Layered(("CA", "FLOW"), gains), (0.0, 0.5, 0.0), lambda p: p[0] > 14, t_max=40)
        out.append((fac, r["poses"][::5]))
    return out


def linear_model(g, la, y0, xs):
    """Offset of the linearized loop  y'' + 2 g x_a y' + 2 g v y = 0  (time derivatives), started at rest, as a
    function of the distance traveled x = v t."""
    t = xs / V_IN
    a, b = 2 * g * la, 2 * g * V_IN
    disc = a ** 2 - 4 * b
    s = np.roots([1, a, b])
    if abs(disc) < 1e-9:
        s0 = -a / 2
        y = y0 * (1 - s0 * t) * np.exp(s0 * t)
    else:
        s1, s2 = s
        c1 = y0 * s2 / (s2 - s1)
        c2 = -y0 * s1 / (s2 - s1)
        y = np.real(c1 * np.exp(s1 * t) + c2 * np.exp(s2 * t))
    return xs, 100 * y


# ------------------------------------------------------------------ Figure 5: the real sensor
def fig_ertis():
    snrs = (40.0, 25.0, 15.0)
    n = 20
    w = corridor(np.random.default_rng(7), pole=False)
    pose = (3.0, 0.25, np.radians(5))
    rng = np.random.default_rng(3)
    e = echoes(w, pose)
    P_raw = energyscape(*e, sensor="ertis", snr_db=snrs[0], rng=rng, raw=True)
    P_t = energyscape(*e, sensor="ertis", snr_db=snrs[0], rng=np.random.default_rng(3))
    from scipy.ndimage import gaussian_filter
    keep = P_t > 0
    peak = P_t.max()
    P_t = gaussian_filter(P_t, (1.6, 1.0))                    # display only: smooth echoes instead of single cells
    P_t = np.where(P_t > 1e-3 * P_t.max(), P_t * (peak / P_t.max()), 0)
    num("snrShow", snrs[0])
    stats = {}
    for name in STACKS:
        for snr in snrs:
            runs = cached(f"corr_ertis_{name}_{snr:.0f}",
                          lambda name=name, snr=snr: corridor_runs(name, n, sensor="ertis", snr_db=snr, seed0=77))
            stats[(name, snr)] = lateral_stats(runs)
    fig = plt.figure(figsize=(10, 3.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1, 1.25], wspace=0.68)
    ax = fig.add_subplot(gs[0])
    im = ax.pcolormesh(TG, RG, 10 * np.log10(P_raw + 1e-9), cmap=CMAP, vmin=-30, vmax=10, shading="nearest",
                       rasterized=True)
    sensor_space_axes(ax)
    ax.set_title("a) eRTIS Energyscape", loc="left", fontsize=11)
    cb = fig.colorbar(im, cax=ax.inset_axes([1.04, 0.0, 0.06, 1.0]))
    cb.set_label("Level (dB)", fontsize=9)
    ax = fig.add_subplot(gs[1])
    ax.pcolormesh(TG, RG, np.where(P_t > 0, 10 * np.log10(P_t + 1e-12), np.nan), cmap=CMAP, vmin=-10, vmax=30,
                  shading="nearest", rasterized=True)
    ax.set_facecolor("white")
    for Z, col in ((Z_RCF, TEAL), (Z_OA, AMBER), (Z_CA, GREY)):
        ax.contour(TG, RG, Z, levels=[0.5], colors=[col], linewidths=1.4)
    sensor_space_axes(ax)
    ax.set_title(r"b) Layer Input, $\tilde P$", loc="left", fontsize=11)
    ax.set_ylabel("")
    ax = fig.add_subplot(gs[2])
    for name in STACKS:
        rms = [100 * np.sqrt(np.mean(stats[(name, s)][0] ** 2)) for s in snrs]
        ax.plot(snrs, rms, "o-", color=STACKS[name][1], lw=1.6, ms=5, label=name.replace("+", " + ").replace("FLOW", "ACF"))
        for s, v in zip(snrs, rms):
            hits = stats[(name, s)][1]
            if hits:
                ax.annotate(f"{hits}", (s, v), xytext=(4, 4), textcoords="offset points", fontsize=7,
                            color=STACKS[name][1])
    ax.set_xlabel("SNR of the reference point (dB)")
    ax.set_ylabel(r"rms lateral position (cm)")
    ax.set_xticks(snrs)
    ax.set_ylim(0, None)
    ax.set_title("c) Lateral Error Against SNR", loc="left", fontsize=11)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12), **LEG)
    print_lines(fig).savefig(FIG / "ertis.pdf")
    plt.close(fig)
    num("nRunsE", n)
    for k, s in enumerate(snrs):
        num(f"snr{'ABC'[k]}", s)
    for name, key in zip(STACKS, ("A", "B", "C", "D")):
        for k, s in enumerate(snrs):
            ys, hits, reached = stats[(name, s)]
            num(f"rmsE{key}{'ABC'[k]}", 100 * np.sqrt(np.mean(ys ** 2)))
            num(f"hitsE{key}{'ABC'[k]}", hits)
            num(f"reachE{key}{'ABC'[k]}", reached)
    for k, s in enumerate(snrs):
        runs = cached(f"corr_ertis_CA+OA+RCF+FLOW_{s:.0f}", lambda: None)
        lays = np.concatenate([r["layers"] for r in runs])
        num(f"flowOn{'ABC'[k]}", 100 * np.mean(lays == "FLOW"))
    # the PSF widths of the eRTIS in bearing (-3 dB of the power), at 0, 45 and 80 deg
    for th0, key in ((0, "Zero"), (45, "FortyFive"), (80, "Eighty")):
        k = int(np.argmin(np.abs(TG - th0)))
        prof = PSF_ERTIS[k] ** 2
        num(f"psfW{key}", 0.5 * np.sum(prof >= 0.5 * prof.max()))
    num("sidelobe", -10 * np.log10(np.median(PSF_ERTIS[len(TG) // 2] ** 2)))
    k90 = int(np.argmin(np.abs(PSF_SRC - 90)))
    smear = PSF_ERTIS[:, k90] ** 2 / PSF_ERTIS[:, k90].max() ** 2
    num("wallSmear", TG[np.argmax(smear >= 0.5)])
    num("kappaDB", KAPPA_DB)
    num("ringDB", RING_DB)


# ------------------------------------------------------------------ Figure 7: the real robot (2016)
def read_traj(f):
    rows = [ln.strip().split(";") for ln in f.read_text().splitlines() if ln.strip()]
    xy = np.array([[float(r[0]), float(r[1]), float(r[2])] for r in rows])
    lay = np.array([r[3] for r in rows])
    t = np.array([float(r[4]) for r in rows]) * 1e-9
    return xy, lay, t


def fig_robot():
    d = np.load(HERE / "data" / "robot_2016" / "map_crop.npz")
    img, mx, my = d["img"], d["x"], d["y"]
    runs = {"full": ["trajectory_info_20160916-151607", "trajectory_info_20160916-152027"],
            "caoa": ["trajectory_info_20160916-153343", "trajectory_info_20160916-154012"]}
    names = {"CF_accflow": "FLOW", "CF": "RCF", "OA": "OA", "CA": "CA", "SD": "CMD"}
    fig, axs = plt.subplots(2, 1, figsize=(10, 4.3), gridspec_kw=dict(hspace=0.36))
    counts = {}
    rates = []
    for ax, key, title in zip(axs, ("full", "caoa"), ("a) All Four Layers", "b) CA and OA Only")):
        shade = np.where(img < 50, 0.0, np.where(img > 250, 1.0, 0.88))
        ax.imshow(shade, cmap="gray", vmin=0, vmax=1, extent=[mx[0] - 0.025, mx[-1] + 0.025, my[-1] - 0.025,
                                                               my[0] + 0.025], interpolation="nearest",
                  rasterized=True)
        cnt = {}
        for j, f in enumerate(runs[key]):
            xy, lay, t = read_traj(HERE / "data" / "robot_2016" / f)
            ok = np.isin(lay, list(names))
            rates.append(1 / np.median(np.diff(t)))
            ax.plot(xy[ok, 0], xy[ok, 1], color=INK, lw=0.6, alpha=0.5)
            for L in names:
                m = lay == L
                cnt[names[L]] = cnt.get(names[L], 0) + int(m.sum())
                if m.any():
                    ax.plot(xy[m, 0], xy[m, 1], "o", ms=2.0, color=LAYER_COLOR[names[L]], mew=0)   # print_lines scales it
        counts[key] = cnt
        ax.set_xlim(-3, 19)
        ax.set_ylim(-2.6, 1.2)
        ax.set_aspect("equal")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel(r"$y_w$ (m)")
        ax.grid(False)
    axs[1].set_xlabel(r"$x_w$ (m)")
    from matplotlib.lines import Line2D
    hd = [Line2D([], [], ls="none", marker="o", ms=5, color=LAYER_COLOR[k], label=lab)
          for k, lab in (("FLOW", "ACF"), ("RCF", "RCF"), ("OA", "OA"), ("CA", "CA"),
                         ("CMD", "no layer (command)"))]
    axs[1].legend(handles=hd, loc="upper center", ncol=5, bbox_to_anchor=(0.5, -0.33), **LEG)   # close under b
    print_lines(fig).savefig(FIG / "robot.pdf")
    plt.close(fig)
    tot = sum(counts["full"].values())
    num("realFlow", 100 * counts["full"].get("FLOW", 0) / tot)
    num("realRcf", 100 * counts["full"].get("RCF", 0) / tot)
    num("realOaFull", 100 * counts["full"].get("OA", 0) / tot)
    tot2 = sum(counts["caoa"].values())
    num("realOa", 100 * counts["caoa"].get("OA", 0) / tot2)
    num("realCa", 100 * counts["caoa"].get("CA", 0) / tot2)
    num("realCmd", 100 * counts["caoa"].get("CMD", 0) / tot2)
    num("realHz", np.median(rates), "{:.0f}")


def write_numbers():
    """Write figures/numbers.tex, keeping the numbers of figures that were not remade in this run."""
    old = {}
    f = FIG / "numbers.tex"
    if f.exists():
        for ln in f.read_text().splitlines():
            if ln.startswith(r"\newcommand{" + "\\"):
                k = ln[len(r"\newcommand{") + 1:].split("}")[0]
                old[k] = ln.split("}{", 1)[1][:-1]
    old.update(NUM)
    lines = ["% written by code/make_figures.py, do not edit"]
    for k, v in old.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (FIG / "numbers.tex").write_text("\n".join(lines) + "\n")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    which = sys.argv[1:] or ["idea", "zones", "flow", "ertis", "robot"]
    for name in which:
        globals()[f"fig_{name}"]()
    write_numbers()


if __name__ == "__main__":
    main()
