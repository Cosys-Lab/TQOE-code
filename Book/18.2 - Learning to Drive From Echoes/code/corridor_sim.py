"""The simulated corridor world and the layered controller of book note 14.3, copied unchanged from
`Book/14.3 - Subsumption/code/make_figures.py` (lines 22 to 427, 2026-11-19) so that 20.2 compares its learned
policies with the hand-built layers in exactly the same world. Only this docstring and the cache folder differ.

See the docstring of 14.3 for the model: a 2D world of walls, wall points and poles, a unicycle robot with a sonar
15 cm ahead of the axle, the energyscape P(r, theta) of an ideal sensor or of the eRTIS (broadband bearing PSF,
noise, CFAR and same-range thresholds), and the four layers CA, OA, RCF and FLOW.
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
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply  # noqa: E402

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
    ax.set_xlim(90, -90)
    ax.set_ylim(0, rmax)
    ax.set_xticks([90, 45, 0, -45, -90])
    ax.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")")
    ax.set_ylabel(r"Range $r$ (m)")

