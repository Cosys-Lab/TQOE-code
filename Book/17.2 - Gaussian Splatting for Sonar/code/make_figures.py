"""Figures and numbers for book note 19.2, "Gaussian Splatting for Sonar". Writes figures/*.pdf and figures/numbers.tex.

Built up from simple to complex (pebm-notes skill, section 1):
  1. the whole message (idea.pdf): a 2D toy scene (a wall, a tilted plate, two poles) seen by a ULA of 16 microphones
     with the 20 to 80 kHz call, from 20 training poses. A cloud of 2D Gaussians is fitted to the simulated
     energyscapes by gradient descent and predicts the energyscape from poses on a line it never visited,
  2. one Gaussian rendered into an energyscape (splat.pdf): the point-like splat of round and flat Gaussians, and
     the mirror echo of a flat Gaussian at the foot of the perpendicular, against a lobe attached to its center,
  3. the fit (fit.pdf): initialization from echoes carried into the world, the loss over the iterations, and the
     archetypes that emerge (flat Gaussians are mirrors, round ones points),
  4. what does not carry over (coherent.pdf): two echoes in one range cell add coherently, a splat adds powers,
     and the multipath ghost behind the wall,
  5. the real eRTIS (ertis.pdf): its broadband PSF on the LAEAP disc in two directions (a PSF that changes with the
     direction), and the results of the lab's multimodal splatting project (2026 - Multimodal GS), replotted from
     data/mmgs_results.json.

Notation as in the skill pebm-notes and in 10.1: N microphones of a ULA along y at p_y(i), direction cosine
u_y = sin(theta), delays tau_i(psi) = psi_y(i) / c, broadband delay-and-sum in the frequency domain, energyscape
P(r, psi) as the power mean of the envelope in range cells. Poses x_t = [x_w, y_w, gamma] (15.1, 15.6), here the pose
of the sensor itself. A Gaussian g has position p_g, normal angle vartheta_g, standard deviations sigma_perp (along
its normal, the thickness) and sigma_par (along its surface), and two reflectivities, a_p (point-like, amplitude
a_p / r^2, an echo length as in 3.1) and a_s (mirror, amplitude a_s / (2 r) at the foot of the perpendicular).

There is no autodiff on the CPU Python used here, so the gradient is computed by finite differences, one parameter
at a time for all Gaussians at once (each Gaussian adds its own energy, so perturbing one parameter of every Gaussian
in the same render still gives every Gaussian's own derivative). The fits are cached in results/fits.npz, delete it
to refit (about two minutes).
"""
import json
import sys
import time
from pathlib import Path

import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from matplotlib.patches import Ellipse
from scipy.special import erf, erfc

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from laeap import graticule, laeap_grid, laeap_xy  # noqa: E402
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply  # noqa: E402

FIG = HERE / "figures"
RES = HERE / "results"
INK = "#252D32"
DEG = r"$^\circ$"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)
# (Jan, 17.2 v2): labels inside a panel sit on a small white box, clean over grid lines, dots and images
BOX = dict(bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.9))

C = 343.0
FS = 450e3
F_HI, F_LO, T_CALL = 80e3, 20e3, 2.5e-3
F0 = 40e3
N_ULA = 16
D_ULA = C / F0 / 2
PY = (np.arange(N_ULA) - (N_ULA - 1) / 2) * D_ULA           # p_y(i), m
NFFT = 1 << 14
rng = np.random.default_rng(192)

# energyscape grid: range cells and directions (uniform in u_y = sin(theta))
R_LO, R_HI, DR = 0.30, 3.30, 0.025
R_EDGES = np.arange(R_LO, R_HI + 1e-9, DR)
R_C = 0.5 * (R_EDGES[1:] + R_EDGES[:-1])
U = np.linspace(-0.94, 0.94, 49)
DU = U[1] - U[0]
TH = np.degrees(np.arcsin(U))
TH_EDGES = np.degrees(np.arcsin(np.r_[U[0] - DU / 2, U + DU / 2]))
SIG_R = 0.004                                    # range spread of the matched-filtered pulse, m
SIG_U = 0.5 * DU                                 # smoothing on the direction grid
FLOOR_DB = -50.0                                 # floor of the dB loss, re the reference level
DYN = 45                                         # dynamic range of the energyscape plots

# ------------------------------------------------------------------ the scene (world frame, m)
WALL = ((-0.5, 1.0), (4.5, 1.0))                 # long smooth wall on the left
PLATE_C = np.array([3.75, -0.55])
_n = np.array([-1.3, 0.55]) / np.hypot(1.3, 0.55)
PLATE_N = _n
PLATE_E = np.array([-_n[1], _n[0]])
PLATE_L = 0.6
PLATE = (tuple(PLATE_C - PLATE_E * PLATE_L / 2), tuple(PLATE_C + PLATE_E * PLATE_L / 2))
POLES = [np.array([1.55, -0.65]), np.array([2.95, 0.55])]   # the second one close to the wall (multipath)
SIGP_POLE = 0.06                                 # echo length of a pole, m (3.1)
SIGP_EDGE = 0.008                                # echo length of the edges of the plate, m
SENSOR_YAW = np.radians(30.0)                    # the sensor looks 30 deg to the left of the driving direction
TRAIN = [np.array([x, 0.0, SENSOR_YAW]) for x in np.linspace(0.0, 2.85, 20)]
TEST = [np.array([x, 0.30, SENSOR_YAW]) for x in np.linspace(0.30, 2.55, 6)]   # a line it never drove on
SHOW_TEST = 3


# ------------------------------------------------------------------ the call and the band
def call():
    n = int(round(T_CALL * FS))
    t = np.arange(n) / FS
    a, b = 1 / F_HI, (1 / F_LO - 1 / F_HI) / T_CALL
    x = np.sin(2 * np.pi / b * np.log1p(b * t / a))
    rn = int(0.05 * n)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(rn) / rn)
    x[:rn] *= ramp
    x[-rn:] *= ramp[::-1]
    return x


F_ALL = np.fft.fftfreq(NFFT, 1 / FS)
BAND = np.where((F_ALL >= 18e3) & (F_ALL <= 82e3))[0]
FB = F_ALL[BAND]
SB2 = np.abs(np.fft.fft(call(), NFFT)[BAND]) ** 2           # |S_b|^2: the matched-filtered call spectrum


def rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def mirror(p, seg):
    """Image of point p in the line through seg, the foot point, and the position of the foot along the segment."""
    a, b = np.array(seg[0]), np.array(seg[1])
    e = (b - a) / np.linalg.norm(b - a)
    n = np.array([-e[1], e[0]])
    d = (p - a) @ n
    foot = p - d * n
    x = (foot - 0.5 * (a + b)) @ e
    return p - 2 * d * n, foot, x, np.linalg.norm(b - a)


def window(x, L, r, f=50e3):
    """Soft edge of a mirror: the foot point must lie on it, within a Fresnel half-width sqrt(lambda r / 2)."""
    xf = np.sqrt(C / f * r / 2)
    return 0.5 * erfc((np.abs(x) - L / 2) / xf)


def hit(s, img, seg):
    """Does the line from s to the image point img cross the segment (a valid one-bounce path)?"""
    a, b = np.array(seg[0]), np.array(seg[1])
    e = (b - a) / np.linalg.norm(b - a)
    n = np.array([-e[1], e[0]])
    ds, di = (s - a) @ n, (img - a) @ n
    if ds * di >= 0:
        return False, 0.0
    q = s + (img - s) * ds / (ds - di)
    x = (q - 0.5 * (a + b)) @ e
    return True, x


def echoes(pose, multipath=True):
    """All echoes for a sensor pose: (virtual source, extra path, amplitude). The round trip to microphone i is
    |virtual - m_i| + extra. Amplitudes relative to the call at 1 m: sigma_p / r^2 for a point, 1 / (2 r) for a
    mirror (3.1). Occlusion is not modeled."""
    s = pose[:2]
    out = []
    for seg in (WALL, PLATE):
        img, foot, x, L = mirror(s, seg)
        r = np.linalg.norm(foot - s)
        w = window(x, L, r)
        if w > 1e-4:
            out.append((img, 0.0, w / (2 * r), foot))
    for q in [np.array(PLATE[0]), np.array(PLATE[1])]:
        r = np.linalg.norm(q - s)
        out.append((q, r, SIGP_EDGE / r ** 2, q))
    for k, P in enumerate(POLES):
        r = np.linalg.norm(P - s)
        out.append((P, r, SIGP_POLE / r ** 2, P))
        if multipath and k == 1:
            Pi, _, _, L = mirror(P, WALL)
            ok, x = hit(s, Pi, WALL)
            if ok:
                ri = np.linalg.norm(Pi - s)
                out.append((Pi, ri, SIGP_POLE / ri ** 2 * window(x, L, ri), Pi))           # pole seen in the wall
                out.append((Pi, r, SIGP_POLE / (r * ri) * window(x, L, ri), P))          # out direct, back via wall
                out.append((P, ri, SIGP_POLE / (r * ri) * window(x, L, ri), Pi))          # out via wall, back direct
    return out


def baffle(pose, v):
    """Directivity of the emitter or of a microphone on its baffle, (1 + cos theta) / 2 in amplitude, theta from the
    sensor's x-axis. It silences what lies behind the array, which a ULA could not tell from the front."""
    d = v - pose[:2]
    return 0.5 + 0.5 * (d @ np.array([np.cos(pose[2]), np.sin(pose[2])])) / np.linalg.norm(d)


def mic_world(pose):
    return pose[:2][None] + (rot(pose[2]) @ np.stack([np.zeros(N_ULA), PY]))[:, :].T


def energyscape(pose, echo_list=None, noise=3e-4):
    """Measured energyscape: exact round trips to every microphone, matched filter, broadband delay-and-sum in the
    frequency domain for every direction of U, envelope, power mean in the range cells. [R, M], linear."""
    if echo_list is None:
        echo_list = echoes(pose)
    m = mic_world(pose)
    X = np.zeros((N_ULA, len(FB)), complex)
    for v, extra, amp, vout in echo_list:
        path = np.linalg.norm(m - v[None], axis=1) + extra
        amp = amp * baffle(pose, v) * baffle(pose, vout)
        X += amp * SB2[None] * np.exp(-2j * np.pi * FB[None] * path[:, None] / C)
    if noise:
        X += noise * SB2.max() * (rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape))
    tau = U[:, None] * PY[None] / C                                  # tau_i(psi) [M, N]
    Y = np.einsum("mnf,nf->mf", np.exp(-2j * np.pi * FB[None, None] * tau[..., None]), X) / N_ULA
    spec = np.zeros((len(U), NFFT), complex)
    spec[:, BAND] = 2 * Y
    env = np.abs(np.fft.ifft(spec, axis=1)) ** 2                     # [M, NFFT]
    r = C * np.arange(NFFT) / FS / 2
    idx = np.digitize(r, R_EDGES) - 1
    ok = (idx >= 0) & (idx < len(R_C))
    P = np.zeros((len(R_C), len(U)))
    np.add.at(P, idx[ok], env[:, ok].T)
    cnt = np.bincount(idx[ok], minlength=len(R_C))
    return P / cnt[:, None]


def psf_kernel():
    """Broadband angular PSF of the ULA in u_y, B^2(u - u'), shift-invariant: [M, M], peak 1."""
    du = U[:, None] - U[None]
    w = SB2 ** 2 / np.sum(SB2 ** 2)
    K = np.zeros_like(du)
    for f, wt in zip(FB[::4], w[::4] * 4):
        K += wt * np.abs(np.exp(2j * np.pi * f / C * du[..., None] * PY[None, None]).mean(-1)) ** 2
    return K / K.max()


# ------------------------------------------------------------------ the splat renderer
NPAR = 7      # px, py, vartheta, log sigma_perp, log sigma_par, log a_p, log a_s
LS_MIN, LS_MAX = np.log(0.004), np.log(0.4)
NW_P, NW_M = 32, 8                               # range windows (cells) of a point-like and of a mirror splat
NR = len(R_C)


def splat(th, poses, mirror_mode=True, kcal=1.0, k0=None):
    """Energy of every Gaussian in a window of range cells, in every direction, before the angular PSF.
    Point-like: the Gaussian projected into (r, u_y) with its Jacobian, energy kcal a_p^2 / r^4.
    Mirror: a point at the foot of the perpendicular, energy kcal (a_s w / (2 r))^2, w the Gaussian's own weight at
    the foot point. Returns {"p": (V [G, T, NW_P, M], k0 [G, T]), "m": (...)}, pass k0 to reuse the windows."""
    G, T = len(th), len(poses)
    px, py, vt, lsn, lsp, lap, las = th.T
    sn, sp = np.exp(lsn), np.exp(lsp)
    pg = np.stack([px, py], -1)
    n = np.stack([np.cos(vt), np.sin(vt)], -1)                  # normal (shortest axis), [G, 2]
    e = np.stack([-np.sin(vt), np.cos(vt)], -1)
    Sig = ((sn ** 2)[:, None, None] * n[:, :, None] * n[:, None, :]
           + (sp ** 2)[:, None, None] * e[:, :, None] * e[:, None, :])
    Vp = np.zeros((G, T, NW_P, len(U)))
    Vm = np.zeros((G, T, NW_M, len(U)))
    kp = np.zeros((G, T), int) if k0 is None else k0["p"]
    km = np.zeros((G, T), int) if k0 is None else k0["m"]
    for t, pose in enumerate(poses):
        s, gam = pose[:2], pose[2]
        Rm = rot(-gam)
        q = (pg - s[None]) @ Rm.T                                       # sensor frame, [G, 2]
        r = np.hypot(q[:, 0], q[:, 1])
        u = q[:, 1] / r
        Ss = Rm[None] @ Sig @ Rm.T[None]
        J = np.zeros((G, 2, 2))
        J[:, 0, 0], J[:, 0, 1] = q[:, 0] / r, q[:, 1] / r
        J[:, 1, 0], J[:, 1, 1] = -q[:, 0] * q[:, 1] / r ** 3, q[:, 0] ** 2 / r ** 3
        Cv = J @ Ss @ J.transpose(0, 2, 1)
        Cv[:, 0, 0] += SIG_R ** 2
        Cv[:, 1, 1] += SIG_U ** 2
        Ep = kcal * np.exp(2 * lap) / r ** 4 * (0.5 + 0.5 * q[:, 0] / r) ** 4
        if k0 is None:
            kp[:, t] = np.clip(np.floor((r - R_LO) / DR).astype(int) - NW_P // 2, 0, NR - NW_P)
        Vp[:, t] = _gauss_cells(r, u, Cv, Ep, kp[:, t], NW_P)
        if mirror_mode:
            d = np.sum((s[None] - pg) * n, 1)                           # (s - p_g) . n
            foot = s[None] - d[:, None] * n
            x = np.sum((foot - pg) * e, 1)
            w = np.exp(-0.5 * x ** 2 / sp ** 2)
            rs = np.maximum(np.abs(d), 0.05)
            dq = (-np.sign(d)[:, None] * n) @ Rm.T                      # direction to the foot point, sensor frame
            Cm = np.zeros((G, 2, 2))
            Cm[:, 0, 0] = SIG_R ** 2 + sn ** 2
            Cm[:, 1, 1] = SIG_U ** 2
            Es = kcal * (np.exp(las) * w / (2 * rs)) ** 2 * (0.5 + 0.5 * dq[:, 0]) ** 4
            if k0 is None:
                km[:, t] = np.clip(np.floor((rs - R_LO) / DR).astype(int) - NW_M // 2, 0, NR - NW_M)
            Vm[:, t] = _gauss_cells(rs, dq[:, 1], Cm, Es, km[:, t], NW_M)
    return {"p": (Vp, kp), "m": (Vm, km)}


def _gauss_cells(r0, u0, Cv, E, k0, nw):
    """Mass of 2D Gaussians N((r, u); (r0, u0), Cv) times E in nw range cells from k0 on: exact in range (erf of the
    conditional), sampled in u. [G, nw, M]"""
    cuu = Cv[:, 1, 1][:, None]
    cru = Cv[:, 0, 1][:, None]
    crr = Cv[:, 0, 0][:, None]
    du = U[None] - u0[:, None]                                         # [G, M]
    pu = np.exp(-0.5 * du ** 2 / cuu) / np.sqrt(2 * np.pi * cuu) * DU
    mu = r0[:, None] + cru / cuu * du                                  # conditional mean in range, [G, M]
    sc = np.sqrt(np.maximum(crr - cru ** 2 / cuu, 1e-10))
    edges = R_EDGES[k0[:, None] + np.arange(nw + 1)[None]]             # [G, nw + 1]
    z = (edges[:, :, None] - mu[:, None, :]) / (np.sqrt(2) * sc[:, None, :])
    ez = erf(z)
    return E[:, None, None] * 0.5 * (ez[:, 1:] - ez[:, :-1]) * pu[:, None, :]


def _idx(k0, nw):
    G, T = k0.shape
    tt = np.broadcast_to(np.arange(T)[None, :, None], (G, T, nw))
    kk = k0[:, :, None] + np.arange(nw)[None, None]
    return tt, kk


def dense(S, T, which=("p", "m")):
    """Sum of all Gaussians' windows into full energyscapes [T, R, M], before the PSF."""
    out = np.zeros((T, NR, len(U)))
    for key in which:
        V, k0 = S[key]
        tt, kk = _idx(k0, V.shape[2])
        np.add.at(out, (tt.ravel(), kk.ravel()), V.reshape(-1, len(U)))
    return out


def render(th, poses, K, kcal, mirror_mode=True, which=("p", "m")):
    S = splat(th, poses, mirror_mode, kcal)
    return np.einsum("trm,km->trk", dense(S, len(poses), which), K)


def per_gauss(S, which=("p", "m")):
    """Total and peak energy of every Gaussian over all poses (before the PSF)."""
    tot = sum(S[k][0].sum(axis=(1, 2, 3)) for k in which)
    pk = np.max([S[k][0].max(axis=(1, 2, 3)) for k in which], 0)
    return tot, pk


def db(P, ref):
    return 10 * np.log10(P / ref + 10 ** (FLOOR_DB / 10))


# ------------------------------------------------------------------ fitting
LR = np.array([0.008, 0.008, 0.03, 0.04, 0.04, 0.05, 0.05])
HSTEP = 1e-5
BATCH = 5


def loss_grad(th, poses, meas_db, K, kcal, ref, mirror_mode=True):
    T = len(poses)
    S = splat(th, poses, mirror_mode, kcal)
    E = np.einsum("trm,km->trk", dense(S, T), K)
    res = db(E, ref) - meas_db
    L = np.mean(res ** 2)
    dLdE = 2 * res / res.size * 10 / np.log(10) / (E + ref * 10 ** (FLOOR_DB / 10))
    D = np.einsum("trk,km->trm", dLdE, K)                              # back through the PSF (K is symmetric)
    Dw = {k: D[_idx(S[k][1], S[k][0].shape[2])] for k in ("p", "m")}
    k0 = {k: S[k][1] for k in ("p", "m")}
    g = np.zeros_like(th)
    for j in range(NPAR):
        if j == 6 and not mirror_mode:
            continue
        tp = th.copy()
        tp[:, j] += HSTEP
        Sp = splat(tp, poses, mirror_mode, kcal, k0)
        for k in ("p", "m"):
            g[:, j] += np.einsum("gtrm,gtrm->g", Sp[k][0] - S[k][0], Dw[k]) / HSTEP
    return L, g


def init_from_echoes(meas, poses, ref, cell=0.25, thr_db=-30):
    """Echoes carried into the world: local maxima of every training energyscape above thr_db, at their range and
    azimuth, placed with the pose (15.1), merged on a grid of cell x cell m. One Gaussian per occupied cell, round,
    5 cm, its normal towards the sensors that saw it."""
    pts, src = [], []
    for P, pose in zip(meas, poses):
        L = 10 * np.log10(P / ref + 1e-12)
        for k in range(1, len(R_C) - 1):
            for m in range(1, len(U) - 1):
                v = L[k, m]
                if v > thr_db and v > L[k].max() - 10 and v >= L[k - 1:k + 2, m - 1:m + 2].max():
                    th = np.arcsin(U[m]) + pose[2]
                    pts.append(pose[:2] + R_C[k] * np.array([np.cos(th), np.sin(th)]))
                    src.append(pose[:2])
    pts, src = np.array(pts), np.array(src)
    key = np.floor(pts / cell).astype(int)
    th0 = []
    for kk in np.unique(key, axis=0):
        sel = np.all(key == kk, 1)
        p = pts[sel].mean(0)
        dv = (src[sel] - p).mean(0)
        th0.append([p[0], p[1], np.arctan2(dv[1], dv[0]), np.log(0.05), np.log(0.05), np.log(0.02), np.log(0.1)])
    return np.array(th0), pts


def adam(th, poses, meas_db, K, kcal, ref, iters, mirror_mode=True, test=None, prune_at=(200, 400)):
    m1, m2 = np.zeros_like(th), np.zeros_like(th)
    b1, b2 = 0.9, 0.999
    hist, hist_t = [], []
    T = len(poses)
    for it in range(1, iters + 1):
        sel = rng.choice(T, BATCH, replace=False)
        L, g = loss_grad(th, [poses[i] for i in sel], meas_db[sel], K, kcal, ref, mirror_mode)
        hist.append(L)
        if test is not None and (it % 10 == 1 or it == iters):
            Et = render(th, test[0], K, kcal, mirror_mode)
            hist_t.append((it, np.mean((db(Et, ref) - test[1]) ** 2)))
        m1 = b1 * m1 + (1 - b1) * g
        m2 = b2 * m2 + (1 - b2) * g ** 2
        step = LR[None] * (m1 / (1 - b1 ** it)) / (np.sqrt(m2 / (1 - b2 ** it)) + 1e-12)
        th = th - step
        th[:, 3:5] = np.clip(th[:, 3:5], LS_MIN, LS_MAX)
        th[:, 5:7] = np.clip(th[:, 5:7], np.log(1e-4), np.log(3.0))
        sw = th[:, 3] > th[:, 4]                                       # keep sigma_perp the short axis
        if np.any(sw):
            th[sw, 3], th[sw, 4] = th[sw, 4].copy(), th[sw, 3].copy()
            th[sw, 2] += np.pi / 2
            m1[sw], m2[sw] = 0, 0
        if it in prune_at:                                             # prune Gaussians that carry no energy
            _, pk = per_gauss(splat(th, poses, mirror_mode, kcal))
            keep = pk > 10 ** (-45 / 10) * ref
            th, m1, m2 = th[keep], m1[keep], m2[keep]
    E = render(th, poses, K, kcal, mirror_mode)                       # the full training loss at the end
    hist.append(np.mean((db(E, ref) - meas_db) ** 2))
    return th, np.array(hist), np.array(hist_t)



def metrics(E, Mdb, ref):
    """rms dB error over the cells where measured or rendered is above -35 dB, and the mean range error of the
    strongest echo over the directions with a measured echo within 20 dB of the image maximum."""
    Edb = db(E, ref)
    sel = (Edb > -35) | (Mdb > -35)
    rms = np.sqrt(np.mean((Edb - Mdb)[sel] ** 2))
    errs = []
    for P1, P2 in zip(Mdb, Edb):
        mx = P1.max()
        for m in range(len(U)):
            if P1[:, m].max() > mx - 20:
                errs.append(abs(R_C[np.argmax(P1[:, m])] - R_C[np.argmax(P2[:, m])]))
    return rms, float(np.mean(errs))


# ------------------------------------------------------------------ drawing helpers
def triad(ax, x0, y0, yaw, L=0.22, lw=1.4, head=10):
    """Sensor in a world top view (x_w up the page, y_w to the left): dot, x magenta, y teal."""
    def w2p(p):
        return p[1], p[0]
    o = np.array([x0, y0])
    ex = o + L * np.array([np.cos(yaw), np.sin(yaw)])
    ey = o + L * np.array([-np.sin(yaw), np.cos(yaw)])
    ax.annotate("", xy=w2p(ex), xytext=w2p(o), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=lw, mutation_scale=head))
    ax.annotate("", xy=w2p(ey), xytext=w2p(o), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=lw, mutation_scale=head))
    ax.plot(*w2p(o), "o", color=INK, ms=3.5, zorder=8)


def draw_scene(ax, lw=2.0, ghost=True):
    for seg in (WALL, PLATE):
        a, b = np.array(seg)
        ax.plot([a[1], b[1]], [a[0], b[0]], color=INK, lw=lw, solid_capstyle="butt")
    for P in POLES:
        ax.plot(P[1], P[0], "^", color=INK, ms=6, zorder=6)
    if ghost:
        Pi = mirror(POLES[1], WALL)[0]
        ax.plot(Pi[1], Pi[0], "^", mfc="none", mec=INK, ms=6, zorder=6)


def draw_gauss(ax, th, ref_e, color=MAGENTA, kcal=1.0, normals=True, lw=1.1, min_db=-40):
    """2 sigma ellipses in the top view, normal tick for Gaussians whose mirror echo dominates."""
    for g in th:
        px, py, vt, lsn, lsp, lap, las = g
        if max(2 * lap, 2 * las) < np.log(10 ** (min_db / 10)):
            continue
        ang = 90 - np.degrees(vt)                                      # the normal axis in plot coords (y, x)
        ell = Ellipse((py, px), 4 * np.exp(lsn), 4 * np.exp(lsp), angle=ang, fc=color, ec=color, alpha=0.25, lw=0)
        ax.add_patch(ell)
        ax.add_patch(Ellipse((py, px), 4 * np.exp(lsn), 4 * np.exp(lsp), angle=ang, fc="none", ec=color, lw=lw))
        ax.plot(py, px, ".", color=color, ms=3)
        if normals and (las - np.log(2)) > lap + np.log(ref_e):
            n = np.array([np.cos(vt), np.sin(vt)])
            ax.plot([py, py + 0.18 * n[1]], [px, px + 0.18 * n[0]], color=color, lw=1.0)


def top_axes(ax, xlim=(1.75, -1.1), ylim=(-0.25, 4.2), fill=True):
    ax.set_aspect("equal", adjustable="datalim" if fill else "box")   # fill the cell: titles level with the neighbours
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(r"$y_w$ (m)", fontsize=9)
    ax.set_ylabel(r"$x_w$ (m)", fontsize=9)
    ax.tick_params(labelsize=8)


def escape(ax, Pdb, title, cb=False, fig=None):
    im = ax.pcolormesh(TH_EDGES, R_EDGES, np.clip(Pdb, -DYN, 0), cmap=CMAP, vmin=-DYN, vmax=0, shading="flat",
                       rasterized=True)
    ax.set_xlim(TH_EDGES[0], TH_EDGES[-1])
    ax.set_ylim(R_LO, 2.4)
    ax.set_xticks([-60, -30, 0, 30, 60])
    ax.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_title(title, loc="left", fontsize=9.5)
    ax.grid(False)
    return im


# ------------------------------------------------------------------ the data and the fits
def build_data():
    K = psf_kernel()
    meas = [energyscape(p) for p in TRAIN]
    meas_t = [energyscape(p) for p in TEST]
    ref = max(P.max() for P in meas)
    # calibration: one point of amplitude 1 at 1.5 m straight ahead, measured against splatted
    pose0 = np.array([0.0, 0.0, 0.0])
    Pm = energyscape(pose0, [(np.array([1.5, 0.0]), 1.5, 1 / 1.5 ** 2, np.array([1.5, 0.0]))], noise=0)
    th1 = np.array([[1.5, 0.0, np.pi, np.log(0.004), np.log(0.004), 0.0, np.log(1e-8)]])
    Ps = render(th1, [pose0], K, 1.0, mirror_mode=False)[0]
    kcal = Pm.sum() / Ps.sum()
    return K, np.array(meas), np.array(meas_t), ref, kcal


def run_fits(K, meas, meas_t, ref, kcal, iters=600):
    cache = RES / "fits.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    RES.mkdir(exist_ok=True)
    mdb, mdb_t = db(meas, ref), db(meas_t, ref)
    th0, pts = init_from_echoes(meas, TRAIN, ref)
    t0 = time.time()
    thF, hF, htF = adam(th0.copy(), TRAIN, mdb, K, kcal, ref, iters, True, (TEST, mdb_t))
    t1 = time.time()
    th0p = th0.copy()
    th0p[:, 6] = np.log(1e-4)
    thP, hP, htP = adam(th0p, TRAIN, mdb, K, kcal, ref, iters, False, (TEST, mdb_t))
    out = dict(th0=th0, pts=pts, thF=thF, hF=hF, htF=htF, thP=thP, hP=hP, htP=htP,
               tfit=np.array(t1 - t0), iters=np.array(iters))
    np.savez(cache, **out)
    return out


# ------------------------------------------------------------------ figure 1: the whole message
def fig_idea(D, fits):
    K, meas, meas_t, ref, kcal = D
    thF, thP = fits["thF"], fits["thP"]
    pose = TEST[SHOW_TEST]
    Mdb = db(meas_t[SHOW_TEST], ref)
    Fdb = db(render(thF, [pose], K, kcal)[0], ref)
    Pdb = db(render(thP, [pose], K, kcal, False)[0], ref)
    near = int(np.argmin([np.linalg.norm(p[:2] - pose[:2]) for p in TRAIN]))
    Ndb = db(meas[near], ref)
    # (Jan, 17.2 v1): the scene alone in a), with the new pose drawn large, the fitted Gaussians in b)
    fig = plt.figure(figsize=(7.2, 3.9))
    gs = fig.add_gridspec(2, 6, width_ratios=[1.3, 1.3, 0.12, 1, 1, 0.05], height_ratios=[1, 1], wspace=0.2,
                          hspace=0.42)
    tp, te = np.array(TRAIN), np.array(TEST)
    ax = fig.add_subplot(gs[:, 0])
    draw_scene(ax, ghost=False)
    ax.plot(tp[:, 1], tp[:, 0], ".", color=GREY, ms=3)
    ax.plot(te[:, 1], te[:, 0], "x", color=GREY, ms=4, mew=0.9)
    triad(ax, *pose, L=0.5, lw=1.6, head=12)
    ax.annotate("new pose", (pose[1], pose[0]), xytext=(pose[1] - 0.55, pose[0] + 0.9), fontsize=7.5,
                ha="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=INK, shrinkB=4), **BOX)
    ax.text(0.0, -0.2, "path", fontsize=7.5, color=GREY, ha="center", va="top", **BOX)
    top_axes(ax, (1.5, -0.9), (-0.4, 4.6), fill=False)
    ax.set_title("a) Scene and Poses", loc="left", fontsize=9.5)
    ax = fig.add_subplot(gs[:, 1])
    draw_scene(ax, lw=1.2)
    draw_gauss(ax, thF, 1.0)
    Pi = mirror(POLES[1], WALL)[0]
    ax.annotate("ghost", (Pi[1], Pi[0]), xytext=(Pi[1] - 0.1, Pi[0] + 0.55), fontsize=7, ha="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color=INK), **BOX)
    top_axes(ax, (1.5, -0.9), (-0.4, 4.6), fill=False)
    ax.set_ylabel("")
    ax.set_yticklabels([])
    ax.set_title("b) Fitted Gaussians", loc="left", fontsize=9.5)
    panels = [(Mdb, "c) Measured"), (Fdb, "d) Gaussian Splats"), (Pdb, "e) Point Splats"),
              (Ndb, "f) Nearest Pose")]
    pos = [gs[0, 3], gs[0, 4], gs[1, 3], gs[1, 4]]
    rw = R_C[np.argmax(Mdb.max(1))]                        # range of the strongest measured echo, the wall
    for k, ((P, ttl), g) in enumerate(zip(panels, pos)):
        a = fig.add_subplot(g)
        im = escape(a, P, ttl)
        a.set_xticks([-60, 0, 60])
        if k % 2 == 0:
            a.set_ylabel(r"Range $r$ (m)", fontsize=9)
        else:
            a.set_yticklabels([])
        if k < 2:
            a.set_xlabel("")
        if k == 2:                                         # what the point splats get wrong: the wall echo
            a.axhline(rw, color="w", lw=1.0, ls="--")
            a.text(-66, rw + 0.07, "wall, measured", color=INK, fontsize=7, va="bottom", **BOX)
            kp, mp = np.unravel_index(np.argmax(Pdb), Pdb.shape)
            a.add_patch(Ellipse((np.degrees(np.arcsin(U[mp])), R_C[kp]), 34, 0.32, fc="none", ec="w", lw=1.0,
                                ls="-"))
            a.text(np.degrees(np.arcsin(U[mp])) - 16, R_C[kp] + 0.3, "wrong range", color=INK, fontsize=7,
                   ha="center", va="bottom", **BOX)
    cax = fig.add_subplot(gs[:, 5])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.set_title("dB", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(FIG / "idea.pdf")
    plt.close(fig)
    mF = metrics(render(thF, TEST, K, kcal), db(meas_t, ref), ref)
    mP = metrics(render(thP, TEST, K, kcal, False), db(meas_t, ref), ref)
    nearest = np.array([meas[int(np.argmin([np.linalg.norm(p[:2] - q[:2]) for p in TRAIN]))] for q in TEST])
    mN = metrics(nearest, db(meas_t, ref), ref)
    return mF, mP, mN


# ------------------------------------------------------------------ figure 2: one Gaussian, rendered
def fig_splat(K, kcal, ref):
    pose = np.array([0.0, 0.0, 0.0])
    G3 = np.array([
        [1.4, 0.45, 0.0, np.log(0.02), np.log(0.02), np.log(0.08), np.log(1e-4)],     # small and round: a point
        [1.0, 0.0, np.pi, np.log(0.01), np.log(0.15), np.log(0.03), np.log(1e-4)],    # flat, broadside
        [1.8, -0.4, np.radians(60), np.log(0.01), np.log(0.15), np.log(0.03), np.log(1e-4)],  # flat, oblique
    ])
    E = render(G3, [pose], K, kcal, False)[0]
    fig = plt.figure(figsize=(7.2, 2.9))
    gs = fig.add_gridspec(2, 3, width_ratios=[0.75, 1.0, 1.25], wspace=0.45, hspace=0.12)
    ax = fig.add_subplot(gs[:, 0])
    draw_gauss(ax, G3, 1.0, normals=False)
    for k, g in enumerate(G3):
        ax.text(g[1] + 0.1, g[0] + 0.12, str(k + 1), fontsize=8)
    triad(ax, 0, 0, 0)
    top_axes(ax, (-0.75, 0.75), (-0.2, 2.3))             # y_w to the right here, as the azimuth in b) (Jan)
    ax.set_title("a) Three Gaussians", loc="left", fontsize=9.5)
    ax = fig.add_subplot(gs[:, 1])
    escape(ax, db(E, E.max()), "b) Point Splats")
    ax.set_ylim(0.6, 2.3)
    ax.set_ylabel(r"Range $r$ (m)", fontsize=9)
    for k, g in enumerate(G3):
        q = g[:2]
        ax.text(np.degrees(np.arctan2(q[1], q[0])) + 4, np.hypot(*q) + 0.08, str(k + 1), fontsize=8, color="w")
    # c) the mirror echo of a flat Gaussian, 0.6 m long, 1 m to the left, as the sensor drives past
    xs = np.linspace(-1.0, 1.0, 201)
    sp = 0.15
    rng_glint, lvl_glint, rng_lobe, lvl_lobe = [], [], [], []
    for x in xs:
        d = 1.0
        w = np.exp(-0.5 * x ** 2 / sp ** 2)
        rng_glint.append(d)
        lvl_glint.append(20 * np.log10(w / (2 * d) + 1e-9))
        rr = np.hypot(x, d)
        cosi = d / rr
        rng_lobe.append(rr)
        lvl_lobe.append(20 * np.log10(cosi ** 20 / (2 * rr) + 1e-9))     # a lobe |n.u|^p at the center, p = 20
    lg = np.array(lvl_glint) - 20 * np.log10(0.5)
    ll = np.array(lvl_lobe) - 20 * np.log10(0.5)
    a1 = fig.add_subplot(gs[0, 2])
    a2 = fig.add_subplot(gs[1, 2], sharex=a1)
    on_g, on_l = lg > -20, ll > -20
    a1.axhline(1.0, color=INK, lw=0.7, ls="--", label="a long wall")
    a1.plot(xs[on_g], np.array(rng_glint)[on_g], color=MAGENTA, lw=2.2, label="glint at the foot point")
    a1.plot(xs[on_l], np.array(rng_lobe)[on_l], color=TEAL, lw=1.4, label="lobe at the center")
    a2.axhline(0.0, color=INK, lw=0.7, ls="--")
    a2.plot(xs, lg, color=MAGENTA, lw=1.6)
    a2.plot(xs, ll, color=TEAL, lw=1.4)
    a1.set_xlim(-0.8, 0.8)
    a1.set_ylim(0.97, 1.13)
    a2.set_ylim(-20, 2)
    plt.setp(a1.get_xticklabels(), visible=False)
    a2.set_xlabel(r"Sensor position along the Gaussian (m)", fontsize=9)
    a1.set_ylabel(r"Range $r$ (m)", fontsize=9)
    a2.set_ylabel("Level (dB)", fontsize=9)
    for a in (a1, a2):
        a.tick_params(labelsize=8)
    a1.set_title("c) Mirror Echo of a Flat Gaussian", loc="left", fontsize=9.5)
    a2.legend(*a1.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=2, **LEG)
    fig.savefig(FIG / "splat.pdf")
    plt.close(fig)
    # the -6 dB extent of the glint along the path and the range error of the lobe at -6 dB
    ext = 2 * sp * np.sqrt(2 * np.log(2))
    xl = xs[np.argmin(np.abs(ll - (-6)))]
    return dict(sigPar=sp, ext6=ext, lobeR6=np.hypot(xl, 1.0) - 1.0, lobeX6=abs(xl))


# ------------------------------------------------------------------ figure 3: the fit
def fig_fit(D, fits):
    K, meas, meas_t, ref, kcal = D
    th0, pts, thF = fits["th0"], fits["pts"], fits["thF"]
    fig = plt.figure(figsize=(7.2, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.25, 1.25], wspace=0.45)
    ax = fig.add_subplot(gs[0])
    draw_scene(ax, lw=1.2)
    ax.plot(pts[:, 1], pts[:, 0], ".", color=GREY, ms=1.5)
    draw_gauss(ax, th0, 1.0, normals=False, lw=0.8)
    top_axes(ax)
    ax.set_title("a) Initialization", loc="left", fontsize=9.5)
    ax = fig.add_subplot(gs[1])
    it = np.arange(1, len(fits["hF"]) + 1)
    ax.semilogy(it, fits["hF"], color=MAGENTA, lw=1.3, label="splats, training poses")
    ax.semilogy(fits["htF"][:, 0], fits["htF"][:, 1], color=MAGENTA, lw=1.0, ls="--", label="splats, new poses")
    ax.semilogy(it, fits["hP"], color=TEAL, lw=1.3, label="point splats, training")
    ax.semilogy(fits["htP"][:, 0], fits["htP"][:, 1], color=TEAL, lw=1.0, ls="--", label="point splats, new poses")
    near = np.array([meas[int(np.argmin([np.linalg.norm(p[:2] - q[:2]) for p in TRAIN]))] for q in TEST])
    lN = np.mean((db(near, ref) - db(meas_t, ref)) ** 2)
    ax.axhline(lN, color=GREY, lw=1.0, ls=":", label="nearest training pose")
    ax.set_xlabel("Iteration", fontsize=9)
    ax.set_ylabel(r"Loss (dB$^2$)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_yticks([2, 5, 10, 20, 50])
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title("b) Loss", loc="left", fontsize=9.5)
    h1, l1 = ax.get_legend_handles_labels()
    ax = fig.add_subplot(gs[2])
    S = splat(thF, TRAIN, True, kcal)
    Etot, pk = per_gauss(S)
    share = per_gauss(S, ("m",))[0] / np.maximum(Etot, 1e-30)
    aniso = np.exp(thF[:, 4] - thF[:, 3])
    keep = pk > 10 ** (-40 / 10) * ref
    sz = 10 + 40 * (10 * np.log10(Etot / Etot.max()) + 40).clip(0) / 40
    lab = classify(thF, D)
    kinds = [("wall", "o", "on the wall"), ("plate", "s", "on the plate"), ("pole", "^", "on a pole"),
             ("ghost", "v", "the ghost"), ("other", "x", "elsewhere")]
    for kind, mk, txt in kinds:
        sel = keep & np.char.startswith(lab.astype(str), kind)
        if sel.any():
            ax.scatter(aniso[sel], share[sel], s=sz[sel], marker=mk, color=MAGENTA, alpha=0.8, lw=0.6 if mk == "x" else 0,
                       label=txt)
    ax.set_xscale("log")
    ax.set_xlabel(r"Flatness $\sigma_\parallel / \sigma_\perp$ (1 = round)", fontsize=9)
    ax.text(1.0, 0.2, "round", fontsize=7.5, color=GREY, ha="left", va="center", transform=ax.get_xaxis_transform())
    ax.text(0.98, 0.2, "long, flat", fontsize=7.5, color=GREY, ha="right", va="center", transform=ax.transAxes)
    ax.set_ylabel("Share of mirror energy", fontsize=9)
    ax.set_ylim(-0.05, 1.05)
    ax.tick_params(labelsize=8)
    ax.set_title("c) Fitted Reflector Types", loc="left", fontsize=9.5)
    h2, l2 = ax.get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=3, **LEG)
    lg2 = ax.legend(h2, l2, loc="center right", markerscale=1.0, **LEG)
    for hnd in lg2.legend_handles:
        hnd.set_sizes([20])
    fig.savefig(FIG / "fit.pdf")
    plt.close(fig)
    return dict(n0=len(th0), nF=int(keep.sum()), lossN=lN, aniso=aniso, share=share, keep=keep, lab=lab)


def classify(th, D):
    """Name each fitted Gaussian after the nearest true reflector (for the labels and the numbers only)."""
    out = []
    Pi = mirror(POLES[1], WALL)[0]
    for g in th:
        p = g[:2]
        cands = {"wall": abs(p[1] - 1.0) if -0.5 < p[0] < 4.5 else 9,
                 "plate": np.hypot(*(p - PLATE_C)),
                 "pole 1": np.hypot(*(p - POLES[0])), "pole 2": np.hypot(*(p - POLES[1])),
                 "ghost": np.hypot(*(p - Pi))}
        k = min(cands, key=cands.get)
        out.append(k if cands[k] < 0.25 else "other")
    return np.array(out)


# ------------------------------------------------------------------ figure 4: what does not carry over
def fig_coherent(D, fits):
    K, meas, meas_t, ref, kcal = D
    # a) two equal point echoes in the same direction, dr apart in range, coherent against incoherent
    pose = np.array([0.0, 0.0, 0.0])
    drs = np.linspace(0, 0.03, 121)
    coh, inc = [], []
    P1 = energyscape(pose, [(np.array([1.5, 0.0]), 1.5, 1.0, np.array([1.5, 0.0]))], noise=0)
    k0 = int(np.argmax(P1.max(1)))
    m0 = int(np.argmin(np.abs(U)))
    E1 = P1[k0 - 1:k0 + 2, m0].sum()
    for dr in drs:
        e = [(np.array([1.5, 0.0]), 1.5, 1.0, np.array([1.5, 0.0])), (np.array([1.5 + dr, 0.0]), 1.5 + dr, 1.0, np.array([1.5, 0.0]))]
        P = energyscape(pose, e, noise=0)
        coh.append(P[k0 - 1:k0 + 2, m0].sum() / (2 * E1))
    coh = 10 * np.log10(np.array(coh))
    fig = plt.figure(figsize=(7.2, 2.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    ax.plot(drs * 1e3, coh, color=GREY, lw=1.2, label="coherent sum, the real echo")
    ax.axhline(0, color=MAGENTA, lw=1.4, label="sum of powers, a splat")
    ax.set_xlabel(r"Range difference of the two reflectors (mm)", fontsize=9)
    ax.set_ylabel("Energy in the cell (dB)", fontsize=9)
    ax.set_ylim(-9, 5)
    ax.tick_params(labelsize=8)
    ax.set_title("a) Two Echoes in One Cell", loc="left", fontsize=9.5)
    ax.legend(loc="lower right", **LEG)
    # b) the multipath ghost
    ax = fig.add_subplot(gs[1])
    draw_scene(ax, lw=1.4)
    s = TRAIN[12][:2]
    P = POLES[1]
    Pi, _, _, _ = mirror(P, WALL)
    _, x = hit(s, Pi, WALL)
    q = np.array([x + 2.0, 1.0])
    for a, b, st in ((s, q, "-"), (q, P, "-"), (s, Pi, ":")):
        ax.plot([a[1], b[1]], [a[0], b[0]], color=GREY, lw=0.9, ls=st)
    triad(ax, *TRAIN[12])
    thF = fits["thF"]
    lab = classify(thF, D)
    draw_gauss(ax, thF[lab == "ghost"], 1.0, normals=False)
    draw_gauss(ax, thF[lab == "pole 2"], 1.0, normals=False)
    top_axes(ax, (1.7, -0.4), (1.2, 3.7), fill=False)
    ax.set_title("b) Multipath Ghost", loc="left", fontsize=9.5)
    fig.savefig(FIG / "coherent.pdf")
    plt.close(fig)
    lam = C / 50e3
    dn = drs[np.argmin(coh[: len(drs) // 2])]
    return dict(cohMin=coh.min(), cohMax=coh.max(), drNull=dn * 1e3, fNull=C / (4 * dn) / 1e3)


# ------------------------------------------------------------------ figure 5: the real eRTIS
def ertis():
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    return m - m.mean(0)


def unit(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.stack(np.broadcast_arrays(np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)), -1)


def pattern2(pos, u, u0, freqs, weights):
    wts = weights / weights.sum()
    dp = (u[..., 1:] - u0[1:]) @ pos.T
    shp = dp.shape[:-1]
    dp = dp.reshape(-1, len(pos))
    P = np.zeros(dp.shape[0])
    for f, wt in zip(freqs, wts):
        P += wt * np.abs(np.exp(2j * np.pi * f / C * dp).mean(1)) ** 2
    return P.reshape(shp)


def fig_ertis():
    pos = ertis()
    fb = np.linspace(F_LO, F_HI, 41)
    S = np.abs(np.fft.rfft(call(), 1 << 16)) ** 2
    W = np.interp(fb, np.fft.rfftfreq(1 << 16, 1 / FS), S) ** 2
    X, Y, u, inside = laeap_grid(241)
    looks = [(0.0, 0.0), (50.0, -30.0)]
    imgs = [np.where(inside, 10 * np.log10(np.maximum(pattern2(pos, u, unit(*lk), fb, W), 1e-6)), np.nan)
            for lk in looks]
    with open(HERE / "data" / "mmgs_results.json") as f:
        R = json.load(f)
    fig = plt.figure(figsize=(7.2, 2.0))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.06, 0.5, 1.5], wspace=0.12)
    for k, (img, lk) in enumerate(zip(imgs, looks)):
        ax = fig.add_subplot(gs[k])
        im = ax.pcolormesh(X, Y, img, cmap=CMAP, vmin=-30, vmax=0, shading="auto", rasterized=True)
        graticule(ax, "w")
        ax.plot(*laeap_xy(*lk), "+", color="w", ms=8, mew=1.2)
        ax.set_title(["a) Straight Ahead", r"b) $50^\circ$ Left, $30^\circ$ Down"][k], loc="left", fontsize=9)
        ax.set_anchor("C")
    ax.apply_aspect()
    pd = ax.get_position()
    cax = fig.add_subplot(gs[2])
    pc = cax.get_position()
    cax.set_position([pc.x0, pd.y0, pc.width, pd.height])   # color bar as tall as a disc
    cb = fig.colorbar(im, cax=cax)
    cb.ax.set_title("dB", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[4])
    names = ["joint, tree + glints + Lambert", "joint, tree + glints", "joint, lobe", "nearest training view"]
    labels = ["glints, Lambert", "glints", "lobe", "nearest view"]
    cols = [MAGENTA, TEAL, AMBER, GREY]
    xw = 0.19
    for j, (nm, lb, cl) in enumerate(zip(names, labels, cols)):
        vals = [R["hall"][nm][1], R["forest"][nm][1]]
        ax.bar(np.arange(2) + (j - 1.5) * xw, vals, xw * 0.92, color=cl, label=lb)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Hall", "Forest"], fontsize=9)
    ax.set_ylabel("Echo range error (m)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_ylim(0, 1.6)
    ax.set_title("c) Range Error on Real Recordings", loc="left", fontsize=9.5)
    pb = ax.get_position()
    ax.set_position([pb.x0, pd.y0, pb.width, pd.height])   # as tall as the discs (Jan: no whitespace below a, b)
    ax.legend(loc="upper right", ncol=1, **LEG)
    fig.savefig(FIG / "ertis.pdf")
    plt.close(fig)
    # -3 dB widths along azimuth and elevation through each look direction
    out = {}
    for k, lk in enumerate(looks):
        a = np.linspace(lk[0] - 40, lk[0] + 40, 801)
        Pa = pattern2(pos, unit(a, np.full_like(a, lk[1])), unit(*lk), fb, W)
        e = np.linspace(lk[1] - 40, lk[1] + 40, 801)
        Pe = pattern2(pos, unit(np.full_like(e, lk[0]), e), unit(*lk), fb, W)
        out[k] = ((Pa >= 0.5).sum() * (a[1] - a[0]), (Pe >= 0.5).sum() * (e[1] - e[0]))
    return out, R


# ------------------------------------------------------------------ main
def main():
    FIG.mkdir(exist_ok=True)
    apply()
    t0 = time.time()
    D = build_data()
    K, meas, meas_t, ref, kcal = D
    fits = run_fits(*D)
    mF, mP, mN = fig_idea(D, fits)
    sp = fig_splat(K, kcal, ref)
    ft = fig_fit(D, fits)
    co = fig_coherent(D, fits)
    er, R = fig_ertis()

    L = []

    def cmd(n, v):
        v = str(v)
        if v.startswith("-") and v[1:2].isdigit():
            v = "$-$" + v[1:]
        L.append("\\newcommand{\\" + n + "}{" + v + "}")

    cmd("nUla", N_ULA)
    cmd("dUla", f"{D_ULA * 1e3:.2f}")
    cmd("nTrain", len(TRAIN))
    cmd("nTest", len(TEST))
    cmd("trainLen", f"{TRAIN[-1][0] - TRAIN[0][0]:.2f}")
    cmd("trainStep", f"{(TRAIN[1][0] - TRAIN[0][0]) * 100:.0f}")
    cmd("testOff", f"{TEST[0][1] * 100:.0f}")
    cmd("yawDeg", f"{np.degrees(SENSOR_YAW):.0f}")
    cmd("wallD", f"{WALL[0][1]:.1f}")
    cmd("plateL", f"{PLATE_L * 100:.0f}")
    cmd("sigPole", f"{SIGP_POLE * 100:.0f}")
    cmd("cellCm", f"{DR * 100:.1f}")
    cmd("nDir", len(U))
    cmd("thMax", f"{TH[-1]:.0f}")
    cmd("rMax", f"{R_HI:.1f}")
    cmd("floorDb", f"{FLOOR_DB:.0f}")
    cmd("nInit", ft["n0"])
    cmd("nFinal", ft["nF"])
    cmd("nIter", int(fits["iters"]))
    cmd("tFit", f"{float(fits['tfit']):.0f}")
    cmd("nParams", NPAR)
    cmd("nParamsTot", NPAR * ft["nF"])
    cmd("rmsF", f"{mF[0]:.1f}")
    cmd("rmsP", f"{mP[0]:.1f}")
    cmd("rmsN", f"{mN[0]:.1f}")
    cmd("rngErrF", f"{mF[1] * 100:.0f}")
    cmd("rngErrP", f"{mP[1] * 100:.0f}")
    cmd("rngErrN", f"{mN[1] * 100:.0f}")
    cmd("lossTrainF", f"{fits['hF'][-1]:.1f}")
    cmd("lossTrainP", f"{fits['hP'][-1]:.1f}")
    cmd("lossTestF", f"{fits['htF'][-1, 1]:.1f}")
    cmd("lossTestP", f"{fits['htP'][-1, 1]:.1f}")
    cmd("lossN", f"{ft['lossN']:.1f}")
    lab, keep = ft["lab"], ft["keep"]
    wall = keep & (lab == "wall")
    cmd("nWall", int(wall.sum()))
    cmd("wallFlat", f"{np.median(ft['aniso'][wall]):.0f}")
    cmd("wallShare", f"{100 * np.median(ft['share'][wall]):.0f}")
    poles = keep & np.isin(lab, ["pole 1", "pole 2"])
    ps = 100 * np.max(ft['share'][poles])
    cmd("poleShare", f"{ps:.0f}\\%" if ps >= 1 else "less than 1\\%")
    cmd("poleFlat", f"{np.max(ft['aniso'][poles]):.1f}")
    cmd("nGhost", int((keep & (lab == "ghost")).sum()))
    cmd("nOther", int((keep & (lab == "other")).sum()))
    cmd("sigPar", f"{sp['sigPar'] * 100:.0f}")
    cmd("extSix", f"{sp['ext6'] * 100:.0f}")
    cmd("lobeRSix", f"{sp['lobeR6'] * 100:.0f}")
    cmd("lobeXSix", f"{sp['lobeX6'] * 100:.0f}")
    cmd("cohMin", f"{co['cohMin']:.0f}")
    cmd("cohMax", f"{co['cohMax']:.1f}")
    cmd("drNull", f"{co['drNull']:.1f}")
    cmd("fNull", f"{co['fNull']:.0f}")
    cmd("psfAzA", f"{er[0][0]:.0f}")
    cmd("psfElA", f"{er[0][1]:.0f}")
    cmd("psfAzB", f"{er[1][0]:.0f}")
    cmd("psfElB", f"{er[1][1]:.0f}")
    h, fo = R["hall"], R["forest"]
    tl, tg, lo, nv = ("joint, tree + glints + Lambert", "joint, tree + glints", "joint, lobe", "nearest training view")
    cmd("hallLossNear", f"{h[nv][0]:.2f}")
    cmd("hallLossLobe", f"{h[lo][0]:.2f}")
    cmd("hallLossTree", f"{h[tg][0]:.2f}")
    cmd("hallRngNear", f"{h[nv][1]:.2f}")
    cmd("hallRngLobe", f"{h[lo][1]:.2f}")
    cmd("hallRngTree", f"{h[tg][1]:.2f}")
    cmd("hallRngTreeL", f"{h[tl][1]:.2f}")
    cmd("forLossNear", f"{fo[nv][0]:.2f}")
    cmd("forLossTreeL", f"{fo[tl][0]:.2f}")
    cmd("forRngNear", f"{fo[nv][1]:.2f}")
    cmd("forRngTreeL", f"{fo[tl][1]:.2f}")
    cmd("forFoundNear", f"{fo[nv][2] * 100:.0f}")
    cmd("forFoundTreeL", f"{fo[tl][2] * 100:.0f}")
    cmd("hallPsnrNear", f"{R['hall_camera_psnr_db']['nearest training view']:.2f}")
    cmd("hallPsnrCam", f"{R['hall_camera_psnr_db']['camera only']:.2f}")
    cmd("hallPsnrJoint", f"{R['hall_camera_psnr_db']['joint, tree + glints']:.2f}")
    cmd("mmgsDirs", R["directions"])
    cmd("mmgsBins", R["range_bins"])
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
