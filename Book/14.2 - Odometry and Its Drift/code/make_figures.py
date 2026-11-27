"""Figures and numbers for book note 15.2, "Odometry and Its Drift". Writes figures/*.pdf and figures/numbers.tex.

Everything is simulated except fig_real, which replots the odometry evaluation of RTISSLAM-3D (forest drive, 545 m,
against a 3D lidar reference) from data/rtisslam3d_odometry.json, copied from `2026 - RTISSLAM 3D/paper/numbers.json`.

Dead reckoning in the plane: a pose (x_w, y_w, gamma), one increment (ds, dgamma) per ping, integrated with the heading
in the middle of the step. Four odometry sources are modeled on the same reference loop:
  wheels, uncalibrated   scale error 2 % on ds and 3 % on dgamma (as in RTISSLAM / BatSLAM 2.0), plus the random part
  wheels, calibrated     random part only: 3 cm/sqrt(m) along the track and 1 deg/sqrt(m) in heading (BatSLAM 2.0)
  wheels + gyroscope     ds from the uncalibrated wheels, dgamma from a gyroscope with an assumed residual bias and
                         angle random walk (ASSUMED values, an illustration of my own)
  acoustic flow          ds and dgamma from the flow of Q = 20 static points per ping, with the least-squares error of
                         note 4 (the ego_trial function is copied from `04 - Acoustic Flow/code/make_figures.py`)
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from matplotlib.ticker import FuncFormatter, NullFormatter

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
DATA = HERE / "data"
INK = "#252D32"
W2 = 7.2

# The robot and its pings (note 4: v = 0.8 m/s, calls 0.1 s apart).
V = 0.8
DT = 0.1
# The reference loop: a 20 m x 8 m rectangle with rounded corners, driven counterclockwise.
LOOP_A, LOOP_B, LOOP_R = 20.0, 8.0, 2.0
# Odometry error models.
WHEEL_SCALE = 0.02            # scale error on the distance (RTISSLAM, BatSLAM 2.0)
WHEEL_ROT = 0.03              # scale error on the rotation (RTISSLAM)
WHEEL_SIG_S = 0.03            # m per sqrt(m), along the track (BatSLAM 2.0)
WHEEL_SIG_G = np.radians(1.0)  # rad per sqrt(m), heading (BatSLAM 2.0)
CURV_BIAS = np.radians(0.6)   # rad per m, heading bias of BatSLAM 2.0 (unequal wheels), used in fig_growth only
GYRO_BIAS = np.radians(0.01)  # rad/s, residual bias after calibration at standstill (ASSUMED)
GYRO_ARW = np.radians(0.01)   # rad/sqrt(s), angle random walk (ASSUMED)
START_ERR = 3.0               # deg, a heading error at the start (fig_growth)
Q_FLOW = 20                   # static points per ping for the acoustic flow
RUNS = 400


# ----------------------------------------------------------------------------------------------------------------------
# Acoustic flow ego-motion, copied from note 4 (04 - Acoustic Flow/code/make_figures.py), static points only.
def flow(r, th, v, om, d=0.0):
    return -v * np.cos(th) - om * d * np.sin(th), (v * np.sin(th) - om * d * np.cos(th)) / r - om


def ego_trial(rng, n, v, om, d, dt=0.1, sr=0.003, st=np.radians(0.5)):
    r = rng.uniform(0.5, 5.0, n); th = rng.uniform(-np.radians(80), np.radians(80), n)
    dr, dth = flow(r, th, v, om, d)
    m = len(r)
    ndr = dr + rng.normal(0, np.sqrt(2) * sr / dt, m); ndth = dth + rng.normal(0, np.sqrt(2) * st / dt, m)
    A = np.r_[np.c_[-np.cos(th), -d * np.sin(th)] / (np.sqrt(2) * sr / dt),
              np.c_[np.sin(th) / r, -(1 + d * np.cos(th) / r)] / (np.sqrt(2) * st / dt)]
    y = np.r_[ndr / (np.sqrt(2) * sr / dt), ndth / (np.sqrt(2) * st / dt)]
    return np.linalg.lstsq(A, y, rcond=None)[0]


def flow_errors(trials=2000):
    """RMS error of the speed (m/s) and the turn rate (rad/s) per ping, note 4 conditions, Q = 20 points."""
    rng = np.random.default_rng(7)
    om = np.radians(15)
    est = np.array([ego_trial(rng, Q_FLOW, V, om, 0.2) for _ in range(trials)])
    return np.sqrt(np.mean((est[:, 0] - V) ** 2)), np.sqrt(np.mean((est[:, 1] - om) ** 2))


# ----------------------------------------------------------------------------------------------------------------------
def loop_increments():
    """True increments (ds, dgamma) per ping along the reference loop, starting in the middle of the lower side,
    heading along +x_w, counterclockwise."""
    a, b, R = LOOP_A - 2 * LOOP_R, LOOP_B - 2 * LOOP_R, LOOP_R
    segs = [("s", a / 2), ("c", np.pi / 2), ("s", b), ("c", np.pi / 2), ("s", a), ("c", np.pi / 2), ("s", b),
            ("c", np.pi / 2), ("s", a / 2)]
    length = 2 * a + 2 * b + 2 * np.pi * R
    ds = V * DT
    n = int(round(length / ds))
    ds = length / n
    s0s = np.arange(n) * ds
    edges = np.cumsum([L if k == "s" else R * L for k, L in segs])
    starts = np.r_[0, edges[:-1]]
    dg = np.zeros(n)
    for (k, L), a0, a1 in zip(segs, starts, edges):
        if k == "c":                      # exact overlap of every step with the corner arc, divided by R
            dg += np.clip(np.minimum(s0s + ds, a1) - np.maximum(s0s, a0), 0, None) / R
    return np.full(n, ds), dg, length


def integrate(ds, dg, g0=0.0):
    """Dead reckoning: positions (n+1, 2) and headings (n+1) from increments, midpoint heading. Works on [runs, n]."""
    ds = np.atleast_2d(ds); dg = np.atleast_2d(dg)
    g = g0 + np.c_[np.zeros(len(dg)), np.cumsum(dg, axis=1)] if np.ndim(g0) == 0 else \
        g0[:, None] + np.c_[np.zeros(len(dg)), np.cumsum(dg, axis=1)]
    gm = g[:, :-1] + dg / 2
    x = np.c_[np.zeros(len(ds)), np.cumsum(ds * np.cos(gm), axis=1)]
    y = np.c_[np.zeros(len(ds)), np.cumsum(ds * np.sin(gm), axis=1)]
    return x, y, g


def measure(source, ds, dg, rng, runs, flow_err=None):
    """Measured increments [runs, n] for one odometry source."""
    n = len(ds)
    e1 = rng.standard_normal((runs, n)); e2 = rng.standard_normal((runs, n))
    if source in ("wheels", "wheels_cal"):
        sys_on = 1.0 if source == "wheels" else 0.0
        mds = ds * (1 + sys_on * WHEEL_SCALE) + WHEEL_SIG_S * np.sqrt(ds) * e1
        mdg = dg * (1 + sys_on * WHEEL_ROT) + WHEEL_SIG_G * np.sqrt(ds) * e2
    elif source == "gyro":
        mds = ds * (1 + WHEEL_SCALE) + WHEEL_SIG_S * np.sqrt(ds) * e1
        bias = GYRO_BIAS * rng.choice([-1, 1], size=(runs, 1))   # a constant residual bias of either sign
        mdg = dg + bias * DT + GYRO_ARW * np.sqrt(DT) * e2
    elif source == "flow":
        sv, so = flow_err
        mds = ds + sv * DT * e1
        mdg = dg + so * DT * e2
    return mds, mdg


SOURCES = [("gyro", "Wheels + gyroscope", MAGENTA, "-"), ("flow", "Acoustic flow", TEAL, "-"),
           ("wheels_cal", "Wheels, calibrated", AMBER, "-"), ("wheels", "Wheels, uncalibrated", GREY, "-")]


def loop_stats(flow_err):
    """Monte Carlo over the reference loop for every source: RMS position error along the lap and the end gap."""
    ds, dg, length = loop_increments()
    xt, yt, _ = integrate(ds, dg)
    s = np.r_[0, np.cumsum(ds)]
    out = {}
    rng = np.random.default_rng(11)
    for key, *_ in SOURCES:
        mds, mdg = measure(key, ds, dg, rng, RUNS, flow_err)
        x, y, g = integrate(mds, mdg)
        err = np.hypot(x - xt, y - yt)
        out[key] = dict(rms=np.sqrt(np.mean(err ** 2, axis=0)), gap=np.hypot(x[:, -1] - xt[0, -1], y[:, -1] - yt[0, -1]),
                        x=x, y=y, head=np.degrees(g[:, -1] - 2 * np.pi))
    out["closure"] = np.hypot(xt[0, -1], yt[0, -1])
    return s, xt[0], yt[0], out, length


# ----------------------------------------------------------------------------------------------------------------------
def triad(ax, x0, y0, h=0.0, L=1.4, lw=1.6):
    f = np.array([np.cos(h), np.sin(h)]); l = np.array([-f[1], f[0]])
    for vec, col in [(f, MAGENTA), (l, TEAL)]:
        ax.annotate("", (x0 + L * vec[0], y0 + L * vec[1]), (x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=9),
                    zorder=8)
    ax.plot(x0, y0, "o", color=INK, ms=4, mec="white", mew=0.8, zorder=9)


def fig_idea(s, xt, yt, st, length):
    """The whole message: the loop that does not close, and the error that grows along the lap for four odometries."""
    fig = plt.figure(figsize=(W2, 2.75))
    ax = fig.add_axes([0.065, 0.16, 0.5, 0.74])
    d = st["wheels_cal"]
    for k in range(40):
        ax.plot(d["x"][k], d["y"][k], color=GREY, lw=0.5, alpha=0.6, zorder=2)
    ax.plot(d["x"][:300, -1], d["y"][:300, -1], "o", color=MAGENTA, ms=2.2, mec="none", alpha=0.7, zorder=4)
    ax.plot(xt, yt, color=INK, lw=1.5, zorder=3)
    triad(ax, 0, 0)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x_w$ (m)"); ax.set_ylabel(r"$y_w$ (m)")
    ax.set_xlim(-14, 14); ax.set_ylim(-7.5, 11)
    ax.set_title("a) One Lap With Calibrated Wheels", loc="left")
    hs = [Line2D([], [], color=INK, lw=1.5, label="true path"),
          Line2D([], [], color=GREY, lw=0.8, label="dead reckoning"),
          Line2D([], [], color=MAGENTA, marker="o", ls="none", ms=3, label="end of the lap")]
    ax.legend(handles=hs, loc="lower center", ncol=3, frameon=False, columnspacing=0.6, handlelength=1.0, handletextpad=0.4)
    ax = fig.add_axes([0.665, 0.16, 0.32, 0.74])
    for key, lab, col, ls in SOURCES[::-1]:
        ax.plot(s, st[key]["rms"], color=col, lw=1.8, ls=ls, label=lab)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="upper left", frameon=False)
    ax.set_xlabel(r"Distance traveled $s$ (m)"); ax.set_ylabel("rms position error (m)")
    ax.set_xlim(0, length); ax.set_ylim(0, 3.3)
    ax.set_title("b) Position Error Along the Lap", loc="left")
    print_lines(fig).savefig(FIG / "idea.pdf"); plt.close(fig)


def fig_growth():
    """Straight drive: along-track and lateral error, random and systematic, Monte Carlo against the formulas."""
    L, ds = 100.0, V * DT
    n = int(round(L / ds))
    s = np.arange(1, n + 1) * ds
    rng = np.random.default_rng(3)
    runs = 2000
    mds = ds + WHEEL_SIG_S * np.sqrt(ds) * rng.standard_normal((runs, n))
    mdg = WHEEL_SIG_G * np.sqrt(ds) * rng.standard_normal((runs, n))
    x, y, g = integrate(mds, mdg)
    sx = np.std(x[:, 1:] - s, axis=0); sy = np.std(y[:, 1:], axis=0); sg = np.degrees(np.std(g[:, 1:], axis=0))
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6), gridspec_kw=dict(wspace=0.3))
    ax = axs[0]
    ax.loglog(s, sy, color=MAGENTA, lw=2.4, alpha=0.5)
    ax.loglog(s, WHEEL_SIG_G * s ** 1.5 / np.sqrt(3), color=MAGENTA, lw=1, ls="--")
    ax.loglog(s, sx, color=TEAL, lw=2.4, alpha=0.5)
    ax.loglog(s, WHEEL_SIG_S * np.sqrt(s), color=TEAL, lw=1, ls="--")
    ax.set_xlim(0.8, L); ax.set_ylim(5e-3, 200)
    ax.set_xlabel(r"Distance traveled $s$ (m)"); ax.set_ylabel("Standard deviation (m)")
    ax.set_title("a) Random Errors", loc="left")
    ax.text(4, 0.03, r"$\propto s^{3/2}$", color=MAGENTA)
    ax.text(25, 0.06, r"$\propto s^{1/2}$", color=TEAL)
    ax = axs[1]
    ax.loglog(s, CURV_BIAS * s ** 2 / 2, color=GREY, lw=1.8)
    ax.loglog(s, WHEEL_SCALE * s, color=AMBER, lw=1.8)
    ax.loglog(s, np.radians(START_ERR) * s, color=TEAL, lw=1.8)
    ax.loglog(s, WHEEL_SIG_G * s ** 1.5 / np.sqrt(3), color=MAGENTA, lw=1, ls="--")
    ax.set_xlim(0.8, L); ax.set_ylim(5e-3, 200)
    ax.set_xlabel(r"Distance traveled $s$ (m)"); ax.set_ylabel("Position error (m)")
    ax.set_title("b) Systematic Errors", loc="left")
    hs = [Line2D([], [], color=MAGENTA, lw=2.4, alpha=0.5, label="lateral, Monte Carlo"),
          Line2D([], [], color=TEAL, lw=2.4, alpha=0.5, label="along the track, Monte Carlo"),
          Line2D([], [], color=INK, lw=1, ls="--", label="formula")]
    axs[0].legend(handles=hs, loc="upper left", frameon=False)
    hs = [Line2D([], [], color=GREY, lw=1.8, label=r"heading bias $0.6^\circ$/m"),
          Line2D([], [], color=TEAL, lw=1.8, label=r"start heading off by $%g^\circ$" % START_ERR),
          Line2D([], [], color=AMBER, lw=1.8, label="scale error 2%"),
          Line2D([], [], color=MAGENTA, lw=1, ls="--", label="random, lateral")]
    axs[1].legend(handles=hs, loc="upper left", frameon=False)
    for a in axs:   # plain numbers on the log axes (no small superscripts)
        a.set_xticks([1, 10, 100]); a.set_yticks([0.01, 0.1, 1, 10, 100])
        a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a.xaxis.set_minor_formatter(NullFormatter()); a.yaxis.set_minor_formatter(NullFormatter())
    fig.subplots_adjust(bottom=0.17, top=0.9)
    fig.savefig(FIG / "growth.pdf"); plt.close(fig)
    k10 = np.argmin(np.abs(s - 10)); k100 = n - 1
    return dict(sy10=sy[k10], sy100=sy[k100], sx10=sx[k10], sx100=sx[k100], sg100=sg[k100],
                sythe100=WHEEL_SIG_G * 100 ** 1.5 / np.sqrt(3), bias100=CURV_BIAS * 100 ** 2 / 2,
                bias10=CURV_BIAS * 10 ** 2 / 2, scale100=WHEEL_SCALE * 100)


def fig_banana():
    """The cloud of possible poses after a straight drive, with a heading that is not well known."""
    rng = np.random.default_rng(5)
    runs, ds = 3000, V * DT
    sg0 = np.radians(10.0)
    fig = plt.figure(figsize=(W2, 3.0))
    ax = fig.add_axes([0.07, 0.24, 0.52, 0.66])
    out = {}
    g0 = sg0 * rng.standard_normal(runs)
    L = 20.0
    n = int(round(L / ds))
    mds = ds + WHEEL_SIG_S * np.sqrt(ds) * rng.standard_normal((runs, n))
    mdg = WHEEL_SIG_G * np.sqrt(ds) * rng.standard_normal((runs, n))
    x, y, g = integrate(mds, mdg, g0)
    for dist in (5, 10, 20):
        k = int(round(dist / ds))
        ax.plot(x[:1500, k], y[:1500, k], ".", color=MAGENTA, ms=1.2, alpha=0.5, rasterized=True)
        # linearized (first-order) covariance of the end point, centered on the nominal position
        C = np.cov(np.c_[x[:, k], y[:, k]].T)
        sgk = np.sqrt(sg0 ** 2 + WHEEL_SIG_G ** 2 * dist / 3)   # effective heading spread for the lateral error
        Clin = np.diag([WHEEL_SIG_S ** 2 * dist, (sg0 ** 2 * dist ** 2 + WHEEL_SIG_G ** 2 * dist ** 3 / 3)])
        w, h = 2 * 2 * np.sqrt(np.diag(Clin))
        ax.add_patch(Ellipse((dist, 0), w, h, fill=False, ec=GREY, lw=1.2, ls="--"))
        out[dist] = dict(mx=np.mean(x[:, k]), lat=np.sqrt(Clin[1, 1]), sgk=sgk)
    triad(ax, 0, 0, L=1.2)
    ax.set_aspect("equal"); ax.set_xlim(-1.5, 22); ax.set_ylim(-9, 9)
    ax.set_xlabel(r"$x_w$ (m)"); ax.set_ylabel(r"$y_w$ (m)")
    ax.set_title("a) After 5, 10 and 20 m", loc="left")
    ax = fig.add_axes([0.68, 0.24, 0.3, 0.66])
    k = n
    ax.plot(x[:, k], y[:, k], ".", color=MAGENTA, ms=1.4, alpha=0.5, rasterized=True)
    Clin = np.diag([WHEEL_SIG_S ** 2 * L, (sg0 ** 2 * L ** 2 + WHEEL_SIG_G ** 2 * L ** 3 / 3)])
    w, h = 2 * 2 * np.sqrt(np.diag(Clin))
    ax.add_patch(Ellipse((L, 0), w, h, fill=False, ec=GREY, lw=1.2, ls="--"))
    ax.plot(L, 0, "^", color=INK, ms=5, mfc="white")
    ax.plot(np.mean(x[:, k]), np.mean(y[:, k]), "^", color=INK, ms=5)
    ax.set_xlim(17, 21); ax.set_ylim(-8, 8)
    ax.set_xlabel(r"$x_w$ (m)"); ax.set_ylabel(r"$y_w$ (m)")
    ax.set_title("b) Zoom on 20 m", loc="left")
    hs = [Line2D([], [], color=MAGENTA, marker=".", ls="none", ms=5, label="Monte Carlo poses"),
          Line2D([], [], color=GREY, lw=1.2, ls="--", label=r"linearized $2\sigma$ ellipse"),
          Line2D([], [], color=INK, marker="^", ls="none", mfc="white", ms=5, label="nominal end point"),
          Line2D([], [], color=INK, marker="^", ls="none", ms=5, label="mean of the cloud")]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=4, fontsize=9.5, frameon=False)
    print_lines(fig).savefig(FIG / "banana.pdf"); plt.close(fig)
    inside = np.mean(((x[:, k] - L) / (w / 2)) ** 2 + (y[:, k] / (h / 2)) ** 2 <= 1)
    return dict(sgzero=np.degrees(sg0), lat20=out[20]["lat"], behind20=L - out[20]["mx"], inside=inside)


def fig_real():
    """RTISSLAM-3D: relative pose error of the two odometries on the forest drive, replotted from the paper data."""
    d = json.loads((DATA / "rtisslam3d_odometry.json").read_text())["odometry"]
    segs = [2, 5, 10, 20, 40]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6), gridspec_kw=dict(wspace=0.3))
    rows = [("3D Acoustic Odometry (Ours)", "Wheels + gyroscope, translation from the sonar", MAGENTA),
            ("Wheels + Gyroscope", "Wheels + gyroscope", GREY)]
    for key, lab, col in rows:
        r = d[key]["rpe"]
        axs[0].plot(segs, [r[f"{q}m"]["xy_rmse_m"] for q in segs], "o-", color=col, ms=4, mec="white", mew=0.6)
        axs[1].plot(segs, [r[f"{q}m"]["z_rmse_m"] for q in segs], "o-", color=col, ms=4, mec="white", mew=0.6)
    for ax, lab, t in [(axs[0], "Horizontal error (m)", "a) Horizontal Drift"), (axs[1], "Height error (m)",
                                                                                 "b) Height Drift")]:
        ax.set_xlabel("Segment length (m)"); ax.set_ylabel(lab); ax.set_xticks(segs); ax.set_xlim(0, 42)
        ax.set_ylim(0, 1.1); ax.set_title(t, loc="left")
    hs = [Line2D([], [], color=col, marker="o", ms=4, mec="white", label=lab) for _, lab, col in rows]
    fig.subplots_adjust(bottom=0.28)
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, -0.03), ncol=2, fontsize=9.5, frameon=False)
    print_lines(fig).savefig(FIG / "real.pdf"); plt.close(fig)
    w = d["Wheels + Gyroscope"]["rpe"]; a = d["3D Acoustic Odometry (Ours)"]["rpe"]
    return dict(realw=w["20m"]["xy_rmse_m"], reala=a["20m"]["xy_rmse_m"], realwz=w["20m"]["z_rmse_m"],
                realwfourty=w["40m"]["xy_rmse_m"], realafourty=a["40m"]["xy_rmse_m"],
                realyaw=w["20m"]["rot_rmse_deg"])


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    sv, so = flow_errors()
    s, xt, yt, st, length = loop_stats((sv, so))
    fig_idea(s, xt, yt, st, length)
    gr = fig_growth()
    ba = fig_banana()
    re = fig_real()

    num = {}

    def cmd(name, val):
        num[name] = val

    cmd("loopLen", f"{length:.0f}")
    cmd("loopA", f"{LOOP_A:.0f}"); cmd("loopB", f"{LOOP_B:.0f}"); cmd("loopR", f"{LOOP_R:.0f}")
    cmd("loopTime", f"{length / V:.0f}")
    cmd("pings", f"{len(s) - 1:d}")
    cmd("stepCm", f"{V * DT * 100:.0f}")
    cmd("runs", f"{RUNS:d}")
    cmd("flowV", f"{sv * 100:.1f}"); cmd("flowO", f"{np.degrees(so):.2f}")
    cmd("flowStepMm", f"{sv * DT * 1000:.1f}"); cmd("flowStepDeg", f"{np.degrees(so) * DT:.3f}")
    cmd("flowDens", f"{np.degrees(so) * DT / np.sqrt(V * DT):.2f}")
    cmd("gyroBias", f"{np.degrees(GYRO_BIAS):.2f}"); cmd("gyroBiasH", f"{np.degrees(GYRO_BIAS) * 3600:.0f}")
    cmd("gyroArw", f"{np.degrees(GYRO_ARW):.2f}"); cmd("gyroArwH", f"{np.degrees(GYRO_ARW) * 60:.1f}")
    cmd("gyroLapDeg", f"{np.degrees(GYRO_BIAS) * length / V:.2f}")
    names = dict(gyro="Gyro", flow="Flow", wheels_cal="Cal", wheels="Uncal")
    cmd("closureMm", f"{st['closure'] * 1000:.0f}")
    for key, nm in names.items():
        cmd("rmsEnd" + nm, f"{st[key]['rms'][-1]:.2f}")
        cmd("rmsMax" + nm, f"{st[key]['rms'].max():.2f}")
        cmd("gap" + nm, f"{np.median(st[key]['gap']):.2f}")
        cmd("head" + nm, f"{np.sqrt(np.mean(st[key]['head'] ** 2)):.1f}")
    cmd("rotLapDeg", f"{360 * WHEEL_ROT:.1f}")
    cmd("syTen", f"{gr['sy10']:.2f}"); cmd("syHundred", f"{gr['sy100']:.1f}")
    cmd("sxTen", f"{gr['sx10'] * 100:.0f}"); cmd("sxHundred", f"{gr['sx100'] * 100:.0f}")
    cmd("sgHundred", f"{gr['sg100']:.0f}"); cmd("syTheoHundred", f"{gr['sythe100']:.1f}")
    cmd("biasTen", f"{gr['bias10']:.2f}"); cmd("biasHundred", f"{gr['bias100']:.0f}")
    cmd("scaleHundred", f"{gr['scale100']:.0f}")
    cmd("sgZero", f"{ba['sgzero']:.0f}"); cmd("latTwenty", f"{ba['lat20']:.1f}")
    cmd("behindTwenty", f"{ba['behind20'] * 100:.0f}"); cmd("insideFrac", f"{ba['inside'] * 100:.0f}")
    cmd("realW", f"{re['realw']:.2f}"); cmd("realA", f"{re['reala']:.2f}"); cmd("realWz", f"{re['realwz']:.2f}")
    cmd("realWforty", f"{re['realwfourty']:.2f}"); cmd("realAforty", f"{re['realafourty']:.2f}")
    cmd("realYaw", f"{re['realyaw']:.1f}")
    lines = [r"\newcommand{\%s}{%s}" % (k, v) for k, v in num.items()]
    (FIG / "numbers.tex").write_text("\n".join(lines) + "\n")
    for k, v in num.items():
        print(f"{k:16s} {v}")


if __name__ == "__main__":
    main()
