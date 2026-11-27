"""Figures and numbers for book note 18.3, "Learning the Array's Own PSF". Writes figures/*.pdf and figures/numbers.tex.

The learned counterpart of 10.6: the PSF of the real array differs from the model (gains, phases, positions, the
emitter and the housing), and we learn it from the sonar's own data, without a reference. Built up from simple to
complex (pebm-notes skill, section 1):
  1. the whole message (idea.pdf): a ULA of 16 at 40 kHz with gain and phase errors and a directive emitter, the PSF
     of the model, of the real array and the learned one, and an L1 deconvolution (10.6) with the model's and the
     learned PSF,
  2. where the real PSF departs from the model (departs.pdf): gain and phase errors, position errors over frequency,
     the emitter directivity, and the offset of the emitter from the array center,
  3. self-calibration from the raw signals (covariance.pdf): the redundancy of a ULA, its gauges, its accuracy,
  4. self-calibration from images and the sensor's own motion (images.pdf): the PSF is learned, the gains are not
     (the twin), and without motion the sensitivity is not either,
  5. bandwidth (numbers only, figure cut in the style pass of 2026-11-24): the band from 20 to 80 kHz with position
     errors and a frequency-dependent emitter,
  6. learned deconvolution (numbers only, figure cut): an unrolled ISTA whose knobs are trained without ground truth,
     against FISTA with the nominal, learned and true PSF,
  7. the real sensor (ertis.pdf): results of the projects Sonar Deconvolution (IEEE SPL, submitted) and Learned
     Compressive Beamforming, replotted from their result files (copied to data/).
The simulation core is code/selfcal.py (numpy only, analytic gradients, a few minutes on a CPU).
"""
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")              # small matrices: threads only add overhead

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply  # noqa: E402,F401
import selfcal as sc  # noqa: E402
from selfcal import M, TH, THW, Sensor, emitter_power, errors, learn_sensor, make_scenes, rms, scene_fista, \
    shift_index, snapshots_images, ula  # noqa: E402

FIG = HERE / "figures"
DATA = HERE / "data"
CACHE = HERE / "results" / "sim_cache.pkl"     # the simulations take long on a busy machine, the plots do not
SIM_VERSION = "1"
INK = "#252D32"
DEG = r"$^\circ$"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)
N = sc.N_ULA

# the true array of sections 1 to 4 (one frequency) and 5 to 6 (the band)
SIG_G_DB, SIG_D_DEG, SIG_P_MM = 1.5, 20.0, 0.3
N_SEQ, T_PING, YAW_STEP = 6, 8, 4.0
N_SEQ_BB = 12
NSNAP = 16
SNR_DB = 20.0
LAM_REL = 1e-3
N_OUT = 150
FB = np.linspace(20e3, 80e3, 13)
GAMMAS = np.arange(T_PING) * YAW_STEP - (T_PING - 1) * YAW_STEP / 2 // 1


def db(p, ref=None, floor=-40.0):
    p = np.asarray(p, float)
    return np.maximum(10 * np.log10(np.maximum(p / (np.nanmax(p) if ref is None else ref), 1e-30)), floor)


def style(ax, xl=None, yl=None, ttl=None, right=False):
    if xl:
        ax.set_xlabel(xl, fontsize=9)
    if yl:
        ax.set_ylabel(yl, fontsize=9)
    if ttl:
        ax.set_title(ttl, loc="left", fontsize=10)
    ax.tick_params(labelsize=8)
    if right:
        ax.yaxis.set_label_position("right")
        ax.yaxis.tick_right()


def true_array(rng, s, broadband=False):
    """Random gains (SIG_G_DB), phases (SIG_D_DEG), positions (SIG_P_MM, band only) and the emitter."""
    th = dict(a=np.log(10) / 20 * SIG_G_DB * rng.standard_normal(N),
              delta=np.radians(SIG_D_DEG) * rng.standard_normal(N),
              dp=(SIG_P_MM * 1e-3 * rng.standard_normal(N)) if broadband else np.zeros(N))
    th["c"] = s.fit_sens(np.array([emitter_power(TH, f) for f in s.freqs]))
    return s.gauge(th)


def gains(th):
    return np.exp(th["a"] + 1j * th["delta"])


def near_mask(z, tol=2):
    m = np.zeros(M, bool)
    for l in np.nonzero(z)[0]:
        m[max(l - tol, 0):l + tol + 1] = True
    return m


def fista_batch(K, P, n, lam=LAM_REL):
    """Nonnegative L1 (10.6) on a batch of images P [B, M], FISTA with n iterations."""
    L = np.linalg.norm(K, 2) ** 2
    lam0 = lam * np.max(P @ K, 1, keepdims=True)
    x = np.zeros_like(P)
    z, t = x.copy(), 1.0
    for _ in range(n):
        xn = np.maximum(z - ((z @ K.T - P) @ K + lam0) / L, 0)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = xn + (t - 1) / tn * (xn - x)
        x, t = xn, tn
    return x


def energy_near(X, NE):
    X = np.maximum(X, 0)
    return float(np.mean(np.sum(X * NE, 1) / np.maximum(np.sum(X, 1), 1e-30)))


def test_set(rng, py, g, n=30, freqs=(sc.F0,), pbar=None):
    """Single-ping test images of new scenes, seen at yaw 0, and the masks of +-2 deg around the true reflectors."""
    scenes = make_scenes(np.random.default_rng(5), n)
    P, NE, Z = [], [], []
    for e in scenes:
        p, _ = snapshots_images(rng, py, g, e, [0.0], nsnap=NSNAP, snr_db=SNR_DB, freqs=freqs, pbar=pbar)
        z = e[shift_index(0.0)]
        P.append(p[0])
        NE.append(near_mask(z))
        Z.append(z)
    return np.array(P), np.array(NE), np.array(Z)


# ------------------------------------------------------------------ sections 1, 3, 4: one frequency
def narrowband():
    rng = np.random.default_rng(183)
    pb = ula()
    s = Sensor(pb)
    truth = true_array(rng, s)
    g = gains(truth)
    scenes = make_scenes(rng, N_SEQ)
    seqs, seqs1, Xall = [], [], []
    for e in scenes:
        P, X = snapshots_images(rng, pb, g, e, GAMMAS, nsnap=NSNAP, snr_db=SNR_DB)
        seqs.append((P, GAMMAS))
        for t in range(T_PING):
            seqs1.append((P[t:t + 1], GAMMAS[t:t + 1]))
        Xall += [x[0] for x in X]
    X = np.concatenate(Xall, 1)
    out = dict(s=s, truth=truth, nsnap_total=X.shape[1])
    # covariance domain (raw signals): redundancy calibration
    R = X @ X.conj().T / X.shape[1]
    a, d = sc.redundancy_cal(R)
    out["cov"] = s.gauge(dict(a=a, delta=d, dp=np.zeros(N), c=np.zeros_like(truth["c"])))
    out["cov_err"] = errors(s, out["cov"], truth)
    # the covariance calibration over the number of snapshots (fresh scenes, 6 trials each)
    ns_list = np.array([16, 32, 64, 128, 256, 512, 1024])
    ph, ga = [], []
    r2 = np.random.default_rng(7)
    for ns in ns_list:
        e_ph, e_ga = [], []
        for _ in range(6):
            e = make_scenes(r2, 1)[0]
            _, Xs = snapshots_images(r2, pb, g, e, [0.0], nsnap=int(ns), snr_db=SNR_DB)
            Xs = Xs[0][0]
            aa, dd = sc.redundancy_cal(Xs @ Xs.conj().T / ns)
            er = errors(s, s.gauge(dict(a=aa, delta=dd, dp=np.zeros(N), c=truth["c"])), truth)
            e_ph.append(er["phase_deg"])
            e_ga.append(er["gain_db"])
        ph.append(np.mean(e_ph))
        ga.append(np.mean(e_ga))
    out["cov_curve"] = (ns_list, np.array(ph), np.array(ga))
    # image domain with motion (T pings per scene) and without (the same images, one by one)
    out["th8"], _, out["log8"] = learn_sensor(s, seqs, n_out=N_OUT, truth=truth, log_every=5, lam_rel=LAM_REL)
    out["th1"], _, out["log1"] = learn_sensor(s, seqs1, n_out=N_OUT, truth=truth, log_every=5, lam_rel=LAM_REL)
    out["nom_err"] = errors(s, s.zero(), truth)
    # twin: conjugated and reversed gains give the same power PSF
    tw = dict(a=truth["a"][::-1].copy(), delta=-truth["delta"][::-1], dp=np.zeros(N), c=truth["c"])
    out["twin"] = s.gauge(tw)
    out["twin_psf"] = sc.psf_err(s.K(out["twin"]), s.K(truth))
    # single-ping test scenes, deconvolved with the nominal, learned and true PSF
    P, NE, Z = test_set(rng, pb, g)
    Ks = dict(nom=s.K(s.zero()), learned=s.K(out["th8"]), learned1=s.K(out["th1"]), true=s.K(truth))
    out["test"] = dict(das=energy_near(P, NE))
    out["test_lev"] = {}
    for k, K in Ks.items():
        Xe = fista_batch(K, P, 1500)
        out["test"][k] = energy_near(Xe, NE)
        # level error of the reflectors (sum over +-2 deg, relative to the strongest), in dB
        errs = []
        for x, z in zip(Xe, Z):
            on = np.nonzero(z)[0]
            est = np.array([x[max(l - 2, 0):l + 3].sum() for l in on])
            ok = est > 0
            errs += list(10 * np.log10(est[ok] / est.max()) - 10 * np.log10(z[on][ok] / z[on].max()))
        out["test_lev"][k] = rms(errs)
    out["P_test"], out["Z_test"], out["K"] = P, Z, Ks
    return out


def fig_idea(nb):
    s, Ks = nb["s"], nb["K"]
    k_ex = 4                                                      # the example scene (a typical one)
    P, Z = nb["P_test"][k_ex], nb["Z_test"][k_ex]
    fig = plt.figure(figsize=(7.2, 2.7))
    gs = fig.add_gridspec(1, 3, wspace=0.38)
    ax = fig.add_subplot(gs[0])
    l = int(np.argmin(np.abs(TH - 40)))
    for key, col, lw, ls, lab in (("nom", GREY, 1.2, "-", "Model (nominal array)"),
                                  ("true", INK, 0.9, ":", "Real array"),
                                  ("learned", MAGENTA, 1.3, "-", "Learned from images")):
        ax.plot(TH, db(Ks[key][:, l], ref=Ks[key][:, l].max()), color=col, lw=lw, ls=ls, label=lab)
    ax.set_xlim(-90, 90)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_ylim(-40, 2)
    style(ax, r"Look direction $\theta_0$ (" + DEG + ")", "Level (dB)", r"a) PSF at $\theta = 40^\circ$")
    h, lb = ax.get_legend_handles_labels()
    est = {k: fista_batch(Ks[k], P[None], 1500)[0] for k in ("nom", "learned")}
    for i, (k, col, ttl) in enumerate((("nom", GREY, "b) With the Model PSF"),
                                       ("learned", MAGENTA, "c) With the Learned PSF"))):
        ax = fig.add_subplot(gs[i + 1])
        ax.plot(TH, db(np.maximum(P, 1e-9), floor=-30), color=GREY, lw=0.8, alpha=0.6,
                label="Delay-and-sum image" if i == 0 else None)
        x = est[k]
        on = x > x.max() * 1e-3
        ax.vlines(TH[on], -30, db(x[on], ref=x.max(), floor=-30), color=col, lw=1.6)
        ax.plot(TH[on], db(x[on], ref=x.max(), floor=-30), "o", color=col, ms=2.5, label=None)
        zon = np.nonzero(Z)[0]
        ax.plot(TH[zon], db(Z[zon] * emitter_power(TH[zon]), ref=np.max(Z[zon] * emitter_power(TH[zon])),
                            floor=-30), "v", color=INK, ms=5, label="True reflectors" if i == 0 else None)
        ax.set_xlim(-90, 90)
        ax.set_xticks([-90, -45, 0, 45, 90])
        ax.set_ylim(-30, 3)
        style(ax, r"Azimuth $\theta$ (" + DEG + ")", None if i else "Level (dB)", ttl)
        if i:
            ax.tick_params(labelleft=False)
        hh, ll = ax.get_legend_handles_labels()
        h += hh
        lb += ll
    from matplotlib.lines import Line2D
    h += [Line2D([], [], color=MAGENTA, lw=1.6, marker="o", ms=2.5)]
    lb += ["L1 deconvolution (7.5)"]
    fig.legend(h, lb, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), **LEG)
    fig.subplots_adjust(bottom=0.36)
    fig.savefig(FIG / "idea.pdf")
    plt.close(fig)
    # spurious peaks of the example above -20 dB, more than 2 deg from a reflector
    def spurious(x, z):
        nm = near_mask(z)
        pk = [i for i in range(1, M - 1) if x[i] > 0.01 * x.max() and x[i] >= x[i - 1] and x[i] >= x[i + 1]]
        return int(sum(1 for i in pk if not nm[i]))
    sp = {k: spurious(x, Z) for k, x in est.items()}
    for k in ("nom", "learned", "true"):
        X = fista_batch(Ks[k], nb["P_test"], 1500)
        sp["mean_" + k] = float(np.mean([spurious(x, z) for x, z in zip(X, nb["Z_test"])]))
    return sp, int(np.count_nonzero(Z))


# ------------------------------------------------------------------ section 2: where the real PSF departs
def fig_departs(nb):
    s, truth = nb["s"], nb["truth"]
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.3)
    # a) gain and phase errors at one frequency: the PSF of one reflector
    ax = fig.add_subplot(gs[0, 0])
    l = int(np.argmin(np.abs(TH - 0)))
    sens0 = dict(truth, c=np.zeros_like(truth["c"]))
    Kt = s.K(sens0)
    Kn = s.K(s.zero())
    ax.plot(TH, db(Kn[:, l]), color=GREY, lw=1.2, label="Identical microphones")
    ax.plot(TH, db(Kt[:, l]), color=MAGENTA, lw=1.2,
            label=fr"$\sigma_g = {SIG_G_DB:.1f}$ dB, $\sigma_\delta = {SIG_D_DEG:.0f}^\circ$")
    floor = 10 * np.log10((1 - np.exp(-np.radians(SIG_D_DEG) ** 2 - (np.log(10) / 20 * SIG_G_DB) ** 2)) / N)
    ax.axhline(floor, color=INK, lw=0.7, ls=":")
    ax.set_xlim(-90, 90)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_ylim(-40, 16)
    style(ax, r"Look direction $\theta_0$ (" + DEG + ")", "Level (dB)", "a) Gains and Phases")
    ax.legend(loc="upper left", ncol=1, **LEG)
    # b) position errors: the floor they add, over frequency, for a reflector at 60 deg (eRTIS, N = 32)
    ax = fig.add_subplot(gs[0, 1])
    f = np.linspace(10e3, 90e3, 200)
    for sp, col in ((0.1, MAGENTA), (0.3, TEAL), (0.5, AMBER)):
        sig = 2 * np.pi * f / sc.C * sp * 1e-3 * np.sin(np.radians(60))
        ax.plot(f / 1e3, 10 * np.log10((1 - np.exp(-sig ** 2)) / 32), color=col, lw=1.3,
                label=fr"$\sigma_{{\mathrm{{pos}}}} = {sp:.1f}$ mm")
    sig = np.radians(5.0)
    ax.axhline(10 * np.log10((1 - np.exp(-sig ** 2)) / 32), color=GREY, lw=1.0, ls="--",
               label=r"$\sigma_\delta = 5^\circ$")
    ax.axvspan(20, 80, color="#eeeeee", zorder=0)
    ax.set_xlim(10, 90)
    ax.set_ylim(-60, -8)
    style(ax, "Frequency $f$ (kHz)", "Floor (dB)", r"b) Positions, $\theta = 60^\circ$, $N = 32$")
    ax.legend(loc="upper left", ncol=2, columnspacing=0.8, **LEG)
    # c) the emitter: its directivity over the band
    ax = fig.add_subplot(gs[1, 0])
    th = np.linspace(-90, 90, 361)
    for fr, col in ((20e3, MAGENTA), (50e3, TEAL), (80e3, AMBER)):
        ax.plot(th, 10 * np.log10(emitter_power(th, fr)), color=col, lw=1.3, label=f"{fr / 1e3:.0f} kHz")
    ax.set_xlim(-90, 90)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_ylim(-19, 1)
    style(ax, r"Azimuth $\theta$ (" + DEG + ")", "Sensitivity $s$ (dB)", "c) Beam of the Emitter")
    ax.legend(loc="lower center", ncol=3, columnspacing=0.8, **LEG)
    # d) the emitter is not at the array center: apparent range shift over elevation
    ax = fig.add_subplot(gs[1, 1])
    ph = np.linspace(-60, 60, 241)
    for ez, col in ((40, MAGENTA), (20, TEAL), (0, GREY)):
        ax.plot(ph, -ez / 2 * np.sin(np.radians(ph)), color=col, lw=1.3, label=f"Emitter {ez} mm above")
    ax.axhspan(-10, 10, color="#eeeeee", zorder=0)
    ax.set_xlim(-60, 60)
    ax.set_xticks([-60, -30, 0, 30, 60])
    ax.set_ylim(-22, 30)
    style(ax, r"Elevation $\varphi$ (" + DEG + ")", "Range shift (mm)", "d) Offset of the Emitter")
    ax.legend(loc="upper right", ncol=1, **LEG)
    fig.savefig(FIG / "departs.pdf")
    plt.close(fig)
    l60 = int(np.argmin(np.abs(TH - 60)))
    side = np.abs(TH - TH[l]) > 12
    return dict(floor=floor, side_nom=10 * np.log10(np.mean(Kn[side, l]) / Kn[l, l]),
                side_true=10 * np.log10(np.mean(Kt[side, l]) / Kt[l, l]),
                floor_pos80=10 * np.log10((1 - np.exp(-(2 * np.pi * 80e3 / sc.C * 0.3e-3 * np.sin(np.radians(60))) ** 2))
                                          / 32),
                floor_pos20=10 * np.log10((1 - np.exp(-(2 * np.pi * 20e3 / sc.C * 0.3e-3 * np.sin(np.radians(60))) ** 2))
                                          / 32),
                em80=10 * np.log10(emitter_power(np.array([60.0]), 80e3)[0]),
                em20=10 * np.log10(emitter_power(np.array([60.0]), 20e3)[0]), l60=l60)


# ------------------------------------------------------------------ section 3: covariance
def fig_covariance(nb):
    s, truth, cov = nb["s"], nb["truth"], nb["cov"]
    fig = plt.figure(figsize=(7.2, 2.6))
    gs = fig.add_gridspec(1, 3, wspace=0.42)
    ax = fig.add_subplot(gs[0])
    i = np.arange(1, N + 1)
    ax.plot(i, np.degrees(truth["delta"]), "o", color=INK, ms=4, mfc="none", label="True")
    ax.plot(i, np.degrees(cov["delta"]), "x", color=MAGENTA, ms=5, mew=1.3, label="From the covariance")
    ax.set_xlim(0, N + 1)
    ax.set_ylim(-45, 105)
    style(ax, "Microphone $i$", r"Phase $\delta_i$ (" + DEG + ")", "a) Phases of the Microphones")
    ax.legend(loc="upper left", ncol=1, **LEG)
    ax = fig.add_subplot(gs[1])
    ns, ph, ga = nb["cov_curve"]
    ax.loglog(ns, ph, "o-", color=MAGENTA, ms=3.5, lw=1.3, label=r"Phase ($^\circ$)")
    ax.loglog(ns, ga, "s-", color=TEAL, ms=3.5, lw=1.3, label="Gain (dB)")
    ax.axhline(SIG_D_DEG, color=MAGENTA, lw=0.7, ls=":")
    ax.axhline(SIG_G_DB, color=TEAL, lw=0.7, ls=":")
    ax.set_ylim(0.08, 400)
    style(ax, "Snapshots", "Rms error", "b) Error Against Snapshots")
    ax.legend(loc="upper right", ncol=1, **LEG)
    # c) a gauge: a phase ramp over the array only moves the image
    ax = fig.add_subplot(gs[2])
    uy = np.linspace(-1, 1, 801)
    pb = ula()
    for ramp, col, lab in ((0.0, GREY, "No ramp"), (0.25, MAGENTA, "Phase ramp")):
        gr = np.exp(1j * 2 * np.pi * sc.F0 / sc.C * ramp * pb)
        v = np.exp(2j * np.pi * sc.F0 / sc.C * np.outer(pb, uy))
        w = np.ones(N) / N
        ax.plot(uy, db(np.abs((w * gr) @ v) ** 2), color=col, lw=1.3, label=lab)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-40, 16)
    style(ax, r"Direction cosine $u_y$", "Level (dB)", "c) Phase Ramp as a Gauge")
    ax.legend(loc="upper left", ncol=1, **LEG)
    fig.savefig(FIG / "covariance.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ section 4: images and motion
def fig_images(nb):
    """Three panels with one shared legend below them: with motion (magenta), without (teal), model, covariance,
    truth and twin, in the same colors in all panels."""
    from matplotlib.lines import Line2D
    s, truth = nb["s"], nb["truth"]
    fig = plt.figure(figsize=(7.2, 2.5))
    gs = fig.add_gridspec(1, 3, wspace=0.42)
    ax = fig.add_subplot(gs[0])
    for lg, col in ((nb["log8"], MAGENTA), (nb["log1"], TEAL)):
        ax.plot([x["it"] for x in lg], [100 * x["psf"] for x in lg], color=col, lw=1.3)
    ax.axhline(100 * nb["nom_err"]["psf"], color=GREY, lw=1.0, ls="--")
    ax.axhline(100 * nb["cov_err"]["psf"], color=AMBER, lw=1.2, ls="-.")
    ax.set_xlim(0, N_OUT)
    ax.set_ylim(0, None)
    style(ax, "Iteration", "PSF error (%)", "a) Error of the PSF Shape")
    ax = fig.add_subplot(gs[1])
    ax.plot(TH, 10 * np.log10(s.sens(truth)), color=INK, lw=0.9, ls=":")
    ax.plot(TH, 10 * np.log10(s.sens(nb["th8"])), color=MAGENTA, lw=1.3)
    ax.plot(TH, np.clip(10 * np.log10(s.sens(nb["th1"])), -30, 30), color=TEAL, lw=1.2)
    ax.axhline(0, color=GREY, lw=1.0, ls="--")
    ax.set_xlim(-90, 90)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_ylim(-16, 8)
    style(ax, r"Azimuth $\theta$ (" + DEG + ")", "Sensitivity $s$ (dB)", "b) Sensitivity Over Azimuth")
    ax = fig.add_subplot(gs[2])
    i = np.arange(1, N + 1)
    ax.plot(i, np.degrees(truth["delta"]), "o", color=INK, ms=4, mfc="none")
    ax.plot(i, np.degrees(nb["twin"]["delta"]), "s", color=GREY, ms=3.5, mfc="none")
    ax.plot(i, np.degrees(nb["th8"]["delta"]), "x", color=MAGENTA, ms=5, mew=1.3)
    ax.set_xlim(0, N + 1)
    style(ax, "Microphone $i$", r"Phase $\delta_i$ (" + DEG + ")", "c) Phases of the Microphones")
    h = [Line2D([], [], color=MAGENTA, lw=1.3, marker="x", ms=5, mew=1.3),
         Line2D([], [], color=TEAL, lw=1.2),
         Line2D([], [], color=GREY, lw=1.0, ls="--"),
         Line2D([], [], color=AMBER, lw=1.2, ls="-."),
         Line2D([], [], color=INK, lw=0.9, ls=":", marker="o", ms=4, mfc="none"),
         Line2D([], [], color=GREY, ls="none", marker="s", ms=3.5, mfc="none")]
    lb = [f"Learned with motion ({T_PING} pings per scene)", "Learned without motion (one ping per scene)",
          "Model (nominal array)", "Covariance of the raw signals", "True", "Twin array"]
    fig.legend(h, lb, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, **LEG)
    fig.savefig(FIG / "images.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ sections 5 and 6: the band, learned deconvolution
def broadband():
    rng = np.random.default_rng(1830)
    pb = ula()
    s = Sensor(pb, FB, np.ones(len(FB)), n_q=3)
    truth = true_array(rng, s, broadband=True)
    g = gains(truth)
    py = pb + truth["dp"]
    scenes = make_scenes(rng, N_SEQ_BB)
    seqs = [(snapshots_images(rng, py, g, e, GAMMAS, nsnap=NSNAP, snr_db=SNR_DB, freqs=FB, pbar=pb)[0], GAMMAS)
            for e in scenes]
    th, _, log = learn_sensor(s, seqs, n_out=200, learn=("a", "delta", "dp", "c"), truth=truth, log_every=10,
                              lr=dict(a=0.005, delta=0.01, dp=5e-6, c=0.02))
    out = dict(s=s, truth=truth, th=th, log=log, nom_err=errors(s, s.zero(), truth), seqs=seqs)
    out["K"] = dict(nom=s.K(s.zero()), learned=s.K(th), true=s.K(truth))
    P, NE, Z = test_set(rng, py, g, freqs=FB, pbar=pb)
    out["P_test"], out["NE"], out["Z_test"] = P, NE, Z
    return out


def unrolled(K, P, prm, Lk):
    """L layers of nonnegative ISTA with the learned PSF, each with its own step and threshold (prm [L, 2], logs)."""
    x = np.zeros_like(P)
    lam0 = np.max(P @ K, 1, keepdims=True)
    for ls, ll in prm:
        x = np.maximum(x - np.exp(ls) / Lk * ((x @ K.T - P) @ K + np.exp(ll) * lam0), 0)
    return x


def train_unrolled(bb, L):
    """Fit the 2 L knobs without ground truth: the estimate of ping t, turned by the known yaw, rendered through the
    learned PSF, must explain pings t, t + 1 and t + 2 (18.1)."""
    K = bb["K"]["learned"]
    Lk = np.linalg.norm(K, 2) ** 2
    P0, P1, D = [], [], []
    for P, g in bb["seqs"]:
        for t in range(len(g)):
            for d in range(3):
                if t + d < len(g):
                    P0.append(P[t])
                    P1.append(P[t + d])
                    D.append(int(round(g[t + d] - g[t])))
    P0, P1, D = np.array(P0), np.array(P1), np.array(D)
    nrm = np.sum(P1 ** 2)

    def loss(p):
        x = unrolled(K, P0, p.reshape(L, 2), Lk)
        tot = 0.0
        for d in np.unique(D):
            sel = D == d
            z = np.zeros_like(x[sel])
            if d > 0:
                z[:, :-d] = x[sel][:, d:]                       # the sensor turned left by d: theta -> theta - d
            else:
                z = x[sel]
            mask = np.ones(M, bool)
            if d > 0:
                mask[-d:] = False                               # directions that were not in view at ping t
            tot += np.sum(((z @ K.T - P1[sel])[:, mask]) ** 2)
        return tot / nrm
    x0 = np.tile([0.0, np.log(LAM_REL)], L)
    r = minimize(loss, x0, method="Powell", options=dict(maxfev=min(300 * L + 300, 2500), xtol=1e-3, ftol=1e-6))
    return r.x.reshape(L, 2), Lk


def learned_numbers(bb, cache, save):
    P, NE, Z, Ks = bb["P_test"], bb["NE"], bb["Z_test"], bb["K"]
    iters = np.array([1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 500, 1000])
    curves = {k: np.array([energy_near(fista_batch(Ks[k], P, n), NE) for n in iters]) for k in ("nom", "learned",
                                                                                              "true")}
    layers = np.array([1, 3, 5, 10, 20])
    un, knobs = [], cache.setdefault("knobs", {})
    for L in layers:
        if int(L) not in knobs:
            knobs[int(L)] = train_unrolled(bb, int(L))[0]
            save()
        prm = knobs[int(L)]
        Lk = np.linalg.norm(Ks["learned"], 2) ** 2
        un.append(energy_near(unrolled(Ks["learned"], P, prm, Lk), NE))
    un = np.array(un)
    das = energy_near(P, NE)
    return dict(iters=iters, curves=curves, layers=layers, un=un, das=das, knobs=knobs)


# ------------------------------------------------------------------ section 7: the eRTIS, from the projects
def fig_ertis():
    nums = json.loads((DATA / "sondec_spl_numbers.json").read_text())
    tab = json.loads((DATA / "sondec_spl_table.json").read_text())
    hard = json.loads((DATA / "lcbf_eval_hard_v2_summary.json").read_text())
    sw = nums["sweep"]
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.32)
    ax = fig.add_subplot(gs[0, 0])
    az = np.array(sw["az"])
    k85 = az <= 85                                          # the last point (88 deg) lies outside the learned prior
    ax.plot(az[k85], np.array(sw["true"])[k85], color=INK, lw=0.9, ls=":", label="True")
    ax.plot(az[k85], np.array(sw["learned"])[k85], "o-", color=MAGENTA, lw=1.3, ms=3, label="Learned")
    ax.plot(az[k85], np.array(sw["nominal"])[k85], color=GREY, lw=1.2, ls="--", label="Nominal")
    ax.set_xlim(0, 90)
    style(ax, r"Azimuth $\theta$ (" + DEG + ")", "Sensitivity (dB)", "a) Sensitivity Over Azimuth")
    ax.legend(loc="lower left", ncol=1, **LEG)
    ax = fig.add_subplot(gs[0, 1])
    w = sw["width"]
    for k, col, lab in (("proposed", MAGENTA, "Learned deconvolution"), ("DMAS3 + CF", TEAL, "DMAS3 with CF"),
                        ("DAS", GREY, "Delay-and-sum")):
        ax.plot(az, w[k], "o-", color=col, lw=1.3, ms=3, label=lab)
    ax.set_xlim(0, 90)
    ax.set_ylim(0, 48)
    style(ax, r"Azimuth $\theta$ (" + DEG + ")", r"$-6$ dB width (" + DEG + ")", "b) Width of an Echo")
    ax.legend(loc="upper left", ncol=1, **LEG)
    ax = fig.add_subplot(gs[1, 0])
    rows = [("DAS", "DAS", GREY), ("RL (nominal PSF)", "RL, nominal", GREY), ("CLEAN (nominal PSF)", "CLEAN, nominal", GREY),
            ("DMAS3+CF", "DMAS3+CF", TEAL), ("CLEAN (true PSF)", "CLEAN, true", AMBER), ("main", "Learned", MAGENTA)]
    vals = [100 * (tab[k]["E"] if isinstance(tab[k], dict) else tab[k]) for k, _, _ in rows]
    yy = np.arange(len(rows))
    ax.barh(yy, vals, color=[c for _, _, c in rows], height=0.65)
    for y, v in zip(yy, vals):
        ax.text(v + 1, y, f"{v:.0f}", va="center", fontsize=7)
    ax.set_yticks(yy)
    ax.set_yticklabels([lb for _, lb, _ in rows], fontsize=8)
    ax.set_xlim(0, 80)
    style(ax, "Energy near true echoes (%)", None, "c) Learned Deconvolution")
    ax = fig.add_subplot(gs[1, 1])
    rows2 = [("Full, B = 32", "Self-calibrated", TEAL), ("Nominal, B = 32", "Nominal", GREY),
             ("Oracle, B = 32", "True frontend", AMBER), ("Oracle + oracle dec., B = 32", "True everything", INK),
             ("DMAS3+CF", "DMAS3+CF", GREY)]
    vals2 = [100 * hard[k]["frac_near_truth"] for k, _, _ in rows2]
    yy = np.arange(len(rows2))
    ax.barh(yy, vals2, color=[c for _, _, c in rows2], height=0.65)
    for y, v in zip(yy, vals2):
        ax.text(v + 1, y, f"{v:.1f}", va="center", fontsize=7)
    ax.set_yticks(yy)
    ax.set_yticklabels([lb for _, lb, _ in rows2], fontsize=8)
    ax.set_xlim(0, 80)                                       # from 0, as panel c (Fable review)
    style(ax, "Energy near true echoes (%)", None, "d) Miscalibrated Sensor")
    fig.subplots_adjust(bottom=0.08, left=0.1)
    fig.savefig(FIG / "ertis.pdf")
    plt.close(fig)
    return nums, tab, hard


# ------------------------------------------------------------------ main
def main():
    FIG.mkdir(exist_ok=True)
    apply()
    L = []

    def cmd(n, v):
        v = str(v)
        if v.startswith("-") and v[1:2].isdigit():
            v = "$-$" + v[1:]
        L.append("\\newcommand{\\" + n + "}{" + v + "}")

    t0 = time.time()

    def tick(msg):
        print(f"[{time.time() - t0:6.1f} s] {msg}", file=sys.stderr, flush=True)
    nums, tab, hard = fig_ertis()
    tick("ertis")
    key = hashlib.md5((Path(sc.__file__).read_bytes() + SIM_VERSION.encode())).hexdigest()
    cache = {}
    if CACHE.exists():
        try:
            cache = pickle.loads(CACHE.read_bytes())
        except Exception:
            cache = {}
    if cache.get("key") != key:
        cache = {"key": key}

    def save():
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_bytes(pickle.dumps(cache))
    if "nb" not in cache:
        cache["nb"] = narrowband()
        save()
    nb = cache["nb"]
    tick("narrowband")
    sp, n_refl = fig_idea(nb)
    dep = fig_departs(nb)
    fig_covariance(nb)
    fig_images(nb)
    tick("narrowband figures")
    if "bb" not in cache:
        cache["bb"] = broadband()
        save()
    bb = cache["bb"]
    tick("broadband")
    lr = learned_numbers(bb, cache, save)
    tick("learned")

    cmd("nUla", N); cmd("dUla", f"{sc.D_ULA * 1e3:.2f}")
    cmd("sigG", f"{SIG_G_DB:.1f}"); cmd("sigD", f"{SIG_D_DEG:.0f}"); cmd("sigP", f"{SIG_P_MM:.1f}")
    cmd("aEm", f"{sc.A_EM * 1e3:.0f}")
    cmd("nSeq", N_SEQ); cmd("nSeqBb", N_SEQ_BB); cmd("tPing", T_PING); cmd("yawStep", f"{YAW_STEP:.0f}")
    cmd("nImg", N_SEQ * T_PING); cmd("nImgBb", N_SEQ_BB * T_PING)
    cmd("nSnap", NSNAP); cmd("snr", f"{SNR_DB:.0f}"); cmd("nOut", N_OUT)
    cmd("nSnapTot", nb["nsnap_total"])
    cmd("nRefl", n_refl)
    cmd("spNom", sp["nom"]); cmd("spLearned", sp["learned"])
    cmd("spMeanNom", f"{sp['mean_nom']:.1f}"); cmd("spMeanLearned", f"{sp['mean_learned']:.1f}")
    cmd("spMeanTrue", f"{sp['mean_true']:.1f}"); cmd("nTest", len(nb["P_test"]))
    # departs
    cmd("floorAB", f"{dep['floor']:.0f}")
    cmd("sideNom", f"{dep['side_nom']:.0f}"); cmd("sideTrue", f"{dep['side_true']:.0f}")
    cmd("floorPosEighty", f"{dep['floor_pos80']:.0f}"); cmd("floorPosTwenty", f"{dep['floor_pos20']:.0f}")
    cmd("emEighty", f"{dep['em80']:.0f}"); cmd("emTwenty", f"{dep['em20']:.1f}")
    # narrowband errors
    for key, nm in (("nom_err", "Nom"), ("cov_err", "Cov")):
        e = nb[key]
        cmd("ph" + nm, f"{e['phase_deg']:.1f}"); cmd("ga" + nm, f"{e['gain_db']:.1f}")
        cmd("psf" + nm, f"{100 * e['psf']:.0f}"); cmd("sens" + nm, f"{e['sens_db']:.1f}")
    for key, nm in (("log8", "Eight"), ("log1", "One")):
        e = nb[key][-1]
        cmd("ph" + nm, f"{e['phase_deg']:.0f}"); cmd("ga" + nm, f"{e['gain_db']:.1f}")
        cmd("psf" + nm, f"{100 * e['psf']:.0f}"); cmd("sens" + nm, f"{e['sens_db']:.1f}")
    cmd("twinPh", f"{errors(nb['s'], nb['twin'], nb['truth'])['phase_deg']:.0f}")
    ns, ph, ga = nb["cov_curve"]
    cmd("covPhSixteen", f"{ph[0]:.0f}"); cmd("covPhMax", f"{ph[-1]:.1f}"); cmd("covNsMax", ns[-1])
    cmd("covGaMax", f"{ga[-1]:.2f}")
    for k, nm in (("das", "Das"), ("nom", "Nom"), ("learned", "Learned"), ("learned1", "LearnedOne"),
                  ("true", "True")):
        cmd("enNb" + nm, f"{100 * nb['test'][k]:.0f}")
        if k in nb["test_lev"]:
            cmd("levNb" + nm, f"{nb['test_lev'][k]:.1f}")
    # broadband
    e0, e1 = bb["nom_err"], bb["log"][-1]
    cmd("psfBbNom", f"{100 * e0['psf']:.0f}"); cmd("psfBbLearned", f"{100 * e1['psf']:.0f}")
    cmd("sensBbNom", f"{e0['sens_db']:.1f}"); cmd("sensBbLearned", f"{e1['sens_db']:.1f}")
    cmd("posBbNom", f"{e0['pos_mm']:.2f}"); cmd("posBbLearned", f"{e1['pos_mm']:.2f}")
    cmd("phBbNom", f"{e0['phase_deg']:.0f}"); cmd("phBbLearned", f"{e1['phase_deg']:.0f}")
    cmd("fbN", len(FB))
    # learned deconvolution
    it = list(lr["iters"])
    for k, nm in (("nom", "Nom"), ("learned", "Learned"), ("true", "True")):
        for n, nn in ((10, "Ten"), (30, "Thirty"), (1000, "Thousand")):
            cmd("enBb" + nm + nn, f"{100 * lr['curves'][k][it.index(n)]:.0f}")
    for Ly, un in zip(lr["layers"], lr["un"]):
        cmd("enUn" + {1: "One", 3: "Three", 5: "Five", 10: "Ten", 20: "Twenty"}[int(Ly)], f"{100 * un:.0f}")
    cmd("enBbDas", f"{100 * lr['das']:.0f}")
    k10 = np.exp(lr["knobs"][10])
    cmd("unStepMax", f"{k10[:, 0].max():.0f}")
    # eRTIS, from the projects
    cmd("splDas", f"{100 * tab['DAS']['E']:.0f}"); cmd("splDmas", f"{100 * tab['DMAS3+CF']['E']:.0f}")
    cmd("splRlNom", f"{100 * tab['RL (nominal PSF)']['E']:.0f}"); cmd("splCleanNom", f"{100 * tab['CLEAN (nominal PSF)']['E']:.0f}")
    cmd("splCleanTrue", f"{100 * tab['CLEAN (true PSF)']['E']:.0f}"); cmd("splMain", f"{100 * tab['main']['E']:.0f}")
    cmd("splFrozen", f"{100 * tab['frozenfwd']['E']:.0f}"); cmd("splNoMotion", f"{100 * tab['nomotion']['E']:.0f}")
    sw = nums["sweep"]
    cmd("splSensTrue", f"{-sw['true'][sw['az'].index(85)]:.1f}")
    k85 = np.array(sw["az"]) <= 85                           # largest error of the learned sensitivity, 0 to 85 deg
    cmd("splSensErr", f"{np.abs(np.array(sw['learned'])[k85] - np.array(sw['true'])[k85]).max():.1f}")
    cmd("splCorr", f"{nums['psf_match']['learned']['dB_corr_mean']:.2f}")
    cmd("splCorrNom", f"{nums['psf_match']['nominal']['dB_corr_mean']:.2f}")
    wd = nums["widths_-6dB_deg"]
    cmd("splWdasZero", f"{wd['DAS']['0']:.0f}"); cmd("splWdasEighty", f"{wd['DAS']['80']:.0f}")
    cmd("splWpropZero", f"{wd['proposed']['0']:.0f}"); cmd("splWpropEighty", f"{wd['proposed']['80']:.0f}")
    for k, nm in (("Full, B = 32", "Full"), ("Nominal, B = 32", "Nominal"), ("Oracle, B = 32", "Oracle"),
                  ("Oracle + oracle dec., B = 32", "OracleDec"), ("DMAS3+CF", "Dmas"), ("DAS", "Das")):
        cmd("hard" + nm, f"{100 * hard[k]['frac_near_truth']:.1f}")
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
