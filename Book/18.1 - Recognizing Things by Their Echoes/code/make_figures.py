"""Figures and numbers for book chapter 19.1, "Recognizing Things by Their Echoes". Writes figures/*.pdf and figures/numbers.tex.

Everything is simulated, on a CPU, in a few minutes:
  1. message: echo spectra of four glint objects seen over +-30 deg of aspect, and the accuracy of a support vector
     machine against SNR for one tone, a 20 kHz band and the full eRTIS band of 20 to 80 kHz,
  2. classifiers: decision boundaries of a nearest class mean, a linear SVM, an RBF SVM and a small network on two
     features, and the accuracy of each against the number of training examples,
  3. modulation: the echo of a hand that swipes and that pushes, seen through one baffled receiver (spectral cues,
     after Laurijssen et al. 2023), and the envelope spectra of a healthy and two faulty bearings,
  4. aliasing: confusion of many similar objects and of an object with its mirror image.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from scipy.special import j1
from sklearn.neighbors import NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
C = 343.0
INK = "#252D32"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
F = np.arange(20e3, 80e3, 250.0) + 125.0       # fine frequency grid over the eRTIS band
NB = 12                                         # bands of 5 kHz
ASPECT = 45.0                                   # aspect angles uniform in +-45 deg
NUM = {}


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


def db(x):
    return 10 * np.log10(x)


def legend_below(fig, handles, labels, ncol, y=-0.02):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **LEG)


# ------------------------------------------------------------------ glint objects
MM = 1e-3
OBJECTS = {
    "One glint": [(0, 0, 1.0)],
    "Two glints, 8 mm": [(0, 0, 1.0), (8 * MM, 0, 0.7)],
    "Two glints, 12 mm": [(0, 0, 1.0), (12 * MM, 0, 0.7)],
    "Three glints": [(0, 0, 1.0), (6 * MM, 5 * MM, 0.7), (13 * MM, -4 * MM, 0.5)],
}


# one color per object, taken from parula, so that they differ from the good-to-bad colors of the result curves
OBJ_COLORS = dict(zip(OBJECTS, [tuple(0.8 * np.array(CMAP(v)[:3])) for v in (0.0, 0.3, 0.58, 0.8)]))


def pair(spacing):
    return [(0, 0, 1.0), (spacing, 0, 0.7)]


def mirror(obj):
    return [(x, -y, a) for x, y, a in obj]


def echo(obj, aspect, rng, f=F, jitter_db=1.5):
    """Transfer functions H(f) [n, F] of a glint constellation seen at aspect angles theta_a [n] (rad): every glint
    q at (x_q, y_q) adds A_q exp(+j 4 pi f (x_q cos theta_a + y_q sin theta_a) / c) (x towards the sonar,
    so a glint at larger x is closer and its echo arrives earlier). Glint amplitudes jitter by
    jitter_db (std, dB) from view to view."""
    aspect = np.atleast_1d(aspect)
    H = np.zeros((aspect.size, f.size), complex)
    for x, y, a in obj:
        aq = a * 10 ** (rng.normal(0, jitter_db, aspect.size) / 20)
        d = x * np.cos(aspect) + y * np.sin(aspect)
        H += aq[:, None] * np.exp(1j * 4 * np.pi * f[None, :] * d[:, None] / C)
    return H


def views(obj, n, rng, snr_db=20.0, level_db=3.0, aspect=None):
    """n noisy views: random aspect, random overall level (+-level_db, unknown range and size), complex noise per
    frequency bin at snr_db below the mean echo power. Returns |H|^2 [n, F]."""
    aspect = ASPECT if aspect is None else aspect
    H = echo(obj, np.deg2rad(rng.uniform(-aspect, aspect, n)), rng)
    H *= 10 ** (rng.uniform(-level_db, level_db, n)[:, None] / 20)
    s2 = sum(a ** 2 for _, _, a in obj) / 10 ** (snr_db / 10)
    H = H + np.sqrt(s2 / 2) * (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape))
    return np.abs(H) ** 2


def band_features(P, lo=20e3, hi=80e3, width=5e3):
    """Band energies e_n in dB with their mean removed (the shape of the spectrum, not its level)."""
    edges = np.arange(lo, hi + 1, width)
    e = np.stack([db(P[:, (F >= a) & (F < b)].mean(1)) for a, b in zip(edges[:-1], edges[1:])], 1)
    return e - e.mean(1, keepdims=True)


def tone_feature(P, f0=50e3):
    return db(P[:, [np.argmin(np.abs(F - f0))]])


def dataset(objs, n, rng, snr_db=20.0, aspect=None):
    P = np.concatenate([views(o, n, rng, snr_db, aspect=aspect) for o in objs])
    y = np.repeat(np.arange(len(objs)), n)
    return P, y


def svm():
    return make_pipeline(StandardScaler(), SVC(C=10, gamma="scale"))


# ------------------------------------------------------------------ figure 1: message
def fig_message(rng):
    objs = list(OBJECTS.values())
    names = list(OBJECTS.keys())
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 3.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
    off = [0, -15, -30, -45]
    for m, (o, nm) in enumerate(zip(objs, names)):
        P = views(o, 8, rng, snr_db=40, level_db=0)
        col = OBJ_COLORS[nm]
        for k in range(P.shape[0]):
            ax.plot(F / 1e3, db(P[k]) + off[m], color=col, lw=0.6, alpha=0.75)
        ax.text(81, off[m] + 1, nm, fontsize=8, va="center", color=col)
    ax.set_xlim(20, 100)
    ax.set_xticks([20, 40, 60, 80])
    ax.set_yticks([])
    ax.set_xlabel("Frequency $f$ (kHz)")
    ax.set_ylabel("Echo spectrum (dB, offset)")
    ax.set_title("a) Echo Spectra of Four Objects")

    snrs = np.arange(-10, 31, 5)
    sets = [("20 to 80 kHz, 12 bands", lambda P: band_features(P), MAGENTA),
            ("40 to 60 kHz, 4 bands", lambda P: band_features(P, 40e3, 60e3), TEAL),
            ("Level at 50 kHz", tone_feature, GREY)]
    acc = np.zeros((len(sets), snrs.size))
    for j, s in enumerate(snrs):
        Ptr, ytr = dataset(objs, 200, rng, s)
        Pte, yte = dataset(objs, 200, rng, s)
        for i, (_, fn, _) in enumerate(sets):
            acc[i, j] = svm().fit(fn(Ptr), ytr).score(fn(Pte), yte)
    for i, (lab, _, col) in enumerate(sets):
        bx.plot(snrs, 100 * acc[i], "-o", color=col, ms=4, label=lab)
    bx.axhline(25, color=GREY, ls=":", lw=1)
    bx.text(29, 21, "Chance", ha="right", va="top", color=GREY)
    bx.set_ylim(0, 105)
    bx.set_xlabel("SNR in each frequency bin (dB)")
    bx.set_ylabel("Correct (%)")
    bx.set_title("b) Recognition Rate for Three Feature Sets")
    bx.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=2, **LEG)   # below: inside it covered the curves
    fig.tight_layout()
    print_lines(fig).savefig(FIG / "message.pdf")
    plt.close(fig)
    i20 = np.where(snrs == 20)[0][0]
    num("accFullTwenty", 100 * acc[0, i20])
    num("accNarrowTwenty", 100 * acc[1, i20])
    num("accToneTwenty", 100 * acc[2, i20])
    num("accFullZero", 100 * acc[0, np.where(snrs == 0)[0][0]])
    num("accFullTen", 100 * acc[0, np.where(snrs == 10)[0][0]])
    # ripple periods of the two pairs, seen head on
    num("rippleEight", C / (2 * 8 * MM) / 1e3, "{:.1f}")
    num("rippleTwelve", C / (2 * 12 * MM) / 1e3, "{:.1f}")


# ------------------------------------------------------------------ figure 2: classifiers
def classifiers():
    return [("RBF support vector machine", lambda: svm(), MAGENTA),
            ("Small neural network (16 hidden units)",
             lambda: make_pipeline(StandardScaler(), MLPClassifier((16,), alpha=1e-3, max_iter=1500,
                                                                   random_state=0)), TEAL),
            ("Linear support vector machine",
             lambda: make_pipeline(StandardScaler(), LinearSVC(C=1.0, dual=True, max_iter=20000)), AMBER),
            ("Nearest class mean", lambda: NearestCentroid(), GREY)]


A_ASPECT = 20.0                                 # aspect range of the two-feature views of panel a


def fig_classifiers(rng):
    # a) two classes in a two-dimensional feature space: the 8 mm pair and the three glints, bands 25 and 45 kHz
    # one small panel per classifier: the region it gives to the pair (shaded) and its boundary, on the same views
    names = ["Two glints, 8 mm", "Three glints"]
    objs = [OBJECTS[n] for n in names]
    P, y = dataset(objs, 80, rng, 20, aspect=A_ASPECT)
    e = band_features(P)[:, [3, 10]]
    fig = plt.figure(figsize=(9.2, 3.9))
    outer = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.28, left=0.07, right=0.98, top=0.88, bottom=0.3)
    inner = outer[0, 0].subgridspec(2, 2, wspace=0.06, hspace=0.3)
    bx = fig.add_subplot(outer[0, 1])
    lo = np.percentile(e, 1, axis=0) - 0.8
    hi = np.percentile(e, 99, axis=0) + 0.8
    g0 = np.linspace(lo[0], hi[0], 300)
    g1 = np.linspace(lo[1], hi[1], 300)
    G0, G1 = np.meshgrid(g0, g1)
    G = np.c_[G0.ravel(), G1.ravel()]
    ls = {MAGENTA: "-", TEAL: "-", AMBER: "-", GREY: "--"}
    short = {MAGENTA: "RBF SVM", TEAL: "Neural network", AMBER: "Linear SVM", GREY: "Nearest class mean"}
    hs, labs = [], []
    order = [3, 2, 0, 1]                      # nearest class mean, linear, RBF, network: straight before curved
    clfs = classifiers()
    for k, i in enumerate(order):
        lab, mk, col = clfs[i]
        ax = fig.add_subplot(inner[k // 2, k % 2])
        z = mk().fit(e, y).predict(G).reshape(G0.shape)
        ax.contourf(G0, G1, z, levels=[-0.5, 0.5], colors=[col], alpha=0.12)
        ax.contour(G0, G1, z, levels=[0.5], colors=[col], linewidths=1.4, linestyles=ls[col])
        for c, nm in enumerate(names):
            ax.plot(e[y == c, 0], e[y == c, 1], "o", ms=2.2, color=OBJ_COLORS[nm], alpha=0.85, mew=0)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.text(0.5, 1.03, short[col], transform=ax.transAxes, ha="center", va="bottom", fontsize=8, color=INK)
        ax.grid(False)
        if k // 2 == 0:
            ax.set_xticklabels([])
        if k % 2 == 1:
            ax.set_yticklabels([])
    span = fig.add_subplot(outer[0, 0], zorder=-1)          # carries the title and the axis labels of the four
    span.set_frame_on(False)
    span.patch.set_visible(False)
    span.set_xticks([])
    span.set_yticks([])
    span.grid(False)
    span.set_title("a) Decision Boundaries in Two Features", pad=16)
    span.set_xlabel("Band 35 to 40 kHz, $z_4$ (dB)", labelpad=18)
    span.set_ylabel("Band 70 to 75 kHz, $z_{11}$ (dB)", labelpad=22)
    for i in [0, 1, 2, 3]:
        lab, _, col = clfs[i]
        hs.append(plt.Line2D([], [], color=col, ls=ls[col], lw=1.6))
        labs.append(lab)
    hs += [plt.Line2D([], [], marker="o", ls="", ms=4, color=OBJ_COLORS[n], mew=0) for n in names]
    labs += names

    # b) accuracy against training set size, four classes, twelve bands, 20 dB
    objs = list(OBJECTS.values())
    ntr = np.array([3, 5, 10, 20, 50, 100, 300])
    reps = 3
    acc = np.zeros((4, ntr.size, reps))
    Pte, yte = dataset(objs, 300, rng, 0)
    ete = band_features(Pte)
    for r in range(reps):
        Ptr, ytr = dataset(objs, ntr.max(), rng, 0)
        etr = band_features(Ptr)
        for j, n in enumerate(ntr):
            idx = np.concatenate([np.where(ytr == c)[0][:n] for c in range(4)])
            for i, (_, mk, _) in enumerate(classifiers()):
                acc[i, j, r] = mk().fit(etr[idx], ytr[idx]).score(ete, yte)
    for i, (lab, _, col) in enumerate(classifiers()):
        bx.semilogx(ntr, 100 * acc[i].mean(1), marker="o", color=col, ms=4, ls=ls[col])
    bx.axhline(25, color=GREY, ls=":", lw=1)
    hs.append(plt.Line2D([], [], color=GREY, ls=":", lw=1))
    labs.append("Chance")
    bx.set_ylim(0, 105)
    bx.set_xlabel("Training examples per class")
    bx.set_ylabel("Correct (%)")
    bx.set_title("b) Recognition Rate Versus Training Views")
    fig.legend(hs, labs, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, **LEG)
    print_lines(fig).savefig(FIG / "classifiers.pdf")
    plt.close(fig)
    m = 100 * acc.mean(2)
    num("accSvmFew", m[0, 1])
    num("accMeanFew", m[3, 1])
    num("accSvmMany", m[0, -1])
    num("accMlpMany", m[1, -1])
    num("accLinMany", m[2, -1])
    num("accMeanMany", m[3, -1])
    num("aspectA", A_ASPECT)
    num("nFew", ntr[1])
    num("nMany", ntr[-1])


# ------------------------------------------------------------------ figure 3: modulation (gestures, bearings)
AP = 6e-3            # piston radius of the baffled receiver (m)


def baffle(zeta, f):
    """Amplitude directivity of a baffled circular piston of radius AP: |2 J1(x) / x|, x = 2 pi f AP sin(zeta) / c."""
    x = 2 * np.pi * f * AP * np.sin(np.abs(zeta)) / C + 1e-9
    return np.abs(2 * j1(x) / x)


def gesture_map(theta, r, f):
    """Echo level (dB) per ping (rows) and frequency (columns) of a hand glint at azimuth theta (rad), range r (m),
    with an omnidirectional emitter and one baffled receiver (power: directivity squared, 40 log r spreading)."""
    return 20 * np.log10(baffle(theta[:, None], f[None, :])) - 40 * np.log10(r[:, None])


FR = 25.0            # shaft rate (Hz)
NBALL = 8            # balls
BR = 0.25            # ball to pitch diameter ratio
FO = NBALL / 2 * FR * (1 - BR)    # outer race fault frequency
FI = NBALL / 2 * FR * (1 + BR)    # inner race fault frequency
FN = 95.0            # impacts of a neighbor machine (interference)
FSB = 200e3          # sample rate of the bearing simulation
TB = 0.2             # record length (s)
NS = int(FSB * TB)
FB = np.fft.rfftfreq(NS, 1 / FSB)
F_RES, TAU_RES = 40e3, 0.15e-3      # structural resonance excited by every impact
BP = (FB > 30e3) & (FB < 50e3)       # analysis band


def resonance():
    return 1 / (1 / TAU_RES + 1j * 2 * np.pi * (FB - F_RES)) + 1 / (1 / TAU_RES + 1j * 2 * np.pi * (FB + F_RES))


RES = resonance()


def impacts(rate, rng, am=0.0):
    """Spectrum of a train of impacts at `rate` (Hz) with 1 % jitter, random amplitudes, an optional amplitude
    modulation by the shaft rotation (inner race), each impact ringing the resonance."""
    t, ts = rng.uniform(0, 1 / rate), []
    while t < TB:
        ts.append(t)
        t += (1 + rng.normal(0, 0.01)) / rate
    x = np.zeros(NS)
    for t in ts:
        x[int(t * FSB)] += rng.uniform(0.8, 1.2) * (1 + am * np.cos(2 * np.pi * FR * t))
    X = np.fft.rfft(x) * RES
    return X


def gauss(rng):
    X = (rng.standard_normal(FB.size) + 1j * rng.standard_normal(FB.size)) * RES
    return X


def bandpower(X):
    return np.sum(np.abs(X[BP]) ** 2)


def bearing_sources(cls, rng):
    """Source spectra: the bearing (healthy, outer race fault, inner race fault), three broadband machines, one
    neighbor machine with impacts at FN. All scaled to unit power in the analysis band."""
    if cls == 0:
        S = gauss(rng)
    elif cls == 1:
        S = impacts(FO, rng)
    else:
        S = impacts(FI, rng, am=0.8)
    srcs = [S] + [gauss(rng) for _ in range(3)] + [impacts(FN, rng)]
    return [X / np.sqrt(bandpower(X)) for X in srcs]


SRC_DIR = np.deg2rad([[15, -10], [-40, 5], [35, -15], [55, 20], [-20, 10]])   # (theta, varphi) of the sources
SRC_POW = np.array([1.0, 0.2, 0.2, 0.2, 0.4])                                  # relative powers of the noise


def delays(P, psi):
    """tau_i(psi) = (psi_y(i) + psi_z(i)) / c for microphones P [N, 2] = (p_y, p_z)."""
    th, ph = psi
    return (np.sin(th) * np.cos(ph) * P[:, 0] + np.sin(ph) * P[:, 1]) / C


def array_factors(P):
    """Delay-and-sum steered to the bearing: (1/N) sum_i exp(j 2 pi f (tau_i(psi_s) - tau_i(psi_0))) per source."""
    t0 = delays(P, SRC_DIR[0])
    return [np.mean(np.exp(1j * 2 * np.pi * FB[None, :] * (delays(P, d) - t0)[:, None]), 0) for d in SRC_DIR]


def envelope_spectrum(Y):
    """Envelope of the band-passed signal (analytic signal) and its spectrum up to 400 Hz, in dB, mean removed."""
    A = np.zeros(NS, complex)
    A[:FB.size][BP] = 2 * Y[BP]
    env = np.abs(np.fft.ifft(A))
    E = np.abs(np.fft.rfft(env - env.mean())) ** 2
    fm = np.fft.rfftfreq(NS, 1 / FSB)
    sel = (fm > 2) & (fm <= 400)
    e = db(E[sel] + 1e-30)
    return fm[sel], e - e.mean()


def bearing_record(srcs, afs, snr_db, n_mics, rng):
    """Beamformed (or single-microphone) spectrum. The bearing has unit power, the noise at one microphone has power
    10^(-snr/10): 70 % from the other machines (SRC_POW), 30 % sensor noise, which averages down by n_mics."""
    pn = 10 ** (-snr_db / 10)
    w = SRC_POW[1:] / SRC_POW[1:].sum() * 0.7 * pn
    Y = srcs[0] * afs[0]
    for X, a, p in zip(srcs[1:], afs[1:], w):
        Y = Y + np.sqrt(p) * X * a
    N0 = (rng.standard_normal(FB.size) + 1j * rng.standard_normal(FB.size))
    N0 *= np.sqrt(0.3 * pn / (np.sum(BP) * 2) / n_mics)
    return Y + N0


def ertis_mics():
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    return m - m.mean(0)


def envelope_display(cls, rng, n=10):
    """Envelope spectrum (dB, mean removed) averaged over n records at 30 dB, one microphone, for display."""
    afs = array_factors(ertis_mics()[:1])
    acc = 0
    for _ in range(n):
        fm, e = envelope_spectrum(bearing_record(bearing_sources(cls, rng), afs, 30, 1, rng))
        acc = acc + 10 ** (e / 10)
    e = db(acc / n)
    return fm, e - np.median(e)


def fig_modulation(rng):
    fig = plt.figure(figsize=(9.6, 3.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.12, left=0.07, right=0.98, bottom=0.34,
                          top=0.9)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    fg = np.linspace(20e3, 80e3, 241)
    t = np.linspace(0, 0.5, 101)
    sw = gesture_map(np.deg2rad(np.linspace(-45, 45, t.size)), np.full(t.size, 0.3), fg)
    pu = gesture_map(np.full(t.size, np.deg2rad(15)), 0.3 - 0.15 * np.sin(np.pi * t / 0.5), fg)
    for ax, m, ttl in [(axs[0], sw, "a) Swipe, Left to Right"), (axs[1], pu, "b) Push Toward the Sensor")]:
        im = ax.imshow((m - m.max()).T, origin="lower", aspect="auto", extent=[0, 0.5, 20, 80], cmap=CMAP,
                       vmin=-30, vmax=0, rasterized=True)
        ax.set_xlabel("Time $t$ (s)")
        ax.set_title(ttl)
        ax.grid(False)
    axs[0].set_ylabel("Frequency $f$ (kHz)")
    axs[1].set_yticklabels([])
    p0, p1 = axs[0].get_position(), axs[1].get_position()
    cax = fig.add_axes([p0.x0 + 0.08, 0.08, p1.x1 - p0.x0 - 0.16, 0.03])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Echo level re maximum (dB)", fontsize=9)

    sub = gs[0, 2].subgridspec(1, 1)
    ax = fig.add_subplot(sub[0, 0])
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.045, pos.y0, pos.width - 0.045, pos.height])
    cols = [GREY, MAGENTA, TEAL]
    labs = ["Healthy", "Outer race fault", "Inner race fault"]
    for cls in [0, 1, 2]:
        fm, e = envelope_display(cls, rng)
        ax.plot(fm, e - 25 * cls, color=cols[cls], lw=0.9, label=labs[cls])
    for f0 in [FR, FO, FI, FN]:
        ax.plot(f0, 28, "v", color=INK, ms=5, mfc=INK if f0 != FN else "none")
    ax.set_xlim(0, 400)
    ax.set_ylim(-70, 32)
    ax.set_yticks([])
    ax.set_xlabel("Modulation frequency $f_{\\mathrm{mod}}$ (Hz)")
    ax.set_ylabel("Envelope (dB, offset)")
    ax.set_title("c) Envelope Spectra of Bearings")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, **LEG)
    print_lines(fig).savefig(FIG / "modulation.pdf")
    plt.close(fig)
    num("fShaft", FR)
    num("fOuter", FO)
    num("fInner", FI)
    num("fNeighbor", FN)
    num("nBalls", NBALL)
    num("ballRatio", BR, "{:.2f}")
    num("pistonMm", AP * 1e3)
    num("nullEightyDeg", np.rad2deg(np.arcsin(3.8317 * C / (2 * np.pi * 80e3 * AP))))


# ------------------------------------------------------------------ figure 4: aliasing
def draw_objects(ax, objs, labs):
    """Top view of the glint objects in a 4 x 2 grid (x toward the sonar up the page, y to the left), glint area
    proportional to its amplitude, and an arrow toward the sonar."""
    sx, sy = 36.0, 28.0                            # mm between the objects
    for k, (o, lab) in enumerate(zip(objs, labs)):
        r, c = divmod(k, 2)
        cx, cy = c * sx, -r * sy
        xs = np.array([g[0] for g in o]) / MM
        ys = np.array([g[1] for g in o]) / MM
        a = np.array([g[2] for g in o])
        xs = xs - (xs.max() + xs.min()) / 2
        ax.scatter(cx - ys, cy + xs, s=22 * a ** 2, color=INK, zorder=3, lw=0)
        ax.text(cx + 8, cy, lab, ha="left", va="center", fontsize=8)
    ax.annotate("", xy=(sx / 2, 26), xytext=(sx / 2, 12), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1))
    ax.text(sx / 2 + 3, 19, "To the sonar", ha="left", va="center", fontsize=7, color=GREY)
    ax.set_xlim(-10, sx + 30)
    ax.set_ylim(-3 * sy - 12, 28)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("a) Objects, Seen From Above")


def fig_aliasing(rng):
    tri = OBJECTS["Three glints"]
    sp = np.arange(8, 19, 2) * MM
    objs = [pair(s) for s in sp] + [tri, mirror(tri)]
    labs = [f"{s / MM:.0f} mm" for s in sp] + ["T", "T$'$"]
    Ptr, ytr = dataset(objs, 300, rng, 20)
    Pte, yte = dataset(objs, 200, rng, 20)
    clf = svm().fit(band_features(Ptr), ytr)
    yp = clf.predict(band_features(Pte))
    K = len(objs)
    Cm = np.zeros((K, K))
    for a, b in zip(yte, yp):
        Cm[a, b] += 1
    Cm /= Cm.sum(1, keepdims=True)
    fig = plt.figure(figsize=(9.6, 3.5))
    gs = fig.add_gridspec(1, 5, width_ratios=[0.55, 0.13, 1, 0.05, 1.15], wspace=0.12, left=0.01, right=0.985,
                          top=0.9, bottom=0.25)
    ox, ax, cax, bx = [fig.add_subplot(gs[0, i]) for i in (0, 2, 3, 4)]
    bx.set_position(bx.get_position().translated(0.07, 0).expanded(0.94, 1.0))
    draw_objects(ox, objs, labs)
    im = ax.imshow(100 * Cm, cmap=CMAP, vmin=0, vmax=100)
    ax.set_xticks(range(K))
    ax.set_yticks(range(K))
    ax.set_xticklabels(labs, rotation=60, fontsize=8)
    ax.set_yticklabels(labs, fontsize=8)
    ax.set_xlabel("Decided class")
    ax.set_ylabel("True class")
    ax.set_title("b) Confusion Matrix")
    ax.grid(False)
    pa = ax.get_position()
    cax.set_position([pa.x1 + 0.01, pa.y0, 0.012, pa.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Share of views (%)", fontsize=9)

    steps = np.array([6, 4, 3, 2, 1.5, 1, 0.5]) * MM
    top1, nb1, ncl = [], [], []
    for st in steps:
        sp2 = np.arange(6 * MM, 24 * MM + 1e-6, st)
        ob = [pair(s) for s in sp2]
        Ptr, ytr = dataset(ob, 150, rng, 20)
        Pte, yte = dataset(ob, 100, rng, 20)
        yp = svm().fit(band_features(Ptr), ytr).predict(band_features(Pte))
        top1.append(np.mean(yp == yte))
        nb1.append(np.mean(np.abs(yp - yte) <= 1))
        ncl.append(len(ob))
    ncl = np.array(ncl)
    bx.plot(ncl, 100 * np.array(nb1), "-o", color=TEAL, ms=4, label="Correct or a neighbor")
    bx.plot(ncl, 100 * np.array(top1), "-o", color=MAGENTA, ms=4, label="Correct")
    bx.plot(ncl, 100 / ncl, ":", color=GREY, lw=1)
    bx.text(36, 6, "Chance", ha="right", va="bottom", color=GREY)
    bx.set_xscale("log")
    bx.set_xticks(ncl)
    bx.set_xticklabels([str(n) for n in ncl])
    bx.minorticks_off()
    bx.set_xlabel("Number of classes (pairs from 6 to 24 mm)")
    bx.set_ylabel("Correct (%)")
    bx.set_title("c) Recognition Versus Number of Classes")
    bx.set_ylim(-28, 104)                                     # room below the chance line for the legend
    bx.set_yticks([0, 20, 40, 60, 80, 100])
    bx.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=2, **LEG)
    print_lines(fig).savefig(FIG / "aliasing.pdf")
    plt.close(fig)
    num("accMirror", 100 * (Cm[-2, -2] + Cm[-1, -1]) / 2)
    num("accPairsDiag", 100 * np.mean(np.diag(Cm)[:-2]))
    num("ncFew", ncl[0])
    num("ncMany", ncl[-1])
    num("stepMany", steps[-1] / MM, "{:.1f}")
    num("topFew", 100 * top1[0])
    num("topMany", 100 * top1[-1])
    num("nbMany", 100 * nb1[-1])


# ------------------------------------------------------------------ numbers from Jan's projects and papers
def quoted_numbers():
    # Jansen and Steckel 2024 (IEEE Sensors): CNN on cochleograms, ten landmarks
    num("cnnLandmarks", "97.3")


def main():
    """Run all figures, or only those named on the command line (numbers of the others are kept in a cache)."""
    import json
    import time
    FIG.mkdir(exist_ok=True)
    apply()
    cache = HERE / "results" / "numbers.json"
    cache.parent.mkdir(exist_ok=True)
    if cache.exists():
        NUM.update(json.loads(cache.read_text()))
    figs = dict(message=fig_message, classifiers=fig_classifiers, modulation=fig_modulation,
                aliasing=fig_aliasing)
    for name in sys.argv[1:] or figs:
        t0 = time.time()
        figs[name](np.random.default_rng(20))
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)
        cache.write_text(json.dumps(NUM, indent=1))
    quoted_numbers()
    num("nBands", NB)
    num("aspectDeg", ASPECT)
    L = ["% generated by code/make_figures.py"]
    for n, v in NUM.items():
        L.append("\\newcommand{\\" + n + "}{" + v + "}")
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
