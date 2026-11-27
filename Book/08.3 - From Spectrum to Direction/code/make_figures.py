"""Figures and numbers for book note 12.3, "From Spectrum to Direction". Writes figures/*.pdf and figures/numbers.tex.

Spectral localization as Bayesian inference, built up from simple to complex (pebm-notes skill, section 1):
  1. the whole message (idea.pdf): two bare microphones leave a cone, two ears with pinnae give a spot,
  2. one ear, the horizontal plane, one frequency and then more (horizontal.pdf),
  3. the hemisphere: prior, likelihood and posterior (bayes.pdf),
  4. what makes it hard, an unknown echo spectrum (unknown.pdf: error against noise for four observers, error map),
  5. several echoes at once (overlap.pdf),
  6. head movements (movement.pdf),
  7. an array read the same way (array.pdf): the eRTIS, whose likelihood is the delay-and-sum energy.

Ears: the ERTF of Phyllostomus discolor (BEM on the micro-CT mesh, Bat ERTF Meshes dataset, Zenodo
10.5281/zenodo.23729269), |H| of both ears and of the nostril emitter, extracted by code/extract_ertf.py into
data/pdisc_ertf.npz. The template of a direction is the ERTF in dB, emitter times ear, in 31 bands from 30 to 90 kHz.

Observation model (log domain, dB, per ear and band): g = h(psi) + e + n, with h(psi) the template, e the echo spectrum
(common to both ears and to consecutive pings) and n white Gaussian noise of standard deviation sigma_g. The echo
spectrum is Gaussian with covariance Sigma_e = sigma_a^2 11^T + sigma_s^2 K (an unknown level plus a smooth unknown
shape, squared-exponential correlation over frequency). The ideal observer evaluates the marginal likelihood
N(g; h(psi), C), with C = Sigma_e (shared blocks) + sigma_g^2 I, times a prior, and takes the MAP direction.

Notation as in the skill: direction psi = (theta, varphi), azimuth positive to the left, elevation positive up, unit
vector u(psi), N microphones at (0, p_y(i), p_z(i)), steering vector v(psi), delay-and-sum. Arrays in the code are
[az, el] on the frontal hemisphere (2.5 deg grid), as common/laeap.py expects.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from laeap import disk, from_azel, laeap_xy  # noqa: E402
from frames import layout_axes  # noqa: E402
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"
DEG = r"$^\circ$"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)

C = 343.0
F_LO, F_HI, F_STEP = 30e3, 90e3, 2e3       # analysis bands of the bat ear
SIG_A, SIG_S, ELL_F = 20.0, 6.0, 15e3       # echo spectrum prior: level (dB), shape (dB), correlation length (Hz)
SIG_G = 6.0                                  # default noise in the log spectrum (dB)
SIG_SHOW = 9.0                               # noise of the example maps (Jan, 8.3 review v1: larger uncertainty)
GAMMA = 20.0                                 # head turn between two pings (deg)
VMIN = -40
rng = np.random.default_rng(123)
UNKNOWN_RES = {}                             # Monte Carlo curves of fig_unknown, reused by fig_movement

PSI1 = (20.0, -10.0)                         # the echo of the running example (theta, varphi), deg
PSI_PRIOR, SIG_PRIOR = (30.0, -15.0), 15.0   # prior from the previous ping: center and angular width (deg)
PSI2, DR2, A2_DB = (10.0, 20.0), 0.02, 0.0  # second echo: direction, extra range (m), level relative to the first


# ------------------------------------------------------------------------------------------------- data
def load():
    d = np.load(HERE / "data" / "pdisc_ertf.npz")
    return {k: d[k] for k in d.files}


D = load()
F_ALL = D["f"]
BAND = (F_ALL >= F_LO - 1) & (F_ALL <= F_HI + 1)
FB = F_ALL[BAND]                             # 31 bands
NF = len(FB)
AZ_ALL, EL = D["az"], D["el"]
FRONT = np.flatnonzero((AZ_ALL >= -90 - 1e-6) & (AZ_ALL <= 90 + 1e-6))
AZ = AZ_ALL[FRONT]
STEP = AZ[1] - AZ[0]
NA, NE = len(AZ), len(EL)
AZG, ELG = np.meshgrid(AZ, EL, indexing="ij")          # [az, el]


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-12))


def ertf_db(ear, shift=0.0):
    """Template h(psi) in dB, emitter times ear, [az, el, band], for a head turned left by `shift` deg
    (a reflector at head azimuth theta is then seen at theta - shift)."""
    k = int(round(shift / STEP))
    idx = FRONT - k
    H = D[ear][:, idx][:, :, BAND] * D["em"][:, idx][:, :, BAND]     # [el, az, f]
    return db(H).transpose(1, 0, 2)


TL, TR = ertf_db("left"), ertf_db("right")
TL_T, TR_T = ertf_db("left", GAMMA), ertf_db("right", GAMMA)


def unit(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.stack(np.broadcast_arrays(np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)), -1)


UG = unit(AZG, ELG).reshape(-1, 3)                      # hypotheses, [NA*NE, 3]
LOG_COS = np.log(np.maximum(np.cos(np.radians(ELG)).ravel(), 1e-9))   # uniform prior on the sphere


def gidx(az, el):
    return int(np.argmin(abs(AZ - az))), int(np.argmin(abs(EL - el)))


def flat(i, j):
    return i * NE + j


# ------------------------------------------------------------------------------------------------- the observer
def sigma_e(level=True, shape=True, nblk=1):
    """Covariance of the echo spectrum in dB, shared by nblk blocks (ears or pings)."""
    S = np.zeros((NF, NF))
    if level:
        S += SIG_A ** 2
    if shape:
        S += SIG_S ** 2 * np.exp(-0.5 * ((FB[:, None] - FB[None, :]) / ELL_F) ** 2)
    return np.kron(np.ones((nblk, nblk)), S)


def draw_echo(level=True, shape=True, n=1):
    S = sigma_e(level, shape) + 1e-9 * np.eye(NF)
    return rng.multivariate_normal(np.zeros(NF), S, size=n)


class Observer:
    """Ideal observer with Gaussian echo spectrum prior: log p(g | psi) = -1/2 (g - h)^T C^-1 (g - h) + const."""

    def __init__(self, templates, sig_g, level=True, shape=True):
        self.T = np.concatenate([t.reshape(NA * NE, NF) for t in templates], 1)      # [M, nblk*NF]
        nb = len(templates)
        Cm = sigma_e(level, shape, nb) + sig_g ** 2 * np.eye(nb * NF)
        self.W = np.linalg.inv(np.linalg.cholesky(Cm))                               # whitening
        self.Tw = self.T @ self.W.T
        self.T2 = np.sum(self.Tw ** 2, 1)

    def loglik(self, g):
        """g [n, nblk*NF] -> log-likelihood [n, M]."""
        gw = g @ self.W.T
        return -0.5 * (np.sum(gw ** 2, 1)[:, None] + self.T2[None, :] - 2 * gw @ self.Tw.T)


def observe(templates, idx, sig_g, level=True, shape=True, n=1):
    """Noisy log spectra for true hypothesis indices idx [n]: g = h(psi) + e (shared) + noise."""
    nb = len(templates)
    e = draw_echo(level, shape, n) if (level or shape) else np.zeros((n, NF))
    out = []
    for t in templates:
        out.append(t.reshape(NA * NE, NF)[idx] + e + sig_g * rng.standard_normal((n, NF)))
    return np.concatenate(out, 1) if nb > 1 else out[0]


def angle(u1, u2):
    return np.degrees(np.arccos(np.clip(np.sum(u1 * u2, -1), -1, 1)))


def post_db(ll, prior=None):
    lp = ll + (LOG_COS if prior is None else prior)
    lp = lp - lp.max()
    return (10 * lp / np.log(10)).reshape(NA, NE)


def mc_error(templates, sig_g, level, shape, idx):
    obs = Observer(templates, sig_g, level, shape)
    g = observe(templates, idx, sig_g, level, shape, len(idx))
    ll = obs.loglik(g) + LOG_COS[None, :]
    est = np.argmax(ll, 1)
    return angle(UG[est], UG[idx])


def cap_indices(n, zeta_max=60.0):
    """n random hypotheses (on the grid) drawn uniformly over the cap of off-axis angle <= zeta_max."""
    zeta = np.degrees(np.arccos(UG[:, 0]))
    ok = np.flatnonzero(zeta <= zeta_max)
    w = np.exp(LOG_COS[ok]); w /= w.sum()                  # area of each grid cell ~ cos(el)
    return rng.choice(ok, size=n, p=w)


# ------------------------------------------------------------------------------------------------- arrays
def pair_pos():
    """The two ear canal entrances as bare microphones, (x, y, z) in m, centered."""
    p = np.stack([D["ear_left"], D["ear_right"]])
    return p - p.mean(0)


def ertis_pos():
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    m = m - m.mean(0)
    return np.column_stack([np.zeros(len(m)), m])


def array_loglik(pos, freqs, idx, snr, n=1):
    """Unknown complex echo amplitude per band, white noise: log p(x | psi) = sum_f |v^H x_f|^2 / (N sigma_n^2).
    Signals for the true hypothesis idx, per-band, per-microphone SNR `snr` (power ratio). Returns [n, M]."""
    Nm = len(pos)
    ph = 2 * np.pi * freqs[:, None, None] / C * (UG @ pos.T)[None]                  # [F, M, N]
    V = np.exp(1j * ph)
    s = (rng.standard_normal((n, len(freqs))) + 1j * rng.standard_normal((n, len(freqs)))) / np.sqrt(2)
    sig_n = 1 / np.sqrt(snr)
    x = s[:, :, None] * V[None, :, idx[0] if np.ndim(idx) else idx, :] \
        + sig_n * (rng.standard_normal((n, len(freqs), Nm)) + 1j * rng.standard_normal((n, len(freqs), Nm))) / np.sqrt(2)
    y = np.einsum("fmn,kfn->kfm", V.conj(), x)                                       # v^H x per band
    return np.sum(np.abs(y) ** 2, 1) / (Nm * sig_n ** 2)


def array_mc(pos, freqs, snr, n):
    """Mean angular error of the MAP direction (uniform prior on the sphere) over n echoes from the cap."""
    Nm = len(pos)
    V = np.exp(1j * 2 * np.pi * freqs[:, None, None] / C * (UG @ pos.T)[None])        # [F, M, N]
    sig_n = 1 / np.sqrt(snr)
    err = []
    for k in cap_indices(n):
        s = (rng.standard_normal(len(freqs)) + 1j * rng.standard_normal(len(freqs))) / np.sqrt(2)
        x = s[:, None] * V[:, k, :] + sig_n * (rng.standard_normal((len(freqs), Nm))
                                               + 1j * rng.standard_normal((len(freqs), Nm))) / np.sqrt(2)
        ll = np.sum(np.abs(np.einsum("fmn,fn->fm", V.conj(), x)) ** 2, 0) / (Nm * sig_n ** 2)
        err.append(angle(UG[np.argmax(ll + LOG_COS)], UG[k]))
    return float(np.mean(err))


# ------------------------------------------------------------------------------------------------- drawing
def mark(ax, az, el, kind="true"):
    x, y = laeap_xy(az, el)
    if kind == "true":
        ax.plot(x, y, "^", ms=5, mfc=INK, mec="w", mew=0.6, zorder=5)
    elif kind == "second":
        ax.plot(x, y, "^", ms=5, mfc="none", mec="w", mew=1.0, zorder=5)
    else:
        ax.plot(x, y, "o", ms=6.5, mfc="none", mec="w", mew=0.8, zorder=5)


def map_disk(ax, M, title, vmin=VMIN, vmax=0, cmap=CMAP):
    X, Y, img = from_azel(M, AZ, EL, n=301)
    im = disk(ax, X, Y, img, vmin, vmax, cmap)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_anchor("N")                    # discs top-aligned in their row: titles level, no gap above the disc
    return im


def map_est(ax, P):
    i, j = np.unravel_index(np.argmax(P), P.shape)
    mark(ax, AZ[i], EL[j], "map")
    return AZ[i], EL[j]


def colorbar(fig, im, host, label="dB", ref=None, ticks=None):
    """Color bar in the slot `host`, as tall as the disc `ref` when given (figure pass 2026-11-24; the disc of
    radius sqrt 2 fills 0.962 of its +-1.47 box)."""
    host.axis("off")
    if ref is not None:
        ref.apply_aspect()
        p, hp = ref.get_position(), host.get_position()
        host.set_position([hp.x0, p.y0 + 0.019 * p.height, hp.width, 0.962 * p.height])
        cax = host.inset_axes([0, 0, 1, 1])
    else:
        cax = host.inset_axes([0, 0.18, 1, 0.64])
    cb = fig.colorbar(im, cax=cax, ticks=ticks); cb.ax.set_title(label, fontsize=8); cb.ax.tick_params(labelsize=7)
    return cb


def align_titles(axes):
    """Titles of `axes` at one height: every panel top-aligned in its grid cell, so that the titles sit level right
    above their panels (figure spacing pass 2026-11-24, replacing titles lifted above the shorter panels)."""
    for a in axes:
        a.set_anchor("N")


def under(axes, gap=0.03):
    """Figure point (x, y) centered under `axes` (after their aspect is applied), `gap` (figure units) below them."""
    for a in axes:
        a.apply_aspect()
    ps = [a.get_position() for a in axes]
    return (min(p.x0 for p in ps) + max(p.x1 for p in ps)) / 2, min(p.y0 for p in ps) - gap


def disk_legend(fig, y=-0.02, second=False, x=0.5, axes=None):
    h = [Line2D([], [], ls="", marker="^", ms=7, mfc=INK, mec=INK, label="True direction"),
         Line2D([], [], ls="", marker="o", ms=7, mfc="none", mec=INK, mew=1.2, label="MAP estimate")]
    if second:
        h.insert(1, Line2D([], [], ls="", marker="^", ms=7, mfc="none", mec=INK, label="Second echo"))
    if axes is not None:                  # close under the discs it belongs to
        x, y = under(axes)
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(x, y), ncol=len(h), **LEG)


# ------------------------------------------------------------------------------------------------- figures
def fig_idea(num):
    i1, j1 = gidx(*PSI1)
    k1 = flat(i1, j1)
    snr = (20 / np.log(10) / np.sqrt(2) / SIG_G) ** 2
    num["snrBand"] = int(round(10 * np.log10(snr)))          # rounded: the approximation does not hold here
    snr_show = (20 / np.log(10) / np.sqrt(2) / SIG_SHOW) ** 2       # same SNR as the ears of panel b
    pp = pair_pos()
    num["earDist"] = 1e3 * np.linalg.norm(pp[0] - pp[1])
    llp = array_loglik(pp, FB, k1, snr_show)[0]
    Pp = post_db(llp)
    obs = Observer([TL, TR], SIG_SHOW)
    g = observe([TL, TR], np.array([k1]), SIG_SHOW)
    Pb = post_db(obs.loglik(g)[0])
    fig = plt.figure(figsize=(7.2, 2.7))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.05, 0.5, 1.45], wspace=0.12, bottom=0.2, top=0.88)
    ax = fig.add_subplot(gs[0]); im = map_disk(ax, Pp, "a) Bare Microphones")
    mark(ax, *PSI1); map_est(ax, Pp)
    ax = fig.add_subplot(gs[1]); map_disk(ax, Pb, "b) Ears With Pinnae")
    mark(ax, *PSI1); ea = map_est(ax, Pb)
    num["ideaErr"] = angle(unit(*ea), unit(*PSI1))
    colorbar(fig, im, fig.add_subplot(gs[2]), "dB", ref=ax)
    disk_legend(fig, axes=fig.axes[:2])                   # under the two discs, clear of panel c
    ax = fig.add_subplot(gs[4])
    fk = FB / 1e3
    gl, gr = g[0, :NF], g[0, NF:]
    off = np.mean(gl - TL[i1, j1])
    l1, = ax.plot(fk, TL[i1, j1], color=MAGENTA, lw=1.4)
    l2, = ax.plot(fk, TR[i1, j1], color=TEAL, lw=1.4)
    m1, = ax.plot(fk, gl - off, "o", color=MAGENTA, ms=2.8, mfc="none", mew=0.8)
    m2, = ax.plot(fk, gr - off, "s", color=TEAL, ms=2.8, mfc="none", mew=0.8)
    lo = min(np.min(gl - off), np.min(gr - off), TL[i1, j1].min(), TR[i1, j1].min())
    hi = max(np.max(gl - off), np.max(gr - off), TL[i1, j1].max(), TR[i1, j1].max())
    ax.set_ylim(lo - 4, hi + 0.45 * (hi - lo))
    ax.set_xlabel("Frequency $f$ (kHz)", fontsize=8); ax.set_ylabel("Level (dB)", fontsize=8)
    ax.tick_params(labelsize=7); ax.set_xlim(28, 92)
    ax.set_title("c) Spectra at the Two Ears", fontsize=9, loc="left")
    ax.legend([(l1, m1), (l2, m2)], ["Left ear", "Right ear"], loc="upper right", ncol=1,
              borderaxespad=0.2, handler_map={tuple: HandlerTuple(ndivide=None)},
              **{**LEG, "handlelength": 2.4})
    align_titles([fig.axes[0], fig.axes[1], ax])
    fig.savefig(FIG / "idea.pdf"); plt.close(fig)


def fig_horizontal(num):
    j0 = gidx(0, 0)[1]
    sel = [40e3, 60e3, 80e3]
    ks = [int(np.argmin(abs(FB - f))) for f in sel]
    th1 = PSI1[0]
    i1 = gidx(th1, 0)[0]
    sg = 3.0
    num["sigH"] = sg
    h = TL[:, j0, :]                                                         # [az, band]
    g = h[i1] + sg * rng.standard_normal(NF)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.35), gridspec_kw=dict(wspace=0.28))
    ax = axs[0]
    for k, c in zip(ks, [MAGENTA, TEAL, AMBER]):
        ax.plot(AZ, h[:, k] - h[:, k].max(), color=c, lw=1.4, label=f"{FB[k] / 1e3:.0f} kHz")
    ax.axvline(th1, color=INK, lw=0.8, ls="--")
    ax.set_xlim(-90, 90); ax.set_ylim(-40, 2); ax.set_xticks(range(-90, 91, 30))
    ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)", fontsize=8); ax.set_ylabel("ERTF, left ear (dB)", fontsize=8)
    ax.tick_params(labelsize=7); ax.set_title("a) One Ear, Horizontal Plane", fontsize=9, loc="left")
    ax.legend(loc="upper left", ncol=1, borderaxespad=0.2, labelspacing=0.25, **LEG)
    ax = axs[1]
    cases = [("All 31 bands", np.arange(NF), MAGENTA), ("Three bands", np.array(ks), TEAL),
             ("One band (60 kHz)", np.array([ks[1]]), GREY)]
    for lab, kk, c in cases:
        ll = -0.5 * np.sum((g[kk][None] - h[:, kk]) ** 2, 1) / sg ** 2
        L = np.exp(ll - ll.max())
        ax.plot(AZ, L, color=c, lw=1.4, label=lab)
        if lab.startswith("One"):
            pk = np.flatnonzero((L[1:-1] > L[:-2]) & (L[1:-1] >= L[2:]) & (L[1:-1] > 0.5)) + 1
            num["onePeaks"] = len(pk)
        if lab.startswith("All"):
            num["allEst"] = AZ[np.argmax(L)]
    ax.axvline(th1, color=INK, lw=0.8, ls="--")
    ax.set_xlim(-90, 90); ax.set_ylim(0, 1.42); ax.set_xticks(range(-90, 91, 30))
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])                  # room for the legend above the curves
    ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)", fontsize=8); ax.set_ylabel("Likelihood (normalized)", fontsize=8)
    ax.tick_params(labelsize=7); ax.set_title(r"b) Likelihood of $\theta$", fontsize=9, loc="left")
    ax.legend(loc="upper left", ncol=1, borderaxespad=0.2, labelspacing=0.25, **LEG)
    num["thOne"] = th1
    fig.savefig(FIG / "horizontal.pdf"); plt.close(fig)


def fig_bayes(num):
    i1, j1 = gidx(*PSI1); k1 = flat(i1, j1)
    u0 = unit(*PSI_PRIOR)
    lprior = LOG_COS + (UG @ u0 - 1) / np.radians(SIG_PRIOR) ** 2
    obs = Observer([TL], SIG_G)
    best = None
    for _ in range(400):                      # a realization whose likelihood has a strong second mode
        g = observe([TL], np.array([k1]), SIG_G)
        ll = obs.loglik(g)[0]
        Pl = post_db(ll); Pp = post_db(ll, lprior)
        el = angle(UG[np.argmax(Pl)], UG[k1]); ep = angle(UG[np.argmax(Pp)], UG[k1])
        if el > 20 and ep < 8:
            best = (Pl, Pp, el, ep); break
    if best is None:
        best = (Pl, Pp, el, ep)
    Pl, Pp, el, ep = best
    num["bayesErrLik"], num["bayesErrPost"] = el, ep
    Ppr = post_db(np.zeros_like(LOG_COS), lprior)
    fig = plt.figure(figsize=(7.2, 2.3))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.05], wspace=0.08)
    titles = ["a) Prior", "b) Likelihood", "c) Posterior"]
    for c, (P, t) in enumerate(zip([Ppr, Pl, Pp], titles)):
        ax = fig.add_subplot(gs[c]); im = map_disk(ax, P, t)
        mark(ax, *PSI1)
        if c > 0:
            map_est(ax, P)
    colorbar(fig, im, fig.add_subplot(gs[3]), ref=ax)
    disk_legend(fig, axes=fig.axes[:3])
    num["sigPrior"] = SIG_PRIOR
    num["sigPriorRad"] = f"{np.radians(SIG_PRIOR):.2f}"
    fig.savefig(FIG / "bayes.pdf"); plt.close(fig)


def fig_unknown(num):
    sigs = np.array([1, 2, 4, 6, 8, 10, 12])
    n = 600
    cases = [("Two ears, known echo spectrum", [TL, TR], False, False, MAGENTA),
             ("Two ears, unknown echo spectrum", [TL, TR], True, True, TEAL),
             ("One ear, unknown level only", [TL], True, False, AMBER),
             ("One ear, unknown echo spectrum", [TL], True, True, GREY)]
    res = {}
    for lab, T, lv, sh, c in cases:
        res[lab] = [np.mean(mc_error(T, s, lv, sh, cap_indices(n))) for s in sigs]
    keys = ["binKnown", "binUnk", "monLevel", "monUnk"]
    k3 = int(np.flatnonzero(sigs == SIG_G)[0])
    for key, (lab, *_r) in zip(keys, cases):
        num[key + "Err"] = res[lab][k3]
    UNKNOWN_RES.update(res)                   # fig_movement reuses the two one-ping curves (one value per case)
    # error map, two ears, unknown spectrum, at sigma_g = SIG_G
    obs = Observer([TL, TR], SIG_G)
    ii, jj = np.meshgrid(np.arange(0, NA, 2), np.arange(0, NE, 2), indexing="ij")
    idx = flat(ii, jj).ravel()
    nrep = 24
    err = np.zeros((len(idx), nrep))
    for r in range(nrep):
        g = observe([TL, TR], idx, SIG_G, n=len(idx))
        est = np.argmax(obs.loglik(g) + LOG_COS[None], 1)
        err[:, r] = angle(UG[est], UG[idx])
    E = np.mean(err, 1).reshape(ii.shape)
    zeta = np.degrees(np.arccos(UG[idx, 0])).reshape(ii.shape)
    num["mapErrCenter"] = np.median(E[zeta <= 30])
    num["mapErrEdge"] = np.median(E[zeta >= 60])
    fig = plt.figure(figsize=(7.2, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 0.05], wspace=0.25)
    ax = fig.add_subplot(gs[0])
    for lab, T, lv, sh, c in cases:
        ax.plot(sigs, res[lab], "o-", color=c, ms=3.5, lw=1.4, label=lab)
    ax.set_ylim(0, 52); ax.set_xlim(0, 12.5); ax.set_xticks(range(0, 13, 2)); ax.set_xlabel(r"Noise in the spectrum $\sigma_{\mathcal{L}}$ (dB)", fontsize=8)
    ax.set_ylabel("Mean angular error ($^\\circ$)", fontsize=8); ax.tick_params(labelsize=7)
    ax.set_title("a) Error Against Noise", fontsize=9, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, **LEG)
    ax = fig.add_subplot(gs[1])
    X, Y, img = from_azel(np.log10(np.maximum(E, 0.5)), AZ[::2], EL[::2], n=301, nearest=True)
    im = disk(ax, X, Y, img, np.log10(0.5), np.log10(60), CMAP)
    ax.set_title("b) Error per Direction", fontsize=9, loc="left")
    ax.set_anchor("N")
    cb = colorbar(fig, im, fig.add_subplot(gs[2]), "", ref=ax, ticks=np.log10([1, 3, 10, 30]))
    cb.ax.set_yticklabels(["1", "3", "10", "30"])
    cb.set_label(r"Mean error ($^\circ$)", fontsize=8, labelpad=2)
    align_titles([fig.axes[0], ax])
    print_lines(fig).savefig(FIG / "unknown.pdf"); plt.close(fig)
    num["nMC"] = n
    num["sigA"], num["sigS"], num["ellF"] = SIG_A, SIG_S, ELL_F / 1e3


def fig_overlap(num):
    i1, j1 = gidx(*PSI1); i2, j2 = gidx(*PSI2)
    dt = 2 * DR2 / C
    num["dtTwo"], num["rippleTwo"], num["drTwo"] = dt * 1e6, 1 / dt / 1e3, DR2 * 1e2
    a2 = 10 ** (A2_DB / 20)
    sg = SIG_SHOW                                          # the observer expects this noise
    out = []
    for T in (TL, TR):
        h1 = 10 ** (T[i1, j1] / 20); h2 = 10 ** (T[i2, j2] / 20)
        mix = np.abs(h1 + a2 * h2 * np.exp(-2j * np.pi * FB * dt))
        out.append(db(mix))
    g1 = np.concatenate([TL[i1, j1], TR[i1, j1]])          # noise-free, so that only the overlap matters
    g2 = np.concatenate(out)
    obs = Observer([TL, TR], sg)
    P1 = post_db(obs.loglik(g1[None])[0]); P2 = post_db(obs.loglik(g2[None])[0])
    i, j = np.unravel_index(np.argmax(P2), P2.shape)
    num["twoErr"] = angle(unit(AZ[i], EL[j]), unit(*PSI1))
    num["twoErrB"] = angle(unit(AZ[i], EL[j]), unit(*PSI2))
    num["aTwo"] = A2_DB
    fig = plt.figure(figsize=(7.2, 2.7))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.45, 1, 1, 0.05], wspace=0.14, bottom=0.2, top=0.88)
    ax = fig.add_subplot(gs[0])
    fk = FB / 1e3
    ax.plot(fk, TL[i1, j1], color=MAGENTA, lw=1.4, label="One echo")
    ax.plot(fk, out[0], color=GREY, lw=1.4, label="Two overlapping echoes")
    ax.set_xlabel("Frequency $f$ (kHz)", fontsize=8); ax.set_ylabel("Left ear (dB)", fontsize=8)
    ax.tick_params(labelsize=7); ax.set_xlim(28, 92)
    ax.set_title("a) Received Spectrum", fontsize=9, loc="left")
    ax.set_ylim(-30, 36)
    ax.legend(loc="lower left", ncol=1, **LEG)
    ax = fig.add_subplot(gs[1]); im = map_disk(ax, P1, "b) Posterior, One Echo")
    mark(ax, *PSI1); map_est(ax, P1)
    ax = fig.add_subplot(gs[2]); map_disk(ax, P2, "c) Posterior, Two Echoes")
    mark(ax, *PSI1); mark(ax, *PSI2, kind="second"); map_est(ax, P2)
    colorbar(fig, im, fig.add_subplot(gs[3]), ref=ax)
    align_titles(fig.axes[:3])
    fig.legend(handles=[Line2D([], [], ls="", marker="^", ms=7, mfc=INK, mec=INK, label="First echo"),
                        Line2D([], [], ls="", marker="^", ms=7, mfc="none", mec=INK, label="Second echo"),
                        Line2D([], [], ls="", marker="o", ms=7, mfc="none", mec=INK, mew=1.2, label="MAP estimate")],
               loc="upper center", bbox_to_anchor=under(fig.axes[1:3]), ncol=3, **LEG)
    fig.savefig(FIG / "overlap.pdf"); plt.close(fig)


def fig_movement(num):
    i1, j1 = gidx(*PSI1); k1 = flat(i1, j1)
    sigs = np.array([1, 2, 4, 6, 8, 10, 12])
    n = 600
    cases = [("Two ears, head turn", [TL, TR, TL_T, TR_T], MAGENTA),
             ("Two ears, one ping", [TL, TR], TEAL),
             ("One ear, head turn", [TL, TL_T], AMBER),
             ("One ear, one ping", [TL], GREY)]
    res = {}
    same = {"Two ears, one ping": "Two ears, unknown echo spectrum", "One ear, one ping": "One ear, unknown echo spectrum"}
    for lab, T, c in cases:
        if lab in same and same[lab] in UNKNOWN_RES:          # the same case as in fig_unknown: the same numbers
            res[lab] = UNKNOWN_RES[same[lab]]
        else:
            res[lab] = [np.mean(mc_error(T, s, True, True, cap_indices(n))) for s in sigs]
    k3 = int(np.flatnonzero(sigs == SIG_G)[0])
    for key, (lab, *_r) in zip(["mvBinTurn", "mvBin", "mvMonTurn", "mvMon"], cases):
        num[key + "Err"] = res[lab][k3]
    num["gammaTurn"] = GAMMA
    # example posteriors, one ear, unknown spectrum
    num["sigShow"] = SIG_SHOW
    o1, o2 = Observer([TL], SIG_SHOW), Observer([TL, TL_T], SIG_SHOW)
    for _ in range(200):                      # a realization in which the turn resolves a wrong single-ping estimate
        e = draw_echo()[0]
        gA = TL[i1, j1] + e + SIG_SHOW * rng.standard_normal(NF)
        gB = TL_T[i1, j1] + e + SIG_SHOW * rng.standard_normal(NF)
        PA = post_db(o1.loglik(gA[None])[0])
        PB = post_db(o2.loglik(np.concatenate([gA, gB])[None])[0])
        eA = angle(UG[np.argmax(PA)], UG[k1]); eB = angle(UG[np.argmax(PB)], UG[k1])
        if eA > 20 and eB < 6:
            break
    num["mvExA"], num["mvExB"] = eA, eB
    fig = plt.figure(figsize=(7.2, 2.7))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.05, 0.36, 1.5], wspace=0.14, bottom=0.2, top=0.88)
    ax = fig.add_subplot(gs[0]); im = map_disk(ax, PA, "a) One Ear, One Ping")
    mark(ax, *PSI1); map_est(ax, PA)
    ax = fig.add_subplot(gs[1]); map_disk(ax, PB, "b) One Ear, Head Turn")
    mark(ax, *PSI1); map_est(ax, PB)
    colorbar(fig, im, fig.add_subplot(gs[2]), ref=ax)
    disk_legend(fig, axes=fig.axes[:2])                   # under the two discs, clear of panel c
    ax = fig.add_subplot(gs[4])
    for lab, T, c in cases:
        ax.plot(sigs, res[lab], "o-", color=c, ms=3.5, lw=1.4, label=lab)
    ax.set_ylim(0, 55); ax.set_yticks(range(0, 51, 10)); ax.set_xlim(0, 12.5); ax.set_xticks(range(0, 13, 2)); ax.set_xlabel(r"Noise in the spectrum $\sigma_{\mathcal{L}}$ (dB)", fontsize=8)
    ax.set_ylabel("Mean angular error ($^\\circ$)", fontsize=8); ax.tick_params(labelsize=7)
    ax.set_title("c) Error Against Noise", fontsize=9, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, columnspacing=1.0, **LEG)
    align_titles([fig.axes[0], fig.axes[1], ax])
    fig.savefig(FIG / "movement.pdf"); plt.close(fig)


def fig_array(num):
    i1, j1 = gidx(*PSI1); k1 = flat(i1, j1)
    snr = (20 / np.log(10) / np.sqrt(2) / SIG_G) ** 2
    pos = ertis_pos()
    fr = np.arange(20e3, 80e3 + 1, F_STEP)
    num["nErtis"] = len(pos)
    num["pairErr"] = array_mc(pair_pos(), FB, snr, 300)
    num["ertisMCErr"] = array_mc(pos, fr, snr, 300)
    num["nBandsErtis"] = len(fr)
    ll = array_loglik(pos, fr, k1, snr)[0]
    Edb = 10 * np.log10(np.maximum(ll / ll.max(), 1e-6)).reshape(NA, NE)
    P = post_db(ll)
    i, j = np.unravel_index(np.argmax(P), P.shape)
    num["ertisErr"] = angle(unit(AZ[i], EL[j]), unit(*PSI1))
    fig = plt.figure(figsize=(7.2, 2.45))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.05, 1, 1, 0.05], wspace=0.14)
    ax = fig.add_subplot(gs[0])
    ax.plot(1e3 * pos[:, 1], 1e3 * pos[:, 2], "o", color=MAGENTA, ms=3.5, label="eRTIS microphones")
    pp = pair_pos()
    ax.plot(1e3 * pp[:, 1], 1e3 * pp[:, 2], "s", color=GREY, ms=4, label="Bat ears (to scale)")
    layout_axes(ax, fs=8)
    ax.tick_params(labelsize=7); ax.set_title("a) Array Layout", fontsize=9, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.4), ncol=1, **LEG)
    ax = fig.add_subplot(gs[1]); im = map_disk(ax, Edb, "b) Delay-and-Sum Energy")
    mark(ax, *PSI1)
    ax = fig.add_subplot(gs[2]); map_disk(ax, P, "c) Posterior")
    mark(ax, *PSI1); map_est(ax, P)
    colorbar(fig, im, fig.add_subplot(gs[3]), ref=ax)
    align_titles(fig.axes[:3])
    fig.legend(handles=[Line2D([], [], ls="", marker="^", ms=7, mfc=INK, mec=INK, label="True direction"),
                        Line2D([], [], ls="", marker="o", ms=7, mfc="none", mec=INK, mew=1.2, label="MAP estimate")],
               loc="upper center", bbox_to_anchor=under(fig.axes[1:3]), ncol=2, **LEG)
    fig.savefig(FIG / "array.pdf"); plt.close(fig)


# ------------------------------------------------------------------------------------------------- main
def main():
    FIG.mkdir(exist_ok=True)
    apply()
    num = {"nBands": NF, "fLo": F_LO / 1e3, "fHi": F_HI / 1e3, "fStep": F_STEP / 1e3, "sigG": SIG_G,
           "thA": PSI1[0], "phA": PSI1[1], "thB": PSI2[0], "phB": PSI2[1],
           "thPrior": PSI_PRIOR[0], "phPrior": PSI_PRIOR[1], "gridStep": STEP, "nHyp": NA * NE}
    fig_idea(num)
    fig_horizontal(num)
    fig_bayes(num)
    fig_unknown(num)
    fig_overlap(num)
    fig_movement(num)
    fig_array(num)

    def fmt(v):
        if isinstance(v, str):
            return v
        if isinstance(v, (int, np.integer)):
            return f"{int(v)}"
        v = float(v)
        if abs(v) >= 10 or v == round(v):
            return f"{v:.0f}"
        return f"{v:.1f}"

    with open(FIG / "numbers.tex", "w") as fh:
        fh.write("% written by code/make_figures.py, do not edit\n")
        for k, v in num.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{fmt(v)}}}\n")
    for k, v in num.items():
        print(k, fmt(v))


if __name__ == "__main__":
    main()
