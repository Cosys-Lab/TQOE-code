"""Figures and numbers for book note 10.6, "Deconvolving the Energyscape". Writes figures/*.pdf and figures/numbers.tex.

Classic deconvolution of the delay-and-sum image (Wiener, Richardson-Lucy, L1 with a PSF dictionary), nothing learned.
Built up from simple to complex (pebm-notes skill, section 1):
  1. the whole message (idea.pdf): a ULA of 16 microphones, the call from 80 to 20 kHz, a strong and a weak reflector
     at the same range and a third one, the DAS range-azimuth energyscape and its L1 deconvolution, and a cut through
     the range of the pair for DAS, Wiener, Richardson-Lucy and L1,
  2. the image model (model.pdf): the PSF matrix (script B, K in the code) of the ULA at 40 kHz, over azimuth and over u_y = sin(theta)
     (shift-invariant there), and three of its columns,
  3. why plain inversion fails (inverse.pdf): the transfer function of the PSF (the co-array), the singular values of
     the PSF matrix, and the least-squares (minimum-norm) inverse of a noisy image,
  4. the three methods at one frequency (methods.pdf): Wiener over its loading, Richardson-Lucy over its iterations and
     L1 over its weight Lambda, for two close reflectors and a weak third one,
  5. a weak reflector next to a strong one (weak.pdf): Monte Carlo detection rate over separation and level,
  6. bandwidth and range (broadband.pdf): the PSF of the broadband ULA over range and direction, and the coherence
     rho_12 of two echoes from one direction over their range difference (flat band, eRTIS call, narrow band),
  7. the real sensor (ertis.pdf): the eRTIS layout (data/mic_coordinates.mat), its call over 20 to 80 kHz, a scene on
     the frontal hemisphere, a true array with small errors, and the images of DAS, Wiener,
     Richardson-Lucy and L1 (nominal and true PSF) on LAEAP discs.

Notation as in the skill pebm-notes: N microphones at (0, p_y(i), p_z(i)), direction psi = (theta, varphi), steering
vector v_i(psi) = exp(j 2 pi / lambda (psi_y(i) + psi_z(i))), weights w = v(psi_0) / N, beam pattern
B = |w^H v(psi)|. New in this note: the PSF matrix script B [M x M] (K in the code, K[m, l] = B^2 of look direction m for a
reflector in direction m' = l, power), the reflectivity vector e [M x 1] (echo power per grid direction), the image vector P [M x 1]
(one range cell of the energyscape), the loading epsilon (Wiener/Tikhonov), the L1 weight Lambda, the spatial
frequency f_u over u_y and the transfer H(f_u), the coherence rho_12, the range-offset matrices script B_delta.
In the code, pos [N, 2] holds (p_y(i), p_z(i)) in m.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from laeap import R2, graticule, laeap_grid, laeap_xy  # noqa: E402
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"
DEG = r"$^\circ$"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)

C = 343.0
FS = 450e3
F_HI, F_LO, T_CALL = 80e3, 20e3, 2.5e-3
F0 = 40e3
LAM = C / F0
N_ULA = 16
D_ULA = LAM / 2
FLOOR_DB = -40.0
rng = np.random.default_rng(106)


# ------------------------------------------------------------------ arrays and steering
def ula(n=N_ULA, d=D_ULA):
    y = (np.arange(n) - (n - 1) / 2) * d
    return np.stack([y, np.zeros_like(y)], 1)


def ertis():
    """The 32 microphones of the eRTIS (data/mic_coordinates.mat, copied from note 7), centered, in m."""
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    return m - m.mean(0)


def unit(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.stack(np.broadcast_arrays(np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)), -1)


def pathdiff(pos, u):
    """psi_y(i) + psi_z(i), in m, [..., N]."""
    return u[..., 1:] @ pos.T


def steer(pos, u, f=F0):
    """Steering matrix V [N x M] for unit vectors u [M, 3]."""
    return np.exp(2j * np.pi * f / C * pathdiff(pos, u)).T


def psf_matrix(pos, u, freqs=(F0,), weights=None, u_look=None, pos_true=None, gains=None):
    """K [M_look x M]: K[m, l] = sum_f W_f |w_m^H v_l(f)|^2, the power PSF of DAS (look m, reflector l).
    pos_true and gains: the true array that the echoes see (the beamformer always uses pos)."""
    u_look = u if u_look is None else u_look
    wts = np.ones(len(freqs)) if weights is None else np.asarray(weights, float)
    wts = wts / wts.sum()
    pt = pos if pos_true is None else pos_true
    g = np.ones(len(pos)) if gains is None else gains
    K = np.zeros((len(u_look), len(u)))
    for f, wt in zip(freqs, wts):
        W = steer(pos, u_look, f) / len(pos)
        V = g[:, None] * steer(pt, u, f)
        K += wt * np.abs(W.conj().T @ V) ** 2
    return K


def db(p, ref=None, floor=FLOOR_DB):
    p = np.asarray(p, float)
    return np.maximum(10 * np.log10(np.maximum(p / (np.nanmax(p) if ref is None else ref), 1e-30)), floor)


def lobe(ang, P, a0):
    """Edges of the -3 dB main lobe around a0, interpolated linearly in dB between the grid points (not quantized
    to the 1 deg grid, Fable review)."""
    k = int(np.argmin(np.abs(ang - a0)))
    ok = P >= 0.5 * P[k]
    lo = hi = k
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(P) - 1 and ok[hi + 1]:
        hi += 1
    c = 10 * np.log10(np.maximum(P / P[k], 1e-30))
    a_lo, a_hi = float(ang[lo]), float(ang[hi])
    if lo > 0:
        a_lo = ang[lo - 1] + (ang[lo] - ang[lo - 1]) * (-3 - c[lo - 1]) / (c[lo] - c[lo - 1])
    if hi < len(P) - 1:
        a_hi = ang[hi] + (ang[hi + 1] - ang[hi]) * (c[hi] + 3) / (c[hi] - c[hi + 1])
    return float(a_lo), float(a_hi)


# ------------------------------------------------------------------ the three methods (A, AT: operator and adjoint)
def opnorm2(A, AT, shape, n=60):
    """||A||^2 = largest eigenvalue of A^T A, by power iteration."""
    x = rng.standard_normal(shape)
    for _ in range(n):
        x = AT(A(x))
        nrm = np.linalg.norm(x)
        x /= nrm
    return nrm


def wiener(A, AT, P, eps, L, n_iter=300, batch=True):
    """Tikhonov / Wiener: (A^T A + eps L I) e = A^T P, by conjugate gradients (eps relative to ||A||^2 = L).
    batch: the columns of P are independent problems, otherwise P is one problem (the range-direction energyscape)."""
    if batch:
        def dot(a, c):
            return np.sum(a * c, axis=0)
    else:
        def dot(a, c):
            return np.sum(a * c)
    b = AT(P)
    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rs = dot(r, r)
    for _ in range(n_iter):
        Ap = AT(A(p)) + eps * L * p
        a = rs / np.maximum(dot(p, Ap), 1e-300)
        x = x + a * p
        r = r - a * Ap
        rn = dot(r, r)
        if np.all(rn < 1e-24 * dot(b, b) + 1e-300):
            break
        p = r + (rn / np.maximum(rs, 1e-300)) * p
        rs = rn
    return x


def richardson_lucy(A, AT, P, n_iter):
    """e <- e * A^T (P / A e) / A^T 1, from a flat start. Returns the estimate after each count in n_iter."""
    P = np.maximum(P, 0)
    at1 = np.maximum(AT(np.ones_like(P)), 1e-30)
    e = np.ones_like(at1) * np.maximum(np.mean(AT(P) / at1), 1e-30)
    out = {}
    for it in range(1, max(n_iter) + 1):
        e = e * AT(P / np.maximum(A(e), 1e-30)) / at1
        if it in n_iter:
            out[it] = e.copy()
    return out


def l1_fista(A, AT, P, lam, L, n_iter=500):
    """min ||A e - P||^2 / 2 + Lambda ||e||_1 with e >= 0, FISTA with the non-negative soft threshold."""
    step = 1.0 / L
    x = np.zeros_like(AT(P))
    z, t = x.copy(), 1.0
    for _ in range(n_iter):
        xn = np.maximum(z - step * (AT(A(z) - P) + lam), 0.0)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = xn + (t - 1) / tn * (xn - x)
        x, t = xn, tn
    return x


def mat_ops(K):
    return (lambda e: K @ e), (lambda x: K.T @ x)


# ------------------------------------------------------------------ narrowband images on a ULA (sections 2 to 5)
TH = np.arange(-90.0, 90.5, 1.0)           # grid of look and reflector directions, 1 deg
M1 = len(TH)
NSNAP = 16
SNR_DB = 20.0                              # per microphone, for an echo of power 1
SIG2 = 10 ** (-SNR_DB / 10)


def nb_images(pos, refl, n_trials=1, nsnap=NSNAP, sig2=SIG2, f=F0):
    """DAS power images P [M1, n_trials] from nsnap snapshots of uncorrelated echoes, minus the known noise floor
    sig2 / N. refl: list of (theta index arrays [n_trials] or scalars, power)."""
    N = len(pos)
    W = steer(pos, unit(TH, 0.0), f) / N                                # [N, M1]
    Pimg = np.zeros((M1, n_trials))
    for t in range(n_trials):
        X = sig2 ** 0.5 * (rng.standard_normal((N, nsnap)) + 1j * rng.standard_normal((N, nsnap))) / np.sqrt(2)
        for th, p in refl:
            thv = th[t] if np.ndim(th) else th
            v = steer(pos, unit(np.array([thv]), 0.0), f)[:, 0]
            s = np.sqrt(p / 2) * (rng.standard_normal(nsnap) + 1j * rng.standard_normal(nsnap))
            X += v[:, None] * s[None]
        Pimg[:, t] = np.mean(np.abs(W.conj().T @ X) ** 2, 1) - sig2 / N
    return Pimg


# figure 4 scene: two equal reflectors closer than a beam width, and a weak one in their sidelobes
SC4 = [(0.0, 1.0), (5.0, 1.0), (-16.0, 0.01)]
EPS = (1e-1, 1e-2, 1e-4)                   # Wiener loading, relative to ||K||^2 (large, chosen, small)
EPS_SEL = 1e-2
RL_IT = (10, 100, 1000)
LAM_REL = (0.01, 0.001, 0.0001)            # L1 weight, relative to max(K^T P) (large, chosen, small)
LAM_SEL = 0.001


def fig_model():
    pos = ula()
    K = psf_matrix(pos, unit(TH, 0.0))
    ug = np.linspace(-1, 1, 181)
    Ku = psf_matrix(pos, unit(np.degrees(np.arcsin(ug)), 0.0))
    fig = plt.figure(figsize=(7.2, 2.75))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 0.42, 1, 0.85, 1.5], wspace=0.05)   # spacers for labels, color bar
    for k, (KK, ax_v, lab, ttl) in enumerate(((K, TH, r"$\theta$ (" + DEG + ")", r"a) $\mathcal{B}$ Over Azimuth"),
                                              (Ku, ug, r"$u_y = \sin\theta$", r"b) $\mathcal{B}$ Over $u_y$"))):
        ax = fig.add_subplot(gs[2 * k])
        im = ax.pcolormesh(ax_v, ax_v, 10 * np.log10(np.maximum(KK, 1e-4)), cmap=CMAP, vmin=-30, vmax=0,
                           shading="auto", rasterized=True)
        ax.set_aspect("equal")
        ax.invert_yaxis()                           # matrix style: the main diagonal from top left to bottom right
        ax.set_xlabel("Reflector " + lab, fontsize=9)
        ax.set_ylabel("Look " + lab.replace(r"\theta", r"\theta_0").replace("u_y", "u_{0,y}"), fontsize=9)
        ax.tick_params(labelsize=8)
        if k == 0:
            ax.set_xticks([-90, 0, 90]); ax.set_yticks([-90, 0, 90])
        else:
            ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
        ax.grid(False)
        ax.set_title(ttl, loc="left", fontsize=10)
    cax = ax.inset_axes([1.1, 0.0, 0.06, 1.0])          # the color bar as tall as the square matrix panels
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("dB", fontsize=7, labelpad=3)
    cb.ax.tick_params(labelsize=7, length=2)          # short ticks: the labels clear of "dB" (print_lines)
    ax = fig.add_subplot(gs[4])
    widths = {}
    for th0, col in ((0, MAGENTA), (40, TEAL), (70, AMBER)):
        l = int(np.argmin(np.abs(TH - th0)))
        ax.plot(TH, db(K[:, l]), color=col, lw=1.2, label=fr"$\theta_1 = {th0}^\circ$")
        lo, hi = lobe(TH, K[:, l], th0)
        widths[th0] = hi - lo
    ax.set_xlim(-90, 90)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_ylim(-35, 3)
    ax.set_xlabel(r"Look direction $\theta_0$ (" + DEG + ")", fontsize=9)
    ax.set_ylabel(r"Column of $\mathcal{B}$ (dB)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=3, columnspacing=0.8, **LEG)
    ax.set_title("c) Three Columns", loc="left", fontsize=10)
    fig.subplots_adjust(bottom=0.3, left=0.08, right=0.98)
    a0 = fig.axes[0]                                    # c as tall as the square matrix panels: titles level
    a0.apply_aspect()
    pa, pc = a0.get_position(), ax.get_position()
    ax.set_position([pc.x0, pa.y0, pc.width, pa.height])
    print_lines(fig).savefig(FIG / "model.pdf")
    plt.close(fig)
    return K, widths


def fig_inverse(K, Kbb):
    pos = ula()
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.65), gridspec_kw=dict(wspace=0.42))
    # a) transfer function: envelope of the co-array weights, 1 - |xi| lambda / (N d), per frequency and over the band
    ax = axs[0]
    kap = np.linspace(-40, 40, 2001)
    out = {}

    def tri(f):
        kmax = N_ULA * D_ULA * f / C
        return np.maximum(1 - np.abs(kap) / kmax, 0)

    fb = np.linspace(F_LO, F_HI, 121)
    wb = band_weights(fb)
    Hbb = sum(w * tri(f) for f, w in zip(fb, wb)) / wb.sum()
    for f, col in ((80e3, AMBER), (40e3, TEAL), (20e3, GREY)):
        ax.plot(kap, tri(f), color=col, lw=1.0, label=f"{f / 1e3:.0f} kHz")
    ax.plot(kap, Hbb, color=MAGENTA, lw=1.5, label="20 to 80 kHz")
    ax.set_xlim(-30, 30)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"Spatial frequency $f_u$ (cycles per unit $u_y$)", fontsize=9)
    ax.set_ylabel(r"Transfer $H(f_u)$", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, columnspacing=0.8, **LEG)
    ax.set_title("a) Transfer Function of the Blur", loc="left", fontsize=10)
    # b) singular values of K (azimuth grid), one frequency and over the band
    ax = axs[1]
    for KK, col, lab in ((Kbb, MAGENTA, "20 to 80 kHz"), (K, TEAL, "40 kHz")):
        s = np.linalg.svd(KK, compute_uv=False)
        s = s / s[0]
        ax.semilogy(np.arange(1, len(s) + 1), s, color=col, lw=1.3, label=lab)
        out[lab] = int(np.sum(s > 1e-6))
    ax.axhline(1e-3, color=INK, lw=0.7, ls=":")
    ax.set_ylim(1e-12, 2)
    ax.set_xlim(0, M1)
    ax.set_xlabel("Index", fontsize=9)
    ax.set_ylabel(r"Singular value of $\mathcal{B}$", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1, **LEG)
    ax.set_title("b) Singular Values", loc="left", fontsize=10)
    # c) the naive inverse of a noisy image
    ax = axs[2]
    P = nb_images(pos, SC4)[:, 0]
    e_naive = np.linalg.lstsq(K, P, rcond=1e-10)[0]
    sc = max(p for _, p in SC4)
    ax.plot(TH, P / sc, color=GREY, lw=1.2, label="delay-and-sum $P$")
    ax.plot(TH, e_naive / sc, color=AMBER, lw=1.1, label=r"least-squares inverse $\mathcal{B}^{+} P$")
    for th, p in SC4:
        ax.plot([th, th], [0, p], color=INK, lw=1.0)
        ax.plot(th, p, "v", color=INK, ms=4)
    ax.axhline(0, color=INK, lw=0.5)
    ax.set_xlim(-40, 40)
    ax.set_xticks([-40, -20, 0, 20, 40])
    ax.set_ylim(min(-0.3, 1.2 * np.min(e_naive / sc)), 2.3)
    out["naive_min"] = float(np.min(e_naive) / sc)
    out["naive_peak"] = float(np.max(e_naive) / sc)
    out["das_peak"] = float(np.max(P) / sc)
    ax.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")", fontsize=9)
    ax.set_ylabel("Power (linear)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1, **LEG)
    ax.set_title("c) Plain Inversion", loc="left", fontsize=10)
    fig.subplots_adjust(bottom=0.34)
    fig.savefig(FIG / "inverse.pdf")
    plt.close(fig)
    return out


def truth_stems(ax, scene, ref=1.0, top=None):
    for th, p in scene:
        lv = 10 * np.log10(p / ref)
        ax.plot([th, th], [FLOOR_DB, lv], color=INK, lw=0.8, zorder=6)
        ax.plot(th, lv, "v", color=INK, ms=4.5, zorder=7)


def fig_methods(K):
    pos = ula()
    P = nb_images(pos, SC4)[:, 0]
    A, AT = mat_ops(K)
    L = opnorm2(A, AT, (M1,))
    sc = max(p for _, p in SC4)
    res = {}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75), sharey=True, gridspec_kw=dict(wspace=0.12))

    def base(ax, ttl):
        ax.plot(TH, db(np.maximum(P, 0), ref=sc), color=GREY, lw=1.0, label="delay-and-sum")
        truth_stems(ax, SC4, ref=sc)
        ax.set_xlim(-40, 40)
        ax.set_xticks([-40, -20, 0, 20, 40])
        ax.set_ylim(FLOOR_DB, 6)
        ax.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_title(ttl, loc="left", fontsize=10)

    ax = axs[0]
    for eps, col in zip((EPS_SEL, EPS[2], EPS[0]), (MAGENTA, TEAL, AMBER)):
        e = wiener(A, AT, P, eps, L)
        res[("w", eps)] = e
        ax.plot(TH, db(e, ref=sc), color=col, lw=1.3 if col == MAGENTA else 0.9, zorder=5 if col == MAGENTA else 3,
                label=fr"$\epsilon = 10^{{{int(np.log10(eps))}}}$")
    base(ax, "a) Wiener")
    ax.set_ylabel("Level (dB)", fontsize=9)
    ax = axs[1]
    rl = richardson_lucy(A, AT, P, RL_IT)
    for it, col in zip(RL_IT[::-1], (MAGENTA, TEAL, AMBER)):
        ax.plot(TH, db(rl[it], ref=sc), color=col, lw=1.3 if col == MAGENTA else 0.9, zorder=5 if col == MAGENTA else 3, label=f"{it} iterations")
        res[("rl", it)] = rl[it]
    base(ax, "b) Richardson-Lucy")
    ax = axs[2]
    lam_max = np.max(AT(P))
    for lr, col in zip((LAM_SEL, LAM_REL[2], LAM_REL[0]), (MAGENTA, TEAL, AMBER)):
        e = l1_fista(A, AT, P, lr * lam_max, L, 3000)
        res[("l1", lr)] = e
        ax.plot(TH, db(e, ref=sc), color=col, lw=1.3 if col == MAGENTA else 0.9, zorder=5 if col == MAGENTA else 3,
                label=fr"$\Lambda = {lr:g}\,\Lambda_{{\max}}$")
    base(ax, "c) L1, PSF Dictionary")
    for ax in axs:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.29), ncol=1, **LEG)
    fig.subplots_adjust(bottom=0.36)
    fig.savefig(FIG / "methods.pdf")
    plt.close(fig)
    return res, P


def peaks1d(z, floor_rel=1e-4):
    z = np.asarray(z)
    zz = np.r_[-np.inf, z, -np.inf]
    k = np.where((zz[1:-1] >= zz[:-2]) & (zz[1:-1] > zz[2:]) & (z > floor_rel * np.max(z)))[0]
    return k


def detected(z, ia, ib, lev_db, tol=2, guard=3, lev_tol=5.0):
    """The weak reflector at index ib is found when a peak lies within tol cells of it, is higher than every peak
    that lies more than guard cells from both reflectors, and its level (the sum over +-tol cells, relative to the
    same sum around the strong reflector at ia) is within lev_tol dB of the true level lev_db. The last condition
    keeps a sidelobe of the strong reflector that happens to lie next to the weak one from counting as a find."""
    z = np.maximum(z, 0)
    if np.max(z) <= 0:
        return False
    k = peaks1d(z)
    hit = k[np.abs(k - ib) <= tol]
    if len(hit) == 0:
        return False
    spur = k[(np.abs(k - ib) > guard) & (np.abs(k - ia) > guard)]
    if np.max(z[hit]) <= (np.max(z[spur]) if len(spur) else 0.0):
        return False
    sa = np.sum(z[max(ia - tol, 0):ia + tol + 1])
    sb = np.sum(z[max(ib - tol, 0):ib + tol + 1])
    return sa > 0 and sb > 0 and abs(10 * np.log10(sb / sa) - lev_db) <= lev_tol


SEPS = np.array([3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30])
LEVELS = np.array([0, -5, -10, -15, -20, -25, -30, -35])
SEP_FIX = 20
LEV_FIX = -20
N_MC = 200


def run_methods_batch(K, P, L):
    A, AT = mat_ops(K)
    out = {"das": P}
    out["wiener"] = wiener(A, AT, P, EPS_SEL, L)
    out["rl"] = richardson_lucy(A, AT, P, (1000,))[1000]
    lam = LAM_SEL * np.max(AT(P), axis=0)
    out["l1"] = l1_fista(A, AT, P, lam[None, :], L, 1500)
    return out


def fig_weak(K):
    pos = ula()
    A, AT = mat_ops(K)
    L = opnorm2(A, AT, (M1,))
    meth = (("l1", MAGENTA, "L1, PSF dictionary"), ("rl", TEAL, "Richardson-Lucy"), ("wiener", AMBER, "Wiener"),
            ("das", GREY, "delay-and-sum"))
    res = {}
    for name, xs in (("sep", SEPS), ("lev", LEVELS)):
        rates = {m: [] for m, _, _ in meth}
        for x in xs:
            sep, lev = (x, LEV_FIX) if name == "sep" else (SEP_FIX, x)
            tha = rng.integers(-30, 31, N_MC).astype(float)
            sgn = rng.choice([-1.0, 1.0], N_MC)
            thb = tha + sgn * sep
            P = nb_images(pos, [(tha, 1.0), (thb, 10 ** (lev / 10))], N_MC)
            est = run_methods_batch(K, P, L)
            ia = np.searchsorted(TH, tha)
            ib = np.searchsorted(TH, thb)
            for m, _, _ in meth:
                rates[m].append(np.mean([detected(est[m][:, t], ia[t], ib[t], lev) for t in range(N_MC)]))
        res[name] = {m: np.array(v) for m, v in rates.items()}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.75), sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, name, xs, xl, ttl in ((axs[0], "sep", SEPS, r"Separation $|\theta_2 - \theta_1|$ (" + DEG + ")",
                                   fr"a) Weak Echo at ${LEV_FIX}$ dB"),
                                  (axs[1], "lev", LEVELS, "Level of the weak echo (dB)",
                                   fr"b) Weak Echo at ${SEP_FIX}^\circ$")):
        for m, col, lab in meth[::-1]:
            ax.plot(xs, 100 * res[name][m], "o-", color=col, ms=3.5, lw=1.4 if m == "l1" else 1.0, label=lab)
        ax.set_xlabel(xl, fontsize=9)
        ax.set_title(ttl, loc="left", fontsize=10)
        ax.set_ylim(-3, 103)
        ax.tick_params(labelsize=8)
    axs[1].invert_xaxis()
    axs[0].set_ylabel("Weak echo found (%)", fontsize=9)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01), **LEG)
    fig.subplots_adjust(bottom=0.3)
    fig.savefig(FIG / "weak.pdf")
    plt.close(fig)
    return res


# ------------------------------------------------------------------ the call and broadband energyscapes on the ULA
def call():
    n = int(round(T_CALL * FS))
    t = np.arange(n) / FS
    a, b = 1 / F_HI, (1 / F_LO - 1 / F_HI) / T_CALL
    x = np.sin(2 * np.pi / b * np.log1p(b * t / a))
    rn = int(0.05 * n)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(rn) / rn)
    x[:rn] *= ramp
    x[-rn:] *= ramp[::-1]
    return t, x


def band_weights(freqs):
    """Energy of the matched-filtered echo per frequency, |S_b(f)|^4."""
    _, s = call()
    f = np.fft.rfftfreq(1 << 16, 1 / FS)
    S = np.abs(np.fft.rfft(s, 1 << 16)) ** 2
    return np.interp(freqs, f, S) ** 2


TH2 = np.arange(-90.0, 90.5, 2.0)          # broadband grid, 2 deg
M2 = len(TH2)
CELL = 0.02                                 # range cell of the energyscape, m
R_LO, R_HI = 1.20, 2.20
NR = int(round((R_HI - R_LO) / CELL))
R_CELLS = R_LO + CELL * (np.arange(NR) + 0.5)
ND = 2                                      # range-cell offsets of the PSF, -ND..ND
NOISE_BB = 0.003


def bb_energyscape(pos, srcs, r_lo=R_LO, nr=NR, nfft=4096, farfield=False, noise=0.0, looks=TH2, sb=None):
    """Energyscape P [nr, M] of the broadband ULA (analytic matched-filtered signals, frequency-domain DAS with exact
    delays, envelope power averaged over range cells). srcs: list of (r, theta, amplitude). The emitter sits at the
    array center. farfield: plane-wave delays (the dictionary) instead of the exact geometry (the scenes)."""
    t0 = 2 * r_lo / C - 0.2e-3
    f = np.fft.rfftfreq(nfft, 1 / FS)
    _, s = call()
    Sb = np.fft.rfft(s, nfft) if sb is None else sb
    X = np.zeros((len(pos), len(f)), complex)
    for r, th, amp in srcs:
        if farfield:
            arr = (2 * r - pathdiff(pos, unit(th, 0.0))) / C
        else:
            q = r * unit(th, 0.0)
            back = np.sqrt(q[0] ** 2 + (q[1] - pos[:, 0]) ** 2 + (q[2] - pos[:, 1]) ** 2)
            arr = (r + back) / C
        X += amp / r ** 2 * (np.abs(Sb) ** 2)[None] * np.exp(-2j * np.pi * f[None] * (arr - t0)[:, None])
    if noise:
        X += noise * np.abs(Sb)[None] * (rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape))
    tau = pathdiff(pos, unit(looks, 0.0)) / C                        # [M, N]
    Y = np.zeros((len(looks), len(f)), complex)
    for i in range(len(pos)):
        Y += np.exp(-2j * np.pi * tau[:, i:i + 1] * f[None]) * X[i][None]
    Y /= len(pos)
    spec = np.zeros((len(looks), nfft), complex)
    spec[:, :len(f)] = 2 * Y
    y = np.fft.ifft(spec, axis=1)
    rr = C * (t0 + np.arange(nfft) / FS) / 2
    P = np.zeros((nr, len(looks)))
    for k in range(nr):
        sel = (rr >= r_lo + k * CELL) & (rr < r_lo + (k + 1) * CELL)
        P[k] = np.mean(np.abs(y[:, sel]) ** 2, 1)
    return P


def bb_dictionary(pos, r0=1.70, n_off=4):
    """K2 [2 ND + 1, M (look), M (reflector)]: energy in the range cell delta (relative to the reflector's cell) of
    a unit far-field reflector at r0, averaged over n_off positions within the cell, times r0^4."""
    k0 = int((r0 - R_LO) / CELL)
    K2 = np.zeros((2 * ND + 1, M2, M2))
    for off in (np.arange(n_off) + 0.5) / n_off:
        r = R_LO + (k0 + off) * CELL
        for l, th in enumerate(TH2):
            P = bb_energyscape(pos, [(r, th, 1.0)], r_lo=R_LO + (k0 - ND) * CELL, nr=2 * ND + 1, nfft=2048,
                               farfield=True)
            K2[:, :, l] += P * r ** 4 / n_off
    return K2


def ops2(K2):
    """A e: P[r, m] = sum_delta sum_l K2[delta, m, l] e[r - delta, l], and the adjoint."""
    def A(e):
        out = np.zeros((e.shape[0], K2.shape[1]))
        for k in range(2 * ND + 1):
            d = k - ND
            src = np.roll(e, d, 0)
            if d > 0:
                src[:d] = 0
            elif d < 0:
                src[d:] = 0
            out += src @ K2[k].T
        return out

    def AT(x):
        out = np.zeros((x.shape[0], K2.shape[2]))
        for k in range(2 * ND + 1):
            d = k - ND
            t = x @ K2[k]
            t = np.roll(t, -d, 0)
            if d > 0:
                t[-d:] = 0
            elif d < 0:
                t[:-d] = 0
            out += t
        return out
    return A, AT


# figure 1 scene: a strong reflector, a weak one 20 dB below it at the same range (5 mm further, beyond the range
# resolution of 2.9 mm), and a third one
SC1 = [(1.605, 6.0, 1.0), (1.610, -10.0, 0.1), (1.86, -40.0, 0.6)]


def deconvolve2(K2, P):
    A, AT = ops2(K2)
    L = opnorm2(A, AT, P.shape)
    Pc = np.maximum(P - np.median(P), 0)
    out = {"das": Pc}
    out["wiener"] = wiener(A, AT, Pc, EPS_SEL, L, batch=False)
    out["rl"] = richardson_lucy(A, AT, Pc, (1000,))[1000]
    out["l1"] = l1_fista(A, AT, Pc, LAM_SEL * np.max(AT(Pc)), L, 1500)
    return out


def fig_idea(K2):
    pos = ula()
    P = bb_energyscape(pos, SC1, noise=NOISE_BB)
    est = deconvolve2(K2, P)
    kr = int((SC1[0][0] - R_LO) / CELL)
    fig = plt.figure(figsize=(7.2, 2.95))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.05, 0.22, 1.45], wspace=0.15)
    sel = (R_CELLS > 1.45) & (R_CELLS < 1.95)

    def img(ax, Z, ttl, ylab=True, grow=False):
        Zr = Z * R_CELLS[:, None] ** 4
        if grow:                                    # draw each cell of the sparse estimate 5 cells wide in azimuth
            Zr = maximum_filter(Zr, size=(1, 5))
        im = ax.pcolormesh(TH2, R_CELLS[sel], db(Zr[sel], floor=-30), cmap=CMAP, vmin=-30, vmax=0, shading="nearest",
                           rasterized=True)
        for r, th, _ in SC1:
            ax.plot(th, r, "o", mfc="none", mec="w", ms=10, mew=0.8)
        ax.set_xlim(-90, 90)
        ax.set_xticks([-60, 0, 60])
        ax.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")", fontsize=9)
        if ylab:
            ax.set_ylabel("Range $r$ (m)", fontsize=9)
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(labelsize=8)
        ax.grid(False)
        ax.set_title(ttl, loc="left", fontsize=10)
        return im

    img(fig.add_subplot(gs[0]), P - np.median(P), "a) Delay-and-Sum")
    im = img(fig.add_subplot(gs[1]), est["l1"], "b) L1 Deconvolved", ylab=False, grow=True)
    cax = fig.add_subplot(gs[2])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.set_title("dB", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[4])
    ax.set_box_aspect(0.8)
    ax.set_anchor("N")                                  # top-aligned with a and b: titles level
    rows = slice(kr - 1, kr + 2)
    ref = None
    curves = {}
    for m, col, lab in (("das", GREY, "delay-and-sum"), ("wiener", AMBER, "Wiener"), ("rl", TEAL, "Richardson-Lucy"),
                        ("l1", MAGENTA, "L1, PSF dictionary")):
        z = np.maximum(est[m][rows], 0).sum(0)
        ref = np.max(z)
        curves[m] = z
        ax.plot(TH2, db(z, ref=ref, floor=-40), color=col, lw=1.5 if m == "l1" else 1.1, label=lab,
                zorder={"das": 2, "wiener": 3, "rl": 4, "l1": 5}[m])
    for r, th, amp in SC1[:2]:
        lv = 20 * np.log10(amp / SC1[0][2])
        ax.plot([th, th], [-40, lv], color=INK, lw=0.8)
        ax.plot(th, lv, "v", color=INK, ms=4.5, zorder=7)
    ax.set_xlim(-60, 60)
    ax.set_xticks([-60, -30, 0, 30, 60])
    ax.set_ylim(-40, 4)
    ax.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")", fontsize=9)
    ax.set_ylabel("Level (dB)", fontsize=9)
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    ax.tick_params(labelsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, **LEG)
    ax.set_title(f"c) Cut at {SC1[0][0]:.2f} m", loc="left", fontsize=10)
    fig.subplots_adjust(bottom=0.3)
    print_lines(fig).savefig(FIG / "idea.pdf")
    plt.close(fig)
    das = curves["das"]
    ib = int(np.argmin(np.abs(TH2 - SC1[1][1])))
    l1 = curves["l1"]
    l1_b = np.sum(l1[max(ib - 1, 0):ib + 2])
    # the strongest DAS sidelobe of the strong reflector (outside its main lobe and away from the weak one)
    ia = int(np.argmin(np.abs(TH2 - SC1[0][1])))
    far = (np.abs(np.arange(M2) - ia) > 4) & (np.abs(np.arange(M2) - ib) > 3)
    return dict(das_at_b=10 * np.log10(das[ib] / das.max()),
                das_side=10 * np.log10(np.max(das[far]) / das.max()),
                l1_at_b=10 * np.log10(max(l1_b, 1e-30) / np.sum(l1[max(ia - 1, 0):ia + 2])))


def fig_broadband(K2):
    pos = ula()
    fig = plt.figure(figsize=(7.2, 2.75))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.05, 1.5], wspace=0.15)
    dr = (np.arange(2 * ND + 1) - ND) * CELL * 100
    for k, th0 in enumerate((0.0, 60.0)):
        ax = fig.add_subplot(gs[k])
        l = int(np.argmin(np.abs(TH2 - th0)))
        Z = K2[:, :, l]
        im = ax.pcolormesh(TH2, dr, db(Z, ref=K2.max(), floor=-30), cmap=CMAP, vmin=-30, vmax=0, shading="nearest",
                           rasterized=True)
        ax.set_xlim(-90, 90)
        ax.set_xticks([-90, -45, 0, 45, 90])
        ax.set_xlabel(r"Look direction $\theta_0$ (" + DEG + ")", fontsize=9)
        if k == 0:
            ax.set_ylabel("Range offset (cm)", fontsize=9)
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(labelsize=8)
        ax.grid(False)
        ax.set_title(fr"{'ab'[k]}) Reflector at ${th0:.0f}^\circ$", loc="left", fontsize=10)
    cax = fig.add_subplot(gs[2])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.set_title("dB", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    # c) the coherence of two echoes from the same direction, against their range difference
    ax = fig.add_subplot(gs[3])
    ax.set_box_aspect(0.8)
    fb = np.linspace(F_LO, F_HI, 1201)
    offs = np.linspace(0, 40e-3, 401)
    out = {}
    for w, col, lab in ((np.ones(len(fb)), MAGENTA, "flat, 20 to 80 kHz"),
                        (band_weights(fb), TEAL, "eRTIS call, 20 to 80 kHz"),
                        (((fb >= 35e3) & (fb <= 45e3)).astype(float), GREY, "flat, 35 to 45 kHz")):
        coh = np.abs(np.exp(-2j * np.pi * np.outer(offs, fb) * 2 / C) @ w) / w.sum()
        out[lab] = (offs, coh)
        ax.plot(offs * 1e3, coh, color=col, lw=1.5 if col == MAGENTA else 1.1, label=lab)
    ax.axvline(C / (2 * (F_HI - F_LO)) * 1e3, color=INK, lw=0.7, ls=":")
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"Range difference of the two echoes (mm)", fontsize=9)
    ax.set_ylabel(r"Coherence $\rho_{12}$", fontsize=9)
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    ax.tick_params(labelsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, **LEG)
    ax.set_title("c) Two Echoes, One Direction", loc="left", fontsize=10)
    fig.subplots_adjust(bottom=0.36)
    fig.savefig(FIG / "broadband.pdf")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ the real sensor: eRTIS on the hemisphere
F_ER = np.linspace(F_LO, F_HI, 61)
ZETA_MAX = 75.0
H_GRID = 0.042                              # spacing of the direction grid in LAEAP coordinates (round v2: was 0.065)
# (theta, varphi), amplitude, range offset. Index 1 is the weak reflector, 0 and 2 the close pair that DAS merges.
SC_ER = [((14.0, 6.0), 1.0, 0.0), ((-12.0, -2.0), 0.18, 15e-3), ((6.0, 6.0), 0.8, 6e-3),
         ((-38.0, 22.0), 0.5, -12e-3), ((40.0, -24.0), 0.35, 20e-3)]
ERR_POS, ERR_GAIN_DB, ERR_PHASE = 0.15e-3, 0.8, 5.0                          # rms errors of the true array
SNR_ER = 25.0


def lae_to_u(X, Y):
    rho = np.hypot(X, Y)
    c = 2 * np.arcsin(np.clip(rho / 2, 0, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(rho > 0, np.sin(c) / rho, 1.0)
    return np.stack([np.cos(c), -X * s, Y * s], -1)


def ertis_grid():
    g = np.arange(-1.5, 1.5 + 1e-9, H_GRID)
    X, Y = np.meshgrid(g, g)
    q = np.hypot(X, Y)
    ok = q <= 2 * np.sin(np.radians(ZETA_MAX) / 2)
    return X[ok], Y[ok], lae_to_u(X[ok], Y[ok])


def ertis_data(pos, pos_t, g_t):
    """Matched-filtered microphone spectra x [F, N] of the scene, as the true array hears them."""
    w = band_weights(F_ER)
    a_f = np.sqrt(w / w.max())
    x = np.zeros((len(F_ER), len(pos)), complex)
    for (th, ph), amp, dr in SC_ER:
        u = unit(np.array([th]), ph)
        for k, f in enumerate(F_ER):
            x[k] += amp * a_f[k] * np.exp(-2j * np.pi * f * 2 * dr / C) * g_t * steer(pos_t, u, f)[:, 0]
    sig = 10 ** (-SNR_ER / 20)
    x += sig * a_f[:, None] ** 0.5 * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)) / np.sqrt(2)
    return x


def ertis_image(pos, x, u_look):
    P = np.zeros(len(u_look))
    for k, f in enumerate(F_ER):
        W = steer(pos, u_look, f) / len(pos)
        P += np.abs(W.conj().T @ x[k]) ** 2
    return P


def peaks_grid(z, tree, xy, rel_db=-25.0):
    """Local maxima on the irregular direction grid (8 neighbors), above rel_db re the maximum."""
    nb = tree.query_ball_point(xy, 1.5 * H_GRID)
    zmax = np.max(z)
    k = [i for i in range(len(z)) if z[i] > zmax * 10 ** (rel_db / 10) and all(z[i] >= z[j] for j in nb[i])]
    return np.array(k, int)


def score(z, uu, tree, xy, tol_deg=8.0, rel_db=-25.0):
    """Number of true reflectors with a peak within tol_deg, and number of other peaks (above rel_db)."""
    k = peaks_grid(z, tree, xy, rel_db)
    ut = np.array([unit(th, ph) for (th, ph), _, _ in SC_ER])
    ang = np.degrees(np.arccos(np.clip(uu[k] @ ut.T, -1, 1)))               # [peaks, refl]
    found = int(np.sum(np.any(ang <= tol_deg, axis=0)))
    spur = int(np.sum(np.all(ang > tol_deg, axis=1)))
    weak = bool(np.any(ang[:, 1] <= tol_deg))
    # the close pair (0 and 2) counts as resolved when each has its own peak, closer to it than to the other one
    near0 = np.flatnonzero((ang[:, 0] <= 4.0) & (ang[:, 0] < ang[:, 2]))
    near2 = np.flatnonzero((ang[:, 2] <= 4.0) & (ang[:, 2] < ang[:, 0]))
    pair = bool(len(near0) and len(near2))
    return found, spur, weak, pair


def fig_ertis():
    pos = ertis()
    r = np.random.default_rng(7)
    pos_t = pos + ERR_POS * r.standard_normal(pos.shape)
    g_t = 10 ** (ERR_GAIN_DB * r.standard_normal(len(pos)) / 20) * np.exp(1j * np.radians(ERR_PHASE)
                                                                         * r.standard_normal(len(pos)))
    gx, gy, ug = ertis_grid()
    w = band_weights(F_ER)
    a_f = w / w.max()                       # power of the matched-filtered echo per frequency, re its maximum
    # psf_matrix normalizes the weights to sum 1, ertis_image does not: rescale K to the image
    Knom = psf_matrix(pos, ug, F_ER, a_f) * a_f.sum()
    Ktrue = psf_matrix(pos, ug, F_ER, a_f, pos_true=pos_t, gains=g_t) * a_f.sum()
    x = ertis_data(pos, pos_t, g_t)
    P = ertis_image(pos, x, ug)
    floor = 10 ** (-SNR_ER / 10) * np.sum(np.sqrt(a_f)) / len(pos)      # the known noise floor of the image
    Pc = np.maximum(P - floor, 0)
    est = {"das": Pc}
    A, AT = mat_ops(Knom)
    L = opnorm2(A, AT, (len(ug),))
    est["wiener"] = wiener(A, AT, Pc, EPS_SEL, L)
    est["rl"] = richardson_lucy(A, AT, Pc, (1000,))[1000]
    est["l1"] = l1_fista(A, AT, Pc, LAM_SEL * np.max(AT(Pc)), L, 2000)
    A2, AT2 = mat_ops(Ktrue)
    L2 = opnorm2(A2, AT2, (len(ug),))
    est["l1_true"] = l1_fista(A2, AT2, Pc, LAM_SEL * np.max(AT2(Pc)), L2, 2000)
    est["rl_true"] = richardson_lucy(A2, AT2, Pc, (1000,))[1000]
    xy = np.stack([gx, gy], 1)
    tree = cKDTree(xy)
    sc = {k: score(np.maximum(v, 0), ug, tree, xy) for k, v in est.items()}
    # level of the strongest estimate within 8 deg of the weak reflector, and of the strongest estimate further than
    # 8 deg from all reflectors (the strongest spurious dot), in dB re the maximum of each estimate (Fable review)
    ut = np.array([unit(th, ph) for (th, ph), _, _ in SC_ER])
    ang = np.degrees(np.arccos(np.clip(ug @ ut.T, -1, 1)))                     # [grid, refl]
    lev = {}
    for k_, v in est.items():
        z = np.maximum(v, 0) / np.max(v)
        at_weak = z[ang[:, 1] <= 8.0].max()
        spur = z[np.all(ang > 8.0, axis=1)].max()
        lev[k_] = (10 * np.log10(max(at_weak, 1e-6)), 10 * np.log10(max(spur, 1e-6)))
    # display: DAS on a fine pixel grid, the deconvolved maps on the cells of the direction grid, each cell grown to
    # its neighbors (maximum over 1.5 grid spacings) so that single cells stay visible
    Xp, Yp, up, inside = laeap_grid(181)
    Pfine = np.where(inside, ertis_image(pos, x, up.reshape(-1, 3)).reshape(Xp.shape) - floor, np.nan)
    d, idx = tree.query(np.stack([Xp.ravel(), Yp.ravel()], 1))
    cellmask = inside & (d.reshape(Xp.shape) <= 0.75 * H_GRID)
    nb = tree.query_ball_point(xy, 1.5 * H_GRID)
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.05], wspace=0.08, hspace=0.32)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(pos[:, 0] * 1e3, pos[:, 1] * 1e3, "o", color=INK, ms=3.5)
    ax.set_aspect("equal")
    ax.set_xlim(45, -45)
    ax.set_ylim(-45, 45)
    ax.set_xticks([-40, -20, 0, 20, 40])
    ax.set_yticks([-40, -20, 0, 20, 40])
    ax.set_xlabel("$p_y$ (mm)", fontsize=9, labelpad=1)
    ax.set_ylabel("$p_z$ (mm)", fontsize=9, labelpad=1)
    ax.tick_params(labelsize=7)
    ax.set_title(f"a) The {len(pos)} Microphones", loc="left", fontsize=9)
    panels = (("das", "b) Delay-and-Sum", gs[0, 1]), ("wiener", "c) Wiener", gs[0, 2]),
              ("rl", "d) Richardson-Lucy", gs[1, 0]), ("l1", "e) L1, Nominal Array", gs[1, 1]),
              ("l1_true", "f) L1, True Array", gs[1, 2]))
    for m, ttl, g in panels:
        ax = fig.add_subplot(g)
        ax.set_facecolor("none")
        if m == "das":
            Z = db(np.maximum(Pfine, 0), floor=-30)
            im = ax.pcolormesh(Xp, Yp, Z, cmap=CMAP, vmin=-30, vmax=0, shading="auto", rasterized=True)
        elif m == "wiener":
            z = np.maximum(est[m], 0)
            Z = np.where(cellmask, db(z, floor=-30)[idx].reshape(Xp.shape), np.nan)
            Z = np.where(inside & ~cellmask, -30, Z)
            im = ax.pcolormesh(Xp, Yp, Z, cmap=CMAP, vmin=-30, vmax=0, shading="auto", rasterized=True)
        else:
            # sparse estimates: each non-zero cell of the direction grid as a dot, colored and sized by its level
            Z = np.where(inside, -30.0, np.nan)
            im = ax.pcolormesh(Xp, Yp, Z, cmap=CMAP, vmin=-30, vmax=0, shading="auto", rasterized=True)
            z = np.maximum(est[m], 0)
            lv = db(z, floor=-30)
            k = np.flatnonzero(lv > -30)
            k = k[np.argsort(lv[k])]
            ax.scatter(gx[k], gy[k], c=lv[k], cmap=CMAP, vmin=-30, vmax=0, s=4 + 40 * (lv[k] + 30) / 30,
                       edgecolors="none", zorder=4)
        graticule(ax, "w")
        ax.text(-1.25, 0.06, "L", fontsize=7, color="w", fontweight="bold")
        ax.text(1.25, 0.06, "R", fontsize=7, color="w", fontweight="bold", ha="right")
        for (th, ph), _, _ in SC_ER:
            ax.plot(*laeap_xy(th, ph), "o", mfc="none", mec="w", ms=8, mew=0.8)
        ax.set_title(ttl, loc="left", fontsize=9)
    for row in (0, 1):
        cax = fig.add_subplot(gs[row, 3])
        cb = fig.colorbar(im, cax=cax)
        cb.ax.set_title("dB", fontsize=7)
        cb.ax.tick_params(labelsize=7)
    fig.subplots_adjust(left=0.07, right=0.95, top=0.95, bottom=0.03)
    print_lines(fig).savefig(FIG / "ertis.pdf")
    plt.close(fig)
    dpos = np.sqrt(np.mean((pos_t - pos) ** 2))
    return dict(score=sc, M=len(ug), dpos=dpos, lev=lev)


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

    K, widths = fig_model()
    fb = np.linspace(F_LO, F_HI, 121)
    Kbb = psf_matrix(ula(), unit(TH, 0.0), fb, band_weights(fb))
    inv = fig_inverse(K, Kbb)
    meth, P4 = fig_methods(K)
    weak = fig_weak(K)
    K2 = bb_dictionary(ula())
    idea = fig_idea(K2)
    bbr = fig_broadband(K2)
    er = fig_ertis()

    cmd("fs", "450")
    cmd("dUla", f"{D_ULA * 1e3:.2f}")
    cmd("apUla", f"{N_ULA * D_ULA * 1e3:.1f}")
    cmd("Mone", f"{M1}")
    cmd("wZeroModel", f"{widths[0]:.1f}"); cmd("wFortyModel", f"{widths[40]:.1f}"); cmd("wSeventyModel",
                                                                                     f"{widths[70]:.1f}")
    cmd("rankNb", f"{inv['40 kHz']}"); cmd("rankBb", f"{inv['20 to 80 kHz']}")
    cmd("kapMax", f"{N_ULA * D_ULA / LAM:.0f}")
    cmd("naiveMin", f"{inv['naive_min']:.2f}")
    cmd("naivePeak", f"{inv['naive_peak']:.2f}")
    cmd("dasPeakFour", f"{inv['das_peak']:.2f}")
    cmd("nSnap", f"{NSNAP}"); cmd("snrNb", f"{SNR_DB:.0f}")
    cmd("epsSel", r"10^{" + f"{int(np.log10(EPS_SEL))}" + "}")
    cmd("lamSel", f"{LAM_SEL:g}")
    cmd("scFourA", f"{SC4[0][0]:.0f}"); cmd("scFourB", f"{SC4[1][0]:.0f}"); cmd("scFourC", f"{-SC4[2][0]:.0f}")
    cmd("scFourLev", f"{10 * np.log10(SC4[2][1]):.0f}")
    cmd("nMc", f"{N_MC}"); cmd("sepFix", f"{SEP_FIX}"); cmd("levFix", f"{LEV_FIX}")
    for m, nm in (("das", "Das"), ("wiener", "Wie"), ("rl", "Rl"), ("l1", "Lone")):
        r = weak["sep"][m]
        cmd("mcSepTwenty" + nm, f"{100 * r[list(SEPS).index(20)]:.0f}")
        cmd("mcSepSix" + nm, f"{100 * r[list(SEPS).index(6)]:.0f}")
        r2 = weak["lev"][m]
        cmd("mcLevThirty" + nm, f"{100 * r2[list(LEVELS).index(-30)]:.0f}")
        cmd("mcLevTwenty" + nm, f"{100 * r2[list(LEVELS).index(-20)]:.0f}")
    # broadband
    cmd("cellCm", f"{CELL * 100:.0f}")
    cmd("dRmm", f"{C / (2 * (F_HI - F_LO)) * 1e3:.1f}")
    cmd("dRnarrowMm", f"{C / (2 * 10e3) * 1e3:.0f}")
    cmd("idA", f"{SC1[0][1]:.0f}"); cmd("idB", f"{-SC1[1][1]:.0f}"); cmd("idC", f"{-SC1[2][1]:.0f}")
    cmd("idRA", f"{SC1[0][0]:.3f}"); cmd("idRB", f"{SC1[1][0]:.3f}"); cmd("idRC", f"{SC1[2][0]:.2f}")
    cmd("idLevB", f"{20 * np.log10(SC1[1][2]):.0f}"); cmd("idLevC", f"{20 * np.log10(SC1[2][2]):.0f}")
    cmd("idDasAtB", f"{idea['das_at_b']:.0f}")
    cmd("idDasSide", f"{idea['das_side']:.0f}")
    cmd("idLoneAtB", f"{idea['l1_at_b']:.0f}")
    for lab, nm in (("flat, 20 to 80 kHz", "Flat"), ("eRTIS call, 20 to 80 kHz", "Call"),
                    ("flat, 35 to 45 kHz", "Narrow")):
        o, g = bbr[lab]
        for mm, mn in ((3, "Three"), (10, "Ten"), (20, "Twenty")):
            cmd("coh" + nm + mn, f"{np.interp(mm * 1e-3, o, g):.2f}")
    # eRTIS
    cmd("erM", f"{er['M']}")
    cmd("erZeta", f"{ZETA_MAX:.0f}")
    cmd("erGridDeg", f"{np.degrees(H_GRID):.1f}")
    cmd("errPos", f"{ERR_POS * 1e3:.2f}"); cmd("errGain", f"{ERR_GAIN_DB:.1f}"); cmd("errPhase", f"{ERR_PHASE:.0f}")
    cmd("snrEr", f"{SNR_ER:.0f}")
    cmd("erWeak", f"{20 * np.log10(SC_ER[1][1]):.0f}")
    u0_, u2_ = unit(*SC_ER[0][0]), unit(*SC_ER[2][0])
    cmd("erPairSep", f"{np.degrees(np.arccos(np.clip(u0_ @ u2_, -1, 1))):.0f}")
    cmd("erPairDb", f"{20 * np.log10(SC_ER[2][1]):.0f}")
    cmd("erOffCm", f"{100 * max(abs(o) for _, _, o in SC_ER):.1f}")
    for m, nm in (("das", "Das"), ("wiener", "Wie"), ("rl", "Rl"), ("l1", "Lone"), ("l1_true", "LoneTrue"),
                  ("rl_true", "RlTrue")):
        f_, s_, w_, p_ = er["score"][m]
        cmd("erPair" + nm, "yes" if p_ else "no")
        cmd("erFound" + nm, f"{f_}")
        cmd("erSpur" + nm, f"{s_}")
        cmd("erWeak" + nm, "yes" if w_ else "no")
        cmd("erWeakLev" + nm, f"{er['lev'][m][0]:.0f}")      # the dot at the weak reflector, dB re the maximum
        cmd("erSpurMax" + nm, f"{er['lev'][m][1]:.0f}")      # the strongest spurious dot, dB re the maximum
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("eRTIS scores", er["score"])


if __name__ == "__main__":
    main()
