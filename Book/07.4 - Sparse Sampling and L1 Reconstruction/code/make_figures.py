"""Figures and numbers for book note 10.5, "Sparse Sampling and L1 Reconstruction". Writes figures/*.pdf and
figures/numbers.tex.

Built up from simple to complex (pebm-notes skill, section 1):
  1. the whole message (idea.pdf): 16 microphones at random over the aperture of a 64-microphone half-wavelength
     line, one frequency (40 kHz), three reflectors on a grid of 181 azimuths: delay-and-sum, the minimum-norm (L2)
     solution and the L1 solution,
  2. the toy problem (balls.pdf): one equation and two unknowns (the L2 and the L1 ball), and 12 random equations with
     32 unknowns,
  3. incoherence (coherence.pdf): the columns of the steering matrix of three layouts of 16 microphones, and the
     success rate of L1 against the number of reflectors, Monte Carlo,
  4. the algorithm (ista.pdf): soft threshold, ISTA against FISTA, and the path over the weight Lambda,
  5. grids (grid.pdf): a reflector between two grid points, and what the grid step costs,
  6. bandwidth (group.pdf): L1 per frequency bin against group sparsity over 20 to 80 kHz,
  7. compressive acquisition (acquisition.pdf): one microphone sampled at random instants, 1 in 8 on average, and
     the echoes recovered with a dictionary of delayed calls,
  8. the real sensor (ertis.pdf): the eRTIS layout (data/mic_coordinates.mat), its call over 20 to 80 kHz, and
     group-sparse reconstruction on the frontal hemisphere.

Notation as in the skill pebm-notes: N microphones at (0, p_y(i), p_z(i)), direction psi = (theta, varphi), steering
vector v_i(psi) = exp(j 2 pi / lambda (psi_y(i) + psi_z(i))), steering matrix V [N x M] of the M grid (look)
directions psi_{0,m}, amplitudes s [M x 1] with N_q non-zero entries (the reflectors), L1 weight Lambda.
In the code, pos [N, 2] holds (p_y(i), p_z(i)) in m.
"""
import sys
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from laeap import from_azel, graticule, laeap_xy  # noqa: E402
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
N_MIC = 16                                  # microphones of the line
N_FULL = 64                                 # microphones a half-wavelength line over the same aperture needs
D_AP = N_FULL * LAM / 2                     # aperture of the sparse lines (m)
TH = np.arange(-90.0, 90.5, 1.0)            # grid of look directions, 1 deg
M_GRID = len(TH)
SNR_DB = 20.0                               # per microphone, for an echo of amplitude 1
FLOOR = -40.0


# ------------------------------------------------------------------ arrays and steering
def random_line(n=N_MIC, ap=D_AP, dmin=LAM / 2, seed=7):
    """n positions at random over [-ap/2, ap/2] (both ends used), at least dmin apart, sorted, centered."""
    r = np.random.default_rng(seed)
    while True:
        y = np.sort(np.r_[0.0, ap, r.uniform(0, ap, n - 2)])
        if np.diff(y).min() >= dmin:
            return np.c_[y - ap / 2, np.zeros(n)]


def regular_line(n=N_MIC, d=LAM / 2):
    y = (np.arange(n) - (n - 1) / 2) * d
    return np.c_[y, np.zeros(n)]


def ertis():
    """The 32 microphones of the eRTIS (data/mic_coordinates.mat, copied from 10.1), centered, in m."""
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    return m - m.mean(0)


def unit(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.stack(np.broadcast_arrays(np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)), -1)


def steering(pos, az, el=0.0, f=F0):
    """Steering matrix V [N x M] for the directions (az, el) (deg, broadcast) at frequency f."""
    u = unit(np.atleast_1d(az), el).reshape(-1, 3)
    return np.exp(2j * np.pi * f / C * (pos @ u[:, 1:].T))


def db(p, ref=None, floor=FLOOR):
    p = np.abs(np.asarray(p))
    r = p.max() if ref is None else ref
    with np.errstate(divide="ignore"):
        return np.maximum(20 * np.log10(np.maximum(p / r, 1e-12)), floor)


# ------------------------------------------------------------------ solvers
def soft(z, t):
    """Complex soft threshold: shrink |z| by t, keep the phase."""
    a = np.abs(z)
    return z * np.maximum(1 - t / np.maximum(a, 1e-30), 0)


def fista(V, X, lam, n_iter=1000, accel=True, track=False):
    """min_s 1/2 ||x - V s||^2 + lam ||s||_1 for every row x of X [B, N] (complex), s [B, M]. lam scalar or [B]."""
    X = np.atleast_2d(X)
    Lc = np.linalg.norm(V, 2) ** 2
    lam = np.broadcast_to(np.asarray(lam, float), (X.shape[0],))[:, None]
    VH = V.conj().T
    s = np.zeros((X.shape[0], V.shape[1]), complex)
    z, t = s.copy(), 1.0
    obj = []
    for _ in range(n_iter):
        g = (z @ V.T - X) @ VH.T
        s_new = soft(z - g / Lc, lam / Lc)
        if accel:
            t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
            z = s_new + (t - 1) / t_new * (s_new - s)
            t = t_new
        else:
            z = s_new
        s = s_new
        if track:
            r = X - s @ V.T
            obj.append(float(0.5 * np.sum(np.abs(r) ** 2) + lam[0, 0] * np.sum(np.abs(s))))
    return (s, np.array(obj)) if track else s


def fista_group(A, X, lam, n_iter=800):
    """Group sparsity over frequency: min sum_f 1/2 ||x(f) - V(f) s(f)||^2 + lam sum_m ||s_m(.)||_2.
    A [F, N, M], X [F, N]. Returns S [F, M]."""
    Lc = max(np.linalg.norm(a, 2) ** 2 for a in A)
    AH = np.conj(np.transpose(A, (0, 2, 1)))
    S = np.zeros((A.shape[0], A.shape[2]), complex)
    Z, t = S.copy(), 1.0
    for _ in range(n_iter):
        G = np.einsum("fmn,fn->fm", AH, np.einsum("fnm,fm->fn", A, Z) - X)
        Y = Z - G / Lc
        nrm = np.sqrt(np.sum(np.abs(Y) ** 2, 0))
        S_new = Y * np.maximum(1 - lam / Lc / np.maximum(nrm, 1e-30), 0)[None]
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        Z = S_new + (t - 1) / t_new * (S_new - S)
        S, t = S_new, t_new
    return S


def min_norm(V, x, rel=1e-3):
    """Minimum-norm (L2) solution s = V^H (V V^H + delta I)^-1 x, delta small (Tikhonov in the limit)."""
    G = V @ V.conj().T
    return V.conj().T @ np.linalg.solve(G + rel * np.trace(G).real / len(G) * np.eye(len(G)), x)


def peaks(a, q):
    """Indices of the q largest local maxima of |a| along the last axis."""
    a = np.abs(a)
    p = np.r_[a[0] > a[1], (a[1:-1] >= a[:-2]) & (a[1:-1] >= a[2:]) & (a[1:-1] > 0), a[-1] > a[-2]]
    idx = np.flatnonzero(p)
    return idx[np.argsort(a[idx])[::-1][:q]]


rng = np.random.default_rng(105)


def noise(shape, snr_db=SNR_DB):
    s = 10 ** (-snr_db / 20) / np.sqrt(2)
    return s * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


# ------------------------------------------------------------------ figure 1: the whole message
SCENE = [(-35.0, 1.0), (8.0, 0.8), (13.0, 0.3)]        # theta (deg, on the grid), amplitude
LAM_FRAC = 0.05


def scene_x(pos, scene, f=F0, snr_db=SNR_DB, phases=None):
    az = np.array([s[0] for s in scene])
    a = np.array([s[1] for s in scene], complex)
    ph = rng.uniform(0, 2 * np.pi, len(scene)) if phases is None else phases
    return steering(pos, az, 0.0, f) @ (a * np.exp(1j * ph)) + noise(len(pos), snr_db)


def fig_idea():
    pos = random_line()
    V = steering(pos, TH)
    x = scene_x(pos, SCENE, phases=np.array([0.3, 2.1, 4.0]))
    das = V.conj().T @ x / N_MIC
    l2 = min_norm(V, x)
    lam_max = np.abs(V.conj().T @ x).max()
    s1 = fista(V, x, LAM_FRAC * lam_max, 3000)[0]
    fig = plt.figure(figsize=(7.2, 2.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.8, 2.0], wspace=0.28)
    ax = fig.add_subplot(gs[0])
    full = regular_line(N_FULL)
    ax.plot(full[:, 0] * 1e3, np.full(N_FULL, 0.0), "o", ms=2.6, mfc="none", mec=GREY, mew=0.6,
            label=f"{N_FULL} at $\\lambda/2$ (Nyquist)")
    ax.plot(pos[:, 0] * 1e3, np.full(N_MIC, 1.0), "o", ms=3, color=MAGENTA, label=f"{N_MIC} at random")
    ax.set_xlim(160, -160)
    ax.set_ylim(-1.2, 2.0)
    ax.set_yticks([])
    ax.set_xlabel(r"$p_y$ (mm), left $\leftarrow$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1, **LEG)
    ax.set_title("a) The Array", loc="left", fontsize=10, pad=11)          # level with b
    ax = fig.add_subplot(gs[1])
    ax.plot(TH, db(das), color=GREY, lw=1.0, label="delay-and-sum")
    ax.plot(TH, db(l2), color=TEAL, lw=1.0, label="minimum norm (L2)")
    v = db(s1)
    nz = v > FLOOR
    ax.vlines(TH[nz], FLOOR, v[nz], color=MAGENTA, lw=1.6)
    ax.plot(TH[nz], v[nz], "o", color=MAGENTA, ms=3.5, label="L1")
    for th, a in SCENE:
        ax.plot([th], [3.5], "v", color=INK, ms=5, clip_on=False, zorder=9)
    ax.set_xlim(-90, 90)
    ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    ax.set_ylim(FLOOR, 2)
    ax.set_xlabel(r"Look direction $\theta_0$ (" + DEG + ")")
    ax.set_ylabel("Amplitude (dB re max)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.29), ncol=3, **LEG)
    ax.set_title(r"b) One Ping, 16 Equations, 181 Unknowns", loc="left", fontsize=10, pad=11)
    fig.subplots_adjust(bottom=0.3)
    print_lines(fig).savefig(FIG / "idea.pdf")
    plt.close(fig)
    # numbers: sidelobe of DAS outside the main lobes, level of the weak reflector in DAS and L1
    k3 = np.argmin(np.abs(TH - SCENE[2][0]))
    found = TH[nz]
    away = np.ones(M_GRID, bool)
    for th, _ in SCENE:
        away &= np.abs(TH - th) > 3
    ti = [int(np.argmin(np.abs(TH - th))) for th, _ in SCENE]
    extra = np.ones(M_GRID, bool)
    extra[ti] = False
    return dict(das_weak=db(das)[k3], das_sl=db(das)[away].max(), n_nz=int(nz.sum()), found=found,
                l1_levels=v[ti], l2_sl=db(l2)[away].max(), spur=v[extra].max())


# ------------------------------------------------------------------ figure 2: the toy problem
def fig_balls():
    a = np.array([1.0, 0.45])                    # one equation a1 q1 + a2 q2 = b
    b = 1.0
    out = {}
    fig = plt.figure(figsize=(7.2, 2.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.55], wspace=0.5)
    q1 = np.linspace(-0.6, 1.6, 2)
    for k, (nm, ttl) in enumerate((("L2", "a) The L2 Ball"), ("L1", "b) The L1 Ball"))):
        ax = fig.add_subplot(gs[k])
        ax.plot(q1, (b - a[0] * q1) / a[1], color=INK, lw=1.0)
        ax.axhline(0, color=GREY, lw=0.6)
        ax.axvline(0, color=GREY, lw=0.6)
        if nm == "L2":
            q = a * b / (a @ a)
            r = np.linalg.norm(q)
            t = np.linspace(0, 2 * np.pi, 200)
            for rr, al in ((r, 1.0), (0.6 * r, 0.35), (0.3 * r, 0.2)):
                ax.plot(rr * np.cos(t), rr * np.sin(t), color=TEAL, lw=1.2, alpha=al)
            ax.plot(*q, "o", color=TEAL, ms=5)
            ax.annotate("both non-zero", q, xytext=(0.45, 1.55), fontsize=8, color=TEAL,
                        arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.6))
        else:
            q = np.array([b / a[0], 0.0])
            r = np.abs(q).sum()
            for rr, al in ((r, 1.0), (0.6 * r, 0.35), (0.3 * r, 0.2)):
                ax.plot([rr, 0, -rr, 0, rr], [0, rr, 0, -rr, 0], color=MAGENTA, lw=1.2, alpha=al)
            ax.plot(*q, "o", color=MAGENTA, ms=5)
            ax.annotate("$s_2 = 0$", q, xytext=(1.2, 0.9), fontsize=8, color=MAGENTA,
                        arrowprops=dict(arrowstyle="-", color=MAGENTA, lw=0.6))
        out[nm] = q
        ax.set_xlim(-1.3, 1.7)
        ax.set_ylim(-1.3, 2.4)
        ax.set_aspect("equal")
        ax.set_xlabel("$s_1$")
        ax.set_ylabel("$s_2$", labelpad=1)
        ax.set_title(ttl, loc="left", fontsize=10)
    # 12 random real equations, 32 unknowns, 3 non-zero
    r = np.random.default_rng(3)
    Nn, Mm = 12, 32
    A = r.standard_normal((Nn, Mm)) / np.sqrt(Nn)
    s0 = np.zeros(Mm)
    s0[[5, 17, 26]] = [1.0, -0.7, 0.5]
    y = A @ s0
    l2 = A.T @ np.linalg.solve(A @ A.T, y)
    l1 = fista(A.astype(complex), y.astype(complex), 1e-3, 20000)[0].real
    ax = fig.add_subplot(gs[2])
    m = np.arange(Mm) + 1
    ax.axhline(0, color=GREY, lw=0.6)
    ax.vlines(m - 0.18, 0, l2, color=TEAL, lw=1.6)
    ax.plot(m - 0.18, l2, "o", color=TEAL, ms=2.8, label="minimum norm (L2)")
    ax.vlines(m + 0.18, 0, l1, color=MAGENTA, lw=1.6)
    ax.plot((m + 0.18)[np.abs(l1) > 1e-3], l1[np.abs(l1) > 1e-3], "o", color=MAGENTA, ms=2.8, label="L1")
    ax.plot(m[s0 != 0], s0[s0 != 0], "^", mfc="none", mec=INK, ms=7, mew=0.9, label="true $\\vec s$")
    ax.set_xlim(0, Mm + 1)
    ax.set_xlabel("Entry $m$")
    ax.set_ylabel("$s_m$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.29), ncol=3, **LEG)
    ax.set_title(r"c) 12 Equations, 32 Unknowns", loc="left", fontsize=10)
    fig.subplots_adjust(bottom=0.27)
    a0 = fig.axes[0]                                             # c as tall as the equal-aspect balls: titles level
    a0.apply_aspect()
    pa, pc = a0.get_position(), ax.get_position()
    ax.set_position([pc.x0, pa.y0, pc.width, pa.height])
    print_lines(fig).savefig(FIG / "balls.pdf")
    plt.close(fig)
    out["l1err"] = np.abs(l1 - s0).max()
    out["l2nz"] = int(np.sum(np.abs(l2) > 0.05 * np.abs(l2).max()))
    out["l2peak"] = np.abs(l2).max()
    return out


# ------------------------------------------------------------------ figure 3: incoherence
LAYOUTS = (("random sparse", MAGENTA), ("dense, $\\lambda/2$", TEAL), ("regular sparse, $2\\lambda$", GREY))
Q_LIST = np.arange(1, 9)
N_TRIALS = 200
SEP_MIN = 3.0                       # minimum distance between reflectors (deg)


def layouts():
    return {"random sparse": random_line(), "dense, $\\lambda/2$": regular_line(N_MIC, LAM / 2),
            "regular sparse, $2\\lambda$": regular_line(N_MIC, 2 * LAM)}


def draw_scene(q, r):
    while True:
        idx = np.sort(r.choice(np.flatnonzero(np.abs(TH) <= 75), q, replace=False))
        if q == 1 or np.diff(TH[idx]).min() >= SEP_MIN:
            return idx


def fig_coherence():
    L = layouts()
    r = np.random.default_rng(11)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw=dict(wspace=0.3))
    ax = axs[0]
    m0 = np.argmin(np.abs(TH - 0))
    coh = {}
    for nm, col in LAYOUTS[::-1]:
        V = steering(L[nm], TH)
        c = np.abs(V.conj().T @ V[:, m0]) / N_MIC
        coh[nm] = c
        ax.plot(TH, c, color=col, lw=1.4 if col == MAGENTA else 1.0, label=nm)
    ax.set_xlim(-90, 90)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"Direction of column $\theta_{0,m}$ (" + DEG + ")")
    ax.set_ylabel(r"$|\vec v^H(\psi_{0,m}) \cdot \vec v(0)| / N$")
    ax.set_title(r"a) Columns Against $\theta_0 = 0^\circ$", loc="left", fontsize=10)
    ax = axs[1]
    rate = {}
    for nm, col in LAYOUTS[::-1]:
        V = steering(L[nm], TH)
        ok = []
        for q in Q_LIST:
            idx = [draw_scene(q, r) for _ in range(N_TRIALS)]
            S = np.zeros((N_TRIALS, M_GRID), complex)
            for t, ii in enumerate(idx):
                S[t, ii] = r.uniform(0.5, 1.0, q) * np.exp(2j * np.pi * r.uniform(0, 1, q))
            X = S @ V.T + noise((N_TRIALS, N_MIC))
            lam = LAM_FRAC * np.abs(X @ V.conj()).max(1)
            Sh = fista(V, X, lam, 1500)
            succ = 0
            for t, ii in enumerate(idx):
                p = TH[peaks(Sh[t], q)]
                succ += all(np.min(np.abs(p - TH[i])) <= 1.0 for i in ii) if len(p) else 0
            ok.append(succ / N_TRIALS)
        rate[nm] = np.array(ok)
        ax.plot(Q_LIST, 100 * rate[nm], "o-", color=col, lw=1.4 if col == MAGENTA else 1.0, ms=3.5, label=nm)
    ax.set_xlabel("Number of reflectors $N_q$")
    ax.set_ylabel("Found (%)")
    ax.set_ylim(-3, 103)
    ax.set_xticks(Q_LIST)
    ax.set_title(r"b) L1 With 16 Microphones", loc="left", fontsize=10)
    h, lb = axs[1].get_legend_handles_labels()
    fig.legend(h[::-1], lb[::-1], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), **LEG)
    fig.subplots_adjust(bottom=0.3)
    print_lines(fig).savefig(FIG / "coherence.pdf")
    plt.close(fig)
    # coherence outside the main lobe (beyond the first zero of each layout)
    xi = {}
    for nm in coh:
        c = coh[nm]
        k = m0
        while k < M_GRID - 1 and c[k + 1] <= c[k]:
            k += 1
        half = k - m0
        out = np.r_[c[:m0 - half], c[m0 + half + 1:]]
        xi[nm] = out.max()
    return dict(rate=rate, xi=xi)


# ------------------------------------------------------------------ figure 4: the algorithm
def fig_ista():
    pos = random_line()
    V = steering(pos, TH)
    x = scene_x(pos, SCENE, phases=np.array([0.3, 2.1, 4.0]))
    lam_max = np.abs(V.conj().T @ x).max()
    lam = LAM_FRAC * lam_max
    s_ref = fista(V, x, lam, 30000)[0]
    f_ref = 0.5 * np.sum(np.abs(x - V @ s_ref) ** 2) + lam * np.sum(np.abs(s_ref))
    _, o_ista = fista(V, x, lam, 2000, accel=False, track=True)
    _, o_fista = fista(V, x, lam, 2000, accel=True, track=True)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.45))
    ax = axs[0]
    z = np.linspace(-2, 2, 401)
    ax.plot(z, z, color=GREY, lw=0.9, ls="--", label="identity")
    ax.plot(z, np.sign(z) * np.maximum(np.abs(z) - 0.6, 0), color=MAGENTA, lw=1.6, label="soft threshold")
    ax.annotate("", xy=(-0.6, -0.25), xytext=(0.6, -0.25), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.7))
    ax.text(0, -0.75, r"$2\varsigma\Lambda$", ha="center", va="top", fontsize=9)
    ax.set_xlabel("$z$")
    ax.set_ylabel(r"$\mathcal{S}_{\varsigma\Lambda}(z)$")
    ax.set_aspect("equal")
    ax.set_title("a) Soft Threshold", loc="left", fontsize=10)
    ax = axs[1]
    h = np.arange(1, 2001)
    rel = lambda o: np.maximum((o - f_ref) / f_ref, 1e-12)  # noqa: E731
    ax.loglog(h, rel(o_ista), color=TEAL, lw=1.2, label="ISTA")
    ax.loglog(h, rel(o_fista), color=MAGENTA, lw=1.4, label="FISTA")
    ax.set_xlabel("Iteration $h$")
    ax.set_ylabel("Relative excess cost")
    ax.set_ylim(1e-8, 10)
    ax.set_title("b) Convergence", loc="left", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.31), ncol=2, **LEG)
    ax = axs[2]
    fr = np.geomspace(1.0, 0.005, 60)
    S = fista(V, np.tile(x, (len(fr), 1)), fr * lam_max, 3000)
    true_idx = [np.argmin(np.abs(TH - th)) for th, _ in SCENE]
    others = [m for m in range(M_GRID) if m not in true_idx]
    for m in others:
        if np.abs(S[:, m]).max() > 1e-3:
            ax.semilogx(fr, np.abs(S[:, m]), color=GREY, lw=0.7)
    for m in true_idx:
        ax.semilogx(fr, np.abs(S[:, m]), color=MAGENTA, lw=1.4)
    ax.axvline(LAM_FRAC, color=INK, lw=0.7, ls=":")
    ax.plot([], [], color=MAGENTA, lw=1.4, label="true directions")
    ax.plot([], [], color=GREY, lw=0.7, label="other directions")
    ax.set_xlim(1.0, 0.005)
    ax.set_xlabel(r"$\Lambda / \Lambda_{\max}$")
    ax.set_ylabel(r"$|s_m|$")
    ax.set_title(r"c) The Weight $\Lambda$", loc="left", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=1, **LEG)
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1, **LEG)
    fig.subplots_adjust(bottom=0.3)
    fig.savefig(FIG / "ista.pdf")
    plt.close(fig)
    it = lambda o, tol: int(np.argmax(rel(o) < tol)) + 1 if np.any(rel(o) < tol) else 99999  # noqa: E731
    # the smallest Lambda at which no spurious direction carries more than 10 % of the largest amplitude
    spur = np.array([np.abs(S[k, others]).max() / np.abs(S[k]).max() if np.abs(S[k]).max() > 0 else 0
                     for k in range(len(fr))])
    weak = np.abs(S[:, true_idx[2]])
    first_weak = fr[np.argmax(weak > 0)]
    s_fin = np.abs(s_ref)
    return dict(it_ista=it(o_ista, 1e-4), it_fista=it(o_fista, 1e-4), first_weak=first_weak,
                spur_small=spur[-1], amp=[s_fin[i] for i in true_idx])


# ------------------------------------------------------------------ figure 5: grids
def fig_grid():
    pos = random_line()
    V = steering(pos, TH)
    out = {}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.45), gridspec_kw=dict(wspace=0.32))
    ax = axs[0]
    for th, col, lab, dx in ((10.0, MAGENTA, r"on the grid, $10^\circ$", -0.12),
                             (10.5, GREY, r"between, $10.5^\circ$", 0.12)):
        x = scene_x(pos, [(th, 1.0)], phases=np.array([0.0]), snr_db=40)
        s = fista(V, x, LAM_FRAC * np.abs(V.conj().T @ x).max(), 3000)[0]
        a = np.abs(s)
        ax.vlines(TH + dx, 0, a, color=col, lw=2.0)
        nzm = a > 1e-3
        ax.plot(TH[nzm] + dx, a[nzm], "o", color=col, ms=3.5, label=lab)
        out[th] = a
    ax.plot([10.0], [1.07], "v", color=INK, ms=5)
    ax.plot([10.5], [1.07], "v", mfc="none", mec=INK, ms=5)
    ax.set_xlim(5.5, 14.5)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel(r"Look direction $\theta_0$ (" + DEG + ")")
    ax.set_ylabel(r"$|s_m|$")
    ax.set_title("a) A Reflector Between Two Grid Points", loc="left", fontsize=10, pad=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=2, **LEG)
    ax = axs[1]
    # beam pattern of the line at 40 kHz around broadside, as a function of the offset
    off = np.linspace(0, 3.0, 601)
    B = np.abs(steering(pos, off).conj().T @ steering(pos, 0.0)[:, 0]) / N_MIC
    k = np.argmax(B ** 2 < 0.5)
    w3 = 2 * off[k]
    steps = np.linspace(0.05, 1.6, 200) * w3
    Bn = np.interp(steps, off, B)                       # coherence of neighboring columns
    mis = 1 - np.interp(steps / 2, off, B) ** 2          # energy the nearest column cannot explain
    ax.plot(steps / w3, Bn, color=GREY, lw=1.2, label="coherence of neighbors $B(\\Delta\\theta_g)$")
    ax.plot(steps / w3, mis, color=MAGENTA, lw=1.4, label="model error, $1 - B^2(\\Delta\\theta_g/2)$")
    ax.axhline(10 ** (-SNR_DB / 10), color=INK, lw=0.6, ls=":")
    ax.text(1.58, 10 ** (-SNR_DB / 10) + 0.03, f"noise at {SNR_DB:.0f} dB SNR", ha="right", fontsize=7.5)
    ax.set_xlim(0, 1.6)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"Grid step $\Delta\theta_g$ / main-lobe width")
    ax.set_ylabel("Fraction")
    ax.set_title("b) Coherence and Model Error Against Grid Step", loc="left", fontsize=10, pad=11)   # level with a
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=1, **LEG)
    fig.subplots_adjust(bottom=0.3)
    print_lines(fig).savefig(FIG / "grid.pdf")
    plt.close(fig)
    a = out[10.5]
    i10, i11 = np.argmin(np.abs(TH - 10)), np.argmin(np.abs(TH - 11))
    out["split"] = (a[i10], a[i11])
    out["w3"] = w3
    out["mis_onedeg"] = 1 - np.interp(0.5, off, B) ** 2
    out["Bn_onedeg"] = np.interp(1.0, off, B)
    return out


# ------------------------------------------------------------------ the call
def call_spectrum(freqs):
    """|S_b(f)| of the eRTIS call (hyperbolic sweep 80 to 20 kHz, 2.5 ms, 5 % raised-cosine ramps) at freqs."""
    n = int(round(T_CALL * FS))
    t = np.arange(n) / FS
    b = (1 / F_LO - 1 / F_HI) / T_CALL
    s = np.cos(2 * np.pi / b * np.log1p(b * F_HI * t))
    rn = int(0.05 * n)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(rn) / rn)
    s[:rn] *= ramp
    s[-rn:] *= ramp[::-1]
    f = np.fft.rfftfreq(1 << 16, 1 / FS)
    return np.interp(freqs, f, np.abs(np.fft.rfft(s, 1 << 16))), s


# ------------------------------------------------------------------ figure 6: group sparsity over frequency
FB = np.linspace(F_LO, F_HI, 16)
GROUP_SCENE = [(-20.0, 1.0), (24.0, 0.8), (28.0, 0.5)]
GROUP_SNR = 0.0


def broadband_x(pos, scene, freqs, snr_db, el=None, spec=True):
    """Per-bin snapshots x(f) [F, N] of the matched-filtered echoes of one range cell: amplitude a_q times the
    matched-filtered call spectrum |S_b(f)|^2 (normalized to a mean of 1 in power), a random phase per reflector
    (its position inside the range cell), noise per bin at snr_db."""
    Sb = call_spectrum(freqs)[0] ** 2 if spec else np.ones(len(freqs))
    Sb = Sb / np.sqrt(np.mean(Sb ** 2))
    X = np.zeros((len(freqs), len(pos)), complex)
    tau = rng.uniform(0, 1 / F_LO, len(scene))
    for k, f in enumerate(freqs):
        for q, sc in enumerate(scene):
            th, a = sc[0], sc[-1]
            e = 0.0 if el is None else sc[1]
            X[k] += a * Sb[k] * np.exp(-2j * np.pi * f * tau[q]) * steering(pos, th, e, f)[:, 0]
        X[k] += noise(len(pos), snr_db)
    return X


def fig_group():
    pos = random_line()
    A = np.stack([steering(pos, TH, 0.0, f) for f in FB])
    X = broadband_x(pos, GROUP_SCENE, FB, GROUP_SNR, spec=False)
    das = np.mean(np.abs(np.einsum("fnm,fn->fm", A.conj(), X) / N_MIC) ** 2, 0)
    per = np.zeros((len(FB), M_GRID))
    for k in range(len(FB)):
        lm = np.abs(A[k].conj().T @ X[k]).max()
        per[k] = np.abs(fista(A[k], X[k], 0.3 * lm, 1500)[0])
    lmg = np.sqrt(np.sum(np.abs(np.einsum("fnm,fn->fm", A.conj(), X)) ** 2, 0)).max()
    G = fista_group(A, X, 0.3 * lmg, 1500)
    gn = np.sqrt(np.sum(np.abs(G) ** 2, 0))
    fig = plt.figure(figsize=(7.2, 2.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 0.04, 0.62, 1.3], wspace=0.12)
    ax = fig.add_subplot(gs[0])
    im = ax.pcolormesh(TH, FB / 1e3, 20 * np.log10(np.maximum(per / per.max(), 1e-3)), cmap=CMAP, vmin=-30, vmax=0,
                       shading="nearest", rasterized=True)
    for th, _ in GROUP_SCENE:
        ax.plot([th], [F_HI / 1e3 + 4.5], "v", color=INK, ms=5, clip_on=False)
    ax.set_xlim(-60, 60)
    ax.set_xticks([-60, -30, 0, 30, 60])
    ax.set_xlabel(r"Look direction $\theta_0$ (" + DEG + ")")
    ax.set_ylabel("Frequency $f$ (kHz)")
    ax.grid(False)
    ax.set_title("a) L1 per Frequency Bin", loc="left", fontsize=10, pad=11)
    cax = fig.add_subplot(gs[1])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("dB", fontsize=7, labelpad=5)                 # beside the bar, clear of the panel title and ticks
    cb.ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[3])
    ax.plot(TH, np.maximum(10 * np.log10(das / das.max()), FLOOR), color=GREY, lw=1.0, label="delay-and-sum")
    ps = np.sqrt(np.mean(per ** 2, 0))
    ax.plot(TH, db(ps), color=TEAL, lw=1.0, label="L1 per bin, then averaged")
    v = db(gn)
    nz = v > FLOOR
    ax.vlines(TH[nz], FLOOR, v[nz], color=MAGENTA, lw=1.6)
    ax.plot(TH[nz], v[nz], "o", color=MAGENTA, ms=3.5, label="group L1 over the band")
    for th, _ in GROUP_SCENE:
        ax.plot([th], [3.5], "v", color=INK, ms=5, clip_on=False, zorder=9)
    ax.set_xlim(-60, 60)
    ax.set_xticks([-60, -30, 0, 30, 60])
    ax.set_ylim(FLOOR, 2)
    ax.set_xlabel(r"Look direction $\theta_0$ (" + DEG + ")")
    ax.set_ylabel("Level (dB re max)")
    ax.set_title("b) Over the Band, 20 to 80 kHz", loc="left", fontsize=10, pad=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.29), ncol=2, **LEG)
    fig.subplots_adjust(bottom=0.3)
    print_lines(fig).savefig(FIG / "group.pdf")
    plt.close(fig)
    # numbers: per-bin success, the group result
    true_idx = [np.argmin(np.abs(TH - th)) for th, _ in GROUP_SCENE]
    hits = 0
    for k in range(len(FB)):
        p = TH[peaks(per[k], 3)]
        hits += all(np.min(np.abs(p - TH[i])) <= 1 for i in true_idx)
    return dict(bins_ok=hits, n_found=int(nz.sum()), found=TH[nz], levels=v[nz],
                spur=np.max([v[j] for j in np.flatnonzero(nz) if min(abs(TH[j] - TH[i]) for i in true_idx) > 1],
                            initial=FLOOR))


# ------------------------------------------------------------------ figure 7: compressive acquisition
ACQ_DEC = 8                       # on average one sample in 8
ACQ_ECHOES = [(1.3000, 1.0), (1.3150, 0.6), (1.3600, 0.35)]      # range r (m), amplitude
ACQ_SNR = 20.0


def fig_acquisition():
    _, s = call_spectrum(np.array([40e3]))
    K = 4096                                  # window of 9.1 ms at 450 kHz
    r0 = ACQ_ECHOES[0][0] - 0.1
    t0 = 2 * r0 / C
    n_call = len(s)
    G = K - n_call                            # delays inside the window (whole samples)
    nfft = 2 * K
    Sf = np.fft.fft(s, nfft)

    def Phi(a):                               # reflectivity over delays [.., G] -> signal [.., K]
        return np.fft.ifft(np.fft.fft(a, nfft) * Sf, axis=-1)[..., :K].real

    def PhiT(y):                              # adjoint: correlation with the call
        return np.fft.ifft(np.fft.fft(y, nfft) * np.conj(Sf), axis=-1)[..., :G].real

    a0 = np.zeros(G)
    for r, amp in ACQ_ECHOES:
        a0[int(round((2 * r / C - t0) * FS))] = amp
    y_full = Phi(a0)
    sig = np.sqrt(np.mean(y_full[y_full != 0] ** 2)) if np.any(y_full) else 1
    r_ = np.random.default_rng(21)
    y_full = y_full + sig * 10 ** (-ACQ_SNR / 20) * r_.standard_normal(K)
    R = K // ACQ_DEC
    keep = np.sort(r_.choice(K, R, replace=False))
    mask = np.zeros(K)
    mask[keep] = 1.0
    # L1 on the random samples: min 1/2 ||m (y - Phi a)||^2 + lam ||a||_1, real FISTA
    ym = mask * y_full
    Lc = (np.abs(Sf) ** 2).max()
    g0 = PhiT(ym)
    lam = 0.08 * np.abs(g0).max()
    a = np.zeros(G)
    z, t = a.copy(), 1.0
    for _ in range(3000):
        g = PhiT(mask * (Phi(z)) - ym)
        an = np.sign(z - g / Lc) * np.maximum(np.abs(z - g / Lc) - lam / Lc, 0)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = an + (t - 1) / tn * (an - a)
        a, t = an, tn
    mf_full = np.abs(PhiT(y_full) + 1j * PhiT(np.imag(_analytic(y_full))))
    mf_rand = np.abs(PhiT(ym) + 1j * PhiT(np.imag(_analytic(ym))))
    tt = np.arange(K) / FS
    rr = C * (t0 + np.arange(G) / FS) / 2
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw=dict(wspace=0.3, width_ratios=[1, 1.25]))
    ax = axs[0]
    k0 = int(round((2 * ACQ_ECHOES[0][0] / C - t0) * FS)) + 400
    win = slice(k0, k0 + 180)
    ax.plot((tt[win] - tt[k0]) * 1e6, y_full[win], color=GREY, lw=0.8, label="all samples, 450 kHz")
    kk = keep[(keep >= win.start) & (keep < win.stop)]
    ax.plot((tt[kk] - tt[k0]) * 1e6, y_full[kk], "o", color=MAGENTA, ms=3.5, label=f"1 in {ACQ_DEC} at random")
    ax.set_xlabel(r"Time ($\mu$s)")
    ax.set_ylabel(r"$s_{M_i}[k]$")
    ax.set_title("a) Random Samples", loc="left", fontsize=10, pad=11)          # level with b
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=1, **LEG)
    ax = axs[1]
    sel = (rr > 1.27) & (rr < 1.40)
    ref = mf_full[sel].max()
    ax.plot(rr[sel], db(mf_full[sel], ref), color=GREY, lw=1.0, label="matched filter, all samples")
    ax.plot(rr[sel], db(mf_rand[sel], mf_rand[sel].max()), color=TEAL, lw=1.0,
            label="matched filter, random samples")
    v = db(a[sel], np.abs(a).max())
    nz = v > FLOOR
    ax.vlines(rr[sel][nz], FLOOR, v[nz], color=MAGENTA, lw=1.4)
    ax.plot(rr[sel][nz], v[nz], "o", color=MAGENTA, ms=3, label="L1, random samples")
    for r, amp in ACQ_ECHOES:
        ax.plot([r], [3.5], "v", color=INK, ms=5, clip_on=False, zorder=9)
    ax.set_ylim(FLOOR, 2)
    ax.set_xlim(1.27, 1.40)
    ax.set_xlabel("Range $r$ (m)")
    ax.set_ylabel("Level (dB re max)")
    ax.set_title("b) Matched Filter and L1 Reconstruction", loc="left", fontsize=10, pad=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=1, **LEG)
    fig.subplots_adjust(bottom=0.32)
    print_lines(fig).savefig(FIG / "acquisition.pdf")
    plt.close(fig)
    found = rr[np.abs(a) > 0]
    true_k = [int(round((2 * r / C - t0) * FS)) for r, _ in ACQ_ECHOES]
    lev = [20 * np.log10(np.abs(a[k]) / np.abs(a).max()) if a[k] != 0 else -99 for k in true_k]
    return dict(K=K, R=R, G=G, n_found=int(np.sum(np.abs(a) > 0)), lev=lev,
                spur=db(np.where(np.isin(np.arange(G), true_k), 0, a), np.abs(a).max()).max(),
                rate=FS / ACQ_DEC / 1e3, ncall=n_call)


def _analytic(y):
    Y = np.fft.fft(y)
    n = len(y)
    h = np.zeros(n)
    h[0] = 1
    h[1:n // 2] = 2
    h[n // 2] = 1
    return np.fft.ifft(Y * h)


# ------------------------------------------------------------------ figure 8: the eRTIS
FE = np.linspace(F_LO, F_HI, 24)
E_AZ = np.arange(-60.0, 60.5, 2.0)
E_EL = np.arange(-40.0, 40.5, 2.0)
E_SCENE = [(-25.0, 10.0, 1.0), (14.0, -4.0, 0.7), (21.0, -4.0, 0.5), (32.0, 20.0, 0.25)]   # theta, varphi, amplitude
E_SNR = 5.0
E_ITER = 1500                                   # FISTA iterations on the eRTIS


def fig_ertis():
    pos = ertis()
    AZ, EL = np.meshgrid(E_AZ, E_EL, indexing="ij")
    az, el = AZ.ravel(), EL.ravel()
    A = np.stack([steering(pos, az, el, f) for f in FE])                  # [F, N, M]
    X = broadband_x(pos, E_SCENE, FE, E_SNR, el=True)
    B = np.einsum("fnm,fn->fm", A.conj(), X) / len(pos)
    das = np.mean(np.abs(B) ** 2, 0)            # the data already carry the matched-filtered spectrum
    lmg = np.sqrt(np.sum(np.abs(B * len(pos)) ** 2, 0)).max()
    G = fista_group(A, X, 0.15 * lmg, E_ITER)
    gn = np.sqrt(np.sum(np.abs(G) ** 2, 0))
    fig = plt.figure(figsize=(7.2, 3.1))
    gs = fig.add_gridspec(1, 4, width_ratios=[0.55, 1, 1, 0.05], wspace=0.08)   # a) half as wide, b), c) larger
    ax = fig.add_subplot(gs[0])
    ax.plot(pos[:, 0] * 1e3, pos[:, 1] * 1e3, "o", color=INK, ms=3.0, mec="none")
    ax.set_aspect("equal")
    ax.set_xlim(45, -45)
    ax.set_ylim(-45, 45)
    ax.set_xticks([-30, 0, 30])
    ax.set_yticks([-30, 0, 30])
    ax.tick_params(labelsize=8)
    ax.set_xlabel(r"$p_y$ (mm), left $\leftarrow$", fontsize=9)
    ax.set_ylabel("$p_z$ (mm)", fontsize=9)
    ax.set_title("a) eRTIS", loc="left", fontsize=10)
    Xd, Yd, img = from_azel(10 * np.log10(np.maximum(das / das.max(), 1e-4)).reshape(AZ.shape), E_AZ, E_EL, 301)
    # outside the computed region (|theta| > 60 or |varphi| > 40), leave the disc empty
    _, _, inreg = from_azel(np.ones(AZ.shape), E_AZ, E_EL, 301)
    ok = _inside_region(Xd, Yd)
    ax = fig.add_subplot(gs[1])
    im = ax.pcolormesh(Xd, Yd, np.where(ok, img, np.nan), cmap=CMAP, vmin=-30, vmax=0, shading="auto",
                       rasterized=True)
    graticule(ax, "#9aa0a6")
    for th, ph, a in E_SCENE:
        ax.plot(*laeap_xy(th, ph), "^", mfc="none", mec="w", ms=7.5, mew=1.0)   # print_lines: smaller
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-0.84, 0.84)
    ax.set_title("b) Delay-and-Sum", loc="left", fontsize=10)
    ax = fig.add_subplot(gs[2])
    graticule(ax, "#9aa0a6")
    v = 20 * np.log10(np.maximum(gn / gn.max(), 1e-6))
    nz = np.flatnonzero(gn > 0)
    order = nz[np.argsort(v[nz])]
    sc = ax.scatter(*laeap_xy(az[order], el[order]), c=v[order], cmap=CMAP, vmin=-30, vmax=0, s=12,
                    edgecolors=INK, linewidths=0.3, zorder=5)
    for th, ph, a in E_SCENE:
        ax.plot(*laeap_xy(th, ph), "^", mfc="none", mec=INK, ms=10, mew=1.1, zorder=6)   # open, on top of the dots
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-0.84, 0.84)
    ax.set_title("c) Group L1", loc="left", fontsize=10)
    cax = fig.add_subplot(gs[3])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("dB", fontsize=7, labelpad=1)
    cb.ax.tick_params(labelsize=7)
    ax.apply_aspect()                                            # the color bar as tall as the disc panels
    p, q = ax.get_position(), cax.get_position()
    cax.set_position([q.x0, p.y0, q.width, p.height])
    print_lines(fig).savefig(FIG / "ertis.pdf")
    plt.close(fig)
    # numbers: for each true reflector, the strongest found entry within 4 deg, and the spurious entries
    res = []
    used = np.zeros(len(az), bool)
    for th, ph, a in E_SCENE:
        d = np.degrees(np.arccos(np.clip(unit(az, el) @ unit(th, ph), -1, 1)))
        near = (d <= 4.0) & (gn > 0)
        used |= near
        res.append(20 * np.log10(np.sqrt(np.sum(gn[near] ** 2)) / gn.max()) if near.any() else -99)
    spur = v[(gn > 0) & ~used].max() if np.any((gn > 0) & ~used) else -99
    spur = spur - res[0]                     # all levels relative to the strongest reflector, summed within 4 deg
    res = [r_ - res[0] for r_ in res]
    # DAS: level of the weakest reflector against the highest DAS sidelobe away from all reflectors
    dd = np.min([np.degrees(np.arccos(np.clip(unit(az, el) @ unit(th, ph), -1, 1))) for th, ph, _ in E_SCENE], 0)
    das_db = 10 * np.log10(das / das.max())
    k4 = np.argmin(np.degrees(np.arccos(np.clip(unit(az, el) @ unit(*E_SCENE[3][:2]), -1, 1))))
    return dict(levels=res, spur=spur, n_nz=len(nz), das_side=das_db[dd > 12].max(), das_weak=das_db[k4],
                M=len(az), F=len(FE))


def _inside_region(X, Y):
    """Pixels of the LAEAP disc whose direction lies inside the computed (theta, varphi) region."""
    rho = np.hypot(X, Y)
    c = 2 * np.arcsin(np.clip(rho / 2, 0, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(rho > 0, np.sin(c) / rho, 1.0)
    u = np.stack([np.cos(c), -X * s, Y * s], -1)
    a = np.degrees(np.arctan2(u[..., 1], u[..., 0]))
    e = np.degrees(np.arcsin(np.clip(u[..., 2], -1, 1)))
    return (rho <= np.sqrt(2)) & (np.abs(a) <= E_AZ[-1]) & (np.abs(e) <= E_EL[-1])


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

    # setting
    cmd("nMic", N_MIC)
    cmd("fsKHz", f"{FS / 1e3:.0f}")
    cmd("nFull", N_FULL)
    cmd("mGrid", M_GRID)
    cmd("apLine", f"{D_AP * 1e3:.0f}")
    cmd("halfLam", f"{LAM / 2 * 1e3:.2f}")
    cmd("snrDb", f"{SNR_DB:.0f}")
    cmd("lamFrac", f"{LAM_FRAC:.2f}")
    cmd("combThree", f"{comb(M_GRID, 3):,}".replace(",", "{,}"))
    cmd("combTen", f"{comb(M_GRID, 10):.1e}".replace("e+", r"\times 10^{") + "}")
    w3 = np.degrees(0.886 * LAM / D_AP)
    cmd("wLine", f"{w3:.1f}")
    pos = random_line()
    cmd("dMinLine", f"{np.diff(pos[:, 0]).min() * 1e3:.1f}")
    cmd("dMeanLine", f"{np.diff(pos[:, 0]).mean() * 1e3:.1f}")

    idea = fig_idea()
    for k, (th, a) in enumerate(SCENE):
        nm = "ABC"[k]
        cmd("th" + nm, f"{abs(th):.0f}")
        cmd("lev" + nm, f"{20 * np.log10(a):.0f}")
    cmd("ideaDasWeak", f"{idea['das_weak']:.0f}")
    cmd("ideaDasSl", f"{idea['das_sl']:.0f}")
    cmd("ideaLtwoSl", f"{idea['l2_sl']:.0f}")
    cmd("ideaNnz", idea["n_nz"])
    cmd("ideaSpur", f"{idea['spur']:.0f}")
    cmd("ideaLoneB", f"{idea['l1_levels'][1]:.0f}")
    cmd("ideaLoneC", f"{idea['l1_levels'][2]:.0f}")
    for q in (3, 4):
        cmd("qlog" + ["", "", "", "Three", "Four"][q], f"{q * np.log(M_GRID / q):.0f}")
    print("idea found", idea["found"], idea["l1_levels"])

    bl = fig_balls()
    cmd("ballLtwoA", f"{bl['L2'][0]:.2f}")
    cmd("ballLtwoB", f"{bl['L2'][1]:.2f}")
    cmd("ballLoneA", f"{bl['L1'][0]:.2f}")
    cmd("toyErr", f"{bl['l1err']:.3f}")
    cmd("toyLtwoNz", bl["l2nz"])
    cmd("toyLtwoPeak", f"{bl['l2peak']:.2f}")

    co = fig_coherence()
    names = {"random sparse": "Rand", "dense, $\\lambda/2$": "Dense", "regular sparse, $2\\lambda$": "Reg"}
    for nm, sh in names.items():
        cmd("xi" + sh, f"{co['xi'][nm]:.2f}")
        r = co["rate"][nm]
        for q in (1, 2, 4, 6, 8):
            cmd("rate" + sh + ["", "One", "Two", "", "Four", "", "Six", "", "Eight"][q], f"{100 * r[q - 1]:.0f}")
    print("rates", {k: (100 * v).round() for k, v in co["rate"].items()}, co["xi"])
    cmd("nTrials", N_TRIALS)
    cmd("sepMin", f"{SEP_MIN:.0f}")
    cmd("wDense", f"{np.degrees(0.886 * 2 / N_MIC):.1f}")
    cmd("invSqrtN", f"{1 / np.sqrt(N_MIC):.2f}")

    it = fig_ista()
    cmd("itIsta", it["it_ista"])
    cmd("itFista", it["it_fista"])
    cmd("firstWeak", f"{it['first_weak']:.2f}")
    print("ista", it)

    gr = fig_grid()
    cmd("splitA", f"{gr['split'][0]:.2f}")
    cmd("splitB", f"{gr['split'][1]:.2f}")
    cmd("wThree", f"{gr['w3']:.1f}")
    cmd("misOne", f"{100 * gr['mis_onedeg']:.0f}")
    cmd("bnOne", f"{gr['Bn_onedeg']:.2f}")
    cmd("noiseFrac", f"{100 * 10 ** (-SNR_DB / 10):.0f}")

    gp = fig_group()
    cmd("nBins", len(FB))
    cmd("binsOk", gp["bins_ok"])
    cmd("groupSnr", f"{GROUP_SNR:.0f}")
    cmd("groupNfound", gp["n_found"])
    cmd("groupSpur", f"{gp['spur']:.0f}")
    for k, (th, a) in enumerate(GROUP_SCENE):
        nm = "ABC"[k]
        cmd("gth" + nm, f"{abs(th):.0f}")
        cmd("glev" + nm, f"{20 * np.log10(a):.0f}")
    print("group", gp)

    aq = fig_acquisition()
    cmd("acqDec", ACQ_DEC)
    cmd("acqK", f"{aq['K']:,}".replace(",", "{,}"))
    cmd("acqR", aq["R"])
    cmd("acqG", f"{aq['G']:,}".replace(",", "{,}"))
    cmd("acqRate", f"{aq['rate']:.2f}")
    cmd("acqNcall", f"{aq['ncall']:,}".replace(",", "{,}"))
    cmd("acqSnr", f"{ACQ_SNR:.0f}")
    cmd("acqNfound", aq["n_found"])
    cmd("acqSpur", f"{aq['spur']:.0f}")
    for k, (r, a) in enumerate(ACQ_ECHOES):
        nm = "ABC"[k]
        cmd("acqR" + nm, f"{r:.3f}")
        cmd("acqLevTrue" + nm, f"{20 * np.log10(a):.0f}")
        cmd("acqLev" + nm, f"{aq['lev'][k]:.0f}")
    cmd("acqSepAB", f"{(ACQ_ECHOES[1][0] - ACQ_ECHOES[0][0]) * 1e3:.0f}")
    cmd("rangeRes", f"{C / (2 * (F_HI - F_LO)) * 1e3:.1f}")
    print("acq", aq)

    er = fig_ertis()
    cmd("eM", f"{er['M']:,}".replace(",", "{,}"))
    cmd("eF", er["F"])
    cmd("eSnr", f"{E_SNR:.0f}")
    cmd("eNnz", er["n_nz"])
    cmd("eSpur", f"{er['spur']:.0f}")
    cmd("eDasSide", f"{er['das_side']:.0f}")
    cmd("eDasWeak", f"{er['das_weak']:.0f}")
    for k, (th, ph, a) in enumerate(E_SCENE):
        nm = "ABCD"[k]
        cmd("eth" + nm, f"{th:.0f}")
        cmd("eph" + nm, f"{ph:.0f}")
        cmd("elevTrue" + nm, f"{20 * np.log10(a):.0f}")
        cmd("elev" + nm, f"{er['levels'][k]:.0f}")
    cmd("eUnknowns", f"{er['M'] * er['F']:,}".replace(",", "{,}"))
    cmd("eEquations", f"{32 * er['F']:,}".replace(",", "{,}"))
    per_it = 2 * er["F"] * 32 * er["M"]
    cmd("eCostIter", f"{per_it / 1e6:.1f}")
    cmd("eCostTotal", f"{per_it * E_ITER / 1e9:.1f}")
    cmd("eIter", f"{E_ITER:,}".replace(",", "{,}"))
    cmd("eSepBC", f"{abs(E_SCENE[2][0] - E_SCENE[1][0]):.0f}")
    print("ertis", er)

    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
