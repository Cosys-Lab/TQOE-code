"""Figures and numbers for book note 10.1, "Delay-and-Sum: the Standard Imaging Algorithm". Writes figures/*.pdf and
figures/numbers.tex.

Built up from simple to complex (pebm-notes skill, section 1):
  1. the whole message (idea.pdf): a ULA of 16 microphones hears two point reflectors, the time-domain delay-and-sum
     with delays rounded to whole samples at 450 kHz (as the eRTIS software does) aligns the echoes of one direction,
     and scanning the look direction gives a range-azimuth image,
  2. the frame and the three arrays of the note (frame.pdf): ULA, URA and the real eRTIS layout,
  3. one frequency (40 kHz) on the ULA (ula.pdf): beam pattern, steering, taper, grating lobes,
  4. the second dimension (ura.pdf): ULA against URA on the LAEAP disc,
  5. the covariance matrix R_xx (cov.pdf): its structure, and delay-and-sum from the exact and the estimated R_xx,
  6. bandwidth (broadband.pdf): the beam pattern per frequency and over the call, and true time delays against delays
     rounded to samples and against one phase per microphone,
  7. the real sensor (ertis.pdf): the eRTIS layout (data/mic_coordinates.mat) at 40 kHz and over its call.

Notation as in the skill pebm-notes: N microphones at (0, p_y(i), p_z(i)), direction psi = (theta, varphi) with unit
vector u(psi), path differences psi_y(i) + psi_z(i) = u_y p_y(i) + u_z p_z(i), delays tau_i(psi) = (psi_y + psi_z) / c,
steering vector v_i(psi) = exp(j 2 pi / lambda (psi_y(i) + psi_z(i))), weights w = v(psi_0) / N,
beam pattern B = |w^H v(psi)|. In the code, pos [N, 2] holds (p_y(i), p_z(i)) in m.

The call is the eRTIS call of Note 7 with the band of the book: a hyperbolic sweep from 80 down to 20 kHz, 2.5 ms,
5 % raised-cosine ramps, at f_s = 450 kHz.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from laeap import R2, graticule, laeap_grid, laeap_xy  # noqa: E402
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply  # noqa: E402
from frames import layout_axes, sensor_3d, crop_3d  # noqa: E402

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
D_ULA = LAM / 2                             # spacing d, half a wavelength at 40 kHz
VMIN = -30
rng = np.random.default_rng(101)


# ------------------------------------------------------------------ arrays
def ula(n=N_ULA, d=D_ULA):
    """ULA along y, centered: p_y(i) = (i - (N+1)/2) d, p_z(i) = 0."""
    y = (np.arange(n) - (n - 1) / 2) * d
    return np.stack([y, np.zeros_like(y)], 1)


def ura(n=N_ULA, d=D_ULA):
    g = (np.arange(n) - (n - 1) / 2) * d
    gy, gz = np.meshgrid(g, g)
    return np.stack([gy.ravel(), gz.ravel()], 1)


def ertis():
    """The 32 microphones of the eRTIS (data/mic_coordinates.mat, copied from note 7), centered, in m."""
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    return m - m.mean(0)


def unit(az, el):
    """u(psi) for azimuth and elevation in degrees, [..., 3]."""
    a, e = np.radians(az), np.radians(el)
    return np.stack(np.broadcast_arrays(np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)), -1)


def pathdiff(pos, u):
    """psi_y(i) + psi_z(i) = u_y p_y(i) + u_z p_z(i), in m, [..., N]."""
    return u[..., 1:] @ pos.T


def steer(pos, u, f=F0):
    """Steering vectors v(psi) [..., N] at frequency f."""
    return np.exp(2j * np.pi * f / C * pathdiff(pos, u))


def pattern2(pos, u, u0, freqs=(F0,), weights=None, taper=None):
    """|B|^2 = |w^H v(psi)|^2, averaged over freqs with weights (the energy of the beamformed signal for a point echo).
    taper: real amplitude weights a_i (normalized to sum 1), default uniform."""
    a = np.full(len(pos), 1 / len(pos)) if taper is None else taper / taper.sum()
    wts = np.ones(len(freqs)) if weights is None else np.asarray(weights, float)
    wts = wts / wts.sum()
    dp = pathdiff(pos, u) - pathdiff(pos, u0)                     # [..., N]
    shp = dp.shape[:-1]
    dp = dp.reshape(-1, len(pos))
    P = np.zeros(dp.shape[0])
    for f, wt in zip(freqs, wts):
        P += wt * np.abs(np.exp(2j * np.pi * f / C * dp) @ a) ** 2
    return P.reshape(shp)


def db(p, ref=None):
    p = np.asarray(p, float)
    return 10 * np.log10(np.maximum(p / (p.max() if ref is None else ref), 1e-12))


def lobe(ang, P, a0=None):
    """Edges of the contiguous -3 dB region of P around a0 (default: the maximum)."""
    k = int(np.argmax(P)) if a0 is None else int(np.argmin(np.abs(ang - a0)))
    ok = P >= 0.5 * P[k]
    lo = hi = k
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(P) - 1 and ok[hi + 1]:
        hi += 1
    return float(ang[lo]), float(ang[hi])


def first_sidelobe(ang, P, a0):
    """Highest level (dB re the peak) outside the main lobe, the main lobe ending at the first minimum on each side."""
    k = int(np.argmin(np.abs(ang - a0)))
    lo = k
    while lo > 0 and P[lo - 1] <= P[lo]:
        lo -= 1
    hi = k
    while hi < len(P) - 1 and P[hi + 1] <= P[hi]:
        hi += 1
    out = np.r_[P[:lo], P[hi + 1:]]
    return 10 * np.log10(out.max() / P[k])


# ------------------------------------------------------------------ the call and the signals
def call():
    n = int(round(T_CALL * FS))
    t = np.arange(n) / FS
    a, b = 1 / F_HI, (1 / F_LO - 1 / F_HI) / T_CALL
    x = np.sin(2 * np.pi / b * np.log1p(b * t / a))               # instantaneous frequency 1 / (a + b t)
    rn = int(0.05 * n)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(rn) / rn)
    x[:rn] *= ramp
    x[-rn:] *= ramp[::-1]
    return t, x


NFFT = 8192                                    # 18.2 ms at 450 kHz, 3.1 m of range


def band_weights(freqs):
    """Energy of the matched-filtered echo per frequency, |S_MF(f)|^2 = |S_b(f)|^4, of the call, at freqs."""
    _, s = call()
    f = np.fft.rfftfreq(1 << 16, 1 / FS)
    S = np.abs(np.fft.rfft(s, 1 << 16)) ** 2
    return np.interp(freqs, f, S) ** 2


def mf_signals(pos, reflectors, noise=0.0):
    """Matched-filtered analytic microphone signals s_MF_i[k] [N, NFFT]: exact round-trip delays (emitter at the array
    center, near field included), S_MF_i = S_M_i S_b^*, positive frequencies only."""
    _, s = call()
    Sb = np.fft.rfft(s, NFFT)
    f = np.fft.rfftfreq(NFFT, 1 / FS)
    X = np.zeros((len(pos), len(f)), complex)
    for r, th, amp in reflectors:
        q = r * unit(th, 0.0)
        back = np.sqrt(q[0] ** 2 + (q[1] - pos[:, 0]) ** 2 + (q[2] - pos[:, 1]) ** 2)
        X += amp / r ** 2 * (np.abs(Sb) ** 2)[None] * np.exp(-2j * np.pi * f[None] * ((r + back) / C)[:, None])
    spec = np.zeros((len(pos), NFFT), complex)
    spec[:, :len(f)] = 2 * X
    x = np.fft.ifft(spec, axis=1)
    x /= np.abs(x).max()
    if noise:
        x += noise * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)) / np.sqrt(2)
    return x


def das_time(x, pos, az, el=0.0):
    """Time-domain delay-and-sum: s_BF[k] = 1/N sum_i s_MF_i[k - n_i], with n_i = round(f_s tau_i(psi)), whole
    samples as in the eRTIS software."""
    n = np.rint(FS * pathdiff(pos, unit(az, el)) / C).astype(int)
    return np.mean([np.roll(x[i], n[i]) for i in range(len(pos))], 0), n


# ------------------------------------------------------------------ drawing helpers
def triad(ax, x0=0.0, y0=0.0, L=0.25, lw=1.8):
    """The sensor in a top view (x up the page, y to the left): dot, x (magenta) and y (teal)."""
    ax.annotate("", xy=(x0, y0 + L), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=lw))
    ax.annotate("", xy=(x0 - L, y0), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=lw))
    ax.plot(x0, y0, "o", color=INK, ms=4, zorder=8)


def disc(ax, X, Y, img, look=None, title=""):
    im = ax.pcolormesh(X, Y, img, cmap=CMAP, vmin=VMIN, vmax=0, shading="auto", rasterized=True)
    graticule(ax, "w")
    ax.text(-1.25, 0.06, "L", fontsize=7, color="w", fontweight="bold")
    ax.text(1.25, 0.06, "R", fontsize=7, color="w", fontweight="bold", ha="right")
    if look is not None:
        ax.plot(*laeap_xy(*look), "+", color="w", ms=8, mew=1.2)
    ax.set_title(title, loc="left", fontsize=9.5)
    return im


def cbar(fig, ax, im):
    cax = ax.inset_axes([1.04, 0.1, 0.05, 0.8])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.set_title("dB", fontsize=7)
    cb.ax.tick_params(labelsize=7)


# ------------------------------------------------------------------ figure 1: the whole message
SCENE = [(1.50, 30.0, 1.0), (2.00, -25.0, 1.4)]          # r (m), theta (deg), amplitude


def fig_idea():
    pos = ula()
    x = mf_signals(pos, SCENE, noise=0.01)
    t = np.arange(NFFT) / FS
    rA, thA, _ = SCENE[0]
    t0 = 2 * rA / C
    win = np.abs(t - t0) < 160e-6
    fig = plt.figure(figsize=(7.2, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35], wspace=0.42)
    scale = 0.9 / np.abs(x[:, win]).max()

    ax = fig.add_subplot(gs[0])
    for i in range(N_ULA):
        ax.plot((t[win] - t0) * 1e6, i + 1 + scale * x[i, win].real, color=INK, lw=0.6)
    q = rA * unit(thA, 0.0)
    back = np.sqrt(q[0] ** 2 + (q[1] - pos[:, 0]) ** 2)
    ax.plot(((rA + back) / C - t0) * 1e6, np.arange(1, N_ULA + 1), color=MAGENTA, ls=(0, (4, 2)), lw=2.2, zorder=5)
    ax.set_xlabel(r"Time offset ($\mu$s)")
    ax.set_ylabel("Microphone $i$")
    ax.set_yticks([1, 4, 8, 12, 16])
    ax.set_ylim(0, N_ULA + 3.2)
    ax.set_title("a) Microphone Signals", loc="left", fontsize=10)

    ax = fig.add_subplot(gs[1], sharey=fig.axes[0])
    y, n = das_time(x, pos, thA)
    for i in range(N_ULA):
        ax.plot((t[win] - t0) * 1e6, i + 1 + scale * np.roll(x[i], n[i])[win].real, color=INK, lw=0.6)
    ax.plot((t[win] - t0) * 1e6, N_ULA + 2.1 + scale * y[win].real, color=MAGENTA, lw=2.0)
    ax.text(150, N_ULA + 2.6, "sum", color=MAGENTA, fontsize=8, ha="right")
    ax.set_xlabel(r"Time offset ($\mu$s)")
    ax.tick_params(labelleft=False)
    ax.set_title(r"b) Delayed for $\theta_0 = 30^\circ$", loc="left", fontsize=10)

    ax = fig.add_subplot(gs[2])
    az = np.arange(-90, 90.5, 0.5)
    img = np.array([np.abs(das_time(x, pos, a)[0]) for a in az])          # [az, time]
    r = C * t / 2
    sel = (r > 1.2) & (r < 2.3)
    P = 20 * np.log10(img[:, sel] / img[:, sel].max())
    im = ax.pcolormesh(az, r[sel], P.T, cmap=CMAP, vmin=VMIN, vmax=0, shading="auto", rasterized=True)
    for rr, th, _ in SCENE:
        ax.plot(th, rr, "o", mfc="none", mec="w", ms=9, mew=1.0)
    ax.set_xlim(-90, 90)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_xlabel(r"Look direction $\theta_0$ (" + DEG + ")")
    ax.set_ylabel("Range $r$ (m)")
    ax.grid(False)
    ax.set_title("c) Delay-and-Sum Image", loc="left", fontsize=10)
    cb = fig.colorbar(im, cax=ax.inset_axes([1.04, 0, 0.06, 1]))   # as tall as the image
    cb.ax.set_title("dB", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    fig.savefig(FIG / "idea.pdf")
    plt.close(fig)
    # main-lobe width of the image at the range of A, and the delays in samples
    k = np.argmin(np.abs(r - rA))
    prof = img[:, k - 3:k + 4].max(1) ** 2
    lo, hi = lobe(az, prof, thA)
    return dict(nmax=int(np.abs(n).max()), wImg=hi - lo, gain=10 * np.log10(N_ULA))


# ------------------------------------------------------------------ figure 2: frame and arrays
def fig_frame(arrays):
    fig = plt.figure(figsize=(7.2, 2.5))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.75, 1, 1, 1], wspace=0.2)
    ax = fig.add_subplot(gs[0], projection="3d", computed_zorder=False)
    sensor_3d(ax, arrays[-1][0], fs=10, expand=1.1)
    crop_3d(ax)                       # the figure ends at the drawing, not at the mostly empty 3D box
    ax.set_position(ax.get_position().translated(-0.03, -0.07))   # keep x clear of panel b's label   # the shared drawing of the book's frame (common/frames.py)
    for k, (pos, nm) in enumerate(arrays, start=1):
        ax = fig.add_subplot(gs[k])
        ax.plot(pos[:, 0] * 1e3, pos[:, 1] * 1e3, "o", color=INK, ms=1.8 if len(pos) > 100 else 3.0, mec="none")
        layout_axes(ax, 40, fs=9, ylabel=(k == 1))
        ax.set_xticks([-30, 0, 30])
        ax.set_yticks([-30, 0, 30])
        ax.tick_params(labelsize=8)
        if k != 1:
            ax.set_yticklabels([])
        ax.set_title(nm, loc="left", fontsize=10)
    fig.text(0.02, ax.get_position().y1 + 0.025, "a) The Sensor Frame", fontsize=10, ha="left", va="bottom")
    fig.savefig(FIG / "frame.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ figure 3: one frequency, the ULA
TH = np.linspace(-90, 90, 36001)


def cut_az(pos, az0, el0=0.0, freqs=(F0,), weights=None, taper=None, el=0.0):
    return pattern2(pos, unit(TH, el), unit(az0, el0), freqs, weights, taper)


def fig_ula():
    pos = ula()
    out = {}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw=dict(wspace=0.28))
    ax = axs[0]
    for (az0, d, col, lab) in ((0, D_ULA, MAGENTA, r"$\theta_0 = 0^\circ$, $d = \lambda/2$"),
                               (40, D_ULA, TEAL, r"$\theta_0 = 40^\circ$, $d = \lambda/2$"),
                               (40, LAM, GREY, r"$\theta_0 = 40^\circ$, $d = \lambda$")):
        P = cut_az(ula(d=d), az0)
        ax.plot(TH, db(P), color=col, lw=1.2, label=lab)
        out[(az0, d)] = P
    ax.set_xlim(-90, 90)          # -90 on the left to 90 on the right (Jan, 2026-11-24)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_ylim(-40, 3)
    ax.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")")
    ax.set_ylabel(r"$B^2_{\psi_0}(\psi)$ (dB)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=1, **LEG)
    ax.set_title("a) Steering and Spacing", loc="left", fontsize=10)
    ax = axs[1]
    hann = np.hanning(N_ULA + 2)[1:-1]
    for tp, col, lab in ((None, MAGENTA, "uniform, $w = \\vec v(\\psi_0)/N$"), (hann, TEAL, "Hann taper")):
        P = cut_az(pos, 0, taper=tp)
        ax.plot(TH, db(P), color=col, lw=1.2, label=lab)
        out["taper" if tp is not None else "uniform"] = P
    ax.set_xlim(-60, 60)
    ax.set_xticks([-60, -30, 0, 30, 60])
    ax.set_ylim(-60, 3)
    ax.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")")
    ax.set_ylabel(r"$B^2_{\psi_0}(\psi)$ (dB)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=1, **LEG)
    ax.set_title("b) Weights", loc="left", fontsize=10)
    fig.subplots_adjust(bottom=0.33)
    fig.savefig(FIG / "ula.pdf")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ figure 4: the second dimension
LOOK = (30.0, 20.0)


def fig_ura():
    X, Y, u, inside = laeap_grid(361)
    fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.6), gridspec_kw=dict(wspace=0.08))
    for ax, pos, t in ((axs[0], ula(), "a) ULA, 16 Microphones"), (axs[1], ura(), r"b) URA, 16 $\times$ 16")):
        P = np.where(inside, pattern2(pos, u, unit(*LOOK)), np.nan)
        im = disc(ax, X, Y, 10 * np.log10(np.maximum(P, 1e-6)), LOOK, t)
    cbar(fig, axs[1], im)
    fig.savefig(FIG / "ura.pdf")
    plt.close(fig)
    # -3 dB widths of the URA at the look direction, in azimuth and elevation
    sq = ura()
    a = np.linspace(LOOK[0] - 20, LOOK[0] + 20, 8001)
    lo, hi = lobe(a, pattern2(sq, unit(a, LOOK[1]), unit(*LOOK)), LOOK[0])
    e = np.linspace(LOOK[1] - 20, LOOK[1] + 20, 8001)
    lo2, hi2 = lobe(e, pattern2(sq, unit(LOOK[0], e), unit(*LOOK)), LOOK[1])
    return hi - lo, hi2 - lo2


# ------------------------------------------------------------------ figure 5: the covariance matrix
SRC = ((25.0, 1.0), (-30.0, 0.5))           # theta (deg), power P
SNR_DB = 0.0                                # per microphone, for the first source
SIG2 = 10 ** (-SNR_DB / 10)
SNAPS = (1, 4, 64)


def fig_cov():
    pos = ula()
    V = steer(pos, unit(np.array([s[0] for s in SRC]), 0.0)).T             # [N x 2]
    Rss = np.diag([s[1] for s in SRC])
    R = V @ Rss @ V.conj().T + SIG2 * np.eye(N_ULA)
    A = steer(pos, unit(TH[::10], 0.0)).T                                   # [N x M]
    th = TH[::10]

    def pdas(Rm):
        return np.real(np.einsum("it,ij,jt->t", A.conj(), Rm, A)) / N_ULA ** 2

    fig = plt.figure(figsize=(7.2, 2.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.8, 1.25], wspace=0.35)
    ax = fig.add_subplot(gs[0])
    im = ax.imshow(R.real, cmap=CMAP, extent=(0.5, N_ULA + 0.5, N_ULA + 0.5, 0.5))
    ax.set_xlabel("Microphone $i'$")
    ax.set_ylabel("Microphone $i$")
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.set_yticks([1, 4, 8, 12, 16])
    ax.grid(False)
    ax.set_title(r"a) Real Part of $R_{xx}$", loc="left", fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.ax.tick_params(labelsize=8)
    ax = fig.add_subplot(gs[1])
    out = {"exact": pdas(R)}
    for K, col in zip(SNAPS[::-1], (TEAL, AMBER, GREY)):
        s = (rng.standard_normal((2, K)) + 1j * rng.standard_normal((2, K))) / np.sqrt(2)
        s *= np.sqrt(np.array([p for _, p in SRC]))[:, None]
        nn = np.sqrt(SIG2 / 2) * (rng.standard_normal((N_ULA, K)) + 1j * rng.standard_normal((N_ULA, K)))
        Xs = V @ s + nn
        Rh = Xs @ Xs.conj().T / K
        out[K] = pdas(Rh)
        lab = f"$N_{{\\mathrm{{snap}}}} = {K}$" + (" snapshot" if K == 1 else " snapshots")
        ax.plot(th, db(out[K], ref=1.0), color=col, lw=1.0, label=lab)
    ax.plot(th, db(out["exact"], ref=1.0), color=MAGENTA, lw=1.6, label=r"exact $R_{xx}$")
    for t_, p in SRC:
        ax.plot([t_], [4.5], "v", color=INK, ms=5, clip_on=False, zorder=9)
    ax.set_xlim(-90, 90)          # -90 on the left to 90 on the right (Jan, 2026-11-24)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_ylim(-20, 6)
    ax.set_xlabel(r"Look direction $\theta_0$ (" + DEG + ")")
    ax.set_ylabel(r"$P_{\mathrm{DAS}}(\psi_0)$ (dB re $P_1$)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=2, **LEG)
    ax.set_title("b) Delay-and-Sum From $R_{xx}$", loc="left", fontsize=10)
    fig.subplots_adjust(bottom=0.33)
    fig.savefig(FIG / "cov.pdf")
    plt.close(fig)
    ex = out["exact"]
    floor = SIG2 / N_ULA
    return dict(floor=10 * np.log10(floor), peak1=10 * np.log10(np.interp(SRC[0][0], th, ex)),
                peak2=10 * np.log10(np.interp(SRC[1][0], th, ex)))


# ------------------------------------------------------------------ figure 6: bandwidth
FB = np.linspace(F_LO, F_HI, 121)
AZ_BB = 30.0
AZ_SQ = 40.0
F_MID = 50e3


def fig_broadband():
    pos = ula()
    W = band_weights(FB)
    out = {}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.85), gridspec_kw=dict(wspace=0.28))
    ax = axs[0]
    for f, col in ((80e3, AMBER), (40e3, TEAL), (20e3, GREY)):
        P = cut_az(pos, AZ_BB, freqs=(f,))
        ax.plot(TH, db(P), color=col, lw=1.0, label=f"{f / 1e3:.0f} kHz")
        out[f] = P
    Pb = cut_az(pos, AZ_BB, freqs=FB, weights=W)
    out["bb"] = Pb
    ax.plot(TH, db(Pb), color=MAGENTA, lw=1.6, label="20 to 80 kHz, the call")
    ax.set_xlim(-90, 90)          # -90 on the left to 90 on the right (Jan, 2026-11-24)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_ylim(-35, 3)
    ax.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")")
    ax.set_ylabel(r"$B^2_{\psi_0}(\psi)$ (dB)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=2, **LEG)
    ax.set_title(r"a) Per Frequency, $\theta_0 = 30^\circ$", loc="left", fontsize=10)

    ax = axs[1]
    u = unit(TH, 0.0)
    u0 = unit(AZ_SQ, 0.0)
    dp = pathdiff(pos, u)                                   # [M, N]
    tau0 = pathdiff(pos, u0) / C                            # exact delays of the look direction
    n0 = np.rint(FS * tau0) / FS                            # rounded to whole samples
    Wn = W / W.sum()
    res = {}
    for key, col, lab in (("exact", MAGENTA, "exact delays"), ("round", TEAL, "delays rounded to samples"),
                          ("phase", GREY, "one phase per microphone (50 kHz)")):
        P = np.zeros(len(TH))
        for f, wt in zip(FB, Wn):
            v = np.exp(2j * np.pi * f * dp / C)
            if key == "exact":
                w = np.exp(2j * np.pi * f * tau0)
            elif key == "round":
                w = np.exp(2j * np.pi * f * n0)
            else:
                w = np.exp(2j * np.pi * F_MID * tau0)
            P += wt * np.abs(v @ w.conj() / len(pos)) ** 2
        res[key] = P
        ax.plot(TH, db(P, ref=1.0), color=col, lw=1.4 if key == "exact" else 1.0, label=lab)
    ax.set_xlim(-90, 90)          # -90 on the left to 90 on the right (Jan, 2026-11-24)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_ylim(-35, 3)
    ax.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")")
    ax.set_ylabel(r"Energy (dB)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=1, **LEG)
    ax.set_title(r"b) Delays or Phases, $\theta_0 = 40^\circ$", loc="left", fontsize=10)
    fig.subplots_adjust(bottom=0.36)
    fig.savefig(FIG / "broadband.pdf")
    plt.close(fig)
    out["sq"] = res
    out["W"] = W
    return out


# ------------------------------------------------------------------ figure 7: the eRTIS
def psl_disc(P, u, u0):
    """Peak sidelobe level (dB) of a pattern on the hemisphere: the main lobe ends at the first minimum of the
    maximum over rings of equal angular distance from the look direction."""
    ang = np.degrees(np.arccos(np.clip(u @ u0, -1, 1)))
    ok = np.isfinite(P)
    bins = np.arange(0, 91, 0.5)
    k = np.digitize(ang[ok], bins)
    prof = np.array([P[ok][k == j].max() if np.any(k == j) else np.nan for j in range(1, len(bins))])
    j = 1
    while j < len(prof) - 1 and not (prof[j] <= prof[j - 1] and prof[j] <= prof[j + 1]):
        j += 1
    rmain = bins[j]
    return 10 * np.log10(np.nanmax(P[ok][ang[ok] > rmain]) / np.nanmax(P[ok])), rmain


def fig_ertis():
    pos = ertis()
    W = band_weights(FB[::3])
    X, Y, u, inside = laeap_grid(301)
    u0 = unit(0.0, 0.0)
    P40 = np.where(inside, pattern2(pos, u, u0), np.nan)
    Pbb = np.where(inside, pattern2(pos, u, u0, FB[::3], W), np.nan)
    fig = plt.figure(figsize=(7.2, 2.7))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.05, 0.42, 1.3], wspace=0.1)
    ax = fig.add_subplot(gs[0])
    disc(ax, X, Y, 10 * np.log10(np.maximum(P40, 1e-6)), (0, 0), "a) 40 kHz")
    ax = fig.add_subplot(gs[1])
    im = disc(ax, X, Y, 10 * np.log10(np.maximum(Pbb, 1e-6)), (0, 0), "b) Call-Weighted")
    cax = fig.add_subplot(gs[2])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.set_title("dB", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[4])
    ax.set_box_aspect(0.95)
    cut = {}
    for (fr, wt, col, nm) in ((FB[::3], W, MAGENTA, "call-weighted"), (FB[::3], None, TEAL, "flat-band"),
                              ((F0,), None, GREY, "40 kHz")):
        Paz = cut_az(pos, 0.0, freqs=fr, weights=wt)
        Pel = pattern2(pos, unit(0.0, TH), u0, fr, wt)
        ax.plot(TH, db(Paz), color=col, lw=1.3, label=f"{nm}, azimuth")
        ax.plot(TH, db(Pel), color=col, lw=1.0, ls="--", label=f"{nm}, elevation")
        cut[nm] = (Paz, Pel)
    ax.set_xlim(-90, 90)          # -90 on the left to 90 on the right (Jan, 2026-11-24)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_ylim(-30, 2)
    ax.set_xlabel(r"Azimuth $\theta$ or elevation $\varphi$ (" + DEG + ")", fontsize=9)
    ax.set_ylabel(r"$B^2_{\psi_0}(\psi)$ (dB)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=9.5, frameon=False, handlelength=1.8)
    ax.set_title("c) Cuts Straight Ahead", loc="left", fontsize=9.5)
    Pfl = np.where(inside, pattern2(pos, u, u0, FB[::3]), np.nan)
    # the figure itself was replaced by arrays.pdf (arrays2013.py) in round v3, only its numbers are kept
    plt.close(fig)
    psl40, _ = psl_disc(P40, u, u0)
    pslbb, _ = psl_disc(Pbb, u, u0)
    pslfl, _ = psl_disc(Pfl, u, u0)
    w = {}
    for nm, (Paz, Pel) in cut.items():
        lo, hi = lobe(TH, Paz, 0.0)
        lo2, hi2 = lobe(TH, Pel, 0.0)
        w[nm] = (hi - lo, hi2 - lo2)
    return dict(psl40=psl40, pslbb=pslbb, pslfl=pslfl, w=w)


# ------------------------------------------------------------------ main
def main():
    FIG.mkdir(exist_ok=True)
    apply()
    idea = fig_idea()
    er = ertis()
    fig_frame(((ula()[:, :], "b) ULA, 16"), (ura(), r"c) URA, 16 $\times$ 16"), (er, "d) eRTIS, 32")))
    ul = fig_ula()
    wUraAz, wUraEl = fig_ura()
    cv = fig_cov()
    bb = fig_broadband()
    et = fig_ertis()
    import grating
    gr = grating.main()
    import arrays2013
    ar, _ = arrays2013.main()

    L = []

    def cmd(n, v):
        v = str(v)
        if v.startswith("-") and v[1:2].isdigit():
            v = "$-$" + v[1:]
        L.append("\\newcommand{\\" + n + "}{" + v + "}")

    D = N_ULA * D_ULA
    cmd("lamF", f"{LAM * 1e3:.2f}")
    cmd("dUla", f"{D_ULA * 1e3:.2f}")
    cmd("apUla", f"{D * 1e3:.1f}")
    cmd("fs", "450")
    # figure 1
    rA, thA, _ = SCENE[0]
    rB, thB, _ = SCENE[1]
    cmd("rA", f"{rA:.1f}"); cmd("thA", f"{thA:.0f}")
    cmd("rB", f"{rB:.1f}"); cmd("thB", f"{-thB:.0f}")
    tauA = np.abs(pathdiff(ula(), unit(thA, 0.0))).max() / C
    cmd("tauMaxA", f"{tauA * 1e6:.0f}")
    cmd("nMaxA", f"{idea['nmax']}")
    cmd("wImg", f"{idea['wImg']:.1f}")
    cmd("gainUla", f"{idea['gain']:.0f}")
    cmd("gainErtis", f"{10 * np.log10(32):.0f}")
    # direction becomes delay
    cmd("tauMaxUla", f"{D_ULA * (N_ULA - 1) / 2 / C * 1e6:.0f}")
    cmd("tauMaxUlaSamples", f"{D_ULA * (N_ULA - 1) / 2 / C * FS:.1f}")
    lam80 = C / F_HI
    cmd("ffUla", f"{2 * D ** 2 / lam80:.1f}")
    er = ertis()
    De = np.ptp(er[:, 0])
    cmd("apErtisW", f"{De * 1e3:.0f}"); cmd("apErtisH", f"{np.ptp(er[:, 1]) * 1e3:.0f}")
    cmd("ffErtis", f"{2 * De ** 2 / lam80:.1f}")
    # figure 3
    P0 = ul[(0, D_ULA)]
    lo, hi = lobe(TH, P0, 0.0)
    cmd("wZero", f"{hi - lo:.1f}")
    cmd("wTheory", f"{np.degrees(0.886 * LAM / D):.1f}")
    P40 = ul[(40, D_ULA)]
    lo, hi = lobe(TH, P40, 40.0)
    cmd("wForty", f"{hi - lo:.1f}")
    cmd("wFortyTheory", f"{np.degrees(0.886 * LAM / D / np.cos(np.radians(40))):.1f}")
    cmd("slUniform", f"{first_sidelobe(TH, P0, 0.0):.1f}")
    cmd("slHann", f"{first_sidelobe(TH, ul['taper'], 0.0):.1f}")
    lo, hi = lobe(TH, ul["taper"], 0.0)
    cmd("wHann", f"{hi - lo:.1f}")
    cmd("gratingAz", f"{np.degrees(np.arcsin(np.sin(np.radians(40)) - 1)):.0f}")
    # figure 4
    cmd("wUraAz", f"{wUraAz:.1f}"); cmd("wUraEl", f"{wUraEl:.1f}")
    # figure 5
    cmd("covSnr", f"{SNR_DB:.0f}")
    cmd("covThOne", f"{SRC[0][0]:.0f}"); cmd("covThTwo", f"{-SRC[1][0]:.0f}")
    cmd("covPtwo", f"{10 * np.log10(SRC[1][1]):.0f}")
    cmd("covFloor", f"{cv['floor']:.0f}")
    cmd("covPeakOne", f"{cv['peak1']:.1f}")
    cmd("covPeakTwo", f"{cv['peak2']:.1f}")
    # figure 6
    W = bb["W"]
    fc = np.sum(FB * W) / np.sum(W)
    cmd("fCentroid", f"{fc / 1e3:.0f}")
    cmd("lowHalfShare", f"{100 * W[FB <= 50e3].sum() / W.sum():.0f}")
    for f, nm in ((20e3, "Twenty"), (40e3, "Forty"), (80e3, "Eighty")):
        lo, hi = lobe(TH, bb[f], AZ_BB)
        cmd("wBb" + nm, f"{hi - lo:.1f}")
    lo, hi = lobe(TH, bb["bb"], AZ_BB)
    cmd("wBb", f"{hi - lo:.1f}")
    g80 = np.degrees(np.arcsin(np.sin(np.radians(AZ_BB)) - C / 80e3 / D_ULA))
    cmd("gratingEighty", f"{-g80:.0f}")
    k = np.argmin(np.abs(TH - g80))
    cmd("gratingBb", f"{db(bb['bb'])[k]:.0f}")
    sq = bb["sq"]
    k40 = np.argmin(np.abs(TH - AZ_SQ))
    cmd("lossRound", f"{-10 * np.log10(sq['round'][k40]):.2f}")
    cmd("lossPhase", f"{-10 * np.log10(sq['phase'][k40]):.0f}")
    cmd("phaseEndfire", f"{-10 * np.log10(sq['phase'][np.argmax(TH)]):.0f}")
    lo, hi = lobe(TH, sq["exact"], AZ_SQ)
    cmd("wSqExact", f"{hi - lo:.1f}")
    cmd("halfSampleUs", f"{0.5 / FS * 1e6:.2f}")
    cmd("halfSamplePhase", f"{360 * F_HI * 0.5 / FS:.0f}")
    cmd("squintForty", f"{np.degrees(np.arcsin(np.sin(np.radians(AZ_SQ)) * F_MID / 40e3)):.0f}")
    cmd("squintCut", f"{F_MID * np.sin(np.radians(AZ_SQ)) / 1e3:.0f}")
    cmd("squintHigh", f"{np.degrees(np.arcsin(np.sin(np.radians(AZ_SQ)) * F_MID / F_HI)):.0f}")
    # figure 7
    cmd("pslForty", f"{et['psl40']:.1f}")
    cmd("pslBb", f"{et['pslbb']:.1f}")
    cmd("wErtisAzBb", f"{et['w']['call-weighted'][0]:.1f}")
    cmd("wErtisElBb", f"{et['w']['call-weighted'][1]:.1f}")
    cmd("pslFlat", f"{et['pslfl']:.1f}")
    cmd("wErtisAzFlat", f"{et['w']['flat-band'][0]:.1f}")
    cmd("wErtisElFlat", f"{et['w']['flat-band'][1]:.1f}")
    cmd("wErtisAzForty", f"{et['w']['40 kHz'][0]:.1f}")
    cmd("wErtisElForty", f"{et['w']['40 kHz'][1]:.1f}")
    # figure 8, grating lobes and the taper
    cmd("meanSpacing", f"{gr['meanSpacing'] * 1e3:.1f}")
    cmd("spacingLam", f"{gr['meanSpacing'] / (C / F_HI):.1f}")
    cmd("pslEighty", f"{gr['psl80']:.1f}")
    cmd("pslHi", f"{gr['pslHiMean']:.1f}")
    cmd("pslHiHann", f"{gr['pslHiMeanH']:.1f}")
    cmd("pslFlatHann", f"{gr['bbH']:.1f}")
    for nm, key in (("dense regular", "Dense"), ("sparse regular", "SpReg"), ("sparse random", "SpRand")):
        n_, ps = ar[nm]
        cmd("n" + key, f"{n_}")
        for f, fk in ((30e3, "Thirty"), (50e3, "Fifty"), (80e3, "Eighty"), ("band", "Band")):
            cmd("psl" + key + fk, f"{ps[f]:.1f}")
    cmd("pslSpRandFiftyBelow", f"{-ar['sparse random'][1][50e3]:.0f}")   # "only around 5 dB below the main lobe"
    cmd("nEffHann", f"{gr['nEff']:.0f}")
    cmd("floorUniform", f"{10 * np.log10(1 / 32):.0f}")
    cmd("floorHann", f"{10 * np.log10(1 / gr['nEff']):.0f}")
    # cost of the time-domain beamformer on one eRTIS measurement (note 7: 16,384 samples, 181 directions in 2D)
    Ks, Md = 16384, 181
    cmd("costAdds", f"{32 * Md * Ks / 1e6:.0f}")
    cmd("costSamples", "16{,}384")
    cmd("costDirs", f"{Md}")
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
