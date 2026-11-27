"""The eRTIS processing pipeline, simulated end to end in 2D (horizontal plane), and the figures of the draft.

Sensor: the 32 microphones of the eRTIS v3D (data/mic_coordinates.mat, copied from
`03 - PDM Microphones and Decimation/data/pdm_noise_2026-10-31/`), of which only the horizontal coordinate matters in
2D. The emitter sits at the array centre (in the real sensor it is 6 cm above it, which does not change the 2D story).
Call: hyperbolic FM downsweep 80 -> 20 kHz, 2.5 ms, 5 % raised-cosine ramps, at 450 kHz (the decimated rate, note 3).
Reflectors: points with amplitude sigma / r^2. Signals are synthesized in the frequency domain (exact delays), with
white noise. Processing as in rtisdev: matched filter -> delay-and-sum per direction (181 directions, -90..90 deg)
-> envelope (|analytic signal|, low-pass) -> energyscape (range x direction, dB).
Notation as in the note: s_M_i[k] microphone signals, s_b the call, s_MF_i[k] matched-filtered, s^BF_psi[k] beamformed,
s^EN_psi[k] envelope, P(r, psi) energyscape, tau_i(psi) = sin(theta) p_y(i) / c in the horizontal plane.

Writes figures/*.pdf and figures/numbers.tex.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from scipy import signal

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply  # noqa: E402
from frames import layout_axes, scene_axes, sensor_3d, triad_top, crop_3d  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"
C = 343.0
FS = 450e3
F_HI, F_LO, T_CALL = 80e3, 20e3, 2.5e-3
R_MAX = 5.0
N = 16384                                     # samples per microphone: 36 ms, 6.2 m of range
LP_ENV = 5e3                                  # envelope low-pass: zero-phase |H|^2 of a 2nd-order Butterworth (filtfilt),
                                              # as on real eRTIS data in the lab (2026 - RTISSLAM Real)
CELL = 0.02                                   # range cells of the energyscape (m), as in RTISSLAM
ALPHA = 1.5                                   # RW-CFAR gain kappa in the note (typical in the RTIS pipeline)
SMOOTH_CELLS = 3.0                            # RW-CFAR threshold smoothed along range (Gaussian, cells)
OS_Q = 0.5                                    # OS-CFAR: order statistic over the directions (the median)
ALPHA_OS = ALPHA / np.log(2)                  # same false-alarm rate as RW-CFAR for exponential noise (median = ln2 mean)
WEAK_DB = -12.0                               # the weak reflector, relative to the two strong ones at the same range
SCENE_OS = [(2.5, 40.0, 0.12), (2.5, -10.0, 0.12), (2.5, -60.0, 0.12 * 10 ** (WEAK_DB / 20))]
THETA = np.radians(np.linspace(-90, 90, 181))
REFLECTORS = [(1.2, 25.0, 0.05), (2.0, -35.0, 0.05), (2.0, -25.0, 0.05), (3.3, 55.0, 0.08)]   # r (m), theta (deg), sigma
SNR_NOISE = 2e-4                              # white noise std per sample (relative units)
rng = np.random.default_rng(1)


def mic_positions():
    """Horizontal coordinate y (m) of the 32 microphones, centred, positive to the left; also the full 2D layout."""
    p = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3      # [32, 2] m
    p = p - p.mean(0)
    return p[:, 0], p


def call():
    n = int(round(T_CALL * FS))
    t = np.arange(n) / FS
    a, b = 1 / F_HI, (1 / F_LO - 1 / F_HI) / T_CALL
    x = np.sin(2 * np.pi / b * np.log1p(b * t / a))                 # instantaneous frequency 1/(a + b t)
    rn = int(0.05 * n)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(rn) / rn)
    x[:rn] *= ramp; x[-rn:] *= ramp[::-1]
    return t, x


def simulate(y, reflectors=None):
    """Microphone signals s_M_i [32, N samples]: every echo delayed exactly (frequency domain), plus white noise."""
    _, s = call()
    S = np.fft.rfft(s, N)
    f = np.fft.rfftfreq(N, 1 / FS)
    X = np.zeros((len(y), len(f)), complex)
    for r, th, sig in (REFLECTORS if reflectors is None else reflectors):
        q = r * np.array([np.cos(np.radians(th)), np.sin(np.radians(th))])
        d_back = np.hypot(q[0] - 0.0, q[1] - y)                          # reflector -> each microphone
        tau = (r + d_back) / C                                           # emitter at the array centre
        X += (sig / r ** 2) * S[None] * np.exp(-2j * np.pi * f[None] * tau[:, None])
    x = np.fft.irfft(X, N)
    return x + SNR_NOISE * rng.standard_normal(x.shape)


def matched_filter(x):
    """Analytic matched-filter output s_MF_i [32, N samples] (complex): one-sided S_MF_i = S_M_i x conj(S_b), normalized."""
    _, s = call()
    S = np.fft.fft(s, N)
    X = np.fft.fft(x, axis=-1)
    H = np.conj(S) / np.sum(np.abs(S) ** 2) * N
    H[N // 2 + 1:] = 0; H[1:N // 2] *= 2                           # one-sided: the analytic signal
    return np.fft.ifft(X * H, axis=-1)


def beamform(z, y):
    """Delay-and-sum s^BF_psi per direction (far field, exact delays tau_i(psi) in the frequency domain): [181, N] complex."""
    f = np.fft.fftfreq(N, 1 / FS)
    Z = np.fft.fft(z, axis=-1)
    out = np.empty((len(THETA), N), complex)
    for k, th in enumerate(THETA):
        tau = y * np.sin(th) / C        # tau_i(psi) = sin(theta) p_y(i) / c: mic i hears it earlier, delay it by that
        out[k] = np.fft.ifft((Z * np.exp(-2j * np.pi * f[None] * tau[:, None])).mean(0))
    return out


def envelope(b):
    """s^EN_psi: |analytic beamformer output|, then a zero-phase low-pass: filtfilt of a 2nd-order Butterworth (|H|^2, no
    range offset, no ringing)."""
    bb, aa = signal.butter(2, LP_ENV / (FS / 2))
    return np.maximum(signal.filtfilt(bb, aa, np.abs(b), axis=-1), 0.0)


def energyscape(env):
    """Energyscape P(r, psi): mean of (s^EN_psi)^2 per 2 cm range cell, from 0.5 to R_MAX: -> (cell centres [R], P [R, 181])."""
    r = r_axis()
    edges = np.arange(0.5, R_MAX + CELL / 2, CELL)
    idx = np.digitize(r, edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    P = np.zeros((len(edges) - 1, env.shape[0]))
    np.add.at(P, idx[ok], (env[:, ok] ** 2).T)
    P /= np.maximum(np.bincount(idx[ok], minlength=len(edges) - 1), 1)[:, None]
    return edges[:-1] + CELL / 2, P


def rw_cfar(P, alpha=ALPHA, smooth=SMOOTH_CELLS):
    """RW-CFAR (range-wise CFAR, as rtisslam/imaging_post.py `ams`): threshold T(r) = mean over directions of the
    linear power, smoothed along range with a Gaussian of `smooth` cells; P+ = max(P - kappa T, 0)."""
    from scipy.ndimage import gaussian_filter1d
    T = P.mean(axis=1, keepdims=True)
    if smooth > 0:
        T = gaussian_filter1d(T, smooth, axis=0, mode="nearest")
    return np.maximum(P - alpha * T, 0.0), T[:, 0]


def os_cfar(P, alpha=ALPHA_OS, q=OS_Q, smooth=SMOOTH_CELLS):
    """Range-wise ordered-statistic CFAR (after Rohling 1983): the reference at each range is the q-quantile of the
    linear power over the directions instead of the mean."""
    from scipy.ndimage import gaussian_filter1d
    T = np.quantile(P, q, axis=1, keepdims=True)
    if smooth > 0:
        T = gaussian_filter1d(T, smooth, axis=0, mode="nearest")
    return np.maximum(P - alpha * T, 0.0), T[:, 0]


def fig_os(y):
    """Two strong reflectors and one weak one (18 dB weaker) at the same range: RW-CFAR against OS-CFAR."""
    env = envelope(beamform(matched_filter(simulate(y, SCENE_OS)), y))
    rc, P = energyscape(env)
    Prw, Trw = rw_cfar(P)
    Pos, Tos = os_cfar(P)
    th = np.degrees(THETA)
    ref = P.max()
    db = lambda X: 10 * np.log10(np.maximum(X, 1e-30) / ref)
    # all figures are drawn at about their printed size, so that the uniform text sizes of plotstyle fit the layout;
    # angle axes run from -90 on the left to 90 on the right (Jan, 2026-11-24)
    fig = plt.figure(figsize=(5.9, 4.9), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.85])
    for k, (img, title) in enumerate([(P, "a) Energyscape"), (Prw, "b) RW-CFAR"), (Pos, "c) OS-CFAR (Median)")]):
        ax = fig.add_subplot(gs[0, k])
        im = ax.pcolormesh(th, rc, db(img), cmap=CMAP, vmin=-40, vmax=0, shading="auto", rasterized=True)
        for j, (rr, tt, _) in enumerate(SCENE_OS):
            ax.plot(tt, rr, "o", ms=12, mfc="none", mec="white", mew=1.0)
        ax.text(SCENE_OS[2][1], SCENE_OS[2][0] + 0.045, "weak", color="white", fontsize=8, ha="center",
                va="bottom")                                  # right above the circle of the weak reflector
        ax.set_xlim(-90, 90); ax.set_ylim(2.2, 2.8); ax.grid(False); ax.set_xticks([-90, 0, 90])
        ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)")
        if k == 0:
            ax.set_ylabel("Range (m)")
        else:
            ax.set_yticklabels([])
        ax.set_title(title, loc="left", fontsize=10)
    cb = fig.colorbar(im, ax=fig.axes[:3], location="right", pad=0.02)
    cb.ax.set_title("dB", fontsize=8)
    ax = fig.add_subplot(gs[1, :])
    i = np.argmin(abs(rc - SCENE_OS[0][0]))
    ax.plot(th, db(P[i]), color=INK, lw=1.4, label="energyscape at 2.5 m")
    ax.plot(th, db(np.full_like(th, ALPHA * Trw[i])), color=AMBER, lw=1.4, ls="--",
            label=r"RW-CFAR threshold (%.1f $\times$ mean)" % ALPHA)
    ax.plot(th, db(np.full_like(th, ALPHA_OS * Tos[i])), color=MAGENTA, lw=1.4, ls="--",
            label=r"OS-CFAR threshold (%.2f $\times$ median)" % ALPHA_OS)
    ax.set_xlim(-90, 90); ax.set_ylim(-30, 2); ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)"); ax.set_ylabel("Level (dB)")
    ax.annotate("weak reflector", (SCENE_OS[2][1], db(P[i, np.argmin(abs(th - SCENE_OS[2][1]))])), (-35, -24),
                fontsize=8, color=INK, arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7))
    fig.legend(loc="outside lower center", ncols=2, fontsize=9.5, frameon=False)   # below the data
    ax.set_title("d) Cut at 2.5 m With Both Thresholds", loc="left",
                 fontsize=10)
    fig.savefig(FIG / "cfar_os.pdf"); plt.close(fig)
    jw = np.argmin(abs(th - SCENE_OS[2][1]))
    weak_db = db(P[i, jw])
    return dict(weak_db=weak_db, rw_thr_db=db(ALPHA * Trw[i]), os_thr_db=db(ALPHA_OS * Tos[i]),
                median_db=db(np.median(P[i])), mean_db=db(P[i].mean()),
                rw_kept=bool(Prw[i, jw] > 0), os_kept=bool(Pos[i, jw] > 0),
                strong_kept=bool(all(Pos[i, np.argmin(abs(th - t))] > 0 for _, t, _ in SCENE_OS[:2])))


def sensor(ax, p, L=0.4, heading=0.0, left_vec=None):
    """Triad in data coordinates: dot, x (forward) in magenta, y (left) in teal. `left_vec` overrides the left
    direction, for top views whose horizontal axis is y, inverted (x up the page, y to the left)."""
    p = np.asarray(p, float)
    fwd = np.array([np.cos(heading), np.sin(heading)])
    left = np.array([-fwd[1], fwd[0]]) if left_vec is None else np.asarray(left_vec, float)
    for v, col in [(fwd, MAGENTA), (left, TEAL)]:
        ax.annotate("", p + L * v, p, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, shrinkA=0, shrinkB=0,
                                                      mutation_scale=9), zorder=8)
    ax.plot(*p, "o", color=INK, ms=4.5, mec="white", mew=0.8, zorder=9)


def r_axis():
    return np.arange(N) / FS * C / 2


def fig_array(p2, theta=35.0, phi=25.0):
    """a) Sketch of the sensor frame (x forward, y left, z up), the array in the YZ plane and a direction psi with
    azimuth theta and elevation phi. b) The real layout of the 32 microphones, seen from behind the sensor."""
    fig = plt.figure(figsize=(6.0, 2.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.2)
    ax = fig.add_subplot(gs[0], projection="3d", computed_zorder=False)
    sensor_3d(ax, p2, fs=10, expand=1.3)   # the shared drawing of the book's frame (common/frames.py)
    crop_3d(ax)                # the figure ends at the drawing, not at the mostly empty 3D box
    ax = fig.add_subplot(gs[1])
    ax.plot(p2[:, 0] * 1e3, p2[:, 1] * 1e3, "o", color=INK, ms=4)
    for yi in p2[:, 0]:
        ax.plot([yi * 1e3, yi * 1e3], [-30, -24], color=MAGENTA, lw=1)
    layout_axes(ax)
    ax.set_xlim(40, -40); ax.set_ylim(-42, 25)
    ax.text(38, -40, "used in 2D: $p_y$ only", color=MAGENTA, fontsize=9)
    ax.set_title("b) The 32 Microphones, Seen From Behind", loc="left", fontsize=10)
    fig.text(0.02, ax.get_position().y1 + 0.03, "a) The Sensor Frame (Array to Scale)", fontsize=10, ha="left",
             va="bottom")
    fig.savefig(FIG / "array.pdf"); plt.close(fig)


def fig_scene():
    # top view as in every top view of the book (common/frames.py): x up the page, y to the left, equal axes, cropped
    # to the reflectors so the figure is wide and low
    fig, ax = plt.subplots(figsize=(4.0, 2.5))
    scene_axes(ax, fs=10)
    for k, (r, th, _) in enumerate(REFLECTORS):
        x, y = r * np.cos(np.radians(th)), r * np.sin(np.radians(th))
        ax.plot(y, x, "o", color=INK, ms=6)
        ax.text(y - 0.1, x + 0.08, "ABCD"[k], fontsize=10)
    triad_top(ax, L=0.4, lw=1.6)
    ax.set_xlim(3.2, -1.7); ax.set_ylim(-0.3, 2.4)
    ax.set_xticks(np.arange(-1, 4)); ax.set_yticks(np.arange(0, 3))
    ax.set_title("Reflectors A to D, Seen From Above", loc="left", fontsize=10)
    fig.savefig(FIG / "scene.pdf"); plt.close(fig)


def fig_call():
    t, s = call()
    fig = plt.figure(figsize=(5.9, 2.4), layout="constrained")
    gs = fig.add_gridspec(1, 2)
    ax = fig.add_subplot(gs[0])
    ax.plot(t * 1e3, s, color=MAGENTA, lw=0.3, alpha=0.6)
    a, b = 1 / F_HI, (1 / F_LO - 1 / F_HI) / T_CALL
    ax2 = ax.twinx()
    ax2.plot(t * 1e3, 1 / (a + b * t) / 1e3, color=INK, lw=1.4)
    ax2.set_ylabel("Frequency (kHz)"); ax2.grid(False); ax2.spines["right"].set_visible(True)
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("Call $s_b(t)$")
    ax.set_title("a) Hyperbolic Sweep", loc="left", fontsize=10)
    ax = fig.add_subplot(gs[1])
    f = np.fft.rfftfreq(8192, 1 / FS)
    Sdb = 20 * np.log10(np.abs(np.fft.rfft(s, 8192)) + 1e-12)
    ax.plot(f / 1e3, Sdb - Sdb.max(), color=MAGENTA)
    ax.set_xlim(0, 120); ax.set_ylim(-40, 3)
    ax.set_xlabel("Frequency (kHz)"); ax.set_ylabel(r"Spectrum $|S_b(j\omega)|$ (dB)")
    ax.set_title("b) Spectrum of the Call", loc="left", fontsize=10)
    fig.savefig(FIG / "call.pdf"); plt.close(fig)


def fig_signals(x, z):
    r = r_axis()
    fig = plt.figure(figsize=(5.9, 3.9), layout="constrained")
    gs = fig.add_gridspec(2, 1)
    ax = fig.add_subplot(gs[0])
    for k, i in enumerate([0, 8, 16, 24]):
        ax.plot(r, x[i] / np.abs(x).max() * 0.45 + k, color=[INK, GREY, TEAL, MAGENTA][k], lw=0.5)
    ax.set_xlim(0.8, 4.0); ax.set_yticks(range(4)); ax.set_yticklabels([f"mic {i + 1}" for i in (0, 8, 16, 24)])
    ax.set_xlabel("Range $ct/2$ (m)")
    ax.set_title("a) Four of the 32 Microphone Signals", loc="left",
                 fontsize=10)
    ax = fig.add_subplot(gs[1])
    ax.plot(r, np.real(z[0]), color=GREY, lw=0.6, label=r"matched-filter output, real part of $s_{MF_1}[k]$")
    ax.plot(r, np.abs(z[0]), color=MAGENTA, lw=1.2, label=r"its envelope $|s_{MF_1}[k]|$")
    ax.set_xlim(0.8, 4.0)
    ax.set_xlabel("Range $ct/2$ (m)"); ax.set_ylabel("Output")
    ax.legend(loc="upper right", fontsize=9.5, frameon=True)
    ax.set_title("b) After the Matched Filter (Microphone 1)", loc="left",
                 fontsize=10)
    fig.savefig(FIG / "signals.pdf"); plt.close(fig)


def fig_beam(bf, env):
    r = r_axis()
    th = np.degrees(THETA)
    fig = plt.figure(figsize=(5.9, 5.0), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[0.8, 1.2])
    ax = fig.add_subplot(gs[0, :])
    k_on, k_off = np.argmin(abs(th - REFLECTORS[0][1])), np.argmin(abs(th + 60))
    ax.plot(r, np.real(bf[k_on]), color=MAGENTA, lw=0.7, label=f"steered to A ({REFLECTORS[0][1]:.0f}°)".replace("°", r"$^\circ$"))
    ax.plot(r, np.real(bf[k_off]), color=GREY, lw=0.7, label=r"steered to $-60^\circ$")
    ax.set_xlim(1.0, 1.4)
    ax.set_xlabel("Range (m)"); ax.set_ylabel(r"Beamformer output $s^{BF}_\psi$")
    ax.legend(loc="upper right", fontsize=9.5, frameon=True)
    ax.set_title("a) Delay-and-Sum Output Around the Range of A", loc="left", fontsize=10)
    ref = np.abs(np.real(bf)).max()
    m = (r >= 1.9) & (r <= 2.1)
    for k, (img, title) in enumerate([(np.abs(np.real(bf)), "b) Before the Envelope"), (env, "c) After the Envelope")]):
        ax = fig.add_subplot(gs[1, k])
        im = ax.pcolormesh(th, r[m], 20 * np.log10(np.maximum(img[:, m].T, 1e-12) / ref), cmap=CMAP, vmin=-30, vmax=0,
                           shading="auto", rasterized=True)
        for rr, tt, _ in REFLECTORS[1:3]:
            ax.plot(tt, rr, "o", ms=14, mfc="none", mec="white", mew=1.0)
        ax.set_xlim(-55, -5); ax.set_ylim(1.93, 2.07); ax.grid(False)
        ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)"); ax.set_ylabel("Range (m)" if k == 0 else "")
        ax.set_title(title + ", B and C", loc="left", fontsize=9)
    cb = fig.colorbar(im, ax=fig.axes[-2:], location="right", pad=0.02)
    cb.ax.set_title("dB", fontsize=8)
    fig.savefig(FIG / "beam.pdf"); plt.close(fig)


def fig_zerophase(bf):
    """Why the envelope low-pass is applied forward and backward: a) frequency response of the causal Butterworth
    (|H| and its phase) and of the forward-backward filter (|H|^2, zero phase), and a brick-wall low-pass with the
    same -6 dB point; b) the envelope of A through each of them."""
    bb, aa = signal.butter(2, LP_ENV / (FS / 2))
    f = np.linspace(1, 20e3, 800)
    _, H = signal.freqz(bb, aa, worN=f, fs=FS)
    r = r_axis()
    k = np.argmin(abs(np.degrees(THETA) - REFLECTORS[0][1]))
    raw = np.abs(bf[k])
    causal = signal.lfilter(bb, aa, raw)
    zero = signal.filtfilt(bb, aa, raw)
    R = np.fft.rfft(raw); fr = np.fft.rfftfreq(N, 1 / FS)
    brick = np.fft.irfft(R * (fr <= LP_ENV), N)
    i0 = np.argmax(zero)
    r0 = r[i0]
    fig = plt.figure(figsize=(5.9, 2.9), layout="constrained")
    gs = fig.add_gridspec(1, 2)
    ax = fig.add_subplot(gs[0])
    ax.plot(f / 1e3, 20 * np.log10(np.abs(H)), color=GREY, lw=1.4, label="causal, $|H|$")
    ax.plot(f / 1e3, 40 * np.log10(np.abs(H)), color=MAGENTA, lw=1.6, label="forward-backward, $|H|^2$")
    ax.plot([0, LP_ENV / 1e3, LP_ENV / 1e3, 20], [0, 0, -60, -60], color=TEAL, lw=1.2, label="brick-wall")
    ax.set_xlim(0, 20); ax.set_ylim(-30, 3)
    ax.set_xlabel("Frequency (kHz)"); ax.set_ylabel("Gain (dB)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=1, fontsize=9.5, frameon=False)   # below the data
    ax2 = ax.twinx()
    ax2.plot(f / 1e3, np.degrees(np.unwrap(np.angle(H))), color=GREY, lw=1.0, ls="--")
    ax2.axhline(0, color=MAGENTA, lw=1.0, ls="--")
    ax2.set_ylim(-190, 10); ax2.set_ylabel(r"Phase ($^\circ$), dashed"); ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax.set_title("a) Gain and Phase of the Low-Pass", loc="left", fontsize=10)
    ax = fig.add_subplot(gs[1])
    m = (r > r0 - 0.07) & (r < r0 + 0.16)
    sc = zero.max()
    ax.plot((r[m] - r0) * 1e3, raw[m] / raw.max() * 0.6, color=INK, lw=0.6, label="raw (scaled)")
    ax.plot((r[m] - r0) * 1e3, causal[m] / sc, color=GREY, lw=1.4, label="causal")
    ax.plot((r[m] - r0) * 1e3, brick[m] / sc, color=TEAL, lw=1.2, label="brick-wall")
    ax.plot((r[m] - r0) * 1e3, zero[m] / sc, color=MAGENTA, lw=1.6, label="forward-backward")
    ax.axvline(0, color=INK, lw=0.6, ls=":")
    ax.set_xlim(-60, 150); ax.set_ylim(-0.1, 1.2)
    ax.set_xlabel("Range relative to A (mm)"); ax.set_ylabel("Envelope")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=1, fontsize=9.5, frameon=False)   # below the data
    ax.set_title("b) Envelope of A", loc="left", fontsize=10)
    fig.savefig(FIG / "zerophase.pdf"); plt.close(fig)
    shift_mm = (r[np.argmax(causal)] - r0) * 1e3
    gd_mm = np.sqrt(2) / (2 * np.pi * LP_ENV) * C / 2 * 1e3          # group delay at DC of a 2nd-order Butterworth
    # ringing of the brick-wall output: largest |side value| beyond the first zero crossing, relative to the peak
    # ringing of the brick-wall output: its largest side peak 25-70 mm behind the main peak, relative to the peak
    j = np.argmax(brick)
    side = (r > r[j] + 0.025) & (r < r[j] + 0.07)
    ring_db = 20 * np.log10(brick[side].max() / brick[j])
    return dict(shift_mm=shift_mm, gd_mm=gd_mm, ring_db=ring_db, peak_ratio=causal.max() / zero.max())


def fig_energyscape(env):
    """The energyscape and RW-CFAR step by step: a) P(r, psi); b) the reference T(r), the mean over all directions,
    before and after smoothing along range, and the threshold kappa T(r); c) the ratio P / (kappa T): only cells above
    0 dB survive; d) P+ = max(P - kappa T, 0); e) a cut at the range of A."""
    from scipy.ndimage import gaussian_filter1d
    rc, P = energyscape(env)
    Pp, T = rw_cfar(P)
    T_raw = P.mean(axis=1)
    th = np.degrees(THETA)
    ref = P.max()
    db = lambda X: 10 * np.log10(np.maximum(X, 1e-30) / ref)
    fig = plt.figure(figsize=(6.4, 6.3), layout="constrained")
    outer = fig.add_gridspec(2, 1, height_ratios=[1.55, 0.75])
    gs = outer[0].subgridspec(2, 4, height_ratios=[0.05, 1.45])
    axs = [fig.add_subplot(gs[1, k]) for k in range(4)]
    im = axs[0].pcolormesh(th, rc, db(P), cmap=CMAP, vmin=-40, vmax=0, shading="auto", rasterized=True)
    ax = axs[1]
    ax.plot(db(T_raw), rc, color=GREY, lw=0.8, label="mean")
    ax.plot(db(T), rc, color=MAGENTA, lw=1.4, label="smoothed")
    ax.plot(db(ALPHA * T), rc, color=MAGENTA, lw=1.2, ls="--", label=r"$\kappa \cdot P_{\mathrm{ref}}(r)$")
    ax.set_xlim(-45, -5); ax.set_xticks([-40, -20])
    ax.set_xlabel("Level (dB)")
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.585), fontsize=9.5, frameon=False, handlelength=1.2,
              labelspacing=0.1, borderpad=0.1)  # inside the panel, in the empty band between the echoes at 2 m and 3.3 m
    ratio = 10 * np.log10(np.maximum(P, 1e-30) / (ALPHA * T[:, None]))
    im2 = axs[2].pcolormesh(th, rc, ratio, cmap=CMAP, vmin=-15, vmax=15, shading="auto", rasterized=True)
    strong = np.where(db(P) > -40, ratio, -99)                 # outline only what is visible in a), not the noise
    axs[2].contour(th, rc, strong, levels=[0], colors="white", linewidths=0.7)
    axs[3].pcolormesh(th, rc, db(Pp), cmap=CMAP, vmin=-40, vmax=0, shading="auto", rasterized=True)
    titles = [r"a) $P(r,\psi)$", r"b) $P_{\mathrm{ref}}(r)$", r"c) $P/(\kappa \cdot P_{\mathrm{ref}})$", r"d) $P^{+}$"]
    for k, ax in enumerate(axs):
        ax.set_ylim(0.5, 4.0)
        ax.set_title(titles[k], loc="left", fontsize=10)
        if k != 1:
            ax.grid(False)
            ax.set_xlim(-90, 90); ax.set_xticks([-60, 0, 60])
            ax.set_xlabel(r"$\theta$ ($^\circ$)")
            for j, (rr, tt, _) in enumerate(REFLECTORS):
                ax.plot(tt, rr, "o", ms=10, mfc="none", mec="white", mew=0.9)
                ax.text(tt + (-6 if j == 1 else 6), rr + 0.13, "ABCD"[j], color="white", fontsize=8,
                        ha="right" if j == 1 else "left")      # B left of its circle, away from C
        if k == 0:
            ax.set_ylabel("Range (m)")
        else:
            ax.set_yticklabels([])
    for cax_k, mappable, lab in [(0, im, "a) and d), dB"), (2, im2, "c), dB (white: 0 dB)"), (3, im, "")]:
        if cax_k == 3:
            continue
        cax = fig.add_subplot(gs[0, cax_k])
        cb = fig.colorbar(mappable, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=7, top=True, bottom=False, labeltop=True, labelbottom=False)
        cb.ax.set_title(lab, fontsize=7, pad=3)        # matplotlib already lifts it above the top tick labels
    ax = fig.add_subplot(outer[1])
    i = np.argmin(abs(rc - REFLECTORS[0][0]))
    ax.plot(th, db(P[i]), color=INK, lw=1.4, label="energyscape at the range of A")
    ax.plot(th, db(np.full_like(th, ALPHA * T[i])), color=MAGENTA, lw=1.4, ls="--",
            label=r"threshold $\kappa \cdot P_{\mathrm{ref}}(r)$ (mean over all directions)")
    ax.plot(th, db(Pp[i]), color=TEAL, lw=1.6, label="after RW-CFAR")
    ax.set_xlim(-90, 90); ax.set_ylim(-60, 2); ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)"); ax.set_ylabel("Level (dB)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncols=2, fontsize=9.5, frameon=False)   # below the data
    ax.set_title("e) Cut at the Range of A", loc="left", fontsize=10)
    fig.savefig(FIG / "energyscape.pdf"); plt.close(fig)
    return rc, P, Pp, T


def sgn(v, fmt=".0f"):
    """A number for the text, with a typographic minus."""
    return ("\\ensuremath{-}" if round(v, 6) < 0 and f"{abs(v):{fmt}}" != f"{0:{fmt}}" else "") + f"{abs(v):{fmt}}"


def write_numbers(env, cf):
    r = r_axis()
    k = np.argmin(abs(np.degrees(THETA) - REFLECTORS[0][1]))
    i0 = np.argmin(abs(r - REFLECTORS[0][0]))
    seg = env[k, i0 - 200:i0 + 200]
    half = seg >= seg.max() / 2
    width_mm = half.sum() / FS * C / 2 * 1e3
    r_idx = np.argmax(env[:, i0 - 200:i0 + 200].max(1))
    prof = env[:, i0 - 200:i0 + 200].max(1)
    bw_deg = np.ptp(np.degrees(THETA)[prof >= prof.max() / np.sqrt(2)])
    B = F_HI - F_LO
    L = ["\\newcommand{\\resTheory}{" + f"{C / (2 * B) * 1e3:.1f}" + "}",
         "\\newcommand{\\resEnvelope}{" + f"{width_mm:.0f}" + "}",
         "\\newcommand{\\beamwidthA}{" + f"{bw_deg:.0f}" + "}",
         "\\newcommand{\\nSamples}{" + f"{N:,}".replace(",", "{,}") + "}",
         "\\newcommand{\\rawRate}{" + f"{32 * 4.5:.0f}" + "}",
         "\\newcommand{\\pcmRate}{" + f"{32 * 450e3 / 1e6:.1f}" + "}",
         "\\newcommand{\\lpEnv}{" + f"{LP_ENV / 1e3:.0f}" + "}",
         "\\newcommand{\\cfarAlpha}{" + f"{ALPHA:.1f}" + "}",
         "\\newcommand{\\cfarSmooth}{" + f"{SMOOTH_CELLS:.0f}" + "}",
         "\\newcommand{\\maxDelay}{" + f"{np.abs(MIC_Y).max() / C * 1e6:.0f}" + "}",
         "\\newcommand{\\maxDelaySamples}{" + f"{np.abs(MIC_Y).max() / C * FS:.0f}" + "}",
         "\\newcommand{\\zpShift}{" + f"{ZP['shift_mm']:.0f}" + "}",
         "\\newcommand{\\zpGroupDelay}{" + f"{ZP['gd_mm']:.1f}" + "}",
         "\\newcommand{\\zpGroupDelayUs}{" + f"{ZP['gd_mm'] / 1e3 * 2 / C * 1e6:.0f}" + "}",
         "\\newcommand{\\zpRing}{" + sgn(ZP['ring_db']) + "}"]
    rc, P, Pp, T = cf
    # sidelobe level at the range of A before CFAR (outside +-10 deg of A), and what survives after CFAR
    i = np.argmin(abs(rc - REFLECTORS[0][0]))
    th = np.degrees(THETA)
    away = np.abs(th - REFLECTORS[0][1]) > 20
    side_db = 10 * np.log10(P[i, away].max() / P[i].max())
    side_after = Pp[i, away].max()
    side_after_db = 10 * np.log10(side_after / P[i].max()) if side_after > 0 else None
    kept = [bool(Pp[np.argmin(abs(rc - rr)), np.argmin(abs(th - tt))] > 0) for rr, tt, _ in REFLECTORS]
    # range cells with noise only (more than 0.3 m from every reflector): how many cells pass, and how strong they are
    noise_r = np.all([np.abs(rc - rr) > 0.3 for rr, _, _ in REFLECTORS], axis=0)
    noise_pass = 100 * (Pp[noise_r] > 0).mean()
    noise_db = 10 * np.log10(P[noise_r][Pp[noise_r] > 0].max() / P.max())
    os_ = OS
    L += ["\\newcommand{\\noisePass}{" + f"{noise_pass:.0f}" + "}",
          "\\newcommand{\\noiseDb}{" + sgn(noise_db) + "}",
          "\\newcommand{\\noisePassTheory}{" + f"{100 * np.exp(-ALPHA):.0f}" + "}"]
    L += ["\\newcommand{\\sidelobeA}{" + sgn(side_db, ".0f") + "}",
          "\\newcommand{\\keptAll}{" + ("all four" if all(kept) else f"{sum(kept)} of four") + "}",
          "\\newcommand{\\sidelobeAafter}{" + ("removed" if side_after_db is None else sgn(side_after_db) + "~dB") + "}",
          "\\newcommand{\\kappaOS}{" + f"{ALPHA_OS:.2f}" + "}",
          "\\newcommand{\\weakDb}{" + sgn(os_['weak_db'], ".0f") + "}",
          "\\newcommand{\\weakSet}{" + f"{-WEAK_DB:.0f}" + "}",
          "\\newcommand{\\medianDb}{" + sgn(os_['median_db'], ".0f") + "}",
          "\\newcommand{\\meanDb}{" + sgn(os_['mean_db'], ".0f") + "}",
          "\\newcommand{\\thrGap}{" + f"{os_['rw_thr_db'] - os_['os_thr_db']:.1f}" + "}",
          "\\newcommand{\\rwThr}{" + sgn(os_['rw_thr_db'], ".0f") + "}",
          "\\newcommand{\\osThr}{" + sgn(os_['os_thr_db'], ".0f") + "}",
          "\\newcommand{\\rwKept}{" + ("keeps" if os_['rw_kept'] else "removes") + "}",
          "\\newcommand{\\osKept}{" + ("keeps" if os_['os_kept'] else "removes") + "}"]
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    apply()
    FIG.mkdir(exist_ok=True)
    y, p2 = mic_positions()
    x = simulate(y)
    z = matched_filter(x)
    bf = beamform(z, y)
    env = envelope(bf)
    global MIC_Y, ZP, OS
    MIC_Y = y
    fig_array(p2)
    fig_scene()
    fig_call()
    fig_signals(x, z)
    fig_beam(bf, env)
    ZP = fig_zerophase(bf)
    cf = fig_energyscape(env)
    OS = fig_os(y)
    write_numbers(env, cf)


if __name__ == "__main__":
    main()
