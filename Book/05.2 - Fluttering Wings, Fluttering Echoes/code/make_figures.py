"""Figures for the draft note Fluttering Echoes, from the model in flutter.py. Writes into figures/.

geometry.pdf  a) sonar and insect, b) the wing over one wingbeat, c) the wing angle and the glint moments
cf.pdf        a long CF call (80 kHz): a) echo envelope (glints), b) spectrogram (micro-Doppler)
fm.pdf        short FM calls (eRTIS-like): echo level per call at 100 and 10 calls per second (aliasing), and the
              distribution of the echo level over calls (insect vs static reflector), and d) the apparent modulation
              frequency against the wingbeat rate, for several call rates
fmstft.pdf    the echo spectrum of short FM calls against emission time (slow time): any moment, and 100 calls/s
jamf.pdf      joint acoustic and modulation frequency (JAMF) maps of the CF echo (50 and 200 ms) and of FM ping
              sequences at 100 and 10 calls per second
numbers.tex   numbers quoted in tex/chapter.tex (with those of Table tab:insects, from compare_numbers())
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply  # noqa: E402
from frames import scene_axes, triad_top  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import flutter as M  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"
F_CF = 80e3
T_CF = 0.05
NUM = {}


def sensor(ax, p, L=0.1, heading=0.0):
    """The sonar triad: position (dot), pointing direction x (magenta), left y (teal)."""
    p = np.asarray(p, float)
    fwd = np.array([np.cos(heading), np.sin(heading)]); left = np.array([-fwd[1], fwd[0]])
    for v, col in [(fwd, MAGENTA), (left, TEAL)]:
        ax.annotate("", p + L * v, p, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, shrinkA=0, shrinkB=0,
                                                      mutation_scale=9), zorder=8)
    ax.plot(*p, "o", color=INK, ms=4.5, mec="white", mew=0.8, zorder=9)


def glint_window_deg():
    """Half-width of the specular main lobe in wing angle at the CF frequency: k L sin(beta) = pi."""
    lam = M.C / F_CF
    return np.degrees(np.arcsin(lam / (2 * M.L)))


def fig_geometry():
    """a) and b) are top views as everywhere in the book (common/frames.py): x (forward) up the page, y (left) to the
    left of the page."""
    # all figures are drawn at about their printed size, so that the uniform text sizes of plotstyle fit the layout
    fig = plt.figure(figsize=(4.8, 3.5), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[0.3, 1], height_ratios=[1.1, 0.8])   # a) a narrow strip (Fable review)
    ax = fig.add_subplot(gs[:, 0])
    scene_axes(ax, fs=9)
    ax.plot([0, 0], [0, M.R0], color=GREY, lw=0.8, ls="--")
    ax.plot(0, M.R0, "o", color=INK, ms=6)
    ax.text(0, M.R0 + 0.05, "insect\n(not to scale)", ha="center", va="bottom", fontsize=8)
    triad_top(ax, L=0.12, lw=1.6)
    ax.text(-0.03, -0.04, "sonar", fontsize=8, ha="left", va="top")
    ax.set_xlim(0.2, -0.2); ax.set_ylim(-0.12, 1.28)
    ax.set_xticks([0.1, -0.1])
    ax.set_title(f"a) Insect at {M.R0:.0f} m", loc="left", fontsize=10)

    ax = fig.add_subplot(gs[0, 1])
    scene_axes(ax, fs=9, xlabel=False, ylabel=False)
    T = 1 / M.F_W
    for ph in np.linspace(0, 1, 13)[:-1]:
        p = M.elements(ph * T)[0] * 100                              # cm
        ax.plot(p[:, 1], p[:, 0] - M.R0 * 100, color=GREY, lw=1.0, alpha=0.6)
    a0 = np.arcsin(-M.BETA_OFF / M.BETA0) / (2 * np.pi * M.F_W)      # the two moments with beta = 0
    for tg in (a0 % T, (T / 2 - a0) % T):
        p = M.elements(tg)[0] * 100
        ax.plot(p[:, 1], p[:, 0] - M.R0 * 100, color=MAGENTA, lw=2.5)
    ax.plot(0, 0, "o", color=INK, ms=7, zorder=5)
    ax.annotate("", (-0.7, -2.0), (-0.7, -0.5), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
    ax.text(-0.8, -1.25, "to the\nsonar", fontsize=8, ha="left", va="center")
    ax.text(2.3, 2.4, "facing the sonar: glint", color=MAGENTA, fontsize=8, ha="left", va="bottom")   # above the fan
    ax.set_xlim(2.6, -1.9); ax.set_ylim(-2.3, 3.1)
    ax.set_xlabel(r"$y$ (cm), left $\leftarrow$", fontsize=9); ax.set_ylabel("$x - r_0$ (cm)", fontsize=9)
    ax.set_title("b) Wing Over One Wingbeat", loc="left", fontsize=10)

    ax = fig.add_subplot(gs[1, 1])
    t = np.linspace(0, 2 / M.F_W, 2000)
    b = np.degrees(M.beta(t))
    w = glint_window_deg()
    ax.axhspan(-w, w, color=MAGENTA, alpha=0.12, lw=0)
    ax.plot(t * 1e3, b, color=INK, lw=1.5)
    ax.axhline(0, color=MAGENTA, lw=0.8)
    ax.text(0.6, -w - 3, f"glint window, $\\pm${w:.0f}° at 80 kHz".replace("°", "$^\\circ$"),
            color=MAGENTA, fontsize=8, va="top", zorder=6, bbox=dict(fc="white", ec="none", pad=0.4))
    ax.set_xlabel("Time $t$ (ms)"); ax.set_ylabel(r"Wing angle $\delta$ ($^\circ$)")
    ax.set_xlim(0, t[-1] * 1e3)
    ax.set_title(f"c) Wing Angle at {M.F_W:.0f} Wingbeats per Second", loc="left", fontsize=10)
    fig.savefig(FIG / "geometry.pdf"); plt.close(fig)
    NUM["glintWindow"] = f"{w:.0f}"


def fig_cf():
    c = M.cf_call(T_CF, F_CF)
    e = M.echo(c, 0.0)
    env = np.abs(signal.hilbert(e))
    t = np.arange(len(e)) / M.FS
    full = M.N_EL                                                    # a full glint (all elements in phase)
    fig = plt.figure(figsize=(5.3, 3.5), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[0.8, 1.1])
    ax = fig.add_subplot(gs[0])
    ax.plot(t * 1e3, 20 * np.log10(env / full + 1e-6), color=MAGENTA, lw=1.2)
    ax.axhline(20 * np.log10(M.BODY), color=GREY, lw=0.8, ls="--")
    ax.text(24, -40, "dashed: body alone", color=GREY, fontsize=8, ha="center", va="center")   # in free space
    ax.set_xlim(0, T_CF * 1e3); ax.set_ylim(-45, 5)
    ax.set_ylabel("Echo level (dB)")
    ax.set_title(f"a) Echo Envelope of a {T_CF * 1e3:.0f} ms Constant-Frequency Call at {F_CF / 1e3:.0f} kHz",
                 loc="left", fontsize=10)
    ax = fig.add_subplot(gs[1])
    nper = int(1e-3 * M.FS)
    f, tt, Z = signal.stft(e, fs=M.FS, nperseg=nper, noverlap=int(0.9 * nper), nfft=8 * nper)
    m = (f > F_CF - 6e3) & (f < F_CF + 6e3)
    Zd = 20 * np.log10(np.abs(Z[m]) / np.abs(Z[m]).max() + 1e-9)
    im = ax.pcolormesh(tt * 1e3, (f[m] - F_CF) / 1e3, Zd, cmap=CMAP, vmin=-50, vmax=0, shading="auto",
                       rasterized=True)
    ax.grid(True, color="white", alpha=0.35, lw=0.5); ax.set_axisbelow(False)
    ax.set_xlim(0, T_CF * 1e3)
    ax.set_xlabel("Time $t$ (ms)"); ax.set_ylabel("Frequency $f - f_0$ (kHz)")
    cb = fig.colorbar(im, ax=ax, pad=0.01); cb.ax.set_title("dB", fontsize=8)
    ax.set_title("b) Spectrogram With the Doppler Spread of Each Glint", loc="left",
                 fontsize=10)
    fig.savefig(FIG / "cf.pdf"); plt.close(fig)
    # numbers
    above = env > env.max() / 2
    edges = np.flatnonzero(np.diff(above.astype(int)))
    widths = (edges[1::2] - edges[0::2]) / M.FS * 1e3
    NUM["glintDur"] = f"{np.median(widths):.1f}"
    NUM["glintOverBody"] = f"{20 * np.log10(env.max() / (M.BODY * full)):.0f}"
    vtip = M.BETA0 * 2 * np.pi * M.F_W * M.L
    NUM["tipSpeed"] = f"{vtip:.1f}"
    NUM["dopplerMax"] = f"{2 * vtip / M.C * F_CF / 1e3:.1f}"


def fm_level(t0, call):
    return M.matched_peak(call, M.echo(call, t0)) / M.N_EL


def fig_fm():
    call = M.hfm_call()
    T = 1 / M.F_W
    tg = np.linspace(0, T, 300, endpoint=False)
    lev = np.array([fm_level(t, call) for t in tg])                 # one wingbeat, finely: the pattern is periodic
    level = lambda t: np.interp(np.mod(t, T), tg, lev, period=T)
    fig = plt.figure(figsize=(5.0, 3.7), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    for k, (rate, dur, col, tl) in enumerate([(100.0, 0.25, MAGENTA, "a) 100 Calls per Second"),
                                              (10.0, 2.0, TEAL, "b) 10 Calls per Second")]):
        ax = fig.add_subplot(gs[0, k])
        tf = np.linspace(0, dur, 20000)
        ax.plot(tf * 1e3 if dur < 1 else tf, 20 * np.log10(level(tf)), color=GREY, lw=0.4, alpha=0.6)
        tc = np.arange(0, dur, 1 / rate)
        ax.plot(tc * 1e3 if dur < 1 else tc, 20 * np.log10(level(tc)), "o-", color=col, ms=3, lw=1.0)
        ax.set_xlim(0, dur * 1e3 if dur < 1 else dur); ax.set_ylim(-27, -3)
        ax.set_xlabel("Time $t$ (ms)" if dur < 1 else "Time $t$ (s)")
        if k == 0:
            ax.set_ylabel("Echo level (dB)")
        ax.set_title(tl, loc="left", fontsize=10)
    # c) the echo level over many calls at random moments: insect against a static reflector (1 dB measurement noise)
    rng = np.random.default_rng(1)
    li = 20 * np.log10(level(rng.uniform(0, 100, 20000)))
    ls = np.median(li) + rng.normal(0, 1.0, 20000)
    ax = fig.add_subplot(gs[1, 0])
    bins = np.linspace(-28, -2, 80)
    ax.hist(ls, bins, color=GREY, alpha=0.7, density=True, label="static (1 dB noise)")
    ax.hist(li, bins, color=MAGENTA, alpha=0.6, density=True, label="insect")
    ax.set_xlabel("Echo level per call (dB)"); ax.set_ylabel("Density")
    ax.legend(loc="upper right", fontsize=9.5, frameon=False, handlelength=1.2)  # inside the panel, clear of the data
    ax.set_title("c) Echo Level Over Many Calls", loc="left", fontsize=10)
    fig_alias(fig.add_subplot(gs[1, 1]))
    fig.savefig(FIG / "fm.pdf"); plt.close(fig)
    NUM["stdInsect"] = f"{np.std(li):.1f}"
    NUM["pGlintSim"] = f"{100 * np.mean(li > -15):.0f}"
    Tc = len(call) / M.FS
    NUM["pGlintFormula"] = f"{100 * 2 * M.F_W * (Tc + 0.7e-3):.0f}"
    NUM["fmMax"] = f"{20 * np.log10(lev.max()):.0f}"
    NUM["fmMin"] = f"{20 * np.log10(lev.min()):.0f}"


MOSQ = dict(L=0.0025, f_w=500.0, beta0_deg=20.0, beta_off_deg=5.0, n_el=10)


def insect_numbers(L, f_w, beta0_deg):
    """Tip speed, maximum Doppler at 80 kHz, glint window and duration (full window) from the formulas."""
    lam = M.C / F_CF
    b0 = np.radians(beta0_deg)
    v = b0 * 2 * np.pi * f_w * L
    df = 2 * v * F_CF / M.C
    x = lam / (2 * L)
    win = np.degrees(np.arcsin(x)) if x < 1 else 90.0
    tau = (lam / L) / (b0 * 2 * np.pi * f_w) if win < beta0_deg else float("nan")
    return v, df, win, tau


def compare_numbers():
    """The numbers of Table tab:insects: a moth and a mosquito at 80 kHz (wing echo envelopes of a CF call of 30 ms).
    The figure compare.pdf that this function drew was replaced by the table and removed (Fable review of Part 2)."""
    c = M.cf_call(0.03, F_CF)
    ref = None
    for name, kw in [("moth", {}), ("mosquito", MOSQ)]:
        old = M.set_insect(**kw) if kw else None
        e = M.echo(c, 0.0) - M.BODY * M.N_EL * c                       # the wing alone
        w = M.L / M.N_EL                                               # amplitude per element ~ its length
        env = np.abs(signal.hilbert(e)) * w
        if ref is None:
            ref = env.max()
        t = np.arange(len(e)) / M.FS
        m = (t > 0.003) & (t < 0.027)
        v, df, win, tau = insect_numbers(M.L, M.F_W, np.degrees(M.BETA0))
        key = "Moth" if name == "moth" else "Mosq"
        NUM["L" + key] = f"{M.L * 1e3:g}"; NUM["fw" + key] = f"{M.F_W:.0f}"; NUM["beta" + key] = f"{np.degrees(M.BETA0):.0f}"
        NUM["v" + key] = f"{v:.1f}"; NUM["df" + key] = f"{df / 1e3:.1f}"
        NUM["win" + key] = f"{win:.0f}" if win < 89 else "none"
        NUM["tau" + key] = f"{tau * 1e3:.1f}" if np.isfinite(tau) else "--"
        NUM["peak" + key] = f"{20 * np.log10(env[m].max() / ref):.0f}"
        NUM["mod" + key] = f"{20 * np.log10(env[m].max() / max(env[m].min(), 1e-9)):.0f}" if name != "moth" else "$>$40"
        if old:
            M.set_insect(**old)


def fig_alias(ax):
    """Panel d of fm.pdf: the apparent rate against the wingbeat rate, for several call rates."""
    fw = np.linspace(0, 600, 2401)
    for fc, col in [(10.0, TEAL), (100.0, MAGENTA), (300.0, AMBER)]:
        fa = np.abs(fw - np.round(fw / fc) * fc)
        ax.plot(fw, fa, color=col, lw=1.2, label=f"{fc:.0f} calls/s")
    ax.plot(fw, fw, color=GREY, lw=0.8, ls="--")
    ax.text(225, 265, "no aliasing", color=GREY, fontsize=8, ha="right", va="center")
    for f0, lab in [(M.F_W, "moth"), (MOSQ["f_w"], "mosquito")]:
        ax.axvline(f0, ymax=0.44, color=INK, lw=0.7, ls=":")
        ax.text(f0 + 6, 132, lab, fontsize=8, ha="left", va="top")
    ax.set_xlim(0, 600); ax.set_ylim(0, 300)
    ax.set_xlabel("Wingbeat rate $f_w$ (Hz)"); ax.set_ylabel("Apparent rate $f_a$ (Hz)")
    ax.legend(loc="upper right", fontsize=9.5, frameon=False, handlelength=1.2, labelspacing=0.2,
              borderaxespad=0.1)  # inside the panel, above the labels of the two insects
    ax.set_title("d) Apparent Rate of the Wingbeat", loc="left", fontsize=10)
    NUM["aliasMothTen"] = f"{abs(M.F_W - round(M.F_W / 10) * 10):.0f}"
    NUM["aliasMothHundred"] = f"{abs(M.F_W - round(M.F_W / 100) * 100):.0f}"


FM_BAND = (22e3, 78e3)                                             # Hz, inside the 80-20 kHz sweep


def fm_spectra(t0s, call):
    """Echo power spectrum of single FM calls emitted at times t0s, divided by the call spectrum (the power transfer
    of the insect), relative to a full glint. Returns f (Hz, inside FM_BAND) and P [len(t0s), len(f)] (linear)."""
    pad = np.concatenate([call, np.zeros(int(0.5e-3 * M.FS))])     # room for the extra delay of the wing elements
    nfft = 4096
    f = np.fft.rfftfreq(nfft, 1 / M.FS)
    S = np.abs(np.fft.rfft(call, nfft)) ** 2
    m = (f > FM_BAND[0]) & (f < FM_BAND[1])
    P = np.array([np.abs(np.fft.rfft(M.echo(pad, t0), nfft)[m]) ** 2 / S[m] for t0 in t0s])
    return f[m], P / M.N_EL ** 2


def fig_fmstft():
    call = M.hfm_call()
    T = 1 / M.F_W
    ta = np.linspace(0, 2 * T, 240, endpoint=False)                 # a call at any moment, two wingbeats
    f, Pa = fm_spectra(ta, call)
    rate = 100.0
    tp = np.arange(0, 0.5, 1 / rate)                                 # the pings of a sonar calling 100 times/s
    _, Pp = fm_spectra(np.mod(tp, T), call)
    fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.4), layout="constrained")
    kw = dict(cmap=CMAP, vmin=-35, vmax=0, shading="auto", rasterized=True)
    ax = axs[0]
    ax.pcolormesh(ta * 1e3, f / 1e3, 10 * np.log10(Pa.T + 1e-12), **kw)
    ax.set_xlabel("Emission time (ms)"); ax.set_ylabel("Frequency $f$ (kHz)")
    # the model E_m(f) = S(f) H(f, t_m + t_s(f)): the sweep reaches frequency f at t_s(f) (hyperbolic sweep), so the
    # glint at t_g lights frequency f for the call emitted at t_g - R0/c - t_s(f) (white dashes)
    Tc = len(call) / M.FS
    ts = lambda fr: (1 / fr - 1 / 80e3) / ((1 / 20e3 - 1 / 80e3) / Tc)
    a0 = np.arcsin(-M.BETA_OFF / M.BETA0) / (2 * np.pi * M.F_W)
    for tg0 in (a0 % T, (T / 2 - a0) % T):
        x = (tg0 - M.R0 / M.C - ts(f)) * 1e3                       # first wingbeat only, the second left bare
        ax.plot(x % (T * 1e3), f / 1e3, color="white", lw=0.7, ls="--")
    ax.set_xlim(0, 2 * T * 1e3)
    ax.set_title("a) Call at Any Moment", loc="left", fontsize=10)
    ax = axs[1]
    im = ax.pcolormesh(tp, f / 1e3, 10 * np.log10(Pp.T + 1e-12), **kw)
    ax.set_xlabel("Slow time, ping emission (s)")
    ax.set_title(f"b) Pings at {rate:.0f} Calls per Second", loc="left", fontsize=10)
    for a in axs:
        a.grid(True, color="white", alpha=0.35, lw=0.5); a.set_axisbelow(False)
    cb = fig.colorbar(im, ax=axs, pad=0.01); cb.ax.set_title("dB", fontsize=8)
    fig.savefig(FIG / "fmstft.pdf"); plt.close(fig)
    NUM["sweepShift"] = f"{(ts(25e3) - ts(70e3)) * 1e3:.1f}"     # ms between the glint at 70 and at 25 kHz


def jamf(P, dt, nfft_factor=8):
    """JAMF of a time-frequency power map P [time, acoustic frequency] sampled every dt seconds: the magnitude of the
    Fourier transform over time of every acoustic-frequency bin (Hann window, zero-padded). Returns the modulation
    frequencies (Hz, 0 ... 1/(2 dt)) and J [modulation, acoustic]."""
    n = P.shape[0]
    J = np.abs(np.fft.rfft(P * np.hanning(n)[:, None], n=nfft_factor * n, axis=0))
    return np.fft.rfftfreq(nfft_factor * n, dt), J


LEAF = 0.5      # amplitude of a static clutter echo (a leaf 5 cm behind the insect), re a full glint (-6 dB)


def cf_jamf(T, leaf=LEAF):
    """STFT power (1 ms Hann, 0.1 ms hop) of the echo of a T-long CF call from the insect and a static leaf 0.3 ms
    behind it, steady part only, and its JAMF."""
    c = M.cf_call(T, F_CF)
    d = int(0.3e-3 * M.FS)
    e = M.echo(c, 0.0) + leaf * M.N_EL * np.concatenate([np.zeros(d), c[:-d]])
    nper, hop = int(1e-3 * M.FS), int(0.1e-3 * M.FS)
    f, tt, Z = signal.stft(e, fs=M.FS, nperseg=nper, noverlap=nper - hop, nfft=4 * nper, boundary=None,
                           padded=False)
    m = np.abs(f - F_CF) < 5e3
    keep = (tt > 0.003) & (tt < T - 0.003)
    P = (np.abs(Z[m][:, keep]) ** 2).T
    a, J = jamf(P, hop / M.FS)
    return f[m], a, J, P


def fig_jamf():
    fig = plt.figure(figsize=(5.0, 4.0), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    kw = dict(cmap=CMAP, vmin=-50, vmax=0, shading="auto", rasterized=True)
    axs = []
    for k, T in enumerate([0.05, 0.2]):
        f, a, J, P = cf_jamf(T)
        NUM["cfRes" + ("Fifty" if k == 0 else "TwoHundred")] = f"{1 / (P.shape[0] * 0.1e-3):.0f}"  # 1/T_obs (Hz)
        NUM["cfSteady" + ("Fifty" if k == 0 else "TwoHundred")] = f"{P.shape[0] * 0.1:.0f}"      # T_obs (ms)
        ma = a <= 500
        ax = fig.add_subplot(gs[0, k]); axs.append(ax)
        im = ax.pcolormesh(a[ma], (f - F_CF) / 1e3, 20 * np.log10(J[ma].T / J.max() + 1e-12), **kw)
        ax.set_xlabel(r"Modulation frequency $f_{\mathrm{mod}}$ (Hz)")
        if k == 0:
            ax.set_ylabel("Frequency $f - f_0$ (kHz)")
        else:
            ax.set_yticklabels([])
        ax.set_title(f"{'ab'[k]}) CF Call of {T * 1e3:.0f} ms", loc="left", fontsize=10)
        if k == 1:
            # the strongest wingbeat line against the zero-modulation column, and the line positions
            mod = (a > 0.5 * M.F_W)
            NUM["cfLineDb"] = f"{-20 * np.log10(J[mod].max() / J.max()):.0f}"
            for h in range(1, 11):
                ax.plot(h * M.F_W, 4.6, "v", color=MAGENTA, ms=4, clip_on=False, zorder=6)
    axs[0].annotate("static echoes\n(leaf, body)", (8, 0), (110, 3.0), color="white", fontsize=8,
                    arrowprops=dict(arrowstyle="-|>", color="white", lw=0.8))
    call = M.hfm_call()
    Tw = 1 / M.F_W
    for k, rate in enumerate([100.0, 10.0]):
        tp = np.arange(256) / rate
        f, P = fm_spectra(np.mod(tp, Tw), call)
        a, J = jamf(P, 1 / rate)
        ax = fig.add_subplot(gs[1, k]); axs.append(ax)
        im = ax.pcolormesh(a, f / 1e3, 20 * np.log10(J.T / J.max() + 1e-12), **kw)
        ax.set_xlim(0, rate / 2)
        ax.set_xlabel(r"Modulation frequency $f_{\mathrm{mod}}$ (Hz)")
        if k == 0:
            ax.set_ylabel("Frequency $f$ (kHz)")
        else:
            ax.set_yticklabels([])
        ax.set_title(f"{'cd'[k]}) FM, {rate:.0f} Calls per Second", loc="left", fontsize=10, pad=11)
        fa = [abs(h * M.F_W - round(h * M.F_W / rate) * rate) for h in range(1, 5)]
        for h, x in enumerate(fa, 1):
            ax.plot(x, FM_BAND[1] / 1e3 + 1.5, "v", color=MAGENTA, ms=4, clip_on=False, zorder=6)
            ax.text(x, FM_BAND[1] / 1e3 + 3.5, f"{h}", color=MAGENTA, fontsize=7.5, ha="center", va="bottom",
                    clip_on=False)
        key = "Hundred" if rate == 100 else "Ten"
        NUM["aliasH" + key] = ", ".join(f"{x:.0f}" for x in fa)
        NUM["modNyq" + key] = f"{rate / 2:g}"
    for ax in axs:
        ax.grid(True, color="white", alpha=0.35, lw=0.5); ax.set_axisbelow(False)
    cb = fig.colorbar(im, ax=axs, pad=0.01); cb.ax.set_title("dB", fontsize=8)
    fig.savefig(FIG / "jamf.pdf"); plt.close(fig)


def main():
    apply()
    FIG.mkdir(exist_ok=True)
    fig_geometry()
    fig_cf()
    compare_numbers()
    fig_fm()
    fig_fmstft()
    fig_jamf()
    import moth_frames
    moth_frames.main()
    NUM.update(fw=f"{M.F_W:.0f}", wingL=f"{M.L * 100:.0f}", betaAmp=f"{np.degrees(M.BETA0):.0f}",
               rangeInsect=f"{M.R0:.0f}", bodyDb=f"{20 * np.log10(M.BODY):.0f}")
    (FIG / "numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in NUM.items()) + "\n")
    print(NUM)


if __name__ == "__main__":
    main()
