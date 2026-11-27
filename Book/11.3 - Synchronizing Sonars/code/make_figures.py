"""Figures for note 14, "Synchronizing Sonars". Writes into figures/ (and results/sync.json).

ghosts.pdf     two sonars side by side: ghost images of the other sonar's call, not synchronized and synchronized
waterfall.pdf  the range seen by sonar A at one azimuth over 40 pings, for four kinds of synchronization

budget.pdf     range error against timing error, with the orders of magnitude of NTP, PTP and one sample
mseq.pdf       an m-sequence: a stretch of chips, its periodic and one-shot autocorrelation
snr.pdf        delay error of cross-correlation + parabolic interpolation against SNR, for three sequence lengths
drift.pdf      clock drift: the offset grows along the record, and a two-point estimate recovers it
numbers.tex    the numbers quoted in main.tex

Simulation: a periodic m-sequence of N_c = 2^n - 1 chips (scipy max_len_seq), OVS samples per chip at FS, delayed by a
fractional number of samples (exact, in the frequency domain), plus white Gaussian noise. The delay is recovered with
a circular cross-correlation and a three-point parabolic fit around its maximum.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parents[1]                     # the topic folder (scripts live in code/)
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402

import ghosts as gh  # noqa: E402

FIG = HERE / "figures"
C = 343.0
FS = 450e3                       # Hz, the eRTIS sample rate after decimation
OVS = 4                          # samples per chip
INK = "#252D32"
RNG = np.random.default_rng(1)


def mseq(nbits):
    return signal.max_len_seq(nbits)[0].astype(float) * 2 - 1        # +-1 chips, length 2^nbits - 1


def waveform(nbits):
    return np.repeat(mseq(nbits), OVS)


def delay(x, d):
    """Circular fractional delay by d samples (exact for a periodic, band-limited view)."""
    X = np.fft.rfft(x)
    k = np.arange(len(X))
    return np.fft.irfft(X * np.exp(-2j * np.pi * k * d / len(x)), len(x))


def estimate(ref, rx):
    """Circular cross-correlation, then a parabola through the maximum and its neighbours. -> delay in samples."""
    r = np.fft.irfft(np.fft.rfft(rx) * np.conj(np.fft.rfft(ref)), len(ref))
    i = int(np.argmax(r))
    y0, y1, y2 = r[i - 1], r[i], r[(i + 1) % len(r)]
    frac = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    d = i + frac
    return d - len(ref) if d > len(ref) / 2 else d


def lfsr(n=3, taps=(3, 2), state=(1, 0, 0)):
    """Fibonacci LFSR: the new bit is the XOR of the tapped stages, the output is the last stage.
    -> list of (state, output bit) over one period."""
    st = list(state)
    rows = []
    for _ in range(2 ** n - 1):
        out = st[-1]
        fb = 0
        for t in taps:
            fb ^= st[t - 1]
        rows.append(("".join(map(str, st)), out))
        st = [fb] + st[:-1]
    return rows


def crb_samples(ref, snr_db):
    """Cramer-Rao bound on the delay (samples) for a known waveform in white noise:
    var >= sigma^2 / sum (dx/dn)^2, with the derivative of the band-limited (periodic) signal."""
    X = np.fft.fft(ref)
    k = np.fft.fftfreq(len(ref)) * len(ref)
    dx2 = np.sum((2 * np.pi * k / len(ref)) ** 2 * np.abs(X) ** 2) / len(ref)
    sigma2 = 10 ** (-np.asarray(snr_db) / 10)
    return np.sqrt(sigma2 / dx2)


def fig_budget():
    dt = np.logspace(-8, -2, 400)
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.loglog(dt * 1e6, C * dt * 1e3, color=TEAL, lw=2, label="Separate emitter and receiver: $c\\,\\Delta t$")
    ax.loglog(dt * 1e6, C * dt / 2 * 1e3, color=MAGENTA, lw=2, label="One sonar (echo): $c\\,\\Delta t / 2$")
    for lo, hi, lab, col in [(100, 1000, "NTP on a LAN", GREY), (0.01, 1, "PTP with hardware\ntime stamps", AMBER)]:
        ax.axvspan(lo, hi, color=col, alpha=0.2, lw=0)
        ax.text(np.sqrt(lo * hi), 3e3, lab, ha="center", va="top", fontsize=8, color=INK)
    ax.axvline(1e6 / FS, color=INK, lw=0.8, ls="--")
    ax.text(1e6 / FS * 1.15, 2e-3, "one sample\nat 450 kHz", fontsize=8, color=INK)
    ax.axvline(20, color=INK, lw=0.8, ls=":")
    ax.text(23, 2e-3, "one period\nat 50 kHz", fontsize=8, color=INK)
    ax.axhline(1, color=GREY, lw=0.8)
    ax.text(0.012, 1.3, "1 mm", fontsize=8, color=GREY)
    ax.set_xlim(0.01, 1e4); ax.set_ylim(1e-3, 5e3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=9.5, frameon=False)
    ax.set_xlabel(r"Timing error $\Delta t$ ($\mu$s)"); ax.set_ylabel("Range error (mm)")
    fig.savefig(FIG / "budget.pdf"); plt.close(fig)


def fig_mseq():
    s = mseq(7)                                                     # N = 127, readable
    N = len(s)
    rp = np.fft.irfft(np.fft.rfft(s) * np.conj(np.fft.rfft(s)), N)   # periodic
    ra = np.correlate(s, s, mode="full")                             # one shot
    fig = plt.figure(figsize=(7.2, 4.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.7, 1], hspace=0.5, wspace=0.28)
    ax = fig.add_subplot(gs[0, :])
    ax.step(np.arange(60), s[:60], where="post", color=MAGENTA, lw=1.4)
    ax.set_ylim(-1.5, 1.5); ax.set_yticks([-1, 1]); ax.set_xlabel("Chip"); ax.set_ylabel("Value")
    ax.set_title(f"a) The First 60 Chips of an m-Sequence of Length {N}", loc="left", fontsize=10)
    ax = fig.add_subplot(gs[1, 0])
    lag = np.arange(N) - N // 2
    ax.plot(lag, np.roll(rp, N // 2) / N, color=MAGENTA, lw=1.2)
    ax.set_ylim(-0.2, 1.1); ax.set_xlabel("Lag (chips)"); ax.set_ylabel("Correlation / $N_c$")
    ax.text(5, 0.5, f"peak $N_c$ = {N}\nall other lags: $-1$", fontsize=8, color=INK)
    ax.set_title("b) Repeated (Periodic) Sequence", loc="left", fontsize=10)
    ax = fig.add_subplot(gs[1, 1])
    lag = np.arange(len(ra)) - (N - 1)
    ax.plot(lag, ra / N, color=TEAL, lw=1.0)
    ax.axhline(np.sqrt(N) / N, color=GREY, lw=0.8, ls="--"); ax.axhline(-np.sqrt(N) / N, color=GREY, lw=0.8, ls="--")
    ax.set_ylim(-0.2, 1.1); ax.set_xlabel("Lag (chips)")
    ax.text(5, 0.5, r"sidelobes about $\pm\sqrt{N_c}$", fontsize=8, color=INK)
    ax.set_title("c) A Single Sequence (One Shot)", loc="left", fontsize=10)
    print_lines(fig).savefig(FIG / "mseq.pdf"); plt.close(fig)
    return dict(N=N, psl_one_shot_db=float(20 * np.log10(np.max(np.abs(ra[np.abs(lag) > 0])) / N)))


def fig_snr():
    snrs = np.arange(-35, 11, 2.5)
    res = {}
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    for nbits, col in [(11, MAGENTA), (9, TEAL), (7, GREY)]:
        ref = waveform(nbits)
        N = 2 ** nbits - 1
        rms = []
        for snr in snrs:
            err = []
            for _ in range(200):
                d = RNG.uniform(-50, 50)
                rx = delay(ref, d) + RNG.standard_normal(len(ref)) * 10 ** (-snr / 20)
                err.append(estimate(ref, rx) - d)
            err = np.array(err)
            err = np.minimum(np.abs(err), 1e3)                        # outliers (wrong peak) capped for plotting
            rms.append(np.sqrt(np.mean(err ** 2)))
        rms = np.array(rms)
        res[N] = dict(snr=snrs.tolist(), rms_samples=rms.tolist())
        ax.semilogy(snrs, rms / FS * 1e6, "o-", color=col, ms=3, lw=1.4, label=f"$N_c$ = {N} chips")
        ax.semilogy(snrs, crb_samples(ref, snrs) / FS * 1e6, color=col, lw=0.9, ls="--")
        res[N]["crb_samples"] = crb_samples(ref, snrs).tolist()
    ax.axhline(1 / FS * 1e6, color=INK, lw=0.8, ls="--")
    ax.text(10, 1 / FS * 1e6 * 1.25, "one sample (2.2 $\\mu$s)", fontsize=8, color=INK, ha="right", va="bottom")
    ax.set_xlabel("Signal-to-noise ratio per sample (dB)"); ax.set_ylabel(r"rms delay error ($\mu$s)")
    ax.legend(loc="upper right", frameon=False)
    ax.text(-34, 2e-3, "dashed: Cramer-Rao bound", fontsize=8, color=INK)
    ax.set_ylim(1e-3, 3e3)
    print_lines(fig).savefig(FIG / "snr.pdf"); plt.close(fig)
    return res


def fig_drift():
    """Two clocks: the receiver's clock runs (1 + eps) fast. The offset grows linearly along a long record.
    One correlation over the whole record smears, two short correlations at the start and the end give the drift."""
    eps = 20e-6
    T = 2.0                                                            # s of continuous code
    t = np.linspace(0, T, 400)
    offset = 3.7e-6 + eps * t                                         # s
    # two-point estimate with the simulator: blocks at the start and the end of the record, SNR -10 dB
    ref = waveform(11)
    L = len(ref) / FS
    est = []
    for tb in (0.0, T - L):
        d_true = (3.7e-6 + eps * tb) * FS
        rx = delay(ref, d_true) + RNG.standard_normal(len(ref)) * 10 ** (10 / 20)
        est.append((tb, estimate(ref, rx) / FS))
    eps_hat = (est[1][1] - est[0][1]) / (est[1][0] - est[0][0])
    sd = []
    for _ in range(200):                                              # spread of the two-point drift estimate
        e2 = []
        for tb in (0.0, T - L):
            d_true = (3.7e-6 + eps * tb) * FS
            rx = delay(ref, d_true) + RNG.standard_normal(len(ref)) * 10 ** (10 / 20)
            e2.append(estimate(ref, rx) / FS)
        sd.append((e2[1] - e2[0]) / (T - L))
    eps_sd = float(np.std(sd))
    return dict(eps_ppm=eps * 1e6, eps_hat_ppm=eps_hat * 1e6, eps_sd_ppm=eps_sd * 1e6)


# ------------------------------------------------------------------ ghost images of a second sonar (see ghosts.py)
def triad(ax, x0, y0, L=0.22, lw=1.6, cx=MAGENTA, cy=TEAL):
    """A sonar in a top view (x up the page, y to the left, plotted as -y): dot, x (magenta) and y (teal)."""
    ax.annotate("", xy=(-y0, x0 + L), xytext=(-y0, x0), arrowprops=dict(arrowstyle="-|>", color=cx, lw=lw))
    ax.annotate("", xy=(-y0 - L, x0), xytext=(-y0, x0), arrowprops=dict(arrowstyle="-|>", color=cy, lw=lw))
    ax.plot(-y0, x0, "o", color=INK, ms=4, zorder=8)


def fan(ax, img, ra, az, vmin=-20):
    """A range-azimuth image of sonar A drawn in a top view, x up and y to the left."""
    R, T = np.meshgrid(ra, np.radians(az), indexing="ij")
    X, Y = R * np.cos(T) + gh.A_POS[0], R * np.sin(T) + gh.A_POS[1]
    im = ax.pcolormesh(-Y, X, 10 * np.log10(np.maximum(img / img.max(), 1e-6)), cmap=CMAP, vmin=vmin, vmax=0,
                       shading="auto", rasterized=True)
    ax.set_aspect("equal"); ax.set_xlim(-2.2, 2.2); ax.set_ylim(-0.2, gh.R_MAX); ax.grid(False)
    ax.set_xticks([-2, 0, 2]); ax.set_xticklabels(["2", "0", "$-2$"])
    return im


def fig_ghosts(psf):
    """Rows: not synchronized (a random emission offset per ping), synchronized (a fixed offset of 8 ms). Columns:
    three successive pings. Circles: the true reflectors. Squares: where the ghosts of sonar B's call appear."""
    ra = np.linspace(0.05, gh.R_MAX, 500)
    az = np.linspace(-90, 90, 721)
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.4), gridspec_kw=dict(wspace=0.08, hspace=0.25))
    rand = gh.offsets("random", 3, np.random.default_rng(4))
    for row, (deltas, name) in enumerate(((rand, "Not Synchronized"), (np.full(3, SYNC_OFFSET), "Synchronized"))):
        for col in range(3):
            ax = axs[row, col]
            im = fan(ax, gh.image(psf, deltas[col], ra, az), ra, az)
            for P in gh.REFL:
                ax.plot(-P[1], P[0], "o", mfc="none", mec="w", ms=8, mew=0.8)
            for r, th, lab in gh.echoes(deltas[col]):
                if lab == "ghost" and 0 < r < gh.R_MAX:
                    t = np.radians(th)
                    # white dashed squares next to the white circles (Fable review, Part 4: no red)
                    ax.scatter([-(r * np.sin(t) + gh.A_POS[1])], [r * np.cos(t) + gh.A_POS[0]], s=80, marker="s",
                               facecolors="none", edgecolors="w", linewidths=1.0, linestyles="--", zorder=5)
            triad(ax, *gh.A_POS)
            triad(ax, *gh.B_POS, cx=GREY, cy=GREY)
            ax.set_title(f"{'ab'[row]}{col + 1}) {name}, Ping {col + 1}", fontsize=9)
            if col:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel("$x$ (m)")
            if row:
                ax.set_xlabel("$y$ (m)")
    fig.canvas.draw()                                                 # equal aspect: place the color bar on the drawn panels
    p0, p1 = axs[0, 2].get_position(), axs[1, 2].get_position()
    cax = fig.add_axes([p0.x1 + 0.015, p1.y0, 0.018, p0.y1 - p1.y0])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.set_title("dB", fontsize=8); cb.set_ticks([-20, -15, -10, -5, 0])
    fig.savefig(FIG / "ghosts.pdf"); plt.close(fig)
    return rand


def fig_waterfall(psf):
    """The range profile of sonar A at the azimuth of the first reflector, over 40 pings, for four kinds of
    synchronization of sonar B's emission."""
    n = 40
    ra = np.linspace(0.05, gh.R_MAX, 800)
    P = gh.REFL[0]
    th = np.degrees(np.arctan2(P[1] - gh.A_POS[1], P[0] - gh.A_POS[0]))
    kinds = (("random", "a) Not Synchronized"), ("rate", "b) Free-Running Clocks"),
             ("ntp", "c) NTP, 0.5 ms rms"), ("sync", "d) Synchronized, 1 $\\mu$s"))
    rng = np.random.default_rng(5)
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 3.0), sharey=True, gridspec_kw=dict(wspace=0.1))
    out = {}
    for ax, (kind, title) in zip(axs, kinds):
        d = gh.offsets(kind, n, rng)
        out[kind] = d
        W = np.stack([gh.image(psf, dk, ra, np.array([th]))[:, 0] for dk in d], 1)
        im = ax.pcolormesh(np.arange(1, n + 1), ra, 10 * np.log10(np.maximum(W / W.max(), 1e-6)), cmap=CMAP,
                           vmin=-20, vmax=0, shading="auto", rasterized=True)
        ax.set_title(title, fontsize=9); ax.set_xlabel("Ping"); ax.grid(False)
    axs[0].set_ylabel("Range seen by sonar A (m)")
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02)
    cb.ax.set_title("dB", fontsize=8); cb.set_ticks([-20, -15, -10, -5, 0])
    fig.savefig(FIG / "waterfall.pdf"); plt.close(fig)
    return out, th


SYNC_OFFSET = 0.008          # s, the fixed emission offset of sonar B in the synchronized case


def main():
    apply()
    FIG.mkdir(exist_ok=True); (HERE / "results").mkdir(exist_ok=True)
    psf = gh.PSF(gh.ertis_py(HERE / "data" / "mic_coordinates.mat"))
    fig_ghosts(psf)
    wf, th_wf = fig_waterfall(psf)
    m = fig_mseq()
    s = fig_snr()
    dr = fig_drift()
    rec = 10.0 * 2 / C                                                # a 10 m record, two-way
    j = dict(mseq=m, snr=s, drift=dr, record_s=rec)
    (HERE / "results" / "sync.json").write_text(json.dumps(j, indent=1))

    def thr(N, target=1.0):
        """Lowest SNR at which the rms error is below `target` samples."""
        r = s[N]
        for snr, e in zip(r["snr"], r["rms_samples"]):
            if e < target:
                return snr
        return float("nan")
    L = []
    cmd = lambda n, v: L.append("\\newcommand{\\" + n + "}{" + v + "}")
    # ghost images
    cmd("sonarGap", f"{gh.S * 100:.0f}")
    cmd("syncOffsetMs", f"{SYNC_OFFSET * 1e3:.0f}")
    cmd("syncShift", f"{C * SYNC_OFFSET / 2:.2f}")
    cmd("rangePerMs", f"{C * 1e-3 / 2 * 100:.0f}")
    cmd("ntpRangeCm", f"{C * 0.5e-3 / 2 * 100:.1f}")
    cmd("syncRangeMm", f"{C * 1e-6 / 2 * 1e3:.2f}")
    cmd("rateSlideCm", f"{C * 0.4e-3 / 2 * 100:.1f}")
    cmd("thWaterfall", f"{th_wf:.0f}")
    P1 = gh.REFL[0]
    dA, dB = np.linalg.norm(P1 - gh.A_POS), np.linalg.norm(P1 - gh.B_POS)
    cmd("rOneTrue", f"{dA:.2f}"); cmd("rOneBistatic", f"{(dA + dB) / 2:.2f}")
    cmd("rOneGhostSync", f"{(dA + dB) / 2 + C * SYNC_OFFSET / 2:.2f}")
    cmd("mmMono", f"{2e-3 / C * 1e6:.1f}")
    cmd("mmBi", f"{1e-3 / C * 1e6:.1f}")
    cmd("recordMs", f"{rec * 1e3:.0f}")
    cmd("driftRecordUs", f"{20e-6 * rec * 1e6:.1f}")
    cmd("pslOneShot", f"{m['psl_one_shot_db']:.0f}")
    cmd("gainShort", f"{10 * np.log10(127):.0f}")
    cmd("gainLong", f"{10 * np.log10(2047):.0f}")
    cmd("thrShort", f"{thr(127):.0f}")
    cmd("thrLong", f"{thr(2047):.0f}")
    e_long = dict(zip(s[2047]["snr"], s[2047]["rms_samples"]))
    cmd("errLongZero", f"{e_long[0.0] / FS * 1e9:.0f}")
    cmd("epsHat", f"{dr['eps_hat_ppm']:.2f}")
    cmd("epsSd", f"{dr['eps_sd_ppm']:.3f}")
    crb0 = dict(zip(s[2047]["snr"], s[2047]["crb_samples"]))[0.0]
    cmd("crbLongZero", f"{crb0 / FS * 1e9:.0f}")
    crbm = dict(zip(s[2047]["snr"], s[2047]["crb_samples"]))[-20.0]
    rmsm = dict(zip(s[2047]["snr"], s[2047]["rms_samples"]))[-20.0]
    cmd("crbLongMinus", f"{crbm / FS * 1e9:.0f}")
    cmd("rmsLongMinus", f"{rmsm / FS * 1e9:.0f}")
    rows = lfsr()
    seq = "".join(str(o) for _, o in rows)
    cmd("lfsrSeq", seq)
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")
    print(json.dumps({k: v for k, v in j.items() if k != "snr"}, indent=1))
    for N in s:
        print(N, "threshold (1 sample):", thr(N), "dB")


if __name__ == "__main__":
    main()
