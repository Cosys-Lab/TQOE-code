"""Figures and numbers for book note 6.1, "Anatomy of an Array Sonar". Writes figures/*.pdf and figures/numbers.tex.

Built up from simple to complex:
  1. the message figure (panel b, the block diagram of panel a is TikZ in main.tex): the time line of three eRTIS
     pings, pipelined, with the listening window, the transfer and the imaging on an embedded GPU,
  2. one emitter and one microphone: the highest ping rate against the maximum range (the speed of sound), and the
     ghost of a far wall that a too short ping period folds into the next ping (simulated, one channel, real call),
  3. many microphones and many directions: the bytes per ping along the chain, and the measured imaging time of the
     eRTIS on two embedded GPUs against the number of directions, next to the listening window,
  4. the family: uRTIS, eRTIS and HiRIS at the same scale, and the time per ping of every stage for each of them.

Sources of the numbers (see the README):
  - eRTIS firmware `Sensors/RTIS_FW/eRTIS_V3D` in `Work/Projects/2025 - RTIS Consolidation` (read only, commit 6d7896a):
    STM32F429 at 180 MHz, PDM clock 4.5 MHz from a timer (40 ticks), two DMA reads of a 16-bit GPIO port per clock
    (one per clock edge, two microphones per data line) and one DMA write of the 32-bit word to SDRAM, a 12-bit DAC at
    450 kHz with 1125 samples (2.5 ms), USB 2.0 high speed (ULPI PHY USB3300 in the BOM), 655,360 bytes per ping by
    default (163,840 bits per microphone).
  - HiRIS board BOM `BOM_MCUBoard_33Element.csv`: 33 STM32F429, 32 SDRAMs, 32 USB3300 PHYs.
  - Imaging times on a Jetson AGX Orin and a Jetson Nano (90 to 4000 directions): Laurijssen et al. 2026, Fig. 8, as
    quoted in `ProjectsAgents/2026 - Learned Compressive Beamforming` (papers/conf/main.tex).
  - Sensor constants and layouts: `rtis.py`, copied from book note 1.2.
Absorption after ISO 9613-1, copied from book note 2.1 (`02.1 - Sound in Air/code/make_figures.py`).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.signal import hilbert

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply  # noqa: E402,F401

import rtis  # noqa: E402

FIG = HERE / "figures"
C = rtis.C
FS = rtis.FS
T_CALL = rtis.CALL_T
INK = "#252D32"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
NUM = {}

# ------------------------------------------------------------------ the eRTIS as built (firmware, papers)
N_MIC = 32
F_PDM = rtis.F_PDM
BITS_PER_MIC = rtis.RECORD_BITS            # 163,840 bits per microphone (firmware default, Note 7)
BITS_LONG = 262_144                        # the longer record of the recording tool (58.3 ms)
F_CPU = 180e6                              # STM32F429 core and timer clock (firmware)
DAC_FS = 450e3                             # DAC rate (firmware)
DAC_N = 1125                               # DAC samples of the standard call (firmware)
DAC_BITS = 12
USB_HS = 480e6                             # USB 2.0 high speed, line rate (bit/s)
DECIM = rtis.DECIM
BYTES_FLOAT = 4

# Imaging time from the binary microphone data to the DAS image, Laurijssen et al. 2026 (Fig. 8)
M_MEAS = np.array([90, 1000, 3000, 4000])
T_ORIN = np.array([8.75, 32.3, 83.4, 115.0]) * 1e-3
T_NANO = np.array([89.6, 714.0, 1713.0, 2068.0]) * 1e-3


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


def thousands(x):
    return f"{x:,.0f}".replace(",", "{,}")


def legend_below(fig, handles, labels, ncol=4, y=-0.02):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **LEG)


# ------------------------------------------------------------------ medium (copied from book note 2.1)
def absorption_db_per_m(f, temperature_c=20.0, humidity_pct=50.0, pressure_kpa=101.325):
    """ISO 9613-1 pure-tone absorption A_air(f) in dB/m."""
    f = np.asarray(f, float)
    T, T0, T01 = temperature_c + 273.15, 293.15, 273.16
    pa = pressure_kpa / 101.325
    h = humidity_pct * 10 ** (-6.8346 * (T01 / T) ** 1.261 + 4.6151) / pa
    fro = pa * (24 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    frn = pa * (T / T0) ** -0.5 * (9 + 280 * h * np.exp(-4.170 * ((T / T0) ** (-1 / 3) - 1)))
    return 8.686 * f ** 2 * (1.84e-11 / pa * (T / T0) ** 0.5 + (T / T0) ** -2.5 * (
        0.01275 * np.exp(-2239.1 / T) / (fro + f ** 2 / fro) + 0.1068 * np.exp(-3352.0 / T) / (frn + f ** 2 / frn)))


# ------------------------------------------------------------------ the budget of one ping
def budget():
    """The numbers of one eRTIS ping, used in the text and in several figures."""
    t_rec = BITS_PER_MIC / F_PDM
    t_long = BITS_LONG / F_PDM
    r_rec = C * (t_rec - T_CALL) / 2
    r_long = C * (t_long - T_CALL) / 2
    raw_rate = N_MIC * F_PDM
    bytes_ping = N_MIC * BITS_PER_MIC / 8
    t_usb = bytes_ping * 8 / USB_HS
    ns = BITS_PER_MIC // DECIM
    dma_rate = 3 * F_PDM
    num("recMs", t_rec * 1e3, "{:.1f}")
    num("recLongMs", t_long * 1e3, "{:.1f}")
    num("rRec", r_rec, "{:.1f}")
    num("rLong", r_long, "{:.1f}")
    num("rawRate", raw_rate / 1e6)
    num("bytesPing", thousands(bytes_ping))
    num("kBPing", bytes_ping / 1e3)
    num("bitsMic", thousands(BITS_PER_MIC))
    num("bitsLong", thousands(BITS_LONG))
    num("usbMs", t_usb * 1e3, "{:.1f}")
    num("nS", thousands(ns))
    num("ticksPdm", F_CPU / F_PDM)
    num("dmaRate", dma_rate / 1e6, "{:.1f}")
    num("dmaCycles", F_CPU / dma_rate)
    num("pdmNs", 1e9 / F_PDM)
    num("dacMs", DAC_N / DAC_FS * 1e3, "{:.1f}")
    num("dacN", thousands(DAC_N))
    num("dacKHz", DAC_FS / 1e3)
    num("dacRate", DAC_FS * DAC_BITS / 1e6, "{:.1f}")
    num("cpuMHz", F_CPU / 1e6)
    num("fPdm", F_PDM / 1e6, "{:.1f}")
    num("fsKHz", FS / 1e3)
    num("decim", DECIM)
    # decimated data, float32
    dec_bytes = N_MIC * ns * BYTES_FLOAT
    num("decMB", dec_bytes / 1e6, "{:.1f}")
    num("decRate", N_MIC * FS * BYTES_FLOAT * 8 / 1e6)
    # delay-and-sum additions per ping (note 8.3: N_add = N M N_s)
    for m, name in [(90, "Ninety"), (181, "OneEightyOne"), (1000, "Thousand")]:
        num("das" + name, N_MIC * m * ns / 1e6, "{:.0f}")
    # beamformed data per ping
    num("bfMBTwoD", 181 * ns * BYTES_FLOAT / 1e6, "{:.0f}")
    num("bfMBThreeD", 1000 * ns * BYTES_FLOAT / 1e6, "{:.0f}")
    # the speed of sound
    for r, name in [(3.0, "Three"), (6.0, "Six"), (10.0, "Ten")]:
        num("rate" + name, 1 / (2 * r / C + T_CALL), "{:.0f}")
    num("rateRec", 1 / t_rec, "{:.1f}")
    num("rateLong", 1 / t_long, "{:.0f}")
    num("moveMm", 1.0 * t_rec * 1e3)        # robot at 1 m/s, mm per ping
    return dict(t_rec=t_rec, t_long=t_long, r_rec=r_rec, r_long=r_long, bytes_ping=bytes_ping, t_usb=t_usb, ns=ns)


def fit_times():
    """Linear fits t = t0 + a * M to the measured imaging times (Laurijssen et al. 2026)."""
    a_o, t0_o = np.polyfit(M_MEAS, T_ORIN, 1, w=1 / T_ORIN)      # relative errors: weight 1/t
    a_n, t0_n = np.polyfit(M_MEAS, T_NANO, 1, w=1 / T_NANO)
    return (t0_o, a_o), (t0_n, a_n)


# ------------------------------------------------------------------ figure 1b: the time line of three pings
def fig_timeline(b):
    (t0_o, a_o), _ = fit_times()
    t_proc = T_ORIN[1]                         # 1000 directions on the AGX Orin, measured
    t_rec, t_usb = b["t_rec"], b["t_usb"]
    period = max(t_rec, t_usb, t_proc)
    latency = t_rec + t_usb + t_proc
    num("orinThousand", t_proc * 1e3, "{:.1f}")
    num("orinNinety", T_ORIN[0] * 1e3, "{:.2f}")
    num("nanoThousand", T_NANO[1] * 1e3)
    num("nanoNinety", T_NANO[0] * 1e3, "{:.1f}")
    num("orinFourK", T_ORIN[3] * 1e3)
    num("nanoFourK", T_NANO[3], "{:.2f}")
    num("latencyMs", latency * 1e3)
    num("pipeRate", 1 / period, "{:.1f}")
    num("seqRate", 1 / latency, "{:.1f}")

    lanes = [("emit", GREY), ("listen", MAGENTA), ("transfer", TEAL), ("image", AMBER)]
    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    h = 0.62
    for p in range(3):
        s = p * period
        spans = [(s, T_CALL), (s, t_rec), (s + t_rec, t_usb), (s + t_rec + t_usb, t_proc)]
        for k, ((lab, col), (x0, w)) in enumerate(zip(lanes, spans)):
            y = len(lanes) - 1 - k
            ax.add_patch(Rectangle((x0 * 1e3, y - h / 2), w * 1e3, h, color=col, alpha=0.9, lw=0))
            if k == 1:
                ax.text((x0 + w / 2) * 1e3, y, f"ping {p + 1}", ha="center", va="center", color="white", fontsize=8)
    # latency of ping 1
    y_top = len(lanes) - 0.35
    ax.annotate("", xy=(latency * 1e3, y_top + 0.25), xytext=(0, y_top + 0.25),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8))
    ax.text(latency * 1e3 / 2, y_top + 0.38, f"latency of ping 1, {latency * 1e3:.0f} ms", ha="center", va="bottom",
            fontsize=8, color=INK)
    ax.annotate("", xy=(period * 1e3, -0.75), xytext=(0, -0.75), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8))
    ax.text(period * 1e3 / 2, -0.88, f"ping period {period * 1e3:.1f} ms", ha="center", va="top", fontsize=8,
            color=INK)
    ax.set_yticks(range(len(lanes)))
    ax.set_yticklabels([lab for lab, _ in lanes][::-1])
    ax.set_xlim(0, 3 * period * 1e3 + t_usb * 1e3 + t_proc * 1e3 + 2)
    ax.set_ylim(-1.35, len(lanes) + 0.15)
    ax.set_xlabel("Time $t$ (ms)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(FIG / "timeline.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ figure 2: the simplest sonar
def echo_mf(scene, t_p, n_win, noise=0.0, rng=None):
    """Matched-filter envelope of one ping window [0, t_p) that also holds the echoes of the previous ping.

    scene: list of (range in m, amplitude function of f, at 1 m reference). One channel, the eRTIS call.
    """
    n_tot = int(round(2 * t_p * FS)) + int(T_CALL * FS) + 64
    nfft = int(2 ** np.ceil(np.log2(n_tot + int(T_CALL * FS))))
    t = np.arange(nfft) / FS
    call = rtis.call(t)
    S_b = np.fft.rfft(call)
    f = np.fft.rfftfreq(nfft, 1 / FS)
    A = absorption_db_per_m(np.maximum(f, 1.0))
    rx = np.zeros(nfft // 2 + 1, complex)
    for emit in (0.0, t_p):                    # ping n-1 at 0, ping n at t_p
        for r, amp in scene:
            tau = emit + 2 * r / C
            rx += S_b * amp(f, r) * 10 ** (-A * 2 * r / 20) * np.exp(-2j * np.pi * f * tau)
    x = np.fft.irfft(rx, nfft)
    i0 = int(round(t_p * FS))
    win = x[i0:i0 + n_win].copy()
    if noise > 0:
        win += noise * rng.standard_normal(win.size)
    # matched filter on the window, analytic output
    nf = int(2 ** np.ceil(np.log2(n_win + call.size)))
    cb = rtis.call(np.arange(int(T_CALL * FS) + 1) / FS)
    W = np.fft.fft(win, nf) * np.conj(np.fft.fft(cb, nf))
    fr = np.fft.fftfreq(nf, 1 / FS)
    W[fr < 0] = 0
    env = np.abs(np.fft.ifft(2 * W))[:n_win]
    return env


def fig_cycle(b):
    fig = plt.figure(figsize=(7.0, 2.9))
    gs = fig.add_gridspec(1, 2, wspace=0.32)
    ax = fig.add_subplot(gs[0])
    gsb = gs[1].subgridspec(2, 1, hspace=0.15)
    axb = [fig.add_subplot(gsb[0])]
    axb.append(fig.add_subplot(gsb[1], sharex=axb[0]))
    # a) highest ping rate against maximum range
    r = np.linspace(0.3, 20, 400)
    ax.plot(r, 1 / (2 * r / C + T_CALL), color=MAGENTA, lw=1.6, label="speed of sound, $1/(2r_{\\max}/c + T)$")
    ax.plot(r, C / (2 * r), color=GREY, lw=1.0, ls="--", label="without the call, $c/(2r_{\\max})$")
    for t_rec, r_rec, lab in [(b["t_rec"], b["r_rec"], "a"), (b["t_long"], b["r_long"], "b")]:
        ax.plot(r_rec, 1 / t_rec, "o", color=INK, ms=4)
    ax.annotate(f"{b['t_rec'] * 1e3:.1f} ms record", (b["r_rec"], 1 / b["t_rec"]), xytext=(-6, 0),
                textcoords="offset points", fontsize=8, color=INK, ha="right", va="center")
    ax.annotate(f"{b['t_long'] * 1e3:.1f} ms record", (b["r_long"], 1 / b["t_long"]), xytext=(-6, 0),
                textcoords="offset points", fontsize=8, color=INK, ha="right", va="center")
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlim(0.3, 20)
    ax.set_ylim(5, 700)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax.set_yticks([5, 10, 20, 50, 100, 200, 500])
    ax.set_yticklabels(["5", "10", "20", "50", "100", "200", "500"])
    ax.set_xlabel("Maximum range $r_{\\max}$ (m)")
    ax.set_ylabel("Highest ping rate $1/T_p$ (Hz)")
    ax.set_title("a) Highest Ping Rate Against Range")
    ax.legend(loc="upper right", **LEG)

    # b) the ghost of a far wall, one row per ping period
    a_s = 0.05                                                  # sphere radius (m)
    r_s, r_w = 2.0, 6.0
    sphere = lambda f, r: a_s / (2 * r ** 2)                     # rigid sphere, geometric regime
    wall = lambda f, r: 1 / (2 * r)                              # specular wall, image source
    scene = [(r_s, sphere), (r_w, wall)]
    rng = np.random.default_rng(3)
    t_short = 25e-3
    t_long = 2 * 7.0 / C + T_CALL + 2e-3
    ref = None
    curves = []
    for t_p in (t_long, t_short):
        n_win = int(round(t_p * FS))
        env = echo_mf(scene, t_p, n_win, noise=2e-5, rng=np.random.default_rng(3))
        rr = np.arange(n_win) / FS * C / 2
        curves.append((rr, env))
    ref = curves[0][1][np.argmin(np.abs(curves[0][0] - r_s - 0.0))]
    ref = curves[0][1][(curves[0][0] > r_s - 0.05) & (curves[0][0] < r_s + 0.05)].max()
    from scipy.ndimage import gaussian_filter1d
    sig = 0.01 / (C / 2 / FS)                                  # display smoothing of 1 cm
    rr0s, e0s = curves[0]
    sref = np.sqrt(gaussian_filter1d(e0s ** 2, sig)[(rr0s > r_s - 0.05) & (rr0s < r_s + 0.05)].max())
    for ax, (rr, env), col, lab in zip(axb, curves, [MAGENTA, GREY],
                                       [f"$T_p$ = {t_long * 1e3:.0f} ms", f"$T_p$ = {t_short * 1e3:.0f} ms"]):
        lev = 10 * np.log10(gaussian_filter1d(env ** 2, sig) / sref ** 2 + 1e-12)
        ax.fill_between(rr, -45, lev, color=col, alpha=0.25, lw=0)
        ax.plot(rr, lev, color=col, lw=1.0)
        ax.text(0.42, 0.9, lab, transform=ax.transAxes, ha="center", va="top", fontsize=8, color=col)
        ax.set_ylim(-45, 25)
        ax.set_yticks([-40, -20, 0, 20])
        ax.set_ylabel("Level (dB)")
    r_u = C * t_short / 2
    r_ghost = r_w - r_u
    rr, env = curves[1]
    g = env[(rr > r_ghost - 0.05) & (rr < r_ghost + 0.05)].max()
    rr0, env0 = curves[0]
    w = env0[(rr0 > r_w - 0.05) & (rr0 < r_w + 0.05)].max()
    num("ghostDb", 20 * np.log10(g / ref), "{:.0f}")
    num("wallDb", 20 * np.log10(w / ref), "{:+.0f}")
    num("rGhost", r_ghost, "{:.2f}")
    num("rUnamb", r_u, "{:.2f}")
    num("tShort", t_short * 1e3)
    num("tLongP", t_long * 1e3)
    num("rateShort", 1 / t_short)
    num("sphereCm", a_s * 100)
    num("rSphere", r_s, "{:.0f}")
    num("rWall", r_w, "{:.0f}")
    a0, a1 = axb
    a0.annotate("sphere", (r_s, 0), xytext=(6, -4), textcoords="offset points", fontsize=8, color=INK)
    a0.annotate("wall", (r_w, 20 * np.log10(w / ref)), xytext=(-28, -10), textcoords="offset points", fontsize=8,
                color=INK)
    a1.annotate("sphere", (r_s, -8), xytext=(6, -4), textcoords="offset points", fontsize=8, color=INK)
    a1.annotate("ghost of the wall", (r_ghost, 20 * np.log10(g / ref) - 6), xytext=(2.7, 2), textcoords="data",
                fontsize=8, color=INK, ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color=INK, lw=0.6))
    a1.axvline(r_u, color=INK, lw=0.6, ls=":")
    a1.text(r_u + 0.1, -25, "end of the\nshort window", fontsize=7, color=INK, ha="left", va="center")
    a0.set_xlim(0.5, 7.2)
    plt.setp(a0.get_xticklabels(), visible=False)
    a1.set_xlabel("Range $r$ (m)")
    a0.set_title("b) Echoes for Two Ping Periods")
    fig.savefig(FIG / "cycle.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ figure 3: data and compute
def fig_budget(b):
    ns = b["ns"]
    n_range = int(round(b["r_rec"] / (C / (2 * (rtis.BAND[1] - rtis.BAND[0])) / 2)))   # half a range cell
    num("nRange", thousands(n_range))
    n_det = 100
    stages = ["raw bits", "decimated", "matched-filtered", "beamformed", "image", "detections"]
    sizes = {}
    for m in (181, 1000):
        sizes[m] = [b["bytes_ping"], N_MIC * ns * BYTES_FLOAT, N_MIC * ns * BYTES_FLOAT, m * ns * BYTES_FLOAT,
                    m * n_range * BYTES_FLOAT, n_det * 4 * BYTES_FLOAT]
    num("imgMBThreeD", sizes[1000][4] / 1e6, "{:.0f}")
    num("imgMBTwoD", sizes[181][4] / 1e6, "{:.1f}")
    num("detKB", sizes[1000][5] / 1e3, "{:.1f}")
    num("nDet", n_det)

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw=dict(wspace=0.35))
    ax = axs[0]
    (t0_o, a_o), (t0_n, a_n) = fit_times()
    m = np.linspace(10, 5000, 400)
    ax.plot(M_MEAS, T_ORIN * 1e3, "o", color=MAGENTA, ms=4, label="Jetson AGX Orin (measured)")
    ax.plot(m, (t0_o + a_o * m) * 1e3, color=MAGENTA, lw=1.0)
    ax.plot(M_MEAS, T_NANO * 1e3, "s", color=GREY, ms=4, label="Jetson Nano (measured)")
    ax.plot(m, (t0_n + a_n * m) * 1e3, color=GREY, lw=1.0)
    ax.axhline(b["t_rec"] * 1e3, color=INK, lw=0.8, ls="--")
    ax.text(12, b["t_rec"] * 1e3 * 0.68, f"listening window, {b['t_rec'] * 1e3:.1f} ms", fontsize=8, color=INK)
    m_max = (b["t_rec"] - t0_o) / a_o
    num("orinMaxDir", thousands(round(m_max, -1)))
    num("orinPerDir", a_o * 1e6, "{:.0f}")
    num("orinOffset", t0_o * 1e3, "{:.1f}")
    num("nanoPerDir", a_n * 1e6, "{:.0f}")
    num("nanoOffset", t0_n * 1e3, "{:.0f}")
    num("nanoRatio", a_n / a_o, "{:.0f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(10, 5000)
    ax.set_ylim(2, 5000)
    ax.set_xticks([10, 100, 1000])
    ax.set_xticklabels(["10", "100", "1000"])
    ax.set_yticks([10, 100, 1000])
    ax.set_yticklabels(["10", "100", "1000"])
    ax.set_xlabel("Number of directions $M$")
    ax.set_ylabel("Imaging time per ping (ms, log scale)")
    ax.set_title("a) Imaging Time Against Directions")
    ax.legend(loc="upper left", **LEG)
    fig_family(b, (t0_o, a_o), axs[1])
    fig.savefig(FIG / "budget.pdf")
    plt.close(fig)
    return (t0_o, a_o)


# ------------------------------------------------------------------ figure 4: the family
def fig_family(b, orin, ax):
    t0_o, a_o = orin
    sensors = [("$\mu$RTIS", rtis.urtis(), 1), ("eRTIS", rtis.ertis(), 1), ("HiRIS", rtis.hiris(), 32)]
    stages = [("listen", MAGENTA), ("transfer", TEAL), ("image", AMBER)]
    names = ["$\\mu$RTIS", "eRTIS", "HiRIS"]
    x = np.arange(3)
    w = 0.26
    est = {}
    for k, (name, p, links) in enumerate(sensors):
        n = p.shape[0]
        words = 32                                              # one 32-bit word per PDM clock per acquisition unit
        bytes_unit = words * BITS_PER_MIC / 8
        t_tx = bytes_unit * 8 / USB_HS                         # every acquisition unit has its own USB link
        t_img = t0_o + a_o * 1000 * n / N_MIC                   # DAS on one Orin, scaled with N
        est[name] = (t_tx, t_img)
        vals = [b["t_rec"], t_tx, t_img]
        for s, ((lab, col), v) in enumerate(zip(stages, vals)):
            ax.bar(k + (s - 1) * w, v * 1e3, width=w, color=col, label=lab if k == 0 else None)
    ax.set_yscale("log")
    ax.set_ylim(1, 3000)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_yticks([1, 10, 100, 1000])
    ax.set_yticklabels(["1", "10", "100", "1000"])
    ax.set_ylabel("Time per ping (ms, log scale)")
    ax.grid(axis="x", visible=False)
    ax.set_title("b) Time of One Ping for Three Sensors")
    ax.legend(loc="upper left", **LEG)
    num("hirisImgMs", est["HiRIS"][1] * 1e3, "{:.0f}")
    num("urtisImgMs", est["$\\mu$RTIS"][1] * 1e3, "{:.1f}")
    num("hirisRaw", 1024 * F_PDM / 1e9, "{:.1f}")
    num("hirisMBPing", 1024 * BITS_PER_MIC / 8 / 1e6, "{:.0f}")
    num("hirisOneLinkMs", 1024 * BITS_PER_MIC / USB_HS * 1e3)
    num("hirisDas", 1024 * 1000 * b["ns"] / 1e9, "{:.1f}")
    num("hirisRate", 1 / max(b["t_rec"], est["HiRIS"][1]), "{:.1f}")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    b = budget()
    fig_timeline(b)
    fig_cycle(b)
    fig_budget(b)
    with open(FIG / "numbers.tex", "w") as fh:
        fh.write("% generated by code/make_figures.py, do not edit\n")
        for k, v in NUM.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    for k, v in NUM.items():
        print(f"{k:16s} {v}")


if __name__ == "__main__":
    main()
