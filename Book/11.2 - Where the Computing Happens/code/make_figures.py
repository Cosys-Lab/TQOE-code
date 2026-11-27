"""Figures and numbers for book note 6.2, "Where the Computing Happens: Microcontrollers, FPGAs and GPUs".
Writes figures/*.pdf and figures/numbers.tex.

Nothing here is a new measurement. The note counts operations and bytes, and compares them with what each chip offers.
Sources of the numbers:
  - eRTIS acquisition: the firmware eRTIS_V3D (STM32F429 at 180 MHz, TIM8 period 40 cycles = 4.5 MHz PDM clock, two
    DMA reads of a 16-bit GPIO port per clock period, one DMA write of the 32-bit word to SDRAM, 655,360 bytes per
    measurement by default, a DAC call of 1125 samples at 450 kHz) in
    Work/Projects/2025 - RTIS Consolidation/Sensors/RTIS_FW/eRTIS_V3D (read only, commit 6d7896a).
  - decimator operation counts: Note 3, Table 1 (CIC, CIC + 31-tap FIR, 512-tap FIR, Butterworth).
  - GPU specifications and measured processing times: Jansen et al., "In-air imaging sonar sensor network with real-time
    processing using GPUs", 3PGCIC 2019 (Springer 2020), Tables 1 and 2. The memory bus widths (128, 128, 352 bit)
    are the vendor values for the Jetson TX2, GTX 1050 and GTX 1080 Ti.
  - pipeline and data sizes: Note 7 (N_s = 16,384 samples at 450 kHz, 0.5 to 5 m in 2 cm cells) and 8.3 (100
    directions cover the hemisphere at the eRTIS resolution).
Operation counts are idealized (one real addition or multiplication = one operation, a complex addition = 2, FFT of
length n = 5 n log2 n for complex input, half that for real input).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
INK = "#252D32"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
NUM = {}

# Substrate colors, the same in every figure of this note.
C_MCU, C_FPGA, C_GPU, C_CPU = TEAL, AMBER, MAGENTA, GREY


def num(name, value, fmt="{:.0f}"):
    s = fmt.format(value) if not isinstance(value, str) else value
    NUM[name] = s.replace("-", "$-$", 1) if s.startswith("-") else s


def thousands(x):
    return f"{x:,.0f}".replace(",", "{,}")


# ------------------------------------------------------------------ the eRTIS
N = 32                  # microphones
F_PDM = 4.5e6           # PDM clock (Hz)
FS = 450e3              # sample rate after decimation (Hz)
R = 10                  # decimation factor
N_PDM = 163_840         # PDM samples per microphone in one measurement (655,360 bytes / 4 bytes per clock)
NS = N_PDM // R         # samples per microphone at 450 kHz
F_CLK = 180e6           # STM32F429 core clock (Hz)
NB = 1125               # call length in samples (2.5 ms at 450 kHz, NUM_DAC_SAMPLES_STD in the firmware)
F_PING = 10.0           # ping rate of the example (Hz)
C = 343.0
M_SMALL, M_FAN, M_LARGE = 100, 181, 3000   # directions: hemisphere at eRTIS resolution (8.3), fan (Note 7), Jansen
F_FPGA = 200e6          # fabric clock of the FPGA example (Note 3)
N_CELLS = int(round((5.0 - 0.5) / 0.02))   # range cells of 2 cm from 0.5 to 5 m (Note 7)

# decimators: operations per output sample and per microphone (Note 3, Table 1)
DECIM = {
    "CIC, $Q = 5$": 55,
    "CIC + 31-tap FIR": 55 + 16,
    "FIR 512, 8-bit tables": 2 * 64,
    "Butterworth, 6th order": 150,
    "FIR, 512 taps": 512,
}

# GPUs of Jansen et al. (Table 1) and the processing times of their Table 2 (ms, for 90 / 1850 / 3000 directions)
GPUS = {
    "Jetson TX2": dict(cores=256, clk=1301e6, mem=1600e6, bus=128, power=15, t=[68.40, 585.24, 911.47]),
    "GTX 1050": dict(cores=640, clk=1190e6, mem=3504e6, bus=128, power=50, t=[23.03, 202.37, 323.83]),
    "GTX 1080 Ti": dict(cores=3584, clk=1582e6, mem=5505e6, bus=352, power=250, t=[5.93, 51.58, 77.02]),
}
CPUS = {
    "i7-7567U": [132.53, 976.33, 1541.41],
    "i7-7700HQ": [187.85, 1410.85, 2080.59],
    "i9-7960X": [167.13, 1087.04, 1653.45],
}
M_JANSEN = np.array([90, 1850, 3000])
for g in GPUS.values():
    g["peak"] = g["cores"] * 2 * g["clk"]          # FP32 FLOP/s, one fused multiply-add per core per cycle
    g["bw"] = g["mem"] * 2 * g["bus"] / 8          # bytes/s, double data rate


def fft_ops(n, real=False):
    return (2.5 if real else 5.0) * n * np.log2(n)


def pipeline(M):
    """Operations per ping for each stage of the eRTIS pipeline, for M look directions."""
    nfft = int(2 ** np.ceil(np.log2(NS + NB - 1)))
    mf_one = fft_ops(nfft, real=True) + 3 * nfft + fft_ops(nfft)     # forward, multiply, inverse (analytic output)
    return {
        "capture": 3 * N_PDM,                              # DMA transfers, not operations of the core
        "decim_cic": DECIM["CIC + 31-tap FIR"] * NS * N,
        "decim_fir": DECIM["FIR, 512 taps"] * NS * N,
        "mf": N * mf_one,
        "das": 2 * N * M * NS,                             # complex additions on the analytic signal
        "env": 21 * M * NS,                                # magnitude (3) + forward-backward 2nd-order low-pass (18)
        "nfft": nfft,
    }


def data_sizes(M):
    """Bytes per ping after each stage."""
    return {
        "raw bits": N * N_PDM / 8,
        "decimated": N * NS * 4,
        "matched-filtered": N * NS * 8,
        "beamformed": M * NS * 8,
        "envelope": M * NS / 10 * 4,
        "energyscape": M * N_CELLS * 4,
    }


def numbers():
    num("nMics", N)
    num("fPdm", F_PDM / 1e6, "{:.1f}")
    num("fClk", F_CLK / 1e6)
    num("fPing", F_PING)
    num("nPdm", thousands(N_PDM))
    num("nS", thousands(NS))
    num("nB", thousands(NB))
    num("tRec", N_PDM / F_PDM * 1e3, "{:.1f}")
    # maximum range with the whole echo inside the window, r_max = c * (T_rec - T) / 2 (6.1)
    num("rangeRec", C * (N_PDM / F_PDM - NB / 450e3) / 2, "{:.1f}")
    num("bytesPing", thousands(N * N_PDM / 8))
    num("rawRate", N * F_PDM / 1e6)
    num("rawMBs", N * F_PDM / 8 / 1e6)
    num("hirisRate", 1024 * F_PDM / 1e9, "{:.1f}")
    num("usbMs", N * N_PDM / 480e6 * 1e3, "{:.0f}")
    num("cyclesPerClock", F_CLK / F_PDM)
    num("cyclesPerBit", F_CLK / (N * F_PDM), "{:.2f}")
    num("dmaRate", 3 * F_PDM / 1e6, "{:.1f}")
    num("pingBudget", 1e3 / F_PING)
    # decimation on a microcontroller
    for key, name in [("CIC, $Q = 5$", "Cic"), ("CIC + 31-tap FIR", "CicFir"), ("FIR 512, 8-bit tables", "Lut"),
                      ("FIR, 512 taps", "Fir")]:
        per_bit = DECIM[key] / R
        num("opsBit" + name, per_bit, "{:.1f}")
        num("nMax" + name, F_CLK / (F_PDM * per_bit), "{:.1f}")
    num("decimRateCicFir", DECIM["CIC + 31-tap FIR"] * N * FS / 1e9, "{:.1f}")
    num("decimRateFir", DECIM["FIR, 512 taps"] * N * FS / 1e9, "{:.1f}")
    num("decimRateCic", DECIM["CIC, $Q = 5$"] * N * FS / 1e9, "{:.1f}")
    num("decimRateLut", DECIM["FIR 512, 8-bit tables"] * N * FS / 1e9, "{:.1f}")
    num("mcuGops", F_CLK / 1e9, "{:.2f}")
    num("decimMBs", N * FS * 2 / 1e6, "{:.1f}")
    num("pdmPeriodNs", 1e9 / F_PDM)
    num("fpgaCyclesBit", F_FPGA / F_PDM)
    # FPGA resources of a 5th-order CIC for 32 channels
    width = int(np.ceil(1 + 5 * np.log2(R)))
    num("cicWidth", width)
    num("cicIntBits", thousands(N * 5 * width))
    num("combRate", N * 5 * FS / 1e6)
    num("firMults", np.ceil(N * FS * 16 / F_FPGA))
    num("firMultRate", N * FS * 16 / 1e6, "{:.0f}")
    # pipeline per ping
    pS, pL = pipeline(M_SMALL), pipeline(M_LARGE)
    num("nFft", thousands(pL["nfft"]))
    num("mSmall", M_SMALL)
    num("mFan", M_FAN)
    num("mLarge", thousands(M_LARGE))
    num("opsDecimCic", pL["decim_cic"] / 1e6)
    num("opsDecimFir", pL["decim_fir"] / 1e6)
    num("opsMf", pL["mf"] / 1e6)
    num("opsMfTime", thousands(2 * N * NS * NB / 1e6))
    num("opsDasSmall", pS["das"] / 1e6)
    num("opsDasLarge", pL["das"] / 1e9, "{:.1f}")
    num("opsEnvSmall", pS["env"] / 1e6)
    num("opsEnvLarge", pL["env"] / 1e9, "{:.1f}")
    num("rateDasLarge", pL["das"] * F_PING / 1e9)
    num("rateTotalLarge", (pL["decim_fir"] + pL["mf"] + pL["das"] + pL["env"]) * F_PING / 1e9)
    # narrowband and frequency-domain beamforming (sections 3 and 4)
    n_ula, m_ula = 8, 90
    num("nUla", n_ula)
    num("mUla", m_ula)
    num("opsUla", n_ula * m_ula * 8)                                   # complex multiply-add = 8 real operations
    bins = int(np.ceil(60e3 / (FS / pL["nfft"])))                     # bins from 20 to 80 kHz
    num("nBins", thousands(bins))
    num("opsFreqLarge", N * M_LARGE * bins * 8 / 1e9, "{:.1f}")
    # data per ping
    dS, dL = data_sizes(M_SMALL), data_sizes(M_LARGE)
    num("bytesDecim", dL["decimated"] / 1e6, "{:.1f}")
    num("bytesMf", dL["matched-filtered"] / 1e6, "{:.1f}")
    num("bytesBfSmall", dS["beamformed"] / 1e6, "{:.0f}")
    num("bytesBfLarge", dL["beamformed"] / 1e6, "{:.0f}")
    num("bytesEnvLarge", dL["envelope"] / 1e6, "{:.0f}")
    num("bytesEsLarge", dL["energyscape"] / 1e6, "{:.1f}")
    num("nCells", N_CELLS)
    # roofline of the Jetson TX2 for delay-and-sum with 3000 directions
    tx = GPUS["Jetson TX2"]
    num("txPeak", tx["peak"] / 1e9)
    num("txBw", tx["bw"] / 1e9, "{:.1f}")
    num("txRidge", tx["peak"] / tx["bw"], "{:.0f}")
    intensity = 2 / 8                                                  # 2 flops per complex sample of 8 bytes
    num("dasIntensity", intensity, "{:.2f}")
    num("txDasRate", intensity * tx["bw"] / 1e9, "{:.1f}")
    num("peakFraction", 100 * intensity * tx["bw"] / tx["peak"], "{:.0f}")
    t_compute = pL["das"] / tx["peak"]
    naive = N * M_LARGE * NS * 8 + dL["beamformed"]                    # every input read per direction, output written
    cached = N * NS * 8 + dL["beamformed"]                             # input read once, output written
    fused = N * NS * 8 + dL["envelope"]                                # beamforming, envelope and subsampling fused
    num("tCompute", t_compute * 1e3, "{:.1f}")
    num("bytesNaive", naive / 1e9, "{:.1f}")
    num("tNaive", naive / tx["bw"] * 1e3)
    num("tCached", cached / tx["bw"] * 1e3, "{:.1f}")
    num("tFused", fused / tx["bw"] * 1e3, "{:.1f}")
    num("bytesCached", cached / 1e6)
    num("bytesFused", fused / 1e6)
    # Jansen et al.: ratios between the GPUs
    ref = GPUS["GTX 1080 Ti"]
    for name, key in [("Jetson TX2", "Tx"), ("GTX 1050", "Gtx")]:
        g = GPUS[name]
        num("peak" + key, g["peak"] / 1e9)
        num("bw" + key, g["bw"] / 1e9, "{:.0f}" if g["bw"] > 1e11 else "{:.1f}")
        num("ratioMeas" + key, g["t"][2] / ref["t"][2], "{:.1f}")
        num("ratioPeak" + key, ref["peak"] / g["peak"], "{:.1f}")
        num("ratioBw" + key, ref["bw"] / g["bw"], "{:.1f}")
        num("energy" + key, g["power"] * g["t"][2] / 1e3, "{:.0f}")
    num("peakTi", ref["peak"] / 1e12, "{:.1f}")
    num("bwTi", ref["bw"] / 1e9)
    num("energyTi", ref["power"] * ref["t"][2] / 1e3, "{:.0f}")
    num("tTxLarge", GPUS["Jetson TX2"]["t"][2])
    num("tTiLarge", ref["t"][2], "{:.0f}")
    num("tCpuLarge", CPUS["i7-7567U"][2])


# ------------------------------------------------------------------ figure 1: the message
def fig_message():
    pS, pL = pipeline(M_SMALL), pipeline(M_LARGE)
    stages = [
        ("capture (DMA transfers)", pL["capture"], None, C_MCU),
        ("decimation, CIC + FIR", pL["decim_cic"], None, C_FPGA),
        ("decimation, 512-tap FIR", pL["decim_fir"], None, C_GPU),
        ("matched filter (FFT)", pL["mf"], None, C_GPU),
        ("delay-and-sum", pS["das"], pL["das"], C_GPU),
        ("envelope", pS["env"], pL["env"], C_GPU),
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.14))
    y = np.arange(len(stages))[::-1]
    for yi, (lab, v1, v2, col) in zip(y, stages):
        r1 = v1 * F_PING
        a.barh(yi, r1, color=col, height=0.6, zorder=3)
        if v2 is not None:
            a.barh(yi, v2 * F_PING, color=col, height=0.6, alpha=0.35, zorder=2)
            a.text(v2 * F_PING * 1.25, yi, f"{M_LARGE} dir.", va="center", fontsize=7.5, color=INK)
            a.text(r1 * 0.8, yi, f"{M_SMALL} dir.", va="center", ha="right", fontsize=7.5, color="white", zorder=4)
    a.set_yticks(y)
    a.set_yticklabels([s[0] for s in stages], fontsize=9)
    a.set_xscale("log")
    a.set_xlim(1e6, 4e12)
    a.set_xticks([1e6, 1e8, 1e10, 1e12])
    tx = GPUS["Jetson TX2"]
    # numbered lines, explained in the caption (Fable review, Part 4: the labels collided)
    for xv, lab, ls in [(F_CLK, "1", ":"), (tx["bw"] * 0.25, "2", "-."), (tx["peak"], "3", "--")]:
        a.axvline(xv, color=INK, lw=0.9, ls=ls, zorder=4)
        a.text(xv * 1.25, len(stages) - 0.2, lab, fontsize=8, color=INK, va="center", ha="left",
               bbox=dict(fc="white", ec="none", pad=0.5), zorder=5)
    a.set_ylim(-0.6, len(stages) + 0.55)
    a.set_xlabel("Operations per second at 10 pings/s")
    a.set_title("a) Operations of Each Stage")
    a.grid(axis="y", visible=False)

    dS, dL = data_sizes(M_SMALL), data_sizes(M_LARGE)
    keys = list(dL.keys())
    yb = np.arange(len(keys))[::-1]
    a_vals = [dS[k] for k in keys]
    l_vals = [dL[k] for k in keys]
    b.barh(yb, l_vals, color=GREY, height=0.6, alpha=0.45, label=f"{M_LARGE} directions")
    b.barh(yb, a_vals, color=GREY, height=0.6, label=f"{M_SMALL} directions")
    b.set_yticks(yb)
    b.set_yticklabels(keys, fontsize=9)
    b.yaxis.tick_right()
    b.set_xscale("log")
    b.set_xlim(3e4, 2e9)
    b.set_ylim(-0.6, len(keys) + 0.55)
    b.set_xlabel("Bytes per ping")
    b.set_title("b) Data After Each Stage")
    b.grid(axis="y", visible=False)
    b.spines["right"].set_visible(True)
    b.spines["left"].set_visible(False)
    h = [Patch(color=C_MCU, label="microcontroller"), Patch(color=C_FPGA, label="FPGA"),
         Patch(color=C_GPU, label="GPU")] + b.get_legend_handles_labels()[0]
    fig.legend(h[:3], ["microcontroller", "FPGA", "GPU"],
               loc="lower center", bbox_to_anchor=(0.5, -0.15), ncol=3, **LEG)
    print_lines(fig).savefig(FIG / "message.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ figure 2: the cycle budget of a microcontroller
def fig_budget():
    n = np.logspace(0, np.log2(64), 200, base=2)
    fig, a = plt.subplots(figsize=(5.6, 3.4))
    a.plot(n, F_CLK / (F_PDM * n), color=C_MCU, lw=2, label="microcontroller, 180 MHz, all cycles")
    a.plot(n, np.full_like(n, F_FPGA / F_PDM), color=C_FPGA, lw=2, label="FPGA, 200 MHz, one CIC per microphone")
    styles = {"CIC, $Q = 5$": ":", "CIC + 31-tap FIR": "--", "FIR 512, 8-bit tables": "-.", "FIR, 512 taps": (0, (6, 2, 1, 2, 1, 2))}
    for key, ls in styles.items():
        v = DECIM[key] / R
        a.axhline(v, color=INK, lw=0.9, ls=ls)
        below = key.startswith("CIC, ")
        a.text(62, v * (0.88 if below else 1.1), f"{key}: {v:.1f} operations per bit", fontsize=7.5, color=INK,
               va="top" if below else "bottom", ha="right")
    a.plot([N], [F_CLK / (F_PDM * N)], "o", color=C_MCU, ms=7, zorder=5)
    a.annotate(f"eRTIS, $N = {N}$:\n{F_CLK / (F_PDM * N):.2f} cycles per bit", (N, F_CLK / (F_PDM * N)),
               (12, 0.25), fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))
    a.set_xscale("log", base=2)
    a.set_yscale("log")
    a.set_xticks([1, 2, 4, 8, 16, 32, 64])
    a.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
    a.set_ylim(0.1, 200)
    a.set_xlim(1, 64)
    a.set_xlabel("Number of microphones $N$")
    a.set_ylabel("Clock cycles per microphone bit")
    a.legend(loc="lower left", **LEG)
    fig.savefig(FIG / "budget.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ figure 3: from one frequency to the band
def fig_scaling():
    M = np.logspace(1, 4, 200)
    nfft = pipeline(1)["nfft"]
    bins = np.ceil(60e3 / (FS / nfft))
    fig, a = plt.subplots(figsize=(5.6, 3.4))
    a.plot(M, 8 * N * M, color=GREY, lw=2, label="one frequency, one snapshot ($8 N M$)")
    a.plot(M, 2 * N * M * NS, color=MAGENTA, lw=2, label="time-domain delay-and-sum ($2 N M N_s$)")
    a.plot(M, 8 * N * M * bins, color=TEAL, lw=2, ls=(0, (4, 3)),
           label="frequency domain, 20 to 80 kHz ($8 N M$ per bin)")
    tx = GPUS["Jetson TX2"]
    for v, lab, ls in [(F_CLK / F_PING, "microcontroller, 180 MHz", ":"),
                       (tx["peak"] / F_PING, "Jetson TX2, peak", "--"),
                       (0.25 * tx["bw"] / F_PING, "Jetson TX2, memory-bound", "-.")]:
        a.axhline(v, color=INK, lw=0.9, ls=ls)
        a.text(11, v * 1.25, lab + " (per ping at 10 Hz)", fontsize=7.5, color=INK)
    for m, lab in [(M_SMALL, "8.3"), (M_FAN, "Note 7"), (M_LARGE, "full\nhemisphere")]:
        a.axvline(m, color=GREY, lw=0.6, ls="-")
        a.text(m * 1.07, 3e3, lab, fontsize=7, color=INK, va="bottom")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(10, 1e4)
    a.set_ylim(1e3, 1e13)
    a.set_xlabel("Number of look directions $M$")
    a.set_ylabel("Operations per ping")
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.31), ncol=1, **LEG)
    fig.savefig(FIG / "scaling.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ figure 4: roofline and the measured GPUs
def fig_roofline():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.4, 3.0), gridspec_kw=dict(wspace=0.45))
    I = np.logspace(-2, 3, 300)
    ls_g = {"Jetson TX2": "-", "GTX 1050": "--", "GTX 1080 Ti": ":"}
    for name, g in GPUS.items():
        a.plot(I, np.minimum(g["peak"], I * g["bw"]) / 1e9, color=INK, ls=ls_g[name], lw=1.3, label=name)
    for x, lab, col in [(0.25, "DAS", MAGENTA), (75 / 16, "FFT", TEAL)]:
        a.axvline(x, color=col, lw=1.8)
        a.text(x * 1.15, 1.5, lab, color=col, fontsize=8)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(1e-2, 1e3)
    a.set_ylim(1, 3e4)
    a.set_xlabel("Intensity (flop/byte)")
    a.set_ylabel("Attainable rate (Gflop/s)")
    a.set_title("a) Roofline of Three GPUs")

    for name, g in GPUS.items():
        b.plot(M_JANSEN, g["t"], "o", color=C_GPU, ls=ls_g[name], ms=4, lw=1.2)
    for (name, t), ls in zip(CPUS.items(), ["-", "--", ":"]):
        b.plot(M_JANSEN, t, "s", color=C_CPU, ls=ls, ms=4, lw=1.2)
    b.axhline(1e3 / F_PING, color=INK, lw=0.8, ls="-.")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlabel("Directions $M$")
    b.set_ylabel("Time per ping (ms)")
    b.set_title("b) Measured Time per Ping")

    ref = GPUS["GTX 1080 Ti"]
    names = ["Jetson TX2", "GTX 1050"]
    x = np.arange(len(names))
    meas = [GPUS[n]["t"][2] / ref["t"][2] for n in names]
    peak = [ref["peak"] / GPUS[n]["peak"] for n in names]
    bw = [ref["bw"] / GPUS[n]["bw"] for n in names]
    w = 0.26
    c.bar(x - w, meas, w, color=C_GPU, label="measured time ratio")
    c.bar(x, bw, w, color=TEAL, label="bandwidth ratio")
    c.bar(x + w, peak, w, color=GREY, label="peak-flop ratio")
    c.set_xticks(x)
    c.set_xticklabels(["TX2", "1050"])
    c.set_ylabel("Slower than the 1080 Ti (times)")
    c.set_title("c) Slowdown Compared to 1080 Ti")
    c.grid(axis="x", visible=False)
    c.set_ylim(0, 25)                      # room for the legend above the bars
    c.legend(loc="upper center", **LEG)

    hb = [plt.Line2D([], [], color=C_GPU, marker="o", ls="none", label="GPU (b)"),
          plt.Line2D([], [], color=C_CPU, marker="s", ls="none", label="CPU, Python (b)"),
          plt.Line2D([], [], color=INK, ls="-.", lw=0.8, label="100 ms, 10 pings/s (b)")]
    ha = [plt.Line2D([], [], color=INK, ls=ls_g[n], label=n) for n in GPUS]
    h = [x for pair in zip(ha, hb) for x in pair]          # columns: a GPU above a marker of b
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=3, **LEG)
    fig.savefig(FIG / "roofline.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ figure 5: how the split moved
def fig_generations():
    cols = [
        ("2017\nMEMS array", ["FPGA\n(custom DAC)", "FPGA", "FPGA\n(IIR filter)", "MATLAB\non a PC"]),
        ("2018\neRTIS", ["STM32F4", "STM32F4", "Odroid XU-4\n(ARM CPU)", "Odroid XU-4\n(ARM CPU)"]),
        ("2019\neRTIS network", ["STM32F4", "STM32F4", "GPU, TX2\nto 1080 Ti", "GPU, TX2\nto 1080 Ti"]),
        ("2024\nHiRIS", ["33 $\\times$\nSTM32F4", "33 $\\times$\nSTM32F4", "host PC\n(afterwards)", "host PC\n(afterwards)"]),
        ("2025\nnRTIS", ["RP2350", "RP2350", "host\n(USB)", "host\n(USB)"]),
        ("2026\neRTIS rugged", ["STM32F4", "STM32F4", "Jetson GPU\n(in housing)", "Jetson GPU\n(in housing)"]),
    ]
    rows = ["call and timing", "capture", "decimation", "imaging"]
    color_of = {"STM32F4": C_MCU, "33 $\\times$\nSTM32F4": C_MCU, "RP2350": C_MCU, "MCU": C_MCU, "FPGA": C_FPGA, "FPGA\n(custom DAC)": C_FPGA, "FPGA\n(IIR filter)": C_FPGA}
    fig, a = plt.subplots(figsize=(7.2, 2.9))
    for ci, (head, cells) in enumerate(cols):
        a.text(ci + 0.5, len(rows) + 0.15, head, ha="center", va="bottom", fontsize=8.5, color=INK)
        for ri, txt in enumerate(cells):
            y = len(rows) - 1 - ri
            if txt == "?":
                col, alpha, tc = "white", 1.0, GREY
            elif "GPU" in txt:
                col, alpha, tc = C_GPU, 0.85, "white"
            elif "CPU" in txt or "computer" in txt or "host" in txt or "PC" in txt:
                col, alpha, tc = C_CPU, 0.85, "white"
            else:
                col, alpha, tc = color_of.get(txt, GREY), 0.9, "white" if color_of.get(txt) == C_MCU else INK
            box = FancyBboxPatch((ci + 0.05, y + 0.07), 0.9, 0.86, boxstyle="round,pad=0,rounding_size=0.06",
                                 fc=col, ec=GREY if txt == "?" else col, alpha=alpha, lw=0.8,
                                 ls="--" if txt == "?" else "-")
            a.add_patch(box)
            a.text(ci + 0.5, y + 0.5, txt, ha="center", va="center", fontsize=7.5, color=tc)
    for ri, r in enumerate(rows):
        a.text(-0.08, len(rows) - 1 - ri + 0.5, r, ha="right", va="center", fontsize=9, color=INK)
    a.set_xlim(-1.1, len(cols))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.1)   # the table as wide as its legend
    a.set_ylim(0, len(rows) + 0.75)
    a.axis("off")
    h = [Patch(color=C_MCU, label="microcontroller"), Patch(color=C_FPGA, label="FPGA"),
         Patch(color=C_GPU, label="GPU"), Patch(color=C_CPU, label="CPU (PC, embedded Linux, host)"),
         Patch(fc="white", ec=GREY, ls="--", label="not documented here")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=5, **LEG)
    print_lines(fig).savefig(FIG / "generations.pdf")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    numbers()
    fig_message()
    fig_budget()
    fig_roofline()
    fig_generations()
    with open(FIG / "numbers.tex", "w", encoding="utf-8") as fh:
        for k, v in NUM.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


if __name__ == "__main__":
    main()
