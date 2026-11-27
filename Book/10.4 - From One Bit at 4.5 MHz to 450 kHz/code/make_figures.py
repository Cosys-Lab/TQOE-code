"""Figures for note 3 (PDM microphones and decimation). Runs digitize_jan.py and analysis.py first. Writes figures/.

pdm.pdf        a) a 1-bit stream and the waveform it carries (textbook modulator), b) the measured eRTIS PDM spectrum
filters.pdf    the five decimation filters: a) full response with the bands that fold onto 20-80 kHz, b) passband
output.pdf     the spectrum after decimation to 450 kHz, per filter
time.pdf       the same 1-bit stream through three decimators: waveforms and group delay
numbers.tex    the numbers quoted in main.tex
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import analysis as A  # noqa: E402
import digitize_jan  # noqa: E402
import modulator as M  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"
STY = {"CIC5": dict(color=AMBER, lw=1.6), "FIR512": dict(color=TEAL, lw=1.6),
       "Butter4": dict(color=GREY, lw=1.4, ls="--"), "Butter6": dict(color=MAGENTA, lw=1.8)}
LAB = {"CIC5": "CIC, 5th order", "FIR512": "FIR, 512 taps", "Butter4": "Butterworth, 4th order",
       "Butter6": "Butterworth, 6th order"}


def eRTIS_chirp(n, fs=M.FS, f0=75e3, f1=20e3, T=2.5e-3):
    """Hyperbolic FM downsweep f0 -> f1 over T (the eRTIS call), Hann-tapered at the ends."""
    t = np.arange(n) / fs
    a, b = 1 / f0, (1 / f1 - 1 / f0) / T
    x = np.sin(2 * np.pi / b * np.log1p(b * t / a)) * (t < T)
    x *= signal.windows.tukey(n, 0.1) if n * 0 else 1
    return x


def fig_pdm(d):
    n = 4096
    x = 0.3 * eRTIS_chirp(n)
    y = M.modulate(x, order=4)
    t = np.arange(n) / M.FS * 1e6
    fig = plt.figure(figsize=(7.2, 5.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.9, 1], hspace=0.45)
    ax = fig.add_subplot(gs[0])
    sl = slice(int(10e-6 * M.FS), int(60e-6 * M.FS))
    ax.step(t[sl], y[sl], where="post", color=GREY, lw=0.6)
    ax.plot(t[sl], x[sl], color=MAGENTA, lw=2)
    ax.set_xlabel(r"Time $t$ ($\mu$s)"); ax.set_ylabel("Amplitude")
    ax.set_ylim(-0.6, 0.6)
    ax.text(11, 0.53, "1-bit stream at 4.5 MHz", color=INK, fontsize=9, va="bottom",
            bbox=dict(fc="white", ec=GREY, lw=0.6, boxstyle="round,pad=0.25"), zorder=5)
    ax.text(41, -0.47, "the waveform it carries", color=MAGENTA, fontsize=9,
            bbox=dict(fc="white", ec=MAGENTA, lw=0.6, boxstyle="round,pad=0.25"), zorder=5)
    ax.set_title("a) PDM Stream and Its Waveform", loc="left", fontsize=10)
    ax = fig.add_subplot(gs[1])
    r = np.load(HERE / "results" / "raw_psd.npz")
    f, P = r["f"], r["P"]
    m = f > 300
    meas = np.load(HERE / "results" / "jan_psd.npz")
    ax.axvspan(20, 80, color=MAGENTA, alpha=0.08, lw=0)
    ax.text(40, -50, "call\nband", ha="center", fontsize=8, color=MAGENTA, va="top")
    ax.fill_between(f[m] / 1e3, 10 * np.log10(P.min(0)[m]), 10 * np.log10(P.max(0)[m]), color=INK, alpha=0.18, lw=0)
    ax.plot(f[m] / 1e3, 10 * np.log10(P.mean(0)[m]), color=INK, lw=1.2)
    ax.plot(meas["raw_f"] / 1e3, meas["raw_db"], color=MAGENTA, lw=1.0, alpha=0.8)
    ax.text(250, -112, "emitter off: 32 microphones,\nmean and range", fontsize=8, color=INK)
    ax.text(3.5, -93, "with the call", fontsize=8, color=MAGENTA)
    ax.axvline(225, color=GREY, lw=0.8, ls="--")
    ax.text(232, -148, "225 kHz", fontsize=7, color=GREY)
    ax.set_xscale("log"); ax.set_xlim(1, 2250); ax.set_ylim(-155, -45)
    ax.set_xlabel("Frequency $f$ (kHz)"); ax.set_ylabel("PSD (dB re 1 FS$^2$/Hz)")
    ax.set_title("b) Spectrum of the eRTIS PDM Streams", loc="left",
                 fontsize=10)
    print_lines(fig).savefig(FIG / "pdm.pdf"); plt.close(fig)


def fig_filters(d):
    F = d["F"]
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.2, 0.9], hspace=0.45)
    ax = fig.add_subplot(gs[0])
    for k in range(1, 6):
        ax.axvspan((k * 450 - 80), (k * 450 - 20), color=MAGENTA, alpha=0.1, lw=0)
        ax.axvspan((k * 450 + 20), min(k * 450 + 80, 2250), color=MAGENTA, alpha=0.1, lw=0)
    ax.axvspan(20, 80, color=MAGENTA, alpha=0.25, lw=0)
    ax.text(470, 3, "bands that fold onto 20-80 kHz", color=MAGENTA, fontsize=8, va="bottom")
    for nm in ("Butter4", "CIC5", "FIR512", "Butter6"):
        st = dict(STY[nm], lw=0.5, alpha=0.8) if nm == "FIR512" else STY[nm]
        ax.plot(F / 1e3, 10 * np.log10(np.maximum(d[nm + "_H2"], 1e-20)), label=LAB[nm], **st)
    ax.set_xlim(0, 2250); ax.set_ylim(-140, 12)
    ax.set_xlabel("Frequency $f$ (kHz)"); ax.set_ylabel("$|H(f)|^2$ (dB)")
    ax.set_title("a) Response of the Decimation Filters", loc="left", fontsize=10)
    ax = fig.add_subplot(gs[1])
    ax.axvspan(20, 80, color=MAGENTA, alpha=0.08, lw=0)
    for nm in ("Butter4", "CIC5", "FIR512", "Butter6"):
        ax.plot(F / 1e3, 10 * np.log10(np.maximum(d[nm + "_H2"], 1e-20)), **STY[nm])
    ax.set_xlim(0, 150); ax.set_ylim(-12, 1)
    ax.set_xlabel("Frequency $f$ (kHz)"); ax.set_ylabel("$|H(f)|^2$ (dB)")
    h80 = 10 * np.log10(d["CIC5_H2"][np.argmin(abs(F - 80e3))])
    ax.annotate(f"CIC droop: {h80:.1f} dB at 80 kHz", (80, h80), (30, -7.5), color=INK, fontsize=9,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8),
                bbox=dict(fc="white", ec=GREY, lw=0.6, boxstyle="round,pad=0.25"))
    ax.set_title("b) Passband of the Decimation Filters", loc="left", fontsize=10)
    h = {nm: plt.Line2D([], [], **STY[nm]) for nm in STY}  # legend below the panels, good to bad
    ax.legend([h[nm] for nm in ("Butter6", "FIR512", "CIC5", "Butter4")],
              [LAB[nm] for nm in ("Butter6", "FIR512", "CIC5", "Butter4")],
              loc="upper center", bbox_to_anchor=(0.5, -0.3), ncols=4, fontsize=9.5, frameon=False)
    print_lines(fig).savefig(FIG / "filters.pdf"); plt.close(fig)


RAW_STY = {"CIC3": dict(color=GREY, lw=1.2, ls="-."),
           "CIC4": dict(color=AMBER, lw=1.6, ls="--"), "CIC5+FIR31": dict(color=AMBER, lw=1.4, ls="-"),
           "FIR512": dict(color=TEAL, lw=1.6), "Butter4": dict(color=GREY, lw=1.6, ls="--"),
           "Butter6": dict(color=MAGENTA, lw=1.8)}
RAW_LAB = {"CIC2": "CIC, 2nd order", "CIC3": "CIC, 3rd order", "CIC4": "CIC, 4th order",
           "CIC5+FIR31": "CIC, 5th order + 31-tap FIR", "FIR512": "FIR, 512 taps", "Butter4": "Butterworth, 4th order",
           "Butter6": "Butterworth, 6th order"}


def fig_output(d):
    """Measured: the real bit streams (emitter off, 32 channels) a) down-sampled without a filter, b) after each
    decimator, in the passband."""
    r = np.load(HERE / "results" / "raw_psd.npz")
    f, Pm = r["f"], r["P"].mean(0)
    o = np.load(HERE / "results" / "raw_decim.npz")
    fo = o["f_out"]
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.8, 1.3], hspace=0.27)
    ax = fig.add_subplot(gs[0])
    ax.axvspan(20, 80, color=MAGENTA, alpha=0.08, lw=0)
    m = f <= 225e3
    ax.plot(f[m] / 1e3, 10 * np.log10(Pm[m]), color=INK, lw=1.2, label="before down-sampling (4.5 MHz)")
    ax.plot(fo / 1e3, 10 * np.log10(o["none"].mean(0)), color=MAGENTA, lw=1.8, label="down-sampled without a filter")
    ax.set_xlim(0, 225); ax.set_ylim(-150, -50)
    ax.set_ylabel("PSD (dB re 1 FS$^2$/Hz)")
    ax.legend(loc="lower right", fontsize=9.5, frameon=True, framealpha=1.0)
    ax.text(112, -66, "noise from above 225 kHz, folded onto\nthe band, about 70 dB above the floor",
            color=MAGENTA, fontsize=8, va="top")
    ax.set_title("a) Down-Sampling Without a Filter", loc="left", fontsize=10)
    ax = fig.add_subplot(gs[1])
    ax.axvspan(20, 80, color=MAGENTA, alpha=0.08, lw=0)
    m = f <= 110e3
    ax.plot(f[m] / 1e3, 10 * np.log10(Pm[m]), color=INK, lw=1.0, ls=(0, (1, 1.5)), label="no folding (4.5 MHz)")
    for nm in ("Butter6", "FIR512", "CIC5+FIR31", "CIC4", "CIC3", "Butter4"):
        ax.plot(fo / 1e3, 10 * np.log10(o[nm].mean(0)), label=RAW_LAB[nm], **RAW_STY[nm])
    ax.set_xlim(0, 110); ax.set_ylim(-150, -95)
    ax.set_xlabel("Frequency $f$ after down-sampling (kHz)"); ax.set_ylabel("PSD (dB re 1 FS$^2$/Hz)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=9.5, ncols=3, frameon=False)
    ax.set_title("b) Noise Floor After Each Decimator", loc="left",
                 fontsize=10)
    print_lines(fig).savefig(FIG / "output.pdf"); plt.close(fig)


def decimators():
    """The filters as callables on a 4.5 MHz stream -> 450 kHz output."""
    b = signal.firwin(512, A.FC / (M.FS / 2))
    sos4 = signal.butter(4, A.FC, fs=M.FS, output="sos")
    sos6 = signal.butter(6, A.FC, fs=M.FS, output="sos")

    def cic(x, n=4):
        y = x.copy()
        for _ in range(n):
            y = np.cumsum(y)                      # integrators at 4.5 MHz
        y = y[::A.R]
        for _ in range(n):
            y = np.diff(y, prepend=0.0)           # combs at 450 kHz
        return y / A.R ** n
    return {"CIC5": lambda x: cic(x, 5), "FIR512": lambda x: signal.lfilter(b, 1, x)[::A.R],
            "Butter4": lambda x: signal.sosfilt(sos4, x)[::A.R], "Butter6": lambda x: signal.sosfilt(sos6, x)[::A.R]}


def fig_time(d):
    n = int(3.2e-3 * M.FS)
    x = 0.3 * eRTIS_chirp(n)
    y = M.modulate(x, order=4)
    dec = decimators()
    to = np.arange(n // A.R) / A.FS_OUT * 1e6
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 0.8], hspace=0.45)
    ax = fig.add_subplot(gs[0])
    win = (to > 1200) & (to < 1300)
    ax.plot(np.arange(n)[::A.R][win] / M.FS * 1e6, x[::A.R][win], color=INK, lw=1, ls=":", label="input waveform")
    for nm in ("CIC5", "FIR512", "Butter6"):
        ax.plot(to[win], dec[nm](y)[win], label=LAB[nm], **STY[nm])
    ax.set_xlabel(r"Time $t$ ($\mu$s)"); ax.set_ylabel("Output")
    ax.set_title("a) One Bit Stream Through Three Decimators (Call, Around 45 kHz)", loc="left",
                 fontsize=10)
    ax = fig.add_subplot(gs[1])
    F = d["F"]
    ax.axvspan(20, 80, color=MAGENTA, alpha=0.08, lw=0)
    for nm in ("CIC5", "FIR512", "Butter4", "Butter6"):
        ax.plot(F / 1e3, d[nm + "_gd"] / A.FS_OUT * 1e6, **STY[nm])
    ax.set_xlim(0, 120); ax.set_yscale("log"); ax.set_ylim(1, 100)
    ax.text(100, 62, "FIR: 57 µs".replace("µ", r"$\mu$"), color=TEAL, fontsize=8)
    ax.text(5, 9.5, "Butterworth: depends on frequency", color=MAGENTA, fontsize=8)
    ax.text(85, 3.0, "CIC", color=AMBER, fontsize=8)
    ax.set_xlabel("Frequency $f$ (kHz)"); ax.set_ylabel(r"Group delay ($\mu$s)")
    ax.set_title("b) Group Delay", loc="left", fontsize=10)
    keys = ("Butter6", "FIR512", "CIC5", "Butter4")  # one legend below both panels, good to bad
    hs = [plt.Line2D([], [], color=INK, lw=1, ls=":")] + [plt.Line2D([], [], **STY[nm]) for nm in keys]
    ax.legend(hs, ["input waveform"] + [LAB[nm] for nm in keys], loc="upper center", bbox_to_anchor=(0.5, -0.34),
              ncols=5, fontsize=9.5, frameon=False)
    fig.savefig(FIG / "time.pdf"); plt.close(fig)


def write_numbers(j):
    L = []
    def cmd(name, val):
        L.append("\\newcommand{\\" + name + "}{" + val + "}")
    cmd("shapeGainDb", f"{SHAPE_GAIN[0]:.0f}")
    cmd("alphaDec", f"{j['alpha'] * 10:.0f}")
    cmd("measuredShare", f"{100 * j['measured_power'] / 0.25:.0f}")
    raw = json.loads((HERE / "results" / "raw.json").read_text())
    cmd("rawFloorLow", f"{raw['raw_psd_30k_db']:.0f}")
    cmd("rawFloorFifty", f"{raw['psd_db']['50k']:.0f}")
    cmd("rawFloorEightyFive", f"{raw['psd_db']['85k']:.0f}")
    cmd("rawPlateau", f"{raw['psd_db']['1500k']:.0f}")
    cmd("rawNoFilter", f"{raw['none']['psd_50k_db']:.0f}")
    cmd("rawSpread", f"{raw['channel_spread_inband_db']:.1f}")
    for nm, key in [("CIC1", "CicI"), ("CIC2", "CicII"), ("CIC3", "CicIII"), ("CIC4", "CicIV"), ("CIC5", "CicV"),
                    ("CIC5+FIR31", "CicVcomp"), ("FIR512", "Fir"), ("Butter4", "BwIV"), ("Butter6", "BwVI")]:
        v = raw[nm]
        cmd("mfloorA" + key, f"{v['psd_30k_db']:.0f}")
        cmd("mfloorB" + key, f"{v['psd_50k_db']:.0f}")
        cmd("mrise" + key, f"{max(0.0, v['rise_db']):.1f}")
        cmd("moob" + key, f"{v['out_100_225_db']:.0f}")
    for nm, key in [("CIC1", "CicI"), ("CIC2", "CicII"), ("CIC3", "CicIII"), ("CIC4", "CicIV"), ("CIC5", "CicV"), ("CIC5+FIR31", "CicVcomp"),
                    ("FIR512", "Fir"), ("Butter4", "BwIV"), ("Butter6", "BwVI")]:
        v = j[nm]
        cmd("droop" + key, f"{max(0.0, -v['droop_db_80k']):.1f}")
        cmd("att" + key, f"{-v['att_db_370k']:.0f}")
        cmd("fold" + key, f"{-v['folded_over_direct_db']:.0f}")
        cmd("nfold" + key, f"{v['noise_fold_vs_own_db']:+.0f}")
        cmd("rfloor" + key, f"{v['rise_above_floor_db']:.1f}")
        lo_, hi_ = v["gd_min_us"], v["gd_max_us"]
        cmd("gdrange" + key, f"{lo_:.1f}" if abs(hi_ - lo_) < 0.05 else f"{lo_:.1f}--{hi_:.1f}")
        cmd("nrise" + key, f"{v['noise_rise_db']:.1f}")
        cmd("npsd" + key, f"{v['noise_psd_50k']:.0f}")
        cmd("oob" + key, f"{v['out_noise_100_225_db']:.0f}")
        cmd("gd" + key, f"{v['gd_mean'] / A.FS_OUT * 1e6:.1f}")
        cmd("gdspread" + key, f"{v['gd_spread'] / A.FS_OUT * 1e6:.1f}")
    cmd("inband", f"{10 * np.log10(j['raw_inband_power']):.0f}")
    cmd("nofilterFloor", f"{j['nofilter_floor_db']:.0f}")
    cmd("selfnoiseBound", f"{j['selfnoise_bound_db']:.0f}")
    cmd("noiseSlope", f"{j['noise_slope_db_oct']:.0f}")
    # rounded values for the running text (Fable review, Part 4)
    cmd("mriseBwIVRound", f"{round(raw['Butter4']['rise_db']):.0f}")
    cmd("mriseCicIRound", f"{10 * int(raw['CIC1']['rise_db'] // 10):.0f}")
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")


SHAPE_GAIN = [0.0]


def fig_shaping():
    """Quantization noise of a one-bit quantizer without noise shaping (dithered, white) and with it (4th order)."""
    fs = 4.5e6
    n = 1 << 16
    rng = np.random.default_rng(1)
    k = np.arange(n)
    x = 0.25 * np.sin(2 * np.pi * 50e3 * k / fs)
    plain = np.where(x + rng.uniform(-0.5, 0.5, n) >= 0, 0.5, -0.5)
    shaped = M.modulate(x, order=4)
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.axvspan(20, 80, color=GREY, alpha=0.15, lw=0)
    ax.text(21, -3, "call band", ha="left", va="top", color="0.35")
    ax.axvline(225, color=INK, lw=0.8, ls=":")
    ax.text(235, 3, "225 kHz", ha="left", va="top", color=INK)
    out = {}
    for y, lab, sty in ((plain, "one bit, no noise shaping", dict(color=GREY, lw=1.2)),
                        (shaped, "one bit, 4th-order noise shaping", dict(color=MAGENTA, lw=1.2))):
        f, P = signal.welch(y, fs, window="blackmanharris", nperseg=8192)
        ref = P.max()
        ax.semilogx(f[1:] / 1e3, 10 * np.log10(P[1:] / ref), label=lab, **sty)
        band = (f > 20e3) & (f < 80e3) & (np.abs(f - 50e3) > 3e3)
        out[lab] = 10 * np.log10(np.mean(P[band]))
    ax.set_xlim(5, 2250)
    ax.set_ylim(-125, 5)
    ax.set_xlabel("Frequency $f$ (kHz)")
    ax.set_ylabel("Power spectral density (dB)")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    print_lines(fig).savefig(FIG / "shaping.pdf"); plt.close(fig)
    v = list(out.values())
    return v[0] - v[1]


def main():
    apply()
    FIG.mkdir(exist_ok=True)
    (HERE / "results").mkdir(exist_ok=True)        # computed spectra, not in git
    if not (HERE / "results" / "raw_psd.npz").exists():   # the measured spectra take about a minute
        import raw_pdm
        raw_pdm.main()
    digitize_jan.main()
    A.main()
    d = np.load(HERE / "results" / "analysis.npz")
    j = json.loads((HERE / "results" / "analysis.json").read_text())
    fig_pdm(d)
    SHAPE_GAIN[0] = fig_shaping()
    fig_filters(d)
    fig_output(d)
    # fig_time(d): time.pdf was not used by the chapter, removed in the style pass of 2026-11-24
    write_numbers(j)


if __name__ == "__main__":
    main()
