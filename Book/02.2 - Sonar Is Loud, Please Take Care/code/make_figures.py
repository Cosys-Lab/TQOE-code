"""Figures and numbers for book note 2.2, "Sonar Is Loud, Please Take Care". Writes figures/*.pdf and figures/numbers.tex.

Built up from simple to complex:
  1. the message figure: the level of the eRTIS call in each one-third-octave band at 1 m, next to the IRPA (1984)
     exposure limits as summarized by ICNIRP (2024), and the level of the 20 kHz band against distance, during the
     call and averaged over the ping period,
  2. the near field of a baffled circular piston of 27 mm (the SensComp 7000 of 5.1), scaled to the source level of
     3.3 (110 dB SPL at 1 m), with the two levels of the eRTIS user guide,
  3. the self-demodulation of a call in air (Berktay's far-field solution, shape only), for the eRTIS call with its
     5 % ramps and for a call with a smooth (Hann) envelope.

Atmospheric absorption after ISO 9613-1 and the hyperbolic call with its ramps are copied from book note 2.1
(`Book/02.1 - Sound in Air/code/make_figures.py`), which copied them from the Sonar Is Loud draft and from note 4.1.
The source level of 110 dB SPL at 1 m is the value of chapter 3.3 (HiRIS, same transducer), not an eRTIS measurement.
The emitter is assumed flat over the band (no measured spectrum yet, see the README).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
C = 343.0
INK = "#252D32"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)
NUM = {}

SL = 110.0               # dB SPL re 20 uPa at 1 m, rms during the call (chapter 3.3, HiRIS paper, same transducer)
T_CALL = 2.5e-3          # s, eRTIS call
RATE = 27.5              # pings per second, the short record of the eRTIS (chapter 6.1)
A_PISTON = 13.5e-3       # m, radius of the SensComp 7000 membrane (27 mm, chapter 5.1)
TOB = np.array([16, 20, 25, 31.5, 40, 50, 63, 80, 100]) * 1e3   # nominal centers of the one-third-octave bands
# IRPA (1984) interim guidelines, as summarized in ICNIRP (2024): continuous occupational exposure 75 dB in the band
# centered at 20 kHz and 110 dB from 25 to 100 kHz, general public 5 dB lower at 20 kHz and 10 dB lower above.
IRPA_OCC = {20e3: 75, 25e3: 110, 31.5e3: 110, 40e3: 110, 50e3: 110, 63e3: 110, 80e3: 110, 100e3: 110}
IRPA_PUB = {20e3: 70, 25e3: 100, 31.5e3: 100, 40e3: 100, 50e3: 100, 63e3: 100, 80e3: 100, 100e3: 100}
WORD = {16e3: "Sixteen", 20e3: "Twenty", 25e3: "TwentyFive", 31.5e3: "ThirtyOne", 40e3: "Forty", 50e3: "Fifty",
        63e3: "SixtyThree", 80e3: "Eighty", 100e3: "Hundred"}


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


def legend_under(ax, ncol=2, y=-0.24, handles=None, labels=None):
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **LEG)


# ------------------------------------------------------------------ medium (copied from 2.1)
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


def level(l1, r, f):
    """Far-field level at range r (m) of a source with level l1 at 1 m: l1 - TL(r), TL = 20 log r + A_air r (3.3)."""
    return l1 - 20 * np.log10(r) - absorption_db_per_m(f) * r


# ------------------------------------------------------------------ calls (copied from 2.1 / 4.1)
def taper(t, T, frac=0.05):
    r = frac * T
    a = np.clip(t / r, 0, 1) * np.clip((T - t) / r, 0, 1)
    a = np.where((t < 0) | (t > T), 0.0, a)
    return np.where(a < 1, 0.5 - 0.5 * np.cos(np.pi * a), 1.0)


def hfm(t, f0=80e3, f1=20e3, T=T_CALL, frac=0.05):
    b = (1 / f1 - 1 / f0) / T
    tt = np.clip(t, 0, T)
    return taper(t, T, frac) * np.cos(2 * np.pi / b * np.log1p(b * f0 * tt))


def tob_edges(fc):
    return fc * 10 ** (-1 / 20), fc * 10 ** (1 / 20)


def band_fractions(f0, f1, fs=2e6, n=2 ** 18):
    """Fraction of the energy of a hyperbolic call in each one-third-octave band (from its spectrum)."""
    t = np.arange(int(T_CALL * fs)) / fs
    x = hfm(t, f0, f1)
    X = np.abs(np.fft.rfft(x, n)) ** 2
    f = np.fft.rfftfreq(n, 1 / fs)
    tot = X.sum()
    return np.array([X[(f >= lo) & (f < hi)].sum() / tot for lo, hi in map(tob_edges, TOB)])


def band_fraction_analytic(fc, f0=80e3, f1=20e3):
    """Time (and energy) share of a band for a hyperbolic sweep with constant amplitude, equation eq:share."""
    lo, hi = tob_edges(fc)
    lo, hi = max(lo, min(f0, f1)), min(hi, max(f0, f1))
    return max(0.0, (1 / lo - 1 / hi) / (1 / min(f0, f1) - 1 / max(f0, f1)))


# ------------------------------------------------------------------ figure 1: the message
def fig_message():
    frac = band_fractions(80e3, 20e3)
    frac_def = band_fractions(50e3, 25e3)
    lev = SL + 10 * np.log10(np.maximum(frac, 1e-12))
    lev_def = SL + 10 * np.log10(np.maximum(frac_def, 1e-12))
    duty_db = 10 * np.log10(T_CALL * RATE)

    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.3), layout="constrained")
    x = np.arange(len(TOB))
    w = 0.38
    a.bar(x - w / 2, lev, w, color=MAGENTA, label="eRTIS call, 80 to 20 kHz")
    a.bar(x + w / 2, lev_def, w, color=TEAL, label="call from 50 to 25 kHz")
    occ = [IRPA_OCC.get(f, np.nan) for f in TOB]
    pub = [IRPA_PUB.get(f, np.nan) for f in TOB]
    a.step(np.r_[x - 0.5, x[-1] + 0.5], np.r_[occ, occ[-1]], where="post", color=INK, lw=1.2, ls="--",
           label="limit for workers (1984)")
    a.step(np.r_[x - 0.5, x[-1] + 0.5], np.r_[pub, pub[-1]], where="post", color=INK, lw=1.0, ls=":",
           label="limit for the public (1984)")
    a.set_xticks(x, [f"{f / 1e3:g}" for f in TOB], fontsize=9)
    a.set_xlim(-0.6, len(TOB) - 0.4)
    a.set_ylim(60, 162)                                    # room above the limits for the legend
    a.set_yticks([60, 70, 80, 90, 100, 110, 120])
    a.set_xlabel("Center of the one-third-octave band (kHz)")
    a.set_ylabel("Band level at 1 m (dB SPL)")
    a.set_title("a) Band Levels During the Call", loc="left", fontsize=10)
    a.legend(loc="upper left", **LEG)                      # each legend inside its own panel (2026-11-24)

    r = np.logspace(np.log10(0.1), np.log10(30), 400)
    i20 = int(np.where(TOB == 20e3)[0][0])
    l20 = lev[i20]
    b.plot(r, level(l20, r, 20e3), color=MAGENTA, lw=1.8, label="during the call")
    b.plot(r, level(l20 + duty_db, r, 20e3), color=TEAL, lw=1.8,
           label=f"averaged over the ping\nperiod ({RATE:g} pings/s)")
    # the two limits of the 20 kHz band in the legend, with the line styles of panel a) (Fable review, 2026-11-25:
    # the labels on the lines printed smaller than the other text)
    b.axhline(75, color=INK, lw=1.2, ls="--", label="limit for workers")
    b.axhline(70, color=INK, lw=1.0, ls=":", label="limit for the public")
    for lv, c in [(l20, MAGENTA), (l20 + duty_db, TEAL)]:
        rr = brentq(lambda q: level(lv, q, 20e3) - 75, 0.01, 200)
        b.plot([rr], [75], "o", ms=5, color=c, mec="white", mew=0.6, zorder=5)
    b.set_xscale("log")
    b.set_xlim(0.1, 30)
    b.set_ylim(10, 125)                                    # room under the curves for the legend
    b.set_xlabel("Distance $r$ from the emitter (m)")
    b.set_ylabel("Level of the 20 kHz band (dB SPL)")
    b.set_title("b) The 20 kHz Band Against Distance", loc="left", fontsize=10)
    b.legend(loc="lower left", **LEG)
    print_lines(fig).savefig(FIG / "message.pdf")
    plt.close(fig)

    # numbers
    for f, fr, frd in zip(TOB, frac, frac_def):
        k = WORD[f]
        num("shareDb" + k, 10 * np.log10(max(fr, 1e-12)), "{:.1f}")
        num("band" + k, SL + 10 * np.log10(max(fr, 1e-12)))
        num("bandDef" + k, SL + 10 * np.log10(max(frd, 1e-12)))
        num("sharePct" + k, 100 * fr)
    num("shareAnaTwenty", 100 * band_fraction_analytic(20e3))
    num("shareAnaEighty", 100 * band_fraction_analytic(80e3))
    num("shareAnaFortyPct", 100 * band_fraction_analytic(40e3))
    num("SL", SL)
    num("pingRate", RATE, "{:g}")
    num("dutyPct", 100 * T_CALL * RATE, "{:.1f}")
    num("dutyDb", -duty_db, "{:.1f}")
    num("defDutyPct", 100 * T_CALL * 10, "{:.1f}")
    r20 = brentq(lambda q: level(l20, q, 20e3) - 75, 0.01, 200)
    r20avg = brentq(lambda q: level(l20 + duty_db, q, 20e3) - 75, 0.01, 200)
    r20pub = brentq(lambda q: level(l20, q, 20e3) - 70, 0.01, 200)
    r20pubavg = brentq(lambda q: level(l20 + duty_db, q, 20e3) - 70, 0.01, 200)
    num("rTwentyOcc", r20, "{:.0f}")
    num("rTwentyOccAvg", r20avg, "{:.1f}")
    num("rTwentyPub", r20pub, "{:.0f}")
    num("rTwentyPubAvg", r20pubavg, "{:.1f}")
    num("absTwenty", absorption_db_per_m(20e3), "{:.1f}")
    num("absFifty", absorption_db_per_m(50e3), "{:.1f}")
    num("absEighty", absorption_db_per_m(80e3), "{:.1f}")
    i25 = int(np.where(TOB == 25e3)[0][0])
    l25 = lev[i25]
    num("rTwentyFivePub", brentq(lambda q: level(l25, q, 25e3) - 100, 0.01, 200), "{:.1f}")
    num("bandTwentyFiveHalf", level(l25, 0.5, 25e3))
    num("bandTwentyFiveTenCm", level(l25, 0.1, 25e3))
    num("bandTwentyFiveTwentyCm", level(l25, 0.2, 25e3))
    num("bandTwentyTwoM", level(l20, 2.0, 20e3))
    num("bandTwentyAvgOne", l20 + duty_db)
    # day next to a robot: time-averaged band levels at 0.5, 1 and 2 m for the strongest band above 20 kHz
    imax = int(np.argmax(np.where(TOB >= 25e3, lev, -np.inf)))
    num("strongBand", TOB[imax] / 1e3, "{:g}")
    for rr, k in [(0.5, "Half"), (1.0, "One"), (2.0, "Two")]:
        num("avgStrong" + k, level(lev[imax] + duty_db, rr, TOB[imax]))
    # the default call keeps its energy out of the 20 kHz band
    num("bandDefTwentyLow", SL + 10 * np.log10(max(frac_def[i20], 1e-12)))
    # how much lower the 20 kHz band is for the call that stops its sweep at 25 kHz
    num("bandDefDrop", 10 * np.log10(max(frac[i20], 1e-12)) - 10 * np.log10(max(frac_def[i20], 1e-12)))


# ------------------------------------------------------------------ figure 2: near field of the emitter
def piston_on_axis(z, f, a=A_PISTON):
    """On-axis pressure of a baffled circular piston relative to rho c U0: 2 |sin(k/2 (sqrt(z^2 + a^2) - z))|.
    Far field: k a^2 / (2 z)."""
    k = 2 * np.pi * f / C
    return 2 * np.abs(np.sin(k / 2 * (np.sqrt(z ** 2 + a ** 2) - z))), k * a ** 2 / (2 * z)


def fig_nearfield():
    z = np.logspace(np.log10(0.002), np.log10(2), 6000)
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    for f, c in [(30e3, TEAL), (80e3, MAGENTA)]:
        near, far = piston_on_axis(z, f)
        _, far1 = piston_on_axis(np.array([1.0]), f)
        ref = SL - 20 * np.log10(far1[0])
        ax.plot(z, ref + 20 * np.log10(np.maximum(near, 1e-6)), color=c, lw=1.6, label=f"piston, {f / 1e3:.0f} kHz")
        ax.plot(z, ref + 20 * np.log10(far), color=c, lw=0.9, ls="--", label=f"$1/r$ law, {f / 1e3:.0f} kHz")
        ax.axvline(np.pi * A_PISTON ** 2 * f / C, color=c, lw=0.7, ls=":")
    ax.plot([0.1, 1.0], [114, 96], "^", color=INK, ms=6, label="eRTIS user guide", zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(0.002, 2)
    ax.set_ylim(90, 150)
    ax.set_xlabel("Distance $r$ on the axis of the emitter (m)")
    ax.set_ylabel("Level (dB SPL)")
    legend_under(ax, ncol=3, y=-0.2)
    fig.savefig(FIG / "nearfield.pdf")
    plt.close(fig)

    zz = np.logspace(-3.3, 0.3, 40000)
    for f, k in [(30e3, "Thirty"), (50e3, "Fifty"), (80e3, "Eighty")]:
        near, _ = piston_on_axis(zz, f)
        _, far1 = piston_on_axis(np.array([1.0]), f)
        ref = SL - 20 * np.log10(far1[0])
        num("zR" + k, 100 * np.pi * A_PISTON ** 2 * f / C, "{:.1f}")
        num("nearMax" + k, ref + 20 * np.log10(near.max()))
        num("nearExcess" + k, ref + 20 * np.log10(near.max()) - SL)
        # level that the 1/r law predicts at 1 cm, for comparison
        num("farOneCm" + k, SL + 40)
    num("pistonD", 2e3 * A_PISTON)
    num("guideStep", 114 - 96)


# ------------------------------------------------------------------ figure 3: self-demodulation
def demod(env_kind, fs=2e6):
    t = np.arange(int(5e-3 * fs)) / fs
    t0 = 1.0e-3
    if env_kind == "ramp":
        env = taper(t - t0, T_CALL, 0.05)
    else:
        tt = (t - t0) / T_CALL
        env = np.where((tt >= 0) & (tt <= 1), np.sin(np.pi * tt) ** 2, 0.0)
    d = np.gradient(np.gradient(env ** 2, t), t)
    x = env * hfm(np.clip(t - t0, 0, T_CALL)) * (t >= t0) * (t <= t0 + T_CALL)
    return t, x, env, d


def fig_demod():
    fs = 2e6
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.0), gridspec_kw=dict(wspace=0.3))
    res = {}
    for kind, c, lab in [("hann", MAGENTA, "smooth envelope (Hann)"), ("ramp", GREY, "eRTIS envelope (5% ramps)")]:
        t, x, env, d = demod(kind, fs)
        res[kind] = d
    scale = max(np.abs(res["hann"]).max(), np.abs(res["ramp"]).max())
    t, x, env, _ = demod("ramp", fs)
    a.axvspan(1.0, 1.0 + T_CALL * 1e3, color="#eef0f2", lw=0, zorder=0)
    a.text(2.25, 0.5, "call on", color=GREY, fontsize=8, ha="center")
    for kind, c, lab in [("ramp", GREY, "eRTIS envelope (5% ramps)"), ("hann", MAGENTA, "smooth envelope (Hann)")]:
        a.plot(t * 1e3, res[kind] / scale, color=c, lw=1.4, label=lab)
    a.set_xlim(0.6, 4.0)
    a.set_xlabel("Time $t$ (ms)")
    a.set_ylabel("Demodulated pressure (norm.)")
    a.set_title("a) Audible Part of One Call", loc="left", fontsize=10)
    n = 2 ** 20
    f = np.fft.rfftfreq(n, 1 / fs)
    ref = max(np.abs(np.fft.rfft(res[k], n)).max() for k in res)
    for kind, c in [("ramp", GREY), ("hann", MAGENTA)]:
        S = 20 * np.log10(np.abs(np.fft.rfft(res[kind], n)) / ref + 1e-12)
        b.plot(f / 1e3, S, color=c, lw=1.4)
        P = np.abs(np.fft.rfft(res[kind], n)) ** 2
        res[kind + "_aud"] = P[(f >= 20) & (f <= 20e3)].sum()
    num("demodAudDb", 10 * np.log10(res["ramp_aud"] / res["hann_aud"]))
    num("demodPeakDb", 20 * np.log10(np.abs(res["ramp"]).max() / np.abs(res["hann"]).max()))
    b.axvspan(0.02, 20, color=TEAL, alpha=0.08, lw=0)
    b.text(10, -66, "audible band", color=TEAL, fontsize=8, ha="center")
    b.set_xlim(0, 30)
    b.set_ylim(-70, 3)
    b.set_xlabel("Frequency $f$ (kHz)")
    b.set_ylabel("Spectrum (dB)")
    b.set_title("b) Its Spectrum", loc="left", fontsize=10)
    legend_under(a, ncol=2, y=-0.24)
    fig.savefig(FIG / "demod.pdf")
    plt.close(fig)
    num("rampUs", 0.05 * T_CALL * 1e6)


def write_numbers():
    lines = ["% generated by code/make_figures.py, do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in NUM.items()]
    (FIG / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    fig_message()
    fig_nearfield()
    fig_demod()
    write_numbers()


if __name__ == "__main__":
    main()
