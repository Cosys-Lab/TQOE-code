"""Figures and numbers for book note 11.1, "A Bat's Sonar in Numbers". Writes figures/*.pdf and figures/numbers.tex.

The bat numbers come from `bats.py` (every value with its source, nothing invented). The eRTIS numbers come from
`rtis.py`, copied unchanged from book note 1.2 (with `data/mic_coordinates.mat`). The head sizes come from the head
meshes of the project `2026 - Bat ERTF Meshes` (copied: `data/ertf_species.toml`, `data/ertf_table_meshes.tex`).

Built up from simple to complex:
  1. message: the call bands of four bats and of the eRTIS on one frequency axis, and the size of each sonar in
     wavelengths (bat head span and ear spacing, eRTIS extent),
  2. one frequency: the beam of a mouth as a piston (Daubenton's bat in the field and in the laboratory, Surlykke et
     al. 2009) against the receive beam of the eRTIS array, and the half-amplitude angle against frequency,
  3. the calls: spectrograms of synthetic calls built from the published parameters,
  4. the numbers of the calls: duration against bandwidth, and the range window that the call duration and the
     repetition rate leave open in each phase of the approach.

Simulated: the piston beams (far field, rigid piston in an infinite baffle), the eRTIS receive beam (delay-and-sum,
ideal omnidirectional microphones, horizontal plane), and all call waveforms (hyperbolic sweeps with the published
band and duration; the sweep shape is an assumption). The CF-FM call of panel e) of the call figure has an
illustrative duration (TODO in the text).
"""
import sys
import tomllib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy import signal
from scipy.optimize import brentq
from scipy.special import j1

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply  # noqa: E402,F401
import bats  # noqa: E402
import rtis  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
C = rtis.C
S = bats.SPECIES
NUM = {}
ORDER = ["efusc", "mdaub", "rrouxi", "rform"]


def num(name, value, fmt="{:.0f}"):
    s = value if isinstance(value, str) else fmt.format(value)
    NUM[name] = s.replace("-", "$-$") if s.startswith("-") else s


def italic(key):
    return r"$\it{" + S[key]["short"].replace(" ", r"\ ") + "}$"


# ------------------------------------------------------------------ sizes
def landmarks():
    d = tomllib.load(open(HERE / "data" / "ertf_species.toml", "rb"))["species"]
    out = {}
    for k, v in d.items():
        L = v["landmarks"]
        out[k] = dict(ears=np.linalg.norm(np.subtract(L["ear_left"], L["ear_right"])))
        if "nostrils" in L:
            out[k]["nostrils"] = np.linalg.norm(np.subtract(*L["nostrils"]))
    return out


LM = landmarks()
ERTIS = rtis.ertis()
AP_Y = np.ptp(ERTIS[:, 0])
AP_Z = np.ptp(ERTIS[:, 1])
F_CENTER = {  # the frequency at which we express a size in wavelengths, Hz
    "ertis": 50e3,
    "efusc": np.mean(S["efusc"]["approach"]["f"]),
    "mdaub": np.mean(S["mdaub"]["search"]["f"]),
    "rrouxi": S["rrouxi"]["cf"],
    "rform": S["rform"]["cf"],
}


def piston(a, f, zeta):
    """|2 J1(x)/x| with x = 2 pi a/lambda sin(zeta), the far field of a rigid piston of radius a."""
    x = 2 * np.pi * f / C * a * np.sin(zeta)
    x = np.where(np.abs(x) < 1e-9, 1e-9, x)
    return np.abs(2 * j1(x) / x)


X6 = brentq(lambda x: 2 * j1(x) / x - 0.5, 1.0, 3.5)   # half amplitude of the piston, x = 2.215


def piston_half(a, f):
    """Half-amplitude angle (deg) of a piston of radius a at frequency f, or 90 if the beam never drops by half."""
    s = X6 / (2 * np.pi * f / C * a)
    return np.degrees(np.arcsin(s)) if s < 1 else 90.0


def ertis_cut(f, theta):
    """Delay-and-sum receive beam of the eRTIS in the horizontal plane, steered straight ahead."""
    ph = 2 * np.pi * f / C * np.sin(theta)[:, None] * ERTIS[:, 0]
    return np.abs(np.exp(1j * ph).mean(-1))


def ertis_half(f):
    th = np.radians(np.linspace(0, 30, 30001))
    b = ertis_cut(f, th)
    return np.degrees(th[np.argmax(b < 0.5)])


# ------------------------------------------------------------------ figure 1: the message
def fig_message():
    # drawn at about its printed size (full text width), so that the uniform text sizes of plotstyle fit the layout
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.9), layout="constrained",
                               gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.02))
    rows = [("ertis", "eRTIS")] + [(k, italic(k)) for k in ORDER]
    y = np.arange(len(rows))[::-1]
    h = 0.32
    for yi, (k, lab) in zip(y, rows):
        if k == "ertis":
            a.add_patch(Rectangle((20, yi - h), 60, 2 * h, color=MAGENTA, lw=0))
            continue
        s = S[k]
        if k == "efusc":
            f0, f1 = s["search"]["f"]
            a.add_patch(Rectangle((f0 / 1e3, yi + 0.02), (f1 - f0) / 1e3, h, color=GREY, lw=0))
            f0, f1 = s["approach"]["f"]
            a.add_patch(Rectangle((f0 / 1e3, yi - h), (f1 - f0) / 1e3, h, color=TEAL, lw=0))
            a.text(f1 / 1e3 * 1.06, yi - h / 2, "approach", va="center", fontsize=8, color=INK)
            a.text(s["search"]["f"][1] / 1e3 * 1.06, yi + h / 2 + 0.02, "search", va="center", fontsize=8, color=INK)
        elif k == "mdaub":
            f0, f1 = s["search"]["f"]
            a.add_patch(Rectangle((f0 / 1e3, yi - h), (f1 - f0) / 1e3, 2 * h, color=TEAL, lw=0))
        else:
            if "fm" in s:
                f0, f1 = s["fm"]
                a.add_patch(Rectangle((f0 / 1e3, yi - h), (f1 - f0) / 1e3, 2 * h, color=TEAL, lw=0))
            a.plot([s["cf"] / 1e3] * 2, [yi - 1.3 * h, yi + 1.3 * h], color=AMBER, lw=3, solid_capstyle="butt")
            if "cf1" in s:
                a.plot([s["cf1"] / 1e3] * 2, [yi - 0.8 * h, yi + 0.8 * h], color=AMBER, lw=1.5, solid_capstyle="butt")
    a.set_xscale("log")
    a.set_xlim(15, 200)
    a.set_xticks([20, 40, 60, 80, 100, 150, 200])
    a.set_xticklabels(["20", "40", "60", "80", "100", "150", "200"])
    a.minorticks_off()
    a.set_yticks(y)
    a.set_yticklabels([r for _, r in rows])
    a.set_ylim(-0.7, len(rows) - 0.3)
    a.set_xlabel("Frequency $f$ (kHz)")
    a.set_title("a) Call Bands")
    a.grid(axis="y", visible=False)
    a.axvspan(20, 80, color=MAGENTA, alpha=0.07, lw=0)

    # b) sizes in wavelengths
    for yi, (k, lab) in zip(y, rows):
        lam = C / F_CENTER[k]
        if k == "ertis":
            b.barh(yi, AP_Y / lam, height=2 * h, color=MAGENTA, lw=0)
            num("apYwl", AP_Y / lam, "{:.0f}")
            continue
        span = bats.SPAN_MM[k] * 1e-3
        b.barh(yi, span / lam, height=2 * h, color=TEAL, lw=0)
        b.plot(LM[k]["ears"] / lam, yi, "D", color=AMBER, ms=6, mec="white", mew=0.6)
        b.text(span / lam + 0.12, yi, f"{F_CENTER[k] / 1e3:.0f} kHz", va="center", fontsize=8, color=INK)
    b.text(AP_Y / (C / 50e3) - 0.2, y[0], "50 kHz", va="center", ha="right", fontsize=8, color="white")
    b.set_xscale("log")
    b.set_xlim(0.8, 16)
    b.set_xticks([1, 2, 5, 10])
    b.set_xticklabels(["1", "2", "5", "10"])
    b.minorticks_off()
    b.set_yticks(y)
    b.set_yticklabels([])
    b.set_ylim(a.get_ylim())
    b.set_xlabel(r"Size in wavelengths, $D/\lambda$")
    b.set_title("b) Size in Wavelengths")
    b.grid(axis="y", visible=False)
    hs = [Rectangle((0, 0), 1, 1, color=MAGENTA), Rectangle((0, 0), 1, 1, color=TEAL),
          Rectangle((0, 0), 1, 1, color=GREY),
          plt.Line2D([], [], color=AMBER, lw=3), plt.Line2D([], [], marker="D", color=AMBER, ls="", mec="white")]
    ls = ["eRTIS (band, extent along $y$)", "bat FM call / head span", italic("efusc") + " search call",
          "constant frequency (CF)", "ear spacing"]
    fig.legend(hs, ls, loc="outside lower center", ncol=3, **LEG)
    fig.savefig(FIG / "message.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ figure 2: one frequency, the mouth as a piston
def fig_piston():
    m = S["mdaub"]
    f = 55e3
    zeta = np.radians(np.linspace(-90, 90, 3601))
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 3.0), layout="constrained", gridspec_kw=dict(wspace=0.06))
    db = lambda x: 20 * np.log10(np.maximum(x, 1e-4))  # noqa: E731
    a.plot(np.degrees(zeta), db(ertis_cut(f, zeta)), color=MAGENTA, lw=1.0, label="eRTIS array, receive (32 mic.)")
    a.plot(np.degrees(zeta), db(piston(m["piston_a"], f, zeta)), color=TEAL, lw=1.8,
           label=f"piston, $a$ = {m['piston_a'] * 1e3:.1f} mm (field)")
    a.plot(np.degrees(zeta), db(piston(m["piston_a_lab"], f, zeta)), color=AMBER, lw=1.8,
           label=f"piston, $a$ = {m['piston_a_lab'] * 1e3:.1f} mm (laboratory)")
    a.axhline(-6, color=GREY, ls="--", lw=0.8)
    a.text(88, -5.2, "half amplitude", ha="right", fontsize=8, color=GREY)
    a.set_xlim(-90, 90)
    a.set_ylim(-40, 2)
    a.set_xticks(np.arange(-90, 91, 30))
    a.set_xlabel(r"Off-axis angle $\zeta$ ($^\circ$)")
    a.set_ylabel("Beam pattern (dB)")
    a.set_title("a) One Frequency, 55 kHz")

    fr = np.linspace(20e3, 100e3, 161)
    b.plot(fr / 1e3, [ertis_half(x) for x in fr], color=MAGENTA, lw=1.0)
    b.plot(fr / 1e3, [piston_half(m["piston_a"], x) for x in fr], color=TEAL, lw=1.8)
    b.plot(fr / 1e3, [piston_half(m["piston_a_lab"], x) for x in fr], color=AMBER, lw=1.8)
    fh = np.array(m["half_angle"], float)
    b.plot(fh[:, 0], fh[:, 1], "^", color=INK, ms=6, label="measured, field")
    fl = np.array(m["half_angle_lab"], float)
    b.plot(fl[:, 0], fl[:, 1], "^", mfc="white", mec=INK, ms=6, label="measured, laboratory")
    b.set_xlim(20, 100)
    b.set_ylim(0, 70)
    b.set_xlabel("Frequency $f$ (kHz)")
    b.set_ylabel(r"Half-amplitude angle ($^\circ$)")
    b.set_title("b) Beam Width Against Frequency")
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="outside lower center", ncol=3, **LEG)
    fig.savefig(FIG / "piston.pdf")
    plt.close(fig)

    # numbers
    k = 2 * np.pi * f / C
    num("kaField", k * m["piston_a"], "{:.1f}")
    num("kaLab", k * m["piston_a_lab"], "{:.1f}")
    num("diField", 20 * np.log10(k * m["piston_a"]), "{:.1f}")
    num("diLab", 20 * np.log10(k * m["piston_a_lab"]), "{:.1f}")
    num("halfField", piston_half(m["piston_a"], f), "{:.0f}")
    num("halfLab", piston_half(m["piston_a_lab"], f), "{:.0f}")
    num("halfFieldFortyFive", piston_half(m["piston_a"], 45e3), "{:.0f}")
    num("halfFieldSeventyFive", piston_half(m["piston_a"], 75e3), "{:.0f}")
    num("halfErtisFiftyFive", ertis_half(f), "{:.1f}")
    num("xSix", X6, "{:.2f}")
    num("halfErtisTwenty", ertis_half(20e3), "{:.1f}")
    num("halfErtisEighty", ertis_half(80e3), "{:.1f}")
    # E. fuscus: the calibrated mouth piston at 35 kHz
    e = S["efusc"]
    num("efuscA", e["piston_a"] * 1e3, "{:.2f}")
    num("efuscHalf", piston_half(e["piston_a"], 35e3), "{:.0f}")
    num("efuscKa", 2 * np.pi * 35e3 / C * e["piston_a"], "{:.1f}")
    # a 2 mm mouth (diameter) at 50 kHz
    num("smallHalf", piston_half(1e-3, 50e3), "{:.0f}")
    # the eRTIS emitter, a SensComp 7000 of 27 mm diameter (Kerstens et al. 2017, book 5.1), as a rigid piston
    a_em = 13.5e-3
    num("emHalfTwenty", piston_half(a_em, 20e3), "{:.0f}")
    num("emHalfFiftyFive", piston_half(a_em, f), "{:.0f}")
    num("emHalfEighty", piston_half(a_em, 80e3), "{:.0f}")


# ------------------------------------------------------------------ figure 3: the calls
def hyper(t, f0, f1, T):
    """Hyperbolic sweep from f0 to f1 in T, with 10 % raised-cosine ramps, as the eRTIS call of Note 9."""
    b = (1 / f1 - 1 / f0) / T
    tt = np.clip(t, 0, T)
    ph = 2 * np.pi / b * np.log1p(b * f0 * tt)
    return rtis.taper(t, T, 0.1) * np.cos(ph)


def fig_calls():
    fs = 500e3
    # R. formosae: whole call 36 to 63 ms [burgin2019], drawn as 45 ms of CF and an FM tail of 2 ms (the split
    # between the two parts is not published, as far as we found)
    T_CF = 45e-3
    T_FM = 2e-3
    # second harmonics in dB re the fundamental (illustrative: E. fuscus: the harmonic drops by about 30 dB relative to the fundamental from a flight room to open air [fenton2011], drawn at -30 dB,
    # the level for M. daubentonii is not published, a 'prominent' harmonic [surlykke2009] is drawn at -15 dB)
    H2 = {0: -30, 1: -20, 2: -15, 4: None}
    calls = [
        ("a) " + italic("efusc") + ", Search", 26e3, 24e3, 15e-3),
        ("b) " + italic("efusc") + ", Approach", 65e3, 25e3, 3e-3),
        ("c) " + italic("mdaub") + ", Search", 90e3, 35e3, 4.5e-3),
        ("d) " + italic("rform") + ", CF-FM", None, None, None),
        ("e) eRTIS", 80e3, 20e3, 2.5e-3),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(6.4, 3.9), layout="constrained")
    for k, (ax, (title, f0, f1, T)) in enumerate(zip(axs.ravel(), calls)):
        if f0 is None:
            Ttot = T_CF + T_FM
            t = np.arange(-0.05 * Ttot, 1.05 * Ttot, 1 / fs)
            cf = S["rform"]["cf"]
            fm0, fm1 = S["rform"]["fm"][1], S["rform"]["fm"][0]
            x = rtis.taper(t, T_CF, 0.04) * np.cos(2 * np.pi * cf * t)
            x = x + hyper(t - T_CF, fm0, fm1, T_FM)
            # the 43 kHz CF is the second harmonic: a weak fundamental at half the frequency, 30 dB down
            x = x + 10 ** (-30 / 20) * rtis.taper(t, T_CF, 0.04) * np.cos(2 * np.pi * cf / 2 * t)
            T = Ttot
        else:
            t = np.arange(-0.15 * T, 1.15 * T, 1 / fs)
            x = hyper(t, f0, f1, T)
            if H2.get(k) is not None:                 # the second harmonic of an FM call
                x = x + 10 ** (H2[k] / 20) * hyper(t, 2 * f0, 2 * f1, T)
        x = x + 1e-4 * np.random.default_rng(1).standard_normal(len(x))
        nper = int(np.clip(T * fs / 10, 20, 1024))
        if f0 is None:
            nper = 512
        ff, tt, P = signal.spectrogram(x, fs, window="hann", nperseg=nper, noverlap=int(nper * 0.9),
                                       nfft=max(2048, nper))
        P = 10 * np.log10(P / P.max() + 1e-12)
        im = ax.pcolormesh((tt + t[0]) * 1e3, ff / 1e3, P, vmin=-40, vmax=0, cmap=CMAP, shading="auto",
                           rasterized=True)
        ax.set_ylim(10, 185)                        # from 10 kHz: no DC speckles of the synthetic calls
        ax.set_title(title)
        ax.grid(False)
        if ax in axs[:, 0]:
            ax.set_ylabel("$f$ (kHz)")
        if ax in axs[1]:
            ax.set_xlabel("Time $t$ (ms)")
        ax.axhspan(20, 80, color="white", alpha=0.0)
        ax.axhline(20, color="white", lw=0.6, ls=":")
        ax.axhline(80, color="white", lw=0.6, ls=":")
    # the empty sixth slot holds the color bar, as tall as the panels next to it
    last = axs.ravel()[-1]
    last.set_axis_off()
    cax = last.inset_axes([0.0, 0.0, 0.07, 1.0])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Power (dB)")
    axs[0, 2].set_xlabel("Time $t$ (ms)")
    fig.savefig(FIG / "calls.pdf", dpi=250)
    plt.close(fig)


# ------------------------------------------------------------------ figure 4: the numbers of the calls
def fig_numbers():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 3.3), layout="constrained",
                               gridspec_kw=dict(width_ratios=[1, 1], wspace=0.04))
    # a) duration against bandwidth
    df = np.logspace(2, 5.3, 50)
    for tb in (1, 10, 100, 1000):
        a.plot(df / 1e3, tb / df * 1e3, color=GREY, lw=0.6, ls="--")
        tl = 0.14e-3 if tb <= 10 else 28e-3
        a.text(tb / tl / 1e3, tl * 1e3, f"$T\\Delta f$ = {tb}", fontsize=7.5, color=GREY, ha="center", va="center",
               bbox=dict(fc="white", ec="none", pad=0.5))
    pts = [
        (r"$\it{E.\ fuscus}$, search", S["efusc"]["search"], TEAL, "o"),
        (r"$\it{E.\ fuscus}$, approach", S["efusc"]["approach"], TEAL, "s"),
        (r"$\it{M.\ daubentonii}$, search", S["mdaub"]["search"], TEAL, "^"),
    ]
    for lab, p, col, mk in pts:
        bw = (p["f"][1] - p["f"][0]) / 1e3
        T0, T1 = p["T"][0] * 1e3, p["T"][1] * 1e3
        a.plot([bw, bw], [T0, T1], color=col, lw=2.5, solid_capstyle="butt")
        a.plot(bw, np.sqrt(T0 * T1), mk, color=col, mec="white", ms=7, label=lab)
    a.plot(60, 2.5, "*", color=MAGENTA, ms=13, mec="white", label="eRTIS")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(1, 150)
    a.set_ylim(0.1, 40)
    a.set_xlabel(r"Bandwidth $\Delta f$ (kHz)")
    a.set_ylabel("Duration $T$ (ms)")
    a.set_title("a) Duration and Bandwidth")
    sec = a.secondary_xaxis("top", functions=(lambda x: C / (2 * np.maximum(x, 1e-3) * 1e3) * 1e3,
                                              lambda r: C / (2 * np.maximum(r, 1e-3) / 1e3) / 1e3))
    sec.set_xlabel(r"Range resolution $\Delta r$ (mm)")
    sec.set_xticks([100, 30, 10, 3])
    sec.set_xticklabels(["100", "30", "10", "3"])
    a.set_xticks([1, 3, 10, 30, 100])
    a.set_xticklabels(["1", "3", "10", "30", "100"])
    a.set_yticks([0.1, 0.3, 1, 3, 10, 30])
    a.set_yticklabels(["0.1", "0.3", "1", "3", "10", "30"])
    a.minorticks_off()

    # b) range windows
    rows = [
        (r"$\it{E.\ fuscus}$, search", S["efusc"]["search"]["T"], S["efusc"]["search"]["rate"], None),
        (r"$\it{E.\ fuscus}$, approach", S["efusc"]["approach"]["T"], S["efusc"]["approach"]["rate"], None),
        (r"$\it{E.\ fuscus}$, buzz", S["efusc"]["buzz"]["T"], (170, 170), None),
        (r"$\it{M.\ daubentonii}$, search", S["mdaub"]["search"]["T"], S["mdaub"]["search"]["rate"], None),
        (r"$\it{M.\ daubentonii}$, buzz", S["mdaub"]["buzz"]["T"], S["mdaub"]["buzz"]["rate"], None),
        ("eRTIS, one record", (rtis.CALL_T, rtis.CALL_T), None, None),
    ]
    rec_t = rtis.RECORD_BITS / rtis.F_PDM
    y = np.arange(len(rows))[::-1]
    for yi, (lab, T, rate, target) in zip(y, rows):
        col = MAGENTA if lab.startswith("eRTIS") else TEAL
        rmin = (C * T[1] / 2, C * T[0] / 2) if T else None        # blind zone: longest and shortest call
        rmax = (C / (2 * rate[1]), C / (2 * rate[0])) if rate else None   # unambiguous range: fastest and slowest
        if lab.startswith("eRTIS"):
            rmax = (C * (rec_t - rtis.CALL_T) / 2, C * (rec_t - rtis.CALL_T) / 2)   # the last echo must end inside the record (6.1)
        lo = rmin[0] if rmin else 0.005
        hi = rmax[0] if rmax else 60
        b.plot([lo, hi], [yi, yi], color=col, lw=7, solid_capstyle="butt", alpha=1.0 if (rmin and rmax) else 0.35)
        if rmin and rmin[1] < rmin[0]:
            b.plot([rmin[1], rmin[0]], [yi, yi], color=col, lw=2)
        if rmax and rmax[1] > rmax[0]:
            b.plot([rmax[0], rmax[1]], [yi, yi], color=col, lw=2)
        if target:
            b.plot([max(target[0], 0.006), target[1]], [yi - 0.33] * 2, color=INK, lw=1.2)
            b.plot([target[1]], [yi - 0.33], "|", color=INK, ms=6)
    b.set_xscale("log")
    b.set_xlim(0.02, 60)
    b.set_yticks(y)
    b.set_yticklabels([r[0] for r in rows])
    b.set_xlabel("Range $r$ (m)")
    b.set_title("b) The Range Window of Each Call")
    b.grid(axis="y", visible=False)
    b.set_ylim(-0.6, len(rows) - 0.4)
    # every row has both bounds, so the legend has no entry for an unknown bound
    hs = [plt.Line2D([], [], color=TEAL, lw=7), plt.Line2D([], [], color=TEAL, lw=2)]
    ls = ["window $cT/2 < r < cT_p/2$", "spread of the bound"]
    h1, l1 = a.get_legend_handles_labels()
    fig.legend(h1 + hs, l1 + ls, loc="outside lower center", ncol=3, **LEG)
    # an invisible top axis on b, as tall as the range-resolution axis of a, so that the two titles line up
    ghost = b.secondary_xaxis("top")
    ghost.set_xticks([1])
    ghost.set_xticklabels(["3"])
    ghost.tick_params(which="both", labelcolor="none", length=0)
    ghost.spines["top"].set_visible(False)
    ghost.set_xlabel(r"$\Delta r$", color="none")
    fig.savefig(FIG / "numbers.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ numbers for the text and the table
def numbers():
    num("apY", AP_Y * 1e3, "{:.0f}")
    num("apZ", AP_Z * 1e3, "{:.0f}")
    lamE = C / 50e3
    num("lamFifty", lamE * 1e3, "{:.1f}")
    num("dRErtis", C / (2 * 60e3) * 1e3, "{:.1f}")
    num("tbErtis", 60e3 * rtis.CALL_T, "{:.0f}")
    rec_t = rtis.RECORD_BITS / rtis.F_PDM
    num("recMs", rec_t * 1e3, "{:.1f}")
    num("recRange", C * (rec_t - rtis.CALL_T) / 2, "{:.1f}")   # r_max = c (T_rec - T) / 2, as in 6.1
    num("recRate", 1 / rec_t, "{:.0f}")
    num("blindErtis", C * rtis.CALL_T / 2 * 100, "{:.0f}")
    # sizes in wavelengths
    tags = (("efusc", "Ef"), ("mdaub", "Md"), ("rrouxi", "Rr"), ("rform", "Rf"))
    # the ranges over the four bats, for the text
    spans = [bats.SPAN_MM[k] * 1e-3 * F_CENTER[k] / C for k, _ in tags]
    ears = [LM[k]["ears"] for k, _ in tags]
    num("spanWlLo", min(spans), "{:.1f}")
    num("spanWlHi", max(spans), "{:.1f}")
    num("earsWlLo", min(e * F_CENTER[k] / C for e, (k, _) in zip(ears, tags)), "{:.1f}")
    num("earsWlHi", max(e * F_CENTER[k] / C for e, (k, _) in zip(ears, tags)), "{:.1f}")
    num("itdLo", min(ears) / C * 1e6, "{:.0f}")
    num("itdHi", max(ears) / C * 1e6, "{:.0f}")
    for k, tag in tags:
        lam = C / F_CENTER[k]
        num(f"fc{tag}", F_CENTER[k] / 1e3, "{:.0f}")
        num(f"lam{tag}", lam * 1e3, "{:.1f}")
        num(f"span{tag}", bats.SPAN_MM[k], "{:.0f}")
        num(f"spanWl{tag}", bats.SPAN_MM[k] * 1e-3 / lam, "{:.1f}")
        num(f"ears{tag}", LM[k]["ears"] * 1e3, "{:.1f}")
        num(f"earsWl{tag}", LM[k]["ears"] / lam, "{:.1f}")
        num(f"itd{tag}", LM[k]["ears"] / C * 1e6, "{:.0f}")
        if "nostrils" in LM[k]:
            num(f"nos{tag}", LM[k]["nostrils"] * 1e3, "{:.1f}")
            num(f"nosWl{tag}", LM[k]["nostrils"] / lam, "{:.2f}")
    num("halfLamRf", C / S["rform"]["cf"] / 2 * 1e3, "{:.1f}")
    num("halfLamRr", C / S["rrouxi"]["cf"] / 2 * 1e3, "{:.1f}")
    num("apYwlTwenty", AP_Y / (C / 20e3), "{:.0f}")
    num("apYwlEighty", AP_Y / (C / 80e3), "{:.0f}")
    # range resolution and time-bandwidth of the bat calls
    for tag, p in (("EfS", S["efusc"]["search"]), ("EfA", S["efusc"]["approach"]), ("Md", S["mdaub"]["search"])):
        bw = p["f"][1] - p["f"][0]
        num(f"dR{tag}", C / (2 * bw) * 1e3, "{:.1f}" if bw > 10e3 else "{:.0f}")
        num(f"tbLo{tag}", bw * p["T"][0], "{:.0f}")
        num(f"tbHi{tag}", bw * p["T"][1], "{:.0f}")
        num(f"bw{tag}", bw / 1e3, "{:.0f}")
    num("dRRf", C / (2 * (S["rform"]["fm"][1] - S["rform"]["fm"][0])) * 1e3, "{:.0f}")
    num("bwRf", (S["rform"]["fm"][1] - S["rform"]["fm"][0]) / 1e3, "{:.0f}")
    # range windows
    e = S["efusc"]
    num("blindEfSlo", C * e["search"]["T"][0] / 2, "{:.1f}")
    num("blindEfShi", C * e["search"]["T"][1] / 2, "{:.1f}")
    num("ambEfSlo", C / (2 * e["search"]["rate"][1]), "{:.0f}")
    num("ambEfShi", C / (2 * e["search"]["rate"][0]), "{:.0f}")
    num("blindEfAlo", C * e["approach"]["T"][0] / 2 * 100, "{:.0f}")
    num("blindEfAhi", C * e["approach"]["T"][1] / 2 * 100, "{:.0f}")
    num("ambEfAlo", C / (2 * e["approach"]["rate"][1]), "{:.1f}")
    num("ambEfAhi", C / (2 * e["approach"]["rate"][0]), "{:.1f}")
    num("blindEfBlo", C * e["buzz"]["T"][0] / 2 * 100, "{:.0f}")
    num("blindEfBhi", C * e["buzz"]["T"][1] / 2 * 100, "{:.0f}")
    num("ambEfB", C / (2 * 170) * 100, "{:.0f}")
    num("blindMdlo", C * 4e-3 / 2 * 100, "{:.0f}")
    num("blindMdhi", C * 5e-3 / 2 * 100, "{:.0f}")
    # source levels at 1 m
    num("slEfOne", S["efusc"]["sl_01"] - 20)
    num("slMdOne", S["mdaub"]["sl_01"] - 20)
    num("slMdLabOne", S["mdaub"]["sl_lab_01"] - 20)
    num("slRrOne", S["rrouxi"]["sl_01"] - 20)
    # P. discolor beam against the eRTIS
    num("pdiscF", bats.PDISC_BEAM["f"] / 1e3)
    num("halfErtisPdisc", ertis_half(bats.PDISC_BEAM["f"]), "{:.1f}")
    th = np.radians(np.linspace(0, 30, 30001))
    num("fullErtisPdisc", 2 * np.degrees(th[np.argmax(ertis_cut(bats.PDISC_BEAM["f"], th) < 2 ** -0.5)]), "{:.1f}")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    fig_message()
    fig_piston()
    fig_calls()
    fig_numbers()
    numbers()
    with open(FIG / "numbers.tex", "w", encoding="utf-8") as fh:
        for k, v in NUM.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(f"wrote {len(NUM)} numbers")


if __name__ == "__main__":
    main()
