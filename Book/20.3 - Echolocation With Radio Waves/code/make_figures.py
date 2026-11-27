"""Figures and numbers for book note 21.3, "Echolocation With Radio Waves". Writes figures/*.pdf and figures/numbers.tex.

  1. message.pdf   in units of the wavelength, the binaural radar is the bat: heads, matched-filter outputs, spectra
  2. ertf_bat.pdf  the ERTF of M. microtis at two frequencies (left and right), remade from the BEM data
     ertf_radar.pdf  the measured ERTF of the radar, replotted from Schouten and Steckel, T-RO 2019, Fig. 3b (rework_tro.py)
  3. spectral.pdf  template matching on the spectra of two receivers: patterns that change with frequency or not
  4. robot_radar.pdf  replotted from Schouten and Steckel, T-RO 2019, Figs. 8 and 9, as one 2 x 2 figure (rework_tro.py)
  5. arrays.pdf    the eRTIS and the virtual array of the TI cascade radar, layouts and point-spread functions

Data (all copied, read only sources named in the README):
  data/mmicr_head.npz   copied from Book/13.1 (Bat ERTF Meshes dataset, M. microtis, head pitched 20 deg nose up)
  data/mic_coordinates.mat  the eRTIS layout, copied from Book/12.1
  data/schouten2019tro_*.pdf  figure files of the T-RO paper, from Work/Documents/Papers/2018 - Schouten - IEEE TRAN/images
The TI antenna positions are copied from `2026 - TI Radar/tiradar/array.py` (commit a7db952), itself from TI's
module_param.m. The chirp profile is the default of `tiradar/config.py` of the same commit.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from scipy.signal import hilbert

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from laeap import disk, from_azel, laeap_xy  # noqa: E402
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, available, print_lines  # noqa: E402,F401

import rework_tro  # noqa: E402

FIG = HERE / "figures"
DATA = HERE / "data"
C = 343.0                 # speed of sound (m/s)
C0 = 299_792_458.0        # speed of light (m/s)
INK = "#252D32"
DEG = r"$^\circ$"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
NUM = {}
RNG = np.random.default_rng(213)

# ---- the four sensors of Table 1
BAT = dict(f1=80e3, f2=120e3, T=150e-6)           # M. microtis call, 120 to 80 kHz in 150 us (Schouten SPM 2019)
UWB = dict(fc=6e9, sig=0.25e-9, t0=0.75e-9, d=0.15)   # X2 pulse (T-RO 2019), receivers 15 cm apart (SPM 2019)
ERTIS = dict(f1=20e3, f2=80e3, T=2.5e-3)          # the book call
TI = dict(f_start=77e9, slope=79.0327e12, adc_start=6e-6, n=256, fs=8e6)   # tiradar default chirp


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


def sci(x):
    """A number for the text: plain between 0.01 and 1000, else a times ten to the b (math mode)."""
    if 0.01 <= abs(x) < 1000:
        return f"{x:.2f}" if x < 1 else f"{x:.0f}"
    b = int(np.floor(np.log10(abs(x))))
    return f"${x / 10 ** b:.0f} \\cdot 10^{{{b}}}$"


def legend_below(fig, handles, labels, ncol=4, y=-0.02):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **LEG)


# ------------------------------------------------------------------ signals
def bat_call(fs):
    T = BAT["T"]
    t = np.arange(int(round(T * fs))) / fs
    f = BAT["f2"] + (BAT["f1"] - BAT["f2"]) * t / T            # linear down sweep 120 -> 80 kHz
    return np.hanning(len(t)) * np.sin(2 * np.pi * np.cumsum(f) / fs)


def uwb_pulse(fs):
    t = np.arange(int(round(2 * UWB["t0"] * fs)) + 1) / fs
    return np.exp(-(t - UWB["t0"]) ** 2 / (2 * UWB["sig"] ** 2)) * np.sin(2 * np.pi * UWB["fc"] * t)


def spectrum(s, fs, n=1 << 16):
    S = np.abs(np.fft.rfft(s, n)) ** 2
    return np.fft.rfftfreq(n, 1 / fs), S / S.max()


def band10(f, P):
    """-10 dB band (lower, upper edge, Hz) of a power spectrum."""
    idx = np.flatnonzero(P >= 0.1)
    return f[idx[0]], f[idx[-1]]


def mf_envelope(s, fs):
    """Envelope of the autocorrelation (the matched-filter output for a point reflector), normalized, centered."""
    r = np.correlate(s, s, "full")
    e = np.abs(hilbert(r))
    lag = (np.arange(len(r)) - (len(s) - 1)) / fs
    return lag, e / e.max()


def width3(lag, e):
    idx = np.flatnonzero(e >= 10 ** (-3 / 20))
    return lag[idx[-1]] - lag[idx[0]]


# ------------------------------------------------------------------ bat head data
D = dict(np.load(DATA / "mmicr_head.npz"))
AZ, EL, FB = D["az"], D["el"], D["f"]                         # 5 deg grid [el, az, f], 20 to 160 kHz
LL, LR, LE = (D[k].astype(float) for k in ("lev_l", "lev_r", "lev_e"))
EAR_D = np.linalg.norm((D["ear_l"] - D["ear_r"])[1:])         # spacing of the ears along y (m)


# ------------------------------------------------------------------ 1. message
def fig_message():
    fsb, fsr = 4e6, 400e9
    sb, sr = bat_call(fsb), uwb_pulse(fsr)
    fb_, Pb = spectrum(sb, fsb)
    fr_, Pr = spectrum(sr, fsr)
    lo_b, hi_b = band10(fb_, Pb)
    lo_r, hi_r = band10(fr_, Pr)
    fcb, fcr = 100e3, UWB["fc"]
    lb, eb = mf_envelope(sb, fsb)
    lr, er = mf_envelope(sr, fsr)
    lam_b, lam_r = C / fcb, C0 / fcr

    fig = plt.figure(figsize=(10.4, 3.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1, 1], wspace=0.38)
    a, b, c = (fig.add_subplot(gs[i]) for i in range(3))
    # a) the two heads in units of lambda (top view, x up, y to the left)
    yb = np.array([D["ear_l"][1], D["ear_r"][1]]) / lam_b
    xb = np.array([D["ear_l"][0], D["ear_r"][0]]) / lam_b
    yr = np.array([UWB["d"] / 2, -UWB["d"] / 2]) / lam_r
    a.plot(-yb, xb, "o", color=MAGENTA, ms=7, zorder=4)
    a.plot(-yr, np.zeros(2), "s", color=TEAL, ms=7, mfc="none", mew=1.6, zorder=4)
    for yy, sgn in zip(yr, (1, -1)):
        th = np.radians(30) * sgn
        a.annotate("", xy=(-yy - 0.9 * np.sin(th), 0.9 * np.cos(th)), xytext=(-yy, 0),
                   arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.2))
    a.plot(0, 0, "^", color=INK, ms=7)
    a.set_xlim(-2.6, 2.6); a.set_ylim(-3.0, 1.6); a.set_aspect("equal")
    a.set_xticks(np.arange(-2, 3, 1)); a.set_xticklabels([str(v) for v in [2, 1, 0, -1, -2]])
    a.set_xlabel(r"Lateral position $y / \lambda$"); a.set_ylabel(r"Forward position $x / \lambda$")
    a.set_title("a) Heads in Wavelengths", fontsize=11)
    # b) matched-filter outputs in cycles of the center frequency
    b.plot(lb * fcb, 20 * np.log10(eb + 1e-12), color=MAGENTA, lw=1.6)
    b.plot(lr * fcr, 20 * np.log10(er + 1e-12), color=TEAL, lw=1.6, ls="--")
    b.set_xlim(-8, 8); b.set_ylim(-30, 2)
    b.set_xlabel(r"Delay $\tau \cdot f_c$ (cycles)"); b.set_ylabel("Matched-filter envelope (dB)")
    b.set_title("b) Matched-Filter Envelope", fontsize=11)
    # c) spectra over f / f_c
    c.plot(fb_ / fcb, 10 * np.log10(Pb + 1e-12), color=MAGENTA, lw=1.6)
    c.plot(fr_ / fcr, 10 * np.log10(Pr + 1e-12), color=TEAL, lw=1.6, ls="--")
    c.set_xlim(0.4, 1.6); c.set_ylim(-30, 2)
    c.set_xlabel(r"Frequency $f / f_c$"); c.set_ylabel("Power spectrum (dB)")
    c.set_title("c) Power Spectrum", fontsize=11)
    hs = [plt.Line2D([], [], color=MAGENTA, marker="o", lw=1.6),
          plt.Line2D([], [], color=TEAL, marker="s", mfc="none", lw=1.6, ls="--"),
          plt.Line2D([], [], color=INK, marker="^", lw=0)]
    legend_below(fig, hs, [r"bat ($M.\ microtis$), $f_c = 100$ kHz, $\lambda$ = %.1f mm" % (1e3 * lam_b),
                           r"UWB radar, $f_c = 6$ GHz, $\lambda$ = %.0f mm" % (1e3 * lam_r), "emitter"], ncol=3, y=-0.07)
    print_lines(fig).savefig(FIG / "message.pdf")
    plt.close(fig)

    num("lamBatMm", 1e3 * lam_b, "{:.2f}")
    num("lamUwbCm", 1e2 * lam_r, "{:.1f}")
    num("earBatMm", 1e3 * EAR_D, "{:.1f}")
    num("earBatLam", EAR_D / lam_b, "{:.1f}")
    num("earUwbLam", UWB["d"] / lam_r, "{:.1f}")
    num("bwBatLo", lo_b / 1e3); num("bwBatHi", hi_b / 1e3)
    num("bwUwbLo", lo_r / 1e9, "{:.2f}"); num("bwUwbHi", hi_r / 1e9, "{:.2f}")
    num("fracBat", (hi_b - lo_b) / fcb, "{:.2f}")
    num("fracUwb", (hi_r - lo_r) / fcr, "{:.2f}")
    num("mfBatCyc", width3(lb, eb) * fcb, "{:.1f}")
    num("mfUwbCyc", width3(lr, er) * fcr, "{:.1f}")
    num("mfBatUs", 1e6 * width3(lb, eb), "{:.0f}")
    num("mfUwbNs", 1e9 * width3(lr, er), "{:.2f}")
    num("pulseUwbCm", 1e2 * C0 * width3(lr, er) / 2, "{:.0f}")
    num("pulseBatMm", 1e3 * C * width3(lb, eb) / 2, "{:.1f}")
    num("itdUwbNs", 1e9 * UWB["d"] / C0, "{:.2f}")
    num("itdBatUs", 1e6 * EAR_D / C, "{:.0f}")
    return dict(lo_b=lo_b, hi_b=hi_b, lo_r=lo_r, hi_r=hi_r)


# ------------------------------------------------------------------ table 1 and the Doppler numbers
def table_numbers(bw):
    ti_T = TI["n"] / TI["fs"]
    ti_bw = TI["slope"] * ti_T
    ti_fc = TI["f_start"] + TI["slope"] * (TI["adc_start"] + ti_T / 2)
    rows = {
        "Bat": dict(c=C, fc=100e3, bw=bw["hi_b"] - bw["lo_b"], T=BAT["T"], v=5.0),
        "Uwb": dict(c=C0, fc=UWB["fc"], bw=bw["hi_r"] - bw["lo_r"], T=2 * UWB["t0"], v=1.0),
        "Ertis": dict(c=C, fc=50e3, bw=ERTIS["f2"] - ERTIS["f1"], T=ERTIS["T"], v=1.0),
        "Ti": dict(c=C0, fc=ti_fc, bw=ti_bw, T=ti_T, v=30.0),
    }
    for k, r in rows.items():
        lam = r["c"] / r["fc"]
        num(f"lam{k}", 1e3 * lam, "{:.1f}" if lam < 0.01 else "{:.0f}")
        num(f"dr{k}", 1e3 * r["c"] / (2 * r["bw"]), "{:.1f}" if r["c"] < 1e3 else "{:.0f}")
        num(f"rt{k}", 2 * 5 / r["c"] * (1e3 if r["c"] < 1e3 else 1e9), "{:.0f}" if r["c"] < 1e3 else "{:.0f}")
        dop = 2 * r["v"] / r["c"]
        num(f"tb{k}", sci(r["T"] * r["bw"]))
        num(f"v{k}", r["v"])
        num(f"dopTb{k}", sci(dop * r["T"] * r["bw"]))
        num(f"dop{k}", sci(dop))
    num("fcTiGHz", ti_fc / 1e9, "{:.1f}")
    num("bwTiGHz", ti_bw / 1e9, "{:.2f}")
    num("TTiUs", 1e6 * ti_T, "{:.0f}")
    num("bwUwbGHz", (bw["hi_r"] - bw["lo_r"]) / 1e9, "{:.1f}")
    num("bwBatkHz", (bw["hi_b"] - bw["lo_b"]) / 1e3)
    num("timeRatio", C0 / C / 1e3, "{:.0f}")
    num("dopplerShiftTi", 2 * 30 / (C0 / ti_fc) / 1e3, "{:.0f}")   # Doppler shift at 30 m/s (kHz)


# ------------------------------------------------------------------ 2. ERTF of the bat (remade) and the radar (cropped)
def fig_ertf():
    freqs = (80e3, 120e3)
    fig, axs = plt.subplots(2, 2, figsize=(4.6, 4.9), gridspec_kw=dict(wspace=0.04, hspace=0.16))
    for r_, f in enumerate(freqs):
        i = int(np.argmin(np.abs(FB - f)))
        el_ = LL[:, :, i] + LE[:, :, i]
        er_ = LR[:, :, i] + LE[:, :, i]
        m = max(el_.max(), er_.max())
        for c_, (E, side) in enumerate(((el_, "Left"), (er_, "Right"))):
            X, Y, img = from_azel((E - m).T, AZ, EL)
            im = disk(axs[r_, c_], X, Y, img, vmin=-40, vmax=0)
            # Jan, 20.3 v1: a clearly visible 30 deg grid (the default graticule of disk() is very faint)
            for v0 in (-60, -30, 0, 30, 60):
                t_ = np.linspace(-90, 90, 91)
                for px, py in (laeap_xy(np.full_like(t_, v0), t_), laeap_xy(t_, np.full_like(t_, v0))):
                    axs[r_, c_].plot(px, py, color="w", lw=0.6, alpha=0.85)
            axs[r_, c_].set_title(f"{side}, {f / 1e3:.0f} kHz", fontsize=10)
    cax = fig.add_axes([0.25, 0.04, 0.5, 0.025])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("ERTF (dB)", fontsize=9); cb.ax.tick_params(labelsize=8)
    print_lines(fig).savefig(FIG / "ertf_bat.pdf")
    plt.close(fig)
    # peak direction of the left ERTF over the band
    pk = []
    for f in (80e3, 100e3, 120e3):
        i = int(np.argmin(np.abs(FB - f)))
        E = LL[:, :, i] + LE[:, :, i]
        ie, ia = np.unravel_index(np.argmax(E), E.shape)
        pk.append((AZ[ia], EL[ie]))
    num("pkAzEighty", pk[0][0]); num("pkElEighty", pk[0][1])
    num("pkAzHundredTwenty", pk[2][0]); num("pkElHundredTwenty", pk[2][1])
    if available(DATA / "schouten2019tro_fig3_ertf.pdf"):
        rework_tro.ertf_radar(DATA / "schouten2019tro_fig3_ertf.pdf", FIG / "ertf_radar.pdf", CMAP, INK)


def crop_pdf(src, dst, rect):
    import pymupdf
    s = pymupdf.open(src)
    r = pymupdf.Rect(*rect)
    out = pymupdf.open()
    page = out.new_page(width=r.width, height=r.height)
    page.show_pdf_page(page.rect, s, 0, clip=r)
    out.save(dst)


def copy_pdf(src, dst):
    dst.write_bytes(src.read_bytes())


# ------------------------------------------------------------------ 3. spectral localization
def centers(X):
    return (0.25 * (X[1:, 1:] + X[:-1, 1:] + X[1:, :-1] + X[:-1, :-1])).reshape(-1, X.shape[-1])


def angle_between(az1, el1, az2, el2):
    a1, e1, a2, e2 = (np.radians(x) for x in (az1, el1, az2, el2))
    c = np.cos(e1) * np.cos(e2) * np.cos(a1 - a2) + np.sin(e1) * np.sin(e2)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


SEL = (FB >= BAT["f1"] - 1) & (FB <= BAT["f2"] + 1)
I_MID = int(np.argmin(np.abs(FB - 100e3)))


def ertf_db(frozen):
    """log magnitude ERTF of both receivers, [el, az, 2 F]. frozen: the pattern of 100 kHz at every frequency."""
    if frozen:
        el_ = np.repeat((LL + LE)[:, :, I_MID:I_MID + 1], SEL.sum(), 2)
        er_ = np.repeat((LR + LE)[:, :, I_MID:I_MID + 1], SEL.sum(), 2)
    else:
        el_, er_ = (LL + LE)[:, :, SEL], (LR + LE)[:, :, SEL]
    return np.concatenate([el_, er_], 2)


AZG, ELG = np.meshgrid(AZ, EL)
AZF, ELF = AZG.ravel(), ELG.ravel()
FRONT = np.cos(np.radians(ELF)) * np.cos(np.radians(AZF)) > 1e-6
AZC, ELC = np.meshgrid(0.5 * (AZ[1:] + AZ[:-1]), 0.5 * (EL[1:] + EL[:-1]))
AZC, ELC = AZC.ravel(), ELC.ravel()


def fov():
    E = ertf_db(False)
    P = 10 * np.log10(np.mean(10 ** (E / 10), 2))
    Pc = centers((P - P.max())[:, :, None])[:, 0]
    front = np.cos(np.radians(ELC)) * np.cos(np.radians(AZC)) > 0
    return front & (Pc > -20)


FOV = fov()


def localize(frozen, snr_db, runs=6):
    """Angular errors (deg) and solid-angle weights. Matching of the mean-removed log spectra of both receivers, the
    maximum a posteriori estimate with a flat prior and a scaled identity covariance (Schouten SPM 2019)."""
    E = ertf_db(frozen)
    T = E.reshape(-1, E.shape[2])[FRONT]
    T = T - T.mean(1, keepdims=True)
    amp = 10 ** (centers(E)[FOV] / 20)
    ref = np.max(10 ** (ertf_db(False) / 20))
    sig = ref / 10 ** (snr_db / 20)
    errs = []
    for _ in range(runs):
        n = (RNG.standard_normal(amp.shape) + 1j * RNG.standard_normal(amp.shape)) * sig / np.sqrt(2)
        y = 20 * np.log10(np.abs(amp + n))
        y = y - y.mean(1, keepdims=True)                 # the unknown reflector level drops out
        d2 = (y ** 2).sum(1)[:, None] - 2 * y @ T.T + (T ** 2).sum(1)[None, :]
        k = np.argmin(d2, 1)
        errs.append(angle_between(AZC[FOV], ELC[FOV], AZF[FRONT][k], ELF[FRONT][k]))
    e = np.concatenate(errs)
    w = np.tile(np.cos(np.radians(ELC[FOV])), runs)
    return e, w


def wmedian(e, w):
    o = np.argsort(e)
    cw = np.cumsum(w[o]) / w.sum()
    return e[o][np.searchsorted(cw, 0.5)]


def fig_spectral():
    snr0 = 30
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.6, 2.25), gridspec_kw=dict(wspace=0.35))
    cases = [(False, MAGENTA, "-", "bat ears"),
             (True, GREY, "--", "ears frozen at 100 kHz")]
    snrs = np.arange(0, 41, 5)
    for frozen, col, ls, _ in cases:
        e, w = localize(frozen, snr0)
        o = np.argsort(e)
        a.plot(e[o], 100 * np.cumsum(w[o]) / w.sum(), color=col, ls=ls, lw=1.8)
        med = wmedian(e, w)
        num("medFrozen" if frozen else "medBat", med, "{:.0f}" if med >= 10 else "{:.1f}")
        num("gtTwentyFrozen" if frozen else "gtTwentyBat", 100 * np.sum(w * (e > 20)) / w.sum())
        ms = [wmedian(*localize(frozen, s, runs=3)) for s in snrs]
        b.plot(snrs, ms, color=col, ls=ls, lw=1.8, marker="o", ms=4)
        if not frozen:
            num("medBatFortydB", ms[-1], "{:.1f}")
            num("medBatTendB", ms[2], "{:.0f}")
        else:
            num("medFrozenFortydB", ms[-1], "{:.0f}")
    a.set_xscale("log"); a.set_xlim(1, 100); a.set_ylim(0, 100)
    a.set_xlabel(r"Angular error ($^\circ$)"); a.set_ylabel("Share of the field of view (%)")
    a.set_title(f"a) Error CDF at {snr0} dB", fontsize=11)
    b.set_yscale("log"); b.set_ylim(1, 100)
    b.set_xlabel("Signal-to-noise ratio (dB)"); b.set_ylabel(r"Median angular error ($^\circ$)")
    b.set_title("b) Median Error Against Noise", fontsize=11)
    hs = [plt.Line2D([], [], color=c, ls=l, lw=1.8) for _, c, l, _ in cases]
    b.legend(hs, [lab for *_, lab in cases], loc="lower left", **LEG)
    fig.tight_layout()
    fig.savefig(FIG / "spectral.pdf")
    plt.close(fig)
    num("snrLoc", snr0)
    num("nFov", int(FOV.sum()))


# ------------------------------------------------------------------ 5. arrays
RX_POS_AZ = np.array([11, 12, 13, 14, 50, 51, 52, 53, 46, 47, 48, 49, 0, 1, 2, 3])
TX_POS_AZ = np.array([11, 10, 9, 32, 28, 24, 20, 16, 12, 8, 4, 0])
TX_POS_EL = np.array([6, 4, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
TI_DESIGN = 76.8e9


def ti_virtual():
    az = (TX_POS_AZ[:, None] + RX_POS_AZ[None, :]).ravel()
    el = np.repeat(TX_POS_EL, len(RX_POS_AZ))
    return az, el


def psf_line(py, f, theta, c):
    """|w^H v(theta)| / N on the horizon, delay-and-sum steered straight ahead."""
    ph = 2 * np.pi * f / c * np.outer(np.sin(np.radians(theta)), py)
    return np.abs(np.exp(1j * ph).mean(1))


def fig_arrays():
    m = scipy.io.loadmat(DATA / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    m = m - m.mean(0)
    vaz, vel = ti_virtual()
    ti_T = TI["n"] / TI["fs"]
    ti_fc = TI["f_start"] + TI["slope"] * (TI["adc_start"] + ti_T / 2)
    lam_ti = C0 / ti_fc
    half = C0 / TI_DESIGN / 2
    lam_e = C / 50e3
    row = np.unique(vaz[vel == 0])
    fig = plt.figure(figsize=(10.4, 3.3))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1, 1], wspace=0.25, hspace=0.75)
    a1, a2, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    a1.plot(-m[:, 0] / lam_e, m[:, 1] / lam_e, "o", color=TEAL, ms=4)
    a1.set_title(r"a) eRTIS, 32 Microphones, in $\lambda$ at 50 kHz", fontsize=10)
    yv = (vaz * half - (row.max() * half) / 2) / lam_ti
    a2.plot(-yv, vel * half / lam_ti, "s", color=MAGENTA, ms=2.5, mfc="none", mew=0.7)
    a2.set_title(r"b) TI Cascade, Virtual Array, in $\lambda$ at %.1f GHz" % (ti_fc / 1e9), fontsize=10)
    for ax in (a1, a2):
        ax.set_xlim(-24, 24); ax.set_aspect("equal")
        ax.set_xticks(np.arange(-20, 21, 10)); ax.set_xticklabels([str(-v) for v in np.arange(-20, 21, 10)])
        ax.set_ylabel(r"$z / \lambda$", fontsize=9); ax.tick_params(labelsize=8)
    a1.set_ylim(-4, 4); a2.set_ylim(-1.5, 4.5)
    a2.set_xlabel(r"$y / \lambda$", fontsize=9)
    th = np.linspace(-90, 90, 3601)
    py_ti = row * half
    Bti = psf_line(py_ti - py_ti.mean(), ti_fc, th, C0)
    fe = np.linspace(20e3, 80e3, 61)
    Be_bb = np.sqrt(np.mean([psf_line(m[:, 0], f, th, C) ** 2 for f in fe], 0))
    Be_50 = psf_line(m[:, 0], 50e3, th, C)
    b.plot(th, 20 * np.log10(Be_50 + 1e-9), color=GREY, lw=1.0, ls="--")
    b.plot(th, 20 * np.log10(Be_bb + 1e-9), color=TEAL, lw=1.6)
    b.plot(th, 20 * np.log10(Bti + 1e-9), color=MAGENTA, lw=1.2)
    b.set_xlim(-90, 90); b.set_ylim(-40, 2); b.set_xticks(np.arange(-90, 91, 30))
    b.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")"); b.set_ylabel(r"$B_{\psi_0}(\theta)$ (dB)")
    b.set_title(r"c) Point-Spread Functions on the Horizon", fontsize=11)
    hs = [plt.Line2D([], [], color=MAGENTA, lw=1.2), plt.Line2D([], [], color=TEAL, lw=1.6),
          plt.Line2D([], [], color=GREY, lw=1.0, ls="--")]
    legend_below(fig, hs, ["TI cascade, 86 virtual elements, one frequency", "eRTIS, 20 to 80 kHz",
                           "eRTIS, 50 kHz only"], ncol=3, y=-0.07)
    fig.savefig(FIG / "arrays.pdf")
    plt.close(fig)

    def bw3(B):
        i0 = len(th) // 2
        k = np.flatnonzero(20 * np.log10(B[i0:]) < -3)[0]
        return 2 * th[i0 + k]
    num("bwTi", bw3(Bti), "{:.1f}")
    num("bwErtis", bw3(Be_bb), "{:.0f}")
    num("apErtisLam", (m[:, 0].max() - m[:, 0].min()) / lam_e, "{:.1f}")
    num("apErtisMm", 1e3 * (m[:, 0].max() - m[:, 0].min()))
    num("apTiLam", (py_ti.max() - py_ti.min()) / lam_ti, "{:.0f}")
    num("apTiCm", 1e2 * (py_ti.max() - py_ti.min()), "{:.1f}")
    num("spTiLam", half / lam_ti, "{:.2f}")
    num("nVirt", len(vaz))
    num("nRow", len(row))


def write_numbers():
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(NUM.items())]
    (FIG / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    plt.rcParams["text.usetex"] = False
    bw = fig_message()
    table_numbers(bw)
    fig_ertf()
    lay = dict(SD=MAGENTA, CF=TEAL, OA=AMBER, CA=GREY, CD=INK)
    names = dict(SD="straight drive (SD)", CF="corridor following (CF)", OA="obstacle avoidance (OA)",
                 CA="collision avoidance (CA)", CD="collision detection (CD)")
    src = (DATA / "schouten2019tro_fig8_behaviors.pdf", DATA / "schouten2019tro_fig9_slam.pdf")
    if available(*src):
        rework_tro.robot(rework_tro.robot_data(*src), FIG / "robot_radar.pdf", lay, names, (GREY, INK, MAGENTA))
    fig_spectral()
    write_numbers()


if __name__ == "__main__":
    main()
