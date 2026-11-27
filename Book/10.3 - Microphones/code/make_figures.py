"""Figures and numbers for book note 5.3, "Microphones: MEMS, Condenser and the Very Small".
Writes figures/*.pdf and figures/numbers.tex.

Built up from simple to complex:
  1. message: modeled responses of three microphone types, their directivity at 80 kHz by size, and the measured
     drop of the noise after delay-and-sum against the number of eRTIS microphones used (real data),
  2. port: the Helmholtz resonance of a MEMS port and front cavity, and how the PCB hole moves it into the band,
  3. noise: why an A-weighted datasheet SNR says little about the noise in the sonar band,
  4. matching: phase and gain spread of toleranced MEMS parts, and the sidelobe floor it adds to a ULA,
  5. small: microphones drawn to scale against the wavelength, and ka against frequency,
  6. calib: relative calibration of a 32-element ULA from one common broadside call,
  7. ertis: the real eRTIS microphones (32 x Knowles SPH0641LU4H-1), recorded with the emitter off: layout, noise
     spectrum and the noise reduction by delay-and-sum.

All microphone models are lumped (second-order) models with parameters chosen by hand to be plausible. They are not
datasheet values of a particular part, and the text says so. The real data are read (read-only) from
"Book/10.4 - From One Bit at 4.5 MHz to 450 kHz/data/pdm_noise_2026-10-31" (Jan's recording of 2026-10-31). The cross-spectral
matrices computed from it are cached in results/ertis_noise.npz.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from scipy import signal, special

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
RES = HERE / "results"
ROOT = HERE.parents[1]
PDM = ROOT / "Book" / "10.4 - From One Bit at 4.5 MHz to 450 kHz" / "data" / "pdm_noise_2026-10-31"
C = 343.0
INK = "#252D32"
BAND = (20e3, 80e3)
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)
NUM = {}
rng = np.random.default_rng(5)


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


def shade(ax, lo=BAND[0], hi=BAND[1]):
    ax.axvspan(lo / 1e3, hi / 1e3, color="#eeeeee", zorder=0, lw=0)


def db(x):
    return 20 * np.log10(np.abs(x))


def legend_below(fig, handles, labels, ncol=4, y=0.0):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **LEG)


# ------------------------------------------------------------------ microphone models
def second_order(f, f0, Q):
    """Second-order low-pass resonance, 1 at low frequency (stiffness-controlled diaphragm, or port and cavity)."""
    x = f / f0
    return 1.0 / (1 - x ** 2 + 1j * x / Q)


# MEMS port and front cavity (chosen to be plausible, not a datasheet): port radius, package port length, PCB hole
A_P = 0.30e-3          # port radius a_p (m)
T_PKG = 0.30e-3        # port length through the package (m)
T_PCB = 1.6e-3         # PCB thickness (m), the hole in the PCB lengthens the port
VOL = 0.25e-9          # front cavity volume (m^3), 0.25 mm^3
Q_H = 3.0              # quality factor of the port resonance (losses lumped)
F_DIA_MEMS = 120e3     # diaphragm resonance of the MEMS element
F_DIA_COND = 140e3     # diaphragm resonance of the small measurement condenser model
F_PIEZO, Q_PIEZO = 40e3, 15.0


def f_helmholtz(a_p=A_P, t_p=T_PKG + T_PCB, vol=VOL):
    """Helmholtz resonance of a port of radius a_p and length t_p (with end corrections) in front of a cavity."""
    return C / (2 * np.pi) * np.sqrt(np.pi * a_p ** 2 / (vol * (t_p + 1.7 * a_p)))


def mems(f, a_p=A_P, t_p=T_PKG + T_PCB, vol=VOL, q=Q_H):
    return second_order(f, f_helmholtz(a_p, t_p, vol), q) * second_order(f, F_DIA_MEMS, 0.7)


def condenser(f):
    return second_order(f, F_DIA_COND, 0.7)


def piezo(f):
    return second_order(f, F_PIEZO, Q_PIEZO)


def piston(zeta, a, f):
    """Receive directivity of a circular face of radius a in a baffle, |2 J1(x)/x| with x = 2 pi a sin(zeta) / lambda."""
    x = 2 * np.pi * f / C * a * np.sin(zeta)
    x = np.where(np.abs(x) < 1e-9, 1e-9, x)
    return np.abs(2 * special.j1(x) / x)


SIZES = [("MEMS port, 0.6 mm", 0.30e-3, MAGENTA), ("1/8 inch, 3.2 mm", 3.175e-3 / 2, TEAL),
         ("1/4 inch, 6.4 mm", 6.35e-3 / 2, AMBER), ("1/2 inch, 12.7 mm", 12.7e-3 / 2, GREY)]


# ------------------------------------------------------------------ real eRTIS data
def ertis_noise():
    """Cross-spectral matrices of the 32 real microphones (emitter off), decimated to 450 kHz. Cached."""
    cache = RES / "ertis_noise.npz"
    if cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in d}
    RES.mkdir(exist_ok=True)
    w = np.load(PDM / "pdm_emitter_off_2s_uint32.npy")
    sos = signal.butter(6, 100e3, fs=4.5e6, output="sos")      # the decimator of Note 3 (Butterworth, 6th order)
    X = np.empty((32, len(w) // 10 + (len(w) % 10 > 0)), np.float32)
    for ch in range(32):
        x = ((w >> np.uint32(ch)) & np.uint32(1)).astype(np.float32) * 2 - 1           # +-1 full scale
        X[ch] = signal.sosfilt(sos, x)[::10]
    fs = 450e3
    nper = 1024
    win = signal.windows.hann(nper, sym=False)
    f, _, Z = signal.stft(X.astype(np.float64), fs=fs, window=win, nperseg=nper, noverlap=nper // 2,
                          boundary=None, padded=False, axis=-1)
    Z = Z * np.sum(win) * np.sqrt(2 / (fs * np.sum(win ** 2)))  # one-sided PSD scaling (FS^2/Hz)
    keep = f <= 125e3
    Zk = Z[:, keep, :]
    R = np.einsum("ift,jft->fij", Zk, Zk.conj()) / Zk.shape[-1]
    p = scipy.io.loadmat(PDM / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    out = dict(f=f[keep], R=R.astype(np.complex64), pos=p)
    np.savez_compressed(cache, **out)
    return out


def das_noise(R, f, pos, idx, dirs):
    """Noise power after delay-and-sum with the microphones idx, relative to the mean noise of one microphone,
    integrated over the band and averaged over the steering directions dirs [(theta, phi)], in dB."""
    band = (f >= BAND[0]) & (f <= BAND[1])
    num_, den = 0.0, 0.0
    py, pz = pos[idx, 0], pos[idx, 1]
    for k in np.where(band)[0]:
        Rk = R[k][np.ix_(idx, idx)]
        den += np.real(np.trace(Rk)) / len(idx)
        lam = C / f[k]
        acc = 0.0
        for th, ph in dirs:
            v = np.exp(1j * 2 * np.pi / lam * (np.sin(th) * np.cos(ph) * py + np.sin(ph) * pz))
            wv = v / len(idx)
            acc += np.real(wv.conj() @ Rk @ wv)
        num_ += acc / len(dirs)
    return 10 * np.log10(num_ / den)


def steer_dirs(n=40, seed=3):
    """Random directions in the frontal hemisphere within 60 degrees of the axis (fixed seed)."""
    r = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        th, ph = r.uniform(-np.pi / 3, np.pi / 3, 2)
        if np.arccos(np.cos(th) * np.cos(ph)) < np.pi / 3:
            out.append((th, ph))
    return out


# ------------------------------------------------------------------ figure 1: the message
def fig_message(E):
    f = np.logspace(3, np.log10(150e3), 600)
    fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.0))
    a, b, c = axs
    shade(a)
    a.semilogx(f / 1e3, db(mems(f)), color=MAGENTA, label="MEMS on a 1.6 mm PCB (model)")
    a.semilogx(f / 1e3, db(condenser(f)), color=TEAL, label="small measurement condenser (model)")
    a.semilogx(f / 1e3, db(piezo(f)), color=GREY, label="resonant piezo, 40 kHz (model)")
    a.set_xlim(1, 150)
    a.set_ylim(-30, 30)
    a.set_xticks([1, 10, 20, 50, 100])
    a.set_xticklabels(["1", "10", "20", "50", "100"])
    a.set_xlabel("Frequency $f$ (kHz)")
    a.set_ylabel("Sensitivity re 1 kHz (dB)")
    a.set_title("a) Sensitivity Against Frequency", loc="left", fontsize=10)

    z = np.radians(np.linspace(0, 90, 361))
    for lab, rad, col in SIZES:
        b.plot(np.degrees(z), db(piston(z, rad, 80e3)), color=col, label=lab)
    b.set_xlim(0, 90)
    b.set_ylim(-40, 2)
    b.set_xticks([0, 30, 60, 90])
    b.set_xlabel(r"Off-axis angle $\zeta$ ($^\circ$)")
    b.set_ylabel(r"$B_{\mathrm{mic}}(\zeta)$ at 80 kHz (dB)")
    b.set_title("b) Directivity at 80 kHz", loc="left", fontsize=10)

    # measured: noise after delay-and-sum against the number of microphones used
    R, fr, pos = E["R"], E["f"], E["pos"] - E["pos"].mean(0)
    dirs = steer_dirs(40)
    Ns = [1, 2, 4, 8, 16, 32]
    res = []
    for n in Ns:
        draws = 1 if n == 32 else 6
        vals = [das_noise(R, fr, pos, np.sort(rng.choice(32, n, replace=False)), dirs) for _ in range(draws)]
        res.append((np.mean(vals), np.min(vals), np.max(vals)))
    res = np.array(res)
    nn = np.array(Ns)
    c.semilogx(nn, -10 * np.log10(nn), "--", color=GREY, lw=1.2, label=r"uncorrelated noise, $-10\log_{10} N$")
    c.errorbar(nn, res[:, 0], yerr=[res[:, 0] - res[:, 1], res[:, 2] - res[:, 0]], fmt="o", ms=4,
               color=MAGENTA, capsize=2, label="measured, eRTIS, 20 to 80 kHz")
    c.set_xticks(Ns)
    c.set_xticklabels([str(n) for n in Ns])
    c.minorticks_off()
    c.set_xlabel("Number of microphones $N$")
    c.set_ylabel("Noise after delay-and-sum (dB)")
    c.set_title("c) Noise After Delay-and-Sum", loc="left", fontsize=10)
    fig.tight_layout(w_pad=1.6)
    h, l = [], []
    for ax in axs:
        hh, ll = ax.get_legend_handles_labels()
        h += hh
        l += ll
    legend_below(fig, h, l, ncol=3, y=0.02)
    print_lines(fig).savefig(FIG / "message.pdf")
    plt.close(fig)
    num("dasThirtyTwo", -res[-1, 0], "{:.1f}")
    num("idealThirtyTwo", 10 * np.log10(32), "{:.1f}")
    num("dasDevMax", np.max(np.abs(res[:, 0] + 10 * np.log10(nn))), "{:.1f}")
    fhm = f_helmholtz()
    num("fHmems", fhm / 1e3, "{:.0f}")
    num("peakMems", np.max(db(mems(f))), "{:.0f}")
    num("piezoPeak", np.max(db(piezo(f))), "{:.0f}")
    k = np.argmin(np.abs(f - 80e3))
    num("condAtEighty", db(condenser(f[k])), "{:.1f}")
    for lab, rad, _ in SIZES:
        key = {"MEMS": "Port", "1/8": "Eighth", "1/4": "Quarter", "1/2": "Half"}[lab.split(" ")[0]]
        num("ka" + key, 2 * np.pi * 80e3 / C * rad, "{:.1f}")
        num("dirThirty" + key, round(float(db(piston(np.radians(30), rad, 80e3)))) + 0, "{:.0f}")


# ------------------------------------------------------------------ figure 2: port and cavity
def fig_port():
    f = np.logspace(np.log10(5e3), np.log10(150e3), 600)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.0))
    shade(a)
    for tpcb, col in zip([0.0, 0.8e-3, 1.6e-3, 2.4e-3], [MAGENTA, TEAL, AMBER, GREY]):
        a.semilogx(f / 1e3, db(mems(f, t_p=T_PKG + tpcb)), color=col,
                   label=f"PCB {tpcb * 1e3:.1f} mm" if tpcb > 0 else "no PCB hole")
    a.set_xlim(5, 150)
    a.set_ylim(-30, 15)
    a.set_xticks([5, 10, 20, 50, 100])
    a.set_xticklabels(["5", "10", "20", "50", "100"])
    a.set_xlabel("Frequency $f$ (kHz)")
    a.set_ylabel("Sensitivity re 1 kHz (dB)")
    a.set_title("a) Sensitivity Against Board Thickness", loc="left", fontsize=10)

    t = np.linspace(0.2e-3, 3e-3, 200)
    b.axhspan(BAND[0] / 1e3, BAND[1] / 1e3, color="#eeeeee", zorder=0, lw=0)
    for ap, col in zip([0.4e-3, 0.3e-3, 0.2e-3], [MAGENTA, TEAL, GREY]):
        b.plot(t * 1e3, f_helmholtz(a_p=ap, t_p=t) / 1e3, color=col, label=f"port radius {ap * 1e3:.1f} mm")
    b.set_xlabel("Port length $t_p$ (mm)")
    b.set_ylabel("$f_H$ (kHz)")
    b.set_ylim(0, 120)
    b.set_title("b) Helmholtz Frequency", loc="left", fontsize=10)
    a.legend(loc="lower left", **LEG)
    b.legend(loc="upper right", **LEG)
    fig.tight_layout(w_pad=2)
    print_lines(fig).savefig(FIG / "port.pdf")
    plt.close(fig)
    num("fHnoPcb", f_helmholtz(t_p=T_PKG) / 1e3)
    num("fHpcb", f_helmholtz(t_p=T_PKG + T_PCB) / 1e3)
    num("fHthick", f_helmholtz(t_p=T_PKG + 2.4e-3) / 1e3)
    num("apMm", A_P * 1e3, "{:.1f}")
    num("tPkgMm", T_PKG * 1e3, "{:.1f}")
    num("tPcbMm", T_PCB * 1e3, "{:.1f}")
    num("volMm", VOL * 1e9, "{:.2f}")
    num("QH", Q_H, "{:.0f}")
    num("fDiaMems", F_DIA_MEMS / 1e3)
    num("fDiaCond", F_DIA_COND / 1e3)


# ------------------------------------------------------------------ figure 3: noise and A-weighting
def a_weight(f):
    """IEC 61672 A-weighting (dB). Defined up to 20 kHz, extrapolated beyond."""
    f2 = f ** 2
    ra = 12194 ** 2 * f2 ** 2 / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2))
    return 20 * np.log10(ra) + 2.0


def fig_noise():
    f = np.linspace(10, 150e3, 300000)
    df = f[1] - f[0]
    wA = 10 ** (a_weight(f) / 10)
    audio = f <= 20e3
    band = (f >= BAND[0]) & (f <= BAND[1])
    snr_a = 60.0                                   # example datasheet value, dB(A)
    ein_a = 94.0 - snr_a                           # dB(A) SPL
    pref2 = (20e-6) ** 2
    curves = {}
    for name, H in [("mems", mems(f)), ("cond", condenser(f))]:
        shape = 1 / np.abs(H) ** 2                 # electronic noise, flat at the output, referred to the input
        n0 = pref2 * 10 ** (ein_a / 10) / np.sum(shape[audio] * wA[audio] * df)
        dens = n0 * shape
        curves[name] = dens
        num("band" + name.capitalize(), 10 * np.log10(np.sum(dens[band] * df) / pref2), "{:.0f}")
        num("audio" + name.capitalize(), 10 * np.log10(np.sum(dens[audio] * df) / pref2), "{:.0f}")
    # where the MEMS model is the quieter one in the sonar band (around its port resonance), Fable review Part 4
    dd = 10 * np.log10(curves["mems"] / curves["cond"])
    quiet = band & (dd < 0)
    num("memsQuietLo", f[quiet].min() / 1e3, "{:.0f}")
    num("memsQuietHi", f[quiet].max() / 1e3, "{:.0f}")
    num("memsDip", -dd[band].min(), "{:.0f}")
    num("bandDiff", float(NUM["bandMems"]) - float(NUM["bandCond"]), "{:.0f}")
    enbw = np.sum(wA[audio] * df)
    num("enbwA", enbw / 1e3, "{:.1f}")
    num("bandOverA", 10 * np.log10(60e3 / enbw), "{:.1f}")
    num("snrA", snr_a)
    num("einA", ein_a)
    num("aAtTwenty", a_weight(np.array([20e3]))[0], "{:.1f}")

    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.0))
    fl = np.logspace(1, np.log10(150e3), 800)
    shade(a)
    m = fl <= 20e3
    a.semilogx(fl[m] / 1e3, a_weight(fl[m]), color=INK, label="A-weighting")
    a.semilogx(fl[~m] / 1e3, a_weight(fl[~m]), ":", color=INK, label="A-weighting, extrapolated")
    a.set_xlim(0.01, 150)
    a.set_ylim(-60, 5)
    a.set_xticks([0.01, 0.1, 1, 10, 100])
    a.set_xticklabels(["0.01", "0.1", "1", "10", "100"])
    a.set_xlabel("Frequency $f$ (kHz)")
    a.set_ylabel("Weight (dB)")
    a.set_title("a) A-Weighting", loc="left", fontsize=10)
    shade(b)
    sel = slice(None, None, 50)
    b.semilogx(f[sel] / 1e3, 10 * np.log10(curves["mems"][sel] / pref2), color=MAGENTA,
               label="MEMS (model), referred to the input")
    b.semilogx(f[sel] / 1e3, 10 * np.log10(curves["cond"][sel] / pref2), color=TEAL,
               label="condenser (model), referred to the input")
    b.set_xlim(0.1, 150)
    b.set_ylim(-20, 40)
    b.set_xticks([0.1, 1, 10, 100])
    b.set_xticklabels(["0.1", "1", "10", "100"])
    b.set_xlabel("Frequency $f$ (kHz)")
    b.set_ylabel(r"$\Phi_n(f)$ (dB re (20 $\mu$Pa)$^2$/Hz)")
    b.set_title("b) Equivalent Input Noise", loc="left", fontsize=10)
    fig.tight_layout(w_pad=2)
    ha, la = a.get_legend_handles_labels()
    hb, lb = b.get_legend_handles_labels()
    legend_below(fig, ha + hb, la + lb, ncol=2, y=0.02)
    print_lines(fig).savefig(FIG / "noise.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ figure 4: matching
SIG_A, SIG_V, SIG_Q = 0.03, 0.05, 0.10           # relative tolerances of port radius, volume and Q (chosen)


def toleranced(n, f):
    a_p = A_P * (1 + SIG_A * rng.standard_normal(n))
    vol = VOL * (1 + SIG_V * rng.standard_normal(n))
    q = Q_H * (1 + SIG_Q * rng.standard_normal(n))
    g = 10 ** (0.5 * rng.standard_normal(n) / 20)   # broadband sensitivity spread, 0.5 dB rms (chosen)
    H = np.array([g[i] * mems(f, a_p=a_p[i], vol=vol[i], q=q[i]) for i in range(n)])
    return H, f_helmholtz(a_p=a_p, vol=vol)


def sidelobe_floor(N, sig, trials=400):
    """Mean added power (re the error-free main lobe) of a ULA with random phase errors, over the sidelobe region."""
    u = np.linspace(-1, 1, 801)
    u = u[np.abs(u) > 4 / N]
    i = np.arange(N) - (N - 1) / 2
    Vu = np.exp(1j * np.pi * np.outer(i, u))          # d = lambda / 2, broadside look
    B0 = np.abs(Vu.sum(0) / N) ** 2
    acc = 0.0
    for _ in range(trials):
        e = np.exp(1j * sig * rng.standard_normal(N))
        acc += np.mean(np.abs((e @ Vu) / N) ** 2 - B0)
    return acc / trials


def fig_matching():
    f = np.linspace(5e3, 120e3, 800)
    H, fh = toleranced(400, f)
    rel = H / H.mean(0)
    ph = np.degrees(np.std(np.angle(rel), 0))
    gn = np.std(db(rel), 0)
    fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.0))
    a, b, c = axs
    shade(a)
    a.plot(f / 1e3, ph, color=MAGENTA)
    a.axvline(np.mean(fh) / 1e3, color=INK, ls=":", lw=1)
    a.set_xlabel("Frequency $f$ (kHz)")
    a.set_ylabel(r"$\sigma_\delta$ ($^\circ$)")
    a.set_xlim(5, 120)
    a.set_title("a) Phase Spread", loc="left", fontsize=10)
    shade(b)
    b.plot(f / 1e3, gn, color=TEAL)
    b.axvline(np.mean(fh) / 1e3, color=INK, ls=":", lw=1)
    b.set_xlabel("Frequency $f$ (kHz)")
    b.set_ylabel(r"$\sigma_g$ (dB)")
    b.set_xlim(5, 120)
    b.set_title("b) Gain Spread", loc="left", fontsize=10)

    sig = np.radians(np.array([1, 2, 5, 10, 20, 30]))
    sg = np.radians(np.linspace(0.5, 32, 100))
    for N, col in [(8, GREY), (32, MAGENTA), (128, TEAL)]:
        sim = [sidelobe_floor(N, s) for s in sig]
        c.semilogx(np.degrees(sg), 10 * np.log10((1 - np.exp(-sg ** 2)) / N), color=col, lw=1)
        c.semilogx(np.degrees(sig), 10 * np.log10(sim), "o", ms=4, color=col, label=f"$N = {N}$")
    c.set_xlabel(r"Phase error $\sigma_\delta$ ($^\circ$)")
    c.set_ylabel("Added sidelobe floor (dB)")
    c.set_xticks([1, 2, 5, 10, 20, 30])
    c.set_xticklabels(["1", "2", "5", "10", "20", "30"])
    c.minorticks_off()
    c.set_title("c) Sidelobe Floor", loc="left", fontsize=10)
    h, l = c.get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=INK, lw=1))
    l.append("theory")
    c.legend(h, l, loc="lower right", **LEG)
    fig.tight_layout(w_pad=1.6)
    # the figure was cut in the style pass of 2026-11-24, only its numbers are used in the text
    plt.close(fig)
    num("fHspread", 100 * np.std(fh) / np.mean(fh), "{:.1f}")
    num("phaseMax", ph.max(), "{:.0f}")
    k20 = np.argmin(np.abs(f - 20e3))
    num("phaseTwenty", ph[k20], "{:.0f}")
    num("gainMax", gn.max(), "{:.1f}")
    num("gainLow", gn[0], "{:.1f}")
    num("sigA", 100 * SIG_A)
    num("sigV", 100 * SIG_V)
    num("sigQ", 100 * SIG_Q)
    num("floorTen", 10 * np.log10((1 - np.exp(-np.radians(10) ** 2)) / 32), "{:.0f}")
    num("floorMax", 10 * np.log10((1 - np.exp(-np.radians(ph.max()) ** 2)) / 32), "{:.0f}")


# ------------------------------------------------------------------ figure 5: the very small
def fig_small():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.1), gridspec_kw=dict(width_ratios=[1.25, 1]))
    x0 = 0.0
    for lab, rad, col in SIZES[::-1]:
        r = rad * 1e3
        a.add_patch(plt.Circle((x0 + r, 0), r, facecolor=col, alpha=0.35, edgecolor=col, lw=1.2))
        name = lab.split(",")[0]
        if name.startswith("MEMS"):
            a.text(x0 + r, 1.2, "MEMS\nport", ha="center", va="bottom", fontsize=8)
        else:
            a.text(x0 + r, -r - 0.8, name, ha="center", va="top", fontsize=8)
        x0 += 2 * r + 2.6
    for k, (lab, L) in enumerate([("$\\lambda$ at 20 kHz", C / 20e3 * 1e3), ("$\\lambda$ at 80 kHz", C / 80e3 * 1e3),
                                  ("$\\lambda/2$ at 80 kHz", C / 160e3 * 1e3), ("3.4 mm, pitch of six MEMS parts (2017)", 3.4)]):
        y = 9.5 + 2.6 * k
        a.plot([0, L], [y, y], color=INK, lw=2, solid_capstyle="butt")
        a.text(L + 0.6, y, lab, va="center", fontsize=8)
    a.set_xlim(-0.5, 32)
    a.set_ylim(-11, 19.5)
    a.set_aspect("equal")
    a.set_xlabel("Size (mm)")
    a.set_yticks([])
    a.grid(False)
    a.spines["left"].set_visible(False)
    a.set_title("a) To Scale", loc="left", fontsize=10)

    f = np.linspace(1e3, 100e3, 400)
    shade(b)
    for lab, rad, col in SIZES:
        b.plot(f / 1e3, 2 * np.pi * f / C * rad, color=col, label=lab)
    b.axhline(1, color=INK, ls=":", lw=1)
    b.set_ylim(0, 6)
    b.set_xlim(0, 100)
    b.set_xlabel("Frequency $f$ (kHz)")
    b.set_ylabel(r"$\xi = \frac{2\pi}{\lambda} \cdot a$")
    b.set_title("b) Size Against Wavelength", loc="left", fontsize=10)
    fig.tight_layout(w_pad=2)
    hb, lb = b.get_legend_handles_labels()
    legend_below(fig, hb, lb, ncol=4, y=0.02)
    fig.savefig(FIG / "small.pdf")
    plt.close(fig)
    num("lamEighty", C / 80e3 * 1e3, "{:.1f}")
    num("lamTwenty", C / 20e3 * 1e3, "{:.1f}")
    num("halfLamEighty", C / 160e3 * 1e3, "{:.1f}")
    num("halfLamFifty", C / 100e3 * 1e3, "{:.1f}")


# ------------------------------------------------------------------ figure 6: relative calibration
def hfm_spectrum(f, T=2.5e-3, f0=80e3, f1=20e3, fs=450e3):
    n = int(round(4 * T * fs))
    t = np.arange(n) / fs
    b = (1 / f1 - 1 / f0) / T
    tt = np.clip(t, 0, T)
    r = 0.05 * T
    a = np.clip(t / r, 0, 1) * np.clip((T - t) / r, 0, 1)
    a = np.where(t > T, 0, a)
    env = np.where(a < 1, 0.5 - 0.5 * np.cos(np.pi * a), 1.0)
    s = env * np.cos(2 * np.pi / b * np.log1p(b * f0 * tt))
    S = np.fft.rfft(s)
    fr = np.fft.rfftfreq(n, 1 / fs)
    return np.interp(f, fr, np.abs(S))


def fig_calib():
    N = 32
    f = np.linspace(15e3, 90e3, 600)
    H, fh = toleranced(N, f)
    Sb = hfm_spectrum(f)
    Sb = Sb / Sb.max()
    K = 20                                             # pings averaged
    snr_db = 40.0                                      # per microphone, at the peak of the call spectrum
    noise = 10 ** (-snr_db / 20)
    est = np.zeros_like(H)
    for _ in range(K):
        Y = H * Sb + noise * (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape)) / np.sqrt(2)
        est += Y / K
    rel_true = H / H.mean(0)
    rel_est = est / est.mean(0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.0))
    shade(a)
    for i, col in zip([np.argmax(fh), np.argmin(fh), np.argsort(fh)[N // 2]], [MAGENTA, TEAL, AMBER]):
        a.plot(f / 1e3, np.degrees(np.angle(rel_true[i])), color=col, lw=1.2)
        a.plot(f[::12] / 1e3, np.degrees(np.angle(rel_est[i, ::12])), "o", ms=2.5, color=col)
    a.set_xlim(15, 90)
    a.set_xlabel("Frequency $f$ (kHz)")
    a.set_ylabel(r"Phase of $\hat H_{M_i} / \langle H_M \rangle$ ($^\circ$)")
    a.set_title("a) Three Microphones, Estimated", loc="left", fontsize=10)

    k = np.argmin(np.abs(f - np.mean(fh)))
    fk = f[k]
    lam = C / fk
    d = C / 160e3                                      # lambda/2 at 80 kHz
    py = (np.arange(N) - (N - 1) / 2) * d
    th = np.radians(np.linspace(-90, 90, 721))
    Vt = np.exp(1j * 2 * np.pi / lam * np.outer(py, np.sin(th)))
    w0 = np.ones(N) / N                                # broadside look
    hk = rel_true[:, k]
    ideal = np.abs(w0 @ Vt)
    raw = np.abs(w0 @ (hk[:, None] * Vt))
    corr = np.abs((w0 / rel_est[:, k]) @ (hk[:, None] * Vt))
    b.plot(np.degrees(th), db(ideal / ideal.max()), ":", color=INK, lw=1, label="identical microphones")
    b.plot(np.degrees(th), db(raw / raw.max()), color=GREY, label="toleranced, uncorrected")
    b.plot(np.degrees(th), db(corr / corr.max()), color=MAGENTA, label="toleranced, calibrated")
    b.set_ylim(-60, 2)
    b.set_xlim(-90, 90)
    b.set_xticks([-90, -45, 0, 45, 90])
    b.set_xlabel(r"Azimuth $\theta$ ($^\circ$)")
    b.set_ylabel(r"$B_{\psi_0}(\psi)$ (dB)")
    b.set_title(f"b) ULA, $N = 32$, at {fk / 1e3:.0f} kHz", loc="left", fontsize=10)
    b.invert_xaxis()
    fig.tight_layout(w_pad=2)
    hb, lb = b.get_legend_handles_labels()
    hb = [plt.Line2D([], [], color=INK, lw=1.2), plt.Line2D([], [], color=INK, ls="", marker="o", ms=2.5)] + hb
    lb = ["true (model)", f"estimated, {K} pings"] + lb
    legend_below(fig, hb, lb, ncol=5, y=0.02)
    fig.savefig(FIG / "calib.pdf")
    plt.close(fig)
    far = np.abs(np.sin(th)) > 0.3
    num("calF", fk / 1e3)
    num("calSnr", snr_db)
    num("calPings", K)
    num("calRawSl", np.mean(db(raw[far] / raw.max())), "{:.0f}")
    num("calCorrSl", np.mean(db(corr[far] / corr.max())), "{:.0f}")
    num("calIdealSl", np.mean(db(ideal[far] / ideal.max())), "{:.0f}")
    err = np.degrees(np.angle(rel_est / rel_true))
    inb = (f >= 20e3) & (f <= 80e3)
    num("calPhErr", np.sqrt(np.mean(err[:, inb] ** 2)), "{:.1f}")


# ------------------------------------------------------------------ figure 7: the real eRTIS microphones
def fig_ertis(E):
    R, f, pos = E["R"], E["f"], E["pos"] * 1e3
    pos = pos - pos.mean(0)
    psd = np.real(np.einsum("fii->fi", R))                         # FS^2/Hz, one-sided
    band = (f >= BAND[0]) & (f <= BAND[1])
    df = f[1] - f[0]
    p_band = psd[band].sum(0) * df                                 # per channel, FS^2
    fig = plt.figure(figsize=(10.2, 3.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1, 1])
    a = fig.add_subplot(gs[0])
    a.scatter(pos[:, 0], pos[:, 1], s=9, color=MAGENTA, zorder=3)   # print_lines: smaller
    a.set_xlim(40, -40)   # y limits are set after the layout: equal scale, as tall as panels b and c
    a.set_xlabel("$p_y(i)$ (mm)")
    a.set_ylabel("$p_z(i)$ (mm)")
    a.set_title("a) eRTIS Layout", loc="left", fontsize=10)

    b = fig.add_subplot(gs[1])
    shade(b)
    pdb = 10 * np.log10(psd)
    b.fill_between(f / 1e3, pdb.min(1), pdb.max(1), color=MAGENTA, alpha=0.25, lw=0, label="range")
    b.plot(f / 1e3, 10 * np.log10(psd.mean(1)), color=MAGENTA, lw=1.2, label="mean")
    b.set_xlim(5, 120)
    b.set_xlabel("Frequency $f$ (kHz)")
    b.set_ylabel("PSD (dB re 1 FS$^2$/Hz)")
    b.set_title("b) Noise Spectrum, Emitter Off", loc="left", fontsize=10)

    c = fig.add_subplot(gs[2])
    shade(c)
    pr = pos / 1e3
    dirs = steer_dirs(40)
    bs, st = [], []
    for k in range(len(f)):
        lam = C / max(f[k], 1.0)
        Rk = R[k]
        one = np.real(np.trace(Rk)) / 32
        w = np.ones(32) / 32
        bs.append(np.real(w @ Rk @ w) / one)
        acc = 0.0
        for th, ph in dirs:
            v = np.exp(1j * 2 * np.pi / lam * (np.sin(th) * np.cos(ph) * pr[:, 0] + np.sin(ph) * pr[:, 1])) / 32
            acc += np.real(v.conj() @ Rk @ v)
        st.append(acc / len(dirs) / one)
    bs, st = 10 * np.log10(bs), 10 * np.log10(st)
    c.plot(f / 1e3, st, color=MAGENTA, lw=1.2, label="40 directions")
    c.plot(f / 1e3, bs, color=TEAL, lw=1, label="broadside")
    c.axhline(-10 * np.log10(32), color=GREY, ls="--", lw=1.2, label=r"$-10\log_{10} 32$")
    c.set_xlim(5, 120)
    c.set_ylim(-25, 0)
    c.set_xlabel("Frequency $f$ (kHz)")
    c.set_ylabel("Noise after delay-and-sum (dB)")
    c.set_title("c) Noise After Delay-and-Sum", loc="left", fontsize=10)
    b.legend(loc="upper left", **LEG)
    c.legend(loc="upper right", **LEG)
    fig.tight_layout(w_pad=1.4)
    bb = a.get_position()
    half = 40 * (bb.height * fig.get_figheight()) / (bb.width * fig.get_figwidth())
    a.set_ylim(-half, half)
    print_lines(fig).savefig(FIG / "ertis.pdf")
    plt.close(fig)

    # numbers
    num("bandNoiseFs", 10 * np.log10(np.mean(p_band)), "{:.0f}")
    num("dynRange", 10 * np.log10(0.5 / np.mean(p_band)), "{:.0f}")
    num("chanSpread", 10 * np.log10(p_band.max() / p_band.min()), "{:.1f}")
    for ff, key in [(30e3, "Thirty"), (50e3, "Fifty"), (80e3, "Eighty")]:
        k = np.argmin(np.abs(f - ff))
        num("psd" + key, 10 * np.log10(psd[k].mean()), "{:.0f}")
    num("dasSteerMean", -np.mean(st[band]), "{:.1f}")
    num("dasBroadMean", -np.mean(bs[band]), "{:.1f}")
    frac, coh = [], []
    for k in np.where(band)[0]:
        ev = np.linalg.eigvalsh(R[k])[::-1]
        frac.append(ev[:4].sum() / ev.sum())
        cc = np.abs(R[k]) / np.sqrt(np.outer(psd[k], psd[k]))
        coh.append((cc.sum() - 32) / (32 * 31))
    num("eigFour", 100 * np.mean(frac), "{:.0f}")
    num("cohMean", np.mean(coh), "{:.2f}")
    num("apertureMm", np.ptp(pos[:, 0]), "{:.0f}")
    num("apertureZMm", np.ptp(pos[:, 1]), "{:.0f}")
    dmin = min(np.linalg.norm(pos[i] - pos[j]) for i in range(32) for j in range(i + 1, 32))
    num("minSpacing", dmin, "{:.1f}")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    E = ertis_noise()
    fig_message(E)
    fig_port()
    fig_noise()
    fig_matching()
    # fig_small() and fig_calib() were cut in the style pass of 2026-11-24, their numbers for the text stay
    num("lamEighty", C / 80e3 * 1e3, "{:.1f}")
    num("lamTwenty", C / 20e3 * 1e3, "{:.1f}")
    num("halfLamEighty", C / 160e3 * 1e3, "{:.1f}")
    fig_ertis(E)
    with open(FIG / "numbers.tex", "w") as fh:
        fh.write("% generated by code/make_figures.py, do not edit\n")
        for k, v in NUM.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    for k, v in NUM.items():
        print(f"{k:16s} {v}")


if __name__ == "__main__":
    main()
