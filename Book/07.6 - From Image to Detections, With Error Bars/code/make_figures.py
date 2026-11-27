"""Figures and numbers for book chapter 7.6, "From Image to Detections, With Their Uncertainty". Writes
figures/ertis.pdf and figures/numbers.tex. The measured errors of figure measerr.pdf are drawn by tro2013.py.

Since round v2 (Jan, 2026-11-24) the chapter revolves around the mean error and the standard deviation of the range
and direction of a detection, with the measured values of the random-array 3D sonar (Steckel, Boen and Peremans,
IEEE T-RO 2013) at its center. The simulations of the first version (message figure and detection list, peak
interpolation, one-channel range Monte Carlo, ULA direction Monte Carlo, detection probability, real forest image)
were removed with it. What stays:
  1. the noise floor of the eRTIS (ertis.pdf): eRTIS layout and its rms aperture, the energy spectrum of the 80 to
     20 kHz hyperbolic call (f_rms and Df_rms), and a broadband Monte Carlo of the full chain (32 microphones, matched
     filter, delay-and-sum over 181 azimuths, 2D peak with parabolas) against the Cramer-Rao bounds, with the mean
     error and the standard deviation of the estimates,
  2. the numbers of the systematic errors (speed of sound, 1 degree grid, the range rule of thumb).

SNR convention: the SNR of an echo is the peak power of the matched-filtered (and beamformed) envelope divided by the
mean power of that envelope in noise alone, the number one reads off the image (4.1: a^2 E_b / N_0).

Notation as in the skill tqoe-book. New: Df_rms (rms bandwidth about the centroid frequency), f_rms (rms frequency),
D_rms (rms aperture).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from matplotlib.patches import Ellipse

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from frames import layout_axes  # noqa: E402
from plotstyle import MAGENTA, TEAL, apply  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"
DEG = r"$^\circ$"
LEG = dict(frameon=False, handlelength=1.8)

C = 343.0
FS = 450e3
F_HI, F_LO, T_CALL = 80e3, 20e3, 2.5e-3
H_TH = 1.0                      # direction step of the beamformer (deg), 181 directions
AZ = np.arange(-90, 90.5, H_TH)
rng = np.random.default_rng(107)
NUM = {}


def num(name, value):
    v = str(value)
    if v.startswith("-") and v[1:2].isdigit():
        v = "$-$" + v[1:]
    NUM[name] = v


# ------------------------------------------------------------------ call and spectrum
def ramp(x, frac=0.05):
    rn = int(frac * len(x))
    r = 0.5 - 0.5 * np.cos(np.pi * np.arange(rn) / rn)
    x[:rn] *= r
    x[-rn:] *= r[::-1]
    return x


def hfm(f_hi=F_HI, f_lo=F_LO, T=T_CALL):
    """The eRTIS call of the book: hyperbolic sweep from 80 down to 20 kHz, 2.5 ms, 5 % raised-cosine ramps."""
    t = np.arange(int(round(T * FS))) / FS
    a, b = 1 / f_hi, (1 / f_lo - 1 / f_hi) / T
    return ramp(np.sin(2 * np.pi / b * np.log1p(b * t / a)))


def moments(s):
    """Centroid f_c, rms bandwidth Df_rms (about f_c) and rms frequency f_rms (about 0) of |S_b(f)|^2, in Hz."""
    f = np.fft.rfftfreq(1 << 16, 1 / FS)
    E = np.abs(np.fft.rfft(s, 1 << 16)) ** 2
    fc = np.sum(f * E) / E.sum()
    frms = np.sqrt(np.sum(f ** 2 * E) / E.sum())
    return fc, np.sqrt(frms ** 2 - fc ** 2), frms


def sig_r(snr_lin, dfrms):
    """Cramer-Rao bound on the range (m), envelope (phase unknown): c / (4 pi Df_rms sqrt(2 SNR))."""
    return C / (4 * np.pi * dfrms * np.sqrt(2 * snr_lin))


def sig_u(snr_lin, frms, drms):
    """Cramer-Rao bound on a direction cosine: c / (2 pi f_rms D_rms sqrt(2 SNR)) (lambda = c / f_rms)."""
    return C / (2 * np.pi * frms * drms * np.sqrt(2 * snr_lin))


def parabola(ym, y0, yp):
    """Vertex offset (in samples, -0.5 .. 0.5) of the parabola through (-1, ym), (0, y0), (1, yp)."""
    den = ym - 2 * y0 + yp
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(den < 0, 0.5 * (ym - yp) / den, 0.0)
    return np.clip(d, -0.5, 0.5)


# ------------------------------------------------------------------ the array
def ertis():
    """The 32 microphones of the eRTIS (data/mic_coordinates.mat, copied from 10.1), centered, (p_y, p_z) in m."""
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    return m - m.mean(0)


def drms(pos):
    """rms aperture along y and along z, and the [2 x 2] covariance of the (centered) positions."""
    Cp = pos.T @ pos / len(pos)
    return np.sqrt(Cp[0, 0]), np.sqrt(Cp[1, 1]), Cp


# ------------------------------------------------------------------ broadband array simulation (horizontal plane)
class Array:
    """Analytic matched-filtered, delay-and-sum beamformed signals of a horizontal-plane array (far field, exact
    fractional delays in the frequency domain, white noise on every microphone)."""

    def __init__(self, pos, call, n, band=(15e3, 85e3)):
        self.pos, self.n = pos, n
        f = np.fft.rfftfreq(n, 1 / FS)
        self.k = np.nonzero((f >= band[0]) & (f <= band[1]))[0]
        self.f = f[self.k]
        self.Sb = np.fft.rfft(call, n)[self.k]
        tau = np.sin(np.radians(AZ))[:, None] * pos[None, :, 0] / C          # tau_i(psi) [181, N]
        # delay-and-sum: delay microphone i by tau_i(psi), S_BF = 1/N sum exp(-j w tau_i) S_MF_i
        self.E = np.exp(-2j * np.pi * self.f[None, None, :] * tau[:, :, None]).astype(np.complex64)

    def echoes(self, refl):
        """Spectra [N, nf] of the echoes, refl = [(r (m), theta (deg), amplitude)], microphone i hears it early by
        tau_i(psi_1)."""
        X = np.zeros((len(self.pos), len(self.f)), complex)
        for r, th, a in refl:
            t = 2 * r / C - np.sin(np.radians(th)) * self.pos[:, 0] / C
            X += a * self.Sb[None] * np.exp(-2j * np.pi * self.f[None] * t[:, None])
        return X

    def noise(self, sigma):
        return sigma * np.fft.rfft(rng.standard_normal((len(self.pos), self.n)), axis=-1)[..., self.k]

    def beamform(self, X):
        """Analytic beamformed matched-filter output s_BF [181, n] from microphone spectra X [N, nf]."""
        Y = np.einsum("dif,if->df", self.E, (X * np.conj(self.Sb)).astype(np.complex64)) / len(self.pos)
        spec = np.zeros(Y.shape[:-1] + (self.n,), np.complex64)
        spec[..., self.k] = 2 * Y
        return np.fft.ifft(spec, axis=-1)


def peak2d(P, k_lo, k_hi):
    """Largest cell of P [181, n] in samples k_lo..k_hi, refined by a parabola in range and in azimuth (on the
    power). Returns (k_hat, az_hat)."""
    sub = P[:, k_lo:k_hi]
    d, k = np.unravel_index(np.argmax(sub), sub.shape)
    k += k_lo
    dk = parabola(P[d, k - 1], P[d, k], P[d, k + 1])
    dd = parabola(P[d - 1, k], P[d, k], P[d + 1, k]) if 0 < d < len(AZ) - 1 else 0.0
    return k + dk, AZ[d] + dd * H_TH


def ertis_mc(arr, theta, snr_db, trials, search=0.25, r=0.6):
    """Broadband eRTIS chain in the horizontal plane. Returns the errors in range (m) and azimuth (deg) of all
    trials."""
    n = arr.n
    k0 = 2 * r / C * FS
    ksr = int(round(2 * search / C * FS))
    er, et = [], []
    if not hasattr(arr, "pn"):
        arr.pn = np.mean(np.abs(arr.beamform(arr.noise(1.0))) ** 2)
    for _ in range(trials):
        th1 = theta + rng.uniform(-0.5, 0.5)
        r1 = r + rng.uniform(-0.5, 0.5) * C / FS / 2
        Xs = arr.echoes([(r1, th1, 1.0)])
        Xn = arr.noise(1.0)
        # SNR calibration: beamformed peak of the echo at its true direction against the beamformed noise power
        tau = np.sin(np.radians(th1)) * arr.pos[:, 0] / C
        al = (Xs * np.exp(-2j * np.pi * arr.f[None] * tau[:, None])).mean(0)
        spec = np.zeros(n, complex)
        spec[arr.k] = 2 * al * np.conj(arr.Sb)
        pk = np.abs(np.fft.ifft(spec)).max() ** 2
        a = np.sqrt(10 ** (snr_db / 10) * arr.pn / pk)
        P = np.abs(arr.beamform(a * Xs + Xn)) ** 2
        kh, th = peak2d(P, int(k0) - ksr, int(k0) + ksr)
        er.append((kh / FS * C / 2) - r1)
        et.append(th - th1)
    return np.array(er), np.array(et)


def rmse(e):
    return np.sqrt(np.mean(np.square(e)))


# ------------------------------------------------------------------ figure: the noise floor of the eRTIS
def fig_ertis():
    pos = ertis()
    s = hfm()
    fc, dfr, frms = moments(s)
    dy, dz, Cp = drms(pos)
    arr = Array(pos, s, 1 << 12)
    # Monte Carlo: against SNR straight ahead, and against azimuth at 20 dB
    sdbs = np.arange(0, 41, 5.0)
    mc_snr = [ertis_mc(arr, 0.0, q, 120) for q in sdbs]
    ths = np.array([0, 20, 40, 60, 75.0])
    mc_th = [ertis_mc(arr, t, 20.0, 120) for t in ths]

    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.48, wspace=0.42)
    # a) layout seen from behind (y to the left) and the rms aperture as an ellipse
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(pos[:, 0] * 1e3, pos[:, 1] * 1e3, "o", color=INK, ms=3)
    w, V = np.linalg.eigh(Cp)
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    ax.add_patch(Ellipse((0, 0), 2 * np.sqrt(w[1]) * 1e3, 2 * np.sqrt(w[0]) * 1e3, angle=ang, facecolor="none",
                         edgecolor=MAGENTA, lw=1.3))
    ax.set_xlim(45, -45)
    ax.set_ylim(-32, 32)
    layout_axes(ax, fs=9)
    ax.set_anchor("N")                                   # top-aligned with b: titles level
    ax.tick_params(labelsize=8)
    ax.set_title("a) The 32 Microphones", loc="left", fontsize=9.5)
    # b) the energy spectrum of the call
    ax = fig.add_subplot(gs[0, 1:])
    f = np.fft.rfftfreq(1 << 16, 1 / FS)
    E = np.abs(np.fft.rfft(s, 1 << 16)) ** 2
    E = E / E[(f > 15e3) & (f < 85e3)].max()
    ax.plot(f / 1e3, E, color=INK, lw=0.6)
    ax.axvline(fc / 1e3, color=TEAL, lw=1.2, label=r"centroid $f_c$")
    ax.axvspan((fc - dfr) / 1e3, (fc + dfr) / 1e3, color=TEAL, alpha=0.15, lw=0,
               label=r"$f_c \pm \Delta f_{\mathrm{rms}}$")
    ax.axvline(frms / 1e3, color=MAGENTA, lw=1.2, ls="--", label=r"$f_{\mathrm{rms}}$")
    ax.set_xlim(10, 90)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"Frequency $f$ (kHz)", fontsize=9)
    ax.set_ylabel(r"$|S_b(j\omega)|^2$ (normalized)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_title("b) The Energy Spectrum of the Call", loc="left", fontsize=9.5)
    ax.legend(loc="upper right", **LEG)
    # c) range error against SNR
    ss = np.linspace(0, 40, 100)
    ax = fig.add_subplot(gs[1, 0])
    ax.semilogy(sdbs, [rmse(m[0]) * 1e3 for m in mc_snr], "o", color=MAGENTA, ms=3.5)
    ax.semilogy(ss, sig_r(10 ** (ss / 10), dfr) * 1e3, color=MAGENTA, lw=1.1)
    ax.set_xlabel("SNR (dB)", fontsize=9)
    ax.set_ylabel(r"$\sigma_r$ (mm)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_title("c) Range", loc="left", fontsize=9.5)
    # d) azimuth error against SNR
    ax = fig.add_subplot(gs[1, 1])
    ax.semilogy(sdbs, [rmse(m[1]) for m in mc_snr], "o", color=MAGENTA, ms=3.5)
    ax.semilogy(ss, np.degrees(sig_u(10 ** (ss / 10), frms, dy)), color=MAGENTA, lw=1.1)
    ax.set_xlabel("SNR (dB)", fontsize=9)
    ax.set_ylabel(r"$\sigma_\theta$ (" + DEG + ")", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_title(r"d) Azimuth, $\theta_1 = 0^\circ$", loc="left", fontsize=9.5)
    # e) against the angle at 20 dB, with the elevation bound
    ax = fig.add_subplot(gs[1, 2])
    tt = np.linspace(0, 80, 200)
    s20 = 10 ** 2.0
    Cu = np.linalg.inv(2 * s20 * (2 * np.pi * frms / C) ** 2 * Cp)       # covariance of (u_y, u_z)
    sth = np.degrees(np.sqrt(Cu[0, 0]) / np.cos(np.radians(tt)))
    sph = np.degrees(np.sqrt(Cu[1, 1]) / np.cos(np.radians(tt)))
    ax.plot(tt, sth, color=MAGENTA, lw=1.2)
    ax.plot(ths, [rmse(m[1]) for m in mc_th], "o", color=MAGENTA, ms=3.5)
    ax.plot(tt, sph, color=TEAL, lw=1.2, ls="--")
    ax.set_xlabel(r"Off-axis angle $\theta_1$ or $\varphi_1$ (" + DEG + ")", fontsize=9)
    ax.set_ylabel(r"$\sigma$ (" + DEG + ")", fontsize=9)
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 2.0)
    ax.tick_params(labelsize=8)
    ax.set_title("e) Off Axis, at 20 dB", loc="left", fontsize=9.5)
    h = [plt.Line2D([], [], color=MAGENTA, marker="o", ls="none", ms=3.5),
         plt.Line2D([], [], color=MAGENTA, lw=1.1), plt.Line2D([], [], color=TEAL, lw=1.2, ls="--")]
    fig.legend(h, ["Monte Carlo, full chain", "bound", r"bound for the elevation $\varphi$ (vertical plane)"],
               loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=3, **LEG)
    fig.savefig(FIG / "ertis.pdf")
    plt.close(fig)

    num("fcE", f"{fc / 1e3:.1f}")
    num("dfrE", f"{dfr / 1e3:.1f}")
    num("frmsE", f"{frms / 1e3:.1f}")
    num("lamE", f"{C / frms * 1e3:.2f}")
    num("dyE", f"{dy * 1e3:.1f}")
    num("dzE", f"{dz * 1e3:.1f}")
    num("rhoP", f"{Cp[0, 1] / np.sqrt(Cp[0, 0] * Cp[1, 1]):.2f}")
    num("elRatio", f"{dy / dz:.1f}")
    num("apW", f"{np.ptp(pos[:, 0]) * 100:.1f}")
    num("apH", f"{np.ptp(pos[:, 1]) * 100:.1f}")
    for sdb, nm in ((10, "Ten"), (20, "Twenty"), (30, "Thirty")):
        q = 10 ** (sdb / 10)
        num("srE" + nm, f"{sig_r(q, dfr) * 1e3:.2f}")
        num("sthE" + nm, f"{np.degrees(sig_u(q, frms, dy)):.2f}")
        Cq = np.linalg.inv(2 * q * (2 * np.pi * frms / C) ** 2 * Cp)
        num("sphE" + nm, f"{np.degrees(np.sqrt(Cq[1, 1])):.2f}")
    i20 = int(np.argmin(np.abs(sdbs - 20)))
    er, et = mc_snr[i20]
    num("srEMc", f"{rmse(er) * 1e3:.2f}")
    num("sthEMc", f"{rmse(et):.2f}")
    # the mean error at 20 dB straight ahead, from a longer run, with its standard error
    er, et = ertis_mc(arr, 0.0, 20.0, 1000)
    num("nMean", len(er))
    num("mrEMc", f"{round(np.mean(er) * 1e3, 3) + 0.0:.3f}")
    num("mrEMcSe", f"{np.std(er) / np.sqrt(len(er)) * 1e3:.3f}")
    num("mthEMc", f"{round(np.mean(et), 3) + 0.0:.3f}")
    num("mthEMcSe", f"{np.std(et) / np.sqrt(len(et)):.3f}")
    num("sthEMcSixty", f"{rmse(mc_th[3][1]):.2f}")
    num("sthESixty", f"{np.degrees(np.sqrt(Cu[0, 0]) / np.cos(np.radians(60))):.2f}")
    bad = [q for q, m in zip(sdbs, mc_snr) if rmse(m[1]) > 2 * np.degrees(sig_u(10 ** (q / 10), frms, dy))]
    num("thrE", f"{(max(bad) + 5 if bad else sdbs[0]):.0f}")
    # the ratio of the measured azimuth spread of the 2013 sonar (1.1 deg, steckel2013) to the eRTIS bound at 20 dB
    num("measOverBound", f"{1.1 / np.degrees(sig_u(100.0, frms, dy)):.0f}")


# ------------------------------------------------------------------ systematic errors
def budget():
    # the range rule of thumb: sigma_r = sqrt(12) / (2 pi sqrt(2)) Delta r / sqrt(SNR) for a flat spectrum
    num("ratioRule", f"{np.sqrt(12) / (2 * np.pi * np.sqrt(2)):.2f}")
    # the 1 degree grid of directions without interpolation
    num("gridSigma", f"{H_TH / np.sqrt(12):.2f}")
    # speed of sound: c = 331.3 sqrt(1 + T / 273.15), dc/dT at 20 degC
    dcdT = 331.3 / (2 * 273.15 * np.sqrt(1 + 20 / 273.15))
    num("dcdTpct", f"{100 * dcdT / C:.2f}")
    num("sosErr", f"{3.0 * 3 * dcdT / C * 1e3:.0f}")      # 3 K at 3 m


# ------------------------------------------------------------------ main
def main():
    FIG.mkdir(exist_ok=True)
    apply()
    budget()
    fig_ertis()
    lines = ["% written by code/make_figures.py, do not edit"]
    lines += ["\\newcommand{\\" + k + "}{" + v + "}" for k, v in NUM.items()]
    (FIG / "numbers.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
