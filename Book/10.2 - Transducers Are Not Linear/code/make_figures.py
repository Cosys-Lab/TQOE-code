"""Figures and numbers for book chapter 10.2, "The Polaroid Transducer". Writes figures/*.pdf and figures/numbers.tex.

The chapter is built around the electrostatic Polaroid (now SensComp 7000) transducer, the emitter of the eRTIS. Two
kinds of material are used here:

1. The transmit voltage response of the SensComp Series 7000 datasheet (Rev 2025-05-01), traced by hand from its
   graph (5 dB per division, accurate to about 1 dB), and the numbers printed on that datasheet and on the Series 600
   Environmental Grade datasheet (Rev 2022-10-01). See README.md.
2. A lumped model of an electrostatic emitter, an illustration of my own, not fitted to measurements:

    x_m'' + (w_r/Q_r) x_m' + w_r^2 x_m = F_e/m_e,     F_e = C_0 (U_b + U_d)^2 / (2 g_0 (1 - x_m/g_0)^2)

   written in the normalized form used below, with y = x_m/g_0 and the bias deflection y_n at the nominal bias U_n:

    y'' + (w_r/Q_r) y' + w_r^2 y = w_r^2 y_n ((U_b + U_d)/U_n)^2 / (1 - y)^2

   The radiated pressure on the axis is proportional to the acceleration y'' (baffled piston, far field). Parameters
   f_r = 50 kHz, Q_r = 2, y_n = 0.02 at U_n = 200 V.

Figures:
  transducer.pdf  the construction (schematic) and the transmit response, datasheet against the lumped model
  force.pdf       the square law of the electrostatic force, with and without bias
  shape.pdf       what the response does to the eRTIS call: spectrum, emitted waveform, ringing after a burst
  call.pdf        the eRTIS call through the nonlinear model: spectrogram, matched filter, ghost against drive level
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle
from scipy.optimize import brentq
from scipy.signal import hilbert, lfilter, resample_poly
from scipy.special import j1

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
NUM = {}

C = 343.0          # speed of sound (m/s)
FS = 450e3         # eRTIS sample rate after decimation (Hz)
FSIM = 4e6         # simulation rate of the membrane model (Hz), 9/80 of it is FS
UN = 200.0         # nominal bias (V), the eRTIS and HiRIS bias
FR, QR, YN = 50e3, 2.0, 0.02   # model parameters (an illustration, not fitted)
UP = 8             # upsampling of the matched-filter output
A_PISTON = 13.5e-3 # radius of the 27 mm piston of 10.1 (m)

# Transmit voltage response of the SensComp Series 7000 datasheet (Rev 2025-05-01), traced by hand from the graph
# "Transmit Voltage Response" (5 dB per division), in dB relative to its maximum. Frequency in kHz.
DS_F = np.array([18.8, 22.2, 26.6, 29.6, 34.5, 40.0, 43.5, 48.4, 52.8, 57.2, 62.5, 67.7, 74.7, 80.0, 85.0, 90.4, 96.0])
DS_DB = np.array([-23.3, -19.8, -14.9, -13.6, -12.4, -11.6, -9.7, -3.3, -0.4, 0.0, -0.4, -1.9, -4.8, -7.2, -9.1,
                  -10.7, -11.0])
# Numbers printed on the datasheets
DS7000 = dict(sl=106.9, upp=300.0, ub=150.0, beam3=17.0, cmin=600e-12, cmax=700e-12, udrive=200.0, f=50e3)
DS600 = dict(sl=110.0, rx=-42.0, ub_sug=200.0, ud_sug=200.0, umax=400.0, beam6=15.0)


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-300))


# ------------------------------------------------------------------ the model
def equilibrium(yb):
    """Static deflection y0 of the membrane under a constant voltage, y0 (1 - y0)^2 = yb (stable branch, y0 < 1/3)."""
    return np.array([brentq(lambda y: y * (1 - y) ** 2 - b, 0, 1 / 3) if b > 0 else 0.0 for b in np.atleast_1d(yb)])


def simulate(u, fr=FR, qr=QR, yn=YN, fs=FSIM):
    """Membrane acceleration for the total voltages u (R, n) in V (bias plus drive). RK4, vectorized over the R runs."""
    u = np.atleast_2d(np.asarray(u, float))
    R, n = u.shape
    wr = 2 * np.pi * fr
    cdamp = wr / qr
    dt = 1 / fs
    f = (u / UN) ** 2 * yn * wr ** 2        # electrostatic forcing term without the gap factor
    y = equilibrium(yn * (u[:, 0] / UN) ** 2)
    v = np.zeros(R)
    acc = np.empty((R, n))

    def rhs(y, v, fk):
        return -cdamp * v - wr ** 2 * y + fk / (1 - y) ** 2

    for k in range(n):
        f0 = f[:, k]
        f1 = f[:, k + 1] if k + 1 < n else f0
        fh = 0.5 * (f0 + f1)
        a1 = rhs(y, v, f0)
        k2y, k2v = v + 0.5 * dt * a1, rhs(y + 0.5 * dt * v, v + 0.5 * dt * a1, fh)
        k3y, k3v = v + 0.5 * dt * k2v, rhs(y + 0.5 * dt * k2y, v + 0.5 * dt * k2v, fh)
        k4y, k4v = v + dt * k3v, rhs(y + dt * k3y, v + dt * k3v, f1)
        acc[:, k] = a1
        y = y + dt / 6 * (v + 2 * k2y + 2 * k3y + k4y)
        v = v + dt / 6 * (a1 + 2 * k2v + 2 * k3v + k4v)
    return acc


def accel_response(f, fr=FR, qr=QR):
    """Small-signal transfer from force to acceleration, |w^2 / (w_r^2 - w^2 + j w w_r/Q_r)| (normalized)."""
    w, wr = 2 * np.pi * np.asarray(f), 2 * np.pi * fr
    return np.abs(w ** 2 / (wr ** 2 - w ** 2 + 1j * w * wr / qr))


def linear_emit(x, fs, fr=FR, qr=QR):
    """Small-signal model: force (proportional to the drive) to acceleration, as a bilinear-transformed filter."""
    wr = 2 * np.pi * fr
    # H(s) = -s^2 / (s^2 + s wr/Q + wr^2), bilinear with prewarping at fr
    k = wr / np.tan(wr / (2 * fs))
    a0 = k * k + k * wr / qr + wr * wr
    b = np.array([-k * k, 2 * k * k, -k * k]) / a0
    a = np.array([1.0, (2 * wr * wr - 2 * k * k) / a0, (k * k - k * wr / qr + wr * wr) / a0])
    return lfilter(b, a, x)


# ------------------------------------------------------------------ the call and the matched filter
def taper(t, T, frac=0.05):
    """Raised-cosine ramps over frac of the duration at both ends, as in 4.1 and 4.2."""
    r = frac * T
    a = np.clip(t / r, 0, 1) * np.clip((T - t) / r, 0, 1)
    a = np.where((t < 0) | (t > T), 0.0, a)
    return np.where(a < 1, 0.5 - 0.5 * np.cos(np.pi * a), 1.0)


def hfm(t, f0=80e3, f1=20e3, T=2.5e-3):
    """Hyperbolic sweep, the eRTIS call of 4.1 and 4.2."""
    b = (1 / f1 - 1 / f0) / T
    tt = np.clip(t, 0, T)
    return taper(t, T) * np.cos(2 * np.pi / b * np.log1p(b * f0 * tt))


T0 = 0.1e-3          # start of the call in the simulation (s)
NREC = 8192          # samples of the microphone signal at FS
R_ECHO = 1.0         # range of the reflector (m)


def emit(levels, bias=UN, call=hfm, Tsim=3.0e-3):
    """Emitted pressure (proportional to the acceleration) for the call at the drive ratios m_U = levels, sampled
    at FS, divided by the drive amplitude so that a linear emitter gives the same output at every level."""
    t = np.arange(int(Tsim * FSIM)) / FSIM
    s = call(t - T0)
    lev = np.atleast_1d(levels)
    acc = simulate(bias + lev[:, None] * bias * s[None, :])
    acc = acc - acc[:, :300].mean(1, keepdims=True)
    return resample_poly(acc, 9, 80, axis=1) / lev[:, None]


def echo(out, r=R_ECHO):
    """Microphone signal: the emitted pressure delayed by the round trip to a point reflector at range r."""
    d = int(round(2 * r / C * FS))
    x = np.zeros((out.shape[0], NREC))
    x[:, d:d + out.shape[1]] = out
    return x


def mf(x, s):
    """Envelope of the analytic matched-filter output (upsampled UP times). Returns (range in m, envelope)."""
    n = x.shape[-1]
    f = np.fft.fftfreq(n, 1 / FS)
    Y = np.fft.fft(x) * np.conj(np.fft.fft(s)) * 2 * (f > 0)
    Yu = np.zeros(Y.shape[:-1] + (UP * n,), complex)
    Yu[..., : n // 2] = Y[..., : n // 2]
    env = np.abs(np.fft.ifft(Yu)) * UP
    lag = np.arange(UP * n) / (UP * FS) - T0
    return lag * C / 2, env


def ghost(rng, env, r0, ref, guard=0.05):
    """Peak level (dB re ref) of an envelope outside +-guard m around the echo at r0: the ghost, not the echo."""
    out = np.abs(rng - r0) > guard
    return db(np.max(np.atleast_2d(env)[:, out], axis=1) / ref).squeeze()


def reference(call=hfm):
    return call(np.arange(NREC) / FS - T0)


# ------------------------------------------------------------------ figures
def fig_transducer():
    """a) A schematic cross-section of the transducer, b) its transmit response: datasheet and lumped model."""
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3), gridspec_kw=dict(width_ratios=[1.05, 1]))
    a = ax[0]
    a.set_aspect("equal")
    a.axis("off")
    # backplate with grooves (a cross-section, not to scale)
    x0, x1, ytop, ybot = 0.0, 10.0, 0.0, -2.2
    pts = [(x0, ybot), (x0, ytop)]
    ng = 9
    w = (x1 - x0) / ng
    for g in range(ng):
        xa = x0 + g * w
        pts += [(xa + 0.25 * w, ytop), (xa + 0.4 * w, ytop - 0.7), (xa + 0.75 * w, ytop - 0.7), (xa + 0.9 * w, ytop)]
    pts += [(x1, ytop), (x1, ybot)]
    a.add_patch(Polygon(pts, closed=True, fc="#c9cdd2", ec="k", lw=0.8))
    # air in the grooves is the white space between foil and plate; the foil sits on the ridges
    a.plot([x0 - 0.3, x1 + 0.3], [0.08, 0.08], color=AMBER, lw=3.2, solid_capstyle="butt")
    a.plot([x0 - 0.3, x1 + 0.3], [0.2, 0.2], color="k", lw=0.6)
    # housing / ring
    a.add_patch(Rectangle((x0 - 0.9, ybot), 0.6, 3.0, fc="#7d8590", ec="k", lw=0.6))
    a.add_patch(Rectangle((x1 + 0.3, ybot), 0.6, 3.0, fc="#7d8590", ec="k", lw=0.6))
    # source: bias plus drive between foil and backplate
    a.plot([x1 + 0.3, x1 + 0.3, x1 + 2.0, x1 + 2.0], [0.2, 1.3, 1.3, 0.2], color="k", lw=0.8)
    a.plot([x1 + 2.0, x1 + 2.0, 8.5, 8.5], [-1.8, -3.0, -3.0, ybot], color="k", lw=0.8)
    a.add_patch(plt.Circle((x1 + 2.0, -0.8), 1.0, fc="w", ec="k", lw=0.8))
    a.text(x1 + 2.0, -0.8, "$U_b$\n$+ U_d$", ha="center", va="center", fontsize=8)
    # sound
    for r in (0.9, 1.6, 2.3):
        a.add_patch(plt.matplotlib.patches.Arc((5.0, 0.3), 2 * r * 2.2, 2 * r, theta1=35, theta2=145, color=MAGENTA,
                                               lw=1.0))
    a.text(5.0, 3.0, "sound", ha="center", va="bottom", color=MAGENTA)
    a.annotate("metallized foil", xy=(1.3, 0.12), xytext=(-1.2, 1.9), arrowprops=dict(arrowstyle="-", lw=0.6),
               ha="left")
    a.annotate("air in the grooves", xy=(3.9, -0.45), xytext=(1.2, -3.6), arrowprops=dict(arrowstyle="-", lw=0.6),
               ha="left")
    a.text(5.0, -1.6, "grooved backplate", ha="center", va="center")
    a.set_xlim(-1.4, 13.2)
    a.set_ylim(-4.0, 3.6)
    a.set_title("a) Cross-Section, Not to Scale", loc="left")
    # b) transmit response
    b = ax[1]
    f = np.linspace(15e3, 100e3, 400)
    m = db(accel_response(f))
    b.axvspan(20, 80, color=GREY, alpha=0.12, lw=0)
    b.plot(f / 1e3, m - m.max(), "--", color=TEAL, lw=1.2, label="lumped model")
    b.plot(DS_F, DS_DB, "-", color=MAGENTA, lw=1.6, label="datasheet")
    b.set_xlim(15, 100)
    b.set_ylim(-30, 3)
    b.set_xlabel("Frequency $f$ (kHz)")
    b.set_ylabel("Transmit response (dB)")
    b.set_title("b) Transmit Response", loc="left")
    b.legend(loc="lower right", frameon=False)
    b.text(50, -27.5, "eRTIS band", ha="center", color=GREY)
    fig.tight_layout(w_pad=2.0)
    print_lines(fig).savefig(FIG / "transducer.pdf")
    plt.close(fig)
    num("dsTwentyDb", -np.interp(20, DS_F, DS_DB), "{:.0f}")
    num("dsPeakKHz", DS_F[np.argmax(DS_DB)], "{:.0f}")
    num("dsNinetyDb", -np.interp(90, DS_F, DS_DB), "{:.0f}")
    num("modelTwentyDb", -(db(accel_response(20e3)) - m.max()), "{:.0f}")
    # largest gap between the model and the datasheet from 20 to 60 kHz (Fable review, Part 4)
    sel = (DS_F >= 20) & (DS_F <= 60)
    num("dsModelDev", np.max(np.abs(np.interp(DS_F[sel], f / 1e3, m - m.max()) - DS_DB[sel])), "{:.0f}")


def fig_force():
    """The square law: force against voltage, operating points with and without bias, and the force over time."""
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.2))
    u = np.linspace(-250, 450, 400)
    ax[0].plot(u, (u / UN) ** 2, color="k", lw=1)
    t = np.linspace(0, 2, 400)
    cases = [(UN, 100.0, MAGENTA, "bias 200 V, drive 100 V"), (0.0, 100.0, GREY, "no bias, drive 100 V")]
    for ub, ud, col, lab in cases:
        uu = ub + ud * np.cos(2 * np.pi * t)
        ax[0].plot(uu, (uu / UN) ** 2, color=col, lw=4, alpha=0.7, solid_capstyle="butt")
        ax[0].plot([ub], [(ub / UN) ** 2], "o", color=col, ms=5)
        F = (uu / UN) ** 2
        ax[1].plot(t, F - F.mean(), color=col, label=lab)
    ax[0].set_xlabel("Voltage $U_b + U_d$ (V)")
    ax[0].set_ylabel("Force $F_e$ (norm.)")
    ax[0].set_title("a) Force Against Voltage", loc="left")
    ax[1].set_xlabel("Time $t \\cdot f$ (periods of the drive)")
    ax[1].set_ylabel("Force minus mean (norm.)")
    ax[1].set_title("b) Force Over Two Periods", loc="left")
    ax[1].set_ylim(-1.2, 2.3)
    ax[1].legend(loc="upper center", ncol=1, frameon=False, handlelength=1.5)
    fig.tight_layout(w_pad=2.0)
    print_lines(fig).savefig(FIG / "force.pdf")
    plt.close(fig)
    num("fRatioHalf", db(0.5 / 4), "{:.1f}")
    num("fRatioOne", db(1 / 4), "{:.1f}")


def fig_shape():
    """What the transmit response does to the call: spectra, emitted waveform, and the end of a tone burst."""
    fig, ax = plt.subplots(1, 3, figsize=(10.0, 3.1))
    # a) spectra of the digital call and of the emitted call (datasheet response)
    n = 1 << 14
    t = np.arange(n) / FS
    s = hfm(t - T0)
    S = np.abs(np.fft.rfft(s))
    f = np.fft.rfftfreq(n, 1 / FS)
    resp = db(accel_response(f))          # the lumped model, resonance at FR (Jan: it peaks around 50 kHz)
    Sd = db(S) - db(S).max()
    Se = db(S) + resp
    Se = Se - np.nanmax(Se)
    sel = (f > 15e3) & (f < 95e3)
    a = ax[0]
    a.plot(f[sel] / 1e3, Sd[sel], color=GREY, lw=1.2, label="digital call")
    a.plot(f[sel] / 1e3, Se[sel], color=MAGENTA, lw=1.2, label="emitted")
    a.set_xlim(15, 95)
    a.set_ylim(-30, 3)
    a.set_xlabel("Frequency $f$ (kHz)")
    a.set_ylabel("Spectrum (dB)")
    a.set_title("a) Spectrum of the Call", loc="left")
    a.legend(loc="lower center", frameon=False)
    band = (f > 20e3) & (f < 80e3)
    k25, k75 = np.argmin(np.abs(f - 25e3)), np.argmin(np.abs(f - 75e3))
    num("callTilt", Sd[k25] - Sd[k75], "{:.0f}")
    num("emitPeakKHz", f[band][np.nanargmax(Se[band])] / 1e3, "{:.0f}")
    num("emitLow", -Se[k25], "{:.0f}")
    num("dsLow", -np.interp(25, DS_F, DS_DB), "{:.0f}")
    # b) the emitted waveform (small-signal model), with its envelope
    fsl = 4e6
    tt = np.arange(int(3.0e-3 * fsl)) / fsl
    x = hfm(tt - T0)
    p = linear_emit(x, fsl)
    p = p / np.abs(hilbert(p)).max()
    b = ax[1]
    b.plot((tt - T0) * 1e3, p, color=MAGENTA, lw=0.3, rasterized=True)
    b.plot((tt - T0) * 1e3, np.abs(hilbert(p)), color="k", lw=0.8, label="envelope")
    b.plot((tt - T0) * 1e3, 0.0 * tt, color=GREY, lw=0)
    b.set_xlim(-0.1, 2.7)
    b.set_ylim(-1.1, 1.35)
    b.set_xlabel("Time $t$ (ms)")
    b.set_ylabel("Pressure (norm.)")
    b.set_title("b) Emitted Call, Model", loc="left")
    b.text(0.05, 1.12, "80 kHz", ha="left", va="center")
    b.text(2.45, 1.12, "20 kHz", ha="right", va="center")
    # c) end of a 50 kHz burst: the foil rings for a few periods
    fb = 50e3
    nper = 12
    tb = np.arange(int(0.36e-3 * fsl)) / fsl
    drive = np.where(tb < nper / fb, np.sin(2 * np.pi * fb * tb), 0.0)
    pb = linear_emit(drive, fsl)
    pb = pb / np.abs(pb[(tb > 0.15e-3) & (tb < nper / fb)]).max()
    tend = nper / fb
    c = ax[2]
    us = (tb - tend) * 1e6
    c.plot(us, drive, color=GREY, lw=1.0, label="drive")
    c.plot(us, pb, color=MAGENTA, lw=1.2, label="pressure")
    c.axvline(0, color="k", lw=0.6, ls=":")
    c.set_xlim(-60, 60)
    c.set_ylim(-1.5, 1.9)
    c.set_xlabel("Time after the drive stops ($\\mu$s)")
    c.set_ylabel("Amplitude (norm.)")
    c.set_title("c) End of a 50 kHz Burst", loc="left")
    c.legend(loc="upper right", frameon=False, ncol=2, columnspacing=0.8, handlelength=1.4)
    fig.tight_layout(w_pad=1.6)
    print_lines(fig).savefig(FIG / "shape.pdf")
    plt.close(fig)
    tau = QR / (np.pi * FR)
    num("tauUs", 1e6 * tau, "{:.0f}")
    num("ringFortyUs", 1e6 * tau * np.log(100), "{:.0f}")
    num("ringFortyCm", 100 * C / 2 * tau * np.log(100), "{:.0f}")


def call_study():
    levels = np.array([1e-3, 0.25, 0.5, 1.0])
    out = emit(levels)
    x = echo(out)
    ref = reference()
    rng, env = mf(x, ref)
    lin = env[0]
    k0 = np.argmax(lin)
    res = dict(levels=levels, out=out, rng=rng, env=env, k0=k0)
    # the distortion part: what the nonlinear emitter adds to the linear one
    rr, er = mf(x[1:] - x[0], ref)
    res["resid"] = er
    gl = ghost(rr, er, rng[k0], lin.max())
    num("ghostQuarter", gl[0], "{:.0f}")
    num("ghostHalf", gl[1], "{:.0f}")
    num("ghostFull", gl[2], "{:.1f}")
    b_h = (1 / 20e3 - 1 / 80e3) / 2.5e-3
    rlo, rhi = C / (2 * 2 * b_h * 40e3), C / (2 * 2 * b_h * 20e3)
    num("ghostLoCm", 100 * rlo, "{:.1f}")
    num("ghostHiCm", 100 * rhi, "{:.1f}")
    num("bh", b_h, "{:.3f}")
    win = (rng > rng[k0] + rlo) & (rng < rng[k0] + rhi)
    num("skirtLin", db(lin[win].max() / lin.max()), "{:.0f}")
    gains = [db(env[i].max() / lin.max()) for i in range(1, len(levels))]
    num("peakGainFull", gains[-1], "{:.1f}")
    # recorded reference: correlate with the emitted call at full drive
    _, erec = mf(x[3], np.roll(x[3], -int(round(2 * R_ECHO / C * FS))))
    num("recGhostFull", db(erec[win].max() / erec.max()), "{:.0f}")
    # the mirror ghost in front of the echo (fundamental of the echo against the harmonic of the reference)
    kr = int(np.argmax(erec))
    print("recorded reference: peak offset", (rng[kr] - rng[k0]) * 100, "cm")
    wfront = (rng < rng[kr] - rlo) & (rng > rng[kr] - rhi)
    num("recMirrorFull", db(erec[wfront].max() / erec.max()), "{:.0f}")
    # a call within one octave, 80 to 45 kHz: its harmonics fall above the band
    octv = lambda t: hfm(t, 80e3, 45e3)
    outo = emit(np.array([1e-3, 1.0]), call=octv)
    xo = echo(outo)
    _, eo = mf(xo[1] - xo[0], reference(octv))
    _, eo0 = mf(xo[0], reference(octv))
    num("ghostOctave", ghost(rng, eo, rng[np.argmax(eo0)], eo0.max()), "{:.0f}")
    num("resOctaveMm", 1e3 * C / (2 * 35e3), "{:.1f}")
    num("resFullMm", 1e3 * C / (2 * 60e3), "{:.1f}")
    # pulse inversion: + call and - call, the average removes the even orders
    outn = emit(np.array([-1e-3, -1.0]))
    xn = echo(outn)
    pi = 0.5 * (x[3] + xn[1])
    _, ep = mf(pi - x[0], ref)
    num("ghostPulseInv", ghost(rng, ep, rng[k0], lin.max()), "{:.0f}")
    # small-signal second harmonic at 20 kHz, equation (harm), drive equal to the bias
    num("hTwoPredTwenty", db(1 / 4 * accel_response(40e3) / accel_response(20e3)), "{:.1f}")
    num("boostTwenty", db(accel_response(40e3) / accel_response(20e3)), "{:.0f}")
    return res


def spectrogram(sig, fs, nfft=256, hop=16):
    w = np.hanning(nfft)
    frames = np.array([sig[i:i + nfft] * w for i in range(0, len(sig) - nfft, hop)])
    S = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    t = (np.arange(len(frames)) * hop + nfft / 2) / fs
    f = np.fft.rfftfreq(nfft, 1 / fs)
    return t, f, S.T


INK = "#252D32"


def image(out, scene, az):
    """Delay-and-sum image in the horizontal plane with the eRTIS layout: envelope [azimuth, range sample] of the
    matched filter (analytic) for the emitted pressure out (at FS), for point reflectors scene = [(r, theta, amp)]."""
    import scipy.io
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    py = m[:, 0] - m[:, 0].mean()
    n = NREC
    f = np.fft.fftfreq(n, 1 / FS)
    P = np.fft.fft(out, n)
    S = np.conj(np.fft.fft(reference(), n))
    X = np.zeros((len(py), n), complex)
    for r, th, a in scene:
        tau = 2 * r / C - py * np.sin(np.radians(th)) / C          # microphone i hears the echo earlier by p_y sin/c
        X += a * P[None, :] * np.exp(-2j * np.pi * f[None, :] * tau[:, None])
    X *= S[None, :] * 2 * (f > 0)[None, :]
    img = np.empty((len(az), n))
    for k, a_ in enumerate(az):
        w = np.exp(-2j * np.pi * f[None, :] * py[:, None] * np.sin(np.radians(a_)) / C)
        img[k] = np.abs(np.fft.ifft((X * w).mean(0)))
    rng = (np.arange(n) / FS - T0) * C / 2
    return rng, img


def fig_call(res):
    """a) Where the second harmonic of the call lands in the time-frequency plane, b) the matched-filter envelope,
    c), d) delay-and-sum images of the eRTIS with a linear and with the nonlinear emitter."""
    rng, env, k0 = res["rng"], res["env"], res["k0"]
    fig = plt.figure(figsize=(8.6, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.1], hspace=0.42, wspace=0.28)
    ax0, ax1 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    T, f0, f1 = 2.5e-3, 80e3, 20e3
    b = (1 / f1 - 1 / f0) / T
    tt = np.linspace(0, T, 400)
    fc = 1 / (1 / f0 + b * tt)
    ax0.axhspan(20, 80, color=GREY, alpha=0.12, lw=0)
    ax0.text(0.05, 23, "band of the call", ha="left", va="bottom", color="0.35")
    ax0.plot(tt * 1e3, fc / 1e3, color="k", lw=1.6, label="call $f$")
    inb = 2 * fc <= 80e3
    ax0.plot(tt[~inb] * 1e3, 2 * fc[~inb] / 1e3, color=MAGENTA, lw=1.2, ls="--")
    ax0.plot(tt[inb] * 1e3, 2 * fc[inb] / 1e3, color=MAGENTA, lw=2.0, label="2nd harmonic $2f$")
    tf = lambda f: (1 / f - 1 / f0) / b
    t30, t60 = tf(30e3), tf(60e3)
    ax0.plot([t60 * 1e3], [60], "o", color="k", ms=4)
    ax0.plot([t30 * 1e3], [60], "o", color=MAGENTA, ms=4)
    ax0.annotate("", xy=(t30 * 1e3, 60), xytext=(t60 * 1e3, 60),
                 arrowprops=dict(arrowstyle="->", color=INK, lw=1.6))
    ax0.text(t30 * 1e3 + 0.08, 63, "arrives late: ghost", ha="left", va="bottom", color=INK)
    ax0.set_xlim(-0.05, 2.6)
    ax0.set_ylim(0, 165)
    ax0.set_xlabel("Time $t$ (ms)")
    ax0.set_ylabel("Frequency (kHz)")
    ax0.set_title("a) The Call and Its 2nd Harmonic", loc="left")
    ax0.legend(loc="upper right", frameon=False)
    # b) matched-filter output, 40 dB of dynamic range, labels on the curves
    r0 = rng[k0]
    sel = (rng > r0 - 0.15) & (rng < r0 + 0.45)
    ref = env[0].max()
    lo, hi = float(NUM["ghostLoCm"]), float(NUM["ghostHiCm"])
    ax1.axvspan(lo, hi, color=GREY, alpha=0.18, lw=0)
    x = (rng[sel] - r0) * 100
    ax1.plot(x, db(env[3][sel] / ref), color=MAGENTA, lw=1.3)
    ax1.plot(x, db(env[0][sel] / ref), color=INK, lw=1.8)
    ax1.text(0.5 * (lo + hi), -15, "ghost", ha="center", va="bottom", color=INK)
    ax1.text(hi + 1.5, -20, "nonlinear\nemitter, $m_U = 1$", ha="left", va="center", color=MAGENTA, fontsize=8.5)
    ax1.annotate("linear\nemitter", (-1.5, -25), xytext=(-14.5, -12), color=INK, fontsize=8.5,
                 arrowprops=dict(arrowstyle="->", color=INK, lw=0.7))
    ax1.set_ylim(-40, 3)
    ax1.set_xlabel("Range behind the echo $r - r_0$ (cm)")
    ax1.set_ylabel("Envelope (dB)")
    ax1.set_title("b) Matched-Filter Output", loc="left")
    # c), d) images: a strong reflector straight ahead and a weak one 20 deg to the side, a little further away
    scene = [(1.0, 0.0, 1.0), (1.22, 20.0, 0.1)]
    az = np.linspace(-60, 60, 241)
    out = res["out"]
    for k, (lev, title) in enumerate(((0, "c) Image, Linear Emitter"), (3, "d) Image, Nonlinear Emitter"))):
        a = fig.add_subplot(gs[1, k])
        rr, img = image(out[lev], scene, az)
        s = (rr > 0.7) & (rr < 1.6)
        from scipy.ndimage import gaussian_filter1d
        Pw = gaussian_filter1d(img[:, s] ** 2, 0.006 / (C / 2 / FS), axis=1)   # display smoothing over 6 mm of range
        D = 10 * np.log10(Pw / Pw.max() + 1e-12)
        R, A = np.meshgrid(rr[s], np.radians(az))
        X_, Y_ = R * np.cos(A), R * np.sin(A)
        im = a.pcolormesh(-Y_ * 100, X_ * 100, D, cmap=CMAP, vmin=-30, vmax=0, shading="auto", rasterized=True)
        a.set_aspect("equal")
        a.set_xlim(60, -60)
        a.set_ylim(60, 160)
        a.set_xlabel("$y$ (cm)")
        a.set_ylabel("$x$ (cm)")
        a.set_title(title, loc="left")
        a.plot([0, -100 * 1.22 * np.sin(np.radians(20))], [100, 100 * 1.22 * np.cos(np.radians(20))], "o",
               mfc="none", mec="w", ms=9, mew=0.9)
        if k == 1:
            a.annotate("ghost", (0, 100 + 0.5 * (lo + hi)), xytext=(-35, 140), color="w", fontsize=8.5,
                       arrowprops=dict(arrowstyle="->", color="w", lw=0.8))
    cax = fig.add_axes([0.92, 0.1, 0.012, 0.32])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Image (dB)")
    fig.subplots_adjust(left=0.07, right=0.9, top=0.95, bottom=0.08)
    print_lines(fig).savefig(FIG / "call.pdf")
    plt.close(fig)


def write_numbers():
    num("fr", FR / 1e3)
    num("Qr", QR, "{:.0f}")
    # datasheet numbers and what follows from them
    num("dsSevenSL", DS7000["sl"], "{:.1f}")
    num("dsSixSL", DS600["sl"], "{:.0f}")
    slsc = DS7000["sl"] + db(400 / DS7000["upp"]) + db(UN / DS7000["ub"])
    num("slScaled", slsc, "{:.0f}")
    num("slStep", db(400 / DS7000["upp"]), "{:.1f}")
    # -3 dB full width of a baffled piston of 27 mm at 50 kHz (10.1)
    ka = 2 * np.pi * 50e3 / C * A_PISTON
    x3 = brentq(lambda x: 2 * j1(x) / x - 1 / np.sqrt(2), 0.5, 3)
    num("pistonBeam", 2 * np.degrees(np.arcsin(x3 / ka)), "{:.0f}")
    # peak current into the capacitance for a drive of 200 V at 80 kHz
    cmid = 0.5 * (DS7000["cmin"] + DS7000["cmax"])
    num("iPeakMa", 1e3 * 2 * np.pi * 80e3 * cmid * 200.0, "{:.0f}")
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(NUM.items())]
    (FIG / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    fig_transducer()
    fig_force()
    fig_shape()
    res = call_study()
    fig_call(res)
    write_numbers()


if __name__ == "__main__":
    main()
