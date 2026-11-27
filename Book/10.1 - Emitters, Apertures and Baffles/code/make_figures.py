"""Figures and numbers for book note 5.1, "Emitters, Apertures and Baffles". Writes figures/*.pdf and figures/numbers.tex.

Built up from simple to complex:
  1. the message figure: pistons of 10, 15 and 27 mm at 40 kHz, at the same membrane velocity and at the same
     radiated power, next to the measured band energy of the real transducer with and without printed baffles,
  2. a line of N emitters and a continuous line aperture (one frequency, the horizontal plane),
  3. the circular piston: its directivity against azimuth and frequency over 20 to 80 kHz, the half-power width,
     (the LAEAP figure of the hemisphere was cut in the style pass of 2026-11-24),
  4. level against field of view: directivity factor, and the range at which a reflector stays detectable in every
     direction for a bare piston, a hole and an ideal horn (band 20 to 80 kHz, spherical spreading only),
  5. the measured directivities of the 2015 paper (SensComp 7000 in a 27 mm mount, a 15 mm baffle and a 10 mm horn,
     20 to 45 kHz), read from data/baffle_measurements.npz (made by extract_measurements.py),
  6. the eRTIS call (hyperbolic sweep, 2.5 ms, 80 to 20 kHz, as in 4.1) sent through a piston: the spectrum and the
     matched-filter peak of an echo at several angles off the axis.

The piston is the rigid circular piston in an infinite baffle (textbook result, Pierce 1989, Kinsler et al.):
directivity 2 J1(x)/x with x = pi D sin(zeta)/lambda, radiated power with the resistance function
R1(y) = 1 - 2 J1(y)/y. The functions taper() and hfm() are copied from the code of book note 4.1.
"""
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.special import j1

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
DATA = HERE / "data"
C = 343.0
RHO = 1.2
FS = 450e3
INK = "#252D32"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
DIAM = [(10e-3, MAGENTA), (15e-3, TEAL), (22e-3, AMBER), (27e-3, GREY)]   # wide (the goal) to narrow (baseline)
BAND = np.linspace(20e3, 80e3, 241)
NUM = {}


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


def legend_below(fig, handles, labels, ncol=4, y=-0.02):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **LEG)


def db20(x):
    return 20 * np.log10(np.abs(x) + 1e-12)


def db10(x):
    return 10 * np.log10(np.abs(x) + 1e-15)


# ------------------------------------------------------------------ physics
def jinc(x):
    """2 J1(x) / x, equal to 1 at x = 0."""
    x = np.asarray(x, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.abs(x) < 1e-8, 1.0, 2 * j1(x) / x)


def piston(D, f, zeta):
    """Far-field directivity B_e of a rigid circular piston of diameter D (m) at frequency f (Hz), off-axis angle zeta
    (rad). Arrays broadcast."""
    return jinc(np.pi * D * np.sin(zeta) * f / C)


def r1(y):
    return 1 - jinc(y)


def qfactor(D, f):
    """Directivity factor Q = (ka)^2 / R1(2ka) of the baffled piston (Q = 2 for a small piston, half space)."""
    ka = np.pi * f * D / C
    return ka ** 2 / r1(2 * ka)


def line_array(N, d, f, theta):
    """|w^H v(psi)| of N in-phase emitters with spacing d along y, w = 1/N, in the horizontal plane."""
    mu = 2 * np.pi * f / C * d * np.sin(theta)
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.sin(N * mu / 2) / (N * np.sin(mu / 2))
    return np.abs(np.where(np.abs(np.sin(mu / 2)) < 1e-9, 1.0, b))


X3 = brentq(lambda x: jinc(x) - 1 / np.sqrt(2), 1.0, 2.5)     # half-power point of 2 J1(x)/x
X0 = brentq(lambda x: j1(x), 3.0, 4.5)                         # first null


def half_width_deg(D, f):
    """Half-power half-width zeta_3 (deg) of the piston, 90 deg when the pattern never drops 3 dB."""
    s = X3 * C / (np.pi * D * f)
    return np.degrees(np.arcsin(np.minimum(s, 1.0)))


def band_energy(D, zeta, f=BAND, scale=None):
    """Mean over the band of B_e^2 (flat call spectrum), times an optional per-frequency scale [len(f)]."""
    B2 = piston(D, f[None, :], np.asarray(zeta)[:, None]) ** 2
    if scale is not None:
        B2 = B2 * scale[None, :]
    return B2.mean(axis=1)


# ------------------------------------------------------------------ figure 1: the message
def fig_message(meas):
    f0 = 40e3
    th = np.radians(np.linspace(-90, 90, 721))
    fig, axs = plt.subplots(1, 3, figsize=(10.0, 2.8), sharey=True)
    a, b, c = axs
    for D, col in [(10e-3, MAGENTA), (15e-3, TEAL), (27e-3, GREY)]:
        B = piston(D, f0, th)
        a.plot(np.degrees(th), db20((D / 27e-3) ** 2 * B), color=col, lw=1.4)
        b.plot(np.degrees(th), db10(qfactor(D, f0) / qfactor(27e-3, f0) * B ** 2), color=col, lw=1.4)
    a.set_title("a) Same Membrane Velocity", loc="left", fontsize=10)
    b.set_title("b) Same Radiated Power", loc="left", fontsize=10)
    a.set_ylabel("Level re 27 mm on axis (dB)")
    # c) measured, band 20 to 45 kHz, energy
    f, az = meas["f"], meas["az"]
    sel = (f >= 20e3) & (f <= 45e3)
    E27 = (meas["mag_27"][:, sel] ** 2).mean(1)
    for key, col in [("10h", MAGENTA), ("15", TEAL), ("27", GREY)]:
        E = (meas["mag_" + key][:, sel] ** 2).mean(1)
        c.plot(az, db10(E / E27[90]), color=col, lw=1.4)
    c.set_title("c) Measured, 20 to 45 kHz", loc="left", fontsize=10)
    for ax in axs:
        ax.set_xlim(-90, 90)
        ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
        ax.set_xlabel("Azimuth $\\theta$ ($^\\circ$)")
        ax.set_ylim(-40, 5)
    h = [plt.Line2D([], [], color=col, lw=1.4) for col in (MAGENTA, TEAL, GREY)]
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.legend(h, ["10 mm (piston, printed horn)", "15 mm (piston, printed baffle)", "27 mm (piston, bare transducer)"],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, **LEG)
    print_lines(fig).savefig(FIG / "message.pdf")
    plt.close(fig)
    # numbers for the text
    num("msgFkHz", f0 / 1e3)
    num("msgAxisTen", 20 * np.log10((10 / 27) ** 2), "{:.0f}")
    num("msgAxisFifteen", 20 * np.log10((15 / 27) ** 2), "{:.0f}")
    t60 = np.radians(60)
    num("msgSixtyBig", db20(piston(27e-3, f0, t60)), "{:.0f}")
    num("msgSeventyBig", db20(piston(27e-3, f0, np.radians(70))), "{:.0f}")
    num("msgSixtySmallVel", db20((10 / 27) ** 2 * piston(10e-3, f0, t60)), "{:.0f}")
    q = qfactor(10e-3, f0) / qfactor(27e-3, f0)
    num("msgPowAxisTen", db10(q), "{:.0f}")
    num("msgPowSixtyTen", db10(q * piston(10e-3, f0, t60) ** 2), "{:.0f}")
    E10 = (meas["mag_10h"][:, sel] ** 2).mean(1)
    i60 = [np.argmin(np.abs(az - 60)), np.argmin(np.abs(az + 60))]
    num("measAxisHorn", db10(E10[90] / E27[90]), "{:.0f}")
    num("measSixtyBare", np.mean([db10(E27[i] / E27[90]) for i in i60]), "{:.0f}")
    num("measSixtyHorn", np.mean([db10(E10[i] / E27[90]) for i in i60]), "{:.0f}")


# ------------------------------------------------------------------ figure 2: a line of emitters
def fig_line():
    N, D = 8, 27e-3
    d = D / N
    fig = plt.figure(figsize=(9.6, 3.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.62, 1.6])
    a = fig.add_subplot(gs[0])
    py = (np.arange(1, N + 1) - (N + 1) / 2) * d
    a.plot(py * 1e3, np.zeros(N), "o", color=INK, ms=4)     # print_lines: the eight dots stay apart
    a.annotate("", xy=(0, 9), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.4))
    a.annotate("", xy=(9, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4))
    a.text(-0.8, 8.3, "$x$", color=MAGENTA)
    a.text(9.5, 1.2, "$y$", color=TEAL)
    a.annotate("", xy=(py[0] * 1e3, -4.0), xytext=(py[1] * 1e3, -4.0),
               arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8))
    a.text((py[0] + py[1]) / 2 * 1e3, -7.6, "$d$", ha="center")
    a.annotate("", xy=(py[0] * 1e3 - d / 2e-3, -9), xytext=(py[-1] * 1e3 + d / 2e-3, -9),
               arrowprops=dict(arrowstyle="<->", color=GREY, lw=0.8))
    a.text(0, -11.8, "$D = N_e \\cdot d$", ha="center", color=GREY)
    a.set_ylim(-14.5, 11.5)   # x limits are set after the layout, so that the panel is as tall as panel b at equal scale
    a.set_xlabel("$y$ (mm)")
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.grid(False)
    a.set_title("a) Eight Emitters, Top View", loc="left", fontsize=10)

    b = fig.add_subplot(gs[1])
    th = np.radians(np.linspace(-90, 90, 1441))
    for f, col in [(20e3, MAGENTA), (50e3, TEAL), (80e3, GREY)]:
        b.plot(np.degrees(th), db20(np.sinc(D * np.sin(th) * f / C)), color=col, lw=1.4,
               label=f"{f/1e3:.0f} kHz, continuous line")
    b.plot(np.degrees(th[::24]), db20(line_array(N, d, 80e3, th[::24])), "o", color=GREY, ms=3.2, mfc="none",
           label=f"80 kHz, {N} emitters")
    b.set_xlim(-90, 90)
    b.set_ylim(-40, 3)
    b.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    b.set_xlabel("Azimuth $\\theta$ ($^\\circ$)")
    b.set_ylabel("$B_e(\\theta)$ (dB)")
    b.set_title("b) Directivity of a 27 mm Line", loc="left", fontsize=10)
    h, l = b.get_legend_handles_labels()
    b.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, **LEG)
    fig.tight_layout()
    bb = a.get_position()
    w, h = bb.width * fig.get_figwidth(), bb.height * fig.get_figheight()
    half = 26 * w / h / 2
    a.set_xlim(half, -half)
    print_lines(fig).savefig(FIG / "line.pdf")
    plt.close(fig)
    num("lineN", N)
    num("lineDmm", D * 1e3)
    num("lineDmmSpacing", d * 1e3, "{:.1f}")
    num("lineLamEighty", C / 80e3 * 1e3, "{:.1f}")
    for f, name in [(20e3, "Twenty"), (50e3, "Fifty"), (80e3, "Eighty")]:
        s = C / (D * f)
        num("lineNull" + name, np.degrees(np.arcsin(s)) if s < 1 else 90, "{:.0f}")
        s3 = 0.4429 * C / (D * f)
        num("lineHalf" + name, np.degrees(np.arcsin(min(s3, 1))), "{:.0f}")


# ------------------------------------------------------------------ figure 3: the circular piston
def fig_piston():
    th = np.radians(np.linspace(-90, 90, 361))
    f = np.linspace(20e3, 80e3, 241)
    fig = plt.figure(figsize=(10.0, 2.75))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.06, 0.5, 1.15], wspace=0.25)
    ims = []
    for k, (D, title) in enumerate([(27e-3, "a) Piston of 27 mm"), (10e-3, "b) Piston of 10 mm")]):
        ax = fig.add_subplot(gs[k])
        B = db20(piston(D, f[None, :], th[:, None]))
        im = ax.pcolormesh(np.degrees(th), f / 1e3, B.T, cmap=CMAP, vmin=-40, vmax=0, shading="auto",
                           rasterized=True)
        ims.append(im)
        z3 = half_width_deg(D, f)
        ax.plot(z3, f / 1e3, color="w", lw=0.8, ls="--")
        ax.plot(-z3, f / 1e3, color="w", lw=0.8, ls="--")
        ax.set_xticks([-90, -45, 0, 45, 90])
        ax.set_xlabel("Azimuth $\\theta$ ($^\\circ$)")
        if k == 0:
            ax.set_ylabel("Frequency $f$ (kHz)")
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(False)
    cb = fig.colorbar(ims[1], cax=fig.add_subplot(gs[2]))
    cb.set_label("$B_e$ (dB)")
    c = fig.add_subplot(gs[4])
    for D, col in DIAM:
        c.plot(f / 1e3, 2 * half_width_deg(D, f), color=col, lw=1.4, label=f"$D$ = {D*1e3:.0f} mm")
    c.set_xlim(20, 80)
    c.set_ylim(0, 185)
    c.set_xlabel("Frequency $f$ (kHz)")
    c.set_ylabel("Half-power width $2\\zeta_{3\\mathrm{dB}}$ ($^\\circ$)")
    c.set_title("c) Width of the Beam", loc="left", fontsize=10)
    c.legend(loc="upper right", **LEG)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.17, top=0.9)
    print_lines(fig).savefig(FIG / "piston.pdf")
    plt.close(fig)
    num("xHalf", X3, "{:.2f}")
    num("xNull", X0, "{:.2f}")
    num("cHalf", X3 / np.pi, "{:.2f}")
    num("cNull", X0 / np.pi, "{:.2f}")
    for D, dn in [(27e-3, "Big"), (10e-3, "Small"), (15e-3, "Mid")]:
        for fq, fn in [(20e3, "Twenty"), (40e3, "Forty"), (80e3, "Eighty")]:
            num("width" + dn + fn, 2 * half_width_deg(D, fq), "{:.0f}")
    # fraction of the frontal hemisphere (solid angle) within -6 dB, for the text
    for Dc, fc, name in [(27e-3, 20e3, "BigTwenty"), (27e-3, 80e3, "BigEighty"), (10e-3, 80e3, "SmallEighty")]:
        z = np.linspace(0, np.pi / 2, 20001)
        inside = piston(Dc, fc, z) ** 2 >= 10 ** (-0.6)
        num("cover" + name, 100 * np.trapz(np.sin(z) * inside, z), "{:.0f}")
    # frequency above which the 10 mm piston is narrower than 90 deg full width
    num("omniSmallKHz", X3 * C / (np.pi * 10e-3 * np.sin(np.radians(45))) / 1e3, "{:.0f}")


# ------------------------------------------------------------------ figure 5: level against field of view
def fig_tradeoff():
    D = np.linspace(2e-3, 40e-3, 400)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.0, 3.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
    for f, col in [(20e3, MAGENTA), (50e3, TEAL), (80e3, GREY)]:
        a.plot(D * 1e3, db10(qfactor(D, f)), color=col, lw=1.4, label=f"{f/1e3:.0f} kHz")
    a.plot(D * 1e3, db10(2 * np.ones_like(D)), color=INK, lw=0.8, ls=":")
    a.text(39, 3.8, "half space, $Q = 2$", ha="right", fontsize=8)
    a.set_xlim(0, 40)
    a.set_ylim(0, 32)
    a.set_xlabel("Diameter $D$ (mm)")
    a.set_ylabel("Directivity index DI (dB)")
    a.set_title("a) Directivity Index of a Piston", loc="left", fontsize=10)
    a.legend(loc="upper left", **LEG)

    # b) where a reflector stays detectable: r_max(theta) = r0 (E(theta)/E_ref)^(1/4), band 20 to 80 kHz
    r0 = 5.0
    th = np.radians(np.linspace(-90, 90, 721))
    E27 = band_energy(27e-3, th)
    Eref = E27[np.argmin(np.abs(th))]
    Eh = band_energy(10e-3, th, scale=(10 / 27) ** 4 * np.ones_like(BAND))
    Eq = band_energy(10e-3, th, scale=qfactor(10e-3, BAND) / qfactor(27e-3, BAND))
    curves = [(Eq, MAGENTA, "10 mm, ideal horn (same power)"), (Eh, TEAL, "10 mm, hole (same velocity)"),
              (E27, GREY, "27 mm, bare piston")]
    for E, col, lab in curves:
        r = r0 * (E / Eref) ** 0.25
        b.plot(r * np.sin(th), r * np.cos(th), color=col, lw=1.4, label=lab)
    b.annotate("", xy=(0, 0.9), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.4))
    b.annotate("", xy=(0.9, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4))
    b.plot(0, 0, "o", color=INK, ms=4)
    b.text(-0.1, 0.8, "$x$", color=MAGENTA, fontsize=9)
    b.text(0.9, 0.12, "$y$", color=TEAL, fontsize=9)
    for ang in (30, 60):
        for sg in (1, -1):
            t = np.radians(sg * ang)
            b.plot([0, 6 * np.sin(t)], [0, 6 * np.cos(t)], color="#d9d9d9", lw=0.5, zorder=0)
            b.text(5.6 * np.sin(t), 5.6 * np.cos(t), f"{ang}$^\\circ$", fontsize=7, color=GREY, ha="center")
    b.set_xlim(5.5, -5.5)
    b.set_ylim(-0.3, 5.6)
    b.set_aspect("equal")
    b.set_xlabel("$y$ (m)")
    b.set_ylabel("$x$ (m)")
    b.set_title("b) Detection Range in a Top View", loc="left", fontsize=10)
    h, l = b.get_legend_handles_labels()
    b.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, **LEG)
    fig.tight_layout()
    print_lines(fig).savefig(FIG / "tradeoff.pdf")
    plt.close(fig)
    num("rZero", r0)
    for E, name in [(Eq, "Horn"), (Eh, "Hole"), (E27, "Bare")]:
        rr = r0 * (E / Eref) ** 0.25
        for ang, an in [(0, "Zero"), (45, "FortyFive"), (70, "Seventy")]:
            num("range" + name + an, rr[np.argmin(np.abs(np.degrees(th) - ang))], "{:.1f}")
    for f, fn in [(20e3, "Twenty"), (50e3, "Fifty"), (80e3, "Eighty")]:
        num("diBig" + fn, db10(qfactor(27e-3, f)), "{:.0f}")
        num("diSmall" + fn, db10(qfactor(10e-3, f)), "{:.0f}")
    num("diBandBig", db10(np.mean(qfactor(27e-3, BAND))), "{:.0f}")
    num("diBandSmall", db10(np.mean(qfactor(10e-3, BAND))), "{:.0f}")


# ------------------------------------------------------------------ figure 6: measured directivities
def fig_measured(meas):
    f, az = meas["f"], meas["az"]
    sel = (f >= 20e3) & (f <= 45e3)
    fs = f[sel]
    ref = meas["mag_27"][90, sel].max()
    fig = plt.figure(figsize=(10.0, 5.3))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.55, wspace=0.32)
    names = [("27", "a) Bare Transducer, 27 mm"), ("15", "b) Baffle, 15 mm"), ("10h", "c) Horn, 10 mm")]
    for k, (key, title) in enumerate(names):
        ax = fig.add_subplot(gs[0, k])
        M = db20(meas["mag_" + key][:, sel] / ref)
        im = ax.pcolormesh(az, fs / 1e3, M.T, cmap=CMAP, vmin=-40, vmax=0, shading="auto", rasterized=True)
        ax.set_xticks([-90, -45, 0, 45, 90])
        ax.set_xlabel("Azimuth $\\theta$ ($^\\circ$)")
        if k == 0:
            ax.set_ylabel("Frequency $f$ (kHz)")
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(False)
    cb = fig.colorbar(im, ax=fig.axes[:3], fraction=0.02, pad=0.02)
    cb.set_label("Level re max. of a) (dB)")

    # d) the bare transducer against the piston model, single frequencies
    d = fig.add_subplot(gs[1, 0:2])
    th = np.radians(az)
    for fq, col in [(25e3, MAGENTA), (35e3, TEAL), (45e3, GREY)]:
        i = np.argmin(np.abs(f - fq))
        m = meas["mag_27"][:, i]
        d.plot(az, db20(m / m[90]), color=col, lw=1.2, label=f"measured, {fq/1e3:.0f} kHz")
        d.plot(az, db20(piston(27e-3, fq, th)), color=col, lw=1.0, ls="--", label=f"piston, {fq/1e3:.0f} kHz")
    d.set_xlim(-90, 90)
    d.set_ylim(-45, 3)
    d.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    d.set_xlabel("Azimuth $\\theta$ ($^\\circ$)")
    d.set_ylabel("$B_e(\\theta)$ (dB)")
    d.set_title("d) Bare Transducer Against the 27 mm Piston", loc="left", fontsize=10)
    d.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3, **LEG)

    # e) on-axis spectra of the baffled transducers relative to the bare one
    e = fig.add_subplot(gs[1, 2])
    for key, col, lab in [("10h", MAGENTA, "horn, 10 mm"), ("15", TEAL, "baffle, 15 mm")]:
        e.plot(fs / 1e3, db20(meas["mag_" + key][90, sel] / meas["mag_27"][90, sel]), color=col, lw=1.2, label=lab)
    e.axhline(0, color=GREY, lw=0.8)
    e.set_xlim(20, 45)
    e.set_ylim(-35, 5)
    e.set_xlabel("Frequency $f$ (kHz)")
    e.set_ylabel("On axis re bare (dB)")
    e.set_title("e) Spectrum on the Axis", loc="left", fontsize=10)
    e.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1, **LEG)
    print_lines(fig).savefig(FIG / "measured.pdf")
    plt.close(fig)

    # numbers: -6 dB width of the bare transducer against the model, band numbers, notches
    def width6(m):
        p = db20(m / m[90])
        k = 90
        lo = k
        while lo > 0 and p[lo - 1] > -6:
            lo -= 1
        hi = k
        while hi < len(p) - 1 and p[hi + 1] > -6:
            hi += 1
        return az[hi] - az[lo]
    i40 = np.argmin(np.abs(f - 40e3))
    num("measWidthForty", width6(meas["mag_27"][:, i40]))
    x6 = brentq(lambda x: jinc(x) - 0.5, 1.0, 3.5)
    num("modelWidthForty", 2 * np.degrees(np.arcsin(x6 * C / (np.pi * 27e-3 * 40e3))))
    i25 = np.argmin(np.abs(f - 25e3))
    num("measWidthTwentyFive", width6(meas["mag_27"][:, i25]))
    num("modelWidthTwentyFive", 2 * np.degrees(np.arcsin(x6 * C / (np.pi * 27e-3 * 25e3))))
    E = {k: (meas["mag_" + k][:, sel] ** 2).mean(1) for k in ("27", "22", "15", "10h")}
    z = np.radians(np.abs(az))
    P27 = np.sum(E["27"] * np.sin(z))
    for k, n in [("15", "Fifteen"), ("10h", "Horn"), ("22", "TwentyTwo")]:
        num("bandAxis" + n, db10(E[k][90] / E["27"][90]), "{:.1f}")
        num("bandPow" + n, db10(np.sum(E[k] * np.sin(z)) / P27), "{:.1f}")
        i45 = [np.argmin(np.abs(az - 45)), np.argmin(np.abs(az + 45))]
        num("bandFortyFive" + n, np.mean([db10(E[k][i] / E["27"][90]) for i in i45]), "{:.0f}")
    i45 = [np.argmin(np.abs(az - 45)), np.argmin(np.abs(az + 45))]
    num("bandFortyFiveBare", np.mean([db10(E["27"][i] / E["27"][90]) for i in i45]), "{:.0f}")
    # models over the same band, for the table: hole (same velocity) and ideal horn (same power), on the axis
    fb = fs
    for Dh, n in [(15e-3, "Fifteen"), (10e-3, "Horn")]:
        num("modelHole" + n, db10((Dh / 27e-3) ** 4), "{:.1f}")
        num("modelIdeal" + n, db10(np.mean(qfactor(Dh, fb)) / np.mean(qfactor(27e-3, fb))), "{:.1f}")
        # same-power model of the horizontal-slice power is 0 dB by construction
    rel = db20(meas["mag_10h"][90, sel] / meas["mag_27"][90, sel])
    num("notchHornDb", -rel.min(), "{:.0f}")
    num("notchHornKHz", fs[np.argmin(rel)] / 1e3, "{:.0f}")
    num("measFmaxKHz", 45)
    num("measN", len(az))
    num("measFsKHz", meas["fs"] / 1e3, "{:.1f}")


# ------------------------------------------------------------------ figure 8: the eRTIS call through the emitter
def taper(t, T, frac=0.05):
    """Raised-cosine ramps over frac of the duration at both ends (copied from 4.1)."""
    r = frac * T
    a = np.clip(t / r, 0, 1) * np.clip((T - t) / r, 0, 1)
    a = np.where((t < 0) | (t > T), 0.0, a)
    return np.where(a < 1, 0.5 - 0.5 * np.cos(np.pi * a), 1.0)


def hfm(t, f0=80e3, f1=20e3, T=2.5e-3):
    """Hyperbolic FM, the eRTIS call of Note 9 over 80 to 20 kHz (copied from 4.1)."""
    b = (1 / f1 - 1 / f0) / T
    tt = np.clip(t, 0, T)
    return taper(t, T) * np.cos(2 * np.pi / b * np.log1p(b * f0 * tt))


def fig_ertis():
    n = 4096
    t = np.arange(n) / FS
    s = hfm(t)
    Sb = np.fft.fft(s)
    fr = np.fft.fftfreq(n, 1 / FS)
    pos = fr > 0
    UP = 8
    P = np.abs(Sb[pos]) ** 2
    qb = np.sum(P * qfactor(27e-3, fr[pos])) / np.sum(P)
    qs = np.sum(P * qfactor(10e-3, fr[pos])) / np.sum(P)
    gain = {"Big": 1.0, "Small": np.sqrt(qs / qb)}       # the 10 mm emitter at the same radiated power
    angles = [(0, MAGENTA), (20, TEAL), (40, AMBER), (60, GREY)]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(10.0, 2.9), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    rows = {}
    ref0 = None
    for D, key, ax in [(27e-3, "Big", b), (10e-3, "Small", c)]:
        for ang, col in angles:
            B = gain[key] * piston(D, np.abs(fr), np.radians(ang))
            # the echo carries B_e once (emitter to reflector), the matched filter multiplies by S_b^*
            Y = np.abs(Sb) ** 2 * B * 2 * pos
            Yu = np.zeros(UP * n, complex)
            Yu[: n // 2] = Y[: n // 2]
            y = np.roll(np.fft.ifft(Yu) * UP, UP * n // 2)
            lag = (np.arange(UP * n) - UP * n // 2) / (UP * FS)
            env = np.abs(y)
            if ref0 is None:
                ref0 = env.max()
            p = (env / env.max()) ** 2
            k = int(np.argmax(p))
            lo, hi = k, k
            while p[lo] >= 0.5:
                lo -= 1
            while p[hi] >= 0.5:
                hi += 1
            w = (hi - lo) / (UP * FS) * C / 2 * 1e3
            rows[(key, ang)] = (db20(env.max() / ref0), w)
            rr = lag * C / 2 * 1e3
            sl = (rr > -25) & (rr < 25)
            ax.plot(rr[sl], db20(env[sl] / ref0), color=col, lw=1.3)
            if key == "Big":
                fpl = fr[pos]
                sel = (fpl > 10e3) & (fpl < 90e3)
                E = P * piston(D, fpl, np.radians(ang)) ** 2
                if ang == 0:
                    Eref = E.max()
                a.plot(fpl[sel] / 1e3, db10(E[sel] / Eref), color=col, lw=1.3, label=f"$\\zeta$ = {ang}$^\\circ$")
    a.set_xlim(10, 90)
    a.set_ylim(-45, 3)
    a.set_xlabel("Frequency $f$ (kHz)")
    a.set_ylabel("Energy spectrum (dB)")
    a.set_title("a) Radiated Spectrum, 27 mm", loc="left", fontsize=10)
    for ax, title in [(b, "b) Echo Envelope, 27 mm"), (c, "c) Echo Envelope, 10 mm")]:
        ax.set_xlim(-25, 25)
        ax.set_ylim(-40, 3)
        ax.set_xlabel("Range offset (mm)")
        ax.set_title(title, loc="left", fontsize=10)
    b.set_ylabel("Matched-filter envelope (dB)")
    c.set_yticklabels([])
    h, l = a.get_legend_handles_labels()
    fig.tight_layout()
    legend_below(fig, h, l, ncol=4, y=0.02)
    print_lines(fig).savefig(FIG / "ertis.pdf")
    plt.close(fig)
    angn = {0: "Zero", 20: "Twenty", 40: "Forty", 60: "Sixty"}
    for (key, ang), (lev, w) in rows.items():
        num("ert" + key + "Lev" + angn[ang], lev, "{:.0f}")
        num("ert" + key + "Wid" + angn[ang], w, "{:.1f}")
    num("ertShift", db10(qs / qb), "{:.0f}")
    # first null of the 27 mm piston at 40 and 60 deg (kHz)
    for ang in (20, 40, 60):
        num("ertNull" + angn[ang], X0 * C / (np.pi * 27e-3 * np.sin(np.radians(ang))) / 1e3, "{:.0f}")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    meas = dict(np.load(DATA / "baffle_measurements.npz"))
    fig_message(meas)
    fig_line()
    fig_piston()
    fig_tradeoff()
    fig_measured(meas)
    fig_ertis()
    with open(FIG / "numbers.tex", "w", encoding="utf-8") as fh:
        fh.write("% generated by code/make_figures.py, do not edit\n")
        for k, v in NUM.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


if __name__ == "__main__":
    main()
