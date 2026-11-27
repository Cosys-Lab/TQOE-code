"""Figures and numbers for book note 2.1, "Sound in Air". Writes figures/*.pdf and figures/numbers.tex.

Built up from simple to complex:
  1. the message figure: the two-way loss of the echo of a point reflector against range at four frequencies, and the
     range at which that loss reaches a budget, against frequency (spreading is the same for all, absorption is not),
  2. the speed of sound against temperature and humidity (ideal-gas mixture of dry air and water vapor),
  3. wavelengths against frequency, with the size of things,
  4. spherical spreading: the field of a baffled piston (Rayleigh integral, one frequency), the on-axis level of the
     piston against an omnidirectional source of the same power, and the two-way slopes of a point and a wall,
  5. absorption against frequency and humidity (ISO 9613-1),
  6. the broadband eRTIS call (hyperbolic sweep, 2.5 ms, 80 to 20 kHz) after a round trip through the air: the echo
     spectrum and the matched-filter envelope at several ranges,
  7. the eRTIS image of a sonar that assumes c = 343 m/s in air that is colder or warmer.

Atmospheric absorption after ISO 9613-1 (pure-tone formula), copied from the Sonar Is Loud draft
(`Drafts/Sonar Is Loud/code/make_figures.py`, which copied it from `2026 - Bat ERTF Meshes/batertf/dataset.py`,
commit 86b4c27). The hyperbolic call and the matched filter are copied from book note 4.1.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.optimize import brentq
from scipy.special import j1

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402

FIG = HERE / "figures"
C = 343.0
FS = 450e3
UP = 8
INK = "#252D32"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)
NUM = {}
RG = 8.314462          # J/(mol K), gas constant
M_DRY = 28.9645e-3     # kg/mol, dry air
M_H2O = 18.015e-3      # kg/mol, water vapor


WORDS = {20: "Twenty", 40: "Forty", 60: "Sixty", 80: "Eighty", 100: "Hundred", 150: "OneFifty"}


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


def legend_below(fig, handles, labels, ncol=4, y=-0.02):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **LEG)


def legend_under(ax, ncol=2, y=-0.24, handles=None, labels=None):
    """Legend below one panel, outside the axes."""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **LEG)


# ------------------------------------------------------------------ physics of the medium
def psat_ratio(temp_c):
    """Saturation vapor pressure of water over the reference pressure 101.325 kPa (ISO 9613-1)."""
    T = temp_c + 273.15
    return 10 ** (-6.8346 * (273.16 / T) ** 1.261 + 4.6151)


def molar_h2o(temp_c, rh_pct, pressure_kpa=101.325):
    """Molar fraction of water vapor (0..1)."""
    return rh_pct / 100 * psat_ratio(temp_c) / (pressure_kpa / 101.325)


def speed_of_sound(temp_c, rh_pct=0.0):
    """Ideal-gas mixture of dry air (Cp = 7/2 R) and water vapor (Cp = 4 R): c = sqrt(Cp/Cv R T / M)."""
    x = molar_h2o(temp_c, rh_pct)
    cp = (1 - x) * 3.5 * RG + x * 4.0 * RG
    cv = cp - RG
    m = (1 - x) * M_DRY + x * M_H2O
    return np.sqrt(cp / cv * RG * (temp_c + 273.15) / m)


def absorption_db_per_m(f, temperature_c=20.0, humidity_pct=50.0, pressure_kpa=101.325):
    """ISO 9613-1 pure-tone absorption A_air(f) in dB/m (copied, see the module docstring)."""
    f = np.asarray(f, float)
    T, T0, T01 = temperature_c + 273.15, 293.15, 273.16
    pa = pressure_kpa / 101.325
    h = humidity_pct * 10 ** (-6.8346 * (T01 / T) ** 1.261 + 4.6151) / pa
    fro = pa * (24 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    frn = pa * (T / T0) ** -0.5 * (9 + 280 * h * np.exp(-4.170 * ((T / T0) ** (-1 / 3) - 1)))
    return 8.686 * f ** 2 * (1.84e-11 / pa * (T / T0) ** 0.5 + (T / T0) ** -2.5 * (
        0.01275 * np.exp(-2239.1 / T) / (fro + f ** 2 / fro) + 0.1068 * np.exp(-3352.0 / T) / (frn + f ** 2 / frn)))


def relax_freqs(temperature_c=20.0, humidity_pct=50.0):
    T, T0 = temperature_c + 273.15, 293.15
    h = humidity_pct * 10 ** (-6.8346 * (273.16 / T) ** 1.261 + 4.6151)
    fro = 24 + 4.04e4 * h * (0.02 + h) / (0.391 + h)
    frn = (T / T0) ** -0.5 * (9 + 280 * h * np.exp(-4.170 * ((T / T0) ** (-1 / 3) - 1)))
    return fro, frn


def classical_db_per_m(f, temperature_c=20.0):
    T, T0 = temperature_c + 273.15, 293.15
    return 8.686 * f ** 2 * 1.84e-11 * (T / T0) ** 0.5


def loss_point(r, f, **kw):
    """Two-way loss (dB) of the echo of a point reflector, re the echo at 1 m without absorption."""
    return 40 * np.log10(r) + 2 * r * absorption_db_per_m(f, **kw)


# ------------------------------------------------------------------ calls and matched filter (from note 4.1)
def taper(t, T, frac=0.05):
    r = frac * T
    a = np.clip(t / r, 0, 1) * np.clip((T - t) / r, 0, 1)
    a = np.where((t < 0) | (t > T), 0.0, a)
    return np.where(a < 1, 0.5 - 0.5 * np.cos(np.pi * a), 1.0)


def hfm(t, f0=80e3, f1=20e3, T=2.5e-3):
    b = (1 / f1 - 1 / f0) / T
    tt = np.clip(t, 0, T)
    return taper(t, T) * np.cos(2 * np.pi / b * np.log1p(b * f0 * tt))


def width3(lag, y):
    p = np.abs(y) ** 2
    p = p / p.max()
    k = int(np.argmax(p))
    lo = k
    while p[lo] >= 0.5:
        lo -= 1
    hi = k
    while p[hi] >= 0.5:
        hi += 1
    dt = lag[1] - lag[0]
    left = lo + (0.5 - p[lo]) / (p[lo + 1] - p[lo])
    right = hi - 1 + (p[hi - 1] - 0.5) / (p[hi - 1] - p[hi])
    return (right - left) * dt


# ------------------------------------------------------------------ figure 1: the message
FREQS = [(20e3, MAGENTA), (40e3, TEAL), (60e3, AMBER), (80e3, GREY)]


def fig_message():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.2), layout="constrained")
    r = np.logspace(np.log10(0.2), np.log10(20), 400)
    a.plot(r, 40 * np.log10(r), color=INK, lw=1.0, ls="--", label="spreading only")
    for f, col in FREQS:
        a.plot(r, loss_point(r, f), color=col, lw=1.6, label=f"{f / 1e3:.0f} kHz")
    a.set_xscale("log")
    a.set_xlim(0.2, 20)
    a.set_ylim(-30, 130)
    a.set_xlabel("Range $r$ (m)")
    a.set_ylabel("Two-way loss (dB re 1 m)")
    a.set_title("a) Two-Way Loss Against Range", loc="left", fontsize=10)

    f = np.linspace(5e3, 200e3, 400)
    for budget, col in [(100, MAGENTA), (80, TEAL), (60, AMBER)]:
        rmax = np.array([brentq(lambda rr: loss_point(rr, ff) - budget, 0.5, 1e4) for ff in f])
        b.plot(f / 1e3, rmax, color=col, lw=1.6, label=f"budget {budget} dB")
    b.axvspan(20, 80, color=GREY, alpha=0.15, lw=0)
    b.text(50, 1.15, "eRTIS band", ha="center", fontsize=8, color=INK)
    b.set_yscale("log")
    b.set_xlim(5, 200)
    b.set_ylim(1, 400)
    b.set_xlabel("Frequency $f$ (kHz)")
    b.set_ylabel("Range $r$ (m)")
    b.set_title("b) Reachable Range Against Frequency", loc="left", fontsize=10)
    # each legend inside its own panel, where the curves leave room (figure pass 2026-11-24)
    a.legend(loc="upper left", **LEG)
    b.legend(loc="upper right", **LEG)
    print_lines(fig).savefig(FIG / "message.pdf")
    plt.close(fig)

    # numbers of the message
    for ff in (20e3, 40e3, 60e3, 80e3):
        num(f"lossFive{WORDS[int(ff / 1e3)]}", loss_point(5.0, ff))
    num("lossFiveSpread", 40 * np.log10(5.0))
    for budget, name in [(80, "Eighty"), (100, "Hundred")]:
        for ff, fn in [(20e3, "Twenty"), (80e3, "EightyK"), (150e3, "OneFifty")]:
            num(f"rmax{name}{fn}", brentq(lambda rr: loss_point(rr, ff) - budget, 0.5, 1e4), "{:.1f}")
        num(f"rmax{name}Spread", 10 ** (budget / 40), "{:.0f}")


# ------------------------------------------------------------------ figure 2: speed of sound
def fig_speed():
    temps = np.linspace(-10, 40, 200)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.2), layout="constrained")
    for rh, col in [(0, MAGENTA), (50, TEAL), (100, AMBER)]:
        a.plot(temps, speed_of_sound(temps, rh), color=col, lw=1.6, label=f"{rh}% relative humidity")
    tf = np.arange(-10, 41, 5)
    a.plot(tf, 331.3 * np.sqrt(1 + tf / 273.15), "o", color=INK, mfc="white", ms=4, mew=0.9, ls="none", zorder=5,
           label=r"$331.3\sqrt{1 + T_C/273.15}$, dry air")
    a.axhline(C, color=GREY, lw=0.6, ls=":")
    a.text(-9, C + 0.8, "343 m/s", fontsize=8, color=INK)
    a.set_xlabel(r"Air temperature $T_C$ ($^\circ$C)")
    a.set_ylabel("Speed of sound $c$ (m/s)")
    a.set_title("a) Speed of Sound", loc="left", fontsize=10)
    a.set_xlim(-10, 40)
    a.set_ylim(320, 372)                                 # room above the curves for the legend

    # b) the effect of humidity alone
    rh = np.linspace(0, 100, 200)
    for temp, col in [(35.0, MAGENTA), (20.0, TEAL), (0.0, AMBER)]:
        b.plot(rh, speed_of_sound(temp, rh) - speed_of_sound(temp, 0), color=col, lw=1.6,
               label=rf"{temp:.0f}$^\circ$C")
    b.set_xlabel("Relative humidity $h_r$ (%)")
    b.set_ylabel("Increase of $c$ over dry air (m/s)")
    b.set_title("b) Effect of Humidity", loc="left", fontsize=10)
    b.set_xlim(0, 100)
    a.legend(loc="upper left", **LEG)
    b.legend(loc="upper left", **LEG)
    print_lines(fig).savefig(FIG / "speed.pdf")
    plt.close(fig)

    num("cZeroDry", speed_of_sound(0.0, 0), "{:.1f}")
    num("cTwentyDry", speed_of_sound(20.0, 0), "{:.1f}")
    num("cThirtyFiveDry", speed_of_sound(35.0, 0), "{:.1f}")
    num("cSlope", (speed_of_sound(21.0, 0) - speed_of_sound(19.0, 0)) / 2, "{:.2f}")
    num("cSlopePct", (speed_of_sound(21.0, 0) - speed_of_sound(19.0, 0)) / 2 / speed_of_sound(20.0, 0) * 100,
        "{:.2f}")
    num("cHumTwenty", speed_of_sound(20.0, 100) - speed_of_sound(20.0, 0), "{:.1f}")
    num("cHumThirty", speed_of_sound(30.0, 100) - speed_of_sound(30.0, 0), "{:.1f}")
    num("cHumZero", speed_of_sound(0.0, 100) - speed_of_sound(0.0, 0), "{:.2f}")
    num("cTwentyFifty", speed_of_sound(20.0, 50), "{:.1f}")
    num("errFiveCold", 5 * (C / speed_of_sound(0.0, 50) - 1) * 100, "{:.0f}")
    num("errFiveWarm", 5 * (1 - C / speed_of_sound(35.0, 50)) * 100, "{:.0f}")
    num("errFiveTenK", 5 * (1 - speed_of_sound(20.0, 0) / speed_of_sound(30.0, 0)) * 100, "{:.1f}")   # apparent range r*c20/c30
    num("msPerM", 2 / C * 1e3, "{:.2f}")
    num("pingFive", 2 * 5 / C * 1e3, "{:.0f}")
    num("rateFive", C / (2 * 5), "{:.0f}")
    num("windSpeed", 5, "{:.0f}")
    num("windPct", 5 / C * 100, "{:.1f}")
    # temperature step that changes c as much as the wind does
    num("windKelvin", 5 / ((speed_of_sound(21.0, 0) - speed_of_sound(19.0, 0)) / 2), "{:.0f}")


# ------------------------------------------------------------------ figure 3: wavelengths
def fig_sizes():
    f = np.logspace(np.log10(1e3), np.log10(1e6), 300)
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax.axvspan(20, 80, color=GREY, alpha=0.15, lw=0)
    ax.text(40, 0.25, "eRTIS\nband", ha="center", fontsize=8, color=INK)
    ax.axvspan(1, 20, color=GREY, alpha=0.06, lw=0)
    ax.text(4.5, 0.25, "audible", ha="center", fontsize=8, color=INK)
    ax.loglog(f / 1e3, C / f * 1e3, color=MAGENTA, lw=1.8, label="sound in air, $c$ = 343 m/s")
    ax.loglog(f / 1e3, 1500 / f * 1e3, color=GREY, lw=1.2, ls="--", label="sound in water, $c$ = 1500 m/s")
    things = [(400, "a person (shoulders)"), (40, "a table leg"), (8, "a power cable"),
              (3, "a small insect"), (0.1, "a hair")]
    for size, label in things:
        ax.axhline(size, color=INK, lw=0.5, ls=":")
        ax.text(1.05e3, size, label, fontsize=8, va="center", ha="left", color=INK)
    ax.set_xlim(1, 1000)
    ax.set_ylim(0.08, 2000)
    ax.set_xlabel("Frequency $f$ (kHz)")
    ax.set_ylabel(r"Wavelength $\lambda$ (mm)")
    ax.set_title("Wavelength Against the Size of Things", loc="left", fontsize=10)
    h, l = ax.get_legend_handles_labels()
    fig.tight_layout()
    legend_below(fig, h, l, ncol=2, y=0.0)
    fig.savefig(FIG / "sizes.pdf")
    plt.close(fig)
    for ff in (20e3, 40e3, 80e3):
        num(f"lam{WORDS[int(ff / 1e3)]}", C / ff * 1e3, "{:.1f}")
    num("lamHalfEighty", C / 80e3 / 2 * 1e3, "{:.1f}")
    num("lamWaterEighty", 1500 / 80e3 * 1e3, "{:.0f}")
    num("lamRadar", 299792458 / 77e9 * 1e3, "{:.1f}")
    num("lamLight", 500, "{:.0f}")


# ------------------------------------------------------------------ figure 4: spherical spreading
A_PISTON = 0.02     # m, piston radius (40 mm diameter, an example)
F_SPREAD = 40e3


def piston_field(x, y, f=F_SPREAD, a=A_PISTON, step=0.7e-3):
    """Complex pressure (arbitrary units) of a baffled circular piston in the YZ-plane, facing x, in the plane z = 0,
    from the Rayleigh integral sum over surface elements: p ~ sum exp(-j 2 pi R / lambda) / R."""
    g = np.arange(-a, a + step / 2, step)
    gy, gz = np.meshgrid(g, g)
    keep = gy ** 2 + gz ** 2 <= a ** 2
    py, pz = gy[keep], gz[keep]
    kw = 2 * np.pi * f / C
    out = np.zeros(x.shape, complex)
    xf, yf, of = x.ravel(), y.ravel(), out.ravel()
    for s in range(0, xf.size, 2000):
        R = np.sqrt(xf[s:s + 2000, None] ** 2 + (yf[s:s + 2000, None] - py) ** 2 + pz ** 2)
        of[s:s + 2000] = np.sum(np.exp(-1j * kw * R) / R, axis=1) * step ** 2
    return of.reshape(x.shape)


def piston_on_axis(z, f=F_SPREAD, a=A_PISTON):
    """|p/p0| on the axis of a baffled piston, exact: 2 |sin(pi/lambda (sqrt(z^2 + a^2) - z))|."""
    kw = 2 * np.pi * f / C
    return 2 * np.abs(np.sin(kw / 2 * (np.sqrt(z ** 2 + a ** 2) - z)))


def piston_di(f=F_SPREAD, a=A_PISTON):
    ka = 2 * np.pi * f / C * a
    return 10 * np.log10(ka ** 2 / (1 - j1(2 * ka) / ka))


def fig_spreading():
    # three square panels of one height (Fable review, 2026-11-25): a) is wider in the grid to leave room for its
    # color bar, b) and c) carry their legends inside
    fig = plt.figure(figsize=(10.4, 3.6), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 1, 1])
    fig.get_layout_engine().set(wspace=0.12)              # keep the color bar label of a) apart from the label of b)
    a = fig.add_subplot(gs[0])
    b = fig.add_subplot(gs[1])
    c = fig.add_subplot(gs[2])

    # a) top view of the field: x up the page, y to the left
    xs = np.linspace(0.005, 0.6, 240)
    ys = np.linspace(-0.3, 0.3, 240)
    Y, X = np.meshgrid(ys, xs)
    p = piston_field(X, Y)
    ref = np.abs(piston_field(np.array([0.6]), np.array([0.0])))[0]
    L = 20 * np.log10(np.abs(p) / ref + 1e-12)
    im = a.pcolormesh(-ys, xs, L, cmap=CMAP, vmin=-30, vmax=20, shading="auto", rasterized=True)
    a.set_xticks([-0.2, 0, 0.2])
    a.set_xticklabels(["0.2", "0", "$-0.2$"])
    a.set_xlabel("$y$ (m), positive to the left")
    a.set_ylabel("$x$ (m)")
    a.set_aspect("equal")
    a.grid(False)
    rd = np.pi * A_PISTON ** 2 / (C / F_SPREAD)
    a.axhline(rd, color="white", lw=0.7, ls="--")
    a.text(-0.29, rd + 0.01, "$\\pi a^2/\\lambda$", color="white", fontsize=8, ha="left", va="bottom")
    # triad
    a.plot(0, 0.0, "o", color=INK, ms=4, clip_on=False, zorder=5)
    a.annotate("", xy=(0, 0.1), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=MAGENTA, lw=1.4))
    a.annotate("", xy=(-0.1, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.4))
    a.text(0.015, 0.1, "$x$", color=MAGENTA, fontsize=9)
    a.text(-0.11, 0.025, "$y$", color="white", fontsize=9, ha="center", va="bottom")   # clear of the axis
    cb = fig.colorbar(im, ax=a, fraction=0.06, pad=0.08)
    cb.set_label("Level (dB)", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    a.set_title("a) Field of a Piston", loc="left", fontsize=10)
    a.set_anchor("N"); cb.ax.set_anchor("N")              # the three titles at one height

    # b) one way, on axis: piston against an omnidirectional source of the same power
    z = np.logspace(np.log10(0.003), np.log10(10), 3000)
    di = piston_di()
    far1 = (2 * np.pi * F_SPREAD / C) * A_PISTON ** 2 / 2       # far-field |p/p0| at 1 m
    piston = 20 * np.log10(piston_on_axis(z) / far1)            # dB re the far field of the piston at 1 m
    omni = -20 * np.log10(z) - di
    b.plot(z, piston, color=MAGENTA, lw=1.5, label="piston")
    b.plot(z, -20 * np.log10(z), color=MAGENTA, lw=0.8, ls="--", label="$1/r$")
    b.plot(z, omni, color=GREY, lw=1.5, label="omni")
    b.axvline(rd, color=INK, lw=0.6, ls=":")
    for x, lab, ha in ((rd / 1.15, "near field", "right"), (rd * 1.15, "far field", "left")):
        b.text(x, 40, lab, fontsize=8, ha=ha, va="top", color=INK, zorder=6,
               bbox=dict(fc="white", ec="none", pad=0.6))
    b.annotate("", xy=(3, -20 * np.log10(3)), xytext=(3, -20 * np.log10(3) - di),
               arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8))
    b.text(3.4, -20 * np.log10(3) - di / 2, f"DI\n{di:.0f} dB", fontsize=8, va="center", color=INK)
    b.set_xscale("log")
    b.set_xlim(0.003, 10)
    b.set_ylim(-85, 45)                                   # room under the curves for the legend
    b.set_xlabel("Range $r$ (m)")
    b.set_ylabel("Level (dB re piston at 1 m)")
    b.set_title("b) Level on the Axis", loc="left", fontsize=10)      # short: the three titles collided

    # c) two way: point reflector and wall (image source)
    r = np.logspace(np.log10(0.2), np.log10(10), 200)
    c.plot(r, -20 * np.log10(2 * r) + 20 * np.log10(2), color=TEAL, lw=1.6, label=r"wall: $20\log_{10} r$")
    c.plot(r, -40 * np.log10(r), color=AMBER, lw=1.6, label="point: $40\\log_{10} r$")
    c.set_xscale("log")
    c.set_xlim(0.2, 10)
    c.set_ylim(-70, 30)                                   # room under the curves for the legend
    c.set_xlabel("Range $r$ (m)")
    c.set_ylabel("Echo level (dB re 1 m)")
    c.set_title("c) Two-Way Spreading", loc="left", fontsize=10)
    b.legend(loc="lower left", **LEG)
    c.legend(loc="lower left", **LEG)                    # below the curves, which end at -40 dB
    print_lines(fig).savefig(FIG / "spreading.pdf")
    plt.close(fig)

    num("pistonDiamMm", 2 * A_PISTON * 1e3, "{:.0f}")
    num("fSpread", F_SPREAD / 1e3, "{:.0f}")
    num("rayleighCm", rd * 100, "{:.0f}")
    num("pistonDI", di, "{:.0f}")
    num("aCollimateCm", np.sqrt(5.0 * (C / F_SPREAD) / np.pi) * 100, "{:.0f}")
    num("kaPiston", 2 * np.pi * F_SPREAD / C * A_PISTON, "{:.1f}")
    # -3 dB half beam width of the piston in the far field
    th = np.linspace(1e-4, np.pi / 2, 20000)
    xk = 2 * np.pi * F_SPREAD / C * A_PISTON * np.sin(th)
    d = np.abs(2 * j1(xk) / xk)
    num("pistonHalfBeam", np.degrees(th[np.argmax(d < 1 / np.sqrt(2))]), "{:.0f}")


# ------------------------------------------------------------------ figure 5: absorption
def fig_absorption():
    f = np.logspace(np.log10(5e3), np.log10(200e3), 300)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.3), layout="constrained")
    for rh, col in [(10, AMBER), (30, TEAL), (50, MAGENTA), (80, GREY)]:
        a.loglog(f / 1e3, absorption_db_per_m(f, 20.0, rh), color=col, lw=1.6, label=f"{rh}% humidity")
    a.loglog(f / 1e3, classical_db_per_m(f), color=INK, lw=0.8, ls="--", label="classical part only")
    a.axvspan(20, 80, color=GREY, alpha=0.15, lw=0)
    a.set_xlim(5, 200)
    a.set_ylim(1e-4, 20)                                  # room under the curves for the legend
    a.set_xlabel("Frequency $f$ (kHz)")
    a.set_ylabel(r"Absorption $A_{\mathrm{air}}(f)$ (dB/m)")
    a.set_title("a) Against Frequency", loc="left", fontsize=10)

    rh = np.linspace(1, 100, 300)
    for temp, ls in [(0.0, ":"), (20.0, "-"), (35.0, "--")]:
        for ff, col in [(40e3, TEAL), (80e3, MAGENTA)]:
            b.plot(rh, absorption_db_per_m(ff, temp, rh), color=col, lw=1.5, ls=ls)
    b.set_xlim(0, 100)
    b.set_ylim(0, 6.5)                                    # room above the curves for the legend
    b.set_xlabel("Relative humidity $h_r$ (%)")
    b.set_ylabel(r"Absorption $A_{\mathrm{air}}(f)$ (dB/m)")
    b.set_title("b) Against Humidity", loc="left", fontsize=10)
    extra = [Line2D([], [], color=MAGENTA, lw=1.5), Line2D([], [], color=TEAL, lw=1.5),
             Line2D([], [], color=INK, lw=1.2, ls="--"), Line2D([], [], color=INK, lw=1.2, ls="-"),
             Line2D([], [], color=INK, lw=1.2, ls=":")]
    lx = ["80 kHz", "40 kHz", r"35$^\circ$C", r"20$^\circ$C", r"0$^\circ$C"]
    a.legend(loc="lower right", ncol=2, **LEG)
    b.legend(extra, lx, loc="upper left", ncol=3, **LEG)
    print_lines(fig).savefig(FIG / "absorption.pdf")
    plt.close(fig)

    for ff in (20e3, 40e3, 60e3, 80e3, 100e3, 150e3):
        num(f"abs{WORDS[int(ff / 1e3)]}", absorption_db_per_m(ff, 20.0, 50.0), "{:.2f}")
    num("absClassEighty", classical_db_per_m(80e3), "{:.2f}")
    num("absClassPct", classical_db_per_m(80e3) / absorption_db_per_m(80e3, 20, 50) * 100, "{:.0f}")
    fro, frn = relax_freqs(20.0, 50.0)
    num("frO", fro / 1e3, "{:.0f}")
    num("frN", frn, "{:.0f}")
    # humidity of the maximum at 80 and 40 kHz, 20 C
    for ff, nm in [(80e3, "Eighty"), (40e3, "Forty")]:
        a_rh = absorption_db_per_m(ff, 20.0, rh)
        num(f"rhMax{nm}", rh[np.argmax(a_rh)], "{:.0f}")
        num(f"absMax{nm}", a_rh.max(), "{:.1f}")
        num(f"absDry{nm}", absorption_db_per_m(ff, 20.0, 10.0), "{:.1f}")
        num(f"absWet{nm}", absorption_db_per_m(ff, 20.0, 90.0), "{:.1f}")
    num("absEightyCold", absorption_db_per_m(80e3, 0.0, 50.0), "{:.1f}")
    num("absEightyWarm", absorption_db_per_m(80e3, 35.0, 50.0), "{:.1f}")
    # distance where one-way absorption equals the one-way spreading loss from 1 m: 20 log r = A r
    # (g = A r - 20 log10 r has its minimum at r* = 8.686 / A, the crossing we want lies beyond it)
    for ff in (20e3, 40e3, 80e3):
        aa = absorption_db_per_m(ff, 20.0, 50.0)
        rs = 8.686 / aa
        g = lambda rr: aa * rr - 20 * np.log10(rr)
        num(f"cross{WORDS[int(ff / 1e3)]}", brentq(g, rs, 1e5) if g(rs) < 0 else 1.0, "{:.1f}")
    num("twoWayTenEighty", 2 * 10 * absorption_db_per_m(80e3, 20.0, 50.0), "{:.0f}")
    num("twoWayTenTwenty", 2 * 10 * absorption_db_per_m(20e3, 20.0, 50.0), "{:.0f}")


# ------------------------------------------------------------------ figure 6: the broadband call after the air
RANGES = [(0.5, MAGENTA), (2.0, TEAL), (5.0, AMBER), (10.0, GREY)]


def echo_after_air(r, n=8192, temp=20.0, rh=50.0):
    """Spectrum of the call, of the echo of a point reflector at r after two-way absorption (spreading removed),
    and the analytic matched-filter output of that echo with the sent call."""
    t = np.arange(n) / FS
    s = hfm(t)
    S = np.fft.fft(s)
    f = np.fft.fftfreq(n, 1 / FS)
    att = 10 ** (-2 * r * absorption_db_per_m(np.abs(f), temp, rh) / 20)
    E = S * att
    Y = E * np.conj(S) * 2 * (f > 0)
    Yu = np.zeros(UP * n, complex)
    Yu[: n // 2] = Y[: n // 2]
    y = np.fft.ifft(Yu) * UP
    return f, S, E, np.arange(UP * n) / (UP * FS), y


def fig_broadband():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.2), gridspec_kw=dict(width_ratios=[1, 1]))
    f, S, _, lag, y0 = echo_after_air(0.0)
    pos = (f > 5e3) & (f < 100e3)
    ref = np.max(np.abs(S[pos]) ** 2)
    a.plot(f[pos] / 1e3, 10 * np.log10(np.abs(S[pos]) ** 2 / ref), color=INK, lw=1.0, ls="--", label="sent call")
    widths, cents, bws, peaks = {}, {}, {}, {}
    mf_ref = np.abs(y0).max()
    for r, col in RANGES:
        f, S, E, lag, y = echo_after_air(r)
        e2 = np.abs(E[pos]) ** 2
        a.plot(f[pos] / 1e3, 10 * np.log10(e2 / ref + 1e-12), color=col, lw=1.5, label=f"echo, $r$ = {r:g} m")
        y = np.roll(y, len(y) // 2)
        k0 = int(np.argmax(np.abs(y)))
        rr = (lag - lag[k0]) * C / 2 * 1e3
        sel = np.abs(rr) < 30
        b.plot(rr[sel], np.abs(y[sel]) / np.abs(y).max(), color=col, lw=1.5)
        widths[r] = width3(lag, y) * C / 2 * 1e3
        fp = f[(f > 0)]
        ep = np.abs(E[f > 0]) ** 2
        cents[r] = np.sum(fp * ep) / np.sum(ep)
        bws[r] = np.sqrt(np.sum((fp - cents[r]) ** 2 * ep) / np.sum(ep))
        peaks[r] = 20 * np.log10(np.abs(y).max() / mf_ref)
    y0 = np.roll(y0, len(y0) // 2)
    k0 = int(np.argmax(np.abs(y0)))
    rr = (lag - lag[k0]) * C / 2 * 1e3
    sel = np.abs(rr) < 30
    b.plot(rr[sel], np.abs(y0[sel]) / np.abs(y0).max(), color=INK, lw=0.9, ls="--")
    a.set_xlim(5, 100)
    a.set_ylim(-60, 3)
    a.set_xlabel("Frequency $f$ (kHz)")
    a.set_ylabel("Energy spectrum (dB)")
    a.set_title("a) Echo Spectrum, Spreading Removed", loc="left", fontsize=10)
    b.set_xlim(-30, 30)
    b.set_ylim(0, 1.05)
    b.set_xlabel("Range around the peak (mm)")
    b.set_ylabel("Envelope (normalized)")
    b.set_title("b) Matched-Filter Envelope", loc="left", fontsize=10)
    h, l = a.get_legend_handles_labels()
    fig.tight_layout()
    legend_below(fig, h, l, ncol=5, y=0.02)
    print_lines(fig).savefig(FIG / "broadband.pdf")
    plt.close(fig)

    _, S0, _, lag0, y0 = echo_after_air(0.0)
    num("wZero", width3(lag0, y0) * C / 2 * 1e3, "{:.1f}")
    fpos = np.fft.fftfreq(8192, 1 / FS)
    e0 = np.abs(S0[fpos > 0]) ** 2
    c0 = np.sum(fpos[fpos > 0] * e0) / np.sum(e0)
    num("centZero", c0 / 1e3, "{:.0f}")
    for r, nm in [(0.5, "Half"), (2.0, "Two"), (5.0, "Five"), (10.0, "Ten")]:
        num(f"w{nm}", widths[r], "{:.1f}")
        num(f"cent{nm}", cents[r] / 1e3, "{:.0f}")
        num(f"peak{nm}", -peaks[r], "{:.0f}")
    # range at which the two-way absorption at 80 kHz removes 20 dB
    for r, nm in [(5.0, "Five"), (10.0, "Ten")]:
        num(f"diff{nm}", 2 * r * (absorption_db_per_m(80e3, 20, 50) - absorption_db_per_m(20e3, 20, 50)), "{:.0f}")
    num("rTwentyDbEighty", 20 / (2 * absorption_db_per_m(80e3, 20, 50)), "{:.1f}")
    num("rTwentyDbForty", 20 / (2 * absorption_db_per_m(40e3, 20, 50)), "{:.1f}")


# ------------------------------------------------------------------ figure 7: a wrong speed of sound in the image
WARP_GAIN = 3          # the displacements in panel a) of the warp figure are drawn three times enlarged


def fig_warp():
    fig = plt.figure(figsize=(10.4, 3.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.7, 1, 1], wspace=0.45)
    a = fig.add_subplot(gs[0])
    b = fig.add_subplot(gs[1])
    c = fig.add_subplot(gs[2])
    cases = [(35.0, AMBER, "s"), (0.0, GREY, "o")]
    # only the reflectors at 3 and 5 m, each joined to its two images by a thin line, so that the small
    # displacements can be seen at print size (Fable review, 2026-11-25)
    for rr in (3.0, 5.0):
        for th in np.radians([-60, -30, 0, 30, 60]):
            x0, y0 = rr * np.sin(th), rr * np.cos(th)
            for temp, col, mk in cases:
                ratio = C / speed_of_sound(temp, 50)
                ri = rr * ratio
                si = np.clip(np.sin(th) * ratio, -1, 1)
                ci = np.sqrt(1 - si ** 2)
                xi, yi = x0 + WARP_GAIN * (ri * si - x0), y0 + WARP_GAIN * (ri * ci - y0)   # displacement enlarged
                a.plot([x0, xi], [y0, yi], "-", color=col, lw=0.8, zorder=2)
                a.plot(xi, yi, mk, color=col, ms=3, mfc="none", mew=0.9, zorder=3)
            a.plot(x0, y0, "^", color=INK, ms=4.5, mfc=INK, zorder=4)          # smaller: print_lines scales markers by 1.4
    a.plot(0, 0, "o", color=INK, ms=4)
    a.annotate("", xy=(0, 0.7), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=MAGENTA, lw=1.4))
    a.annotate("", xy=(0.7, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.4))
    a.text(-0.1, 0.6, "$x$", color=MAGENTA, fontsize=9)
    a.text(0.75, 0.12, "$y$", color=TEAL, fontsize=9)
    a.set_xlim(6.0, -6.0)                                  # room for the enlarged images at 60 degrees
    a.set_ylim(-0.3, 5.6)
    a.set_aspect("equal", adjustable="datalim")            # as tall as b) and c), titles at one height
    a.set_xlabel("$y$ (m)")
    a.set_ylabel("$x$ (m)")
    a.set_title("a) Image, Assuming 343 m/s", loc="left", fontsize=10)

    temps = np.linspace(-10, 40, 200)
    ratio = C / speed_of_sound(temps, 50)
    for rr, col in [(1.0, MAGENTA), (3.0, TEAL), (5.0, AMBER)]:
        b.plot(temps, rr * (ratio - 1) * 100, color=col, lw=1.5, label=f"$r$ = {rr:.0f} m")
    b.axhline(0, color=INK, lw=0.6)
    b.set_xlabel(r"Air temperature $T_C$ ($^\circ$C)")
    b.set_ylabel("Range error (cm)")
    b.set_title("b) Range Error", loc="left", fontsize=10)
    for th, col in [(20, MAGENTA), (40, TEAL), (60, AMBER)]:
        err = np.degrees(np.arcsin(np.clip(np.sin(np.radians(th)) * ratio, -1, 1))) - th
        c.plot(temps, err, color=col, lw=1.5, ls="-", label=f"$\\theta$ = {th}$^\\circ$")
    c.axhline(0, color=INK, lw=0.6)
    c.set_xlabel(r"Air temperature $T_C$ ($^\circ$C)")
    c.set_ylabel(r"Azimuth error ($^\circ$)")
    c.set_title("c) Azimuth Error", loc="left", fontsize=10)
    h = [Line2D([], [], marker="^", color=INK, ls="none", ms=4.5),
         Line2D([], [], marker="s", color=AMBER, mfc="none", ls="none", ms=3.8),
         Line2D([], [], marker="o", color=GREY, mfc="none", ls="none", ms=3.8)]
    l = ["true reflector", "imaged at 35$^\\circ$C", "imaged at 0$^\\circ$C"]
    a.legend(h, l, loc="upper center", ncol=2, columnspacing=0.8, handletextpad=0.3, borderaxespad=0.2, **LEG)   # in the free top of a)
    b.legend(loc="upper right", **LEG)
    c.legend(loc="upper right", **LEG)
    print_lines(fig).savefig(FIG / "warp.pdf")
    plt.close(fig)

    ratio_w = C / speed_of_sound(35.0, 50)
    ratio_c = C / speed_of_sound(0.0, 50)
    num("warpGain", WARP_GAIN)
    num("warpErrRangeWarm", 5 * (1 - ratio_w) * 100, "{:.0f}")
    num("warpErrRangeCold", 5 * (ratio_c - 1) * 100, "{:.0f}")
    num("warpErrDirWarm", 60 - np.degrees(np.arcsin(np.sin(np.radians(60)) * ratio_w)), "{:.1f}")
    num("warpErrDirCold", np.degrees(np.arcsin(np.sin(np.radians(60)) * ratio_c)) - 60, "{:.1f}")
    num("warpErrDirWarmTwenty", 20 - np.degrees(np.arcsin(np.sin(np.radians(20)) * ratio_w)), "{:.1f}")
    num("cWarmFifty", speed_of_sound(35.0, 50), "{:.1f}")
    num("cColdFifty", speed_of_sound(0.0, 50), "{:.1f}")
    # cell sizes for comparison: range resolution of the full band, and the -3 dB beam width of note 12 is not used
    num("resFull", C / (2 * 60e3) * 1e3, "{:.1f}")


def write_numbers():
    lines = ["% generated by code/make_figures.py, do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in NUM.items()]
    (FIG / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    fig_message()
    fig_speed()
    fig_sizes()
    fig_spreading()
    fig_absorption()
    fig_broadband()
    fig_warp()
    write_numbers()


if __name__ == "__main__":
    main()
