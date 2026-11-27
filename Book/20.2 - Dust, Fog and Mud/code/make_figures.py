"""Figures and numbers for book note 21.2, "Dust, Fog and Mud". Writes figures/*.pdf and figures/numbers.tex.

Built up from simple to complex:
  1. the message figure: the range profile of a lidar and of a sonar towards a wall, in clear air and in dense fog
     (single-scattering lidar equation, broadband sonar echo with the matched filter),
  2. one particle and one frequency, then the whole band: the extinction of light (anomalous diffraction) and the
     loss of sound (viscous drag on the particles, Rayleigh scattering) per unit of mass concentration against
     particle radius, the loss of sound in fog over the eRTIS band next to the absorption of the air itself, and the
     transmission loss of a film of mud over a microphone port (mass law),
  3. fusion: occupancy grids of a corridor with a glass pane and a cloud of smoke, from a lidar, from a 16-microphone
     ULA sonar, and fused.

Everything is simulated. The particle sizes, concentrations, visibilities and lidar parameters are assumed, typical
values chosen for the illustration, not measurements. Atmospheric absorption after ISO 9613-1 is copied from book
note 2.1 (code/make_figures.py), the hyperbolic call from the same file (which copied it from 4.1).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, LogFormatterSciNotation, NullFormatter, NullLocator

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402

FIG = HERE / "figures"
C = 343.0
RHO_AIR = 1.204          # kg/m^3 at 20 C
MU_AIR = 1.81e-5         # Pa s, dynamic viscosity of air at 20 C
FS = 450e3
INK = "#252D32"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)
NUM = {}

# assumed conditions (typical values for the illustration, not measurements)
A_FOG = 5e-6             # m, droplet radius of fog
RHO_W = 1000.0           # kg/m^3, water
V_FOG = 30.0             # m, meteorological visibility of the dense fog of Fig. 1
LIDAR_RATIO = 20.0       # sr, extinction-to-backscatter ratio assumed for the fog droplets
WALL_R = 8.0             # m, range of the wall in Fig. 1
WALL_RHO = 0.3           # diffuse (Lambertian) reflectance of the wall for the lidar
LIDAR_PULSE = 4e-9       # s, lidar pulse length
RHO_MUD = 1800.0         # kg/m^3, wet mud


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


def legend_below(fig, handles, labels, ncol=4, y=-0.02):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **LEG)


# ------------------------------------------------------------------ physics (copied from 2.1)
def absorption_db_per_m(f, temperature_c=20.0, humidity_pct=50.0, pressure_kpa=101.325):
    """ISO 9613-1 pure-tone absorption A_air(f) in dB/m (copied from book note 2.1)."""
    f = np.asarray(f, float)
    T, T0, T01 = temperature_c + 273.15, 293.15, 273.16
    pa = pressure_kpa / 101.325
    h = humidity_pct * 10 ** (-6.8346 * (T01 / T) ** 1.261 + 4.6151) / pa
    fro = pa * (24 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    frn = pa * (T / T0) ** -0.5 * (9 + 280 * h * np.exp(-4.170 * ((T / T0) ** (-1 / 3) - 1)))
    return 8.686 * f ** 2 * (1.84e-11 / pa * (T / T0) ** 0.5 + (T / T0) ** -2.5 * (
        0.01275 * np.exp(-2239.1 / T) / (fro + f ** 2 / fro) + 0.1068 * np.exp(-3352.0 / T) / (frn + f ** 2 / frn)))


def taper(t, T, frac=0.05):
    r = frac * T
    a = np.clip(t / r, 0, 1) * np.clip((T - t) / r, 0, 1)
    a = np.where((t < 0) | (t > T), 0.0, a)
    return np.where(a < 1, 0.5 - 0.5 * np.cos(np.pi * a), 1.0)


def hfm(t, f0=80e3, f1=20e3, T=2.5e-3):
    b = (1 / f1 - 1 / f0) / T
    tt = np.clip(t, 0, T)
    return taper(t, T) * np.cos(2 * np.pi / b * np.log1p(b * f0 * tt))


# ------------------------------------------------------------------ particles: light and sound
def q_ext_ada(a, lam, m=1.33):
    """Extinction efficiency of a sphere in the anomalous diffraction approximation (van de Hulst)."""
    rho = 2 * (2 * np.pi * a / lam) * (m - 1)
    return 2 - 4 / rho * np.sin(rho) + 4 / rho ** 2 * (1 - np.cos(rho))


def light_db_per_m(a, conc, lam=905e-9, rho_p=RHO_W, m=1.33):
    """One-way extinction of light (dB/m) by spheres of radius a at mass concentration conc (kg/m^3)."""
    beta = 3 * q_ext_ada(a, lam, m) * conc / (4 * rho_p * a)
    return 10 * np.log10(np.e) * beta


def sound_drag_db_per_m(a, conc, f, rho_p=RHO_W):
    """One-way loss of sound (dB/m) by viscous drag on spheres of radius a (Stokes, oscillating flow).

    Intensity loss per particle = 6 pi mu a (1 + a/delta) |u_rel|^2 / 2, with u_rel the velocity of the air relative
    to the particle, u_rel / u = j w tau / (1 + j w tau), tau = 2 rho_p a^2 / (9 mu). Intensity of the wave
    I = rho c |u|^2 / 2. Heat exchange and evaporation are left out.
    """
    w = 2 * np.pi * f
    n = conc / (rho_p * 4 / 3 * np.pi * a ** 3)
    delta = np.sqrt(2 * MU_AIR / (RHO_AIR * w))
    tau = 2 * rho_p * a ** 2 / (9 * MU_AIR)
    g = (w * tau) ** 2 / (1 + (w * tau) ** 2)
    k2 = n * 6 * np.pi * MU_AIR * a * (1 + a / delta) * g / (RHO_AIR * C)
    return 10 * np.log10(np.e) * k2


def sound_scatter_db_per_m(a, conc, f, rho_p=RHO_W):
    """One-way loss (dB/m) by Rayleigh scattering of rigid fixed spheres, sigma_s = 7 pi / 9 k^4 a^6."""
    n = conc / (rho_p * 4 / 3 * np.pi * a ** 3)
    k = 2 * np.pi * f / C
    return 10 * np.log10(np.e) * n * 7 * np.pi / 9 * k ** 4 * a ** 6


def lwc_for_visibility(V, a=A_FOG, lam=905e-9):
    beta = 3.912 / V
    return beta * 4 * RHO_W * a / (3 * q_ext_ada(a, lam))


def mass_law_db(thick, f, rho=RHO_MUD):
    """Normal-incidence transmission loss of a limp, closed layer of surface mass rho*thick in air."""
    ms = rho * thick
    return 10 * np.log10(1 + (2 * np.pi * f * ms / (2 * RHO_AIR * C)) ** 2)


# ------------------------------------------------------------------ 1. the whole message
def fig_message():
    lwc = lwc_for_visibility(V_FOG)
    beta = 3.912 / V_FOG
    num("visFog", V_FOG)
    num("aFogUm", A_FOG * 1e6)
    num("lwcFog", lwc * 1e3, "{:.2f}")
    num("betaFog", beta, "{:.2f}")
    num("wallR", WALL_R)
    num("lidarRatio", LIDAR_RATIO)
    num("wallRho", WALL_RHO, "{:.1f}")

    # a) lidar: single-scattering lidar equation, range profile smoothed by the pulse
    dr = 0.01
    r = np.arange(0.3, 12, dr)
    dr_pulse = 3e8 * LIDAR_PULSE / 2
    num("lidarPulseNs", LIDAR_PULSE * 1e9)
    kern = np.ones(int(round(dr_pulse / dr)))

    def lidar_profile(b):
        fog = (b / LIDAR_RATIO) * np.exp(-2 * b * r) / r ** 2 * dr
        wall = np.zeros_like(r)
        iw = int(round((WALL_R - r[0]) / dr))
        wall[iw] = WALL_RHO / np.pi * np.exp(-2 * b * WALL_R) / WALL_R ** 2
        p = np.convolve(fog + wall, kern, mode="same")
        p[r > WALL_R + dr_pulse] = 0
        return p

    p_clear = lidar_profile(0.0)
    p_fog = lidar_profile(beta)
    ref = p_clear.max()
    db = lambda p: 10 * np.log10(np.maximum(p / ref, 1e-12))
    wall_fog_db = db(p_fog)[np.abs(r - WALL_R) < dr_pulse].max()
    peak_fog_db = db(p_fog)[r < 3].max()
    num("lidarWallLoss", -wall_fog_db)
    num("lidarFogPeak", peak_fog_db)
    num("lidarFogPeakR", r[r < 3][np.argmax(p_fog[r < 3])], "{:.1f}")

    # b) sonar: broadband call, matched filter, one wall (mirror, 1/(2r) spreading), absorption + droplets
    T = 2.5e-3
    n = 2 ** 15
    t = np.arange(n) / FS
    s = hfm(t, T=T)
    S = np.fft.rfft(s)
    f = np.fft.rfftfreq(n, 1 / FS)
    t0 = 2 * WALL_R / C

    # analytic envelope via the one-sided spectrum
    def envelope(rh, extra):
        a_db = absorption_db_per_m(np.maximum(f, 1.0), humidity_pct=rh) + extra(f)
        H = 10 ** (-2 * WALL_R * a_db / 20) / (2 * WALL_R) * np.exp(-2j * np.pi * f * t0)
        Y = S * H * np.conj(S)
        full = np.zeros(n, complex)
        full[:len(Y)] = 2 * Y
        full[0] = Y[0]
        return np.abs(np.fft.ifft(full))

    zero = lambda f_: 0.0 * f_
    drop = lambda f_: sound_drag_db_per_m(A_FOG, lwc, np.maximum(f_, 1.0))
    e_clear = envelope(50.0, zero)
    e_fog = envelope(100.0, drop)
    e_ref = e_clear.max()
    rs = t * C / 2
    sdb = lambda e: 20 * np.log10(np.maximum(e / e_ref, 1e-9))
    sonar_fog_db = sdb(e_fog).max()
    num("sonarFogGain", sonar_fog_db, "{:.1f}")
    num("dropFortyDb", sound_drag_db_per_m(A_FOG, lwc, 40e3), "{:.3f}")
    num("dropFortyTwoWay", 2 * WALL_R * sound_drag_db_per_m(A_FOG, lwc, 40e3), "{:.2f}")
    num("airFortyFifty", absorption_db_per_m(40e3, humidity_pct=50.0), "{:.2f}")
    num("airFortyHundred", absorption_db_per_m(40e3, humidity_pct=100.0), "{:.2f}")

    # fog volume backscatter for the sonar, relative to the wall echo at the same range (40 kHz, one range cell)
    k = 2 * np.pi * 40e3 / C
    nfog = lwc / (RHO_W * 4 / 3 * np.pi * A_FOG ** 3)
    sig_bs = 25 / 36 * A_FOG ** 2 * (k * A_FOG) ** 4
    dr_cell = C / (2 * 60e3)
    psi_beam = 1.0                          # sr, a wide emitter beam (assumed)
    r1 = 1.0
    rev = nfog * sig_bs * dr_cell * psi_beam / r1 ** 2         # volume reverberation of the fog at 1 m
    wall1 = 1 / (2 * WALL_R) ** 2                               # wall echo intensity at WALL_R (mirror)
    rev_db = 10 * np.log10(rev / wall1)
    num("fogRevDb", rev_db)
    num("fogNdrop", nfog / 1e6, "{:.0f}")    # per cm^3
    noise_db = -60.0
    num("sonarNoise", -noise_db)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    ax = axes[0]
    ax.plot(r, db(p_clear), color=MAGENTA, lw=1.4)
    ax.plot(r, db(p_fog), color=GREY, lw=1.4)
    ax.plot([WALL_R], [17], marker="v", color=INK, ms=7, ls="")
    ax.set_xlim(0, 12)
    ax.set_ylim(-40, 20)
    ax.set_xlabel("Range $r$ (m)")
    ax.set_ylabel("Received power (dB)")
    ax.set_title("a) Lidar, 905 nm", fontsize=11)
    ax.legend([Line2D([], [], color=MAGENTA, lw=1.4), Line2D([], [], color=GREY, lw=1.4),
               Line2D([], [], color=INK, marker="v", ls="")], ["clear air", "dense fog", "wall"],
              loc="center right", **LEG)
    ax = axes[1]
    m = rs < 12
    ax.plot(rs[m], sdb(e_clear)[m], color=MAGENTA, lw=1.4)
    ax.plot(rs[m], sdb(e_fog)[m], color=GREY, lw=1.0, ls="--")
    ax.axhline(noise_db, color=GREY, lw=0.8, ls=":")
    ax.plot([0.3, 3], rev_db - 20 * np.log10(np.array([0.3, 3]) / r1), color=AMBER, lw=1.4)
    ax.plot([WALL_R], [12], marker="v", color=INK, ms=7, ls="")
    ax.set_xlim(0, 12)
    ax.set_ylim(-130, 20)
    ax.set_xlabel("Range $r$ (m)")
    ax.set_ylabel("Matched-filter envelope (dB)")
    ax.set_title("b) Sonar, 80 to 20 kHz", fontsize=11)
    h = [Line2D([], [], color=MAGENTA, lw=1.4), Line2D([], [], color=GREY, lw=1.0, ls="--"),
         Line2D([], [], color=AMBER, lw=1.4), Line2D([], [], color=GREY, lw=0.8, ls=":")]
    lab = ["clear air", "dense fog", "fog droplets", "noise floor"]
    ax.legend(h, lab, loc="upper left", **LEG)
    fig.tight_layout()
    print_lines(fig).savefig(FIG / "message.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 2. one particle, the band, the mud
def decades(ax, which, ticks):
    """A tick label at each decade of a logarithmic axis (plain numbers from 0.1 to 1000, powers of ten beyond)."""
    axis = ax.xaxis if which == "x" else ax.yaxis
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_minor_locator(NullLocator())
    plain = all(0.1 <= t <= 1000 for t in ticks)
    axis.set_major_formatter(
        (lambda t, _: f"{t:g}") if plain else LogFormatterSciNotation())
    axis.set_minor_formatter(NullFormatter())


def fig_particles():
    a = np.logspace(np.log10(0.05e-6), np.log10(1e-3), 400)
    conc = 1e-3                       # 1 g/m^3
    li = light_db_per_m(a, conc)
    li_dust = light_db_per_m(a, conc, rho_p=2500.0, m=1.5)
    sd = sound_drag_db_per_m(a, conc, 40e3)
    ss = sound_scatter_db_per_m(a, conc, 40e3)
    num("lightFiveUm", light_db_per_m(A_FOG, conc), "{:.1f}")
    num("soundFiveUm", sound_drag_db_per_m(A_FOG, conc, 40e3), "{:.3f}")
    num("scatFiveUm", sound_scatter_db_per_m(A_FOG, conc, 40e3), "{:.0e}")
    ratio = light_db_per_m(A_FOG, conc) / sound_drag_db_per_m(A_FOG, conc, 40e3)
    num("lightOverSound", ratio, "{:.0f}")
    i_pk = np.argmax(sd)
    num("dragPeakUm", a[i_pk] * 1e6, "{:.1f}")
    num("dragPeakDb", sd[i_pk], "{:.2f}")
    delta = np.sqrt(2 * MU_AIR / (RHO_AIR * 2 * np.pi * 40e3))
    num("deltaFortyUm", delta * 1e6, "{:.0f}")
    tau = 2 * RHO_W * A_FOG ** 2 / (9 * MU_AIR)
    num("omegaTauFog", 2 * np.pi * 40e3 * tau, "{:.0f}")

    # b) band: air at 50 and 100 %, droplets of the dense fog, and ten times the droplet loss
    f = np.linspace(20e3, 80e3, 200)
    lwc = lwc_for_visibility(V_FOG)
    air50 = absorption_db_per_m(f, humidity_pct=50.0)
    air100 = absorption_db_per_m(f, humidity_pct=100.0)
    dfog = sound_drag_db_per_m(A_FOG, lwc, f)
    num("airEightyHundred", absorption_db_per_m(80e3, humidity_pct=100.0), "{:.2f}")
    num("airTwentyHundred", absorption_db_per_m(20e3, humidity_pct=100.0), "{:.2f}")
    num("dropTenPct", 10 * sound_drag_db_per_m(A_FOG, lwc, 40e3) / absorption_db_per_m(40e3, humidity_pct=100.0)
        * 100, "{:.0f}")

    # c) mass law
    th = np.logspace(-6, -3, 200)
    for fk, w in ((20, "Twenty"), (40, "Forty"), (80, "Eighty")):
        num(f"mudTenUm{w}", mass_law_db(10e-6, fk * 1e3), "{:.0f}")
        num(f"mudMm{w}", mass_law_db(1e-3, fk * 1e3), "{:.0f}")
    num("mudRho", RHO_MUD)

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.3))
    ax = axes[0]
    for lo, hi, name in [(0.05e-6, 0.5e-6, "smoke"), (1e-6, 20e-6, "fog"), (100e-6, 1e-3, "drizzle, rain")]:
        ax.axvspan(lo * 1e6, hi * 1e6, color=GREY, alpha=0.10, lw=0)
        ax.text(np.sqrt(lo * hi) * 1e6, 2.5e2, name, ha="center", va="top", fontsize=8, color=INK)
    ax.loglog(a * 1e6, sd, color=MAGENTA, lw=1.6)
    ax.loglog(a * 1e6, ss, color=MAGENTA, lw=1.0, ls="--")
    ax.loglog(a * 1e6, li, color=GREY, lw=1.6)
    ax.loglog(a * 1e6, li_dust, color=GREY, lw=1.0, ls="--")
    ax.set_ylim(1e-4, 3e2)          # the factor between light and drag stays visible, scattering enters from below
    ax.set_xlim(0.05, 1000)
    decades(ax, "x", [0.1, 1, 10, 100, 1000])
    decades(ax, "y", [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100])
    ax.set_xlabel(r"Particle radius $a$ ($\mu$m)")
    ax.set_ylabel(r"Loss for 1 g/m$^3$ (dB/m)")
    ax.set_title("a) Loss Against Radius")
    ax.legend([Line2D([], [], color=GREY, lw=1.6), Line2D([], [], color=GREY, lw=1.0, ls="--"),
               Line2D([], [], color=MAGENTA, lw=1.6), Line2D([], [], color=MAGENTA, lw=1.0, ls="--")],
              ["light, water", "light, dust", "sound, drag", "sound, scattering"],
              loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1, **LEG)

    ax = axes[1]
    ax.plot(f / 1e3, air50, color=TEAL, lw=1.6)
    ax.plot(f / 1e3, air100, color=AMBER, lw=1.6)
    ax.plot(f / 1e3, dfog, color=MAGENTA, lw=1.6)
    ax.plot(f / 1e3, 10 * dfog, color=MAGENTA, lw=1.0, ls="--")
    ax.set_yscale("log")
    ax.set_xlim(20, 80)
    ax.set_ylim(5e-3, 10)
    decades(ax, "y", [1e-2, 1e-1, 1, 10])
    ax.set_xlabel("Frequency $f$ (kHz)")
    ax.set_ylabel("Loss (dB/m)")
    ax.set_title("b) Losses Over the Band")
    ax.legend([Line2D([], [], color=TEAL, lw=1.6), Line2D([], [], color=AMBER, lw=1.6),
               Line2D([], [], color=MAGENTA, lw=1.6), Line2D([], [], color=MAGENTA, lw=1.0, ls="--")],
              ["air, 50% humidity", "air, 100% humidity", "droplets, drag", "droplets, ten times"],
              loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1, **LEG)

    ax = axes[2]
    for fk, col in [(20, MAGENTA), (40, TEAL), (80, AMBER)]:
        ax.semilogx(th * 1e6, mass_law_db(th, fk * 1e3), color=col, lw=1.6, label=f"{fk} kHz")
    ax.set_xlim(1, 1000)
    decades(ax, "x", [1, 10, 100, 1000])
    ax.set_xlabel(r"Film thickness ($\mu$m)")
    ax.set_ylabel("Transmission loss (dB)")
    ax.set_title("c) Film of Mud")
    ax.legend(loc="upper left", **LEG)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(FIG / "particles.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 3. fusion of a lidar and a sonar
GRID = 0.05
X0, X1, Y0, Y1 = -0.5, 10.5, -2.0, 2.0
WALL_Y = 1.5
GLASS_X, GLASS_Y0, GLASS_Y1 = 6.5, -1.5, 0.4
END_X = 9.5
POLE = (3.5, 0.7, 0.06)
SMOKE = (2.2, 5.0)                  # x extent of the smoke, across the whole corridor
V_SMOKE = 8.0                       # m, visibility in the smoke (assumed)
H_SMOKE = 0.6                       # 1/m, rate of false (aerosol) returns of the lidar inside the smoke (assumed)
N_ULA = 16
F_ULA = 40e3
POSES = [0.0, 0.4, 0.8]
PINGS = 4
SONAR_THR = 0.3                     # detection threshold re the strongest echo (-10 dB), above the ULA sidelobes


def segments():
    """Hard surfaces as segments (x0, y0, x1, y1, kind)."""
    return [(-0.5, WALL_Y, END_X, WALL_Y, "wall"), (-0.5, -WALL_Y, END_X, -WALL_Y, "wall"),
            (END_X, -WALL_Y, END_X, WALL_Y, "wall"), (GLASS_X, GLASS_Y0, GLASS_X, GLASS_Y1, "glass")]


def ray_hits(px, py, th, glass_visible):
    """Distance along the ray to the first hard surface, and its kind."""
    dx, dy = np.cos(th), np.sin(th)
    best, kind = np.inf, None
    for x0, y0, x1, y1, k in segments():
        if k == "glass" and not glass_visible:
            continue
        ex, ey = x1 - x0, y1 - y0
        den = dx * ey - dy * ex
        if abs(den) < 1e-12:
            continue
        t = ((x0 - px) * ey - (y0 - py) * ex) / den
        u = ((x0 - px) * dy - (y0 - py) * dx) / den
        if t > 1e-6 and 0 <= u <= 1 and t < best:
            best, kind = t, k
    cx, cy, rr = POLE
    fx, fy = px - cx, py - cy
    b = fx * dx + fy * dy
    cc = fx * fx + fy * fy - rr * rr
    disc = b * b - cc
    if disc >= 0:
        t = -b - np.sqrt(disc)
        if 1e-6 < t < best:
            best, kind = t, "pole"
    return best, kind


def smoke_len(px, th, r):
    """Length of the ray inside the smoke up to range r."""
    c = np.cos(th)
    if abs(c) < 1e-9:
        return r if SMOKE[0] <= px <= SMOKE[1] else 0.0
    t0, t1 = sorted([(SMOKE[0] - px) / c, (SMOKE[1] - px) / c])
    return max(0.0, min(r, t1) - max(0.0, t0))


def cells_along(px, py, th, r):
    s = np.arange(0, r, GRID / 2)
    return px + s * np.cos(th), py + s * np.sin(th)


def to_idx(x, y):
    ix = np.floor((x - X0) / GRID).astype(int)
    iy = np.floor((y - Y0) / GRID).astype(int)
    ok = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY)
    return ix[ok], iy[ok]


NX = int(round((X1 - X0) / GRID))
NY = int(round((Y1 - Y0) / GRID))
L_FREE, L_OCC = -0.4, 1.2


def lidar_grid(rng, smoke=True):
    """Log-odds grid of a 2D lidar, plus a per-ray flag for unstable (aerosol) returns."""
    beta = 3.912 / V_SMOKE
    L = np.zeros((NX, NY))
    Lw = np.zeros((NX, NY))          # same, with suspect rays left out
    ths = np.deg2rad(np.arange(-60, 60.01, 0.5))
    n_susp = 0
    for px in POSES:
        for th in ths:
            ranges = []
            for _ in range(PINGS):
                r_true, kind = ray_hits(px, 0.0, th, glass_visible=False)
                r = r_true
                hit = True
                if smoke:
                    # first false return of the aerosol, inside the smoke
                    c = np.cos(th)
                    t_in = max(0.0, (SMOKE[0] - px) / c) if c > 0 else np.inf
                    t_out = (SMOKE[1] - px) / c if c > 0 else np.inf
                    z = rng.exponential(1 / H_SMOKE)
                    if t_in + z < min(t_out, r_true):
                        r = t_in + z
                    elif rng.random() > np.exp(-2 * beta * smoke_len(px, th, r_true)):
                        hit = False      # the hard return is too weak after the round trip through the smoke
                ranges.append(r if hit else np.nan)
            rr = np.array(ranges)
            suspect = np.sum(np.isfinite(rr)) < PINGS or np.nanstd(rr) > 0.1 if np.any(np.isfinite(rr)) else True
            n_susp += suspect
            for r in rr:
                if not np.isfinite(r):
                    continue
                xs, ys = cells_along(px, 0.0, th, max(r - GRID, 0))
                ix, iy = to_idx(xs, ys)
                upd = np.zeros((NX, NY), bool)
                upd[ix, iy] = True
                L[upd] += L_FREE
                ix, iy = to_idx(np.array([px + r * np.cos(th)]), np.array([r * np.sin(th)]))
                L[ix, iy] += L_OCC
                if not suspect:
                    Lw[upd] += L_FREE
                    Lw[ix, iy] += L_OCC
    return L, Lw, n_susp / (len(POSES) * len(ths))


def sonar_echoes(px):
    """Echoes (range, azimuth, amplitude) a sonar at (px, 0) receives: mirrors at stationary points, edges, pole."""
    ech = []
    # planes: foot of the perpendicular, if on the segment and not occluded
    for x0, y0, x1, y1, k in segments():
        ex, ey = x1 - x0, y1 - y0
        t = ((px - x0) * ex + (0 - y0) * ey) / (ex * ex + ey * ey)
        if 0 <= t <= 1:
            fx, fy = x0 + t * ex, y0 + t * ey
            r = np.hypot(fx - px, fy)
            th = np.arctan2(fy, fx - px)
            r_first, _ = ray_hits(px, 0.0, th, glass_visible=True)
            if abs(th) < np.deg2rad(60) and r_first > r - 0.02:
                ech.append((r, th, 1.0 / (2 * r)))
    # the free edge of the glass pane (weak, diffraction), and the pole (cylinder)
    for (ex_, ey_, amp) in [(GLASS_X, GLASS_Y1, 0.05), (POLE[0], POLE[1], 0.25)]:
        r = np.hypot(ex_ - px, ey_)
        th = np.arctan2(ey_, ex_ - px)
        r_first, _ = ray_hits(px, 0.0, th, glass_visible=True)
        if r_first > r - POLE[2] - 0.05:
            ech.append((r - (POLE[2] if amp == 0.25 else 0), th, amp / r))
    return ech


def ula_beam(th, th0, n=N_ULA, f=F_ULA):
    lam = C / f
    d = lam / 2
    p = (np.arange(n) - (n - 1) / 2) * d
    v = np.exp(1j * 2 * np.pi / lam * np.outer(p, np.sin(th)))
    w = np.exp(1j * 2 * np.pi / lam * p * np.sin(th0)) / n
    return np.abs(w.conj() @ v)


def sonar_grid(rng):
    L = np.zeros((NX, NY))
    th0s = np.deg2rad(np.arange(-60, 60.01, 1.0))
    dr = C / (2 * 60e3)
    r_ax = np.arange(0.2, 11, dr / 2)
    for px in POSES:
        ech = sonar_echoes(px)
        ref = max(e[2] for e in ech)
        for _ in range(PINGS):
            for th0 in th0s:
                col = np.zeros_like(r_ax)
                for r, th, amp in ech:
                    col += amp / ref * ula_beam(np.array([th]), th0)[0] * np.exp(-0.5 * ((r_ax - r) / (dr / 2)) ** 2)
                col += 0.01 * np.abs(rng.standard_normal(r_ax.size))
                det = np.nonzero(col > SONAR_THR)[0]
                if not det.size:
                    continue          # no echo is weak evidence for a sonar: a mirror may be there, turned away
                rmax = r_ax[det[0]]
                xs, ys = cells_along(px, 0.0, th0, max(rmax - 2 * GRID, 0))
                ix, iy = to_idx(xs, ys)
                upd = np.zeros((NX, NY), bool)
                upd[ix, iy] = True
                L[upd] += L_FREE / 2
                ix, iy = to_idx(np.array([px + rmax * np.cos(th0)]), np.array([rmax * np.sin(th0)]))
                L[ix, iy] += L_OCC
    bw = 0.89 * (C / F_ULA) / (N_ULA * C / F_ULA / 2)
    num("ulaBeamDeg", np.rad2deg(bw), "{:.0f}")
    return L


def truth_masks():
    xs = X0 + (np.arange(NX) + 0.5) * GRID
    ys = Y0 + (np.arange(NY) + 0.5) * GRID
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    occ = np.zeros_like(X, bool)
    occ |= (np.abs(np.abs(Y) - WALL_Y) < GRID) & (X <= END_X + GRID)
    occ |= (np.abs(X - END_X) < GRID) & (np.abs(Y) <= WALL_Y)
    glass = (np.abs(X - GLASS_X) < GRID) & (Y >= GLASS_Y0) & (Y <= GLASS_Y1)
    occ |= glass
    occ |= np.hypot(X - POLE[0], Y - POLE[1]) < POLE[2] + GRID
    return X, Y, occ, glass


def score(P, occ, glass):
    """Glass found (fraction of its length), wall found near the robot (fraction), false occupied cells."""
    from scipy.ndimage import binary_dilation
    det = P > 0.7
    near = binary_dilation(occ, iterations=3)
    X, Y, _, _ = truth_masks()
    det_d = binary_dilation(det, iterations=2)
    g = glass & (Y < GLASS_Y1 - GRID)
    wall = occ & (np.abs(np.abs(Y) - WALL_Y) < GRID) & (X > 0.5) & (X < SMOKE[0])
    false = det & ~near & (np.abs(Y) < WALL_Y - 2 * GRID)
    return dict(glass=float(np.mean(det_d[g])), wall=float(np.mean(det_d[wall])), false=int(false.sum()))


def fig_fusion(rng):
    L_lid, L_lid_w, frac_susp = lidar_grid(rng)
    L_son = sonar_grid(rng)
    num("lidarSuspectPct", 100 * frac_susp)
    # fusion: suspect lidar rays left out, then "occupied wins": the larger occupied evidence is kept, free evidence adds
    occ_ev = np.maximum(np.maximum(L_son, 0), np.maximum(L_lid_w, 0))
    free_ev = np.minimum(L_son, 0) + np.minimum(L_lid_w, 0)
    L_fus = np.where(occ_ev > 0, occ_ev, free_ev)
    P = lambda L: 1 / (1 + np.exp(-L))
    X, Y, occ, glass = truth_masks()
    s_l, s_s, s_f = score(P(L_lid), occ, glass), score(P(L_son), occ, glass), score(P(L_fus), occ, glass)
    num("falseLidar", s_l["false"])
    num("falseSonar", s_s["false"])
    num("falseFused", s_f["false"])
    for k, sc in (("Lidar", s_l), ("Sonar", s_s), ("Fused", s_f)):
        num("glass" + k, 100 * sc["glass"])
        num("wall" + k, 100 * sc["wall"])
    num("cellCm", GRID * 100)
    num("visSmoke", V_SMOKE)
    num("hSmoke", H_SMOKE, "{:.1f}")
    num("nUla", N_ULA)
    num("nPoses", len(POSES))
    num("nPings", PINGS)
    print("scores lidar/sonar/fused", s_l, s_s, s_f)

    fig, axes = plt.subplots(1, 4, figsize=(12, 5.2), sharey=True)
    titles = ["a) The Corridor", "b) Lidar", "c) Sonar, ULA", "d) Fused"]
    grids = [None, L_lid, L_son, L_fus]
    for ax, ttl, L in zip(axes, titles, grids):
        ax.set_aspect("equal")
        ax.set_xlim(Y1, Y0)
        ax.set_ylim(X0, X1)
        ax.grid(False)
        if L is not None:
            im = ax.pcolormesh(Y[0, :] if False else (Y0 + np.arange(NY + 1) * GRID),
                               X0 + np.arange(NX + 1) * GRID, P(L), cmap=CMAP, vmin=0, vmax=1, rasterized=True)
        else:
            ax.add_patch(Rectangle((-WALL_Y, SMOKE[0]), 2 * WALL_Y, SMOKE[1] - SMOKE[0], color=GREY, alpha=0.25, lw=0))
            ax.text(0, (SMOKE[0] + SMOKE[1]) / 2 - 0.9, "smoke", ha="center", fontsize=8, color=INK)
        if L is not None:
            ax.add_patch(Rectangle((-WALL_Y, SMOKE[0]), 2 * WALL_Y, SMOKE[1] - SMOKE[0], fill=False, ec="white",
                                   lw=0.6, ls="--"))
        lw = 0.8 if L is not None else 1.6
        colr = "white" if L is not None else INK
        for x0, y0, x1, y1, k in segments():
            ax.plot([y0, y1], [x0, x1], color=colr, lw=lw, ls=":" if k == "glass" and L is not None else "-")
        th_ = np.linspace(0, 2 * np.pi, 40)
        ax.plot(POLE[1] + POLE[2] * np.cos(th_), POLE[0] + POLE[2] * np.sin(th_), color=colr, lw=lw)
        if L is None:
            ax.text(GLASS_Y0 + 0.1, GLASS_X + 0.15, "glass", fontsize=8, color=INK, ha="right")
            ax.text(POLE[1] - 0.15, POLE[0], "pole", fontsize=8, color=INK, ha="left", va="center")
        for px in POSES:
            ax.plot(0, px, "o", color=INK if L is None else "white", ms=2.5)
        # triad at the first pose: x up (magenta), y to the left (teal)
        ax.annotate("", (0, 0.9), (0, 0), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.4, mutation_scale=7))
        ax.annotate("", (0.9, 0), (0, 0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4, mutation_scale=7))
        ax.set_title(ttl, fontsize=11)
        ax.set_xlabel("$y_w$ (m)")
    axes[0].set_ylabel("$x_w$ (m)")
    fig.tight_layout(w_pad=0.5)
    cb = fig.colorbar(im, ax=axes, shrink=0.7, pad=0.01)
    cb.set_label("Occupancy probability")
    print_lines(fig).savefig(FIG / "fusion.pdf")
    plt.close(fig)


def write_numbers():
    lines = ["% generated by code/make_figures.py, do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in NUM.items()]
    (FIG / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def misc_numbers():
    # speed of sound in hot gas (ideal gas, dry air)
    for tc, w in ((100, "OneHundred"), (300, "ThreeHundred")):
        num(f"cHot{w}", 331.3 * np.sqrt(1 + tc / 273.15))
        num(f"rangeErr{w}", 100 * (1 - C / (331.3 * np.sqrt(1 + tc / 273.15))))   # range placed too close, % of the true range
    num("lamForty", C / 40e3 * 1e3, "{:.1f}")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    rng = np.random.default_rng(21)
    fig_message()
    fig_particles()
    fig_fusion(rng)
    misc_numbers()
    write_numbers()


if __name__ == "__main__":
    main()
