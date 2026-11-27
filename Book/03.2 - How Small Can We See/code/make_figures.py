"""Figures and numbers for book note 3.2, "How Small Can We See?". Writes figures/*.pdf and figures/numbers.tex.

Everything is simulated from the exact (modal series) solutions for a rigid sphere and a rigid circular cylinder in
air, with the size parameter xi = 2 pi a / lambda (the acoustician's ka, with the wavenumber written out, since k is
the time-sample index in this series). Built up from simple to complex:
  1. the message figure: target strength of a sphere against radius at three frequencies, and the same against xi,
  2. the three regimes for a sphere and a wire (normalized form function against xi, Rayleigh asymptotes),
  3. one frequency against a band: TS against frequency for three spheres, TS against radius for one tone and for
     the band average over 20 to 80 kHz,
  4. resonances as fingerprints: echo spectra of two spheres and their matched-filter envelopes (specular echo and
     creeping wave), with a linear sweep of 2.5 ms from 80 to 20 kHz,
  5. the eRTIS band: atmospheric absorption (ISO 9613-1) and echo spectra of small spheres at a few meters,
  6. the smallest detectable sphere and wire against range, for three detection floors (an assumed noise level).

A rigid body is a good model for an insect or a wire in air, since their acoustic impedance is more than three orders
of magnitude above that of air. Shape, orientation and the wings (Note 8) are left out on purpose.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import h1vp, jvp, spherical_jn, spherical_yn

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply  # noqa: E402,F401

FIG = HERE / "figures"
C = 343.0
FS = 450e3
INK = "#252D32"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
BAND = (20e3, 80e3)              # eRTIS band for new notes
FLOOR = -90.0                    # assumed detection floor: weakest TS (dB) detected at 1 m, without absorption
NUM = {}


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


def db(x):
    return 10 * np.log10(x)


# ------------------------------------------------------------------ scattering
def nmax(xi):
    return int(np.max(xi) + 4 * np.max(xi) ** (1 / 3) + 12)


def sphere_F(xi):
    """Complex backscatter form function of a rigid, immovable sphere (|F| -> 1 in the geometric limit).
    p_s = p_0 * a / (2 r) * F, physics time convention exp(-j w t), phase referenced to the sphere center."""
    xi = np.atleast_1d(np.asarray(xi, float))
    S = np.zeros(xi.shape, complex)
    for n in range(nmax(xi)):
        jp = spherical_jn(n, xi, derivative=True)
        hp = jp + 1j * spherical_yn(n, xi, derivative=True)
        with np.errstate(all="ignore"):
            term = (2 * n + 1) * (-1) ** n * jp / hp
        S += np.where(np.isfinite(term), term, 0)   # high orders at small xi overflow and are negligible
    return (2j / xi) * S         # the factor -(-i) = i of the far-field Hankel function


def cylinder_sum(xi):
    """Modal sum of a rigid infinite cylinder at normal incidence, backscatter: sum eps_m (-1)^m J_m'/H_m'."""
    xi = np.atleast_1d(np.asarray(xi, float))
    S = np.zeros(xi.shape, complex)
    for m in range(nmax(xi)):
        eps = 1 if m == 0 else 2
        with np.errstate(all="ignore"):
            term = eps * (-1) ** m * jvp(m, xi) / h1vp(m, xi)
        S += np.where(np.isfinite(term), term, 0)
    return S


def cylinder_F(xi):
    """Normalized form function of an infinite rigid cylinder (|F| -> 1 in the geometric limit)."""
    xi = np.atleast_1d(np.asarray(xi, float))
    return 2 / np.sqrt(np.pi * xi) * np.abs(cylinder_sum(xi))


def sigma_sphere(a, f):
    """Backscattering cross section (m^2) of a rigid sphere of radius a (m) at frequency f (Hz)."""
    xi = 2 * np.pi * f * a / C
    return a ** 2 / 4 * np.abs(sphere_F(xi)) ** 2


def sigma_wire(a, f, h):
    """Backscattering cross section (m^2) of a rigid wire of radius a and length h (m), broadside."""
    xi = 2 * np.pi * f * a / C
    return h ** 2 / np.pi ** 2 * np.abs(cylinder_sum(xi)) ** 2


def fresnel(f, r):
    """Length (m) of a long wire that echoes coherently at range r: the first Fresnel zone, sqrt(lambda r / 2)."""
    return np.sqrt(C / f * r / 2)


# ------------------------------------------------------------------ absorption, ISO 9613-1
def alpha_air(f, T=293.15, hr=50.0, pa=101.325):
    """Atmospheric absorption (dB/m) after ISO 9613-1, at temperature T (K), relative humidity hr (%), pressure pa."""
    pr, T0, T01 = 101.325, 293.15, 273.16
    Csat = -6.8346 * (T01 / T) ** 1.261 + 4.6151
    h = hr * 10 ** Csat / (pa / pr)
    frO = (pa / pr) * (24 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    frN = (pa / pr) * (T / T0) ** -0.5 * (9 + 280 * h * np.exp(-4.170 * ((T / T0) ** (-1 / 3) - 1)))
    return 8.686 * f ** 2 * (1.84e-11 / (pa / pr) * (T / T0) ** 0.5 + (T / T0) ** -2.5 * (
        0.01275 * np.exp(-2239.1 / T) / (frO + f ** 2 / frO) + 0.1068 * np.exp(-3352.0 / T) / (frN + f ** 2 / frN)))


# ------------------------------------------------------------------ helpers
FB = np.linspace(*BAND, 241)     # frequencies over the band, for band averages


def band_ts(sig_fn, r=None):
    """Band-averaged target strength (dB): mean of sigma(f) over the band, with two-way absorption to range r if given
    (a flat call spectrum, as for a linear sweep)."""
    s = sig_fn(FB)
    if r is not None:
        s = s * 10 ** (-2 * alpha_air(FB) * r / 10)
    return db(np.mean(s))


def legend_below(fig, handles, labels, ncol, y=-0.02):
    if y is None:                                             # right under the lowest axis label, not far below
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        y = min(a.get_tightbbox(r).y0 for a in fig.axes) / fig.bbox.height
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **LEG)


def lfm(t, f0=80e3, f1=20e3, T=2.5e-3, frac=0.05):
    """Linear sweep with 5 % raised-cosine ramps (as in 4.1)."""
    r = frac * T
    a = np.clip(t / r, 0, 1) * np.clip((T - t) / r, 0, 1)
    a = np.where((t < 0) | (t > T), 0.0, a)
    w = np.where(a < 1, 0.5 - 0.5 * np.cos(np.pi * a), 1.0)
    k = (f1 - f0) / T
    return w * np.cos(2 * np.pi * (f0 * t + 0.5 * k * t ** 2))


# ------------------------------------------------------------------ figures
FREQS = [(80e3, MAGENTA, "80 kHz"), (40e3, TEAL, "40 kHz"), (20e3, AMBER, "20 kHz")]


def fig_message():
    a = np.logspace(-4, -1.3, 600)            # 0.1 mm to 50 mm
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.3, 2.6))
    for f, col, lab in FREQS:
        ax.semilogx(a * 1e3, db(sigma_sphere(a, f)), color=col, lw=1.4, label=lab)
    ax.semilogx(a * 1e3, db(a ** 2 / 4), color=INK, lw=0.9, ls="--", label="mirror, $a^2/4$")
    ax.set_xlabel("Sphere radius $a$ (mm)")
    ax.set_ylabel("Target strength TS (dB)")
    ax.set_ylim(-150, -30)
    ax.set_xlim(0.1, 50)
    ax.set_title("a) Echo Strength Against Size")
    # b) the same curves against xi: they collapse
    for f, col, lab in FREQS:
        xi = 2 * np.pi * f * a / C
        bx.semilogx(xi, db(np.abs(sphere_F(xi)) ** 2), color=col, lw=3.0 if f == 20e3 else (2.0 if f == 40e3 else 1.0))
    xi = np.logspace(-1.5, 1.5, 400)
    bx.semilogx(xi, db((5 / 3 * xi ** 2) ** 2), color=GREY, lw=0.9, ls=":", label="Rayleigh, $\\propto \\xi^4$")
    bx.axhline(0, color=INK, lw=0.9, ls="--")
    bx.set_xlim(0.03, 30)
    bx.axvspan(0.5, 10, color="#eeeeee", zorder=0)
    bx.set_ylim(-60, 8)
    bx.text(0.12, -8, "Rayleigh", fontsize=8, ha="center")
    bx.text(2.2, -8, "resonance", fontsize=8, ha="center")
    bx.text(18, -8, "mirror", fontsize=8, ha="center")
    bx.set_xlabel("Size parameter $\\xi = 2\\pi a/\\lambda$")
    bx.set_ylabel("$|F(\\xi)|^2$ (dB)")
    bx.set_title("b) Normalized Echo Against Size Parameter")
    h, l = ax.get_legend_handles_labels()
    h2, l2 = bx.get_legend_handles_labels()
    fig.tight_layout(w_pad=1.0)
    legend_below(fig, h + h2, l + l2, 5, y=None)
    fig.savefig(FIG / "message.pdf")
    plt.close(fig)

    # numbers: what is lost by a factor ten in size, and the size where a sphere is 40 dB below the mirror at 40 kHz
    for f, nm in [(80e3, "Eighty"), (40e3, "Forty"), (20e3, "Twenty")]:
        num("lam" + nm + "Mm", C / f * 1e3, "{:.1f}")
    # radius at which the echo is 40 dB below the geometric (mirror) value, per frequency
    for f, nm in [(80e3, "Eighty"), (20e3, "Twenty")]:
        aa = np.logspace(-5, -1, 4000)
        dev = db(np.abs(sphere_F(2 * np.pi * f * aa / C)) ** 2)
        num("aFortyBelow" + nm + "Mm", aa[np.argmax(dev > -40)] * 1e3, "{:.2f}")
    # TS of a 1 mm and a 10 mm radius sphere at 40 kHz
    num("xiOneMmForty", 2 * np.pi * 40e3 * 1e-3 / C, "{:.2f}")
    num("xiTenMmForty", 2 * np.pi * 40e3 * 10e-3 / C, "{:.1f}")
    num("fourthPowerDb", 40 * np.log10(4), "{:.0f}")
    num("riseTenthMm", db(sigma_sphere(0.1e-3, 80e3) / sigma_sphere(0.1e-3, 20e3))[0], "{:.1f}")
    num("tsOneMmForty", db(sigma_sphere(1e-3, 40e3))[0], "{:.0f}")
    num("tsTenMmForty", db(sigma_sphere(10e-3, 40e3))[0], "{:.0f}")
    num("tsTenthMmForty", db(sigma_sphere(0.1e-3, 40e3))[0], "{:.0f}")


def fig_regimes():
    xi = np.logspace(-1.3, 1.6, 1500)
    Fs = np.abs(sphere_F(xi)) ** 2
    Fc = cylinder_F(xi) ** 2
    fig, ax = plt.subplots(1, 2, figsize=(5.35, 2.3), sharey=True)
    for k, (F, col, lab, ray, slope, title) in enumerate([
            (Fs, MAGENTA, "rigid sphere", (5 / 3) ** 2 * xi ** 4, "$\\xi^4$", "a) A Sphere (an Insect)"),
            (Fc, TEAL, "rigid wire", None, "$\\xi^3$", "b) A Wire (a Cable)")]):
        a = ax[k]
        a.semilogx(xi, db(F), color=col, lw=1.4, label=lab)
        if ray is None:
            sm = xi[xi < 0.05]
            ray = (Fc[xi < 0.06][0] / xi[xi < 0.06][0] ** 3) * xi ** 3
        a.semilogx(xi, db(ray), color=GREY, lw=0.9, ls=":", label="Rayleigh asymptote")
        a.axhline(0, color=INK, lw=0.9, ls="--", label="mirror (geometric)")
        a.axvspan(0.5, 10, color="#eeeeee", zorder=0)
        a.set_xlim(xi[0], xi[-1])
        a.set_ylim(-40, 8)
        a.set_xlabel("Size parameter $\\xi = 2\\pi a/\\lambda$")
        a.set_title(title)
        a.text(0.09, 3, "slope " + slope, fontsize=8)
    ax[0].set_ylabel("$|F(\\xi)|^2$ (dB)")
    hs, ls = [], []
    for a in ax:
        h, l = a.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            if ll not in ls:
                hs.append(hh)
                ls.append(ll)
    fig.tight_layout(w_pad=0.8)
    legend_below(fig, hs, ls, 4, y=None)
    fig.savefig(FIG / "regimes.pdf")
    plt.close(fig)

    # numbers: peak overshoot of the sphere and of the wire, and the first dip, in the resonance regime
    sel = (xi > 0.5) & (xi < 10)
    ks = np.argmax(db(Fs[sel]))
    num("spherePeakDb", db(Fs[sel]).max(), "{:.1f}")
    num("spherePeakXi", xi[sel][ks], "{:.2f}")
    sel2 = (xi > 1.5) & (xi < 10)
    num("sphereDipDb", -db(Fs[sel2]).min(), "{:.1f}")
    num("wirePeakDb", db(Fc[sel]).max(), "{:.1f}")
    num("wireDipDb", -db(Fc[sel2]).min(), "{:.1f}")
    # the Rayleigh constant of the sphere, checked against the series
    x0 = 0.01
    num("rayConst", np.abs(sphere_F(x0))[0] / x0 ** 2, "{:.3f}")
    # where the sphere is within 1 dB of the mirror for good
    xi2 = np.logspace(0, 2, 3000)
    d = np.abs(db(np.abs(sphere_F(xi2)) ** 2))
    bad = np.where(d > 1)[0]
    num("sphereOneDbXi", xi2[bad[-1] + 1], "{:.0f}")
    d = np.abs(db(cylinder_F(xi2) ** 2))
    bad = np.where(d > 1)[0]
    num("wireOneDbXi", xi2[bad[-1] + 1], "{:.0f}")


def fig_broadband():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.35, 2.5))
    f = np.linspace(5e3, 100e3, 800)
    for a, col in [(10e-3, MAGENTA), (3e-3, TEAL), (1e-3, AMBER)]:
        ax.plot(f / 1e3, db(sigma_sphere(a, f)), color=col, lw=1.4, label=f"$a$ = {a * 1e3:.0f} mm")
        ax.plot(f / 1e3, db(a ** 2 / 4) * np.ones_like(f), color=col, lw=0.7, ls="--")
    ax.axvspan(BAND[0] / 1e3, BAND[1] / 1e3, color="#eeeeee", zorder=0)
    ax.set_xlabel("Frequency $f$ (kHz)")
    ax.set_ylabel("Target strength TS (dB)")
    ax.set_xlim(5, 100)
    ax.set_ylim(-90, -40)
    ax.set_title("a) Three Spheres Across the Band")

    aa = np.logspace(np.log10(0.3e-3), np.log10(30e-3), 500)
    ts1 = db(sigma_sphere(aa, 50e3))
    tsb = np.array([band_ts(lambda fb, a=a: sigma_sphere(a, fb)) for a in aa])
    bx.semilogx(aa * 1e3, ts1 - db(aa ** 2 / 4), color=GREY, lw=1.2, label="one tone, 50 kHz")
    bx.semilogx(aa * 1e3, tsb - db(aa ** 2 / 4), color=MAGENTA, lw=1.6, label="band average, 20 to 80 kHz")
    bx.axhline(0, color=INK, lw=0.9, ls="--", label="mirror, $a^2/4$")
    bx.set_xlabel("Sphere radius $a$ (mm)")
    bx.set_ylabel("TS above the mirror value (dB)")
    bx.set_xlim(0.3, 30)
    bx.set_ylim(-35, 6)
    bx.set_title("b) A Tone Against a Band")
    ax.legend(loc="lower right", borderaxespad=0.3, labelspacing=0.2, **LEG)
    bx.legend(loc="lower right", borderaxespad=0.3, labelspacing=0.2, **LEG)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(FIG / "broadband.pdf")
    plt.close(fig)

    # numbers: ripple of a 3 mm sphere across the band, and the largest deviation of tone and band average from the
    # mirror for radii above 3 mm
    s3 = db(sigma_sphere(3e-3, FB)) - db(3e-3 ** 2 / 4)
    num("rippleThreeMm", s3.max() - s3.min(), "{:.1f}")
    sel = aa > 3e-3
    num("toneDevDb", np.abs(ts1 - db(aa ** 2 / 4))[sel].max(), "{:.1f}")
    num("bandDevDb", np.abs(tsb - db(aa ** 2 / 4))[sel].max(), "{:.1f}")
    num("xiThreeLo", 2 * np.pi * BAND[0] * 3e-3 / C, "{:.1f}")
    num("xiThreeHi", 2 * np.pi * BAND[1] * 3e-3 / C, "{:.1f}")
    num("riseOneMm", db(sigma_sphere(1e-3, 80e3) / sigma_sphere(1e-3, 20e3))[0], "{:.0f}")


def sphere_echo_mf(a, n=8192, up=8, ideal=False):
    """Matched-filter envelope of the echo of a rigid sphere (radius a) for a linear sweep 80 to 20 kHz, 2.5 ms,
    with a Hann weighting over the band on receive, as in 4.1.
    Returns range offset (m, relative to the sphere center) and the envelope, normalized to the envelope of a mirror
    with the same geometric echo (|F| = 1)."""
    t = np.arange(n) / FS
    s = lfm(t)
    f = np.fft.rfftfreq(n, 1 / FS)
    S = np.fft.rfft(s)
    xi = 2 * np.pi * np.maximum(f, 1.0) * a / C
    H = np.conj(sphere_F(xi))          # engineering time convention: delays as exp(-j w tau)
    if ideal:                          # an ideal point reflector: a single copy of the call, at zero range
        H = np.ones_like(H)
    H[f < 1e3] = 0
    u = (f - BAND[0]) / (BAND[1] - BAND[0])
    G = np.where((u >= 0) & (u <= 1), 0.5 - 0.5 * np.cos(2 * np.pi * u), 0.0)   # Hann weighting on receive (4.1)
    P = np.abs(S) ** 2 * G
    Y = np.zeros(up * n, complex)
    Y[: len(f)] = 2 * H * P
    y = np.fft.ifft(Y)
    Y0 = np.zeros(up * n, complex)
    Y0[: len(f)] = 2 * P
    ref = np.abs(np.fft.ifft(Y0)).max()
    lag = np.arange(up * n) / (up * FS)
    lag = np.where(lag > n / FS / 2, lag - n / FS, lag)
    o = np.argsort(lag)
    return lag[o] * C / 2, np.abs(y[o]) / ref


def fig_fingerprint():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.35, 2.4))
    f = np.linspace(*BAND, 600)
    for a, col in [(6e-3, MAGENTA), (3e-3, TEAL)]:
        ax.plot(f / 1e3, db(np.abs(sphere_F(2 * np.pi * f * a / C)) ** 2), color=col, lw=1.4,
                label=f"sphere, $a$ = {a * 1e3:.0f} mm")
        r, e = sphere_echo_mf(a)
        bx.plot(r * 1e3, 20 * np.log10(e + 1e-9), color=col, lw=1.4)
        bx.plot([-a * 1e3], [3], marker="v", color=INK, ms=6)
        bx.plot([(-a + (2 + np.pi) * a / 2) * 1e3], [3], marker="v", color=INK, ms=6, mfc="white")
    # reference: the echo of an ideal point reflector, a single copy of the call, at the front of the 6 mm sphere
    r0, e0 = sphere_echo_mf(6e-3, ideal=True)
    bx.plot((r0 - 6e-3) * 1e3, 20 * np.log10(e0 + 1e-9), color=INK, lw=1.0, ls="--", zorder=1)
    ax.axhline(0, color=INK, lw=0.9, ls="--", label="mirror (a), ideal point reflector (b)")
    ax.set_xlabel("Frequency $f$ (kHz)")
    ax.set_ylabel("$|F(\\xi)|^2$ (dB)")
    ax.set_ylim(-5, 2)
    ax.set_xlim(20, 80)
    ax.set_title("a) Echo Spectra")
    bx.set_xlabel("Range from the sphere center (mm)")
    bx.set_ylabel("Matched-filter envelope (dB)")
    bx.set_xlim(-12, 20)
    bx.set_ylim(-40, 6)
    bx.set_title("b) Echoes After the Matched Filter")
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([], [], marker="v", color=INK, ls="none"), Line2D([], [], marker="v", color=INK, mfc="white", ls="none")]
    l += ["specular echo (front of the sphere)", "creeping wave"]
    fig.tight_layout(w_pad=1.0)
    legend_below(fig, h, l, 2, y=None)
    fig.savefig(FIG / "fingerprint.pdf")
    plt.close(fig)

    # numbers: ripple period in frequency, creeping-wave delay in range, its level below the specular peak
    for a, nm in [(6e-3, "Six"), (3e-3, "Three")]:
        num("ripple" + nm + "KHz", C / ((2 + np.pi) * a) / 1e3, "{:.1f}")
        num("creep" + nm + "Mm", (2 + np.pi) * a / 2 * 1e3, "{:.1f}")
        r, e = sphere_echo_mf(a)
        e_db = 20 * np.log10(e + 1e-12)
        spec = e_db[np.argmin(np.abs(r + a))]
        rc = -a + (2 + np.pi) * a / 2
        w = np.abs(r - rc) < 1.5e-3
        num("creepLevel" + nm, spec - e_db[w].max(), "{:.0f}")
        num("specLevel" + nm, spec, "{:.1f}")
    num("resLinMm", C / (2 * 60e3) * 1e3, "{:.1f}")


def fig_band():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 3.1))
    f = np.linspace(10e3, 100e3, 400)
    al = alpha_air(f)
    ax.plot(f / 1e3, al, color=INK, lw=1.4)
    ax.axvspan(BAND[0] / 1e3, BAND[1] / 1e3, color="#eeeeee", zorder=0)
    ax.set_xlabel("Frequency $f$ (kHz)")
    ax.set_ylabel(r"Absorption $A_{\mathrm{air}}(f)$ (dB/m)")
    ax.set_xlim(10, 100)
    ax.set_ylim(0, None)
    ax.set_title("a) Absorption in Air, 20$^\\circ$C, 50% RH")
    r = 3.0
    fb = np.linspace(*BAND, 400)
    for a, col in [(10e-3, MAGENTA), (3e-3, TEAL), (1e-3, AMBER), (0.3e-3, GREY)]:
        e = db(sigma_sphere(a, fb)) - 2 * alpha_air(fb) * r
        bx.plot(fb / 1e3, e - e.max(), color=col, lw=1.4, label=f"$a$ = {a * 1e3:g} mm")
    bx.set_xlabel("Frequency $f$ (kHz)")
    bx.set_ylabel("Echo spectrum at 3 m (dB)")
    bx.set_xlim(20, 80)
    bx.set_ylim(-30, 2)
    bx.set_title("b) Echo Spectra of Spheres at 3 m")
    legend_below(fig, *bx.get_legend_handles_labels(), 4)
    fig.tight_layout()
    fig.savefig(FIG / "band.pdf")
    plt.close(fig)

    num("alphaTwenty", alpha_air(20e3), "{:.1f}")
    num("alphaFifty", alpha_air(50e3), "{:.1f}")
    num("alphaEighty", alpha_air(80e3), "{:.1f}")
    # the frequency at which the echo of a 0.3 mm sphere peaks at 3 m and at 1 m
    for rr, nm in [(3.0, "Three"), (1.0, "One"), (6.0, "Six")]:
        ff = np.linspace(10e3, 150e3, 2000)
        e = db(sigma_sphere(0.3e-3, ff)) - 2 * alpha_air(ff) * rr
        num("bestF" + nm, ff[np.argmax(e)] / 1e3, "{:.0f}")


def max_range(ts_fn, floor=FLOOR, rmax=30.0):
    """Largest range (m) at which band-averaged TS(r) - 40 log r - 2 alpha r >= floor. ts_fn(r) -> band TS incl.
    absorption."""
    rr = np.logspace(-1, np.log10(rmax), 300)
    m = np.array([ts_fn(r) - 40 * np.log10(r) for r in rr]) >= floor
    if not m.any():
        return np.nan
    if m.all():
        return rmax
    return rr[np.where(m)[0][-1]]


_GRID = {}
AA = np.logspace(-5.5, -1, 450)


def _grid(kind, band):
    """sigma on a grid of radii AA (rows) and frequencies over the band (columns). For the wire, with h = 1 m."""
    key = (kind, band)
    if key not in _GRID:
        fb = np.linspace(*band, 121)
        if kind == "sphere":
            g = np.array([sigma_sphere(a, fb) for a in AA])
        else:
            g = np.array([sigma_wire(a, fb, 1.0) for a in AA])
        _GRID[key] = (fb, g)
    return _GRID[key]


def min_radius(kind, r, floor, band=BAND):
    """Smallest radius (m) of a sphere or a long wire detected at range r, band-averaged, with absorption."""
    fb, g = _grid(kind, band)
    w = 10 ** (-2 * alpha_air(fb) * r / 10)
    if kind == "wire":
        w = w * fresnel(fb, r) ** 2
    lev = db(g @ w / len(fb)) - 40 * np.log10(r)
    aa = AA
    ok = np.where(lev >= floor)[0]
    return aa[ok[0]] if len(ok) else np.nan


def fig_detect():
    rr = np.linspace(0.25, 10, 40)
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.2), sharey=True)
    floors = [(FLOOR - 10, MAGENTA, f"floor ${FLOOR - 10:.0f}$ dB (quiet)"), (FLOOR, TEAL, f"floor ${FLOOR:.0f}$ dB"),
              (FLOOR + 10, AMBER, f"floor ${FLOOR + 10:.0f}$ dB (noisy)")]
    res = {}
    for k, kind in enumerate(["sphere", "wire"]):
        for fl, col, lab in floors:
            a = np.array([min_radius(kind, r, fl) for r in rr])
            res[(kind, fl)] = a
            ax[k].semilogy(rr, a * 1e3, color=col, lw=1.5, label=lab)
        a = np.array([min_radius(kind, r, FLOOR, band=(25e3, 50e3)) for r in rr])
        res[(kind, "low")] = a
        ax[k].semilogy(rr, a * 1e3, color=GREY, lw=1.2, ls="--", label=f"floor ${FLOOR:.0f}$ dB, call 25 to 50 kHz")
        ax[k].set_xlabel("Range $r$ (m)")
        ax[k].set_xlim(0, 10)
        ax[k].set_ylim(0.005, 30)
    ax[0].set_ylabel("Smallest radius $a$ (mm)")
    ax[0].set_title("a) A Sphere (an Insect)")
    ax[1].set_title("b) A Long Wire (a Cable)")
    legend_below(fig, *ax[0].get_legend_handles_labels(), 4)
    fig.tight_layout()
    fig.savefig(FIG / "detect.pdf")
    plt.close(fig)

    def at(kind, fl, r):
        return min_radius(kind, r, fl) * 1e3

    num("sphOneM", at("sphere", FLOOR, 1.0), "{:.2f}")
    num("sphTwoM", at("sphere", FLOOR, 2.0), "{:.2f}")
    num("sphFiveM", at("sphere", FLOOR, 5.0), "{:.1f}")
    num("sphTwoMQuiet", at("sphere", FLOOR - 10, 2.0), "{:.2f}")
    num("sphTwoMNoisy", at("sphere", FLOOR + 10, 2.0), "{:.2f}")
    num("wireOneM", at("wire", FLOOR, 1.0) * 1e3, "{:.0f}")
    num("wireTwoM", at("wire", FLOOR, 2.0) * 1e3, "{:.0f}")
    num("wireFiveM", at("wire", FLOOR, 5.0), "{:.2f}")
    num("sphTwoMLow", min_radius("sphere", 2.0, FLOOR, band=(25e3, 50e3)) * 1e3, "{:.2f}")
    num("floorDb", FLOOR, "{:.0f}")

    # table of example objects: radius, xi at 20 and 80 kHz, band TS at 1 m, largest range at the assumed floor
    objects = [
        ("Small fly (sphere)", "sphere", 0.5e-3),
        ("Moth body (sphere)", "sphere", 3e-3),
        ("Table-tennis ball", "sphere", 20e-3),
        ("Thin wire, 0.2 mm", "wire", 0.1e-3),
        ("Cable, 2 mm", "wire", 1e-3),
        ("Leaf edge, 0.3 mm", "wire", 0.15e-3),
    ]
    rows = []
    for name, kind, a in objects:
        if kind == "sphere":
            fn = lambda r, a=a: band_ts(lambda fb: sigma_sphere(a, fb), r)
        else:
            fn = lambda r, a=a: band_ts(lambda fb: sigma_wire(a, fb, fresnel(fb, r)), r)
        rmax = max_range(fn)
        ts1 = fn(1.0)
        rows.append(f"{name} & {2 * a * 1e3:g} & {2 * np.pi * 20e3 * a / C:.2f} & {2 * np.pi * 80e3 * a / C:.2f} & "
                    f"${ts1:.0f}$ & " + ("$>30$" if rmax >= 30 else (f"{rmax:.1f}" if rmax == rmax else "--")) + r" \\")
    head = "\n".join([r"\begin{tabular}{lccccc}", r"\toprule",
                      r"object (model) & diameter (mm) & $\xi$ at 20~kHz & $\xi$ at 80~kHz & TS at 1~m (dB) & range (m) \\",
                      r"\midrule", ""])
    tail = "\n" + "\n".join([r"\bottomrule", r"\end{tabular}", ""])
    (FIG / "objects.tex").write_text("% generated by code/make_figures.py, do not edit\n" + head + "\n".join(rows) + tail)


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    num("cAir", C, "{:.0f}")
    fig_message()
    fig_regimes()
    fig_broadband()
    fig_fingerprint()
    fig_band()
    fig_detect()
    with open(FIG / "numbers.tex", "w") as fh:
        fh.write("% generated by code/make_figures.py, do not edit\n")
        for k, v in NUM.items():
            v = r"\ensuremath{-}" + v[1:] if v.startswith("-") else v
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    for k, v in NUM.items():
        print(f"{k:18s} {v}")


if __name__ == "__main__":
    main()
