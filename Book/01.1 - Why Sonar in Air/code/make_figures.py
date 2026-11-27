"""Figures and numbers for book note 1.1, "Why Sonar in Air?". Writes figures/*.pdf and figures/numbers.tex.

Built up from simple to complex:
  1. the message figure: one corridor scene (a door edge, the pole at 3 m, a wall and a corner) heard three ways,
     by a parking sensor (one transducer, one 40 kHz burst), by one microphone with the broadband eRTIS call and a
     matched filter, and by the 32 microphones of the eRTIS with delay-and-sum (an energyscape in a top view),
  2. the size ladder: wavelengths of light, radar and sonar next to the sizes of fog, dust and the things a robot or
     a bat cares about,
  3. what sound denies: main-lobe width against aperture, the ping rate against the maximum range, and the echo of a
     flat wall against the angle of incidence (Huygens sum over the wall, sound) next to a matte surface (light),
  4. the chain of the book: one echo from emission to action, for the robot and for the bat.

Everything is simulated. The scene is two-dimensional (horizontal plane), the reflectors are points of assumed
strength (the wall by its specular point, the corner by its apex), with spherical spreading on the way out and back,
and white noise. `rtis.py` and `data/mic_coordinates.mat` are copies of the files of book note 1.2.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401
import rtis  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
C = rtis.C
FS = rtis.FS
NUM = {}
RNG = np.random.default_rng(11)


def num(name, value, fmt="{:.0f}"):
    s = value if isinstance(value, str) else fmt.format(value)
    NUM[name] = s.replace("-", "$-$") if s.startswith("-") else s


# ------------------------------------------------------------------ the scene of the message figure
# (range m, azimuth deg, strength, label). Azimuth positive to the left. The pole at 3 m is the ledger echo of the
# book (coherence.md, thread L). The wall is represented by its specular point, the corner by its apex.
SCENE = [
    (1.90, -38.0, 0.35, "door edge"),
    (3.00, 12.0, 1.00, "pole"),
    (3.15, -18.0, 2.50, "wall"),
    (4.60, 33.0, 2.00, "corner"),
]
F_PARK = 40e3      # the parking sensor's single frequency (Hz)
T_PARK = 1.0e-3    # its burst length (s)
T_REC = 0.040      # recording length (s), echoes up to about 6.8 m
NOISE = 0.004      # white-noise standard deviation, relative to the echo of the pole at 1 m


def xy(r, az):
    a = np.deg2rad(az)
    return r * np.cos(a), r * np.sin(a)


def burst(t):
    """The parking-sensor burst: 40 kHz for 1 ms with 10 % raised-cosine ramps."""
    return rtis.taper(t, T_PARK, 0.1) * np.sin(2 * np.pi * F_PARK * t)


def simulate(pulse, rx):
    """Echo signals at receivers rx [n, 2] (x, y in m) for the emitter at the origin, with spreading and noise."""
    t = np.arange(int(T_REC * FS)) / FS
    s = np.zeros((len(rx), len(t)))
    for r, az, a, _ in SCENE:
        p = np.array(xy(r, az))
        r_e = np.linalg.norm(p)
        for i, q in enumerate(rx):
            r_r = np.linalg.norm(p - q)
            s[i] += a / (r_e * r_r) * pulse(t - (r_e + r_r) / C)
    return t, s + NOISE * RNG.standard_normal(s.shape)


def analytic(x, axis=-1):
    X = np.fft.fft(x, axis=axis)
    n = x.shape[axis]
    h = np.zeros(n)
    h[0] = 1
    h[1:(n + 1) // 2] = 2
    if n % 2 == 0:
        h[n // 2] = 1
    shape = [1] * x.ndim
    shape[axis] = n
    return np.fft.ifft(X * h.reshape(shape), axis=axis)


def matched(s):
    """Matched filter with the eRTIS call, in the frequency domain. Returns the spectra (positive lags)."""
    n = s.shape[-1]
    tc = np.arange(int(rtis.CALL_T * FS) + 1) / FS
    b = rtis.call(tc)
    nf = 2 * n
    return np.fft.rfft(s, nf, axis=-1) * np.conj(np.fft.rfft(b, nf))[None, :], nf, np.sum(b ** 2)


def fig_message():
    mics = rtis.ertis()                                   # (p_y, p_z), we use p_y in the horizontal plane
    rx = np.c_[np.zeros(len(mics)), mics[:, 0]]

    # b) parking sensor: one transducer at the origin, one 40 kHz burst, envelope and threshold
    t, sp = simulate(burst, np.zeros((1, 2)))
    env_p = np.abs(analytic(sp[0]))
    r_axis = C * t / 2
    thr = 0.25 * env_p[r_axis > 1.0].max()
    first = r_axis[np.argmax((env_p > thr) & (r_axis > 0.5))]
    num("parkRange", first, "{:.2f}")
    num("parkBurstCm", C * T_PARK / 2 * 100, "{:.0f}")
    num("parkF", F_PARK / 1e3)
    num("poleWallCm", (SCENE[2][0] - SCENE[1][0]) * 100, "{:.0f}")

    # c) one microphone, broadband call, matched filter
    t, s = simulate(rtis.call, rx)
    S, nf, eb = matched(s)
    mf = np.fft.irfft(S[:1], nf, axis=-1)[:, :len(t)] / eb
    env_1 = np.abs(analytic(mf[0]))

    # d) all 32 microphones: delay-and-sum in the frequency domain, envelope, top view
    f = np.fft.rfftfreq(nf, 1 / FS)
    az = np.deg2rad(np.arange(-90, 90.5, 0.5))
    py = mics[:, 0]
    # microphone i hears a wave from azimuth theta earlier by sin(theta) p_y(i)/c, so we delay it by that much
    E = np.empty((len(az), len(t)))
    for k, a in enumerate(az):
        ph = np.exp(-2j * np.pi * f[None, :] * (np.sin(a) * py[:, None]) / C)
        bf = np.fft.irfft((S * ph).sum(0) / len(py), nf)[:len(t)] / eb
        E[k] = np.abs(analytic(bf))
    # smooth the envelope a little (the image is drawn at a coarser range step) and convert to dB
    keep = (r_axis > 0.6) & (r_axis < 5.6)
    POOL = 120                                            # max over 120 samples, about 4.6 cm in range
    nr = keep.sum() // POOL
    rr = r_axis[keep][: nr * POOL].reshape(nr, POOL).mean(-1)
    Ek = E[:, keep][:, : nr * POOL].reshape(len(az), nr, POOL).max(-1)
    P = 20 * np.log10(Ek / Ek.max() + 1e-9)

    fig = plt.figure(figsize=(7.2, 6.0))
    gs = fig.add_gridspec(2, 2, wspace=0.32, hspace=0.42)
    lim = dict(xl=(3.2, -3.2), yl=(-0.4, 5.6))

    def topview(ax, title):
        ax.set_xlim(*lim["xl"]); ax.set_ylim(*lim["yl"]); ax.set_aspect("equal")
        ax.set_xlabel("$y$ (m)"); ax.set_ylabel("$x$ (m)")
        ax.set_title(title, loc="left", fontsize=10)
        ax.plot(0, 0, "o", color=INK, ms=4, zorder=5)
        ax.annotate("", xy=(0, 0.7), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.5))
        ax.annotate("", xy=(0.7, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.5))

    # a) the scene
    ax = fig.add_subplot(gs[0, 0])
    topview(ax, "a) The Scene")
    dust = RNG.uniform([-3.2, 0.3], [3.2, 5.6], (260, 2))
    ax.plot(dust[:, 0], dust[:, 1], ".", color=GREY, ms=1.2, alpha=0.6, zorder=1)
    for r, a, _, lab in SCENE:
        x, y = xy(r, a)
        if lab == "wall":                                   # a wall through its specular point, normal to the line of sight
            n = np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))]); tv = np.array([-n[1], n[0]])
            e = np.array([x, y])[None, :] + np.outer([-1.3, 1.0], tv)
            ax.plot(e[:, 1], e[:, 0], color=INK, lw=2.5, solid_capstyle="butt")
            ax.plot([0, y], [0, x], ":", color=GREY, lw=0.8)
        elif lab == "corner":
            for ang in (a + 135, a - 135):
                d = np.array([np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))])
                ax.plot([y, y + 1.1 * d[1]], [x, x + 1.1 * d[0]], color=INK, lw=2.5, solid_capstyle="butt")
        elif lab == "pole":
            ax.add_patch(Circle((y, x), 0.08, color=INK))
        else:
            ax.plot([y, y - 0.9], [x, x + 0.05], color=INK, lw=2.5, solid_capstyle="butt")
        ax.plot(y, x, "v", color=INK, ms=6, mfc="white", mew=1, zorder=6)
        off = {"door edge": (-0.2, -0.3), "pole": (0.15, 0.3), "wall": (-0.15, 0.3), "corner": (-0.1, 0.35)}[lab]
        ax.text(y + off[0], x + off[1], lab, fontsize=8, ha="left" if off[0] < 0 else "right", va="center")

    # b) parking sensor
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(r_axis, env_p / env_p[r_axis > 1].max(), color=GREY, lw=1)
    ax.axhline(thr / env_p[r_axis > 1].max(), color=INK, ls="--", lw=0.8)
    ax.annotate(f"first echo\n{first:.2f} m", xy=(first, thr / env_p[r_axis > 1].max()), xytext=(0.72, 0.62),
                fontsize=8, ha="left", va="bottom", arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    for r, _, _, _ in SCENE:
        ax.plot(r, -0.06, "^", color=INK, ms=5)
    ax.set_xlim(0.6, 5.6); ax.set_ylim(-0.12, 1.1)
    ax.set_xlabel("Range $r$ (m)"); ax.set_ylabel("Envelope (norm.)")
    ax.set_title("b) One Transducer, One Frequency", loc="left", fontsize=10)

    # c) one microphone, broadband
    ax = fig.add_subplot(gs[1, 0])
    e1 = env_1 / env_1[r_axis > 1].max()
    ax.plot(r_axis, e1, color=TEAL, lw=0.9)
    for r, _, _, lab in SCENE:
        ax.plot(r, -0.06, "^", color=INK, ms=5)
    ax.set_xlim(0.6, 5.6); ax.set_ylim(-0.12, 1.1)
    ax.set_xlabel("Range $r$ (m)"); ax.set_ylabel("Envelope (norm.)")
    ax.set_title("c) One Microphone, Broadband Call", loc="left", fontsize=10)

    # d) 32 microphones, energyscape in a top view
    ax = fig.add_subplot(gs[1, 1])
    # resample the polar energyscape onto a Cartesian top view (nearest neighbor)
    gy = np.linspace(-3.2, 3.2, 700)
    gx = np.linspace(-0.4, 5.6, 660)
    GY, GX = np.meshgrid(gy, gx)
    GR, GA = np.hypot(GX, GY), np.arctan2(GY, GX)
    ia = np.clip(np.round((GA - az[0]) / (az[1] - az[0])).astype(int), 0, len(az) - 1)
    ir = np.clip(np.round((GR - rr[0]) / (rr[1] - rr[0])).astype(int), 0, len(rr) - 1)
    img = np.where((GR >= rr[0]) & (GR <= rr[-1]) & (GX >= 0), P[ia, ir], np.nan)
    im = ax.pcolormesh(gy, gx, np.clip(img, -40, 0), cmap=CMAP, vmin=-40, vmax=0, shading="nearest",
                       rasterized=True)
    topview(ax, "d) 32 Microphones, Broadband Call")
    ax.grid(False)
    for r, a, _, _ in SCENE:                              # true directions, as ticks just outside the echo
        x, y = xy(r + 0.35, a)
        ax.plot(y, x, marker="v", color="white", ms=5, mfc="none", mew=0.9, ls="none", zorder=6)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Energyscape (dB)")
    print_lines(fig).savefig(FIG / "message.pdf"); plt.close(fig)

    num("poleR", SCENE[1][0], "{:.0f}")
    num("dRmm", C / (2 * (rtis.BAND[1] - rtis.BAND[0])) * 1e3, "{:.1f}")
    num("doorR", SCENE[0][0], "{:.1f}")
    num("wallR", SCENE[2][0], "{:.2f}")
    num("cornerR", SCENE[3][0], "{:.1f}")


# ------------------------------------------------------------------ the size ladder
def fig_ladder():
    fig, ax = plt.subplots(figsize=(7.2, 2.55))
    waves = [  # (label, lo, hi, color)
        ("visible light", 380e-9, 750e-9, GREY),
        ("lidar (905 and 1550 nm)", 905e-9, 1550e-9, GREY),
        ("radar at 77 GHz", C_LIGHT / 81e9, C_LIGHT / 76e9, TEAL),
        ("sonar, 80 to 20 kHz", C / 80e3, C / 20e3, MAGENTA),
    ]
    things = [  # typical sizes, orders of magnitude only
        ("smoke", 0.05e-6, 1e-6),
        ("fog droplets", 2e-6, 40e-6),
        ("dust", 1e-6, 100e-6),
        ("a hair", 50e-6, 100e-6),
        ("a cable", 3e-3, 10e-3),
        ("a moth", 1e-2, 5e-2),
        ("a leaf, a pole", 5e-2, 2e-1),
        ("a person", 3e-1, 1.8),
        ("a corridor", 1.5, 3.0),
    ]
    yw = np.arange(len(waves))[::-1] + len(things) + 0.8
    for (lab, lo, hi, col), y in zip(waves, yw):
        ax.plot([lo, hi], [y, y], color=col, lw=6, solid_capstyle="butt")
        ax.text(hi * 1.6, y, lab, fontsize=8, va="center", color=col if col != GREY else INK)
    for k, (lab, lo, hi) in enumerate(things):
        y = len(things) - 1 - k
        ax.plot([lo, hi], [y, y], color=INK, lw=3, solid_capstyle="butt")
        if hi > 0.5:
            ax.text(lo / 1.6, y, lab, fontsize=8, va="center", ha="right")
        else:
            ax.text(hi * 1.6, y, lab, fontsize=8, va="center")
    ax.axvspan(C / 80e3, C / 20e3, color=MAGENTA, alpha=0.08, lw=0)
    ax.axhline(len(things) - 0.1, color=GREY, lw=0.6)
    ax.text(25, len(things) + 0.15, "wavelengths", fontsize=8, style="italic", va="bottom", ha="right")
    ax.text(25, len(things) - 0.35, "sizes of things", fontsize=8, style="italic", va="top", ha="right")
    ax.set_xscale("log")
    ax.set_xlim(1e-8, 30)
    ax.set_ylim(-0.8, yw.max() + 0.8)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Size or wavelength (m)")
    fig.savefig(FIG / "ladder.pdf"); plt.close(fig)


C_LIGHT = 299_792_458.0


# ------------------------------------------------------------------ what sound denies
def wall_echo(chi, W=1.5, r0=3.0, freqs=None):
    """Monostatic echo power of a flat strip of width W at range r0, tilted by chi (rad), Huygens sum in 2D.

    Each element of the strip re-radiates with a delay set by the path there and back, and with spherical spreading.
    Returns the power averaged over freqs, relative to normal incidence.
    """
    freqs = np.linspace(20e3, 80e3, 41) if freqs is None else freqs
    ds = C / freqs.max() / 10
    s = np.arange(-W / 2, W / 2 + ds / 2, ds)
    out = []
    for c in np.atleast_1d(chi):
        x = r0 - s * np.sin(c)
        y = s * np.cos(c)
        rho = np.hypot(x, y)
        cos_inc = np.abs(x * np.cos(c) + y * np.sin(c)) / rho      # obliquity of each element
        ph = np.exp(-2j * np.pi * freqs[:, None] * 2 * rho[None, :] / C)
        sumf = (ph * (cos_inc / rho ** 2)[None, :]).sum(1) * ds
        out.append(np.abs(sumf) ** 2 * freqs ** 2)     # the 1/lambda of the Huygens elements, squared
    return np.array(out).mean(1) if len(out) > 1 else np.array(out)[0].mean()


def fig_denies():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(wspace=0.5))

    ax = axs[0]
    D = np.logspace(-2, 0, 100)
    for f, col in ((80e3, MAGENTA), (40e3, TEAL), (20e3, AMBER)):
        ax.plot(D * 100, np.rad2deg(0.886 * C / f / D), color=col, label=f"sound, {f / 1e3:.0f} kHz")
    ax.plot(D * 100, np.rad2deg(0.886 * 550e-9 / D), "--", color=INK, lw=1, label="light, 550 nm")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1, 100); ax.set_ylim(1e-9, 500)          # room under the light curve for the legend
    ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1, 100])
    ax.set_xlabel("Aperture $D$ (cm)"); ax.set_ylabel(r"Main lobe width ($^\circ$)")
    ax.set_title("a) Resolution", loc="left", fontsize=10)
    # the frequencies belong to panel a only: a legend under all three panels made the single curves of b and c look
    # like the 80 kHz result (Jan, 1.1 review v2)
    ax.legend(loc="lower left", fontsize=7, handlelength=1.4, borderaxespad=0.3, labelspacing=0.25)

    ax = axs[1]
    r = np.linspace(0.5, 20, 200)
    ax.plot(r, C / (2 * r), color=INK)
    ax.axhline(30, color=GREY, ls="--", lw=1)
    ax.text(19.5, 33, "video, 30 frames/s", fontsize=8, ha="right", va="bottom", color=INK)
    ax.text(10, 200, "sound, any frequency", fontsize=8, ha="center", va="center", color=INK)
    r5 = 5.0
    ax.plot(r5, C / (2 * r5), "o", color=INK, ms=4)
    ax.set_yscale("log"); ax.set_xlim(0, 20); ax.set_ylim(5, 500)
    ax.set_xlabel("Maximum range $r_{\\max}$ (m)"); ax.set_ylabel("Pings per second")
    ax.set_title("b) Frame Rate", loc="left", fontsize=10)

    ax = axs[2]
    chi = np.deg2rad(np.arange(0, 60.5, 0.5))
    P = wall_echo(chi)
    P0 = wall_echo(np.array([0.0, 0.0]))[0]
    PdB = 10 * np.log10(P / P0)
    ax.plot(np.rad2deg(chi), PdB, color=INK)
    ax.plot(np.rad2deg(chi), 10 * np.log10(np.cos(chi)), "--", color=GREY, lw=1, label="light, matte wall")
    lim = np.rad2deg(np.arctan(0.75 / 3.0))
    ax.axvline(lim, color=GREY, lw=0.8, ls=":")
    ax.set_xlim(0, 60); ax.set_ylim(-60, 5)
    ax.set_xlabel(r"Angle of incidence ($^\circ$)"); ax.set_ylabel("Echo level (dB)")
    ax.set_title("c) A Specular World", loc="left", fontsize=10)

    ax.text(27, -13, "sound, flat wall,\n20 to 80 kHz", fontsize=8, color=INK, va="top")
    ax.text(58, -7, "light, matte wall", fontsize=8, color=GREY, ha="right", va="top")
    fig.subplots_adjust(bottom=0.2)
    fig.savefig(FIG / "denies.pdf"); plt.close(fig)

    def at(deg):
        return float(np.interp(deg, np.rad2deg(chi), PdB))

    num("wallLim", lim, "{:.0f}")
    num("wallTwenty", at(20), "{:.0f}")
    num("wallForty", at(40), "{:.0f}")
    num("lightForty", 10 * np.log10(np.cos(np.deg2rad(40))), "{:.1f}")


# ------------------------------------------------------------------ numbers in the text
def numbers():
    for f, name in ((20e3, "Twenty"), (40e3, "Forty"), (80e3, "Eighty")):
        num("lam" + name, C / f * 1e3, "{:.1f}")
    num("lamRatio", round((C / 40e3) / 550e-9, -2), "{:,.0f}")   # at 40 kHz, rounded (audit 2026-11-20)
    num("usPerMm", 2e-3 / C * 1e6, "{:.1f}")
    num("psPerMm", 2e-3 / C_LIGHT * 1e12, "{:.1f}")
    num("speedRatio", C_LIGHT / C, "{:,.0f}")
    D = 0.10
    num("lobeSoundTen", np.rad2deg(0.886 * (C / 40e3) / D), "{:.1f}")
    num("lobeLightFive", np.rad2deg(0.886 * 550e-9 / 5e-3) * 3600, "{:.0f}")
    num("pingMs", 2 * 5.0 / C * 1e3, "{:.0f}")
    num("pingRate", C / (2 * 5.0), "{:.0f}")
    num("roughSound", C / 40e3 / 8 * 1e3, "{:.1f}")
    num("roughLight", 550e-9 / 8 * 1e9, "{:.0f}")
    a = 5e-6                                                # radius of a fog droplet of 10 um
    ka = 2 * np.pi * a / (C / 40e3)
    num("dropletKa", ka, "{:.3f}")
    num("dropletDb", 20 * np.log10(5 / 3 * ka ** 2), "{:.0f}")   # Rayleigh law of 3.2, relative to the geometric echo
    num("bandKHz", (rtis.BAND[1] - rtis.BAND[0]) / 1e3)


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    fig_message()
    fig_ladder()
    fig_denies()
    numbers()
    with open(FIG / "numbers.tex", "w", encoding="utf-8") as fh:
        for k, v in NUM.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(f"wrote {len(NUM)} numbers")


if __name__ == "__main__":
    main()
