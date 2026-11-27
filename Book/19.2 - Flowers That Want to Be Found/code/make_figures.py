"""Figures and numbers for book note 16.3, "Flowers That Want to Be Found". Writes figures/*.pdf and
figures/numbers.tex.

Built up from simple to complex (Jan, 2026-11-19):
  1. rays in a hollow sphere (2D cross section): the paths that return to the sensor after n bounces, their delays
     t_n = 2 n a sin(pi / 2n) / c, and the spacing of the first two peaks, compared with the spacings that Simon et al.
     (PNAS 2020) report for their reflectors,
  2. one frequency (50 kHz): the echo of a spherical dish from physical optics (Kirchhoff), bounce by bounce, against
     the aspect angle chi, next to a flat disc and a ball,
  3. the depth of the dish (h/a = 0.40 to 1.0) at one frequency,
  4. the whole eRTIS band, 20 to 80 kHz: the spectral pattern against aspect, the notch comb, the impulse response,
  5. the real sensor: an eRTIS (32 microphones, data/mic_coordinates.mat) on a robot that drives towards a clutter
     screen with two dishes in it, delay-and-sum in the horizontal plane, and the peak-pair detector with an
     evidence map in the world (after the algorithm in the supplement of Simon et al. 2020), with Monte Carlo.

The physical-optics solver: rigid, scalar, monostatic plane wave. The dish is a spherical cap of radius of
curvature a, opening angle chi_r (depth h = a (1 - cos chi_r)), meshed with equal-area patches (Fibonacci). The
first bounce uses the lit inner surface (rim shadowing included), the surface field 2 p_inc, and every next bounce
is the Kirchhoff integral of the previous surface field over the cap (iterated physical optics). On a sphere the
kernel reduces to (1 + jkR) exp(-jkR) / (8 pi a R). The far field is normalized so that |f| is the echo length
sigma_p of 3.1 (a flat plate gives b h / lambda, a ball a / 2), with the phase referred to the center of curvature.
Heavy results are cached in data/cache_*.npz (recomputed when the parameters change).

Frame: the sensor frame of Note 7 (x forward, y left, z up). The robot drives in the world frame (x_w, y_w) with
heading gamma = 0, and the eRTIS images the horizontal plane (elevation 0), so tau_i(psi) = sin(theta) p_y(i) / c.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numexpr as ne
import numpy as np
import scipy.io
from matplotlib.patches import Arc, Circle
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.signal import find_peaks
from scipy.special import j1

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, available, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
DATA = HERE / "data"
C = 343.0
INK = "#252D32"
DEG = r"$^\circ$"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)

# ------------------------------------------------------------------ the dishes
A_DISH = 0.035                      # radius of curvature of the main dish (Simon's 'green' reflector), m
H_DISH = 0.025                      # its depth, m (h / a = 0.714, the deepest of Simon's recommended range)
A_SMALL = 0.020                     # a second, smaller dish with the same h / a, for the code of section 6
DX = 0.95e-3                        # mesh spacing of the physical-optics solver (lambda / 4.5 at 80 kHz)
FR = np.arange(20e3, 80e3 + 1, 1e3) # the eRTIS band, 1 kHz steps (61 frequencies, a 1 ms time window)
ASP = np.arange(-90, 91, 2.0)       # aspect angles chi, deg
F1 = 50e3                           # the one frequency of sections 2 to 4

# Reported by Simon et al. (PNAS 2020): radii of curvature (mm) and peak spacings (us) of their reflectors, the slope
# of the measured hemispheres (us per mm), the depth window, and the Marcgravia leaf (supplement).
SIMON_R = np.array([32.0, 35.0, 50.0, 70.0])
SIMON_DT = np.array([78.0, 82.0, 122.0, 171.0])
SIMON_SLOPE_MEAS = 2.391
SIMON_SLOPE_THEO = 2.414


def rim_angle(h_over_a):
    """Opening angle chi_r of a spherical cap of relative depth h / a, rad."""
    return np.arccos(1.0 - h_over_a)


def t_n(n, a):
    """Delay of the n-bounce retro path, from the center of curvature and back, s."""
    return 2.0 * n * a * np.sin(np.pi / (2.0 * n)) / C


DT_FACTOR = 2 * np.sqrt(2) - 2      # (t_2 - t_1) c / a


# ------------------------------------------------------------------ physical optics on a spherical cap
def cap_mesh(a, chi_r, dx=DX):
    """Equal-area points on the inner surface of a cap (axis along +x, the opening facing +x, center of curvature at
    the origin, bottom at (-a, 0, 0)), inward normals, and the patch area."""
    area = 2 * np.pi * a * a * (1 - np.cos(chi_r))
    n = int(np.ceil(area / dx ** 2))
    i = np.arange(n) + 0.5
    cz = 1 - (1 - np.cos(chi_r)) * i / n
    ph = np.pi * (1 + 5 ** 0.5) * i
    s = np.sqrt(1 - cz ** 2)
    P = a * np.stack([-cz, s * np.cos(ph), s * np.sin(ph)], 1)
    return P, -P / a, area / n


def po_dish(a, h_over_a, freqs, asp_deg, nb=3, block=1500):
    """Echo length (complex, m) of a spherical dish, bounce by bounce, [nb, F, A]. The sensor lies in the xy-plane
    at the aspect angle chi from the dish axis. Phase referred to the center of curvature."""
    chi_r = rim_angle(h_over_a)
    P, nrm, dA = cap_mesh(a, chi_r)
    N = len(P)
    asp = np.radians(np.atleast_1d(asp_deg))
    d = np.stack([np.cos(asp), np.sin(asp), 0 * asp], 1)
    pd = P @ d.T
    lit = (nrm @ d.T) > 0
    t = -2 * pd                                     # second hit of the ray from P towards the sensor
    for k in range(len(asp)):
        Q = P + t[:, k:k + 1] * d[k]
        lit[:, k] &= ~((t[:, k] > 1e-12) & ((-Q[:, 0] / a) >= np.cos(chi_r) - 1e-9))
    out = np.zeros((nb, len(freqs), len(asp)), complex)
    g0 = 1 / (8 * np.pi * a)
    for fi, f in enumerate(freqs):
        k = 2 * np.pi * f / C
        e = np.exp(1j * k * pd)
        Jn = 2 * e * lit
        rad = (1j * k / (4 * np.pi)) * (nrm @ d.T) * e * dA
        out[0, fi] = (Jn * rad).sum(0)
        for b in range(1, nb):
            new = np.empty_like(Jn)
            for s in range(0, N, block):
                R = np.sqrt(((P[s:s + block, None, :] - P[None, :, :]) ** 2).sum(-1))  # noqa: F841 (numexpr)
                K = ne.evaluate("where(R > 0, (1 + 1j * k * R) * exp(-1j * k * R) * g0 / where(R > 0, R, 1), 0)")
                new[s:s + block] = K @ Jn
            Jn = 2 * new * dA
            out[b, fi] = (Jn * rad).sum(0)
    return out


def cached(name, params, fn):
    """Load data/cache_<name>.npz if it was made with the same parameters, else compute fn() and store it."""
    path = DATA / f"cache_{name}.npz"
    key = json.dumps(params, sort_keys=True)
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if str(z["key"]) == key:
            return {k: z[k] for k in z.files if k != "key"}
    print(f"computing {name} ...", flush=True)
    res = fn()
    np.savez(path, key=key, **res)
    return res


def disc_sigma(b, f, chi_deg):
    """Physical-optics echo length of a flat disc of radius b at aspect chi (complex, m)."""
    lam = C / np.asarray(f, float)
    chi = np.radians(chi_deg)
    x = 2 * (2 * np.pi / lam) * b * np.sin(chi)
    pat = np.where(np.abs(x) < 1e-9, 1.0, 2 * j1(x) / np.where(np.abs(x) < 1e-9, 1, x))
    return 1j * np.pi * b ** 2 / lam * np.cos(chi) * pat


def db(x, floor=-200):
    return np.maximum(20 * np.log10(np.abs(x) + 1e-30), floor)


def band_weight(f):
    """Hann weighting over 20 to 80 kHz (the equalized and windowed filter of 4.1)."""
    return np.sin(np.pi * (np.asarray(f) - 20e3) / 60e3) ** 2


def impulse(H, freqs, t):
    """Analytic, band-limited impulse response from the spectrum H [F, ...] at the times t (s), [T, ...]."""
    E = np.exp(2j * np.pi * np.outer(t, freqs)) * band_weight(freqs)[None, :]
    return E @ H / band_weight(freqs).sum()


# ------------------------------------------------------------------ figure 1: the message
def fig_message(po, nums):
    tot = po["s"].sum(0)
    fi = int(np.argmin(np.abs(FR - F1)))
    chi = ASP
    b_disc = A_DISH * np.sin(rim_angle(H_DISH / A_DISH))
    ts_dish = db(tot[fi])
    chf = np.linspace(-90, 90, 3601)
    ts_discf = db(disc_sigma(b_disc, F1, chf))
    ts_disc = db(disc_sigma(b_disc, F1, chi))
    ts_ball = np.full_like(chi, 20 * np.log10(A_DISH / 2))
    t = np.arange(150e-6, 400e-6, 1e-6)
    ir = impulse(tot, FR, t)
    env = db(ir)
    env -= env.max()

    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.7), gridspec_kw=dict(width_ratios=[1.05, 1]))
    ax[0].plot(chi, ts_dish, color=MAGENTA, lw=1.8, label="dish, $a = %.0f$ mm, $h = %.0f$ mm" % (A_DISH * 1e3, H_DISH * 1e3))
    ax[0].plot(chf, ts_discf, color=TEAL, lw=0.9, label="flat disc of the same opening")
    ax[0].plot(chi, ts_ball, color=AMBER, lw=1.3, label="ball, radius $a$")
    ax[0].set(xlim=(-90, 90), ylim=(-60, 0), xlabel=r"Aspect angle $\vartheta$ (" + DEG + ")",
              ylabel="Target strength TS (dB)", title="a) Echo Strength at 50 kHz")
    ax[0].set_xticks(np.arange(-90, 91, 30))
    im = ax[1].pcolormesh(chi, t * 1e6, np.clip(env, -40, 0), cmap=CMAP, shading="nearest", rasterized=True)
    for n, ls in ((1, "--"), (2, ":")):
        ax[1].axhline(t_n(n, A_DISH) * 1e6, color="white", lw=0.9, ls=ls)
    lbox = dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none")
    ax[1].text(-84, t_n(1, A_DISH) * 1e6 - 14, "$t_1$", color=INK, fontsize=10, bbox=lbox)
    ax[1].text(-84, t_n(2, A_DISH) * 1e6 + 14, "$t_2$", color=INK, fontsize=10, bbox=lbox)
    ax[1].set(xlim=(-90, 90), xlabel=r"Aspect angle $\vartheta$ (" + DEG + ")", ylabel=r"Delay $t$ ($\mu$s)",
              title="b) Echo of the Dish, 20 to 80 kHz")
    ax[1].set_xticks(np.arange(-90, 91, 30))
    ax[1].grid(False)
    cb = fig.colorbar(im, ax=ax[1], pad=0.02)
    cb.set_label("Envelope (dB)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.3, 0.0), **LEG)
    fig.tight_layout(rect=(0, 0.09, 1, 1))              # the legend clear of the axis labels
    print_lines(fig).savefig(FIG / "message.pdf")
    plt.close(fig)

    # numbers: levels on axis and the angles over which each stays within 6 dB of its maximum
    def width6(ts):
        ok = chi[ts >= ts.max() - 6]
        return ok.max() - ok.min()
    nums["tsDish"] = f"{ts_dish[chi == 0][0]:.0f}"
    nums["tsDisc"] = f"{ts_disc[chi == 0][0]:.0f}"
    nums["tsBall"] = f"{ts_ball[0]:.0f}"
    nums["wDish"] = f"{width6(ts_dish):.0f}"
    # the disc lobe is narrower than the 2 deg grid, so evaluate it on a fine grid
    cf = np.linspace(-20, 20, 4001)
    tf = db(disc_sigma(b_disc, F1, cf))
    nums["wDisc"] = f"{cf[tf >= tf.max() - 6].ptp():.1f}"
    nums["discB"] = f"{b_disc * 1e3:.1f}"
    nums["dishOverBall"] = f"{ts_dish[chi == 0][0] - ts_ball[0]:.0f}"
    nums["dishThirty"] = f"{ts_dish[chi == 30][0]:.0f}"
    nums["discThirty"] = f"{ts_disc[chi == 30][0]:.0f}"


# ------------------------------------------------------------------ figure 2: rays in a hollow sphere
def ray_panel(ax, chi_deg, chi_r, title):
    a = 1.0
    # dish: arc around the bottom at (-a, 0), the opening faces +x (the sensor is on the right)
    th = np.linspace(-np.pi, np.pi, 400)
    ax.plot(a * np.cos(th), a * np.sin(th), color=GREY, lw=0.6, ls=":")
    th = np.linspace(np.pi - chi_r, np.pi + chi_r, 200)
    ax.plot(a * np.cos(th), a * np.sin(th), color=INK, lw=2.4)
    ax.plot(0, 0, "+", color=INK, ms=7)
    ax.text(0.04, -0.13, "O", fontsize=9, color=INK)
    chi = np.radians(chi_deg)
    dvec = np.array([np.cos(chi), np.sin(chi)])           # towards the sensor
    perp = np.array([-dvec[1], dvec[0]])
    for n, col in ((1, MAGENTA), (2, TEAL), (3, AMBER)):
        # hit points: polar angles (from -d, the direction away from the sensor) -(n-1)pi/2n ... +(n-1)pi/2n
        offs = (np.arange(n) - (n - 1) / 2) * np.pi / n
        base = np.arctan2(-dvec[1], -dvec[0])
        pts = np.array([[a * np.cos(base + o), a * np.sin(base + o)] for o in offs])
        ang_from_axis = np.degrees(np.abs(np.angle(np.exp(1j * (base + offs - np.pi)))))
        ok = np.all(ang_from_axis <= np.degrees(chi_r) + 1e-6)
        ls = "-" if ok else "--"
        alpha = 1.0 if ok else 0.35
        start = pts[0] + dvec * (1.6 - pts[0] @ dvec)
        end = pts[-1] + dvec * (1.6 - pts[-1] @ dvec)
        path = np.vstack([start, pts, end])
        ax.plot(path[:, 0], path[:, 1], color=col, lw=1.3, ls=ls, alpha=alpha,
                label=f"$n = {n}$" if chi_deg == 0 else None)
        ax.annotate("", xy=pts[0] + 0.25 * (start - pts[0]) / np.linalg.norm(start - pts[0]) * 0,
                    xytext=start, arrowprops=dict(arrowstyle="->", color=col, lw=1.0, alpha=alpha))
    ax.plot([0, 1.55 * dvec[0]], [0, 1.55 * dvec[1]], color=GREY, lw=0.6, ls="-.")
    ax.set(xlim=(-1.15, 1.7), ylim=(-1.25, 1.25), aspect="equal", title=title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def fig_rays(nums):
    chi_r = rim_angle(H_DISH / A_DISH)
    fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.5), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    ray_panel(ax[0], 0, chi_r, r"a) Seen Head-On, $\vartheta = 0$" + DEG)
    ray_panel(ax[1], 20, chi_r, r"b) Seen at $\vartheta = 20$" + DEG)
    a_mm = np.linspace(0, 80, 2)
    ax[2].plot(a_mm, DT_FACTOR * a_mm * 1e-3 / C * 1e6, color=MAGENTA, lw=1.6,
               label=r"$t_2 - t_1 = (2\sqrt{2} - 2)\, a / c$")
    ax[2].plot(a_mm, SIMON_SLOPE_MEAS * a_mm, color=GREY, lw=1.0, ls="--", label="hemispheres, measured fit")
    ax[2].plot(SIMON_R, SIMON_DT, "o", color=INK, ms=5, mfc="white", label="reflectors of Simon et al.")
    ax[2].set(xlim=(0, 80), ylim=(0, 260), xlabel="Radius of curvature $a$ (mm)",
              ylabel=r"Peak spacing $t_2 - t_1$ ($\mu$s)", title="c) Spacing Against Size")
    ax[2].legend(loc="upper left", **LEG)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, ["$n = 1$ (through O)", "$n = 2$ (45" + DEG + " ring)", "$n = 3$ (60" + DEG + " ring)"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.34, -0.02), **LEG)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    print_lines(fig).savefig(FIG / "rays.pdf")
    plt.close(fig)
    nums["chiR"] = f"{np.degrees(chi_r):.0f}"
    nums["hOverA"] = f"{H_DISH / A_DISH:.2f}"
    nums["aDish"] = f"{A_DISH * 1e3:.0f}"
    nums["hDish"] = f"{H_DISH * 1e3:.0f}"
    nums["tOne"] = f"{t_n(1, A_DISH) * 1e6:.0f}"
    nums["tTwo"] = f"{t_n(2, A_DISH) * 1e6:.0f}"
    nums["tThree"] = f"{t_n(3, A_DISH) * 1e6:.0f}"
    nums["dtFactor"] = f"{DT_FACTOR:.3f}"
    nums["dtDish"] = f"{DT_FACTOR * A_DISH / C * 1e6:.1f}"
    nums["dtPerMm"] = f"{DT_FACTOR * 1e-3 / C * 1e6:.2f}"
    nums["notchDf"] = f"{1 / (DT_FACTOR * A_DISH / C) / 1e3:.1f}"
    nums["piMinusTwo"] = f"{np.pi - 2:.2f}"
    nums["simonSlopeMeas"] = f"{SIMON_SLOPE_MEAS:.3f}"
    nums["simonSlopeTheo"] = f"{SIMON_SLOPE_THEO:.3f}"
    for r, dt, name in zip(SIMON_R, SIMON_DT, ("A", "B", "C", "D")):
        nums[f"simonR{name}"] = f"{r:.0f}"
        nums[f"simonDt{name}"] = f"{dt:.0f}"
        nums[f"theoDt{name}"] = f"{DT_FACTOR * r * 1e-3 / C * 1e6:.0f}"
    nums["ringFull"] = f"{np.degrees(chi_r) - 45:.0f}"
    nums["ringThree"] = f"{np.degrees(chi_r) - 60:.0f}"
    # the pairs of 45 deg points perpendicular to the plane of incidence lie at arccos(cos45 cos chi) from the axis
    nums["ringPart"] = f"{np.degrees(np.arccos(np.cos(chi_r) / np.cos(np.pi / 4))):.0f}"


# ------------------------------------------------------------------ figure 3: bounce by bounce
def fig_bounces(po, nums):
    s = po["s"]
    fi = int(np.argmin(np.abs(FR - F1)))
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.6))
    ax[0].plot(ASP, db(s.sum(0)[fi]), color=MAGENTA, lw=1.8, label="all bounces")
    ax[0].plot(ASP, db(s[1, fi]), color=TEAL, lw=1.3, label="$n = 2$")
    ax[0].plot(ASP, db(s[2, fi]), color=AMBER, lw=1.3, label="$n = 3$")
    ax[0].plot(ASP, db(s[0, fi]), color=GREY, lw=1.3, label="$n = 1$")
    ax[0].axhline(20 * np.log10(A_DISH / 2), color=INK, lw=0.7, ls="--", label="ball of radius $a$")
    ax[0].set(xlim=(-90, 90), ylim=(-60, -5), xlabel=r"Aspect angle $\vartheta$ (" + DEG + ")",
              ylabel="Target strength TS (dB)", title="a) Bounce by Bounce, 50 kHz")
    ax[0].set_xticks(np.arange(-90, 91, 30))
    i0 = int(np.argmin(np.abs(ASP)))
    i30 = int(np.argmin(np.abs(ASP - 30)))
    ax[1].plot(FR / 1e3, db(s.sum(0)[:, i0]), color=MAGENTA, lw=1.8)
    ax[1].plot(FR / 1e3, db(s[1, :, i0]), color=TEAL, lw=1.3)
    ax[1].plot(FR / 1e3, db(s[2, :, i0]), color=AMBER, lw=1.3)
    ax[1].plot(FR / 1e3, db(s[0, :, i0]), color=GREY, lw=1.3)
    ax[1].axhline(20 * np.log10(A_DISH / 2), color=INK, lw=0.7, ls="--")
    ax[1].set(xlim=(20, 80), ylim=(-60, -5), xlabel="Frequency $f$ (kHz)", ylabel="Target strength TS (dB)",
              title=r"b) Against Frequency, $\vartheta = 0$" + DEG)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.03), **LEG)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    print_lines(fig).savefig(FIG / "bounces.pdf")
    plt.close(fig)
    one = db(s[0, fi])
    sel = np.abs(ASP) <= 60
    nums["bOneMin"] = f"{one[sel].min():.1f}"
    nums["bOneMax"] = f"{one[sel].max():.1f}"
    nums["ballTS"] = f"{20 * np.log10(A_DISH / 2):.1f}"
    nums["bTwoZero"] = f"{db(s[1, fi, i0]):.0f}"
    nums["twoOverBall"] = f"{db(s[1, fi, i0]) - 20 * np.log10(A_DISH / 2):.0f}"
    nums["bTwoMaxF"] = f"{db(s[1, :, i0]).max():.0f}"
    nums["bTwoMaxAt"] = f"{FR[np.argmax(db(s[1, :, i0]))] / 1e3:.0f}"
    nums["bThreeZero"] = f"{db(s[2, fi, i0]):.0f}"
    nums["bTwoThirty"] = f"{db(s[1, fi, i30]):.0f}"
    i45 = int(np.argmin(np.abs(ASP - 46)))
    nums["bTwoFortySix"] = f"{db(s[1, fi, i45]):.0f}"
    # slope of the double bounce over the band (dB per decade), on axis
    p = np.polyfit(np.log10(FR), db(s[1, :, i0]), 1)
    nums["bTwoSlope"] = f"{p[0]:.0f}"
    nums["bTwoTwenty"] = f"{db(s[1, 0, i0]):.0f}"
    nums["bTwoEighty"] = f"{db(s[1, -1, i0]):.0f}"


# ------------------------------------------------------------------ figure 6: measured, reworked parts
def fig_simon():
    """Reworked parts of Simon et al. 2020 (consolidation pass, 2026-11-20): the three spectral patterns of Fig. 1D-F
    without the paper's panel letters, and only the impulse response of the Marcgravia leaf from Fig. 2A (the leaf
    photo, the repeated spectral pattern and the time-angle panel are dropped), with the book's panel titles."""
    im1 = Image.open(DATA / "simon2020_fig1.png").convert("RGB")
    im2 = Image.open(DATA / "simon2020_fig2.png").convert("RGB")
    top = np.array(im1.crop((0, 352, im1.width, im1.height)))
    for x0, x1 in ((75, 110), (485, 515), (889, 918)):              # paint out the letters D, E, F
        top[:33, x0:x1] = 255
    imp = np.array(im2.crop((972, 62, 1335, 303)))                  # the impulse response of Fig. 2A
    grey = (np.abs(imp.astype(int) - 218).max(2) <= 2)              # the grey box of panel A becomes white
    imp[grey] = 255
    W = 7.2
    ht, hb = W * top.shape[0] / top.shape[1], 0.42 * W * imp.shape[0] / imp.shape[1]
    fig = plt.figure(figsize=(W, ht + hb + 0.55))
    H = ht + hb + 0.55
    a1 = fig.add_axes([0, (hb + 0.35) / H, 1, ht / H])
    a1.imshow(top, interpolation="lanczos")
    a1.axis("off")
    for x, t in ((0.0, r"a) $\it{Crescentia\ cujete}$"), (0.335, r"b) $\it{Mucuna\ holtonii}$"),
                 (0.625, r"c) $\it{Marcgravia\ evenia}$")):
        a1.text(x, 1.01, t, transform=a1.transAxes, fontsize=9, ha="left", va="bottom")
    a2 = fig.add_axes([0.0, 0.0, 0.42, hb / H])
    a2.imshow(imp, interpolation="lanczos")
    a2.axis("off")
    a2.text(0.0, 1.02, r"d) Impulse Response, $\it{Marcgravia}$ Leaf", transform=a2.transAxes, fontsize=9,
            ha="left", va="bottom")
    fig.savefig(FIG / "simon.pdf", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ the scene: eRTIS, clutter, two dishes
def ertis():
    """The 32 microphones of the eRTIS (data/mic_coordinates.mat, copied from 1.2), centered, [p_y, p_z] in m."""
    m = scipy.io.loadmat(DATA / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    return m - m.mean(0)


FS_DF = 50.0                                # frequency step of the scene, Hz (a window of 20 ms)
FSC = np.arange(20e3, 80e3 + 1, FS_DF)
NFFT = int(450e3 / FS_DF)                   # f_s = 450 kHz
THETA = np.arange(-90, 91, 1.0)             # bearing grid of the energyscape, deg
PINGS = np.arange(0.0, 1.01, 0.1)           # x_w of the robot at each ping, m (y_w = 0, heading gamma = 0)
N_CLUT = 126                                # discs in the clutter screen, as in Simon's experiment
B_CLUT = 0.019                              # their radius, m (38 mm plates)
SLAB_X = (2.0, 2.35)                        # depth range of the clutter slab, m
SLAB_Y = 1.4                                # its width, m
DISHES = ((A_DISH, np.array([2.15, -0.25]), np.radians(155.0)),    # (a, center of curvature O, axis azimuth)
          (A_SMALL, np.array([2.15, 0.30]), np.radians(-155.0)))
NOISE = 0.05                                 # rms noise per microphone and frequency bin (relative, see below)
THR_FACTOR = 2.0                             # threshold: this factor times the rms of the envelope (Simon: 2)
PAIR_DEG = 2.0                               # two peaks form a pair when their bearings differ by at most this
SIGMA_REL = 0.03                             # tolerance of the peak spacing, 3 % (Simon)
SMOOTH_M = 0.034                             # Gaussian smoothing of the evidence map, m (Simon)
FORGET = 0.8                                 # forgetting factor F of the evidence map (our choice)
GRID = 0.01
XG = np.arange(1.0, 3.0, GRID)
YG = np.arange(-1.0, 1.0, GRID)


def dish_spectra(po_s):
    """Interpolate the PO spectrum (1 kHz grid, 1 ms window) to the scene grid, exactly, [F_scene, A]."""
    tot = po_s.sum(0)                           # [F, A]
    T = 1.0 / 1e3
    tt = np.arange(len(FR)) * T / len(FR)
    h = np.exp(2j * np.pi * np.outer(tt, FR)) @ tot / len(FR)
    return np.exp(-2j * np.pi * np.outer(FSC, tt)) @ h


def make_clutter(rng):
    pos = np.stack([rng.uniform(SLAB_X[0], SLAB_X[1], N_CLUT), rng.uniform(-SLAB_Y / 2, SLAB_Y / 2, N_CLUT)], 1)
    # random normals within 70 deg of -x_w (the screen faces the robot loosely), 3D
    v = rng.normal(size=(N_CLUT, 3))
    v[:, 0] = -np.abs(v[:, 0]) - 0.6
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return pos, v


def ping(xr, clutter, dspec, pos_mics, rng):
    """Microphone spectra of one ping at (xr, 0), heading 0, and the delay-and-sum energyscape [T, Theta]."""
    cpos, cnrm = clutter
    amps, ranges, bear = [], [], []
    rob = np.array([xr, 0.0])
    for (a, o, ax_az), ds in zip(DISHES, dspec):
        dv = rob - o
        r = np.linalg.norm(dv)
        chi = np.degrees(np.angle(np.exp(1j * (np.arctan2(dv[1], dv[0]) - ax_az))))
        if abs(chi) < 89:
            i = int(np.argmin(np.abs(ASP - abs(chi))))
            amps.append(ds[:, i] / r ** 2)          # phase from O, so the delay below is that of O
            ranges.append(r)
            bear.append(np.arctan2(-dv[1], -dv[0]))
    for p, nv in zip(cpos, cnrm):
        dv = p - rob
        r = np.linalg.norm(dv)
        u = np.array([dv[0], dv[1], 0.0]) / r
        cchi = np.degrees(np.arccos(np.clip(abs(nv @ u), 0, 1)))
        amps.append(disc_sigma(B_CLUT, FSC, cchi) / r ** 2)
        ranges.append(r)
        bear.append(np.arctan2(dv[1], dv[0]))
    amps = np.array(amps)                         # [E, F]
    ranges = np.array(ranges)
    bear = np.array(bear)
    py = pos_mics[:, 0]
    tau_e = np.outer(np.sin(bear), py) / C       # [E, N] tau_i(psi_e)
    S = np.zeros((len(FSC), len(py)), complex)
    for e in range(len(amps)):
        ph = np.exp(-2j * np.pi * np.outer(FSC, 2 * ranges[e] / C - tau_e[e]))  # [F, N]
        S += amps[e][:, None] * ph
    S += NOISE * (rng.normal(size=S.shape) + 1j * rng.normal(size=S.shape)) / np.sqrt(2)
    tau_b = np.outer(py, np.sin(np.radians(THETA))) / C                      # [N, Theta]
    BF = np.einsum("fn,fnm->fm", S, np.exp(-2j * np.pi * FSC[:, None, None] * tau_b[None]), optimize=True) / len(py)
    BF *= band_weight(FSC)[:, None]
    X = np.zeros((NFFT, len(THETA)), complex)
    k0 = int(round(FSC[0] / FS_DF))
    X[k0:k0 + len(FSC)] = BF
    s = np.fft.ifft(X, axis=0) * NFFT / band_weight(FSC).sum()             # analytic, [T, Theta]
    return s


def detect(s, xr, dt_type):
    """Peak-pair evidence for one reflector type (spacing dt_type), deposited into the world grid. Peaks are the local
    maxima of the energyscape (in range and bearing) above THR_FACTOR times its rms, and a pair is two peaks within
    PAIR_DEG of bearing."""
    tt = np.arange(NFFT) / 450e3
    use = (tt > 2 * 0.6 / C) & (tt < 2 * 3.2 / C)
    env = np.abs(s[use])
    tt = tt[use]
    thr = THR_FACTOR * np.sqrt(np.mean(env ** 2))
    loc = (env == maximum_filter(env, size=(5, 3))) & (env > thr)
    it, ib = np.nonzero(loc)
    E = np.zeros((len(XG), len(YG)))
    if len(it) < 2:
        return E
    tp, bp = tt[it], THETA[ib]
    D = tp[None, :] - tp[:, None]               # t_b - t_a
    ia, ibb = np.nonzero((D > 0) & (np.abs(bp[None, :] - bp[:, None]) <= PAIR_DEG))
    sig = SIGMA_REL * dt_type
    L = np.exp(-0.5 * ((D[ia, ibb] - dt_type) / sig) ** 2)
    keep = L > 1e-3
    r = C * tp[ia[keep]] / 2
    th = np.radians(0.5 * (bp[ia[keep]] + bp[ibb[keep]]))
    x = xr + r * np.cos(th)
    y = r * np.sin(th)
    ix = np.round((x - XG[0]) / GRID).astype(int)
    iy = np.round((y - YG[0]) / GRID).astype(int)
    ok = (ix >= 0) & (ix < len(XG)) & (iy >= 0) & (iy < len(YG))
    np.add.at(E, (ix[ok], iy[ok]), L[keep][ok])
    return gaussian_filter(E, SMOOTH_M / GRID)


def run_scene(dspec, seed, keep_first=False):
    rng = np.random.default_rng(seed)
    clutter = make_clutter(rng)
    mics = ertis()
    dts = [DT_FACTOR * a / C for a, _, _ in DISHES]
    maps = [np.zeros((len(XG), len(YG))) for _ in dts]
    hist = []
    first = None
    for k, xr in enumerate(PINGS):
        s = ping(xr, clutter, dspec, mics, rng)
        if k == 0 and keep_first:
            first = s
        for j, dt in enumerate(dts):
            maps[j] = FORGET * maps[j] + detect(s, xr, dt)
        # after each ping: is the maximum of each map within 5 cm of its own dish (its point O)?
        row = []
        for j, (a, o, _) in enumerate(DISHES):
            im = np.unravel_index(np.argmax(maps[j]), maps[j].shape)
            pk = np.array([XG[im[0]], YG[im[1]]])
            row.append(np.linalg.norm(pk - o) < 0.05 + a)
        hist.append(row)
        if k == 0:
            maps_first = [m.copy() for m in maps]
    return dict(clutter=clutter, maps=maps, maps_first=maps_first, hist=np.array(hist), first=first)


def fig_clutter(dspec, mc, nums):
    sc = run_scene(dspec, seed=7, keep_first=True)
    cpos, _ = sc["clutter"]
    fig = plt.figure(figsize=(10.6, 7.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], wspace=0.45)   # c) clear of the color bar of b)
    ax = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(3)]
    # a) the scene, top view: x_w up the page, y_w to the left
    a0 = ax[0]
    a0.plot(cpos[:, 1], cpos[:, 0], ".", color=GREY, ms=3, label="clutter")
    for (a, o, az), col, lbl in zip(DISHES, (MAGENTA, TEAL), ("%.0f mm" % (A_DISH * 1e3),
                                                              "%.0f mm" % (A_SMALL * 1e3))):
        a0.plot([o[1], o[1] + 0.25 * np.sin(az)], [o[0], o[0] + 0.25 * np.cos(az)], color=col, lw=1.2, zorder=5)
        a0.plot(o[1], o[0], "D", color=col, mec="white", mew=0.6, ms=7, label=lbl, zorder=6)   # on top of the clutter
    a0.plot(np.zeros_like(PINGS), PINGS, "o", color=INK, ms=2.5, label="pings")
    a0.plot([0, 0], [0, 0.25], color=MAGENTA, lw=2)
    a0.plot([0, 0.25], [0, 0], color=TEAL, lw=2)
    a0.plot(0, 0, "o", color=INK, ms=4)
    a0.set(xlim=(1.0, -1.0), ylim=(-0.2, 2.6), aspect="equal", xlabel="$y_w$ (m)", ylabel="$x_w$ (m)",
           title="a) The Scene, Top View")
    # b) energyscape of the first ping
    tt = np.arange(NFFT) / 450e3
    r = C * tt / 2
    sel = (r > 1.6) & (r < 2.6)
    P = db(sc["first"][sel])
    P -= P.max()
    im = ax[1].pcolormesh(THETA, r[sel], np.clip(P, -40, 0), cmap=CMAP, shading="nearest", rasterized=True)
    ax[1].set(xlabel=r"Azimuth $\theta$ (" + DEG + ")", ylabel="Range $r$ (m)", title="b) One Ping, $P(r, \\psi)$")
    ax[1].set_xlim(-90, 90)
    ax[1].set_xticks(np.arange(-90, 91, 45))
    ax[1].grid(False)
    for (a, oo, _), mk in zip(DISHES, ("^", "v")):     # the two dishes (point O), as seen from the first ping
        dx, dy = oo[0] - PINGS[0], oo[1]
        ax[1].plot(np.degrees(np.arctan2(dy, dx)), np.hypot(dx, dy), mk, mfc="none", mec="white", ms=4.5, mew=0.9)
    cb = fig.colorbar(im, ax=ax[1], pad=0.02)
    cb.ax.set_title("dB", fontsize=9)                 # on top: at the side it ran into the axis label of c)
    # c) Monte Carlo: correct detections against pings
    pc = mc["hist"].mean(0)
    k = np.arange(1, len(PINGS) + 1)
    ax[2].plot(k, pc[:, 0] * 100, "-o", color=MAGENTA, ms=3, label="dish, %.0f mm" % (A_DISH * 1e3))
    ax[2].plot(k, pc[:, 1] * 100, "-s", color=TEAL, ms=3, label="dish, %.0f mm" % (A_SMALL * 1e3))
    ax[2].set(xlim=(0.5, len(PINGS) + 0.5), ylim=(0, 105), xlabel="Number of pings $m$",
              ylabel="Maximum on the dish (%)", title="c) Monte Carlo")
    ax[2].legend(loc="lower right", **LEG)
    ax[2].set_xticks(np.arange(1, len(PINGS) + 1, 2))
    # d-f) evidence maps
    ext = (YG[-1], YG[0], XG[0], XG[-1])
    for axx, M, ttl, o in ((ax[3], sc["maps_first"][0], "d) %.0f mm Map, 1 Ping" % (A_DISH * 1e3), DISHES[0][1]),
                           (ax[4], sc["maps"][0], "e) %.0f mm Map, %d Pings" % (A_DISH * 1e3, len(PINGS)), DISHES[0][1]),
                           (ax[5], sc["maps"][1], "f) %.0f mm Map, %d Pings" % (A_SMALL * 1e3, len(PINGS)), DISHES[1][1])):
        Mn = M / (M.max() + 1e-30)
        axx.imshow(Mn, origin="lower", extent=(YG[0], YG[-1], XG[0], XG[-1]), cmap=CMAP, aspect="equal",
                   interpolation="nearest", vmin=0, vmax=1)
        axx.set(xlim=(0.8, -0.8), ylim=(1.6, 2.6), xlabel="$y_w$ (m)", ylabel="$x_w$ (m)", title=ttl)
        axx.plot(cpos[:, 1], cpos[:, 0], ".", color="white", ms=1.2, alpha=0.6)
        for (a, oo, _), mk in zip(DISHES, ("^", "v")):
            axx.plot(oo[1], oo[0], mk, mfc="none", mec="white", ms=4.5, mew=0.9)   # small: print_lines scales it
        axx.grid(False)
    h0, l0 = a0.get_legend_handles_labels()
    a0.legend(h0[1:3], l0[1:3], loc="center left", borderaxespad=0.2, handletextpad=0.3, **LEG)   # empty side, off the track
    fig.tight_layout()
    print_lines(fig).savefig(FIG / "clutter.pdf")
    plt.close(fig)
    nums["nClut"] = f"{N_CLUT}"
    nums["slabDepthCm"] = f"{(SLAB_X[1] - SLAB_X[0]) * 100:.0f}"
    nums["slabWidth"] = f"{SLAB_Y:.1f}"
    nums["bClut"] = f"{B_CLUT * 2e3:.0f}"
    nums["nPings"] = f"{len(PINGS)}"
    nums["pingStep"] = f"{(PINGS[1] - PINGS[0]) * 100:.0f}"
    nums["forget"] = f"{FORGET:.1f}"
    nums["pairDeg"] = f"{PAIR_DEG:.0f}"
    nums["smoothCm"] = f"{SMOOTH_M * 100:.1f}"
    nums["nTrials"] = f"{mc['hist'].shape[0]}"
    nums["pcOneA"] = f"{pc[0, 0] * 100:.0f}"
    nums["pcOneB"] = f"{pc[0, 1] * 100:.0f}"
    nums["pcThreeA"] = f"{pc[2, 0] * 100:.0f}"
    nums["pcThreeB"] = f"{pc[2, 1] * 100:.0f}"
    nums["pcAllA"] = f"{pc[-1, 0] * 100:.0f}"
    nums["pcAllB"] = f"{pc[-1, 1] * 100:.0f}"
    nums["aSmall"] = f"{A_SMALL * 1e3:.0f}"
    nums["dtSmall"] = f"{DT_FACTOR * A_SMALL / C * 1e6:.1f}"
    nums["sigUsA"] = f"{SIGMA_REL * DT_FACTOR * A_DISH / C * 1e6:.1f}"
    nums["sigRel"] = f"{SIGMA_REL * 100:.0f}"
    ds = [DISHES[0][1], DISHES[1][1]]
    nums["dishRange"] = f"{np.linalg.norm(ds[0]):.1f}"
    # aspect of the big dish over the run
    chis = []
    for xr in PINGS:
        dv = np.array([xr, 0]) - DISHES[0][1]
        chis.append(abs(np.degrees(np.angle(np.exp(1j * (np.arctan2(dv[1], dv[0]) - DISHES[0][2]))))))
    nums["chiRunMin"] = f"{min(chis):.0f}"
    nums["chiRunMax"] = f"{max(chis):.0f}"


def codes_numbers(nums):
    """How many reflector sizes fit between 20 and 70 mm with spacings 6 sigma apart (3 % rule)."""
    a = 0.020
    n = 0
    sizes = []
    while a <= 0.0701:
        sizes.append(a)
        n += 1
        a *= 1 + 6 * SIGMA_REL
    nums["nCodes"] = f"{n}"
    nums["codeStep"] = f"{6 * SIGMA_REL * 100:.0f}"


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    nums = {}
    po = cached("dish", dict(a=A_DISH, h=H_DISH, dx=DX, fr=FR.tolist(), asp=ASP.tolist(), nb=3),
                lambda: dict(s=po_dish(A_DISH, H_DISH / A_DISH, FR, ASP, nb=3)))
    po_small = cached("small", dict(a=A_SMALL, ha=H_DISH / A_DISH, dx=DX, fr=FR.tolist(), asp=ASP.tolist(), nb=3),
                      lambda: dict(s=po_dish(A_SMALL, H_DISH / A_DISH, FR, ASP, nb=3)))
    fig_message(po, nums)
    fig_rays(nums)
    fig_bounces(po, nums)
    if available(DATA / "simon2020_fig1.png", DATA / "simon2020_fig2.png"):
        fig_simon()
    dspec = [dish_spectra(po["s"]), dish_spectra(po_small["s"])]
    n_mc = 40
    mc = cached("mc", dict(n=n_mc, pings=PINGS.tolist(), nclut=N_CLUT, noise=NOISE, forget=FORGET, thr=THR_FACTOR,
                           pair=PAIR_DEG, theta=THETA.tolist(),
                           dishes=[[a, o.tolist(), az] for a, o, az in DISHES], ver=4),
                lambda: dict(hist=np.array([run_scene(dspec, seed=100 + s)["hist"] for s in range(n_mc)])))
    fig_clutter(dspec, mc, nums)
    codes_numbers(nums)
    nums["fOne"] = f"{F1 / 1e3:.0f}"
    nums["lamOne"] = f"{C / F1 * 1e3:.1f}"
    nums["kaOne"] = f"{2 * np.pi * F1 / C * A_DISH:.0f}"
    with open(FIG / "numbers.tex", "w") as fh:
        for k, v in nums.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


if __name__ == "__main__":
    main()
