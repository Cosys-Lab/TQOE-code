"""Figures and numbers for book chapter 8.2, "Why Random Arrays?". Writes figures/*.pdf and figures/numbers.tex.

Conventions (the PEBM notation of Notes 7 and 12): the sensor looks along +x, y is its left, z is up, and the N
microphones lie in the YZ-plane, centered on the origin (the reference point):
  u(psi)        unit vector from the array towards the source in direction psi (azimuth theta, elevation varphi),
  p_y(i), p_z(i) position of microphone i,
  psi_y(i) + psi_z(i) = u_y p_y(i) + u_z p_z(i)   path difference, microphone i is closer to the source by this,
  tau_i(psi) = (psi_y(i) + psi_z(i)) / c           the lead of microphone i over the reference point.
Delay-and-sum steered to psi_0 (unit vector u0), at frequency f (narrowband), the beam pattern
  B_psi0(psi) = | (1/N) sum_i exp(j 2 pi f (u - u0)^T [0, p_y(i), p_z(i)] / c) |
Broadband: the incoherent mean of |B|^2 over the band (equal weight per frequency), the flat-band PSF of chapter 10.1.

Layouts, all with N = 32 microphones:
  dense regular   8 x 4 grid at lambda/2 of the top of the call band (80 kHz), small aperture,
  sparse regular  8 x 4 grid over the eRTIS aperture,
  sparse random   the real eRTIS layout (data/mic_coordinates.mat).
Inputs: the studio photos of the shared library Book/photos/library/ (Cosys-Lab), the aliasing example of the CPS lecture
(8 mics, 40 kHz, source at 20 deg, d = lambda/2 or 10 mm).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from scipy.spatial.distance import pdist

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from laeap import disk, laeap_grid  # noqa: E402
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402

FIG = HERE / "figures"
C = 343.0
F_LO, F_HI = 20e3, 80e3                    # eRTIS call band (hyperbolic sweep 80 -> 20 kHz)
BAND = np.linspace(F_LO, F_HI, 61)
F_NB = 40e3                                # narrowband example frequency
INK = "#252D32"
VMIN = -30
NAMES = ("dense regular", "sparse regular", "sparse random (eRTIS)")
COLS = (TEAL, GREY, MAGENTA)


# ------------------------------------------------------------------ geometry and beam patterns
def grid(nx, nz, dy, dz):
    gy, gz = np.meshgrid((np.arange(nx) - (nx - 1) / 2) * dy, (np.arange(nz) - (nz - 1) / 2) * dz)
    return np.stack([gy.ravel(), gz.ravel()], 1)


def layouts():
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3   # m, array plane
    rnd = m - m.mean(0)
    w, h = np.ptp(rnd[:, 0]), np.ptp(rnd[:, 1])
    sparse = grid(8, 4, w / 7, h / 3)
    d_half = C / F_HI / 2
    dense = grid(8, 4, d_half, d_half)
    return {"dense": dense, "sparse": sparse, "rnd": rnd}, (w, h)


def unit(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def power(pos, u, freqs, u0=None):
    """Mean of |B|^2 over freqs. pos [N, 2] (p_y, p_z) in m, u [..., 3] unit vectors u(psi)."""
    u0 = unit(0, 0) if u0 is None else u0
    ph = (u - u0)[..., 1:].reshape(-1, 2) @ pos.T                             # [M, N] path difference psi_y(i) + psi_z(i) - (look direction), M directions (m)
    P = np.zeros(ph.shape[0])
    for f in np.atleast_1d(freqs):
        P += np.abs(np.exp(2j * np.pi * f / C * ph).mean(1)) ** 2
    return (P / len(np.atleast_1d(freqs))).reshape(u.shape[:-1])


def basin(P, seed):
    """Pixels of image P whose steepest-ascent path (8 neighbours) ends in the local maximum reached from seed: the
    main lobe up to its nulls and saddles."""
    n0, n1 = P.shape
    pad = np.pad(P, 1, constant_values=-np.inf)
    idx = np.arange(n0 * n1).reshape(n0, n1)
    ipad = np.pad(idx, 1, constant_values=-1)
    best, nxt = P.copy(), idx.copy()
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            v = pad[1 + di:1 + di + n0, 1 + dj:1 + dj + n1]
            better = v > best
            best = np.where(better, v, best)
            nxt = np.where(better, ipad[1 + di:1 + di + n0, 1 + dj:1 + dj + n1], nxt)
    nxt = nxt.ravel()
    for _ in range(12):                                  # pointer jumping: 2^12 steps is more than enough
        nxt = nxt[nxt]
    top = nxt[np.ravel_multi_index(seed, P.shape)]
    return (nxt == top).reshape(P.shape)


def sidelobes(P, u, inside, u0=None):
    """Peak and mean sidelobe level (dB) outside the main lobe (the basin of the peak at u0)."""
    u0 = unit(0, 0) if u0 is None else u0
    ang = np.where(inside, np.arccos(np.clip(u @ u0, -1, 1)), np.inf)
    seed = np.unravel_index(np.argmin(ang), ang.shape)
    main = basin(np.where(inside, P, -1.0), seed)
    m = inside & ~main
    if not m.any():                                      # the main lobe fills the hemisphere: no sidelobe at all
        print("  no sidelobe outside the main lobe")
        return float("nan"), float("nan")
    return float(10 * np.log10(P[m].max())), float(10 * np.log10(P[m].mean()))


def width_deg(pos, f):
    """-3 dB width of the main lobe in azimuth (elevation 0), straight ahead."""
    az = np.linspace(-40, 40, 8001)
    b = power(pos, np.stack([unit(a, 0) for a in az]), [f])
    return float(np.ptp(az[b >= 0.5]))


# ------------------------------------------------------------------ figures
def geometry_numbers(lay):
    """Peak and mean sidelobe levels of the three layouts at 40 kHz (r = 1) and over 20-80 kHz (r = 2). The figure of
    these discs lives in chapter 6.3 (arrays.pdf), so only the numbers are computed here."""
    X, Y, u, inside = laeap_grid(301)
    res = {}
    for key in ("dense", "sparse", "rnd"):
        for r, freqs in ((1, [F_NB]), (2, BAND)):
            P = np.where(inside, power(lay[key], u, freqs), np.nan)
            res[(key, r)] = sidelobes(np.nan_to_num(P), u, inside)
    return res


def fig_bandwidth(lay):
    """a) Narrowband peak sidelobe over the call band. b) Broadband peak sidelobe against fractional bandwidth."""
    X, Y, u, inside = laeap_grid(181)
    fs = np.arange(F_LO, F_HI + 1, 5e3)
    fc = (F_LO + F_HI) / 2
    bmax = (F_HI - F_LO) / fc
    fb = np.linspace(0, bmax, 12)
    nb, bb, mean_rnd = {}, {}, []
    for key in lay:
        nb[key] = []
        for f in fs:
            pk, mn = sidelobes(power(lay[key], u, [f]), u, inside)
            nb[key].append(pk)
            if key == "rnd":
                mean_rnd.append(mn)
        bb[key] = []
        for b in fb:
            fr = np.linspace(fc * (1 - b / 2), fc * (1 + b / 2), 41) if b > 0 else [fc]
            bb[key].append(sidelobes(power(lay[key], u, fr), u, inside)[0])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    ax = axs[0]
    for key, nm, col in zip(lay, NAMES, COLS):
        ax.plot(fs / 1e3, nb[key], color=col, lw=1.6, marker="o", ms=2.5, label=nm)
    ax.plot(fs / 1e3, mean_rnd, color=MAGENTA, lw=1.0, ls="--", label="random, mean sidelobe")
    n1 = -10 * np.log10(32)
    for a in axs:
        a.axhline(n1, color=INK, lw=0.8, ls=":")
    axs[1].text(bmax * 100, n1 + 0.6, "$1/N$", fontsize=8, color=INK, ha="right")
    ax.set_xlabel("Frequency $f$ (kHz)"); ax.set_ylabel("Sidelobe level (dB)")
    ax.set_xlim(18, 82); ax.set_ylim(-25, 1); ax.set_xticks([20, 30, 40, 50, 60, 70, 80])
    ax.set_title("a) One Frequency at a Time", loc="left", fontsize=10)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=9.5, frameon=False,
               bbox_to_anchor=(0.5, -0.17))
    ax = axs[1]
    lo_ok = fc * (1 - fb / 2) >= 25e3 - 1        # the dense grid ends where the band reaches below 25 kHz
    for k, (key, col) in enumerate(zip(lay, COLS)):
        v = np.array(bb[key], float)
        if k == 0:                                 # the dense grid (teal), first in lay
            v = np.where(lo_ok, v, np.nan)
        ax.plot(fb * 100, v, color=col, lw=1.6, marker="o", ms=2.5)
    ax.set_xlabel(f"Fractional bandwidth around {fc / 1e3:.0f} kHz (%)")
    ax.set_xlim(-3, bmax * 100 + 3)
    ax.set_title("b) Summed Over a Band", loc="left", fontsize=10)
    print_lines(fig).savefig(FIG / "bandwidth.pdf"); plt.close(fig)
    return fs, nb, mean_rnd, fb, bb


def fig_freqs(lay):
    """PSF maps of the sparse regular grid and the eRTIS layout at 25, 50 and 80 kHz and over the band."""
    X, Y, u, inside = laeap_grid(221)
    cols = [([25e3], "25 kHz"), ([50e3], "50 kHz"), ([80e3], "80 kHz"), (BAND, "20 to 80 kHz")]
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.9), gridspec_kw=dict(wspace=0.04, hspace=0.12))
    for r, (key, nm) in enumerate((("sparse", "Sparse regular"), ("rnd", "Random (eRTIS)"))):
        for c, (fr, lab) in enumerate(cols):
            a = axs[r, c]
            P = power(lay[key], u, fr)
            D = np.where(inside, 10 * np.log10(np.maximum(P, 1e-6)), np.nan)
            im = a.pcolormesh(X, Y, D, cmap=CMAP, vmin=VMIN, vmax=0, shading="auto", rasterized=True)
            a.add_patch(plt.Circle((0, 0), np.nanmax(np.hypot(X, Y)[inside]), fill=False, ec=INK, lw=0.6))
            a.set_aspect("equal"); a.axis("off")
            letter = "abcdefgh"[r * 4 + c]
            a.set_title(f"{letter}) {lab}", loc="left", fontsize=9)
            if c == 0:
                a.text(-0.08, 0.5, nm, transform=a.transAxes, rotation=90, ha="right", va="center", fontsize=9)
    cax = fig.add_axes([0.92, 0.2, 0.015, 0.6])
    cb = fig.colorbar(im, cax=cax); cb.set_label("PSF (dB)", fontsize=9); cb.ax.tick_params(labelsize=8)
    fig.subplots_adjust(left=0.05, right=0.9, top=0.93, bottom=0.03)
    print_lines(fig).savefig(FIG / "freqs.pdf"); plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    apply()
    FIG.mkdir(exist_ok=True)
    lay, (w, h) = layouts()
    geo = geometry_numbers(lay)
    fs, nb, mean_rnd, fb, bb = fig_bandwidth(lay)
    fig_freqs(lay)

    X, Y, u, inside = laeap_grid(301)
    bb2550 = sidelobes(power(lay["rnd"], u, np.linspace(25e3, 50e3, 26)), u, inside)[0]
    bb2550s = sidelobes(power(lay["sparse"], u, np.linspace(25e3, 50e3, 26)), u, inside)[0]
    dy, dz = w / 7, h / 3
    L = []

    def cmd(n, v):
        if v in ("-0", "-0.0"):
            v = v[1:]
        if v.startswith("-") and v[1:2].isdigit():
            v = "$-$" + v[1:]                                          # a real minus sign in text
        L.append("\\newcommand{\\" + n + "}{" + v + "}")
    cmd("apW", f"{w * 1e3:.0f}"); cmd("apH", f"{h * 1e3:.0f}")
    cmd("minSpacing", f"{pdist(lay['rnd']).min() * 1e3:.1f}")
    cmd("gridDy", f"{dy * 1e3:.1f}"); cmd("gridDz", f"{dz * 1e3:.1f}")
    cmd("denseD", f"{C / F_HI / 2 * 1e3:.1f}")
    cmd("denseW", f"{np.ptp(lay['dense'][:, 0]) * 1e3:.0f}"); cmd("denseH", f"{np.ptp(lay['dense'][:, 1]) * 1e3:.0f}")
    for f, n in ((20e3, "Twenty"), (40e3, "Forty"), (80e3, "Eighty")):
        cmd("lam" + n, f"{C / f * 1e3:.1f}")
    cmd("sinSrc", f"{np.sin(np.radians(20)):.2f}"); cmd("lamOverD", f"{C / 40e3 / 10e-3:.2f}")
    cmd("wallGhost", f"{geo[('sparse', 2)][0] + 15:.0f}")
    # grating lobes of the sparse grid straight ahead: sin(theta) = lambda / d
    for f, n in ((40e3, "Forty"), (80e3, "Eighty")):
        lam = C / f
        cmd("glAz" + n, f"{np.degrees(np.arcsin(lam / dy)):.0f}" if lam < dy else "--")
        cmd("glEl" + n, f"{np.degrees(np.arcsin(lam / dz)):.0f}" if lam < dz else "--")
    cmd("fOnsetAz", f"{C / dy / 1e3:.0f}"); cmd("fOnsetEl", f"{C / dz / 1e3:.0f}")
    nfill = (int(np.floor(w / (C / F_HI / 2))) + 1) * (int(np.floor(h / (C / F_HI / 2))) + 1)
    cmd("nFill", f"{nfill}")
    cmd("invN", f"{-10 * np.log10(32):.0f}")
    for key, k in (("dense", "D"), ("sparse", "S"), ("rnd", "R")):
        cmd(f"nbPsl{k}", f"{geo[(key, 1)][0]:.0f}")
        cmd(f"bbPsl{k}", f"{geo[(key, 2)][0]:.0f}"); cmd(f"bbMean{k}", f"{geo[(key, 2)][1]:.0f}")
        cmd(f"width{k}", f"{width_deg(lay[key], F_NB):.1f}")
    cmd("nbMeanR", f"{geo[('rnd', 1)][1]:.0f}")
    cmd("rndPslMax", f"{max(nb['rnd']):.0f}"); cmd("rndPslMin", f"{min(nb['rnd']):.0f}")
    cmd("rndMeanSl", f"{np.mean(mean_rnd):.0f}")
    cmd("densePslMax", f"{max(nb['dense']):.0f}")
    cmd("bbFracMax", f"{fb[-1] * 100:.0f}")
    cmd("bbPslRtwofifty", f"{bb2550:.0f}"); cmd("bbPslStwofifty", f"{bb2550s:.0f}")
    cmd("fbRndHalf", f"{np.interp(50, fb * 100, bb['rnd']):.0f}")
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
