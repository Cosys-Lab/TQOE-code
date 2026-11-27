"""Dense, sparse regular and sparse random array over the same extent, in the format of Steckel et al. 2013 (Jan's
review of 6.3 v2): per array its layout, the PSF at three single frequencies and the flat-band energy over 20 to 80 kHz.

Writes figures/arrays.pdf and returns the peak sidelobe levels for numbers.tex.
"""
import numpy as np
import matplotlib.pyplot as plt

import make_figures as mf
from make_figures import C, INK, ertis, laeap_grid, pattern2, unit, disc
from grating import psl_sector

FREQS_SHOW = (30e3, 50e3, 80e3)
FREQS_BAND = np.arange(20e3, 80.1e3, 2e3)


def grid(nx, nz, wx, wz):
    """Regular nx x nz grid over an extent of wx by wz (m), centered."""
    y = np.linspace(-wx / 2, wx / 2, nx)
    z = np.linspace(-wz / 2, wz / 2, nz)
    gy, gz = np.meshgrid(y, z)
    return np.stack([gy.ravel(), gz.ravel()], 1)


def arrays():
    er = ertis()
    wx, wz = np.ptp(er[:, 0]), np.ptp(er[:, 1])
    lam = C / 80e3
    nx, nz = int(np.floor(wx / (lam / 2))) + 1, int(np.floor(wz / (lam / 2))) + 1
    return [("dense regular", grid(nx, nz, wx, wz)), ("sparse regular", grid(8, 4, wx, wz)),
            ("sparse random", er)], (wx, wz)


def main():
    arrs, (wx, wz) = arrays()
    X, Y, u, inside = laeap_grid(161)
    uu = u[inside]
    u0 = unit(0.0, 0.0)

    def pat(pos, freqs):
        P = np.full(inside.shape, np.nan)
        P[inside] = pattern2(pos, uu, u0, freqs)
        return P

    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(3, 6, width_ratios=[1.05, 1, 1, 1, 1, 0.06], wspace=0.08, hspace=0.12)
    out = {}
    for r, (name, pos) in enumerate(arrs):
        ax = fig.add_subplot(gs[r, 0])
        ax.plot(-pos[:, 0] * 1e3, pos[:, 1] * 1e3, "o", color=INK, ms=1.2 if len(pos) > 100 else 2.5)
        ax.set_xlim(-40, 40); ax.set_ylim(-40, 40); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#bbbbbb"); sp.set_linewidth(0.6)
        ax.set_ylabel(f"{'abc'[r]}) {name}\n$N = {len(pos)}$", fontsize=8)   # two lines: one line ran into the next row
        if r == 0:
            ax.set_title("Layout", fontsize=9, loc="left")
        psl = {}
        for c, f in enumerate(FREQS_SHOW):
            ax = fig.add_subplot(gs[r, 1 + c])
            P = pat(pos, (f,))
            disc(ax, X, Y, 10 * np.log10(np.maximum(P, 1e-6)), (0, 0), f"{f / 1e3:.0f} kHz" if r == 0 else "")
            psl[f] = psl_sector(P, u)
        ax = fig.add_subplot(gs[r, 4])
        P = pat(pos, FREQS_BAND)
        im = disc(ax, X, Y, 10 * np.log10(np.maximum(P, 1e-6)), (0, 0), "20 to 80 kHz" if r == 0 else "")
        psl["band"] = psl_sector(P, u)
        out[name] = (len(pos), psl)
    cax = fig.add_subplot(gs[:, 5])
    # the color bar spans the three rows of discs (Jan, 2026-11-24: color bars as tall as their panels)
    cb = fig.colorbar(im, cax=cax)
    cb.ax.set_title("dB", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(mf.FIG / "arrays.pdf")
    plt.close(fig)
    return out, (wx, wz)


if __name__ == "__main__":
    mf.apply()
    print(main())
