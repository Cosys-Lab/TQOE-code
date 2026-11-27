"""Book-style replot of Fig. 9 of Kerstens, Jansen and Steckel, "Radial velocity estimation for multiple objects
using in-air sonar with MIMO virtual arrays", IEEE Access 10, 2022 (CC BY 4.0). Writes figures/k22.pdf.

The positions of the robot and of the six reflectors, and the true radial velocities, are read from the top view of
the paper (Fig. 9a, grid of 1 m). The estimated velocities are the numbers that the paper prints next to every
reflector in its image (Fig. 9b). The paper counts negative radial velocities as approaching. The book counts
approaching as positive (4.2, 4.3), so the signs are flipped below.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401
from frames import scene_axes, triad_top  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"
ROBOT = (1.2, 0.2)
# (x, y) in m, true radial velocity, estimated radial velocity (m/s)
REFL = [((2.0, 2.0), 0.0, -0.05), ((5.0, 0.0), 0.0, 0.15), ((2.0, -2.0), 0.0, 0.10), ((4.0, -2.0), 0.0, 0.0),
        ((4.0, 2.0), 3.6, 3.6), ((4.9, -1.1), -5.0, -5.0)]
# book sign convention: positive when the reflector approaches the sensor
REFL = [(p, -v + 0.0, -e + 0.0) for p, v, e in REFL]


def fmt(v):
    return f"{v:g}".replace("-", "$-$")


def main():
    apply()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw=dict(wspace=0.32, width_ratios=[1.1, 1]))
    ax = axs[0]
    # top view as in the rest of the book (frames.py): x up the page, y to the left, plotted as (y, x)
    rx, ry = ROBOT
    triad_top(ax, y0=ry, x0=rx, L=0.6, lw=1.4)
    ax.text(ry, rx - 0.3, "sensor", ha="center", va="top", fontsize=8, color=INK)
    for (x, y), v, est in REFL:
        moving = v != 0
        ax.plot([ry, y], [rx, x], color=GREY, lw=0.5, ls=":", zorder=1)
        ax.plot(y, x, "o", ms=6, mfc=INK if moving else "w", mec=INK, zorder=3)
        u = np.array([x - rx, y - ry]); u /= np.linalg.norm(u)
        if moving:
            ax.annotate("", (y - 0.25 * v * u[1], x - 0.25 * v * u[0]), (y, x),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0))
        lab = f"{fmt(v)} / {fmt(est)}"
        if v < 0:                                       # its arrow points away from the sensor, up the page: below
            ax.text(y, x - 0.3, lab, fontsize=8, color=INK, ha="center", va="top")
        elif v > 0:                                     # next to the static reflector straight ahead: to the right
            ax.text(y - 0.3, x, lab, fontsize=8, color=INK, ha="left", va="center")
        else:
            ax.text(y, x + 0.3, lab, fontsize=8, color=INK, ha="center", va="bottom")
    scene_axes(ax, fs=9)
    ax.set_xlim(3.4, -3.4); ax.set_ylim(0, 6.2)
    ax.set_title("a) The Scene, True / Estimated (m/s)", loc="left", fontsize=10)

    ax = axs[1]
    lim = (-5, 6)
    ax.plot(lim, lim, color=GREY, lw=0.8, ls="--", label="Perfect estimate")
    for (x, y), v, est in REFL:
        moving = v != 0
        ax.plot(v, est, "o", ms=4.5, mfc=INK if moving else "w", mec=INK)
    ax.plot([], [], "o", ms=4.5, mfc=INK, mec=INK, ls="none", label="Moving reflector")
    ax.plot([], [], "o", ms=4.5, mfc="w", mec=INK, ls="none", label="Static reflector")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("True radial velocity (m/s)"); ax.set_ylabel("Estimated (m/s)")
    ax.set_title("b) Estimated Against True", loc="left", fontsize=10)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3, fontsize=9.5, frameon=False)
    print_lines(fig).savefig(FIG / "k22.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
