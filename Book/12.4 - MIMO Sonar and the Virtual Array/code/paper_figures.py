"""Book-style replot of the emitter layout of Kerstens, Laurijssen and Steckel, "An optimized planar MIMO array
approach to in-air synthetic aperture sonar", IEEE Sensors Letters 3(11), 2019, Fig. 2 (the table of the eight
positions found by the genetic algorithm, in mm, and the drawing of the transducers in squares of 28.7 mm).
Writes figures/mimo2019_layout.pdf from the numbers of that table.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from frames import layout_axes  # noqa: E402
from plotstyle import GREY, apply  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"
POS = [(67, 43), (60, -31), (36, 12), (3, -34), (-47, -50), (-18, 32), (-51, 38), (-51, -9)]   # mm, paper's table
SQ = 28.7                                                                                         # mm


def main():
    apply()
    fig, ax = plt.subplots(figsize=(1.95, 1.62))
    for k, (x, y) in enumerate(POS, 1):
        x = -x
        ax.add_patch(Rectangle((x - SQ / 2, y - SQ / 2), SQ, SQ, fill=False, ec=GREY, lw=0.8))
        ax.add_patch(Circle((x, y), 12.5, fill=False, ec=INK, lw=0.8))
        ax.text(x, y, str(k), ha="center", va="center", fontsize=7.5, color=INK)
    ax.plot(0, 0, "o", color=INK, ms=2.5)
    # drawn from behind the sensor like every layout of the book, on an inverted horizontal axis (p_y to the left).
    # Jan, 12.4 v2 review: "flip the drawing", so p_y = -x of the table and p_z = its y (the drawing of the paper
    # mirrored left-right with respect to the first version of the Fable review)
    layout_axes(ax, fs=7.5)
    ax.set_xlim(75, -90); ax.set_ylim(-70, 65)
    ax.set_xticks([50, 0, -50]); ax.set_yticks([-50, 0, 50])
    ax.tick_params(labelsize=7)
    fig.savefig(FIG / "mimo2019_layout.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
