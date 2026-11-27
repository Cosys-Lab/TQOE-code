"""Rework panels c) and d) of Fig. 2 of Reijniers, Kerstens and Steckel, IEEE TUFFC 2020 (doi 10.1109/TUFFC.2019.2964991):
the measured-layout eRTIS PSF for two reflector directions, projected onto the plane of the array.

Source: figures/reijniers_psf.pdf (the paper's fig2.pdf, copied from Work/Documents/Papers/2019 - Reijniers - TUFFC).
Only the two projected panels are kept, the paper's panel letters "(c)" and "(d)" are painted out, and the two panels
are re-lettered "a)" and "b)" in the book font. Writes figures/reijniers_projected.pdf. Run by hand (not by
make_figures.py), the output is in git.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import apply  # noqa: E402

SRC = HERE / "figures" / "reijniers_psf.pdf"
OUT = HERE / "figures" / "reijniers_projected.pdf"
DPI = 400


def main():
    apply()
    page = pymupdf.open(SRC)[0]
    pix = page.get_pixmap(dpi=DPI)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    w, h = img.size
    s = DPI / 72.0                                   # pixels per pdf point
    bottom = img.crop((0, int(0.515 * h), w, h))     # panels (c), (d) and the color bar
    bw, bh = bottom.size
    d = ImageDraw.Draw(bottom)
    # paint out the paper's panel letters "(c)" and "(d)" (top left of each panel)
    for x0, x1 in ((0.08, 0.18), (0.52, 0.615)):
        d.rectangle([int(x0 * bw), 0, int(x1 * bw), int(0.19 * bh)], fill="white")
    # paint out the paper's color-bar label "db" (top right), relabeled "dB" below
    d.rectangle([int(0.90 * bw), 0, bw, int(0.155 * bh)], fill="white")
    arr = np.asarray(bottom)
    fig, ax = plt.subplots(figsize=(4.6, 4.6 * arr.shape[0] / arr.shape[1]))
    ax.imshow(arr); ax.axis("off")
    for x, lab in ((0.02, "a)"), (0.49, "b)")):
        ax.text(x, 0.99, lab, transform=ax.transAxes, fontsize=10, va="top", ha="left")
    ax.text(0.935, 0.885, "dB", transform=ax.transAxes, fontsize=8, va="center", ha="center")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(OUT, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
