"""Draw the 30 deg graticule of the book on the three ear-pattern discs of figures/posing_src.png (Jan's review of 6.4).

posing_src.png is the M. microtis posing figure copied unchanged from the Medium post "Seven bat heads"
(images/03_posing.png). It cannot be regenerated here (see README), so the discs are found in the image (the three
large saturated blobs in the lower half) and the white graticule lines are drawn on top, seen from behind the bat,
as everywhere in the book. Writes figures/posing.pdf.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as nd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from laeap import R2, laeap_xy  # noqa: E402


def discs(a):
    """(cx, cy, r) in pixels of the round, saturated blobs in the lower half of the image."""
    sat = a.max(2) - a.min(2)
    m = sat > 0.25
    m[: a.shape[0] // 2] = False
    lab, _ = nd.label(nd.binary_closing(m, iterations=3))
    out = []
    for s in nd.find_objects(lab):
        h, w = s[0].stop - s[0].start, s[1].stop - s[1].start
        if h > 100 and abs(h - w) < 0.05 * h:
            out.append(((s[1].start + s[1].stop) / 2, (s[0].start + s[0].stop) / 2, h / 2))
    return out


def main():
    a = plt.imread(HERE / "figures" / "posing_src.png")[..., :3]
    H, W = a.shape[:2]
    fig = plt.figure(figsize=(W / 300, H / 300), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(a, interpolation="none")
    for cx, cy, r in discs(a):
        s = r / R2

        def line(az, el):
            x, y = laeap_xy(az, el)
            ax.plot(cx + s * x, cy - s * y, color="w", lw=0.6, alpha=0.8)
        for v in (-60, -30, 0, 30, 60):
            line(np.full(91, v), np.linspace(-90, 90, 91))
            line(np.linspace(-90, 90, 91), np.full(91, v))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_axis_off()
    fig.savefig(HERE / "figures" / "posing.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
