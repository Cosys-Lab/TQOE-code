"""Remake of the M. microtis posing figure in the book style (Jan, 6.4 v3 review: "remake, so all text is also
vectorized, and fits in the colorstyle"). Writes figures/posing.pdf.

The source is figures/posing_src.png, the figure of the Medium post "Seven bat heads" (images/03_posing.png), made by
that post's make_images.py from the ERTF work directory on VM20 (rig/sweep_mmicr.npz, a BEM sweep of the deformed
pinnae), which is not on this PC. The data are therefore recovered from the image itself:
  - the three ear patterns: each disc pixel is mapped back to dB through the parula color map of the post (-30 to
    0 dB, the range of its color bar). Pixels that are not on the color map (the thin graticule and the white dashed
    contours drawn on top) are filled from their nearest valid neighbor, and the result is resampled onto the LAEAP
    grid of common/laeap.py and drawn with its disk(), graticule, L and R, as every disc of the book.
  - the three head renders: cropped from the image without the text of the post.
All text (panel titles, L and R, color bar) is set by matplotlib in the book style, as vector text.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.ndimage as nd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from laeap import R2, disk, laeap_grid  # noqa: E402
from plotstyle import CMAP, apply  # noqa: E402
from posing_grid import discs  # noqa: E402

VMIN, VMAX = -30.0, 0.0
TITLES = [r"a) Forward by 20$^\circ$", "b) At Rest", r"c) Back by 25$^\circ$"]


def recover(a, cx, cy, r, n=241):
    """dB image of one disc on the LAEAP grid, from the parula colors of the post."""
    pal = CMAP(np.linspace(0, 1, 256))[:, :3]
    d, idx = cKDTree(pal).query(a.reshape(-1, 3))
    val = (VMIN + (VMAX - VMIN) * idx / 255.0).reshape(a.shape[:2])
    bad = (d > 0.035).reshape(a.shape[:2])                    # grid lines, contours, rim, background
    near = nd.distance_transform_edt(bad, return_distances=False, return_indices=True)
    val = val[tuple(near)]
    val = nd.median_filter(val, size=5)
    X, Y, _, inside = laeap_grid(n)
    s = (r - 3) / R2                                          # just inside the drawn rim
    img = nd.map_coordinates(val, [cy - s * Y, cx + s * X], order=1, mode="nearest")
    return X, Y, np.where(inside, img, np.nan)


def main():
    apply()
    a = plt.imread(HERE / "figures" / "posing_src.png")[..., :3]
    dd = sorted(discs(a))
    assert len(dd) == 3, dd
    fig = plt.figure(figsize=(6.4, 4.2))
    w, gap = 0.29, 0.01
    for c, ((cx, cy, r), title) in enumerate(zip(dd, TITLES)):
        x0 = 0.005 + c * (w + gap)
        head = a[140:770, int(cx - 350):int(cx + 350)]
        ax = fig.add_axes([x0, 0.47, w, 0.45])
        ax.imshow(head, interpolation="lanczos")
        ax.set_axis_off()
        ax.set_title(title, loc="left")
        bx = fig.add_axes([x0 + 0.015, 0.02, w - 0.03, 0.44])
        X, Y, img = recover(a, cx, cy, r)
        im = disk(bx, X, Y, img, vmin=VMIN, vmax=VMAX, cmap=CMAP)
    cax = fig.add_axes([0.905, 0.06, 0.02, 0.36])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("dB")
    fig.savefig(HERE / "figures" / "posing.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
