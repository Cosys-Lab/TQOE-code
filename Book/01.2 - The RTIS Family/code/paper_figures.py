"""Book-style rework of Fig. 6 of Laurijssen et al., "HiRIS: an airborne sonar sensor with a 1024 channel microphone
array for in-air acoustic imaging", IEEE Access, 2024 (CC BY 4.0). Writes figures/hiris_measured.pdf.

Only panels a (broadband delay-and-sum, log scale), c (MVDR, log scale) and g (B-mode image of an office) are kept.
`extract()` takes the embedded raster images of those panels straight out of the paper's PDF (page 9, without the
paper's panel letters, titles or color bars) and stores them in `data/`:
  - `hiris_psf_das.png`, `hiris_psf_mvdr.png`: the two hemisphere maps, already in the parula color map, -70 to 0 dB,
  - `hiris_bmode.npz`: the B-mode image, mapped back to dB through the paper's own color bar (also embedded, 0 dB at
    the top to -33.8 dB at the bottom, from its tick marks) and redrawn here in parula.
The axes of the B-mode image (cross range and range, +-12.47 m and 0 to 12.47 m) come from the tick marks of the paper.
The paper's PDF lives in `<ProjectsAgents>/2026 - All My Papers/papers/` (read only).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import CMAP, apply  # noqa: E402

FIG = HERE / "figures"
DATA = HERE / "data"
PAPER = (HERE.parents[2] / "2026 - All My Papers" / "papers" /
         "2024 - Laurijssen - HiRIS - an airborne sonar sensor with a 1024 channel microphone array for in-air "
         "acoustic imaging.pdf")
XREF = dict(das=150, mvdr=152, bartlett=154, bmode=138, bmode_bar=140)   # embedded images on page 9
EXT = 12.47                                                               # half width and depth of the B-mode (m)
BAR_MIN = -33.8                                                           # dB at the bottom of its color bar


def pixmap(doc, xref):
    import pymupdf
    pix = pymupdf.Pixmap(doc, xref)
    if pix.n - pix.alpha > 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3]


def extract(names=("das", "mvdr")):
    import pymupdf
    from PIL import Image
    doc = pymupdf.open(PAPER)
    DATA.mkdir(exist_ok=True)
    for k in names:
        Image.fromarray(pixmap(doc, XREF[k])).save(DATA / f"hiris_psf_{k}.png")
    if not (DATA / "hiris_bmode.npz").exists():
        from scipy.spatial import cKDTree
        img = pixmap(doc, XREF["bmode"]).astype(float)[::2, ::2]
        bar = pixmap(doc, XREF["bmode_bar"]).astype(float).mean(1)          # top (0 dB) to bottom
        vals = np.linspace(0, BAR_MIN, len(bar))
        _, k = cKDTree(bar).query(img.reshape(-1, 3))                        # nearest color of the bar
        np.savez_compressed(DATA / "hiris_bmode.npz", db=vals[k].reshape(img.shape[:2]).astype(np.float32))


def disc(ax, name, title):
    from PIL import Image
    img = np.asarray(Image.open(DATA / f"hiris_psf_{name}.png")).copy()
    n = img.shape[0]
    yy, xx = np.mgrid[:n, :n] - (n - 1) / 2
    img[np.hypot(xx, yy) > n / 2 - 0.5] = 255                       # white outside the hemisphere
    ax.imshow(img, interpolation="lanczos", extent=[-1, 1, -1, 1])
    t = np.linspace(0, 2 * np.pi, 361)
    ax.plot(np.cos(t), np.sin(t), color="#252D32", lw=0.6)
    ax.set_xlim(-1.02, 1.02); ax.set_ylim(-1.02, 1.02)
    ax.set_title(title, loc="left", fontsize=10)
    ax.axis("off")


def main():
    apply()
    if not ((DATA / "hiris_psf_mvdr.png").exists() and (DATA / "hiris_bmode.npz").exists()):
        extract()
    fig = plt.figure(figsize=(7.2, 2.55))
    disc(fig.add_axes([0.0, 0.08, 0.2, 0.8]), "das", "a) Delay-and-Sum")
    disc(fig.add_axes([0.215, 0.08, 0.2, 0.8]), "mvdr", "b) MVDR")
    cax = fig.add_axes([0.43, 0.14, 0.012, 0.66])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(-70, 0)), cax=cax, ticks=[-70, -35, 0])
    cb.ax.tick_params(labelsize=8); cb.ax.set_title("dB", fontsize=8)

    ax = fig.add_axes([0.56, 0.17, 0.36, 0.71])
    db = np.load(DATA / "hiris_bmode.npz")["db"]
    db = db[:db.shape[0] // 2 * 2, :db.shape[1] // 2 * 2]
    db = db.reshape(db.shape[0] // 2, 2, db.shape[1] // 2, 2).max((1, 3))  # max over 2 x 2, keeps thin echoes
    ny, nx = db.shape
    X, Y = np.meshgrid(np.linspace(-EXT, EXT, nx), np.linspace(EXT, 0, ny))
    db = np.where(np.hypot(X, Y) <= EXT, db, np.nan)
    im = ax.imshow(db, cmap=CMAP, vmin=-30, vmax=0, extent=[-EXT, EXT, 0, EXT], interpolation="nearest",
                   rasterized=True)
    ax.grid(False)
    ax.set_xticks([-10, -5, 0, 5, 10]); ax.set_yticks([0, 4, 8, 12])
    ax.set_xlabel(r"Cross range $y$ (m)"); ax.set_ylabel(r"Range $x$ (m)")
    ax.set_title("c) An Office, Measured", loc="left", fontsize=10)
    cax = fig.add_axes([0.935, 0.17, 0.012, 0.71])
    cb = fig.colorbar(im, cax=cax, ticks=[-30, -15, 0])
    cb.ax.tick_params(labelsize=8); cb.ax.set_title("dB", fontsize=8)
    fig.savefig(FIG / "hiris_measured.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
