"""Figure real_hall.pdf of book note 14.4: the real recording of BatSLAM 2.0 in a university hall (Fig. 10 of the paper).

Source (read only, copied): `Work/ProjectsAgents/2026-batslam2-release/paper/figures/real_world.pdf` (git 2eb7769),
copied as data/batslam2_real_world.pdf. The paper source has no data files of the recording (the datasets are not in
the repository), but the figure PDF is made of vector paths and a few rasters:
  - the trajectory (1673 colored segments), the direction arrows, the places A, B, C with their heading arrows and the
    start dot are vector paths, they are copied as paths and recolored with the book colormap by the time they encode,
  - the occupancy grid (699 x 262 px), the three camera images and the three binaural cochleograms (256 x 144 px) are
    embedded rasters of the paper, they are extracted at their own resolution. The cochleograms are converted back to
    levels in dB with the paper's colorbar (nearest color) and replotted with the book colormap,
  - all text and axes are redrawn here as vector text.
Run with a Python that has pymupdf and matplotlib. Writes figures/real_hall.pdf.
"""
import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, PathPatch, Polygon
from matplotlib.path import Path as MPath
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

SRC = HERE / "data" / "batslam2_real_world.pdf"
FIG = HERE / "figures"
INK = "#252D32"
RED = "#e34948"
GREEN = "#008300"


def raster(doc, xref):
    pix = pymupdf.Pixmap(doc, xref)
    if pix.n - pix.alpha >= 4:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    return np.asarray(Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB"))


def lookup(colors, strip, values):
    """Value of each color (n x 3, 0..255) as the value of the nearest color of a colorbar strip (m x 3)."""
    d = ((colors[:, None, :].astype(float) - strip[None, :, :]) ** 2).sum(-1)
    return values[d.argmin(1)], d.min(1)


def fit(pairs):
    """Linear map from pdf points to data values from (point, value) pairs."""
    p, v = np.array(pairs).T
    a, b = np.polyfit(p, v, 1)
    return lambda q: a * np.asarray(q) + b


def path_of(item_list):
    """A matplotlib path from pymupdf drawing items (points already mapped to data coordinates)."""
    verts, codes = [], []
    for it in item_list:
        if it[0] == "l":
            if not verts:
                verts, codes = [it[1], it[2]], [MPath.MOVETO, MPath.LINETO]
            else:
                verts += [it[2]]
                codes += [MPath.LINETO]
        elif it[0] == "c":
            if not verts:
                verts, codes = [it[1]], [MPath.MOVETO]
            verts += [it[2], it[3], it[4]]
            codes += [MPath.CURVE4] * 3
    return MPath(verts, codes)


def main():
    apply()
    doc = pymupdf.open(SRC)
    page = doc[0]
    imgs = {i["xref"]: i for i in page.get_image_info(xrefs=True)}
    words = page.get_text("words")
    # ---------------------------------------------------------------- axes of panel a: points -> meters
    ticks_x = sorted(w for w in words if 139 < w[1] < 150 and w[4] in ("−10", "−5", "0", "5", "10"))
    ticks_y = sorted(w for w in words if w[0] < 52 and 30 < w[1] < 130 and w[4] in ("0", "2", "4"))
    to_x = fit([((w[0] + w[2]) / 2, float(w[4].replace("−", "-"))) for w in ticks_x])
    to_y = fit([((w[1] + w[3]) / 2, float(w[4])) for w in ticks_y] + [(124.02, -2.0)])
    ibox = imgs[13]["bbox"]
    ext = (to_x(ibox[0]), to_x(ibox[2]), to_y(ibox[3]), to_y(ibox[1]))
    grid = raster(doc, 13)
    # time colorbar
    tw = [w for w in words if w[0] > 410 and 20 < w[1] < 140 and w[4] in ("0", "25", "50", "75", "100", "125", "150")]
    to_t = fit([((w[1] + w[3]) / 2, float(w[4])) for w in tw])
    cb = imgs[14]["bbox"]
    t_top, t_bot = float(to_t(cb[1])), float(to_t(cb[3]))
    strip = raster(doc, 14)[:, 8, :].astype(float)
    strip_t = np.linspace(t_top, t_bot, len(strip))

    # ---------------------------------------------------------------- vector paths of panel a
    segs, cols, heads, red_paths, red_heads, dots = [], [], [], [], [], []
    inside = pymupdf.Rect(58, 13, 394, 140)
    P = lambda p: (float(to_x(p.x)), float(to_y(p.y)))  # noqa: E731
    for d in page.get_drawings():
        if not inside.contains(d["rect"]):
            continue
        its = d["items"]
        fill, col = d.get("fill"), d.get("color")
        if d["type"] == "s" and len(its) == 1 and its[0][0] == "l" and d["width"] == 1.0 and fill is None:
            segs.append([P(its[0][1]), P(its[0][2])])
            cols.append([round(c * 255) for c in col])
        elif d["type"] == "fs" and len(its) == 3 and fill[0] < 0.1:                  # dark direction arrowheads
            heads.append([P(its[0][1]), P(its[1][1]), P(its[2][1])])
        elif d["type"] == "fs" and fill[0] > 0.8 and len(its) == 3:                  # red arrowheads
            red_heads.append([P(its[0][1]), P(its[1][1]), P(its[2][1])])
        elif d["type"] == "s" and fill is None and col[0] > 0.8 and its[0][0] == "c":  # red shafts
            red_paths.append(path_of([(k[0],) + tuple(P(q) for q in k[1:]) for k in its]))
        elif d["type"] == "fs" and its[0][0] == "c":                                 # round dots
            r = d["rect"]
            dots.append((P(pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)), "g" if fill[0] < 0.1 else "r"))
    tvals, _ = lookup(np.array(cols), strip, strip_t)
    labels = {}
    for w in words:
        if inside.contains(pymupdf.Rect(w[:4])) and w[4] in ("A", "B", "C", "Start", "End"):
            labels[w[4]] = P(pymupdf.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))

    # ---------------------------------------------------------------- the figure
    fig = plt.figure(figsize=(7.2, 6.2))
    gs = fig.add_gridspec(3, 4, width_ratios=[1, 1, 1, 0.045], height_ratios=[1.45, 0.5, 0.95],
                          hspace=0.45, wspace=0.12, left=0.07, right=0.93, top=0.96, bottom=0.07)

    ax = fig.add_subplot(gs[0, :3])
    ax.grid(False)
    ax.imshow(grid, extent=ext, aspect="equal", interpolation="nearest", zorder=0)
    lc = LineCollection(segs, array=tvals, cmap=CMAP, linewidths=1.6, capstyle="round", zorder=2)
    lc.set_clim(0, t_top)
    ax.add_collection(lc)
    for h in heads:
        ax.add_patch(Polygon(h, closed=True, fc=INK, ec=INK, lw=0.4, zorder=3))
    for p in red_paths:
        ax.add_patch(PathPatch(p, fc="none", ec=RED, lw=1.5, zorder=4))
    for h in red_heads:
        ax.add_patch(Polygon(h, closed=True, fc=RED, ec=RED, lw=0.4, zorder=4))
    for (cx, cy), kind in dots:
        ax.add_patch(Circle((cx, cy), 0.23 if kind == "g" else 0.17, fc=GREEN if kind == "g" else RED, ec="none",
                            zorder=5))
    for k in "ABC":
        ax.text(*labels[k], rf"$\mathbf{{{k}}}$", color=RED, fontsize=12, ha="center", va="center", zorder=6)
    sx = (labels["Start"][0] + labels["End"][0]) / 2
    ax.text(sx, labels["Start"][1], "Start / End", color=INK, fontsize=9, ha="center", va="center", zorder=6)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xlabel(r"$x$ (m)")
    ax.set_ylabel(r"$y$ (m)")
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.set_title("a) Occupancy Grid and Lidar Trajectory", loc="left")
    cax = fig.add_subplot(gs[0, 3])
    cbar = fig.colorbar(lc, cax=cax)
    cbar.set_label("Time (s)")
    cbar.set_ticks([0, 25, 50, 75, 100, 125, 150])
    cax.grid(False)

    # ---------------------------------------------------------------- b) camera images, c) binaural cochleograms
    cam_x = sorted((imgs[x]["bbox"][0], x) for x in (15, 17, 19))
    coc_x = sorted((imgs[x]["bbox"][0], x) for x in (16, 18, 20))
    place = [("A", "50 s", "357"), ("B", "73 s", "517"), ("C", "114 s", "810")]
    lw = np.array([w for w in words if w[1] > 340 and w[4] in "12345" and len(w[4]) == 1])
    lvl_strip = raster(doc, 21)[:, 1, :].astype(float)
    lvl_vals = np.linspace(0, -40, len(lvl_strip))
    for i, ((_, xc), (_, xk)) in enumerate(zip(cam_x, coc_x)):
        a = fig.add_subplot(gs[1, i])
        a.grid(False)
        a.imshow(raster(doc, xc), aspect="equal", interpolation="bilinear")
        a.set_anchor("N")
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(True)
            s.set_color(GREY)
        pre = "b) " if i == 0 else ""
        a.set_title(f"{pre}{place[i][0]}, {place[i][1]}", loc="left")

        c = fig.add_subplot(gs[2, i])
        c.grid(False)
        im = raster(doc, xk)
        h, w = im.shape[:2]
        flat = im.reshape(-1, 3)
        lev, dist = lookup(flat, lvl_strip, lvl_vals)
        lev = np.where(dist > 900, np.nan, lev).reshape(h, w)
        bb = imgs[xk]["bbox"]
        mine = [(wd[0] + wd[2]) / 2 for wd in words if wd[1] > 340 and wd[4] in "12345" and bb[0] - 5 < wd[0] < bb[2] + 5
                and len(wd[4]) == 1]
        to_r = fit(list(zip(sorted(mine), [1, 2, 3, 4, 5])))
        r0, r1 = float(to_r(bb[0])), float(to_r(bb[2]))
        c.imshow(lev, cmap=CMAP, vmin=-40, vmax=0, extent=(r0, r1, h, 0), aspect="auto", interpolation="nearest")
        c.axhline(h / 2 + 0.5, color="white", lw=2.0)
        c.set_xticks([1, 2, 3, 4, 5])
        c.set_xlim(r0, r1)
        c.set_xlabel("Range (m)")
        if i == 0:
            c.set_yticks([h * 0.25, h * 0.75])
            c.set_yticklabels(["Left", "Right"])
        else:
            c.set_yticks([])
        pre = "c) " if i == 0 else ""
        c.set_title(f"{pre}{place[i][0]}, Ping {place[i][2]}", loc="left")
        if i == 2:
            last = c
    cax2 = fig.add_subplot(gs[2, 3])
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(-40, 0))
    cb2 = fig.colorbar(sm, cax=cax2)
    cb2.set_label("Level (dB)")
    cb2.set_ticks([-40, -30, -20, -10, 0])
    cax2.grid(False)
    FIG.mkdir(exist_ok=True)
    print_lines(fig).savefig(FIG / "real_hall.pdf")


if __name__ == "__main__":
    main()
