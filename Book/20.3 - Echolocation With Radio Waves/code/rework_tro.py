"""Rework of three figures of Schouten and Steckel, IEEE T-RO 2019, into the book style (2026-11-20).

The figure files of the paper are vector PDFs (data/schouten2019tro_fig*.pdf). Instead of reproducing them as a
whole, we read their content back and replot it:
  - Fig. 3b (measured ERTF of the radar): the filled contour polygons of the four discs, with their fill colors
    mapped back to dBi through the color bar of the paper, redrawn in the book color map without the grid and the
    contour lines.
  - Fig. 8 (layer in control along the path): the marker positions and their colors (one color for each layer), and
    the occupancy map of the paper (raster), redrawn with the book colors.
  - Fig. 9 (odometry, laser ground truth, RadarSLAM): the three paths, redrawn on the same map.
  Figs. 8 and 9 are one 2 x 2 figure since the review of 2026-11-26 (robot()).
Data coordinates are recovered from the tick labels of the paper's axes (a linear fit of label value to position).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as MPath
from matplotlib.patches import Circle, PathPatch


def _bezier(p0, p1, p2, p3, n=8):
    t = np.linspace(0, 1, n)[1:, None]
    P = [np.array([p.x, p.y]) for p in (p0, p1, p2, p3)]
    return (1 - t) ** 3 * P[0] + 3 * (1 - t) ** 2 * t * P[1] + 3 * (1 - t) * t ** 2 * P[2] + t ** 3 * P[3]


def _path(items):
    """Vertices and codes of a pymupdf drawing (subpaths split where the pen jumps)."""
    verts, codes, last = [], [], None
    for it in items:
        kind = it[0]
        if kind == "re":
            r = it[1]
            pts = np.array([[r.x0, r.y0], [r.x1, r.y0], [r.x1, r.y1], [r.x0, r.y1], [r.x0, r.y0]])
            start = pts[0]
            seg = pts[1:]
        else:
            start = np.array([it[1].x, it[1].y])
            seg = np.array([[it[2].x, it[2].y]]) if kind == "l" else _bezier(*it[1:5])
        if last is None or np.hypot(*(start - last)) > 1e-3:
            verts.append(start); codes.append(MPath.MOVETO)
        for p in seg:
            verts.append(p); codes.append(MPath.LINETO)
        last = seg[-1]
    return np.array(verts), codes


def _axis_fit(spans, horizontal):
    """Linear map from page coordinate to data value, from numeric tick labels."""
    pos, val = [], []
    for s in spans:
        try:
            v = float(s["text"].strip())
        except ValueError:
            continue
        b = s["bbox"]
        pos.append((b[0] + b[2]) / 2 if horizontal else (b[1] + b[3]) / 2)
        val.append(v)
    a, b = np.polyfit(pos, val, 1)
    return lambda p: a * np.asarray(p) + b


def _spans(page):
    return [s for b in page.get_text("dict")["blocks"] for l_ in b.get("lines", []) for s in l_["spans"]]


def ertf_radar(src, dst, cmap, ink):
    """Fig. 3b of the paper: the four discs of the measured radar ERTF, redrawn in the book color map."""
    import pymupdf
    doc = pymupdf.open(src)
    page = doc[0]
    # color bar of panel b): a 1 x 64 image from -40 to 0 dBi
    info = [x for x in page.get_image_info(xrefs=True) if x["bbox"][0] > 632][0]
    pix = pymupdf.Pixmap(doc, info["xref"])
    cb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3].reshape(-1, 3) / 255
    cb_val = np.linspace(-40, 0, len(cb))
    if np.mean(cb[0]) > np.mean(cb[-1]):          # the image may run from top (0 dBi) to bottom
        cb_val = cb_val[::-1]
    draws = page.get_drawings()
    discs = []          # each disc from its equator, a horizontal line as wide as the disc
    for d in draws:
        r = d["rect"]
        if d["type"] == "s" and r.x0 > 632 and r.width > 250 and r.height < 1:
            R = r.width / 2
            discs.append(pymupdf.Rect(r.x0, r.y0 - R, r.x1, r.y0 + R))
    discs.sort(key=lambda r: (round(r.y0 / 100), r.x0))
    titles = ["Left, 4.8 GHz", "Right, 4.8 GHz", "Left, 7.2 GHz", "Right, 7.2 GHz"]
    fig, axs = plt.subplots(2, 2, figsize=(4.6, 4.9), gridspec_kw=dict(wspace=0.04, hspace=0.16))
    norm = plt.Normalize(-40, 0)
    for ax, r, ttl in zip(axs.flat, discs, titles):
        cx, cy, R = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, r.width / 2
        for d in draws:
            if d["type"] not in ("f", "fs") or d.get("fill") is None:
                continue
            q = d["rect"]
            if not (r.x0 - 2 <= (q.x0 + q.x1) / 2 <= r.x1 + 2 and r.y0 - 2 <= (q.y0 + q.y1) / 2 <= r.y1 + 2):
                continue
            if q.width > 1.5 * r.width:
                continue
            col = np.array(d["fill"][:3])
            if col.min() > 0.97:          # white: no data (outside the measured elevations)
                continue
            v = cb_val[np.argmin(np.sum((cb - col) ** 2, 1))]
            V, codes = _path(d["items"])
            V = np.c_[(V[:, 0] - cx) / R, -(V[:, 1] - cy) / R]
            ax.add_patch(PathPatch(MPath(V, codes), facecolor=cmap(norm(v)), edgecolor="none", lw=0))
        # Jan, 20.3 v1 "add some gridline": the projection of the paper is not known, so only the lines that hold
        # in any projection centered on the boresight are drawn, 0 deg azimuth and 0 deg elevation
        ax.plot([-1, 1], [0, 0], color="w", lw=0.6, alpha=0.85)
        ax.plot([0, 0], [-1, 1], color="w", lw=0.6, alpha=0.85)
        ax.add_patch(Circle((0, 0), 1, fill=False, ec=ink, lw=0.8))
        ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(ttl, fontsize=10)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([0.25, 0.04, 0.5, 0.025])
    c = fig.colorbar(sm, cax=cax, orientation="horizontal")
    c.set_label("Gain (dBi)", fontsize=9); c.ax.tick_params(labelsize=8)
    from plotstyle import print_lines              # lines as thick as in ertf_bat.pdf next to it (leftovers pass)
    print_lines(fig).savefig(dst)
    plt.close(fig)


def _map(doc, page, fx, fy):
    """The occupancy map of the paper (raster) with its extent in data coordinates of Fig. 8."""
    import pymupdf
    info = page.get_image_info(xrefs=True)[0]
    pix = pymupdf.Pixmap(doc, info["xref"])
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3].mean(-1) / 255
    b = info["bbox"]
    return img, (float(fx(b[0])), float(fx(b[2])), float(fy(b[3])), float(fy(b[1])))


def _behaviors_data(src):
    """Fig. 8 of the paper: the occupancy map and the markers of the layer in control, in (x_w, y_w)."""
    import pymupdf
    doc = pymupdf.open(src)
    page = doc[0]
    sp = _spans(page)
    fx = _axis_fit([s for s in sp if s["bbox"][1] > 205], True)
    fy = _axis_fit([s for s in sp if s["bbox"][2] < 24], False)
    img, ext = _map(doc, page, fx, fy)
    paper = {(0.0, 0.0, 1.0): "SD", (1.0, 0.0, 0.0): "CF", (0.0, 1.0, 0.0): "OA", (0.0, 0.0, 0.17): "CA",
             (1.0, 0.1, 0.73): "CD"}
    pts = {k: [] for k in paper.values()}
    for d in page.get_drawings():
        if d["type"] != "f" or d.get("fill") is None:
            continue
        key = tuple(round(v, 2) for v in d["fill"][:3])
        if key not in paper:
            continue
        r = d["rect"]
        x, y = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        if x > 480 and 130 < y < 198:      # the legend of the paper
            continue
        pts[paper[key]].append((float(fx(x)), float(fy(y))))
    return img, ext, {k: np.array(v) for k, v in pts.items()}


def _slam_data(src):
    """Fig. 9 of the paper: the paths of odometry, laser ground truth and RadarSLAM, each a list of (x_w, y_w)."""
    import pymupdf
    doc = pymupdf.open(src)
    page = doc[0]
    sp = _spans(page)
    fx_up = _axis_fit([s for s in sp if s["bbox"][2] < 41 and s["bbox"][1] > -5], False)   # x_w is vertical
    panels = [(40, 226), (226, 410), (410, 575)]
    fy_p = [_axis_fit([s for s in sp if s["bbox"][1] > 395 and lo <= s["bbox"][0] < hi], True) for lo, hi in panels]
    paths = [[] for _ in panels]
    for d in page.get_drawings():
        col = d.get("color")
        if d["type"] != "s" or col is None or round(col[2], 2) != 0.74:
            continue
        V, codes = _path(d["items"])
        k = int(np.searchsorted([p[1] for p in panels], np.median(V[:, 0])))
        mv = np.where(np.array(codes) == MPath.MOVETO)[0].tolist() + [len(V)]
        for a, b in zip(mv[:-1], mv[1:]):
            paths[k].append(np.c_[fx_up(V[a:b, 1]), fy_p[k](V[a:b, 0])])     # (x_w, y_w)
    return paths


def robot_data(src8, src9):
    """Map, markers and paths of Figs. 8 and 9, read from the paper's figure files."""
    img, ext, pts = _behaviors_data(src8)
    return dict(img=img, ext=ext, pts=pts, paths=_slam_data(src9))


def robot(data, dst, colors, labels, path_colors):
    """Figs. 8 and 9 of the paper as one 2 x 2 figure (Jan, 20.3 v2 review: "rotate the four panels, and make a
    2x2"): the long hallway runs horizontally, x_w to the right and y_w up, and the legend sits below the panels."""
    img, (x0, x1, y0, y1), pts, paths = data["img"], data["ext"], data["pts"], data["paths"]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.3), sharex=True, sharey=True,
                            gridspec_kw=dict(wspace=0.08, hspace=0.32))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.94, bottom=0.25)
    titles = ["a) Layer in Control", "b) Odometry", "c) Ground Truth", "d) RadarSLAM"]
    for k, (ax, ttl) in enumerate(zip(axs.flat, titles)):
        if k in (0, 2):        # the map only under the layers and the ground truth, the other paths are not aligned
            ax.imshow(img, cmap="gray", vmin=0, vmax=1.15, extent=(x0, x1, y0, y1), origin="upper",
                      interpolation="nearest", rasterized=True)
            ax.grid(False)
        else:
            ax.grid(True, color="0.85", lw=0.5)
            ax.set_axisbelow(True)
        if k == 0:
            for key in ("SD", "CF", "OA", "CA", "CD"):
                P = pts[key]
                ax.plot(P[:, 0], P[:, 1], "o", ms=1.6 if key in ("SD", "CF") else 2.4, color=colors[key],
                        mec="none", label=labels[key], rasterized=True)
        else:
            for p in paths[k - 1]:
                ax.plot(p[:, 0], p[:, 1], color=path_colors[k - 1], lw=0.8)
        ax.set_xlim(0, 22.5); ax.set_ylim(0, 9.3); ax.set_aspect("equal")
        ax.set_title(ttl, loc="left")
    for ax in axs[1]:
        ax.set_xlabel("$x_w$ (m)")
    for ax in axs[:, 0]:
        ax.set_ylabel("$y_w$ (m)")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, markerscale=3,
               bbox_to_anchor=(0.5, 0.0))
    fig.savefig(dst)
    plt.close(fig)


if __name__ == "__main__":
    pass
