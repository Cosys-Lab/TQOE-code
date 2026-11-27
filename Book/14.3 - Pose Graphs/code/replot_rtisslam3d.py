"""Replot the RTISSLAM-3D forest trajectory figure in the book style (consolidation pass, 2026-11-20).

The data of the paper figure (`slam3d.npz` on the Linux work machine) is not in the Dropbox, but the paper figure is a
vector PDF. `data/rtisslam3d_trajectory_paper.pdf` is a copy of `2026 - RTISSLAM 3D/paper/figures/trajectory.pdf`
(git 4d5c96f, Fig. 6 of the RTISSLAM-3D paper). This script reads the polylines of that PDF back into data
coordinates (the top view through its 10 m scale bar, the error panels through their tick marks), and draws the parts
that the chapter needs in the book colors: the top view, the horizontal error and the height error. The height along
the drive (panel b of the paper) is left out.

Output: figures/rtisslam3d_trajectory.pdf
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import GREY, MAGENTA, apply, print_lines  # noqa: E402

INK = "#252D32"
SRC = HERE / "data" / "rtisslam3d_trajectory_paper.pdf"
OUT = HERE / "figures" / "rtisslam3d_trajectory.pdf"

# colors of the paper figure (rounded RGB)
C_REF, C_SLAM, C_ODO, C_LOOP = (0.1, 0.1, 0.1), (0.16, 0.47, 0.84), (0.92, 0.41, 0.2), (0.69, 0.0, 0.57)


def polylines(page):
    """All stroked paths of the page as (color, width, rect, points in PDF points, y downwards)."""
    out = []
    for d in page.get_drawings():
        col = tuple(round(c, 2) for c in (d["color"] or ()))
        pts = []
        for it in d["items"]:
            if it[0] == "l":
                if not pts:
                    pts.append((it[1].x, it[1].y))
                pts.append((it[2].x, it[2].y))
        out.append((col, d.get("width") or 0, d["rect"], np.array(pts), d))
    return out


def main():
    apply()
    page = pymupdf.open(SRC)[0]
    P = polylines(page)

    # panel a) of the paper: x < 192 pt, scale bar 134.6 to 170.0 pt = 10 m
    m_per_pt = 10.0 / (170.0 - 134.6)
    top = {}
    for col, w, r, pts, _ in P:
        if r.x1 < 192 and len(pts) > 100:
            top[col] = pts
    loops = np.array([[(d["rect"].x0 + d["rect"].x1) / 2, (d["rect"].y0 + d["rect"].y1) / 2]
                      for col, w, r, pts, d in P if col == C_LOOP and r.x1 < 192 and not (r.x1 < 20 and r.y0 > 170)])
    x0, y0 = top[C_REF][0]

    def to_m(p):
        return np.c_[(p[:, 0] - x0) * m_per_pt, -(p[:, 1] - y0) * m_per_pt]

    # panels c) and d) of the paper: x 273.2 pt = 0 m, 42.5 pt = 100 m, log y from 0.01 to 10 m
    def err_panel(ybot, ytop):
        res = {}
        for col, w, r, pts, _ in P:
            if r.x0 > 270 and r.y0 > ytop - 2 and r.y1 < ybot + 30 and len(pts) > 100:
                s = (pts[:, 0] - 273.2) / 42.5 * 100
                e = 10 ** (-2 + (ybot - pts[:, 1]) / (ybot - ytop) * 3)
                res[col] = (s, e)
        return res

    horiz = err_panel(132.9, 86.7)
    height = err_panel(193.2, 147.1)

    fig = plt.figure(figsize=(7.2, 3.3))
    a0 = fig.add_axes([0.0, 0.10, 0.40, 0.80])
    for col, c, lw, z in ((C_ODO, GREY, 1.0, 2), (C_REF, INK, 1.6, 3), (C_SLAM, MAGENTA, 1.0, 4)):
        q = to_m(top[col])
        a0.plot(q[:, 0], q[:, 1], color=c, lw=lw, zorder=z)
    ql = to_m(loops)
    a0.plot(ql[:, 0], ql[:, 1], "o", ms=2.0, mfc="none", mec=INK, mew=0.4, zorder=5)   # print_lines scales them
    a0.plot(0, 0, "o", ms=3.5, color=INK, zorder=6)
    a0.annotate("start", (0, 0), xytext=(5, -5), textcoords="offset points", ha="left", va="top", fontsize=8)
    a0.set_aspect("equal")
    a0.set_xlabel(r"$x_w$ (m)", fontsize=9)
    a0.set_ylabel(r"$y_w$ (m)", fontsize=9)
    a0.tick_params(labelsize=8)
    a0.set_title("a) Trajectories, Top View", loc="left", fontsize=9)

    axs = [fig.add_axes([0.53, 0.58, 0.46, 0.32]), fig.add_axes([0.53, 0.14, 0.46, 0.32])]
    for ax, data, t in ((axs[0], horiz, "b) Horizontal Error"), (axs[1], height, "c) Height Error")):
        for col, c in ((C_ODO, GREY), (C_SLAM, MAGENTA)):
            s, e = data[col]
            ax.plot(s, e, color=c, lw=0.9)
        s, e = data[C_SLAM]
        rms = float(np.sqrt(np.mean(e ** 2)))
        ax.axhline(rms, color=MAGENTA, lw=0.8, ls=(0, (3, 2)))
        ax.set_yscale("log")
        ax.set_ylim(0.01, 10)
        ax.set_yticks([0.01, 0.1, 1, 10])   # plain numbers instead of small superscripts
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(0, s.max())
        ax.set_ylabel("Error (m)", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_title(t, loc="left", fontsize=9)
    axs[0].set_xticklabels([])
    axs[1].set_xlabel("Distance driven (m)", fontsize=9)
    hs = [Line2D([], [], color=INK, lw=1.6, label="3D lidar reference"),
          Line2D([], [], color=MAGENTA, lw=1.2, label="RTISSLAM-3D"),
          Line2D([], [], color=GREY, lw=1.2, label="3D acoustic odometry, no loop closures"),
          Line2D([], [], color=MAGENTA, lw=0.8, ls=(0, (3, 2)), label="rms error of RTISSLAM-3D"),
          Line2D([], [], ls="none", marker="o", ms=2.8, mfc="none", mec=INK, mew=0.5, label="query keyframe of a loop closure")]

    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=9.5, frameon=False)
    print_lines(fig).savefig(OUT)
    print("loop closures", len(loops), "rms horiz", np.sqrt(np.mean(horiz[C_SLAM][1] ** 2)),
          "rms height", np.sqrt(np.mean(height[C_SLAM][1] ** 2)))


if __name__ == "__main__":
    main()
