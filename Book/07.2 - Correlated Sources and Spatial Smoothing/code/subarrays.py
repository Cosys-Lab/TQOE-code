"""Four shifted windows on a regular 8 x 8 array and on the real eRTIS layout, and their contents stacked: the
requirement of spatial smoothing. Moved here from chapter 7.1 (its code/make_figures.py, fig_subarrays) in Jan's
review round 7.2 v3, when the spatial smoothing sections moved from 7.1 to 7.2. Writes figures/subarrays.pdf."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, GREY, MAGENTA, TEAL, print_lines  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"


def main():
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"]
    er = m - m.mean(0)                                                       # mm
    d = 6.0
    g = (np.arange(8) - 3.5) * d
    ura = np.array([(a, b) for a in g for b in g])
    cols = [MAGENTA, TEAL, GREY, AMBER]
    # Panels placed by hand at one common scale (inches per mm), top-aligned in each row, so that the titles of a
    # row sit level and no empty band is left around the equal-aspect panels.
    sc, left, gap, top, vgap = 0.0487, 0.6, 0.8, 0.35, 0.9
    wa, wb, ha, hb = 72 * sc, 46 * sc, 46 * sc, 30 * sc
    W, H = 7.2, top + 2 * ha + vgap + 0.55
    fig = plt.figure(figsize=(W, H))
    axs = np.empty((2, 2), dtype=object)
    for row in range(2):
        y1 = H - top - row * (ha + vgap)                                 # top edge of the row
        axs[row, 0] = fig.add_axes([left / W, (y1 - ha) / H, wa / W, ha / H])
        axs[row, 1] = fig.add_axes([(left + wa + gap) / W, (y1 - hb) / H, wb / W, hb / H])
    counts = []
    cases = [(ura, 4.5 * d, 4.5 * d, [(-1.5 * d, -1.5 * d), (1.5 * d, -1.5 * d), (-1.5 * d, 1.5 * d),
                                     (1.5 * d, 1.5 * d)], r"Regular 8 $\times$ 8 Array"),
             (er, 40.0, 24.0, [(-13, -7), (13, -7), (-13, 7), (13, 7)], "eRTIS Layout, 32 Microphones")]
    for row, (pts, w, h, shifts, name) in enumerate(cases):
        ax, st = axs[row, 0], axs[row, 1]
        ax.plot(pts[:, 0], pts[:, 1], "o", color=INK, ms=3.2)
        cnt = []
        for k, ((cx, cy), c) in enumerate(zip(shifts, cols)):
            ax.add_patch(plt.Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False, ec=c, lw=1.5))
            inside = (np.abs(pts[:, 0] - cx) <= w / 2 + 1e-9) & (np.abs(pts[:, 1] - cy) <= h / 2 + 1e-9)
            cnt.append(int(inside.sum()))
            q = pts[inside] - np.array([cx, cy])
            st.plot(q[:, 0], q[:, 1], "o", ms=6.4 - 1.3 * k, mfc="none", mec=c, mew=1.2)   # print_lines
        counts.append(cnt)
        st.add_patch(plt.Rectangle((-w / 2, -h / 2), w, h, fill=False, ec=INK, lw=0.6, ls="--"))
        st.set_xlim(23, -23); st.set_ylim(-15, 15)            # the same limits in both rows: equal panel sizes
        ax.set_xlim(36, -36); ax.set_ylim(-23, 23)            # seen from behind the sensor: y to the left
        for a in (ax, st):
            a.set_aspect("equal"); a.set_xlabel("$p_y(i)$ (mm)")
        ax.set_ylabel("$p_z(i)$ (mm)")
        ax.set_title(f"{'ac'[row]}) {name}, Four Windows", loc="left", fontsize=10)
        st.set_title(f"{'bd'[row]}) Stacked, " + ", ".join(str(c) for c in cnt) + " Microphones", loc="left", fontsize=10)
    print_lines(fig).savefig(FIG / "subarrays.pdf"); plt.close(fig)
    return counts


def numbers(counts, c=343.0, f_hi=80e3):
    """ertisCounts, halfLamEighty (mm) and denseTwoD (microphones for the eRTIS extent at lambda/2 at 80 kHz)."""
    h = c / f_hi / 2 * 1e3
    return dict(ertisCounts=", ".join(str(x) for x in counts[1]), halfLamEighty=f"{h:.2f}",
                denseTwoD=f"{int(np.ceil(66 / h) * np.ceil(38 / h)):d}")
