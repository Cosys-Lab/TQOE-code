"""Figures for note 2 (points, walls, corners, corridors), from the 2D echo model in sim2d.py. Writes into figures/.

Frames: the sensor frame has x forward and y to the left, the bearing theta is the azimuth, measured from x and
positive to the left. Maps are drawn in the world frame (x_w, y_w), with the sensor at t facing +x_w (heading gamma = 0).

point.pdf      three points and their sonar image P(r, theta) (range x azimuth theta, the bearing)
wall.pdf       a wall versus a true point under motion: geometry, range and bearing along the drive
corner.pdf     a corner: retro-reflection, the sonar image, and echo strength against viewing angle
corridors.pdf  four corridors: the geometry with three robot poses, and the sonar image at each pose
pillar.pdf     the glint of a round pillar slides around it: compared with a fixed point on the pillar's front
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]                     # the topic folder (scripts live in code/)
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402

import sim2d as S  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"
R_GRID = np.linspace(0.0, 4.0, 400)
TH_GRID = np.radians(np.linspace(-90, 90, 361))
REF = 0.5                                    # dB reference: a wall at 1 m


def sonar_image(ax, p, scene, rmax=4.0, title=None, ref=REF):
    I = S.image(p, scene, R_GRID, TH_GRID, rmax=rmax)
    im = ax.pcolormesh(np.degrees(TH_GRID), R_GRID, S.db(I, ref), cmap=CMAP, vmin=-40, vmax=0, shading="auto",
                       rasterized=True)
    ax.set_xlim(-90, 90); ax.set_ylim(0, rmax)
    ax.set_xticks([-60, 0, 60]); ax.grid(False)
    ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)"); ax.set_ylabel("Range $r$ (m)")
    if title:
        ax.set_title(title, fontsize=9)
    return im


def sensor(ax, p, L=0.4, heading=0.0, **_):
    """The sonar triad: its position (dot), the direction it points in (x, magenta) and its left (y, teal)."""
    p = np.asarray(p, float)
    fwd = np.array([np.cos(heading), np.sin(heading)]); left = np.array([-fwd[1], fwd[0]])
    for v, col, lab in [(fwd, MAGENTA, "x"), (left, TEAL, "y")]:
        ax.annotate("", p + L * v, p, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, shrinkA=0, shrinkB=0,
                                                      mutation_scale=9), zorder=8)
    ax.plot(*p, "o", color=INK, ms=4.5, mec="white", mew=0.8, zorder=9)


def fig_point():
    pts = [((1.0, 0.0), 0.05), ((1.414, 1.414), 0.05), ((0.43, -2.46), 0.05)]       # 0 deg, 45 deg, -80 deg
    scene = dict(points=pts)
    fig = plt.figure(figsize=(7.0, 5.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], height_ratios=[1, 0.8], wspace=0.35, hspace=0.5)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    ax = axs[0]
    t = np.linspace(-np.pi / 2, np.pi / 2, 100)
    ax.fill(np.r_[0, 3 * np.cos(t), 0], np.r_[0, 3 * np.sin(t), 0], color=MAGENTA, alpha=0.06, lw=0)
    for (q, _), lab in zip(pts, ["A", "B", "C"]):
        ax.plot([0, q[0]], [0, q[1]], color=GREY, lw=0.6, ls="--")
        ax.plot(*q, "o", color=INK, ms=6)
        ax.text(q[0] + 0.12, q[1] + 0.1, lab, fontsize=10)
    sensor(ax, (0, 0), L=0.55)
    ax.set_aspect("equal"); ax.set_xlim(-0.6, 3.0); ax.set_ylim(-2.9, 2.2)
    ax.set_xlabel("$x_w$ (m)"); ax.set_ylabel("$y_w$ (m)"); ax.set_title("a) Three Points, Sensor Facing $+x_w$", loc="left",
                                                                      fontsize=10)
    ax = axs[1]
    im = sonar_image(ax, (0, 0), scene, rmax=3.0, ref=0.05)
    for (q, _), lab in zip(pts, ["A", "B", "C"]):
        th = np.degrees(np.arctan2(q[1], q[0])); r = np.hypot(*q)
        ax.text(th + (8 if th < -60 else -6), r + 0.15, lab, color="white", fontsize=10, ha="left" if th < -60 else "right")
    ax.set_title("b) Sonar Image", loc="left", fontsize=10)
    cb = fig.colorbar(im, ax=ax, pad=0.02); cb.set_label("dB")
    ax = fig.add_subplot(gs[1, :])
    th = np.radians(np.linspace(-90, 90, 3601))
    for k, (th_s, col) in enumerate([(0, MAGENTA), (45, TEAL), (70, AMBER), (85, GREY)]):
        b = S.beam(th, np.radians(th_s))
        ax.plot(np.degrees(th), 20 * np.log10(np.maximum(b, 1e-6)), color=col, lw=1.6)
        w = np.ptp(np.degrees(th[b >= 10 ** (-3 / 20)]))
        ax.text(-30, -6 - 7.5 * k, rf"point at ${th_s}^\circ$: ${w:.0f}^\circ$ wide", color=col, fontsize=9)
    ax.axhline(-3, color=INK, lw=0.6, ls=":")
    ax.set_xlim(90, -90); ax.set_xticks([90, 60, 30, 0, -30, -60, -90]); ax.set_ylim(-40, 4)
    ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)"); ax.set_ylabel("PSF in azimuth (dB)")
    ax.set_title("c) The Bearing Part of the PSF Widens Toward the Side ($-3$ dB Width)", loc="left", fontsize=10)
    fig.savefig(FIG / "point.pdf"); plt.close(fig)


def fig_wall():
    wall = dict(walls=[((-3.2, 1.0), (3.2, 1.0))])
    point = dict(points=[((0.0, 1.0), 0.05)])
    xs = np.linspace(-3.0, 3.0, 301)
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.3, wspace=0.28)
    ax = fig.add_subplot(gs[0, :])
    ax.plot([-3.2, 3.2], [1.0, 1.0], color=INK, lw=3, solid_capstyle="butt")
    ax.text(3.25, 1.0, "wall", va="center", fontsize=9)
    ax.plot([-3.2, 3.2], [2.0, 2.0], color=MAGENTA, lw=0.6, ls=":")
    ax.text(3.25, 2.0, "image sources", va="center", fontsize=8, color=MAGENTA)
    ax.plot(0, 1.0, "*", color=TEAL, ms=9, zorder=7)            # small: print_lines scales the markers
    ax.text(0.15, 0.72, "true point", color=TEAL, fontsize=9)
    for k, x in enumerate([-2.0, 0.0, 2.0]):
        sensor(ax, (x, 0.0), L=0.45)
        ax.text(x - 0.15, -0.3, f"$\\vec{{t}}_{k + 1}$", ha="right", fontsize=10)
        ax.plot([x, x], [0, 1.0], color=MAGENTA, lw=1.4)                              # wall echo: the foot point
        ax.plot(x, 1.0, "o", ms=5, mfc="white", mec=MAGENTA, mew=1.2, zorder=6)
        ax.plot([x, x], [1.0, 2.0], color=MAGENTA, lw=0.8, ls="--")
        ax.plot(x, 2.0, "o", ms=5, mfc="none", mec=MAGENTA, mew=1.0)
        if x <= 0:                                                                      # in the field of view
            ax.plot([x, 0], [0, 1.0], color=TEAL, lw=1.2, ls="--")
    ax.annotate("", (2.6, -0.62), (-2.6, -0.62), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.2))
    ax.text(0, -0.82, "robot motion", ha="center", fontsize=8, color=GREY)
    ax.set_aspect("equal"); ax.set_xlim(-3.4, 4.3); ax.set_ylim(-1.0, 2.3); ax.axis("off")
    ax.set_title("a) Wall Echo and Image Sources", loc="left", fontsize=10)

    rw, tw, rp, tp = [], [], [], []
    for x in xs:
        e = S.echoes((x, 0.0), wall); rw.append(e[0]["r"] if e else np.nan); tw.append(np.degrees(e[0]["th"]) if e else np.nan)
        e = S.echoes((x, 0.0), point); rp.append(e[0]["r"] if e else np.nan); tp.append(np.degrees(e[0]["th"]) if e else np.nan)
    for k, (yw, yp, lab) in enumerate([(rw, rp, "Range $r$ (m)"), (tw, tp, r"Azimuth $\theta$ ($^\circ$)")]):
        ax = fig.add_subplot(gs[1, k])
        ax.plot(xs, yp, color=TEAL, lw=1.8)
        ax.plot(xs, yw, color=MAGENTA, lw=1.8)
        ax.set_xlabel("Robot position $x_w$ (m)"); ax.set_ylabel(lab)
        ax.set_title(["b) Range", "c) Bearing"][k], loc="left", fontsize=10)
        if k == 0:
            ax.set_ylim(0, 3.5)
            ax.text(0.5, 1.2, "wall: never closer", color=MAGENTA, fontsize=8)
            ax.text(-1.2, 2.6, "point: comes closer", color=TEAL, fontsize=8)
        else:
            ax.set_ylim(0, 100)
            ax.text(0.4, 84, "wall: always at $90^\\circ$", color=MAGENTA, fontsize=8, va="top")
            ax.text(0.4, 50, "point: sweeps,\nthen leaves the view", color=TEAL, fontsize=8)
    print_lines(fig).savefig(FIG / "wall.pdf"); plt.close(fig)


CORNER = (2.6, 1.4)


def corner_scene():
    c = CORNER
    return dict(walls=[((-1.0, c[1]), c), ((c[0], -1.2), c)],
                corners=[(c, (-1.0, 0.0), (0.0, -1.0))])


def trace_ray(p, d, walls, n=3):
    """Specular ray tracing among axis-parallel wall segments; -> list of points."""
    pts = [np.asarray(p, float)]; d = np.asarray(d, float) / np.hypot(*d)
    for _ in range(n):
        best = None
        for a, b in walls:
            a, b = np.asarray(a, float), np.asarray(b, float)
            if a[1] == b[1]:                                       # horizontal
                if abs(d[1]) < 1e-9: continue
                t = (a[1] - pts[-1][1]) / d[1]; hit = pts[-1] + t * d
                ok = min(a[0], b[0]) - 1e-9 <= hit[0] <= max(a[0], b[0]) + 1e-9; nrm = np.array([0, 1.0])
            else:
                if abs(d[0]) < 1e-9: continue
                t = (a[0] - pts[-1][0]) / d[0]; hit = pts[-1] + t * d
                ok = min(a[1], b[1]) - 1e-9 <= hit[1] <= max(a[1], b[1]) + 1e-9; nrm = np.array([1.0, 0])
            if ok and t > 1e-6 and (best is None or t < best[0]):
                best = (t, hit, nrm)
        if best is None:
            break
        pts.append(best[1]); d = d - 2 * (d @ best[2]) * best[2]
    pts.append(pts[-1] + 3.2 * d)
    return np.array(pts)


def fig_corner():
    scene = corner_scene(); c = np.array(CORNER)
    fig = plt.figure(figsize=(7.2, 3.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.25)
    ax = fig.add_subplot(gs[0, 0])
    for a, b in scene["walls"]:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=3, solid_capstyle="butt")
    d = c / np.hypot(*c); nrm = np.array([-d[1], d[0]])
    LIGHT = "#b8bec4"
    for off in (-0.32, 0.32):                     # a parallel pair in light gray: each ray returns parallel to itself
        path = trace_ray(nrm * off, d, scene["walls"], n=2)
        ax.plot(path[:3, 0], path[:3, 1], color=LIGHT, lw=1.0)                        # out and first bounce
        back = np.vstack([path[2], path[2] + 2.6 * (path[3] - path[2]) / np.hypot(*(path[3] - path[2]))])
        ax.annotate("", back[1], back[0], arrowprops=dict(arrowstyle="-|>", color=LIGHT, lw=1.0))
    # the ray that leaves the sensor and returns to it: through the apex, where it retraces itself
    ax.annotate("", c * 0.97, d * 0.12, arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.4, shrinkA=0, shrinkB=0))
    ax.annotate("", d * 0.12 + nrm * 0.0, c * 0.97, arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.4,
                                                                     shrinkA=0, shrinkB=0, ls="--"))
    ax.text(1.05, 0.25, "out and back", color=MAGENTA, fontsize=8, rotation=np.degrees(np.arctan2(c[1], c[0])),
            rotation_mode="anchor")
    ax.text(-0.85, 1.05, "parallel rays", color=GREY, fontsize=8)
    sensor(ax, (0, 0), L=0.45)
    ax.plot(*c, "o", ms=7, mfc="none", mec=MAGENTA, mew=1.5, zorder=7)
    for e in S.echoes((0, 0), scene):                                       # the walls' own reflection points
        if e["kind"] == "wall":
            ax.plot([0, e["q"][0]], [0, e["q"][1]], color=INK, lw=0.7, ls="--")
            ax.plot(*e["q"], "o", ms=7, mfc="white", mec=INK, mew=1.5, zorder=7)
    ax.text(c[0] - 0.1, c[1] + 0.12, "the echo appears here", fontsize=8, color=MAGENTA, ha="right")
    ax.set_aspect("equal"); ax.set_xlim(-0.9, 3.2); ax.set_ylim(-1.3, 1.9); ax.axis("off")
    ax.set_title("a) Rays in a Corner", loc="left", fontsize=10)

    ax = fig.add_subplot(gs[0, 1])
    im = sonar_image(ax, (0, 0), scene, rmax=3.5)
    for e in S.echoes((0, 0), scene):
        lab = {"wall": "wall", "corner": "corner"}[e["kind"]]
        th = np.degrees(e["th"])
        ax.text(th + 4, e["r"] + 0.14, lab, color="white", fontsize=8, ha="left")
        ax.plot(th, e["r"], "o", ms=11, mfc="none", mec="white" if e["kind"] == "wall" else MAGENTA, mew=1.3)
    ax.set_title("b) Sonar Image", loc="left", fontsize=10)
    cb = fig.colorbar(im, ax=ax, pad=0.02); cb.set_label("dB")

    print_lines(fig).savefig(FIG / "corner.pdf"); plt.close(fig)


SCENES = [("Points", S.corridor_points()), ("Smooth walls", S.corridor_walls()),
          ("Walls with strong points", S.corridor_wall_points()), ("Round pillars", S.corridor_pillars())]


def draw_scene(ax, scene):
    for a, b in scene.get("walls", []):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=2.2, solid_capstyle="butt")
    for q, sigma in scene.get("points", []):
        ax.plot(*q, "o", color=INK, ms=3.5 if sigma < 0.1 else 6)
    for cc, a in scene.get("cylinders", []):
        ax.add_patch(plt.Circle(cc, a, fc="#d9d9d9", ec=INK, lw=0.8))


POSES = {"Points": [4.65, 5.0, 5.35], "Smooth walls": [4.65, 5.0, 5.35],
         "Walls with strong points": [4.65, 5.0, 5.35], "Round pillars": [4.65, 5.0, 5.35]}


def fig_corridors():
    """Per corridor: the geometry with three robot poses, and the sonar image at each pose."""
    fig = plt.figure(figsize=(7.2, 7.4))
    outer = fig.add_gridspec(4, 1, hspace=0.5, bottom=0.11, top=0.96)
    for row, (name, scene) in enumerate(SCENES):
        g = outer[row].subgridspec(1, 5, width_ratios=[2.1, 0.12, 1, 1, 1], wspace=0.22)
        ax = fig.add_subplot(g[0])
        draw_scene(ax, scene)
        ax.annotate("", (8.4, -0.62), (1.6, -0.62), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.0, ls="--"))
        poses = POSES[name]
        for k, x in enumerate(poses):              # one large triad at pose 2, plain dots at poses 1 and 3
            if k == 1:
                sensor(ax, (x, 0.0), L=0.6)
            else:
                ax.plot(x, 0.0, "o", color=INK, ms=3.2, mec="white", mew=0.6, zorder=6)
            ax.text(x, -0.36, str(k + 1), fontsize=7, ha="center")
        ax.set_aspect("equal"); ax.set_xlim(1.5, 8.5); ax.set_ylim(-1.6, 1.6)
        ax.set_yticks([-1, 0, 1]); ax.tick_params(labelsize=7)
        ax.set_title(f"{'abcd'[row]}) {name}", loc="left", fontsize=10)
        ax.set_ylabel("$y_w$ (m)", fontsize=8)
        if row == 3:
            ax.set_xlabel("$x_w$ (m)", fontsize=8)
        ref = max(S.image((x, 0.0), scene, R_GRID, TH_GRID, rmax=4.0).max() for x in poses)
        for k, x in enumerate(poses):
            ax = fig.add_subplot(g[k + 2])
            im = sonar_image(ax, (x, 0.0), scene, rmax=4.0, ref=ref)
            ax.set_xticks([-60, 0, 60]); ax.tick_params(labelsize=7)
            ax.set_xlabel(r"$\theta$ ($^\circ$)" if row == 3 else "", fontsize=8)
            ax.set_ylabel("$r$ (m)" if k == 0 else "", fontsize=8)
            if k > 0:
                ax.set_yticklabels([])
            ax.set_title(f"pose {k + 1}, {x:.2f} m", fontsize=8)
    cax = fig.add_axes([0.62, 0.035, 0.3, 0.012])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Image level relative to the strongest echo in the row (dB)", fontsize=8); cb.ax.tick_params(labelsize=7)
    print_lines(fig).savefig(FIG / "corridors.pdf"); plt.close(fig)


def fig_pillar():
    a, d = S.PILLAR_A, 1.0 + S.PILLAR_A                     # pillar radius and centre distance, as in the corridor
    c = np.array([0.0, d]); front = np.array([0.0, d - a])
    xs = np.linspace(-3.0, 3.0, 601)
    pil = dict(cylinders=[(tuple(c), a)]); pt = dict(points=[(tuple(front), 0.05)])
    rg, tg, rf, tf = [], [], [], []
    for x in xs:
        e = S.echoes((x, 0.0), pil); rg.append(e[0]["r"] if e else np.nan); tg.append(np.degrees(e[0]["th"]) if e else np.nan)
        e = S.echoes((x, 0.0), pt); rf.append(e[0]["r"] if e else np.nan); tf.append(np.degrees(e[0]["th"]) if e else np.nan)
    rg, tg, rf, tf = map(np.asarray, (rg, tg, rf, tf))
    poses = [-3.0, -1.5, -0.7, -0.25, 0.0]
    glints = [S.echoes((x, 0.0), pil)[0]["q"] for x in poses]
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1], height_ratios=[1, 0.95], wspace=0.25, hspace=0.62)
    ax = fig.add_subplot(gs[0, 0])
    ax.add_patch(plt.Circle(c, a, fc="#d9d9d9", ec=INK, lw=1.0))
    for k, (x, g) in enumerate(zip(poses, glints)):
        ax.plot([x, g[0]], [0, g[1]], color=MAGENTA, lw=0.7, alpha=0.7)
        sensor(ax, (x, 0.0), L=0.25)
        ax.text(x, -0.3, str(k + 1), fontsize=8, ha="center")
    ax.plot([-0.45, 0.45, 0.45, -0.45, -0.45], [0.88, 0.88, 1.62, 1.62, 0.88], color=GREY, lw=0.8, ls=":")
    ax.set_aspect("equal"); ax.set_xlim(-3.3, 0.6); ax.set_ylim(-0.45, 1.75)
    ax.set_xlabel("$x_w$ (m)"); ax.set_ylabel("$y_w$ (m)")
    ax.set_title("a) Five Poses Passing a Pillar", loc="left", fontsize=10)

    ax = fig.add_subplot(gs[0, 1])
    ax.add_patch(plt.Circle(c, a, fc="#d9d9d9", ec=INK, lw=1.0))
    ax.plot(*front, "*", color=TEAL, ms=8, zorder=7)          # small: print_lines scales them
    for k, (x, g) in enumerate(zip(poses, glints)):
        dirn = (g - c) / a
        ax.plot([g[0], g[0] - 0.25 * (g[0] - x) / np.hypot(g[0] - x, g[1])],
                [g[1], g[1] - 0.25 * g[1] / np.hypot(g[0] - x, g[1])], color=MAGENTA, lw=0.7, alpha=0.7)
        ax.plot(*g, "o", color=MAGENTA, ms=4, zorder=8)
        ax.text(*(c + (a - 0.06) * dirn), str(k + 1), fontsize=7, ha="center", va="center", color=MAGENTA)
    ax.text(0.06, 0.95, "fixed point", color=TEAL, fontsize=8)
    ax.set_aspect("equal"); ax.set_xlim(-0.45, 0.45); ax.set_ylim(0.88, 1.62)
    ax.set_xticks([-0.4, 0, 0.4]); ax.set_xlabel("$x_w$ (m)")
    ax.set_title("b) Glint Positions on the Pillar", loc="left", fontsize=10)

    ax = fig.add_subplot(gs[1, :])
    ax.plot(xs, 100 * (rg - rf), color=MAGENTA, lw=1.8)
    ax.plot(xs, tg - tf, color=GREY, lw=1.8, ls="--")
    ax.text(-2.9, -3.5, "range (cm)", color=MAGENTA, fontsize=8)
    ax.text(-2.9, 8.2, "bearing ($^\\circ$)", color=GREY, fontsize=8)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xlim(-3, 0.3); ax.set_ylim(-16, 10)
    ax.set_xlabel("Robot position $x_w$ (m)"); ax.set_ylabel("Glint $-$ fixed point")
    ax.set_title("c) Glint Minus Fixed Point", loc="left", fontsize=10)
    print_lines(fig).savefig(FIG / "pillar.pdf"); plt.close(fig)


def main():
    apply()
    FIG.mkdir(exist_ok=True)
    fig_wall()
    fig_corner()
    fig_corridors()
    fig_pillar()


if __name__ == "__main__":
    main()
