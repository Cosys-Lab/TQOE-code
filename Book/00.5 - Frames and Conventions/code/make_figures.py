"""Figures of Frames and Conventions (Book/00.5, split from the Preface on 2026-11-24): the schematics of the
conventions. Writes figures/{frame,bathead,farfield,attitude}.pdf.

Conventions as in the pebm-notes skill: x forward, y to the left, z up, microphones in the YZ-plane. Azimuth theta
positive to the left, elevation varphi positive up, u(psi) = [cos(varphi) cos(theta), cos(varphi) sin(theta),
sin(varphi)]. Off-axis angle zeta, angle around the boresight varpi (from y towards z). Roll alpha about x, pitch beta
about y, yaw gamma about z, right-handed. Top views have x up the page and y to the left, views from behind the sensor
have y to the left.

Review round v1 (Jan, 2026-11-24): the bat head and the attitude panel a) are drawn as an orthographic projection with
a light, see-through mesh, like Fig. 1 of the full-sphere emission paper (Steckel 2026, `2026 - Bat ERTF
Meshes/paper/figures/fig_frames.py`), and the labels of the far-field figure sit on a white background.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Arc, FancyArrowPatch, Polygon

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, GREY, MAGENTA, TEAL, apply  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"
WHITE = dict(fc="white", ec="none", pad=0.15)        # a white background behind a label that crosses lines


def arrow(ax, p0, p1, col=INK, lw=1.4, style="-|>", ms=10, **kw):
    ax.add_patch(FancyArrowPatch(tuple(p0), tuple(p1), arrowstyle=style, color=col, lw=lw, mutation_scale=ms,
                                 shrinkA=0, shrinkB=0, **kw))


def clean(ax):
    ax.set_aspect("equal")
    ax.set_axis_off()


def ertis_mics():
    """The 32 eRTIS microphones, (p_y, p_z) in m, centered (copied from 01.2/data/mic_coordinates.mat)."""
    import scipy.io
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    return m - m.mean(0)


def camera(az, el):
    """Rows: screen right, screen up, towards the viewer, for an orthographic view from azimuth az and elevation el
    (degrees, in the frame of the object), as in Fig. 1 of the full-sphere emission paper."""
    a, e = np.radians([az, el])
    e3 = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    e1 = np.cross([0, 0, 1.0], e3)
    e1 /= np.linalg.norm(e1)
    return np.array([e1, np.cross(e3, e1), e3])


AXES3 = (((1, 0, 0), MAGENTA, "$x$"), ((0, 1, 0), TEAL, "$y$"), ((0, 0, 1), GREY, "$z$"))


def axes2d(ax, C, L, skip=(), lw=1.6, fs=11):
    """The three axes of a frame at the origin, projected with camera C, with the origin as a dot."""
    for v, col, lab in AXES3:
        if lab in skip:
            continue
        p = (C @ (np.array(v, float) * L))[:2]
        arrow(ax, (0, 0), p, col, lw, ms=11, zorder=6)
        ax.text(*(1.13 * p), lab, color=col, fontsize=fs, ha="center", va="center", zorder=7)
    ax.plot(0, 0, "o", color=INK, ms=3.5, zorder=8)


def fig_frame():
    """The conventions of the sensor, drawn with common/frames.py: a) the sensor frame in 3D with a direction, b) the
    top view with the sign of the azimuth, c) the array seen from behind, d) the image of the frontal hemisphere."""
    import frames
    mics = ertis_mics()
    fig = plt.figure(figsize=(7.2, 5.9))
    gs = fig.add_gridspec(2, 2, hspace=0.04, wspace=0.08, top=0.985, bottom=0.03)
    ax = fig.add_subplot(gs[0, 0], projection="3d", computed_zorder=False)
    frames.sensor_3d(ax, mics)
    ax.set_position(gs[0, 0].get_position(fig))                # back into its slot, the drawing enlarged by a zoom
    ax.set_box_aspect((1.1, 1.5, 1.2), zoom=1.25)              # instead, so the 3D box adds no empty margin above
    ax = fig.add_subplot(gs[0, 1]); frames.top_view(ax)
    ax = fig.add_subplot(gs[1, 0]); frames.array_behind(ax, mics)
    ax = fig.add_subplot(gs[1, 1]); frames.image_behind(ax)
    y2 = gs[1, 0].get_position(fig).y1 - 0.005               # the titles of the second row, just above its panels
    for x, y, t in ((0.06, 0.995, "a) The Sensor Frame"), (0.54, 0.995, "b) Seen From Above"),
                    (0.06, y2, "c) The Array, Seen From Behind"), (0.54, y2, "d) The Image, Seen From Behind")):
        fig.text(x, y, t, fontsize=11, va="top")
    fig.savefig(FIG / "frame.pdf"); plt.close(fig)


def fig_farfield():
    """a) A plane wave from azimuth theta reaches a ULA along y: microphone i is closer to the source than the array
    center by psi_y(i) = sin(theta) p_y(i). b) A source in the near field: the wavefront is curved over the aperture."""
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.0, width_ratios=[7.2, 6.1]))
    ys = np.linspace(-2.4, 2.4, 7)
    th = np.radians(30)
    uu = np.array([-np.sin(th), np.cos(th)])          # direction to the source, page coordinates
    tv = np.array([uu[1], -uu[0]])

    ax = axs[0]
    for k in range(0, 4):
        c0 = uu * (0.0 + 1.0 * k)
        ax.plot(*np.c_[c0 - (3.6 if k else 2.9) * tv, c0 + 3.6 * tv], color=GREY, lw=0.8, alpha=0.6 if k else 1.0,
                ls="-" if k else "--")
    arrow(ax, uu * 4.3, uu * 3.3, INK, 1.3)
    ax.text(*(uu * 4.4), "plane wave\nfrom $\\psi$", fontsize=8, ha="center", va="bottom", bbox=WHITE)
    ax.plot(-ys, 0 * ys, "o", color=MAGENTA, ms=4.5, zorder=5)
    pm = np.array([-ys[-2], 0.0])                     # microphone i, at p_y = ys[-2], to the left
    foot = (pm @ tv) * tv                             # its projection on the wavefront through the center
    ax.plot(*np.c_[pm, foot], color=AMBER, lw=3, solid_capstyle="butt", zorder=4)
    ax.annotate(r"$\psi_y(i) = \sin\theta \cdot p_y(i)$", xy=(pm + foot) / 2, xytext=(-3.0, -1.35), fontsize=8.5,
                ha="center", va="top", arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.8), bbox=WHITE, zorder=7)
    ax.text(pm[0], 0.3, "mic $i$", fontsize=8, ha="center", va="bottom", bbox=WHITE, zorder=6)
    arrow(ax, (0, 0), (0, 1.0), MAGENTA, 1.6, zorder=5)
    ax.text(0.12, 1.0, "$x$", color=MAGENTA, fontsize=10, bbox=WHITE, zorder=6)
    ax.plot([0, 0], [0, 3.0], color=GREY, lw=0.5, ls=":")
    ax.add_patch(Arc((0, 0), 3.4, 3.4, theta1=90, theta2=90 + 30, color=INK, lw=0.9))
    ax.text(-0.55, 1.85, r"$\theta$", fontsize=10, bbox=WHITE)
    ax.text(1.6, -0.45, r"$\leftarrow y$", fontsize=9, ha="center", va="top", color=TEAL, bbox=WHITE)
    ax.set_xlim(-4.2, 3.0); ax.set_ylim(-2.2, 4.8)
    clean(ax)
    ax.set_title("a) Far Field: Plane Wave", loc="left", fontsize=10)

    ax = axs[1]
    src = np.array([-1.3, 2.25])                     # same direction as in a), 30 deg to the left
    R = np.hypot(*src)
    a = np.linspace(0, 2 * np.pi, 600)
    for r in (0.5, 1.2, 1.9):
        ax.plot(src[0] + r * np.cos(a), src[1] + r * np.sin(a), color=GREY, lw=0.8, alpha=0.6)
    x, y = src[0] + R * np.cos(a), src[1] + R * np.sin(a)
    keep = (y > -1.0) & (y < 1.2) & (np.abs(x) < 3.6)
    ax.plot(np.where(keep, x, np.nan), np.where(keep, y, np.nan), color=INK, lw=1.0, ls="--")
    u = -src / R                                      # tangent line through the center: the plane-wave model
    t = np.array([u[1], -u[0]])
    ax.plot(*np.c_[-2.9 * t, 2.9 * t], color=GREY, lw=1.0, ls=":")
    ax.plot(*src, marker="^", color=INK, ms=7, zorder=5)
    ax.text(src[0], src[1] + 0.3, "nearby\nreflector", fontsize=8, ha="center", va="bottom", bbox=WHITE, zorder=6)
    ax.plot(-ys, 0 * ys, "o", color=MAGENTA, ms=4.5, zorder=5)
    ax.text(0, -1.45, "curved wavefront (dashed) versus\nthe plane-wave model (dotted)", fontsize=8, ha="center",
            va="top", color=INK, bbox=WHITE, zorder=6)
    ax.set_xlim(-3.3, 2.8); ax.set_ylim(-2.2, 4.8)            # same scale as a), cropped to the drawing
    clean(ax)
    ax.set_title("b) Near Field: Curved Wavefront", loc="left", fontsize=10)
    fig.savefig(FIG / "farfield.pdf"); plt.close(fig)


def fig_attitude():
    """a) Roll alpha about x, pitch beta about y, yaw gamma about z, right-handed, on the array seen from front-left
    above. b) Top view of the frames: world W, robot R at position t with heading gamma, and the sensor S at the front
    of the robot. The pose at ping t is x_t."""
    fig = plt.figure(figsize=(7.2, 3.1))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.05], wspace=0.08)

    ax = fig.add_subplot(gs[0])
    C = camera(35, 22)
    P = lambda q: (C @ np.asarray(q, float))[:2]  # noqa: E731
    plate = [(0, -0.34, -0.2), (0, 0.34, -0.2), (0, 0.34, 0.2), (0, -0.34, 0.2)]   # the array, in the YZ-plane
    ax.add_patch(Polygon([P(q) for q in plate], closed=True, fc="#ececec", ec=GREY, lw=0.8, zorder=2))
    mics = ertis_mics()
    sc = 0.6 / np.ptp(mics[:, 0])
    ax.plot(*np.array([P((0, y * sc, z * sc)) for y, z in mics]).T, "o", color=GREY, ms=1.6, zorder=3)
    axes2d(ax, C, 1.0)
    names = {"$x$": r"roll $\alpha$", "$y$": r"pitch $\beta$", "$z$": r"yaw $\gamma$"}
    for v, col, name in AXES3:
        v = np.array(v, float)
        e1 = np.roll(v, 1); e2 = np.cross(v, e1)              # e1 x e2 = v: increasing angle turns right-handed
        a = np.linspace(0.0, 1.7 * np.pi, 80)
        ring = np.array([P(0.7 * v + 0.14 * (np.cos(t) * e1 + np.sin(t) * e2)) for t in a])
        ax.plot(*ring[:-3].T, color=INK, lw=1.1, zorder=5)
        arrow(ax, ring[-4], ring[-1], INK, 1.1, ms=8, zorder=5)
        c = P(0.7 * v)
        out = c / np.linalg.norm(c)
        side = np.array([-out[1], out[0]])
        if side[1] < 0:
            side = -side
        ax.text(*(c + 0.4 * side), names[name], fontsize=9.5, ha="center", va="center", bbox=WHITE, zorder=7)
    ax.set_xlim(-1.15, 1.15); ax.set_ylim(-0.6, 1.25)
    clean(ax)
    ax.set_anchor("N")                                       # both panels at the top: titles at one height
    ax.set_title("a) Roll, Pitch and Yaw", loc="left", fontsize=10)

    ax = fig.add_subplot(gs[1])
    for g in np.arange(0, 4.6, 1.0):                         # a light grid in the world frame
        ax.plot([g, g], [0, 3.4], color="#e4e4e4", lw=0.6, zorder=0)
        if g <= 3.4:
            ax.plot([0, 4.4], [g, g], color="#e4e4e4", lw=0.6, zorder=0)
    arrow(ax, (0, 0), (1.1, 0), INK, 1.5); arrow(ax, (0, 0), (0, 1.1), INK, 1.5)
    ax.text(1.15, -0.06, "$x_w$", fontsize=10, va="top"); ax.text(-0.08, 1.1, "$y_w$", fontsize=10, ha="right")
    ax.plot(0, 0, "o", color=INK, ms=3.5, zorder=8)
    ax.text(-0.12, -0.08, "$W$", fontsize=12, ha="right", va="top")
    t = np.array([2.5, 1.55]); g = np.radians(35)
    fwd, left = np.array([np.cos(g), np.sin(g)]), np.array([-np.sin(g), np.cos(g)])
    R2 = np.c_[fwd, left]
    body = [t + R2 @ q for q in ((0.6, 0.38), (-0.5, 0.38), (-0.5, -0.38), (0.6, -0.38))]
    ax.add_patch(Polygon(body, closed=True, fc="#f0f0f0", ec=GREY, lw=0.9, zorder=2))
    for sy in (0.38, -0.38):                                  # the two wheels
        wh = [t + R2 @ q for q in ((0.2, sy + 0.07), (-0.2, sy + 0.07), (-0.2, sy - 0.07), (0.2, sy - 0.07))]
        ax.add_patch(Polygon(wh, closed=True, fc=INK, ec="none", zorder=3))
    arrow(ax, (0, 0), t, GREY, 1.0, ms=9, ls="--", zorder=1)
    ax.text(*(0.45 * t + np.array([0.12, -0.22])), r"$\vec t$", fontsize=11, bbox=WHITE)
    arrow(ax, t, t + 0.42 * fwd, INK, 1.2, ms=8, zorder=4); arrow(ax, t, t + 0.42 * left, INK, 1.2, ms=8, zorder=4)
    ax.plot(*t, "s", color=INK, ms=3.5, zorder=8)
    ax.text(*(t - 0.25 * fwd - 0.2 * left), "$R$", fontsize=11, ha="center", va="center", zorder=8)
    ax.plot([t[0], t[0] + 1.55], [t[1], t[1]], color=GREY, lw=0.7, ls=":", zorder=1)
    ax.add_patch(Arc(t, 2.7, 2.7, theta1=0, theta2=np.degrees(g), color=INK, lw=1.0))
    ax.text(*(t + 1.5 * np.array([np.cos(g / 2), np.sin(g / 2)])), r"$\gamma$", fontsize=11, va="center")
    s = t + 0.6 * fwd
    arrow(ax, s, s + 0.65 * fwd, MAGENTA, 1.8, zorder=6); arrow(ax, s, s + 0.65 * left, TEAL, 1.8, zorder=6)
    ax.plot(*s, "o", color=INK, ms=4, zorder=8)
    ax.text(*(s + 0.74 * fwd), "$x$", color=MAGENTA, fontsize=10, ha="left", va="bottom")
    ax.text(*(s + 0.72 * left), "$y$", color=TEAL, fontsize=10, ha="right", va="bottom")
    ax.text(*(s + 0.3 * fwd - 0.3 * left), "$S$", fontsize=11, ha="center", va="center", zorder=8)
    ax.text(3.2, 0.4, r"pose $\vec x_t = (\vec t, \gamma)$", fontsize=9.5, ha="center", va="center", bbox=WHITE)
    ax.set_xlim(-0.5, 4.5); ax.set_ylim(-0.4, 3.7)
    clean(ax)
    ax.set_anchor("N")
    ax.set_title("b) World, Robot and Sensor", loc="left", fontsize=10)
    fig.savefig(FIG / "attitude.pdf"); plt.close(fig)


# ------------------------------------------------------------------ the frame of a bat head
# Phyllostomus discolor, copied from <ProjectsAgents>/2026 - Bat ERTF Meshes/data/meshes/dataset/ (commit 46a7c49), in
# the frame of the lab's ERTF simulations: metres, x forward (snout), y left, z up, the head in the pose of De Mey et
# al. 2008. Landmarks from its config/species.toml (ears at the canal entrance, the two nostrils).
EAR_L = (-1.127247e-02, 7.207450e-03, -1.286368e-03)
EAR_R = (-1.024794e-02, -9.444119e-03, -4.423367e-03)
NOSTRILS = ((1.293555e-02, 1.705477e-03, -1.148249e-02), (1.269087e-02, 3.662645e-03, -1.144696e-02))


def load_stl(path):
    b = path.read_bytes()
    n = int.from_bytes(b[80:84], "little")
    a = np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return a["v"].astype(float) * 1e3            # mm


def draw_mesh(ax, tri, C):
    """The mesh projected with camera C, back faces dropped and the rest painted far to near, light grey and slightly
    see-through so that the axes show through it (as in Fig. 1 of the full-sphere emission paper)."""
    w = tri @ C.T
    n = np.cross(w[:, 1] - w[:, 0], w[:, 2] - w[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    vis = n[:, 2] > 0
    o = np.argsort(w[vis][:, :, 2].mean(1))
    shade = 0.35 + 0.65 * np.clip(n[vis][o] @ np.array([0.3, 0.5, 0.81]), 0, 1)
    ax.add_collection(PolyCollection(w[vis][o][:, :, :2], facecolors=plt.cm.Greys_r(0.25 + 0.7 * shade),
                                     edgecolors="none", alpha=0.85, rasterized=True, zorder=2))


def fig_bathead():
    """a) The head of Phyllostomus discolor in its frame, seen from front-left-above: x forward along the snout,
    y to the left, z up, with the ears and the nostrils. b) Seen from the right, with the elevation of a direction."""
    tri = load_stl(HERE / "data" / "Phyllostomus_discolor.stl")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw=dict(wspace=0.02, width_ratios=[52, 59]))
    L = 28.0                                                 # axis length in mm
    marks = [(np.array(EAR_L) * 1e3, TEAL), (np.array(EAR_R) * 1e3, TEAL)] + \
            [(np.array(q) * 1e3, MAGENTA) for q in NOSTRILS]
    for ax, (az, el, title) in zip(axs, ((40, 22, "a) The Head of a Bat"), (-90, 0, "b) Seen From the Right"))):
        C = camera(az, el)
        draw_mesh(ax, tri, C)
        axes2d(ax, C, L, skip=("$y$",) if el == 0 else ())
        for q, col in marks:
            if el == 0 and q[1] > 5:                         # the left ear (y = 7 mm) is behind the head in the side view
                continue
            ax.plot(*(C @ q)[:2], "o", color=col, mfc="white", ms=5, mew=1.4, zorder=9)
        if el == 0:                                          # the elevation of a direction, in the x-z plane
            ph = np.radians(30)
            d = (C @ (np.array([np.cos(ph), 0, np.sin(ph)]) * L))[:2]
            arrow(ax, (0, 0), d, INK, 1.3, ms=10, zorder=6)
            a = np.linspace(0, ph, 30)
            ax.plot(*np.array([(C @ (0.6 * L * np.array([np.cos(x), 0, np.sin(x)])))[:2] for x in a]).T,
                    color=INK, lw=1.0, zorder=6)
            ax.text(*((C @ (0.74 * L * np.array([np.cos(ph / 2), 0, np.sin(ph / 2)])))[:2]), r"$\varphi$",
                    fontsize=11, ha="center", va="center", zorder=7)
        ax.set_xlim(*((-22, 30) if el else (-26, 33))); ax.set_ylim(-23, 34)   # cropped to each drawing, same scale
        clean(ax)
        ax.set_title(title, loc="left", fontsize=10)
    fig.savefig(FIG / "bathead.pdf", dpi=300); plt.close(fig)


if __name__ == "__main__":
    apply()
    FIG.mkdir(exist_ok=True)
    only = sys.argv[1:] or ["frame", "bathead", "farfield", "attitude"]
    for name in only:
        globals()["fig_" + name]()
    print("wrote", ", ".join(p.name for p in sorted(FIG.glob("*.pdf"))))
