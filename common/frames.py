"""Shared drawings of the conventions of the book (Jan, 2026-11-23), so that every figure that shows the sensor frame,
the array or the image of the scene draws them the same way:

    sensor_3d(ax, mics)        the sensor frame in 3D: x forward (magenta), y left (teal), z up (grey), the array in
                               the YZ-plane, and a direction psi with its azimuth theta and elevation varphi
    crop_3d(ax)                the saved figure ends at the drawing of a 3D axes, not at its mostly empty box
    top_view(ax)               the sensor from above, x up the page, y to the left, the sign of the azimuth
    array_behind(ax, mics)     the array seen from behind the sensor, (p_y, p_z) in mm, y to the left, x into the page
    image_behind(ax, az, el)   the image of the frontal hemisphere (LAEAP), seen from behind, with one direction

The notation is that of the pebm-notes skill: azimuth theta positive to the left, elevation varphi positive up,
u(psi) = [cos(varphi) cos(theta), cos(varphi) sin(theta), sin(varphi)]. `mics` is [N, 2] (p_y, p_z) in metres,
centered on the array.
"""
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Rectangle

from laeap import R2, graticule, laeap_xy
from plotstyle import GREY, MAGENTA, TEAL

INK = "#252D32"
PLATE = "#ececec"
WHITE_BOX = dict(fc="white", ec="none", pad=0.15, alpha=0.9)


def _arrow(ax, p0, p1, col, lw=1.8, ms=12, **kw):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", color=col, lw=lw, mutation_scale=ms, shrinkA=0, shrinkB=0,
                                 **kw))


class Arrow3D(FancyArrowPatch):
    """A 2D arrow (filled head, as in the flat panels) between two 3D points, projected at draw time."""

    def __init__(self, p0, p1, **kw):
        super().__init__((0, 0), (0, 0), **kw)
        self._verts3d = np.array([p0, p1], float).T

    def do_3d_projection(self, renderer=None):
        from mpl_toolkits.mplot3d import proj3d
        xs, ys, zs = proj3d.proj_transform(*self._verts3d, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return float(np.min(zs))


def _arrow3d(ax, p0, p1, col, lw=2.0, ms=14, zorder=6):
    ax.add_artist(Arrow3D(p0, p1, arrowstyle="-|>", color=col, lw=lw, mutation_scale=ms, shrinkA=0, shrinkB=0,
                          zorder=zorder))


def unit(az_deg, el_deg):
    t, p = np.radians(az_deg), np.radians(el_deg)
    return np.array([np.cos(p) * np.cos(t), np.cos(p) * np.sin(t), np.sin(p)])


def sensor_3d(ax, mics, az=45.0, el=30.0, fs=12, s=7, expand=1.25):
    """The sensor frame in 3D on a 3D axis (projection="3d"), the array drawn to scale in a unit of 0.1 m."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    ax.view_init(elev=28, azim=-122)
    ax.set_proj_type("ortho")
    m = np.asarray(mics) / 0.1 * 1.5                        # 0.1 m of array -> 1.5 axis units
    h = np.abs(m).max(axis=0) + 0.06
    ax.add_collection3d(Poly3DCollection([[(0, -h[0], -h[1]), (0, h[0], -h[1]), (0, h[0], h[1]), (0, -h[0], h[1])]],
                                         facecolor=PLATE, edgecolor=GREY, lw=0.7, alpha=0.88, zorder=10))
    # seen from behind, the array is in front of the axes and the direction (Jan, 2026-11-23)
    ax.scatter(np.full(len(m), 0.003), m[:, 0], m[:, 1], color=INK, s=s, depthshade=False, zorder=11)
    L = 1.15
    for v, col, lab, off in (((1, 0, 0), MAGENTA, "$x$", (0.07, 0, 0)), ((0, 1, 0), TEAL, "$y$", (0, 0.06, 0.04)),
                             ((0, 0, 1), GREY, "$z$", (0, 0, 0.07))):
        v = np.array(v, float) * (L if lab != "$z$" else 0.8)
        _arrow3d(ax, (0, 0, 0), v, col)
        ax.text(*(v + np.array(off)), lab, color=col, fontsize=fs + 1, zorder=7, ha="center", va="center")
    u = unit(az, el) * 1.05
    _arrow3d(ax, (0, 0, 0), u, INK, lw=1.6, ms=12, zorder=8)
    ax.text(*(u * 1.12), r"$\vec u(\psi)$", color=INK, fontsize=fs, zorder=9)
    g = np.array([u[0], u[1], 0.0])                          # its projection on the horizontal plane
    ax.plot([0, g[0]], [0, g[1]], [0, 0], color=INK, lw=0.8, ls=":", zorder=5)
    ax.plot([g[0], u[0]], [g[1], u[1]], [0, u[2]], color=INK, lw=0.8, ls=":", zorder=5)
    a = np.linspace(0, np.radians(az), 40)                   # azimuth in the horizontal plane
    ax.plot(0.7 * np.cos(a), 0.7 * np.sin(a), 0 * a, color=INK, lw=1.0, zorder=5)
    ax.text(0.5 * np.cos(np.radians(az / 2)), 0.5 * np.sin(np.radians(az / 2)), 0.0, r"$\theta$", fontsize=fs,
            zorder=9, ha="center", va="center")
    b = np.linspace(0, np.radians(el), 40)                   # elevation in the vertical plane of the direction
    r = 0.8
    ax.plot(r * np.cos(b) * np.cos(np.radians(az)), r * np.cos(b) * np.sin(np.radians(az)), r * np.sin(b), color=INK,
            lw=1.0, zorder=5)
    ax.text(0.9 * np.cos(np.radians(el / 2)) * np.cos(np.radians(az)) + 0.03,
            0.9 * np.cos(np.radians(el / 2)) * np.sin(np.radians(az)), 0.9 * np.sin(np.radians(el / 2)),
            r"$\varphi$", fontsize=fs, zorder=9, ha="left", va="center")
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.55, 0.95); ax.set_zlim(-0.4, 0.8)
    ax.set_box_aspect((1.1, 1.5, 1.2))
    ax.set_position(ax.get_position().expanded(expand, expand))
    ax.set_axis_off()


def crop_3d(ax):
    """Let the tight bounding box of the saved figure follow the drawing of a 3D axes instead of its box, which is
    mostly empty above and below the drawing (figure spacing pass, 2026-11-24; moved here from 6.1 to 6.3)."""
    from matplotlib.lines import Line2D
    from matplotlib.transforms import Bbox

    def tight(renderer=None, *args, **kwargs):
        # the projected arrows and lines (3D texts and collections report no usable extent), with room for the
        # axis labels and the label of the direction around them
        r = renderer or ax.figure.canvas.get_renderer()
        bbs = [c.get_window_extent(r) for c in ax.get_children()
               if c.get_visible() and isinstance(c, (FancyArrowPatch, Line2D))]
        return Bbox.union(bbs).padded(14 * ax.figure.dpi / 72)
    ax.get_tightbbox = tight


def top_view(ax, fs=12):
    """The sensor from above: x up the page (magenta), y to the left (teal), the array as a line along y, and a
    direction to the left (theta > 0) and one to the right (theta < 0)."""
    ax.plot([-0.45, 0.45], [0, 0], color=GREY, lw=5, solid_capstyle="butt", zorder=2)   # the array, edge-on
    _arrow(ax, (0, 0), (0, 1.25), MAGENTA)
    _arrow(ax, (0, 0), (-1.25, 0), TEAL)
    ax.text(0.08, 1.3, "$x$", color=MAGENTA, fontsize=fs + 1, va="bottom")
    ax.text(-1.32, 0.06, "$y$", color=TEAL, fontsize=fs + 1, ha="right", va="bottom")
    for t, col, lab, r in ((35, INK, r"$\theta > 0$" "\nto the left", 0.7), (-40, GREY, r"$\theta < 0$" "\nto the right", 0.85)):
        d = np.array([-np.sin(np.radians(t)), np.cos(np.radians(t))])
        _arrow(ax, (0, 0), tuple(1.6 * d), col, lw=1.3, ms=10)
        ax.add_patch(Arc((0, 0), 2 * r, 2 * r, theta1=min(90, 90 + t), theta2=max(90, 90 + t), color=col, lw=1.0))
        ax.text(*(1.72 * d), lab, fontsize=fs - 2, color=col, ha="center", va="bottom", linespacing=1.0)
    ax.plot(0, 0, "o", color=INK, ms=4, zorder=5)
    ax.set_xlim(-1.75, 1.6); ax.set_ylim(-0.35, 2.25)
    ax.set_aspect("equal"); ax.set_axis_off()


def array_behind(ax, mics, fs=12):
    """The array seen from behind the sensor: microphones at (p_y(i), p_z(i)) in mm, y to the left, z up, x into the
    page. The axis is drawn in mm with p_y increasing to the left."""
    m = np.asarray(mics) * 1e3
    h = np.abs(m).max(axis=0) + 5
    ax.add_patch(Rectangle((-h[0], -h[1]), 2 * h[0], 2 * h[1], fc=PLATE, ec=GREY, lw=0.7, zorder=1))
    ax.plot(-m[:, 0], m[:, 1], "o", color=INK, ms=3.6, zorder=3)          # p_y to the left = minus the page x
    L = h.max() + 14
    Lz = h[1] + 12
    _arrow(ax, (0, 0), (-L, 0), TEAL)
    _arrow(ax, (0, 0), (0, Lz), GREY)
    ax.text(-L - 2, 2, "$y$", color=TEAL, fontsize=fs + 1, ha="right", va="bottom")
    ax.text(2, Lz + 1, "$z$", color=GREY, fontsize=fs + 1, va="bottom")
    ax.add_patch(Circle((0, 0), 3.6, fc="white", ec=MAGENTA, lw=1.5, zorder=6))
    ax.plot([-2.5, 2.5], [-2.5, 2.5], color=MAGENTA, lw=1.3, zorder=7)
    ax.plot([-2.5, 2.5], [2.5, -2.5], color=MAGENTA, lw=1.3, zorder=7)
    ax.text(-5, -4.5, "$x$", color=MAGENTA, fontsize=fs + 1, ha="right", va="top", zorder=7,
            bbox=dict(fc=PLATE, ec="none", pad=0.5))
    ax.text(0, -h[1] - 4, "microphones at $(p_y(i),\\,p_z(i))$", fontsize=fs - 2, ha="center", va="top", color=INK)
    ax.set_xlim(-L - 9, h[0] + 6); ax.set_ylim(-h[1] - 16, Lz + 10)
    ax.set_aspect("equal"); ax.set_axis_off()


def image_behind(ax, az=35.0, el=28.0, fs=12):
    """The image of the frontal hemisphere as every image of the book is drawn: the Lambert azimuthal equal-area
    projection around the boresight, seen from behind the sensor (left on the left), graticule every 30 degrees,
    with the direction psi = (theta, varphi) and the curves of constant theta and varphi through it."""
    graticule(ax, lines=GREY)
    e_ = np.linspace(-90, 90, 181)
    ax.plot(*laeap_xy(np.full_like(e_, az), e_), color=INK, lw=0.9, ls="--")      # theta = const
    a_ = np.linspace(-90, 90, 181)
    ax.plot(*laeap_xy(a_, np.full_like(a_, el)), color=INK, lw=0.9, ls="--")      # varphi = const
    x, y = laeap_xy(az, el)
    ax.plot(x, y, marker="^", color=INK, ms=8, zorder=6)
    ax.text(x - 0.08, y + 0.12, r"$\psi = (\theta, \varphi)$", fontsize=fs - 1, ha="right", va="bottom",
            bbox=WHITE_BOX, zorder=7)
    ax.plot(0, 0, marker="+", color=MAGENTA, ms=9, mew=1.6, zorder=6)
    ax.text(0.08, -0.1, "boresight", fontsize=fs - 3, color=MAGENTA, va="top", bbox=WHITE_BOX)
    ax.text(-R2 - 0.06, 0, "left", fontsize=fs - 2, ha="right", va="center", color=TEAL)
    ax.text(R2 + 0.06, 0, "right", fontsize=fs - 2, ha="left", va="center", color=TEAL)
    ax.text(0.12, R2 + 0.04, "up", fontsize=fs - 2, ha="left", va="bottom", color=GREY)
    ax.set_xlim(-1.95, 1.95); ax.set_ylim(-1.6, 1.7)


def layout_axes(ax, lim_mm=None, fs=10, ylabel=True):
    """Axes for an array layout plotted from behind the sensor, with p_y (mm) on the page x axis, increasing to the
    left, and p_z (mm) up. Plot with ax.plot(p_y_mm, p_z_mm, ...): the axis is inverted here, so do not negate."""
    ax.set_aspect("equal")
    if lim_mm is not None:
        ax.set_xlim(lim_mm, -lim_mm)
        ax.set_ylim(-lim_mm, lim_mm)
    elif not ax.xaxis_inverted():
        ax.invert_xaxis()
    ax.set_xlabel(r"$p_y$ (mm), left $\leftarrow$", fontsize=fs)
    if ylabel:
        ax.set_ylabel(r"$p_z$ (mm)", fontsize=fs)


def scene_axes(ax, fs=10, xlabel=True, ylabel=True):
    """Axes for a scene seen from above, as in every top view of the book: x (forward) up the page, y (left) to the
    left. Plot with ax.plot(y, x, ...), i.e. the page x coordinate is y and the page y coordinate is x; the page x axis
    is inverted here so that positive y lies to the left."""
    ax.set_aspect("equal")
    if not ax.xaxis_inverted():
        ax.invert_xaxis()
    if xlabel:
        ax.set_xlabel(r"$y$ (m), left $\leftarrow$", fontsize=fs)
    if ylabel:
        ax.set_ylabel(r"$x$ (m), forward", fontsize=fs)


def triad_top(ax, y0=0.0, x0=0.0, L=0.3, lw=2.0):
    """The sensor in a top view drawn on scene_axes (data coordinates y, x): dot, x up (magenta), y to the left
    (teal)."""
    _arrow(ax, (y0, x0), (y0, x0 + L), MAGENTA, lw=lw, ms=10)
    _arrow(ax, (y0, x0), (y0 + L, x0), TEAL, lw=lw, ms=10)
    ax.plot(y0, x0, "o", color=INK, ms=4, zorder=8)
