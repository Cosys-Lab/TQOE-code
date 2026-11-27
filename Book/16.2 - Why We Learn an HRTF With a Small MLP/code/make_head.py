"""Figure: the head of Phyllostomus discolor with its coordinate systems.

Panel a: front view, with the ears and the nostrils (the emitter) marked.
Panel b: oblique view with the head frame (x forward, y left, z up, origin between the ears) and one direction
u(psi), with its azimuth theta (in the horizontal plane, positive to the left) and elevation phi (up from it).

The mesh is the dataset mesh of the Bat ERTF Meshes project (in the pose of the HRTF, De Mey et al. 2008), rendered
with the flat-shaded painter's algorithm of that project's fig_meshes.py. Writes figures/head.pdf.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

HERE = Path(__file__).resolve().parents[1]                     # the topic folder (scripts live in code/)
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import GREY, MAGENTA, TEAL, apply  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402

INK = "#252D32"
HALO = [pe.withStroke(linewidth=3, foreground="white")]       # labels stay legible over the mesh

LIGHT = np.array([0.35, 0.45, 0.82])
AZ_U, EL_U = 45.0, 30.0          # the example direction, degrees


def load_stl(path):
    """Binary STL -> vertices [3F, 3] (m), faces [F, 3]."""
    raw = Path(path).read_bytes()
    n = int(np.frombuffer(raw[80:84], np.uint32)[0])
    rec = np.frombuffer(raw[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    v = rec["v"].reshape(-1, 3).astype(float)
    return v, np.arange(3 * n).reshape(n, 3)


def view(az_deg, el_deg):
    """Rotation: head frame -> screen (x right, y up, z towards the viewer), camera at azimuth/elevation."""
    a, e = np.radians(az_deg), np.radians(el_deg)
    d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])      # towards the camera
    right = np.cross([0, 0, 1.0], d); right /= np.linalg.norm(right)
    up = np.cross(d, right)
    return np.stack([right, up, d])


def draw_head(ax, v, faces, R, alpha=1.0):
    p = v @ R.T * 1e3                                                              # m -> mm, screen frame
    tri = p[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    vis = n[:, 2] > 0
    o = np.argsort(tri[vis][:, :, 2].mean(1))
    shade = 0.30 + 0.70 * np.clip(n[vis][o] @ (LIGHT / np.linalg.norm(LIGHT)), 0, 1)
    ax.add_collection(PolyCollection(tri[vis][o][:, :, :2], facecolors=plt.cm.Greys_r(0.15 + 0.75 * shade),
                                     edgecolors="none", rasterized=True, alpha=alpha))
    return p


def arrow(ax, R, a, b, color, lw=1.6, label=None, off=(0, 0), **kw):
    pa, pb = (np.asarray(a) @ R.T)[:2], (np.asarray(b) @ R.T)[:2]
    ax.annotate("", pb, pa, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0,
                                            mutation_scale=13), annotation_clip=False, zorder=6)
    if label:
        ax.text(pb[0] + off[0], pb[1] + off[1], label, color=color, ha="center", va="center", zorder=7,
                path_effects=HALO, **kw)


def main():
    apply()
    v, faces = load_stl(HERE / "data" / "Phyllostomus_discolor.stl")
    lm = json.loads((HERE / "data" / "pdisc_landmarks.json").read_text())
    origin = 0.5 * (np.array(lm["ear_left"]) + np.array(lm["ear_right"]))
    v = v - origin                                                                  # origin between the ears
    marks = {k: (np.array(lm[k]) - origin) for k in ("ear_left", "ear_right")}
    nostrils = [np.array(p) - origin for p in lm["nostrils"]]

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.4), gridspec_kw=dict(wspace=0.05))

    # a) front view
    ax = axs[0]
    R = view(0, 0)
    p = draw_head(ax, v, faces, R)
    for k, q in marks.items():
        s = q @ R.T * 1e3
        ax.plot(s[0], s[1], "o", color=TEAL, ms=7, mew=1.6, mfc="none")
    for q in nostrils:
        s = q @ R.T * 1e3
        ax.plot(s[0], s[1], "o", color=MAGENTA, ms=5, mew=1.4, mfc="none")
    sL = marks["ear_left"] @ R.T * 1e3
    ax.annotate("left ear", sL[:2], (sL[0] + 9, sL[1] + 12), color=TEAL, ha="left",
                arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8, shrinkB=4))
    sR = marks["ear_right"] @ R.T * 1e3
    ax.annotate("right ear", sR[:2], (sR[0] - 9, sR[1] + 12), color=TEAL, ha="right",
                arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8, shrinkB=4))
    sn = nostrils[0] @ R.T * 1e3
    ax.annotate("nostrils", sn[:2], (sn[0] + 12, sn[1] - 8), color=MAGENTA, ha="left", va="top",
                arrowprops=dict(arrowstyle="-", color=MAGENTA, lw=0.8, shrinkB=3))
    x0, y0 = p[:, 0].min(), p[:, 1].min()
    ax.plot([x0, x0 + 10], [y0 - 3, y0 - 3], "k-", lw=1.2)
    ax.text(x0 + 5, y0 - 4.5, "10 mm", ha="center", va="top")
    ax.set_title("a) Front View", loc="left")

    # b) oblique view, head frame and one direction
    ax = axs[1]
    R = view(-30, 22)
    # Jan, 16.2 v3: "dont love the coordinate systems visually": the frame in the colors of chapter 0.5 (x magenta,
    # y teal, z grey, the direction in ink), a lighter mesh behind it, labels with a white halo
    ph = draw_head(ax, v, faces, R, alpha=0.3)                                      # mm from here on
    L = 30.0
    arrow(ax, R, [0, 0, 0], [L, 0, 0], MAGENTA, lw=2.0, label=r"$x$", off=(-1, -3.5), fontsize=12)
    arrow(ax, R, [0, 0, 0], [0, L, 0], TEAL, lw=2.0, label=r"$y$", off=(3.5, -1), fontsize=12)
    arrow(ax, R, [0, 0, 0], [0, 0, L * 0.8], GREY, lw=2.0, label=r"$z$", off=(0, 3), fontsize=12)
    a, e = np.radians(AZ_U), np.radians(EL_U)
    u = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    uh = np.array([np.cos(a), np.sin(a), 0.0])
    Lu = 32.0
    arrow(ax, R, [0, 0, 0], Lu * u, INK, lw=1.6, label=r"$\vec{u}(\psi)$", off=(2, 4))
    q = (np.array([Lu * np.cos(e) * uh, Lu * u]) @ R.T)                             # drop line to the plane
    ax.plot(q[:, 0], q[:, 1], ":", color=INK, lw=0.9)
    q = (np.array([[0, 0, 0], Lu * np.cos(e) * uh]) @ R.T)
    ax.plot(q[:, 0], q[:, 1], ":", color=INK, lw=0.9)
    t = np.linspace(0, a, 30)                                                       # azimuth arc
    arc = (np.stack([np.cos(t), np.sin(t), 0 * t], 1) * 14) @ R.T
    ax.plot(arc[:, 0], arc[:, 1], color=INK, lw=1.1)
    m = (np.array([np.cos(a / 2), np.sin(a / 2), 0]) * 18) @ R.T
    ax.text(m[0], m[1], r"$\theta$", color=INK, ha="center", va="center", path_effects=HALO)
    t = np.linspace(0, e, 30)                                                       # elevation arc
    arc = (np.cos(t)[:, None] * uh + np.sin(t)[:, None] * np.array([0, 0, 1.0])) * 22 @ R.T
    ax.plot(arc[:, 0], arc[:, 1], color=INK, lw=1.1)
    m = ((np.cos(e / 2) * uh + np.sin(e / 2) * np.array([0, 0, 1.0])) * 17.5) @ R.T
    ax.text(m[0], m[1], r"$\varphi$", color=INK, ha="center", va="center", path_effects=HALO)
    o0 = np.zeros(3) @ R.T
    ax.plot(o0[0], o0[1], "o", color=INK, ms=4, zorder=8)                           # origin, between the ears
    tips = np.array([[L, 0, 0], [0, L, 0], [0, 0, L * 0.8], Lu * u]) @ R.T
    pts = np.vstack([ph[:, :2], tips[:, :2]])
    ax.set_xlim(pts[:, 0].min() - 8, pts[:, 0].max() + 12); ax.set_ylim(pts[:, 1].min() - 4, pts[:, 1].max() + 6)
    ax.set_title(r"b) Head Frame and Direction $\psi = (\theta, \varphi)$", loc="left")

    for ax in axs:
        ax.set_aspect("equal"); ax.axis("off")
    axs[0].autoscale_view()
    fig.savefig(HERE / "figures" / "head.pdf")
    fig.savefig(HERE / "figures" / "head.png", dpi=150)


if __name__ == "__main__":
    main()
