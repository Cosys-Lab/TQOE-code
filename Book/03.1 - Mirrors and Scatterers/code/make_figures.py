"""Figures and numbers for book note 3.1, "Mirrors and Scatterers". Writes figures/*.pdf and figures/numbers.tex.

Built up from simple to complex:
  1. the message figure: a room seen from one position by one microphone, in the eRTIS band (20 to 80 kHz),
  2. roughness against wavelength: three surface profiles, the loss of the specular echo exp(-g) against the rms
     height, and the backscatter against the angle of incidence at 50 kHz (far field, Monte Carlo over profiles),
  3. the echo strength of a sphere, a plate, a corner (dihedral) and an edge, against angle and against frequency,
  4. a square plate against range: a mirror close by, a scatterer far away (Fresnel approximation),
  5. a wall panel in the eRTIS band, smooth and rough, at normal and oblique incidence, with its echo spectrum.

Physics: scalar waves, rigid surfaces (reflection coefficient 1), single scattering in the physical-optics (Kirchhoff)
approximation, plus the double bounce of a corner as an image source. Monostatic: emitter and microphone at the same
point. Amplitudes are relative to the call at 1 m from the emitter, as in Note 2: a point-like target with echo length
sigma_p (m) returns sigma_p / r^2, a mirror (an infinite plane) returns 1 / (2 r).

Walls are vertical and tall (2.5D): the integral over the height is done by stationary phase, which leaves a line
integral along the wall in the horizontal plane. For a straight wall, this gives exactly the mirror echo 1/(2r).
Physical-optics kernel per surface element dS (monostatic, rigid): (j / lambda) cos(chi) exp(-j 2 k R) / R^2 dS.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.special import fresnel

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
C = 343.0
FS = 450e3
F_LO, F_HI = 20e3, 80e3
INK = "#252D32"
LIGHT = "#c8ccd2"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
NUM = {}
RNG = np.random.default_rng(31)


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-30))


def lam(f):
    return C / f


# ------------------------------------------------------------------ rough profiles
def profile(n, dx, rms, lc, rng):
    """Gaussian random profile with rms height `rms` and Gaussian correlation exp(-x^2 / lc^2). Returns (z, dz/dx)."""
    if rms == 0:
        return np.zeros(n), np.zeros(n)
    pad = int(4 * lc / dx) + 1
    w = rng.standard_normal(n + 2 * pad)
    xk = np.arange(-pad, pad + 1) * dx
    kern = np.exp(-2 * xk ** 2 / lc ** 2)
    z = np.convolve(w, kern, mode="same")[pad:pad + n]
    z = z - z.mean()
    z = z * rms / z.std()
    return z, np.gradient(z, dx)


SURF = [  # (name, rms height delta (m), correlation length l_c (m), color)
    ("smooth", 0.0, 1.0, MAGENTA),
    ("slightly rough", 0.5e-3, 5e-3, TEAL),
    ("rough", 3e-3, 8e-3, AMBER),
]


# ------------------------------------------------------------------ 2.5D physical optics engine
class Scene:
    """Facets of vertical walls in the horizontal plane (2.5D), plus point echoes. The sensor sits at the origin of
    the world frame, with yaw gamma (rad). Two-way directivity: 1 within |theta| < 75 deg, raised-cosine to 0 at 90."""

    def __init__(self, gamma=0.0, dx=1e-3):
        self.gamma = gamma
        self.dx = dx
        self.P, self.T, self.N, self.L = [], [], [], []   # positions, tangents, (unnormalized) normals, lengths
        self.points = []                                   # (range r, amplitude at 1 Hz-independent, weight)

    def bearing(self, p):
        th = np.arctan2(p[..., 1], p[..., 0]) - self.gamma
        return (th + np.pi) % (2 * np.pi) - np.pi

    def weight(self, th):
        a = np.abs(np.degrees(th))
        return np.where(a < 75, 1.0, np.where(a < 90, 0.5 + 0.5 * np.cos(np.pi * (a - 75) / 15), 0.0))

    def wall(self, p0, p1, normal, rough=None, rng=RNG):
        """A straight wall from p0 to p1 with unit normal `normal` (pointing to the side the sensor is on).
        rough: None or (delta, l_c) for a Gaussian rough profile, displaced along the normal."""
        p0, p1, normal = map(np.asarray, (p0, p1, normal))
        length = np.linalg.norm(p1 - p0)
        t = (p1 - p0) / length
        n = int(round(length / self.dx))
        s = (np.arange(n) + 0.5) * length / n
        z, dz = profile(n, length / n, *rough, rng) if rough else (np.zeros(n), np.zeros(n))
        self.P.append(p0 + s[:, None] * t + z[:, None] * normal)
        self.T.append(t + dz[:, None] * normal)            # tangent per unit of s
        self.N.append(normal - dz[:, None] * t)            # normal times |tangent| (not normalized on purpose)
        self.L.append(np.full(n, length / n))

    def point(self, p, amp_r2, r_offset=0.0):
        """A point echo with echo length amp_r2 (m): amplitude amp_r2 / r^2 at the range |p| - r_offset."""
        p = np.asarray(p, float)
        r = np.linalg.norm(p) - r_offset
        self.points.append((r, amp_r2 / r ** 2, float(self.weight(self.bearing(p)))))

    def corner(self, p, gamma_wall=1.0):
        """Concave 90-degree corner of two tall walls: the double bounce is a mirror image of the sensor through the
        apex, with the amplitude Gamma^2 / (2 r) of a mirror (2.5D)."""
        p = np.asarray(p, float)
        r = np.linalg.norm(p)
        self.points.append((r, gamma_wall ** 2 / (2 * r), float(self.weight(self.bearing(p)))))

    def facets(self, shadow=None):
        P = np.concatenate(self.P)
        T = np.concatenate(self.T)
        N = np.concatenate(self.N)
        L = np.concatenate(self.L)
        R = np.linalg.norm(P, axis=1)
        u = -P / R[:, None]                                 # unit vector from facet to sensor
        cos_dS = np.sum(N * u, axis=1) * L                  # cos(chi) dS
        slope = np.sum(T * (P / R[:, None]), axis=1)        # dR/ds along the facet
        w = self.weight(self.bearing(P)) * (cos_dS > 0)
        if shadow is not None:
            w = w * ~shadow(P)
        keep = w > 0
        return R[keep], cos_dS[keep] * w[keep], slope[keep], L[keep]

    def spectrum(self, f, shadow=None, chunk=1500):
        """Echo transfer function H(f) at the sensor (complex, relative to the call at 1 m)."""
        R, cdS, slope, L = self.facets(shadow)
        H = np.zeros(len(f), complex)
        for i in range(0, len(R), chunk):
            r = R[i:i + chunk, None]
            lm = C / f[None, :]
            k = 2 * np.pi / lm
            ker = (1j / lm) * np.sqrt(lm * r / 2j) / r ** 2 * np.exp(-2j * k * r)
            ker = ker * np.sinc(2 * slope[i:i + chunk, None] * L[i:i + chunk, None] / lm)   # exact over the facet
            H += np.sum(cdS[i:i + chunk, None] * ker, axis=0)
        for r, a, w in self.points:
            H += w * a * np.exp(-2j * 2 * np.pi * f / C * r)
        return H


def envelope(H_of_f, n=2 ** 15):
    """Range profile: H(f) weighted by a Hann window over 20 to 80 kHz (the equalized and windowed filter of 4.1),
    positive frequencies only, inverse FFT. Normalized so that a point echo of amplitude A gives a peak of A.
    Returns (range in m, envelope magnitude)."""
    f = np.fft.rfftfreq(n, 1 / FS)
    band = (f >= F_LO) & (f <= F_HI)
    G = np.zeros_like(f)
    u = (f[band] - F_LO) / (F_HI - F_LO)
    G[band] = 0.5 - 0.5 * np.cos(2 * np.pi * u)
    Y = np.zeros(n, complex)
    Y[: len(f)][band] = G[band] * H_of_f(f[band])
    y = np.fft.ifft(Y) * n / G.sum()
    t = np.arange(n) / FS
    return C * t / 2, np.abs(y)


# ------------------------------------------------------------------ figure 1: a room seen from one position
GAMMA = np.radians(20.0)
ROOM = dict(x0=-1.2, x1=5.0, y0=-2.4, y1=1.8)
COL = dict(cx=3.8, cy=-0.8, hw=0.15)
BALL = dict(p=(2.0, 0.6), a=0.05)
ROUGH_X = (1.0, 2.0)          # rough stretch of the right wall


def room_scene(dx=1e-3):
    sc = Scene(GAMMA, dx)
    x0, x1, y0, y1 = ROOM["x0"], ROOM["x1"], ROOM["y0"], ROOM["y1"]
    sc.wall((x1, y0), (x1, y1), (-1, 0))                                   # front wall
    sc.wall((x0, y1), (x1, y1), (0, -1))                                   # left wall
    sc.wall((x0, y0), (ROUGH_X[0], y0), (0, 1))                            # right wall, smooth
    sc.wall((ROUGH_X[0], y0), (ROUGH_X[1], y0), (0, 1), rough=(SURF[2][1], SURF[2][2]))
    sc.wall((ROUGH_X[1], y0), (x1, y0), (0, 1))
    sc.wall((x0, y0), (x0, y1), (1, 0))                                    # back wall (outside the field of view)
    cx, cy, h = COL["cx"], COL["cy"], COL["hw"]
    sc.wall((cx - h, cy - h), (cx - h, cy + h), (-1, 0))                   # column, four faces, outward normals
    sc.wall((cx - h, cy + h), (cx + h, cy + h), (0, 1))
    sc.wall((cx + h, cy + h), (cx + h, cy - h), (1, 0))
    sc.wall((cx + h, cy - h), (cx - h, cy - h), (0, -1))
    sc.corner((x1, y1))
    sc.corner((x1, y0))
    sc.point(BALL["p"], BALL["a"] / 2, r_offset=BALL["a"])
    return sc


def column_shadow(P):
    """True for wall facets hidden behind the column (seen from the sensor at the origin)."""
    cx, cy, h = COL["cx"], COL["cy"], COL["hw"]
    corners = np.array([[cx - h, cy - h], [cx - h, cy + h], [cx + h, cy + h], [cx + h, cy - h]])
    ang = np.arctan2(corners[:, 1], corners[:, 0])
    a = np.arctan2(P[:, 1], P[:, 0])
    rmin = np.min(np.linalg.norm(corners, axis=1))
    inside_col = (np.abs(P[:, 0] - cx) <= h + 1e-9) & (np.abs(P[:, 1] - cy) <= h + 1e-9)
    return (a > ang.min()) & (a < ang.max()) & (np.linalg.norm(P, axis=1) > rmin + 2 * h) & ~inside_col


def fresnel_half(r, f):
    """Half-width of the first Fresnel zone of a mirror at range r (two-way path difference lambda / 2)."""
    return np.sqrt(lam(f) * r / 2)


KIND = {"1": "mirror", "5": "mirror", "6": "corner", "7": "corner", "2": "edge", "3": "ball", "4": "rough"}
KIND_COL = {"mirror": MAGENTA, "corner": TEAL, "edge": AMBER, "ball": INK, "rough": GREY}
KIND_LAB = {"mirror": "mirror patch of a wall", "corner": "corner", "edge": "edge of the column", "ball": "ball",
            "rough": "rough stretch of wall"}


def fig_message():
    sc = room_scene()
    rr, env = envelope(lambda f: sc.spectrum(f))
    x0, x1, y0, y1 = ROOM["x0"], ROOM["x1"], ROOM["y0"], ROOM["y1"]
    cx, cy, h = COL["cx"], COL["cy"], COL["hw"]

    # the echoes we label, with their ranges (geometry) and their peak levels (simulation)
    feats = [
        ("1", np.hypot(0, y1), "left wall"),
        ("2", np.hypot(cx - h, cy + h), "column edge"),
        ("3", np.hypot(*BALL["p"]) - BALL["a"], "ball"),
        ("4", None, "rough stretch"),
        ("5", x1, "front wall"),
        ("6", np.hypot(x1, y0), "corner"),
        ("7", np.hypot(x1, y1), "corner"),
    ]
    level = {}
    for lab, r, _ in feats:
        if r is None:
            continue
        m = (rr > r - 0.01) & (rr < r + 0.01)
        level[lab] = db(env[m].max())
    # rough stretch: strongest part of its diffuse echo
    rr_lo = np.hypot(ROUGH_X[0], y0)
    rr_hi = np.hypot(ROUGH_X[1], y0)
    m = (rr > rr_lo) & (rr < rr_hi)
    level["4"] = db(env[m].max())
    rough_med = db(np.median(env[m]))
    # the labels shown in the figure number the echoes in the order of their range (Fable review, 2026-11-25),
    # the internal keys stay those of the kinds above
    rng = {lab: (r if r is not None else rr[m][np.argmax(env[m])]) for lab, r, _ in feats}
    DISP = {lab: str(i + 1) for i, lab in enumerate(sorted(rng, key=rng.get))}
    print("echo numbers by range:", {lab: (DISP[lab], round(float(rng[lab]), 2)) for lab, _, _ in feats})
    # other column edges
    for nm, p in [("colB", (cx - h, cy - h))]:
        r = np.hypot(*p)
        mm = (rr > r - 0.01) & (rr < r + 0.01)
        level[nm] = db(env[mm].max())

    num("lvlLeftWall", level["1"])
    num("lvlEdge", level["2"])
    num("lvlBall", level["3"])
    num("lvlRough", level["4"])
    num("lvlRoughMed", rough_med)
    num("lvlFront", level["5"])
    num("lvlCornerR", level["6"])
    num("lvlCornerL", level["7"])
    num("mirrorLeftDb", db(1 / (2 * y1)))
    num("rLeft", y1, "{:.1f}")
    num("rFront", x1, "{:.1f}")
    num("rBall", np.hypot(*BALL["p"]) - BALL["a"], "{:.2f}")
    num("ballA", BALL["a"] * 100, "{:.0f}")
    num("colSideCm", 2 * h * 100, "{:.0f}")
    num("yawDeg", np.degrees(GAMMA), "{:.0f}")
    num("roomW", y1 - y0, "{:.1f}")
    num("roomL", x1 - x0, "{:.1f}")
    num("rRight", -y0, "{:.1f}")
    num("roughLen", ROUGH_X[1] - ROUGH_X[0], "{:.0f}")

    # Fresnel patches and the share of the wall in view that returns a specular echo
    f0 = 50e3
    bL = fresnel_half(y1, f0)
    bF = fresnel_half(x1, f0)
    num("fzLeftCm", 2 * bL * 100, "{:.0f}")
    num("fzFrontCm", 2 * bF * 100, "{:.0f}")
    walls = Scene(GAMMA, 1e-2)
    walls.wall((x1, y0), (x1, y1), (-1, 0))
    walls.wall((x0, y1), (x1, y1), (0, -1))
    walls.wall((x0, y0), (x1, y0), (0, 1))
    wall_len = walls.facets()[3].sum()             # length of room wall inside the field of view
    share = 2 * (bL + bF) / wall_len
    num("wallInView", wall_len, "{:.0f}")
    num("specShare", 100 * share, "{:.0f}")

    fig, (a, b) = plt.subplots(1, 2, figsize=(5.8, 2.75), gridspec_kw=dict(width_ratios=[1.0, 1.45]))
    # a) top view, x_w up the page, y_w to the left
    def P(x, y):
        return -np.asarray(y), np.asarray(x)

    for (xa, ya), (xb, yb) in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
        a.plot(*P([xa, xb], [ya, yb]), color=GREY, lw=1.2)
    # rough stretch
    xs = np.linspace(*ROUGH_X, 60)
    a.plot(*P(xs, y0 + 0.05 * (np.arange(60) % 2)), color=INK, lw=0.8)
    # column and ball
    sq = np.array([[cx - h, cy - h], [cx - h, cy + h], [cx + h, cy + h], [cx + h, cy - h], [cx - h, cy - h]])
    a.fill(*P(sq[:, 0], sq[:, 1]), color=LIGHT, ec=INK, lw=0.8)
    a.add_patch(plt.Circle(P(*BALL["p"]), BALL["a"], color=INK))
    # specular rays to the right wall: they leave, they do not come back
    for xw in [0.8, 2.6, 3.6, 4.4]:
        hit = np.array([xw, y0])
        out = hit + 0.9 * np.array([xw, -y0]) / np.hypot(xw, y0)
        a.plot(*P([0, hit[0]], [0, hit[1]]), color=LIGHT, lw=0.8, zorder=1)
        a.annotate("", xy=P(*out), xytext=P(*hit), arrowprops=dict(arrowstyle="->", color=GREY, lw=0.8))
    # Fresnel patches that return the mirror echoes (to scale)
    a.plot(*P([-bL, bL], [y1, y1]), color=MAGENTA, lw=5, solid_capstyle="butt", zorder=4)
    a.plot(*P([x1, x1], [-bF, bF]), color=MAGENTA, lw=5, solid_capstyle="butt", zorder=4)
    # the points that return the other echoes, in the colour of their kind
    for (xx, yy), k in (((x1, y0), "6"), ((x1, y1), "7"), ((cx - h, cy + h), "2")):
        a.plot(*P(xx, yy), "o", color=KIND_COL[KIND[k]], ms=7, zorder=5)
    a.plot(*P(xs, y0 + 0.05 * (np.arange(60) % 2)), color=GREY, lw=2.0, zorder=4)
    a.plot(*P([0, 0], [0, y1]), color=MAGENTA, lw=0.8, ls=":")
    a.plot(*P([0, x1], [0, 0]), color=MAGENTA, lw=0.8, ls=":")
    # field of view
    for s in (-1, 1):
        th = GAMMA + s * np.pi / 2
        a.plot(*P([0, 1.1 * np.cos(th)], [0, 1.1 * np.sin(th)]), color=GREY, lw=0.6, ls="--")
    # sensor triad (x magenta, y teal), rotated by the yaw
    ex = 0.55 * np.array([np.cos(GAMMA), np.sin(GAMMA)])
    ey = 0.55 * np.array([-np.sin(GAMMA), np.cos(GAMMA)])
    a.annotate("", xy=P(*ex), xytext=P(0, 0), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.4))
    a.annotate("", xy=P(*ey), xytext=P(0, 0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4))
    a.plot(*P(0, 0), "o", color=INK, ms=4)
    # labels
    lab_pos = {"1": (0.0, y1 - 0.25), "2": (cx - h - 0.25, cy + h + 0.15), "3": (BALL["p"][0], BALL["p"][1] + 0.25),
               "4": (np.mean(ROUGH_X), y0 + 0.3), "5": (x1 - 0.25, 0.0), "6": (x1 - 0.25, y0 + 0.2),
               "7": (x1 - 0.25, y1 - 0.2)}
    for k, (xx, yy) in lab_pos.items():
        col = KIND_COL[KIND[k]]
        a.text(*P(xx, yy), DISP[k], fontsize=7.5, ha="center", va="center", color=col, fontweight="bold",
               bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=col, lw=1.0))
    a.set_aspect("equal")
    a.set_xlim(-y1 - 0.2, -y0 + 0.2)
    a.set_ylim(x0 - 0.2, x1 + 0.2)
    a.set_xlabel(r"$y_w$ (m)")
    a.set_ylabel(r"$x_w$ (m)")
    a.set_xticks([-1, 0, 1, 2])
    a.set_xticklabels(["1", "0", "-1", "-2"])
    a.set_title("a) A Room, Top View", fontsize=10)
    a.grid(False)

    # b) the range profile of one microphone
    m = (rr > 0.5) & (rr < 6.0)
    b.plot(rr[m], db(env[m]), color=LIGHT, lw=0.7)
    for lab, r, _ in feats:
        col = KIND_COL[KIND[lab]]
        w = ((rr > rr_lo) & (rr < rr_hi)) if r is None else ((rr > r - 0.06) & (rr < r + 0.06))
        b.plot(rr[w], db(env[w]), color=col, lw=1.0)
        rx = r if r is not None else rr[(rr > rr_lo) & (rr < rr_hi)][np.argmax(env[(rr > rr_lo) & (rr < rr_hi)])]
        b.text(rx, level[lab] + 4, DISP[lab], fontsize=7.5, ha="center", va="bottom", color=col, fontweight="bold",
               bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec=col, lw=0.9))
    b.set_xlim(0.5, 6.0)
    b.set_ylim(-90, 0)
    b.set_xlabel(r"Range $r$ (m)")
    b.set_ylabel("Echo level (dB re 1 m)")
    b.set_title("b) Echo Level at One Microphone", fontsize=10)
    kinds = ["mirror", "corner", "edge", "ball", "rough"]
    hand = [Line2D([], [], color=KIND_COL[k], lw=5 if k == "mirror" else 0, marker="o" if k != "mirror" else None,
                   ms=5) for k in kinds] + [Line2D([], [], color=GREY, lw=0.8, marker=">", ms=4)]
    fig.tight_layout(w_pad=1.0)
    fig.canvas.draw()                                         # the legend right under the axis labels, not far below
    r = fig.canvas.get_renderer()
    y = min(ax.get_tightbbox(r).y0 for ax in (a, b)) / fig.bbox.height
    fig.legend(hand, [KIND_LAB[k] for k in kinds] + ["ray reflected away"],
               loc="upper center", bbox_to_anchor=(0.5, y), ncol=3, **LEG)
    fig.savefig(FIG / "message.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ figure 2: roughness against wavelength
def far_backscatter(z, dz, dx, f, chi):
    """Far-field monostatic physical-optics backscatter of a 1D profile (2.5D, per unit height), complex amplitude
    up to a common factor, against the incidence angle chi (rad, from the mean normal)."""
    k = 2 * np.pi * f / C
    x = (np.arange(len(z)) - len(z) / 2) * dx
    out = np.zeros(len(chi), complex)
    for i, c in enumerate(chi):
        out[i] = np.sum((np.cos(c) - dz * np.sin(c)) * np.exp(2j * k * (x * np.sin(c) + z * np.cos(c)))) * dx
    return out


def fig_roughness():
    fig, ax = plt.subplots(1, 3, figsize=(5.7, 2.35), gridspec_kw=dict(width_ratios=[1.25, 1.0, 1.1]))
    # a) profiles
    dx = 0.1e-3
    x = np.arange(int(0.1 / dx)) * dx
    rng = np.random.default_rng(7)
    for i, (name, rms, lc, col) in enumerate(SURF):
        z, _ = profile(len(x), dx, rms, lc, rng)
        ax[0].plot(x * 100, z * 1e3 - 8 * i, color=col, lw=0.9, label=name)
        ax[0].text(10.4, -8 * i, name, fontsize=8, va="center", ha="left", color=col)
    # the profiles are stacked 8 mm apart: no height ticks (they all read 0), a scale bar instead
    ax[0].plot([1.0, 1.0], [3.0, 5.0], color=INK, lw=1.5, solid_capstyle="butt")
    ax[0].text(1.4, 4.0, "2 mm", fontsize=8, va="center", ha="left", color=INK)
    ax[0].set_xlabel(r"Position along the wall (cm)")
    ax[0].set_ylabel("Surface height (stacked)")
    ax[0].set_yticks([])
    ax[0].set_ylim(-24, 7)
    ax[0].set_xlim(0, 17.5)
    ax[0].set_xticks([0, 5, 10])
    ax[0].set_title("a) Three Surfaces", fontsize=10)

    # b) loss of the specular (coherent) echo at normal incidence against rms height
    d = np.linspace(0, 3e-3, 300)
    for f, ls, xt in [(20e3, "-", 1.9), (50e3, "--", 1.05), (80e3, ":", 0.42)]:
        g = (2 * 2 * np.pi / lam(f) * d) ** 2
        ax[1].plot(d * 1e3, 10 * np.log10(np.exp(-g)), color=INK, ls=ls, lw=1.0, label=f"{f / 1e3:.0f} kHz")
        dR = lam(f) / 8
        ax[1].plot(dR * 1e3, 10 * np.log10(np.exp(-(np.pi / 2) ** 2)), "o", color=INK, ms=4, mfc="white")
    ax[1].set_ylim(-30, 1)
    ax[1].legend(loc="lower right", bbox_to_anchor=(1.02, 0.0), handlelength=1.3, labelspacing=0.15,
                 borderaxespad=0.2, frameon=False)
    ax[1].set_xlim(0, 3)
    ax[1].set_xlabel(r"Rms height $\delta$ (mm)")
    ax[1].set_ylabel("Specular echo (dB)")
    ax[1].set_title("b) Loss of the Mirror Echo", fontsize=10)
    for f in (20e3, 50e3, 80e3):
        num({20e3: "lamTwenty", 50e3: "lamFifty", 80e3: "lamEighty"}[f], lam(f) * 1e3, "{:.1f}")
        num({20e3: "rayTwenty", 50e3: "rayFifty", 80e3: "rayEighty"}[f], lam(f) / 8 * 1e3, "{:.1f}")
    num("rayLossDb", 10 * np.log10(np.exp(-(np.pi / 2) ** 2)), "{:.0f}")
    for f, nm in [(20e3, "slTwenty"), (80e3, "slEighty")]:
        g = (2 * 2 * np.pi / lam(f) * SURF[1][1]) ** 2
        num(nm, -10 * np.log10(np.exp(-g)), "{:.1f}")
    for f, nm in [(20e3, "rTwenty"), (80e3, "rEighty")]:
        g = (2 * 2 * np.pi / lam(f) * SURF[2][1]) ** 2
        num(nm, -10 * np.log10(np.exp(-g)), "{:.0f}")
    num("slDelta", SURF[1][1] * 1e3, "{:.1f}")
    num("slLc", SURF[1][2] * 1e3, "{:.0f}")
    num("rDelta", SURF[2][1] * 1e3, "{:.0f}")
    num("rLc", SURF[2][2] * 1e3, "{:.0f}")
    num("slSlope", np.degrees(np.arctan(np.sqrt(2) * SURF[1][1] / SURF[1][2])), "{:.0f}")
    num("rSlope", np.degrees(np.arctan(np.sqrt(2) * SURF[2][1] / SURF[2][2])), "{:.0f}")

    # c) backscatter against the angle of incidence, 50 kHz, panel of 1 m, Monte Carlo over profiles
    f = 50e3
    W = 1.0
    dx = 0.25e-3
    n = int(W / dx)
    chi = np.radians(np.arange(0, 85.01, 0.25))
    rng = np.random.default_rng(11)
    ref = None
    curves = {}
    for name, rms, lc, col in SURF:
        reps = 1 if rms == 0 else 40
        I = np.zeros(len(chi))
        for _ in range(reps):
            z, dz = profile(n, dx, rms, lc, rng)
            I += np.abs(far_backscatter(z, dz, dx, f, chi)) ** 2
        I /= reps
        if ref is None:
            ref = I[0]
        curves[name] = 10 * np.log10(I / ref)
        ax[2].plot(np.degrees(chi), curves[name], color=col, lw=0.9, label=name)
    i40 = np.argmin(np.abs(np.degrees(chi) - 40))
    lam_c = np.cos(chi) ** 2
    lam_c = 10 * np.log10(lam_c / lam_c[i40]) + curves["rough"][i40]
    ax[2].plot(np.degrees(chi), lam_c, color=GREY, ls="--", lw=1.0, label=r"Lambert, $\cos^2\vartheta$")
    ax[2].set_ylim(-80, 5)
    ax[2].set_xlim(0, 85)
    ax[2].set_xlabel(r"Angle of incidence $\vartheta$ ($^\circ$)")
    ax[2].set_ylabel("Backscatter (dB re mirror)")
    ax[2].set_title("c) Backscatter at 50 kHz", fontsize=10)
    i30 = np.argmin(np.abs(np.degrees(chi) - 30))
    sm = 10 * np.log10(np.convolve(10 ** (curves["smooth"] / 10), np.ones(9) / 9, mode="same"))
    num("bsSmoothThirty", sm[i30])
    num("bsSlThirty", curves["slightly rough"][i30])
    num("bsRThirty", curves["rough"][i30])
    num("bsRZero", curves["rough"][0])
    num("panelW", W, "{:.0f}")
    num("lobeSmoothDeg", np.degrees(np.arcsin(lam(f) / (2 * W))), "{:.1f}")

    hand = [Line2D([], [], color=c, lw=1.5) for _, _, _, c in SURF] + [Line2D([], [], color=GREY, ls="--")]
    labs = [f"{nm} surface" for nm, _, _, _ in SURF] + [r"Lambert, $\cos^2\vartheta$ (c)"]
    hand.append(Line2D([], [], color=INK, ls="none", marker="o", mfc="white", ms=4))
    labs.append(r"Rayleigh limit $\delta = \lambda/8$ (b)")
    fig.tight_layout(w_pad=0.8)
    fig.legend(hand, labs, loc="upper center", bbox_to_anchor=(0.5, 0.05), ncol=3, **LEG)
    fig.savefig(FIG / "roughness.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ figure 3: echo strength of simple shapes
SH = dict(a=0.10, b=0.20, h=0.20, at=0.20, chi_edge=30.0, a_cyl=0.02)


def ts_plate(chi, f, b=SH["b"], h=SH["h"]):
    """Echo length (m) of a rigid rectangular plate b x h, rotated by chi about its h side, far field, PO."""
    lm = lam(f)
    return b * h / lm * np.abs(np.cos(chi) * np.sinc(2 * b * np.sin(chi) / lm))


def ts_dihedral(chi, f, b=SH["b"], h=SH["h"]):
    """Echo length (m) of a 90-degree dihedral with two b x h faces, rotated by chi in the plane of the fold,
    chi = 0 on the bisector. Double bounce (geometric optics, effective width 2 b sin(45 deg - |chi|)) plus the
    single-bounce specular lobes of the two faces, added in power."""
    lm = lam(f)
    dbl = h * 2 * b * np.clip(np.sin(np.pi / 4 - np.abs(chi)), 0, None) / lm
    f1 = ts_plate(chi - np.pi / 4, f, b, h)
    f2 = ts_plate(chi + np.pi / 4, f, b, h)
    return np.sqrt(dbl ** 2 + f1 ** 2 + f2 ** 2)


def ts_edge(chi, h=SH["h"]):
    """Echo length (m) of one straight edge of length h, seen broadside, with the face at chi from normal (PO)."""
    return h / (4 * np.pi) / np.tan(chi)


def fig_shapes():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.1))
    f0 = 50e3
    chi = np.radians(np.linspace(0.02, 85, 4000))
    TS = lambda s: 20 * np.log10(np.maximum(s, 1e-12))  # noqa: E731
    a.plot(np.degrees(chi), TS(ts_dihedral(chi, f0)), color=MAGENTA, lw=0.9, label="corner (dihedral)")
    a.plot(np.degrees(chi), TS(ts_plate(chi, f0)), color=TEAL, lw=0.7, label="plate")
    a.plot(np.degrees(chi), TS(np.full_like(chi, SH["a"] / 2)), color=AMBER, lw=1.2, label="sphere")
    ch2 = np.radians(np.linspace(3, 85, 300))
    a.plot(np.degrees(ch2), TS(ts_edge(ch2)), color=GREY, lw=1.2, ls="--", label="one edge")
    a.set_xlim(0, 85)
    a.set_ylim(-60, 25)
    a.set_xlabel(r"Rotation from the best direction $\vartheta$ ($^\circ$)")
    a.set_ylabel(r"Target strength TS (dB)")
    a.set_title("a) Against Angle, at 50 kHz", fontsize=10)

    f = np.linspace(F_LO, F_HI, 200)
    b.plot(f / 1e3, TS(ts_dihedral(0.0, f)), color=MAGENTA, label="corner (dihedral)")
    b.plot(f / 1e3, TS(ts_plate(0.0, f)), color=TEAL, label="plate")
    b.plot(f / 1e3, TS(np.full_like(f, SH["a"] / 2)), color=AMBER, lw=1.2, label="sphere")
    b.plot(f / 1e3, TS(np.full_like(f, ts_edge(np.radians(SH["chi_edge"])))), color=GREY, lw=1.2, ls="--",
           label="one edge")
    b.set_xlim(20, 80)
    b.set_ylim(-60, 25)
    b.set_xlabel(r"Frequency $f$ (kHz)")
    b.set_ylabel(r"Target strength TS (dB)")
    b.set_title("b) Against Frequency, Best Direction", fontsize=10)
    fig.tight_layout()
    hh = a.get_legend_handles_labels()
    fig.legend(*hh, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, **LEG)
    print_lines(fig).savefig(FIG / "shapes.pdf")
    plt.close(fig)

    # numbers for the text and the table (50 kHz, best direction)
    l0 = lam(f0)
    num("shA", SH["a"] * 100, "{:.0f}")
    num("kaSphere", 2 * np.pi * SH["a"] / lam(20e3), "{:.0f}")
    num("kaBall", 2 * np.pi * BALL["a"] / lam(20e3), "{:.0f}")
    num("edgeLobeDeg", np.degrees(np.arcsin(l0 / (2 * SH["h"]))), "{:.1f}")
    num("shB", SH["b"] * 100, "{:.0f}")
    num("shChiEdge", SH["chi_edge"], "{:.0f}")
    num("shACyl", SH["a_cyl"] * 100, "{:.0f}")
    num("tsSphere", TS(SH["a"] / 2), "{:.0f}")
    num("tsPlate", TS(SH["b"] * SH["h"] / l0), "{:.0f}")
    num("tsDihedral", TS(np.sqrt(2) * SH["b"] * SH["h"] / l0), "{:.0f}")
    num("tsTrihedral", TS(np.sqrt(3) * SH["at"] ** 2 / l0), "{:.0f}")
    num("tsEdge", TS(ts_edge(np.radians(SH["chi_edge"]))), "{:.0f}")
    num("tsCyl", TS(SH["h"] * np.sqrt(SH["a_cyl"] / (2 * l0))), "{:.0f}")
    num("tsPlateTwenty", TS(SH["b"] * SH["h"] / lam(20e3)), "{:.0f}")
    num("tsPlateEighty", TS(SH["b"] * SH["h"] / lam(80e3)), "{:.0f}")
    num("plateLobeDeg", np.degrees(np.arcsin(l0 / (2 * SH["b"]))), "{:.1f}")
    num("plateLobeTwenty", np.degrees(np.arcsin(lam(20e3) / (2 * SH["b"]))), "{:.1f}")
    num("plateLobeEighty", np.degrees(np.arcsin(lam(80e3) / (2 * SH["b"]))), "{:.1f}")
    num("plateMinusSphere", TS(SH["b"] * SH["h"] / l0) - TS(SH["a"] / 2), "{:.0f}")
    # where the dihedral stays within 6 dB of its peak
    c = np.radians(np.linspace(0, 44.9, 2000))
    dd = TS(ts_dihedral(c, f0))
    num("dihedralSixDeg", np.degrees(c[np.argmax(dd < dd[0] - 6)]), "{:.0f}")
    pl = TS(ts_plate(np.radians(10.0), f0))
    num("plateAtTen", pl, "{:.0f}")
    num("edgeAtTen", TS(ts_edge(np.radians(10.0))), "{:.0f}")


# ------------------------------------------------------------------ figure 4: a plate against range
def plate_vs_range(r, f, b, h):
    """Echo amplitude of a square plate b x h at normal incidence, Fresnel approximation of the PO integral."""
    k = 2 * np.pi * f / C

    def F(side):
        T = (side / 2) * np.sqrt(2 * k / (np.pi * r))
        S, Cf = fresnel(T)
        return 2 * np.sqrt(np.pi * r / (2 * k)) * (Cf - 1j * S)
    return np.abs(F(b) * F(h) / (lam(f) * r ** 2))


def fig_plate_range():
    fig, ax = plt.subplots(figsize=(3.15, 2.4))
    f0 = 50e3
    r = np.logspace(np.log10(0.3), np.log10(40), 1500)
    ax.plot(r, db(1 / (2 * r)), color=INK, ls="--", lw=1.0, label=r"mirror, $1/(2r)$")
    for side, col in [(0.5, MAGENTA), (0.2, TEAL), (0.05, AMBER)]:
        ax.plot(r, db(plate_vs_range(r, f0, side, side)), color=col, lw=1.0, label=f"plate {side * 100:.0f} cm")
        ax.plot(r, db(side * side / (lam(f0) * r ** 2)), color=col, lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_ylim(-80, 5)
    ax.set_xlim(0.3, 40)
    ax.set_xlabel(r"Range $r$ (m)")
    ax.set_ylabel("Echo level (dB re 1 m)")
    ax.legend(loc="lower left", ncol=1, **LEG)
    fig.tight_layout()
    fig.savefig(FIG / "plate_range.pdf")
    plt.close(fig)
    l0 = lam(f0)
    num("rTransTwenty", 2 * 0.2 * 0.2 / l0, "{:.0f}")
    num("rTransFive", 2 * 0.05 * 0.05 / l0, "{:.1f}")
    num("rTransFifty", 2 * 0.5 * 0.5 / l0, "{:.0f}")
    num("rTransTwentyLo", 2 * 0.2 * 0.2 / lam(20e3), "{:.0f}")


# ------------------------------------------------------------------ figure 5: a wall panel in the eRTIS band
def panel_scene(chi_deg, rms, lc, rng, W=1.5, r0=2.0):
    """A tall wall panel of width W, its center at range r0 straight ahead, rotated by chi about the vertical."""
    sc = Scene(0.0, 1e-3)
    c = np.radians(chi_deg)
    t = np.array([-np.sin(c), np.cos(c)])          # along the panel
    n = np.array([-np.cos(c), -np.sin(c)])         # towards the sensor
    p0 = np.array([r0, 0]) - W / 2 * t
    p1 = np.array([r0, 0]) + W / 2 * t
    sc.wall(p0, p1, n, rough=(rms, lc) if rms > 0 else None, rng=rng)
    return sc


def fig_band():
    fig, ax2 = plt.subplots(1, 2, figsize=(5.7, 2.4))
    ax = [ax2[0], ax2[1], None]          # c) is computed for the numbers of the text, but no longer drawn
    f = np.linspace(F_LO, F_HI, 241)
    peak = {}
    for name, rms, lc, col in SURF[::-1]:          # rough first, so that the smooth wall is drawn on top
        for j, chi in enumerate([0.0, 30.0]):
            sc = panel_scene(chi, rms, lc, np.random.default_rng(5))
            rr, env = envelope(lambda ff: sc.spectrum(ff))
            m = (rr > 1.4) & (rr < 2.8)
            if name != "slightly rough":          # the figure shows the two extremes only
                ax[j].plot(rr[m], db(env[m]), color=col, lw=0.9, label=f"{name} wall")
            if chi == 0:
                peak[name] = db(env[(rr > 1.98) & (rr < 2.02)].max())
            else:
                m2 = (rr > 1.6) & (rr < 2.4)
                peak[name + "30"] = db(np.median(env[m2]))
                peak[name + "30max"] = db(env[m2].max())
        # c) the coherent (mean) echo over many walls with the same statistics, and the mean power
        reps = 1 if rms == 0 else NREP
        Hs = np.array([panel_scene(0.0, rms, lc, np.random.default_rng(100 + q)).spectrum(f) for q in range(reps)])
        coh = np.abs(Hs.mean(axis=0)) * 4                 # relative to the mirror echo 1/(2 r) at r = 2 m
        inc = np.sqrt(np.mean(np.abs(Hs) ** 2, axis=0)) * 4
        if rms > 0:
            peak[name + "inc"] = np.mean(db(inc))
    for j, t in enumerate(["a) Panel Facing the Sensor", r"b) Panel Turned by 30$^\circ$"]):
        ax[j].set_xlim(1.4, 2.8)
        ax[j].set_ylim(-90, 0)
        ax[j].set_xlabel(r"Range $r$ (m)")
        ax[j].set_ylabel("Echo level (dB re 1 m)")
        ax[j].set_title(t, fontsize=10)
    h = ax[0].get_legend_handles_labels()
    ax[0].legend(h[0][::-1], h[1][::-1], loc="upper right", borderaxespad=0.2, **LEG)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(FIG / "band.pdf")
    plt.close(fig)
    num("bandSmooth", peak["smooth"])
    num("bandSl", peak["slightly rough"])
    num("bandR", peak["rough"])
    num("bandRThirty", peak["rough30"])
    num("bandRThirtyMax", peak["rough30max"])
    num("bandSlThirty", peak["slightly rough30"])
    num("bandSmoothThirty", peak["smooth30"])
    num("bandSmoothThirtyMax", peak["smooth30max"])
    num("bandRInc", -peak["roughinc"])
    num("bandRPeakDrop", peak["smooth"] - peak["rough"])      # the rough panel's peak below the mirror peak
    num("nRep", NREP)
    num("mirrorTwo", db(1 / 4))
    num("panelWm", 1.5, "{:.1f}")


NREP = 40


def write_numbers():
    with open(FIG / "numbers.tex", "w", encoding="utf-8") as fh:
        fh.write("% generated by code/make_figures.py, do not edit\n")
        for k, v in NUM.items():
            v = r"\ensuremath{-}" + v[1:] if v.startswith("-") else v
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    fig_roughness()
    fig_shapes()
    fig_plate_range()
    fig_band()
    fig_message()
    write_numbers()


if __name__ == "__main__":
    main()
