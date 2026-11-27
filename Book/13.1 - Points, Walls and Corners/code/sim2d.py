"""A minimal 2D echo model: which echoes a sonar at position t receives from points, walls, corners and cylinders.

Geometry in a top view, in the world frame (x_w along the corridor, y_w to the left, the code calls the sensor position
p and the coordinates x, y). The sensor faces +x_w (heading gamma = 0), so its own frame (x forward, y to the left) is parallel to the
world frame. It is eRTIS-like: a planar microphone array with a frontal field of view, |theta| <= 90 deg, the
bearing theta (the azimuth) measured from +x, positive to the left. Its image P(r, theta) is range x azimuth, after
matched filtering and delay-and-sum beamforming. Every echo is an apparent point (r, theta) with an amplitude A:

  point      at q, strength sigma_p:    r = |q - t|,                     A = sigma_p / r^2     (scatters everywhere)
  wall       segment, mirror:           r = distance to the foot point,  A = Gamma / (2 r)    (image source at 2r)
             only if the foot of the perpendicular lies on the segment
  corner     concave 90 deg, apex q_C:  r = |q_C - t|,                   A = Gamma^2 / (2 r)  (double bounce: image
             only if t lies in front of both walls                                            source at 2 q_C - t)
  cylinder   center q_P, radius a:      r = |q_P - t| - a,               A = sqrt(a / (r + a)) / (2 r)
             (glint on the side facing the sensor: a flat mirror vertically, a convex one horizontally)

Point-spread function: a Gaussian in range (matched filter of a broadband call) times the broadband delay-and-sum
beam pattern of a Hann-tapered 10 cm aperture in bearing, constant in sin(theta), so it widens towards +-90 deg.
No occlusion, no multiple reflections other than the corner's double bounce.
"""
import numpy as np

SIG_R = 0.03                  # m, range resolution (standard deviation of the point-spread function)
APERTURE = 0.10               # m, horizontal aperture of the array
F_BAND = np.linspace(25e3, 75e3, 26)   # Hz, frequencies averaged in the beam pattern
C = 343.0
FOV = np.pi / 2               # frontal field of view, |theta| <= 90 deg
R_WALL = 1.0                  # reflection coefficient Gamma of walls


N_EL = 81                     # elements across the aperture, 1.25 mm apart (< lambda/2 at 75 kHz: no grating lobes)
X_EL = np.linspace(-APERTURE / 2, APERTURE / 2, N_EL)
W_EL = np.hanning(N_EL + 2)[1:-1]; W_EL = W_EL / W_EL.sum()   # Hann taper: sidelobes below -30 dB


def beam(th, th_s):
    """Broadband delay-and-sum beam pattern of a Hann-tapered line aperture steered to th, for a source at th_s
    (rms over the band, 1 on the source)."""
    du = np.atleast_1d(np.sin(th) - np.sin(th_s)).ravel()
    k = 2 * np.pi * F_BAND / C
    af = np.abs(np.exp(1j * k[:, None, None] * X_EL[None, None, :] * du[None, :, None]) @ W_EL)   # [f, u]
    return np.sqrt(np.mean(af ** 2, axis=0)).reshape(np.shape(np.sin(th) - np.sin(th_s)))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def echoes(p, scene):
    """-> list of dicts (r, th, A, kind, q) for a sensor at p; q is the apparent reflection point in the world."""
    p = np.asarray(p, float)
    out = []

    def add(q, A, kind, r=None):
        d = np.asarray(q, float) - p
        rr = np.hypot(*d) if r is None else r
        if abs(np.arctan2(d[1], d[0])) > FOV + 1e-9:                      # behind the array: not seen
            return
        out.append(dict(r=rr, th=np.arctan2(d[1], d[0]), A=A, kind=kind, q=np.asarray(q, float)))

    for q, sigma in scene.get("points", []):
        add(q, sigma / np.sum((np.asarray(q) - p) ** 2), "point")
    for a, b in scene.get("walls", []):
        a, b = np.asarray(a, float), np.asarray(b, float)
        u = (b - a) / np.hypot(*(b - a))
        t = (p - a) @ u
        if 0 <= t <= np.hypot(*(b - a)):
            foot = a + t * u
            r = np.hypot(*(foot - p))
            add(foot, R_WALL / (2 * r), "wall")
    for c, u1, u2 in scene.get("corners", []):
        c = np.asarray(c, float)
        if (p - c) @ np.asarray(u1) > 0 and (p - c) @ np.asarray(u2) > 0:       # in front of both walls
            r = np.hypot(*(c - p))
            add(c, R_WALL ** 2 / (2 * r), "corner")
    for c, a in scene.get("cylinders", []):
        c = np.asarray(c, float)
        d = c - p
        dist = np.hypot(*d)
        r = dist - a
        add(p + d / dist * r, np.sqrt(a / (r + a)) / (2 * r), "cylinder", r=r)
    return out


def image(p, scene, r_grid, th_grid, rmax=None):
    """Sonar image P(r, theta) [len(r_grid), len(th_grid)]: every echo blurred by the point-spread function."""
    I = np.zeros((len(r_grid), len(th_grid)))
    for e in echoes(p, scene):
        if rmax is not None and e["r"] > rmax:
            continue
        I += e["A"] * np.exp(-0.5 * ((r_grid[:, None] - e["r"]) / SIG_R) ** 2) \
            * beam(th_grid[None, :], e["th"])[0]
    return I


def db(I, ref, floor=-40.0):
    return np.maximum(20 * np.log10(np.maximum(I, 1e-12) / ref), floor)


# ---- the four corridors (2 m wide, walls at y = +-1) ------------------------------------------------------------

def corridor_points(seed=1):
    rng = np.random.default_rng(seed)
    pts = []
    for side in (1, -1):
        for x in np.arange(-1.0, 13.0, 0.7):
            pts.append(((x + rng.uniform(-0.15, 0.15), side * (1.0 + rng.uniform(-0.05, 0.05))), 0.05))
    return dict(points=pts)


def corridor_walls():
    return dict(walls=[((-1.0, 1.0), (13.0, 1.0)), ((-1.0, -1.0), (13.0, -1.0))])


STRONG_POINTS = {1: [2.3, 4.1, 5.9, 7.4], -1: [3.2, 5.2, 6.8]}     # x of strong points on the walls, per side


def corridor_wall_points():
    """Smooth walls with a few strong point reflectors on them (door frames, pipes, fire extinguishers)."""
    walls = corridor_walls()["walls"]
    pts = [((x, side * 1.0), 0.3) for side, xs in STRONG_POINTS.items() for x in xs]
    return dict(walls=walls, points=pts)


PILLAR_A = 0.25


def corridor_pillars():
    return dict(cylinders=[((x, side * (1.0 + PILLAR_A)), PILLAR_A) for side in (1, -1)
                           for x in np.arange(-0.5, 13.0, 1.6)])
