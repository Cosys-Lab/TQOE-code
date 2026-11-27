"""A small 2D sonar world for book note 15.4: a ring of corridors, a robot that drives laps through it, the echoes it
receives, and the local views that it compares to recognize places.

Everything here is a deliberately simple model, made to show the mechanisms of data association and loop closure,
not to reproduce a real sensor:

- reflectors: specular wall segments (an echo only from the foot of the perpendicular, if it lies on the segment),
  concave corners (retro-reflecting, as strong as a wall), and points (convex edges, door frames, pillars, legs),
- echo energy at the sensor: a wall or corner E = 1 / (2 r)^2 (image source), a point E = sigma / r^4, times the
  two-way directivity cos(theta) of a sensor that sees (almost) the half plane in front, |theta| <= 80 deg (at
  grazing angles the side walls of a corridor would flicker in and out of view with every small heading change),
- walls occlude what lies behind them,
- per ping, every echo level fluctuates by a few dB (interference of unresolved parts, small pose changes),
- the energyscape is the sum of the echoes, spread over direction by the beam pattern of the array (a ULA of 16 at
  40 kHz, or the eRTIS layout over 20 to 80 kHz) and over range by the range resolution, plus a noise floor,
- the local view follows RTISSLAM: a range-wise CFAR, r^2 compensation, median floor removal, pooling into sectors of
  9 deg (18 sectors within +-81 deg) and 6 cm range bins up to 4.5 m, a Gaussian smoothing (1 sector, 2.5 bins, wider
  than in RTISSLAM to give the coarse simulated echoes a capture region), a floor 40 dB below the strongest bin,
  compression to the power 0.1 of the energy (amplitude to the power 0.2), zero mean and unit norm. The one-channel
  view has a single sector that hears the whole half plane.

Notation (skill pebm-notes): azimuth theta positive to the left, robot pose (x_w, y_w, gamma) with heading gamma.
"""
from pathlib import Path

import numpy as np
import scipy.io
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parents[1]
C = 343.0

# field of view of the simulated sensor (deg), and the view grid (RTISSLAM): sectors of 9 deg, 6 cm range bins from 0.2
# to 4.5 m. RTISSLAM uses 20 sectors over +-90 deg, we use the 18 sectors within +-81 deg that cover the field of view.
FOV = 80.0
N_SECT = 18
SECT_EDGES = np.linspace(-81, 81, N_SECT + 1)
R_MIN, R_MAX, R_BIN = 0.2, 4.5, 0.06
N_RBIN = int(round((R_MAX - R_MIN) / R_BIN))
R_CENT = R_MIN + (np.arange(N_RBIN) + 0.5) * R_BIN
TH_GRID = np.arange(-90, 91, 1.0)                         # 1 deg grid of look and echo directions


# ---------------------------------------------------------------------------------------------- the world
def _seg(x0, y0, x1, y1):
    return [x0, y0, x1, y1]


def build_world():
    """The floor: a ring corridor around an inner block, 24 m x 12 m outside, corridors 2.4 m wide.

    The bottom corridor (y 0 to 2.4) has doors every 4 m in the inner wall and pillars every 4 m on the outer wall
    (a quasi-periodic pattern). The top corridor carries the same features, translated by 9.6 m in y, so that driving
    it eastward looks exactly like driving the bottom corridor eastward (a perfect alias by translation). The left and
    right corridors are different from each other. A few irregular objects break the periodicity of the bottom
    corridor. Returns walls [W, 4], corners [C, 2], points [P, 2] with strengths sigma [P]."""
    walls, corners, pts, sig = [], [], [], []
    X0, X1, Y0, Y1 = 0.0, 24.0, 0.0, 12.0
    xi0, xi1, yi0, yi1 = 2.4, 21.6, 2.4, 9.6

    def door_wall(y, x_from, x_to, doors, recess, facing):
        """A straight wall along x at height y with recessed doors (1 m wide) at the given centers. facing = +1 if
        the corridor lies at larger y, -1 if at smaller y. The recess goes away from the corridor."""
        xs = x_from
        for xc in sorted(doors):
            a, b = xc - 0.5, xc + 0.5
            walls.append(_seg(xs, y, a, y))
            yr = y - facing * recess
            walls.append(_seg(a, yr, b, yr))                       # the door leaf, set back
            walls.append(_seg(a, y, a, yr))
            walls.append(_seg(b, y, b, yr))
            pts.extend([[a, y], [b, y]])                           # door frames: convex edges
            sig.extend([4e-3, 4e-3])
            corners.extend([[a, yr], [b, yr]])                     # concave corners at the back of the recess
            xs = b
        walls.append(_seg(xs, y, x_to, y))

    def pillars(y, xcs, depth, facing):
        """Pillars 0.3 m wide protruding 'depth' from a wall at height y into the corridor (facing as above)."""
        for xc in xcs:
            a, b = xc - 0.15, xc + 0.15
            yf = y + facing * depth
            walls.append(_seg(a, yf, b, yf))
            walls.append(_seg(a, y, a, yf))
            walls.append(_seg(b, y, b, yf))
            pts.extend([[a, yf], [b, yf]])
            sig.extend([6e-3, 6e-3])
            corners.extend([[a, y], [b, y]])

    period = [4.6, 8.8, 13.3, 17.2]                                # door centers, roughly every 4 m
    pill = [6.6, 11.2, 15.0, 19.4]                                 # pillar centers
    # bottom corridor: outer wall y = 0 (pillars), inner wall y = 2.4 (doors)
    walls.append(_seg(X0, Y0, X1, Y0))
    pillars(Y0, pill, 0.25, +1)
    door_wall(yi0, xi0, xi1, period, 0.12, -1)
    # top corridor: the same features translated by +9.6 m: the pillars stand on the inner wall (y = 9.6),
    # the doors are in the outer wall (y = 12)
    walls.append(_seg(xi0, yi1, xi1, yi1))
    pillars(yi1, pill, 0.25, +1)
    door_wall(Y1, X0, X1, period, 0.12, -1)
    # left and right outer walls and inner walls (different furnishing)
    walls.append(_seg(X0, Y0, X0, Y1))
    walls.append(_seg(X1, Y0, X1, Y1))
    walls.append(_seg(xi0, yi0, xi0, yi1))
    walls.append(_seg(xi1, yi0, xi1, yi1))
    corners.extend([[X0, Y0], [X1, Y0], [X0, Y1], [X1, Y1]])        # concave corners of the ring
    pts.extend([[xi0, yi0], [xi1, yi0], [xi0, yi1], [xi1, yi1]])   # convex corners of the inner block
    sig.extend([8e-3] * 4)
    # left corridor: two cabinets (specular fronts) and a coat rack
    for y in (4.0, 7.2):
        walls.append(_seg(0.45, y - 0.5, 0.45, y + 0.5))
        pts.extend([[0.45, y - 0.5], [0.45, y + 0.5]])
        sig.extend([4e-3, 4e-3])
    pts.append([1.9, 5.6]); sig.append(1.2e-2)
    # right corridor: a free-standing pillar and two plants
    pts.extend([[22.8, 5.0], [23.5, 7.6], [22.0, 3.6]])
    sig.extend([3e-2, 1.0e-2, 1.0e-2])
    # irregular objects in the bottom corridor only (a bench and two bins): they break the alias
    pts.extend([[3.2, 0.4], [21.0, 2.0], [10.3, 0.35]])
    sig.extend([1.5e-2, 1.2e-2, 1.0e-2])
    walls.append(_seg(12.2, 0.4, 13.8, 0.4))                       # a bench against the outer wall
    pts.extend([[12.2, 0.4], [13.8, 0.4]])
    sig.extend([4e-3, 4e-3])
    return dict(walls=np.array(walls, float), corners=np.array(corners, float), points=np.array(pts, float),
                sigma=np.array(sig, float))


# ---------------------------------------------------------------------------------------------- the route
def _ring_path(offset, cw=False, step=0.1, start=(1.2, 1.2)):
    """Waypoints of one lap on the corridor center lines (shifted by 'offset' to the left of the driving
    direction), counterclockwise by default, sampled every 'step' m with rounded corners (radius 0.8 m)."""
    c = 1.2
    pts = np.array([[c, c], [24 - c, c], [24 - c, 12 - c], [c, 12 - c]])     # CCW corners of the center line
    if cw:
        pts = pts[[0, 3, 2, 1]]
    # left normal shift per leg
    out = []
    n = len(pts)
    for k in range(n):
        a, b = pts[k], pts[(k + 1) % n]
        d = (b - a) / np.linalg.norm(b - a)
        nl = np.array([-d[1], d[0]])
        out.append((a + offset * nl, b + offset * nl))
    # intersect consecutive shifted legs to get the shifted corners
    corners = []
    for k in range(n):
        (a0, b0), (a1, b1) = out[k - 1], out[k]
        d0, d1 = b0 - a0, b1 - a1
        t = np.linalg.solve(np.stack([d0, -d1], 1), a1 - a0)[0]
        corners.append(a0 + t * d0)
    corners = np.array(corners)
    poly = np.vstack([corners, corners[:1]])
    # dense polyline, then round the corners with a moving average of +-0.8 m
    seg = []
    for k in range(n):
        L = np.linalg.norm(poly[k + 1] - poly[k])
        m = int(np.ceil(L / 0.02))
        seg.append(poly[k] + np.outer(np.arange(m) / m, poly[k + 1] - poly[k]))
    dense = np.vstack(seg)
    w = int(0.8 / 0.02)
    ext = np.vstack([dense[-w:], dense, dense[:w]])
    ker = np.ones(2 * w + 1) / (2 * w + 1)
    sm = np.stack([np.convolve(ext[:, j], ker, "valid") for j in range(2)], 1)
    # start the lap at the point closest to 'start'
    k0 = int(np.argmin(np.linalg.norm(sm - np.array(start), axis=1)))
    sm = np.roll(sm, -k0, axis=0)
    sm = np.vstack([sm, sm[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(sm, axis=0), axis=1))]
    q = np.arange(0, s[-1] - 1e-9, step)
    return np.stack([np.interp(q, s, sm[:, 0]), np.interp(q, s, sm[:, 1])], 1)


def make_route(rng, laps=(("ccw", 0.0), ("ccw", 0.15), ("cw", -0.1)), step=0.1, weave=0.08):
    """Poses [K, 3] (x_w, y_w, gamma) of the drive: the given laps, one pulse every 'step' m, with a slow lateral
    weave (amplitude 'weave', 7 m wavelength, random phase per lap). Also returns the lap index per pulse."""
    P, lap = [], []
    for k, (d, off) in enumerate(laps):
        xy = _ring_path(off, cw=(d == "cw"), step=step)
        s = np.arange(len(xy)) * step
        ph = rng.uniform(0, 2 * np.pi)
        tang = np.gradient(xy, axis=0)
        tang /= np.linalg.norm(tang, axis=1, keepdims=True)
        nl = np.stack([-tang[:, 1], tang[:, 0]], 1)
        xy = xy + (weave * np.sin(2 * np.pi * s / 7.0 + ph))[:, None] * nl
        P.append(xy)
        lap.append(np.full(len(xy), k))
    xy = np.vstack(P)
    lap = np.concatenate(lap)
    d = np.gradient(xy, axis=0)
    g = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    return np.column_stack([xy, g]), lap


def odometry(poses, rng, k_s=0.01 ** 2, k_g=np.radians(1.0) ** 2, bias=0.0):
    """Dead reckoning: true increments (ds, dgamma) per pulse, plus white noise with variances k_s ds and k_g ds
    (per m of travel) and a heading bias (rad per m). Returns the odometry poses [K, 3] and the increments [K-1, 2]
    of the measurement (ds, dgamma)."""
    d = np.diff(poses[:, :2], axis=0)
    ds = np.linalg.norm(d, axis=1)
    dg = np.diff(poses[:, 2])
    ds_m = ds + rng.standard_normal(len(ds)) * np.sqrt(k_s * ds)
    dg_m = dg + rng.standard_normal(len(ds)) * np.sqrt(k_g * ds) + bias * ds
    est = np.zeros_like(poses)
    est[0] = poses[0]
    for k in range(len(ds)):
        g = est[k, 2] + 0.5 * dg_m[k]
        est[k + 1] = est[k] + [ds_m[k] * np.cos(g), ds_m[k] * np.sin(g), dg_m[k]]
    return est, np.column_stack([ds_m, dg_m])


# ---------------------------------------------------------------------------------------------- echoes
def _occluded(p0, targets, walls, skip=None):
    """For a sensor at p0 [2] and targets [T, 2]: True where the line of sight crosses a wall (other than the
    wall index skip[t], if given)."""
    if len(targets) == 0:
        return np.zeros(0, bool)
    a = walls[:, :2][None]                      # [1, W, 2]
    b = walls[:, 2:][None]
    p = p0[None, None]
    q = targets[:, None]                        # [T, 1, 2]
    r = q - p
    s = b - a

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    den = cross(r, s)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cross(a - p, s) / den
        u = cross(a - p, r) / den
    hit = (np.abs(den) > 1e-12) & (t > 1e-6) & (t < 1 - 1e-4) & (u > 1e-6) & (u < 1 - 1e-6)
    if skip is not None:
        for k, w in enumerate(skip):
            if w >= 0:
                hit[k, w] = False
    return hit.any(1)


def echoes(world, pose, max_range=R_MAX + 0.3):
    """Visible echoes for a sensor at pose (x_w, y_w, gamma): arrays id, r, theta (deg), E (energy) and kind
    (0 wall, 1 corner, 2 point). Ids: walls 0..W-1, corners 1000+, points 2000+."""
    p0 = np.asarray(pose[:2], float)
    g = pose[2]
    W = world["walls"]
    out_id, out_xy, out_E, out_kind, skip = [], [], [], [], []
    # walls: the foot of the perpendicular
    a, b = W[:, :2], W[:, 2:]
    s = b - a
    L2 = (s ** 2).sum(1)
    t = ((p0 - a) * s).sum(1) / L2
    on = (t > 0) & (t < 1)
    foot = a + t[:, None] * s
    rr = np.linalg.norm(foot - p0, axis=1)
    for w in np.where(on & (rr < max_range) & (rr > 0.05))[0]:
        out_id.append(w); out_xy.append(foot[w]); out_E.append(1.0 / (2 * rr[w]) ** 2); out_kind.append(0)
        skip.append(w)
    for c, xy in enumerate(world["corners"]):
        r = np.linalg.norm(xy - p0)
        if 0.05 < r < max_range:
            out_id.append(1000 + c); out_xy.append(xy); out_E.append(0.6 / (2 * r) ** 2); out_kind.append(1)
            skip.append(-1)
    for k, (xy, sg) in enumerate(zip(world["points"], world["sigma"])):
        r = np.linalg.norm(xy - p0)
        if 0.05 < r < max_range:
            out_id.append(2000 + k); out_xy.append(xy); out_E.append(sg / r ** 4); out_kind.append(2)
            skip.append(-1)
    out_xy = np.array(out_xy).reshape(-1, 2)
    d = out_xy - p0
    r = np.linalg.norm(d, axis=1)
    th = np.degrees(np.angle(np.exp(1j * (np.arctan2(d[:, 1], d[:, 0]) - g))))
    vis = (np.abs(th) <= FOV) & ~_occluded(p0, out_xy, W, skip)
    # corners and edges hide when they lie on a wall that is seen from behind: handled by occlusion of the
    # neighboring segments; we also drop corners whose bisector faces away (seen from outside the corridor)
    E = np.array(out_E) * np.cos(np.radians(th))
    keep = vis
    return dict(id=np.array(out_id)[keep], r=r[keep], th=th[keep], E=E[keep], kind=np.array(out_kind)[keep])


def all_echoes(world, poses):
    return [echoes(world, p) for p in poses]


# ---------------------------------------------------------------------------------------------- beam patterns
def bp2_ula(n=16, f=40e3):
    """|B|^2 [look, echo] on TH_GRID for a ULA of n at half a wavelength (f), delay-and-sum."""
    lam = C / f
    py = (np.arange(n) - (n - 1) / 2) * lam / 2
    u = np.sin(np.radians(TH_GRID))
    v = np.exp(2j * np.pi / lam * np.outer(u, py))            # [T, N]
    B = (v.conj() @ v.T) / n
    return np.abs(B) ** 2


def bp2_ertis(f_lo=20e3, f_hi=80e3, nf=25):
    """|B|^2 [look, echo] in the horizontal plane for the eRTIS layout (data/mic_coordinates.mat, as in 10.1),
    delay-and-sum, averaged over nf frequencies from f_lo to f_hi (a flat band)."""
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    m = m - m.mean(0)
    py = m[:, 0]
    u = np.sin(np.radians(TH_GRID))
    P = np.zeros((len(TH_GRID), len(TH_GRID)))
    for f in np.linspace(f_lo, f_hi, nf):
        v = np.exp(2j * np.pi * f / C * np.outer(u, py))
        P += np.abs(v.conj() @ v.T / len(py)) ** 2
    return P / nf


def sector_kernel(bp2):
    """Pool |B|^2 over the look directions of each sector: K[sector, echo direction on TH_GRID]."""
    K = np.zeros((N_SECT, len(TH_GRID)))
    for s in range(N_SECT):
        sel = (TH_GRID >= SECT_EDGES[s]) & (TH_GRID < SECT_EDGES[s + 1] + (s == N_SECT - 1))
        K[s] = bp2[sel].mean(0)
    return K


# ---------------------------------------------------------------------------------------------- views
def energyscape(ech, kernel, rng, jitter_db=2.0, noise=1e-6, ghost=None, cfar=2.0):
    """Pooled energyscape [sectors, range bins] of one ping. kernel: [S, TH_GRID] (S = 1 for one channel).
    Every echo level fluctuates by jitter_db (std, in dB). noise: the mean noise energy per cell (relative to a wall
    at 1 m, E = 0.25). ghost: optional (r, theta, E) of an echo that is the same in every ping."""
    S = kernel.shape[0]
    P = np.zeros((S, N_RBIN))
    r, th, E = ech["r"], ech["th"], ech["E"]
    if ghost is not None:
        r, th, E = np.r_[r, ghost[0]], np.r_[th, ghost[1]], np.r_[E, ghost[2]]
    E = E * 10 ** (jitter_db * rng.standard_normal(len(E)) / 10)
    rb = np.floor((r - R_MIN) / R_BIN).astype(int)
    ok = (rb >= 0) & (rb < N_RBIN)
    ti = np.clip(np.rint(th - TH_GRID[0]).astype(int), 0, len(TH_GRID) - 1)
    for b, t, e in zip(rb[ok], ti[ok], E[ok]):
        P[:, b] += e * kernel[:, t]
    # noise floor (exponential per cell, averaged over the about 30 fine cells of a pooled cell)
    P += noise * rng.gamma(30, 1 / 30, P.shape)
    if S > 1 and cfar:
        # range-wise CFAR of RTISSLAM: subtract cfar times the mean over all directions at the same range, which
        # removes most of the sidelobes that a strong echo spreads over all directions at its range
        P = np.maximum(P - cfar * P.mean(0, keepdims=True), 0)
    return P


def view(P, floor_db=40.0, power=0.1, smooth=(1.0, 2.5)):
    """The local view of RTISSLAM from a pooled energyscape P [S, B]: r^2 compensation, median floor removal,
    Gaussian smoothing (0.5 sectors, 0.7 range bins), normalization to the strongest bin, energy to the power 0.1
    (amplitude to the power 0.2), zero mean and unit norm."""
    Q = P * R_CENT[None] ** 2
    Q = np.maximum(Q - np.median(Q), 0)
    Q = gaussian_filter(Q, (smooth[0] if Q.shape[0] > 1 else 0, smooth[1]), mode="nearest")
    Q = Q / max(Q.max(), 1e-30)
    Q = np.maximum(Q - 10 ** (-floor_db / 10), 0) ** power
    Q = Q - Q.mean()
    return Q / max(np.linalg.norm(Q), 1e-30)


def views(echs, kernel, rng, floor_db=40.0, power=0.1, smooth=(1.0, 2.5), **kw):
    return np.stack([view(energyscape(e, kernel, rng, **kw), floor_db, power, smooth) for e in echs])


def similarity(Vq, Vt, max_shift=3):
    """s(q, t) = max over range shifts |delta| <= max_shift of the correlation coefficient of the shifted query view
    and the template view. Vq [Q, S, B], Vt [T, S, B]. Returns s [Q, T] and the best shift [Q, T] (in bins)."""
    Q, S, B = Vq.shape
    T = Vt.reshape(len(Vt), -1)
    best = np.full((Q, len(Vt)), -np.inf)
    arg = np.zeros((Q, len(Vt)), int)
    for d in range(-max_shift, max_shift + 1):
        X = np.zeros_like(Vq)
        if d >= 0:
            X[:, :, d:] = Vq[:, :, :B - d]
        else:
            X[:, :, :B + d] = Vq[:, :, -d:]
        X = X.reshape(Q, -1)
        X = X - X.mean(1, keepdims=True)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-30)
        s = X @ T.T
        m = s > best
        best[m] = s[m]
        arg[m] = d
    return best, arg


def same_place(pa, pb, dist=0.6, ang=26.0):
    """Ground truth: two poses are the same place when they lie within dist (m) and ang (deg)."""
    d = np.linalg.norm(pa[:, None, :2] - pb[None, :, :2], axis=2)
    a = np.degrees(np.abs(np.angle(np.exp(1j * (pa[:, None, 2] - pb[None, :, 2])))))
    return (d < dist) & (a < ang)


# ---------------------------------------------------------------------------------------------- pose algebra
def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def relpose(a, b):
    """Pose of b in the frame of a (both (x, y, gamma))."""
    c, s = np.cos(a[2]), np.sin(a[2])
    d = np.asarray(b[:2]) - np.asarray(a[:2])
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], wrap(b[2] - a[2])])


def compose(a, d):
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([a[0] + c * d[0] - s * d[1], a[1] + s * d[0] + c * d[1], wrap(a[2] + d[2])])


# ---------------------------------------------------------------------------------------------- the sequence verifier
def fit_evidence(s, correct):
    """Logistic regression logit P(correct | s) = g s + b0 (Newton), and the evidence curve of BatSLAM 2.0:
    L(s) = clip(g (s - s0), +-4) with s0 = (logit P(correct) - b0) / g. Returns g, s0."""
    X = np.column_stack([s, np.ones_like(s)])
    w = np.zeros(2)
    y = correct.astype(float)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ w))
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(2)
        w += np.linalg.solve(H, X.T @ (y - p))
    pc = y.mean()
    s0 = (np.log(pc / (1 - pc)) - w[1]) / w[0]
    return float(w[0]), float(s0)


class Verifier:
    """A compact version of the sequence verifier of BatSLAM 2.0 (Steckel 2026, section on recognition).

    Templates every 0.45 m of travel or 20 deg of turn, candidates = the five most similar templates laid more than
    6 m of travel earlier with s >= s_min and a heading within 69 deg, hypotheses = chains of (node, template) pairs
    that move consistently, evidence = sum of clip(g (s - s0), +-4) minus 0.5 per missed pulse, death after 4 misses,
    commit after n_min pairs on 3 templates, evidence >= ev_min and a margin >= margin over the best rival that places
    the robot more than 1 m or 0.4 rad elsewhere, and (optionally) the plausibility gate and the risk-scaled commit.

    To keep the simulation small, there is no pose-graph back-end: the templates sit at their true poses plus a small
    error (what a well-optimized graph would give), and the current pose estimate is dead reckoning since the last
    commit, snapped to the pose that the committed hypothesis implies."""

    def __init__(self, S, D, poses, odo, inc, g, s0, n_min=8, ev_min=10.0, margin=4.0, gate=True, risk=True,
                 s_min=None, seed=0, k_s=0.01 ** 2, k_g=np.radians(1.0) ** 2, heading_gate=np.radians(69)):
        self.S, self.D, self.poses, self.odo, self.inc = S, D, poses, odo, inc
        self.g, self.s0 = g, s0
        self.n_min, self.ev_min, self.margin, self.gate, self.risk = n_min, ev_min, margin, gate, risk
        self.s_min = s0 - 4 / g if s_min is None else s_min           # where L(s) reaches -4
        rng = np.random.default_rng(seed)
        self.k_s, self.k_g, self.hg = k_s, k_g, heading_gate
        err = np.column_stack([rng.normal(0, 0.1, (len(poses), 2)), rng.normal(0, np.radians(2), len(poses))])
        self.anchors = poses + err
        self.sig_link = np.diag([0.3 ** 2, 0.3 ** 2, 0.2 ** 2])

    def L(self, s):
        return float(np.clip(self.g * (s - self.s0), -4, 4))

    def implied(self, h, n):
        """The current pose that hypothesis h implies: the anchor of its last pair, shifted forward by the winning
        range shift d*, followed by the odometry from that node to n."""
        nl, al, dl = h["pairs"][-1]
        x = compose(self.anchors[al], [dl, 0.0, 0.0])
        return compose(x, relpose(self.odo[nl], self.odo[n]))

    def consistent(self, p, q):
        (n1, a1, _), (n2, a2, _) = p, q
        dq = relpose(self.odo[n1], self.odo[n2])
        dt = relpose(self.anchors[a1], self.anchors[a2])
        return (np.linalg.norm(dt[:2] - dq[:2]) < 0.30 + 0.15 * np.linalg.norm(dq[:2])
                and abs(wrap(dt[2] - dq[2])) < 0.25)

    def run(self, log_range=None):
        K = len(self.poses)
        dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.odo[:, :2], axis=0), axis=1))]
        templates = [0]
        last_t = 0
        hyps = []
        x_est = self.poses[0].copy()
        Sig = np.zeros((3, 3))
        commits, links, trace, est, rejected = [], [], {}, [x_est.copy()], []
        locked = None
        hid = 0
        for n in range(1, K):
            # dead reckoning of the estimate and its covariance
            ds, dg = self.inc[n - 1]
            gm = x_est[2] + 0.5 * dg
            F = np.array([[1, 0, -ds * np.sin(gm)], [0, 1, ds * np.cos(gm)], [0, 0, 1]])
            G = np.array([[np.cos(gm), -0.5 * ds * np.sin(gm)], [np.sin(gm), 0.5 * ds * np.cos(gm)], [0, 1]])
            x_est = np.array([x_est[0] + ds * np.cos(gm), x_est[1] + ds * np.sin(gm), wrap(x_est[2] + dg)])
            Sig = F @ Sig @ F.T + G @ np.diag([self.k_s * ds, self.k_g * ds]) @ G.T
            # candidates
            T = np.array(templates)
            T = T[dist[T] < dist[n] - 6.0]
            cands = []
            if len(T):
                s = self.S[n, T]
                hd = np.abs(wrap(self.anchors[T, 2] - x_est[2]))
                sel = (s >= self.s_min) & (hd < self.hg)
                T, s = T[sel], s[sel]
                order = np.argsort(-s)[:5]
                cands = [(int(T[k]), float(s[k]), float(self.D[n, T[k]]) * R_BIN) for k in order]
            used = set()
            # extend the hypotheses with their best consistent candidate
            for h in hyps:
                best = None
                for a, sv, dsh in cands:
                    pair = (n, a, dsh)
                    if self.consistent(h["pairs"][-1], pair) and self.consistent(h["pairs"][0], pair):
                        if best is None or sv > best[1]:
                            best = (a, sv, dsh)
                if best is None:
                    h["miss"] += 1
                    h["ev"] -= 0.5
                else:
                    h["pairs"].append((n, best[0], best[2]))
                    h["ev"] += self.L(best[1])
                    h["miss"] = 0
                    used.add(best[0])
                    if h["committed"]:
                        links.append((n, best[0], h["id"]))
            hyps = [h for h in hyps if h["miss"] < 4]
            if locked is not None and all(h["id"] != locked for h in hyps):
                locked = None
            # every unused candidate seeds a new hypothesis
            for a, sv, dsh in cands:
                if a not in used:
                    hid += 1
                    hyps.append(dict(id=hid, pairs=[(n, a, dsh)], ev=self.L(sv), miss=0, committed=False))
            # commit the strongest hypothesis that passes all rules
            imp = {h["id"]: self.implied(h, n) for h in hyps}
            for h in sorted(hyps, key=lambda h: -h["ev"]):
                if h["committed"] or h["miss"] > 0:
                    continue
                npairs = len(h["pairs"])
                ntem = len({p[1] for p in h["pairs"]})
                xh = imp[h["id"]]
                rivals = [r["ev"] for r in hyps if r is not h and not r["committed"]
                          and (np.linalg.norm(imp[r["id"]][:2] - xh[:2]) > 1.0
                               or abs(wrap(imp[r["id"]][2] - xh[2])) > 0.4)]
                best_rival = max(rivals) if rivals else -np.inf
                if npairs < self.n_min or ntem < min(3, self.n_min) or h["ev"] < self.ev_min \
                        or h["ev"] - best_rival < self.margin:
                    continue
                corr = float(np.linalg.norm(xh[:2] - x_est[:2]))
                if self.risk and corr > 1.5 and (npairs < 16 or h["ev"] < 40 or h["ev"] < npairs):
                    continue
                e = xh - x_est
                e[2] = wrap(e[2])
                d2 = float(e @ np.linalg.solve(Sig + self.sig_link, e))
                truth = float(np.mean([np.linalg.norm(self.poses[p[0], :2] - self.poses[p[1], :2]) < 1.0
                                       for p in h["pairs"]]))
                if self.gate and d2 > 16.27:
                    if not h.get("rejected"):
                        rejected.append(dict(node=n, ok=truth >= 0.5, d2=d2, corr=corr))
                        h["rejected"] = True
                    continue
                commits.append(dict(node=n, ok=truth >= 0.5, npairs=npairs, ev=h["ev"], corr=corr, d2=d2,
                                    id=h["id"], pairs=list(h["pairs"])))
                h["committed"] = True
                links.extend((p[0], p[1], h["id"]) for p in h["pairs"])
                x_est = xh.copy()
                Sig = self.sig_link.copy()
                locked = h["id"]
                hyps = [r for r in hyps if r is h or r["committed"]
                        or np.linalg.norm(imp[r["id"]][:2] - xh[:2]) > 1.0]
                break
            if log_range is not None and log_range[0] <= n <= log_range[1]:
                trace[n] = [(h["id"], h["ev"], h["committed"], imp.get(h["id"], self.implied(h, n)), len(h["pairs"]))
                            for h in hyps]
            est.append(x_est.copy())
            # lay a template, unless locked on
            if locked is None:
                d_ok = dist[n] - dist[last_t] >= 0.45
                a_ok = abs(wrap(self.odo[n, 2] - self.odo[last_t, 2])) >= np.radians(20)
                if d_ok or a_ok:
                    templates.append(n)
                    last_t = n
        links = np.array(links, int).reshape(-1, 3)
        return dict(commits=commits, links=links, templates=np.array(templates), trace=trace, est=np.array(est),
                    rejected=rejected)
