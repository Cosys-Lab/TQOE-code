"""raytrace: the small acoustic ray tracer of book note 17.2, "Ray Tracing Real Geometry".

It follows the structure of SonoTraceLab (Jansen and Steckel, IEEE Access 2024, doi:10.1109/ACCESS.2024.3401226,
read-only source `Work/Projects/2024 - SonoTraceLab/SourceCode`), in numpy and on toy meshes:

  1. a triangle mesh (vertices, faces, one surface id per face so that rays can be grouped per mirror),
  2. rays from the emitter, intersected with the triangles (Moller-Trumbore, brute force over all faces),
     reflected by the law of reflection, up to a number of bounces,
  3. at every bounce, a connection to every microphone, weighted by a Gaussian lobe of width sigma around the
     mirror direction (SonoTraceLab's specular BRDF), and normalized to an intensity: a ray of solid angle dOmega,
     whose mirror direction misses the microphone by the angle delta, adds
         dI = dOmega * Gamma^(2 n_b) * exp(-delta^2 / (2 sigma^2)) / (2 pi sigma^2 R^2)
     (R: last leg). The rays of one mirror path (same sequence of surfaces) are summed to an intensity, and the echo
     gets the amplitude sqrt(I), at the intensity-weighted path length (note 17.2, equation "kernel"),
  4. diffraction: points sampled densely along the sharp edges of the mesh (dihedral angle above a threshold, or a
     boundary edge), each a point scatterer with the physical-optics edge strength of 3.1 per unit length,
         varsigma = -(n . s) / (4 pi (t . s)),  s = u_e + u_m,
     for every lit face that meets at the edge (t: in the face, perpendicular to the edge, pointing into the face),
  5. a physical-optics reference (3.1, equation "po", bistatic): fine facets of the lit faces, each
         (j f / c) * 0.5 * n . (u_e + u_m) * dS / (R_e R_m) * exp(-j 2 pi f (R_e + R_m) / c).

Everything is rendered into the spectrum of each microphone on the band bins, and from there into band-limited
analytic signals (Hann weighting over 20 to 80 kHz, normalized so that an echo of amplitude A has a peak A, as in 3.1).

Frame: x forward, y left, z up (Note 7). Amplitudes relative to the call at 1 m from the emitter. c = 343 m/s.
"""
from __future__ import annotations

import numba
import numpy as np

C = 343.0
FS = 450e3            # output sample rate (eRTIS after decimation)
UP = 4                # deposits are made at UP * FS and compensated for the linear-interpolation kernel


# ===================================================================================================== meshes
class Mesh:
    """Triangle mesh with one surface id per face (faces of one flat surface or one curved part share an id)."""

    def __init__(self, V, F, sid=None, gamma=None, vn=None):
        self.V = np.asarray(V, float)
        self.F = np.asarray(F, int)
        nf = len(self.F)
        self.sid = np.zeros(nf, int) if sid is None else np.asarray(sid, int)
        self.gamma = np.ones(nf) if gamma is None else np.asarray(gamma, float)
        v0, v1, v2 = (self.V[self.F[:, k]] for k in range(3))
        self.v0, self.e1, self.e2 = v0, v1 - v0, v2 - v0
        n = np.cross(self.e1, self.e2)
        a = np.linalg.norm(n, axis=1)
        self.area = 0.5 * a
        self.n = n / a[:, None]
        # normals at the three corners of every face, interpolated inside the face (smooth shading of curved parts,
        # as SonoTraceLab interpolates vertex normals). Flat faces carry their face normal at all three corners.
        self.vn = np.repeat(self.n[:, None, :], 3, 1) if vn is None else np.asarray(vn, float)

    def __add__(self, other):
        off = self.sid.max() + 1 if len(self.sid) else 0
        return Mesh(np.vstack([self.V, other.V]), np.vstack([self.F, other.F + len(self.V)]),
                    np.concatenate([self.sid, other.sid + off]), np.concatenate([self.gamma, other.gamma]),
                    np.concatenate([self.vn, other.vn]))

    def transformed(self, R=np.eye(3), t=np.zeros(3)):
        R = np.asarray(R, float)
        return Mesh(self.V @ R.T + t, self.F, self.sid, self.gamma, self.vn @ R.T)

    def shading_normal(self, f, u, v):
        n = (1 - u - v)[:, None] * self.vn[f, 0] + u[:, None] * self.vn[f, 1] + v[:, None] * self.vn[f, 2]
        return n / np.linalg.norm(n, axis=1)[:, None]


def rotz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def box(size, center=(0, 0, 0), yaw=0.0, gamma=1.0):
    """Closed box with outward normals, one surface id per face (6 ids)."""
    sx, sy, sz = np.asarray(size) / 2
    V = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)], float)
    # vertex index = 4*ix + 2*iy + iz
    quads = [(0, 1, 3, 2), (4, 6, 7, 5),      # x-, x+
             (0, 4, 5, 1), (2, 3, 7, 6),      # y-, y+
             (0, 2, 6, 4), (1, 5, 7, 3)]      # z-, z+
    F, sid = [], []
    for k, (a, b, c, d) in enumerate(quads):
        F += [(a, b, c), (a, c, d)]
        sid += [k, k]
    m = Mesh(V, F, sid, np.full(len(F), gamma))
    m = _orient_outward(m)
    return m.transformed(rotz(yaw), np.asarray(center, float))


def _orient_outward(m):
    c = m.V.mean(0)
    F = m.F.copy()
    cen = (m.V[F[:, 0]] + m.V[F[:, 1]] + m.V[F[:, 2]]) / 3
    flip = np.einsum("ij,ij->i", m.n, cen - c) < 0
    F[flip] = F[flip][:, [0, 2, 1]]
    return Mesh(m.V, F, m.sid, m.gamma)


def cylinder(radius, height, center=(0, 0, 0), nseg=48, gamma=1.0):
    """Vertical cylinder with caps, outward normals. Side: one surface id (curved), caps: one id each."""
    a = 2 * np.pi * np.arange(nseg) / nseg
    ring = np.c_[radius * np.cos(a), radius * np.sin(a)]
    V = np.vstack([np.c_[ring, np.full(nseg, -height / 2)], np.c_[ring, np.full(nseg, height / 2)],
                   [[0, 0, -height / 2], [0, 0, height / 2]]])
    F, sid = [], []
    for k in range(nseg):
        k2 = (k + 1) % nseg
        F += [(k, k2, nseg + k2), (k, nseg + k2, nseg + k)]
        sid += [0, 0]
        F += [(2 * nseg, k2, k)]
        sid += [1]
        F += [(2 * nseg + 1, nseg + k, nseg + k2)]
        sid += [2]
    m = _orient_outward(Mesh(V, F, sid, np.full(len(F), gamma)))
    # smooth normals on the curved side: radial at every corner
    vn = m.vn.copy()
    side = m.sid == 0
    P = m.V[m.F[side]]                                   # [faces, 3 corners, 3]
    rad = P.copy()
    rad[..., 2] = 0
    vn[side] = rad / np.linalg.norm(rad, axis=2)[..., None]
    m = Mesh(m.V, m.F, m.sid, m.gamma, vn)
    return m.transformed(np.eye(3), np.asarray(center, float))


def quad(p0, a, b, sid=0, gamma=1.0):
    """Flat rectangle (two triangles) with corner p0 and edge vectors a, b. Normal along a x b."""
    p0, a, b = (np.asarray(v, float) for v in (p0, a, b))
    V = np.array([p0, p0 + a, p0 + a + b, p0 + b])
    return Mesh(V, [(0, 1, 2), (0, 2, 3)], [sid, sid], [gamma, gamma])


def room(points_xy, z0, z1, gamma=1.0, floor=False, ceiling=False):
    """Vertical walls along a closed polygon (counterclockwise seen from above, normals point inside), one id per
    wall. Vertices are shared between neighboring walls so that the corners are found as sharp edges."""
    P = np.asarray(points_xy, float)
    n = len(P)
    V = np.vstack([np.c_[P, np.full(n, z0)], np.c_[P, np.full(n, z1)]])
    F, sid = [], []
    for k in range(n):
        k2 = (k + 1) % n
        F += [(k, n + k2, k2), (k, n + k, n + k2)]
        sid += [k, k]
    m = Mesh(V, F, sid, np.full(len(F), gamma))
    # normals inside: for a ccw polygon the inside is to the left of each edge
    for f in range(len(m.F)):
        k = sid[f]
        e = P[(k + 1) % n] - P[k]
        inward = np.array([-e[1], e[0], 0.0])
        if m.n[f] @ inward < 0:
            m.F[f] = m.F[f][[0, 2, 1]]
    return Mesh(m.V, m.F, m.sid, m.gamma)


# ===================================================================================================== rays
def fibonacci_dirs(n, rng=None):
    """n nearly uniform directions on the sphere (Fibonacci lattice), randomly rotated if rng is given."""
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    phi = np.pi * (1 + 5 ** 0.5) * k
    r = np.sqrt(1 - z ** 2)
    d = np.c_[r * np.cos(phi), r * np.sin(phi), z]
    if rng is not None:
        q = rng.normal(size=(3, 3))
        Q, _ = np.linalg.qr(q)
        d = d @ Q.T
    return d


def cone_dirs(n, az_lim, el_lim, rng):
    """n random directions, uniform in solid angle, within azimuth and elevation limits (deg). Returns the
    directions and the solid angle per ray (SonoTraceLab also limits the directions to the region of interest)."""
    a0, a1 = np.radians(az_lim)
    s0, s1 = np.sin(np.radians(el_lim))
    az = rng.uniform(a0, a1, n)
    el = np.arcsin(rng.uniform(s0, s1, n))
    d = np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
    return d, (a1 - a0) * (s1 - s0) / n


def _groups(mesh, size=16):
    """Faces in spatially sorted groups of `size`, each with a bounding sphere: a one-level bounding volume
    hierarchy (game engines use a full hierarchy, built and refit on the graphics card)."""
    if getattr(mesh, "_grp", None) is not None:
        return mesh._grp
    cen = (mesh.v0 + (mesh.v0 + mesh.e1) + (mesh.v0 + mesh.e2)) / 3
    lo, hi = cen.min(0), cen.max(0)
    q = np.floor((cen - lo) / np.maximum(hi - lo, 1e-9) * 1023).astype(np.int64)
    code = np.zeros(len(cen), np.int64)
    for bit in range(10):                                   # Morton (z-order) code of the face centroids
        for ax in range(3):
            code |= ((q[:, ax] >> bit) & 1) << (3 * bit + ax)
    order = np.argsort(code, kind="stable")
    grp = []
    for g0 in range(0, len(order), size):
        idx = order[g0:g0 + size]
        P = np.vstack([mesh.v0[idx], mesh.v0[idx] + mesh.e1[idx], mesh.v0[idx] + mesh.e2[idx]])
        c = 0.5 * (P.min(0) + P.max(0))
        grp.append((idx, c, np.linalg.norm(P - c, axis=1).max() * 1.0001))
    mesh._grp = grp
    return grp


@numba.njit(parallel=True, fastmath=False, cache=True)
def _mt_kernel(O, D, v0, e1, e2, gidx, gstart, gc, grad, tmin, out_t, out_f, out_u, out_v):
    R = O.shape[0]
    G = gc.shape[0]
    for r in numba.prange(R):
        ox, oy, oz = O[r, 0], O[r, 1], O[r, 2]
        dx, dy, dz = D[r, 0], D[r, 1], D[r, 2]
        best = np.inf
        bf = -1
        bu = 0.0
        bv = 0.0
        for g in range(G):
            cx, cy, cz = gc[g, 0] - ox, gc[g, 1] - oy, gc[g, 2] - oz
            tc = cx * dx + cy * dy + cz * dz
            d2 = cx * cx + cy * cy + cz * cz - tc * tc
            rg = grad[g]
            if d2 > rg * rg or tc + rg <= tmin or tc - rg >= best:
                continue
            for kk in range(gstart[g], gstart[g + 1]):
                f = gidx[kk]
                ax, ay, az = e1[f, 0], e1[f, 1], e1[f, 2]
                bx, by, bz = e2[f, 0], e2[f, 1], e2[f, 2]
                px, py, pz = dy * bz - dz * by, dz * bx - dx * bz, dx * by - dy * bx
                det = ax * px + ay * py + az * pz
                if abs(det) < 1e-14:
                    continue
                inv = 1.0 / det
                tx, ty, tz = ox - v0[f, 0], oy - v0[f, 1], oz - v0[f, 2]
                u = (tx * px + ty * py + tz * pz) * inv
                if u < 0.0 or u > 1.0:
                    continue
                qx, qy, qz = ty * az - tz * ay, tz * ax - tx * az, tx * ay - ty * ax
                v = (dx * qx + dy * qy + dz * qz) * inv
                if v < 0.0 or u + v > 1.0:
                    continue
                t = (bx * qx + by * qy + bz * qz) * inv
                if t > tmin and t < best:
                    best = t
                    bf = f
                    bu = u
                    bv = v
        out_t[r] = best
        out_f[r] = bf
        out_u[r] = bu
        out_v[r] = bv


def intersect(O, D, mesh, tmin=1e-7):
    """Moller-Trumbore: nearest hit of every ray (O + t D) with the mesh. Face groups whose bounding sphere the ray
    misses are skipped. Returns t (inf if no hit), the face index (-1 if no hit) and the barycentric u, v.
    (Compiled with numba, one ray per thread, the way a GPU runs it with one ray per core.)"""
    O = np.ascontiguousarray(O, float)
    D = np.ascontiguousarray(D, float)
    grp = _groups(mesh)
    gidx = np.concatenate([g[0] for g in grp]).astype(np.int64)
    gstart = np.r_[0, np.cumsum([len(g[0]) for g in grp])].astype(np.int64)
    gc = np.array([g[1] for g in grp])
    grad = np.array([g[2] for g in grp])
    R = len(O)
    t, f, u, v = np.empty(R), np.empty(R, np.int64), np.empty(R), np.empty(R)
    _mt_kernel(O, D, np.ascontiguousarray(mesh.v0), np.ascontiguousarray(mesh.e1), np.ascontiguousarray(mesh.e2),
               gidx, gstart, gc, grad, tmin, t, f, u, v)
    return t, f, u, v


def visible(A, B, mesh, eps=1e-4):
    """True where the segment from A to B is not blocked by the mesh (shadow rays)."""
    d = B - A
    L = np.linalg.norm(d, axis=1)
    t = intersect(A + d / L[:, None] * eps, d / L[:, None], mesh)[0]
    return t >= L - 2 * eps


def trace(emitter, dirs, mesh, n_bounce=1):
    """Shoot rays from the emitter and follow them over n_bounce reflections. Returns one dict per bounce with the
    rays that are still alive: index of the ray, hit point x, reflected direction dr, path length L from the
    emitter to x, the energy factor g (product of Gamma^2), and the sequence key of the surfaces hit so far."""
    e = np.asarray(emitter, float)
    O = np.repeat(e[None], len(dirs), 0)
    D = np.asarray(dirs, float)
    L = np.zeros(len(D))
    g = np.ones(len(D))
    key = np.zeros(len(D), np.int64)
    ray = np.arange(len(D))
    out = []
    for b in range(n_bounce):
        t, f, u, v = intersect(O, D, mesh)
        alive = f >= 0
        if not alive.any():
            break
        O, D, L, g, key, ray, t, f, u, v = (a[alive] for a in (O, D, L, g, key, ray, t, f, u, v))
        x = O + t[:, None] * D
        n = mesh.shading_normal(f, u, v)
        dr = D - 2 * np.einsum("ij,ij->i", D, n)[:, None] * n
        L = L + t
        g = g * mesh.gamma[f] ** 2
        key = key * 4096 + mesh.sid[f] + 1
        out.append(dict(ray=ray, x=x, dr=dr, n=n, L=L.copy(), g=g.copy(), key=key.copy(), face=f, bounce=b + 1))
        O, D = x, dr
    return out


def decode_key(k):
    out = []
    k = int(k)
    while k:
        out.append(k % 4096 - 1)
        k //= 4096
    return out[::-1]


def set_key(k):
    """Order-independent key of a sequence of surfaces (sorted surface ids)."""
    out = 0
    for s in sorted(decode_key(k)):
        out = out * 4096 + s + 1
    return out


def connect(hits, mics, sigma, d_omega, mesh=None, wmin=1e-4, shadow_to=None):
    """Connect every bounce of every ray to every microphone with a Gaussian lobe (equation "kernel" of the note).
    sigma: lobe width in rad, scalar or array over frequency nodes. Returns a list of arrivals, one per mirror path
    and microphone: dict(mic, key, L (mean path length), A (amplitude per frequency node), doa (unit vector from the
    microphone towards the last reflection), bounce). Occlusion of the last leg is tested with shadow rays towards
    shadow_to (default: the mean microphone position) if a mesh is given."""
    mics = np.atleast_2d(mics)
    sig = np.atleast_1d(np.asarray(sigma, float))
    ref = mics.mean(0) if shadow_to is None else np.asarray(shadow_to, float)
    acc = {}
    dom = np.broadcast_to(np.asarray(d_omega, float), (1,)) if np.ndim(d_omega) == 0 else None
    for h in hits:
        x, dr = h["x"], h["dr"]
        U = mics[None, :, :] - x[:, None, :]                     # [hits, mics, 3]
        R = np.linalg.norm(U, axis=2)
        cosd = np.einsum("hk,hmk->hm", dr, U) / R
        delta = np.arccos(np.clip(cosd, -1, 1))
        W = np.exp(-delta[..., None] ** 2 / (2 * sig ** 2))     # [hits, mics, nodes]
        keep = W.max(axis=(1, 2)) > wmin
        if not keep.any():
            continue
        idx = np.nonzero(keep)[0]
        if mesh is not None:
            vis = visible(x[idx] + 1e-6 * h["n"][idx] * np.sign(np.einsum("ij,ij->i", h["n"][idx],
                                                                           ref - x[idx]))[:, None],
                          np.repeat(ref[None], len(idx), 0), mesh)
            idx = idx[vis]
        dO = d_omega[h["ray"][idx]] if dom is None else np.full(len(idx), float(d_omega))
        dI = (dO * h["g"][idx])[:, None, None] * W[idx] / (2 * np.pi * sig ** 2 * R[idx, :, None] ** 2)
        Ltot = h["L"][idx][:, None] + R[idx]
        doa = -U[idx] / R[idx][..., None]
        # one echo per set of surfaces: the two orders in which a ray can bounce through a corner (wall then floor,
        # floor then wall) are two halves of one image source, so their intensities add
        keys = np.array([set_key(k) for k in h["key"][idx]])
        for k in np.unique(keys):
            s = keys == k
            acc.setdefault((int(k), h["bounce"]), []).append((dI[s], Ltot[s], doa[s]))
    arrivals = []
    for (k, b), parts in acc.items():
        dI = np.concatenate([p[0] for p in parts])
        Lt = np.concatenate([p[1] for p in parts])
        da = np.concatenate([p[2] for p in parts])
        mid = dI.shape[2] // 2
        for i in range(len(mics)):
            wi = dI[:, i, mid]
            if wi.sum() <= 0:
                continue
            # split one surface sequence into separate echoes where the path lengths jump (e.g. two mirror points)
            o = np.argsort(Lt[:, i])
            jumps = np.nonzero(np.diff(Lt[o, i]) > 0.02)[0] + 1
            for grp in np.split(o, jumps):
                I = dI[grp, i, :].sum(0)
                w = dI[grp, i, mid]
                if w.sum() <= 0:
                    continue
                Lm = (w * Lt[grp, i]).sum() / w.sum()
                dv = (w[:, None] * da[grp, i]).sum(0)
                arrivals.append(dict(mic=i, key=k, bounce=b, L=Lm, A=np.sqrt(I), doa=dv / np.linalg.norm(dv),
                                     n_rays=int((dI[grp, i, mid] > 1e-12 * I[mid]).sum())))
    return arrivals


# ===================================================================================================== edges
def sharp_edges(mesh, min_angle_deg=20.0):
    """Edges of the mesh where the normals of the two faces differ by more than min_angle_deg, and boundary edges.
    Returns a list of (p0, p1, faces) with the faces (1 or 2) that meet at the edge."""
    E = {}
    for f, tri in enumerate(mesh.F):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            pa, pb = tuple(np.round(mesh.V[a], 9)), tuple(np.round(mesh.V[b], 9))
            k = (pa, pb) if pa < pb else (pb, pa)
            E.setdefault(k, []).append(f)
    out = []
    c = np.cos(np.radians(min_angle_deg))
    for (pa, pb), fs in E.items():
        if len(fs) == 1 or (len(fs) == 2 and mesh.n[fs[0]] @ mesh.n[fs[1]] < c):
            out.append((np.array(pa), np.array(pb), fs[:2]))
    return out


def edge_samples(mesh, edges, spacing, rng=None, n_random=None):
    """Points along the sharp edges. Regular spacing (default) or n_random points placed at random along the total
    edge length (Monte Carlo, as SonoTraceLab samples its diffraction points). Returns positions, the length each
    point stands for, the edge direction, and for each of the (up to two) faces: its normal and the in-plane
    direction t that points from the edge into the face (zero vectors where there is no second face)."""
    P0 = np.array([e[0] for e in edges])
    P1 = np.array([e[1] for e in edges])
    Ls = np.linalg.norm(P1 - P0, axis=1)
    if n_random is None:
        cnt = np.maximum(1, np.ceil(Ls / spacing).astype(int))
        ei = np.repeat(np.arange(len(edges)), cnt)
        frac = np.concatenate([(np.arange(c) + 0.5) / c for c in cnt])
        dl = (Ls / cnt)[ei]
    else:
        cum = np.cumsum(Ls)
        s = rng.uniform(0, cum[-1], n_random)
        ei = np.searchsorted(cum, s)
        frac = (s - (cum[ei] - Ls[ei])) / Ls[ei]
        dl = np.full(n_random, cum[-1] / n_random)
    x = P0[ei] + frac[:, None] * (P1 - P0)[ei]
    ed = (P1 - P0)[ei] / Ls[ei, None]
    nrm = np.zeros((len(x), 2, 3))
    tin = np.zeros((len(x), 2, 3))
    for j in range(2):
        for k, e in enumerate(edges):
            if j >= len(e[2]):
                continue
            f = e[2][j]
            n = mesh.n[f]
            # t: in the plane of face f, perpendicular to the edge, pointing to the face's third vertex side
            cen = mesh.V[mesh.F[f]].mean(0)
            t = np.cross(n, (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]))
            if t @ (cen - e[0]) < 0:
                t = -t
            s = ei == k
            nrm[s, j] = n
            tin[s, j] = t
    return dict(x=x, dl=dl, ed=ed, n=nrm, t=tin)


def edge_strength(es, emitter, mic, min_sin=0.1):
    """Physical-optics edge strength varsigma per unit length (m/m) of every edge sample, for one emitter and one
    receiver position: sum over the lit faces at the edge of -(n . s) / (4 pi (t . s)), s = u_e + u_m. Faces that
    are close to their own mirror direction (|t . s| < min_sin |s|) are left to the rays."""
    x = es["x"]
    ue = emitter - x
    ue /= np.linalg.norm(ue, axis=1)[:, None]
    um = mic - x
    um /= np.linalg.norm(um, axis=1)[:, None]
    s = ue + um
    sn = np.linalg.norm(s, axis=1)
    out = np.zeros(len(x))
    for j in range(2):
        n, t = es["n"][:, j], es["t"][:, j]
        has = np.einsum("ij,ij->i", n, n) > 0.5
        lit = has & (np.einsum("ij,ij->i", n, ue) > 0) & (np.einsum("ij,ij->i", n, um) > 0)
        ts = np.einsum("ij,ij->i", t, s)
        ok = lit & (np.abs(ts) > min_sin * sn)
        out[ok] += -np.einsum("ij,ij->i", n[ok], s[ok]) / (4 * np.pi * ts[ok])
    return out


# ===================================================================================================== PO reference
def facets(mesh, faces, h):
    """Fine sample points (spacing about h) on the given triangles: positions, normals, areas."""
    X, N, A = [], [], []
    for f in faces:
        v0, e1, e2 = mesh.v0[f], mesh.e1[f], mesh.e2[f]
        m = max(1, int(np.ceil(max(np.linalg.norm(e1), np.linalg.norm(e2), np.linalg.norm(e2 - e1)) / h)))
        i, j = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
        keep = i + j < m
        a, b = (i[keep] + 1 / 3) / m, (j[keep] + 1 / 3) / m          # lower triangles of the sub-grid
        a2, b2 = (i[keep] + 2 / 3) / m, (j[keep] + 2 / 3) / m         # upper triangles
        up = (i[keep] + j[keep]) < m - 1
        pa = np.r_[a, a2[up]]
        pb = np.r_[b, b2[up]]
        X.append(v0 + pa[:, None] * e1 + pb[:, None] * e2)
        N.append(np.repeat(mesh.n[f][None], len(pa), 0))
        A.append(np.full(len(pa), mesh.area[f] / m ** 2))
    return np.vstack(X), np.vstack(N), np.concatenate(A)


# ===================================================================================================== rendering
class Band:
    """Frequency grid and band filter. Spectra are kept on the band bins only."""

    def __init__(self, t_max, f_lo=20e3, f_hi=80e3, fs=FS):
        self.fs = fs
        self.n = int(2 ** np.ceil(np.log2(t_max * fs)))
        self.nup = self.n * UP
        f = np.fft.rfftfreq(self.nup, 1 / (fs * UP))
        self.k = np.nonzero((f >= f_lo) & (f <= f_hi))[0]
        self.f = f[self.k]
        x = (self.f - f_lo) / (f_hi - f_lo)
        self.W = np.sin(np.pi * x) ** 2                 # Hann weighting over the band
        self.t = np.arange(self.n) / fs
        self.r = self.t * C / 2

    def tones(self, L, A):
        """Spectrum of arrivals with path lengths L (m) and amplitudes A (scalar per arrival, or [arrival, f])."""
        L = np.asarray(L, float)
        out = np.zeros(len(self.f), complex)
        for s in range(0, len(L), 256):
            ph = np.exp(-2j * np.pi * self.f[None] * L[s:s + 256, None] / C)
            a = np.asarray(A)[s:s + 256]
            out += (a[:, None] * ph).sum(0) if np.ndim(a) == 1 else (a * ph).sum(0)
        return out

    def deposit(self, L, w):
        """Spectrum of many point arrivals (path lengths L, real weights w), made by depositing them on a fine time
        grid with linear interpolation (cheap for 1e5 to 1e6 points) and compensating the interpolation kernel."""
        pos = np.asarray(L) / C * self.fs * UP
        i0 = np.floor(pos).astype(int)
        fr = pos - i0
        ok = (i0 >= 0) & (i0 < self.nup - 1)
        x = np.zeros(self.nup)
        np.add.at(x, i0[ok], (1 - fr[ok]) * w[ok])
        np.add.at(x, i0[ok] + 1, fr[ok] * w[ok])
        X = np.fft.rfft(x)[self.k]
        return X / np.sinc(self.f / (self.fs * UP)) ** 2

    def envelope(self, X):
        """Band-limited analytic signal (Hann weighted), normalized so that an echo of amplitude A peaks at A."""
        Y = np.zeros(self.n, complex)
        Y[self.k] = 2 * X * self.W
        y = np.fft.ifft(Y) * self.n / (2 * self.W.sum())
        return y


def po_spectrum(band, X, N, A, emitter, mic, lit_check=True):
    """Physical-optics spectrum (bistatic) of the facets X (normals N, areas A), for one microphone."""
    ue = emitter - X
    Re = np.linalg.norm(ue, axis=1)
    ue /= Re[:, None]
    um = mic - X
    Rm = np.linalg.norm(um, axis=1)
    um /= Rm[:, None]
    ce = np.einsum("ij,ij->i", N, ue)
    cm = np.einsum("ij,ij->i", N, um)
    w = 0.5 * (ce + cm) * A / (Re * Rm)
    if lit_check:
        w = np.where((ce > 0) & (cm > 0), w, 0.0)
    return band.deposit(Re + Rm, w) * (1j * band.f / C)


def edge_spectrum(band, es, emitter, mic, vis=None):
    """Spectrum of the edge samples (physical-optics edge strength) for one microphone."""
    x = es["x"]
    Re = np.linalg.norm(emitter - x, axis=1)
    Rm = np.linalg.norm(mic - x, axis=1)
    w = edge_strength(es, emitter, mic) * es["dl"] / (Re * Rm)
    if vis is not None:
        w = w * vis
    return band.deposit(Re + Rm, w)


def arrivals_spectrum(band, arr, f_nodes, mic):
    """Spectrum of the ray-traced mirror echoes of one microphone (amplitudes interpolated over frequency)."""
    a = [x for x in arr if x["mic"] == mic]
    if not a:
        return np.zeros(len(band.f), complex)
    L = np.array([x["L"] for x in a])
    Af = np.array([np.interp(band.f, f_nodes, x["A"]) if len(x["A"]) > 1 else np.full(len(band.f), x["A"][0])
                   for x in a])
    return band.tones(L, Af)


def level_db(x, floor=-120.0):
    return 20 * np.log10(np.maximum(np.abs(x), 10 ** (floor / 20)))
