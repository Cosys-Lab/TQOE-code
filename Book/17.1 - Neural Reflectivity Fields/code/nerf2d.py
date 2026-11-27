"""A small neural reflectivity field in the horizontal plane, in numpy only (no deep learning library needed).

Everything that book note 19.1 simulates and trains lives here, make_figures.py only calls it and plots.

Frame and notation as in the book: world frame x_w (up the page in top views), y_w (to the left), the pose of the
sensor at ping t is x_t = [x_w, y_w, gamma] (gamma the yaw, the sensor looks along its own x-axis). Ranges r in m,
azimuth theta in the sensor frame, u = sin(theta).

Pieces:
  1. The call: a flat band of 20 to 80 kHz with tapered edges (the eRTIS band). |S_b(f)|^2 is the weight W(f) of the
     matched filter output.
  2. The "measured" echoes: a coherent simulation of point reflectors (posts) and of a small flat plate (many points
     in phase, physical optics), for one omnidirectional microphone next to the emitter, or for the 32 microphones of
     the eRTIS followed by broadband delay-and-sum. Returns the complex matched-filter output (passband) or its
     envelope.
  3. The renderer of the field: incoherent, energy = sum over cells of Gamma^2 / R^4 times the range kernel K_r (and
     the beam pattern B^2 for the array), implemented as a bilinear splat into the (r, u) image and a convolution.
  4. The field: Fourier features of the position (Tancik et al. 2020), a two-layer MLP with ReLU, and a softplus
     output (reflectivity >= 0). Optionally a mirror lobe: Gamma = a_d + a_s * exp(s1 cos 2phi + s2 sin 2phi - |s|),
     phi the direction from the cell to the sensor, which is a diffuse point plus a two-sided mirror.
  5. Adam, full batch.
"""
import numpy as np
import scipy.sparse as sp
from scipy.signal import fftconvolve

C = 343.0
F1, F2, FC = 20e3, 80e3, 50e3
FREQ = np.arange(F1, F2 + 1, 250.0)
_x = (FREQ - F1) / (F2 - F1)
_ALPHA = 0.2                                   # Tukey taper of the band edges
W = np.ones_like(FREQ)
_e = _x < _ALPHA / 2
W[_e] = 0.5 * (1 - np.cos(2 * np.pi * _x[_e] / _ALPHA))
_e = _x > 1 - _ALPHA / 2
W[_e] = 0.5 * (1 - np.cos(2 * np.pi * (1 - _x[_e]) / _ALPHA))
W = W / W.sum()

DR = 1e-3                                      # range bin, m
HALF = 0.24                                    # field: [-HALF, HALF]^2 around the origin
CELL = 4e-3                                    # cell of the rendering grid, m
LOBE_SCALE = 25.0                              # the network outputs the lobe sharpness varsigma / 25, so that narrow lobes are reachable


# ----------------------------------------------------------------------------- poses and geometry
def ring(n, radius=1.0, start=0.0, span=360.0, endpoint=False):
    """Poses x_t = [x_w, y_w, gamma] on a circle around the origin, looking at the origin."""
    a = np.radians(start + np.linspace(0, span, n, endpoint=endpoint))
    x, y = radius * np.cos(a), radius * np.sin(a)
    return np.stack([x, y, np.arctan2(-y, -x)], 1)


def grid(cell=CELL, half=HALF):
    g = np.arange(-half + cell / 2, half, cell)
    X, Y = np.meshgrid(g, g, indexing="ij")    # X along x_w (rows), Y along y_w (columns)
    return g, np.stack([X.ravel(), Y.ravel()], 1)


def to_sensor(pose, pts):
    """Range and azimuth (rad, positive to the left) of world points seen from a pose."""
    d = pts - pose[:2]
    R = np.hypot(d[:, 0], d[:, 1])
    th = np.arctan2(d[:, 1], d[:, 0]) - pose[2]
    th = (th + np.pi) % (2 * np.pi) - np.pi
    return R, th


def view_angle(pose, pts):
    """Direction (rad, in the world) from each point towards the sensor, the direction of ensonification."""
    d = pose[:2] - pts
    return np.arctan2(d[:, 1], d[:, 0])


# ----------------------------------------------------------------------------- scenes
def posts(points, amps=None):
    points = np.asarray(points, float)
    amps = np.ones(len(points)) if amps is None else np.asarray(amps, float)
    return [("point", p, a) for p, a in zip(points, amps)]


def plate(center, normal_deg, length, amp_per_m, spacing=5e-4):
    """A flat plate (seen from above: a segment), both faces reflect. Physical optics: points in phase, weighted by
    the cosine of the incidence angle."""
    n = np.radians(normal_deg)
    t = np.array([-np.sin(n), np.cos(n)])
    s = np.arange(-length / 2 + spacing / 2, length / 2, spacing)
    pts = np.asarray(center) + s[:, None] * t
    return [("plate", pts, amp_per_m * spacing, np.array([np.cos(n), np.sin(n)]))]


def reflector_terms(scene, pose):
    """List of (R, theta, complex amplitude per frequency or scalar) for all elementary points of a scene."""
    out = []
    for item in scene:
        if item[0] == "point":
            R, th = to_sensor(pose, item[1][None])
            out.append((R, th, np.array([item[2]])))
        else:
            _, pts, a, nrm = item
            R, th = to_sensor(pose, pts)
            d = (pose[:2] - pts) / R[:, None]
            cosx = np.abs(d @ nrm)
            out.append((R, th, a * cosx))
    R = np.concatenate([o[0] for o in out])
    th = np.concatenate([o[1] for o in out])
    a = np.concatenate([o[2] for o in out])
    return R, th, a


# ----------------------------------------------------------------------------- the measured echoes
def ertis_py():
    import scipy.io
    from pathlib import Path
    m = scipy.io.loadmat(Path(__file__).resolve().parents[1] / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    return m - m.mean(0)                        # [N x 2], columns p_y, p_z in m


def measure(scene, poses, rgrid, ugrid=None, py=None, noise=0.0, rng=None, freq=None):
    """Complex matched-filter output y_t(r) (one microphone, ugrid None) or the broadband delay-and-sum image
    y_t(r, u) of an array with microphone positions py along y. Amplitudes are such that a reflector of amplitude 1 at
    1 m gives a peak of 1 (one microphone) at r = R. Spreading 1/R^2 (out and back).
    Plate points get an extra factor j f / f_c (the physical-optics 1/lambda), points none."""
    freq = FREQ if freq is None else freq
    w = W if freq is FREQ else np.ones(len(freq)) / len(freq)
    E = np.exp(1j * 4 * np.pi * np.outer(rgrid, freq) / C)          # [N_r x F]
    out = []
    for pose in poses:
        R, th, a = reflector_terms(scene, pose)
        ph = np.exp(-1j * 4 * np.pi * np.outer(R, freq) / C) * (a / R ** 2)[:, None]   # [Q x F]
        if ugrid is None:
            Y = (ph * w).sum(0)                                         # [F]
            y = E @ Y
        else:
            uq = np.sin(th)
            # B(f, u_q - u) = 1/N sum_i exp(j 2 pi f p_y(i) (u_q - u) / c)
            Y = np.zeros((len(freq), len(ugrid)), complex)
            for i in range(len(py)):
                A = np.exp(1j * 2 * np.pi * np.outer(freq, py[i] * (uq[:, None] - ugrid[None, :]).ravel()) / C)
                A = A.reshape(len(freq), len(uq), len(ugrid))
                Y += np.einsum("qf,fqu->fu", ph, A)
            Y *= w[:, None] / len(py)
            y = E @ Y                                                   # [N_r x U]
        if noise > 0:
            y = y + noise * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape)) / np.sqrt(2)
        out.append(y)
    return np.array(out)


# ----------------------------------------------------------------------------- the renderer
def range_kernel(half_bins=8):
    d = np.arange(-half_bins, half_bins + 1) * DR
    h = (W[None, :] * np.exp(1j * 4 * np.pi * np.outer(d, FREQ - FC) / C)).sum(1)
    return np.abs(h) ** 2                                               # K_r, 1 at 0


def beam_kernel(py, du, half_bins):
    d = np.arange(-half_bins, half_bins + 1) * du
    B = np.exp(1j * 2 * np.pi * FREQ[:, None, None] * py[None, :, None] * d[None, None, :] / C).mean(1)  # [F x U]
    return (W[:, None] ** 2 * np.abs(B) ** 2).sum(0) / (W ** 2).sum()  # broadband B^2, 1 at 0


class Renderer:
    """Energy image of a field (Gamma per cell and per pose): bilinear splat into (r, u), then a convolution with
    K_r(r) B^2(u). With ugrid None, one microphone, range only."""

    def __init__(self, poses, cells, rgrid, ugrid=None, py=None):
        self.poses, self.rgrid, self.ugrid = poses, rgrid, ugrid
        self.nr = len(rgrid)
        self.nu = 1 if ugrid is None else len(ugrid)
        G = len(cells)
        mats, self.R, self.phi = [], [], []
        for pose in poses:
            R, th = to_sensor(pose, cells)
            self.R.append(R)
            self.phi.append(view_angle(pose, cells))
            fr = (R - rgrid[0]) / DR
            r0 = np.floor(fr).astype(int)
            wr = fr - r0
            if ugrid is None:
                rows = [r0, r0 + 1]
                ws = [1 - wr, wr]
            else:
                du = ugrid[1] - ugrid[0]
                fu = (np.sin(th) - ugrid[0]) / du
                u0 = np.floor(fu).astype(int)
                wu = fu - u0
                rows, ws = [], []
                for a, b, wa, wb in ((0, 0, 1 - wr, 1 - wu), (1, 0, wr, 1 - wu), (0, 1, 1 - wr, wu), (1, 1, wr, wu)):
                    rr, uu = r0 + a, u0 + b
                    ok = (uu >= 0) & (uu < self.nu)
                    rows.append(np.where(ok, rr * self.nu + uu, -1))
                    ws.append(wa * wb * ok)
            ws = [w_ / R ** 4 for w_ in ws]
            rr = np.concatenate(rows)
            vv = np.concatenate(ws)
            cc = np.tile(np.arange(G), len(rows))
            ok = (rr >= 0) & (rr < self.nr * self.nu) & (vv != 0)
            mats.append(sp.csr_matrix((vv[ok], (rr[ok], cc[ok])), shape=(self.nr * self.nu, G)))
        self.S = mats
        self.R = np.array(self.R)
        self.phi = np.array(self.phi)
        k = range_kernel()
        if ugrid is None:
            self.K = k[:, None]
        else:
            du = ugrid[1] - ugrid[0]
            hb = int(round(0.3 / du))
            self.K = k[:, None] * beam_kernel(py, du, hb)[None, :]
        self.Kf = self.K[::-1, ::-1]

    def render(self, g2):
        """g2: [T x G] Gamma^2. Returns the energy image [T x N_r x N_u]."""
        out = np.empty((len(self.S), self.nr, self.nu))
        for t, S in enumerate(self.S):
            out[t] = fftconvolve((S @ g2[t]).reshape(self.nr, self.nu), self.K, mode="same")
        return out

    def adjoint(self, dE):
        out = np.empty((len(self.S), self.S[0].shape[1]))
        for t, S in enumerate(self.S):
            out[t] = S.T @ fftconvolve(dE[t], self.Kf, mode="same").ravel()
        return out


# ----------------------------------------------------------------------------- the field
def softplus(z):
    return np.logaddexp(0, z)


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))


class MLP:
    def __init__(self, sizes, rng):
        self.Ws, self.bs = [], []
        for a, b in zip(sizes[:-1], sizes[1:]):
            self.Ws.append((rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32))
            self.bs.append(np.zeros(b, np.float32))

    def params(self):
        return self.Ws + self.bs

    def forward(self, X):
        self.cache = [X]
        h = X
        for k, (Wk, bk) in enumerate(zip(self.Ws, self.bs)):
            z = h @ Wk + bk
            h = np.maximum(z, 0) if k < len(self.Ws) - 1 else z
            self.cache.append(h)
        return h

    def backward(self, dY):
        gW, gb = [None] * len(self.Ws), [None] * len(self.Ws)
        d = dY.astype(np.float32)
        for k in range(len(self.Ws) - 1, -1, -1):
            h = self.cache[k]
            gW[k] = h.T @ d
            gb[k] = d.sum(0)
            if k > 0:
                d = (d @ self.Ws[k].T) * (self.cache[k] > 0)
        return gW + gb


def features(cells, B):
    """Fourier features e(p) = [p / HALF, sin(2 pi B p), cos(2 pi B p)] (B in cycles per m), [G x (2 + 2 N_e)]."""
    if B is None:
        return (cells / HALF).astype(np.float32)
    z = 2 * np.pi * cells @ B.T
    return np.concatenate([cells / HALF, np.sin(z), np.cos(z)], 1).astype(np.float32)


class Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]
        self.t = 0

    def step(self, grads, lr=None):
        self.t += 1
        lr = self.lr if lr is None else lr
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            mh = m / (1 - self.b1 ** self.t)
            vh = v / (1 - self.b2 ** self.t)
            p -= (lr * mh / (np.sqrt(vh) + self.eps)).astype(p.dtype)


class Field:
    """kind: 'mlp' (Fourier features if B is given), or 'grid' (one free value per cell). mirror: add a mirror lobe."""

    def __init__(self, cells, kind="mlp", B=None, hidden=64, mirror=False, seed=0):
        rng = np.random.default_rng(seed)
        self.cells, self.kind, self.mirror = cells, kind, mirror
        self.nout = 4 if mirror else 1
        if kind == "grid":
            self.Z = np.full((len(cells), self.nout), -6.0, np.float32)
            self.Z[:, 1:] = 0.0
            self.plist = [self.Z]
        else:
            self.X = features(cells, B)
            self.net = MLP([self.X.shape[1], hidden, hidden, self.nout], rng)
            self.net.bs[-1][0] = -6.0
            if mirror:
                self.net.bs[-1][1] = -6.0
            self.plist = self.net.params()
        self.nparam = sum(p.size for p in self.plist)

    def outputs(self):
        return self.Z if self.kind == "grid" else self.net.forward(self.X)

    def gamma(self, phi, Z=None):
        """Gamma [T x G] for the view directions phi [T x G] (rad, world)."""
        Z = self.outputs() if Z is None else Z
        ad = softplus(Z[:, 0])
        if not self.mirror:
            return np.broadcast_to(ad, phi.shape), None
        as_ = softplus(Z[:, 1])
        s1, s2 = LOBE_SCALE * Z[:, 2], LOBE_SCALE * Z[:, 3]
        sn = np.sqrt(s1 ** 2 + s2 ** 2 + 1e-6)
        lobe = np.exp(s1 * np.cos(2 * phi) + s2 * np.sin(2 * phi) - sn)
        return ad + as_ * lobe, (Z, ad, as_, s1, s2, sn, lobe)

    def backward(self, phi, dG, aux):
        """dG: dL/dGamma [T x G]. Returns the gradients of the parameters."""
        if self.mirror:
            Z, ad, as_, s1, s2, sn, lobe = aux
        else:
            Z = self.Z if self.kind == "grid" else self.net.cache[-1]
        dZ = np.zeros((Z.shape[0], self.nout), np.float32)
        dZ[:, 0] = dG.sum(0) * sigmoid(Z[:, 0])
        if self.mirror:
            dl = dG * as_
            dZ[:, 1] = (dG * lobe).sum(0) * sigmoid(Z[:, 1])
            dZ[:, 2] = LOBE_SCALE * (dl * lobe * (np.cos(2 * phi) - s1 / sn)).sum(0)
            dZ[:, 3] = LOBE_SCALE * (dl * lobe * (np.sin(2 * phi) - s2 / sn)).sum(0)
        if self.kind == "grid":
            return [dZ]
        return self.net.backward(dZ)


def train(field, rend, data, iters=1500, lr=3e-3, eps=1e-4, log_every=50):
    """Fit the field to measured envelopes data [T x N_r x N_u] through the renderer. Loss: mean squared error of the
    envelope. Returns the loss history."""
    opt = Adam(field.plist, lr)
    hist = []
    n = data.size
    for it in range(iters):
        G, aux = field.gamma(rend.phi)
        E = rend.render(G ** 2)
        env = np.sqrt(E + eps)
        res = env - data
        loss = float((res ** 2).mean())
        dE = 2 * res / env / 2 / n
        dg2 = rend.adjoint(dE)
        grads = field.backward(rend.phi, 2 * G * dg2, aux)
        lr_it = lr * (0.5 * (1 + np.cos(np.pi * it / iters)) * 0.9 + 0.1)
        opt.step(grads, lr_it)
        if it % log_every == 0 or it == iters - 1:
            hist.append((it, loss))
    return np.array(hist)


def predict(field, rend, eps=1e-4):
    G, _ = field.gamma(rend.phi)
    return np.sqrt(rend.render(G ** 2) + eps)


def rel_error(pred, ref):
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))
