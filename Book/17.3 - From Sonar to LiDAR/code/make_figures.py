"""Figures and numbers for book note 19.3, "From Sonar to LiDAR". Writes figures/*.pdf and figures/numbers.tex.

A toy version of Balemans et al. (IEEE Access 2021) that runs on a CPU in a few minutes, in numpy only:

* a 2D world generator (corridors and rooms with doorways, pillars, rough scatterers on the walls, and a few
  reflectors above or below the lidar plane, such as table edges),
* a 2D lidar (ray casting, 61 beams from -90 to +90 deg, 6 m maximum range),
* a sonar image P(r, theta) made from a list of echoes (specular points of walls, concave corners, free edges,
  pillars, rough scatterers), each blurred by the narrowband beam pattern of a Hann-tapered 16-microphone ULA at
  40 kHz and a 3 cm range blur, in dB over a 70 dB dynamic range,
* a small beam-wise MLP (two hidden layers, shared over all beams, so a convolution in azimuth) that maps a window of
  the image around each lidar beam, a global summary and a nearest-echo hint to a range and an error scale, trained
  with the Laplace negative log-likelihood (Adam, hand-written backprop),
* two baselines: the nearest echo per azimuth, and a nearest-neighbour copy of a training scan.

Simulated data and trained weights are cached in results/*.npz (delete them to resimulate or retrain, about
15 minutes on a busy CPU). The test scenes are replayed from their seeds for the seen and phantom labels.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
RES = HERE / "results"
VERSION = "v5"

C = 343.0
F0 = 40e3                       # frequency of the narrowband ULA (Hz)
LAM = C / F0
N_MIC = 16                      # ULA along y, d = lambda / 2
D_MIC = LAM / 2
R_MAX = 6.0                     # lidar and image maximum range (m)
TH = np.deg2rad(np.arange(-90, 91, 3.0))          # azimuth grid of image and lidar (61 beams)
Q = TH.size
DR = 0.1
RG = (np.arange(60) + 0.5) * DR                   # range bins of the image (m)
FLOOR_DB = -70.0                                  # image floor (dB re amplitude 1)
GATE_DEG = 5.0                                    # elevation gate of the 2D array (deg)
SEEN_DTH = np.deg2rad(3.1)                        # an echo supports a beam within one beam
SEEN_DR = 0.25                                    # and within this range (m)
N_TRAIN, N_TEST = 20000, 3000
NH = 256                                          # hidden units per layer
DENS_MAX = 4.0                                    # rough scatterers per m of wall, training range
INK = "#222222"


# ------------------------------------------------------------------ geometry
def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def cast(th, segs, pills):
    """Distance along the rays th from the origin to the first wall segment or pillar (inf if none)."""
    d = np.stack([np.cos(th), np.sin(th)], 1)                         # [R, 2]
    out = np.full(th.size, np.inf)
    if len(segs):
        p0, p1 = segs[:, 0], segs[:, 1]                               # [S, 2]
        e = p1 - p0
        den = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (p0[None, :, 0] * e[None, :, 1] - p0[None, :, 1] * e[None, :, 0]) / den
            t = (p0[None, :, 0] * d[:, None, 1] - p0[None, :, 1] * d[:, None, 0]) / den
        ok = (np.abs(den) > 1e-12) & (s > 1e-6) & (t >= 0) & (t <= 1)
        out = np.minimum(out, np.where(ok, s, np.inf).min(1))
    for c, rad in pills:
        b = d @ c
        disc = b ** 2 - (c @ c - rad ** 2)
        s = np.where(disc > 0, b - np.sqrt(np.maximum(disc, 0)), np.inf)
        out = np.minimum(out, np.where(s > 0, s, np.inf))
    return out


def make_scene(rng, dens, offplane=True):
    """A corridor or room in the sensor frame. Returns walls, echoes (in plane), off-plane reflectors."""
    W = rng.uniform(1.2, 6.0)
    a = rng.uniform(0.3, 0.7) * W                       # left wall at y' = a, right wall at y' = a - W
    Lend = rng.uniform(1.5, 10.0)
    has_end = rng.random() < 0.85
    walls, corners, edges = [], [], []
    for side, yw in ((1, a), (-1, a - W)):
        xs = [-8.0]
        ngap = rng.integers(0, 3)
        gaps = sorted(rng.uniform(0.3, max(0.4, min(Lend, 7) - 1.3), ngap))
        last = -8.0
        for g in gaps:
            w = rng.uniform(0.8, 1.2)
            if g < last + 0.3 or g + w > (Lend if has_end else 12) - 0.2:
                continue
            xs += [g, g + w]
            last = g + w
            depth = rng.uniform(1.5, 4.0)                 # back wall of the room behind the doorway
            walls.append([[g - 2.0, yw + side * depth], [g + w + 2.0, yw + side * depth]])
            edges += [[g, yw], [g + w, yw]]
        xs.append(Lend if has_end else 14.0)
        for k in range(0, len(xs), 2):
            walls.append([[xs[k], yw], [xs[k + 1], yw]])
        if has_end:
            corners.append([Lend, yw])
    if has_end:
        walls.append([[Lend, a - W], [Lend, a]])
    pills = []
    for _ in range(rng.integers(0, 4)):
        rad = rng.uniform(0.04, 0.3)
        x = rng.uniform(0.8, max(1.0, min(Lend, 6) - 0.4))
        y = rng.uniform(a - W + rad + 0.25, a - rad - 0.25)
        pills.append((np.array([x, y]), rad))
    rough = []                                           # rough scatterers on the walls, within 7 m
    for p0, p1 in walls:
        p0, p1 = np.array(p0), np.array(p1)
        L = np.linalg.norm(p1 - p0)
        n = rng.poisson(dens * L * 0.6) if L > 0 else 0
        for t in rng.random(n):
            q = p0 + t * (p1 - p0)
            if np.hypot(*q) < 7.0:
                rough.append(q)
    off = []
    if offplane:
        for _ in range(rng.integers(0, 4)):
            x = rng.uniform(0.5, max(0.6, min(Lend, 5) - 0.2))
            y = rng.uniform(a - W + 0.2, a - 0.2)
            z = rng.choice([-1, 1]) * rng.uniform(0.25, 0.9)
            off.append([x, y, z])
    # rotate everything into the sensor frame
    R = rot(rng.uniform(-np.deg2rad(35), np.deg2rad(35)))
    walls = np.array(walls) @ R.T
    corners = np.array(corners).reshape(-1, 2) @ R.T
    edges = np.array(edges).reshape(-1, 2) @ R.T
    rough = np.array(rough).reshape(-1, 2) @ R.T
    pills = [(R @ c, rad) for c, rad in pills]
    off = np.array(off).reshape(-1, 3)
    if len(off):
        off[:, :2] = off[:, :2] @ R.T
    return dict(walls=walls, corners=corners, edges=edges, rough=rough, pills=pills, off=off,
                rough_sig=rng.uniform(0.002, 0.01, len(rough)))


def echoes(sc, rng):
    """In-plane echoes [r, theta, amplitude, kind] and off-plane echoes [r3, theta_true, phi, amplitude]."""
    out = []
    walls, pills = sc["walls"], sc["pills"]

    def add(pts, amp_fn, kind):
        for p in np.atleast_2d(pts):
            if p.size == 0:
                continue
            r, th = np.hypot(*p), np.arctan2(p[1], p[0])
            if r > R_MAX + 0.3 or abs(th) > np.pi / 2 or r < 0.1:
                continue
            if cast(np.array([th]), walls, pills)[0] < r - 0.02:
                continue
            out.append([r, th, amp_fn(r), kind])

    for p0, p1 in walls:                                 # specular point: foot of the perpendicular
        e = p1 - p0
        t = -(p0 @ e) / (e @ e)
        if 0 <= t <= 1:
            add(p0 + t * e, lambda r: 1 / (2 * r), 0)
    add(sc["corners"], lambda r: 1 / (2 * r), 1)        # concave corner, retro-reflecting
    add(sc["edges"], lambda r: 0.02 / r ** 2, 2)        # free edge (door frame)
    for c, rad in pills:                                # pillar, nearest point
        add(c * (1 - rad / np.linalg.norm(c)), lambda r, rad=rad: 0.5 * rad / r ** 2, 3)
    for q, s in zip(sc["rough"], sc["rough_sig"]):
        add(q, lambda r, s=s: s / r ** 2, 4)
    ins = np.array(out).reshape(-1, 4)
    if len(ins):
        ins[:, 2] *= 10 ** (rng.normal(0, 3, len(ins)) / 20)
    offs = []
    for x, y, z in sc["off"]:
        rh, th = np.hypot(x, y), np.arctan2(y, x)
        if abs(th) > np.pi / 2 or cast(np.array([th]), walls, pills)[0] < rh - 0.02:
            continue
        r3 = np.sqrt(rh ** 2 + z ** 2)
        offs.append([r3, th, np.arcsin(z / r3), 0.03 / r3 ** 2 * 10 ** (rng.normal(0, 3) / 20)])
    return ins, np.array(offs).reshape(-1, 4)


TAPER = np.hanning(N_MIC + 2)[1:-1]                 # Hann taper on the ULA (10.1), sidelobes near -31 dB
PY = (np.arange(1, N_MIC + 1) - (N_MIC + 1) / 2) * D_MIC


def bp_ula(du):
    """Narrowband beam pattern of the tapered ULA versus the difference in direction cosine u_y."""
    ph = np.exp(1j * 2 * np.pi / LAM * du[..., None] * PY)
    return np.abs(ph @ TAPER) / TAPER.sum()


def beam3db():
    """-3 dB main-lobe width (degrees) of the Hann-tapered ULA straight ahead, from its beam pattern."""
    u = np.linspace(0, 0.5, 200001)
    return 2 * np.rad2deg(np.arcsin(u[np.argmax(bp_ula(u) < 10 ** (-3 / 20))]))


def image(ins, offs, mode, rng):
    """Sonar image in dB. mode 'plane': no off-plane echoes, 'ula': folded at u_y = sin(theta) cos(phi),
    'gate': a 2D array that measures elevation and drops |phi| > GATE_DEG."""
    pts = [ins[:, :3]]
    if mode != "plane" and len(offs):
        o = offs
        if mode == "gate":
            o = o[np.abs(np.rad2deg(o[:, 2])) <= GATE_DEG]
        if len(o):
            th_app = np.arcsin(np.sin(o[:, 1]) * np.cos(o[:, 2]))
            pts.append(np.stack([o[:, 0], th_app, o[:, 3]], 1))
    p = np.concatenate(pts, 0)
    P = 10 ** (FLOOR_DB / 10) * rng.exponential(1, (RG.size, Q))
    if len(p):
        B = bp_ula(np.sin(TH)[None, :] - np.sin(p[:, 1])[:, None]) ** 2      # [E, Q]
        lo = (RG - DR / 2)[None, :] - p[:, 0][:, None]                     # range blur of 3 cm, integrated
        G = 0.5 * (erf((lo + DR) / (0.03 * np.sqrt(2))) - erf(lo / (0.03 * np.sqrt(2))))   # over each bin [E, R]
        P += np.einsum("e,er,eq->rq", p[:, 2] ** 2, G, B)
    return 10 * np.log10(P)


SONAR_HALF = np.deg2rad(5.0)                      # half the -3 dB width of the tapered ULA beam


def seen_mask(ins, rl):
    """Beam q is seen when the first echo (in range) that the sonar hears within its beam around theta_q, 15 dB
    above the floor, lies within SEEN_DR of the lidar range: the sonar's own first return is the lidar's surface."""
    m = np.zeros(Q, bool)
    if len(ins):
        e = ins[20 * np.log10(ins[:, 2]) > FLOOR_DB + 15]
        if len(e):
            inb = np.abs(e[:, 1][:, None] - TH[None, :]) <= SONAR_HALF          # [E, Q]
            first = np.where(inb, e[:, 0][:, None], np.inf).min(0)
            m = np.abs(first - rl) <= SEEN_DR
    return m


def dataset(n, seed, dens=None, keep=None):
    """n random scenes: sonar images (three modes), lidar scans, seen masks. keep: a list that receives the
    off-plane echoes of every scene."""
    rng = np.random.default_rng(seed)
    X = {m: np.zeros((n, RG.size * Q), np.float32) for m in ("plane", "ula", "gate")}
    Y = np.zeros((n, Q), np.float32)
    S = np.zeros((n, Q), bool)
    for k in range(n):
        dk = rng.uniform(0, DENS_MAX) if dens is None else dens
        sc = make_scene(rng, dk)
        rl = np.minimum(cast(TH, sc["walls"], sc["pills"]), R_MAX)
        ins, offs = echoes(sc, rng)
        for m in X:
            X[m][k] = np.clip((image(ins, offs, m, rng) - FLOOR_DB) / -FLOOR_DB, 0, 1).ravel()
        Y[k], S[k] = rl, seen_mask(ins, rl)
        if keep is not None:
            keep.append((ins, offs))
    return X, Y, S


def phantom_mask(offs_list, Y):
    """Beams in which a folded off-plane echo (|phi| > gate, 15 dB above the floor) appears in the ULA image in front
    of the lidar range: a phantom obstacle for anyone who reads the ULA image as a scan."""
    P = np.zeros(Y.shape, bool)
    for k, (_, o) in enumerate(offs_list):
        if not len(o):
            continue
        o = o[(np.abs(np.rad2deg(o[:, 2])) > GATE_DEG) & (20 * np.log10(o[:, 3]) > FLOOR_DB + 15)]
        if not len(o):
            continue
        th_app = np.arcsin(np.sin(o[:, 1]) * np.cos(o[:, 2]))
        P[k] = ((np.abs(th_app[:, None] - TH[None, :]) <= SEEN_DTH)
                & (o[:, 0][:, None] < Y[k][None, :] - SEEN_DR)).any(0)
    return P


# ------------------------------------------------------------------ the network
class MLP:
    """Sonar image -> (mean range, log error scale) per beam. Two hidden ReLU layers, Laplace NLL, Adam."""

    def __init__(self, n_in, n_h, n_out, rng):
        sz = [n_in, n_h, n_h, 2 * n_out]
        self.p = []
        for a, b in zip(sz[:-1], sz[1:]):
            self.p += [rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32), np.zeros(b, np.float32)]
        self.p[-1][n_out:] = -2.0
        self.n_out = n_out
        self.m = [np.zeros_like(x) for x in self.p]
        self.v = [np.zeros_like(x) for x in self.p]
        self.t = 0

    def forward(self, x):
        W1, b1, W2, b2, W3, b3 = self.p
        h1 = np.maximum(x @ W1 + b1, 0)
        h2 = np.maximum(h1 @ W2 + b2, 0)
        o = h2 @ W3 + b3
        mu, s = o[:, :self.n_out], np.clip(o[:, self.n_out:], -7, 1)
        return mu, s, (x, h1, h2, o)

    def step(self, x, y, lr, joint, wd=1e-5):
        mu, s, (x, h1, h2, o) = self.forward(x)
        r = y - mu
        if joint:                                    # Laplace NLL: |r| e^-s + s
            g_mu = -np.sign(r) * np.exp(-s)
            g_s = (1 - np.abs(r) * np.exp(-s)) * ((o[:, self.n_out:] > -7) & (o[:, self.n_out:] < 1))
        else:                                        # warm-up: L1 on the mean only
            g_mu, g_s = -np.sign(r), np.zeros_like(s)
        go = np.concatenate([g_mu, g_s], 1) / x.shape[0]
        W1, b1, W2, b2, W3, b3 = self.p
        g = [None] * 6
        g[4], g[5] = h2.T @ go, go.sum(0)
        gh2 = (go @ W3.T) * (h2 > 0)
        g[2], g[3] = h1.T @ gh2, gh2.sum(0)
        gh1 = (gh2 @ W2.T) * (h1 > 0)
        g[0], g[1] = x.T @ gh1, gh1.sum(0)
        self.t += 1
        for k in range(6):
            if k % 2 == 0:
                g[k] = g[k] + wd * self.p[k]
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            self.p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)

    def predict(self, x):
        mu, s, _ = self.forward(x)
        return mu * R_MAX, np.exp(s) * R_MAX


HW = 6                                            # half window of the beam-wise network (beams, +-18 deg)
NF = (2 * HW + 1) * RG.size + Q + RG.size + 2 + 3               # features per beam


def feats(X, q):
    """Features of beam q of each image: the window of +-HW beams around it (all ranges), the maximum over range of
    every column and over azimuth of every range bin (global context), sin and cos of the beam's azimuth, and the
    nearest-echo range of the beam and its two neighbors (a classical hint)."""
    I = X.reshape(-1, RG.size, Q).astype(np.float32)
    if I.dtype != np.float32 or I.max() > 1.5:
        I = I / 255.0
    Ip = np.pad(I, ((0, 0), (0, 0), (HW, HW)))
    idx = q[:, None] + np.arange(2 * HW + 1)[None, :]
    win = Ip[np.arange(I.shape[0])[:, None], :, idx]                   # [n, 2HW+1, R]
    ne = np.pad(nearest_echo(I) / R_MAX, ((0, 0), (1, 1)), mode="edge")    # hint: nearest echo of q-1, q, q+1
    hint = ne[np.arange(I.shape[0])[:, None], q[:, None] + np.arange(3)[None, :]]
    return np.concatenate([win.reshape(I.shape[0], -1), I.max(1), I.max(2),
                           np.sin(TH[q])[:, None], np.cos(TH[q])[:, None], hint], 1).astype(np.float32)


def predict_scans(net, X):
    mu, sg = np.zeros((X.shape[0], Q), np.float32), np.zeros((X.shape[0], Q), np.float32)
    for b in range(0, X.shape[0], 200):
        xb = X[b:b + 200]
        n = xb.shape[0]
        rep = np.repeat(np.arange(n), Q)
        f = feats(xb[rep], np.tile(np.arange(Q), n))
        m, s = net.predict(f)
        mu[b:b + n], sg[b:b + n] = m.reshape(n, Q), s.reshape(n, Q)
    return mu, sg


def train(X, Y, seed, epochs=18, n_h=NH, per_scene=12):
    """Beam-wise training: every epoch, per_scene random beams of every scene."""
    rng = np.random.default_rng(seed)
    net = MLP(NF, n_h, 1, rng)
    n = X.shape[0]
    for ep in range(epochs):
        lr = 2e-3 * (0.9 ** ep)
        sc = np.repeat(rng.permutation(n), per_scene)
        q = rng.integers(0, Q, sc.size)
        perm = rng.permutation(sc.size)
        sc, q = sc[perm], q[perm]
        for b in range(0, sc.size, 512):
            j, qq = sc[b:b + 512], q[b:b + 512]
            net.step(feats(X[j], qq), (Y[j, qq] / R_MAX)[:, None], lr, joint=ep >= 3)
        if ep % 5 == 4:
            mu, sg = predict_scans(net, X[:300])
            print(f"  epoch {ep + 1}: train median |err| {np.median(np.abs(mu - Y[:300])):.3f} m", flush=True)
    return net


def nearest_echo(X):
    """Classical baseline: in every azimuth column, the range of the first bin that is above floor + 20 dB and within
    20 dB of the strongest pixel at that range (so that sidelobes of strong echoes do not count), else R_MAX."""
    I = X.reshape(-1, RG.size, Q).astype(np.float32)
    if I.max() > 1.5:
        I = I / 255.0
    I = I * -FLOOR_DB + FLOOR_DB
    hit = (I > FLOOR_DB + 20) & (I > I.max(2, keepdims=True) - 20)
    first = np.where(hit.any(1), hit.argmax(1), -1)                       # [n, Q]
    k = np.maximum(first, 0)[:, None, :] + np.arange(3)[None, :, None]    # refine to the peak in the next 2 bins
    k = np.minimum(k, RG.size - 1)
    pk = np.take_along_axis(I, k, 1).argmax(1)
    kk = np.minimum(np.maximum(first, 0) + pk, RG.size - 1)
    return np.where(first >= 0, RG[kk], R_MAX)


def nn_copy(Xtr, Ytr, Xte):
    Xtr = Xtr.astype(np.float32) / 255.0
    Xte = Xte.astype(np.float32) / 255.0
    out = np.zeros((Xte.shape[0], Q), np.float32)
    n2 = (Xtr ** 2).sum(1)
    for b in range(0, Xte.shape[0], 500):
        d = n2[None, :] - 2 * Xte[b:b + 500] @ Xtr.T
        out[b:b + 500] = Ytr[d.argmin(1)]
    return out


# ------------------------------------------------------------------ cache
def u8(x):
    return np.round(x * 255).astype(np.uint8)


def get_all():
    RES.mkdir(exist_ok=True)
    fs, fn = RES / f"sim_{VERSION}.npz", RES / f"nets_{VERSION}_hint.npz"
    if fs.exists():
        z = np.load(fs)
        sim = {k: z[k] for k in z.files}
    else:
        print("simulating training and test sets ...", flush=True)
        Xtr, Ytr, Str = dataset(N_TRAIN, 1)
        Xte, Yte, Ste = dataset(N_TEST, 2)
        sim = dict(Ytr=Ytr, Yte=Yte, Ste=Ste, dens=np.array([0.0, 0.5, 1.0, 2.0, 4.0]))
        for m in ("plane", "ula", "gate"):
            sim[f"Xtr_{m}"], sim[f"Xte_{m}"] = u8(Xtr[m]), u8(Xte[m])
        for k, dval in enumerate(sim["dens"]):
            Xd, Yd, Sd = dataset(800, 100 + k, dens=dval)
            sim[f"Xd{k}"], sim[f"Yd{k}"], sim[f"Sd{k}"] = u8(Xd["plane"]), Yd, Sd
        np.savez_compressed(fs, **sim)
    if fn.exists():
        z = np.load(fn)
        nets = {k: z[k] for k in z.files}
    else:
        nets = {}
        for m in ("plane", "ula", "gate"):
            print(f"training on '{m}' ...", flush=True)
            net = train(sim[f"Xtr_{m}"], sim["Ytr"], seed=7)
            for k, p in enumerate(net.p):
                nets[f"w_{m}_{k}"] = p
            nets[f"nn_{m}"] = nn_copy(sim[f"Xtr_{m}"], sim["Ytr"], sim[f"Xte_{m}"])
            if m == "plane":
                for k in range(len(sim["dens"])):
                    nets[f"nnd{k}"] = nn_copy(sim[f"Xtr_{m}"], sim["Ytr"], sim[f"Xd{k}"])
        np.savez_compressed(fn, **nets)
    D = {k: v for k, v in sim.items() if not k.startswith("Xtr")}
    D.update(nets)
    return D


def load_net(D, m):
    net = MLP(NF, NH, 1, np.random.default_rng(0))
    net.p = [D[f"w_{m}_{k}"] for k in range(6)]
    return net


# ------------------------------------------------------------------ figures
def triad(ax, s=0.45):
    ax.plot(0, 0, "o", color=INK, ms=4, zorder=6)
    ax.annotate("", xy=(0, s), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.4), zorder=6)
    ax.annotate("", xy=(-s, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4), zorder=6)
    ax.text(0.06, s, "$x$", color=MAGENTA, fontsize=9)
    ax.text(-s, 0.08, "$y$", color=TEAL, fontsize=9)


def topview(ax, sc, ins=None, lim=(-4.2, 4.2, -0.4, 6.2)):
    """Top view with x up and y to the left: plot (-y, x)."""
    for p0, p1 in sc["walls"]:
        ax.plot([-p0[1], -p1[1]], [p0[0], p1[0]], color=INK, lw=1.6, solid_capstyle="butt")
    for c, rad in sc["pills"]:
        ax.add_patch(plt.Circle((-c[1], c[0]), rad, color=INK, fill=False, lw=1.2))
    if ins is not None and len(ins):
        ax.plot(-ins[:, 0] * np.sin(ins[:, 1]), ins[:, 0] * np.cos(ins[:, 1]), "^", ms=5.5, mfc="white",
                mec=INK, mew=0.9, zorder=5, label="sonar echoes")
    ax.set_xlim(lim[0], lim[1])
    ax.set_ylim(lim[2], lim[3])
    ax.set_aspect("equal")
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_xticklabels(["4", "2", "0", "$-2$", "$-4$"])
    ax.set_xlabel("$y$ (m)")
    ax.set_ylabel("$x$ (m)")
    triad(ax)


def pick_scene(seed):
    rng = np.random.default_rng(seed)
    sc = make_scene(rng, 0.6, offplane=False)
    rl = np.minimum(cast(TH, sc["walls"], sc["pills"]), R_MAX)
    ins, offs = echoes(sc, rng)
    I = image(ins, offs, "plane", rng)
    X = np.clip((I - FLOOR_DB) / -FLOOR_DB, 0, 1).ravel()[None].astype(np.float32)
    return sc, rl, ins, I, X


def fig_idea(D, nums):
    # find a corridor-like scene with doorways and a pillar, seeded for repeatability
    for seed in range(1000, 3000):
        sc, rl, ins, I, X = pick_scene(seed)
        if (len(sc["edges"]) >= 2 and len(sc["pills"]) >= 1 and len(sc["corners"]) == 2
                and 2.0 < rl.mean() < 4.5 and len(ins) >= 5):
            break
    net = load_net(D, "plane")
    mu, sg = predict_scans(net, X)
    mu, sg = mu[0], sg[0]
    ne = nearest_echo(X)[0]
    S = seen_mask(ins, rl)
    nums["ideaSeed"] = seed
    nums["ideaSeen"] = int(S.sum())
    nums["ideaEchoes"] = len(ins)

    # Jan, 17.3 review: "this figure is just a mess. I suggest more panels". One thing in each panel: the scene,
    # the sonar image, the classical reading of it, and the prediction of the neural network.
    W, H = 6.3, 5.4
    pw, ph = 2.35, 1.72                                   # all four panels have the same size (inches)
    x0, x1 = 0.55, 3.55                                   # left edges of the two columns
    y1, y0 = 3.38, 1.08                                   # bottom edges of the two rows
    fig = plt.figure(figsize=(W, H))
    axs = [fig.add_axes([x / W, y / H, pw / W, ph / H]) for x, y in ((x0, y1), (x1, y1), (x0, y0), (x1, y0))]
    th = np.rad2deg(TH)
    lidar_kw = dict(color=INK, lw=1.3, zorder=3, label="lidar scan (truth)")

    ax = axs[0]
    topview(ax, sc, ins, lim=(-4.2, 4.2, -0.4, 6.2))
    ax.plot(-rl * np.sin(TH), rl * np.cos(TH), "o", ms=2.0, color=INK, zorder=4)
    ax.set_title("a) Top View of the Scene", loc="left")

    ax = axs[1]
    im = ax.imshow(I, origin="lower", aspect="auto", cmap=CMAP, vmin=FLOOR_DB, vmax=-10,
                   extent=[th[0] - 1.5, th[-1] + 1.5, 0, RG[-1] + DR / 2], rasterized=True)
    ax.set_title(r"b) Sonar Image $P(r, \theta)$", loc="left")
    ax.grid(False)
    cax = fig.add_axes([(x1 + pw + 0.08) / W, y1 / H, 0.08 / W, ph / H])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Level (dB)")
    cb.set_ticks([-70, -50, -30, -10])

    ax = axs[2]
    ax.plot(th, rl, **lidar_kw)
    ax.plot(th, ne, "s", ms=2.6, color=GREY, zorder=4, label="nearest echo")
    ax.set_title("c) Nearest Echo and Lidar Scan", loc="left")

    ax = axs[3]
    ax.fill_between(th, np.maximum(mu - sg, 0), mu + sg, color=MAGENTA, alpha=0.22, lw=0, zorder=2,
                    label=r"error scale $\pm\hat\sigma_{\mathrm{lid}}$")
    ax.plot(th, rl, **lidar_kw)
    ax.plot(th, mu, color=MAGENTA, lw=1.7, zorder=4, label="prediction of the neural network")
    ax.plot(th[S], np.full(S.sum(), 0.2), "^", color=INK, ms=4, zorder=5, label="beam seen by an echo")
    ax.set_title("d) Predicted and Measured Lidar Scan", loc="left")

    for ax in axs[1:]:
        ax.set_xlim(-90, 90)
        ax.set_xticks([-90, -45, 0, 45, 90])
        ax.set_ylim(0, R_MAX + 0.1)
        ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)")
        ax.set_ylabel("Range $r$ (m)")
    # one legend for the whole figure, below the panels (the lidar scan appears in a, c and d)
    h = [plt.Line2D([], [], ls="none", marker="^", ms=5.5, mfc="white", mec=INK, mew=0.9),
         plt.Line2D([], [], ls="none", marker="o", ms=2.6, color=INK),
         plt.Line2D([], [], color=INK, lw=1.3),
         plt.Line2D([], [], ls="none", marker="s", ms=2.6, color=GREY),
         plt.Line2D([], [], color=MAGENTA, lw=1.7),
         plt.Rectangle((0, 0), 1, 1, color=MAGENTA, alpha=0.22, lw=0),
         plt.Line2D([], [], ls="none", marker="^", ms=4, color=INK)]
    lab = ["sonar echo (a)", "lidar point (a)", "lidar scan (c, d)", "nearest echo (c)",
           "prediction of the neural network (d)", r"error scale $\pm\hat\sigma_{\mathrm{lid}}$ (d)",
           "beam seen by an echo (d)"]
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0),
               columnspacing=1.2, handletextpad=0.5)
    print_lines(fig).savefig(FIG / "idea.pdf")
    plt.close(fig)


def fig_results(D, nums):
    net = load_net(D, "plane")
    dens = D["dens"]
    med = {k: [] for k in ("net_s", "net_g", "nn_s", "nn_g", "ne_s", "ne_g")}
    frac = []
    for k in range(len(dens)):
        X, Y, S = D[f"Xd{k}"], D[f"Yd{k}"], D[f"Sd{k}"]
        mu, sg = predict_scans(net, X)
        for name, pr in (("net", mu), ("nn", D[f"nnd{k}"]), ("ne", nearest_echo(X))):
            e = np.abs(pr - Y)
            med[name + "_s"].append(np.median(e[S]))
            med[name + "_g"].append(np.median(e[~S]))
        frac.append(S.mean())
    for k, dval in zip((0, 4), (0, 4)):
        nums[f"fracSeen{'ABCDE'[k]}"] = f"{100 * frac[k]:.0f}"
    nums["netSeenZero"] = f"{100 * med['net_s'][0]:.0f}"
    nums["netGuessZero"] = f"{100 * med['net_g'][0]:.0f}"
    nums["netSeenFour"] = f"{100 * med['net_s'][-1]:.0f}"
    nums["netGuessFour"] = f"{100 * med['net_g'][-1]:.0f}"
    nums["neGuessZero"] = f"{100 * med['ne_g'][0]:.0f}"
    nums["neSeenZero"] = f"{100 * med['ne_s'][0]:.0f}"
    nums["nnGuessZero"] = f"{100 * med['nn_g'][0]:.0f}"
    nums["nnSeenZero"] = f"{100 * med['nn_s'][0]:.0f}"

    # on the mixed test set
    X, Y, S = D["Xte_plane"], D["Yte"], D["Ste"]
    mu, sg = predict_scans(net, X)
    e = np.abs(mu - Y)
    nums["fracSeenMix"] = f"{100 * S.mean():.0f}"
    nums["sigSeen"] = f"{100 * np.median(sg[S]):.0f}"
    nums["sigGuess"] = f"{100 * np.median(sg[~S]):.0f}"
    nums["errSeen"] = f"{100 * np.median(e[S]):.0f}"
    nums["errGuess"] = f"{100 * np.median(e[~S]):.0f}"
    nums["errNNmix"] = f"{100 * np.median(np.abs(D['nn_plane'] - Y)):.0f}"
    nums["errNetmix"] = f"{100 * np.median(e):.0f}"
    nums["errNEmix"] = f"{100 * np.median(np.abs(nearest_echo(X) - Y)):.0f}"
    nums["meanAbsErr"] = f"{100 * e.mean():.0f}"
    nums["meanSig"] = f"{100 * sg.mean():.0f}"
    nums["maeSeen"] = f"{100 * e[S].mean():.0f}"
    nums["maeGuess"] = f"{100 * e[~S].mean():.0f}"
    nums["msigSeen"] = f"{100 * sg[S].mean():.0f}"
    nums["msigGuess"] = f"{100 * sg[~S].mean():.0f}"
    nums["errNNSeenMix"] = f"{100 * np.median(np.abs(D['nn_plane'] - Y)[S]):.0f}"
    nums["errNNGuessMix"] = f"{100 * np.median(np.abs(D['nn_plane'] - Y)[~S]):.0f}"
    ne_ = np.abs(nearest_echo(X) - Y)
    nums["errNESeenMix"] = f"{100 * np.median(ne_[S]):.0f}"
    nums["errNEGuessMix"] = f"{100 * np.median(ne_[~S]):.0f}"
    nums["fracBigGuess"] = f"{100 * (e[~S] > 0.5).mean():.0f}"
    nums["fracBigSeen"] = f"{100 * (e[S] > 0.5).mean():.0f}"

    # Jan, 17.3 review: "unclear figure to me, what this actually wants to show". Two panels with one message each:
    # a) how precise the three methods are in seen and in guessed beams, b) whether the error scale of the neural
    # network tells the two apart (calibration). The scatterer sweep and the histogram were dropped.
    W, H = 6.3, 2.55
    pw, ph = 2.4, 1.75
    fig = plt.figure(figsize=(W, H))
    axs = [fig.add_axes([x / W, 0.62 / H, pw / W, ph / H]) for x in (0.6, 3.75)]
    ax = axs[0]
    ne_ = np.abs(nearest_echo(X) - Y)
    nn_ = np.abs(D["nn_plane"] - Y)
    bars = (("neural network", MAGENTA, e), ("nearest-neighbor copy", TEAL, nn_), ("nearest echo", GREY, ne_))
    w = 0.26
    for k, (lab, col, err) in enumerate(bars):
        vals = [100 * np.median(err[S]), 100 * np.median(err[~S])]
        xb = np.arange(2) + (k - 1) * w
        ax.bar(xb, vals, w * 0.92, color=col, label=lab)
        for xx, v in zip(xb, vals):
            ax.text(xx, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["seen beams", "guessed beams"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 85)
    ax.set_ylabel("Median range error (cm)")
    ax.set_title("a) Range Error of Seen and Guessed Beams", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", frameon=False)

    ax = axs[1]
    edges = np.logspace(np.log10(0.005), np.log10(2.5), 14)
    for mask, col, lab in ((S, MAGENTA, "seen beams"), (~S, TEAL, "guessed beams")):
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = mask & (sg >= lo) & (sg < hi)
            if sel.sum() > 40:
                xs.append(sg[sel].mean())
                ys.append(e[sel].mean())
        ax.plot(xs, ys, "o-", color=col, ms=4, lw=1.4, label=lab)
    ax.plot([0.005, 2.5], [0.005, 2.5], "--", color=INK, lw=0.9, label="perfect calibration")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Predicted error scale $\hat\sigma_{\mathrm{lid}}$ (m)")
    ax.set_ylabel("Mean absolute error (m)")
    ax.set_title("b) Actual Error Against Predicted Error Scale", loc="left")
    ax.legend(loc="upper left", frameon=False)
    print_lines(fig).savefig(FIG / "results.pdf")
    plt.close(fig)


def fig_elevation(D, nums, plot=True):
    """Numbers for the off-plane reflectors (folded echoes). The figure was cut in the style pass of 2026-11-24
    (plot=False), the text quotes the numbers."""
    Y, S = D["Yte"], D["Ste"]
    Ph = phantom_mask(D["replay"], Y)
    G = ~S & ~Ph
    nums["fracPhantom"] = f"{100 * Ph.mean():.1f}"
    nums["nPhantom"] = f"{Ph.sum():,}".replace(",", "{,}")
    rows = []
    for m, col, lab in (("gate", MAGENTA, "2D array, elevation gate"), ("plane", TEAL, "flat world, no off-plane reflectors"),
                        ("ula", AMBER, "ULA, off-plane echoes folded")):
        mu, sg = predict_scans(load_net(D, m), D[f"Xte_{m}"])
        e = np.abs(mu - Y)
        rows.append((lab, col, [np.median(e[S]), np.median(e[G]), np.median(e[Ph])]))
        c = m.capitalize()
        nums[f"err{c}Seen"] = f"{100 * np.median(e[S]):.0f}"
        nums[f"err{c}Guess"] = f"{100 * np.median(e[G]):.0f}"
        nums[f"err{c}Phantom"] = f"{100 * np.median(e[Ph]):.0f}"
        nums[f"sig{c}Phantom"] = f"{100 * np.median(sg[Ph]):.0f}"
    ne = nearest_echo(D["Xte_ula"])
    e = np.abs(ne - Y)
    rows.append(("nearest echo on the ULA image", GREY, [np.median(e[S]), np.median(e[G]), np.median(e[Ph])]))
    nums["errNEPhantom"] = f"{100 * np.median(e[Ph]):.0f}"

    # an example of folding: an edge 0.6 m above the plane
    x, y, z = 0.5, 0.9, 0.7
    r3 = np.sqrt(x * x + y * y + z * z)
    th, ph = np.arctan2(y, x), np.arcsin(z / r3)
    th_app = np.arcsin(np.sin(th) * np.cos(ph))
    nums["foldTh"] = f"{np.rad2deg(th):.0f}"
    nums["foldThApp"] = f"{np.rad2deg(th_app):.0f}"
    nums["foldPhi"] = f"{np.rad2deg(ph):.0f}"
    nums["foldR"] = f"{r3:.2f}"
    nums["foldRh"] = f"{np.hypot(x, y):.2f}"
    nums["gateDeg"] = f"{GATE_DEG:.0f}"
    if not plot:
        return

    fig, axs = plt.subplots(1, 2, figsize=(10.0, 2.7), gridspec_kw=dict(width_ratios=[1, 1.5], wspace=0.3))
    ax = axs[0]
    # top view of the folding: true horizontal position (filled) and where the ULA puts it (open)
    rh = np.hypot(x, y)
    ax.plot([-y], [x], "^", ms=8, color=INK, label="true position (in top view)")
    ax.plot([-r3 * np.sin(th_app)], [r3 * np.cos(th_app)], "^", ms=8, mfc="white", mec=INK, mew=1.2,
            label="where the ULA puts it")
    a = np.linspace(-np.pi / 2, np.pi / 2, 200)
    ax.plot(-rh * np.sin(a), rh * np.cos(a), ":", color=GREY, lw=0.8)
    ax.plot(-r3 * np.sin(a), r3 * np.cos(a), ":", color=GREY, lw=0.8)
    ax.plot([0, -y], [0, x], color=INK, lw=0.6)
    ax.plot([0, -r3 * np.sin(th_app)], [0, r3 * np.cos(th_app)], color=INK, lw=0.6, ls="--")
    triad(ax, 0.35)
    ax.set_xlim(1.8, -1.8)
    ax.set_xlim(-2.0, 2.0)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_xticklabels(["2", "1", "0", "$-1$", "$-2$"])
    ax.set_ylim(-0.3, 2.2)
    ax.set_aspect("equal")
    ax.set_xlabel("$y$ (m)")
    ax.set_ylabel("$x$ (m)")
    ax.set_title(f"a) Table Edge {100 * z:.0f} cm Above the Plane")

    ax = axs[1]
    xg = np.arange(3)
    w = 0.2
    for k, (lab, col, vals) in enumerate(rows):
        ax.bar(xg + (k - 1.5) * w, np.array(vals) * 100, w * 0.92, color=col, label=lab)
    ax.set_xticks(xg)
    ax.set_xticklabels(["seen", "guessed", "behind a folded echo"])
    ax.set_yscale("log")
    ax.set_ylabel("Median range error (cm)")
    ax.set_title("b) Range Error With Off-Plane Reflectors")
    h, lab = [], []
    for a_ in axs:
        for hh, ll in zip(*a_.get_legend_handles_labels()):
            h.append(hh)
            lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=9.5, frameon=False, bbox_to_anchor=(0.5, -0.2))
    fig.savefig(FIG / "elevation.pdf")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    D = get_all()
    # replay the test scenes (same seeds) for their echo lists, and label the seen beams from them
    D["replay"] = []
    D["Ste"] = dataset(N_TEST, 2, keep=D["replay"])[2]
    for k, dval in enumerate(D["dens"]):
        D[f"Sd{k}"] = dataset(800, 100 + k, dens=dval)[2]
    nums = {
        "nTrain": f"{N_TRAIN:,}".replace(",", "{,}"),
        "nTest": f"{N_TEST:,}".replace(",", "{,}"),
        "nBeams": Q,
        "nRangeBins": RG.size,
        "nInputs": f"{NF:,}".replace(",", "{,}"),
        "winDeg": f"{3 * HW:.0f}",
        "nHidden": NH,
        "nParams": f"{(NF * NH + NH + NH * NH + NH + NH * 2 + 2) / 1e6:.2f}",
        "binR": f"{100 * DR:.0f}",
        "rMax": f"{R_MAX:.0f}",
        "floorDb": f"{-FLOOR_DB:.0f}",
        "nMic": N_MIC,
        "dMic": f"{1000 * D_MIC:.1f}",
        "beamDeg": f"{beam3db():.1f}",
        "beamUni": f"{np.rad2deg(0.886 * 2 / N_MIC):.1f}",
        "seenDr": f"{100 * SEEN_DR:.0f}",
        "densMax": f"{DENS_MAX:.0f}",
    }
    # a flat wall at 1.5 m, 3 m wide in front of the sensor: angular span seen by the lidar
    span = np.rad2deg(2 * np.arctan(1.5 / 1.5))
    nums["wallSpan"] = f"{span:.0f}"
    nums["wallFrac"] = f"{100 * beam3db() / span:.0f}"
    fig_idea(D, nums)
    fig_results(D, nums)
    fig_elevation(D, nums, plot=False)
    with open(FIG / "numbers.tex", "w") as f:
        for k, v in nums.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print("numbers:", nums)


if __name__ == "__main__":
    main()
