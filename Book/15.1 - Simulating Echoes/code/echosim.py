"""echosim: the small echo simulator of the PEBM book (book note 17.1, "Simulating Echoes").

Every figure of the book that shows simulated microphone signals can be made with this module. It lives in the folder
of note 17.1 for now and may move to `common/` later (import it with `sys.path.insert(0, <note 17.1>/code)`).

The model (note 17.1, equation "model"): a scene is reduced to a list of *paths* from the emitter to every microphone.
A path is either

  * a point reflector at p_q with echo length sigma_p (m), as in Note 2 and 3.1: it scatters in all directions, the sound
    travels R1 = |p_q - e| out and R2(i) = |p_q - p(i)| back, and spreads on both legs (amplitude sigma_p / (R1 R2)), or
  * an image source e' (a mirror image of the emitter in one or more flat, smooth walls, Allen and Berkley 1979): the
    sound travels R(i) = |e' - p(i)| and spreads once over the whole path (amplitude Gamma^b / R, b reflections).

Facets of a surface (small patches with a normal and an area) are point reflectors whose echo length follows physical
optics, sigma_p(f) = j f / c * cos(vartheta) * dS (3.1, equation "po"). Dense facets (spacing < lambda / 4) therefore give
the physical-optics echo of a finite surface, edges included. Sparse random points with a scattering law give a rough
surface (speckle), as in the eRTIS simulator of `2026 - eRTIS Realistic Sim` (sondec.sim.worlds).

The spectrum of microphone i is then

    S_{M_i}(j w) = S_b(j w) * sum_n g_n(f) * D_e(u_n, f) * 10^(-A_air(f) R_{n,i} / 20) / spread_{n,i}
                   * exp(-j w R_{n,i} / c)

with exact path lengths (spherical wavefronts, near field included), fractional delays (no rounding to samples),
air absorption A_air(f) in dB/m (ISO 9613-1, as in 2.1) and an optional emitter directivity D_e. Units: the call
s_b[k] has amplitude 1 at 1 m from the emitter, and the signals are in the same units. The time origin is the start
of the call.

What it leaves out (note 17.1, section "What the Simulator Gets Wrong"): occlusion, diffraction other than what dense
facets give, multiple scattering between objects (only walls of a shoebox room give higher orders), motion during the
ping, an inhomogeneous or moving medium, and the sensor itself (direct path, interference, saturation), for which
`SensorProfile` adds the components measured on a real eRTIS.

Frame and notation as in the PEBM skill: x forward, y left, z up, microphones (0, p_y(i), p_z(i)), c = 343 m/s,
f_s = 450 kHz.

Minimal use:

    import echosim as es
    mics = es.ula(16, 4.3e-3)                                     # [N, 3]
    paths = es.points([[2.0, 0.5, 0.0]], sigma=0.025) + es.wall(es.ORIGIN, point=[0, -1, 0], normal=[0, 1, 0])
    x = es.render(paths, mics, emitter=es.ORIGIN, call=es.hyperbolic_call(), n_samples=8000)
    x = x + es.white_noise(x.shape, 1e-4, rng)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import j1

C = 343.0                 # speed of sound (m/s)
FS = 450e3                # sample rate of the eRTIS after decimation (Hz)
ORIGIN = np.zeros(3)


# ------------------------------------------------------------------ the call, the air, the emitter
def hyperbolic_call(f_start=80e3, f_end=20e3, T=2.5e-3, fs=FS, ramp=0.05):
    """The eRTIS call of the book: a hyperbolic sweep from f_start to f_end over T seconds, instantaneous frequency
    f(t) = f_start / (1 + b f_start t) with b = (1/f_end - 1/f_start) / T (Note 9), raised-cosine ramps over `ramp` of
    the duration at both ends (Note 9). Amplitude 1."""
    n = int(round(T * fs))
    t = np.arange(n) / fs
    b = (1 / f_end - 1 / f_start) / T
    x = np.sin(2 * np.pi / b * np.log1p(b * f_start * t))
    nr = max(1, int(round(ramp * n)))
    w = 0.5 - 0.5 * np.cos(np.pi * np.arange(nr) / nr)
    x[:nr] *= w
    x[-nr:] *= w[::-1]
    return x


def absorption_db_per_m(f, temp_c=20.0, rh=50.0, p_kpa=101.325):
    """Atmospheric absorption A_air(f) in dB/m after ISO 9613-1 (2.1, equation "absorption")."""
    f = np.asarray(f, float)
    T, T0, T01, p0 = temp_c + 273.15, 293.15, 273.16, 101.325
    psat = 10 ** (-6.8346 * (T01 / T) ** 1.261 + 4.6151)
    h = rh * psat * (p0 / p_kpa)
    frO = (p_kpa / p0) * (24 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    frN = (p_kpa / p0) * (T / T0) ** -0.5 * (9 + 280 * h * np.exp(-4.170 * ((T / T0) ** (-1 / 3) - 1)))
    cl = 1.84e-11 * (p0 / p_kpa) * (T / T0) ** 0.5
    tO = 0.01275 * np.exp(-2239.1 / T) * (frO / (frO ** 2 + f ** 2))
    tN = 0.1068 * np.exp(-3352.0 / T) * (frN / (frN ** 2 + f ** 2))
    return 8.686 * f ** 2 * (cl + (T / T0) ** -2.5 * (tO + tN))


def piston(a, axis=(1.0, 0.0, 0.0)):
    """Emitter directivity of a baffled piston of radius a (m) (2.1, equation "piston"): returns a function
    D_e(u [P, 3], f [F]) -> [P, F], 2 J1(x) / x with x = 2 pi a / lambda sin(zeta), zero behind the baffle."""
    ax = np.asarray(axis, float) / np.linalg.norm(axis)

    def gain(u, f):
        cz = np.clip(u @ ax, -1, 1)
        x = 2 * np.pi * a / C * np.sqrt(1 - cz ** 2)[:, None] * np.asarray(f)[None]
        d = np.where(x < 1e-6, 1.0, 2 * j1(np.maximum(x, 1e-6)) / np.maximum(x, 1e-6))
        return d * (cz[:, None] > 0)
    return gain


# ------------------------------------------------------------------ arrays
def ula(n, d, axis="y"):
    """ULA of n microphones with spacing d along y (or z), centered, in the YZ-plane: [n, 3]."""
    s = (np.arange(n) - (n - 1) / 2) * d
    p = np.zeros((n, 3))
    p[:, 1 if axis == "y" else 2] = s
    return p


def yz(pos_yz):
    """(p_y, p_z) [N, 2] -> microphone positions (0, p_y, p_z) [N, 3]."""
    p = np.asarray(pos_yz, float)
    return np.c_[np.zeros(len(p)), p]


# ------------------------------------------------------------------ paths
@dataclass
class Paths:
    """A set of P paths. kind 0: point reflector at `pos`, kind 1: image source at `pos`.
    gain [P] or [P, F] complex (sigma_p in m for points, Gamma^K for images, or a spectrum over `freq`),
    mirror [P, 3, 3] maps a direction leaving an image source back to the direction leaving the real emitter,
    valid [P, N] or None (all valid): which microphones a path reaches (finite walls)."""
    kind: np.ndarray
    pos: np.ndarray
    gain: np.ndarray
    mirror: np.ndarray
    order: np.ndarray
    valid: np.ndarray | None = None

    def __add__(self, other: "Paths") -> "Paths":
        if len(self.pos) == 0:
            return other
        if len(other.pos) == 0:
            return self
        g1, g2 = _as2d(self.gain), _as2d(other.gain)
        if g1.shape[1] != g2.shape[1]:            # a scalar gain against a spectrum: broadcast the scalar one
            F = max(g1.shape[1], g2.shape[1])
            g1, g2 = np.broadcast_to(g1, (len(g1), F)), np.broadcast_to(g2, (len(g2), F))
        v1, v2 = self.valid, other.valid
        if v1 is not None or v2 is not None:
            n = (v1 if v1 is not None else v2).shape[1]
            v1 = np.ones((len(self.pos), n), bool) if v1 is None else v1
            v2 = np.ones((len(other.pos), n), bool) if v2 is None else v2
            valid = np.r_[v1, v2]
        else:
            valid = None
        gain = np.r_[g1, g2]
        if gain.shape[1] == 1:
            gain = gain[:, 0]
        return Paths(np.r_[self.kind, other.kind], np.r_[self.pos, other.pos], gain,
                     np.r_[self.mirror, other.mirror], np.r_[self.order, other.order], valid)

    def __len__(self):
        return len(self.pos)


def _as2d(g):
    g = np.asarray(g, complex)
    return g[:, None] if g.ndim == 1 else g


def empty() -> Paths:
    return Paths(np.zeros(0, int), np.zeros((0, 3)), np.zeros(0, complex), np.zeros((0, 3, 3)), np.zeros(0, int))


def points(q, sigma) -> Paths:
    """Point reflectors at q [P, 3] with echo length sigma (m, scalar, [P] or a spectrum [P, F])."""
    q = np.atleast_2d(np.asarray(q, float))
    g = np.asarray(sigma, complex)
    if g.ndim == 0:
        g = np.full(len(q), g)
    return Paths(np.zeros(len(q), int), q, g, np.tile(np.eye(3), (len(q), 1, 1)), np.ones(len(q), int))


def facets(q, normal, area, f, emitter=ORIGIN) -> Paths:
    """Physical-optics facets: small patches at q [P, 3] with unit normals [P, 3] and areas [P] (m^2). Their echo
    length is sigma_p(f) = j f / c * cos(vartheta) * dS (3.1, equation "po"), with vartheta the incidence angle seen from the
    emitter (monostatic approximation), and zero for patches that face away. f: the frequencies of render()."""
    q = np.atleast_2d(np.asarray(q, float))
    n = np.broadcast_to(np.asarray(normal, float), q.shape)
    v = np.asarray(emitter, float) - q
    cos = np.clip(np.sum(v * n, 1) / np.linalg.norm(v, axis=1), 0, None)
    g = 1j * np.asarray(f)[None] / C * (cos * np.broadcast_to(area, len(q)))[:, None]
    return points(q, g)


def plate(center, normal, width, height, spacing, up=(0.0, 0.0, 1.0)):
    """Sample a rectangular plate (width along normal x up, height along up) on a grid with the given spacing:
    -> positions [P, 3], normals [P, 3], areas [P]."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    up = np.asarray(up, float)
    a = np.cross(up, n); a /= np.linalg.norm(a)
    b = np.cross(n, a)
    nw, nh = max(1, int(round(width / spacing))), max(1, int(round(height / spacing)))
    s = (np.arange(nw) - (nw - 1) / 2) * width / nw
    t = (np.arange(nh) - (nh - 1) / 2) * height / nh
    S, T = np.meshgrid(s, t)
    pos = np.asarray(center, float) + S.ravel()[:, None] * a + T.ravel()[:, None] * b
    return pos, np.tile(n, (len(pos), 1)), np.full(len(pos), width * height / (nw * nh))


def rough_patch(center, normal, width, height, density, d, rng, emitter=ORIGIN, up=(0.0, 0.0, 1.0)):
    """A rough surface as random point scatterers (the approach of the eRTIS simulator, sondec.sim.worlds): Poisson
    points with `density` per m^2, each with the echo length sqrt(d * dS) * cos(vartheta) and a random sign, so that the
    mean echo power follows the diffuse (Lambert) law d * cos^2(vartheta) per unit area. d: diffuse backscatter
    coefficient (dimensionless)."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    a = np.cross(np.asarray(up, float), n); a /= np.linalg.norm(a)
    b = np.cross(n, a)
    k = rng.poisson(density * width * height)
    pos = (np.asarray(center, float) + rng.uniform(-width / 2, width / 2, k)[:, None] * a
           + rng.uniform(-height / 2, height / 2, k)[:, None] * b)
    v = np.asarray(emitter, float) - pos
    cos = np.clip(v @ n / np.linalg.norm(v, axis=1), 0, None)
    sig = np.sqrt(d / density) * cos * rng.choice([-1.0, 1.0], k)
    return points(pos, sig)


def reflect(paths: Paths, point, normal, gamma=1.0) -> Paths:
    """Mirror image sources in one more flat wall (one order higher, gain times gamma), e.g. a corner as the image of
    a wall image in the second wall. Visibility is not checked: for two perpendicular, large walls (a corner) every
    such image is valid."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    p0 = np.asarray(point, float)
    H = _householder(n)
    pos = paths.pos - 2 * ((paths.pos - p0) @ n)[:, None] * n
    return Paths(paths.kind.copy(), pos, paths.gain * gamma, H[None] @ paths.mirror, paths.order + 1,
                 None if paths.valid is None else paths.valid.copy())


def _householder(normal):
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    return np.eye(3) - 2 * np.outer(n, n)


def wall(emitter, point, normal, gamma=1.0, mics=None, extent=None) -> Paths:
    """First-order image source of a flat, smooth wall through `point` with unit `normal` (pointing into the room).
    extent: None (infinite wall) or (center, u_axis, half_u, v_axis, half_v), a finite rectangle. With a finite
    rectangle and `mics`, the path to microphone i is kept only if the line from the image to microphone i crosses the
    rectangle (the specular point lies on the wall)."""
    e = np.asarray(emitter, float)
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    p0 = np.asarray(point, float)
    img = e - 2 * ((e - p0) @ n) * n
    valid = None
    if extent is not None and mics is not None:
        c0, ua, hu, va, hv = extent
        m = np.asarray(mics, float)
        d = m - img
        t = ((p0 - img) @ n) / (d @ n)                         # crossing of the plane, [N]
        x = img + t[:, None] * d - np.asarray(c0, float)
        valid = ((np.abs(x @ np.asarray(ua)) <= hu) & (np.abs(x @ np.asarray(va)) <= hv) & (t > 0) & (t < 1))[None]
    return Paths(np.ones(1, int), img[None], np.array([gamma], complex), _householder(n)[None], np.ones(1, int), valid)


def shoebox(emitter, room_min, room_max, max_order, gamma=1.0, direct=False) -> Paths:
    """Image sources of a rectangular room (Allen and Berkley, 1979) up to `max_order` reflections.
    room_min, room_max: corners of the room (m) in the sensor frame, the emitter inside. gamma: one reflection
    coefficient, or six (x_min, x_max, y_min, y_max, z_min, z_max). The direct path (order 0) only if direct."""
    e = np.asarray(emitter, float)
    lo, hi = np.asarray(room_min, float), np.asarray(room_max, float)
    L = hi - lo
    g = np.broadcast_to(np.asarray(gamma, float), (6,))
    rng_n = np.arange(-max_order, max_order + 1)
    out_pos, out_g, out_m, out_k = [], [], [], []
    per_axis = []
    for ax in range(3):
        opts = []
        for n in rng_n:
            for q in (0, 1):
                k0, k1 = abs(n - q), abs(n)                     # reflections at the low and the high wall
                if k0 + k1 > max_order:
                    continue
                x = lo[ax] + (1 - 2 * q) * (e[ax] - lo[ax]) + 2 * n * L[ax]
                opts.append((x, k0 + k1, g[2 * ax] ** k0 * g[2 * ax + 1] ** k1, 1 - 2 * q))
        per_axis.append(opts)
    for x, kx, gx, sx in per_axis[0]:
        for y, ky, gy, sy in per_axis[1]:
            if kx + ky > max_order:
                continue
            for z, kz, gz, sz in per_axis[2]:
                k = kx + ky + kz
                if k > max_order or (k == 0 and not direct):
                    continue
                out_pos.append((x, y, z)); out_g.append(gx * gy * gz)
                out_m.append(np.diag([sx, sy, sz]).astype(float)); out_k.append(k)
    if not out_pos:
        return empty()
    return Paths(np.ones(len(out_pos), int), np.array(out_pos), np.array(out_g, complex), np.array(out_m),
                 np.array(out_k))


# ------------------------------------------------------------------ rendering
def path_lengths(paths: Paths, mics, emitter=ORIGIN):
    """Total path length L [P, N] (m), spreading factor [P, N] (L1 L2 for points, L for images) and the unit vector
    in which the sound leaves the real emitter, per path and microphone [P, N, 3]."""
    e = np.asarray(emitter, float)
    m = np.asarray(mics, float)
    q = paths.pos
    pt = paths.kind == 0
    d2 = q[:, None, :] - m[None]                               # from microphone to reflector or image
    L2 = np.linalg.norm(d2, axis=-1)
    L1v = q - e
    L1 = np.linalg.norm(L1v, axis=-1)
    L = np.where(pt[:, None], L1[:, None] + L2, L2)
    spread = np.where(pt[:, None], L1[:, None] * L2, L2)
    u_pt = np.broadcast_to((L1v / np.maximum(L1, 1e-12)[:, None])[:, None], d2.shape)
    u_im = np.einsum("pab,pnb->pna", np.transpose(paths.mirror, (0, 2, 1)), -d2 / np.maximum(L2, 1e-12)[..., None])
    u = np.where(pt[:, None, None], u_pt, u_im)
    return L, spread, u


def render(paths: Paths, mics, emitter=ORIGIN, call=None, n_samples=8192, fs=FS, c=C, absorption=True,
           emitter_gain=None, band=None, temp_c=20.0, rh=50.0, chunk=None, spectrum=False):
    """Microphone signals [N, n_samples] of one ping, synthesized in the frequency domain with exact delays.
    call: the emitted call s_b[k] (default: hyperbolic_call()). band: (f_lo, f_hi) of the synthesis (default: the
    whole spectrum). emitter_gain: D_e(u [P, 3], f [F]) -> [P, F] or None (omnidirectional).
    A gain given as a spectrum [P, F] must be on the frequencies freqs(n_samples, call, fs, band).
    spectrum=True returns (f, S [N, F]) of the echoes without the call (the transfer function) instead."""
    call = hyperbolic_call(fs=fs) if call is None else np.asarray(call, float)
    m = np.asarray(mics, float)
    nfft, f, sel = _grid(n_samples, len(call), fs, band)
    N, F = len(m), len(f)
    acc = np.zeros((N, F), complex)
    if len(paths):
        L, spread, u = path_lengths(paths, m, emitter)
        gain = _as2d(paths.gain)
        att = absorption_db_per_m(f, temp_c, rh) if absorption else np.zeros(F)
        valid = np.ones_like(L, bool) if paths.valid is None else np.broadcast_to(paths.valid, L.shape)
        valid = valid & (L / c * fs < n_samples)                 # later arrivals would wrap around in the FFT
        keep = valid.any(1)
        L, spread, u, gain, valid = L[keep], spread[keep], u[keep], gain[keep], valid[keep]
        chunk = chunk or max(1, int(4e6 // (N * F)))
        w = 2 * np.pi * f / c
        for i0 in range(0, len(L), chunk):
            sl = slice(i0, i0 + chunk)
            Ls, sp, vs = L[sl], spread[sl], valid[sl]
            a = (vs / sp)[..., None] * gain[sl][:, None, :]                       # [p, N, F or 1]
            if emitter_gain is not None:
                p, n_ = Ls.shape
                D = emitter_gain(u[sl].reshape(-1, 3), f).reshape(p, n_, F)
                a = a * D
            ph = np.exp(-1j * Ls[..., None] * w[None, None]) * 10 ** (-att[None, None] * Ls[..., None] / 20)
            acc += np.einsum("pnf,pnf->nf", np.broadcast_to(a, ph.shape), ph)
    if spectrum:
        return f, acc
    Sb = np.fft.rfft(call, nfft)[sel]
    X = np.zeros((N, nfft // 2 + 1), complex)
    X[:, sel] = acc * Sb[None]
    return np.fft.irfft(X, nfft)[:, :n_samples]


def freqs(n_samples, call_len, fs=FS, band=None):
    """The frequencies (Hz) on which render() works, for spectral gains such as facets()."""
    return _grid(n_samples, call_len, fs, band)[1]


def _grid(n_samples, call_len, fs, band):
    nfft = 1 << int(math.ceil(math.log2(n_samples + call_len)))
    f_all = np.fft.rfftfreq(nfft, 1 / fs)
    sel = np.ones_like(f_all, bool) if band is None else (f_all >= band[0]) & (f_all <= band[1])
    return nfft, f_all[sel], sel


def render_rounded(paths: Paths, mics, emitter=ORIGIN, call=None, n_samples=8192, fs=FS, c=C, up=1):
    """The naive alternative, for comparison: impulse responses with every delay rounded to the nearest sample at
    up * fs (no absorption, omnidirectional, scalar gains), convolved with the call, decimated back to fs."""
    call = hyperbolic_call(fs=fs) if call is None else np.asarray(call, float)
    L, spread, _ = path_lengths(paths, mics, emitter)
    valid = np.ones_like(L, bool) if paths.valid is None else np.broadcast_to(paths.valid, L.shape)
    g = np.real(_as2d(paths.gain)[:, 0])
    h = np.zeros((L.shape[1], n_samples * up))
    k = np.rint(L / c * fs * up).astype(int)
    for p in range(L.shape[0]):
        for i in range(L.shape[1]):
            if valid[p, i] and k[p, i] < h.shape[1]:
                h[i, k[p, i]] += g[p] / spread[p, i]
    if up > 1:                                                   # band-limit the impulse response, keep every up-th
        nfft = 1 << int(math.ceil(math.log2(h.shape[1])))
        H = np.fft.rfft(h, nfft)
        H[:, nfft // (2 * up):] = 0
        h = np.fft.irfft(H, nfft)[:, :h.shape[1]][:, ::up]
    nfft = 1 << int(math.ceil(math.log2(n_samples + len(call))))
    return np.fft.irfft(np.fft.rfft(h, nfft) * np.fft.rfft(call, nfft), nfft)[:, :n_samples]


# ------------------------------------------------------------------ noise and the real sensor
def white_noise(shape, sigma, rng):
    """Independent Gaussian noise with standard deviation sigma per sample."""
    return sigma * rng.standard_normal(shape)


def band_noise(shape, sigma, rng, band=(20e3, 80e3), fs=FS):
    """Gaussian noise limited to `band`, scaled to standard deviation sigma per sample."""
    n = shape[-1]
    X = np.fft.rfft(rng.standard_normal(shape), axis=-1)
    f = np.fft.rfftfreq(n, 1 / fs)
    X[..., (f < band[0]) | (f > band[1])] = 0
    x = np.fft.irfft(X, n, axis=-1)
    return x * sigma / x.std()


class SensorProfile:
    """The components a real eRTIS adds to its echoes, measured in a recording (from `2026 - eRTIS Realistic Sim`,
    ertissim.profile, the Lokken hall recording, copied as data/ertis_hall_profile.npz, first 2500 samples of the
    static background only). Units: those of the recording. The echoes of render() are brought to the same units by
    the fitted acoustic response H(f) (response()), which is plausible but not a calibration."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.fs = float(z["fs"]); self.n_samples = int(z["n_samples"])
        self.call = z["call"].astype(float)
        self.latency = float(z["latency"])
        self.bg = z["background"].astype(float)
        self.f = z["f"]; self.noise_psd = z["noise_psd"].astype(float); self.G = z["G"]
        self.level_sigma_db = float(z["level_sigma_db"])
        self.tones_f = z["tones_f"]; self.tones_a = z["tones_a"]
        self.clip = float(z["clip"]); self.H_db = z["H_db"]; self.nfft = int(z["nfft"])
        self.mic = z["mic"]; self.emitter = z["emitter"]

    def response(self, f):
        """|H(f)| of the acoustic chain relative to the echo model (fitted, scale included)."""
        return 10 ** (np.interp(f, self.f, self.H_db) / 20)

    def background(self, n):
        """The static background (direct path, ringing, echoes of the robot itself), [N, n]."""
        out = np.zeros((self.bg.shape[0], n))
        k = min(n, self.bg.shape[1])
        out[:, :k] = self.bg[:, :k]
        return out

    def noise(self, n, rng, interference=True, tones=True):
        """Sensor noise with the measured PSD per microphone, plus the coherent drive interference (low rank) and the
        narrow lines, one realization, [N, n]."""
        nf = 1 << int(math.ceil(math.log2(n)))
        ff = np.fft.rfftfreq(nf, 1 / self.fs)
        near = np.clip(np.round(ff / (self.f[1] - self.f[0])).astype(int), 0, len(self.f) - 1)
        scale = nf / (np.hanning(self.nfft) ** 2).sum()
        cg = lambda *s: (rng.standard_normal(s) + 1j * rng.standard_normal(s)) / np.sqrt(2)  # noqa: E731
        X = np.sqrt(self.noise_psd[near] * scale) * cg(len(ff), self.noise_psd.shape[1])
        if interference:
            kappa = 10 ** (self.level_sigma_db * rng.standard_normal() / 20)
            X = X + kappa * np.sqrt(scale) * np.einsum("fmk,fk->fm", self.G[near], cg(len(ff), self.G.shape[-1]))
        X[0] = 0
        x = np.fft.irfft(X.T, nf)[:, :n]
        if tones and len(self.tones_f):
            t = np.arange(n) / self.fs
            ph = rng.uniform(0, 2 * np.pi, len(self.tones_f))
            x = x + np.real(self.tones_a.T @ np.exp(1j * (2 * np.pi * self.tones_f[:, None] * t + ph[:, None])))
        return x

    def saturate(self, x):
        """Clip at the measured level, then pass the clipping error through the 100 kHz decimation low-pass."""
        err = np.clip(x, -self.clip, self.clip) - x
        n = x.shape[-1]
        E = np.fft.rfft(err, 2 * n)
        f = np.fft.rfftfreq(2 * n, 1 / self.fs)
        return x + np.fft.irfft(E / (1 + (f / 100e3) ** 8), 2 * n)[..., :n]


# ------------------------------------------------------------------ minimal processing (for figures, see 4.1, 10.1)
def matched_filter(x, call):
    """Analytic matched-filter output s_MF_i[k] (complex), aligned so that an echo at delay tau peaks at fs * tau."""
    n = x.shape[-1]
    nfft = 1 << int(math.ceil(math.log2(n + len(call))))
    X = np.fft.fft(x, nfft, axis=-1) * np.conj(np.fft.fft(call, nfft))
    f = np.fft.fftfreq(nfft)
    X[..., f < 0] = 0
    X[..., f > 0] *= 2
    return np.fft.ifft(X, axis=-1)[..., :n]


def das(x_mf, mics, u, fs=FS, c=C, k_max=None):
    """Time-domain delay-and-sum (10.1) with exact (fractional) far-field delays, applied to analytic matched-filtered
    signals x_mf [N, K]. u: look directions [M, 3]. Returns the envelope |s_BF| [M, k_max]."""
    N, K = x_mf.shape
    k_max = k_max or K
    nfft = 1 << int(math.ceil(math.log2(K)))
    X = np.fft.fft(x_mf, nfft, axis=-1)
    w = 2 * np.pi * np.fft.fftfreq(nfft, 1 / fs)
    tau = (np.asarray(u) @ np.asarray(mics, float).T) / c          # [M, N]: tau_i(psi), positive = earlier
    out = np.zeros((len(u), k_max), np.float32)
    for i0 in range(0, len(u), 16):
        ph = np.exp(-1j * tau[i0:i0 + 16, :, None] * w[None, None])
        y = np.fft.ifft(np.einsum("mnf,nf->mf", ph, X), axis=-1)[:, :k_max] / N
        out[i0:i0 + 16] = np.abs(y)
    return out
