"""Simulation core of book note 18.3, "Learning the Array's Own PSF" (imported by make_figures.py).

Everything here is numpy only and runs on a CPU in a few minutes. Notation as in the skill pebm-notes and in 10.6:
N microphones at (0, p_y(i), 0) (a ULA along y), nominal positions pbar, direction theta (azimuth), steering vector
v_i = exp(j 2 pi f / c psi_y(i)), delay-and-sum weights w = v(psi_0) / N with the NOMINAL positions, the PSF matrix
K [M x M] (power, look m, reflector l), the scene e (echo power per grid direction), the image P (one range cell).

New in this note: the complex gain g_i = exp(a_i + j delta_i) of microphone i (a_i log-amplitude in nepers,
delta_i phase in rad), the true positions p_y(i), the sensitivity s(theta) (emitter directivity times housing, power,
the same for all microphones), the parameter set Theta = (a, delta, p_y, s), and the learned PSF K_Theta.
The sensor turns by a known yaw gamma_t between pings t = 1..T, so that a reflector at the world bearing theta_w is seen
at theta = theta_w - gamma_t (yaw positive to the left, like theta).
"""
import numpy as np
from scipy.special import j1

C = 343.0
F0 = 40e3
LAM = C / F0
N_ULA = 16
D_ULA = LAM / 2
TH = np.arange(-90.0, 90.5, 1.0)            # sensor grid of look and reflector directions, 1 deg
M = len(TH)
THW = np.arange(-140.0, 140.5, 1.0)         # world grid of reflector bearings, 1 deg
UY = np.sin(np.radians(TH))
A_EM = 3e-3                                 # effective radius of the emitter (piston), m (as in the sonar deconv. project)


def ula(n=N_ULA, d=D_ULA):
    return (np.arange(n) - (n - 1) / 2) * d


FLOOR_EM = 10 ** (-13 / 10)                 # diffraction floor of the real transducer (as in the sonar deconv. project)


def emitter_power(theta, f=F0, a=A_EM):
    """Echo power factor of the emitter, B_e^2(theta) of a baffled piston on a floor of -13 dB (omni microphones)."""
    x = 2 * np.pi * f / C * a * np.sin(np.radians(theta))
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where(np.abs(x) < 1e-9, 1.0, 2 * j1(x) / x)
    return (1 - FLOOR_EM) * b ** 2 + FLOOR_EM


def steer(py, theta, f=F0):
    """[N x len(theta)] steering matrix, v_i = exp(j 2 pi f / c sin(theta) p_y(i))."""
    return np.exp(2j * np.pi * f / C * np.outer(py, np.sin(np.radians(theta))))


# ------------------------------------------------------------------ the parametrized PSF and its gradient
class Sensor:
    """Theta = (a [N], delta [N], dp [N] position offsets in m, c [n_s] sensitivity coefficients).
    K_Theta[m, l] = s(theta_l) * sum_f wf |w_m(f)^H (g * v_l(f; pbar + dp))|^2, beamformer w on the nominal pbar.
    The log-sensitivity is ln s(theta) = sum_k c_k (T_k(u_y) - T_k(0)), Chebyshev in u_y = sin(theta)."""

    def __init__(self, pbar, freqs=(F0,), wf=None, n_s=7, n_q=1):
        self.pbar = np.asarray(pbar, float)
        self.N = len(pbar)
        self.freqs = np.asarray(freqs, float)
        self.wf = np.ones(len(freqs)) / len(freqs) if wf is None else np.asarray(wf, float) / np.sum(wf)
        self.W = [steer(self.pbar, TH, f) / self.N for f in self.freqs]          # [N, M] each
        self.n_s = n_s
        T = np.polynomial.chebyshev.chebvander(UY, n_s)                          # [M, n_s + 1]
        self.Tb = (T - np.polynomial.chebyshev.chebvander(np.zeros(1), n_s))[:, 1:]  # zero at theta = 0
        self.k = 2 * np.pi * self.freqs / C
        # frequency basis of the sensitivity (Chebyshev over the band), [F, n_q]
        fn = np.zeros(len(self.freqs)) if len(self.freqs) == 1 else (
            2 * (self.freqs - self.freqs.min()) / np.ptp(self.freqs) - 1)
        self.n_q = n_q
        self.Tf = np.polynomial.chebyshev.chebvander(fn, n_q - 1)

    def zero(self):
        return dict(a=np.zeros(self.N), delta=np.zeros(self.N), dp=np.zeros(self.N), c=np.zeros((self.n_s, self.n_q)))

    def sens_f(self, th):
        """Sensitivity s(theta, f) [F, M] (power)."""
        return np.exp((self.Tb @ th["c"] @ self.Tf.T).T)

    def sens(self, th):
        """Band-averaged sensitivity [M], weighted as the PSF."""
        return self.wf @ self.sens_f(th)

    def fit_sens(self, S):
        """Coefficients c of a given sensitivity S [F, M] (least squares on its log)."""
        A = np.kron(self.Tf, self.Tb)                                   # [(F M), (n_q n_s)] with c.T flattened
        c = np.linalg.lstsq(A, np.log(S).ravel(), rcond=None)[0]
        return c.reshape(self.n_q, self.n_s).T

    def parts(self, th):
        g = np.exp(th["a"] + 1j * th["delta"])
        Y, V = [], []
        for W, f in zip(self.W, self.freqs):
            Vf = steer(self.pbar + th["dp"], TH, f)
            V.append(Vf)
            Y.append(W.conj().T @ (g[:, None] * Vf))                           # [M look, M refl]
        return g, V, Y

    def K(self, th):
        _, _, Y = self.parts(th)
        S = self.sens_f(th)
        return sum(w * np.abs(y) ** 2 * sf[None, :] for w, y, sf in zip(self.wf, Y, S))

    def grad(self, th, G, learn=("a", "delta", "dp", "c")):
        """Gradient of a loss L with dL/dK = G [M x M] with respect to the parameters."""
        g, V, Y = self.parts(th)
        S = self.sens_f(th)
        out = {k: np.zeros_like(v) for k, v in th.items()}
        gg = np.zeros(self.N, complex)
        gp = np.zeros(self.N)
        dS = np.zeros_like(S)                                                     # dL/d ln s(theta_l, f)
        for n, (W, Vf, Yf, w, k) in enumerate(zip(self.W, V, Y, self.wf, self.k)):
            A = W @ ((G * S[n][None, :]) * Yf)                                    # [N, M refl]
            gg += w * np.sum(A * Vf.conj(), 1)                                    # dL/dg*
            if "dp" in learn:
                gp += 2 * w * np.real(g * np.sum(1j * k * UY[None, :] * Vf * A.conj(), 1))
            dS[n] = w * S[n] * np.sum(G * np.abs(Yf) ** 2, 0)
        z = gg * g.conj()
        out["a"] = 2 * np.real(z)
        out["delta"] = 2 * np.imag(z)
        out["dp"] = gp
        out["c"] = self.Tb.T @ dS.T @ self.Tf
        for kk in out:
            if kk not in learn:
                out[kk] = np.zeros_like(out[kk])
        return out

    def gauge(self, th):
        """Remove what the images cannot see: the mean log-gain (goes into the scene), the mean phase and the phase
        ramp over the array (a steering offset), and the mean position offset (a translation)."""
        th["a"] = th["a"] - th["a"].mean()
        th["delta"] = remove_ramp(th["delta"], self.pbar)
        th["dp"] = th["dp"] - th["dp"].mean()
        return th


def remove_ramp(x, p):
    A = np.stack([np.ones_like(p), p], 1)
    return x - A @ np.linalg.lstsq(A, x, rcond=None)[0]


# ------------------------------------------------------------------ images of a turning sensor
def shift_index(gamma):
    """Index into the world grid THW of every sensor direction TH, for the yaw gamma (deg, integer)."""
    return np.round(TH + gamma - THW[0]).astype(int)


def make_scenes(rng, n_seq, n_refl=6, span=60.0, lev_db=(-20.0, 0.0)):
    scenes = []
    for _ in range(n_seq):
        e = np.zeros(len(THW))
        th = rng.choice(np.arange(-span, span + 1), n_refl, replace=False)
        e[np.round(th - THW[0]).astype(int)] = 10 ** (rng.uniform(*lev_db, n_refl) / 10)
        scenes.append(e)
    return scenes


def snapshots_images(rng, py_true, g_true, e_w, gammas, nsnap=16, snr_db=20.0, freqs=(F0,), pbar=None, wf=None):
    """Images P_t [M] (DAS power, nominal weights, noise floor removed) and raw snapshots X_t [F, N, nsnap] of the
    true array for the world scene e_w seen at the yaws gammas. Uncorrelated echoes, each with the true emitter power.
    Over several frequencies, every frequency bin carries independent echo phases (bandwidth acts like snapshots)."""
    pbar = py_true if pbar is None else pbar
    N = len(pbar)
    sig2 = 10 ** (-snr_db / 10)
    wf = np.ones(len(freqs)) / len(freqs) if wf is None else np.asarray(wf) / np.sum(wf)
    Ps, Xs = [], []
    for gm in gammas:
        idx = shift_index(gm)
        z = e_w[idx]
        on = np.nonzero(z)[0]
        P = np.zeros(M)
        Xf = []
        for f, w in zip(freqs, wf):
            X = np.sqrt(sig2 / 2) * (rng.standard_normal((N, nsnap)) + 1j * rng.standard_normal((N, nsnap)))
            if len(on):
                amp = np.sqrt(z[on] * emitter_power(TH[on], f) / 2)
                S = amp[:, None] * (rng.standard_normal((len(on), nsnap)) + 1j * rng.standard_normal((len(on), nsnap)))
                X += (g_true[:, None] * steer(py_true, TH[on], f)) @ S
            Wn = steer(pbar, TH, f) / N
            P += w * (np.mean(np.abs(Wn.conj().T @ X) ** 2, 1) - sig2 / N)
            Xf.append(X)
        Ps.append(P)
        Xs.append(np.array(Xf))
    return np.array(Ps), Xs


# ------------------------------------------------------------------ the scene for a given PSF (nonnegative L1, FISTA)
def scene_fista(K, P, gammas, lam_rel=1e-3, n_iter=150, e0=None, Lk=None):
    """min over e_w >= 0 of sum_t ||K z_t - P_t||^2 / 2 + Lambda ||e_w||_1, z_t = e_w seen at yaw gamma_t."""
    idx = [shift_index(g) for g in gammas]
    nW = len(THW)

    def A(e):
        return np.array([K @ e[i] for i in idx])

    def AT(R):
        out = np.zeros(nW)
        for i, r in zip(idx, R):
            np.add.at(out, i, K.T @ r)
        return out
    if Lk is None:
        Lk = np.linalg.norm(K, 2) ** 2
    # every world cell is seen in at most T pings: ||A||^2 <= T ||K||^2
    L = Lk * len(gammas)
    lam = lam_rel * np.max(AT(P))
    x = np.zeros(nW) if e0 is None else e0.copy()
    zz, t = x.copy(), 1.0
    for _ in range(n_iter):
        xn = np.maximum(zz - (AT(A(zz) - P) + lam) / L, 0.0)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        zz = xn + (t - 1) / tn * (xn - x)
        x, t = xn, tn
    return x, idx


def learn_sensor(sensor, seqs, n_out=120, lr=None, learn=("a", "delta", "c"), lam_rel=1e-3, n_inner=100,
                 truth=None, log_every=10, seed=0):
    """Self-calibration from images only. seqs: list of (P [T, M], gammas [T]). Alternates the scene of every
    sequence (FISTA with the current K_Theta, shared over the pings of the sequence: the sensor moves, the scene does
    not) with an Adam step on Theta for the loss sum ||K_Theta z_t - P_t||^2 / 2. Returns Theta and a log."""
    lr = dict(a=0.01, delta=0.02, dp=2e-5, c=0.02) if lr is None else lr
    th = sensor.zero()
    m1 = {k: np.zeros_like(v) for k, v in th.items()}
    m2 = {k: np.zeros_like(v) for k, v in th.items()}
    es = [None] * len(seqs)
    log = []
    scale = np.mean([np.mean(P ** 2) for P, _ in seqs])
    for it in range(1, n_out + 1):
        K = sensor.K(th)
        Lk = np.linalg.norm(K, 2) ** 2
        G = np.zeros_like(K)
        loss = 0.0
        for s, (P, gms) in enumerate(seqs):
            es[s], idx = scene_fista(K, P, gms, lam_rel, n_inner if it > 1 else 3 * n_inner, es[s], Lk)
            for i, p in zip(idx, P):
                z = es[s][i]
                r = K @ z - p
                G += np.outer(r, z)
                loss += 0.5 * np.sum(r ** 2)
        gr = sensor.grad(th, G / scale, learn)
        for k in learn:
            m1[k] = 0.9 * m1[k] + 0.1 * gr[k]
            m2[k] = 0.999 * m2[k] + 0.001 * gr[k] ** 2
            mh = m1[k] / (1 - 0.9 ** it)
            vh = m2[k] / (1 - 0.999 ** it)
            th[k] = th[k] - lr[k] * mh / (np.sqrt(vh) + 1e-12)
        th = sensor.gauge(th)
        if truth is not None and (it % log_every == 0 or it == 1):
            log.append(dict(it=it, loss=loss / scale, **errors(sensor, th, truth)))
    return th, es, log


def errors(sensor, th, truth):
    """rms errors of Theta against the truth, after removing the gauges, and the relative PSF error."""
    da = remove_mean(th["a"] - truth["a"]) * 20 / np.log(10)
    dd = remove_ramp(wrap(th["delta"] - truth["delta"]), sensor.pbar)
    dp = remove_mean(th["dp"] - truth["dp"])
    Kl = sensor.K(th)
    Kt = sensor.K(truth)
    return dict(gain_db=rms(da), phase_deg=np.degrees(rms(dd)), pos_mm=1e3 * rms(dp), psf=psf_err(Kl, Kt),
                sens_db=rms(10 * np.log10(sensor.sens(th) / sensor.sens(truth))[np.abs(TH) <= 80]))


def psf_err(Kl, Kt):
    """Mean relative error of the PSF columns, each normalized to unit sum (shape only)."""
    a = Kl / Kl.sum(0, keepdims=True)
    b = Kt / Kt.sum(0, keepdims=True)
    return float(np.mean(np.linalg.norm(a - b, axis=0) / np.linalg.norm(b, axis=0)))


def remove_mean(x):
    return x - np.mean(x)


def wrap(x):
    return np.angle(np.exp(1j * x))


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


# ------------------------------------------------------------------ covariance-domain self-calibration (redundancy)
def redundancy_cal(R, n_iter=200):
    """Gains g [N] of a ULA from its covariance R [N x N] = diag(g) T diag(g)^H + sigma^2 I, with T Toeplitz and
    unknown (unknown sources): alternating least squares over the off-diagonal entries. Returns g with the gauges
    (mean log-amplitude, mean phase and phase ramp) removed."""
    N = len(R)
    g = np.ones(N, complex)
    I, J = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    off = I != J
    lag = I - J
    for _ in range(n_iter):
        Gm = np.outer(g, g.conj())
        r = np.zeros(2 * N - 1, complex)
        for l in range(-(N - 1), N):
            sel = off & (lag == l)
            if np.any(sel):
                r[l + N - 1] = np.sum(R[sel] * Gm[sel].conj()) / np.sum(np.abs(Gm[sel]) ** 2)
        Tm = r[lag + N - 1]
        gn = np.zeros(N, complex)
        for i in range(N):
            h = Tm[i] * g.conj()                                                   # R[i, j] ~ g_i h_j
            sel = np.arange(N) != i
            gn[i] = np.sum(R[i, sel] * h[sel].conj()) / np.sum(np.abs(h[sel]) ** 2)
        g = 0.5 * g + 0.5 * gn
    a = np.log(np.abs(g))
    d = np.angle(g)
    return a - a.mean(), d
