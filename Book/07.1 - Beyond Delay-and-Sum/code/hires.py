"""High-resolution beamforming for a single sonar ping: DAS, MVDR (Capon) and MUSIC, with and without
forward-backward spatial smoothing (FBSS), on a dense uniform linear array.

Geometry (2D, horizontal plane, notation of the note): the array lies along y (sensor frame: x forward, y left),
N microphones (the constant M below, kept for the code) at p_y(i), d = lambda/2 of 80 kHz apart, centered on the
origin, the emitter at the origin. The azimuth theta is measured from x, positive to the left.
Signals: a hyperbolic FM call (80 -> 20 kHz, 2.5 ms, as the eRTIS), echoes of point reflectors with exact two-way
delays (fractional, in the frequency domain), white noise, 450 kHz sampling. Processing per range gate:
matched filter per microphone (s_MF_i[k]) -> one frame of FRAME samples around the range of interest (a single snapshot per
frequency bin, as one ping gives) -> covariance per frequency bin ->
DAS / MVDR / MUSIC per bin -> incoherent average of the normalized spectra over the bins of the band.
"""
import numpy as np

C = 343.0
FS = 450e3
F_HI = 80e3
M = 32                                       # N in the note: the number of microphones
D_EL = C / F_HI / 2                          # 2.14 mm: lambda/2 at 80 kHz
Y = (np.arange(M) - (M - 1) / 2) * D_EL     # microphone positions p_y(i) along y
NFFT = 16384
T_CALL = 2.5e-3
BAND = (40e3, 80e3)                          # bins used for the azimuth estimate
FRAME, HOP = 64, 8                           # STFT frame (7 kHz bins) and hop, in samples
THETA = np.radians(np.arange(-60, 60.001, 0.1))


def call(fs=FS, f0=80e3, f1=20e3, T=T_CALL):
    n = int(round(T * fs))
    t = np.arange(n) / fs
    a, b = 1 / f0, (1 / f1 - 1 / f0) / T
    x = np.sin(2 * np.pi / b * np.log1p(b * t / a))
    w = np.ones(n); r = int(0.05 * n)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(r) / r)
    w[:r] = ramp; w[-r:] = ramp[::-1]
    return x * w


def simulate(reflectors, snr_db=20.0, rng=None, phase_err_deg=0.0, y=Y):
    """reflectors: list of (range m, azimuth deg, amplitude). -> matched-filter outputs [M, NFFT] (real), each
    microphone normalized so that a reflector of amplitude 1 at its range gives a peak of 1. snr_db: per-microphone SNR
    after pulse compression for amplitude 1. phase_err_deg: rms phase error per microphone (calibration mismatch)."""
    rng = np.random.default_rng(rng)
    s = call()
    S = np.fft.rfft(s, NFFT)
    f = np.fft.rfftfreq(NFFT, 1 / FS)
    E = np.sum(s ** 2)
    X = np.zeros((len(y), len(f)), complex)
    for r, th, A in reflectors:
        q = r * np.array([np.cos(np.radians(th)), np.sin(np.radians(th))])
        d_rx = np.hypot(q[0], q[1] - y)
        tau = (r + d_rx) / C
        X += A * S[None] * np.exp(-2j * np.pi * f[None] * tau[:, None])
    x = np.fft.irfft(X, NFFT, axis=1)
    sigma = np.sqrt(E) / 10 ** (snr_db / 20)
    x += sigma * rng.standard_normal(x.shape)
    if phase_err_deg > 0:                                         # a fixed phase error per microphone (all frequencies)
        ph = np.radians(phase_err_deg) * rng.standard_normal(len(y))
        x = np.fft.irfft(np.fft.rfft(x, NFFT, axis=1) * np.exp(1j * ph)[:, None], NFFT, axis=1)
    mf = np.fft.irfft(np.fft.rfft(x, NFFT, axis=1) * np.conj(S)[None] / E, NFFT, axis=1)
    return mf


def snapshots(mf, r0, n_frames=1, hop=HOP):
    """One ping: frames of FRAME samples centred on the range r0 (n_frames > 1: frames shifted by hop samples, which
    all see the same coherent echoes) -> per frequency bin a snapshot matrix [bins, M, n_frames], bin freqs."""
    n0 = int(round(2 * r0 / C * FS))
    w = np.hanning(FRAME)
    offs = (np.arange(n_frames) - (n_frames - 1) / 2) * hop
    Z = np.stack([np.fft.rfft(mf[:, int(n0 + o - FRAME // 2):int(n0 + o - FRAME // 2) + FRAME] * w, axis=1)
                  for o in offs], axis=2)                                    # [M, bins, frames]
    fb = np.fft.rfftfreq(FRAME, 1 / FS)
    keep = (fb >= BAND[0]) & (fb <= BAND[1])
    return Z[:, keep].transpose(1, 0, 2), fb[keep]


def steer(f, theta, y):
    return np.exp(2j * np.pi * f / C * np.outer(y, np.sin(theta)))           # steering matrix [len(y), len(theta)], v_i(psi) = exp(j 2 pi f tau_i(psi)): nearer microphones (larger p_y(i) for theta > 0) lead


def fbss(R, L):
    """Forward-backward spatial smoothing with subarrays of L microphones (K = N - L + 1 of them)."""
    Mfull = R.shape[0]
    Rf = sum(R[k:k + L, k:k + L] for k in range(Mfull - L + 1)) / (Mfull - L + 1)
    J = np.eye(L)[::-1]
    return 0.5 * (Rf + J @ Rf.conj() @ J)


def spectra(Zb, fb, n_src=2, L=None, loading=1e-4, theta=THETA, y=Y, normalize=True):
    """Bearing spectra averaged over the bins: dict method -> [len(theta)]. normalize: each bin's spectrum to 1 at its
    max first (for azimuth estimation), else raw powers (DAS and MVDR are power estimates, MUSIC is not).
    L: subarray length for FBSS (None: no smoothing)."""
    out = {"DAS": 0, "MVDR": 0, "MUSIC": 0}
    eig = []
    for Z, f in zip(Zb, fb):
        R = Z @ Z.conj().T / Z.shape[1]
        if L is not None:
            R = fbss(R, L); yy = y[:L] - y[:L].mean()
        else:
            yy = y
        A = steer(f, theta, yy)
        n = R.shape[0]
        das = np.real(np.einsum("it,ij,jt->t", A.conj(), R, A)) / n ** 2
        Ri = np.linalg.inv(R + loading * np.trace(R).real / n * np.eye(n))
        mvdr = 1 / np.real(np.einsum("it,ij,jt->t", A.conj(), Ri, A))
        w, V = np.linalg.eigh(R)
        eig.append(w[::-1] / w.max())
        En = V[:, : n - n_src]
        music = 1 / np.sum(np.abs(En.conj().T @ A) ** 2, axis=0)
        for k, p in (("DAS", das), ("MVDR", mvdr), ("MUSIC", music)):
            out[k] = out[k] + (p / p.max() if normalize else p)
    out = {k: v / len(fb) for k, v in out.items()}
    out["eig"] = np.mean(eig, axis=0)
    return out


def resolved(p, theta_deg, true_deg, tol=1.0, dip_db=3.0):
    """Two peaks within tol of the two true azimuths and a dip of at least dip_db below the smaller of the two."""
    pdb = 10 * np.log10(p / p.max())
    t = np.degrees(theta_deg) if np.max(np.abs(theta_deg)) < 3.2 else theta_deg
    pk = []
    for b in true_deg:
        m = np.abs(t - b) <= tol
        i = np.where(m)[0][np.argmax(pdb[m])]
        if not (0 < i < len(pdb) - 1 and pdb[i] >= pdb[i - 1] and pdb[i] >= pdb[i + 1]):
            return False, np.nan
        pk.append(i)
    lo, hi = sorted(pk)
    dip = min(pdb[lo], pdb[hi]) - pdb[lo:hi + 1].min()
    return dip >= dip_db, dip


def peak_to_dip(p, true_deg, theta=THETA):
    """Dip between the two true azimuths relative to the smaller of the two values at the true azimuths (dB)."""
    pdb = 10 * np.log10(p / p.max()); t = np.degrees(theta)
    i1, i2 = (int(np.argmin(np.abs(t - b))) for b in sorted(true_deg))
    return float(min(pdb[i1], pdb[i2]) - pdb[i1:i2 + 1].min())


# ---------------------------------------------------------------------------------------------------------------- L1
THETA_D = np.radians(np.arange(-60, 60.001, 0.5))          # dictionary grid for the sparse reconstruction


def ertis_y():
    """Horizontal positions of the 32 real eRTIS microphones (pseudo-random layout), centred, in m."""
    import scipy.io
    from pathlib import Path
    m = scipy.io.loadmat(Path(__file__).resolve().parents[1] / "data" / "mic_coordinates.mat")["mic_pos_final_pos"]
    u = m[:, 0] / 1e3
    return u - u.mean()


def energyscape(Zb, fb, y=Y, theta=THETA):
    """Delay-and-sum energy at one range gate as a function of azimuth: |v^H(psi0) x|^2 summed over the bins of the band
    (by Parseval, the energy of the beamformed, matched-filtered signal in the window). Not normalized per bin."""
    P = 0
    for Z, f in zip(Zb, fb):
        A = steer(f, theta, y)
        P = P + np.sum(np.abs(A.conj().T @ Z) ** 2, axis=1) / len(y) ** 2
    return P


def es_dictionary(r0, y=Y, theta=THETA, grid=THETA_D):
    """One column of the dictionary D per grid azimuth: the noise-free energyscape of a single unit reflector at (r0, azimuth)."""
    cols = []
    for g in grid:
        mf = simulate([(r0, np.degrees(g), 1.0)], snr_db=300, rng=0, y=y)
        Zb, fb = snapshots(mf, r0)
        cols.append(energyscape(Zb, fb, y=y, theta=theta))
    return np.array(cols).T                                   # [len(theta), len(grid)]


def nn_lasso(D, p, lam, n_iter=3000):
    """min_q 1/2 ||D q - P||^2 + lam * sum(q), q >= 0 (lam is Lambda in the note) (nonnegative L1-regularized least squares), by FISTA.
    The columns of D and the data p are used as given."""
    Lc = np.linalg.norm(D, 2) ** 2
    x = np.zeros(D.shape[1]); z = x.copy(); t = 1.0
    for _ in range(n_iter):
        g = D.T @ (D @ z - p)
        xn = np.maximum(z - (g + lam) / Lc, 0.0)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = xn + (t - 1) / tn * (xn - x); x, t = xn, tn
    return x


def steer_focus(f, grid, y, r0):
    """Exact (near-field) response of a reflector at range r0 and grid azimuth: the extra receive path of every
    microphone relative to the array center. At 2 m the 66 mm aperture sits right at the far-field limit 2 D^2 / lambda."""
    d = np.hypot(r0 * np.cos(grid)[None], r0 * np.sin(grid)[None] - y[:, None])
    return np.exp(2j * np.pi * f / C * (r0 - d))                          # [len(y), len(grid)]


def group_lasso(Zb, fb, r0, lam_rel=0.05, y=Y, grid=THETA_D, n_iter=2000):
    """Sparse reconstruction from the microphone snapshots of one ping: for every bin f, x(f) = V(f) s(f) + n, with the
    same few grid azimuths active in all bins. min sum_f 1/2 ||x(f) - V(f) s(f)||^2 + lam * sum_g ||s_g||_2 (the norm
    over the bins of grid point g), by FISTA. lam = lam_rel times the largest correlation ||V_g^H x||, the value
    above which the solution is all zeros. Returns the energy per grid azimuth, sum_f |s_g(f)|^2."""
    As = [steer_focus(f, grid, y, r0) / np.sqrt(len(y)) for f in fb]
    X = [Z[:, 0] / np.sqrt(len(y)) for Z in Zb]
    corr = np.sqrt(sum(np.abs(A.conj().T @ x) ** 2 for A, x in zip(As, X)))
    lam = lam_rel * corr.max()
    Lc = max(np.linalg.norm(A, 2) ** 2 for A in As)
    S = np.zeros((len(fb), len(grid)), complex); V = S.copy(); t = 1.0
    for _ in range(n_iter):
        G = np.array([A.conj().T @ (A @ v - x) for A, v, x in zip(As, V, X)])
        U = V - G / Lc
        nrm = np.sqrt(np.sum(np.abs(U) ** 2, axis=0))
        Sn = U * np.maximum(0, 1 - lam / Lc / np.maximum(nrm, 1e-30))[None]
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        V = Sn + (t - 1) / tn * (Sn - S); S, t = Sn, tn
    return np.sum(np.abs(S) ** 2, axis=0)
