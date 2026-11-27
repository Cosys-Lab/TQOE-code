"""Figures and numbers for book chapter 10.3 (published as note 13), "Correlated Sources and Spatial Smoothing". Writes figures/*.pdf and
figures/numbers.tex.

Built up from simple to complex (Jan, 2026-11-19):
  1. two sources at one frequency (40 kHz) on a ULA, with a correlation coefficient rho between them, using the exact
     (expected) covariance R_xx = V R_ss V^H + sigma^2 I: eigenvalues, delay-and-sum, MVDR and MUSIC against rho,
  2. where coherent sources come from: a reflector above a floor (four paths, image source), simulated broadband
     (20 to 80 kHz) as a range-elevation delay-and-sum image, and the fading comb of the floor echo,
  3. spatial smoothing: the effective correlation after averaging K subarrays is rho times the beam pattern of a
     K-element virtual array, evaluated at the separation of the two sources (forward and forward-backward),
  4. the medium (and motion) as a decorrelator over pings: a random path difference with rms sigma_Delta gives
     |rho_eff| = exp(-(2 pi / lambda sigma_Delta)^2 / 2), checked by Monte Carlo, and MVDR / MUSIC from M pings.

Frame as in Notes 7 and 12: x forward, y left, z up. Here the ULA of N microphones (index i) lies along z (vertical),
so it resolves the elevation varphi (called phi in the code), with psi_z(i) = sin(varphi) p_z(i) and
v_i(psi) = exp(j 2 pi / lambda psi_z(i)).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402

FIG = HERE / "figures"
C = 343.0
F0 = 40e3
LAM = C / F0
N = 16
D = LAM / 2                                 # spacing d between microphones, lambda/2 at 40 kHz
PZ = (np.arange(N) - (N - 1) / 2) * D       # p_z(i), centered on the array
SNR_DB = 20.0                               # per element, for the direct echo
SIG2 = 10 ** (-SNR_DB / 10)
L_SUB = 8                                   # subarray length for spatial smoothing
INK = "#252D32"
DEG = r"$^\circ$"
PHI = np.linspace(-25, 15, 1001)            # elevation grid for the spectra, deg
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
# One fixed color order for good and bad in every figure (Jan, JST001): magenta = good (uncorrelated, resolved),
# then teal, amber, and grey = bad (coherent, not resolved).
GOOD_TO_BAD = (MAGENTA, TEAL, AMBER, GREY)

# The floor scene (side view): array centre at height H, a point reflector at horizontal distance R0, height HT.
H, R0, HT, GAMMA = 0.20, 1.80, 0.07, 0.9
BAND = (20e3, 80e3)


# ------------------------------------------------------------------ geometry of the floor scene
def scene(h=H, r0=R0, ht=HT, f=F0):
    """Directions (deg) of the reflector and of its image in the floor, one-way path lengths, and the complex
    ratio g = a2 / a1 between the echoes from the two directions (four paths, emitter at the array centre)."""
    R1 = np.hypot(r0, ht - h)
    R2 = np.hypot(r0, ht + h)
    phi1 = np.degrees(np.arctan2(ht - h, r0))
    phi2 = np.degrees(np.arctan2(-ht - h, r0))
    k = 2 * np.pi * f / C
    a1 = np.exp(-1j * k * 2 * R1) / R1 ** 2 + GAMMA * np.exp(-1j * k * (R1 + R2)) / (R1 * R2)
    a2 = GAMMA * np.exp(-1j * k * (R1 + R2)) / (R1 * R2) + GAMMA ** 2 * np.exp(-1j * k * 2 * R2) / R2 ** 2
    return phi1, phi2, R1, R2, a2 / a1, a1 * R1 ** 2


PHI1, PHI2, R1, R2, G, _ = scene()
DELTA = R2 - R1
P2 = abs(G) ** 2


# ------------------------------------------------------------------ array processing at one frequency
def steer(phi_deg, n=N):
    """Steering vectors [n x len(phi)] of a vertical ULA (spacing D, centered), v_i = exp(j 2pi/lambda sin(phi) p_z(i))."""
    p = (np.arange(n) - (n - 1) / 2) * D
    return np.exp(1j * 2 * np.pi / LAM * np.outer(p, np.sin(np.radians(np.atleast_1d(phi_deg)))))


def rss(rho, g=G):
    """Source covariance of the pair: unit power for the direct echo, |g|^2 for the image, correlation rho, with the
    phase of the coherent pair (s2 = g s1 when rho = 1)."""
    return np.array([[1.0, rho * np.conj(g)], [rho * g, abs(g) ** 2]])


def cov(Rs, n=N):
    V = steer([PHI1, PHI2], n)
    return V @ Rs @ V.conj().T + SIG2 * np.eye(n)


def spectra(R, K=None):
    """Delay-and-sum, MVDR and MUSIC over PHI (linear power, not normalized). K: number of sources for MUSIC
    (default: the eigenvalues more than 3 dB above the noise floor)."""
    n = R.shape[0]
    A = steer(PHI, n)
    das = np.real(np.einsum("it,ij,jt->t", A.conj(), R, A)) / n ** 2
    Ri = np.linalg.inv(R)
    mvdr = 1 / np.real(np.einsum("it,ij,jt->t", A.conj(), Ri, A))
    w, E = np.linalg.eigh(R)
    if K is None:
        K = int(np.sum(w > 2 * SIG2))
    En = E[:, : n - K]
    music = 1 / np.sum(np.abs(En.conj().T @ A) ** 2, axis=0)
    return das, mvdr, music, K


def db(p, ref=None):
    return 10 * np.log10(p / (p.max() if ref is None else ref))


def smooth(R, L, fb=False):
    """Forward (and optionally forward-backward) spatial smoothing over the N - L + 1 subarrays of length L."""
    n = R.shape[0]
    Rf = sum(R[k:k + L, k:k + L] for k in range(n - L + 1)) / (n - L + 1)
    if fb:
        J = np.eye(L)[::-1]
        Rf = 0.5 * (Rf + J @ Rf.conj() @ J)
    return Rf


def rho_smoothed(rho, L, fb=False, g=G):
    """Effective correlation of the pair after smoothing: average Phi_k Rss Phi_k^H over the subarrays, with the
    phases referred to each subarray's own centre (so that J v* = v), then optionally average with the conjugate."""
    K = N - L + 1
    mu = 2 * np.pi * D / LAM * np.sin(np.radians([PHI1, PHI2]))
    Rs = rss(rho, g)
    acc = np.zeros((2, 2), complex)
    for k in range(K):
        ph = np.exp(1j * mu * (k - (K - 1) / 2))
        acc += np.outer(ph, ph.conj()) * Rs
    acc /= K
    if fb:
        acc = 0.5 * (acc + acc.conj())
    return abs(acc[0, 1]) / np.sqrt(abs(acc[0, 0] * acc[1, 1]))


def dirichlet(dmu, K):
    dmu = np.asarray(dmu, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.sin(K * dmu / 2) / (K * np.sin(dmu / 2))
    return np.where(np.abs(np.sin(dmu / 2)) < 1e-12, 1.0, np.abs(r))


def das_width(n):
    """-3 dB width (deg) of the delay-and-sum main lobe of an n-element ULA at broadside."""
    p = db(np.abs(steer(PHI, n).sum(0)) ** 2)
    mask = p > -3
    return np.ptp(PHI[mask])


def peaks(p, phi=PHI, floor_db=-20):
    """Local maxima of a spectrum (dB, normalized), above floor_db."""
    q = db(p)
    i = np.where((q[1:-1] > q[:-2]) & (q[1:-1] > q[2:]) & (q[1:-1] > floor_db))[0] + 1
    return phi[i], q[i]


def at(p, phi0):
    return np.interp(phi0, PHI, p)


# ------------------------------------------------------------------ figures
def side_triad(ax, x0, z0, L=0.12, lw=1.8):
    """The sensor in a side view (x to the right, z up): dot, x (magenta) and z (grey)."""
    ax.annotate("", xy=(x0 + L, z0), xytext=(x0, z0), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=lw))
    ax.annotate("", xy=(x0, z0 + L), xytext=(x0, z0), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=lw))
    ax.plot(x0, z0, "o", color=INK, ms=4, zorder=8)


def broadband_image():
    """Range-elevation delay-and-sum image of the floor scene: four paths, emitter at the array centre, a Hann
    window over 20 to 80 kHz as the matched-filtered call spectrum, far-field steering."""
    fs, nfft = 450e3, 8192
    f = np.fft.rfftfreq(nfft, 1 / fs)
    band = (f >= BAND[0]) & (f <= BAND[1])
    win = np.zeros_like(f)
    win[band] = np.hanning(band.sum())
    zm = H + PZ                                                # microphone heights
    T, Ti = np.array([R0, HT]), np.array([R0, -HT])            # reflector and its image
    E, Ei = np.array([0.0, H]), np.array([0.0, -H])            # emitter and its image
    d_back = np.hypot(R0, HT - zm)                             # reflector -> microphones
    d_back_i = np.hypot(R0, -HT - zm)                          # via the floor
    out, out_i = np.linalg.norm(T - E), np.linalg.norm(T - Ei)
    paths = [(out + d_back, 1 / (out * d_back)),
             (out_i + d_back, GAMMA / (out_i * d_back)),
             (out + d_back_i, GAMMA / (out * d_back_i)),
             (out_i + d_back_i, GAMMA ** 2 / (out_i * d_back_i))]
    X = sum(a[:, None] * np.exp(-2j * np.pi * np.outer(Lp, f) / C) for Lp, a in paths) * win     # [N x F]
    phis = np.linspace(-25, 15, 181)
    img = np.empty((len(phis), nfft))
    for j, ph in enumerate(phis):
        comp = np.exp(-2j * np.pi * np.outer(np.sin(np.radians(ph)) * PZ, f) / C)
        Y = (X * comp).sum(0)
        spec = np.zeros(nfft, complex)
        spec[: len(f)] = 2 * Y                                  # analytic signal
        img[j] = np.abs(np.fft.ifft(spec))
    r = np.arange(nfft) / fs * C / 2
    sel = (r > R0 - 0.03) & (r < R0 + 0.05)
    img = img[:, sel]
    return phis, r[sel], 20 * np.log10(img / img.max())


def fig_scene():
    fig = plt.figure(figsize=(7.2, 2.6))
    # columns: a, gap, b, gap, color bar, gap, c (explicit gaps: the one after the color bar needs more room)
    gs = fig.add_gridspec(1, 7, width_ratios=[1.35, 0.44, 1.0, 0.05, 0.06, 0.9, 1.0], wspace=0)
    ax = fig.add_subplot(gs[0])
    ax.axhspan(-0.42, 0, color="#eeeeee", zorder=0)
    ax.axhline(0, color=INK, lw=1.2)
    ax.text(0.25, -0.02, "floor", ha="left", va="top", fontsize=9, color=INK)
    ax.text(R0, -HT - 0.025, "image", ha="center", va="top", fontsize=9, color=GREY)
    side_triad(ax, 0, H)
    ax.plot(np.zeros(N), H + 4 * PZ, ".", color=INK, ms=2.5)
    ax.plot(R0, HT, "o", color=INK, ms=6, zorder=6)
    ax.plot(R0, -HT, "o", mfc="white", mec=GREY, ms=6, zorder=6)
    xb = R0 * H / (H + HT)                                     # bounce point of the path reflector -> floor -> array
    ax.plot([0, R0], [H, HT], color=MAGENTA, lw=1.3)
    ax.plot([R0, xb, 0], [HT, 0, H], color=TEAL, lw=1.3)
    ax.plot([xb, R0], [0, -HT], color=TEAL, lw=0.9, ls=":")
    ax.annotate(r"$\varphi_1$", (0.55, H + 0.02), color=MAGENTA, fontsize=10)
    ax.annotate(r"$\varphi_2$", (0.42, 0.07), color=TEAL, fontsize=10)
    ax.set_xlim(-0.12, R0 + 0.16)
    ax.set_ylim(-0.15, 0.42)
    ax.set_xlabel("$x$ (m)")
    ax.set_ylabel("$z$ (m)")
    ax.set_title("a) Reflector Above a Floor", fontsize=10)

    phis, r, img = broadband_image()
    ax = fig.add_subplot(gs[2])
    im = ax.pcolormesh(r, phis, img, cmap=CMAP, vmin=-20, vmax=0, shading="auto", rasterized=True)
    for rr in (R1, (R1 + R2) / 2, R2):
        ax.axvline(rr, color="white", lw=0.5, ls=":")
    ax.axhline(PHI1, color=MAGENTA, lw=0.8, ls="--")
    ax.axhline(PHI2, color=TEAL, lw=0.8, ls="--")
    ax.set_xlabel("Range (m)")
    ax.set_ylabel(r"Elevation $\varphi$ (" + DEG + ")")
    ax.set_title("b) Delay-and-Sum Image", fontsize=10)
    ax.grid(False)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[4]), ticks=[-20, -15, -10, -5, 0])
    cb.set_label("dB", fontsize=8)                            # beside the bar, clear of the panel title
    cb.ax.tick_params(labelsize=8)

    ax = fig.add_subplot(gs[6])
    f = np.linspace(*BAND, 2000)
    k = 2 * np.pi * f / C
    fade = np.abs(1 + GAMMA * R1 / R2 * np.exp(-1j * k * DELTA))
    ax.plot(f / 1e3, 20 * np.log10(fade), color=GREY)
    ax.axhline(0, color=INK, ls="--", lw=0.8)
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("Echo level (dB)")
    ax.set_ylim(-22, 9)
    ax.set_title("c) Echo Level Against Frequency", fontsize=10)
    fig.savefig(FIG / "scene.pdf")
    plt.close(fig)


RHOS = (0.0, 0.9, 0.99, 1.0)


def true_marks(ax, y=2.5):
    """The true directions of the two echoes, as small triangles at the top of a spectrum plot."""
    ax.plot([PHI1], [y], "v", color=INK, ms=5, clip_on=False, zorder=9)
    ax.plot([PHI2], [y], "v", color=INK, mfc="white", ms=5, clip_on=False, zorder=9)


def legend_below(fig, ax, ncol, anchor=(0.5, 0.0), bottom=0.27):
    """One legend for the figure, below the panels, so that it never covers a curve."""
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=ncol, bbox_to_anchor=anchor, **LEG)
    fig.subplots_adjust(bottom=bottom)


RCOLS = GOOD_TO_BAD                         # for RHOS = 0, 0.9, 0.99, 1


def fig_simple():
    """The message of the note in one figure: the same two echoes, correlated (one peak) and uncorrelated (two)."""
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, rho, t in zip(axs, (1.0, 0.0), ("a) Correlated Echoes, $|\\rho| = 1$",
                                          "b) Uncorrelated Echoes, $\\rho = 0$")):
        das, mvdr, music, K = spectra(cov(rss(rho)))
        ax.plot(PHI, db(das), color=GREY, lw=1.2, label="delay-and-sum")
        ax.plot(PHI, db(mvdr), color=TEAL, lw=1.2, label="MVDR")
        ax.plot(PHI, db(music), color=MAGENTA, lw=1.4, label="MUSIC")
        true_marks(ax)
        ax.set_ylim(-30, 4)
        ax.set_xlim(PHI[0], PHI[-1])
        ax.set_xlabel(r"Elevation $\varphi$ (" + DEG + ")")
        ax.set_title(t, fontsize=10)
    axs[0].set_ylabel("Power (dB, normalized)")
    legend_below(fig, axs[1], ncol=3)
    fig.savefig(FIG / "simple.pdf")
    plt.close(fig)


def fig_rank():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.35))
    ax = axs[0]
    for rho, col, mk in zip(RHOS, RCOLS, "osD^"):
        w = np.sort(np.linalg.eigvalsh(cov(rss(rho))))[::-1]
        ax.plot(np.arange(1, 9), 10 * np.log10(w[:8] / SIG2), "-", marker=mk, ms=4, color=col,
                label=rf"$|\rho| = {rho:g}$")
    ax.set_xlabel("Eigenvalue index")
    ax.set_ylabel(r"Eigenvalue / $\sigma^2$ (dB)")
    ax.legend(**LEG)
    ax.set_title("a) Eigenvalues of $R_{xx}$", fontsize=10)
    ax = axs[1]
    one_minus = np.logspace(-5, 0, 200)
    l2 = [np.sort(np.linalg.eigvalsh(cov(rss(1 - e))))[-2] for e in one_minus]
    ax.semilogx(one_minus, 10 * np.log10(np.array(l2) / SIG2), color=MAGENTA, label="second eigenvalue")
    ax.axhline(0, color=GREY, ls="--", lw=0.8, label=r"noise floor $\sigma^2$")
    ax.set_xlabel(r"$1 - |\rho|$")
    ax.set_ylabel(r"Second eigenvalue / $\sigma^2$ (dB)")
    ax.legend(loc="upper left", **LEG)
    ax.set_title("b) The Second Eigenvalue", fontsize=10)
    print_lines(fig).savefig(FIG / "rank.pdf")
    plt.close(fig)


def fig_fail():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.45))
    out = {}
    for rho, col in zip(RHOS, RCOLS):
        das, mvdr, music, K = spectra(cov(rss(rho)))
        out[rho] = (das, mvdr, music, K)
        for ax, p in zip(axs, (db(das), db(mvdr, ref=1.0), db(music))):
            ax.plot(PHI, p, color=col, lw=1.2, label=rf"$|\rho| = {rho:g}$")
    for ax, t in zip(axs, ("a) Delay-and-Sum", "b) MVDR", "c) MUSIC")):
        true_marks(ax)
        ax.set_title(t, fontsize=10)
        ax.set_xlabel(r"Elevation $\varphi$ (" + DEG + ")")
        ax.set_ylim(-40, 4)
        ax.set_xlim(PHI[0], PHI[-1])
    axs[0].set_ylabel("Power (dB, normalized)")
    axs[1].set_ylabel("Power (dB re direct echo)")
    axs[2].set_ylabel("Pseudo-spectrum (dB, norm.)")
    legend_below(fig, axs[0], ncol=4)
    fig.savefig(FIG / "fail.pdf")
    plt.close(fig)
    return out


def fig_smoothing():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.4), gridspec_kw=dict(wspace=0.45))
    ax = axs[0]
    du = np.linspace(0, 0.6, 600)
    dmu = 2 * np.pi * D / LAM * du
    for K, col in zip((9, 5, 3, 1), GOOD_TO_BAD):
        ax.plot(du, dirichlet(dmu, K), color=col, label=f"$K = {K}$")
    dsep = np.sin(np.radians(PHI1)) - np.sin(np.radians(PHI2))
    ax.axvline(dsep, color=INK, ls=":", lw=0.8)
    ax.set_xlabel(r"Separation $\Delta u_z$")
    ax.set_ylabel(r"$|\rho_{\mathrm{eff}}| \;/\; |\rho|$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, **LEG)
    ax.set_title("a) Decorrelation", fontsize=10)

    R = cov(rss(1.0))
    ax = axs[1]
    for Rm, col, mk, lab in ((smooth(R, L_SUB, fb=True), MAGENTA, "D", f"forw.-backw., $L = {L_SUB}$"),
                             (smooth(R, L_SUB), TEAL, "s", f"forward, $L = {L_SUB}$"),
                             (R, GREY, "o", "none, $N = 16$")):
        w = np.sort(np.linalg.eigvalsh(Rm))[::-1]
        ax.plot(np.arange(1, 7), 10 * np.log10(w[:6] / SIG2), "-", marker=mk, ms=4, color=col, label=lab)
    ax.set_xlabel("Eigenvalue index")
    ax.set_ylabel(r"Eigenvalue / $\sigma^2$ (dB)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1, **LEG)
    ax.set_title("b) Eigenvalues With and Without Smoothing", fontsize=10)

    ax = axs[2]
    _, mv0, mu0, _ = spectra(R)
    das_s, mv_s, mu_s, K = spectra(smooth(R, L_SUB, fb=True))
    ax.plot(PHI, db(mu_s), color=MAGENTA, lw=1.2, label="MUSIC, smoothed")
    ax.plot(PHI, db(mv_s), color=TEAL, lw=1.2, label="MVDR, smoothed")
    ax.plot(PHI, db(das_s), color=AMBER, lw=1.0, label="DAS, smoothed")
    ax.plot(PHI, db(mu0), color=GREY, lw=1.0, label="MUSIC, none")
    true_marks(ax)
    ax.set_ylim(-40, 4)
    ax.set_xlim(PHI[0], PHI[-1])
    ax.set_xlabel(r"Elevation $\varphi$ (" + DEG + ")")
    ax.set_ylabel("Power (dB, normalized)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1, **LEG)
    ax.set_title("c) Spectra, Smoothed", fontsize=10)
    fig.subplots_adjust(bottom=0.4)
    fig.savefig(FIG / "smoothing.pdf")
    plt.close(fig)
    return dsep, (mv_s, mu_s, das_s), K


def pings(sigma, M, rng, f=F0):
    """Sample covariance of M pings, each with a new random path difference (rms sigma, m) between the two echoes,
    a random common phase, and new noise."""
    k = 2 * np.pi * f / C
    v = steer([PHI1, PHI2])
    R = np.zeros((N, N), complex)
    for _ in range(M):
        s1 = np.exp(2j * np.pi * rng.random())
        s2 = G * s1 * np.exp(-1j * k * sigma * rng.standard_normal())
        x = v[:, 0] * s1 + v[:, 1] * s2
        x = x + np.sqrt(SIG2 / 2) * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
        R += np.outer(x, x.conj())
    return R / M


M_PINGS = 32
SIGMAS_MM = (2.0, 1.0, 0.5, 0.0)            # good to bad


def fig_medium():
    rng = np.random.default_rng(13)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.4), gridspec_kw=dict(wspace=0.45))
    ax = axs[0]
    s = np.linspace(0, 4, 400)
    for f, col in zip((80e3, 40e3, 20e3), (MAGENTA, TEAL, AMBER)):
        k = 2 * np.pi * f / C
        ax.plot(s, np.exp(-(k * s * 1e-3) ** 2 / 2), color=col, label=f"{f / 1e3:.0f} kHz")
    # Monte Carlo at 40 kHz: correlation of the two source amplitudes over M pings, mean of 200 trials
    k = 2 * np.pi * F0 / C
    sm = np.linspace(0, 4, 11)
    est = []
    for sg in sm:
        e = rng.standard_normal((200, M_PINGS)) * sg * 1e-3
        est.append(np.mean(np.abs(np.mean(np.exp(-1j * k * e), 1))))
    ax.plot(sm, est, "o", color=TEAL, ms=3.5, mfc="white", label=f"40 kHz, {M_PINGS} pings")
    ax.axhline(1 / np.sqrt(M_PINGS), color=GREY, ls=":", lw=0.8)
    ax.set_xlabel(r"rms of $\delta\Delta$ (mm)")
    ax.set_ylabel(r"$|\rho_{\mathrm{eff}}|$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, **LEG)
    ax.set_title("a) Decorrelation by the Medium", fontsize=10)
    res = {}
    for sg, col in zip(SIGMAS_MM, RCOLS):
        R = pings(sg * 1e-3, M_PINGS, np.random.default_rng(7))
        das, mvdr, music, K = spectra(R + SIG2 * np.eye(N), K=2)  # loading: one noise power, two sources
        res[sg] = (mvdr, music, K)
        axs[1].plot(PHI, db(mvdr, ref=1.0), color=col, lw=1.1, label=rf"$\sigma_\Delta$ = {sg:g} mm")
        axs[2].plot(PHI, db(music), color=col, lw=1.1, label=rf"$\sigma_\Delta$ = {sg:g} mm")
    for ax, t in zip(axs[1:], (f"b) MVDR, {M_PINGS} Pings", f"c) MUSIC, {M_PINGS} Pings")):
        true_marks(ax)
        ax.set_ylim(-40, 4)
        ax.set_xlim(PHI[0], PHI[-1])
        ax.set_xlabel(r"Elevation $\varphi$ (" + DEG + ")")
        ax.set_title(t, fontsize=10)
    axs[1].set_ylabel("Power (dB re direct echo)")
    axs[2].set_ylabel("Pseudo-spectrum (dB, norm.)")
    axs[1].legend(loc="upper center", bbox_to_anchor=(1.3, -0.3), ncol=2, **LEG)
    fig.subplots_adjust(bottom=0.4)
    fig.savefig(FIG / "medium.pdf")
    plt.close(fig)
    return res


# ------------------------------------------------------------------ main
def main():
    apply()
    FIG.mkdir(exist_ok=True)
    fig_scene()
    fig_simple()
    fig_rank()
    fail = fig_fail()
    dsep, smoothed, Ks = fig_smoothing()
    med = fig_medium()

    L = []

    def cmd(n, v):
        if v.startswith("-") and v[1:2].isdigit():
            v = "$-$" + v[1:]
        L.append("\\newcommand{\\" + n + "}{" + v + "}")

    import subarrays
    for n_, v_ in subarrays.numbers(subarrays.main()).items():
        cmd(n_, v_)
    k = 2 * np.pi * F0 / C
    cmd("lamF", f"{LAM * 1e3:.1f}"); cmd("dEl", f"{D * 1e3:.1f}"); cmd("apD", f"{N * D * 1e3:.0f}")
    cmd("hS", f"{H * 100:.0f}"); cmd("hT", f"{HT * 100:.0f}"); cmd("rT", f"{R0:.1f}")
    cmd("phiOne", f"{PHI1:.1f}"); cmd("phiTwo", f"{PHI2:.1f}"); cmd("phiSep", f"{PHI1 - PHI2:.1f}")
    cmd("Rone", f"{R1:.3f}"); cmd("Rtwo", f"{R2:.3f}"); cmd("pathDiff", f"{DELTA * 1e3:.1f}")
    cmd("halfPathDiff", f"{DELTA / 2 * 1e3:.1f}")          # the three arrival ranges of the four paths, Delta/2 apart
    cmd("gAbs", f"{abs(G):.2f}"); cmd("gammaF", f"{GAMMA:.1f}")
    cmd("notch", f"{C / DELTA / 1e3:.1f}")
    cmd("wDas", f"{das_width(N):.1f}"); cmd("wDasSub", f"{das_width(L_SUB):.1f}")
    cmd("snr", f"{SNR_DB:.0f}")
    for rho, n in zip(RHOS, ("Zero", "Nine", "NineNine", "One")):
        w = np.sort(np.linalg.eigvalsh(cov(rss(rho))))[::-1]
        cmd("lTwo" + n, f"{10 * np.log10(w[1] / SIG2):.1f}")
        cmd("lOne" + n, f"{10 * np.log10(w[0] / SIG2):.1f}")
        das, mvdr, music, K = fail[rho]
        cmd("mvdrOne" + n, f"{10 * np.log10(at(mvdr, PHI1)):.1f}")        # absolute, re the direct echo power
        cmd("mvdrTwo" + n, f"{10 * np.log10(at(mvdr, PHI2) / P2):.1f}")   # absolute, re the image echo power
        cmd("K" + n, f"{K}")
    q = db(fail[1.0][2])
    between = (PHI > PHI2) & (PHI < PHI1)
    cmd("musicDipOne", f"{-q[between].min():.1f}")
    # high-SNR prediction for MUSIC and MVDR at phi1 in the coherent case
    v1, v2 = steer(PHI1)[:, 0], steer(PHI2)[:, 0]
    vc = v1 + G * v2
    den = N - abs(v1.conj() @ vc) ** 2 / np.real(vc.conj() @ vc)
    cmd("denOne", f"{den:.1f}"); cmd("denOneApprox", f"{N * P2 / (1 + P2):.1f}")
    cmd("mvdrPredOne", f"{10 * np.log10(SIG2 / den):.1f}")
    cmd("lSub", f"{L_SUB}"); cmd("kSub", f"{N - L_SUB + 1}")
    cmd("dsep", f"{dsep:.3f}")
    cmd("rhoF", f"{rho_smoothed(1.0, L_SUB):.2f}"); cmd("rhoFB", f"{rho_smoothed(1.0, L_SUB, fb=True):.2f}")
    cmd("rhoDir", f"{dirichlet(2 * np.pi * D / LAM * dsep, N - L_SUB + 1):.2f}")
    cmd("argG", f"{np.degrees(np.angle(G)):.0f}")
    cmd("kSmooth", f"{Ks}")
    mv_s, mu_s, das_s = smoothed
    cmd("mvdrSmOne", f"{10 * np.log10(at(mv_s, PHI1)):.1f}")
    # the medium: rms path fluctuation for |rho_eff| = 0.5 and 0.1 at 40 kHz
    cmd("sHalf", f"{np.sqrt(2 * np.log(2)) / k * 1e3:.1f}")
    cmd("sTenth", f"{np.sqrt(2 * np.log(10)) / k * 1e3:.1f}")
    cmd("mPings", f"{M_PINGS}"); cmd("rhoFloor", f"{1 / np.sqrt(M_PINGS):.2f}")
    # equivalent path change for a temperature or air-flow difference along one leg (length R0)
    dc_dT = 0.606
    cmd("dTemp", f"{R0 * dc_dT * 0.5 / C * 1e3:.1f}")         # 0.5 K
    cmd("dFlow", f"{R0 * 0.3 / C * 1e3:.1f}")                  # 0.3 m/s
    # motion: change of the path difference and of the directions per cm of vertical and forward motion
    for (dh, dr), n in (((0.01, 0.0), "Up"), ((0.0, -0.01), "Fwd")):
        p1, p2, a, b, g2, _ = scene(h=H + dh, r0=R0 + dr)
        dD = (b - a) - DELTA
        cmd("dDelta" + n, f"{abs(dD) * 1e3:.2f}")
        cmd("dPhase" + n, f"{abs(np.degrees(k * dD)):.0f}")
        cmd("dDir" + n, f"{max(abs(p1 - PHI1), abs(p2 - PHI2)):.2f}")
    for sg in SIGMAS_MM:
        mvdr, music, K = med[sg]
        n = {0.0: "Zero", 0.5: "Half", 1.0: "One", 2.0: "Two"}[sg]
        cmd("mvdrMed" + n, f"{10 * np.log10(at(mvdr, PHI1)):.1f}")
        cmd("rhoMed" + n, f"{np.exp(-(k * sg * 1e-3) ** 2 / 2):.2f}")
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
