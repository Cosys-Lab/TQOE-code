"""Figures and numbers for TQOE Book 7.7, "Noise Suppression Algorithms".

Writes figures/images.pdf, figures/fingerprint.pdf, figures/broadband.pdf and figures/numbers.tex.

Everything here is an illustration of my own with simulated data. The method is the preprocessing of RTISSLAM-3D
(arXiv:2610.22552, method section) as implemented in `rtisreal/rtis_frontend.py` (`RealPreprocessor`,
`InterferenceNuller`) of the public RTISSLAM3D code, `<Dropbox>/Work/ProjectsAgents/2026 - RTISSLAM 3D/github/
RTISSLAM3D`, commit 34eef86, re-implemented here in numpy: static background = mean of many recordings, cross-spectral
matrix of the echo-poor part of the recordings (beyond sample 4000, about 1.5 m) in windows of 256 samples with half
overlap, eigenvectors with an eigenvalue above 4 x the median (at most 4) projected out per frequency bin. The
simulation of the eRTIS recording (call, direct path with ringing, two bands of interference from fixed directions)
starts from the figure script `make_images.py` of the blog post "When the robot is louder than the forest"
(`2026 - Medium Posts/05 - Removing Robot Noise`), with the eRTIS layout of the book (data/mic_coordinates.mat), the
book's 20 to 80 kHz call and a plain delay-and-sum beamformer in the horizontal plane. The scene is made up.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401
from frames import layout_axes  # noqa: E402

FIG = HERE / "figures"
INK = "#1d2733"
C = 343.0
FS = 450e3
NUM = {}

# ------------------------------------------------------------------------------------------- the eRTIS and its call
_p = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"].astype(float)
_p = _p - _p.mean(0)
PY, PZ = _p[:, 0] / 1e3, _p[:, 1] / 1e3                     # m, seen from behind: p_y to the left, p_z up
N = len(PY)


def ertis_call(f_hi=80e3, f_lo=20e3, T=2.5e-3, taper=0.10):
    """Hyperbolic sweep from 80 down to 20 kHz, 2.5 ms, 10 % Hann taper at both ends."""
    t = np.arange(0, T, 1 / FS)
    s = np.sin(2 * np.pi * (T / (1 / f_lo - 1 / f_hi)) * (np.log(1 / f_hi + t * (1 / f_lo - 1 / f_hi) / T)
                                                         - np.log(1 / f_hi)))
    n = int(round(s.size * 2 * taper))
    w = np.hanning(n + 2)[1:-1]
    win = np.ones(s.size)
    win[:n // 2], win[s.size - (n - n // 2):] = w[:n // 2], w[n // 2:]
    return s * win


CALL = ertis_call()
NS = 13312                                                   # samples of one recording, around 5 m of range
F = np.fft.rfftfreq(NS, 1 / FS)
CALL_SPEC = np.fft.rfft(CALL, NS)


def tau(az, el=0.0):
    """Time by which microphone i hears a far source in direction (az, el) earlier than the array center, (s)."""
    return (np.sin(az) * np.cos(el) * PY + np.sin(el) * PZ) / C


def plane_wave(spec, az, el=0.0):
    """A spectrum arriving from (az, el) as the N microphone signals [N, NS]."""
    return np.fft.irfft(spec[None] * np.exp(2j * np.pi * F[None] * tau(az, el)[:, None]), NS)


def echo(r, az, amp, el=0.0):
    return amp * plane_wave(CALL_SPEC * np.exp(-2j * np.pi * F * 2 * r / C), az, el)


def static_part():
    """Fixed relative to the sensor, the same in every recording: the direct path from the emitter with the ringing
    of the sensor, and a weak echo of the robot itself."""
    t = np.arange(NS) / FS
    ring = np.zeros(NS)
    ring[:2000] = np.exp(-t[:2000] / 0.6e-3) * np.sin(2 * np.pi * 41e3 * t[:2000])
    dp = np.convolve(ring, CALL)[:NS] * 8.0
    g = 1 + 0.2 * np.random.default_rng(3).standard_normal((N, 1))
    return np.roll(dp, 106)[None] * g + echo(0.35, np.radians(-70), 0.6)


STATIC = static_part()
BANDS = [(55e3, 5e3, np.radians(35.0), 0.10), (20e3, 3e3, np.radians(-55.0), 0.10)]   # center, half width, az, rms


def interference(rng):
    """Broadband noise of the drive electronics: two bands, each from a fixed direction, always on, plus a little
    uncorrelated noise of the microphones."""
    x = np.zeros((N, NS))
    for f0, bw, az, lev in BANDS:
        s = (rng.standard_normal(F.size) + 1j * rng.standard_normal(F.size)) * (np.abs(F - f0) < bw)
        xb = plane_wave(s, az)
        x += lev * xb / xb.std()
    return x + 0.01 * rng.standard_normal((N, NS))


def moving_scene(rng):
    """The robot drives: a few reflectors at new ranges and directions in each recording."""
    n = rng.integers(3, 7)
    return sum(echo(r, np.radians(rng.uniform(-80, 80)), rng.uniform(0.3, 1.0) / r, np.radians(rng.uniform(-40, 40)))
               for r in rng.uniform(0.8, 4.6, n))


def recording(j):
    rng = np.random.default_rng(1000 + j)
    return STATIC + moving_scene(rng) + interference(rng)


# ------------------------------------------------------------------------------------- the preprocessing of RTISSLAM-3D
N_REC, START, L, FACTOR, KMAX = 300, 4000, 256, 4.0, 4
FC = np.fft.rfftfreq(L, 1 / FS)                              # frequency bins of the projector


def fit():
    """Static background (mean of the recordings), then the cross-spectral matrices of the echo-poor part of the
    background-free recordings, their eigendecomposition and the projector for each frequency bin."""
    B = sum(recording(j) for j in range(N_REC)) / N_REC
    win = np.hanning(L)
    R, cnt = np.zeros((FC.size, N, N), complex), 0
    for j in range(N_REC):
        y = (recording(j) - B)[:, START:].T
        fr = np.lib.stride_tricks.sliding_window_view(y, L, axis=0)[::L // 2]        # [windows, N, L]
        S = np.fft.rfft(fr * win, axis=-1)
        R += np.einsum("fmk,fnk->kmn", S, S.conj())
        cnt += S.shape[0]
    R /= cnt
    ev, EV = np.linalg.eigh(R)
    P, ks, top = [], [], []
    for b in range(FC.size):
        e, G = ev[b][::-1], EV[b][:, ::-1]
        k = int(min(KMAX, (e > FACTOR * np.median(e)).sum()))
        P.append(np.eye(N) - G[:, :k] @ G[:, :k].conj().T)
        ks.append(k)
        top.append(e[0] / e.sum())
    return B, np.array(P), np.array(ks), np.array(top), ev[:, ::-1]


def project(x, P):
    """Apply the projector of each bin to the spectra of the microphone signals [N, NS]."""
    n = NS + 4 * L
    X = np.fft.rfft(x, n, axis=1)
    kb = np.clip(np.round(np.fft.rfftfreq(n, 1 / FS) / FS * L).astype(int), 0, len(P) - 1)
    return np.fft.irfft(np.einsum("kmn,nk->mk", P[kb], X), n, axis=1)[:, :NS]


# ------------------------------------------------------------------------------------------ delay-and-sum image
AZ = np.radians(np.linspace(-90, 90, 181))
BAND = (F >= 18e3) & (F <= 82e3)
MF = np.where(BAND, np.conj(CALL_SPEC), 0) / np.sum(np.abs(CALL_SPEC[BAND]) ** 2)
EDGES = np.arange(0.10, 4.92, 0.02)


def image(x):
    """Energyscape of delay-and-sum in the horizontal plane: matched filter, steering delays, sum, envelope, mean
    power in range cells of 2 cm, in dB."""
    X = np.fft.rfft(x, axis=1) * MF[None]
    lp = np.exp(-np.log(2) * (F / 5e3) ** 2)
    e = np.round(EDGES * 2 / C * FS).astype(int)
    out = np.zeros((EDGES.size - 1, AZ.size))
    for j, az in enumerate(AZ):
        Xs = np.sum(X * np.exp(-2j * np.pi * F[None] * tau(az)[:, None]), 0) / N
        a = np.zeros(NS, complex)
        a[:F.size][BAND] = 2 * Xs[BAND]
        env = np.abs(np.fft.ifft(a))
        env = np.fft.irfft(np.fft.rfft(env) * lp, NS).clip(0)
        cs = np.r_[0, np.cumsum(env ** 2)]
        out[:, j] = (cs[e[1:]] - cs[e[:-1]]) / np.diff(e)
    return 10 * np.log10(out + 1e-30)


TARGETS = [(1.3, 22.0, 0.8), (2.2, -30.0, 1.0), (2.9, 5.0, 0.7), (3.6, 48.0, 0.6), (4.1, -12.0, 0.9),
           (3.3, -62.0, 0.5)]


def fig_images(B, P):
    rng = np.random.default_rng(11)
    x = STATIC + sum(echo(r, np.radians(a), g) for r, a, g in TARGETS) + interference(rng)
    ims = [image(x), image(x - B), image(project(x - B, P))]
    ref = np.percentile(ims[2], 99.9)
    rc = 0.5 * (EDGES[1:] + EDGES[:-1])
    near = rc < 0.75
    p_raw = np.sum(10 ** (ims[0][near] / 10))
    p_bg = np.sum(10 ** (ims[1][near] / 10))
    NUM["imgNearDropDb"] = f"{10 * np.log10(p_raw / p_bg):.0f}"
    fig = plt.figure(figsize=(7.2, 3.0))
    W, H, x0, gap, y0 = 0.25, 0.70, 0.075, 0.055, 0.17
    titles = ["a) Raw", "b) Background Removed", "c) Interference Removed"]
    for k, (im, t) in enumerate(zip(ims, titles)):
        ax = fig.add_axes([x0 + k * (W + gap), y0, W, H])
        h = ax.pcolormesh(np.degrees(AZ), rc, np.clip(im - ref, -40, 0), cmap=CMAP, vmin=-40, vmax=0,
                          shading="nearest", rasterized=True)
        ax.set_xlim(-90, 90)
        ax.set_ylim(0.1, 4.9)
        ax.set_xticks([-90, -45, 0, 45, 90])
        ax.grid(False)
        ax.set_title(t, loc="left")
        ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)")
        if k == 0:
            ax.set_ylabel(r"Range $r$ (m)")
        else:
            ax.set_yticklabels([])
        if k == 0:
            for f0, _, az, _ in BANDS:
                ax.annotate(f"{f0 / 1e3:.0f} kHz", (np.degrees(az), 4.75), color="white", ha="center", va="top",
                            fontsize=8)
            ax.annotate("direct path\nand ringing", (0, 0.85), color="white", ha="center", va="bottom", fontsize=8)
    cax = fig.add_axes([x0 + 3 * W + 2 * gap + 0.015, y0, 0.012, H])
    cb = fig.colorbar(h, cax=cax)
    cb.set_label("Energy (dB)")
    print_lines(fig).savefig(FIG / "images.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------- one interferer, a ULA, one frequency
N_ULA, F_ULA, TH_I, TH_E = 16, 55e3, 35.0, -20.0
D_ULA = C / 80e3 / 2
PY_ULA = (np.arange(N_ULA) - (N_ULA - 1) / 2) * D_ULA
TH = np.radians(np.linspace(-90, 90, 721))


def v_ula(th):
    return np.exp(2j * np.pi * F_ULA / C * np.outer(PY_ULA, np.sin(np.atleast_1d(th))))


def fig_fingerprint():
    rng = np.random.default_rng(5)
    K, p_i, p_e, s2, frac = 4000, 10.0, 1.0, 0.1, 0.25
    cn = lambda *s: (rng.standard_normal(s) + 1j * rng.standard_normal(s)) / np.sqrt(2)   # noqa: E731
    X = np.sqrt(p_i) * v_ula(np.radians(TH_I)) * cn(1, K) + np.sqrt(s2) * cn(N_ULA, K)
    on = rng.random(K) < frac                                  # echoes in a quarter of the windows, from anywhere
    X[:, on] += np.sqrt(p_e) * v_ula(np.radians(rng.uniform(-80, 80, on.sum()))) * cn(1, on.sum())
    R = X @ X.conj().T / K
    ev, EV = np.linalg.eigh(R)
    ev, EV = ev[::-1], EV[:, ::-1]
    thr = FACTOR * np.median(ev)
    k = int(min(KMAX, (ev > thr).sum()))
    Pp = np.eye(N_ULA) - EV[:, :k] @ EV[:, :k].conj().T
    NUM["ulaN"] = f"{N_ULA}"
    NUM["ulaK"] = f"{k}"
    NUM["ulaTopShare"] = f"{100 * ev[0] / ev.sum():.0f}"
    NUM["ulaTopOverMedianDb"] = f"{10 * np.log10(ev[0] / np.median(ev)):.0f}"
    # a test: one echo from TH_E, the same interferer, noise
    Xt = (np.sqrt(p_e) * v_ula(np.radians(TH_E)) * cn(1, K) + np.sqrt(p_i) * v_ula(np.radians(TH_I)) * cn(1, K)
          + np.sqrt(s2) * cn(N_ULA, K))
    Rt = Xt @ Xt.conj().T / K
    V = v_ula(TH)
    das = lambda Rm: np.real(np.einsum("im,ij,jm->m", V.conj(), Rm, V)) / N_ULA ** 2   # noqa: E731
    before, after = das(Rt), das(Pp @ Rt @ Pp.conj().T)
    ref = before.max()
    i_e = np.argmin(np.abs(np.degrees(TH) - TH_E))
    NUM["ulaEchoLossDb"] = f"{10 * np.log10(before[i_e] / after[i_e]):.1f}"
    NUM["ulaInterfDropDb"] = f"{10 * np.log10(before[np.argmin(np.abs(np.degrees(TH) - TH_I))] / after[np.argmin(np.abs(np.degrees(TH) - TH_I))]):.0f}"
    g = EV[:, 0]
    kept = np.real(np.einsum("im,ij,jm->m", V.conj(), Pp, V)) / N_ULA
    Bi = np.abs(v_ula(np.radians(TH_I))[:, 0].conj() @ V) / N_ULA
    kept_model = 1 - Bi ** 2
    NUM["ulaModelErr"] = f"{np.max(np.abs(kept - kept_model)) * 100:.1f}"
    half = np.degrees(TH[(kept < 0.5)])
    NUM["ulaNotchHalf"] = f"{(half.max() - half.min()) / 2:.0f}"
    NUM["ulaThI"] = f"{TH_I:.0f}"
    NUM["ulaThE"] = f"{TH_E:.0f}"
    NUM["ulaFkHz"] = f"{F_ULA / 1e3:.0f}"

    fig = plt.figure(figsize=(7.2, 2.55))
    W, H, x0, gap, y0 = 0.245, 0.66, 0.075, 0.085, 0.2
    ax = fig.add_axes([x0, y0, W, H])
    n = np.arange(1, N_ULA + 1)
    ax.bar(n[:k], ev[:k] / ev[0], color=MAGENTA, width=0.7, label="projected out")
    ax.bar(n[k:], ev[k:] / ev[0], color=GREY, width=0.7, label="kept")
    ax.axhline(thr / ev[0], color=INK, ls="--", lw=1.2)
    ax.text(N_ULA + 0.4, thr / ev[0] * 1.5, r"$4\times$ median", ha="right", va="bottom", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(ev[-1] / ev[0] * 0.4, 3)
    ax.set_xlim(0.3, N_ULA + 0.7)
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.set_xlabel("Eigenvalue number $n$")
    ax.set_ylabel("Eigenvalue (relative)")
    ax.set_title("a) Eigenvalues", loc="left")
    ax.legend(loc="upper right", frameon=False, handlelength=1.0, borderaxespad=0.2)
    ax = fig.add_axes([x0 + W + gap, y0, W, H])
    ax.plot(np.degrees(TH), 10 * np.log10(before / ref), color=GREY, lw=1.4, label="before")
    ax.plot(np.degrees(TH), 10 * np.log10(after / ref), color=MAGENTA, lw=1.6, label="after")
    for th, mk in [(TH_I, "v"), (TH_E, "^")]:
        ax.plot(th, -34, mk, color=INK, ms=5, mfc=INK if mk == "^" else "white")
    ax.set_xlim(-90, 90)
    ax.set_ylim(-36, 2)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)")
    ax.set_ylabel("Power (dB)")
    ax.set_title("b) Delay-and-Sum Power", loc="left")
    ax.legend(loc="upper left", frameon=False, handlelength=1.2, borderaxespad=0.2)
    ax = fig.add_axes([x0 + 2 * (W + gap), y0, W, H])
    ax.plot(np.degrees(TH), 100 * kept, color=MAGENTA, lw=1.6)
    ax.axvline(TH_I, color=INK, ls="--", lw=1.0)
    ax.set_xlim(-90, 90)
    ax.set_ylim(0, 105)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)")
    ax.set_ylabel("Echo energy kept (%)")
    ax.set_title("c) Echo Energy Kept Against Azimuth", loc="left")
    print_lines(fig).savefig(FIG / "fingerprint.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------- the broadband eRTIS case
def fig_broadband(P, ks, top):
    sel = (FC >= 20e3) & (FC <= 80e3)
    NUM["bbKmin"], NUM["bbKmax"] = f"{ks[sel].min()}", f"{ks[sel].max()}"
    NUM["bbKmean"] = f"{ks[sel].mean():.1f}"
    NUM["bbNoneBins"] = f"{100 * np.mean(ks[sel] == 0):.0f}"
    b55 = int(np.argmin(np.abs(FC - 55e3)))
    NUM["bbTopShareFtyFive"] = f"{100 * top[b55]:.0f}"
    NUM["bbFtyFive"] = f"{FC[b55] / 1e3:.1f}"
    NUM["bbBinKHz"] = f"{FS / L / 1e3:.2f}"
    NUM["nRec"] = f"{N_REC}"
    NUM["winL"] = f"{L}"
    rng = np.random.default_rng(21)
    xi = interference(rng)
    NUM["bbInterfLeft"] = f"{100 * np.sum(project(xi, P) ** 2) / np.sum(xi ** 2):.1f}"
    azs = np.linspace(-90, 90, 181)
    kept_bb, kept_55 = [], []
    pw = np.abs(CALL_SPEC) ** 2
    kb = np.clip(np.round(F / FS * L).astype(int), 0, len(P) - 1)
    for a in azs:
        V = np.exp(2j * np.pi * F[None] * tau(np.radians(a))[:, None])              # [N, F], the echo of the call
        PV = np.einsum("kmn,nk->mk", P[kb], V)
        e = np.sum(np.abs(PV) ** 2, 0) / N
        kept_bb.append(np.sum(e * pw) / np.sum(pw))
        kept_55.append(e[np.argmin(np.abs(F - 55e3))])
    kept_bb, kept_55 = np.array(kept_bb), np.array(kept_55)
    far = np.all([np.abs(azs - np.degrees(az)) > 20 for *_, az, _ in BANDS], axis=0)
    NUM["bbKeptFar"] = f"{100 * kept_bb[far].min():.0f}"
    NUM["bbKeptAtFtyFive"] = f"{100 * kept_bb[np.argmin(np.abs(azs - 35))]:.0f}"
    NUM["bbKeptToneAtFtyFive"] = f"{100 * kept_55[np.argmin(np.abs(azs - 35))]:.0f}"
    NUM["bbKeptAtTwenty"] = f"{100 * kept_bb[np.argmin(np.abs(azs + 55))]:.0f}"

    fig = plt.figure(figsize=(7.2, 2.55))
    H, y0 = 0.66, 0.2
    wa = H * 2.55 / 7.2                                          # square box, as tall as the other panels
    ax = fig.add_axes([0.075, y0, wa, H])
    ax.plot(_p[:, 0], _p[:, 1], "o", color=INK, ms=3)
    layout_axes(ax, fs=9)
    ax.set_xlim(38, -38)
    ax.set_ylim(-38, 38)
    ax.set_title("a) eRTIS Layout", loc="left")
    ax = fig.add_axes([0.40, y0, 0.24, H])
    ax.bar(FC / 1e3, ks, width=FS / L / 1e3 * 0.8, color=MAGENTA)
    ax.set_xlim(15, 85)
    ax.set_ylim(0, 4.6)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel("Frequency $f$ (kHz)")
    ax.set_ylabel("Patterns removed $N_I$")
    ax.set_title("b) Patterns per Frequency", loc="left")
    ax = fig.add_axes([0.735, y0, 0.24, H])
    ax.plot(azs, 100 * kept_bb, color=MAGENTA, lw=1.6, label="echo of the call")
    ax.plot(azs, 100 * kept_55, color=TEAL, lw=1.3, label="55 kHz only")
    for f0, _, az, _ in BANDS:
        ax.axvline(np.degrees(az), color=INK, ls="--", lw=1.0)
    ax.set_xlim(-90, 90)
    ax.set_ylim(0, 105)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)")
    ax.set_ylabel("Echo energy kept (%)")
    ax.set_title("c) Echo Energy Kept Against Azimuth", loc="left")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="none", handlelength=1.2, borderaxespad=0.3)
    print_lines(fig).savefig(FIG / "broadband.pdf")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    fig_fingerprint()
    B, P, ks, top, _ = fit()
    fig_broadband(P, ks, top)
    fig_images(B, P)
    NUM["fitStartM"] = f"{START / FS * C / 2:.1f}"
    lines = ["% generated by code/make_figures.py, do not edit"]
    lines += ["\\newcommand{\\" + k + "}{" + v + "}" for k, v in NUM.items()]
    (FIG / "numbers.tex").write_text("\n".join(lines) + "\n")
    for k, v in NUM.items():
        print(k, v)


if __name__ == "__main__":
    main()
