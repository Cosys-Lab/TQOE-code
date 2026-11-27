"""Figures and numbers for book note 21.1, "Finding Air Leaks". Writes figures/*.pdf and figures/numbers.tex.

Everything here is simulated. The structure follows the note, simple to complex:
  1. idea.pdf      the whole message: an echo pair (coherent, one ping) against two leaks (many snapshots), and
                   bearings from a moving vehicle that cross at the leaks.
  2. snapshots.pdf one frequency, a ULA: the sample correlation of two leaks against the number of snapshots, and
                   how often MUSIC resolves them.
  3. random.pdf    bandwidth: a broadband leak (20 to 80 kHz) seen by a regular and by a random line of 16 mics.
  4. ertis.pdf     the real sensor: the eRTIS layout, five leaks (one 20 dB weaker), delay-and-sum energyscape,
                   broadband MUSIC (incoherent over bins) and the L1 decomposition of the energyscape (Steckel and
                   Peremans 2014).
  5. map.pdf       from directions to a map: bearings from a vehicle on a straight track, pairwise intersections,
                   clusters, a least-squares fix per leak with its covariance, and a ghost behind a reflecting wall
                   (after Schenck, Daems and Steckel 2019, 2020). Monte Carlo errors against the bearing noise.
Literature values quoted in the text (AirLeakSLAM 2019 tables, energy loss) are written to numbers.tex at the end,
with their source in a comment.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from matplotlib.patches import Ellipse

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
INK = "#222222"

C = 343.0
F0 = 40e3
LAM = C / F0
FS = 450e3
NFFT = 256                      # FFT block length for the frequency snapshots
F_LO, F_HI = 20e3, 80e3
T_REC = 0.030                   # one acoustic measurement of AirLeakSLAM lasts 30 ms (Schenck 2019)
N_ULA = 16
SNR_DB = 10.0

NUM = {}


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


# ------------------------------------------------------------------ arrays and steering
def ula(n=N_ULA, d=LAM / 2):
    y = (np.arange(n) - (n - 1) / 2) * d
    return np.c_[y, np.zeros(n)]


def random_line(n=N_ULA, ap=2 * 15 * LAM / 2, dmin=3e-3, seed=3):
    """n positions at random over [-ap/2, ap/2] (both ends used), at least dmin apart, centered."""
    r = np.random.default_rng(seed)
    while True:
        y = np.sort(np.r_[0.0, ap, r.uniform(0, ap, n - 2)])
        if np.diff(y).min() >= dmin:
            return np.c_[y - ap / 2, np.zeros(n)]


def ertis():
    """The 32 microphones of the eRTIS (data/mic_coordinates.mat, copied from 10.5), centered, (p_y, p_z) in m."""
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    return m - m.mean(0)


def unit(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.stack(np.broadcast_arrays(np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)), -1)


def steering(pos, az, el=0.0, f=F0):
    """Steering matrix V [N x M] for the directions (az, el) in degrees (broadcast), at frequency f."""
    u = unit(np.atleast_1d(az), el).reshape(-1, 3)
    return np.exp(2j * np.pi * f / C * (pos @ u[:, 1:].T))


def db10(p, ref=None, floor=-40):
    p = np.abs(np.asarray(p, float))
    r = p.max() if ref is None else ref
    return np.maximum(10 * np.log10(np.maximum(p / r, 1e-12)), floor)


def band():
    """FFT bins of NFFT samples at FS inside 20 to 80 kHz."""
    f = np.arange(NFFT) * FS / NFFT
    return f[(f >= F_LO) & (f <= F_HI)]


def cgauss(rng, *shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def snapshots(rng, V, powers, nsnap, sig2, coherent=False):
    """X [N x nsnap] = V s + n. Independent complex Gaussian sources (leaks), or one source copied (echoes)."""
    q = len(powers)
    if coherent:
        s = np.sqrt(np.asarray(powers))[:, None] * cgauss(rng, 1, nsnap)
    else:
        s = np.sqrt(np.asarray(powers))[:, None] * cgauss(rng, q, nsnap)
    return V @ s + np.sqrt(sig2) * cgauss(rng, V.shape[0], nsnap)


def das(R, V):
    """Delay-and-sum power v^H R v / N^2 for every column of V."""
    n = V.shape[0]
    return np.real(np.einsum("im,ij,jm->m", V.conj(), R, V)) / n ** 2


def music(R, V, q):
    """MUSIC pseudo-spectrum 1/||E_n^H v||^2 (normalised by N), with q sources."""
    w, E = np.linalg.eigh(R)
    En = E[:, : R.shape[0] - q]
    return V.shape[0] / np.sum(np.abs(En.conj().T @ V) ** 2, 0)


def legend_below(fig, handles, labels, ncol, y=-0.02):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=9.5, frameon=False)


def triad(ax, x, y, g, L=0.9, lw=1.4):
    ax.plot(x, y, "o", color=INK, ms=3, zorder=6)
    ax.annotate("", (x + L * np.cos(g), y + L * np.sin(g)), (x, y),
                arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=lw, mutation_scale=7), zorder=6)
    ax.annotate("", (x - L * np.sin(g), y + L * np.cos(g)), (x, y),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=lw, mutation_scale=7), zorder=6)


# ------------------------------------------------------------------ 1. the whole message
TH_PAIR = (-2.5, 2.5)


def fig_idea(rng):
    pos = ula()
    th = np.linspace(-20, 20, 801)
    Vs = steering(pos, th)
    Vp = steering(pos, np.array(TH_PAIR))
    sig2 = 10 ** (-SNR_DB / 10)
    nsnap = 1000
    X_e = snapshots(rng, Vp, [1.0, 1.0], nsnap, sig2, coherent=True)
    X_l = snapshots(rng, Vp, [1.0, 1.0], nsnap, sig2)
    out = []
    for X in (X_e, X_l):
        R = X @ X.conj().T / nsnap
        out.append((das(R, Vs), music(R, Vs, 2)))

    fig = plt.figure(figsize=(10.5, 3.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.35)
    titles = ["a) Two Coherent Echoes\nof One Ping", "b) Two Leaks,\nMany Snapshots"]   # two lines: one ran into the next
    hs = []
    for k in range(2):
        ax = fig.add_subplot(gs[k])
        p_das, p_mu = out[k]
        h1, = ax.plot(th, db10(p_das), color=GREY, lw=1.4)
        h2, = ax.plot(th, db10(p_mu), color=MAGENTA, lw=1.6)
        for t in TH_PAIR:
            ax.plot(t, 1.5, marker="v", color=INK, ms=6, clip_on=False)
        ax.set_xlim(-20, 20)
        ax.set_ylim(-30, 2)
        ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)")
        ax.set_ylabel("Power (dB)")
        ax.set_title(titles[k], fontsize=10, loc="left")
        hs = [h1, h2]

    # c) top view: a vehicle drives by two leaks, its bearings cross at the leaks
    ax = fig.add_subplot(gs[2])
    leaks = np.array([[3.0, 3.0], [7.0, 2.2]])
    xs = np.arange(0.0, 10.01, 1.25)
    for x in xs:
        for L in leaks:
            ax.plot([x, L[0]], [0, L[1]], color=MAGENTA, lw=0.6, alpha=0.5)
    ax.plot([-0.3, 10.3], [0, 0], color=GREY, lw=1.0, ls="--")
    for x in xs[::2]:
        triad(ax, x, 0.0, 0.0, L=0.7, lw=1.2)
    ax.plot(leaks[:, 0], leaks[:, 1], "^", color=INK, ms=7, zorder=7)
    ax.set_aspect("equal")
    ax.set_anchor("N")                                    # at the top: title level with a) and b)
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-1.0, 4.0)
    ax.set_xlabel(r"$x_w$ (m)")
    ax.set_ylabel(r"$y_w$ (m)")
    ax.set_title("c) Bearings From a Passing Vehicle", fontsize=10, loc="left")
    from matplotlib.lines import Line2D
    h3 = Line2D([], [], color=MAGENTA, lw=0.8, alpha=0.6)
    h4 = Line2D([], [], marker="^", color=INK, ls="none")
    ax.apply_aspect()                                     # the legend fills the room under the flat top view c)
    pc = ax.get_position()
    fig.legend(hs + [h3, h4], ["delay-and-sum", "MUSIC", "bearing from one pose", "true direction / leak"],
               loc="upper center", bbox_to_anchor=((pc.x0 + pc.x1) / 2, pc.y0 - 0.2), ncol=2, fontsize=9.5,
               frameon=False)
    print_lines(fig).savefig(FIG / "idea.pdf")
    plt.close(fig)
    num("idSep", TH_PAIR[1] - TH_PAIR[0])
    num("idSnap", nsnap)
    num("snrDb", SNR_DB)
    num("nUla", N_ULA)
    num("dUla", LAM / 2 * 1e3, "{:.1f}")
    num("bwUla", np.degrees(0.886 * 2 / N_ULA), "{:.1f}")


# ------------------------------------------------------------------ 2. snapshots
def resolved(th, p, t1, t2, tol=1.0):
    """True if p has a local maximum within tol of t1 and of t2 and a dip of 3 dB between them."""
    i1 = np.abs(th - t1) <= tol
    i2 = np.abs(th - t2) <= tol
    mid = (th > t1 + tol) & (th < t2 - tol)
    if not mid.any():
        return False
    a, b, m = p[i1].max(), p[i2].max(), p[mid].min()
    pk = np.r_[False, (p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]), False]
    return bool(pk[i1].any() and pk[i2].any() and m < 0.5 * min(a, b))


def snapshot_numbers(rng):
    """Decorrelation and MUSIC resolution against the number of snapshots (numbers only, figure cut 2026-11-24)."""
    pos = ula()
    Vp = steering(pos, np.array(TH_PAIR))
    th = np.linspace(-10, 10, 401)
    Vs = steering(pos, th)
    ns = np.unique(np.round(np.logspace(0, 4, 17)).astype(int))
    runs = 200
    rho = np.zeros(len(ns))
    for a, n in enumerate(ns):
        s = cgauss(rng, runs, 2, n)
        c = np.sum(s[:, 0] * s[:, 1].conj(), -1)
        rho[a] = np.mean(np.abs(c) / np.sqrt(np.sum(np.abs(s[:, 0]) ** 2, -1) * np.sum(np.abs(s[:, 1]) ** 2, -1)))
    nsr = np.array([2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 100, 160, 250, 400, 1000])
    snrs = [10.0, 0.0]
    pres = np.zeros((3, len(nsr)))
    for b, snr in enumerate(snrs):
        sig2 = 10 ** (-snr / 10)
        for a, n in enumerate(nsr):
            ok = 0
            for _ in range(runs):
                X = snapshots(rng, Vp, [1.0, 1.0], n, sig2)
                R = X @ X.conj().T / n
                ok += resolved(th, music(R, Vs, 2), *TH_PAIR)
            pres[b, a] = ok / runs
    sig2 = 10 ** (-SNR_DB / 10)
    for a, n in enumerate(nsr):
        ok = 0
        for _ in range(runs // 4):
            X = snapshots(rng, Vp, [1.0, 1.0], n, sig2, coherent=True)
            R = X @ X.conj().T / n
            ok += resolved(th, music(R, Vs, 2), *TH_PAIR)
        pres[2, a] = ok / (runs // 4)

    nrec = int(T_REC * FS / NFFT)
    num("rhoHundred", float(np.interp(100, ns, rho)), "{:.2f}")
    num("nRec", nrec)
    num("tRec", T_REC * 1e3)
    num("nBins", len(band()))
    num("binHz", FS / NFFT / 1e3, "{:.2f}")
    num("nTotal", nrec * len(band()))
    # snapshots needed for 90 % resolution at 0 and 10 dB
    for b, nm in enumerate(["nNinetyTen", "nNinetyZero"]):
        i = np.argmax(pres[b] >= 0.9)
        num(nm, nsr[i] if pres[b, i] >= 0.9 else nsr[-1])
    num("pCoh", 100 * pres[2].max())


# ------------------------------------------------------------------ 3. bandwidth and a random line
def bb_energyscape(rng, pos, srcs, th, el=0.0, nsnap=None, sig2=None, look_el=0.0):
    """Broadband DAS energyscape: sum over the bins of v^H R_f v / N^2, leaks with a flat spectrum.
    srcs: list of (az, el, power). Returns P over the look directions (th, look_el broadcast)."""
    nsnap = nsnap or int(T_REC * FS / NFFT)
    sig2 = 10 ** (-SNR_DB / 10) if sig2 is None else sig2
    P = 0.0
    for f in band():
        V = steering(pos, np.array([s[0] for s in srcs]), np.array([s[1] for s in srcs]), f)
        X = snapshots(rng, V, [s[2] for s in srcs], nsnap, sig2)
        R = X @ X.conj().T / nsnap
        P = P + das(R, steering(pos, th, look_el, f))
    return P / len(band())


def random_numbers(rng):
    """Regular against random line of 16 over the band (numbers only, figure cut 2026-11-24)."""
    reg, ran = ula(), random_line()
    th = np.linspace(-90, 90, 721)
    srcs = [(40.0, 0.0, 1.0), (-40.0, 0.0, 10 ** (-1.5))]
    sig2 = 10 ** (-SNR_DB / 10)
    P_reg = bb_energyscape(rng, reg, srcs, th, sig2=sig2)
    P_ran = bb_energyscape(rng, ran, srcs, th, sig2=sig2)
    # single-leak patterns (no noise, exact), to read the grating-lobe level
    f = band()
    # grating lobe at 80 kHz for a source at 40 deg on the regular line
    g = np.degrees(np.arcsin(np.sin(np.radians(40)) - C / F_HI / (LAM / 2)))
    num("gratEighty", g)
    weak = np.abs(th + 40) < 2
    num("weakReg", 10 * np.log10(P_reg[weak].max() / P_reg.max()), "{:.0f}")
    num("weakRan", 10 * np.log10(P_ran[weak].max() / P_ran.max()), "{:.0f}")
    num("apRan", (ran[:, 0].max() - ran[:, 0].min()) * 1e3)
    for nm, P in (("wReg", P_reg), ("wRan", P_ran)):
        pk = P / P.max()
        i0 = np.argmax(pk)
        lo, hi = i0, i0
        while pk[lo] >= 0.5:
            lo -= 1
        while pk[hi] >= 0.5:
            hi += 1
        num(nm, th[hi] - th[lo], "{:.1f}")
    plat = (th < -25) & (th > -85) & (np.abs(th + 40) > 6)
    num("platReg", 10 * np.log10(np.median(P_reg[plat]) / P_reg.max()))
    num("platRan", 10 * np.log10(np.median(P_ran[plat]) / P_ran.max()))
    num("floorInv", -10 * np.log10(N_ULA))
    num("apReg", (reg[:, 0].max() - reg[:, 0].min()) * 1e3)


# ------------------------------------------------------------------ 4. the eRTIS: DAS, MUSIC, L1
AZ = np.arange(-30, 31, 1.0)
EL = np.arange(-20, 21, 1.0)
AZD = np.arange(-30, 30.01, 0.5)        # dictionary grid, finer than the image (as in the 2014 paper)
ELD = np.arange(-20, 20.01, 0.5)
WEAK_DB = -15.0
LEAKS = [(-18.3, 9.6, 1.0), (14.6, -10.4, 1.0), (21.4, 11.7, 1.0), (2.6, 0.4, 1.0), (7.6, 2.8, 10 ** (WEAK_DB / 10))]
LAM_REL = 1e-3


def nonneg_fista(H, P, lam, n_iter=1500):
    """min_q 1/2 ||P - H q||^2 + lam * sum(q), q >= 0 (projected FISTA). H float32."""
    x = np.ones(H.shape[1], np.float32)
    for _ in range(30):                       # power iteration for the Lipschitz constant ||H||^2
        x = H.T @ (H @ x)
        x /= np.linalg.norm(x)
    L = 1.01 * float(np.linalg.norm(H.T @ (H @ x)))
    q = np.zeros(H.shape[1], np.float32)
    z, t = q.copy(), 1.0
    for _ in range(n_iter):
        g = H.T @ (H @ z - P)
        qn = np.maximum(z - (g + lam) / L, 0)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = qn + (t - 1) / tn * (qn - q)
        q, t = qn, tn
    return q


def fig_ertis(rng):
    pos = ertis()
    A, E = np.meshgrid(AZ, EL)
    a, e = A.ravel(), E.ravel()
    Ad, Ed = np.meshgrid(AZD, ELD)
    ad, ed = Ad.ravel(), Ed.ravel()
    fb = band()
    nrec = int(T_REC * FS / NFFT)
    sig2 = 10 ** (-SNR_DB / 10)
    la = np.array([s[0] for s in LEAKS])
    le = np.array([s[1] for s in LEAKS])
    lp = [s[2] for s in LEAKS]
    P = np.zeros(a.size)
    Mu = np.zeros(a.size)
    H = np.zeros((a.size, ad.size), np.float32)
    psf0 = np.zeros(a.size)
    for f in fb:
        Vg = steering(pos, a, e, f)
        Vd = steering(pos, ad, ed, f)
        X = snapshots(rng, steering(pos, la, le, f), lp, nrec, sig2)
        R = X @ X.conj().T / nrec
        P += das(R, Vg)
        m = music(R, Vg, len(LEAKS))
        Mu += m / m.max()
        H += (np.abs(Vg.conj().T.astype(np.complex64) @ Vd.astype(np.complex64)) ** 2
              / pos.shape[0] ** 2).astype(np.float32)
        psf0 += np.abs(Vg.conj().T @ steering(pos, 0.0, 0.0, f)[:, 0]) ** 2
    P /= len(fb)
    H /= len(fb)
    Mu /= len(fb)
    Pn = (P - sig2 / pos.shape[0]).astype(np.float32)     # remove the known noise floor of the image
    lam = LAM_REL * float(np.max(H.T @ Pn))
    q = nonneg_fista(H, Pn, lam)

    fig = plt.figure(figsize=(10.5, 6.4))
    gs = fig.add_gridspec(2, 2, wspace=0.22, hspace=0.55)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(pos[:, 0] * 1e3, pos[:, 1] * 1e3, "o", color=INK, ms=4)
    ax.set_aspect("equal")
    ax.set_xlim(45, -45)
    ax.set_xlabel(r"$p_y(i)$ (mm)")
    ax.set_ylabel(r"$p_z(i)$ (mm)")
    ax.set_title("a) eRTIS Array Layout", fontsize=10)

    def img(ax, Z, title, az=AZ, el=EL, floor=-30):
        st = az[1] - az[0]
        im = ax.imshow(db10(Z, floor=floor).reshape(len(el), len(az)), origin="lower", cmap=CMAP, aspect="equal",
                       extent=[az[0] - st / 2, az[-1] + st / 2, el[0] - st / 2, el[-1] + st / 2], vmin=floor,
                       vmax=0, interpolation="nearest", rasterized=True)
        for s in LEAKS:
            ax.plot(s[0], s[1] - 2.3, marker="^", ms=6, mec="white", mew=0.8,     # just below the leak
                    mfc=INK if s[2] == 1 else "none", ls="none")
        ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)")
        ax.set_ylabel(r"Elevation $\varphi$ ($^\circ$)")
        ax.set_title(title, fontsize=10)
        ax.grid(False)
        return im

    img(fig.add_subplot(gs[0, 1]), P, "b) Delay-and-Sum Energyscape")
    img(fig.add_subplot(gs[1, 0]), Mu, "c) Broadband MUSIC")
    axd = fig.add_subplot(gs[1, 1])
    im = img(axd, np.maximum(q, 1e-12), "d) L1 Decomposition", AZD, ELD)
    fig.canvas.draw()
    pd = axd.get_position()
    cax = fig.add_axes([pd.x1 + 0.015, pd.y0, 0.012, pd.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Power (dB)")
    from matplotlib.lines import Line2D
    legend_below(fig, [Line2D([], [], marker="^", color=INK, ls="none"),
                       Line2D([], [], marker="^", color=INK, mfc="none", ls="none")],
                 ["leak, true direction", f"weak leak ({WEAK_DB:.0f} dB)"], 2, y=0.03)
    print_lines(fig).savefig(FIG / "ertis.pdf")
    plt.close(fig)

    w = LEAKS[-1]
    win = np.hypot(a - w[0], e - w[1]) <= 1.5
    num("weakDas", 10 * np.log10(P[win].max() / P.max()))
    num("weakDb", -WEAK_DB)
    # L1 power summed within 2 deg of every leak, weak against the mean of the strong ones
    tot = np.array([q[np.hypot(ad - s[0], ed - s[1]) <= 2.0].sum() for s in LEAKS])
    num("weakLone", 10 * np.log10(max(tot[-1], 1e-12) / tot[:-1].mean()), "{:.1f}")
    far = np.ones(ad.size, bool)
    for s in LEAKS:
        far &= np.hypot(ad - s[0], ed - s[1]) > 2.0
    num("lOneFar", max(np.ceil(1000 * q[far].sum() / q.sum()) / 10, 0.1), "{:.1f}")   # upper bound, %
    num("nDir", a.size)
    num("nDict", ad.size)
    num("nMic", pos.shape[0])
    num("apErtisY", (pos[:, 0].max() - pos[:, 0].min()) * 1e3)
    num("apErtisZ", (pos[:, 1].max() - pos[:, 1].min()) * 1e3)
    num("weakSep", np.hypot(LEAKS[-1][0] - LEAKS[-2][0], LEAKS[-1][1] - LEAKS[-2][1]), "{:.1f}")
    # broadband -3 dB width of the eRTIS PSF straight ahead, along azimuth and along elevation
    k0 = (psf0 / psf0.max()).reshape(A.shape)
    num("wErtis", np.sum(k0[EL == 0][0] >= 0.5))
    num("wErtisEl", np.sum(k0[:, AZ == 0][:, 0] >= 0.5))


# ------------------------------------------------------------------ 5. from directions to a map
H_SENS = 1.0      # sensor height (m)
MAP_LEAKS = np.array([[4.0, 3.5, 3.0], [9.5, -2.8, 2.2], [14.0, 3.0, 4.2]])
WALL_Y = 5.0      # the far wall, lined with metal cabinets for x_w > CAB_X
CAB_X = 10.0
ROOM = (-1.0, 18.0, -4.0, WALL_Y)


def drive(step=0.5, x0=0.0, x1=17.0):
    xs = np.arange(x0, x1 + 1e-9, step)
    return np.c_[xs, np.zeros_like(xs), np.zeros_like(xs)]       # x_w, y_w, gamma


def bearings(rng, poses, sources, s_dir, s_pos=0.05, s_head=0.5, rmax=9.0):
    """For every pose and every source within rmax (horizontal), a ray: (pose index, source index, origin, unit
    direction in the world frame). The pose is perturbed (as SLAM gives it) and the direction is noisy."""
    rays = []
    for t, (x, y, g) in enumerate(poses):
        xe = x + s_pos * rng.standard_normal()
        ye = y + s_pos * rng.standard_normal()
        ge = g + np.radians(s_head) * rng.standard_normal()
        for n, L in enumerate(sources):
            d = L - np.array([x, y, H_SENS])
            if np.hypot(d[0], d[1]) > rmax:
                continue
            th = np.arctan2(d[1], d[0]) - g + np.radians(s_dir) * rng.standard_normal()
            ph = np.arctan2(d[2], np.hypot(d[0], d[1])) + np.radians(s_dir) * rng.standard_normal()
            u = np.array([np.cos(ph) * np.cos(th + ge), np.cos(ph) * np.sin(th + ge), np.sin(ph)])
            rays.append((t, n, np.array([xe, ye, H_SENS]), u))
    return rays


def closest(o1, u1, o2, u2):
    """Midpoint of the shortest segment between two rays and its length."""
    w = o1 - o2
    b = u1 @ u2
    den = 1 - b * b
    if den < 1e-6:
        return None, np.inf
    s = (b * (u2 @ w) - (u1 @ w)) / den
    r = ((u2 @ w) - b * (u1 @ w)) / den
    if s <= 1.0 or r <= 1.0:          # not near the sensor, where all rays of nearby poses meet
        return None, np.inf
    p1, p2 = o1 + s * u1, o2 + r * u2
    return (p1 + p2) / 2, np.linalg.norm(p1 - p2)


def ls_fix(rays, s_dir):
    """Least-squares point closest to all rays, weighted by 1/(r^2 sigma^2), and its covariance Omega^-1."""
    l = None
    for it in range(3):
        G = np.zeros((3, 3))
        b = np.zeros(3)
        for (_, _, o, u) in rays:
            Pi = np.eye(3) - np.outer(u, u)
            r2 = 1.0 if l is None else max(np.sum((l - o) ** 2), 0.25)
            W = Pi / (r2 * np.radians(s_dir) ** 2)
            G += W
            b += W @ o
        l = np.linalg.solve(G, b)
    return l, np.linalg.inv(G)


def map_leaks(rays, s_dir, gate=0.3, radius=1.0, min_pts=20):
    """Pairwise intersections (shorter than gate), clusters by density (greedy, radius), and a least-squares fix
    from the rays that pass the cluster center within radius/2."""
    pts = []
    for a in range(len(rays)):
        for b in range(a + 1, len(rays)):
            if abs(rays[a][0] - rays[b][0]) < 2:      # at least two poses (1 m) of baseline
                continue
            p, d = closest(rays[a][2], rays[a][3], rays[b][2], rays[b][3])
            if p is not None and d < gate:
                pts.append(p)
    pts = np.array(pts)
    fixes = []
    left = np.ones(len(pts), bool)
    while left.sum() >= min_pts:
        P = pts[left]
        cnt = np.array([np.sum(np.linalg.norm(P[:, :2] - p[:2], axis=1) < radius) for p in P])
        i = np.argmax(cnt)
        if cnt[i] < min_pts:
            break
        cen = P[np.linalg.norm(P[:, :2] - P[i, :2], axis=1) < radius].mean(0)
        sel = []
        for ray in rays:
            o, u = ray[2], ray[3]
            r = (cen - o) @ u
            if r > 0 and np.linalg.norm(cen - o - r * u) < radius / 2:
                sel.append(ray)
        if len({r[0] for r in sel}) >= 6:              # seen from at least six poses
            l, Cl = ls_fix(sel, s_dir)
            chi2 = np.mean([np.sum(((np.eye(3) - np.outer(u, u)) @ (l - o)) ** 2) / (np.sum((l - o) ** 2)
                            * np.radians(s_dir) ** 2) for (_, _, o, u) in sel])
            if chi2 < 9.0:                              # rays consistent with one point (3 sigma)
                fixes.append((l, Cl, len(sel)))
        left &= np.linalg.norm(pts[:, :2] - cen[:2], axis=1) >= 2 * radius
    return pts, fixes


def fig_map(rng):
    s_dir = 1.0
    poses = drive()
    ghost = MAP_LEAKS[2] * np.array([1, 1, 1])
    ghost = np.array([ghost[0], 2 * WALL_Y - ghost[1], ghost[2]])      # mirror image of leak 3 in the wall
    srcs = np.vstack([MAP_LEAKS, ghost])
    rays = bearings(rng, poses, srcs, s_dir, rmax=14.0)
    # the ghost is only heard where the reflection reaches the sensor: keep its rays for x_w > 8 m
    rays = [r for r in rays if not (r[1] == 3 and poses[r[0], 0] < 8.0)]
    rays = [r for r in rays if r[1] == 3 or np.hypot(*(srcs[r[1], :2] - poses[r[0], :2])) <= 9.0]
    pts, fixes = map_leaks(rays, s_dir)

    fig = plt.figure(figsize=(10.5, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1.0], wspace=0.25)
    ax = fig.add_subplot(gs[0])
    x0, x1, y0, y1 = ROOM
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=INK, lw=1.0)
    ax.plot([CAB_X, x1], [WALL_Y, WALL_Y], color=INK, lw=3.5)
    ax.text(CAB_X - 0.3, WALL_Y + 0.3, "metal cabinets", ha="right", fontsize=8)
    for (t, n, o, u) in rays:
        L = 9.0 if n < 3 else 14.0
        h = np.hypot(u[0], u[1])
        ax.plot([o[0], o[0] + L * u[0] / h], [o[1], o[1] + L * u[1] / h], color=MAGENTA if n < 3 else GREY,
                lw=0.4, alpha=0.35)
    ax.plot(pts[:, 0], pts[:, 1], ".", color=TEAL, ms=1.2, alpha=0.4, rasterized=True)
    ax.plot(poses[:, 0], poses[:, 1], "--", color=GREY, lw=1.0)
    for p in poses[::6]:
        triad(ax, p[0], p[1], p[2], L=0.8, lw=1.2)
    ax.plot(MAP_LEAKS[:, 0], MAP_LEAKS[:, 1], "^", color=INK, ms=5, zorder=7)
    ax.plot(ghost[0], ghost[1], "^", color=INK, mfc="white", ms=5, zorder=7)
    for (l, Cl, m) in fixes:
        col = MAGENTA if l[1] < WALL_Y else GREY
        w, V = np.linalg.eigh(Cl[:2, :2])
        ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
        ax.add_patch(Ellipse(l[:2], 2 * 3 * np.sqrt(w[1]), 2 * 3 * np.sqrt(w[0]), angle=ang, fc="none", ec=col,
                             lw=1.2, zorder=8))
        ax.plot(l[0], l[1], "+", color=col, ms=13, mew=1.8, zorder=8)
    ax.set_aspect("equal")
    ax.set_xlim(-1.5, 18.5)
    ax.set_ylim(-4.5, 9.5)
    ax.set_xlabel(r"$x_w$ (m)")
    ax.set_ylabel(r"$y_w$ (m)")
    ax.set_title("a) Bearings, Intersections and Fixes", fontsize=10)

    # b) Monte Carlo: horizontal and vertical error against the bearing noise
    ax = fig.add_subplot(gs[1])
    sds = np.array([0.5, 1.0, 2.0, 3.0, 4.0])
    runs = 60
    eh, ev, th_h, th_v = [], [], [], []
    for sd in sds:
        errs = []
        cov = []
        for _ in range(runs):
            rr = bearings(rng, poses, MAP_LEAKS, sd, rmax=9.0)
            for n in range(3):
                sel = [r for r in rr if r[1] == n]
                l, Cl = ls_fix(sel, sd)
                errs.append(l - MAP_LEAKS[n])
                cov.append(Cl)
        errs = np.array(errs)
        cov = np.array(cov)
        eh.append(np.sqrt(np.mean(errs[:, 0] ** 2 + errs[:, 1] ** 2)))
        ev.append(np.sqrt(np.mean(errs[:, 2] ** 2)))
        th_h.append(np.sqrt(np.mean(cov[:, 0, 0] + cov[:, 1, 1])))
        th_v.append(np.sqrt(np.mean(cov[:, 2, 2])))
    h1, = ax.plot(sds, np.array(eh) * 100, "o", color=MAGENTA, ms=5)
    h2, = ax.plot(sds, np.array(ev) * 100, "s", color=TEAL, ms=5)
    h3, = ax.plot(sds, np.array(th_h) * 100, "-", color=MAGENTA, lw=1.2)
    ax.plot(sds, np.array(th_v) * 100, "-", color=TEAL, lw=1.2)
    ax.set_xlabel(r"Direction error $\sigma_\psi$ ($^\circ$)")
    ax.set_ylabel("Rms position error (cm)")
    ax.set_title("b) Position Error of the Fix", fontsize=10)
    ax.set_xlim(0, 4.3)
    ax.set_ylim(0, None)
    h4, = ax.plot([], [], "-", color=TEAL, lw=1.2)
    ax.legend([(h1, h3), (h2, h4)], ["horizontal", "vertical"], loc="upper left", fontsize=9.5, frameon=False)
    from matplotlib.lines import Line2D
    legend_below(fig, [Line2D([], [], color=MAGENTA, lw=1.5), Line2D([], [], color=GREY, lw=1.5),
                       Line2D([], [], marker=".", color=TEAL, ls="none"),
                       Line2D([], [], marker="^", color=INK, ls="none"),
                       Line2D([], [], marker="^", color=INK, mfc="white", ls="none"),
                       Line2D([], [], marker="+", color=MAGENTA, ls="none", mew=1.6)],
                 ["bearing to a leak", "bearing to the mirror image", "intersection", "leak", "mirror image",
                  r"fix with $3\sigma$ ellipse"], 3, y=0.0)
    print_lines(fig).savefig(FIG / "map.pdf")
    plt.close(fig)

    good = [f for f in fixes if f[0][1] < WALL_Y]
    errs = [min(np.linalg.norm(f[0] - L) for L in MAP_LEAKS) for f in good]
    num("mapNfix", len(fixes))
    num("mapErrMax", 100 * max(errs))
    gfix = [f for f in fixes if f[0][1] >= WALL_Y]
    num("ghostErr", 100 * np.linalg.norm(gfix[0][0] - ghost) if gfix else 0.0)
    num("nPoses", len(poses))
    num("trackLen", poses[-1, 0] - poses[0, 0])
    num("nRays", len(rays))
    num("nPts", len(pts))
    num("ehOne", 100 * eh[1])
    num("evOne", 100 * ev[1])
    num("sensH", H_SENS, "{:.1f}")
    num("rMax", 9.0)
    # decorrelation of a mirror image by the bandwidth: |sinc(Delta f * Delta tau)|, first zero
    num("dfKHz", (F_HI - F_LO) / 1e3)
    num("tauZero", 1e6 / (F_HI - F_LO), "{:.1f}")
    num("pathZero", C / (F_HI - F_LO) * 1e3, "{:.1f}")
    # in one DFT bin (MUSIC, the covariance of one bin) the band is only FS / NFFT wide: first zero at c NFFT / FS
    num("pathBinCm", C / (FS / NFFT) * 100, "{:.0f}")
    dpath = np.linalg.norm(ghost - np.array([14.0, 0, H_SENS])) - np.linalg.norm(MAP_LEAKS[2] - np.array([14.0, 0, H_SENS]))
    num("ghostPath", dpath, "{:.1f}")


# ------------------------------------------------------------------ literature values (typed from the papers)
def literature():
    # Schenck, Daems, Steckel, IEEE Sensors 2019, introduction: leaks waste 10 to 30 % of compressor energy.
    num("lossLo", 10)
    num("lossHi", 30)
    # Same paper, Tables I and II, "2D error mean location" and "3D error mean location", leaks A to C, two runs.
    e2 = [0.3154, 0.1520, 0.2086, 0.2494, 0.1299, 0.4606]
    e3 = [0.4403, 0.4719, 0.9443, 0.3879, 0.4379, 0.4895]
    num("litTwoLo", 100 * min(e2))
    num("litTwoHi", 100 * max(e2))
    num("litThreeLo", 100 * min(e3))
    num("litThreeHi", 100 * max(e3))
    # Same paper: 2 measurements per second of 30 ms, room map 15 m x 25 m, 70 m of tubing, leaks of 1 to 2 mm,
    # 400 and 200 kPa, leak heights 1.85 to 2.5 m (IROS version).
    num("litRate", 2)
    num("litTube", 70)
    num("litPhi", 1)


def write_numbers():
    lines = ["% generated by code/make_figures.py, do not edit"]
    for k, v in NUM.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (FIG / "numbers.tex").write_text("\n".join(lines) + "\n")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    rng = np.random.default_rng(2114)
    fig_idea(rng)
    snapshot_numbers(rng)
    random_numbers(rng)
    fig_ertis(rng)
    fig_map(rng)
    literature()
    write_numbers()


if __name__ == "__main__":
    main()
