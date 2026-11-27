"""Figures and numbers for TQOE Book 13.4, "Motion as an Aperture: Synthetic Aperture Sonar".

All simulations are illustrations of my own: point reflectors, a flat-band call (20 to 80 kHz, 6.3), no noise.
The matched-filtered echo of a point is written in closed form as the analytic autocorrelation of the flat-band call,
h(tau) = exp(j 2 pi f_c tau) * sinc(Delta_f tau), so that delay-and-sum over poses (backprojection) can be evaluated
exactly at each pixel, without sampling in time.

Writes figures/idea.pdf, figures/sampling.pdf, figures/focus.pdf, figures/isar.pdf and figures/numbers.tex.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401
from frames import scene_axes, triad_top  # noqa: E402
import plotstyle  # noqa: E402

# Jan, 2026-11-25: "Such big text" on the 1x4 rows. These two figures print their text at 6.5 pt (not the 8 to 9 pt default).
SMALL_PT = dict(tick=6.0, label=6.5, title=6.5, legend=6.0, other_min=5.5, other_max=6.5)


def save_small(fig, path):
    old = dict(plotstyle.PRINT_PT)
    plotstyle.PRINT_PT.update(SMALL_PT)
    try:
        print_lines(fig).savefig(path)
    finally:
        plotstyle.PRINT_PT.clear()
        plotstyle.PRINT_PT.update(old)

FIG = HERE / "figures"
INK = "#222222"

C = 343.0                      # speed of sound (m/s)
F1, F2 = 20e3, 80e3            # eRTIS band
FC, DF = 0.5 * (F1 + F2), F2 - F1
LAM_MIN = C / F2
LAM_C = C / FC
DY = LAM_MIN / 4               # along-track ping spacing (m), the monostatic Nyquist step
D_SA = 0.6                     # synthetic aperture (track length, m)
D_ERTIS = 0.066                # eRTIS extent along y (m)
N_ULA = 32
RNG = np.random.default_rng(7)

numbers = {}


def num(name, value, fmt="{:.0f}"):
    numbers[name] = fmt.format(value)


# --------------------------------------------------------------------------------------------- the echo model
def h(tau, fc=FC, df=DF):
    """Analytic matched-filter output of a band of width df around fc, normalized to 1 at tau = 0."""
    return np.exp(2j * np.pi * fc * tau) * np.sinc(df * tau)


def backproject(px, py, sensors, targets, fc=FC, df=DF, envelope=False, err=None, comp=None, chunk=1500):
    """Delay-and-sum over poses of monostatic echoes.

    px, py   : pixel coordinates (arrays of the same shape), m
    sensors  : (Np, 2) nominal sensor positions (x, y) used for focusing
    targets  : list of (x, y, A)
    err      : (Np, 2) true minus nominal sensor position (the track error), or None
    comp     : (Np,) delay correction added at each pose (s), or None
    """
    shp = px.shape
    P = np.stack([px.ravel(), py.ravel()], 1)
    true = sensors if err is None else sensors + err
    out = np.zeros(P.shape[0], complex)
    for k in range(0, P.shape[0], chunk):
        p = P[k:k + chunk]
        r_pix = np.hypot(p[:, None, 0] - sensors[None, :, 0], p[:, None, 1] - sensors[None, :, 1])
        tau_pix = 2 * r_pix / C
        if comp is not None:
            tau_pix = tau_pix + comp[None, :]
        acc = np.zeros(tau_pix.shape, complex)
        for (tx, ty, A) in targets:
            r_t = np.hypot(tx - true[:, 0], ty - true[:, 1])
            acc += A * h(tau_pix - 2 * r_t[None, :] / C, fc, df)
        out[k:k + chunk] = (np.abs(acc) if envelope else acc).sum(1)
    return out.reshape(shp)


def ula_image(px, py, targets, fc=FC, df=DF, chunk=1500):
    """Delay-and-sum image of a real line array along y (N_ULA microphones over the eRTIS extent), one emitter at 0."""
    mics = (np.arange(N_ULA) - (N_ULA - 1) / 2) * D_ERTIS / (N_ULA - 1)
    shp = px.shape
    P = np.stack([px.ravel(), py.ravel()], 1)
    out = np.zeros(P.shape[0], complex)
    for k in range(0, P.shape[0], chunk):
        p = P[k:k + chunk]
        re = np.hypot(p[:, 0], p[:, 1])
        ri = np.hypot(p[:, None, 0], p[:, None, 1] - mics[None, :])
        tau_pix = (re[:, None] + ri) / C
        acc = np.zeros(tau_pix.shape, complex)
        for (tx, ty, A) in targets:
            tau_t = (np.hypot(tx, ty) + np.hypot(tx, ty - mics)) / C
            acc += A * h(tau_pix - tau_t[None, :], fc, df)
        out[k:k + chunk] = acc.sum(1)
    return out.reshape(shp)


def track(length=D_SA, dy=DY):
    y = np.arange(-length / 2, length / 2 + 1e-9, dy)
    return np.stack([np.zeros_like(y), y], 1)


def db(img, ref=None):
    a = np.abs(img)
    return 20 * np.log10(a / (a.max() if ref is None else ref) + 1e-12)


def image_axes(ax, ylim, xlim, title):
    scene_axes(ax, fs=9)
    ax.set_xlim(ylim[1], ylim[0])
    ax.set_ylim(*xlim)
    ax.set_title(title)
    ax.grid(False)


def show(ax, Y, X, img, vmin=-30, ref=None):
    return ax.pcolormesh(Y, X, db(img, ref), cmap=CMAP, vmin=vmin, vmax=0, shading="auto", rasterized=True)


def colorbar(fig, ax, im, label="Level (dB)"):
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(label)
    return cb


def width_3db(y, cut):
    """3 dB width of the main lobe of |cut| around its maximum (linear interpolation)."""
    a = np.abs(cut) / np.abs(cut).max()
    k = int(np.argmax(a))
    lev = 10 ** (-3 / 20)
    i = k
    while i > 0 and a[i] > lev:
        i -= 1
    j = k
    while j < len(a) - 1 and a[j] > lev:
        j += 1
    yl = np.interp(lev, [a[i], a[i + 1]], [y[i], y[i + 1]])
    yr = np.interp(lev, [a[j], a[j - 1]], [y[j], y[j - 1]])
    return abs(yr - yl)


# ------------------------------------------------------------------------------------------------ figure 1
SCENE = [(1.0, 0.25, 1.0), (1.5, 0.03, 1.0), (1.5, -0.03, 1.0), (1.3, -0.25, 1.0)]


def fig_idea():
    S = track()
    num("nPose", len(S))
    num("dSA", D_SA * 100)                      # cm
    num("dyMm", DY * 1e3, "{:.2f}")
    num("lamMinMm", LAM_MIN * 1e3, "{:.1f}")
    num("lamCMm", LAM_C * 1e3, "{:.1f}")
    num("ertisMm", D_ERTIS * 1e3)
    num("pairCm", (SCENE[1][1] - SCENE[2][1]) * 100)

    ys = np.linspace(-0.4, 0.4, 261)
    xs = np.linspace(0.85, 1.65, 261)
    Y, X = np.meshgrid(ys, xs)
    img_sa = backproject(X, Y, S, SCENE)
    img_ra = ula_image(X, Y, SCENE)

    # echoes: matched-filter envelope over range for each pose
    rr = np.linspace(0.85, 1.65, 500)
    acc = np.zeros((len(rr), len(S)), complex)
    for (tx, ty, A) in SCENE:
        rt = np.hypot(tx - S[:, 0], ty - S[:, 1])
        acc += A * h(2 * (rr[:, None] - rt[None, :]) / C)
    E = np.abs(acc)

    fig, axs = plt.subplots(1, 4, figsize=(8.4, 2.45), gridspec_kw=dict(wspace=0.45))
    axs = axs.ravel()
    # a) geometry
    ax = axs[0]
    scene_axes(ax, fs=9)
    ax.set_adjustable("box")
    ax.plot(S[:, 1], S[:, 0], color=GREY, lw=3, solid_capstyle="butt", zorder=2)
    for yy in S[::56, 1]:
        ax.plot(yy, 0, "o", color=INK, ms=1.8, zorder=5)   # small: print_lines scales the markers
    triad_top(ax, y0=S[-1, 1], x0=0.0, L=0.18, lw=1.6)
    ax.annotate("", xy=(S[-1, 1] - 0.02, -0.12), xytext=(S[0, 1] + 0.02, -0.12),
                arrowprops=dict(arrowstyle="<-", color=INK, lw=1.0))
    ax.text(0, -0.2, "track", ha="center", va="top", fontsize=6.5)
    for (tx, ty, A) in SCENE:
        ax.plot(ty, tx, "^", color=INK, ms=4.5, mfc=INK)
    ax.set_xlim(1.05, -1.05)
    ax.set_ylim(-0.35, 1.75)
    ax.set_title("a) Geometry")
    # b) echoes
    ax = axs[1]
    ax.pcolormesh(S[:, 1], rr, 20 * np.log10(E / E.max() + 1e-12), cmap=CMAP, vmin=-30, vmax=0,
                  shading="auto", rasterized=True)
    ax.invert_xaxis()
    ax.set_xlabel(r"Track $y_t$ (m)")
    ax.set_ylabel(r"Range $r$ (m)")
    ax.set_title("b) Echoes")
    ax.grid(False)
    ax.set_box_aspect(1)
    # c) real array
    ax = axs[2]
    show(ax, Y, X, img_ra)
    image_axes(ax, (-0.4, 0.4), (0.85, 1.65), "c) Array, 6.6 cm")
    # d) synthetic aperture
    ax = axs[3]
    im = show(ax, Y, X, img_sa)
    image_axes(ax, (-0.4, 0.4), (0.85, 1.65), "d) Track, 60 cm")
    ax.set_ylabel("")
    for a in axs[2:]:
        for (tx, ty, A) in SCENE:
            a.plot(ty + 0.0, tx - 0.05, "^", color="w", ms=3, mfc="none", mew=0.6)
    for a in axs[1:]:
        a.set_box_aspect(1)
    fig.canvas.draw()
    labels = [(r"$y$ (m)", r"$x$ (m)"), (r"Track $y_t$ (m)", r"Range $r$ (m)"), (r"$y$ (m)", ""),
              (r"$y$ (m)", "")]
    for a, (xl, yl) in zip(axs, labels):
        a.set_xlabel(xl, fontsize=7.5)
        a.set_ylabel(yl, fontsize=7.5)
        a.set_title(a.get_title(), loc="center", fontsize=8)
        a.tick_params(labelsize=6.5)
    for a in axs[2:]:
        a.set_xticks([0.3, 0.0, -0.3])
    axs[1].set_xticks([0.2, 0.0, -0.2])
    axs[0].set_xticks([1, 0, -1])
    fig.subplots_adjust(left=0.06, right=0.92, bottom=0.2, top=0.88)
    fig.canvas.draw()
    pos = axs[3].get_position()
    cax = fig.add_axes([pos.x1 + 0.01, pos.y0, 0.012, pos.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Level (dB)", fontsize=7.5)
    cb.ax.tick_params(labelsize=6.5)
    save_small(fig, FIG / "idea.pdf")
    plt.close(fig)

    # resolution numbers at 1.5 m (cut through the pair)
    yc = np.linspace(-0.3, 0.3, 1201)
    one = [(1.5, 0.0, 1.0)]
    cut_sa = backproject(np.full_like(yc, 1.5), yc, S, one)
    cut_ra = ula_image(np.full_like(yc, 1.5), yc, one)
    num("resSAmm", width_3db(yc, cut_sa) * 1e3)
    num("resRAcm", width_3db(yc, cut_ra) * 100)


# ------------------------------------------------------------------------------------------------ figure 2
def fig_sampling():
    r = np.linspace(0.3, 5.0, 100)
    lam = LAM_C
    De = 0.025                                    # aperture of one transducer (m), a SensComp-sized disc
    res_ra = 0.886 * lam * r / D_ERTIS
    res_sa = 0.886 * lam * r / (2 * D_SA)
    res_strip = np.full_like(r, De / 2)
    num("deMm", De * 1e3)
    num("stripMm", De / 2 * 1e3, "{:.1f}")

    # simulated widths of the broadband synthetic aperture
    S = track()
    rs = np.array([0.5, 1.0, 2.0, 3.0, 4.0, 5.0])
    w_sim = []
    for r0 in rs:
        yc = np.linspace(-0.15 * r0, 0.15 * r0, 1501)
        w_sim.append(width_3db(yc, backproject(np.full_like(yc, r0), yc, S, [(r0, 0.0, 1.0)])))
    w_sim = np.array(w_sim)

    # cross-range cuts at 1.5 m: fine against coarse ping spacing, broadband against narrowband
    r0 = 1.5
    yc = np.linspace(-1.0, 1.0, 2001)
    coarse = 0.008
    num("coarseMm", coarse * 1e3)
    S_c = track(dy=coarse)
    one = [(r0, 0.0, 1.0)]
    cut_f = backproject(np.full_like(yc, r0), yc, S, one)
    cut_c = backproject(np.full_like(yc, r0), yc, S_c, one)
    cut_n = backproject(np.full_like(yc, r0), yc, S_c, one, fc=FC, df=4e3)
    gl = np.arcsin(LAM_C / (2 * coarse))
    num("glDeg", np.degrees(gl))
    floor_c = db(cut_c)[np.abs(yc) > 0.2].max()
    num("floorCoarse", -floor_c)

    # speed limit: one ping per lambda_min/4, a ping period that lets echoes from r_max return
    rmax = 3.0
    vmax_omni = DY / (2 * rmax / C)
    vmax_strip = (De / 2) / (2 * rmax / C)
    num("rmax", rmax)
    num("vOmniCm", vmax_omni * 100)
    num("vStripCm", vmax_strip * 100)
    num("tpMs", 2 * rmax / C * 1e3, "{:.1f}")
    num("apTime", len(S) * 2 * rmax / C)                    # s to cover the track at the omnidirectional limit

    fig, axs = plt.subplots(1, 2, figsize=(10.0, 3.7), gridspec_kw=dict(wspace=0.3))
    ax = axs[0]
    ax.semilogy(r, res_ra * 1e3, color=GREY, lw=2, label="real array")
    ax.semilogy(r, res_sa * 1e3, color=MAGENTA, lw=2, label="60 cm track")
    ax.semilogy(rs, w_sim * 1e3, "o", color=MAGENTA, mfc="w", ms=4.5, mew=1.0, label="simulated")
    ax.semilogy(r, res_strip * 1e3, color=TEAL, lw=2, ls="--", label="stripmap")
    ax.set_xlabel(r"Range $r$ (m)")
    ax.set_ylabel(r"Cross-range resolution $\Delta y$ (mm)")
    ax.set_xlim(0, 5)
    ax.set_ylim(1, 1e4)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, columnspacing=1.0)
    ax.set_title("a) Resolution Against Range")
    ax = axs[1]
    ax.plot(yc, db(cut_n), color=GREY, lw=0.7, label="50 kHz, 8 mm")
    ax.plot(yc, db(cut_c), color=TEAL, lw=0.9, label="20 to 80 kHz, 8 mm")
    ax.plot(yc, db(cut_f), color=MAGENTA, lw=1.1, label=r"20 to 80 kHz, $\lambda_{\min}/4$")
    ax.set_xlim(1.0, -1.0)
    ax.set_xlabel(r"Cross-range $y$ (m), left $\leftarrow$")
    ax.set_ylabel("Level (dB)")
    ax.set_ylim(-60, 22)
    ax.set_yticks([-60, -40, -20, 0])
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)
    ax.set_title("b) Cross-Range Cut at 1.5 m")
    print_lines(fig).savefig(FIG / "sampling.pdf")
    plt.close(fig)
    num("resSAfiveMm", res_sa[-1] * 1e3)
    num("resRAfiveCm", res_ra[-1] * 100)


# ------------------------------------------------------------------------------------------------ figure 3
def smooth_error(n, sigma, corr=0.05, dy=DY, rng=RNG):
    """A smooth random deviation of the track in x (m), Gaussian correlation length corr (m), rms sigma."""
    w = rng.standard_normal(n + 400)
    k = np.exp(-0.5 * (np.arange(-200, 201) * dy / corr) ** 2)
    e = np.convolve(w, k, mode="same")[200:200 + n]
    e -= e.mean()
    return sigma * e / e.std()


def ref_delays(S, err, ref):
    """Delay error of the reference reflector at each pose, measured from the echo itself (envelope peak, then
    phase), as the autofocus would do it."""
    tx, ty, A = ref
    r_nom = np.hypot(tx - S[:, 0], ty - S[:, 1])
    T = S + err
    r_true = np.hypot(tx - T[:, 0], ty - T[:, 1])
    dt = np.linspace(-60e-6, 60e-6, 2401)
    s = A * h((2 * r_nom[:, None] / C + dt[None, :]) - 2 * r_true[:, None] / C)
    k = np.argmax(np.abs(s), 1)
    coarse = dt[k]
    ph = np.angle(s[np.arange(len(S)), k])
    return coarse - ph / (2 * np.pi * FC)


def fig_focus():
    S = track()
    sig = 1.5e-3
    num("sigMm", sig * 1e3, "{:.1f}")
    err = np.zeros_like(S)
    err[:, 0] = smooth_error(len(S), sig)
    scene = SCENE
    ref = (1.15, 0.0, 3.0)
    ys = np.linspace(-0.3, 0.3, 241)
    xs = np.linspace(1.05, 1.65, 241)
    Y, X = np.meshgrid(ys, xs)
    full = scene + [ref]
    img0 = backproject(X, Y, S, full)
    img1 = backproject(X, Y, S, full, err=err)
    comp = ref_delays(S, err, ref)
    img2 = backproject(X, Y, S, full, err=err, comp=comp)
    ref_level = np.abs(img0).max()
    # peak of the pair after correction relative to the known track
    sel = (np.abs(X - 1.5) < 0.03) & (np.abs(Y) < 0.08)
    num("lossComp", -20 * np.log10(np.abs(img2[sel]).max() / np.abs(img0[sel]).max()), "{:.1f}")

    # Monte Carlo: peak loss against the rms track error
    sigmas = np.logspace(np.log10(0.05e-3), np.log10(20e-3), 15)
    trials = 16
    tgt = [(1.5, 0.0, 1.0)]
    gy = np.linspace(-0.03, 0.03, 21)
    gx = np.linspace(1.48, 1.52, 11)
    GY, GX = np.meshgrid(gy, gx)
    cases = [("bb", FC, DF, False), ("env", FC, DF, True), ("n20", 20e3, 4e3, False), ("n80", 80e3, 4e3, False)]
    base = {c[0]: np.abs(backproject(GX, GY, S, tgt, fc=c[1], df=c[2], envelope=c[3])).max() for c in cases}
    loss = {c[0]: np.zeros(len(sigmas)) for c in cases}
    for i, sg in enumerate(sigmas):
        acc = {c[0]: [] for c in cases}
        for _ in range(trials):
            e = np.zeros_like(S)
            e[:, 0] = smooth_error(len(S), sg)
            for (nm, fc, df, env) in cases:
                acc[nm].append(np.abs(backproject(GX, GY, S, tgt, fc=fc, df=df, envelope=env, err=e)).max() / base[nm])
        for nm in acc:
            loss[nm][i] = 20 * np.log10(np.mean(acc[nm]))
    num("lamEightMm", LAM_MIN / 8 * 1e3, "{:.2f}")
    # where the broadband coherent image has lost 3 dB
    s3 = np.interp(-3, loss["bb"][::-1], sigmas[::-1])
    num("bbThreeDbMm", s3 * 1e3, "{:.1f}")
    # wheel odometry over the track, with the error values of 14.2 (1 deg per sqrt(m), 2 % scale)
    odo_lat = D_SA * np.radians(1.0) * np.sqrt(D_SA)
    odo_scale = 0.02 * D_SA
    num("odoLatMm", odo_lat * 1e3)
    num("odoScaleMm", odo_scale * 1e3)
    num("odoFactor", odo_lat / (LAM_MIN / 8), "{:.0f}")
    # speed of sound: 0.1 degC over the round trip at 1.5 m
    dc = 331.3 * (np.sqrt(1 + 20.1 / 273.15) - np.sqrt(1 + 20.0 / 273.15))
    num("dcPerTenth", dc * 100, "{:.0f}")                       # cm/s for 0.1 degC
    num("pathTenthMm", 2 * 1.5 * dc / C * 1e3, "{:.2f}")
    dc1 = 331.3 * (np.sqrt(1 + 21 / 273.15) - np.sqrt(1 + 20 / 273.15))
    num("dcPerDeg", dc1, "{:.1f}")

    fig, axs = plt.subplots(1, 4, figsize=(8.4, 2.45), gridspec_kw=dict(wspace=0.5))
    axs = axs.ravel()
    titles = ["a) Track Known", f"b) Track Error of {sig * 1e3:.1f} mm", "c) Error Corrected"]
    for ax, img, t in zip(axs[:3], [img0, img1, img2], titles):
        im = show(ax, Y, X, img, ref=ref_level, vmin=-35)
        image_axes(ax, (-0.3, 0.3), (1.05, 1.65), t)
        ax.plot(ref[1], ref[0] - 0.04, "s", color="w", ms=4, mfc="none", mew=0.8)
        ax.set_box_aspect(1)
    axs[1].set_ylabel("")
    axs[2].set_ylabel("")
    ax = axs[3]
    ax.semilogx(sigmas * 1e3, loss["n20"], color=AMBER, lw=1.6, label="20 kHz")
    ax.semilogx(sigmas * 1e3, loss["bb"], color=MAGENTA, lw=2, label="20 to 80 kHz")
    ax.semilogx(sigmas * 1e3, loss["n80"], color=TEAL, lw=1.6, label="80 kHz")
    ax.semilogx(sigmas * 1e3, loss["env"], color=GREY, lw=1.6, ls="--", label="Envelope")
    ax.axvline(LAM_MIN / 8 * 1e3, color=INK, lw=1.2, ls=":", zorder=5)
    ax.text(LAM_MIN / 8 * 1e3 * 0.9, -5.0, r"$\lambda_{\min}/8$", ha="right", va="top", fontsize=8, rotation=90)
    ax.axvspan(odo_lat * 1e3, 20, color=GREY, alpha=0.15, lw=0)
    ax.text(12.5, -0.5, "odometry", ha="center", fontsize=8, rotation=90, va="top")
    ax.set_xlim(0.05, 20)
    ax.set_ylim(-24, 1)
    ax.set_xlabel(r"rms error (mm)")
    ax.set_ylabel("Peak level (dB)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=6, handlelength=1.2, borderpad=0.3, labelspacing=0.25)
    ax.set_title("d) Peak Level Against Track Error")
    ax.set_box_aspect(1)
    for a in axs[:3]:
        a.set_xticks([0.2, 0.0, -0.2])
    axs[0].set_yticks([1.2, 1.4, 1.6])
    fig.subplots_adjust(left=0.06, right=0.92, bottom=0.2, top=0.88)
    p3 = axs[3].get_position()
    axs[3].set_position([p3.x0 + 0.075, p3.y0, p3.width, p3.height])    # room for the colorbar of a) to c)
    fig.canvas.draw()
    pos = axs[2].get_position()
    cax = fig.add_axes([pos.x1 + 0.008, pos.y0, 0.01, pos.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Level (dB)")
    save_small(fig, FIG / "focus.pdf")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ figure 4
def fig_isar():
    R0 = 1.5
    # a small object on the turntable, in its own frame (x_o, y_o), m: an L-shaped bracket with a bolt
    obj = [(0.04, 0.05), (0.04, 0.0), (0.04, -0.05), (0.0, -0.05), (-0.04, -0.05), (-0.01, 0.03)]
    span = np.radians(30.0)
    dg = np.radians(0.05)
    g = np.arange(-span / 2, span / 2 + 1e-12, dg)
    num("isarSpan", np.degrees(span))
    num("isarR", R0 * 100)
    num("isarSteps", len(g))
    num("isarStepDeg", np.degrees(dg), "{:.2f}")
    res_cross = 0.886 * LAM_C / (2 * span)
    num("isarCrossMm", res_cross * 1e3)
    num("rangeResMm", C / (2 * DF) * 1e3, "{:.1f}")

    # turning the object by +g is the same as moving the sensor by -g on a circle around the table
    # object frame centred at the table: sensor at distance R0 along -x, rotated by -g
    sens = np.stack([-R0 * np.cos(g), R0 * np.sin(g)], 1)
    targets = [(x, y, 1.0) for (x, y) in obj]
    ys = np.linspace(-0.1, 0.1, 201)
    xs = np.linspace(-0.1, 0.1, 201)
    Y, X = np.meshgrid(ys, xs)
    img = backproject(X, Y, sens, targets)
    # echoes against turntable angle
    rr = np.linspace(-0.1, 0.1, 400)
    acc = np.zeros((len(rr), len(g)), complex)
    for (tx, ty, A) in targets:
        rt = np.hypot(tx - sens[:, 0], ty - sens[:, 1]) - R0
        acc += h(2 * (rr[:, None] - rt[None, :]) / C)
    E = np.abs(acc)
    yc = np.linspace(-0.05, 0.05, 1001)
    num("isarSimMm", width_3db(yc, backproject(np.zeros_like(yc), yc, sens, [(0.0, 0.0, 1.0)])) * 1e3)

    fig, axs = plt.subplots(1, 3, figsize=(10.6, 3.8), gridspec_kw=dict(wspace=0.45))
    ax = axs[0]
    scene_axes(ax, fs=9)
    triad_top(ax, 0, 0, L=0.25, lw=1.6)
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(0.22 * np.sin(th), R0 + 0.22 * np.cos(th), color=GREY, lw=1.2)
    for (x, y) in obj:
        ax.plot(y * 3, R0 + x * 3, "^", color=INK, ms=3.5)    # small: print_lines scales them
    ax.annotate("", xy=(0.26 * np.sin(2.2), R0 + 0.26 * np.cos(2.2)),
                xytext=(0.26 * np.sin(1.2), R0 + 0.26 * np.cos(1.2)),
                arrowprops=dict(arrowstyle="->", color=INK, lw=1.0, connectionstyle="arc3,rad=0.3"))
    ax.text(-0.3, R0 + 0.25, r"$\gamma_T$", fontsize=9)
    ax.text(0.0, R0 - 0.32, "turntable\n(object 3x enlarged)", ha="center", va="top", fontsize=7.5)
    ax.set_xlim(0.6, -0.6)
    ax.set_ylim(-0.25, 1.85)
    ax.set_title("a) Sensor and Turntable")
    ax.set_box_aspect(1)
    ax = axs[1]
    ax.pcolormesh(np.degrees(g), rr * 100, 20 * np.log10(E / E.max() + 1e-12), cmap=CMAP, vmin=-30, vmax=0,
                  shading="auto", rasterized=True)
    ax.set_xlabel(r"Turntable angle $\gamma_T$ ($^\circ$)")
    ax.set_ylabel("Range from the table center (cm)")
    ax.set_title("b) Echoes While Turning")
    ax.grid(False)
    ax.set_box_aspect(1)
    ax = axs[2]
    im = ax.pcolormesh(Y * 100, X * 100, db(img), cmap=CMAP, vmin=-30, vmax=0, shading="auto", rasterized=True)
    ax.set_aspect("equal")
    ax.invert_xaxis()
    ax.set_xlabel(r"$y_o$ (cm), left $\leftarrow$")
    ax.set_ylabel(r"$x_o$ (cm)")
    for (x, y) in obj:
        ax.plot(y * 100, x * 100 - 1.2, "^", color="w", ms=2.8, mfc="none", mew=0.6)
    ax.set_title("c) Image of the Object")
    ax.grid(False)
    ax.set_box_aspect(1)
    pos = axs[2].get_position()
    cax = fig.add_axes([pos.x1 + 0.01, pos.y0, 0.011, pos.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Level (dB)")
    print_lines(fig).savefig(FIG / "isar.pdf")
    plt.close(fig)


def bat_numbers():
    # distance flown between calls at an assumed 4 m/s (as in 5.1), in search flight (15 calls/s, within the 12 to
    # 21 of 5.1) and in the terminal buzz (170 calls/s, 5.1)
    num("batSpeed", 4)
    num("batSearchCm", 4.0 / 15 * 100)
    num("batBuzzMm", 4.0 / 170 * 1e3)


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    fig_idea()
    fig_sampling()
    fig_focus()
    fig_isar()
    bat_numbers()
    with open(FIG / "numbers.tex", "w", encoding="utf-8") as f:
        f.write("% written by code/make_figures.py, do not edit\n")
        for k, v in numbers.items():
            f.write("\\newcommand{\\%s}{%s}\n" % (k, v))
    for k, v in numbers.items():
        print(k, v)


if __name__ == "__main__":
    main()
