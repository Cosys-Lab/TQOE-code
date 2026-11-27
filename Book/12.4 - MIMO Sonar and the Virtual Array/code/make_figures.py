"""Figures and numbers for book note 8.4, "MIMO Sonar and the Virtual Array". Writes figures/*.pdf and
figures/numbers.tex.

Built up from simple to complex:
  1. message: 2 emitters and 4 microphones on a line (one frequency) act as a virtual line of 8 microphones,
  2. virtual: the virtual array is the convolution of the emitter and microphone positions, and its beam pattern is
     the product of the emitter and the microphone pattern (filled, overlapping and gapped designs),
  3. gain: what several emitters buy in SNR, orthogonal codes against the same call from every emitter (Monte Carlo
     with random binary codes of length 150, one frequency),
  4. codes: the price, cross-talk between codes over the eRTIS band (20 to 80 kHz, 2.5 ms): pseudo-random
     multisines, interleaved tone combs and randomly split tones, and the cross-talk against the time-bandwidth product,
  5. ertis: the real eRTIS microphone layout (data/mic_coordinates.mat) with the 9-emitter diamond of ST-STAB
     (Steckel 2015), the virtual array and its broadband PSF on a LAEAP disc,
  6. scene: a time-domain simulation of a scene in the horizontal plane, imaged by backprojection (exact geometry),
     with one emitter and with the emitter array, with and without noise, and the image floor against the number
     of emitters,
  7. velocity: a bank of Doppler-scaled matched filters, for one channel, the receive array and the virtual array
     (one realization, RMS error against SNR by Monte Carlo, and two reflectors separated only by the virtual array).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from scipy.optimize import brentq
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from laeap import R2, graticule, laeap_grid  # noqa: E402
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
C = 343.0
FS = 450e3
F_LO, F_HI = 20e3, 80e3                     # eRTIS band, fixed for new notes
T_CALL = 2.5e-3                             # eRTIS call duration
TONES = np.arange(int(np.ceil(F_LO * T_CALL)), int(np.floor(F_HI * T_CALL)) + 1) / T_CALL   # 1/T apart
INK = "#252D32"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
NUM = {}
FLOOR = -40.0


def num(name, value, fmt="{:.0f}"):
    NUM[name] = value if isinstance(value, str) else fmt.format(value)


def lam(f):
    return C / f


def db(p, floor=FLOOR):
    """Power (already |.|^2) to dB, clipped at floor."""
    return np.maximum(10 * np.log10(np.maximum(p, 1e-30)), floor)


def ula(n, d):
    """Centered line along y: p_y(i) = (i - (N+1)/2) d, i = 1..N."""
    return (np.arange(1, n + 1) - (n + 1) / 2) * d


def width3(x, p):
    """-3 dB width of the main lobe of the power p(x) around its global maximum (linear interpolation)."""
    p = p / p.max()
    k = int(np.argmax(p))
    lo = k
    while lo > 0 and p[lo] >= 0.5:
        lo -= 1
    hi = k
    while hi < len(p) - 1 and p[hi] >= 0.5:
        hi += 1
    left = x[lo] + (0.5 - p[lo]) / (p[lo + 1] - p[lo]) * (x[lo + 1] - x[lo])
    right = x[hi - 1] + (p[hi - 1] - 0.5) / (p[hi - 1] - p[hi]) * (x[hi] - x[hi - 1])
    return right - left


def psl(p):
    """Peak sidelobe level (dB) of a 1D power p: highest value outside the main lobe (between its first minima)."""
    p = p / p.max()
    k = int(np.argmax(p))
    lo = k
    while lo > 0 and p[lo - 1] < p[lo]:
        lo -= 1
    hi = k
    while hi < len(p) - 1 and p[hi + 1] < p[hi]:
        hi += 1
    side = np.concatenate([p[:lo], p[hi + 1:]])
    return 10 * np.log10(side.max()) if side.size else -np.inf


def legend_below(fig, handles, labels, ncol=4, y=0.0):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **LEG)


def tri(ax, x, y=0.0, filled=True, size=7):
    """True direction marker in neutral ink."""
    ax.plot([x], [y], marker="v", ms=size, color=INK, mfc=INK if filled else "white", mec=INK, ls="none",
            clip_on=False, zorder=5)


def line_pattern(pos, th_deg, f, th1_deg=0.0):
    """|B|^2 of a line (positions pos along y) with unit weights, for a source at th1, against the look direction."""
    du = np.sin(np.radians(th_deg)) - np.sin(np.radians(th1_deg))
    return np.abs(np.exp(2j * np.pi * f / C * np.outer(du, pos)).mean(1)) ** 2


# ------------------------------------------------------------------ geometry of the real sensor
def ertis_mics():
    """eRTIS microphone positions [32, 2] = (p_y, p_z) in m, centered (copied from Note 11 via 8.1)."""
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    return m - m.mean(0)


def ststab_emitters():
    """The 9 Polaroid emitters of the ST-STAB prototype (Steckel 2015), a diamond on a triangular lattice, [9, 2]
    = (p^e_y, p^e_z) in m, centered. Coordinates copied from the commented line `source_coords = [ 0 0 ; 0.035
    0.0175 ; ...]` in Work/Projects/2025 - MIMO Conamarray/Old/sim_SAS_emitter_forPaper.m."""
    e = np.array([[0, 0], [0.035, 0.0175], [0.035, -0.0175], [0.07, 0.035], [0.07, 0], [0.07, -0.035],
                  [0.105, 0.0175], [0.105, -0.0175], [0.14, 0]])
    return e - e.mean(0)


# ------------------------------------------------------------------ codes as sums of tones 1/T apart
def amps_pr(rng, idx=None):
    """Pseudo-random code: random-phase multisine on the tones idx (default all), unit RMS."""
    a = np.zeros(len(TONES), complex)
    idx = np.arange(len(TONES)) if idx is None else idx
    a[idx] = np.exp(2j * np.pi * rng.random(len(idx)))
    return a * np.sqrt(2 / np.sum(np.abs(a) ** 2))


def codes_comb(ne, rng):
    return np.array([amps_pr(rng, np.arange(n, len(TONES), ne)) for n in range(ne)])


def codes_split(ne, rng):
    owner = rng.permutation(np.arange(len(TONES)) % ne)
    return np.array([amps_pr(rng, np.flatnonzero(owner == n)) for n in range(ne)])


def taper(x, a=0.1):
    """Tukey window on the normalized time x in [0, 1), zero outside."""
    w = np.zeros_like(x)
    inside = (x >= 0) & (x < 1)
    w[inside] = 1.0
    r = inside & (x < a / 2)
    w[r] = 0.5 * (1 - np.cos(2 * np.pi * x[r] / a))
    r = inside & (x > 1 - a / 2)
    w[r] = 0.5 * (1 - np.cos(2 * np.pi * (1 - x[r]) / a))
    return w


def synth(amps, delays, t, eta=1.0, gains=None, T=T_CALL, freqs=TONES):
    """Waveforms s_b(eta (t - delay)) for P contributions: amps [P, K], delays [P] -> [Nt, P] (real)."""
    amps = np.atleast_2d(amps)
    delays = np.atleast_1d(delays)
    g = np.ones(len(delays)) if gains is None else np.asarray(gains)
    E = np.exp(2j * np.pi * eta * np.outer(t, freqs))
    Cm = (amps * g[:, None]) * np.exp(-2j * np.pi * eta * np.outer(delays, freqs))
    y = (E @ Cm.T).real
    return y * taper(eta * (t[:, None] - delays[None, :]) / T)


def template(amps, eta=1.0, T=T_CALL, freqs=TONES):
    """Sampled code s_b(eta t), 0 <= eta t < T, [L]."""
    t = np.arange(int(np.ceil(T * FS / eta)) + 1) / FS
    return synth(amps, [0.0], t, eta, T=T, freqs=freqs)[:, 0]


def mf_analytic(x, tmpl, nfft, nup=1):
    """Analytic matched-filter output y[k] = sum_m x[k + m] s[m] of x [..., Nt], upsampled by nup -> [..., nfft*nup]."""
    X = np.fft.fft(x, nfft, axis=-1)
    S = np.fft.fft(tmpl, nfft)
    Y = X * np.conj(S)
    Ya = np.zeros(Y.shape[:-1] + (nfft * nup,), complex)
    h = nfft // 2
    Ya[..., 1:h] = 2 * Y[..., 1:h]
    Ya[..., 0] = Y[..., 0]
    return np.fft.ifft(Ya, axis=-1) * nup


def env_db_norm(y, ref):
    return 20 * np.log10(np.maximum(np.abs(y), 1e-12) / ref)


# ------------------------------------------------------------------ 1. message
def fig_message():
    f = 40e3
    lm = lam(f)
    d = lm / 2
    n, ne = 4, 2
    pm = ula(n, d)
    pe = ula(ne, n * d)
    pv = (pe[:, None] + pm[None, :]).ravel()
    num("msgF", f / 1e3); num("msgN", n); num("msgNe", ne); num("msgNv", n * ne)
    num("msgD", d * 1e3, "{:.2f}"); num("msgDe", n * d * 1e3, "{:.1f}")

    th = np.linspace(-90, 90, 3601)
    p1 = line_pattern(pm, th, f)
    pmimo = line_pattern(pe, th, f) * line_pattern(pm, th, f)
    pfull = line_pattern(ula(n * ne, d), th, f)
    assert np.allclose(pmimo, pfull)
    num("msgWsingle", width3(th, p1), "{:.1f}"); num("msgWmimo", width3(th, pmimo), "{:.1f}")

    fig = plt.figure(figsize=(9.2, 3.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], hspace=0.9, wspace=0.28)
    a = fig.add_subplot(gs[0, 0])
    a.plot(pm * 1e3, np.zeros(n), "o", color=GREY, ms=5)        # small: print_lines scales them
    a.plot(pe * 1e3, np.ones(ne), "s", color=TEAL, ms=5.5)
    a.set_yticks([0, 1]); a.set_yticklabels(["microphones", "emitters"])
    a.set_ylim(-0.6, 1.6); a.set_xlim(22, -22)
    a.set_xlabel("Position $p_y$ (mm)")
    a.set_title("a) The Physical Array", loc="left", fontsize=11)
    b = fig.add_subplot(gs[1, 0])
    for k in range(ne):
        seg = pv[k * n:(k + 1) * n] * 1e3
        b.plot(seg, np.zeros(n), "o", color=MAGENTA, ms=5)
        b.annotate("", xy=(seg.min() - 0.3, -0.45), xytext=(seg.max() + 0.3, -0.45),
                   arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
        b.text(seg.mean(), -0.95, f"emitter {k + 1}", ha="center", va="top", fontsize=8)
    b.set_yticks([0]); b.set_yticklabels(["virtual"])
    b.set_ylim(-1.6, 0.6); b.set_xlim(22, -22)
    b.set_xlabel("Position $p_y + p^e_y$ (mm)")
    b.set_title("b) The Virtual Array", loc="left", fontsize=11)
    c = fig.add_subplot(gs[:, 1])
    c.plot(th, db(p1), color=GREY, lw=1.3)
    c.plot(th, db(pfull), color=TEAL, lw=2.6, alpha=0.55)
    c.plot(th, db(pmimo), color=MAGENTA, lw=1.3, ls="--")
    tri(c, 0.0, 0.0)
    c.set_xlim(-90, 90); c.set_xticks([-90, -60, -30, 0, 30, 60, 90]); c.set_ylim(-40, 2)
    c.set_xlabel(r"Look direction $\theta_0$ ($^\circ$)"); c.set_ylabel("Beamformer output (dB)")
    c.set_title("c) The Point-Spread Function", loc="left", fontsize=11)
    h = [Line2D([], [], color=GREY, lw=1.3), Line2D([], [], color=TEAL, lw=2.6, alpha=0.55),
         Line2D([], [], color=MAGENTA, lw=1.3, ls="--")]
    lab = [f"1 emitter, {n} microphones", f"1 emitter, {n * ne} microphones (a real line)",
           f"{ne} emitters with orthogonal codes, {n} microphones"]
    legend_below(fig, h, lab, ncol=3, y=-0.03)
    print_lines(fig).savefig(FIG / "message.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 2. the virtual array as a convolution
def fig_virtual():
    f = 40e3
    lm = lam(f)
    d = lm / 2
    n, ne = 4, 3
    pm = ula(n, d)
    designs = [(n, "a) Filled"), (1, "b) Overlapping"), (n + 2, "c) Gapped")]
    th = np.linspace(-90, 90, 3601)
    num("virN", n); num("virNe", ne); num("virGap", n + 2)
    fig, ax = plt.subplots(3, 3, figsize=(9.2, 6.0), gridspec_kw=dict(height_ratios=[0.55, 0.9, 1.45]))
    for col, (step, title) in enumerate(designs):
        pe = ula(ne, step * d)
        pv = (pe[:, None] + pm[None, :]).ravel()
        k = np.rint(pv / d * 2).astype(int)            # positions in half-spacings (exact for these designs)
        uk, cnt = np.unique(k, return_counts=True)
        a = ax[0, col]
        a.plot(pm / d, np.zeros(n), "o", color=GREY, ms=3.5)     # small: print_lines scales them
        a.plot(pe / d, np.ones(ne), "s", color=TEAL, ms=4.5)
        a.set_yticks([0, 1]); a.set_yticklabels(["mic.", "emit."] if col == 0 else ["", ""])
        a.set_ylim(-0.7, 1.7); a.set_xlim(10, -10); a.set_xticklabels([])
        a.set_title(title, loc="left", fontsize=11)
        b = ax[1, col]
        b.vlines(uk / 2, 0, cnt, color=MAGENTA, lw=1.6)
        b.plot(uk / 2, cnt, "o", color=MAGENTA, ms=3.5)
        b.set_xlim(10, -10); b.set_ylim(0, ne + 0.6); b.set_yticks(range(0, ne + 1))
        b.set_xlabel(r"Position (units of $d = \lambda/2$)")
        if col == 0:
            b.set_ylabel("Virtual elements")
        pb_e = line_pattern(pe, th, f)
        pb_r = line_pattern(pm, th, f)
        pv_pat = pb_e * pb_r
        e = ax[2, col]
        e.plot(th, db(pb_r), color=GREY, lw=1.1)
        e.plot(th, db(pb_e), color=TEAL, lw=1.1)
        e.plot(th, db(pv_pat), color=MAGENTA, lw=1.6)
        e.set_xlim(-90, 90); e.set_ylim(-40, 2); e.set_xticks([-90, -45, 0, 45, 90])
        e.set_xlabel(r"Look direction $\theta_0$ ($^\circ$)")
        if col == 0:
            e.set_ylabel("Beamformer output (dB)")
        tag = ["Fill", "Ovl", "Gap"][col]
        num(f"vir{tag}W", width3(th, pv_pat), "{:.1f}")
        num(f"vir{tag}Psl", psl(pv_pat), "{:.1f}")
        num(f"vir{tag}Ap", (pv.max() - pv.min()) / d, "{:.0f}")
        num(f"vir{tag}Npos", len(uk))
        if col == 2:
            # first grating lobe of the gapped design (direction of the highest lobe away from broadside)
            sl = np.where(np.abs(th) > 6, pv_pat, 0)
            num("virGapLobeDeg", abs(th[np.argmax(sl)]), "{:.0f}")
            num("virGapLobeDb", 10 * np.log10(sl.max()), "{:.1f}")
    fig.tight_layout(h_pad=1.6)   # room for the position labels above the beam patterns at print size
    h = [Line2D([], [], color=GREY, lw=1.1), Line2D([], [], color=TEAL, lw=1.1),
         Line2D([], [], color=MAGENTA, lw=1.6)]
    lab = [f"microphones alone, $|B|^2$ ({n})", f"emitters alone, $|B^e|^2$ ({ne})",
           f"virtual array, $|B^e \\cdot B|^2$ ({n * ne})"]
    legend_below(fig, h, lab, ncol=3, y=0.01)
    print_lines(fig).savefig(FIG / "virtual.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 3. what several emitters buy
def fig_gain(rng):
    f = 40e3
    lm = lam(f)
    d = lm / 2
    n, ne, L = 8, 4, 150
    pm = ula(n, d)
    pe_sparse = ula(ne, n * d)
    pe_compact = ula(ne, d)
    num("gN", n); num("gNe", ne); num("gL", L)
    num("gSingle", 10 * np.log10(n), "{:.1f}"); num("gMimo", 10 * np.log10(n * ne), "{:.1f}")
    num("gCohPeak", 10 * np.log10(n * ne ** 2), "{:.1f}"); num("gNeDb", 10 * np.log10(ne), "{:.1f}")
    num("gNeSqDb", 20 * np.log10(ne), "{:.1f}")

    th = np.linspace(0, 90, 901)
    u = np.sin(np.radians(th))

    def tx(pe):
        return np.abs(np.exp(2j * np.pi / lm * np.outer(u, pe)).sum(1)) ** 2

    t_comp, t_sparse = tx(pe_compact), tx(pe_sparse)
    num("gCompactW", 2 * width3(np.concatenate([-th[::-1], th[1:]]),
                                np.concatenate([t_comp[::-1], t_comp[1:]])) / 2, "{:.0f}")

    # Monte Carlo: random binary codes of length L, noise of unit power per sample, echo amplitude a
    th_mc = np.array([0, 10, 20, 30, 45, 60, 75])
    a_amp, trials = 0.3, 400
    codes = rng.choice([-1.0, 1.0], size=(ne, L))
    res = {k: [] for k in ("single", "compact", "sparse", "mimo")}
    for t1 in th_mc:
        u1 = np.sin(np.radians(t1))
        vm = np.exp(2j * np.pi / lm * pm * u1)
        out = {k: [] for k in res}
        for _ in range(trials):
            noise = (rng.standard_normal((n, L)) + 1j * rng.standard_normal((n, L))) / np.sqrt(2)
            # single emitter (at the center), code 0
            x = a_amp * np.outer(vm, codes[0]) + noise
            out["single"].append(np.vdot(vm, x @ codes[0] / L) / n)
            for key, pe in (("compact", pe_compact), ("sparse", pe_sparse)):
                g = np.exp(2j * np.pi / lm * pe * u1).sum()
                x = a_amp * g * np.outer(vm, codes[0]) + noise
                out[key].append(np.vdot(vm, x @ codes[0] / L) / n)
            ve = np.exp(2j * np.pi / lm * pe_sparse * u1)
            x = a_amp * np.outer(vm, ve @ codes) + noise
            y = x @ codes.T / L                                    # [n, ne], decoded channels
            out["mimo"].append(np.vdot(np.outer(vm, ve), y) / (n * ne))
        for k in res:
            y = np.array(out[k])
            snr_out = np.abs(y.mean()) ** 2 / y.var()
            snr_in = a_amp ** 2 * L                                # one emitter, one microphone, matched filter
            res[k].append(10 * np.log10(snr_out / snr_in))
    num("gMcMimo", np.mean(res["mimo"]), "{:.1f}"); num("gMcSingle", np.mean(res["single"]), "{:.1f}")

    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.4))
    a = ax[0]
    a.plot(th, db(t_sparse, -30), color=AMBER, lw=1.0)
    a.plot(th, db(t_comp, -30), color=TEAL, lw=1.4)
    a.plot(th, np.full_like(th, 10 * np.log10(ne)), color=MAGENTA, lw=1.8)
    a.plot(th, np.zeros_like(th), color=GREY, lw=1.3)
    a.set_xlim(0, 90); a.set_ylim(-30, 15)
    a.set_xlabel(r"Azimuth $\theta$ ($^\circ$)"); a.set_ylabel("Transmitted power (dB)")
    a.set_title("a) Transmitted Power", loc="left", fontsize=11)
    b = ax[1]
    for key, col, pat, lw in (("sparse", AMBER, t_sparse, 1.0), ("compact", TEAL, t_comp, 1.4)):
        b.plot(th, db(n * pat, -30), color=col, lw=lw)
        b.plot(th_mc, res[key], "o", color=col, ms=4.5, mfc="white")
    b.plot(th, np.full_like(th, 10 * np.log10(n * ne)), color=MAGENTA, lw=1.8)
    b.plot(th_mc, res["mimo"], "o", color=MAGENTA, ms=5, mfc="white")
    b.plot(th, np.full_like(th, 10 * np.log10(n)), color=GREY, lw=1.3)
    b.plot(th_mc, res["single"], "o", color=GREY, ms=4.5, mfc="white")
    b.set_xlim(0, 90); b.set_ylim(-10, 25)
    b.set_xlabel(r"Azimuth of the reflector $\theta_1$ ($^\circ$)"); b.set_ylabel("SNR gain (dB)")
    b.set_title("b) Signal-to-Noise Gain in the Image", loc="left", fontsize=11)
    fig.tight_layout()
    h = [Line2D([], [], color=MAGENTA, lw=1.8), Line2D([], [], color=TEAL, lw=1.4),
         Line2D([], [], color=AMBER, lw=1.0), Line2D([], [], color=GREY, lw=1.3),
         Line2D([], [], color=INK, marker="o", mfc="white", ls="none", ms=4.5)]
    lab = [f"{ne} emitters, orthogonal codes", f"{ne} emitters, same call, $\\lambda/2$ apart",
           f"{ne} emitters, same call, {n}$d$ apart", "1 emitter", "simulation"]
    legend_below(fig, h, lab, ncol=3, y=0.02)
    print_lines(fig).savefig(FIG / "gain.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 4. the price: cross-talk between codes
def corr_env(c1, c2, nfft=8192):
    """Envelope of the matched filter of code c1 applied to code c2 (both unit RMS), against the lag (s)."""
    s1, s2 = template(c1), template(c2)
    y = mf_analytic(s2, s1, nfft)
    y = np.fft.fftshift(y)
    lags = (np.arange(nfft) - nfft // 2) / FS
    return lags, np.abs(y)


def code_stats(codes):
    """Peak autocorrelation sidelobe (outside +-2/Delta f) and peak cross-talk (dB re. the autocorrelation peak)."""
    ne = len(codes)
    lags, a0 = corr_env(codes[0], codes[0])
    ref = a0.max()
    side, cross = [], []
    for k in range(ne):
        lags, a = corr_env(codes[k], codes[k])
        mask = np.abs(lags) > 2 / (F_HI - F_LO)
        side.append(20 * np.log10(a[mask].max() / a.max()))
        for m in range(ne):
            if m != k:
                _, x = corr_env(codes[k], codes[m])
                cross.append(20 * np.log10(x.max() / a.max()))
    return np.max(side), np.max(cross), np.median(cross), ref


def fig_codes(rng):
    ne = 9
    tb = T_CALL * (F_HI - F_LO)
    num("cNe", ne); num("cTB", tb); num("cTBdb", 10 * np.log10(tb), "{:.1f}"); num("cTones", len(TONES))
    num("cToneSpacing", 1 / T_CALL, "{:.0f}")
    fams = [("Pr", "a) Pseudo-Random Multisines", np.array([amps_pr(rng) for _ in range(ne)])),
            ("Comb", "b) Interleaved Tone Combs", codes_comb(ne, rng)),
            ("Split", "c) Randomly Split Tones", codes_split(ne, rng))]
    num("cCombPeriodCm", C * T_CALL / ne / 2 * 100, "{:.1f}")
    num("cCombSpacing", ne / T_CALL / 1e3, "{:.1f}")
    num("cSplitTones", len(TONES) / ne, "{:.0f}")
    fig, ax = plt.subplots(2, 2, figsize=(9.2, 5.6))
    for k, (tag, title, codes) in enumerate(fams):
        side, xmax, xmed, _ = code_stats(codes)
        num(f"c{tag}Side", side, "{:.0f}"); num(f"c{tag}Xmax", xmax, "{:.0f}"); num(f"c{tag}Xmed", xmed, "{:.0f}")
        lags, a = corr_env(codes[0], codes[0])
        _, x = corr_env(codes[0], codes[1])
        r = C * lags / 2 * 100
        e = ax.flat[k]
        e.plot(r, env_db_norm(a, a.max()), color=MAGENTA, lw=0.9)
        e.plot(r, env_db_norm(x, a.max()), color=GREY, lw=0.9)
        e.set_xlim(-45, 45); e.set_ylim(-50, 3)
        e.set_xlabel("Range offset $c\\tau/2$ (cm)"); e.set_ylabel("Matched filter (dB)")
        e.set_title(title, loc="left", fontsize=11)
    # d) peak cross-talk against the time-bandwidth product, pseudo-random multisines
    durs = np.array([0.5, 1.0, 2.5, 5.0, 10.0]) * 1e-3
    tbs, xs, ss = [], [], []
    for T in durs:
        freqs = np.arange(int(np.ceil(F_LO * T)), int(np.floor(F_HI * T)) + 1) / T
        vals, sides = [], []
        for _ in range(12):
            a1 = np.exp(2j * np.pi * rng.random(len(freqs)))
            a2 = np.exp(2j * np.pi * rng.random(len(freqs)))
            s1 = template(a1, T=T, freqs=freqs)
            s2 = template(a2, T=T, freqs=freqs)
            nfft = int(2 ** np.ceil(np.log2(4 * len(s1))))
            aa = np.abs(mf_analytic(s1, s1, nfft))
            xx = np.abs(mf_analytic(s2, s1, nfft))
            lag = np.fft.fftfreq(nfft, 1 / nfft) / FS
            vals.append(20 * np.log10(xx.max() / aa.max()))
            sides.append(20 * np.log10(aa[np.abs(lag) > 2 / (F_HI - F_LO)].max() / aa.max()))
        tbs.append(T * (F_HI - F_LO)); xs.append(vals); ss.append(sides)
    tbs = np.array(tbs)
    xs, ss = np.array(xs), np.array(ss)
    e = ax[1, 1]
    tbl = np.logspace(np.log10(20), np.log10(800), 50)
    e.plot(tbl, -10 * np.log10(tbl), color=INK, lw=0.8, ls="--")
    e.plot(tbs, np.median(xs, 1), "o-", color=GREY, ms=4.5, lw=1.2)
    e.plot(tbs, np.median(ss, 1), "s-", color=MAGENTA, ms=4.5, lw=1.2)
    e.axvline(tb, color=INK, lw=0.6, ls=":")
    e.text(tb * 1.08, -1.5, "eRTIS call", fontsize=8, va="top", ha="left", color=INK)
    e.set_xscale("log"); e.set_xlim(20, 800); e.set_ylim(-35, 0)
    from matplotlib.ticker import NullFormatter, FixedLocator, FixedFormatter
    e.xaxis.set_minor_formatter(NullFormatter())
    e.xaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500]))
    e.xaxis.set_major_formatter(FixedFormatter(["20", "50", "100", "200", "500"]))
    e.set_xlabel(r"Time-bandwidth product $T \cdot \Delta f$"); e.set_ylabel("Peak level (dB)")
    e.set_title("d) Peak Levels Against $T \\cdot \\Delta f$", loc="left", fontsize=11)
    k = int(np.argmin(np.abs(tbs - tb)))
    num("cPrXtb", np.median(xs[k]), "{:.0f}")
    num("cPrXlong", np.median(xs[-1]), "{:.0f}"); num("cTlong", durs[-1] * 1e3)
    # range sidelobes against the duration (Fable review, Part 4: they do not fall with T)
    num("cPrSideShort", np.median(ss[0]), "{:.0f}"); num("cPrSideLong", np.median(ss[-1]), "{:.0f}")
    num("cTBshort", tbs[0], "{:.0f}"); num("cTBlong", tbs[-1], "{:.0f}")
    fig.tight_layout(h_pad=1.4)
    h = [Line2D([], [], color=MAGENTA, lw=1.2, marker="s", ms=4.5),
         Line2D([], [], color=GREY, lw=1.2, marker="o", ms=4.5),
         Line2D([], [], color=INK, lw=0.8, ls="--")]
    lab = ["code 1 against its own echo (range sidelobes)", "code 1 against the echo of code 2 (cross-talk)",
           r"$1/(T \cdot \Delta f)$"]
    legend_below(fig, h, lab, ncol=3, y=0.01)
    print_lines(fig).savefig(FIG / "codes.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 5. the eRTIS with an emitter array
def fig_ertis():
    m = ertis_mics()
    e = ststab_emitters()
    v = (e[:, None, :] + m[None, :, :]).reshape(-1, 2)
    num("eN", len(m)); num("eNe", len(e)); num("eNv", len(v))
    num("eApMicY", np.ptp(m[:, 0]) * 1e3); num("eApMicZ", np.ptp(m[:, 1]) * 1e3)
    num("eApEmY", np.ptp(e[:, 0]) * 1e3); num("eApEmZ", np.ptp(e[:, 1]) * 1e3)
    num("eApVY", np.ptp(v[:, 0]) * 1e3); num("eApVZ", np.ptp(v[:, 1]) * 1e3)
    num("eEmSpacing", 35)

    freqs = np.arange(F_LO, F_HI + 1, 1e3)
    X, Y, u, inside = laeap_grid(241)
    uy, uz = u[..., 1][inside], u[..., 2][inside]

    def band_power(pos):
        out = np.zeros(uy.size)
        res = []
        for f in freqs:
            ph = 2 * np.pi * f / C * (np.outer(uy, pos[:, 0]) + np.outer(uz, pos[:, 1]))
            res.append(np.abs(np.exp(1j * ph).mean(1)) ** 2)
        return np.array(res)                                  # [F, pixels]

    Br = band_power(m)
    Be = band_power(e)
    single = Br.sum(0)
    mimo = (Br * Be).sum(0)
    single /= single.max()
    mimo /= mimo.max()

    # cuts in the horizontal plane and the vertical plane (fine grid)
    th = np.linspace(-90, 90, 3601)
    s = np.sin(np.radians(th))

    def cut(pos, axis):
        out = 0
        outs = []
        for f in freqs:
            outs.append(np.abs(np.exp(2j * np.pi * f / C * np.outer(s, pos[:, axis])).mean(1)) ** 2)
        return np.array(outs)

    cr, ce = cut(m, 0), cut(e, 0)
    c_single = cr.sum(0) / cr.sum(0).max()
    c_mimo = (cr * ce).sum(0) / (cr * ce).sum(0).max()
    c_tx = ce.sum(0) / ce.sum(0).max()
    num("eWaz", width3(th, c_single), "{:.1f}"); num("eWazV", width3(th, c_mimo), "{:.1f}")
    vr, ve = cut(m, 1), cut(e, 1)
    num("eWel", width3(th, vr.sum(0)), "{:.1f}"); num("eWelV", width3(th, (vr * ve).sum(0)), "{:.1f}")

    def hemi_psl(p):
        """Highest level outside the main lobe (pixels with off-axis angle above 1.5 times the -3 dB half width)."""
        zeta = np.degrees(np.arccos(np.clip(u[..., 0][inside], -1, 1)))
        hw = np.max(zeta[p >= 0.5])
        return 10 * np.log10(p[zeta > 2.5 * hw].max()), 10 * np.log10(np.mean(p[zeta > 2.5 * hw]))

    ps, ms_ = hemi_psl(single)
    pv, mv = hemi_psl(mimo)
    num("ePslS", ps, "{:.1f}"); num("ePslV", pv, "{:.1f}"); num("eMeanS", ms_, "{:.1f}"); num("eMeanV", mv, "{:.1f}")

    fig = plt.figure(figsize=(7.0, 4.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.9, 1], hspace=0.3, wspace=0.35)
    a = fig.add_subplot(gs[0, 0])
    a.plot(v[:, 0] * 1e3, v[:, 1] * 1e3, "o", color=MAGENTA, ms=1.3, alpha=0.35, mew=0)   # small: print_lines scales them
    a.plot(m[:, 0] * 1e3, m[:, 1] * 1e3, "o", color=INK, ms=2.8, mec="w", mew=0.4)
    a.plot(e[:, 0] * 1e3, e[:, 1] * 1e3, "s", color=TEAL, ms=5, mec="w", mew=0.6)
    a.set_aspect("equal"); a.set_xlim(115, -115); a.set_ylim(-95, 95)   # nearly as tall as the discs
    a.set_xlabel("$p_y$ (mm)"); a.set_ylabel("$p_z$ (mm)")
    a.set_title("a) Arrays", loc="left", fontsize=11)
    for k, (img, title) in enumerate(((single, "b) One Emitter"), (mimo, "c) Virtual Array"))):
        full = np.full(X.shape, np.nan)
        full[inside] = 10 * np.log10(img)
        e_ = fig.add_subplot(gs[0, 1 + k])
        im = e_.pcolormesh(X, Y, np.maximum(full, -30), cmap=CMAP, vmin=-30, vmax=0, shading="auto",
                           rasterized=True)
        graticule(e_, "w")
        e_.set_aspect("equal"); e_.set_xlim(-R2, R2); e_.set_ylim(-R2, R2); e_.axis("off")
        e_.set_title(title, loc="left", fontsize=11)
    e_.apply_aspect(); pe_ = e_.get_position()
    cax = fig.add_axes([pe_.x1 + 0.02, pe_.y0, 0.015, pe_.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("PSF (dB)", fontsize=9); cb.ax.tick_params(labelsize=8)
    d_ = fig.add_subplot(gs[1, :])
    d_.plot(th, db(c_tx, -40), color=TEAL, lw=0.9)
    d_.plot(th, db(c_single, -40), color=GREY, lw=1.3)
    d_.plot(th, db(c_mimo, -40), color=MAGENTA, lw=1.6)
    tri(d_, 0.0, 0.0)
    d_.set_xlim(-90, 90); d_.set_ylim(-40, 2); d_.set_xticks(np.arange(-90, 91, 15))
    d_.set_xlabel(r"Azimuth $\theta$ ($^\circ$), $\varphi = 0$"); d_.set_ylabel("PSF (dB)")
    d_.set_title("d) Horizontal Cut, Summed Over 20 to 80 kHz", loc="left", fontsize=11)
    h = [Line2D([], [], color=INK, marker="o", ls="none", ms=3), Line2D([], [], color=TEAL, marker="s", ls="none", ms=4),
         Line2D([], [], color=MAGENTA, marker=".", ls="none", ms=4),
         Line2D([], [], color=GREY, lw=1.3), Line2D([], [], color=TEAL, lw=0.9), Line2D([], [], color=MAGENTA, lw=1.6)]
    lab = [f"{len(m)} eRTIS microphones", f"{len(e)} emitters", f"{len(v)} virtual elements",
           "one emitter", "emitters alone", "virtual array"]
    legend_below(fig, h, lab, ncol=3, y=0.04)
    print_lines(fig).savefig(FIG / "ertis.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 6. a scene, imaged by backprojection
SCENE = [(30.0, 1.5, 0.0), (-20.0, 2.0, -6.0), (0.0, 2.6, -12.0), (-45.0, 3.2, -18.0), (55.0, 3.0, -20.0)]
EM_Z = -0.075                                    # emitter array below the microphones (m)


def scene_records(codes, epos, mpos, t, refl=SCENE):
    """Echo records per (emitter n, microphone i): [Ne, N, Nt], exact geometry, horizontal plane."""
    ne, n = len(epos), len(mpos)
    out = np.zeros((ne, n, len(t)))
    E3 = np.column_stack([np.zeros(ne), epos[:, 0], epos[:, 1]])
    M3 = np.column_stack([np.zeros(n), mpos[:, 0], mpos[:, 1]])
    for th, r, lev in refl:
        P = r * np.array([np.cos(np.radians(th)), np.sin(np.radians(th)), 0.0])
        de = np.linalg.norm(P - E3, axis=1)
        dm = np.linalg.norm(P - M3, axis=1)
        tau = (de[:, None] + dm[None, :]) / C                       # [ne, n]
        amps = np.repeat(codes, n, axis=0)
        y = synth(amps, tau.ravel(), t, gains=np.full(ne * n, 10 ** (lev / 20)))
        out += y.T.reshape(ne, n, -1)
    return out


def backproject(mf, fs_up, t0, epos, mpos, th, r):
    """Delay-and-sum by backprojection: mf [Ne, N, Nup] analytic, starting at time t0 -> image |.| [r, th]."""
    ne, n = len(epos), len(mpos)
    TH, RR = np.meshgrid(np.radians(th), r)
    P = np.stack([RR * np.cos(TH), RR * np.sin(TH), np.zeros_like(RR)], -1).reshape(-1, 3)
    E3 = np.column_stack([np.zeros(ne), epos[:, 0], epos[:, 1]])
    M3 = np.column_stack([np.zeros(n), mpos[:, 0], mpos[:, 1]])
    de = np.linalg.norm(P[:, None, :] - E3[None], axis=2)          # [pix, ne]
    dm = np.linalg.norm(P[:, None, :] - M3[None], axis=2)          # [pix, n]
    acc = np.zeros(len(P), complex)
    for k in range(ne):
        for i in range(n):
            idx = ((de[:, k] + dm[:, i]) / C - t0) * fs_up
            i0 = np.floor(idx).astype(int)
            fr = idx - i0
            y = mf[k, i]
            acc += y[i0] * (1 - fr) + y[i0 + 1] * fr
    return np.abs(acc / (ne * n)).reshape(RR.shape)


def image_scene(codes, epos, mpos, noise_std, rng, ideal=False, th=None, r=None, recs=None, t=None):
    nup = 4
    nfft = int(2 ** np.ceil(np.log2(len(t) + 2 * T_CALL * FS)))
    ne, n = len(epos), len(mpos)
    noise = noise_std * rng.standard_normal((n, len(t)))
    mf = np.zeros((ne, n, nfft * nup), np.complex64)
    tmpls = [template(c) for c in codes]
    mic = recs.sum(0) + noise                                        # what the microphones record
    for k in range(ne):
        x = (recs[k] + noise) if ideal else mic
        mf[k] = mf_analytic(x, tmpls[k], nfft, nup)
    return backproject(mf, FS * nup, t[0], epos, mpos, th, r)


def floor_level(img, th, r, refl=SCENE):
    """Mean power (dB re. the strongest peak) outside +-10 cm and +-12 deg around every reflector."""
    p = (img / img.max()) ** 2
    TH, RR = np.meshgrid(th, r)
    mask = np.ones_like(p, bool)
    for t1, r1, _ in refl:
        mask &= ~((np.abs(RR - r1) < 0.10) & (np.abs(TH - t1) < 12))
    return 10 * np.log10(p[mask].mean())


def fig_scene(rng):
    m = ertis_mics()
    e = ststab_emitters() + np.array([0.0, EM_Z])
    e1 = np.array([[0.0, EM_Z]])
    codes = np.array([amps_pr(rng) for _ in range(len(e))])
    t = np.arange(int(0.025 * FS)) / FS
    th = np.arange(-90, 90.01, 0.5)
    r = np.arange(0.6, 3.8, 0.01)
    noise_std = 10 ** (12 / 20)          # echo of the strongest reflector 12 dB below the noise (per sample, RMS)
    snr_in_band = 20 * np.log10(1 / noise_std) + 10 * np.log10(FS / 2 / (F_HI - F_LO))
    num("sSnrIn", snr_in_band, "{:.0f}")
    num("sEmZ", -EM_Z * 1e3, "{:.0f}")
    for k, (t1, r1, lev) in enumerate(SCENE):
        num(f"sTh{'ABCDE'[k]}", t1); num(f"sR{'ABCDE'[k]}", r1, "{:.1f}"); num(f"sL{'ABCDE'[k]}", abs(lev))
    recs1 = scene_records(codes[[4]], e1, m, t)
    recsV = scene_records(codes, e, m, t)
    seed = 7
    img_s = image_scene(codes[[4]], e1, m, noise_std, np.random.default_rng(seed), th=th, r=r, recs=recs1, t=t)
    img_v = image_scene(codes, e, m, noise_std, np.random.default_rng(seed), th=th, r=r, recs=recsV, t=t)
    img_x = image_scene(codes, e, m, 0.0, np.random.default_rng(seed), th=th, r=r, recs=recsV, t=t)
    num("sFloorS", floor_level(img_s, th, r), "{:.0f}"); num("sFloorV", floor_level(img_v, th, r), "{:.0f}")
    num("sFloorX", floor_level(img_x, th, r), "{:.0f}")

    # floor against the number of emitters (subsets of the diamond: center, center row, plus top/bottom, all)
    subsets = [[4], [0, 4, 8], [0, 3, 4, 5, 8], list(range(9))]
    fl = {k: [] for k in ("noisy", "xtalk", "ideal")}
    nes = []
    for sub in subsets:
        es, cs = e[sub], codes[sub]
        rr = scene_records(cs, es, m, t)
        nes.append(len(sub))
        fl["noisy"].append(floor_level(image_scene(cs, es, m, noise_std, np.random.default_rng(seed), th=th, r=r,
                                                   recs=rr, t=t), th, r))
        fl["xtalk"].append(floor_level(image_scene(cs, es, m, 0.0, np.random.default_rng(seed), th=th, r=r,
                                                   recs=rr, t=t), th, r))
        fl["ideal"].append(floor_level(image_scene(cs, es, m, 0.0, np.random.default_rng(seed), ideal=True, th=th,
                                                   r=r, recs=rr, t=t), th, r))
    num("sFloorIdealNine", fl["ideal"][-1], "{:.0f}"); num("sFloorXNine", fl["xtalk"][-1], "{:.0f}")
    num("sFloorXOne", fl["xtalk"][0], "{:.0f}"); num("sFloorNoisyOne", fl["noisy"][0], "{:.0f}")
    num("sFloorNoisyNine", fl["noisy"][-1], "{:.0f}")
    num("sFloorDrop", fl["noisy"][0] - fl["noisy"][-1], "{:.1f}")
    num("sNoiseOverX", fl["noisy"][-1] - fl["xtalk"][-1], "{:.0f}")

    fig = plt.figure(figsize=(9.2, 6.6))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.28)
    vmin = -40
    for k, (img, title) in enumerate(((img_s, "a) One Emitter, With Noise"),
                                      (img_v, f"b) {len(e)} Emitters, With Noise"),
                                      (img_x, f"c) {len(e)} Emitters, No Noise"))):
        a = fig.add_subplot(gs[k // 2, k % 2])
        im = a.pcolormesh(th, r, np.maximum(20 * np.log10(img / img.max()), vmin), cmap=CMAP, vmin=vmin, vmax=0,
                          shading="auto", rasterized=True)
        for t1, r1, _ in SCENE:
            a.plot(t1, r1, "o", ms=11, mfc="none", mec="w", mew=0.8)
        a.set_xlim(90, -90); a.set_xticks([90, 45, 0, -45, -90])
        a.set_xlabel(r"Azimuth $\theta$ ($^\circ$)"); a.set_ylabel("Range $r$ (m)")
        a.set_title(title, loc="left", fontsize=11)
        a.grid(False)
    cax = fig.add_axes([0.915, 0.565, 0.01, 0.3])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=8)
    cb.set_label("Energyscape (dB)", fontsize=8)
    d = fig.add_subplot(gs[1, 1])
    d.plot(nes, fl["noisy"], "o-", color=MAGENTA, lw=1.6, ms=5)
    d.plot(nes, fl["ideal"], "s-", color=TEAL, lw=1.2, ms=4.5)
    d.plot(nes, fl["xtalk"], "^-", color=AMBER, lw=1.2, ms=5)
    nn = np.linspace(1, 9, 50)
    d.plot(nn, fl["noisy"][0] - 10 * np.log10(nn), color=INK, lw=0.8, ls="--")
    d.set_xlabel("Number of emitters $N_e$"); d.set_ylabel("Image floor (dB)")
    d.set_xticks(nes); d.set_ylim(-55, -25)
    d.set_title("d) Floor of the Image", loc="left", fontsize=11)
    h = [Line2D([], [], color=MAGENTA, marker="o", lw=1.6, ms=5), Line2D([], [], color=TEAL, marker="s", lw=1.2, ms=4.5),
         Line2D([], [], color=AMBER, marker="^", lw=1.2, ms=5), Line2D([], [], color=INK, lw=0.8, ls="--"),
         Line2D([], [], color="w", marker="o", mfc="none", mec=INK, ls="none", ms=8)]
    lab = ["with noise", "no noise, perfectly separated codes (sidelobes only)", "no noise, with cross-talk",
           r"$-10\log_{10} N_e$", "true reflectors"]
    legend_below(fig, h, lab, ncol=3, y=0.035)
    fig.savefig(FIG / "scene.pdf")
    plt.close(fig)


def xtalk_range_floor():
    """What the cross-talk does to an image (Fable review, Part 4): one strong reflector straight ahead at 1.5 m, the
    eRTIS microphones and the nine emitters with pseudo-random multisines, no noise. The range profile of the image in
    the direction of the reflector, with the codes leaking into each other (as recorded) and with perfectly separated
    codes, and the leakage in one matched-filter channel before the beamformer. Mean power over 5 to 43 cm (the
    duration of the call) on either side of the echo, dB re. the peak."""
    rng = np.random.default_rng(3)
    m = ertis_mics()
    e = ststab_emitters() + np.array([0.0, EM_Z])
    ne = len(e)
    codes = np.array([amps_pr(rng) for _ in range(ne)])
    refl = [(0.0, 1.5, 0.0)]
    t = np.arange(int(0.016 * FS)) / FS
    r = np.arange(0.9, 2.1, 0.002)
    th = np.array([0.0])
    recs = scene_records(codes, e, m, t, refl=refl)
    win = lambda rr: (np.abs(rr - 1.5) > 0.05) & (np.abs(rr - 1.5) < C * T_CALL / 2)  # noqa: E731
    out = {}
    for tag, ideal in (("X", False), ("Ideal", True)):
        img = image_scene(codes, e, m, 0.0, np.random.default_rng(0), ideal=ideal, th=th, r=r, recs=recs, t=t)[:, 0]
        p = (img / img.max()) ** 2
        out[tag] = 10 * np.log10(p[win(r)].mean())
    # one channel: code 1 on microphone 1 (all codes recorded), before the beamformer, against the lag
    nfft = int(2 ** np.ceil(np.log2(len(t) + 2 * T_CALL * FS)))
    y = np.abs(mf_analytic(recs[:, 0].sum(0), template(codes[0]), nfft))[:len(t)]
    rr = C * t / 2
    k0 = int(np.argmax(y))
    p = (y / y[k0]) ** 2
    out["Chan"] = 10 * np.log10(p[win(rr - rr[k0] + 1.5)].mean())
    num("xFloorRangeX", out["X"], "{:.0f}"); num("xFloorRangeIdeal", out["Ideal"], "{:.0f}")
    num("xFloorChan", out["Chan"], "{:.0f}")
    num("xFloorChanPred", 10 * np.log10((ne - 1) / (T_CALL * (F_HI - F_LO))), "{:.0f}")
    num("xFloorExtentCm", C * T_CALL / 2 * 100, "{:.0f}")
    print("cross-talk floor in range:", out)


# ------------------------------------------------------------------ 7. velocity with the virtual array
VGRID = np.round(np.arange(-3.0, 3.0001, 0.1), 3)


def eta_of(v):
    return (C + v) / (C - v)


def analytic_template(amps, eta):
    s = template(amps, eta)
    S = np.fft.fft(s, 2 * len(s))
    S[len(S) // 2:] = 0
    S[1:len(S) // 2] *= 2
    return np.fft.ifft(S)[:len(s)]


def bank_templates(codes):
    """Analytic Doppler-scaled templates [Ne, V, L] (zero-padded to a common length)."""
    tm = [[analytic_template(c, eta_of(v)) for v in VGRID] for c in codes]
    L = max(len(x) for row in tm for x in row)
    out = np.zeros((len(codes), len(VGRID), L), complex)
    for a, row in enumerate(tm):
        for b, x in enumerate(row):
            out[a, b, :len(x)] = x
    return out


def bank_output(x, tm, k0, half=12):
    """|sum over codes of the bank outputs| at lags k0-half..k0+half: x [Nt] real, tm [Ne, V, L] -> [V, lags]."""
    L = tm.shape[2]
    lags = np.arange(k0 - half, k0 + half + 1)
    seg = np.stack([x[k:k + L] for k in lags])                     # [lags, L]
    y = np.einsum("nvl,kl->nvk", np.conj(tm), seg)                  # [Ne, V, lags]
    return np.abs(y.sum(0))


def v_estimate(bank):
    """Velocity at the peak of the bank, refined by a parabola over the velocity filters."""
    iv, _ = np.unravel_index(np.argmax(bank), bank.shape)
    col = bank[:, np.argmax(bank.max(0))]
    if 0 < iv < len(VGRID) - 1:
        y0, y1, y2 = col[iv - 1], col[iv], col[iv + 1]
        den = y0 - 2 * y1 + y2
        dv = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        return VGRID[iv] + np.clip(dv, -0.5, 0.5) * (VGRID[1] - VGRID[0])
    return VGRID[iv]


def fig_velocity(rng):
    m = ertis_mics()
    e = ststab_emitters()
    ne, n = len(e), len(m)
    codes = np.array([amps_pr(rng) for _ in range(ne)])
    tm1 = bank_templates(codes[:1])
    tmV = bank_templates(codes)
    num("vStep", VGRID[1] - VGRID[0], "{:.1f}"); num("vMax", VGRID[-1], "{:.0f}"); num("vCount", len(VGRID))
    num("vNfilt", ne * len(VGRID) * n)
    num("vRes", C / (2 * T_CALL * (F_LO + F_HI) / 2), "{:.2f}")   # carrier sets it (4.3)
    tau0 = 3e-3
    t = np.arange(int((tau0 + 2 * T_CALL) * FS)) / FS
    k0 = int(round(tau0 * FS))
    band_frac = (F_HI - F_LO) / (FS / 2)

    def trial(v, snr_db, cfg, rr):
        """cfg: (number of codes, number of microphones). Noise after receive beamforming: sigma / sqrt(N)."""
        nc, nm = cfg
        sig = synth(codes[:nc], np.full(nc, tau0), t, eta=eta_of(v)).sum(1)
        sigma = np.sqrt(band_frac) * 10 ** (-snr_db / 20)            # per-sample noise for an in-band SNR
        x = sig + sigma / np.sqrt(nm) * rr.standard_normal(len(t))
        return bank_output(x, tm1 if nc == 1 else tmV, k0)

    cfgs = [((1, 1), GREY, "1 emitter, 1 microphone"), ((1, n), TEAL, f"1 emitter, {n} microphones"),
            ((ne, n), MAGENTA, f"{ne} emitters, {n} microphones")]
    # a) one realization
    v_true, snr_a = 0.7, -28.0
    num("vTrue", v_true, "{:.1f}"); num("vSnrA", -snr_a)
    banks = []
    for cfg, col, lab in cfgs:
        b = trial(v_true, snr_a, cfg, np.random.default_rng(3))
        banks.append(b)
    # b) Monte Carlo
    snrs = np.arange(-53, -4, 4.0)
    trials = 60
    rms = []
    for cfg, col, lab in cfgs:
        rr = np.random.default_rng(11)
        row = []
        for s in snrs:
            err = []
            for _ in range(trials):
                v = rr.uniform(-2.5, 2.5)
                err.append(v_estimate(trial(v, s, cfg, rr)) - v)
            row.append(np.sqrt(np.mean(np.square(err))))
        rms.append(row)
    rms = np.array(rms)

    def snr_at(row, level=0.1):
        k = np.flatnonzero(row < level)
        return snrs[k[0]] if k.size else np.nan

    num("vErrLevel", 0.1, "{:.1f}")
    num("vSnrOne", -snr_at(rms[0])); num("vSnrRx", -snr_at(rms[1])); num("vSnrV", -snr_at(rms[2]))
    num("vStepRx", snr_at(rms[0]) - snr_at(rms[1])); num("vStepV", snr_at(rms[1]) - snr_at(rms[2]))
    num("vSnrGrid", snrs[1] - snrs[0])
    num("vGainRx", 10 * np.log10(n), "{:.0f}"); num("vGainV", 10 * np.log10(n * ne), "{:.0f}")
    num("vTrials", trials)

    # c), d) two reflectors at the same range, separated in direction only by the virtual array
    refl = [(1.5, 0.4), (-1.5, -0.4)]                                  # (azimuth deg, radial velocity m/s)
    num("vThA", refl[0][0], "{:.1f}"); num("vVA", refl[0][1], "{:.1f}"); num("vVB", refl[1][1], "{:.1f}")
    t2 = np.arange(int((tau0 + 2 * T_CALL) * FS)) / FS
    nfft = 4096
    fbin = np.fft.fftfreq(nfft, 1 / FS)
    band = np.flatnonzero((fbin > 15e3) & (fbin < 85e3))
    fb = fbin[band]
    th = np.arange(-12, 12.01, 0.25)
    s = np.sin(np.radians(th))

    def records(cs, ep):
        X = np.zeros((n, len(t2)))
        for az, v in refl:
            u1 = np.sin(np.radians(az))
            tau = tau0 - (ep[:, 0][:, None] + m[:, 0][None, :]) * u1 / C     # [ne, n]
            amps = np.repeat(cs, n, axis=0)
            X += synth(amps, tau.ravel(), t2, eta=eta_of(v)).T.reshape(len(ep), n, -1).sum(0)
        return X

    def vmap(cs, ep):
        X = np.fft.fft(records(cs, ep), nfft, axis=1)[:, band]               # [n, F]
        R = np.einsum("if,tif->tf", X, np.exp(-2j * np.pi * fb[None, None, :] * (s[:, None, None] *
                                                                            m[None, :, 0, None]) / C))
        Et = np.exp(-2j * np.pi * fb[None, None, :] * s[:, None, None] * ep[None, :, 0, None] / C)  # [th, ne, F]
        out = np.zeros((len(VGRID), len(th)))
        lag_win = np.arange(k0 - 25, k0 + 26)
        kk = np.arange(nfft)
        for iv, v in enumerate(VGRID):
            S = np.array([np.fft.fft(template(c, eta_of(v)), nfft)[band] for c in cs])   # [ne, F]
            Z = R * np.einsum("nf,tnf->tf", np.conj(S), Et)                             # [th, F]
            # analytic output at the lags of the window: inverse DFT over the positive band only
            ph = np.exp(2j * np.pi * np.outer(fb, lag_win) / FS)                     # [F, lags]
            out[iv] = np.abs(Z @ ph).max(1)
        return out / out.max()

    map1 = vmap(codes[:1], np.zeros((1, 2)))
    mapV = vmap(codes, e)

    def peaks(mp):
        res = []
        for side in (th > 0, th < 0):
            sub = np.where(side[None, :], mp, 0)
            iv, it = np.unravel_index(np.argmax(sub), sub.shape)
            res.append((th[it], VGRID[iv]))
        return res

    p1, pV = peaks(map1), peaks(mapV)
    num("vSingleThA", p1[0][0], "{:.1f}"); num("vSingleVA", p1[0][1], "{:.1f}")
    num("vSingleThB", p1[1][0], "{:.1f}"); num("vSingleVB", p1[1][1], "{:.1f}")
    num("vMimoThA", pV[0][0], "{:.1f}"); num("vMimoVA", pV[0][1], "{:.1f}")
    num("vMimoThB", pV[1][0], "{:.1f}"); num("vMimoVB", pV[1][1], "{:.1f}")
    # dip between the two reflectors along azimuth at their velocity row (how well they are separated)
    def dip(mp):
        prof = mp.max(0)
        mid = prof[np.argmin(np.abs(th))]
        return 20 * np.log10(mid / prof.max())

    num("vDipSingle", dip(map1), "{:.1f}"); num("vDipMimo", dip(mapV), "{:.1f}")

    fig = plt.figure(figsize=(9.2, 3.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1], wspace=0.38)
    fig.subplots_adjust(left=0.08, right=0.9, bottom=0.27, top=0.91)
    b = fig.add_subplot(gs[0, 0])
    for row, (cfg, col, lab) in zip(rms, cfgs):
        b.semilogy(snrs, row, "o-", color=col, ms=4, lw=1.6 if col == MAGENTA else 1.2, label=lab)
    b.axhline(0.1, color=INK, lw=0.6, ls=":")
    b.set_xlabel("SNR of one echo (dB)"); b.set_ylabel("Rms velocity error (m/s)")
    b.set_ylim(0.002, 5)
    b.set_title("a) Velocity Error", loc="left", fontsize=11)
    for k, (mp, title) in enumerate(((map1, "b) One Emitter"), (mapV, f"c) {ne} Emitters"))):
        c = fig.add_subplot(gs[0, 1 + k])
        im = c.pcolormesh(th, VGRID, 20 * np.log10(np.maximum(mp, 1e-3)), cmap=CMAP, vmin=-20, vmax=0, shading="auto",
                     rasterized=True)
        for az, v in refl:
            c.plot(az, v, "o", ms=10, mfc="none", mec="w", mew=0.9)
        c.set_xlim(-12, 12); c.set_ylim(-2, 2)
        c.set_xlabel(r"Azimuth $\theta$ ($^\circ$)"); c.set_ylabel("Radial velocity $v$ (m/s)")
        c.set_title(title, loc="left", fontsize=11)
        c.grid(False)
        if k == 1:
            c.set_ylabel("")
    pos = c.get_position()
    cb = fig.colorbar(im, cax=fig.add_axes([pos.x1 + 0.012, pos.y0, 0.012, pos.height]))
    legend_below(fig, [Line2D([], [], color=col, lw=1.4, marker="o", ms=4) for _, col, _ in cfgs],
                 [lab for _, _, lab in cfgs], ncol=3, y=0.105)
    cb.set_label("Image (dB)")
    print_lines(fig).savefig(FIG / "velocity.pdf")
    plt.close(fig)



# ------------------------------------------------------------------ what the emitter gain buys in range
def rtis_abs(f, temperature_c=20.0, humidity_pct=50.0, pressure_kpa=101.325):
    """ISO 9613-1 absorption of air A_air(f) in dB/m (copied from book note 8.3, which copied it from 3.3)."""
    f = np.asarray(f, float)
    T, T0, T01 = temperature_c + 273.15, 293.15, 273.16
    pa = pressure_kpa / 101.325
    h = humidity_pct * 10 ** (-6.8346 * (T01 / T) ** 1.261 + 4.6151) / pa
    fro = pa * (24 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    frn = pa * (T / T0) ** -0.5 * (9 + 280 * h * np.exp(-4.170 * ((T / T0) ** (-1 / 3) - 1)))
    return 8.686 * f ** 2 * (1.84e-11 / pa * (T / T0) ** 0.5 + (T / T0) ** -2.5 * (
        0.01275 * np.exp(-2239.1 / T) / (fro + f ** 2 / fro) + 0.1068 * np.exp(-3352.0 / T) / (frn + f ** 2 / frn)))


def range_numbers(ne=9, r1=4.0):
    """Range r2 at which a small reflector, just detected at r1 with one emitter, is detected with ne emitters
    (extra gain 10 log10 ne): two-way spreading 40 log r and absorption 2 A_air(f) r."""
    dg = 10 * np.log10(ne)
    num("rNe", ne); num("rDg", dg, "{:.1f}"); num("rOne", r1)
    num("rSpread", r1 * 10 ** (dg / 40), "{:.1f}")
    for f, tag in ((20e3, "Twenty"), (40e3, "Forty"), (80e3, "Eighty")):
        A = float(rtis_abs(f))
        r2 = brentq(lambda r: 40 * np.log10(r / r1) + 2 * A * (r - r1) - dg, r1, 100 * r1)
        num(f"rAbs{tag}", r2, "{:.1f}"); num(f"aAir{tag}", A, "{:.1f}")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    rng = np.random.default_rng(2026)
    range_numbers()
    fig_message()
    fig_virtual()
    fig_gain(np.random.default_rng(1))
    fig_codes(np.random.default_rng(2))
    fig_ertis()
    fig_velocity(np.random.default_rng(5))
    xtalk_range_floor()
    with open(FIG / "numbers.tex", "w") as fh:
        for k, v in sorted(NUM.items()):
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


if __name__ == "__main__":
    main()
