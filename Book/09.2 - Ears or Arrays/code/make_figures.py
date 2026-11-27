"""Figures and numbers for book chapter 9.2, "Ears or Arrays?". Writes figures/*.pdf, figures/*.png, numbers.tex.

Two ways to give a sonar the spatial filter of a bat: a pair of plastic ears (9.1), or an array whose beamformer
implements the bat's HRTF. Built up from simple to complex (tqoe-book skill, section 1):
  1. the whole message (message.pdf): the receiver of the 2012 sonar head of the lab (photo), the left ear of the bat
     at four frequencies and the same ear copied by an 8 x 8 array,
  2. one frequency, one line: a ULA copies the horizontal cut of the ear (numbers only, the figure was removed in
     review round v2),
  3. the hemisphere and the band 20 to 80 kHz: two planar arrays and the eRTIS copy both ears (synth.pdf),
  4. the measured copy of the 2012 paper, recolored with the book's color map (arraymeas_color.png).
The information simulation of round v1 (ideal observer, posterior.pdf, cost table) was removed in review round v2.

Ears: the complex HRTF of Phyllostomus discolor (BEM on the micro-CT mesh, Bat ERTF Meshes dataset, Zenodo
10.5281/zenodo.23729269), both ears on the frontal hemisphere, 2.5 deg grid, 20 to 80 kHz in 4 kHz steps, extracted by
code/extract_ertf.py into data/pdisc_hrtf.npz. Referenced to a free-field monopole, so that |H| = 1 is the pressure an
omnidirectional microphone at the center of the head would receive.

Synthesis: the pattern of beam weights w at frequency f is b(psi) = w^H v(psi, f). We fit |b| to |H| over the frontal
hemisphere (weights cos(varphi), the area of a grid cell) with Tikhonov regularization, letting the phase of b free
(magnitude least squares, alternating projections, 60 iterations).

Notation as in the skill: direction psi = (theta, varphi), azimuth positive to the left, elevation positive up, unit
vector u(psi), N microphones at (0, p_y(i), p_z(i)), steering vector v(psi). Arrays in the code are flattened [az, el].
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from laeap import disk, from_azel, laeap_xy  # noqa: E402
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, available  # noqa: E402
from frames import layout_axes  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)
C = 343.0
EPS = 1e-2                     # Tikhonov regularization, relative to the mean diagonal of the Gram matrix
PITCH, PITCH2, NURA = 3e-3, 4e-3, 8
F_MSG = 60e3                   # frequency of the message figure
F_ULA = 40e3                   # frequency of the ULA section
PSI1 = (20.0, -10.0)           # the echo of the running example (theta, varphi), deg
F_MSGS = (32e3, 48e3, 64e3, 80e3)   # frequencies of the message figure

# ------------------------------------------------------------------------------------------------- data
D = np.load(HERE / "data" / "pdisc_hrtf.npz")
AZ, EL, FB = D["az"], D["el"], D["f"]
NA, NE, NF = len(AZ), len(EL), len(FB)
AZG, ELG = np.meshgrid(AZ, EL, indexing="ij")


def unit(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.stack(np.broadcast_arrays(np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)), -1)


U = unit(AZG, ELG).reshape(-1, 3)                               # [M, 3]
M = len(U)
WA = np.cos(np.radians(ELG)).ravel()
WA = WA / WA.sum()                                              # area weights = prior uniform on the sphere
LOGP = np.log(WA)
H0 = float(-np.sum(WA * np.log2(WA)))                           # prior entropy (bits)
HL = D["left"].transpose(1, 0, 2).reshape(M, NF)                # [M, F]
HR = D["right"].transpose(1, 0, 2).reshape(M, NF)
EAR_L, EAR_R = D["ear_left"], D["ear_right"]


def fidx(f):
    return int(np.argmin(abs(FB - f)))


def flat(az, el):
    return int(np.argmin(abs(AZ - az))) * NE + int(np.argmin(abs(EL - el)))


def db(x):
    return 20 * np.log10(np.maximum(abs(x), 1e-12))


def ura(n, pitch):
    g = (np.arange(n) - (n - 1) / 2) * pitch
    Y, Z = np.meshgrid(g, g)
    return np.column_stack([np.zeros(n * n), Y.ravel(), Z.ravel()])


def ertis():
    m = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    m = m - m.mean(0)
    return np.column_stack([np.zeros(len(m)), m])


def steer(pos, f, u=U):
    """Steering vectors [M, N] at frequency f, v_i = exp(j 2 pi / lambda (u . p_i))."""
    return np.exp(1j * 2 * np.pi * f / C * (u @ pos.T))


# ------------------------------------------------------------------------------------------------- synthesis
def magfit(V, h, wt, eps=EPS, it=60):
    """Weights w [N] with |w^H v(psi)| ~ |h(psi)|, V [M, N], weighted LS with Tikhonov eps, free phase."""
    Vw = V.T * wt                                                # [N, M]
    A = Vw @ V.conj()
    A = A + eps * np.trace(A).real / V.shape[1] * np.eye(V.shape[1])
    Ai = np.linalg.inv(A)
    t = abs(h).astype(complex)
    for _ in range(it):
        w = Ai @ (Vw @ t.conj())                                # minimizes sum wt |v^H w - t^*|^2
        b = V @ w.conj()                                        # b = w^H v
        t = abs(h) * np.exp(1j * np.angle(b))
    return w, b


def fit_err(b, h, wt, floor=-20):
    """Weighted rms error in dB where the target is within `floor` dB of its maximum."""
    ok = db(h) > db(h).max() + floor
    return float(np.sqrt(np.sum(wt[ok] * (db(b[ok]) - db(h[ok])) ** 2) / wt[ok].sum()))


def noise_gain(w):
    """SNR of the synthesized ear relative to the plastic ear with the same pattern and microphone, 1/||w||^2, dB."""
    return float(-10 * np.log10(np.sum(abs(w) ** 2)))


def synth_ears(pos):
    """Both ears synthesized by an array in all bands: weights [F, N, 2], patterns [F, M, 2], errors, gains."""
    W = np.zeros((NF, len(pos), 2), complex)
    B = np.zeros((NF, M, 2), complex)
    err, gain = np.zeros((NF, 2)), np.zeros((NF, 2))
    for k, f in enumerate(FB):
        V = steer(pos, f)
        for e, H in enumerate((HL, HR)):
            w, b = magfit(V, H[:, k], WA)
            W[k, :, e], B[k, :, e] = w, b
            err[k, e], gain[k, e] = fit_err(b, H[:, k], WA), noise_gain(w)
    return W, B, err, gain


# ------------------------------------------------------------------------------------------------- drawing
def map_disk(ax, Mdb, title, vmin=-30, vmax=0):
    X, Y, img = from_azel(Mdb.reshape(NA, NE), AZ, EL, n=301)
    im = disk(ax, X, Y, img, vmin, vmax, CMAP)
    ax.set_title(title, fontsize=9, loc="left")
    return im


def colorbar(fig, im, host, label="dB"):
    host.axis("off")
    cax = host.inset_axes([0, 0.18, 1, 0.64])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.set_title(label, fontsize=8)
    cb.ax.tick_params(labelsize=7)


def style(ax, xl, yl, title):
    ax.set_xlabel(xl, fontsize=8)
    ax.set_ylabel(yl, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=9, loc="left")


# ------------------------------------------------------------------------------------------------- figures
PHOTO = HERE.parent / "photos" / "library" / "emfi_sonarhead.jpg"


def fig_message(num, ura_W, ura_B):
    """Photo of the 2012 sonar head, the left ear at four frequencies and its copy by the 8 x 8 array."""
    fig = plt.figure(figsize=(7.2, 3.15))
    gs = fig.add_gridspec(2, 6, width_ratios=[1.9, 1, 1, 1, 1, 0.06], wspace=0.1, hspace=0.28)
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(plt.imread(PHOTO))
    ax.set_axis_off()
    ax.set_title("a) Biomimetic Sonar Head", fontsize=9, loc="left")
    letters = iter("bcdefghi")
    for r, (lab, src) in enumerate((("Ear", None), ("Copy", ura_B))):
        for c, f in enumerate(F_MSGS):
            k = fidx(f)
            ref = db(HL[:, k]).max()
            pat = db(HL[:, k]) if src is None else db(src[k, :, 0])
            ax = fig.add_subplot(gs[r, c + 1])
            im = map_disk(ax, pat - ref, f"{next(letters)}) {lab}, {f / 1e3:.0f} kHz")
    host = fig.add_subplot(gs[:, 5])
    host.axis("off")
    # the color bar from the top of the upper discs to the bottom of the lower ones (figure pass 2026-11-24)
    top, bot = fig.axes[4], ax
    for a in (top, bot):
        a.apply_aspect()
    pt, pb, ph = top.get_position(), bot.get_position(), host.get_position()
    host.set_position([ph.x0, pb.y0 + 0.019 * pb.height, ph.width, pt.y1 - pb.y0 - 0.038 * pb.height])
    cax = host.inset_axes([0, 0, 1, 1])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.set_title("dB", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(FIG / "message.pdf")
    plt.close(fig)
    ks = [fidx(f) for f in F_MSGS]
    for f, k in zip(F_MSGS, ks):
        num[f"msgErr{'ABCD'[ks.index(k)]}"] = fit_err(ura_B[k, :, 0], HL[:, k], WA)
    num["msgFa"], num["msgFb"], num["msgFc"], num["msgFd"] = [f / 1e3 for f in F_MSGS]


def ula_numbers(num):
    """One frequency, horizontal plane: a ULA along y fits the horizontal cut of the left ear (numbers only)."""
    lam = C / F_ULA
    d = lam / 2
    k = fidx(F_ULA)
    j0 = int(np.argmin(abs(EL)))
    h = D["left"][j0, :, k]                                     # [az]
    u = unit(AZ, np.zeros_like(AZ))
    wt = np.cos(np.radians(AZ))
    wt = wt / wt.sum()                                          # uniform in u_y = sin(theta)
    ns = np.arange(2, 15)
    e_, g_, gd = [], [], []
    for n in ns:
        pos = np.column_stack([np.zeros(n), (np.arange(n) - (n - 1) / 2) * d, np.zeros(n)])
        V = steer(pos, F_ULA, u)
        w, b = magfit(V, h, wt)
        e_.append(fit_err(b, h, wt)); g_.append(noise_gain(w))
        gd.append(noise_gain(V[int(np.argmin(abs(AZ - 30)))] / n))     # delay-and-sum toward 30 deg
        if n in (2, 4, 8):
            num[{8: "ulaErrEight", 4: "ulaErrFour", 2: "ulaErrTwo"}[n]] = e_[-1]
            num[{8: "ulaGainEight", 4: "ulaGainFour", 2: "ulaGainTwo"}[n]] = g_[-1]
    e_, g_ = np.array(e_), np.array(g_)
    # Parseval at d = lambda/2: ||w||^2 = 1/2 int |b(u_y)|^2 du_y, u_y = sin(theta)
    uy = np.sin(np.radians(AZ))
    pred = -10 * np.log10(0.5 * np.trapz(abs(h) ** 2, uy))
    num["ulaPred"] = pred
    num["ulaLoss"] = -g_[-1]
    num["ulaApGood"] = 4 * d * 1e3
    num["ulaGainCopy"] = g_[-1]
    num["ulaGainCopyMin"] = g_.min()
    num["ulaGainCopyMax"] = g_.max()
    num["ulaGainDasEight"] = gd[int(np.argmin(abs(ns - 8)))]
    num["ulaErrMin"] = e_[2:].min()
    num["ulaErrMax"] = e_[2:].max()
    num["ulaF"] = F_ULA / 1e3
    num["ulaD"] = d * 1e3
    num["ulaLam"] = lam * 1e3
    num["ulaApEight"] = 8 * d * 1e3


def fig_synth(num, arrays):
    """Layouts, fit error and noise gain against frequency, and the spectrum at one direction."""
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 2, wspace=0.32, hspace=0.72)
    ax = fig.add_subplot(gs[0, 0])
    pe = ertis()
    pu = arrays[0][1]
    ax.plot(pe[:, 1] * 1e3, pe[:, 2] * 1e3, "o", color=GREY, ms=3.5, label="eRTIS")
    ax.plot(arrays[1][1][:, 1] * 1e3, arrays[1][1][:, 2] * 1e3, "s", color=TEAL, ms=3.2, mfc="none", mew=0.8,
            label=f"$8 \\times 8$, {PITCH2 * 1e3:.0f} mm")
    ax.plot(pu[:, 1] * 1e3, pu[:, 2] * 1e3, "o", color=MAGENTA, ms=2.4, label=f"$8 \\times 8$, {PITCH * 1e3:.0f} mm")
    ec = (EAR_L + EAR_R) / 2
    for e in (EAR_L, EAR_R):
        ax.plot((e[1] - ec[1]) * 1e3, (e[2] - ec[2]) * 1e3, "^", color=INK, ms=6, mfc="none", mew=1.0)
    ax.plot([], [], "^", color=INK, ms=6, mfc="none", label="Bat's ear canals")
    ax.set_aspect("equal")
    ax.set_xlim(40, -40); ax.set_ylim(-25, 25)
    style(ax, "", "", "a) Layouts, Seen From Behind")
    layout_axes(ax, fs=8)                                       # the book's layout labels (common/frames.py)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, **LEG)
    fk = FB / 1e3
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 0])
    for lab, pos, (W, B, err, gain), c in arrays:
        ax1.plot(fk, err.mean(1), "o-", color=c, ms=3, lw=1.2, label=lab)
        ax2.plot(fk, gain.mean(1), "o-", color=c, ms=3, lw=1.2, label=lab)
    style(ax1, "Frequency $f$ (kHz)", "Fit error (dB rms)", "b) Fit Error Against Frequency")
    style(ax2, "Frequency $f$ (kHz)", r"Noise gain $G_{\mathrm{w}}$ (dB)", "c) Noise Gain Against Frequency")
    ax1.set_ylim(bottom=0)
    ax2.axhline(0, color=INK, lw=0.8, ls="--")
    for a in (ax1, ax2):
        a.set_xlim(18, 82)
    # the legends of b and c inside their panels, where the curves leave room (figure pass 2026-11-24)
    ax1.set_ylim(0, 10.5)
    ax1.legend(loc="upper left", ncol=1, **LEG)
    ax2.set_ylim(-25, 0.8)
    ax2.legend(loc="lower right", ncol=1, **LEG)
    ax = fig.add_subplot(gs[1, 1])
    k1 = flat(*PSI1)
    ref = db(HL[k1]).max()
    ax.plot(fk, db(HL[k1]) - ref, color=INK, lw=2.2, alpha=0.35, label="Bat's left ear")
    for lab, pos, (W, B, err, gain), c in arrays[::2]:
        ax.plot(fk, db(B[:, k1, 0]) - ref, "o-", color=c, ms=3, lw=1.2, label=lab)
    style(ax, "Frequency $f$ (kHz)", "Level (dB)", f"d) Spectrum From ({PSI1[0]:.0f}$^\\circ$, {PSI1[1]:.0f}$^\\circ$)")
    ax.set_xlim(18, 82)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, **LEG)
    fig.savefig(FIG / "synth.pdf")
    plt.close(fig)
    lo, hi = FB <= 60e3 + 1, FB > 60e3 + 1
    for key, (lab, pos, (W, B, err, gain), c) in zip(("Ura", "UraFour", "Ertis"), arrays):
        num[f"err{key}Low"] = err[lo].mean()
        num[f"err{key}High"] = err[hi].mean()
        num[f"gain{key}"] = gain.mean()
        num[f"gain{key}Min"] = gain.min()
        num[f"gain{key}Max"] = gain.max()
    num["PitchMm"] = PITCH * 1e3
    num["PitchTwoMm"] = PITCH2 * 1e3
    num["gainUraAbs"] = -arrays[0][2][3].mean()
    num["uraAp"] = NURA * PITCH * 1e3
    num["uraApFour"] = NURA * PITCH2 * 1e3
    num["uraNyq"] = C / (2 * PITCH) / 1e3
    num["uraNyqFour"] = C / (2 * PITCH2) / 1e3
    num["ertisApY"] = np.ptp(pe[:, 1]) * 1e3
    num["ertisApZ"] = np.ptp(pe[:, 2]) * 1e3
    num["earDist"] = np.linalg.norm(EAR_L - EAR_R) * 1e3
    num["pinnaGain"] = db(np.max(abs(HL))).item()
    sph = WA                                                    # uniform on the sphere, frontal hemisphere
    dfg = 10 * np.log10(np.sum(sph[:, None] * abs(HL) ** 2, 0))  # mean power gain of the ear, per band
    num["dfGain"] = dfg.mean()
    num["dfGainSixty"] = dfg[fidx(60e3)]



def fig_arraymeas_color():
    """Recolor the grey-scale maps of Fig. 8 of steckel2012t (shared library PNG, reworked for 8.3) with the book's
    color map: inside each disc the grey level g (white 0 dB, black -25 dB, linear as in the paper's grey scale) is
    mapped to CMAP. Writes figures/arraymeas_color.png, the library file stays untouched."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from PIL import Image
    src = np.array(Image.open(HERE.parent / "photos" / "library" / "sonarhead2012_array_hrtf.png").convert("L"))
    src = src.astype(float)
    cmap = plt.get_cmap(CMAP) if isinstance(CMAP, str) else CMAP
    fig, axs = plt.subplots(2, 3, figsize=(5.0, 3.75), gridspec_kw=dict(wspace=0.05, hspace=0.22))
    letters = iter("abcdef")
    # disc boxes in the library PNG (rows r0:r1, cols c0:c1), found from its dark rim
    for r, who in enumerate(("Ear", "Array")):
        for c, f in enumerate((54, 69, 84)):
            r0, r1 = (55, 425) if r == 0 else (530, 900)
            c0, c1 = 370 * c, 370 * c + 370
            d = src[r0:r1, c0:c1]
            dark = np.argwhere(d < 120)
            y0, x0 = dark.min(0)
            y1, x1 = dark.max(0)
            cy, cx, rad = (y0 + y1) / 2, (x0 + x1) / 2, min(y1 - y0, x1 - x0) / 2
            d = d[int(cy - rad):int(cy + rad) + 1, int(cx - rad):int(cx + rad) + 1]
            # mirrored left-right (Jan, 9.2 v2 review: "mirror this one"): the paper shows the maps seen from the
            # front, the book shows them from behind the head, like the discs of Fig. message, left ear lobe on the left
            d = d[:, ::-1]
            yy, xx = np.mgrid[0:d.shape[0], 0:d.shape[1]]
            rr = np.hypot(yy - (d.shape[0] - 1) / 2, xx - (d.shape[1] - 1) / 2)
            rgb = cmap(np.clip(d / 255.0, 0, 1))
            rgb[rr > rad - 1.5] = (1, 1, 1, 0)
            ax = axs[r, c]
            ax.imshow(rgb, interpolation="lanczos")
            t = np.linspace(0, 2 * np.pi, 400)
            ax.plot((d.shape[1] - 1) / 2 + (rad - 1.5) * np.cos(t), (d.shape[0] - 1) / 2 + (rad - 1.5) * np.sin(t),
                    color="#52514e", lw=0.6)
            ax.set_axis_off()
            ax.set_title(f"{next(letters)}) {who}, {f} kHz", loc="left", fontsize=10)
    sm = ScalarMappable(Normalize(-25, 0), cmap=cmap)
    cb = fig.colorbar(sm, ax=list(axs.flat), fraction=0.03, pad=0.03)
    cb.set_label("dB")
    cb.outline.set_linewidth(0.5)
    fig.savefig(FIG / "arraymeas_color.png", dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------- main
def main():
    FIG.mkdir(exist_ok=True)
    apply()
    num = {}
    p3, p4, pe = ura(NURA, PITCH), ura(NURA, PITCH2), ertis()
    s3, s4, se = synth_ears(p3), synth_ears(p4), synth_ears(pe)
    arrays = [(f"$8 \\times 8$, {PITCH * 1e3:.0f} mm", p3, s3, MAGENTA),
              (f"$8 \\times 8$, {PITCH2 * 1e3:.0f} mm", p4, s4, TEAL),
              ("eRTIS", pe, se, GREY)]
    fig_message(num, s3[0], s3[1])
    ula_numbers(num)
    fig_synth(num, arrays)
    if available(HERE.parent / "photos" / "library" / "sonarhead2012_array_hrtf.png"):
        fig_arraymeas_color()
    num["nBands"] = NF
    num["nUra"] = NURA * NURA
    num["nErtis"] = len(pe)

    def fmt(v):
        if isinstance(v, (int, np.integer)):
            return f"{int(v)}"
        v = float(v)
        if abs(v) >= 10 or v == round(v):
            return f"{v:.0f}"
        return f"{v:.1f}"

    with open(FIG / "numbers.tex", "w") as fh:
        fh.write("% written by code/make_figures.py, do not edit\n")
        for k, v in num.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{fmt(v)}}}\n")
    for k, v in num.items():
        print(k, fmt(v))


if __name__ == "__main__":
    main()
