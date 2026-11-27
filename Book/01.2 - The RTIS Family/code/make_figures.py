"""Figures and numbers for book note 1.2, "The RTIS Family: the Sensors of This Book". Writes figures/*.pdf and
figures/numbers.tex.

The sensor constants and layouts are in `rtis.py` (next to this file), which later notes can import. Built up from
simple to complex:
  1. the message figure: the four microphone layouts of the family drawn at the same scale, and the number of
     microphones against the aperture, with the lines of dense half-wavelength grids,
  2. the photos of the five sensors (from the book photo library, Book/photos/library),
  3. one frequency, one line of microphones: three lines taken from the family (a HiRIS row, a uRTIS row, and six
     microphones spread over the eRTIS width), their beam patterns at 40 kHz in the horizontal plane,
  4. the whole family in 2D: delay-and-sum beam patterns steered straight ahead on LAEAP discs, at 40 kHz and summed
     incoherently over the call band of 20 to 80 kHz,
  5. the eRTIS, the running example: its layout, its call (hyperbolic sweep from 80 to 20 kHz in 2.5 ms) and the
     horizontal cut of its beam pattern at single frequencies and over the band.

All beam patterns are simulated: far field, ideal omnidirectional microphones, delay-and-sum weights w = v(psi_0)/N,
steered straight ahead. Regular grids use the separable form of their beam pattern (a product of two line arrays).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage, signal
from scipy.spatial.distance import pdist, squareform

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from laeap import disk, laeap_grid  # noqa: E402
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply  # noqa: E402,F401
import rtis  # noqa: E402

FIG = HERE / "figures"
PHOTOS = HERE.parent / "photos" / "library"   # the book photo library, see Book/photos/CATALOG.md
INK = "#252D32"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.6)
C = rtis.C
F_NB = 40e3                                         # the single frequency of the simple cases
FREQS = np.linspace(rtis.BAND[0], rtis.BAND[1], 31)  # the call band, for incoherent sums
NUM = {}


def num(name, value, fmt="{:.0f}"):
    s = value if isinstance(value, str) else fmt.format(value)
    NUM[name] = s.replace("-", "$-$") if s.startswith("-") else s


# ------------------------------------------------------------------ the family
SENSORS = {  # key: (name in figures, layout, grid description (ny, nz, pitch) or None)
    "nrtis": ("nRTIS", rtis.nrtis(), None),
    "urtis": (r"$\mu$RTIS", rtis.urtis(), (6, 5, rtis.URTIS_PITCH)),
    "ertis": ("eRTIS", rtis.ertis(), None),
    "hiris": ("HiRIS", rtis.hiris(), (32, 32, rtis.HIRIS_PITCH)),
}


def af_line(n, d, u, f):
    """|1/n sum exp(j 2 pi f/c u p)| for a centered line of n microphones with spacing d, broadside steering."""
    p = (np.arange(n) - (n - 1) / 2) * d
    return np.abs(np.exp(1j * 2 * np.pi * f / C * u[..., None] * p).mean(-1))


def power(key, u, freqs):
    """Mean over freqs of B^2 (delay-and-sum, steered straight ahead) for unit vectors u [..., 3]."""
    _, pos, g = SENSORS[key]
    out = np.zeros(u.shape[:-1])
    for f in np.atleast_1d(freqs):
        if g is not None:
            ny, nz, d = g
            b = af_line(ny, d, u[..., 1], f) * af_line(nz, d, u[..., 2], f)
        else:
            ph = 2 * np.pi * f / C * (u[..., 1, None] * pos[:, 0] + u[..., 2, None] * pos[:, 1])
            b = np.abs(np.exp(1j * ph).mean(-1))
        out += b ** 2
    return out / len(np.atleast_1d(freqs))


def unit(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)


THETA = np.linspace(-90, 90, 3601)


def cut(key, freqs, plane="az"):
    """Beam power along azimuth (elevation 0) or along elevation (azimuth 0)."""
    z = np.zeros_like(THETA)
    u = unit(THETA, z) if plane == "az" else unit(z, THETA)
    return power(key, u, freqs)


def width3(P):
    """-3 dB width (deg) of the main lobe around 0 deg of a cut."""
    i0 = len(THETA) // 2
    lo = i0
    while lo > 0 and P[lo - 1] >= 0.5:
        lo -= 1
    hi = i0
    while hi < len(THETA) - 1 and P[hi + 1] >= 0.5:
        hi += 1
    return THETA[hi] - THETA[lo]


def first_null(P):
    """Angle (deg) of the first local minimum of a cut, going out from 0 deg (smallest of both sides)."""
    i0 = len(THETA) // 2
    out = []
    for step in (1, -1):
        i = i0
        while 0 < i + step < len(THETA) - 1 and P[i + step] < P[i]:
            i += step
        out.append(abs(THETA[i]))
    return min(out)


def sidelobe(key, freqs, P, u, inside):
    """Peak sidelobe (dB) on the hemisphere: maximum outside the ellipse (in direction cosines) through the first
    nulls of the azimuth and elevation cuts."""
    na = np.sin(np.radians(first_null(cut(key, freqs, "az"))))
    ne = np.sin(np.radians(first_null(cut(key, freqs, "el"))))
    main = (u[..., 1] / na) ** 2 + (u[..., 2] / ne) ** 2 < 1
    return 10 * np.log10(np.max(np.where(inside & ~main, P, 0)))


# ------------------------------------------------------------------ figures
def fig_message():
    """a) The four layouts at the same scale. b) Number of microphones against aperture."""
    order = ["nrtis", "urtis", "ertis", "hiris"]
    ext = {k: np.ptp(SENSORS[k][1], 0) * 1e3 for k in order}
    fig = plt.figure(figsize=(7.2, 2.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    gap, x0 = 24, 0.0                                          # mm between the layouts, drawn left to right
    for k in order:
        name, pos, _ = SENSORS[k]
        col = MAGENTA if k == "ertis" else INK
        cx = x0 + ext[k][0] / 2
        if k == "nrtis":
            t = np.linspace(0, 2 * np.pi, 100)
            ax.fill(cx + 5 * np.cos(t), 5 * np.sin(t), color=GREY, alpha=0.35, lw=0)
        ax.plot(cx - pos[:, 0] * 1e3, pos[:, 1] * 1e3, "o", color=col, ms=0.9 if k == "hiris" else 2.6, mew=0)
        ax.text(cx, max(ext[k][1] / 2, 10) + 5, f"{name}\n$N = {len(pos)}$", ha="center", va="bottom", fontsize=8,
                color=col)
        x0 += ext[k][0] + gap
    ax.plot([0, 20], [-70, -70], color=INK, lw=1.2)
    ax.text(10, -73, "20 mm", ha="center", va="top", fontsize=7)
    ax.set_xlim(-4, x0 - gap + 4); ax.set_ylim(-82, 88); ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("a) The Layouts, at the Same Scale", loc="left", fontsize=10)
    axa = ax

    ax = fig.add_subplot(gs[1])
    D = np.logspace(np.log10(8), np.log10(300), 100)
    for f, ls, lab in ((80e3, "--", "dense at 80 kHz"), (40e3, ":", "dense at 40 kHz")):
        h = C / f / 2
        ax.plot(D, (D * 1e-3 / h + 1) ** 2, ls, color=GREY, lw=1, label=lab)
    for k in order:
        name, pos, _ = SENSORS[k]
        col = MAGENTA if k == "ertis" else INK
        ax.plot(ext[k].max(), len(pos), "o", color=col, ms=5)
        dx, ha = (1.18, "left") if k != "hiris" else (1.1, "left")   # HiRIS right of its dot, under the dotted line
        ax.text(ext[k].max() * dx, len(pos) * 0.85, name, color=col, fontsize=8, ha=ha, va="top")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(8, 300); ax.set_ylim(8, 2e4)
    ax.set_xlabel("Largest extent (mm)"); ax.set_ylabel("Microphones $N$")
    ax.set_title("b) Channels Against Extent", loc="left", fontsize=10)
    ax.legend(loc="upper left", **LEG)                      # the legend of panel b only, inside it (2026-11-24)
    fig.subplots_adjust(bottom=0.17)
    axa.apply_aspect()                                       # the title of a) at the height of the title of b)
    pa, pb = axa.get_position(), ax.get_position()
    axa.set_title(axa.get_title(loc="left"), loc="left", fontsize=10, y=1 + (pb.y1 - pa.y1) / pa.height)
    fig.savefig(FIG / "message.pdf"); plt.close(fig)


def whiten(path):
    """Photo with its pure black background (connected to the border) turned white, cropped to the sensor."""
    a = np.asarray(Image.open(path).convert("RGB")).copy()
    if a[0, 0].sum() > 0:                                     # FL-RTIS photo: already on a light background
        return a
    lab, _ = ndimage.label(a.sum(2) <= 6)
    border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    bg = np.isin(lab, border[border > 0])
    a[bg] = 255
    ys, xs = np.where(~bg)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def fig_photos():
    files = [("hiris_front", "a) HiRIS"), ("urtis_front", r"b) $\mu$RTIS"), ("nrtis_front", "c) nRTIS"),
             ("ertis_front", "d) eRTIS"), ("flrtis_front", "e) FL-RTIS")]
    fig, axs = plt.subplots(1, 5, figsize=(7.2, 1.85), gridspec_kw=dict(wspace=0.08))
    for ax, (f, t) in zip(axs, files):
        img = whiten(PHOTOS / f"{f}.jpg")
        ax.imshow(img, interpolation="lanczos")
        ax.set_title(t, fontsize=9, loc="left")
        ax.set_anchor("N")                                   # all titles at one height
        ax.axis("off")
    fig.savefig(FIG / "photos.pdf", dpi=250); plt.close(fig)


def fig_ula():
    """One frequency, horizontal plane: three lines of microphones from the family."""
    lam = C / F_NB
    w_ertis = np.ptp(SENSORS["ertis"][1][:, 0])
    lines = [  # name, n, d, color
        ("32 at 3.9 mm (a HiRIS row)", 32, rtis.HIRIS_PITCH, MAGENTA),
        (r"6 at 3.85 mm (a $\mu$RTIS row)", 6, rtis.URTIS_PITCH, TEAL),
        (f"6 at {w_ertis / 5 * 1e3:.1f} mm (eRTIS width)", 6, w_ertis / 5, GREY),
    ]
    fig = plt.figure(figsize=(7.2, 2.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.9], wspace=0.25)
    ax = fig.add_subplot(gs[0])
    for r, (lab, n, d, col) in enumerate(lines):
        p = (np.arange(n) - (n - 1) / 2) * d * 1e3
        ax.plot(p, np.full(n, -r), "o", color=col, ms=2.2 if n > 10 else 4, mew=0)
    ax.set_xlim(70, -70); ax.set_ylim(-2.6, 0.6); ax.set_yticks([])
    ax.set_xlabel("$p_y(i)$ (mm)")
    ax.set_title("a) Three Lines", loc="left", fontsize=10)
    ax.grid(axis="y", visible=False)
    ax = fig.add_subplot(gs[1])
    s = np.sin(np.radians(THETA))
    for lab, n, d, col in lines:
        B = af_line(n, d, s, F_NB)
        ax.plot(THETA, 20 * np.log10(np.maximum(B, 1e-4)), color=col, lw=1.2, label=lab)
        key = {32: "Hir", 6: "Ur"}[n] if col != GREY else "Sp"
        P = B ** 2
        num(f"ulaW{key}", width3(P), "{:.1f}")
        num(f"ulaD{key}", n * d * 1e3, "{:.0f}")
        num(f"ulaApprox{key}", np.degrees(0.886 * lam / (n * d)), "{:.1f}")
    g = np.degrees(np.arcsin(lam / (w_ertis / 5)))
    num("ulaGrating", g, "{:.0f}")
    num("ulaSpD", w_ertis / 5 * 1e3, "{:.1f}")
    ax.set_xlim(90, -90); ax.set_ylim(-40, 2); ax.set_xticks([90, 60, 30, 0, -30, -60, -90])
    ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)"); ax.set_ylabel("Beam pattern (dB)")
    ax.set_title(r"b) Beam Patterns at 40 kHz, Steered to $\theta_0 = 0^\circ$", loc="left", fontsize=10)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=3, **LEG)
    fig.subplots_adjust(bottom=0.3)
    fig.savefig(FIG / "ula.pdf"); plt.close(fig)
    num("lamForty", lam * 1e3, "{:.1f}")


def fig_family():
    """LAEAP discs of the four layouts, at 40 kHz and over 20 to 80 kHz."""
    X, Y, u, inside = laeap_grid(201)
    order = ["nrtis", "urtis", "ertis", "hiris"]
    vmin = -30
    fig = plt.figure(figsize=(7.2, 4.4))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.05], hspace=0.28, wspace=0.06)
    for c, k in enumerate(order):
        name = SENSORS[k][0]
        for r, (freqs, lab, tag) in enumerate(((F_NB, "40 kHz", "Nb"), (FREQS, "20 to 80 kHz", "Bb"))):
            P = np.where(inside, power(k, u, freqs), np.nan)
            psl = sidelobe(k, freqs, np.nan_to_num(P), u, inside)
            wa = width3(cut(k, freqs, "az"))
            we = width3(cut(k, freqs, "el"))
            key = k.capitalize()
            num(f"psl{key}{tag}", psl, "{:.0f}")
            num(f"wAz{key}{tag}", wa, "{:.1f}" if wa < 10 else "{:.0f}")
            num(f"wEl{key}{tag}", we, "{:.1f}" if we < 10 else "{:.0f}")
            ax = fig.add_subplot(gs[r, c])
            im = disk(ax, X, Y, 10 * np.log10(np.maximum(P, 1e-6)), vmin, 0, CMAP)
            ax.text(0, -1.62, f"PSL ${psl:.0f}$ dB", ha="center", va="top", fontsize=7.5, color=INK)
            if r == 0:
                ax.set_title(f"{name} ($N = {len(SENSORS[k][1])}$)", fontsize=9,
                             color=MAGENTA if k == "ertis" else INK)
            if c == 0:
                ax.text(-1.75, 0, lab, rotation=90, ha="center", va="center", fontsize=9, color=INK)
    host = fig.add_subplot(gs[:, -1]); host.axis("off")
    cax = host.inset_axes([0, 0.3, 1, 0.4])
    cb = fig.colorbar(im, cax=cax); cb.ax.set_title("dB", fontsize=8); cb.ax.tick_params(labelsize=7)
    fig.savefig(FIG / "family.pdf", dpi=300); plt.close(fig)


def fig_ertis():
    """The running example: layout, call, horizontal cut over the band."""
    pos = SENSORS["ertis"][1] * 1e3
    D = squareform(pdist(pos)); np.fill_diagonal(D, np.inf)
    i, j = np.unravel_index(np.argmin(D), D.shape)
    nn = D.min(1)
    fig = plt.figure(figsize=(7.2, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 0.8, 1.7], wspace=0.45)   # c) wide enough for its legend
    ax = fig.add_subplot(gs[0])
    lo, hi = pos.min(0), pos.max(0)
    ax.add_patch(plt.Rectangle(lo, *(hi - lo), fill=False, ls="--", lw=0.8, ec=GREY))
    ax.plot(pos[:, 0], pos[:, 1], "o", color=INK, ms=3.5, mew=0)
    # (the line between the closest pair is gone, Jan's review v1: the minimum distance is in the text)
    ax.set_xlim(44, -38); ax.set_ylim(-26, 30)
    ax.set_aspect("equal", adjustable="datalim")             # as tall as b) and c), the extra room in p_z
    ax.set_xticks([-30, 0, 30]); ax.set_yticks([-20, 0, 20])
    ax.set_xlabel("$p_y$ (mm)"); ax.set_ylabel("$p_z$ (mm)")
    ax.text(0, hi[1] + 2, f"{hi[0] - lo[0]:.0f} mm", ha="center", va="bottom", fontsize=7, color=GREY)
    ax.text(hi[0] + 4.5, 0, f"{hi[1] - lo[1]:.0f} mm", ha="center", va="center", fontsize=7, color=GREY,
            rotation=90)
    ax.set_title("a) The Layout", loc="left", fontsize=10)

    ax = fig.add_subplot(gs[1])
    n = int(round(4e-3 * rtis.FS))
    t = np.arange(n) / rtis.FS - 0.5e-3
    x = rtis.call(t) + 1e-3 * np.random.default_rng(1).standard_normal(n)
    f, tt, S = signal.spectrogram(x, rtis.FS, window="hann", nperseg=128, noverlap=120, nfft=512)
    S = 10 * np.log10(S / S.max() + 1e-12)
    ax.pcolormesh((tt - 0.5e-3) * 1e3, f / 1e3, S, cmap=CMAP, vmin=-40, vmax=0, shading="auto", rasterized=True)
    tc = np.linspace(0, rtis.CALL_T, 200)
    ax.plot(tc * 1e3, rtis.call_freq(tc) / 1e3, "--", color="w", lw=0.8)
    ax.set_xlim(-0.3, 2.8); ax.set_ylim(0, 120); ax.grid(False)
    ax.set_xlabel("Time $t$ (ms)"); ax.set_ylabel("Frequency $f$ (kHz)")
    ax.set_title("b) The Call", loc="left", fontsize=10)

    ax = fig.add_subplot(gs[2])
    for freqs, col, lab in ((FREQS, MAGENTA, "20 to 80 kHz"), (80e3, TEAL, "80 kHz"), (40e3, AMBER, "40 kHz"),
                            (20e3, GREY, "20 kHz")):
        P = cut("ertis", freqs)
        ax.plot(THETA, 10 * np.log10(np.maximum(P, 1e-6)), color=col, lw=1.1 if col == MAGENTA else 0.8, label=lab,
                zorder=3 if col == MAGENTA else 2)
    for fq, tag in ((20e3, "Twenty"), (40e3, "Forty"), (80e3, "Eighty"), (FREQS, "Band")):
        num(f"eW{tag}", width3(cut("ertis", fq)), "{:.1f}")
        num(f"eWel{tag}", width3(cut("ertis", fq, "el")), "{:.1f}")
    num("eWBandRound", width3(cut("ertis", FREQS)), "{:.0f}")    # "about 5 degrees", the flat-band lobe of 6.3
    # azimuth from -90 on the left to 90 on the right (book rule, 2026-11-24), headroom for the legend of this panel
    ax.set_xlim(-90, 90); ax.set_ylim(-30, 21); ax.set_xticks([-90, -45, 0, 45, 90]); ax.set_yticks([-30, -20, -10, 0])
    ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)"); ax.set_ylabel("Beam pattern (dB)")
    ax.set_title("c) Horizontal Cut", loc="left", fontsize=10)
    ax.legend(loc="upper left", **LEG)
    fig.subplots_adjust(bottom=0.18)
    fig.savefig(FIG / "ertis.pdf", dpi=300); plt.close(fig)

    num("eApY", hi[0] - lo[0]); num("eApZ", hi[1] - lo[1])
    num("eMinSp", D.min(), "{:.1f}"); num("eMeanNn", nn.mean(), "{:.1f}")
    num("eMinSpF", C / (2 * D.min() * 1e-3) / 1e3, "{:.0f}")
    num("eDenseN", ((hi[0] - lo[0]) / (C / 80e3 / 2 * 1e3) + 1) * ((hi[1] - lo[1]) / (C / 80e3 / 2 * 1e3) + 1),
        "{:.0f}")


def numbers():
    lam = lambda f: C / f * 1e3  # noqa: E731
    num("lamTwenty", lam(20e3), "{:.1f}"); num("lamEighty", lam(80e3), "{:.1f}")
    num("halfLamEighty", lam(80e3) / 2, "{:.2f}")
    num("fsKHz", rtis.FS / 1e3); num("fPdm", rtis.F_PDM / 1e6, "{:.1f}"); num("decim", rtis.DECIM)
    num("rawRate", 32 * rtis.F_PDM / 1e6); num("pcmRate", 32 * rtis.FS / 1e6, "{:.1f}")
    rec = rtis.RECORD_BITS / rtis.F_PDM
    num("recMs", rec * 1e3, "{:.1f}"); num("recRange", C * (rec - rtis.CALL_T) / 2, "{:.1f}")   # r_max = c (T_rec - T) / 2, audit item 25
    num("dR", C / (2 * (rtis.BAND[1] - rtis.BAND[0])) * 1e3, "{:.1f}")
    num("tbErtis", rtis.CALL_T * (rtis.BAND[1] - rtis.BAND[0]))
    num("tbErtisDb", 10 * np.log10(rtis.CALL_T * (rtis.BAND[1] - rtis.BAND[0])), "{:.1f}")
    num("hirisRate", 1024 * rtis.F_PDM / 1e9, "{:.1f}")
    num("dRFl", C / (2 * 80e3) * 1e3, "{:.1f}")
    # the regular members
    for k, n, d in (("Ur", (6, 5), rtis.URTIS_PITCH), ("Hi", (32, 32), rtis.HIRIS_PITCH)):
        num(f"pitch{k}", d * 1e3, "{:.2f}" if k == "Ur" else "{:.1f}")
        num(f"apY{k}", (n[0] - 1) * d * 1e3, "{:.1f}" if k == "Ur" else "{:.0f}")
        num(f"apZ{k}", (n[1] - 1) * d * 1e3, "{:.1f}" if k == "Ur" else "{:.0f}")
        num(f"fHalf{k}", C / (2 * d) / 1e3, "{:.1f}")
        num(f"fFull{k}", C / d / 1e3, "{:.0f}")          # pitch = one wavelength: grating lobe also straight ahead
    # source level of the eRTIS emitter (SensComp 7000), the HiRIS measurement of the same transducer (consolidation
    # 2026-11-20), used as "the source level of the eRTIS of this book" in 2.2 and 3.3
    num("eSL", 110)
    r = rtis.NRTIS_RADIUS
    dn = 2 * r * np.sin(np.pi / 16)
    num("nrRadius", r * 1e3, "{:.2f}"); num("nrDiam", 2 * r * 1e3, "{:.1f}"); num("nrSpacing", dn * 1e3, "{:.1f}")
    num("fHalfNr", C / (2 * dn) / 1e3, "{:.0f}")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    fig_message()
    fig_photos()
    fig_ula()
    fig_family()
    fig_ertis()
    numbers()
    with open(FIG / "numbers.tex", "w", encoding="utf-8") as fh:
        for k, v in NUM.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(f"wrote {len(NUM)} numbers")


if __name__ == "__main__":
    main()
