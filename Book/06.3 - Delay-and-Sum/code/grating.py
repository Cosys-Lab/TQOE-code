"""eRTIS grating lobes per frequency and why a taper does not lower the broadband sidelobes (Jan's review of 6.3 v1).

Figure grating.pdf:
  a) the eRTIS beam pattern at 80 kHz straight ahead, uniform weights: lobes all over the hemisphere,
  b) the flat-band PSF over 20 to 80 kHz, uniform weights: the lobes average out,
  c) the peak sidelobe level per frequency, uniform and with a radial Hann taper, and the broadband (flat-band) levels.
Returns the numbers for numbers.tex.
"""
import numpy as np
import matplotlib.pyplot as plt

import make_figures as mf
from make_figures import GREY, MAGENTA, TEAL, DEG, ertis, laeap_grid, pattern2, psl_disc, unit, disc
from plotstyle import print_lines  # noqa: E402  (common/ is on the path through make_figures)

FREQS = np.arange(20e3, 80.1e3, 2e3)


def radial_hann(pos):
    """Radial Hann taper over the microphones: 1 at the center, 0 just beyond the outermost microphone."""
    r = np.hypot(pos[:, 0], pos[:, 1])
    return np.cos(np.pi / 2 * r / (1.15 * r.max())) ** 2


def psl_sector(P, u, n_sect=72):
    """Peak sidelobe level (dB) straight ahead for an elongated main lobe: in each of n_sect sectors around the look
    direction (in the u_y, u_z plane), the main lobe ends at the first minimum of the radial profile."""
    ok = np.isfinite(P)
    uy, uz, p = u[..., 1][ok], u[..., 2][ok], P[ok]
    rad = np.hypot(uy, uz)
    sect = ((np.arctan2(uz, uy) + np.pi) / (2 * np.pi) * n_sect).astype(int) % n_sect
    bins = np.linspace(0, 1, 121)
    main = np.zeros(p.shape, bool)
    for s in range(n_sect):
        m = sect == s
        k = np.digitize(rad[m], bins)
        prof = np.array([p[m][k == j].max() if np.any(k == j) else np.nan for j in range(1, len(bins))])
        j = 1
        while j < len(prof) - 1 and not (prof[j] <= prof[j - 1] and prof[j] <= prof[j + 1]):
            j += 1
        main[np.flatnonzero(m)[rad[m] <= bins[j]]] = True
    return 10 * np.log10(p[~main].max() / p.max())


def main():
    pos = ertis()
    g = radial_hann(pos)
    X, Y, u, inside = laeap_grid(221)
    uu = u[inside]
    u0 = unit(0.0, 0.0)

    def pat(freqs, taper=None):
        P = np.full(inside.shape, np.nan)
        P[inside] = pattern2(pos, uu, u0, freqs, None, taper)
        return P

    psl = {"uniform": [], "Hann": []}
    for f in FREQS:
        psl["uniform"].append(psl_sector(pat((f,)), u))
        psl["Hann"].append(psl_sector(pat((f,), g), u))
    P80 = pat((80e3,))
    Pfl = pat(FREQS)
    Pfl_h = pat(FREQS, g)
    bb_u = psl_sector(Pfl, u)
    bb_h = psl_sector(Pfl_h, u)

    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.plot(FREQS / 1e3, psl["uniform"], color=MAGENTA, lw=1.4, label="uniform, one frequency")
    ax.plot(FREQS / 1e3, psl["Hann"], color=TEAL, lw=1.4, label="Hann taper, one frequency")
    ax.axhline(bb_u, color=MAGENTA, ls="--", lw=1.1, label="uniform, flat-band")
    ax.axhline(bb_h, color=TEAL, ls="--", lw=1.1, label="Hann taper, flat-band")
    ax.axvspan(20, 35, color=GREY, alpha=0.18, lw=0)
    ax.set_xlim(20, 80)
    ax.set_ylim(-16, 0)
    ax.set_xlabel("Frequency (kHz)", fontsize=9)
    ax.set_ylabel("Highest sidelobe (dB)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_ylim(-18, 0)
    ax.legend(loc="lower right", ncol=2, fontsize=7.5, frameon=False, handlelength=1.8, columnspacing=1.0)
    ax.set_title("Highest Sidelobe of the eRTIS, Straight Ahead", loc="left", fontsize=9.5)
    print_lines(fig).savefig(mf.FIG / "grating.pdf", bbox_inches="tight")
    plt.close(fig)
    pu, ph = np.array(psl["uniform"]), np.array(psl["Hann"])
    return dict(psl80=pu[-1], psl20=pu[0], pslHiMean=pu[FREQS >= 50e3].mean(), pslHiMeanH=ph[FREQS >= 50e3].mean(), bbU=bb_u, bbH=bb_h,
                hannGainMean=np.mean(pu - ph), nEff=g.sum() ** 2 / (g ** 2).sum(), meanSpacing=np.sqrt(np.ptp(pos[:, 0]) * np.ptp(pos[:, 1]) / len(pos)))


if __name__ == "__main__":
    mf.apply()
    print(main())
