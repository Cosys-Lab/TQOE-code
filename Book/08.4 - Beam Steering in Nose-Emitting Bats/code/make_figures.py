"""Figures and numbers for book note 11.2, "Beam Steering in Nose-Emitting Bats". Writes figures/*.pdf,
figures/numbers.tex and figures/apertures.tex.

Built up from simple to complex (Jan, 2026-11-19):
  1. two point nostrils on a line along y at one frequency: the two-element array, B_e = |cos(mu/2)|,
     spacing against wavelength (pair.pdf), steering by a phase mu_0 between the nostrils (steer.pdf),
  2. the second dimension: the noseleaf as a baffle, modeled as a vertical line aperture of height D_z, tilted by
     delta_n (baffle.pdf),
  3. the real heads: BEM emission patterns of five nose-emitting species from Jan's Bat ERTF dataset (Zenodo
     10.5281/zenodo.23729269), extracted to data/emitters.npz by code/extract_ertf.py (species.pdf, check.pdf,
     apertures.tex), and steering a real head with the pair factored out (message.pdf),
  4. the band: a two-emitter "nose" with the bat's spacing over the eRTIS band of 20 to 80 kHz, steered with a delay or
     with a phase, weighted with the matched-filtered hyperbolic eRTIS call (ertis.pdf).

Frame as in Note 7 and 10.1: x forward, y left, z up. Nostril 1 on the right, nostril 2 on the left, baseline
vector d = p_2 - p_1 (so d_y > 0). A phase lag mu_0 of nostril 2 steers the beam to the left.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402
import laeap  # noqa: E402

FIG = HERE / "figures"
C = 343.0
INK = "#252D32"
NAVY = "#0f1e2e"
DEG = r"$^\circ$"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)
GOOD_TO_BAD = (MAGENTA, TEAL, AMBER, GREY)
D_PAIR = 2.0e-3            # spacing of the model nostril pair, m (the BEM heads have 1.7 to 2.2 mm)
F_MSG = 80e3               # frequency of the message figure
DZ = 5e-3                  # height of the model noseleaf, m (about the equivalent height of the phyllostomid heads)
SPECIES = [("mmicr", "M. microtis"), ("pdisc", "P. discolor"), ("mmacr", "M. macrophyllum"),
           ("rrouxi", "R. rouxii"), ("rform", "R. formosae")]
NUMS = {}


def num(name, value, fmt="{:.0f}"):
    NUMS[name] = fmt.format(value).replace("-0.0", "0.0") if isinstance(value, (int, float, np.floating)) else value


def db20(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-6))


def legend_below(fig, handles, labels, ncol, y=-0.02):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **LEG)


# ------------------------------------------------------------------ models
def hemi(n=181):
    az = np.linspace(-90, 90, n)
    el = np.linspace(-90, 90, n)
    A, E = np.meshgrid(np.radians(az), np.radians(el), indexing="ij")
    u = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1)
    return az, el, u, np.cos(E)


def pair(u, dvec, f, mu0=0.0):
    """|cos(mu/2)| of two in-phase point nostrils with baseline dvec (m), nostril 2 lagging by mu0 (rad)."""
    return np.abs(np.cos(np.pi * f / C * (u @ dvec) - mu0 / 2))


def noseleaf(u, f, dz=DZ, phin=0.0):
    """Vertical line aperture of height dz, tilted up by phin = varphi_n (rad): |sinc(D_z u_z' / lambda)|."""
    uz = np.cos(phin) * u[..., 2] - np.sin(phin) * u[..., 0]
    return np.abs(np.sinc(dz * f / C * uz))


def coverage(db, w, level=-6.0):
    """Fraction of the frontal hemisphere (solid angle) within `level` dB of the maximum."""
    m = db - np.nanmax(db)
    return float((w * (m >= level)).sum() / w.sum())


def side_cbar(fig, im, ax, label="$B_e$ (dB)", pad=0.012, w=0.011, disc=True):
    """Color bar right of `ax`, as tall as its disc (radius sqrt 2 in a +-1.47 box) or its panel (figure pass
    2026-11-24: color bars as tall as their panel)."""
    ax.apply_aspect()
    p = ax.get_position()
    k = 0.019 if disc else 0.0
    cax = fig.add_axes([p.x1 + pad, p.y0 + k * p.height, w, (1 - 2 * k) * p.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(label)
    return cb


def disc(ax, M, az, el, title, vmin=-30, mark=None):
    X, Y, img = laeap.from_azel(M, az, el, n=241)
    im = laeap.disk(ax, X, Y, img, vmin=vmin, vmax=0, cmap=CMAP)
    ax.set_title(title, loc="left", fontsize=9)
    if mark is not None:
        px, py = laeap.laeap_xy(np.array([mark[0]]), np.array([mark[1]]))
        ax.plot(px, py, marker="v", ms=6, mfc="none", mec="w", mew=1.0, ls="none")
    return im


# ------------------------------------------------------------------ data of the five heads
DATA = np.load(HERE / "data" / "emitters.npz")
DAZ, DEL = DATA["az"], DATA["el"]
DW = np.cos(np.radians(DEL))[None, :] * np.ones((len(DAZ), 1))
_A, _E = np.meshgrid(np.radians(DAZ), np.radians(DEL), indexing="ij")
DUV = np.stack([np.cos(_E) * np.cos(_A), np.cos(_E) * np.sin(_A), np.sin(_E)], -1)


def head(key):
    db = DATA[key + "_db"].astype(float)
    f = DATA[key + "_f"]
    n = DATA[key + "_nostrils"]
    dvec = n[1] - n[0]
    if dvec[1] < 0:            # nostril 2 is the left one
        dvec = -dvec
    return db, f, dvec


def head_at(key, f0):
    db, f, dvec = head(key)
    j = int(np.argmin(np.abs(f - f0)))
    return db[:, :, j] - np.nanmax(db[:, :, j]), dvec


def peak(M, az=DAZ, el=DEL):
    i, j = np.unravel_index(np.nanargmax(M), M.shape)
    return az[i], el[j]


# ------------------------------------------------------------------ figure 1: the message
def fig_message():
    az, el, u, w = hemi()
    dvec = np.array([0, D_PAIR, 0])
    mu0 = np.pi / 2
    M0 = db20(pair(u, dvec, F_MSG))
    M1 = db20(pair(u, dvec, F_MSG, mu0))
    H0, hvec = head_at("mmicr", F_MSG)
    af0 = np.maximum(pair(DUV, hvec, F_MSG), 0.05)
    H1 = H0 + db20(pair(DUV, hvec, F_MSG, mu0)) - db20(af0)
    th1 = np.degrees(np.arcsin(mu0 * C / F_MSG / (2 * np.pi * D_PAIR)))
    fig, axs = plt.subplots(1, 4, figsize=(10.0, 3.0))
    fig.subplots_adjust(left=0.01, right=0.9, wspace=0.08)
    # two-line titles, so that the four titles do not run into each other (figure pass 2026-11-24)
    disc(axs[0], M0, az, el, "a) Two Nostrils,\nin Phase", mark=(0, 0))
    disc(axs[1], M1, az, el, "b) Two Nostrils,\n$\\mu_0 = 90^\\circ$", mark=(th1, 0))
    pa0 = peak(H0)
    pa1 = peak(H1)
    disc(axs[2], H0, DAZ, DEL, "c) $M.\\ microtis$,\nin Phase", mark=pa0)
    im = disc(axs[3], H1, DAZ, DEL, "d) $M.\\ microtis$,\n$\\mu_0 = 90^\\circ$", mark=pa1)
    side_cbar(fig, im, axs[3])
    print_lines(fig).savefig(FIG / "message.pdf")
    plt.close(fig)
    num("msgF", F_MSG / 1e3)
    num("msgD", D_PAIR * 1e3, "{:.0f}")
    num("msgDlam", D_PAIR * F_MSG / C, "{:.2f}")
    num("msgThOne", th1)
    num("msgCovPair", 100 * coverage(M0, w))
    num("msgCovHead", 100 * coverage(H0, DW))
    num("msgHeadAzZero", pa0[0], "{:.1f}")
    num("msgHeadElZero", pa0[1], "{:.1f}")
    num("msgHeadAzOne", pa1[0], "{:.1f}")
    num("msgHeadElOne", pa1[1], "{:.1f}")
    # level of the steered head on its new peak and at the old peak, relative to the in-phase maximum
    i0 = (np.argmin(np.abs(DAZ - pa0[0])), np.argmin(np.abs(DEL - pa0[1])))
    num("msgHeadOldPeak", H1[i0], "{:.1f}")
    num("msgHeadNewPeak", np.nanmax(H1), "{:.1f}")
    num("mmicrSpacing", np.linalg.norm(hvec) * 1e3, "{:.2f}")


# ------------------------------------------------------------------ figure 2: two nostrils, spacing against wavelength
def fig_pair():
    # three panels of equal size (Jan, review 8.4 v4: panel a was much smaller than b and c)
    fig = plt.figure(figsize=(7.2, 2.6))
    gs = fig.add_gridspec(1, 3, wspace=0.42)
    a = fig.add_subplot(gs[0])
    # a) top view: x up the page, y to the left
    a.annotate("", xy=(0, 1.0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.4))
    a.annotate("", xy=(-1.0, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4))
    a.text(0.06, 0.95, "$x$", color=MAGENTA, fontsize=10)
    a.text(-1.0, 0.07, "$y$", color=TEAL, fontsize=10)
    a.plot([0], [0], "o", color=INK, ms=3)
    for s, lab in [(-0.45, "1"), (0.45, "2")]:
        a.plot([-s], [0], "o", ms=9, mfc="w", mec=INK, mew=1.2)
        a.text(-s, -0.2, lab, ha="center", va="top", fontsize=9)
    th = np.radians(35)
    for s in (-0.45, 0.45):
        a.plot([-s, -s - 1.3 * np.sin(th)], [0, 1.3 * np.cos(th)], color=GREY, lw=0.8, ls="--")
    # path difference d sin(theta): foot of nostril 2 on the ray of nostril 1
    p1 = np.array([0.45, 0.0]); p2 = np.array([-0.45, 0.0]); e = np.array([-np.sin(th), np.cos(th)])
    foot = p1 + ((p2 - p1) @ e) * e
    a.plot([p2[0], foot[0]], [p2[1], foot[1]], color=INK, lw=0.6)
    a.plot([p1[0], foot[0]], [p1[1], foot[1]], color=AMBER, lw=2.2, solid_capstyle="butt")
    a.text(0.5, 0.42, "$d\\,\\sin\\theta$", fontsize=9, color=INK)
    a.text(-1.05, 1.2, "$\\theta$", fontsize=9, color=GREY)
    a.annotate("", xy=(0.45, -0.55), xytext=(-0.45, -0.55),
               arrowprops=dict(arrowstyle="<->", color=INK, lw=0.7))
    a.text(0, -0.62, "$d$", ha="center", va="top", fontsize=9)
    a.set_xlim(-1.35, 1.2); a.set_ylim(-0.9, 1.45); a.set_aspect("equal"); a.axis("off")
    a.set_title("a) Two Nostrils", loc="left", fontsize=10)

    b = fig.add_subplot(gs[1])
    th_deg = np.linspace(-90, 90, 721)
    ratios = [0.25, 0.5, 1.0, 1.5]
    for r, col in zip(ratios, GOOD_TO_BAD):
        b.plot(th_deg, np.maximum(db20(np.cos(np.pi * r * np.sin(np.radians(th_deg)))), -30), color=col, lw=1.3,
               label=f"$d/\\lambda = {r:g}$")
    b.set_xlim(-90, 90); b.set_ylim(-31, 1); b.set_xticks(np.arange(-90, 91, 45)); b.set_yticks([0, -10, -20, -30])
    b.set_box_aspect(1)
    b.set_xlabel("Azimuth $\\theta$ (" + DEG + ")"); b.set_ylabel("$B_e$ (dB)")
    b.set_title("b) Pattern Against Spacing", loc="left", fontsize=10)
    h, l = b.get_legend_handles_labels()
    b.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, frameon=False, handlelength=1.4,
             columnspacing=0.8)                                  # below the panel, off the data

    c = fig.add_subplot(gs[2])
    f = np.linspace(20e3, 160e3, 281)
    T, F = np.meshgrid(np.radians(th_deg), f)
    M = db20(np.cos(np.pi * D_PAIR * F / C * np.sin(T)))
    im = c.pcolormesh(th_deg, f / 1e3, M, cmap=CMAP, vmin=-30, vmax=0, shading="auto", rasterized=True)
    fh = C / (2 * D_PAIR)
    c.axhline(fh / 1e3, color="w", lw=0.8, ls=":")
    ff = f[f >= fh]
    s = C / (2 * D_PAIR * ff)
    for sg in (-1, 1):
        c.plot(sg * np.degrees(np.arcsin(s)), ff / 1e3, color="w", lw=0.9, ls="--")
    c.text(0, fh / 1e3 + 3, "$d = \\lambda/2$", color="w", fontsize=8, ha="center")   # mid-line, clear of the nulls
    c.set_xlim(-90, 90); c.set_xticks(np.arange(-90, 91, 45))
    c.set_xlabel("Azimuth $\\theta$ (" + DEG + ")"); c.set_ylabel("Frequency $f$ (kHz)")
    c.set_title(f"c) Pattern, $d = {D_PAIR*1e3:.0f}$ mm", loc="left", fontsize=10)
    c.grid(False)
    c.set_box_aspect(1)
    cb = fig.colorbar(im, cax=c.inset_axes([1.05, 0.0, 0.06, 1.0]))
    cb.set_label("$B_e$ (dB)")
    for ax_ in (a, b, c):
        ax_.set_anchor("N")                     # the three equal panels top-aligned: titles level
    fig.savefig(FIG / "pair.pdf")
    plt.close(fig)
    num("pairHalfLamKHz", fh / 1e3, "{:.0f}")
    num("pairNullHundredSixty", np.degrees(np.arcsin(C / (2 * D_PAIR * 160e3))))
    num("pairNullHundredTwenty", np.degrees(np.arcsin(C / (2 * D_PAIR * 120e3))))
    num("pairSideFourty", db20(np.cos(np.pi * D_PAIR * 40e3 / C)), "{:.1f}")
    num("pairSideTwenty", db20(np.cos(np.pi * D_PAIR * 20e3 / C)), "{:.1f}")
    num("pairDlamForty", D_PAIR * 40e3 / C, "{:.2f}")
    num("pairDlamHundredTwenty", D_PAIR * 120e3 / C, "{:.2f}")


# ------------------------------------------------------------------ figure 3: steering with a phase
def fig_steer():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(10.0, 3.0), gridspec_kw=dict(wspace=0.38))
    th = np.linspace(-90, 90, 721)
    s = np.sin(np.radians(th))
    lam = C / F_MSG
    for m, col in zip([0, 45, 90, 135], GOOD_TO_BAD):
        a.plot(th, db20(np.cos(np.pi * D_PAIR / lam * s - np.radians(m) / 2)), color=col, lw=1.3,
               label=f"$\\mu_0 = {m}^\\circ$")
    a.set_xlim(-90, 90); a.set_ylim(-30, 1); a.set_xticks(np.arange(-90, 91, 45))
    a.set_xlabel("Azimuth $\\theta$ (" + DEG + ")"); a.set_ylabel("$B_e$ (dB)")
    a.set_title(f"a) Phase Steering\nat {F_MSG/1e3:.0f} kHz", loc="left", fontsize=10)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, **LEG)

    mu = np.linspace(0, np.pi, 361)
    freqs = [(40e3, MAGENTA), (80e3, TEAL), (120e3, AMBER)]
    for f, col in freqs:
        lam = C / f
        smax = mu * lam / (2 * np.pi * D_PAIR)
        b.plot(np.degrees(mu), np.degrees(np.arcsin(np.clip(smax, -1, 1))), color=col, lw=1.3,
               label=f"{f/1e3:.0f} kHz")
        snull = (mu - np.pi) * lam / (2 * np.pi * D_PAIR)
        ok = np.abs(snull) <= 1
        b.plot(np.degrees(mu[ok]), np.degrees(np.arcsin(snull[ok])), color=col, lw=1.0, ls="--")
        l45 = db20(np.cos(np.pi * D_PAIR / lam * np.sin(np.radians(30)) - mu / 2))
        r45 = db20(np.cos(-np.pi * D_PAIR / lam * np.sin(np.radians(30)) - mu / 2))
        c.plot(np.degrees(mu), l45 - r45, color=col, lw=1.3, label=f"{f/1e3:.0f} kHz")
    b.set_xlim(0, 180); b.set_ylim(-90, 90); b.set_xticks(np.arange(0, 181, 45)); b.set_yticks(np.arange(-90, 91, 45))
    b.set_xlabel("Phase $\\mu_0$ (" + DEG + ")"); b.set_ylabel("Direction $\\theta$ (" + DEG + ")")
    b.set_title("b) Peak (Solid) and\nNull (Dashed)", loc="left", fontsize=10)
    c.set_xlim(0, 180); c.set_ylim(-5, 40); c.set_xticks(np.arange(0, 181, 45))
    c.set_xlabel("Phase $\\mu_0$ (" + DEG + ")"); c.set_ylabel("Left minus right (dB)")
    c.set_title("c) Level at $+30^\\circ$\nOver $-30^\\circ$", loc="left", fontsize=10)
    h, l = b.get_legend_handles_labels()
    # one legend for b and c, which share it, under the two (figure pass 2026-11-24)
    pb, pc = b.get_position(), c.get_position()
    fig.legend(h[:3], l[:3], loc="upper center", bbox_to_anchor=(0.5 * (pb.x0 + pc.x1), pb.y0 - 0.17),
               ncol=3, **LEG)
    print_lines(fig).savefig(FIG / "steer.pdf")
    plt.close(fig)
    for f, name in [(40e3, "Forty"), (80e3, "Eighty"), (120e3, "HundredTwenty")]:
        lam = C / f
        sm = np.pi / 2 * lam / (2 * np.pi * D_PAIR)
        num("steerPeak" + name, np.degrees(np.arcsin(min(sm, 1.0))))
        l45 = db20(np.cos(np.pi * D_PAIR / lam * np.sin(np.radians(30)) - np.pi / 4))
        r45 = db20(np.cos(-np.pi * D_PAIR / lam * np.sin(np.radians(30)) - np.pi / 4))
        num("steerLR" + name, l45 - r45, "{:.1f}")
        # the phase that puts the null at -90 deg (endfire on the right), if the null can reach it
        num("steerNullMu" + name, np.degrees(np.pi - 2 * np.pi * D_PAIR / lam))
    # at 40 kHz, with mu_0 = 90 deg: level at +90 (the peak, clipped) relative to an in-phase pair on the axis
    lam = C / 40e3
    num("steerFortyEndfire", db20(np.cos(np.pi * D_PAIR / lam - np.pi / 4)), "{:.1f}")
    num("steerFortyAxis", db20(np.cos(-np.pi / 4)), "{:.1f}")
    num("steerQuarterLam", C / 80e3 / 4 * 1e3, "{:.1f}")        # a phase of 90 deg at 80 kHz as a path, mm
    num("steerQuarterUs", 1 / 80e3 / 4 * 1e6, "{:.1f}")          # and as a delay, us


# ------------------------------------------------------------------ figure 4: the noseleaf as a baffle
def fig_baffle():
    az, el, u, w = hemi()
    dvec = np.array([0, D_PAIR, 0])
    f = F_MSG
    tilt = np.radians(-20)
    cases = [
        (pair(u, dvec, f), "a) Two Nostrils"),
        (pair(u, dvec, f) * noseleaf(u, f), "b) With a Noseleaf"),
        (pair(u, dvec, f) * noseleaf(u, f, phin=tilt), "c) Noseleaf Tilted Down"),
        (pair(u, dvec, f, np.pi / 2) * noseleaf(u, f, phin=tilt), "d) Tilted, $\\mu_0 = 90^\\circ$"),
    ]
    fig, axs = plt.subplots(1, 4, figsize=(10.0, 2.75))
    fig.subplots_adjust(left=0.01, right=0.9, wspace=0.08)
    covs = []
    for ax, (B, title) in zip(axs, cases):
        M = db20(B)
        # among equal maxima (the in-phase pair is constant in elevation), mark the one closest to straight ahead
        ties = M >= np.nanmax(M) - 1e-6
        i, j = np.unravel_index(np.argmax(np.where(ties, u[..., 0], -np.inf)), M.shape)
        pk = (az[i], el[j])
        im = disc(ax, M, az, el, title, mark=pk)
        covs.append((coverage(M, w), pk))
    side_cbar(fig, im, axs[3])
    print_lines(fig).savefig(FIG / "baffle.pdf")
    plt.close(fig)
    num("bafDz", DZ * 1e3)
    num("bafTilt", np.degrees(-tilt))
    num("bafCovPair", 100 * covs[0][0])
    num("bafCovLeaf", 100 * covs[1][0])
    num("bafPeakAzD", covs[3][1][0])
    num("bafPeakElD", -covs[3][1][1])
    lam = C / f
    num("bafElHalfWidth", np.degrees(np.arcsin(0.603 * lam / DZ)))   # -6 dB half width of the sinc


# ------------------------------------------------------------------ figure 5: five real noses
def fig_species():
    freqs = [40e3, 80e3, 120e3]
    fig, axs = plt.subplots(3, 5, figsize=(10.0, 6.0))
    fig.subplots_adjust(left=0.04, right=0.91, top=0.93, bottom=0.01, wspace=0.06, hspace=0.04)
    for c, (key, name) in enumerate(SPECIES):
        for r, f0 in enumerate(freqs):
            M, _ = head_at(key, f0)
            im = disc(axs[r, c], M, DAZ, DEL, "")
            if r == 0:
                # centered over the disc, so that the long names do not run into each other (2026-11-24)
                axs[r, c].set_title(f"{'abcde'[c]}) ${name.replace(' ', '\\ ')}$", loc="center", fontsize=9)
            if c == 0:
                axs[r, c].text(-1.75, 0, f"{f0/1e3:.0f} kHz", rotation=90, ha="center", va="center", fontsize=9)
    for a in axs.ravel():
        a.apply_aspect()
    p0, p1 = axs[0, 4].get_position(), axs[2, 4].get_position()
    cax = fig.add_axes([p0.x1 + 0.012, p1.y0 + 0.019 * p1.height, 0.011, p0.y1 - p1.y0 - 0.038 * p1.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("$B_e$ (dB)")
    print_lines(fig).savefig(FIG / "species.pdf")
    plt.close(fig)
    for key, _ in SPECIES:
        for f0, name in [(40e3, "Forty"), (80e3, "Eighty"), (120e3, "HundredTwenty")]:
            M, _ = head_at(key, f0)
            num(f"cov{key}{name}", 100 * coverage(M, DW))


# ------------------------------------------------------------------ figure 6: checking the pair in the heads
def width_u(cut, ang):
    """-6 dB width of the main lobe of a cut, in direction cosine (sin of the angle)."""
    i = int(np.nanargmax(cut)); c = cut - cut[i]
    lo = i
    while lo > 0 and c[lo - 1] > -6:
        lo -= 1
    hi = i
    while hi < len(c) - 1 and c[hi + 1] > -6:
        hi += 1
    s = np.sin(np.radians(ang))
    return s[hi] - s[lo]


def fig_check():
    # drawn near its print size, with only the room the color bar labels and the label of c need between them
    # (spacing pass 2026-11-24: a wide gap there made the whole figure print smaller)
    fig = plt.figure(figsize=(7.8, 2.9))
    gs = fig.add_gridspec(1, 6, width_ratios=[1, 0.1, 1, 0.06, 1.0, 1.3], wspace=0.22, top=0.8)   # a, gap, b, bar, gap, c
    for k, (key, name) in enumerate(SPECIES[:2]):
        ax = fig.add_subplot(gs[2 * k])
        db, f, dvec = head(key)
        M120, _ = head_at(key, 120e3)
        _, el0 = peak(M120)
        je = int(np.argmin(np.abs(DEL - el0)))
        cut = db[:, je, :].T
        cut = cut - np.nanmax(cut, axis=1, keepdims=True)
        im = ax.pcolormesh(DAZ, f / 1e3, cut, cmap=CMAP, vmin=-30, vmax=0, shading="auto", rasterized=True)
        # nulls of the pair: pi f / c (u . d) = +-pi/2 (+ k pi) along this elevation
        uu = DUV[:, je, :]
        proj = uu @ dvec
        ff = np.linspace(f[0], f[-1], 400)
        for m in (-1, 1):
            th_null = []
            for fq in ff:
                target = m * C / (2 * fq)
                sgn = np.sign(proj - target)
                idx = np.where(np.diff(sgn) != 0)[0]
                th_null.append(DAZ[idx[0]] + (DAZ[1] - DAZ[0]) * (target - proj[idx[0]]) / (proj[idx[0] + 1] - proj[idx[0]])
                               if len(idx) else np.nan)
            ax.plot(th_null, ff / 1e3, color="w", lw=0.9, ls="--")
        ax.set_xlim(-90, 90); ax.set_xticks([-90, 0, 90]); ax.set_xticks([-45, 45], minor=True)
        ax.set_xlabel("Azimuth $\\theta$ (" + DEG + ")")
        if k == 0:
            ax.set_ylabel("Frequency $f$ (kHz)")
        ax.set_title(f"{'ab'[k]}) ${name.replace(' ', '\\ ')}$,\n$\\varphi = {el0:.0f}^\\circ$", loc="left", fontsize=10)
        ax.set_yticks([40, 80, 120] if f[-1] < 150e3 else [50, 100, 150])
        ax.grid(False)
        num(f"checkEl{key}", el0)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[3]))
    cb.set_label("$B_e$ (dB)")
    cb.ax.tick_params(length=2)            # short ticks: the label clear of the c) axis label (print_lines)

    ax = fig.add_subplot(gs[5])
    cols = [MAGENTA, TEAL, AMBER, GREY, NAVY]
    covmax = []
    for (key, name), col in zip(SPECIES, cols):
        db, f, dvec = head(key)
        cov = [coverage(db[:, :, j], DW) for j in range(len(f))]
        covmax.append(max(c for c, fq in zip(cov, f) if fq >= 60e3))
        if key == "pdisc":
            num("pdiscNullKHz", C / (2 * np.linalg.norm(dvec)) / 1e3)
        ax.plot(f / 1e3, 100 * np.array(cov), color=col, lw=1.2, label=f"${name.replace(' ', '\\ ')}$")
    # the bare pair at 2 mm, for reference
    az, el, u, w = hemi(91)
    fp = np.linspace(20e3, 160e3, 57)
    covp = [coverage(db20(pair(u, np.array([0, D_PAIR, 0]), fq)), w) for fq in fp]
    ax.plot(fp / 1e3, 100 * np.array(covp), color=INK, lw=1.0, ls=":", label="two nostrils alone")
    ax.set_xlim(20, 160); ax.set_ylim(0, 105)
    ax.set_xlabel("Frequency $f$ (kHz)"); ax.set_ylabel("Within $-6$ dB\n(% of hemisphere)")
    ax.set_title("c) Coverage of the\nFrontal Hemisphere", loc="left", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=3, **LEG)
    print_lines(fig).savefig(FIG / "check.pdf")
    plt.close(fig)
    num("covMaxAboveSixty", 100 * max(covmax))
    num("pairCovEighty", 100 * covp[int(np.argmin(np.abs(fp - 80e3)))])
    num("pairCovHundredSixty", 100 * covp[-1])


def table_apertures():
    """Equivalent apertures of the heads, averaged over 60 to 100 kHz: the length of a uniform line aperture
    whose -6 dB main lobe (sin of the angle) is as wide as that of the head, D = 1.206 lambda / width."""
    rows = []
    for key, name in SPECIES:
        db, f, dvec = head(key)
        dy, dz, dp = [], [], []
        for j in np.where((f >= 60e3) & (f <= 100e3))[0]:
            lam = C / f[j]
            M = db[:, :, j]
            ia, ie = np.unravel_index(np.nanargmax(M), M.shape)
            dz.append(1.206 * lam / width_u(M[ia, :], DEL))
            dy.append(1.206 * lam / width_u(M[:, ie], DAZ))
            s = np.linspace(-1, 1, 2001)
            cutp = db20(np.cos(np.pi * np.linalg.norm(dvec) / lam * s))
            dp.append(1.206 * lam / width_u(cutp, np.degrees(np.arcsin(s))))
        d = np.linalg.norm(dvec) * 1e3
        rows.append((name, d, np.median(dp) * 1e3, np.median(dy) * 1e3, np.median(dz) * 1e3))
        num(f"apDy{key}", np.median(dy) * 1e3, "{:.1f}")
        num(f"apDz{key}", np.median(dz) * 1e3, "{:.1f}")
        num(f"apDp{key}", np.median(dp) * 1e3, "{:.1f}")
        num(f"spacing{key}", d, "{:.1f}")
    with open(FIG / "apertures.tex", "w") as fh:
        fh.write("\\begin{tabular}{lcccc}\n\\toprule\n")
        fh.write(" & nostril spacing & azimuth, pair alone & azimuth, head & elevation, head \\\\\n")
        fh.write("species & $d$ (mm) & (mm) & (mm) & (mm) \\\\\n\\midrule\n")
        for name, d, dp, dy, dz in rows:
            fh.write(f"\\textit{{{name}}} & {d:.1f} & {dp:.1f} & {dy:.1f} & {dz:.1f} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    sp = [r[1] for r in rows]
    num("spacingMin", min(sp), "{:.1f}")
    num("spacingMax", max(sp), "{:.1f}")


# ------------------------------------------------------------------ figure 7: a nose for the eRTIS
def ertis_call(fs=450e3, T=2.5e-3, f0=80e3, f1=20e3):
    t = np.arange(int(T * fs)) / fs
    finst = 1.0 / (1 / f0 + (1 / f1 - 1 / f0) * t / T)        # hyperbolic: the period grows linearly
    s = np.sin(2 * np.pi * np.cumsum(finst) / fs)
    n = len(s); r = int(0.05 * n)
    win = np.ones(n); win[:r] = 0.5 - 0.5 * np.cos(np.pi * np.arange(r) / r); win[-r:] = win[:r][::-1]
    S = np.fft.rfft(s * win, 8192)
    return np.fft.rfftfreq(8192, 1 / fs), np.abs(S)


def fig_ertis():
    fc, Sb = ertis_call()
    band = (fc >= 20e3) & (fc <= 80e3)
    f = fc[band]
    W = Sb[band] ** 4                           # energy of the matched-filtered echo, |S_b|^2 squared
    W = W / W.sum()
    th = np.linspace(-90, 90, 361)
    s = np.sin(np.radians(th))
    th0 = 30.0
    dbig = C / 40e3 / 2                         # lambda/2 at 40 kHz
    fref = 50e3
    F, S = np.meshgrid(f, s, indexing="ij")

    def delay(d):
        tau0 = d * np.sin(np.radians(th0)) / C
        return np.cos(np.pi * d * F / C * S - np.pi * F * tau0), tau0

    Bd, tau_big = delay(dbig)
    Bd2, tau_small = delay(D_PAIR)
    mu_ph = 2 * np.pi * fref * tau_big
    Bp = np.cos(np.pi * dbig * F / C * S - mu_ph / 2)
    B0 = np.cos(np.pi * dbig * F / C * S)

    fig = plt.figure(figsize=(10.0, 3.0))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.05, 0.75, 1.2], wspace=0.3, top=0.82)
    for k, (B, title) in enumerate([(Bd, "a) Delay $\\tau_0$"), (Bp, f"b) Phase $\\mu_0$,\nSet at {fref/1e3:.0f} kHz")]):
        ax = fig.add_subplot(gs[k])
        im = ax.pcolormesh(th, f / 1e3, db20(B), cmap=CMAP, vmin=-30, vmax=0, shading="auto", rasterized=True)
        ax.axvline(th0, color="w", lw=0.8, ls=":")
        if k == 1:
            fl = np.linspace(20e3, 80e3, 200)
            sm = mu_ph * C / (2 * np.pi * fl * dbig)
            ok = sm <= 1
            ax.plot(np.degrees(np.arcsin(sm[ok])), fl[ok] / 1e3, color="w", lw=0.9, ls="--")
        ax.set_xlim(-90, 90); ax.set_xticks([-90, 0, 90]); ax.set_xticks([-45, 45], minor=True)
        ax.set_xlabel("Azimuth $\\theta$ (" + DEG + ")")
        if k == 0:
            ax.set_ylabel("Frequency $f$ (kHz)")
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(False)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[2]))
    cb.set_label("$B_e$ (dB)")

    ax = fig.add_subplot(gs[4])

    def band_db(B):
        return 10 * np.log10((W[:, None] * B ** 2).sum(0))

    E0, Ed, Ep, Ed2 = band_db(B0), band_db(Bd), band_db(Bp), band_db(Bd2)
    ax.plot(th, Ed, color=MAGENTA, lw=1.4, label=f"delay, {dbig*1e3:.1f} mm")
    ax.plot(th, Ep, color=TEAL, lw=1.4, label=f"phase, {dbig*1e3:.1f} mm")
    ax.plot(th, Ed2, color=AMBER, lw=1.4, label=f"delay, {D_PAIR*1e3:.0f} mm")
    ax.plot(th, E0, color=GREY, lw=1.4, label=f"in phase, {dbig*1e3:.1f} mm")
    ax.axvline(th0, color=INK, lw=0.6, ls=":")
    ax.set_xlim(-90, 90); ax.set_ylim(-15, 1); ax.set_xticks(np.arange(-90, 91, 45))
    ax.set_xlabel("Azimuth $\\theta$ (" + DEG + ")"); ax.set_ylabel(r"$\bar B_e^2$ (dB)")
    ax.set_title("c) Over the eRTIS Call", loc="left", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, **LEG)
    print_lines(fig).savefig(FIG / "ertis.pdf")
    plt.close(fig)

    def at(E, t):
        return float(np.interp(t, th, E))
    num("ertDbig", dbig * 1e3, "{:.1f}")
    num("ertTauUs", tau_big * 1e6, "{:.1f}")
    num("ertTauSamples", tau_big * 450e3, "{:.1f}")
    num("ertTauSmallUs", tau_small * 1e6, "{:.1f}")
    num("ertThZero", th0)
    num("ertFref", fref / 1e3)
    num("ertMuDeg", np.degrees(mu_ph))
    for E, name in [(Ed, "Del"), (Ep, "Ph"), (E0, "In"), (Ed2, "Small")]:
        num(f"ert{name}Plus", at(E, th0), "{:.1f}")
        num(f"ert{name}Minus", at(E, -th0), "{:.1f}")
        num(f"ert{name}LR", at(E, th0) - at(E, -th0), "{:.1f}")
    lr = at(Ed, th0) - at(Ed, -th0)
    num("ertRangeLR", 100 * (10 ** (lr / 40) - 1))
    lr2 = at(Ed2, th0) - at(Ed2, -th0)
    num("ertRangeSmallLR", 100 * (10 ** (lr2 / 40) - 1))
    num("ertGain", at(Ed, th0) - at(E0, th0), "{:.1f}")
    # grating lobe of the delay-steered pair at 80 kHz: u = sin(th0) - lambda/d
    num("ertGrating", np.degrees(np.arcsin(np.sin(np.radians(th0)) - C / 80e3 / dbig)))
    cw = np.cumsum(W)
    num("ertNinetyFive", f[np.searchsorted(cw, 0.95)] / 1e3)
    for fq, name in [(80e3, "Eighty"), (20e3, "Twenty"), (35e3, "ThirtyFive")]:
        sm = mu_ph * C / (2 * np.pi * fq * dbig)
        num("ertPhPeak" + name, np.degrees(np.arcsin(min(sm, 1.0))))


def write_numbers():
    with open(FIG / "numbers.tex", "w") as fh:
        fh.write("% generated by code/make_figures.py, do not edit\n")
        for k, v in NUMS.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    fig_message()
    fig_pair()
    fig_steer()
    fig_baffle()
    fig_species()
    fig_check()
    table_apertures()
    fig_ertis()
    write_numbers()


if __name__ == "__main__":
    main()
