"""Figures for the explanation, from results/fits_*.npz (run_fits.py) and the HRTF itself. Writes into figures/.

hrtf.pdf          the true left-ear HRTF: maps at six frequencies with the spectrum in two directions next to them
features.pdf      Fourier features on the sphere (real spherical harmonics) and the gains of the two filters
compare.pdf       the learned HRTF at one frequency for every model, in both scenarios
errors.pdf        error of each model in both scenarios, and the sweep over the width of the sphere filter
learn_motion.pdf  the ERTF learned from echoes and self-motion: which motions teach it (replot of the run table)
ertf_learned.pdf  the learned ERTF over the run next to the true one (redrawn from Fig. 2 of the HRTF-SSL paper)
numbers.tex       the numbers quoted in tex/chapter.tex
The last two moved here from 16.1 on 2026-11-25.
"""
import json
import math
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]                     # the topic folder (scripts live in code/)
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, available  # noqa: E402
from laeap import disk, from_azel, graticule, laeap_grid, laeap_xy  # noqa: E402
from sphere import real_sh  # noqa: E402

FIG = HERE / "figures"
VMIN, VMAX = -40, 0
F_MAP = 75.0                                       # kHz, frequency of the comparison maps
DIR_SPEC = (20.0, 0.0)                             # (theta, varphi) deg, direction of the spectra
DIR_SPEC2 = (-30.0, 30.0)
NAMES = {"table": "table", "sh_lin": "SH expansion", "mlp_xyz": "MLP on $(x,y,z)$", "mlp_ff": "MLP + Fourier features",
         "mlp_ff_s": "+ sphere filter", "mlp_ff_f": "+ frequency filter only", "mlp_ff_sf": "+ both filters"}


def load(scen):
    return np.load(HERE / "results" / f"fits_{scen}.npz"), json.loads((HERE / "results" / f"metrics_{scen}.json").read_text())


def hmap(ax, az, el, M, title=None, nearest=False):
    """LAEAP disc of the frontal hemisphere (center straight ahead, seen from behind the bat, left on the left)."""
    X, Y, img = from_azel(M, az, el, nearest=nearest)
    im = disk(ax, X, Y, img, VMIN, VMAX, CMAP)
    if title:
        ax.set_title(title, fontsize=9)
    return im


def fig_hrtf(d):
    """a) Six frequencies as discs (two rows of three), b) the spectra of the two marked directions right next to
    them (Jan, 16.2 v1 review: "put this next to the laeaps")."""
    az, el, f, H = d["az"], d["el"], d["f"], d["truth"]
    fks = [30.0, 40.0, 50.0, 60.0, 75.0, 90.0]
    dirs = [(DIR_SPEC, MAGENTA), (DIR_SPEC2, TEAL)]
    fig = plt.figure(figsize=(7.2, 3.9))
    outer = fig.add_gridspec(1, 2, width_ratios=[3.25, 1.75], wspace=0.3, left=0.01, right=0.985, top=0.85,
                             bottom=0.1)
    fig.text(0.015, 0.965, "a) Gain at Six Frequencies", ha="left", va="top", fontsize=11)
    gs = outer[0].subgridspec(2, 4, width_ratios=[1, 1, 1, 0.06], hspace=0.2, wspace=0.05)
    for k, fk in enumerate(fks):
        ax = fig.add_subplot(gs[k // 3, k % 3])
        im = hmap(ax, az, el, H[:, :, np.argmin(abs(f - fk))])
        ax.set_title(f"{fk:.0f} kHz", fontsize=11)
        for (a, e), c in dirs:
            px, py = laeap_xy(a, e)
            ax.plot(px, py, "o", ms=6, mfc="none", mec=c, mew=1.8)
    host = fig.add_subplot(gs[0:2, 3])
    host.axis("off")
    cax = host.inset_axes([0, 0.03, 1, 0.86])            # as tall as the two rows of discs
    cb = fig.colorbar(im, cax=cax)
    cb.ax.set_title("dB", fontsize=9); cb.ax.tick_params(labelsize=8)
    sp = outer[1].subgridspec(3, 1, height_ratios=[0.0, 1, 0.07])
    ax = fig.add_subplot(sp[1])
    for (a, e), c in dirs:
        i, j = np.argmin(abs(az - a)), np.argmin(abs(el - e))
        ax.plot(f, H[i, j], color=c, label=rf"$\theta={a:.0f}^\circ$, $\varphi={e:.0f}^\circ$")
    for fk in fks:
        ax.axvline(fk, color=GREY, lw=0.5, ls=":")
    ax.set_xlabel("Frequency $f$ (kHz)"); ax.set_ylabel("Gain (dB)"); ax.set_xlim(f[0], f[-1])
    ax.set_ylim(-52, 5)
    ax.legend(loc="lower left", frameon=False, handlelength=1.4)
    fig.text(ax.get_position().x0 - 0.06, 0.965, "b) Spectra in Two Directions", ha="left", va="top", fontsize=11)
    fig.savefig(FIG / "hrtf.pdf"); plt.close(fig)


def fig_features():
    """Six spherical harmonics as large discs (two rows of three), the gain of the sphere filter below."""
    X, Y, u, inside = laeap_grid(241)
    Ysh = real_sh(u.reshape(-1, 3), 20)
    fig = plt.figure(figsize=(6.4, 7.2))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.8], hspace=0.25, wspace=0.04)
    for k, (l, m) in enumerate([(1, 1), (2, 0), (3, -2), (5, 3), (8, 5), (20, 11)]):
        ax = fig.add_subplot(gs[k // 3, k % 3])
        M = np.where(inside, Ysh[:, l * l + l + m].reshape(X.shape), np.nan)
        v = np.nanmax(abs(M))
        disk(ax, X, Y, M, -v, v, CMAP, lr=False)
        ax.set_title(rf"$Y_{{{l}}}^{{{m}}}(\psi)$", fontsize=12)
        if k == 0:
            ax.text(-1.6, 1.6, "a)", fontsize=11)
    ax = fig.add_subplot(gs[2, :])
    l = np.arange(41)
    for s, c, (tx, ty) in [(4.0, TEAL, (27, 0.55)), (8.0, MAGENTA, (13.5, 0.34)), (16.0, GREY, (0.4, 0.05))]:
        g = np.exp(-0.5 * l * (l + 1) * math.radians(s) ** 2)
        ax.plot(l, g, color=c)
        ax.text(tx, ty, rf"$\sigma_\psi={s:.0f}^\circ$", color=c, fontsize=10)
    ax.axvline(20, color=GREY, lw=0.8, ls=":")
    ax.text(20.5, 1.0, r"features up to $\ell_{\max}=20$", fontsize=9, color=GREY, va="top")
    ax.set_xlabel(r"Degree $\ell$"); ax.set_ylabel(r"Filter gain $h_\ell$"); ax.set_ylim(0, 1.05)
    ax.set_title("b)", loc="left", fontsize=11, x=-0.08)
    fig.savefig(FIG / "features.pdf"); plt.close(fig)


def fig_compare(dn, dc):
    az, el, f = dn["az"], dn["el"], dn["f"]
    c = np.argmin(abs(f - F_MAP))
    fig, axs = plt.subplots(2, 5, figsize=(7.2, 3.4), gridspec_kw=dict(wspace=0.05, hspace=0.25))
    top = [("True HRTF", dc["truth"]), ("MLP on $(x,y,z)$", dc["mlp_xyz"]), ("+ Fourier Features", dc["mlp_ff"]),
           ("+ Both Filters", dc["mlp_ff_sf"])]
    for k, (t, M) in enumerate(top):
        im = hmap(axs[0, k], az, el, M[:, :, c], t)
    axs[0, 4].axis("off")
    bot = [("Table", dn["table"]), ("+ Fourier Features", dn["mlp_ff"]), ("+ Sphere Filter", dn["mlp_ff_s"]),
           ("+ Both Filters", dn["mlp_ff_sf"])]
    ax = axs[1, 0]                                   # the samples: one dot per observed direction
    graticule(ax, lines=GREY)
    A, E = np.meshgrid(az, el, indexing="ij")
    px, py = laeap_xy(A.reshape(-1)[dn["obs"]], E.reshape(-1)[dn["obs"]])
    ax.scatter(px, py, c=dn["obs_values"][:, c], cmap=CMAP, vmin=VMIN, vmax=VMAX, s=3, lw=0)
    ax.set_title(f"{len(dn['obs'])} Noisy Samples", fontsize=9)
    for k, (t, M) in enumerate(bot):
        hmap(axs[1, k + 1], az, el, M[:, :, c], t, nearest=(t == "Table"))
    axs[0, 0].text(-1.75, 0, "dense, clean", rotation=90, color=TEAL, ha="center", va="center")
    axs[1, 0].text(-1.75, 0, "sparse, noisy", rotation=90, color=MAGENTA, ha="center", va="center")
    cax = axs[0, 4].inset_axes([0.15, 0.0, 0.08, 1.0])   # as tall as a disc
    cb = fig.colorbar(im, cax=cax)
    cb.ax.set_title("dB", fontsize=8); cb.ax.tick_params(labelsize=7)
    fig.savefig(FIG / "compare.pdf"); plt.close(fig)


def fig_spectra(dn):
    az, el, f = dn["az"], dn["el"], dn["f"]
    i, j = np.argmin(abs(az - DIR_SPEC[0])), np.argmin(abs(el - DIR_SPEC[1]))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, (name, c, lab) in zip(axs, [("mlp_ff", TEAL, "MLP + Fourier features"),
                                        ("mlp_ff_sf", MAGENTA, "+ both filters")]):
        ax.plot(f, dn["truth"][i, j], color="k", lw=1.0)
        ax.plot(f, dn[name][i, j], color=c, lw=1.6)
        ax.set_title(lab, fontsize=10, color=c)
        ax.set_xlabel("Frequency $f$ (kHz)")
        ax.text(f[5], dn["truth"][i, j, 5] + 3, "true", fontsize=9)
    axs[0].set_ylabel(rf"Gain at $\theta={DIR_SPEC[0]:.0f}^\circ$, $\varphi={DIR_SPEC[1]:.0f}^\circ$ (dB)")
    fig.savefig(FIG / "spectra.pdf"); plt.close(fig)


def fig_errors(mn, mc):
    """a) the rms error of every model in both scenarios, b) the sweep over the width of the sphere filter."""
    order = ["table", "sh_lin", "mlp_xyz", "mlp_ff", "mlp_ff_s", "mlp_ff_f", "mlp_ff_sf"]
    labels = ["Table", "SH\nexp.", "MLP\n$(x,y,z)$", "MLP\n+ FF", "+ Sphere\nfilter", "+ Freq.\nfilter",
              "+ Both\nfilters"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[2.6, 1], wspace=0.25))
    ax = axs[0]
    x = np.arange(len(order))
    ax.bar(x - 0.2, [mn["models"][k]["rms_db"] for k in order], 0.4, color=MAGENTA, label="Sparse, noisy")
    ax.bar(x + 0.2, [mc["models"][k]["rms_db"] for k in order], 0.4, color=TEAL, label="Dense, clean")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Rms error (dB)")
    ax.legend(loc="upper right", frameon=False)
    ax.set_title("a) Error of Each Model", loc="left")
    ax = axs[1]
    for m, c in [(mn, MAGENTA), (mc, TEAL)]:
        ax.plot([r["sigma_s"] for r in m["sweep"]], [r["rms_db"] for r in m["sweep"]], "o-", color=c, ms=3)
    ax.set_xlabel(r"Sphere filter width $\sigma_\psi$ ($^\circ$)"); ax.set_ylim(bottom=0)
    ax.set_ylabel("Rms error (dB)")
    ax.set_title("b) Effect of the Sphere Filter", loc="left")
    fig.savefig(FIG / "errors.pdf"); plt.close(fig)


def fig_bandwidth():
    d = np.load(HERE / "results" / "sh_bandwidth.npz")
    f = d["f_khz"]
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    ax.plot(f, d["l90"], color=MAGENTA)
    ax.plot(f, d["l99"], color=TEAL)
    ka = 2 * np.pi * f * 1e3 / 343.0 * 0.01                  # 2 pi a / lambda (the usual ka), a = 1 cm
    ax.plot(f, ka, color=GREY, ls="--")
    ax.axhline(20, color=GREY, lw=0.8, ls=":")
    ax.text(f[-1] + 1, d["l90"][-1] + 1, "90% of the\nvariance", color=MAGENTA, va="bottom", fontsize=8)
    ax.text(f[-1] + 1, d["l99"][-1], "99%", color=TEAL, va="center", fontsize=8)
    ax.text(f[-1] + 1, ka[-1] - 2, r"$2\pi a/\lambda$, $a = 1$ cm", color=GREY, va="top", fontsize=8)
    ax.text(58, 21, r"$\ell_{\max} = 20$", color=GREY, fontsize=8)
    ax.set_xlabel("Frequency $f$ (kHz)"); ax.set_ylabel(r"Spherical harmonic degree $\ell$")
    ax.set_xlim(f[0], f[-1] + 16); ax.set_ylim(0, 50)
    fig.savefig(FIG / "bandwidth.pdf"); plt.close(fig)


# ================================================================== learning the ERTF from echoes and motion
# Moved from 16.1 on 2026-11-25 (Jan: "representing the TF with an MLP is a part of learning the HRTF"). Sources:
# the project 2026 - HRTF SSL @ 2965b36 (read only), data/hrtf_run_table.tex (paper/figures/run_table.tex) and
# data/hrtf_fig2_learning.pdf (paper/figures/fig2_learning.pdf).
DATA = HERE / "data"
INK = "#252D32"
DEG = r"$^\circ$"
HRNUM = {}


def read_run_table():
    rows = {}
    for line in (DATA / "hrtf_run_table.tex").read_text().splitlines():
        m = re.match(r"^\s*[A-Z]\d+\s*&\s*(.+?)\s*&(.*)\\\\", line)
        if not m:
            continue
        vals = [v.strip().strip("$") for v in m.group(2).split("&")]
        g = lambda s: float(s) if s not in ("--", "") else np.nan  # noqa: E731
        rows[m.group(1)] = dict(EF=g(vals[0]), H=g(vals[1]), ILD=g(vals[2]), UD=g(vals[3]), bear=g(vals[4]),
                                az=g(vals[5]), el=g(vals[6]), LR=g(vals[7]), UDc=g(vals[8]), maj=g(vals[9]))
    return rows


def fig_learn_motion():
    """The ablations of the self-supervised run (replot of the run table): which motions teach the ERTF."""
    t = read_run_table()
    rows = [("Main run, seed 0", "Full head motion", MAGENTA), ("Pan and tilt", "Pan and tilt", MAGENTA),
            ("Shifted motion", "Motion 2 calls late", TEAL), ("Pan and roll", "Pan and roll", AMBER),
            ("Pan only", "Pan only", AMBER), ("Head fixed", "Head fixed", AMBER),
            ("Shuffled motion", "Shuffled motion", GREY), ("No prediction", "No prediction", GREY)]
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
    y = np.arange(len(rows))[::-1]
    for a, key, lab, xl in [(ax[0], "EF", "a) Whole ERTF", (-0.15, 1.2)),
                            (ax[1], "UD", "b) Up/Down Part", (-0.15, 1.2)),
                            (ax[2], "bear", "c) Bearing Error", (0, 62)),
                            (ax[3], "UDc", "d) Elevation Sign", (0, 118))]:
        v = [t[k][key] for k, _, _ in rows]
        a.barh(y, v, color=[c for *_, c in rows], height=0.65)
        for yy, vv in zip(y, v):
            off = {"bear": 0.8, "UDc": 1.5}.get(key, 0.02)
            a.text(max(vv, 0) + off, yy, f"{vv:.0f}" if key in ("bear", "UDc") else f"{vv:.2f}",
                   va="center", fontsize=7.5)
        a.axvline(0, color=INK, lw=0.6)
        a.set_xlim(*xl)
        a.set_title(lab, fontsize=11)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([lab for _, lab, _ in rows], fontsize=8)
    ax[0].set_xlabel("Correlation")
    ax[1].set_xlabel("Correlation")
    ax[2].set_xlabel("Median error (" + DEG + ")")
    ax[3].axvline(50, color=INK, lw=0.8, ls=":")
    ax[3].set_xticks([0, 50, 100])
    ax[3].set_xlabel("Sign correct (%)")
    fig.tight_layout()
    fig.savefig(FIG / "learn_motion.pdf")
    plt.close(fig)
    for k, nm in [("Main run, seed 0", "Main"), ("Shuffled motion", "Shuf"), ("No prediction", "NoPred"),
                  ("Shifted motion", "Shift"), ("Pan only", "Pan"), ("Pan and tilt", "Tilt"),
                  ("Head fixed", "Fixed"), ("Pan and roll", "Roll")]:
        HRNUM[f"hr{nm}EF"] = f"{t[k]['EF']:.2f}"
        HRNUM[f"hr{nm}UD"] = f"{t[k]['UD']:.2f}"
        HRNUM[f"hr{nm}Bear"] = f"{t[k]['bear']:.0f}"
        HRNUM[f"hr{nm}UDc"] = f"{t[k]['UDc']:.0f}"


def fig_ertf():
    """The learned ERTF next to the true one (Jan, 16.1 v1 review: "we also want to show the learned HRTFs").

    The learned networks of the paper's online run are not on this machine (the runs live on the training
    workstation), so the maps are taken from panel a of Fig. 2 of the paper, data/hrtf_fig2_learning.pdf: its
    18 embedded LAEAP rasters (left ear 45 and 75 kHz in parula from -30 to 0 dB, ILD at 60 kHz in RdBu_r from -20 to
    20 dB, columns call 0, 1000, 3000, 10000, 60000 and true) are redrawn on the book's discs, graticule and labels.
    Needs PyMuPDF and Pillow (Anaconda Python)."""
    import io

    import pymupdf
    from PIL import Image
    from laeap import R2

    doc = pymupdf.open(DATA / "hrtf_fig2_learning.pdf")
    pg = doc[0]
    ims = []
    for info in pg.get_images():
        xref, smask = info[0], info[1]
        rect = pg.get_image_rects(xref)[0]
        if rect.width < 40:                                  # the two color bars
            continue
        pix = pymupdf.Pixmap(pymupdf.Pixmap(doc, xref), pymupdf.Pixmap(doc, smask)) if smask else pymupdf.Pixmap(doc, xref)
        ims.append((rect, np.asarray(Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGBA"))))
    assert len(ims) == 18, len(ims)
    xs = sorted({round(r.x0 / 20) for r, _ in ims})
    ys = sorted({round(r.y0 / 20) for r, _ in ims})
    grid = {(ys.index(round(r.y0 / 20)), xs.index(round(r.x0 / 20))): im for r, im in ims}
    cols = ["Prior", "Call 1,000", "Call 3,000", "Call 10,000", "Call 60,000", "True"]
    rows = ["Left ear,\n45 kHz", "Left ear,\n75 kHz", "ILD,\n60 kHz"]
    E = R2 * (1 + 1 / 180)                                   # the pcolormesh of the paper spans half a cell more
    fig = plt.figure(figsize=(7.2, 3.75))
    gs = fig.add_gridspec(3, 6, left=0.075, right=0.885, top=0.93, bottom=0.01, wspace=0.04, hspace=0.06)
    for ri in range(3):
        for ci in range(6):
            a = fig.add_subplot(gs[ri, ci])
            a.imshow(grid[(ri, ci)], extent=[-E, E, -E, E], interpolation="bilinear")
            lines = "w" if ri < 2 else "0.35"
            graticule(a, lines)
            azv = np.linspace(-90, 90, 91)
            px, py = laeap_xy(azv, np.full_like(azv, -40.0))
            a.plot(px, py, color=lines, lw=0.7, ls=(0, (2, 1.5)))
            if ri == 0 and ci == 0:
                a.text(-1.22, 0.06, "L", ha="left", va="bottom", fontsize=7, color="w", fontweight="bold")
                a.text(1.22, 0.06, "R", ha="right", va="bottom", fontsize=7, color="w", fontweight="bold")
            if ri == 0:
                a.set_title(cols[ci], fontsize=9)
            if ci == 0:
                a.text(-0.12, 0.5, rows[ri], transform=a.transAxes, rotation=90, ha="center", va="center",
                       fontsize=8.5)
    p0 = fig.axes[0].get_position()
    p1 = fig.axes[11].get_position()
    p2 = fig.axes[17].get_position()
    cg = fig.add_axes([0.9, p1.y0 + 0.02, 0.012, p0.y1 - p1.y0 - 0.04])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(-30, 0)), cax=cg)
    cb.set_label("Gain (dB)")
    ci_ = fig.add_axes([0.9, p2.y0 + 0.02, 0.012, p2.height - 0.04])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(-20, 20)), cax=ci_)
    cb.set_label("ILD (dB)")
    fig.savefig(FIG / "ertf_learned.pdf", dpi=220)               # the source rasters have about 130 px per disc
    plt.close(fig)


def write_numbers(mn, mc):
    """LaTeX macros for every number quoted in the text."""
    key = {"table": "Table", "sh_lin": "Shlin", "mlp_xyz": "Xyz", "mlp_ff": "Ff", "mlp_ff_s": "Ffs",
           "mlp_ff_f": "Fff", "mlp_ff_sf": "Ffsf"}
    cfg = mn["config"]
    L = [r"\newcommand{\NobsN}{" + f"{mn['config']['N_OBS']:,}" + "}",
         r"\newcommand{\NobsC}{" + f"{mc['config']['N_OBS']:,}" + "}",
         r"\newcommand{\NoiseN}{" + f"{mn['config']['NOISE_DB']:g}" + "}",
         r"\newcommand{\SigmaS}{" + f"{cfg['SIGMA_S']:g}" + "}",
         r"\newcommand{\SigmaF}{" + f"{cfg['SIGMA_F']:g}" + "}",
         r"\newcommand{\halfDegree}{" + str(int(round(math.sqrt(2 * math.log(2)) / math.radians(cfg['SIGMA_S'])))) + "}",
         r"\newcommand{\parShlinCoef}{" + f"{(cfg['L_FF'] + 1) ** 2:,}" + "}",
         r"\newcommand{\parPaper}{89{,}856}"]
    for k, n in key.items():
        L.append(r"\newcommand{\rmsN" + n + "}{" + f"{mn['models'][k]['rms_db']:.2f}" + "}")
        L.append(r"\newcommand{\rmsC" + n + "}{" + f"{mc['models'][k]['rms_db']:.2f}" + "}")
        L.append(r"\newcommand{\par" + n + "}{" + f"{mn['models'][k]['n_params']:,}".replace(",", "{,}") + "}")
    for m, tag in [(mn, "N"), (mc, "C")]:
        for r in m["sweep_h"]:
            L.append(r"\newcommand{\rmsH" + tag + str(r["hidden"]).translate(str.maketrans("0123456789", "abcdefghij"))
                     + "}{" + f"{r['rms_db']:.2f}" + "}")
            if tag == "N":
                L.append(r"\newcommand{\parH" + str(r["hidden"]).translate(str.maketrans("0123456789", "abcdefghij"))
                         + "}{" + f"{r['n_params']:,}".replace(",", "{,}") + "}")
        best = min(m["sweep"], key=lambda r: r["rms_db"])
        L.append(r"\newcommand{\bestSigmaS" + tag + "}{" + f"{best['sigma_s']:g}" + "}")
    d = np.load(HERE / "results" / "sh_bandwidth.npz")
    L.append(r"\newcommand{\maxAboveTwenty}{" + f"{100 * d['above20'].max():.0f}" + "}")
    L.append(r"\newcommand{\maxLninetynine}{" + f"{d['l99'].max()}" + "}")
    for k, v in HRNUM.items():
        assert re.fullmatch(r"[a-zA-Z]+", k), k
        L.append("\\newcommand{\\" + k + "}{" + v + "}")
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")


def main():
    apply()
    FIG.mkdir(exist_ok=True)
    dn, mn = load("sparse_noisy")
    dc, mc = load("dense_clean")
    fig_hrtf(dn)
    fig_features()
    fig_compare(dn, dc)
    fig_errors(mn, mc)
    fig_learn_motion()
    if available(DATA / "hrtf_fig2_learning.pdf"):
        fig_ertf()
    write_numbers(mn, mc)


if __name__ == "__main__":
    main()
