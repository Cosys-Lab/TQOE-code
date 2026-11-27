"""Figures and numbers for the draft "Beyond Delay-and-Sum" (high-resolution beamforming for one sonar ping).

setup.pdf      the dense uniform linear array (sensor triad) and the scene: two reflectors 5 deg apart at 2 m, a third
eig.pdf        eigenvalues of the covariance of one ping: without smoothing (rank one) and with FB spatial smoothing
cuts.pdf       spectra over azimuth theta at 2 m: DAS, MVDR, MUSIC without and with forward-backward spatial smoothing
robust.pdf     a) probability of resolving the pair versus SNR, b) the dip versus the rms phase error of the microphones
model.pdf      the signal model: a plane wave from direction u(psi), the position p_i and the path difference psi_y(i)
das.pdf        delay-and-sum beam patterns: aperture sets the width, spacing above lambda/2 gives grating lobes
subarrays.pdf  moved to chapter 7.2 (code/subarrays.py there) in round v3
sparse.pdf     L1 sparse reconstruction from one ping (image domain and signal domain), dense ULA and eRTIS layout
numbers.tex    every number quoted in main.tex
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]                     # the topic folder (scripts live in code/)
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402
from frames import layout_axes, scene_axes, triad_top  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import hires as H  # noqa: E402

FIG = HERE / "figures"
RES = HERE / "results"
INK = "#252D32"
R0, SEP = 2.0, 5.0
SCENE = [(R0, 0.0, 1.0), (R0, SEP, 1.0), (2.6, -25.0, 1.0)]
SNR = 30.0
L = 16
STY = {"DAS": dict(color=GREY, lw=1.6), "MVDR": dict(color=TEAL, lw=1.6), "MUSIC": dict(color=MAGENTA, lw=1.8)}
LBL = {"DAS": "delay-and-sum"}                    # legend names: the text never abbreviates delay-and-sum


def sensor(ax, p, L=0.4, heading=0.0):
    """The sonar triad: position (dot), pointing direction x (magenta), left y (teal)."""
    p = np.asarray(p, float)
    fwd = np.array([np.cos(heading), np.sin(heading)]); left = np.array([-fwd[1], fwd[0]])
    for v, col in [(fwd, MAGENTA), (left, TEAL)]:
        ax.annotate("", p + L * v, p, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, shrinkA=0, shrinkB=0,
                                                      mutation_scale=9), zorder=8)
    ax.plot(*p, "o", color=INK, ms=4.5, mec="white", mew=0.8, zorder=9)


def fig_setup():
    """a) The scene from above and b) the array from behind, as everywhere in the book (common/frames.py): x up the
    page in the top view, y (and p_y) to the left."""
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw=dict(width_ratios=[1, 1.9], wspace=0.22))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.91, bottom=0.17)
    ax = axs[0]
    scene_axes(ax, fs=9)
    for r, th, _ in SCENE:
        q = r * np.array([np.cos(np.radians(th)), np.sin(np.radians(th))])          # (x, y)
        ax.plot([0, q[1]], [0, q[0]], color=GREY, lw=0.6, ls="--")
        ax.plot(q[1], q[0], "o", color=INK, ms=5)       # print_lines: 5.8 printed, the two dots stay apart
    ax.text(-0.12, 2.0, "two reflectors\n5° apart at 2 m".replace("°", r"$^\circ$"), fontsize=8, ha="left",
            va="center", zorder=6, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    ax.text(-1.0, 2.55, "a third at 2.6 m", fontsize=8, ha="center", va="bottom")
    triad_top(ax, L=0.35, lw=1.8)
    ax.set_xlim(0.8, -1.55); ax.set_ylim(-0.3, 2.95)
    ax.tick_params(labelsize=8)
    ax.set_title("a) The Scene, Seen From Above", loc="left", fontsize=10)
    ax = axs[1]
    y = H.Y * 1e3
    ax.plot(y, np.zeros(H.M), "o", color=INK, ms=3.2, zorder=5)  # H.M is N, the number of microphones
    pad = 0.45 * H.D_EL * 1e3
    K = H.M - L + 1
    # four of the K overlapping subarrays (Jan, review 7.1 v3), each as a bar under the microphones it holds
    for row, (k, c) in enumerate([(0, MAGENTA), (1, TEAL), (K // 2, GREY), (K - 1, AMBER)]):
        y0, y1 = y[k], y[k + L - 1]
        lo, hi = min(y0, y1) - pad, max(y0, y1) + pad
        yb = -1.0 - 0.75 * row
        ax.plot([lo, hi], [yb, yb], color=c, lw=3.0, solid_capstyle="butt", zorder=4)
        for e in (lo, hi):
            ax.plot([e, e], [yb - 0.18, yb + 0.18], color=c, lw=1.2, zorder=4)
        ax.text(hi + 0.6, yb, f"subarray {k + 1}", fontsize=7.5, color=c, ha="right", va="center")
    ax.text(0, 0.55, f"{K} subarrays of {L} microphones, four of them drawn", fontsize=8, ha="center", va="bottom")
    layout_axes(ax, fs=9, ylabel=False)
    ax.set_aspect("auto")
    lim = np.abs(y).max() + 9.0
    ax.set_xlim(lim, -lim); ax.set_ylim(-3.6, 1.25); ax.set_yticks([])
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.set_title(f"b) {H.M} Microphones, {H.D_EL * 1e3:.2f} mm Apart, From Behind", loc="left", fontsize=10)
    print_lines(fig).savefig(FIG / "setup.pdf"); plt.close(fig)


def fig_eig(Zb, fb):
    s0 = H.spectra(Zb, fb, L=None); s1 = H.spectra(Zb, fb, L=L)
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    n = 10
    k = np.arange(1, n + 1)
    e0 = 10 * np.log10(np.maximum(s0["eig"][:n], 1e-30)); e1 = 10 * np.log10(s1["eig"][:n])
    ax.axvspan(0.5, 2.5, color=MAGENTA, alpha=0.07, lw=0)                     # the two reflectors
    ax.axvline(2.5, color=INK, lw=0.7, ls=":")
    ax.text(1.12, -132, "signal\nsubspace", fontsize=8, ha="center", va="center", color=INK)
    ax.text(6.5, -60, "noise subspace", fontsize=8, ha="center", va="center", color=INK)
    ax.plot(k, e1, "o-", color=MAGENTA, ms=4, label=f"forward-backward smoothing, {L} of {H.M} microphones")
    ax.plot(k, e0, "o-", color=GREY, ms=4, label="no smoothing")
    # the second eigenvalue, the one that tells MUSIC and MVDR that there are two reflectors
    ax.annotate("", (2, e1[1]), (2, e0[1]), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.2,
                                                            mutation_scale=10, shrinkA=4, shrinkB=4))
    ax.annotate(f"second eigenvalue: ${e1[1]:.0f}$ dB", (2, e1[1]), (2.9, -8), fontsize=8, color=MAGENTA, va="bottom",
                arrowprops=dict(arrowstyle="-", color=MAGENTA, lw=0.6, shrinkA=1, shrinkB=3))
    ax.annotate(f"second eigenvalue: ${e0[1]:.0f}$ dB,\nnumerical round-off (rank one)", (2, e0[1]), (3.0, -128),
                fontsize=8, color=GREY, va="center",
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6, shrinkA=1, shrinkB=3))
    ax.set_xlabel("Eigenvalue number (sorted, largest first)"); ax.set_ylabel("Eigenvalue of $R_{xx}$ (dB re largest)")
    ax.set_xlim(0.5, n + 0.5); ax.set_ylim(-175, 8); ax.set_xticks(k)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.4), frameon=True, framealpha=0.95, edgecolor="none")
    print_lines(fig).savefig(FIG / "eig.pdf"); plt.close(fig)
    return s0, s1


def fig_cuts(s0, s1):
    t = np.degrees(H.THETA)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, s, title in [(axs[0], s0, "a) Without Spatial Smoothing"), (axs[1], s1, "b) With Spatial Smoothing")]:
        for k in ("MUSIC", "MVDR", "DAS"):                                   # good to bad, for the legend order
            ax.plot(t, 10 * np.log10(s[k] / s[k].max()), label=LBL.get(k, k), **STY[k])
        for b in (0, SEP):
            ax.axvline(b, color=INK, lw=0.7, ls=":")
        ax.set_xlim(-15, 15); ax.set_ylim(-35, 2)
        ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)")
        ax.set_title(title, loc="left", fontsize=10)
    axs[0].set_ylabel("Spectrum (dB)")
    h, lab = axs[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=9.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(bottom=0.25)
    fig.savefig(FIG / "cuts.pdf"); plt.close(fig)


def monte_carlo():
    snrs = np.arange(0, 45, 5.0)
    n = 40
    t = np.degrees(H.THETA)
    prob = {k: [] for k in ("DAS", "MVDR", "MUSIC", "MUSIC, no smoothing")}
    for snr in snrs:
        cnt = {k: 0 for k in prob}
        for i in range(n):
            mf = H.simulate(SCENE, snr_db=snr, rng=1000 + i)
            Zb, fb = H.snapshots(mf, R0)
            s0 = H.spectra(Zb, fb, L=None); s1 = H.spectra(Zb, fb, L=L)
            cnt["DAS"] += H.resolved(s0["DAS"], t, [0, SEP], tol=1.5)[0]
            cnt["MVDR"] += H.resolved(s1["MVDR"], t, [0, SEP], tol=1.5)[0]
            cnt["MUSIC"] += H.resolved(s1["MUSIC"], t, [0, SEP], tol=1.5)[0]
            cnt["MUSIC, no smoothing"] += H.resolved(s0["MUSIC"], t, [0, SEP], tol=1.5)[0]
        for k in prob:
            prob[k].append(cnt[k] / n)
    errs = np.array([0, 1, 2, 5, 10, 20.0])
    dip = {"MVDR": [], "MUSIC": []}
    for e in errs:
        d = {"MVDR": [], "MUSIC": []}
        for i in range(20):
            mf = H.simulate(SCENE, snr_db=SNR, rng=2000 + i, phase_err_deg=e)
            Zb, fb = H.snapshots(mf, R0)
            s1 = H.spectra(Zb, fb, L=L)
            for k in d:
                d[k].append(H.peak_to_dip(s1[k], [0, SEP]))
        for k in dip:
            dip[k].append(float(np.mean(d[k])))
    out = dict(snrs=snrs.tolist(), prob={k: v for k, v in prob.items()}, errs=errs.tolist(), dip=dip)
    (RES / "montecarlo.json").write_text(json.dumps(out, indent=1))
    return out


def fig_robust(mc):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw=dict(wspace=0.3))
    ax = axs[0]
    sty = {"DAS": STY["DAS"], "MVDR": STY["MVDR"], "MUSIC": STY["MUSIC"],
           "MUSIC, no smoothing": dict(color=AMBER, lw=1.4, ls="--")}
    for z, k in enumerate(("MUSIC", "MVDR", "MUSIC, no smoothing", "DAS")):  # good to bad: magenta, teal, amber, grey
        ax.plot(mc["snrs"], mc["prob"][k], marker="o", ms=3, label=LBL.get(k, k),
                zorder=7 if k == "MUSIC, no smoothing" else 6 - z,
                **sty[k])                                                    # the amber dashes on top of grey DAS
    ax.set_xlabel("SNR per microphone after pulse compression (dB)"); ax.set_ylabel("Probability of resolving")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(f"a) Two Reflectors {SEP:.0f}° Apart".replace("°", r"$^\circ$"), loc="left", fontsize=10)
    ax = axs[1]
    for k in ("MUSIC", "MVDR"):
        ax.plot(mc["errs"], mc["dip"][k], "o-", ms=3, **STY[k])
    ax.axhline(3, color=INK, lw=0.7, ls=":")
    ax.set_xlabel(r"rms phase error per microphone ($^\circ$)"); ax.set_ylabel("Dip between the two (dB)")
    ax.set_title(f"b) Calibration Errors, SNR {SNR:.0f} dB", loc="left", fontsize=10)
    h, lab = axs[0].get_legend_handles_labels()                       # shared: panel b uses the same colors
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=9.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(bottom=0.25)
    fig.savefig(FIG / "robust.pdf"); plt.close(fig)


def fig_model():
    """Plane wave from direction u(psi) onto a line array along y, and the path difference psi_y(i) of one microphone."""
    th = np.radians(30.0)
    u = np.array([np.cos(th), np.sin(th)]); v = np.array([-u[1], u[0]])
    yk = np.arange(-3, 4) * 1.0
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    for s in np.arange(1.0, 6.01, 1.0):                                       # wavefronts, perpendicular to u
        p0 = s * u
        ax.plot(*np.array([p0 - 4.5 * v, p0 + 4.5 * v]).T, color=GREY, lw=0.6, alpha=0.7, zorder=1)
    ax.plot(*np.array([-4.5 * v, 4.5 * v]).T, color=GREY, lw=0.8, ls="--", zorder=1)
    ax.plot(np.zeros_like(yk), yk, "o", color=INK, ms=5, zorder=5)
    pm = np.array([0.0, 2.0])
    foot = (u @ pm) * u                                                       # projection of p_i onto u(psi)
    ax.annotate("", pm, (0, 0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4, mutation_scale=9,
                                                shrinkA=0, shrinkB=3), zorder=6)
    ax.text(-0.25, 1.0, r"$\vec{p}_i$", color=TEAL, fontsize=11, va="center", ha="right")
    ax.annotate("", 3.0 * u, (0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, mutation_scale=10,
                                                     shrinkA=0, shrinkB=0), zorder=6)
    ax.text(*(3.0 * u + np.array([0.1, -0.05])), r"$\vec{u}(\psi)$, toward the source", fontsize=9.5, va="top")
    ax.plot(*np.array([pm, foot]).T, color=GREY, lw=0.9, ls=":", zorder=4)
    ax.plot(*np.array([(0, 0), foot]).T, color=MAGENTA, lw=3.0, solid_capstyle="butt", zorder=5)
    ax.text(*(foot / 2 + np.array([0.35, -0.55])), r"$\psi_y(i)$", color=MAGENTA, fontsize=11)
    ax.plot([0, 1.6], [0, 0], color=GREY, lw=0.7)
    arc = np.radians(np.linspace(0, 30, 30))
    ax.plot(1.3 * np.cos(arc), 1.3 * np.sin(arc), color=INK, lw=0.8)
    ax.text(1.42, 0.32, r"$\theta$", fontsize=11)
    ax.text(0.2, -3.2, "reference: the array center", fontsize=8, va="center")
    ax.set_aspect("equal"); ax.set_xlim(-1.4, 5.6); ax.set_ylim(-3.6, 3.9)
    ax.set_xlabel("$x$ (forward)"); ax.set_ylabel("$y$ (left)")
    ax.set_xticklabels([]); ax.set_yticklabels([])
    fig.savefig(FIG / "model.pdf"); plt.close(fig)


def beampattern(y, f, theta):
    """B_psi0(psi) = |v^H(psi0) v(psi)| / N for the line array y at frequency f, steered to broadside (theta0 = 0)."""
    A = H.steer(f, theta, y)
    return np.abs(A.sum(axis=0)) / len(y)


def fig_das():
    t = np.radians(np.linspace(-90, 90, 3601)); td = np.degrees(t)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True, gridspec_kw=dict(wspace=0.08))
    ax = axs[0]
    fb = np.linspace(40e3, 80e3, 41)
    band = np.sqrt(np.mean([beampattern(H.Y, f, t) ** 2 for f in fb], axis=0))
    for f, sty, lab in [(80e3, dict(color=TEAL, lw=1.2), "80 kHz"), (40e3, dict(color=GREY, lw=1.2), "40 kHz")]:
        ax.plot(td, 20 * np.log10(beampattern(H.Y, f, t) + 1e-6), label=lab, **sty)
    ax.plot(td, 20 * np.log10(band), color=MAGENTA, lw=1.8, label="band 40 to 80 kHz")
    ax.set_title(f"a) {H.M} Microphones, {H.D_EL * 1e3:.2f} mm Apart", loc="left", fontsize=10)
    ax.set_ylabel(r"Beam pattern $B_{\psi_0}(\psi)$ (dB)")
    ax = axs[1]
    y2 = (np.arange(H.M // 4) - (H.M // 4 - 1) / 2) * 4 * H.D_EL
    ax.plot(td, 20 * np.log10(beampattern(y2, 80e3, t) + 1e-6), color=TEAL, lw=1.2)
    ax.set_title(f"b) {H.M // 4} Microphones, {4 * H.D_EL * 1e3:.2f} mm Apart", loc="left", fontsize=10)
    for ax, ticks in zip(axs, ([90, 45, 0, -45, -90], [45, 0, -45, -90])):
        ax.set_xlim(-90, 90); ax.set_ylim(-40, 2); ax.set_xticks(sorted(ticks))
        ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)")
    h, lab = axs[0].get_legend_handles_labels()
    order = [2, 0, 1]                                                  # good to bad: magenta, teal, grey
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="lower center", ncol=3, fontsize=9.5,
               frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(bottom=0.27)
    fig.savefig(FIG / "das.pdf"); plt.close(fig)
    g = H.C / 80e3 / (4 * H.D_EL)                                    # sin of the grating-lobe angle at 80 kHz
    return float(np.degrees(np.arcsin(g)))


SPARSE_SCENES = {"pair": [(R0, 0.0, 1.0), (R0, SEP, 1.0), (2.6, -25.0, 1.0)],
                 "weak": [(R0, 0.0, 1.0), (R0, -9.0, 0.25), (R0, 14.0, 0.5)]}
LAM_ES, LAM_SIG = 0.01, 0.05


def sparse_runs():
    out = {}
    for arr, y in [("ULA", H.Y), ("eRTIS", H.ertis_y())]:
        D = H.es_dictionary(R0, y=y)
        for sc, scene in SPARSE_SCENES.items():
            if arr == "eRTIS" and sc == "pair":
                continue
            mf = H.simulate(scene, snr_db=SNR, rng=1, y=y)
            Zb, fb = H.snapshots(mf, R0)
            p = H.energyscape(Zb, fb, y=y)
            xe = H.nn_lasso(D, p, LAM_ES * np.max(D.T @ p))
            xs = H.group_lasso(Zb, fb, R0, lam_rel=LAM_SIG, y=y)
            out[(arr, sc)] = dict(p=p, es=xe, sig=xs, scene=scene)
    return out


def peaks_on_grid(v, floor_db=-20):
    """Grid azimuths of the local maxima of a sparse solution above floor_db (re its maximum), with their level."""
    g = np.degrees(H.THETA_D); v = np.asarray(v)
    vdb = 10 * np.log10(np.maximum(v, 1e-30) / v.max())
    pk = [i for i in range(len(v)) if v[i] > 0 and vdb[i] > floor_db and (i == 0 or v[i] >= v[i - 1])
          and (i == len(v) - 1 or v[i] >= v[i + 1])]
    return [(float(g[i]), float(vdb[i])) for i in pk]


def fig_sparse(runs):
    t = np.degrees(H.THETA); g = np.degrees(H.THETA_D)
    keys = [("ULA", "pair"), ("ULA", "weak"), ("eRTIS", "weak")]
    titles = ["a) Equal Pair, Dense Array", "b) Weaker Neighbors, Dense", "c) Same Scene, eRTIS Layout"]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.2), sharey=True, gridspec_kw=dict(wspace=0.08))
    base = -30
    for ax, k, ti in zip(axs, keys, titles):
        r = runs[k]
        ax.plot(t, 10 * np.log10(r["p"] / r["p"].max()), color=GREY, lw=1.3, label="delay-and-sum")
        for v, c, mk, lab in [(r["es"], TEAL, "s", "L1, image domain"), (r["sig"], MAGENTA, "o", "L1, signal domain")]:
            vdb = 10 * np.log10(np.maximum(v, 1e-30) / v.max())
            sel = vdb > base
            ax.vlines(g[sel], base, vdb[sel], color=c, lw=1.3)
            ax.plot(g[sel], vdb[sel], mk, color=c, ms=3.2, label=lab, ls="none")
        for rr, th, A in r["scene"]:
            if abs(rr - R0) < 1e-6:
                ax.plot(th, 20 * np.log10(A), "x", color=INK, ms=6, mew=1.2, zorder=9)
        ax.set_xlim(-25, 25); ax.set_ylim(base, 2); ax.set_xticks([-20, -10, 0, 10, 20])
        ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)")
        ax.set_title(ti, loc="left", fontsize=9)
    axs[0].set_ylabel("Level (dB re strongest)")
    axs[0].plot([], [], "x", color=INK, label="true reflector")
    h, l = axs[0].get_legend_handles_labels()
    order = [2, 1, 0, 3]                                       # good to bad: magenta, teal, grey, then the truth
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=4, fontsize=9.5,
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(bottom=0.25)
    fig.savefig(FIG / "sparse.pdf"); plt.close(fig)


def write_numbers(s0, s1, mc, extra):
    L_ = []
    def cmd(n, v):
        L_.append("\\newcommand{\\" + n + "}{" + v + "}")
    lam80 = H.C / 80e3
    cmd("dEl", f"{H.D_EL * 1e3:.2f}"); cmd("nEl", str(H.M)); cmd("aperture", f"{H.M * H.D_EL * 1e3:.1f}"); cmd("extent", f"{(H.M - 1) * H.D_EL * 1e3:.0f}")
    cmd("lamEighty", f"{lam80 * 1e3:.1f}"); cmd("lamForty", f"{H.C / 40e3 * 1e3:.1f}")
    cmd("dasResSixty", f"{np.degrees(0.886 * H.C / 60e3 / (H.M * H.D_EL)):.1f}")
    cmd("subL", str(L)); cmd("nSub", str(H.M - L + 1)); cmd("sepDeg", f"{SEP:.0f}"); cmd("snrDb", f"{SNR:.0f}")
    cmd("pingMs", f"{2 * 10 / H.C * 1e3:.0f}"); cmd("pingRate", f"{1 / (2 * 10 / H.C):.0f}")
    cmd("moveCm", f"{1.0 * 2 * 10 / H.C * 100:.0f}")
    cmd("eigTwoNo", f"{10 * np.log10(max(s0['eig'][1], 1e-30)):.0f}")
    cmd("eigTwoSm", f"{10 * np.log10(s1['eig'][1]):.0f}")
    for k in ("DAS", "MVDR", "MUSIC"):
        cmd("dipNo" + k, f"{H.peak_to_dip(s0[k], [0, SEP]):.1f}")
        cmd("dipSm" + k, f"{H.peak_to_dip(s1[k], [0, SEP]):.1f}")
    def thr(p):
        p = np.array(p); i = np.where(p >= 0.9)[0]
        return f"{mc['snrs'][i[0]]:.0f}" if len(i) else "$>$40"
    for k, n in [("DAS", "DAS"), ("MVDR", "MVDR"), ("MUSIC", "MUSIC")]:
        cmd("thr" + n, thr(mc["prob"][k]))
    for k in ("MVDR", "MUSIC"):
        for e, v in zip(mc["errs"], mc["dip"][k]):
            names = {0: "Zero", 1: "One", 2: "Two", 5: "Five", 10: "Ten", 20: "Twenty"}
            cmd(f"cal{k}{names[int(e)]}", f"{v:.1f}")
    cmd("denseTwoD", f"{int(np.ceil(66 / (lam80 * 1e3 / 2)) * np.ceil(38 / (lam80 * 1e3 / 2))):d}")
    D_ap = H.M * H.D_EL
    cmd("farField", f"{2 * D_ap ** 2 / (H.C / 80e3):.1f}")
    cmd("gratingDeg", f"{extra['grating']:.0f}")
    cmd("dasResForty", f"{np.degrees(0.886 * H.C / 40e3 / (H.M * H.D_EL)):.1f}")
    cmd("dasResEighty", f"{np.degrees(0.886 * H.C / 80e3 / (H.M * H.D_EL)):.1f}")
    cmd("rmbSnap", str(2 * H.M))
    cmd("frameLen", str(H.FRAME)); cmd("frameCm", f"{H.FRAME / H.FS * H.C / 2 * 100:.0f}")
    cmd("gridStep", "0.5"); cmd("nGrid", str(len(H.THETA_D)))
    cmd("lamEs", f"{LAM_ES:g}"); cmd("lamSig", f"{LAM_SIG:g}")
    names = {("ULA", "pair"): "UlaPair", ("ULA", "weak"): "UlaWeak", ("eRTIS", "weak"): "ErtisWeak"}
    for k, nm in names.items():
        for meth in ("es", "sig"):
            pk = sorted(peaks_on_grid(extra["runs"][k][meth]), key=lambda q: -q[0])
            cmd(f"pk{meth.capitalize()}{nm}", ", ".join(f"{b:g}" for b, _ in pk).replace("-", "$-$"))
            cmd(f"pkLev{meth.capitalize()}{nm}", ", ".join(f"{round(l) + 0:.0f}" for _, l in pk).replace("-", "$-$"))
    pk = sorted(b for b, _ in peaks_on_grid(extra["runs"][("ULA", "pair")]["es"]))   # the pair, by azimuth
    cmd("pkEsUlaPairLo", f"{pk[0]:g}".replace("-", "$-$")); cmd("pkEsUlaPairHi", f"{pk[-1]:g}".replace("-", "$-$"))
    (FIG / "numbers.tex").write_text("\n".join(L_) + "\n")


def main():
    apply()
    FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
    mf = H.simulate(SCENE, snr_db=SNR, rng=1)
    Zb, fb = H.snapshots(mf, R0)
    fig_setup()
    s0, s1 = fig_eig(Zb, fb)
    fig_cuts(s0, s1)
    mc = monte_carlo()
    fig_robust(mc)
    fig_model()
    grating = fig_das()
    runs = sparse_runs()
    fig_sparse(runs)
    write_numbers(s0, s1, mc, dict(grating=grating, runs=runs))
    print(json.dumps(mc, indent=1))


if __name__ == "__main__":
    main()
