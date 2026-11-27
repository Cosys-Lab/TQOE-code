"""Figures and numbers for the DMAS draft. Writes figures/ (setup.pdf, images.pdf, cuts.pdf, numbers.tex) and caches
the simulated images in results/images.npz.

Runs (code/sim.py, real eRTIS microphone positions, 450 kHz, hyperbolic FM 80 -> 20 kHz):
  psf      one reflector at 2 m, 0 deg, no noise: the point-spread function of every method
  scene    a strong reflector at 2 m, 0 deg, a pair at 21 / 29 deg (3.00 / 3.03 m), a weak one (-25 dB) at 2 m, -15 deg
           (the same range as the strong one), sensor noise
  control  the strong reflector and the weak one at its own range (2.6 m, -15 deg), no noise
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import sim  # noqa: E402

FIG = HERE / "figures"
RES = HERE / "results"
INK = "#252D32"
METHODS = ("DAS", "DMAS2", "DMAS3", "DMAS3CF", "DMAS5", "DMAS5CF")
LAB = {"DAS": "DAS", "DMAS2": "DMAS, order 2", "DMAS3": "DMAS, order 3", "DMAS3CF": "DMAS, order 3, $\\times$ CF",
       "DMAS5": "DMAS, order 5", "DMAS5CF": "DMAS, order 5, $\\times$ CF"}
LAB_IMG = {"DAS": "DAS", "DMAS2": "DMAS, Order 2", "DMAS3": "DMAS, Order 3", "DMAS3CF": "DMAS 3 $\\times$ CF",
           "DMAS5": "DMAS, Order 5", "DMAS5CF": "DMAS 5 $\\times$ CF"}       # short panel titles for the 2 x 3 grid
COL = {"DAS": GREY, "DMAS2": TEAL, "DMAS3": AMBER, "DMAS3CF": MAGENTA, "DMAS5": INK, "DMAS5CF": MAGENTA}
LS = {"DMAS5CF": "--", "DMAS5": "--"}
WEAK_DB = -25.0
SCENE = [(2.0, 0.0, 1.0), (3.0, 21.0, 1.0), (3.03, 29.0, 1.0), (2.0, -15.0, 10 ** (WEAK_DB / 20))]
CONTROL = [(2.0, 0.0, 1.0), (2.6, -15.0, 10 ** (WEAK_DB / 20))]
NOISE = 0.02
TH = np.degrees(sim.TH)


def run():
    RES.mkdir(exist_ok=True)
    cache = RES / "images.npz"
    if cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    out = {}
    for name, tg, nz in [("psf", [(2.0, 0.0, 1.0)], 0.0), ("scene", SCENE, NOISE), ("control", CONTROL, 0.0)]:
        imgs, r = sim.images(sim.record(tg, noise=nz))
        for m, v in imgs.items():
            out[f"{name}_{m}"] = v
        out["r"] = r
    np.savez_compressed(cache, **out)
    return out


def db(v):
    return 10 * np.log10(np.maximum(v, 1e-300))


def lobe_metrics(cut):
    """Azimuth cut -> (-3 dB mainlobe width [deg], peak sidelobe level [dB]). The -3 dB crossings are interpolated
    linearly in dB between the grid points, so that the width is not quantized to the 0.5 deg grid."""
    c = db(cut / cut.max()); k = int(np.argmax(c)); i = j = k
    while i > 0 and c[i - 1] < c[i]:
        i -= 1
    while j < len(c) - 1 and c[j + 1] < c[j]:
        j += 1
    lo = k
    while lo > i and c[lo - 1] >= -3:
        lo -= 1
    hi = k
    while hi < j and c[hi + 1] >= -3:
        hi += 1
    a_lo = TH[lo] if lo == i else TH[lo - 1] + (TH[lo] - TH[lo - 1]) * (-3 - c[lo - 1]) / (c[lo] - c[lo - 1])
    a_hi = TH[hi] if hi == j else TH[hi] + (TH[hi + 1] - TH[hi]) * (c[hi] + 3) / (c[hi] - c[hi + 1])
    side = np.r_[c[:i], c[j + 1:]]
    return float(a_hi - a_lo), float(side.max())


def patch_max(img, r, r0, th0, dr=2, dth=3):
    i, j = np.argmin(abs(r - r0)), np.argmin(abs(TH - th0))
    return img[max(i - dr, 0):i + dr + 1, max(j - dth, 0):j + dth + 1].max()


def sensor(ax, p, L=0.3):
    p = np.asarray(p, float)
    # triad in a top view with x up the page and y to the left (inverted horizontal axis): x magenta, y teal
    for v, col in [((0, 1), MAGENTA), ((1, 0), TEAL)]:
        ax.annotate("", p + L * np.asarray(v, float), p, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6,
                                                                          shrinkA=0, shrinkB=0, mutation_scale=9),
                    zorder=8)
    ax.plot(*p, "o", color=INK, ms=4.5, mec="white", mew=0.8, zorder=9)


def fig_setup():
    p = scipy.io.loadmat(HERE / "data" / "mic_coordinates.mat")["mic_pos_final_pos"]
    p = p - p.mean(0)
    # two equal-aspect panels of the same height, placed by hand: titles level, no wide gap between them
    H, h, left, gap = 3.85, 2.94, 0.65, 0.75
    wa, wb = h * 76 / 68, h * 3.2 / 3.9
    fig = plt.figure(figsize=(7.2, H))
    ax = fig.add_axes([left / 7.2, 0.55 / H, wa / 7.2, h / H])
    ax.plot(p[:, 0], p[:, 1], "o", color=INK, ms=4)
    for q in p:
        ax.plot([q[0], q[0]], [q[1], -26], color=GREY, lw=0.4, ls=":")
    ax.plot(p[:, 0], np.full(len(p), -26), "|", color=MAGENTA, ms=8, mew=1.4)
    ax.text(34, -36, "used in 2D: $p_y(i)$ only", color=MAGENTA, fontsize=8, va="top")
    ax.set_aspect("equal"); ax.set_xlim(38, -38); ax.set_ylim(-44, 24)           # seen from behind: y to the left
    ax.set_xlabel(r"$p_y$ (mm), left $\leftarrow$"); ax.set_ylabel("$p_z$ (mm)")
    ax.set_title("a) The 32 Microphones, Seen From Behind", loc="left", fontsize=10)
    ax = fig.add_axes([(left + wa + gap) / 7.2, 0.55 / H, wb / 7.2, h / H])
    # top view: x up the page, y to the left (horizontal axis = y, inverted)
    for (r, th, a), lab in zip(SCENE, ["strong", "pair", "", f"weak (${WEAK_DB:.0f}$ dB)"]):
        x, y = r * np.cos(np.radians(th)), r * np.sin(np.radians(th))
        ax.plot(y, x, "o", color=INK, ms=6 if a == 1 else 4)
        if lab:
            weak = lab.startswith("weak")
            ax.text(y + (0.2 if lab == "pair" else 0.0), x + (-0.3 if weak else 0.13), lab, fontsize=8, ha="center")
    sensor(ax, (0, 0), L=0.35)                     # no shaded field of view: it was not explained (Fable review)
    ax.set_aspect("equal"); ax.set_xlim(2.0, -1.2); ax.set_ylim(-0.3, 3.6)
    ax.set_xlabel(r"$y$ (m), left $\leftarrow$"); ax.set_ylabel("$x$ (m), forward")   # as common/frames.py
    ax.set_title("b) The Scene, Top View", loc="left", fontsize=10)
    print_lines(fig).savefig(FIG / "setup.pdf"); plt.close(fig)


def fig_images(d):
    r = d["r"]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.0), sharex=True, sharey=True,       # 2 x 3 (Jan, 7.3 review v1)
                            gridspec_kw=dict(hspace=0.25, wspace=0.08))
    for ax, m in zip(axs.flat, METHODS):
        img = d[f"scene_{m}"]
        im = ax.pcolormesh(TH, r, db(img / img.max()), cmap=CMAP, vmin=-60, vmax=0, shading="auto", rasterized=True)
        ax.set_xlim(-90, 90); ax.set_ylim(0.5, 4.0); ax.grid(False)
        ax.set_xticks([-60, 0, 60])
        ax.set_title(f"{'abcdef'[METHODS.index(m)]}) {LAB_IMG[m]}", loc="left", fontsize=9.5)
    for ax in axs[-1]:
        ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Range $r$ (m)")
    cb = fig.colorbar(im, ax=axs, shrink=1.0, pad=0.02, aspect=40); cb.set_label("dB", fontsize=9)   # full height
    fig.savefig(FIG / "images.pdf"); plt.close(fig)


def fig_cuts(d):
    r = d["r"]
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 5.4), gridspec_kw=dict(hspace=0.45))
    ax = axs[0]
    i = np.argmin(abs(r - 2.0))
    for m in METHODS:
        cut = d[f"psf_{m}"][i - 2:i + 3].max(0)
        ax.plot(TH, db(cut / cut.max()), color=COL[m], lw=1.8 if "CF" in m else 1.4, ls=LS.get(m, "-"), label=LAB[m])
    ax.axhline(-3, color=INK, lw=0.6, ls=":")
    ax.set_xlim(-90, 90); ax.set_ylim(-80, 3)
    ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)"); ax.set_ylabel("Level (dB)")
    ax.set_ylim(-110, 3)
    ax.set_title(r"a) Point-Spread Function in Azimuth (One Reflector at 2 m, 0$^\circ$)", loc="left", fontsize=10)
    ax = axs[1]
    i0, i1 = np.argmin(abs(r - 3.0)), np.argmin(abs(r - 3.03))
    for m in METHODS:
        cut = d[f"scene_{m}"][i0 - 2:i1 + 3].max(0)
        ax.plot(TH, db(cut / cut.max()), color=COL[m], lw=1.8 if "CF" in m else 1.4, ls=LS.get(m, "-"))
    for a in (21, 29):
        ax.axvline(a, color=INK, lw=0.6, ls=":")
    ax.set_xlim(5, 45); ax.set_ylim(-30, 2)
    ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)"); ax.set_ylabel("Level (dB)")
    ax.set_title(r"b) Cut Through the Pair at 21 and 29$^\circ$ (3.00 and 3.03 m)", loc="left", fontsize=10)
    h, lab = axs[0].get_legend_handles_labels()                  # one legend below the panels, not on the data
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncols=3, fontsize=9.5, frameon=False)
    print_lines(fig).savefig(FIG / "cuts.pdf"); plt.close(fig)


def two_source(ratios_db=np.arange(-30, 21, 2), n_mic=32, draws=8000, seed=1):
    """A weak echo of amplitude a_w (w below), aligned on all microphones, plus a strong echo of amplitude a_s (S below)
    that arrives misaligned (a random phase per microphone), at one frequency over one period. The weak echo's
    share of the output is the projection of the output onto the output of the weak echo alone, relative to that
    output. For odd orders (and DAS) the output of the weak echo alone is its own waveform cos(t), for even orders it
    is rectified, |cos(t)| (the signed roots of a product of an even number of equal signals lose the sign), so the
    projection must use the output alone and not cos(t), which would give 0 for order 2 (Fable review, 7.3).
    The axis ends at 20 dB: beyond it, the higher orders are dominated by Monte Carlo noise.
    -> {method: weak output with the strong echo, relative to its output alone, in dB}, per ratio a_s/a_w."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ref = np.cos(t)
    res = {m: [] for m in METHODS}

    def outputs(x):
        o = {"DAS": x.sum(0)}
        for n in (2, 3, 5):
            sr = np.sign(x) * np.abs(x) ** (1 / n)
            e = sim.elementary(sr[None], n)[0]
            o[f"DMAS{n}"] = e
            cf = x.sum(0) ** 2 / (n_mic * (x ** 2).sum(0) + 1e-30)
            o[f"DMAS{n}CF"] = e * cf
        return {k: v for k, v in o.items() if k in METHODS}

    w = 1.0
    sig = outputs(np.tile(w * ref, (n_mic, 1)))                  # the output of the weak echo alone, per method
    alone = {k: np.mean(v * v) for k, v in sig.items()}
    for rdb in ratios_db:
        S = w * 10 ** (rdb / 20)
        acc = {m: 0.0 for m in METHODS}
        for _ in range(draws):
            phi = rng.uniform(0, 2 * np.pi, n_mic)
            x = w * ref[None] + S * np.cos(t[None] + phi[:, None])
            for k, v in outputs(x).items():
                acc[k] += np.mean(v * sig[k]) / draws
        for m in METHODS:
            res[m].append(20 * np.log10(max(abs(acc[m] / alone[m]), 1e-12)))
    return np.asarray(ratios_db), {m: np.array(v) for m, v in res.items()}


def fig_two_source():
    r, res = two_source()
    np.savez(RES / "two_source.npz", ratios=r, **res)
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for m in METHODS:
        ax.plot(r, res[m], color=COL[m], lw=1.8 if "CF" in m else 1.4, ls=LS.get(m, "-"), label=LAB[m])
    ax.axvline(0, color=INK, lw=0.6, ls=":")
    ax.set_xlim(r[0], r[-1]); ax.set_ylim(-60, 3)
    ax.set_xlabel("Strength of the misaligned strong echo relative to the weak one, $A_s/A_w$ (dB)")
    ax.set_ylabel("Weak echo in the output (dB)")
    ax.legend(loc="lower left", ncols=1, fontsize=9.5, frameon=False)          # inside, in the empty lower left
    ax.set_title("Share of a Weak Aligned Echo Next to a Strong Misaligned One (32 Microphones)",
                 loc="left", fontsize=10)
    print_lines(fig).savefig(FIG / "twosource.pdf"); plt.close(fig)
    return r, res


def write_numbers(d):
    r = d["r"]; L = []
    def cmd(n, v):
        if v.startswith("-"):                                    # a real minus sign, also in text mode
            if v.strip("-0.") == "":
                v = v[1:]                                        # no "-0"
            else:
                L.append("\\newcommand{\\" + n + "Mag}{" + v[1:] + "}")   # the magnitude, for "16 dB below"
                v = "\\ensuremath{-}" + v[1:]
        L.append("\\newcommand{\\" + n + "}{" + v + "}")
    key = {"DAS": "Das", "DMAS2": "Dmii", "DMAS3": "Dmiii", "DMAS3CF": "Dmcf", "DMAS5": "Dmv", "DMAS5CF": "Dmvcf"}
    i2 = np.argmin(abs(r - 2.0)); i0, i1 = np.argmin(abs(r - 3.0)), np.argmin(abs(r - 3.03))
    for m in METHODS:
        w, psl = lobe_metrics(d[f"psf_{m}"][i2 - 2:i2 + 3].max(0))
        sc = d[f"scene_{m}"]; n = sc / sc.max()
        weak = db(patch_max(n, r, 2.0, -15.0))
        ct = d[f"control_{m}"]; weak_c = db(patch_max(ct / ct.max(), r, 2.6, -15.0))
        cut = sc[i0 - 2:i1 + 3].max(0); p = db(cut / cut.max()); dip = p[np.argmin(abs(TH - 25.0))]
        floor = db(np.median(n[r > 3.5]))
        k = key[m]
        cmd("width" + k, f"{w:.1f}"); cmd("psl" + k, f"{psl:.0f}"); cmd("weak" + k, f"{weak:.0f}")
        cmd("weakc" + k, f"{weak_c:.1f}"); cmd("dip" + k, f"{dip:.1f}"); cmd("floor" + k, f"{floor:.0f}")
        print(f"{m:8s} width {w:4.1f}  PSL {psl:6.1f}  weak same range {weak:6.1f}  weak own range {weak_c:6.1f}"
              f"  pair dip {dip:5.1f}  noise floor {floor:6.1f}")
    cmd("weakTrue", f"{WEAK_DB:.0f}")
    tr = np.load(RES / "two_source.npz")
    for m in METHODS:
        for rr, nm in [(0, "Zero"), (10, "Ten"), (20, "Twenty")]:
            cmd("ts" + key[m] + nm, f"{round(float(tr[m][np.argmin(abs(tr['ratios'] - rr))])) + 0:d}")
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")


def main():
    apply()
    FIG.mkdir(exist_ok=True)
    d = run()
    fig_setup()
    fig_images(d)
    fig_cuts(d)
    fig_two_source()
    write_numbers(d)


if __name__ == "__main__":
    main()
