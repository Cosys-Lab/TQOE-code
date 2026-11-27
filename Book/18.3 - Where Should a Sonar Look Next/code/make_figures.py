"""Figures and numbers for TQOE Book 18.3, "Where Should a Sonar Look Next?". Writes figures/*.pdf and figures/numbers.tex.

An illustration of my own, written for the book (no code was copied from the project 2026 - AIE Object Recognition,
which uses a full physical-optics simulator; see the README). Everything runs on a CPU in a few minutes:

  A sonar on a robot arm looks at one unknown object, in the horizontal plane, from viewing angles theta_v between
  -90 and 90 deg (in steps of 10 deg). The object is one of N_cl = 5 classes (sphere, can, mug, box, prism), each a
  small set of glints as in 18.1, with an unknown orientation theta_o. Its echo fingerprint is the range profile
  around the object (echo level in dB along the range, relative to its peak, floored at -20 dB). The robot holds a
  belief over (class, orientation), predicts the fingerprint of each candidate view under each hypothesis (the
  templates), picks the view with the largest expected information gain about the class, updates with Bayes' rule
  and stops when one class has a probability of 0.9 or more.

  1. message: entropy of the class belief against the number of views, and the share of runs decided, for the
     information-gain choice, a random order of views and a fixed sweep from left to right,
  2. templates: the fingerprint of every class against the aspect angle,
  3. step: one run with a mug seen from the side without its handle: the expected information gain of every view,
     the predicted fingerprints of the two leading classes at the best view, and the belief after each view,
  4. limits: wrong answers and views needed when the predictor is wrong (glints displaced from their template).

python code/make_figures.py [message templates step limits] runs some figures (the numbers of the others are cached
in results/numbers.json, the Monte Carlo runs in results/runs.npz).
"""
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

FIG = HERE / "figures"
RES = HERE / "results"
INK = "#252D32"
LEG = dict(frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, handlelength=1.6)  # white box: lines behind stay off the text
NUM = {}

C = 343.0
MM = 1e-3
DEG = np.pi / 180
F = np.arange(20e3, 80e3, 250.0) + 125.0       # the eRTIS band, 20 to 80 kHz
WIN = np.hanning(F.size)
RB = np.arange(-80, 81, 5.0) * MM               # range bins around the object center (x towards the sonar)
NBIN = RB.size
FLOOR = -20.0                                   # dB, the fingerprint is floored here
SIG_E = 4.0                                     # dB, noise of each bin of a measured fingerprint
THR = 0.9                                       # stop when one class reaches this probability
NMAX = 12                                       # at most this many views
VIEWS = np.arange(-90, 91, 10.0)                # reachable viewing angles theta_v (deg)
ASP = np.arange(0, 360, 5.0)                    # template grid of aspect angles (deg)
ORI = np.arange(0, 360, 5.0)                    # hypotheses of the orientation theta_o (deg)


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


# ------------------------------------------------------------------ objects as glints (as in 18.1)
# glint: (x, y, amplitude, lobe direction in deg or None, lobe width in deg, on the line of sight)
# A round object returns a front glint at +a and a creeping wave at -(pi/2) a on the line of sight, whatever the
# aspect. A flat face returns a strong glint only when it is seen close to its normal (a narrow lobe), an edge or a
# corner a weak one over a wide range of aspects.
def round_obj(a, extra=()):
    return [(a, 0.0, 1.0, None, None, True), (-(np.pi / 2) * a, 0.0, 0.3, None, None, True)] + list(extra)


def polygon(nside, side):
    R = side / (2 * np.sin(np.pi / nside))
    ap = R * np.cos(np.pi / nside)
    g = []
    for n in np.arange(nside) * 360.0 / nside:
        g.append((ap * np.cos(n * DEG), ap * np.sin(n * DEG), 2.0, n, 8.0, False))      # face
        c = n + 180.0 / nside
        g.append((R * np.cos(c * DEG), R * np.sin(c * DEG), 0.35, c, 70.0, False))     # corner
    return g


OBJ = {
    "Sphere": round_obj(40 * MM),
    "Can": round_obj(33 * MM),
    "Mug": round_obj(33 * MM, [(0.0, 50 * MM, 0.8, 90.0, 45.0, False)]),   # handle on the +y side
    "Box": polygon(4, 60 * MM),
    "Prism": polygon(3, 70 * MM),
}
NAMES = list(OBJ)
G = len(NAMES)


def echo(obj, aspect_deg):
    """Transfer function H(f) [n, F] of a glint object seen at aspect angles (deg), as equation (1) of 18.1 with a
    lobe on each facet."""
    asp = np.atleast_1d(np.asarray(aspect_deg, float))
    H = np.zeros((asp.size, F.size), complex)
    for x, y, a, n, w, los in obj:
        A = a * np.ones(asp.size)
        if n is not None:
            d = (asp - n + 180) % 360 - 180
            A = A * np.exp(-0.5 * (d / w) ** 2)
        dist = x * np.ones(asp.size) if los else x * np.cos(asp * DEG) + y * np.sin(asp * DEG)
        H += A[:, None] * np.exp(1j * 4 * np.pi * F[None] * dist[:, None] / C)
    return H


def fingerprint(H):
    """Range profile around the object center: the band-limited (Hann) impulse response at the range bins, in dB
    relative to its peak, floored at FLOOR."""
    k = np.exp(-1j * 4 * np.pi * F[None, :] * RB[:, None] / C)          # [bins, F]
    h = (H * WIN[None]) @ k.T / WIN.sum()
    L = 20 * np.log10(np.abs(h) + 1e-9)
    return np.maximum(L - L.max(1, keepdims=True), FLOOR)


TPL = np.stack([fingerprint(echo(OBJ[n], ASP)) for n in NAMES])           # [G, aspects, bins]


def tpl_index(view, ori):
    return np.round(((view - ori) % 360) / 5).astype(int) % ASP.size


PRED = np.stack([TPL[:, tpl_index(v, ORI), :] for v in VIEWS])           # [views, G, orientations, bins]


# ------------------------------------------------------------------ belief, information gain, one run
def entropy_bits(p):
    p = np.clip(p, 1e-12, 1.0)
    return -(p * np.log2(p)).sum(-1)


def loglik(e, vi, sig):
    d = PRED[vi] - e
    return -0.5 * (d ** 2).sum(-1) / sig ** 2


def normalize(logb):
    b = np.exp(logb - logb.max())
    return b / b.sum()


def info_gain(logb, rng, sig, S=200):
    """Expected information gain about the class, I(g; e | view) = H(g) - E_e[H(g | e)], in bits, for every view,
    by Monte Carlo: draw (class, orientation) from the belief, predict a noisy fingerprint, update, average."""
    b = normalize(logb)
    idx = rng.choice(b.size, S, p=b.ravel())
    gs, os_ = np.unravel_index(idx, b.shape)
    h0 = entropy_bits(b.sum(1))
    gain = np.zeros(VIEWS.size)
    for vi in range(VIEWS.size):
        e = PRED[vi, gs, os_] + rng.normal(0, sig, (S, NBIN))
        ll = -0.5 * ((PRED[vi][None] - e[:, None, None, :]) ** 2).sum(-1) / sig ** 2 + logb[None]
        post = np.exp(ll - ll.max((1, 2), keepdims=True))
        post /= post.sum((1, 2), keepdims=True)
        gain[vi] = h0 - entropy_bits(post.sum(2)).mean()
    return gain


def make_object(g, rng, mis_mm=0.0):
    """The true object: the template object, with each glint displaced by mis_mm (std, mm) when the predictor is
    to be wrong."""
    obj = OBJ[NAMES[g]]
    if mis_mm > 0:
        obj = [(x + rng.normal(0, mis_mm * MM), y + (0 if l else rng.normal(0, mis_mm * MM)), a, n, w, l)
               for x, y, a, n, w, l in obj]
    return obj


def run(strategy, g, rng, sig_m=SIG_E, mis_mm=0.0, ori=None, nviews=NMAX, stop=True, keep=False):
    """One recognition run. Returns the number of views taken, whether the decided class is right, the class
    entropy after each view, and (keep=True) the views, the gains and the class beliefs."""
    ori = rng.uniform(0, 360) if ori is None else ori
    obj = make_object(g, rng, mis_mm)
    logb = np.zeros((G, ORI.size))
    order = rng.permutation(VIEWS.size) if strategy == "random" else np.arange(VIEWS.size)
    H, log = [], dict(views=[], gains=[], beliefs=[])
    for t in range(nviews):
        if strategy == "info":
            if t == 0:
                vi, gain = VIEWS.size // 2, None             # all views are equal before the first echo
            else:
                gain = info_gain(logb, rng, sig_m)
                vi = int(np.argmax(gain))
        else:
            vi, gain = int(order[t % VIEWS.size]), None
        e = fingerprint(echo(obj, VIEWS[vi] - ori))[0] + rng.normal(0, SIG_E, NBIN)
        logb = logb + loglik(e, vi, sig_m)
        logb -= logb.max()
        pg = normalize(logb).sum(1)
        H.append(entropy_bits(pg))
        if keep:
            log["views"].append(VIEWS[vi]); log["gains"].append(gain); log["beliefs"].append(pg)
        if stop and pg.max() >= THR:
            break
    return len(H), int(np.argmax(pg)) == g, H, log


STRATS = ["info", "random", "sweep"]
COL = dict(info=MAGENTA, random=AMBER, sweep=GREY)
LAB = dict(info="Largest information gain", random="Random views", sweep="Fixed sweep, left to right")


def monte_carlo(rng, nrun=300):
    """For each strategy: runs with stopping (views needed, right or wrong) and runs without stopping (entropy)."""
    cache = RES / "runs.npz"
    if cache.exists():
        return dict(np.load(cache))
    out = {}
    for s in STRATS:
        t0 = time.time()
        res = [run(s, k % G, rng) for k in range(nrun)]
        out[s + "_n"] = np.array([r[0] for r in res])
        out[s + "_ok"] = np.array([r[1] for r in res])
        Hs = [run(s, k % G, rng, nviews=8, stop=False)[2] for k in range(nrun // 2)]
        out[s + "_H"] = np.array(Hs)
        print(f"  {s}: {time.time() - t0:.0f} s", flush=True)
    np.savez(cache, **out)
    return out


# ------------------------------------------------------------------ figures
def fig_message(rng):
    mc = monte_carlo(rng)
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.3))
    ax = axs[0]
    t = np.arange(0, 9)
    for s in STRATS:
        H = np.concatenate([np.full((mc[s + "_H"].shape[0], 1), np.log2(G)), mc[s + "_H"]], 1)
        ax.plot(t, H.mean(0), "-o", color=COL[s], ms=3.5, lw=1.6, label=LAB[s])
    ax.set_xlim(0, 8); ax.set_ylim(0, 2.5)
    ax.set_xlabel("Number of views")
    ax.set_ylabel(r"Entropy $\mathcal{H}$ of the class (bit)")
    ax.set_title("a) Uncertainty About the Class")
    ax.legend(loc="upper right", **LEG)
    ax = axs[1]
    tt = np.arange(1, NMAX + 1)
    for s in STRATS:
        n = mc[s + "_n"]
        ax.step(tt, [(n <= k).mean() * 100 for k in tt], where="post", color=COL[s], lw=1.6)
    ax.set_xlim(1, NMAX); ax.set_ylim(0, 102)
    ax.set_xlabel("Number of views")
    ax.set_ylabel("Runs decided (%)")
    ax.set_title("b) Views Needed to Be 90% Sure")
    fig.tight_layout(w_pad=2.5)
    print_lines(fig).savefig(FIG / "message.pdf")
    plt.close(fig)
    num("Hzero", np.log2(G), "{:.2f}")
    num("nClasses", G)
    num("thrPct", THR * 100)
    num("nMax", NMAX)
    num("nRuns", mc["info_n"].size)
    num("nRunsHalf", mc["info_H"].shape[0])
    num("nSamples", 200)
    for s, k in dict(info="Info", random="Rand", sweep="Sweep").items():
        num("mean" + k, mc[s + "_n"].mean(), "{:.1f}")
        num("ok" + k, mc[s + "_ok"].mean() * 100)
        num("Htwo" + k, mc[s + "_H"][:, 1].mean(), "{:.2f}")
        num("undec" + k, (mc[s + "_n"] >= NMAX).mean() * 100)


def fig_templates(rng):
    fig = plt.figure(figsize=(10.0, 3.6))
    gs = fig.add_gridspec(2, G + 1, height_ratios=[0.9, 2.2], width_ratios=[1] * G + [0.06], hspace=0.12, wspace=0.12)
    asp = (ASP + 180) % 360 - 180
    order = np.argsort(asp)
    for g, n in enumerate(NAMES):
        ax = fig.add_subplot(gs[0, g])
        draw_object(ax, OBJ[n])
        ax.set_title(f"{'abcde'[g]}) {n}", pad=2)
        ax = fig.add_subplot(gs[1, g])
        im = ax.imshow(TPL[g][order].T, origin="lower", aspect="auto", cmap=CMAP, vmin=FLOOR, vmax=0,
                       extent=[-182.5, 177.5, RB[0] / MM - 2.5, RB[-1] / MM + 2.5])
        ax.set_xticks([-90, 0, 90])
        ax.set_xlabel(r"Aspect $\vartheta$ ($^\circ$)")
        if g == 0:
            ax.set_ylabel("Range offset (mm)")
        else:
            ax.set_yticklabels([])
        ax.grid(False)
    cax = fig.add_subplot(gs[1, G])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Echo level (dB)")
    print_lines(fig).savefig(FIG / "templates.pdf")
    plt.close(fig)
    num("floorDb", -FLOOR)
    num("sigE", SIG_E)
    num("nViews", VIEWS.size)
    num("nOri", ORI.size)
    num("nBins", NBIN)


def draw_object(ax, obj):
    """Top view of a glint object, sonar at aspect 0 seen from +x (drawn to the right)."""
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-75, 75); ax.set_ylim(-60, 60)
    pts = [(x / MM, y / MM) for x, y, a, n, w, l in obj if not l]
    los = [x for x, y, a, n, w, l in obj if l]
    if los:   # round body
        a = los[0] / MM
        ax.add_patch(plt.Circle((0, 0), a, fill=False, color=INK, lw=1.0))
        for x, y, a2, n, w, l in obj:
            if not l:     # handle
                ax.add_patch(plt.Circle((x / MM - 0, y / MM - 8), 10, fill=False, color=INK, lw=1.0))
    else:
        faces = [(x / MM, y / MM) for x, y, a, n, w, l in obj if w < 20]
        corners = [(x / MM, y / MM) for x, y, a, n, w, l in obj if w >= 20]
        cx = [c[0] for c in corners] + [corners[0][0]]
        cy = [c[1] for c in corners] + [corners[0][1]]
        ax.plot(cx, cy, color=INK, lw=1.0)
    for x, y, a, n, w, l in obj:
        if l:
            ax.plot(x / MM, 0, "o", color=MAGENTA, ms=3)
        else:
            ax.plot(x / MM, y / MM, "o", color=MAGENTA if w < 50 else TEAL, ms=3)
    ax.annotate("", xy=(72, 0), xytext=(52, 0), arrowprops=dict(arrowstyle="<-", color=GREY, lw=0.8))


def fig_step(rng):
    """One run: a mug, first seen from the side without its handle."""
    g = NAMES.index("Mug")
    ori = 120.0         # first view (0 deg) sees the mug at aspect -120 deg: the handle points away
    n, ok, H, log = run("info", g, np.random.default_rng(7), ori=ori, keep=True)
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    ax = axs[0]
    for t, (v, gain) in enumerate(zip(log["views"], log["gains"])):
        if gain is None:
            continue
        col = [TEAL, MAGENTA, AMBER][min(t - 1, 2)]       # view 2 teal, view 3 magenta, as in panel c
        ax.plot(VIEWS, gain, "-o", color=col, ms=3, lw=1.4, label=f"Before view {t + 1}")
        ax.plot(v, gain.max(), "v", color=col, ms=7, mec=INK, mew=0.6, clip_on=False, zorder=5)
    ax.axvline(log["views"][0], color=INK, ls="--", lw=1.0)
    ax.set_xlim(-90, 90); ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_ylim(0, None)
    ax.set_xlabel(r"Viewing angle $\vartheta_v$ ($^\circ$)")
    ax.set_ylabel(r"Information gain $\mathcal{I}$ (bit)")
    ax.set_title("a) Expected Information Gain")
    ax.legend(loc="upper right", **LEG)
    # b) predictions of the two leading classes at the chosen second view, and what was measured
    ax = axs[1]
    v2 = log["views"][1]
    vi = int(np.where(VIEWS == v2)[0][0])
    for cls, col in (("Mug", MAGENTA), ("Can", GREY)):
        ax.plot(RB / MM, TPL[NAMES.index(cls)][tpl_index(v2, ori)], color=col, lw=1.6, label=f"Predicted, {cls.lower()}")
    rr = np.random.default_rng(11)
    e = fingerprint(echo(OBJ["Mug"], v2 - ori))[0] + rr.normal(0, SIG_E, NBIN)
    ax.plot(RB / MM, e, "o", color=INK, ms=3, mfc="none", label="Measured")
    ax.set_xlim(RB[0] / MM, RB[-1] / MM); ax.set_ylim(FLOOR - 10, 24)
    ax.set_yticks([-30, -20, -10, 0])
    ax.set_xlabel("Range offset (mm)")
    ax.set_ylabel("Echo level (dB)")
    ax.set_title(fr"b) Fingerprints at $\vartheta_v = {v2:.0f}^\circ$")
    ax.legend(loc="upper left", ncol=1, **LEG)
    # c) the class belief after each view
    ax = axs[2]
    B = np.array(log["beliefs"])
    x = np.arange(G)
    wbar = 0.8 / len(B)
    cols = [GREY, TEAL, MAGENTA, AMBER]
    for t, pg in enumerate(B):
        ax.bar(x - 0.4 + wbar * (t + 0.5), pg, wbar, color=cols[t % 4] if t < len(B) - 1 else MAGENTA,
               label=f"View {t + 1}")
    ax.axhline(THR, color=INK, ls="--", lw=1.0)
    ax.set_xticks(x); ax.set_xticklabels(NAMES)
    ax.set_ylim(0, 1.32)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Probability of the class")
    ax.set_title("c) Belief After Each View")
    ax.legend(loc="upper center", ncol=3, columnspacing=0.8, handlelength=1.0, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)
    fig.tight_layout(w_pad=1.5)
    print_lines(fig).savefig(FIG / "step.pdf")
    plt.close(fig)
    num("stepOri", ori)
    num("stepNviews", n)
    num("stepViewTwo", v2)
    num("stepGainMax", log["gains"][1].max(), "{:.2f}")
    num("stepGainZero", log["gains"][1][VIEWS.size // 2], "{:.2f}")
    num("stepPmugOne", B[0][g] * 100)
    num("stepPcanOne", B[0][NAMES.index("Can")] * 100)
    num("stepPmugEnd", B[-1][g] * 100)
    num("stepPmugTwo", B[1][g] * 100)
    num("stepGainThree", log["gains"][2].max(), "{:.2f}")
    print("step views", log["views"], "beliefs", np.round(B, 2))


def fig_limits(rng):
    cache = RES / "limits.npz"
    mis = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    if cache.exists():
        d = dict(np.load(cache))
    else:
        d = {}
        for name, sig in (("trust", SIG_E), ("doubt", 2 * SIG_E)):
            wrong, views = [], []
            for m in mis:
                res = [run("info", k % G, rng, sig_m=sig, mis_mm=m) for k in range(150)]
                wrong.append(100 - np.mean([r[1] for r in res]) * 100)
                views.append(np.mean([r[0] for r in res]))
                print(f"  {name} {m} mm: wrong {wrong[-1]:.0f} %, views {views[-1]:.1f}", flush=True)
            d[name + "_wrong"] = np.array(wrong); d[name + "_views"] = np.array(views)
        np.savez(cache, **d)
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.2))
    lab = dict(doubt=r"Model noise $2\sigma_e$", trust=r"Model noise $\sigma_e$")
    col = dict(doubt=MAGENTA, trust=GREY)
    for name in ("doubt", "trust"):
        axs[0].plot(mis, d[name + "_wrong"], "-o", color=col[name], ms=4, lw=1.6, label=lab[name])
        axs[1].plot(mis, d[name + "_views"], "-o", color=col[name], ms=4, lw=1.6, label=lab[name])
    axs[0].axhline(100 - THR * 100, color=INK, ls="--", lw=1.0, label="Promised at most")
    axs[0].set_ylabel("Wrong answers (%)")
    axs[0].set_title("a) Wrong Answers")
    axs[0].set_ylim(0, 60)              # headroom so the legend box stays off the curves
    axs[0].set_yticks([0, 10, 20, 30, 40, 50])
    axs[0].legend(loc="upper left", **LEG)
    axs[1].set_ylabel("Views taken")
    axs[1].set_title("b) Views Taken")
    axs[1].set_ylim(0, None)
    for ax in axs:
        ax.set_xlabel("Predictor error, glint displacement (mm)")
        ax.set_xlim(0, mis[-1])
    fig.tight_layout(w_pad=2.5)
    print_lines(fig).savefig(FIG / "limits.pdf")
    plt.close(fig)
    i = int(np.where(mis == 2.0)[0][0])
    num("misMm", mis[i])
    num("wrongTrust", d["trust_wrong"][i])
    num("wrongDoubt", d["doubt_wrong"][i])
    num("viewsTrust", d["trust_views"][i], "{:.1f}")
    num("viewsDoubt", d["doubt_views"][i], "{:.1f}")
    num("wrongTrustZero", d["trust_wrong"][0])


def main():
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    apply()
    cache = RES / "numbers.json"
    if cache.exists():
        NUM.update(json.loads(cache.read_text()))
    figs = dict(message=fig_message, templates=fig_templates, step=fig_step, limits=fig_limits)
    for name in sys.argv[1:] or figs:
        t0 = time.time()
        figs[name](np.random.default_rng(20))
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)
        cache.write_text(json.dumps(NUM, indent=1))
    L = ["% generated by code/make_figures.py"]
    for n, v in NUM.items():
        L.append("\\newcommand{\\" + n + "}{" + v + "}")
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
