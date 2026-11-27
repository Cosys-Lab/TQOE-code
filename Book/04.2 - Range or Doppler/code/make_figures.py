"""Figures and numbers for book chapter 4.2, "Range or Doppler? Choosing the Call". Writes into figures/.

calls.pdf      instantaneous frequency of the four calls (the multisine as its tones), and the calls in time
amb_<call>.pdf the wideband ambiguity function of one call (range offset x velocity) and its matched-filter output
               at 0, 1 and 5 m/s, one figure per call (CW, LFM, HFM, MS)
summary.pdf    peak level and peak shift against velocity for all calls
tf.pdf         why the hyperbolic sweep is Doppler tolerant: emitted call and echo in time and frequency
numbers.tex    the numbers quoted in tex/chapter.tex

All calls last 2.5 ms, the duration of the eRTIS call of 4.1 and 4.3 (Fable review of Part 2, 2026-11-25), so the
linear and hyperbolic sweeps of sections 3 and 4 are the calls of the worked example of section 6.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]                     # the topic folder (scripts live in code/)
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).parent))
import ambiguity as A  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"
STY = {"CW": dict(color=GREY, lw=1.6), "LFM": dict(color=TEAL, lw=1.8), "HFM": dict(color=MAGENTA, lw=1.8),
       "MS": dict(color=INK, lw=1.4)}
LAB = {"CW": "tone", "LFM": "linear sweep", "HFM": "hyperbolic sweep", "MS": "multisine"}
WIN = {"CW": 700, "LFM": 40, "HFM": 40, "MS": 40}                # half width of the range-offset axis (mm)
NAMES = ("CW", "LFM", "HFM", "MS")
SHOWN = NAMES
CUTV = (0.0, 1.0, 5.0)                                          # velocities of the matched-filter cuts (m/s)
CUTV_OF = {}
T_MS = A.T0 * 1e3                                               # duration of the calls (ms)


def mm(tau):
    return tau * A.C / 2 * 1e3


def v3db(peak, v=A.V):
    """Lowest positive velocity at which the matched-filter peak has dropped by 3 dB (nan if never)."""
    pos = v > 0
    k = np.where(20 * np.log10(peak[pos]) <= -3)[0]
    return float(v[pos][k[0]]) if len(k) else float("nan")


def waveform(nm):
    """The call in the time domain, normalized to its peak."""
    fn, T = A.CALLS[nm]
    t = np.arange(int(T * A.FS)) / A.FS
    x = np.real(fn(t))
    return t, x / np.abs(x).max()


def fig_calls():
    """The four calls: a) and b) instantaneous frequency, c) and d) in the time domain."""
    fig, axs2 = plt.subplots(2, 2, figsize=(7.2, 4.2), gridspec_kw=dict(width_ratios=[1.3, 1], wspace=0.3,
                                                                       hspace=0.5, height_ratios=[1, 0.8]))
    (ax, bx), (cx, dx) = axs2
    for nm in ("CW", "LFM", "HFM"):
        t, f = A.inst_freq(nm)
        ax.plot(t * 1e3, f / 1e3, label=LAB[nm], **STY[nm])
    for f in A.MS_F:                                            # all tones sound for the whole call
        bx.plot([0, T_MS], [f / 1e3] * 2, color=INK, lw=0.25)
    for a_, xl in ((ax, T_MS), (bx, T_MS)):
        a_.set_xlim(0, xl); a_.set_ylim(0, 95)
        a_.set_xlabel("Time $t$ (ms)"); a_.set_ylabel("Frequency $f$ (kHz)")
    ax.legend(loc="upper right", frameon=False, fontsize=9.5, ncols=1, borderaxespad=0.2, labelspacing=0.2)
    ax.set_title("a) CW Tone and Two Sweeps", loc="left", fontsize=9)
    bx.set_title("b) Multisine", loc="left", fontsize=9)
    # c) and d): the same calls in the time domain (the first and the last 0.5 ms of the tone and sweeps, so that
    # both ramps show (Jan, 4.2 v3: "where is tail end? that is also tapered"), and the whole multisine)
    cx.remove()
    c1, c2 = (fig.add_subplot(g) for g in axs2[1, 0].get_subplotspec().subgridspec(1, 2, wspace=0.08))
    for k, nm in enumerate(("CW", "LFM", "HFM")):
        t, x = waveform(nm)
        for a_, z in ((c1, t < 0.5e-3), (c2, t > t[-1] - 0.5e-3)):
            a_.plot(t[z] * 1e3, x[z] - 2.4 * k, color=STY[nm]["color"], lw=0.7)
    for a_, xl, tk in ((c1, (0, 0.5), (0, 0.2, 0.4)), (c2, (T_MS - 0.5, T_MS), (T_MS - 0.4, T_MS - 0.2, T_MS))):
        a_.set_ylim(-6, 1.3); a_.set_xlim(*xl); a_.set_xticks(tk)
    c1.set_yticks([0, -2.4, -4.8]); c1.set_yticklabels(["tone", "linear\nsweep", "hyperbolic\nsweep"])
    c2.set_yticks([]); c1.spines["right"].set_visible(False); c2.spines["left"].set_visible(False)
    d = dict(transform=c1.transAxes, color=INK, clip_on=False, lw=0.8)        # break marks between the two ends
    c1.plot([0.97, 1.03], [-0.03, 0.03], **d)
    c2.plot([-0.03, 0.03], [-0.03, 0.03], **(d | dict(transform=c2.transAxes)))
    c1.set_xlabel("Time $t$ (ms)", x=1.04)
    t, x = waveform("MS")
    dx.plot(t * 1e3, x, color=STY["MS"]["color"], lw=0.4)
    dx.set_xlim(0, T_MS); dx.set_ylim(-1.1, 1.1); dx.set_yticks([]); dx.set_ylabel("Amplitude")
    dx.set_xlabel("Time $t$ (ms)")
    for a_, tt in ((c1, "c) First and Last 0.5 ms, in Time"), (dx, "d) Multisine, in Time")):
        a_.set_title(tt, loc="left", fontsize=9)
    fig.savefig(FIG / "calls.pdf"); plt.close(fig)


def fig_ambiguity(nm, tau, M):
    """One call: its ambiguity function (left) and the matched-filter output at 0, 1 and 5 m/s (right)."""
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1, 1.0], wspace=0.55))
    w = WIN[nm]
    m = np.abs(mm(tau)) <= w
    ax = axs[0]
    im = ax.pcolormesh(mm(tau[m]), A.V, 20 * np.log10(np.maximum(M[:, m], 1e-6)), cmap=CMAP, vmin=-40, vmax=0,
                       shading="auto", rasterized=True)
    ax.grid(False)
    ax.set_xlim(-w, w); ax.set_ylim(A.V[0], A.V[-1])
    ax.set_xlabel(r"Range offset $c\tau/2$ (mm)"); ax.set_ylabel("Velocity $v$ (m/s)")
    ax.set_title("a) Ambiguity Function", loc="left", fontsize=9)
    cb = fig.colorbar(im, ax=ax, pad=0.03, fraction=0.06)
    cb.ax.set_title("dB", fontsize=8)
    ax = axs[1]
    col = STY[nm]["color"]
    cuts = CUTV_OF.get(nm, CUTV)
    if nm in CUTV_OF:                     # velocities between the grid points: compute these cuts directly
        tau_c, M_c = A.ambiguity(nm, v=np.array(cuts))
    for k, (v, ls, c) in enumerate(zip(cuts, ("-", "--", ":"), (col, INK, INK))):
        if nm in CUTV_OF:
            xs, row = mm(tau_c), M_c[k]
        else:
            xs, row = mm(tau), M[np.argmin(abs(A.V - v))]
        ax.plot(xs, 20 * np.log10(np.maximum(row, 1e-6)), color=c, ls=ls, lw=1.6 if v == 0 else 1.1,
                label=f"{v:g} m/s")
    ax.set_xlim(-w, w); ax.set_ylim(-40, 2)
    ax.set_xlabel(r"Range offset $c\tau/2$ (mm)"); ax.set_ylabel(r"Matched filter $|\chi(\tau, v)|$ (dB)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9.5, frameon=False, handlelength=1.8)
    ax.set_title("b) Matched-Filter Output", loc="left", fontsize=9)
    print_lines(fig).savefig(FIG / f"amb_{nm.replace('-', '')}.pdf"); plt.close(fig)


def fig_summary(meas):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.3))
    ax = axs[0]
    for nm in SHOWN:
        ax.plot(A.V, 20 * np.log10(meas[nm]["peak"]), label=LAB[nm], **STY[nm])
    ax.set_xlim(0, 10); ax.set_ylim(-35, 2)
    ax.set_xlabel("Velocity $v$ (m/s)"); ax.set_ylabel("Peak level (dB)")
    ax.legend(loc="lower left", frameon=False, fontsize=9.5, ncols=2, borderaxespad=0.2, columnspacing=1.0)
    ax.set_title("a) Height of the Matched-Filter Peak", loc="left", fontsize=9)
    ax = axs[1]
    for nm in ("LFM", "HFM"):
        ok = 20 * np.log10(meas[nm]["peak"]) > -3                 # only while the peak stays within 3 dB
        ax.plot(A.V[ok], meas[nm]["bias_mm"][ok], label=LAB[nm], **STY[nm])
    vb = A.V[(A.V > 0) & (20 * np.log10(meas["LFM"]["peak"]) <= -3)][0]
    ax.axvline(vb, color=TEAL, lw=0.8, ls="--")
    ax.text(vb + 0.2, 25, "linear sweep\n3 dB down", color=TEAL, fontsize=7, ha="left", va="top")
    nb = 50e3 / (60e3 / A.T0) * 1e3                             # narrowband: shift f_D / k, in mm per m/s
    ax.plot(A.V, nb * A.V, color=INK, lw=0.8, ls=":", label="narrowband")
    ax.set_xlim(0, 10); ax.set_ylim(-2, 28)
    ax.set_xlabel("Velocity $v$ (m/s)"); ax.set_ylabel("Peak shift (mm)")
    ax.legend(loc="lower right", frameon=False, fontsize=9.5, ncols=1, borderaxespad=0.2, labelspacing=0.2)
    ax.set_title("b) Range Shift of the Peak", loc="left", fontsize=9)
    fig.savefig(FIG / "summary.pdf"); plt.close(fig)


def write_numbers(meas):
    L = []

    def cmd(name, val):
        L.append("\\newcommand{\\" + name + "}{" + val + "}")
    keys = {"CW": "Cw", "LFM": "Lfm", "HFM": "Hfm", "MS": "Ms"}
    i1, i2, i5, i10 = (np.argmin(abs(A.V - x)) for x in (1, 2, 5, 10))
    for nm, k in keys.items():
        m = meas[nm]
        cmd("res" + k, f"{m['res_mm']:.1f}" if m["res_mm"] < 10 else f"{m['res_mm']:.0f}")
        cmd("vthree" + k, f"{v3db(m['peak']):.1f}" if not np.isnan(v3db(m["peak"])) else "above 10")
        cmd("lossfive" + k, f"{-20 * np.log10(m['peak'][i5]):.1f}")
        cmd("lossten" + k, f"{-20 * np.log10(m['peak'][i10]):.1f}")
        cmd("lossone" + k, f"{-20 * np.log10(m['peak'][i1]):.1f}")
        cmd("losstwo" + k, f"{-20 * np.log10(m['peak'][i2]):.1f}")
        cmd("biasone" + k, f"{m['bias_mm'][i1]:.1f}")
        cmd("biasfive" + k, f"{m['bias_mm'][i5]:.1f}")
    # width of the LFM peak at 5 m/s: the smeared peak has ripples that dip below -3 dB inside it, so its width is the
    # extent of all samples within 3 dB of its maximum (not the main-lobe width3() of the peak at rest)
    tau, M = meas["LFM"]["amb"]
    a = M[i5]; ab = np.where(a >= a.max() * 10 ** (-3 / 20))[0]
    cmd("widthfiveLfm", f"{mm(tau[ab[-1]] - tau[ab[0]]):.0f}")
    cmd("etaFive", f"{(A.C + 5) / (A.C - 5):.4f}")
    cmd("cwShiftOne", f"{2 / A.C * 50e3:.0f}")                         # Doppler shift of the 50 kHz tone at 1 m/s
    # the multisine: its -3 dB velocity on a finer grid, its tones and its crest factor
    vf = np.linspace(0, 1.5, 61)
    _, Mf = A.ambiguity("MS", v=vf)
    cmd("vthreeMsFine", f"{vf[np.argmax(20 * np.log10(Mf.max(1)) <= -3)]:.2f}")
    cmd("nMs", f"{len(A.MS_F)}")
    tau, M = meas["MS"]["amb"]                                  # highest sidelobe at 0 m/s, outside the main lobe
    a0 = M[np.argmin(abs(A.V))]
    j = a0.argmax()                                             # the main lobe ends at the first minimum on each side
    r = j + np.argmax(np.diff(a0[j:]) > 0)
    l = j - np.argmax(np.diff(a0[:j + 1][::-1]) > 0)
    out = np.ones(len(a0), bool); out[l:r + 1] = False
    cmd("sideMs", f"{-20 * np.log10(a0[out].max()):.0f}")
    cmd("dfMs", f"{A.MS_F[1] - A.MS_F[0]:.0f}")
    # crest factor: peak over the rms inside the ramps, at the eRTIS rate of 450 kHz, as in 4.3 (same call)
    t = np.arange(int(A.MS_T * 450e3)) / 450e3
    core = (t > 0.05 * A.MS_T) & (t < 0.95 * A.MS_T)
    for nm, k in (("MS", "Ms"), ("LFM", "Lfm")):
        x = np.real(A.CALLS[nm][0](t))
        cmd("crest" + k, f"{20 * np.log10(np.abs(x).max() / np.sqrt(np.mean(x[core] ** 2))):.1f}")
    worked_numbers(cmd)
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")


ERTIS = dict(f0=80e3, f1=20e3, T=2.5e-3)                        # the eRTIS call (hyperbolic)


def fig_tf():
    """Instantaneous frequency of the emitted call and of the echo of a fast reflector (30 m/s, exaggerated so that the
    effect is visible), compressed about the start of the call. Hyperbolic: the echo is the call shifted in time.
    Linear: every frequency is shifted by a different amount."""
    v = 30.0
    eta = (A.C + v) / (A.C - v)
    f0, f1, T = ERTIS["f0"], ERTIS["f1"], ERTIS["T"]
    t = np.linspace(0, T, 400)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.28))
    for ax, kind in zip(axs, ("HFM", "LFM")):
        if kind == "HFM":
            b = (1 / f1 - 1 / f0) / T
            f = lambda tt: f0 / (1 + b * f0 * tt)
            shift = (1 - 1 / eta) / (b * f0)
        else:
            k = (f1 - f0) / T
            f = lambda tt: f0 + k * tt
        te = t / eta                                             # the echo: frequency eta f(t) at time t / eta
        ax.plot(t * 1e3, f(t) / 1e3, color=GREY, lw=1.8, label="emitted")
        ax.plot(te * 1e3, eta * f(t) / 1e3, color=MAGENTA if kind == "HFM" else TEAL, lw=1.8, ls="--",
                label="echo, 30 m/s")
        if kind == "HFM":                                        # the same hyperbola, shifted later by `shift`
            ts = np.linspace(0, T / eta, 400)
            ax.plot(ts * 1e3, f(ts - shift) / 1e3, color=INK, lw=0.9, ls=":", label="emitted, shifted later")
        ax.set_xlim(-0.2, 2.6); ax.set_ylim(15, 95)
        ax.set_xlabel("Time $t$ (ms)"); ax.set_ylabel("Frequency $f$ (kHz)")
        ax.legend(loc="upper right", frameon=False, fontsize=9.5, ncols=1, borderaxespad=0.2, labelspacing=0.2)
        ax.set_title(("a) Hyperbolic Sweep" if kind == "HFM" else "b) Linear Sweep"), loc="left", fontsize=9)
    print_lines(fig).savefig(FIG / "tf.pdf"); plt.close(fig)


def worked_numbers(cmd):
    """The eRTIS call (and a linear sweep over the same band) for a robot at 1 m/s and a bat at 5 m/s."""
    f0, f1, T = ERTIS["f0"], ERTIS["f1"], ERTIS["T"]
    A.CALLS["HFMe"] = (lambda tt: A.hfm(tt, f0, f1, T), T)
    A.CALLS["LFMe"] = (lambda tt: A.lfm(tt, f0, f1, T), T)
    vv = np.array([0.0, 1.0, 5.0])
    b = (1 / f1 - 1 / f0) / T
    for nm, key in (("HFMe", "He"), ("LFMe", "Le")):
        tau, M = A.ambiguity(nm, v=vv)
        m = A.measures(nm, tau, M, v=vv)
        cmd("res" + key, f"{m['res_mm']:.1f}")
        for i, tag in ((1, "One"), (2, "Five")):
            cmd("loss" + tag + key, f"{max(0.0, -20 * np.log10(m['peak'][i])):.1f}")
            cmd("shift" + tag + key, f"{m['bias_mm'][i]:.1f}")
    for v, tag in ((1.0, "One"), (5.0, "Five")):
        eta = (A.C + v) / (A.C - v)
        if tag == "One":                                         # \etaFive is already written by write_numbers
            cmd("eta" + tag, f"{eta:.4f}")
        cmd("dfTop" + tag, f"{(eta - 1) * f0:.0f}")
        cmd("dfBot" + tag, f"{(eta - 1) * f1:.0f}")
        d = (1 - 1 / eta) / (b * f0)
        cmd("hfmShiftUs" + tag, f"{d * 1e6:.1f}")
        cmd("hfmShiftMm" + tag, f"{d * A.C / 2 * 1e3:.1f}")
        cmd("midMm" + tag, f"{(eta - 1) * T / 2 * A.C / 2 * 1e3:.1f}")
        spread = 2 * (eta - 1) * T
        cmd("lfmSpreadUs" + tag, f"{spread * 1e6:.0f}")
        cmd("lfmSpreadMm" + tag, f"{spread * A.C / 2 * 1e3:.0f}")


def main():
    apply()
    FIG.mkdir(exist_ok=True)
    amb, meas = {}, {}
    for nm in NAMES:
        tau, M = A.ambiguity(nm)
        amb[nm] = (tau, M)
        meas[nm] = A.measures(nm, tau, M)
        meas[nm]["amb"] = (tau, M)
        fig_ambiguity(nm, tau, M)
    fig_calls()
    fig_summary(meas)
    write_numbers(meas)
    fig_tf()


if __name__ == "__main__":
    main()
