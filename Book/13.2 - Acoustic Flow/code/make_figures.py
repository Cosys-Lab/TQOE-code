"""Acoustic flow in 2D: how the echo of a static point moves in sensor space (range r, bearing = azimuth theta) when
the sensor moves with forward speed v and turn rate Omega (theta and Omega positive to the left, counterclockwise).
The note writes the turn rate as gamma-dot, the rate of the heading (yaw) gamma, the code calls it om, and the
heading h. In this docstring, Omega stands for gamma-dot.

    dr/dt     = -v cos(theta)
    dtheta/dt =  v sin(theta) / r - Omega

Derivation: in the sensor frame (x forward, y left), a static point at (x, y) = r (cos theta, sin theta) moves with
dx/dt = -v + Omega y and dy/dt = -Omega x. Then r dr/dt = x dx/dt + y dy/dt = -v x and
r^2 dtheta/dt = x dy/dt - y dx/dt = v y - Omega r^2.

The script makes the figures. Also: the offset mount (sensor a distance b ahead of
the center of rotation, the note's b, the code's d),
    dr/dt = -v cos(theta) - Omega b sin(theta),   dtheta/dt = (v sin(theta) - Omega b cos(theta)) / r - Omega,
the time to contact T_c and the collision corridor, estimating (v, Omega) from the flow of Q echoes by least squares
(with and without a wall echo among them, a wall echo has dtheta/dt = -Omega, no parallax term).
Writes figures/flow.pdf, ttc.pdf, ego.pdf and figures/numbers.tex (run by tools/build.py).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402

FIG = HERE / "figures"
INK = "#252D32"
FOV = np.pi / 2


def flow(r, th, v, om, d=0.0):
    """Flow of a static point; d = distance of the sensor ahead of the center of rotation."""
    return -v * np.cos(th) - om * d * np.sin(th), (v * np.sin(th) - om * d * np.cos(th)) / r - om


def wall_flow(r, th, v, om, d=0.0):
    """Flow of a specular wall echo (from the foot of the perpendicular): same range rate as a point at that place,
    but the bearing (the wall normal in the sensor frame) only turns with the sensor."""
    return -v * np.cos(th) - om * d * np.sin(th), -om + 0 * r


def sensor(ax, p, heading, L=0.4):
    """The sonar triad: position (dot), pointing direction x (magenta) and its left y (teal)."""
    p = np.asarray(p, float)
    fwd = np.array([np.cos(heading), np.sin(heading)]); left = np.array([-fwd[1], fwd[0]])
    for vec, col in [(fwd, MAGENTA), (left, TEAL)]:
        ax.annotate("", p + L * vec, p, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.5, shrinkA=0, shrinkB=0,
                                                        mutation_scale=9), zorder=8)
    ax.plot(*p, "o", color=INK, ms=4, mec="white", mew=0.8, zorder=9)


def fig_flow():
    th = np.radians(np.linspace(-88, 88, 45)); r = np.linspace(0.3, 5.0, 40)
    TH, RR = np.meshgrid(th, r)
    cases = [("a) Driving Straight, $v$ = 1 m/s", 1.0, 0.0), ("b) Turning, $\\dot\\gamma = 30^\\circ$/s", 0.0,
                                                                np.radians(30)),
             ("c) Both, $v$ = 1 m/s, $\\dot\\gamma = 20^\\circ$/s", 1.0, np.radians(20))]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.3), sharey=True, gridspec_kw=dict(wspace=0.1))
    for ax, (title, v, om) in zip(axs, cases):
        dr, dth = flow(RR, TH, v, om)
        U, V = np.degrees(dth), dr                        # deg/s and m/s, in the plot's own units
        ax.streamplot(np.degrees(th), r, U, V, color=GREY, density=0.9, linewidth=0.8, arrowsize=0.8)
        if v and not om:
            for d in (0.25, 0.5, 1.0, 2.0):
                t = np.radians(np.linspace(1, 88, 300)); rr = d / np.sin(t)
                m = rr <= 5
                for sgn in (1, -1):
                    ax.plot(sgn * np.degrees(t[m]), rr[m], color=MAGENTA, lw=1.0, ls="--")
            for d in (0.25, 0.5, 1.0, 2.0):
                ax.text(88, d - 0.04, f"{d:g} m", fontsize=7, color=MAGENTA, ha="right",
                        va="top", bbox=dict(fc="white", ec="none", pad=0.4))
        ax.set_xlim(-90, 90); ax.set_ylim(0, 5); ax.set_xticks([-60, -30, 0, 30, 60])
        ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)"); ax.set_title(title, loc="left", fontsize=8.5)
        ax.grid(True)
    axs[0].set_ylabel("Range $r$ (m)")
    fig.savefig(FIG / "flow.pdf"); plt.close(fig)


def fig_ttc():
    """a) Time to contact and the collision corridor in sensor space, b) time to contact over time."""
    th = np.radians(np.linspace(-89.5, 89.5, 721)); r = np.linspace(0.05, 5.0, 400)
    TH, RR = np.meshgrid(th, r)
    v, half = 1.0, 0.3
    tau = RR / (v * np.cos(TH))
    fig = plt.figure(figsize=(7.2, 3.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.1], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    corr = np.abs(RR * np.sin(TH)) < half
    ax.contourf(np.degrees(TH), RR, corr, levels=[0.5, 1.5], colors=[MAGENTA], alpha=0.15)
    cs = ax.contour(np.degrees(TH), RR, tau, levels=[1, 2, 3, 4], colors=[INK], linewidths=0.9)
    for tv in (1, 2, 3, 4):                                       # label each contour where it crosses -25 deg
        ax.text(-25, tv * np.cos(np.radians(25)) + 0.08, f"{tv} s", fontsize=7, ha="center", va="bottom",
                bbox=dict(fc="white", ec="none", pad=0.3))
    ax.text(0, 4.6, "collision corridor", color=MAGENTA, fontsize=8, ha="center",
            bbox=dict(fc="white", ec="none", pad=0.5))
    ax.set_xlim(-90, 90); ax.set_ylim(0, 5); ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_xlabel(r"Azimuth $\theta$ ($^\circ$)"); ax.set_ylabel("Range $r$ (m)")
    ax.set_title("a) Time to Contact, $v$ = 1 m/s", loc="left", fontsize=9); ax.grid(True)
    ax = fig.add_subplot(gs[1])
    t = np.linspace(0, 5, 501)
    for lat, col, lab in [(0.0, MAGENTA, "straight ahead"), (0.3, TEAL, "0.3 m aside"),
                          (1.0, AMBER, "1 m aside")]:
        x = 5.0 - v * t; rr = np.hypot(x, lat); thh = np.arctan2(lat, x)
        tt = np.where(np.abs(thh) < np.radians(89), rr / (v * np.cos(thh)), np.nan)
        ax.plot(t, tt, color=col, lw=1.8, label=lab)
    ax.plot(t, 5 - t, color=INK, lw=1.4, ls=":", zorder=5, label="time left")
    ax.set_xlim(0, 5); ax.set_ylim(0, 6)
    ax.set_xlabel("Time $t$ (s)"); ax.set_ylabel(r"Time to contact $T_{\mathrm{tc}}$ (s)")
    ax.legend(loc="lower left", fontsize=9.5, frameon=True, framealpha=1, edgecolor="none")
    ax.set_title("b) Approaching Three Points 5 m Ahead", loc="left", fontsize=9); ax.grid(True)
    print_lines(fig).savefig(FIG / "ttc.pdf"); plt.close(fig)


def ego_trial(rng, n, v, om, d, dt=0.1, sr=0.003, st=np.radians(0.5), wall=False):
    """Estimate (v, Omega) from the flow of n = Q static points (and optionally one wall echo), measured at two calls dt
    apart with range noise sr and bearing noise st. Weighted least squares on the linear flow equations."""
    r = rng.uniform(0.5, 5.0, n); th = rng.uniform(-np.radians(80), np.radians(80), n)
    dr, dth = flow(r, th, v, om, d)
    kinds = [False] * n
    if wall:
        r = np.r_[r, 1.0]; th = np.r_[th, np.radians(90)]
        a, b = wall_flow(1.0, np.radians(90), v, om, d); dr = np.r_[dr, a]; dth = np.r_[dth, b]
    m = len(r)
    ndr = dr + rng.normal(0, np.sqrt(2) * sr / dt, m); ndth = dth + rng.normal(0, np.sqrt(2) * st / dt, m)
    # rows: dr = [-cos th, -b sin th] [v, Omega],  dth = [sin th / r, -(1 + b cos th / r)] [v, Omega], b = d here
    A = np.r_[np.c_[-np.cos(th), -d * np.sin(th)] / (np.sqrt(2) * sr / dt),
              np.c_[np.sin(th) / r, -(1 + d * np.cos(th) / r)] / (np.sqrt(2) * st / dt)]
    y = np.r_[ndr / (np.sqrt(2) * sr / dt), ndth / (np.sqrt(2) * st / dt)]
    return np.linalg.lstsq(A, y, rcond=None)[0]


def fig_ego(v=0.8, om=np.radians(15), d=0.2, trials=2000):
    rng = np.random.default_rng(7)
    ns = [2, 3, 5, 10, 20, 50]
    out = {}
    for wall in (False, True):
        ev, eo, bv, bo = [], [], [], []
        for n in ns:
            est = np.array([ego_trial(rng, n, v, om, d, wall=wall) for _ in range(trials)])
            ev.append(np.sqrt(np.mean((est[:, 0] - v) ** 2))); eo.append(np.degrees(np.sqrt(np.mean((est[:, 1] - om) ** 2))))
            bv.append(np.mean(est[:, 0]) - v); bo.append(np.degrees(np.mean(est[:, 1]) - om))
        out[wall] = (np.array(ev), np.array(eo), np.array(bv), np.array(bo))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.32))
    for ax, k, lab, unit in [(axs[0], 0, "Speed $v$", "RMS error (m/s)"), (axs[1], 1, r"Turn Rate $\dot\gamma$",
                                                                           r"RMS error ($^\circ$/s)")]:
        ax.plot(ns, out[False][k], "o-", color=MAGENTA, lw=1.6, ms=4, label="static points only")
        ax.plot(ns, out[True][k], "s--", color=TEAL, lw=1.4, ms=4, label="plus one wall echo")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.xaxis.set_minor_formatter(plt.NullFormatter()); ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns])
        ax.set_xlabel("Number of point echoes $N_q$"); ax.set_ylabel(unit)
        ax.set_title(f"{'ab'[k]}) Estimating the {lab}", loc="left", fontsize=9); ax.grid(True, which="both")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=2,
               fontsize=9.5, frameon=False)
    print_lines(fig).savefig(FIG / "ego.pdf"); plt.close(fig)
    return ns, out


def write_numbers():
    # worked examples for the text
    L = []
    # a point 5 m ahead and 1 m to the side, v = 1 m/s: bearing rate and time to contact
    r0, th0 = np.hypot(5, 1), np.arctan2(1, 5)
    dr, dth = flow(r0, th0, 1.0, 0.0)
    L += [r"\newcommand{\exThetaDot}{" + f"{np.degrees(dth):.1f}" + "}",
          r"\newcommand{\exTau}{" + f"{r0 / -dr:.2f}" + "}", r"\newcommand{\exR}{" + f"{r0:.2f}" + "}",
          r"\newcommand{\exTheta}{" + f"{np.degrees(th0):.1f}" + "}"]
    # the same at 1 m to the side but 1.4 m ahead: faster
    r1, th1 = np.hypot(1.4, 1), np.arctan2(1, 1.4)
    L += [r"\newcommand{\exThetaDotNear}{" + f"{np.degrees(flow(r1, th1, 1.0, 0.0)[1]):.0f}" + "}"]
    # wall paragraph: a point 1 m straight to the left, v = 1 m/s, no turn (the wall echo there does not move)
    L += [r"\newcommand{\wallPointRate}{" + f"{abs(np.degrees(flow(1.0, np.radians(90), 1.0, 0.0)[1])):.0f}" + "}"]
    # offset mount: a point straight to the left at 1 m, v = 1 m/s, Omega = 30 deg/s, b = 0.2 m
    o = np.radians(30)
    L += [r"\newcommand{\offRdot}{" + f"{flow(1.0, np.radians(90), 1.0, o, 0.2)[0]:.2f}" + "}",
          r"\newcommand{\offRdotZero}{" + f"{round(flow(1.0, np.radians(90), 1.0, o, 0.0)[0], 2) + 0.0:.2f}" + "}"]
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")


def fig_corridor(v=0.5, pings=(0.0, 1.0, 2.0)):
    """Simulated 2D energyscapes of a sensor driving along a corridor: rough walls (scatterers every 0.2 m) at
    y = +-1 m and two poles. Each scatterer is drawn as a PSF blob in (azimuth, range), 3 cm in range and a main lobe
    of 4 deg / cos(theta) in azimuth, with an amplitude falling as 1/r^2. The last panel overlays the three pings."""
    rng = np.random.default_rng(4)
    xs = np.arange(0.4, 6.0, 0.5)
    pts = [(x + rng.uniform(-0.05, 0.05), s * 1.0, 0.5) for x in xs for s in (1, -1)]
    pts += [(2.2, 0.35, 1.0), (3.4, -0.5, 1.0)]                               # two poles
    pts = np.array(pts)
    th_ax = np.linspace(-60, 60, 361)
    r_ax = np.linspace(0.3, 4.0, 500)
    TH, R = np.meshgrid(th_ax, r_ax)
    fig, axs = plt.subplots(1, 4, figsize=(9.2, 3.0), sharey=True, gridspec_kw=dict(wspace=0.08))
    tracks = []
    for k, tp in enumerate(pings):
        x = pts[:, 0] - v * tp
        r = np.hypot(x, pts[:, 1])
        th = np.degrees(np.arctan2(pts[:, 1], x))
        ok = (x > 0) & (np.abs(th) < 60) & (r < 4.0)
        E = np.zeros_like(TH)
        for ri, ti, ai in zip(r[ok], th[ok], pts[ok, 2]):
            w = 4.0 / np.cos(np.radians(ti))
            E += ai / ri ** 2 * np.exp(-0.5 * ((R - ri) / 0.03) ** 2 - 0.5 * ((TH - ti) / (w / 2.355)) ** 2)
        tracks.append((r, th, ok))
        D = 10 * np.log10(E / E.max() + 1e-6)
        a = axs[k]
        a.pcolormesh(TH, R, D, cmap=CMAP, vmin=-30, vmax=0, shading="auto", rasterized=True)
        thl = np.radians(np.linspace(-60, 60, 400))
        for di in np.linspace(-1.5, 1.5, 13):                                 # flow lines r sin(theta) = const
            with np.errstate(divide="ignore"):
                rl = di / np.sin(thl)
            m = (rl > 0.3) & (rl < 4.0)
            a.plot(np.degrees(thl[m]), rl[m], color="w", lw=0.5, alpha=0.35)
        if k > 0:                                                             # how far each echo moved since the last ping
            r0, th0, ok0 = tracks[k - 1]
            for j in np.flatnonzero(ok0 & ok):
                a.annotate("", xy=(th[j], r[j]), xytext=(th0[j], r0[j]),
                           arrowprops=dict(arrowstyle="->", color="w", lw=0.8, shrinkA=0, shrinkB=2))
        a.set_title(f"{'abc'[k]}) Ping at {tp:.0f} s", loc="left", fontsize=10)
        a.set_xlabel(r"Azimuth $\theta$ ($^\circ$)")
        a.set_xticks([-45, 0, 45]); a.set_xticklabels(["$-45$", "0", "45"])
    axs[0].set_ylabel("Range $r$ (m)")
    a = axs[3]
    cols = (GREY, TEAL, MAGENTA)
    allok = tracks[0][2] & tracks[1][2] & tracks[2][2]
    for j in np.flatnonzero(allok)[::3]:                                      # every other scatterer: its track
        a.annotate("", xy=(tracks[2][1][j], tracks[2][0][j]), xytext=(tracks[0][1][j], tracks[0][0][j]),
                   arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.9))
    for (r, th, ok), c, tp in zip(tracks, cols, pings):
        a.plot(th[ok], r[ok], "o", color=c, ms=2.6, label=f"{tp:.0f} s")
    d = np.linspace(-1.5, 1.5, 13)
    thl = np.radians(np.linspace(-60, 60, 400))
    for di in d:                                                              # flow lines r sin(theta) = const
        with np.errstate(divide="ignore"):
            rl = di / np.sin(thl)
        m = (rl > 0.3) & (rl < 4.0)
        a.plot(np.degrees(thl[m]), rl[m], color=INK, lw=0.4, alpha=0.5)
    a.set_title("d) Three Pings and Flow Lines", loc="left", fontsize=10)
    a.set_xlabel(r"Azimuth $\theta$ ($^\circ$)")
    a.set_xticks([-45, 0, 45]); a.set_xticklabels(["$-45$", "0", "45"])
    a.set_xlim(-60, 60); a.set_ylim(0.3, 4.0)
    a.legend(loc="lower center", frameon=True, fontsize=8, handletextpad=0.2, ncol=3, columnspacing=0.6)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.9, bottom=0.17)
    print_lines(fig).savefig(FIG / "corridor.pdf"); plt.close(fig)


def main():
    apply()
    FIG.mkdir(exist_ok=True)
    fig_flow()
    fig_corridor()
    write_numbers()
    fig_ttc()
    ns, out = fig_ego()
    ix = {n: i for i, n in enumerate(ns)}
    L = [r"\newcommand{\egoVthree}{" + f"{out[False][0][ix[3]] * 100:.1f}" + "}",
         r"\newcommand{\egoOthree}{" + f"{out[False][1][ix[3]]:.1f}" + "}",
         r"\newcommand{\egoVtwenty}{" + f"{out[False][0][ix[20]] * 100:.1f}" + "}",
         r"\newcommand{\egoOtwenty}{" + f"{out[False][1][ix[20]]:.2f}" + "}",
         r"\newcommand{\egoWallBiasVthree}{" + f"{out[True][2][ix[3]] * 100:.0f}" + "}",
         r"\newcommand{\egoWallVtwenty}{" + f"{out[True][0][ix[20]] * 100:.1f}" + "}",
         r"\newcommand{\egoWallBiasOthree}{" + f"{out[True][3][ix[3]]:.1f}" + "}",
         r"\newcommand{\egoWallBiasOtwenty}{" + f"{out[True][3][ix[20]]:.1f}" + "}"]
    with open(FIG / "numbers.tex", "a") as fh:
        fh.write("\n".join(L) + "\n")
    print((FIG / "numbers.tex").read_text())


if __name__ == "__main__":
    main()
