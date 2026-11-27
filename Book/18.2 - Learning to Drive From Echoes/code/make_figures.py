"""Figures and numbers for book chapter 19.2, "Learning to Drive From Echoes". Writes figures/*.pdf and
figures/numbers.tex.

Behavioral cloning of the layered corridor controller of 13.3. The world, the sensor models and the teacher (the full
stack CA + OA + RCF + FLOW) are those of 13.3, copied into corridor_sim.py. Built up from simple to complex:
  1. the ideal sensor, a corridor 2 m wide with a pole, demonstrations of the teacher from the centerline only,
  2. demonstrations from random starting poses (recovery data, as in Dellafaille et al. 2020),
  3. DAgger: the student drives, the teacher labels the states the student visits,
  4. a corner it never saw (numbers only),
  5. the eRTIS energyscape (broadband 20 to 80 kHz bearing PSF, noise, thresholds) at 25 dB SNR (numbers only).

The student is a small multilayer perceptron (numpy, trained with Adam on the CPU), reading a pooled, log-compressed
energyscape and returning a speed and a turn rate. Monte Carlo results are cached in results/.
"""
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")      # small matrices: one BLAS thread is much faster than many
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
sys.path.insert(0, str(HERE / "code"))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, print_lines  # noqa: E402
import corridor_sim as cs  # noqa: E402
from corridor_sim import (DT, GDOT_MAX, INK, LEG, PING_EVERY, RG, TG, V_IN, Layered, cached, collides,  # noqa: E402
                          corridor, draw_walls, echoes, energyscape, l_corner, lateral_stats, sensor_space_axes)

FIG = HERE / "figures"
cs.CACHE_VERSION = 3          # the cache of this note (results/), independent of 13.3
NUM = {}
TEACHER = ("CA", "OA", "RCF", "FLOW")


def num(name, value, fmt="{:.0f}"):
    NUM[name] = fmt.format(value)


# ------------------------------------------------------------------ the observation: a pooled energyscape
R_EDGES = np.arange(RG[0], RG[-1] + 0.25, 0.25)                 # 25 cm range bins
NRB = len(R_EDGES) - 1
TB = 7                                                          # 7 azimuth cells of 2 deg = 14 deg
NTB = len(TG) // TB
RI = np.clip(np.digitize(RG, R_EDGES) - 1, 0, NRB - 1)
R_MID = 0.5 * (R_EDGES[1:] + R_EDGES[:-1])
T_MID = TG[:NTB * TB].reshape(NTB, TB).mean(1)
N_IN = NRB * NTB


def observe(P):
    """z_t: the maximum of P~ in cells of 25 cm by 14 deg, compressed as log10(1 + P~), flattened [N_IN]."""
    Q = P[:, :NTB * TB].reshape(len(RG), NTB, TB).max(2)
    O = np.zeros((NRB, NTB))
    np.maximum.at(O, RI, Q)
    return np.log10(1.0 + O).ravel()


# ------------------------------------------------------------------ the student: a small MLP
class MLP:
    """o [N_IN] -> tanh(H) -> tanh(H) -> a = [v / V_IN, gdot / GDOT_MAX]. Trained by Adam on the squared error."""

    def __init__(self, sizes=(N_IN, 64, 64, 2), seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.standard_normal((a, b)) / np.sqrt(a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    @property
    def n_params(self):
        return sum(W.size + b.size for W, b in zip(self.W, self.b))

    def forward(self, X):
        hs = [X]
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            z = hs[-1] @ W + b
            hs.append(np.tanh(z) if k < len(self.W) - 1 else z)
        return hs

    def __call__(self, X):
        return self.forward(X)[-1]

    def grad_input(self, X, out=1):
        """d a_out / d o for every row of X (the sensitivity map)."""
        hs = self.forward(X)
        g = np.zeros((len(X), self.W[-1].shape[1]))
        g[:, out] = 1.0
        for k in range(len(self.W) - 1, -1, -1):
            g = g @ self.W[k].T
            if k > 0:
                g = g * (1 - hs[k] ** 2)
        return g

    def fit(self, X, Y, epochs=40, batch=256, lr=2e-3, seed=0):
        rng = np.random.default_rng(seed)
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        step = 0
        for _ in range(epochs):
            idx = rng.permutation(len(X))
            for s in range(0, len(X), batch):
                j = idx[s:s + batch]
                hs = self.forward(X[j])
                g = 2 * (hs[-1] - Y[j]) / len(j)
                gW, gb = [None] * len(self.W), [None] * len(self.W)
                for k in range(len(self.W) - 1, -1, -1):
                    gW[k] = hs[k].T @ g
                    gb[k] = g.sum(0)
                    if k > 0:
                        g = (g @ self.W[k].T) * (1 - hs[k] ** 2)
                step += 1
                for i, (p, gp) in enumerate(zip(params, gW + gb)):
                    m[i] = 0.9 * m[i] + 0.1 * gp
                    v[i] = 0.999 * v[i] + 0.001 * gp ** 2
                    p -= lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
        return self


class Student:
    """The learned policy with the interface of Layered.command."""

    def __init__(self, net):
        self.net = net

    def command(self, P, v_in, g_in):
        a = self.net(observe(P)[None])[0]
        return float(np.clip(a[0], 0.0, 1.0)) * v_in, float(a[1]) * GDOT_MAX + g_in, "NN"


# ------------------------------------------------------------------ driving, with the teacher labeling every ping
def drive(world, policy, pose0, done, sensor="ideal", snr_db=60.0, seed=0, t_max=80.0):
    """As run() of 13.3, but also records the observation z_t, the teacher's label a*_t and the pose x_t at every
    ping. The teacher keeps its own state (the CA turn direction) while the policy drives."""
    rng = np.random.default_rng(seed)
    teacher = Layered(TEACHER)
    pose = np.array(pose0, float)
    v = gd = v_cmd = gd_cmd = 0.0
    poses, obs, lab, xs, acts, lays = [pose.copy()], [], [], [], [], []
    hit = False
    for k in range(int(t_max / DT)):
        if k % PING_EVERY == 0:
            P = energyscape(*echoes(world, pose), sensor=sensor, snr_db=snr_db, rng=rng)
            vt, gt, lt = teacher.command(P, V_IN, 0.0)
            if policy is None:
                v_cmd, gd_cmd = vt, gt
            else:
                v_cmd, gd_cmd, _ = policy.command(P, V_IN, 0.0)
            gd_cmd = float(np.clip(gd_cmd, -GDOT_MAX, GDOT_MAX))
            obs.append(observe(P))
            lab.append((vt / V_IN, np.clip(gt, -GDOT_MAX, GDOT_MAX) / GDOT_MAX))
            acts.append((v_cmd / V_IN, gd_cmd / GDOT_MAX))
            xs.append(pose.copy())
            lays.append(lt)
        v += np.clip(v_cmd - v, -cs.ACC_V * DT, cs.ACC_V * DT)
        gd += np.clip(gd_cmd - gd, -cs.ACC_G * DT, cs.ACC_G * DT)
        pose = pose + DT * np.array([v * np.cos(pose[2]), v * np.sin(pose[2]), gd])
        poses.append(pose.copy())
        if collides(world, pose):
            hit = True
            break
        if done(pose):
            break
    return dict(poses=np.array(poses)[::5], obs=np.array(obs, np.float32), lab=np.array(lab), x=np.array(xs),
                act=np.array(acts), layers=lays, hit=hit)


def corridor_done(p):
    return p[0] > 22.0 or abs(p[1]) > 3


def start(rng, mode):
    """Starting pose x_0 = (x_w, y_w, gamma): on the centerline, or random as in 14.3 (+-0.5 m, +-20 deg)."""
    if mode == "center":
        return (0.0, 0.0, 0.0)
    return (0.0, rng.uniform(-0.5, 0.5), np.radians(rng.uniform(-20, 20)))


def episodes(policy, n, seed0, mode="random", sensor="ideal", snr_db=60.0, keep_obs=True, world="corridor"):
    out = []
    for k in range(n):
        rng = np.random.default_rng(seed0 + k)
        if world == "corridor":
            w, done = corridor(rng), corridor_done
        else:
            w, done = l_corner(rng), (lambda p: p[1] > 7)
        r = drive(w, policy, start(rng, mode), done, sensor=sensor, snr_db=snr_db, seed=seed0 + k)
        if not keep_obs:
            r.pop("obs")
        out.append(r)
    return out


def dataset(runs):
    return np.concatenate([r["obs"] for r in runs]), np.concatenate([r["lab"] for r in runs])


def train(runs, seed=0):
    X, Y = dataset(runs)
    return MLP(seed=seed).fit(X, Y, seed=seed)


def score(runs):
    ys, hits, reached = lateral_stats(runs)
    rms = 100 * np.sqrt(np.mean(ys ** 2)) if len(ys) else np.nan
    return dict(rms=rms, hits=hits, reached=reached, n=len(runs), ys=ys)


# ------------------------------------------------------------------ the experiments (cached)
N_DEMO = 20          # demonstrations per data set
N_TEST = 40          # test runs, the same worlds and starts as Fig. 1 of 13.3 (seeds 1000 + k)
N_DAGGER = 4         # DAgger iterations
N_ROLL = 10          # student runs per DAgger iteration
SEED_TEST = 1000


def experiments(sensor="ideal", snr_db=60.0, tag="ideal"):
    """Teacher, clone from centerline demos, clone from random-start demos, DAgger. Returns test runs and the
    learning curve."""
    def go():
        t0 = time.time()
        demo_c = episodes(None, N_DEMO, 5000, "center", sensor, snr_db)
        demo_r = episodes(None, N_DEMO, 6000, "random", sensor, snr_db)
        nets = {"center": train(demo_c), "random": train(demo_r)}
        # DAgger, starting from the centerline demonstrations
        data, net, curve = list(demo_c), nets["center"], []
        for it in range(N_DAGGER + 1):
            if it > 0:
                roll = episodes(Student(net), N_ROLL, 7000 + 100 * it, "random", sensor, snr_db)
                data += roll
                net = train(data, seed=it)
            X, Y = dataset(data)
            val = episodes(Student(net), 12, 9000, "random", sensor, snr_db)
            vx, vy = dataset(val)
            curve.append(dict(it=it, n_data=len(X), rmse_train=float(np.sqrt(np.mean((net(X)[:, 1] - Y[:, 1]) ** 2))),
                              rmse_own=float(np.sqrt(np.mean((net(vx)[:, 1] - vy[:, 1]) ** 2))),
                              **{k: v for k, v in score(val).items() if k != "ys"}))
        nets["dagger"] = net
        test = {"teacher": episodes(None, N_TEST, SEED_TEST, "random", sensor, snr_db, keep_obs=False)}
        for k, nt in nets.items():
            test[k] = episodes(Student(nt), N_TEST, SEED_TEST, "random", sensor, snr_db, keep_obs=False)
        demo_states = {"center": np.concatenate([r["x"] for r in demo_c]),
                       "random": np.concatenate([r["x"] for r in demo_r])}
        return dict(nets=nets, test=test, curve=curve, n_data=len(dataset(data)[0]), n_demo=len(dataset(demo_c)[0]),
                    demo_states=demo_states, minutes=(time.time() - t0) / 60)
    return cached(f"bc_{tag}", go)


def corner_runs(nets_ideal):
    """The L-corner of 13.3, never seen in training: teacher and DAgger student."""
    def go():
        return {"teacher": episodes(None, 12, 400, "random", keep_obs=False, world="corner"),
                "dagger": episodes(Student(nets_ideal["dagger"]), 12, 400, "random", keep_obs=False, world="corner")}
    return cached("corner", go)


def cross_runs(nets_ideal):
    """The student trained on the ideal sensor, driving on the eRTIS image."""
    return cached("cross", lambda: episodes(Student(nets_ideal["dagger"]), N_TEST, SEED_TEST, "random", "ertis", 25.0,
                                            keep_obs=False))


# ------------------------------------------------------------------ figures
METHODS = (("teacher", TEAL, "Teacher (layers of 13.3)"),
           ("dagger", MAGENTA, "Clone, DAgger"),
           ("random", AMBER, "Clone, recovery demos"),
           ("center", GREY, "Clone, centerline demos"))


def fig_idea(E):
    test = E["test"]
    w = corridor(np.random.default_rng(SEED_TEST + 3))
    fig = plt.figure(figsize=(10, 4.7))
    gs = fig.add_gridspec(4, 2, width_ratios=[2.6, 1], wspace=0.22, hspace=0.45)
    ex = 3
    for row, (key, col, lab) in enumerate(METHODS):
        ax = fig.add_subplot(gs[row, 0])
        draw_walls(ax, w)
        r = test[key][ex]
        p = r["poses"]
        ax.plot(p[:, 0], p[:, 1], color=col, lw=1.8)
        if r["hit"]:
            ax.plot(p[-1, 0], p[-1, 1], "x", color=INK, ms=7, mew=1.6)
        ax.set_xlim(-0.5, 22.5)
        ax.set_ylim(-1.15, 1.15)
        ax.set_yticks([-1, 0, 1])
        s = score(test[key])
        ax.text(22.4, 1.25, f"{lab}: {s['reached']}/{s['n']} reach the end, {s['hits']} collisions", ha="right",
                va="bottom", fontsize=8.5, color=INK)
        if row == 0:
            ax.set_title("a) Paths of the Teacher and Three Students", loc="left", fontsize=11, pad=24)
        if row == 3:
            ax.set_xlabel(r"$x_w$ (m)")
        else:
            ax.set_xticklabels([])
        ax.set_ylabel(r"$y_w$ (m)")
        ax.grid(False)
    ax = fig.add_subplot(gs[:, 1])
    bins = np.arange(-1.0, 1.0001, 0.05)
    for key, col, lab in METHODS:
        ys = score(test[key])["ys"]
        h, _ = np.histogram(ys, bins, density=True)
        ax.step(h, 0.5 * (bins[1:] + bins[:-1]), where="mid", color=col, lw=1.6, label=lab)
    ax.set_ylim(-1.0, 1.0)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])              # short tick labels: they ran into the axis label
    ax.set_xlabel("Density (1/m)")
    ax.set_ylabel(r"Lateral position $y_w$ (m)")
    ax.set_title(f"b) Lateral Position Over {N_TEST} Runs", loc="left", fontsize=11)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07), **LEG)
    print_lines(fig).savefig(FIG / "idea.pdf")
    plt.close(fig)
    num("nTest", N_TEST)
    num("nDemo", N_DEMO)
    for key, K in (("teacher", "T"), ("center", "C"), ("random", "R"), ("dagger", "D")):
        s = score(test[key])
        num(f"rms{K}", s["rms"])
        num(f"hits{K}", s["hits"])
        num(f"reach{K}", s["reached"])


def fig_shift(E):
    """Covariate shift: the states of the demonstrations against the states the student visits, and DAgger."""
    fig = plt.figure(figsize=(10, 3.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.1], wspace=0.42)
    st_c = E["demo_states"]["center"]
    st_s = np.concatenate([r["x"] for r in E["test"]["center"]])
    st_d = np.concatenate([r["x"] for r in E["test"]["dagger"]])
    for j, (title, sets) in enumerate((("a) States Before DAgger", ((st_c, TEAL, "demonstrated (centerline)"),
                                                                        (st_s, GREY, "visited by the clone"))),
                                       ("b) States After DAgger", ((st_d, MAGENTA, "visited after DAgger"),)))):
        ax = fig.add_subplot(gs[j])
        for st, col, lab in sets:
            sel = st[np.random.default_rng(0).permutation(len(st))[:2500]]
            ax.plot(np.degrees(sel[:, 2]), sel[:, 1], ".", ms=1.6, color=col, alpha=0.5, label=lab, rasterized=True)
        ax.set_xlim(-30, 30)
        ax.set_ylim(-0.75, 0.75)
        ax.set_xlabel(r"Heading $\gamma$ (" + cs.DEG + ")")
        ax.set_ylabel(r"Lateral position $y_w$ (m)")
        ax.set_title(title, loc="left", fontsize=11)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), markerscale=6, **LEG)
    ax = fig.add_subplot(gs[2])
    cv = E["curve"]
    it = [c["it"] for c in cv]
    ax.plot(it, [100 * c["reached"] / c["n"] for c in cv], "o-", color=MAGENTA, lw=1.6, ms=5,
            label="validation runs reaching the end (%)")
    ax.set_ylim(0, 105)
    ax.set_xlabel("DAgger iteration")
    ax.set_ylabel("Runs reaching the end (%)")
    ax.set_xticks(it)
    ax2 = ax.twinx()
    ax2.plot(it, [c["rmse_train"] for c in cv], "s--", color=GREY, lw=1.2, ms=4,
             label=r"rms error of $\dot\gamma / \dot\gamma_{\max}$, training data")
    ax2.plot(it, [c["rmse_own"] for c in cv], "^-", color=AMBER, lw=1.2, ms=4,
             label=r"rms error of $\dot\gamma / \dot\gamma_{\max}$, own states")
    ax2.set_ylim(0, None)
    ax2.set_ylabel("Rms turn-rate error")
    ax2.grid(False)
    ax.set_title("c) DAgger Learning Curve", loc="left", fontsize=11)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.2), **LEG)
    print_lines(fig).savefig(FIG / "shift.pdf")
    plt.close(fig)
    num("nDagger", N_DAGGER)
    num("nRoll", N_ROLL)
    num("nPingsDemo", E["n_demo"])
    num("nPingsData", E["n_data"])
    num("rmseTrainC", cv[0]["rmse_train"], "{:.2f}")
    num("rmseOwnC", cv[0]["rmse_own"], "{:.2f}")
    num("rmseTrainD", cv[-1]["rmse_train"], "{:.2f}")
    num("rmseOwnD", cv[-1]["rmse_own"], "{:.2f}")
    num("valReachC", 100 * cv[0]["reached"] / cv[0]["n"])
    num("valReachD", 100 * cv[-1]["reached"] / cv[-1]["n"])
    num("headDemo", np.degrees(np.percentile(np.abs(st_c[:, 2]), 95)))
    num("yDemo", 100 * np.percentile(np.abs(st_c[:, 1]), 95))


def corner_numbers(E, corner):
    """The L-corner of 13.3, which is not in the training data (numbers only, the figure was cut in the style pass)."""
    ok = lambda rs: sum((r["poses"][-1, 1] > 6.9) and not r["hit"] for r in rs)  # noqa: E731
    num("cornerT", ok(corner["teacher"]))
    num("cornerD", ok(corner["dagger"]))
    num("cornerHitsD", sum(r["hit"] for r in corner["dagger"]))
    num("nCorner", len(corner["teacher"]))
    num("nIn", N_IN)
    num("nParams", E["nets"]["dagger"].n_params)
    num("nRB", NRB)
    num("nTB", NTB)


def ertis_numbers(E_i, E_e, cross):
    """The same experiment on the simulated eRTIS image (numbers only, the figure was cut in the style pass)."""
    for key, K in (("teacher", "T"), ("center", "C"), ("dagger", "D")):
        s = score(E_e["test"][key])
        num(f"rmsE{K}", s["rms"])
        num(f"hitsE{K}", s["hits"])
        num(f"reachE{K}", s["reached"])
    s = score(cross)
    num("rmsX", s["rms"])
    num("hitsX", s["hits"])
    num("reachX", s["reached"])
    num("minutesI", E_i["minutes"], "{:.0f}")
    num("minutesE", E_e["minutes"], "{:.0f}")


def write_numbers():
    lines = ["% written by code/make_figures.py, do not edit"]
    for k, v in NUM.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (FIG / "numbers.tex").write_text("\n".join(lines) + "\n")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    E_i = experiments()
    fig_idea(E_i)
    fig_shift(E_i)
    corner_numbers(E_i, corner_runs(E_i["nets"]))
    E_e = experiments("ertis", 25.0, "ertis25")
    ertis_numbers(E_i, E_e, cross_runs(E_i["nets"]))
    write_numbers()


if __name__ == "__main__":
    main()
