"""Figures and numbers for book note 19.1, "Neural Reflectivity Fields". Writes figures/*.pdf and figures/numbers.tex.

Built up from simple to complex (pebm-notes skill, section 1), all in the horizontal plane:
  1. the whole message (message.pdf): a sensor with one microphone pings a group of posts from 36 poses on a circle.
     A small field (Fourier features and an MLP) is trained on the envelopes of the echoes, and predicts the echo at a
     pose it has never visited.
  2. from echoes to an image without learning (phase.pdf): backprojection (the adjoint of the renderer, the first
     gradient step) at one frequency, with the full band, with pose errors, and on the envelope.
  3. (the comparison of a free grid with the MLP on Fourier features is quoted in the text, without a figure since the
     style pass of 2026-11-24)
  4. mirrors (mirror.pdf): a small flat plate between two posts, a field without and with a view-dependent mirror lobe.
  5. what a field needs (needs.pdf): the number of poses, the coverage of the views, and the pose errors.
  6. the real sensor (ertis.pdf): the 32 microphones of the eRTIS (data/mic_coordinates.mat, copied from Book 10.1,
     which copied it from note 7), broadband delay-and-sum images in the horizontal plane, and a field trained on six
     images against one trained on six single-microphone echoes.
  7. the bat version (sononerf.pdf): panels of Jansen and Steckel 2024 (SonoNERF), adapted from the renders in
     Work/Projects/2024 - SonoNERF/Figures (commit d847246), copied into data/sononerf/.

The simulation and the training code are in nerf2d.py (numpy only). Trained fields are cached in results/ (delete the
folder, or run with --refit, to train again, about ten minutes on a desktop CPU with all jobs in parallel).
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402,F401
from scipy.ndimage import gaussian_filter, maximum_filter  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply, available, print_lines  # noqa: E402,F401
import nerf2d as n  # noqa: E402

FIG = HERE / "figures"
RES = HERE / "results"
DATA = HERE / "data"
INK = "#252D32"
LIGHT = "#c9ced3"
DEG = r"$^\circ$"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)
TITLE = dict(loc="left", fontsize=9.5)

# ------------------------------------------------------------------ the scenes and the settings
# 21 thin posts that spell "UA" in the top view (x_w up, y_w to the left), a nod to the UA scene of SonoNERF
_U = [(0.12, 0.17), (0.07, 0.17), (0.02, 0.17), (-0.03, 0.165), (-0.07, 0.14), (-0.08, 0.10), (-0.07, 0.06),
      (-0.03, 0.035), (0.02, 0.03), (0.07, 0.03), (0.12, 0.03)]
_A = [(0.12, -0.10)] + [(0.12 - 0.05 * k, -0.10 + 0.0175 * k) for k in range(1, 5)] +      [(0.12 - 0.05 * k, -0.10 - 0.0175 * k) for k in range(1, 5)] + [(-0.005, -0.10)]
POSTS = _U + _A
AMPS = [1.0] * len(POSTS)
R0 = 1.0                       # radius of the circle of poses (m)
NTRAIN = 36
NOISE = 0.02                   # complex noise on the matched-filter output, relative to the echo of a post at 1 m
CELL = 2e-3                    # rendering grid of the field (m)
SIG_E = 30.0                   # scale of the Fourier features (cycles per m)
SIG_E_HI = 150.0
N_E = 64                       # number of Fourier features (sin and cos each)
HIDDEN = 64
ITERS = int(os.environ.get("NRF_ITERS", "1500"))
LR = 3e-3
LR_GRID = 3e-2
POSE_ERR = 2e-3                # pose error for the phase figure (m)
NEAR = 0.7                     # radius of the test poses closer to the scene (m)
# mirror scene: a small plate (4 cm, normal at 30 deg) between two posts
PLATE_C, PLATE_N, PLATE_L, PLATE_A = (0.0, 0.0), 30.0, 0.02, 60.0
MIR_POSTS, MIR_AMPS = [(0.10, -0.10), (-0.10, 0.08)], [1.0, 1.0]
NMIR = 72
# views and pose errors
NVIEWS = [4, 8, 16, 36, 72]
ARC = 90.0
POSE_ERRS = [0.0, 1e-3, 2e-3, 4e-3, 8e-3]
# eRTIS
NERTIS = 6
UGRID = np.arange(-0.4, 0.4001, 0.01)


def rgrid(radius):
    return np.arange(radius - 0.38, radius + 0.38, n.DR)


def scene_posts():
    return n.posts(POSTS, AMPS)


def scene_mirror():
    return n.posts(MIR_POSTS, MIR_AMPS) + n.plate(PLATE_C, PLATE_N, PLATE_L, PLATE_A)


def features_B(sig, seed=0):
    return None if sig is None else np.random.default_rng(seed).standard_normal((N_E, 2)) * sig


def test_poses():
    return n.ring(NTRAIN, R0, start=180.0 / NTRAIN), n.ring(12, NEAR, start=15.0)


# ------------------------------------------------------------------ one training job (runs in a worker process)
def job(spec):
    """Train one field. spec: dict with name, scene, train poses, field kind, ... Returns a dict of arrays."""
    scene = scene_mirror() if spec.get("scene") == "mirror" else scene_posts()
    rng = np.random.default_rng(spec.get("seed", 1))
    tr = spec["poses"]
    use = tr.copy()
    if spec.get("pose_err", 0) > 0:
        use[:, :2] += np.random.default_rng(11).standard_normal((len(tr), 2)) * spec["pose_err"]
    g, cells = n.grid(CELL)
    array = spec.get("array", False)
    py = n.ertis_py()[:, 0] if array else None
    ug = UGRID if array else None
    rg = rgrid(R0)
    data = np.abs(n.measure(scene, tr, rg, ug, py, noise=NOISE, rng=rng))
    if not array:
        data = data[..., None]
    rend = n.Renderer(use, cells, rg, ug, py)
    kind = spec.get("kind", "mlp")
    f = n.Field(cells, kind=kind, B=features_B(spec.get("sig_e", SIG_E)), hidden=HIDDEN,
                mirror=spec.get("mirror", False))
    hist = n.train(f, rend, data, iters=spec.get("iters", ITERS), lr=LR_GRID if kind == "grid" else LR)
    out = dict(hist=hist, nparam=f.nparam)
    Z = f.outputs()
    out["Z"] = np.asarray(Z, np.float32)
    # predictions at the test poses (far and near), one microphone or array as trained
    te_far, te_near = test_poses()
    for key, poses, rad in (("far", te_far, R0), ("near", te_near, NEAR)):
        rgt = rgrid(rad)
        ref = np.abs(n.measure(scene, poses, rgt, ug, py))
        if not array:
            ref = ref[..., None]
        rt = n.Renderer(poses, cells, rgt, ug, py)
        pred = n.predict(f, rt)
        out[f"err_{key}"] = n.rel_error(pred, ref)
        out[f"pred_{key}"] = pred[:3].astype(np.float32)
        out[f"ref_{key}"] = ref[:3].astype(np.float32)
    if spec.get("scene") == "mirror":
        # predicted and measured peak level of the plate echo against the view angle
        ang = np.arange(0, 360, 1.0)
        poses = n.ring(len(ang), R0, start=0.0)
        rgt = rgrid(R0)
        ref = np.abs(n.measure(scene, poses, rgt))
        rt = n.Renderer(poses, cells, rgt)
        pred = n.predict(f, rt)[..., 0]
        win = np.abs(rgt - R0) < 0.012
        out["mir_ang"] = ang
        out["mir_ref"] = ref[:, win].max(1)
        out["mir_pred"] = pred[:, win].max(1)
        # the plate alone: measured without the posts, predicted from the cells within 1.5 cm of the plane of the
        # plate (anywhere along it, since a mirror echo does not say where along its plane it comes from, see 15.6)
        ref_p = np.abs(n.measure(n.plate(PLATE_C, PLATE_N, PLATE_L, PLATE_A), poses, rgt))
        G, _ = f.gamma(rt.phi)
        nrm = np.array([np.cos(np.radians(PLATE_N)), np.sin(np.radians(PLATE_N))])
        G = G * (np.abs((cells - np.array(PLATE_C)) @ nrm) < 0.015)[None, :]
        pred_p = np.sqrt(rt.render(G ** 2) + 1e-4)[..., 0]
        out["plate_ref"] = ref_p.max(1)
        out["plate_pred"] = pred_p.max(1)
    return spec["name"], out


def jobs():
    tr = n.ring(NTRAIN, R0)
    J = [dict(name="ff", poses=tr),
         dict(name="grid", poses=tr, kind="grid"),
         dict(name="mir_iso", poses=n.ring(NMIR, R0), scene="mirror"),
         dict(name="mir_lobe", poses=n.ring(NMIR, R0), scene="mirror", mirror=True),
         dict(name="arc", poses=n.ring(NTRAIN, R0, start=-ARC / 2, span=ARC, endpoint=True)),
         dict(name="ertis", poses=n.ring(NERTIS, R0), array=True, iters=4 * ITERS),     # Fig. ertis: trained
         dict(name="single6", poses=n.ring(NERTIS, R0), iters=4 * ITERS)]               # longer, to convergence
    J += [dict(name=f"views{k}", poses=n.ring(k, R0)) for k in NVIEWS if k != NTRAIN]
    J += [dict(name=f"perr{int(round(e * 1e3))}", poses=tr, pose_err=e) for e in POSE_ERRS if e > 0]
    return J


def run_all(refit=False):
    RES.mkdir(exist_ok=True)
    todo = [j for j in jobs() if refit or not (RES / f"{j['name']}.npz").exists()]
    if todo:
        print(f"training {len(todo)} fields ...")
        with ProcessPoolExecutor(max_workers=min(len(todo), 10)) as ex:
            for name, out in ex.map(job, todo):
                np.savez(RES / f"{name}.npz", **out)
                print("  done", name)
    return {j["name"]: dict(np.load(RES / f"{j['name']}.npz")) for j in jobs()}


# ------------------------------------------------------------------ plotting helpers
def topview(ax, lim=0.26):
    """Top view: x_w up the page, y_w to the left."""
    ax.set_xlim(lim, -lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$y_w$ (m)")
    ax.set_ylabel(r"$x_w$ (m)")


def field_image(ax, F, vmin=-30, title=None, lim=0.26):
    """The field in dB, each cell drawn with a 1 cm maximum filter so that single cells stay visible."""
    g = np.arange(-n.HALF + CELL / 2, n.HALF, CELL)
    F = maximum_filter(F.reshape(len(g), len(g)), size=3)
    D = 20 * np.log10(np.maximum(F, 1e-12) / F.max())
    e = n.HALF
    im = ax.imshow(D, origin="lower", extent=[-e, e, -e, e], cmap=CMAP, vmin=vmin, vmax=0,
                   interpolation="nearest", rasterized=True)
    topview(ax, lim)
    ax.grid(False)
    if title:
        ax.set_title(title, **TITLE)
    return im


SMOOTH_MM = 4                  # display blur of the fields in Fig. ertis (standard deviation, mm)


def field_smooth(ax, F, vmin=-20, title=None, lim=0.2):
    """The field in dB after a Gaussian blur of its power (display only), so that the posts read as spots."""
    g = np.arange(-n.HALF + CELL / 2, n.HALF, CELL)
    Pw = gaussian_filter(F.reshape(len(g), len(g)) ** 2, SMOOTH_MM * 1e-3 / CELL)
    D = 10 * np.log10(np.maximum(Pw, 1e-24) / Pw.max())
    e = n.HALF
    im = ax.imshow(D, origin="lower", extent=[-e, e, -e, e], cmap=CMAP, vmin=vmin, vmax=0,
                   interpolation="bilinear", rasterized=True)
    topview(ax, lim)
    ax.grid(False)
    if title:
        ax.set_title(title, **TITLE)
    return im


def marks(ax, pts, r=0.012, lw=0.6):
    """The true reflectors as thin white circles around them (they would hide a single cell)."""
    for p in pts:
        ax.add_patch(plt.Circle((p[1], p[0]), r, fill=False, ec="white", lw=lw, zorder=5))


def triad(ax, pose, L=0.12, lw=1.3, head=8):
    o = pose[:2]
    for ang, c in ((pose[2], MAGENTA), (pose[2] + np.pi / 2, TEAL)):
        e = o + L * np.array([np.cos(ang), np.sin(ang)])
        ax.annotate("", xy=(e[1], e[0]), xytext=(o[1], o[0]),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=head))
    ax.plot(o[1], o[0], "o", color=INK, ms=3, zorder=6)


def gamma_iso(Z):
    return n.softplus(Z[:, 0])


def legend_below(fig, name, handles, labels, ncol, gap=0.01):
    """One shared legend in one line, just under the lowest axis label of the figure (Jan, 17.1 v5: closer to the
    panels, no white band between them and the legend). The print sizes are set first, so that the axis labels are
    where they will be printed."""
    import plotstyle
    w = plotstyle._include_width_pt(FIG / name)
    if w:
        plotstyle._set_print_sizes(fig, w)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    y0 = min(a.get_tightbbox(r).y0 for a in fig.axes) / fig.bbox.height
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y0 - gap), ncol=ncol, borderaxespad=0, **LEG)


def cbar(fig, im, ax, label="Reflectivity (dB)"):
    cax = ax.inset_axes([1.05, 0.0, 0.06, 1.0])          # beside the panel, as tall as it, panel keeps its size
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(label, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    return cb


# ------------------------------------------------------------------ figures
def fig_message(R, num):
    ff = R["ff"]
    te_far, te_near = test_poses()
    fig = plt.figure(figsize=(7.2, 2.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1], wspace=1.0)
    ax = fig.add_subplot(gs[0])
    tr = n.ring(NTRAIN, R0)
    ax.plot(tr[:, 1], tr[:, 0], "o", color=GREY, ms=1.6)
    # triads (Jan, 17.1 v4: "arrows are not clear"): fewer, longer, with large heads, x toward the scene
    for k in (5, 14, 23, 32):                            # away from the new pose, which lies at 15 deg
        triad(ax, tr[k], L=0.34, lw=1.2, head=7)
    triad(ax, te_near[0], L=0.34, lw=1.2, head=7)
    ax.annotate("new pose", xy=(te_near[0][1], te_near[0][0]), xytext=(-0.08, 0.27), fontsize=7.5, color=INK,
                ha="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.5, shrinkB=3))
    for p in POSTS:
        ax.plot(p[1], p[0], ".", color=INK, ms=2.5)
    ax.set_xlim(1.2, -1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$y_w$ (m)")
    ax.set_ylabel(r"$x_w$ (m)")
    ax.set_title("a) 36 Poses, One Echo Each", **TITLE)
    ax = fig.add_subplot(gs[1])
    im = field_image(ax, gamma_iso(ff["Z"]), title="b) Learned Reflectivity")
    marks(ax, POSTS)
    cbar(fig, im, ax)
    ax = fig.add_subplot(gs[2])
    rg = rgrid(NEAR)
    ax.plot(rg, ff["ref_near"][0][:, 0], color=GREY, lw=1.6, label="measured")
    ax.plot(rg, ff["pred_near"][0][:, 0], color=MAGENTA, lw=0.9, label="predicted")
    ax.set_xlim(0.52, 0.88)
    ax.set_xlabel(r"Range $r$ (m)")
    ax.set_ylabel(r"Envelope $s^{EN}(r)$")
    ax.set_ylim(0, 1.3 * max(ff["ref_near"][0][:, 0].max(), ff["pred_near"][0][:, 0].max()))
    ax.set_title("c) Echo at the New Pose", **TITLE)
    ax.set_box_aspect(1)
    ax.legend(loc="upper left", **LEG)
    fig.savefig(FIG / "message.pdf")
    plt.close(fig)


def backproject(scene, poses_true, poses_used, cells, mode, freq0=None):
    if mode == "cw":
        y = n.measure(scene, poses_true, np.array([0.0]), freq=np.array([freq0]))[:, 0]
        I = np.zeros(len(cells), complex)
        for t, pose in enumerate(poses_used):
            Rr, _ = n.to_sensor(pose, cells)
            I += y[t] * Rr ** 2 * np.exp(1j * 4 * np.pi * freq0 * Rr / n.C)
        return np.abs(I)
    rf = np.arange(R0 - 0.40, R0 + 0.40, 2.5e-4)
    y = n.measure(scene, poses_true, rf, noise=NOISE, rng=np.random.default_rng(1))
    yb = y * np.exp(-1j * 4 * np.pi * n.FC * rf / n.C)
    I = np.zeros(len(cells), complex if mode == "coh" else float)
    for t, pose in enumerate(poses_used):
        Rr, _ = n.to_sensor(pose, cells)
        v = (np.interp(Rr, rf, yb[t].real) + 1j * np.interp(Rr, rf, yb[t].imag)) * np.exp(
            1j * 4 * np.pi * n.FC * Rr / n.C) * Rr ** 2
        I += v if mode == "coh" else np.abs(v)
    return np.abs(I)


def fig_phase(num):
    g = np.arange(-n.HALF + 5e-4, n.HALF, 1e-3)
    X, Y = np.meshgrid(g, g, indexing="ij")
    cells = np.stack([X.ravel(), Y.ravel()], 1)
    sc = scene_posts()
    tr = n.ring(NTRAIN, R0)
    many = n.ring(720, R0)
    noisy = tr.copy()
    noisy[:, :2] += np.random.default_rng(11).standard_normal((NTRAIN, 2)) * POSE_ERR
    imgs = [backproject(sc, tr, tr, cells, "cw", 50e3), backproject(sc, many, many, cells, "cw", 50e3),
            backproject(sc, tr, tr, cells, "coh"), backproject(sc, tr, noisy, cells, "coh"),
            backproject(sc, tr, noisy, cells, "env")]
    # peak level at the posts relative to the noise-free coherent image
    peak = lambda I: np.mean([I.reshape(len(g), len(g))[np.argmin(np.abs(g - p[0])), np.argmin(np.abs(g - p[1]))]
                              for p in POSTS[:3]])
    num["phaseLossDb"] = f"{20 * np.log10(peak(imgs[2]) / peak(imgs[3])):.0f}"
    pe_mm = f"{POSE_ERR * 1e3:.0f}"
    titles = [f"a) One Frequency, {NTRAIN} Poses", "b) One Frequency, 720 Poses", "c) Coherent, Exact Poses",
              f"d) Coherent, Pose Error {pe_mm} mm", f"e) Envelopes, Pose Error {pe_mm} mm"]
    # two rows (Fable review): one frequency on top, the full band below
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 3, wspace=0.35, hspace=0.42)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
           fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])]
    for ax, I, t in zip(axs, imgs, titles):
        D = maximum_filter(20 * np.log10(I / I.max()).reshape(len(g), len(g)), size=3)
        im = ax.imshow(D, origin="lower", extent=[-n.HALF, n.HALF, -n.HALF, n.HALF], cmap=CMAP, vmin=-30, vmax=0,
                       rasterized=True)
        ax.set_xlim(0.24, -0.24)
        ax.set_ylim(-0.24, 0.24)
        ax.grid(False)
        ax.set_title(t, **TITLE)
        ax.set_xlabel(r"$y_w$ (m)")
        ax.set_ylabel(r"$x_w$ (m)")
    cb = fig.colorbar(im, cax=axs[1].inset_axes([1.08, 0.0, 0.06, 1.0]))
    cb.set_label("Level (dB)")
    fig.savefig(FIG / "phase.pdf")
    plt.close(fig)


def fig_mirror(R, num):
    iso, lob = R["mir_iso"], R["mir_lobe"]
    # Jan, 17.1 v5: the map of the lobe field (old panel c) did not add a clear message, so the figure keeps only the
    # echo against the pose angle and the reflectivity against the direction, with one legend line under both
    fig = plt.figure(figsize=(7.2, 2.7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.7, 1], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    ang = lob["mir_ang"]
    top = lob["plate_ref"].max()
    db = lambda v: np.maximum(20 * np.log10(v / top), -45)
    ax.plot(ang, db(lob["plate_ref"]), color=GREY, lw=1.8, label="measured")
    ax.plot(ang, db(iso["plate_pred"]), color=TEAL, lw=1.0, label="without direction")
    ax.plot(ang, db(lob["plate_pred"]), color=MAGENTA, lw=1.0, ls="--", label="with mirror lobe")
    tr = n.ring(NMIR, R0)
    ax.plot(np.degrees(np.arctan2(tr[:, 1], tr[:, 0])) % 360, np.full(NMIR, -47), "|", color=INK, ms=4)
    ax.set_xlim(0, 360)
    ax.set_ylim(-50, 8)
    ax.set_yticks([-40, -20, 0])
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_xlabel("Pose angle on the circle (" + DEG + ")")
    ax.set_ylabel("Plate echo (dB)")
    ax.set_title("a) Plate Echo Against Pose Angle", **TITLE)
    ax.set_box_aspect(1 / 1.7)                           # as tall as the polar panel b)
    hl = ax.get_legend_handles_labels()
    # b) (Jan, 17.1 v4: the maps of both fields looked alike): the reflectivity of the plate against the direction of
    # ensonification, from the cells within 1.5 cm of its plane, as the renderer adds them (root of the summed powers)
    g = np.arange(-n.HALF + CELL / 2, n.HALF, CELL)
    X, Y = np.meshgrid(g, g, indexing="ij")
    nrm = np.array([np.cos(np.radians(PLATE_N)), np.sin(np.radians(PLATE_N))])
    strip = np.abs(np.stack([X.ravel(), Y.ravel()], 1) @ nrm) < 0.015
    phi = np.radians(np.arange(0, 360.5, 0.5))

    def plate_gamma(Z, mirror):
        Zs = Z[strip]
        G = n.softplus(Zs[:, 0])[None, :] * np.ones((len(phi), 1))
        if mirror:
            s1, s2 = n.LOBE_SCALE * Zs[:, 2], n.LOBE_SCALE * Zs[:, 3]
            sn = np.sqrt(s1 ** 2 + s2 ** 2 + 1e-6)
            lobe = np.exp(s1[None] * np.cos(2 * phi)[:, None] + s2[None] * np.sin(2 * phi)[:, None] - sn[None])
            G = G + n.softplus(Zs[:, 1])[None, :] * lobe
        return np.sqrt((G ** 2).sum(1))

    g_iso, g_lob = plate_gamma(iso["Z"], False), plate_gamma(lob["Z"], True)
    top_g = g_lob.max()
    ax = fig.add_subplot(gs[1], projection="polar")
    ax.set_theta_zero_location("N")                      # x_w up, y_w to the left, as the top views
    rdb = lambda v: np.maximum(20 * np.log10(v / top_g), -30) + 30      # radius: level in dB above -30 dB
    ax.plot(phi, rdb(g_iso), color=TEAL, lw=1.2)
    ax.plot(phi, rdb(g_lob), color=MAGENTA, lw=1.2, ls="--")
    for a_ in (np.radians(PLATE_N), np.radians(PLATE_N) + np.pi):
        ax.plot([a_, a_], [0, 31], color=INK, lw=0.6, ls=":")
    ax.set_ylim(0, 31)
    ax.set_yticks([15, 30])
    ax.set_yticklabels(["-15 dB", "0 dB"])
    ax.set_rlabel_position(300)
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels([])                               # oriented as the maps: x_w up, y_w to the left
    ax.set_title("b) Plate Reflectivity", pad=7, **TITLE)
    hl[0].append(Line2D([], [], color=INK, lw=0.6, ls=":"))
    hl[1].append("normal of the plate")
    legend_below(fig, "mirror.pdf", *hl, ncol=4)
    fig.savefig(FIG / "mirror.pdf")
    plt.close(fig)


def fig_needs(R, num):
    fig = plt.figure(figsize=(7.2, 2.6))
    gs = fig.add_gridspec(1, 3, wspace=0.45)
    ax = fig.add_subplot(gs[0])
    ev = [R["ff" if k == NTRAIN else f"views{k}"] for k in NVIEWS]
    ax.plot(NVIEWS, [100 * e["err_far"] for e in ev], "o-", color=MAGENTA, ms=4, label="test poses on the circle")
    ax.plot(NVIEWS, [100 * e["err_near"] for e in ev], "s--", color=TEAL, ms=4, label="test poses at 0.7 m")
    ax.set_xscale("log")
    ax.set_xticks(NVIEWS)
    ax.set_xticklabels([str(k) for k in NVIEWS])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_box_aspect(1)
    ax.set_xlabel("Number of training poses")
    ax.set_ylabel("Prediction error (%)")
    ax.set_ylim(0, None)
    ax.set_title("a) Views", **TITLE)
    hl = ax.get_legend_handles_labels()
    ax = fig.add_subplot(gs[1])
    im = field_image(ax, gamma_iso(R["arc"]["Z"]), title=f"b) Views From a {ARC:.0f}" + DEG + " Arc")
    marks(ax, POSTS)
    ax.annotate("", xy=(0.0, 0.19), xytext=(0.0, 0.25), arrowprops=dict(arrowstyle="-|>", color="white", lw=1))
    ax = fig.add_subplot(gs[2])
    ee = [R["ff" if e == 0 else f"perr{int(round(e * 1e3))}"] for e in POSE_ERRS]
    xs = [1e3 * e for e in POSE_ERRS]
    ax.plot(xs, [100 * e["err_far"] for e in ee], "o-", color=MAGENTA, ms=4)
    ax.plot(xs, [100 * e["err_near"] for e in ee], "s--", color=TEAL, ms=4)
    ax.axvline(1e3 * n.C / (2 * (n.F2 - n.F1)), color=GREY, lw=0.8, ls=":")
    ax.text(1e3 * n.C / (2 * (n.F2 - n.F1)) + 0.15, 5, r"$c/(2\Delta f)$", fontsize=7.5, color=GREY)
    ax.set_xlabel("Pose error (mm)")
    ax.set_ylabel("Prediction error (%)")
    ax.set_ylim(0, None)
    ax.set_title("c) Pose Errors", **TITLE)
    ax.set_box_aspect(1)
    legend_below(fig, "needs.pdf", *hl, ncol=2)
    fig.savefig(FIG / "needs.pdf")
    plt.close(fig)


def fig_ertis(R, num):
    m = n.ertis_py()
    er, s6 = R["ertis"], R["single6"]
    fig = plt.figure(figsize=(7.2, 4.3))
    gs = fig.add_gridspec(2, 3, wspace=0.55, hspace=0.55)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(m[:, 0] * 1e3, m[:, 1] * 1e3, "o", color=INK, ms=3)
    ax.set_xlim(45, -45)
    ax.set_ylim(-45, 45)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$p_y(i)$ (mm)")
    ax.set_ylabel(r"$p_z(i)$ (mm)")
    ax.set_title("a) eRTIS, 32 Microphones", **TITLE)
    rg = rgrid(R0)
    th = np.degrees(np.arcsin(UGRID))
    for k, (img, t) in enumerate(((er["ref_far"][0], "b) Measured at a New Pose"), (er["pred_far"][0], "c) Predicted by the Field"))):
        ax = fig.add_subplot(gs[0, k + 1])
        D = 20 * np.log10(img / img.max())
        im = ax.pcolormesh(th, rg, D, cmap=CMAP, vmin=-30, vmax=0, shading="auto", rasterized=True)
        ax.set_xlim(th[0], th[-1])
        ax.set_ylim(R0 - 0.3, R0 + 0.3)
        ax.grid(False)
        ax.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")")
        ax.set_ylabel(r"Range $r$ (m)")
        ax.set_title(t, **TITLE)
    cbar(fig, im, ax, "Level (dB)")
    ax = fig.add_subplot(gs[1, 0])
    tr = n.ring(NERTIS, R0)
    ax.plot(tr[:, 1], tr[:, 0], "o", color=GREY, ms=2.5)
    for p in tr:
        triad(ax, p, L=0.25)
    for p in POSTS:
        ax.plot(p[1], p[0], ".", color=INK, ms=2.5)
    ax.set_xlim(1.25, -1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$y_w$ (m)")
    ax.set_ylabel(r"$x_w$ (m)")
    ax.set_title(f"d) {NERTIS} Poses", **TITLE)
    for k, (res, t) in enumerate(((er, f"e) {NERTIS} Poses, eRTIS Array"), (s6, f"f) {NERTIS} Poses, One Microphone"))):
        ax = fig.add_subplot(gs[1, k + 1])
        im = field_smooth(ax, gamma_iso(res["Z"]), title=t)
        marks(ax, POSTS, r=0.016)
    cbar(fig, im, ax)
    fig.savefig(FIG / "ertis.pdf")
    plt.close(fig)


def fig_sononerf():
    from matplotlib.image import imread
    P = DATA / "sononerf"
    # the four scenes on top, the three results below (Jan, 17.1 v4): the leaf without the dragonfly next to the leaf
    # with it, and their difference centered below the two leaves
    fig = plt.figure(figsize=(7.4, 3.9))
    gs = fig.add_gridspec(2, 8, wspace=0.05, hspace=0.3)
    items = [("LShaped_Zoom", "a) Three Spheres", gs[0, 0:2]), ("UA_Zoom", "b) 19 Spheres", gs[0, 2:4]),
             ("leafComparison_ModelLeafWithoutDF", "c) Leaf Only", gs[0, 4:6]),
             ("leafComparison_ModelLeafWithDF", "d) Leaf and Dragonfly", gs[0, 6:8]),
             ("LShaped_Rec", "e) Field of a)", gs[1, 0:2]), ("UA_Rec", "f) Field of b)", gs[1, 2:4]),
             ("leafDifference_ModelWith_betterscale", "g) With Minus Without", gs[1, 5:7])]
    for f, t, cell in items:
        ax = fig.add_subplot(cell)
        img = imread(P / f"{f}.png")
        ink = np.where(img[..., :3].min(2) < 0.97)                # crop the white margins of the renders
        img = img[ink[0].min():ink[0].max() + 1, ink[1].min():ink[1].max() + 1]
        ax.imshow(img, rasterized=True)
        ax.set_axis_off()
        ax.set_title(t, **TITLE)
    print_lines(fig).savefig(FIG / "sononerf.pdf", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ numbers
def write_numbers(R, num):
    lam = lambda f: 1e3 * n.C / f
    num.update({
        "nTrain": str(NTRAIN), "radiusM": f"{R0:.1f}", "nearM": f"{NEAR:.1f}", "nPosts": str(len(POSTS)),
        "cellMm": f"{CELL * 1e3:.0f}", "nCells": f"{(int(round(2 * n.HALF / CELL))) ** 2:,}".replace(",", "{,}"),
        "fieldCm": f"{2 * n.HALF * 100:.0f}", "sigE": f"{SIG_E:.0f}", "nE": str(N_E),
        "nFeat": str(2 + 2 * N_E), "hidden": str(HIDDEN), "iters": f"{ITERS:,}".replace(",", "{,}"),
        "nParFF": f"{int(R['ff']['nparam']):,}".replace(",", "{,}"),
        "nParGrid": f"{int(R['grid']['nparam']):,}".replace(",", "{,}"),
        "errFFfar": f"{100 * R['ff']['err_far']:.0f}", "errFFnear": f"{100 * R['ff']['err_near']:.0f}",
        "errGridfar": f"{100 * R['grid']['err_far']:.0f}", "errGridnear": f"{100 * R['grid']['err_near']:.0f}",
        "noiseDb": f"{20 * np.log10(1 / NOISE):.0f}",
        "lamFifty": f"{lam(50e3):.1f}", "lamTwenty": f"{lam(20e3):.1f}", "lamEighty": f"{lam(80e3):.1f}",
        "rangeRes": f"{1e3 * n.C / (2 * (n.F2 - n.F1)):.1f}", "poseErrMm": f"{POSE_ERR * 1e3:.0f}",
        "plateCm": f"{PLATE_L * 100:.0f}", "nMir": str(NMIR), "mirStep": f"{360 / NMIR:.0f}",
        "errMirIso": f"{100 * R['mir_iso']['err_far']:.0f}", "errMirLobe": f"{100 * R['mir_lobe']['err_far']:.0f}",
        "arcDeg": f"{ARC:.0f}", "errArcfar": f"{100 * R['arc']['err_far']:.0f}",
        "nErtis": str(NERTIS), "errErtisfar": f"{100 * R['ertis']['err_far']:.0f}",
        "errSixfar": f"{100 * R['single6']['err_far']:.0f}",
    })
    for k in NVIEWS:
        e = R["ff" if k == NTRAIN else f"views{k}"]
        num[f"errV{['four', 'eight', 'sixteen', 'thirtysix', 'seventytwo'][NVIEWS.index(k)]}"] = \
            f"{100 * e['err_far']:.0f}"
    for e in POSE_ERRS:
        r = R["ff" if e == 0 else f"perr{int(round(e * 1e3))}"]
        num[f"errP{['zero', 'one', 'two', 'four', 'eight'][POSE_ERRS.index(e)]}"] = f"{100 * r['err_far']:.0f}"
    # the true posts, rendered with the same incoherent renderer (Fable review): the error floor of the renderer
    te_far, _ = test_poses()
    rgt = rgrid(R0)
    ref = np.abs(n.measure(scene_posts(), te_far, rgt))[..., None]
    pts = np.asarray(POSTS, float)
    amp = np.ones(len(pts)) if AMPS is None else np.asarray(AMPS, float)
    rt_true = n.Renderer(te_far, pts, rgt)
    pred = np.sqrt(rt_true.render(np.tile(amp ** 2, (len(te_far), 1))) + 1e-4)
    num["errTruefar"] = f"{100 * n.rel_error(pred, ref):.0f}"
    # the mirror lobe: plate echo at normal incidence and 20 degrees off, measured
    lob = R["mir_lobe"]
    a = lob["mir_ang"]
    ref = 20 * np.log10(lob["plate_ref"])
    num["mirPeakDb"] = f"{ref.max() - np.median(ref):.0f}"
    L = ["% written by code/make_figures.py, do not edit"]
    for k, v in num.items():
        L.append("\\newcommand{\\" + k + "}{" + v + "}")
    (FIG / "numbers.tex").write_text("\n".join(L) + "\n")


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    R = run_all(refit="--refit" in sys.argv)
    num = {}
    fig_message(R, num)
    fig_phase(num)
    fig_mirror(R, num)
    fig_needs(R, num)
    fig_ertis(R, num)
    if available(DATA / "sononerf"):
        fig_sononerf()
    write_numbers(R, num)


if __name__ == "__main__":
    main()
