"""Figures and numbers for book note 17.2, "Ray Tracing Real Geometry". Writes figures/*.pdf and figures/numbers.tex.

All echoes come from the small ray tracer in code/raytrace.py (numpy and numba, on toy meshes), which follows the
structure of SonoTraceLab (Jansen and Steckel 2024): specular rays with a Gaussian lobe at the receiver, diffraction
points on the sharp edges of the mesh, and the receiver's HRTF applied per arrival. The reference is physical optics
(3.1) on fine facets. Built up from simple to complex:
  1. message: a box turned in front of one microphone. Rays alone see its faces only when they are perpendicular,
     rays plus edge diffraction follow physical optics at every angle,
  2. rays: a wall and the lobe at the receiver (one frequency, 50 kHz): the kernel estimate converges to the image
     source 1/(2r), and for a plate it is right only at the one size that matches the lobe width,
  3. bounces: a shoebox room, ray tracer against the image sources of 17.1 up to third order, and the number of
     candidate image sources against the valid ones,
  4. edges: the sharp edges of a mesh, regular against Monte Carlo sampling of the diffraction points, and a
     constant (SonoTraceLab-style) strength against the physical-optics edge strength,
  5. ears: three point reflectors in front of a bat, each echo filtered by the left and right HRTF of P. discolor
     (BEM data of the Bat ERTF Meshes dataset, copied from 12.2 into data/hrtf_pdisc.npz),
  6. eRTIS: a meshed room, 32 microphones (data/mic_coordinates.mat, copied from 12.2 / Note 12), 20 to 80 kHz,
     delay-and-sum energyscapes with rays only and with rays and edges,
  7. game engine: a drive along the room with a pedestrian crossing, one ping every 10 cm, every ping a new scene.
Heavy intermediate results are cached in results/ (delete the folder to recompute everything).
"""
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.ticker import FuncFormatter
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotstyle import AMBER, CMAP, GREY, MAGENTA, TEAL, apply  # noqa: E402,F401
import raytrace as rt  # noqa: E402

FIG = HERE / "figures"
RES = HERE / "results"
DATA = HERE / "data"
C = rt.C
INK = "#252D32"
DEG = r"$^\circ$"
LEG = dict(fontsize=9.5, frameon=False, handlelength=1.8)
NUM = {}
FLOOR = -80.0


def num(name, value, fmt="{:.0f}"):
    s = value if isinstance(value, str) else fmt.format(value)
    if s in ("-0", "-0.0"):
        s = s[1:]
    NUM[name] = s.replace("-", "$-$") if s.startswith("-") else s


def cached(name, fn):
    p = RES / f"{name}.npz"
    if p.exists():
        return dict(np.load(p, allow_pickle=True))
    t = time.time()
    out = fn()
    RES.mkdir(exist_ok=True)
    np.savez_compressed(p, **out)
    print(f"  {name}: {time.time() - t:.0f} s")
    return out


def legend_below(fig, handles, labels, ncol=4, y=0.0):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **LEG)


def triad(ax, px, py, yaw=0.0, s=0.25):
    """Sensor triad in a top view (plot coordinates: horizontal -y, vertical x): x magenta (up), y teal (left)."""
    a = np.radians(yaw)
    ax.plot(px, py, "o", color=INK, ms=4, zorder=5)
    ax.annotate("", xy=(px - s * np.sin(a), py + s * np.cos(a)), xytext=(px, py),
                arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.4), zorder=5)
    ax.annotate("", xy=(px - s * np.cos(a), py - s * np.sin(a)), xytext=(px, py),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4), zorder=5)


def topview(ax):
    """Top view in the sensor frame: x up the page, y to the left (plot -y on the horizontal axis)."""
    ax.set_aspect("equal", adjustable="datalim")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{-v:g}" if abs(v) > 1e-9 else "0"))
    ax.set_xlabel(r"$y$ (m)")
    ax.set_ylabel(r"$x$ (m)")


def pool(img, r, dr=0.015):
    """Max over range bins of dr (m) along the last axis, so that narrow echoes survive the display."""
    k = max(1, int(round(dr / (r[1] - r[0]))))
    n = img.shape[-1] // k
    return img[..., :n * k].reshape(img.shape[:-1] + (n, k)).max(-1), r[:n * k].reshape(n, k).mean(1)


def peak_db(y):
    return rt.level_db(np.abs(y).max())


# ===================================================================================================== 1. message
BOX = dict(size=(0.4, 0.4, 0.6), center=np.array([2.0, 0.0, 0.0]))
SIG1 = np.radians(3.0)
YAWS = np.arange(0, 91, 2.0)


def box_at(yaw):
    return rt.box(BOX["size"], center=BOX["center"], yaw=yaw)


def lit_faces(mesh, e):
    cen = mesh.v0 + (mesh.e1 + mesh.e2) / 3
    return np.nonzero(np.einsum("ij,ij->i", mesh.n, e - cen) > 0)[0]


def run_box():
    e = np.zeros(3)
    band = rt.Band(0.0175)
    rng = np.random.default_rng(11)
    out = dict(yaw=YAWS, po=[], ray=[], edge=[], both=[])
    prof = {}
    for yaw in YAWS:
        m = box_at(yaw)
        X, N, A = rt.facets(m, lit_faces(m, e), 1.5e-3)
        Spo = rt.po_spectrum(band, X, N, A, e, e)
        d, dO = rt.cone_dirs(40000, (-10, 10), (-11, 11), rng)
        arr = rt.connect(rt.trace(e, d, m, 1), e[None], SIG1, dO)
        Sr = rt.arrivals_spectrum(band, arr, [50e3], 0)
        es = rt.edge_samples(m, rt.sharp_edges(m), 0.3e-3)
        Se = rt.edge_spectrum(band, es, e, e)
        for k, S in (("po", Spo), ("ray", Sr), ("edge", Se), ("both", Sr + Se)):
            out[k].append(peak_db(band.envelope(S)))
        if yaw == 30:
            for k, S in (("po", Spo), ("ray", Sr), ("both", Sr + Se)):
                prof[k] = np.abs(band.envelope(S))
    out = {k: np.array(v) for k, v in out.items()}
    out.update({f"prof_{k}": v for k, v in prof.items()})
    out["r"] = band.r
    return out


def fig_message():
    D = cached("box", run_box)
    yaw, po, ray, both = D["yaw"], D["po"], D["ray"], D["both"]
    fig = plt.figure(figsize=(7.2, 2.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1.15, 1.15], wspace=0.32)
    # a) top view at 30 deg
    ax = fig.add_subplot(gs[0])
    m = box_at(30)
    sx, sy = BOX["size"][0] / 2, BOX["size"][1] / 2
    corners = np.array([[sx, sy], [sx, -sy], [-sx, -sy], [-sx, sy]]) @ rt.rotz(30)[:2, :2].T + BOX["center"][:2]
    ax.add_patch(Polygon(np.c_[-corners[:, 1], corners[:, 0]], closed=True, fc="#e6e8eb", ec=INK, lw=1.0))
    for ang in np.linspace(-4.5, 4.5, 7):
        d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang)), 0.0])
        t, f, _, _ = rt.intersect(np.zeros((1, 3)), d[None], m)
        if f[0] < 0:
            continue
        x = t[0] * d
        dr = d - 2 * (d @ m.n[f[0]]) * m.n[f[0]]
        x2 = x + 0.9 * dr
        ax.plot([0, -x[1]], [0, x[0]], color=GREY, lw=0.6)
        ax.annotate("", xy=(-x2[1], x2[0]), xytext=(-x[1], x[0]),
                    arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.6))
    front = corners[np.argmin(corners[:, 0])]
    for p in corners:
        if np.linalg.norm(p) < np.linalg.norm(BOX["center"][:2]) + 0.05:
            ax.plot(-p[1], p[0], "o", color=MAGENTA, ms=6, zorder=6)
    ax.plot(-front[1], front[0], "o", color=MAGENTA, ms=6, zorder=6)
    triad(ax, 0, 0)
    topview(ax)
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.25, 2.8)
    ax.set_title("a) A Box Turned by 30" + DEG, fontsize=11)
    # b) range profile at 30 deg
    ax = fig.add_subplot(gs[1])
    r = D["r"]
    sel = (r > 1.6) & (r < 2.4)
    ax.plot(r[sel], rt.level_db(D["prof_po"][sel]), color=INK, lw=1.6, label="physical optics (reference)")
    ax.plot(r[sel], np.maximum(rt.level_db(D["prof_ray"][sel]), FLOOR), color=GREY, lw=1.2,
            label="rays only")
    ax.plot(r[sel], rt.level_db(D["prof_both"][sel]), color=MAGENTA, lw=1.0, ls="--", label="rays and edges")
    ax.set_ylim(-75, -25)
    ax.set_xlabel(r"Range $r$ (m)")
    ax.set_ylabel("Echo level (dB)")
    ax.set_title("b) Echo at 30" + DEG, fontsize=11)
    # c) level vs rotation
    ax = fig.add_subplot(gs[2])
    ax.plot(yaw, po, color=INK, lw=1.6)
    ax.plot(yaw, np.maximum(ray, FLOOR + 2), color=GREY, lw=1.2)
    ax.plot(yaw, both, color=MAGENTA, lw=1.0, ls="--")
    ax.set_ylim(FLOOR, 0)
    ax.set_xlim(0, 90)
    ax.set_xticks(range(0, 91, 15))
    ax.set_xlabel("Rotation of the box (" + DEG + ")")
    ax.set_ylabel("Peak echo level (dB)")
    ax.set_title("c) Echo Against Rotation", fontsize=11)
    h = [Line2D([], [], color=INK, lw=1.6), Line2D([], [], color=GREY, lw=1.2),
         Line2D([], [], color=MAGENTA, lw=1.0, ls="--")]
    legend_below(fig, h, ["physical optics (reference)", "specular rays only", "specular rays and edge diffraction"],
                 ncol=3, y=-0.02)
    fig.savefig(FIG / "message.pdf")
    plt.close(fig)
    mid = (yaw >= 15) & (yaw <= 75)
    num("nRayBox", "40,000")
    num("facetMm", 1.5, "{:.1f}")
    num("edgeMm", 0.3, "{:.1f}")
    num("boxW", BOX["size"][0] * 100)
    num("boxH", BOX["size"][2] * 100)
    num("boxR", BOX["center"][0], "{:.0f}")
    num("boxFace", po[0], "{:.0f}")
    num("boxEdgeMin", po[mid].min())
    num("boxEdgeMax", po[mid].max())
    num("boxErr", np.abs(both[mid] - po[mid]).max(), "{:.1f}")
    num("boxRayHole", (ray[mid] < FLOOR + 1).mean() * 100)
    num("sigOne", np.degrees(SIG1))
    # how far the face echo lasts in the ray tracer and in physical optics
    num("boxFaceDeg", yaw[np.nonzero(ray < po[0] - 6)[0][0]])


# ===================================================================================================== 2. rays
R_WALL = 2.0
F2 = 50e3
SIGS = np.radians([2.0, 5.0, 10.0])
COLS3 = [MAGENTA, TEAL, AMBER]


def run_rays():
    e = np.zeros(3)
    wall = rt.quad([R_WALL, 10, -10], [0, -20, 0], [0, 0, 20])
    Ns = np.unique(np.round(np.logspace(np.log10(300), 5, 12)).astype(int))
    seeds = 30
    est = np.full((len(SIGS), len(Ns), seeds), -np.inf)
    for si, s in enumerate(SIGS):
        for ni, n in enumerate(Ns):
            for k in range(seeds):
                rng = np.random.default_rng(1000 * ni + k)
                d, dO = rt.cone_dirs(n, (-30, 30), (-30, 30), rng)
                arr = rt.connect(rt.trace(e, d, wall, 1), e[None], s, dO)
                if arr:
                    est[si, ni, k] = 20 * np.log10(sum(a["A"][0] for a in arr))
    # plates against side length, at 50 kHz
    lam = C / F2
    bs = np.logspace(np.log10(0.01), np.log10(1.5), 22)
    po = []
    for b in bs:
        h = min(lam / 8, b / 20)
        g = (np.arange(int(np.ceil(b / h))) + 0.5) * (b / np.ceil(b / h)) - b / 2
        Y, Z = np.meshgrid(g, g)
        Rr = np.sqrt(R_WALL ** 2 + Y ** 2 + Z ** 2)
        dS = (b / len(g)) ** 2
        po.append(abs((1j / lam) * np.sum((R_WALL / Rr) * np.exp(-2j * np.pi / lam * 2 * Rr) / Rr ** 2) * dS))
    kern = np.zeros((len(SIGS), len(bs)))
    rng = np.random.default_rng(5)
    for bi, b in enumerate(bs):
        plate = rt.quad([R_WALL, b / 2, -b / 2], [0, -b, 0], [0, 0, b])
        lim = np.degrees(np.arctan(b / 2 / R_WALL)) * 1.05
        d, dO = rt.cone_dirs(60000, (-lim, lim), (-lim, lim), rng)
        hits = rt.trace(e, d, plate, 1)
        for si, s in enumerate(SIGS):
            arr = rt.connect(hits, e[None], s, dO)
            kern[si, bi] = sum(a["A"][0] for a in arr) if arr else 0.0
    return dict(Ns=Ns, est=est, bs=bs, po=np.array(po), kern=kern)


def fig_rays():
    D = cached("rays", run_rays)
    lam = C / F2
    true_db = 20 * np.log10(1 / (2 * R_WALL))
    fig = plt.figure(figsize=(7.2, 2.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1.15, 1.15], wspace=0.32)
    # a) fan of rays on a wall, weights for sigma = 5 deg
    ax = fig.add_subplot(gs[0])
    s = SIGS[1]
    for ang in np.arange(-36, 36.1, 3.0):
        a = np.radians(ang)
        x = np.array([R_WALL, R_WALL * np.tan(a)])
        dr = np.array([-np.cos(a), np.sin(a)])
        to_m = -x / np.linalg.norm(x)
        delta = np.arccos(np.clip(dr @ to_m, -1, 1))
        w = np.exp(-delta ** 2 / (2 * s ** 2))
        col = MAGENTA if w > 0.05 else GREY
        lw = 0.5 + 1.5 * w
        x2 = x + 1.6 * dr
        ax.plot([0, -x[1]], [0, x[0]], color=col, lw=lw, alpha=0.9 if w > 0.05 else 0.5)
        ax.plot([-x[1], -x2[1]], [x[0], x2[0]], color=col, lw=lw, ls=":", alpha=0.9 if w > 0.05 else 0.5)
    ax.plot([1.6, -1.6], [R_WALL, R_WALL], color=INK, lw=2.5)
    hw = R_WALL * np.tan(s / 2)
    xf = np.sqrt(lam * R_WALL / 2)
    ax.plot([hw, -hw], [R_WALL + 0.08, R_WALL + 0.08], color=MAGENTA, lw=3)
    ax.plot([xf, -xf], [R_WALL + 0.16, R_WALL + 0.16], color=INK, lw=1.2)
    ax.text(0, R_WALL + 0.22, "Fresnel zone", ha="center", va="bottom", fontsize=8)
    triad(ax, 0, 0)
    topview(ax)
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-0.3, 2.6)
    ax.set_title("a) Rays on a Wall", fontsize=11)
    # b) convergence against the number of rays
    ax = fig.add_subplot(gs[1])
    Ns = D["Ns"]
    for si in range(len(SIGS)):
        e = np.clip(D["est"][si] - true_db, -12, 12)
        med = np.median(e, axis=1)
        lo, hi = np.percentile(e, [10, 90], axis=1)
        ax.fill_between(Ns, lo, hi, color=COLS3[si], alpha=0.18, lw=0)
        ax.semilogx(Ns, med, color=COLS3[si], lw=1.4)
    ax.axhline(0, color=INK, lw=1.0, ls="--")
    ax.set_ylim(-12, 6)
    ax.set_xlabel(r"Number of rays $N_{\mathrm{ray}}$ in the cone")
    ax.set_ylabel("Error against $1/(2r)$ (dB)")
    ax.set_title("b) A Wall at 2 m", fontsize=11)
    # c) plates
    ax = fig.add_subplot(gs[2])
    bs = D["bs"] * 100
    ax.loglog(bs, D["po"], color=INK, lw=1.6)
    for si in range(len(SIGS)):
        ax.loglog(bs, D["kern"][si], color=COLS3[si], lw=1.2, ls="--")
    ax.loglog(bs, np.full_like(bs, 1 / (2 * R_WALL)), color=INK, lw=0.8, ls=":")
    ax.loglog(bs, (D["bs"] ** 2 / (lam * R_WALL ** 2)), color=INK, lw=0.8, ls=":")
    ax.set_ylim(1e-4, 1)
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1])
    ax.set_yticklabels(["$-80$", "$-60$", "$-40$", "$-20$", "0"])
    ax.set_xlabel(r"Side of the plate $b$ (cm)")
    ax.set_ylabel("Echo level (dB)")
    ax.set_title("c) A Square Plate at 2 m, 50 kHz", fontsize=11)
    h = [Line2D([], [], color=INK, lw=1.6)] + [Line2D([], [], color=c, lw=1.4) for c in COLS3]
    legend_below(fig, h, ["exact (image source, physical optics)"] +
                 [rf"lobe $\sigma_\delta$ = {np.degrees(s):.0f}" + DEG for s in SIGS], ncol=4, y=-0.05)
    fig.savefig(FIG / "rays.pdf")
    plt.close(fig)
    num("rWall", R_WALL)
    num("wallDb", true_db, "{:.0f}")
    num("sigA", np.degrees(SIGS[0]))
    num("sigB", np.degrees(SIGS[1]))
    num("sigC", np.degrees(SIGS[2]))
    num("kernHalfCm", hw * 100)
    num("fresHalfCm", xf * 100)
    # rays needed for 1 dB (median abs error over seeds < 1 dB) for sigma = 2 and 10 deg
    for si, nm in ((0, "nRayA"), (2, "nRayC")):
        e = np.abs(D["est"][si] - true_db)
        ok = np.nonzero(np.percentile(e, 90, axis=1) < 1.0)[0]
        num(nm, f"{int(Ns[ok[0]]):,}" if len(ok) else "more than 100,000")
    # the size at which each lobe matches physical optics, against lambda / (sqrt(2 pi) sigma)
    lobes = []
    for si, s in enumerate(SIGS):
        d = np.log(D["kern"][si]) - np.log(D["po"])
        far = D["bs"] < 0.3
        k = np.nonzero(far[:-1] & (np.sign(d[:-1]) != np.sign(d[1:])))[0]
        lobes.append(D["bs"][k[0]] * 100 if len(k) else np.nan)
    num("matchA", lobes[0])
    num("matchB", lobes[1])
    num("matchC", lobes[2], "{:.1f}")
    num("matchThB", lam / (np.sqrt(2 * np.pi) * SIGS[1]) * 100)
    num("matchThA", lam / (np.sqrt(2 * np.pi) * SIGS[0]) * 100, "{:.1f}")   # from the equation, for the text
    num("matchThC", lam / (np.sqrt(2 * np.pi) * SIGS[2]) * 100, "{:.1f}")
    num("lamFifty", lam * 1000, "{:.1f}")


# ===================================================================================================== 3. bounces
ROOM = dict(size=np.array([6.0, 4.0, 3.0]))
SENSOR3 = np.array([1.6, 1.3, 1.1])
MIC3 = SENSOR3 + np.array([0.12, 0.15, 0.09])  # one microphone about 20 cm from the emitter
NB = 3


def image_sources(e, m, size, order):
    lims = [(0.0, size[0]), (0.0, size[1]), (0.0, size[2])]
    planes = [(0, 0.0), (0, size[0]), (1, 0.0), (1, size[1]), (2, 0.0), (2, size[2])]   # sid 0..5 of rt.box

    def mirror(p, k):
        ax, c = planes[k]
        q = p.copy()
        q[ax] = 2 * c - q[ax]
        return q

    out = []
    seqs = [[k] for k in range(6)]
    cand = {1: 6}
    for o in range(1, order + 1):
        if o > 1:
            seqs = [s + [k] for s in seqs for k in range(6) if k != s[-1]]
            cand[o] = len(seqs)
        for s in seqs:
            imgs = [e]
            for k in s:
                imgs.append(mirror(imgs[-1], k))
            P = m.copy()
            ok = True
            for j in range(len(s), 0, -1):
                ax, c = planes[s[j - 1]]
                T = imgs[j]
                den = T[ax] - P[ax]
                if abs(den) < 1e-12:
                    ok = False
                    break
                t = (c - P[ax]) / den
                if not (1e-9 < t < 1 - 1e-9):
                    ok = False
                    break
                X = P + t * (T - P)
                for a2 in range(3):
                    if a2 != ax and not (lims[a2][0] - 1e-9 <= X[a2] <= lims[a2][1] + 1e-9):
                        ok = False
                if not ok:
                    break
                P = X
            if ok:
                key = 0
                for k in s:
                    key = key * 4096 + k + 1
                L = np.linalg.norm(imgs[-1] - m)
                out.append((key, o, L, 1.0 / L))
    return out, cand


def run_bounces():
    e = SENSOR3
    room = rt.box(ROOM["size"], center=ROOM["size"] / 2)
    n = 400000
    d = rt.fibonacci_dirs(n, np.random.default_rng(3))
    arr = rt.connect(rt.trace(e, d, room, NB), MIC3[None], np.radians(3.0), 4 * np.pi / n)
    img, cand = image_sources(e, MIC3, ROOM["size"], NB)
    # match every valid image source with the ray echo of the same set of walls and nearly the same path length
    used = set()
    rows = []
    for k, o, L, A in img:
        sk = rt.set_key(k)
        best = None
        for j, a in enumerate(arr):
            if a["key"] == sk and abs(a["L"] - L) < 0.03 and j not in used:
                best = j
        if best is not None:
            used.add(best)
        rows.append((k, o, L, A, arr[best]["A"][0] if best is not None else 0.0))
    extra = np.array([[a["L"], a["A"][0], a["bounce"]] for j, a in enumerate(arr) if j not in used])
    return dict(rows=np.array(rows), cand=np.array([cand[o] for o in range(1, NB + 1)]), n=n, extra=extra)


def fig_bounces():
    D = cached("bounces", run_bounces)
    rows = D["rows"]
    o, L, A, Ar = rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw=dict(width_ratios=[1.7, 1], wspace=0.25))
    ax = axs[0]
    cols = {1: MAGENTA, 2: TEAL, 3: AMBER}
    for k in (1, 2, 3):
        s = o == k
        ax.plot(L[s], 20 * np.log10(A[s]), "o", mfc="none", mec=INK, ms=7, mew=0.9)
        ax.plot(L[s], 20 * np.log10(np.maximum(Ar[s], 1e-6)), ".", color=cols[k], ms=7)
    lv = 20 * np.log10(A)
    ax.set_ylim(5 * np.floor(lv.min() / 5) - 2, 5 * np.ceil(lv.max() / 5) + 2)
    ax.set_xlim(0, np.ceil(L.max()) + 1)
    ax.set_xlabel(r"Path length $R_{\mathrm{tot}}$ (m)")
    ax.set_ylabel("Echo level (dB)")
    ax.set_title("a) Echoes of a Shoebox Room, up to Three Bounces", fontsize=11)
    ax = axs[1]
    cand = D["cand"]
    valid = np.array([(o == k).sum() for k in (1, 2, 3)])
    found = np.array([((o == k) & (Ar > 0)).sum() for k in (1, 2, 3)])
    x = np.arange(1, 4)
    ax.bar(x - 0.27, cand, 0.26, color=GREY)
    ax.bar(x, valid, 0.26, color=INK)
    ax.bar(x + 0.27, found, 0.26, color=MAGENTA)
    for xi, v in zip(x, cand):
        ax.text(xi - 0.27, v + 3, f"{v}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xlabel("Order (number of bounces)")
    ax.set_ylabel("Number of image sources")
    ax.set_title("b) Candidates and Valid Paths", fontsize=11)
    h = [Line2D([], [], color=INK, marker="o", mfc="none", ls="none"),
         Line2D([], [], color=MAGENTA, marker=".", ls="none", ms=8), Line2D([], [], color=TEAL, marker=".", ls="none", ms=8),
         Line2D([], [], color=AMBER, marker=".", ls="none", ms=8),
         plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=INK),
         plt.Rectangle((0, 0), 1, 1, color=MAGENTA)]
    legend_below(fig, h, ["image source (17.1)", "rays, 1 bounce", "rays, 2 bounces", "rays, 3 bounces",
                          "candidate sequences", "valid image sources", "found by the rays"], ncol=4, y=-0.06)
    fig.savefig(FIG / "bounces.pdf")
    plt.close(fig)
    good = Ar > 0
    err = 20 * np.log10(Ar[good] / A[good])
    num("roomL", ROOM["size"][0])
    num("roomW", ROOM["size"][1])
    num("roomH", ROOM["size"][2])
    num("nRayRoom", f"{int(D['n']):,}")
    num("nImg", len(rows))
    num("nFound", good.sum())
    num("candThree", cand[2])
    num("validThree", valid[2])
    num("roomErr", np.abs(err).max(), "{:.1f}")
    num("roomErrMed", np.median(np.abs(err)), "{:.1f}")
    ex = np.atleast_2d(D["extra"])
    num("nExtra", len(ex) if ex.size else 0)
    num("extraMax", 20 * np.log10(ex[:, 1].max()) if ex.size else -99)
    print("extra arrivals (L, dB, bounce):", [(round(x[0], 2), round(20 * np.log10(x[1]), 1), int(x[2]))
                                              for x in ex[np.argsort(-ex[:, 1])][:8]] if ex.size else None)


# ===================================================================================================== 4. edges
def run_edges():
    e = np.zeros(3)
    band = rt.Band(0.0175)
    m = box_at(30)
    edges = rt.sharp_edges(m)
    total = sum(np.linalg.norm(b - a) for a, b, _ in edges)
    ref = band.envelope(rt.edge_spectrum(band, rt.edge_samples(m, edges, 0.1e-3), e, e))
    Ms = np.unique(np.round(np.logspace(2, 5, 13)).astype(int))
    err_reg, err_rnd = [], []
    for M in Ms:
        y = band.envelope(rt.edge_spectrum(band, rt.edge_samples(m, edges, total / M), e, e))
        err_reg.append(np.linalg.norm(y - ref) / np.linalg.norm(ref))
        ee = []
        for k in range(20):
            es = rt.edge_samples(m, edges, None, rng=np.random.default_rng(k), n_random=M)
            ee.append(np.linalg.norm(band.envelope(rt.edge_spectrum(band, es, e, e)) - ref) / np.linalg.norm(ref))
        err_rnd.append(ee)
    # constant strength (omnidirectional diffraction points) against the physical-optics edge strength
    yaws = np.arange(4, 87, 2.0)
    po_edge, const = [], []
    for yaw in yaws:
        mm = box_at(yaw)
        es = rt.edge_samples(mm, rt.sharp_edges(mm), 0.3e-3)
        po_edge.append(peak_db(band.envelope(rt.edge_spectrum(band, es, e, e))))
        u = e - es["x"]
        lit = np.zeros(len(u), bool)
        for j in range(2):
            n = es["n"][:, j]
            lit |= (np.einsum("ij,ij->i", n, n) > 0.5) & (np.einsum("ij,ij->i", n, u) > 0)
        R = np.linalg.norm(u, axis=1)
        const.append(peak_db(band.envelope(band.deposit(2 * R, lit * es["dl"] / R ** 2))))
    return dict(Ms=Ms, err_reg=np.array(err_reg), err_rnd=np.array(err_rnd), total=total, yaws=yaws,
                po_edge=np.array(po_edge), const=np.array(const))


def draw_mesh(ax, m, color="#dfe3e8", alpha=1.0, lw=0.15):
    P = m.V[m.F]
    Q = np.stack([-P[..., 1], P[..., 0], P[..., 2]], axis=-1)
    pc = Poly3DCollection(Q, facecolor=color, edgecolor="#b8bec6", linewidths=lw, alpha=alpha)
    ax.add_collection3d(pc)


def fig_edges():
    D = cached("edges", run_edges)
    fig = plt.figure(figsize=(11, 3.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.1, 1.1], wspace=0.3)
    ax = fig.add_subplot(gs[0], projection="3d")
    m = box_at(30) + rt.cylinder(0.06, 0.8, center=[2.0, -0.55, -0.1], nseg=24)
    draw_mesh(ax, m)
    E = rt.sharp_edges(m)
    seg = [np.array([[-a[1], a[0], a[2]], [-b[1], b[0], b[2]]]) for a, b, _ in E]
    ax.add_collection3d(Line3DCollection(seg, colors=MAGENTA, linewidths=1.8))
    es = rt.edge_samples(m, E, None, rng=np.random.default_rng(1), n_random=150)
    ax.scatter(-es["x"][:, 1], es["x"][:, 0], es["x"][:, 2], s=5, color=INK, depthshade=False)
    ax.set_xlim(-0.3, 0.7)
    ax.set_ylim(1.6, 2.4)
    ax.set_zlim(-0.55, 0.55)
    ax.set_box_aspect((1.0, 0.8, 1.1), zoom=1.45)
    ax.set_axis_off()
    ax.view_init(elev=22, azim=-110)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_title("a) Sharp Edges of a Mesh", fontsize=11)
    ax = fig.add_subplot(gs[1])
    Ms = D["Ms"]
    lam4 = C / 80e3 / 4
    ax.loglog(Ms, D["err_reg"], color=MAGENTA, lw=1.4, marker="o", ms=3)
    med = np.median(D["err_rnd"], axis=1)
    lo, hi = np.percentile(D["err_rnd"], [10, 90], axis=1)
    ax.fill_between(Ms, lo, hi, color=TEAL, alpha=0.2, lw=0)
    ax.loglog(Ms, med, color=TEAL, lw=1.4, marker="o", ms=3)
    ax.axvline(D["total"] / lam4, color=INK, lw=0.8, ls=":")
    ax.text(D["total"] / lam4 * 1.15, 3, r"spacing $\lambda/4$ at 80 kHz", fontsize=8, rotation=90, va="top")
    ax.set_ylim(1e-3, 5)
    ax.set_xlabel(r"Number of diffraction points $N_{\mathrm{d}}$")
    ax.set_ylabel("Relative error of the echo")
    ax.set_title("b) Regular Against Random Points", fontsize=11)
    ax = fig.add_subplot(gs[2])
    B = cached("box", run_box)
    ax.plot(B["yaw"], B["po"], color=INK, lw=1.6)
    ax.plot(D["yaws"], D["po_edge"], color=MAGENTA, lw=1.4, ls="--")
    k45 = np.argmin(abs(D["yaws"] - 45))
    ax.plot(D["yaws"], D["const"] - D["const"][k45] + D["po_edge"][k45], color=AMBER, lw=1.4)
    ax.set_xlim(0, 90)
    ax.set_ylim(-60, -20)
    ax.set_xticks(range(0, 91, 15))
    ax.set_xlabel("Rotation of the box (" + DEG + ")")
    ax.set_ylabel("Peak echo level (dB)")
    ax.set_title("c) Strength of an Edge", fontsize=11)
    h = [Line2D([], [], color=MAGENTA, lw=1.4), Line2D([], [], color=TEAL, lw=1.4),
         Line2D([], [], color=AMBER, lw=1.4), Line2D([], [], color=INK, lw=1.6)]
    legend_below(fig, h, ["regular points, physical-optics edge strength", "random points (Monte Carlo)",
                          "constant strength, fitted at 45" + DEG, "physical optics (reference)"], ncol=4, y=-0.09)
    fig.savefig(FIG / "edges.pdf")
    plt.close(fig)
    num("edgeLen", D["total"], "{:.1f}")
    num("mQuarter", f"{int(round(D['total'] / lam4, -2)):,}")
    q = np.argmin(abs(Ms - D["total"] / lam4))
    num("errRegQ", D["err_reg"][q] * 100, "{:.1f}")
    i = np.argmin(abs(Ms - 1000))
    num("errRegK", D["err_reg"][i] * 100, "{:.1f}")
    num("errRndK", np.median(D["err_rnd"][i]) * 100)
    num("mK", f"{int(Ms[i]):,}")
    j = len(Ms) - 1
    num("errRndMax", np.median(D["err_rnd"][j]) * 100, "{:.0f}")
    num("mMax", f"{int(Ms[j]):,}")
    dc = D["const"] - D["const"][k45] + D["po_edge"][k45] - D["po_edge"]
    num("constSpread", np.abs(dc).max(), "{:.0f}")


# ===================================================================================================== 5. ears
# Three point reflectors in front of the bat (Jan, 15.2 review v1: "talk about point reflectors, the leaves bring
# complexity"). Each point is one echo path, whose last leg gives its direction of arrival at the head.
POINTS = [(35.0, 10.0, 0.45), (0.0, -25.0, 0.60), (-30.0, 5.0, 0.75)]     # theta, varphi (deg), range (m)
SIG_P = 0.01                                                            # echo length of each point (m)


def unit(th, ph):
    return np.array([np.cos(np.radians(ph)) * np.cos(np.radians(th)), np.cos(np.radians(ph)) * np.sin(np.radians(th)),
                     np.sin(np.radians(ph))])


def hrtf():
    H = np.load(DATA / "hrtf_pdisc.npz")
    return {k: H[k] for k in H.files}


def hrtf_gain(H, ear, doa, f):
    th = np.degrees(np.arctan2(doa[1], doa[0]))
    ph = np.degrees(np.arcsin(np.clip(doa[2], -1, 1)))
    i = int(np.argmin(abs(H["az"] - th)))
    j = int(np.argmin(abs(H["el"] - ph)))
    return 10 ** (np.interp(f, H["f"] * 1e3, H[ear][i, j].astype(float)) / 20)


def run_ears():
    H = hrtf()
    ears = {"L": H["ear_left"], "R": H["ear_right"]}
    f = np.linspace(25e3, 115e3, 181)
    out = dict(f=f, omni=[], L=[], R=[])
    for th, ph, r in POINTS:
        p = r * unit(th, ph)
        r1 = np.linalg.norm(p)                                  # from the nostrils (at the origin) to the point
        for key in ("L", "R"):
            r2 = np.linalg.norm(p - ears[key])
            A = SIG_P / (r1 * r2) * np.ones_like(f)              # point echo of 15.1, flat over frequency
            if key == "L":
                out["omni"].append(20 * np.log10(A))
            out[key].append(20 * np.log10(A * hrtf_gain(H, key, (p - ears[key]) / r2, f)))
    return {k: np.array(v) for k, v in out.items()}


def fig_ears():
    D = cached("ears_points", run_ears)
    H = hrtf()
    # Jan, 15.2 v2: "could we make these figures wider without increasing height?": the same height, the panels
    # spread over the whole width
    fig = plt.figure(figsize=(7.2, 2.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.35, 1.35], wspace=0.38, left=0.075, right=0.99)
    ax = fig.add_subplot(gs[0])
    for k, (th, ph, r) in enumerate(POINTS):
        u = np.array([np.cos(np.radians(th)), np.sin(np.radians(th))]) * r * np.cos(np.radians(ph))
        for ear, ls in ((H["ear_left"], "-"), (H["ear_right"], ":")):
            ax.plot([-ear[1], -u[1]], [ear[0], u[0]], color=COLS3[k], lw=0.7, ls=ls)
        ax.plot(-u[1], u[0], "o", color=COLS3[k], ms=6)
        ax.text(-u[1], u[0] + 0.06, f"{k + 1}", ha="center", fontsize=9)
    triad(ax, 0, 0, s=0.12)
    topview(ax)
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.1, 0.85)
    ax.set_title("a) Three Point Reflectors", fontsize=11)
    f = D["f"] / 1e3
    for pi, (key, title) in enumerate((("L", "b) Left Ear"), ("R", "c) Right Ear"))):
        ax = fig.add_subplot(gs[pi + 1])
        for k in range(3):
            ax.plot(f, D["omni"][k], color=COLS3[k], lw=0.8, ls=":")
            ax.plot(f, D[key][k], color=COLS3[k], lw=1.5)
        ax.set_xlim(25, 115)
        lo = 10 * np.floor(min(D["L"].min(), D["R"].min(), D["omni"].min()) / 10)
        hi = 10 * np.ceil(max(D["L"].max(), D["R"].max(), D["omni"].max()) / 10)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(r"Frequency $f$ (kHz)")
        ax.set_ylabel("Echo level at the ear (dB)")
        ax.set_title(title, fontsize=11)
    labs = [rf"point {k + 1}: $\theta$ = {th:.0f}" + DEG + rf", $\varphi$ = {ph:.0f}" + DEG
            for k, (th, ph, r) in enumerate(POINTS)]
    h = [Line2D([], [], color=c, lw=1.5) for c in COLS3] + [Line2D([], [], color=INK, lw=0.8, ls=":")]
    legend_below(fig, h, labs + ["without the ear"], ncol=4, y=-0.05)
    fig.savefig(FIG / "ears.pdf")
    plt.close(fig)
    num("ptSigCm", SIG_P * 100)
    fsel = (D["f"] >= 40e3) & (D["f"] <= 100e3)
    ild = (D["L"] - D["R"])[:, fsel].mean(1)
    num("ildOne", ild[0])
    num("ildThree", ild[2])
    num("ptRangeA", POINTS[0][2] * 100)
    num("ptRangeC", POINTS[2][2] * 100)
    sp = (D["L"] - D["omni"])[:, fsel]
    num("hrtfSpread", (sp.max(1) - sp.min(1)).max())


# ===================================================================================================== 6. eRTIS
Z0, Z1 = -1.0, 1.6
POLY = [(-0.5, -1.2), (1.5, -1.2), (1.5, -1.5), (2.4, -1.5), (2.4, -1.2), (4.5, -1.2), (4.5, 1.6), (-0.5, 1.6)]
COLUMN = dict(size=(0.4, 0.4, Z1 - Z0), center=(3.0, 0.35, (Z0 + Z1) / 2), yaw=25.0)
POLE = dict(r=0.05, center=(1.8, 0.6, (Z0 + Z1) / 2))
BEAM = dict(az=60.0, el=40.0)       # a crude emitter beam: sound only within these limits (deg)


def in_beam(e, X):
    v = X - e
    az = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    el = np.degrees(np.arcsin(v[:, 2] / np.linalg.norm(v, axis=1)))
    return (abs(az) <= BEAM["az"]) & (abs(el) <= BEAM["el"])


def room_scene(extra=None):
    m = rt.room(POLY, Z0, Z1, gamma=0.95)
    m = m + rt.box(COLUMN["size"], center=COLUMN["center"], yaw=COLUMN["yaw"], gamma=0.95)
    m = m + rt.cylinder(POLE["r"], Z1 - Z0, center=POLE["center"], nseg=48, gamma=0.95)
    if extra is not None:
        m = m + extra
    return m


def vertical_edges(m):
    """Sharp edges without those in the floor and ceiling planes (no floor and ceiling in this scene)."""
    return [E for E in rt.sharp_edges(m) if not (abs(E[0][2] - E[1][2]) < 1e-6 and
                                                 min(abs(E[0][2] - Z0), abs(E[0][2] - Z1)) < 1e-6)]


def ertis_pos():
    p = scipy.io.loadmat(DATA / "mic_coordinates.mat")["mic_pos_final_pos"] / 1e3
    p = p - p.mean(0)
    return np.c_[np.zeros(len(p)), p]                       # (0, p_y(i), p_z(i))


def das_scape(band, X, mics, thetas):
    """Delay-and-sum in the horizontal plane: P(r, theta) = |s^BF|^2 of the band-limited analytic signals."""
    P = np.zeros((len(thetas), band.n))
    for k, th in enumerate(np.radians(thetas)):
        tau = np.sin(th) * mics[:, 1] / C
        Y = (X * np.exp(-2j * np.pi * band.f[None] * tau[:, None])).mean(0)
        P[k] = np.abs(band.envelope(Y)) ** 2
    return P


def run_ertis():
    mics = ertis_pos()
    e = np.zeros(3)
    m = room_scene()
    band = rt.Band(0.036)
    rng = np.random.default_rng(21)
    d, dO = rt.cone_dirs(500000, (-BEAM["az"], BEAM["az"]), (-BEAM["el"], BEAM["el"]), rng)
    arr = rt.connect(rt.trace(e, d, m, 2), mics, np.radians(3.0), dO, mesh=m, shadow_to=e)
    es = rt.edge_samples(m, vertical_edges(m), 0.4e-3)
    vis = rt.visible(np.repeat(e[None], len(es["x"]), 0), es["x"] + 1e-3 * (e - es["x"]), m) & in_beam(e, es["x"])
    Xr = np.array([rt.arrivals_spectrum(band, arr, [50e3], i) for i in range(len(mics))])
    Xe = np.array([rt.edge_spectrum(band, es, e, mic, vis) for mic in mics])
    th = np.arange(-90, 90.1, 1.0)
    keep = band.r < 6.0
    return dict(th=th, r=band.r[keep], P_ray=das_scape(band, Xr, mics, th)[:, keep],
                P_both=das_scape(band, Xr + Xe, mics, th)[:, keep], P_edge=das_scape(band, Xe, mics, th)[:, keep],
                n_arr=len(arr), n_edge=len(es["x"]),
                n_faces=len(m.F))


def room_reflectors():
    """(r, theta) of the reflectors we expect, for the markers: door frame, room corners, column, pole, back wall."""
    pts = [(1.5, -1.2), (2.4, -1.2), (4.5, -1.2), (4.5, 1.6)]
    c = np.array(COLUMN["center"][:2])
    sx = COLUMN["size"][0] / 2
    corners = np.array([[sx, sx], [sx, -sx], [-sx, -sx], [-sx, sx]]) @ rt.rotz(COLUMN["yaw"])[:2, :2].T + c
    vis = sorted(corners, key=lambda p: np.linalg.norm(p))[:3]
    pts += [tuple(p) for p in vis]
    pole = np.array(POLE["center"][:2])
    pts.append(tuple(pole - POLE["r"] * pole / np.linalg.norm(pole)))
    pts.append((4.5, 0.0))
    return [(np.hypot(x, y), np.degrees(np.arctan2(y, x))) for x, y in pts], pts


def draw_room(ax):
    P = np.array(POLY + [POLY[0]])
    ax.plot(-P[:, 1], P[:, 0], color=INK, lw=1.6)
    c = np.array(COLUMN["center"][:2])
    sx = COLUMN["size"][0] / 2
    corners = np.array([[sx, sx], [sx, -sx], [-sx, -sx], [-sx, sx]]) @ rt.rotz(COLUMN["yaw"])[:2, :2].T + c
    ax.add_patch(Polygon(np.c_[-corners[:, 1], corners[:, 0]], closed=True, fc="#e6e8eb", ec=INK, lw=1.0))
    ax.add_patch(plt.Circle((-POLE["center"][1], POLE["center"][0]), POLE["r"], fc="#e6e8eb", ec=INK, lw=1.0))


def fig_ertis():
    D = cached("ertis", run_ertis)
    rt_, pts = room_reflectors()
    fig = plt.figure(figsize=(7.2, 2.7))
    gs = fig.add_gridspec(1, 4, width_ratios=[0.75, 1.1, 1.1, 0.05], wspace=0.45)
    ax = fig.add_subplot(gs[0])
    draw_room(ax)
    for x, y in pts:
        ax.plot(-y, x, "^", mfc="none", mec=INK, ms=6)
    triad(ax, 0, 0, s=0.35)
    topview(ax)
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-0.6, 4.8)
    ax.set_title("a) A Meshed Room", fontsize=11)
    th = D["th"]
    ref = D["P_both"].max()
    for k, (key, title) in enumerate((("P_both", "b) Rays and Edges"), ("P_edge", "c) Edge Echoes"))):
        ax = fig.add_subplot(gs[k + 1])
        P, r = pool(D[key], D["r"])
        img = 10 * np.log10(np.maximum(P / P.max(), 1e-8)).T
        im = ax.imshow(img, origin="lower", aspect="auto", extent=[th[0] - 0.5, th[-1] + 0.5, r[0], r[-1]],
                       cmap=CMAP, vmin=-40, vmax=0, rasterized=True)
        for rr, tt in rt_:
            ax.plot(tt, rr - 0.16, "^", mfc="none", mec="w", ms=5, mew=0.9)
        ax.set_xlim(-90, 90)
        ax.set_ylim(0.5, 5.5)
        ax.set_xticks([-90, -45, 0, 45, 90])
        ax.set_xlabel(r"Azimuth $\theta$ (" + DEG + ")")
        ax.set_ylabel(r"Range $r$ (m)")
        ax.set_title(title, fontsize=11)
        ax.grid(False)
    cax = fig.add_subplot(gs[3])
    pos = ax.get_position()                          # color bar close to panel c, as tall as it
    cax.set_position([pos.x1 + 0.015, pos.y0, 0.015, pos.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Energyscape (dB)", fontsize=9)
    fig.savefig(FIG / "ertis.pdf")
    plt.close(fig)
    num("nFaces", int(D["n_faces"]))
    num("nRayErtis", "500,000")
    num("beamAz", BEAM["az"])
    num("beamEl", BEAM["el"])
    e_db = 10 * np.log10(D["P_edge"].max() / ref)
    num("edgeScapeMax", e_db)
    num("nEdgePts", f"{int(D['n_edge']):,}")
    P = np.array(POLY)
    num("roomWidthE", P[:, 1].max() - (-1.2), "{:.1f}")        # width without the door recess
    num("roomLengthE", P[:, 0].max() - P[:, 0].min(), "{:.0f}")
    num("roomHeightE", Z1 - Z0, "{:.1f}")
    num("colCm", COLUMN["size"][0] * 100)
    num("poleCm", POLE["r"] * 100)


# ===================================================================================================== 7. drive
PINGS = np.arange(0.0, 2.01, 0.05)
PED = dict(r=0.18, h=1.7, x=3.6, y0=1.2, y1=-0.9)


def run_drive():
    band = rt.Band(0.03)
    rng = np.random.default_rng(31)
    out = []
    for k, xs in enumerate(PINGS):
        y = PED["y0"] + (PED["y1"] - PED["y0"]) * k / (len(PINGS) - 1)
        ped = rt.cylinder(PED["r"], PED["h"], center=[PED["x"], y, Z0 + PED["h"] / 2], nseg=32, gamma=0.7)
        m = room_scene(ped)
        e = np.array([xs, 0.0, 0.0])
        d, dO = rt.cone_dirs(150000, (-BEAM["az"], BEAM["az"]), (-BEAM["el"], BEAM["el"]), rng)
        arr = rt.connect(rt.trace(e, d, m, 2), e[None], np.radians(3.0), dO, mesh=m, shadow_to=e)
        es = rt.edge_samples(m, [E for E in vertical_edges(m) if not abs(E[0][2] - Z0) < 1e-6], 0.4e-3)
        vis = rt.visible(np.repeat(e[None], len(es["x"]), 0), es["x"] + 1e-3 * (e - es["x"]), m) & in_beam(e, es["x"])
        X = rt.arrivals_spectrum(band, arr, [50e3], 0) + rt.edge_spectrum(band, es, e, e, vis)
        out.append(np.abs(band.envelope(X)))
    keep = band.r < 5.0
    return dict(img=np.array(out)[:, keep], r=band.r[keep])


def fig_drive():
    D = cached("drive", run_drive)
    fig = plt.figure(figsize=(7.2, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1.6, 0.04], wspace=0.25)
    ax = fig.add_subplot(gs[0])
    draw_room(ax)
    ax.annotate("", xy=(0, PINGS[-1]), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=MAGENTA, lw=1.6))
    ax.add_patch(plt.Circle((-PED["y0"], PED["x"]), PED["r"], fc="none", ec=GREY, lw=1.0, ls="--"))
    ax.add_patch(plt.Circle((-PED["y1"], PED["x"]), PED["r"], fc="#e6e8eb", ec=INK, lw=1.0))
    ax.annotate("", xy=(-PED["y1"] - 0.25, PED["x"]), xytext=(-PED["y0"] + 0.25, PED["x"]),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.0))
    triad(ax, 0, 0, s=0.35)
    topview(ax)
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-0.6, 4.8)
    ax.set_title("a) A Drive and a Pedestrian", fontsize=11)
    ax = fig.add_subplot(gs[1])
    P, r = pool(D["img"], D["r"])
    img = 20 * np.log10(np.maximum(P / P.max(), 1e-6))
    im = ax.imshow(img, origin="lower", aspect="auto", cmap=CMAP, vmin=-50, vmax=0, rasterized=True,
                   extent=[r[0], r[-1], PINGS[0] - 0.05, PINGS[-1] + 0.05])
    # mark the pedestrian's track (Fable review of Part 6): its range at an early ping where nothing hides it
    ks = np.arange(len(PINGS))
    y_tr = PED["y0"] + (PED["y1"] - PED["y0"]) * ks / (len(PINGS) - 1)
    r_tr = np.hypot(PED["x"] - PINGS, y_tr) - PED["r"]
    lev = np.array([D["img"][k, np.argmin(abs(D["r"] - r_tr[k]))] for k in ks])
    k_mark = int(ks[(ks > 5) & (ks < len(ks) - 5)][np.argmax(lev[(ks > 5) & (ks < len(ks) - 5)])])
    r_mark = r_tr[k_mark]
    print("pedestrian marked at ping", k_mark, "range", r_mark)
    ax.annotate("pedestrian", xy=(r_mark, PINGS[k_mark]), xytext=(r_mark + 1.0, PINGS[k_mark] + 0.3),
                color="w", fontsize=8, ha="left", va="center",
                arrowprops=dict(arrowstyle="-|>", color="w", lw=0.9))
    ax.set_xlim(0.3, 5.0)
    ax.set_xlabel(r"Range $r$ (m)")
    ax.set_ylabel("Distance driven (m)")
    ax.set_title("b) One Ping Every 5 cm, One Microphone", fontsize=11)
    ax.grid(False)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[2]))
    cb.set_label("Echo level (dB)", fontsize=9)
    fig.savefig(FIG / "drive.pdf")
    plt.close(fig)
    num("nPings", len(PINGS))
    num("nRayDrive", "150,000")
    num("pedR", PED["r"] * 100)


def fig_head():
    """The mesh of P. discolor next to the HRTF level of its two ears on LAEAP discs at three frequencies (Jan, 15.2
    v2: "maybe show some leap discs of pdisc hrtf here?"). Each disc is in dB re its own maximum."""
    from laeap import disk, from_azel
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    H = hrtf()
    mesh = plt.imread(HERE.parent / "photos" / "library" / "pdisc_mesh.jpg")
    freqs = (40, 60, 80)
    fig = plt.figure(figsize=(7.2, 2.75))
    ax = fig.add_axes([0.0, 0.08, 0.44, 0.8])
    ax.imshow(mesh)
    ax.set_axis_off()
    ax.set_title("a) The Mesh, Front and Left Side", loc="left", fontsize=8.5)
    x0, w, g = 0.47, 0.142, 0.012
    for r, (key, ear) in enumerate((("L", "Left"), ("R", "Right"))):
        for c, f0 in enumerate(freqs):
            k = int(np.argmin(abs(H["f"] - f0)))
            M = H[key][:, :, k].astype(float)
            X, Y, img = from_azel(M - np.nanmax(M), H["az"], H["el"])
            ax = fig.add_axes([x0 + c * (w + g), 0.5 - r * 0.44, w, 0.4])
            disk(ax, X, Y, np.maximum(img, -30), -30, 0, CMAP)
            letter = "bcdefg"[r * 3 + c]
            ax.set_title(f"{letter}) {ear}, {f0} kHz", fontsize=8.5, pad=2)
    cax = fig.add_axes([x0 + 3 * (w + g) + 0.005, 0.12, 0.012, 0.7])
    cb = fig.colorbar(ScalarMappable(Normalize(-30, 0), CMAP), cax=cax)
    cb.set_label("dB", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(FIG / "head.pdf", dpi=300)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    apply()
    which = sys.argv[1:] or ["message", "rays", "head", "ears", "ertis", "drive"]
    for w in which:
        t = time.time()
        globals()[f"fig_{w}"]()
        print(f"{w}: {time.time() - t:.0f} s")
    old = {}
    p = FIG / "numbers.tex"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith("\\newcommand{\\"):
                k = line[len("\\newcommand{\\"):line.index("}")]
                old[k] = line
    for k, v in NUM.items():
        old[k] = f"\\newcommand{{\\{k}}}{{{v}}}"
    p.write_text("\n".join(old[k] for k in sorted(old)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
