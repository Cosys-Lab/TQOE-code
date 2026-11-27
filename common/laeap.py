"""Lambert azimuthal equal-area projection (LAEAP) of the frontal hemisphere, the lab's convention for HRTFs:
centre = straight ahead, seen from behind the head (left on the left), meridians and parallels every 30 deg.

laeap_xy and laeap_grid are copied from `2026 - HRTF SSL/bat3d/viz/__init__.py` (commit 2965b36).
"""
import numpy as np

R2 = np.sqrt(2)


def laeap_xy(az, el):
    """Azimuth (positive left), elevation (positive up), degrees -> projected (x, y), disc of radius sqrt(2)."""
    az, el = np.radians(az), np.radians(el)
    x, y, z = np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)
    k = np.sqrt(2 / (1 + x))
    return -k * y, k * z


def laeap_grid(n=241):
    """Pixel grid of the frontal hemisphere: (X, Y, unit vectors [n, n, 3], inside mask)."""
    X, Y = np.meshgrid(np.linspace(-R2, R2, n), np.linspace(-R2, R2, n))
    rho = np.hypot(X, Y)
    inside = rho <= R2 + 1e-9
    c = 2 * np.arcsin(np.clip(rho / 2, 0, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(rho > 0, np.sin(c) / rho, 1.0)
    u = np.stack([np.cos(c), -X * s, Y * s], -1)
    return X, Y, u, inside


def from_azel(M, az, el, n=241, nearest=False):
    """Values M [az, el] on a regular (az, el) grid in degrees -> LAEAP image [n, n] (bilinear or nearest cell,
    NaN outside)."""
    X, Y, u, inside = laeap_grid(n)
    a = np.degrees(np.arctan2(u[..., 1], u[..., 0]))
    e = np.degrees(np.arcsin(np.clip(u[..., 2], -1, 1)))
    fa = np.clip((a - az[0]) / (az[1] - az[0]), 0, len(az) - 1 - 1e-9)
    fe = np.clip((e - el[0]) / (el[1] - el[0]), 0, len(el) - 1 - 1e-9)
    if nearest:
        return X, Y, np.where(inside, M[np.rint(fa).astype(int), np.rint(fe).astype(int)], np.nan)
    i, j = np.floor(fa).astype(int), np.floor(fe).astype(int)
    wa, we = fa - i, fe - j
    img = ((1 - wa) * (1 - we) * M[i, j] + wa * (1 - we) * M[i + 1, j]
           + (1 - wa) * we * M[i, j + 1] + wa * we * M[i + 1, j + 1])
    img = np.where(inside, img, np.nan)
    return X, Y, img


def disk(ax, X, Y, img, vmin=None, vmax=None, cmap="parula", lines="w", lr=True):
    """Draw a LAEAP image with the 30 deg graticule and the rim."""
    im = ax.pcolormesh(X, Y, img, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
    graticule(ax, lines)
    if lr:
        ax.text(-1.25, 0.06, "L", ha="left", va="bottom", fontsize=7, color=lines, fontweight="bold")
        ax.text(1.25, 0.06, "R", ha="right", va="bottom", fontsize=7, color=lines, fontweight="bold")
    return im


def graticule(ax, lines="w"):
    for a0 in (-60, -30, 0, 30, 60):
        e_ = np.linspace(-90, 90, 91); px, py = laeap_xy(np.full_like(e_, a0), e_)
        ax.plot(px, py, color=lines, lw=0.3, alpha=0.6)
    for e0 in (-60, -30, 0, 30, 60):
        a_ = np.linspace(-90, 90, 91); px, py = laeap_xy(a_, np.full_like(a_, e0))
        ax.plot(px, py, color=lines, lw=0.3, alpha=0.6)
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(R2 * np.cos(t), R2 * np.sin(t), color="#52514e", lw=0.6)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(-1.47, 1.47); ax.set_ylim(-1.47, 1.47)
    for sp in ax.spines.values():
        sp.set_visible(False)
