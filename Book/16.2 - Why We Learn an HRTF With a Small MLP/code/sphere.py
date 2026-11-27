"""Real spherical harmonics and an exact quadrature grid on the sphere.

real_sh is copied from `2026 - HRTF SSL/bat3d/sphere.py` (commit 2965b36), the code of the HRTF SSL paper.
"""
import math

import numpy as np


def real_sh(u: np.ndarray, L: int) -> np.ndarray:
    """Orthonormal real SH up to degree L at unit vectors u [N, 3] -> [N, (L+1)^2], pole = +x (forward).
    Index of (l, m): l^2 + l + m."""
    x = np.clip(u[:, 0], -1, 1); s = np.sqrt(np.maximum(0, 1 - x * x)); phi = np.arctan2(u[:, 2], u[:, 1])
    N = len(u)
    P = np.zeros((L + 1, L + 1, N))
    P[0, 0] = math.sqrt(1 / (4 * math.pi))
    for m in range(1, L + 1):
        P[m, m] = -math.sqrt((2 * m + 1) / (2 * m)) * s * P[m - 1, m - 1]
    for m in range(0, L):
        P[m + 1, m] = math.sqrt(2 * m + 3) * x * P[m, m]
    for m in range(0, L + 1):
        for l in range(m + 2, L + 1):
            a = math.sqrt((4 * l * l - 1) / (l * l - m * m))
            b = math.sqrt(((l - 1) ** 2 - m * m) / (4 * (l - 1) ** 2 - 1))
            P[l, m] = a * (x * P[l - 1, m] - b * P[l - 2, m])
    Y = np.zeros((N, (L + 1) ** 2))
    for l in range(L + 1):
        Y[:, l * l + l] = P[l, 0]
        for m in range(1, l + 1):
            Y[:, l * l + l + m] = math.sqrt(2) * P[l, m] * np.cos(m * phi)
            Y[:, l * l + l - m] = math.sqrt(2) * P[l, m] * np.sin(m * phi)
    return Y


def sh_degrees(L: int) -> np.ndarray:
    """Degree l of every SH index up to degree L."""
    return np.concatenate([np.full(2 * l + 1, l) for l in range(L + 1)])


def gauss_grid(L: int):
    """Gauss-Legendre (in x = cos of the angle from forward) x uniform (around the forward axis) grid,
    exact for the SH transform up to degree L. -> unit vectors [N, 3], quadrature weights [N] (sum 4 pi)."""
    nx, nphi = L + 1, 2 * L + 2
    x, wx = np.polynomial.legendre.leggauss(nx)
    phi = 2 * np.pi * np.arange(nphi) / nphi
    X, PHI = np.meshgrid(x, phi, indexing="ij")
    S = np.sqrt(1 - X ** 2)
    u = np.stack([X, S * np.cos(PHI), S * np.sin(PHI)], -1).reshape(-1, 3)
    w = (wx[:, None] * np.full(nphi, 2 * np.pi / nphi)[None]).reshape(-1)
    return u, w


def azel_to_u(az_deg: np.ndarray, el_deg: np.ndarray) -> np.ndarray:
    """Azimuth (positive to the left) and elevation (positive up), degrees -> unit vectors [..., 3]."""
    a, e = np.radians(az_deg), np.radians(el_deg)
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)
