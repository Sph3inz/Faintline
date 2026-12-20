"""How deep does a search go? Strength at known tracks, and the magnitude where half the objects are found."""

from __future__ import annotations

import numpy as np
import torch

from faintline.search import PAD, track_offsets

# empty positions around an object, far enough to be free of its light
_AROUND = np.array([(a, b) for a in range(-40, 41, 5) for b in range(-40, 41, 5) if max(abs(a), abs(b)) >= 10])


def forced(num, den, t, x, y, tracks) -> tuple[np.ndarray, np.ndarray]:
    """Signal-to-noise and depth (inverse variance) of stacks at known positions and tracks."""
    dx, dy = track_offsets(tracks, t)
    n = torch.zeros(len(x), device=num.device)
    d = torch.zeros_like(n)
    last = num.shape[-1] - 1
    for k in range(len(t)):
        ix = torch.from_numpy(np.clip(np.rint(x + dx[:, k]) + PAD, 0, last).astype(int)).to(num.device)
        iy = torch.from_numpy(np.clip(np.rint(y + dy[:, k]) + PAD, 0, last).astype(int)).to(num.device)
        n += num[k, iy, ix]
        d += den[k, iy, ix]
    return (n / d.clamp_min(1e-6).sqrt()).cpu().numpy(), d.cpu().numpy()


def local_strength(num, den, t, x, y, tracks, size: int = 2048) -> np.ndarray:
    """Strength in units of the local noise, measured on the same track moved around the object. NaN where masked."""
    s, d = forced(num, den, t, x, y, tracks)
    n = len(_AROUND)
    nx = np.clip(x[:, None] + _AROUND[:, 0], 5, size - 6).ravel()
    ny = np.clip(y[:, None] + _AROUND[:, 1], 5, size - 6).ravel()
    s0, d0 = (a.reshape(-1, n) for a in forced(num, den, t, nx, ny, np.repeat(tracks, n, 0)))
    floor = 0.2 * np.median(d0[d0 > 0])
    s0 = np.where(d0 > floor, s0, np.nan)
    mid = np.nanmedian(s0, 1)
    scatter = 1.4826 * np.nanmedian(abs(s0 - mid[:, None]), 1)
    return np.where(d > floor, (s - mid) / scatter, np.nan)


def gain_mag(strength: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Paired gain in magnitudes, object by object."""
    return 2.5 * np.log10(np.clip(strength, 0.3, None) / np.clip(reference, 0.3, None))


def depth50(mag, hit) -> tuple[float | None, float, float]:
    """Magnitude where detection falls to 50%, from a logistic fit with a free bright-end plateau.

    Returns (V50 or None if it never reaches 50%, fitted midpoint, plateau).
    """
    from scipy.optimize import minimize

    def curve(p, m):
        return 1 / (1 + np.exp(-p[1])) / (1 + np.exp(np.clip((m - p[0]) / np.exp(p[2]), -50, 50)))

    def loss(p):
        c = curve(p, mag)
        return -np.sum(np.where(hit, np.log(np.clip(c, 1e-6, 1)), np.log(np.clip(1 - c, 1e-6, 1))))

    fits = (minimize(loss, (m, 1.0, -1.5), method="Nelder-Mead") for m in (20, 21, 22))
    best = min(fits, key=lambda r: r.fun)
    grid = np.linspace(17, 23, 1201)
    ok = np.flatnonzero(curve(best.x, grid) >= 0.5)
    return (float(grid[ok[-1]]) if len(ok) else None), float(best.x[0]), float(1 / (1 + np.exp(-best.x[1])))
