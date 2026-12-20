"""Put simulated objects into raw images, and match detections back to them."""

from __future__ import annotations

import math

import numpy as np
import torch

from faintline.physics import PSF_SIGMA, mag_to_flux
from faintline.search.tracks import track_offsets


def inject(x: torch.Tensor, t: np.ndarray, x0, y0, mags, tracks: np.ndarray) -> None:
    """Add PSF stamps (sum = flux in raw units) along each track, in place."""
    T, H, W = x.shape
    dx, dy = track_offsets(tracks, t)
    g = torch.arange(-3, 4, device=x.device)
    k = torch.arange(T, device=x.device)[:, None, None]
    for i, fl in enumerate(mag_to_flux(mags)):
        px = torch.as_tensor(x0[i] + dx[i], device=x.device, dtype=torch.float32)
        py = torch.as_tensor(y0[i] + dy[i], device=x.device, dtype=torch.float32)
        ix, iy = px.round().long()[:, None, None] + g[None, None], py.round().long()[:, None, None] + g[None, :, None]
        s = torch.exp(-0.5 * ((ix - px[:, None, None]) ** 2 + (iy - py[:, None, None]) ** 2) / PSF_SIGMA**2)
        s = s / s.sum((1, 2), keepdim=True) * float(fl)
        ins = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        kk, yy, xx = torch.broadcast_tensors(k, iy, ix)
        ins = ins.expand_as(kk)
        x.index_put_((kk[ins], yy[ins], xx[ins]), s[ins], accumulate=True)


def match(cands: list[dict], t, x0: float, y0: float, track: np.ndarray, tol: float = 3.0) -> dict | None:
    """Best kept candidate whose whole track stays within tol pixels (rms) of the true one."""
    tx, ty = track_offsets(track, t)
    for c in cands:
        if not c["keep"] or abs(c["x"] - x0) > 8 or abs(c["y"] - y0) > 8:
            continue
        cx, cy = track_offsets(np.array([c["vx"], c["vy"], c["ax"], c["ay"]]), t)
        if math.sqrt(float(((c["x"] + cx - x0 - tx) ** 2 + (c["y"] + cy - y0 - ty) ** 2).mean())) < tol:
            return c
    return None
