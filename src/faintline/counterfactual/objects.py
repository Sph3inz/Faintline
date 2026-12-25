"""Simulated objects with a realistic footprint, and catalogued objects along their exact TESS tracks."""

from __future__ import annotations

import math

import numpy as np
import torch

from faintline.physics import mag_to_flux
from faintline.search import PAD, track_offsets

SUBSTEPS = np.array([-0.375, -0.125, 0.125, 0.375])  # positions within one 2-hour frame


def inject(x: torch.Tensor, t: np.ndarray, x0, y0, mags, tracks: np.ndarray, sigmas: np.ndarray) -> None:
    """Add moving point sources to a raw cube, in place.

    The blur is integrated over each pixel, its width differs from object to object (the search assumes 0.8 px), and
    the object moves during the frame.
    """
    frames, height, width = x.shape
    dev = x.device
    offsets = torch.arange(-3, 4, device=dev, dtype=torch.float32)
    k = torch.arange(frames, device=dev)[:, None, None]
    times = t[:, None] + SUBSTEPS[None]  # (T, S)
    flux = mag_to_flux(mags)
    for i in range(len(x0)):
        dx, dy = track_offsets(tracks[i], times.ravel())
        px = torch.as_tensor(x0[i] + dx[0], device=dev, dtype=torch.float32).reshape(times.shape)
        py = torch.as_tensor(y0[i] + dy[0], device=dev, dtype=torch.float32).reshape(times.shape)
        cx, cy = px.mean(1).round().long(), py.mean(1).round().long()

        def profile(p, c, sigma=float(sigmas[i])):
            edge = (c[:, None, None] + offsets[None, None] - p[:, :, None]) / (math.sqrt(2) * sigma)
            return 0.5 * (
                torch.erf(edge + 0.5 / (math.sqrt(2) * sigma)) - torch.erf(edge - 0.5 / (math.sqrt(2) * sigma))
            )

        fx, fy = profile(px, cx), profile(py, cy)  # (T, S, 7)
        stamp = (fy[:, :, :, None] * fx[:, :, None, :]).mean(1)
        stamp = stamp / stamp.sum((1, 2), keepdim=True) * float(flux[i])
        ix = cx[:, None, None] + offsets.long()[None, None, :]
        iy = cy[:, None, None] + offsets.long()[None, :, None]
        kk, iy, ix = torch.broadcast_tensors(k, iy, ix)
        inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        x.index_put_((kk[inside], iy[inside], ix[inside]), stamp[inside], accumulate=True)


def positions(known: dict, sky2pix, bjd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixel position in every frame from the object's daily JPL Horizons track as seen from TESS."""
    h = known["horizons"]
    jd = np.asarray(h["jd"])
    ra = np.interp(bjd, jd, np.rad2deg(np.unwrap(np.deg2rad(h["ra"]))))
    dec = np.interp(bjd, jd, h["dec"])
    x, y = sky2pix(ra % 360, dec)
    return np.asarray(x), np.asarray(y)


def along(num: torch.Tensor, den: torch.Tensor, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stack N arbitrary tracks. xs, ys: (N, T) positions in pixels. Returns signal-to-noise and inverse variance."""
    last = num.shape[-1] - 1
    ix = torch.from_numpy(np.clip(np.rint(xs) + PAD, 0, last).astype(np.int64)).to(num.device)
    iy = torch.from_numpy(np.clip(np.rint(ys) + PAD, 0, last).astype(np.int64)).to(num.device)
    k = torch.arange(num.shape[0], device=num.device)[None]
    n = num[k, iy, ix].sum(1)
    d = den[k, iy, ix].sum(1)
    return (n / d.clamp_min(1e-6).sqrt()).cpu().numpy(), d.cpu().numpy()


def real_strength(num, den, xs: np.ndarray, ys: np.ndarray, size: int = 2048, shifts: int = 48, seed: int = 5):
    """Signal-to-noise of each real track in units of the scatter of the same track moved to empty places."""
    rng = np.random.default_rng(seed)
    out = np.full(len(xs), np.nan)
    for i in range(len(xs)):
        angle, radius = rng.uniform(0, 2 * np.pi, shifts), rng.uniform(12, 60, shifts)
        mx = xs[i] + (radius * np.cos(angle))[:, None]
        my = ys[i] + (radius * np.sin(angle))[:, None]
        inside = (mx.min(1) > 2) & (mx.max(1) < size - 3) & (my.min(1) > 2) & (my.max(1) < size - 3)
        s, d = along(num, den, xs[i : i + 1], ys[i : i + 1])
        s0, d0 = along(num, den, mx[inside], my[inside])
        s0 = s0[d0 > 0.2 * d0.max()] if len(d0) else s0
        if len(s0) >= 12 and d[0] > 0.2 * np.median(d0):
            mid = np.median(s0)
            out[i] = (s[0] - mid) / (1.4826 * np.median(np.abs(s0 - mid)))
    return out
