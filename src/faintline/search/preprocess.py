"""From a raw CCD cube (T, H, W) to whitened residuals and per-frame weights."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from faintline.search.config import Config


def subtract_sky(x: torch.Tensor, block: int = 128) -> torch.Tensor:
    """Remove a smooth per-frame sky: 20th percentile in blocks, bilinear in between."""
    T, H, W = x.shape
    b = x[:, ::4, ::4].unfold(1, block // 4, block // 4).unfold(2, block // 4, block // 4).flatten(3)
    sky = b.sort(dim=-1).values[..., int(0.2 * b.shape[-1])]
    for t in range(T):
        x[t] -= F.interpolate(sky[t][None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    return x


def _box(c: torch.Tensor, h: int) -> tuple[torch.Tensor, torch.Tensor]:
    T = c.shape[0] - 1
    i = torch.arange(T, device=c.device)
    lo, hi = (i - h).clamp_min(0), (i + h + 1).clamp_max(T)
    return c[hi] - c[lo], (hi - lo).float()


def whiten(x: torch.Tensor, cfg: Config) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unit-noise residuals w (T, H, W) and inverse sigma (H, W), 0 where masked. Overwrites x."""
    T, H, W = x.shape
    inv = torch.zeros(H, W, device=x.device)
    for r in range(0, H, 128):
        s = x[:, r : r + 128]
        med = s.median(0).values
        s = s - med
        m0 = 1.4826 * s.abs().median(0).values
        lim = (5 * m0)[None]
        c = torch.cat([torch.zeros_like(s[:1]), torch.maximum(torch.minimum(s, lim), -lim).cumsum(0)])
        (so, no), (si, ni) = _box(c, cfg.half), _box(c, cfg.blind)
        s = s - (so - si) / (no - ni)[:, None, None]
        s = s - s.median(0).values
        mad = 1.4826 * s.abs().median(0).values
        ok = (med < cfg.med_max) & (mad < cfg.mad_max) & (mad > 0.05)
        iv = torch.where(ok, 1 / mad.clamp_min(cfg.mad_floor), torch.zeros_like(mad))
        w = s * iv
        x[:, r : r + 128] = torch.where(w.abs() > 5, torch.zeros_like(w), w)
        inv[r : r + 128] = iv
    return x, inv


def remove_modes(w: torch.Tensor, k: int, tile: int) -> torch.Tensor:
    """Project out the k strongest temporal modes shared by the pixels of each tile."""
    if k <= 0:
        return w
    T, H, W = w.shape
    for r in range(0, H, tile):
        b = w[:, r : r + tile].reshape(T, tile, W // tile, tile).permute(2, 0, 1, 3).flatten(2)  # (N, T, P)
        u = torch.linalg.eigh(b @ b.transpose(1, 2)).eigenvectors[..., -k:]
        b = b - u @ (u.transpose(1, 2) @ b)
        w[:, r : r + tile] = b.reshape(W // tile, T, tile, tile).permute(1, 2, 0, 3).reshape(T, tile, W)
    return w


def frame_weights(w: torch.Tensor, inv: torch.Tensor, tile: int) -> torch.Tensor:
    """Inverse mean-square residual per frame and tile, (T, H/tile, W/tile)."""
    n = F.avg_pool2d((inv > 0).float()[None, None], tile)[0]
    v = torch.cat([F.avg_pool2d((w[t : t + 32] ** 2)[:, None], tile)[:, 0] for t in range(0, len(w), 32)])
    return torch.where(n > 0.02, 1 / (v / n.clamp_min(1e-3)).clamp(0.05, 50), torch.zeros_like(v))
