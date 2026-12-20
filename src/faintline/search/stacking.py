"""Matched filtering, shift-and-stack over every template, and candidate selection."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from faintline.physics import PSF_SIGMA
from faintline.search.config import PAD, Config
from faintline.search.preprocess import frame_weights, remove_modes, subtract_sky, whiten
from faintline.search.tracks import track_offsets


def psf_kernel(dev, r: int = 2) -> torch.Tensor:
    g = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=dev).float() / PSF_SIGMA) ** 2)
    k = g[:, None] * g[None]
    return (k / k.sum())[None, None]


def matched_frames(w: torch.Tensor, inv: torch.Tensor, weight: torch.Tensor | None):
    """PSF-matched numerator and inverse variance per frame, padded by PAD. `weight` is per tile or per pixel."""
    T, H, W = w.shape
    k = psf_kernel(w.device)
    num = torch.zeros(T, H + 2 * PAD, W + 2 * PAD, device=w.device)
    den = torch.zeros_like(num)
    for t in range(T):
        a = inv
        if weight is not None:
            wt = weight[t]
            a = inv * (wt if wt.shape == (H, W) else F.interpolate(wt[None, None], size=(H, W), mode="nearest")[0, 0])
        n = F.conv2d((w[t] * a)[None, None], k, padding=2)[0, 0]
        d = F.conv2d((inv * a)[None, None], k**2, padding=2)[0, 0]
        lim = 5 * d.sqrt()
        num[t, PAD:-PAD, PAD:-PAD] = torch.maximum(torch.minimum(n, lim), -lim)
        den[t, PAD:-PAD, PAD:-PAD] = d
    return num, den


def prepare(x: torch.Tensor, cfg: Config):
    """Raw cube tensor (overwritten) -> (num, den, w, inv)."""
    w, inv = whiten(subtract_sky(x), cfg)
    w = remove_modes(w, cfg.n_pca, cfg.pca_tile)
    wt = frame_weights(w, inv, cfg.weight_tile) if cfg.weight == "invvar" else None
    return (*matched_frames(w, inv, wt), w, inv)


@torch.no_grad()
def search(num, den, t: np.ndarray, templates: np.ndarray, cfg: Config):
    """Stack along every template. Returns z (H, W), best template index (H, W) and the fraction searched.

    z is the best SNR over templates, re-centred and rescaled by the local noise (64-px tiles).
    """
    T, HP, WP = num.shape
    H, W = HP - 2 * PAD, WP - 2 * PAD
    dx, dy = (np.rint(o).astype(int) for o in track_offsets(templates, t))
    if max(abs(dx).max(), abs(dy).max()) > PAD:
        raise ValueError("track longer than PAD")
    best = torch.full((H, W), -1e9, device=num.device)
    arg = torch.zeros((H, W), dtype=torch.int32, device=num.device)
    samples, floor = [], None
    for j in range(len(templates)):
        n, d = torch.zeros(H, W, device=num.device), torch.zeros(H, W, device=num.device)
        for k in range(T):
            sl = (k, slice(PAD + dy[j, k], PAD + dy[j, k] + H), slice(PAD + dx[j, k], PAD + dx[j, k] + W))
            n += num[sl]
            d += den[sl]
        if floor is None:
            floor = cfg.min_depth * d[d > 0].median()
        s = torch.where(d > floor, n / d.clamp_min(1e-6).sqrt(), torch.full_like(n, float("nan")))
        samples.append(s[4::8, 4::8])
        b = torch.nan_to_num(s, nan=-1e9) > best
        best = torch.where(b, s, best)
        arg = torch.where(b, torch.full_like(arg, j), arg)
    q = torch.stack(samples).unfold(1, 8, 8).unfold(2, 8, 8)
    q = q.permute(1, 2, 0, 3, 4).flatten(2)
    med = q.nanmedian(-1).values
    mad = 1.4826 * (q - med[..., None]).abs().nanmedian(-1).values
    ok = torch.isfinite(q).float().mean(-1) > 0.05
    med, mad = torch.where(ok, med, med[ok].median()), torch.where(ok, mad, mad[ok].median())
    mad = torch.maximum(mad, 0.7 * mad[ok].median())

    def up(m):
        return F.interpolate(m[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]

    valid = best > -1e8
    return (
        torch.where(valid, (best - up(med)) / up(mad), torch.full_like(best, -1e9)),
        arg,
        float(valid.float().mean()),
        up(mad),
    )


@torch.no_grad()
def candidates(num, den, t, templates, z, arg, scale, cfg: Config, zmin: float, radius: int = 10) -> list[dict]:
    """All local maxima above zmin, with a four-quarter constant-flux test (`keep` is the verdict)."""
    peak = F.max_pool2d(z[None, None], 2 * radius + 1, 1, radius)[0, 0]
    ys, xs = torch.nonzero((z == peak) & (z >= zmin), as_tuple=True)
    out = []
    dx, dy = (np.rint(o).astype(int) for o in track_offsets(templates, t))
    k = torch.arange(len(t), device=num.device)
    for y, x in zip(ys.tolist(), xs.tolist(), strict=False):
        j = int(arg[y, x])
        ix = torch.as_tensor(PAD + x + dx[j], device=num.device)
        iy = torch.as_tensor(PAD + y + dy[j], device=num.device)
        n, d = num[k, iy, ix], den[k, iy, ix]
        sc = float(scale[y, x])
        qn, qd = (torch.stack([c.sum() for c in v.chunk(4)]) for v in (n, d))
        f = float(n.sum() / d.sum())
        qd = qd.clamp_min(1e-6)
        chi2 = float(((qn / qd - f) ** 2 / (sc**2 / qd + (cfg.flux_sys * f) ** 2)).sum())
        out.append(
            {
                "x": x,
                "y": y,
                "z": round(float(z[y, x]), 2),
                "vx": float(templates[j, 0]),
                "vy": float(templates[j, 1]),
                "ax": float(templates[j, 2]),
                "ay": float(templates[j, 3]),
                "flux": round(f, 3),
                "chi2": round(chi2, 1),
                "q": [round(float(v), 1) for v in qn / qd.sqrt() / sc],
                "keep": chi2 < cfg.chi2_max,
            }
        )
    return sorted(out, key=lambda c: -c["z"])
