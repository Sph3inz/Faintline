"""The training objective: detection strength per unit flux, after shifting and stacking."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from faintline.search.stacking import psf_kernel


def stack(res, iv, inv, dx, dy, my: int, mx: int):
    """Matched-filter shift-and-stack. res, iv (B, L, H, W), inv (B, H, W), offsets (J, L). -> N, D (B, J, h, w)."""
    B, L, H, W = res.shape
    k = psf_kernel(res.device)
    a = iv * inv[:, None]
    n = F.conv2d((res * a).flatten(0, 1)[:, None].float(), k, padding=2).reshape(B, L, H, W)
    d = F.conv2d((inv[:, None] * a).flatten(0, 1)[:, None].float(), k**2, padding=2).reshape(B, L, H, W)
    h, w = H - 2 * my, W - 2 * mx
    J = len(dx)
    yy = (my + torch.arange(h, device=res.device)[None, None] + dy[..., None])[..., :, None]
    xx = (mx + torch.arange(w, device=res.device)[None, None] + dx[..., None])[..., None, :]
    idx = (yy * W + xx).permute(1, 0, 2, 3).reshape(1, L, -1).expand(B, -1, -1)  # per frame: J*h*w

    def g(a):
        return a.flatten(2).gather(2, idx).sum(1).reshape(B, J, h, w)

    return g(n), g(d)


def detection_loss(N, D, Ni=None):
    """Minus log of signal-to-noise per unit flux, one value per crop and track. Ni is the stack of unit-flux
    injections at their own positions, given as (signal, expected) sums."""
    ok = D > 0.2 * D.flatten(2).median(-1).values[..., None, None]
    z = N / D.clamp_min(1e-6).sqrt()
    c = ok.float().sum((2, 3)).clamp_min(1)
    z = z - (z * ok).sum((2, 3), keepdim=True) / c[..., None, None]
    # clip relative to the map's own scatter: a fixed clip can be gamed by inflating every score past it
    lim = 5 * 1.4826 * torch.where(ok, z.abs(), torch.nan).flatten(2).nanmedian(-1).values[..., None, None]
    sd = ((torch.minimum(torch.maximum(z, -lim), lim) ** 2 * ok).sum((2, 3)) / c).clamp_min(1e-12).sqrt()
    loss = sd.log() - 0.5 * ((D.clamp_min(1e-6).log() * ok).sum((2, 3)) / c)
    return loss if Ni is None else loss - Ni.clamp_min(0.05).log()[:, None]
