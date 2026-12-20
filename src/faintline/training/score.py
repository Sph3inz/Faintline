"""Score a batch: the loss, and how much of each object's light survives the whole chain."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from faintline.models.world import World, detection_loss, stack
from faintline.search import psf_kernel
from faintline.training.batches import FRAMES, MARGIN_X, MARGIN_Y


def _at_tracks(a, px, py):
    B, L = px.shape[0], px.shape[2]
    b = torch.arange(B, device=a.device)[:, None, None]
    k = torch.arange(L, device=a.device)[None, None]
    return a[b, k, py, px].sum(-1)


def _snr_at(res, iv, inv, px, py):
    k = psf_kernel(res.device)
    a = iv * inv[:, None]

    def smooth(im, q):
        return F.conv2d(im.flatten(0, 1)[:, None].float(), q, padding=2).reshape(im.shape)

    n = _at_tracks(smooth(res * a, k), px, py)
    d = _at_tracks(smooth(inv[:, None] * a, k**2), px, py).clamp_min(1e-6)
    return n / d.sqrt(), d.sqrt()


def score(run: Callable, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Loss and share of flux kept. `run` sees the same noise without and with the objects; what the objects add to the
    stacked strength, against a perfect measurement, is the share of signal that survives everything."""
    c, o = b["clean"], b["obj"]
    res, iv = run(c)
    n, d = stack(res, iv, c["inv"], b["dx"], b["dy"], MARGIN_Y, MARGIN_X)
    z0, d0 = _snr_at(res, iv, c["inv"], b["px"], b["py"])
    z1, _ = _snr_at(*run(o), o["inv"], b["px"], b["py"])
    good = (d0 > 0.3 * d0.detach().median(1, keepdim=True).values).float()
    kept = ((z1 - z0) / (b["flux"] * d0).clamp_min(1e-3) * good).sum(1) / good.sum(1).clamp_min(1)
    return detection_loss(n, d, kept), kept


def score_model(model: World, b: dict):
    def run(c):
        with torch.autocast(c["r"].device.type, dtype=torch.bfloat16):
            z = model.state(c["tok"].flatten(0, 2)).reshape(*c["tok"].shape[:4], -1)
            res, iv, _ = model(c["r"], c["sc"], z[:, :, :, b["start"] : b["start"] + FRAMES], c["lv0"])
        return res.float(), iv

    return score(run, b)


@torch.no_grad()
def score_pca(b: dict) -> torch.Tensor:
    return score(lambda c: (c["r"], torch.exp(-c["lv0"]).clamp(0.02, 50)), b)[0]
