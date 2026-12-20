"""The Stage 1 H-Net as an arm of the blind search, kept to reproduce its benchmark row."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch

from faintline.search import Config, matched_frames, remove_modes, subtract_sky, whiten
from faintline.stage1.checkpoint import load_stage1_state
from faintline.stage1.hnet import TemporalHNetRefiner

WINDOW, PATCH, GROUP = 128, 16, 64


@torch.no_grad()
def prepare_hnet(x: torch.Tensor, cfg: Config, checkpoint: Path):
    """Raw cube (overwritten) -> matched-filter numerator and inverse variance per frame."""
    device = x.device
    net = TemporalHNetRefiner().to(device).eval()
    net.load_state_dict(load_stage1_state(checkpoint, device)["s1"])
    x = subtract_sky(x)
    T = len(x)
    med = torch.cat([x[:, r : r + 256].median(0).values for r in range(0, 2048, 256)])
    coarse = x[:, ::32, ::32].reshape(T, -1)
    coarse = (coarse - coarse.median(0).values).clamp(-100, 100)
    u, s, _ = torch.linalg.svd(coarse, full_matrices=False)
    telemetry = u[:, :8] * s[:8]
    telemetry = (telemetry - telemetry.mean(0)) / (telemetry.std(0, unbiased=False) + 1e-5)
    w, inv = whiten(x, dataclasses.replace(cfg, blind=2, half=12))
    res, weight, hits = torch.zeros_like(w), torch.zeros_like(w), torch.zeros(T, device=device)

    def patches(a, r):  # (2048 / 16, ..., 16, 16)
        return a[..., r : r + PATCH, :].unfold(-1, PATCH, PATCH).movedim(-2, 0)

    def unpatch(a):
        return a.float().permute(1, 2, 0, 3).reshape(WINDOW, PATCH, -1)

    for start in (0, (T - WINDOW) // 2, T - WINDOW):
        frames = slice(start, start + WINDOW)
        hits[frames] += 1
        for r in range(0, 2048, PATCH):
            for c in range(0, 2048 // PATCH, GROUP):
                group = slice(c, c + GROUP)
                y = patches(w[frames], r)[group]
                ok = (patches(inv, r)[group] > 0).float()
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    bg, lv, _, _ = net(y, patches(med, r)[group], ok, telemetry[frames][None].expand(len(y), -1, -1))
                box = (frames, slice(r, r + PATCH), slice(c * PATCH, (c + GROUP) * PATCH))
                res[box] += unpatch(y - bg.float())
                weight[box] += unpatch(torch.exp(-lv.float()).clamp(0.05, 10))
    res /= hits[:, None, None]
    weight /= hits[:, None, None]
    return matched_frames(remove_modes(res, cfg.n_pca, cfg.pca_tile), inv, weight)
