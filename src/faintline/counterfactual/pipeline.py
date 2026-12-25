"""From a raw cube to the per-frame numerator and inverse variance that shift-and-stack needs."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from faintline import search as S
from faintline.counterfactual.analytic import WorldConfig, predict_world
from faintline.counterfactual.network import CONTEXT, CounterfactualNet, ring_energy

MARGIN = 64  # zero border around a frame when the network reads it


def scene_maps(med: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    """(8, H, W) description of the static sky at each pixel."""
    m = med[None, None]
    blur = F.avg_pool2d(m, 9, 1, 4)[0, 0]
    near = F.max_pool2d(m, 15, 1, 7)[0, 0]
    dx = F.pad(med[:, 2:] - med[:, :-2], (1, 1))
    dy = F.pad(med[2:] - med[:-2], (0, 0, 1, 1))
    lap = med - F.avg_pool2d(m, 3, 1, 1)[0, 0]
    ok = (inv > 0).float()
    noise = torch.where(inv > 0, -inv.clamp_min(1e-3).log(), torch.zeros_like(inv))
    return torch.stack(
        [
            torch.asinh(med / 50) / 4,
            torch.asinh(blur / 50) / 4,
            torch.asinh(near / 500) / 4,
            noise / 3,
            ok,
            torch.asinh((dx.square() + dy.square()).sqrt() / 50) / 4,
            torch.asinh(lap / 20) / 4,
            torch.asinh((med - blur) / 50) / 4,
        ]
    )


def frame_stats(w: torch.Tensor, inv: torch.Tensor, t) -> torch.Tensor:
    """(T, 3): how noisy each frame is, its mean offset, and when in the sector it was taken."""
    ok = (inv > 0).float()
    n = ok.sum().clamp_min(1)
    power = torch.stack([(f.float().square() * ok).sum() / n for f in w])
    mean = torch.stack([(f.float() * ok).sum() / n for f in w])
    when = torch.as_tensor(t / max(abs(t.min()), abs(t.max())), dtype=torch.float32, device=w.device)
    return torch.stack([power.clamp_min(1e-3).log(), 10 * mean, when], 1)


class Seen:
    """One CCD after the analytic world model: residual w (T, H, W) in sigma units, inverse sigma, maps."""

    def __init__(self, raw: torch.Tensor, t, cfg: WorldConfig | None = None):
        """raw: (T, H, W) e-/s on the device; overwritten."""
        cfg = cfg or WorldConfig()
        w, self.inv, self.med = predict_world(S.subtract_sky(raw), cfg)
        self.w = w.half()
        self.scene = scene_maps(self.med, self.inv)
        self.about = frame_stats(self.w, self.inv, t)

    def stacks(self, t: int) -> list[int]:
        return [min(max(t + k, 0), len(self.w) - 1) for k in range(-CONTEXT, CONTEXT + 1)]


class Refining(Seen):
    """The same, but the residual and per-pixel weight come from an earlier model, for the network to refine.

    With the network's zero-initialised output, the maps it produces are that model's own.
    """

    def __init__(self, raw: torch.Tensor, t, apply):
        """raw: (T, H, W) e-/s on the device; overwritten. apply(cube) -> (residual, weight, inverse sigma)."""
        sky = S.subtract_sky(raw.clone())
        self.med = torch.cat([sky[:, r : r + 128].median(0).values for r in range(0, sky.shape[1], 128)])
        del sky
        residual, self.base, self.inv = apply(raw)
        self.w = residual.clamp_(-8, 8).half()
        self.scene = scene_maps(self.med, self.inv)
        self.about = frame_stats(self.w, self.inv, t)


@torch.no_grad()
def predict(net: CounterfactualNet, seen: Seen, batch: int = 1):
    """The network's mean and log-variance for every pixel of every frame, as half precision."""
    frames, height, width = seen.w.shape
    pad = (MARGIN,) * 4
    scene = F.pad(seen.scene[None], pad)
    ok = F.pad((seen.inv > 0).float()[None, None], pad)[0, 0]
    mean = torch.zeros_like(seen.w)
    logvar = torch.zeros_like(seen.w)
    inner = (slice(MARGIN, MARGIN + height), slice(MARGIN, MARGIN + width))
    for first in range(0, frames, batch):
        ts = range(first, min(first + batch, frames))
        x = torch.stack([F.pad(seen.w[seen.stacks(t)].float(), pad) for t in ts])
        with torch.autocast(x.device.type, torch.bfloat16):
            m, lv = net(x, scene.expand(len(ts), -1, -1, -1), seen.about[list(ts)], ok.expand(len(ts), -1, -1))
        mean[list(ts)] = m[:, inner[0], inner[1]].half()
        logvar[list(ts)] = lv[:, inner[0], inner[1]].half()
    return mean, logvar


def _numden(residual: torch.Tensor, weight: torch.Tensor | None, inv: torch.Tensor):
    """Like search.matched_frames, with a weight per frame and pixel."""
    frames, height, width = residual.shape
    k = S.psf_kernel(residual.device)
    pad = S.PAD
    num = torch.zeros(frames, height + 2 * pad, width + 2 * pad, device=residual.device)
    den = torch.zeros_like(num)
    for t in range(frames):
        a = inv if weight is None else inv * weight[t].float()
        n = F.conv2d((residual[t].float() * a)[None, None], k, padding=2)[0, 0]
        d = F.conv2d((inv * a)[None, None], k**2, padding=2)[0, 0]
        lim = 5 * d.sqrt()
        num[t, pad:-pad, pad:-pad] = torch.maximum(torch.minimum(n, lim), -lim)
        den[t, pad:-pad, pad:-pad] = d
    return num, den


def ring_weight(seen: Seen) -> torch.Tensor:
    """No network: weight each pixel and frame by the inverse energy of its surroundings, core excluded."""
    mask = (seen.inv > 0).float()[None, None]
    energy = torch.zeros_like(seen.w)
    for t in range(len(seen.w)):
        energy[t] = ring_energy(seen.w[t].float().square()[None, None], mask, 17, 7)[0, 0].half()
    out = torch.zeros_like(seen.w)
    for t in range(len(seen.w)):
        local = energy[seen.stacks(t)].float().mean(0)
        out[t] = (1 / local.clamp_min(0.3)).clamp_max(3).half()
    return out


@torch.no_grad()
def matched(seen: Seen, arm: str, net: CounterfactualNet | None = None):
    """(num, den) for an arm: cpm, cpm+ring, world, world-mean (no variance) or world-var (no mean)."""
    if arm == "cpm":
        return _numden(seen.w, None, seen.inv)
    if arm == "cpm+ring":
        return _numden(seen.w, ring_weight(seen), seen.inv)
    mean, logvar = predict(net, seen)
    if arm == "world-var":
        mean.zero_()
    if arm == "world-mean":
        logvar.zero_()
    mean.neg_().add_(seen.w)  # mean is now the residual
    mean *= (seen.inv > 0)[None]
    logvar.neg_().exp_()  # logvar is now the weight
    return _numden(mean, logvar, seen.inv)
