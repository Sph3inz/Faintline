"""A second network that looks at each candidate track and decides whether an object is there.

It reads the co-moving cutout of the track in eight time slices, so it can see what a single stacked number hides:
whether the source is point-like, present throughout, or a star residual drifting through. It starts as the plain z
ranking (the correction is zero-initialised) and learns from simulated tracks against mirrored-track false alarms.
Positives are placed on forward and mirrored templates alike and every cutout is randomly flipped, so it cannot
learn which way a false alarm moves.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from faintline.search import PAD, track_offsets

BINS = 8
WIDE, HALF = 10, 8  # extract 21 x 21, keep 17 x 17 centred on the strongest pixel within 2 of the middle
SIZE = 2 * HALF + 1
FLUX_SYS = 0.3
KERNEL_SIGMA = 0.8
KERNEL_SUMSQ = 1 / (4 * math.pi * KERNEL_SIGMA**2)


@torch.no_grad()
def peaks(num, den, t, templates, z, arg, scale, zmin: float, chi2_max: float, radius: int = 10) -> list[dict]:
    """Same candidates as search.candidates, computed in batches."""
    top = F.max_pool2d(z[None, None], 2 * radius + 1, 1, radius)[0, 0]
    ys, xs = torch.nonzero((z == top) & (z >= zmin), as_tuple=True)
    if not len(ys):
        return []
    dx, dy = (torch.from_numpy(np.rint(o).astype(np.int64)).to(num.device) for o in track_offsets(templates, t))
    k = torch.arange(len(t), device=num.device)[None]
    out = []
    for i in range(0, len(ys), 2048):
        y, x = ys[i : i + 2048], xs[i : i + 2048]
        j = arg[y, x].long()
        ix, iy = PAD + x[:, None] + dx[j], PAD + y[:, None] + dy[j]
        n, d = num[k, iy, ix], den[k, iy, ix]
        qn = torch.stack([c.sum(1) for c in n.chunk(4, 1)], 1)
        qd = torch.stack([c.sum(1) for c in d.chunk(4, 1)], 1)
        flux = n.sum(1) / d.sum(1)
        qd = qd.clamp_min(1e-6)
        sc = scale[y, x]
        chi2 = ((qn / qd - flux[:, None]) ** 2 / (sc[:, None] ** 2 / qd + (FLUX_SYS * flux[:, None]) ** 2)).sum(1)
        cols = [v.tolist() for v in (x, y, z[y, x], j, chi2, flux)]
        for cx, cy, cz, cj, c2, f in zip(*cols, strict=True):
            out.append(
                dict(x=cx, y=cy, z=round(cz, 2), chi2=round(c2, 1), flux=round(f, 3), keep=c2 < chi2_max,
                     vx=float(templates[cj, 0]), vy=float(templates[cj, 1]),
                     ax=float(templates[cj, 2]), ay=float(templates[cj, 3]))
            )  # fmt: skip
    return sorted(out, key=lambda c: -c["z"])


@torch.no_grad()
def extract(num, den, static, t, x, y, tracks, add=None, chunk: int = 192):
    """Cutouts along N tracks.

    static: (H + 2 PAD, W + 2 PAD) median image. x, y: (N,) start pixels; tracks: (N, 4).
    add: optional (strength, true_dx, true_dy) to put a simulated object on each track: strength in units of the
    local stacked noise, true_dx/dy (N, T) its offset from the track's own pixel positions.
    Returns n and d summed in BINS time slices (N, BINS, 21, 21) and the static sky along the track (N, 2, 21, 21).
    """
    device = num.device
    frames, last = num.shape[0], num.shape[-1] - 1
    dx, dy = track_offsets(tracks, t)
    px = torch.from_numpy(np.rint(x[:, None] + dx).astype(np.int64)).to(device) + PAD
    py = torch.from_numpy(np.rint(y[:, None] + dy).astype(np.int64)).to(device) + PAD
    off = torch.arange(-WIDE, WIDE + 1, device=device)
    k = torch.arange(frames, device=device)[None, :, None, None]
    which = torch.arange(frames, device=device) * BINS // frames
    out_n, out_d, out_s = [], [], []
    for i in range(0, len(x), chunk):
        ix = (px[i : i + chunk, :, None, None] + off[None, :]).clamp(0, last)
        iy = (py[i : i + chunk, :, None, None] + off[:, None]).clamp(0, last)
        ix, iy = torch.broadcast_tensors(ix, iy)
        n, d = num[k, iy, ix], den[k, iy, ix]
        if add is not None:
            strength, tx, ty, sigma, scale = (a[i : i + chunk] for a in add)
            total = d[:, :, WIDE, WIDE].sum(1).clamp_min(1e-6)
            flux = strength * scale / total.sqrt()
            var = (KERNEL_SIGMA**2 + sigma**2 + 1 / 12)[:, None, None, None]
            r2 = (off[None, None, None, :] - tx[:, :, None, None]) ** 2 + (
                off[None, None, :, None] - ty[:, :, None, None]
            ) ** 2
            shape = torch.exp(-0.5 * r2 / var) / (2 * math.pi * var) / KERNEL_SUMSQ
            n = n + flux[:, None, None, None] * d * shape
        size = (len(n), BINS, len(off), len(off))
        out_n.append(torch.zeros(size, device=device).index_add_(1, which, n))
        out_d.append(torch.zeros(size, device=device).index_add_(1, which, d))
        sky = torch.asinh(static[iy, ix] / 500) / 4
        out_s.append(torch.stack([sky.mean(1), sky.amax(1)], 1))
    return torch.cat(out_n), torch.cat(out_d), torch.cat(out_s)


def features(n, d, sky, scale):
    """Recentre on the strongest nearby pixel and normalise. -> maps (N, BINS, 5, 17, 17), scalars (N, 7)."""
    count = len(n)
    total = n.sum(1) / d.sum(1).clamp_min(1e-6).sqrt() / scale[:, None, None]
    centre = total[:, WIDE - 2 : WIDE + 3, WIDE - 2 : WIDE + 3].flatten(1).argmax(1)
    oy, ox = WIDE - 2 + centre // 5 - HALF, WIDE - 2 + centre % 5 - HALF
    span = torch.arange(SIZE, device=n.device)
    rows = (oy[:, None] + span)[:, None, :, None]
    cols = (ox[:, None] + span)[:, None, None, :]
    who = torch.arange(count, device=n.device)[:, None, None, None]

    def cut(a):
        chan = torch.arange(a.shape[1], device=a.device)[None, :, None, None]
        return a[who, chan, rows, cols]

    n, d, sky, total = cut(n), cut(d), cut(sky), cut(total[:, None])
    s = scale[:, None, None, None]
    slices = n / d.clamp_min(1e-6).sqrt() / s
    depth = d / d.mean(1, keepdim=True).clamp_min(1e-6)
    maps = torch.stack(
        [
            slices.clamp(-8, 8) / 3,
            depth.clamp(0, 3) - 1,
            total.expand(-1, BINS, -1, -1).clamp(-12, 12) / 6,
            sky[:, :1].expand(-1, BINS, -1, -1),
            sky[:, 1:].expand(-1, BINS, -1, -1),
        ],
        2,
    )
    nc, dc = n[:, :, HALF, HALF], d[:, :, HALF, HALF]
    qn, qd = (torch.stack([c.sum(1) for c in a.chunk(4, 1)], 1) for a in (nc, dc))
    qd = qd.clamp_min(1e-6)
    flux = nc.sum(1) / dc.sum(1).clamp_min(1e-6)
    chi2 = ((qn / qd - flux[:, None]) ** 2 / (scale[:, None] ** 2 / qd + (FLUX_SYS * flux[:, None]) ** 2)).sum(1)
    z = total[:, 0, HALF, HALF]
    quarters = qn / qd.sqrt() / scale[:, None]
    scalars = torch.cat(
        [z[:, None], chi2.clamp(0, 100).log1p()[:, None], quarters.sort(1).values / 3, scale[:, None]], 1
    )
    return maps, scalars


class Verifier(nn.Module):
    """The same small encoder reads every time slice; the slices are then pooled without regard to their order."""

    def __init__(self, w: int = 48):
        super().__init__()

        def block(a, b, stride=1):
            return [nn.Conv2d(a, b, 3, stride, 1), nn.GroupNorm(8, b), nn.SiLU()]

        self.each = nn.Sequential(*block(5, w), *block(w, w, 2), *block(w, w))
        self.join = nn.Sequential(*block(3 * w, w * 2, 2), *block(w * 2, w * 2))
        self.head = nn.Sequential(nn.Linear(w * 4 + 7, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, maps, scalars):
        """maps (N, BINS, 5, 17, 17), scalars (N, 7); returns a score that equals z before training."""
        count, bins = maps.shape[:2]
        x = self.each(maps.flatten(0, 1)).unflatten(0, (count, bins))
        x = torch.cat([x.mean(1), x.amax(1), x.std(1)], 1)
        x = self.join(x)
        mid = x.shape[-1] // 2
        x = torch.cat([x[:, :, mid, mid], x.mean((2, 3)), scalars], 1)
        return scalars[:, 0] + self.head(x)[:, 0]


@torch.no_grad()
def score(net: Verifier, num, den, static, t, cands: list[dict], scale: torch.Tensor, batch: int = 1536) -> list[float]:
    """Verifier score of every candidate."""
    out: list[float] = []
    for i in range(0, len(cands), batch):
        part = cands[i : i + batch]
        x = np.array([c["x"] for c in part], float)
        y = np.array([c["y"] for c in part], float)
        tracks = np.array([[c["vx"], c["vy"], c["ax"], c["ay"]] for c in part])
        n, d, sky = extract(num, den, static, t, x, y, tracks)
        sc = scale[torch.as_tensor(y, device=num.device).long(), torch.as_tensor(x, device=num.device).long()]
        maps, scalars = features(n, d, sky, sc)
        with torch.autocast(num.device.type, torch.bfloat16):
            out += net(maps, scalars).float().tolist()
    return out
