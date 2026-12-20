"""What the world model looks at: the static star field, telescope-state tokens and object-blind noise energy."""

from __future__ import annotations

import torch
import torch.nn.functional as F

TILE = 64  # pixels per telescope-state tile
N_SCENE = 8  # channels from scene_input
N_TOK = 20  # numbers per state token


def scene_maps(med: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    """Static star field (H, W) -> (7, H, W) maps: image, gradients, curvatures and a constant, in noise units."""
    m = med.clamp(-50, 3000)[None, None]
    k = torch.tensor([[-0.5, 0, 0.5]], device=med.device)

    def gx(a):
        return F.conv2d(a, k[None, None], padding=(0, 1))

    def gy(a):
        return F.conv2d(a, k.T[None, None], padding=(1, 0))

    dx, dy = gx(m), gy(m)
    return torch.cat([m, dx, dy, gx(dx), gy(dy), gy(dx), torch.ones_like(m)], 1)[0] * inv


def scene_input(med, inv) -> torch.Tensor:
    """(8, H, W) network input."""
    return torch.cat([torch.asinh(scene_maps(med, inv)) / 4, (inv > 0).float()[None]])


def _tiles(a: torch.Tensor, n: int) -> torch.Tensor:
    """(..., H, W) -> (..., H/n, W/n, n*n)"""
    return a.unfold(-2, n, n).unfold(-2, n, n).flatten(-2)


def state_tokens(w: torch.Tensor, r: torch.Tensor, maps: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Per-frame summaries (tiles_y, tiles_x, T, N_TOK). w is before and r after PCA."""
    a = _tiles(maps, TILE)
    a = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    out = []
    for i in range(len(w)):
        yw, yr = _tiles(w[i].float(), TILE), _tiles(r[i].float(), TILE)
        loc = torch.cat(
            [
                torch.asinh(torch.einsum("khwp,hwp->hwk", a, yw)) / 3,
                yw.std(-1, keepdim=True).clamp_min(1e-2).log(),
                yr.std(-1, keepdim=True).clamp_min(1e-2).log(),
            ],
            -1,
        )
        glob = torch.cat([loc[..., :7].abs(), loc[..., 7:]], -1).mean((0, 1), keepdim=True).expand_as(loc)
        out.append(torch.cat([loc, glob], -1))
    x = torch.stack(out, 2)
    gap = torch.diff(t, prepend=t[:1]).clamp(0, 12) / 12
    tm = torch.stack([t / 160, gap], -1).to(x)
    return torch.cat([x, tm.expand(*x.shape[:2], -1, -1)], -1)


def _box_sum(a: torch.Tensor, k: int) -> torch.Tensor:
    """Sum over a k x k window, same size, for (N, 1, H, W)."""
    a = F.avg_pool2d(a, (k, 1), 1, (k // 2, 0)) * k
    return F.avg_pool2d(a, (1, k), 1, (0, k // 2)) * k


def blind_energy(r: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    """Log noise energy around each pixel, (3, B, L, H, W), without the object's own light.

    An object reaches 3 px from its centre and the matched filter uses pixels within 2 px, so |dx|, |dy| <= 5 is hidden.
      0  surrounding ring (6 to 11 px) in the same frame
      1  the same ring averaged over 5 frames
      2  the pixel itself 32 to 47 frames away, when an object has moved on by 5 px or more
    """
    B, L, H, W = r.shape
    e = (r.detach().float() ** 2).flatten(0, 1)[:, None]
    m = ok.float()[:, None]

    def ring(a):
        return _box_sum(a, 23) - _box_sum(a, 11)

    q = (ring(e).reshape(B, L, H, W) / ring(m).clamp_min(1)).clamp_min(0)
    q5 = (
        F.avg_pool1d(F.pad(q.permute(0, 2, 3, 1).flatten(0, 2)[:, None], (2, 2), mode="replicate"), 5, 1)
        .reshape(B, H, W, L)
        .permute(0, 3, 1, 2)
    )
    own = (_box_sum(e, 3).reshape(B, L, H, W) / _box_sum(m, 3).clamp_min(1)).double()
    c = torch.cat([torch.zeros_like(own[:, :1]), own.cumsum(1)], 1)
    i = torch.arange(L, device=r.device)

    def span(lo, hi):
        return c[:, hi.clamp(0, L)] - c[:, lo.clamp(0, L)], hi.clamp(0, L) - lo.clamp(0, L)

    (a, na), (b, nb) = span(i - 47, i - 31), span(i + 32, i + 48)
    far = ((a + b) / (na + nb).clamp_min(1)[None, :, None, None]).float()
    far = torch.where((na + nb)[None, :, None, None] > 0, far, torch.ones_like(far))
    return (torch.stack([q, q5, far]) + 0.1).log()
