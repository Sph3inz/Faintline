"""The learned world model: predict what is left in a pixel, and how noisy it is, without looking at it.

A blind-spot U-Net (half-plane convolutions, Laine et al. 2019). Each of four rotated passes only sees one side of a
pixel, shifted 4 rows away, so their union is everything except the pixel's 7 x 7 core. Seven frames go in (t-3..t+3);
a slow object stays inside the core for all of them, so its light can never predict itself away. Training is
self-supervised: a Gaussian likelihood of the observed pixels. The output layer starts at zero, so the untrained
model is exactly the analytic one.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

N_SCENE = 8  # static maps of the star field, built from the median image
N_FRAME = 3  # numbers about one frame as a whole
CONTEXT = 3  # frames each side of the one being predicted
SHIFT = 4  # rows between a pixel and the nearest input its half-plane features see
HOLE = SHIFT - 1


def _down_shift(x: torch.Tensor, n: int) -> torch.Tensor:
    return F.pad(x, (0, 0, n, 0))[:, :, : x.shape[2]]


class HalfConv(nn.Module):
    """3 x 3 convolution whose output at row y uses rows y-2..y only."""

    def __init__(self, a: int, b: int):
        super().__init__()
        self.conv = nn.Conv2d(a, b, 3)

    def forward(self, x):
        return F.leaky_relu(self.conv(F.pad(x, (1, 1, 2, 0))), 0.1)


def _pool(x):
    return F.max_pool2d(_down_shift(x, 1), 2)


def _up(x):
    return F.interpolate(x, scale_factor=2, mode="nearest")


class HalfUNet(nn.Module):
    def __init__(self, inputs: int, w: int):
        super().__init__()
        self.e1 = nn.Sequential(HalfConv(inputs, w), HalfConv(w, w))
        self.e2 = nn.Sequential(HalfConv(w, 2 * w), HalfConv(2 * w, 2 * w))
        self.e3 = HalfConv(2 * w, 2 * w)
        self.mid = HalfConv(2 * w, 2 * w)
        self.d3 = HalfConv(4 * w, 2 * w)
        self.d2 = HalfConv(4 * w, 2 * w)
        self.d1 = nn.Sequential(HalfConv(3 * w, w), HalfConv(w, w))

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(_pool(a))
        c = self.e3(_pool(b))
        y = self.mid(_pool(c))
        y = self.d3(torch.cat([_up(y), c], 1))
        y = self.d2(torch.cat([_up(y), b], 1))
        return _down_shift(self.d1(torch.cat([_up(y), a], 1)), SHIFT)


def ring_energy(e: torch.Tensor, m: torch.Tensor, outer: int, inner: int) -> torch.Tensor:
    """Mean of e over valid pixels in a square ring around each pixel. e, m: (N, 1, H, W)."""

    def box(a, k):
        a = F.avg_pool2d(a, (k, 1), 1, (k // 2, 0)) * k
        return F.avg_pool2d(a, (1, k), 1, (0, k // 2)) * k

    e = e * m
    return (box(e, outer) - box(e, inner)).clamp_min(0) / (box(m, outer) - box(m, inner)).clamp_min(1)


class CounterfactualNet(nn.Module):
    def __init__(self, width: int = 48, head: int = 128):
        super().__init__()
        inputs = 2 * CONTEXT + 1 + N_SCENE
        self.body = HalfUNet(inputs, width)
        extra = N_SCENE + N_FRAME + 3
        self.head = nn.Sequential(
            nn.Conv2d(4 * width + extra, head, 1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(head, head, 1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(head, 2, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, frames: torch.Tensor, scene: torch.Tensor, about: torch.Tensor, ok: torch.Tensor):
        """frames (N, 7, H, W) residuals, scene (N, 8, H, W), about (N, 3), ok (N, H, W). -> mean, log-variance.

        H and W must be equal and divisible by 8.
        """
        n = frames.shape[0]
        x = torch.cat([frames, scene], 1)
        turned = torch.cat([torch.rot90(x, k, (2, 3)) for k in range(4)], 0)
        sides = self.body(turned).split(n, 0)
        features = torch.cat([torch.rot90(s, -k, (2, 3)) for k, s in enumerate(sides)], 1)

        mask = ok[:, None].to(frames.dtype)
        now = frames[:, CONTEXT : CONTEXT + 1].square()
        around = frames.square().mean(1, keepdim=True)
        energy = torch.cat(
            [ring_energy(now, mask, 17, 7), ring_energy(around, mask, 17, 7), ring_energy(now, mask, 41, 17)], 1
        )
        when = about[:, :, None, None].expand(-1, -1, *frames.shape[2:])
        out = self.head(torch.cat([features, scene, (energy + 0.1).log(), when], 1))
        return out[:, 0].float(), 3 * torch.tanh(out[:, 1].float() / 3)
