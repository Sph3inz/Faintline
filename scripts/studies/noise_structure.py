"""Two checks before training a telescope world model: python scripts/studies/noise_structure.py <slug>

1. How far is the per-pixel noise from pure photon noise (the part no model can remove)?
2. Does the static star image predict each tile's PCA patterns in pixels the fit never saw?
   Per-frame spatial regression on scene features, fitted on half the pixels, scored on the other half.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from faintline import search as S
from faintline.config import load_paths
from faintline.data import load_ccd

OUT = load_paths().work_root

slug = sys.argv[1]
dev = "cuda"
cfg = S.Config(n_pca=0, med_max=2000, mad_max=40)
x, b, t, *_ = load_ccd(slug)
raw = x[:, ::8, ::8].numpy()
level = np.median(raw, 0)
x = S.subtract_sky(x.to(dev))
med = torch.cat([x[:, r : r + 128].median(0).values for r in range(0, 2048, 128)])
w, inv = S.whiten(x, cfg)
mad = (1 / inv.clamp_min(1e-6))[::8, ::8].cpu().numpy()
ok = (inv > 0)[::8, ::8].cpu().numpy()
ph = np.sqrt(np.clip(level, 0, None) / (7200 * 0.8))
rep = {
    "slug": slug,
    "T": len(t),
    "median_level": float(np.median(level[ok])),
    "median_mad": float(np.median(mad[ok])),
    "median_photon": float(np.median(ph[ok])),
    "mad_over_photon_pct": np.percentile((mad / np.maximum(ph, 1e-3))[ok], [10, 50, 90]).round(2).tolist(),
}
# scene features: image, first and second derivatives, in noise units
m = med.clamp(-50, 3000)[None, None]
k = torch.tensor([[-0.5, 0, 0.5]], device=dev)
dx = F.conv2d(m, k[None, None], padding=(0, 1))
dy = F.conv2d(m, k.T[None, None], padding=(1, 0))
dxx = F.conv2d(dx, k[None, None], padding=(0, 1))
dyy = F.conv2d(dy, k.T[None, None], padding=(1, 0))
dxy = F.conv2d(dx, k.T[None, None], padding=(1, 0))
feat = torch.cat([m, dx, dy, dxx, dyy, dxy, torch.ones_like(m)], 1)[0] * inv
rng = torch.Generator(device=dev).manual_seed(0)
tot = {"scene": [], "pca10": [], "pca10_then_scene": []}


def scene_r2(y, A, tr):  # y (T,P), A (P,K)
    a = A[tr]
    s = a.norm(dim=0).clamp_min(1e-6)
    a = a / s
    q = torch.linalg.solve(a.T @ a + 1e-3 * torch.eye(a.shape[1], device=dev), a.T @ y[:, tr].T)
    p = (A[~tr] / s @ q).T
    return 1 - ((y[:, ~tr] - p) ** 2).sum() / (y[:, ~tr] ** 2).sum()


for r in range(0, 2048, 128):
    for c in range(0, 2048, 128):
        g = (inv[r : r + 64, c : c + 64] > 0).flatten()
        if g.float().mean() < 0.5:
            continue
        y = w[:, r : r + 64, c : c + 64].flatten(1)[:, g]
        A = feat[:, r : r + 64, c : c + 64].flatten(1).T[g]
        tr = torch.rand(len(A), generator=rng, device=dev) < 0.5
        tot["scene"].append(float(scene_r2(y, A, tr)))
        u = torch.linalg.svd(y[:, tr], full_matrices=False)[0][:, :10]
        res = y - u @ (u.T @ y)
        tot["pca10"].append(float(1 - (res[:, ~tr] ** 2).sum() / (y[:, ~tr] ** 2).sum()))
        tot["pca10_then_scene"].append(float(scene_r2(res, A, tr)))
rep["r2_unseen_pixels"] = {k: np.percentile(v, [10, 50, 90]).round(4).tolist() for k, v in tot.items()}
print(json.dumps(rep))
(OUT / f"world_check_{slug}.json").write_text(json.dumps(rep))
