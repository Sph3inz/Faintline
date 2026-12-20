"""Can a better simple filter do what the world model does?

    python scripts/studies/simple_filters.py tess-s018-c1-4 ...

Paired gain of 17 background and PCA settings over the current one, on 512 px regions with objects in the raw cube.
Choose the setting on the CCDs the models train on, then read it on the unseen ones.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import torch

from faintline import search as S
from faintline.config import load_paths
from faintline.data import load_ccd
from faintline.metrics import gain_mag, local_strength

OUT = load_paths().work_root

dev = "cuda"
N = 512
base = dict(n_pca=10, med_max=2000, mad_max=40, mad_floor=0.06)
grid = {"now b2 h12 k10": {}}
for bl, h in ((2, 24), (4, 16), (5, 24), (8, 24), (8, 40), (12, 40), (16, 60)):
    for k in (5, 10):
        grid[f"b{bl} h{h} k{k}"] = dict(blind=bl, half=h, n_pca=k)
grid["b2 h12 k5"] = dict(n_pca=5)
grid["b8 h24 k2"] = dict(blind=8, half=24, n_pca=2)
for slug in sys.argv[1:]:
    g = np.random.default_rng(78)
    cube, b, t, s2p, p2s = load_ccd(slug)
    pool = S.orbit_tracks(s2p, p2s, b, t, (2048, 2048), 600, g)
    Z = {k: [] for k in grid}
    for ry, rx in ((256, 256), (256, 1216), (1216, 256), (1216, 1216)):
        n = 70
        x = cube[:, ry : ry + N, rx : rx + N].clone().to(dev)
        x0, y0 = g.uniform(100, N - 100, (2, n))
        mag = g.uniform(18.5, 21.5, n)
        tr = pool[g.integers(0, len(pool), n)]
        S.inject(x, t, x0, y0, mag, tr)
        for k, v in grid.items():
            with torch.no_grad():
                num, den, *_ = S.prepare(x.clone(), S.Config(**{**base, **v}))
                Z[k].append(local_strength(num, den, t, x0, y0, tr, N))
                del num, den
    Z = {k: np.concatenate(v) for k, v in Z.items()}
    ref = Z["now b2 h12 k10"]
    res = {}
    for k in grid:
        q = gain_mag(Z[k], ref)
        q = q[np.isfinite(q)]
        res[k] = round(float(np.median(q)), 3)
    print(slug, dict(sorted(res.items(), key=lambda v: -v[1])), flush=True)
    (OUT / f"fair_{slug}.json").write_text(json.dumps(res))
print("DONE")
