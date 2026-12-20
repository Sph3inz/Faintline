"""Compare preprocessing choices by forced photometry on injections. Never touches the held-out CCD."""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch

from faintline import search as S
from faintline.config import load_paths
from faintline.data import DEV_CCDS, draw_objects, load_ccd
from faintline.metrics import depth50, forced

OUT = load_paths().work_root

slug = sys.argv[1]
assert slug in DEV_CCDS
rng = np.random.default_rng(11)
dev = "cuda"
t0 = time.time()
x, b, t, s2p, p2s = load_ccd(slug)
pool = S.orbit_tracks(s2p, p2s, b, t, (2048, 2048), 1500, rng)
tpl = S.cover(pool, t)
print(
    slug,
    "T",
    len(t),
    "templates",
    len(tpl),
    "pool vx",
    np.percentile(pool[:, 0], [0, 50, 100]).round(3),
    "vy",
    np.percentile(pool[:, 1], [0, 50, 100]).round(3),
    f"{time.time() - t0:.0f}s",
    flush=True,
)
x0, y0, mag, tr = draw_objects(rng, 800, pool)
x = x.to(dev)
S.inject(x, t, x0, y0, mag, tr)
x = x.cpu()
M = 40000
nx, ny = rng.uniform(20, 2028, (2, M))
ntr = pool[rng.integers(0, len(pool), M)]
C = S.Config
BEST = dict(n_pca=10, med_max=2000, mad_max=40)
cfgs = {
    "base_flat": C(weight="flat"),
    "base": C(),
    "pca2": C(n_pca=2),
    "pca5": C(n_pca=5),
    "pca10": C(n_pca=10),
    "pca20": C(n_pca=20),
    "blind4": C(blind=4, half=16),
    "blind4_pca5": C(blind=4, half=16, n_pca=5),
    "blind5h24_pca10": C(blind=5, half=24, n_pca=10),
    "med1000": C(med_max=1000, mad_max=25),
    "med1000_pca5": C(med_max=1000, mad_max=25, n_pca=5),
    "med2000_pca10": C(med_max=2000, mad_max=40, n_pca=10),
    "med2000_b4_pca10": C(med_max=2000, mad_max=40, n_pca=10, blind=4, half=16),
    "floor": C(**BEST, mad_floor=0.06),
    "floor_w8": C(**BEST, mad_floor=0.06, weight_tile=8),
    "floor_w32": C(**BEST, mad_floor=0.06, weight_tile=32),
    "floor_pca15": C(**{**BEST, "n_pca": 15}, mad_floor=0.06),
}
res = {}
for name, cfg in cfgs.items():
    with torch.no_grad():
        num, den, w, inv = S.prepare(x.to(dev), cfg)
        del w
        s0, d0 = forced(num, den, t, nx, ny, ntr)
        s, d = forced(num, den, t, x0, y0, tr)
    fl = cfg.min_depth * np.median(d0[d0 > 0])
    ok0, ok = d0 > fl, d > fl
    s0 = s0[ok0]
    mu = np.median(s0)
    sd = 1.4826 * np.median(abs(s0 - mu))
    z = np.where(ok, (s - mu) / sd, -9)
    f = mag < 21
    fl_ = 10 ** (-0.4 * (mag - 20.44))
    res[name] = dict(
        V50_5=depth50(mag, z > 5)[0],
        V50_7=depth50(mag, z > 7)[0],
        rec7=float((z > 7).mean()),
        cover=float(ok0.mean()),
        masked=float((inv == 0).float().mean()),
        null=float(sd),
        tail=float(((s0 - mu) / sd > 5).mean()),
        z_per_flux=float(np.median((z / fl_)[f & ok])),
    )
    print(
        f"{name:18s}",
        {k: (round(v, 4) if v is not None else None) for k, v in res[name].items()},
        f"{time.time() - t0:.0f}s",
        flush=True,
    )
    del num, den
    torch.cuda.empty_cache()
(OUT / f"tune_{slug}.json").write_text(json.dumps({"T": len(t), "templates": len(tpl), "configs": res}, indent=1))
print("DONE", flush=True)
