"""Collect the arrays behind the step-by-step figures: one real object, seen at every stage of the pipeline.

    python scripts/figure_data.py tess-s020-c1-4 --checkpoint runs/world/world_k1_tess-s013-c1-4.pt \
        --evaluation work/eval_tess-s020-c1-4.json --out work/figure_s020.npz

For the objects the world model sees best (and best compared with PCA): a cutout of one frame before and after each
step, the noise the model predicts there, and the stacked signal along the object's true TESS path after 10, 25, 50 and
100 percent of the frames. Needs a GPU. scripts/make_report_figures.py draws from the result.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from faintline import search as S
from faintline.counterfactual.objects import positions
from faintline.data import find_ccd, load_ccd
from faintline.models.world import apply_world, load_world

CFG = S.Config(n_pca=10, med_max=2000.0, mad_max=40.0, mad_floor=0.06)
CROP, MAP = 96, 20
SHARES = (0.1, 0.25, 0.5, 1.0)


def stack_maps(num: torch.Tensor, den: torch.Tensor, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """(shares, 41, 41): signal-to-noise around the object's path after each share of the frames, evenly spread."""
    device = num.device
    frames, last = num.shape[0], num.shape[-1] - 1
    offset = torch.arange(-MAP, MAP + 1, device=device)
    cx = torch.from_numpy(np.rint(xs).astype(np.int64)).to(device) + S.PAD
    cy = torch.from_numpy(np.rint(ys).astype(np.int64)).to(device) + S.PAD
    xx = (cx[:, None] + offset).clamp(0, last)
    yy = (cy[:, None] + offset).clamp(0, last)
    k = torch.arange(frames, device=device)[:, None, None]
    n, d = num[k, yy[:, :, None], xx[:, None, :]], den[k, yy[:, :, None], xx[:, None, :]]
    out = []
    for share in SHARES:
        pick = torch.linspace(0, frames - 1, max(2, round(share * frames)), device=device).round().long()
        z = n[pick].sum(0) / d[pick].sum(0).clamp_min(1e-6).sqrt()
        far = (offset[:, None] ** 2 + offset[None] ** 2) > 36
        mid = z[far].median()
        z = (z - mid) / (1.4826 * (z[far] - mid).abs().median())
        out.append(z.cpu().numpy())
    return np.stack(out)


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("slug")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--evaluation", required=True, help="the eval_<slug>.json of the same CCD")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    device = "cuda"

    ccd = load_ccd(args.slug)
    t = ccd.t
    run = json.loads(open(args.evaluation).read())
    world = np.array([np.nan if v is None else v for v in run["arms"]["released-world"]["known"]])
    pca = np.array([np.nan if v is None else v for v in run["arms"]["pca"]["known"]])
    seen = np.flatnonzero(world > 6)
    chosen = {int(seen[np.argmax(world[seen])]), int(seen[np.argmax(world[seen] / np.clip(pca[seen], 1, None))])}
    catalogue = [k for k in json.loads((find_ccd(args.slug) / "known.json").read_text()) if "ra" in k["horizons"]]

    raw = ccd.cube.to(device)
    sky = S.subtract_sky(raw.clone())
    median = torch.cat([sky[:, r : r + 128].median(0).values for r in range(0, sky.shape[1], 128)])
    static = S.whiten(S.subtract_sky(raw.clone()), CFG)[0].half().cpu()
    num_p, den_p, after_pca, _ = S.prepare(raw.clone(), CFG)
    after_pca = after_pca.half().cpu()
    maps = {}
    found = []
    for i in sorted(chosen):
        xs, ys = positions(catalogue[i], ccd.sky2pix, ccd.bjd)
        found.append((i, xs, ys))
        maps[f"stack_pca_{i}"] = stack_maps(num_p, den_p, xs, ys)
    del num_p, den_p
    net, _ = load_world(args.checkpoint, device)
    residual, weight, inverse = apply_world(net, raw.clone(), t, CFG)
    num_w, den_w = S.matched_frames(residual, inverse, weight)

    out = dict(slug=args.slug, frames=len(t), median=median[::4, ::4].half().cpu().numpy())
    objects = []
    mid = len(t) // 2
    for i, xs, ys in found:
        maps[f"stack_world_{i}"] = stack_maps(num_w, den_w, xs, ys)
        x, y = int(round(float(xs[mid]))), int(round(float(ys[mid])))
        x0, y0 = int(np.clip(x - CROP // 2, 0, 2048 - CROP)), int(np.clip(y - CROP // 2, 0, 2048 - CROP))
        window = (slice(y0, y0 + CROP), slice(x0, x0 + CROP))
        stages = dict(
            raw=raw[mid][window],
            stars=median[window],
            static=static[mid][window],
            pca=after_pca[mid][window],
            world=residual[mid][window],
            noise=1 / (inverse[window] * weight[mid][window].float().sqrt()).clamp_min(1e-4),
        )
        for name, image in stages.items():
            out[f"{name}_{i}"] = image.float().cpu().numpy()
        k = catalogue[i]
        objects.append(
            dict(
                index=i,
                name=k["name"],
                v=k["v"],
                au=k["au"],
                at=[x - x0, y - y0],
                path=[(np.asarray(xs) - x0).tolist(), (np.asarray(ys) - y0).tolist()],
                snr_world=float(world[i]),
                snr_pca=float(pca[i]),
            )  # fmt: skip
        )
    out.update(maps)
    out["objects"] = json.dumps(objects)
    np.savez_compressed(args.out, **out)
    print("saved", args.out, [(o["name"], o["snr_pca"], o["snr_world"]) for o in objects])


if __name__ == "__main__":
    main()
