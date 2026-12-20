"""Blind search of one CCD, with its depth and false alarms.

    python scripts/blind_search.py tess-s018-c1-4 --arm pca
    python scripts/blind_search.py tess-s018-c1-4 --arm world --checkpoint runs/world/world_k1_tess-s018-c1-4.pt

Three passes over the same CCD: forward (real detections), mirrored tracks (false alarms), and forward again with
simulated objects in the raw images (recall and V50). A world model is refused if it trained on the CCD.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np
import torch

from faintline import search as S
from faintline.config import load_paths
from faintline.data import HELD_OUT, draw_objects, load_ccd
from faintline.metrics import depth50, forced
from faintline.models.world import apply_world, load_world

FLOOR = 5.0  # weakest candidate kept in the output
THRESHOLDS = (5, 5.5, 6, 6.5, 7, 7.5, 8, 9, 10)
MIRROR = np.array([-1, 1, -1, 1])


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("slug")
    p.add_argument("--arm", choices=("pca", "world", "hnet"), default="pca")
    p.add_argument("--tag", help="name in the output file (default: the arm)")
    p.add_argument("--checkpoint", help="world model checkpoint")
    p.add_argument("--objects", type=int, default=600)
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="override a search setting")
    p.add_argument("--final", action="store_true", help=f"required to open the frozen test CCD {HELD_OUT}")
    return p.parse_args()


def settings(overrides: list[str]) -> S.Config:
    base = dict(n_pca=10, med_max=2000.0, mad_max=40.0, mad_floor=0.06)
    kinds = {f.name: type(f.default) for f in dataclasses.fields(S.Config)}
    pairs = (item.split("=", 1) for item in overrides)
    return S.Config(**{**base, **{k: kinds[k](v) for k, v in pairs}})


def preparer(args, cfg: S.Config, t, device):
    """The only step that differs between arms: raw cube -> matched-filter numerator and inverse variance per frame."""
    if args.arm == "pca":
        return lambda cube: S.prepare(cube, cfg)[:2]
    if args.arm == "hnet":
        from faintline.stage1.arm import prepare_hnet

        return lambda cube: prepare_hnet(cube, cfg, load_paths().checkpoint_s1)
    net, _ = load_world(args.checkpoint, device, unseen=args.slug)

    def world(cube):
        residual, weight, inverse = apply_world(net, cube, t, cfg)
        return S.matched_frames(residual, inverse, weight)

    return world


@torch.no_grad()
def main() -> None:
    args, device, t0 = arguments(), "cuda", time.time()
    if (args.slug == HELD_OUT) != args.final:
        raise SystemExit("--final must be given for the frozen test CCD, and only for it")
    cfg, tag = settings(args.set), args.tag or args.arm
    ccd, rng = load_ccd(args.slug), np.random.default_rng(args.seed)
    t = ccd.t
    pool = S.orbit_tracks(ccd.sky2pix, ccd.pix2sky, ccd.bjd, t, (2048, 2048), 1500, rng)
    templates = S.cover(pool, t)
    x0, y0, mag, tracks = draw_objects(rng, args.objects, pool, sep=60)
    prepare = preparer(args, cfg, t, device)

    def log(*a):
        print(f"[{time.time() - t0:4.0f}s]", *a, flush=True)

    def scan(num, den, tpl):
        z, best, coverage, scale = S.search(num, den, t, tpl, cfg)
        return S.candidates(num, den, t, tpl, z, best, scale, cfg, FLOOR), coverage, scale

    log(args.slug, tag, cfg, "frames", len(t), "templates", len(templates))
    num, den = prepare(ccd.cube.to(device))
    real, coverage, scale = scan(num, den, templates)
    log("forward", len(real), "coverage", round(coverage, 3), "noise scale", round(float(scale.median()), 3))
    mirrored, *_ = scan(num, den, templates * MIRROR)
    log("mirrored", len(mirrored))
    del num, den
    torch.cuda.empty_cache()

    cube = ccd.cube.to(device)
    S.inject(cube, t, x0, y0, mag, tracks)
    num, den = prepare(cube)
    del cube
    found, *_ = scan(num, den, templates)

    # strength at the true tracks, in units of the scatter at random positions
    nx, ny = rng.uniform(20, 2028, (2, 40000))
    s0, d0 = forced(num, den, t, nx, ny, pool[rng.integers(0, len(pool), 40000)])
    s, d = forced(num, den, t, x0, y0, tracks)
    floor = cfg.min_depth * np.median(d0[d0 > 0])
    s0 = s0[d0 > floor]
    mid = np.median(s0)
    known = np.where(d > floor, (s - mid) / (1.4826 * np.median(abs(s0 - mid))), -9)
    known_v50 = depth50(mag, known >= 5)[0]
    log("known-track V50 at 5 sigma", known_v50)

    matches = [S.match(found, t, x0[i], y0[i], tracks[i]) for i in range(len(mag))]
    z = np.array([m["z"] if m else 0.0 for m in matches])
    table = {}
    for th in THRESHOLDS:
        hit = z >= th
        table[th] = dict(
            false_alarms=sum(c["keep"] and c["z"] >= th for c in mirrored),
            forward=sum(c["keep"] and c["z"] >= th for c in real),
            V50=depth50(mag, hit)[0],
            bright_recall=float(hit[mag < 20].mean()),
            recall=float(hit.mean()),
        )
        log(th, table[th])
    result = dict(
        slug=args.slug, arm=args.arm, config=dataclasses.asdict(cfg), coverage=coverage, known_track_V50_5sig=known_v50,
        frames=len(t), templates=len(templates), table=table, forward=real[:300], mirrored=mirrored[:300],
        injections=dict(mag=mag.tolist(), z=z.tolist(), z_known_track=known.tolist()),
    )  # fmt: skip
    out = load_paths().work_root
    out.mkdir(parents=True, exist_ok=True)
    (out / f"run_{tag}_{args.slug}.json").write_text(json.dumps(result, indent=1))
    log("DONE")


if __name__ == "__main__":
    main()
