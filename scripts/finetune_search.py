"""Second training stage: train the world model through the search itself.

    python scripts/finetune_search.py --init counterfactual_seed0.pt --minutes 25

The first stage maximises the likelihood of single pixels, which never charges the model for removing an object's own
light or for noise that is correlated between pixels and frames. Here simulated objects are added to the raw images of
the training CCDs, the model's maps are stacked along their paths, and the loss is on the signal-to-noise that comes
out, measured against empty paths through the same maps.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from faintline import search as S
from faintline.config import load_paths
from faintline.counterfactual import CounterfactualNet, Seen
from faintline.counterfactual.objects import inject
from faintline.counterfactual.pipeline import Refining
from faintline.data import draw_objects, load_ccd
from faintline.models.world import apply_world, load_world

TRAIN = ("tess-s008-c1-4", "tess-s017-c1-4", "tess-s021-c1-4")
VALIDATION = ("tess-s018-c1-4", "tess-s019-c1-4")
CROP, EDGE, CHUNK = 256, 16, 24
NULLS, LINE, WIDTH = 1024, 6.0, 1.0
CFG = S.Config(n_pca=10, med_max=2000.0, mad_max=40.0, mad_floor=0.06)


class Variant:
    """One CCD with simulated objects in its raw images, after the noise model. Cubes stay in host memory."""

    def __init__(self, ccd, device, rng, objects: int, lo: float, hi: float, base=None):
        t = ccd.t
        self.pool = S.orbit_tracks(ccd.sky2pix, ccd.pix2sky, ccd.bjd, t, (2048, 2048), 600, rng)
        x0, y0, mag, tracks = draw_objects(rng, objects, self.pool, lo=lo, hi=hi)
        raw = ccd.cube.to(device).clone()
        inject(raw, t, x0, y0, mag, tracks, rng.uniform(0.65, 0.9, objects))
        seen = Seen(raw, t) if base is None else Refining(raw, t, lambda x: apply_world(base, x, t, CFG))
        self.w, self.inv, self.scene, self.about = seen.w.cpu(), seen.inv, seen.scene, seen.about
        self.base = None if base is None else seen.base.half().cpu()
        del seen, raw
        torch.cuda.empty_cache()
        dx, dy = S.track_offsets(tracks, t)
        self.x, self.y = x0[:, None] + dx, y0[:, None] + dy  # (N, T)
        ox, oy = S.track_offsets(self.pool, t)
        self.ox, self.oy = np.concatenate([ox, -ox]), np.concatenate([oy, -oy])  # null motions, both directions

    def crop(self, rng, frames: np.ndarray):
        """A window around one object: its corner, the objects that stay inside it and empty paths through it."""
        i = rng.integers(len(self.x))
        corner = [
            int(np.clip(v[i, frames].mean() - CROP / 2 + rng.uniform(-60, 60), 0, 2048 - CROP))
            for v in (self.x, self.y)
        ]
        x, y = self.x[:, frames] - corner[0], self.y[:, frames] - corner[1]
        within = (x > EDGE) & (x < CROP - EDGE - 1) & (y > EDGE) & (y < CROP - EDGE - 1)
        mine = np.flatnonzero(within.mean(1) > 0.85)
        ox, oy = self.ox[:, frames], self.oy[:, frames]
        k = rng.integers(0, len(ox), 4 * NULLS)
        lo_x, hi_x = EDGE - ox[k].min(1), CROP - EDGE - 1 - ox[k].max(1)
        lo_y, hi_y = EDGE - oy[k].min(1), CROP - EDGE - 1 - oy[k].max(1)
        fits = (hi_x > lo_x) & (hi_y > lo_y)
        k, lo_x, hi_x, lo_y, hi_y = k[fits], lo_x[fits], hi_x[fits], lo_y[fits], hi_y[fits]
        nx = rng.uniform(lo_x, hi_x)[:, None] + ox[k]
        ny = rng.uniform(lo_y, hi_y)[:, None] + oy[k]
        if len(mine):
            gap = (nx[:, None] - x[mine][None]) ** 2 + (ny[:, None] - y[mine][None]) ** 2
            clear = gap.min((1, 2)) > 25
            nx, ny = nx[clear], ny[clear]
        return corner, (x[mine], y[mine], within[mine]), (nx[:NULLS], ny[:NULLS])


def maps(net, v: Variant, corner, frames: np.ndarray, grad: bool):
    """The model's numerator and inverse variance for one window: (F, C, C) each, plus the pixel likelihood."""
    device = v.inv.device
    cx, cy = corner
    ys, xs = slice(cy, cy + CROP), slice(cx, cx + CROP)
    inv = v.inv[ys, xs]
    ok = (inv > 0).float()
    scene = v.scene[:, ys, xs]
    kernel = S.psf_kernel(device)
    ts = torch.as_tensor(frames, device=device)
    near = (ts[:, None] + torch.arange(-3, 4, device=device)).clamp(0, len(v.w) - 1)
    window = v.w[:, ys, xs].to(device)
    weight = None if v.base is None else v.base[:, ys, xs].to(device)

    def part(x, about):
        n = len(x)
        with torch.autocast("cuda", torch.bfloat16):
            mean, logvar = net(x, scene.expand(n, -1, -1, -1), about, ok.expand(n, -1, -1))
        return mean, logvar

    nums, dens, nll = [], [], 0.0
    for first in range(0, len(frames), CHUNK):
        index = near[first : first + CHUNK]
        short = CHUNK - len(index)
        if short:  # keep one shape, so the compiled model is not rebuilt
            index = torch.cat([index, index[-1:].expand(short, -1)])
        x = window[index.flatten()].float().reshape(CHUNK, 7, CROP, CROP)
        about = v.about[index[:, 3]]
        mean, logvar = checkpoint(part, x, about, use_reentrant=False) if grad else part(x, about)
        keep = CHUNK - short
        mean, logvar, target = mean[:keep], logvar[:keep], x[:keep, 3]
        residual = (target - mean) * ok
        a = inv * torch.exp(-logvar)
        if weight is not None:
            a = a * weight[ts[first : first + keep]].float()
        n = F.conv2d((residual * a)[:, None], kernel, padding=2)[:, 0]
        d = F.conv2d((inv * a)[:, None], kernel**2, padding=2)[:, 0]
        lim = 5 * d.clamp_min(1e-12).sqrt()
        nums.append(torch.maximum(torch.minimum(n, lim), -lim))
        dens.append(d)
        inner = (slice(None), slice(EDGE, -EDGE), slice(EDGE, -EDGE))
        if weight is None:
            loss = 0.5 * (logvar + (target - mean).square() * torch.exp(-logvar)) * ok
        else:  # refining: keep the correction small unless the stacked signal asks for it
            loss = 0.5 * (logvar.square() + mean.square()) * ok
        nll = nll + loss[inner].sum()
    pixels = ok[EDGE:-EDGE, EDGE:-EDGE].sum() * len(frames)
    return torch.cat(nums), torch.cat(dens), nll / pixels.clamp_min(1)


def stacked(num, den, x: np.ndarray, y: np.ndarray, valid: np.ndarray | None = None):
    """Stack paths given as (M, F) window positions. Returns signal-to-noise and inverse variance."""
    device = num.device
    ix = torch.from_numpy(np.clip(np.rint(x), 0, CROP - 1).astype(np.int64)).to(device)
    iy = torch.from_numpy(np.clip(np.rint(y), 0, CROP - 1).astype(np.int64)).to(device)
    k = torch.arange(num.shape[0], device=device)[None]
    n, d = num[k, iy, ix], den[k, iy, ix]
    if valid is not None:
        mask = torch.from_numpy(valid).to(device)
        n, d = n * mask, d * mask
    d = d.sum(1)
    return n.sum(1) / d.clamp_min(1e-6).sqrt(), d


def strengths(num, den, objects, nulls):
    """Signal-to-noise of each object against the empty paths; heavy tails among the empty paths count against it."""
    s0, d0 = stacked(num, den, *nulls)
    s0 = s0[d0 > 0.3 * d0.median()]
    centre = s0.mean()
    scale = (s0 - centre).pow(4).mean().pow(0.25) / 1.3161  # equals the standard deviation for Gaussian noise
    s, d = stacked(num, den, *objects)
    usable = d > 0.3 * d0.median()
    return (s[usable] - centre) / scale


@torch.no_grad()
def validate(net, fixed):
    zs = []
    for v, frames, corner, objects, nulls in fixed:
        num, den, _ = maps(net, v, corner, frames, grad=False)
        zs.append(strengths(num, den, objects, nulls))
    z = torch.cat(zs)
    line = LINE * math.sqrt(0.5)
    return z, float((z > line).float().mean()), float(torch.sigmoid((z - line) / WIDTH).mean())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", required=True)
    p.add_argument("--base", help="previous world model whose maps the network refines")
    p.add_argument("--validation", nargs="+", default=list(VALIDATION))
    p.add_argument("--train", nargs="+", default=list(TRAIN))
    p.add_argument("--variants", type=int, default=2)
    p.add_argument("--minutes", type=float, default=25)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--frames", type=int, default=96)
    p.add_argument("--name", default="counterfactual_ft")
    args = p.parse_args()
    device, t0 = "cuda", time.time()
    out = load_paths().work_root
    out.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")

    def log(**row):
        row = dict(elapsed=round(time.time() - t0), **row)
        print(json.dumps(row), flush=True)
        with (out / "finetune.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    state = torch.load(args.init, map_location=device, weights_only=True)
    rng = np.random.default_rng(5)
    base_net = None
    if args.base:
        base_net, info = load_world(args.base, device)
        seen_by_base = set(info["train"]) & set(args.train + args.validation)
        if seen_by_base:
            raise SystemExit(f"the base model trained on {sorted(seen_by_base)}")
    fixed = []
    for slug in args.validation:
        v = Variant(load_ccd(slug), device, np.random.default_rng(77), 600, 20.3, 22.2, base_net)
        frames = np.arange(0, len(v.w), 2)
        r = np.random.default_rng(11)
        fixed += [(v, frames, *v.crop(r, frames)) for _ in range(32 // len(args.validation))]
        log(ready=slug, gpu_gb=round(torch.cuda.memory_allocated() / 2**30, 1))
    train = []
    for slug in args.train:
        ccd = load_ccd(slug)
        for _ in range(args.variants):
            train.append(Variant(ccd, device, rng, 500, 19.8, 22.2, base_net))
            log(ready=slug, gpu_gb=round(torch.cuda.memory_allocated() / 2**30, 1))

    net = CounterfactualNet(width=state["width"]).to(device)
    net.load_state_dict(state["model"])
    if args.base:  # start exactly at the base model's maps
        torch.nn.init.zeros_(net.head[-1].weight)
        torch.nn.init.zeros_(net.head[-1].bias)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    fast, fast_ema = torch.compile(net), torch.compile(ema)
    opt = torch.optim.AdamW(net.parameters(), args.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)

    base, base_found, base_soft = validate(fast_ema, fixed)
    log(step=0, objects=len(base), found=round(base_found, 4), soft=round(base_soft, 4))

    def save(step):
        torch.save(
            dict(model=ema.state_dict(), width=state["width"], step=step, seed=state["seed"],
                 train=sorted(set(args.train) | set(state["train"])), refine=bool(args.base)),
            out / f"{args.name}.pt",
        )  # fmt: skip

    started, step, running = time.time(), 0, []
    while (progress := (time.time() - started) / (60 * args.minutes)) < 1:
        warm = min(1.0, (step + 1) / 50)
        for group in opt.param_groups:
            group["lr"] = args.lr * warm * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))
        v = train[rng.integers(len(train))]
        frames = np.sort(rng.choice(len(v.w), args.frames, replace=False))
        corner, objects, nulls = v.crop(rng, frames)
        if not len(objects[0]):
            continue
        num, den, nll = maps(fast, v, corner, frames, grad=True)
        z = strengths(num, den, objects, nulls)
        if not len(z):
            continue
        # soft share of objects missed, with the line scaled to the share of frames used
        line = LINE * math.sqrt(args.frames / len(v.w))
        miss = torch.sigmoid((line - z) / WIDTH).mean()
        loss = miss + (0.02 if args.base else 0.3) * nll
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        with torch.no_grad():
            decay = min(0.99, step / (step + 10))
            for a, b in zip(ema.parameters(), net.parameters(), strict=True):
                a.lerp_(b, 1 - decay)
        running.append(torch.stack([miss.detach(), nll.detach()]))
        if step % 100 == 0 or step == 10:
            z, found, soft = validate(fast_ema, fixed)
            mean = torch.stack(running).mean(0)
            running = []
            ratio = float((z / base.clamp_min(1))[base > 2].median()) if len(z) == len(base) else 0.0
            log(step=step, miss=round(float(mean[0]), 4), nll=round(float(mean[1]), 4), found=round(found, 4),
                soft=round(soft, 4), strength_vs_start=round(ratio, 4))  # fmt: skip
            save(step)
    save(step)
    log(done=step)


if __name__ == "__main__":
    main()
