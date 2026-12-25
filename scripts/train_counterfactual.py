"""Train the counterfactual world model on raw pixels of the training CCDs. No labels, no simulated objects.

    python scripts/train_counterfactual.py --minutes 30 15 --seeds 0 1

The CCDs are put through the analytic model once and kept on the GPU; every seed then trains on the same data.
Validation is the likelihood of pixels on three other CCDs, compared with the analytic model (mean 0, variance 1).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from faintline.config import load_paths
from faintline.counterfactual import CounterfactualNet, Seen
from faintline.counterfactual.network import CONTEXT
from faintline.data import load_ccd

TRAIN = ("tess-s019-c1-3", "tess-s007-c1-4", "tess-s004-c1-4", "tess-s008-c1-4", "tess-s017-c1-4", "tess-s021-c1-4")
VALIDATION = ("tess-s018-c1-4", "tess-s013-c1-4", "tess-s019-c1-4")
CROP, EDGE, PAD = 160, 16, 32


class Field:
    """One CCD on the GPU, padded so crops can reach past its edge as they do at inference."""

    def __init__(self, ccd, device):
        seen = Seen(ccd.cube.to(device), ccd.t)
        border = (PAD,) * 4
        self.w = torch.zeros(len(seen.w), 2048 + 2 * PAD, 2048 + 2 * PAD, dtype=torch.float16, device=device)
        self.w[:, PAD:-PAD, PAD:-PAD] = seen.w
        self.scene = F.pad(seen.scene, border)
        self.about = seen.about

    def crops(self, t, y, x):
        """t, y, x: (B,) frame and top-left corner. -> frames (B, 7, C, C), scene (B, 8, C, C), about, ok."""
        device = self.w.device
        steps = torch.arange(-CONTEXT, CONTEXT + 1, device=device)
        ts = (t[:, None] + steps).clamp(0, len(self.w) - 1)
        span = torch.arange(CROP, device=device)
        yy, xx = y[:, None] + span, x[:, None] + span
        frames = self.w[ts[:, :, None, None], yy[:, None, :, None], xx[:, None, None, :]].float()
        channels = torch.arange(len(self.scene), device=device)
        scene = self.scene[channels[None, :, None, None], yy[:, None, :, None], xx[:, None, None, :]]
        return frames, scene, self.about[t], scene[:, 4]

    def sample(self, n, generator):
        device = self.w.device
        t = torch.randint(0, len(self.w), (n,), device=device, generator=generator)
        high = 2048 + 2 * PAD - CROP + 1
        y, x = torch.randint(0, high, (2, n), device=device, generator=generator)
        return self.crops(t, y, x)


def nll(net, batch):
    """Mean negative log-likelihood per searched pixel, and the same for the analytic model alone."""
    frames, scene, about, ok = batch
    with torch.autocast(frames.device.type, torch.bfloat16):
        mean, logvar = net(frames, scene, about, ok)
    inner = (slice(None), slice(EDGE, -EDGE), slice(EDGE, -EDGE))
    target, valid = frames[:, CONTEXT][inner], ok[inner]
    mean, logvar = mean[inner], logvar[inner]
    n = valid.sum().clamp_min(1)
    ours = (0.5 * (logvar + (target - mean).square() * torch.exp(-logvar)) * valid).sum() / n
    analytic = (0.5 * target.square() * valid).sum() / n
    return ours, analytic


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--minutes", type=float, nargs="+", default=[30, 15])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--train", nargs="+", default=list(TRAIN))
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    args = p.parse_args()
    device, t0 = "cuda", time.time()
    out = load_paths().work_root
    out.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")

    def log(**row):
        row = dict(elapsed=round(time.time() - t0), **row)
        print(json.dumps(row), flush=True)
        with (out / "train.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    # reading is the slow part: fetch cubes side by side, process them one at a time
    with ThreadPoolExecutor(3) as pool:
        loaded = pool.map(load_ccd, args.train + list(VALIDATION))
        fields = []
        for slug, ccd in zip(args.train + list(VALIDATION), loaded, strict=True):
            fields.append(Field(ccd, device))
            log(ready=slug, frames=len(ccd.t), gpu_gb=round(torch.cuda.memory_allocated() / 2**30, 1))
    train, held = fields[: len(args.train)], fields[len(args.train) :]
    fixed = torch.Generator(device).manual_seed(123)
    validation = [f.sample(64, fixed) for f in held]

    for seed, minutes in zip(args.seeds, args.minutes, strict=True):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        generator = torch.Generator(device).manual_seed(seed)
        net = CounterfactualNet(width=args.width).to(device)
        ema = copy.deepcopy(net).eval().requires_grad_(False)
        fast = torch.compile(net)
        opt = torch.optim.AdamW(net.parameters(), args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
        log(seed=seed, parameters=sum(q.numel() for q in net.parameters()), minutes=minutes, batch=args.batch)
        started, step, running = time.time(), 0, []
        while (progress := (time.time() - started) / (60 * minutes)) < 1:
            warm = min(1.0, (step + 1) / 300)
            for group in opt.param_groups:
                group["lr"] = args.lr * warm * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress)))
            # a batch of 8 groups, each from one CCD
            parts = [train[i].sample(args.batch // 8, generator) for i in rng.integers(0, len(train), 8)]
            batch = [torch.cat(x) for x in zip(*parts, strict=True)]
            for axis in (-1, -2):
                if rng.random() < 0.5:
                    batch[0], batch[1], batch[3] = (batch[i].flip(axis) for i in (0, 1, 3))
            loss, analytic = nll(fast, batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
            with torch.no_grad():
                decay = min(0.998, step / (step + 20))
                for a, b in zip(ema.parameters(), net.parameters(), strict=True):
                    a.lerp_(b, 1 - decay)
            running.append(torch.stack([loss.detach(), analytic]))
            if step == 1 or step % 500 == 0:
                with torch.no_grad():
                    scores = [nll(ema, v) for v in validation]
                mean = torch.stack(running).mean(0)
                running = []
                log(
                    seed=seed,
                    step=step,
                    train_nll=round(float(mean[0]), 4),
                    train_analytic=round(float(mean[1]), 4),
                    held_gain={s: round(float(a - o), 4) for s, (o, a) in zip(VALIDATION, scores, strict=True)},
                )
                torch.save(
                    dict(model=ema.state_dict(), width=args.width, step=step, seed=seed, train=args.train),
                    out / f"counterfactual_seed{seed}.pt",
                )
        torch.save(
            dict(model=ema.state_dict(), width=args.width, step=step, seed=seed, train=args.train),
            out / f"counterfactual_seed{seed}.pt",
        )
        log(seed=seed, done=step)


if __name__ == "__main__":
    main()
