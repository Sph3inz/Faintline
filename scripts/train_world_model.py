"""Train the telescope world model with one CCD left out.

    python scripts/train_world_model.py tess-s018-c1-4 --tag rawobj --steps 1000

The left-out CCD is loaded only to measure the real gain while training. It never gives gradients and never picks a
checkpoint: the last step is the result. Progress is also measured on a fixed strip of every training CCD that is never
trained on. A checkpoint with optimiser state is written at every evaluation; --resume continues from it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np
import torch

from faintline.config import load_paths
from faintline.data import DEV_CCDS, HELD_OUT
from faintline.models.world import World, read_checkpoint
from faintline.search import Config
from faintline.training import HeldOut, prepare_ccd, sample, score_model, score_pca

CFG = Config(n_pca=10, med_max=2000, mad_max=40, mad_floor=0.06)
LOSS_TO_MAG = 1.0857  # 2.5 / ln(10)
PEAK_LR = 1e-3


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("left_out", help="CCD the model must never see, e.g. tess-s018-c1-4")
    p.add_argument("--tag", required=True, help="name of this run in the output files")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--horizon", type=int, help="steps the learning rate decays over (default: --steps)")
    p.add_argument("--every", type=int, default=250, help="steps between evaluations")
    p.add_argument("--parts", default="rlv", help="r: response patterns, l: local predictors, v: noise level")
    p.add_argument("--jepa", type=float, default=0.0, help="weight of the latent-prediction loss")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", help="checkpoint to continue from")
    return p.parse_args()


def main() -> None:
    args, device, t0 = arguments(), "cuda", time.time()
    out = load_paths().work_root
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    slugs = [s for s in (*DEV_CCDS, HELD_OUT) if s != args.left_out]
    train = [prepare_ccd(s, CFG, device) for s in slugs]
    print("left out", args.left_out, "train on", slugs, vars(args), f"{time.time() - t0:.0f}s", flush=True)

    model, ema = World(parts=args.parts).to(device), World(parts=args.parts).to(device)
    ema.load_state_dict(model.state_dict())
    optimiser = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.01)
    start = 0
    if args.resume:
        c = read_checkpoint(args.resume, device)
        if c["left_out"] != args.left_out:
            raise ValueError("this checkpoint was trained on the CCD you want to hold out")
        model.load_state_dict(c["raw"])
        ema.load_state_dict(c["model"])
        optimiser.load_state_dict(c["optim"])
        start = int(c["step"])
    horizon = max(1, args.horizon or args.steps)

    def learning_rate(i: int) -> float:
        warm = min(1.0, (i + 1) / 200)
        return float(PEAK_LR * warm * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * min(1, i / horizon)))))

    held = HeldOut(args.left_out, CFG, device)
    fixed = np.random.default_rng(99)
    checks = [(d.slug, sample(d, fixed, device, validation=True, size=2)) for d in train for _ in range(8)]
    reference = [score_pca(b) for _, b in checks]
    history: list[dict] = []
    print("parameters", sum(p.numel() for p in model.parameters()), f"ready {time.time() - t0:.0f}s", flush=True)

    def evaluate(step: int) -> None:
        with torch.no_grad():
            scores = [score_model(ema, b) for _, b in checks]
        gains: dict[str, list[float]] = {}
        for (slug, _), ref, (loss, _) in zip(checks, reference, scores, strict=True):
            gains.setdefault(slug, []).append(float((ref - loss).mean()) * LOSS_TO_MAG)
        mean = {k: round(float(np.mean(v)), 4) for k, v in gains.items()}
        record = dict(
            step=step,
            gain_mag=mean,
            mean=round(float(np.mean(list(mean.values()))), 4),
            flux_kept=round(float(torch.cat([k for _, k in scores]).mean()), 4),
            held=held.measure(ema),
            s=round(time.time() - t0),
        )
        history.append(record)
        print(record, flush=True)
        state = dict(
            model=ema.state_dict(), raw=model.state_dict(), optim=optimiser.state_dict(), step=step, parts=args.parts,
            left_out=args.left_out, train=slugs, opt=vars(args), config=dataclasses.asdict(CFG),
        )  # fmt: skip
        torch.save(state, out / f"world_{args.tag}_{args.left_out}.pt")
        log = dict(left_out=args.left_out, opt=vars(args), history=history)
        (out / f"train_{args.tag}_{args.left_out}.json").write_text(json.dumps(log, indent=1))

    rng = np.random.default_rng(args.seed + 1000 * start)
    for step in range(start, args.steps + 1):
        if (step - start) % args.every == 0 or step == args.steps:
            evaluate(step)
        if step == args.steps:
            break
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(step)
        d = train[int(rng.integers(len(train)))]
        loss = score_model(model, sample(d, rng, device))[0].mean()
        if args.jepa > 0:
            i = torch.randint(0, 32, (16, 2), device=device)
            with torch.autocast(device, dtype=torch.bfloat16):
                loss = loss + args.jepa * model.dream_loss(d.clean["tok"][i[:, 0], i[:, 1]])
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)):
            print("skipped a non-finite step", step, flush=True)
            continue
        optimiser.step()
        keep = min(0.998, (step + 1) / (step + 10))
        with torch.no_grad():
            for a, b in zip(ema.parameters(), model.parameters(), strict=True):
                a.lerp_(b, 1 - keep)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
