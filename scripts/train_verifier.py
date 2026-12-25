# ruff: noqa: B023  (closures are called inside the loop iteration that defines them)
"""Train the track verifiers on the training CCDs: one for the PCA input, one for the world-model input.

    python scripts/train_verifier.py --checkpoint runs/v2/counterfactual_seed0.pt

Negatives are what each search finds on mirrored tracks (and on forward tracks away from catalogued objects).
Positives are simulated objects added to the same per-frame maps, on forward and mirrored templates alike.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from faintline import search as S
from faintline.config import load_paths
from faintline.counterfactual import CounterfactualNet, Seen, predict
from faintline.counterfactual.objects import positions
from faintline.counterfactual.pipeline import _numden
from faintline.counterfactual.verifier import WIDE, Verifier, extract, features, peaks
from faintline.data import find_ccd, load_ccd
from faintline.search import PAD, track_offsets

TRAIN = ("tess-s019-c1-3", "tess-s007-c1-4", "tess-s004-c1-4", "tess-s008-c1-4", "tess-s017-c1-4", "tess-s021-c1-4")
CFG = S.Config(n_pca=10, med_max=2000.0, mad_max=40.0, mad_floor=0.06)
MIRROR = np.array([-1, 1, -1, 1])
FLOOR = 4.5
TEMPLATE_SEED = 31
NEGATIVES, POSITIVES = 7000, 7000  # per CCD and arm, at most


def negatives(num, den, static, t, templates, known_xy, rng, device):
    """Cutouts of what the search finds where there should be nothing."""
    cands = []
    for tpl, forward in ((templates * MIRROR, False), (templates, True)):
        z, arg, _, scale = S.search(num, den, t, tpl, CFG)
        found = peaks(num, den, t, tpl, z, arg, scale, FLOOR, CFG.chi2_max)
        found = [c for c in found if c["keep"]]
        if forward and len(known_xy):
            found = [c for c in found if np.hypot(*(known_xy - (c["x"], c["y"])).T).min() > 12]
        cands += found
    if len(cands) > NEGATIVES:
        cands = [cands[i] for i in rng.choice(len(cands), NEGATIVES, replace=False)]
    x = np.array([c["x"] for c in cands], float)
    y = np.array([c["y"] for c in cands], float)
    tracks = np.array([[c["vx"], c["vy"], c["ax"], c["ay"]] for c in cands])
    out = []
    for i in range(0, len(x), 2048):
        j = slice(i, i + 2048)
        n, d, sky = extract(num, den, static, t, x[j], y[j], tracks[j])
        sc = scale[torch.as_tensor(y[j], device=device).long(), torch.as_tensor(x[j], device=device).long()]
        maps, scalars = features(n, d, sky, sc)
        out.append((maps.half(), scalars))
    return (*(torch.cat(a) for a in zip(*out, strict=True)), scale)


def positives(num, den, static, t, templates, fresh, scale, rng, device, count=POSITIVES):
    """Simulated objects on empty places, searched with the nearest templates as the real search would."""
    grid = np.linspace(t.min(), t.max(), 15)
    both = np.concatenate([templates, templates * MIRROR])
    orbit = np.concatenate([fresh, fresh * MIRROR])
    flat = lambda tr: np.concatenate(track_offsets(tr, grid), 1)  # noqa: E731
    have = torch.tensor(flat(both), dtype=torch.float32, device=device)
    out = []
    for first in range(0, count, 2048):
        n = min(2048, count - first)
        x0, y0 = rng.uniform(12, 2035, (2, n))
        true = orbit[rng.integers(0, len(orbit), n)]
        near = torch.cdist(torch.tensor(flat(true), dtype=torch.float32, device=device), have).topk(3, largest=False)
        near = near.indices.cpu().numpy()
        xc, yc = np.rint(x0), np.rint(y0)
        sc = scale[torch.as_tensor(yc, device=device).long(), torch.as_tensor(xc, device=device).long()]
        strength = torch.tensor(rng.uniform(3.5, 11.0, n), dtype=torch.float32, device=device)
        sigma = torch.tensor(rng.uniform(0.65, 0.9, n), dtype=torch.float32, device=device)
        dx, dy = track_offsets(true, t)
        best = None
        for k in range(3):
            tpl = both[near[:, k]]
            tx, ty = track_offsets(tpl, t)
            off_x = torch.tensor(x0[:, None] + dx - np.rint(xc[:, None] + tx), dtype=torch.float32, device=device)
            off_y = torch.tensor(y0[:, None] + dy - np.rint(yc[:, None] + ty), dtype=torch.float32, device=device)
            cuts = extract(num, den, static, t, xc, yc, tpl, add=(strength, off_x, off_y, sigma, sc))
            total = cuts[0].sum(1) / cuts[1].sum(1).clamp_min(1e-6).sqrt()
            peak = total[:, WIDE - 2 : WIDE + 3, WIDE - 2 : WIDE + 3].amax((1, 2))
            if best is None:
                best, keep = list(cuts), peak
            else:
                better = peak > keep
                keep = torch.where(better, peak, keep)
                best = [torch.where(better[:, None, None, None], c, b) for c, b in zip(cuts, best, strict=True)]
        maps, scalars = features(*best, sc)
        # the same selection a search applies: strong enough and steady over the four quarters
        ok = (scalars[:, 0] >= FLOOR - 0.2) & (scalars[:, 1] < math.log1p(CFG.chi2_max)) & torch.isfinite(sc)
        out.append((maps[ok].half(), scalars[ok]))
    return tuple(torch.cat(a) for a in zip(*out, strict=True))


def auc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    ranks = torch.cat([pos, neg]).argsort().argsort().double() + 1
    n, m = len(pos), len(neg)
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * m))


def run(net, maps, scalars, batch=1024):
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        return torch.cat([net(maps[i : i + batch].float(), scalars[i : i + batch]).float()
                          for i in range(0, len(maps), batch)])  # fmt: skip


def train(data, held, steps: int, seed: int, log) -> Verifier:
    (pm, ps), (nm, ns) = data
    device = pm.device
    torch.manual_seed(seed)
    g = torch.Generator(device).manual_seed(seed)
    net = Verifier().to(device)
    calib = torch.tensor([1.0, 6.0], device=device, requires_grad=True)  # slope and offset of the logit
    opt = torch.optim.AdamW([{"params": net.parameters()}, {"params": [calib], "weight_decay": 0}], 8e-4,
                            weight_decay=0.05, fused=True)  # fmt: skip
    half = 256
    for step in range(steps):
        warm = min(1.0, (step + 1) / 200)
        for group in opt.param_groups:
            group["lr"] = 8e-4 * warm * 0.5 * (1 + math.cos(math.pi * step / steps))
        i = torch.randint(0, len(pm), (half,), device=device, generator=g)
        j = torch.randint(0, len(nm), (half,), device=device, generator=g)
        maps = torch.cat([pm[i], nm[j]]).float()
        for axis in (-1, -2):
            flip = torch.rand(len(maps), device=device, generator=g) < 0.5
            maps[flip] = maps[flip].flip(axis)
        with torch.autocast("cuda", torch.bfloat16):
            s = net(maps, torch.cat([ps[i], ns[j]]))
        label = torch.cat([torch.ones(half), torch.zeros(half)]).to(device)
        loss = F.binary_cross_entropy_with_logits(calib[0] * (s.float() - calib[1]), label)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 500 == 0 or step == steps - 1:
            net.eval()
            (hpm, hps), (hnm, hns) = held
            a, b = run(net, hpm, hps), run(net, hnm, hns)
            log(
                step=step,
                loss=round(loss.item(), 4),
                auc=round(auc(a, b), 4),
                auc_z=round(auc(hps[:, 0], hns[:, 0]), 4),
            )
            net.train()
    return net.eval()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--train", nargs="+", default=list(TRAIN))
    p.add_argument("--steps", type=int, default=4000)
    args = p.parse_args()
    device, t0 = "cuda", time.time()
    out = load_paths().work_root

    def log(**row):
        row = dict(elapsed=round(time.time() - t0), **row)
        print(json.dumps(row), flush=True)
        with (out / "verifier.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    world = CounterfactualNet(width=state["width"]).to(device).eval()
    world.load_state_dict(state["model"])
    world = torch.compile(world)

    data: dict[str, list] = {"pca": [], "world": []}
    for index, slug in enumerate(args.train):
        ccd = load_ccd(slug)
        t = ccd.t
        rng = np.random.default_rng(2000 + index)
        pool = S.orbit_tracks(ccd.sky2pix, ccd.pix2sky, ccd.bjd, t, (2048, 2048), 1500,
                              np.random.default_rng(TEMPLATE_SEED))  # fmt: skip
        templates = S.cover(pool, t)
        fresh = S.orbit_tracks(ccd.sky2pix, ccd.pix2sky, ccd.bjd, t, (2048, 2048), 1500, rng)
        known = json.loads((find_ccd(slug) / "known.json").read_text())
        mid = int(np.argmin(np.abs(t)))
        known_xy = np.array([[q[0][mid], q[1][mid]] for q in
                             (positions(k, ccd.sky2pix, ccd.bjd) for k in known if "ra" in k["horizons"])])  # fmt: skip
        raw = ccd.cube.to(device)
        seen = Seen(raw.clone(), t)
        static = F.pad(seen.med, (PAD,) * 4)
        for arm in ("pca", "world"):
            with torch.no_grad():
                if arm == "pca":
                    num, den = S.prepare(raw.clone(), CFG)[:2]
                else:
                    mean, logvar = predict(world, seen)
                    mean.neg_().add_(seen.w).mul_((seen.inv > 0)[None])
                    logvar.neg_().exp_()
                    num, den = _numden(mean, logvar, seen.inv)
                    del mean, logvar
                nm, ns, scale = negatives(num, den, static, t, templates, known_xy, rng, device)
                pm, ps = positives(num, den, static, t, templates, fresh, scale, rng, device)
            data[arm].append(((pm.cpu(), ps.cpu()), (nm.cpu(), ns.cpu())))
            log(slug=slug, arm=arm, positives=len(pm), negatives=len(nm))
            del num, den
        del raw, seen, static
        torch.cuda.empty_cache()

    for arm, fields in data.items():
        join = lambda items: tuple(torch.cat(a).to(device) for a in zip(*items, strict=True))  # noqa: E731
        fit = (join([f[0] for f in fields[:-1]]), join([f[1] for f in fields[:-1]]))
        held = (join([fields[-1][0]]), join([fields[-1][1]]))
        log(arm=arm, training_positives=len(fit[0][0]), training_negatives=len(fit[1][0]), held_ccd=args.train[-1])
        net = train(fit, held, args.steps, 0, lambda **kw: log(arm=arm, **kw))
        torch.save(dict(model=net.state_dict(), arm=arm, train=args.train), out / f"verifier_{arm}.pt")
        del fit, held
        torch.cuda.empty_cache()
    log(done=True)


if __name__ == "__main__":
    main()
