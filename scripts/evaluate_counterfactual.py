# ruff: noqa: B023  (closures are called inside the loop iteration that defines them)
"""Search CCDs with every arm on the same simulated and catalogued objects.

    python scripts/evaluate_counterfactual.py tess-s018-c1-4 ... --checkpoints net_seed0.pt net_seed1.pt

Per CCD and arm: a forward search, a mirrored search (false alarms), a forward search with simulated objects in the raw
images, and the signal-to-noise of every catalogued distant object along its exact TESS track. One JSON per CCD.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from faintline import search as S
from faintline.config import load_paths
from faintline.counterfactual import CounterfactualNet, Seen, predict
from faintline.counterfactual.demo import Demo
from faintline.counterfactual.objects import inject, positions, real_strength
from faintline.counterfactual.pipeline import Refining, _numden, ring_weight
from faintline.counterfactual.verifier import Verifier, peaks, score
from faintline.data import draw_objects, find_ccd, load_ccd
from faintline.metrics import forced

CFG = S.Config(n_pca=10, med_max=2000.0, mad_max=40.0, mad_floor=0.06)
MIRROR = np.array([-1, 1, -1, 1])
FLOOR, VERIFIER_FLOOR = 5.0, 4.5
TEMPLATE_SEED, OBJECT_SEED = 31, 1031


def released_model(slug: str, checkpoints, t, device):
    """The previous release's world model, from the checkpoint that never saw this CCD."""
    from faintline.models.world import apply_world, load_world

    path = checkpoints.get(slug, next(iter(checkpoints.values())))
    net, info = load_world(str(path), device)
    if slug in info["train"]:
        return None

    def run(cube):
        """-> residual, weight, inverse sigma"""
        return apply_world(net, cube, t, CFG)

    return run


def difference_maps(raw: torch.Tensor):
    """KBMOD-style front end: subtract each pixel's median over the sector (a static template), matched filter."""
    x = S.subtract_sky(raw)
    inv = torch.zeros(x.shape[1:], device=x.device)
    for r in range(0, x.shape[1], 128):
        block = x[:, r : r + 128]
        med = block.median(0).values
        block = block - med
        mad = 1.4826 * block.abs().median(0).values
        ok = (med < CFG.med_max) & (mad < CFG.mad_max) & (mad > 0.05)
        iv = torch.where(ok, 1 / mad.clamp_min(CFG.mad_floor), torch.zeros_like(mad))
        w = block * iv
        x[:, r : r + 128] = torch.where(w.abs() > 5, torch.zeros_like(w), w)
        inv[r : r + 128] = iv
    return S.matched_frames(x, inv, None)


def sigma_g_likelihood(num, den, t, cands) -> list[float]:
    """KBMOD's filter: drop frames whose likelihood is over 2 sigma_G from the median of the path, then restack."""
    if not cands:
        return []
    tracks = np.array([[c["vx"], c["vy"], c["ax"], c["ay"]] for c in cands])
    dx, dy = S.track_offsets(tracks, t)
    last = num.shape[-1] - 1
    ix = np.clip(np.rint(dx) + np.array([c["x"] for c in cands])[:, None] + S.PAD, 0, last)
    iy = np.clip(np.rint(dy) + np.array([c["y"] for c in cands])[:, None] + S.PAD, 0, last)
    ix, iy = (torch.from_numpy(v.astype(np.int64)).to(num.device) for v in (ix, iy))
    k = torch.arange(num.shape[0], device=num.device)[None]
    psi, phi = num[k, iy, ix], den[k, iy, ix]
    each = torch.where(phi > 0, psi / phi.clamp_min(1e-9).sqrt(), torch.full_like(psi, float("nan")))
    q = torch.nanquantile(each, torch.tensor([0.25, 0.5, 0.75], device=num.device), dim=1)
    keep = (each - q[1][:, None]).abs() <= 2 * 0.7413 * (q[2] - q[0])[:, None]
    total = (psi * keep).sum(1) / (phi * keep).sum(1).clamp_min(1e-9).sqrt()
    return total.cpu().tolist()


def arms(raw: torch.Tensor, t, nets, released, ablate: bool, refiners=(), only=()):
    """Yield (name, num, den) for every arm, computing shared steps once. raw is left unchanged."""
    if only:
        for name in only:
            if name == "kbmod-style":
                yield (name, *difference_maps(raw.clone()))
            elif name == "released-world":
                residual, weight, inverse = released(raw.clone())
                maps = S.matched_frames(residual, inverse, weight)
                del residual, weight
                yield (name, *maps)
            elif name == "pca":
                yield (name, *S.prepare(raw.clone(), CFG)[:2])
            else:
                raise SystemExit(f"--only knows kbmod-style, released-world and pca, not {name}")
        return
    yield ("kbmod-style", *difference_maps(raw.clone()))
    yield ("pca", *S.prepare(raw.clone(), CFG)[:2])
    yield ("whiten-only", *S.prepare(raw.clone(), S.Config(n_pca=0, med_max=2000.0, mad_max=40.0, mad_floor=0.06))[:2])
    if released is not None:
        residual, weight, inverse = released(raw.clone())
        maps = S.matched_frames(residual, inverse, weight)
        del residual, weight
        yield ("released-world", *maps)
        del maps
        for i, net in enumerate(refiners):
            seen = Refining(raw.clone(), t, released)
            mean, logvar = predict(net, seen)
            residual = (seen.w - mean) * (seen.inv > 0)[None]
            weight = (torch.exp(-logvar.float()) * seen.base.float()).half()
            del mean, logvar
            maps = _numden(residual, weight, seen.inv)
            del residual, weight, seen
            yield ("world-refined" + (f"-{i}" if i else ""), *maps)
            del maps
    seen = Seen(raw.clone(), t)
    weight = S.frame_weights(seen.w.float(), seen.inv, CFG.weight_tile)
    yield ("cpm", *S.matched_frames(seen.w.float(), seen.inv, weight))
    del weight
    yield ("cpm+ring", *_numden(seen.w, ring_weight(seen), seen.inv))
    for i, net in enumerate(nets):
        mean, logvar = predict(net, seen)
        residual = (seen.w - mean) * (seen.inv > 0)[None]
        weight = torch.exp(-logvar.float()).half()
        yield (f"world-seed{i}", *_numden(residual, weight, seen.inv))
        if i == 0 and ablate:
            yield ("world-mean-only", *_numden(residual, None, seen.inv))
            yield ("world-variance-only", *_numden(seen.w, weight, seen.inv))


def fused(arms_, groups: dict[str, list[str]]):
    """Yield every arm, then each group as one arm: the sum of its members' maps, each scaled to the same weight."""
    need, keep = {m for members in groups.values() for m in members}, {}
    for name, num, den in arms_:
        if name in need:
            some = den[::8, ::7, ::7].float()
            scale = some[some > 0].median()
            keep[name] = num / scale, den / scale
        yield name, num, den
    for label, members in groups.items():
        if all(m in keep for m in members):
            yield label, sum(keep[m][0] for m in members), sum(keep[m][1] for m in members)


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("slugs", nargs="+")
    p.add_argument("--checkpoints", nargs="*", default=[])
    p.add_argument("--verifiers", nargs="*", default=[])
    p.add_argument("--released", nargs="*", default=[], metavar="SLUG=PATH", help="previous world model checkpoints")
    p.add_argument("--objects", type=int, default=1000)
    p.add_argument("--no-ablate", action="store_true")
    p.add_argument("--only", nargs="*", default=[], help="run just these arms: kbmod-style, released-world, pca")
    p.add_argument("--fuse", nargs="*", default=[], metavar="NAME=ARM,ARM", help="arms that add other arms' evidence")
    p.add_argument("--headline", default="world-seed0", help="the arm the explorer shows as the neural search")
    p.add_argument("--demo", type=int, default=0, help="keep explorer evidence for this many simulated objects")
    args = p.parse_args()
    device, t0 = "cuda", time.time()
    out = load_paths().work_root
    out.mkdir(parents=True, exist_ok=True)
    previous = dict(item.split("=", 1) for item in args.released)
    groups = {k: v.split(",") for k, v in (item.split("=", 1) for item in args.fuse)}

    def log(*a):
        print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)

    nets, refiners = [], []
    for path in args.checkpoints:
        state = torch.load(path, map_location=device, weights_only=True)
        overlap = set(state["train"]) & set(args.slugs)
        if overlap:
            raise SystemExit(f"{path} trained on {sorted(overlap)}")
        net = CounterfactualNet(width=state["width"]).to(device).eval()
        net.load_state_dict(state["model"])
        (refiners if state.get("refine") else nets).append(torch.compile(net))

    # a verifier reads one arm's maps and becomes an arm of its own
    verifiers = {}
    for path in args.verifiers:
        state = torch.load(path, map_location=device, weights_only=True)
        if set(state["train"]) & set(args.slugs):
            raise SystemExit(f"{path} trained on one of these CCDs")
        net = Verifier().to(device).eval()
        net.load_state_dict(state["model"])
        verifiers["pca" if state["arm"] == "pca" else "world-seed0"] = (f"{state['arm']}+verifier", net)

    for slug in args.slugs:
        ccd = load_ccd(slug)
        t = ccd.t
        shape = (2048, 2048)
        pool = S.orbit_tracks(ccd.sky2pix, ccd.pix2sky, ccd.bjd, t, shape, 1500, np.random.default_rng(TEMPLATE_SEED))
        templates = S.cover(pool, t)
        rng = np.random.default_rng(OBJECT_SEED)
        # simulated orbits are drawn separately from the ones the templates were built from
        fresh, fresh_au = S.orbit_tracks(ccd.sky2pix, ccd.pix2sky, ccd.bjd, t, shape, 1500, rng, return_dist=True)
        x0, y0, mag, tracks = draw_objects(rng, args.objects, fresh, hi=23.0)
        au = np.array([fresh_au[np.flatnonzero((fresh == tr).all(1))[0]] for tr in tracks])
        sigma = rng.uniform(0.65, 0.9, args.objects)
        null = rng.uniform(20, 2028, (2, 40000)), pool[rng.integers(0, len(pool), 40000)]

        known = []
        path = find_ccd(slug) / "known.json"
        if path.exists():
            known = [k for k in json.loads(path.read_text()) if "ra" in k["horizons"]]
        paths = [positions(k, ccd.sky2pix, ccd.bjd) for k in known]
        kx = np.array([q[0] for q in paths]).reshape(len(known), len(t))
        ky = np.array([q[1] for q in paths]).reshape(len(known), len(t))
        log(slug, "frames", len(t), "templates", len(templates), "catalogued objects", len(known))

        raw = ccd.cube.to(device)
        released = released_model(slug, previous, t, device) if previous else None
        result = dict(
            slug=slug,
            frames=len(t),
            templates=len(templates),
            injections=dict(mag=mag.tolist(), sigma=sigma.tolist(), x=x0.tolist(), y=y0.tolist()),
            known=[
                dict(
                    name=k["name"],
                    v=k["v"],
                    au=k["au"],
                    x=float(np.interp(0, t, x)),
                    y=float(np.interp(0, t, y)),
                    vx=float(np.polyfit(t, x, 1)[0]),
                    vy=float(np.polyfit(t, y, 1)[0]),
                )
                for k, x, y in zip(known, kx, ky, strict=True)
            ],
            arms={},
        )

        static = torch.nn.functional.pad(Seen(raw.clone(), t).med, (S.PAD,) * 4)

        demo = Demo(ccd, result["known"], x0, y0, mag, tracks, au, args.demo) if args.demo else None
        shown = {"pca": "pca", args.headline: "model"}
        noise, cut = {}, {}

        def evidence(name, num, den, label, found, objects):
            """Explorer cutouts: 'model' is the headline neural search, 'pca' the released PCA search."""
            if label != name:
                return
            for obj in objects:
                if obj["kind"] == "simulated":
                    cand = S.match(found, t, obj["x"], obj["y"], obj["track"])
                else:
                    near = [
                        c
                        for c in found
                        if c["keep"]
                        and np.hypot(c["x"] - obj["x"], c["y"] - obj["y"]) < 8
                        and np.hypot(c["vx"] - obj["track"][0], c["vy"] - obj["track"][1]) < 0.06
                    ]
                    cand = near[0] if near else None
                hit = cand is not None and cand["score"] > cut[label]
                demo.take(shown[name], obj, num, den, noise[name], cand, hit)

        def scan(num, den, tpl, floor=FLOOR):
            z, best, coverage, scale = S.search(num, den, t, tpl, CFG)
            return peaks(num, den, t, tpl, z, best, scale, floor, CFG.chi2_max), coverage, scale

        def searches(name, num, den, tpl):
            """This arm's candidates, and the verifier's re-scoring of them when the arm has one."""
            floor = VERIFIER_FLOOR if name in verifiers else FLOOR
            found, coverage, scale = scan(num, den, tpl, floor)
            noise[name] = scale
            for c in found:
                c["score"] = c["z"]
            if name == "kbmod-style":
                for c, value in zip(found, sigma_g_likelihood(num, den, t, found), strict=True):
                    c["score"] = float(value)
                found = sorted(found, key=lambda c: -c["score"])
            yield name, [c for c in found if c["z"] >= FLOOR], coverage
            if name in verifiers:
                label, net = verifiers[name]
                kept = [dict(c) for c in found if c["keep"]]
                for c, value in zip(kept, score(net, num, den, static, t, kept, scale), strict=True):
                    c["score"] = value
                yield label, sorted(kept, key=lambda c: -c["score"]), coverage

        for name, num, den in fused(arms(raw, t, nets, released, not args.no_ablate, refiners, args.only), groups):
            strength = real_strength(num, den, kx, ky) if known else np.zeros(0)
            mirrored = {a: found for a, found, _ in searches(name, num, den, templates * MIRROR)}
            for arm in mirrored:
                top = sorted((c["score"] for c in mirrored[arm] if c["keep"]), reverse=True)
                cut[arm] = top[min(len(top) - 1, 10)] if top else 6.5
            for arm, real, coverage in searches(name, num, den, templates):
                if demo and name in shown:
                    evidence(name, num, den, arm, real, demo.real)
                result["arms"][arm] = dict(
                    coverage=coverage,
                    forward=real[:400],
                    mirrored=[dict(score=round(c["score"], 3), z=c["z"], keep=c["keep"]) for c in mirrored[arm][:800]],
                    known=[None if not np.isfinite(v) else round(float(v), 2) for v in strength],
                )
            del num, den
            log(slug, name, "searched", "coverage", round(coverage, 3))

        inject(raw, t, x0, y0, mag, tracks, sigma)
        for name, num, den in fused(arms(raw, t, nets, released, not args.no_ablate, refiners, args.only), groups):
            for arm, found, _ in searches(name, num, den, templates):
                if demo and name in shown:
                    evidence(name, num, den, arm, found, demo.sim)
                matches = [S.match(found, t, x0[i], y0[i], tracks[i]) for i in range(len(mag))]
                result["arms"][arm]["z"] = [m["z"] if m else 0.0 for m in matches]
                result["arms"][arm]["score"] = [round(m["score"], 3) if m else -99.0 for m in matches]
            (nx, ny), ntr = null
            s0, d0 = forced(num, den, t, nx, ny, ntr)
            s, d = forced(num, den, t, x0, y0, tracks)
            floor = CFG.min_depth * np.median(d0[d0 > 0])
            s0 = s0[d0 > floor]
            mid = np.median(s0)
            at_track = np.where(d > floor, (s - mid) / (1.4826 * np.median(abs(s0 - mid))), -9)
            for arm in (name, verifiers.get(name, (None,))[0]):
                if arm:
                    result["arms"][arm]["z_track"] = np.round(at_track, 2).tolist()
                    hits = int((np.array(result["arms"][arm]["z"]) >= 6.5).sum())
                    log(slug, arm, "simulated: found at z>=6.5", hits, "of", len(mag))
            del num, den
        del raw
        torch.cuda.empty_cache()
        (out / f"eval_{slug}.json").write_text(json.dumps(result))
        if demo:
            demo.save(out / "demo", slug.removeprefix("tess-"))
        log(slug, "DONE")


if __name__ == "__main__":
    main()
