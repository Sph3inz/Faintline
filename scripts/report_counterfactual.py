"""Depth, flux and real-object numbers for every arm, pooled over the CCDs given.

    python scripts/report_counterfactual.py runs/v2 tess-s005-c1-3 tess-s006-c1-4 ... --out runs/v2/report_sealed.json

Depth is compared at equal false alarms: each arm searches at the z where its own mirrored search leaves about 10
candidates per CCD. Intervals are 95% bootstraps over simulated objects (same objects for every arm).
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from faintline.metrics import depth50

ALARMS = 10
DRAWS = 200
REFERENCE = "pca"


def threshold(runs, arm: str) -> float:
    z = sorted((c["score"] for r in runs for c in r["arms"][arm]["mirrored"] if c["keep"]), reverse=True)
    return z[min(len(z) - 1, ALARMS * len(runs))] if z else 6.5


def half_depth(job) -> float | None:
    """V50 of one bootstrap draw: (magnitudes, hits)."""
    return depth50(*job)[0]


def recovered(run, arm: str, cut: float) -> set[str]:
    """Catalogued objects the blind forward search finds: a kept candidate at the right place and motion."""
    out = set()
    for k in run["known"]:
        for c in run["arms"][arm]["forward"]:
            near = (
                np.hypot(c["x"] - k["x"], c["y"] - k["y"]) < 8 and np.hypot(c["vx"] - k["vx"], c["vy"] - k["vy"]) < 0.06
            )
            if near and c["keep"] and c["score"] > cut:
                out.add(f"{run['slug']}:{k['name']}")
                break
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("slugs", nargs="+")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    runs = [json.loads((args.folder / f"eval_{s}.json").read_text()) for s in args.slugs]
    names = [a for a in runs[0]["arms"] if all(a in r["arms"] for r in runs)]
    mag = np.concatenate([r["injections"]["mag"] for r in runs])
    cut = {a: threshold(runs, a) for a in names}
    hit = {a: np.concatenate([r["arms"][a]["score"] for r in runs]) > cut[a] for a in names}
    plain = {a: np.concatenate([r["arms"][a]["z"] for r in runs]) >= 6.5 for a in names}
    track = {a: np.concatenate([r["arms"][a]["z_track"] for r in runs]) for a in names}

    rng = np.random.default_rng(1)
    draws = [rng.integers(0, len(mag), len(mag)) for _ in range(DRAWS)]
    with ProcessPoolExecutor() as pool:  # thousands of logistic fits
        boot = {a: list(pool.map(half_depth, [(mag[i], hit[a][i]) for i in draws], chunksize=8)) for a in names}

    def interval(a, b):
        d = [u - v for u, v in zip(boot[a], boot[b], strict=True) if u and v]
        return np.percentile(d, [2.5, 97.5]).round(3).tolist() if d else None

    real = {a: np.array([np.nan if s is None else s for r in runs for s in r["arms"][a]["known"]]) for a in names}
    out = dict(slugs=args.slugs, objects=len(mag), arms={})
    bright = (mag > 19) & (mag < 20.5)
    for a in names:
        v50 = depth50(mag, hit[a])[0]
        base = depth50(mag, hit[REFERENCE])[0]
        both = np.isfinite(real[a]) & np.isfinite(real[REFERENCE]) & (real[REFERENCE] > 3)
        row = dict(
            score_at_equal_false_alarms=cut[a],
            V50=v50,
            V50_at_z6p5=depth50(mag, plain[a])[0],
            V50_known_track_5sigma=depth50(mag, track[a] >= 5)[0],
            gain_vs_pca=round(v50 - base, 3) if v50 and base else None,
            gain_ci95=interval(a, REFERENCE),
            false_alarms_at_z6p5=int(sum(c["keep"] and c["z"] >= 6.5 for r in runs for c in r["arms"][a]["mirrored"])),
            recall=round(float(hit[a].mean()), 3),
            # strength on the true track relative to PCA, for objects both can see well
            strength_ratio=round(float(np.median(track[a][bright] / np.clip(track[REFERENCE][bright], 1, None))), 3),
            real_objects=int(both.sum()),
            real_snr_ratio=round(float(np.median(real[a][both] / real[REFERENCE][both])), 3) if both.any() else None,
            real_above_6p5=int(np.nansum(real[a] >= 6.5)),
        )
        found = set().union(*(recovered(r, a, cut[a]) for r in runs))
        row["real_recovered_blind"] = len(found)
        row["real_recovered_names"] = sorted(found)
        out["arms"][a] = row
    pairs = [("world-seed0", "cpm"), ("world-seed0", "cpm+ring"), ("world-seed1", "cpm")]
    pairs += [("world+verifier", "world-seed0"), ("pca+verifier", "pca"), ("world+verifier", "pca+verifier")]
    pairs += [("released-world", "pca"), ("cpm", "pca")]
    pairs += [("world-refined", b) for b in ("released-world", "pca", "world-seed0")]
    # a fused arm against each neural arm it is built from, and against PCA
    pairs += [(f, b) for f in names if f.startswith("fuse") for b in ("released-world", "world-seed0", "pca")]
    out["paired_ci95"] = {f"{a} minus {b}": interval(a, b) for a, b in pairs if a in names and b in names}
    print(f"{len(args.slugs)} CCDs, {len(mag)} simulated objects")
    for a, r in out["arms"].items():
        print(
            f"{a:20s}",
            {
                k: r[k]
                for k in (
                    "V50",
                    "gain_vs_pca",
                    "gain_ci95",
                    "strength_ratio",
                    "real_snr_ratio",
                    "real_recovered_blind",
                    "false_alarms_at_z6p5",
                )
            },
        )
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
