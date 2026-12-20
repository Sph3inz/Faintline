"""Compare two blind searches that used the same simulated objects.

    python scripts/compare_arms.py wk1 wbase tess-s013-c1-4 tess-s018-c1-4

Two fair comparisons: both arms at z >= 6.5, and both at the same number of false alarms (about 10 per CCD, each arm at
the z where its own mirrored search leaves that many). Intervals are 95% bootstraps over objects.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from faintline.config import load_paths
from faintline.metrics import depth50

ALARMS_PER_CCD = 10
DRAWS = 120


def compare(new: list[dict], old: list[dict], thresholds: tuple[float, float], key: str, rng) -> dict:
    """V50 of both arms and the paired difference, pooled over the runs given."""
    for a, b in zip(new, old, strict=True):
        if a["injections"]["mag"] != b["injections"]["mag"]:
            raise ValueError(f"{a['slug']}: the two arms did not search for the same objects")
    mag = np.concatenate([r["injections"]["mag"] for r in new])
    hits = [
        np.concatenate([r["injections"][key] for r in runs]) >= z
        for runs, z in zip((new, old), thresholds, strict=True)
    ]
    boot = []
    for _ in range(DRAWS):
        i = rng.integers(0, len(mag), len(mag))
        u, v = (depth50(mag[i], h[i])[0] for h in hits)
        if u and v:
            boot.append(u - v)
    u, v = (depth50(mag, h)[0] for h in hits)
    return dict(
        new=u,
        old=v,
        gain=round(u - v, 3) if u and v else None,
        ci=np.percentile(boot, [2.5, 97.5]).round(3).tolist() if boot else None,
        recall=[round(float(h.mean()), 3) for h in hits],
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("new", help="tag of the run to judge")
    p.add_argument("old", help="tag of the reference run")
    p.add_argument("slugs", nargs="+")
    p.add_argument("--folder", type=Path, default=load_paths().work_root)
    args = p.parse_args()
    rng = np.random.default_rng(1)
    runs = {
        tag: {s: json.loads((args.folder / f"run_{tag}_{s}.json").read_text()) for s in args.slugs}
        for tag in (args.new, args.old)
    }

    def equal_alarms(tag: str) -> float:
        z = sorted((c["z"] for r in runs[tag].values() for c in r["mirrored"] if c["keep"]), reverse=True)
        return z[min(len(z) - 1, ALARMS_PER_CCD * len(args.slugs))]

    matched = (equal_alarms(args.new), equal_alarms(args.old))
    print(f"z for equal false alarms: {args.new} {matched[0]}, {args.old} {matched[1]}")
    groups = {s: [s] for s in args.slugs} | ({"ALL": args.slugs} if len(args.slugs) > 1 else {})
    out = {}
    for name, slugs in groups.items():
        new, old = ([runs[tag][s] for s in slugs] for tag in (args.new, args.old))
        alarms = [sum(r["table"]["6.5"]["false_alarms"] for r in arm) for arm in (new, old)]
        out[name] = dict(
            blind_6p5=compare(new, old, (6.5, 6.5), "z", rng),
            blind_matched=compare(new, old, matched, "z", rng),
            known_track_5=compare(new, old, (5, 5), "z_known_track", rng),
            false_alarms_6p5=alarms,
        )
        print(f"== {name}: false alarms at z >= 6.5: {alarms[0]} and {alarms[1]}")
        for k, v in out[name].items():
            if isinstance(v, dict):
                print("  ", k, v)
    result = json.dumps(dict(thresholds=matched, results=out), indent=1)
    (args.folder / f"compare_{args.new}_{args.old}.json").write_text(result)


if __name__ == "__main__":
    main()
