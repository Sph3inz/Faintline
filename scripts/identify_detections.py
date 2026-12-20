"""Match the detections of a blind search with known distant objects.

    python scripts/identify_detections.py wk1 tess-s018-c1-4 tess-s013-c1-4

Reads run_<tag>_<slug>.json, prints matches, misses and the chance of a random match, writes identify_<tag>.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json

import numpy as np

from faintline.catalogue import known_objects
from faintline.config import load_paths
from faintline.data import load_wcs
from faintline.physics import TESS_ZP

SHOW = 6.5  # a find
KEEP = 6.0  # weaker ones are written to the file only


def chance_of_random_match(known, detections, n: int = 3000) -> float:
    """Share of random positions that match a known object, using the motions of the real detections."""
    if not detections:
        return 0.0
    rng = np.random.default_rng(0)
    motions = [detections[i % len(detections)] for i in range(n)]
    return float(np.mean([any(k.fits(*rng.uniform(0, 2048, 2), c["vx"], c["vy"]) for k in known) for c in motions]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tag")
    p.add_argument("slugs", nargs="+")
    args = p.parse_args()
    folder, out = load_paths().work_root, {}
    for slug in args.slugs:
        sky2pix, pix2sky, bjd = load_wcs(slug)
        known = known_objects(sky2pix, pix2sky, bjd)
        run = json.loads((folder / f"run_{args.tag}_{slug}.json").read_text())
        detections = [c for c in run["forward"] if c["z"] >= KEEP]
        print(f"== {slug}: {sum(k.mag < 21.5 for k in known)} known objects brighter than 21.5, {len(known)} than 24")
        rows, seen = [], set()
        for c in detections:
            ra, dec = (float(v) for v in pix2sky(c["x"], c["y"]))
            names = [k.name for k in known if k.fits(c["x"], c["y"], c["vx"], c["vy"])]
            seen.update(names)
            rows.append({**c, "ra": ra, "dec": dec, "known": names})
            if c["z"] >= SHOW or names:
                mag = TESS_ZP - 2.5 * np.log10(max(c["flux"], 1e-3))
                place = f"x {c['x']} y {c['y']}, motion {c['vx']:.3f} {c['vy']:.3f}, RA {ra:.4f} Dec {dec:.4f}"
                print(f"  z {c['z']:.2f}  T {mag:.2f}  {place}  -> {', '.join(names) or 'NO MATCH'}")
        for k in known:
            if k.mag < 21.8 and k.name not in seen:
                print(f"  missed {k.name}, V {k.mag:.2f}, x {k.x:.0f} y {k.y:.0f}, motion {k.vx:.2f} {k.vy:.2f}")
        chance = chance_of_random_match(known, detections)
        print(f"  chance of a random match per detection {chance:.4f}")
        out[slug] = dict(rows=rows, chance=chance, known=[dataclasses.asdict(k) for k in known])
    (folder / f"identify_{args.tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
