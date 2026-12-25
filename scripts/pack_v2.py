"""Turn the sealed-field evaluation into what the explorer loads.

    python scripts/pack_v2.py runs/v2                 # full set: writes web/public/data/
    python scripts/pack_v2.py runs/v2 --sample 25     # repository copy: real objects and 25 simulated per field

Needs eval_<slug>.json, demo/{rows,slices,sky}_* and report_sealed.json in the folder.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

PUBLIC = Path(__file__).resolve().parents[1] / "web" / "public"
ROW = 2 * 20 * 41 * 41  # bytes of evidence per object: neural search, then PCA
PLAIN = "pca"
LABELS = {
    "released-world": "World model",
    "pca": "PCA search",
    "cpm": "Causal pixel model",
    "world-seed0": "Blind-spot denoiser",
    "whiten-only": "Running-template difference",
    "kbmod-style": "KBMOD-style",
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--sample", type=int, metavar="N", help="write web/public/sample with N simulated objects per field")
    p.add_argument("--headline", default="released-world", help="the arm the explorer shows as the neural search")
    args = p.parse_args()
    report = json.loads((args.folder / "report_sealed.json").read_text())
    runs = {s.removeprefix("tess-"): json.loads((args.folder / f"eval_{s}.json").read_text()) for s in report["slugs"]}
    cut = {a: report["arms"][a]["score_at_equal_false_alarms"] for a in (args.headline, PLAIN)}
    # real objects count as found exactly when the report counts them, so the page and the tables agree
    recovered = [set(report["arms"][a]["real_recovered_names"]) for a in (args.headline, PLAIN)]
    target = PUBLIC / ("sample" if args.sample else "data")
    target.mkdir(parents=True, exist_ok=True)

    fields, found, total = [], [], 0
    for key, run in runs.items():
        field = json.loads((args.folder / "demo" / f"rows_{key}.json").read_text())
        rows = field.pop("rows")
        total += len(rows)
        hits = [[int(s > cut[a]) for s in run["arms"][a]["score"]] for a in (args.headline, PLAIN)]
        field["tested"] = [[round(m, 2), w, q] for m, w, q in zip(run["injections"]["mag"], *hits, strict=True)]
        for r in rows:
            if r["kind"] == "real":
                r["found"], r["pca"] = (f"tess-{key}:{r['name']}" in names for names in recovered)
        keep = rows
        if args.sample:
            simulated = [r for r in rows if r["kind"] == "simulated"]
            keep = [r for r in rows if r["kind"] == "real"] + simulated[: args.sample]
        raw = (args.folder / "demo" / f"slices_{key}.bin").read_bytes()
        if len(raw) != ROW * len(rows):
            raise ValueError(f"{key}: {len(raw)} bytes of slices for {len(rows)} rows")
        (target / f"slices_{key}.bin").write_bytes(
            b"".join(raw[ROW * r["index"] : ROW * (r["index"] + 1)] for r in keep)
        )
        shutil.copyfile(args.folder / "demo" / f"sky_{key}.jpg", target / f"sky_{key}.jpg")
        fields.append(field)
        found += [{**r, "index": i} for i, r in enumerate(keep)]

    arms = [
        dict(label=label, V50=report["arms"][a]["V50"], gain=report["arms"][a]["gain_vs_pca"],
             ci=report["arms"][a]["gain_ci95"], real=report["arms"][a]["real_recovered_blind"])
        for a, label in LABELS.items()
        if a in report["arms"]
    ]  # fmt: skip
    summary = dict(fields=len(runs), objects=report["objects"], arms=arms,
                   catalogued=sum(len(r["known"]) for r in runs.values()))  # fmt: skip
    content = dict(fields=fields, found=found, report=summary)
    if args.sample:
        content["sampleOf"] = total
    (target / "demo.json").write_text(json.dumps(content, separators=(",", ":")))
    missed = sum(not r["found"] for r in found)
    print(f"{target}: {len(found)} objects, {missed} missed by the neural search")


if __name__ == "__main__":
    main()
