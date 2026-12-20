"""Turn the files of gather_demo.py into what the Faintline page loads.

    python scripts/pack_demo.py               # full set: writes web/public/data/demo.json
    python scripts/pack_demo.py --sample 240  # small copy for the repository: writes web/public/sample/

Expects rows_*.json, slices_*.bin and sky_*.jpg in web/public/data. Every slice file is checked against its rows first,
so the page never shows evidence that belongs to another object.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

PUBLIC = Path(__file__).resolve().parents[1] / "web" / "public"
SLICES, SIDE = 20, 41
MAP = SLICES * SIDE * SIDE  # bytes per method
ROW = 2 * MAP  # world model, then PCA
FIND = 6.5


def check(raw: np.ndarray, rows: list[dict]) -> None:
    """The slices of every row must add up to the two strengths the row claims, and the row must be a correct find."""
    if len(raw) != ROW * len(rows):
        raise ValueError(f"{len(raw)} bytes of slices for {len(rows)} rows")
    for i, r in enumerate(rows):
        maps = raw[ROW * i : ROW * (i + 1)].reshape(2, SLICES, SIDE, SIDE)
        total = maps[:, :, SIDE // 2, SIDE // 2].astype(float).sum(1) * r["scale"]
        if not np.allclose(total, (r["z"], r["zp"]), atol=0.3):
            raise ValueError(f"{r['id']}: slices give {total}, the row says {r['z']}, {r['zp']}")
        if r["z"] < FIND or (r["err"] is not None and r["err"] >= 10):
            raise ValueError(f"{r['id']} is not a correct detection")


def load(folder: Path) -> tuple[list[dict], list[dict], dict[str, np.ndarray]]:
    fields, found, slices = [], [], {}
    for path in sorted(folder.glob("rows_*.json")):
        field = json.loads(path.read_text())
        rows = field.pop("rows")
        field.pop("center", None)
        print(f"{field['ccd']}: {len(rows)} detections, {len(field['tested'])} simulated objects tested")
        if not rows:
            continue
        raw = np.memmap(folder / f"slices_{field['ccd']}.bin", "i1", "r")
        check(raw, rows)
        slices[field["ccd"]] = raw
        fields.append(field)
        found += [{"index": i, **r} for i, r in enumerate(rows)]
    return fields, found, slices


def choose(found: list[dict], n: int) -> list[dict]:
    """All real objects, and simulated ones spread evenly over brightness within each field and each outcome."""
    keep = [r for r in found if r["kind"] == "real"]
    groups: dict[tuple, list[dict]] = {}
    for r in found:
        if r["kind"] != "real":
            groups.setdefault((r["ccd"], r["pca"]), []).append(r)
    for rows in groups.values():
        rows.sort(key=lambda r: r["mag"])
        share = min(len(rows), round(n / len(groups)))
        keep += [rows[i] for i in np.linspace(0, len(rows) - 1, share).round().astype(int)]
    return sorted(keep, key=lambda r: (r["ccd"], r["index"]))


def write(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, separators=(",", ":")))
    found = content["found"]
    print(f"{path}: {len(found)} detections, {sum(not r['pca'] for r in found)} of them missed by PCA")


def write_sample(source: Path, target: Path, fields, found, slices, n: int) -> None:
    target.mkdir(parents=True, exist_ok=True)
    chosen, rows = choose(found, n), []
    for field in fields:
        key = field["ccd"]
        mine = [r for r in chosen if r["ccd"] == key]
        data = b"".join(slices[key][ROW * r["index"] : ROW * (r["index"] + 1)].tobytes() for r in mine)
        check(np.frombuffer(data, "i1"), mine)
        (target / f"slices_{key}.bin").write_bytes(data)
        shutil.copyfile(source / f"sky_{key}.jpg", target / f"sky_{key}.jpg")
        rows += [{**r, "index": i} for i, r in enumerate(mine)]
    write(target / "demo.json", dict(fields=fields, found=rows, sampleOf=len(found)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--sample", type=int, metavar="N", help="write about N simulated objects to web/public/sample instead"
    )
    args = p.parse_args()
    source = PUBLIC / "data"
    fields, found, slices = load(source)
    if args.sample:
        write_sample(source, PUBLIC / "sample", fields, found, slices, args.sample)
    else:
        write(source / "demo.json", dict(fields=fields, found=found))


if __name__ == "__main__":
    main()
