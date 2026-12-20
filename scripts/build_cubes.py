"""Download one TESS CCD and sector from the public archive and turn it into a 2-hour image cube.

    python scripts/build_cubes.py 18 1 4                # sector, camera, CCD: writes data/tess-s018-c1-4/
    python scripts/build_cubes.py 18 1 4 --catalogues   # also fetch the Minor Planet Center orbit files

One sector is about 1,000 to 1,300 frames of 35 MB each, streamed and averaged to a cube of about 5 GB.
"""

from __future__ import annotations

import argparse

from faintline.config import load_paths
from faintline.ffi import build_cube, download_catalogues, list_frames


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sector", type=int)
    p.add_argument("camera", type=int)
    p.add_argument("ccd", type=int)
    p.add_argument("--catalogues", action="store_true")
    args = p.parse_args()
    root = load_paths().data_root
    if args.catalogues:
        download_catalogues(root)
    keys = list_frames(args.sector, args.camera, args.ccd)
    folder = root / f"tess-s{args.sector:03d}-c{args.camera}-{args.ccd}"
    meta = build_cube(keys, folder)
    print(f"{folder}: {meta['coadds']} images of 2 hours from {meta['raw_frames']} frames")


if __name__ == "__main__":
    main()
