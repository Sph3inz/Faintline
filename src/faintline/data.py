"""Load the co-added TESS cubes, and draw the simulated objects used to measure the search."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from faintline.config import load_paths
from faintline.gates import glare_frame_mask

SIZE = 2048  # CCD side, pixels
FIRST_COLUMN = 44  # science pixels start after 44 virtual columns, so cube x = WCS x - 44
HELD_OUT = "tess-s019-c1-4"  # frozen test CCD of search v3
DEV_CCDS = ("tess-s007-c1-4", "tess-s013-c1-4", "tess-s018-c1-4", "tess-s019-c1-3")


class Ccd(NamedTuple):
    """One CCD for one sector. Glare frames are already dropped."""

    cube: torch.Tensor  # (T, 2048, 2048) float32, e-/s
    bjd: np.ndarray  # (T,) mid-times, days
    t: np.ndarray  # (T,) time from mid-sector in 2-hour units
    sky2pix: Callable  # (ra, dec) degrees -> cube x, y
    pix2sky: Callable  # cube x, y -> (ra, dec) degrees


def find_ccd(slug: str) -> Path:
    """Folder with cube.npy, meta.json and wcs_mid.hdr, anywhere below TESS_DATA_ROOT."""
    root = load_paths().data_root
    for p in root.rglob("cube.npy"):
        if slug in (p.parent.name, p.parents[1].name):
            return p.parent
    raise FileNotFoundError(f"no cube for {slug} under {root}; set TESS_DATA_ROOT")


def find_catalogue(name: str) -> Path:
    """A Minor Planet Center file such as Distant.txt, anywhere below TESS_DATA_ROOT."""
    root = load_paths().data_root
    path = next(root.rglob(name), None)
    if path is None:
        raise FileNotFoundError(f"{name} not found under {root}")
    return path


def load_wcs(slug: str):
    """Sky-to-pixel and pixel-to-sky functions and the mid-times of every frame, without reading the cube."""
    from astropy.io import fits
    from astropy.wcs import WCS

    folder = find_ccd(slug)
    wcs = WCS(fits.Header.fromstring((folder / "wcs_mid.hdr").read_text(), sep="\n"))
    bjd = np.array([f["tmid_bjd"] for f in json.loads((folder / "meta.json").read_text())["frames"]])

    def sky2pix(ra, dec):
        x, y = wcs.all_world2pix(ra, dec, 0, quiet=True)
        return x - FIRST_COLUMN, y

    def pix2sky(x, y):
        return wcs.all_pix2world(x + FIRST_COLUMN, y, 0)

    return sky2pix, pix2sky, bjd


def load_ccd(slug: str) -> Ccd:
    sky2pix, pix2sky, bjd = load_wcs(slug)
    raw = np.load(find_ccd(slug) / "cube.npy")
    good, _ = glare_frame_mask(raw)
    cube = torch.from_numpy(np.nan_to_num(raw[good], nan=0.0, posinf=0.0, neginf=0.0))
    bjd = bjd[good]
    t = (bjd - (bjd[0] + bjd[-1]) / 2) * 12.0
    return Ccd(cube, bjd, t, sky2pix, pix2sky)


def draw_objects(rng, n: int, pool: np.ndarray, lo=18.5, hi=22.5, sep=40, edge=20):
    """Random well-separated objects: x, y, magnitude and a track drawn from `pool`."""
    points = []
    while len(points) < n:
        p = rng.uniform(edge, SIZE - edge, 2)
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > sep**2 for q in points):
            points.append(p)
    xy = np.array(points)
    return xy[:, 0], xy[:, 1], rng.uniform(lo, hi, n), pool[rng.integers(0, len(pool), n)]
