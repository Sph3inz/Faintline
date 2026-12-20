"""Collect correct detections, with their evidence, for the Faintline page.

    python scripts/gather_demo.py tess-s018-c1-4 runs/world/world_k1_tess-s018-c1-4.pt --runs 4 --objects 700

Runs the full blind search with PCA and with the world model, on the real cube (catalogued objects) and on cubes with
simulated objects in the raw images. Only detections that match the truth in position and motion are kept, and every
object tested is counted so the page can say how many were missed. Each detection stores its stack split into 20 time
slices; their sum is the map the search scored.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image

from faintline import search as S
from faintline.catalogue import known_objects
from faintline.config import load_paths
from faintline.data import draw_objects, load_ccd
from faintline.models.world import apply_world, load_world
from faintline.physics import earth_helio_ecl

CFG = S.Config(n_pca=10, med_max=2000, mad_max=40, mad_floor=0.06)
FIND = 6.5
SLICES, RADIUS = 20, 20
SIDE = 2 * RADIUS + 1


class Searched(NamedTuple):
    num: torch.Tensor
    den: torch.Tensor
    scale: torch.Tensor
    found: list[dict]


class Collector:
    def __init__(self, slug: str, checkpoint: str, device="cuda"):
        self.key, self.device = slug.removeprefix("tess-"), device
        self.net, info = load_world(checkpoint, device)
        self.unseen = slug not in info["train"]
        self.rng = np.random.default_rng(4100 + sum(map(ord, slug)))
        self.ccd = load_ccd(slug)
        c = self.ccd
        self.pool, self.pool_au = S.orbit_tracks(
            c.sky2pix, c.pix2sky, c.bjd, c.t, (2048, 2048), 1500, self.rng, return_dist=True
        )
        self.templates = S.cover(self.pool, c.t)
        self.mid = float(np.interp(0, c.t, c.bjd))
        self.earth = earth_helio_ecl(np.array([self.mid]))[0]
        self.edges = np.linspace(0, len(c.t), SLICES + 1).astype(int)
        self.rows: list[dict] = []
        self.blobs: list[bytes] = []
        self.tested: list[tuple] = []

    def search(self, cube: torch.Tensor) -> tuple[Searched, Searched]:
        """The same cube searched by the world model and by PCA."""
        return self._arm(cube, True), self._arm(cube, False)

    @torch.no_grad()
    def _arm(self, cube, world: bool) -> Searched:
        x, t = cube.to(self.device, copy=True), self.ccd.t
        if world:
            residual, weight, inverse = apply_world(self.net, x, t, CFG)
            num, den = S.matched_frames(residual, inverse, weight)
            del residual, weight
        else:
            num, den, *_ = S.prepare(x, CFG)
        z, best, _, scale = S.search(num, den, t, self.templates, CFG)
        return Searched(num, den, scale, S.candidates(num, den, t, self.templates, z, best, scale, CFG, 5.0))

    def _slices(self, arm: Searched, d: dict, z: float | None):
        """(20, 41, 41) parts of the strength map around a detection, following its path, and the path itself."""
        track = np.array([[d["vx"], d["vy"], d["ax"], d["ay"]]])
        dx, dy = (np.rint(o[0]).astype(int) for o in S.track_offsets(track, self.ccd.t))
        n = torch.zeros(SLICES, SIDE, SIDE, device=self.device)
        q = torch.zeros(SIDE, SIDE, device=self.device)
        for k in range(len(self.ccd.t)):
            y, x = S.PAD + d["y"] + dy[k] - RADIUS, S.PAD + d["x"] + dx[k] - RADIUS
            n[np.searchsorted(self.edges, k, "right") - 1] += arm.num[k, y : y + SIDE, x : x + SIDE]
            q += arm.den[k, y : y + SIDE, x : x + SIDE]
        depth = q.clamp_min(0.2 * float(q[RADIUS, RADIUS])).sqrt()
        s = n / depth / float(arm.scale[d["y"], d["x"]])
        offset = 0.0 if z is None else (float(s.sum(0)[RADIUS, RADIUS]) - z) / SLICES
        spans = list(zip(self.edges[:-1], self.edges[1:], strict=True))
        path = [(round(float(dx[a:b].mean()), 1), round(float(dy[a:b].mean()), 1)) for a, b in spans]
        return (s - offset).cpu().numpy(), path

    def _place(self, x, y, au):
        """Heliocentric ecliptic position in AU, and RA and Dec in degrees."""
        ra, dec = (np.radians(float(v)) for v in self.ccd.pix2sky(x, y))
        tilt = np.radians(23.439291)
        u = np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
        u = np.array([u[0], u[1] * np.cos(tilt) + u[2] * np.sin(tilt), -u[1] * np.sin(tilt) + u[2] * np.cos(tilt)])
        return (
            (self.earth + u * au).round(3).tolist(),
            round(float(np.degrees(ra)), 4),
            round(float(np.degrees(dec)), 4),
        )

    def keep(self, world: Searched, pca: Searched, x, y, track, **facts) -> tuple[bool, bool]:
        """Add the object if the world model found it. Returns whether each method did."""
        w = S.match([c for c in world.found if c["z"] >= FIND], self.ccd.t, x, y, track)
        p = S.match(pca.found, self.ccd.t, x, y, track)
        by_pca = bool(p and p["z"] >= FIND)
        if w is None:
            return False, by_pca
        a, path = self._slices(world, w, w["z"])
        b, _ = self._slices(pca, p or w, p["z"] if p else None)
        scales = [max(abs(v).max(), 0.02) / 127 for v in (a, b)]
        self.blobs += [np.rint(v / k).astype("i1").tobytes() for v, k in zip((a, b), scales, strict=True)]
        pos, ra, dec = self._place(w["x"], w["y"], facts["au"])
        row = dict(
            id=f"{self.key}-{len(self.rows)}", ccd=self.key, x=w["x"], y=w["y"], z=w["z"], quarters=w["q"],
            zp=p["z"] if p else round(float(b.sum(0)[RADIUS, RADIUS]), 2), pca=by_pca, pos=pos, path=path,
            ra=ra, dec=dec, vx=round(w["vx"], 4), vy=round(w["vy"], 4),
            err=round(float(np.hypot(w["x"] - x, w["y"] - y)), 2),
            scale=[float(f"{k:.5g}") for k in scales],
        )  # fmt: skip
        self.rows.append(row | facts)
        return True, by_pca

    def real_objects(self) -> None:
        world, pca = self.search(self.ccd.cube)
        for k in known_objects(self.ccd.sky2pix, self.ccd.pix2sky, self.ccd.bjd, max_mag=23):
            near = [c for c in world.found if c["keep"] and k.fits(c["x"], c["y"], c["vx"], c["vy"], radius=9)]
            near = [c for c in near if c["z"] >= FIND]
            if near:
                c = near[0]
                track = np.array([c["vx"], c["vy"], c["ax"], c["ay"]])
                facts = dict(kind="real", name=k.name, mag=round(k.mag, 2), au=round(k.au, 2))
                self.keep(world, pca, c["x"], c["y"], track, **facts)
                self.rows[-1]["err"] = None  # the catalogue position is not exact enough to measure an error

    def simulated_objects(self, n: int) -> None:
        x, y, mag, _ = draw_objects(self.rng, n, self.pool, lo=18.5, hi=21.9, sep=42, edge=24)
        j = self.rng.integers(0, len(self.pool), n)
        cube = self.ccd.cube.to(self.device, copy=True)
        S.inject(cube, self.ccd.t, x, y, mag, self.pool[j])
        world, pca = self.search(cube.cpu())
        for i in range(n):
            facts = dict(kind="simulated", mag=round(float(mag[i]), 2), au=round(float(self.pool_au[j[i]]), 2))
            hits = self.keep(world, pca, x[i], y[i], self.pool[j[i]], **facts)
            self.tested.append((facts["mag"], *map(int, hits)))

    def save(self, folder) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"slices_{self.key}.bin").write_bytes(b"".join(self.blobs))
        Image.fromarray(self._picture()).save(folder / f"sky_{self.key}.jpg", quality=88)
        corners = [self.ccd.pix2sky(x, y) for x, y in ((0, 0), (2047, 0), (2047, 2047), (0, 2047))]
        bjd = self.ccd.bjd
        header = dict(
            ccd=self.key, unseen=self.unseen, bjd=self.mid, days=round(float(bjd[-1] - bjd[0]), 1), frames=len(bjd),
            start=float(bjd[0]), earth=self.earth.tolist(), tested=self.tested, rows=self.rows,
            corners=[[round(float(v), 3) for v in c] for c in corners],
        )  # fmt: skip
        (folder / f"rows_{self.key}.json").write_text(json.dumps(header))

    def _picture(self) -> np.ndarray:
        """The median image, stretched so faint stars show."""
        m = np.median(self.ccd.cube.numpy()[:: max(1, len(self.ccd.t) // 41)], 0)
        lo, hi = np.percentile(m, [3, 99.6])
        return (np.clip(np.arcsinh((m - lo) / (hi - lo) * 12) / np.arcsinh(12), 0, 1) ** 0.9 * 255).astype("u1")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("slug")
    p.add_argument("checkpoint")
    p.add_argument("--runs", type=int, default=4, help="0 keeps only real objects")
    p.add_argument("--objects", type=int, default=700, help="simulated objects per run")
    args, t0 = p.parse_args(), time.time()
    c = Collector(args.slug, args.checkpoint)
    c.real_objects()
    print(f"[{time.time() - t0:.0f}s] real objects", [(r["name"], r["z"], r["zp"]) for r in c.rows], flush=True)
    for run in range(args.runs):
        torch.cuda.empty_cache()
        c.simulated_objects(args.objects)
        found = [sum(v[i] for v in c.tested) for i in (1, 2)]
        print(
            f"[{time.time() - t0:.0f}s] run {run}: tested {len(c.tested)}, model {found[0]}, PCA {found[1]}", flush=True
        )
    c.save(load_paths().work_root / "demo")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
