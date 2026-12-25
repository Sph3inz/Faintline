"""Evidence for the explorer, collected while a CCD is evaluated.

Every real catalogued object is kept, found or not, plus a random sample of simulated objects chosen before anything
is searched, so misses are shown as honestly as finds. Each row stores, for the neural search and for PCA, the stack
split into 20 time slices; their sum is the map that was scored.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from faintline.physics import earth_helio_ecl
from faintline.search import PAD, track_offsets

SLICES, RADIUS = 20, 20
SIDE = 2 * RADIUS + 1


class Demo:
    def __init__(self, ccd, known: list[dict], x0, y0, mag, tracks, au, sample: int, seed: int = 9):
        self.ccd, self.t = ccd, ccd.t
        self.edges = np.linspace(0, len(ccd.t), SLICES + 1).astype(int)
        pick = np.random.default_rng(seed).permutation(np.flatnonzero((mag > 19.5) & (mag < 22.5)))[:sample]
        self.sim = [
            dict(kind="simulated", i=int(i), x=x0[i], y=y0[i], track=tracks[i], mag=float(mag[i]), au=float(au[i]))
            for i in pick
        ]
        self.real = [
            dict(kind="real", name=k["name"], x=k["x"], y=k["y"], track=np.array([k["vx"], k["vy"], 0.0, 0.0]),
                 mag=float(k["v"]), au=float(k["au"]))
            for k in known
        ]  # fmt: skip

    def take(self, arm: str, obj: dict, num, den, scale, cand: dict | None, found: bool) -> None:
        """Cut this arm's evidence for one object, along the matched candidate or else along the true track."""
        if cand is None:
            x, y, track = int(round(float(obj["x"]))), int(round(float(obj["y"]))), np.asarray(obj["track"], float)
        else:
            x, y = cand["x"], cand["y"]
            track = np.array([cand["vx"], cand["vy"], cand["ax"], cand["ay"]])
        x, y = int(np.clip(x, 0, 2047)), int(np.clip(y, 0, 2047))
        dx, dy = (np.rint(o[0]).astype(int) for o in track_offsets(track[None], self.t))
        device = num.device
        n = torch.zeros(SLICES, SIDE, SIDE, device=device)
        q = torch.zeros(SIDE, SIDE, device=device)
        limit = num.shape[-1] - SIDE
        for k in range(len(self.t)):
            top = int(np.clip(PAD + y + dy[k] - RADIUS, 0, limit))
            left = int(np.clip(PAD + x + dx[k] - RADIUS, 0, limit))
            n[np.searchsorted(self.edges, k, "right") - 1] += num[k, top : top + SIDE, left : left + SIDE]
            q += den[k, top : top + SIDE, left : left + SIDE]
        depth = q.clamp_min(max(0.2 * float(q[RADIUS, RADIUS]), 1e-6)).sqrt()
        s = (n / depth / float(scale[y, x])).cpu().numpy()
        spans = list(zip(self.edges[:-1], self.edges[1:], strict=True))
        obj[arm] = dict(
            slices=s,
            found=bool(found),
            x=x,
            y=y,
            vx=float(track[0]),
            vy=float(track[1]),
            path=[(round(float(dx[a:b].mean()), 1), round(float(dy[a:b].mean()), 1)) for a, b in spans],
        )

    def save(self, folder: Path, key: str) -> None:
        ccd, t = self.ccd, self.t
        mid = float(np.interp(0, t, ccd.bjd))
        earth = earth_helio_ecl(np.array([mid]))[0]
        tilt = np.radians(23.439291)
        rows, blobs = [], []
        for obj in self.real + self.sim:
            if "model" not in obj or "pca" not in obj:
                continue
            m, p = obj["model"], obj["pca"]
            scales = [max(float(np.abs(a["slices"]).max()), 0.02) / 127 for a in (m, p)]
            blobs += [np.rint(a["slices"] / k).astype("i1").tobytes() for a, k in zip((m, p), scales, strict=True)]
            total = [float(a["slices"][:, RADIUS, RADIUS].sum()) for a in (m, p)]
            quarters = m["slices"][:, RADIUS, RADIUS].reshape(4, 5).sum(1) * 2
            ra, dec = (np.radians(float(v)) for v in ccd.pix2sky(m["x"], m["y"]))
            u = np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
            u = np.array([u[0], u[1] * np.cos(tilt) + u[2] * np.sin(tilt), -u[1] * np.sin(tilt) + u[2] * np.cos(tilt)])
            err = None if obj["kind"] == "real" else round(float(np.hypot(m["x"] - obj["x"], m["y"] - obj["y"])), 2)
            row = dict(
                id=f"{key}-{len(rows)}", ccd=key, index=len(rows), kind=obj["kind"], x=m["x"], y=m["y"],
                z=round(total[0], 2), zp=round(total[1], 2), found=m["found"], pca=p["found"],
                quarters=[round(float(v), 1) for v in quarters], vx=round(m["vx"], 4), vy=round(m["vy"], 4),
                mag=round(obj["mag"], 2), au=round(obj["au"], 2), err=err,
                pos=(earth + u * obj["au"]).round(3).tolist(),
                ra=round(float(np.degrees(ra)), 4), dec=round(float(np.degrees(dec)), 4), path=m["path"],
                scale=[float(f"{k:.5g}") for k in scales],
            )  # fmt: skip
            if obj["kind"] == "real":
                row["name"] = obj["name"]
            rows.append(row)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"slices_{key}.bin").write_bytes(b"".join(blobs))
        image = np.median(ccd.cube.numpy()[:: max(1, len(t) // 41)], 0)
        lo, hi = np.percentile(image, [3, 99.6])
        picture = np.clip(np.arcsinh((image - lo) / (hi - lo) * 12) / np.arcsinh(12), 0, 1) ** 0.9
        Image.fromarray((picture * 255).astype("u1")).save(folder / f"sky_{key}.jpg", quality=85)
        corners = [ccd.pix2sky(x, y) for x, y in ((0, 0), (2047, 0), (2047, 2047), (0, 2047))]
        header = dict(
            ccd=key, unseen=True, bjd=mid, days=round(float(ccd.bjd[-1] - ccd.bjd[0]), 1), frames=len(ccd.bjd),
            start=float(ccd.bjd[0]), earth=earth.tolist(), rows=rows,
            corners=[[round(float(v), 3) for v in c] for c in corners],
        )  # fmt: skip
        (folder / f"rows_{key}.json").write_text(json.dumps(header))
