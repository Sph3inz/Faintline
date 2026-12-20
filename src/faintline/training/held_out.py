"""The real gain on a CCD the model never trains on, measured through the whole pipeline from the raw cube."""

from __future__ import annotations

import numpy as np
import torch

from faintline.data import draw_objects, load_ccd
from faintline.metrics import depth50, gain_mag, local_strength
from faintline.models.world import World, apply_world
from faintline.search import Config, inject, matched_frames, orbit_tracks, prepare


class HeldOut:
    """600 objects in the raw images of the left-out CCD. Used to watch training, never for gradients or to pick a
    checkpoint."""

    def __init__(self, slug: str, cfg: Config, device):
        rng = np.random.default_rng(31)
        ccd = load_ccd(slug)
        self.cfg, self.device, self.t = cfg, device, ccd.t
        pool = orbit_tracks(ccd.sky2pix, ccd.pix2sky, ccd.bjd, ccd.t, (2048, 2048), 1500, rng)
        self.x, self.y, self.mag, self.tracks = draw_objects(rng, 600, pool, sep=60)
        cube = ccd.cube.to(device)
        inject(cube, self.t, self.x, self.y, self.mag, self.tracks)
        self.cube = cube.cpu()
        del cube
        num, den, *_ = prepare(self.cube.to(device), cfg)
        self.pca = self._strength(num, den)

    def _strength(self, num, den):
        return local_strength(num, den, self.t, self.x, self.y, self.tracks)

    def measure(self, model: World) -> dict:
        """Median paired gain over PCA in magnitudes, with a 95% bootstrap interval, and V50 of both at 5 sigma."""
        torch.cuda.empty_cache()
        r, iv, inv = apply_world(model, self.cube.to(self.device), self.t, self.cfg)
        num, den = matched_frames(r, inv, iv)
        del r, iv
        z = self._strength(num, den)
        del num, den
        torch.cuda.empty_cache()
        ok = np.isfinite(z) & np.isfinite(self.pca)
        gain = gain_mag(z, self.pca)
        groups = {
            "all": ok & (self.mag < 21.5),
            "bright": ok & (self.mag < 20),
            "faint": ok & (self.mag >= 20) & (self.mag < 21.5),
        }
        out = {}
        for name, m in groups.items():
            i = np.flatnonzero(m)
            boot = [np.median(gain[np.random.default_rng(k).choice(i, len(i))]) for k in range(200)]
            out[name] = [round(float(np.median(gain[i])), 3), *np.percentile(boot, [2.5, 97.5]).round(3).tolist()]
        v50 = [depth50(self.mag, np.nan_to_num(a, nan=-9) >= 5)[0] for a in (z, self.pca)]
        return dict(gain=out, V50=[None if v is None else round(v, 3) for v in v50])
