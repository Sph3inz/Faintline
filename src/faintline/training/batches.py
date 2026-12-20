"""Training examples: the same noise without and with simulated objects, after the full preprocessing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from faintline.data import draw_objects, load_ccd
from faintline.models.world import scene_input, scene_maps, state_tokens
from faintline.physics import mag_to_flux
from faintline.search import (
    Config,
    frame_weights,
    inject,
    orbit_tracks,
    remove_modes,
    subtract_sky,
    track_offsets,
    whiten,
)

FRAMES, HEIGHT, WIDTH = 96, 128, 192  # crop size
MARGIN_Y, MARGIN_X = 8, 30  # room for a track inside a crop
TRACKS, OBJECTS = 6, 8  # stacked per crop
TILE = 64
VALIDATION = slice(26, 30)  # tile rows never trained on
FIELDS = ("r", "inv", "sc", "tok", "lv0")


@dataclass
class Prepared:
    """One processed CCD, without ("clean") and with ("obj") objects in its raw images. Large parts stay on the CPU."""

    slug: str
    clean: dict
    obj: dict
    t: np.ndarray
    pool: np.ndarray
    x: np.ndarray  # (N, T) object positions
    y: np.ndarray
    flux: np.ndarray


@torch.no_grad()
def prepare_ccd(slug: str, cfg: Config, device) -> Prepared:
    """Objects go into the RAW cube, so the model trains on what one really looks like after background removal,
    clipping and PCA: it has dark sidelobes and has lost some light."""
    ccd = load_ccd(slug)
    rng = np.random.default_rng(1)
    pool = orbit_tracks(ccd.sky2pix, ccd.pix2sky, ccd.bjd, ccd.t, (2048, 2048), 1500, rng)
    x0, y0, mag, tracks = draw_objects(rng, 1400, pool, lo=19.5, hi=21.5, sep=40)
    t = torch.tensor(ccd.t, device=device, dtype=torch.float32)
    out = {}
    for name in ("clean", "obj"):
        cube = ccd.cube.to(device)
        if name == "obj":
            inject(cube, ccd.t, x0, y0, mag, tracks)
        cube = subtract_sky(cube)
        med = torch.cat([cube[:, r : r + 128].median(0).values for r in range(0, 2048, 128)])
        w, inv = whiten(cube, cfg)
        before = w.half()
        r = remove_modes(w, cfg.n_pca, cfg.pca_tile)
        weight = frame_weights(r, inv, cfg.weight_tile).clamp_min(1e-3)
        r = r.half()
        tokens = state_tokens(before, r, scene_maps(med, inv), t)
        out[name] = dict(r=r.cpu(), inv=inv, sc=scene_input(med, inv), tok=tokens, lv0=-weight.log())
        del w, before, cube
        torch.cuda.empty_cache()
    dx, dy = track_offsets(tracks, ccd.t)
    return Prepared(slug, out["clean"], out["obj"], ccd.t, pool, x0[:, None] + dx, y0[:, None] + dy, mag_to_flux(mag))


def sample(d: Prepared, rng, device, validation: bool = False, size: int = 3) -> dict:
    """A batch of crops that share one time window and one set of tracks."""
    start = int(rng.integers(0, len(d.t) - FRAMES + 1))
    window = slice(start, start + FRAMES)
    t = d.t[window]
    tracks = d.pool[rng.integers(0, len(d.pool), TRACKS)]
    middle = track_offsets(tracks, np.array([t.mean()]))
    dx, dy = (np.rint(o - c) for o, c in zip(track_offsets(tracks, t), middle, strict=True))
    fits = (abs(dx).max(1) <= MARGIN_X) & (abs(dy).max(1) <= MARGIN_Y)
    if fits.sum() < 2:
        return sample(d, rng, device, validation, size)
    x, y = d.x[:, window], d.y[:, window]
    parts = {k: {f: [] for f in FIELDS} for k in ("clean", "obj")}
    chosen = []
    training_rows = [v for v in range(0, 31) if v + 1 < VALIDATION.start or v >= VALIDATION.stop]
    while len(chosen) < size:
        ty = int(rng.integers(VALIDATION.start, VALIDATION.stop - 1)) if validation else int(rng.choice(training_rows))
        tx = int(rng.integers(0, 30))
        rows, cols = slice(ty * TILE, ty * TILE + HEIGHT), slice(tx * TILE, tx * TILE + WIDTH)
        if (d.clean["inv"][rows, cols] > 0).float().mean() < 0.5:
            continue
        px, py = np.rint(x - cols.start), np.rint(y - rows.start)
        inside = (px.min(1) >= 4) & (px.max(1) < WIDTH - 4) & (py.min(1) >= 4) & (py.max(1) < HEIGHT - 4)
        hit = np.flatnonzero(inside)[:OBJECTS]
        if len(hit) < 2:
            continue
        for k, v in parts.items():
            a = getattr(d, k)
            v["r"].append(a["r"][window, rows, cols].to(device).float())
            v["inv"].append(a["inv"][rows, cols])
            v["sc"].append(a["sc"][:, rows, cols])
            v["tok"].append(a["tok"][ty : ty + 2, tx : tx + 3])
            lv = a["lv0"][window, ty * 4 : ty * 4 + 8, tx * 4 : tx * 4 + 12]
            v["lv0"].append(lv.repeat_interleave(16, 1).repeat_interleave(16, 2))
        i = np.resize(hit, OBJECTS)
        chosen.append((px[i], py[i], d.flux[i]))

    def gather(i, dtype):
        return torch.tensor(np.stack([c[i] for c in chosen]), device=device, dtype=dtype)

    return dict(
        **{k: {f: torch.stack(v) for f, v in a.items()} for k, a in parts.items()},
        dx=torch.tensor(dx[fits], device=device).long(),
        dy=torch.tensor(dy[fits], device=device).long(),
        start=start,
        px=gather(0, torch.long),
        py=gather(1, torch.long),
        flux=gather(2, torch.float32),
    )
