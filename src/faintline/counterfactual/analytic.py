"""The analytic world model: what would each pixel have shown with no object in it?

The telescope's state in a frame (jitter, focus, scattered light) is read from star pixels. A pixel's response to that
state is a ridge regression. Two rules keep an object from explaining itself away:

  * space: the state used for a pixel comes from the other half of a 32 px checkerboard;
  * time:  the response used at a frame is fitted on other frames, with a guard around them.

This is the causal pixel model (Wang et al. 2016; Hattori et al. 2022) applied to shift-and-stack.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from faintline.search.preprocess import _box


@dataclass(frozen=True)
class WorldConfig:
    tile: int = 128  # region that shares one state
    block: int = 16  # checkerboard cell for the spatial cross-fit
    states: int = 24  # numbers that describe the telescope in one frame
    witnesses: int = 4000  # star pixels the state is read from
    folds: int = 8
    guard: int = 6  # frames dropped from training either side of the held-out fold
    ridge: float = 1e-3
    reject: float = 3.0  # training residuals beyond this many sigma are left out of the second fit
    med_max: float = 2000.0  # static brightness above which a pixel is not searched
    mad_max: float = 40.0  # residual noise above which a pixel is not searched
    mad_floor: float = 0.06
    witness_med_max: float = 3e4  # saturated pixels say nothing about the pointing
    drift_half: int = 12  # afterwards a running mean of this half-width removes slow per-pixel drift (0: off)
    drift_blind: int = 2  # frames each side left out of that mean


def _states(series: torch.Tensor, k: int) -> torch.Tensor:
    """(P, T) standardised witness pixels -> (T, k) orthonormal temporal states."""
    _, vectors = torch.linalg.eigh((series.T @ series).double())
    return vectors[:, -k:].float()


def _fold_masks(frames: int, cfg: WorldConfig, device) -> list[tuple[torch.Tensor, torch.Tensor]]:
    edges = [round(i * frames / cfg.folds) for i in range(cfg.folds + 1)]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        test = torch.zeros(frames, dtype=torch.bool, device=device)
        test[lo:hi] = True
        train = torch.ones(frames, device=device)
        train[max(0, lo - cfg.guard) : hi + cfg.guard] = 0
        out.append((test, train))
    return out


def _solve(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.cholesky_solve(b.unsqueeze(-1), torch.linalg.cholesky(a)).squeeze(-1)


def _crossfit(y: torch.Tensor, design: torch.Tensor, cfg: WorldConfig) -> torch.Tensor:
    """Residual of each pixel series (P, T) after a time cross-fitted, outlier-rejecting ridge regression."""
    pixels, frames = y.shape
    m = design.shape[1]
    ridge = cfg.ridge * torch.eye(m, device=y.device)
    folds = _fold_masks(frames, cfg, y.device)
    out = torch.zeros_like(y)
    for test, train in folds:
        xtx = (design * train[:, None]).T @ design + ridge
        out[:, test] = y[:, test] - torch.linalg.solve(xtx, ((y * train) @ design).T).T @ design[test].T
    centre = out.median(1, keepdim=True).values
    sigma = 1.4826 * (out - centre).abs().median(1, keepdim=True).values.clamp_min(1e-3)
    good = ((out - centre).abs() < cfg.reject * sigma).float()
    outer = (design[:, :, None] * design[:, None, :]).reshape(frames, -1)  # (T, m*m)
    for test, train in folds:
        for i in range(0, pixels, 16384):
            w = good[i : i + 16384] * train
            a = (w @ outer).reshape(-1, m, m) + ridge
            coef = _solve(a, (y[i : i + 16384] * w) @ design)
            out[i : i + 16384, test] = y[i : i + 16384][:, test] - coef @ design[test].T
    return out


def _remove_drift(series: torch.Tensor, half: int, blind: int) -> torch.Tensor:
    """Subtract a clipped running mean, skipping the frames next to each one, from pixel series (P, T).

    The shared-state regression cannot follow drifts that belong to one pixel (scattered light, slow focus change).
    Without this the noise floor is about twice that of the released PCA search.
    """
    x = series.T
    lim = (5 * 1.4826 * x.abs().median(0).values)[None]
    c = torch.cat([torch.zeros_like(x[:1]), torch.maximum(torch.minimum(x, lim), -lim).cumsum(0)])
    (wide, n_wide), (near, n_near) = _box(c, half), _box(c, blind)
    out = (x - (wide - near) / (n_wide - n_near)[:, None]).T
    return out - out.median(1, keepdim=True).values


@torch.no_grad()
def predict_world(cube: torch.Tensor, cfg: WorldConfig) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sky-subtracted cube (T, H, W), overwritten with its noise-normalised residual.

    Returns (residual in units of sigma, inverse sigma (H, W) with 0 where not searched, median image (H, W)).
    """
    frames, height, width = cube.shape
    device = cube.device
    inv = torch.zeros(height, width, device=device)
    med = torch.zeros(height, width, device=device)
    yy, xx = torch.meshgrid(torch.arange(cfg.tile, device=device), torch.arange(cfg.tile, device=device), indexing="ij")
    parity = ((yy // cfg.block + xx // cfg.block) % 2).flatten()
    for r in range(0, height, cfg.tile):
        for c in range(0, width, cfg.tile):
            y = cube[:, r : r + cfg.tile, c : c + cfg.tile].reshape(frames, -1).T.contiguous()
            level = y.median(1).values
            y = y - level[:, None]
            scatter = 1.4826 * y.abs().median(1).values
            usable = (level < cfg.witness_med_max) & (scatter > 0.05) & torch.isfinite(scatter)
            residual = torch.zeros_like(y)
            for half in (0, 1):
                pool = torch.nonzero(usable & (parity != half)).squeeze(1)
                if len(pool) > cfg.witnesses:
                    pool = pool[scatter[pool].topk(cfg.witnesses).indices]
                series = (y[pool] / scatter[pool, None]).clamp(-5, 5)
                series = series - series.mean(1, keepdim=True)
                design = torch.cat(
                    [torch.full((frames, 1), frames**-0.5, device=device), _states(series, cfg.states)], 1
                )
                mine = torch.nonzero(parity == half).squeeze(1)
                residual[mine] = _crossfit(y[mine], design, cfg)
            centre = residual.median(1).values
            residual -= centre[:, None]
            if cfg.drift_half:
                residual = _remove_drift(residual, cfg.drift_half, cfg.drift_blind)
            noise = 1.4826 * residual.abs().median(1).values
            ok = (level < cfg.med_max) & (noise < cfg.mad_max) & (scatter > 0.05)
            iv = torch.where(ok, 1 / noise.clamp_min(cfg.mad_floor), torch.zeros_like(noise))
            w = residual * iv[:, None]
            w = torch.where(w.abs() > 5, torch.zeros_like(w), w)
            shape = (cfg.tile, cfg.tile)
            cube[:, r : r + cfg.tile, c : c + cfg.tile] = w.T.reshape(frames, *shape)
            inv[r : r + cfg.tile, c : c + cfg.tile] = iv.reshape(shape)
            med[r : r + cfg.tile, c : c + cfg.tile] = level.reshape(shape)
    return cube, inv, med
