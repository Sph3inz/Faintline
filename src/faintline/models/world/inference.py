"""Run a trained world model over a full CCD, and load its checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from faintline.models.world.features import TILE, scene_input, scene_maps, state_tokens
from faintline.models.world.network import World
from faintline.search.preprocess import frame_weights, remove_modes, subtract_sky, whiten
from faintline.search.stacking import psf_kernel


def read_checkpoint(path: str | Path, device="cpu") -> dict:
    """Load a training checkpoint without running any code stored in it."""
    allowed = [np._core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]  # learning rates saved as numpy scalars
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location=device, weights_only=True)


def read_weights(path: str | Path, device="cpu") -> dict:
    """Read a released .safetensors file: weights only, with the facts about its training in the header."""
    from safetensors import safe_open

    with safe_open(path, framework="pt", device=str(device)) as f:
        facts = json.loads(f.metadata()["faintline"])
        return facts | dict(model={k: f.get_tensor(k) for k in f.keys()})  # noqa: SIM118


def save_weights(checkpoint: dict, path: str | Path) -> None:
    """Write the weights used for searching, without optimiser state."""
    from safetensors.torch import save_file

    facts = {k: checkpoint[k] for k in ("parts", "left_out", "train", "step", "config")}
    tensors = {k: v.detach().cpu().contiguous().clone() for k, v in checkpoint["model"].items()}
    save_file(tensors, path, metadata={"format": "pt", "faintline": json.dumps(facts)})


def load_world(path: str | Path, device="cpu", unseen: str | None = None) -> tuple[World, dict]:
    """Return the model in evaluation mode and the facts stored with it, from released weights or a training checkpoint.

    `unseen` refuses a model that trained on that CCD.
    """
    c = read_weights(path, device) if Path(path).suffix == ".safetensors" else read_checkpoint(path, device)
    if unseen is not None and (c["left_out"] != unseen or unseen in c["train"]):
        raise ValueError(f"this model has seen {unseen}")
    net = World(parts=c["parts"]).to(device).eval()
    net.load_state_dict(c["model"])
    return net, c


@torch.no_grad()
def apply_world(model: World, x: torch.Tensor, t, cfg, core: int = 128, pad: int = 64):
    """Raw cube (overwritten) -> cleaned residual and per-pixel inverse variance, both (T, H, W), plus inv (H, W)."""
    x = subtract_sky(x)
    T, H, W = x.shape
    med = torch.cat([x[:, r : r + 128].median(0).values for r in range(0, H, 128)])
    w, inv = whiten(x, cfg)
    w0 = w.half()
    r = remove_modes(w, cfg.n_pca, cfg.pca_tile)
    wt = frame_weights(r, inv, cfg.weight_tile).clamp_min(1e-3)
    tok = state_tokens(w0, r, scene_maps(med, inv), torch.as_tensor(t, device=x.device, dtype=torch.float32))
    del w0
    sc, p = scene_input(med, inv), pad
    n = p // TILE
    tok = F.pad(tok.permute(2, 3, 0, 1), (n, n, n, n), mode="replicate").permute(2, 3, 0, 1)
    sc, lv0 = F.pad(sc, (p, p, p, p)), F.pad(-wt.log(), (p // cfg.weight_tile,) * 4, mode="replicate")
    iv = torch.zeros(T, H, W, device=x.device, dtype=torch.float16)
    src = r.half()
    m = core + 2 * pad
    for y in range(0, H, core):
        for c in range(0, W, core):
            y0, y1, c0, c1 = max(0, y - p), min(H, y + core + p), max(0, c - p), min(W, c + core + p)
            crop = torch.zeros(1, T, m, m, device=x.device)
            crop[0, :, y0 - y + p : y1 - y + p, c0 - c + p : c1 - c + p] = src[:, y0:y1, c0:c1]
            q = cfg.weight_tile
            lv = (
                lv0[:, y // q : (y + m) // q, c // q : (c + m) // q]
                .repeat_interleave(q, 1)
                .repeat_interleave(q, 2)[None]
            )
            k = tok[y // TILE : (y + m) // TILE, c // TILE : (c + m) // TILE]
            with torch.autocast(x.device.type, dtype=torch.bfloat16):
                z = model.state(k.flatten(0, 1)).reshape(1, *k.shape[:3], -1)
                a, b, _ = model(crop, sc[None, :, y : y + m, c : c + m], z, lv)
            r[:, y : y + core, c : c + core] = a[0, :, p:-p, p:-p].float()
            iv[:, y : y + core, c : c + core] = b[0, :, p:-p, p:-p].half()
    # the loss ignores the overall scale of iv, but the per-frame clip in matched_frames does not: set it to unit noise
    k, z = psf_kernel(x.device), []
    for i in range(0, T, 8):
        v = iv[i].float() * inv
        n = F.conv2d((r[i] * v)[None, None], k, padding=2)[0, 0]
        d = F.conv2d((inv * v)[None, None], k**2, padding=2)[0, 0]
        z.append((n / d.clamp_min(1e-9).sqrt())[::5, ::5][d[::5, ::5] > 0].abs())
    scale = 1.4826 * torch.cat(z).median()
    return r, (iv.float() / scale**2).clamp(max=6e4).half(), inv
