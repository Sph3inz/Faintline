"""Checkpoint loading with integrity checks.

Stage 1 checkpoints are PyTorch pickles. Loading them with weights_only=False runs arbitrary
code, so this module loads with weights_only=True and checks the SHA-256 against the manifest.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify_manifest(ckpt: Path, manifest: Path) -> dict:
    """Check size and SHA-256 of `ckpt` against `manifest` (JSON with keys sha256, size_bytes).

    Raises ValueError on mismatch. Returns the checked fields.
    """
    spec = json.loads(manifest.read_text())
    size = ckpt.stat().st_size
    digest = sha256_file(ckpt)
    if size != spec["size_bytes"]:
        raise ValueError(f"size mismatch for {ckpt.name}: {size} != {spec['size_bytes']}")
    if digest != spec["sha256"]:
        raise ValueError(f"sha256 mismatch for {ckpt.name}: {digest} != {spec['sha256']}")
    return {"size_bytes": size, "sha256": digest}


def load_stage1_state(ckpt: Path, device: str = "cpu") -> dict:
    """Load a Stage 1 checkpoint safely (tensors and plain containers only)."""
    return torch.load(ckpt, map_location=device, weights_only=True)
