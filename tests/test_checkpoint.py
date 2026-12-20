import json
from pathlib import Path

import pytest
import torch

from faintline.config import REPO_ROOT
from faintline.stage1.checkpoint import load_stage1_state, sha256_file, verify_manifest

CKPT = REPO_ROOT / "runs" / "ckpt_s1_best.pt"
MANIFEST = REPO_ROOT / "runs" / "ckpt_s1_best.manifest.json"


def test_manifest_matches_checkpoint_bytes():
    if not CKPT.exists():
        pytest.skip("checkpoint not present")
    spec = json.loads(MANIFEST.read_text())
    assert CKPT.stat().st_size == spec["size_bytes"]
    assert sha256_file(CKPT) == spec["sha256"]


def test_checkpoint_loads_with_weights_only():
    if not CKPT.exists():
        pytest.skip("checkpoint not present")
    state = load_stage1_state(CKPT)
    assert isinstance(state, dict)
    assert "s1" in state
    assert all(isinstance(v, torch.Tensor) for v in state["s1"].values())


def test_verify_manifest_rejects_tampered_copy(tmp_path: Path):
    if not CKPT.exists():
        pytest.skip("checkpoint not present")
    copy = tmp_path / "ckpt.pt"
    data = bytearray(CKPT.read_bytes())
    data[-1] ^= 0xFF  # guaranteed change, unlike writing a fixed byte
    copy.write_bytes(bytes(data))
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps(json.loads(MANIFEST.read_text())))
    with pytest.raises(ValueError):
        verify_manifest(copy, manifest)
