"""Released weights must be the trained model, and must not be usable on images it trained on."""

from pathlib import Path

import pytest
import torch

from faintline.models.world import load_world, read_checkpoint, save_weights

RUNS = Path(__file__).resolve().parents[1] / "runs" / "world"


@pytest.mark.parametrize("ccd", ["tess-s013-c1-4", "tess-s018-c1-4"])
def test_released_weights_equal_the_checkpoint(ccd, tmp_path):
    source = RUNS / f"world_k1_{ccd}.pt"
    save_weights(read_checkpoint(source), tmp_path / "w.safetensors")
    a, _ = load_world(source)
    b, facts = load_world(tmp_path / "w.safetensors", unseen=ccd)
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    assert facts["left_out"] == ccd and facts["step"] == 1000
    with pytest.raises(ValueError, match="has seen"):
        load_world(tmp_path / "w.safetensors", unseen=facts["train"][0])
