"""Prepare the public model release: weights without training state, config.json and the model card.

python scripts/export_weights.py     # writes work/huggingface, ready to upload
"""

from __future__ import annotations

import json
import shutil

from faintline.config import REPO_ROOT, load_paths
from faintline.models.world import World, read_checkpoint, save_weights

FIELDS = ("tess-s013-c1-4", "tess-s018-c1-4")


def main() -> None:
    out = load_paths().work_root / "huggingface"
    out.mkdir(parents=True, exist_ok=True)
    models = {}
    for ccd in FIELDS:
        c = read_checkpoint(REPO_ROOT / "runs" / "world" / f"world_k1_{ccd}.pt")
        name = f"world_{ccd}.safetensors"
        save_weights(c, out / name)
        models[name] = dict(test_field=ccd, trained_on=c["train"], step=c["step"])
    facts = dict(
        model_type="faintline-world",
        parameters=sum(p.numel() for p in World(parts=c["parts"]).parameters()),
        parts=c["parts"],
        search=c["config"],
        files=models,
    )
    (out / "config.json").write_text(json.dumps(facts, indent=2) + "\n")
    card = (REPO_ROOT / "docs" / "MODEL_CARD.md").read_text(encoding="utf-8")
    (out / "README.md").write_text(card.replace("images/recall.png", "recall.png"), encoding="utf-8", newline="\n")
    shutil.copyfile(REPO_ROOT / "docs" / "images" / "recall.png", out / "recall.png")
    print(out, sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
