"""Verify the Stage 1 checkpoint against its manifest and run one forward pass.

Usage (from the repo root, with PYTHONPATH=src):
    python scripts/verify_checkpoint.py [--device cuda|cpu]
"""

from __future__ import annotations

import argparse
import sys

import torch

from faintline.config import load_paths
from faintline.stage1.checkpoint import load_stage1_state, verify_manifest
from faintline.stage1.hnet import PATCH, T_WIN, TemporalHNetRefiner


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    paths = load_paths()
    manifest = paths.runs_root / "ckpt_s1_best.manifest.json"
    info = verify_manifest(paths.checkpoint_s1, manifest)
    print(f"manifest OK: {info['size_bytes']} bytes, sha256 {info['sha256'][:16]}...")

    state = load_stage1_state(paths.checkpoint_s1, args.device)
    model = TemporalHNetRefiner(d_model=256).to(args.device).eval()
    model.load_state_dict(state["s1"])
    with torch.no_grad():
        w = torch.randn(1, T_WIN, PATCH, PATCH, device=args.device)
        static = torch.rand(1, PATCH, PATCH, device=args.device) * 100
        valid = torch.ones(1, PATCH, PATCH, device=args.device)
        telem = torch.randn(1, T_WIN, 8, device=args.device)
        bg, logv, _, kept = model(w, static, valid, telem)
    print(f"forward OK on {args.device}: bg {tuple(bg.shape)}, kept fraction {kept:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
