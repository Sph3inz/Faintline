"""Path configuration. No other module hard-codes a location.

Resolution order for each root:
  1. environment variable (TESS_DATA_ROOT, TESS_WORK_ROOT)
  2. the repository default (data/, work/ and runs/ under the repository root)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    data_root: Path  # where per-CCD cube folders live (e.g. data/tess-s019-c1-4/cube.npy)
    work_root: Path  # where new run outputs are written
    runs_root: Path  # tracked, small results and the Stage 1 checkpoint

    @property
    def checkpoint_s1(self) -> Path:
        return self.runs_root / "ckpt_s1_best.pt"


def load_paths() -> Paths:
    data_root = Path(os.environ.get("TESS_DATA_ROOT", REPO_ROOT / "data"))
    work_root = Path(os.environ.get("TESS_WORK_ROOT", REPO_ROOT / "work"))
    runs_root = REPO_ROOT / "runs"
    return Paths(data_root=data_root, work_root=work_root, runs_root=runs_root)
