"""Settings of the blind search."""

from __future__ import annotations

from dataclasses import dataclass

PAD = 128  # zero border so shifted frames never wrap around


@dataclass(frozen=True)
class Config:
    blind: int = 2  # frames each side left out of a pixel's own background
    half: int = 12  # background half-window, frames
    med_max: float = 500.0  # static brightness above which a pixel is masked
    mad_max: float = 12.0  # temporal noise above which a pixel is masked
    mad_floor: float = 0.25  # smallest noise used for scaling; 0.25 under-weights quiet pixels
    n_pca: int = 0  # shared temporal modes removed per tile
    pca_tile: int = 64
    weight: str = "invvar"  # "invvar" or "flat"
    weight_tile: int = 16
    min_depth: float = 0.2  # track inverse variance, relative to the CCD median, needed to search a pixel
    chi2_max: float = 16.3  # constant-flux test over four quarters (3 dof, p = 0.001)
    flux_sys: float = 0.3  # fractional flux scatter allowed between quarters (masks, crowding)
