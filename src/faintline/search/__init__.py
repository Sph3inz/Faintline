"""Blind moving-object search on one CCD cube (T, H, W), all on one device.

Order of use: `prepare` -> `orbit_tracks` + `cover` -> `search` -> `candidates`.

  * time is the real timestamp in 2-hour units, not the index of the surviving frames;
  * every frame is shifted on its own, so nothing smears inside a time bin;
  * tracks come from bound heliocentric orbits and curve in x and y;
  * frames are weighted by inverse variance per tile;
  * every peak above threshold is kept;
  * false alarms are measured by searching mirrored (prograde) tracks, which no distant object can
    follow near opposition but which see exactly the same noise.
"""

from faintline.search.config import PAD, Config
from faintline.search.injection import inject, match
from faintline.search.preprocess import frame_weights, remove_modes, subtract_sky, whiten
from faintline.search.stacking import candidates, matched_frames, prepare, psf_kernel, search
from faintline.search.tracks import cover, orbit_tracks, track_offsets

__all__ = [
    "PAD",
    "Config",
    "candidates",
    "cover",
    "frame_weights",
    "inject",
    "match",
    "matched_frames",
    "orbit_tracks",
    "prepare",
    "psf_kernel",
    "remove_modes",
    "search",
    "subtract_sky",
    "track_offsets",
    "whiten",
]
