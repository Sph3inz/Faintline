"""False-positive gates for the TNO hunt.

Three gates from deep_robust_hunt.py (v2):
  A. glare_frame_mask   : drop whole frames dominated by Earth/Moon glare (per-frame MAD >= 3x median).
  B. compact_psf_stats  : local sky-subtracted PSF check on the raw cube; kills smooth glare ramps.
  C. ecliptic_motion    : TAGS retrograde vs prograde motion. It does NOT reject tracks.
                          The legacy script only sets `is_retrograde`; any prograde rejection
                          in the write-up was a manual call, not code.
"""

from __future__ import annotations

import math

import numpy as np

GLARE_MAD_FACTOR = 3.0  # frame MAD must stay below this multiple of the median frame MAD
PSF_CENTER_MIN_SIGMA = 1.5  # raw background-subtracted centre must reach this significance
PSF_QUARTER_MIN = -0.5  # no quarter may show a strongly negative centre
PSF_MIN_POSITIVE_QUARTERS = 3


def glare_frame_mask(cube: np.ndarray, step: int = 16) -> tuple[np.ndarray, float]:
    """Return (good_mask over frames, fmad_median) for a (T, H, W) cube.

    A frame is kept if its median is near the sky median, it has no NaN MAD, and its
    spatial MAD (after removing the static median and the frame median) is < 3x the median MAD.
    """
    sub = cube[:, ::step, ::step]
    mf = np.nanmedian(sub, axis=(1, 2))
    sm = float(np.median(mf))
    med = np.nanmedian(sub, axis=0, keepdims=True)
    res = sub - med
    res -= np.nanmedian(res, axis=(1, 2), keepdims=True)
    fmad = 1.4826 * np.nanmedian(np.abs(res), axis=(1, 2))
    fmad_med = float(np.median(fmad[np.isfinite(fmad)]))
    good = (
        np.isfinite(mf)
        & np.isfinite(fmad)
        & (mf < sm * 3.0 + 300.0)
        & (mf > -500.0)
        & (fmad < GLARE_MAD_FACTOR * fmad_med)
    )
    return good, fmad_med


def compact_psf_stats(box_z: np.ndarray, xs: np.ndarray, ys: np.ndarray, x_lo: int, y_lo: int, rp: int = 5):
    """Stack a (T, Hb, Wb) z-scored box along a track and measure the centre-vs-ring contrast.

    xs, ys: track positions (T,) in full-CCD pixels; x_lo, y_lo: box origin.
    Returns (raw_bg_sub_center, raw_qs) where raw_qs are the four-quarter centre contrasts.
    """
    T = box_z.shape[0]
    full_stk = np.zeros((2 * rp + 1, 2 * rp + 1), dtype=np.float64)
    full_cnt = np.zeros_like(full_stk)
    raw_qs = []
    for q in range(4):
        qi0, qi1 = q * (T // 4), min(T, (q + 1) * (T // 4))
        q_stk = np.zeros_like(full_stk)
        q_cnt = np.zeros_like(full_stk)
        for t in range(qi0, qi1):
            px = int(round(xs[t])) - x_lo
            py = int(round(ys[t])) - y_lo
            if rp <= px < box_z.shape[2] - rp and rp <= py < box_z.shape[1] - rp:
                pt = box_z[t, py - rp : py + rp + 1, px - rp : px + rp + 1]
                ok = np.isfinite(pt)
                q_stk[ok] += pt[ok]
                q_cnt[ok] += 1.0
        full_stk += q_stk
        full_cnt += q_cnt
        qm = q_stk / np.sqrt(np.maximum(q_cnt, 1.0))
        qb = ring(qm)
        raw_qs.append(round(float(qm[rp, rp] - np.median(qb)), 2))
    fmap = full_stk / np.sqrt(np.maximum(full_cnt, 1.0))
    raw_bg_sub_center = float(fmap[rp, rp] - np.median(ring(fmap)))
    return raw_bg_sub_center, raw_qs


def ring(m: np.ndarray) -> np.ndarray:
    """Outer ring pixels of a square stamp (the local background sample)."""
    return np.concatenate([m[:2, :].ravel(), m[-2:, :].ravel(), m[2:-2, :2].ravel(), m[2:-2, -2:].ravel()])


def psf_passes(raw_bg_sub_center: float, raw_qs: list[float]) -> bool:
    """Gate B decision: keep only compact, consistently positive centres."""
    return (
        raw_bg_sub_center >= PSF_CENTER_MIN_SIGMA
        and sum(v > 0.0 for v in raw_qs) >= PSF_MIN_POSITIVE_QUARTERS
        and min(raw_qs) >= PSF_QUARTER_MIN
    )


def ecliptic_motion(wcs, c: float, r: float, vx: float, vy: float, lever_px: float = 44.0, dt_days: float = 12.0):
    """Gate C (tagging only): ecliptic sky velocity of a track, in arcsec/day.

    Needs astropy (WCS and SkyCoord). Returns dict with dlon_arcsec_day, dlat_arcsec_day,
    speed_arcsec_day and is_retrograde (dlon < 0). Nothing is rejected here.
    """
    c0 = wcs.pixel_to_world(c + lever_px, r)
    c1 = wcs.pixel_to_world(c + lever_px + vx * dt_days, r + vy * dt_days)
    e0 = c0.barycentrictrueecliptic
    e1 = c1.barycentrictrueecliptic
    dlon_day = float((e1.lon.deg - e0.lon.deg) * math.cos(math.radians(e0.lat.deg)) * 3600.0)
    dlat_day = float((e1.lat.deg - e0.lat.deg) * 3600.0)
    return {
        "dlon_arcsec_day": round(dlon_day, 2),
        "dlat_arcsec_day": round(dlat_day, 2),
        "speed_arcsec_day": round(math.hypot(dlon_day, dlat_day), 2),
        "is_retrograde": bool(dlon_day < 0.0),
    }
