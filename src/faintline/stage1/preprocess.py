"""TESS cube preprocessing: Earthshine removal, blind-spot high-pass, MAD whitening.

Port of `whiten_cube` (train_ch_tess_v4.py) and `dilate_mask` (deep_robust_hunt.py).
Works on CPU or CUDA; the CUDA cache flush only runs when a GPU is in use.
Cubes are assumed to be (T, 2048, 2048) float32 TESS full-frame-image coadds (CCD shape).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

CCD_SIZE = 2048
STRIP = 512  # rows processed per GPU strip to bound memory


def whiten_cube(arr: np.ndarray, dev: str):
    """Preprocess one CCD cube into unit-sigma whitened residuals.

    Steps: smooth Earthshine subtraction (20th percentile over 128x128 blocks, bilinear upsample),
    global SVD telemetry (8 modes), static per-pixel median, 25-step blind-spot high-pass
    (central 5 frames masked, so a slow mover cannot leak into its own background),
    per-pixel MAD whitening with bad-pixel masking, and 4.5-sigma cosmic-ray clipping.

    Returns
    -------
    white : (T, 2048, 2048) float16, unit-sigma residuals
    inv_sig : (2048, 2048) float32, inverse sigma (0 where bad)
    pix_med : (2048, 2048) float32, static median image
    telem : (T, 8) float32, standardised per-frame telemetry
    """
    T = arr.shape[0]
    blocks = arr.reshape(T, 16, 128, 16, 128)
    sky_c = np.percentile(blocks, 20, axis=(2, 4)).astype("f4")
    sky = F.interpolate(
        torch.from_numpy(sky_c)[:, None], size=(CCD_SIZE, CCD_SIZE), mode="bilinear", align_corners=False
    )
    arr = arr - sky[:, 0].numpy()

    ds = arr[:, ::32, ::32].reshape(T, -1)
    ds = np.clip(ds - np.median(ds, axis=0, keepdims=True), -100.0, 100.0)
    u, s, _ = np.linalg.svd(ds, full_matrices=False)
    telem = (u[:, :8] * s[:8]).astype("f4")
    telem = (telem - telem.mean(0)) / (telem.std(0) + 1e-5)

    pix_med = np.median(arr, axis=0).astype("f4")
    diff = arr - pix_med[None]

    white = np.zeros_like(diff, dtype=np.float16)
    inv_sig = np.zeros((CCD_SIZE, CCD_SIZE), dtype=np.float32)
    k = torch.ones(25, device=dev)
    k[10:15] = 0.0  # blind spot: exclude |t' - t| <= 2 from the background estimate
    k = (k / k.sum()).view(1, 1, 25)

    with torch.no_grad():
        for r0 in range(0, CCD_SIZE, STRIP):
            strip = torch.from_numpy(diff[:, r0 : r0 + STRIP, :]).to(dev)
            s_flat = strip.permute(1, 2, 0).reshape(-1, 1, T)
            bg_t = F.conv1d(F.pad(s_flat, (12, 12), mode="reflect"), k).reshape(STRIP, CCD_SIZE, T).permute(2, 0, 1)
            clean = strip - bg_t
            med_c = clean.median(dim=0).values
            mad = (clean - med_c[None]).abs().median(dim=0).values * 1.4826
            pm = torch.from_numpy(pix_med[r0 : r0 + STRIP, :]).to(dev)
            bad = (pm > 500.0) | (mad > 12.0) | (mad < 0.05)
            sig = mad.clamp_min(0.25)
            inv_s = torch.where(bad, torch.zeros_like(sig), 1.0 / sig)
            inv_sig[r0 : r0 + STRIP, :] = inv_s.cpu().numpy()
            w_strip = (clean - med_c[None]) * inv_s[None]
            w_strip = torch.where(w_strip.abs() > 4.5, torch.zeros_like(w_strip), w_strip)
            white[:, r0 : r0 + STRIP, :] = w_strip.half().cpu().numpy()
            if torch.device(dev).type == "cuda":
                torch.cuda.empty_cache()

    return white, inv_sig, pix_med, telem


def dilate_mask(bad_bool: np.ndarray, radius: int = 4) -> np.ndarray:
    """Binary dilation of a boolean mask with a square (2r+1) window (bright-star halo)."""
    t = torch.from_numpy(bad_bool.astype("f4"))[None, None]
    return F.max_pool2d(t, kernel_size=2 * radius + 1, stride=1, padding=radius)[0, 0].numpy() > 0.5
