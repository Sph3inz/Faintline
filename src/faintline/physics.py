"""Physics helpers: TESS photometry constants, PSF model, orbit propagation, MPC parsing.

Extracted verbatim in behaviour from the legacy scripts (real_s019_recovery.py and
train_ch_tess_v4.py). Only numerical code lives here: no I/O, no Kaggle paths.
"""

from __future__ import annotations

import math

import numpy as np
import torch

TESS_ZP = 20.44  # TESS zero point (mag)
PSF_SIGMA = 0.80  # TESS PSF sigma (pixels)


def mag_to_flux(mag):
    """Convert TESS magnitude to flux in the zero-point system."""
    return 10.0 ** (-0.4 * (np.asarray(mag) - TESS_ZP))


def make_psf(dx: torch.Tensor, dy: torch.Tensor, size: int = 5) -> torch.Tensor:
    """Normalised Gaussian PSF stamps centred at subpixel offsets (dx, dy)."""
    r = size // 2
    g = torch.arange(-r, r + 1, device=dx.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    k = torch.exp(-0.5 * ((xx - dx[..., None, None]) ** 2 + (yy - dy[..., None, None]) ** 2) / (PSF_SIGMA**2))
    return k / k.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)


def unpack_mpc_epoch(code: str) -> float:
    """Convert a 5-character packed MPC epoch (e.g. 'K261A') to a Julian Date."""
    c_map = {"I": 1800, "J": 1900, "K": 2000}
    d_map = {str(i): i for i in range(10)}
    for i, ch in enumerate("ABCDEFGHIJKLMNOPQRSTUV", 10):
        d_map[ch] = i
    y = c_map.get(code[0], 2000) + int(code[1:3])
    m = d_map.get(code[3], 1)
    d = d_map.get(code[4], 1)
    # Fliegel-Van Flandern Gregorian -> JD
    a = (14 - m) // 12
    yy = y + 4800 - a
    mm = m + 12 * a - 3
    return float(d + (153 * mm + 2) // 5 + 365 * yy + yy // 4 - yy // 100 + yy // 400 - 32045) - 0.5


def earth_helio_ecl(jd: np.ndarray) -> np.ndarray:
    """Approximate Earth heliocentric ecliptic XYZ in AU, shape (T, 3); within 0.01 AU of astropy in 2019.

    The low-precision solar formula gives the Sun as seen from the Earth, hence the minus sign. The legacy code
    left it out, which put the observer on the wrong side of the Sun (docs/FINDINGS.md, row 24).
    """
    n = jd - 2451545.0
    L = np.deg2rad((280.460 + 0.9856474 * n) % 360.0)
    g = np.deg2rad((357.528 + 0.9856003 * n) % 360.0)
    lam = L + np.deg2rad(1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    r = 1.00014 - 0.01671 * np.cos(g) - 0.00014 * np.cos(2 * g)
    return -np.stack([r * np.cos(lam), r * np.sin(lam), np.zeros_like(r)], axis=-1)


def kepler_ra_dec(a, e, inc, node, argp, M0, epoch_jd, jd_arr):
    """Vectorised 2-body Keplerian propagation to geocentric J2000 (RA, Dec) in degrees.

    Inputs a, e, inc, node, argp, M0, epoch_jd are (N,); jd_arr is (T,).
    Returns ra (N, T), dec (N, T), r_helio (N, T) in AU, dist_geo (N, T) in AU.
    """
    k_gauss = 0.01720209895  # rad / day
    n_mot = k_gauss / np.power(np.clip(a, 0.1, None), 1.5)
    M = np.deg2rad(M0)[:, None] + n_mot[:, None] * (jd_arr[None, :] - epoch_jd[:, None])
    E = M.copy()
    ee = e[:, None]
    for _ in range(6):  # Newton iterations for Kepler's equation
        E = E - (E - ee * np.sin(E) - M) / np.clip(1.0 - ee * np.cos(E), 1e-6, None)
    xv = a[:, None] * (np.cos(E) - ee)
    yv = a[:, None] * np.sqrt(np.clip(1.0 - ee**2, 0.0, None)) * np.sin(E)
    cw, sw = np.cos(np.deg2rad(argp))[:, None], np.sin(np.deg2rad(argp))[:, None]
    co, so = np.cos(np.deg2rad(node))[:, None], np.sin(np.deg2rad(node))[:, None]
    ci, si = np.cos(np.deg2rad(inc))[:, None], np.sin(np.deg2rad(inc))[:, None]
    xh = (co * cw - so * sw * ci) * xv + (-co * sw - so * cw * ci) * yv
    yh = (so * cw + co * sw * ci) * xv + (-so * sw + co * cw * ci) * yv
    zh = (sw * si) * xv + (cw * si) * yv
    earth = earth_helio_ecl(jd_arr)
    dx = xh - earth[None, :, 0]
    dy = yh - earth[None, :, 1]
    dz = zh - earth[None, :, 2]
    eps = np.deg2rad(23.439291)  # obliquity of the ecliptic
    ce, se = math.cos(eps), math.sin(eps)
    xe = dx
    ye = dy * ce - dz * se
    ze = dy * se + dz * ce
    dist = np.sqrt(xe**2 + ye**2 + ze**2)
    ra = np.rad2deg(np.arctan2(ye, xe)) % 360.0
    dec = np.rad2deg(np.arcsin(np.clip(ze / np.clip(dist, 1e-9, None), -1.0, 1.0)))
    r_hel = np.sqrt(xh**2 + yh**2 + zh**2)
    return ra, dec, r_hel, dist


def parse_mpc_lines(lines: list[str], max_n: int = 120000):
    """Parse MPCORB / Distant.txt fixed-width orbital-element records.

    Returns (names, H, epoch_jd, M0, argp, node, inc, e, a) with numpy arrays for the numeric fields.
    """
    names, H, epoch, M0, argp, node, inc, e, a = [], [], [], [], [], [], [], [], []
    for ln in lines:
        if len(ln) < 103 or ln[0] in ("-", " "):
            continue
        try:
            h_str = ln[8:13].strip()
            if not h_str:
                continue
            h_val = float(h_str)
            ep = unpack_mpc_epoch(ln[20:25])
            m0 = float(ln[26:35])
            w_ = float(ln[37:46])
            om = float(ln[48:57])
            in_ = float(ln[59:68])
            ec = float(ln[70:79])
            aa = float(ln[92:103])
            nm = ln[166:194].strip() if len(ln) > 166 else ln[0:7].strip()
            if not nm:
                nm = ln[0:7].strip()
            names.append(nm)
            H.append(h_val)
            epoch.append(ep)
            M0.append(m0)
            argp.append(w_)
            node.append(om)
            inc.append(in_)
            e.append(ec)
            a.append(aa)
            if len(names) >= max_n:
                break
        except ValueError:
            continue
    return (
        names,
        np.array(H, "f4"),
        np.array(epoch, "f8"),
        np.array(M0, "f8"),
        np.array(argp, "f8"),
        np.array(node, "f8"),
        np.array(inc, "f8"),
        np.array(e, "f8"),
        np.array(a, "f8"),
    )
