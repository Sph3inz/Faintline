"""Pixel tracks of bound distant orbits, and the smallest template set that covers them."""

from __future__ import annotations

import math

import numpy as np

from faintline.physics import earth_helio_ecl


def orbit_tracks(
    sky2pix, pix2sky, bjd: np.ndarray, t: np.ndarray, shape, n: int, rng, dist=(28.0, 80.0), return_dist: bool = False
):
    """Sample bound distant orbits across the CCD; return (n, 4) pixel-track terms vx, vy, ax, ay.

    Position is x0 + vx t + ax t^2 / 2, with t in 2-hour units. sky2pix / pix2sky work in degrees and CCD pixels.
    The observer is the Earth's centre; TESS's own orbit adds about 0.1 px rms at these distances.
    """
    H, W = shape
    jd0 = float(np.interp(0.0, t, bjd))
    tt = np.linspace(t.min(), t.max(), 25)
    days = np.interp(tt, t, bjd) - jd0
    earth, e0 = earth_helio_ecl(jd0 + days), earth_helio_ecl(np.array([jd0]))[0]
    eps = math.radians(23.439291)
    R = np.array([[1, 0, 0], [0, math.cos(eps), -math.sin(eps)], [0, math.sin(eps), math.cos(eps)]])
    out, au = np.zeros((n, 4)), np.zeros(n)
    for i in range(n):
        ra, dec = (math.radians(float(v)) for v in pix2sky(rng.uniform(0, W), rng.uniform(0, H)))
        u = R.T @ np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)])
        au[i] = 1 / rng.uniform(1 / dist[1], 1 / dist[0])  # uniform in parallax, i.e. in speed
        r0 = e0 + u * au[i]
        rm = np.linalg.norm(r0)
        rh = r0 / rm
        east = np.cross([0, 0, 1.0], rh)
        east /= np.linalg.norm(east)
        north = np.cross(rh, east)
        tilt = math.radians(rng.uniform(-35, 35))
        v = (
            0.01720209895
            / math.sqrt(rm)
            * (
                rng.uniform(0.75, 1.2) * (math.cos(tilt) * east + math.sin(tilt) * north)
                + rng.uniform(-0.25, 0.25) * rh
            )
        )
        p = r0 + v * days[:, None] - 0.5 * 0.01720209895**2 * rh / rm**2 * days[:, None] ** 2 - earth
        q = p @ R.T
        x, y = sky2pix(
            np.degrees(np.arctan2(q[:, 1], q[:, 0])) % 360, np.degrees(np.arcsin(q[:, 2] / np.linalg.norm(q, axis=1)))
        )
        cx, cy = np.polyfit(tt, x, 2), np.polyfit(tt, y, 2)
        out[i] = cx[1], cy[1], 2 * cx[0], 2 * cy[0]
    return (out, au) if return_dist else out


def track_offsets(tr: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tr = np.atleast_2d(tr)
    h = 0.5 * t**2
    return tr[:, :1] * t + tr[:, 2:3] * h, tr[:, 1:2] * t + tr[:, 3:4] * h


def cover(tracks: np.ndarray, t: np.ndarray, tol: float = 0.6) -> np.ndarray:
    """Greedy subset such that every input track is within tol pixels (rms over time) of a kept one."""
    dx, dy = track_offsets(tracks, np.linspace(t.min(), t.max(), 15))
    f = np.concatenate([dx - dx.mean(1, keepdims=True), dy - dy.mean(1, keepdims=True)], 1) / math.sqrt(15)
    near = ((f[:, None] - f[None]) ** 2).sum(-1) < tol**2
    left, keep = np.ones(len(f), bool), []
    while left.any():
        j = int((near & left).sum(1).argmax())
        keep.append(j)
        left &= ~near[j]
    return tracks[keep]
