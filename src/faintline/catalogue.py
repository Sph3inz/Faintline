"""Known distant objects from the Minor Planet Center, placed on a CCD.

Positions come from two-body propagation, so they are off by a few pixels. That is enough to recognise slow distant
objects, but not fast main-belt asteroids (typical miss 16 to 27 pixels, docs/FINDINGS.md row 39).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from faintline.data import SIZE, find_catalogue
from faintline.physics import kepler_ra_dec, parse_mpc_lines


@dataclass(frozen=True)
class KnownObject:
    name: str
    mag: float  # V
    au: float  # distance from Earth
    x: float  # position at mid-sector, cube pixels
    y: float
    vx: float  # pixels per 2 hours
    vy: float

    def fits(self, x: float, y: float, vx: float, vy: float, radius: float = 8.0) -> bool:
        """Same place and same motion."""
        return bool(np.hypot(x - self.x, y - self.y) < radius and np.hypot(vx - self.vx, vy - self.vy) < 0.04)


def known_objects(sky2pix, pix2sky, bjd: np.ndarray, max_mag: float = 24.0) -> list[KnownObject]:
    """Every catalogued distant object brighter than max_mag whose mid-sector position is on the CCD."""
    lines = find_catalogue("Distant.txt").read_text(errors="ignore").splitlines()
    names, H, epoch, M, peri, node, inc, e, a = parse_mpc_lines(lines, max_n=10**6)
    days = np.linspace(bjd[0], bjd[-1], 9)
    t = (days - (bjd[0] + bjd[-1]) / 2) * 12
    ra, dec, r_sun, r_earth = kepler_ra_dec(a, e, inc, node, peri, M, epoch, days)
    mag = H + 5 * np.log10(r_sun[:, 4] * r_earth[:, 4])
    ra0, dec0 = pix2sky(SIZE / 2, SIZE / 2)
    near = np.hypot((ra[:, 4] - ra0 + 180) % 360 - 180, dec[:, 4] - dec0) < 25
    out = []
    for i in np.flatnonzero(near & (mag < max_mag)):
        x, y = sky2pix(ra[i], dec[i])
        cx, cy = np.polyfit(t, x, 2), np.polyfit(t, y, 2)
        if 0 <= cx[2] < SIZE and 0 <= cy[2] < SIZE:
            out.append(KnownObject(str(names[i]), float(mag[i]), float(r_earth[i, 4]), cx[2], cy[2], cx[1], cy[1]))
    return sorted(out, key=lambda k: k.mag)
