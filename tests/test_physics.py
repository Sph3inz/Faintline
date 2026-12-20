import math

import numpy as np
import torch

from faintline.physics import (
    earth_helio_ecl,
    kepler_ra_dec,
    mag_to_flux,
    make_psf,
    parse_mpc_lines,
    unpack_mpc_epoch,
)


def test_mag_to_flux_zero_point():
    # A star at the TESS zero point has unit flux; 2.5 mag fainter is 10x fainter.
    assert math.isclose(float(mag_to_flux(20.44)), 1.0, rel_tol=1e-9)
    assert math.isclose(float(mag_to_flux(22.94)), 0.1, rel_tol=1e-6)


def test_psf_is_normalised_and_centred():
    psf = make_psf(torch.zeros(3), torch.zeros(3), size=5)
    assert psf.shape == (3, 5, 5)
    assert torch.allclose(psf.sum(dim=(-2, -1)), torch.ones(3), atol=1e-6)
    # Peak at the centre pixel for zero offset
    assert torch.all(psf[:, 2, 2] >= psf.flatten(1).max(dim=1).values - 1e-6)


def test_unpack_mpc_epoch_known_dates():
    # Packed code K261A = year 2026 (K -> 2000 + 26), month 1, day A=10 -> 2026-01-10 00:00, JD 2461050.5
    assert unpack_mpc_epoch("K261A") == 2461050.5


def test_earth_orbit_radius_is_about_one_au():
    jd = np.linspace(2459000.0, 2459365.0, 50)
    r = np.linalg.norm(earth_helio_ecl(jd), axis=-1)
    assert np.all((r > 0.98) & (r < 1.02))


def test_earth_position_matches_astropy():
    # Reference values from astropy get_body_barycentric(earth) - get_body_barycentric(sun), ecliptic frame.
    jd = np.array([2458500.01, 2458662.30, 2458799.32, 2458824.46])
    ref = [[-0.428, 0.886, 0], [0.099, -1.012, 0], [0.652, 0.745, 0], [0.267, 0.948, 0]]
    assert np.allclose(earth_helio_ecl(jd), ref, atol=0.01)


def test_kepler_circular_orbit_at_epoch_has_helio_radius_one():
    a = np.array([1.0])
    zeros = np.zeros(1)
    epoch = np.array([2459000.0])
    ra, dec, r_hel, dist = kepler_ra_dec(a, zeros, zeros, zeros, zeros, zeros, epoch, np.array([2459000.0]))
    assert r_hel.shape == (1, 1)
    assert math.isclose(float(r_hel[0, 0]), 1.0, rel_tol=1e-6)
    assert np.all(np.isfinite(ra)) and np.all(np.isfinite(dec))


def test_parse_mpc_lines_skips_bad_records():
    good = " " * 8 + "12.0" + " " * 7 + "K261A" + " " * 300
    bad = "-" * 120
    names, H, epoch, *_ = parse_mpc_lines([good, bad], max_n=10)
    assert len(names) <= 1
    assert H.dtype == np.float32
