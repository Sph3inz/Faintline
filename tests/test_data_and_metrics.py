"""Cube building without the network, the depth measurement, and the arms' comparison."""

import json

import numpy as np
import pytest
import torch

from faintline.catalogue import KnownObject
from faintline.data import draw_objects
from faintline.ffi import build_cube
from faintline.metrics import depth50, forced, gain_mag, local_strength
from faintline.search import PAD, psf_kernel


def test_cube_averages_four_frames_and_skips_unreadable_ones(tmp_path):
    def fetch(key):
        k = int(key)
        if k == 2:
            return None
        image = np.full((8, 8), float(k), np.float32)
        if k == 5:
            image[:] = np.nan
        return image, dict(start=k * 1.0, stop=k + 1.0, zero=2457000.0, quality=k & 1, wcs=f"header {k}")

    meta = build_cube([str(k) for k in range(12)], tmp_path, fetch=fetch)
    cube = np.load(tmp_path / "cube.npy")
    assert cube.shape == (2, 8, 8)  # ten good frames make two groups of four, the rest is dropped
    assert cube[0, 0, 0] == np.mean([0, 1, 3, 4]) and cube[1, 0, 0] == np.mean([6, 7, 8, 9])
    frames = json.loads((tmp_path / "meta.json").read_text())["frames"]
    assert frames[0]["tmid_bjd"] == 2457000 + 0.5 * (0 + 5) and meta["coadds"] == 2
    assert (tmp_path / "wcs_mid.hdr").read_text().startswith("header")
    assert not (tmp_path / "cube.part").exists()


def test_depth50_finds_the_middle_of_a_known_curve():
    rng = np.random.default_rng(0)
    mag = rng.uniform(18.5, 22.5, 4000)
    hit = rng.random(4000) < 0.97 / (1 + np.exp((mag - 20.8) / 0.15))
    assert depth50(mag, hit)[0] == pytest.approx(20.8, abs=0.05)
    assert depth50(mag, np.zeros(4000, bool))[0] is None


def test_gain_is_the_flux_ratio_in_magnitudes():
    assert gain_mag(np.array([10.0]), np.array([5.0]))[0] == pytest.approx(2.5 * np.log10(2))


def test_forced_strength_adds_up_along_the_track_and_is_calibrated():
    g = torch.Generator().manual_seed(0)
    frames, size, t = 20, 200, np.arange(20.0) - 10
    kernel = psf_kernel("cpu")
    noise = torch.randn(frames, 1, size, size, generator=g)
    # one object of flux 3 moving 0.5 pixels per step
    track = np.array([[0.5, 0.0, 0.0, 0.0]])
    for k in range(frames):
        x = int(np.rint(100 + 0.5 * t[k]))
        noise[k, 0, 98:103, x - 2 : x + 3] += 3 * kernel[0, 0]
    smooth = torch.nn.functional.conv2d(noise, kernel, padding=2)[:, 0]
    num = torch.nn.functional.pad(smooth, (PAD,) * 4)
    den = torch.nn.functional.pad(torch.full_like(smooth, float((kernel**2).sum())), (PAD,) * 4)
    x, y = np.array([100.0]), np.array([100.0])
    expected = 3 * np.sqrt(frames * float((kernel**2).sum()))
    assert forced(num, den, t, x, y, track)[0][0] == pytest.approx(expected, abs=3.5)
    assert local_strength(num, den, t, x, y, track, size)[0] == pytest.approx(expected, abs=4)


def test_drawn_objects_keep_their_distance_and_known_objects_need_the_right_motion():
    x, y, mag, tracks = draw_objects(np.random.default_rng(0), 50, np.zeros((3, 4)), sep=40)
    d = np.hypot(x[:, None] - x, y[:, None] - y) + 1e9 * np.eye(50)
    assert d.min() > 40 and mag.min() >= 18.5 and tracks.shape == (50, 4)
    k = KnownObject("A", 21.0, 40.0, 100, 100, -0.3, 0.0)
    assert k.fits(103, 102, -0.31, 0.01) and not k.fits(103, 102, 0.3, 0.0) and not k.fits(120, 100, -0.3, 0)
