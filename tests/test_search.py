import numpy as np
import pytest
import torch

from faintline.physics import mag_to_flux
from faintline.search import Config, candidates, cover, inject, match, orbit_tracks, prepare, search

DEV = "cuda" if torch.cuda.is_available() else "cpu"
TRACK = np.array([-0.33, 0.01, -5e-5, -1e-4])


def _time(T=160, gap=20):
    t = np.arange(T, dtype=float)
    t[T // 2 :] += gap  # a data gap: the index is not the time
    return t - t.mean()


def _grid():
    return np.array([[vx, vy, -5e-5, -1e-4] for vx in np.arange(-0.38, -0.27, 0.01) for vy in (-0.01, 0.0, 0.01, 0.02)])


def _cube(T, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return 100 + 0.3 * torch.randn(T, 256, 256, device=DEV, generator=g)


def test_injected_flux_is_the_catalogue_flux():
    x = torch.zeros(5, 64, 64, device=DEV)
    inject(x, np.arange(5.0), [30.3], [31.7], np.array([20.0]), TRACK[None])
    assert torch.allclose(x.sum((1, 2)), torch.full((5,), float(mag_to_flux(20.0)), device=DEV), rtol=1e-4)


def test_search_recovers_injection_across_a_gap_and_mirror_does_not():
    t, cfg = _time(), Config()
    x = _cube(len(t))
    inject(x, t, [130.0], [120.0], np.array([20.0]), TRACK[None])
    num, den, *_ = prepare(x, cfg)
    for grid, found in ((_grid(), True), (_grid() * [-1, 1, 1, 1], False)):
        z, arg, cov, sc = search(num, den, t, grid, cfg)
        assert cov > 0.9
        c = candidates(num, den, t, grid, z, arg, sc, cfg, 7.0)
        assert (match(c, t, 130.0, 120.0, TRACK) is not None) == found


@pytest.mark.parametrize("variation,kept", [(0.1, True), (1.0, False)])
def test_flux_test_keeps_bright_steady_objects_and_drops_flares(variation, kept):
    t, cfg = _time(), Config()
    x = _cube(len(t), 2)
    q = len(t) // 4
    for i, f in enumerate((1 + variation, 1 - variation, 1 - variation, 1 - variation)):
        mag = 19.5 - 2.5 * np.log10(max(f, 1e-6))
        inject(x[i * q : (i + 1) * q], t[i * q : (i + 1) * q], [130.0], [120.0], np.array([mag]), TRACK[None])
    num, den, *_ = prepare(x, cfg)
    z, arg, _, sc = search(num, den, t, _grid(), cfg)
    c = candidates(num, den, t, _grid(), z, arg, sc, cfg, 7.0)
    assert (match(c, t, 130.0, 120.0, TRACK) is not None) == kept


def test_pure_noise_has_unit_scatter():
    t, cfg = _time(), Config(weight="flat")
    num, den, *_ = prepare(_cube(len(t), 1), cfg)
    # along moving tracks: a stationary stack is suppressed on purpose by the background subtraction
    scale = search(num, den, t, _grid()[::6], cfg)[3]
    assert 0.8 < float(scale.median()) < 1.15


def test_cover_keeps_every_track_close():
    rng = np.random.default_rng(0)
    tr = np.c_[rng.uniform(-0.4, -0.2, 300), rng.uniform(-0.03, 0.03, 300), np.zeros((300, 2))]
    t = _time()
    k = cover(tr, t, 1.0)
    assert 1 < len(k) < 300
    d = np.abs(tr[:, None, :2] - k[None, :, :2])
    assert ((np.hypot(d[..., 0], d[..., 1]) * t.std()).min(1) < 1.2).all()


def test_too_long_tracks_are_refused():
    t = _time()
    num = torch.zeros(len(t), 512, 512, device=DEV)
    with pytest.raises(ValueError):
        search(num, num, t, np.array([[3.0, 0, 0, 0]]), Config())


def test_sampled_orbits_move_like_real_tnos_near_opposition():
    # 84922 (2003 VS2), December 2019, near opposition: JPL shows the RA decreasing (retrograde).
    t = np.arange(-150.0, 151.0)
    ra0, dec0, deg = 67.0, 33.0, 21 / 3600
    tr = orbit_tracks(
        lambda ra, dec: ((ra - ra0) / deg, (dec - dec0) / deg),
        lambda x, y: (ra0 + x * deg, dec0 + y * deg),
        2458828.5 + t / 12,
        t,
        (64, 64),
        40,
        np.random.default_rng(0),
    )
    assert (tr[:, 0] < 0).all()
