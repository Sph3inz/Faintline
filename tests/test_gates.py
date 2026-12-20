import numpy as np

from faintline.gates import compact_psf_stats, glare_frame_mask, psf_passes, ring

RNG = np.random.default_rng(0)


def _quiet_cube(T=40, H=128, W=128, sky=100.0, noise=1.0):
    return (sky + noise * RNG.standard_normal((T, H, W))).astype(np.float32)


def test_glare_gate_drops_only_the_glare_frames():
    cube = _quiet_cube()
    glare = [5, 17, 30]
    for t in glare:
        cube[t] += 400.0 * RNG.standard_normal(cube[t].shape)  # extreme spatial scatter
    good, fmad_med = glare_frame_mask(cube, step=4)
    assert fmad_med > 0
    assert not good[glare].any()
    assert good.sum() == cube.shape[0] - len(glare)


def test_glare_gate_keeps_clean_cube():
    cube = _quiet_cube()
    good, _ = glare_frame_mask(cube, step=4)
    assert good.all()


def test_compact_source_passes_and_smooth_ramp_fails():
    T, rp = 40, 5
    xs = np.full(T, 60.0)
    ys = np.full(T, 60.0)
    box = RNG.standard_normal((T, 2 * 20, 2 * 20)).astype(np.float32)
    # Inject a compact point source at the track centre in every frame
    for t in range(T):
        box[t, 20, 20] += 8.0
    center, qs = compact_psf_stats(box, xs, ys, x_lo=40, y_lo=40, rp=rp)
    assert psf_passes(center, qs)

    # A smooth ramp (no compact peak) should fail the centre test
    ramp = np.zeros_like(box)
    ramp[:] = np.linspace(0, 3, box.shape[1])[None, :, None]
    center_r, qs_r = compact_psf_stats(ramp + 0.05 * RNG.standard_normal(box.shape), xs, ys, x_lo=40, y_lo=40, rp=rp)
    assert not psf_passes(center_r, qs_r)


def test_ring_returns_outer_pixels_only():
    m = np.arange(11 * 11, dtype=float).reshape(11, 11)
    r = ring(m)
    assert r.size == 2 * 11 * 2 + 2 * 7 * 2  # top/bottom 2 rows + left/right 2 cols of the middle
    assert m[5, 5] not in r
