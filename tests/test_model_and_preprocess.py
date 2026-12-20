import numpy as np
import torch

from faintline.stage1.hnet import PATCH, T_WIN, TemporalHNetRefiner
from faintline.stage1.preprocess import dilate_mask, whiten_cube


def test_untrained_refiner_is_identity_on_background():
    """Zero-initialised output head -> bg_hat == 0 and log_var == 0 at initialisation."""
    torch.manual_seed(0)
    model = TemporalHNetRefiner(d_model=32).eval()
    B, T, P = 2, 16, PATCH
    w = torch.randn(B, T, P, P)
    static = torch.rand(B, P, P) * 100
    valid = torch.ones(B, P, P)
    telem = torch.randn(B, T, 8)
    with torch.no_grad():
        bg, logv, ratio_loss, kept = model(w, static, valid, telem)
    assert bg.shape == (B, T, P, P) and logv.shape == (B, T, P, P)
    assert torch.allclose(bg, torch.zeros_like(bg), atol=1e-6)
    assert torch.allclose(logv, torch.zeros_like(logv), atol=1e-6)
    assert 0.0 <= kept <= 1.0
    assert torch.isfinite(ratio_loss)


def test_window_constants():
    assert T_WIN == 128 and PATCH == 16


def test_dilate_mask_grows_a_single_pixel_to_square():
    m = np.zeros((21, 21), bool)
    m[10, 10] = True
    out = dilate_mask(m, radius=2)
    assert out.sum() == 5 * 5
    assert out[8:13, 8:13].all()


def test_whiten_cube_small_synthetic_shapes_on_cpu():
    """The CCD shape is fixed (2048x2048) in the algorithm. We use the fewest frames the
    reflect-padded 25-tap blind-spot filter accepts (T > 12) to check dtype, shapes and clipping.
    """
    rng = np.random.default_rng(1)
    T = 16
    arr = (100.0 + rng.standard_normal((T, 2048, 2048))).astype(np.float32)
    white, inv_sig, pix_med, telem = whiten_cube(arr, "cpu")
    assert white.shape == (T, 2048, 2048) and white.dtype == np.float16
    assert inv_sig.shape == (2048, 2048) and pix_med.shape == (2048, 2048)
    assert telem.shape == (T, 8)
    assert np.all(np.abs(white.astype(np.float32)) <= 4.5 + 1e-3)
