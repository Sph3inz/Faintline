import math

import numpy as np
import pytest
import torch

from faintline.models.world import N_TOK, World, apply_world, detection_loss, scene_input, stack

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _batch(B=2, L=40, H=64, W=128):
    g = torch.Generator(device=DEV).manual_seed(0)
    r = torch.randn(B, L, H, W, device=DEV, generator=g)
    inv = torch.ones(B, H, W, device=DEV) * 3
    inv[:, :5, :5] = 0
    med = 50 * torch.rand(B, H, W, device=DEV, generator=g)
    sc = torch.stack([scene_input(m, i) for m, i in zip(med, inv, strict=False)])
    return (
        r * (inv > 0)[:, None],
        inv,
        sc,
        torch.randn(B, 1, 2, L, N_TOK, device=DEV, generator=g),
        torch.zeros(B, L, H, W, device=DEV),
    )


def test_untrained_model_is_exactly_the_baseline():
    torch.manual_seed(0)
    m = World().to(DEV)
    r, inv, sc, tok, lv0 = _batch()
    z = m.state(tok.flatten(0, 2)).reshape(*tok.shape[:4], -1)
    res, iv, _ = m(r, sc, z, lv0)
    assert torch.allclose(res, r, atol=1e-5) and torch.allclose(iv, torch.ones_like(iv), atol=1e-5)


def test_cleaning_is_linear_and_local_part_cannot_see_the_object_core():
    torch.manual_seed(1)
    m = World(parts="rl").to(DEV)
    torch.nn.init.normal_(m.loc.weight, std=0.3)
    m.resp_gate.data.fill_(0.7)
    r, inv, sc, *_ = _batch()
    phi, ok = m.scene(sc), sc[:, -1]

    def f(a):
        return m.clean(a, phi, ok)

    b = torch.randn_like(r)
    assert torch.allclose(f(r + 2 * b), f(r) + 2 * f(b), atol=2e-3)
    m.resp_gate.data.zero_()
    x = torch.zeros_like(r)
    x[0, 20, 30, 60] = 1.0
    core = f(x)[0, 18:23, 28:33, 58:63].clone()
    core[2, 2, 2] -= 1
    assert core.abs().max() < 1e-5


def test_loss_prefers_correct_weights():
    r, inv, *_ = _batch()
    r = r.clone()
    r[:, ::2] *= 3  # half the frames are three times noisier
    dx = torch.zeros(1, r.shape[1], dtype=torch.long, device=DEV)
    flat = torch.ones_like(r)
    good = flat.clone()
    good[:, ::2] /= 9
    a, b = (detection_loss(*stack(r, v, inv, dx, dx, 4, 4)).mean() for v in (flat, good))
    gain = float(a - b)
    assert gain == pytest.approx(0.5 * math.log((5.0) * (1 + 1 / 9) / 2), abs=0.12)


def test_training_learns_frame_noise_and_gradients_reach_every_part():
    torch.manual_seed(0)
    m = World().to(DEV)
    r, inv, sc, tok, lv0 = _batch()
    z = m.state(tok.flatten(0, 2)).reshape(*tok.shape[:4], -1)
    for p in (m.loc.weight, m.v_out[-1].weight):
        torch.nn.init.normal_(p, std=0.05)
    m.resp_gate.data.fill_(0.2)
    dx = torch.zeros(1, r.shape[1], dtype=torch.long, device=DEV)
    res, iv, _ = m(r, sc, z, lv0)
    (detection_loss(*stack(res, iv, inv, dx, dx, 4, 4)).mean() + m.dream_loss(tok.flatten(0, 2))).backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not missing


def test_runs_in_mixed_precision_and_matches_full_precision():
    torch.manual_seed(0)
    m = World().to(DEV)
    m.resp_gate.data.fill_(0.5)
    torch.nn.init.normal_(m.loc.weight, std=0.1)
    r, inv, sc, tok, lv0 = _batch()
    out = []
    for on in (False, True):
        with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16, enabled=on):
            z = m.state(tok.flatten(0, 2)).reshape(*tok.shape[:4], -1)
            out.append(m(r, sc, z, lv0, r)[0].float())
    assert (out[0] - out[1]).abs().mean() < 0.02


def test_loss_cannot_be_gamed_by_scaling_weights_or_residuals():
    r, inv, *_ = _batch()
    dx = torch.zeros(1, r.shape[1], dtype=torch.long, device=DEV)
    one = torch.ones(2, device=DEV)

    def f(gain, wt):
        return detection_loss(*stack(r * gain, torch.full_like(r, wt), inv, dx, dx, 4, 4), one * gain)

    for gain, wt in ((1.0, 30.0), (1.0, 0.05), (20.0, 1.0)):
        assert torch.allclose(f(gain, wt), f(1.0, 1.0), atol=1e-3)


def test_full_ccd_pass_of_untrained_model_equals_the_search_baseline():
    from faintline.search import Config, matched_frames, prepare

    g = torch.Generator(device=DEV).manual_seed(3)
    x = 100 + 0.3 * torch.randn(60, 256, 256, device=DEV, generator=g)
    cfg = Config(n_pca=2, mad_floor=0.06)
    num, den, *_ = prepare(x.clone(), cfg)
    r, iv, inv = apply_world(World().to(DEV).eval(), x.clone(), np.arange(60.0) - 30, cfg)
    n2, d2 = matched_frames(r, inv, iv.float())
    z1, z2 = num / den.clamp_min(1e-6).sqrt(), n2 / d2.clamp_min(1e-6).sqrt()
    c = float((z2 * z1).sum() / (z1 * z1).sum())  # one overall scale is free, and must bring frames to unit noise
    assert float((z2 - c * z1).abs().mean() / z2.abs().mean()) < 0.02
    assert abs(1.4826 * float(z2[d2 > 0].abs().median()) - 1) < 0.05


def test_noise_estimate_cannot_see_the_object():
    torch.manual_seed(0)
    m = World(parts="v").to(DEV)
    for p in m.v_out.parameters():
        torch.nn.init.normal_(p, std=0.5)
    r, inv, sc, tok, lv0 = _batch(L=80)
    z = m.state(tok.flatten(0, 2)).reshape(*tok.shape[:4], -1)
    ok = torch.ones_like(sc[:, -1])

    def f(a):
        return m.log_var(a, m.scene(sc), z, lv0, ok)

    vx, obj = -0.3, torch.zeros_like(r)
    cx = [round(90 + vx * (t - 40)) for t in range(80)]
    g = torch.arange(-3, 4, device=DEV)
    for t in range(80):
        obj[:, t, 29:36, cx[t] - 3 : cx[t] + 4] = 6 * torch.exp(-(g[:, None] ** 2 + g[None] ** 2) / 1.28)
    a, b = f(r), f(r + obj)
    core = torch.stack([(b - a)[:, t, 30:35, cx[t] - 2 : cx[t] + 3].abs().max() for t in range(80)])
    assert core.max() < 1e-3
    assert (b - a).abs().max() > 0.05  # it does react further out, so the test has teeth
