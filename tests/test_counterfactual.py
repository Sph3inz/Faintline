import numpy as np
import pytest
import torch

from faintline.counterfactual.analytic import WorldConfig, predict_world
from faintline.counterfactual.network import CONTEXT, HOLE, CounterfactualNet

SMALL = WorldConfig(tile=64, block=16, states=6, witnesses=400)


def _inputs(n=1, size=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(n, 2 * CONTEXT + 1, size, size, generator=g),
        torch.randn(n, 8, size, size, generator=g),
        torch.randn(n, 3, generator=g),
        torch.ones(n, size, size),
    )


def test_untrained_network_predicts_nothing_and_unit_variance():
    mean, logvar = CounterfactualNet(width=8, head=16)(*_inputs())
    assert mean.abs().max() == 0 and logvar.abs().max() == 0


@pytest.mark.parametrize("pixel", [(24, 24), (17, 30), (31, 9)])
def test_network_never_sees_the_core_of_the_pixel_it_predicts(pixel):
    torch.manual_seed(3)
    net = CounterfactualNet(width=8, head=16)
    torch.nn.init.normal_(net.head[-1].weight, std=0.5)
    frames, scene, about, ok = _inputs()
    frames.requires_grad_()
    mean, logvar = net(frames, scene, about, ok)
    y, x = pixel
    for out in (mean, logvar):
        (grad,) = torch.autograd.grad(out[0, y, x], frames, retain_graph=True)
        core = grad[0, :, y - HOLE : y + HOLE + 1, x - HOLE : x + HOLE + 1]
        outside = grad.abs().max()
        assert outside > 0
        assert core.abs().max() < 1e-5 * outside  # box sums cancel only to rounding
        # and it does see just outside the core, on all four sides
        for dy, dx in ((-HOLE - 1, 0), (HOLE + 1, 0), (0, -HOLE - 1), (0, HOLE + 1)):
            assert grad[0, :, y + dy, x + dx].abs().max() > 0


def test_analytic_model_removes_shared_motion_and_keeps_a_moving_object():
    rng = np.random.default_rng(0)
    T, side = 200, 64
    state = np.cumsum(rng.normal(0, 0.3, (2, T)), axis=1)
    response = rng.normal(0, 3.0, (2, side, side))
    level = rng.uniform(5, 100, (side, side))
    cube = level + np.einsum("kt,kyx->tyx", state, response) + rng.normal(0, 1.0, (T, side, side))
    clean = cube.copy()
    xs = 10 + (40 * np.arange(T) / T).astype(int)
    for t in range(T):
        cube[t, 40, xs[t]] += 3.0  # below the 5 sigma spike clip

    def run(c):
        w, inv, _ = predict_world(torch.tensor(c, dtype=torch.float32), SMALL)
        return w / inv.clamp_min(1e-6)

    with_object, without = run(cube), run(clean)
    assert without.std() < 1.5  # shared motion (std about 8) is gone
    kept = np.mean([float(with_object[t, 40, xs[t]] - without[t, 40, xs[t]]) for t in range(T)]) / 3.0
    assert kept > 0.85
