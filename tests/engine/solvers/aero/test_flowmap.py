"""Persistent forward flow-map history, commit/retry, moving-window, and precision tests."""

import pytest
import torch

from eden.engine.solvers.aero.air import MACGrid
from eden.engine.solvers.aero.options import AeroOptions


def grid(batch=1, **kwargs):
    opts = dict(resolution=(16, 16, 16), spacing=1.0, transport="flowmap", viscosity=0.0)
    opts.update(kwargs)
    return MACGrid(AeroOptions(**opts), batch, device="cpu", dtype=torch.float64)


def test_forward_map_commit_retry_shift_and_rebase():
    g = grid(wind=(1, 0, 0), boundaries=("open",) * 6)
    predicted = g.advance(0.1)
    assert not g.maps.state[-1].any()
    torch.testing.assert_close(predicted, g.advance(0.1))
    g.commit(predicted)
    displacement = g.maps.state[0].clone()
    torch.testing.assert_close(displacement[..., 0], torch.full_like(displacement[..., 0], 0.1))
    g.advance(0.1)
    torch.testing.assert_close(g.maps.state[0], displacement)
    assert g.maps.pending[0][..., 0].mean() > 0.15
    g.maps.shift((1, 0, 0))
    assert not g.maps.state[0][:, -1].any()
    assert g.maps.state[0][0, 0, 0] > 0.09
    for expected in (2, 3, 1):
        g.commit(g.advance(0.1))
        assert g.maps.state[-1].item() == expected


def test_independent_clocks_and_partial_reset():
    g = grid(2, resolution=(8, 9, 10))
    other = grid(resolution=(8, 9, 10))
    g.velocity.normal_(generator=torch.Generator().manual_seed(4))
    g.velocity = g.project(g.velocity)
    g.velocity[1] *= 8
    other.velocity.copy_(g.velocity[:1])
    for i in range(4):
        if i == 2:
            g.reset([1])
        g.commit(g.advance(0.06))
        other.commit(other.advance(0.06))
        torch.testing.assert_close(g.velocity[:1], other.velocity, atol=1e-12, rtol=0)
        if i >= 2:
            assert not g.velocity[1].any()


def test_map_steps_validation():
    with pytest.raises(ValueError, match="map_steps"):
        AeroOptions(transport="donor", map_steps=4)


@pytest.mark.parametrize("map_steps", [2, 4])
def test_periodic_flowmap_non_default_map_steps_and_halo(map_steps):
    g = grid(resolution=(10, 10, 10), spacing=0.1, map_steps=map_steps, wind=(1.0, 0.5, -0.25))
    g.velocity.normal_(generator=torch.Generator().manual_seed(9))
    g.velocity.copy_(g.project(g.velocity))
    initial_momentum = g.velocity.sum((2, 3, 4))
    expected_ages = [*range(1, map_steps + 1), 1]
    for expected in expected_ages:
        g.commit(g.advance(0.004))
        assert g.maps.state[-1].item() == expected
    assert torch.isfinite(g.velocity).all()
    assert g.divergence(g.velocity).abs().max() < 1e-10
    torch.testing.assert_close(g.velocity.sum((2, 3, 4)), initial_momentum)


def test_flowmap_recenter_and_moving_patch():
    from eden.engine.solvers.aero.refinement import MovingPatch

    g = grid(resolution=(12, 12, 12), spacing=0.02, origin=(0.0, 0.0, 0.0), boundaries=("open",) * 6)
    g.velocity[0, 0, 5:8, 5:8, 5:8] = 0.4
    g.velocity.copy_(g.project(g.velocity))
    g.commit(g.advance(0.01))
    assert g.maps.state[-1].item() == 1
    # Uncommitted advance followed by recenter must clear pending so commit cannot restore stale history.
    g.advance(0.01)
    g.recenter((0.14, 0.12, 0.12))
    assert g.maps.pending is None
    assert g.options.origin[0] == pytest.approx(0.02)
    g.commit(g.velocity)
    assert g.maps.state[-1].item() == 1

    patch = MovingPatch(g)
    g.commit(g.advance(0.01))
    patch.sync((0.18, 0.12, 0.12), 0.01)
    assert patch.coarse.maps.state[-1].item() == 1
    assert g.maps.pending is None
    for level in (g, patch.coarse):
        assert torch.isfinite(level.velocity).all()
        assert level.divergence(level.velocity).abs().max() < 1e-10


def test_flowmap_float32_and_nonfinite():
    opts = AeroOptions(
        resolution=(12, 12, 12),
        spacing=0.05,
        origin=(0.0, 0.0, 0.0),
        transport="flowmap",
        boundaries=("open",) * 6,
    )
    g = MACGrid(opts, 2, device="cpu", dtype=torch.float32)
    g.velocity[0, 0, 4:7, 4:7, 4:7] = 0.5
    g.velocity.copy_(g.project(g.velocity))
    g.commit(g.advance(0.01))
    assert torch.isfinite(g.velocity).all()
    assert g.divergence(g.velocity).abs().max() * g.dx < 1e-5
    g.velocity[0, 0, 2, 2, 2] = float("nan")
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        g.advance(0.01)
