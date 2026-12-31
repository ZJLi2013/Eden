"""Advection of a translating Taylor-Green vortex and staggered-grid invariants."""

import math

import pytest
import torch

from eden.engine.solvers.aero import AeroOptions
from eden.engine.solvers.aero.air import MACGrid


def vortex_error(method, device="cpu", steps=32):
    # A two-dimensional Euler solution extruded along z. Evaluate each
    # component at its own MAC locations after a quarter-period of drift.
    n = 32
    grid = MACGrid(
        AeroOptions(resolution=(n, n, 4), spacing=1 / n, viscosity=0, transport=method),
        1,
        device=device,
        dtype=torch.float64,
    )
    x = torch.arange(n, device=device, dtype=torch.float64)[:, None, None] / n
    y = x.transpose(0, 1)

    def exact(t):
        k = 2 * math.pi
        field = torch.zeros_like(grid.velocity)
        field[:, 0] = 1 + 0.25 * torch.sin(k * (x - t)) * torch.cos(k * (y + 0.5 / n))
        field[:, 1] = -0.25 * torch.cos(k * (x - t + 0.5 / n)) * torch.sin(k * y)
        return field

    grid.velocity.copy_(exact(0))
    for _ in range(steps):
        grid.commit(grid.advance(1 / 128))
    reference = exact(steps / 128)
    wake = reference - reference.mean((2, 3, 4), keepdim=True)
    u = grid.velocity
    torch.testing.assert_close(u.mean((2, 3, 4)), reference.mean((2, 3, 4)), atol=1e-12, rtol=0)
    assert grid.divergence(u).abs().max() < 1e-10
    return ((u - reference).norm() / wake.norm()).item(), (
        (u - u.mean((2, 3, 4), keepdim=True)).square().sum() / wake.square().sum()
    ).item()


def test_vortex_transport():
    low, _ = vortex_error("donor")
    high, energy = vortex_error("muscl")
    assert high < low / 3
    assert 0.97 < energy <= 1.001


@pytest.mark.parametrize("boundaries", [None, ("open",) * 6])
def test_muscl_clocks_and_projection(boundaries):
    opts = AeroOptions(resolution=(8, 9, 10), spacing=0.02, boundaries=boundaries, transport="muscl")
    grid = MACGrid(opts, 2, device="cpu", dtype=torch.float64)
    grid.velocity = grid.project(
        torch.randn(grid.velocity.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    )
    grid.velocity[0] *= 0.05
    grid.velocity[1] *= 2
    single = MACGrid(opts, 1, device="cpu", dtype=torch.float64)
    single.velocity.copy_(grid.velocity[:1])
    result = grid.advance(0.005)
    torch.testing.assert_close(result[:1], single.advance(0.005), atol=1e-12, rtol=0)
    assert grid.divergence(result).abs().max() < 1e-10


def open_grid(**kwargs):
    opts = dict(
        resolution=(16, 12, 8),
        boundaries=("open",) * 6,
        spacing=0.01,
        origin=(0.0, 0.0, 0.0),
        transport="muscl",
        viscosity=0.0,
    )
    return MACGrid(AeroOptions(**(opts | kwargs)), 1, device="cpu", dtype=torch.float64)


def test_affine_mac_interpolation():
    from eden.engine.solvers.aero.refinement import MovingPatch

    fine = open_grid()
    patch = MovingPatch(fine)

    def affine(grid):
        field = torch.zeros_like(grid.velocity)
        for i in range(3):
            u = grid.box.component(field, i)
            for j in range(3):
                shape = [1] * 4
                shape[j + 1] = u.size(j + 1)
                p = torch.arange(u.size(j + 1), dtype=u.dtype).view(shape)
                u.add_((j + 1) * (grid.options.origin[j] + (p + 0.5 * (i != j)) * grid.dx))
        return field

    torch.testing.assert_close(patch._prolong(affine(patch.coarse)), affine(fine))


def test_patch_retains_shed_vortex():
    from eden.engine.solvers.aero.coupling import Interface
    from eden.engine.solvers.aero.refinement import MovingPatch

    grid = open_grid()
    u = grid.velocity
    # A solenoidal loop straddling four coarse cells at the trailing end.
    u[0, 0, 2, 1, 2:4] = 1
    u[0, 0, 2, 2, 2:4] = -1
    u[0, 1, 1, 2, 2:4] = -1
    u[0, 1, 2, 2, 2:4] = 1
    assert not grid.divergence(u).any()
    patch = MovingPatch(grid)
    # Fine circulation crosses half the face, with no pressure correction.
    assert patch.coarse.velocity[0, 0, 5, 3, 3].item() == pytest.approx(0.5)
    coarse_vel_ref = patch.coarse.velocity
    patch.sync(torch.tensor([0.14, 0.06, 0.04], dtype=torch.float64), 1e-6)
    assert patch.coarse.velocity is coarse_vel_ref
    assert patch.coarse.velocity[0, 0, 2, 3, 3].item() == pytest.approx(0.5, abs=0.001)
    assert grid.velocity.abs().max() < 0.001
    # Shifted fine/coarse origins must stay synced with cached _origin tensors so Interface samples
    # world coordinates in the moved window (including points outside the initial box [0, 0.16]).
    for level in (grid, patch.coarse):
        torch.testing.assert_close(
            level._origin, torch.tensor(level.options.origin, dtype=level._origin.dtype, device=level._origin.device)
        )
    shifted_point = u.new_tensor([[[0.19, 0.06, 0.04]]])
    normal = u.new_tensor([[[1.0, 0.0, 0.0]]])
    assert torch.isfinite(Interface(grid, shifted_point, normal).sample(grid.velocity)).all()
    patch.sync((0.08, 0.06, 0.04), 1e-6)
    assert grid.velocity[0, 0, 2, 1, 2] > 0.1
    # Verify Interface samples the restored vortex in world coordinates after returning.
    vortex_pt = u.new_tensor([[[0.02, 0.015, 0.025]]])
    assert Interface(grid, vortex_pt, normal).sample(grid.velocity).item() > 0.1
    for level in (grid, patch.coarse):
        assert level.divergence(level.velocity).abs().max() < 1e-10


def test_refinement_guards():
    from eden.engine.solvers.aero import AirSource
    from eden.engine.solvers.aero.refinement import MovingPatch

    with pytest.raises(ValueError, match="multiples"):
        MovingPatch(open_grid(resolution=(16, 14, 12)))
    with pytest.raises(ValueError, match="open"):
        MovingPatch(open_grid(boundaries=None))
    with pytest.raises(ValueError, match="one environment"):
        MovingPatch(MACGrid(open_grid().options, 2, device="cpu", dtype=torch.float64))
    with pytest.raises(ValueError, match="wind"):
        MovingPatch(open_grid(wind=(0.5, 0.0, 0.0)))
    with pytest.raises(ValueError, match="source-free"):
        MovingPatch(open_grid(sources=(AirSource(kind="fan", center=(0.08, 0.06, 0.04), radius=0.02, speed=1.0),)))
    grid = open_grid()
    patch = MovingPatch(grid)
    with pytest.raises(ValueError, match="overlap"):
        patch.sync((2.0, 0.0, 0.0), 0.001)
    with pytest.raises(ValueError, match="overlap"):
        patch.sync((1e30, 0.0, 0.0), 0.001)
    with pytest.raises(ValueError, match="finite"):
        patch.sync((float("nan"), 0.0, 0.0), 0.001)
    with pytest.raises(ValueError, match="3 finite"):
        patch.sync((0.0, 0.0), 0.001)


def test_muscl_and_patch_float32():
    from eden.engine.solvers.aero.refinement import MovingPatch

    opts = AeroOptions(
        resolution=(12, 8, 8),
        boundaries=("open",) * 6,
        spacing=0.01,
        origin=(0.0, 0.0, 0.0),
        transport="muscl",
        viscosity=1e-4,
    )
    grid = MACGrid(opts, 1, device="cpu", dtype=torch.float32)
    grid.velocity.copy_(
        grid.project(torch.randn(grid.velocity.shape, dtype=torch.float32, generator=torch.Generator().manual_seed(3)))
    )
    patch = MovingPatch(grid)
    grid.velocity.copy_(grid.advance(0.002))
    patch.sync((0.08, 0.04, 0.04), 0.002)
    for level in (grid, patch.coarse):
        assert torch.isfinite(level.velocity).all()
        assert level.divergence(level.velocity).abs().max() * level.dx < 1e-5


@pytest.mark.parametrize("sign", [-1, 1])
def test_open_backflow_cannot_reinject_wake(sign):
    grid = open_grid()
    u = grid.velocity
    grid.box.component(u, 0).fill_(float(sign))
    # Uniform stream pointing into one open side and out of the opposite
    # side. Only outflow carries the interior momentum. No viscous forcing.
    delta = grid.box.component(grid.box.transport(u, 0.0), 0)
    expected = torch.zeros_like(delta)
    expected[:, 0 if sign > 0 else -1] = -sign
    torch.testing.assert_close(delta, expected)
    assert float((u[:, 0, :, :-1, :-1] * delta).sum()) < 0


def test_particle_vortex_after_four_periods():
    error, energy = vortex_error("particles", steps=512)
    assert error < 0.06
    assert 0.98 < energy < 1.01


def test_flowmap_vortex():
    error, energy = vortex_error("flowmap")
    assert error < 0.012
    assert 0.995 < energy < 1.005
