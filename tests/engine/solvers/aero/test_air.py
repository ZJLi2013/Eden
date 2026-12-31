"""Discrete pressure, transport and immersed-interface invariants."""

import genesis as gs
import pytest
import torch

from eden.engine.solvers.aero import AeroOptions
from eden.engine.solvers.aero.air import MACGrid
from eden.engine.solvers.aero.coupling import Interface, _exchange, exchange
from eden.engine.solvers.mochi.options import MochiOptions


def make_grid(**kwargs):
    return MACGrid(AeroOptions(resolution=(8, 9, 10), spacing=0.02, **kwargs), 2, device="cpu", dtype=torch.float64)


def test_projection_removes_pressure_and_preserves_mean():
    grid = make_grid()
    u = torch.randn(grid.velocity.shape, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    v = grid.project(u)
    assert grid.divergence(v).abs().max() < 1e-11
    torch.testing.assert_close(grid.project(v), v)
    torch.testing.assert_close(v.mean((2, 3, 4)), u.mean((2, 3, 4)))
    assert abs(((u - v) * v).sum()) < 1e-10
    assert v.norm() < u.norm()


def test_periodic_transport_and_cfl():
    grid = make_grid(wind=(1, 0, 0), viscosity=0)
    grid.velocity[0, 1, 1, :, :] = 1.0
    v = grid.advance(0.005)
    torch.testing.assert_close(v[0, 1, 1], torch.full_like(v[0, 1, 1], 0.75))
    torch.testing.assert_close(v[0, 1, 2], torch.full_like(v[0, 1, 2], 0.25))
    torch.testing.assert_close(v.sum((2, 3, 4)), grid.velocity.sum((2, 3, 4)))
    torch.testing.assert_close(v[1], grid.velocity[1])
    with pytest.raises(RuntimeError, match="CFL"):
        grid.advance(10.0)


def test_transport_independent_of_other_environments():
    grid = make_grid(viscosity=0)
    grid.velocity[:, 0] = torch.tensor([1.0, 10.0])[:, None, None, None]
    grid.velocity[:, 1, ::2] = 0.5
    batched = grid.advance(0.01)
    for initial, result in zip(grid.velocity, batched):
        single = MACGrid(grid.options, 1, device="cpu", dtype=torch.float64)
        single.velocity[0].copy_(initial)
        torch.testing.assert_close(result, single.advance(0.01)[0], atol=1e-13, rtol=0)
    torch.testing.assert_close(batched[0, 1], torch.full_like(batched[0, 1], 0.25))


def test_viscosity_decays_shear():
    grid = make_grid(viscosity=0.01)
    u = grid.velocity
    u[:, 0, :, ::2, :] = 1
    v = grid.advance(0.01)
    assert v.norm() < u.norm()
    torch.testing.assert_close(v.sum((2, 3, 4)), u.sum((2, 3, 4)))


def test_smooth_interface_moments():
    grid = make_grid(interface_kernel="peskin3", origin=(0, 0, 0))
    frac = torch.linspace(0, 1, 21, dtype=torch.float64)
    points = (3 + frac)[None, :, None].expand(2, -1, 3) * grid.dx
    mapping = Interface(grid, points, points.new_tensor([0.0, 0.0, 1.0]).expand_as(points))
    grid.velocity[:, 2] = torch.arange(10, dtype=points.dtype) * grid.dx
    torch.testing.assert_close(mapping.sample(grid.velocity), points[..., 2])
    torch.testing.assert_close(mapping.weights.square().sum((1, 3)), torch.full_like(points[..., 2], 1 / 8))


@pytest.mark.parametrize("kernel", ["linear", "peskin3"])
def test_exchange_adjoint_momentum_and_no_penetration(kernel):
    grid = make_grid(tolerance=1e-10, interface_kernel=kernel)
    u = grid.velocity
    points = u.new_tensor([[[-0.15, -0.15, 0.2], [-0.127, -0.151, 0.219]]]).expand(2, -1, -1)
    normals = u.new_tensor([[[0, 0, 1], [0, 0.6, 0.8]]]).expand_as(points)
    mapping = Interface(grid, points, normals)
    impulse = u.new_tensor([[1, 2], [3, 4]])
    field = torch.randn(u.shape, dtype=u.dtype, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close((mapping.sample(field) * impulse).sum(), (mapping.spread(impulse) * field).sum())
    translated = Interface(grid, points + points.new_tensor([0.16, 0.18, 0.20]), normals)
    torch.testing.assert_close(translated.sample(field), mapping.sample(field))
    v = torch.zeros_like(points)
    v[0, :, 2] = -1
    mass = u.new_tensor([[1e-4, 2e-4], [3e-4, 4e-4]])
    air, w, force, slip = exchange(grid, u, points, v, normals, 1 / mass)
    assert slip.abs().max() < 1e-10
    assert grid.divergence(air).abs().max() < 1e-10
    assert 0 < air[0].norm() and air[1].norm() == 0
    torch.testing.assert_close((w - v) * mass[..., None], force)
    torch.testing.assert_close(grid.cell_mass * air.sum((2, 3, 4)), -force.sum(1), atol=1e-14, rtol=1e-11)
    assert (
        grid.cell_mass * air.square().sum() + (w.square() * mass[..., None]).sum()
        < (v.square() * mass[..., None]).sum()
    )


def test_peskin3_bounded_near_wall_adjoint_and_no_penetration():
    grid = make_grid(tolerance=1e-10, interface_kernel="peskin3", boundaries=("open",) * 6)
    # Place one sample within half a cell of the lower boundary so the 3-point stencil clamps.
    points = grid.velocity.new_tensor([[[-0.148, -0.148, 0.202], [-0.07, -0.06, 0.30]]]).expand(2, -1, -1)
    normals = grid.velocity.new_tensor([[[0.0, 0.0, 1.0], [0.0, 0.6, 0.8]]]).expand_as(points)
    mapping = Interface(grid, points, normals)
    impulse = grid.velocity.new_tensor([[1.0, 2.0], [3.0, 4.0]])
    field = torch.randn(grid.velocity.shape, dtype=grid.velocity.dtype, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close((mapping.sample(field) * impulse).sum(), (mapping.spread(impulse) * field).sum())
    v = torch.zeros_like(points)
    v[0, :, 2] = -0.5
    mass = grid.velocity.new_tensor([[1e-4, 2e-4], [3e-4, 4e-4]])
    air, w, force, slip = exchange(grid, grid.velocity, points, v, normals, 1 / mass)
    assert slip.abs().max() < 1e-10
    assert grid.divergence(air).abs().max() < 1e-10
    torch.testing.assert_close((w - v) * mass[..., None], force)


def test_options_reject_unsupported_configurations():
    with pytest.raises(gs.GenesisException, match="backward_euler"):
        MochiOptions(aero=AeroOptions(), integrator="bdf2")
    with pytest.raises(gs.GenesisException, match="use_sleeping"):
        MochiOptions(aero=AeroOptions(), use_sleeping=True)
    with pytest.raises(ValueError):
        AeroOptions(wind=(0, 0, float("inf")))
    with pytest.raises(ValueError):
        AeroOptions(resolution=(3, 4, 4))
    with pytest.raises(ValueError):
        AeroOptions(check_interval=-1)


def test_fixed_iteration_and_single_subcycle_parity():
    grid_early = make_grid(tolerance=1e-10, check_interval=4)
    grid_fixed = make_grid(tolerance=1e-10, check_interval=0, max_subcycles=1)
    u = grid_early.velocity
    points = u.new_tensor([[[-0.15, -0.15, 0.2], [-0.127, -0.151, 0.219]]]).expand(2, -1, -1)
    normals = u.new_tensor([[[0, 0, 1], [0, 0.6, 0.8]]]).expand_as(points)
    v = torch.zeros_like(points)
    v[0, :, 2] = -1
    inv_mass = 1 / u.new_tensor([[1e-4, 2e-4], [3e-4, 4e-4]])
    a0, w0, f0, s0 = exchange(grid_early, u, points, v, normals, inv_mass)
    a1, w1, f1, s1 = exchange(grid_fixed, u, points, v, normals, inv_mass)
    for actual, expected in zip((a1, w1, f1, s1), (a0, w0, f0, s0)):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="CFL"):
        grid_fixed.velocity.fill_(10.0)
        grid_fixed.advance(1.0)
    grid_fixed.velocity[0, 0, 0, 0, 0] = float("nan")
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        grid_fixed.advance(0.001)


@pytest.mark.parametrize("transport", ["donor", "muscl", "particles", "flowmap"])
@pytest.mark.parametrize("kernel", ["linear", "peskin3"])
@pytest.mark.parametrize(
    "boundaries,inlet",
    [
        (None, (0.0, 0.0, 0.0)),
        (("inlet", "open", "wall", "wall", "wall", "wall"), (1.0, 0.0, 0.0)),
    ],
)
def test_single_subcycle_and_fixed_pcg_are_sync_free(count_cuda_syncs, transport, kernel, boundaries, inlet):
    opts = AeroOptions(
        resolution=(8, 8, 8),
        spacing=0.02,
        origin=(-0.15, -0.15, 0.2),
        transport=transport,
        interface_kernel=kernel,
        boundaries=boundaries,
        inlet_velocity=inlet,
        max_subcycles=1,
        check_interval=0,
        iterations=8,
    )
    grid = MACGrid(opts, 2, device="cuda", dtype=torch.float32)
    points = grid.velocity.new_tensor([[[-0.07, -0.07, 0.28], [-0.05, -0.05, 0.28]]]).expand(2, -1, -1)
    normals = grid.velocity.new_tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]]).expand_as(points)
    v = grid.velocity.new_zeros((2, 4, 3))
    inv_mass = grid.velocity.new_ones((2, 4))
    faces = torch.tensor([[0, 1, 2], [1, 2, 3]], device="cuda")
    # Warm up cuFFT / cuBLAS handles before measuring syncs.
    grid._advance(0.002)
    _exchange(grid, grid.velocity, points[:, :1], v[:, :1], normals[:, :1], inv_mass[:, :1], check_bounds=False)
    _exchange(grid, grid.velocity, points, v, normals, inv_mass, faces, check_bounds=False)
    assert count_cuda_syncs(lambda: grid._advance(0.002)) == 0
    assert (
        count_cuda_syncs(
            lambda: _exchange(
                grid, grid.velocity, points[:, :1], v[:, :1], normals[:, :1], inv_mass[:, :1], check_bounds=False
            )
        )
        == 0
    )
    assert (
        count_cuda_syncs(
            lambda: _exchange(grid, grid.velocity, points, v, normals, inv_mass, faces, check_bounds=False)
        )
        == 0
    )
