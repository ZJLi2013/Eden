"""Wall exchange, periodic particle transport and affine remapping checks."""

import pytest
import torch

from eden.engine.solvers.aero import AeroOptions
from eden.engine.solvers.aero.air import MACGrid
from eden.engine.solvers.aero.coupling import ShellMap, exchange
from eden.engine.solvers.aero.rigid import project_bodies


def test_centroid_work_moment_and_off_diagonal_mobility():
    vertices = torch.tensor([[[0.0, 0, 0], [2, 0, 0], [0, 1, 0], [2, 1, 1]]], dtype=torch.float64)
    faces = torch.tensor([[0, 1, 2], [2, 1, 3]])
    triangles = vertices[:, faces]
    a, b, c = triangles.unbind(2)
    n = torch.nn.functional.normalize(torch.linalg.cross(b - a, c - a), dim=-1)
    inv = vertices.new_tensor([[0, 2, 3, 4]])
    shell = ShellMap(n, inv, faces)
    p = vertices.new_tensor([[0.1, -0.2]])
    v = vertices.new_tensor([[[1, 3, 2], [2, 4, 2], [3, 1, 5], [1, 1, 2]]])
    force = shell.impulse(p)
    face_force = n * p.unsqueeze(-1)
    torch.testing.assert_close((force * v).sum(), (shell.speed(v) * p).sum())
    torch.testing.assert_close(force.sum(1), face_force.sum(1))
    torch.testing.assert_close(
        torch.linalg.cross(vertices, force).sum(1), torch.linalg.cross(triangles.mean(2), face_force).sum(1)
    )
    eye = torch.eye(2, dtype=v.dtype)
    matrix = torch.stack([shell.mobility(row[None])[0] for row in eye])
    assert matrix[0, 1] > 0
    torch.testing.assert_close(matrix, matrix.T)
    torch.testing.assert_close(matrix.diag(), shell.diagonal[0])


@pytest.mark.parametrize("mixed", [False, True])
def test_centroid_projection(mixed):
    grid = MACGrid(
        AeroOptions(resolution=(10, 9, 8), origin=(0, 0, 0), spacing=0.1, tolerance=1e-10),
        1,
        device="cpu",
        dtype=torch.float64,
    )
    u = grid.velocity
    p = u.new_tensor([[[0.3, 0.4, 0.4], [0.6, 0.5, 0.4]]])
    n = u.new_tensor([[[0, 0, 1], [0, 0, 1]]])
    faces = torch.tensor([[0, 1, 2], [1, 2, 3]])
    v = u.new_zeros(1, 4, 3)
    v[0, 1:, 2] = 0.5
    inv = u.new_tensor([[0.0, 1, 2, 3]])
    if mixed:
        blocks = [(u.new_ones(1, 1, 1), u.new_ones(1, 1, 1), u.new_zeros(1, 1))]
        air, projected, impulse, slip = project_bodies(
            grid, u, torch.cat((p[:, :1] + 0.1, p), 1), torch.cat((n[:, :1], n), 1), blocks, shell=(v, inv), faces=faces
        )
        w = projected[-1]
    else:
        air, w, impulse, slip = exchange(grid, u, p, v, n, inv, faces)
    assert slip.shape == (1, 2 + int(mixed))
    assert slip.abs().max() < 1e-10
    assert not w[0, 0].any()
    torch.testing.assert_close(w - v, impulse[:, -4:] * inv.unsqueeze(-1))
    torch.testing.assert_close(air.sum((2, 3, 4)) * grid.cell_mass, -impulse.sum(1), atol=1e-12, rtol=1e-8)


@pytest.mark.parametrize("boundary", [None, ("open",) * 6])
def test_particle_repeatability_and_partial_reset(boundary):
    opt = AeroOptions(resolution=(9, 8, 7), spacing=0.02, transport="particles", boundaries=boundary)
    g = MACGrid(opt, 2, device="cpu", dtype=torch.float64)
    g.velocity = g.project(
        torch.randn(g.velocity.shape, dtype=g.velocity.dtype, generator=torch.Generator().manual_seed(14))
    )
    g.velocity[0] *= 0.01
    start = g.velocity.clone()
    first = g.advance(0.004)
    torch.testing.assert_close(start, g.velocity)
    assert g.divergence(first).abs().max() < 1e-10
    g.reset([1])
    second = g.advance(0.004)
    torch.testing.assert_close(first[0], second[0], atol=1e-12, rtol=0)
    assert not second[1].any()


def test_open_corner_has_one_mass_deficit():
    grid = MACGrid(
        AeroOptions(resolution=(6, 6, 6), spacing=1, transport="particles", boundaries=("open",) * 6),
        1,
        device="cpu",
        dtype=torch.float64,
    )
    particles = grid.particles
    field = torch.ones_like(particles.component(grid.velocity, 0))
    delta = torch.full_like(particles.faces[0], 0.1)
    result = particles.deposit(field, delta, 0, 0.0)
    torch.testing.assert_close(result[0, 0, 0, 0], field.new_tensor(0.9**3))
    torch.testing.assert_close(result[0, 1:, 1:, 1:], field[0, 1:, 1:, 1:])


def test_periodic_particle_momentum_and_budget():
    grid = MACGrid(
        AeroOptions(resolution=(7, 8, 9), spacing=0.1, transport="particles", max_subcycles=2),
        2,
        device="cpu",
        dtype=torch.float64,
    )
    grid.velocity = grid.project(
        torch.randn(grid.velocity.shape, dtype=grid.velocity.dtype, generator=torch.Generator().manual_seed(23))
    )
    torch.testing.assert_close(grid.advance(0.002).sum((2, 3, 4)), grid.velocity.sum((2, 3, 4)))
    with pytest.raises(RuntimeError, match="CFL"):
        grid.advance(1.0)


@pytest.mark.parametrize("boundary", [None, ("open",) * 6])
@pytest.mark.parametrize("max_subcycles", [1, 4])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_particle_nonfinite_velocity_raises_cleanly(boundary, max_subcycles, bad):
    grid = MACGrid(
        AeroOptions(
            resolution=(6, 6, 6),
            spacing=0.05,
            transport="particles",
            boundaries=boundary,
            max_subcycles=max_subcycles,
        ),
        2,
        device="cpu",
        dtype=torch.float64,
    )
    grid.velocity[0, 0, 1, 1, 1] = bad
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        grid.advance(0.002)


def test_particles_and_centroid_float32():
    for boundaries, inlet in (
        (None, (0.0, 0.0, 0.0)),
        (("inlet", "open", "wall", "wall", "wall", "wall"), (0.5, 0.0, 0.0)),
    ):
        grid = MACGrid(
            AeroOptions(
                resolution=(8, 8, 8),
                spacing=0.05,
                origin=(0.0, 0.0, 0.0),
                transport="particles",
                boundaries=boundaries,
                inlet_velocity=inlet,
                tolerance=1e-5,
            ),
            2,
            device="cpu",
            dtype=torch.float32,
        )
        u = grid.advance(0.004)
        assert torch.isfinite(u).all()
        assert grid.divergence(u).abs().max() < 1e-5
    grid = MACGrid(
        AeroOptions(resolution=(8, 8, 8), origin=(0, 0, 0), spacing=0.1, tolerance=1e-5),
        1,
        device="cpu",
        dtype=torch.float32,
    )
    u = grid.velocity
    p = u.new_tensor([[[0.3, 0.4, 0.4], [0.5, 0.5, 0.4]]])
    n = u.new_tensor([[[0, 0, 1], [0, 0, 1]]])
    faces = torch.tensor([[0, 1, 2], [1, 2, 3]])
    v = u.new_zeros(1, 4, 3)
    v[0, 1:, 2] = 0.5
    inv = u.new_tensor([[0.0, 1, 2, 3]])
    air, w, impulse, slip = exchange(grid, u, p, v, n, inv, faces)
    assert slip.abs().max() < 1e-5
    assert grid.divergence(air).abs().max() < 1e-5
    torch.testing.assert_close(w - v, impulse * inv.unsqueeze(-1), atol=1e-5, rtol=1e-5)


def _qd_device(dtype: torch.dtype) -> str:
    from eden.engine.solvers.aero._kernels import can_use_quadrants

    if torch.cuda.is_available() and can_use_quadrants(torch.empty(0, device="cuda", dtype=dtype)):
        return "cuda"
    if can_use_quadrants(torch.empty(0, device="cpu", dtype=dtype)):
        return "cpu"
    pytest.skip("Quadrants not initialized on a matching device")


@pytest.mark.parametrize(
    "boundaries,inlet",
    [
        (None, (0.0, 0.0, 0.0)),
        (("inlet", "open", "open", "inlet", "inlet", "wall"), (1.1, -0.3, 0.2)),
        (("open", "inlet", "inlet", "wall", "open", "inlet"), (-0.8, 0.4, -0.5)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_quadrants_deposit_and_diffuse_match_torch(boundaries, inlet, dtype, monkeypatch):
    import eden.engine.solvers.aero.particles as particles_mod
    from eden.engine.solvers.aero._kernels import qd_deposit, qd_diffuse

    device = _qd_device(dtype)
    opts = AeroOptions(
        resolution=(12, 10, 9),
        spacing=0.02,
        origin=(-0.12, -0.10, -0.09),
        boundaries=boundaries,
        inlet_velocity=inlet,
        wind=(0.3, -0.2, 0.1),
        viscosity=2e-3,
        transport="particles",
    )
    g = MACGrid(opts, 3, device=device, dtype=dtype)
    assert g.particles is not None
    gen = torch.Generator().manual_seed(77)
    u = torch.randn(g.velocity.shape, dtype=dtype, generator=gen).to(device)
    diff = torch.tensor([0.02, 0.05, 0.0], dtype=dtype, device=device)
    atol = 1e-12 if dtype == torch.float64 else 1e-5
    rtol = 1e-12 if dtype == torch.float64 else 1e-5
    for i in range(3):
        f = g.particles.component(u, i)
        # Multi-cell positive and negative displacements exercise boundary exits and periodic wrap.
        delta = (torch.randn((3, f[0].numel(), 3), dtype=dtype, generator=gen) * 2.2).to(device)
        mass_ref, res_ref = g.particles._deposit_torch(f, delta, i)
        inlet_val = g.box.inlet[i] if g.box is not None else 0.0
        mass_qd, mom_qd = qd_deposit(
            f,
            delta,
            periodic=g.box is None,
            inlet_flags=g.particles._inlet_flags,
            inlet_val=inlet_val,
        )
        res_qd = mom_qd / mass_qd.clamp_min(1e-12)
        torch.testing.assert_close(mass_qd, mass_ref, atol=atol, rtol=rtol)
        torch.testing.assert_close(res_qd, res_ref, atol=atol, rtol=rtol)
        monkeypatch.setattr(particles_mod, "can_use_quadrants", lambda *_: False)
        diff_ref = g.particles._diffuse(res_ref, i, diff.view(-1, 1, 1, 1))
        monkeypatch.undo()
        diff_qd = qd_diffuse(
            res_qd,
            diff,
            periodic=g.box is None,
            inlet_flags=g.particles._inlet_flags,
            inlet_val=inlet_val,
        )
        torch.testing.assert_close(diff_qd, diff_ref, atol=atol, rtol=rtol)
        # Scalar diffusion with batch > 1 must also match without reading the dummy coefficient array.
        monkeypatch.setattr(particles_mod, "can_use_quadrants", lambda *_: False)
        diff_scalar_ref = g.particles._diffuse(res_ref, i, 0.03)
        monkeypatch.undo()
        diff_scalar_qd = qd_diffuse(
            res_qd,
            0.03,
            periodic=g.box is None,
            inlet_flags=g.particles._inlet_flags,
            inlet_val=inlet_val,
        )
        torch.testing.assert_close(diff_scalar_qd, diff_scalar_ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("transport", ["particles", "flowmap"])
@pytest.mark.parametrize("boundaries", [None, ("inlet", "open", "open", "wall", "wall", "open")])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_quadrants_full_transport_matches_torch(transport, boundaries, dtype, monkeypatch):
    import eden.engine.solvers.aero.particles as particles_mod

    device = _qd_device(dtype)
    inlet = (1.1, -0.3, 0.2) if boundaries is not None else (0.0, 0.0, 0.0)
    opts = AeroOptions(
        resolution=(12, 10, 9),
        spacing=0.05,
        origin=(-0.3, -0.25, -0.225),
        boundaries=boundaries,
        inlet_velocity=inlet,
        wind=(0.3, -0.2, 0.1),
        viscosity=2e-3,
        transport=transport,
    )
    g_ref = MACGrid(opts, 3, device=device, dtype=dtype)
    g_qd = MACGrid(opts, 3, device=device, dtype=dtype)
    gen = torch.Generator().manual_seed(99)
    u0 = g_ref.project(torch.randn(g_ref.velocity.shape, dtype=dtype, generator=gen).to(device) * 0.5)
    g_ref.velocity.copy_(u0)
    g_qd.velocity.copy_(u0)
    for _ in range(4):
        g_qd.commit(g_qd.advance(0.01))
    monkeypatch.setattr(particles_mod, "can_use_quadrants", lambda *_: False)
    for _ in range(4):
        g_ref.commit(g_ref.advance(0.01))
    atol = 1e-11 if dtype == torch.float64 else 1e-4
    rtol = 1e-11 if dtype == torch.float64 else 1e-4
    torch.testing.assert_close(g_qd.velocity, g_ref.velocity, atol=atol, rtol=rtol)


@pytest.mark.parametrize("boundaries", [None, ("open",) * 6])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_quadrants_nonfinite_and_huge_finite_displacements_safe(boundaries, dtype):
    from eden.engine.solvers.aero._kernels import (
        can_use_quadrants,
        qd_advect_deposit,
        qd_deposit,
        qd_diffuse,
        qd_sample_scalar,
        qd_sample_vec3,
    )

    device = _qd_device(dtype)
    assert not can_use_quadrants(torch.empty(0, device=device, dtype=torch.float16))
    assert not can_use_quadrants(torch.empty(0, device=device, dtype=torch.int64))
    assert not can_use_quadrants(torch.zeros(1, device=device, dtype=dtype, requires_grad=True))
    assert not can_use_quadrants(
        torch.zeros(1, device=device, dtype=torch.float32),
        torch.zeros(1, device=device, dtype=torch.float64),
    )
    opts = AeroOptions(
        resolution=(8, 8, 8),
        spacing=0.05,
        origin=(0.0, 0.0, 0.0),
        boundaries=boundaries,
        transport="particles",
        max_subcycles=1,
    )
    g = MACGrid(opts, 2, device=device, dtype=dtype)
    assert g.particles is not None
    f = g.particles.component(g.velocity, 0)
    n = f[0].numel()
    # Huge finite displacements (> 2^23 in FP32) must stay non-negative (0 mass on open exit, conserved on periodic).
    delta = torch.zeros((2, n, 3), device=device, dtype=dtype)
    delta[0, 0, :] = 1e10
    delta[0, 1, :] = -1e10
    mass_fin, mom_fin = qd_deposit(
        f,
        delta,
        periodic=boundaries is None,
        inlet_flags=g.particles._inlet_flags,
        inlet_val=0.0,
    )
    if device == "cuda":
        torch.cuda.synchronize()
    assert mass_fin.shape == f.shape and mom_fin.shape == f.shape
    assert torch.isfinite(mass_fin).all() and (mass_fin >= 0).all()
    if boundaries is None:
        torch.testing.assert_close(mass_fin[0].sum(), mass_fin.new_tensor(float(n)))
    else:
        torch.testing.assert_close(mass_fin[0].sum(), mass_fin.new_tensor(float(n - 2)))
    # NaN / +-Inf displacements must each independently propagate nonfinite values without OOB access.
    delta_bad = torch.zeros((2, n, 3), device=device, dtype=dtype)
    delta_bad[0, 0, :] = float("nan")
    delta_bad[1, 0, :] = float("inf")
    mass_bad, _ = qd_deposit(
        f,
        delta_bad,
        periodic=boundaries is None,
        inlet_flags=g.particles._inlet_flags,
        inlet_val=0.0,
    )
    if device == "cuda":
        torch.cuda.synchronize()
    assert not torch.isfinite(mass_bad[0]).all()
    assert not torch.isfinite(mass_bad[1]).all()
    # Huge finite sampling coordinates must clamp/wrap to valid field values (not return 1e10),
    # while nonfinite coordinates still propagate nonfinite samples.
    u_const = torch.full_like(g.velocity, 2.5)
    pts_huge = torch.tensor([[[1e10, 0.5, 0.5], [-1e10, 0.5, 0.5]]] * 2, device=device, dtype=dtype)
    sampled_huge = qd_sample_vec3(u_const, pts_huge, opts.resolution, periodic=boundaries is None)
    torch.testing.assert_close(sampled_huge, torch.full_like(sampled_huge, 2.5))
    pts_bad = torch.tensor([[[float("nan"), 0.5, 0.5], [float("inf"), 0.5, 0.5]]] * 2, device=device, dtype=dtype)
    sampled_bad = qd_sample_vec3(u_const, pts_bad, opts.resolution, periodic=boundaries is None)
    assert not torch.isfinite(sampled_bad).any()
    with pytest.raises(ValueError, match="points shape"):
        qd_sample_scalar(f, torch.zeros((2, 3, 3), device=device, dtype=dtype), 0, periodic=boundaries is None)
    with pytest.raises(ValueError, match="delta shape"):
        qd_deposit(
            f,
            torch.zeros((2, 3, 3), device=device, dtype=dtype),
            periodic=boundaries is None,
            inlet_flags=g.particles._inlet_flags,
            inlet_val=0.0,
        )
    with pytest.raises(ValueError, match="courant"):
        qd_advect_deposit(
            g.velocity,
            torch.zeros(1, device=device, dtype=dtype),
            0,
            opts.resolution,
            periodic=boundaries is None,
            inlet_flags=g.particles._inlet_flags,
            inlet_val=0.0,
        )
    with pytest.raises(ValueError, match="diffusion"):
        qd_diffuse(
            f,
            torch.zeros(1, device=device, dtype=dtype),
            periodic=boundaries is None,
            inlet_flags=g.particles._inlet_flags,
            inlet_val=0.0,
        )
    for bad in (float("nan"), float("inf")):
        g.reset(slice(None))
        g.velocity[0, 0, 1, 1, 1] = bad
        with pytest.raises(FloatingPointError, match="Nonfinite"):
            g.advance(0.002)


@pytest.mark.parametrize("boundaries", [None, ("open",) * 6])
@pytest.mark.parametrize("centroid", [False, True])
def test_exchange_mixed_dtype_and_autograd(boundaries, centroid):
    # 1. Mixed dtype: FP32 air grid with FP64 shell inputs must promote cleanly without scatter_add_ mismatch.
    g32 = MACGrid(
        AeroOptions(resolution=(8, 8, 8), origin=(0, 0, 0), spacing=0.1, boundaries=boundaries, tolerance=1e-5),
        1,
        device="cpu",
        dtype=torch.float32,
    )
    faces = torch.tensor([[0, 1, 2], [1, 2, 3]]) if centroid else None
    p64 = torch.tensor([[[0.3, 0.4, 0.4], [0.5, 0.5, 0.4]]], dtype=torch.float64)
    n64 = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]], dtype=torch.float64)
    v64 = torch.zeros((1, 4 if centroid else 2, 3), dtype=torch.float64)
    v64[..., 2] = 0.5
    inv64 = torch.ones((1, 4 if centroid else 2), dtype=torch.float64)
    air, w, impulse, slip = exchange(g32, g32.velocity, p64, v64, n64, inv64, faces)
    assert air.dtype == torch.float64 and w.dtype == torch.float64 and impulse.dtype == torch.float64
    assert slip.abs().max() < 1e-5

    # 1b. Mixed dtype when only inverse_mass is FP64 (air/points/normals/velocity remain FP32).
    p32 = p64.to(torch.float32)
    n32 = n64.to(torch.float32)
    v32 = v64.to(torch.float32)
    air_im, w_im, impulse_im, slip_im = exchange(g32, g32.velocity, p32, v32, n32, inv64, faces)
    assert air_im.dtype == torch.float64 and w_im.dtype == torch.float64 and impulse_im.dtype == torch.float64
    assert slip_im.abs().max() < 1e-5

    # 2. Autograd: standalone exchange() must preserve gradients through shell velocity.
    g64 = MACGrid(
        AeroOptions(resolution=(8, 8, 8), origin=(0, 0, 0), spacing=0.1, boundaries=boundaries, tolerance=1e-8),
        1,
        device="cpu",
        dtype=torch.float64,
    )
    v_req = v64.clone().requires_grad_(True)
    air_g, w_g, impulse_g, _ = exchange(g64, g64.velocity, p64, v_req, n64, inv64, faces)
    loss = air_g.square().sum() + w_g.square().sum() + impulse_g.square().sum()
    loss.backward()
    assert v_req.grad is not None and torch.isfinite(v_req.grad).all() and v_req.grad.abs().max() > 0


@pytest.mark.parametrize("transport", ["donor", "muscl", "particles", "flowmap"])
def test_transport_preserves_autograd_with_quadrants(transport):
    opts = AeroOptions(
        resolution=(6, 6, 6),
        origin=(0.0, 0.0, 0.0),
        spacing=0.1,
        boundaries=("open",) * 6,
        viscosity=1e-3,
        transport=transport,
    )
    g = MACGrid(opts, 1, device="cpu", dtype=torch.float64)
    u = torch.randn_like(g.velocity, requires_grad=True)
    if transport in ("donor", "muscl"):
        assert g.box is not None
        out = g.box.transport(u, opts.viscosity)
    else:
        assert g.particles is not None
        if g.maps is not None:
            g.maps.pending = g.maps.state
        out = g.particles.transport(u, torch.tensor([0.1], dtype=torch.float64), opts.viscosity / opts.spacing)
    assert out.requires_grad
    out.square().sum().backward()
    assert u.grad is not None and torch.isfinite(u.grad).all() and u.grad.abs().max() > 0
