"""Boundary flux, linear impulse projection and volume sources."""

import math

import numpy as np
import pytest
import torch

from eden.engine.solvers.aero import AeroOptions, AirSource
from eden.engine.solvers.aero.air import MACGrid
from eden.engine.solvers.aero.coupling import Interface, _exchange, exchange

OPEN = ("open", "open", "wall", "wall", "wall", "wall")


def grid(boundaries=OPEN, batch=2, dtype=torch.float64, **kw):
    options = AeroOptions(resolution=(10, 8, 7), spacing=0.02, origin=(-0.1, -0.08, -0.07), boundaries=boundaries, **kw)
    return MACGrid(options, batch, device="cpu", dtype=dtype)


@pytest.mark.parametrize("transport", ["donor", "muscl", "particles", "flowmap"])
@pytest.mark.parametrize("face", range(6))
def test_uniform_inlet(transport, face):
    faces = ["wall"] * 6
    faces[face] = "inlet"
    faces[face ^ 1] = "open"
    wind = [0.0] * 3
    wind[face // 2] = (-1) ** (face % 2) * 1.2
    g = grid(tuple(faces), inlet_velocity=tuple(wind), transport=transport)
    u = g.advance(0.022)
    for i in range(3):
        assert (g.box.component(u, i) - wind[i]).abs().max() < 1e-11
    assert g.divergence(u).abs().max() < 1e-11


@pytest.mark.parametrize("transport", ["donor", "muscl", "particles", "flowmap"])
def test_oblique_inlet_with_viscosity(transport):
    g = grid(
        ("inlet", "open", "open", "open", "wall", "wall"),
        inlet_velocity=(1.0, 0.5, 0.0),
        wind=(1.0, 0.5, 0.0),
        viscosity=1e-3,
        transport=transport,
    )
    u = g.advance(0.01)
    for i, expected in enumerate((1.0, 0.5, 0.0)):
        assert (g.box.component(u, i) - expected).abs().max() < 1e-12
    assert g.divergence(u).abs().max() < 1e-12


@pytest.mark.parametrize("transport", ["donor", "muscl", "particles", "flowmap"])
def test_wind_tunnel_oblique_inlet_startup(transport):
    g = grid(
        ("inlet", "open", "wall", "wall", "wall", "wall"),
        inlet_velocity=(1.0, 0.5, 0.0),
        wind=(0.0, 0.0, 0.0),
        viscosity=1e-3,
        transport=transport,
    )
    # Tangential inlet momentum must enter the tunnel even when starting from still air.
    for _ in range(2):
        g.commit(g.advance(0.02))
    uy = g.box.component(g.velocity, 1)
    assert uy[:, 0].mean() > 0.2
    assert g.divergence(g.velocity).abs().max() < 1e-11


def test_no_wrap_and_impulse_projection():
    g = grid(("inlet", *OPEN[1:]), inlet_velocity=(1, 0, 0))
    u = g.velocity
    v = torch.randn(u.shape, dtype=u.dtype, generator=torch.Generator().manual_seed(1))
    w = g.project(v)
    assert g.divergence(w).abs().max() < 1e-10
    assert abs(((v - w) * w).sum()) < 1e-10
    assert not w[:, 0, 0].any()
    torch.testing.assert_close(w, g.project(w))
    p = u.new_tensor([[[-0.099, 0, 0]]]).expand(2, 1, 3)
    n = u.new_tensor([0, 1, 0]).expand_as(p)
    field = torch.zeros_like(u)
    field[:, 1, -2] = 1
    assert not Interface(g, p, n).sample(field).any()
    assert not g.box.transport(field, 0.01)[:, 1, 0].any()
    # Adjoint identity holds even when multiple trilinear corners clamp to boundary faces.
    margin_points = u.new_tensor([[[-0.099, -0.079, -0.069], [0.099, 0.079, 0.069]]]).expand(2, -1, -1)
    margin_normals = u.new_tensor([[[0.6, 0.8, 0.0], [0.0, 0.6, 0.8]]]).expand_as(margin_points)
    mapping = Interface(g, margin_points, margin_normals)
    impulse = u.new_tensor([[1.0, -2.0], [3.0, 0.5]])
    rand_u = torch.randn(u.shape, dtype=u.dtype, generator=torch.Generator().manual_seed(2))
    torch.testing.assert_close((mapping.sample(rand_u) * impulse).sum(), (mapping.spread(impulse) * rand_u).sum())
    with pytest.raises(ValueError, match="inside"):
        Interface(g, p - 1, n)
    p_nan = p.clone()
    p_nan[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        Interface(g, p_nan, n)
    # Sync-free deferred check flags out-of-bounds and NaN without overflowing or crashing.
    _, _, _, _, ok_oob = _exchange(g, u, p + 1e20, torch.zeros_like(p), n, u.new_zeros(2, 1), check_bounds=False)
    assert ok_oob is not None and not ok_oob
    _, _, _, _, ok_nan = _exchange(g, u, p_nan, torch.zeros_like(p), n, u.new_zeros(2, 1), check_bounds=False)
    assert ok_nan is not None and not ok_nan
    n = u.new_tensor([1, 0, 0]).expand_as(p)
    air, _, _, slip = exchange(g, u, p + 0.04, torch.zeros_like(p), n, u.new_zeros(2, 1))
    assert slip.abs().max() < 1e-10
    assert g.divergence(air).abs().max() < 1e-10
    torch.testing.assert_close(air[:, 0, 0], u[:, 0, 0])


@pytest.mark.parametrize("kind,sign", [("fan", 0), ("jet", 1), ("suction", -1)])
def test_actuator_flux_and_partial_reset(kind, sign):
    s = AirSource(kind=kind, center=(0, 0, 0), radius=0.04, speed=1.6)
    g = grid(sources=(s,))
    initial = g.velocity.clone()
    g.velocity[1, 0, 4] += 5
    g.velocity.copy_(g.advance(0.01))
    ref = grid(batch=1, sources=(s,))
    torch.testing.assert_close(g.velocity[:1], ref.advance(0.01), atol=1e-12, rtol=0)
    vx = g.box.component(g.velocity, 0)
    flux = (vx[:, -1] - vx[:, 0]).sum((1, 2)) * g.dx**2
    assert (flux - sign * math.pi * s.radius**2 * s.speed).abs().max() < 1e-12
    assert (g.divergence(g.velocity) - g.target_divergence).abs().max() < 1e-10
    if kind == "fan":
        assert vx[0, 5, 4, 3] > 0
    saved = g.velocity[0].clone()
    for idx in ([1], 1, np.int64(1), torch.tensor(1)):
        g.velocity[1] = saved + 1
        g.reset(idx)
        torch.testing.assert_close(g.velocity[1], initial[1])
        torch.testing.assert_close(g.velocity[0], saved)
    g.set_sources([])
    assert g.divergence(g.advance(0.002)).abs().max() < 1e-10


def test_fan_boundary_symmetry_and_periodic_fan():
    # Symmetric fan placement half a cell from x- vs x+ must populate both boundary faces equally.
    lo = grid(batch=1, sources=(AirSource(kind="fan", center=(-0.09, 0, 0), radius=0.04, speed=2.0),))
    hi = grid(batch=1, sources=(AirSource(kind="fan", center=(0.09, 0, 0), radius=0.04, speed=2.0),))
    assert lo.rate is not None and hi.rate is not None
    assert lo.drive is not None and hi.drive is not None
    assert hi.rate[0, 0, -1, 4, 3] > 0
    torch.testing.assert_close(lo.rate[0, 0, 0], hi.rate[0, 0, -1])
    torch.testing.assert_close(lo.rate.sum(), hi.rate.sum())
    torch.testing.assert_close(lo.drive.sum(), hi.drive.sum())
    # Fans also work in periodic boxes with wraparound distance.
    periodic = grid(
        boundaries=None, batch=1, sources=(AirSource(kind="fan", center=(-0.09, 0, 0), radius=0.04, speed=2.0),)
    )
    u = periodic.advance(0.01)
    assert u[0, 0].max() > 0.1
    assert periodic.divergence(u).abs().max() < 1e-12


def test_float32_open_box_and_padding_isolation():
    g = grid(("inlet", *OPEN[1:]), batch=1, dtype=torch.float32, inlet_velocity=(1.0, 0, 0))
    # Corrupting an unused padding slice must not affect CFL or cause nonfinite errors.
    g.velocity[0, 0, :, -1, :] = float("nan")
    u = g.advance(0.005)
    assert torch.isfinite(u).all()
    assert g.divergence(u).abs().max() < 1e-5
    p = u.new_tensor([[[0.0, 0.0, 0.0]]])
    n = u.new_tensor([[[1.0, 0.0, 0.0]]])
    air, _, _, slip = exchange(g, u, p, torch.zeros_like(p), n, u.new_zeros(1, 1))
    assert slip.abs().max() < 1e-5
    assert g.divergence(air).abs().max() * g.dx < 1e-5


@pytest.mark.parametrize("transport", ["donor", "muscl", "particles", "flowmap"])
def test_moving_and_paired_sources_and_validation(transport):
    jet = AirSource(kind="jet", center=(-0.05, 0, 0), radius=0.03, speed=1)
    sink = AirSource(kind="suction", center=(0.05, 0, 0), radius=0.03, speed=1)
    g = grid(transport=transport)
    g.set_sources((jet, sink))
    d = g.divergence(g.advance(0.001))
    torch.testing.assert_close(d, g.target_divergence.expand_as(d), rtol=0, atol=1e-10)
    assert d[:, 2].mean() > 0 and d[:, 7].mean() < 0
    assert d.mean().abs() < 1e-12
    g.set_sources([jet.model_copy(update={"center": sink.center})])
    assert g.divergence(g.advance(0.001))[:, 7].mean() > 1
    with pytest.raises(TypeError, match="AirSource"):
        g.set_sources(["invalid"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="nonzero"):
        AirSource(kind="fan", center=(0, 0, 0), direction=(0, 0, 0), radius=0.03, speed=1)
    with pytest.raises(ValueError, match="open"):
        grid(None, sources=(jet,))
    with pytest.raises(ValueError, match="open"):
        grid(("wall",) * 6)
    with pytest.raises(ValueError, match="inlet"):
        grid(OPEN, inlet_velocity=(1, 0, 0))
    with pytest.raises(ValueError, match="into"):
        grid(("inlet", *OPEN[1:]), inlet_velocity=(-1, 0, 0))
    # Config-time source validation rejects bad radius and out-of-bounds center in AeroOptions.
    with pytest.raises(ValueError, match="radius"):
        AeroOptions(
            resolution=(10, 8, 7),
            spacing=0.02,
            origin=(-0.1, -0.08, -0.07),
            boundaries=OPEN,
            sources=(AirSource(kind="fan", center=(0, 0, 0), radius=0.01, speed=1),),
        )
    with pytest.raises(ValueError, match="outside"):
        AeroOptions(
            resolution=(10, 8, 7),
            spacing=0.02,
            origin=(-0.1, -0.08, -0.07),
            boundaries=OPEN,
            sources=(AirSource(kind="fan", center=(1.0, 0, 0), radius=0.04, speed=1),),
        )


@pytest.mark.parametrize("case", ["tunnel", "fan", "jet", "suction"])
def test_open_flow_recording(case):
    from examples.recipes.physics._open_flow_video import frames
    from examples.recipes.physics.aero_open_flow import simulate

    data = simulate(case, 2, "cpu")
    assert data["air"].shape == (2, 2, 64, 32)
    assert next(frames(data, case)).size == (1920, 1080)


def test_jet_and_suction_transport_consistency():
    # Lagrangian transports (particles/flowmap) solve Du/Dt = 0 and must match conservative
    # transports (donor/muscl) on jet relaxation speed and suction crossflow without runaway or drag.
    jet = AirSource(kind="jet", center=(0.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0), radius=0.04, speed=2.0)
    jet_peaks = {}
    for transport in ("donor", "muscl", "particles", "flowmap"):
        g = MACGrid(
            AeroOptions(
                resolution=(14, 10, 10),
                spacing=0.02,
                origin=(-0.14, -0.10, -0.10),
                boundaries=("open",) * 6,
                sources=(jet,),
                transport=transport,
            ),
            1,
            device="cpu",
            dtype=torch.float64,
        )
        for _ in range(20):
            g.commit(g.advance(0.005))
        jet_peaks[transport] = float(g.box.component(g.velocity, 0).max())
    for transport in ("particles", "flowmap"):
        assert abs(jet_peaks[transport] - jet_peaks["muscl"]) < 0.25
        assert jet_peaks[transport] < 2.4

    suction = AirSource(kind="suction", center=(0.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0), radius=0.04, speed=2.0)
    suction_center = {}
    for transport in ("donor", "muscl", "particles", "flowmap"):
        g = MACGrid(
            AeroOptions(
                resolution=(14, 10, 10),
                spacing=0.02,
                origin=(-0.14, -0.10, -0.10),
                boundaries=("inlet", "open", "wall", "wall", "wall", "wall"),
                inlet_velocity=(1.0, 0.0, 0.0),
                wind=(1.0, 0.0, 0.0),
                sources=(suction,),
                transport=transport,
            ),
            1,
            device="cpu",
            dtype=torch.float64,
        )
        for _ in range(20):
            g.commit(g.advance(0.005))
        vx = g.box.component(g.velocity, 0)
        suction_center[transport] = float(vx[0, 7, 5, 5])
        assert float(vx.min()) > 0.2
    for transport in ("particles", "flowmap"):
        assert abs(suction_center[transport] - suction_center["muscl"]) < 0.15

    # Overlapping oblique jet + suction must also agree across conservative and Lagrangian transports.
    oblique_jet = AirSource(kind="jet", center=(-0.02, 0.0, 0.0), direction=(1.0, 1.0, 0.0), radius=0.04, speed=2.0)
    pair_sink = AirSource(kind="suction", center=(0.02, 0.0, 0.0), direction=(1.0, 0.0, 0.0), radius=0.04, speed=1.5)
    pair_norms = {}
    for transport in ("donor", "muscl", "particles", "flowmap"):
        g = MACGrid(
            AeroOptions(
                resolution=(14, 10, 10),
                spacing=0.02,
                origin=(-0.14, -0.10, -0.10),
                boundaries=("open",) * 6,
                sources=(oblique_jet, pair_sink),
                transport=transport,
            ),
            1,
            device="cpu",
            dtype=torch.float64,
        )
        for _ in range(15):
            g.commit(g.advance(0.005))
        assert (g.divergence(g.velocity) - g.target_divergence).abs().max() < 1e-10
        pair_norms[transport] = float(g.velocity.norm())
    for transport in ("particles", "flowmap"):
        assert abs(pair_norms[transport] - pair_norms["muscl"]) / pair_norms["muscl"] < 0.15


@pytest.mark.parametrize("transport", ["donor", "muscl"])
@pytest.mark.parametrize(
    "boundaries,inlet_velocity",
    [
        (("inlet", "open", "open", "inlet", "inlet", "wall"), (1.2, -0.3, 0.4)),
        (("open", "inlet", "inlet", "wall", "open", "inlet"), (-1.1, 0.5, -0.3)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_quadrants_open_transport_matches_torch(transport, boundaries, inlet_velocity, dtype):
    from eden.engine.solvers.aero._kernels import can_use_quadrants, qd_open_transport

    device = "cuda" if torch.cuda.is_available() and can_use_quadrants(torch.empty(0, device="cuda")) else "cpu"
    if not can_use_quadrants(torch.empty(0, device=device, dtype=dtype)):
        pytest.skip("Quadrants not initialized on a matching device")
    opts = AeroOptions(
        resolution=(12, 10, 9),
        spacing=0.02,
        origin=(-0.12, -0.10, -0.09),
        boundaries=boundaries,
        inlet_velocity=inlet_velocity,
        wind=(0.4, -0.1, 0.2),
        viscosity=2e-3,
        transport=transport,
    )
    g = MACGrid(opts, 3, device=device, dtype=dtype)
    u = torch.randn(g.velocity.shape, dtype=dtype, generator=torch.Generator().manual_seed(42)).to(device)
    assert g.box is not None
    expected = g.box._transport_torch(u, opts.viscosity)
    actual = qd_open_transport(
        u,
        g.box.size,
        g.box.faces,
        g.box.inlet,
        g.box.wind,
        opts.viscosity / opts.spacing,
        muscl=g.box.muscl,
    )
    atol = 1e-12 if dtype == torch.float64 else 1e-5
    rtol = 1e-12 if dtype == torch.float64 else 1e-5
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
