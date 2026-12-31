"""Fixed-plate reaction forces on independent periodic grids."""

import numpy as np
import pytest

from examples.recipes.physics.aero_wind_tunnel import DT, simulate


def test_wind_tunnel_force_balance():
    data = simulate("cpu", 4, 2.0, angles=(0, 25, -25))
    force = data["force"]
    np.testing.assert_allclose(force[:, 0], 0, atol=1e-10)
    assert force[-1, 1, 0] > 0 and force[-1, 1, 2] > 0
    np.testing.assert_allclose(force[:, 1], force[:, 2] * [1, 1, -1], atol=1e-9)
    # The plate receives the momentum removed from the driven air.
    mass = 1.2 * 1.2 * 0.4 * 0.4
    change = data["mean_velocity"][:, :1] - data["mean_velocity"]
    np.testing.assert_allclose(force * DT, mass * change, atol=1e-11)
    assert data["slip"].max() <= 1e-6
    assert data["divergence"].max() < 1e-10


def test_tunnel_replay():
    from examples.recipes.physics._aero_video import tracer_paths, tunnel_frame

    data = simulate("cpu", 2, 2.0)
    paths = tracer_paths(data)
    # Tracers on the zero-incidence grid follow the uniform ramp in +x.
    displacement = np.trapezoid(data["mean_velocity"][:, 0, 0], data["time"]) / data["dx"]
    nx = data["air"].shape[-2]
    error = paths[-1, 0, ..., 0] - paths[0, 0, ..., 0] - displacement
    np.testing.assert_allclose((error + nx / 2) % nx - nx / 2, 0, atol=1e-5)
    assert tunnel_frame(data, paths, 2).size == (1920, 1080)


@pytest.mark.parametrize("model", ["plane", "airplane", "dragon", "duck"])
def test_model_reaction_and_tracers(model):
    from examples.recipes.physics._aero_video import model_frame
    from examples.recipes.physics.aero_wind_tunnel import simulate_model

    data = simulate_model("cpu", 5, 2.0, model)
    np.testing.assert_allclose(np.linalg.norm(data["normals"], axis=1), 1)
    assert data["force"][-1, 0, 0] > 0
    assert data["slip"].max() < 1e-6
    assert data["divergence"].max() < 1e-10
    # Uniform driving supplies only x momentum. Check all three reaction components.
    target = np.zeros_like(data["mean_velocity"])
    target[:, 0, 0] = 1 - np.cos(np.pi * np.arange(6) / 40)
    mass = 1.2 * 0.96 * 0.56 * 0.4
    np.testing.assert_allclose(data["force"] * DT, mass * (target - data["mean_velocity"]), atol=1e-11)
    smoke = data["smoke"]
    assert np.isfinite(smoke).all()
    assert np.mean(smoke[-1, :, 0] > smoke[0, :, 0]) > 0.1
    assert model_frame(data, 5).size == (1920, 1080)


@pytest.mark.parametrize("model,extent", [("airplane", 0.43), ("dragon", 0.32), ("duck", 0.265)])
def test_genesis_mesh_and_texture(model, extent):
    from examples.recipes.physics._tunnel_models import tunnel_model

    points, normals, visual = tunnel_model(model, 0.01)
    triangles = visual["triangles"]
    assert visual["uv"].shape == (*triangles.shape[:2], 2)
    assert visual["texture"].shape[2] == 3
    assert np.ptp(visual["texture"]) > 0
    low, high = triangles.min((0, 1)), triangles.max((0, 1))
    np.testing.assert_allclose(low + high, 0, atol=1e-12)
    assert (high - low).max() == pytest.approx(extent)
    assert np.all((low - 1e-12 <= points) & (points <= high + 1e-12))
    assert points.shape == normals.shape


def test_smoke_visibility():
    from examples.recipes.physics._aero_video import smoke_layer

    pixels = np.zeros((128, 128, 3), dtype=np.uint8)
    depth = np.zeros((128, 128))
    smoke_layer(pixels, np.array([[64.0, 64.0, -1.0]]), depth, 2)
    assert not pixels.any()
    smoke_layer(pixels, np.tile([64.0, 64.0, 1.0], (64, 1)), depth, 2)
    assert 0 < pixels[64, 75, 2] < pixels[64, 64, 2] < 255


def test_legacy_streakline_replay():
    from examples.recipes.physics._aero_video import model_frame
    from examples.recipes.physics.aero_wind_tunnel import simulate_model

    data = simulate_model("cpu", 4, 2.0, "plane")
    del data["smoke"]
    data["tracers"] = np.zeros((5, 2, 99, 3))
    data["tracers"][4, :, :, 0] = np.array([[-0.32], [-0.36]])
    assert model_frame(data, 4).size == (1920, 1080)


def test_smoke_feed_repeats_even_with_stalled_particles():
    import torch

    from eden.engine.solvers.aero import AeroOptions
    from eden.engine.solvers.aero.air import MACGrid
    from examples.recipes.physics.aero_wind_tunnel import FEED_LENGTH, advance_tracers

    options = AeroOptions(resolution=(8, 8, 8), spacing=0.12, origin=(-0.48, -0.48, -0.48))
    grid = MACGrid(options, 1, device="cpu", dtype=torch.float64)
    seeds = grid.velocity.new_tensor([[-0.482, 0.01, 0.02], [-0.490, 0, 0]])
    stalled = torch.zeros_like(seeds)
    for cycle in range(3):
        travel = cycle * FEED_LENGTH + 2 * DT
        markers = advance_tracers(grid, stalled, 2.0, seeds, travel)
        torch.testing.assert_close(markers[0], seeds.new_tensor([-0.478, 0.01, 0.02]))
        torch.testing.assert_close(markers[1], stalled[1])


def test_advance_tracers_respects_shifted_origin():
    import torch

    from eden.engine.solvers.aero import AeroOptions
    from eden.engine.solvers.aero.air import MACGrid
    from examples.recipes.physics.aero_wind_tunnel import advance_tracers

    options = AeroOptions(resolution=(8, 8, 8), spacing=0.1, origin=(1.0, 2.0, 3.0), wind=(2.0, 0.0, 0.0))
    grid = MACGrid(options, 1, device="cpu", dtype=torch.float64)
    seeds = grid.velocity.new_tensor([[0.5, 2.4, 3.4]])
    markers = grid.velocity.new_tensor([[1.4, 2.4, 3.4]])
    moved = advance_tracers(grid, markers, 2.0, seeds, travel=0.0)
    torch.testing.assert_close(moved[0], markers.new_tensor([1.4 + 2.0 * DT, 2.4, 3.4]))


def test_draw_tunnel_mesh_clamps_out_of_range_uvs():
    from examples.recipes.physics._aero_video import draw_tunnel_mesh

    pixels = np.zeros((16, 16, 3), dtype=np.uint8)
    triangles = np.array([[[2.0, 2.0, 1.0], [12.0, 2.0, 1.0], [2.0, 12.0, 1.0]]])
    uv = np.array([[[-0.5, -0.5], [1.5, 0.0], [0.0, 1.5]]])
    texture = np.full((4, 4, 3), 200, dtype=np.uint8)
    depth = draw_tunnel_mesh(
        pixels,
        triangles,
        np.empty((0, 3), dtype=np.uint8),
        uv,
        texture,
        np.array([1.0]),
        np.array([0.0]),
    )
    assert np.isfinite(depth[4, 4])
    assert (pixels[4, 4] == 200).all()
