"""Check benchmark measurements against prescribed motion in SI units."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from examples.recipes.physics._benchmark_video import frames
from examples.recipes.physics.aero_benchmarks import CASES, DT, RELEASE_DT, layers, measure, paper, trajectory, turns


def release(case):
    mesh, _ = paper(case)
    time = DT * np.arange(201)
    vertices = np.repeat(mesh.vertices[None], len(time), axis=0)
    return dict(
        time=time,
        vertices=np.asarray(vertices),
        faces=mesh.faces,
        density=0.08 * layers(mesh.vertices, mesh.faces, np.deg2rad(5))
        if case == "plane"
        else np.ones(len(mesh.faces)),
        velocity=np.zeros_like(vertices),
        contact=time > 0.25,
    )


@pytest.mark.parametrize("case", CASES)
def test_release_and_render(case):
    data = release(case)
    center, _ = trajectory(data)
    np.testing.assert_allclose(center[0], [0, 0, {"plane": 0.9375, "landing": 0.2}.get(case, 1.5)], atol=1e-10)
    assert next(frames(case, data)).size == (1920, 1080)
    # Degenerate triangles must not produce NaN shading during video rendering.
    collapsed = dict(data, vertices=data["vertices"].copy())
    collapsed["vertices"][0, data["faces"][0, 1]] = collapsed["vertices"][0, data["faces"][0, 0]]
    assert next(frames(case, collapsed)).size == (1920, 1080)


def test_glide_and_landing():
    plane = release("plane")
    assert measure("plane", plane)["glide_ratio"] is None
    plane["vertices"] += plane["time"][:, None, None] * [3, 4, -2]
    assert measure("plane", plane)["glide_ratio"] == pytest.approx(2.5)
    assert measure("plane", plane)["peak_pitch_deg"] == pytest.approx(5.0)
    plane["vertices"][1:] = plane["vertices"][1:] @ Rotation.from_euler("y", -20, degrees=True).as_matrix().T
    assert measure("plane", plane)["peak_pitch_deg"] == pytest.approx(25.0)
    landing = release("landing")
    assert measure("landing", landing)["first_contact_s"] == pytest.approx(0.25 + DT)
    landing["contact"][:] = False
    assert measure("landing", landing)["first_contact_s"] is None


@pytest.mark.parametrize(("angle", "regime"), [(240, "tumble"), (0, "flutter")])
def test_card_measurements(angle, regime):
    data = release("flutter")
    t = data["time"]
    pitch = angle * 2 * t + 8 * np.sin(8 * np.pi * t)
    r = Rotation.from_euler("y", -pitch[:, None], degrees=True).as_matrix()
    data["vertices"] = data["vertices"] @ r.transpose(0, 2, 1)
    data["velocity"][:, :, 2] = (-9.81 * t * 0.8)[:, None]
    data["velocity"][:, :, 0] = np.where(t < 0.2, 0.1, -0.1)[:, None]
    data["velocity"][20, :, 0] = -0.009
    assert measure("flutter", data)["release_ratio"] is None
    data["release_time"] = np.arange(11) * RELEASE_DT
    data["release_velocity"] = data["release_time"][:, None] * [0, 0, -9.81 * 0.9]
    data["release_residuals"] = np.zeros(10)
    stats = measure("flutter", data)
    assert stats["release_ratio"] == pytest.approx(0.9)
    assert stats["release_time_s"] == pytest.approx(0.05 / 103)
    assert stats["speed_ratio_50ms"] == pytest.approx(0.8)
    assert stats["net_pitch_deg"] == pytest.approx(angle)
    assert stats["regime"] == regime
    assert stats["drift_reversals"] == 1
    for key in ("time", "velocity", "vertices", "contact"):
        data[key] = data[key][::2]
    assert measure("flutter", data) == stats
    assert turns([0, 3, 1, 4, 1, 4]) == 2


def test_partial_and_invalid_runs():
    data = release("card")
    partial = {k: v if k in ("faces", "density") else v[:7] for k, v in data.items()}
    stats = measure("card", partial)
    assert stats["release_ratio"] is None and stats["regime"] is None
    assert stats["eden_minus_string"] == {}
    data["vertices"][-1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        measure("card", data)


def test_longer_flight_preserves_string_window():
    data = release("flutter")
    t = DT * np.arange(321)
    pitch = np.maximum(0, t - 0.5) * 700
    data["vertices"] = data["vertices"][:1] @ Rotation.from_euler(
        "y", -pitch[:, None], degrees=True
    ).as_matrix().transpose(0, 2, 1)
    data["velocity"] = np.zeros_like(data["vertices"])
    data["time"] = t
    stats = measure("flutter", data)
    assert stats["regime"] == "transient"
    assert stats["extended"]["regime"] == "tumble"


def test_recenter_preserves_world_samples_and_interface_bounds():
    import torch

    from eden.engine.solvers.aero import AeroOptions, AirSource
    from eden.engine.solvers.aero.air import MACGrid
    from eden.engine.solvers.aero.coupling import Interface

    air = AeroOptions(origin=(0, 0, 0), resolution=(8, 8, 8), spacing=0.01, boundaries=("open",) * 6)
    grid = MACGrid(air, 1, device="cpu", dtype=torch.float64)
    # A closed circulation through four cells is already divergence free.
    grid.velocity[0, 0, 4, 3, 4] = 1
    grid.velocity[0, 0, 4, 4, 4] = -1
    grid.velocity[0, 1, 4, 4, 4] = 1
    grid.velocity[0, 1, 3, 4, 4] = -1
    assert not grid.divergence(grid.velocity).any()
    start = grid.velocity.clone()
    probe = torch.tensor([[[0.042, 0.036, 0.044]]], dtype=torch.float64)
    normal = torch.tensor([[[0.6, 0.8, 0.0]]], dtype=torch.float64)
    before = Interface(grid, probe, normal).sample(grid.velocity)
    grid.recenter(np.array([0.05, 0.02, 0.06]))
    np.testing.assert_allclose(grid.options.origin, [0.01, -0.02, 0.02])
    torch.testing.assert_close(grid._origin, torch.tensor([0.01, -0.02, 0.02], dtype=torch.float64))
    torch.testing.assert_close(grid.velocity, torch.roll(start, (-1, 2, -2), dims=(2, 3, 4)))
    # World-space Interface sampling must match before/after recenter, and points outside
    # the initial box [0, 0.08] but inside the shifted box [0.01, 0.09] must be in-bounds.
    torch.testing.assert_close(Interface(grid, probe, normal).sample(grid.velocity), before)
    shifted_only = torch.tensor([[[0.085, 0.02, 0.06]]], dtype=torch.float64)
    assert Interface(grid, shifted_only, normal, check_bounds=True).in_bounds
    grid.recenter(np.array([0.12, 0.02, 0.06]))
    assert not grid.velocity.any()

    # Non-overlapping shifts (including huge coordinates that would overflow int64) and unsupported configs fail fast.
    for far in ([1.0, 0.02, 0.06], [1e30, 0.02, 0.06]):
        with pytest.raises(ValueError, match="do not overlap"):
            grid.recenter(far)
    with pytest.raises(ValueError, match="finite world coordinates"):
        grid.recenter([float("nan"), 0.0, 0.0])
    with pytest.raises(ValueError, match="all-'open'"):
        MACGrid(
            AeroOptions(origin=(0, 0, 0), resolution=(8, 8, 8), spacing=0.01), 1, device="cpu", dtype=torch.float64
        ).recenter([0.05, 0.04, 0.04])
    with pytest.raises(ValueError, match="all-'open'"):
        MACGrid(
            AeroOptions(
                origin=(0, 0, 0),
                resolution=(8, 8, 8),
                spacing=0.01,
                boundaries=("wall", "open", "open", "open", "open", "open"),
            ),
            1,
            device="cpu",
            dtype=torch.float64,
        ).recenter([0.05, 0.04, 0.04])
    with pytest.raises(ValueError, match="source-free"):
        MACGrid(
            AeroOptions(
                origin=(0, 0, 0),
                resolution=(8, 8, 8),
                spacing=0.01,
                boundaries=("open",) * 6,
                sources=(
                    AirSource(kind="fan", center=(0.04, 0.04, 0.04), direction=(1, 0, 0), radius=0.02, speed=1.0),
                ),
            ),
            1,
            device="cpu",
            dtype=torch.float64,
        ).recenter([0.05, 0.04, 0.04])
    with pytest.raises(ValueError, match="zero background wind"):
        MACGrid(
            AeroOptions(origin=(0, 0, 0), resolution=(8, 8, 8), spacing=0.01, boundaries=("open",) * 6, wind=(1, 0, 0)),
            1,
            device="cpu",
            dtype=torch.float64,
        ).recenter([0.05, 0.04, 0.04])


def test_folded_wings_have_mirrored_non_degenerate_panels():
    mesh, _ = paper("plane")
    chord = mesh.vertices @ [np.cos(np.deg2rad(5)), 0, np.sin(np.deg2rad(5))]
    assert -chord.min() + 0.9375 * np.sin(np.deg2rad(5)) == pytest.approx(0.142419, abs=0.00015)
    assert np.ptp(chord) == pytest.approx(0.297)
    assert np.ptp(mesh.vertices[:, 1]) == pytest.approx(0.174546, abs=1e-6)
    assert mesh.area_faces @ release("plane")["density"] == pytest.approx(0.0049896)
    assert mesh.euler_number == 1
    assert mesh.is_winding_consistent
    assert mesh.area_faces.min() > 0
    # Every wing triangle must have a reflected partner across the keel.
    centers = mesh.triangles_center
    reflected = centers * [1, -1, 1]
    assert np.linalg.norm(centers[:, None] - reflected, axis=2).min(axis=1).max() < 1e-10


def test_vertex_contact_rule_detects_a_crossing_corner():
    from eden.engine.solvers.mochi.contact import TRIANGLE_QUADRATURES
    from eden.engine.solvers.mochi.soft import build_soft_samples

    xyz = np.array([[0.0, 0.0, -0.0002], [1.0, 0.0, 0.001], [0.0, 1.0, 0.001]])
    face = np.array([[0, 1, 2]])
    indices, bary, weight = build_soft_samples(xyz, face, *TRIANGLE_QUADRATURES["vertex"])
    points = (xyz[indices] * bary[..., None]).sum(1)
    np.testing.assert_allclose(points, xyz)
    assert points[:, 2].min() < 0
    area = np.linalg.norm(np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])) / 2
    np.testing.assert_allclose(weight, np.full(3, area / 3))
    interior, _ = TRIANGLE_QUADRATURES["P1Q3"]
    assert (interior @ xyz[:, 2]).min() > 0


def test_vertex_contact_rule_live_plane_contact():
    import genesis as gs

    from eden.engine.solvers.mochi import MochiOptions, create_mochi_scene
    from eden.engine.solvers.mochi.materials import Rigid, Shell
    from eden.utils.procedural_meshes import grid_sheet_file

    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=0.002, substeps=1, gravity=(0, 0, -9.81)),
        mochi_options=MochiOptions(
            boundary_element_type="vertex",
            n_newton_iterations=16,
            newton_abs_tol=1e-4,
            linear_tolerance_strategy="constant",
        ),
        show_viewer=False,
    )
    scene.add_entity(
        gs.morphs.Plane(), material=Rigid(penalty_threshold=0.0005, penalty_smoothing_half_distance=0.0001)
    )
    sheet = scene.add_entity(
        gs.morphs.Mesh(file=grid_sheet_file((0.08, 0.08), (2, 2)), pos=(0.0, 0.0, 0.0003)),
        material=Shell(E=1e5, rho=80, thickness=0.001, penalty_coefficient=1e6, collider_type="none"),
    )
    try:
        scene.build(n_envs=1)
        sheet.set_velocity([[0.0, 0.0, -0.2]])
        scene.step()
        assert sheet.get_vertices_contact_force()[0, :, 2].sum() > 0
        assert sheet.get_vertices_position()[0, :, 2].min() > -0.001
    finally:
        scene.destroy()


def test_recenter_origin_round_trips_through_scene_checkpoint():
    import genesis as gs
    import torch

    from eden.engine.solvers.aero import AeroOptions
    from eden.engine.solvers.mochi import MochiOptions, create_mochi_scene
    from eden.engine.solvers.mochi.materials import Shell
    from eden.utils.procedural_meshes import grid_sheet_file

    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=0.002, substeps=1, gravity=(0, 0, 0)),
        mochi_options=MochiOptions(
            aero=AeroOptions(
                origin=(-0.1, -0.1, -0.1),
                resolution=(8, 8, 8),
                spacing=0.025,
                boundaries=("open",) * 6,
            ),
        ),
        show_viewer=False,
    )
    scene.add_entity(
        gs.morphs.Mesh(file=grid_sheet_file((0.06, 0.06), (2, 2))),
        material=Shell(E=1e5, rho=80, thickness=0.001, penalty_coefficient=1e6, collider_type="none"),
    )
    try:
        scene.build(n_envs=1)
        grid = scene.mochi_solver.aero.grid
        saved = scene.get_state()
        original_origin = grid.options.origin
        grid.recenter([0.05, 0.0, 0.0])
        assert grid.options.origin != original_origin
        scene.reset(state=saved)
        assert grid.options.origin == original_origin
        torch.testing.assert_close(
            grid._origin, torch.tensor(original_origin, device=grid._origin.device, dtype=grid._origin.dtype)
        )
    finally:
        scene.destroy()


def test_substep_drift_and_scored_window():
    data = release("card")
    data["drift"] = np.full(400, 0.015)
    data["drift"][1] = -0.02
    assert measure("card", data)["drift_reversals"] == 2
