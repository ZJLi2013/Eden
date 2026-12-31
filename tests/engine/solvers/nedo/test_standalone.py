"""Standalone NeDO inference, asset import, constraints and rollout tests on CPU."""

import json
import os
import subprocess
import sys
from pathlib import Path

import genesis as gs
import numpy as np
import pytest
import torch
import trimesh
import yaml

import eden as en
from eden.engine.solvers.nedo import (
    ClothMesh,
    NedoCloth,
    NedoElastic,
    NedoMesh,
    NedoOptions,
    SolidMesh,
    create_nedo_scene,
)
from eden.engine.solvers.nedo.checkpoint import expected_state_shapes, load_standalone_checkpoint
from eden.engine.solvers.nedo.collision.animated import AnimatedContact
from eden.engine.solvers.nedo.constraints import GarmentConstraints, validated_attachments, validated_stitches
from eden.engine.solvers.nedo.model import build_model
from eden.engine.solvers.nedo.network import NedoNetwork, NetworkTopology
from eden.engine.solvers.nedo.solver import NedoErrorCode
from examples.recipes.nedo.standalone import (
    Example,
    _align,
    _contact_capacities,
    _morton_order,
    _reuse_contacts,
    _trajectory,
    load_example,
    rollout,
)
from tests.engine.solvers.nedo.test_network import run_quadrants, torch_forward
from tests.engine.solvers.nedo.test_optimizer import vectors


@pytest.fixture(scope="module", autouse=True)
def cpu():
    gs.destroy()
    gs.init(backend=gs.cpu, precision="32", seed=0, logging_level="warning", theme="raw")
    yield
    gs.destroy()
    en.init(debug=True)


@pytest.fixture
def weights(tmp_path):
    config = {"width": 96, "depth": 1, "initial_scale": 1.0e-4}
    shapes = expected_state_shapes(dict(config, input_size=9, vector_size=3, scale_size=3))
    rng = torch.Generator().manual_seed(123)
    state = {k: torch.randn(shape, generator=rng) * 0.1 for k, shape in shapes.items()}
    path = tmp_path / "model.pt"
    torch.save({"config": {"network": config}, "network": state}, path)
    return path


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The fused garment optimizer requires CUDA or ROCm.")
def test_garment_optimizer_uses_bound_graph(weights):
    pytest.importorskip("triton")
    from eden.engine.solvers.nedo.network.garment import History, MeshGraph
    from eden.engine.solvers.nedo.network.garment_triton import FusedOptimizer
    from eden.engine.solvers.nedo.network.triton import pack_weights

    checkpoint = load_standalone_checkpoint(weights)
    edges = torch.tensor([[0, 1], [1, 2]])
    graph = MeshGraph.build(edges.cuda(), 3)
    packed = pack_weights(checkpoint, "cuda", "fp16", garment=True)
    state = checkpoint.state
    folded = state["blocks.0.mlp.0.weight"].double() * state["blocks.0.norm2.weight"].double()
    torch.testing.assert_close(packed["mlp1_wt"], folded.T.cuda().half(), atol=0, rtol=0)
    optimizer = FusedOptimizer(packed, graph)
    gradient = torch.ones((1, 3, 3), device="cuda")
    initial = History.zeros(gradient)
    pinned = torch.tensor([False, True, False], device="cuda")
    update, history = optimizer(gradient=gradient, history=initial, pinned=pinned)
    torch.testing.assert_close(history.last_gradient, gradient.masked_fill(pinned[None, :, None], 0))
    torch.testing.assert_close(history.last_update, update)

    # Free gradients have unit RMS and both history channels start at zero.
    features = torch.zeros(3, 9)
    features[:, :3] = history.last_gradient[0].cpu()
    topology = NetworkTopology.from_pairs(edges.numpy(), 3, np.zeros(3, dtype=int))
    direction, scale = torch_forward(checkpoint, topology, 10 * torch.tanh(features / 10), initial.log_scale[0].cpu())
    torch.testing.assert_close(history.log_scale[0].cpu(), scale.float(), atol=1e-3, rtol=0)
    torch.testing.assert_close((update / history.log_scale.exp())[0].cpu(), direction.float(), atol=1e-3, rtol=0)


def test_axis_scales_and_lower_bound(weights):
    checkpoint = load_standalone_checkpoint(weights)
    graph = NetworkTopology(np.roll(np.arange(7), 1), np.arange(8), np.zeros(7, dtype=int))
    network = NedoNetwork(checkpoint, graph, 1)
    inputs = torch.linspace(-2, 2, 63).reshape(7, 9)
    scales = torch.tensor([[-4.0, -7.0, -25.0]])
    d, s = run_quadrants(network, inputs[:, None], scales[:, None])
    direction, expected = torch_forward(checkpoint, graph, inputs, scales)
    torch.testing.assert_close(d[:, 0], direction.float(), atol=2.0e-5, rtol=1.0e-5)
    torch.testing.assert_close(s[:, 0], expected.float().clamp_min(-20), atol=2.0e-5, rtol=1.0e-5)
    data = torch.load(weights, weights_only=True)
    data["network"]["scale_head.2.bias"] = torch.zeros(1)
    torch.save(data, weights)
    with pytest.raises(ValueError, match="scale_head"):
        load_standalone_checkpoint(weights)


@pytest.mark.parametrize("graph", [False, True])
def test_signed_contact_transports_friction(graph):
    box = trimesh.creation.box()
    contact = AnimatedContact(box.vertices, box.faces, 3, "cpu", graph=graph)
    points = vectors(np.array([[0.501, 0, 0], [0.4, 0.02, 0], [0.51, 0, 0]])[:, None])
    out = vectors(np.zeros((3, 1, 3)))
    contact.query(points, vectors((box.vertices - [0, 0.1, 0])[:, None]), vectors(box.vertices[:, None]), 0.05)
    contact.evaluate(points, points, out, 0.002, 1000.0, 0.6, 0.0001)
    force = out.to_numpy()[:, 0]
    np.testing.assert_allclose(force[0], [0.5, 0.3, 0], atol=5.0e-5)
    assert force[1, 0] > 0
    np.testing.assert_array_equal(force[2], 0)


def test_seam_balance_and_attachment_frame():
    data = {
        "stitch_indices": np.array([[0, 1, 2]]),
        "stitch_ratio": np.array([0.25]),
        "cloth_vertex_ids": np.array([3]),
        "body_vertex_ids": np.array([[0, 1, 2]]),
        "barycentric": np.array([[0.25, 0.25, 0.5]]),
        "local_offset": np.array([[0.2, 0.1, 0.3]]),
    }
    plan = {"stitch_stiffness": 2.0, "attachment_stiffness": 1.0}
    with pytest.raises(ValueError, match="stitch_stiffness"):
        validated_stitches(data, 4, {})
    _, ratios, _ = validated_stitches(data | {"stitch_ratio": [[0.25]]}, 4, plan)
    np.testing.assert_array_equal(ratios, data["stitch_ratio"])
    with pytest.raises(ValueError, match="stitch_ratio"):
        validated_stitches(data | {"stitch_ratio": [[1.1]]}, 4, plan)
    with pytest.raises(ValueError, match="body_vertex_ids"):
        validated_attachments(data | {"body_vertex_ids": [[0, 1, -1]]}, 4, 3)
    with pytest.raises(ValueError, match="triangle"):
        validated_attachments(data | {"local_offset": [[0, 0]]}, 4, 3)

    constraints = GarmentConstraints(data, 4, 3, plan)
    pos = vectors(np.array([[1, 0, 0], [0, 0, 0], [0, 2, 0], [0, 0, 0]])[:, None])
    body = vectors(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])[:, None])
    out = vectors(np.zeros((4, 1, 3)))
    constraints.apply(pos, body, out)
    np.testing.assert_allclose(
        out.to_numpy()[:, 0], [[-2, 1, 0], [1.5, -0.75, 0], [0.5, -0.25, 0], [0.45, 0.6, 0.3]], atol=1e-6
    )


def test_panel_fit_and_hold():
    rest = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]] * 2, dtype=float)
    start = rest.copy()
    start[:3] += 3
    start[3:] = start[3:, [1, 2, 0]] - 1
    np.testing.assert_allclose(_align(rest, start, np.repeat([0, 1], 3)), start, atol=1e-7)
    duration, sample = _trajectory(
        {"timestamps": np.array([5.0, 7.0]), "vertices": np.stack([rest, start])}, {"hold_seconds": 2}
    )
    assert duration == 4
    np.testing.assert_allclose(sample(1), (rest + start) / 2)
    np.testing.assert_allclose(sample(4), start)
    times = np.array([0, 0.5, 1, 2, 4])
    batch = sample.sample_batch(times, torch.as_tensor(sample.frames))
    np.testing.assert_allclose(batch.numpy(), np.stack([sample(t) for t in times]))
    _, still = _trajectory({"timestamps": np.array([3.0]), "vertices": rest[None]}, {})
    repeated = still.sample_batch(times, torch.as_tensor(still.frames))
    np.testing.assert_array_equal(repeated.numpy(), np.stack([rest] * len(times)))


def test_flat_bending_and_mesh_validation():
    rest = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    faces = np.array([[0, 1, 2], [1, 0, 3]])
    mesh = ClothMesh(rest, faces, density=1, flat_bending_rest=True)
    np.testing.assert_array_equal(build_model([mesh]).edge_rest_angle, 0)
    assert np.any(build_model([ClothMesh(rest, faces, density=1)]).edge_rest_angle)
    with pytest.raises(gs.GenesisException, match="initial_positions"):
        NedoMesh(mesh=mesh, initial_positions=rest[:2])


@pytest.mark.parametrize("solid", [False, True])
def test_iterations_refresh_contact_reference(weights, solid):
    # Force two translations longer than the search budget. The second must be able to
    # move beyond the first detection sphere after contacts are rebuilt.
    data = torch.load(weights, weights_only=True)
    for value in data["network"].values():
        value.zero_()
    data["network"]["direction_head.2.bias"][0] = 10
    data["network"]["scale_head.2.bias"].fill_(10)
    torch.save(data, weights)
    mesh = SolidMesh(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]), np.array([[0, 1, 2, 3]]))
    options = NedoOptions(
        checkpoint=str(weights),
        checkpoint_format="standalone",
        iterations=2,
        enable_self_contact=True,
        self_contact_margin=0.0001,
        dat_init_max_passes=1,
    )
    scene = create_nedo_scene(
        nedo_options=options, sim_options=gs.options.SimOptions(gravity=(0, 0, 0)), show_viewer=False
    )
    if solid:
        entity = scene.add_entity(NedoMesh(mesh=mesh), material=NedoElastic())
    else:
        sheet = ClothMesh(mesh.positions[:3], np.array([[0, 1, 2]]), density=1)
        entity = scene.add_entity(NedoMesh(mesh=sheet), material=NedoCloth())
    scene.build()
    try:
        scene.step(update_visualizer=False)
        budget = 0.5 * options.self_contact_margin * options.dat_conservative_bound_relaxation
        assert entity.get_particles_pos()[0, 0].item() == pytest.approx(2 * budget, abs=1e-7)
    finally:
        scene.destroy()


def test_skin_offsets_and_reset(weights):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    tets = np.array([[0, 1, 2, 3]])
    mesh = SolidMesh(vertices, tets)
    blend = np.array([[0.25] * 4, [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.float32)
    skin = {"skin_tets": np.repeat(tets, 3, axis=0), "skin_weights": blend, "faces": np.array([[0, 1, 2]])}
    with pytest.raises(gs.GenesisException, match="skin_weights"):
        NedoMesh(mesh=mesh, skin=skin | {"skin_weights": blend * 0})
    scene = create_nedo_scene(
        nedo_options=NedoOptions(checkpoint=str(weights), checkpoint_format="standalone", iterations=1),
        show_viewer=False,
    )
    scene.add_entity(NedoMesh(mesh=mesh), material=NedoElastic())
    entity = scene.add_entity(NedoMesh(mesh=mesh, initial_positions=vertices + 2, skin=skin), material=NedoElastic())
    scene.build()
    try:
        solver = scene.nedo_solver
        skin_data = solver.render_skins[entity.idx]
        for offset in (2, 3, 2):
            if offset == 3:
                entity.set_particles_pos(vertices + 3)
            else:
                scene.reset()
            solver._update_render()
            np.testing.assert_allclose(skin_data.vertices.to_numpy()[:, 0], blend @ (vertices + offset))
    finally:
        scene.destroy()


def test_morton_order_preserves_links_and_skips_pins():
    x = np.array([[2, 0, 0], [0, 0, 0], [1, 2, 0]], float)
    faces = np.array([[0, 1, 2]])
    mesh = ClothMesh(x, faces, density=1.0, velocity=x + 3)
    data = {"stitch_indices": faces, "cloth_vertex_ids": np.array([1]), "body_vertex_ids": np.array([[7, 8, 9]])}
    example = Example({}, mesh, x + 2, np.zeros(3), 1.0, garment=data)
    ordered, inverse = _morton_order(example)
    assert not np.array_equal(inverse, np.arange(3))
    np.testing.assert_array_equal(ordered.start[inverse], example.start)
    np.testing.assert_array_equal(ordered.mesh.velocity[inverse], mesh.velocity)
    np.testing.assert_array_equal(ordered.mesh.positions[ordered.mesh.faces], x[faces])
    np.testing.assert_array_equal(ordered.garment["stitch_indices"], inverse[faces])
    np.testing.assert_array_equal(ordered.garment["cloth_vertex_ids"], inverse[[1]])
    np.testing.assert_array_equal(ordered.garment["body_vertex_ids"], data["body_vertex_ids"])
    example.mesh = ClothMesh(x, faces, density=1.0, active=np.array([False, True, True]))
    assert _morton_order(example)[1] is None


@pytest.fixture
def recorded(tmp_path):
    base = {
        "solver": {"iterations": 1, "query_radius": 0.02, "filter_rings": 2, "edge_eps": 1e-5},
        "material": {"density": 0.2, "friction": 0.6, "tri_ke": 10, "tri_ka": 20, "edge_ke": 0.001},
        "physics": {
            "dt": 0.01,
            "gravity": 9.81,
            "body_contact_radius": 0.002,
            "cloth_contact_radius": 0.002,
            "body_contact_stiffness": 1000,
            "cloth_contact_stiffness": 1000,
            "friction_eps": 0.01,
        },
    }
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    plan = {
        "base_config": "base.yaml",
        "sequence": ".",
        "save_stride": 2,
        "check_stride": 1,
        "body_motion": {"pair_contact_radius": 0.002, "pair_contact_stiffness": 1000.0},
    }
    path = tmp_path / "test.yaml"
    path.write_text(yaml.safe_dump(plan))
    box = trimesh.creation.box()
    np.savez(
        tmp_path / "body.npz",
        vertices=np.stack([box.vertices, box.vertices + [0, 0.01, 0]]),
        body_triangles=box.faces,
        timestamps=[1.0, 1.03],
    )
    rest = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]])
    initial = rest + [0, 0, 0.503]
    np.savez(
        tmp_path / "garment.npz",
        rest=rest,
        cloth_positions=initial,
        triangles=[[0, 1, 2]],
        component_id=[0, 0, 0],
        cloth_velocities=np.zeros_like(rest),
    )
    return load_example(path), box, initial


@pytest.mark.parametrize("regularization", ["none", "membrane", "laplacian"])
def test_coupled_body(recorded, weights, regularization):
    example, box, initial = recorded
    del example.plan["body_motion"]
    example.plan["deformable_body"] = {"regularization": regularization, "init_substeps": 2, "refresh_interval": 1}
    example.plan["solver"].update(collision_backend="counting", iterations=2)
    scene, entity, motion = example.build(weights)
    try:
        assert motion.garment_graph is None
        db = motion.deformable
        assert db.joint.contacts.sizes.bilateral
        assert motion.self_contact.sizes.scatter
        assert motion.self_contact.sizes.vt_stride == motion.self_contact.sizes.ee_stride
        assert db.joint.contacts.sizes.vt_stride == motion.self_contact.sizes.vt_stride
        assert db.joint.contacts.query_radius == pytest.approx(0.024)
        assert not scene.nedo_solver.options.reuse_contacts
        motion.set_target(box.vertices + [0, 0, 0.007])
        scene.step(update_visualizer=False)
        scene.nedo_solver.check_errno()
        # The sweep hit a separation plane but stayed inside the query radius.
        # One predictor pass and two learned iterations, each with interval 1.
        assert db.scratch.detections.to_numpy()[0] == 3
        assert np.isfinite(db.scratch.force.to_numpy()).all()
        assert np.linalg.norm(db.joint.data.force.to_numpy()) > 0
        np.testing.assert_allclose(db.joint.data.force.to_numpy().sum(axis=0), 0, atol=1e-5)
        assert not np.array_equal(motion.body.pos.to_numpy(), motion.body.target.to_numpy())
        np.testing.assert_array_equal(motion.body.pos.to_numpy()[db.indices], db.surface.pos.to_numpy())
        scene.reset()
        np.testing.assert_allclose(entity.get_particles_pos().numpy(), initial)
        for tensor in (db.surface.pos, db.surface.target):
            np.testing.assert_allclose(tensor.to_numpy()[:, 0], box.vertices[db.indices])
    finally:
        scene.destroy()


@pytest.mark.parametrize("device_refresh", [False, True])
def test_coupled_cache_reuse_and_reset(recorded, weights, device_refresh, monkeypatch):
    example, box, _ = recorded
    del example.plan["body_motion"]
    example.plan["deformable_body"] = {"regularization": "none"}
    example.plan["solver"].update(collision_backend="counting", reuse_contacts=True)
    example.plan["physics"]["gravity"] = 0
    scene, _, motion = example.build(weights, cuda_graph=device_refresh)
    try:
        if device_refresh and motion.deformable._counter is not None:
            monkeypatch.setattr(motion.joint, "refresh_pending", lambda: pytest.fail("host refresh read"))
        for continuous, count in ((False, 1), (True, 0), (False, 1)):
            if not continuous:
                scene.reset()
            motion._continuous = continuous
            motion.set_target(box.vertices)
            scene.step(update_visualizer=False)
            scene.nedo_solver.check_errno()
            assert motion.deformable.scratch.detections.to_numpy()[0] == count
    finally:
        scene.destroy()


@pytest.mark.parametrize(
    "setting",
    [
        {"regularization": "invalid"},
        {"query_radius_scale": 0},
        {"refresh_interval": -1},
        {"init_substeps": 0},
        {"target_stiffness": float("nan")},
        {"self_contact": "false"},
        {"distance_bins": 1},
        {"iteration_graph": "yes"},
    ],
)
def test_invalid_body_config(setting):
    from eden.engine.solvers.nedo.deformable_body import DeformableBodyConfig

    with pytest.raises(ValueError):
        DeformableBodyConfig(**setting)


@pytest.mark.parametrize(("interval", "backend"), [(None, "counting"), (2, "counting"), (2, "grid")])
def test_coupled_graph_matches_eager_across_steps(recorded, weights, interval, backend):
    check_coupled_replay(recorded, weights, interval, backend)


@pytest.mark.parametrize("interval", [None, 2])
def test_coupled_distance_bins_match_unfiltered_replay(recorded, weights, interval):
    check_coupled_replay(recorded, weights, interval, "counting", bins=True)


@pytest.mark.parametrize("interval", [None, 1, 2])
def test_resident_iterations(recorded, weights, interval):
    check_coupled_replay(recorded, weights, interval, "counting", resident=True)


@pytest.mark.parametrize("setting", ["distance_bins", "iteration_graph"])
def test_coupled_optimizations_require_scatter(recorded, weights, setting):
    example, _, _ = recorded
    del example.plan["body_motion"]
    example.plan["deformable_body"] = {setting: True}
    with pytest.raises(ValueError, match=setting):
        example.build(weights, collision_backend="grid")


def check_coupled_replay(recorded, weights, interval, backend, resident=False, bins=False, **options):
    example, box, _ = recorded
    del example.plan["body_motion"]
    example.plan["deformable_body"] = {"regularization": "membrane", "init_substeps": 2, "refresh_interval": interval}
    if resident and interval == 2:
        example.plan.update(stitch_stiffness=2.0, attachment_stiffness=1.0)
        example.garment.update(
            stitch_indices=np.array([[0, 1, 2]]),
            stitch_ratio=np.array([0.25]),
            cloth_vertex_ids=np.array([1]),
            body_vertex_ids=box.faces[:1],
            barycentric=np.array([[0.25, 0.25, 0.5]]),
            local_offset=np.array([[0.2, 0.1, 0.3]]),
        )
    example.plan["solver"].update(collision_backend=backend, iterations=3)

    def run(graph):
        if resident or bins:
            example.plan["deformable_body"].update(distance_bins=graph, iteration_graph=graph and resident)
        scene, _, motion = example.build(weights, cuda_graph=graph, **options)
        try:
            snapshots = []
            for dz in (0.007, -0.052, 0.004):
                motion.set_target(box.vertices + [0, 0, dz])
                scene.step(update_visualizer=False)
                scene.nedo_solver.check_errno()
                body = motion.deformable
                # Internal contact forces must cancel even when multiple pairs share a vertex.
                joint_force = body.joint.data.force.to_numpy()
                np.testing.assert_allclose(joint_force.sum(axis=0), 0.0, rtol=0, atol=2e-6)
                for tensor in (
                    motion._pos,
                    body.surface.pos,
                    body.scratch.detections,
                    body.joint.data.force,
                    motion.forces.buffers.body_contact,
                    motion.forces.buffers.self_contact,
                    body.joint.trunc.state.refresh_a,
                    body.joint.trunc.state.refresh_b,
                    motion.optimizer.history.last_update,
                    body.optimizer.history.last_update,
                    motion.optimizer.history.log_scale,
                    body.optimizer.history.log_scale,
                ):
                    snapshots.append(tensor.to_numpy())
            return snapshots
        finally:
            scene.destroy()

    for actual, expected in zip(run(True), run(False), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("network", ["quadrants", "triton"])
def test_standalone_backend_in_fresh_process(recorded, weights, tmp_path, network):
    """Exercise the CLI with a tiny recorded garment without changing the parent Genesis runtime."""
    backend = "cpu"
    if torch.cuda.is_available():
        backend = "amdgpu" if torch.version.hip else "cuda"
    if network == "triton":
        if backend == "cpu":
            pytest.skip("Triton requires a CUDA or ROCm GPU")
        pytest.importorskip("triton")
    output = tmp_path / "cli"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.recipes.nedo.standalone",
            "--config",
            tmp_path / "test.yaml",
            "--weights",
            weights,
            "--output",
            output,
            "--backend",
            backend,
            "--no-warp-contacts",
            "--steps",
            "2",
            *(["--network-backend", "triton"] if network == "triton" else []),
        ],
        env={**os.environ, "EDEN_SMOKE": "0"},  # Keep both steps under pytest to exercise replay.
        check=True,
        timeout=600,
    )
    result = json.loads((output / "result.json").read_text())
    assert (result["status"], result["steps"]) == ("complete", 2)
    assert (result["backend"], result["network_backend"]) == (backend, network)
    with np.load(output / "rollout.npz") as data:
        np.testing.assert_array_equal(data["saved_steps"], [0, 2])
        assert np.isfinite(data["positions"]).all()


def test_export_and_reset(tmp_path, weights, recorded):
    example, box, initial = recorded
    plan = example.plan.copy()
    scene, entity, motion = example.build(weights)
    try:
        # The attempted sweep crosses the cloth but stays within the DAT displacement budget.
        motion.set_target(box.vertices + [0, 0, 0.007])
        scene.step(update_visualizer=False)
        scene.nedo_solver.check_errno()
        top = motion.body.pos.to_numpy()[box.vertices[:, 2] > 0, 0, 2]
        assert 0.5 < top.min() < entity.get_particles_pos()[0, 2].item() < 0.507
        assert scene.nedo_solver.render_body[1] is motion.body.pos
        scene.reset()
        np.testing.assert_allclose(entity.get_particles_pos().numpy(), initial)
        np.testing.assert_allclose(motion.body.pos.to_numpy()[:, 0], box.vertices)
    finally:
        scene.destroy()
    # Recorded bodies with prescribed motion need room for deep folds in the dance plans.
    del example.plan["body_motion"]
    scene, _, _ = example.build(weights)
    try:
        assert scene.nedo_solver.options.vertex_contact_buffer_size > 320
    finally:
        scene.destroy()
    example.plan["body_motion"] = plan["body_motion"]
    rollout(example, weights, tmp_path, morton=True)
    with np.load(tmp_path / "rollout.npz") as data:
        np.testing.assert_array_equal(data["saved_steps"], [0, 2, 3])
        np.testing.assert_allclose(data["times"], [0, 0.02, 0.03])
        np.testing.assert_allclose(data["positions"][0], initial)
        np.testing.assert_allclose(data["body_positions"][-1], box.vertices + [0, 0.01, 0], atol=1e-6)

    metrics = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in metrics] == [1, 2, 3]
    assert all(row["edge_max"] >= row["edge_p99"] > 0 for row in metrics)
    assert all(row["energy"]["pair_contact"] >= 0 for row in metrics)

    # Read the same plan without the joint projector. Fail at the final target, after two good steps.
    del example.plan["body_motion"]
    example.plan["solver"].update(dat=False, cuda_graph=False, initialization="inertial", iterations=2)
    body_at = example.body_at
    example.body_at = lambda time: body_at(time) if time < 0.025 else np.full_like(box.vertices, np.nan)
    with pytest.raises(ValueError, match="finite frame"):
        rollout(example, weights, tmp_path)
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["status"] == "failed" and result["steps"] == 2
    assert result["initialization"] == "inertia-velocity-only"
    assert not result["cuda_graph"] and not result["dat"]
    with np.load(tmp_path / "rollout.npz") as data:
        np.testing.assert_array_equal(data["saved_steps"], [0, 2])
        assert np.isfinite(data["positions"]).all()


def test_moving_attachment_contact_policy():
    plan = {"solver": {"reuse_contacts": True}}
    assert _reuse_contacts(plan)
    assert _reuse_contacts(plan | {"attachment_stiffness": 0})
    assert not _reuse_contacts(plan | {"attachment_stiffness": 1000})
    assert _reuse_contacts(plan | {"attachment_stiffness": 1000, "deformable_body": {}})
    assert not _reuse_contacts({"solver": {"reuse_contacts": False}})


def test_contact_reserves():
    mesh = ClothMesh(np.eye(3), np.array([[0, 1, 2]]), density=1)
    config = {"grid_row_reserve": [16, 32], "graph_pair_reserve": [50, 90]}
    assert _contact_capacities(config, mesh, 1) == (17, 32)
    assert _contact_capacities(config | {"vt_buffer_size": 4, "ee_buffer_size": 8}, mesh, 1) == (4, 8)
    with pytest.raises(ValueError, match="grid_row_reserve"):
        _contact_capacities({"grid_row_reserve": [3]}, mesh, 1)


@pytest.mark.parametrize(
    "name",
    [
        "ballet",
        "basketball",
        "beam-mass-ratio",
        "beam-stiffness-ratio",
        "breakdancing",
        "franka",
        "jump",
        "kick",
        "rumba",
        "sphere",
        "squishy-ball",
        "teapot-flat",
        "teapot-random",
        "twist",
        "two-layers",
    ],
)
def test_real_example(name, tmp_path):
    root = os.getenv("NEDO_STANDALONE_ROOT")
    if not root:
        pytest.skip("Set NEDO_STANDALONE_ROOT to the standalone checkout with example assets alongside.")
    root = Path(root)
    example = load_example(root / "examples" / "configs" / f"{name}.yaml", os.getenv("NEDO_EXAMPLES"))
    rollout(example, root / "checkpoints" / "2026-12-08.pt", tmp_path, steps=1)
    with np.load(tmp_path / "rollout.npz") as data:
        assert data["positions"].shape == (2, len(data["component_id"]), 3)
        assert data["faces"].max() < data["positions"].shape[1]
        if len(data["body_faces"]):
            assert data["body_faces"].max() < data["body_positions"].shape[1]


def test_reuse_refreshes_moving_layers(tmp_path, weights):
    # No learned correction. The lower triangle advances 4 mm/step toward the upper one.
    # Its first two steps stay inside the original 8.5 mm budget. Step three must
    # rebuild at the boundary, discover the upper triangle and finish the remaining motion.
    data = torch.load(weights, weights_only=True)
    for value in data["network"].values():
        value.zero_()
    torch.save(data, weights)
    lower = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    x = np.vstack((lower, lower + [0, 0, 0.027]))
    velocity = np.zeros_like(x)
    velocity[:3, 2] = 0.4
    mesh = ClothMesh(x, np.arange(6).reshape(2, 3), density=1, velocity=velocity)
    plan = {
        "physics": {
            "dt": 0.01,
            "gravity": 0.0,
            "body_contact_radius": 0.002,
            "cloth_contact_radius": 0.002,
            "cloth_contact_stiffness": 1000,
            "body_contact_stiffness": 0,
            "friction_eps": 0.01,
        },
        "solver": {"iterations": 1, "query_radius": 0.02, "filter_rings": 1, "edge_eps": 1e-5, "reuse_contacts": True},
        "material": {"friction": 0.6},
        "save_stride": 1,
    }
    example = Example(plan, mesh, x, np.repeat([0, 1], 3), 0.03)
    rollout(example, weights, tmp_path)
    with np.load(tmp_path / "rollout.npz") as result:
        np.testing.assert_allclose(result["positions"][:, 0, 2], [0, 0.004, 0.008, 0.012], atol=1e-7)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [row["vt_max_candidates"] for row in rows] == [0, 0, 1]

    # Force a latched overflow during reuse.
    # The successful export must contain only frames from the final, fresh run.
    advance = example.advance

    def overflow_on_reuse(scene, motion, step):
        advance(scene, motion, step)
        solver = scene.nedo_solver
        if step == 2 and solver.options.reuse_contacts:
            solver.flag_errno(NedoErrorCode.NEDO_SELF_CONTACT_EE_OVERFLOW)

    example.advance = overflow_on_reuse
    rollout(example, weights, tmp_path)
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["contact_retries"] == [{"action": "fresh_contacts", "step": 2}]
    assert result["status"] == "complete" and not result["reuse_contacts"]
    assert len((tmp_path / "metrics.jsonl").read_text().splitlines()) == 3
    with pytest.raises(gs.GenesisException, match="edge-edge"):
        rollout(example, weights, tmp_path, edge_contact_buffer_size=256)
    assert json.loads((tmp_path / "result.json").read_text())["contact_retries"] == []


@pytest.mark.parametrize(("nodes", "envs"), [(3, 1), (15, 2), (16, 1)])
@pytest.mark.parametrize(("columns", "unroll"), [(3, 4), (6, 2)])
def test_cuda_tile_layout_matches_scalar_network(weights, nodes, envs, columns, unroll):
    checkpoint = load_standalone_checkpoint(weights)
    graph = NetworkTopology(np.roll(np.arange(nodes), 1), np.arange(nodes + 1), np.zeros(nodes, dtype=int))
    network = NedoNetwork(checkpoint, graph, envs)
    features = torch.linspace(-2, 2, nodes * envs * 9).reshape(nodes, envs, 9)
    scales = torch.tensor([[[-4.0, -7.0, -12.0]]]).repeat(1, envs, 1)
    expected = run_quadrants(network, features, scales)
    # Exercise complete tiles, a partial last tile and a mesh shorter than one tile on CPU.
    values = {name: getattr(network.sizes, name) for name in type(network.sizes).__annotations__}
    network.sizes = type(network.sizes)(
        **(values | {"rows": 8 if columns == 6 else 4, "columns": columns, "unroll": unroll, "norm_unroll": 8})
    )
    actual = run_quadrants(network, features, scales)
    for x, y in zip(actual, expected, strict=True):
        torch.testing.assert_close(x, y, atol=2e-6, rtol=2e-6)


def test_sparse_seams_preserve_existing_forces():
    data = {"stitch_indices": np.array([[5, 2, 3], [2, 5, 3]]), "stitch_ratio": np.array([0.5, 0.25])}
    constraints = GarmentConstraints(data, 7, 0, {"stitch_stiffness": 2.0})
    x = np.arange(21, dtype=np.float32).reshape(7, 3)
    expected = np.full_like(x, 3.0)
    out = vectors(expected[:, None].copy())
    pos = vectors(x[:, None])
    constraints.apply(pos, pos, out)
    for (i, j, k), u in zip(data["stitch_indices"], data["stitch_ratio"], strict=True):
        force = -2 * (x[i] - x[j] - u * (x[k] - x[j]))
        expected[i] += force
        expected[j] -= (1 - u) * force
        expected[k] -= u * force
    np.testing.assert_allclose(out.to_numpy()[:, 0], expected)


def test_refit_graph_tracks_moving_components():
    # Unequal depths put leaf and internal nodes in the same refit level.
    large = trimesh.creation.icosphere(subdivisions=1, radius=0.5)
    small = trimesh.creation.icosphere(subdivisions=0, radius=0.1)
    small.apply_translation([1, 0, 0])
    mesh = trimesh.util.concatenate([large, small])
    points = vectors(np.array([[0.52, 0.01, 0], [1.13, 0.02, 0]])[:, None])
    eager, graph = (AnimatedContact(mesh.vertices, mesh.faces, 2, "cpu", graph=g) for g in (False, True))
    old = np.array(mesh.vertices)
    planes = []
    for shift in (0.0, 0.03, -0.01):
        new = np.array(mesh.vertices)
        new[: len(large.vertices), 0] += shift
        new[len(large.vertices) :, 0] -= shift
        previous, current = vectors(old[:, None]), vectors(new[:, None])
        # Compare each warm query with a fresh traversal after the body has moved.
        eager.hints.fill(-1)
        for contact in (eager, graph):
            contact.query(points, previous, current, 0.15)
        torch.testing.assert_close(graph.planes, eager.planes, rtol=0, atol=0)
        planes.append(graph.planes.clone())
        old = new
    assert not torch.equal(planes[0], planes[1])
    assert not torch.equal(planes[1], planes[2])


def test_free_iteration_matches_separate_launches(weights):
    """Exercise both graph variants with the CPU network so this regression also runs without CUDA."""
    from eden.engine.solvers.nedo.stepper import kernel_free_iteration

    mesh = SolidMesh(np.vstack([np.zeros(3), np.eye(3)]), np.array([[0, 1, 2, 3]]))
    scene = create_nedo_scene(
        nedo_options=NedoOptions(
            checkpoint=str(weights), checkpoint_format="standalone", iterations=3, enable_self_contact=False
        ),
        show_viewer=False,
    )
    scene.add_entity(NedoMesh(mesh=mesh), material=NedoElastic())
    scene.build()
    try:
        solver = scene.nedo_solver
        engine = solver.stepper
        engine.step(solver)
        expected = solver.get_particles_pos().clone()
        history = engine.optimizer.history.last_update.to_numpy().copy()
        scene.reset()
        engine._particles_start(solver)
        engine._launch_inputs[True]()
        optimizer = engine.optimizer
        for iteration in range(3):
            engine._network()
            kernel_free_iteration(
                False,
                engine.sizes,
                engine.truncation.state,
                engine.scratch.applied,
                engine.forces.sizes,
                engine.forces.default_terms,
                optimizer.sizes,
                solver.nedo_info.dt,
                solver.nedo_state.particles.pos,
                solver.nedo_state.particles.pos_prev,
                engine.scratch.inertia,
                solver.nedo_info.particles,
                engine.forces.elements,
                engine.forces.buffers,
                optimizer.graph,
                optimizer.history,
                optimizer.scratch,
                solver.nedo_info.gravity,
                engine.scratch.pos_before,
            )
            if iteration < 2:
                engine._launch_inputs[False]()
        engine._launch_end()
        torch.testing.assert_close(solver.get_particles_pos(), expected, rtol=0, atol=0)
        np.testing.assert_array_equal(optimizer.history.last_update.to_numpy(), history)
    finally:
        scene.destroy()


def test_outfit_shared_body_and_panel_selection(recorded, weights, tmp_path):
    """Two separately authored pieces contact the same moving body and retain their IDs on export."""
    _, _, initial = recorded
    with np.load(tmp_path / "garment.npz") as archive:
        layer = dict(archive)
    np.savez(
        tmp_path / "top.npz",
        **(
            layer
            | {
                "cloth_positions": initial + [0, 0, 0.003],
                "cloth_vertex_ids": [2],
                "body_vertex_ids": [[1, 3, 5]],
                "barycentric": [[0.25, 0.25, 0.5]],
                "local_offset": [[0, 0, 0]],
            }
        ),
    )
    path = tmp_path / "test.yaml"
    plan = yaml.safe_load(path.read_text())
    plan["garment_files"] = ["garment.npz", "top.npz"]
    path.write_text(yaml.safe_dump(plan))
    outfit = load_example(path)
    np.testing.assert_array_equal(outfit.components, [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(outfit.mesh.faces, [[0, 1, 2], [3, 4, 5]])
    np.testing.assert_array_equal(outfit.garment["cloth_vertex_ids"], [5])
    np.testing.assert_array_equal(outfit.garment["body_vertex_ids"], [[1, 3, 5]])
    top = load_example(path, component_ids=[1])
    np.testing.assert_array_equal(top.components, [1, 1, 1])
    np.testing.assert_array_equal(top.mesh.faces, [[0, 1, 2]])
    np.testing.assert_array_equal(top.garment["cloth_vertex_ids"], [2])
    np.testing.assert_array_equal(top.garment["body_vertex_ids"], [[1, 3, 5]])
    with pytest.raises(ValueError, match="component_ids"):
        load_example(path, component_ids=[3])
    rollout(outfit, weights, tmp_path / "outfit", steps=2)
    with np.load(tmp_path / "outfit/rollout.npz") as data:
        np.testing.assert_array_equal(data["component_id"], outfit.components)
        np.testing.assert_allclose(data["positions"][0], outfit.start)
        assert np.isfinite(data["positions"]).all()
        assert not np.array_equal(data["body_positions"][0], data["body_positions"][-1])


def test_garment_selection_keeps_sewn_panels_together(tmp_path):
    from examples.recipes.nedo._garments import load_garments

    for name in ("a", "b"):
        np.savez(
            tmp_path / f"{name}.npz",
            rest=np.zeros((6, 3)),
            triangles=[[0, 1, 2], [3, 4, 5]],
            component_id=[2, 2, 2, 7, 7, 7],
            stitch_indices=[[1, 4, 5]],
            stitch_ratio=[0.5] if name == "a" else [[0.25]],
        )
    files = ["a.npz", "b.npz"]
    combined = load_garments(tmp_path, files)
    np.testing.assert_array_equal(combined["stitch_ratio"], [0.5, 0.25])
    np.testing.assert_array_equal(combined["stitch_indices"], [[1, 4, 5], [7, 10, 11]])
    with pytest.raises(ValueError, match="cuts a seam"):
        load_garments(tmp_path, files, [0, 1, 2])
    np.testing.assert_array_equal(load_garments(tmp_path, files, [2, 3])["stitch_indices"], [[1, 4, 5]])


def test_warp_contacts_require_cuda(recorded, weights, tmp_path):
    example, _, _ = recorded
    example.plan["solver"]["warp_contacts"] = True
    rollout(example, weights, tmp_path / "disabled", steps=2, warp_contacts=False)
    example.plan.pop("body_motion")
    example.plan["solver"].update(dat=True, reuse_contacts=True, collision_backend="counting")
    with pytest.raises(ValueError, match="CUDA"):
        rollout(example, weights, tmp_path / "unsupported", steps=2, warp_contacts=True)


def test_warp_rejects_ignored_material_overrides(recorded, weights):
    example, _, _ = recorded
    with pytest.raises(ValueError, match="soft_contact_ke"):
        example.build(weights, warp_contacts=True, soft_contact_ke=300)


def test_predictor_stretch_requires_garment_graph(recorded, weights):
    example, _, _ = recorded
    example.plan["solver"]["predictor_stretch"] = 2.0
    with pytest.raises(ValueError, match="warp_contacts=True"):
        example.build(weights)
    for invalid in (1.0, float("inf"), float("nan"), "2"):
        example.plan["solver"]["predictor_stretch"] = invalid
        with pytest.raises(ValueError, match="finite rest length ratio"):
            example.build(weights, warp_contacts=True)
