"""Tests of the coupled NeDO step of bodies and particles: ``eden.engine.solvers.nedo.rigid.step`` and the body phases
of ``eden.engine.solvers.nedo.stepper`` (spec 12.2, task S3.7).

The six rigid examples of newton-neural PR 8 run as Genesis scenes (``rigid/examples.py``) and are checked against the
PR's CPU float32 recordings (task S3.0) and against each example's own ``test_final`` (``rigid/rollouts.py``):

- step 1 from the recorded model arrays and start state within 1e-5 m and 1e-5 rad of the recording. The quadrants
  network is not the PR's torch network bit for bit (S3.1: within 5.3e-6 of every recorded call), so the iterate
  leaves the recording from the first update on;
- the example's criterion after its full rollout from the Genesis scene;
- PR 8's ``test_rigid_chain_follows_the_vbd_reference`` against its ``SolverVBD`` reference, recorded by
  ``tools/record_vbd_chain.py`` (``recordings/vbd_chain``), ``test_resting_box_stays_at_rest`` and
  ``test_distance_joint_holds_a_body``;
- reruns, a reset and a batch give the same bits.

The recordings come from ``NEDO_PROGRESS`` (or ``NEDO_RECORDINGS``); the tests that read them skip without it.
"""

import json

import genesis as gs
import numpy as np
import pytest
import quadrants as qd
import torch

from eden.engine.solvers.nedo import NedoColliderContact, NedoOptions, create_nedo_scene
from eden.engine.solvers.nedo.checkpoint import DEFORMABLE_WEIGHTS
from eden.engine.solvers.nedo.materials import NedoRigid
from eden.engine.solvers.nedo.network import NetworkTopology
from eden.engine.solvers.nedo.rigid import model as rigid_model
from eden.engine.solvers.nedo.rigid.forces import func_rb_kappa
from tests.engine.solvers.nedo.rigid.examples import (
    GRAVITY,
    RECORDINGS,
    RIGID_EXAMPLES,
    build_rigid_example,
    write_mjcf,
    xyzw_to_wxyz_pose,
)
from tests.engine.solvers.nedo.rigid.rollouts import (
    EXAMPLE_STEPS,
    body_poses,
    example_criterion,
    load_recorded_start,
    rotation_angles,
    run_example,
)

#: Step 1 against the recording: body origins in m, body rotations in rad (spec 12.11, S3.7).
STEP_ONE_POSITION, STEP_ONE_ANGLE = 1.0e-5, 1.0e-5
#: Shape margin of PR 8's test scenes with contact (``PR/tests/test_nedo.py:38``).
MARGIN = 0.0025


pytestmark = pytest.mark.usefixtures("genesis_on_cpu")


def _recording(name: str, file: str) -> dict[str, torch.Tensor]:
    path = RECORDINGS / name / file
    if not path.is_file():
        pytest.skip(f"No recording at {path}: set NEDO_PROGRESS (or NEDO_RECORDINGS) to the recordings of task S3.0.")
    return torch.load(path, weights_only=True)


def _state(solver) -> list[np.ndarray]:
    """Every array a NeDO step writes that the next step reads: the bodies and, with particles, the particles."""
    bodies = solver.nedo_bodies
    arrays = [bodies.q.to_numpy(), bodies.q_prev.to_numpy(), bodies.vel.to_numpy(), bodies.adaptive_scale.to_numpy()]
    history = solver.structs.rigid_optimizer.history
    arrays += [history.last_update.to_numpy(), history.older.to_numpy(), history.log_scale.to_numpy()]
    if solver.n_particles:
        particles = solver.nedo_state.particles
        arrays += [particles.pos.to_numpy(), particles.vel.to_numpy()]
    return arrays


# ----------------------------------------------------------------------------------------------------------------
# The examples against their recordings
# ----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", RIGID_EXAMPLES)
def test_step_one_matches_the_recording(name, tmp_path):
    """From the recorded model arrays and start state, the bodies after one NeDO step are within 1e-5 m and 1e-5 rad of
    the PR's CPU float32 recording.
    """
    model, run = _recording(name, "model.pt"), _recording(name, "cpu-fp32-run0.pt")
    scene, entities, _ = build_rigid_example(name, tmp_path)
    load_recorded_start(scene.nedo_solver, model, run)
    run_example(scene, entities, name, 1)
    q, reference = body_poses(scene.nedo_solver), xyzw_to_wxyz_pose(run["rollout/body_q"][0]).astype(np.float64)
    position = float(np.linalg.norm(q[:, :3] - reference[:, :3], axis=-1).max())
    angle = float(rotation_angles(q, reference).max())
    assert position <= STEP_ONE_POSITION, f"{name}: a body origin is {position:.3e} m from the recording"
    assert angle <= STEP_ONE_ANGLE, f"{name}: a body is turned {angle:.3e} rad from the recording"


def test_coupled_cloth_initialization_matches_recorded_fast_fall(tmp_path):
    """At step 62 the prediction exceeds the self-contact radius allowed in one Newton pass."""
    run = _recording("cloth_on_boxes", "cpu-fp32-run0.pt")
    scene, _, _ = build_rigid_example("cloth_on_boxes", tmp_path)
    solver = scene.nedo_solver
    particles = solver.nedo_state.particles
    stepper = solver.stepper
    for field, key in (
        (particles.pos, "particle_q"),
        (particles.vel, "particle_qd"),
        (stepper.optimizer.history.adaptive_scale, "adaptive_scale"),
    ):
        field.from_numpy(np.ascontiguousarray(run[f"step0062/pre/{key}"].numpy()[:, None]))
    stepper._particles_start(solver)
    np.testing.assert_allclose(
        particles.pos.to_numpy()[:, 0], run["step0062/init/particle_q"].numpy(), atol=1e-7, rtol=0
    )


@pytest.mark.slow
@pytest.mark.parametrize("name", RIGID_EXAMPLES)
def test_the_example_criterion_holds_after_the_full_rollout(name, tmp_path):
    """Each example, built from Genesis morphs and stepped for its recorded number of steps, passes its own
    ``test_final``.
    """
    scene, entities, _ = build_rigid_example(name, tmp_path)
    run_example(scene, entities, name, EXAMPLE_STEPS[name])
    result = example_criterion(scene.nedo_solver, name)
    assert result["pass"], f"{name} fails {result['failed']} after {EXAMPLE_STEPS[name]} steps: {result}"


@pytest.fixture
def genesis_without_fast_math(monkeypatch):
    """Genesis on the CPU in single precision with quadrants' fast math off for one test, then back to this module's
    setting. ``gs.init`` passes ``fast_math=not debug`` to ``qd.init``, so the fixture overrides it there; a fresh
    ``qd.init`` compiles every kernel again, with the setting in force at its first call.
    """
    qd_init = qd.init
    monkeypatch.setattr(qd, "init", lambda *args, **kwargs: qd_init(*args, **{**kwargs, "fast_math": False}))
    gs.destroy()
    gs.init(backend=gs.cpu, precision="32", seed=0, logging_level="warning", theme="raw")
    assert not qd.cfg.fast_math, "gs.init no longer reaches quadrants through qd.init; patch the call that passes it"
    yield
    monkeypatch.undo()
    gs.destroy()
    gs.init(backend=gs.cpu, precision="32", seed=0, logging_level="warning", theme="raw")


def test_coincident_joint_frames_have_zero_angular_error(genesis_without_fast_math):
    """A common rotation of aligned parent and child frames must leave no penalty torque."""

    @qd.kernel
    def relative(parent: qd.types.vector(4, qd.f32), child: qd.types.vector(4, qd.f32)) -> qd.types.vector(3, qd.f32):
        identity = qd.Vector([1.0, 0.0, 0.0, 0.0], dt=qd.f32)
        kappa, _ = func_rb_kappa(parent, child, identity, identity)
        return kappa

    for w in (3, 4, 7):
        q = np.array([w, 2, 1, 3], dtype=np.float64)
        q = (q / np.linalg.norm(q)).astype(np.float32)
        np.testing.assert_array_equal(relative(q, q).to_numpy(), np.zeros(3))


def test_rigid_chain_parts_from_the_recording_no_faster_than_the_pr_from_itself(genesis_without_fast_math, tmp_path):
    """rigid_chain is chaotic: the PR's own CPU rerun with other detail steps (run 9) is 34 mm from its run 0 after the
    480 steps, from 4e-11 m after step 1. With fast math off, the port from the recorded start is 1.9e-10 m from the
    recording after step 1 and stays within twice the PR's own distance after step 480 (the lead, S3.7).
    """
    model, run = _recording("rigid_chain", "model.pt"), _recording("rigid_chain", "cpu-fp32-run0.pt")
    rerun = RECORDINGS / "rigid_chain" / "pr-cpu-rerun-distance.json"
    if not rerun.is_file():
        pytest.skip(f"No {rerun}: the PR's rerun distance of task S3.7, next to the recording.")
    pr_distance = json.loads(rerun.read_text())["run9_vs_run0_step480_m"]
    scene, entities, _ = build_rigid_example("rigid_chain", tmp_path)
    load_recorded_start(scene.nedo_solver, model, run)
    run_example(scene, entities, "rigid_chain", EXAMPLE_STEPS["rigid_chain"])
    reference = run["rollout/body_q"][-1].numpy().astype(np.float64)
    distance = float(np.linalg.norm(body_poses(scene.nedo_solver)[:, :3] - reference[:, :3], axis=-1).max())
    assert distance <= 2.0 * pr_distance, (
        f"rigid_chain ends {1000 * distance:.2f} mm from the PR's CPU recording, more than twice the PR's own rerun "
        f"distance of {1000 * pr_distance:.2f} mm"
    )


# ----------------------------------------------------------------------------------------------------------------
# PR 8's solver tests on Genesis scenes
# ----------------------------------------------------------------------------------------------------------------


def _chain_mjcf(links: int) -> str:
    """``_chain_model`` of ``PR/tests/test_nedo.py``: boxes of half extents (0.1, 0.03, 0.03), link ``i`` at
    x = 0.1 + 0.2 i, z = 1.5, each hinged about y at its left end, the first to the world.
    """
    hx = 0.1
    lines = ['<mujoco model="nedo_vbd_chain">', '  <compiler angle="radian"/>', "  <worldbody>"]
    for i in range(links):
        indent = "    " + "  " * i
        pos = f"{hx} 0 1.5" if i == 0 else f"{2 * hx} 0 0"
        lines += [
            f'{indent}<body name="link{i}" pos="{pos}">',
            f'{indent}  <joint name="hinge{i}" type="hinge" pos="{-hx} 0 0" axis="0 1 0"/>',
            f'{indent}  <geom type="box" size="{hx} 0.03 0.03" density="1000"/>',
        ]
    lines += ["    " + "  " * i + "</body>" for i in reversed(range(links))]
    return "\n".join([*lines, "  </worldbody>", "</mujoco>"])


@pytest.mark.slow
def test_rigid_chain_follows_the_vbd_reference(tmp_path):
    """``PR/tests/test_nedo.py:812-827``: a swinging chain of four links converges to ``SolverVBD`` with NeDO's plain
    penalty objective; with 100 iterations per step it ends within 2 mm of the reference after 120 steps, and closer
    than a fifth of the distance with 10.
    """
    reference = _recording("vbd_chain", "cpu-run0.pt")
    file = write_mjcf(tmp_path, "vbd_chain", _chain_mjcf(4))
    for initialization in ("inertia-adaptive", "inertia-full"):
        error = {}
        for iterations in (10, 100):
            scene = create_nedo_scene(
                nedo_options=NedoOptions(iterations=iterations, initialization=initialization),
                sim_options=gs.options.SimOptions(dt=1.0 / 240.0, substeps=1, gravity=GRAVITY),
                show_viewer=False,
            )
            scene.add_entity(gs.morphs.MJCF(file=file), material=NedoRigid(friction=0.6, contact_ke=3.0e4))
            scene.build()
            for _ in range(120):
                scene.step()
            distance = np.linalg.norm(
                body_poses(scene.nedo_solver)[:, :3] - reference["vbd/body_q"].numpy()[:, :3], axis=-1
            )
            error[iterations] = float(distance.max())
        assert error[100] < 2.0e-3, f"{initialization}: {error}"
        assert error[100] < 0.2 * error[10], f"{initialization}: {error}"


@pytest.mark.parametrize("initialization", ["inertia-adaptive", "inertia-full", "inertia-velocity-only"])
def test_resting_box_stays_at_rest(initialization):
    """``PR/tests/test_nedo.py:844-856``: a free box on the ground rests where the quadratic law of its four corner
    records balances its weight, ``0.05 + 2 margin - m g / (4 k)``, after 300 steps, with every start of the iterate.
    """
    scene = create_nedo_scene(
        nedo_options=NedoOptions(collider_contact=NedoColliderContact(ke=3.0e4), initialization=initialization),
        sim_options=gs.options.SimOptions(dt=1.0 / 240.0, substeps=1, gravity=GRAVITY),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane(), name="ground")
    scene.add_entity(
        gs.morphs.Box(size=(0.12, 0.12, 0.1), pos=(0.0, 0.0, 0.058)), material=NedoRigid(friction=0.6, contact_ke=3.0e4)
    )
    scene.build()
    for _ in range(300):
        scene.step()
    solver = scene.nedo_solver
    mass = float(solver.rigid_model.body_mass[0])
    penetration = mass * 9.81 / (4 * 3.0e4)
    height = float(body_poses(solver)[0, 2])
    assert abs(height - (0.05 + 2 * MARGIN - penetration)) < 3.0e-4, f"{initialization}: the box rests at {height}"


def test_distance_joint_holds_a_body(monkeypatch):
    """``PR/tests/test_nedo.py:1316-1354``: two boxes hang from distance joints, one to the world and one between them,
    next to a free box. The joints are DISTANCE joints of the model, the joined pair is an edge of the body graph and
    one object, and over 60 steps the weight stretches each joint by under 1 mm while the free box falls 0.31 m.

    Genesis has no morph or MJCF element that authors a distance joint, and ``build_rigid_model`` makes none, so the
    test turns the free joints of the first two boxes into distance joints where the model builder adds them: the
    joint's type, parent, parent anchor, object and the range of its first DOF, as Newton's ``add_joint_distance``
    sets them. Everything after the model build is the scene's own.
    """
    length, top = 0.3, 1.5
    distance = {0: (-1, (0.0, 0.0, top), 0.0, length), 1: (0, (0.0, 0.0, 0.0), 0.5 * length, length)}
    add_joint = rigid_model._Builder._add_joint

    def add_distance_joint(builder, owner, source, link, links, welded, body, parent_body):
        add_joint(builder, owner, source, link, links, welded, body, parent_body)
        if body in distance:
            parent, anchor, lower, upper = distance[body]
            j, joint = len(builder.joint["type"]) - 1, builder.joint
            joint["type"][j], joint["parent"][j] = rigid_model.JOINT_DISTANCE, parent
            joint["X_p"][j] = np.array([*anchor, 1.0, 0.0, 0.0, 0.0])
            if parent >= 0:
                joint["articulation"][j] = joint["articulation"][parent]
            dof = joint["qd_start"][j]
            builder.dof["limit_lower"][dof], builder.dof["limit_upper"][dof] = lower, upper

    monkeypatch.setattr(rigid_model._Builder, "_add_joint", add_distance_joint)
    scene = create_nedo_scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 240.0, substeps=1, gravity=GRAVITY), show_viewer=False
    )
    for pos in ((0.0, 0.0, top - length), (0.0, 0.0, top - 2.0 * length), (1.0, 0.0, top - length)):
        scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=pos), material=NedoRigid())
    scene.build()
    model = scene.nedo_solver.rigid_model
    joint_distance, joint_free = rigid_model.JOINT_DISTANCE, rigid_model.JOINT_FREE
    assert model.joint_type.tolist() == [joint_distance, joint_distance, joint_free]
    topology = NetworkTopology.from_pairs(model.graph_pairs, model.body_count, model.body_group)
    assert topology.edge_count == model.body_count + 2  # one body pair in both directions
    assert model.body_object[0] == model.body_object[1] != model.body_object[2]
    anchor = np.array([0.0, 0.0, top])
    for _ in range(60):
        scene.step()
        position = body_poses(scene.nedo_solver)[:, :3]
        assert np.isfinite(position).all()
        # the weight stretches the joints by 0.2 mm and 0.1 mm
        assert abs(np.linalg.norm(position[0] - anchor) - length) < 1.0e-3
        assert abs(np.linalg.norm(position[1] - position[0]) - length) < 1.0e-3
    assert top - length - position[2, 2] > 0.25  # the free box falls 0.31 m in this time


# ----------------------------------------------------------------------------------------------------------------
# The step's structure, determinism and batches
# ----------------------------------------------------------------------------------------------------------------


def test_eager_quadrants_applies_to_both_networks(tmp_path):
    scene, _, _ = build_rigid_example(
        "box_on_soft", tmp_path, options={"network_backend": "quadrants", "cuda_graph": False}
    )
    try:
        stepper = scene.nedo_solver.stepper
        assert not stepper._network.network.use_graph
        assert not stepper.rigid.network.network.use_graph
    finally:
        scene.destroy()


def test_a_scene_of_bodies_alone_builds_no_particle_module(tmp_path):
    """box_stack has bodies and no particle: the stepper builds the body modules (body-body contact included) and none
    of the particles', and the bodies fall.
    """
    scene, _, _ = build_rigid_example("box_stack", tmp_path)
    stepper = scene.nedo_solver.stepper
    assert stepper.rigid is not None and stepper.rigid.pairs is not None
    assert stepper.rigid.shape_contacts is None
    assert (stepper.optimizer, stepper.forces, stepper.truncation) == (None, None, None)
    start = body_poses(scene.nedo_solver)[:, 2].copy()
    for _ in range(5):
        scene.step()
    assert (body_poses(scene.nedo_solver)[:, 2] < start).all()


def test_reruns_and_a_reset_give_the_same_bits(tmp_path):
    """The grasp scene (bodies, joints with drives, body-body and body-particle contact): two runs of 8 steps from a reset give
    the same bits, the reset restoring the bodies, the optimizer history and the particles.
    """
    scene, entities, _ = build_rigid_example("grasp", tmp_path)
    solver = scene.nedo_solver
    initial = _state(solver)
    run_example(scene, entities, "grasp", 8)
    first = _state(solver)
    scene.reset()
    for a, b in zip(_state(solver), initial, strict=True):
        np.testing.assert_array_equal(a, b)
    run_example(scene, entities, "grasp", 8)
    for a, b in zip(_state(solver), first, strict=True):
        np.testing.assert_array_equal(a, b)


def _offsets(n_envs: int) -> np.ndarray:
    """A different start offset of the gripper in each of ``n_envs`` environments, in m."""
    return np.stack([np.array([0.002 * b, -0.001 * b, 0.003 * b]) for b in range(n_envs)])


def test_an_environment_alone_gives_its_bits_in_a_batch(tmp_path):
    """The grasp scene in a batch of 4 environments, the gripper started at a different place in each: environment 2 has the
    bits of the same scene of one environment started where environment 2 is.
    """
    n_envs, b = 4, 2
    batch, batch_entities, _ = build_rigid_example("grasp", tmp_path, n_envs=n_envs)
    gripper = batch_entities[-1]
    start = gripper.get_links_pos()
    offsets = torch.as_tensor(_offsets(n_envs)[:, None, :], dtype=start.dtype, device=start.device)
    gripper.set_links_pose(pos=start + offsets)
    run_example(batch, batch_entities, "grasp", 8)
    q = body_poses(batch.nedo_solver, b)
    assert not np.array_equal(q, body_poses(batch.nedo_solver, 0)), "the environments of the batch did not start apart"
    alone, alone_entities, _ = build_rigid_example("grasp", tmp_path)
    gripper = alone_entities[-1]
    gripper.set_links_pose(pos=gripper.get_links_pos() + offsets[b])
    run_example(alone, alone_entities, "grasp", 8)
    for x, y in zip(_state(batch.nedo_solver), _state(alone.nedo_solver), strict=True):
        if x.ndim >= 2 and x.shape[1] == n_envs:
            x = x[:, b]
        elif x.ndim >= 3 and x.shape[2] == n_envs:
            x = x[:, :, b]
        np.testing.assert_array_equal(x, y.reshape(x.shape))


def test_a_body_that_leaves_the_finite_numbers_raises_at_the_next_step(tmp_path):
    """A body velocity set to nan makes the pose non-finite in the next step, which flags the environment; Genesis
    raises at the start of the step after.
    """
    scene, entities, _ = build_rigid_example("box_stack", tmp_path)
    entities[0].set_links_vel(vel=np.array([[np.nan, 0.0, 0.0]]))
    scene.step()
    with pytest.raises(gs.GenesisException, match="rigid body pose or velocity became non-finite"):
        scene.step()


def test_the_wrong_weights_for_the_bodies_are_refused_at_build(tmp_path):
    """``NedoOptions.rigid_checkpoint`` naming the deformable weights fails the build with the option named."""
    scene = create_nedo_scene(
        nedo_options=NedoOptions(rigid_checkpoint=DEFORMABLE_WEIGHTS),
        sim_options=gs.options.SimOptions(dt=1.0 / 240.0, substeps=1, gravity=GRAVITY),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.3)), material=NedoRigid())
    with pytest.raises(gs.GenesisException, match=r"NedoOptions\.rigid_checkpoint cannot be used.*NeDODeformable"):
        scene.build()
