"""Tests of the NeDO rigid optimizer around its network (``eden.engine.solvers.nedo.rigid.optimizer``).

Oracles:

- PR 8's rigid parity tensors (``tests/reference/nedo_rigid_parity.pt``), recorded from the training code: features,
  network outputs, the update and the transport of the history, as the PR's ``test_rigid_network_parity`` and
  ``test_rigid_history_transport_parity`` check its own kernels;
- PR 8's per-iteration dumps of the six rigid examples on the CPU in float32 (``recordings/<scene>/cpu-fp32-run0.pt`` of
  the progress folder, ``recordings/README-rigid.md``): each stage is fed the recorded inputs of that stage;
- PR 8's unit tests of the optimizer pieces (``tests/test_nedo.py`` 547-657, 968-1011, 1087-1187), with the arrays
  their solver would build written directly;
- the port itself: reruns, one environment against the same environment in a batch, reset of one environment.

The bodies' arrays (pose, force, torque, inverse mass, centre of mass) are built here from the recordings, in the
layout the optimizer reads (module docstring, "The bodies"). Every test runs on the CPU in single precision, the
configuration of the recordings.
"""

import math
import types

import genesis as gs
import numpy as np
import pytest
import quadrants as qd
import torch
from genesis.utils.data import DataKind, iter_data

from eden.engine.solvers.nedo.checkpoint import RIGID_WEIGHTS, fetch_nedo_weights, load_nedo_checkpoint
from eden.engine.solvers.nedo.network import NedoNetwork, NetworkTopology
from eden.engine.solvers.nedo.rigid.optimizer import NedoRigidOptimizer
from eden.utils.geom import transform_by_quat, transform_quat_by_quat
from tests.engine.solvers.nedo.recorded_scenes import PR8_ROOT, RECORDINGS
from tests.engine.solvers.nedo.rigid.examples import xyzw_to_wxyz_pose, xyzw_to_wxyz_quat

RIGID_SCENES = ("box_stack", "rigid_chain", "chain_on_ground", "box_on_soft", "cloth_on_boxes", "grasp")
RIGID_PARITY = PR8_ROOT / "newton_neural/tests/reference/nedo_rigid_parity.pt"
#: ``log(1e-4)``, the start log step scale of both parts in the packaged rigid weights.
START_LOG_SCALE = float(np.float32(math.log(1.0e-4)))
#: ``log(1e8)``, the carry ratio of the packaged rigid weights.
CARRY_RADIUS = math.log(1.0e8)


pytestmark = pytest.mark.usefixtures("genesis_on_cpu")


@pytest.fixture(scope="module")
def rigid_checkpoint():
    return load_nedo_checkpoint(fetch_nedo_weights(RIGID_WEIGHTS), model="NeDORigid")


@pytest.fixture(scope="module")
def parity() -> dict:
    if not RIGID_PARITY.is_file():
        pytest.skip(f"needs the rigid parity tensors of newton-neural PR 8 at {RIGID_PARITY} (set NEDO_PR8_ROOT)")
    return torch.load(RIGID_PARITY, weights_only=True)


def _scene_recording(scene: str) -> tuple[dict, dict]:
    """``model.pt`` and ``cpu-fp32-run0.pt`` of a rigid example, or a skip naming the missing files."""
    paths = [RECORDINGS / scene / "model.pt", RECORDINGS / scene / "cpu-fp32-run0.pt"]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        pytest.skip(f"needs the PR 8 rigid recordings {missing} (task S3.0; set NEDO_PROGRESS)")
    model, run = (torch.load(path, map_location="cpu", weights_only=True) for path in paths)
    return model, run


# ----------------------------------------------------------------------------------------------------------------
# The bodies' arrays (adapter for the bodies struct of the solver)
# ----------------------------------------------------------------------------------------------------------------


def _backend():
    return qd.Backend.NDARRAY if gs.use_ndarray else qd.Backend.FIELD


def vectors(values, size: int) -> qd.Tensor:
    """A quadrants array of ``size``-vectors of shape ``values.shape[:-1]``."""
    values = np.ascontiguousarray(values, dtype=np.float32)
    assert values.shape[-1] == size, values.shape
    array = qd.tensor(qd.types.vector(size, qd.f32), values.shape[:-1], backend=_backend())
    array.from_numpy(values)
    return array


def scalars(values) -> qd.Tensor:
    values = np.ascontiguousarray(values, dtype=np.float32)
    array = qd.tensor(qd.f32, values.shape, backend=_backend())
    array.from_numpy(values)
    return array


def env_mask(values) -> qd.Tensor:
    values = np.ascontiguousarray(values, dtype=np.int32)
    array = qd.tensor(qd.i32, values.shape, backend=_backend())
    array.from_numpy(values)
    return array


def per_env(values) -> np.ndarray:
    """(N, C) recorded rows as (N, 1, C): one environment."""
    return np.asarray(values, dtype=np.float32)[:, None]


def relative_error(value, expected) -> float:
    """The largest difference over the largest magnitude of ``expected`` (the difference itself when it is zero)."""
    value = np.asarray(value, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    scale = np.abs(expected).max() if expected.size else 0.0
    difference = np.abs(value - expected).max() if expected.size else 0.0
    return float(difference / scale) if scale > 0 else float(difference)


def recorded_optimizer(model: dict, checkpoint, n_envs: int = 1, **kwargs) -> NedoRigidOptimizer:
    return NedoRigidOptimizer.from_checkpoint(
        checkpoint,
        body_object=model["rnedo/body_object"].numpy(),
        group=model["rnedo/graph_group"].numpy(),
        n_envs=n_envs,
        **kwargs,
    )


def recorded_topology(model: dict) -> NetworkTopology:
    return NetworkTopology(
        model["rnedo/graph_source"].numpy(), model["rnedo/graph_row_ptr"].numpy(), model["rnedo/graph_group"].numpy()
    )


def detail_prefixes(run: dict) -> list[str]:
    """``stepNNNN/itKK/`` of every recorded iteration."""
    steps = sorted({key.split("/")[0] for key in run if key.startswith("step")})
    return [f"{s}/it{k:02d}/" for s in steps for k in range(100) if f"{s}/it{k:02d}/ropt/gradient" in run]


def load_history(opt: NedoRigidOptimizer, run: dict, prefix: str) -> None:
    """The history as the recorded iteration found it, before the transport (``ropt/pre_*``)."""
    h = opt.history
    h.rotation.from_numpy(per_env(xyzw_to_wxyz_quat(run[prefix + "ropt/pre_rotation"])))
    h.last_gradient.from_numpy(per_env(run[prefix + "ropt/pre_last_gradient"]))
    h.last_update.from_numpy(per_env(run[prefix + "ropt/pre_last_update"]))
    h.older.from_numpy(run[prefix + "ropt/pre_older"].numpy()[:, :, None])
    h.log_scale.from_numpy(run[prefix + "ropt/pre_log_scale"].numpy()[:, :, None])


def iteration_errors(opt: NedoRigidOptimizer, model: dict, run: dict, prefix: str) -> dict[str, float]:
    """Feed one recorded iteration stage by stage; the relative error of each output against the recording."""
    h, s = opt.history, opt.scratch
    inv_mass = scalars(model["solver/body_inv_mass_effective"].numpy())
    load_history(opt, run, prefix)
    if prefix.endswith("/it00/"):
        opt.start_step()
    body_q = vectors(per_env(xyzw_to_wxyz_pose(run[prefix + "forces/body_q"])), 7)
    opt.evaluate_inputs(
        inv_mass,
        body_q,
        vectors(per_env(run[prefix + "forces/body_force_total"]), 3),
        vectors(per_env(run[prefix + "forces/body_torque_total"]), 3),
    )
    errors = {
        "log_scale": relative_error(s.log_scale.to_numpy()[:, 0], run[prefix + "ropt/log_scale"]),
        "rotation": relative_error(h.rotation.to_numpy()[:, 0], xyzw_to_wxyz_quat(run[prefix + "ropt/rotation"])),
        "transported last_gradient": relative_error(
            h.last_gradient.to_numpy()[:, 0], run[prefix + "ropt/last_gradient"]
        ),
        "transported last_update": relative_error(h.last_update.to_numpy()[:, 0], run[prefix + "ropt/last_update"]),
        "transported older": relative_error(h.older.to_numpy()[:, :, 0], run[prefix + "ropt/older"]),
        "gradient": relative_error(s.gradient.to_numpy()[:, 0], run[prefix + "ropt/gradient"]),
        "peak": relative_error(s.peak.to_numpy()[:, 0], run[prefix + "ropt/peak"]),
        "scaled_squares": relative_error(s.scaled_squares.to_numpy()[:, 0], run[prefix + "ropt/scaled_squares"]),
        "rms": relative_error(s.rms.to_numpy()[:, 0], run[prefix + "ropt/rms"]),
        "features": relative_error(s.features.to_numpy()[:, 0], run[prefix + "ropt/features"]),
    }
    s.network_direction.from_numpy(per_env(run[prefix + "ropt/network_direction"]))
    s.new_log_scale.from_numpy(per_env(run[prefix + "ropt/network_new_log_scale"]))
    opt.evaluate_update(inv_mass)
    errors["direction"] = relative_error(s.direction.to_numpy()[:, 0], run[prefix + "ropt/direction"])
    proposed = s.proposed.to_numpy()[:, 0]
    filtered = s.update.to_numpy()[:, 0]
    recorded_proposed = run[prefix + "ropt/proposed"].numpy()
    recorded_filtered = run[prefix + "rapply/filtered_update"].numpy()
    errors["proposed"] = relative_error(proposed, recorded_proposed)
    errors["filtered_update"] = relative_error(filtered, recorded_filtered)
    # The filter must preserve the same rows exactly, even when the two backends round a proposal differently.
    np.testing.assert_array_equal(
        np.any(filtered != proposed, axis=1), np.any(recorded_filtered != recorded_proposed, axis=1), err_msg=prefix
    )
    pose = vectors(per_env(xyzw_to_wxyz_pose(run[prefix + "rapply/body_q_before"])), 7)
    opt.apply_update(vectors(model["model/body_com"].numpy(), 3), pose)
    errors["body_q after the update"] = relative_error(
        pose.to_numpy()[:, 0], xyzw_to_wxyz_pose(run[prefix + "rapply/body_q"])
    )
    # Commit detects truncation by exact comparison. Pair the recorded applied step with its own proposal
    # so a rounding difference between backends cannot trigger a spurious direction reconstruction.
    s.proposed.from_numpy(per_env(recorded_proposed))
    opt.commit(vectors(per_env(run[prefix + "rhistory/applied"]), 6))
    errors["stored direction"] = relative_error(s.direction.to_numpy()[:, 0], run[prefix + "rhistory/direction"])
    errors["group_flag"] = float(np.abs(s.flag.to_numpy()[:, 0] - run[prefix + "rhistory/group_flag"].numpy()).max())
    for name in ("last_gradient", "last_update"):
        errors[f"stored {name}"] = relative_error(getattr(h, name).to_numpy()[:, 0], run[prefix + f"rhistory/{name}"])
    errors["stored older"] = relative_error(h.older.to_numpy()[:, :, 0], run[prefix + "rhistory/older"])
    errors["stored log_scale"] = relative_error(h.log_scale.to_numpy()[:, :, 0], run[prefix + "rhistory/log_scale"])
    return errors


def worst_errors(scene: str, checkpoint) -> tuple[dict[str, float], int]:
    model, run = _scene_recording(scene)
    opt = recorded_optimizer(model, checkpoint)
    prefixes = detail_prefixes(run)
    assert prefixes, f"{scene}: the recording holds no rigid optimizer dump (stepNNNN/itKK/ropt/...)"
    worst: dict[str, float] = {}
    for prefix in prefixes:
        for name, value in iteration_errors(opt, model, run, prefix).items():
            worst[name] = max(worst.get(name, 0.0), value)
    return worst, len(prefixes)


# ----------------------------------------------------------------------------------------------------------------
# The training code (parity file)
# ----------------------------------------------------------------------------------------------------------------


def _parity_optimizer(parity: dict, checkpoint, n_envs: int = 1) -> NedoRigidOptimizer:
    """Two worlds as two step-scale groups (``Graph(pairs, 7, world)`` of the PR's test), the objects of the file."""
    return NedoRigidOptimizer.from_checkpoint(
        checkpoint, body_object=parity["object"].numpy(), group=parity["world"].numpy(), n_envs=n_envs
    )


def _parity_inv_mass(parity: dict) -> qd.Tensor:
    return scalars(np.where(parity["kinematic"].numpy(), 0.0, 1.0))


def _identity_poses(count: int, n_envs: int = 1) -> qd.Tensor:
    """Body poses at the origin with the identity wxyz rotation: the frames of the parity file are the world frame."""
    pose = np.zeros((count, n_envs, 7), dtype=np.float32)
    pose[..., 3] = 1.0
    return vectors(pose, 7)


def _load_parity_history(opt: NedoRigidOptimizer, parity: dict) -> None:
    kinematic = parity["kinematic"].numpy()[:, None]
    opt.history.last_gradient.from_numpy(per_env(np.where(kinematic, 0.0, parity["last_gradient"].numpy())))
    opt.history.last_update.from_numpy(per_env(np.where(kinematic, 0.0, parity["last_update"].numpy())))
    opt.history.older.from_numpy(np.where(kinematic, 0.0, parity["older"].numpy()).astype(np.float32)[:, :, None])
    opt.history.log_scale.from_numpy(parity["log_scale"].numpy().astype(np.float32)[:, :, None])


def parity_errors(parity: dict, checkpoint) -> dict[str, float]:
    """The PR's ``test_rigid_network_parity`` on the port: features from the recorded gradient and history, the
    quadrants network on the recorded features, the update from its outputs and from the recorded outputs.
    """
    opt = _parity_optimizer(parity, checkpoint)
    kinematic = parity["kinematic"].numpy()
    count = len(kinematic)
    inv_mass = _parity_inv_mass(parity)
    _load_parity_history(opt, parity)
    gradient = parity["gradient"].numpy().astype(np.float32)
    opt.evaluate_inputs(
        inv_mass, _identity_poses(count), vectors(per_env(-gradient[:, :3]), 3), vectors(per_env(-gradient[:, 3:]), 3)
    )
    s = opt.scratch
    errors = {"features (abs)": float(np.abs(s.features.to_numpy()[:, 0] - parity["features"].numpy()).max())}
    # the network of S3.1 on the recorded features
    s.features.from_numpy(per_env(parity["features"].numpy()))
    network = NedoNetwork(checkpoint, NetworkTopology.from_pairs(parity["pairs"].numpy(), count, parity["world"]), 1)
    opt.run_network(network)
    new_log_scale = s.new_log_scale.to_numpy()[:, 0]
    errors["new log scale (abs)"] = float(np.abs(new_log_scale - parity["new_log_scale"].numpy()).max())
    update = opt.evaluate_update(inv_mass).to_numpy()[:, 0]
    free = ~kinematic
    expected = parity["update"].numpy()
    errors["update with the port's network"] = relative_error(update[free], expected[free])
    errors["update with the port's network, per element"] = float(np.abs(update[free] / expected[free] - 1.0).max())
    errors["kinematic update rows (abs)"] = float(np.abs(update[kinematic]).max())
    errors["kinematic feature rows (abs)"] = float(np.abs(s.features.to_numpy()[kinematic]).max())
    direction = s.direction.to_numpy()[:, 0]
    errors["stored direction of free bodies"] = float(
        np.abs(direction[free] - s.network_direction.to_numpy()[free, 0]).max()
    )
    # the recorded network outputs
    s.network_direction.from_numpy(per_env(parity["direction"].numpy()))
    s.new_log_scale.from_numpy(per_env(parity["new_log_scale"].numpy()))
    update = opt.evaluate_update(inv_mass).to_numpy()[:, 0]
    errors["update with the recorded network outputs"] = relative_error(update[free], expected[free])
    return errors


def test_features_and_update_match_the_training_recording(parity, rigid_checkpoint):
    """S3.6 acceptance (``nedo_rigid_parity.pt``): features within 1e-5, the update within 1e-4 of the largest recorded
    one, the new log scale within 1e-4, kinematic rows zero; the history keeps the network's direction exactly.
    """
    errors = parity_errors(parity, rigid_checkpoint)
    assert errors["features (abs)"] <= 1.0e-5, errors
    assert errors["new log scale (abs)"] <= 1.0e-4, errors
    assert errors["update with the port's network"] <= 1.0e-4, errors
    assert errors["update with the port's network, per element"] <= 1.0e-3, errors  # the PR's own bound
    assert errors["update with the recorded network outputs"] <= 1.0e-6, errors
    assert errors["kinematic update rows (abs)"] == 0.0, errors
    assert errors["kinematic feature rows (abs)"] == 0.0, errors
    assert errors["stored direction of free bodies"] == 0.0, errors


def test_history_transport_matches_the_training_recording(parity, rigid_checkpoint):
    """``PR/tests:474-490``: the history in the frame of a turned body equals the training code's transport within
    1e-5 of its largest value, and the stored rotation becomes the new one.
    """
    opt = _parity_optimizer(parity, rigid_checkpoint)
    count = len(parity["world"])
    h = opt.history
    h.rotation.from_numpy(per_env(xyzw_to_wxyz_quat(parity["old_q"])))
    h.last_gradient.from_numpy(per_env(parity["last_gradient"].numpy()))
    h.last_update.from_numpy(per_env(parity["last_update"].numpy()))
    h.older.from_numpy(parity["older"].numpy().astype(np.float32)[:, :, None])
    new_q = xyzw_to_wxyz_quat(parity["new_q"])
    poses = np.concatenate((np.zeros((count, 3)), new_q), -1)
    zeros = vectors(np.zeros((count, 1, 3)), 3)
    opt.evaluate_inputs(_parity_inv_mass(parity), vectors(per_env(poses), 7), zeros, zeros)
    for name, value in (
        ("last_gradient", h.last_gradient.to_numpy()[:, 0]),
        ("last_update", h.last_update.to_numpy()[:, 0]),
        ("older", h.older.to_numpy()[:, :, 0]),
    ):
        assert relative_error(value, parity["moved_" + name]) <= 1.0e-5, name
    assert np.array_equal(h.rotation.to_numpy()[:, 0], new_q.astype(np.float32))


# ----------------------------------------------------------------------------------------------------------------
# PR 8 on the CPU in float32 (recordings)
# ----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scene", RIGID_SCENES)
def test_each_stage_matches_the_pr_cpu_recording(scene, rigid_checkpoint):
    """S3.6 acceptance: fed the recorded history before the transport, the recorded forces and the recorded network
    outputs at every detail iteration, every ``ropt/*``, ``rapply/*`` and ``rhistory/*`` output within 1e-6 of the
    PR's CPU float32 run (relative to its largest magnitude), and the same group flags.

    Without fast math every output equals the recording bit for bit: the kernels follow the operation order of the
    PR's Warp code, and the object reductions run in body order, as the PR's CPU atomics do. Under fast math (the test
    suite's setting) the compiler reassociates and contracts the float32 arithmetic, which moves the last bits (a few
    1e-7 on the recordings); the network's direction and the carry clamp pass through unchanged either way.
    """
    worst, _ = worst_errors(scene, rigid_checkpoint)
    exact = ("log_scale", "rotation", "group_flag", "direction", "stored direction", "stored last_update")
    if not qd.lang.impl.current_cfg().fast_math:
        exact = tuple(worst)
    for name in exact:
        assert worst[name] == 0.0, (name, worst)
    for name, value in worst.items():
        assert value <= 1.0e-6, (name, worst)


def test_the_carry_clamp_acts_where_the_recording_shows_it(rigid_checkpoint):
    """box_stack's carried log scale reaches -39.5 by step 13 and starts that step clamped to ``log(1e-4 / 1e8)``."""
    model, run = _scene_recording("box_stack")
    before = run["step0013/it00/ropt/pre_log_scale"].numpy()
    assert before.min() < START_LOG_SCALE - CARRY_RADIUS - 1.0
    opt = recorded_optimizer(model, rigid_checkpoint)
    opt.history.log_scale.from_numpy(before[:, :, None])
    opt.start_step()
    assert np.array_equal(opt.history.log_scale.to_numpy()[:, :, 0], run["step0013/it00/ropt/log_scale"].numpy())


# ----------------------------------------------------------------------------------------------------------------
# PR 8's unit tests of the optimizer pieces
# ----------------------------------------------------------------------------------------------------------------


def _optimizer(group, body_object=None, n_envs: int = 1, **kwargs) -> NedoRigidOptimizer:
    group = np.asarray(group)
    return NedoRigidOptimizer(
        body_object=group if body_object is None else body_object,
        group=group,
        n_envs=n_envs,
        initial_log_scale=[-9.0, -7.0],
        carry_log_scale_bounds=([-9.0 - CARRY_RADIUS, -7.0 - CARRY_RADIUS], [-9.0 + CARRY_RADIUS, -7.0 + CARRY_RADIUS]),
        **kwargs,
    )


def test_history_store():
    """``PR/tests:547-588``: the history shifts the stored pairs by one iteration and takes the new step scale; a group
    with a value that is not finite, in a node (a proposed update) or in its step scale, gets the start history.
    """
    rng = np.random.default_rng(3)
    nodes, width = 7, 24  # a history window of 3
    group = np.array([0, 0, 0, 1, 1, 2, 2])
    opt = _optimizer(group)
    gradient, update, proposed = (rng.standard_normal((nodes, 1, 6)).astype(np.float32) for _ in range(3))
    proposed[4, 0, 2] = np.nan  # a node of group 1
    old = {
        "last_gradient": rng.standard_normal((nodes, 1, 6)).astype(np.float32),
        "last_update": rng.standard_normal((nodes, 1, 6)).astype(np.float32),
        "older": rng.standard_normal((nodes, width, 1)).astype(np.float32),
    }
    new_scale = rng.standard_normal((3, 1, 2)).astype(np.float32)
    new_scale[2, 0, 1] = np.inf  # the step scale of group 2
    for name, value in old.items():
        getattr(opt.history, name).from_numpy(value)
    s = opt.scratch
    s.gradient.from_numpy(gradient)
    s.direction.from_numpy(update)
    s.proposed.from_numpy(proposed)
    s.new_log_scale.from_numpy(new_scale)
    opt.commit(vectors(proposed, 6))  # applied as proposed: the direction is kept
    assert s.flag.to_numpy()[:, 0].tolist() == [0, 1, 1]
    kept = group == 0
    shifted = np.concatenate((old["last_gradient"][:, 0], old["last_update"][:, 0], old["older"][:, :, 0]), -1)
    for name, expected in (
        ("last_gradient", gradient[:, 0]),
        ("last_update", update[:, 0]),
        ("older", shifted[:, :width]),
    ):
        value = getattr(opt.history, name).to_numpy()
        value = value[:, :, 0] if name == "older" else value[:, 0]
        assert np.array_equal(value[kept], expected[kept]), name
        assert np.abs(value[~kept]).max() == 0.0, name
    log_scale = opt.history.log_scale.to_numpy()[:, :, 0]
    assert np.array_equal(log_scale[0], new_scale[0, 0])
    assert log_scale[1:].tolist() == [[-9.0, -7.0], [-9.0, -7.0]]


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``v`` rotated by unit wxyz quaternions ``q``, in float64."""
    return transform_by_quat(np.asarray(v, dtype=np.float64), np.asarray(q, dtype=np.float64))


def test_applied_direction():
    """``PR/tests:591-623``: a body whose update the solver applied unchanged keeps the direction of the network bit
    for bit; a body whose update the solver shortened gets the applied step in its frame over the step scale.
    """
    rng = np.random.default_rng(5)
    rotation = rng.standard_normal((3, 4))
    rotation /= np.linalg.norm(rotation, axis=-1, keepdims=True)
    rotation = rotation.astype(np.float32)
    direction = np.tanh(rng.standard_normal((3, 6))).astype(np.float32)
    opt = _optimizer([0, 0, 0])
    inv_mass = scalars(np.ones(3))
    poses = np.concatenate((np.zeros((3, 3), dtype=np.float32), rotation), -1)
    zeros = vectors(np.zeros((3, 1, 3)), 3)
    opt.evaluate_inputs(inv_mass, vectors(per_env(poses), 7), zeros, zeros)
    s = opt.scratch
    s.network_direction.from_numpy(per_env(direction))
    s.new_log_scale.from_numpy(np.array([[[-8.0, -6.5]]], dtype=np.float32))
    proposed = opt.evaluate_update(inv_mass).to_numpy()
    step = np.exp([-8.0] * 3 + [-6.5] * 3) * direction
    expected = np.concatenate((_quat_rotate(rotation, step[:, :3]), _quat_rotate(rotation, step[:, 3:])), -1)
    assert relative_error(proposed[:, 0], expected) <= 1.0e-6
    applied = proposed.copy()
    applied[1] *= 0.25  # shortened by a truncation
    applied[2] = 0.0  # not applied
    opt.commit(vectors(applied, 6))
    stored = s.direction.to_numpy()[:, 0]
    assert np.array_equal(stored[0], direction[0])
    np.testing.assert_allclose(stored[1], 0.25 * direction[1], rtol=1.0e-4, atol=1.0e-6)
    assert np.abs(stored[2]).max() == 0.0
    assert np.array_equal(opt.history.last_update.to_numpy()[:, 0], stored)


def test_update_filter():
    """``PR/tests:626-640``: the solver applies no row of a kinematic body and no row that is not finite; every other
    row it applies bit for bit.
    """
    rng = np.random.default_rng(7)
    opt = _optimizer([0, 0, 0, 0])
    inv_mass = scalars([1.0, 1.0, 0.0, 2.0])  # body 2 is kinematic
    zeros = vectors(np.zeros((4, 1, 3)), 3)
    opt.evaluate_inputs(inv_mass, _identity_poses(4), zeros, zeros)
    direction = np.tanh(rng.standard_normal((4, 1, 6))).astype(np.float32)
    direction[1, 0, 4] = np.nan
    opt.scratch.network_direction.from_numpy(direction)
    opt.scratch.new_log_scale.from_numpy(np.array([[[-1.0, -2.0]]], dtype=np.float32))
    update = opt.evaluate_update(inv_mass).to_numpy()[:, 0]
    proposed = opt.scratch.proposed.to_numpy()[:, 0]
    assert np.array_equal(update[[0, 3]], proposed[[0, 3]]) and np.abs(update[[0, 3]]).min() > 0.0
    assert np.abs(update[[1, 2]]).max() == 0.0
    assert np.abs(proposed[2]).max() == 0.0 and np.abs(opt.scratch.direction.to_numpy()[2]).max() == 0.0


def test_apply_update_moves_the_centre_of_mass_and_turns_about_it():
    """``apply_body_update``: the centre of mass moves by ``dx``; the rotation turns by ``w`` on the left, through the
    small-angle form below 1e-7 rad; the origin follows from the moved centre of mass.
    """
    com = np.array([[0.1, -0.2, 0.05], [0.0, 0.3, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    rotation = np.array([[1.0, 0.0, 0.0, 0.0], [math.cos(0.3), 0.0, 0.0, math.sin(0.3)], [0.8, 0.6, 0.0, 0.0]])
    # The second body's origin is small compared with its COM offset, so adding and subtracting
    # that offset would change the pose even though its update is zero.
    poses = np.concatenate((np.array([[1.0, 2.0, 3.0], [0.01, -0.01, 0.5], [0.0, 0.0, 0.0]]), rotation), -1)
    update = np.array(
        [[0.01, 0.0, -0.02, 0.0, 0.0, 0.2], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 5.0e-8, 0.0, 0.0]]
    )
    opt = _optimizer([0, 0, 0])
    pose = vectors(per_env(poses), 7)
    opt.apply_update(vectors(com, 3), pose, vectors(per_env(update), 6))
    moved = pose.to_numpy()[:, 0].astype(np.float64)
    com_before = poses[:, :3] + _quat_rotate(rotation, com.astype(np.float64))
    com_after = moved[:, :3] + _quat_rotate(moved[:, 3:], com.astype(np.float64))
    np.testing.assert_allclose(com_after, com_before + update[:, :3], atol=1.0e-6)
    half = 0.1  # body 0 turns 0.2 rad about z from the identity
    np.testing.assert_allclose(moved[0, 3:], [math.cos(half), 0.0, 0.0, math.sin(half)], atol=1.0e-7)
    assert np.array_equal(moved[1], poses[1].astype(np.float32))  # no update: the pose stays bit for bit
    dq = np.array([1.0, 2.5e-8, 0.0, 0.0])  # normalize(quat(1, w / 2))
    expected = transform_quat_by_quat(rotation[2], dq / np.linalg.norm(dq))
    np.testing.assert_allclose(moved[2, 3:], expected, atol=1.0e-7)


def test_groups_and_objects():
    """``PR/tests:968-985``: a chain of three links and two free boxes are three objects. With ``scale_by="world"`` the
    five bodies share one pair of step scales; with ``"articulation"`` each object has its own. The free count of an
    object counts its free bodies, at every iteration.
    """
    body_object = np.array([0, 0, 0, 1, 2])
    world = _optimizer(np.zeros(5, dtype=np.int64), body_object=body_object)
    assert (world.sizes.groups, world.sizes.objects) == (1, 3)
    assert world.history.log_scale.to_numpy().shape == (1, 2, 1)  # translation [m], rotation [rad]
    articulation = _optimizer(body_object)
    assert articulation.sizes.groups == 3
    assert articulation.graph.group.to_numpy().tolist() == body_object.tolist()
    zeros = vectors(np.zeros((5, 1, 3)), 3)
    world.evaluate_inputs(scalars(np.ones(5)), _identity_poses(5), zeros, zeros)
    assert world.scratch.free_count.to_numpy()[:, 0].tolist() == [3.0, 1.0, 1.0]
    world.evaluate_inputs(scalars([1.0, 0.0, 1.0, 1.0, 0.0]), _identity_poses(5), zeros, zeros)
    assert world.scratch.free_count.to_numpy()[:, 0].tolist() == [2.0, 1.0, 0.0]


def test_gradient_rms_is_per_object_and_part():
    """``PR/tests:988-1011``: the force and the torque of a gradient have one RMS each over the free bodies of an
    object; a kinematic body does not count, and an object with a zero gradient gives no division by zero.
    """
    gradient = np.array(
        [
            [3.0, 0.0, 4.0, 0.0, 0.0, 0.2],
            [0.0, 12.0, 0.0, 0.1, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # kinematic: zero row
            [1.0e30, 0.0, 0.0, 0.0, 2.0, 0.0],  # its own object; the square of the force is above float32
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # its own object, at rest
        ],
        dtype=np.float32,
    )
    body_object = np.array([0, 0, 0, 1, 2])
    opt = _optimizer(np.zeros(5, dtype=np.int64), body_object=body_object)
    opt.evaluate_inputs(
        scalars([1.0, 1.0, 0.0, 1.0, 1.0]),
        _identity_poses(5),
        vectors(per_env(-gradient[:, :3]), 3),
        vectors(per_env(-gradient[:, 3:]), 3),
    )
    inputs = opt.scratch.features.to_numpy()[:, 0, :6]
    force = math.sqrt((9.0 + 16.0 + 144.0) / 6.0)
    torque = math.sqrt((0.04 + 0.01) / 6.0)
    rms = np.array(
        [[force] * 3 + [torque] * 3] * 3 + [[1.0e30 / math.sqrt(3.0)] * 3 + [2.0 / math.sqrt(3.0)] * 3] + [[1.0] * 6]
    )
    expected = 10.0 * np.tanh(gradient.astype(np.float64) / rms / 10.0)
    np.testing.assert_allclose(inputs, expected, rtol=2.0e-6, atol=1.0e-12)


@pytest.mark.parametrize(
    "option, keeps_scale, keeps_vectors",
    [("carry", True, True), ("clear", False, False), ("keep_scale", True, False), ("reset_scale", False, True)],
)
def test_history_at_step_start(option, keeps_scale, keeps_vectors):
    """``PR/tests:1087-1109``: ``"carry"`` (the default) keeps the history into the next step; the other three options
    clear what they name.
    """
    opt = _optimizer([0, 0, 0], history_at_step_start=option)
    assert (_optimizer([0, 0, 0]).history_at_step_start, opt.history_at_step_start) == ("carry", option)
    opt.history.last_gradient.from_numpy(np.full((3, 1, 6), 0.5, dtype=np.float32))
    opt.history.last_update.from_numpy(np.full((3, 1, 6), 0.5, dtype=np.float32))
    opt.history.older.from_numpy(np.full((3, 24, 1), 0.5, dtype=np.float32))
    before = np.array([[[-6.0], [-5.0]]], dtype=np.float32)
    opt.history.log_scale.from_numpy(before)
    opt.start_step()
    for name in ("last_gradient", "last_update", "older"):
        assert np.all(getattr(opt.history, name).to_numpy() == (0.5 if keeps_vectors else 0.0)), name
    expected = before if keeps_scale else np.array([[[-9.0], [-7.0]]], dtype=np.float32)
    assert np.array_equal(opt.history.log_scale.to_numpy(), expected)


def test_carried_scale_moves_to_the_nearer_bound(rigid_checkpoint):
    """``PR/tests:1110-1119``: a carried log step scale outside the carry ratio of the checkpoint moves to the nearer
    bound at the start of a step; a scale that is not a number stays, as in the PR.
    """
    opt = NedoRigidOptimizer.from_checkpoint(rigid_checkpoint, body_object=[0, 0], group=[0, 1], n_envs=1)
    opt.history.log_scale.from_numpy(
        np.array(
            [[[START_LOG_SCALE - CARRY_RADIUS - 3.0], [START_LOG_SCALE + CARRY_RADIUS + 3.0]], [[np.nan], [-12.0]]],
            dtype=np.float32,
        )
    )
    opt.start_step()
    value = opt.history.log_scale.to_numpy()[:, :, 0]
    np.testing.assert_allclose(value[0], [START_LOG_SCALE - CARRY_RADIUS, START_LOG_SCALE + CARRY_RADIUS], rtol=1e-6)
    assert np.isnan(value[1, 0]) and value[1, 1] == -12.0


def test_history_stores_the_direction(rigid_checkpoint):
    """``PR/tests:1122-1134``: the history holds the direction of the network, a value in (-1, 1) with no unit, not
    the step, which is far below 1. The optimizer and the quadrants network run the ten iterations of rigid_chain's
    second step on the recorded iterates and forces, from the recorded history at the step start.
    """
    model, run = _scene_recording("rigid_chain")
    opt = recorded_optimizer(model, rigid_checkpoint)
    network = NedoNetwork(rigid_checkpoint, recorded_topology(model), 1)
    inv_mass = scalars(model["solver/body_inv_mass_effective"].numpy())
    load_history(opt, run, "step0002/it00/")
    opt.start_step()
    for k in range(10):
        prefix = f"step0002/it{k:02d}/"
        opt.evaluate_inputs(
            inv_mass,
            vectors(per_env(xyzw_to_wxyz_pose(run[prefix + "forces/body_q"])), 7),
            vectors(per_env(run[prefix + "forces/body_force_total"]), 3),
            vectors(per_env(run[prefix + "forces/body_torque_total"]), 3),
        )
        opt.run_network(network)
        opt.evaluate_update(inv_mass)
        opt.commit()
    assert float(np.exp(opt.history.log_scale.to_numpy()).max()) < 1.0e-2
    largest = float(np.abs(opt.history.last_update.to_numpy()).max())
    assert 1.0e-3 < largest <= 1.0 + 1.0e-5
    assert opt.history.older.to_numpy().shape == (6, 24, 1)


def test_non_finite_update_is_zeroed_and_its_group_restarts():
    """``PR/tests:1136-1157``: a row of an update that is not finite is not applied, and the history of its group
    starts again; the other group keeps its own.
    """
    opt = _optimizer([0, 0, 1])  # a chain of two links and a free box, scale_by="articulation"
    inv_mass = scalars(np.ones(3))
    rng = np.random.default_rng(11)
    pose = _identity_poses(3)
    opt.evaluate_inputs(
        inv_mass, pose, vectors(rng.standard_normal((3, 1, 3)), 3), vectors(rng.standard_normal((3, 1, 3)), 3)
    )
    direction = np.tanh(rng.standard_normal((3, 1, 6))).astype(np.float32)
    direction[2, 0, 0] = np.nan  # the free box
    opt.scratch.network_direction.from_numpy(direction)
    opt.scratch.new_log_scale.from_numpy(np.array([[[-8.0, -6.0]], [[-8.5, -6.5]]], dtype=np.float32))
    update = opt.evaluate_update(inv_mass).to_numpy()
    assert np.abs(update[2]).max() == 0.0
    opt.apply_update(vectors(np.zeros((3, 3)), 3), pose)
    assert np.isfinite(pose.to_numpy()).all()
    opt.commit()
    log_scale = opt.history.log_scale.to_numpy()[:, :, 0]
    assert log_scale[1].tolist() == [-9.0, -7.0]  # the start history
    assert np.abs(opt.history.last_update.to_numpy()[2]).max() == 0.0
    assert log_scale[0].tolist() == [-8.0, -6.0]  # the chain keeps its own


def test_reset_restarts_only_the_masked_environments():
    """``PR/tests:1160-1180`` per environment: the masked environments get zero stored vectors and the initial log step
    scale; the others keep theirs. ``reset()`` restarts every environment.
    """
    opt = _optimizer([0, 0, 0], n_envs=3)
    opt.history.last_gradient.from_numpy(np.ones((3, 3, 6), dtype=np.float32))
    opt.history.last_update.from_numpy(np.ones((3, 3, 6), dtype=np.float32))
    opt.history.older.from_numpy(np.ones((3, 24, 3), dtype=np.float32))
    opt.history.log_scale.from_numpy(np.full((1, 2, 3), -6.0, dtype=np.float32))
    opt.reset(env_mask([0, 1, 0]))
    for name in ("last_gradient", "last_update"):
        value = getattr(opt.history, name).to_numpy()
        assert np.all(value[:, 1] == 0.0) and np.all(value[:, [0, 2]] == 1.0), name
    older = opt.history.older.to_numpy()
    assert np.all(older[:, :, 1] == 0.0) and np.all(older[:, :, [0, 2]] == 1.0)
    assert opt.history.log_scale.to_numpy()[0, :, :].tolist() == [[-6.0, -9.0, -6.0], [-6.0, -7.0, -6.0]]
    opt.reset()
    assert np.all(opt.history.last_update.to_numpy() == 0.0) and np.all(opt.history.older.to_numpy() == 0.0)
    assert opt.history.log_scale.to_numpy()[0, :, :].tolist() == [[-9.0] * 3, [-7.0] * 3]


def test_every_history_array_has_the_environment_last():
    """``scene.reset(state, envs_idx)`` selects the environments of a STATE array on its last axis."""
    opt = _optimizer([0, 0, 1, 1], n_envs=3)
    holder = types.SimpleNamespace(optimizer=opt.data)
    states = [item for item in iter_data(holder, "optimizer") if item.kind == DataKind.STATE]
    assert {item.name.rsplit(".", 1)[-1] for item in states} == {
        "rotation",
        "last_gradient",
        "last_update",
        "older",
        "log_scale",
    }
    for item in states:
        assert item.array.shape[-1] == 3, (item.name, item.array.shape)


# ----------------------------------------------------------------------------------------------------------------
# Determinism
# ----------------------------------------------------------------------------------------------------------------


def _batch_run(checkpoint, envs: list[int]) -> dict[str, np.ndarray]:
    """Three iterations of grasp's first recorded step in the environments ``envs`` of four perturbed copies, each
    with its own iterate, forces and history; the quadrants network, every update applied.
    """
    model, run = _scene_recording("grasp")
    n = len(envs)
    opt = recorded_optimizer(model, checkpoint, n_envs=n)
    network = NedoNetwork(checkpoint, recorded_topology(model), n)
    rng = np.random.default_rng(5)
    count = int(model["rnedo/node_count"])
    noise = rng.standard_normal((4, 5, count, 6)).astype(np.float32)
    prefix = "step0002/it00/"
    pose = np.stack([xyzw_to_wxyz_pose(run[prefix + "forces/body_q"]) for _ in envs], 1)
    pose[:, :, :3] += np.stack([1.0e-3 * noise[b, 0, :, :3] for b in envs], 1)
    force = np.stack([run[prefix + "forces/body_force_total"].numpy() * (1.0 + 0.1 * b) for b in envs], 1)
    torque = np.stack([run[prefix + "forces/body_torque_total"].numpy() + 0.01 * noise[b, 1, :, :3] for b in envs], 1)
    h = opt.history
    h.rotation.from_numpy(np.stack([xyzw_to_wxyz_quat(run[prefix + "ropt/pre_rotation"]) for _ in envs], 1))
    h.last_gradient.from_numpy(
        np.stack([run[prefix + "ropt/pre_last_gradient"].numpy() + noise[b, 2] for b in envs], 1)
    )
    h.last_update.from_numpy(np.stack([np.tanh(noise[b, 3]) for b in envs], 1))
    h.older.from_numpy(np.stack([np.tile(noise[b, 4], 4) for b in envs], -1))
    h.log_scale.from_numpy(np.stack([run[prefix + "ropt/pre_log_scale"].numpy() - 0.5 * b for b in envs], -1))
    inv_mass = scalars(model["solver/body_inv_mass_effective"].numpy())
    com = vectors(model["model/body_com"].numpy(), 3)
    pose, force, torque = vectors(pose, 7), vectors(force, 3), vectors(torque, 3)
    outputs = {}
    opt.start_step()
    for k in range(3):
        opt.evaluate_inputs(inv_mass, pose, force, torque)
        opt.run_network(network)
        opt.evaluate_update(inv_mass)
        opt.apply_update(com, pose)
        opt.commit()
        for name in ("features", "proposed", "update", "rms", "direction"):
            outputs[f"{name}{k}"] = getattr(opt.scratch, name).to_numpy()
    outputs["body_q"] = pose.to_numpy()
    for name in ("rotation", "last_gradient", "last_update"):
        outputs[name] = getattr(h, name).to_numpy()
    for name in ("older", "log_scale"):
        outputs[name] = np.moveaxis(getattr(h, name).to_numpy(), -1, 1)  # (X, B, ...) like the others
    return outputs


def test_reruns_give_the_same_bits(rigid_checkpoint):
    first = _batch_run(rigid_checkpoint, [0, 1, 2, 3])
    again = _batch_run(rigid_checkpoint, [0, 1, 2, 3])
    for name, value in first.items():
        assert np.array_equal(value, again[name], equal_nan=True), name


def test_an_environment_alone_gives_its_bits_in_a_batch(rigid_checkpoint):
    batch = _batch_run(rigid_checkpoint, [0, 1, 2, 3])
    for b in range(4):
        alone = _batch_run(rigid_checkpoint, [b])
        for name, value in alone.items():
            assert np.array_equal(value[:, 0], batch[name][:, b], equal_nan=True), (name, b)


# ----------------------------------------------------------------------------------------------------------------
# Arguments
# ----------------------------------------------------------------------------------------------------------------


def test_bad_arguments_raise_with_the_values(rigid_checkpoint):
    good = {
        "body_object": np.array([0, 0, 1]),
        "group": np.zeros(3, dtype=np.int64),
        "n_envs": 1,
        "initial_log_scale": [-9.0, -9.0],
        "carry_log_scale_bounds": ([-27.0, -27.0], [9.0, 9.0]),
    }
    with pytest.raises(ValueError, match="no bodies"):
        NedoRigidOptimizer(**{**good, "body_object": np.zeros(0), "group": np.zeros(0)})
    with pytest.raises(ValueError, match=r"body_object must hold the ids 0..K-1 .* got \[0, 2\]"):
        NedoRigidOptimizer(**{**good, "body_object": np.array([0, 0, 2])})
    with pytest.raises(ValueError, match=r"group has shape \(2,\); expected \(3,\)"):
        NedoRigidOptimizer(**{**good, "group": np.zeros(2)})
    with pytest.raises(ValueError, match="history_at_step_start='keep'"):
        NedoRigidOptimizer(**good, history_at_step_start="keep")
    with pytest.raises(ValueError, match="n_envs=0"):
        NedoRigidOptimizer(**{**good, "n_envs": 0})
    with pytest.raises(ValueError, match="history_window=0"):
        NedoRigidOptimizer(**good, history_window=0)
    with pytest.raises(ValueError, match="carry_log_scale_bounds is None"):
        NedoRigidOptimizer(**{**good, "carry_log_scale_bounds": None})
    with pytest.raises(ValueError, match=r"initial_log_scale=\[-9.0\]"):
        NedoRigidOptimizer(**{**good, "initial_log_scale": [-9.0]})
    with pytest.raises(ValueError, match="do not hold the initial log step scale"):
        NedoRigidOptimizer(**{**good, "carry_log_scale_bounds": ([-8.0, -8.0], [9.0, 9.0])})
    deformable = load_nedo_checkpoint(fetch_nedo_weights())
    with pytest.raises(ValueError, match="holds the weights of NeDODeformable, not NeDORigid"):
        NedoRigidOptimizer.from_checkpoint(deformable, body_object=[0], group=[0], n_envs=1)
    assert NedoRigidOptimizer.from_checkpoint(rigid_checkpoint, body_object=[0], group=[0], n_envs=1).input_size == 42
