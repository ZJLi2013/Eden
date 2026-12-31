"""Tests of the NeDO deformable optimizer around its network (``eden.engine.solvers.nedo.optimizer``).

Oracles:

- PR 8's deformable parity tensors (``tests/reference/nedo_deformable_parity.pt``), recorded from the training code:
  frames, the update and the new log step scale, as the PR's ``test_frame_fit_parity`` and
  ``test_deformable_network_parity`` check its own kernels;
- PR 8's per-iteration optimizer dumps on the CPU in float32 (``recordings/<scene>/cpu-fp32-run0.pt`` of the progress
  folder, written by ``tools/record_pr8.py``): each stage is fed the recorded inputs of that stage;
- Warp's ``svd3`` on a zero matrix (the frame of an isolated particle), computed once with Warp 1.19 on the CPU;
- the port itself: reruns, one environment against the same environment in a batch, reset of one environment.

Every test runs on the CPU in single precision, the configuration of the recordings.
"""

import json
import os
import types
from pathlib import Path

import genesis as gs
import numpy as np
import pytest
import quadrants as qd
import torch
from genesis.utils.data import DataKind, iter_data

from eden.engine.solvers.nedo.data import NedoParticlesInfo
from eden.engine.solvers.nedo.network import NedoNetwork
from eden.engine.solvers.nedo.optimizer import CHUNK_ROWS, NedoOptimizer
from tests.engine.solvers.nedo.recorded_scenes import PR_PARITY, PR_WEIGHTS, RECORDINGS, weights_path
from tests.engine.solvers.nedo.reference_optimizer import evaluate_inputs, initialize, start_step, update_adaptive_scale

RUN_RECORDINGS = Path(os.environ.get("NEDO_RUN_RECORDINGS", RECORDINGS))
SCENES = ("cloth_hang", "cloth_sphere", "tet_drop", "two_layer")

#: The rotation ``U diag(1, 1, sign(det U det V)) V^T`` Warp 1.19's ``svd3`` gives for a zero matrix on the CPU.
SVD3_ROTATION_OF_ZERO = np.array(
    [
        [0.9607076, -0.18795964, 0.20423517],
        [0.20423508, 0.9769831, -0.061579973],
        [-0.18795973, 0.10087235, 0.9769831],
    ],
    dtype=np.float32,
)


pytestmark = pytest.mark.usefixtures("genesis_on_cpu")


@pytest.fixture(scope="module")
def parity() -> dict:
    if not PR_PARITY.is_file():
        pytest.skip(f"needs the deformable parity tensors of newton-neural PR 8 at {PR_PARITY} (set NEDO_PR8_ROOT)")
    return torch.load(PR_PARITY, weights_only=True)


@pytest.fixture(scope="module")
def network_checkpoint():
    from eden.engine.solvers.nedo.checkpoint import load_nedo_checkpoint

    return load_nedo_checkpoint(weights_path())


def _run_recording(scene: str) -> tuple[dict, dict, dict]:
    """The PR's model, CPU float32 run and its manifest for ``scene``: ``model.pt``, ``cpu-fp32-run0.pt`` and
    ``cpu-fp32-run0.json``.
    """
    folder = RUN_RECORDINGS / scene
    paths = [folder / "model.pt", folder / "cpu-fp32-run0.pt", folder / "cpu-fp32-run0.json"]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        pytest.skip(
            f"PR 8 recordings {missing} are missing; record them with task S1.0's recorder in the PR 8 venv, then "
            "set NEDO_RECORDINGS (or NEDO_RUN_RECORDINGS) to their folder"
        )
    model, run = (torch.load(path, weights_only=True) for path in paths[:2])
    return model, run, json.loads(paths[2].read_text())


# ----------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------


def _backend():
    return qd.Backend.NDARRAY if gs.use_ndarray else qd.Backend.FIELD


def vectors(values) -> qd.Tensor:
    """A quadrants array of 3-vectors of shape ``values.shape[:-1]`` (N, B)."""
    values = np.ascontiguousarray(values, dtype=np.float32)
    array = qd.tensor(qd.types.vector(3, qd.f32), values.shape[:-1], backend=_backend())
    array.from_numpy(values)
    return array


def particles_info(flags, mass) -> NedoParticlesInfo:
    flags = np.asarray(flags, dtype=np.int32)
    mass = np.asarray(mass, dtype=np.float32)
    info = NedoParticlesInfo(sizes={"particles": len(flags)})
    info.flags.from_numpy(flags)
    info.mass.from_numpy(mass)
    inv_mass = np.zeros_like(mass)
    np.divide(np.float32(1.0), mass, out=inv_mass, where=mass > 0.0)
    info.inv_mass.from_numpy(inv_mass)
    return info


def duration(dt: float) -> qd.Tensor:
    """The 0-d float32 array of a step duration, as ``NedoInfo.dt``."""
    array = qd.tensor(qd.f32, (), backend=_backend())
    array.from_numpy(np.array(dt, dtype=np.float32))
    return array


def recorded_info(model: dict) -> NedoParticlesInfo:
    info = particles_info(model["model/particle_flags"].numpy(), model["model/particle_mass"].numpy())
    info.inv_mass.from_numpy(model["model/particle_inv_mass"].numpy())
    return info


def recorded_optimizer(model: dict, n_envs: int = 1, **kwargs) -> NedoOptimizer:
    return NedoOptimizer(
        source=model["nedo/graph_source"].numpy(),
        row_ptr=model["nedo/graph_row_ptr"].numpy(),
        rest_edge=model["nedo/rest_edge"].numpy(),
        rest_frame=model["nedo/rest_frame"].numpy(),
        group=model["nedo/graph_group"].numpy(),
        n_envs=n_envs,
        initial_log_scale=float(model["nedo/initial_log_scale"].reshape(-1)[0]),
        **kwargs,
    )


def parity_optimizer(parity: dict, n_envs: int = 1, **kwargs) -> NedoOptimizer:
    return NedoOptimizer(
        source=parity["graph_edges"][0].numpy(),
        row_ptr=parity["row_ptr"].numpy(),
        rest_edge=parity["rest_edge"].numpy(),
        rest_frame=parity["rest_frame"].numpy(),
        group=parity["node_ids"].numpy(),
        n_envs=n_envs,
        initial_log_scale=float(np.log(parity["initial_scale"])),
        **kwargs,
    )


def parity_info(parity: dict) -> NedoParticlesInfo:
    pinned = parity["pinned"].numpy()
    return particles_info(np.where(pinned, 0, 1), np.full(len(pinned), 0.01))


def relative_error(value, expected) -> float:
    """The largest difference over the largest magnitude of ``expected`` (0 when both are zero)."""
    value = np.asarray(value, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    scale = np.abs(expected).max()
    difference = np.abs(value - expected).max()
    return float(difference / scale) if scale > 0 else float(difference)


def detail_prefixes(run: dict) -> list[str]:
    """``stepNNN/itMM/`` of every recorded iteration."""
    steps = sorted({key.split("/")[0] for key in run if key.startswith("step")})
    return [f"{step}/it{it:02d}/" for step in steps for it in range(100) if f"{step}/it{it:02d}/opt/gradient" in run]


def load_iteration_state(opt: NedoOptimizer, run: dict, prefix: str) -> None:
    """The history as the recorded iteration read it."""
    opt.history.last_gradient.from_numpy(run[prefix + "opt/last_gradient"].numpy()[:, None])
    opt.history.last_update.from_numpy(run[prefix + "opt/last_update"].numpy()[:, None])
    opt.history.log_scale.from_numpy(run[prefix + "opt/log_scale"].numpy()[:, :, None])


def iteration_errors(opt: NedoOptimizer, info, run: dict, prefix: str) -> dict[str, float]:
    """Feed one recorded iteration stage by stage; the error of each output against the recording."""
    h, s = opt.history, opt.scratch
    load_iteration_state(opt, run, prefix)
    forces = vectors(run[prefix + "forces/total"].numpy()[:, None])
    positions = vectors(run[prefix + "forces/particle_q"].numpy()[:, None])
    errors = {}
    # the chain with the port's own frames
    evaluate_inputs(opt, info, forces, positions)
    errors["frames (abs)"] = float(np.abs(s.frames.to_numpy()[:, 0] - run[prefix + "opt/frames"].numpy()).max())
    errors["features with the port's frames"] = relative_error(
        s.features.to_numpy()[:, 0], run[prefix + "opt/features"]
    )
    # each stage fed the recorded inputs
    s.frames.from_numpy(run[prefix + "opt/frames"].numpy()[:, None])
    evaluate_inputs(opt, info, forces, positions, fit_frames=False)
    errors["gradient"] = relative_error(s.gradient.to_numpy()[:, 0], run[prefix + "opt/gradient"])
    errors["peak"] = relative_error(s.peak.to_numpy()[:, 0], run[prefix + "opt/peak"][:, 0])
    errors["scaled squares"] = relative_error(
        s.scaled_squares.to_numpy()[:, 0], run[prefix + "opt/scaled_squares"][:, 0]
    )
    errors["rms"] = relative_error(s.rms.to_numpy()[:, 0], run[prefix + "opt/rms"])
    errors["features"] = relative_error(s.features.to_numpy()[:, 0], run[prefix + "opt/features"])
    s.direction.from_numpy(run[prefix + "opt/network_direction"].numpy()[:, None])
    s.new_log_scale.from_numpy(run[prefix + "opt/network_new_log_scale"].numpy()[:, None])
    opt.evaluate_update(info)
    errors["proposed update"] = relative_error(s.proposed.to_numpy()[:, 0], run[prefix + "opt/proposed"])
    errors["filtered update"] = relative_error(s.update.to_numpy()[:, 0], run[prefix + "opt/filtered_update"])
    opt.commit(info, vectors(run[prefix + "apply/applied"].numpy()[:, None]))
    errors["stored update"] = relative_error(s.stored.to_numpy()[:, 0], run[prefix + "history/update"])
    errors["group flag"] = float(np.abs(s.flag.to_numpy()[:, 0] - run[prefix + "history/group_flag"].numpy()).max())
    errors["last gradient"] = relative_error(h.last_gradient.to_numpy()[:, 0], run[prefix + "history/last_gradient"])
    errors["last update"] = relative_error(h.last_update.to_numpy()[:, 0], run[prefix + "history/last_update"])
    errors["log scale"] = relative_error(h.log_scale.to_numpy()[:, :, 0], run[prefix + "history/log_scale"])
    return errors


def worst_errors(opt: NedoOptimizer, info, run: dict) -> dict[str, float]:
    worst: dict[str, float] = {}
    prefixes = detail_prefixes(run)
    assert prefixes, "the recording holds no optimizer dump (stepNNN/itMM/opt/...)"
    for prefix in prefixes:
        for name, value in iteration_errors(opt, info, run, prefix).items():
            worst[name] = max(worst.get(name, 0.0), value)
    return worst


# ----------------------------------------------------------------------------------------------------------------
# The training code (parity file)
# ----------------------------------------------------------------------------------------------------------------


def test_frame_fit_matches_the_training_recording(parity):
    """S1.6 acceptance: the frames at every recorded iterate within 1e-4 of the training code's."""
    opt = parity_optimizer(parity)
    for iteration in parity["iterations"]:
        evaluate_inputs(
            opt,
            parity_info(parity),
            vectors(-iteration["gradient"].numpy()[:, None]),
            vectors(iteration["positions"].numpy()[:, None]),
        )
        frames = opt.scratch.frames.to_numpy()[:, 0]
        assert np.abs(frames - iteration["frames"].numpy()).max() < 1.0e-4


def test_update_and_log_scale_match_the_training_recording(parity):
    """S1.6 acceptance: with the quadrants network, the update within 1e-4 of the largest recorded one, the new log
    scale within 1e-4, and no update on a pinned particle, as the PR's ``test_deformable_network_parity``.
    """
    from eden.engine.solvers.nedo.checkpoint import load_nedo_checkpoint

    network_checkpoint = load_nedo_checkpoint(PR_WEIGHTS)
    opt = parity_optimizer(parity, inputs=network_checkpoint.settings["input_size"])
    info = parity_info(parity)
    network = NedoNetwork(network_checkpoint, opt.topology, 1)
    pinned = parity["pinned"].numpy()
    for iteration in parity["iterations"]:
        # the recording holds the history of every particle; the optimizer stores none on a pinned one
        opt.history.last_gradient.from_numpy(iteration["last_gradient"].numpy()[:, None] * ~pinned[:, None, None])
        opt.history.last_update.from_numpy(iteration["last_update"].numpy()[:, None] * ~pinned[:, None, None])
        if opt.sizes.inputs == 22:
            older = iteration["older"].numpy() * ~pinned[:, None]
            opt.history.older.from_numpy(older.reshape(-1, 1, 3))
        opt.history.log_scale.from_numpy(iteration["log_scale"][:, 0, :1].numpy()[:, :, None])
        opt.scratch.frames.from_numpy(iteration["frames"].numpy()[:, None])
        forces = vectors(-iteration["gradient"].numpy()[:, None])
        positions = vectors(iteration["positions"].numpy()[:, None])
        evaluate_inputs(opt, info, forces, positions, fit_frames=False)
        opt.run_network(network)
        update = opt.evaluate_update(info).to_numpy()[:, 0]
        expected = np.where(pinned[:, None], 0.0, iteration["update"].numpy())
        assert relative_error(update, expected) < 1.0e-4
        assert np.abs(update[pinned]).max() == 0.0
        new_log_scale = opt.scratch.new_log_scale.to_numpy()[:, 0]
        assert np.abs(new_log_scale - iteration["new_log_scale"][:, 0, :1].numpy()).max() < 1.0e-4


# ----------------------------------------------------------------------------------------------------------------
# PR 8 on the CPU in float32 (recordings)
# ----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scene", SCENES)
def test_each_stage_matches_the_pr_cpu_recording(scene):
    """S1.6 acceptance: fed each recorded iteration of the detail steps, every output within 1e-6 of the PR's CPU
    float32 run (relative to its largest magnitude). On the CPU a group is one chunk by default, so the gradient
    reductions are the PR's sums term for term: the peak, the sum of squares and the RMS are equal bit for bit.
    """
    model, run, _ = _run_recording(scene)
    info = recorded_info(model)
    worst = worst_errors(recorded_optimizer(model), info, run)
    for name in ("gradient", "peak", "scaled squares", "rms"):
        assert worst[name] == 0.0, (name, worst)
    assert worst["group flag"] == 0.0
    for name in ("features", "proposed update", "filtered update", "stored update", "last gradient", "last update"):
        assert worst[name] <= 1.0e-6, (name, worst)
    assert worst["log scale"] <= 1.0e-6, worst
    # The frame fit differs in the last bits: the PR's CPU build of svd3 fuses multiply-adds (-march=native), which
    # quadrants' fast math does not reproduce operation for operation. Its effect on the features stays a few 1e-6.
    assert worst["frames (abs)"] <= 1.0e-5, worst
    assert worst["features with the port's frames"] <= 5.0e-6, worst


@pytest.mark.parametrize("scene", SCENES)
def test_chunked_reductions_stay_within_rounding_of_the_pr(scene):
    """In chunks (the GPU's default) the squares are summed in another order than the PR's: the peak is still exact,
    and the RMS and the features stay within the rounding of a float32 sum of a thousand terms.
    """
    model, run, _ = _run_recording(scene)
    worst = worst_errors(recorded_optimizer(model, chunk_rows=64), recorded_info(model), run)
    assert worst["peak"] == 0.0
    assert worst["rms"] <= 1.0e-5, worst
    assert worst["features"] <= 1.0e-5, worst


@pytest.mark.parametrize("scene", SCENES)
def test_the_first_iteration_of_a_step_starts_with_a_clear_history(scene):
    """``history_at_step_start="clear"``: what the last step left is gone at iteration 0, as in the recording."""
    model, run, _ = _run_recording(scene)
    opt = recorded_optimizer(model)
    steps = sorted({key.split("/")[0] for key in run if key.startswith("step") and key.endswith("/it00/opt/gradient")})
    assert steps
    for step in steps:
        opt.history.last_gradient.from_numpy(run[f"{step}/pre/last_gradient"].numpy()[:, None])
        opt.history.last_update.from_numpy(run[f"{step}/pre/last_update"].numpy()[:, None])
        opt.history.log_scale.from_numpy(run[f"{step}/pre/log_scale"].numpy()[:, :, None])
        start_step(opt)
        assert np.array_equal(opt.history.last_gradient.to_numpy()[:, 0], run[f"{step}/it00/opt/last_gradient"].numpy())
        assert np.array_equal(opt.history.last_update.to_numpy()[:, 0], run[f"{step}/it00/opt/last_update"].numpy())
        assert np.array_equal(opt.history.log_scale.to_numpy()[:, :, 0], run[f"{step}/it00/opt/log_scale"].numpy())


def _gravity(model: dict) -> qd.Tensor:
    gravity = qd.tensor(qd.types.vector(3, gs.qd_float), (1,), backend=_backend())
    gravity.from_numpy(model["model/gravity"].numpy()[:1].astype(np.float32))
    return gravity


@pytest.mark.parametrize("scene", SCENES)
def test_step_start_and_adaptive_scale_match_the_pr_cpu_recording(scene):
    """P4 and P9 of every detail step: the step-start position, the inertial target and the adaptive start
    displacement, then the adaptive scale of the next step, each within 1e-6 of the PR's CPU run.
    """
    model, run, manifest = _run_recording(scene)
    info = recorded_info(model)
    opt = recorded_optimizer(model)
    gravity = _gravity(model)
    dt = float(manifest["dt"])  # the PR hands it to its kernels as a float32, as the port does
    steps = sorted({key.split("/")[0] for key in run if key.startswith("step") and key.endswith("/pre/particle_q")})
    count = len(model["model/particle_mass"])
    assert steps
    for step in steps:
        opt.history.adaptive_scale.from_numpy(run[f"{step}/pre/adaptive_scale"].numpy()[:, None])
        pos = vectors(run[f"{step}/pre/particle_q"].numpy()[:, None])
        vel = vectors(run[f"{step}/pre/particle_qd"].numpy()[:, None])
        external = vectors(run[f"{step}/pre/particle_f"].numpy()[:, None])
        pos_prev, inertia, displacement = (vectors(np.zeros((count, 1, 3))) for _ in range(3))
        initialize(opt, duration(dt), info, gravity, pos, vel, external, pos_prev, inertia, displacement)
        assert np.array_equal(pos_prev.to_numpy()[:, 0], run[f"{step}/init/particle_q_prev"].numpy())
        assert relative_error(inertia.to_numpy()[:, 0], run[f"{step}/init/inertia"]) <= 1.0e-6
        start = run[f"{step}/init/trunc/displacements_in"]
        assert relative_error(displacement.to_numpy()[:, 0], start) <= 1.0e-6
        update_adaptive_scale(
            opt,
            duration(dt),
            info,
            gravity,
            pos_prev,
            vectors(run[f"{step}/final/particle_q_iterate"].numpy()[:, None]),
            vel,
        )
        scale = opt.history.adaptive_scale.to_numpy()[:, 0]
        assert np.abs(scale - run[f"{step}/final/adaptive_scale_next"].numpy()).max() <= 1.0e-6


# ----------------------------------------------------------------------------------------------------------------
# Behaviour of the PR's solver tests (PR/tests:1159-1224)
# ----------------------------------------------------------------------------------------------------------------


def _line(count: int, n_envs: int = 1, **kwargs) -> NedoOptimizer:
    """A chain of ``count`` particles on the x axis in one group, its rest frames the identity."""
    pairs = np.stack([np.arange(count - 1), np.arange(1, count)], 1)
    edges = np.concatenate([pairs, pairs[:, ::-1], np.stack([np.arange(count)] * 2, 1)])
    order = np.argsort(edges[:, 1], kind="stable")
    source, target = edges[order, 0], edges[order, 1]
    row_ptr = np.concatenate([[0], np.cumsum(np.bincount(target, minlength=count))])
    rest = np.stack([np.arange(count, dtype=np.float32) * 0.1, np.zeros(count), np.zeros(count)], 1)
    return NedoOptimizer(
        source=source,
        row_ptr=row_ptr,
        rest_edge=rest[source] - rest[target],
        rest_frame=np.broadcast_to(np.eye(3, dtype=np.float32), (count, 3, 3)),
        group=np.zeros(count, dtype=np.int64),
        n_envs=n_envs,
        initial_log_scale=float(np.log(1.0e-4)),
        **kwargs,
    )


def test_adaptive_scale_is_one_in_free_fall_and_zero_at_rest():
    """A particle in free fall follows all of gravity (scale 1), one at rest on a support none (scale 0), and the
    next step starts at ``x + dt v + dt^2 s g``; a particle with no last step, or a kinematic one, has scale 0.
    """
    dt, g = 1.0 / 240.0, np.array([0.0, 0.0, -9.81], dtype=np.float32)
    opt = _line(3, n_envs=2)
    info = particles_info([1, 1, 0], [0.01, 0.01, 0.01])  # particle 2 is pinned
    gravity = vectors(np.broadcast_to(g, (2, 3)))
    assert opt.history.adaptive_scale.to_numpy().max() == 0.0  # start value
    x0 = np.random.default_rng(0).standard_normal((3, 2, 3)).astype(np.float32)
    v0 = np.zeros((3, 2, 3), dtype=np.float32)
    v0[:, 0] = [0.3, -0.1, 0.2]
    x1 = x0.copy()
    x1[:, 0] = x0[:, 0] + dt * (v0[:, 0] + dt * g)  # environment 0 falls, environment 1 rests
    update_adaptive_scale(opt, duration(dt), info, gravity, vectors(x0), vectors(x1), vectors(v0))
    scale = opt.history.adaptive_scale.to_numpy()
    assert np.abs(scale[:2, 0] - 1.0).max() < 1.0e-2
    assert scale[:2, 1].max() == 0.0
    assert scale[2].max() == 0.0
    # the next step starts at x + dt v + dt^2 s g
    displacement = vectors(np.zeros((3, 2, 3)))
    inertia = vectors(np.zeros((3, 2, 3)))
    pos_prev = vectors(np.zeros((3, 2, 3)))
    v1 = np.random.default_rng(1).standard_normal((3, 2, 3)).astype(np.float32)
    initialize(
        opt,
        duration(dt),
        info,
        gravity,
        vectors(x1),
        vectors(v1),
        vectors(np.zeros((3, 2, 3))),
        pos_prev,
        inertia,
        displacement,
    )
    expected = dt * v1 + dt * dt * scale[..., None] * g
    expected[2] = 0.0
    assert np.abs(displacement.to_numpy() - expected).max() < 1.0e-6
    # zero gravity gives scale 0
    update_adaptive_scale(opt, duration(dt), info, vectors(np.zeros((2, 3))), vectors(x0), vectors(x1), vectors(v0))
    assert opt.history.adaptive_scale.to_numpy().max() == 0.0


def test_initialization_modes():
    """``inertia-full`` starts at the inertial target, ``inertia-velocity-only`` at ``x + dt v``; every mode keeps
    the full gravity and the external force in the target, and a kinematic particle keeps its position.
    """
    dt = 1.0 / 300.0
    rng = np.random.default_rng(2)
    x, v, f = (rng.standard_normal((4, 1, 3)).astype(np.float32) for _ in range(3))
    g = np.array([0.0, 0.0, -9.81], dtype=np.float32)
    info = particles_info([1, 1, 0, 1], [0.5, 2.0, 1.0, 0.0])  # 2 pinned, 3 massless
    inv_mass = np.array([2.0, 0.5, 1.0, 0.0], dtype=np.float32)[:, None, None]
    target = x + (v + (g + f * inv_mass) * dt) * dt
    for mode, start in (
        ("inertia-full", (v + (g + f * inv_mass) * dt) * dt),
        ("inertia-velocity-only", v * dt),
        ("inertia-adaptive", v * dt),  # a fresh optimizer has the adaptive scale 0
    ):
        opt = _line(4, initialization=mode)
        out = [vectors(np.zeros((4, 1, 3))) for _ in range(3)]
        initialize(opt, duration(dt), info, vectors(g[None]), vectors(x), vectors(v), vectors(f), *out)
        pos_prev, inertia, displacement = (array.to_numpy() for array in out)
        assert np.array_equal(pos_prev, x)
        free = np.array([True, True, False, False])
        assert np.abs(inertia[free] - target[free]).max() < 1.0e-6, mode
        assert np.array_equal(inertia[~free], x[~free]), mode
        assert np.abs(displacement[free] - start[free]).max() < 1.0e-7, mode
        assert np.abs(displacement[~free]).max() == 0.0, mode


def test_adaptive_scale_update_is_skipped_outside_the_adaptive_mode():
    opt = _line(2, initialization="inertia-velocity-only")
    opt.history.adaptive_scale.from_numpy(np.full((2, 1), 0.25, dtype=np.float32))
    zeros = vectors(np.zeros((2, 1, 3)))
    update_adaptive_scale(
        opt, duration(0.01), particles_info([1, 1], [1.0, 1.0]), vectors([[0.0, 0.0, -9.81]]), zeros, zeros, zeros
    )
    assert np.all(opt.history.adaptive_scale.to_numpy() == 0.25)


# ----------------------------------------------------------------------------------------------------------------
# Filters, history and reset
# ----------------------------------------------------------------------------------------------------------------


def _run_iteration(opt: NedoOptimizer, info, forces, positions, direction, new_log_scale, applied=None):
    evaluate_inputs(opt, info, vectors(forces), vectors(positions))
    opt.scratch.direction.from_numpy(np.ascontiguousarray(direction, dtype=np.float32))
    opt.scratch.new_log_scale.from_numpy(np.ascontiguousarray(new_log_scale, dtype=np.float32))
    update = opt.evaluate_update(info).to_numpy()
    opt.commit(info, vectors(update if applied is None else applied))
    return update


def test_update_filter_and_kinematic_mask():
    """The solver applies no row of a kinematic particle and no row that is not finite; every other row it applies
    bit for bit, and the history stores no update of a kinematic particle.
    """
    opt = _line(4)
    info = particles_info([1, 1, 0, 1], [1.0, 1.0, 1.0, 0.0])
    rng = np.random.default_rng(3)
    direction = np.tanh(rng.standard_normal((4, 1, 3))).astype(np.float32)
    direction[1, 0, 2] = np.inf
    positions = np.stack([np.arange(4) * 0.1, np.zeros(4), np.zeros(4)], 1)[:, None].astype(np.float32)
    applied = rng.standard_normal((4, 1, 3)).astype(np.float32)
    update = _run_iteration(opt, info, rng.standard_normal((4, 1, 3)), positions, direction, [[[-8.0]]], applied)
    proposed = opt.scratch.proposed.to_numpy()
    assert np.array_equal(update[0], proposed[0]) and np.abs(update[0]).max() > 0.0
    assert np.abs(update[1:]).max() == 0.0  # a non-finite row, a pinned particle, a massless particle
    assert np.abs(proposed[2:]).max() == 0.0
    # particle 1's proposed row is not finite: its group restarts its history
    assert opt.scratch.flag.to_numpy()[0, 0] == 1
    assert np.abs(opt.history.last_update.to_numpy()).max() == 0.0
    assert opt.history.log_scale.to_numpy()[0, 0, 0] == np.float32(np.log(1.0e-4))


def test_a_group_with_a_value_that_is_not_finite_restarts_its_history():
    """Groups 0, 1, 2: a node of group 1 has a non-finite gradient, group 2 a non-finite new log scale. Group 0 stores
    its gradient, its applied update and its new log scale; the others get the start history.
    """
    count = 6
    group = np.array([0, 0, 1, 1, 2, 2])
    rest = np.zeros((count, 3), dtype=np.float32)
    opt = NedoOptimizer(
        source=np.arange(count),
        row_ptr=np.arange(count + 1),
        rest_edge=np.zeros((count, 3), dtype=np.float32),
        rest_frame=np.broadcast_to(np.eye(3, dtype=np.float32), (count, 3, 3)),
        group=group,
        n_envs=1,
        initial_log_scale=-9.0,
    )
    info = particles_info(np.ones(count), np.ones(count))
    rng = np.random.default_rng(4)
    forces = rng.standard_normal((count, 1, 3)).astype(np.float32)
    forces[3, 0, 1] = np.nan
    new_log_scale = np.array([[[-8.0]], [[-7.5]], [[np.inf]]], dtype=np.float32)
    applied = rng.standard_normal((count, 1, 3)).astype(np.float32)
    _run_iteration(opt, info, forces, rest[:, None], np.zeros((count, 1, 3)), new_log_scale, applied)
    assert opt.scratch.flag.to_numpy()[:, 0].tolist() == [0, 1, 1]
    kept = group == 0
    assert np.array_equal(opt.history.last_gradient.to_numpy()[kept], -forces[kept])
    assert np.array_equal(opt.history.last_update.to_numpy()[kept], applied[kept])
    assert np.abs(opt.history.last_gradient.to_numpy()[~kept]).max() == 0.0
    assert np.abs(opt.history.last_update.to_numpy()[~kept]).max() == 0.0
    assert opt.history.log_scale.to_numpy()[:, 0, 0].tolist() == [-8.0, -9.0, -9.0]


@pytest.mark.parametrize(
    "option, clears_vectors, resets_scale",
    [("clear", True, True), ("carry", False, False), ("keep_scale", True, False), ("reset_scale", False, True)],
)
def test_history_at_step_start(option, clears_vectors, resets_scale):
    opt = _line(3, history_at_step_start=option)
    stored = np.full((3, 1, 3), 0.5, dtype=np.float32)
    opt.history.last_gradient.from_numpy(stored)
    opt.history.last_update.from_numpy(stored)
    opt.history.log_scale.from_numpy(np.full((1, 1, 1), -6.0, dtype=np.float32))
    start_step(opt)
    expected = 0.0 if clears_vectors else 0.5
    assert np.all(opt.history.last_gradient.to_numpy() == expected)
    assert np.all(opt.history.last_update.to_numpy() == expected)
    assert opt.history.log_scale.to_numpy()[0, 0, 0] == (np.float32(np.log(1.0e-4)) if resets_scale else -6.0)


def _network_iteration(opt: NedoOptimizer, network, info, run: dict, prefix: str) -> None:
    """One iteration at the recorded iterate of ``prefix``, with the port's own frames, network and update."""
    forces = vectors(run[prefix + "forces/total"].numpy()[:, None])
    positions = vectors(run[prefix + "forces/particle_q"].numpy()[:, None])
    evaluate_inputs(opt, info, forces, positions)
    opt.run_network(network)
    opt.commit(info, opt.evaluate_update(info))


def test_pinning_half_a_cloth_mid_run_matches_a_fresh_optimizer_with_those_flags(network_checkpoint):
    """Pin half of cloth_hang after two iterations, then ``notify_flags_changed``: the free counts, the RMS, the
    features, the update, the new log scale and the history of the next iteration are bit for bit those of a fresh
    optimizer given the same flags, as the PR's ``notify_model_changed`` binds a fresh optimizer. The adaptive scale
    stays. The free counts follow the flags from the first iteration after the change, before the notification too.
    """
    model, run, _ = _run_recording("cloth_hang")
    info = recorded_info(model)
    opt = recorded_optimizer(model)
    network = NedoNetwork(network_checkpoint, opt.topology, 1)
    prefixes = [prefix for prefix in detail_prefixes(run) if prefix.startswith("step001/")]
    start_step(opt)
    for prefix in prefixes[:2]:
        _network_iteration(opt, network, info, run, prefix)
    assert np.abs(opt.history.last_update.to_numpy()).max() > 0.0
    adaptive = np.random.default_rng(6).uniform(size=opt.history.adaptive_scale.shape).astype(np.float32)
    opt.history.adaptive_scale.from_numpy(adaptive)

    flags = model["model/particle_flags"].numpy().astype(np.int32)
    half = len(flags) // 2
    flags[:half] &= ~1
    info.flags.from_numpy(flags)
    free = ((flags & 1) != 0) & (model["model/particle_mass"].numpy() > 0.0)
    group = model["nedo/graph_group"].numpy()
    expected_free_count = np.bincount(group, weights=free).astype(np.float32)

    prefix = prefixes[2]
    forces = vectors(run[prefix + "forces/total"].numpy()[:, None])
    positions = vectors(run[prefix + "forces/particle_q"].numpy()[:, None])
    evaluate_inputs(opt, info, forces, positions)
    assert np.array_equal(opt.scratch.free_count.to_numpy()[:, 0], expected_free_count)

    opt.notify_flags_changed()
    assert np.abs(opt.history.last_gradient.to_numpy()).max() == 0.0
    assert np.abs(opt.history.last_update.to_numpy()).max() == 0.0
    assert np.all(opt.history.log_scale.to_numpy() == np.float32(opt.initial_log_scale))
    assert np.array_equal(opt.history.adaptive_scale.to_numpy(), adaptive)

    fresh = recorded_optimizer(model)
    start_step(fresh)
    for optimizer in (opt, fresh):
        _network_iteration(optimizer, network, info, run, prefix)
    assert np.array_equal(opt.scratch.free_count.to_numpy()[:, 0], expected_free_count)
    for name in ("free_count", "peak", "rms", "features", "proposed", "update", "new_log_scale"):
        assert np.array_equal(getattr(opt.scratch, name).to_numpy(), getattr(fresh.scratch, name).to_numpy()), name
    for name in ("last_gradient", "last_update", "log_scale"):
        assert np.array_equal(getattr(opt.history, name).to_numpy(), getattr(fresh.history, name).to_numpy()), name
    update = opt.scratch.update.to_numpy()[:, 0]
    assert np.abs(update[:half]).max() == 0.0 and np.abs(update[half:]).max() > 0.0
    # the RMS counts the free particles only: sqrt(sum (g / peak)^2 / (3 free)) peak, in float64
    gradient = opt.scratch.gradient.to_numpy()[:, 0].astype(np.float64)
    assert np.abs(gradient[:half]).max() == 0.0
    for g in range(len(expected_free_count)):
        rows = gradient[group == g]
        rms = np.sqrt((rows**2).sum() / (3.0 * expected_free_count[g]))
        assert abs(opt.scratch.rms.to_numpy()[g, 0] - rms) <= 1.0e-6 * rms


@pytest.mark.parametrize("inputs", [9, 22])
def test_every_history_array_has_the_environment_last(inputs):
    """``scene.reset(state, envs_idx)`` selects the environments of a STATE array on its last axis."""
    opt = _line(4, n_envs=3, inputs=inputs)
    holder = types.SimpleNamespace(optimizer=opt.data)
    states = [item for item in iter_data(holder, "optimizer") if item.kind == DataKind.STATE]
    assert {item.name.rsplit(".", 1)[-1] for item in states} == {
        "last_gradient",
        "last_update",
        "older",
        "log_scale",
        "adaptive_scale",
    }
    for item in states:
        assert item.array.shape[-1] == 3, (item.name, item.array.shape)


def test_reset_restarts_only_the_masked_environments():
    opt = _line(3, n_envs=3)
    opt.history.last_gradient.from_numpy(np.ones((3, 3, 3), dtype=np.float32))
    opt.history.last_update.from_numpy(np.ones((3, 3, 3), dtype=np.float32))
    opt.history.log_scale.from_numpy(np.full((1, 1, 3), -6.0, dtype=np.float32))
    opt.history.adaptive_scale.from_numpy(np.full((3, 3), 0.25, dtype=np.float32))
    mask = qd.tensor(qd.i32, (3,), backend=_backend())
    mask.from_numpy(np.array([0, 1, 0], dtype=np.int32))
    opt.reset(mask)
    for name in ("last_gradient", "last_update"):
        value = getattr(opt.history, name).to_numpy()
        assert np.all(value[:, 1] == 0.0) and np.all(value[:, [0, 2]] == 1.0), name
    assert opt.history.log_scale.to_numpy()[0, 0, :].tolist() == [-6.0, np.float32(np.log(1.0e-4)), -6.0]
    assert opt.history.adaptive_scale.to_numpy()[0].tolist() == [0.25, 0.0, 0.25]
    opt.reset()
    assert np.all(opt.history.adaptive_scale.to_numpy() == 0.0)
    assert np.all(opt.history.last_update.to_numpy() == 0.0)


def test_the_frame_of_an_isolated_particle_is_the_one_of_svd3():
    """A particle with only its self loop has a zero covariance; Warp's ``svd3`` then returns a fixed rotation, which
    the port reproduces (the frame is that rotation times the rest frame, here the identity).
    """
    opt = NedoOptimizer(
        source=np.arange(2),
        row_ptr=np.arange(3),
        rest_edge=np.zeros((2, 3), dtype=np.float32),
        rest_frame=np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3)),
        group=np.zeros(2, dtype=np.int64),
        n_envs=1,
        initial_log_scale=-9.0,
    )
    evaluate_inputs(opt, particles_info([1, 1], [1.0, 1.0]), vectors(np.zeros((2, 1, 3))), vectors(np.ones((2, 1, 3))))
    assert np.abs(opt.scratch.frames.to_numpy()[:, 0] - SVD3_ROTATION_OF_ZERO).max() <= 1.0e-7


# ----------------------------------------------------------------------------------------------------------------
# Determinism
# ----------------------------------------------------------------------------------------------------------------


def _batch_run(parity, network_checkpoint, envs: list[int], chunk_rows: int) -> dict[str, np.ndarray]:
    """Three iterations of the parity mesh in the environments ``envs`` of a fixed set of four perturbed inputs."""
    opt = parity_optimizer(parity, n_envs=len(envs), chunk_rows=chunk_rows)
    info = parity_info(parity)
    network = NedoNetwork(network_checkpoint, opt.topology, len(envs))
    rng = np.random.default_rng(5)
    noise = rng.standard_normal((4, 3, len(parity["node_ids"]), 3)).astype(np.float32)
    outputs = {}
    start_step(opt)
    for k, iteration in enumerate(parity["iterations"]):
        positions = np.stack([iteration["positions"].numpy() + 1.0e-3 * noise[b, 0] for b in envs], 1)
        forces = np.stack([-iteration["gradient"].numpy() * (1.0 + 0.1 * b) + noise[b, 1] for b in envs], 1)
        evaluate_inputs(opt, info, vectors(forces), vectors(positions))
        opt.run_network(network)
        update = opt.evaluate_update(info)
        opt.commit(info, update)
        for name in ("features", "proposed", "rms"):
            outputs[f"{name}{k}"] = getattr(opt.scratch, name).to_numpy()
    for name in ("last_gradient", "last_update", "adaptive_scale"):
        outputs[name] = getattr(opt.history, name).to_numpy()
    outputs["log_scale"] = np.moveaxis(opt.history.log_scale.to_numpy(), -1, 1)  # (G, B, 1) like the others
    return outputs


def test_reruns_give_the_same_bits(parity, network_checkpoint):
    first = _batch_run(parity, network_checkpoint, [0, 1, 2, 3], chunk_rows=16)
    again = _batch_run(parity, network_checkpoint, [0, 1, 2, 3], chunk_rows=16)
    for name, value in first.items():
        assert np.array_equal(value, again[name]), name


def test_an_environment_alone_gives_its_bits_in_a_batch(parity, network_checkpoint):
    batch = _batch_run(parity, network_checkpoint, [0, 1, 2, 3], chunk_rows=16)
    for b in range(4):
        alone = _batch_run(parity, network_checkpoint, [b], chunk_rows=16)
        for name, value in alone.items():
            assert np.array_equal(value[:, 0], batch[name][:, b]), (name, b)


# ----------------------------------------------------------------------------------------------------------------
# Arguments
# ----------------------------------------------------------------------------------------------------------------


def test_bad_arguments_raise_with_the_values():
    good = {
        "source": np.arange(2),
        "row_ptr": np.arange(3),
        "rest_edge": np.zeros((2, 3)),
        "rest_frame": np.zeros((2, 3, 3)),
        "group": np.zeros(2, dtype=np.int64),
        "n_envs": 1,
        "initial_log_scale": -9.0,
    }
    with pytest.raises(ValueError, match="initialization='adaptive'"):
        NedoOptimizer(**good, initialization="adaptive")
    with pytest.raises(ValueError, match="history_at_step_start='keep'"):
        NedoOptimizer(**good, history_at_step_start="keep")
    with pytest.raises(ValueError, match="n_envs=0"):
        NedoOptimizer(**{**good, "n_envs": 0})
    with pytest.raises(ValueError, match="rest_edge has shape \\(3, 3\\)"):
        NedoOptimizer(**{**good, "rest_edge": np.zeros((3, 3))})
    with pytest.raises(ValueError, match="initial_log_scale=nan"):
        NedoOptimizer(**{**good, "initial_log_scale": float("nan")})
    with pytest.raises(ValueError, match="chunk_rows=0"):
        NedoOptimizer(**good, chunk_rows=0)
    assert CHUNK_ROWS >= 1


def test_log_scale_underflow_does_not_produce_nan_features():
    """Underflowing ``history.log_scale`` below float32 exp range clamps ``scale`` so ``0.0 / scale`` stays finite."""
    opt = _line(3, n_envs=1)
    opt.history.log_scale.from_numpy(np.array([[[-120.0]]], dtype=np.float32))
    info = particles_info([1, 1, 0], [1.0, 1.0, 0.0])
    pos = vectors(np.array([[[0.0, 0.0, 0.0]], [[0.1, 0.0, 0.0]], [[0.2, 0.0, 0.0]]], dtype=np.float32))
    force = vectors(np.zeros((3, 1, 3), dtype=np.float32))
    evaluate_inputs(opt, info, force, pos, fit_frames=True)
    feats = opt.scratch.features.to_numpy()
    assert np.isfinite(feats).all()
    assert np.all(feats[:, :, 6:9] == 0.0)


def test_three_iteration_history_shifts_and_resets():
    opt = _line(3, n_envs=2, inputs=22, history_at_step_start="carry")
    info = particles_info([1, 1, 0], [1.0] * 3)
    opt.scratch.proposed.fill(0)
    opt.scratch.new_log_scale.fill(-8)
    for k in (1, 2, 3, 4):
        gradients = np.full((3, 2, 3), k, dtype=np.float32)
        gradients[2] = 0
        opt.scratch.gradient.from_numpy(gradients)
        opt.commit(info, vectors(-gradients))
    start_step(opt)
    older = opt.history.older.to_numpy().reshape(3, 4, 2, 3)
    np.testing.assert_array_equal(
        older[:2], np.broadcast_to(np.array([3, -3, 2, -2])[None, :, None, None], (2, 4, 2, 3))
    )
    assert not older[2].any()
    mask = qd.tensor(qd.i32, (2,), backend=_backend())
    mask.from_numpy(np.array([0, 1], dtype=np.int32))
    opt.reset(mask)
    after = opt.history.older.to_numpy()
    assert not after[:, 1].any()
    np.testing.assert_array_equal(after[:, 0], older.reshape(-1, 2, 3)[:, 0])
    opt.notify_flags_changed()
    assert not opt.history.older.to_numpy().any()
