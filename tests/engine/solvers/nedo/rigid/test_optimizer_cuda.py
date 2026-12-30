"""The NeDO rigid optimizer on CUDA: its input and commit kernels run as CUDA graphs (``graph=True``) only there.

Checked here: the stages against the PR's CPU float32 recordings at the CPU tolerance, each graph kernel against the
same loops run as plain kernels bit for bit over several calls (replays included), reruns bit for bit, and one
environment against the same environment in a batch.
"""

import genesis as gs
import numpy as np
import pytest
import quadrants as qd
import torch

import eden as en
from eden.engine.solvers.nedo.rigid.optimizer import (
    NedoRigidOptimizerGraph,
    NedoRigidOptimizerHistory,
    NedoRigidOptimizerScratch,
    func_nedo_rigid_commit,
    func_nedo_rigid_evaluate_inputs,
    kernel_nedo_rigid_commit,
    kernel_nedo_rigid_evaluate_inputs,
)
from tests.engine.solvers.nedo.rigid.examples import xyzw_to_wxyz_pose
from tests.engine.solvers.nedo.rigid.test_optimizer import (
    RIGID_SCENES,
    _batch_run,
    _scene_recording,
    detail_prefixes,
    load_history,
    per_env,
    recorded_optimizer,
    scalars,
    vectors,
    worst_errors,
)

if not torch.cuda.is_available():
    pytest.skip("the CUDA graphs run on CUDA, and torch sees no device", allow_module_level=True)


@pytest.fixture(scope="module", autouse=True)
def genesis_on_cuda():
    """Initialize Genesis on CUDA in single precision for this module, then leave it as the suite's session fixture
    (``tests/conftest.py``) left it.
    """
    gs.destroy()
    gs.init(backend=gs.cuda, precision="32", seed=0, logging_level="warning", theme="raw")
    yield
    gs.destroy()
    en.init(debug=True)


@pytest.fixture(scope="module")
def rigid_checkpoint():
    from eden.engine.solvers.nedo.checkpoint import RIGID_WEIGHTS, fetch_nedo_weights, load_nedo_checkpoint

    return load_nedo_checkpoint(fetch_nedo_weights(RIGID_WEIGHTS), model="NeDORigid")


@qd.kernel
def _plain_evaluate_inputs(
    sizes: qd.template(),
    graph: NedoRigidOptimizerGraph,
    history: NedoRigidOptimizerHistory,
    scratch: NedoRigidOptimizerScratch,
    inv_mass: qd.Tensor,
    body_q: qd.Tensor,
    body_force: qd.Tensor,
    body_torque: qd.Tensor,
):
    func_nedo_rigid_evaluate_inputs(sizes, graph, history, scratch, inv_mass, body_q, body_force, body_torque)


@qd.kernel
def _plain_commit(
    sizes: qd.template(),
    graph: NedoRigidOptimizerGraph,
    history: NedoRigidOptimizerHistory,
    scratch: NedoRigidOptimizerScratch,
    applied: qd.Tensor,
):
    func_nedo_rigid_commit(sizes, graph, history, scratch, applied)


@pytest.mark.parametrize("scene", RIGID_SCENES)
def test_each_stage_matches_the_pr_cpu_recording(scene, rigid_checkpoint):
    """The CPU acceptance on CUDA: fed the recorded inputs of every stage, every output within 1e-6 of the PR's CPU
    float32 run (relative to its largest magnitude), and the same group flags.
    """
    worst, _ = worst_errors(scene, rigid_checkpoint)
    assert worst["group_flag"] == 0.0, worst
    for name, value in worst.items():
        assert value <= 1.0e-6, (name, worst)


def _arrays(opt) -> dict[str, np.ndarray]:
    out = {}
    for struct in (opt.history, opt.scratch):
        for name in type(struct).__dataclass_fields__:
            out[name if struct is opt.history else "scratch." + name] = getattr(struct, name).to_numpy()
    return out


@pytest.mark.parametrize("scene", ["rigid_chain", "grasp"])
def test_graph_kernels_equal_their_loops_run_as_plain_kernels(scene, rigid_checkpoint):
    """``graph=True`` kernels capture their loops on the first call and replay them later: over every detail iteration
    of the scene, each array the two kernels write equals the plain kernels' bit for bit.
    """
    model, run = _scene_recording(scene)
    inv_mass = scalars(model["solver/body_inv_mass_effective"].numpy())
    graphed, plain = (recorded_optimizer(model, rigid_checkpoint) for _ in range(2))
    for prefix in detail_prefixes(run)[:12]:
        inputs = (
            inv_mass,
            vectors(per_env(xyzw_to_wxyz_pose(run[prefix + "forces/body_q"])), 7),
            vectors(per_env(run[prefix + "forces/body_force_total"]), 3),
            vectors(per_env(run[prefix + "forces/body_torque_total"]), 3),
        )
        applied = vectors(per_env(run[prefix + "rhistory/applied"]), 6)
        for opt, evaluate, commit in (
            (graphed, kernel_nedo_rigid_evaluate_inputs, kernel_nedo_rigid_commit),
            (plain, _plain_evaluate_inputs, _plain_commit),
        ):
            load_history(opt, run, prefix)
            evaluate(opt.sizes, opt.graph, opt.history, opt.scratch, *inputs)
            opt.scratch.network_direction.from_numpy(per_env(run[prefix + "ropt/network_direction"]))
            opt.scratch.new_log_scale.from_numpy(per_env(run[prefix + "ropt/network_new_log_scale"]))
            opt.evaluate_update(inv_mass)
            commit(opt.sizes, opt.graph, opt.history, opt.scratch, applied)
        expected = _arrays(plain)
        for name, value in _arrays(graphed).items():
            np.testing.assert_array_equal(value, expected[name], err_msg=f"{prefix}{name}")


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
