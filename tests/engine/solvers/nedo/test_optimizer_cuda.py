"""The NeDO deformable optimizer on CUDA: the block reductions and the CUDA graphs that run only there.

On the CPU a block of the group reductions is one thread (``test_optimizer.py`` holds the CPU to the PR's sums bit for
bit). On CUDA a block of ``threads`` threads combines its nodes with a tree in shared memory, and the input and commit
kernels run as CUDA graphs (``graph=True``). Checked here: the reductions against float64 sums of the same values, the
stages against the PR's CPU float32 recordings at the stage 1 tolerances, each graph against the same loops run as
plain kernels bit for bit, reruns bit for bit, and one environment against the same environment in a batch.
"""

import types

import genesis as gs
import numpy as np
import pytest
import quadrants as qd
import torch
from genesis.utils.data import DataKind, iter_data

import eden as en
from eden.engine.solvers.nedo.optimizer import (
    CHUNK_ROWS,
    NedoOptimizer,
    kernel_nedo_commit,
)
from tests.engine.solvers.nedo.recorded_scenes import weights_path
from tests.engine.solvers.nedo.reference_optimizer import evaluate_inputs, kernel_nedo_evaluate_inputs
from tests.engine.solvers.nedo.test_optimizer import (
    PR_PARITY,
    SCENES,
    _batch_run,
    _run_recording,
    detail_prefixes,
    load_iteration_state,
    recorded_info,
    recorded_optimizer,
    vectors,
    worst_errors,
)

if not torch.cuda.is_available():
    pytest.skip("the block reductions and CUDA graphs run on CUDA, and torch sees no device", allow_module_level=True)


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
def parity() -> dict:
    if not PR_PARITY.is_file():
        pytest.skip(f"needs the deformable parity tensors of newton-neural PR 8 at {PR_PARITY} (set NEDO_PR8_ROOT)")
    return torch.load(PR_PARITY, weights_only=True)


@pytest.fixture(scope="module")
def network_checkpoint():
    from eden.engine.solvers.nedo.checkpoint import load_nedo_checkpoint

    return load_nedo_checkpoint(weights_path())


@pytest.mark.parametrize("chunk_rows", [CHUNK_ROWS, 64])
def test_block_reductions_are_the_float64_sums_up_to_rounding(chunk_rows):
    """The peak and the free count of each group are exact; the sum of scaled squares and the RMS are within 1e-6 of
    the float64 sum of the same terms. ``chunk_rows=64`` cuts cloth_hang's group into 18 chunks of 64-thread blocks.
    """
    model, run, _ = _run_recording("cloth_hang")
    info = recorded_info(model)
    opt = recorded_optimizer(model, chunk_rows=chunk_rows)
    assert opt.sizes.threads == min(chunk_rows, CHUNK_ROWS)
    group = model["nedo/graph_group"].numpy()
    free = ((model["model/particle_flags"].numpy() & 1) != 0) & (model["model/particle_mass"].numpy() > 0.0)
    for prefix in detail_prefixes(run):
        load_iteration_state(opt, run, prefix)
        forces = run[prefix + "forces/total"].numpy()
        evaluate_inputs(
            opt, info, vectors(forces[:, None]), vectors(run[prefix + "forces/particle_q"].numpy()[:, None])
        )
        gradient = np.where(free[:, None], -forces, 0.0).astype(np.float32)
        for g in range(int(group.max()) + 1):
            rows = gradient[group == g].astype(np.float64)
            peak = np.abs(rows).max()
            squares = ((rows / np.float64(np.float32(peak))) ** 2).sum()
            rms = peak * np.sqrt(squares / (3.0 * free[group == g].sum()))
            assert opt.scratch.peak.to_numpy()[g, 0] == np.float32(peak)
            assert opt.scratch.free_count.to_numpy()[g, 0] == free[group == g].sum()
            assert abs(opt.scratch.scaled_squares.to_numpy()[g, 0] - squares) <= 1.0e-6 * squares
            assert abs(opt.scratch.rms.to_numpy()[g, 0] - rms) <= 1.0e-6 * rms


@pytest.mark.parametrize("scene", SCENES)
def test_each_stage_stays_within_the_stage_1_tolerances_of_the_pr_cpu_recording(scene):
    """Each stage fed the recorded inputs of the PR's CPU float32 run: the tolerances of S1.6's GPU check (5e-6 on
    the features, the frames at 1e-5 abs) and 1e-6 on the updates and the history; the peak and the flags exact.
    """
    model, run, _ = _run_recording(scene)
    worst = worst_errors(recorded_optimizer(model), recorded_info(model), run)
    assert worst["gradient"] == 0.0 and worst["peak"] == 0.0 and worst["group flag"] == 0.0, worst
    assert worst["rms"] <= 5.0e-6 and worst["features"] <= 5.0e-6, worst
    assert worst["features with the port's frames"] <= 5.0e-6 and worst["frames (abs)"] <= 1.0e-5, worst
    for name in ("proposed update", "filtered update", "stored update", "last gradient", "last update", "log scale"):
        assert worst[name] <= 1.0e-6, (name, worst)


def _arrays(opt: NedoOptimizer) -> dict[str, np.ndarray]:
    """Every array of the optimizer's history and scratch, by name."""
    holder = types.SimpleNamespace(optimizer=opt.data)
    return {
        item.name: item.array.to_numpy() for item in iter_data(holder, "optimizer") if item.kind != DataKind.CONSTANT
    }


def test_the_cuda_graphs_give_the_bits_of_the_same_loops_as_plain_kernels():
    """``kernel_nedo_evaluate_inputs`` and ``kernel_nedo_commit`` run as CUDA graphs; their loops run as plain kernels
    on a copy of the same inputs give every array the same bits, over several calls so that replays are compared.
    """
    eager_inputs = qd.kernel(kernel_nedo_evaluate_inputs.__wrapped__)
    eager_commit = qd.kernel(kernel_nedo_commit.__wrapped__)
    model, run, _ = _run_recording("cloth_sphere")
    info = recorded_info(model)
    graphed, eager = recorded_optimizer(model, chunk_rows=64), recorded_optimizer(model, chunk_rows=64)
    prefixes = detail_prefixes(run)
    assert len(prefixes) >= 4
    for prefix in prefixes:
        forces = vectors(run[prefix + "forces/total"].numpy()[:, None])
        positions = vectors(run[prefix + "forces/particle_q"].numpy()[:, None])
        applied = vectors(run[prefix + "apply/applied"].numpy()[:, None])
        for opt in (graphed, eager):
            opt.scratch.direction.from_numpy(run[prefix + "opt/network_direction"].numpy()[:, None])
            opt.scratch.new_log_scale.from_numpy(run[prefix + "opt/network_new_log_scale"].numpy()[:, None])
        evaluate_inputs(graphed, info, forces, positions)
        eager_inputs(eager.sizes, True, eager.graph, eager.history, eager.scratch, info, forces, positions)
        for opt in (graphed, eager):
            opt.evaluate_update(info)
        graphed.commit(info, applied)
        eager_commit(eager.sizes, eager.graph, eager.history, eager.scratch, info, applied)
        a, b = _arrays(graphed), _arrays(eager)
        for name in a:
            np.testing.assert_array_equal(a[name], b[name], err_msg=f"{prefix}{name}")


@pytest.mark.parametrize("chunk_rows", [CHUNK_ROWS, 16])
def test_reruns_and_an_environment_alone_give_the_bits_of_a_batch(parity, network_checkpoint, chunk_rows):
    """Three iterations with the network on four perturbed copies of the parity mesh: a rerun gives the same bits,
    and each environment alone gives the bits it gives in the batch of four.
    """
    batch = _batch_run(parity, network_checkpoint, [0, 1, 2, 3], chunk_rows=chunk_rows)
    again = _batch_run(parity, network_checkpoint, [0, 1, 2, 3], chunk_rows=chunk_rows)
    for name, value in batch.items():
        assert np.array_equal(value, again[name]), name
    for b in range(4):
        alone = _batch_run(parity, network_checkpoint, [b], chunk_rows=chunk_rows)
        for name, value in alone.items():
            assert np.array_equal(value[:, 0], batch[name][:, b]), (name, b)
