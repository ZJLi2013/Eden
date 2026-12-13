"""Tests of the Triton NeDO network against the float32 quadrants network, its own reruns, and itself with one
environment, in both precisions and at every tile size.
"""

import numpy as np
import pytest
import torch

from eden.engine.solvers.nedo.network import NedoNetwork, NetworkTopology
from tests.engine.solvers.nedo.test_network import (
    RECORDED_SCENES,
    batch_inputs,
    checkpoint,  # noqa: F401 -- fixture
    output_error,
    parity,  # noqa: F401 -- fixture
    parity_inputs,
    parity_topology,
    recorded_calls,
    run_quadrants,
)

if not torch.cuda.is_available():
    pytest.skip("the Triton network runs on CUDA, and torch sees no CUDA device", allow_module_level=True)
network_triton = pytest.importorskip("eden.engine.solvers.nedo.network_triton", reason="needs the triton package")
NedoTritonNetwork, TILE_ROWS = network_triton.NedoTritonNetwork, network_triton.TILE_ROWS

#: The PR's tolerances of a deployed call against eager IEEE float32 (``_src/core/precision.py:38``).
TOLERANCE = {"fp32": 1.0e-4, "tf32": 2.0e-2}
#: Tolerances against the recorded calls. The PR's own TF32 network, eager or compiled, misses 2e-2 on one recorded
#: input: 2.85e-2 (eager) and 2.75e-2 (compiled) at cloth_sphere step 77 iteration 0, where the port's TF32 network
#: gives 2.49e-2 (``nedo-newton-progress/tools/s17_pr_network_errors.py``). The PR checks only the first call.
RECORDED_TOLERANCE = {"fp32": 1.0e-4, "tf32": 3.0e-2}


def grid_topology(nx: int, ny: int, groups: int = 2) -> NetworkTopology:
    """A triangulated ``nx`` x ``ny`` grid (one diagonal per cell) cut into ``groups`` bands of rows, with the PR's
    graph: both directions of every edge and a self loop, sorted by target with a stable sort.
    """
    index = np.arange(nx * ny).reshape(ny, nx)
    pairs = np.concatenate(
        (
            np.stack((index[:, :-1].ravel(), index[:, 1:].ravel()), 1),
            np.stack((index[:-1, :].ravel(), index[1:, :].ravel()), 1),
            np.stack((index[:-1, :-1].ravel(), index[1:, 1:].ravel()), 1),
        )
    )
    loops = np.arange(nx * ny)
    source = np.concatenate((pairs[:, 0], pairs[:, 1], loops))
    target = np.concatenate((pairs[:, 1], pairs[:, 0], loops))
    order = np.argsort(target, kind="stable")
    row_ptr = np.concatenate(([0], np.cumsum(np.bincount(target, minlength=nx * ny))))
    group = np.minimum(np.arange(nx * ny) * groups // (nx * ny), groups - 1)
    return NetworkTopology(source[order], row_ptr, group)


def run_triton(network, features: torch.Tensor, log_scale: torch.Tensor):
    direction, new_log_scale = network.forward(features.cuda(), log_scale.cuda())
    return direction.cpu(), new_log_scale.cpu()


@pytest.fixture(scope="module")
def grid_case(checkpoint):  # noqa: F811
    """A 48 x 48 grid of two groups, random inputs of three environments, and the quadrants outputs. A group spans 72
    tiles of 16 rows, so the pool of 16-row tiles sums two blocks of tile partials.
    """
    topology = grid_topology(48, 48)
    generator = torch.Generator().manual_seed(1)
    features = 10.0 * torch.tanh(torch.randn((topology.node_count, 3, 9), generator=generator))
    log_scale = (np.log(1.0e-4) + torch.randn((topology.group_count, 3, 1), generator=generator)).float()
    expected = run_quadrants(NedoNetwork(checkpoint, topology, 3), features, log_scale)
    return topology, features, log_scale, expected


@pytest.mark.parametrize("tile_rows", TILE_ROWS)
@pytest.mark.parametrize("precision", ["fp32", "tf32"])
def test_matches_the_quadrants_network(checkpoint, parity, precision, tile_rows):  # noqa: F811
    """S1.7 acceptance: within 1e-4 of the float32 network in IEEE float32, within the PR's 2e-2 in TF32."""
    topology = parity_topology(parity)
    quadrants_network = NedoNetwork(checkpoint, topology, 1)
    network = NedoTritonNetwork(checkpoint, topology, 1, precision=precision, tile_rows=tile_rows)
    for iteration in parity["iterations"]:
        features, log_scale = parity_inputs(parity, iteration)
        features, log_scale = features[:, None].contiguous(), log_scale[:, None].contiguous()
        expected = run_quadrants(quadrants_network, features, log_scale)
        direction, new_log_scale = run_triton(network, features, log_scale)
        assert output_error(direction, new_log_scale, *expected, log_scale) < TOLERANCE[precision]


@pytest.mark.parametrize("precision", ["fp32", "tf32"])
def test_matches_the_quadrants_network_on_a_grid_of_several_tiles_per_group(checkpoint, grid_case, precision):  # noqa: F811
    topology, features, log_scale, expected = grid_case
    for tile_rows in TILE_ROWS:
        network = NedoTritonNetwork(checkpoint, topology, 3, precision=precision, tile_rows=tile_rows)
        direction, new_log_scale = run_triton(network, features, log_scale)
        assert output_error(direction, new_log_scale, *expected, log_scale) < TOLERANCE[precision]


@pytest.mark.parametrize("scene", RECORDED_SCENES)
@pytest.mark.parametrize("precision", ["fp32", "tf32"])
def test_matches_the_recorded_network_calls_of_the_pr(checkpoint, scene, precision):  # noqa: F811
    """Every network call of the PR's CPU float32 run within the PR's tolerance of the precision, the TF32 one widened
    to what the PR's own TF32 network gives on these inputs.
    """
    topology, calls = recorded_calls(scene, "cpu-fp32-run0")
    network = NedoTritonNetwork(checkpoint, topology, 1, precision=precision)
    for name, features, log_scale, expected_direction, expected_log_scale in calls:
        direction, new_log_scale = run_triton(network, features[:, None].contiguous(), log_scale[:, None].contiguous())
        error = output_error(direction[:, 0], new_log_scale[:, 0], expected_direction, expected_log_scale, log_scale)
        assert error < RECORDED_TOLERANCE[precision], f"{scene} {name}: {error:.3g}"


@pytest.mark.parametrize("precision", ["fp32", "tf32"])
def test_reruns_give_the_same_bits(checkpoint, grid_case, precision):  # noqa: F811
    topology, features, log_scale, _ = grid_case
    first = run_triton(NedoTritonNetwork(checkpoint, topology, 3, precision=precision), features, log_scale)
    network = NedoTritonNetwork(checkpoint, topology, 3, precision=precision)
    for _ in range(3):
        again = run_triton(network, features, log_scale)
        assert all(torch.equal(a, b) for a, b in zip(first, again))


@pytest.mark.parametrize("precision", ["fp32", "tf32"])
def test_an_environment_alone_gives_its_bits_in_a_batch(checkpoint, parity, grid_case, precision):  # noqa: F811
    cases = [
        grid_case[:3],
        (parity_topology(parity), *batch_inputs(*parity_inputs(parity, parity["iterations"][0]), 4)),
    ]
    for topology, features, log_scale in cases:
        envs = features.shape[1]
        batch = run_triton(NedoTritonNetwork(checkpoint, topology, envs, precision=precision), features, log_scale)
        alone = NedoTritonNetwork(checkpoint, topology, 1, precision=precision)
        for b in range(envs):
            single = run_triton(alone, features[:, b : b + 1].contiguous(), log_scale[:, b : b + 1].contiguous())
            assert torch.equal(single[0][:, 0], batch[0][:, b])
            assert torch.equal(single[1][:, 0], batch[1][:, b])


@pytest.mark.parametrize(
    ("precision", "envs_per_program"), [("fp32", None), *(("tf32", e) for e in (None, 1, 2, 4, 8))]
)
def test_an_environment_alone_gives_its_bits_in_batches_of_up_to_1024(checkpoint, precision, envs_per_program):  # noqa: F811
    """S2.4 and S2.8 acceptance: environment ``b`` alone, one environment per program, gives the bits it gives in
    batches of 3, 4, 64 and 1024 environments at any number of environments per program (None: the GPU's choice).
    """
    topology = grid_topology(33, 33, 1)
    generator = torch.Generator().manual_seed(2)
    features = 10.0 * torch.tanh(torch.randn((topology.node_count, 1024, 9), generator=generator))
    log_scale = (np.log(1.0e-4) + torch.randn((1, 1024, 1), generator=generator)).float()
    alone = NedoTritonNetwork(checkpoint, topology, 1, precision=precision, envs_per_program=1)
    picked = (0, 1, 2, 3, 40, 63, 517, 1022, 1023)
    single = {
        b: run_triton(alone, features[:, b : b + 1].contiguous(), log_scale[:, b : b + 1].contiguous()) for b in picked
    }
    for envs in (3, 4, 64, 1024):
        network = NedoTritonNetwork(checkpoint, topology, envs, precision=precision, envs_per_program=envs_per_program)
        batch = run_triton(network, features[:, :envs].contiguous(), log_scale[:, :envs].contiguous())
        per_program = network.envs_per_program
        for b in (b for b in picked if b < envs):
            where = f"environment {b} of {envs} at {per_program} per program"
            assert torch.equal(single[b][0][:, 0], batch[0][:, b]), f"direction of {where}"
            assert torch.equal(single[b][1][:, 0], batch[1][:, b]), f"log scale of {where}"


def test_envs_per_program_follows_the_batch_and_the_gpu(checkpoint):  # noqa: F811
    topology = grid_topology(33, 33, 1)
    assert NedoTritonNetwork(checkpoint, topology, 1).envs_per_program == 1
    assert NedoTritonNetwork(checkpoint, topology, 1024).envs_per_program == network_triton.ENVS_PER_PROGRAM["tf32"]
    assert NedoTritonNetwork(checkpoint, topology, 1024, precision="fp32").envs_per_program == 1
    with pytest.raises(ValueError, match="envs_per_program=3 with tiles of 16 rows; it must be 1, 2, 4 or 8"):
        NedoTritonNetwork(checkpoint, topology, 4, envs_per_program=3)
    with pytest.raises(ValueError, match="envs_per_program=2 with precision='fp32'; IEEE float32 runs one"):
        NedoTritonNetwork(checkpoint, topology, 4, precision="fp32", envs_per_program=2)


def test_tile_choice_depends_on_the_mesh_alone(checkpoint):  # noqa: F811
    small, large = grid_topology(33, 33, 1), grid_topology(317, 317, 1)
    for topology, envs in ((small, 1024), (large, 16)):
        one, many = NedoTritonNetwork(checkpoint, topology, 1), NedoTritonNetwork(checkpoint, topology, envs)
        assert (one.tile_rows, one.num_warps) == (many.tile_rows, many.num_warps)
    assert NedoTritonNetwork(checkpoint, large, 1).tile_rows > NedoTritonNetwork(checkpoint, small, 1).tile_rows


def test_refuses_an_unknown_precision_and_misshaped_inputs(checkpoint, parity):  # noqa: F811
    topology = parity_topology(parity)
    with pytest.raises(ValueError, match="precision='fp16'; supported: \\['fp32', 'tf32'\\]"):
        NedoTritonNetwork(checkpoint, topology, 1, precision="fp16")
    network = NedoTritonNetwork(checkpoint, topology, 2)
    features = torch.zeros((topology.node_count, 1, 9), device="cuda")
    log_scale = torch.zeros((topology.group_count, 2, 1), device="cuda")
    with pytest.raises(ValueError, match=r"features is torch.float32 of shape \(123, 1, 9\)"):
        network.forward(features, log_scale)
