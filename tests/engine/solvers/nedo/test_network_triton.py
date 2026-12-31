"""Tests of the Triton NeDO network against the float32 quadrants network, its own reruns, and itself with one
environment, in both precisions and at every tile size; the deformable network, then the rigid one.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from eden.engine.solvers.nedo.network import NedoNetwork, NetworkTopology
from tests.engine.solvers.nedo.test_network import (
    RECORDED_SCENES,
    RIGID_SCENES,
    batch_inputs,
    checkpoint,  # noqa: F401 -- fixture
    grasp_topology,
    output_error,
    parity,  # noqa: F401 -- fixture
    parity_inputs,
    parity_topology,
    recorded_calls,
    rigid_checkpoint,  # noqa: F401 -- fixture
    rigid_inputs,
    rigid_parity,  # noqa: F401 -- fixture
    rigid_parity_case,
    rigid_recorded_calls,
    run_quadrants,
)

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA or ROCm GPU", allow_module_level=True)
network_triton = pytest.importorskip("eden.engine.solvers.nedo.network.triton", reason="needs the triton package")
NedoTritonNetwork, TILE_ROWS = network_triton.NedoTritonNetwork, network_triton.TILE_ROWS
triton, tl = network_triton.triton, network_triton.tl
_round_tf32 = network_triton._round_tf32
AUTO_PRECISION = network_triton.triton_precision("auto", torch.device("cuda"))
HAS_TF32 = AUTO_PRECISION == "tf32"
PRECISIONS = ["fp32", pytest.param("tf32", marks=pytest.mark.skipif(not HAS_TF32, reason="no TF32 products"))]


@triton.jit
def _round_kernel(x_ptr, y_ptr, N: tl.constexpr):
    i = tl.arange(0, N)
    tl.store(y_ptr + i, _round_tf32(tl.load(x_ptr + i)))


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


def test_ada_fp16_tile_threshold(monkeypatch):
    device = torch.device("cuda")
    gpu = SimpleNamespace(major=8, minor=9, multi_processor_count=100)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: gpu)
    small = grid_topology(64, 199, groups=1)
    large = grid_topology(64, 200, groups=1)
    assert network_triton.tile_rows_for(small, device, "fp16", 96) == (32, 2)
    assert network_triton.tile_rows_for(large, device, "fp16", 96) == (64, 2)
    assert network_triton.tile_rows_for(large, device, "tf32", 96) == (16, 4)
    gpu.minor = 6
    assert network_triton.tile_rows_for(large, device, "fp16", 96) == (32, 2)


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
@pytest.mark.parametrize("precision", PRECISIONS)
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


@pytest.mark.parametrize("precision", PRECISIONS)
def test_matches_the_quadrants_network_on_a_grid_of_several_tiles_per_group(checkpoint, grid_case, precision):  # noqa: F811
    topology, features, log_scale, expected = grid_case
    for tile_rows in TILE_ROWS:
        network = NedoTritonNetwork(checkpoint, topology, 3, precision=precision, tile_rows=tile_rows)
        direction, new_log_scale = run_triton(network, features, log_scale)
        assert output_error(direction, new_log_scale, *expected, log_scale) < TOLERANCE[precision]


@pytest.mark.parametrize("scene", RECORDED_SCENES)
@pytest.mark.parametrize("precision", PRECISIONS)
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


@pytest.mark.parametrize("precision", PRECISIONS)
def test_reruns_give_the_same_bits(checkpoint, grid_case, precision):  # noqa: F811
    topology, features, log_scale, _ = grid_case
    first = run_triton(NedoTritonNetwork(checkpoint, topology, 3, precision=precision), features, log_scale)
    network = NedoTritonNetwork(checkpoint, topology, 3, precision=precision)
    for _ in range(3):
        again = run_triton(network, features, log_scale)
        assert all(torch.equal(a, b) for a, b in zip(first, again))


@pytest.mark.parametrize("precision", PRECISIONS)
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
    ("precision", "envs_per_program"), [("fp32", None), *(("tf32", e) for e in (None, 1, 2, 4, 8) if HAS_TF32)]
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


@pytest.mark.skipif(not HAS_TF32, reason="variable environment counts require TF32")
def test_envs_per_program_follows_the_batch_and_the_gpu(checkpoint):  # noqa: F811
    topology = grid_topology(33, 33, 1)
    assert NedoTritonNetwork(checkpoint, topology, 1).envs_per_program == 1
    assert NedoTritonNetwork(checkpoint, topology, 1024).envs_per_program == network_triton.ENVS_PER_PROGRAM["tf32"]
    assert NedoTritonNetwork(checkpoint, topology, 1024, precision="fp32").envs_per_program == 1
    with pytest.raises(ValueError, match="envs_per_program=3 with tiles of 16 rows; it must be 1, 2, 4 or 8"):
        NedoTritonNetwork(checkpoint, topology, 4, envs_per_program=3)
    with pytest.raises(ValueError, match="envs_per_program=2 with precision='fp32'; IEEE float32 runs one"):
        NedoTritonNetwork(checkpoint, topology, 4, precision="fp32", envs_per_program=2)


def test_the_kernels_round_to_tf32_as_the_host_does():
    """``_round_tf32`` gives the bits of ``_round_tf32_host`` on finite values, ties included, on either GPU vendor
    (PTX on CUDA, integer rounding on AMD), and keeps NaN a NaN and infinity infinite.
    """
    finite = np.random.default_rng(0).standard_normal(1000).astype(np.float32)
    ties = (np.arange(1, 9, dtype=np.uint32) << 13 | 0x1000 | 0x3F800000).view(np.float32)
    special = np.array([np.finfo(np.float32).max, np.nan, -np.nan, np.inf, -np.inf, 0.0, -0.0], dtype=np.float32)
    values = np.concatenate([finite, ties, -ties, special])
    x = torch.zeros(1024, device="cuda")
    x[: len(values)] = torch.from_numpy(values)
    y = torch.empty_like(x)
    _round_kernel[(1,)](x, y, N=1024)
    got = y[: len(values)].cpu().numpy()
    finite_values = np.isfinite(values)
    expected = network_triton._round_tf32_host(values[finite_values])
    np.testing.assert_array_equal(got[finite_values].view(np.uint32), expected.view(np.uint32))
    np.testing.assert_array_equal(np.isnan(got), np.isnan(values))
    np.testing.assert_array_equal(got[np.isinf(values)], values[np.isinf(values)])


def test_tf32_follows_the_triton_target(checkpoint):  # noqa: F811
    topology = grid_topology(5, 4)
    network = NedoTritonNetwork(checkpoint, topology, 1)
    if torch.version.hip is not None:
        from triton.backends.amd.compiler import HIPBackend

        current = triton.runtime.driver.active.get_current_target()
        allowed = HIPBackend(current).parse_options({}).allowed_dot_input_precisions
        assert network.precision == ("tf32" if "tf32" in allowed else "fp32")
    else:
        assert network.precision == "tf32"
    if not HAS_TF32:
        with pytest.raises(ValueError, match="precision='tf32'.*gfx"):
            NedoTritonNetwork(checkpoint, topology, 1, precision="tf32")


def test_tile_choice_depends_on_the_mesh_alone(checkpoint):  # noqa: F811
    small, large = grid_topology(33, 33, 1), grid_topology(317, 317, 1)
    for topology, envs in ((small, 1024), (large, 16)):
        one, many = NedoTritonNetwork(checkpoint, topology, 1), NedoTritonNetwork(checkpoint, topology, envs)
        assert (one.tile_rows, one.num_warps) == (many.tile_rows, many.num_warps)
    assert NedoTritonNetwork(checkpoint, large, 1).tile_rows > NedoTritonNetwork(checkpoint, small, 1).tile_rows


def test_refuses_an_unknown_precision_and_misshaped_inputs(checkpoint, parity):  # noqa: F811
    topology = parity_topology(parity)
    with pytest.raises(ValueError, match="precision='bf16'; supported"):
        NedoTritonNetwork(checkpoint, topology, 1, precision="bf16")
    network = NedoTritonNetwork(checkpoint, topology, 2)
    features = torch.zeros((topology.node_count, 1, 9), device="cuda")
    log_scale = torch.zeros((topology.group_count, 2, 1), device="cuda")
    with pytest.raises(ValueError, match=r"features is torch.float32 of shape \(123, 1, 9\)"):
        network.forward(features, log_scale)


# ----------------------------------------------------------------------------------------------------------------
# NeDO rigid
# ----------------------------------------------------------------------------------------------------------------


def chain_topology(bodies: int = 40, groups: int = 4) -> NetworkTopology:
    """A chain of ``bodies`` bodies cut into ``groups`` articulations of equal length (``scale_by="articulation"``)."""
    pairs = np.stack((np.arange(bodies - 1), np.arange(1, bodies)), 1)
    return NetworkTopology.from_pairs(pairs, bodies, np.repeat(np.arange(groups), bodies // groups))


@pytest.mark.parametrize("tile_rows", [rows for rows in TILE_ROWS if rows <= network_triton.max_program_rows(192)])
@pytest.mark.parametrize("precision", PRECISIONS)
def test_rigid_matches_the_quadrants_network(rigid_checkpoint, rigid_parity, precision, tile_rows):  # noqa: F811
    """S3.1 acceptance (a): on the PR's rigid parity inputs, within 1e-4 of the float32 network in IEEE float32 and
    within the PR's 2e-2 in TF32.
    """
    topology, features, log_scale = rigid_parity_case(rigid_parity)
    features, log_scale = features[:, None].contiguous(), log_scale[:, None].contiguous()
    expected = run_quadrants(NedoNetwork(rigid_checkpoint, topology, 1), features, log_scale)
    network = NedoTritonNetwork(rigid_checkpoint, topology, 1, precision=precision, tile_rows=tile_rows)
    direction, new_log_scale = run_triton(network, features, log_scale)
    assert output_error(direction, new_log_scale, *expected, log_scale) < TOLERANCE[precision]


@pytest.mark.parametrize("precision", PRECISIONS)
def test_rigid_matches_the_quadrants_network_on_random_inputs(rigid_checkpoint, precision):  # noqa: F811
    for topology in (grasp_topology(), chain_topology()):
        features, log_scale = rigid_inputs(topology, 5, seed=11)
        expected = run_quadrants(NedoNetwork(rigid_checkpoint, topology, 5), features, log_scale)
        network = NedoTritonNetwork(rigid_checkpoint, topology, 5, precision=precision)
        direction, new_log_scale = run_triton(network, features, log_scale)
        assert output_error(direction, new_log_scale, *expected, log_scale) < TOLERANCE[precision]


@pytest.mark.parametrize("scene", RIGID_SCENES)
@pytest.mark.parametrize("precision", PRECISIONS)
def test_rigid_matches_the_recorded_network_calls_of_the_pr(rigid_checkpoint, scene, precision):  # noqa: F811
    """Every rigid network call of the PR's CPU float32 run within the PR's tolerance of the precision."""
    topology, calls = rigid_recorded_calls(scene)
    network = NedoTritonNetwork(rigid_checkpoint, topology, 1, precision=precision)
    for name, features, log_scale, expected_direction, expected_log_scale in calls:
        direction, new_log_scale = run_triton(network, features[:, None].contiguous(), log_scale[:, None].contiguous())
        error = output_error(direction[:, 0], new_log_scale[:, 0], expected_direction, expected_log_scale, log_scale)
        assert error < TOLERANCE[precision], f"{scene} {name}: {error:.3g}"


@pytest.mark.parametrize("precision", PRECISIONS)
def test_rigid_reruns_give_the_same_bits(rigid_checkpoint, precision):  # noqa: F811
    """S3.1 acceptance (b) on CUDA: three reruns give the bits of a first network's call."""
    for topology in (grasp_topology(), chain_topology()):
        features, log_scale = rigid_inputs(topology, 4, seed=12)
        first = run_triton(NedoTritonNetwork(rigid_checkpoint, topology, 4, precision=precision), features, log_scale)
        network = NedoTritonNetwork(rigid_checkpoint, topology, 4, precision=precision)
        for _ in range(3):
            again = run_triton(network, features, log_scale)
            assert all(torch.equal(a, b) for a, b in zip(first, again))


@pytest.mark.skipif(not HAS_TF32, reason="the parallel rigid MLP requires TF32")
@pytest.mark.parametrize("envs", [1, 23, 256])
def test_parallel_rigid_mlp_matches_the_fused_network_bit_for_bit(rigid_checkpoint, envs):  # noqa: F811
    """Cover both product tile sizes and a partially filled final row tile."""
    for topology in (grasp_topology(), chain_topology()):
        features, log_scale = rigid_inputs(topology, envs, seed=37)
        network = NedoTritonNetwork(rigid_checkpoint, topology, envs, precision="tf32")
        assert network.mlp_input is not None
        parallel = run_triton(network, features, log_scale)
        network.mlp_input = network.mlp_hidden = None
        fused = run_triton(network, features, log_scale)
        for a, b in zip(parallel, fused, strict=True):
            assert torch.equal(a, b)


def valid_envs_per_program(network) -> list[int]:
    """Every count of environments per block program the network accepts: the fewest that fill a 16-row product,
    doubling up to the most that fit the shared memory; IEEE float32 takes the fewest only.
    """
    least = network_triton.min_envs_per_program(network.tile_rows)
    if network.precision == "fp32":
        return [least]
    most = network_triton.max_program_rows(192) // network.tile_rows
    return [e for e in (1, 2, 4, 8) if least <= e <= most]


@pytest.mark.parametrize("precision", PRECISIONS)
def test_rigid_environment_alone_gives_its_bits_in_a_batch(rigid_checkpoint, precision):  # noqa: F811
    """S3.1 acceptance (b) on CUDA: environment ``b`` alone gives the bits it gives in batches of 4 and 256, at every
    number of environments per program the network accepts and at the GPU's choice. The grasp's 3 bodies take 4-row
    tiles (4 environments per 16-row program at least), the chain's groups of 10 bodies 16-row tiles.
    """
    for topology, tile_rows in ((grasp_topology(), 4), (chain_topology(), 16)):
        features, log_scale = rigid_inputs(topology, 256, seed=13)
        alone = NedoTritonNetwork(rigid_checkpoint, topology, 1, precision=precision)
        assert alone.tile_rows == tile_rows
        picked = (0, 1, 2, 3, 5, 100, 255)
        single = {
            b: run_triton(alone, features[:, b : b + 1].contiguous(), log_scale[:, b : b + 1].contiguous())
            for b in picked
        }
        for envs in (4, 256):
            for per_program in (None, *valid_envs_per_program(alone)):
                network = NedoTritonNetwork(
                    rigid_checkpoint, topology, envs, precision=precision, envs_per_program=per_program
                )
                batch = run_triton(network, features[:, :envs].contiguous(), log_scale[:, :envs].contiguous())
                for b in (b for b in picked if b < envs):
                    where = (
                        f"environment {b} of {envs} at {network.envs_per_program} per program, {tile_rows}-row tiles"
                    )
                    assert torch.equal(single[b][0][:, 0], batch[0][:, b]), f"direction of {where}"
                    assert torch.equal(single[b][1][:, 0], batch[1][:, b]), f"log scale of {where}"


def test_rigid_tiles_and_programs(rigid_checkpoint, checkpoint):  # noqa: F811
    """Groups of at most 8 bodies take tiles of the next power of two (at least 4 rows), and a program holds at least
    16 rows; at width 192 it holds at most 32 (16 on a GPU with less than 99 KiB of shared memory per block), so 16-row
    tiles take 2 environments (1) where the deformable width takes 4. The deformable choices are unchanged.
    """
    wide = network_triton.max_program_rows(192)
    grasp = NedoTritonNetwork(rigid_checkpoint, grasp_topology(), 4096)
    assert (grasp.tile_rows, grasp.encode_envs_per_program) == (4, 4) and grasp.envs_per_program in (4, 8)
    assert NedoTritonNetwork(rigid_checkpoint, grasp_topology(), 1).envs_per_program == 4
    assert NedoTritonNetwork(rigid_checkpoint, grasp_topology(), 4096, precision="fp32").envs_per_program == 4
    pairs = np.stack((np.arange(4), np.arange(1, 5)), 1)
    five = NetworkTopology.from_pairs(pairs, 5, np.zeros(5, dtype=np.int64))
    assert NedoTritonNetwork(rigid_checkpoint, five, 1).tile_rows == 8
    chain = NedoTritonNetwork(rigid_checkpoint, chain_topology(), 4096)
    per_program = wide // 16 if HAS_TF32 else 1
    assert (chain.tile_rows, chain.envs_per_program, chain.encode_envs_per_program) == (16, per_program, 1)
    deformable = NedoTritonNetwork(checkpoint, grid_topology(33, 33, 1), 1024)
    assert deformable.envs_per_program == network_triton.ENVS_PER_PROGRAM[AUTO_PRECISION]
    assert deformable.encode_envs_per_program == 1
    if HAS_TF32:
        with pytest.raises(ValueError, match=r"envs_per_program=2 with tiles of 4 rows; .* at least 4 \(16 rows"):
            NedoTritonNetwork(rigid_checkpoint, grasp_topology(), 8, envs_per_program=2)
    with pytest.raises(ValueError, match=r"envs_per_program=8 with precision='fp32'; IEEE float32 runs 4 environments"):
        NedoTritonNetwork(rigid_checkpoint, grasp_topology(), 8, precision="fp32", envs_per_program=8)


def test_rigid_refuses_programs_larger_than_the_shared_memory(rigid_checkpoint, checkpoint):  # noqa: F811
    """At width 192 a program of 64 rows needs 112 KiB of shared memory, and one of 32 rows 80 KiB on a 64 KiB GPU; the
    constructor refuses them before a launch would, and the tile choice keeps under them on any graph.
    """
    wide = network_triton.max_program_rows(192)
    assert network_triton.max_program_rows(96) == 128 and wide in (16, 32)
    if HAS_TF32:
        refused_envs = rf"envs_per_program=4 with tiles of 16 rows; .* at most {wide} rows per program"
        with pytest.raises(ValueError, match=refused_envs):
            NedoTritonNetwork(rigid_checkpoint, chain_topology(), 8, envs_per_program=4)
    for rows in (rows for rows in network_triton.TILE_ROWS if rows > wide):
        with pytest.raises(ValueError, match=rf"tile_rows={rows} at width 192; .* at most {wide}"):
            NedoTritonNetwork(rigid_checkpoint, grasp_topology(), 1, tile_rows=rows)
    large = chain_topology(4000, 1)
    assert NedoTritonNetwork(rigid_checkpoint, large, 1).tile_rows <= wide
    expected = 64 if HAS_TF32 else 32
    assert NedoTritonNetwork(checkpoint, grid_topology(317, 317, 1), 1).tile_rows == expected


def test_rigid_fp16_fits_small_shared_memory(rigid_checkpoint, monkeypatch):  # noqa: F811
    from eden.engine.solvers.nedo.network import target

    monkeypatch.setattr(target, "_shared_memory_of", lambda index: 64 * 1024)
    topology = chain_topology()
    network = NedoTritonNetwork(rigid_checkpoint, topology, 3, precision="fp16")
    assert (network.tile_rows, network.envs_per_program) == (16, 1)
    outputs = run_triton(network, *rigid_inputs(topology, 3, seed=37))
    assert all(torch.isfinite(value).all() for value in outputs)


def test_rigid_refuses_misshaped_inputs(rigid_checkpoint):  # noqa: F811
    network = NedoTritonNetwork(rigid_checkpoint, grasp_topology(), 2)
    features = torch.zeros((3, 2, 9), device="cuda")
    log_scale = torch.zeros((1, 2, 2), device="cuda")
    with pytest.raises(ValueError, match=r"features is torch.float32 of shape \(3, 2, 9\).*shape \(3, 2, 42\)"):
        network.forward(features, log_scale)


@pytest.mark.parametrize("precision", PRECISIONS)
def test_nan_in_one_environment_does_not_contaminate_other_environments(checkpoint, precision):  # noqa: F811
    """Packing multiple environments into one block program (E > 1) must isolate NaN/Inf in env 0 from envs 1..3."""
    topology = grid_topology(8, 8, groups=1)
    generator = torch.Generator().manual_seed(7)
    features = 5.0 * torch.tanh(torch.randn((topology.node_count, 4, 9), generator=generator))
    log_scale = (np.log(1.0e-4) + torch.randn((1, 4, 1), generator=generator)).float()
    network = NedoTritonNetwork(
        checkpoint,
        topology,
        4,
        precision=precision,
        tile_rows=8 if precision == "fp32" else 16,
        envs_per_program=2 if precision == "fp32" else 4,
    )
    clean_dir, clean_scale = run_triton(network, features, log_scale)
    poisoned = features.clone()
    poisoned[0, 0, 0] = float("nan")
    poisoned[1, 0, 1] = float("inf")
    got_dir, got_scale = run_triton(network, poisoned, log_scale)
    assert torch.isnan(got_scale[:, 0]).all()
    for b in range(1, 4):
        assert torch.isfinite(got_dir[:, b]).all()
        assert torch.isfinite(got_scale[:, b]).all()
        assert torch.equal(got_dir[:, b], clean_dir[:, b])
        assert torch.equal(got_scale[:, b], clean_scale[:, b])


def test_half_network_folds_both_heads_before_casting():
    rng = np.random.default_rng(17)
    weights = {}
    x = rng.normal(size=(8, 96)).astype(np.float32)
    expected = {}
    for norm, layers in (("norm2", ("mlp1",)), ("out", ("dir1", "sc1"))):
        gain = weights[norm + "_g"] = rng.normal(size=96).astype(np.float32)
        shift = weights[norm + "_b"] = rng.normal(size=96).astype(np.float32)
        for name in layers:
            w = weights[name + "_wt"] = rng.normal(size=(96, 32)).astype(np.float32)
            b = weights[name + "_b"] = rng.normal(size=32).astype(np.float32)
            expected[name] = (x.astype(float) * gain + shift) @ w + b
    network_triton._fold_norms(weights)
    for norm in ("norm2", "out"):
        np.testing.assert_array_equal(weights[norm + "_g"], 1)
        np.testing.assert_array_equal(weights[norm + "_b"], 0)
    for name, target in expected.items():
        result = x.astype(float) @ weights[name + "_wt"] + weights[name + "_b"]
        np.testing.assert_allclose(result, target, atol=3e-6)
