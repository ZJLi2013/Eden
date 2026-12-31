"""Tests of the float32 quadrants NeDO network against the PR's parity recordings, a float64 torch copy of the PR's
``NeDONetwork.forward``, its own reruns, and itself with one environment; the deformable network, then the rigid one.
"""

import numpy as np
import pytest
import quadrants as qd
import torch

from eden.engine.solvers.nedo.checkpoint import RIGID_WEIGHTS, NedoCheckpoint, fetch_nedo_weights, load_nedo_checkpoint
from eden.engine.solvers.nedo.network import NedoNetwork, NetworkTopology
from eden.engine.solvers.nedo.network.quadrants import _array

# PR_PARITY: the deformable parity tensors of newton-neural PR 8, recorded from the training code. RECORDINGS: the
# recordings of PR 8's solver (task S1.0), per scene the model's NeDO graph and, per iteration of each detail step, the
# network's inputs and outputs.
from tests.engine.solvers.nedo.recorded_scenes import PR8_ROOT, PR_PARITY, PR_WEIGHTS, RECORDINGS, weights_path

RECORDED_SCENES = ("cloth_hang", "cloth_sphere", "tet_drop", "two_layer")
#: The rigid parity tensors of newton-neural PR 8, recorded from the training code: two worlds, an articulation and a
#: free body in each, one kinematic body (``tests/test_nedo.py:423-467``).
RIGID_PARITY = PR8_ROOT / "newton_neural/tests/reference/nedo_rigid_parity.pt"


@pytest.fixture(scope="module")
def checkpoint() -> NedoCheckpoint:
    return load_nedo_checkpoint(weights_path())


@pytest.fixture(scope="module")
def rigid_checkpoint() -> NedoCheckpoint:
    return load_nedo_checkpoint(fetch_nedo_weights(RIGID_WEIGHTS), model="NeDORigid")


@pytest.fixture(scope="module")
def rigid_parity() -> dict:
    if not RIGID_PARITY.is_file():
        pytest.skip(f"needs the rigid parity tensors of newton-neural PR 8 at {RIGID_PARITY} (set NEDO_PR8_ROOT)")
    return torch.load(RIGID_PARITY, weights_only=True)


@pytest.fixture(scope="module")
def parity() -> dict:
    if not PR_PARITY.is_file():
        pytest.skip(f"needs the deformable parity tensors of newton-neural PR 8 at {PR_PARITY} (set NEDO_PR8_ROOT)")
    return torch.load(PR_PARITY, weights_only=True)


# ----------------------------------------------------------------------------------------------------------------
# Helpers shared with test_network_triton.py
# ----------------------------------------------------------------------------------------------------------------


def parity_topology(parity: dict) -> NetworkTopology:
    return NetworkTopology(parity["graph_edges"][0].numpy(), parity["row_ptr"].numpy(), parity["node_ids"].numpy())


def parity_inputs(parity: dict, iteration: dict, *, include_history=False) -> tuple[torch.Tensor, torch.Tensor]:
    """``(features (N, 9), log_scale (G, 1))`` of one recorded iteration, computed as the PR's optimizer kernels
    compute them (``_src/nedo/optimizer_kernels.py:96-112``, ``293-353``); the test of the PR does the same.
    """
    group = parity["node_ids"]
    free = ~parity["pinned"]
    count = int(group.max()) + 1
    gradient = iteration["gradient"] * free[:, None]
    peak = torch.zeros(count).scatter_reduce(0, group, gradient.abs().amax(1), "amax")
    divisor = torch.where(peak > 0, peak, torch.ones_like(peak))
    squares = torch.zeros(count).index_add(0, group, ((gradient / divisor[group, None]) ** 2).sum(1))
    free_count = torch.zeros(count).index_add(0, group, free.float())
    tiny = torch.finfo(torch.float32).tiny
    mean_square = (squares / torch.clamp(3 * free_count, min=1)).clamp_min(tiny)
    rms = (peak * mean_square.sqrt()).clamp_min(tiny)[group, None]
    log_scale = iteration["log_scale"][:, 0, :1]
    frames = iteration["frames"]

    def local(v):
        return torch.einsum("nij,ni->nj", frames, v)

    last_gradient = iteration["last_gradient"] * free[:, None]
    last_update = iteration["last_update"] * free[:, None]
    scale = log_scale.exp()[group]
    features = torch.cat((local(gradient / rms), local(last_gradient / rms), local(last_update) / scale), 1)
    if include_history:
        older = iteration["older"] * free[:, None]
        for pair in older.split(6, dim=1):
            features = torch.cat((features, local(pair[:, :3] / rms), local(pair[:, 3:]) / scale), dim=1)
        features = torch.cat((features, rms.log10()), dim=1)
    return 10.0 * torch.tanh(features / 10.0), log_scale.contiguous()


def torch_forward(checkpoint: NedoCheckpoint, topology: NetworkTopology, features, log_scale, dtype=torch.float64):
    """``NeDONetwork.forward`` of the PR (``_src/nedo/network.py:157-195``) for one environment, in ``dtype``."""
    p = {name: value.to(dtype) for name, value in checkpoint.state.items()}
    source = torch.from_numpy(topology.source).long()
    target = torch.repeat_interleave(torch.arange(topology.node_count), torch.from_numpy(np.diff(topology.row_ptr)))
    group = torch.from_numpy(topology.group).long()
    x = features.to(dtype)

    def linear(name, v):
        return v @ p[f"{name}.weight"].T + p[f"{name}.bias"]

    def norm(name, v):
        return torch.nn.functional.layer_norm(v, (v.shape[-1],), p[f"{name}.weight"], p[f"{name}.bias"], 1e-5)

    silu, gelu = torch.nn.functional.silu, torch.nn.functional.gelu
    h = linear("input_encoder.2", silu(linear("input_encoder.0", x)))
    gathered = norm("blocks.0.norm1", h)[source]
    mean = (
        torch.zeros_like(h).index_add_(0, target, gathered) * torch.from_numpy(topology.inv_degree).to(dtype)[:, None]
    )
    h = h + linear("blocks.0.projection", mean)
    h = h + linear("blocks.0.mlp.2", gelu(linear("blocks.0.mlp.0", norm("blocks.0.norm2", h))))
    z = norm("output_norm", h)
    direction = torch.tanh(linear("direction_head.2", silu(linear("direction_head.0", z))))
    pooled = torch.zeros(topology.group_count, z.shape[1], dtype=dtype).index_add_(0, group, z)
    pooled = pooled * torch.from_numpy(topology.inv_group_size).to(dtype)[:, None]
    control = linear("scale_head.2", silu(linear("scale_head.0", pooled)))
    if checkpoint.settings["scale_response"] == "log_reciprocal":
        magnitude = torch.log1p(torch.log1p(control.abs()))
        return direction, log_scale.to(dtype) + torch.where(control >= 0, magnitude, -magnitude)
    return direction, log_scale.to(dtype) + 2.0 * torch.tanh(control / 2.0) - 1.0


def recorded_calls(scene: str, run: str):
    """``(topology, calls)`` of a PR 8 recording: the model's graph and a list of ``(name, features (N, 9), log_scale
    (G, 1), direction (N, 3), new_log_scale (G, 1))``, one per recorded network call. Skips when the files are
    missing.
    """
    model_path, run_path = RECORDINGS / scene / "model.pt", RECORDINGS / scene / f"{run}.pt"
    if not (model_path.is_file() and run_path.is_file()):
        pytest.skip(f"needs the PR 8 recordings of task S1.0 at {model_path} and {run_path}")
    model = torch.load(model_path, map_location="cpu", weights_only=True)
    record = torch.load(run_path, map_location="cpu", weights_only=True)
    topology = NetworkTopology(
        model["nedo/graph_source"].numpy(), model["nedo/graph_row_ptr"].numpy(), model["nedo/graph_group"].numpy()
    )
    assert np.array_equal(topology.inv_degree, model["nedo/graph_inv_degree"][:, 0].numpy())
    assert np.array_equal(topology.inv_group_size, model["nedo/graph_inv_group_size"][:, 0].numpy())
    calls = []
    for key in sorted(k for k in record if k.endswith("/opt/features")):
        prefix = key[: -len("features")]
        calls.append(
            (
                prefix,
                record[key],
                record[prefix + "log_scale"],
                record[prefix + "network_direction"],
                record[prefix + "network_new_log_scale"],
            )
        )
    return topology, calls


def run_quadrants(network: NedoNetwork, features: torch.Tensor, log_scale: torch.Tensor):
    """Run the quadrants network on (N, B, IN) and (G, B, S) torch tensors; return the outputs as torch tensors."""
    top, sizes = network.topology, network.sizes
    inputs = _array(qd.f32, tuple(features.shape), features.numpy())
    scales = _array(qd.f32, tuple(log_scale.shape), log_scale.numpy())
    direction = _array(qd.f32, (top.node_count, sizes.envs, sizes.vectors))
    new_log_scale = _array(qd.f32, (top.group_count, sizes.envs, sizes.scales))
    network.forward(inputs, scales, direction, new_log_scale)
    return torch.from_numpy(direction.to_numpy()), torch.from_numpy(new_log_scale.to_numpy())


def output_error(direction, new_log_scale, expected_direction, expected_log_scale, log_scale) -> float:
    """The PR's measure of a deployed call against the eager float32 one (``_src/nedo/learned.py:179-198``): the
    largest difference of the direction and of the change of the log scale over ``max(|expected|max, 1)``.
    """
    error = 0.0
    pairs = ((direction, expected_direction), (new_log_scale - log_scale, expected_log_scale - log_scale))
    for value, expected in pairs:
        value, expected = value.double(), expected.double()
        error = max(error, float((value - expected).abs().max() / expected.abs().max().clamp_min(1.0)))
    return error


def batch_inputs(features: torch.Tensor, log_scale: torch.Tensor, envs: int, seed: int = 0):
    """``envs`` environments of different inputs: environment 0 is the given one, the others are perturbed."""
    generator = torch.Generator().manual_seed(seed)
    batch = [features]
    scales = [log_scale]
    for _ in range(1, envs):
        batch.append(features + 0.5 * torch.randn(features.shape, generator=generator))
        scales.append(log_scale + 0.3 * torch.randn(log_scale.shape, generator=generator))
    return torch.stack(batch, 1).contiguous(), torch.stack(scales, 1).contiguous()


# ----------------------------------------------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------------------------------------------


def test_matches_the_training_recording(parity):
    """S1.7 acceptance: the update and the new log scale of every recorded iteration within 1e-4, as the PR's
    ``test_deformable_network_parity`` checks its own network.
    """
    topology = parity_topology(parity)
    checkpoint = load_nedo_checkpoint(PR_WEIGHTS)
    assert np.array_equal(topology.row_ptr, parity["row_ptr"].numpy())
    network = NedoNetwork(checkpoint, topology, 1)
    group, pinned = parity["node_ids"], parity["pinned"]
    for iteration in parity["iterations"]:
        features, log_scale = parity_inputs(parity, iteration, include_history=checkpoint.settings["input_size"] == 22)
        direction, new_log_scale = run_quadrants(network, features[:, None], log_scale[:, None])
        direction, new_log_scale = direction[:, 0], new_log_scale[:, 0]
        step = torch.exp(new_log_scale[group, 0])[:, None] * direction
        update = torch.einsum("nij,nj->ni", iteration["frames"], step).masked_fill(pinned[:, None], 0.0)
        expected = iteration["update"].masked_fill(pinned[:, None], 0.0)
        assert float((update - expected).abs().max() / expected.abs().max()) < 1.0e-4
        assert float((new_log_scale - iteration["new_log_scale"][:, 0, :1]).abs().max()) < 1.0e-4


def test_matches_the_network_in_float64(checkpoint, parity):
    topology = parity_topology(parity)
    network = NedoNetwork(checkpoint, topology, 1)
    for iteration in parity["iterations"]:
        features, log_scale = parity_inputs(parity, iteration, include_history=checkpoint.settings["input_size"] == 22)
        direction, new_log_scale = run_quadrants(network, features[:, None], log_scale[:, None])
        expected = torch_forward(checkpoint, topology, features, log_scale)
        assert output_error(direction[:, 0], new_log_scale[:, 0], *expected, log_scale) < 1.0e-5


@pytest.mark.parametrize("scene", RECORDED_SCENES)
def test_matches_the_recorded_network_calls_of_the_pr(checkpoint, scene):
    """Second parity check: every network call of the PR's CPU float32 run (eager IEEE float32) within the PR's
    float32 tolerance, 1e-4 of its output.
    """
    topology, calls = recorded_calls(scene, "cpu-fp32-run0")
    network = NedoNetwork(checkpoint, topology, 1)
    assert calls
    for name, features, log_scale, expected_direction, expected_log_scale in calls:
        direction, new_log_scale = run_quadrants(
            network, features[:, None].contiguous(), log_scale[:, None].contiguous()
        )
        error = output_error(direction[:, 0], new_log_scale[:, 0], expected_direction, expected_log_scale, log_scale)
        assert error < 1.0e-4, f"{scene} {name}: {error:.3g}"


def test_reruns_give_the_same_bits(checkpoint, parity):
    topology = parity_topology(parity)
    features, log_scale = batch_inputs(*parity_inputs(parity, parity["iterations"][1]), envs=2)
    first = run_quadrants(NedoNetwork(checkpoint, topology, 2), features, log_scale)
    network = NedoNetwork(checkpoint, topology, 2)
    for _ in range(3):
        again = run_quadrants(network, features, log_scale)
        assert all(torch.equal(a, b) for a, b in zip(first, again))


def test_an_environment_alone_gives_its_bits_in_a_batch(checkpoint, parity):
    topology = parity_topology(parity)
    features, log_scale = batch_inputs(*parity_inputs(parity, parity["iterations"][2]), envs=4)
    batch = run_quadrants(NedoNetwork(checkpoint, topology, 4), features, log_scale)
    alone = NedoNetwork(checkpoint, topology, 1)
    for b in range(4):
        single = run_quadrants(alone, features[:, b : b + 1].contiguous(), log_scale[:, b : b + 1].contiguous())
        assert torch.equal(single[0][:, 0], batch[0][:, b])
        assert torch.equal(single[1][:, 0], batch[1][:, b])


def test_pool_chunks_stay_inside_one_group():
    group = np.array([1, 0, 1, 1, 0, 2, 1, 1])
    topology = NetworkTopology(np.arange(8), np.arange(9), group)
    start, count, group_ptr = topology.chunks(2)
    assert topology.pool_nodes.tolist() == [1, 4, 0, 2, 3, 6, 7, 5]
    assert start.tolist() == [0, 2, 4, 6, 7]
    assert count.tolist() == [2, 2, 2, 1, 1]
    assert group_ptr.tolist() == [0, 1, 4, 5]
    assert np.array_equal(topology.inv_group_size, np.float32([0.5, 0.2, 1.0]))


def test_topology_refuses_a_csr_that_does_not_fit_the_groups():
    with pytest.raises(ValueError, match="row_ptr has 3 entries from"):
        NetworkTopology(np.arange(3), np.array([0, 1, 3]), np.zeros(3, dtype=np.int64))
    with pytest.raises(ValueError, match=r"group ids must be 0..G-1 with every id used; got ids \[0, 2\]"):
        NetworkTopology(np.arange(2), np.arange(3), np.array([0, 2]))


# ----------------------------------------------------------------------------------------------------------------
# NeDO rigid
# ----------------------------------------------------------------------------------------------------------------

#: The bodies of PR 8's ``example_nedo_grasp.py``: a palm on a world joint and two fingers jointed to it; one group.
GRASP_PAIRS, GRASP_BODIES = np.array([[0, 1], [0, 2]]), 3


def grasp_topology() -> NetworkTopology:
    return NetworkTopology.from_pairs(GRASP_PAIRS, GRASP_BODIES, np.zeros(GRASP_BODIES, dtype=np.int64))


def rigid_parity_case(parity: dict) -> tuple[NetworkTopology, torch.Tensor, torch.Tensor]:
    """``(topology, features (7, 42), log_scale (2, 2))`` of the rigid parity file: the joint pairs, one group per
    world, as the PR's ``test_rigid_network_parity`` builds its ``Graph``. The two worlds share one graph here, as in
    the PR's test; in the port each world is an environment.
    """
    topology = NetworkTopology.from_pairs(parity["pairs"].numpy(), len(parity["world"]), parity["world"].numpy())
    return topology, parity["features"].float(), parity["log_scale"].float()


def rigid_inputs(topology: NetworkTopology, envs: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Random rigid inputs: soft-clipped features (N, B, 42) and log scales around 1e-4 (G, B, 2)."""
    generator = torch.Generator().manual_seed(seed)
    features = 10.0 * torch.tanh(3.0 * torch.randn((topology.node_count, envs, 42), generator=generator))
    log_scale = np.log(1.0e-4) + 3.0 * torch.randn((topology.group_count, envs, 2), generator=generator)
    return features, log_scale.float()


def test_rigid_matches_the_training_recording(rigid_checkpoint, rigid_parity):
    """S3.1 acceptance (a): direction and new log scale within 1e-4 of the recorded ones, as the PR's
    ``test_rigid_network_parity`` checks its own network.
    """
    topology, features, log_scale = rigid_parity_case(rigid_parity)
    network = NedoNetwork(rigid_checkpoint, topology, 1)
    assert network.sizes.log_reciprocal
    direction, new_log_scale = run_quadrants(network, features[:, None], log_scale[:, None])
    assert float((direction[:, 0] - rigid_parity["direction"]).abs().max()) < 1.0e-4
    assert float((new_log_scale[:, 0] - rigid_parity["new_log_scale"]).abs().max()) < 1.0e-4


def test_rigid_matches_the_network_in_float64(rigid_checkpoint, rigid_parity):
    topology, features, log_scale = rigid_parity_case(rigid_parity)
    network = NedoNetwork(rigid_checkpoint, topology, 1)
    cases = [(features, log_scale)]
    cases += [(f[:, 0], s[:, 0]) for f, s in (rigid_inputs(topology, 1, seed) for seed in range(3))]
    for case_features, case_log_scale in cases:
        direction, new_log_scale = run_quadrants(network, case_features[:, None], case_log_scale[:, None])
        expected = torch_forward(rigid_checkpoint, topology, case_features, case_log_scale)
        assert output_error(direction[:, 0], new_log_scale[:, 0], *expected, case_log_scale) < 1.0e-5


def test_rigid_original_response_matches_the_network_in_float64(rigid_checkpoint, rigid_parity):
    """The PR's rigid optimizer takes either response; the same weights with ``"original"`` exercise the other one."""
    settings = {**rigid_checkpoint.settings, "scale_response": "original"}
    original = NedoCheckpoint(**{**vars(rigid_checkpoint), "settings": settings})
    topology, features, log_scale = rigid_parity_case(rigid_parity)
    network = NedoNetwork(original, topology, 1)
    assert not network.sizes.log_reciprocal
    direction, new_log_scale = run_quadrants(network, features[:, None], log_scale[:, None])
    expected = torch_forward(original, topology, features, log_scale)
    assert output_error(direction[:, 0], new_log_scale[:, 0], *expected, log_scale) < 1.0e-5


def test_rigid_reruns_give_the_same_bits(rigid_checkpoint):
    """S3.1 acceptance (b) on the CPU: three reruns give the bits of a first network's call."""
    topology = grasp_topology()
    features, log_scale = rigid_inputs(topology, 4, seed=5)
    first = run_quadrants(NedoNetwork(rigid_checkpoint, topology, 4), features, log_scale)
    network = NedoNetwork(rigid_checkpoint, topology, 4)
    for _ in range(3):
        again = run_quadrants(network, features, log_scale)
        assert all(torch.equal(a, b) for a, b in zip(first, again))


def test_rigid_environment_alone_gives_its_bits_in_a_batch(rigid_checkpoint, rigid_parity):
    """S3.1 acceptance (b) on the CPU: environment ``b`` alone equals environment ``b`` in a batch of 4."""
    for topology in (grasp_topology(), rigid_parity_case(rigid_parity)[0]):
        features, log_scale = rigid_inputs(topology, 4, seed=6)
        batch = run_quadrants(NedoNetwork(rigid_checkpoint, topology, 4), features, log_scale)
        alone = NedoNetwork(rigid_checkpoint, topology, 1)
        for b in range(4):
            single = run_quadrants(alone, features[:, b : b + 1].contiguous(), log_scale[:, b : b + 1].contiguous())
            assert torch.equal(single[0][:, 0], batch[0][:, b])
            assert torch.equal(single[1][:, 0], batch[1][:, b])


#: The rigid examples of PR 8 recorded by task S3.0 (``recordings/<scene>``).
RIGID_SCENES = ("box_stack", "rigid_chain", "chain_on_ground", "box_on_soft", "cloth_on_boxes", "grasp")


def rigid_recorded_calls(scene: str):
    """``(topology, calls)`` of a PR 8 rigid recording: the bodies' graph, built with ``from_pairs`` from the model's
    joints and checked against the recorded CSR, and a list of ``(name, features (N, 42), log_scale (G, 2), direction
    (N, 6), new_log_scale (G, 2))``, one per recorded network call; ``log_scale`` is the network's input, after the
    carry clamp. Skips when the files are missing.
    """
    model_path, run_path = RECORDINGS / scene / "model.pt", RECORDINGS / scene / "cpu-fp32-run0.pt"
    if not (model_path.is_file() and run_path.is_file()):
        pytest.skip(f"needs the PR 8 recordings of task S3.0 at {model_path} and {run_path}")
    model = torch.load(model_path, map_location="cpu", weights_only=True)
    record = torch.load(run_path, map_location="cpu", weights_only=True)
    parent, child = model["model/joint_parent"].numpy(), model["model/joint_child"].numpy()
    keep = (
        (parent >= 0) & (child >= 0) & model["model/joint_enabled"].numpy() & (model["model/joint_type"].numpy() != 4)
    )
    group = model["rnedo/graph_group"].numpy()
    topology = NetworkTopology.from_pairs(np.stack((parent[keep], child[keep]), 1), len(group), group)
    assert np.array_equal(topology.source, model["rnedo/graph_source"].numpy())
    assert np.array_equal(topology.row_ptr, model["rnedo/graph_row_ptr"].numpy())
    assert np.array_equal(topology.inv_degree, model["rnedo/graph_inv_degree"][:, 0].numpy())
    assert np.array_equal(topology.inv_group_size, model["rnedo/graph_inv_group_size"][:, 0].numpy())
    calls = []
    for key in sorted(k for k in record if k.endswith("/ropt/features")):
        prefix = key[: -len("features")]
        names = ("features", "log_scale", "network_direction", "network_new_log_scale")
        calls.append((prefix, *(record[prefix + name] for name in names)))
    return topology, calls


@pytest.mark.parametrize("scene", RIGID_SCENES)
def test_rigid_matches_the_recorded_network_calls_of_the_pr(rigid_checkpoint, scene):
    """Every rigid network call of the PR's CPU float32 run within the PR's float32 tolerance, 1e-4 of its output; the
    graph of ``from_pairs`` equals the recorded one (free joints and joints to the world add no edge).
    """
    topology, calls = rigid_recorded_calls(scene)
    network = NedoNetwork(rigid_checkpoint, topology, 1)
    assert calls
    for name, features, log_scale, expected_direction, expected_log_scale in calls:
        direction, new_log_scale = run_quadrants(
            network, features[:, None].contiguous(), log_scale[:, None].contiguous()
        )
        error = output_error(direction[:, 0], new_log_scale[:, 0], expected_direction, expected_log_scale, log_scale)
        assert error < 1.0e-4, f"{scene} {name}: {error:.3g}"


def test_topology_from_pairs_is_the_graph_of_the_pr():
    """``from_pairs`` builds the PR's ``Graph``: both directions and a self loop, CSR by target, stable order."""
    topology = NetworkTopology.from_pairs(np.array([[0, 1], [1, 2], [0, 2]]), 4, np.array([0, 0, 0, 1]))
    assert topology.row_ptr.tolist() == [0, 3, 6, 9, 10]
    assert topology.source.tolist() == [1, 2, 0, 0, 2, 1, 1, 0, 2, 3]
    assert np.array_equal(topology.inv_degree, np.float32([1 / 3, 1 / 3, 1 / 3, 1.0]))
    with pytest.raises(ValueError, match=r"a pair names node -1 or 2, outside 0..3"):
        NetworkTopology.from_pairs(np.array([[-1, 0], [1, 2]]), 4, np.zeros(4, dtype=np.int64))


def test_network_stays_float32_under_genesis_double_precision(checkpoint):
    """Under ``gs.init(precision='64')``, ``NedoNetwork`` must keep float32 literals and match ``precision='32'``
    outputs bit for bit.
    """
    import genesis as gs

    import eden as en

    topology = NetworkTopology.from_pairs(np.array([[0, 1], [1, 2]]), 3, np.zeros(3, dtype=np.int64))
    gen = torch.Generator().manual_seed(3)
    features = 5.0 * torch.tanh(torch.randn((3, 2, 9), generator=gen))
    log_scale = (np.log(1.0e-4) + torch.randn((1, 2, 1), generator=gen)).float()

    gs.destroy()
    gs.init(backend=gs.cpu, precision="32", seed=0, debug=True, logging_level="warning", theme="raw")
    try:
        dir32, scale32 = run_quadrants(NedoNetwork(checkpoint, topology, 2), features, log_scale)
        gs.destroy()
        gs.init(backend=gs.cpu, precision="64", seed=0, debug=True, logging_level="warning", theme="raw")
        dir64, scale64 = run_quadrants(NedoNetwork(checkpoint, topology, 2), features, log_scale)
    finally:
        gs.destroy()
        en.init(debug=True)
    assert torch.equal(dir32, dir64)
    assert torch.equal(scale32, scale64)


def test_single_rigid_body_matches_float64(rigid_checkpoint):
    from eden.engine.solvers.nedo.network.single_body import SingleBodyNetwork

    topology = NetworkTopology.from_pairs(np.empty((0, 2), dtype=int), 1, np.zeros(1, dtype=int))
    network = SingleBodyNetwork(rigid_checkpoint, "cpu")
    for seed in range(5):
        features, scale = rigid_inputs(topology, 1, seed)
        direction = torch.empty(1, 1, 6)
        new_scale = torch.empty_like(scale)
        network.forward(features, scale, direction, new_scale)
        expected = torch_forward(rigid_checkpoint, topology, features[:, 0], scale[:, 0])
        assert output_error(direction[:, 0], new_scale[:, 0], *expected, scale[:, 0]) < 1.0e-5
