"""Tests of the CUDA graph of the Triton network's launches (``network.cuda_graph.NedoTorchGraph``): replays give the eager
bits on every new input written in place, between quadrants kernels on the same stream as the stepper runs them, with
no host sync; a capture leaves the outputs as it found them; a dropped graph is captured again; another stream is
refused; the rigid network replays as the deformable one does.
"""

import genesis as gs
import numpy as np
import pytest
import quadrants as qd
import torch
from genesis.utils.misc import qd_to_torch

import eden as en
from eden.engine.solvers.nedo.network.cuda_graph import NedoTorchGraph
from tests.engine.solvers.nedo.test_network import checkpoint, grasp_topology, rigid_checkpoint, rigid_inputs  # noqa: F401 -- fixtures
from tests.engine.solvers.nedo.test_network_triton import grid_topology
from tests.engine.solvers.nedo.test_standalone import check_coupled_replay, recorded, weights  # noqa: F401 -- fixtures

if not torch.cuda.is_available():
    pytest.skip("the Triton network runs on CUDA, and torch sees no CUDA device", allow_module_level=True)
network_triton = pytest.importorskip("eden.engine.solvers.nedo.network.triton", reason="needs the triton package")

ENVS = 3


@pytest.fixture(scope="module", autouse=True)
def genesis_on_cuda():
    """Initialize Genesis on CUDA in single precision for this module, so that the quadrants arrays of the ordering
    test live on the GPU, then leave it as the suite's session fixture (``tests/conftest.py``) left it.
    """
    gs.destroy()
    gs.init(backend=gs.cuda, precision="32", seed=0, logging_level="warning", theme="raw")
    yield
    gs.destroy()
    en.init(debug=True)


@pytest.mark.parametrize("interval", [None, 2])
@pytest.mark.parametrize("bins", [False, True])
def test_coupled_triton_replay(recorded, weights, interval, bins):  # noqa: F811
    check_coupled_replay(recorded, weights, interval, "counting", bins=bins, network_backend="triton", precision="fp16")


def _inputs(topology, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    features = 10.0 * torch.tanh(torch.randn((topology.node_count, ENVS, 9), generator=generator))
    log_scale = (np.log(1.0e-4) + torch.randn((topology.group_count, ENVS, 1), generator=generator)).float()
    return features.cuda(), log_scale.cuda()


@pytest.fixture(scope="module")
def case(checkpoint):  # noqa: F811
    """A 48 x 48 grid of two groups over three environments, its TF32 network, and the four fixed tensors."""
    topology = grid_topology(48, 48)
    network = network_triton.NedoTritonNetwork(checkpoint, topology, ENVS, precision="tf32")
    features, log_scale = _inputs(topology, 0)
    direction = torch.empty((topology.node_count, ENVS, 3), dtype=torch.float32, device="cuda")
    new_log_scale = torch.empty_like(log_scale)
    return topology, network, (features, log_scale, direction, new_log_scale)


def _graph(case) -> NedoTorchGraph:
    _, network, tensors = case
    return NedoTorchGraph(lambda: network.forward(*tensors), outputs=tensors[2:])


def _eager(case, features, log_scale) -> tuple[torch.Tensor, torch.Tensor]:
    _, network, _ = case
    direction, new_log_scale = network.forward(features.clone(), log_scale.clone())
    return direction.cpu(), new_log_scale.cpu()


def test_replays_give_the_eager_bits_of_each_input_written_in_place(case):
    topology, _, (features, log_scale, direction, new_log_scale) = case
    graph = _graph(case)
    graph.capture()
    for seed in (1, 2, 3):
        new_features, new_scale = _inputs(topology, seed)
        features.copy_(new_features)
        log_scale.copy_(new_scale)
        graph()
        expected = _eager(case, new_features, new_scale)
        torch.testing.assert_close(direction.cpu(), expected[0], rtol=0, atol=0)
        torch.testing.assert_close(new_log_scale.cpu(), expected[1], rtol=0, atol=0)


def test_a_capture_leaves_the_outputs_as_it_found_them(case):
    _, _, (_, _, direction, new_log_scale) = case
    direction.fill_(7.0)
    new_log_scale.fill_(-3.0)
    _graph(case).capture()
    assert bool((direction == 7.0).all()) and bool((new_log_scale == -3.0).all())


def test_a_dropped_graph_is_captured_again_on_the_next_call(case):
    topology, _, (features, log_scale, direction, _) = case
    graph = _graph(case)
    graph()
    assert graph.captured
    graph.invalidate()
    assert not graph.captured
    new_features, new_scale = _inputs(topology, 4)
    features.copy_(new_features)
    log_scale.copy_(new_scale)
    graph()
    assert graph.captured
    torch.testing.assert_close(direction.cpu(), _eager(case, new_features, new_scale)[0], rtol=0, atol=0)


def test_a_replay_costs_no_host_sync(case, count_cuda_syncs):
    graph = _graph(case)
    graph.capture()
    assert count_cuda_syncs(lambda: [graph() for _ in range(5)]) == 0


@qd.kernel
def _write_features(k: qd.i32, features: qd.types.ndarray(), history: qd.types.ndarray()):
    """Iteration ``k`` of a toy optimizer: features from the last direction, as the stepper's P7 does."""
    for i, b in qd.ndrange(features.shape[0], features.shape[1]):
        for c in qd.static(range(9)):
            features[i, b, c] = qd.sin(qd.cast(k + c, qd.f32) + history[i, b, c % 3])


@qd.kernel
def _read_direction(direction: qd.types.ndarray(), history: qd.types.ndarray()):
    for i, b in qd.ndrange(direction.shape[0], direction.shape[1]):
        for c in qd.static(range(3)):
            history[i, b, c] = history[i, b, c] + direction[i, b, c]


def test_replays_run_in_order_between_quadrants_kernels(case):
    """Quadrants writes the features into an array the graph reads through a zero-copy view, and reads the direction
    the graph writes, ten iterations with no sync between them: the history equals the one of eager calls.
    """
    topology, network, (_, log_scale, _, _) = case
    nodes = topology.node_count

    def run(graphed: bool) -> np.ndarray:
        features = qd.ndarray(qd.f32, shape=(nodes, ENVS, 9))
        direction = qd.ndarray(qd.f32, shape=(nodes, ENVS, 3))
        history = qd.ndarray(qd.f32, shape=(nodes, ENVS, 3))
        history.fill(0.0)
        views = (qd_to_torch(features, copy=False), log_scale, qd_to_torch(direction, copy=False))
        new_log_scale = torch.empty_like(log_scale)
        graph = NedoTorchGraph(lambda: network.forward(*views, new_log_scale), outputs=(views[2], new_log_scale))
        if graphed:
            graph.capture()
        for k in range(10):
            _write_features(k, features, history)
            graph() if graphed else network.forward(*views, new_log_scale)
            _read_direction(direction, history)
        return history.to_numpy()

    np.testing.assert_array_equal(run(graphed=True), run(graphed=False))


def test_refuses_to_capture_on_another_stream(case):
    graph = _graph(case)
    with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError, match="not the default stream"):
        graph.capture()
    assert not graph.captured


def test_rigid_replays_give_the_eager_bits(rigid_checkpoint):  # noqa: F811
    """The rigid network's launches (width 192, the log-reciprocal response) replay as the deformable ones do."""
    topology = grasp_topology()
    network = network_triton.NedoTritonNetwork(rigid_checkpoint, topology, ENVS, precision="tf32")
    features, log_scale = (value.cuda() for value in rigid_inputs(topology, ENVS, seed=0))
    direction = torch.empty((topology.node_count, ENVS, 6), dtype=torch.float32, device="cuda")
    new_log_scale = torch.empty_like(log_scale)
    graph = NedoTorchGraph(
        lambda: network.forward(features, log_scale, direction, new_log_scale), (direction, new_log_scale)
    )
    graph.capture()
    for seed in (1, 2):
        new_features, new_scale = rigid_inputs(topology, ENVS, seed)
        features.copy_(new_features)
        log_scale.copy_(new_scale)
        graph()
        expected = network.forward(new_features.cuda(), new_scale.cuda())
        torch.testing.assert_close(direction, expected[0], rtol=0, atol=0)
        torch.testing.assert_close(new_log_scale, expected[1], rtol=0, atol=0)
