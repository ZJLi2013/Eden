"""CPU arithmetic checks for the recorded garment graph."""

import eden  # isort: skip
import genesis as gs
import pytest
import torch

from eden.engine.solvers.nedo.collision.qd_clip import clip
from eden.engine.solvers.nedo.collision.self_contact import without_fast_math
from eden.engine.solvers.nedo.garment.kernels import finish, predict, project, propose


@pytest.fixture(scope="module", autouse=True)
def cpu():
    gs.destroy()
    gs.init(backend=gs.cpu, precision="32", seed=0, logging_level="warning", theme="raw")
    yield
    gs.destroy()
    eden.init(debug=True)


@pytest.mark.parametrize(("point", "side"), [((0.25, 0.25, 0.1), 1.0), ((0.033, 0.001, 0.001), 0.036)])
def test_clip_crossing_vertex_keeps_stationary_face(point, side):
    # The second projection is close to an edge. Computing the closest point
    # via Voronoi regions tilts the normal enough to change the clip fraction.
    x = torch.tensor([point, [0.0, 0.0, 0.0], [side, 0.0, 0.0], [0.0, side, 0.0]])
    d = torch.zeros_like(x)
    d[0, 2] = -2.0 * point[2]
    face = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    edge = torch.tensor([[1, 2]], dtype=torch.int32)
    ids = torch.zeros(1, dtype=torch.int32)
    stats = torch.zeros(12, dtype=torch.int32)
    stats[9] = 1
    fractions = torch.ones(4)
    result = fractions.view(torch.int32)
    with without_fast_math():
        clip(32, x, d, face, edge, ids, ids, ids, ids, stats, ids, ids, 32, 1.0, result)
    # A stationary face gets 5% of the gap, plus the 1 µm separation band.
    assert fractions[0].item() == pytest.approx((0.95 * point[2] - 1e-6) / (2 * point[2]), abs=1e-6)
    torch.testing.assert_close(fractions[1:], torch.ones(3))


@pytest.mark.parametrize("vt_count", [0, 1])
def test_clips_crossing_edges_after_partial_vertex_warp(vt_count):
    x = torch.tensor([[-1.0, 0.0, 0.1], [1.0, 0.0, 0.1], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    d = torch.zeros_like(x)
    d[:2, 2] = -0.2
    faces = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    edges = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    ids = torch.zeros(1, dtype=torch.int32)
    stats = torch.zeros(12, dtype=torch.int32)
    stats[9], stats[10] = vt_count, 1
    fractions = torch.ones(5)
    fractions[0] = 0.25
    clip(32, x, d, faces, edges, ids + 4, ids, ids, ids + 1, stats, ids, ids, 32, 1.0, fractions.view(torch.int32))
    assert fractions[0] == 0.25
    assert 0.45 < fractions[1] < 0.5
    torch.testing.assert_close(fractions[2:], torch.ones(3))


def test_projection_caps_motion_and_requests_refresh():
    x = torch.zeros(3, 3)
    x[:, 0] = torch.tensor([0.0, 0.25, -0.25])
    out = torch.empty_like(x)
    delta = torch.zeros_like(x)
    delta[:, 0] = torch.tensor([0.1, 1.0, 1.0])
    refresh = torch.zeros(1, dtype=torch.int32)
    stats = torch.full((12,), 99, dtype=torch.int32)
    project(3, torch.zeros_like(x), x, delta, torch.tensor([0.5, 1.0, 1.0]), 0.5, out, 0.49999, -1, refresh, stats)
    torch.testing.assert_close(out[:, 0], torch.tensor([0.05, 0.5, 0.5]))
    assert refresh.item() == 1
    assert stats.tolist() == [0] * 3 + [0x7F800000] * 3 + [-0x7F800001] * 3 + [0] * 3


def test_finish_only_updates_cloth_velocity():
    x = torch.arange(9, dtype=torch.float32).reshape(3, 3)
    old = torch.zeros_like(x)
    velocity = torch.ones(2, 3)
    previous = torch.zeros_like(velocity)
    status = torch.tensor([4, 0], dtype=torch.int32)
    flag = torch.ones(1, dtype=torch.int32)
    finish(3, x, old, velocity, previous, status, flag, 0.25, 5)
    assert old.count_nonzero() == 0
    status[0] = 5
    finish(3, x, old, velocity, previous, status, flag, 0.25, 5)
    torch.testing.assert_close(old, x)
    torch.testing.assert_close(previous, torch.ones_like(velocity))
    torch.testing.assert_close(velocity, x[:2] * 4.0)


@pytest.mark.parametrize("stretch", [0.0, 2.0])
def test_predictor_relaxes_only_initial_guess(stretch):
    rest = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]])
    x = torch.tensor([[0.0, 0, 0], [3.0, 0, 0], [4.0, 0, 0]])
    mass = torch.tensor([1.0, 3.0, 1.0])
    neighbors = torch.tensor([1, 0, 0, 2, 1, 1, 2])
    offsets = torch.tensor([0, 2, 5, 7])
    v = torch.ones_like(x)
    inertial = torch.empty_like(x)
    target = torch.empty_like(x)
    predict(3, x, v, v, 0.5, 0.5, 0.25, 2, inertial, target, neighbors, offsets, rest, mass, stretch)
    torch.testing.assert_close(inertial, x + 0.5)
    expected = x + 0.5
    expected[:, 1] -= 0.25
    if stretch:
        expected[0, 0] += 0.75
        expected[1, 0] -= 0.25
    torch.testing.assert_close(target, expected)


def test_final_proposal_relaxes_stretched_edges_before_projection():
    rest = torch.tensor([[0.0, 0, 0], [1.0, 0, 0]])
    x = 4 * rest
    update = torch.tensor([[0.0, 0, 0], [1.0, 1, 0]])
    out = torch.empty_like(x)
    status = torch.tensor([0, 0, 2], dtype=torch.int32)
    points = torch.zeros((2, 1, 3))
    normals = torch.zeros_like(points)
    normals[:, :, 2] = 1.0
    args = (
        2,
        x,
        x,
        update,
        out,
        torch.tensor([1, 0]),
        torch.arange(3),
        rest,
        torch.tensor([1.0, 3.0]),
        status,
        points,
        normals,
        0.125,
    )
    propose(*args)
    torch.testing.assert_close(out, x + update)
    status[0] = 1
    propose(*args)
    # Remove the unit separation and recover 1/8 of the two units of excess length.
    torch.testing.assert_close(out, torch.tensor([[0.9375, 0, 0], [4.6875, 1, 0]]))
    update.neg_()
    propose(*args)
    torch.testing.assert_close(out, x + update)
    x.copy_(rest)
    update.neg_()
    propose(*args)
    torch.testing.assert_close(out, x + update)
    update[0, 2] = -0.001
    propose(*args)
    assert out[0, 2] == 0.0
