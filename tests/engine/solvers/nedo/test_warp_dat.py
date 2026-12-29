"""Checks for the optional Eden garment CUDA backend."""

from types import SimpleNamespace

import eden  # isort: skip
import genesis as gs
import pytest
import torch


@pytest.fixture
def runtime(request):
    gs.destroy()
    backend = request.param
    gs.init(backend=backend, precision="32", seed=0, logging_level="warning", theme="raw")
    yield
    gs.destroy()
    eden.init(debug=True)


@pytest.mark.parametrize("runtime", [gs.cpu], indirect=True)
def test_overflow_latches_across_steps(runtime):
    from eden.engine.solvers.nedo.garment.contact import begin
    from eden.engine.solvers.nedo.garment.kernels import snapshot

    status = torch.zeros(8, dtype=torch.int32)
    x = torch.ones((2, 3), dtype=torch.float32)
    reference = torch.zeros_like(x)
    histogram = torch.ones(40, dtype=torch.int32)
    cursors = torch.zeros(32, dtype=torch.int32)
    ends = torch.zeros_like(cursors)
    for counts, expected in (
        ([16, 16, 8, 6], [8, 6, 0]),
        ([16, 16, 9, 6], [0, 0, 1]),
        ([16, 17, 8, 6], [0, 0, 1]),
        ([17, 16, 8, 6], [0, 0, 1]),
        ([16, 16, 8, 7], [0, 0, 1]),
        ([1, 2, 1, 2], [1, 2, 1]),
    ):
        histogram[2:6] = torch.tensor(counts)
        begin(1, status, 5)
        snapshot(2, x, reference, 16, 8, 8, 9, 6, status, histogram, cursors, ends)
        assert ends.tolist() == list(range(1, 17)) * 2
        assert cursors.tolist() == list(range(16)) * 2
        assert (reference == x).all()
        assert status[4:7].tolist() == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DAT uses CUDA warp-ballot compaction")
@pytest.mark.parametrize("runtime", [gs.cuda], indirect=True)
def test_garment_dat_projection(runtime):
    from eden.engine.solvers.nedo.garment.config import Material, PhysicsConfig
    from eden.engine.solvers.nedo.garment.contact import DATWorkspace, GarmentDAT
    from eden.engine.solvers.nedo.garment.state import ContactPairs, ContactSnapshot

    def ids(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    x = torch.tensor(
        [[-1, -1, 0], [1, -1, 0], [0, 1, 0], [0, 0, 0.001], [0, -2, 0.001], [0, 2, 0.001]],
        device="cuda",
        dtype=torch.float32,
    )
    model = SimpleNamespace(rest=x, faces=ids([[0, 1, 2]]), edges=ids([[0, 1], [4, 5]]))
    pairs = ContactPairs(ids([3] * 257), ids([0] * 257), ids([0] * 257), ids([1] * 257), ids([257] * 32), 0.02)
    snapshot = ContactSnapshot(x.clone(), pairs)
    fused = GarmentDAT(DATWorkspace(model), pairs)
    # Alternate gradient and projection passes on the same box storage. The last
    # three vertices and the second edge are body primitives in joint mode.
    cloth = SimpleNamespace(
        rest=x[:3],
        faces=model.faces,
        edges=model.edges[:1],
        config=PhysicsConfig(body_contact_stiffness=2000.0),
        material=Material(),
    )
    proposed = x.clone()
    proposed[3:, 2] = -0.003
    for counts in ([257, 257], [1, 0], [0, 33], [0, 0]):
        sizes = ids(counts)
        if bool(counts[0]) != bool(counts[1]):
            for joint in (False, True):
                grad = torch.zeros_like(x)
                drift = ids([0] * 11)
                fused.add_gradients(snapshot, x, x, grad, sizes, drift, cloth, 1e-5, joint=joint)
                # At half the contact radius, each pair contributes k * 0.0005.
                load = sum(counts) * (1.0 if joint else 0.5)
                torch.testing.assert_close(grad[3:, 2].sum().abs(), x.new_tensor(load), atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(grad.sum(0), x.new_zeros(3), atol=1e-5, rtol=0)
        actual = fused.project(snapshot, proposed, x, pair_counts=sizes)
        reference = proposed.clone()
        if counts[0]:
            reference[3, 2] = 0.00019335
        if counts[1]:
            reference[4:, 2] = 0.00019335
        torch.testing.assert_close(actual.positions, reference, atol=1e-7, rtol=0)
        assert actual.needs_refresh.item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Scatter requires CUDA block synchronization")
@pytest.mark.parametrize("runtime", [gs.cuda], indirect=True)
def test_bucket_scatter_preserves_pairs(runtime):
    from eden.engine.solvers.nedo.garment.compat import launch_qd
    from eden.engine.solvers.nedo.garment.kernels import scatter

    # Two full blocks and a tail, with interleaved distance buckets.
    n = 531
    src = torch.arange(n, dtype=torch.int32, device="cuda")
    bucket = src % 16
    dst = ((bucket << 28) | (src + 1)).int()
    starts = torch.bincount(bucket, minlength=16).cumsum(0).int()
    cursor = starts.roll(1).repeat(2)
    cursor[0] = cursor[16] = 0
    status = torch.zeros(8, dtype=torch.int32, device="cuda")
    status[4:6] = n
    outputs = [torch.full_like(src, -1) for _ in range(4)]
    launch_qd(scatter, 512, [status, cursor, src, dst, src, dst, *outputs])
    torch.testing.assert_close(cursor, starts.repeat(2))
    for i in (0, 2):
        ids = outputs[i]
        torch.testing.assert_close(ids.sort().values, src)
        torch.testing.assert_close(ids % 16, bucket.sort().values)
        torch.testing.assert_close(outputs[i + 1], ids + 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="External capture requires CUDA")
@pytest.mark.parametrize("runtime", [gs.cuda], indirect=True)
def test_graph_replay_preserves_bound_arguments(runtime):
    from eden.engine.solvers.nedo.garment.compat import capture_bindings, launch_qd
    from eden.engine.solvers.nedo.garment.kernels import spring

    x = torch.ones(4, 3, device="cuda")
    target = torch.zeros_like(x)
    first, second = torch.empty_like(x), torch.empty_like(x)

    def compute():
        for out, k in ((first, 2.0), (second, 3.0)):
            launch_qd(spring, len(x), [x, target, out, 0, k])

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        compute()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with capture_bindings() as bindings, torch.cuda.graph(graph, stream=stream):
        compute()
    # Each launch must retain its own scalar and output after capture ends.
    # Only tensor contents should change when the graph is replayed.
    for value in (5.0, -1.0):
        x.fill_(value)
        graph.replay()
        torch.testing.assert_close(first, 2.0 * x)
        torch.testing.assert_close(second, 3.0 * x)
    del graph, bindings


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Shared garment gradients require CUDA.")
@pytest.mark.parametrize("runtime", [gs.cuda], indirect=True)
def test_shared_garment_gradients(runtime):
    """Many rows target each vertex. Every contribution is exactly representable in FP32."""
    from eden.engine.solvers.nedo.garment.kernels import elastic, stitch

    n = 4096
    x = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device="cuda")
    faces = torch.tensor([[0, 1, 2]], dtype=torch.int32, device="cuda").repeat(n, 1)
    dm = torch.eye(2, device="cuda").repeat(n, 1, 1)
    area = torch.ones(n, device="cuda")
    hinges = faces.new_empty((0, 4))
    grad = torch.zeros_like(x)
    # F = diag(2, 1), mu = bulk = 1, so the determinant term vanishes.
    elastic(n, x, faces, dm, area, hinges, area[:0], 1.0, 1.0, 0.0, grad)
    torch.testing.assert_close(grad, n * x.new_tensor([[-2, -1, 0], [2, 0, 0], [0, 1, 0]]), rtol=0, atol=0)

    grad.zero_()
    stitch(n, x, faces.long(), area * 0.5, 2.0, faces.new_empty(0, dtype=torch.long), x[:0], 0.0, area[:0], grad)
    torch.testing.assert_close(grad, n * x.new_tensor([[-2, -1, 0], [1, 0.5, 0], [1, 0.5, 0]]), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The counting grid uses CUDA warp intrinsics.")
@pytest.mark.parametrize("runtime", [gs.cuda], indirect=True)
def test_broad_phase_grid_specializations(runtime):
    """Padding with distant triangles switches grid size without changing the first two triangles' contacts."""
    pytest.importorskip("cuda.bindings")
    from eden.engine.solvers.nedo.garment.counting import CountingEngine
    from eden.engine.solvers.nedo.garment.topology import contact_filter_keys, mesh_topology

    def contacts(n):
        xyz = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device="cuda").repeat(n, 1, 1)
        xyz[1, :, 2] = 0.001
        xyz[2:, :, 0] += torch.arange(2, n, device="cuda")[:, None] * 3
        x = xyz.view(-1, 3)
        faces = torch.arange(3 * n, device="cuda").view(-1, 3)
        edges, _ = mesh_topology(faces)
        filters = contact_filter_keys(faces, edges, len(x), 1)
        engine = CountingEngine(x, faces, edges, *filters, 0.01, 1e-5, (1024, 1024))
        engine.run(x)
        nv, _, ne, _ = engine.initial_counts()
        assert 0 < nv <= 1024 and 0 < ne <= 1024
        v, f, a, b = engine.pairs(nv, ne).tensors()
        return sorted(zip(v.tolist(), f.tolist(), strict=True)), sorted(zip(a.tolist(), b.tolist(), strict=True))

    small = contacts(2)
    assert contacts(2800) == small
    assert contacts(2) == small


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Counting grid requires CUDA.")
@pytest.mark.parametrize("runtime", [gs.cuda], indirect=True)
def test_grid_split_tiers_and_filters(runtime):
    """Check the exact pairs for stacked triangles with known closest features."""
    pytest.importorskip("cuda.bindings")
    from eden.engine.solvers.nedo.garment.counting import CountingEngine

    # With 71 faces the VT buffer flushes twice before the final partial flush.
    n, cloth = 71, 36
    xyz = torch.tensor([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [-0.5, 0.5, 0.0]], device="cuda").repeat(n, 1, 1)
    xyz[:, :, 2] = torch.arange(n, device="cuda")[:, None] * (0.006 / n)
    faces = torch.arange(3 * n, device="cuda").view(n, 3)
    edges = torch.stack((faces, faces.roll(-1, 1)), dim=-1).view(-1, 2)
    vt_filter = torch.tensor([1], device="cuda")
    ee_filter = torch.tensor([3, 3 * len(edges)], device="cuda")
    split = (3 * cloth, cloth, 3 * cloth)
    engine = CountingEngine(
        xyz.flatten(0, 1), faces, edges, vt_filter, ee_filter, 0.01, 1e-5, (3 * n * n, 5 * n * n), split
    )
    vt = {(v, f) for v in range(3 * n) for f in range(n) if v // 3 != f and min(v // 3, f) < cloth}
    ee = {(a, b) for a in range(3 * cloth) for b in range(a + 1, 3 * n) if a // 3 != b // 3}
    vt.remove((0, 1))
    ee.remove((0, 3))
    for scale in (1.0, 1.3, 1.0):
        # Move alternating triangles between the fine and overflow grids, then back.
        moved = xyz.clone()
        moved[::2, :, :2] *= scale
        engine.run(moved.flatten(0, 1))
        nv, _, ne, _ = engine.initial_counts()
        expected_vt, expected_ee = vt, ee
        if scale > 1.0:
            # Small corners lie inside the larger triangle. Across sizes, only the
            # larger hypotenuse (edge 1) intersects all three smaller edges.
            expected_vt = {(v, f) for v, f in vt if v // 3 % 2 or f % 2 == 0}
            expected_ee = {(a, b) for a, b in ee if a // 3 % 2 == b // 3 % 2 or (a if a // 3 % 2 == 0 else b) % 3 == 1}
        assert (nv, ne) == (len(expected_vt), len(expected_ee))
        v, f, a, b = engine.pairs(nv, ne).tensors()
        assert set(zip(v.tolist(), f.tolist(), strict=True)) == expected_vt
        assert set(zip(a.tolist(), b.tolist(), strict=True)) == expected_ee


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Narrow-phase compaction requires CUDA.")
@pytest.mark.parametrize("runtime", [gs.cuda], indirect=True)
def test_narrow_cutoff_and_degenerate_features(runtime):
    from eden.engine.solvers.nedo.collision.self_contact import without_fast_math
    from eden.engine.solvers.nedo.garment.compat import launch_qd
    from eden.engine.solvers.nedo.garment.grid import narrow

    # A collapsed triangle spans [0, 1]. Include the interior point but exclude
    # a point exactly at the radius. Repeating the candidates crosses a warp boundary.
    x = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.0625, 0.0], [0.5, 0.125, 0.0]], device="cuda"
    )
    meta = torch.tensor([[0, 1, 2, 7]], device="cuda", dtype=torch.int32)
    rows = torch.tensor([3, 4] * 17, device="cuda", dtype=torch.int32)
    targets = torch.zeros_like(rows)
    stats = torch.zeros(40, device="cuda", dtype=torch.int32)
    stats[2] = len(rows)
    src, dst = torch.empty_like(rows), torch.empty_like(rows)
    with without_fast_math():
        launch_qd(narrow, 256, [0, x, meta, rows, targets, stats, src, dst, 0.125, 1e-5])
    assert stats[4].item() == 17
    assert (src[:17] == 3).all() and (dst[:17] & 0x0FFFFFFF == 7).all()
    assert stats[8 + 8].item() == 17

    # A short edge is treated as its first endpoint for inclusion, but its
    # true separation sets the bucket used for conservative pruning.
    x = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.002, 0.0], [-1.0, 0.002, 0.0], [1.0, 0.002, 0.0]], device="cuda")
    meta = torch.tensor([[0, 1, 0, 9], [2, 3, 2, 3]], device="cuda", dtype=torch.int32)
    stats.zero_()
    stats[3] = 1
    rows[0], targets[0] = 0, 1
    with without_fast_math():
        launch_qd(narrow, 256, [1, x, meta, rows, targets, stats, src, dst, 0.004, 1e-5])
    assert (stats[5].item(), src[0].item(), dst[0].item(), stats[24].item()) == (1, 3, 9, 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Mesh refit uses CUDA BVH kernels.")
@pytest.mark.parametrize("runtime", [gs.cuda], indirect=True)
@pytest.mark.parametrize("components", [1, 2])
def test_garment_contact_planes_after_refit(runtime, components):
    """The cached solver and uncached diagnostics should see the same moving planes."""
    from eden.engine.solvers.nedo.garment.body import GarmentBodyQuery

    faces = torch.arange(components * 3, device="cuda").reshape(-1, 3)
    query = GarmentBodyQuery(faces)
    vertices = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device="cuda").repeat(components, 1)
    vertices[3:, 2] = 1.0
    x = vertices.new_tensor([[0.25, 0.25, 0.5], [0.125, 0.25, 0.25]])
    hints = torch.full((len(x), components), -1, dtype=torch.int32, device=x.device)
    cached = query.allocate_planes(len(x), x.device)
    diagnostic = query.allocate_planes(len(x), x.device)
    shift = vertices.new_tensor([0.0, 0.0, 0.0625])
    for _ in range(2):
        moved = vertices + shift
        query.query_into(x, moved, vertices, cached, prev_faces=hints)
        query.query_into(x, moved, vertices, diagnostic, refit=False)
        expected = x[:, None].expand(-1, components, -1).clone()
        expected[:, :, 2] = moved[::3, 2]
        for planes in (diagnostic, cached):
            torch.testing.assert_close(planes.collision_points, expected)
            torch.testing.assert_close(planes.collision_displacement, shift.expand_as(expected))
            # The diagonal ray misses the upper open triangle even from its back side.
            torch.testing.assert_close(planes.collision_normals, vertices.new_tensor([0, 0, 1]).expand_as(expected))
        vertices = moved


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Mesh refit uses CUDA BVH kernels.")
@pytest.mark.parametrize("runtime", [gs.cuda], indirect=True)
def test_open_body_rim(runtime):
    from eden.engine.solvers.nedo.garment.body import GarmentBodyQuery

    # Below a face and its shared diagonal, then beyond an exposed edge and a corner.
    vertices = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=torch.float32, device="cuda")
    query = GarmentBodyQuery(torch.tensor([[0, 1, 2], [1, 3, 2]], device="cuda"))
    x = vertices.new_tensor([[0.2, 0.2, -0.001], [0.5, 0.5, -0.001], [1.03, 0.5, -0.001], [1.03, 1.03, -0.001]])
    planes = query.allocate_planes(len(x), x.device)
    query.query_into(x, vertices, vertices, planes, cull_radius=0.05)
    gap = ((x[:, None] - planes.collision_points) * planes.collision_normals).sum(-1)
    assert (gap[:2] < 0).all() and (gap[2:] > 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Mesh refit uses CUDA BVH kernels.")
@pytest.mark.parametrize("runtime", [gs.cuda], indirect=True)
def test_body_parity_shared_edge(runtime):
    """Diagonal rays exit the box through a vertex or a shared face diagonal."""
    import trimesh

    from eden.engine.solvers.nedo.garment.body import GarmentBodyQuery

    box = trimesh.creation.box(extents=(2, 2, 2))
    vertices = torch.tensor(box.vertices, dtype=torch.float32, device="cuda")
    faces = torch.tensor(box.faces, device="cuda")
    query = GarmentBodyQuery(faces)
    x = vertices.new_tensor([[0, 0, 0], [0.5, -0.5, -0.5], [0.75, -0.25, -0.25], [-2, 0, 0]])
    planes = query.allocate_planes(len(x), x.device)
    query.query_into(x, vertices, vertices, planes)
    gap = ((x[:, None] - planes.collision_points) * planes.collision_normals).sum(-1)
    torch.testing.assert_close(gap[:, 0], x.new_tensor([-1, -0.5, -0.25, 1]))


@pytest.mark.parametrize("runtime", [gs.cpu], indirect=True)
def test_grid_filter_setup(runtime):
    from eden.engine.solvers.nedo.garment.kernels import build_bloom, verify_adjacency

    def ids(values):
        return torch.tensor(values, dtype=torch.int32)

    adj = torch.full((5, 8), -1, dtype=torch.int32)
    adj[0, 0] = 2
    for vt, prim, offsets, targets, rows in (
        (True, [[2, 3, 4]], [0, 0, 0, 1, 2, 3], [0, 0, 0], 5),
        (False, [[0, 1], [2, 3]], [0, 1, 2, 3, 4, 4], [0, 0, 1, 1], 2),
    ):
        key = 0 if vt else 1
        for keys, split, expected in (([key], -1, 1), ([key + 1], -1, 0), ([], -1, 0), ([], 0, 1)):
            ok = ids([1])
            verify_adjacency(
                rows,
                vt,
                adj,
                ids(prim),
                ids(offsets),
                ids(targets),
                torch.tensor(keys, dtype=torch.int64),
                ok,
                split,
                split,
            )
            assert ok.item() == expected

    cols = [0, 1, 63, 64, 127, 1234567] * 64
    low = torch.zeros(1, dtype=torch.int64)
    high = torch.zeros_like(low)
    build_bloom(len(cols), ids([0] * len(cols)), ids(cols), low, high)
    mask = (1 << 64) - 1
    assert low.item() & mask == sum(1 << i for i in {c & 63 for c in cols})
    assert high.item() & mask == sum(1 << i for i in {((c * 2654435761) & 0xFFFFFFFF) >> 26 for c in cols})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Conditional replay requires CUDA")
def test_nested_grid_conditions_read_live_flags():
    pytest.importorskip("cuda.bindings")
    from eden.engine.solvers.nedo.garment.cuda import Grid

    remaining = torch.zeros(1, device="cuda", dtype=torch.int32)
    enabled = torch.zeros_like(remaining)
    result = torch.zeros_like(remaining)
    grid = Grid(result.device, 32)

    def iteration():
        grid.conditional(enabled, lambda: result.add_(1))
        remaining.sub_(1)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        grid.conditional(remaining, iteration, loop=True)
    for steps, active in ((0, 1), (3, 0), (4, 1), (1, 1)):
        remaining.fill_(steps)
        enabled.fill_(active)
        result.zero_()
        graph.replay()
        assert remaining.item() == 0
        assert result.item() == steps * active
