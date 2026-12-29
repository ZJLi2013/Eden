"""Tests of NeDO self-contact (``eden.engine.solvers.nedo.collision.self_contact``).

Oracles:

- Newton's filter definition, written here with plain sets from ``NW/tmc:211-277``;
- float64 geometry and the force laws of spec 2.7 and 2.9 on small scenes built here;
- PR 8's recorded runs (``recordings/<scene>/cpu-fp32-run0.pt`` of the progress folder): the pair lists Newton detected
  and the self-contact force term at every iterate of the detail steps;
- the port itself: reruns, and one environment against the same environment in a batch.

Every launch of the port runs with quadrants' fast_math off (``without_fast_math``), whatever Genesis set, so the
strict tolerances hold in every mode; ``test_results_do_not_depend_on_the_global_fast_math`` checks that.
"""

import json
import os
from collections import defaultdict
from pathlib import Path

import genesis as gs
import numpy as np
import pytest
import quadrants as qd
import torch
from quadrants.lang import impl
from quadrants.lang.kernel import _TENSOR_WRAPPER_TYPES, KernelLaunchContext

from eden.engine.solvers.nedo import morphs
from eden.engine.solvers.nedo.collision import self_contact as self_contact_module
from eden.engine.solvers.nedo.collision import truncation as truncation_module
from eden.engine.solvers.nedo.collision.self_contact import (
    EE_OVERFLOW,
    GRID_MIN_TRIANGLES_PER_LANE,
    VT_OVERFLOW,
    SelfContact,
    SelfContactTopology,
    _array,
    build_self_contact_filters,
    func_closest_point_edge_edge,
    vec3,
    without_fast_math,
)
from eden.engine.solvers.nedo.model import build_model
from eden.engine.solvers.nedo.solver import NedoErrorCode
from tests.engine.solvers.nedo import reference_contact
from tests.engine.solvers.nedo.reference_contact import pair_lists, reset_reference, truncate_incremental

PROGRESS = Path(os.environ.get("NEDO_PROGRESS", "<NEDO_PROGRESS unset>"))
RECORDINGS = Path(os.environ.get("NEDO_RUN_RECORDINGS", PROGRESS / "recordings"))
BUILDER = Path(os.environ.get("NEDO_BUILDER_RECORDINGS", PROGRESS / "recordings" / "builder"))

#: (scene, detail step, iterations) of the recorded runs with self-contact pairs.
RECORDED = (("two_layer", "step030", 20), ("cloth_sphere", "step077", 10))
#: (scene, step, detection) of every recorded detection.
DETECTIONS = [
    (scene, step, detection)
    for scene, detail, _ in RECORDED
    for step in ("step001", detail)
    for detection in ("00_pre_init", "01_post_init")
]


# ----------------------------------------------------------------------------------------------------------------
# Fixtures and helpers
# ----------------------------------------------------------------------------------------------------------------


def _builder(scene: str) -> dict[str, np.ndarray]:
    path = BUILDER / f"{scene}.npz"
    if not path.exists():
        pytest.skip(f"needs the Newton builder recording {path} (tools/export_builder.py of the progress folder)")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def _run(scene: str) -> tuple[dict, dict, dict]:
    folder = RECORDINGS / scene
    paths = [folder / "cpu-fp32-run0.pt", folder / "cpu-fp32-run0.json", folder / "model.pt"]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"needs the PR 8 recordings {missing} (tools/record_pr8.py of the progress folder)")
    run = torch.load(paths[0], weights_only=True)
    model = torch.load(paths[2], weights_only=True)
    return run, json.loads(paths[1].read_text()), model


def _topology(builder: dict, **filters) -> SelfContactTopology:
    return SelfContactTopology.build(builder["particle_q"], builder["tri_indices"], builder["edge_indices"], **filters)


def _positions(*envs: np.ndarray) -> qd.Tensor:
    """An [N, B] array of float32 vectors, environment b holding ``envs[b]``."""
    return _array(vec3, (len(envs[0]), len(envs)), np.stack([np.asarray(e, np.float32) for e in envs], axis=1))


def _pair_set(pairs: np.ndarray) -> set[tuple[int, int]]:
    return set(map(tuple, np.asarray(pairs).tolist()))


def _recorded_contact(model: dict, run_json: dict) -> dict:
    margin = float(model["solver/self_contact_margin"])
    return {
        "margin": margin,
        "gap": float(model["solver/self_contact_query_radius"]) - margin,
        "dt": run_json["dt"],
        "ke": float(model["model/soft_contact_ke"]),
        "kd": float(model["model/soft_contact_kd"]),
        "mu": float(model["model/soft_contact_mu"]),
        "friction_epsilon": float(model["solver/friction_epsilon"]),
    }


def _two_sheets(height: float = 0.003):
    """A 2 x 2 cloth at z = 0 and a 1 x 1 cloth ``height`` above it, offset so that no distance sits near 1 cm."""
    lower = morphs.cloth_grid(dim_x=2, dim_y=2, cell_x=0.02, cell_y=0.02, mass=0.01, label="lower")
    upper = morphs.cloth_grid(
        dim_x=1, dim_y=1, cell_x=0.011, cell_y=0.013, mass=0.01, pos=(0.0123, 0.0071, height), label="upper"
    )
    return build_model([lower, upper])


# ----------------------------------------------------------------------------------------------------------------
# Filters
# ----------------------------------------------------------------------------------------------------------------


def _newton_filters(tri: np.ndarray, edges: np.ndarray, count: int, n: int):
    """Newton's ``build_*_collision_filter`` (``NW/tmc:211-277``) with plain sets."""
    ends = edges[:, 2:4]
    ring1 = defaultdict(set)
    vertex_edges = defaultdict(set)
    vertex_tris = defaultdict(set)
    for e, (a, b) in enumerate(ends):
        ring1[a].add(b)
        ring1[b].add(a)
        vertex_edges[a].add(e)
        vertex_edges[b].add(e)
    for t, corners in enumerate(tri):
        for c in corners:
            vertex_tris[c].add(t)

    def ring(v):
        if n == 2:
            return ring1[v]
        visited, frontier = {v}, {v}
        for _ in range(n - 1):
            frontier = {w for u in frontier for w in ring1[u]} - visited
            visited |= frontier
        return visited

    vt = []
    for v in range(count):
        rows = set().union(*(vertex_tris[w] for w in ring(v) if w != v)) if ring(v) else set()
        vt.append(rows - vertex_tris[v])
    ee = []
    for a, b in ends:
        near = (set(ring(a)) | set(ring(b))) - {a, b}
        rows = set().union(*(vertex_edges[w] for w in near)) if near else set()
        ee.append(rows - vertex_edges[a] - vertex_edges[b])
    return vt, ee


def _rows(values: np.ndarray, offsets: np.ndarray) -> list[set[int]]:
    return [set(values[offsets[i] : offsets[i + 1]].tolist()) for i in range(len(offsets) - 1)]


@pytest.mark.parametrize("scene", ["two_layer", "tet_drop"])
@pytest.mark.parametrize("threshold", [2, 3])
def test_filters_follow_newtons_ring_definition(scene, threshold):
    builder = _builder(scene)
    count = len(builder["particle_q"])
    vt_list, vt_offsets, ee_list, ee_offsets = build_self_contact_filters(
        builder["tri_indices"], builder["edge_indices"], count, threshold
    )
    vt, ee = _newton_filters(builder["tri_indices"], builder["edge_indices"], count, threshold)
    assert _rows(vt_list, vt_offsets) == vt
    assert _rows(ee_list, ee_offsets) == ee
    for values, offsets in ((vt_list, vt_offsets), (ee_list, ee_offsets)):
        for i in range(len(offsets) - 1):
            row = values[offsets[i] : offsets[i + 1]]
            assert np.all(np.diff(row) > 0), "filter rows must be ascending for the merge walk of the detection"


def test_filters_add_external_maps_and_follow_the_threshold():
    model = _two_sheets()
    tri, edges, count = model.tri_indices, model.edge_indices, model.particle_count
    none = build_self_contact_filters(tri, edges, count, 1)
    assert none == (None, None, None, None)
    vt_list, vt_offsets, ee_list, ee_offsets = build_self_contact_filters(
        tri, edges, count, 0, external_vertex_triangle_map={0: {5, 2}}, external_edge_edge_map={3: {7}}
    )
    assert _rows(vt_list, vt_offsets)[0] == {2, 5} and sum(map(len, _rows(vt_list, vt_offsets))) == 2
    assert _rows(ee_list, ee_offsets)[3] == {7} and sum(map(len, _rows(ee_list, ee_offsets))) == 1
    ring = _rows(*build_self_contact_filters(tri, edges, count, 2)[:2])
    both = _rows(*build_self_contact_filters(tri, edges, count, 2, external_vertex_triangle_map={0: {5}})[:2])
    assert 5 not in ring[0]
    assert both == [ring[0] | {5}, *ring[1:]]


def test_external_map_with_an_unknown_index_names_it():
    model = _two_sheets()
    with pytest.raises(ValueError, match=r"external_vertex_triangle_map\[0\]' holds \[999\]"):
        build_self_contact_filters(
            model.tri_indices, model.edge_indices, model.particle_count, 2, external_vertex_triangle_map={0: {999}}
        )
    with pytest.raises(ValueError, match="'external_edge_edge_map' has the key -1"):
        build_self_contact_filters(
            model.tri_indices, model.edge_indices, model.particle_count, 2, external_edge_edge_map={-1: {0}}
        )


def test_incidence_lists_each_corner_once_ascending():
    model = _two_sheets()
    topology = SelfContactTopology.from_model(model)
    for codes, offsets, indices in (
        (topology.particle_tris, topology.particle_tris_offsets, topology.tri_indices),
        (topology.particle_edges, topology.particle_edges_offsets, topology.edge_vertices),
    ):
        arity = indices.shape[1]
        seen = []
        for p in range(topology.particle_count):
            row = codes[offsets[p] : offsets[p + 1]]
            assert np.all(np.diff(row) > 0)
            assert np.all(indices[row // arity, row % arity] == p)
            seen.extend(row.tolist())
        assert sorted(seen) == list(range(indices.size))


# ----------------------------------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------------------------------


@qd.kernel
def _kernel_edge_edge(p: qd.Tensor, out: qd.Tensor, epsilon: qd.f32):
    for i in range(out.shape[0]):
        s, t, dist = func_closest_point_edge_edge(p[i, 0], p[i, 1], p[i, 2], p[i, 3], epsilon)
        out[i] = qd.Vector([s, t, dist], dt=qd.f32)


def _edge_edge(cases: list, epsilon: float) -> np.ndarray:
    points = _array(vec3, (len(cases), 4), np.asarray(cases, dtype=np.float32))
    out = _array(vec3, (len(cases),))
    _kernel_edge_edge(points, out, epsilon)
    return out.to_numpy()


def test_closest_point_edge_edge_branches():
    """Warp's branches (``warp/native/intersect.h:1138-1198``): the general case, an edge whose squared length is at
    most epsilon taken as its first point, and parallel edges taking s = 0.
    """
    cases = [
        # general: two crossing segments 0.1 apart, closest points at their middles
        [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.1], [0.0, 1.0, 0.1]],
        # first edge 3 mm long (9e-6 <= 1e-5): a point at its start, although its end is nearer the second edge
        [[0.0, 0.0, 0.0], [0.003, 0.0, 0.0], [0.01, -1.0, 0.0], [0.01, 1.0, 0.0]],
        # first edge 4 mm long (1.6e-5 > 1e-5): a segment, closest at its end
        [[0.0, 0.0, 0.0], [0.004, 0.0, 0.0], [0.01, -1.0, 0.0], [0.01, 1.0, 0.0]],
        # parallel edges overlapping in x: s = 0, t the projection of the first edge's start
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.25, 0.0, 0.2], [2.25, 0.0, 0.2]],
        # both edges points
        [[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.001, 0.5]],
    ]
    out = _edge_edge(cases, 1.0e-5)
    np.testing.assert_allclose(out[0], [0.5, 0.5, 0.1], rtol=1e-6)
    np.testing.assert_allclose(out[1], [0.0, 0.5, 0.01], rtol=1e-6)
    np.testing.assert_allclose(out[2], [1.0, 0.5, 0.006], rtol=1e-5)
    # t = (b s + f) / e < 0 for s = 0, so s is recomputed with t = 0: the start of the second edge's projection
    np.testing.assert_allclose(out[3], [0.25, 0.0, 0.2], rtol=1e-6)
    np.testing.assert_allclose(out[4], [0.0, 0.0, 0.5], rtol=1e-6)


# ----------------------------------------------------------------------------------------------------------------
# Detection
# ----------------------------------------------------------------------------------------------------------------


def _brute_force_pairs(model, topology, x: np.ndarray, radius: float) -> tuple[set, set]:
    """The pairs closer than ``radius``, in float64 (closest points by dense sampling for the edges)."""
    x = x.astype(np.float64)
    vt_filter = _rows(topology.vt_filter, topology.vt_filter_offsets)
    ee_filter = _rows(topology.ee_filter, topology.ee_filter_offsets)
    vt, ee = set(), set()
    for v in range(len(x)):
        for t, corners in enumerate(model.tri_indices):
            if v in corners or t in vt_filter[v]:
                continue
            a, b, c = x[corners]
            u, w = np.meshgrid(np.linspace(0, 1, 201), np.linspace(0, 1, 201))
            inside = u + w <= 1.0
            points = a + u[inside, None] * (b - a) + w[inside, None] * (c - a)
            if np.linalg.norm(points - x[v], axis=1).min() < radius:
                vt.add((v, t))
    s = np.linspace(0, 1, 401)
    for e, (a0, a1) in enumerate(topology.edge_vertices):
        for f, (b0, b1) in enumerate(topology.edge_vertices):
            if {a0, a1} & {b0, b1} or f in ee_filter[e]:
                continue
            pa = x[a0] + s[:, None] * (x[a1] - x[a0])
            pb = x[b0] + s[:, None] * (x[b1] - x[b0])
            if np.linalg.norm(pa[:, None] - pb[None], axis=2).min() < radius:
                ee.add((e, f))
    return vt, ee


def test_detection_finds_the_pairs_within_the_query_radius():
    model = _two_sheets()
    topology = SelfContactTopology.from_model(model)
    contact = SelfContact(topology, 1, margin=0.005, gap=0.002)
    contact.detect(_positions(model.particle_q))
    lists = pair_lists(contact, 0)
    vt, ee = _brute_force_pairs(model, topology, model.particle_q, 0.007)
    assert vt and ee
    assert _pair_set(lists["vt_pairs"]) == vt
    assert _pair_set(lists["ee_pairs"]) == ee
    assert lists["overflow"] == 0
    # each row ascending: the canonical order
    for kind in ("vt", "ee"):
        pairs = lists[f"{kind}_pairs"]
        assert np.array_equal(pairs, pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))])


def test_surface_queries_exclude_interior_particles():
    model = _two_sheets()
    interior = len(model.particle_q)
    points = np.vstack((model.particle_q, model.particle_q[0]))
    topology = SelfContactTopology.build(points, model.tri_indices, model.edge_indices)
    pairs = []
    for surface_only in (False, True):
        contact = SelfContact(topology, 1, margin=0.005, gap=0.002, surface_only=surface_only)
        contact.detect(_positions(points))
        pairs.append(_pair_set(pair_lists(contact, 0)["vt_pairs"]))
    assert any(v == interior for v, _ in pairs[0])
    assert pairs[1] == {(v, t) for v, t in pairs[0] if v != interior}
    assert pairs[1]


def test_rest_shape_exclusion_measures_the_rest_shape():
    near = _two_sheets(height=0.003)
    far = _two_sheets(height=0.05)
    within_query = _brute_force_pairs(near, SelfContactTopology.from_model(near), near.particle_q, 0.007)
    within_exclusion = _brute_force_pairs(near, SelfContactTopology.from_model(near), near.particle_q, 0.004)
    for model, expected in (
        (near, [within_query[i] - within_exclusion[i] for i in range(2)]),
        (far, list(within_query)),
    ):
        topology = SelfContactTopology.from_model(model)  # rest shape: the build positions
        contact = SelfContact(topology, 1, margin=0.005, gap=0.002, rest_shape_contact_exclusion_radius=0.004)
        contact.detect(_positions(near.particle_q))  # both detect with the sheets 3 mm apart
        lists = pair_lists(contact, 0)
        assert _pair_set(lists["vt_pairs"]) == expected[0]
        assert _pair_set(lists["ee_pairs"]) == expected[1]
    assert within_exclusion[0] and within_query[0] - within_exclusion[0]


@pytest.mark.parametrize("broadphase, lanes", [("grid", 1), ("brute_force", 1), ("grid", 4), ("brute_force", 3)])
@pytest.mark.parametrize("scene, step, detection", DETECTIONS)
def test_pairs_equal_newtons_lists(scene, step, detection, broadphase, lanes):
    run, _, _ = _run(scene)
    topology = _topology(_builder(scene))
    contact = SelfContact(topology, 1, margin=0.005, gap=0.005, broadphase=broadphase, query_lanes=lanes)
    prefix = f"{step}/detect/{detection}/"
    contact.detect(_positions(run[prefix + "particle_q"].numpy()))
    lists = pair_lists(contact, 0)
    for kind in ("vt", "ee"):
        recorded = run[prefix + f"selfc/{kind}_pairs"].numpy()
        # no row overflows, so the canonical lists (rows ascending, partners ascending) are equal arrays
        assert int(run[prefix + f"selfc/{kind}_overflow_rows"]) == 0
        np.testing.assert_array_equal(lists[f"{kind}_pairs"].reshape(-1, 2), recorded.reshape(-1, 2))
        np.testing.assert_array_equal(lists[f"{kind}_count"], run[prefix + f"selfc/{kind}_count_raw"].numpy())
        min_dist = (contact.pairs.vt_min_dist if kind == "vt" else contact.pairs.ee_min_dist).to_numpy()[:, 0]
        np.testing.assert_array_equal(min_dist, run[prefix + f"selfc/{kind}_min_dist"].numpy())


def _both_broadphases(topology, envs: list[np.ndarray], **kwargs) -> list:
    """Detect with the grid and with the brute force, each with one lane per row and with several, and check that
    every output (lists, counts, overflow bits, min_dist bits, reverse index) is equal bit for bit.
    """
    found = []
    for broadphase, lanes in (("grid", 1), ("brute_force", 1), ("grid", 5), ("brute_force", 4)):
        contact = SelfContact(
            topology, len(envs), margin=0.005, gap=0.005, broadphase=broadphase, query_lanes=lanes, **kwargs
        )
        contact.detect(_positions(*envs))
        lists = [pair_lists(contact, b) for b in range(len(envs))]
        offsets = contact.pairs.tri_rev_offsets.to_numpy()
        tri_rev = contact.pairs.tri_rev.to_numpy()
        arrays = [contact.pairs.vt_min_dist.to_numpy(), contact.pairs.ee_min_dist.to_numpy(), offsets]
        # the reverse index past each environment's entries is scratch
        arrays += [tri_rev[: offsets[topology.tri_count, b], b] for b in range(len(envs))]
        found.append((f"{broadphase} with {lanes} lanes", lists, arrays))
    _, reference_lists, reference_arrays = found[0]
    for name, lists, arrays in found[1:]:
        for mine, reference in zip(lists, reference_lists):
            assert mine.keys() == reference.keys()
            for key in mine:
                np.testing.assert_array_equal(mine[key], reference[key], err_msg=f"{name}: {key}")
        for mine, reference in zip(arrays, reference_arrays, strict=True):
            assert mine.shape == reference.shape and np.array_equal(mine.view(np.int32), reference.view(np.int32)), name
    return reference_lists


@pytest.mark.parametrize("scene, step, _iterations", RECORDED)
def test_grid_equals_brute_force_where_elements_outgrow_their_rest_size(scene, step, _iterations):
    """Environment 0 stretched 2.5 times along x (every box longer than any cell holds at rest), environment 1
    crushed to a fifth along z (many elements per cell), environment 2 with small capacities' overflow.
    """
    run, _, _ = _run(scene)
    topology = _topology(_builder(scene))
    x = run[f"{step}/detect/01_post_init/particle_q"].numpy()
    centre = x.mean(0)
    stretched = (x - centre) * np.float32([2.5, 1.0, 1.0]) + centre
    crushed = (x - centre) * np.float32([1.0, 1.0, 0.2]) + centre
    lists = _both_broadphases(topology, [stretched, crushed, x], vt_capacity=2, ee_capacity=3)
    assert all(len(row["vt_pairs"]) and len(row["ee_pairs"]) for row in lists[1:])
    assert lists[1]["overflow"] == VT_OVERFLOW | EE_OVERFLOW


@pytest.mark.parametrize("scene, step, _iterations", RECORDED)
def test_grid_falls_back_to_every_partner_for_wide_or_non_finite_queries(scene, step, _iterations):
    """A vertex 1 m away makes its triangles span far more than ``SPAN_CAP`` cells; a NaN makes every box of its
    environment non-finite. Both test every partner and give the brute force's lists.
    """
    run, _, _ = _run(scene)
    topology = _topology(_builder(scene))
    x = run[f"{step}/detect/01_post_init/particle_q"].numpy()
    far, nan = x.copy(), x.copy()
    far[0] += np.float32([1.0, 0.0, 0.0])
    nan[1, 2] = np.nan
    lists = _both_broadphases(topology, [far, nan, x])
    assert len(lists[0]["vt_pairs"]) and len(lists[2]["vt_pairs"])


@pytest.mark.parametrize("scene, step, _iterations", RECORDED)
def test_overflow_keeps_the_lowest_partners_and_flags_the_environment(scene, step, _iterations):
    """Newton keeps the first pairs of its BVH traversal; the port keeps the lowest partner indices. The counts and
    the flag agree.
    """
    run, _, _ = _run(scene)
    topology = _topology(_builder(scene))
    prefix = f"{step}/detect/01_post_init/"
    contact = SelfContact(topology, 1, margin=0.005, gap=0.005, vt_capacity=2, ee_capacity=3)
    contact.detect(_positions(run[prefix + "particle_q"].numpy()))
    lists = pair_lists(contact, 0)
    assert lists["overflow"] == VT_OVERFLOW | EE_OVERFLOW
    for kind, capacity in (("vt", 2), ("ee", 3)):
        full = run[prefix + f"selfc/{kind}_pairs"].numpy()
        rows = defaultdict(list)
        for row, partner in full:
            rows[row].append(partner)
        kept = [(row, p) for row, partners in sorted(rows.items()) for p in sorted(partners)[:capacity]]
        np.testing.assert_array_equal(lists[f"{kind}_pairs"], np.asarray(kept, dtype=np.int32))
        np.testing.assert_array_equal(lists[f"{kind}_count"], run[prefix + f"selfc/{kind}_count_raw"].numpy())


@pytest.mark.parametrize("counting", [False, True])
def test_overflow_sets_the_error_code_of_its_environment_only(counting):
    """Environment 0 holds the two sheets 3 mm apart, environment 1 the upper sheet 5 cm up: only 0 overflows. The
    codes are ORed into the errno the caller passes, which detection never clears.
    """
    model = _two_sheets()
    topology = SelfContactTopology.from_model(model)
    lifted = model.particle_q.copy()
    lifted[9:, 2] += np.float32(0.05)
    contact = SelfContact(topology, 2, margin=0.005, gap=0.002, vt_capacity=1, ee_capacity=1, counting=counting)
    errno = _array(qd.i32, (2,), np.array([64, 0], np.int32))
    vt_error = int(NedoErrorCode.NEDO_SELF_CONTACT_VT_OVERFLOW)
    ee_error = int(NedoErrorCode.NEDO_SELF_CONTACT_EE_OVERFLOW)
    contact.detect(_positions(model.particle_q, lifted), errno, vt_error=vt_error, ee_error=ee_error)
    assert contact.pairs.overflow.to_numpy().tolist() == [VT_OVERFLOW | EE_OVERFLOW, 0]
    assert errno.to_numpy().tolist() == [64 | vt_error | ee_error, 0]
    contact.detect(_positions(lifted, lifted))
    assert contact.pairs.overflow.to_numpy().tolist() == [0, 0]


def test_reverse_index_holds_every_vertex_triangle_pair_once_in_order():
    model = _two_sheets()
    topology = SelfContactTopology.from_model(model)
    contact = SelfContact(topology, 2, margin=0.005, gap=0.002, vt_capacity=4)
    lowered = model.particle_q.copy()
    lowered[9:, 2] -= np.float32(0.002)
    contact.detect(_positions(model.particle_q, lowered))
    offsets = contact.pairs.tri_rev_offsets.to_numpy()
    entries = contact.pairs.tri_rev.to_numpy()
    vt_tri = contact.pairs.vt_tri.to_numpy()
    for b in range(2):
        lists = pair_lists(contact, b)
        expected = sorted((t, v * 4 + k) for (v, t), k in zip(lists["vt_pairs"].tolist(), _slots(lists["vt_pairs"])))
        found = []
        for t in range(topology.tri_count):
            row = entries[offsets[t, b] : offsets[t + 1, b], b]
            assert np.all(np.diff(row) > 0)
            assert np.all(vt_tri[row // 4, row % 4, b] == t)
            found.extend((t, int(code)) for code in row)
        assert found == expected


def _slots(pairs: np.ndarray) -> list[int]:
    slots, last, k = [], None, 0
    for row, _ in pairs.tolist():
        k = k + 1 if row == last else 0
        last = row
        slots.append(k)
    return slots


# ----------------------------------------------------------------------------------------------------------------
# Forces
# ----------------------------------------------------------------------------------------------------------------


def _one_vertex_above_a_triangle(height: float):
    """A triangle at z = 0 and a 2 mm triangle whose corners sit ``height`` above its interior: three vertex-triangle
    pairs (the small triangle's corners), and every edge pair farther apart than 1 cm.
    """
    big = morphs.cloth_mesh(
        vertices=np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]], np.float32),
        faces=np.array([[0, 1, 2]]),
        density=1.0,
        label="big",
    )
    small = morphs.cloth_mesh(
        vertices=np.array([[0.05, 0.05, height], [0.052, 0.05, height], [0.05, 0.052, height]], np.float32),
        faces=np.array([[0, 1, 2]]),
        density=1.0,
        label="small",
    )
    return build_model([big, small])


def test_vertex_triangle_force_is_the_load_along_the_normal_split_by_barycentrics():
    model = _one_vertex_above_a_triangle(0.003)
    topology = SelfContactTopology.from_model(model)
    contact = SelfContact(topology, 1, margin=0.005, gap=0.005)
    x = model.particle_q
    contact.detect(_positions(x))
    assert _pair_set(pair_lists(contact, 0)["vt_pairs"]) == {(3, 0), (4, 0), (5, 0)}
    assert len(pair_lists(contact, 0)["ee_pairs"]) == 0
    ke, r, h = 1.0e3, 0.005, 0.003
    out = _array(vec3, (model.particle_count, 1))
    contact.force(_positions(x), _positions(x), out, dt=1.0 / 300.0, ke=ke, kd=0.0, mu=0.5, friction_epsilon=1e-2)
    force = out.to_numpy()[:, 0].astype(np.float64)
    load = ke * (r - h) ** 2 / r  # cubic law, no motion so no friction or damping
    # the closest point is rounded at the 5 cm scale, which tilts the normal by about 1e-6
    np.testing.assert_allclose(force[3:], [[0.0, 0.0, load]] * 3, rtol=1e-5, atol=1e-5 * load)
    # the triangle takes minus the sum, split by each vertex's barycentric weights
    bary = np.array([[1.0 - 0.25 - 0.25, 0.25, 0.25], [1.0 - 0.26 - 0.25, 0.26, 0.25], [1.0 - 0.25 - 0.26, 0.25, 0.26]])
    np.testing.assert_allclose(force[:3, 2], -load * bary.sum(0), rtol=1e-5)
    np.testing.assert_allclose(force.sum(0), 0.0, atol=1e-6 * load)


def test_vertex_triangle_force_with_motion_has_damping_and_friction():
    """Quadratic load, damping on approach and regularised friction (spec 2.7, 2.9) for a corner sliding down and
    sideways: float64 formulas against the float32 port.
    """
    model = _one_vertex_above_a_triangle(0.003)
    topology = SelfContactTopology.from_model(model)
    contact = SelfContact(topology, 1, margin=0.005, gap=0.005, contact_penalty="quadratic")
    x = model.particle_q.copy()
    contact.detect(_positions(x))
    x_prev = x.copy()
    x_prev[3:] += np.float32([-2.0e-5, 1.0e-5, 4.0e-4])  # moved +x, -y (slip) and down (approach) since step start
    ke, kd, mu, eps, dt, r, h = 2.0e3, 3.0, 0.4, 1.0e-2, 1.0 / 300.0, 0.005, 0.003
    out = _array(vec3, (model.particle_count, 1))
    contact.force(_positions(x), _positions(x_prev), out, dt=dt, ke=ke, kd=kd, mu=mu, friction_epsilon=eps)
    force = out.to_numpy()[:, 0].astype(np.float64)
    n = np.array([0.0, 0.0, 1.0])
    dx = (x[3] - x_prev[3]).astype(np.float64)  # the triangle does not move
    load = ke * (r - h)
    u_t = dx - n * dx.dot(n)
    u = np.linalg.norm(u_t)
    eps_u = eps * dt
    coulomb = 1.0 / u if u > eps_u else (2.0 - u / eps_u) / eps_u
    gap_rate = dx.dot(n) / dt
    expected = load * n - mu * load * coulomb * u_t - kd * gap_rate * n
    np.testing.assert_allclose(force[3], expected, rtol=1e-4)
    np.testing.assert_allclose(force.sum(0), 0.0, atol=1e-5 * np.abs(expected).max())


@pytest.mark.parametrize("scene, step, iterations", RECORDED)
def test_forces_equal_the_recorded_term(scene, step, iterations):
    """Fed Newton's pairs (equal to the port's, see test_pairs_equal_newtons_lists) and the recorded iterates.

    Friction amplifies rounding: its slip is a difference of positions near 0.5 m, regularised over 3.3e-5 m, so a
    one-ulp change of a position moves a friction force by about 1e-3 of its load. With IEEE rounding the port's
    pairs give PR 8's bits, and only the summation order differs (3e-7 of the largest force).
    """
    run, run_json, model = _run(scene)
    params = _recorded_contact(model, run_json)
    topology = _topology(_builder(scene))
    contact = SelfContact(topology, 1, margin=params.pop("margin"), gap=params.pop("gap"))
    contact.detect(_positions(run[f"{step}/detect/01_post_init/particle_q"].numpy()))
    x_prev = _positions(run[f"{step}/init/particle_q_prev"].numpy())
    out = _array(vec3, (topology.particle_count, 1))
    for k in range(iterations):
        x = run[f"{step}/it{k:02d}/forces/particle_q"].numpy()
        recorded = run[f"{step}/it{k:02d}/forces/self_contact"].numpy()
        contact.force(_positions(x), x_prev, out, **params)
        force = out.to_numpy()[:, 0]
        scale = np.abs(recorded).max()
        assert scale > 0
        assert np.abs(force - recorded).max() <= 1.0e-5 * scale, f"iteration {k}"


@pytest.mark.parametrize("scene, step, _iterations", RECORDED)
def test_repeatable_and_independent_of_the_batch(scene, step, _iterations):
    run, run_json, model = _run(scene)
    params = _recorded_contact(model, run_json)
    margin, gap = params.pop("margin"), params.pop("gap")
    topology = _topology(_builder(scene))
    detected = run[f"{step}/detect/01_post_init/particle_q"].numpy()
    iterate = run[f"{step}/it03/forces/particle_q"].numpy()
    prev = run[f"{step}/init/particle_q_prev"].numpy()
    shift = np.float32([0.0013, -0.0021, 0.0007])
    envs = [(detected + shift, iterate + shift), (detected, iterate), (detected - shift, iterate)]

    def evaluate(env_list):
        contact = SelfContact(topology, len(env_list), margin=margin, gap=gap)
        contact.detect(_positions(*[d for d, _ in env_list]))
        out = _array(vec3, (topology.particle_count, len(env_list)))
        contact.force(_positions(*[x for _, x in env_list]), _positions(*[prev for _ in env_list]), out, **params)
        return out.to_numpy(), [pair_lists(contact, b) for b in range(len(env_list))]

    batch, batch_lists = evaluate(envs)
    again, _ = evaluate(envs)
    assert np.array_equal(batch, again)
    alone, alone_lists = evaluate([envs[1]])
    assert np.array_equal(batch[:, 1], alone[:, 0])
    for kind in ("vt_pairs", "ee_pairs"):
        assert np.array_equal(batch_lists[1][kind], alone_lists[0][kind])


def test_results_do_not_depend_on_the_global_fast_math():
    """The launches turn fast_math off themselves, so the global setting Genesis chose changes no bit. Quadrants
    compiles a kernel once, with the setting of its first call, so each pass compiles its own variant: capacities
    no other test uses make new template arguments, and the first call of each happens under one global setting.
    """
    run, run_json, model = _run("two_layer")
    params = _recorded_contact(model, run_json)
    margin, gap = params.pop("margin"), params.pop("gap")
    topology = _topology(_builder("two_layer"))
    x = _positions(run["step030/it03/forces/particle_q"].numpy())
    x_prev = _positions(run["step030/init/particle_q_prev"].numpy())
    cfg = impl.current_cfg()
    initial = cfg.fast_math
    results = []
    try:
        for fast_math, capacities in ((True, (37, 71)), (False, (38, 72))):
            cfg.fast_math = fast_math
            contact = SelfContact(
                topology, 1, margin=margin, gap=gap, vt_capacity=capacities[0], ee_capacity=capacities[1]
            )
            contact.detect(_positions(run["step030/detect/01_post_init/particle_q"].numpy()))
            out = _array(vec3, (topology.particle_count, 1))
            contact.force(x, x_prev, out, **params)
            assert cfg.fast_math is fast_math
            results.append((out.to_numpy(), pair_lists(contact, 0)["ee_pairs"]))
    finally:
        cfg.fast_math = initial
    assert np.array_equal(results[0][0].view(np.int32), results[1][0].view(np.int32))
    assert np.array_equal(results[0][1], results[1][1])


def test_a_kernel_called_with_fast_math_on_raises_and_compiles_nothing():
    """Every self-contact and truncation kernel refuses a call with fast math on (quadrants would compile it once,
    with that setting, for the rest of the process). A refused first call compiles nothing: the method on the same
    template arguments afterwards gives the bits of a variant compiled with the global setting off.
    """
    kernels = {
        name: getattr(module, name)
        for module in (self_contact_module, reference_contact)
        for name in dir(module)
        if name.startswith("kernel_")
    }
    assert len(kernels) >= 6
    assert [name for name, kernel in kernels.items() if not getattr(kernel, "ieee", False)] == []

    run, run_json, model = _run("two_layer")
    params = _recorded_contact(model, run_json)
    margin, gap = params.pop("margin"), params.pop("gap")
    topology = _topology(_builder("two_layer"))
    pos = _positions(run["step030/detect/01_post_init/particle_q"].numpy())
    x = _positions(run["step030/it03/forces/particle_q"].numpy())
    x_prev = _positions(run["step030/init/particle_q_prev"].numpy())
    cfg = impl.current_cfg()
    initial = cfg.fast_math
    try:
        cfg.fast_math = True
        # Capacities no other test uses: template arguments compiled by nothing before this test
        first = SelfContact(topology, 1, margin=margin, gap=gap, vt_capacity=39, ee_capacity=73)
        out = _array(vec3, (topology.particle_count, 1))
        with pytest.raises(RuntimeError, match=r"'kernel_detect_self_contact' was called with quadrants' fast_math on"):
            self_contact_module.kernel_detect_self_contact(
                first.sizes,
                first.topology_data,
                first.pairs,
                pos,
                first.query_radius,
                first.exclusion_radius,
                first.edge_parallel_epsilon,
                first.inv_cell,
                first._no_errno,
                0,
                0,
            )
        first.detect(pos)
        first.force(x, x_prev, out, **params)
        cfg.fast_math = False
        reference = SelfContact(topology, 1, margin=margin, gap=gap, vt_capacity=40, ee_capacity=74)
        reference.detect(pos)
        expected = _array(vec3, (topology.particle_count, 1))
        reference.force(x, x_prev, expected, **params)
    finally:
        cfg.fast_math = initial
    assert np.abs(expected.to_numpy()).max() > 0
    np.testing.assert_array_equal(out.to_numpy().view(np.int32), expected.to_numpy().view(np.int32))


def test_fast_math_comes_back_after_an_exception_inside_the_block():
    cfg = impl.current_cfg()
    initial = cfg.fast_math
    try:
        for before in (True, False):
            cfg.fast_math = before
            with pytest.raises(RuntimeError, match="inside"), without_fast_math():
                assert cfg.fast_math is False
                raise RuntimeError("inside")
            assert cfg.fast_math is before
    finally:
        cfg.fast_math = initial


def test_auto_broadphase_takes_the_brute_force_for_few_triangles_per_lane_and_the_grid_for_more():
    small = SelfContactTopology.from_model(_two_sheets())
    large = _topology(_builder("cloth_sphere"))
    assert small.tri_count < GRID_MIN_TRIANGLES_PER_LANE <= large.tri_count // 32
    for lanes in (1, 32):
        assert SelfContact(small, 1, margin=0.005, gap=0.005, query_lanes=lanes).broadphase == "brute_force"
        assert SelfContact(large, 1, margin=0.005, gap=0.005, query_lanes=lanes).broadphase == "grid"
    # 4608 triangles over 64 lanes are 72 per lane
    assert SelfContact(large, 1, margin=0.005, gap=0.005, query_lanes=64).broadphase == "brute_force"


def test_capacity_below_one_and_unknown_penalty_raise():
    topology = SelfContactTopology.from_model(_two_sheets())
    with pytest.raises(ValueError, match="vt_capacity is 0"):
        SelfContact(topology, 1, margin=0.005, gap=0.0, vt_capacity=0)
    with pytest.raises(ValueError, match="contact_penalty is 'cube'"):
        SelfContact(topology, 1, margin=0.005, gap=0.0, contact_penalty="cube")
    with pytest.raises(ValueError, match=r"broadphase is 'bvh'; it must be one of \['auto', 'grid', 'brute_force'\]"):
        SelfContact(topology, 1, margin=0.005, gap=0.0, broadphase="bvh")


def _compile_only(kernel, *args) -> None:
    """Compile ``kernel`` for ``args`` without launching it: the steps Quadrants 1.6 kernel.__call__ takes before
    the launch (its config read, argument fusion and tensor unwrap, then ensure_compiled).
    """
    primal = kernel.__wrapped__._primal
    primal._current_launch = KernelLaunchContext(
        runtime_arg_metas=primal._declared_arg_metas,
        runtime_template_slot_locations=primal._declared_template_slot_locations,
    )
    args = primal.fuse_args(is_func=False, is_pyfunc=False, py_args=args, kwargs={}, kernel_compile_context=None)
    args = tuple(a._impl if type(a) in _TENSOR_WRAPPER_TYPES else a for a in args)
    primal.ensure_compiled(*args)


def test_pair_slot_loops_compile_where_the_flattened_slots_pass_the_i32_range():
    """The force and planar-truncation loops over pair slots stay inside i32 wherever the pair lists fit.

    quadrants bounds a top-level loop by an i32 constant, the product of its ndrange. Both loops run
    max(E * ee_capacity, V * vt_capacity) threads per environment, no more slots than ee_edge or vt_tri holds, and
    Genesis refuses those above 2^31 - 1 elements: a batch that allocates compiles. Here E * ee_capacity + V *
    vt_capacity slots per environment pass the i32 range and the larger term alone does not (cloth_sphere at 4096
    environments was 2151809024). Compiled only (quadrants' ensure_compiled), never launched: the arrays are of one
    environment.
    """
    topology = SelfContactTopology.from_model(_two_sheets())
    # Capacities no other test uses, so the sizes below are compiled here first
    one = SelfContact(topology, 1, margin=0.005, gap=0.005, vt_capacity=5, ee_capacity=7)
    ee_slots, vt_slots = one.sizes.edges * one.sizes.ee_capacity, one.sizes.particles * one.sizes.vt_capacity
    i32_max = 2**31 - 1
    envs = i32_max // max(ee_slots, vt_slots)
    assert (ee_slots + vt_slots) * envs > i32_max
    sizes = type(one.sizes)(**{**{k: getattr(one.sizes, k) for k in type(one.sizes).__annotations__}, "envs": envs})
    truncation = truncation_module.Truncation(topology.particle_count, 1, one)
    x = _array(vec3, (topology.particle_count, 1))
    out = _array(vec3, (topology.particle_count, 1))
    with without_fast_math():
        _compile_only(
            self_contact_module.kernel_self_contact_force,
            sizes,
            one.topology_data,
            one.pairs,
            x,
            x,
            out,
            one.contact_penalty,
            1.0,
            one.margin,
            1.0,
            1.0,
            1.0,
            1.0,
            one.edge_parallel_epsilon,
        )
        _compile_only(
            reference_contact.kernel_planar_truncation, sizes, one.topology_data, one.pairs, truncation.state, 0.85
        )


def test_a_pair_slot_array_past_the_tensor_limit_names_the_buffer_sizes():
    """cloth_sphere's ee_force at 1024 environments passed 2^31 - 1 scalars; the refusal says what fills the slots
    and which options shrink them. Here ee_edge is the first array past the limit, at a few thousand environments.
    """
    topology = SelfContactTopology.from_model(_two_sheets())
    ee_capacity = 4000
    envs = (2**31 - 1) // (topology.edge_count * ee_capacity) + 1
    with pytest.raises(gs.GenesisException) as raised:
        SelfContact(topology, envs, margin=0.005, gap=0.005, vt_capacity=1, ee_capacity=ee_capacity)
    message = str(raised.value)
    assert f"NedoSelfContactPairs.ee_edge shape ({topology.edge_count}, {ee_capacity}, {envs}) is too large." in message
    assert "NedoOptions.edge_contact_buffer_size / vertex_contact_buffer_size" in message


def per_slot_and_gather_forces(scene: str, step: str, n_envs: int, capacities: tuple[int, int] = (32, 64)) -> tuple:
    """The self-contact force at a recorded iterate of ``scene`` under force_storage "per_slot" and "gather", and the
    nonzero rows of the first. Environment 0 is the recording; with 3, environment 1 is shifted by 2.6 mm and
    environment 2 by as much the other way. ``capacities`` (vt, ee) of (2, 3) overflow most rows. Shared by the CPU
    test here and the GPU test in test_self_contact_cuda.py.
    """
    run, run_json, model = _run(scene)
    params = _recorded_contact(model, run_json)
    margin, gap = params.pop("margin"), params.pop("gap")
    topology = _topology(_builder(scene))
    detected = run[f"{step}/detect/01_post_init/particle_q"].numpy()
    iterate = run[f"{step}/it03/forces/particle_q"].numpy()
    prev = run[f"{step}/init/particle_q_prev"].numpy()
    shift = np.float32([0.0013, -0.0021, 0.0007])
    envs = [(detected, iterate), (detected + shift, iterate + shift), (detected - shift, iterate - shift)][:n_envs]
    forces = {}
    for storage in ("per_slot", "gather"):
        contact = SelfContact(
            topology,
            n_envs,
            margin=margin,
            gap=gap,
            vt_capacity=capacities[0],
            ee_capacity=capacities[1],
            force_storage=storage,
        )
        assert contact.force_storage == storage
        contact.detect(_positions(*[d for d, _ in envs]))
        out = _array(vec3, (topology.particle_count, n_envs))
        contact.force(_positions(*[x for _, x in envs]), _positions(*[prev for _ in envs]), out, **params)
        forces[storage] = out.to_numpy()
    return forces["per_slot"], forces["gather"], int((np.abs(forces["per_slot"]).sum(-1) > 0).sum())


@pytest.mark.parametrize("capacities", [(32, 64), (2, 3)], ids=["capacities 32-64", "capacities 2-3"])
@pytest.mark.parametrize("n_envs", [1, 3])
@pytest.mark.parametrize("scene, step, _iterations", RECORDED)
def test_gather_storage_gives_the_per_slot_forces_bit_for_bit(scene, step, _iterations, n_envs, capacities):
    """The gather recomputes each pair's contribution with the per-slot loop's arithmetic and sums them in the same
    order, so the two storages give the same bits (on the GPU: test_self_contact_cuda.py).
    """
    per_slot, gather, nonzero = per_slot_and_gather_forces(scene, step, n_envs, capacities)
    assert nonzero > 0
    np.testing.assert_array_equal(gather.view(np.int32), per_slot.view(np.int32))


#: cloth_sphere's sizes for the storage choice: its per-slot ee_force holds 7008 x 64 x 2 x 3 scalars per environment
CLOTH_SPHERE_SLOTS = {"particles": 2401, "edges": 7008, "vt_capacity": 32, "ee_capacity": 64}


def test_auto_storage_gathers_from_the_threshold_and_wherever_per_slot_does_not_fit():
    """The "auto" storage gathers from GATHER_MIN_THREADS particles x environments: cloth_sphere (2401 particles) from 110
    environments, two_layer (98) from 2675.
    """
    assert self_contact_module.GATHER_MIN_THREADS == 2**18
    resolve = self_contact_module.resolve_force_storage
    assert resolve("auto", 109, **CLOTH_SPHERE_SLOTS) == "per_slot"
    assert resolve("auto", 110, **CLOTH_SPHERE_SLOTS) == "gather"
    two_layer = {"particles": 98, "edges": 240, "vt_capacity": 32, "ee_capacity": 64}
    assert resolve("auto", 2674, **two_layer) == "per_slot"
    assert resolve("auto", 2675, **two_layer) == "gather"
    # 798 environments of cloth_sphere fit per_slot, 799 do not; a mesh this large gathers below the threshold
    assert resolve("per_slot", 798, **CLOTH_SPHERE_SLOTS) == "per_slot"
    assert resolve("auto", 1, **{**CLOTH_SPHERE_SLOTS, "edges": 2**31 // 384 + 1}) == "gather"
    # A build either side of the threshold: under gather the per-slot force arrays are absent
    topology = SelfContactTopology.from_model(_two_sheets())
    threshold = -(-(2**18) // topology.particle_count)
    below = SelfContact(topology, threshold - 1, margin=0.005, gap=0.005, vt_capacity=1, ee_capacity=1)
    at = SelfContact(topology, threshold, margin=0.005, gap=0.005, vt_capacity=1, ee_capacity=1)
    assert (below.force_storage, at.force_storage) == ("per_slot", "gather")
    assert below.pairs.ee_force.shape[-1] == threshold - 1
    assert at.pairs.ee_force is None and at.pairs.vt_force is None


def test_per_slot_storage_past_the_tensor_limit_raises_at_build():
    """cloth_sphere's per-slot ee_force passes 2^31 - 1 scalars from 799 environments: per_slot refuses there, before
    any allocation, naming the limit and the other two storages.
    """
    with pytest.raises(ValueError) as raised:
        self_contact_module.resolve_force_storage("per_slot", 799, **CLOTH_SPHERE_SLOTS)
    message = str(raised.value)
    assert "force_storage is 'per_slot', but its larger force array would hold 2150166528 scalars in 799" in message
    assert "per_slot fits 798 environments here" in message
    assert "self_contact_force_storage='gather'" in message
    assert "or 'auto'" in message
    topology = SelfContactTopology.from_model(_two_sheets())
    per_env = 3 * max(topology.particle_count * 32 * 4, topology.edge_count * 64 * 2)
    with pytest.raises(ValueError, match=r"force_storage is 'per_slot', but its larger force array"):
        SelfContact(topology, (2**31 - 1) // per_env + 1, margin=0.005, gap=0.005, force_storage="per_slot")
    with pytest.raises(
        ValueError, match=r"force_storage is 'slots'; it must be one of \['auto', 'per_slot', 'gather'\]"
    ):
        SelfContact(topology, 1, margin=0.005, gap=0.005, force_storage="slots")


@pytest.mark.parametrize("graph", [False, True])
def test_counting_matches_grid_with_shared_pool(graph):
    model = _two_sheets()
    topology = SelfContactTopology.from_model(model)
    pos = _positions(model.particle_q, model.particle_q + 0.001)
    outputs = []
    for counting in (False, True):
        contact = SelfContact(
            topology,
            2,
            margin=0.005,
            gap=0.002,
            broadphase="grid",
            force_storage="gather",
            counting=counting,
            vt_capacity=2 if counting else 32,
            ee_capacity=4 if counting else 64,
        )
        contact.detect(pos)
        out = _array(vec3, (model.particle_count, 2))
        contact.force(pos, pos, out, dt=1 / 300, ke=1000, kd=0, mu=0.5, friction_epsilon=0.01)
        outputs.append((out.to_numpy(), [pair_lists(contact, i) for i in range(2)]))
    for env in range(2):
        expected, actual = (x[1][env] for x in outputs)
        assert not actual["overflow"]
        for key in expected:
            np.testing.assert_array_equal(expected[key], actual[key])
    np.testing.assert_array_equal(outputs[0][0], outputs[1][0])

    lifted = model.particle_q.copy()
    lifted[9:, 2] += 0.05
    contact.detect(
        _positions(lifted, lifted), active_envs=_array(qd.i32, (2,), np.array([0, 1], np.int32)), graph=graph
    )
    for key, value in outputs[1][1][0].items():
        np.testing.assert_array_equal(pair_lists(contact, 0)[key], value)
    assert not pair_lists(contact, 1)["vt_pairs"].size
    assert not pair_lists(contact, 1)["ee_pairs"].size


def test_coupled_scatter_matches_gather_and_dat():
    model = _two_sheets()
    topology = SelfContactTopology.from_model(model)
    x = model.particle_q
    pos = _positions(x)
    prev = x.copy()
    prev[9:, 0] -= 0.0001
    delta = np.zeros_like(x)
    delta[9:, 2] = -0.004
    results = []
    for counting, scatter in ((False, False), (True, True)):
        sc = SelfContact(
            topology,
            1,
            margin=0.005,
            gap=0.012,
            broadphase="grid",
            standalone=True,
            force_storage="gather",
            counting=counting,
            scatter=scatter,
        )
        sc.detect(pos)
        pairs = pair_lists(sc)
        assert not pairs["overflow"] and pairs["ee_pairs"].size and pairs["vt_pairs"].size
        out = _array(vec3, (model.particle_count, 1))
        sc.force(pos, _positions(prev), out, dt=1 / 300, ke=1000, kd=0, mu=0.6, friction_epsilon=0.01)
        trunc = truncation_module.Truncation(model.particle_count, 1, sc)
        reset_reference(trunc, pos)
        projected = _positions(x)
        truncate_incremental(trunc, projected, pos, _positions(delta))
        results.append((out.to_numpy(), projected.to_numpy(), pairs))
    (force, projected, original), (actual, moved, compact) = results
    assert np.linalg.norm(force) > 0
    assert np.any(projected[:, 0, 2] > (x + delta)[:, 2])
    np.testing.assert_allclose(actual, force, atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(moved, projected, atol=1e-7, rtol=0)
    for key in ("ee_pairs", "vt_pairs"):
        expected = {tuple(row) for row in original[key] if key == "vt_pairs" or row[0] < row[1]}
        assert expected == set(map(tuple, compact[key]))


@pytest.mark.parametrize("joint", [False, True])
def test_two_level_grid_matches_exhaustive_detection(joint):
    floor = morphs.cloth_grid(dim_x=2, dim_y=2, cell_x=0.25, cell_y=0.25, mass=0.01, label="floor")
    patch = morphs.cloth_grid(
        dim_x=2, dim_y=2, cell_x=0.012, cell_y=0.012, mass=0.01, pos=(0.242, 0.242, 0.003), label="patch"
    )
    model = build_model([floor, patch])
    topology = SelfContactTopology.from_model(model)
    contacts = [
        SelfContact(
            topology,
            1,
            margin=0.005,
            gap=0.019,
            broadphase=method,
            standalone=True,
            counting=True,
            scatter=True,
            bilateral=joint,
            cross_split=9 if joint else 0,
        )
        for method in ("brute_force", "grid")
    ]
    assert contacts[1].sizes.levels == 2
    for scale in (1.0, 0.1, 5.0):
        x = model.particle_q.copy()
        x[:9] *= scale
        x[9:, :2] += 0.25 * (scale - 1.0)
        pos = _positions(x)
        for contact in contacts:
            contact.detect(pos)
        reference, actual = (pair_lists(c) for c in contacts)
        assert not actual["overflow"]
        for key in ("vt_pairs", "ee_pairs"):
            assert len(reference[key]) and len(reference[key]) == len(actual[key])
            assert _pair_set(reference[key]) == _pair_set(actual[key])


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("bins", [False, True])
def test_scatter_repack_is_per_table_and_environment(graph, bins):
    model = _two_sheets()
    x = model.particle_q
    lifted = x.copy()
    lifted[9:, 2] += 0.05
    topology = SelfContactTopology.from_model(model)

    def contact(vt, ee, distance_bins=False):
        return SelfContact(
            topology,
            2,
            margin=0.005,
            gap=0.002,
            broadphase="grid",
            standalone=True,
            counting=True,
            scatter=True,
            distance_bins=distance_bins,
            vt_capacity=vt,
            ee_capacity=ee,
        )

    reference = contact(32, 64)
    reference.detect(_positions(x, lifted))
    expected = pair_lists(reference, 0)
    mask = _array(qd.i32, (2,), np.array([1, 1], np.int32))
    for vt, ee in [(2, 64), (32, 2), (32, 64)]:
        sc = contact(vt, ee, bins)
        sc.detect(_positions(x, lifted), active_envs=mask, graph=graph)
        actual = pair_lists(sc, 0)
        assert not actual["overflow"]
        for kind, capacity in (("vt", vt), ("ee", ee)):
            flag = getattr(sc.pairs, kind + "_repack").to_numpy()
            assert flag.tolist() == [int(capacity == 2), 0]
            key = kind + "_pairs"
            assert len(actual[key]) == len(expected[key])
            assert _pair_set(actual[key]) == _pair_set(expected[key])
        # Rebuild just the second environment, preserving the first one's offsets and flags.
        sc.detect(_positions(lifted, x), active_envs=_array(qd.i32, (2,), np.array([0, 1], np.int32)), graph=graph)
        for env in range(2):
            for key in ("vt_pairs", "ee_pairs"):
                assert _pair_set(pair_lists(sc, env)[key]) == _pair_set(expected[key])
        sc.detect(_positions(lifted, lifted), active_envs=mask, graph=graph)
        for kind in ("vt", "ee"):
            assert not getattr(sc.pairs, kind + "_repack").to_numpy().any()
            assert not getattr(sc.pairs, kind + "_count").to_numpy().any()


def test_scatter_repack_reports_pool_exhaustion():
    model = _two_sheets()
    sc = SelfContact(
        SelfContactTopology.from_model(model),
        1,
        margin=0.005,
        gap=0.012,
        counting=True,
        standalone=True,
        scatter=True,
        vt_capacity=1,
        ee_capacity=1,
    )
    errno = _array(qd.i32, (1,), np.array([64], np.int32))
    sc.detect(_positions(model.particle_q), errno, vt_error=1, ee_error=2)
    assert sc.pairs.overflow.to_numpy()[0] == VT_OVERFLOW | EE_OVERFLOW
    assert errno.to_numpy()[0] == 67


def test_scatter_bounds_follow_each_proposal():
    model = _two_sheets()
    topology = SelfContactTopology.from_model(model)
    x = model.particle_q
    origin = _positions(x)
    trajectories = []
    for scatter in (False, True):
        sc = SelfContact(topology, 1, margin=0.005, gap=0.012, standalone=True, counting=True, scatter=scatter)
        sc.detect(origin)
        trunc = truncation_module.Truncation(model.particle_count, 1, sc)
        reset_reference(trunc, origin)
        proposals = []
        for dz in (0.0, -0.005, 0.001):
            delta = np.zeros_like(x)
            delta[9:, 2] = dz
            result = _positions(x)
            truncate_incremental(trunc, result, origin, _positions(delta))
            proposals.append(result.to_numpy())
        trajectories.append(proposals)
    np.testing.assert_array_equal(*trajectories)


def test_scatter_force_bounds_follow_current_pose():
    """The same contact list can leave and re-enter the force band without a new query."""
    model = _two_sheets()
    topology = SelfContactTopology.from_model(model)
    x = model.particle_q
    origin = _positions(x)
    forces = []
    for scatter in (False, True):
        sc = SelfContact(topology, 1, margin=0.005, gap=0.012, standalone=True, counting=True, scatter=scatter)
        sc.detect(origin)
        out = _array(vec3, (model.particle_count, 1))
        samples = []
        for dz in (0.004, 0.0, 0.004):
            pose = x.copy()
            pose[9:, 2] += dz
            sc.force(_positions(pose), origin, out, dt=1 / 300, ke=1000, kd=0, mu=0.6, friction_epsilon=0.01)
            samples.append(out.to_numpy())
        forces.append(samples)
    assert not forces[0][0].any()
    assert np.linalg.norm(forces[0][1]) > 0
    np.testing.assert_allclose(*forces, rtol=2e-6, atol=2e-6)


def test_distance_bins_preserve_distant_contacts():
    """A distant pair can re-enter the force band without a new detection."""
    model = _two_sheets(height=0.012)
    topology = SelfContactTopology.from_model(model)
    x = model.particle_q
    origin = _positions(x)
    close = x.copy()
    close[9:, 2] -= 0.009
    samples = []
    lists = []
    for bins in (False, True):
        sc = SelfContact(
            topology, 1, margin=0.005, gap=0.012, standalone=True, counting=True, scatter=True, distance_bins=bins
        )
        sc.detect(origin)
        lists.append(pair_lists(sc))
        if bins:
            for kind in ("vt", "ee"):
                ends = getattr(sc.pairs, kind + "_ends").to_numpy()
                assert np.all(np.diff(ends, axis=2) >= 0)
                near = ends[:, :, 7]
                total = getattr(sc.pairs, kind + "_count").to_numpy()
                np.testing.assert_array_equal(ends[:, :, -1], total)
                assert np.all(near <= total)
                assert near.sum() < total.sum()
        out = _array(vec3, (model.particle_count, 1))
        sc.force(_positions(close), origin, out, dt=1 / 300, ke=1000, kd=0, mu=0.6, friction_epsilon=0.01)
        samples.append(out.to_numpy())
    for key in ("vt_pairs", "ee_pairs"):
        assert _pair_set(lists[0][key]) == _pair_set(lists[1][key])
    assert np.linalg.norm(samples[0]) > 0
    np.testing.assert_allclose(*samples, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("layout", ["cloth_first", "interleaved", "body_self"])
def test_joint_grid_matches_full_search(layout):
    model = _two_sheets()
    edges = model.edge_indices.copy()
    if layout == "interleaved":
        edges[[0, -1]] = edges[[-1, 0]]
    topology = SelfContactTopology.build(model.particle_q, model.tri_indices, edges)
    pos = _positions(model.particle_q)
    pairs = []
    triangles = []
    # Reference visits both orientations and uses neither the grid nor
    # the scatter row restriction. Compare the undirected pair sets.
    for scatter in (False, True):
        contact = SelfContact(
            topology,
            1,
            margin=0.005,
            gap=0.002,
            broadphase="grid" if scatter else "brute_force",
            standalone=True,
            counting=True,
            scatter=scatter,
            bilateral=True,
            cross_split=9,
            body_self_contact=layout == "body_self",
            distance_bins=scatter,
        )
        contact.detect(pos)
        result = pair_lists(contact)
        assert not result["overflow"]
        assert bool(contact.sizes.edge_grid_start) == (scatter and layout == "cloth_first")
        triangles.append(_pair_set(result["vt_pairs"]))
        pairs.append({(min(e, f), max(e, f)) for e, f in result["ee_pairs"]})
    assert pairs[0] and pairs[0] == pairs[1]
    assert triangles[0] and triangles[0] == triangles[1]
