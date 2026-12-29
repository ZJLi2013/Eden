"""Particle self-contact of the NeDO solver: vertex-triangle and edge-edge pairs, and their forces per particle.

This ports what PR 8's ``SolverNeDO`` runs for self-contact (spec 2.9): Newton 1.8.0's ``TriMeshCollisionDetector``
(``NW/gk:1518-1830``, filters ``NW/tmc:211-277``) and PR 8's ``accumulate_self_contact_force`` (``PR/K:1091-1202``),
for ``B`` environments of one model, environment last, float32. Newton's path uses no floating-point atomics.
The coupled standalone runner can specialize counted queries for unordered, symmetric scatter. That specialization
stores one copy of each edge pair and skips the reverse index. The force kernel sums with floating-point atomics.
The sorted list and bitwise repeatability guarantees below apply to the ordinary gather and per-slot paths.

Detection
---------
Vertex ``v`` pairs with triangle ``t`` when ``v`` is not a corner of ``t``, ``t`` is not in ``v``'s filter list, the
axis-aligned box of ``t`` overlaps the box ``x_v +- r`` (``r = margin + gap``), the closest point of ``t`` is closer
than ``r``, and, if ``rest_shape_contact_exclusion_radius > 0``, that distance in the rest shape is not below the
radius. Edge ``e`` pairs with edge ``f`` the same way, edges sharing a vertex excluded, with Warp's
``closest_point_edge_edge`` (:func:`func_closest_point_edge_edge`). Its last argument is compared with the squared
edge lengths: at Newton's ``edge_parallel_epsilon = 1e-5`` an edge shorter than about 3.2 mm counts as a point. The
edges are the bending edges of the model (``edge_indices[:, 2:4]``), every mesh edge once.

Filters (:func:`build_self_contact_filters`) follow Newton for ``topological_contact_filter_threshold = n >= 2``: a
vertex ignores the triangles incident to the vertices at most ``n - 1`` edges away, except its own; an edge ignores
the edges incident to the vertices at most ``n - 1`` edges away from either end, except the edges sharing one of its
own vertices. The external maps (row -> set of ignored partners) are added to those sets.

Counting mode. Ordinary gathers count pairs, reserve contiguous spans in a shared pool per environment,
then fill and sort them. Coupled scatter writes partners directly during counting. If any row exceeds its
stride, that table uses pooled spans and a second search in the affected environment. Totals include
overflow. An unrepresentable row or a span outside the pool sets the overflow bit and leaves that row
empty. Always read the partners through ``func_partner``.

Grid pair order. Each row (a vertex, or an edge) holds its partners in ascending index order, at most ``vt_capacity``
(Newton's ``particle_vertex_contact_buffer_size``, 32) or ``ee_capacity`` (``particle_edge_contact_buffer_size``,
64); ``vt_count`` / ``ee_count`` hold every pair found, so a count above the capacity marks an overflowing row, and
``overflow`` holds a bit per environment (:data:`VT_OVERFLOW`, :data:`EE_OVERFLOW`). One thread writes a row, so the
lists do not depend on the thread order. Newton fills a row in BVH traversal order and drops what does not fit: with
no overflow the two lists of a row hold the same pairs (in another order); in an overflowing row both keep
``capacity`` pairs, here the lowest partner indices and in Newton the first ones the BVH visits, so the kept sets
differ. As in Newton, an edge-edge pair appears twice, once in each edge's row, each giving the force on its own
edge's two vertices.

Broadphase. ``broadphase="grid"`` hashes every triangle and edge into a uniform grid by the centre of its box;
``"brute_force"`` tests every partner and is the grid's test oracle. The default, ``"auto"``, takes the brute force
below :data:`GRID_MIN_TRIANGLES_PER_LANE` triangles per lane of a row (see Lanes), where the grid's sort and scans
cost more than they save, and the grid from there. The cell size is fixed at construction, ``2 (r + h)`` with
``h`` the largest half extent of a triangle or edge box in the rest shape. Each detection then

1. puts each element in the cell of its box centre and finds, per environment, the largest current half extent
   ``h_b`` (integer max of the float bits, which order like the floats);
2. counting-sorts the elements by hash bucket: integer atomics count them, a prefix sum gives the bucket starts
   (on the GPU one block per array and environment, in one launch; on the CPU a scan in blocks), and each bucket's
   slice holds its elements' cells and boxes so that a query reads them contiguously;
3. visits, for each row, the cells its query box widened by ``h_b`` touches, and in each the elements whose own cell
   it is (so a hash collision cannot list an element twice).

An element within reach of a row lies in one of those cells, so the grid finds the pairs the brute force finds, and
:func:`_keep` inserts each into its row in ascending order, whatever order the threads place the bucket entries in:
the two broadphases give the same lists bit for bit. A row whose query spans more than ``SPAN_CAP`` cells along an
axis, or whose box is not finite, tests every partner instead.

Lanes. On the GPU several threads (``query_lanes``) share a row: they visit the row's candidates in the same fixed
order and each tests every ``lanes``-th. A lane claims the next slot of the row with an integer atomic and lowers
the float bits of the row's smallest distance with an integer atomic min (non-negative floats order like their
bits); the count and the smallest distance do not depend on the order of the lanes. One thread per row then sorts
the row ascending, or, when the row found more pairs than it keeps, finds them again alone with :func:`_keep`, so
that it keeps the lowest partners. The outputs are those of one lane, bit for bit, for any lane count. One lane is
the CPU's default, where the threads are few.

Forces
------
For each stored pair (spec 2.9), with ``band = self_contact_margin``, positions ``x`` (the iterate) and ``x_prev``
(the step start): the load law of :func:`func_contact_load` on the distance, friction (forces.py's
:func:`func_projected_isotropic_friction`)
on the relative displacement since the step start, and damping on approach (:func:`func_damp_collision`), as PR 8
computes them. A vertex-triangle pair writes four contributions (the vertex, then the triangle's corners) into
``vt_force[v, k, :, b]``, an edge-edge pair two (its own edge's vertices) into ``ee_force[e, k, :, b]``; a pair
outside the band writes zeros. The last loop of :meth:`SelfContact.force` then sums them per particle in a fixed order:

1. the edge-edge rows of the particle's edges (ascending edge, then slot),
2. its own vertex-triangle row (ascending slot),
3. the vertex-triangle pairs that hold one of its triangles (ascending triangle; per triangle, ascending vertex then
   slot), found through a reverse index built by a counting sort: integer atomics count and place the entries, a
   block scan gives the row starts, and a sort of each row makes the order independent of the threads.

The result ``self_contact_force[p, b]`` is term 8 of the force pass (spec 1.5); it holds every particle's sum, the
kinematic ones included, which the force pass zeroes afterwards.

Every environment reads only its own positions and writes only its own slots, so environment ``b`` alone gives the
bits it gives in a batch. The force slots take ``E * ee_capacity * 2 + V * vt_capacity * 4`` vectors per
environment (cloth_sphere: 14.4 of the 17.8 MB the self-contact and truncation hold per environment), and a quadrants
tensor holds at most 2^31 - 1 scalars. So the force has a second storage, ``gather``: no force slots, and one loop per
(particle, environment) that recomputes each contribution from its pair, with the per-slot loop's arithmetic, and sums
them in the same order, giving the same bits. It costs latency where the environments are few (its threads are the
particles, the per-slot loop's the slots) and saves the memory where they are many. ``SelfContact(force_storage=...)``
picks one at build (:data:`GATHER_MIN_THREADS`), a template of the kernels, so no step branches between them.

Every launch runs with quadrants' ``fast_math`` off (:func:`without_fast_math`), first call included, so these kernels
always compile as IEEE variants, whatever Genesis set (quadrants compiles a kernel once, with the setting of its first
call). Friction divides by the tangential slip, which amplifies an ulp of difference in
a near-parallel edge pair to a percent of the force (numbers in :func:`without_fast_math`). With IEEE rounding the
kernels give the bits of Newton's CPU build and PR 8's operation order, on the CPU and on the GPU alike.
"""

import contextlib
import dataclasses
import functools

import genesis as gs
import numpy as np
import quadrants as qd
import scipy.sparse as sp
from genesis.utils.data import ENVS, Config, Data, DataKind, Size, field
from quadrants.lang import impl

from eden.engine.solvers.nedo.collision.colliders import func_triangle_closest_point
from eden.engine.solvers.nedo.data import PARTICLES
from eden.engine.solvers.nedo.forces import (
    CONTACT_PENALTY_CUBIC,
    CONTACT_PENALTY_QUADRATIC,
    func_contact_load,
    func_projected_isotropic_friction,
    func_standalone_friction,
)

#: Bit of ``NedoSelfContactPairs.overflow`` set when a vertex row found more pairs than ``vt_capacity``.
VT_OVERFLOW = 1
#: Bit of ``NedoSelfContactPairs.overflow`` set when an edge row found more pairs than ``ee_capacity``.
EE_OVERFLOW = 2
#: Contributions of a vertex-triangle pair: the vertex, then the triangle's corners a, b, c.
VT_CORNERS = 4
#: Contributions of an edge-edge pair: its row edge's two vertices.
EE_CORNERS = 2
#: ``contact_penalty`` codes of the load law (``PR/K:609-610``).
CONTACT_PENALTY = {"cubic": CONTACT_PENALTY_CUBIC, "quadratic": CONTACT_PENALTY_QUADRATIC}

#: The model's triangles and bending edges, the entries of the filter and incidence lists, and the pairs a vertex row
#: and an edge row keep (``vt_capacity``, ``ee_capacity``).
CONTACT_TRIS = Size("contact_tris")
CONTACT_EDGES = Size("contact_edges")
VT_FILTER_ENTRIES = Size("vt_filter_entries")
EE_FILTER_ENTRIES = Size("ee_filter_entries")
PARTICLE_TRI_ENTRIES = Size("particle_tri_entries")
PARTICLE_EDGE_ENTRIES = Size("particle_edge_entries")
VT_SLOTS = Size("vt_slots")
EE_SLOTS = Size("ee_slots")
#: The hash buckets of the triangle and edge grids, and the blocks of the prefix sums.
TRI_BUCKETS = Size("tri_buckets")
EDGE_BUCKETS = Size("edge_buckets")
SCAN_BLOCKS = Size("scan_blocks")

#: Cells per axis above which a query scans every partner instead of the grid.
SPAN_CAP = 8
#: Grid coordinates are clamped to +-CELL_LIMIT cells; a query reaching beyond scans every partner.
CELL_LIMIT = 1.0e6
#: Threads of the block that scans one array of one environment on the GPU (:func:`func_scan_buckets`).
SCAN_THREADS = 1024
#: Lanes per row of the GPU detection by default (``SelfContact(query_lanes=None)``): the most, up to
#: GPU_MAX_QUERY_LANES, that keep rows x environments x lanes within the thread budget. CPU takes one. cloth_sphere
#: (9409 rows), ms, RTX 3080: at B=1 1 lane 0.52, 4 lanes 0.21, 16 lanes 0.16; at B=16 1 lane 0.65, 2 lanes 0.53,
#: 8 lanes 0.68; at B=256 1 lane 18.9, 2 lanes 19.3. two_layer (338 rows) at B=256: 2 lanes 0.29, 4 lanes 0.31.
GPU_MAX_QUERY_LANES = 16
GPU_QUERY_THREADS = 1 << 19
#: Broadphases of :class:`SelfContact`: "auto" (by mesh size), the hash grid, or every partner (the test oracle).
BROADPHASES = ("auto", "grid", "brute_force")
#: Triangles per lane from which "auto" takes the grid: a lane of the brute force tests ``triangles / lanes``
#: partners per row. Two N x N cloths 3 mm apart, detection at B=1 (grid / brute force, ms): on the CPU (one lane)
#: 64 triangles 0.15 / 0.11, 144 triangles 0.23 / 0.27, 256 triangles 0.42 / 0.66. On an RTX 3080 with 16 lanes,
#: the sheets 8 mm apart: 1024 triangles 0.11 / 0.08, 2116 triangles 0.18 / 0.17, 4096 triangles 0.42 / 0.50.
GRID_MIN_TRIANGLES_PER_LANE = 128
#: Storages of the self-contact force's pair contributions (``SelfContact(force_storage=...)``): "auto" (by the
#: gather's thread count), the per-slot force arrays, or none of them ("gather").
FORCE_STORAGES = ("auto", "per_slot", "gather")
#: The gather threads, particles x environments, from which "auto" gathers. With fewer the per-slot loop, one thread
#: per pair slot, hides the latency of the gather's serial loop over a particle's pairs; with more the gather keeps
#: the GPU full and is as fast, without the per-slot force arrays. An environment count alone does not place it: the
#: two scenes cross at different counts. Whole step, launch tracker suspended, NVIDIA L40S, median ms per step of
#: 3 repeats, gather / per_slot (Babel job 11485567): cloth_sphere (2401 particles) B=32 7.89 / 7.67 (1.029),
#: B=64 15.24 / 15.20 (1.003), B=128 29.67 / 29.99 (0.989); two_layer (98 particles) B=32 2.98 / 2.14 (1.391),
#: B=64 3.65 / 2.78 (1.313), B=128 4.79 / 4.03 (1.188), all of them below 2^14 threads. cloth_sphere at B=1 1.50 /
#: 1.18 and at B=256 60.1 / 61.1 (job 11485229). 2^18 lies above cloth_sphere's even point (B=64, 154k threads) and
#: above the 218k threads an L40S keeps resident (142 SMs x 1536): cloth_sphere gathers from 110 environments.
GATHER_MIN_THREADS = 1 << 18
#: Scalars a quadrants tensor holds at most; "auto" gathers wherever the per-slot force arrays would pass it.
TENSOR_SCALARS_MAX = 2**31 - 1

vec3 = qd.types.vector(3, qd.f32)


def ieee_kernel(kernel):
    """Guard a kernel that must compile and run without fast math: a call with quadrants' fast math on raises.

    Quadrants (1.4.0) compiles a kernel once per set of template arguments, with the fast-math setting of its first
    call, and launches that variant from then on (its cache key holds no fast-math flag). A first call outside
    :func:`without_fast_math` would leave the process with a fast-math variant that the block can no longer replace.
    With this guard every call, the first included, happens inside the block, so every variant is IEEE.
    """
    name = getattr(kernel, "__name__", repr(kernel))

    @functools.wraps(kernel)
    def guarded(*args, **kwargs):
        if impl.current_cfg().fast_math:
            raise RuntimeError(
                f"Self-contact kernel '{name}' was called with quadrants' fast_math on. It must compile without fast "
                "math, and quadrants compiles a kernel once, with the setting of its first call, so a fast-math call "
                "would fix that variant for the rest of the process.\n"
                "Fix: call it through SelfContact / Truncation, or inside `with without_fast_math():` "
                "(eden.engine.solvers.nedo.collision.self_contact).\n"
                "Not a fix: turning fast_math off for the whole run, which changes the arithmetic of every other "
                "kernel."
            )
        return kernel(*args, **kwargs)

    guarded.ieee = True
    return guarded


# ----------------------------------------------------------------------------------------------------------------
# Host side: filters and incidence
# ----------------------------------------------------------------------------------------------------------------


def _csr_from_rows(rows: list[np.ndarray] | list[set], count: int) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(count + 1, dtype=np.int32)
    offsets[1:] = np.cumsum([len(row) for row in rows])
    values = np.zeros(int(offsets[-1]), dtype=np.int32)
    for i, row in enumerate(rows):
        values[offsets[i] : offsets[i + 1]] = np.sort(np.fromiter(row, dtype=np.int64, count=len(row)))
    return values, offsets


def _binary(matrix: sp.spmatrix) -> sp.csr_matrix:
    matrix = sp.csr_matrix(matrix)
    matrix.data[:] = 1
    matrix.eliminate_zeros()
    return matrix


def _check_external_map(name: str, mapping: dict | None, rows: int, partners: int, what: str) -> None:
    if mapping is None:
        return
    for row, partner_set in mapping.items():
        if not 0 <= int(row) < rows:
            raise ValueError(
                f"'{name}' has the key {row}: keys must be {what} indices in [0, {rows}).\n"
                f"Fix: give each key as the index of a {what} of the model."
            )
        bad = [int(p) for p in partner_set if not 0 <= int(p) < partners]
        if bad:
            raise ValueError(
                f"'{name}[{row}]' holds {bad[:10]}: partners must be indices in [0, {partners}).\n"
                "Fix: list the partners by their index in the model's triangle or edge arrays."
            )


def build_self_contact_filters(
    tri_indices: np.ndarray,
    edge_indices: np.ndarray,
    particle_count: int,
    threshold: int,
    external_vertex_triangle_map: dict[int, set[int]] | None = None,
    external_edge_edge_map: dict[int, set[int]] | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """The filter lists of Newton's ``TriMeshCollisionDetector`` (``NW/tmc:211-277``, ``425-444``, ``762-840``).

    Args:
        tri_indices: (T, 3) triangle corners.
        edge_indices: (E, 4) bending edges ``(o0, o1, v0, v1)``; ``v0 - v1`` is the edge.
        particle_count: number of particles.
        threshold: ``topological_contact_filter_threshold``; below 2 no topological filter.
        external_vertex_triangle_map: vertex -> triangles it ignores, added to its list.
        external_edge_edge_map: edge -> edges it ignores, added to its list.

    Returns
    -------
        ``(vt_list, vt_offsets, ee_list, ee_offsets)``: per vertex its ignored triangles, per edge its ignored edges,
        each row ascending (int32 CSR). A side is None when Newton builds no list for it, which has the same effect as
        empty rows. Newton builds neither side for a model without triangles.
    """
    tri_indices = np.asarray(tri_indices, dtype=np.int64).reshape(-1, 3)
    edge_indices = np.asarray(edge_indices, dtype=np.int64).reshape(-1, 4)
    tri_count, edge_count = len(tri_indices), len(edge_indices)
    _check_external_map(
        "external_vertex_triangle_map", external_vertex_triangle_map, particle_count, tri_count, "vertex"
    )
    _check_external_map("external_edge_edge_map", external_edge_edge_map, edge_count, edge_count, "edge")
    if tri_count == 0:
        return None, None, None, None
    topological = threshold >= 2 and edge_count > 0
    vt_rows = ee_rows = None
    if topological:
        ends = edge_indices[:, 2:4]
        ones = np.ones(edge_count)
        adjacency = _binary(sp.coo_matrix((ones, (ends[:, 0], ends[:, 1])), shape=(particle_count, particle_count)))
        adjacency = _binary(adjacency + adjacency.T)
        if threshold == 2:
            ring = adjacency
        else:
            # vertices at most threshold - 1 edges away, the vertex itself excluded (Newton's leq_n_ring_vertices)
            step = _binary(adjacency + sp.identity(particle_count, format="csr"))
            ring = sp.identity(particle_count, format="csr")
            for _ in range(threshold - 1):
                ring = _binary(ring @ step)
            ring = ring.tolil()
            ring.setdiag(0)
            ring = _binary(ring)
        tri_incidence = _binary(
            sp.coo_matrix(
                (np.ones(3 * tri_count), (tri_indices.ravel(), np.repeat(np.arange(tri_count), 3))),
                shape=(particle_count, tri_count),
            )
        )
        reach = _binary(ring @ tri_incidence).tolil()
        own = tri_incidence.tolil()
        vt_rows = [set(reach.rows[v]) - set(own.rows[v]) for v in range(particle_count)]
        edge_incidence = _binary(
            sp.coo_matrix(
                (np.ones(2 * edge_count), (ends.ravel(), np.repeat(np.arange(edge_count), 2))),
                shape=(particle_count, edge_count),
            )
        )
        select = _binary(
            sp.coo_matrix(
                (np.ones(2 * edge_count), (np.repeat(np.arange(edge_count), 2), ends.ravel())),
                shape=(edge_count, particle_count),
            )
        )
        near = (select @ ring).tolil()
        own_edges = _binary(select @ edge_incidence).tolil()
        incident = edge_incidence.tocsr()
        ee_rows = []
        for e in range(edge_count):
            neighbours = [n for n in near.rows[e] if n != ends[e, 0] and n != ends[e, 1]]
            row = set(np.unique(incident[neighbours].indices).tolist()) if neighbours else set()
            ee_rows.append(row - set(own_edges.rows[e]))
    if external_vertex_triangle_map is not None:
        vt_rows = vt_rows if vt_rows is not None else [set() for _ in range(particle_count)]
        for v, partners in external_vertex_triangle_map.items():
            vt_rows[int(v)].update(int(p) for p in partners)
    if external_edge_edge_map is not None:
        ee_rows = ee_rows if ee_rows is not None else [set() for _ in range(edge_count)]
        for e, partners in external_edge_edge_map.items():
            ee_rows[int(e)].update(int(p) for p in partners)
    vt_list, vt_offsets = _csr_from_rows(vt_rows, particle_count) if vt_rows is not None else (None, None)
    ee_list, ee_offsets = _csr_from_rows(ee_rows, edge_count) if ee_rows is not None else (None, None)
    return vt_list, vt_offsets, ee_list, ee_offsets


def _incidence(indices: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Per particle, the codes ``element * arity + corner`` of the elements it is a corner of, ascending (CSR)."""
    codes = np.arange(indices.size, dtype=np.int64)
    particles = indices.ravel()
    order = np.lexsort((codes, particles))
    offsets = np.zeros(count + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(np.bincount(particles, minlength=count))
    return codes[order].astype(np.int32), offsets


@dataclasses.dataclass(frozen=True)
class SelfContactTopology:
    """What self-contact reads of the model, on the host: element corners, filter lists, incidence and rest shape.

    ``particle_tris`` / ``particle_edges`` list, per particle, ``t * 3 + corner`` of its triangles and
    ``e * 2 + end`` of its edges, ascending (CSR by ``*_offsets``). Filter lists are those of
    :func:`build_self_contact_filters`, empty rows when Newton builds none.
    """

    particle_count: int
    tri_indices: np.ndarray
    edge_vertices: np.ndarray
    rest_pos: np.ndarray
    vt_filter: np.ndarray
    vt_filter_offsets: np.ndarray
    ee_filter: np.ndarray
    ee_filter_offsets: np.ndarray
    particle_tris: np.ndarray
    particle_tris_offsets: np.ndarray
    particle_edges: np.ndarray
    particle_edges_offsets: np.ndarray

    @property
    def tri_count(self) -> int:
        return len(self.tri_indices)

    @property
    def edge_count(self) -> int:
        return len(self.edge_vertices)

    @classmethod
    def build(
        cls,
        rest_pos: np.ndarray,
        tri_indices: np.ndarray,
        edge_indices: np.ndarray,
        *,
        threshold: int = 2,
        external_vertex_triangle_map: dict[int, set[int]] | None = None,
        external_edge_edge_map: dict[int, set[int]] | None = None,
    ) -> "SelfContactTopology":
        """The topology of a model's particles (``rest_pos``, Newton's ``model.particle_q``), triangles and bending
        edges (``(o0, o1, v0, v1)`` rows), with the filters of ``threshold`` and the external maps.
        """
        rest_pos = np.ascontiguousarray(np.asarray(rest_pos, dtype=np.float32).reshape(-1, 3))
        count = len(rest_pos)
        tri_indices = np.ascontiguousarray(np.asarray(tri_indices, dtype=np.int32).reshape(-1, 3))
        edge_indices = np.asarray(edge_indices, dtype=np.int32).reshape(-1, 4)
        for name, array in (("tri_indices", tri_indices), ("edge_indices[:, 2:4]", edge_indices[:, 2:4])):
            if array.size and (array.min() < 0 or array.max() >= count):
                raise ValueError(
                    f"'{name}' holds indices from {int(array.min())} to {int(array.max())}; the model has {count} "
                    "particles.\nFix: build the self-contact topology from the arrays of one NedoModel."
                )
        vt_list, vt_offsets, ee_list, ee_offsets = build_self_contact_filters(
            tri_indices, edge_indices, count, threshold, external_vertex_triangle_map, external_edge_edge_map
        )
        if vt_list is None:
            vt_list, vt_offsets = np.zeros(0, np.int32), np.zeros(count + 1, np.int32)
        if ee_list is None:
            ee_list, ee_offsets = np.zeros(0, np.int32), np.zeros(len(edge_indices) + 1, np.int32)
        edge_vertices = np.ascontiguousarray(edge_indices[:, 2:4])
        particle_tris, particle_tris_offsets = _incidence(tri_indices, count)
        particle_edges, particle_edges_offsets = _incidence(edge_vertices, count)
        return cls(
            particle_count=count,
            tri_indices=tri_indices,
            edge_vertices=edge_vertices,
            rest_pos=rest_pos,
            vt_filter=vt_list,
            vt_filter_offsets=vt_offsets,
            ee_filter=ee_list,
            ee_filter_offsets=ee_offsets,
            particle_tris=particle_tris,
            particle_tris_offsets=particle_tris_offsets,
            particle_edges=particle_edges,
            particle_edges_offsets=particle_edges_offsets,
        )

    @classmethod
    def from_model(cls, model, **filters) -> "SelfContactTopology":
        """The topology of a :class:`eden.engine.solvers.nedo.model.NedoModel` (rest shape ``model.particle_q``)."""
        return cls.build(model.particle_q, model.tri_indices, model.edge_indices, **filters)


# ----------------------------------------------------------------------------------------------------------------
# Quadrants structs
# ----------------------------------------------------------------------------------------------------------------


# Four high bits of a nonnegative i32 hold the bin only during detection.
DISTANCE_BINS = 16
_PARTNER_BITS = 27
PARTNER_MASK = (1 << _PARTNER_BITS) - 1
_BIN_THREADS = 64
_BIN_CACHE = 512


class SelfContactSizes(Config):
    """Compile-time sizes of the self-contact kernels; every top-level loop is bounded by them."""

    particles: int
    tris: int
    edges: int
    envs: int
    counting: bool
    vt_lanes: int
    ee_lanes: int
    ee_rows: int
    edge_grid_start: int
    vt_stride: int
    ee_stride: int
    vt_capacity: int
    ee_capacity: int
    exclusion: bool
    grid: bool
    tri_buckets: int
    edge_buckets: int
    lanes: int
    simt_scan: bool
    gather: bool
    clear_rows: int
    tri_scan_block: int
    tri_scan_blocks: int
    edge_scan_block: int
    edge_scan_blocks: int
    rev_scan_block: int
    rev_scan_blocks: int
    span_cap: int = SPAN_CAP
    cross_split: int = 0
    bilateral: bool = False
    standalone: bool = False
    scatter: bool = False
    # Static configs store integers. Zero disables distance partitioning.
    bin_um: int = 0
    levels: int = 1
    body_self_contact: bool = False
    surface_only: bool = False


class NedoSelfContactTopology(Data, kind=DataKind.CONSTANT):
    """
    :class:`SelfContactTopology` on the device.

    `tri_indices` and `edge_vertices` are the corners of each triangle and the two vertices of each bending edge,
    `rest_pos` the rest shape of the exclusion radius. Vertex `v` ignores the triangles
    `vt_filter[vt_filter_offsets[v]:vt_filter_offsets[v + 1]]` and edge `e` the edges of its `ee_filter` row, each row
    ascending. Particle `p` is corner `c % 3` of triangle `c // 3` for each `c` of its `particle_tris` row, and end
    `c % 2` of edge `c // 2` for each `c` of its `particle_edges` row.
    """

    tri_indices: qd.Tensor = field(qd.i32, shape=(CONTACT_TRIS, 3))
    edge_vertices: qd.Tensor = field(qd.i32, shape=(CONTACT_EDGES, 2))
    rest_pos: qd.Tensor = field((qd.f32, 3), shape=(PARTICLES,))
    vt_filter: qd.Tensor = field(qd.i32, shape=(VT_FILTER_ENTRIES,))
    vt_filter_offsets: qd.Tensor = field(qd.i32, shape=(PARTICLES + 1,))
    ee_filter: qd.Tensor = field(qd.i32, shape=(EE_FILTER_ENTRIES,))
    ee_filter_offsets: qd.Tensor = field(qd.i32, shape=(CONTACT_EDGES + 1,))
    particle_tris: qd.Tensor = field(qd.i32, shape=(PARTICLE_TRI_ENTRIES,))
    particle_tris_offsets: qd.Tensor = field(qd.i32, shape=(PARTICLES + 1,))
    particle_edges: qd.Tensor = field(qd.i32, shape=(PARTICLE_EDGE_ENTRIES,))
    particle_edges_offsets: qd.Tensor = field(qd.i32, shape=(PARTICLES + 1,))


#: Genesis' message when a pair-slot array of NedoSelfContactPairs passes 2^31 - 1 scalars, a quadrants tensor's limit.
SLOT_OVERSIZE_HINT = (
    "The pair-slot arrays hold a fixed number of slots per environment (edges x ee_capacity, particles x vt_capacity; "
    "the force slots 2 and 4 vectors per slot), and a quadrants tensor holds at most 2^31 - 1 scalars, so "
    "n_envs x slots per environment must stay below it. Fix: fewer environments, or a lower "
    "NedoOptions.edge_contact_buffer_size / vertex_contact_buffer_size (each slot dropped from a full row lets a "
    "pair through). Not a fix: a wider index type; Genesis refuses the allocation before any kernel runs."
)


class NedoSelfContactPairs(Data, kind=DataKind.SCRATCH):
    """
    The pairs of the last detection and their force contributions, per environment.

    On the grid path, `vt_tri[v, k, b]` is the
    `k`-th triangle of vertex `v` (`k < min(vt_count[v, b], vt_capacity)`), `ee_edge[e, k, b]` the `k`-th edge of edge
    `e`; the counts hold every pair found, kept and dropped. `vt_min_dist` / `ee_min_dist` are Newton's smallest
    distance of each row's pairs (the query radius when it has none). `overflow` holds :data:`VT_OVERFLOW` /
    :data:`EE_OVERFLOW` per environment. `tri_rev` is the reverse index of the vertex-triangle pairs by triangle: the
    entries `v * vt_capacity + k` of triangle `t` are `tri_rev[tri_rev_offsets[t, b]:tri_rev_offsets[t + 1, b], b]`,
    ascending (`tri_rev_count` is the scratch of its counting sort). `vt_force[v, k, c, b]` is the force of pair
    `(v, k)` on the vertex (`c = 0`) and on the triangle's corners (`c = 1, 2, 3`), `ee_force[e, k, c, b]` the force
    of pair `(e, k)` on the ends of edge `e`. Counting mode flattens each table, uses the offsets for
    addressing and stores the number of retained pairs in each count.

    The grid: `tri_cell[t, b]` is the cell of triangle `t`'s box centre and `tri_extent_bits[b]` the float bits of the
    largest half extent of a triangle box; the triangles of hash bucket `k` are
    `tri_bucket_items[tri_bucket_offsets[k, b]:tri_bucket_offsets[k + 1, b], b]`, in no particular order
    (`tri_bucket_count` is the scratch of their counting sort), and `tri_sorted_cell` / `tri_sorted_lower` /
    `tri_sorted_upper` hold the cell and box of the triangle at each of those positions, so that a query reads a
    bucket's boxes contiguously. The `edge_*` arrays hold the same for the edges.
    `scan_sums` holds the block sums of :func:`func_block_scan`. With several lanes per row, `vt_min_bits` /
    `ee_min_bits` hold the float bits of each row's smallest distance while the lanes lower it.
    """

    vt_offset: qd.Tensor = field(qd.i32, shape=(PARTICLES, ENVS))
    ee_offset: qd.Tensor = field(qd.i32, shape=(CONTACT_EDGES, ENVS))
    # A dense row requires repacking its entire table, independently per environment.
    vt_repack: qd.Tensor = field(qd.i32, shape=(ENVS,))
    ee_repack: qd.Tensor = field(qd.i32, shape=(ENVS,))
    vt_total: qd.Tensor = field(qd.i32, shape=(ENVS,))
    ee_total: qd.Tensor = field(qd.i32, shape=(ENVS,))
    # Per-projection bounds for the coupled DAT broad phase. The fourth
    # components hold the maximum squared motion and coordinate scale.
    dat_lower: qd.Tensor = field((qd.f32, 4), shape=(CONTACT_EDGES, ENVS))
    dat_upper: qd.Tensor = field((qd.f32, 4), shape=(CONTACT_EDGES, ENVS))
    tri_lower: qd.Tensor = field((qd.f32, 4), shape=(CONTACT_TRIS, ENVS))
    tri_upper: qd.Tensor = field((qd.f32, 4), shape=(CONTACT_TRIS, ENVS))
    vt_tri: qd.Tensor = field(qd.i32, shape=(PARTICLES, VT_SLOTS, ENVS), oversize_hint=SLOT_OVERSIZE_HINT)
    vt_ends: qd.Tensor = field(qd.i32, shape=(PARTICLES, ENVS, DISTANCE_BINS))
    vt_count: qd.Tensor = field(qd.i32, shape=(PARTICLES, ENVS))
    vt_min_dist: qd.Tensor = field(qd.f32, shape=(PARTICLES, ENVS))
    vt_min_bits: qd.Tensor = field(qd.i32, shape=(PARTICLES, ENVS))
    ee_edge: qd.Tensor = field(qd.i32, shape=(CONTACT_EDGES, EE_SLOTS, ENVS), oversize_hint=SLOT_OVERSIZE_HINT)
    ee_ends: qd.Tensor = field(qd.i32, shape=(CONTACT_EDGES, ENVS, DISTANCE_BINS))
    ee_count: qd.Tensor = field(qd.i32, shape=(CONTACT_EDGES, ENVS))
    ee_min_dist: qd.Tensor = field(qd.f32, shape=(CONTACT_EDGES, ENVS))
    ee_min_bits: qd.Tensor = field(qd.i32, shape=(CONTACT_EDGES, ENVS))
    overflow: qd.Tensor = field(qd.i32, shape=(ENVS,))
    tri_rev_count: qd.Tensor = field(qd.i32, shape=(CONTACT_TRIS, ENVS))
    tri_rev_offsets: qd.Tensor = field(qd.i32, shape=(CONTACT_TRIS + 1, ENVS))
    tri_rev: qd.Tensor = field(qd.i32, shape=(PARTICLES * VT_SLOTS, ENVS))
    vt_force: qd.Tensor = field(
        (qd.f32, 3), shape=(PARTICLES, VT_SLOTS, VT_CORNERS, ENVS), oversize_hint=SLOT_OVERSIZE_HINT
    )
    ee_force: qd.Tensor = field(
        (qd.f32, 3), shape=(CONTACT_EDGES, EE_SLOTS, EE_CORNERS, ENVS), oversize_hint=SLOT_OVERSIZE_HINT
    )
    tri_cell: qd.Tensor = field((qd.i32, 3), shape=(CONTACT_TRIS, ENVS))
    tri_extent_bits: qd.Tensor = field(qd.i32, shape=(ENVS,))
    tri_bucket_count: qd.Tensor = field(qd.i32, shape=(TRI_BUCKETS, ENVS))
    tri_bucket_offsets: qd.Tensor = field(qd.i32, shape=(TRI_BUCKETS + 1, ENVS))
    tri_bucket_items: qd.Tensor = field(qd.i32, shape=(CONTACT_TRIS, ENVS))
    tri_sorted_cell: qd.Tensor = field((qd.i32, 3), shape=(CONTACT_TRIS, ENVS))
    tri_sorted_lower: qd.Tensor = field((qd.f32, 3), shape=(CONTACT_TRIS, ENVS))
    tri_sorted_upper: qd.Tensor = field((qd.f32, 3), shape=(CONTACT_TRIS, ENVS))
    edge_cell: qd.Tensor = field((qd.i32, 3), shape=(CONTACT_EDGES, ENVS))
    edge_extent_bits: qd.Tensor = field(qd.i32, shape=(ENVS,))
    edge_bucket_count: qd.Tensor = field(qd.i32, shape=(EDGE_BUCKETS, ENVS))
    edge_bucket_offsets: qd.Tensor = field(qd.i32, shape=(EDGE_BUCKETS + 1, ENVS))
    edge_bucket_items: qd.Tensor = field(qd.i32, shape=(CONTACT_EDGES, ENVS))
    edge_sorted_cell: qd.Tensor = field((qd.i32, 3), shape=(CONTACT_EDGES, ENVS))
    edge_sorted_lower: qd.Tensor = field((qd.f32, 3), shape=(CONTACT_EDGES, ENVS))
    edge_sorted_upper: qd.Tensor = field((qd.f32, 3), shape=(CONTACT_EDGES, ENVS))
    scan_sums: qd.Tensor = field(qd.i32, shape=(SCAN_BLOCKS, ENVS))


def _array(dtype, shape, values: np.ndarray | None = None) -> qd.Tensor:
    """A quadrants array of Genesis' backend; a zero size becomes one unused entry."""
    shape = tuple(max(int(n), 1) for n in shape)
    array = qd.tensor(dtype, shape, backend=qd.Backend.NDARRAY if gs.use_ndarray else qd.Backend.FIELD)
    if values is not None and np.asarray(values).size:
        values = np.ascontiguousarray(values)
        if values.shape != shape:
            padded = np.zeros(shape + values.shape[len(shape) :] if values.ndim > len(shape) else shape, values.dtype)
            padded[tuple(slice(0, n) for n in values.shape)] = values
            values = padded
        array.from_numpy(values)
    return array


# ----------------------------------------------------------------------------------------------------------------
# Geometry: Newton's and Warp's functions, operation for operation
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_standalone_closest_point(a, b, c, p):
    """Plane projection followed by clamped edge projections, including collapsed faces."""
    ab, ac = b - a, c - a
    normal = ab.cross(ac)
    area2 = normal.norm_sqr()
    closest = a
    bary = qd.Vector([1.0, 0.0, 0.0])
    inside = False
    if area2 > 0.0:
        v = (p - a).cross(ac).dot(normal) / area2
        w = ab.cross(p - a).dot(normal) / area2
        u = 1.0 - v - w
        if qd.min(u, v, w) >= 0.0:
            inside = True
            bary = qd.Vector([u, v, w])
            closest = a + v * ab + w * ac
    if not inside:
        best = (p - a).norm_sqr()
        vertices = qd.Matrix.rows([a, b, c])
        for i in qd.static(range(3)):
            j = qd.static((i + 1) % 3)
            start = vertices[i, :]
            edge = vertices[j, :] - start
            length2 = edge.norm_sqr()
            if length2 > 0.0:
                t = qd.min(1.0, qd.max(0.0, (p - start).dot(edge) / length2))
                point = start + t * edge
                distance = (p - point).norm_sqr()
                if distance < best:
                    best = distance
                    closest = point
                    bary = qd.Vector.zero(qd.f32, 3)
                    bary[i] = 1.0 - t
                    bary[j] = t
    return closest, bary


@qd.func
def _two_prod_f32(x, y):
    """Exact product ``x * y = p + err`` in pure float32 via Veltkamp-Dekker splitting (no ``f64``)."""
    split = qd.f32(4097.0)
    p = x * y
    cx = split * x
    hx = cx - (cx - x)
    lx = x - hx
    cy = split * y
    hy = cy - (cy - y)
    ly = y - hy
    err = ((hx * hy - p) + hx * ly + lx * hy) + lx * ly
    return p, err


@qd.func
def func_diff_product(a, b, c, d):
    """``a * b - c * d`` as Warp's ``diff_product`` computes it (``warp/native/intersect.h:334-341``): two fused
    multiply-adds, emulated in float64 on CPU for bit-parity and via pure float32 Dekker splitting on GPU backends
    (avoiding ``f64``, which Metal/SPIR-V lacks and consumer CUDA GPUs run at 1/64 throughput).
    """
    out = qd.f32(0.0)
    if qd.static(gs.backend == gs.cpu):
        cd = c * d
        diff = qd.cast(qd.cast(a, qd.f64) * qd.cast(b, qd.f64) - qd.cast(cd, qd.f64), qd.f32)
        error = qd.cast(qd.cast(cd, qd.f64) - qd.cast(c, qd.f64) * qd.cast(d, qd.f64), qd.f32)
        out = diff + error
    else:
        ab, err_ab = _two_prod_f32(a, b)
        cd, err_cd = _two_prod_f32(c, d)
        out = (ab - cd) + (err_ab - err_cd)
    return out


@qd.func
def func_closest_point_edge_edge(p1, q1, p2, q2, epsilon):
    """``(s, t, distance)`` of the closest points ``p1 + s (q1 - p1)`` and ``p2 + t (q2 - p2)`` of two segments,
    Warp 1.19's ``closest_point_edge_edge`` (``warp/native/intersect.h:1138-1198``).

    ``epsilon`` is compared with the squared edge lengths: an edge with ``|q - p|^2 <= epsilon`` is a point. Edges
    with ``a e - b^2 <= 0`` (parallel to float32 rounding) take ``s = 0`` before ``t`` corrects it.
    """
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = d1.dot(d1)
    e = d2.dot(d2)
    f = d2.dot(r)
    s = qd.f32(0.0)
    t = qd.f32(0.0)
    degen1 = a <= epsilon
    degen2 = e <= epsilon
    if degen1 and degen2:
        s = qd.f32(0.0)
    elif degen1:
        t = qd.min(qd.max(qd.f32(0.0), f / e), qd.f32(1.0))
    elif degen2:
        s = qd.min(qd.max(qd.f32(0.0), -d1.dot(r) / a), qd.f32(1.0))
    else:
        c = d1.dot(r)
        b = d1.dot(d2)
        denom = func_diff_product(a, e, b, b)
        s_init = qd.f32(0.0)
        if denom > qd.f32(0.0):
            num = func_diff_product(b, f, c, e)
            s_init = qd.min(qd.max(qd.f32(0.0), num / denom), qd.f32(1.0))
        t_init = (b * s_init + f) / e
        if t_init < qd.f32(0.0):
            s = qd.min(qd.max(qd.f32(0.0), -c / a), qd.f32(1.0))
        elif t_init > qd.f32(1.0):
            s = qd.min(qd.max(qd.f32(0.0), (b - c) / a), qd.f32(1.0))
            t = qd.f32(1.0)
        else:
            s = s_init
            t = t_init
    c1 = p1 + s * d1
    c2 = p2 + t * d2
    dist = qd.sqrt((c2 - c1).norm_sqr())
    return s, t, dist


# ----------------------------------------------------------------------------------------------------------------
# Force laws: PR 8's functions, operation for operation; the load and friction laws are forces.py's (spec 9.1)
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_damp_collision(gap_rate, weight, n, kd):
    """Damping of a contact on approach (``damp_collision``, ``NW/pk:888-902``): ``-kd * gap_rate * weight * n``
    when ``gap_rate < -1e-6``, else zero.
    """
    force = qd.Vector([qd.f32(0.0), qd.f32(0.0), qd.f32(0.0)], dt=qd.f32)
    if gap_rate < -qd.f32(1.0e-6):
        force = -kd * gap_rate * weight * n
    return force


@qd.func
def func_self_contact_pair_force(contact_penalty, dis, band, n, dx, ke, mu, eps_u, dt):
    """``(load n + friction, gap rate)`` of a self-contact pair (``nedo_self_contact_force``, ``PR/K:1094-1105``)."""
    load = func_contact_load(contact_penalty, dis, band, ke)
    force = load * n + func_projected_isotropic_friction(mu, load, n, dx, eps_u)
    return force, n.dot(dx) / dt


# ----------------------------------------------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def _in_sorted(values: qd.template(), start, end, key):
    """Whether ``key`` is in the ascending ``values[start:end]`` (binary search, as Newton's filter test)."""
    lo = start
    hi = end
    while lo < hi:
        mid = (lo + hi) // 2
        if values[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    found = False
    if lo < end:
        found = values[lo] == key
    return found


@qd.func
def _boxes_apart(lower, upper, other_lower, other_upper):
    """Whether two axis-aligned boxes do not overlap (Warp's ``intersect_aabb_aabb`` negated: touching overlaps)."""
    return (
        lower[0] > other_upper[0]
        or lower[1] > other_upper[1]
        or lower[2] > other_upper[2]
        or other_lower[0] > upper[0]
        or other_lower[1] > upper[1]
        or other_lower[2] > upper[2]
    )


@qd.func
def _tag_partner(partner, lower, upper, other_lower, other_upper, split):
    # Snapshot AABB separation is a lower bound even for nearly parallel edges.
    # Reserve the extent and floating-point terms of truncation._swept_overlap.
    gap = qd.max(lower - other_upper, other_lower - upper).max()
    extent = (upper - lower).max() + (other_upper - other_lower).max()
    scale = qd.max(qd.max(upper, other_upper), -qd.min(lower, other_lower)).max()
    safe = qd.max(0.0, gap - 0.012 * extent - 0.0001 * qd.max(1.0, scale))
    bucket = qd.cast(qd.min(safe / split, float(DISTANCE_BINS - 1)), qd.i32)
    return partner | (bucket << _PARTNER_BITS)


@qd.func
def func_distance_bin(distance, bin_um: qd.template()):
    # Saturate before converting to integer. An unbounded pass supplies infinity.
    return qd.cast(qd.min(distance / (bin_um * 1e-6), float(DISTANCE_BINS - 1)), qd.i32)


@qd.func
def _vt_pair(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pos: qd.template(),
    v,
    b,
    t,
    x,
    lower,
    upper,
    radius,
    exclusion_radius,
):
    """Whether triangle ``t`` pairs with vertex ``v`` at ``x`` (box ``lower``/``upper``), and their distance."""
    encoded = t
    hit = False
    dist = radius
    i0 = topology.tri_indices[t, 0]
    i1 = topology.tri_indices[t, 1]
    i2 = topology.tri_indices[t, 2]
    allowed = True
    if qd.static(sizes.cross_split > 0):
        allowed = (v < sizes.cross_split) != (i0 < sizes.cross_split)
        if qd.static(sizes.body_self_contact):
            allowed = allowed or (v >= sizes.cross_split and i0 >= sizes.cross_split)
    if qd.static(sizes.surface_only):
        allowed = allowed and topology.particle_tris_offsets[v] != topology.particle_tris_offsets[v + 1]
    if allowed and v != i0 and v != i1 and v != i2:
        u1 = pos[i0, b]
        u2 = pos[i1, b]
        u3 = pos[i2, b]
        # Nested, not `and`: quadrants evaluates both operands, and the filter search costs a loop
        if not _boxes_apart(lower, upper, qd.min(qd.min(u1, u2), u3), qd.max(qd.max(u1, u2), u3)):  # noqa: SIM102
            if not _in_sorted(topology.vt_filter, topology.vt_filter_offsets[v], topology.vt_filter_offsets[v + 1], t):
                closest, _bary = func_triangle_closest_point(u1, u2, u3, x)
                d = qd.sqrt((closest - x).norm_sqr())
                excluded = False
                if qd.static(sizes.exclusion):
                    closest_ref, _bary_ref = func_triangle_closest_point(
                        topology.rest_pos[i0], topology.rest_pos[i1], topology.rest_pos[i2], topology.rest_pos[v]
                    )
                    excluded = qd.sqrt((closest_ref - topology.rest_pos[v]).norm_sqr()) < exclusion_radius
                if not excluded and d < radius:
                    hit = True
                    dist = d
                    if qd.static(sizes.bin_um > 0):
                        encoded = _tag_partner(
                            t, x, x, qd.min(qd.min(u1, u2), u3), qd.max(qd.max(u1, u2), u3), sizes.bin_um * 1e-6
                        )
    return hit, dist, encoded


@qd.func
def _ee_pair(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pos: qd.template(),
    e,
    b,
    f,
    pa0,
    pa1,
    lower,
    upper,
    radius,
    exclusion_radius,
    edge_parallel_epsilon,
):
    """Whether edge ``f`` pairs with edge ``e`` (ends ``pa0``, ``pa1``, box ``lower``/``upper``), and their distance."""
    encoded = f
    hit = False
    dist = radius
    a0 = topology.edge_vertices[e, 0]
    a1 = topology.edge_vertices[e, 1]
    b0 = topology.edge_vertices[f, 0]
    b1 = topology.edge_vertices[f, 1]
    allowed = True
    if qd.static(sizes.cross_split > 0):
        allowed = (a0 < sizes.cross_split) != (b0 < sizes.cross_split)
        if qd.static(sizes.body_self_contact):
            allowed = allowed or (a0 >= sizes.cross_split and b0 >= sizes.cross_split)
    if qd.static(sizes.scatter):
        allowed = allowed and e < f
    if allowed and a0 != b0 and a0 != b1 and a1 != b0 and a1 != b1:
        pb0 = pos[b0, b]
        pb1 = pos[b1, b]
        # Nested, not `and`: quadrants evaluates both operands, and the filter search costs a loop
        if not _boxes_apart(lower, upper, qd.min(pb0, pb1), qd.max(pb0, pb1)):  # noqa: SIM102
            if not _in_sorted(topology.ee_filter, topology.ee_filter_offsets[e], topology.ee_filter_offsets[e + 1], f):
                u, v, w, z = pa0, pa1, pb0, pb1
                if qd.static(sizes.bilateral or sizes.standalone):  # noqa: SIM102 - specialize the common one-sided path
                    if e > f:
                        u, v, w, z = pb0, pb1, pa0, pa1
                _s, _t, d = func_closest_point_edge_edge(u, v, w, z, edge_parallel_epsilon)
                excluded = False
                if qd.static(sizes.exclusion):
                    _s_ref, _t_ref, d_ref = func_closest_point_edge_edge(
                        topology.rest_pos[a0],
                        topology.rest_pos[a1],
                        topology.rest_pos[b0],
                        topology.rest_pos[b1],
                        edge_parallel_epsilon,
                    )
                    excluded = d_ref < exclusion_radius
                if not excluded and d < radius:
                    hit = True
                    dist = d
                    if qd.static(sizes.bin_um > 0):
                        encoded = _tag_partner(
                            f,
                            qd.min(pa0, pa1),
                            qd.max(pa0, pa1),
                            qd.min(pb0, pb1),
                            qd.max(pb0, pb1),
                            sizes.bin_um * 1e-6,
                        )
    return hit, dist, encoded


@qd.func
def _keep(row: qd.template(), r, b, count, partner, capacity: qd.template()):
    """Insert ``partner`` into the ascending row ``row[r, :, b]``, which holds ``min(count, capacity)`` partners,
    keeping the ``capacity`` lowest. The result does not depend on the order in which partners arrive.
    """
    j = qd.min(count, capacity)
    insert = True
    if count >= capacity:
        j = capacity - 1
        insert = partner < row[r, j, b]
    if insert:
        while j > 0 and row[r, j - 1, b] > partner:
            row[r, j, b] = row[r, j - 1, b]
            j -= 1
        row[r, j, b] = partner


@qd.func
def func_partner(
    table: qd.template(), offsets: qd.template(), stride: qd.template(), counting: qd.template(), row, k, b
):
    r, j = row, k
    if qd.static(counting):
        index = offsets[row, b] + k
        r, j = index // stride, index % stride
    return table[r, j, b]


@qd.func
def _emit(
    table: qd.template(),
    offsets: qd.template(),
    counts: qd.template(),
    bits: qd.template(),
    stride: qd.template(),
    counting: qd.template(),
    refill: qd.template(),
    direct: qd.template(),
    repack: qd.template(),
    row,
    b,
    partner,
    distance,
):
    # During counting, unordered rows can keep their first-pass hits. A
    # single row exceeding its stride triggers a pooled refill for this table.
    if qd.static(counting):
        if qd.static(refill):
            if offsets[row, b] >= 0:
                index = offsets[row, b] + qd.atomic_add(counts[row, b], 1)
                table[index // stride, index % stride, b] = partner
        else:
            slot = qd.atomic_add(counts[row, b], 1)
            if qd.static(direct):
                if slot < stride:
                    table[row, slot, b] = partner
                elif slot == stride:
                    qd.atomic_max(repack[b], 1)
            qd.atomic_min(bits[row, b], qd.bit_cast(distance, qd.i32))
    else:
        _claim(table, counts, bits, row, b, partner, distance, stride)


@qd.func
def _reserve(
    counts: qd.template(),
    offsets: qd.template(),
    total: qd.template(),
    repack: qd.template(),
    direct: qd.template(),
    stride: qd.template(),
    overflow: qd.template(),
    errno: qd.template(),
    limit: qd.template(),
    capacity: qd.template(),
    flag: qd.template(),
    error,
    row,
    b,
):
    # Reserve a disjoint span for each row. Its physical order is irrelevant to the sorted gather.
    n = counts[row, b]
    start = qd.atomic_add(total[b], n)
    if direct and repack[b] == 0:
        offsets[row, b] = row * stride
    else:
        offsets[row, b] = start
        if n > limit or start + n > capacity:
            offsets[row, b] = -1
            qd.atomic_or(overflow[b], flag)
            qd.atomic_or(errno[b], error)
        counts[row, b] = 0


@qd.func
def _sort_span(table: qd.template(), offsets: qd.template(), stride: qd.template(), r, b, n):
    first = offsets[r, b]
    for i in range(first + 1, first + n):
        key = table[i // stride, i % stride, b]
        j = i
        while j > first:
            prev = table[(j - 1) // stride, (j - 1) % stride, b]
            if prev <= key:
                break
            table[j // stride, j % stride, b] = prev
            j -= 1
        table[j // stride, j % stride, b] = key


@qd.func
def _claim(
    row: qd.template(), counts: qd.template(), min_bits: qd.template(), r, b, partner, d, capacity: qd.template()
):
    """A lane's pair ``(r, partner)`` at distance ``d``: an integer atomic claims the next slot of row ``r`` (unused
    past the capacity), and an integer atomic min lowers the float bits of its smallest distance, which order like
    the non-negative floats.
    """
    slot = qd.atomic_add(counts[r, b], 1)
    if slot < capacity:
        row[r, slot, b] = partner
    qd.atomic_min(min_bits[r, b], qd.bit_cast(d, qd.i32))


@qd.func
def _sort_row(row: qd.template(), r, b, n):
    """Insertion sort of ``row[r, :n, b]``, ascending."""
    for i in range(1, n):
        key = row[r, i, b]
        j = i - 1
        while j >= 0 and row[r, j, b] > key:
            row[r, j + 1, b] = row[r, j, b]
            j -= 1
        row[r, j + 1, b] = key


@qd.func
def _search_boxes(sizes: qd.template(), lo, hi, radius, extent_bits, inv_cell):
    extent = qd.bit_cast(extent_bits, qd.f32)
    reach = radius * qd.f32(1.0001) + extent * qd.f32(1.0001)
    if qd.static(sizes.levels == 2):
        reach = 2.0 * radius * qd.f32(1.0001)
    first, last, ok = _query_cells(lo, hi, reach, inv_cell, sizes.span_cap)
    coarse_first, coarse_last = first, last
    if qd.static(sizes.levels == 2):
        coarse_first, coarse_last, valid = _query_cells(
            lo, hi, (radius + extent) * qd.f32(1.0001), inv_cell * 0.25, sizes.span_cap
        )
        # Fall back once for the whole query if either level exceeds the span cap.
        ok = ok and valid
    return first, last, coarse_first, coarse_last, ok


@qd.func
def _record_pair(
    sizes: qd.template(),
    pairs: NedoSelfContactPairs,
    vt: qd.template(),
    lanes: qd.template(),
    refill: qd.template(),
    row,
    b,
    partner,
    encoded,
    distance,
    count,
    min_dist,
):
    """Use the same ordering, capacity and distance rules for grid hits and exhaustive scans."""
    if qd.static(lanes == 1):
        if qd.static(vt):
            _keep(pairs.vt_tri, row, b, count, partner, sizes.vt_capacity)
        else:
            _keep(pairs.ee_edge, row, b, count, partner, sizes.ee_capacity)
        count += 1
        min_dist = qd.min(min_dist, distance)
    elif qd.static(vt):
        _emit(
            pairs.vt_tri, pairs.vt_offset, pairs.vt_count, pairs.vt_min_bits, sizes.vt_stride,
            sizes.counting, refill, sizes.scatter, pairs.vt_repack, row, b, encoded, distance,
        )  # fmt: skip
    else:
        _emit(
            pairs.ee_edge, pairs.ee_offset, pairs.ee_count, pairs.ee_min_bits, sizes.ee_stride,
            sizes.counting, refill, sizes.scatter, pairs.ee_repack, row, b, encoded, distance,
        )  # fmt: skip
    return count, min_dist


@qd.func
def _vt_row(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    pos: qd.template(),
    v,
    b,
    lane,
    lanes: qd.template(),
    query_radius,
    exclusion_radius,
    inv_cell,
    refill: qd.template() = False,
):
    """The vertex-triangle pairs of vertex ``v`` that lane ``lane`` of ``lanes`` tests: of the partners the query
    visits, in its fixed order, every ``lanes``-th from the ``lane``-th. With one lane each pair goes into the row
    in ascending order (:func:`_keep`) and the call returns the count and the smallest distance; with several it is
    :func:`_claim`-ed, and the row is sorted afterwards (:func:`func_detect_pairs`).
    """
    x = pos[v, b]
    lower = qd.Vector([x[0] - query_radius, x[1] - query_radius, x[2] - query_radius], dt=qd.f32)
    upper = qd.Vector([x[0] + query_radius, x[1] + query_radius, x[2] + query_radius], dt=qd.f32)
    count = 0
    min_dist = query_radius
    scan_all = True
    if qd.static(sizes.grid):
        lo, hi, coarse_lo, coarse_hi, ok = _search_boxes(sizes, x, x, query_radius, pairs.tri_extent_bits[b], inv_cell)
        if ok:
            scan_all = False
            # Visit index of the first entry of the next bucket, over the buckets of the query in its order
            seen = 0
            for level in qd.static(range(sizes.levels)):
                if qd.static(level == 1):
                    lo, hi = coarse_lo, coarse_hi
                for cx in range(lo[0], hi[0] + 1):
                    tag = cx * sizes.levels + level
                    if qd.static(sizes.cross_split > 0 and not sizes.body_self_contact and sizes.scatter):
                        # Only visit triangles from the opposite surface.
                        tag = 2 * tag + qd.cast(v < sizes.cross_split, qd.i32)
                    for cy in range(lo[1], hi[1] + 1):
                        for cz in range(lo[2], hi[2] + 1):
                            k = _bucket_of(qd.Vector([tag, cy, cz], dt=qd.i32), sizes.tri_buckets - 1)
                            start = pairs.tri_bucket_offsets[k, b]
                            end = pairs.tri_bucket_offsets[k + 1, b]
                            j = start + (lane + lanes - seen % lanes) % lanes
                            seen += end - start
                            while j < end:
                                cell = pairs.tri_sorted_cell[j, b]
                                if (
                                    cell[0] == tag
                                    and cell[1] == cy
                                    and cell[2] == cz
                                    and not _boxes_apart(
                                        lower, upper, pairs.tri_sorted_lower[j, b], pairs.tri_sorted_upper[j, b]
                                    )
                                ):
                                    t = pairs.tri_bucket_items[j, b]
                                    hit, d, encoded = _vt_pair(
                                        sizes, topology, pos, v, b, t, x, lower, upper, query_radius, exclusion_radius
                                    )
                                    if hit:
                                        count, min_dist = _record_pair(
                                            sizes, pairs, True, lanes, refill, v, b, t, encoded, d, count, min_dist,
                                        )  # fmt: skip
                                j += lanes
    if scan_all:
        t = lane
        while t < sizes.tris:
            hit, d, encoded = _vt_pair(sizes, topology, pos, v, b, t, x, lower, upper, query_radius, exclusion_radius)
            if hit:
                count, min_dist = _record_pair(
                    sizes, pairs, True, lanes, refill, v, b, t, encoded, d, count, min_dist,
                )  # fmt: skip
            t += lanes
    return count, min_dist


@qd.func
def _ee_row(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    pos: qd.template(),
    e,
    b,
    lane,
    lanes: qd.template(),
    query_radius,
    exclusion_radius,
    edge_parallel_epsilon,
    inv_cell,
    refill: qd.template() = False,
):
    """The edge-edge pairs of edge ``e`` that lane ``lane`` of ``lanes`` tests; see :func:`_vt_row`."""
    pa0 = pos[topology.edge_vertices[e, 0], b]
    pa1 = pos[topology.edge_vertices[e, 1], b]
    box_lower = qd.min(pa0, pa1)
    box_upper = qd.max(pa0, pa1)
    lower = qd.Vector(
        [box_lower[0] - query_radius, box_lower[1] - query_radius, box_lower[2] - query_radius], dt=qd.f32
    )
    upper = qd.Vector(
        [box_upper[0] + query_radius, box_upper[1] + query_radius, box_upper[2] + query_radius], dt=qd.f32
    )
    count = 0
    min_dist = query_radius
    scan_all = True
    if qd.static(sizes.grid):
        lo, hi, coarse_lo, coarse_hi, ok = _search_boxes(
            sizes, box_lower, box_upper, query_radius, pairs.edge_extent_bits[b], inv_cell
        )
        if ok:
            scan_all = False
            seen = 0
            for level in qd.static(range(sizes.levels)):
                if qd.static(level == 1):
                    lo, hi = coarse_lo, coarse_hi
                for cx in range(lo[0], hi[0] + 1):
                    tag = cx * sizes.levels + level
                    for cy in range(lo[1], hi[1] + 1):
                        for cz in range(lo[2], hi[2] + 1):
                            k = _bucket_of(qd.Vector([tag, cy, cz], dt=qd.i32), sizes.edge_buckets - 1)
                            start = pairs.edge_bucket_offsets[k, b]
                            end = pairs.edge_bucket_offsets[k + 1, b]
                            j = start + (lane + lanes - seen % lanes) % lanes
                            seen += end - start
                            while j < end:
                                cell = pairs.edge_sorted_cell[j, b]
                                if (
                                    cell[0] == tag
                                    and cell[1] == cy
                                    and cell[2] == cz
                                    and not _boxes_apart(
                                        lower, upper, pairs.edge_sorted_lower[j, b], pairs.edge_sorted_upper[j, b]
                                    )
                                ):
                                    f = pairs.edge_bucket_items[j, b]
                                    hit, d, encoded = _ee_pair(
                                        sizes,
                                        topology,
                                        pos,
                                        e,
                                        b,
                                        f,
                                        pa0,
                                        pa1,
                                        lower,
                                        upper,
                                        query_radius,
                                        exclusion_radius,
                                        edge_parallel_epsilon,
                                    )
                                    if hit:
                                        count, min_dist = _record_pair(
                                            sizes, pairs, False, lanes, refill, e, b, f, encoded, d, count, min_dist,
                                        )  # fmt: skip
                                j += lanes
    if scan_all:
        f = lane
        while f < sizes.edges:
            hit, d, encoded = _ee_pair(
                sizes,
                topology,
                pos,
                e,
                b,
                f,
                pa0,
                pa1,
                lower,
                upper,
                query_radius,
                exclusion_radius,
                edge_parallel_epsilon,
            )
            if hit:
                count, min_dist = _record_pair(
                    sizes, pairs, False, lanes, refill, e, b, f, encoded, d, count, min_dist,
                )  # fmt: skip
            f += lanes
    return count, min_dist


@qd.func
def _cell_of(p, inv_cell):
    """The grid cell of point ``p`` (coordinates clamped to +-CELL_LIMIT)."""
    cell = qd.Vector([0, 0, 0], dt=qd.i32)
    for i in qd.static(range(3)):
        scaled = qd.min(qd.max(p[i] * inv_cell, -qd.f32(CELL_LIMIT)), qd.f32(CELL_LIMIT))
        cell[i] = qd.cast(qd.floor(scaled), qd.i32)
    return cell


@qd.func
def _bucket_of(cell, mask: qd.template()):
    """Hash bucket of a cell: the usual three-prime spatial hash in wrapping uint32 arithmetic."""
    h = (
        (qd.cast(cell[0], qd.u32) * qd.u32(73856093))
        ^ (qd.cast(cell[1], qd.u32) * qd.u32(19349663))
        ^ (qd.cast(cell[2], qd.u32) * qd.u32(83492791))
    )
    return qd.cast(h & qd.u32(mask), qd.i32)


@qd.func
def _query_cells(lower, upper, reach, inv_cell, span_cap: qd.template()):
    """The cells ``[lo, hi]`` covering the box ``lower``/``upper`` widened by ``reach`` (and a few ulps of the
    coordinates), and whether the grid can serve the query: False for a non-finite box or a span above ``span_cap``
    cells on an axis, where the caller scans every partner instead.
    """
    lo = qd.Vector([0, 0, 0], dt=qd.i32)
    hi = qd.Vector([0, 0, 0], dt=qd.i32)
    ok = True
    for i in qd.static(range(3)):
        pad_lo = reach + qd.abs(lower[i]) * qd.f32(1.0e-6) + qd.f32(1.0e-9)
        pad_hi = reach + qd.abs(upper[i]) * qd.f32(1.0e-6) + qd.f32(1.0e-9)
        a = (lower[i] - pad_lo) * inv_cell
        c = (upper[i] + pad_hi) * inv_cell
        # Comparisons with NaN are false, so a non-finite box takes the scan
        if a > -qd.f32(CELL_LIMIT) and c < qd.f32(CELL_LIMIT):
            lo[i] = qd.cast(qd.floor(a), qd.i32)
            hi[i] = qd.cast(qd.floor(c), qd.i32)
            if hi[i] - lo[i] + 1 > span_cap:
                ok = False
        else:
            ok = False
    return lo, hi, ok


@qd.func
def _env_active(masked: qd.template(), active_envs: qd.template(), b):
    """Whether environment ``b`` runs in this pass (always True when ``masked`` is False)."""
    active = True
    if qd.static(masked):
        active = active_envs[b] != 0
    return active


@qd.func
def func_block_scan(
    n: qd.template(),
    blocks: qd.template(),
    block: qd.template(),
    envs: qd.template(),
    counts: qd.template(),
    offsets: qd.template(),
    block_sums: qd.template(),
    masked: qd.template() = False,
    active_envs: qd.template() = None,
):
    """Exclusive prefix sum per environment of ``counts[:n, b]`` into ``offsets[:n + 1, b]``, in blocks of ``block``
    entries (one thread per block, then one per environment over the block sums), and ``counts`` set to zero for the
    placement that follows. Integer sums, so the order of the threads does not matter.
    """
    for k, b in qd.ndrange(blocks, envs):
        if _env_active(masked, active_envs, b):
            s = 0
            for i in range(k * block, qd.min((k + 1) * block, n)):
                s += counts[i, b]
            block_sums[k, b] = s
    for b in range(envs):
        if _env_active(masked, active_envs, b):
            s = 0
            for k in range(blocks):
                c = block_sums[k, b]
                block_sums[k, b] = s
                s += c
            offsets[n, b] = s
    for k, b in qd.ndrange(blocks, envs):
        if _env_active(masked, active_envs, b):
            s = block_sums[k, b]
            for i in range(k * block, qd.min((k + 1) * block, n)):
                offsets[i, b] = s
                s += counts[i, b]
                counts[i, b] = 0


@qd.func
def _block_exclusive_scan(counts: qd.template(), offsets: qd.template(), n: qd.template(), b, tid):
    """Exclusive prefix sum of ``counts[:n, b]`` into ``offsets[:n + 1, b]`` by the :data:`SCAN_THREADS` threads of
    one GPU block (``tid`` the thread's index in it): each sums a run of consecutive entries, a block scan of the
    sums gives the runs' starts, and each writes its run's offsets, zeroing ``counts``. Integer sums, so the result
    does not depend on the threads' order.
    """
    run = (n + SCAN_THREADS - 1) // SCAN_THREADS
    first = tid * run
    total = 0
    for i in range(run):
        if first + i < n:
            total += counts[first + i, b]
    prefix = qd.simt.block.exclusive_add(total, SCAN_THREADS, qd.i32)
    for i in range(run):
        if first + i < n:
            c = counts[first + i, b]
            offsets[first + i, b] = prefix
            prefix += c
            counts[first + i, b] = 0
    if tid == SCAN_THREADS - 1:
        offsets[n, b] = prefix


SCAN_TILE = 256


@qd.func
def _tiled_scan(
    counts: qd.template(),
    offsets: qd.template(),
    sums: qd.template(),
    n: qd.template(),
    masked: qd.template(),
    active: qd.template(),
):
    """Single-scene CUDA scan. Adjacent lanes read adjacent cells, even for large grids.

    Use one block per tile, then scan the tile totals in one block. All
    threads participate in each block scan, including the padded tail.
    """
    tiles = qd.static((n + SCAN_TILE - 1) // SCAN_TILE)
    qd.loop_config(block_dim=SCAN_TILE)
    for i in range(tiles * SCAN_TILE):
        if _env_active(masked, active, 0):
            count = 0
            if i < n:
                count = counts[i, 0]
                counts[i, 0] = 0
            prefix = qd.simt.block.exclusive_add(count, SCAN_TILE, qd.i32)
            if i < n:
                offsets[i, 0] = prefix
            if i % SCAN_TILE == SCAN_TILE - 1:
                sums[i // SCAN_TILE, 0] = prefix + count
    qd.loop_config(block_dim=SCAN_THREADS)
    for t in range(SCAN_THREADS):
        if _env_active(masked, active, 0):
            count = 0
            if t < tiles:
                count = sums[t, 0]
            prefix = qd.simt.block.exclusive_add(count, SCAN_THREADS, qd.i32)
            if t < tiles:
                sums[t, 0] = prefix
            if t == SCAN_THREADS - 1:
                offsets[n, 0] = prefix + count
    for i in range(n):
        if _env_active(masked, active, 0):
            offsets[i, 0] += sums[i // SCAN_TILE, 0]


@qd.func
def func_scan_buckets(
    sizes: qd.template(),
    pairs: NedoSelfContactPairs,
    masked: qd.template() = False,
    active_envs: qd.template() = None,
):
    """Scan large standalone grids in tiles. Keep one block per array for batched scenes."""
    if qd.static(
        sizes.standalone
        and sizes.envs == 1
        and 32768 <= max(sizes.tri_buckets, sizes.edge_buckets) <= SCAN_TILE * SCAN_THREADS
    ):
        _tiled_scan(
            pairs.tri_bucket_count, pairs.tri_bucket_offsets, pairs.scan_sums, sizes.tri_buckets, masked, active_envs
        )
        _tiled_scan(
            pairs.edge_bucket_count, pairs.edge_bucket_offsets, pairs.scan_sums, sizes.edge_buckets, masked, active_envs
        )
    else:
        qd.loop_config(block_dim=SCAN_THREADS)
        for i in range(2 * sizes.envs * SCAN_THREADS):
            tid = i % SCAN_THREADS
            block = i // SCAN_THREADS
            b = block // 2
            # Every thread of a block takes the same branch, so the block barriers of the scan see all of them
            if _env_active(masked, active_envs, b):
                if block % 2 == 0:
                    _block_exclusive_scan(pairs.tri_bucket_count, pairs.tri_bucket_offsets, sizes.tri_buckets, b, tid)
                else:
                    _block_exclusive_scan(
                        pairs.edge_bucket_count, pairs.edge_bucket_offsets, sizes.edge_buckets, b, tid
                    )


@qd.func
def func_scan_reverse_index(
    sizes: qd.template(),
    pairs: NedoSelfContactPairs,
    masked: qd.template() = False,
    active_envs: qd.template() = None,
):
    """The row starts of the reverse index, one GPU block per environment."""
    qd.loop_config(block_dim=SCAN_THREADS)
    for i in range(sizes.envs * SCAN_THREADS):
        b = i // SCAN_THREADS
        if _env_active(masked, active_envs, b):
            _block_exclusive_scan(pairs.tri_rev_count, pairs.tri_rev_offsets, sizes.tris, b, i % SCAN_THREADS)


@qd.func
def func_detect_prepare(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    pos: qd.template(),
    query_radius: qd.template(),
    inv_cell: qd.template(),
    masked: qd.template() = False,
    active_envs: qd.template() = None,
):
    """Clear what detection accumulates into (overflow bits, counts, smallest-distance bits, the counts of the
    reverse index), then, for the grid, the cell of every triangle's and edge's box centre, the bucket counts, and
    per environment the largest half extent of a triangle box and of an edge box (integer max of the float bits,
    which order like the floats). Two launches; each loop covers several arrays.
    """
    for i, b in qd.ndrange(sizes.clear_rows, sizes.envs):
        if _env_active(masked, active_envs, b):
            if i == 0:
                pairs.overflow[b] = 0
                pairs.vt_total[b] = 0
                pairs.vt_repack[b] = 0
                pairs.ee_total[b] = 0
                pairs.ee_repack[b] = 0
                pairs.tri_extent_bits[b] = 0
                pairs.edge_extent_bits[b] = 0
            if qd.static(not sizes.scatter):  # noqa: SIM102 -- omit the unused scatter array at compile time
                if i < sizes.tris:
                    pairs.tri_rev_count[i, b] = 0
            if qd.static(sizes.grid):
                if i < sizes.tri_buckets:
                    pairs.tri_bucket_count[i, b] = 0
                if i < sizes.edge_buckets:
                    pairs.edge_bucket_count[i, b] = 0
            if qd.static(sizes.lanes > 1):
                if i < sizes.particles:
                    pairs.vt_count[i, b] = 0
                    pairs.vt_min_bits[i, b] = qd.bit_cast(query_radius, qd.i32)
                if i < sizes.edges:
                    pairs.ee_count[i, b] = 0
                    pairs.ee_min_bits[i, b] = qd.bit_cast(query_radius, qd.i32)

    if qd.static(sizes.grid):
        for i, b in qd.ndrange(sizes.tris + sizes.edges - sizes.edge_grid_start, sizes.envs):
            if _env_active(masked, active_envs, b):
                lower = qd.Vector([qd.f32(0.0), qd.f32(0.0), qd.f32(0.0)], dt=qd.f32)
                upper = lower
                if i < sizes.tris:
                    u1 = pos[topology.tri_indices[i, 0], b]
                    u2 = pos[topology.tri_indices[i, 1], b]
                    u3 = pos[topology.tri_indices[i, 2], b]
                    lower = qd.min(qd.min(u1, u2), u3)
                    upper = qd.max(qd.max(u1, u2), u3)
                else:
                    p0 = pos[topology.edge_vertices[i - sizes.tris + sizes.edge_grid_start, 0], b]
                    p1 = pos[topology.edge_vertices[i - sizes.tris + sizes.edge_grid_start, 1], b]
                    lower = qd.min(p0, p1)
                    upper = qd.max(p0, p1)
                half = (upper - lower) * qd.f32(0.5)
                cell = _cell_of((lower + upper) * qd.f32(0.5), inv_cell)
                largest = qd.max(qd.max(half[0], half[1]), half[2])
                extent = qd.bit_cast(largest, qd.i32)
                if qd.static(sizes.levels == 2):
                    # Tag the x coordinate with the level. Both grids then share
                    # the same hash, scans and storage without duplicate entries.
                    level = qd.cast(largest > query_radius, qd.i32)
                    if level == 1:
                        cell = _cell_of((lower + upper) * qd.f32(0.5), inv_cell * 0.25)
                    cell[0] = 2 * cell[0] + level
                if i < sizes.tris:
                    if qd.static(sizes.cross_split > 0 and not sizes.body_self_contact and sizes.scatter):
                        cell[0] = 2 * cell[0] + qd.cast(topology.tri_indices[i, 0] >= sizes.cross_split, qd.i32)
                    pairs.tri_cell[i, b] = cell
                    qd.atomic_add(pairs.tri_bucket_count[_bucket_of(cell, sizes.tri_buckets - 1), b], 1)
                    qd.atomic_max(pairs.tri_extent_bits[b], extent)
                else:
                    pairs.edge_cell[i - sizes.tris + sizes.edge_grid_start, b] = cell
                    qd.atomic_add(pairs.edge_bucket_count[_bucket_of(cell, sizes.edge_buckets - 1), b], 1)
                    qd.atomic_max(pairs.edge_extent_bits[b], extent)


@qd.func
def _bin_rows(
    rows: qd.template(),
    envs: qd.template(),
    stride: qd.template(),
    gpu: qd.template(),
    offsets: qd.template(),
    counts: qd.template(),
    table: qd.template(),
    ends: qd.template(),
    masked: qd.template(),
    active: qd.template(),
):
    """Group the final direct or pooled spans. Only ordinary ids leave this pass."""
    if qd.static(gpu):
        # Each block owns one row. All branches enclosing a barrier are uniform.
        qd.loop_config(block_dim=_BIN_THREADS)
        for index in range(rows * envs * _BIN_THREADS):
            tid = index % _BIN_THREADS
            row = index // _BIN_THREADS // envs
            b = index // _BIN_THREADS % envs
            if _env_active(masked, active, b):
                start = offsets[row, b]
                count = counts[row, b]
                if count <= _BIN_CACHE:
                    cache = qd.simt.block.SharedArray((_BIN_CACHE,), qd.i32)
                    hist = qd.simt.block.SharedArray((DISTANCE_BINS,), qd.i32)
                    if tid < DISTANCE_BINS:
                        hist[tid] = 0
                    qd.simt.block.sync()
                    k = tid
                    while k < count:
                        slot = start + k
                        code = table[slot // stride, slot % stride, b]
                        cache[k] = code
                        qd.atomic_add(hist[code >> _PARTNER_BITS], 1)
                        k += _BIN_THREADS
                    qd.simt.block.sync()
                    if tid == 0:
                        total = 0
                        for j in qd.static(range(DISTANCE_BINS)):
                            n = hist[j]
                            hist[j] = total
                            total += n
                            ends[row, b, j] = total
                    qd.simt.block.sync()
                    k = tid
                    while k < count:
                        code = cache[k]
                        dst = start + qd.atomic_add(hist[code >> _PARTNER_BITS], 1)
                        table[dst // stride, dst % stride, b] = code & PARTNER_MASK
                        k += _BIN_THREADS
                    # A block can process another row. Neither warp may clear
                    # the histogram while the other is still scattering.
                    qd.simt.block.sync()
                else:
                    # Dense pooled rows stay intact and are visited in full.
                    if tid < DISTANCE_BINS:
                        ends[row, b, tid] = count
                    k = tid
                    while k < count:
                        slot = start + k
                        table[slot // stride, slot % stride, b] = table[slot // stride, slot % stride, b] & PARTNER_MASK
                        k += _BIN_THREADS
    else:
        for row, b in qd.ndrange(rows, envs):
            if _env_active(masked, active, b):
                count = counts[row, b]
                start = offsets[row, b]
                _sort_span(table, offsets, stride, row, b, count)
                boundary = 0
                for k in range(count):
                    slot = start + k
                    code = table[slot // stride, slot % stride, b]
                    while boundary < (code >> _PARTNER_BITS):
                        ends[row, b, boundary] = k
                        boundary += 1
                    table[slot // stride, slot % stride, b] = code & PARTNER_MASK
                for j in range(boundary, DISTANCE_BINS):
                    ends[row, b, j] = count


@qd.func
def func_detect_pairs(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    pos: qd.template(),
    query_radius: qd.template(),
    exclusion_radius: qd.template(),
    edge_parallel_epsilon: qd.template(),
    inv_cell: qd.template(),
    errno: qd.template(),
    vt_error: qd.template(),
    ee_error: qd.template(),
    masked: qd.template() = False,
    active_envs: qd.template() = None,
):
    """Vertex-triangle and edge-edge pairs of every row, partners ascending (see the module docstring), through the
    grid of :func:`func_detect_prepare` (``sizes.grid``) or over every partner, then the counts of the reverse
    index.

    With one lane per row (``sizes.lanes``, the CPU), a thread finds a row's pairs and keeps them in order. With
    several, the lanes of a row share its partners and claim slots by integer atomics, then one thread per row
    sorts the row; a row that found more pairs than it keeps is found again by that thread alone, as with one lane,
    so that it keeps the lowest partners. The lists, counts and distances are the same bits either way.
    """
    if qd.static(sizes.grid):
        for i, b in qd.ndrange(sizes.tris + sizes.edges - sizes.edge_grid_start, sizes.envs):
            if _env_active(masked, active_envs, b):
                if i < sizes.tris:
                    cell = pairs.tri_cell[i, b]
                    k = _bucket_of(cell, sizes.tri_buckets - 1)
                    j = pairs.tri_bucket_offsets[k, b] + qd.atomic_add(pairs.tri_bucket_count[k, b], 1)
                    u1 = pos[topology.tri_indices[i, 0], b]
                    u2 = pos[topology.tri_indices[i, 1], b]
                    u3 = pos[topology.tri_indices[i, 2], b]
                    pairs.tri_bucket_items[j, b] = i
                    pairs.tri_sorted_cell[j, b] = cell
                    pairs.tri_sorted_lower[j, b] = qd.min(qd.min(u1, u2), u3)
                    pairs.tri_sorted_upper[j, b] = qd.max(qd.max(u1, u2), u3)
                else:
                    e = i - sizes.tris + sizes.edge_grid_start
                    cell = pairs.edge_cell[e, b]
                    k = _bucket_of(cell, sizes.edge_buckets - 1)
                    j = pairs.edge_bucket_offsets[k, b] + qd.atomic_add(pairs.edge_bucket_count[k, b], 1)
                    p0 = pos[topology.edge_vertices[e, 0], b]
                    p1 = pos[topology.edge_vertices[e, 1], b]
                    pairs.edge_bucket_items[j, b] = e
                    pairs.edge_sorted_cell[j, b] = cell
                    pairs.edge_sorted_lower[j, b] = qd.min(p0, p1)
                    pairs.edge_sorted_upper[j, b] = qd.max(p0, p1)

    if qd.static(sizes.lanes > 1):
        for i, lane, b in qd.ndrange(sizes.particles + sizes.ee_rows, sizes.lanes, sizes.envs):
            if _env_active(masked, active_envs, b):
                if i < sizes.particles:
                    _vt_row(
                        sizes, topology, pairs, pos, i, b, lane, sizes.lanes, query_radius, exclusion_radius, inv_cell
                    )
                else:
                    _ee_row(
                        sizes,
                        topology,
                        pairs,
                        pos,
                        i - sizes.particles,
                        b,
                        lane,
                        sizes.lanes,
                        query_radius,
                        exclusion_radius,
                        edge_parallel_epsilon,
                        inv_cell,
                    )

    if qd.static(sizes.counting):
        for i, b in qd.ndrange(sizes.particles + sizes.edges, sizes.envs):
            if _env_active(masked, active_envs, b):
                if i < sizes.particles:
                    _reserve(
                        pairs.vt_count,
                        pairs.vt_offset,
                        pairs.vt_total,
                        pairs.vt_repack,
                        sizes.scatter,
                        sizes.vt_stride,
                        pairs.overflow,
                        errno,
                        sizes.vt_capacity,
                        sizes.particles * sizes.vt_stride,
                        VT_OVERFLOW,
                        vt_error,
                        i,
                        b,
                    )
                else:
                    _reserve(
                        pairs.ee_count,
                        pairs.ee_offset,
                        pairs.ee_total,
                        pairs.ee_repack,
                        sizes.scatter,
                        sizes.ee_stride,
                        pairs.overflow,
                        errno,
                        sizes.ee_capacity,
                        sizes.edges * sizes.ee_stride,
                        EE_OVERFLOW,
                        ee_error,
                        i - sizes.particles,
                        b,
                    )
        if qd.static(sizes.lanes > 1):
            for i, lane, b in qd.ndrange(sizes.particles + sizes.ee_rows, sizes.lanes, sizes.envs):
                if _env_active(masked, active_envs, b):
                    if i < sizes.particles:
                        if not sizes.scatter or pairs.vt_repack[b] != 0:
                            _vt_row(
                                sizes,
                                topology,
                                pairs,
                                pos,
                                i,
                                b,
                                lane,
                                sizes.lanes,
                                query_radius,
                                exclusion_radius,
                                inv_cell,
                                True,
                            )
                    else:
                        if not sizes.scatter or pairs.ee_repack[b] != 0:
                            _ee_row(
                                sizes,
                                topology,
                                pairs,
                                pos,
                                i - sizes.particles,
                                b,
                                lane,
                                sizes.lanes,
                                query_radius,
                                exclusion_radius,
                                edge_parallel_epsilon,
                                inv_cell,
                                True,
                            )

    for i, b in qd.ndrange(sizes.particles + sizes.edges, sizes.envs):
        if _env_active(masked, active_envs, b):
            if i < sizes.particles:
                v = i
                count = 0
                min_dist = query_radius
                if qd.static(sizes.lanes == 1):
                    count, min_dist = _vt_row(
                        sizes, topology, pairs, pos, v, b, 0, 1, query_radius, exclusion_radius, inv_cell
                    )
                else:
                    count = pairs.vt_count[v, b]
                    min_dist = qd.bit_cast(pairs.vt_min_bits[v, b], qd.f32)
                    if count > sizes.vt_capacity:
                        count, min_dist = _vt_row(
                            sizes, topology, pairs, pos, v, b, 0, 1, query_radius, exclusion_radius, inv_cell
                        )
                    else:
                        if qd.static(sizes.counting and not sizes.scatter):
                            _sort_span(pairs.vt_tri, pairs.vt_offset, sizes.vt_stride, v, b, count)
                        elif qd.static(not sizes.counting):
                            _sort_row(pairs.vt_tri, v, b, count)
                if count > sizes.vt_capacity:
                    qd.atomic_or(pairs.overflow[b], VT_OVERFLOW)
                    qd.atomic_or(errno[b], vt_error)
                pairs.vt_count[v, b] = count
                pairs.vt_min_dist[v, b] = min_dist
                # Counts of the reverse index (vertex-triangle pairs by triangle), scanned next
                if qd.static(not sizes.scatter):
                    for k in range(qd.min(count, sizes.vt_capacity)):
                        qd.atomic_add(
                            pairs.tri_rev_count[
                                func_partner(pairs.vt_tri, pairs.vt_offset, sizes.vt_stride, sizes.counting, v, k, b), b
                            ],
                            1,
                        )
            else:
                e = i - sizes.particles
                count = 0
                min_dist = query_radius
                if qd.static(sizes.lanes == 1):
                    count, min_dist = _ee_row(
                        sizes,
                        topology,
                        pairs,
                        pos,
                        e,
                        b,
                        0,
                        1,
                        query_radius,
                        exclusion_radius,
                        edge_parallel_epsilon,
                        inv_cell,
                    )
                else:
                    count = pairs.ee_count[e, b]
                    min_dist = qd.bit_cast(pairs.ee_min_bits[e, b], qd.f32)
                    if count > sizes.ee_capacity:
                        count, min_dist = _ee_row(
                            sizes,
                            topology,
                            pairs,
                            pos,
                            e,
                            b,
                            0,
                            1,
                            query_radius,
                            exclusion_radius,
                            edge_parallel_epsilon,
                            inv_cell,
                        )
                    else:
                        if qd.static(sizes.counting and not sizes.scatter):
                            _sort_span(pairs.ee_edge, pairs.ee_offset, sizes.ee_stride, e, b, count)
                        elif qd.static(not sizes.counting):
                            _sort_row(pairs.ee_edge, e, b, count)
                if count > sizes.ee_capacity:
                    qd.atomic_or(pairs.overflow[b], EE_OVERFLOW)
                    qd.atomic_or(errno[b], ee_error)
                pairs.ee_count[e, b] = count
                pairs.ee_min_dist[e, b] = min_dist

    if qd.static(sizes.bin_um > 0):
        _bin_rows(
            sizes.particles,
            sizes.envs,
            sizes.vt_stride,
            sizes.simt_scan,
            pairs.vt_offset,
            pairs.vt_count,
            pairs.vt_tri,
            pairs.vt_ends,
            masked,
            active_envs,
        )
        _bin_rows(
            sizes.edges,
            sizes.envs,
            sizes.ee_stride,
            sizes.simt_scan,
            pairs.ee_offset,
            pairs.ee_count,
            pairs.ee_edge,
            pairs.ee_ends,
            masked,
            active_envs,
        )


@qd.func
def func_build_reverse_index(
    sizes: qd.template(),
    pairs: NedoSelfContactPairs,
    masked: qd.template() = False,
    active_envs: qd.template() = None,
):
    """Reverse index of the vertex-triangle pairs by triangle, after the scan of the counts: place, then sort each
    triangle's entries so that their order does not depend on the threads.
    """
    for v, lane, b in qd.ndrange(sizes.particles, sizes.vt_lanes, sizes.envs):
        if _env_active(masked, active_envs, b):
            k = lane
            while k < qd.min(pairs.vt_count[v, b], sizes.vt_capacity):
                t = func_partner(pairs.vt_tri, pairs.vt_offset, sizes.vt_stride, sizes.counting, v, k, b)
                slot = qd.atomic_add(pairs.tri_rev_count[t, b], 1)
                pairs.tri_rev[pairs.tri_rev_offsets[t, b] + slot, b] = v * sizes.vt_capacity + k
                k += sizes.vt_lanes
    for t, b in qd.ndrange(sizes.tris, sizes.envs):
        if _env_active(masked, active_envs, b):
            start = pairs.tri_rev_offsets[t, b]
            end = pairs.tri_rev_offsets[t + 1, b]
            for i in range(start + 1, end):
                key = pairs.tri_rev[i, b]
                j = i - 1
                while j >= start and pairs.tri_rev[j, b] > key:
                    pairs.tri_rev[j + 1, b] = pairs.tri_rev[j, b]
                    j -= 1
                pairs.tri_rev[j + 1, b] = key


@qd.func
def func_detect_self_contact(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    pos: qd.template(),
    query_radius: qd.template(),
    exclusion_radius: qd.template(),
    edge_parallel_epsilon: qd.template(),
    inv_cell: qd.template(),
    errno: qd.template(),
    vt_error: qd.template(),
    ee_error: qd.template(),
    masked: qd.template() = False,
    active_envs: qd.template() = None,
):
    """The whole detection, its loops in order: clear and place in the grid, the bucket starts (one block per array
    and environment on the GPU, a scan in blocks on the CPU), the pairs, the row starts of the reverse index and the
    reverse index. Every parameter is a template, so that a caller's scalar binds without a copy (a copy is a serial
    launch of its own). Compile it without fast math, as :meth:`SelfContact.detect` does (``without_fast_math``).
    When ``masked`` is True, environments with ``active_envs[b] == 0`` are left untouched.
    """
    func_detect_prepare(sizes, topology, pairs, pos, query_radius, inv_cell, masked, active_envs)
    if qd.static(sizes.grid):
        if qd.static(sizes.simt_scan):
            func_scan_buckets(sizes, pairs, masked, active_envs)
        else:
            func_block_scan(
                sizes.tri_buckets,
                sizes.tri_scan_blocks,
                sizes.tri_scan_block,
                sizes.envs,
                pairs.tri_bucket_count,
                pairs.tri_bucket_offsets,
                pairs.scan_sums,
                masked,
                active_envs,
            )
            func_block_scan(
                sizes.edge_buckets,
                sizes.edge_scan_blocks,
                sizes.edge_scan_block,
                sizes.envs,
                pairs.edge_bucket_count,
                pairs.edge_bucket_offsets,
                pairs.scan_sums,
                masked,
                active_envs,
            )
    func_detect_pairs(
        sizes,
        topology,
        pairs,
        pos,
        query_radius,
        exclusion_radius,
        edge_parallel_epsilon,
        inv_cell,
        errno,
        vt_error,
        ee_error,
        masked,
        active_envs,
    )
    if qd.static(not sizes.scatter):
        if qd.static(sizes.tris > 0):
            if qd.static(sizes.simt_scan):
                func_scan_reverse_index(sizes, pairs, masked, active_envs)
            else:
                func_block_scan(
                    sizes.tris,
                    sizes.rev_scan_blocks,
                    sizes.rev_scan_block,
                    sizes.envs,
                    pairs.tri_rev_count,
                    pairs.tri_rev_offsets,
                    pairs.scan_sums,
                    masked,
                    active_envs,
                )
        func_build_reverse_index(sizes, pairs, masked, active_envs)


def _detect_masked(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    pos: qd.Tensor,
    query_radius: qd.f32,
    exclusion_radius: qd.f32,
    edge_parallel_epsilon: qd.f32,
    inv_cell: qd.f32,
    errno: qd.Tensor,
    vt_error: qd.i32,
    ee_error: qd.i32,
    active_envs: qd.Tensor,
):
    func_detect_self_contact(
        sizes,
        topology,
        pairs,
        pos,
        query_radius,
        exclusion_radius,
        edge_parallel_epsilon,
        inv_cell,
        errno,
        vt_error,
        ee_error,
        True,
        active_envs,
    )


kernel_detect_self_contact_masked = ieee_kernel(qd.kernel(_detect_masked))
_graph_detect_masked = ieee_kernel(qd.kernel(graph=True)(_detect_masked))


@ieee_kernel
@qd.kernel
def kernel_detect_self_contact(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    pos: qd.Tensor,
    query_radius: qd.f32,
    exclusion_radius: qd.f32,
    edge_parallel_epsilon: qd.f32,
    inv_cell: qd.f32,
    errno: qd.Tensor,
    vt_error: qd.i32,
    ee_error: qd.i32,
):
    func_detect_self_contact(
        sizes,
        topology,
        pairs,
        pos,
        query_radius,
        exclusion_radius,
        edge_parallel_epsilon,
        inv_cell,
        errno,
        vt_error,
        ee_error,
    )


@qd.func
def _standalone_pair_force(dis, band, n, dx, ke, mu, eps_u, dt):
    penetration = band - dis
    load = ke * (penetration / band) * penetration
    return load * n + func_standalone_friction(mu, load, n, dx, eps_u), n.dot(dx) / dt


@qd.func
def _within_force_band(lower, upper, other_lower, other_upper, band):
    # Cached lists cover a much wider query radius than the force band. Test
    # current boxes, leaving room for FP32 rounding at large world coordinates.
    gap = qd.max(lower - other_upper, other_lower - upper)
    scale = qd.max(qd.max(upper, other_upper), -qd.min(lower, other_lower)).max()
    return gap.max() <= band + 1e-5 * qd.max(1.0, scale)


@qd.func
def _scatter_force(out: qd.template(), vertex, env, force):
    # Several pairs can share a vertex. Vector += can lose contributions on CUDA.
    for axis in qd.static(range(3)):
        qd.atomic_add(out[vertex, env][axis], force[axis])


@qd.func
def func_self_contact_ee_contribution(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    pos: qd.template(),
    pos_prev: qd.template(),
    e1,
    k,
    end,
    b,
    contact_penalty,
    dt,
    band,
    ke,
    kd,
    mu,
    eps_u,
    edge_parallel_epsilon,
    scatter: qd.template() = None,
    distribute: qd.template() = False,
):
    """The force of edge-edge slot ``k`` of edge ``e1`` on its own edge's vertex ``end`` (0 or 1) in environment
    ``b``: what the per-slot loop of :func:`func_self_contact_force` stores in ``ee_force[e1, k, end, b]``, with the
    same arithmetic (the bitwise tests hold the two to it).
    """
    zero = qd.Vector([qd.f32(0.0), qd.f32(0.0), qd.f32(0.0)], dt=qd.f32)
    e2 = func_partner(pairs.ee_edge, pairs.ee_offset, sizes.ee_stride, sizes.counting, e1, k, b)
    # The two gathers must use the same closest points, even for nearly parallel edges.
    left, right = e1, e2
    if qd.static(sizes.bilateral or sizes.standalone):
        left, right = qd.min(e1, e2), qd.max(e1, e2)
    a1 = topology.edge_vertices[left, 0]
    a2 = topology.edge_vertices[left, 1]
    b1 = topology.edge_vertices[right, 0]
    b2 = topology.edge_vertices[right, 1]
    f0 = zero
    f1 = zero
    check = True
    if qd.static(distribute):
        check = _within_force_band(
            qd.min(pos[a1, b], pos[a2, b]),
            qd.max(pos[a1, b], pos[a2, b]),
            qd.min(pos[b1, b], pos[b2, b]),
            qd.max(pos[b1, b], pos[b2, b]),
            band,
        )
    s, t, dis = qd.f32(0.0), qd.f32(0.0), qd.f32(0.0)
    if check:
        s, t, dis = func_closest_point_edge_edge(pos[a1, b], pos[a2, b], pos[b1, b], pos[b2, b], edge_parallel_epsilon)
    if qd.f32(0.0) < dis < band:
        c1 = pos[a1, b] + (pos[a2, b] - pos[a1, b]) * s
        c2 = pos[b1, b] + (pos[b2, b] - pos[b1, b]) * t
        n = (c1 - c2) / dis
        c1_prev = pos_prev[a1, b] + (pos_prev[a2, b] - pos_prev[a1, b]) * s
        c2_prev = pos_prev[b1, b] + (pos_prev[b2, b] - pos_prev[b1, b]) * t
        dx = (c1 - c1_prev) - (c2 - c2_prev)
        if qd.static(sizes.standalone):
            dx = (1.0 - s) * (pos[a1, b] - pos_prev[a1, b]) + s * (pos[a2, b] - pos_prev[a2, b])
            dx += (t - 1.0) * (pos[b1, b] - pos_prev[b1, b])
            dx -= t * (pos[b2, b] - pos_prev[b2, b])
        force = zero
        gap_rate = qd.f32(0.0)
        if qd.static(sizes.standalone):
            force, gap_rate = _standalone_pair_force(dis, band, n, dx, ke, mu, eps_u, dt)
        else:
            force, gap_rate = func_self_contact_pair_force(contact_penalty, dis, band, n, dx, ke, mu, eps_u, dt)
        w0 = qd.f32(1.0) - s
        w1 = s
        if qd.static(sizes.bilateral or sizes.standalone):  # noqa: SIM102 - specialize the common one-sided path
            if e1 > e2:
                w0, w1 = t - 1.0, -t
        f0 = w0 * force + func_damp_collision(gap_rate, w0, n, kd)
        f1 = w1 * force + func_damp_collision(gap_rate, w1, n, kd)
        if qd.static(distribute):
            _scatter_force(scatter, a1, b, f0)
            _scatter_force(scatter, a2, b, f1)
            _scatter_force(scatter, b1, b, (t - 1.0) * force + func_damp_collision(gap_rate, t - 1.0, n, kd))
            _scatter_force(scatter, b2, b, -t * force + func_damp_collision(gap_rate, -t, n, kd))
    out = f0
    if end == 1:
        out = f1
    return out


@qd.func
def func_self_contact_vt_contribution(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    pos: qd.template(),
    pos_prev: qd.template(),
    v,
    k,
    which,
    b,
    contact_penalty,
    dt,
    band,
    ke,
    kd,
    mu,
    eps_u,
    scatter: qd.template() = None,
    distribute: qd.template() = False,
):
    """The force of vertex-triangle slot ``k`` of vertex ``v`` in environment ``b`` on the vertex (``which`` 0) or
    the triangle's corner ``which - 1``: what the per-slot loop of :func:`func_self_contact_force` stores in
    ``vt_force[v, k, which, b]``, with the same arithmetic.
    """
    zero = qd.Vector([qd.f32(0.0), qd.f32(0.0), qd.f32(0.0)], dt=qd.f32)
    tri = func_partner(pairs.vt_tri, pairs.vt_offset, sizes.vt_stride, sizes.counting, v, k, b)
    ta = topology.tri_indices[tri, 0]
    tb = topology.tri_indices[tri, 1]
    tc = topology.tri_indices[tri, 2]
    fv = zero
    fa = zero
    fb = zero
    fc = zero
    closest, bary = zero, zero
    check = True
    if qd.static(distribute):
        lower = qd.min(pos[ta, b], qd.min(pos[tb, b], pos[tc, b]))
        upper = qd.max(pos[ta, b], qd.max(pos[tb, b], pos[tc, b]))
        check = _within_force_band(lower, upper, pos[v, b], pos[v, b], band)
    diff, dis = zero, qd.f32(0.0)
    if check:
        if qd.static(sizes.standalone):
            closest, bary = func_standalone_closest_point(pos[ta, b], pos[tb, b], pos[tc, b], pos[v, b])
        else:
            closest, bary = func_triangle_closest_point(pos[ta, b], pos[tb, b], pos[tc, b], pos[v, b])
        diff = pos[v, b] - closest
        dis = qd.sqrt(diff.norm_sqr())
    if qd.f32(0.0) < dis < band:
        n = diff / dis
        closest_prev = bary[0] * pos_prev[ta, b] + bary[1] * pos_prev[tb, b] + bary[2] * pos_prev[tc, b]
        dx = (pos[v, b] - pos_prev[v, b]) - (closest - closest_prev)
        if qd.static(sizes.standalone):
            dx = pos[v, b] - pos_prev[v, b]
            dx -= bary[0] * (pos[ta, b] - pos_prev[ta, b])
            dx -= bary[1] * (pos[tb, b] - pos_prev[tb, b])
            dx -= bary[2] * (pos[tc, b] - pos_prev[tc, b])
        force = zero
        gap_rate = qd.f32(0.0)
        if qd.static(sizes.standalone):
            force, gap_rate = _standalone_pair_force(dis, band, n, dx, ke, mu, eps_u, dt)
        else:
            force, gap_rate = func_self_contact_pair_force(contact_penalty, dis, band, n, dx, ke, mu, eps_u, dt)
        fa = -bary[0] * force + func_damp_collision(gap_rate, -bary[0], n, kd)
        fb = -bary[1] * force + func_damp_collision(gap_rate, -bary[1], n, kd)
        fc = -bary[2] * force + func_damp_collision(gap_rate, -bary[2], n, kd)
        fv = force + func_damp_collision(gap_rate, qd.f32(1.0), n, kd)
        if qd.static(distribute):
            _scatter_force(scatter, v, b, fv)
            _scatter_force(scatter, ta, b, fa)
            _scatter_force(scatter, tb, b, fb)
            _scatter_force(scatter, tc, b, fc)
    out = fv
    if which == 1:
        out = fa
    elif which == 2:
        out = fb
    elif which == 3:
        out = fc
    return out


@qd.func
def _ordered_force(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    pos: qd.template(),
    pos_prev: qd.template(),
    out: qd.template(),
    contact_penalty: qd.template(),
    dt: qd.template(),
    band: qd.template(),
    ke: qd.template(),
    kd: qd.template(),
    mu: qd.template(),
    friction_epsilon: qd.template(),
    edge_parallel_epsilon: qd.template(),
):
    """Per-pair contributions (``PR/K:1135-1202``) summed per particle into ``out`` in a fixed order. ``per_slot``
    (``sizes.gather`` False): one launch stores the contributions, thread ``j`` of an environment taking edge-edge slot
    ``j`` and vertex-triangle slot ``j``, and a second sums them. ``gather``: one launch, a thread per (particle,
    environment) recomputing each contribution in the same order, the same bits without the force slots. Every scalar
    is computed inside the loops: a statement between top-level loops is a serial launch.
    """
    # Thread j of an environment holds edge-edge slot j and vertex-triangle slot j: the loop spans the larger slot
    # count, never more than ee_edge or vt_tri holds, so its i32 bound fits wherever those arrays do (the sum of
    # both counts passed i32 at cloth_sphere B=4096)
    if qd.static(not sizes.gather):
        for j, b in qd.ndrange(
            qd.static(max(sizes.edges * sizes.ee_capacity, sizes.particles * sizes.vt_capacity)), sizes.envs
        ):
            zero = qd.Vector([qd.f32(0.0), qd.f32(0.0), qd.f32(0.0)], dt=qd.f32)
            eps_u = friction_epsilon * dt
            if j < sizes.edges * sizes.ee_capacity:
                e1 = j // sizes.ee_capacity
                k = j % sizes.ee_capacity
                if k < qd.min(pairs.ee_count[e1, b], sizes.ee_capacity):
                    e2 = func_partner(pairs.ee_edge, pairs.ee_offset, sizes.ee_stride, sizes.counting, e1, k, b)
                    a1 = topology.edge_vertices[e1, 0]
                    a2 = topology.edge_vertices[e1, 1]
                    b1 = topology.edge_vertices[e2, 0]
                    b2 = topology.edge_vertices[e2, 1]
                    f0 = zero
                    f1 = zero
                    s, t, dis = func_closest_point_edge_edge(
                        pos[a1, b], pos[a2, b], pos[b1, b], pos[b2, b], edge_parallel_epsilon
                    )
                    if qd.f32(0.0) < dis < band:
                        c1 = pos[a1, b] + (pos[a2, b] - pos[a1, b]) * s
                        c2 = pos[b1, b] + (pos[b2, b] - pos[b1, b]) * t
                        n = (c1 - c2) / dis
                        c1_prev = pos_prev[a1, b] + (pos_prev[a2, b] - pos_prev[a1, b]) * s
                        c2_prev = pos_prev[b1, b] + (pos_prev[b2, b] - pos_prev[b1, b]) * t
                        dx = (c1 - c1_prev) - (c2 - c2_prev)
                        force, gap_rate = func_self_contact_pair_force(
                            contact_penalty, dis, band, n, dx, ke, mu, eps_u, dt
                        )
                        w0 = qd.f32(1.0) - s
                        w1 = s
                        f0 = w0 * force + func_damp_collision(gap_rate, w0, n, kd)
                        f1 = w1 * force + func_damp_collision(gap_rate, w1, n, kd)
                    pairs.ee_force[e1, k, 0, b] = f0
                    pairs.ee_force[e1, k, 1, b] = f1
            if j < sizes.particles * sizes.vt_capacity:
                v = j // sizes.vt_capacity
                k = j % sizes.vt_capacity
                if k < qd.min(pairs.vt_count[v, b], sizes.vt_capacity):
                    tri = func_partner(pairs.vt_tri, pairs.vt_offset, sizes.vt_stride, sizes.counting, v, k, b)
                    ta = topology.tri_indices[tri, 0]
                    tb = topology.tri_indices[tri, 1]
                    tc = topology.tri_indices[tri, 2]
                    fv = zero
                    fa = zero
                    fb = zero
                    fc = zero
                    closest, bary = func_triangle_closest_point(pos[ta, b], pos[tb, b], pos[tc, b], pos[v, b])
                    diff = pos[v, b] - closest
                    dis = qd.sqrt(diff.norm_sqr())
                    if qd.f32(0.0) < dis < band:
                        n = diff / dis
                        closest_prev = bary[0] * pos_prev[ta, b] + bary[1] * pos_prev[tb, b] + bary[2] * pos_prev[tc, b]
                        dx = (pos[v, b] - pos_prev[v, b]) - (closest - closest_prev)
                        force, gap_rate = func_self_contact_pair_force(
                            contact_penalty, dis, band, n, dx, ke, mu, eps_u, dt
                        )
                        fa = -bary[0] * force + func_damp_collision(gap_rate, -bary[0], n, kd)
                        fb = -bary[1] * force + func_damp_collision(gap_rate, -bary[1], n, kd)
                        fc = -bary[2] * force + func_damp_collision(gap_rate, -bary[2], n, kd)
                        fv = force + func_damp_collision(gap_rate, qd.f32(1.0), n, kd)
                    pairs.vt_force[v, k, 0, b] = fv
                    pairs.vt_force[v, k, 1, b] = fa
                    pairs.vt_force[v, k, 2, b] = fb
                    pairs.vt_force[v, k, 3, b] = fc

        for p, b in qd.ndrange(sizes.particles, sizes.envs):
            acc = qd.Vector([qd.f32(0.0), qd.f32(0.0), qd.f32(0.0)], dt=qd.f32)
            for q in range(topology.particle_edges_offsets[p], topology.particle_edges_offsets[p + 1]):
                code = topology.particle_edges[q]
                e = code // 2
                end = code % 2
                for k in range(qd.min(pairs.ee_count[e, b], sizes.ee_capacity)):
                    acc += pairs.ee_force[e, k, end, b]
            for k in range(qd.min(pairs.vt_count[p, b], sizes.vt_capacity)):
                acc += pairs.vt_force[p, k, 0, b]
            for q in range(topology.particle_tris_offsets[p], topology.particle_tris_offsets[p + 1]):
                code = topology.particle_tris[q]
                t = code // 3
                corner = code % 3
                for r in range(pairs.tri_rev_offsets[t, b], pairs.tri_rev_offsets[t + 1, b]):
                    entry = pairs.tri_rev[r, b]
                    acc += pairs.vt_force[entry // sizes.vt_capacity, entry % sizes.vt_capacity, 1 + corner, b]
            out[p, b] = acc
    else:
        # No force slots: each particle's sum in the order of the last loop above, every contribution recomputed
        for p, b in qd.ndrange(sizes.particles, sizes.envs):
            eps_u = friction_epsilon * dt
            acc = qd.Vector([qd.f32(0.0), qd.f32(0.0), qd.f32(0.0)], dt=qd.f32)
            for q in range(topology.particle_edges_offsets[p], topology.particle_edges_offsets[p + 1]):
                code = topology.particle_edges[q]
                e = code // 2
                end = code % 2
                for k in range(qd.min(pairs.ee_count[e, b], sizes.ee_capacity)):
                    acc += func_self_contact_ee_contribution(
                        sizes,
                        topology,
                        pairs,
                        pos,
                        pos_prev,
                        e,
                        k,
                        end,
                        b,
                        contact_penalty,
                        dt,
                        band,
                        ke,
                        kd,
                        mu,
                        eps_u,
                        edge_parallel_epsilon,
                    )
            # In a cross-only pass the cloth already has nearest-body forces.
            # Keep cloth-vertex/body-face pairs for DAT only. Body forces are discarded.
            count = qd.min(pairs.vt_count[p, b], sizes.vt_capacity)
            if qd.static(sizes.cross_split > 0 and not sizes.bilateral):  # noqa: SIM102 - specialize the unpartitioned kernel
                if p < sizes.cross_split:
                    count = 0
            for k in range(count):
                acc += func_self_contact_vt_contribution(
                    sizes, topology, pairs, pos, pos_prev, p, k, 0, b, contact_penalty, dt, band, ke, kd, mu, eps_u
                )
            for q in range(topology.particle_tris_offsets[p], topology.particle_tris_offsets[p + 1]):
                code = topology.particle_tris[q]
                t = code // 3
                corner = code % 3
                for r in range(pairs.tri_rev_offsets[t, b], pairs.tri_rev_offsets[t + 1, b]):
                    entry = pairs.tri_rev[r, b]
                    acc += func_self_contact_vt_contribution(
                        sizes,
                        topology,
                        pairs,
                        pos,
                        pos_prev,
                        entry // sizes.vt_capacity,
                        entry % sizes.vt_capacity,
                        1 + corner,
                        b,
                        contact_penalty,
                        dt,
                        band,
                        ke,
                        kd,
                        mu,
                        eps_u,
                    )
            out[p, b] = acc


def _scatter_contact_force(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    pos: qd.Tensor,
    pos_prev: qd.Tensor,
    out: qd.Tensor,
    contact_penalty: qd.i32,
    dt: qd.f32,
    band: qd.f32,
    ke: qd.f32,
    kd: qd.f32,
    mu: qd.f32,
    friction_epsilon: qd.f32,
    edge_parallel_epsilon: qd.f32,
    drift: qd.Tensor,
    snapshot: qd.Tensor,
):
    """Counted, symmetric NeDO contacts. Atomic accumulation can change the last bits."""
    for p, b in qd.ndrange(sizes.particles, sizes.envs):
        out[p, b] = qd.Vector.zero(qd.f32, 3)
    for j, b in qd.ndrange(sizes.ee_rows * sizes.ee_lanes, sizes.envs):
        e = j // sizes.ee_lanes
        k = j % sizes.ee_lanes
        limit = qd.min(pairs.ee_count[e, b], sizes.ee_capacity)
        if qd.static(sizes.bin_um > 0):
            # The row endpoints bound the motion of the whole edge. Its
            # unknown partners still need the maximum drift over the mesh.
            a = topology.edge_vertices[e, 0]
            c = topology.edge_vertices[e, 1]
            local = qd.max(qd.abs(pos[a, b] - snapshot[a, b]).max(), qd.abs(pos[c, b] - snapshot[c, b]).max())
            bound = band + 1.005 * (local + qd.bit_cast(drift[b], qd.f32))
            limit = pairs.ee_ends[e, b, func_distance_bin(bound, sizes.bin_um)]
        while k < limit:
            func_self_contact_ee_contribution(
                sizes,
                topology,
                pairs,
                pos,
                pos_prev,
                e,
                k,
                0,
                b,
                contact_penalty,
                dt,
                band,
                ke,
                kd,
                mu,
                friction_epsilon * dt,
                edge_parallel_epsilon,
                out,
                True,
            )
            k += sizes.ee_lanes
    for j, b in qd.ndrange(sizes.particles * sizes.vt_lanes, sizes.envs):
        v = j // sizes.vt_lanes
        k = j % sizes.vt_lanes
        limit = qd.min(pairs.vt_count[v, b], sizes.vt_capacity)
        if qd.static(sizes.bin_um > 0):
            local = qd.abs(pos[v, b] - snapshot[v, b]).max()
            bound = band + 1.005 * (local + qd.bit_cast(drift[b], qd.f32))
            limit = pairs.vt_ends[v, b, func_distance_bin(bound, sizes.bin_um)]
        while k < limit:
            func_self_contact_vt_contribution(
                sizes,
                topology,
                pairs,
                pos,
                pos_prev,
                v,
                k,
                0,
                b,
                contact_penalty,
                dt,
                band,
                ke,
                kd,
                mu,
                friction_epsilon * dt,
                out,
                True,
            )
            k += sizes.vt_lanes


func_scatter_contact_force = qd.func(_scatter_contact_force)
kernel_scatter_contact_force = ieee_kernel(qd.kernel(_scatter_contact_force))


@qd.func
def func_self_contact_force(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    pos: qd.template(),
    pos_prev: qd.template(),
    out: qd.template(),
    contact_penalty: qd.template(),
    dt: qd.template(),
    band: qd.template(),
    ke: qd.template(),
    kd: qd.template(),
    mu: qd.template(),
    friction_epsilon: qd.template(),
    edge_parallel_epsilon: qd.template(),
):
    if qd.static(sizes.scatter):
        # Recorded cloth uses unbinned rows. The last two inputs are read
        # only by the binned coupled path, which supplies its own drift data.
        func_scatter_contact_force(
            sizes,
            topology,
            pairs,
            pos,
            pos_prev,
            out,
            contact_penalty,
            dt,
            band,
            ke,
            kd,
            mu,
            friction_epsilon,
            edge_parallel_epsilon,
            pairs.ee_count,
            pos,
        )
    else:
        _ordered_force(
            sizes,
            topology,
            pairs,
            pos,
            pos_prev,
            out,
            contact_penalty,
            dt,
            band,
            ke,
            kd,
            mu,
            friction_epsilon,
            edge_parallel_epsilon,
        )


@ieee_kernel
@qd.kernel
def kernel_self_contact_force(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    pos: qd.Tensor,
    pos_prev: qd.Tensor,
    out: qd.Tensor,
    contact_penalty: qd.i32,
    dt: qd.f32,
    band: qd.f32,
    ke: qd.f32,
    kd: qd.f32,
    mu: qd.f32,
    friction_epsilon: qd.f32,
    edge_parallel_epsilon: qd.f32,
):
    func_self_contact_force(
        sizes,
        topology,
        pairs,
        pos,
        pos_prev,
        out,
        contact_penalty,
        dt,
        band,
        ke,
        kd,
        mu,
        friction_epsilon,
        edge_parallel_epsilon,
    )


# ----------------------------------------------------------------------------------------------------------------
# Python side
# ----------------------------------------------------------------------------------------------------------------


@contextlib.contextmanager
def without_fast_math():
    """Compile and launch the kernels inside the block without fast math, whatever Genesis set.

    PR 8's friction regularises the slip over ``friction_epsilon * dt`` (3.3e-5 m in the recorded scenes), a
    difference of positions near 0.5 m, so one ulp of a position moves a friction force by ~1e-3 of the load; the
    reassociation and approximate division of fast math moved the self-contact force by up to 4e-4 of its largest
    value on the CPU and 9e-2 on the GPU (two_layer's near-parallel edges), where IEEE arithmetic in PR 8's
    operation order gives its bits. The setting applies when a kernel compiles, and quadrants (1.4.0) compiles a
    kernel once, at its first call with given template arguments, and launches that variant from then on whatever
    the setting (its cache key holds no fast-math flag). So a kernel gets IEEE arithmetic only if its first call is
    inside this block: :class:`SelfContact` and :class:`~.truncation.Truncation` launch theirs only from inside it,
    and a kernel of another module that calls these funcs must make its first call inside it too. The previous
    setting comes back when the block exits, by an exception too.
    """
    config = impl.current_cfg()
    previous = config.fast_math
    config.fast_math = False
    try:
        yield
    finally:
        config.fast_math = previous


def _scan_block(n: int) -> int:
    """Entries a thread of :func:`func_block_scan` sums for ``n`` entries: the power of two at or above
    ``sqrt(n)``, so that the per-block and the per-environment passes are about equally long.
    """
    return _power_of_two(int(np.ceil(np.sqrt(max(n, 1)))))


def _power_of_two(n: int) -> int:
    """The smallest power of two at least ``n`` (and at least 1)."""
    return 1 << max(int(n) - 1, 0).bit_length()


def resolve_force_storage(
    force_storage: str, n_envs: int, particles: int, edges: int, vt_capacity: int, ee_capacity: int
) -> str:
    """The storage ``SelfContact(force_storage=...)`` builds: "auto" resolved, "per_slot" refused where its larger force
    array (particles x vt_capacity x 4 or edges x ee_capacity x 2 vectors per environment) would pass
    :data:`TENSOR_SCALARS_MAX` scalars.
    """
    per_env = 3 * max(particles * vt_capacity * 4, edges * ee_capacity * 2)
    per_slot_fits = per_env * n_envs <= TENSOR_SCALARS_MAX
    if force_storage == "per_slot" and not per_slot_fits:
        raise ValueError(
            f"force_storage is 'per_slot', but its larger force array would hold {per_env * n_envs} scalars in "
            f"{n_envs} environments ({per_env} per environment: the larger of particles x vt_capacity x 4 and edges "
            f"x ee_capacity x 2 vectors), past the {TENSOR_SCALARS_MAX} a quadrants tensor holds; per_slot fits "
            f"{TENSOR_SCALARS_MAX // per_env} environments here.\n"
            "Fix: NedoOptions.self_contact_force_storage='gather' (the same forces, no force arrays) or 'auto' (gather "
            f"from {GATHER_MIN_THREADS} particles x environments and wherever per_slot does not fit). Smaller "
            "vertex_contact_buffer_size / edge_contact_buffer_size also fit it, but a full row then drops pairs."
        )
    if force_storage == "auto":
        return "per_slot" if particles * n_envs < GATHER_MIN_THREADS and per_slot_fits else "gather"
    return force_storage


def _largest_half_extent(topology: SelfContactTopology) -> float:
    """The largest half extent, over the axes, of a rest-shape triangle or edge box [m] (0 without elements)."""
    rest = topology.rest_pos.astype(np.float64)
    extent = 0.0
    for corners in (topology.tri_indices, topology.edge_vertices):
        if len(corners):
            points = rest[corners]
            extent = max(extent, float((points.max(axis=1) - points.min(axis=1)).max()) * 0.5)
    return extent


class SelfContact:
    """Self-contact of one model's particles in ``n_envs`` environments: detection and the per-particle force.

    Args:
        topology: the model's :class:`SelfContactTopology`.
        n_envs: number of environments.
        margin: ``self_contact_margin`` [m], the band of the load.
        gap: ``self_contact_gap`` [m]; detection queries ``margin + gap``.
        vt_capacity / ee_capacity: pairs kept per vertex / per edge.
        surface_only: restrict vertex queries to vertices of the supplied triangles, excluding solid interiors.
        edge_parallel_epsilon: the last argument of :func:`func_closest_point_edge_edge`.
        rest_shape_contact_exclusion_radius: pairs closer than this in the rest shape are ignored; 0 disables it.
        contact_penalty: "cubic" or "quadratic".
        broadphase: "grid" (the hash grid), "brute_force" (every partner; the oracle of the tests), or "auto" (the
            default): the brute force below :data:`GRID_MIN_TRIANGLES_PER_LANE` triangles per lane, where it is
            faster, the grid from there. All give the same outputs, bit for bit; ``self.broadphase`` holds the one
            chosen.
        query_lanes: threads per row of the detection; None takes 1 on the CPU and, on the GPU, the most up to
            :data:`GPU_MAX_QUERY_LANES` that keep rows x environments x lanes within :data:`GPU_QUERY_THREADS`.
            Single-environment CUDA scatter uses four times this budget.
        force_storage: "per_slot" (the force arrays of every pair slot, then a sum per particle), "gather" (no force
            arrays: each particle recomputes its pairs' contributions), or "auto" (the default): "per_slot" below
            :data:`GATHER_MIN_THREADS` particles x environments and "gather" from there, and wherever the per-slot
            arrays would pass
            :data:`TENSOR_SCALARS_MAX` scalars, where "per_slot" raises. Both give the same forces, bit for bit;
            ``self.force_storage`` holds the one chosen.

    The positions are quadrants arrays ``[N, B]`` of float32 vectors (``NedoParticles.pos``). ``topology_data``
    (CONSTANT) and ``pairs`` (SCRATCH) are the Genesis structs to register with the solver. Use::

        self_contact.detect(pos, errno, vt_error, ee_error)      # P2 and P6 of the step
        self_contact.force(pos, pos_prev, forces.buffers.self_contact, dt=..., ke=..., kd=..., mu=...,
                           friction_epsilon=...)                 # before each force pass

    The kernels compile and run without fast math whatever Genesis' setting (:func:`without_fast_math`).
    """

    def __init__(
        self,
        topology: SelfContactTopology,
        n_envs: int,
        *,
        margin: float,
        gap: float,
        vt_capacity: int = 32,
        ee_capacity: int = 64,
        edge_parallel_epsilon: float = 1.0e-5,
        rest_shape_contact_exclusion_radius: float = 0.0,
        contact_penalty: str = "cubic",
        broadphase: str = "auto",
        query_lanes: int | None = None,
        force_storage: str = "auto",
        cross_split: int = 0,
        bilateral: bool = False,
        standalone: bool = False,
        scatter: bool = False,
        prescribed_cloth: bool = False,
        distance_bins: bool = False,
        body_self_contact: bool = False,
        surface_only: bool = False,
        counting: bool = False,
    ):
        if broadphase not in BROADPHASES:
            raise ValueError(f"broadphase is {broadphase!r}; it must be one of {list(BROADPHASES)}.")
        if force_storage not in FORCE_STORAGES:
            raise ValueError(
                f"force_storage is {force_storage!r}; it must be one of {list(FORCE_STORAGES)}.\n"
                "Fix: pass NedoOptions.self_contact_force_storage."
            )
        if contact_penalty not in CONTACT_PENALTY:
            raise ValueError(
                f"contact_penalty is {contact_penalty!r}; it must be one of {sorted(CONTACT_PENALTY)}.\n"
                "Fix: pass NedoOptions.contact_penalty."
            )
        # The scatter path consumes unordered contacts. It distributes
        # each pair to all four endpoints and needs no triangle reverse index.
        scatter = bool(
            scatter
            and standalone
            and counting
            and not rest_shape_contact_exclusion_radius
            and (not cross_split or bilateral)
        )
        single_cuda_scatter = scatter and gs.backend == gs.cuda and n_envs == 1
        # The prescribed cloth grid contains no body triangles. These shorter
        # rows benefit from fewer lanes than the coupled mesh on CUDA.
        prescribed = single_cuda_scatter and prescribed_cloth
        contact_lanes = 4 if prescribed else (16 if single_cuda_scatter else 32)
        if query_lanes is None:
            query_lanes = 1
            if gs.backend != gs.cpu:
                rows = max(topology.particle_count + topology.edge_count, 1) * int(n_envs)
                # Dense, single-environment scatter has enough candidates per
                # row to amortize more lanes. Keep the cap for batched meshes.
                budget = GPU_QUERY_THREADS
                if single_cuda_scatter:
                    budget *= 2 if prescribed else 4
                while query_lanes < GPU_MAX_QUERY_LANES and rows * query_lanes * 2 <= budget:
                    query_lanes *= 2
        for name, value in (
            ("vt_capacity", vt_capacity),
            ("ee_capacity", ee_capacity),
            ("n_envs", n_envs),
            ("query_lanes", query_lanes),
        ):
            if int(value) < 1:
                raise ValueError(f"{name} is {value}; it must be at least 1.")
        if counting:
            query_lanes = max(2, query_lanes)
        # The legacy per-slot kernel implements Newton's friction and geometry.
        if counting or standalone:
            force_storage = "gather"
        self.topology = topology
        self.n_envs = int(n_envs)
        self.margin = float(margin)
        self.gap = float(gap)
        # Newton adds the two in Python (float64) and Warp rounds the sum to float32 at the launch
        self.query_radius = float(np.float32(self.margin + self.gap))
        self.edge_parallel_epsilon = float(edge_parallel_epsilon)
        self.exclusion_radius = float(rest_shape_contact_exclusion_radius)
        self.contact_penalty = CONTACT_PENALTY[contact_penalty]
        if broadphase == "auto":
            broadphase = "grid" if topology.tri_count >= GRID_MIN_TRIANGLES_PER_LANE * query_lanes else "brute_force"
        self.broadphase = broadphase
        force_storage = resolve_force_storage(
            force_storage, self.n_envs, topology.particle_count, topology.edge_count, int(vt_capacity), int(ee_capacity)
        )
        self.force_storage = force_storage
        # Grid cells of twice the query radius plus the largest half extent of a rest-shape triangle or edge box, so a
        # query near the rest shape spans at most two cells per axis
        extent = _largest_half_extent(topology)
        self.cell_size = 2.0 * (self.query_radius + extent) if self.query_radius + extent > 0.0 else 1.0
        #: ``1 / cell_size``, the ``inv_cell`` argument of :func:`func_detect_self_contact` (cast to float32 there)
        levels = 1
        if scatter and self.query_radius > 0:
            # Smaller cells trade more bucket visits for fewer rejected partners in dense folds.
            self.cell_size = self.query_radius + extent
            if extent > 2 * self.query_radius:
                levels = 2
                self.cell_size = 2 * self.query_radius
        self.inv_cell = 1.0 / self.cell_size
        # About one bucket per element: a cell holds several elements, so most buckets hold one cell
        tri_buckets = _power_of_two(topology.tri_count)
        edge_buckets = _power_of_two(topology.edge_count)
        self._scans = {
            name: (n, _scan_block(n), -(-n // _scan_block(n)))
            for name, n in (("tri", tri_buckets), ("edge", edge_buckets), ("rev", topology.tri_count))
        }
        # Symmetric scatter keeps e < f. On a cloth-first joint mesh with
        # body self-contact off, only cloth rows can query body edges.
        # Keep the full search if either side is empty or edges interleave.
        ee_rows, edge_grid_start = topology.edge_count, 0
        if scatter and cross_split > 0 and not body_self_contact:
            cloth_edges = topology.edge_vertices[:, 0] < cross_split
            split = int(np.count_nonzero(cloth_edges))
            if 0 < split < topology.edge_count and cloth_edges[:split].all():
                ee_rows = edge_grid_start = split
        self.sizes = SelfContactSizes(
            ee_rows=ee_rows,
            edge_grid_start=edge_grid_start,
            cross_split=cross_split,
            bilateral=bilateral,
            standalone=standalone,
            scatter=scatter,
            bin_um=min(np.iinfo(np.int32).max, int(self.query_radius * (1_000_000 / DISTANCE_BINS)))
            if scatter and distance_bins and max(topology.tri_count, topology.edge_count) <= PARTNER_MASK + 1
            else 0,
            levels=levels,
            body_self_contact=body_self_contact,
            surface_only=surface_only,
            particles=topology.particle_count,
            tris=topology.tri_count,
            edges=topology.edge_count,
            envs=self.n_envs,
            counting=counting,
            # Counted rows have variable length. Stride through dense rows without
            # launching a thread per reserved slot on every masked DAT pass.
            vt_lanes=min(contact_lanes, int(vt_capacity)) if counting else int(vt_capacity),
            ee_lanes=min(contact_lanes, int(ee_capacity)) if counting else int(ee_capacity),
            vt_stride=int(vt_capacity),
            ee_stride=int(ee_capacity),
            vt_capacity=min(max(1, topology.tri_count), 2147483647 // max(1, topology.particle_count))
            if counting
            else int(vt_capacity),
            ee_capacity=max(1, topology.edge_count) if counting else int(ee_capacity),
            exclusion=self.exclusion_radius > 0.0,
            grid=broadphase == "grid",
            tri_buckets=tri_buckets,
            edge_buckets=edge_buckets,
            lanes=int(query_lanes),
            simt_scan=gs.backend != gs.cpu,
            gather=force_storage == "gather",
            clear_rows=max(
                topology.particle_count,
                topology.tri_count,
                topology.edge_count,
                tri_buckets if broadphase == "grid" else 0,
                edge_buckets if broadphase == "grid" else 0,
                1,
            ),
            **{
                f"{name}_scan_{key}": value
                for name, (_, block, blocks) in self._scans.items()
                for key, value in (("block", block), ("blocks", blocks))
            },
        )
        if scatter:
            # Ordinary force() has no snapshot drift bound. Infinity selects
            # the full row even for a mesh configured for coupled replay.
            self._all_distances = _array(
                qd.i32, (self.n_envs,), np.full(self.n_envs, np.inf, np.float32).view(np.int32)
            )
        topology_sizes = {
            "particles": topology.particle_count,
            "contact_tris": topology.tri_count,
            "contact_edges": topology.edge_count,
            "vt_filter_entries": len(topology.vt_filter),
            "ee_filter_entries": len(topology.ee_filter),
            "particle_tri_entries": len(topology.particle_tris),
            "particle_edge_entries": len(topology.particle_edges),
        }
        pair_sizes = {
            "particles": topology.particle_count,
            "contact_tris": topology.tri_count,
            "contact_edges": topology.edge_count,
            "envs": self.n_envs,
            "vt_slots": int(vt_capacity),
            "ee_slots": int(ee_capacity),
            "tri_buckets": tri_buckets,
            "edge_buckets": edge_buckets,
            "scan_blocks": max(
                max(blocks for _, _, blocks in self._scans.values()),
                min(SCAN_THREADS, (max(tri_buckets, edge_buckets) + SCAN_TILE - 1) // SCAN_TILE)
                if standalone and n_envs == 1
                else 0,
            ),
        }
        self.topology_data = NedoSelfContactTopology(sizes=topology_sizes)
        gather = force_storage == "gather"
        self.pairs = NedoSelfContactPairs(
            sizes=pair_sizes,
            env_first=False,
            unused={
                NedoSelfContactPairs.tri_rev: scatter,
                NedoSelfContactPairs.tri_rev_count: scatter,
                NedoSelfContactPairs.tri_rev_offsets: scatter,
                NedoSelfContactPairs.vt_ends: self.sizes.bin_um == 0,
                NedoSelfContactPairs.vt_force: gather,
                NedoSelfContactPairs.ee_ends: self.sizes.bin_um == 0,
                NedoSelfContactPairs.ee_force: gather,
                NedoSelfContactPairs.dat_lower: not scatter,
                NedoSelfContactPairs.dat_upper: not scatter,
                NedoSelfContactPairs.tri_lower: not scatter,
                NedoSelfContactPairs.tri_upper: not scatter,
            },
        )
        for name in (
            "tri_indices",
            "edge_vertices",
            "rest_pos",
            "vt_filter",
            "vt_filter_offsets",
            "ee_filter",
            "ee_filter_offsets",
            "particle_tris",
            "particle_tris_offsets",
            "particle_edges",
            "particle_edges_offsets",
        ):
            values = getattr(topology, name)
            # A size of 0 allocates one placeholder row, which no loop reads
            if len(values):
                getattr(self.topology_data, name).from_numpy(np.ascontiguousarray(values))
        # The errno of detect() when the caller passes none: written, never read
        self._no_errno = _array(qd.i32, (self.n_envs,))

    def detect(
        self,
        pos: qd.Tensor,
        errno: qd.Tensor | None = None,
        vt_error: int = 0,
        ee_error: int = 0,
        active_envs: qd.Tensor | None = None,
        graph: bool = False,
    ) -> None:
        """Find the pairs at ``pos`` ([N, B] vectors) and index them by triangle.

        Coupled scatter stores each undirected edge pair once, skips sorting
        and omits the reverse triangle index. It requires symmetric filters.

        A row that finds more pairs than it keeps sets its bit of ``pairs.overflow[b]`` and, when ``errno`` ((B,)
        int32, the solver's ``nedo_state.errno``) is given, ORs ``vt_error`` or ``ee_error`` into ``errno[b]``.
        When ``active_envs`` ((B,) int32) is given, environments with ``active_envs[b] == 0`` are left untouched.
        """
        err = self._no_errno if errno is None else errno
        vt_err = vt_error if errno is not None else 0
        ee_err = ee_error if errno is not None else 0
        with without_fast_math():
            if active_envs is None:
                kernel_detect_self_contact(
                    self.sizes,
                    self.topology_data,
                    self.pairs,
                    pos,
                    self.query_radius,
                    self.exclusion_radius,
                    self.edge_parallel_epsilon,
                    self.inv_cell,
                    err,
                    vt_err,
                    ee_err,
                )
            else:
                launch = _graph_detect_masked if graph else kernel_detect_self_contact_masked
                launch(
                    self.sizes,
                    self.topology_data,
                    self.pairs,
                    pos,
                    self.query_radius,
                    self.exclusion_radius,
                    self.edge_parallel_epsilon,
                    self.inv_cell,
                    err,
                    vt_err,
                    ee_err,
                    active_envs,
                )

    def force(
        self,
        pos: qd.Tensor,
        pos_prev: qd.Tensor,
        out: qd.Tensor,
        *,
        dt: float,
        ke: float,
        kd: float,
        mu: float,
        friction_epsilon: float,
    ) -> None:
        """Write the self-contact force of every particle at the iterate ``pos`` into ``out`` ([N, B] vectors), with
        ``pos_prev`` the positions at the step start, the model's ``soft_contact_ke`` / ``kd`` / ``mu`` and the
        step ``dt``. Reads the pairs of the last :meth:`detect`.
        """
        with without_fast_math():
            self._force(pos, pos_prev, out, dt, ke, kd, mu, friction_epsilon)

    def _force(self, pos, pos_prev, out, dt, ke, kd, mu, friction_epsilon) -> None:
        kernel = kernel_scatter_contact_force if self.sizes.scatter else kernel_self_contact_force
        kernel(
            self.sizes,
            self.topology_data,
            self.pairs,
            pos,
            pos_prev,
            out,
            self.contact_penalty,
            dt,
            self.margin,
            ke,
            kd,
            mu,
            friction_epsilon,
            self.edge_parallel_epsilon,
            *((self._all_distances, pos) if self.sizes.scatter else ()),
        )

    # -------------------------------------------------------------------------------------------- host reads
