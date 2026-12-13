"""Truncation of the NeDO particle displacements: Newton's planar Divide and Truncate against self-contact pairs.

This ports ``SolverVBD._penetration_free_truncation`` (``NW/vbd:3605-3715``) for the particles, as PR 8's
``SolverNeDO`` runs it at initialization and once per iteration (spec 1.6), for ``B`` environments, environment last,
float32, with no float atomic.

The displacement of a particle is counted from its position at the last self-contact detection, ``ref_pos``
(Newton's ``pos_prev_collision_detection``): ``displacement`` holds the sum of the updates since then. A truncation

1. sets ``t = 1`` per particle;
2. with self-contact, takes for each stored pair of the detection (:class:`~.self_contact.NedoSelfContactPairs`) a plane
   between the two primitives at ``ref_pos``, placed by how fast each side moves toward it, and lowers the ``t`` of
   each of the pair's vertices to the share of its displacement that keeps it on its side (:func:`func_planar_t`);
   each particle keeps the smallest ``t`` of its pairs;
3. scales each displacement by its ``t``, caps its length at ``max_displacement``, writes it back and sets
   ``pos = ref_pos + displacement``.

Step 3 shortens the whole displacement since the detection, and stays: the next iteration adds its update to the
shortened one. ``max_displacement`` is ``(margin + gap) * dat_conservative_bound_relaxation * 0.5`` with self-contact
on and infinite without (:func:`max_displacement`).

Plane of a pair (``create_*_division_plane_closest_pt``, ``NW/pk:2195-2275``): a separating axis certified on the
complete primitives at the reference, the first that keeps a gap of ``2 eps`` among Newton's candidates (closest
points, face normal, edge cross products, and the rest, ``NW/rk:7741-8000``), else the one with the largest positive
gap; ``eps = max(1e-6, 4 * 2^-23 * scale)``, ``scale`` the largest absolute coordinate of the pair (at least 1). A pair
with no positive gap on any candidate is skipped for this pass. The plane sits at ``lambda * gap`` from the far
primitive's support (``place_dat_division_plane``, ``NW/rk:8001-8034``).

Determinism: Newton keeps the smallest ``t`` with ``wp.atomic_min`` on floats. Here each ``t`` in ``[0, 1]`` is kept
as its bit pattern, a non-negative int32 whose order is the order of the floats, so an integer ``atomic_min`` gives the
same minimum whatever the thread order (spec 4). Every environment reads its own pairs and positions only.
"""

import math

import numpy as np
import quadrants as qd
from genesis.utils.data import ENVS, Config, Data, DataKind, field

from eden.engine.solvers.nedo.collision.self_contact import (
    NedoSelfContactPairs,
    NedoSelfContactTopology,
    SelfContact,
    func_closest_point_edge_edge,
    func_triangle_closest_point,
    ieee_kernel,
    without_fast_math,
)
from eden.engine.solvers.nedo.data import PARTICLES

#: Newton's ``DAT_SEPARATION_EPS``: the smallest half-band kept on each side of a plane [m].
DAT_SEPARATION_EPS = 1.0e-6
#: Newton's ``_SMALL_LENGTH_EPS``: below this length an axis has no direction [m].
SMALL_LENGTH_EPS = 1.0e-9
#: Bit pattern of the float32 1.0, the ``t`` of a particle no pair truncates.
ONE_BITS = int(np.array(1.0, dtype=np.float32).view(np.int32))


def max_displacement(margin: float, gap: float, relaxation: float, self_contact: bool) -> float:
    """The cap on a displacement's length (``NW/vbd:3622-3627``): ``(margin + gap) * relaxation * 0.5`` in float64,
    as Newton computes it in Python, rounded to float32 as Warp passes it; infinite without self-contact.
    """
    if not self_contact:
        return math.inf
    return float(np.float32((margin + gap) * relaxation * 0.5))


# ----------------------------------------------------------------------------------------------------------------
# Separators and planes: Newton's functions, operation for operation
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_dat_separation_epsilon(coordinate_scale):
    """``dat_separation_epsilon`` (``NW/rk:7623-7626``): ``max(1e-6, 4 * 2^-23 * coordinate_scale)``."""
    return qd.max(qd.f32(1.0e-6), qd.f32(4.0) * qd.f32(1.1920929e-7) * coordinate_scale)


@qd.func
def _certify(raw_n, s0, s1, soft_count: qd.template(), r0, r1, r2, rigid_count: qd.template()):
    """``_certify_primitive_pair_separator`` (``NW/rk:7629-7673``): normalise ``raw_n`` and measure the gap between
    the lowest projection of the soft vertices ``s0, s1`` (the first ``soft_count``) and the highest of the rigid
    ones ``r0, r1, r2`` (the first ``rigid_count``), both from ``r0``. Valid when the gap is positive.
    """
    length = qd.sqrt(raw_n.norm_sqr())
    valid = False
    n = qd.Vector([qd.f32(0.0), qd.f32(0.0), qd.f32(0.0)], dt=qd.f32)
    soft_support = s0
    rigid_support = r0
    gap = qd.f32(0.0)
    if length > qd.f32(1.0e-9):
        n = raw_n / length
        soft_projection = n.dot(s0 - r0)
        if qd.static(soft_count > 1):
            projection = n.dot(s1 - r0)
            if projection < soft_projection:
                soft_projection = projection
                soft_support = s1
        rigid_projection = qd.f32(0.0)
        if qd.static(rigid_count > 1):
            projection = n.dot(r1 - r0)
            if projection > rigid_projection:
                rigid_projection = projection
                rigid_support = r1
        if qd.static(rigid_count > 2):
            projection = n.dot(r2 - r0)
            if projection > rigid_projection:
                rigid_projection = projection
                rigid_support = r2
        gap = soft_projection - rigid_projection
        valid = gap > qd.f32(0.0)
    return valid, n, soft_support, rigid_support, gap


@qd.func
def _certify_unoriented(axis, s0, s1, soft_count: qd.template(), r0, r1, r2, rigid_count: qd.template()):
    """``_certify_unoriented_primitive_pair_separator`` (``NW/rk:7676-7699``): ``axis``, else ``-axis``."""
    valid, n, soft_support, rigid_support, gap = _certify(axis, s0, s1, soft_count, r0, r1, r2, rigid_count)
    if not valid:
        valid, n, soft_support, rigid_support, gap = _certify(-axis, s0, s1, soft_count, r0, r1, r2, rigid_count)
    return valid, n, soft_support, rigid_support, gap


@qd.func
def _normalized_feature_cross(first, second):
    """``_normalized_feature_cross`` (``NW/rk:7702-7722``): the unit cross product, zero when either vector is
    shorter than 1e-9 or the relative sine is below 1e-4.
    """
    small_sq = qd.f32(1.0e-9) * qd.f32(1.0e-9)
    first_length_sq = first.dot(first)
    second_length_sq = second.dot(second)
    result = qd.Vector([qd.f32(0.0), qd.f32(0.0), qd.f32(0.0)], dt=qd.f32)
    if first_length_sq > small_sq and second_length_sq > small_sq:
        feature_cross = first.cross(second)
        cross_length_sq = feature_cross.dot(feature_cross)
        threshold_sq = qd.f32(1.0e-8) * first_length_sq * second_length_sq
        if cross_length_sq > threshold_sq:
            result = feature_cross / qd.sqrt(cross_length_sq)
    return result


@qd.func
def _closest_point_on_segment_stable(point, segment_a, segment_b):
    """``_closest_point_on_segment_stable`` (``NW/rk:7725-7738``): projection from the nearer endpoint."""
    direction = segment_b - segment_a
    length_sq = direction.dot(direction)
    result = segment_a
    if length_sq > qd.f32(1.0e-9) * qd.f32(1.0e-9):
        to_a = point - segment_a
        to_b = point - segment_b
        if to_a.dot(to_a) <= to_b.dot(to_b):
            t = qd.min(qd.max(qd.f32(0.0), to_a.dot(direction) / length_sq), qd.f32(1.0))
            result = segment_a + t * direction
        else:
            reverse_direction = -direction
            t = qd.min(qd.max(qd.f32(0.0), to_b.dot(reverse_direction) / length_sq), qd.f32(1.0))
            result = segment_b + t * reverse_direction
    return result


@qd.func
def func_vertex_triangle_separator(vertex, triangle_a, triangle_b, triangle_c, separation_eps):
    """``find_vertex_triangle_separator`` (``NW/rk:7741-7821``) with a zero normal hint: ``(valid, n, triangle
    support, gap)``, ``n`` pointing from the triangle toward the vertex.
    """
    closest, _bary = func_triangle_closest_point(triangle_a, triangle_b, triangle_c, vertex)
    closest_axis = vertex - closest
    closest_axis_length = qd.sqrt(closest_axis.norm_sqr())
    done = False
    best_valid = False
    best_n = qd.Vector([qd.f32(0.0), qd.f32(0.0), qd.f32(0.0)], dt=qd.f32)
    best_triangle_support = triangle_a
    best_gap = qd.f32(0.0)
    if closest_axis_length >= qd.f32(2.0) * separation_eps:
        valid, n, _vertex_support, triangle_support, gap = _certify(
            closest_axis, vertex, vertex, 1, triangle_a, triangle_b, triangle_c, 3
        )
        if valid and gap >= qd.f32(2.0) * separation_eps:
            done = True
            best_valid = valid
            best_n = n
            best_triangle_support = triangle_support
            best_gap = gap
    if not done:
        face_axis = _normalized_feature_cross(triangle_b - triangle_a, triangle_c - triangle_a)
        # candidate 5, the normal hint, is zero for soft self-contact and never certifies
        for candidate_index in qd.static(range(5)):
            candidate_axis = closest_axis
            if qd.static(candidate_index == 1):
                candidate_axis = face_axis
            elif qd.static(candidate_index == 2):
                candidate_axis = face_axis.cross(triangle_b - triangle_a)
            elif qd.static(candidate_index == 3):
                candidate_axis = face_axis.cross(triangle_c - triangle_a)
            elif qd.static(candidate_index == 4):
                candidate_axis = face_axis.cross(triangle_c - triangle_b)
            valid, n, _vertex_support, triangle_support, gap = _certify_unoriented(
                candidate_axis, vertex, vertex, 1, triangle_a, triangle_b, triangle_c, 3
            )
            if valid and (not best_valid or gap > best_gap):
                best_valid = True
                best_n = n
                best_triangle_support = triangle_support
                best_gap = gap
    return best_valid, best_n, best_triangle_support, best_gap


@qd.func
def func_edge_edge_separator(edge0_a, edge0_b, edge1_a, edge1_b, separation_eps):
    """``find_edge_edge_separator`` (``NW/rk:7822-8000``) with a zero normal hint: ``(valid, n, edge1 support,
    gap)``, ``n`` pointing from ``edge1`` toward ``edge0``.
    """
    small_sq = qd.f32(1.0e-9) * qd.f32(1.0e-9)
    edge0 = edge0_b - edge0_a
    edge1 = edge1_b - edge1_a
    s, t, _dist = func_closest_point_edge_edge(edge0_a, edge0_b, edge1_a, edge1_b, small_sq)
    general_closest_axis = edge0_a + s * edge0 - edge1_a - t * edge1
    best_valid, best_n, _edge0_support, best_edge1_support, best_gap = _certify_unoriented(
        general_closest_axis, edge0_a, edge0_b, 2, edge1_a, edge1_b, edge1_b, 2
    )
    if not (best_valid and best_gap >= qd.f32(2.0) * separation_eps):
        edge0_length_sq = edge0.dot(edge0)
        edge1_length_sq = edge1.dot(edge1)
        edge_cross_axis = _normalized_feature_cross(edge1, edge0)
        # candidate 8, the normal hint, is zero for soft self-contact and never certifies
        for candidate_index in qd.static(range(1, 8)):
            candidate_axis = edge_cross_axis
            if qd.static(candidate_index == 2):
                candidate_axis = edge0_a - _closest_point_on_segment_stable(edge0_a, edge1_a, edge1_b)
            elif qd.static(candidate_index == 3):
                candidate_axis = edge0_b - _closest_point_on_segment_stable(edge0_b, edge1_a, edge1_b)
            elif qd.static(candidate_index == 4):
                candidate_axis = _closest_point_on_segment_stable(edge1_a, edge0_a, edge0_b) - edge1_a
            elif qd.static(candidate_index == 5):
                candidate_axis = _closest_point_on_segment_stable(edge1_b, edge0_a, edge0_b) - edge1_b
            elif qd.static(candidate_index == 6):
                candidate_axis = qd.Vector([qd.f32(0.0), qd.f32(0.0), qd.f32(0.0)], dt=qd.f32)
                if edge0_length_sq > small_sq:
                    candidate_axis = general_closest_axis - general_closest_axis.dot(edge0) / edge0_length_sq * edge0
            elif qd.static(candidate_index == 7):
                candidate_axis = qd.Vector([qd.f32(0.0), qd.f32(0.0), qd.f32(0.0)], dt=qd.f32)
                if edge1_length_sq > small_sq:
                    candidate_axis = general_closest_axis - general_closest_axis.dot(edge1) / edge1_length_sq * edge1
            valid, n, _edge0_support, edge1_support, gap = _certify_unoriented(
                candidate_axis, edge0_a, edge0_b, 2, edge1_a, edge1_b, edge1_b, 2
            )
            if valid and (not best_valid or gap > best_gap):
                best_valid = True
                best_n = n
                best_edge1_support = edge1_support
                best_gap = gap
    return best_valid, best_n, best_edge1_support, best_gap


@qd.func
def func_place_division_plane(n, negative_support, gap, positive_approach, negative_approach, separation_eps):
    """``place_dat_division_plane`` (``NW/rk:8001-8034``): a point of the plane, ``lambda * gap`` along ``n`` from
    ``negative_support``; ``lambda`` is the negative side's share of the approach, kept in
    ``[max(0.05, eps / gap), 1 - that]``, and 0.5 when the gap is below ``2 eps`` or nothing approaches.
    """
    lmbd = qd.f32(0.5)
    if gap >= qd.f32(2.0) * separation_eps:
        total_approach = positive_approach + negative_approach
        if total_approach > qd.f32(0.0):
            lmbd = negative_approach / total_approach
        minimum_fraction = qd.max(qd.f32(0.05), separation_eps / gap)
        lmbd = qd.min(qd.max(minimum_fraction, lmbd), qd.f32(1.0) - minimum_fraction)
    plane_distance = lmbd * gap
    return negative_support + plane_distance * n


@qd.func
def func_planar_t(v, delta_v, n, d, gamma, minimum_signed_distance):
    """``planar_truncation_t`` (``NW/rk:8037-8070``): the share of ``delta_v`` that keeps ``v`` on the side
    ``dot(n, x - d) >= minimum_signed_distance``, times ``gamma`` where the segment crosses the plane.
    """
    s0 = n.dot(v - d) - minimum_signed_distance
    normal_displacement = n.dot(delta_v)
    s1 = s0 + normal_displacement
    t = qd.f32(1.0)
    if s0 < qd.f32(0.0):
        if not (s1 >= s0):
            t = qd.f32(0.0)
    elif not (s1 >= qd.f32(0.0)):
        t = s0 / (s0 - s1)
        t = qd.min(qd.max(qd.f32(0.0), t * gamma), qd.f32(1.0))
    return t


@qd.func
def _coordinate_scale(a, b, c, d):
    scale = qd.f32(1.0)
    scale = qd.max(scale, qd.max(qd.abs(a[0]), qd.max(qd.abs(a[1]), qd.abs(a[2]))))
    scale = qd.max(scale, qd.max(qd.abs(b[0]), qd.max(qd.abs(b[1]), qd.abs(b[2]))))
    scale = qd.max(scale, qd.max(qd.abs(c[0]), qd.max(qd.abs(c[1]), qd.abs(c[2]))))
    scale = qd.max(scale, qd.max(qd.abs(d[0]), qd.max(qd.abs(d[1]), qd.abs(d[2]))))
    return scale


@qd.func
def _lower_t(ts_bits: qd.template(), particle, env, t):
    """Keep the smaller of the particle's ``t`` and ``t`` (bit patterns of non-negative floats order as int32; a
    zero is stored as +0).
    """
    if t < qd.f32(1.0):
        value = qd.max(t, qd.f32(0.0))
        value = max(qd.f32(0.0), value)
        qd.atomic_min(ts_bits[particle, env], qd.bit_cast(value, qd.i32))


# ----------------------------------------------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------------------------------------------


class NedoTruncationState(Data, kind=DataKind.SCRATCH, shape=(PARTICLES, ENVS)):
    """
    The truncation reference and displacement of every particle, per environment.

    `ref_pos` is Newton's `pos_prev_collision_detection`, `displacement` its `particle_displacements`, and `ts_bits`
    the bit patterns of the last truncation's `t` (view them as float32). A step sets the reference before it reads
    it (:meth:`Truncation.reset_reference`), so the state is scratch.
    """

    ref_pos: qd.Tensor = field((qd.f32, 3))
    displacement: qd.Tensor = field((qd.f32, 3))
    ts_bits: qd.Tensor = field(qd.i32)


class TruncationSizes(Config):
    """Compile-time sizes of the truncation kernels: every top-level loop is bounded by them, not by an array shape
    (which launches a saturating grid behind a serial node that computes the bound).
    """

    particles: int
    envs: int


@qd.func
def func_reset_truncation_reference(sizes: qd.template(), pos: qd.template(), state: NedoTruncationState):
    """``_reset_dat_references`` (``NW/vbd:3488-3494``): ``ref_pos = pos``, ``displacement = 0``."""
    for i, b in qd.ndrange(sizes.particles, sizes.envs):
        state.ref_pos[i, b] = pos[i, b]
        state.displacement[i, b] = qd.Vector([qd.f32(0.0), qd.f32(0.0), qd.f32(0.0)], dt=qd.f32)


@ieee_kernel
@qd.kernel
def kernel_reset_truncation_reference(sizes: qd.template(), pos: qd.Tensor, state: NedoTruncationState):
    func_reset_truncation_reference(sizes, pos, state)


@qd.func
def func_reset_ts(sizes: qd.template(), state: NedoTruncationState):
    for i, b in qd.ndrange(sizes.particles, sizes.envs):
        state.ts_bits[i, b] = ONE_BITS


@ieee_kernel
@qd.kernel
def kernel_reset_ts(sizes: qd.template(), state: NedoTruncationState):
    func_reset_ts(sizes, state)


@qd.func
def func_planar_truncation(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    state: NedoTruncationState,
    gamma: qd.template(),
):
    """``apply_planar_truncation_parallel_by_collision`` (``NW/pk:2278-2410``): the ``t`` of every stored pair's
    vertices against the pair's plane at ``ref_pos``, the smallest per particle in ``ts_bits``.
    """
    for i, b in qd.ndrange(sizes.particles, sizes.envs):
        state.ts_bits[i, b] = ONE_BITS

    # Thread j of an environment holds edge-edge slot j and vertex-triangle slot j: the loop spans the larger slot
    # count, never more than ee_edge or vt_tri holds, so its i32 bound fits wherever those arrays do (the sum of
    # both counts passed i32 at cloth_sphere B=4096)
    for j, b in qd.ndrange(
        qd.static(max(sizes.edges * sizes.ee_capacity, sizes.particles * sizes.vt_capacity)), sizes.envs
    ):
        if j < sizes.edges * sizes.ee_capacity:
            e1 = j // sizes.ee_capacity
            k = j % sizes.ee_capacity
            if k < qd.min(pairs.ee_count[e1, b], sizes.ee_capacity):
                e2 = pairs.ee_edge[e1, k, b]
                i1 = topology.edge_vertices[e1, 0]
                i2 = topology.edge_vertices[e1, 1]
                j1 = topology.edge_vertices[e2, 0]
                j2 = topology.edge_vertices[e2, 1]
                x1 = state.ref_pos[i1, b]
                x2 = state.ref_pos[i2, b]
                y1 = state.ref_pos[j1, b]
                y2 = state.ref_pos[j2, b]
                dx1 = state.displacement[i1, b]
                dx2 = state.displacement[i2, b]
                dy1 = state.displacement[j1, b]
                dy2 = state.displacement[j2, b]
                # create_edge_edge_division_plane_closest_pt (NW/pk:2234-2275): n points toward edge e1
                eps = func_dat_separation_epsilon(_coordinate_scale(x1, x2, y1, y2))
                valid, n, edge1_support, gap = func_edge_edge_separator(x1, x2, y1, y2, eps)
                if valid:
                    approach_e1 = qd.max(qd.max(-n.dot(dx1), -n.dot(dx2)), qd.f32(0.0))
                    approach_e2 = qd.max(qd.max(n.dot(dy1), n.dot(dy2)), qd.f32(0.0))
                    d = func_place_division_plane(n, edge1_support, gap, approach_e1, approach_e2, eps)
                    _lower_t(state.ts_bits, i1, b, func_planar_t(x1, dx1, n, d, gamma, eps))
                    _lower_t(state.ts_bits, i2, b, func_planar_t(x2, dx2, n, d, gamma, eps))
                    _lower_t(state.ts_bits, j1, b, func_planar_t(y1, dy1, -n, d, gamma, eps))
                    _lower_t(state.ts_bits, j2, b, func_planar_t(y2, dy2, -n, d, gamma, eps))
        if j < sizes.particles * sizes.vt_capacity:
            v = j // sizes.vt_capacity
            k = j % sizes.vt_capacity
            if k < qd.min(pairs.vt_count[v, b], sizes.vt_capacity):
                tri = pairs.vt_tri[v, k, b]
                ta = topology.tri_indices[tri, 0]
                tb = topology.tri_indices[tri, 1]
                tc = topology.tri_indices[tri, 2]
                x = state.ref_pos[v, b]
                t1 = state.ref_pos[ta, b]
                t2 = state.ref_pos[tb, b]
                t3 = state.ref_pos[tc, b]
                dx = state.displacement[v, b]
                d1 = state.displacement[ta, b]
                d2 = state.displacement[tb, b]
                d3 = state.displacement[tc, b]
                # create_vertex_triangle_division_plane_closest_pt (NW/pk:2195-2231): n points toward the vertex
                eps = func_dat_separation_epsilon(_coordinate_scale(x, t1, t2, t3))
                valid, n, triangle_support, gap = func_vertex_triangle_separator(x, t1, t2, t3, eps)
                if valid:
                    approach_v = qd.max(-n.dot(dx), qd.f32(0.0))
                    approach_t = qd.max(qd.max(qd.max(n.dot(d1), n.dot(d2)), n.dot(d3)), qd.f32(0.0))
                    d = func_place_division_plane(n, triangle_support, gap, approach_v, approach_t, eps)
                    _lower_t(state.ts_bits, v, b, func_planar_t(x, dx, n, d, gamma, eps))
                    _lower_t(state.ts_bits, ta, b, func_planar_t(t1, d1, -n, d, gamma, eps))
                    _lower_t(state.ts_bits, tb, b, func_planar_t(t2, d2, -n, d, gamma, eps))
                    _lower_t(state.ts_bits, tc, b, func_planar_t(t3, d3, -n, d, gamma, eps))


@ieee_kernel
@qd.kernel
def kernel_planar_truncation(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    state: NedoTruncationState,
    gamma: qd.f32,
):
    func_planar_truncation(sizes, topology, pairs, state, gamma)


@qd.func
def func_apply_truncation(
    sizes: qd.template(),
    state: NedoTruncationState,
    pos: qd.template(),
    max_displacement: qd.template(),
):
    """``apply_truncation_ts`` (``NW/pk:2416-2435``): ``d = displacement * t``, its length capped at
    ``max_displacement``; ``displacement = d``, ``pos = ref_pos + d``.
    """
    for i, b in qd.ndrange(sizes.particles, sizes.envs):
        t = qd.bit_cast(state.ts_bits[i, b], qd.f32)
        d = state.displacement[i, b] * t
        length = qd.sqrt(d.norm_sqr())
        if length > max_displacement:
            d = d * max_displacement / length
        state.displacement[i, b] = d
        pos[i, b] = state.ref_pos[i, b] + d


@ieee_kernel
@qd.kernel
def kernel_apply_truncation(sizes: qd.template(), state: NedoTruncationState, pos: qd.Tensor, max_displacement: qd.f32):
    func_apply_truncation(sizes, state, pos, max_displacement)


# ----------------------------------------------------------------------------------------------------------------
# Python side
# ----------------------------------------------------------------------------------------------------------------


class Truncation:
    """The truncation reference of ``n_particles`` particles in ``n_envs`` environments and its application.

    Args:
        n_particles / n_envs: array sizes.
        self_contact: the :class:`~.self_contact.SelfContact` whose pairs truncate, or None (no planar pass, no
            length cap).
        relaxation: ``dat_conservative_bound_relaxation`` (``gamma``), in (0, 1).

    Use, per step (spec 1.4 to 1.6)::

        truncation.reset_reference(pos)     # after each self-contact detection, or at P4 without self-contact
        ... displacement += update          # the stepper, on truncation.state.displacement
        truncation.truncate(pos)            # pos = ref_pos + truncated displacement
    """

    def __init__(self, n_particles: int, n_envs: int, self_contact: SelfContact | None, relaxation: float = 0.85):
        if not 0.0 < relaxation < 1.0:
            raise ValueError(
                f"relaxation is {relaxation}; dat_conservative_bound_relaxation must be in (0, 1).\n"
                "Fix: pass NedoOptions.dat_conservative_bound_relaxation."
            )
        if self_contact is not None and (
            self_contact.topology.particle_count != n_particles or self_contact.n_envs != n_envs
        ):
            raise ValueError(
                f"The self-contact is of {self_contact.topology.particle_count} particles in {self_contact.n_envs} "
                f"environments; the truncation of {n_particles} in {n_envs}.\n"
                "Fix: build both from the same model and environment count."
            )
        self.self_contact = self_contact
        self.relaxation = float(relaxation)
        self.max_displacement = (
            max_displacement(self_contact.margin, self_contact.gap, self.relaxation, True)
            if self_contact is not None
            else math.inf
        )
        self.state = NedoTruncationState(sizes={"particles": n_particles, "envs": n_envs}, env_first=False)
        self.sizes = TruncationSizes(particles=int(n_particles), envs=int(n_envs))

    def reset_reference(self, pos: qd.Tensor) -> None:
        """Set the reference to ``pos`` and the displacement to zero."""
        with without_fast_math():
            kernel_reset_truncation_reference(self.sizes, pos, self.state)

    def truncate(self, pos: qd.Tensor) -> None:
        """Truncate the displacement against the pairs of the last detection and write ``pos``."""
        with without_fast_math():
            if self.self_contact is None:
                kernel_reset_ts(self.sizes, self.state)
            else:
                sc = self.self_contact
                kernel_planar_truncation(sc.sizes, sc.topology_data, sc.pairs, self.state, self.relaxation)
            kernel_apply_truncation(self.sizes, self.state, pos, self.max_displacement)

    def ts(self) -> np.ndarray:
        """The ``t`` of the last truncation, [N, B] float32 (copies device memory)."""
        return np.ascontiguousarray(self.state.ts_bits.to_numpy()).view(np.float32)
