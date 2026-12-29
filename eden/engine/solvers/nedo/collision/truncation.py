"""Truncation of the NeDO particle displacements: Newton's planar Divide and Truncate against self-contact pairs.

This ports ``SolverVBD._penetration_free_truncation`` (``NW/vbd:3605-3715``) for the particles, as PR 8's
``SolverNeDO`` runs it at initialization and once per iteration (spec 1.6), for ``B`` environments, environment last,
float32, with no float atomic.

The displacement of a particle is counted from its position at the last self-contact detection, ``ref_pos``
(Newton's ``pos_prev_collision_detection``): ``displacement`` holds the displacement from ``ref_pos``, and
``max_displacement`` is ``(margin + gap) * dat_conservative_bound_relaxation * 0.5`` with self-contact on and
infinite without (:func:`max_displacement`).

Two truncation modes share the same separating-plane solver (:func:`func_planar_truncation_from`):

- **Single-pass / P4 pass**: builds each pair's
  separating plane at ``ref_pos`` for ``displacement``, scales ``displacement`` by the smallest ``t`` of its pairs,
  and caps length at ``max_displacement``. During P4 initialization with ``dat_init_max_passes > 1``, environments
  where any particle hits ``max_displacement`` flag ``refresh_a`` / ``refresh_b`` and run masked detection + refresh
  passes toward ``target`` (matching original NeDO's 8-pass ``prepare()``) with no host readback.
- **Incremental P7**: builds each pair's separating plane at the current
  iterate ``origin`` (``pos_before``) for the iteration's update ``delta``, then clamps ``origin + t * delta`` along
  the ray to stay inside the detection ball ``|pos - ref_pos| <= max_displacement`` (matching original NeDO's
  ``dat.py:_apply_truncation``). This preserves intersection-freedom without trapping co-moving cloth layers behind a
  stale P6 ``ref_pos``.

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

from eden.engine.solvers.nedo.collision.colliders import func_triangle_closest_point
from eden.engine.solvers.nedo.collision.self_contact import (
    NedoSelfContactPairs,
    NedoSelfContactTopology,
    SelfContact,
    func_closest_point_edge_edge,
    func_distance_bin,
    func_partner,
    func_standalone_closest_point,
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
def func_vertex_triangle_separator(
    vertex, triangle_a, triangle_b, triangle_c, separation_eps, standalone: qd.template() = False
):
    """``find_vertex_triangle_separator`` (``NW/rk:7741-7821``) with a zero normal hint: ``(valid, n, triangle
    support, gap)``, ``n`` pointing from the triangle toward the vertex.
    """
    # Recorded NeDO projects onto the face plane and then tests the edges.
    # Newton uses Voronoi regions. Rounding near a feature boundary changes the separator.
    closest = triangle_a
    if qd.static(standalone):
        closest, _ = func_standalone_closest_point(triangle_a, triangle_b, triangle_c, vertex)
    else:
        closest, _ = func_triangle_closest_point(triangle_a, triangle_b, triangle_c, vertex)
    closest_axis = vertex - closest
    best_valid, best_n, _, best_triangle_support, best_gap = _certify_unoriented(
        closest_axis, vertex, vertex, 1, triangle_a, triangle_b, triangle_c, 3
    )
    done = best_valid and best_gap >= qd.f32(2.0) * separation_eps
    if qd.static(not standalone):
        done = done and closest_axis.norm() >= qd.f32(2.0) * separation_eps
    if not best_valid:
        best_n = qd.Vector.zero(qd.f32, 3)
        best_triangle_support = triangle_a
        best_gap = qd.f32(0.0)
    if not done:
        face_axis = _normalized_feature_cross(triangle_b - triangle_a, triangle_c - triangle_a)
        # candidate 5, the normal hint, is zero for soft self-contact and never certifies
        for candidate_index in qd.static(range(1, 5)):
            candidate_axis = face_axis
            if qd.static(candidate_index == 2):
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

    `ref_pos` is Newton's `pos_prev_collision_detection` (the centre of the conservative ball of the last
    self-contact detection), `displacement` the accumulated displacement from `ref_pos`, `ts_bits` the bit patterns
    of the last truncation's `t` (view them as float32), `target` the inertial start target of P4 multi-pass DAT, and
    `refresh_a` / `refresh_b` per-environment ping-pong flags recording whether a pass hit `max_displacement` and
    needs another P4 self-contact detection pass. A step sets the reference before it reads it
    (:func:`func_reset_truncation_reference`), so the state is scratch.
    """

    ref_pos: qd.Tensor = field((qd.f32, 3))
    displacement: qd.Tensor = field((qd.f32, 3))
    ts_bits: qd.Tensor = field(qd.i32)
    target: qd.Tensor = field((qd.f32, 3))
    refresh_a: qd.Tensor = field(qd.i32, shape=(ENVS,))
    refresh_b: qd.Tensor = field(qd.i32, shape=(ENVS,))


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


@qd.func
def func_reset_ts(sizes: qd.template(), state: NedoTruncationState):
    for i, b in qd.ndrange(sizes.particles, sizes.envs):
        state.ts_bits[i, b] = ONE_BITS


@qd.func
def _trunc_env_active(masked: qd.template(), active_envs: qd.template(), b):
    active = True
    if qd.static(masked):
        active = active_envs[b] != 0
    return active


@qd.func
def _swept_overlap(lo, hi, other_lo, other_hi, move2, other_move2, scale, eps):
    # NeDO DAT expands both primitive boxes by their longest proposed motion,
    # allowing for the 5% minimum plane share, feature extent and FP32 error.
    gap = qd.max(lo - other_hi, other_lo - hi)
    extent = (hi - lo).max() + (other_hi - other_lo).max()
    pad = (qd.sqrt(move2) + qd.sqrt(other_move2) + 48.0 * eps + 0.01 * extent) / 0.94 + 2e-5 * scale
    return gap.max() <= pad


@qd.func
def _edge_bounds(
    topology: NedoSelfContactTopology, pairs: NedoSelfContactPairs, origin: qd.template(), delta: qd.template(), e, b
):
    i = topology.edge_vertices[e, 0]
    j = topology.edge_vertices[e, 1]
    x, y = origin[i, b], origin[j, b]
    lo, hi = qd.min(x, y), qd.max(x, y)
    move2 = qd.max(delta[i, b].norm_sqr(), delta[j, b].norm_sqr())
    scale = qd.max(qd.f32(1.0), qd.max(-lo, hi).max())
    pairs.dat_lower[e, b] = qd.Vector([lo[0], lo[1], lo[2], move2])
    pairs.dat_upper[e, b] = qd.Vector([hi[0], hi[1], hi[2], scale])


@qd.func
def _triangle_bounds(
    topology: NedoSelfContactTopology, pairs: NedoSelfContactPairs, origin: qd.template(), delta: qd.template(), t, b
):
    i, j, k = topology.tri_indices[t, 0], topology.tri_indices[t, 1], topology.tri_indices[t, 2]
    x, y, z = origin[i, b], origin[j, b], origin[k, b]
    lo, hi = qd.min(x, qd.min(y, z)), qd.max(x, qd.max(y, z))
    move2 = qd.max(delta[i, b].norm_sqr(), qd.max(delta[j, b].norm_sqr(), delta[k, b].norm_sqr()))
    scale = qd.max(qd.f32(1.0), qd.max(-lo, hi).max())
    pairs.tri_lower[t, b] = qd.Vector([lo[0], lo[1], lo[2], move2])
    pairs.tri_upper[t, b] = qd.Vector([hi[0], hi[1], hi[2], scale])


@qd.func
def _triangle_overlap(pairs: NedoSelfContactPairs, x, dx, t, b):
    lo, hi = pairs.tri_lower[t, b], pairs.tri_upper[t, b]
    scale = qd.max(qd.abs(x).max(), hi[3])
    eps = func_dat_separation_epsilon(scale)
    return _swept_overlap(x, x, lo.xyz, hi.xyz, dx.norm_sqr(), lo[3], scale, eps)


@qd.func
def _edge_overlap(pairs: NedoSelfContactPairs, e, f, b):
    lo, hi = pairs.dat_lower[e, b], pairs.dat_upper[e, b]
    other_lo, other_hi = pairs.dat_lower[f, b], pairs.dat_upper[f, b]
    scale = qd.max(hi[3], other_hi[3])
    eps = func_dat_separation_epsilon(scale)
    return _swept_overlap(lo.xyz, hi.xyz, other_lo.xyz, other_hi.xyz, lo[3], other_lo[3], scale, eps)


@qd.func
def func_planar_truncation_from(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    origin: qd.template(),
    delta: qd.template(),
    ts_bits: qd.template(),
    gamma: qd.template(),
    masked: qd.template() = False,
    active_envs: qd.template() = None,
    reset_limits: qd.template() = True,
    reach: qd.template() = None,
    bounded: qd.template() = False,
    snapshot: qd.template() = None,
):
    """Planar Divide-and-Truncate against stored pairs: build each pair's separating plane at ``origin`` (either the
    detection reference or the current iterate ``pos_before`` for incremental DAT) and lower ``ts_bits`` for each
    vertex's displacement ``delta``. When ``masked`` is True, environments with ``active_envs[b] == 0`` are left
    untouched.
    """
    # Joint DAT can lower the same limits with a second set of pairs.
    if qd.static(reset_limits):
        for i, b in qd.ndrange(sizes.particles, sizes.envs):
            if _trunc_env_active(masked, active_envs, b):
                ts_bits[i, b] = ONE_BITS

    if qd.static(sizes.scatter):
        # Origins and proposals change even when the contact list is reused.
        for i, b in qd.ndrange(qd.static(max(sizes.edges, sizes.tris)), sizes.envs):
            if _trunc_env_active(masked, active_envs, b):
                if i < sizes.edges:
                    _edge_bounds(topology, pairs, origin, delta, i, b)
                if i < sizes.tris:
                    _triangle_bounds(topology, pairs, origin, delta, i, b)

    # Thread j of an environment holds edge-edge slot j and vertex-triangle slot j: the loop spans the larger slot
    # count, never more than ee_edge or vt_tri holds, so its i32 bound fits wherever those arrays do (the sum of
    # both counts passed i32 at cloth_sphere B=4096)
    for j, b in qd.ndrange(
        qd.static(max(sizes.ee_rows * sizes.ee_lanes, sizes.particles * sizes.vt_lanes)), sizes.envs
    ):
        if _trunc_env_active(masked, active_envs, b):
            if j < sizes.ee_rows * sizes.ee_lanes:
                e1 = j // sizes.ee_lanes
                k = j % sizes.ee_lanes
                limit = qd.min(pairs.ee_count[e1, b], sizes.ee_capacity)
                if qd.static(sizes.bin_um > 0 and bounded):
                    a = topology.edge_vertices[e1, 0]
                    c = topology.edge_vertices[e1, 1]
                    drift = qd.max(
                        qd.abs(origin[a, b] - snapshot[a, b]).max(), qd.abs(origin[c, b] - snapshot[c, b]).max()
                    )
                    # Half the global two-sided reach covers any partner.
                    # Use the same margins on the row's actual drift and motion.
                    motion = qd.sqrt(pairs.dat_lower[e1, b][3])
                    bound = 0.5 * qd.bit_cast(reach[b], qd.f32) + 1.03 * drift + 1.07 * motion
                    limit = pairs.ee_ends[e1, b, func_distance_bin(bound, sizes.bin_um)]
                while k < limit:
                    e2 = func_partner(pairs.ee_edge, pairs.ee_offset, sizes.ee_stride, sizes.counting, e1, k, b)
                    candidate = True
                    if qd.static(sizes.scatter):
                        candidate = _edge_overlap(pairs, e1, e2, b)
                    if candidate:
                        i1 = topology.edge_vertices[e1, 0]
                        i2 = topology.edge_vertices[e1, 1]
                        j1 = topology.edge_vertices[e2, 0]
                        j2 = topology.edge_vertices[e2, 1]
                        x1 = origin[i1, b]
                        x2 = origin[i2, b]
                        y1 = origin[j1, b]
                        y2 = origin[j2, b]
                        dx1 = delta[i1, b]
                        dx2 = delta[i2, b]
                        dy1 = delta[j1, b]
                        dy2 = delta[j2, b]
                        # create_edge_edge_division_plane_closest_pt (NW/pk:2234-2275): n points toward edge e1
                        scale = _coordinate_scale(x1, x2, y1, y2)
                        eps = func_dat_separation_epsilon(scale)
                        check = True
                        if qd.static(sizes.standalone and sizes.counting and not sizes.scatter):
                            check = _swept_overlap(
                                qd.min(x1, x2),
                                qd.max(x1, x2),
                                qd.min(y1, y2),
                                qd.max(y1, y2),
                                qd.max(dx1.norm_sqr(), dx2.norm_sqr()),
                                qd.max(dy1.norm_sqr(), dy2.norm_sqr()),
                                scale,
                                eps,
                            )
                        if check:
                            valid, n, edge1_support, gap = func_edge_edge_separator(x1, x2, y1, y2, eps)
                            if valid:
                                approach_e1 = qd.max(qd.max(-n.dot(dx1), -n.dot(dx2)), qd.f32(0.0))
                                approach_e2 = qd.max(qd.max(n.dot(dy1), n.dot(dy2)), qd.f32(0.0))
                                d = func_place_division_plane(n, edge1_support, gap, approach_e1, approach_e2, eps)
                                _lower_t(ts_bits, i1, b, func_planar_t(x1, dx1, n, d, gamma, eps))
                                _lower_t(ts_bits, i2, b, func_planar_t(x2, dx2, n, d, gamma, eps))
                                _lower_t(ts_bits, j1, b, func_planar_t(y1, dy1, -n, d, gamma, eps))
                                _lower_t(ts_bits, j2, b, func_planar_t(y2, dy2, -n, d, gamma, eps))
                    k += sizes.ee_lanes
            if j < sizes.particles * sizes.vt_lanes:
                v = j // sizes.vt_lanes
                k = j % sizes.vt_lanes
                limit = qd.min(pairs.vt_count[v, b], sizes.vt_capacity)
                if qd.static(sizes.bin_um > 0 and bounded):
                    drift = qd.abs(origin[v, b] - snapshot[v, b]).max()
                    motion = qd.sqrt(delta[v, b].norm_sqr())
                    bound = 0.5 * qd.bit_cast(reach[b], qd.f32) + 1.03 * drift + 1.07 * motion
                    limit = pairs.vt_ends[v, b, func_distance_bin(bound, sizes.bin_um)]
                while k < limit:
                    tri = func_partner(pairs.vt_tri, pairs.vt_offset, sizes.vt_stride, sizes.counting, v, k, b)
                    candidate = True
                    if qd.static(sizes.scatter):
                        candidate = _triangle_overlap(pairs, origin[v, b], delta[v, b], tri, b)
                    if candidate:
                        ta = topology.tri_indices[tri, 0]
                        tb = topology.tri_indices[tri, 1]
                        tc = topology.tri_indices[tri, 2]
                        x = origin[v, b]
                        t1 = origin[ta, b]
                        t2 = origin[tb, b]
                        t3 = origin[tc, b]
                        dx = delta[v, b]
                        d1 = delta[ta, b]
                        d2 = delta[tb, b]
                        d3 = delta[tc, b]
                        # create_vertex_triangle_division_plane_closest_pt (NW/pk:2195-2231): n points toward the vertex
                        scale = _coordinate_scale(x, t1, t2, t3)
                        eps = func_dat_separation_epsilon(scale)
                        check = True
                        if qd.static(sizes.standalone and sizes.counting and not sizes.scatter):
                            check = _swept_overlap(
                                x,
                                x,
                                qd.min(t1, qd.min(t2, t3)),
                                qd.max(t1, qd.max(t2, t3)),
                                dx.norm_sqr(),
                                qd.max(d1.norm_sqr(), qd.max(d2.norm_sqr(), d3.norm_sqr())),
                                scale,
                                eps,
                            )
                        if check:
                            valid, n, triangle_support, gap = func_vertex_triangle_separator(x, t1, t2, t3, eps)
                            if valid:
                                approach_v = qd.max(-n.dot(dx), qd.f32(0.0))
                                approach_t = qd.max(qd.max(qd.max(n.dot(d1), n.dot(d2)), n.dot(d3)), qd.f32(0.0))
                                d = func_place_division_plane(n, triangle_support, gap, approach_v, approach_t, eps)
                                _lower_t(ts_bits, v, b, func_planar_t(x, dx, n, d, gamma, eps))
                                _lower_t(ts_bits, ta, b, func_planar_t(t1, d1, -n, d, gamma, eps))
                                _lower_t(ts_bits, tb, b, func_planar_t(t2, d2, -n, d, gamma, eps))
                                _lower_t(ts_bits, tc, b, func_planar_t(t3, d3, -n, d, gamma, eps))
                    k += sizes.vt_lanes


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
    func_planar_truncation_from(sizes, topology, pairs, state.ref_pos, state.displacement, state.ts_bits, gamma)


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


@qd.func
def func_incremental_position(
    state: NedoTruncationState,
    origin: qd.template(),
    delta: qd.template(),
    max_displacement: qd.template(),
    track_refresh: qd.template(),
    i,
    b,
):
    t = qd.bit_cast(state.ts_bits[i, b], qd.f32)
    direction = delta[i, b] * t
    offset = origin[i, b] - state.ref_pos[i, b]
    a = direction.dot(direction)
    end = offset + direction
    budget = qd.f32(1.0)
    if qd.sqrt(end.norm_sqr()) > max_displacement and a > qd.f32(0.0):
        b_coef = qd.f32(2.0) * offset.dot(direction)
        c_coef = offset.dot(offset) - max_displacement * max_displacement
        disc = qd.sqrt(qd.max(b_coef * b_coef - qd.f32(4.0) * a * c_coef, qd.f32(0.0)))
        root = qd.f32(0.0)
        if b_coef >= qd.f32(0.0):
            root = -qd.f32(2.0) * c_coef / qd.max(b_coef + disc, qd.f32(1.0e-30))
        else:
            root = (-b_coef + disc) / qd.max(qd.f32(2.0) * a, qd.f32(1.0e-30))
        budget = qd.min(qd.max(root, qd.f32(0.0)), qd.f32(1.0))
    new_pos = origin[i, b] + direction * budget
    displacement = new_pos - state.ref_pos[i, b]
    state.displacement[i, b] = displacement
    if qd.static(track_refresh):
        # A rounded position can lie just inside the radius even after clipping.
        limit = max_displacement * qd.f32(0.999999)
        if budget < 1.0 or displacement.norm_sqr() >= limit * limit:
            qd.atomic_max(state.refresh_a[b], 1)
    return new_pos


@qd.func
def func_apply_incremental_truncation(
    sizes: qd.template(),
    state: NedoTruncationState,
    origin: qd.template(),
    delta: qd.template(),
    pos: qd.template(),
    max_displacement: qd.template(),
    track_refresh: qd.template(),
):
    """Incremental DAT step from ``origin`` along ``delta * t``, clamped along the ray to stay inside the conservative
    ball ``|pos - ref_pos| <= max_displacement`` (matching ``zhojyu/nedo`` ``dat.py:_apply_truncation``). Keeps every
    vertex on its side of the ``origin`` separating planes and inside the detection ball, so the update is
    intersection-free without locking layers behind a stale ``ref_pos``.
    """
    if qd.static(track_refresh):
        for b in range(sizes.envs):
            state.refresh_a[b] = 0
    for i, b in qd.ndrange(sizes.particles, sizes.envs):
        pos[i, b] = func_incremental_position(state, origin, delta, max_displacement, track_refresh, i, b)


@qd.func
def func_p4_prepare_pass(
    sizes: qd.template(),
    pos: qd.template(),
    state: NedoTruncationState,
    active_envs: qd.template(),
    next_refresh: qd.template(),
):
    """Start a P4 DAT refresh pass for environments with ``active_envs[b] != 0``: reset ``ref_pos`` to the current
    ``pos``, set ``displacement`` to the remaining distance ``target - pos``, and clear ``next_refresh``.
    """
    for i, b in qd.ndrange(sizes.particles, sizes.envs):
        if i == 0:
            next_refresh[b] = 0
        if active_envs[b] != 0:
            p = pos[i, b]
            state.ref_pos[i, b] = p
            state.displacement[i, b] = state.target[i, b] - p


@qd.func
def func_apply_p4_truncation(
    sizes: qd.template(),
    state: NedoTruncationState,
    pos: qd.template(),
    max_displacement: qd.template(),
    masked: qd.template(),
    active_envs: qd.template(),
    next_refresh: qd.template(),
):
    """Apply one P4 DAT pass for active environments and flag ``next_refresh[b] = 1`` whenever any particle hits
    ``max_displacement`` and needs another detection + truncation pass.
    """
    for i, b in qd.ndrange(sizes.particles, sizes.envs):
        if _trunc_env_active(masked, active_envs, b):
            t = qd.bit_cast(state.ts_bits[i, b], qd.f32)
            d = state.displacement[i, b] * t
            length = qd.sqrt(d.norm_sqr())
            if length > max_displacement:
                d = d * max_displacement / length
                qd.atomic_max(next_refresh[b], 1)
            state.displacement[i, b] = d
            pos[i, b] = state.ref_pos[i, b] + d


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
