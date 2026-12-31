# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c.
"""Quadrants contact gradients, primitive boxes, DAT bounds/compaction, energy diagnostics, and control kernels."""

from dataclasses import dataclass

import quadrants as qd
import torch
from genesis.utils.misc import qd_isfinite

from eden.engine.solvers.nedo.collision.colliders import func_triangle_closest_point
from eden.engine.solvers.nedo.collision.qd_clip import clip as _qd_clip
from eden.engine.solvers.nedo.collision.self_contact import func_closest_point_edge_edge, without_fast_math
from eden.engine.solvers.nedo.garment.compat import launch_qd

V = qd.types.ndarray(dtype=qd.types.vector(3, qd.f32), ndim=1)
IntArray = qd.types.ndarray(dtype=qd.i32, ndim=1)
U32Array = qd.types.ndarray(dtype=qd.u32, ndim=1)
U64Array = qd.types.ndarray(dtype=qd.u64, ndim=1)
Box4U32 = qd.types.ndarray(dtype=qd.types.vector(4, qd.u32), ndim=1)
F = qd.types.ndarray(dtype=qd.f32, ndim=1)
M = qd.types.ndarray(dtype=qd.i32, ndim=2)
D = qd.types.ndarray(dtype=qd.f32, ndim=3)
Planes = qd.types.ndarray(dtype=qd.types.vector(3, qd.f32), ndim=2)
Values2D = qd.types.ndarray(dtype=qd.f32, ndim=2)

_SEP_EPS = 1.0e-6
_FP32_EPS = 1.1920929e-7
_ULP_FACTOR = 4.0
_MARGIN_SCALE = 1.0 / 0.94
_INF_F32 = 3.4028235e38
# Conservative 16-bit fixed-point AABB quantization: 1/4096 m (~0.244 mm) over [-8 m, +8 m].
# Out-of-range values saturate to [0, 65535], preserving zero false negatives for any finite coordinate.
_Q_SCALE = 4096.0
_Q_BIAS = 32768.0
_Q_MAX = 65535.0


@qd.func
def _sep_eps(scale: qd.f32) -> qd.f32:
    return qd.max(_SEP_EPS, _ULP_FACTOR * _FP32_EPS * scale)


@qd.func
def _f_to_ord(val: qd.f32) -> qd.i32:
    bits = qd.bit_cast(val, qd.i32)
    return bits if bits >= 0 else (bits ^ 0x7FFFFFFF)


@qd.func
def _ord_to_f(ordered: qd.i32) -> qd.f32:
    return qd.bit_cast(ordered if ordered >= 0 else (ordered ^ 0x7FFFFFFF), qd.f32)


@qd.func
def _q_lo(v: qd.f32) -> qd.u32:
    s = qd.floor(v * _Q_SCALE) + _Q_BIAS
    return qd.cast(qd.min(_Q_MAX, qd.max(0.0, s)), qd.u32)


@qd.func
def _q_hi(v: qd.f32) -> qd.u32:
    s = qd.ceil(v * _Q_SCALE) + _Q_BIAS
    return qd.cast(qd.min(_Q_MAX, qd.max(0.0, s)), qd.u32)


@qd.func
def _pack_axis(lo: qd.f32, hi: qd.f32) -> qd.u32:
    return _q_lo(lo) | (_q_hi(hi) << qd.u32(16))


@qd.func
def _pack_yz(lo_y: qd.f32, hi_y: qd.f32, lo_z: qd.f32, hi_z: qd.f32) -> qd.u64:
    py = qd.cast(_pack_axis(lo_y, hi_y), qd.u64)
    pz = qd.cast(_pack_axis(lo_z, hi_z), qd.u64)
    return py | (pz << qd.u64(32))


@qd.func
def _axis_overlaps(a: qd.u32, b: qd.u32) -> qd.i32:
    mask = qd.u32(0xFFFF)
    return 1 if ((a & mask) <= (b >> qd.u32(16)) and (b & mask) <= (a >> qd.u32(16))) else 0


@qd.func
def _yz_overlaps(a: qd.u64, b: qd.u64) -> qd.i32:
    ay = qd.cast(a & qd.u64(0xFFFFFFFF), qd.u32)
    by = qd.cast(b & qd.u64(0xFFFFFFFF), qd.u32)
    az = qd.cast(a >> qd.u64(32), qd.u32)
    bz = qd.cast(b >> qd.u64(32), qd.u32)
    return 1 if (_axis_overlaps(ay, by) != 0 and _axis_overlaps(az, bz) != 0) else 0


@qd.func
def _bucket_index(cutoff: qd.f32, bucket_radius: qd.f32) -> qd.i32:
    # Literal binary tree avoids allocating a 16-element local Vector per thread.
    r = cutoff / bucket_radius
    k = 0
    if r < 0.48:
        if r < 0.25:
            if r < 0.15:
                k = 0 if r < 0.10 else 1
            else:
                k = 2 if r < 0.20 else 3
        else:
            if r < 0.36:
                k = 4 if r < 0.30 else 5
            else:
                k = 6 if r < 0.42 else 7
    else:
        if r < 0.72:
            if r < 0.60:
                k = 8 if r < 0.54 else 9
            else:
                k = 10 if r < 0.66 else 11
        else:
            if r < 0.85:
                k = 12 if r < 0.78 else 13
            else:
                k = 14 if r < 0.92 else 15
    return k


@qd.func
def _contact_bucket_limit(
    drift_stats: qd.template(),
    bucket_ends: qd.template(),
    bucket_radius: qd.f32,
    contact_radius: qd.f32,
    is_ee: qd.template(),
    total: qd.i32,
) -> qd.i32:
    out = total
    if bucket_ends.shape[0] >= 32 and bucket_radius > 0.0:
        d2_bits = drift_stats[0]
        sc_bits = drift_stats[1]
        if (d2_bits & 0x7F800000) != 0x7F800000 and (sc_bits & 0x7F800000) != 0x7F800000:
            d2 = qd.bit_cast(d2_bits, qd.f32)
            sc = qd.bit_cast(sc_bits, qd.f32)
            wx = _ord_to_f(drift_stats[5]) - _ord_to_f(drift_stats[2])
            wy = _ord_to_f(drift_stats[6]) - _ord_to_f(drift_stats[3])
            wz = _ord_to_f(drift_stats[7]) - _ord_to_f(drift_stats[4])
            w_rel = qd.sqrt(qd.max(0.0, wx * wx + wy * wy + wz * wz))
            d_bound = 2.0 * qd.sqrt(qd.max(0.0, d2))
            if qd_isfinite(w_rel) and w_rel < d_bound:
                d_bound = w_rel
            eps = _sep_eps(sc)
            cutoff = (contact_radius + d_bound) * 1.001 + 48.0 * eps + 1.0e-5 * sc
            k = _bucket_index(cutoff, bucket_radius)
            lim = bucket_ends[(16 if qd.static(is_ee) else 0) + k]
            out = qd.min(out, lim)
    return out


@qd.func
def _dat_bucket_limit(
    stats: qd.template(),
    bucket_ends: qd.template(),
    bucket_radius: qd.f32,
    is_ee: qd.template(),
    total: qd.i32,
) -> qd.i32:
    out = total
    if bucket_ends.shape[0] >= 32 and bucket_radius > 0.0:
        d2_bits = stats[0]
        s2_bits = stats[1]
        sc_bits = stats[2]
        if (
            (d2_bits & 0x7F800000) != 0x7F800000
            and (s2_bits & 0x7F800000) != 0x7F800000
            and (sc_bits & 0x7F800000) != 0x7F800000
        ):
            d2 = qd.bit_cast(d2_bits, qd.f32)
            s2 = qd.bit_cast(s2_bits, qd.f32)
            sc = qd.bit_cast(sc_bits, qd.f32)
            wx = _ord_to_f(stats[6]) - _ord_to_f(stats[3])
            wy = _ord_to_f(stats[7]) - _ord_to_f(stats[4])
            wz = _ord_to_f(stats[8]) - _ord_to_f(stats[5])
            w_rel = qd.sqrt(qd.max(0.0, wx * wx + wy * wy + wz * wz))
            d_bound = 2.0 * qd.sqrt(qd.max(0.0, d2))
            if qd_isfinite(w_rel) and w_rel < d_bound:
                d_bound = w_rel
            s_max = qd.sqrt(qd.max(0.0, s2))
            eps = _sep_eps(sc)
            cutoff = (d_bound + 2.0 * s_max) * 1.001 + 68.0 * eps + 1.0e-5 * sc
            k = _bucket_index(cutoff, bucket_radius)
            lim = bucket_ends[(16 if qd.static(is_ee) else 0) + k]
            out = qd.min(out, lim)
    return out


# ----------------------------------------------------------------------------------------------------------------
# Tiny control-flow & body-Laplacian kernels
# ----------------------------------------------------------------------------------------------------------------


@qd.kernel
def begin(size: qd.template(), status: IntArray, limit: qd.i32):
    for i in range(size):
        if i == 0:
            status[0] = 0
            status[1] = 0
            status[2] = limit
            status[3] = 0
            if status.shape[0] > 7:
                status[7] = 0  # Count joint detections for this step, independent of host reads.


@qd.kernel
def predictor_init(
    size: qd.template(), refresh: IntArray, remaining: IntArray, status: IntArray, cond: IntArray, max_extra: qd.i32
):
    for i in range(size):
        if i == 0:
            remaining[0] = max_extra
            cond[0] = 1 if (refresh[0] != 0 and max_extra > 0 and status[1] == 0) else 0


@qd.kernel
def predictor_advance(size: qd.template(), refresh: IntArray, remaining: IntArray, status: IntArray, cond: IntArray):
    for i in range(size):
        if i == 0:
            rem = remaining[0] - 1
            remaining[0] = rem
            cond[0] = 1 if (refresh[0] != 0 and rem > 0 and status[1] == 0) else 0


@qd.kernel
def body_laplacian(size: qd.template(), x: V, target: V, edges: M, grad: V, nv: qd.i32, k_lap: qd.f32):
    for idx in range(size):
        u, v = edges[idx, 0], edges[idx, 1]
        d = k_lap * ((x[nv + u] - target[u]) - (x[nv + v] - target[v]))
        for axis in qd.static(range(3)):
            qd.atomic_add(grad[nv + u][axis], d[axis])
            qd.atomic_add(grad[nv + v][axis], -d[axis])


# ----------------------------------------------------------------------------------------------------------------
# Contact gradients + primitive boxes
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def _add_grad(grad: qd.template(), vertex: qd.i32, value):
    for axis in qd.static(range(3)):
        qd.atomic_add(grad[vertex][axis], value[axis])


@qd.func
def _vt_cull_and_closest(point, a, b, c, radius: qd.f32):
    lower = qd.min(a, qd.min(b, c))
    upper = qd.max(a, qd.max(b, c))
    mag = qd.max(
        1.0,
        qd.max(
            qd.max(qd.abs(point[0]), qd.max(qd.abs(point[1]), qd.abs(point[2]))),
            qd.max(
                qd.max(qd.abs(lower[0]), qd.max(qd.abs(lower[1]), qd.abs(lower[2]))),
                qd.max(qd.abs(upper[0]), qd.max(qd.abs(upper[1]), qd.abs(upper[2]))),
            ),
        ),
    )
    cutoff = radius + 40.0 * _sep_eps(mag)
    gap = qd.max(qd.max(lower - point, point - upper), qd.Vector.zero(qd.f32, 3))
    hit = 0
    sep = qd.Vector.zero(qd.f32, 3)
    bary = qd.Vector.zero(qd.f32, 3)
    if gap.dot(gap) <= cutoff * cutoff:
        ab, ac = b - a, c - a
        axis = ab.cross(ac)
        axis_sq = axis.dot(axis)
        edge_sq = qd.max(ab.dot(ab), qd.max(ac.dot(ac), (c - b).dot(c - b)))
        point_axis = (point - a).dot(axis)
        b_axis = ab.dot(axis)
        c_axis = ac.dot(axis)
        lower_axis = qd.min(0.0, qd.min(b_axis, c_axis))
        upper_axis = qd.max(0.0, qd.max(b_axis, c_axis))
        sep_axis = qd.max(0.0, qd.max(lower_axis - point_axis, point_axis - upper_axis))
        if not (axis_sq > 1.0e-6 * edge_sq * edge_sq and sep_axis * sep_axis > cutoff * cutoff * axis_sq):
            closest, bary = func_triangle_closest_point(a, b, c, point)
            sep = point - closest
            hit = 1
    return hit, sep, bary


@qd.func
def _ee_cull_and_closest(a, b, c, d, radius: qd.f32, edge_eps: qd.f32):
    lo1, hi1 = qd.min(a, b), qd.max(a, b)
    lo2, hi2 = qd.min(c, d), qd.max(c, d)
    mag = qd.max(
        1.0,
        qd.max(
            qd.max(
                qd.max(qd.abs(lo1[0]), qd.max(qd.abs(lo1[1]), qd.abs(lo1[2]))),
                qd.max(qd.abs(hi1[0]), qd.max(qd.abs(hi1[1]), qd.abs(hi1[2]))),
            ),
            qd.max(
                qd.max(qd.abs(lo2[0]), qd.max(qd.abs(lo2[1]), qd.abs(lo2[2]))),
                qd.max(qd.abs(hi2[0]), qd.max(qd.abs(hi2[1]), qd.abs(hi2[2]))),
            ),
        ),
    )
    cutoff = radius + 40.0 * _sep_eps(mag)
    gap = qd.max(qd.max(lo1 - hi2, lo2 - hi1), qd.Vector.zero(qd.f32, 3))
    hit = 0
    sep = qd.Vector.zero(qd.f32, 3)
    s = qd.f32(0.0)
    t = qd.f32(0.0)
    if gap.dot(gap) <= cutoff * cutoff:
        ab, cd = b - a, d - c
        axis = ab.cross(cd)
        axis_sq = axis.dot(axis)
        b_axis = ab.dot(axis)
        c_axis, d_axis = (c - a).dot(axis), (d - a).dot(axis)
        sep_axis = qd.max(
            0.0,
            qd.max(qd.min(0.0, b_axis) - qd.max(c_axis, d_axis), qd.min(c_axis, d_axis) - qd.max(0.0, b_axis)),
        )
        if not (axis_sq > 1.0e-8 * ab.dot(ab) * cd.dot(cd) and sep_axis * sep_axis > cutoff * cutoff * axis_sq):
            s, t, _ = func_closest_point_edge_edge(a, b, c, d, edge_eps)
            sep = (a + s * ab) - (c + t * cd)
            hit = 1
    return hit, sep, s, t


@qd.func
def _scatter_contact_grad(
    sep,
    i0: qd.i32,
    i1: qd.i32,
    i2: qd.i32,
    i3: qd.i32,
    w0: qd.f32,
    w1: qd.f32,
    w2: qd.f32,
    w3: qd.f32,
    x: qd.template(),
    current: qd.template(),
    radius: qd.f32,
    stiffness: qd.f32,
    friction: qd.f32,
    epsilon: qd.f32,
    grad: qd.template(),
):
    dist = sep.norm()
    if qd_isfinite(dist) and dist < radius:
        pen = qd.max(radius - dist, 0.0)
        load = stiffness * (pen / radius) * pen
        normal = qd.Vector.zero(qd.f32, 3)
        if dist > 0.0:
            normal = sep / dist
        else:
            load = 0.0
        rel = (
            w0 * (x[i0] - current[i0])
            + w1 * (x[i1] - current[i1])
            + w2 * (x[i2] - current[i2])
            + w3 * (x[i3] - current[i3])
        )
        tangent = rel - rel.dot(normal) * normal
        tlen = tangent.norm()
        slip = qd.Vector.zero(qd.f32, 3)
        if tlen > 0.0:
            fload = friction * load
            deriv = fload
            if tlen < epsilon:
                ratio = qd.min(tlen / epsilon, 1.0)
                deriv = fload * ratio * (2.0 - ratio)
            g = deriv * (tangent / tlen)
            slip = g - g.dot(normal) * normal
        force = -load * normal + slip
        _add_grad(grad, i0, w0 * force)
        _add_grad(grad, i1, w1 * force)
        _add_grad(grad, i2, w2 * force)
        _add_grad(grad, i3, w3 * force)


@qd.kernel
def build_primitive_boxes(
    size: qd.template(),
    x: V,
    reference: V,
    faces: M,
    edges: M,
    vert_hx: U32Array,
    vert_hyz: U64Array,
    face_hx: U32Array,
    face_hyz: U64Array,
    edge_hx: U32Array,
    edge_hyz: U64Array,
    radius: qd.f32,
    drift_stats: IntArray,
):
    qd.loop_config(block_dim=256)
    for idx in range(size):
        if idx < vert_hx.shape[0]:
            p = x[idx]
            vert_hx[idx] = _pack_axis(p[0], p[0])
            vert_hyz[idx] = _pack_yz(p[1], p[1], p[2], p[2])

        if idx < face_hx.shape[0]:
            a, b, c = x[faces[idx, 0]], x[faces[idx, 1]], x[faces[idx, 2]]
            lo = qd.min(a, qd.min(b, c))
            hi = qd.max(a, qd.max(b, c))
            mag = qd.max(
                1.0,
                qd.max(
                    qd.max(qd.abs(lo[0]), qd.max(qd.abs(lo[1]), qd.abs(lo[2]))),
                    qd.max(qd.abs(hi[0]), qd.max(qd.abs(hi[1]), qd.abs(hi[2]))),
                ),
            )
            pad = radius + 48.0 * _sep_eps(mag + radius) + 1.0e-5 * mag
            face_hx[idx] = _pack_axis(lo[0] - pad, hi[0] + pad)
            face_hyz[idx] = _pack_yz(lo[1] - pad, hi[1] + pad, lo[2] - pad, hi[2] + pad)

        if idx < edge_hx.shape[0]:
            ea, eb = x[edges[idx, 0]], x[edges[idx, 1]]
            lo = qd.min(ea, eb)
            hi = qd.max(ea, eb)
            mag = qd.max(
                1.0,
                qd.max(
                    qd.max(qd.abs(lo[0]), qd.max(qd.abs(lo[1]), qd.abs(lo[2]))),
                    qd.max(qd.abs(hi[0]), qd.max(qd.abs(hi[1]), qd.abs(hi[2]))),
                ),
            )
            pad = 0.5 * radius + 24.0 * _sep_eps(mag + radius) + 1.0e-5 * mag
            edge_hx[idx] = _pack_axis(lo[0] - pad, hi[0] + pad)
            edge_hyz[idx] = _pack_yz(lo[1] - pad, hi[1] + pad, lo[2] - pad, hi[2] + pad)

        if reference.shape[0] > 0 and (idx - (idx & 255)) < reference.shape[0]:
            d2 = qd.f32(0.0)
            sc = qd.f32(1.0)
            lx = qd.f32(_INF_F32)
            ly = qd.f32(_INF_F32)
            lz = qd.f32(_INF_F32)
            hx = qd.f32(-_INF_F32)
            hy = qd.f32(-_INF_F32)
            hz = qd.f32(-_INF_F32)
            has_nonfinite = 0
            if idx < reference.shape[0]:
                p = x[idx]
                r = p - reference[idx]
                d2 = r.dot(r)
                sc = qd.max(1.0, qd.max(qd.abs(p[0]), qd.max(qd.abs(p[1]), qd.abs(p[2]))))
                if not (qd_isfinite(d2) and qd_isfinite(sc)):
                    has_nonfinite = 1
                    d2 = qd.f32(0.0)
                    sc = qd.f32(1.0)
                else:
                    lx = hx = r[0]
                    ly = hy = r[1]
                    lz = hz = r[2]

            d2 = qd.simt.block.reduce_max(d2, 256, qd.f32)
            sc = qd.simt.block.reduce_max(sc, 256, qd.f32)
            lx = qd.simt.block.reduce_min(lx, 256, qd.f32)
            ly = qd.simt.block.reduce_min(ly, 256, qd.f32)
            lz = qd.simt.block.reduce_min(lz, 256, qd.f32)
            hx = qd.simt.block.reduce_max(hx, 256, qd.f32)
            hy = qd.simt.block.reduce_max(hy, 256, qd.f32)
            hz = qd.simt.block.reduce_max(hz, 256, qd.f32)
            nonfinite_any = qd.simt.block.reduce_max(has_nonfinite, 256, qd.i32)

            if (idx & 255) == 0:
                if nonfinite_any != 0:
                    qd.atomic_max(drift_stats[0], 0x7F800000)
                    qd.atomic_max(drift_stats[1], 0x7F800000)
                else:
                    if d2 > 0.0:
                        qd.atomic_max(drift_stats[0], qd.bit_cast(d2, qd.i32))
                    qd.atomic_max(drift_stats[1], qd.bit_cast(sc, qd.i32))
                    if lx < _INF_F32:
                        qd.atomic_min(drift_stats[2], _f_to_ord(lx))
                        qd.atomic_min(drift_stats[3], _f_to_ord(ly))
                        qd.atomic_min(drift_stats[4], _f_to_ord(lz))
                        qd.atomic_max(drift_stats[5], _f_to_ord(hx))
                        qd.atomic_max(drift_stats[6], _f_to_ord(hy))
                        qd.atomic_max(drift_stats[7], _f_to_ord(hz))


@qd.kernel
def vt_gradient(
    size: qd.template(),
    coupled: qd.template(),
    x: V,
    current: V,
    faces: M,
    vert_hx: U32Array,
    vert_hyz: U64Array,
    face_hx: U32Array,
    face_hyz: U64Array,
    vertices: IntArray,
    face_ids: IntArray,
    nv: qd.i32,
    nf: qd.i32,
    cloth_radius: qd.f32,
    cloth_stiffness: qd.f32,
    cloth_friction: qd.f32,
    body_radius: qd.f32,
    body_stiffness: qd.f32,
    body_friction: qd.f32,
    epsilon: qd.f32,
    pair_counts: IntArray,
    drift_stats: IntArray,
    bucket_ends: IntArray,
    bucket_radius: qd.f32,
    stride: qd.i32,
    grad: V,
):
    qd.loop_config(block_dim=256)
    for tid in range(size):
        vertex_count = vertices.shape[0]
        if pair_counts.shape[0] > 0:
            vertex_count = pair_counts[0]
        max_rad = qd.max(cloth_radius, body_radius) if qd.static(coupled) else cloth_radius
        vertex_count = _contact_bucket_limit(drift_stats, bucket_ends, bucket_radius, max_rad, False, vertex_count)
        pair = tid
        while pair < vertex_count:
            v_id = vertices[pair]
            face = face_ids[pair]
            if _axis_overlaps(vert_hx[v_id], face_hx[face]) != 0:  # noqa: SIM102
                if _yz_overlaps(vert_hyz[v_id], face_hyz[face]) != 0:
                    radius = cloth_radius
                    stiffness = cloth_stiffness
                    friction = cloth_friction
                    if qd.static(coupled):  # noqa: SIM102
                        if not (v_id < nv and face < nf):
                            radius = body_radius
                            stiffness = body_stiffness
                            friction = body_friction
                    if stiffness != 0.0:
                        i1 = faces[face, 0]
                        i2 = faces[face, 1]
                        i3 = faces[face, 2]
                        hit, sep, bary = _vt_cull_and_closest(x[v_id], x[i1], x[i2], x[i3], radius)
                        if hit != 0:
                            _scatter_contact_grad(
                                sep,
                                v_id,
                                i1,
                                i2,
                                i3,
                                1.0,
                                -bary[0],
                                -bary[1],
                                -bary[2],
                                x,
                                current,
                                radius,
                                stiffness,
                                friction,
                                epsilon,
                                grad,
                            )
            pair += stride


@qd.kernel
def ee_gradient(
    size: qd.template(),
    coupled: qd.template(),
    x: V,
    current: V,
    edges: M,
    edge_hx: U32Array,
    edge_hyz: U64Array,
    first_edges: IntArray,
    second_edges: IntArray,
    ne: qd.i32,
    cloth_radius: qd.f32,
    cloth_stiffness: qd.f32,
    cloth_friction: qd.f32,
    body_radius: qd.f32,
    body_stiffness: qd.f32,
    body_friction: qd.f32,
    epsilon: qd.f32,
    edge_eps: qd.f32,
    pair_counts: IntArray,
    drift_stats: IntArray,
    bucket_ends: IntArray,
    bucket_radius: qd.f32,
    stride: qd.i32,
    grad: V,
):
    qd.loop_config(block_dim=256)
    for tid in range(size):
        edge_count = first_edges.shape[0]
        if pair_counts.shape[0] > 0:
            edge_count = pair_counts[1]
        max_rad = qd.max(cloth_radius, body_radius) if qd.static(coupled) else cloth_radius
        edge_count = _contact_bucket_limit(drift_stats, bucket_ends, bucket_radius, max_rad, True, edge_count)
        row = tid
        while row < edge_count:
            first = first_edges[row]
            second = second_edges[row]
            if _axis_overlaps(edge_hx[first], edge_hx[second]) != 0:  # noqa: SIM102
                if _yz_overlaps(edge_hyz[first], edge_hyz[second]) != 0:
                    radius = cloth_radius
                    stiffness = cloth_stiffness
                    friction = cloth_friction
                    if qd.static(coupled):  # noqa: SIM102
                        if not (first < ne and second < ne):
                            radius = body_radius
                            stiffness = body_stiffness
                            friction = body_friction
                    if stiffness != 0.0:
                        i0 = edges[first, 0]
                        i1 = edges[first, 1]
                        i2 = edges[second, 0]
                        i3 = edges[second, 1]
                        hit, sep, s, t = _ee_cull_and_closest(x[i0], x[i1], x[i2], x[i3], radius, edge_eps)
                        if hit != 0:
                            _scatter_contact_grad(
                                sep,
                                i0,
                                i1,
                                i2,
                                i3,
                                1.0 - s,
                                s,
                                t - 1.0,
                                -t,
                                x,
                                current,
                                radius,
                                stiffness,
                                friction,
                                epsilon,
                                grad,
                            )
            row += stride


# ----------------------------------------------------------------------------------------------------------------
# DAT swept primitive boxes (packed vec4(u32)) + warp-ballot pair compaction
# ----------------------------------------------------------------------------------------------------------------


@qd.kernel
def dat_bounds(
    size: qd.template(),
    reference: V,
    proposed: V,
    origin: V,
    dx: V,
    vert_boxes: Box4U32,
    fractions: F,
    refresh: IntArray,
    stats: IntArray,
    faces: M,
    edges: M,
    face_boxes: Box4U32,
    edge_boxes: Box4U32,
    vertex_threads: qd.i32,
    face_threads: qd.i32,
):
    qd.loop_config(block_dim=256)
    for tid in range(size):
        if tid < vertex_threads:
            n = origin.shape[0]
            d2 = qd.f32(0.0)
            s2 = qd.f32(0.0)
            sc = qd.f32(1.0)
            lx = qd.f32(_INF_F32)
            ly = qd.f32(_INF_F32)
            lz = qd.f32(_INF_F32)
            hx = qd.f32(-_INF_F32)
            hy = qd.f32(-_INF_F32)
            hz = qd.f32(-_INF_F32)
            nonfinite_d = 0
            nonfinite_s = 0
            if tid < n:
                p = origin[tid]
                prop = proposed[tid]
                ref = reference[tid]
                d = prop - p
                dx[tid] = d
                fractions[tid] = 1.0
                s2 = d.dot(d)
                r = p - ref
                d2 = r.dot(r)
                sc = qd.max(1.0, qd.max(qd.abs(p[0]), qd.max(qd.abs(p[1]), qd.abs(p[2]))))
                motion = qd.sqrt(qd.max(0.0, s2))
                eps = _sep_eps(sc)
                pad = (motion + 24.0 * eps) * _MARGIN_SCALE + 1.0e-5 * sc
                vert_boxes[tid] = qd.Vector(
                    [
                        _pack_axis(p[0] - pad, p[0] + pad),
                        _pack_axis(p[1] - pad, p[1] + pad),
                        _pack_axis(p[2] - pad, p[2] + pad),
                        qd.bit_cast(motion, qd.u32),
                    ],
                    dt=qd.u32,
                )
                if not (qd_isfinite(d2) and qd_isfinite(sc)):
                    nonfinite_d = 1
                    d2 = qd.f32(0.0)
                    sc = qd.f32(1.0)
                else:
                    lx = hx = r[0]
                    ly = hy = r[1]
                    lz = hz = r[2]
                if not qd_isfinite(s2):
                    nonfinite_s = 1
                    s2 = qd.f32(0.0)
                if tid == 0:
                    refresh[0] = 0
                    if refresh.shape[0] > 1:
                        refresh[1] = 0

            d2 = qd.simt.block.reduce_max(d2, 256, qd.f32)
            s2 = qd.simt.block.reduce_max(s2, 256, qd.f32)
            sc = qd.simt.block.reduce_max(sc, 256, qd.f32)
            lx = qd.simt.block.reduce_min(lx, 256, qd.f32)
            ly = qd.simt.block.reduce_min(ly, 256, qd.f32)
            lz = qd.simt.block.reduce_min(lz, 256, qd.f32)
            hx = qd.simt.block.reduce_max(hx, 256, qd.f32)
            hy = qd.simt.block.reduce_max(hy, 256, qd.f32)
            hz = qd.simt.block.reduce_max(hz, 256, qd.f32)
            nf_d = qd.simt.block.reduce_max(nonfinite_d, 256, qd.i32)
            nf_s = qd.simt.block.reduce_max(nonfinite_s, 256, qd.i32)

            if (tid & 255) == 0:
                if nf_d != 0:
                    qd.atomic_max(stats[0], 0x7F800000)
                    qd.atomic_max(stats[2], 0x7F800000)
                else:
                    if d2 > 0.0:
                        qd.atomic_max(stats[0], qd.bit_cast(d2, qd.i32))
                    qd.atomic_max(stats[2], qd.bit_cast(sc, qd.i32))
                    if lx < _INF_F32:
                        qd.atomic_min(stats[3], _f_to_ord(lx))
                        qd.atomic_min(stats[4], _f_to_ord(ly))
                        qd.atomic_min(stats[5], _f_to_ord(lz))
                        qd.atomic_max(stats[6], _f_to_ord(hx))
                        qd.atomic_max(stats[7], _f_to_ord(hy))
                        qd.atomic_max(stats[8], _f_to_ord(hz))
                if nf_s != 0:
                    qd.atomic_max(stats[1], 0x7F800000)
                elif s2 > 0.0:
                    qd.atomic_max(stats[1], qd.bit_cast(s2, qd.i32))
        else:
            i = tid - vertex_threads
            if i < face_threads:
                if i < faces.shape[0]:
                    a, b, c = faces[i, 0], faces[i, 1], faces[i, 2]
                    p, q, r = origin[a], origin[b], origin[c]
                    m2 = qd.max(
                        (proposed[a] - p).norm_sqr(),
                        qd.max((proposed[b] - q).norm_sqr(), (proposed[c] - r).norm_sqr()),
                    )
                    motion = qd.sqrt(qd.max(0.0, m2))
                    lo = qd.min(p, qd.min(q, r))
                    hi = qd.max(p, qd.max(q, r))
                    sc = qd.max(
                        1.0,
                        qd.max(
                            qd.max(qd.abs(lo[0]), qd.max(qd.abs(lo[1]), qd.abs(lo[2]))),
                            qd.max(qd.abs(hi[0]), qd.max(qd.abs(hi[1]), qd.abs(hi[2]))),
                        ),
                    )
                    ext = qd.max(hi[0] - lo[0], qd.max(hi[1] - lo[1], hi[2] - lo[2]))
                    pad = (motion + 24.0 * _sep_eps(sc) + 0.01 * ext) * _MARGIN_SCALE + 1.0e-5 * sc
                    face_boxes[i] = qd.Vector(
                        [
                            _pack_axis(lo[0] - pad, hi[0] + pad),
                            _pack_axis(lo[1] - pad, hi[1] + pad),
                            _pack_axis(lo[2] - pad, hi[2] + pad),
                            qd.bit_cast(motion, qd.u32),
                        ],
                        dt=qd.u32,
                    )
            else:
                j = i - face_threads
                if j < edges.shape[0]:
                    u, v = edges[j, 0], edges[j, 1]
                    pu, pv = origin[u], origin[v]
                    m2 = qd.max((proposed[u] - pu).norm_sqr(), (proposed[v] - pv).norm_sqr())
                    motion = qd.sqrt(qd.max(0.0, m2))
                    lo = qd.min(pu, pv)
                    hi = qd.max(pu, pv)
                    sc = qd.max(
                        1.0,
                        qd.max(
                            qd.max(qd.abs(lo[0]), qd.max(qd.abs(lo[1]), qd.abs(lo[2]))),
                            qd.max(qd.abs(hi[0]), qd.max(qd.abs(hi[1]), qd.abs(hi[2]))),
                        ),
                    )
                    ext = qd.max(hi[0] - lo[0], qd.max(hi[1] - lo[1], hi[2] - lo[2]))
                    pad = (motion + 24.0 * _sep_eps(sc) + 0.01 * ext) * _MARGIN_SCALE + 1.0e-5 * sc
                    edge_boxes[j] = qd.Vector(
                        [
                            _pack_axis(lo[0] - pad, hi[0] + pad),
                            _pack_axis(lo[1] - pad, hi[1] + pad),
                            _pack_axis(lo[2] - pad, hi[2] + pad),
                            qd.bit_cast(motion, qd.u32),
                        ],
                        dt=qd.u32,
                    )


@qd.func
def _reserve_slot(ok, lane, stats: qd.template(), counter):
    # One atomic reservation per warp. The caller writes only for participating lanes.
    mask = qd.cast(qd.simt.warp.ballot(ok), qd.u32)
    slot = 0
    if mask != qd.u32(0):
        if lane == 0:
            slot = qd.atomic_add(stats[counter], qd.i32(qd.math.popcnt(mask)))
        prefix = (qd.u32(1) << qd.u32(lane)) - qd.u32(1)
        slot = qd.simt.warp.shfl_sync_i32(qd.u32(0xFFFFFFFF), slot, 0) + qd.i32(qd.math.popcnt(mask & prefix))
    return slot


@qd.func
def _compact_list_ballot(
    tid: qd.i32,
    stride: qd.i32,
    boxes_a: qd.template(),
    boxes_b: qd.template(),
    ids_a: qd.template(),
    ids_b: qd.template(),
    pair_counts: qd.template(),
    stats: qd.template(),
    bucket_ends: qd.template(),
    bucket_radius: qd.f32,
    is_ee: qd.template(),
    surv: qd.template(),
):
    total = ids_a.shape[0]
    if pair_counts.shape[0] > 0:
        total = pair_counts[1 if qd.static(is_ee) else 0]
    count = _dat_bucket_limit(stats, bucket_ends, bucket_radius, is_ee, total)
    lane = tid & 31
    warp_base_tid = tid - lane
    surv_cap = surv.shape[0]
    cnt_slot = 10 if qd.static(is_ee) else 9
    ovf_bit = 2 if qd.static(is_ee) else 1

    base = warp_base_tid
    while base < count:
        pair = base + lane
        ok = 0
        if pair < count:
            ia = ids_a[pair]
            ib = ids_b[pair]
            b0 = boxes_a[ia]
            b1 = boxes_b[ib]
            if ((b0[3] | b1[3]) & qd.u32(0x7FFFFFFF)) != qd.u32(0):  # noqa: SIM102
                if (
                    _axis_overlaps(b0[0], b1[0]) != 0
                    and _axis_overlaps(b0[1], b1[1]) != 0
                    and _axis_overlaps(b0[2], b1[2]) != 0
                ):
                    ok = 1
        pos = _reserve_slot(ok, lane, stats, cnt_slot)
        if ok != 0:
            if pos < surv_cap:
                surv[pos] = pair
            else:
                qd.atomic_or(stats[11], ovf_bit)
        base += stride


@qd.kernel
def dat_compact(
    size: qd.template(),
    vert_boxes: Box4U32,
    face_boxes: Box4U32,
    edge_boxes: Box4U32,
    v: IntArray,
    f: IntArray,
    a: IntArray,
    b: IntArray,
    counts: IntArray,
    stats: IntArray,
    ends: IntArray,
    radius: qd.f32,
    stride: qd.i32,
    vt: IntArray,
    ee: IntArray,
):
    qd.loop_config(block_dim=256)
    for tid in range(size):
        if stats[1] != 0:
            _compact_list_ballot(tid, stride, vert_boxes, face_boxes, v, f, counts, stats, ends, radius, False, vt)
            _compact_list_ballot(tid, stride, edge_boxes, edge_boxes, a, b, counts, stats, ends, radius, True, ee)


# ----------------------------------------------------------------------------------------------------------------
# Diagnostic physical energy evaluation (runs outside the CUDA graph on metric frames only)
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def _contact_energy_and_load(dist: qd.f32, radius: qd.f32, stiffness: qd.f32):
    pen = qd.max(radius - dist, 0.0)
    load = stiffness * (pen / radius) * pen
    return load * pen / 3.0, load


@qd.func
def _friction_energy(rel, normal, fload: qd.f32, eps: qd.f32) -> qd.f32:
    tangent = rel - rel.dot(normal) * normal
    dist = tangent.norm()
    ratio = qd.min(dist / eps, 1.0)
    val = fload * (dist - eps / 3.0)
    if dist < eps:
        val = fload * dist * ratio * (1.0 - ratio / 3.0)
    return val


@qd.kernel
def physical_values(
    size: qd.i32,  # Active contact counts vary at each measurement.
    x: V,
    inertial: V,
    current: V,
    mass: F,
    faces: M,
    dm: D,
    area: F,
    hinges: M,
    bending_weight: F,
    edges: M,
    vertices: IntArray,
    face_ids: IntArray,
    first_edges: IntArray,
    second_edges: IntArray,
    points: Planes,
    body_disp: Planes,
    normals: Planes,
    dt: qd.f32,
    epsilon: qd.f32,
    gravity: qd.f32,
    mu: qd.f32,
    bulk: qd.f32,
    slope: qd.f32,
    body_radius: qd.f32,
    cloth_radius: qd.f32,
    body_k: qd.f32,
    cloth_k: qd.f32,
    body_friction: qd.f32,
    cloth_friction: qd.f32,
    edge_eps: qd.f32,
    values: Values2D,
):
    for idx in range(size):
        if idx < x.shape[0]:
            d = x[idx] - inertial[idx]
            values[0, idx] = mass[idx] * d.dot(d) / (2.0 * dt * dt)
            values[3, idx] = gravity * mass[idx] * x[idx][1]
            if points.shape[0] > 0:
                be = qd.f32(0.0)
                bw = qd.f32(0.0)
                for c in range(points.shape[1]):
                    n = normals[idx, c]
                    gap = (x[idx] - points[idx, c]).dot(n)
                    val, load = _contact_energy_and_load(gap, body_radius, body_k)
                    if load > 0.0:
                        be += val
                        bw += _friction_energy(
                            x[idx] - current[idx] - body_disp[idx, c], n, body_friction * load, epsilon
                        )
                values[4, idx] = be
                values[5, idx] = bw
        if idx < faces.shape[0]:
            i, j, k = faces[idx, 0], faces[idx, 1], faces[idx, 2]
            a, b = x[j] - x[i], x[k] - x[i]
            f0 = a * dm[idx, 0, 0] + b * dm[idx, 1, 0]
            f1 = a * dm[idx, 0, 1] + b * dm[idx, 1, 1]
            cross = f0.cross(f1)
            det = cross.dot(cross)
            ratio = qd.sqrt(qd.max(det, 1.0e-20))
            inv = f0.dot(f0) + f1.dot(f1)
            dens = 0.5 * mu * (inv - 2.0 * ratio) + 0.5 * bulk * (ratio - 1.0) * (ratio - 1.0)
            if det < 1.0e-20:
                dens += slope * (det - 1.0e-20)
            values[1, idx] = area[idx] * dens
        if idx < hinges.shape[0]:
            i, j, k, fourth = hinges[idx, 0], hinges[idx, 1], hinges[idx, 2], hinges[idx, 3]
            first = (x[k] - x[i]).cross(x[fourth] - x[i])
            second = (x[fourth] - x[j]).cross(x[k] - x[j])
            edge = x[fourth] - x[k]
            al, bl, el = first.norm(), second.norm(), edge.norm()
            if al >= 1.0e-6 and bl >= 1.0e-6 and el >= 1.0e-6:
                n1, n2, tan = first / al, second / bl, edge / el
                angle = qd.atan2(tan.dot(n1.cross(n2)), n1.dot(n2))
                values[2, idx] = 0.5 * bending_weight[idx] * angle * angle
        v_count = vertices.shape[0]
        if cloth_k != 0.0 and idx < v_count + first_edges.shape[0]:
            hit = 0
            sep = qd.Vector.zero(qd.f32, 3)
            i0 = i1 = i2 = i3 = 0
            w0 = w1 = w2 = w3 = qd.f32(0.0)
            if idx < v_count:
                f_id = face_ids[idx]
                i0, i1, i2, i3 = vertices[idx], faces[f_id, 0], faces[f_id, 1], faces[f_id, 2]
                hit, sep, bary = _vt_cull_and_closest(x[i0], x[i1], x[i2], x[i3], cloth_radius)
                w0, w1, w2, w3 = 1.0, -bary[0], -bary[1], -bary[2]
            else:
                row = idx - v_count
                e0, e1 = first_edges[row], second_edges[row]
                i0, i1, i2, i3 = edges[e0, 0], edges[e0, 1], edges[e1, 0], edges[e1, 1]
                hit, sep, s, t = _ee_cull_and_closest(x[i0], x[i1], x[i2], x[i3], cloth_radius, edge_eps)
                w0, w1, w2, w3 = 1.0 - s, s, t - 1.0, -t
            if hit != 0:
                dist = sep.norm()
                bin_col = idx % values.shape[1]
                if not qd_isfinite(dist):
                    qd.atomic_add(values[6, bin_col], dist)
                elif dist < cloth_radius:
                    val, load = _contact_energy_and_load(dist, cloth_radius, cloth_k)
                    normal = sep / dist if dist > 0.0 else qd.Vector.zero(qd.f32, 3)
                    if dist <= 0.0:
                        load = 0.0
                    rel = (
                        w0 * (x[i0] - current[i0])
                        + w1 * (x[i1] - current[i1])
                        + w2 * (x[i2] - current[i2])
                        + w3 * (x[i3] - current[i3])
                    )
                    work = _friction_energy(rel, normal, cloth_friction * load, epsilon)
                    qd.atomic_add(values[6, bin_col], val)
                    qd.atomic_add(values[7, bin_col], work)


# ----------------------------------------------------------------------------------------------------------------
# Pure-Quadrants Divide-and-Truncate workspace & graph projector
# ----------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Projection:
    positions: torch.Tensor
    needs_refresh: torch.Tensor


class DATWorkspace:
    """Persistent geometry and scratch arrays for Divide and Truncate."""

    def __init__(self, model, *, query_radius: float = 0.02, gamma: float = 0.85):
        self.query_radius = query_radius
        self.gamma = gamma
        self._faces_i32 = model.faces.to(torch.int32).contiguous()
        self._edges_i32 = model.edges.to(torch.int32).contiguous()

        num_verts = len(model.rest)
        dev = model.rest.device
        self._displacement = model.rest.new_empty((num_verts, 3))
        self._vert_boxes = torch.empty((num_verts, 4), dtype=torch.uint32, device=dev)
        self._fractions = model.rest.new_empty(num_verts)
        self._face_boxes = torch.empty((len(self._faces_i32), 4), dtype=torch.uint32, device=dev)
        self._edge_boxes = torch.empty((len(self._edges_i32), 4), dtype=torch.uint32, device=dev)
        self._stats = torch.tensor(
            [0, 0, 0, 0x7F800000, 0x7F800000, 0x7F800000, -0x7F800001, -0x7F800001, -0x7F800001, 0, 0, 0],
            dtype=torch.int32,
            device=dev,
        )

    @property
    def radius(self) -> float:
        return self.gamma * self.query_radius * 0.5


class GarmentDAT:
    """Pure-Quadrants Divide-and-Truncate projector for a recorded garment graph."""

    def __init__(self, workspace: DATWorkspace, pairs):
        self.workspace = workspace
        self.fraction_bits = workspace._fractions.view(torch.int32)
        self.gamma = workspace.gamma
        self.query_radius = workspace.query_radius
        self.radius = workspace.radius
        self.ids = list(pairs.tensors())
        self.vt = torch.empty_like(self.ids[0])
        self.ee = torch.empty_like(self.ids[2])
        sms = torch.cuda.get_device_properties(self.vt.device).multi_processor_count if self.vt.is_cuda else 1
        self.filter_threads = sms * 4 * 256
        self.clip_threads = sms * 8 * 128

        # The gradient and DAT passes run serially. Reuse the swept-box storage
        # as disjoint packed X and YZ arrays until the next projection.
        self.vertex_bounds = self._packed_views(workspace._vert_boxes)
        self.face_bounds = self._packed_views(workspace._face_boxes)
        self.edge_bounds = self._packed_views(workspace._edge_boxes)
        self.sms = sms

    @staticmethod
    def _packed_views(boxes):
        n = len(boxes)
        words = boxes.flatten()
        return words[:n], words[2 * n :].view(torch.uint64)

    def add_gradients(self, snapshot, x, previous, grad, counts, drift, model, edge_eps, *, joint=False):
        """Accumulate the active bucketed pairs for cloth or a joint surface."""
        cfg, mat = model.config, model.material
        w, pairs = self.workspace, snapshot.contacts
        faces, edges = w._faces_i32, w._edges_i32
        cloth_mu = mat.friction if mat.cloth_friction is None else mat.cloth_friction
        cloth = (cfg.cloth_contact_radius, cfg.cloth_contact_stiffness, cloth_mu)
        body = (cfg.body_contact_radius, cfg.body_contact_stiffness, mat.friction) if joint else (0.0, 0.0, 0.0)
        coupled = joint and cloth != body
        size = ((max(len(x), len(faces), len(edges)) + 255) // 256) * 256
        launch_qd(
            build_primitive_boxes,
            size,
            [
                x,
                snapshot.reference,
                faces,
                edges,
                *self.vertex_bounds,
                *self.face_bounds,
                *self.edge_bounds,
                float(max(cloth[0], body[0])),
                drift,
            ],
        )
        # Preserve the two tuned occupancy caps. The graph always reserves both pair buffers.
        limit = self.sms * (16 if joint else 12) * 256
        vt = min(limit, ((len(pairs.vertex_ids) + 255) // 256) * 256)
        ee = min(limit, ((len(pairs.edge_a) + 255) // 256) * 256)
        params = (*map(float, cloth), *map(float, body), float(cfg.friction_eps * cfg.dt))
        buckets = (counts, drift, pairs.bucket_ends, float(pairs.bucket_radius))
        launch_qd(
            vt_gradient,
            vt,
            [
                coupled,
                x,
                previous,
                faces,
                *self.vertex_bounds,
                *self.face_bounds,
                pairs.vertex_ids,
                pairs.face_ids,
                len(model.rest),
                len(model.faces),
                *params,
                *buckets,
                vt,
                grad,
            ],
        )
        launch_qd(
            ee_gradient,
            ee,
            [
                coupled,
                x,
                previous,
                edges,
                *self.edge_bounds,
                pairs.edge_a,
                pairs.edge_b,
                len(model.edges),
                *params,
                float(edge_eps),
                *buckets,
                ee,
                grad,
            ],
        )

    def project(self, snapshot, proposed, current, *, pair_counts, positions_out=None, refresh_out=None):
        from eden.engine.solvers.nedo.garment import kernels as garment

        w = self.workspace
        if positions_out is None:
            positions_out = torch.empty_like(current)
        if refresh_out is None:
            refresh_out = torch.empty(1, device=current.device, dtype=torch.int32)
        n = len(current)
        self._filter(snapshot.contacts, snapshot.reference, proposed, current, refresh_out, pair_counts, n)
        with without_fast_math():
            launch_qd(
                _qd_clip,
                self.clip_threads,
                [
                    current,
                    w._displacement,
                    w._faces_i32,
                    w._edges_i32,
                    *self.ids,
                    w._stats,
                    self.vt,
                    self.ee,
                    self.clip_threads,
                    self.gamma,
                    self.fraction_bits,
                ],
            )
            launch_qd(
                garment.project,
                n,
                [
                    snapshot.reference,
                    current,
                    w._displacement,
                    w._fractions,
                    self.radius,
                    positions_out,
                    self.radius * (1 - 1e-06),
                    -1,
                    refresh_out,
                    w._stats,
                ],
            )
        return Projection(positions_out, refresh_out)

    def _filter(self, pairs, ref, proposed, origin, refresh, pair_counts, n):
        w = self.workspace
        vertex_threads = ((n + 255) // 256) * 256
        face_threads = ((len(w._faces_i32) + 255) // 256) * 256
        total_threads = vertex_threads + face_threads + ((len(w._edges_i32) + 255) // 256) * 256
        launch_qd(
            dat_bounds,
            total_threads,
            [
                ref,
                proposed,
                origin,
                w._displacement,
                w._vert_boxes,
                w._fractions,
                refresh,
                w._stats,
                w._faces_i32,
                w._edges_i32,
                w._face_boxes,
                w._edge_boxes,
                int(vertex_threads),
                int(face_threads),
            ],
        )
        launch_qd(
            dat_compact,
            self.filter_threads,
            [
                w._vert_boxes,
                w._face_boxes,
                w._edge_boxes,
                *self.ids,
                pair_counts,
                w._stats,
                pairs.bucket_ends,
                float(pairs.bucket_radius),
                int(self.filter_threads),
                self.vt,
                self.ee,
            ],
        )
