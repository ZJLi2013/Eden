"""Box-box contact of NeDO bodies: Newton's fused MPR/GJK query and contact manifold, and the Warp-order vector math
the body-body contact shares.

What Newton's narrowphase does with a box-box pair (``narrow_phase_kernel_gjk_mpr`` with the lean support map, through
``find_contacts`` and ``compute_gjk_mpr_contacts`` of ``NW/geometry/collision_core.py``), specialized to two boxes:
``solve_convex_multi_contact`` (``NW/geometry/collision_convex.py``) runs MPR (``NW/geometry/mpr.py``) with the box-box
separating-axis depth certificate (``NW/geometry/penetration.py``), falls back to GJK (``NW/geometry/simplex_solver.py``)
for separated boxes, and either keeps one contact (signed distance above the contact threshold) or builds the contact
manifold (``create_build_manifold``, ``NW/geometry/multicontact.py``): up to four clipped points of the two contact
polygons plus the deepest witness. :func:`func_box_box_contacts` returns the candidates in ``sort_sub_key`` order
(0 to 4) with the world normal; the caller applies the writer's gap test and writes the records
(``collision/rigid_pairs.py``).

Every operation is Warp's, in Warp's order, so that float32 results match Newton's bit for bit when fast math is off.
The control flow is Newton's with its early returns turned into flags. Newton's local arrays (the simplex, the
clipping buffer whose last five entries alias shape ``a``'s polygon, the sampled support points) are local matrices
indexed at run time, the aliasing kept. Newton's shape-type branches reduce to the box ones: a box has its own center
at the origin, a verified hull, a planar contact feature and the closed-form depth certificate.

Poses are Newton's: positions and quaternions ``(x, y, z, w)``. A box is given by its half extents.
"""

import quadrants as qd

# ----------------------------------------------------------------------------------------------------------------
# Warp's vector and transform operations, in Warp's order (transforms are 7 floats: x, y, z, qx, qy, qz, qw)
#
# Every float literal is wrapped in qd.f32: a bare literal takes Genesis' precision, and at precision 64 it would
# promote the arithmetic around it to float64.
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_v3(x, y, z):
    return qd.Vector([x, y, z], dt=qd.f32)


@qd.func
def func_v2(x, y):
    return qd.Vector([x, y], dt=qd.f32)


@qd.func
def func_quat_rotate(q, x):
    """``x`` rotated by the unit quaternion ``q`` (x, y, z, w): Warp's ``quat_rotate``."""
    c = qd.f32(2.0) * q[3] * q[3] - qd.f32(1.0)
    d = qd.f32(2.0) * (q[0] * x[0] + q[1] * x[1] + q[2] * x[2])
    return qd.Vector(
        [
            x[0] * c + q[0] * d + (q[1] * x[2] - q[2] * x[1]) * q[3] * qd.f32(2.0),
            x[1] * c + q[1] * d + (q[2] * x[0] - q[0] * x[2]) * q[3] * qd.f32(2.0),
            x[2] * c + q[2] * d + (q[0] * x[1] - q[1] * x[0]) * q[3] * qd.f32(2.0),
        ],
        dt=qd.f32,
    )


@qd.func
def func_quat_rotate_inv(q, x):
    """``x`` rotated by the inverse of ``q``: Warp's ``quat_rotate_inv``, bit for bit ``quat_rotate(quat_inverse(q),
    x)``.
    """
    c = qd.f32(2.0) * q[3] * q[3] - qd.f32(1.0)
    d = qd.f32(2.0) * (q[0] * x[0] + q[1] * x[1] + q[2] * x[2])
    return qd.Vector(
        [
            x[0] * c + q[0] * d - (q[1] * x[2] - q[2] * x[1]) * q[3] * qd.f32(2.0),
            x[1] * c + q[1] * d - (q[2] * x[0] - q[0] * x[2]) * q[3] * qd.f32(2.0),
            x[2] * c + q[2] * d - (q[0] * x[1] - q[1] * x[0]) * q[3] * qd.f32(2.0),
        ],
        dt=qd.f32,
    )


@qd.func
def func_quat_mul(a, b):
    """Warp's quaternion product ``a b``, (x, y, z, w)."""
    return qd.Vector(
        [
            a[3] * b[0] + b[3] * a[0] + a[1] * b[2] - b[1] * a[2],
            a[3] * b[1] + b[3] * a[1] + a[2] * b[0] - b[2] * a[0],
            a[3] * b[2] + b[3] * a[2] + a[0] * b[1] - b[0] * a[1],
            a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
        ],
        dt=qd.f32,
    )


@qd.func
def func_quat_inverse(q):
    """Warp's ``quat_inverse`` of a unit quaternion: the conjugate."""
    return qd.Vector([-q[0], -q[1], -q[2], q[3]], dt=qd.f32)


@qd.func
def func_tf_pos(X):
    return qd.Vector([X[0], X[1], X[2]], dt=qd.f32)


@qd.func
def func_tf_quat(X):
    return qd.Vector([X[3], X[4], X[5], X[6]], dt=qd.f32)


@qd.func
def func_tf_multiply(A, B):
    """Warp's ``transform_multiply(A, B)``: ``(rot(qA, pB) + pA, qA qB)``, as a 7-vector."""
    p = func_quat_rotate(func_tf_quat(A), func_tf_pos(B)) + func_tf_pos(A)
    q = func_quat_mul(func_tf_quat(A), func_tf_quat(B))
    return qd.Vector([p[0], p[1], p[2], q[0], q[1], q[2], q[3]], dt=qd.f32)


@qd.func
def func_tf_point(X, x):
    """Warp's ``transform_point(X, x)``: ``pX + rot(qX, x)``."""
    return func_tf_pos(X) + func_quat_rotate(func_tf_quat(X), x)


@qd.func
def func_tf_point_inv(X, x):
    """Warp's ``transform_point(transform_inverse(X), x)``: ``-rot(qX^-1, pX) + rot(qX^-1, x)``."""
    q = func_tf_quat(X)
    return -func_quat_rotate_inv(q, func_tf_pos(X)) + func_quat_rotate_inv(q, x)


@qd.func
def func_identity_tf():
    return qd.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dt=qd.f32)


@qd.func
def func_length(v):
    """Warp's ``length`` of a 3-vector."""
    return qd.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


@qd.func
def func_length_sq(v):
    """Warp's ``length_sq`` of a 3-vector: ``dot(v, v)``."""
    return v[0] * v[0] + v[1] * v[1] + v[2] * v[2]


@qd.func
def func_dot(a, b):
    """Warp's ``dot`` of 3-vectors: the products summed left to right."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@qd.func
def func_dot2(a, b):
    return a[0] * b[0] + a[1] * b[1]


@qd.func
def func_cross(a, b):
    return qd.Vector([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], dt=qd.f32)


@qd.func
def func_normalize(v):
    """Warp's ``normalize``: ``v / |v|``, or 0 for a zero vector."""
    length = func_length(v)
    out = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    if length > qd.f32(0.0):
        out = v / length
    return out


@qd.func
def func_abs3(v):
    return qd.Vector([qd.abs(v[0]), qd.abs(v[1]), qd.abs(v[2])], dt=qd.f32)


@qd.func
def func_mat_vec(c0, c1, c2, v):
    """Warp's ``M @ v`` for the matrix of columns ``c0``, ``c1``, ``c2``: ``c0 v0 + c1 v1 + c2 v2``."""
    return c0 * v[0] + c1 * v[1] + c2 * v[2]


@qd.func
def func_mat_t_vec(c0, c1, c2, v):
    """Warp's ``transpose(M) @ v`` for the matrix of columns ``c0``, ``c1``, ``c2``."""
    return qd.Vector([func_dot(c0, v), func_dot(c1, v), func_dot(c2, v)], dt=qd.f32)


@qd.func
def func_rot_columns(q):
    """The columns of Warp's ``quat_to_matrix(q)``: ``q`` applied to the three unit vectors."""
    c0 = func_quat_rotate(q, qd.Vector([1.0, 0.0, 0.0], dt=qd.f32))
    c1 = func_quat_rotate(q, qd.Vector([0.0, 1.0, 0.0], dt=qd.f32))
    c2 = func_quat_rotate(q, qd.Vector([0.0, 0.0, 1.0], dt=qd.f32))
    return c0, c1, c2


@qd.func
def func_is_finite(x):
    """Warp's ``isfinite``: false for an infinity or a NaN."""
    return qd.abs(x) <= qd.f32(3.4028234663852886e38)


@qd.func
def func_row3(M, i):
    """Row ``i`` (a run-time index) of a local matrix of 3-vectors."""
    return qd.Vector([M[i, 0], M[i, 1], M[i, 2]], dt=qd.f32)


@qd.func
def func_set_row3(M, i, v):
    M[i, 0] = v[0]
    M[i, 1] = v[1]
    M[i, 2] = v[2]
    return M


@qd.func
def func_row2(M, i):
    """Row ``i`` (a run-time index) of a local matrix of 2-vectors."""
    return qd.Vector([M[i, 0], M[i, 1]], dt=qd.f32)


@qd.func
def func_set_row2(M, i, v):
    M[i, 0] = v[0]
    M[i, 1] = v[1]
    return M


# ----------------------------------------------------------------------------------------------------------------
# Support maps (NW/geometry/support_function.py, NW/geometry/mpr.py)
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_box_support(half, d):
    """``_support_map_box``: the corner of the box of half extents ``half`` farthest along ``d``, a component within
    the deadband ``1e-10 max|d|`` of zero counting as positive.
    """
    direction_scale = qd.max(qd.abs(d[0]), qd.max(qd.abs(d[1]), qd.abs(d[2])))
    threshold = qd.f32(1.0e-10) * direction_scale
    sx = qd.f32(-1.0)
    sy = qd.f32(-1.0)
    sz = qd.f32(-1.0)
    if d[0] >= -threshold:
        sx = qd.f32(1.0)
    if d[1] >= -threshold:
        sy = qd.f32(1.0)
    if d[2] >= -threshold:
        sz = qd.f32(1.0)
    return func_v3(sx * half[0], sy * half[1], sz * half[2])


@qd.func
def func_box_support_centered(half, d):
    """The box support of ``create_shape_support_function(center_ties=True)``, which MPR uses: a coordinate whose
    contribution ``|d_i| h_i`` is at most ``1e-6`` of the sum moves to the face center.
    """
    abs_direction = func_abs3(d)
    result = func_box_support(half, d)
    contribution = func_v3(abs_direction[0] * half[0], abs_direction[1] * half[1], abs_direction[2] * half[2])
    threshold = qd.f32(1.0e-6) * (contribution[0] + contribution[1] + contribution[2])
    if contribution[0] <= threshold:
        result[0] = qd.f32(0.0)
    if contribution[1] <= threshold:
        result[1] = qd.f32(0.0)
    if contribution[2] <= threshold:
        result[2] = qd.f32(0.0)
    return result


@qd.func
def func_minkowski_support(half_a, half_b, direction, q_b, p_b, extend, centered: qd.template()):
    """``minkowski_support``: the support vertex of ``A - B`` along ``direction`` in A's frame, as ``(B, BtoA)``,
    inflated by ``extend``. ``centered`` selects MPR's tie-centered box support.
    """
    point_a = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    local_b = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    tmp = func_quat_rotate_inv(q_b, -direction)
    if qd.static(centered):
        point_a = func_box_support_centered(half_a, direction)
        local_b = func_box_support_centered(half_b, tmp)
    else:
        point_a = func_box_support(half_a, direction)
        local_b = func_box_support(half_b, tmp)
    point_b = func_quat_rotate(q_b, local_b)
    point_b = point_b + p_b
    if extend != qd.f32(0.0):
        d = func_normalize(direction) * extend * qd.f32(0.5)
        point_a = point_a + d
        point_b = point_b - d
    return point_b, point_a - point_b


@qd.func
def func_minkowski_center(q_b, p_b):
    """``geometric_center`` of two boxes: B's center and the vector from it to A's (the origin)."""
    zero = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    center_b = p_b + func_quat_rotate(q_b, zero)
    return center_b, zero - center_b


# ----------------------------------------------------------------------------------------------------------------
# GJK distance (NW/geometry/simplex_solver.py): the simplex is two 4x3 local matrices, B and BtoA per vertex
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_gjk_closest_segment(simplex_w, i0, i1):
    """``closest_segment``: the point of edge ``(i0, i1)`` closest to the origin, its barycentric weights and mask."""
    eps = qd.f32(1.0e-8)
    a = func_row3(simplex_w, i0)
    b = func_row3(simplex_w, i1)
    edge = b - a
    vsq = func_length_sq(edge)
    degenerate = vsq < eps * eps
    denom = vsq
    if degenerate:
        denom = eps * eps
    t = -func_dot(a, edge) / denom
    lambda0 = qd.f32(1.0) - t
    lambda1 = t
    mask = (1 << i0) | (1 << i1)
    bc = qd.Vector([0.0, 0.0, 0.0, 0.0], dt=qd.f32)
    if lambda0 < qd.f32(0.0) or degenerate:
        mask = 1 << i1
        lambda0 = qd.f32(0.0)
        lambda1 = qd.f32(1.0)
    elif lambda1 < qd.f32(0.0):
        mask = 1 << i0
        lambda0 = qd.f32(1.0)
        lambda1 = qd.f32(0.0)
    bc[i0] = lambda0
    bc[i1] = lambda1
    closest = lambda0 * a + lambda1 * b
    if lambda0 > qd.f32(0.0) and lambda1 > qd.f32(0.0):
        scale_sq = qd.max(func_length_sq(a), func_length_sq(b))
        if func_length_sq(closest) <= qd.max(eps * eps, qd.f32(1.0e-4) * scale_sq):
            closest = func_cross(edge, func_cross(a, edge)) * (qd.f32(1.0) / vsq)
    return closest, bc, mask


@qd.func
def func_gjk_closest_triangle(simplex_w, i0, i1, i2):
    """``closest_triangle``; its three edge fallbacks run in one loop, in Newton's order."""
    eps = qd.f32(1.0e-8)
    a = func_row3(simplex_w, i0)
    b = func_row3(simplex_w, i1)
    c = func_row3(simplex_w, i2)
    u = a - b
    w = a - c
    normal = func_cross(u, w)
    t = func_length_sq(normal)
    degenerate = t <= eps * func_length_sq(u) * func_length_sq(w)
    denom = t
    if degenerate:
        denom = eps
    it = qd.f32(1.0) / denom
    c1 = func_cross(u, a)
    c2 = func_cross(a, w)
    lambda2 = func_dot(c1, normal) * it
    lambda1 = func_dot(c2, normal) * it
    lambda0 = qd.f32(1.0) - lambda2 - lambda1

    best_distance = qd.f32(1.0e30)
    closest_pt = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    bc = qd.Vector([0.0, 0.0, 0.0, 0.0], dt=qd.f32)
    mask = 0
    for k in range(3):
        weight = lambda0
        j0 = i1
        j1 = i2
        if k == 1:
            weight = lambda1
            j0 = i0
            j1 = i2
        elif k == 2:
            weight = lambda2
            j0 = i0
            j1 = i1
        if weight < qd.f32(0.0) or degenerate:
            closest, bc_tmp, m = func_gjk_closest_segment(simplex_w, j0, j1)
            dist = func_length_sq(closest)
            if dist < best_distance:
                bc = bc_tmp
                mask = m
                best_distance = dist
                closest_pt = closest
    if mask == 0:
        bc[i0] = lambda0
        bc[i1] = lambda1
        bc[i2] = lambda2
        mask = (1 << i0) | (1 << i1) | (1 << i2)
        closest_pt = normal * (func_dot(normal, a) * it)
    return closest_pt, bc, mask


@qd.func
def func_gjk_determinant(a, b, c, d):
    return func_dot(b - a, func_cross(c - a, d - a))


@qd.func
def func_gjk_closest_tetrahedron(simplex_w):
    """``closest_tetrahedron``; its four face fallbacks run in one loop, in Newton's order."""
    eps = qd.f32(1.0e-8)
    v0 = func_row3(simplex_w, 0)
    v1 = func_row3(simplex_w, 1)
    v2 = func_row3(simplex_w, 2)
    v3 = func_row3(simplex_w, 3)
    det_t = func_gjk_determinant(v0, v1, v2, v3)
    degenerate = qd.abs(det_t) < eps
    denom = det_t
    if degenerate:
        denom = eps
    inverse_det_t = qd.f32(1.0) / denom
    zero = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    lambda0 = func_gjk_determinant(zero, v1, v2, v3) * inverse_det_t
    lambda1 = func_gjk_determinant(v0, zero, v2, v3) * inverse_det_t
    lambda2 = func_gjk_determinant(v0, v1, zero, v3) * inverse_det_t
    lambda3 = qd.f32(1.0) - lambda0 - lambda1 - lambda2

    best_distance = qd.f32(1.0e30)
    closest_pt = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    bc = qd.Vector([0.0, 0.0, 0.0, 0.0], dt=qd.f32)
    mask = 0
    for k in range(4):
        weight = lambda0
        j0 = 1
        j1 = 2
        j2 = 3
        if k == 1:
            weight = lambda1
            j0 = 0
        elif k == 2:
            weight = lambda2
            j0 = 0
            j1 = 1
        elif k == 3:
            weight = lambda3
            j0 = 0
            j1 = 1
            j2 = 2
        if weight < qd.f32(0.0) or degenerate:
            closest, bc_tmp, m = func_gjk_closest_triangle(simplex_w, j0, j1, j2)
            dist = func_length_sq(closest)
            if dist < best_distance:
                bc = bc_tmp
                mask = m
                best_distance = dist
                closest_pt = closest
    if mask == 0:
        bc = qd.Vector([lambda0, lambda1, lambda2, lambda3], dt=qd.f32)
        mask = 15
        closest_pt = zero
    return closest_pt, bc, mask


@qd.func
def func_gjk_closest_points(simplex_b, simplex_w, barycentric, usage_mask):
    """``simplex_get_closest``: the witness points on A and B of the simplex's closest point."""
    point_a = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    point_b = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    for i in qd.static(range(4)):
        if (usage_mask & (1 << i)) != 0:
            vertex_b = func_row3(simplex_b, i)
            vertex_w = func_row3(simplex_w, i)
            bc_val = barycentric[i]
            point_a = point_a + bc_val * (vertex_b + vertex_w)
            point_b = point_b + bc_val * vertex_b
    return point_a, point_b


@qd.func
def func_gjk(half_a, half_b, q_b, p_b, extend, collide_epsilon, max_dist):
    """``solve_closest_distance_core`` with ``MAX_ITER = 30``: whether the boxes are separated, the witness points on
    A and B, the normal from A to B and the distance, all in A's frame. ``max_dist > 0`` stops once a support plane
    proves the distance above it.
    """
    eps = qd.f32(1.0e-8)
    refine_tolerance = qd.f32(4.7683716e-07)
    cutoff_tolerance = qd.f32(7.62939456e-06)
    point_a = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    point_b = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    simplex_b = qd.Matrix.zero(qd.f32, 4, 3)
    simplex_w = qd.Matrix.zero(qd.f32, 4, 3)
    simplex_barycentric = qd.Vector([0.0, 0.0, 0.0, 0.0], dt=qd.f32)
    simplex_usage_mask = 0
    iter_count = 30

    _center_b, v = func_minkowski_center(q_b, p_b)
    dist_sq = func_length_sq(v)
    last_search_dir = func_v3(1.0, 0.0, 0.0)
    support_scale = qd.f32(0.0)

    returned = False
    out_separated = False
    out_normal = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    out_distance = qd.f32(0.0)
    while iter_count > 0:
        iter_count -= 1
        duplicate_epsilon = qd.max(eps, refine_tolerance * support_scale)

        if dist_sq < collide_epsilon * collide_epsilon:
            if simplex_usage_mask != 0:
                near_direction = last_search_dir
                if dist_sq > qd.f32(0.0):
                    near_direction = -v
                if func_length_sq(near_direction) > qd.f32(0.0):
                    near_normal = func_normalize(near_direction)
                    _support_b, support_w = func_minkowski_support(half_a, half_b, near_normal, q_b, p_b, extend, False)
                    support_plane = func_dot(near_normal, support_w)
                    if support_plane <= qd.f32(0.0) and dist_sq <= eps * eps:
                        point_a, point_b = func_gjk_closest_points(
                            simplex_b, simplex_w, simplex_barycentric, simplex_usage_mask
                        )
                        returned = True
                        out_normal = near_normal
                        if support_plane < qd.f32(0.0):
                            out_separated = True
                            out_distance = -support_plane
            if not returned and simplex_usage_mask != 0 and dist_sq <= eps * eps:
                point_a, point_b = func_gjk_closest_points(
                    simplex_b, simplex_w, simplex_barycentric, simplex_usage_mask
                )
                returned = True
            duplicate_epsilon = eps
        if returned:
            break

        search_dir = -v
        last_search_dir = search_dir
        w_b, w_v = func_minkowski_support(half_a, half_b, search_dir, q_b, p_b, extend, False)
        support_scale = qd.max(
            support_scale,
            (qd.abs(w_b[0]) + qd.abs(w_b[1]) + qd.abs(w_b[2])) + (qd.abs(w_v[0]) + qd.abs(w_v[1]) + qd.abs(w_v[2])),
        )
        stop = False
        if max_dist > qd.f32(0.0):
            cutoff = max_dist + cutoff_tolerance * (support_scale + max_dist)
            if simplex_usage_mask != 0 and func_dot(v, w_v) > cutoff * qd.sqrt(dist_sq):
                stop = True
        if not stop:
            delta_dist = func_dot(v, v - w_v)
            if simplex_usage_mask != 0 and (
                delta_dist <= qd.f32(0.0) or delta_dist < refine_tolerance * support_scale * qd.sqrt(dist_sq)
            ):
                stop = True
        if not stop:
            for i in qd.static(range(4)):
                if (simplex_usage_mask & (1 << i)) != 0 and func_length_sq(
                    func_row3(simplex_w, i) - w_v
                ) < duplicate_epsilon * duplicate_epsilon:
                    stop = True
        if stop:
            break

        use_count = 0
        free_slot = 0
        indices = qd.Vector([0, 0, 0, 0], dt=qd.i32)
        for i in qd.static(range(4)):
            if (simplex_usage_mask & (1 << i)) != 0:
                indices[use_count] = i
                use_count += 1
            else:
                free_slot = i
        indices[use_count] = free_slot
        use_count += 1
        simplex_b = func_set_row3(simplex_b, free_slot, w_b)
        simplex_w = func_set_row3(simplex_w, free_slot, w_v)

        closest = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
        success = True
        if use_count == 1:
            i0 = indices[0]
            closest = func_row3(simplex_w, i0)
            simplex_usage_mask = 1 << i0
            simplex_barycentric[i0] = qd.f32(1.0)
        elif use_count == 2:
            closest, bc, mask = func_gjk_closest_segment(simplex_w, indices[0], indices[1])
            simplex_barycentric = bc
            simplex_usage_mask = mask
        elif use_count == 3:
            closest, bc, mask = func_gjk_closest_triangle(simplex_w, indices[0], indices[1], indices[2])
            simplex_barycentric = bc
            simplex_usage_mask = mask
        elif use_count == 4:
            closest, bc, mask = func_gjk_closest_tetrahedron(simplex_w)
            simplex_barycentric = bc
            simplex_usage_mask = mask
            success = mask != 15
        else:
            success = False

        if not success:
            point_a, point_b = func_gjk_closest_points(simplex_b, simplex_w, simplex_barycentric, simplex_usage_mask)
            returned = True
            break
        v = closest
        dist_sq = func_length_sq(v)

    if not returned:
        point_a, point_b = func_gjk_closest_points(simplex_b, simplex_w, simplex_barycentric, simplex_usage_mask)
        overlap = False
        if dist_sq < collide_epsilon * collide_epsilon:
            near_normal = func_normalize(-v)
            _support_b, support_w = func_minkowski_support(half_a, half_b, near_normal, q_b, p_b, extend, False)
            if func_dot(near_normal, support_w) >= qd.f32(0.0):
                overlap = True
        if not overlap:
            out_normal = func_normalize(-v)
            out_separated = True
            out_distance = func_dot(point_b - point_a, out_normal)
    return out_separated, point_a, point_b, out_normal, out_distance


# ----------------------------------------------------------------------------------------------------------------
# Box-box depth certificate (NW/geometry/penetration.py)
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_box_box_depth(half_a, half_b, rotation, position):
    """``_box_box_depth``: the minimum-depth normal (from A toward B) and depth of two boxes in A's frame, over the
    three face normals of each box and the nine edge cross products.
    """
    b0, b1, b2 = func_rot_columns(rotation)
    normal = func_v3(1.0, 0.0, 0.0)
    depth = qd.f32(1.0e30)
    for index in qd.static(range(15)):
        axis = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
        if qd.static(index < 3):
            axis[index] = qd.f32(1.0)
        elif qd.static(index < 6):
            unit = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
            unit[index - 3] = qd.f32(1.0)
            axis = func_mat_vec(b0, b1, b2, unit)
        else:
            unit_a = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
            unit_a[(index - 6) // 3] = qd.f32(1.0)
            unit_b = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
            unit_b[(index - 6) % 3] = qd.f32(1.0)
            axis = func_cross(unit_a, func_mat_vec(b0, b1, b2, unit_b))
        length = func_length(axis)
        if length > qd.f32(0.0):
            axis = axis / length
            radius = func_dot(func_abs3(axis), half_a) + func_dot(func_abs3(func_mat_t_vec(b0, b1, b2, axis)), half_b)
            offset = func_dot(axis, position)
            overlap = radius - qd.abs(offset)
            if overlap < depth:
                depth = overlap
                normal = axis
                if offset < qd.f32(0.0):
                    normal = -axis
    return normal, depth


# ----------------------------------------------------------------------------------------------------------------
# MPR (NW/geometry/mpr.py) with COLLIDE_EPSILON = 1e-5 and MAX_ITER = 30, the support tie-centered
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_mpr_retry_seed(v0_w, v1_w, v2_w, v3_w, normal, seed):
    """``portal_retry_seed``: an interior seed along ``-normal`` keeping the first overlap ball."""
    radius = qd.f32(2.0) * func_length(seed)
    if radius == qd.f32(0.0):
        radius = qd.abs(func_dot(normal, v1_w))
        for edge in qd.static(range(3)):
            edge_a = v1_w
            edge_b = v2_w
            if qd.static(edge == 1):
                edge_a = v2_w
                edge_b = v3_w
            elif qd.static(edge == 2):
                edge_a = v3_w
                edge_b = v1_w
            face = func_cross(edge_a - v0_w, edge_b - v0_w)
            face_length = func_length(face)
            if face_length > qd.f32(0.0):
                radius = qd.min(radius, qd.abs(func_dot(face, v0_w)) / face_length)
    return -normal * (qd.f32(0.5) * radius)


@qd.func
def func_mpr_portal(half_a, half_b, q_b, p_b, extend, seed, retry_depth):
    """``solve_mpr_portal``: whether the portal finds overlap, the witness points, the normal and the penetration in
    A's frame, a retry seed (zero for none) and whether the witnesses are valid.
    """
    numeric_epsilon = qd.f32(1.0e-16)
    collide_epsilon = qd.f32(1.0e-5)
    penetration = qd.f32(0.0)
    point_a = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    point_b = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)

    _v0_b, v0_w = func_minkowski_center(q_b, p_b)
    if func_length_sq(seed) > qd.f32(0.0):
        v0_w = seed
    next_seed = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    valid = True

    normal = v0_w
    if func_length_sq(normal) < numeric_epsilon:
        # A box has no coincident-center fallback seed
        v0_w = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
        if func_length_sq(v0_w) < numeric_epsilon:
            best_dot = qd.f32(-1.0e30)
            best_dir = func_v3(1.0, 0.0, 0.0)
            for axis_idx in qd.static(range(3)):
                probe = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
                probe[axis_idx] = qd.f32(1.0)
                _probe_b, probe_w = func_minkowski_support(half_a, half_b, probe, q_b, p_b, extend, True)
                d = func_dot(probe_w, probe)
                if d > best_dot:
                    best_dot = d
                    best_dir = probe
            v0_w = best_dir * qd.f32(1e-05)

    normal = -v0_w
    v1_b, v1_w = func_minkowski_support(half_a, half_b, normal, q_b, p_b, extend, True)
    point_a = v1_b + v1_w
    point_b = v1_b

    hit_out = False
    done = False
    if func_dot(v1_w, normal) <= qd.f32(0.0):
        done = True
    if not done:
        normal = func_cross(v1_w, v0_w)
        if func_length_sq(normal) < numeric_epsilon * numeric_epsilon:
            normal = v1_w - v0_w
            normal = func_normalize(normal)
            penetration = func_dot(v1_w, normal)
            hit_out = True
            done = True

    v2_b = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    v2_w = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    if not done:
        v2_b, v2_w = func_minkowski_support(half_a, half_b, normal, q_b, p_b, extend, True)
        if func_dot(v2_w, normal) <= qd.f32(0.0):
            done = True

    v3_b = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    v3_w = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    if not done:
        temp1 = v1_w - v0_w
        temp2 = v2_w - v0_w
        normal = func_cross(temp1, temp2)
        dist = func_dot(normal, v0_w)
        if dist > qd.f32(0.0):
            tmp_b = v1_b
            tmp_w = v1_w
            v1_b = v2_b
            v1_w = v2_w
            v2_b = tmp_b
            v2_w = tmp_w
            normal = -normal

        # Phase one: identify a portal
        phase1 = 0
        while True:
            if phase1 > 30:
                done = True
                break
            phase1 += 1
            v3_b, v3_w = func_minkowski_support(half_a, half_b, normal, q_b, p_b, extend, True)
            if func_dot(v3_w, normal) <= qd.f32(0.0):
                done = True
                break
            temp1 = func_cross(v1_w, v3_w)
            if func_dot(temp1, v0_w) < qd.f32(0.0):
                v2_b = v3_b
                v2_w = v3_w
                temp1 = v1_w - v0_w
                temp2 = v3_w - v0_w
                normal = func_cross(temp1, temp2)
                continue
            temp1 = func_cross(v3_w, v2_w)
            if func_dot(temp1, v0_w) < qd.f32(0.0):
                v1_b = v3_b
                v1_w = v3_w
                temp1 = v3_w - v0_w
                temp2 = v2_w - v0_w
                normal = func_cross(temp1, temp2)
                continue
            break

    if not done:
        # Phase two: refine the portal
        phase2 = 0
        hit = False
        while True:
            phase2 += 1
            temp1 = v2_w - v1_w
            temp2 = v3_w - v1_w
            normal = func_cross(temp1, temp2)
            normal_sq = func_length_sq(normal)
            if normal_sq < numeric_epsilon * numeric_epsilon:
                hit_out = hit
                valid = False
                break
            if not hit:
                d = func_dot(normal, v1_w)
                hit = d >= qd.f32(0.0)
            v4_b, v4_w = func_minkowski_support(half_a, half_b, normal, q_b, p_b, extend, True)
            temp3 = v4_w - v3_w
            delta = func_dot(temp3, normal)
            penetration = func_dot(v4_w, normal)
            if (
                delta * delta <= collide_epsilon * collide_epsilon * normal_sq
                or penetration <= qd.f32(0.0)
                or phase2 > 30
            ):
                hit_out = hit
                if hit:
                    inv_normal = qd.f32(1.0) / qd.sqrt(normal_sq)
                    penetration *= inv_normal
                    normal = normal * inv_normal
                    temp3 = func_cross(v1_w, temp1)
                    gamma = func_dot(temp3, normal) * inv_normal
                    temp3 = func_cross(temp2, v1_w)
                    beta = func_dot(temp3, normal) * inv_normal
                    alpha = qd.f32(1.0) - gamma - beta
                    point_a = alpha * (v1_b + v1_w) + beta * (v2_b + v2_w) + gamma * (v3_b + v3_w)
                    point_b = alpha * v1_b + beta * v2_b + gamma * v3_b
                    retried = False
                    if alpha < qd.f32(0.0) or beta < qd.f32(0.0) or gamma < qd.f32(0.0):
                        clamped = func_v3(
                            qd.max(alpha, qd.f32(0.0)), qd.max(beta, qd.f32(0.0)), qd.max(gamma, qd.f32(0.0))
                        )
                        clamped = clamped / (clamped[0] + clamped[1] + clamped[2])
                        offset_a = point_a - (
                            clamped[0] * (v1_b + v1_w) + clamped[1] * (v2_b + v2_w) + clamped[2] * (v3_b + v3_w)
                        )
                        offset_b = point_b - (clamped[0] * v1_b + clamped[1] * v2_b + clamped[2] * v3_b)
                        if (
                            qd.max(func_length_sq(offset_a), func_length_sq(offset_b))
                            > collide_epsilon * collide_epsilon
                        ):
                            next_seed = func_mpr_retry_seed(v0_w, v1_w, v2_w, v3_w, normal, seed)
                            valid = False
                            retried = True
                    if not retried:
                        if delta * delta > collide_epsilon * collide_epsilon * normal_sq:
                            valid = False
                        elif penetration > retry_depth + collide_epsilon:
                            next_seed = func_mpr_retry_seed(v0_w, v1_w, v2_w, v3_w, normal, seed)
                break

            temp1 = func_cross(v4_w, v0_w)
            dot = func_dot(temp1, v1_w)
            if dot >= qd.f32(0.0):
                dot = func_dot(temp1, v2_w)
                if dot >= qd.f32(0.0):
                    v1_b = v4_b
                    v1_w = v4_w
                else:
                    v3_b = v4_b
                    v3_w = v4_w
            else:
                dot = func_dot(temp1, v3_w)
                if dot >= qd.f32(0.0):
                    v2_b = v4_b
                    v2_w = v4_w
                else:
                    v1_b = v4_b
                    v1_w = v4_w

    return hit_out, point_a, point_b, normal, penetration, next_seed, valid


@qd.func
def func_mpr_raycast(half_a, half_b, q_b, p_b, extend, normal):
    """``solve_mpr_raycast``: refine an overlap along ``normal`` with GJK distance queries of B moved out along a ray,
    falling back to a physical portal; returns the witnesses, normal, penetration and whether a contact is resolved.
    """
    collide_epsilon = qd.f32(1.0e-5)
    direction = func_normalize(normal)
    if func_length_sq(direction) == qd.f32(0.0):
        direction = func_v3(1.0, 0.0, 0.0)

    support_b, support_w = func_minkowski_support(half_a, half_b, direction, q_b, p_b, qd.f32(0.0), True)
    point_a = support_b + support_w
    point_b = support_b
    corner_b, corner_w = func_minkowski_support(half_a, half_b, direction, q_b, p_b, qd.f32(0.0), False)
    tolerance = qd.max(qd.f32(1.0), qd.max(func_length(corner_b + corner_w), func_length(corner_b)))
    normal = direction
    penetration = func_dot(support_w, direction) + extend
    resolved = False
    point_a += normal * (qd.f32(0.5) * extend)
    point_b -= normal * (qd.f32(0.5) * extend)

    accuracy = collide_epsilon * tolerance
    for _optimization in range(4):
        depth_before = qd.f32(1.0e30)
        if resolved:
            depth_before = penetration
        support_b, support_w = func_minkowski_support(half_a, half_b, direction, q_b, p_b, qd.f32(0.0), True)
        translation = func_dot(support_w, direction) + qd.f32(1e-5) * tolerance
        gradient = direction
        accepted = False
        for _ray_step in range(30):
            separated, pa, pb, separating_normal, gap = func_gjk(
                half_a,
                half_b,
                q_b,
                p_b + translation * direction,
                qd.f32(0.0),
                qd.f32(1e-7) * tolerance,
                qd.f32(0.0),
            )
            if not separated or not func_is_finite(gap) or gap < qd.f32(0.0):
                break
            pb = pb - translation * direction
            physical_delta = pa - pb
            physical_length = func_length(physical_delta)
            physical_depth = physical_length
            if func_dot(physical_delta, separating_normal) < qd.f32(0.0):
                physical_depth = -physical_depth
            depth = physical_depth + extend
            candidate = separating_normal
            if physical_length > qd.f32(1e-7) * tolerance:
                candidate = physical_delta / physical_depth
            _certificate_b, certificate_w = func_minkowski_support(half_a, half_b, candidate, q_b, p_b, extend, False)
            support_gap = func_dot(certificate_w, candidate) - depth
            ray_depth = func_dot(physical_delta, direction)
            tangent_error = physical_delta - ray_depth * direction
            _ray_b, ray_w = func_minkowski_support(half_a, half_b, direction, q_b, p_b, qd.f32(0.0), False)
            ray_gap = func_dot(ray_w, direction) - ray_depth
            roundoff = qd.f32(2.0e-7) * tolerance
            if func_length(tangent_error) <= roundoff and qd.abs(ray_gap) <= collide_epsilon + roundoff:
                candidate = direction
                physical_depth = ray_depth
                physical_length = qd.abs(ray_depth)
                depth = ray_depth + extend
                support_gap = ray_gap
                center = qd.f32(0.5) * (pa + pb)
                pa = center + qd.f32(0.5) * ray_depth * direction
                pb = center - qd.f32(0.5) * ray_depth * direction
            if (
                func_is_finite(depth)
                and depth >= qd.f32(0.0)
                and physical_length <= qd.abs(penetration - extend) + accuracy
                and qd.abs(func_length_sq(separating_normal) - qd.f32(1.0)) <= qd.f32(1e-4)
                and qd.abs(support_gap) <= accuracy
            ):
                normal = candidate
                correction = normal * (qd.f32(0.5) * extend)
                point_a = pa + correction
                point_b = pb - correction
                penetration = depth
                resolved = True
                accepted = True
            if gap > qd.f32(2e-6) * tolerance:
                gradient = separating_normal
            if accepted:
                break
            if gap < qd.f32(5e-7) * tolerance:
                break
            slope = func_dot(separating_normal, direction)
            if slope <= qd.f32(1e-8):
                break
            translation -= qd.max(gap - qd.f32(2e-7) * tolerance, qd.f32(0.0)) / slope
        if func_dot(direction, gradient) > qd.f32(1.0) - qd.f32(1e-7):
            break
        if resolved and depth_before - penetration < accuracy:
            break
        direction = gradient

    if not resolved:
        # The physical portal and its up to eight retries, through one call site
        physical_hit = False
        physical_a = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
        physical_b = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
        physical_normal = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
        physical_depth = qd.f32(0.0)
        physical_seed = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
        physical_valid = False
        for attempt in range(9):
            if attempt > 0:
                within_bound = physical_depth <= penetration - extend + collide_epsilon * tolerance
                if (
                    not physical_hit
                    or (physical_valid and within_bound)
                    or func_length_sq(physical_seed) == qd.f32(0.0)
                ):
                    break
                if physical_valid:
                    physical_seed = -normal * func_length(physical_seed)
            (
                physical_hit,
                physical_a,
                physical_b,
                physical_normal,
                physical_depth,
                physical_seed,
                physical_valid,
            ) = func_mpr_portal(half_a, half_b, q_b, p_b, qd.f32(0.0), physical_seed, penetration - extend)
        if physical_hit and physical_valid and physical_depth <= penetration - extend + collide_epsilon * tolerance:
            normal = physical_normal
            point_a = physical_a + normal * (qd.f32(0.5) * extend)
            point_b = physical_b - normal * (qd.f32(0.5) * extend)
            penetration = physical_depth + extend
            resolved = True
    return point_a, point_b, normal, penetration, resolved


@qd.func
def func_mpr_refine(half_a, half_b, q_b, p_b, extend, seed, point_a, point_b, normal, penetration, valid):
    """``solve_mpr_refine`` of a box pair, whose closed-form depth certificate always applies: retry the portal from
    the certificate's interior ball when the portal depth disagrees with it, then raycast if still invalid.
    """
    collide_epsilon = qd.f32(1.0e-5)
    bound = penetration + collide_epsilon
    last_normal = normal
    retry = func_length_sq(seed) > qd.f32(0.0)
    bound_normal = normal
    bound_depth = qd.f32(1.0e30)
    # The box-box certificate is closed form and always verified
    minimum_normal, minimum_depth = func_box_box_depth(half_a, half_b, q_b, p_b)
    if minimum_depth > collide_epsilon and (
        not valid or qd.abs(penetration - extend - minimum_depth) > collide_epsilon
    ):
        seed = qd.f32(-0.5) * minimum_depth * minimum_normal
        last_normal = minimum_normal
        bound = qd.max(bound, minimum_depth + extend + collide_epsilon)
        valid = False
        retry = True
    for _attempt in range(3):
        if valid or not retry:
            break
        hit, point_a, point_b, normal, penetration, seed, valid = func_mpr_portal(
            half_a, half_b, q_b, p_b, extend, seed, qd.f32(1.0e30)
        )
        retry = func_length_sq(seed) > qd.f32(0.0)
        wrong_depth = minimum_depth > collide_epsilon and qd.abs(penetration - extend - minimum_depth) > collide_epsilon
        if hit and penetration > bound_depth + extend + collide_epsilon:
            normal = bound_normal
            valid = False
            break
        if not hit or penetration > bound or wrong_depth:
            normal = last_normal
            valid = False
            break
        last_normal = normal
    if not valid:
        point_a, point_b, normal, penetration, valid = func_mpr_raycast(half_a, half_b, q_b, p_b, extend, normal)
    return point_a, point_b, normal, penetration, valid


@qd.func
def func_mpr_separated(half_a, half_b, q_b, p_b, extend):
    """``solve_mpr_separated``: a portal within the margin resolved by an exact distance query, accepted when the
    support plane of its normal confirms the gap.
    """
    collide_epsilon = qd.f32(1.0e-5)
    scale = qd.max(qd.f32(1.0), func_length(p_b))
    separated, point_a, point_b, normal, gap = func_gjk(
        half_a, half_b, q_b, p_b, qd.f32(0.0), qd.f32(1.0e-7) * scale, qd.f32(0.0)
    )
    resolved = separated and qd.abs(func_length_sq(normal) - qd.f32(1.0)) <= qd.f32(1e-4)
    if resolved:
        _certificate_b, certificate_w = func_minkowski_support(half_a, half_b, normal, q_b, p_b, qd.f32(0.0), False)
        tolerance = collide_epsilon * qd.max(qd.f32(1.0), qd.max(func_length(point_a), func_length(point_b)))
        if qd.abs(func_dot(certificate_w, normal) + gap) > tolerance:
            resolved = False
    depth = gap
    if resolved:
        correction = normal * (qd.f32(0.5) * extend)
        point_a = point_a + correction
        point_b = point_b - correction
        depth = extend - gap
    return resolved, point_a, point_b, normal, depth


@qd.func
def func_mpr_core(half_a, half_b, q_b, p_b, extend):
    """``solve_mpr_core`` of a box pair: the portal, then, as the certificate applies, the separated query or the
    refinement. Returns whether the boxes overlap, the witnesses, the normal and the penetration in A's frame.
    """
    collision, point_a, point_b, normal, penetration, seed, valid = func_mpr_portal(
        half_a, half_b, q_b, p_b, extend, qd.Vector([0.0, 0.0, 0.0], dt=qd.f32), qd.f32(1.0e30)
    )
    if collision:
        separated_done = False
        if not valid and penetration <= extend:
            resolved, separated_a, separated_b, separated_normal, separated_depth = func_mpr_separated(
                half_a, half_b, q_b, p_b, extend
            )
            if resolved:
                point_a = separated_a
                point_b = separated_b
                normal = separated_normal
                penetration = separated_depth
                separated_done = True
        if not separated_done:
            point_a, point_b, normal, penetration, collision = func_mpr_refine(
                half_a, half_b, q_b, p_b, extend, seed, point_a, point_b, normal, penetration, valid
            )
    return collision, point_a, point_b, normal, penetration


# ----------------------------------------------------------------------------------------------------------------
# Contact manifold (NW/geometry/multicontact.py), EPS = 1e-5. The clipping buffer is one 10x2 matrix: shape B's
# polygon from row 0, shape A's from row 5, the two overlapping when B's polygon grows, as in Newton.
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_signed_area(a, b, query_point):
    return (b[0] - a[0]) * (query_point[1] - a[1]) - (b[1] - a[1]) * (query_point[0] - a[0])


@qd.func
def func_ray_plane_intersection(ray_origin, ray_direction, plane_d, plane_normal):
    out = ray_origin
    denom = func_dot(ray_direction, plane_normal)
    if qd.abs(denom) >= qd.f32(1.0e-12):
        t = -(func_dot(ray_origin, plane_normal) + plane_d) / denom
        out = ray_origin + ray_direction * t
    return out


@qd.func
def func_orthonormal_basis(n):
    """Newton's ``orthonormal_basis``: two unit tangents of the normal ``n``."""
    b1 = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    b2 = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    if n[2] < qd.f32(0.0):
        a = qd.f32(1.0) / (qd.f32(1.0) - n[2])
        b = n[0] * n[1] * a
        b1[0] = qd.f32(1.0) - n[0] * n[0] * a
        b1[1] = -b
        b1[2] = n[0]
        b2[0] = b
        b2[1] = n[1] * n[1] * a - qd.f32(1.0)
        b2[2] = -n[1]
    else:
        a = qd.f32(1.0) / (qd.f32(1.0) + n[2])
        b = -n[0] * n[1] * a
        b1[0] = qd.f32(1.0) - n[0] * n[0] * a
        b1[1] = b
        b1[2] = -n[0]
        b2[0] = b
        b2[1] = qd.f32(1.0) - n[1] * n[1] * a
        b2[2] = -n[1]
    return b1, b2


@qd.func
def func_excess_normal_deviation(dir_a, dir_b):
    """More than the 2 degree tilt between two directions."""
    return qd.abs(func_dot(dir_a, dir_b)) < qd.f32(0.9993908270190958)


@qd.func
def func_update_plane_tracker(reference, previous, normal, largest_area_sq, nonplanar, current_point, current_id):
    """``update_incremental_plane_tracker`` with the planarity check of a planar feature."""
    eps = qd.f32(1.0e-5)
    if current_id == 0:
        reference = current_point
        largest_area_sq = qd.f32(0.0)
        normal = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
        nonplanar = False
    elif current_id == 1:
        previous = current_point
    else:
        if largest_area_sq > qd.f32(0.0):
            offset = func_dot(normal, current_point - reference)
            if offset * offset > eps * eps * largest_area_sq:
                nonplanar = True
        edge1 = previous - reference
        edge2 = current_point - reference
        cross = func_cross(edge1, edge2)
        area_sq = func_dot(cross, cross)
        if area_sq > largest_area_sq:
            largest_area_sq = area_sq
            normal = cross
        previous = current_point
    return reference, previous, normal, largest_area_sq, nonplanar


@qd.func
def func_feature_supports_anchor(reference, normal, largest_area_sq, nonplanar, anchor):
    """``contact_feature_supports_anchor``: coplanar samples with the witness on their plane."""
    eps = qd.f32(1.0e-5)
    offset = func_dot(normal, anchor - reference)
    return not nonplanar and offset * offset <= eps * eps * largest_area_sq


@qd.func
def func_line_projector_normal(segment_dir, reference_normal):
    """``compute_line_segment_projector_normal``."""
    right = func_cross(segment_dir, reference_normal)
    normal = func_cross(right, segment_dir)
    length = func_length(normal)
    out = reference_normal
    if length > qd.f32(1.0e-12):
        out = normal * (qd.f32(1.0) / length)
    return out


@qd.func
def func_body_projectors(
    reference_a, previous_a, normal_a, area_a, anchor_a, reference_b, previous_b, normal_b, area_b, anchor_b, contact_n
):
    """``create_body_projectors``: the planes ``dot(x, n) + d = 0`` the contact points are projected back onto."""
    proj_a_n = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    proj_a_d = qd.f32(0.0)
    proj_b_n = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    proj_b_d = qd.f32(0.0)
    if area_a == qd.f32(0.0) and area_b == qd.f32(0.0):
        dir_a = previous_a - reference_a
        dir_b = previous_b - reference_b
        point_on_plane_a = qd.f32(0.5) * (reference_a + previous_a)
        proj_a_n = func_line_projector_normal(dir_a, contact_n)
        proj_a_d = -func_dot(point_on_plane_a, proj_a_n)
        point_on_plane_b = qd.f32(0.5) * (reference_b + previous_b)
        proj_b_n = func_line_projector_normal(dir_b, contact_n)
        proj_b_d = -func_dot(point_on_plane_b, proj_b_n)
    else:
        if area_a > qd.f32(0.0):
            inv_len_n = qd.f32(1.0) / qd.sqrt(qd.max(qd.f32(1.0e-12), area_a))
            proj_a_n = normal_a * inv_len_n
            proj_a_d = -func_dot(anchor_a, proj_a_n)
        if area_b > qd.f32(0.0):
            inv_len_n = qd.f32(1.0) / qd.sqrt(qd.max(qd.f32(1.0e-12), area_b))
            proj_b_n = normal_b * inv_len_n
            proj_b_d = -func_dot(anchor_b, proj_b_n)
        if area_a == qd.f32(0.0):
            direction = previous_a - reference_a
            point_on_plane_a = qd.f32(0.5) * (reference_a + previous_a)
            proj_a_n = func_line_projector_normal(direction, proj_b_n)
            proj_a_d = -func_dot(point_on_plane_a, proj_a_n)
        if area_b == qd.f32(0.0):
            direction = previous_b - reference_b
            point_on_plane_b = qd.f32(0.5) * (reference_b + previous_b)
            proj_b_n = func_line_projector_normal(direction, proj_a_n)
            proj_b_d = -func_dot(point_on_plane_b, proj_b_n)
    return proj_a_n, proj_a_d, proj_b_n, proj_b_d


@qd.func
def func_feature_plane_is_supporting(half, proj_n, proj_d, normal, on_b: qd.template(), rel_q, rel_p):
    """``feature_plane_is_supporting``: the fitted plane, oriented outward and taken into the box's frame, touches the
    box's support point within EPS.
    """
    eps = qd.f32(1.0e-5)
    direction = proj_n
    plane_d = proj_d
    alignment = func_dot(direction, normal)
    flip = False
    if qd.static(on_b):
        flip = alignment > qd.f32(0.0)
    else:
        flip = alignment < qd.f32(0.0)
    if flip:
        direction = -direction
        plane_d = -plane_d
    if qd.static(on_b):
        plane_d += func_dot(direction, rel_p)
        direction = func_quat_rotate_inv(rel_q, direction)
    point = func_box_support(half, direction)
    offset = func_dot(direction, point) + plane_d
    return offset * offset <= eps * eps * func_length_sq(direction)


@qd.func
def func_add_avoid_duplicates(buffer, start, count, vec, eps):
    """``add_avoid_duplicates_vec2`` on the polygon of ``buffer`` starting at row ``start``."""
    added = True
    if count > 0:
        d = func_row2(buffer, start) - vec
        if func_dot2(d, d) < eps * eps:
            added = False
    if added and count > 1:
        d = func_row2(buffer, start + count - 1) - vec
        if func_dot2(d, d) < eps * eps:
            added = False
    if added:
        buffer = func_set_row2(buffer, start + count, vec)
        count += 1
    return buffer, count, added


@qd.func
def func_intersection_point(trim_seg_start, trim_seg_end, a, b):
    signed_a = func_signed_area(trim_seg_start, trim_seg_end, a)
    signed_b = func_signed_area(trim_seg_start, trim_seg_end, b)
    interp_ab = qd.abs(signed_a) / qd.abs(signed_a - signed_b)
    return (qd.f32(1.0) - interp_ab) * a + interp_ab * b


@qd.func
def func_insert_vec2(buffer, arr_count, index, element):
    i = arr_count
    while i > index:
        buffer = func_set_row2(buffer, i, func_row2(buffer, i - 1))
        i -= 1
    buffer = func_set_row2(buffer, index, element)
    return buffer


@qd.func
def func_trim_in_place(trim_seg_start, trim_seg_end, buffer, loop_count):
    """``trim_in_place``: Sutherland-Hodgman clip of the polygon from row 0 by one line."""
    new_loop_count = loop_count
    if loop_count >= 3:
        intersection_a = func_v2(0.0, 0.0)
        change_a = -1
        intersection_b = func_v2(0.0, 0.0)
        change_b = -1
        keep = False
        prev_outside = func_signed_area(trim_seg_start, trim_seg_end, func_row2(buffer, 0)) <= qd.f32(0.0)
        for i in range(loop_count):
            next_idx = (i + 1) % loop_count
            outside = func_signed_area(trim_seg_start, trim_seg_end, func_row2(buffer, next_idx)) <= qd.f32(0.0)
            if outside != prev_outside:
                intersection = func_intersection_point(
                    trim_seg_start, trim_seg_end, func_row2(buffer, i), func_row2(buffer, next_idx)
                )
                if change_a < 0:
                    change_a = i
                    keep = not prev_outside
                    intersection_a = intersection
                else:
                    change_b = i
                    intersection_b = intersection
            prev_outside = outside

        if change_a >= 0 and change_b >= 0:
            loop_indexer = -1
            grown_count = loop_count
            bound = loop_count
            i = 0
            while i < bound:
                if keep:
                    loop_indexer += 1
                    buffer = func_set_row2(buffer, loop_indexer, func_row2(buffer, i))
                if i == change_a or i == change_b:
                    pt = intersection_b
                    if i == change_a:
                        pt = intersection_a
                    if loop_indexer == i and not keep:
                        loop_indexer += 1
                        buffer = func_insert_vec2(buffer, grown_count, loop_indexer, pt)
                        grown_count += 1
                        i += 1
                        change_b += 1
                        bound += 1
                    else:
                        loop_indexer += 1
                        buffer = func_set_row2(buffer, loop_indexer, pt)
                    keep = not keep
                i += 1
            new_loop_count = loop_indexer + 1
        elif prev_outside:
            new_loop_count = 0
    return buffer, new_loop_count


@qd.func
def func_trim_all_in_place(buffer, trim_count, loop_count):
    """``trim_all_in_place``: clip B's polygon (row 0) by A's (row 5); a segment on either side is clipped as a
    segment.
    """
    eps = qd.f32(1.0e-5)
    out_count = 0
    if trim_count <= 1:
        out_count = qd.min(1, loop_count)
    elif trim_count == 2 or loop_count == 2:
        start = func_row2(buffer, 0)
        end = func_row2(buffer, 1)
        if trim_count == 2:
            start = func_row2(buffer, 5)
            end = func_row2(buffer, 6)
        direction = end - start
        length_sq = func_dot2(direction, direction)
        if length_sq > eps * eps:
            lo = qd.f32(0.0)
            hi = qd.f32(1.0)
            rejected = False
            if trim_count == 2 and loop_count == 2:
                other_start = func_row2(buffer, 0)
                other_end = func_row2(buffer, 1)
                other_direction = other_end - other_start
                cross = direction[0] * other_direction[1] - direction[1] * other_direction[0]
                if qd.abs(cross) > qd.f32(1.0e-6) * qd.sqrt(length_sq * func_dot2(other_direction, other_direction)):
                    rejected = True
                else:
                    t0 = func_dot2(other_start - start, direction) / length_sq
                    t1 = func_dot2(other_end - start, direction) / length_sq
                    lo = qd.max(lo, qd.min(t0, t1))
                    hi = qd.min(hi, qd.max(t0, t1))
            else:
                polygon_start = 5
                polygon_count = trim_count
                if trim_count == 2:
                    polygon_start = 0
                    polygon_count = loop_count
                for i in range(polygon_count):
                    edge_start = func_row2(buffer, polygon_start + i)
                    edge_end = func_row2(buffer, polygon_start + (i + 1) % polygon_count)
                    a = func_signed_area(edge_start, edge_end, start)
                    b = func_signed_area(edge_start, edge_end, end)
                    if a < qd.f32(0.0) and b < qd.f32(0.0):
                        rejected = True
                        break
                    if a < qd.f32(0.0):
                        lo = qd.max(lo, a / (a - b))
                    elif b < qd.f32(0.0):
                        hi = qd.min(hi, a / (a - b))
            if not rejected and hi > lo:
                buffer = func_set_row2(buffer, 0, start + lo * direction)
                buffer = func_set_row2(buffer, 1, start + hi * direction)
                out_count = 2
    else:
        out_count = loop_count
        trim_poly_0 = func_row2(buffer, 5)
        for i in range(trim_count):
            trim_seg_start = func_row2(buffer, 5 + i)
            trim_seg_end = trim_poly_0
            if i != trim_count - 1:
                trim_seg_end = func_row2(buffer, 5 + i + 1)
            buffer, out_count = func_trim_in_place(trim_seg_start, trim_seg_end, buffer, out_count)
    return buffer, out_count


@qd.func
def func_max_quadrilateral(buffer, hull_count):
    """``approx_max_quadrilateral_area_with_calipers`` on the polygon from row 0."""
    n = hull_count
    p1 = 0
    p3 = 1
    hp1 = func_row2(buffer, p1)
    hp3 = func_row2(buffer, p3)
    diff = func_v2(hp1[0] - hp3[0], hp1[1] - hp3[1])
    max_dist_sq = diff[0] * diff[0] + diff[1] * diff[1]
    tie_epsilon_rel = qd.f32(1.0e-3)
    j = 1
    for i in range(n):
        hull_i = func_row2(buffer, i)
        hull_i_plus_1 = func_row2(buffer, (i + 1) % n)
        while True:
            hull_j = func_row2(buffer, j)
            hull_j_plus_1 = func_row2(buffer, (j + 1) % n)
            area_j_plus_1 = func_signed_area(hull_i, hull_i_plus_1, hull_j_plus_1)
            area_j = func_signed_area(hull_i, hull_i_plus_1, hull_j)
            if area_j_plus_1 > area_j:
                j = (j + 1) % n
            else:
                break
        hi = func_row2(buffer, i)
        hj = func_row2(buffer, j)
        d1 = func_v2(hi[0] - hj[0], hi[1] - hj[1])
        dist_sq_1 = d1[0] * d1[0] + d1[1] * d1[1]
        if dist_sq_1 > max_dist_sq * (qd.f32(1.0) + tie_epsilon_rel):
            max_dist_sq = dist_sq_1
            p1 = i
            p3 = j
        hip1 = func_row2(buffer, (i + 1) % n)
        d2 = func_v2(hip1[0] - hj[0], hip1[1] - hj[1])
        dist_sq_2 = d2[0] * d2[0] + d2[1] * d2[1]
        if dist_sq_2 > max_dist_sq * (qd.f32(1.0) + tie_epsilon_rel):
            max_dist_sq = dist_sq_2
            p1 = (i + 1) % n
            p3 = j

    p2 = 0
    p4 = 0
    max_area_1 = qd.f32(0.0)
    max_area_2 = qd.f32(0.0)
    hull_p1 = func_row2(buffer, p1)
    hull_p3 = func_row2(buffer, p3)
    for i in range(n):
        hull_i = func_row2(buffer, i)
        area = func_signed_area(hull_p1, hull_p3, hull_i)
        if area > max_area_1 * (qd.f32(1.0) + tie_epsilon_rel):
            max_area_1 = area
            p2 = i
        elif -area > max_area_2 * (qd.f32(1.0) + tie_epsilon_rel):
            max_area_2 = -area
            p4 = i
    return qd.Vector([p1, p2, p3, p4], dt=qd.i32)


@qd.func
def func_polygon_width(buffer, start, loop_count):
    """``polygon_width``: area over the larger bounding extent of the polygon from row ``start``."""
    out = qd.f32(0.0)
    if loop_count >= 3:
        lower = func_row2(buffer, start)
        upper = func_row2(buffer, start)
        twice_area = qd.f32(0.0)
        for i in range(loop_count):
            p = func_row2(buffer, start + i)
            q = func_row2(buffer, start + (i + 1) % loop_count)
            lower = func_v2(qd.min(lower[0], p[0]), qd.min(lower[1], p[1]))
            upper = func_v2(qd.max(upper[0], p[0]), qd.max(upper[1], p[1]))
            twice_area += p[0] * q[1] - q[0] * p[1]
        extent = qd.max(upper[0] - lower[0], upper[1] - lower[1])
        if extent > qd.f32(0.0):
            out = qd.f32(0.5) * qd.abs(twice_area) / extent
    return out


@qd.func
def func_remove_zero_length_edges(buffer, loop_count, eps):
    """``remove_zero_length_edges`` of the polygon from row 0."""
    new_loop_count = 0
    if loop_count >= 2:
        write_idx = 0
        for read_idx in range(1, loop_count):
            diff = func_row2(buffer, read_idx) - func_row2(buffer, write_idx)
            if func_dot2(diff, diff) > eps * eps:
                write_idx += 1
                buffer = func_set_row2(buffer, write_idx, func_row2(buffer, read_idx))
        if write_idx > 0:
            diff = func_row2(buffer, write_idx) - func_row2(buffer, 0)
            if func_dot2(diff, diff) < eps * eps:
                new_loop_count = write_idx
            else:
                new_loop_count = write_idx + 1
        else:
            new_loop_count = write_idx + 1
        if new_loop_count < 2:
            new_loop_count = 0
    return buffer, new_loop_count


@qd.func
def func_point_in_contact_polygon(point, buffer, start, count):
    """``point_in_contact_polygon``: inside the convex polygon from row ``start``, of either winding, within EPS."""
    eps = qd.f32(1.0e-5)
    side = qd.f32(0.0)
    inside = count >= 3
    for k in range(count):
        edge_start = func_row2(buffer, start + k)
        edge = func_row2(buffer, start + (k + 1) % count) - edge_start
        cross = edge[0] * (point[1] - edge_start[1]) - edge[1] * (point[0] - edge_start[0])
        if cross * cross > eps * eps * func_dot2(edge, edge):
            if side == qd.f32(0.0):
                side = qd.f32(1.0)
                if cross < qd.f32(0.0):
                    side = qd.f32(-1.0)
            elif cross * side < qd.f32(0.0):
                inside = False
    return inside


@qd.func
def func_write_vertex_face_contacts(
    vertex_points,
    buffer,
    vertex_start,
    vertex_count,
    vertex_anchor,
    vertex_on_a,
    face_n,
    face_d,
    face_start,
    face_count,
    normal_local,
    orientation_a,
    position_a_world,
    cand_center,
    cand_distance,
    cand_present,
):
    """``write_vertex_face_contacts``: the sampled support points of a non-planar feature inside a verified face's
    polygon, projected onto the face; the four deepest, in sample order, as candidates 0 to 3.
    """
    eps = qd.f32(1.0e-5)
    distances = qd.Vector([0.0, 0.0, 0.0, 0.0, 0.0], dt=qd.f32)
    candidates = 0
    for i in qd.static(range(5)):
        distances[i] = qd.f32(1.0e30)
        if i < vertex_count:
            vertex = func_row3(vertex_points, i)
            if func_length_sq(vertex - vertex_anchor) > eps * eps and func_point_in_contact_polygon(
                func_row2(buffer, vertex_start + i), buffer, face_start, face_count
            ):
                on_face = func_ray_plane_intersection(vertex, normal_local, face_d, face_n)
                signed_distance = func_dot(on_face - vertex, normal_local)
                if not vertex_on_a:
                    signed_distance = -signed_distance
                distances[i] = signed_distance
                candidates += 1
    if candidates > 4:
        shallowest = 0
        for i in qd.static(range(1, 5)):
            if distances[i] > distances[shallowest]:
                shallowest = i
        distances[shallowest] = qd.f32(1.0e30)
    written = 0
    for i in qd.static(range(5)):
        if distances[i] < qd.f32(1.0e30):
            vertex = func_row3(vertex_points, i)
            on_face = func_ray_plane_intersection(vertex, normal_local, face_d, face_n)
            contact_point_local = qd.f32(0.5) * (vertex + on_face)
            contact_point_world = func_quat_rotate(orientation_a, contact_point_local) + position_a_world
            cand_center = func_set_row3(cand_center, written, contact_point_world)
            cand_distance[written] = distances[i]
            cand_present[written] = 1
            written += 1
    return written, cand_center, cand_distance, cand_present


@qd.func
def func_extract_manifold(
    buffer,
    a_count,
    b_count,
    normal_local,
    tangent_a,
    tangent_b,
    center_local,
    proj_a_n,
    proj_a_d,
    proj_b_n,
    proj_b_d,
    orientation_a,
    position_a_world,
    cand_center,
    cand_distance,
    cand_present,
):
    """``extract_4_point_contact_manifolds``: clip B's polygon by A's, merge close vertices, keep up to four (the
    largest quadrilateral of more) and project each onto both bodies' planes.
    """
    eps = qd.f32(1.0e-5)
    normal_dot = qd.abs(func_dot(proj_a_n, proj_b_n))
    merge_distance = qd.min(
        qd.max(
            qd.f32(0.5) * qd.min(func_polygon_width(buffer, 5, a_count), func_polygon_width(buffer, 0, b_count)), eps
        ),
        qd.f32(0.0031622776601683794),
    )
    buffer, loop_count = func_trim_all_in_place(buffer, a_count, b_count)
    buffer, loop_count = func_remove_zero_length_edges(buffer, loop_count, merge_distance)
    if loop_count > 1:
        result = qd.Vector([0, 1, 2, 3], dt=qd.i32)
        if loop_count > 4:
            result = func_max_quadrilateral(buffer, loop_count)
            loop_count = 4
        for i in range(loop_count):
            ia = result[i]
            p_local = buffer[ia, 0] * tangent_a + buffer[ia, 1] * tangent_b + center_local
            a = func_ray_plane_intersection(p_local, normal_local, proj_a_d, proj_a_n)
            b = func_ray_plane_intersection(p_local, normal_local, proj_b_d, proj_b_n)
            contact_point_local = qd.f32(0.5) * (a + b)
            signed_distance = func_dot(b - a, normal_local)
            contact_point_world = func_quat_rotate(orientation_a, contact_point_local) + position_a_world
            cand_center = func_set_row3(cand_center, i, contact_point_world)
            cand_distance[i] = signed_distance
            cand_present[i] = 1
    else:
        normal_dot = qd.f32(0.0)
        loop_count = 0
    return loop_count, normal_dot, cand_center, cand_distance, cand_present


@qd.func
def func_build_manifold(half_a, half_b, orientation_a, position_a_world, rel_q, rel_p, p_a, p_b, normal):
    """``build_manifold`` of two boxes: sample both contact features with five support directions tilted 2 degrees
    around the normal, then clip their polygons (or project a vertex feature onto a face), and add the deepest witness
    when the planes are not parallel to 0.1 degree or nothing else was found. Returns the world normal and the
    candidates in ``sort_sub_key`` order.
    """
    eps = qd.f32(1.0e-5)
    cos_tilt_angle = qd.f32(0.9993908270190958)
    sin_tilt_angle = qd.f32(0.03489949670250097)
    a_count = 0
    b_count = 0
    tangent_a, tangent_b = func_orthonormal_basis(normal)

    zero = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    reference_a = zero
    previous_a = zero
    normal_a = zero
    area_a = qd.f32(0.0)
    nonplanar_a = False
    reference_b = zero
    previous_b = zero
    normal_b = zero
    area_b = qd.f32(0.0)
    nonplanar_b = False
    points_a = qd.Matrix.zero(qd.f32, 5, 3)
    points_b = qd.Matrix.zero(qd.f32, 5, 3)
    center = qd.f32(0.5) * (p_a + p_b)
    buffer = qd.Matrix.zero(qd.f32, 10, 2)

    local_normal_b = func_quat_rotate_inv(rel_q, -normal)
    local_ta_b = func_quat_rotate_inv(rel_q, -tangent_a)
    local_tb_b = func_quat_rotate_inv(rel_q, -tangent_b)

    for e in qd.static(range(5)):
        c = qd.f32(1.0)
        s = qd.f32(0.0)
        if qd.static(e == 1):
            c = qd.f32(0.30901699437494745)
            s = qd.f32(0.9510565162951535)
        elif qd.static(e == 2):
            c = qd.f32(-0.8090169943749473)
            s = qd.f32(0.5877852522924732)
        elif qd.static(e == 3):
            c = qd.f32(-0.8090169943749476)
            s = qd.f32(-0.587785252292473)
        elif qd.static(e == 4):
            c = qd.f32(0.30901699437494723)
            s = qd.f32(-0.9510565162951536)
        c_sin = c * sin_tilt_angle
        s_sin = s * sin_tilt_angle

        dir_a = normal * cos_tilt_angle + c_sin * tangent_a + s_sin * tangent_b
        pt_a_3d = func_box_support(half_a, dir_a)
        projected_a = pt_a_3d - center
        pt_a_2d = func_v2(func_dot(tangent_a, projected_a), func_dot(tangent_b, projected_a))
        buffer, a_count, was_added_a = func_add_avoid_duplicates(buffer, 5, a_count, pt_a_2d, eps)
        if was_added_a:
            points_a = func_set_row3(points_a, a_count - 1, pt_a_3d)
            reference_a, previous_a, normal_a, area_a, nonplanar_a = func_update_plane_tracker(
                reference_a, previous_a, normal_a, area_a, nonplanar_a, pt_a_3d, a_count - 1
            )

        local_dir_b = local_normal_b * cos_tilt_angle + c_sin * local_ta_b + s_sin * local_tb_b
        pt_b_local = func_box_support(half_b, local_dir_b)
        pt_b_3d = func_quat_rotate(rel_q, pt_b_local) + rel_p
        projected_b = pt_b_3d - center
        pt_b_2d = func_v2(func_dot(tangent_a, projected_b), func_dot(tangent_b, projected_b))
        buffer, b_count, was_added_b = func_add_avoid_duplicates(buffer, 0, b_count, pt_b_2d, eps)
        if was_added_b:
            points_b = func_set_row3(points_b, b_count - 1, pt_b_3d)
            reference_b, previous_b, normal_b, area_b, nonplanar_b = func_update_plane_tracker(
                reference_b, previous_b, normal_b, area_b, nonplanar_b, pt_b_3d, b_count - 1
            )

    normal_world = func_quat_rotate(orientation_a, normal)
    cand_center = qd.Matrix.zero(qd.f32, 5, 3)
    cand_distance = qd.Vector([0.0, 0.0, 0.0, 0.0, 0.0], dt=qd.f32)
    cand_present = qd.Vector([0, 0, 0, 0, 0], dt=qd.i32)

    feature_a_flat = func_feature_supports_anchor(reference_a, normal_a, area_a, nonplanar_a, p_a)
    feature_b_flat = func_feature_supports_anchor(reference_b, normal_b, area_b, nonplanar_b, p_b)
    count_out = 0
    normal_dot = qd.f32(0.0)
    if a_count < 2 or b_count < 2 or not feature_a_flat or not feature_b_flat:
        if feature_a_flat != feature_b_flat:
            face_on_b = feature_b_flat
            vertex_points = points_a
            vertex_start = 5
            vertex_count = a_count
            vertex_anchor = p_a
            face_start = 0
            face_count = b_count
            face_normal = normal_b
            face_area = area_b
            face_anchor = p_b
            if not face_on_b:
                vertex_points = points_b
                vertex_start = 0
                vertex_count = b_count
                vertex_anchor = p_b
                face_start = 5
                face_count = a_count
                face_normal = normal_a
                face_area = area_a
                face_anchor = p_a
            if face_area > qd.f32(0.0):
                face_n = face_normal * (qd.f32(1.0) / qd.sqrt(face_area))
                face_d = -func_dot(face_anchor, face_n)
                face_supported = not func_excess_normal_deviation(normal, face_n)
                if face_supported:
                    if face_on_b:
                        face_supported = func_feature_plane_is_supporting(
                            half_b, face_n, face_d, normal, True, rel_q, rel_p
                        )
                    else:
                        face_supported = func_feature_plane_is_supporting(
                            half_a, face_n, face_d, normal, False, rel_q, rel_p
                        )
                if face_supported:
                    count_out, cand_center, cand_distance, cand_present = func_write_vertex_face_contacts(
                        vertex_points,
                        buffer,
                        vertex_start,
                        vertex_count,
                        vertex_anchor,
                        face_on_b,
                        face_n,
                        face_d,
                        face_start,
                        face_count,
                        normal,
                        orientation_a,
                        position_a_world,
                        cand_center,
                        cand_distance,
                        cand_present,
                    )
    else:
        proj_a_n, proj_a_d, proj_b_n, proj_b_d = func_body_projectors(
            reference_a, previous_a, normal_a, area_a, p_a, reference_b, previous_b, normal_b, area_b, p_b, normal
        )
        valid_planes = not func_excess_normal_deviation(normal, proj_a_n) and not func_excess_normal_deviation(
            normal, proj_b_n
        )
        if valid_planes and (area_a == qd.f32(0.0) or func_length_sq(func_cross(normal, proj_a_n)) > qd.f32(0.0)):
            valid_planes = func_feature_plane_is_supporting(half_a, proj_a_n, proj_a_d, normal, False, rel_q, rel_p)
        if valid_planes and (area_b == qd.f32(0.0) or func_length_sq(func_cross(normal, proj_b_n)) > qd.f32(0.0)):
            valid_planes = func_feature_plane_is_supporting(half_b, proj_b_n, proj_b_d, normal, True, rel_q, rel_p)
        if valid_planes:
            num_manifold_points, normal_dot, cand_center, cand_distance, cand_present = func_extract_manifold(
                buffer,
                a_count,
                b_count,
                normal,
                tangent_a,
                tangent_b,
                center,
                proj_a_n,
                proj_a_d,
                proj_b_n,
                proj_b_d,
                orientation_a,
                position_a_world,
                cand_center,
                cand_distance,
                cand_present,
            )
            count_out = qd.min(num_manifold_points, 4)

    if normal_dot < qd.f32(0.9999984769132877) or count_out == 0:
        deepest_center_local = qd.f32(0.5) * (p_a + p_b)
        deepest_signed_distance = func_dot(p_b - p_a, normal)
        deepest_center_world = func_quat_rotate(orientation_a, deepest_center_local) + position_a_world
        cand_center = func_set_row3(cand_center, count_out, deepest_center_world)
        cand_distance[count_out] = deepest_signed_distance
        cand_present[count_out] = 1
    return normal_world, cand_center, cand_distance, cand_present


# ----------------------------------------------------------------------------------------------------------------
# The box-box query (NW/geometry/collision_convex.py: solve_convex_multi_contact)
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_box_box_contacts(half_a, half_b, pos_a, quat_a, pos_b, quat_b, margin_a, margin_b, gap_sum):
    """The contact candidates of two boxes at their world poses: the world normal from A to B (not normalized, as
    Newton passes it to the writer), the candidates' world midpoints and signed distances in rows 0 to 4 by
    ``sort_sub_key``, and which rows hold a candidate. The writer's gap test is the caller's.
    """
    rel_q = func_quat_mul(func_quat_inverse(quat_a), quat_b)
    rel_p = func_quat_rotate_inv(quat_a, pos_b - pos_a)

    # MPR's inflation, away from the resting signed distance
    margin_sum = margin_a + margin_b
    eps = qd.f32(1.0e-4)
    enlarge = qd.f32(0.0)
    if margin_sum <= qd.f32(0.0):
        enlarge = eps
    elif margin_sum < eps:
        enlarge = qd.f32(2.0) * eps
    contact_threshold = gap_sum + margin_a + margin_b

    collision, point_a, point_b, normal, penetration = func_mpr_core(half_a, half_b, rel_q, rel_p, enlarge)
    signed_distance = qd.f32(0.0)
    if collision:
        signed_distance = -penetration + enlarge
        half_enlarge = enlarge * qd.f32(0.5)
        point_a = point_a - normal * half_enlarge
        point_b = point_b + normal * half_enlarge
    else:
        max_dist = qd.f32(0.0)
        if contact_threshold > qd.f32(0.0):
            world_scale = (qd.abs(pos_a[0]) + qd.abs(pos_a[1]) + qd.abs(pos_a[2])) + (
                qd.abs(pos_b[0]) + qd.abs(pos_b[1]) + qd.abs(pos_b[2])
            )
            max_dist = contact_threshold + qd.f32(7.62939456e-06) * world_scale
        _separated, point_a, point_b, normal, signed_distance = func_gjk(
            half_a, half_b, rel_q, rel_p, qd.f32(0.0), qd.f32(1.0e-4), max_dist
        )

    normal_world = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    cand_center = qd.Matrix.zero(qd.f32, 5, 3)
    cand_distance = qd.Vector([0.0, 0.0, 0.0, 0.0, 0.0], dt=qd.f32)
    cand_present = qd.Vector([0, 0, 0, 0, 0], dt=qd.i32)
    if signed_distance > contact_threshold:
        point = qd.f32(0.5) * (point_a + point_b)
        point = func_quat_rotate(quat_a, point) + pos_a
        normal_world = func_quat_rotate(quat_a, normal)
        cand_center = func_set_row3(cand_center, 0, point)
        cand_distance[0] = signed_distance
        cand_present[0] = 1
    else:
        normal_world, cand_center, cand_distance, cand_present = func_build_manifold(
            half_a, half_b, quat_a, pos_a, rel_q, rel_p, point_a, point_b, normal
        )
    return normal_world, cand_center, cand_distance, cand_present
