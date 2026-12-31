"""Float32 wxyz quaternion and 7-vector pose helpers for Rigid NeDO, backed by ``genesis.utils.geom``.

Every pose in Rigid NeDO is a 7-vector ``(px, py, pz, qw, qx, qy, qz)`` using Eden's canonical ``(w, x, y, z)``
quaternion order. Each helper delegates to ``genesis.utils.geom`` and casts to ``qd.f32`` so NeDO kernels stay in
single precision even under ``gs.init(precision="64")``.
"""

import quadrants as qd
from genesis.utils.geom import (
    qd_inv_quat,
    qd_quat_mul,
    qd_quat_to_rotvec,
    qd_rotvec_to_quat,
    qd_transform_by_quat_fast,
    qd_transform_by_trans_quat_fast,
    qd_vec_to_skew,
)


@qd.func
def func_length(v):
    """Warp's ``length``. ``Vector.norm`` is avoided: at Genesis precision 64 it computes in float64."""
    return qd.sqrt(v.norm_sqr())


@qd.func
def func_normalize(v):
    """Warp's ``normalize``: ``v / |v|``, or 0 for a zero vector."""
    length = func_length(v)
    out = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    if length > qd.f32(0.0):
        out = v / length
    return out


@qd.func
def func_dot(a, b):
    """Float32 dot product of two 3-vectors."""
    return a.dot(b)


@qd.func
def func_cross(a, b):
    """Float32 cross product of two 3-vectors."""
    return a.cross(b)


@qd.func
def func_length_sq(v):
    """Squared length ``dot(v, v)`` of a float32 3-vector."""
    return v.norm_sqr()


@qd.func
def func_vec_to_skew(v):
    """Float32 3x3 skew-symmetric matrix of 3-vector ``v``."""
    return qd.cast(qd_vec_to_skew(v), qd.f32)


@qd.func
def func_quat_rotate(q, x):
    """Rotate 3-vector ``x`` by unit wxyz quaternion ``q``."""
    return qd.cast(qd_transform_by_quat_fast(x, q), qd.f32)


@qd.func
def func_quat_rotate_inv(q, x):
    """Rotate 3-vector ``x`` by the inverse of unit wxyz quaternion ``q``."""
    return qd.cast(qd_transform_by_quat_fast(x, qd_inv_quat(q)), qd.f32)


@qd.func
def func_quat_mul(a, b):
    """Hamilton product ``a b`` of two wxyz quaternions."""
    return qd.cast(qd_quat_mul(a, b), qd.f32)


@qd.func
def func_quat_inverse(q):
    """Conjugate (inverse for unit) of wxyz quaternion ``q``."""
    return qd.cast(qd_inv_quat(q), qd.f32)


@qd.func
def func_quat_normalize(q):
    """Normalize wxyz quaternion ``q``, returning identity ``(1, 0, 0, 0)`` if zero."""
    length = qd.sqrt(q.dot(q))
    out = qd.Vector([qd.f32(1.0), qd.f32(0.0), qd.f32(0.0), qd.f32(0.0)], dt=qd.f32)
    if length > qd.f32(0.0):
        out = q * (qd.f32(1.0) / length)
    return out


@qd.func
def func_rotvec_to_quat(rotvec):
    """Unit wxyz quaternion for rotation vector ``rotvec``."""
    return qd.cast(qd_rotvec_to_quat(rotvec), qd.f32)


@qd.func
def func_quat_to_rotvec(q):
    """Rotation vector ``axis * angle`` of wxyz quaternion ``q`` (shortest arc, Taylor series near identity)."""
    return qd.cast(qd_quat_to_rotvec(q), qd.f32)


@qd.func
def func_tf_pos(X):
    """Translation 3-vector of a 7-vector pose ``(p, q_wxyz)``."""
    return qd.Vector([X[0], X[1], X[2]], dt=qd.f32)


@qd.func
def func_tf_quat(X):
    """Orientation wxyz quaternion of a 7-vector pose ``(p, q_wxyz)``."""
    return qd.Vector([X[3], X[4], X[5], X[6]], dt=qd.f32)


@qd.func
def func_tf_pose(p, q):
    """7-vector pose ``(p, q_wxyz)`` from translation ``p`` and wxyz quaternion ``q``."""
    return qd.Vector([p[0], p[1], p[2], q[0], q[1], q[2], q[3]], dt=qd.f32)


@qd.func
def func_identity_tf():
    """Identity 7-vector pose ``(0, 0, 0, 1, 0, 0, 0)``."""
    return qd.Vector([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dt=qd.f32)


@qd.func
def func_joint_frame(pose, local):
    """Place a joint anchor with Warp's unit quaternion product order.

    The two-cross-product shortcut changes the last bit of an anchor. Subtracting
    nearly coincident anchors before multiplying by the penalty amplifies that error.
    """
    q = func_tf_quat(pose)
    offset = func_joint_rotate(q, func_tf_pos(local))
    return func_tf_pose(func_tf_pos(pose) + offset, func_quat_mul(q, func_tf_quat(local)))


@qd.func
def func_joint_rotate(q, v):
    """Use the same unit-quaternion rotation for joint anchors and the angular Jacobian."""
    axis = qd.Vector([q[1], q[2], q[3]], dt=qd.f32)
    two = qd.f32(2.0)
    return v * (two * q[0] * q[0] - qd.f32(1.0)) + axis * (two * func_dot(axis, v)) + func_cross(axis, v) * q[0] * two


@qd.func
def func_quat_to_matrix(q):
    """Warp forms the joint basis by rotating the three unit axes without renormalizing q."""
    basis = qd.Matrix.identity(qd.f32, 3)
    return qd.Matrix.cols([func_joint_rotate(q, basis[:, i]) for i in qd.static(range(3))])


@qd.func
def func_tf_multiply(A, B):
    """Compose two 7-vector poses ``A B = (rot(qA, pB) + pA, qA qB)``."""
    qa = func_tf_quat(A)
    p = func_quat_rotate(qa, func_tf_pos(B)) + func_tf_pos(A)
    q = func_quat_mul(qa, func_tf_quat(B))
    return func_tf_pose(p, q)


@qd.func
def func_tf_point(X, x):
    """Transform point ``x`` by 7-vector pose ``X``: ``pX + rot(qX, x)``."""
    return qd.cast(qd_transform_by_trans_quat_fast(x, func_tf_pos(X), func_tf_quat(X)), qd.f32)


@qd.func
def func_tf_point_inv(X, x):
    """Transform point ``x`` by ``inverse(X)``: ``rot(qX^-1, x - pX)``."""
    return func_quat_rotate_inv(func_tf_quat(X), x - func_tf_pos(X))
