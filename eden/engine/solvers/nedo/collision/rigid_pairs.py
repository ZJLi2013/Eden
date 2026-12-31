"""Body-body contact of NeDO bodies: Newton's narrowphase records in fixed slots, their force and its export.

What ``SolverNeDO`` of newton-neural PR 8 does with the rigid contact records of Newton's collision pipeline (spec 12.3
and 12.7), with the records made here instead of by the pipeline.

Detection (:meth:`NedoRigidPairs.detect`), once per NeDO step at the step-start body poses. The shape pairs are
Newton's ``shape_contact_pairs`` (joint parent-child and same-body pairs already filtered), each ordered by shape type
as Newton's narrowphase orders them, so that shape ``a`` has the lower type: a plane before a sphere, a capsule or a
box, a sphere before a box. Each pair owns a fixed block of slots, one per contact its kind can make: plane-sphere 1,
plane-capsule 2, plane-box 4, capsule-capsule 2, sphere-box 1, box-box 5. The analytic kinds are Newton's
``collide_plane_sphere``, ``_collide_plane_capsule_contacts``, ``collide_plane_box``, ``collide_capsule_capsule`` and
``collide_sphere_box`` (``NW/geometry/collision_primitive.py``), called as ``narrow_phase_primitive_kernel`` calls them
(``NW/geometry/narrow_phase.py:536``), with its gap test (``_contact_passes_gap_check_precomputed``,
``NW/geometry/contact_data.py:179``). Box-box is Newton's MPR and contact manifold (``box_box.py``). Slot ``k`` of a pair
holds Newton's candidate ``k`` (its ``sort_sub_key``) with a valid flag, and the writer stores what
``_write_contact_at_index`` of ``NW/sim/collide.py:229-258`` stores: the skeleton points ``c -/+ n (d / 2 + r_eff)`` in
the frames of the two bodies, the surface offsets ``R_a^-1 ((r_eff_a + margin_a) n)`` and ``R_b^-1 (-(r_eff_b +
margin_b) n)``, the margins ``r_eff + margin`` and the normal from shape ``a`` to shape ``b``. The pairs are sorted by
``(shape_a, shape_b)``, so the valid slots in slot order are the records in the order ``(shape_a, shape_b, sub_key)``.
Each environment numbers them with a prefix sum (``rows``, ``slot_of_row``, ``count``): no atomic, and environment
``b`` reads only its own body poses.

Newton's broad phase (AABBs grown by margin plus gap) admits every pair the narrowphase gap test admits, so it is left
out. Its pipeline takes record slots with an atomic counter, which orders the records by thread timing on CUDA; on the
CPU the PR's records come pair by pair, analytic pairs first, each pair's in ``sub_key`` order.

Force (:meth:`NedoRigidPairs.evaluate`, ``body_body_contact`` of ``PR/K:875-1000``). One thread per slot and
environment computes the record's wrench on both bodies at the iterate ``body_q``, with ``body_q_prev`` for the damping
and the friction: penetration ``p = (margin0 + margin1) - n . (x_b - x_a)`` of the skeleton points, load ``N = k p``
(Newton's quadratic law) with ``k`` the mean stiffness, damping ``-kd (approach) n`` on approach, regularized Coulomb
friction on the slip of the surface anchors (``forces.func_projected_isotropic_friction``, ``eps = friction_epsilon
dt``). Body ``a`` takes ``-(f_n + f_t)``, body ``b`` ``f_n + f_t``, the normal part at the skeleton points and the
friction at the anchors, torques about each centre of mass. A record whose two shapes share a body, or with no
penetration, gives zero. Then one thread per body and environment sums its slots in slot order through a CSR built
here (``body_entry_start``, ``body_entry``), and writes the total: no float atomic, the same bits run to run.

Export (:meth:`NedoRigidPairs.export`, ``export_body_body_contact_force``, ``PR/K:1035-1088``): row ``r < count`` holds
the wrench on body ``a`` of record ``r`` (force, then torque about its centre of mass, the world origin for a static
shape), every other row zero.

Layouts. Poses are 7 float32 values ``(px, py, pz, qw, qx, qy, qz)`` in Eden order. ``body_q`` and ``body_q_prev`` are
``(BODIES, B)``, the shape transforms in their body's frame ``(SHAPES,)``. A shape on body -1 is static and its
transform is its world pose. Shape types are Newton's ``GeoType`` codes (:data:`NEWTON_PLANE` and the others).
"""

import dataclasses

import genesis as gs
import numpy as np
import quadrants as qd
from genesis.engine.solvers.rigid.collider.utils import func_closest_points_on_segments, func_det3
from genesis.utils.data import ENVS, Config, Data, DataKind, Size, field

from eden.engine.solvers.nedo.collision.box_box import (
    func_box_box_contacts,
    func_mat_t_vec,
    func_mat_vec,
    func_rot_columns,
    func_row3,
)
from eden.engine.solvers.nedo.data import BODIES
from eden.engine.solvers.nedo.forces import func_projected_isotropic_friction
from eden.engine.solvers.nedo.rigid.geom import (  # noqa: F401
    func_cross,
    func_dot,
    func_identity_tf,
    func_length,
    func_normalize,
    func_quat_mul,
    func_quat_rotate,
    func_quat_rotate_inv,
    func_tf_multiply,
    func_tf_point,
    func_tf_point_inv,
    func_tf_pos,
    func_tf_pose,
    func_tf_quat,
)
from eden.utils.geom import inv_transform_pos_quat_by_trans_quat

#: Newton's ``GeoType`` codes of the shapes NeDO bodies collide with (``NW/geometry/types.py``).
NEWTON_PLANE = 1
NEWTON_SPHERE = 3
NEWTON_CAPSULE = 4
NEWTON_BOX = 7
NEWTON_TYPE_NAMES = {NEWTON_PLANE: "PLANE", NEWTON_SPHERE: "SPHERE", NEWTON_CAPSULE: "CAPSULE", NEWTON_BOX: "BOX"}

#: Pair kinds, the order of the kernel's branches.
PAIR_PLANE_SPHERE = 0
PAIR_PLANE_CAPSULE = 1
PAIR_PLANE_BOX = 2
PAIR_CAPSULE_CAPSULE = 3
PAIR_SPHERE_BOX = 4
PAIR_BOX_BOX = 5

#: The kind of a pair of Newton types, the lower type first, and its slot count.
PAIR_KINDS = {
    (NEWTON_PLANE, NEWTON_SPHERE): PAIR_PLANE_SPHERE,
    (NEWTON_PLANE, NEWTON_CAPSULE): PAIR_PLANE_CAPSULE,
    (NEWTON_PLANE, NEWTON_BOX): PAIR_PLANE_BOX,
    (NEWTON_CAPSULE, NEWTON_CAPSULE): PAIR_CAPSULE_CAPSULE,
    (NEWTON_SPHERE, NEWTON_BOX): PAIR_SPHERE_BOX,
    (NEWTON_BOX, NEWTON_BOX): PAIR_BOX_BOX,
}
PAIR_SLOTS = {
    PAIR_PLANE_SPHERE: 1,
    PAIR_PLANE_CAPSULE: 2,
    PAIR_PLANE_BOX: 4,
    PAIR_CAPSULE_CAPSULE: 2,
    PAIR_SPHERE_BOX: 1,
    PAIR_BOX_BOX: 5,
}

#: Newton's ``MAXVAL``: the distance of a candidate contact a collide function did not produce.
MAXVAL = 1.0e10

RIGID_PAIRS = Size("rigid_pairs")
RIGID_SLOTS = Size("rigid_slots")
RIGID_BODY_ENTRIES = Size("rigid_body_entries")


# ----------------------------------------------------------------------------------------------------------------
# The pair table, built on the host
# ----------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RigidPairTable:
    """The shape pairs of a model, their slots and the slots each body sums, as built by :func:`rigid_pair_table`.

    `shape_a` / `shape_b` (pairs,) are the shapes of each pair, `shape_a` of the lower Newton type (the lower index
    for equal types), sorted by ``(shape_a, shape_b)``; `kind` (pairs,) the pair kind; `slot_start` (pairs + 1,) the
    first slot of each pair. `slot_pair` / `slot_sub` (slots,) give the pair of each slot and its candidate index
    (Newton's ``sort_sub_key``). Body ``i`` sums the entries ``body_entry[body_entry_start[i]:body_entry_start[i + 1]]``,
    ascending, each ``2 * slot + side`` with side 0 for shape ``a`` and 1 for shape ``b``.
    """

    shape_a: np.ndarray
    shape_b: np.ndarray
    kind: np.ndarray
    slot_start: np.ndarray
    slot_pair: np.ndarray
    slot_sub: np.ndarray
    body_entry_start: np.ndarray
    body_entry: np.ndarray

    @property
    def pair_count(self) -> int:
        return len(self.shape_a)

    @property
    def slot_count(self) -> int:
        return int(self.slot_start[-1])


def rigid_pair_table(
    shape_type: np.ndarray, shape_body: np.ndarray, contact_pairs: np.ndarray, body_count: int
) -> RigidPairTable:
    """The pair table of a model.

    Args:
        shape_type: (S,) Newton ``GeoType`` code of every shape.
        shape_body: (S,) body of every shape, -1 for a static shape.
        contact_pairs: (C, 2) the shape pairs that may collide, Newton's ``shape_contact_pairs`` (joint parent-child
            and same-body pairs left out), in any order.
        body_count: Number of bodies.

    Raises
    ------
        ValueError: A pair has a combination of types NeDO bodies cannot collide, or names a shape that does not exist.
    """
    shape_type = np.asarray(shape_type, dtype=np.int64)
    shape_body = np.asarray(shape_body, dtype=np.int64)
    contact_pairs = np.asarray(contact_pairs, dtype=np.int64).reshape(-1, 2)
    shape_count = len(shape_type)
    if len(shape_body) != shape_count:
        raise ValueError(f"rigid_pair_table: shape_type has {shape_count} shapes, shape_body {len(shape_body)}.")
    out_of_range = contact_pairs[(contact_pairs < 0).any(1) | (contact_pairs >= shape_count).any(1)]
    if len(out_of_range):
        raise ValueError(
            f"rigid_pair_table: contact pair {out_of_range[0].tolist()} names a shape outside 0..{shape_count - 1}."
        )
    pairs = []
    for s0, s1 in contact_pairs.tolist():
        if s0 == s1:
            continue
        t0, t1 = int(shape_type[s0]), int(shape_type[s1])
        # Newton's narrowphase puts the lower type first and keeps the given order for equal types
        if t0 > t1:
            s0, s1, t0, t1 = s1, s0, t1, t0
        kind = PAIR_KINDS.get((t0, t1))
        if kind is None:
            names = [NEWTON_TYPE_NAMES.get(t, f"GeoType {t}") for t in (t0, t1)]
            supported = sorted({f"{NEWTON_TYPE_NAMES[a]}-{NEWTON_TYPE_NAMES[b]}" for a, b in PAIR_KINDS})
            raise ValueError(
                f"Shapes {s0} ({names[0]}) and {s1} ({names[1]}) may collide, but NeDO bodies have no contact for "
                f"{names[0]}-{names[1]}; they collide {supported}. Change one of the two shapes, or filter the pair "
                "out of the model's contact pairs (a collision group or a filtered pair)."
            )
        pairs.append((s0, s1, kind))
    pairs.sort()
    shape_a = np.array([p[0] for p in pairs], dtype=np.int32)
    shape_b = np.array([p[1] for p in pairs], dtype=np.int32)
    kind = np.array([p[2] for p in pairs], dtype=np.int32)
    counts = np.array([PAIR_SLOTS[k] for k in kind.tolist()], dtype=np.int32)
    slot_start = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
    slot_pair = np.repeat(np.arange(len(pairs), dtype=np.int32), counts)
    slot_sub = (np.arange(int(slot_start[-1]), dtype=np.int32) - slot_start[:-1][slot_pair]).astype(np.int32)
    entries = [[] for _ in range(body_count)]
    for slot, pair in enumerate(slot_pair.tolist()):
        b0, b1 = int(shape_body[shape_a[pair]]), int(shape_body[shape_b[pair]])
        if b0 == b1:
            continue
        if b0 >= 0:
            entries[b0].append(2 * slot)
        if b1 >= 0:
            entries[b1].append(2 * slot + 1)
    body_entry_start = np.concatenate(([0], np.cumsum([len(e) for e in entries]))).astype(np.int32)
    body_entry = np.array([e for body in entries for e in body], dtype=np.int32)
    return RigidPairTable(
        shape_a=shape_a,
        shape_b=shape_b,
        kind=kind,
        slot_start=slot_start,
        slot_pair=slot_pair,
        slot_sub=slot_sub,
        body_entry_start=body_entry_start,
        body_entry=body_entry,
    )


# ----------------------------------------------------------------------------------------------------------------
# Structs and configs
# ----------------------------------------------------------------------------------------------------------------


class NedoRigidPairTable(Data, kind=DataKind.CONSTANT):
    """The pair table of :class:`RigidPairTable` on the device, its ``kind`` as `pair_kind` (``kind`` is the data
    kind of the struct).
    """

    shape_a: qd.Tensor = field(qd.i32, shape=(RIGID_PAIRS,))
    shape_b: qd.Tensor = field(qd.i32, shape=(RIGID_PAIRS,))
    pair_kind: qd.Tensor = field(qd.i32, shape=(RIGID_PAIRS,))
    slot_start: qd.Tensor = field(qd.i32, shape=(RIGID_PAIRS + 1,))
    slot_pair: qd.Tensor = field(qd.i32, shape=(RIGID_SLOTS,))
    body_entry_start: qd.Tensor = field(qd.i32, shape=(BODIES + 1,))
    body_entry: qd.Tensor = field(qd.i32, shape=(RIGID_BODY_ENTRIES,))


class NedoRigidContacts(Data, kind=DataKind.SCRATCH, shape=(RIGID_SLOTS, ENVS)):
    """
    The body-body contact records of one step, in fixed slots per shape pair and environment.

    `valid` flags the slots holding a record. `point0` / `point1` are the skeleton points in the frames of the bodies
    of shape ``a`` and shape ``b``, `offset0` / `offset1` the surface offsets in the same frames, `normal` the world
    normal from shape ``a`` to shape ``b``, `margin0` / `margin1` the effective radius plus the shape margin. `row` is
    the record's index among the environment's records (-1 for an empty slot), `slot_of_row` its inverse for rows below
    `count`. `force0`, `torque0`, `force1`, `torque1` are the wrenches of the slot on the two bodies at the last
    :meth:`NedoRigidPairs.evaluate`.
    """

    valid: qd.Tensor = field(qd.i32)
    point0: qd.Tensor = field((qd.f32, 3))
    point1: qd.Tensor = field((qd.f32, 3))
    offset0: qd.Tensor = field((qd.f32, 3))
    offset1: qd.Tensor = field((qd.f32, 3))
    normal: qd.Tensor = field((qd.f32, 3))
    margin0: qd.Tensor = field(qd.f32)
    margin1: qd.Tensor = field(qd.f32)
    row: qd.Tensor = field(qd.i32)
    slot_of_row: qd.Tensor = field(qd.i32)
    force0: qd.Tensor = field((qd.f32, 3))
    torque0: qd.Tensor = field((qd.f32, 3))
    force1: qd.Tensor = field((qd.f32, 3))
    torque1: qd.Tensor = field((qd.f32, 3))
    count: qd.Tensor = field(qd.i32, shape=(ENVS,))


class RigidPairSizes(Config):
    """Compile-time loop bounds and switches of the body-body contact kernels, and the pair kind codes. Kernels read
    constants from here, never from module globals.
    """

    pairs: int
    slots: int
    bodies: int
    envs: int
    has_box_box: bool
    has_colliders: bool
    plane_sphere: int = PAIR_PLANE_SPHERE
    plane_capsule: int = PAIR_PLANE_CAPSULE
    plane_box: int = PAIR_PLANE_BOX
    capsule_capsule: int = PAIR_CAPSULE_CAPSULE
    sphere_box: int = PAIR_SPHERE_BOX
    box_box: int = PAIR_BOX_BOX


# ----------------------------------------------------------------------------------------------------------------
# Newton's analytic collide functions (NW/geometry/collision_primitive.py)
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_collide_plane_sphere(plane_normal, plane_pos, sphere_pos, sphere_radius):
    """``collide_plane_sphere``: the signed distance and the contact midpoint."""
    dist = func_dot(sphere_pos - plane_pos, plane_normal) - sphere_radius
    pos = sphere_pos - plane_normal * (sphere_radius + qd.f32(0.5) * dist)
    return dist, pos


@qd.func
def func_collide_sphere_sphere(pos1, radius1, pos2, radius2):
    """``collide_sphere_sphere``: distance, midpoint and normal from sphere 1 to sphere 2."""
    direction = pos2 - pos1
    dist = func_length(direction)
    n = qd.Vector([1.0, 0.0, 0.0], dt=qd.f32)
    if dist != qd.f32(0.0):
        n = direction / dist
    dist = dist - (radius1 + radius2)
    pos = pos1 + n * (radius1 + qd.f32(0.5) * dist)
    return dist, pos, n


@qd.func
def func_collide_capsule_capsule(pos1, axis1_unit, radius1, half1, pos2, axis2_unit, radius2, half2):
    """``collide_capsule_capsule``: one contact for skew axes, up to two at the ends of a parallel overlap.

    Returns the two distances (``MAXVAL`` for no contact), the two midpoints and the normal from capsule 1 to 2.
    """
    dist1 = qd.f32(1.0e10)
    pos1_out = qd.Vector.zero(qd.f32, 3)
    normal1 = qd.Vector.zero(qd.f32, 3)
    cross = func_cross(axis1_unit, axis2_unit)
    sin_sq = func_dot(cross, cross)
    vec1, vec2 = pos1, pos2
    delta = pos2 - pos1
    if half1 == 0.0 or half2 == 0.0:
        # Use Genesis' segment query for a capsule reduced to a sphere.
        a = axis1_unit * half1
        b = axis2_unit * half2
        p, q = func_closest_points_on_segments(pos1 - a, pos1 + a, pos2 - b, pos2 + b, qd.f32(1.0e-6))
        vec1, vec2 = qd.cast(p, qd.f32), qd.cast(q, qd.f32)
    elif sin_sq > qd.f32(1.0e-12):
        # A shallow crossing can have separated endpoints. The squared cross product
        # avoids cancellation in the Gram determinant. Clamp in distances along unit axes.
        s = qd.math.clamp(func_det3(cross, delta, axis2_unit) / sin_sq, -half1, half1)
        t = qd.math.clamp(func_dot(axis1_unit * s - delta, axis2_unit), -half2, half2)
        s = qd.math.clamp(func_dot(delta + axis2_unit * t, axis1_unit), -half1, half1)
        vec1 = pos1 + axis1_unit * s
        vec2 = pos2 + axis2_unit * t
    else:
        # NeDO keeps both ends of a parallel overlap, in descending axis-1 order.
        center = func_dot(delta, axis1_unit)
        hi = qd.math.clamp(center + half2, -half1, half1)
        lo = qd.math.clamp(center - half2, -half1, half1)
        vec1 = pos1 + axis1_unit * hi
        t = qd.math.clamp(func_dot(axis1_unit * hi - delta, axis2_unit), -half2, half2)
        vec2 = pos2 + axis2_unit * t
        low_point = pos1 + axis1_unit * lo
        if hi - lo > qd.f32(1.0e-6) * half1 and func_dot(vec1 - low_point, vec1 - low_point) > 0.0:
            t = qd.math.clamp(func_dot(axis1_unit * lo - delta, axis2_unit), -half2, half2)
            dist1, pos1_out, normal1 = func_collide_sphere_sphere(low_point, radius1, pos2 + axis2_unit * t, radius2)
    dist0, pos0, normal0 = func_collide_sphere_sphere(vec1, radius1, vec2, radius2)
    return dist0, dist1, pos0, pos1_out, normal0, normal1


@qd.func
def func_collide_sphere_box(sphere_pos, sphere_radius, box_pos, c0, c1, c2, box_size):
    """``collide_sphere_box`` for the box rotation of columns ``c0``, ``c1``, ``c2``: distance, midpoint and normal
    from the sphere to the box.
    """
    center = func_mat_t_vec(c0, c1, c2, sphere_pos - box_pos)
    clamped = qd.Vector(
        [
            qd.max(-box_size[0], qd.min(box_size[0], center[0])),
            qd.max(-box_size[1], qd.min(box_size[1], center[1])),
            qd.max(-box_size[2], qd.min(box_size[2], center[2])),
        ],
        dt=qd.f32,
    )
    # normalize_with_norm
    to_clamped = clamped - center
    dist = func_length(to_clamped)
    clamped_dir = to_clamped
    if dist != qd.f32(0.0):
        clamped_dir = to_clamped / dist
    pos = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    local_normal = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    contact_distance = qd.f32(0.0)
    if dist <= qd.f32(1.0e-6):
        # The sphere's centre is inside the box: push it out through the nearest face
        closest = qd.f32(2.0) * (box_size[0] + box_size[1] + box_size[2])
        k = 0
        for i in qd.static(range(6)):
            face_dist = qd.abs(qd.f32(qd.static(1.0 if i % 2 else -1.0)) * box_size[i // 2] - center[i // 2])
            if closest > face_dist:
                closest = face_dist
                k = i
        for i in qd.static(range(6)):
            if k == i:
                local_normal[i // 2] = qd.f32(qd.static(-1.0 if i % 2 else 1.0))
        pos = center + local_normal * (sphere_radius - closest) / qd.f32(2.0)
        contact_distance = -closest - sphere_radius
    else:
        deepest = center + clamped_dir * sphere_radius
        pos = qd.f32(0.5) * (clamped + deepest)
        local_normal = clamped_dir
        contact_distance = dist - sphere_radius
    contact_normal = func_mat_vec(c0, c1, c2, local_normal)
    contact_position = box_pos + func_mat_vec(c0, c1, c2, pos)
    return contact_distance, contact_position, contact_normal


@qd.func
def func_keep_deepest(d0, d1, d2, d3, p0, p1, p2, p3, idx, cdist, cpos):
    """Write ``(cdist, cpos)`` into kept contact ``idx`` of four: the dynamic index of ``collide_plane_box``."""
    if idx == 0:
        d0 = cdist
        p0 = cpos
    elif idx == 1:
        d1 = cdist
        p1 = cpos
    elif idx == 2:
        d2 = cdist
        p2 = cpos
    else:
        d3 = cdist
        p3 = cpos
    return d0, d1, d2, d3, p0, p1, p2, p3


@qd.func
def func_pick4(d0, d1, d2, d3, idx):
    out = d3
    if idx == 0:
        out = d0
    elif idx == 1:
        out = d1
    elif idx == 2:
        out = d2
    return out


@qd.func
def func_collide_plane_box(plane_normal, plane_pos, box_pos, c0, c1, c2, box_size, margin):
    """``collide_plane_box``: of the corners within ``margin`` of the plane, the four deepest, in Newton's order of
    replacement. Returns four distances (``MAXVAL`` for an empty one) and four midpoints.
    """
    center_dist = func_dot(box_pos - plane_pos, plane_normal)
    d0 = qd.f32(1.0e10)
    d1 = qd.f32(1.0e10)
    d2 = qd.f32(1.0e10)
    d3 = qd.f32(1.0e10)
    p0 = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    p1 = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    p2 = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    p3 = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    ncontact = 0
    worst_idx = 0
    for i in qd.static(range(8)):
        local = qd.Vector([box_size[0], box_size[1], box_size[2]], dt=qd.f32)
        if qd.static((i & 1) == 0):
            local[0] = -box_size[0]
        if qd.static((i & 2) == 0):
            local[1] = -box_size[1]
        if qd.static((i & 4) == 0):
            local[2] = -box_size[2]
        corner = func_mat_vec(c0, c1, c2, local)
        ldist = func_dot(plane_normal, corner)
        cdist = center_dist + ldist
        if cdist <= margin:
            cpos = corner + box_pos - qd.f32(0.5) * plane_normal * cdist
            if ncontact < 4:
                d0, d1, d2, d3, p0, p1, p2, p3 = func_keep_deepest(
                    d0, d1, d2, d3, p0, p1, p2, p3, ncontact, cdist, cpos
                )
                if ncontact == 0 or cdist > func_pick4(d0, d1, d2, d3, worst_idx):
                    worst_idx = ncontact
                ncontact += 1
            elif cdist < func_pick4(d0, d1, d2, d3, worst_idx):
                d0, d1, d2, d3, p0, p1, p2, p3 = func_keep_deepest(
                    d0, d1, d2, d3, p0, p1, p2, p3, worst_idx, cdist, cpos
                )
                worst_idx = 0
                if d1 > d0:
                    worst_idx = 1
                if d2 > func_pick4(d0, d1, d2, d3, worst_idx):
                    worst_idx = 2
                if d3 > func_pick4(d0, d1, d2, d3, worst_idx):
                    worst_idx = 3
    return d0, d1, d2, d3, p0, p1, p2, p3


# ----------------------------------------------------------------------------------------------------------------
# Gap test and writer
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_skeleton_points(center, distance, n, radius_a, radius_b):
    """The points on the two skeletons of a contact of midpoint ``center``, distance ``distance`` and unit normal
    ``n``: ``center -/+ n (distance / 2 + r_eff)``.
    """
    point_a = center - n * (qd.f32(0.5) * distance + radius_a)
    point_b = center + n * (qd.f32(0.5) * distance + radius_b)
    return point_a, point_b


@qd.func
def func_passes_gap(center, distance, n, radius_a, radius_b, total_separation, gap_sum):
    """``_contact_passes_gap_check_precomputed``: the separation of the skeleton points along ``n`` minus the radii
    and margins is at most the summed gaps. Rejects a degenerate zero normal.
    """
    point_a, point_b = func_skeleton_points(center, distance, n, radius_a, radius_b)
    return func_dot(n, n) > qd.f32(0.0) and func_dot(point_b - point_a, n) - total_separation <= gap_sum


@qd.func
def func_write_record(
    contacts: NedoRigidContacts,
    slot,
    i_b,
    center,
    distance,
    normal,
    radius_a,
    radius_b,
    margin_a,
    margin_b,
    X_bw_a,
    X_bw_b,
    has_body_a,
    has_body_b,
):
    """``_write_contact_at_index``: the record of a contact into ``slot``. ``X_bw_*`` are the body poses (``body_q``),
    ignored for a static shape (``has_body_* == 0``), whose frame is the world.
    """
    n = func_normalize(normal)
    point_a, point_b = func_skeleton_points(center, distance, n, radius_a, radius_b)
    offset_mag_a = radius_a + margin_a
    offset_mag_b = radius_b + margin_b
    offset_a = offset_mag_a * n
    offset_b = -offset_mag_b * n
    if has_body_a:
        point_a = func_tf_point_inv(X_bw_a, point_a)
        offset_a = func_quat_rotate_inv(func_tf_quat(X_bw_a), offset_a)
    if has_body_b:
        point_b = func_tf_point_inv(X_bw_b, point_b)
        offset_b = func_quat_rotate_inv(func_tf_quat(X_bw_b), offset_b)
    contacts.valid[slot, i_b] = 1
    contacts.point0[slot, i_b] = point_a
    contacts.point1[slot, i_b] = point_b
    contacts.offset0[slot, i_b] = offset_a
    contacts.offset1[slot, i_b] = offset_b
    contacts.normal[slot, i_b] = n
    contacts.margin0[slot, i_b] = offset_mag_a
    contacts.margin1[slot, i_b] = offset_mag_b


# ----------------------------------------------------------------------------------------------------------------
# Detection
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_shape_world(
    sizes: qd.template(),
    body_q: qd.Tensor,
    shape_body: qd.Tensor,
    shape_transform: qd.Tensor,
    shape_collider: qd.Tensor,
    shape_collider_offset: qd.Tensor,
    collider_pos: qd.Tensor,
    collider_quat: qd.Tensor,
    s,
    i_b,
):
    """Newton's world transform of shape ``s``: ``body_q[body] * X_bs``; for a static shape that is a collider, the
    collider's pose in environment ``i_b`` (wxyz) times the shape's offset in it; for any other static shape ``X_bs``,
    its world pose. Also returns the body pose (identity for a static shape) and whether the shape has a body.
    """
    body = shape_body[s]
    X_bs = shape_transform[s]
    X_ws = X_bs
    X_wb = func_identity_tf()
    has_body = 0
    if body >= 0:
        X_wb = body_q[body, i_b]
        X_ws = func_tf_multiply(X_wb, X_bs)
        has_body = 1
    elif qd.static(sizes.has_colliders):
        collider = shape_collider[s]
        if collider >= 0:
            p = collider_pos[collider, i_b]
            q = collider_quat[collider, i_b]
            X_geom = func_tf_pose(p, q)
            X_ws = func_tf_multiply(X_geom, shape_collider_offset[s])
    return X_ws, X_wb, has_body


@qd.func
def func_detect_analytic_pair(
    sizes: qd.template(),
    table: NedoRigidPairTable,
    contacts: NedoRigidContacts,
    body_q: qd.Tensor,
    shape_body: qd.Tensor,
    shape_transform: qd.Tensor,
    shape_scale: qd.Tensor,
    shape_margin: qd.Tensor,
    shape_gap: qd.Tensor,
    shape_collider: qd.Tensor,
    shape_collider_offset: qd.Tensor,
    collider_pos: qd.Tensor,
    collider_quat: qd.Tensor,
    i_pair,
    i_b,
):
    """Every slot of analytic pair ``i_pair`` in environment ``i_b``: Newton's collide function of the pair's kind,
    the gap test of each candidate and the record of each candidate that passes.
    """
    kind = table.pair_kind[i_pair]
    s_a = table.shape_a[i_pair]
    s_b = table.shape_b[i_pair]
    start = table.slot_start[i_pair]
    X_a, X_wb_a, has_body_a = func_shape_world(
        sizes,
        body_q,
        shape_body,
        shape_transform,
        shape_collider,
        shape_collider_offset,
        collider_pos,
        collider_quat,
        s_a,
        i_b,
    )
    X_b, X_wb_b, has_body_b = func_shape_world(
        sizes,
        body_q,
        shape_body,
        shape_transform,
        shape_collider,
        shape_collider_offset,
        collider_pos,
        collider_quat,
        s_b,
        i_b,
    )
    pos_a = func_tf_pos(X_a)
    pos_b = func_tf_pos(X_b)
    quat_a = func_tf_quat(X_a)
    quat_b = func_tf_quat(X_b)
    scale_a = shape_scale[s_a]
    scale_b = shape_scale[s_b]
    margin_a = shape_margin[s_a]
    margin_b = shape_margin[s_b]
    gap_sum = shape_gap[s_a] + shape_gap[s_b]
    z_axis = qd.Vector([0.0, 0.0, 1.0], dt=qd.f32)

    # Effective radii: the sphere or capsule radius, 0 for a plane or a box
    radius_a = qd.f32(0.0)
    radius_b = qd.f32(0.0)
    if kind == sizes.capsule_capsule or kind == sizes.sphere_box:
        radius_a = scale_a[0]
    if kind == sizes.plane_sphere or kind == sizes.plane_capsule or kind == sizes.capsule_capsule:
        radius_b = scale_b[0]

    dist0 = qd.f32(1.0e10)
    dist1 = qd.f32(1.0e10)
    dist2 = qd.f32(1.0e10)
    dist3 = qd.f32(1.0e10)
    cpos0 = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    cpos1 = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    cpos2 = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    cpos3 = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    normal = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    normal1 = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    if kind == sizes.plane_sphere:
        plane_normal = func_quat_rotate(quat_a, z_axis)
        dist0, cpos0 = func_collide_plane_sphere(plane_normal, pos_a, pos_b, scale_b[0])
        normal = plane_normal
    elif kind == sizes.plane_box:
        plane_normal = func_quat_rotate(quat_a, z_axis)
        c0, c1, c2 = func_rot_columns(quat_b)
        dist0, dist1, dist2, dist3, cpos0, cpos1, cpos2, cpos3 = func_collide_plane_box(
            plane_normal, pos_a, pos_b, c0, c1, c2, scale_b, gap_sum + margin_a + margin_b
        )
        normal = plane_normal
    elif kind == sizes.plane_capsule:
        plane_normal = func_quat_rotate(quat_a, z_axis)
        capsule_axis = func_quat_rotate(quat_b, z_axis)
        segment = capsule_axis * scale_b[1]
        end0, end1 = pos_b + segment, pos_b - segment
        dist0, cpos0 = func_collide_plane_sphere(plane_normal, pos_a, end0, scale_b[0])
        # A zero-length segment, or one lost to float32 rounding in world space, is a single sphere.
        if func_dot(end0 - end1, end0 - end1) > 0.0:
            dist1, cpos1 = func_collide_plane_sphere(plane_normal, pos_a, end1, scale_b[0])
        normal = plane_normal
    elif kind == sizes.capsule_capsule:
        axis_a = func_quat_rotate(quat_a, z_axis)
        axis_b = func_quat_rotate(quat_b, z_axis)
        dist0, dist1, cpos0, cpos1, normal, normal1 = func_collide_capsule_capsule(
            pos_a, axis_a, scale_a[0], scale_a[1], pos_b, axis_b, scale_b[0], scale_b[1]
        )
    elif kind == sizes.sphere_box:
        c0, c1, c2 = func_rot_columns(quat_b)
        dist0, cpos0, normal = func_collide_sphere_box(pos_a, scale_a[0], pos_b, c0, c1, c2, scale_b)

    total_separation = radius_a + radius_b + margin_a + margin_b
    n_unit = func_normalize(normal)
    n1_unit = func_normalize(normal1)
    n_slots = table.slot_start[i_pair + 1] - start
    for k in qd.static(range(4)):
        if k < n_slots:
            distance = dist0
            center = cpos0
            slot_normal = normal
            slot_n_unit = n_unit
            if qd.static(k == 1):
                distance = dist1
                center = cpos1
                if kind == sizes.capsule_capsule:
                    slot_normal = normal1
                    slot_n_unit = n1_unit
            elif qd.static(k == 2):
                distance = dist2
                center = cpos2
            elif qd.static(k == 3):
                distance = dist3
                center = cpos3
            contacts.valid[start + k, i_b] = 0
            # Nested: a kernel `and` evaluates both sides, and an empty candidate has no point to test
            if distance < qd.f32(1.0e10):  # noqa: SIM102
                if func_passes_gap(center, distance, slot_n_unit, radius_a, radius_b, total_separation, gap_sum):
                    func_write_record(
                        contacts,
                        start + k,
                        i_b,
                        center,
                        distance,
                        slot_normal,
                        radius_a,
                        radius_b,
                        margin_a,
                        margin_b,
                        X_wb_a,
                        X_wb_b,
                        has_body_a,
                        has_body_b,
                    )


@qd.func
def func_detect_box_box_pair(
    sizes: qd.template(),
    table: NedoRigidPairTable,
    contacts: NedoRigidContacts,
    body_q: qd.Tensor,
    shape_body: qd.Tensor,
    shape_transform: qd.Tensor,
    shape_scale: qd.Tensor,
    shape_margin: qd.Tensor,
    shape_gap: qd.Tensor,
    shape_collider: qd.Tensor,
    shape_collider_offset: qd.Tensor,
    collider_pos: qd.Tensor,
    collider_quat: qd.Tensor,
    i_pair,
    i_b,
):
    """The five slots of box-box pair ``i_pair`` in environment ``i_b``: Newton's MPR/GJK query and contact manifold
    (:func:`func_box_box_contacts`), then the gap test and the record of each candidate.
    """
    s_a = table.shape_a[i_pair]
    s_b = table.shape_b[i_pair]
    start = table.slot_start[i_pair]
    X_a, X_wb_a, has_body_a = func_shape_world(
        sizes,
        body_q,
        shape_body,
        shape_transform,
        shape_collider,
        shape_collider_offset,
        collider_pos,
        collider_quat,
        s_a,
        i_b,
    )
    X_b, X_wb_b, has_body_b = func_shape_world(
        sizes,
        body_q,
        shape_body,
        shape_transform,
        shape_collider,
        shape_collider_offset,
        collider_pos,
        collider_quat,
        s_b,
        i_b,
    )
    margin_a = shape_margin[s_a]
    margin_b = shape_margin[s_b]
    gap_sum = shape_gap[s_a] + shape_gap[s_b]
    normal, centers, distances, present = func_box_box_contacts(
        shape_scale[s_a],
        shape_scale[s_b],
        func_tf_pos(X_a),
        func_tf_quat(X_a),
        func_tf_pos(X_b),
        func_tf_quat(X_b),
        margin_a,
        margin_b,
        gap_sum,
    )
    radius = qd.f32(0.0)
    total_separation = radius + radius + margin_a + margin_b
    n_unit = func_normalize(normal)
    for k in qd.static(range(5)):
        contacts.valid[start + k, i_b] = 0
        center = func_row3(centers, k)
        # Nested: a kernel `and` evaluates both sides, and an absent candidate has no point to test
        if present[k] != 0:  # noqa: SIM102
            if func_passes_gap(center, distances[k], n_unit, radius, radius, total_separation, gap_sum):
                func_write_record(
                    contacts,
                    start + k,
                    i_b,
                    center,
                    distances[k],
                    normal,
                    radius,
                    radius,
                    margin_a,
                    margin_b,
                    X_wb_a,
                    X_wb_b,
                    has_body_a,
                    has_body_b,
                )


@qd.func
def func_number_records(sizes: qd.template(), contacts: NedoRigidContacts):
    """The prefix sum of each environment over its slots: `row`, `slot_of_row` and `count`."""
    for i_b in range(sizes.envs):
        count = 0
        for slot in range(sizes.slots):
            row = -1
            if contacts.valid[slot, i_b] != 0:
                row = count
                contacts.slot_of_row[count, i_b] = slot
                count += 1
            contacts.row[slot, i_b] = row
        contacts.count[i_b] = count


@qd.kernel(fastcache=True)
def kernel_nedo_detect_rigid_pairs(
    sizes: qd.template(),
    table: NedoRigidPairTable,
    contacts: NedoRigidContacts,
    body_q: qd.Tensor,
    shape_body: qd.Tensor,
    shape_transform: qd.Tensor,
    shape_scale: qd.Tensor,
    shape_margin: qd.Tensor,
    shape_gap: qd.Tensor,
    shape_collider: qd.Tensor,
    shape_collider_offset: qd.Tensor,
    collider_pos: qd.Tensor,
    collider_quat: qd.Tensor,
):
    """The records of every pair and environment, then their numbering."""
    for i_pair, i_b in qd.ndrange(sizes.pairs, sizes.envs):
        if table.pair_kind[i_pair] != sizes.box_box:
            func_detect_analytic_pair(
                sizes,
                table,
                contacts,
                body_q,
                shape_body,
                shape_transform,
                shape_scale,
                shape_margin,
                shape_gap,
                shape_collider,
                shape_collider_offset,
                collider_pos,
                collider_quat,
                i_pair,
                i_b,
            )
        elif qd.static(sizes.has_box_box):
            func_detect_box_box_pair(
                sizes,
                table,
                contacts,
                body_q,
                shape_body,
                shape_transform,
                shape_scale,
                shape_margin,
                shape_gap,
                shape_collider,
                shape_collider_offset,
                collider_pos,
                collider_quat,
                i_pair,
                i_b,
            )
    func_number_records(sizes, contacts)


# ----------------------------------------------------------------------------------------------------------------
# Force and export
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_record_wrench(
    contacts: NedoRigidContacts,
    table: NedoRigidPairTable,
    slot,
    i_b,
    dt: qd.template(),
    eps_u,
    body_q: qd.Tensor,
    body_q_prev: qd.Tensor,
    body_com: qd.Tensor,
    shape_body: qd.Tensor,
    shape_ke: qd.Tensor,
    shape_kd: qd.Tensor,
    shape_mu: qd.Tensor,
):
    """``body_body_contact`` (``PR/K:875-1000``) of the record in ``slot``: the force and the torque on the body of
    shape ``a``, then on the body of shape ``b``, world frame, each torque about its body's centre of mass (the world
    origin for a static shape). Zero for an empty slot, a record whose shapes share a body, or no penetration.
    """
    zero = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
    force_a = zero
    torque_a = zero
    force_b = zero
    torque_b = zero
    pair = table.slot_pair[slot]
    s0 = table.shape_a[pair]
    s1 = table.shape_b[pair]
    b0 = shape_body[s0]
    b1 = shape_body[s1]
    if contacts.valid[slot, i_b] != 0 and b0 != b1:
        n = contacts.normal[slot, i_b]
        point0 = contacts.point0[slot, i_b]
        point1 = contacts.point1[slot, i_b]
        X_a = func_identity_tf()
        X_a_prev = func_identity_tf()
        com_a = zero
        if b0 >= 0:
            X_a = body_q[b0, i_b]
            X_a_prev = body_q_prev[b0, i_b]
            com_a = body_com[b0]
        X_b = func_identity_tf()
        X_b_prev = func_identity_tf()
        com_b = zero
        if b1 >= 0:
            X_b = body_q[b1, i_b]
            X_b_prev = body_q_prev[b1, i_b]
            com_b = body_com[b1]
        x_s_a = func_tf_point(X_a, point0)
        x_s_b = func_tf_point(X_b, point1)
        # contact_surface_separation, negated
        penetration = -(func_dot(n, x_s_b - x_s_a) - (contacts.margin0[slot, i_b] + contacts.margin1[slot, i_b]))
        if penetration > qd.f32(0.0):
            ke = qd.f32(0.5) * (shape_ke[s0] + shape_ke[s1])
            kd = qd.f32(0.5) * (shape_kd[s0] + shape_kd[s1])
            mu = qd.sqrt(shape_mu[s0] * shape_mu[s1])
            load = ke * penetration
            x_s_a_prev = func_tf_point(X_a_prev, point0)
            x_s_b_prev = func_tf_point(X_b_prev, point1)
            anchor0 = point0 + contacts.offset0[slot, i_b]
            anchor1 = point1 + contacts.offset1[slot, i_b]
            x_c_a = func_tf_point(X_a, anchor0)
            x_c_b = func_tf_point(X_b, anchor1)
            x_c_a_prev = func_tf_point(X_a_prev, anchor0)
            x_c_b_prev = func_tf_point(X_b_prev, anchor1)
            f_n = load * n
            approach = func_dot(n, x_s_b - x_s_b_prev - x_s_a + x_s_a_prev) / dt
            if kd > qd.f32(0.0) and approach < qd.f32(0.0):
                f_n = f_n - kd * approach * n
            slip = x_c_b - x_c_b_prev - x_c_a + x_c_a_prev
            slip = slip - n * func_dot(n, slip)
            f_t = zero
            if mu > qd.f32(0.0):
                f_t = func_projected_isotropic_friction(mu, load, n, slip, eps_u)
            x_com_a = func_tf_point(X_a, com_a)
            x_com_b = func_tf_point(X_b, com_b)
            torque_a = func_cross(x_s_a - x_com_a, -f_n) + func_cross(x_c_a - x_com_a, -f_t)
            torque_b = func_cross(x_s_b - x_com_b, f_n) + func_cross(x_c_b - x_com_b, f_t)
            force_a = -(f_n + f_t)
            force_b = f_n + f_t
    return force_a, torque_a, force_b, torque_b


@qd.func
def func_nedo_rigid_pair_forces(
    sizes: qd.template(),
    table: NedoRigidPairTable,
    contacts: NedoRigidContacts,
    dt: qd.template(),
    friction_epsilon: qd.template(),
    body_q: qd.Tensor,
    body_q_prev: qd.Tensor,
    body_com: qd.Tensor,
    shape_body: qd.Tensor,
    shape_ke: qd.Tensor,
    shape_kd: qd.Tensor,
    shape_mu: qd.Tensor,
    out_force: qd.Tensor,
    out_torque: qd.Tensor,
):
    """Two loops: the wrenches of every slot, then each body's sum of its slots in slot order, written into
    ``out_force`` / ``out_torque`` (BODIES, B).
    """
    for slot, i_b in qd.ndrange(sizes.slots, sizes.envs):
        eps_u = friction_epsilon * dt
        force_a, torque_a, force_b, torque_b = func_record_wrench(
            contacts,
            table,
            slot,
            i_b,
            dt,
            eps_u,
            body_q,
            body_q_prev,
            body_com,
            shape_body,
            shape_ke,
            shape_kd,
            shape_mu,
        )
        contacts.force0[slot, i_b] = force_a
        contacts.torque0[slot, i_b] = torque_a
        contacts.force1[slot, i_b] = force_b
        contacts.torque1[slot, i_b] = torque_b
    for i_body, i_b in qd.ndrange(sizes.bodies, sizes.envs):
        force = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
        torque = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
        for i_e in range(table.body_entry_start[i_body], table.body_entry_start[i_body + 1]):
            entry = table.body_entry[i_e]
            slot = entry // 2
            if entry % 2 == 0:
                force = force + contacts.force0[slot, i_b]
                torque = torque + contacts.torque0[slot, i_b]
            else:
                force = force + contacts.force1[slot, i_b]
                torque = torque + contacts.torque1[slot, i_b]
        out_force[i_body, i_b] = force
        out_torque[i_body, i_b] = torque


def _rigid_pair_forces(
    sizes: qd.template(),
    table: NedoRigidPairTable,
    contacts: NedoRigidContacts,
    dt: qd.f32,
    friction_epsilon: qd.f32,
    body_q: qd.Tensor,
    body_q_prev: qd.Tensor,
    body_com: qd.Tensor,
    shape_body: qd.Tensor,
    shape_ke: qd.Tensor,
    shape_kd: qd.Tensor,
    shape_mu: qd.Tensor,
    out_force: qd.Tensor,
    out_torque: qd.Tensor,
):
    """One launch of :func:`func_nedo_rigid_pair_forces`."""
    func_nedo_rigid_pair_forces(
        sizes,
        table,
        contacts,
        dt,
        friction_epsilon,
        body_q,
        body_q_prev,
        body_com,
        shape_body,
        shape_ke,
        shape_kd,
        shape_mu,
        out_force,
        out_torque,
    )


kernel_nedo_rigid_pair_forces = qd.kernel(fastcache=True)(_rigid_pair_forces)
kernel_nedo_rigid_pair_forces_graph = qd.kernel(graph=True)(_rigid_pair_forces)


@qd.kernel(fastcache=True)
def kernel_nedo_export_rigid_pairs(
    sizes: qd.template(),
    table: NedoRigidPairTable,
    contacts: NedoRigidContacts,
    dt: qd.f32,
    friction_epsilon: qd.f32,
    body_q: qd.Tensor,
    body_q_prev: qd.Tensor,
    body_com: qd.Tensor,
    shape_body: qd.Tensor,
    shape_ke: qd.Tensor,
    shape_kd: qd.Tensor,
    shape_mu: qd.Tensor,
    out: qd.Tensor,
):
    """``export_body_body_contact_force``: row ``r`` of ``out`` (rows, B) 6-vectors gets the wrench on body ``a`` of
    record ``r``, zero past the environment's count.
    """
    for row, i_b in qd.ndrange(sizes.slots, sizes.envs):
        eps_u = friction_epsilon * dt
        wrench = qd.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dt=qd.f32)
        if row < contacts.count[i_b]:
            slot = contacts.slot_of_row[row, i_b]
            force_a, torque_a, _force_b, _torque_b = func_record_wrench(
                contacts,
                table,
                slot,
                i_b,
                dt,
                eps_u,
                body_q,
                body_q_prev,
                body_com,
                shape_body,
                shape_ke,
                shape_kd,
                shape_mu,
            )
            wrench = qd.Vector([force_a[0], force_a[1], force_a[2], torque_a[0], torque_a[1], torque_a[2]], dt=qd.f32)
        out[row, i_b] = wrench


# ----------------------------------------------------------------------------------------------------------------
# Host side
# ----------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RigidShapeArrays:
    """The shape and body arrays the body-body contact kernels read, in Newton's terms.

    `shape_body` (S,) i32; `shape_transform` (S,) 7-vectors f32, the shape in its body's frame (the world pose of a
    static shape); `shape_scale` (S,) vec3 (half extents of a box, ``[radius, half_length, 0]`` of a capsule,
    ``[radius, 0, 0]`` of a sphere); `shape_margin`, `shape_gap`, `shape_ke`, `shape_kd`, `shape_mu` (S,) f32;
    `body_com` (BODIES,) vec3, the centre of mass in the body's frame.

    A static shape that is one of the RigidSolver geoms the NeDO particles collide with (a stage 1 collider) follows
    that collider's pose in each environment, so that geoms moved or randomized per environment after the build
    carry their contacts along: `shape_collider` (S,) i32 is its collider index (-1 for every other shape) and
    `shape_collider_offset` (S,) 7-vectors the shape's pose in the collider's geom frame (the identity, but for a
    plane whose normal is not the geom's +z; :func:`collider_shape_offsets` computes it). Both are None for a model
    without such shapes.
    """

    shape_body: qd.Tensor
    shape_transform: qd.Tensor
    shape_scale: qd.Tensor
    shape_margin: qd.Tensor
    shape_gap: qd.Tensor
    shape_ke: qd.Tensor
    shape_kd: qd.Tensor
    shape_mu: qd.Tensor
    body_com: qd.Tensor
    shape_collider: qd.Tensor | None = None
    shape_collider_offset: qd.Tensor | None = None


def collider_shape_offsets(
    shape_collider: np.ndarray, shape_transform: np.ndarray, collider_pos: np.ndarray, collider_quat: np.ndarray
) -> np.ndarray:
    """`RigidShapeArrays.shape_collider_offset`: the pose of each collider shape in its collider's geom frame,
    ``inverse(X_geom) * X_shape`` at the build poses, and the identity for every other shape.

    Args:
        shape_collider: (S,) collider index of each shape, -1 for shapes that are not colliders.
        shape_transform: (S, 7) wxyz poses; a static shape's is its world pose at the build.
        collider_pos: (C, 3) collider geom positions at the build, in the environment `shape_transform` was taken from.
        collider_quat: (C, 4) collider geom quaternions at the build (wxyz).

    An offset within 1e-6 of the identity is snapped to it exactly, so that a box or sphere collider's world pose is
    the collider pose itself, bit for bit, as a static `shape_transform` would be.
    """
    shape_collider = np.asarray(shape_collider)
    identity = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    offsets = np.tile(identity.astype(np.float32), (len(shape_collider), 1))
    for s, c in enumerate(shape_collider):
        if c < 0:
            continue
        p_geom = np.asarray(collider_pos[c], dtype=np.float64)
        q_geom = np.asarray(collider_quat[c], dtype=np.float64)
        q_geom = q_geom / np.linalg.norm(q_geom)
        p_shape = np.asarray(shape_transform[s][:3], dtype=np.float64)
        q_shape = np.asarray(shape_transform[s][3:], dtype=np.float64)
        off_p, off_q = inv_transform_pos_quat_by_trans_quat(p_shape, q_shape, p_geom, q_geom)
        if off_q[0] < 0:
            off_q = -off_q
        offset = np.concatenate([off_p, off_q])
        offsets[s] = identity if np.abs(offset - identity).max() < 1e-6 else offset
    return offsets


def _placeholder(dtype, shape) -> qd.Tensor:
    return qd.tensor(dtype, shape=shape, backend=qd.Backend.NDARRAY if gs.use_ndarray else qd.Backend.FIELD)


class NedoRigidPairs:
    """The body-body contacts of a model over ``n_envs`` environments: the pair table, the records and the launches.

    Args:
        table: The model's pairs (:func:`rigid_pair_table`).
        body_count: Number of bodies.
        n_envs: Number of environments (at least 1).
        colliders: Whether some static shapes follow stage 1 collider poses (``RigidShapeArrays.shape_collider``);
            :meth:`detect` then takes those poses.

    Use, from a stepper::

        pairs = NedoRigidPairs(rigid_pair_table(shape_type, shape_body, contact_pairs, B), B, n_envs)
        pairs.detect(body_q, shapes)                           # once per step, at the step-start poses
        pairs.detect(body_q, shapes, colliders.pos_prev, colliders.quat_prev)   # the same, with colliders
        pairs.evaluate(body_q, body_q_prev, shapes, dt, eps, out_force, out_torque)   # each force pass
        pairs.export(body_q, body_q_prev, shapes, dt, eps, contact_f)                 # contact force observable
    """

    def __init__(self, table: RigidPairTable, body_count: int, n_envs: int, colliders: bool = False) -> None:
        if n_envs < 1:
            raise ValueError(f"NedoRigidPairs needs n_envs >= 1, got {n_envs}.")
        self.table = table
        self.sizes = RigidPairSizes(
            pairs=table.pair_count,
            slots=table.slot_count,
            bodies=body_count,
            envs=n_envs,
            has_box_box=bool((table.kind == PAIR_BOX_BOX).any()),
            has_colliders=colliders,
        )
        self.device_table = NedoRigidPairTable(
            sizes={
                "rigid_pairs": table.pair_count,
                "rigid_slots": table.slot_count,
                "bodies": body_count,
                "rigid_body_entries": len(table.body_entry),
            }
        )
        self.contacts = NedoRigidContacts(sizes={"rigid_slots": table.slot_count, "envs": n_envs}, env_first=False)
        put = self._put
        put(self.device_table.shape_a, table.shape_a)
        put(self.device_table.shape_b, table.shape_b)
        put(self.device_table.pair_kind, table.kind)
        put(self.device_table.slot_start, table.slot_start)
        put(self.device_table.slot_pair, table.slot_pair)
        put(self.device_table.body_entry_start, table.body_entry_start)
        put(self.device_table.body_entry, table.body_entry)
        self.contacts.valid.fill(0)
        self.contacts.count.fill(0)
        # Stand-ins for the collider arrays of a model without collider shapes; no kernel reads them
        self._no_shape_collider = _placeholder(qd.i32, (1,))
        self._no_offset = _placeholder(qd.types.vector(7, qd.f32), (1,))
        self._no_pos = _placeholder(qd.types.vector(3, qd.f32), (1, 1))
        self._no_quat = _placeholder(qd.types.vector(4, qd.f32), (1, 1))

    @staticmethod
    def _put(array, values: np.ndarray) -> None:
        # A size of 0 allocates one placeholder row, which no loop reads
        if len(values):
            array.from_numpy(np.ascontiguousarray(values))

    def detect(
        self,
        body_q: qd.Tensor,
        shapes: RigidShapeArrays,
        collider_pos: qd.Tensor | None = None,
        collider_quat: qd.Tensor | None = None,
    ) -> None:
        """Make the records of the step at the body poses ``body_q`` ((BODIES, B) 7-vectors, the step start) and, for
        a model built with ``colliders=True``, the collider poses at the step start (``NedoColliders.pos_prev`` /
        ``quat_prev``, (COLLIDERS, B), wxyz).
        """
        shape_collider, offset = shapes.shape_collider, shapes.shape_collider_offset
        if self.sizes.has_colliders:
            missing = [
                name
                for name, value in (
                    ("collider_pos", collider_pos),
                    ("collider_quat", collider_quat),
                    ("shapes.shape_collider", shape_collider),
                    ("shapes.shape_collider_offset", offset),
                )
                if value is None
            ]
            if missing:
                raise ValueError(
                    f"NedoRigidPairs was built with colliders=True, so detect() needs the collider poses and the "
                    f"shapes' collider arrays; missing: {', '.join(missing)}. Pass NedoColliders.pos_prev / quat_prev "
                    f"and set RigidShapeArrays.shape_collider / shape_collider_offset, or build with colliders=False "
                    f"if no static shape is a collider."
                )
        else:
            shape_collider, offset = self._no_shape_collider, self._no_offset
            collider_pos, collider_quat = self._no_pos, self._no_quat
        kernel_nedo_detect_rigid_pairs(
            self.sizes,
            self.device_table,
            self.contacts,
            body_q,
            shapes.shape_body,
            shapes.shape_transform,
            shapes.shape_scale,
            shapes.shape_margin,
            shapes.shape_gap,
            shape_collider,
            offset,
            collider_pos,
            collider_quat,
        )

    def evaluate(
        self,
        body_q: qd.Tensor,
        body_q_prev: qd.Tensor,
        shapes: RigidShapeArrays,
        dt: float,
        friction_epsilon: float,
        out_force: qd.Tensor,
        out_torque: qd.Tensor,
    ) -> None:
        """Write each body's contact force and torque at the iterate ``body_q`` into every row of ``out_force`` /
        ``out_torque`` ((BODIES, B) vec3), ``body_q_prev`` being the poses the damping and the friction start from.
        """
        kernel_nedo_rigid_pair_forces(
            *self.force_args(body_q, body_q_prev, shapes, dt, friction_epsilon, out_force, out_torque)
        )

    def force_args(self, body_q, body_q_prev, shapes, dt, friction_epsilon, out_force, out_torque):
        """Fixed arguments shared by the eager force pass and the stepper's bound CUDA graph."""
        return (
            self.sizes,
            self.device_table,
            self.contacts,
            float(np.float32(dt)),
            float(np.float32(friction_epsilon)),
            body_q,
            body_q_prev,
            shapes.body_com,
            shapes.shape_body,
            shapes.shape_ke,
            shapes.shape_kd,
            shapes.shape_mu,
            out_force,
            out_torque,
        )

    def export(
        self,
        body_q: qd.Tensor,
        body_q_prev: qd.Tensor,
        shapes: RigidShapeArrays,
        dt: float,
        friction_epsilon: float,
        out: qd.Tensor,
    ) -> None:
        """Write the wrench of every record into rows ``0 .. slots - 1`` of ``out`` ((rows, B) 6-vectors, force then
        torque), zero past each environment's record count.
        """
        kernel_nedo_export_rigid_pairs(
            self.sizes,
            self.device_table,
            self.contacts,
            float(np.float32(dt)),
            float(np.float32(friction_epsilon)),
            body_q,
            body_q_prev,
            shapes.body_com,
            shapes.shape_body,
            shapes.shape_ke,
            shapes.shape_kd,
            shapes.shape_mu,
            out,
        )
