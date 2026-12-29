"""Body-particle contact: the NeDO particles against Genesis' rigid geoms (one way).

What ``SolverNeDO`` of newton-neural PR 8 does with the soft contacts of Newton's collision pipeline (spec 2.8), with
the records made here instead of by the pipeline. The geoms of Genesis' RigidSolver are the colliders below.

Colliders (RigidSolver geoms), one way:

Detection (:meth:`NedoBodyContacts.detect`, Newton's ``create_soft_contacts``, ``NW/gk:1184-1380``). Once per NeDO
step, at the step-start particle positions and the collider poses at the start of the step (``NedoColliders.pos_prev``
/ ``quat_prev``; Newton detects at ``state_in``), every active particle is tested against every collider. The distance
``d`` and the outward normal ``n`` come in the geom's frame from Newton's analytic SDFs and their gradients for a plane,
a sphere, a box, a capsule and a cylinder (``sdf_*`` of ``NW/gk``), and from the exact closest point on the collision
mesh for a MESH geom (Genesis' ``RigidGeom.init_verts`` / ``init_faces``, the sign by ray parity, as Newton signs a
watertight mesh). A record is kept when ``d < soft_contact_gap + margin + radius`` (``NW/gk:1354``). It holds the
closest surface point ``x_local - n d`` in the frame of the geom and the world normal, both fixed for the step.

Records live in fixed slots per particle: thread ``(p, b)`` tests the colliders in order and fills the slots of
particle ``p`` in that order, so the records come out sorted by (particle, collider), the canonical order, with no
atomic. A particle within reach of more than ``NedoOptions.body_contact_slots`` colliders keeps the first ones and
flags ``NEDO_BODY_CONTACT_OVERFLOW``. Newton has at most one record per (particle, shape) pair as well.

Force (:meth:`NedoBodyContacts.evaluate`, ``body_particle_contact`` and ``accumulate_body_particle_contact_force``,
``PR/K:632-805``). For each record, at the iterate ``x`` and the step start ``x_prev``, with the collider pose ``X`` at
the end of the NeDO step and ``X_prev`` at its start (``body_q`` and ``body_q_prev`` of an external rigid solver,
``PR/solver:871-883``): ``bx = X * body_pos``, ``d = n . (x - bx)``, band ``r = radius + margin``; past the band no
force. Otherwise the load ``N`` of the contact law (cubic or quadratic, spec 2.7) along ``n`` with the averaged
material (``ke``, ``kd`` arithmetic means, ``mu`` geometric mean of the model's ``soft_contact_*`` and the collider's,
``_average_contact_material``), damping ``-(kd / dt)(n . u) n`` on approach and regularized Coulomb friction
``-mu N c(|u_t|) u_t`` with ``eps = friction_epsilon * dt``, ``u = (x - x_prev) - (bx - X_prev * body_pos)`` the
displacement relative to the surface since the step start. The load and the friction are the funcs ``forces.py`` shares
with self-contact. A Genesis geom has no surface velocity, Newton's
``body_vel`` of a rigid mesh, so that term is 0.

Each particle sums its records in slot order and writes the total to the force pass's ``body_contact`` buffer
(:mod:`eden.engine.solvers.nedo.forces`), every row, so no float atomic is involved and a rerun, or environment ``b``
alone, gives the same bits. Each record also keeps the Genesis link of its geom, the world contact point ``bx`` and the
force on the particle. Nothing pushes a RigidSolver link back: its geoms are fixed or kinematic in a NeDO scene.
"""

import dataclasses

import genesis as gs
import numpy as np
import quadrants as qd
from genesis.utils.data import ENVS, Config, Data, DataKind, Size, field
from genesis.utils.geom import qd_inv_quat, qd_transform_by_quat_fast, qd_transform_by_trans_quat_fast
from genesis.utils.sdf import func_box_sdf_and_grad

from eden.engine.solvers.nedo.data import (
    PARTICLE_FLAG_ACTIVE,
    PARTICLES,
    NedoColliderMeshes,
    NedoColliders,
    NedoCollidersInfo,
    NedoParticlesInfo,
)
from eden.engine.solvers.nedo.forces import (
    CONTACT_PENALTY_CUBIC,
    CONTACT_PENALTY_QUADRATIC,
    func_contact_load,
    func_projected_isotropic_friction,
)
from eden.engine.solvers.nedo.options import NedoColliderContact

#: The contact slots of one particle.
BODY_CONTACT_SLOTS = Size("body_contact_slots")

#: The geom types a collider may have; ELLIPSOID and TERRAIN are refused at build.
COLLIDER_TYPES = (
    gs.GEOM_TYPE.PLANE,
    gs.GEOM_TYPE.SPHERE,
    gs.GEOM_TYPE.BOX,
    gs.GEOM_TYPE.CAPSULE,
    gs.GEOM_TYPE.CYLINDER,
    gs.GEOM_TYPE.MESH,
)

CONTACT_PENALTY_CODES = {"cubic": CONTACT_PENALTY_CUBIC, "quadratic": CONTACT_PENALTY_QUADRATIC}


# ----------------------------------------------------------------------------------------------------------------
# Colliders read from Genesis
# ----------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class NedoColliderShape:
    """One Genesis geom as a NeDO collider: its indices, its shape in Newton's terms and its contact parameters (see
    ``NedoCollidersInfo``). `verts` / `faces` hold the collision mesh of a MESH geom, None otherwise.
    """

    geom_idx: int
    link_idx: int
    entity_idx: int
    type: int
    params: tuple[float, float, float, float]
    bound: float
    contact: NedoColliderContact
    verts: np.ndarray | None = None
    faces: np.ndarray | None = None


def collider_shape(geom, entity, contact: NedoColliderContact) -> NedoColliderShape:
    """The collider of a Genesis geom, read before the rigid solver builds (``RigidGeom.type``, ``data``,
    ``init_verts``, ``init_faces``).
    """
    geom_type = gs.GEOM_TYPE(geom.type)
    data = np.asarray(geom.data, dtype=np.float64)
    verts = faces = None
    if geom_type == gs.GEOM_TYPE.PLANE:
        normal = data[:3] / np.linalg.norm(data[:3])
        params, bound = (*normal, 0.0), -1.0
    elif geom_type == gs.GEOM_TYPE.SPHERE:
        params, bound = (data[0], 0.0, 0.0, 0.0), data[0]
    elif geom_type == gs.GEOM_TYPE.BOX:
        # Genesis holds the full extents
        half = 0.5 * data[:3]
        params, bound = (*half, 0.0), float(np.linalg.norm(half))
    elif geom_type in (gs.GEOM_TYPE.CAPSULE, gs.GEOM_TYPE.CYLINDER):
        # Genesis holds the radius and the full height of the straight part, along z
        radius, half_height = data[0], 0.5 * data[1]
        bound = radius + half_height if geom_type == gs.GEOM_TYPE.CAPSULE else float(np.hypot(radius, half_height))
        params = (radius, half_height, 0.0, 0.0)
    elif geom_type == gs.GEOM_TYPE.MESH:
        verts = np.asarray(geom.init_verts, dtype=np.float32)
        faces = np.asarray(geom.init_faces, dtype=np.int32).reshape(-1, 3)
        params, bound = (0.0, 0.0, 0.0, 0.0), float(np.linalg.norm(verts.astype(np.float64), axis=1).max())
    else:
        gs.raise_exception(
            f"Geom {geom.idx} of rigid entity '{entity.name}' has type {geom_type.name}, which the NeDO particles cannot "
            f"collide with (they take {[t.name for t in COLLIDER_TYPES]}). Leave the entity out of "
            "`NedoOptions.colliders`, e.g. `colliders=(...)` naming the others."
        )
    return NedoColliderShape(
        geom_idx=geom.idx,
        link_idx=geom.link.idx,
        entity_idx=entity.idx,
        type=int(geom_type),
        params=tuple(float(v) for v in params),
        # Rounding to float32 must not make the bound smaller than the geom
        bound=float(np.nextafter(np.float32(bound), np.float32(np.inf))) if bound >= 0.0 else -1.0,
        contact=contact,
        verts=verts,
        faces=faces,
    )


# ----------------------------------------------------------------------------------------------------------------
# Structs and configs
# ----------------------------------------------------------------------------------------------------------------


class NedoBodyContactRecords(Data, kind=DataKind.SCRATCH, shape=(PARTICLES, BODY_CONTACT_SLOTS, ENVS)):
    """
    The body-particle contact records of one step, in fixed slots per particle and environment.

    Slots ``0 .. count[p, b] - 1`` of particle ``p`` hold its records in collider order. `collider` indexes the NeDO
    colliders and `link_idx` is the Genesis link of its geom. `body_pos` is the closest surface point in the frame of
    the geom and `normal` the world normal, both at detection. `point` (the world contact point ``bx``) and `force`
    (the force on the particle, the link taking minus it at `point`) are written by each force evaluation.
    """

    collider: qd.Tensor = field(qd.i32)
    link_idx: qd.Tensor = field(qd.i32)
    body_pos: qd.Tensor = field((qd.f32, 3))
    normal: qd.Tensor = field((qd.f32, 3))
    point: qd.Tensor = field((qd.f32, 3))
    force: qd.Tensor = field((qd.f32, 3))
    count: qd.Tensor = field(qd.i32, shape=(PARTICLES, ENVS))


class BodyContactConfig(Config):
    """Compile-time constants of the body-particle contact kernels: loop bounds, the contact law, the geom type codes
    and Newton's ``ACTIVE`` bit. Kernels read constants from here, never from module globals.
    """

    particles: int
    envs: int
    colliders: int
    slots: int
    has_mesh: bool
    contact_penalty: int
    active_flag: int = PARTICLE_FLAG_ACTIVE
    plane: int = int(gs.GEOM_TYPE.PLANE)
    sphere: int = int(gs.GEOM_TYPE.SPHERE)
    box: int = int(gs.GEOM_TYPE.BOX)
    capsule: int = int(gs.GEOM_TYPE.CAPSULE)
    cylinder: int = int(gs.GEOM_TYPE.CYLINDER)
    mesh: int = int(gs.GEOM_TYPE.MESH)


# ----------------------------------------------------------------------------------------------------------------
# Rigid transforms (wxyz quaternions), as Warp computes them
#
# Every float literal is wrapped in qd.f32: a bare literal takes Genesis' precision, and at precision 64 it would
# promote the arithmetic around it to float64.
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_length(v):
    """Warp's ``length``. ``Vector.norm`` is avoided: at Genesis precision 64 it computes in float64."""
    return qd.sqrt(v.norm_sqr())


# ----------------------------------------------------------------------------------------------------------------
# Signed distances and outward normals in the frame of the geom (Newton's sdf_* and sdf_*_grad, NW/gk:276-760)
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_sign(x):
    """Warp's ``sign``: -1 below 0, else 1."""
    s = qd.f32(1.0)
    if x < qd.f32(0.0):
        s = qd.f32(-1.0)
    return s


@qd.func
def func_sdf_sphere(p, radius):
    d = func_length(p) - radius
    n = qd.Vector([0.0, 0.0, 1.0], dt=qd.f32)
    p_len = func_length(p)
    if p_len > qd.f32(1.0e-8):
        n = p / p_len
    return d, n


@qd.func
def func_sdf_box(p, hx, hy, hz):
    d, n = func_box_sdf_and_grad(p, qd.Vector([hx, hy, hz], dt=qd.f32), qd.f32(0.0), True)
    return qd.cast(d, qd.f32), qd.cast(n, qd.f32)


@qd.func
def func_sdf_capsule(p, radius, half_height):
    """Newton's ``sdf_capsule`` and ``sdf_capsule_grad`` about the z axis."""
    v = qd.Vector([p[0], p[1], 0.0], dt=qd.f32)
    fallback = qd.Vector([0.0, 0.0, 1.0], dt=qd.f32)
    if p[2] > half_height:
        v = qd.Vector([p[0], p[1], p[2] - half_height], dt=qd.f32)
    elif p[2] < -half_height:
        v = qd.Vector([p[0], p[1], p[2] + half_height], dt=qd.f32)
        fallback = qd.Vector([0.0, 0.0, -1.0], dt=qd.f32)
    v_len = func_length(v)
    n = fallback
    if v_len > qd.f32(1.0e-8):
        n = v / v_len
    return v_len - radius, n


@qd.func
def func_sdf_cylinder(p, radius, half_height):
    """Newton's ``sdf_cylinder`` and ``sdf_cylinder_grad`` about the z axis, straight sides."""
    zero = qd.f32(0.0)
    v = qd.Vector([p[0], p[1], 0.0], dt=qd.f32)
    v_len = func_length(v)
    dx = v_len - radius
    dy = qd.abs(p[2]) - half_height
    d = qd.min(qd.max(dx, dy), zero) + func_length(qd.Vector([qd.max(dx, zero), qd.max(dy, zero)], dt=qd.f32))
    radial = qd.Vector([0.0, 0.0, 1.0], dt=qd.f32)
    if v_len > qd.f32(1.0e-8):
        radial = v / v_len
    axial = qd.Vector([0.0, 0.0, func_sign(p[2])], dt=qd.f32)
    n = axial
    if dx > zero and dy > zero:
        g = radial * dx + axial * dy
        g_len = func_length(g)
        n = radial
        if g_len > qd.f32(1.0e-8):
            n = g / g_len
    elif dx > dy:
        n = radial
    return d, n


@qd.func
def func_triangle_closest_point(a, b, c, p):
    """Closest point of triangle ``(a, b, c)`` to ``p`` and its barycentric weights (register-only Ericson/Warp
    ``ClosestPtPointTriangle``, with zero-denominator guards for degenerate triangles).
    """
    zero = qd.f32(0.0)
    one = qd.f32(1.0)
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = ab.dot(ap)
    d2 = ac.dot(ap)
    d3 = zero
    d4 = zero
    d5 = zero
    d6 = zero
    va = zero
    vb = zero
    vc = zero
    closest = a
    bary = qd.Vector([one, zero, zero], dt=qd.f32)
    done = 0
    if d1 <= zero and d2 <= zero:
        done = 1
    if done == 0:
        bp = p - b
        d3 = ab.dot(bp)
        d4 = ac.dot(bp)
        if d3 >= zero and d4 <= d3:
            closest = b
            bary = qd.Vector([zero, one, zero], dt=qd.f32)
            done = 1
    if done == 0:
        vc = d1 * d4 - d3 * d2
        if vc <= zero and d1 >= zero and d3 <= zero and d1 - d3 > zero:
            v = d1 / (d1 - d3)
            closest = a + v * ab
            bary = qd.Vector([one - v, v, zero], dt=qd.f32)
            done = 1
    if done == 0:
        cp = p - c
        d5 = ab.dot(cp)
        d6 = ac.dot(cp)
        if d6 >= zero and d5 <= d6:
            closest = c
            bary = qd.Vector([zero, zero, one], dt=qd.f32)
            done = 1
    if done == 0:
        vb = d5 * d2 - d1 * d6
        if vb <= zero and d2 >= zero and d6 <= zero and d2 - d6 > zero:
            w = d2 / (d2 - d6)
            closest = a + w * ac
            bary = qd.Vector([one - w, zero, w], dt=qd.f32)
            done = 1
    if done == 0:
        va = d3 * d6 - d5 * d4
        edge_denom = (d4 - d3) + (d5 - d6)
        if va <= zero and (d4 - d3) >= zero and (d5 - d6) >= zero and edge_denom > zero:
            w = (d4 - d3) / edge_denom
            closest = b + w * (c - b)
            bary = qd.Vector([zero, one - w, w], dt=qd.f32)
            done = 1
    if done == 0 and va + vb + vc > zero:
        denom = one / (va + vb + vc)
        v = vb * denom
        w = vc * denom
        closest = a + ab * v + ac * w
        bary = qd.Vector([one - v - w, v, w], dt=qd.f32)
    return closest, bary


@qd.func
def func_ray_hits_triangle(origin, direction, a, b, c):
    """Whether the ray from ``origin`` along ``direction`` crosses triangle ``abc`` (Moller-Trumbore, t > 0)."""
    zero = qd.f32(0.0)
    e1 = b - a
    e2 = c - a
    h = direction.cross(e2)
    det = e1.dot(h)
    hit = False
    if det != zero:
        inv = qd.f32(1.0) / det
        s = origin - a
        u = s.dot(h) * inv
        if u >= zero and u <= qd.f32(1.0):
            q = s.cross(e1)
            v = direction.dot(q) * inv
            if v >= zero and u + v <= qd.f32(1.0):
                hit = e2.dot(q) * inv > zero
    return hit


@qd.func
def func_sdf_mesh(p, face_start, face_end, max_dist, meshes: NedoColliderMeshes):
    """Signed distance and outward normal of the point ``p`` to a closed triangle mesh: the exact closest point over
    every triangle, and the sign by the parity of three rays (inside when at least two cross an odd number of
    triangles), as Warp's ``mesh_query_point_sign_parity`` signs a watertight mesh. A point farther than ``max_dist``
    gets ``d = max_dist`` (no record).
    """
    best = qd.f32(3.0e38)
    closest = p
    best_face_normal = qd.Vector([0.0, 0.0, 1.0], dt=qd.f32)
    aabb_min = qd.Vector([3.0e38, 3.0e38, 3.0e38], dt=qd.f32)
    aabb_max = qd.Vector([-3.0e38, -3.0e38, -3.0e38], dt=qd.f32)
    for i_f in range(face_start, face_end):
        face = meshes.faces[i_f]
        va = meshes.verts[face[0]]
        vb = meshes.verts[face[1]]
        vc = meshes.verts[face[2]]
        aabb_min = qd.min(aabb_min, qd.min(va, qd.min(vb, vc)))
        aabb_max = qd.max(aabb_max, qd.max(va, qd.max(vb, vc)))
        candidate, _ = func_triangle_closest_point(va, vb, vc, p)
        dist2 = (p - candidate).dot(p - candidate)
        if dist2 < best:
            best = dist2
            closest = candidate
            # Assumes outward (CCW) triangle winding; used only when p lies directly on a face (length == 0).
            fn = (vb - va).cross(vc - va)
            fn_len = func_length(fn)
            if fn_len > qd.f32(0.0):
                best_face_normal = fn / fn_len
    d = max_dist
    n = qd.Vector([0.0, 0.0, 1.0], dt=qd.f32)
    in_aabb = (
        p[0] >= aabb_min[0]
        and p[0] <= aabb_max[0]
        and p[1] >= aabb_min[1]
        and p[1] <= aabb_max[1]
        and p[2] >= aabb_min[2]
        and p[2] <= aabb_max[2]
    )
    if face_end > face_start and (best < max_dist * max_dist or in_aabb):
        # Three directions in no plane of the usual meshes, so that a ray rarely grazes an edge
        votes = 0
        for i_r in qd.static(range(3)):
            direction = qd.Vector([0.5774, 0.5774, 0.5774], dt=qd.f32)
            if qd.static(i_r == 1):
                direction = qd.Vector([-0.3511, 0.8619, 0.3658], dt=qd.f32)
            elif qd.static(i_r == 2):
                direction = qd.Vector([0.2672, -0.5345, 0.8018], dt=qd.f32)
            crossings = 0
            for i_f in range(face_start, face_end):
                face = meshes.faces[i_f]
                if func_ray_hits_triangle(
                    p, direction, meshes.verts[face[0]], meshes.verts[face[1]], meshes.verts[face[2]]
                ):
                    crossings += 1
            votes += crossings % 2
        sign = qd.f32(1.0)
        if votes >= 2:
            sign = qd.f32(-1.0)
        if sign < qd.f32(0.0) or best < max_dist * max_dist:
            delta = p - closest
            length = func_length(delta)
            d = length * sign
            if length > qd.f32(0.0):
                n = delta / length * sign
            else:
                n = best_face_normal
    return d, n


@qd.func
def func_collider_sdf(
    i_c, p, max_dist, cfg: qd.template(), colliders_info: NedoCollidersInfo, meshes: NedoColliderMeshes
):
    """Signed distance and outward normal of the point ``p`` (in the frame of the geom) to collider ``i_c``."""
    geom_type = colliders_info.type[i_c]
    params = colliders_info.params[i_c]
    d = qd.f32(1.0e6)
    n = qd.Vector([0.0, 0.0, 1.0], dt=qd.f32)
    if geom_type == cfg.plane:
        normal = qd.Vector([params[0], params[1], params[2]], dt=qd.f32)
        d = p.dot(normal)
        n = normal
    elif geom_type == cfg.sphere:
        d, n = func_sdf_sphere(p, params[0])
    elif geom_type == cfg.box:
        d, n = func_sdf_box(p, params[0], params[1], params[2])
    elif geom_type == cfg.capsule:
        d, n = func_sdf_capsule(p, params[0], params[1])
    elif geom_type == cfg.cylinder:
        d, n = func_sdf_cylinder(p, params[0], params[1])
    if qd.static(cfg.has_mesh):  # noqa: SIM102 - a compile-time branch around a run-time one
        if geom_type == cfg.mesh:
            d, n = func_sdf_mesh(p, colliders_info.face_start[i_c], colliders_info.face_end[i_c], max_dist, meshes)
    return d, n


# ----------------------------------------------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_nedo_detect_body_contacts(
    cfg: qd.template(),
    gap: qd.template(),
    overflow_code: qd.template(),
    pos: qd.Tensor,
    particles_info: NedoParticlesInfo,
    colliders: NedoColliders,
    colliders_info: NedoCollidersInfo,
    meshes: NedoColliderMeshes,
    records: NedoBodyContactRecords,
    errno: qd.Tensor,
):
    """The records of every (particle, environment) at the particle positions ``pos`` and the poses of the colliders at
    the start of the NeDO step. See the module docstring.

    Its loop over (particle, environment) is a parallel loop of the kernel that calls it at its top level, so a
    graph=True kernel can hold it next to other loops. The scalars are template parameters: a plain scalar
    parameter of a func is copied in a statement outside the loop, which would be a one-thread launch of its own.
    """
    for i_p, i_b in qd.ndrange(cfg.particles, cfg.envs):
        count = 0
        if (particles_info.flags[i_p] & cfg.active_flag) != 0:
            x = pos[i_p, i_b]
            radius = particles_info.radius[i_p]
            for i_c in range(cfg.colliders):
                geom_pos = colliders.pos_prev[i_c, i_b]
                geom_quat = colliders.quat_prev[i_c, i_b]
                margin = colliders_info.margin[i_c]
                reach = gap + margin + radius
                bound = colliders_info.bound[i_c]
                # A point farther from the geom's origin than its bounding sphere plus the reach has no record
                if bound < qd.f32(0.0) or func_length(x - geom_pos) < bound + reach:
                    x_local = qd.cast(qd_transform_by_quat_fast(x - geom_pos, qd_inv_quat(geom_quat)), qd.f32)
                    d, n = func_collider_sdf(i_c, x_local, reach, cfg, colliders_info, meshes)
                    if d < reach:
                        if count < cfg.slots:
                            records.collider[i_p, count, i_b] = i_c
                            records.link_idx[i_p, count, i_b] = colliders_info.link_idx[i_c]
                            records.body_pos[i_p, count, i_b] = x_local - n * d
                            records.normal[i_p, count, i_b] = qd.cast(qd_transform_by_quat_fast(n, geom_quat), qd.f32)
                            count += 1
                        else:
                            qd.atomic_or(errno[i_b], overflow_code)
        records.count[i_p, i_b] = count


@qd.func
def func_nedo_body_contact_forces(
    cfg: qd.template(),
    dt: qd.template(),
    friction_epsilon: qd.template(),
    soft_ke: qd.template(),
    soft_kd: qd.template(),
    soft_mu: qd.template(),
    pos: qd.Tensor,
    pos_prev: qd.Tensor,
    particles_info: NedoParticlesInfo,
    colliders: NedoColliders,
    colliders_info: NedoCollidersInfo,
    records: NedoBodyContactRecords,
    out: qd.Tensor,
):
    """The contact force of every record at the iterate ``pos``, and each particle's sum of them in slot order into
    ``out``. See the module docstring.

    Every scalar is computed inside the loop: a statement outside it would be a one-thread launch of its own.
    Its loop over (particle, environment) is a parallel loop of the kernel that calls it at its top level, so a
    graph=True kernel can hold it next to other loops. The scalars are template parameters: a plain scalar
    parameter of a func is copied in a statement outside the loop, which would be a one-thread launch of its own.
    """
    for i_p, i_b in qd.ndrange(cfg.particles, cfg.envs):
        eps_u = friction_epsilon * dt
        total = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
        x = pos[i_p, i_b]
        x_prev = pos_prev[i_p, i_b]
        radius = particles_info.radius[i_p]
        for k in range(records.count[i_p, i_b]):
            i_c = records.collider[i_p, k, i_b]
            body_pos = records.body_pos[i_p, k, i_b]
            n = records.normal[i_p, k, i_b]
            bx = qd.cast(
                qd_transform_by_trans_quat_fast(body_pos, colliders.pos[i_c, i_b], colliders.quat[i_c, i_b]), qd.f32
            )
            distance = n.dot(x - bx)
            band = radius + colliders_info.margin[i_c]
            force = qd.Vector([0.0, 0.0, 0.0], dt=qd.f32)
            if band - distance > qd.f32(0.0):
                ke = qd.f32(0.5) * (soft_ke + colliders_info.ke[i_c])
                kd = qd.f32(0.5) * (soft_kd + colliders_info.kd[i_c])
                mu = qd.sqrt(soft_mu * colliders_info.mu[i_c])
                load = func_contact_load(cfg.contact_penalty, distance, band, ke)
                force = load * n
                bx_prev = qd.cast(
                    qd_transform_by_trans_quat_fast(
                        body_pos, colliders.pos_prev[i_c, i_b], colliders.quat_prev[i_c, i_b]
                    ),
                    qd.f32,
                )
                bv = (bx - bx_prev) / dt
                u = (x - x_prev) - bv * dt
                approach = n.dot(u)
                if approach < qd.f32(0.0):
                    force = force - (kd / dt) * approach * n
                force = force + func_projected_isotropic_friction(mu, load, n, u, eps_u)
            records.point[i_p, k, i_b] = bx
            records.force[i_p, k, i_b] = force
            total = total + force
        out[i_p, i_b] = total


@qd.kernel(fastcache=True)
def kernel_nedo_detect_body_contacts(
    cfg: qd.template(),
    gap: qd.f32,
    overflow_code: qd.i32,
    pos: qd.Tensor,
    particles_info: NedoParticlesInfo,
    colliders: NedoColliders,
    colliders_info: NedoCollidersInfo,
    meshes: NedoColliderMeshes,
    records: NedoBodyContactRecords,
    errno: qd.Tensor,
):
    """One launch of :func:`func_nedo_detect_body_contacts`."""
    func_nedo_detect_body_contacts(
        cfg, gap, overflow_code, pos, particles_info, colliders, colliders_info, meshes, records, errno
    )


@qd.kernel(fastcache=True)
def kernel_nedo_body_contact_forces(
    cfg: qd.template(),
    dt: qd.f32,
    friction_epsilon: qd.f32,
    soft_ke: qd.f32,
    soft_kd: qd.f32,
    soft_mu: qd.f32,
    pos: qd.Tensor,
    pos_prev: qd.Tensor,
    particles_info: NedoParticlesInfo,
    colliders: NedoColliders,
    colliders_info: NedoCollidersInfo,
    records: NedoBodyContactRecords,
    out: qd.Tensor,
):
    """One launch of :func:`func_nedo_body_contact_forces`."""
    func_nedo_body_contact_forces(
        cfg,
        dt,
        friction_epsilon,
        soft_ke,
        soft_kd,
        soft_mu,
        pos,
        pos_prev,
        particles_info,
        colliders,
        colliders_info,
        records,
        out,
    )


# ----------------------------------------------------------------------------------------------------------------
# Host side
# ----------------------------------------------------------------------------------------------------------------


class NedoBodyContacts:
    """The body-particle contacts of a built NeDO solver: the records and the two launches of a step.

    Args:
        solver: The built ``NedoSolver``; its options give the contact law, the model-wide ``soft_contact_*`` values,
            ``soft_contact_gap``, ``friction_epsilon`` and ``body_contact_slots``.

    Use, from a stepper::

        contacts = NedoBodyContacts(solver)
        solver.register_struct("body_contacts", contacts.records)     # in NedoStepper.build
        ...
        contacts.detect(pos)                                          # once per NeDO step, at the step start
        contacts.evaluate(pos, pos_prev, forces.buffers.body_contact, dt)   # before each force pass
    """

    def __init__(self, solver) -> None:
        from eden.engine.solvers.nedo.solver import NedoErrorCode  # the solver imports this module

        options = solver.options
        self._solver = solver
        self._options = options
        self._overflow_code = int(NedoErrorCode.NEDO_BODY_CONTACT_OVERFLOW)
        n_colliders = solver.n_colliders
        has_mesh = n_colliders > 0 and bool(
            (solver.nedo_info.colliders.type.to_numpy()[:n_colliders] == int(gs.GEOM_TYPE.MESH)).any()
        )
        self.cfg = BodyContactConfig(
            particles=solver.n_particles,
            envs=solver.n_envs_,
            colliders=n_colliders,
            slots=max(1, min(options.body_contact_slots, n_colliders)),
            has_mesh=has_mesh,
            contact_penalty=CONTACT_PENALTY_CODES[options.contact_penalty],
        )
        self.records = NedoBodyContactRecords(
            sizes={"particles": solver.n_particles, "body_contact_slots": self.cfg.slots, "envs": solver.n_envs_},
            env_first=False,
        )
        self.records.count.fill(0)

    def detect(self, pos: qd.Tensor) -> None:
        """Make the records of the step at the particle positions ``pos`` ((P, B) vec3, the step start) and the collider
        poses at the start of the NeDO step.
        """
        solver = self._solver
        kernel_nedo_detect_body_contacts(
            self.cfg,
            float(np.float32(self._options.soft_contact_gap)),
            self._overflow_code,
            pos,
            solver.nedo_info.particles,
            solver.nedo_state.colliders,
            solver.nedo_info.colliders,
            solver.nedo_info.collider_meshes,
            self.records,
            solver.nedo_state.errno,
        )

    def evaluate(self, pos: qd.Tensor, pos_prev: qd.Tensor, out: qd.Tensor, dt: float) -> None:
        """Write into every row of ``out`` ((P, B) vec3) the contact force of each particle at the iterate ``pos``,
        ``pos_prev`` being the step start, with the collider poses at the start and the end of the NeDO step.
        """
        solver, options = self._solver, self._options
        kernel_nedo_body_contact_forces(
            self.cfg,
            float(np.float32(dt)),
            float(np.float32(options.friction_epsilon)),
            float(np.float32(options.soft_contact_ke)),
            float(np.float32(options.soft_contact_kd)),
            float(np.float32(options.soft_contact_mu)),
            pos,
            pos_prev,
            solver.nedo_info.particles,
            solver.nedo_state.colliders,
            solver.nedo_info.colliders,
            self.records,
            out,
        )
