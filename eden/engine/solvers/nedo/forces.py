"""The force pass of a NeDO iteration: minus the gradient of the objective at the iterate, per particle and environment.

It computes what ``SolverNeDO._evaluate_forces`` of newton-neural PR 8 computes for particles (spec 1.5, the math in
spec 2.1 to 2.5), forces only, with no Hessian:

1. inertia ``m (y - x) / dt^2`` against the inertial target ``y``, 0 on a kinematic particle;
2. the stable Neo-Hookean membrane of the triangles, with its Green-strain-rate damping;
3. the dihedral-angle bending of the bending edges, with its damping;
4. the stable Neo-Hookean energy of the tets, with its damping;
5. the springs, with their damping;
6. body-particle contact and 7. self-contact, which other modules compute (see "Contact forces" below);
8. the kinematic mask: the force of a particle that the optimizer does not move (``ACTIVE`` clear, or mass 0) is 0.

The element functions follow Newton 1.8.0's ``particle_vbd_kernels.py`` term by term, the Hessian lines left out. The
bending angle derivative is Newton's ``compute_angle_derivative`` with the projections applied to vectors instead of
3x3 matrices, which is the same expression rearranged.

Layout and order
----------------
The model has no environment axis; per-environment arrays put the environment last, ``[i, b]``
(:mod:`eden.engine.solvers.nedo.data`). One call of :func:`kernel_nedo_forces` runs two phases, one GPU launch
each (every loop bound is a constant of :class:`ForceSizes`, so neither needs a bounds kernel):

- the element loop, one thread per (element, environment) over the elements of every kind (triangles, then bending
  edges, tets and springs, each kind a contiguous thread range): each evaluated element writes the force on each of its
  vertices to its own slot of ``buffers.slot``, ``model.<kind>_slot_base + k * arity + i`` for local vertex ``i`` of the
  ``k``-th evaluated element of its kind (:mod:`eden.engine.solvers.nedo.model`, "Force slots and incidence");
- the gather, one thread per (particle, environment): the inertia force, then the particle's slots in the order of the
  incidence CSR (by kind, then element, then local vertex), then the contact buffers, then the mask.

No float atomic is used, and every sum runs in a fixed order, so a rerun gives the same bits and environment ``b``
alone gives the bits it gives in a batch. The order is the order in which the PR's atomic adds land on the CPU, where
Warp runs the threads of a launch in sequence. Without fast math the inertia and membrane forces equal the PR's CPU
recording bit for bit, and so does the spring force; the bending force is within 4e-7 of its largest norm: its derivative is rearranged (above),
and Warp's products use fused multiply-adds, which quadrants has no way to request.

Near the rest shape the elastic stress is the difference of terms of size ``mu`` that cancel, so a float32 stress is
off the exact one by rounding of size ``mu * eps``, which can be most of the force: in ``tet_drop`` the PR's float32
tet force is off the exact force by up to 0.9 of its largest norm, and the port's, rounded in another order, by up to
1.3 times as much. Compensated float32 products for ``F`` and its cofactor could remove most of that rounding; a float64
stress did, at 5x the cost of the tet term on an RTX 3080, and was dropped for speed.

Every array and every operation is float32 whatever Genesis' precision: the float literals of the kernel are
``qd.f32`` and vector lengths are ``sqrt(norm_sqr())``, since a bare literal or ``norm()`` takes Genesis' precision.

Under fast math (Genesis' default outside ``debug``) the GPU compiler fuses ``a * b + c``, which rounds the cancelling
membrane and spring forces differently from the PR, by about as much as the PR's own error against the exact force.

Contact forces
--------------
The contact modules (body-particle contact, self-contact) reduce their records per particle themselves, each in a fixed
order of its own, into ``buffers.body_contact`` and ``buffers.self_contact`` ((P, B), vec3), before the force pass of
the iteration runs. The gather adds them after the elastic slots, body contact first, which is the PR's order. The
buffers exist when the :class:`NedoForcePass` is built with ``body_contact=True`` / ``self_contact=True``; otherwise
they are 0-d placeholders that the kernel does not read. Each must be fully written (zeros where a particle has no
contact) before every :meth:`NedoForcePass.evaluate`.

Use::

    forces = NedoForcePass(model, n_envs, body_contact=True)
    solver.register_struct("force_elements", forces.elements)   # in NedoStepper.build
    solver.register_struct("forces", forces.buffers)
    ...                                                          # contact detection writes forces.buffers.body_contact
    forces.evaluate(pos, pos_prev, inertia_target, solver.nedo_info.particles, dt)
    forces.force                                                 # (P, B) vec3, what the optimizer reads
"""

import numpy as np
import quadrants as qd
from genesis.utils.data import ENVS, Config, Data, DataKind, Size, field

from eden.engine.solvers.nedo.data import PARTICLE_FLAG_ACTIVE, PARTICLES, NedoParticlesInfo
from eden.engine.solvers.nedo.model import EDGE_ARITY, SPRING_ARITY, TET_ARITY, TRI_ARITY, NedoModel

#: The triangles, bending edges, tets and springs that the force pass evaluates (``NedoModel.<kind>_force``).
FORCE_TRIS = Size("force_tris")
FORCE_EDGES = Size("force_edges")
FORCE_TETS = Size("force_tets")
FORCE_SPRINGS = Size("force_springs")
#: The per-vertex force slots of every evaluated element, ``NedoModel.slot_count``.
FORCE_SLOTS = Size("force_slots")


# ----------------------------------------------------------------------------------------------------------------
# Structs and configs
# ----------------------------------------------------------------------------------------------------------------


class NedoForceElements(Data, kind=DataKind.CONSTANT):
    """
    The elements that the force pass evaluates, in the order of ``NedoModel.<kind>_force``, and the incidence CSR of
    the gather.

    Entry ``k`` of a kind is element ``NedoModel.<kind>_force[k]``. `tri_pose` and `tet_pose` are the inverse rest
    edge matrices ``Dm^-1``. `tri_material` is ``(mu, lambda, damping)`` (Newton's ``tri_ke, tri_ka, tri_kd``),
    `edge_material` ``(ke, kd)``, `tet_material` ``(mu, lambda, damping)``. Particle ``p`` sums the slots
    ``incidence_slots[incidence_offsets[p]:incidence_offsets[p + 1]]``.
    """

    tri_vertices: qd.Tensor = field((qd.i32, 3), shape=(FORCE_TRIS,))
    tri_pose: qd.Tensor = field((qd.f32, (2, 2)), shape=(FORCE_TRIS,))
    tri_area: qd.Tensor = field(qd.f32, shape=(FORCE_TRIS,))
    tri_material: qd.Tensor = field((qd.f32, 3), shape=(FORCE_TRIS,))
    edge_vertices: qd.Tensor = field((qd.i32, 4), shape=(FORCE_EDGES,))
    edge_rest_angle: qd.Tensor = field(qd.f32, shape=(FORCE_EDGES,))
    edge_rest_length: qd.Tensor = field(qd.f32, shape=(FORCE_EDGES,))
    edge_material: qd.Tensor = field((qd.f32, 2), shape=(FORCE_EDGES,))
    tet_vertices: qd.Tensor = field((qd.i32, 4), shape=(FORCE_TETS,))
    tet_volume: qd.Tensor = field(qd.f32, shape=(FORCE_TETS,))
    tet_pose: qd.Tensor = field((qd.f32, (3, 3)), shape=(FORCE_TETS,))
    tet_material: qd.Tensor = field((qd.f32, 3), shape=(FORCE_TETS,))
    spring_vertices: qd.Tensor = field((qd.i32, 2), shape=(FORCE_SPRINGS,))
    spring_rest_length: qd.Tensor = field(qd.f32, shape=(FORCE_SPRINGS,))
    spring_stiffness: qd.Tensor = field(qd.f32, shape=(FORCE_SPRINGS,))
    spring_damping: qd.Tensor = field(qd.f32, shape=(FORCE_SPRINGS,))
    incidence_offsets: qd.Tensor = field(qd.i32, shape=(PARTICLES + 1,))
    incidence_slots: qd.Tensor = field(qd.i32, shape=(FORCE_SLOTS,))


class NedoForceBuffers(Data, kind=DataKind.SCRATCH):
    """
    What the force pass writes and the contact forces it adds, per environment.

    `slot` holds the per-vertex force of every evaluated element. `force` is the force pass's result, what the optimizer
    reads. `body_contact` and `self_contact` are the per-particle contact forces that the contact modules write before
    the pass (see "Contact forces" in the module docstring); 0-d placeholders unless enabled.
    """

    slot: qd.Tensor = field((qd.f32, 3), shape=(FORCE_SLOTS, ENVS))
    force: qd.Tensor = field((qd.f32, 3), shape=(PARTICLES, ENVS))
    body_contact: qd.Tensor = field((qd.f32, 3), shape=(PARTICLES, ENVS))
    self_contact: qd.Tensor = field((qd.f32, 3), shape=(PARTICLES, ENVS))


class ForceSizes(Config):
    """Compile-time constants of a force pass: the loop bounds, the slot bases and arities of the element kinds
    (``NedoModel``), and Newton's ``ACTIVE`` bit. Kernels read constants from here, never from module globals, so that
    they enter the key of the compiled kernel.
    """

    particles: int
    envs: int
    tris: int
    edges: int
    tets: int
    springs: int
    tri_slot_base: int
    edge_slot_base: int
    tet_slot_base: int
    spring_slot_base: int
    tri_arity: int = TRI_ARITY
    edge_arity: int = EDGE_ARITY
    tet_arity: int = TET_ARITY
    spring_arity: int = SPRING_ARITY
    active_flag: int = PARTICLE_FLAG_ACTIVE
    standalone_tets: bool = False


class ForceTerms(Config):
    """Which terms the force pass sums. The default is the PR's force pass without contact.

    A term switched off contributes nothing (its slots are written as zeros). ``body_contact`` / ``self_contact`` add
    the contact buffers, which the :class:`NedoForcePass` must have been built with. ``mask_kinematic=False`` keeps the
    elastic and contact forces of kinematic particles, as the PR's per-term recordings hold them.
    """

    inertia: bool = True
    membrane: bool = True
    bending: bool = True
    tet: bool = True
    spring: bool = True
    body_contact: bool = False
    self_contact: bool = False
    mask_kinematic: bool = True


# ----------------------------------------------------------------------------------------------------------------
# Element functions (forces of Newton's particle_vbd_kernels.py, without the Hessian)
#
# Every float literal is wrapped in qd.f32: a bare literal takes Genesis' precision, and at precision 64 it would
# promote the arithmetic around it to float64.
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_stable_alpha(mu, lmbd):
    """``(lambda_nh, alpha)`` of the stable Neo-Hookean energy: ``lambda_nh = lambda + mu``, ``alpha = 1 + mu /
    lambda_safe`` with ``lambda_safe = sign(lambda_nh) max(|lambda_nh|, 1e-6)`` and Warp's ``sign(0) = 1``.
    """
    lmbd_nh = lmbd + mu
    sign = qd.select(lmbd_nh < 0.0, qd.f32(-1.0), qd.f32(1.0))
    lmbd_safe = sign * qd.max(qd.abs(lmbd_nh), qd.f32(1.0e-6))
    return lmbd_nh, qd.f32(1.0) + mu / lmbd_safe


@qd.func
def func_membrane_columns(x0, x1, x2, pose):
    """The columns ``f0, f1`` of the 3x2 deformation gradient of a triangle."""
    x01 = x1 - x0
    x02 = x2 - x0
    f0 = x01 * pose[0, 0] + x02 * pose[1, 0]
    f1 = x01 * pose[0, 1] + x02 * pose[1, 1]
    return f0, f1


@qd.func
def func_membrane_vertex_force(P0, P1, f0, f1, d0, d1, damping, c00, c01, c11, area):
    """Force on one triangle vertex with ``dF/dx`` coefficients ``d0, d1`` (``NW/pk:600-650``)."""
    two = qd.f32(2.0)
    force = -(P0 * d0 + P1 * d1)
    if damping > 0.0:
        dc00 = two * d0 * f0
        dc01 = d0 * f1 + d1 * f0
        dc11 = two * d1 * f1
        force += -damping * (c00 * dc00 + two * c01 * dc01 + c11 * dc11)
    return force * area


@qd.func
def func_membrane_forces(x0, x1, x2, p0, p1, p2, pose, area, mu, lmbd, damping, dt):
    """Stable Neo-Hookean membrane force on the three vertices of a triangle (``NW/pk:538-667``, spec 2.2)."""
    f0, f1 = func_membrane_columns(x0, x1, x2, pose)
    area_vector = f0.cross(f1)
    J_s = qd.sqrt(qd.max(area_vector.norm_sqr(), qd.f32(1.0e-20)))
    normal = area_vector * (qd.f32(1.0) / J_s)
    lmbd_nh, alpha = func_stable_alpha(mu, lmbd)
    g0 = f1.cross(normal)
    g1 = normal.cross(f0)
    s = lmbd_nh * (J_s - alpha)
    P0 = mu * f0 + s * g0
    P1 = mu * f1 + s * g1

    c00 = qd.f32(0.0)
    c01 = qd.f32(0.0)
    c11 = qd.f32(0.0)
    if damping > 0.0:
        inv_dt = qd.f32(1.0) / dt
        f0_prev, f1_prev = func_membrane_columns(p0, p1, p2, pose)
        c00 = (f0.dot(f0) - f0_prev.dot(f0_prev)) * inv_dt
        c01 = (f0.dot(f1) - f0_prev.dot(f1_prev)) * inv_dt
        c11 = (f1.dot(f1) - f1_prev.dot(f1_prev)) * inv_dt

    # dF/dx coefficients of each vertex: vertex 0 -(row 0 + row 1) of Dm^-1, vertex i row i - 1
    force0 = func_membrane_vertex_force(
        P0, P1, f0, f1, -(pose[0, 0] + pose[1, 0]), -(pose[0, 1] + pose[1, 1]), damping, c00, c01, c11, area
    )
    force1 = func_membrane_vertex_force(P0, P1, f0, f1, pose[0, 0], pose[0, 1], damping, c00, c01, c11, area)
    force2 = func_membrane_vertex_force(P0, P1, f0, f1, pose[1, 0], pose[1, 1], damping, c00, c01, c11, area)
    return force0, force1, force2


@qd.func
def func_dihedral(x0, x1, x2, x3):
    """Dihedral angle of a bending edge and what its derivative needs: ``(valid, theta, sin, cos, n1_hat, n2_hat,
    e_hat, |n1|, |n2|)``; ``valid`` is False when a normal or the edge is shorter than 1e-6 (``NW/pk:735-760``).
    """
    eps = qd.f32(1.0e-6)
    n1 = (x2 - x0).cross(x3 - x0)
    n2 = (x3 - x1).cross(x2 - x1)
    e = x3 - x2
    n1_norm = qd.sqrt(n1.norm_sqr())
    n2_norm = qd.sqrt(n2.norm_sqr())
    e_norm = qd.sqrt(e.norm_sqr())
    valid = not (n1_norm < eps or n2_norm < eps or e_norm < eps)
    # Division by the clamped lengths keeps a degenerate edge finite; its result is not used
    n1_hat = n1 / qd.max(n1_norm, eps)
    n2_hat = n2 / qd.max(n2_norm, eps)
    e_hat = e / qd.max(e_norm, eps)
    sin_theta = n1_hat.cross(n2_hat).dot(e_hat)
    cos_theta = n1_hat.dot(n2_hat)
    theta = qd.atan2(sin_theta, cos_theta)
    return valid, theta, sin_theta, cos_theta, n1_hat, n2_hat, e_hat, n1_norm, n2_norm


@qd.func
def func_bending_forces(x0, x1, x2, x3, p0, p1, p2, p3, rest_angle, rest_length, stiffness, damping, dt):
    """Dihedral bending force on the vertices ``(o0, o1, v0, v1)`` of a bending edge (``NW/pk:700-851``, spec 2.3).

    ``dtheta/dx_i = cos dsin/dx_i - sin dcos/dx_i`` as Newton computes it, with ``dn_hat/dx = (I - n n^T) S / |n|``
    for the cross-product derivative ``S = skew(s)`` of each vertex; applied to a vector ``v``, ``(dn_hat/dx)^T v =
    ((I - n n^T) v / |n|) x s``. Grouping the terms of each normal gives
    ``dtheta/dx_i = w1 x s1_i + w2 x s2_i`` with ``w1 = P1 (-cos (e x n2) - sin n2) / |n1|`` and
    ``w2 = P2 (cos (e x n1) - sin n1) / |n2|``, ``s1 = (e, 0, -x03, x02)``, ``s2 = (0, -e, x13, -x12)``.
    """
    pi = qd.f32(3.141592653589793)
    two_pi = qd.f32(6.283185307179586)
    force0 = qd.Vector.zero(qd.f32, 3)
    force1 = qd.Vector.zero(qd.f32, 3)
    force2 = qd.Vector.zero(qd.f32, 3)
    force3 = qd.Vector.zero(qd.f32, 3)
    valid, theta, sin_theta, cos_theta, n1_hat, n2_hat, e_hat, n1_norm, n2_norm = func_dihedral(x0, x1, x2, x3)
    if valid:
        e = x3 - x2
        x02 = x2 - x0
        x03 = x3 - x0
        x13 = x3 - x1
        x12 = x2 - x1
        v1 = -cos_theta * e_hat.cross(n2_hat) - sin_theta * n2_hat
        v2 = cos_theta * e_hat.cross(n1_hat) - sin_theta * n1_hat
        w1 = (v1 - n1_hat * n1_hat.dot(v1)) * (qd.f32(1.0) / n1_norm)
        w2 = (v2 - n2_hat * n2_hat.dot(v2)) * (qd.f32(1.0) / n2_norm)

        coeff = -(stiffness * rest_length) * (theta - rest_angle)
        if damping > 0.0:
            valid_prev, theta_prev, _s, _c, _n1, _n2, _e, _l1, _l2 = func_dihedral(p0, p1, p2, p3)
            if valid_prev:
                dtheta = theta - theta_prev
                if dtheta > pi:
                    dtheta = dtheta - two_pi
                elif dtheta < -pi:
                    dtheta = dtheta + two_pi
                coeff = coeff - damping * rest_length * (dtheta * (qd.f32(1.0) / dt))
        force0 = coeff * w1.cross(e)
        force1 = coeff * e.cross(w2)
        force2 = coeff * (x03.cross(w1) + w2.cross(x13))
        force3 = coeff * (w1.cross(x02) + x12.cross(w2))
    return force0, force1, force2, force3


@qd.func
def func_determinant(A):
    """Determinant of a 3x3 matrix as Warp computes it: row 0 dot (row 1 x row 2)."""
    return (
        A[0, 0] * (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1])
        + A[0, 1] * (A[1, 2] * A[2, 0] - A[1, 0] * A[2, 2])
        + A[0, 2] * (A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0])
    )


@qd.func
def func_cofactor(F):
    """Cofactor matrix of a 3x3 matrix (``NW/pk:383``): ``cof[i, j]`` is the signed minor of ``F[i, j]``."""
    return qd.Matrix(
        [
            [
                F[1, 1] * F[2, 2] - F[1, 2] * F[2, 1],
                F[1, 2] * F[2, 0] - F[1, 0] * F[2, 2],
                F[1, 0] * F[2, 1] - F[1, 1] * F[2, 0],
            ],
            [
                F[0, 2] * F[2, 1] - F[0, 1] * F[2, 2],
                F[0, 0] * F[2, 2] - F[0, 2] * F[2, 0],
                F[0, 1] * F[2, 0] - F[0, 0] * F[2, 1],
            ],
            [
                F[0, 1] * F[1, 2] - F[0, 2] * F[1, 1],
                F[0, 2] * F[1, 0] - F[0, 0] * F[1, 2],
                F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0],
            ],
        ],
        dt=qd.f32,
    )


@qd.func
def func_tet_vertex_force(P, F, m, damping_scale, c00, c01, c02, c11, c12, c22):
    """Force on one tet vertex with ``dF/dx`` row ``m``: ``-P m``, minus the damping (``NW/pk:112-123``, ``278-320``)."""
    two = qd.f32(2.0)
    force = -(P @ m)
    if damping_scale > 0.0:
        f0 = qd.Vector([F[0, 0], F[1, 0], F[2, 0]], dt=qd.f32)
        f1 = qd.Vector([F[0, 1], F[1, 1], F[2, 1]], dt=qd.f32)
        f2 = qd.Vector([F[0, 2], F[1, 2], F[2, 2]], dt=qd.f32)
        f_damp = (
            c00 * (two * m[0] * f0)
            + two * c01 * (m[0] * f1 + m[1] * f0)
            + two * c02 * (m[0] * f2 + m[2] * f0)
            + c11 * (two * m[1] * f1)
            + two * c12 * (m[1] * f2 + m[2] * f1)
            + c22 * (two * m[2] * f2)
        )
        force = force - damping_scale * f_damp
    return force


@qd.func
def func_tet_forces(x0, x1, x2, x3, p0, p1, p2, p3, pose, mu, lmbd, damping, dt):
    """Stable Neo-Hookean force on the four vertices of a tet (``NW/pk:184-327``, spec 2.4)."""
    rest_volume = qd.f32(1.0) / (func_determinant(pose) * qd.f32(6.0))
    F = qd.Matrix.cols([x1 - x0, x2 - x0, x3 - x0]) @ pose
    cof = func_cofactor(F)
    J = F[0, 0] * cof[0, 0] + F[0, 1] * cof[0, 1] + F[0, 2] * cof[0, 2]
    lmbd_nh, alpha = func_stable_alpha(mu, lmbd)
    s = lmbd_nh * (J - alpha)
    P = rest_volume * (mu * F + s * cof)

    damping_scale = qd.f32(0.0)
    c00 = qd.f32(0.0)
    c01 = qd.f32(0.0)
    c02 = qd.f32(0.0)
    c11 = qd.f32(0.0)
    c12 = qd.f32(0.0)
    c22 = qd.f32(0.0)
    if damping > 0.0:
        inv_dt = qd.f32(1.0) / dt
        damping_scale = rest_volume * damping
        F_prev = qd.Matrix.cols([p1 - p0, p2 - p0, p3 - p0]) @ pose
        C = F.transpose() @ F
        C_prev = F_prev.transpose() @ F_prev
        c00 = (C[0, 0] - C_prev[0, 0]) * inv_dt
        c01 = (C[0, 1] - C_prev[0, 1]) * inv_dt
        c02 = (C[0, 2] - C_prev[0, 2]) * inv_dt
        c11 = (C[1, 1] - C_prev[1, 1]) * inv_dt
        c12 = (C[1, 2] - C_prev[1, 2]) * inv_dt
        c22 = (C[2, 2] - C_prev[2, 2]) * inv_dt

    # dF/dx rows: vertex 0 -(sum of the rows of Dm^-1), vertex i row i - 1
    m0 = -qd.Vector(
        [
            pose[0, 0] + pose[1, 0] + pose[2, 0],
            pose[0, 1] + pose[1, 1] + pose[2, 1],
            pose[0, 2] + pose[1, 2] + pose[2, 2],
        ],
        dt=qd.f32,
    )
    m1 = qd.Vector([pose[0, 0], pose[0, 1], pose[0, 2]], dt=qd.f32)
    m2 = qd.Vector([pose[1, 0], pose[1, 1], pose[1, 2]], dt=qd.f32)
    m3 = qd.Vector([pose[2, 0], pose[2, 1], pose[2, 2]], dt=qd.f32)
    force0 = func_tet_vertex_force(P, F, m0, damping_scale, c00, c01, c02, c11, c12, c22)
    force1 = func_tet_vertex_force(P, F, m1, damping_scale, c00, c01, c02, c11, c12, c22)
    force2 = func_tet_vertex_force(P, F, m2, damping_scale, c00, c01, c02, c11, c12, c22)
    force3 = func_tet_vertex_force(P, F, m3, damping_scale, c00, c01, c02, c11, c12, c22)
    return force0, force1, force2, force3


@qd.func
def func_spring_forces(x0, x1, p0, p1, rest_length, stiffness, damping, dt):
    """Spring force on its two vertices (``NW/pk:1751-1790``, spec 2.5)."""
    length_min = qd.f32(1.0e-8)
    diff = x0 - x1
    length = qd.max(qd.sqrt(diff.norm_sqr()), length_min)
    base = stiffness * (rest_length - length) / length * diff
    direction = diff / length
    length_prev = qd.max(qd.sqrt((p0 - p1).norm_sqr()), length_min)
    damp = direction * (damping / dt * (length - length_prev))
    return base - damp, -base + damp


# ----------------------------------------------------------------------------------------------------------------
# Contact laws, shared by body-particle contact and self-contact (spec 2.7)
# ----------------------------------------------------------------------------------------------------------------

#: ``contact_penalty`` codes of :func:`func_contact_load`, PR 8's ``CONTACT_PENALTY_CUBIC`` / ``_QUADRATIC``.
CONTACT_PENALTY_CUBIC = 0
CONTACT_PENALTY_QUADRATIC = 1


@qd.func
def func_contact_load(contact_penalty, d, r, k):
    """Normal load [N] of a contact with penetration ``p = max(r - d, 0)`` (``PR/K:614-629``).

    ``contact_penalty`` :data:`CONTACT_PENALTY_CUBIC` (the law the network trained with): ``N = k p^2 / r``, 0 when
    ``r <= 0``; :data:`CONTACT_PENALTY_QUADRATIC` (Newton's penalty): ``N = k p``. ``d`` is the signed distance [m],
    ``r`` the distance at which the force starts [m], ``k`` the stiffness [N/m]. The caller passes the code as a kernel
    argument or a template value, never as a module global.
    """
    p = qd.max(r - d, qd.f32(0.0))
    load = qd.f32(0.0)
    if contact_penalty == 1:
        load = k * p
    elif r > 0.0:
        load = k * p * p / r
    return load


@qd.func
def func_regularized_coulomb_scale(u_norm, eps_u):
    """``1 / |u|`` above ``eps_u``, continued below it by the line of matching value and slope (``NW/rk:1107-1117``)."""
    scale = qd.f32(0.0)
    if u_norm > eps_u and u_norm > 0.0:
        scale = qd.f32(1.0) / u_norm
    elif eps_u > 0.0:
        scale = (-u_norm / eps_u + qd.f32(2.0)) / eps_u
    return scale


@qd.func
def func_standalone_friction(mu, load, n, slip, eps):
    """Negative gradient of standalone friction work, including the second tangent projection."""
    tangent = slip - n.dot(slip) * n
    distance = tangent.norm()
    result = qd.Vector.zero(qd.f32, 3)
    if distance > 0.0:
        derivative = mu * load
        if distance < eps:
            ratio = distance / eps
            derivative *= ratio * (2.0 - ratio)
        gradient = derivative * (tangent / distance)
        result = n.dot(gradient) * n - gradient
    return result


@qd.func
def func_projected_isotropic_friction(mu, load, n, slip, eps_u):
    """Isotropic Coulomb friction force (``NW/rk:2426-2461``, the force without the Hessian): ``-mu N s(|u_t|) u_t``
    with ``u_t`` the slip ``slip`` projected onto the plane of the unit normal ``n`` and ``s`` the scale of
    :func:`func_regularized_coulomb_scale`; 0 for no tangential slip. PR 8 passes ``eps_u = friction_epsilon * dt``.
    """
    u_t = slip - n * n.dot(slip)
    u_norm = qd.sqrt(u_t.norm_sqr())
    force = qd.Vector.zero(qd.f32, 3)
    if u_norm > 0.0:
        force = -((mu * load * func_regularized_coulomb_scale(u_norm, eps_u)) * u_t)
    return force


# ----------------------------------------------------------------------------------------------------------------
# Kernel
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_tri_slots(
    sizes: qd.template(),
    terms: qd.template(),
    k,
    i_b,
    dt,
    pos: qd.template(),
    pos_prev: qd.template(),
    elements: NedoForceElements,
    buffers: NedoForceBuffers,
):
    """The membrane force of evaluated triangle ``k`` on its vertices, into their slots (zeros with the term off)."""
    base = sizes.tri_slot_base + k * sizes.tri_arity
    if qd.static(terms.membrane):
        v = elements.tri_vertices[k]
        material = elements.tri_material[k]
        f0, f1, f2 = func_membrane_forces(
            pos[v[0], i_b],
            pos[v[1], i_b],
            pos[v[2], i_b],
            pos_prev[v[0], i_b],
            pos_prev[v[1], i_b],
            pos_prev[v[2], i_b],
            elements.tri_pose[k],
            elements.tri_area[k],
            material[0],
            material[1],
            material[2],
            dt,
        )
        buffers.slot[base, i_b] = f0
        buffers.slot[base + 1, i_b] = f1
        buffers.slot[base + 2, i_b] = f2
    else:
        for i in qd.static(range(sizes.tri_arity)):
            buffers.slot[base + i, i_b] = qd.Vector.zero(qd.f32, 3)


@qd.func
def func_edge_slots(
    sizes: qd.template(),
    terms: qd.template(),
    k,
    i_b,
    dt,
    pos: qd.template(),
    pos_prev: qd.template(),
    elements: NedoForceElements,
    buffers: NedoForceBuffers,
):
    """The bending force of evaluated edge ``k`` on its vertices, into their slots (zeros with the term off)."""
    base = sizes.edge_slot_base + k * sizes.edge_arity
    if qd.static(terms.bending):
        v = elements.edge_vertices[k]
        material = elements.edge_material[k]
        f0, f1, f2, f3 = func_bending_forces(
            pos[v[0], i_b],
            pos[v[1], i_b],
            pos[v[2], i_b],
            pos[v[3], i_b],
            pos_prev[v[0], i_b],
            pos_prev[v[1], i_b],
            pos_prev[v[2], i_b],
            pos_prev[v[3], i_b],
            elements.edge_rest_angle[k],
            elements.edge_rest_length[k],
            material[0],
            material[1],
            dt,
        )
        buffers.slot[base, i_b] = f0
        buffers.slot[base + 1, i_b] = f1
        buffers.slot[base + 2, i_b] = f2
        buffers.slot[base + 3, i_b] = f3
    else:
        for i in qd.static(range(sizes.edge_arity)):
            buffers.slot[base + i, i_b] = qd.Vector.zero(qd.f32, 3)


@qd.func
def _standalone_tet(x0, x1, x2, x3, pose, volume, mu, lam):
    # Match the column expansion and force balance of NeDO's undamped solid.
    deformation = qd.Matrix.cols([x1 - x0, x2 - x0, x3 - x0]) @ pose
    cof = func_cofactor(deformation)
    jac = deformation[0, 0] * cof[0, 0] + deformation[1, 0] * cof[1, 0] + deformation[2, 0] * cof[2, 0]
    pressure = lam * (jac - 1.0 - mu / lam)
    h = (volume * (mu * deformation + pressure * cof)) @ pose.transpose()
    a = qd.Vector([h[0, 0], h[1, 0], h[2, 0]])
    b = qd.Vector([h[0, 1], h[1, 1], h[2, 1]])
    c = qd.Vector([h[0, 2], h[1, 2], h[2, 2]])
    return a + b + c, -a, -b, -c


@qd.func
def func_tet_slots(
    sizes: qd.template(),
    terms: qd.template(),
    k,
    i_b,
    dt,
    pos: qd.template(),
    pos_prev: qd.template(),
    elements: NedoForceElements,
    buffers: NedoForceBuffers,
):
    """The Neo-Hookean force of evaluated tet ``k`` on its vertices, into their slots (zeros with the term off)."""
    base = sizes.tet_slot_base + k * sizes.tet_arity
    if qd.static(terms.tet):
        v = elements.tet_vertices[k]
        material = elements.tet_material[k]
        zero = qd.Vector.zero(qd.f32, 3)
        f0, f1, f2, f3 = zero, zero, zero, zero
        if qd.static(sizes.standalone_tets):
            f0, f1, f2, f3 = _standalone_tet(
                pos[v[0], i_b],
                pos[v[1], i_b],
                pos[v[2], i_b],
                pos[v[3], i_b],
                elements.tet_pose[k],
                elements.tet_volume[k],
                material[0],
                material[1] + material[0],
            )
        else:
            f0, f1, f2, f3 = func_tet_forces(
                pos[v[0], i_b],
                pos[v[1], i_b],
                pos[v[2], i_b],
                pos[v[3], i_b],
                pos_prev[v[0], i_b],
                pos_prev[v[1], i_b],
                pos_prev[v[2], i_b],
                pos_prev[v[3], i_b],
                elements.tet_pose[k],
                material[0],
                material[1],
                material[2],
                dt,
            )
        buffers.slot[base, i_b] = f0
        buffers.slot[base + 1, i_b] = f1
        buffers.slot[base + 2, i_b] = f2
        buffers.slot[base + 3, i_b] = f3
    else:
        for i in qd.static(range(sizes.tet_arity)):
            buffers.slot[base + i, i_b] = qd.Vector.zero(qd.f32, 3)


@qd.func
def func_spring_slots(
    sizes: qd.template(),
    terms: qd.template(),
    k,
    i_b,
    dt,
    pos: qd.template(),
    pos_prev: qd.template(),
    elements: NedoForceElements,
    buffers: NedoForceBuffers,
):
    """The force of spring ``k`` on its two particles, into their slots (zeros with the term off)."""
    base = sizes.spring_slot_base + k * sizes.spring_arity
    if qd.static(terms.spring):
        v = elements.spring_vertices[k]
        f0, f1 = func_spring_forces(
            pos[v[0], i_b],
            pos[v[1], i_b],
            pos_prev[v[0], i_b],
            pos_prev[v[1], i_b],
            elements.spring_rest_length[k],
            elements.spring_stiffness[k],
            elements.spring_damping[k],
            dt,
        )
        buffers.slot[base, i_b] = f0
        buffers.slot[base + 1, i_b] = f1
    else:
        for i in qd.static(range(sizes.spring_arity)):
            buffers.slot[base + i, i_b] = qd.Vector.zero(qd.f32, 3)


@qd.func
def func_nedo_forces(
    sizes: qd.template(),
    terms: qd.template(),
    dt: qd.template(),
    pos: qd.template(),
    pos_prev: qd.template(),
    inertia_target: qd.template(),
    particles_info: NedoParticlesInfo,
    elements: NedoForceElements,
    buffers: NedoForceBuffers,
    gravity: qd.template() = None,
    separate_gravity: qd.template() = False,
):
    """One force pass over every environment; see the module docstring. Writes ``buffers.slot`` and ``buffers.force``.

    Its two loops must stay outermost: call it at the top level of a kernel (as :func:`kernel_nedo_forces` does, or a
    kernel that runs other phases before and after it), never inside a loop. ``dt`` is a float32 scalar, taken as a
    template so that the call binds it without a copy (a copy is a top-level statement: one more serial launch).
    """
    # One launch for every element kind: thread range [0, tris) evaluates triangles, then edges, tets and springs,
    # each kind's range starting where the previous one ends. All bounds are compile-time constants of ``sizes``.
    if qd.static(sizes.tris + sizes.edges + sizes.tets + sizes.springs > 0):
        for i_t, i_b in qd.ndrange(sizes.tris + sizes.edges + sizes.tets + sizes.springs, sizes.envs):
            if qd.static(sizes.tris > 0):  # noqa: SIM102 - a compile-time branch around a run-time one
                if i_t < sizes.tris:
                    func_tri_slots(sizes, terms, i_t, i_b, dt, pos, pos_prev, elements, buffers)
            if qd.static(sizes.edges > 0):  # noqa: SIM102
                if sizes.tris <= i_t < sizes.tris + sizes.edges:
                    func_edge_slots(sizes, terms, i_t - sizes.tris, i_b, dt, pos, pos_prev, elements, buffers)
            if qd.static(sizes.tets > 0):  # noqa: SIM102
                if sizes.tris + sizes.edges <= i_t < sizes.tris + sizes.edges + sizes.tets:
                    k_tet = i_t - sizes.tris - sizes.edges
                    func_tet_slots(sizes, terms, k_tet, i_b, dt, pos, pos_prev, elements, buffers)
            if qd.static(sizes.springs > 0):  # noqa: SIM102
                if sizes.tris + sizes.edges + sizes.tets <= i_t:
                    k_spring = i_t - sizes.tris - sizes.edges - sizes.tets
                    func_spring_slots(sizes, terms, k_spring, i_b, dt, pos, pos_prev, elements, buffers)

    # The gather: inertia, the element slots in incidence order, the contact buffers, the mask (PR/K:416-425: a
    # particle is kinematic when ACTIVE is clear or its mass is 0)
    for i_p, i_b in qd.ndrange(sizes.particles, sizes.envs):
        mass = particles_info.mass[i_p]
        kinematic = (particles_info.flags[i_p] & sizes.active_flag) == 0 or mass == 0.0
        force = qd.Vector.zero(qd.f32, 3)
        if qd.static(terms.inertia):  # noqa: SIM102 - a compile-time branch around a run-time one
            if not kinematic:
                force = mass * (inertia_target[i_p, i_b] - pos[i_p, i_b]) / (dt * dt)
                if qd.static(separate_gravity):
                    force += mass * qd.cast(gravity[i_b], qd.f32)
        for j in range(elements.incidence_offsets[i_p], elements.incidence_offsets[i_p + 1]):
            force = force + buffers.slot[elements.incidence_slots[j], i_b]
        if qd.static(terms.body_contact):
            force = force + buffers.body_contact[i_p, i_b]
        if qd.static(terms.self_contact):
            force = force + buffers.self_contact[i_p, i_b]
        if qd.static(terms.mask_kinematic):  # noqa: SIM102 - a compile-time branch around a run-time one
            if kinematic:
                force = qd.Vector.zero(qd.f32, 3)
        buffers.force[i_p, i_b] = force


@qd.kernel(fastcache=True)
def kernel_nedo_forces(
    sizes: qd.template(),
    terms: qd.template(),
    dt: qd.f32,
    pos: qd.Tensor,
    pos_prev: qd.Tensor,
    inertia_target: qd.Tensor,
    particles_info: NedoParticlesInfo,
    elements: NedoForceElements,
    buffers: NedoForceBuffers,
):
    """One force pass as its own launch: :func:`func_nedo_forces`."""
    func_nedo_forces(sizes, terms, dt, pos, pos_prev, inertia_target, particles_info, elements, buffers)


# ----------------------------------------------------------------------------------------------------------------
# Host side
# ----------------------------------------------------------------------------------------------------------------


class NedoForcePass:
    """The force pass of one scene's model over ``n_envs`` environments: its element arrays, its buffers and its launch.

    Args:
        model: The scene's host model.
        n_envs: Number of environments (at least 1).
        body_contact: Allocate ``buffers.body_contact``, which a body-particle contact module fills before each pass.
        self_contact: Allocate ``buffers.self_contact``, which the self-contact module fills before each pass.
    """

    def __init__(
        self,
        model: NedoModel,
        n_envs: int,
        *,
        body_contact: bool = False,
        self_contact: bool = False,
        standalone: bool = False,
    ):
        if n_envs < 1:
            raise ValueError(f"NedoForcePass needs n_envs >= 1, got {n_envs}.")
        self.model = model
        self.has_body_contact = body_contact
        self.has_self_contact = self_contact
        self.default_terms = ForceTerms(body_contact=body_contact, self_contact=self_contact)
        material = model.tet_materials[model.tet_force]
        self.sizes = ForceSizes(
            standalone_tets=bool(
                standalone
                and len(material)
                and not material[:, 2].any()
                and np.all(material[:, 0] + material[:, 1] > 1e-6)
            ),
            particles=model.particle_count,
            envs=n_envs,
            tris=len(model.tri_force),
            edges=len(model.edge_force),
            tets=len(model.tet_force),
            springs=len(model.spring_force),
            tri_slot_base=model.tri_slot_base,
            edge_slot_base=model.edge_slot_base,
            tet_slot_base=model.tet_slot_base,
            spring_slot_base=model.spring_slot_base,
        )
        self.elements = NedoForceElements(
            sizes={
                "particles": model.particle_count,
                "force_tris": self.sizes.tris,
                "force_edges": self.sizes.edges,
                "force_tets": self.sizes.tets,
                "force_springs": self.sizes.springs,
                "force_slots": model.slot_count,
            }
        )
        self.buffers = NedoForceBuffers(
            sizes={"particles": model.particle_count, "envs": n_envs, "force_slots": model.slot_count},
            env_first=False,
            unused={NedoForceBuffers.body_contact: not body_contact, NedoForceBuffers.self_contact: not self_contact},
        )
        self._fill_elements()

    def _fill_elements(self) -> None:
        model, elements = self.model, self.elements

        def put(array, values: np.ndarray) -> None:
            # A size of 0 allocates one placeholder row, which no loop reads
            if len(values):
                array.from_numpy(np.ascontiguousarray(values))

        tri = model.tri_force
        put(elements.tri_vertices, model.tri_indices[tri])
        put(elements.tri_pose, model.tri_poses[tri])
        put(elements.tri_area, model.tri_areas[tri])
        put(elements.tri_material, model.tri_materials[tri])
        edge = model.edge_force
        put(elements.edge_vertices, model.edge_indices[edge])
        put(elements.edge_rest_angle, model.edge_rest_angle[edge])
        put(elements.edge_rest_length, model.edge_rest_length[edge])
        put(elements.edge_material, model.edge_bending_properties[edge])
        tet = model.tet_force
        put(elements.tet_vertices, model.tet_indices[tet])
        if self.sizes.standalone_tets:
            # Subtract FP32 rest coordinates before promoting for the determinant
            # and inverse. Recovering volume from a rounded inverse loses precision.
            corners = model.particle_q[model.tet_indices[tet]]
            dm = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1).astype(np.float64)
            put(elements.tet_volume, np.linalg.det(dm).astype(np.float32) / np.float32(6))
            put(elements.tet_pose, np.linalg.inv(dm).astype(np.float32))
        else:
            put(elements.tet_pose, model.tet_poses[tet])
        put(elements.tet_material, model.tet_materials[tet])
        spring = model.spring_force
        put(elements.spring_vertices, model.spring_indices[spring])
        put(elements.spring_rest_length, model.spring_rest_length[spring])
        put(elements.spring_stiffness, model.spring_stiffness[spring])
        put(elements.spring_damping, model.spring_damping[spring])
        put(elements.incidence_offsets, model.incidence_offsets)
        put(elements.incidence_slots, model.incidence_slots)

    @property
    def force(self) -> qd.Tensor:
        """(P, B) vec3: the result of the last :meth:`evaluate`."""
        return self.buffers.force

    def evaluate(
        self,
        pos: qd.Tensor,
        pos_prev: qd.Tensor,
        inertia_target: qd.Tensor,
        particles_info: NedoParticlesInfo,
        dt: float,
        terms: ForceTerms | None = None,
    ) -> None:
        """Write the force of every particle and environment into :attr:`force`.

        Args:
            pos: (P, B) vec3 f32, the iterate ``x``.
            pos_prev: (P, B) vec3 f32, the positions at the start of the step (Newton's ``particle_q_prev``), which the
                damping terms read.
            inertia_target: (P, B) vec3 f32, the inertial target ``y``.
            particles_info: The particles' mass and flags (the solver's ``nedo_info.particles``).
            dt: Duration of the NeDO step [s].
            terms: The terms to sum; None sums every term the pass was built with, and the mask.
        """
        terms = self.default_terms if terms is None else terms
        if (terms.body_contact and not self.has_body_contact) or (terms.self_contact and not self.has_self_contact):
            raise ValueError(
                f"The force terms ask for body_contact={terms.body_contact}, self_contact={terms.self_contact}, but "
                f"this NedoForcePass was built with body_contact={self.has_body_contact}, "
                f"self_contact={self.has_self_contact}: its contact buffers are placeholders that nothing fills.\n"
                f"Fix: build it with the contact terms the scene has, NedoForcePass(model, n_envs, "
                f"body_contact={terms.body_contact or self.has_body_contact}, "
                f"self_contact={terms.self_contact or self.has_self_contact})."
            )
        # Evaluate the diagnostic force pass in the documented reduction order.
        # Otherwise a fast-math compiler can reassociate the contact additions.
        from eden.engine.solvers.nedo.collision.self_contact import without_fast_math

        with without_fast_math():
            kernel_nedo_forces(
                self.sizes,
                terms,
                float(np.float32(dt)),
                pos,
                pos_prev,
                inertia_target,
                particles_info,
                self.elements,
                self.buffers,
            )
