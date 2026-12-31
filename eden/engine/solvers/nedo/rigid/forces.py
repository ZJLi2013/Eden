"""The rigid objective of a NeDO step: the body start (P3), the body forces but contact (P7), the body finalize (P9).

A port to quadrants of what ``SolverNeDO`` of newton-neural PR 8 computes for its bodies (spec 12.2 and 12.3), for
``B`` environments in one launch per phase:

- **P3, the step start** (:func:`func_nedo_rigid_start`). The pose and velocity of the step start are saved
  (``_body_q_start``, ``_body_qd_start``); the forward step of ``SolverVBD`` (``forward_step_rigid_bodies``,
  ``NW/rk:4059-4135``) integrates each free body with the full gravity and the external wrench, which gives the
  inertial target ``inertia_q`` and overwrites the velocity; then the iterate starts where ``initialization`` puts it:
  ``"inertia-adaptive"`` integrates from the step start with gravity times the body's adaptive scale
  (``set_adaptive_body_start``, ``PR/K:1266-1301``), ``"inertia-velocity-only"`` with no gravity and no wrench, and
  ``"inertia-full"`` keeps the forward step. A body with zero effective inverse mass keeps its pose and is its own
  target. The same launch unwraps the angle of every revolute joint against the last step's (``joint_angle_prev``,
  ``step_joint_C0_lambda_rho``, ``NW/rk:4440-4464``), which revolute drives and limits read.
- **P7, the force pass** (:func:`func_nedo_rigid_forces`): minus the gradient of the body terms of the objective at the
  iterate, world frame, torque about the centre of mass:

  1. the inertia ``m (com* - com) / dt^2`` and ``R I (axis angle of q^-1 q*) / dt^2`` (``PR/K:182-215``), 0 on a
     body with zero effective inverse mass;
  2. the joints in VBD's plain penalty form (``evaluate_joint_force_hessian``, ``NW/rk:2967-3820``, as
     ``accumulate_joint_force`` of ``PR/K:218-324`` calls it): every row soft, every multiplier and ``C0`` zero, the
     row stiffness ``joints.material_k`` and damping ``joints.penalty_kd``. BALL has the linear row; FIXED the linear
     and the angular row; REVOLUTE and PRISMATIC both and the drive or limit of their DOF (the legacy rule: a limit
     acts outside the range, else the drive). FREE contributes nothing;
  3. the distance joints (``accumulate_distance_joint_force``, ``PR/K:327-400``) with the scalar stiffness and damping
     of the linear joint rows (:class:`NedoRigidForceParams`);
  4. the body side of the contacts, which other modules reduce per body (see "Contact forces");
  5. the kinematic mask: the force and torque of a body with zero effective inverse mass is 0.

- **P9, the finalize** (:func:`func_nedo_rigid_finalize`): with ``"inertia-adaptive"`` the adaptive scale of the next
  step, the share of gravity the centre of mass followed in this step (``update_body_adaptive_scale``,
  ``PR/K:1331-1356``); then the velocity of every body, kinematic ones included, from its motion over the step
  (``update_body_velocity``, ``NW/rk:7407-7470``), and ``q_prev = q``.

The functions follow the PR's and Newton's Warp code operation by operation (Warp's ``quat_rotate``, ``mul``,
``normalize`` and column-wise matrix-vector products), so that without fast math the start, the inertia force and the
finalize repeat the PR's CPU float32 recording bit for bit. Warp's matrix-matrix product uses fused multiply-adds, which
quadrants has no way to request, so the angular joint rows (``J = R_wp R_align Jr^-T``) differ from the PR's in the last
bits.

Layout and order
----------------
The bodies' arrays are the S3.2 structs of :mod:`eden.engine.solvers.nedo.data`: :class:`NedoBodies` (state, the
iterate is ``q``), :class:`NedoBodiesInfo` and :class:`NedoJointsInfo`. Poses are 7-vectors
``(px, py, pz, qw, qx, qy, qz)`` using Eden's canonical ``(w, x, y, z)`` quaternion order; velocities and wrenches are ``(linear, angular)`` in the world frame, the linear
velocity that of the centre of mass and the torque about it. Every per-environment array has the environment last.

The force pass is two loops: one thread per (joint, environment) writes the wrench of the joint on its child into
slot ``2 j`` and on its parent into slot ``2 j + 1`` of ``buffers.joint_force`` / ``joint_torque`` (zeros for a joint
that gives none); then one thread per (body, environment) sums its inertia, its slots in the order of
``bodies_info.joint_ptr`` / ``joint_entry`` (joint order; the joints first, then the distance joints, the PR's order of
launches), the contact buffers, and applies the mask. No float atomic is used, and every sum runs in a fixed order, so
a rerun gives the same bits and environment ``b`` alone gives the bits it gives in a batch. On the CPU this is the order
in which the PR's atomic adds land, since Warp runs the threads of a launch in sequence.

Every loop is bounded by :class:`RigidForceSizes`, so each is one launch of the size it needs, and a scene with no
joint (``sizes.joints == 0``) or no revolute joint launches no joint loop of that kind.

Contact forces
--------------
The contact modules write the body side of their forces into four buffers of the pass, ``rigid.buffers`` (a
:class:`NedoRigidForceBuffers`), before each force pass:

=================================================  ============================  ======================================
Buffers                                            Written by                    Allocated when the pass is built with
=================================================  ============================  ======================================
``soft_contact_force``, ``soft_contact_torque``    the body-particle contact     ``soft_contact=True``
``body_contact_force``, ``body_contact_torque``    the body-body contact         ``body_contact=True``
=================================================  ============================  ======================================

Each is ``qd.types.vector(3, qd.f32)`` of shape ``(BODIES, B)``, indexed ``[i_body, i_b]``: the force [N] in the
world frame and the torque [N m] about the body's centre of mass, also in the world frame. A module assigns every
entry, 0 for a body it does not touch, so nothing from the last iteration remains. It reduces its own records per body
in a fixed order, with no float atomic. A buffer the pass was built without is a placeholder that nothing reads.

The pass then sums, per body and environment, in this order: the inertia, the joint slots in the order of
``joint_entry`` (the joints, then the distance joints), ``soft_contact_*``, ``body_contact_*``. The order of the two
contacts is the PR's (``PR/solver:944-993``). The kinematic mask applies once, to the total. The totals are
``rigid.force`` / ``rigid.torque`` (``buffers.force`` / ``torque``, of the same type and shape), assigned, not added
to, which the rigid optimizer reads.

State the step relies on
------------------------
Newton rebaselines ``body_q_prev`` to the step-start pose, and re-anchors the revolute winding to the rest angle, in
the worlds flagged by construction or ``reset`` (``_rigid_pose_rebaseline_mask``). Here no flag exists: whoever writes
a pose outside a step (the fill at build, ``reset``, a setter) writes ``q_prev = q`` and, at a reset,
``joint_angle_prev = rest_angle``, which gives the same start.

Use::

    rigid = NedoRigidForcePass.from_model(
        rigid_model, n_envs, distance_ke=options.rigid_joint_linear_ke, distance_kd=options.rigid_joint_linear_kd,
        soft_contact=True, body_contact=True,
    )
    solver.register_struct("rigid_forces", rigid.buffers)     # in NedoStepper.build
    rigid.start(bodies, bodies_info, joints, dt, gravity)       # P3
    ...                                                          # contact modules write rigid.buffers.*_contact_*
    rigid.evaluate(bodies, bodies_info, joints, dt)             # P7, once per iteration
    rigid.force, rigid.torque                                    # (BODIES, B) vec3, what the rigid optimizer reads
    rigid.finalize(bodies, bodies_info, dt, gravity)            # P9
"""

import math

import numpy as np
import quadrants as qd
from genesis.utils.data import ENVS, Config, Data, DataKind, field

from eden.engine.solvers.nedo.data import BODIES, JOINTS, NedoBodies, NedoBodiesInfo, NedoJointsInfo
from eden.engine.solvers.nedo.optimizer import INITIALIZATIONS
from eden.engine.solvers.nedo.rigid.geom import func_cross as func_rb_cross
from eden.engine.solvers.nedo.rigid.geom import func_dot as func_rb_dot
from eden.engine.solvers.nedo.rigid.geom import func_identity_tf
from eden.engine.solvers.nedo.rigid.geom import func_joint_frame as func_rb_tf_mul
from eden.engine.solvers.nedo.rigid.geom import func_normalize as func_rb_normalize
from eden.engine.solvers.nedo.rigid.geom import func_quat_inverse as func_rb_quat_inverse
from eden.engine.solvers.nedo.rigid.geom import func_quat_mul as func_rb_quat_mul
from eden.engine.solvers.nedo.rigid.geom import func_quat_normalize as func_rb_quat_normalize
from eden.engine.solvers.nedo.rigid.geom import func_quat_rotate as func_rb_quat_rotate
from eden.engine.solvers.nedo.rigid.geom import func_quat_rotate_inv as func_rb_quat_rotate_inv
from eden.engine.solvers.nedo.rigid.geom import func_quat_to_matrix as func_rb_quat_to_matrix
from eden.engine.solvers.nedo.rigid.geom import func_quat_to_rotvec as func_rb_quat_to_rotvec
from eden.engine.solvers.nedo.rigid.geom import func_tf_point as func_rb_tf_point
from eden.engine.solvers.nedo.rigid.geom import func_tf_pos as func_rb_pos
from eden.engine.solvers.nedo.rigid.geom import func_tf_pose as func_rb_pose
from eden.engine.solvers.nedo.rigid.geom import func_tf_quat as func_rb_quat
from eden.engine.solvers.nedo.rigid.geom import func_vec_to_skew as func_rb_skew
from eden.engine.solvers.nedo.rigid.model import (
    JOINT_BALL,
    JOINT_DISTANCE,
    JOINT_FIXED,
    JOINT_LIMIT_NONE,
    JOINT_PRISMATIC,
    JOINT_REVOLUTE,
    NedoRigidModel,
)

#: The wrench slots of the joints: slot ``2 j`` is joint ``j``'s wrench on its child, ``2 j + 1`` on its parent.
JOINT_SIDES = 2 * JOINTS

#: Legacy drive/limit modes of ``resolve_drive_limit_mode`` (``NW/rk:2465``).
_MODE_NONE = 0
_MODE_DRIVE = 1
_MODE_LIMIT_LOWER = 2
_MODE_LIMIT_UPPER = 3


# ----------------------------------------------------------------------------------------------------------------
# Structs and configs
# ----------------------------------------------------------------------------------------------------------------


class NedoRigidForceBuffers(Data, kind=DataKind.SCRATCH):
    """
    What the body force pass writes and the per-body contact wrenches it adds, per environment.

    `joint_force` / `joint_torque` hold the wrench of every joint on each of its two bodies (slot ``2 j`` its child,
    ``2 j + 1`` its parent). `force` / `torque` are the pass's result, what the rigid optimizer reads. The contact
    buffers are written by the contact modules before the pass (module docstring, "Contact forces"); placeholders
    unless enabled.
    """

    joint_force: qd.Tensor = field((qd.f32, 3), shape=(JOINT_SIDES, ENVS))
    joint_torque: qd.Tensor = field((qd.f32, 3), shape=(JOINT_SIDES, ENVS))
    force: qd.Tensor = field((qd.f32, 3), shape=(BODIES, ENVS))
    torque: qd.Tensor = field((qd.f32, 3), shape=(BODIES, ENVS))
    soft_contact_force: qd.Tensor = field((qd.f32, 3), shape=(BODIES, ENVS))
    soft_contact_torque: qd.Tensor = field((qd.f32, 3), shape=(BODIES, ENVS))
    body_contact_force: qd.Tensor = field((qd.f32, 3), shape=(BODIES, ENVS))
    body_contact_torque: qd.Tensor = field((qd.f32, 3), shape=(BODIES, ENVS))


class NedoRigidForceParams(Data, kind=DataKind.INFO):
    """
    Scalars of the body force pass: `distance_ke` [N/m] and `distance_kd` [N s/m], the stiffness and damping of the
    distance joints, which are the solver's linear joint values (``rigid_joint_linear_ke`` / ``_kd``).
    """

    distance_ke: qd.Tensor = field(qd.f32, shape=())
    distance_kd: qd.Tensor = field(qd.f32, shape=())


class RigidForceSizes(Config):
    """Compile-time constants of the body kernels: the loop bounds, whether a revolute or a distance joint exists, and
    Newton's joint type codes. Kernels read constants from here, never from module globals, so that they enter the key
    of the compiled kernel.
    """

    bodies: int
    envs: int
    joints: int
    has_revolute: bool
    has_distance: bool
    prismatic: int = JOINT_PRISMATIC
    revolute: int = JOINT_REVOLUTE
    ball: int = JOINT_BALL
    fixed: int = JOINT_FIXED
    distance: int = JOINT_DISTANCE


class RigidForceTerms(Config):
    """Which terms the body force pass sums. The default is the PR's body force pass without contact.

    A term switched off contributes nothing. ``soft_contact`` / ``body_contact`` add the contact buffers, which the
    :class:`NedoRigidForcePass` must have been built with. ``mask_kinematic=False`` keeps the joint and contact wrenches
    of kinematic bodies, as the PR's per-term recordings hold them.
    """

    inertia: bool = True
    joint: bool = True
    distance_joint: bool = True
    soft_contact: bool = False
    body_contact: bool = False
    mask_kinematic: bool = True


# ----------------------------------------------------------------------------------------------------------------
# Matrix and rotation operations (vector, quaternion and transform ops are imported from rigid.geom).
# Every float literal is wrapped in qd.f32: a bare literal takes Genesis' precision, and at precision 64 it would
# promote the arithmetic around it to float64.
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_rb_mat_vec(m, v):
    """Warp's ``mat33 * vec3``: the columns of ``m`` weighted by ``v``, summed in column order."""
    out = qd.Vector.zero(qd.f32, 3)
    for i in qd.static(range(3)):
        out[i] = m[i, 0] * v[0] + m[i, 1] * v[1] + m[i, 2] * v[2]
    return out


@qd.func
def func_rb_mat_t_vec(m, v):
    """``transpose(m) * v``."""
    out = qd.Vector.zero(qd.f32, 3)
    for i in qd.static(range(3)):
        out[i] = m[0, i] * v[0] + m[1, i] * v[1] + m[2, i] * v[2]
    return out


@qd.func
def func_rb_mat_mul(a, b):
    """Warp's ``mat33 * mat33``, its sums in the same order (Warp fuses each product into its sum, which this does
    not).
    """
    out = qd.Matrix.zero(qd.f32, 3, 3)
    for i in qd.static(range(3)):
        for j in qd.static(range(3)):
            out[i, j] = a[i, 0] * b[0, j] + a[i, 1] * b[1, j] + a[i, 2] * b[2, j]
    return out


@qd.func
def func_rb_identity_minus_outer(a):
    """``I - a a^T``."""
    out = qd.Matrix.zero(qd.f32, 3, 3)
    for i in qd.static(range(3)):
        for j in qd.static(range(3)):
            out[i, j] = qd.f32(1.0 if i == j else 0.0) - a[i] * a[j]
    return out


@qd.func
def func_rb_velocity_unit(q):
    """Normalize in Newton's xyzw summation order even though the state is wxyz."""
    length = qd.sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3] + q[0] * q[0])
    unit = qd.Vector([1.0, 0.0, 0.0, 0.0], dt=qd.f32)
    if length > 0.0:
        unit = q * (qd.f32(1.0) / length)
    return unit


@qd.func
def func_rb_quat_velocity(q_now, q_prev, dt):
    """Newton's ``quat_velocity`` (``NW/math/spatial.py:179-207``): the angular velocity [rad/s] of the normalized
    shortest arc from ``q_prev`` to ``q_now`` over ``dt``, world frame.
    """
    q1 = func_rb_velocity_unit(q_now)
    q0 = func_rb_velocity_unit(q_prev)
    if q1.dot(q0) < qd.f32(0.0):
        q0 = -q0
    # Subtract the two scalar-vector terms first, as in Warp. Reassociating
    # this product loses precision when consecutive poses are nearly identical.
    dq = func_rb_velocity_unit(func_rb_relative_product(q1, func_rb_quat_inverse(q0)))
    return func_rb_quat_to_rotvec(dq) / dt


@qd.func
def func_rb_relative_product(a, b):
    """Warp's Hamilton product order for nearly cancelling relative rotations."""
    return qd.Vector(
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + b[0] * a[1] + a[2] * b[3] - b[2] * a[3],
            a[0] * b[2] + b[0] * a[2] + a[3] * b[1] - b[3] * a[1],
            a[0] * b[3] + b[0] * a[3] + a[1] * b[2] - b[1] * a[2],
        ],
        dt=qd.f32,
    )


@qd.func
def func_rb_kappa(q_wp, q_wc, q_wp_rest, q_wc_rest):
    """Newton's ``compute_kappa`` (``NW/rk:428-454``): the rotation vector of the rest-aligned relative rotation
    ``q_rel q_rel_rest^-1`` (hemisphere ``w >= 0``), and that rotation.
    """
    q_rel = func_rb_relative_product(func_rb_quat_inverse(q_wp), q_wc)
    q_rel_rest = func_rb_relative_product(func_rb_quat_inverse(q_wp_rest), q_wc_rest)
    q_align = func_rb_relative_product(q_rel, func_rb_quat_inverse(q_rel_rest))
    if q_align[0] < qd.f32(0.0):
        q_align = -q_align
    # Newton normalizes the axis before multiplying by the angle. A one-ulp
    # difference survives projection onto the locked axes of a free hinge and
    # is amplified by the angular penalty.
    v = qd.Vector([q_align[1], q_align[2], q_align[3]], dt=qd.f32)
    angle = qd.f32(2.0) * qd.atan2(qd.sqrt(v.norm_sqr()), q_align[0])
    return func_rb_normalize(v) * angle, q_align


@qd.func
def func_rb_kappa_and_jacobian(q_wp, q_wc, q_wp_rest, q_wc_rest):
    """Newton's ``compute_kappa_and_jacobian`` (``NW/rk:972-996``): ``kappa`` and ``J = R_wp R_align Jr^-T`` with the
    small-angle inverse right Jacobian ``Jr^-1 = I + K / 2 + K^2 / 12`` (``_USE_SMALL_ANGLE_APPROX``).
    """
    kappa, q_align = func_rb_kappa(q_wp, q_wc, q_wp_rest, q_wc_rest)
    skew = func_rb_skew(kappa)
    skew2 = func_rb_mat_mul(skew, skew)
    twelfth = qd.f32(1.0) / qd.f32(12.0)
    jr_inv = qd.Matrix.zero(qd.f32, 3, 3)
    for i in qd.static(range(3)):
        for j in qd.static(range(3)):
            jr_inv[i, j] = qd.f32(1.0 if i == j else 0.0) + qd.f32(0.5) * skew[i, j] + twelfth * skew2[i, j]
    r_wp = func_rb_quat_to_matrix(q_wp)
    r_align = func_rb_quat_to_matrix(q_align)
    jacobian = func_rb_mat_mul(r_wp, func_rb_mat_mul(r_align, jr_inv.transpose()))
    return kappa, jacobian


@qd.func
def func_rb_integrate(pose, vel, wrench, com, inertia, inv_mass, inv_inertia, gravity, dt):
    """Newton's ``integrate_rigid_body`` (``NW/solvers/solver.py:71-114``) with no angular damping: semi-implicit
    Euler of the centre of mass, the angular velocity with the gyroscopic torque in the body frame, and the rotation.
    Returns the new pose and velocity.
    """
    x0 = func_rb_pos(pose)
    r0 = func_rb_quat(pose)
    v0 = qd.Vector([vel[0], vel[1], vel[2]], dt=qd.f32)
    w0 = qd.Vector([vel[3], vel[4], vel[5]], dt=qd.f32)
    f0 = qd.Vector([wrench[0], wrench[1], wrench[2]], dt=qd.f32)
    t0 = qd.Vector([wrench[3], wrench[4], wrench[5]], dt=qd.f32)

    x_com = x0 + func_rb_quat_rotate(r0, com)
    nonzero = qd.select(inv_mass != 0.0, qd.f32(1.0), qd.f32(0.0))
    v1 = v0 + (f0 * inv_mass + gravity * nonzero) * dt
    x1 = x_com + v1 * dt

    wb = func_rb_quat_rotate_inv(r0, w0)
    tb = func_rb_quat_rotate_inv(r0, t0) - func_rb_cross(wb, func_rb_mat_vec(inertia, wb))
    w1 = func_rb_quat_rotate(r0, wb + func_rb_mat_vec(inv_inertia, tb) * dt)
    w1_quat = qd.Vector([qd.f32(0.0), w1[0], w1[1], w1[2]], dt=qd.f32)
    r1 = func_rb_quat_normalize(r0 + func_rb_quat_mul(w1_quat, r0) * qd.f32(0.5) * dt)
    w1 = w1 * (qd.f32(1.0) - qd.f32(0.0) * dt)

    new_pose = func_rb_pose(x1 - func_rb_quat_rotate(r1, com), r1)
    new_vel = qd.Vector([v1[0], v1[1], v1[2], w1[0], w1[1], w1[2]], dt=qd.f32)
    return new_pose, new_vel


# ----------------------------------------------------------------------------------------------------------------
# Joint rows (Newton's rigid_vbd_kernels.py, the plain penalty branch, forces only)
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_rb_linear_row(x_p, x_c, x_p_prev, x_c_prev, projector, k, kd, inv_dt):
    """``evaluate_linear_constraint_force_hessian`` (``NW/rk:1653-1731``) with no multiplier: the force
    ``k P C + kd P (C - C_prev) / dt`` on the parent, ``C = x_c - x_p``; the child takes the opposite.
    """
    c_vec = x_c - x_p
    f = k * func_rb_mat_vec(projector, c_vec)
    if kd > 0.0:
        c_prev = x_c_prev - x_p_prev
        f = f + kd * func_rb_mat_vec(projector, (c_vec - c_prev) * inv_dt)
    return f


@qd.func
def func_rb_angular_row(q_wp, q_wc, q_wp_prev, q_wc_prev, kappa, jacobian, projector, k, kd, dt):
    """``evaluate_angular_constraint_force_hessian`` (``NW/rk:1511-1581``) with no multiplier: the torque
    ``J (k P kappa + kd P kappa_dot)`` on the parent; the child takes the opposite.
    """
    f_local = k * func_rb_mat_vec(projector, kappa)
    if kd > 0.0:
        omega_p = func_rb_quat_velocity(q_wp, q_wp_prev, dt)
        omega_c = func_rb_quat_velocity(q_wc, q_wc_prev, dt)
        dkappa = func_rb_mat_t_vec(jacobian, omega_c - omega_p)
        f_local = f_local + kd * func_rb_mat_vec(projector, dkappa)
    return func_rb_mat_vec(jacobian, f_local)


@qd.func
def func_rb_unwrap_hinge_angle(angle, reference):
    """Newton's ``_unwrap_hinge_angle``: the angle equal to ``angle`` modulo ``2 pi`` nearest ``reference``
    (``wp.round`` rounds half away from zero).
    """
    two_pi = qd.f32(2.0) * qd.f32(math.pi)
    turns = (reference - angle) / two_pi
    rounded = qd.select(turns >= 0.0, qd.floor(turns + qd.f32(0.5)), qd.ceil(turns - qd.f32(0.5)))
    return angle + two_pi * rounded


@qd.func
def func_rb_drive_limit_active(i_dof, joints: NedoJointsInfo):
    """Whether a joint DOF has a passive load, a drive (``target_ke > 0`` or ``target_kd > 0``) or a limit (``limit_ke > 0`` and a
    finite bound), ``_drive_row_applies_force`` and ``_limit_row_exists`` (``NW/rk:2702-2726``).
    """
    max_val = qd.f32(JOINT_LIMIT_NONE)
    has_drive = joints.target_ke[i_dof] > 0.0 or joints.target_kd[i_dof] > 0.0
    has_limits = joints.limit_ke[i_dof] > 0.0 and (
        joints.limit_lower[i_dof] > -max_val or joints.limit_upper[i_dof] < max_val
    )
    passive = joints.passive[i_dof]
    return has_drive or has_limits or passive[0] > 0.0 or passive[1] > 0.0 or passive[2] > 0.0


@qd.func
def func_rb_start_velocity(bodies: NedoBodies, body, i_b, lever):
    """Step-start linear velocity of an anchor and angular velocity of its body, both in world axes."""
    v = qd.Vector.zero(qd.f32, 3)
    w = qd.Vector.zero(qd.f32, 3)
    if body >= 0:
        vel = bodies.qd_start[body, i_b]
        w = qd.Vector([vel[3], vel[4], vel[5]], dt=qd.f32)
        v = qd.Vector([vel[0], vel[1], vel[2]], dt=qd.f32) + func_rb_cross(w, lever)
    return v, w


@qd.func
def func_rb_drive_limit(q, rate, start_rate, target_pos, target_vel, i_dof, penalty_k, inv_dt, joints: NedoJointsInfo):
    """The legacy drive or limit of one joint DOF (``_load_joint_axis_drive_limit`` and ``_eval_joint_axis_drive_limit``
    with ``use_compliant_alm = 0``, ``NW/rk:2465-2590`` and ``2764-2850``): the scalar load ``f`` and its stiffness
    ``h``, both 0 when neither acts.

    The limit acts when the coordinate ``q`` is outside ``[lower, upper]``, with ``limit_ke > 0`` and a finite bound;
    otherwise the drive acts when ``target_ke > 0`` or ``target_kd > 0``, toward the target clamped into the limits.
    Each stiffness is capped by the row's penalty stiffness ``penalty_k``.
    """
    max_val = qd.f32(JOINT_LIMIT_NONE)
    material_drive_ke = joints.target_ke[i_dof]
    material_limit_ke = joints.limit_ke[i_dof]
    drive_kd = joints.target_kd[i_dof]
    limit_kd = joints.limit_kd[i_dof]
    lower = joints.limit_lower[i_dof]
    upper = joints.limit_upper[i_dof]
    drive_ke = qd.min(penalty_k, material_drive_ke)
    limit_ke = qd.min(penalty_k, material_limit_ke)
    has_drive = material_drive_ke > 0.0 or drive_kd > 0.0
    has_limits = material_limit_ke > 0.0 and (lower > -max_val or upper < max_val)

    mode = _MODE_NONE
    error = qd.f32(0.0)
    drive_target = target_pos
    if has_limits:
        drive_target = qd.max(qd.min(target_pos, upper), lower)
        if q < lower:
            mode = _MODE_LIMIT_LOWER
            error = q - lower
        elif q > upper:
            mode = _MODE_LIMIT_UPPER
            error = q - upper
    if mode == _MODE_NONE and has_drive:
        mode = _MODE_DRIVE
        error = q - drive_target

    f = qd.f32(0.0)
    h = qd.f32(0.0)
    if mode == _MODE_DRIVE:
        # Genesis' force range bounds the actuator effort on the child. This row returns
        # the opposite load on the parent. Passive joint stops below are independent of it.
        effort = -drive_ke * error + drive_kd * (target_vel - rate)
        bounds = joints.force_range[i_dof]
        f = -qd.math.clamp(effort, bounds[0], bounds[1])
        h = drive_ke + drive_kd * inv_dt
    elif mode != _MODE_NONE:
        f = limit_ke * error + limit_kd * rate
        h = limit_ke + limit_kd * inv_dt
    # Spring equilibrium can differ from the hinge reference. Rotor inertia resists acceleration,
    # including during braking. Neither load is clipped by the actuator or displaced by a stop.
    stiffness, damping, armature = joints.passive[i_dof]
    f += stiffness * (q - joints.spring_ref[i_dof]) + damping * rate + armature * (rate - start_rate) * inv_dt
    h += stiffness + (damping + armature * inv_dt) * inv_dt
    return f, h


@qd.func
def func_rb_distance_beyond_range(length, lower, upper):
    """``distance_beyond_range`` (``PR/K:327-336``): the distance [m] of ``length`` beyond ``[lower, upper]``, 0
    inside; a negative bound is no bound on that side.
    """
    nearest = length
    if upper >= 0.0:
        nearest = qd.min(nearest, upper)
    return length - qd.max(nearest, lower)


@qd.func
def func_rb_joint_wrenches(
    sizes: qd.template(),
    terms: qd.template(),
    j,
    i_b,
    dt,
    distance_ke,
    distance_kd,
    bodies: NedoBodies,
    bodies_info: NedoBodiesInfo,
    joints: NedoJointsInfo,
):
    """The wrench of joint ``j`` on its child and on its parent in environment ``i_b``: ``(force_child, torque_child,
    force_parent, torque_parent)``, world frame, torques about the centres of mass. Zero for a disabled joint, a FREE
    joint, or a joint whose term is off; the parent's is zero when the parent is the world (-1).

    BALL, FIXED, REVOLUTE and PRISMATIC are ``evaluate_joint_force_hessian`` (``NW/rk:2967-3820``) in the plain penalty
    form, called once per side as ``accumulate_joint_force`` does: each side's force and torque summed in Newton's
    order. DISTANCE is ``accumulate_distance_joint_force`` (``PR/K:339-400``).
    """
    zero = qd.Vector.zero(qd.f32, 3)
    force_c = zero
    torque_c = zero
    force_p = zero
    torque_p = zero

    jt = joints.type[j]
    parent = joints.parent[j]
    child = joints.child[j]
    is_penalty = jt == sizes.ball or jt == sizes.fixed or jt == sizes.revolute or jt == sizes.prismatic
    is_distance = jt == sizes.distance
    evaluate = False
    if qd.static(terms.joint):
        evaluate = evaluate or is_penalty
    if qd.static(terms.distance_joint and sizes.has_distance):
        evaluate = evaluate or is_distance

    if joints.enabled[j] != 0 and evaluate:
        inv_dt = qd.f32(1.0) / dt
        identity = func_identity_tf()
        x_pj = joints.X_p[j]
        x_cj = joints.X_c[j]
        parent_pose = identity
        parent_pose_prev = identity
        parent_com = zero
        if parent >= 0:
            parent_pose = bodies.q[parent, i_b]
            parent_pose_prev = bodies.q_prev[parent, i_b]
            parent_com = bodies_info.com[parent]
        child_pose = bodies.q[child, i_b]
        child_pose_prev = bodies.q_prev[child, i_b]
        child_com = bodies_info.com[child]

        if is_distance:
            # PR/K:376-400: the anchors' distance beyond the range, a spring and a damper along their offset
            anchor_parent_local = func_rb_pos(x_pj)
            anchor_parent = anchor_parent_local
            anchor_parent_prev = anchor_parent_local
            if parent >= 0:
                anchor_parent = func_rb_tf_point(parent_pose, anchor_parent_local)
                anchor_parent_prev = func_rb_tf_point(parent_pose_prev, anchor_parent_local)
            anchor_child_local = func_rb_pos(x_cj)
            anchor_child = func_rb_tf_point(child_pose, anchor_child_local)
            anchor_child_prev = func_rb_tf_point(child_pose_prev, anchor_child_local)
            i_dof = joints.qd_start[j]
            lower = joints.limit_lower[i_dof]
            upper = joints.limit_upper[i_dof]
            offset = anchor_child - anchor_parent
            length = qd.sqrt(func_rb_dot(offset, offset) + qd.f32(1.0e-24))
            beyond = func_rb_distance_beyond_range(length, lower, upper)
            if beyond != 0.0:
                load = distance_ke * beyond
                if distance_kd > 0.0:
                    offset_prev = anchor_child_prev - anchor_parent_prev
                    length_prev = qd.sqrt(func_rb_dot(offset_prev, offset_prev) + qd.f32(1.0e-24))
                    beyond_prev = func_rb_distance_beyond_range(length_prev, lower, upper)
                    load = load + distance_kd / dt * (beyond - beyond_prev)
                force = load * offset / length
                if parent >= 0:
                    force_p = force
                    lever = anchor_parent - func_rb_tf_point(parent_pose, parent_com)
                    torque_p = func_rb_cross(lever, force)
                force_c = -force
                lever = anchor_child - func_rb_tf_point(child_pose, child_com)
                torque_c = func_rb_cross(lever, -force)
        else:
            x_wp = func_rb_tf_mul(parent_pose, x_pj)
            x_wc = func_rb_tf_mul(child_pose, x_cj)
            x_wp_prev = func_rb_tf_mul(parent_pose_prev, x_pj)
            x_wc_prev = func_rb_tf_mul(child_pose_prev, x_cj)
            q_wp = func_rb_quat(x_wp)
            q_wc = func_rb_quat(x_wc)
            q_wp_prev = func_rb_quat(x_wp_prev)
            q_wc_prev = func_rb_quat(x_wc_prev)
            x_p = func_rb_pos(x_wp)
            x_c = func_rb_pos(x_wc)
            x_p_prev = func_rb_pos(x_wp_prev)
            x_c_prev = func_rb_pos(x_wc_prev)
            r_p = x_p - func_rb_tf_point(parent_pose, parent_com)
            r_c = x_c - func_rb_tf_point(child_pose, child_com)
            c_start = joints.constraint_start[j]
            i_dof = joints.qd_start[j]
            # Quadrants can evaluate both sides of a boolean expression. A trailing fixed joint's
            # qd_start is one past the end of the drive and limit arrays.
            drive_or_limit = False
            start_rate = qd.f32(0.0)
            if jt == sizes.revolute or jt == sizes.prismatic:
                drive_or_limit = func_rb_drive_limit_active(i_dof, joints)
                if joints.passive[i_dof][2] > 0.0:
                    rp0 = x_p_prev - func_rb_tf_point(parent_pose_prev, parent_com)
                    rc0 = x_c_prev - func_rb_tf_point(child_pose_prev, child_com)
                    vp, wp = func_rb_start_velocity(bodies, parent, i_b, rp0)
                    vc, wc = func_rb_start_velocity(bodies, child, i_b, rc0)
                    axis0 = func_rb_quat_rotate(q_wp_prev, joints.axis[i_dof])
                    if jt == sizes.revolute:
                        start_rate = func_rb_dot(wc - wp, axis0)
                    else:
                        start_rate = func_rb_dot(vc - vp, axis0)
            unit = qd.Matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dt=qd.f32)

            # The linear row (NW/rk:1653-1731): the parent takes f, the child -f, each with the torque r x f
            projector_lin = unit
            if jt == sizes.prismatic:
                axis_w = func_rb_normalize(func_rb_quat_rotate(q_wp, joints.axis[i_dof]))
                projector_lin = func_rb_identity_minus_outer(axis_w)
            k_lin = joints.material_k[c_start]
            if k_lin > 0.0:
                f_att = func_rb_linear_row(
                    x_p, x_c, x_p_prev, x_c_prev, projector_lin, k_lin, joints.penalty_kd[c_start], inv_dt
                )
                force_p = f_att
                torque_p = func_rb_cross(r_p, f_att)
                force_c = -f_att
                torque_c = func_rb_cross(r_c, -f_att)

            # The angular row (NW/rk:1511-1581) and, for REVOLUTE, the drive or limit of its angle: the torque on the
            # parent, which the child takes negated
            torque_ang = zero
            if jt != sizes.ball:
                k_ang = joints.material_k[c_start + 1]
                if k_ang > 0.0 or jt == sizes.revolute:
                    x_wp_rest = x_pj
                    if parent >= 0:
                        x_wp_rest = func_rb_tf_mul(bodies_info.q_rest[parent], x_pj)
                    x_wc_rest = func_rb_tf_mul(bodies_info.q_rest[child], x_cj)
                    kappa, jacobian = func_rb_kappa_and_jacobian(
                        q_wp, q_wc, func_rb_quat(x_wp_rest), func_rb_quat(x_wc_rest)
                    )
                    a = zero
                    projector_ang = unit
                    if jt == sizes.revolute:
                        a = func_rb_normalize(joints.axis[i_dof])
                        projector_ang = func_rb_identity_minus_outer(a)
                    if k_ang > 0.0:
                        torque_ang = func_rb_angular_row(
                            q_wp, q_wc, q_wp_prev, q_wc_prev, kappa, jacobian, projector_ang, k_ang,
                            joints.penalty_kd[c_start + 1], dt,
                        )  # fmt: skip
                    if jt == sizes.revolute and drive_or_limit:
                        theta = func_rb_dot(kappa, a)
                        theta_abs = func_rb_unwrap_hinge_angle(
                            theta + joints.rest_angle[i_dof], bodies.joint_angle_prev[i_dof, i_b]
                        )
                        omega_p = func_rb_quat_velocity(q_wp, q_wp_prev, dt)
                        omega_c = func_rb_quat_velocity(q_wc, q_wc_prev, dt)
                        rate = func_rb_dot(func_rb_mat_t_vec(jacobian, omega_c - omega_p), a)
                        f_scalar, h_scalar = func_rb_drive_limit(
                            theta_abs, rate, start_rate, bodies.joint_target_q[joints.q_start[j], i_b],
                            bodies.joint_target_qd[i_dof, i_b], i_dof, joints.material_k[c_start + 2], inv_dt, joints,
                        )  # fmt: skip
                        if h_scalar > 0.0:
                            torque_ang = torque_ang + f_scalar * func_rb_mat_vec(jacobian, a)

            # The drive or limit of a PRISMATIC joint's slide: a force at the anchors along the parent's axis
            if jt == sizes.prismatic and drive_or_limit:
                c_vec = x_c - x_p
                axis_w = func_rb_normalize(func_rb_quat_rotate(q_wp, joints.axis[i_dof]))
                along = func_rb_dot(c_vec, axis_w)
                rate = func_rb_dot((c_vec - (x_c_prev - x_p_prev)) * inv_dt, axis_w)
                f_scalar, h_scalar = func_rb_drive_limit(
                    along, rate, start_rate, bodies.joint_target_q[joints.q_start[j], i_b],
                    bodies.joint_target_qd[i_dof, i_b], i_dof, joints.material_k[c_start + 2], inv_dt, joints,
                )  # fmt: skip
                if h_scalar > 0.0:
                    f_drive = f_scalar * axis_w
                    force_p = force_p + f_drive
                    torque_p = torque_p + func_rb_cross(r_p, f_drive)
                    force_c = force_c + (-f_drive)
                    torque_c = torque_c + func_rb_cross(r_c, -f_drive)

            torque_p = torque_p + torque_ang
            torque_c = torque_c + (-torque_ang)
            if parent < 0:
                force_p = zero
                torque_p = zero
    return force_c, torque_c, force_p, torque_p


@qd.func
def func_rb_inertia_wrench(i_body, i_b, dt, bodies: NedoBodies, bodies_info: NedoBodiesInfo):
    """``evaluate_body_inertia_force`` (``PR/K:182-215``) of a body with nonzero effective inverse mass: ``m (com* -
    com) / dt^2`` and ``R(q) I (axis angle of q^-1 q*) / dt^2``, with ``w >= 0`` enforced on ``q^-1 q*``.
    """
    inv_dt2 = qd.f32(1.0) / (dt * dt)
    pose = bodies.q[i_body, i_b]
    target = bodies.inertia_q[i_body, i_b]
    com_local = bodies_info.com[i_body]
    rot = func_rb_quat(pose)
    rot_star = func_rb_quat(target)
    com = func_rb_pos(pose) + func_rb_quat_rotate(rot, com_local)
    com_star = func_rb_pos(target) + func_rb_quat_rotate(rot_star, com_local)
    force = (com_star - com) * (bodies_info.mass[i_body] * inv_dt2)
    q_delta = func_rb_quat_mul(func_rb_quat_inverse(rot), rot_star)
    if q_delta[0] < qd.f32(0.0):
        q_delta = -q_delta
    tau_body = func_rb_mat_vec(bodies_info.inertia[i_body], func_rb_quat_to_rotvec(q_delta) * inv_dt2)
    return force, func_rb_quat_rotate(rot, tau_body)


# ----------------------------------------------------------------------------------------------------------------
# The phases
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_nedo_rigid_start(
    sizes: qd.template(),
    initialization: qd.template(),
    dt: qd.template(),
    gravity: qd.template(),
    bodies: NedoBodies,
    bodies_info: NedoBodiesInfo,
    joints: NedoJointsInfo,
):
    """P3 of the bodies (module docstring): save the step start, the forward step into ``inertia_q`` and ``vel``, the
    start of the iterate into ``q``; then the unwrapped revolute angles into ``joint_angle_prev``.

    ``initialization`` is a value of ``optimizer.INITIALIZATIONS``, ``dt`` the 0-d float32 duration of the step and
    ``gravity`` the (B,) gravity in Genesis' precision (``NedoInfo.gravity``). Call it at the top level of a kernel: its
    loops must stay outermost.
    """
    for i_body, i_b in qd.ndrange(sizes.bodies, sizes.envs):
        pose = bodies.q[i_body, i_b]
        vel = bodies.vel[i_body, i_b]
        bodies.q_start[i_body, i_b] = pose
        bodies.qd_start[i_body, i_b] = vel
        inv_mass = bodies_info.inv_mass_effective[i_body]
        if inv_mass == 0.0:
            bodies.inertia_q[i_body, i_b] = pose
        else:
            step = dt[None]
            g = qd.cast(gravity[i_b], qd.f32)
            wrench = bodies.f[i_body, i_b]
            com = bodies_info.com[i_body]
            inertia = bodies_info.inertia[i_body]
            inv_inertia = bodies_info.inv_inertia_effective[i_body]
            # NW/rk:4059-4135: the inertial target, which also overwrites the pose and the velocity
            target, vel_target = func_rb_integrate(pose, vel, wrench, com, inertia, inv_mass, inv_inertia, g, step)
            bodies.inertia_q[i_body, i_b] = target
            bodies.vel[i_body, i_b] = vel_target
            start = target
            if qd.static(initialization == INITIALIZATIONS["inertia-adaptive"]):
                # PR/K:1266-1301: the free motion with gravity times the adaptive scale
                g_start = g * bodies.adaptive_scale[i_body, i_b]
                start, _vel = func_rb_integrate(pose, vel, wrench, com, inertia, inv_mass, inv_inertia, g_start, step)
            elif qd.static(initialization == INITIALIZATIONS["inertia-velocity-only"]):
                # PR/K:577-606: the free motion with no wrench and no gravity
                no_wrench = qd.Vector.zero(qd.f32, 6)
                no_gravity = qd.Vector.zero(qd.f32, 3)
                start, _vel = func_rb_integrate(
                    pose, vel, no_wrench, com, inertia, inv_mass, inv_inertia, no_gravity, step
                )
            bodies.q[i_body, i_b] = start

    if qd.static(sizes.has_revolute):
        # NW/rk:4440-4464: the hinge angle at the step start (a dynamic body's last pose, a kinematic body's
        # caller-set pose), unwrapped against the last step's
        for j, i_b in qd.ndrange(sizes.joints, sizes.envs):
            if joints.type[j] == sizes.revolute:
                parent = joints.parent[j]
                child = joints.child[j]
                x_wp = joints.X_p[j]
                x_wp_rest = x_wp
                if parent >= 0:
                    parent_pose = bodies.q_prev[parent, i_b]
                    if bodies_info.inv_mass_effective[parent] == 0.0:
                        parent_pose = bodies.q[parent, i_b]
                    x_wp = func_rb_tf_mul(parent_pose, x_wp)
                    x_wp_rest = func_rb_tf_mul(bodies_info.q_rest[parent], x_wp_rest)
                child_pose = bodies.q_prev[child, i_b]
                if bodies_info.inv_mass_effective[child] == 0.0:
                    child_pose = bodies.q[child, i_b]
                x_wc = func_rb_tf_mul(child_pose, joints.X_c[j])
                x_wc_rest = func_rb_tf_mul(bodies_info.q_rest[child], joints.X_c[j])
                kappa, _q_align = func_rb_kappa(
                    func_rb_quat(x_wp), func_rb_quat(x_wc), func_rb_quat(x_wp_rest), func_rb_quat(x_wc_rest)
                )
                i_dof = joints.qd_start[j]
                angle = func_rb_dot(kappa, func_rb_normalize(joints.axis[i_dof])) + joints.rest_angle[i_dof]
                bodies.joint_angle_prev[i_dof, i_b] = func_rb_unwrap_hinge_angle(
                    angle, bodies.joint_angle_prev[i_dof, i_b]
                )


@qd.func
def func_nedo_rigid_forces(
    sizes: qd.template(),
    terms: qd.template(),
    dt: qd.template(),
    params: NedoRigidForceParams,
    bodies: NedoBodies,
    bodies_info: NedoBodiesInfo,
    joints: NedoJointsInfo,
    buffers: NedoRigidForceBuffers,
):
    """P7 of the bodies, one force pass over every environment (module docstring): writes ``buffers.joint_*`` and
    ``buffers.force`` / ``torque``. ``dt`` is the 0-d float32 duration of the step. Call it at the top level of a
    kernel: its loops must stay outermost.
    """
    if qd.static(sizes.joints > 0 and (terms.joint or (terms.distance_joint and sizes.has_distance))):
        for j, i_b in qd.ndrange(sizes.joints, sizes.envs):
            force_c, torque_c, force_p, torque_p = func_rb_joint_wrenches(
                sizes, terms, j, i_b, dt[None], params.distance_ke[None], params.distance_kd[None], bodies,
                bodies_info, joints,
            )  # fmt: skip
            buffers.joint_force[2 * j, i_b] = force_c
            buffers.joint_torque[2 * j, i_b] = torque_c
            buffers.joint_force[2 * j + 1, i_b] = force_p
            buffers.joint_torque[2 * j + 1, i_b] = torque_p

    for i_body, i_b in qd.ndrange(sizes.bodies, sizes.envs):
        force = qd.Vector.zero(qd.f32, 3)
        torque = qd.Vector.zero(qd.f32, 3)
        kinematic = bodies_info.inv_mass_effective[i_body] == 0.0
        if qd.static(terms.inertia):  # noqa: SIM102 - a compile-time branch around a run-time one
            if not kinematic:
                force, torque = func_rb_inertia_wrench(i_body, i_b, dt[None], bodies, bodies_info)
        # The joints in joint order, then the distance joints: the PR's two launches, each adding in joint order
        if qd.static(sizes.joints > 0 and terms.joint):
            for i_e in range(bodies_info.joint_ptr[i_body], bodies_info.joint_ptr[i_body + 1]):
                slot = bodies_info.joint_entry[i_e]
                if joints.type[slot // 2] != sizes.distance:
                    force = force + buffers.joint_force[slot, i_b]
                    torque = torque + buffers.joint_torque[slot, i_b]
        if qd.static(sizes.has_distance and terms.distance_joint):
            for i_e in range(bodies_info.joint_ptr[i_body], bodies_info.joint_ptr[i_body + 1]):
                slot = bodies_info.joint_entry[i_e]
                if joints.type[slot // 2] == sizes.distance:
                    force = force + buffers.joint_force[slot, i_b]
                    torque = torque + buffers.joint_torque[slot, i_b]
        if qd.static(terms.soft_contact):
            force = force + buffers.soft_contact_force[i_body, i_b]
            torque = torque + buffers.soft_contact_torque[i_body, i_b]
        if qd.static(terms.body_contact):
            force = force + buffers.body_contact_force[i_body, i_b]
            torque = torque + buffers.body_contact_torque[i_body, i_b]
        if qd.static(terms.mask_kinematic):  # noqa: SIM102 - a compile-time branch around a run-time one
            if kinematic:
                force = qd.Vector.zero(qd.f32, 3)
                torque = qd.Vector.zero(qd.f32, 3)
        buffers.force[i_body, i_b] = force
        buffers.torque[i_body, i_b] = torque


@qd.func
def func_nedo_rigid_finalize(
    sizes: qd.template(),
    adaptive: qd.template(),
    dt: qd.template(),
    gravity: qd.template(),
    bodies: NedoBodies,
    bodies_info: NedoBodiesInfo,
):
    """P9 of the bodies (module docstring): with ``adaptive`` the adaptive scale of the next step, then the velocity
    of the step, and ``q_prev = q``. ``dt`` is the 0-d float32 duration of the step, ``gravity`` the (B,) gravity in
    Genesis' precision. Call it at the top level of a kernel: its loop must stay outermost.
    """
    for i_body, i_b in qd.ndrange(sizes.bodies, sizes.envs):
        step = dt[None]
        pose = bodies.q[i_body, i_b]
        pose_prev = bodies.q_prev[i_body, i_b]
        com_local = bodies_info.com[i_body]
        rot = func_rb_quat(pose)
        rot_prev = func_rb_quat(pose_prev)
        if qd.static(adaptive):
            # PR/K:1331-1356: the share of gravity the centre of mass followed, before the velocity is overwritten
            g = qd.cast(gravity[i_b], qd.f32)
            gg = func_rb_dot(g, g)
            scale = qd.f32(0.0)
            if gg != 0.0 and bodies_info.inv_mass_effective[i_body] != 0.0:
                com_start = func_rb_tf_point(pose_prev, com_local)
                com = func_rb_tf_point(pose, com_local)
                vel_new = (com - com_start) / step
                vel_start = bodies.qd_start[i_body, i_b]
                acceleration = (vel_new - qd.Vector([vel_start[0], vel_start[1], vel_start[2]], dt=qd.f32)) / step
                scale = qd.min(qd.max(func_rb_dot(acceleration, g) / gg, qd.f32(0.0)), qd.f32(1.0))
            bodies.adaptive_scale[i_body, i_b] = scale
        # NW/rk:7407-7470
        x_com = func_rb_pos(pose) + func_rb_quat_rotate(rot, com_local)
        x_com_prev = func_rb_pos(pose_prev) + func_rb_quat_rotate(rot_prev, com_local)
        v = (x_com - x_com_prev) / step
        omega = func_rb_quat_velocity(rot, rot_prev, step)
        bodies.vel[i_body, i_b] = qd.Vector([v[0], v[1], v[2], omega[0], omega[1], omega[2]], dt=qd.f32)
        bodies.q_prev[i_body, i_b] = pose


@qd.kernel(graph=True)
def kernel_nedo_rigid_start(
    sizes: qd.template(),
    initialization: qd.template(),
    dt: qd.Tensor,
    gravity: qd.Tensor,
    bodies: NedoBodies,
    bodies_info: NedoBodiesInfo,
    joints: NedoJointsInfo,
):
    """P3 as its own launch: :func:`func_nedo_rigid_start`."""
    func_nedo_rigid_start(sizes, initialization, dt, gravity, bodies, bodies_info, joints)


@qd.kernel(graph=True)
def kernel_nedo_rigid_forces(
    sizes: qd.template(),
    terms: qd.template(),
    dt: qd.Tensor,
    params: NedoRigidForceParams,
    bodies: NedoBodies,
    bodies_info: NedoBodiesInfo,
    joints: NedoJointsInfo,
    buffers: NedoRigidForceBuffers,
):
    """One body force pass as its own launch: :func:`func_nedo_rigid_forces`."""
    func_nedo_rigid_forces(sizes, terms, dt, params, bodies, bodies_info, joints, buffers)


@qd.kernel(fastcache=True)
def kernel_nedo_rigid_finalize(
    sizes: qd.template(),
    adaptive: qd.template(),
    dt: qd.Tensor,
    gravity: qd.Tensor,
    bodies: NedoBodies,
    bodies_info: NedoBodiesInfo,
):
    """P9 as its own launch: :func:`func_nedo_rigid_finalize`."""
    func_nedo_rigid_finalize(sizes, adaptive, dt, gravity, bodies, bodies_info)


# ----------------------------------------------------------------------------------------------------------------
# Host side
# ----------------------------------------------------------------------------------------------------------------


class NedoRigidForcePass:
    """The rigid objective of one scene's NeDO bodies over ``n_envs`` environments: its buffers, its scalars and the
    launches of P3, P7 and P9 (module docstring).

    Args:
        body_count: Number of NeDO bodies (at least 1: a scene with none builds no pass).
        joint_type: (J,) Newton's joint type of each joint.
        n_envs: Number of environments (at least 1).
        distance_ke: Stiffness [N/m] of the distance joints, ``NedoOptions.rigid_joint_linear_ke``.
        distance_kd: Damping [N s/m] of the distance joints, ``NedoOptions.rigid_joint_linear_kd``.
        initialization: Where the iterate starts: ``"inertia-adaptive"`` (the PR's default), ``"inertia-full"`` or
            ``"inertia-velocity-only"``.
        soft_contact: Allocate ``buffers.soft_contact_*``, which the body-particle contact fills before each pass.
        body_contact: Allocate ``buffers.body_contact_*``, which the body-body contact fills before each pass.
    """

    def __init__(
        self,
        body_count: int,
        joint_type: np.ndarray,
        n_envs: int,
        *,
        distance_ke: float,
        distance_kd: float,
        initialization: str = "inertia-adaptive",
        soft_contact: bool = False,
        body_contact: bool = False,
    ):
        if body_count < 1 or n_envs < 1:
            raise ValueError(
                f"NedoRigidForcePass needs body_count >= 1 and n_envs >= 1, got body_count={body_count}, "
                f"n_envs={n_envs}. A scene with no NeDO body builds no rigid force pass."
            )
        if initialization not in INITIALIZATIONS:
            raise ValueError(
                f"NedoRigidForcePass got initialization={initialization!r}; the choices are {sorted(INITIALIZATIONS)}."
            )
        joint_type = np.asarray(joint_type, dtype=np.int32)
        self.initialization = initialization
        self.has_soft_contact = soft_contact
        self.has_body_contact = body_contact
        self.default_terms = RigidForceTerms(soft_contact=soft_contact, body_contact=body_contact)
        self.sizes = RigidForceSizes(
            bodies=int(body_count),
            envs=int(n_envs),
            joints=len(joint_type),
            has_revolute=bool((joint_type == JOINT_REVOLUTE).any()),
            has_distance=bool((joint_type == JOINT_DISTANCE).any()),
        )
        self.buffers = NedoRigidForceBuffers(
            sizes={"bodies": body_count, "joints": len(joint_type), "envs": n_envs},
            env_first=False,
            unused={
                NedoRigidForceBuffers.soft_contact_force: not soft_contact,
                NedoRigidForceBuffers.soft_contact_torque: not soft_contact,
                NedoRigidForceBuffers.body_contact_force: not body_contact,
                NedoRigidForceBuffers.body_contact_torque: not body_contact,
            },
        )
        self.params = NedoRigidForceParams(
            sizes={},
            values={"distance_ke": float(np.float32(distance_ke)), "distance_kd": float(np.float32(distance_kd))},
        )

    @classmethod
    def from_model(cls, model: NedoRigidModel, n_envs: int, **kwargs) -> "NedoRigidForcePass":
        """The pass of a host model's bodies and joints; ``kwargs`` as the constructor's."""
        return cls(model.body_count, model.joint_type, n_envs, **kwargs)

    @property
    def force(self) -> qd.Tensor:
        """(BODIES, B) vec3: the force of the last :meth:`evaluate` [N], world frame, at the centre of mass."""
        return self.buffers.force

    @property
    def torque(self) -> qd.Tensor:
        """(BODIES, B) vec3: the torque of the last :meth:`evaluate` [N m], world frame, about the centre of mass."""
        return self.buffers.torque

    def start(
        self, bodies: NedoBodies, bodies_info: NedoBodiesInfo, joints: NedoJointsInfo, dt: qd.Tensor, gravity: qd.Tensor
    ) -> None:
        """P3: the step start, the inertial target and the start of the iterate (:func:`func_nedo_rigid_start`).

        Args:
            bodies: The bodies' state; ``q`` and ``vel`` hold the step start, and are overwritten.
            bodies_info: The bodies' model.
            joints: The joints' model.
            dt: 0-d float32, the duration of the NeDO step (``NedoInfo.dt``).
            gravity: (B,) vec3 in Genesis' precision (``NedoInfo.gravity``).
        """
        initialization = INITIALIZATIONS[self.initialization]
        kernel_nedo_rigid_start(self.sizes, initialization, dt, gravity, bodies, bodies_info, joints)

    def evaluate(
        self,
        bodies: NedoBodies,
        bodies_info: NedoBodiesInfo,
        joints: NedoJointsInfo,
        dt: qd.Tensor,
        terms: RigidForceTerms | None = None,
    ) -> None:
        """P7: write the force and torque of every body and environment into :attr:`force` / :attr:`torque`.

        Args:
            bodies: The bodies' state: the iterate ``q``, ``q_prev``, ``inertia_q`` and the drive targets.
            bodies_info: The bodies' model.
            joints: The joints' model.
            dt: 0-d float32, the duration of the NeDO step.
            terms: The terms to sum; None sums every term the pass was built with, and the mask.
        """
        terms = self.default_terms if terms is None else terms
        if (terms.soft_contact and not self.has_soft_contact) or (terms.body_contact and not self.has_body_contact):
            raise ValueError(
                f"The rigid force terms ask for soft_contact={terms.soft_contact}, body_contact={terms.body_contact}, "
                f"but this NedoRigidForcePass was built with soft_contact={self.has_soft_contact}, "
                f"body_contact={self.has_body_contact}: its contact buffers are placeholders that nothing fills.\n"
                f"Fix: build it with the contact terms the scene has, NedoRigidForcePass(..., "
                f"soft_contact={terms.soft_contact or self.has_soft_contact}, "
                f"body_contact={terms.body_contact or self.has_body_contact})."
            )
        kernel_nedo_rigid_forces(self.sizes, terms, dt, self.params, bodies, bodies_info, joints, self.buffers)

    def finalize(self, bodies: NedoBodies, bodies_info: NedoBodiesInfo, dt: qd.Tensor, gravity: qd.Tensor) -> None:
        """P9: the adaptive scale of the next step (``"inertia-adaptive"`` only), the velocity, ``q_prev = q``
        (:func:`func_nedo_rigid_finalize`). Arguments as :meth:`start`; ``bodies.q`` holds the final iterate.
        """
        adaptive = self.initialization == "inertia-adaptive"
        kernel_nedo_rigid_finalize(self.sizes, adaptive, dt, gravity, bodies, bodies_info)
