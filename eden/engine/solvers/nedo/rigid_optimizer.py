"""The NeDO rigid optimizer around its network: everything of a NeDO iteration of the bodies but the network.

A port to quadrants of newton-neural PR 8's ``NeDORigid`` (``_src/nedo/rigid.py``, its share of ``_src/nedo/learned.py``,
the rigid and history kernels of ``_src/nedo/optimizer_kernels.py``, and ``filter_body_update`` and
``apply_body_update`` of ``_src/nedo/kernels.py``), for ``B`` environments in one launch (spec section 12.4). Each
environment holds its own copy of every object, group and history, and nothing one environment computes reads another,
so environment ``b`` alone gives the bits it gives in a batch.

One node per body. A body's vectors are 6-vectors, translation then rotation: a gradient is ``[-f, -tau]`` (force [N]
at the centre of mass, torque [N m] about it), an update ``[dx, w]`` (the move of the centre of mass [m] and a rotation
vector [rad]). The history and the network's inputs and outputs are in the body frame; the update the solver applies is
in the world frame.

One iteration, as the stepper drives it (spec 12.2, P7b):

1. :meth:`NedoRigidOptimizer.start_step` at the first iteration of a step: ``history_at_step_start`` (``"carry"`` for
   the packaged weights), then the carry clamp: each log step scale into ``initial -+ log(scale_carry_ratio)``.
2. :meth:`NedoRigidOptimizer.evaluate_inputs`, after the force pass:

   - the stored vectors re-expressed in the current body frame (they were stored in the frame of ``history.rotation``),
     then ``history.rotation`` set to the body rotation of the iterate;
   - the gradient ``[-R^T f, -R^T tau]``, zero on a kinematic body;
   - per object and part (force, torque): the peak ``max |g|_inf``, the sum of ``(g / peak)^2`` over the object's bodies,
     the free count and the RMS ``peak sqrt(ss / (3 max(count, 1)))``, at least the smallest normal float32;
   - the 42 features ``soft_clip`` of ``[g / rms, g_1 / rms, u_1, g_2 / rms, u_2, g_3 / rms, u_3]``, zero on a
     kinematic body, and the log step scale in the network's layout.

3. The network (:meth:`NedoRigidOptimizer.run_network` or the stepper's own call) writes ``network_direction`` (N, B, 6)
   and ``new_log_scale`` (G, B, 2).
4. :meth:`NedoRigidOptimizer.evaluate_update`: the stored direction (the network's, zero on a kinematic body), the
   proposed update ``[R exp(s_0) d_t, R exp(s_1) d_r]`` and the update the solver applies, zero on a kinematic body or
   on a row with a value that is not finite.
5. :meth:`NedoRigidOptimizer.apply_update` moves the iterate's body poses by the applied update (``apply_body_update``).
6. :meth:`NedoRigidOptimizer.commit` with the applied update: the direction of a row the solver changed becomes
   ``R^T applied / exp(s)``; a group whose new log step scale, or any of whose bodies' gradient, direction or proposed
   update is not finite gets the start history; every other body shifts its history by one iteration, and its group
   takes the new log step scale.

Free bodies. A body is free when its effective inverse mass is positive (``body_inv_mass_effective``, 0 for a kinematic
body or a body of zero mass), read at every call, so a body made kinematic between steps is one from the next call on.
The free count of each object is counted at every iteration. The PR fixes the free mask and the free counts in
``bind``; they agree while the masses stay.

Determinism. Every per-object and per-group value is computed by one thread per (object or group, environment) that
loops over the object's or group's bodies in body order, with no atomic. On the CPU the PR's atomic adds run in body
order as well, so the sum of scaled squares is the PR's CPU sum, term for term. Every top-level loop is bounded by
:class:`NedoRigidOptimizerSizes`, so each is one launch of the size it needs.

Layout. Per-body arrays are ``(N, B)`` with a vector element; the network's arrays are plain row-major ``(N, B, C)``
(``features``, ``network_direction``) and ``(G, B, 2)`` (``scratch.log_scale``, ``new_log_scale``), the layout
:class:`eden.engine.solvers.nedo.network.NedoNetwork` takes. The history (``rotation``, ``last_gradient``,
``last_update``, ``older``, ``log_scale``) is STATE with the environment last, where ``scene.reset(state, envs_idx)``
selects it: ``older`` is ``(N, 12 (window - 1), B)`` and ``log_scale`` ``(G, 2, B)``. ``last_update`` and the update
halves of ``older`` hold directions (in (-1, 1), no unit), as the PR's history does.

The bodies. The kernels read the bodies through the arrays the caller passes, in the layouts of
:class:`~eden.engine.solvers.nedo.data.NedoBodies` and :class:`~eden.engine.solvers.nedo.data.NedoBodiesInfo`:
``body_q`` (N, B) 7-vectors, Newton's ``(x, y, z, qx, qy, qz, qw)`` of the body origin (``NedoBodies.q``, the
iterate); ``inv_mass`` (N,), the effective inverse mass (``NedoBodiesInfo.inv_mass_effective``); ``body_com`` (N,)
3-vectors, the centre of mass in the body frame (``NedoBodiesInfo.com``), for :meth:`NedoRigidOptimizer.apply_update`;
and ``body_force`` and ``body_torque`` (N, B) 3-vectors, world frame, the force pass's total with the kinematic rows
zeroed.

Not done here: the force pass and the step start (``rigid_forces.py``) and the order of the phases (``stepper.py``).
"""

import dataclasses

import genesis as gs
import numpy as np
import quadrants as qd
from genesis.utils.data import ENVS, Config, Data, DataKind, Size, field

from eden.engine.solvers.nedo.data import BODIES
from eden.engine.solvers.nedo.optimizer import (
    HISTORY_AT_STEP_START,
    func_nedo_at_least,
    func_nedo_is_finite,
    func_nedo_soft_clip,
)

#: Objects of the RMS: an articulation, or a body in no articulation (``body_objects`` of the PR).
RIGID_OBJECTS = Size("rigid_objects")
#: Step-scale groups (one per environment with ``scale_by="world"``, one per object with ``"articulation"``).
RIGID_GROUPS = Size("rigid_groups")
#: Values of ``older`` per body: a (gradient, direction) pair of 12 values per iteration of the window before the last.
RIGID_OLDER = Size("rigid_older")
#: Inputs of the network per body, ``6 + 12 history_window``.
RIGID_INPUTS = Size("rigid_inputs")

#: Values of a body vector (translation, rotation) and step scales per group.
VECTOR_SIZE = 6
SCALE_SIZE = 2
#: Below this angle [rad] a rotation vector is applied as ``normalize(quat(w / 2, 1))`` (``PR/K:40``).
SMALL_ANGLE = 1.0e-7
#: The smallest normal float32.
TINY = 1.1754943508222875e-38


class NedoRigidOptimizerGraph(Data, kind=DataKind.CONSTANT):
    """
    Objects, groups and start values of the optimizer, shared by every environment.

    `body_object` / `group` are the object and the step-scale group of each body. `object_bodies` lists the bodies object
    by object in body order, object `o` holding `object_bodies[object_ptr[o]:object_ptr[o + 1]]`; `group_bodies` /
    `group_ptr` the same per group. `initial_log_scale` is the log step scale (translation, rotation) a group starts
    with, `carry_lower` / `carry_upper` the bounds a log step scale carried into a new step is clamped to.
    """

    body_object: qd.Tensor = field(qd.i32, shape=(BODIES,))
    group: qd.Tensor = field(qd.i32, shape=(BODIES,))
    object_bodies: qd.Tensor = field(qd.i32, shape=(BODIES,))
    object_ptr: qd.Tensor = field(qd.i32, shape=(RIGID_OBJECTS + 1,))
    group_bodies: qd.Tensor = field(qd.i32, shape=(BODIES,))
    group_ptr: qd.Tensor = field(qd.i32, shape=(RIGID_GROUPS + 1,))
    initial_log_scale: qd.Tensor = field((qd.f32, SCALE_SIZE), shape=())
    carry_lower: qd.Tensor = field((qd.f32, SCALE_SIZE), shape=())
    carry_upper: qd.Tensor = field((qd.f32, SCALE_SIZE), shape=())


class NedoRigidOptimizerHistory(Data, kind=DataKind.STATE, shape=(BODIES, ENVS)):
    """
    What one iteration or step of the optimizer leaves for the next, per environment.

    `rotation` is the body rotation (``qx, qy, qz, qw``) in whose frame the stored vectors are. `last_gradient` /
    `last_update` are the gradient and the direction of the last iteration, `older` the (gradient, direction) pairs of
    the iterations before it, newest first, 12 values each. `log_scale` is the log step scale of each group, read by the
    next iteration's network. The environment is the last axis of every array.
    """

    rotation: qd.Tensor = field((qd.f32, 4))
    last_gradient: qd.Tensor = field((qd.f32, VECTOR_SIZE))
    last_update: qd.Tensor = field((qd.f32, VECTOR_SIZE))
    older: qd.Tensor = field(qd.f32, shape=(BODIES, RIGID_OLDER, ENVS))
    log_scale: qd.Tensor = field(qd.f32, shape=(RIGID_GROUPS, SCALE_SIZE, ENVS))


class NedoRigidOptimizerScratch(Data, kind=DataKind.SCRATCH, shape=(BODIES, ENVS)):
    """
    What one iteration of the optimizer writes before it reads it, per environment.

    Per body: the `gradient` (body frame), the network's `features` and `network_direction`, the `direction` the history
    stores (the network's, zero on a kinematic body, or the applied step over the step scale), the `proposed` update and
    the `update` the solver applies (both world frame), and `body_flag`, set on a value that is not finite. Per object:
    the `peak` and `scaled_squares` of each part, the `free_count` and the `rms` of each part. Per group: the
    `log_scale` of the history in the network's layout, the network's `new_log_scale` and the `flag` of a group whose
    history restarts.
    """

    gradient: qd.Tensor = field((qd.f32, VECTOR_SIZE))
    features: qd.Tensor = field(qd.f32, shape=(BODIES, ENVS, RIGID_INPUTS))
    network_direction: qd.Tensor = field(qd.f32, shape=(BODIES, ENVS, VECTOR_SIZE))
    direction: qd.Tensor = field((qd.f32, VECTOR_SIZE))
    proposed: qd.Tensor = field((qd.f32, VECTOR_SIZE))
    update: qd.Tensor = field((qd.f32, VECTOR_SIZE))
    body_flag: qd.Tensor = field(qd.i32)
    peak: qd.Tensor = field((qd.f32, SCALE_SIZE), shape=(RIGID_OBJECTS, ENVS))
    scaled_squares: qd.Tensor = field((qd.f32, SCALE_SIZE), shape=(RIGID_OBJECTS, ENVS))
    rms: qd.Tensor = field((qd.f32, SCALE_SIZE), shape=(RIGID_OBJECTS, ENVS))
    free_count: qd.Tensor = field(qd.f32, shape=(RIGID_OBJECTS, ENVS))
    log_scale: qd.Tensor = field(qd.f32, shape=(RIGID_GROUPS, ENVS, SCALE_SIZE))
    new_log_scale: qd.Tensor = field(qd.f32, shape=(RIGID_GROUPS, ENVS, SCALE_SIZE))
    flag: qd.Tensor = field(qd.i32, shape=(RIGID_GROUPS, ENVS))


@dataclasses.dataclass(frozen=True)
class NedoRigidOptimizerData:
    """The three structs of the optimizer, registered with the solver as one (``NedoSolver.register_struct``)."""

    graph: NedoRigidOptimizerGraph
    history: NedoRigidOptimizerHistory
    scratch: NedoRigidOptimizerScratch


class NedoRigidOptimizerSizes(Config):
    """Compile-time sizes of the optimizer kernels; every top-level loop is bounded by them, so each loop is one launch.

    `older` is the number of values of `history.older` per body, `12 (history_window - 1)`, possibly 0.
    """

    bodies: int
    envs: int
    objects: int
    groups: int
    older: int


def _row_major(*arrays_and_ndims) -> dict:
    """A layout table storing each array of ``(field, ndim)`` row-major, its dimensions in their declared order, on
    every backend (Genesis would put the environment first on the CPU).
    """
    return {array: tuple(range(ndim)) for array, ndim in arrays_and_ndims}


_HISTORY_LAYOUT = _row_major(
    (NedoRigidOptimizerHistory.rotation, 2),
    (NedoRigidOptimizerHistory.last_gradient, 2),
    (NedoRigidOptimizerHistory.last_update, 2),
    (NedoRigidOptimizerHistory.older, 3),
    (NedoRigidOptimizerHistory.log_scale, 3),
)
_SCRATCH_LAYOUT = _row_major(
    *[
        (getattr(NedoRigidOptimizerScratch, name), 2)
        for name in ("gradient", "direction", "proposed", "update", "body_flag")
        + ("peak", "scaled_squares", "rms", "free_count", "flag")
    ],
    *[
        (getattr(NedoRigidOptimizerScratch, name), 3)
        for name in ("features", "network_direction", "log_scale", "new_log_scale")
    ],
)


# ----------------------------------------------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------------------------------------------
#
# Quaternions are Newton's and Warp's, ``(x, y, z, w)``. Each function is written in the operation order of the Warp
# function it ports, so that the CPU results round as the PR's.


@qd.func
def func_nedo_rigid_is_free(inv_mass: qd.template(), i_n):
    """A body the optimizer moves: positive effective inverse mass (``body_inv_mass_effective``)."""
    return inv_mass[i_n] > qd.f32(0.0)


@qd.func
def func_nedo_rigid_cross(a, b):
    """``a x b`` as ``wp.cross``."""
    return qd.Vector(
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
        dt=qd.f32,
    )


@qd.func
def func_nedo_rigid_rotate(q, v):
    """``v`` rotated by ``q`` with the formula of the training code; ``q`` need not have length 1 (``PR/OK:60-65``)."""
    u = qd.Vector([q[0], q[1], q[2]], dt=qd.f32)
    t = qd.f32(2.0) * func_nedo_rigid_cross(u, v)
    return v + q[3] * t + func_nedo_rigid_cross(u, t)


@qd.func
def func_nedo_rigid_rotate_inverse(q, v):
    """``v`` rotated by the inverse of ``q`` (``PR/OK:68-73``)."""
    u = qd.Vector([q[0], q[1], q[2]], dt=qd.f32)
    t = qd.f32(2.0) * func_nedo_rigid_cross(u, v)
    return v - q[3] * t + func_nedo_rigid_cross(u, t)


@qd.func
def func_nedo_rigid_relative_rotation(a, b):
    """``inverse(a) * b``, with ``b`` taken on the side of ``a``; its vector part is exactly zero for equal
    orientations (``PR/OK:76-96``).
    """
    near = b
    if a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < qd.f32(0.0):
        near = -b
    ax = -a[0]
    ay = -a[1]
    az = -a[2]
    aw = a[3]
    dx = near[0] - a[0]
    dy = near[1] - a[1]
    dz = near[2] - a[2]
    dw = near[3] - a[3]
    return qd.Vector(
        [
            aw * dx + ax * dw + ay * dz - az * dy,
            aw * dy - ax * dz + ay * dw + az * dx,
            aw * dz + ax * dy - ay * dx + az * dw,
            a[0] * near[0] + a[1] * near[1] + a[2] * near[2] + a[3] * near[3],
        ],
        dt=qd.f32,
    )


@qd.func
def func_nedo_rigid_quat_rotate(q, x):
    """``wp.quat_rotate(q, x)`` (``warp/native/quat.h:310-319``)."""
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
def func_nedo_rigid_quat_mul(a, b):
    """``wp.mul(a, b)`` of two quaternions (``warp/native/quat.h:260-266``)."""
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
def func_nedo_rigid_quat_normalize(q):
    """``wp.normalize`` of a quaternion: ``q / |q|``, or the identity when ``|q|`` is not positive."""
    result = qd.Vector([qd.f32(0.0), qd.f32(0.0), qd.f32(0.0), qd.f32(1.0)], dt=qd.f32)
    length = qd.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if length > qd.f32(0.0):
        inv_length = qd.f32(1.0) / length
        result = q * inv_length
    return result


@qd.func
def func_nedo_rigid_part(v, part: qd.template()):
    """The translation (``part`` 0) or rotation (1) half of a body 6-vector."""
    return qd.Vector([v[3 * part], v[3 * part + 1], v[3 * part + 2]], dt=qd.f32)


@qd.func
def func_nedo_rigid_join(translation, rotation):
    """The body 6-vector of two halves."""
    return qd.Vector([translation[0], translation[1], translation[2], rotation[0], rotation[1], rotation[2]], dt=qd.f32)


@qd.func
def func_nedo_rigid_largest_magnitude(v, part: qd.template()):
    """``max |v_i|`` over one half of a body 6-vector (``PR/OK:41-42``)."""
    return qd.max(qd.max(qd.abs(v[3 * part]), qd.abs(v[3 * part + 1])), qd.abs(v[3 * part + 2]))


@qd.func
def func_nedo_rigid_object_rms(peak, scaled_squares, free_count):
    """RMS of one part of the gradient over the free bodies of an object from its peak and scaled squares
    (``PR/OK:99-106``): the peak keeps the squares of a stiff gradient finite.
    """
    return func_nedo_at_least(
        peak * qd.sqrt(scaled_squares / (qd.f32(3.0) * qd.max(free_count, qd.f32(1.0)))), qd.f32(TINY)
    )


# ----------------------------------------------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------------------------------------------
#
# Three loop shapes, each bounded by ``sizes`` (compile-time) so that each top-level loop is one launch of the size it
# needs: one thread per (body, environment), ``i = i_n * B + i_b``; one per (object, environment); one per (group,
# environment). An object or group thread loops over its bodies in body order.


@qd.func
def func_nedo_rigid_start_step(
    sizes: qd.template(),
    clear_vectors: qd.template(),
    reset_scale: qd.template(),
    graph: NedoRigidOptimizerGraph,
    history: NedoRigidOptimizerHistory,
):
    """``history_at_step_start`` at the first iteration of a step (``PR/learned:267-272``), then the carry clamp of each
    log step scale (``PR/rigid:151-159``, ``PR/OK:139-152``): a value below ``carry_lower`` or above ``carry_upper``
    moves to that bound; a value that is not a number stays. Thread ``(i_n, i_b)`` also takes group ``i_n``: every
    group has a body, so there are at least as many bodies as groups.
    """
    for i in range(qd.static(sizes.bodies * sizes.envs)):
        i_n = i // sizes.envs
        i_b = i % sizes.envs
        if qd.static(clear_vectors):
            history.last_gradient[i_n, i_b] = qd.Vector.zero(qd.f32, VECTOR_SIZE)
            history.last_update[i_n, i_b] = qd.Vector.zero(qd.f32, VECTOR_SIZE)
            for c in qd.static(range(sizes.older)):
                history.older[i_n, c, i_b] = qd.f32(0.0)
        if i_n < sizes.groups:
            for i_s in qd.static(range(SCALE_SIZE)):
                value = history.log_scale[i_n, i_s, i_b]
                if qd.static(reset_scale):
                    value = graph.initial_log_scale[None][i_s]
                if value < graph.carry_lower[None][i_s]:  # noqa: PLR1730 (a NaN stays, as in the PR)
                    value = graph.carry_lower[None][i_s]
                if value > graph.carry_upper[None][i_s]:  # noqa: PLR1730
                    value = graph.carry_upper[None][i_s]
                history.log_scale[i_n, i_s, i_b] = value


@qd.kernel
def kernel_nedo_rigid_start_step(
    sizes: qd.template(),
    clear_vectors: qd.template(),
    reset_scale: qd.template(),
    graph: NedoRigidOptimizerGraph,
    history: NedoRigidOptimizerHistory,
):
    func_nedo_rigid_start_step(sizes, clear_vectors, reset_scale, graph, history)


@qd.func
def func_nedo_rigid_evaluate_inputs(
    sizes: qd.template(),
    graph: NedoRigidOptimizerGraph,
    history: NedoRigidOptimizerHistory,
    scratch: NedoRigidOptimizerScratch,
    inv_mass: qd.template(),
    body_q: qd.template(),
    body_force: qd.template(),
    body_torque: qd.template(),
):
    """The network inputs of one iteration in three top-level loops (one CUDA graph in
    :func:`kernel_nedo_rigid_evaluate_inputs`).

    1. Per body: the stored vectors moved from the frame of ``history.rotation`` into the frame of the iterate's body
       rotation, which becomes ``history.rotation`` (``transport_rigid_history``, ``PR/OK:155-177``); the gradient in
       the body frame, zero on a kinematic body (``PR/OK:180-201``).
    2. Per object: the peak of each part, the sum over the object's bodies, in body order, of the squares of each part
       over its peak (1 when the peak is not positive), the free count and the RMS of each part (``PR/OK:99-136``).
    3. Per body: the 42 features (``PR/OK:204-240``); thread ``(i_n, i_b)`` also copies group ``i_n``'s log step scale
       into the network's layout.
    """
    # 1. transport, gradient
    for i in range(qd.static(sizes.bodies * sizes.envs)):
        i_n = i // sizes.envs
        i_b = i % sizes.envs
        pose = body_q[i_n, i_b]
        q = qd.Vector([pose[3], pose[4], pose[5], pose[6]], dt=qd.f32)
        relative = func_nedo_rigid_relative_rotation(q, history.rotation[i_n, i_b])
        last_gradient = history.last_gradient[i_n, i_b]
        last_update = history.last_update[i_n, i_b]
        history.last_gradient[i_n, i_b] = func_nedo_rigid_join(
            func_nedo_rigid_rotate(relative, func_nedo_rigid_part(last_gradient, 0)),
            func_nedo_rigid_rotate(relative, func_nedo_rigid_part(last_gradient, 1)),
        )
        history.last_update[i_n, i_b] = func_nedo_rigid_join(
            func_nedo_rigid_rotate(relative, func_nedo_rigid_part(last_update, 0)),
            func_nedo_rigid_rotate(relative, func_nedo_rigid_part(last_update, 1)),
        )
        for start in qd.static(range(0, sizes.older, 3)):
            moved = func_nedo_rigid_rotate(
                relative,
                qd.Vector(
                    [
                        history.older[i_n, start, i_b],
                        history.older[i_n, start + 1, i_b],
                        history.older[i_n, start + 2, i_b],
                    ],
                    dt=qd.f32,
                ),
            )
            for c in qd.static(range(3)):
                history.older[i_n, start + c, i_b] = moved[c]
        history.rotation[i_n, i_b] = q
        gradient = qd.Vector.zero(qd.f32, VECTOR_SIZE)
        if func_nedo_rigid_is_free(inv_mass, i_n):
            gradient = func_nedo_rigid_join(
                -func_nedo_rigid_rotate_inverse(q, body_force[i_n, i_b]),
                -func_nedo_rigid_rotate_inverse(q, body_torque[i_n, i_b]),
            )
        scratch.gradient[i_n, i_b] = gradient
    # 2. peak, scaled squares, free count, RMS per object
    for i in range(qd.static(sizes.objects * sizes.envs)):
        i_o = i // sizes.envs
        i_b = i % sizes.envs
        begin = graph.object_ptr[i_o]
        end = graph.object_ptr[i_o + 1]
        peak = qd.Vector.zero(qd.f32, SCALE_SIZE)
        free = 0
        for k in range(begin, end):
            i_n = graph.object_bodies[k]
            g = scratch.gradient[i_n, i_b]
            for part in qd.static(range(SCALE_SIZE)):
                peak[part] = qd.max(peak[part], func_nedo_rigid_largest_magnitude(g, part))
            if func_nedo_rigid_is_free(inv_mass, i_n):
                free = free + 1
        divisor = peak
        for part in qd.static(range(SCALE_SIZE)):
            if not divisor[part] > qd.f32(0.0):
                divisor[part] = qd.f32(1.0)
        squares = qd.Vector.zero(qd.f32, SCALE_SIZE)
        for k in range(begin, end):
            g = scratch.gradient[graph.object_bodies[k], i_b]
            for part in qd.static(range(SCALE_SIZE)):
                x = g[3 * part] / divisor[part]
                y = g[3 * part + 1] / divisor[part]
                z = g[3 * part + 2] / divisor[part]
                squares[part] = squares[part] + (x * x + y * y + z * z)
        count = qd.cast(free, qd.f32)
        rms = qd.Vector.zero(qd.f32, SCALE_SIZE)
        for part in qd.static(range(SCALE_SIZE)):
            rms[part] = func_nedo_rigid_object_rms(peak[part], squares[part], count)
        scratch.peak[i_o, i_b] = peak
        scratch.scaled_squares[i_o, i_b] = squares
        scratch.free_count[i_o, i_b] = count
        scratch.rms[i_o, i_b] = rms
    # 3. features, log step scale in the network's layout
    for i in range(qd.static(sizes.bodies * sizes.envs)):
        i_n = i // sizes.envs
        i_b = i % sizes.envs
        if i_n < sizes.groups:
            for i_s in qd.static(range(SCALE_SIZE)):
                scratch.log_scale[i_n, i_b, i_s] = history.log_scale[i_n, i_s, i_b]
        if func_nedo_rigid_is_free(inv_mass, i_n):
            rms = scratch.rms[graph.body_object[i_n], i_b]
            g = scratch.gradient[i_n, i_b]
            last_gradient = history.last_gradient[i_n, i_b]
            last_update = history.last_update[i_n, i_b]
            for c in qd.static(range(VECTOR_SIZE)):
                r = rms[c // 3]
                scratch.features[i_n, i_b, c] = func_nedo_soft_clip(g[c] / r)
                scratch.features[i_n, i_b, 6 + c] = func_nedo_soft_clip(last_gradient[c] / r)
                scratch.features[i_n, i_b, 12 + c] = func_nedo_soft_clip(last_update[c])
                for start in qd.static(range(0, sizes.older, 12)):
                    scratch.features[i_n, i_b, 18 + start + c] = func_nedo_soft_clip(
                        history.older[i_n, start + c, i_b] / r
                    )
                    scratch.features[i_n, i_b, 24 + start + c] = func_nedo_soft_clip(
                        history.older[i_n, start + 6 + c, i_b]
                    )
        else:
            for c in range(18 + sizes.older):
                scratch.features[i_n, i_b, c] = qd.f32(0.0)


@qd.kernel(graph=True)
def kernel_nedo_rigid_evaluate_inputs(
    sizes: qd.template(),
    graph: NedoRigidOptimizerGraph,
    history: NedoRigidOptimizerHistory,
    scratch: NedoRigidOptimizerScratch,
    inv_mass: qd.Tensor,
    body_q: qd.Tensor,
    body_force: qd.Tensor,
    body_torque: qd.Tensor,
):
    func_nedo_rigid_evaluate_inputs(sizes, graph, history, scratch, inv_mass, body_q, body_force, body_torque)


@qd.func
def func_nedo_rigid_evaluate_update(
    sizes: qd.template(),
    graph: NedoRigidOptimizerGraph,
    history: NedoRigidOptimizerHistory,
    scratch: NedoRigidOptimizerScratch,
    inv_mass: qd.template(),
):
    """The stored direction and the proposed update from the network's outputs (``evaluate_rigid_update``,
    ``PR/OK:243-265``), and the update the solver applies: the proposed one, or zero on a kinematic body or a row with a
    value that is not finite (``filter_body_update``, ``PR/K:481-498``). One loop over the bodies.
    """
    for i in range(qd.static(sizes.bodies * sizes.envs)):
        i_n = i // sizes.envs
        i_b = i % sizes.envs
        free = func_nedo_rigid_is_free(inv_mass, i_n)
        direction = qd.Vector.zero(qd.f32, VECTOR_SIZE)
        if free:
            for c in qd.static(range(VECTOR_SIZE)):
                direction[c] = scratch.network_direction[i_n, i_b, c]
        scratch.direction[i_n, i_b] = direction
        q = history.rotation[i_n, i_b]
        i_g = graph.group[i_n]
        proposed = func_nedo_rigid_join(
            func_nedo_rigid_rotate(q, qd.exp(scratch.new_log_scale[i_g, i_b, 0]) * func_nedo_rigid_part(direction, 0)),
            func_nedo_rigid_rotate(q, qd.exp(scratch.new_log_scale[i_g, i_b, 1]) * func_nedo_rigid_part(direction, 1)),
        )
        scratch.proposed[i_n, i_b] = proposed
        finite = True
        for c in qd.static(range(VECTOR_SIZE)):
            if not func_nedo_is_finite(proposed[c]):
                finite = False
        update = qd.Vector.zero(qd.f32, VECTOR_SIZE)
        if finite and free:
            update = proposed
        scratch.update[i_n, i_b] = update


@qd.kernel
def kernel_nedo_rigid_evaluate_update(
    sizes: qd.template(),
    graph: NedoRigidOptimizerGraph,
    history: NedoRigidOptimizerHistory,
    scratch: NedoRigidOptimizerScratch,
    inv_mass: qd.Tensor,
):
    func_nedo_rigid_evaluate_update(sizes, graph, history, scratch, inv_mass)


@qd.func
def func_nedo_rigid_apply_update(
    sizes: qd.template(), update: qd.template(), body_com: qd.template(), body_q: qd.template()
):
    """Move each body pose by its update (``apply_body_update``, ``PR/K:428-450``): the centre of mass by ``dx``, the
    rotation by ``w`` on the left, ``quat_from_axis_angle(w / |w|, |w|)``, or ``normalize(quat(w / 2, 1))`` when
    ``|w| <= 1e-7``; the body origin follows from the moved centre of mass.
    """
    for i in range(qd.static(sizes.bodies * sizes.envs)):
        i_n = i // sizes.envs
        i_b = i % sizes.envs
        u = update[i_n, i_b]
        pose = body_q[i_n, i_b]
        com_local = body_com[i_n]
        pos = qd.Vector([pose[0], pose[1], pose[2]], dt=qd.f32)
        rot = qd.Vector([pose[3], pose[4], pose[5], pose[6]], dt=qd.f32)
        com = pos + func_nedo_rigid_quat_rotate(rot, com_local)
        angle = qd.sqrt(u[3] * u[3] + u[4] * u[4] + u[5] * u[5])
        dq = qd.Vector([qd.f32(0.0), qd.f32(0.0), qd.f32(0.0), qd.f32(1.0)], dt=qd.f32)
        if angle > qd.f32(SMALL_ANGLE):
            half = angle * qd.f32(0.5)
            s = qd.sin(half)
            dq = qd.Vector([(u[3] / angle) * s, (u[4] / angle) * s, (u[5] / angle) * s, qd.cos(half)], dt=qd.f32)
        else:
            dq = func_nedo_rigid_quat_normalize(
                qd.Vector(
                    [qd.f32(0.5) * u[3], qd.f32(0.5) * u[4], qd.f32(0.5) * u[5], qd.f32(1.0)],
                    dt=qd.f32,
                )
            )
        rot_new = func_nedo_rigid_quat_normalize(func_nedo_rigid_quat_mul(dq, rot))
        com_new = com + qd.Vector([u[0], u[1], u[2]], dt=qd.f32)
        origin = com_new - func_nedo_rigid_quat_rotate(rot_new, com_local)
        body_q[i_n, i_b] = qd.Vector(
            [origin[0], origin[1], origin[2], rot_new[0], rot_new[1], rot_new[2], rot_new[3]], dt=qd.f32
        )


@qd.kernel
def kernel_nedo_rigid_apply_update(sizes: qd.template(), update: qd.Tensor, body_com: qd.Tensor, body_q: qd.Tensor):
    func_nedo_rigid_apply_update(sizes, update, body_com, body_q)


@qd.func
def func_nedo_rigid_commit(
    sizes: qd.template(),
    graph: NedoRigidOptimizerGraph,
    history: NedoRigidOptimizerHistory,
    scratch: NedoRigidOptimizerScratch,
    applied: qd.template(),
):
    """Store the gradient and the direction of the applied update and take the new log step scale; a group with a value
    that is not finite gets the start history (``PR/rigid:212-227``, ``PR/learned:279-302``). Three top-level loops
    (one CUDA graph in :func:`kernel_nedo_rigid_commit`).

    1. Per body: the direction of the applied update (``evaluate_applied_direction``, ``PR/OK:268-292``): the network's,
       kept bit for bit when the applied row equals the proposed one, else the applied step in the body frame over the
       step scale; then the body's flag, set when its gradient, direction or proposed update holds a value that is not
       finite (``PR/OK:418-432``).
    2. Per group: the flag, set by a new log step scale that is not finite (``PR/OK:403-415``) or a flagged body; the log
       step scale, the new one or the initial one in a flagged group (``PR/OK:470-484``).
    3. Per body: the history (``PR/OK:435-467``): zero in a flagged group; else the pairs of ``older`` shift by one, the
       last pair moves in, and the last gradient and direction take this iteration's.
    """
    # 1. applied direction, body flag
    for i in range(qd.static(sizes.bodies * sizes.envs)):
        i_n = i // sizes.envs
        i_b = i % sizes.envs
        a = applied[i_n, i_b]
        p = scratch.proposed[i_n, i_b]
        changed = False
        for c in qd.static(range(VECTOR_SIZE)):
            if a[c] != p[c]:
                changed = True
        direction = scratch.direction[i_n, i_b]
        if changed:
            q = history.rotation[i_n, i_b]
            i_g = graph.group[i_n]
            for part in qd.static(range(SCALE_SIZE)):
                scale = qd.exp(scratch.new_log_scale[i_g, i_b, part])
                step = func_nedo_rigid_rotate_inverse(q, func_nedo_rigid_part(a, part))
                for c in qd.static(range(3)):
                    direction[3 * part + c] = step[c] / scale
            scratch.direction[i_n, i_b] = direction
        g = scratch.gradient[i_n, i_b]
        flag = 0
        for c in qd.static(range(VECTOR_SIZE)):
            if not (func_nedo_is_finite(g[c]) and func_nedo_is_finite(direction[c]) and func_nedo_is_finite(p[c])):
                flag = 1
        scratch.body_flag[i_n, i_b] = flag
    # 2. group flag, log step scale
    for i in range(qd.static(sizes.groups * sizes.envs)):
        i_g = i // sizes.envs
        i_b = i % sizes.envs
        flag = 0
        for i_s in qd.static(range(SCALE_SIZE)):
            if not func_nedo_is_finite(scratch.new_log_scale[i_g, i_b, i_s]):
                flag = 1
        for k in range(graph.group_ptr[i_g], graph.group_ptr[i_g + 1]):
            flag = qd.max(flag, scratch.body_flag[graph.group_bodies[k], i_b])
        scratch.flag[i_g, i_b] = flag
        for i_s in qd.static(range(SCALE_SIZE)):
            if flag != 0:
                history.log_scale[i_g, i_s, i_b] = graph.initial_log_scale[None][i_s]
            else:
                history.log_scale[i_g, i_s, i_b] = scratch.new_log_scale[i_g, i_b, i_s]
    # 3. history
    for i in range(qd.static(sizes.bodies * sizes.envs)):
        i_n = i // sizes.envs
        i_b = i % sizes.envs
        if scratch.flag[graph.group[i_n], i_b] != 0:
            history.last_gradient[i_n, i_b] = qd.Vector.zero(qd.f32, VECTOR_SIZE)
            history.last_update[i_n, i_b] = qd.Vector.zero(qd.f32, VECTOR_SIZE)
            for c in qd.static(range(sizes.older)):
                history.older[i_n, c, i_b] = qd.f32(0.0)
        else:
            last_gradient = history.last_gradient[i_n, i_b]
            last_update = history.last_update[i_n, i_b]
            if qd.static(sizes.older > 0):
                # the last pair moves in, the oldest pair drops out
                for back in qd.static(range(sizes.older - 2 * VECTOR_SIZE)):
                    c = sizes.older - 1 - back
                    history.older[i_n, c, i_b] = history.older[i_n, c - 2 * VECTOR_SIZE, i_b]
                for c in qd.static(range(VECTOR_SIZE)):
                    history.older[i_n, c, i_b] = last_gradient[c]
                    history.older[i_n, VECTOR_SIZE + c, i_b] = last_update[c]
            history.last_gradient[i_n, i_b] = scratch.gradient[i_n, i_b]
            history.last_update[i_n, i_b] = scratch.direction[i_n, i_b]


@qd.kernel(graph=True)
def kernel_nedo_rigid_commit(
    sizes: qd.template(),
    graph: NedoRigidOptimizerGraph,
    history: NedoRigidOptimizerHistory,
    scratch: NedoRigidOptimizerScratch,
    applied: qd.Tensor,
):
    func_nedo_rigid_commit(sizes, graph, history, scratch, applied)


@qd.kernel
def kernel_nedo_rigid_optimizer_reset(
    sizes: qd.template(), envs_mask: qd.Tensor, graph: NedoRigidOptimizerGraph, history: NedoRigidOptimizerHistory
):
    """Give the masked environments their start history (``PR/learned:304-322``): zero stored vectors and the initial
    log step scale. ``history.rotation`` stays: any rotation serves an empty history. Thread ``(i_n, i_b)`` also resets
    group ``i_n``.
    """
    for i in range(qd.static(sizes.bodies * sizes.envs)):
        i_n = i // sizes.envs
        i_b = i % sizes.envs
        if envs_mask[i_b] != 0:
            history.last_gradient[i_n, i_b] = qd.Vector.zero(qd.f32, VECTOR_SIZE)
            history.last_update[i_n, i_b] = qd.Vector.zero(qd.f32, VECTOR_SIZE)
            for c in qd.static(range(sizes.older)):
                history.older[i_n, c, i_b] = qd.f32(0.0)
            if i_n < sizes.groups:
                for i_s in qd.static(range(SCALE_SIZE)):
                    history.log_scale[i_n, i_s, i_b] = graph.initial_log_scale[None][i_s]


@qd.kernel
def kernel_nedo_rigid_reset_rotation(sizes: qd.template(), history: NedoRigidOptimizerHistory):
    """Set every ``history.rotation`` to the identity, the value the PR's ``bind`` gives it."""
    for i in range(qd.static(sizes.bodies * sizes.envs)):
        i_n = i // sizes.envs
        i_b = i % sizes.envs
        history.rotation[i_n, i_b] = qd.Vector([qd.f32(0.0), qd.f32(0.0), qd.f32(0.0), qd.f32(1.0)], dt=qd.f32)


# ----------------------------------------------------------------------------------------------------------------
# Python interface
# ----------------------------------------------------------------------------------------------------------------


def _csr_by(ids: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """The nodes listed id by id in node order, and the start of each id's run (``count + 1`` entries)."""
    order = np.argsort(ids, kind="stable")
    ptr = np.concatenate(([0], np.cumsum(np.bincount(ids, minlength=count))))
    return order.astype(np.int32), ptr.astype(np.int32)


def _check_ids(name: str, ids: np.ndarray, body_count: int, fix: str) -> int:
    """The number of distinct ids of ``ids`` (B,), which must be 0 to K - 1 with every value used."""
    if ids.shape != (body_count,):
        raise ValueError(
            f"NedoRigidOptimizer: {name} has shape {ids.shape}; expected ({body_count},), one id per body.\nFix: {fix}"
        )
    count = int(ids.max()) + 1
    used = np.unique(ids)
    if ids.min() < 0 or len(used) != count:
        raise ValueError(
            f"NedoRigidOptimizer: {name} must hold the ids 0..K-1 with every id used; got {used.tolist()[:20]}.\n"
            f"Fix: {fix}"
        )
    return count


class NedoRigidOptimizer:
    """The NeDO rigid optimizer of one set of bodies over ``n_envs`` environments, without its network.

    Args:
        body_object: (N,) object of each body, ids 0 to O - 1: its articulation, or the body alone when it is in none
            (``body_objects`` of the PR). The gradient RMS is per object and part.
        group: (N,) step-scale group of each body, ids 0 to G - 1: all 0 for ``scale_by="world"`` (the PR's default),
            ``body_object`` for ``"articulation"``. The same array the network's ``NetworkTopology`` takes.
        n_envs: Environments B of every array; Genesis' ``max(1, n_envs)``.
        initial_log_scale: The two start log step scales (translation [m], rotation [rad]),
            ``NedoCheckpoint.initial_log_scale`` of the rigid checkpoint.
        carry_log_scale_bounds: ``(lower, upper)``, two values each: the bounds of a log step scale carried into a new
            step, ``NedoCheckpoint.carry_log_scale_bounds``.
        history_window: Iterations of history the network reads, ``history_window`` of the checkpoint (3).
        history_at_step_start: ``"carry"`` (the default, which the packaged network trained with), ``"clear"``,
            ``"keep_scale"`` or ``"reset_scale"`` (``PR/learned:39``).

    Use :meth:`from_checkpoint` for a loaded rigid checkpoint. The arrays are in :attr:`data` (``graph``, ``history``,
    ``scratch``); register them with the solver (``register_struct``) so that a reset and a checkpoint hold the history.
    """

    def __init__(
        self,
        *,
        body_object: np.ndarray,
        group: np.ndarray,
        n_envs: int,
        initial_log_scale,
        carry_log_scale_bounds,
        history_window: int = 3,
        history_at_step_start: str = "carry",
    ):
        body_object = np.asarray(body_object, dtype=np.int64).ravel()
        group = np.asarray(group, dtype=np.int64).ravel()
        body_count = len(body_object)
        if body_count == 0:
            raise ValueError(
                "NedoRigidOptimizer: no bodies; a NeDO scene without NeDO bodies has no rigid optimizer.\n"
                "Fix: build the rigid optimizer only when the model has bodies (a static size of 0 means none)."
            )
        object_count = _check_ids(
            "body_object", body_object, body_count, "pass the compacted object of each body (rnedo/body_object)."
        )
        group_count = _check_ids(
            "group",
            group,
            body_count,
            'pass zeros for scale_by="world", or body_object for scale_by="articulation".',
        )
        if history_at_step_start not in HISTORY_AT_STEP_START:
            raise ValueError(
                f"NedoRigidOptimizer: history_at_step_start={history_at_step_start!r}; the values are "
                f"{sorted(HISTORY_AT_STEP_START)}."
            )
        if n_envs < 1:
            raise ValueError(f"NedoRigidOptimizer: n_envs={n_envs!r}; pass max(1, scene.n_envs).")
        if type(history_window) is not int or history_window < 1:
            raise ValueError(
                f"NedoRigidOptimizer: history_window={history_window!r}; pass the positive integer of the checkpoint "
                "(NedoCheckpoint.settings['history_window'])."
            )
        initial = np.asarray(initial_log_scale, dtype=np.float32).ravel()
        if carry_log_scale_bounds is None:
            raise ValueError(
                "NedoRigidOptimizer: carry_log_scale_bounds is None; a rigid checkpoint has a scale_carry_ratio.\n"
                'Fix: load the checkpoint with load_nedo_checkpoint(path, model="NeDORigid") and pass its '
                "carry_log_scale_bounds."
            )
        lower, upper = (np.asarray(bound, dtype=np.float32).ravel() for bound in carry_log_scale_bounds)
        for name, value in (("initial_log_scale", initial), ("lower carry bound", lower), ("upper carry bound", upper)):
            if value.shape != (SCALE_SIZE,) or not np.all(np.isfinite(value)):
                raise ValueError(
                    f"NedoRigidOptimizer: {name}={value.tolist()}; expected {SCALE_SIZE} finite values (translation, "
                    "rotation).\nFix: pass the values of the rigid checkpoint (NedoCheckpoint.initial_log_scale, "
                    ".carry_log_scale_bounds)."
                )
        if np.any(lower > initial) or np.any(upper < initial):
            raise ValueError(
                f"NedoRigidOptimizer: the carry bounds {lower.tolist()} .. {upper.tolist()} do not hold the initial log "
                f"step scale {initial.tolist()}.\nFix: pass NedoCheckpoint.carry_log_scale_bounds of the same checkpoint."
            )

        self.n_envs = int(n_envs)
        self.history_at_step_start = history_at_step_start
        self.history_window = history_window
        older = 2 * VECTOR_SIZE * (history_window - 1)
        self.input_size = VECTOR_SIZE + 2 * VECTOR_SIZE * history_window
        self.sizes = NedoRigidOptimizerSizes(
            bodies=body_count, envs=self.n_envs, objects=object_count, groups=group_count, older=older
        )
        object_bodies, object_ptr = _csr_by(body_object, object_count)
        group_bodies, group_ptr = _csr_by(group, group_count)
        sizes = {
            "bodies": body_count,
            "envs": self.n_envs,
            "rigid_objects": object_count,
            "rigid_groups": group_count,
            "rigid_older": older,
            "rigid_inputs": self.input_size,
        }

        def sizes_of(*names: str) -> dict[str, int]:
            return {name: sizes[name] for name in names}

        graph = NedoRigidOptimizerGraph(
            sizes=sizes_of("bodies", "rigid_objects", "rigid_groups"),
            values={
                "initial_log_scale": initial.tolist(),
                "carry_lower": lower.tolist(),
                "carry_upper": upper.tolist(),
            },
        )
        graph.body_object.from_numpy(body_object.astype(np.int32))
        graph.group.from_numpy(group.astype(np.int32))
        graph.object_bodies.from_numpy(object_bodies)
        graph.object_ptr.from_numpy(object_ptr)
        graph.group_bodies.from_numpy(group_bodies)
        graph.group_ptr.from_numpy(group_ptr)
        history = NedoRigidOptimizerHistory(
            sizes=sizes_of("bodies", "envs", "rigid_groups", "rigid_older"), layout=_HISTORY_LAYOUT
        )
        scratch = NedoRigidOptimizerScratch(
            sizes=sizes_of("bodies", "envs", "rigid_objects", "rigid_groups", "rigid_inputs"), layout=_SCRATCH_LAYOUT
        )
        self.data = NedoRigidOptimizerData(graph=graph, history=history, scratch=scratch)
        self.initial_log_scale = initial
        self._all_envs = _array(qd.i32, (self.n_envs,), np.ones(self.n_envs, dtype=np.int32))
        kernel_nedo_rigid_reset_rotation(self.sizes, history)
        self.reset()

    @classmethod
    def from_checkpoint(cls, checkpoint, body_object, group, n_envs: int, **kwargs) -> "NedoRigidOptimizer":
        """The optimizer of a rigid :class:`~eden.engine.solvers.nedo.checkpoint.NedoCheckpoint`: its start scales,
        carry bounds and history window.
        """
        if checkpoint.model != "NeDORigid":
            raise ValueError(
                f"NedoRigidOptimizer.from_checkpoint: {checkpoint.path} holds the weights of {checkpoint.model}, not "
                "NeDORigid.\nFix: load the rigid weights, load_nedo_checkpoint(fetch_nedo_weights(RIGID_WEIGHTS), "
                'model="NeDORigid").'
            )
        return cls(
            body_object=body_object,
            group=group,
            n_envs=n_envs,
            initial_log_scale=checkpoint.initial_log_scale,
            carry_log_scale_bounds=checkpoint.carry_log_scale_bounds,
            history_window=checkpoint.settings["history_window"],
            **kwargs,
        )

    @property
    def graph(self) -> NedoRigidOptimizerGraph:
        return self.data.graph

    @property
    def history(self) -> NedoRigidOptimizerHistory:
        return self.data.history

    @property
    def scratch(self) -> NedoRigidOptimizerScratch:
        return self.data.scratch

    # ------------------------------------------------------------------------------------------------------------
    # One iteration
    # ------------------------------------------------------------------------------------------------------------

    def start_step(self) -> None:
        """``history_at_step_start``, then the carry clamp; call it at the first iteration of every step, before
        :meth:`evaluate_inputs`.
        """
        clear_vectors, reset_scale = HISTORY_AT_STEP_START[self.history_at_step_start]
        kernel_nedo_rigid_start_step(self.sizes, clear_vectors, reset_scale, self.graph, self.history)

    def evaluate_inputs(
        self, inv_mass: qd.Tensor, body_q: qd.Tensor, body_force: qd.Tensor, body_torque: qd.Tensor
    ) -> None:
        """Transport of the history to the frames of ``body_q`` (the iterate), gradient, object reductions and the
        network's inputs ``features`` and ``scratch.log_scale``, from the ``body_force`` / ``body_torque`` of the force
        pass at the iterate. One call, three loops.
        """
        kernel_nedo_rigid_evaluate_inputs(
            self.sizes, self.graph, self.history, self.scratch, inv_mass, body_q, body_force, body_torque
        )

    def run_network(self, network) -> None:
        """Run ``network`` (a :class:`~eden.engine.solvers.nedo.network.NedoNetwork` of the rigid checkpoint) on the
        features and the log step scale; it writes ``network_direction`` and ``new_log_scale``.
        """
        scratch = self.scratch
        network.forward(scratch.features, scratch.log_scale, scratch.network_direction, scratch.new_log_scale)

    def evaluate_update(self, inv_mass: qd.Tensor) -> qd.Tensor:
        """The stored direction, the proposed update and the update the solver applies, from the network's outputs;
        returns the latter, ``scratch.update`` (N, B) 6-vectors, world frame.
        """
        kernel_nedo_rigid_evaluate_update(self.sizes, self.graph, self.history, self.scratch, inv_mass)
        return self.scratch.update

    def apply_update(self, body_com: qd.Tensor, body_q: qd.Tensor, update: qd.Tensor | None = None) -> None:
        """Move ``body_q`` (the iterate) by ``update`` (``scratch.update`` by default)."""
        kernel_nedo_rigid_apply_update(self.sizes, self.scratch.update if update is None else update, body_com, body_q)

    def commit(self, applied: qd.Tensor | None = None) -> None:
        """Store the history from ``applied`` (N, B) 6-vectors, the update the solver applied (``scratch.update``, the
        default, when no truncation changed it). One call, three loops.
        """
        kernel_nedo_rigid_commit(
            self.sizes, self.graph, self.history, self.scratch, self.scratch.update if applied is None else applied
        )

    def reset(self, envs_mask: qd.Tensor | None = None) -> None:
        """Give the environments of ``envs_mask`` ((B,) bool or int, None for all) their start history."""
        if envs_mask is None:
            envs_mask = self._all_envs
        kernel_nedo_rigid_optimizer_reset(self.sizes, envs_mask, self.graph, self.history)


def _array(dtype, shape, values: np.ndarray | None = None) -> qd.Tensor:
    """A quadrants array of Genesis' backend (ndarray, or field in performance mode), filled from ``values``."""
    array = qd.tensor(dtype, shape, backend=qd.Backend.NDARRAY if gs.use_ndarray else qd.Backend.FIELD)
    if values is not None:
        array.from_numpy(np.ascontiguousarray(values))
    return array
