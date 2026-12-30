"""Gravity-only stepper for testing scene hosting without a checkpoint."""

import quadrants as qd
from genesis.utils.misc import qd_isfinite

from eden.engine.solvers.nedo.data import NedoBodies, NedoBodiesInfo, NedoInfo, NedoParticles
from eden.engine.solvers.nedo.rigid.geom import (
    func_quat_mul,
    func_quat_rotate,
    func_quat_rotate_inv,
    func_tf_pos,
    func_tf_pose,
    func_tf_quat,
)
from eden.engine.solvers.nedo.solver import (
    NedoErrorCode,
    NedoSolver,
    NedoStepper,
    func_nedo_pinned_position,
)


class NedoFreeFallStepper(NedoStepper):
    """Step particles and rigid bodies under gravity and external loads without joints or contacts.

    Pinned particles follow their targets. Kinematic bodies retain their poses.
    """

    def step(self, solver: "NedoSolver") -> None:
        kernel_nedo_free_fall(
            solver.kernel_sizes,
            solver.nedo_state.particles,
            solver.nedo_state.errno,
            solver.nedo_info,
            int(NedoErrorCode.NEDO_NON_FINITE),
            solver.pin_steps_left,
        )
        if solver.n_bodies:
            kernel_nedo_bodies_free_fall(
                solver.rigid_sizes,
                solver.nedo_bodies,
                solver.nedo_rigid_info.bodies,
                solver.nedo_state.errno,
                solver.nedo_info,
                int(NedoErrorCode.NEDO_RIGID_NON_FINITE),
            )


@qd.kernel(fastcache=True)
def kernel_nedo_bodies_free_fall(
    sizes: qd.template(),
    bodies: NedoBodies,
    bodies_info: NedoBodiesInfo,
    errno: qd.Tensor,
    nedo_info: NedoInfo,
    non_finite_code: qd.i32,
):
    """One step of `NedoFreeFallStepper` for the NeDO bodies: semi-implicit Euler of the centre of mass under gravity
    and the external force, of the angular velocity under the external torque (world inverse inertia ``R I^-1 R^T``),
    and of the orientation by ``q + dt/2 (w, 0) q``, normalized. A kinematic body or one of zero inverse mass keeps its
    pose. ``q_prev`` takes the pose at the start of the step.
    """
    for i_n, i_b in qd.ndrange(sizes.bodies, sizes.envs):
        q = bodies.q[i_n, i_b]
        bodies.q_prev[i_n, i_b] = q
        inv_mass = bodies_info.inv_mass_effective[i_n]
        if (bodies_info.flags[i_n] & sizes.kinematic_flag) == 0 and inv_mass > qd.f32(0.0):
            dt = nedo_info.dt[None]
            gravity = qd.cast(nedo_info.gravity[i_b], qd.f32)
            vel = bodies.vel[i_n, i_b]
            wrench = bodies.f[i_n, i_b]
            rot = func_tf_quat(q)
            torque = qd.Vector([wrench[3], wrench[4], wrench[5]], dt=qd.f32)
            torque_body = func_quat_rotate_inv(rot, torque)
            alpha = func_quat_rotate(rot, bodies_info.inv_inertia_effective[i_n] @ torque_body)
            lin = qd.Vector([vel[0], vel[1], vel[2]], dt=qd.f32) + dt * (
                gravity + inv_mass * qd.Vector([wrench[0], wrench[1], wrench[2]], dt=qd.f32)
            )
            ang = qd.Vector([vel[3], vel[4], vel[5]], dt=qd.f32) + dt * alpha
            com = bodies_info.com[i_n]
            com_world = func_tf_pos(q) + func_quat_rotate(rot, com) + dt * lin
            spin = func_quat_mul(qd.Vector([qd.f32(0.0), ang[0], ang[1], ang[2]], dt=qd.f32), rot)
            rot_new = rot + qd.f32(0.5) * dt * spin
            rot_new = rot_new / qd.sqrt(rot_new.dot(rot_new))
            pos_new = com_world - func_quat_rotate(rot_new, com)
            bodies.q[i_n, i_b] = func_tf_pose(pos_new, rot_new)
            bodies.vel[i_n, i_b] = qd.Vector([lin[0], lin[1], lin[2], ang[0], ang[1], ang[2]], dt=qd.f32)
            if not qd_isfinite(pos_new):
                qd.atomic_or(errno[i_b], non_finite_code)


@qd.kernel(fastcache=True)
def kernel_nedo_free_fall(
    sizes: qd.template(),
    particles: NedoParticles,
    errno: qd.Tensor,
    nedo_info: NedoInfo,
    non_finite_code: qd.i32,
    steps_left: qd.i32,
):
    """One step of `NedoFreeFallStepper`: semi-implicit Euler for the free particles, the kinematic ones on their way
    to their pin target, Newton's velocity update for all.

    Each environment's error flags are a bitwise OR of its particles', an integer reduction whose result does not
    depend on the order of the threads.
    """
    for i_p, i_b in qd.ndrange(sizes.particles, sizes.envs):
        dt = nedo_info.dt[None]
        pos = particles.pos[i_p, i_b]
        particles.pos_prev[i_p, i_b] = pos
        mass = nedo_info.particles.mass[i_p]
        if (nedo_info.particles.flags[i_p] & sizes.active_flag) != 0 and mass > qd.f32(0.0):
            gravity = qd.cast(nedo_info.gravity[i_b], qd.f32)
            vel = particles.vel[i_p, i_b] + dt * (
                gravity + particles.external_force[i_p, i_b] * nedo_info.particles.inv_mass[i_p]
            )
            pos_new = pos + dt * vel
            particles.pos[i_p, i_b] = pos_new
            particles.vel[i_p, i_b] = (pos_new - pos) / dt
            # A magnitude test, which fast math keeps, unlike `qd.math.isnan` (see `qd_isfinite`)
            if not qd_isfinite(pos_new):
                qd.atomic_or(errno[i_b], non_finite_code)
        else:
            pos_new = func_nedo_pinned_position(pos, particles.pin_target[i_p, i_b], steps_left)
            particles.pos[i_p, i_b] = pos_new
            particles.vel[i_p, i_b] = (pos_new - pos) / dt
