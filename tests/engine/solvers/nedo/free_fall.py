"""Gravity-only stepper for testing scene hosting without a checkpoint."""

import quadrants as qd
from genesis.utils.misc import qd_isfinite

from eden.engine.solvers.nedo.data import NedoInfo, NedoParticles
from eden.engine.solvers.nedo.solver import (
    NedoErrorCode,
    NedoSolver,
    NedoStepper,
    func_nedo_pinned_position,
)


class NedoFreeFallStepper(NedoStepper):
    """Step particles under gravity and external loads without contacts.

    Pinned particles follow their targets.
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
