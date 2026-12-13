"""The NeDO bodies' part of a NeDO step: the body phases of ``SolverNeDO.step`` (newton-neural PR 8, spec 12.2).

:class:`NedoRigidStep` holds the modules that move a scene's NeDO bodies and launches them in the PR's order. The
stepper (:class:`~eden.engine.solvers.nedo.stepper.NedoLearnedStepper`) calls its phases between the particles' own,
so that one NeDO step moves the bodies and the particles from the same force evaluation per iteration:

P2 :meth:`NedoRigidStep.detect`, once per step at the step-start poses: the body-body records
   (:class:`~eden.engine.solvers.nedo.collision.rigid_pairs.NedoRigidPairs`) and, with particles, the records of the
   particles against the body shapes
   (:class:`~eden.engine.solvers.nedo.collision.colliders.NedoBodyShapeContacts`). Call it before the step start of
   the bodies and of the particles, which overwrite both poses.
P3 :meth:`NedoRigidStep.start`: the step start, the inertial target and the start of the iterate
   (:class:`~eden.engine.solvers.nedo.rigid_forces.NedoRigidForcePass`).
P7 per iteration, :meth:`NedoRigidStep.iterate`: the body-body contact wrenches at the iterate, the body force pass
   (which adds the particles' reaction that the particle force pass wrote before it, see
   :meth:`NedoRigidStep.particle_contact_forces`), on the first iteration ``history_at_step_start``, the optimizer's
   inputs, the network, the filtered update, its application to the iterate and the optimizer's commit. The
   particles' update of the same iteration follows; it reads nothing the body update writes.
P9 :meth:`NedoRigidStep.finalize`: the adaptive scale of the next step, the velocity and ``q_prev``; an environment
   with a pose or a velocity that is not finite flags ``NEDO_NON_FINITE``.

Not ported: the contact force export (P8, Newton's ``CONTACT_F``), which Genesis has no request for
(``NedoRigidPairs.export`` computes the body-body rows for a caller that wants them).

Every array a step reads before writing it is STATE: the bodies (:class:`~eden.engine.solvers.nedo.data.NedoBodies`)
and the optimizer's history. ``scene.reset(state, envs_idx)`` restores the poses, ``q_prev`` (so the reset pose is
no motion in the next step), the adaptive scale 1 and the start history of the environments together.

The launches are each module's own kernels, one after the other: the bits are those the modules' tests check. Folding
them into graph kernels is task S3.8.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import genesis as gs
import numpy as np
import quadrants as qd
from genesis.utils.data import Config
from genesis.utils.misc import qd_isfinite

from eden.engine.solvers.nedo.checkpoint import NedoCheckpoint
from eden.engine.solvers.nedo.collision.colliders import NedoBodyShapeContacts
from eden.engine.solvers.nedo.collision.rigid_pairs import (
    NedoRigidPairs,
    RigidShapeArrays,
    collider_shape_offsets,
    rigid_pair_table,
)
from eden.engine.solvers.nedo.data import NedoBodies
from eden.engine.solvers.nedo.network import NetworkTopology
from eden.engine.solvers.nedo.rigid_forces import NedoRigidForcePass
from eden.engine.solvers.nedo.rigid_optimizer import NedoRigidOptimizer

if TYPE_CHECKING:
    from eden.engine.solvers.nedo.solver import NedoSolver


class RigidStepSizes(Config):
    """Loop bounds of the step's own body kernel."""

    bodies: int
    envs: int


@qd.kernel(fastcache=True)
def kernel_nedo_rigid_check_finite(sizes: qd.template(), bodies: NedoBodies, errno: qd.Tensor, non_finite_code: qd.i32):
    """Flag every environment holding a body pose or velocity that is not finite. The flags are a bitwise OR, whose
    result does not depend on the thread order.
    """
    for i_body, i_b in qd.ndrange(sizes.bodies, sizes.envs):
        # A magnitude test, which fast math keeps (see `qd_isfinite`)
        if not (qd_isfinite(bodies.q[i_body, i_b]) and qd_isfinite(bodies.vel[i_body, i_b])):
            qd.atomic_or(errno[i_b], non_finite_code)


class NedoRigidStep:
    """The body phases of a NeDO step over the solver's environments (module docstring).

    Args:
        solver: The ``NedoSolver`` being built, with its NeDO bodies (``solver.rigid_model``) and arrays.
        checkpoint: The NeDO rigid weights (``load_nedo_checkpoint(..., model="NeDORigid")``).
        make_network: Called as ``make_network(checkpoint, topology, optimizer)``; returns the network of the
            optimizer's arrays: a callable that runs it once (writing ``network_direction`` and ``new_log_scale``),
            with an ``arrays()`` method giving the structs to register with the solver.
        history_at_step_start: ``NedoOptions.rigid_history_at_step_start``.
        non_finite_code: The solver's ``NEDO_NON_FINITE`` error code.

    After construction, :attr:`forces`, :attr:`pairs` (None without a shape pair that may touch),
    :attr:`shape_contacts` (None without particles or without a shape on a NeDO body), :attr:`optimizer` and
    :attr:`network` are the modules of the step.
    """

    def __init__(
        self,
        solver: "NedoSolver",
        checkpoint: NedoCheckpoint,
        make_network: Callable[[NedoCheckpoint, NetworkTopology, NedoRigidOptimizer], Any],
        *,
        history_at_step_start: str,
        non_finite_code: int,
    ) -> None:
        options, model, n_envs = solver.options, solver.rigid_model, solver.n_envs_
        info = solver.nedo_rigid_info
        self._solver = solver
        self._non_finite_code = int(non_finite_code)
        self._dt = float(solver.nedo_info.dt.to_numpy())
        self._friction_epsilon = options.friction_epsilon
        self.sizes = RigidStepSizes(bodies=model.body_count, envs=n_envs)

        table = rigid_pair_table(model.shape_type, model.shape_body, model.shape_contact_pairs, model.body_count)
        has_colliders = bool((np.asarray(model.shape_collider) >= 0).any())
        self.pairs = (
            NedoRigidPairs(table, model.body_count, n_envs, colliders=has_colliders) if table.slot_count else None
        )
        shapes, bodies_info = info.shapes, info.bodies
        shape_collider = shape_collider_offset = None
        if has_colliders:
            # A static shape that is a RigidSolver geom follows the geom's pose in each environment (rigid_pairs.py)
            pos, quat = solver.collider_build_poses
            offsets = collider_shape_offsets(model.shape_collider, model.shape_transform, pos, quat)
            shape_collider = shapes.collider
            shape_collider_offset = qd.tensor(
                qd.types.vector(7, qd.f32),
                shape=(len(offsets),),
                backend=qd.Backend.NDARRAY if gs.use_ndarray else qd.Backend.FIELD,
            )
            shape_collider_offset.from_numpy(np.ascontiguousarray(offsets, dtype=np.float32))
        self.shapes = RigidShapeArrays(
            shape_body=shapes.body,
            shape_transform=shapes.transform,
            shape_scale=shapes.scale,
            shape_margin=shapes.margin,
            shape_gap=shapes.gap,
            shape_ke=shapes.ke,
            shape_kd=shapes.kd,
            shape_mu=shapes.mu,
            body_com=bodies_info.com,
            shape_collider=shape_collider,
            shape_collider_offset=shape_collider_offset,
        )
        has_body_shapes = bool((np.asarray(model.shape_body) >= 0).any())
        self.shape_contacts = None
        if solver.n_particles and has_body_shapes:
            self.shape_contacts = NedoBodyShapeContacts(
                n_particles=solver.n_particles,
                n_envs=n_envs,
                shape_type=model.shape_type,
                shape_body=model.shape_body,
                shape_scale=model.shape_scale,
                n_bodies=model.body_count,
                slots=options.body_contact_slots,
                contact_penalty=options.contact_penalty,
                after_colliders=solver.n_colliders > 0,
            )
        self.forces = NedoRigidForcePass.from_model(
            model,
            n_envs,
            distance_ke=options.rigid_joint_linear_ke,
            distance_kd=options.rigid_joint_linear_kd,
            initialization=options.initialization,
            soft_contact=self.shape_contacts is not None,
            body_contact=self.pairs is not None,
        )
        self.optimizer = NedoRigidOptimizer.from_checkpoint(
            checkpoint,
            body_object=model.body_object,
            group=model.body_group,
            n_envs=n_envs,
            history_at_step_start=history_at_step_start,
        )
        topology = NetworkTopology.from_pairs(model.graph_pairs, model.body_count, model.body_group)
        self.network = make_network(checkpoint, topology, self.optimizer)

    # ------------------------------------------------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------------------------------------------------

    def register(self, solver: "NedoSolver") -> None:
        """Register the step's structs with the solver, so that the scene saves, restores and frees them."""
        solver.register_struct("rigid_forces", self.forces.buffers)
        solver.register_struct("rigid_force_params", self.forces.params)
        solver.register_struct("rigid_optimizer", self.optimizer.data)
        if self.pairs is not None:
            solver.register_struct("rigid_pair_table", self.pairs.device_table)
            solver.register_struct("rigid_contacts", self.pairs.contacts)
        if self.shape_contacts is not None:
            solver.register_struct("body_shape_contacts", self.shape_contacts.records)
        for name, struct in self.network.arrays().items():
            solver.register_struct(f"rigid_{name}", struct)

    # ------------------------------------------------------------------------------------------------------------
    # Phases
    # ------------------------------------------------------------------------------------------------------------

    def detect(self) -> None:
        """P2: the body-body records at the step-start body poses and the collider poses of the NeDO step's start, and
        the records of the particles against the body shapes at the step-start positions.
        """
        solver = self._solver
        bodies, state = solver.nedo_bodies, solver.nedo_state
        if self.pairs is not None:
            if self.pairs.sizes.has_colliders:
                colliders = state.colliders
                self.pairs.detect(bodies.q, self.shapes, colliders.pos_prev, colliders.quat_prev)
            else:
                self.pairs.detect(bodies.q, self.shapes)
        if self.shape_contacts is not None:
            self.shape_contacts.detect(
                state.particles.pos,
                solver.nedo_info.particles,
                bodies.q,
                solver.nedo_rigid_info.shapes,
                state.errno,
                solver.options.soft_contact_gap,
            )

    def start(self) -> None:
        """P3: the step start, the inertial target and the start of the iterate."""
        solver = self._solver
        info = solver.nedo_rigid_info
        self.forces.start(solver.nedo_bodies, info.bodies, info.joints, solver.nedo_info.dt, solver.nedo_info.gravity)

    def particle_contact_forces(self, particle_force: qd.Tensor) -> None:
        """The contact of the particles with the body shapes at the particle iterate and the body iterate: the force on
        each particle added to ``particle_force`` ((P, B) vec3, the particle force pass's body contact buffer, after
        the collider forces; written without colliders), and the reaction on each body into the body force pass's
        ``soft_contact_*`` buffers. Call it once per iteration, before the particle force pass and :meth:`iterate`.
        """
        solver = self._solver
        options, bodies, particles = solver.options, solver.nedo_bodies, solver.nedo_state.particles
        buffers = self.forces.buffers
        self.shape_contacts.evaluate(
            particles.pos,
            particles.pos_prev,
            solver.nedo_info.particles,
            bodies.q,
            bodies.q_prev,
            solver.nedo_rigid_info.bodies.com,
            solver.nedo_rigid_info.shapes,
            particle_force,
            buffers.soft_contact_force,
            buffers.soft_contact_torque,
            self._dt,
            options.friction_epsilon,
            options.soft_contact_ke,
            options.soft_contact_kd,
            options.soft_contact_mu,
        )

    def iterate(self, first: bool) -> None:
        """P7, one iteration of the bodies: the force pass at the iterate, the optimizer, the update applied to the
        iterate and the commit of the history. ``first`` marks the step's first iteration.
        """
        solver = self._solver
        bodies, info = solver.nedo_bodies, solver.nedo_rigid_info
        buffers, optimizer = self.forces.buffers, self.optimizer
        if self.pairs is not None:
            self.pairs.evaluate(
                bodies.q,
                bodies.q_prev,
                self.shapes,
                self._dt,
                self._friction_epsilon,
                buffers.body_contact_force,
                buffers.body_contact_torque,
            )
        self.forces.evaluate(bodies, info.bodies, info.joints, solver.nedo_info.dt)
        if first:
            optimizer.start_step()
        inv_mass = info.bodies.inv_mass_effective
        optimizer.evaluate_inputs(inv_mass, bodies.q, self.forces.force, self.forces.torque)
        self.network()
        optimizer.evaluate_update(inv_mass)
        optimizer.apply_update(info.bodies.com, bodies.q)
        optimizer.commit()

    def finalize(self) -> None:
        """P9: the adaptive scale of the next step, the velocity and ``q_prev``, then the finite check."""
        solver = self._solver
        self.forces.finalize(
            solver.nedo_bodies, solver.nedo_rigid_info.bodies, solver.nedo_info.dt, solver.nedo_info.gravity
        )
        kernel_nedo_rigid_check_finite(self.sizes, solver.nedo_bodies, solver.nedo_state.errno, self._non_finite_code)
