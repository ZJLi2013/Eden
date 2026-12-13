"""The NeDO step: the phases of ``SolverNeDO.step`` (newton-neural PR 8) for the particles and the NeDO bodies, over
every environment.

:class:`NedoLearnedStepper` is the :class:`~eden.engine.solvers.nedo.solver.NedoStepper` that runs NeDO. It orders
the modules that compute each part. A body of Genesis' RigidSolver is a collider: it moves on its own and pushes the
particles one way (spec section 1, configuration 1.1). A body of a ``NedoRigid`` entity is a NeDO body: NeDO moves it
with the particles in one step, and each pushes the other (spec 12.2). The particle phases:

P2 detection, once per NeDO step, at the step-start positions: the collider-particle contact records
   (:class:`~eden.engine.solvers.nedo.collision.colliders.NedoBodyContacts`, Newton's ``RIGID`` slot as ``PRE_INIT``)
   at the collider poses of the step start, and with self-contact on the vertex-triangle and edge-edge pairs
   (:class:`~eden.engine.solvers.nedo.collision.self_contact.SelfContact`, ``SOFT_SELF_CONTACT`` as
   ``PRE_POST_INIT``). A self-contact detection resets the truncation reference to the positions it read.
P4 initialization (:meth:`NedoOptimizer.initialize`): ``pos_prev`` (Newton's ``particle_q_prev``) is the step start,
   ``inertia`` the inertial target, the displacement from the reference the start of ``NedoOptions.initialization``.
   Without self-contact the reference is reset to the step start first. A kinematic particle (``ACTIVE`` clear or
   mass 0) moves to its pin target (:func:`~eden.engine.solvers.nedo.solver.func_nedo_pinned_position`): its iterate,
   inertial target and reference become that position, with no displacement, so every truncation of the step leaves
   it there. The truncation then writes the iterate ``pos = reference + displacement``
   (:class:`~eden.engine.solvers.nedo.collision.truncation.Truncation`).
P6 detection, with self-contact only: the pairs again at the iterate, and the reference reset to it.
P7 ``NedoOptions.iterations`` iterations, each: the contact forces at the iterate, the force pass
   (:class:`~eden.engine.solvers.nedo.forces.NedoForcePass`); on the first iteration ``history_at_step_start``; the
   optimizer's inputs, the network, the update; ``displacement += update``, the truncation (which writes the
   iterate), the applied change ``pos - pos_before`` and the optimizer's commit of the history.
P9 the adaptive scale of the next step (``"inertia-adaptive"`` only), from the step-start velocity.
P10 the velocity ``(pos - pos_prev) / dt``; an environment with a position that is not finite flags
   ``NEDO_NON_FINITE``, which Genesis raises at the start of the next step. A self-contact detection that drops pairs
   flags ``NEDO_SELF_CONTACT_VT_OVERFLOW`` or ``NEDO_SELF_CONTACT_EE_OVERFLOW`` the same way.

A change of the particle flags or masses after build (``NedoSolver.set_particles_pinned``) gives every environment a
fresh optimizer history (:meth:`NedoLearnedStepper.flags_changed`), as the PR's ``notify_model_changed`` does.

With NeDO bodies (:class:`~eden.engine.solvers.nedo.rigid_step.NedoRigidStep`, which lists the body phases) the
step runs, in this order: the body detection (the body-body records and the particle-body records at the step-start
poses) before either start; the body start (the inertial target and the start of the iterate); the particle start
above; per iteration the contact forces of the colliders and then of the NeDO bodies on the particles, the particle
inputs, the body iteration (body-body contact, body forces, optimizer inputs, network, update and commit), then the
particle network, update and commit; and at the end the body finish (adaptive scale, velocity, ``q_prev``, the
finite check) before the particle end. The body update and the particle update read the same force evaluation, and
neither reads the other's output. A scene of NeDO bodies alone builds no particle module.

Not ported: the contact force export (P8, Newton's ``CONTACT_F``), which Genesis has no request for; a collider's
contact records keep their force for its two-way coupling later (spec 8.4). Attachments (P5, P7d) raise with an
external rigid solver in Newton and have no port.

The iterate is the solver's ``nedo_state.particles.pos``: a step writes it in place, as the PR writes
``state_in.particle_q``. Every array a step reads before writing is STATE (the particles and the optimizer's history),
so ``scene.reset(state, envs_idx)`` restores the particles and the history of the environments together; the initial
state holds the history a fresh optimizer starts with, which is what the PR's ``SolverNeDO.reset`` gives a masked world.

The network. ``NedoOptions.network_backend="auto"`` runs the Triton network
(:class:`~eden.engine.solvers.nedo.network_triton.NedoTritonNetwork`) on CUDA and the float32 quadrants network
(:class:`~eden.engine.solvers.nedo.network.NedoNetwork`) elsewhere. ``precision="auto"`` is TF32 for Triton (the PR's
CUDA default) where the GPU has TF32 products, and IEEE float32 otherwise and for quadrants. Triton reads and writes the optimizer's arrays through zero-copy torch
views made once at build, checked there for shape, layout and shared memory.

The launches. A step reads nothing back to the host: the iteration count, the detection schedule and every launch
size are fixed at build, and no array is allocated after it. Its loops run in a few ``graph=True`` kernels, each the
loops of several modules in order, replayed as one CUDA graph (``BRIEF.md``, "graph=True pattern"); each module's loop
is its own ``qd.func``, so the bits are those of the module's kernels launched one by one. Per iteration: the inputs
(body contact forces, force pass, network inputs), the network (Triton: a :class:`~.network_graph.NedoTorchGraph`
replay), the update, and the commit (truncation, applied change, optimizer commit, and with self-contact the
self-contact force of the next iteration). The truncation and the self-contact force compile without fast math
(:func:`~.collision.self_contact.without_fast_math`) and a kernel has one setting, so the update and the commit are two
kernels. Per step: with self-contact the P2 detection of the pairs; the start (body contact detection, truncation
reference, initialization, pins); the truncation, and with self-contact the P6 detection, its reference and the first
iteration's self-contact force in the same kernel; and the end (adaptive scale, velocity). With NeDO bodies the
body modules and the particle-body contact forces launch one kernel each, and the particle inputs run without the
collider contact forces folded in (spec 12.2; task S3.8 folds them).
"""

import dataclasses
from typing import TYPE_CHECKING, Any

import genesis as gs
import numpy as np
import quadrants as qd
import torch
from genesis.utils.data import ENVS, Config, Data, DataKind, field
from genesis.utils.misc import qd_isfinite, qd_to_torch

from eden.engine.solvers.nedo.checkpoint import NedoCheckpoint, fetch_nedo_weights, load_nedo_checkpoint
from eden.engine.solvers.nedo.collision.colliders import (
    NedoBodyContactRecords,
    NedoBodyContacts,
    func_nedo_body_contact_forces,
    func_nedo_detect_body_contacts,
)
from eden.engine.solvers.nedo.collision.self_contact import (
    NedoSelfContactPairs,
    NedoSelfContactTopology,
    SelfContact,
    SelfContactTopology,
    func_detect_self_contact,
    func_self_contact_force,
    without_fast_math,
)
from eden.engine.solvers.nedo.collision.truncation import (
    NedoTruncationState,
    Truncation,
    func_apply_truncation,
    func_planar_truncation,
    func_reset_truncation_reference,
    func_reset_ts,
)
from eden.engine.solvers.nedo.data import (
    PARTICLES,
    NedoColliderMeshes,
    NedoColliders,
    NedoCollidersInfo,
    NedoParticles,
    NedoParticlesInfo,
)
from eden.engine.solvers.nedo.forces import NedoForceBuffers, NedoForceElements, NedoForcePass, func_nedo_forces
from eden.engine.solvers.nedo.launch import NedoBoundLaunch, check_bound_launch_support
from eden.engine.solvers.nedo.network import NedoNetwork
from eden.engine.solvers.nedo.network_graph import NedoTorchGraph
from eden.engine.solvers.nedo.optimizer import (
    HISTORY_AT_STEP_START,
    INITIALIZATIONS,
    NedoOptimizer,
    NedoOptimizerGraph,
    NedoOptimizerHistory,
    NedoOptimizerScratch,
    func_nedo_commit,
    func_nedo_evaluate_inputs,
    func_nedo_evaluate_update,
    func_nedo_history_at_step_start,
    func_nedo_initialize,
    func_nedo_update_adaptive_scale,
)
from eden.engine.solvers.nedo.rigid_step import NedoRigidStep
from eden.engine.solvers.nedo.solver import NedoErrorCode, NedoStepper, func_nedo_pinned_position

if TYPE_CHECKING:
    from eden.engine.solvers.nedo.solver import NedoSolver


class NedoStepperScratch(Data, kind=DataKind.SCRATCH, shape=(PARTICLES, ENVS)):
    """
    What one NeDO step writes before it reads it, per particle and environment, besides the arrays of the modules it
    drives.

    `inertia` is the inertial target ``y`` of the objective (Newton's ``inertia``), `pos_before` the iterate before an
    iteration's update, `applied` the change of the iterate over that iteration, which the optimizer stores.
    """

    inertia: qd.Tensor = field((qd.f32, 3))
    pos_before: qd.Tensor = field((qd.f32, 3))
    applied: qd.Tensor = field((qd.f32, 3))


@dataclasses.dataclass(frozen=True)
class _Constant:
    """A struct of arrays of another module, held as CONSTANT (see ``NedoSolver.register_struct``)."""

    arrays: Any = field(kind=DataKind.CONSTANT)  # noqa: RUF009 -- a field spec, read by `iter_data`


@dataclasses.dataclass(frozen=True)
class _Scratch:
    """A struct of arrays of another module, held as SCRATCH (see ``NedoSolver.register_struct``)."""

    arrays: Any = field(kind=DataKind.SCRATCH)  # noqa: RUF009 -- a field spec, read by `iter_data`


# ----------------------------------------------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------------------------------------------
#
# A step is a few graph=True kernels (``BRIEF.md``, "graph=True pattern"): each runs the loops of several modules in
# order and replays as one CUDA graph for about 5 us of host time. Each loop is a module's own qd.func, so a kernel here
# gives the bits of the module's kernels launched one by one. The grouping follows the fast-math setting, which is one
# per kernel: the truncation and the self-contact force compile without fast math (``without_fast_math``), the rest
# with Genesis' setting. Per iteration that is three kernels and the network: inputs, network, update, commit.
#
# A kernel with or without body contacts or self-contact takes different structs, so each comes in a variant with the
# extra part ("_with_bodies", "_with_self_contact"); the variants share their qd.func.
#
# A qd.func takes its scalars and tensors as templates, which bind the caller's value without a copy: a scalar parameter is
# copied by a top-level statement, a serial launch of its own (a graph node).


class StepperSizes(Config):
    """Compile-time loop bounds of the stepper's own loops. A bound read from an array's shape is a run-time value in
    Genesis' default storage, which costs each loop a serial bounds launch and a saturating grid (``BRIEF.md``,
    "Static bounds pattern").
    """

    particles: int
    envs: int


@qd.func
def func_nedo_pin(
    sizes: qd.template(),
    particles_info: NedoParticlesInfo,
    particles: NedoParticles,
    inertia: qd.template(),
    ref_pos: qd.template(),
    steps_left: qd.template(),
):
    """Move each kinematic particle from the step start ``pos_prev`` to where its pin target takes it this NeDO step:
    the iterate, the inertial target and the truncation reference. Its displacement stays 0 (the initialization's),
    and the optimizer gives it no update, so the truncations of the step write it back to the same position.
    """
    for i_p, i_b in qd.ndrange(sizes.particles, sizes.envs):
        # Bit 1 of the flags is `data.PARTICLE_FLAG_ACTIVE`; free is ACTIVE and of positive mass
        if not ((particles_info.flags[i_p] & 1) != 0 and particles_info.mass[i_p] > qd.f32(0.0)):
            pinned = func_nedo_pinned_position(particles.pos_prev[i_p, i_b], particles.pin_target[i_p, i_b], steps_left)
            particles.pos[i_p, i_b] = pinned
            inertia[i_p, i_b] = pinned
            ref_pos[i_p, i_b] = pinned


@qd.func
def func_nedo_add_update(
    sizes: qd.template(),
    update: qd.template(),
    pos: qd.template(),
    pos_before: qd.template(),
    displacement: qd.template(),
):
    """Keep the iterate before the update and add the update to the displacement (``PR/K:535-543``)."""
    for i_p, i_b in qd.ndrange(sizes.particles, sizes.envs):
        pos_before[i_p, i_b] = pos[i_p, i_b]
        displacement[i_p, i_b] = displacement[i_p, i_b] + update[i_p, i_b]


@qd.func
def func_nedo_applied(sizes: qd.template(), pos: qd.template(), pos_before: qd.template(), applied: qd.template()):
    """The change of the iterate over the iteration, after the truncation (``PR/K:546-555``)."""
    for i_p, i_b in qd.ndrange(sizes.particles, sizes.envs):
        applied[i_p, i_b] = pos[i_p, i_b] - pos_before[i_p, i_b]


@qd.func
def func_nedo_finalize(
    sizes: qd.template(),
    dt: qd.template(),
    particles: NedoParticles,
    errno: qd.template(),
    non_finite_code: qd.template(),
):
    """The velocity of the step, ``(pos - pos_prev) / dt`` (``NW/pk:1535-1537``); a position that is not finite flags
    its environment. The flags are a bitwise OR, an integer reduction whose result does not depend on the thread order.
    """
    for i_p, i_b in qd.ndrange(sizes.particles, sizes.envs):
        pos = particles.pos[i_p, i_b]
        particles.vel[i_p, i_b] = (pos - particles.pos_prev[i_p, i_b]) / dt[None]
        # A magnitude test, which fast math keeps, unlike `qd.math.isnan` (see `qd_isfinite`)
        if not qd_isfinite(pos):
            qd.atomic_or(errno[i_b], non_finite_code)


# ---------------------------------------------------------------------------------------- P2 and P4, once per step


@qd.func
def func_nedo_step_start(
    sizes: qd.template(),
    truncation_sizes: qd.template(),
    optimizer_sizes: qd.template(),
    initialization: qd.template(),
    dt: qd.template(),
    history: NedoOptimizerHistory,
    particles_info: NedoParticlesInfo,
    gravity: qd.template(),
    particles: NedoParticles,
    inertia: qd.template(),
    truncation: NedoTruncationState,
    steps_left: qd.template(),
):
    """The truncation reference at the step start, the initialization and the pins (P2 and P4 before the truncation).
    Resetting the reference only copies, so fast math leaves its bits as they are without it.
    """
    func_reset_truncation_reference(truncation_sizes, particles.pos, truncation)
    func_nedo_initialize(
        optimizer_sizes, initialization, dt, history, particles_info, gravity, particles.pos, particles.vel,
        particles.external_force, particles.pos_prev, inertia, truncation.displacement,
    )  # fmt: skip
    func_nedo_pin(sizes, particles_info, particles, inertia, truncation.ref_pos, steps_left)


@qd.kernel(graph=True)
def kernel_nedo_step_start(
    sizes: qd.template(),
    truncation_sizes: qd.template(),
    optimizer_sizes: qd.template(),
    initialization: qd.template(),
    dt: qd.Tensor,
    history: NedoOptimizerHistory,
    particles_info: NedoParticlesInfo,
    gravity: qd.Tensor,
    particles: NedoParticles,
    inertia: qd.Tensor,
    truncation: NedoTruncationState,
    steps_left: qd.i32,
):
    """:func:`func_nedo_step_start`; fast math."""
    func_nedo_step_start(
        sizes, truncation_sizes, optimizer_sizes, initialization, dt, history, particles_info, gravity, particles,
        inertia, truncation, steps_left,
    )  # fmt: skip


@qd.kernel(graph=True)
def kernel_nedo_step_start_with_bodies(
    body_config: qd.template(),
    gap: qd.Tensor,
    overflow_code: qd.i32,
    colliders: NedoColliders,
    colliders_info: NedoCollidersInfo,
    meshes: NedoColliderMeshes,
    records: NedoBodyContactRecords,
    errno: qd.Tensor,
    sizes: qd.template(),
    truncation_sizes: qd.template(),
    optimizer_sizes: qd.template(),
    initialization: qd.template(),
    dt: qd.Tensor,
    history: NedoOptimizerHistory,
    particles_info: NedoParticlesInfo,
    gravity: qd.Tensor,
    particles: NedoParticles,
    inertia: qd.Tensor,
    truncation: NedoTruncationState,
    steps_left: qd.i32,
):
    """The body contact records at the step start, then :func:`func_nedo_step_start`; fast math."""
    func_nedo_detect_body_contacts(
        body_config, gap[None], overflow_code, particles.pos, particles_info, colliders, colliders_info, meshes,
        records, errno,
    )  # fmt: skip
    func_nedo_step_start(
        sizes, truncation_sizes, optimizer_sizes, initialization, dt, history, particles_info, gravity, particles,
        inertia, truncation, steps_left,
    )  # fmt: skip


@qd.kernel(graph=True)
def kernel_nedo_truncate(
    truncation_sizes: qd.template(), truncation: NedoTruncationState, pos: qd.Tensor, max_displacement: qd.Tensor
):
    """The truncation without self-contact (``t = 1`` everywhere, then the iterate); without fast math."""
    func_reset_ts(truncation_sizes, truncation)
    func_apply_truncation(truncation_sizes, truncation, pos, max_displacement[None])


@qd.kernel(graph=True)
def kernel_nedo_detect_self_contact(
    self_contact_sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    pos: qd.Tensor,
    query_radius: qd.Tensor,
    exclusion_radius: qd.Tensor,
    edge_parallel_epsilon: qd.Tensor,
    inv_cell: qd.Tensor,
    errno: qd.Tensor,
    vt_error: qd.i32,
    ee_error: qd.i32,
):
    """P2: the self-contact pairs at the step start; without fast math. The floats come in as kernel arguments, so the
    func reads them as run-time float32 values, as ``SelfContact.detect`` gives them.
    """
    func_detect_self_contact(
        self_contact_sizes, topology, pairs, pos, query_radius[None], exclusion_radius[None],
        edge_parallel_epsilon[None], inv_cell[None], errno, vt_error, ee_error,
    )  # fmt: skip


# ------------------------------------------------------------------------------------------------------- P4 and P6


@qd.kernel(graph=True)
def kernel_nedo_self_contact_restart(
    self_contact_sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    gamma: qd.Tensor,
    contact_penalty: qd.i32,
    dt: qd.Tensor,
    band: qd.Tensor,
    ke: qd.Tensor,
    kd: qd.Tensor,
    mu: qd.Tensor,
    friction_epsilon: qd.Tensor,
    edge_parallel_epsilon: qd.Tensor,
    query_radius: qd.Tensor,
    exclusion_radius: qd.Tensor,
    inv_cell: qd.Tensor,
    errno: qd.Tensor,
    vt_error: qd.i32,
    ee_error: qd.i32,
    truncation_sizes: qd.template(),
    truncation: NedoTruncationState,
    pos: qd.Tensor,
    max_displacement: qd.Tensor,
    pos_prev: qd.Tensor,
    self_contact_force: qd.Tensor,
):
    """With self-contact, from the start of the iterate to the first iteration: the P4 truncation against the pairs of
    the P2 detection, the P6 detection at the truncated iterate, the truncation reference there, and the self-contact
    force of the first iteration (each later one is computed at the end of the iteration before it); without fast math.
    """
    func_planar_truncation(self_contact_sizes, topology, pairs, truncation, gamma[None])
    func_apply_truncation(truncation_sizes, truncation, pos, max_displacement[None])
    func_detect_self_contact(
        self_contact_sizes, topology, pairs, pos, query_radius[None], exclusion_radius[None],
        edge_parallel_epsilon[None], inv_cell[None], errno, vt_error, ee_error,
    )  # fmt: skip
    func_reset_truncation_reference(truncation_sizes, pos, truncation)
    func_self_contact_force(
        self_contact_sizes, topology, pairs, pos, pos_prev, self_contact_force, contact_penalty, dt[None], band[None],
        ke[None], kd[None], mu[None], friction_epsilon[None], edge_parallel_epsilon[None],
    )  # fmt: skip


# ------------------------------------------------------------------------------------------- P7, each iteration


@qd.func
def func_nedo_iteration_inputs(
    force_sizes: qd.template(),
    terms: qd.template(),
    optimizer_sizes: qd.template(),
    clear_vectors: qd.template(),
    reset_scale: qd.template(),
    dt: qd.template(),
    pos: qd.template(),
    pos_prev: qd.template(),
    inertia: qd.template(),
    particles_info: NedoParticlesInfo,
    elements: NedoForceElements,
    forces: NedoForceBuffers,
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
    scratch: NedoOptimizerScratch,
):
    """The force pass, ``history_at_step_start`` (the first iteration's variant only) and the network's inputs."""
    func_nedo_forces(force_sizes, terms, dt, pos, pos_prev, inertia, particles_info, elements, forces)
    if qd.static(clear_vectors or reset_scale):
        func_nedo_history_at_step_start(optimizer_sizes, clear_vectors, reset_scale, graph, history)
    func_nedo_evaluate_inputs(optimizer_sizes, True, graph, history, scratch, particles_info, forces.force, pos)


@qd.kernel(graph=True)
def kernel_nedo_iteration_inputs(
    force_sizes: qd.template(),
    terms: qd.template(),
    optimizer_sizes: qd.template(),
    clear_vectors: qd.template(),
    reset_scale: qd.template(),
    dt: qd.Tensor,
    pos: qd.Tensor,
    pos_prev: qd.Tensor,
    inertia: qd.Tensor,
    particles_info: NedoParticlesInfo,
    elements: NedoForceElements,
    forces: NedoForceBuffers,
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
    scratch: NedoOptimizerScratch,
):
    """:func:`func_nedo_iteration_inputs`; fast math."""
    func_nedo_iteration_inputs(
        force_sizes, terms, optimizer_sizes, clear_vectors, reset_scale, dt[None], pos, pos_prev, inertia,
        particles_info, elements, forces, graph, history, scratch,
    )  # fmt: skip


@qd.kernel(graph=True)
def kernel_nedo_iteration_inputs_with_bodies(
    body_config: qd.template(),
    friction_epsilon: qd.Tensor,
    soft_ke: qd.Tensor,
    soft_kd: qd.Tensor,
    soft_mu: qd.Tensor,
    colliders: NedoColliders,
    colliders_info: NedoCollidersInfo,
    records: NedoBodyContactRecords,
    force_sizes: qd.template(),
    terms: qd.template(),
    optimizer_sizes: qd.template(),
    clear_vectors: qd.template(),
    reset_scale: qd.template(),
    dt: qd.Tensor,
    pos: qd.Tensor,
    pos_prev: qd.Tensor,
    inertia: qd.Tensor,
    particles_info: NedoParticlesInfo,
    elements: NedoForceElements,
    forces: NedoForceBuffers,
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
    scratch: NedoOptimizerScratch,
):
    """The body contact forces at the iterate, then :func:`func_nedo_iteration_inputs`; fast math."""
    func_nedo_body_contact_forces(
        body_config, dt[None], friction_epsilon[None], soft_ke[None], soft_kd[None], soft_mu[None], pos, pos_prev,
        particles_info, colliders, colliders_info, records, forces.body_contact,
    )  # fmt: skip
    func_nedo_iteration_inputs(
        force_sizes, terms, optimizer_sizes, clear_vectors, reset_scale, dt[None], pos, pos_prev, inertia,
        particles_info, elements, forces, graph, history, scratch,
    )  # fmt: skip


@qd.kernel(graph=True)
def kernel_nedo_iteration_update(
    sizes: qd.template(),
    optimizer_sizes: qd.template(),
    graph: NedoOptimizerGraph,
    scratch: NedoOptimizerScratch,
    particles_info: NedoParticlesInfo,
    pos: qd.Tensor,
    pos_before: qd.Tensor,
    displacement: qd.Tensor,
):
    """The update from the network's outputs, added to the displacement; fast math."""
    func_nedo_evaluate_update(optimizer_sizes, graph, scratch, particles_info)
    func_nedo_add_update(sizes, scratch.update, pos, pos_before, displacement)


@qd.func
def func_nedo_iteration_commit(
    sizes: qd.template(),
    truncation_sizes: qd.template(),
    optimizer_sizes: qd.template(),
    truncation: NedoTruncationState,
    max_displacement: qd.template(),
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
    scratch: NedoOptimizerScratch,
    particles_info: NedoParticlesInfo,
    pos: qd.template(),
    pos_before: qd.template(),
    applied: qd.template(),
):
    """The iterate from the truncated displacement, the applied change and the optimizer's commit. The commit only
    copies, compares and takes maxima, so it has the bits of its fast-math kernel without fast math too.
    """
    func_apply_truncation(truncation_sizes, truncation, pos, max_displacement)
    func_nedo_applied(sizes, pos, pos_before, applied)
    func_nedo_commit(optimizer_sizes, graph, history, scratch, particles_info, applied)


@qd.kernel(graph=True)
def kernel_nedo_iteration_commit(
    sizes: qd.template(),
    truncation_sizes: qd.template(),
    optimizer_sizes: qd.template(),
    truncation: NedoTruncationState,
    max_displacement: qd.Tensor,
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
    scratch: NedoOptimizerScratch,
    particles_info: NedoParticlesInfo,
    pos: qd.Tensor,
    pos_before: qd.Tensor,
    applied: qd.Tensor,
):
    """The truncation without self-contact, then :func:`func_nedo_iteration_commit`; without fast math."""
    func_reset_ts(truncation_sizes, truncation)
    func_nedo_iteration_commit(
        sizes, truncation_sizes, optimizer_sizes, truncation, max_displacement[None], graph, history, scratch,
        particles_info, pos, pos_before, applied,
    )  # fmt: skip


@qd.kernel(graph=True)
def kernel_nedo_iteration_commit_with_self_contact(
    self_contact_sizes: qd.template(),
    next_force: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    gamma: qd.Tensor,
    contact_penalty: qd.i32,
    dt: qd.Tensor,
    band: qd.Tensor,
    ke: qd.Tensor,
    kd: qd.Tensor,
    mu: qd.Tensor,
    friction_epsilon: qd.Tensor,
    edge_parallel_epsilon: qd.Tensor,
    pos_prev: qd.Tensor,
    self_contact_force: qd.Tensor,
    sizes: qd.template(),
    truncation_sizes: qd.template(),
    optimizer_sizes: qd.template(),
    truncation: NedoTruncationState,
    max_displacement: qd.Tensor,
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
    scratch: NedoOptimizerScratch,
    particles_info: NedoParticlesInfo,
    pos: qd.Tensor,
    pos_before: qd.Tensor,
    applied: qd.Tensor,
):
    """The planar truncation, :func:`func_nedo_iteration_commit`, and unless this is the last iteration
    (``next_force``) the self-contact force of the next one at the new iterate; without fast math.
    """
    func_planar_truncation(self_contact_sizes, topology, pairs, truncation, gamma[None])
    func_nedo_iteration_commit(
        sizes, truncation_sizes, optimizer_sizes, truncation, max_displacement[None], graph, history, scratch,
        particles_info, pos, pos_before, applied,
    )  # fmt: skip
    if qd.static(next_force):
        func_self_contact_force(
            self_contact_sizes, topology, pairs, pos, pos_prev, self_contact_force, contact_penalty, dt[None],
            band[None], ke[None], kd[None], mu[None], friction_epsilon[None], edge_parallel_epsilon[None],
        )  # fmt: skip


# ------------------------------------------------------------------------------------------------- P9 and P10


@qd.kernel(graph=True)
def kernel_nedo_step_end(
    sizes: qd.template(),
    optimizer_sizes: qd.template(),
    adaptive: qd.template(),
    dt: qd.Tensor,
    history: NedoOptimizerHistory,
    particles_info: NedoParticlesInfo,
    gravity: qd.Tensor,
    particles: NedoParticles,
    errno: qd.Tensor,
    non_finite_code: qd.i32,
):
    """The adaptive scale of the next step (``adaptive``: ``"inertia-adaptive"`` only), then the velocity; fast math."""
    if qd.static(adaptive):
        func_nedo_update_adaptive_scale(
            optimizer_sizes, dt, history, particles_info, gravity, particles.pos_prev, particles.pos, particles.vel
        )
    func_nedo_finalize(sizes, dt, particles, errno, non_finite_code)


# ----------------------------------------------------------------------------------------------------------------
# The network
# ----------------------------------------------------------------------------------------------------------------


def _shared_view(array: qd.Tensor, shape: tuple[int, ...], name: str) -> torch.Tensor:
    """A zero-copy torch view of an optimizer array for the Triton network, checked to be contiguous float32 of
    ``shape`` and to share the array's memory: a value written through the view is read back through the array.
    """
    fix = "Fix: run the quadrants network instead, NedoOptions(network_backend='quadrants')."
    try:
        view = qd_to_torch(array, copy=False)
    except Exception as error:  # noqa: BLE001 -- re-raised with the reason and the fix
        gs.raise_exception_from(
            f"The Triton NeDO network reads the optimizer's '{name}' through a zero-copy torch view, and this backend "
            f"gives none ({type(error).__name__}: {error}). Performance mode (fields) has no zero-copy view.\n{fix}",
            error,
        )
    if tuple(view.shape) != shape or view.dtype != torch.float32 or not view.is_contiguous() or not view.is_cuda:
        gs.raise_exception(
            f"The zero-copy torch view of the optimizer's '{name}' is {view.dtype} of shape {tuple(view.shape)} with "
            f"strides {view.stride()} on {view.device}; the Triton network takes contiguous float32 of shape {shape} on "
            f"CUDA.\n{fix}"
        )
    saved = view.clone()
    view.fill_(1.5)
    shares = bool((torch.from_numpy(np.asarray(array.to_numpy(), dtype=np.float32)) == 1.5).all())
    view.copy_(saved)
    if not shares:
        gs.raise_exception(
            f"The torch view of the optimizer's '{name}' is a copy, not a view: the Triton network would read stale "
            f"inputs and leave its outputs unwritten.\n{fix}"
        )
    return view


class _QuadrantsNetwork:
    """The float32 quadrants network on the arrays of an optimizer (``NedoOptimizer`` or ``NedoRigidOptimizer``), which
    runs it with its ``run_network``.
    """

    def __init__(self, checkpoint: NedoCheckpoint, topology, n_envs: int, optimizer):
        self.network = NedoNetwork(checkpoint, topology, n_envs)
        self._optimizer = optimizer

    def arrays(self) -> dict[str, Any]:
        network = self.network
        return {
            "network_weights": _Constant(network.weights),
            "network_graph": _Constant(network.graph),
            "network": _Scratch(network.buffers),
        }

    def forward(self) -> None:
        """One eager call."""
        self._optimizer.run_network(self.network)

    def __call__(self) -> None:
        self.forward()


class _TritonNetwork:
    """The Triton network on zero-copy torch views of an optimizer's arrays: its inputs ``features`` and ``log_scale``
    (the history's log scale in the network's layout, which the optimizer writes at every iteration) and its outputs
    ``direction`` and ``new_log_scale``.
    """

    def __init__(
        self, checkpoint: NedoCheckpoint, topology, n_envs: int, precision: str, features, log_scale, direction,
        new_log_scale,
    ):  # fmt: skip
        from eden.engine.solvers.nedo.network_triton import NedoTritonNetwork  # needs triton, CUDA only

        self.network = NedoTritonNetwork(checkpoint, topology, n_envs, precision=precision, device=gs.device)
        vectors, scales = checkpoint.settings["vector_size"], checkpoint.settings["scale_size"]
        inputs = checkpoint.settings["input_size"]
        nodes, groups = topology.node_count, topology.group_count
        self._features = _shared_view(features, (nodes, n_envs, inputs), "features")
        self._log_scale = _shared_view(log_scale, (groups, n_envs, scales), "log_scale")
        self._direction = _shared_view(direction, (nodes, n_envs, vectors), "direction")
        self._new_log_scale = _shared_view(new_log_scale, (groups, n_envs, scales), "new_log_scale")
        # The views live as long as the stepper, so one capture serves every iteration (first call: capture)
        self._graph = NedoTorchGraph(self.forward, outputs=(self._direction, self._new_log_scale))

    def arrays(self) -> dict[str, Any]:
        # Torch tensors, freed with the stepper
        return {}

    def forward(self) -> None:
        """One eager call: its launches, uncaptured."""
        self.network.forward(self._features, self._log_scale, self._direction, self._new_log_scale)

    def __call__(self) -> None:
        """The captured launches, replayed; the first call captures them."""
        self._graph()


# ----------------------------------------------------------------------------------------------------------------
# The stepper
# ----------------------------------------------------------------------------------------------------------------


class _PlainLaunch:
    """A kernel on fixed arguments, launched through quadrants' own call (``NedoOptions(bound_launches=False)``)."""

    __slots__ = ("_args", "_kernel")

    def __init__(self, kernel, *args):
        self._kernel, self._args = kernel, args

    def __call__(self) -> None:
        self._kernel(*self._args)


def _constant(value: float) -> qd.Tensor:
    """A 0-d float32 array holding ``value`` rounded to float32, for a kernel argument that would otherwise be a float
    (see :meth:`NedoLearnedStepper._bind`).
    """
    array = qd.ndarray(qd.f32, shape=())
    array.fill(float(np.float32(value)))
    return array


class NedoLearnedStepper(NedoStepper):
    """The NeDO step of the particles (see the module docstring for its phases), configured by the solver's
    ``NedoOptions``: the iterations, the start of the iterate, the history at the step start, the network and its
    weights (``checkpoint``), self-contact and the contact laws.

    The solver builds it with the scene. After the build, :attr:`forces`, :attr:`optimizer`, :attr:`body_contacts`,
    :attr:`self_contact` and :attr:`truncation` are the modules of the step, None for a part the scene does not have.
    """

    def __init__(self) -> None:
        self.forces: NedoForcePass | None = None
        self.optimizer: NedoOptimizer | None = None
        self.body_contacts: NedoBodyContacts | None = None
        self.self_contact: SelfContact | None = None
        self.truncation: Truncation | None = None
        self.scratch: NedoStepperScratch | None = None
        self.rigid: NedoRigidStep | None = None
        self._shape_contacts = False
        self.network_backend: str | None = None
        self.precision: str | None = None
        self._network = None
        self._dt = 0.0
        self._iterations = 0
        self._non_finite_code = int(NedoErrorCode.NEDO_NON_FINITE)
        self._vt_overflow_code = int(NedoErrorCode.NEDO_SELF_CONTACT_VT_OVERFLOW)
        self._ee_overflow_code = int(NedoErrorCode.NEDO_SELF_CONTACT_EE_OVERFLOW)

    # ------------------------------------------------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------------------------------------------------

    def build(self, solver: "NedoSolver") -> None:
        options = solver.options
        backend, precision = self._resolve_network(options)
        self.network_backend, self.precision = backend, precision
        self._iterations = options.iterations
        # The solver's step duration, already rounded to float32
        self._dt = float(solver.nedo_info.dt.to_numpy())
        if solver.n_bodies:
            # The bodies first: the particle force pass sums the body-shape contact when the bodies have it
            weights = self._load_checkpoint(options.rigid_checkpoint, "NeDORigid", "rigid_checkpoint")
            self.rigid = NedoRigidStep(
                solver,
                weights,
                self._rigid_network_factory(backend, precision),
                history_at_step_start=options.rigid_history_at_step_start,
                non_finite_code=self._non_finite_code,
            )
            self.rigid.register(solver)
        if solver.n_particles:
            self._build_particles(solver, backend, precision)

    def _build_particles(self, solver: "NedoSolver", backend: str, precision: str) -> None:
        """The modules of the particles' step, their registration and the bound launches."""
        options = solver.options
        model = solver.model
        n_envs = solver.n_envs_
        weights = self._load_checkpoint(options.checkpoint, "NeDODeformable", "checkpoint")
        self._shape_contacts = self.rigid is not None and self.rigid.shape_contacts is not None

        self.forces = NedoForcePass(
            model,
            n_envs,
            body_contact=solver.n_colliders > 0 or self._shape_contacts,
            self_contact=options.enable_self_contact,
        )
        self.optimizer = NedoOptimizer.from_model(
            model,
            n_envs,
            weights.initial_log_scale[0],
            initialization=options.initialization,
            history_at_step_start=options.history_at_step_start,
        )
        if solver.n_colliders > 0:
            self.body_contacts = NedoBodyContacts(solver)
        if options.enable_self_contact:
            topology = SelfContactTopology.from_model(model, threshold=options.topological_contact_filter_threshold)
            self.self_contact = SelfContact(
                topology,
                n_envs,
                margin=options.self_contact_margin,
                gap=options.self_contact_gap,
                vt_capacity=options.vertex_contact_buffer_size,
                ee_capacity=options.edge_contact_buffer_size,
                edge_parallel_epsilon=options.edge_parallel_epsilon,
                rest_shape_contact_exclusion_radius=options.rest_shape_contact_exclusion_radius,
                contact_penalty=options.contact_penalty,
                force_storage=options.self_contact_force_storage,
            )
        self.truncation = Truncation(
            solver.n_particles, n_envs, self.self_contact, options.dat_conservative_bound_relaxation
        )
        self.scratch = NedoStepperScratch(sizes={"particles": solver.n_particles, "envs": n_envs}, env_first=False)
        self.sizes = StepperSizes(particles=solver.n_particles, envs=n_envs)
        optimizer = self.optimizer
        if backend == "triton":
            scratch = optimizer.scratch
            self._network = _TritonNetwork(
                weights, optimizer.topology, optimizer.n_envs, precision, scratch.features, scratch.log_scale,
                scratch.direction, scratch.new_log_scale,
            )  # fmt: skip
        else:
            self._network = _QuadrantsNetwork(weights, optimizer.topology, optimizer.n_envs, optimizer)

        solver.register_struct("stepper", self.scratch)
        solver.register_struct("force_elements", self.forces.elements)
        solver.register_struct("forces", self.forces.buffers)
        solver.register_struct("optimizer", self.optimizer.data)
        solver.register_struct("truncation", self.truncation.state)
        if self.body_contacts is not None:
            solver.register_struct("body_contacts", self.body_contacts.records)
        if self.self_contact is not None:
            solver.register_struct("self_contact_topology", self.self_contact.topology_data)
            solver.register_struct("self_contact_pairs", self.self_contact.pairs)
        for name, struct in self._network.arrays().items():
            solver.register_struct(name, struct)
        self._bind(solver, options)

    @staticmethod
    def _rigid_network_factory(backend: str, precision: str):
        """``make_network`` of :class:`NedoRigidStep`: the network of the rigid optimizer's arrays on this backend."""

        def make(weights: NedoCheckpoint, topology, optimizer) -> "_QuadrantsNetwork | _TritonNetwork":
            if backend == "triton":
                scratch = optimizer.scratch
                return _TritonNetwork(
                    weights, topology, optimizer.n_envs, precision, scratch.features, scratch.log_scale,
                    scratch.network_direction, scratch.new_log_scale,
                )  # fmt: skip
            return _QuadrantsNetwork(weights, topology, optimizer.n_envs, optimizer)

        return make

    @staticmethod
    def _resolve_network(options) -> tuple[str, str]:
        """The network backend and precision the options ask for on this Genesis backend."""
        backend = options.network_backend
        if backend == "auto":
            backend = "triton" if gs.backend == gs.cuda else "quadrants"
        if backend == "triton" and gs.backend not in (gs.cuda, gs.amdgpu):
            gs.raise_exception(
                f"NedoOptions(network_backend='triton') runs on CUDA and AMD GPUs only, and Genesis runs on "
                f"{gs.backend}.\n"
                "Fix: network_backend='auto' or 'quadrants' (the float32 quadrants network, any backend)."
            )
        precision = options.precision
        if precision == "auto":
            precision = "tf32" if backend == "triton" and NedoLearnedStepper._triton_has_tf32() else "fp32"
        if precision == "tf32" and backend != "triton":
            gs.raise_exception(
                "NedoOptions(precision='tf32') is a precision of the Triton network, and the network runs in "
                f"quadrants here (network_backend={options.network_backend!r} on {gs.backend}).\n"
                "Fix: precision='fp32' or 'auto' with the quadrants network; TF32 needs network_backend='triton' on "
                "a CUDA or AMD GPU."
            )
        return backend, precision

    @staticmethod
    def _triton_has_tf32() -> bool:
        """Whether the Triton network has TF32 products here: always on CUDA, on AMD GPUs per architecture."""
        if gs.backend == gs.cuda:
            return True
        from eden.engine.solvers.nedo.network_triton import supports_tf32  # needs triton

        return supports_tf32()

    @staticmethod
    def _load_checkpoint(file: str, model: str, option: str) -> NedoCheckpoint:
        """The weights of ``model`` ("NeDODeformable" or "NeDORigid") that ``NedoOptions.<option>`` names."""
        try:
            return load_nedo_checkpoint(fetch_nedo_weights(file), model=model)
        except (FileNotFoundError, ValueError) as error:
            gs.raise_exception_from(f"NedoOptions.{option} cannot be used: {error}", error)

    # ------------------------------------------------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------------------------------------------------

    def _bind(self, solver: "NedoSolver", options) -> None:
        """The arguments of the step's kernels, made once: every array lives as long as the solver, and every scalar
        but the pins' steps left is fixed at build. Calling with them saves the step a Python lookup per argument.

        Every float goes in a 0-d float32 array (:func:`_constant`; the step duration is the solver's ``nedo_info.dt``),
        which the kernels pass on as ``x[None]``: quadrants caches a call's launch context only when no argument is a
        float, and rebuilding it costs a call 19 to 35 us of host time (S2.10). The kernels read the same float32.
        """
        info, state = solver.nedo_info, solver.nedo_state
        particles_info, particles = info.particles, state.particles
        pos, pos_prev = particles.pos, particles.pos_prev
        self._pos, self._pos_prev = pos, pos_prev
        forces, optimizer, truncation, scratch = self.forces, self.optimizer, self.truncation, self.scratch
        dt = info.dt
        max_displacement = _constant(truncation.max_displacement)
        clear_vectors, reset_scale = HISTORY_AT_STEP_START[optimizer.history_at_step_start]

        self._start = (
            self.sizes, truncation.sizes, optimizer.sizes, INITIALIZATIONS[optimizer.initialization], info.dt,
            optimizer.history, particles_info, info.gravity, particles, scratch.inertia, truncation.state,
        )  # fmt: skip
        self._truncate = (truncation.sizes, truncation.state, pos, max_displacement)
        inputs = (
            forces.sizes, forces.default_terms, optimizer.sizes, dt, pos, pos_prev, scratch.inertia, particles_info,
            forces.elements, forces.buffers, optimizer.graph, optimizer.history, optimizer.scratch,
        )  # fmt: skip
        # The first iteration applies `history_at_step_start`; the template flags make it a kernel of its own
        self._inputs = {first: (*inputs[:3], clear_vectors and first, reset_scale and first, *inputs[3:]) for first in
                        (True, False)}  # fmt: skip
        self._update = (
            self.sizes, optimizer.sizes, optimizer.graph, optimizer.scratch, particles_info, pos, scratch.pos_before,
            truncation.state.displacement,
        )  # fmt: skip
        self._commit = (
            self.sizes, truncation.sizes, optimizer.sizes, truncation.state, max_displacement,
            optimizer.graph, optimizer.history, optimizer.scratch, particles_info, pos, scratch.pos_before,
            scratch.applied,
        )  # fmt: skip
        self._end = (
            self.sizes, optimizer.sizes, optimizer.initialization == "inertia-adaptive", info.dt, optimizer.history,
            particles_info, info.gravity, particles, state.errno, self._non_finite_code,
        )  # fmt: skip

        if self.body_contacts is not None:
            body = self.body_contacts
            self._detect_bodies = (
                body.cfg, _constant(options.soft_contact_gap), int(NedoErrorCode.NEDO_BODY_CONTACT_OVERFLOW),
                state.colliders, info.colliders, info.collider_meshes, body.records, state.errno,
            )  # fmt: skip
            self._body_forces = (
                body.cfg, _constant(options.friction_epsilon), _constant(options.soft_contact_ke),
                _constant(options.soft_contact_kd), _constant(options.soft_contact_mu),
                state.colliders, info.colliders, body.records,
            )  # fmt: skip
        if self.self_contact is not None:
            sc = self.self_contact
            query_radius, exclusion_radius = _constant(sc.query_radius), _constant(sc.exclusion_radius)
            edge_parallel_epsilon, inv_cell = _constant(sc.edge_parallel_epsilon), _constant(sc.inv_cell)
            relaxation = _constant(truncation.relaxation)
            force_law = (
                sc.contact_penalty, dt, _constant(sc.margin), _constant(options.soft_contact_ke),
                _constant(options.soft_contact_kd), _constant(options.soft_contact_mu),
                _constant(options.friction_epsilon), edge_parallel_epsilon,
            )  # fmt: skip
            detection = (
                query_radius, exclusion_radius, inv_cell, state.errno, self._vt_overflow_code, self._ee_overflow_code,
            )  # fmt: skip
            self._detect_pairs = (
                sc.sizes, sc.topology_data, sc.pairs, pos, query_radius, exclusion_radius, edge_parallel_epsilon,
                inv_cell, state.errno, self._vt_overflow_code, self._ee_overflow_code,
            )  # fmt: skip
            self._restart = (
                sc.sizes, sc.topology_data, sc.pairs, relaxation, *force_law, *detection, truncation.sizes,
                truncation.state, pos, max_displacement, pos_prev, forces.buffers.self_contact,
            )  # fmt: skip
            self._self_contact_commit = {
                next_force: (sc.sizes, next_force, sc.topology_data, sc.pairs, relaxation, *force_law,
                             pos_prev, forces.buffers.self_contact)
                for next_force in (True, False)
            }  # fmt: skip

        self._bind_launches(options.bound_launches)

    def _bind_launches(self, bound: bool) -> None:
        """Each kernel of the step on its arguments: a :class:`NedoBoundLaunch` with ``NedoOptions.bound_launches``,
        else quadrants' own call. The step start, whose pins' steps left change from call to call, stays a call.
        """
        if bound:
            check_bound_launch_support()
        launch = NedoBoundLaunch if bound else _PlainLaunch
        # With body shapes the particle contacts launch before the inputs kernel (see `step`), so it takes none
        bodies = self.body_contacts is not None and not self._shape_contacts
        self_contact = self.self_contact is not None
        self._launch_inputs = {
            first: launch(kernel_nedo_iteration_inputs_with_bodies, *self._body_forces, *self._inputs[first])
            if bodies
            else launch(kernel_nedo_iteration_inputs, *self._inputs[first])
            for first in (True, False)
        }
        self._launch_update = launch(kernel_nedo_iteration_update, *self._update)
        self._launch_end = launch(kernel_nedo_step_end, *self._end)
        if self_contact:
            self._launch_detect_pairs = launch(kernel_nedo_detect_self_contact, *self._detect_pairs)
            self._launch_restart = launch(kernel_nedo_self_contact_restart, *self._restart)
            self._launch_commit = {
                next_force: launch(
                    kernel_nedo_iteration_commit_with_self_contact,
                    *self._self_contact_commit[next_force],
                    *self._commit,
                )
                for next_force in (True, False)
            }
        else:
            self._launch_truncate = launch(kernel_nedo_truncate, *self._truncate)
            self._launch_commit = dict.fromkeys((True, False), launch(kernel_nedo_iteration_commit, *self._commit))

    def step(self, solver: "NedoSolver") -> None:
        rigid, particles = self.rigid, self.optimizer is not None

        # P2 and P3 of the bodies: their records at the step start (the particles' against the body shapes too), then
        # the body start, which overwrites the step-start poses
        if rigid is not None:
            rigid.detect()
            rigid.start()
        if particles:
            self._particles_start(solver)

        # P7: the iterations. Both updates of an iteration start from its iterate: the bodies' update and the
        # particles' read the same force evaluation, and neither reads the other's
        for k in range(self._iterations):
            if particles:
                if self._shape_contacts:
                    self._particle_contact_forces()
                self._launch_inputs[k == 0]()
            if rigid is not None:
                rigid.iterate(k == 0)
            if particles:
                self._network()
                self._launch_update()
                with without_fast_math():
                    self._launch_commit[k + 1 < self._iterations]()

        # P9, then P10
        if rigid is not None:
            rigid.finalize()
        if particles:
            self._launch_end()

    def _particles_start(self, solver: "NedoSolver") -> None:
        """P2 and P4 of the particles: detection at the step start, the truncation reference, the initialization and
        the pins, then the start of the iterate; with self-contact, P6 too: the pairs again at the start of the
        iterate, its reference and the self-contact force of the first iteration.
        """
        self_contact = self.self_contact is not None
        if self_contact:
            with without_fast_math():
                self._launch_detect_pairs()
        if self.body_contacts is not None:
            kernel_nedo_step_start_with_bodies(*self._detect_bodies, *self._start, solver.pin_steps_left)
        else:
            kernel_nedo_step_start(*self._start, solver.pin_steps_left)
        with without_fast_math():
            if self_contact:
                self._launch_restart()
            else:
                self._launch_truncate()

    def _particle_contact_forces(self) -> None:
        """The particles' contact forces of a scene with body shapes, before the inputs kernel: the colliders' (which
        the inputs kernel otherwise folds in), then the body shapes', which add to them and give the bodies their
        reaction.
        """
        pos, pos_prev = self._pos, self._pos_prev
        body_contact = self.forces.buffers.body_contact
        if self.body_contacts is not None:
            self.body_contacts.evaluate(pos, pos_prev, body_contact, self._dt)
        self.rigid.particle_contact_forces(body_contact)

    def _detect_self_contact(self, solver: "NedoSolver", pos) -> None:
        """The self-contact detection at ``pos`` on its own launch, with the solver's error codes: the reference step of
        the tests runs it; the folded step runs the same func in its kernels.
        """
        self.self_contact.detect(
            pos, errno=solver.nedo_state.errno, vt_error=self._vt_overflow_code, ee_error=self._ee_overflow_code
        )

    def flags_changed(self, solver: "NedoSolver") -> None:
        """Give every environment a fresh optimizer history (last gradient and update, initial log step scale) after
        a pin or an unpin; the adaptive scale stays, as in the PR (``NedoOptimizer.notify_flags_changed``). Nothing
        else of the stepper lasts from one step to the next.
        """
        if self.optimizer is not None:
            self.optimizer.notify_flags_changed()
