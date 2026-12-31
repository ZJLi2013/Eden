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
P4 initialization (:func:`func_nedo_initialize`): ``pos_prev`` (Newton's ``particle_q_prev``) is the step start,
   ``inertia`` the inertial target, the displacement from the reference the start of ``NedoOptions.initialization``.
   Without self-contact the reference is reset to the step start first. A kinematic particle (``ACTIVE`` clear or
   mass 0) moves to its pin target (:func:`~eden.engine.solvers.nedo.solver.func_nedo_pinned_position`): its iterate,
   inertial target and reference become that position, with no displacement, so every truncation of the step leaves
   it there. The truncation then writes the iterate ``pos = reference + displacement``
   (:class:`~eden.engine.solvers.nedo.collision.truncation.Truncation`); with self-contact and
   ``dat_init_max_passes > 1``, environments whose inertial prediction hits ``max_displacement`` run up to
   ``dat_init_max_passes - 1`` masked self-contact detection + truncation refresh passes toward ``target`` with no host
   readback.
P6 detection, with self-contact only: the pairs again at the iterate, and the reference reset to it.
   Standalone DAT can reuse a valid snapshot. On uninterrupted unpinned rollouts this can skip P2 as well.
   P4 then starts at the last accepted position while retaining the search sphere's original centre.
P7 ``NedoOptions.iterations`` iterations, each: the contact forces at the iterate, the force pass
   (:class:`~eden.engine.solvers.nedo.forces.NedoForcePass`); on the first iteration ``history_at_step_start``; the
   optimizer's inputs, the network, the update; truncation (without self-contact ``displacement += update``; with
   self-contact incremental planar DAT from ``pos_before`` along ``update`` ray-clamped into ``B(ref_pos,
   max_displacement)``), the applied change ``pos - pos_before`` and the optimizer's commit of the history (clamping
   ``log_scale <= log(max_displacement)`` under self-contact). Standalone DAT refreshes the pairs and reference
   for environments that exhaust the displacement budget before evaluating the next force.
P9 the adaptive scale of the next step (``"inertia-adaptive"`` only), from the step-start velocity.
P10 the velocity ``(pos - pos_prev) / dt``; an environment with a position that is not finite flags
   ``NEDO_NON_FINITE``, which Genesis raises at the start of the next step. A self-contact detection that drops pairs
   flags ``NEDO_SELF_CONTACT_VT_OVERFLOW`` or ``NEDO_SELF_CONTACT_EE_OVERFLOW`` the same way.

A change of the particle flags or masses after build (``NedoSolver.set_particles_pinned``) gives every environment a
fresh optimizer history (:meth:`NedoLearnedStepper.flags_changed`), as the PR's ``notify_model_changed`` does.

With NeDO bodies (:class:`~eden.engine.solvers.nedo.rigid.step.NedoRigidStep`, which lists the body phases) the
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

The network. With ``network_backend="auto"``, Newton checkpoints use Triton on CUDA ndarrays. Standalone
checkpoints and other backends use Quadrants. Explicit Triton also supports ROCm. Automatic precision chooses
TF32 for Triton where supported and FP32 otherwise. Triton reads and writes the optimizer's arrays through zero-copy torch
views made once at build, checked there for shape, layout and shared memory.

The launches. A step reads nothing back to the host: the iteration count, the detection schedule and every launch
size are fixed at build, and no array is allocated after it. Its loops run in a few ``graph=True`` kernels, each the
loops of several modules in order, replayed as one CUDA graph (``BRIEF.md``, "graph=True pattern"); each module's loop
is its own ``qd.func``, so the bits are those of the module's kernels launched one by one. Per iteration: the inputs
(body contact forces, force pass, network inputs), the network (Triton: a :class:`~.network.cuda_graph.NedoTorchGraph`
replay), the update, and the commit (truncation, applied change, optimizer commit, and with self-contact the
self-contact force of the next iteration). The truncation and the self-contact force compile without fast math
(:func:`~.collision.self_contact.without_fast_math`) and a kernel has one setting, so the update and the commit are two
kernels. Per step: with self-contact the P2 detection of the pairs; the start (body contact detection, truncation
reference, initialization, pins); P4 truncation (single-pass restart when ``dat_init_max_passes == 1``, else pass 0,
replayed masked refresh passes, and P6 detection + reference reset + first self-contact force); and the end (adaptive
scale, velocity). With NeDO bodies the
body modules and the particle-body contact forces launch one kernel each, and the particle inputs run without the
collider contact forces folded in (spec 12.2; task S3.8 folds them).
"""

import dataclasses
import math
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
    NedoBodyShapeContactRecords,
    func_nedo_body_contact_forces,
    func_nedo_body_shape_contact_forces,
    func_nedo_body_shape_contact_reaction,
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
    func_apply_incremental_truncation,
    func_apply_p4_truncation,
    func_apply_truncation,
    func_p4_prepare_pass,
    func_planar_truncation,
    func_planar_truncation_from,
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
    NedoRigidShapesInfo,
)
from eden.engine.solvers.nedo.forces import NedoForceBuffers, NedoForceElements, NedoForcePass, func_nedo_forces
from eden.engine.solvers.nedo.launch import NedoBoundLaunch, check_bound_launch_support
from eden.engine.solvers.nedo.network import NedoNetwork
from eden.engine.solvers.nedo.network.cuda_graph import NedoTorchGraph
from eden.engine.solvers.nedo.network.target import triton_precision
from eden.engine.solvers.nedo.optimizer import (
    HISTORY_AT_STEP_START,
    INITIALIZATIONS,
    TINY,
    NedoOptimizer,
    NedoOptimizerGraph,
    NedoOptimizerHistory,
    NedoOptimizerScratch,
    func_clear_particle_history,
    func_nedo_at_least,
    func_nedo_block_reduce,
    func_nedo_commit,
    func_nedo_evaluate_inputs,
    func_nedo_evaluate_update,
    func_nedo_group_rms,
    func_nedo_history_at_step_start,
    func_nedo_initialize,
    func_nedo_is_free,
    func_nedo_soft_clip,
    func_nedo_update_adaptive_scale,
)
from eden.engine.solvers.nedo.rigid.step import NedoRigidStep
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
    truncation: NedoTruncationState,
    steps_left: qd.template(),
):
    """Move each kinematic particle from the step start ``pos_prev`` to where its pin target takes it this NeDO step:
    the iterate, the inertial target and the truncation reference. Its displacement stays 0 (the initialization's),
    and the optimizer gives it no update, so the truncations of the step write it back to the same position. Also
    records the full P4 target ``ref_pos + displacement`` and clears the P4 multi-pass refresh flags.
    """
    for i_p, i_b in qd.ndrange(sizes.particles, sizes.envs):
        if i_p == 0:
            truncation.refresh_a[i_b] = 0
            truncation.refresh_b[i_b] = 0
        # Bit 1 of the flags is `data.PARTICLE_FLAG_ACTIVE`; free is ACTIVE and of positive mass
        if not ((particles_info.flags[i_p] & 1) != 0 and particles_info.mass[i_p] > qd.f32(0.0)):
            pinned = func_nedo_pinned_position(particles.pos_prev[i_p, i_b], particles.pin_target[i_p, i_b], steps_left)
            particles.pos[i_p, i_b] = pinned
            inertia[i_p, i_b] = pinned
            truncation.ref_pos[i_p, i_b] = pinned
        truncation.target[i_p, i_b] = truncation.ref_pos[i_p, i_b] + truncation.displacement[i_p, i_b]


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
    func_nedo_pin(sizes, particles_info, particles, inertia, truncation, steps_left)


def _step_kernel(func):
    """Share one implementation between the default graph and the plan's eager launch mode."""
    graph = qd.kernel(graph=True)(func)
    graph.eager = qd.kernel(graph=False)(func)
    return graph


@_step_kernel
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


@_step_kernel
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


@_step_kernel
def kernel_nedo_truncate(
    truncation_sizes: qd.template(), truncation: NedoTruncationState, pos: qd.Tensor, max_displacement: qd.Tensor
):
    """The truncation without self-contact (``t = 1`` everywhere, then the iterate); without fast math."""
    func_reset_ts(truncation_sizes, truncation)
    func_apply_truncation(truncation_sizes, truncation, pos, max_displacement[None])


@_step_kernel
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


@_step_kernel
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
    """Single-pass P4 + P6 restart (``dat_init_max_passes == 1``): P4 truncation against the P2 pairs, P6 detection at
    the truncated iterate, truncation reference there, and the first iteration's self-contact force; without fast math.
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


@_step_kernel
def kernel_nedo_resume(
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
    self_contact_sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    gamma: qd.Tensor,
    max_displacement: qd.Tensor,
):
    """P4 with a live snapshot. Only the uninterrupted, all-free standalone rollout can skip P2.

    The planar ray starts at the accepted position. The sphere stays centred at the last query.
    Keep the full target for subsequent P4 passes, even when the first pass clips the ray.
    """
    func_nedo_initialize(
        optimizer_sizes,
        initialization,
        dt,
        history,
        particles_info,
        gravity,
        particles.pos,
        particles.vel,
        particles.external_force,
        particles.pos_prev,
        inertia,
        truncation.displacement,
    )
    for i, b in qd.ndrange(sizes.particles, sizes.envs):
        truncation.target[i, b] = particles.pos_prev[i, b] + truncation.displacement[i, b]
    func_planar_truncation_from(
        self_contact_sizes,
        topology,
        pairs,
        particles.pos_prev,
        truncation.displacement,
        truncation.ts_bits,
        gamma[None],
    )
    func_apply_incremental_truncation(
        truncation_sizes,
        truncation,
        particles.pos_prev,
        truncation.displacement,
        particles.pos,
        max_displacement[None],
        True,
    )
    for b in range(sizes.envs):
        truncation.refresh_b[b] = truncation.refresh_a[b]


@_step_kernel
def kernel_nedo_p4_pass0(
    self_contact_sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    gamma: qd.Tensor,
    truncation_sizes: qd.template(),
    truncation: NedoTruncationState,
    pos: qd.Tensor,
    max_displacement: qd.Tensor,
):
    """Pass 0 of multi-pass P4 DAT: planar truncation against P2 pairs, setting ``truncation.refresh_b[b] = 1`` for
    every environment that hits ``max_displacement``; without fast math.
    """
    func_planar_truncation(self_contact_sizes, topology, pairs, truncation, gamma[None])
    func_apply_p4_truncation(
        truncation_sizes, truncation, pos, max_displacement[None], False, None, truncation.refresh_b
    )


@_step_kernel
def kernel_nedo_p4_refresh_pass(
    self_contact_sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    gamma: qd.Tensor,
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
    cur_refresh: qd.Tensor,
    nxt_refresh: qd.Tensor,
):
    """One masked P4 DAT refresh pass for environments where ``cur_refresh[b] != 0``: re-detect self-contact at the
    advanced iterate, reset ``ref_pos = pos`` and ``displacement = target - pos``, truncate, and set ``nxt_refresh``;
    compiled once and replayed per pass; without fast math.
    """
    func_detect_self_contact(
        self_contact_sizes, topology, pairs, pos, query_radius[None], exclusion_radius[None],
        edge_parallel_epsilon[None], inv_cell[None], errno, vt_error, ee_error, True, cur_refresh,
    )  # fmt: skip
    func_p4_prepare_pass(truncation_sizes, pos, truncation, cur_refresh, nxt_refresh)
    func_planar_truncation_from(
        self_contact_sizes, topology, pairs, truncation.ref_pos, truncation.displacement, truncation.ts_bits,
        gamma[None], True, cur_refresh,
    )  # fmt: skip
    func_apply_p4_truncation(truncation_sizes, truncation, pos, max_displacement[None], True, cur_refresh, nxt_refresh)


@_step_kernel
def kernel_nedo_p6_restart(
    reuse: qd.template(),
    refresh: qd.Tensor,
    self_contact_sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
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
    pos_prev: qd.Tensor,
    self_contact_force: qd.Tensor,
):
    """P6 after multi-pass P4: self-contact detection at the initial iterate, reset truncation reference there, and the
    first iteration's self-contact force; without fast math.
    """
    func_detect_self_contact(
        self_contact_sizes, topology, pairs, pos, query_radius[None], exclusion_radius[None],
        edge_parallel_epsilon[None], inv_cell[None], errno, vt_error, ee_error, reuse, refresh,
    )  # fmt: skip
    for i, b in qd.ndrange(truncation_sizes.particles, truncation_sizes.envs):
        if not reuse or refresh[b] != 0:
            truncation.ref_pos[i, b] = pos[i, b]
            truncation.displacement[i, b] = qd.Vector.zero(qd.f32, 3)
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
    gravity: qd.template() = None,
):
    """The force pass, ``history_at_step_start`` (the first iteration's variant only) and the network's inputs."""
    if qd.static(optimizer_sizes.separate_gravity):
        func_nedo_forces(
            force_sizes, terms, dt, pos, pos_prev, inertia, particles_info, elements, forces, gravity, True
        )
    else:
        func_nedo_forces(force_sizes, terms, dt, pos, pos_prev, inertia, particles_info, elements, forces)
    if qd.static(clear_vectors or reset_scale):
        func_nedo_history_at_step_start(optimizer_sizes, clear_vectors, reset_scale, graph, history)
    func_nedo_evaluate_inputs(optimizer_sizes, True, graph, history, scratch, particles_info, forces.force, pos)


@_step_kernel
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
    gravity: qd.Tensor,
):
    """:func:`func_nedo_iteration_inputs`; fast math."""
    func_nedo_iteration_inputs(
        force_sizes, terms, optimizer_sizes, clear_vectors, reset_scale, dt[None], pos, pos_prev, inertia,
        particles_info, elements, forces, graph, history, scratch, gravity,
    )  # fmt: skip


@_step_kernel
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


@_step_kernel
def kernel_nedo_iteration_inputs_coupled(
    shapes_cfg: qd.template(),
    body_q: qd.Tensor,
    body_prev: qd.Tensor,
    com: qd.Tensor,
    shapes: NedoRigidShapesInfo,
    contacts: NedoBodyShapeContactRecords,
    reaction: qd.Tensor,
    torque: qd.Tensor,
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
    func_nedo_body_shape_contact_forces(
        shapes_cfg,
        dt[None],
        friction_epsilon[None],
        soft_ke[None],
        soft_kd[None],
        soft_mu[None],
        pos,
        pos_prev,
        particles_info,
        body_q,
        body_prev,
        com,
        shapes,
        contacts,
        forces.body_contact,
    )
    func_nedo_body_shape_contact_reaction(shapes_cfg, shapes, contacts, reaction, torque)
    func_nedo_iteration_inputs(
        force_sizes, terms, optimizer_sizes, clear_vectors, reset_scale, dt[None], pos, pos_prev, inertia,
        particles_info, elements, forces, graph, history, scratch,
    )  # fmt: skip


@qd.func
def func_commit_free_motion(
    sizes: qd.template(),
    os: qd.template(),
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
    optimizer: NedoOptimizerScratch,
    info: NedoParticlesInfo,
    pos: qd.template(),
    state: NedoTruncationState,
    applied: qd.template(),
    pos_before: qd.template() = None,
    save_before: qd.template() = False,
):
    """Apply an uncapped update and retain the pre-update position for diagnostics."""
    func_nedo_evaluate_update(os, graph, optimizer, info)
    # Standalone NeDO adds the proposed update to the current iterate. Store the
    # realized difference after rounding, especially important near equilibrium.
    for i, b in qd.ndrange(sizes.particles, sizes.envs):
        before = pos[i, b]
        if qd.static(os.inputs == 22 and save_before):
            pos_before[i, b] = before
        after = before
        if qd.static(os.separate_gravity):
            after = before + optimizer.update[i, b]
            state.displacement[i, b] = after - state.ref_pos[i, b]
        else:
            # Newton instead accumulates all increments relative to the substep start.
            delta = state.displacement[i, b] + optimizer.update[i, b]
            state.displacement[i, b] = delta
            after = state.ref_pos[i, b] + delta
        pos[i, b] = after
        applied[i, b] = after - before
    func_nedo_commit(os, graph, history, optimizer, info, applied)


@_step_kernel
def kernel_commit_uncapped(
    sizes: qd.template(),
    os: qd.template(),
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
    optimizer: NedoOptimizerScratch,
    info: NedoParticlesInfo,
    pos: qd.Tensor,
    state: NedoTruncationState,
    applied: qd.Tensor,
):
    func_commit_free_motion(sizes, os, graph, history, optimizer, info, pos, state, applied)


@qd.func
def func_small_world_commit(
    os: qd.template(),
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
    scratch: NedoOptimizerScratch,
    info: NedoParticlesInfo,
    pos: qd.template(),
    state: NedoTruncationState,
    applied: qd.template(),
):
    """One block per small standalone world. The block shares the history reset decision."""
    qd.loop_config(block_dim=os.threads)
    for tid in range(qd.static(os.envs * os.threads)):
        b, t = tid // os.threads, tid % os.threads
        bad = 0
        for r in qd.static(range(2)):
            i = r * os.threads + t
            if i < os.particles:
                step = qd.Vector.zero(qd.f32, 3)
                valid = 1
                if func_nedo_is_free(info, i):
                    for k in qd.static(range(3)):
                        step[k] = qd.exp(scratch.new_log_scale[0, b, k]) * scratch.direction[i, b, k]
                        if not qd_isfinite(step[k]):
                            valid = 0
                scratch.proposed[i, b] = step
                if valid == 0:
                    step = qd.Vector.zero(qd.f32, 3)
                    bad = 1
                before = pos[i, b]
                after = before + step
                pos[i, b] = after
                scratch.update[i, b] = step
                state.displacement[i, b] = after - state.ref_pos[i, b]
                applied[i, b] = after - before
                if not (qd_isfinite(scratch.gradient[i, b]) and qd_isfinite(applied[i, b])):
                    bad = 1
        bad = func_nedo_block_reduce(bad, t, os, qd.i32, "max")
        for k in qd.static(range(3)):
            if not qd_isfinite(scratch.new_log_scale[0, b, k]):
                bad = 1
        for r in qd.static(range(2)):
            i = r * os.threads + t
            if i < os.particles:
                history.last_gradient[i, b] = scratch.gradient[i, b]
                history.last_update[i, b] = applied[i, b]
                if bad != 0:
                    func_clear_particle_history(os, history, i, b)
        if t == 0:
            scratch.flag[0, b] = bad
            for k in qd.static(range(3)):
                history.log_scale[0, k, b] = qd.select(
                    bad != 0, graph.initial_log_scale[None], scratch.new_log_scale[0, b, k]
                )


@qd.func
def func_small_world_inputs(
    os: qd.template(),
    history: NedoOptimizerHistory,
    scratch: NedoOptimizerScratch,
    info: NedoParticlesInfo,
    forces: qd.template(),
):
    """Normalize a world-space gradient in one block, without frame or inter-block kernels."""
    qd.loop_config(block_dim=os.threads)
    for tid in range(qd.static(os.envs * os.threads)):
        b, t = tid // os.threads, tid % os.threads
        peak = qd.f32(0.0)
        count = 0
        for r in qd.static(range(2)):
            i = r * os.threads + t
            if i < os.particles:
                g = qd.Vector.zero(qd.f32, 3)
                if func_nedo_is_free(info, i):
                    g = -forces[i, b]
                    count += 1
                scratch.gradient[i, b] = g
                peak = qd.max(peak, qd.max(qd.abs(g[0]), qd.max(qd.abs(g[1]), qd.abs(g[2]))))
        peak = func_nedo_block_reduce(peak, t, os, qd.f32, "max")
        count = func_nedo_block_reduce(count, t, os, qd.i32, "sum")
        divisor = qd.select(peak > 0.0, peak, 1.0)
        total = qd.f32(0.0)
        for r in qd.static(range(2)):
            i = r * os.threads + t
            if i < os.particles:
                g = scratch.gradient[i, b] / divisor
                total += g.dot(g)
        total = func_nedo_block_reduce(total, t, os, qd.f32, "sum")
        rms = func_nedo_group_rms(peak, total, count)
        if t == 0:
            scratch.rms[0, b] = rms
            for k in qd.static(range(3)):
                scratch.log_scale[0, b, k] = history.log_scale[0, k, b]
        for r in qd.static(range(2)):
            i = r * os.threads + t
            if i < os.particles:
                for k in qd.static(range(3)):
                    scale = func_nedo_at_least(qd.exp(history.log_scale[0, k, b]), qd.f32(TINY))
                    scratch.features[i, b, k] = func_nedo_soft_clip(scratch.gradient[i, b][k] / rms)
                    scratch.features[i, b, k + 3] = func_nedo_soft_clip(history.last_gradient[i, b][k] / rms)
                    scratch.features[i, b, k + 6] = func_nedo_soft_clip(history.last_update[i, b][k] / scale)


@_step_kernel
def kernel_free_iteration(
    next_inputs: qd.template(),
    sizes: qd.template(),
    state: NedoTruncationState,
    applied: qd.Tensor,
    fs: qd.template(),
    terms: qd.template(),
    os: qd.template(),
    dt: qd.Tensor,
    pos: qd.Tensor,
    pos_prev: qd.Tensor,
    inertia: qd.Tensor,
    info: NedoParticlesInfo,
    elements: NedoForceElements,
    forces: NedoForceBuffers,
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
    optimizer: NedoOptimizerScratch,
    gravity: qd.Tensor,
    pos_before: qd.Tensor,
):
    """Group all work between two Triton network calls in a single Quadrants graph."""
    if qd.static(os.separate_gravity and os.groups == 1 and os.threads > 1 and os.particles <= 2 * os.threads):
        func_small_world_commit(os, graph, history, optimizer, info, pos, state, applied)
        if qd.static(next_inputs):
            func_nedo_forces(fs, terms, dt[None], pos, pos_prev, inertia, info, elements, forces, gravity, True)
            func_small_world_inputs(os, history, optimizer, info, forces.force)
    else:
        func_commit_free_motion(sizes, os, graph, history, optimizer, info, pos, state, applied, pos_before, True)
        if qd.static(next_inputs):
            func_nedo_iteration_inputs(
                fs,
                terms,
                os,
                False,
                False,
                dt[None],
                pos,
                pos_prev,
                inertia,
                info,
                elements,
                forces,
                graph,
                history,
                optimizer,
                gravity,
            )


@_step_kernel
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


@_step_kernel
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


@_step_kernel
def kernel_nedo_iteration_commit_with_self_contact(
    self_contact_sizes: qd.template(),
    next_force: qd.template(),
    refresh_contacts: qd.template(),
    accumulated: qd.template(),
    query_radius: qd.Tensor,
    exclusion_radius: qd.Tensor,
    inv_cell: qd.Tensor,
    errno: qd.Tensor,
    vt_error: qd.i32,
    ee_error: qd.i32,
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
    max_log_scale: qd.Tensor,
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
    """Newton's coupled step and 22-feature model truncate motion from the detection pose.
    The standalone and multi-pass paths use incremental DAT with a scale cap.
    """
    if qd.static(accumulated):
        func_planar_truncation(self_contact_sizes, topology, pairs, truncation, gamma[None])
        func_nedo_iteration_commit(
            sizes,
            truncation_sizes,
            optimizer_sizes,
            truncation,
            max_displacement[None],
            graph,
            history,
            scratch,
            particles_info,
            pos,
            pos_before,
            applied,
        )
    else:
        func_planar_truncation_from(
            self_contact_sizes, topology, pairs, pos_before, scratch.update, truncation.ts_bits, gamma[None]
        )
        func_apply_incremental_truncation(
            truncation_sizes,
            truncation,
            pos_before,
            scratch.update,
            pos,
            max_displacement[None],
            qd.static(refresh_contacts),
        )
        func_nedo_applied(sizes, pos, pos_before, applied)
        func_nedo_commit(optimizer_sizes, graph, history, scratch, particles_info, applied, True, max_log_scale[None])
    if qd.static(refresh_contacts):
        # Rebuild only lanes whose accepted update exhausted the DAT search radius.
        # The next force evaluation must see the new pairs and the new reference together.
        func_detect_self_contact(
            self_contact_sizes, topology, pairs, pos, query_radius[None], exclusion_radius[None],
            edge_parallel_epsilon[None], inv_cell[None], errno, vt_error, ee_error, True, truncation.refresh_a,
        )  # fmt: skip
        for i, b in qd.ndrange(sizes.particles, sizes.envs):
            if truncation.refresh_a[b] != 0:
                truncation.ref_pos[i, b] = pos[i, b]
                truncation.displacement[i, b] = qd.Vector.zero(qd.f32, 3)
    if qd.static(next_force):
        func_self_contact_force(
            self_contact_sizes, topology, pairs, pos, pos_prev, self_contact_force, contact_penalty, dt[None],
            band[None], ke[None], kd[None], mu[None], friction_epsilon[None], edge_parallel_epsilon[None],
        )  # fmt: skip


# ------------------------------------------------------------------------------------------------- P9 and P10


@_step_kernel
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
            f"a CUDA or ROCm GPU.\n{fix}"
        )
    # Verify memory sharing on a single scalar element (avoiding cloning/copying the entire tensor at build time)
    probe = view.reshape(-1)[0]
    saved = probe.item()
    sentinel = 1.5 if saved != 1.5 else 2.5
    probe.fill_(sentinel)
    shares = bool(np.asarray(array.to_numpy(), dtype=np.float32).reshape(-1)[0] == sentinel)
    probe.fill_(saved)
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
        new_log_scale, *, single_body=False,
    ):  # fmt: skip
        from eden.engine.solvers.nedo.network.triton import NedoTritonNetwork  # optional dependency

        if single_body and topology.node_count == n_envs == topology.edge_count == 1:
            from eden.engine.solvers.nedo.network.single_body import SingleBodyNetwork

            self.network = SingleBodyNetwork(checkpoint, gs.device)
        else:
            self.network = NedoTritonNetwork(checkpoint, topology, n_envs, precision=precision, device=gs.device)
        vectors, scales = checkpoint.settings["vector_size"], checkpoint.settings["scale_size"]
        inputs = checkpoint.settings["input_size"]
        nodes, groups = topology.node_count, topology.group_count
        self._features = _shared_view(features, (nodes, n_envs, inputs), "features")
        self._log_scale = _shared_view(log_scale, (groups, n_envs, scales), "log_scale")
        self._direction = _shared_view(direction, (nodes, n_envs, vectors), "direction")
        self._new_log_scale = _shared_view(new_log_scale, (groups, n_envs, scales), "new_log_scale")
        # The views live as long as the stepper, so one capture serves every iteration (first call: capture)
        self.use_graph = True
        self._graph = NedoTorchGraph(self.forward, outputs=(self._direction, self._new_log_scale))

    def paired_graph(self, other):
        """Capture independent optimizer networks on two streams, joined before the next Quadrants launch. On ROCm
        both go on one stream.
        """
        if torch.version.hip is not None:
            # A replayed HIP graph with two streams can start before the Quadrants kernels that write its inputs end
            def forward():
                other.forward()
                self.forward()
        else:
            stream = torch.cuda.Stream(device=self._direction.device)

            def forward():
                main = torch.cuda.current_stream(stream.device)
                stream.wait_stream(main)
                with torch.cuda.stream(stream):
                    other.forward()
                self.forward()
                main.wait_stream(stream)

        return NedoTorchGraph(
            forward, outputs=(self._direction, self._new_log_scale, other._direction, other._new_log_scale)
        )

    def arrays(self) -> dict[str, Any]:
        # Torch tensors, freed with the stepper
        return {}

    def forward(self) -> None:
        """One eager call: its launches, uncaptured."""
        self.network.forward(self._features, self._log_scale, self._direction, self._new_log_scale)

    def __call__(self) -> None:
        """The captured launches, replayed; the first call captures them."""
        if self.use_graph:
            self._graph()
        else:
            self.forward()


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
        self._scatter_contacts = False
        self._prescribed_cloth = False
        self._distance_bins = False
        self.network_backend: str | None = None
        self.precision: str | None = None
        self._network = None
        self._dt = 0.0
        self._iterations = 0
        self._init_passes = 1
        self._continuous = False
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
        self._init_passes = options.dat_init_max_passes
        self._dat = options.dat
        if not self._dat and options.checkpoint_format != "standalone":
            raise ValueError("dat=False requires checkpoint_format='standalone'.")
        # The solver's step duration, already rounded to float32
        self._dt = float(solver.nedo_info.dt.to_numpy())
        if solver.n_bodies:
            # The bodies first: the particle force pass sums the body-shape contact when the bodies have it
            weights = self._load_checkpoint(options.rigid_checkpoint, "NeDORigid", "rigid_checkpoint")
            self.rigid = NedoRigidStep(
                solver,
                weights,
                self._rigid_network_factory(backend, precision, options),
                history_at_step_start=options.rigid_history_at_step_start,
                non_finite_code=int(NedoErrorCode.NEDO_RIGID_NON_FINITE),
            )
            self.rigid.register(solver)
        if solver.n_particles:
            self._build_particles(solver, backend, precision)

    def _contact_topology(self, model, threshold):
        return SelfContactTopology.from_model(model, threshold=threshold)

    def _build_particles(self, solver: "NedoSolver", backend: str, precision: str) -> None:
        """The modules of the particles' step, their registration and the bound launches."""
        options = solver.options
        model = solver.model
        n_envs = solver.n_envs_
        standalone = options.checkpoint_format == "standalone"
        if standalone:
            from eden.engine.solvers.nedo.checkpoint import load_standalone_checkpoint

            weights = load_standalone_checkpoint(fetch_nedo_weights(options.checkpoint))
        else:
            weights = self._load_checkpoint(options.checkpoint, "NeDODeformable", "checkpoint")
        # Newton detects again after one capped prediction. Subsequent updates
        # accumulate from that detection pose until the end of the step.
        newton_dat = not standalone and (weights.settings["input_size"] == 22 or self.rigid is not None)
        if newton_dat and "dat_init_max_passes" not in options.model_fields_set:
            self._init_passes = 1
        self._accumulated_dat = newton_dat and self._init_passes == 1
        self._shape_contacts = self._shape_contacts or (
            self.rigid is not None and self.rigid.shape_contacts is not None
        )

        self.forces = NedoForcePass(
            model,
            n_envs,
            body_contact=solver.n_colliders > 0 or self._shape_contacts,
            self_contact=options.enable_self_contact,
            standalone=standalone,
        )
        self.optimizer = NedoOptimizer.from_model(
            model,
            n_envs,
            weights.initial_log_scale[0],
            initialization=options.initialization,
            scales=weights.settings["scale_size"],
            inputs=weights.settings["input_size"],
            separate_gravity=(
                standalone
                and not options.enable_self_contact
                and not solver.n_colliders
                and self.rigid is None
                and type(self) is NedoLearnedStepper
            ),
            velocity_decay=math.exp(-options.damping_rate * self._dt),
            history_at_step_start=(
                "carry"
                if standalone
                or (weights.settings["history_window"] == 3 and "history_at_step_start" not in options.model_fields_set)
                else options.history_at_step_start
            ),
        )
        if solver.n_colliders > 0:
            self.body_contacts = NedoBodyContacts(solver)
        if options.enable_self_contact:
            topology = self._contact_topology(model, options.topological_contact_filter_threshold)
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
                surface_only=standalone and model.tet_count > 0,
                counting=options.collision_backend == "counting",
                standalone=standalone and options.contact_penalty == "cubic",
                scatter=self._scatter_contacts,
                prescribed_cloth=self._prescribed_cloth,
                distance_bins=self._distance_bins,
            )
        self.truncation = Truncation(
            solver.n_particles,
            n_envs,
            self.self_contact if self._dat else None,
            options.dat_conservative_bound_relaxation,
        )
        self.scratch = NedoStepperScratch(sizes={"particles": solver.n_particles, "envs": n_envs}, env_first=False)
        self.sizes = StepperSizes(particles=solver.n_particles, envs=n_envs)
        self._network = self._make_network(options, weights, self.optimizer)
        self._build_auxiliary_optimizer(solver, weights)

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

    def _build_auxiliary_optimizer(self, solver, weights):
        """Optional second surface using the same learned weights."""

    def _make_network(self, options, weights, optimizer):
        backend, precision = self._resolve_network(options)
        if backend == "triton":
            scratch = optimizer.scratch
            network = _TritonNetwork(
                weights, optimizer.topology, optimizer.n_envs, precision, scratch.features, scratch.log_scale,
                scratch.direction, scratch.new_log_scale,
            )  # fmt: skip
        else:
            network = _QuadrantsNetwork(weights, optimizer.topology, optimizer.n_envs, optimizer)

        if backend == "quadrants":
            network.network.use_graph = options.cuda_graph
        else:
            network.use_graph = options.cuda_graph

        return network

    @staticmethod
    def _rigid_network_factory(backend: str, precision: str, options):
        """``make_network`` of :class:`NedoRigidStep`: the network of the rigid optimizer's arrays on this backend."""

        def make(weights: NedoCheckpoint, topology, optimizer) -> "_QuadrantsNetwork | _TritonNetwork":
            if backend == "triton":
                scratch = optimizer.scratch
                network = _TritonNetwork(
                    weights, topology, optimizer.n_envs, precision, scratch.features, scratch.log_scale,
                    scratch.network_direction, scratch.new_log_scale, single_body=options.rigid_single_body_gemv,
                )  # fmt: skip
                network.use_graph = options.cuda_graph
                return network
            network = _QuadrantsNetwork(weights, topology, optimizer.n_envs, optimizer)
            network.network.use_graph = options.cuda_graph
            return network

        return make

    @staticmethod
    def _resolve_network(options) -> tuple[str, str]:
        """The network backend and precision the options ask for on this Genesis backend."""
        backend = options.network_backend
        if options.checkpoint_format == "standalone" and backend == "auto":
            backend = "quadrants"
        if backend == "auto":
            backend = "triton" if (gs.backend == gs.cuda and gs.use_ndarray) else "quadrants"
        if backend == "triton":
            if gs.backend not in (gs.cuda, gs.amdgpu) or not gs.use_ndarray or not gs.use_zerocopy.is_supported:
                gs.raise_exception(
                    "NedoOptions(network_backend='triton') requires CUDA or ROCm with zero-copy ndarrays. "
                    f"Genesis is using {gs.backend}, use_ndarray={gs.use_ndarray}, use_zerocopy={gs.use_zerocopy}.\n"
                    "Fix: use network_backend='quadrants' or enable GPU ndarrays and zero-copy views."
                )
            return backend, triton_precision(options.precision, gs.device)
        precision = options.precision
        if precision == "auto":
            precision = "fp32"
        if precision in ("tf32", "fp16"):
            gs.raise_exception(
                f"NedoOptions(precision={precision!r}) is a precision of the Triton network, and the network runs in "
                f"quadrants here (network_backend={options.network_backend!r} on {gs.backend}).\n"
                "Fix: use precision='fp32' or 'auto' with Quadrants, or network_backend='triton' on CUDA or ROCm."
            )
        return backend, precision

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
        self._gravity = info.gravity
        self._free_iteration = None
        if (
            (optimizer.sizes.separate_gravity or (self.network_backend == "triton" and optimizer.sizes.inputs == 22))
            and type(self) is NedoLearnedStepper
            and self.rigid is None
            and self.body_contacts is None
            and self.self_contact is None
            and truncation.max_displacement == math.inf
        ):
            self._free_iteration = (
                self.sizes,
                truncation.state,
                scratch.applied,
                *inputs,
                info.gravity,
                scratch.pos_before,
            )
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
            self._resume = (*self._start, sc.sizes, sc.topology_data, sc.pairs, relaxation, max_displacement)
            self._p4_pass0 = (
                sc.sizes, sc.topology_data, sc.pairs, relaxation, truncation.sizes, truncation.state, pos,
                max_displacement,
            )  # fmt: skip
            p4_refresh_base = (
                sc.sizes, sc.topology_data, sc.pairs, relaxation, edge_parallel_epsilon, *detection, truncation.sizes,
                truncation.state, pos, max_displacement,
            )  # fmt: skip
            self._p4_refresh = (
                (*p4_refresh_base, truncation.state.refresh_a, truncation.state.refresh_b),
                (*p4_refresh_base, truncation.state.refresh_b, truncation.state.refresh_a),
            )
            # P4 writes B first, then alternates A and B. A final clipped pass requires a fresh list.
            self._p6_restart = (
                options.reuse_contacts and self._dat and options.checkpoint_format == "standalone",
                truncation.state.refresh_b if self._init_passes % 2 else truncation.state.refresh_a,
                sc.sizes, sc.topology_data, sc.pairs, *force_law, *detection, truncation.sizes, truncation.state, pos,
                pos_prev, forces.buffers.self_contact,
            )  # fmt: skip
            max_log_scale = _constant(math.log(truncation.max_displacement))
            self._self_contact_commit = {
                next_force: (sc.sizes, next_force, options.checkpoint_format == "standalone",
                             self._accumulated_dat, *detection,
                             sc.topology_data, sc.pairs, relaxation, *force_law,
                             pos_prev, forces.buffers.self_contact, max_log_scale)
                for next_force in (True, False)
            }  # fmt: skip

        self._uncapped = None
        if (
            self.rigid is not None
            and self.self_contact is None
            and truncation.max_displacement == math.inf
            and self.network_backend == "triton"
            and options.cuda_graph
            and options.bound_launches
        ):
            self._uncapped = NedoBoundLaunch(
                kernel_commit_uncapped,
                self.sizes,
                optimizer.sizes,
                optimizer.graph,
                optimizer.history,
                optimizer.scratch,
                particles_info,
                pos,
                truncation.state,
                scratch.applied,
            )
        self._coupled = None
        if self._shape_contacts and self.rigid is not None and self.body_contacts is not None and gs.backend == gs.cuda:
            shapes = self.rigid.shape_contacts
            b, rb = solver.nedo_bodies, solver.nedo_rigid_info
            forces_rb = self.rigid.forces.buffers
            self._coupled = (
                shapes.cfg,
                b.q,
                b.q_prev,
                rb.bodies.com,
                rb.shapes,
                shapes.records,
                forces_rb.soft_contact_force,
                forces_rb.soft_contact_torque,
            )
        self._paired = None
        if options.cuda_graph and self.rigid is not None and isinstance(self._network, _TritonNetwork):
            self._paired = self._network.paired_graph(self.rigid.network)
        self._cuda_graph = options.cuda_graph
        # A multi-launch eager kernel does not have a single replayable launch context.
        self._bind_launches(options.bound_launches and self._cuda_graph)

    def _bind_launches(self, bound: bool) -> None:
        """Each kernel of the step on its arguments: a :class:`NedoBoundLaunch` with ``NedoOptions.bound_launches``,
        else quadrants' own call. The step start, whose pins' steps left change from call to call, stays a call.
        """
        if bound:
            check_bound_launch_support()
        wrapper = NedoBoundLaunch if bound else _PlainLaunch

        def launch(kernel, *args):
            return wrapper(kernel if self._cuda_graph else kernel.eager, *args)

        start = kernel_nedo_step_start_with_bodies if self.body_contacts is not None else kernel_nedo_step_start
        self._start_kernel = start if self._cuda_graph else start.eager

        # With body shapes the particle contacts launch before the inputs kernel (see `step`), so it takes none
        bodies = self.body_contacts is not None and not self._shape_contacts
        self_contact = self.self_contact is not None
        self._launch_inputs = {
            first: launch(kernel_nedo_iteration_inputs_with_bodies, *self._body_forces, *self._inputs[first])
            if bodies
            else launch(kernel_nedo_iteration_inputs, *self._inputs[first], self._gravity)
            for first in (True, False)
        }
        if self._coupled is not None:
            self._launch_inputs = {
                first: launch(kernel_nedo_iteration_inputs_coupled, *self._coupled, *self._body_forces, *args)
                for first, args in self._inputs.items()
            }
        if self._free_iteration is not None:
            self._launch_free = {
                more: launch(kernel_free_iteration, more, *self._free_iteration) for more in (True, False)
            }
        self._launch_update = launch(kernel_nedo_iteration_update, *self._update)
        self._launch_end = launch(kernel_nedo_step_end, *self._end)
        if self_contact and self._dat:
            self._launch_detect_pairs = launch(kernel_nedo_detect_self_contact, *self._detect_pairs)
            if self._init_passes == 1:
                self._launch_restart = launch(kernel_nedo_self_contact_restart, *self._restart)
            else:
                self._launch_resume = launch(kernel_nedo_resume, *self._resume)
                self._launch_p4_pass0 = launch(kernel_nedo_p4_pass0, *self._p4_pass0)
                self._launch_p4_refresh = (
                    launch(kernel_nedo_p4_refresh_pass, *self._p4_refresh[0]),
                    launch(kernel_nedo_p4_refresh_pass, *self._p4_refresh[1]),
                )
                self._launch_p6_restart = launch(kernel_nedo_p6_restart, *self._p6_restart)
            self._launch_commit = {
                next_force: launch(
                    kernel_nedo_iteration_commit_with_self_contact,
                    *self._self_contact_commit[next_force],
                    *self._commit,
                )
                for next_force in (True, False)
            }
        else:
            if self_contact:
                self._launch_p6_restart = launch(kernel_nedo_p6_restart, *self._p6_restart)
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
            if self._free_iteration is not None:
                self._launch_inputs[True]()
                for k in range(self._iterations):
                    self._network()
                    self._launch_free[k + 1 < self._iterations]()
                self._launch_end()
                return

        # P7: the iterations. Both updates of an iteration start from its iterate: the bodies' update and the
        # particles' read the same force evaluation, and neither reads the other's
        for k in range(self._iterations):
            if particles:
                if self._shape_contacts and self._coupled is None:
                    self._particle_contact_forces()
                self._launch_inputs[k == 0]()
            if rigid is not None:
                rigid.iterate(k == 0, self._paired if particles else None)
            if particles:
                if self._paired is None:
                    self._network()
                if self._uncapped is not None:
                    self._uncapped()
                    continue
                self._launch_update()
                with without_fast_math():
                    self._launch_commit[k + 1 < self._iterations]()
                    if not self._dat and self.self_contact is not None and k + 1 < self._iterations:
                        opts = solver.options
                        self.self_contact.force(
                            self._pos,
                            self._pos_prev,
                            self.forces.buffers.self_contact,
                            dt=self._dt,
                            ke=opts.soft_contact_ke,
                            kd=opts.soft_contact_kd,
                            mu=opts.soft_contact_mu,
                            friction_epsilon=opts.friction_epsilon,
                        )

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
        self_contact = self.self_contact is not None and self._dat
        if self_contact and self._continuous:
            with without_fast_math():
                self._launch_resume()
                self._finish_p4()
            return
        if self_contact:
            with without_fast_math():
                self._launch_detect_pairs()
        if self.body_contacts is not None:
            self._start_kernel(*self._detect_bodies, *self._start, solver.pin_steps_left)
        else:
            self._start_kernel(*self._start, solver.pin_steps_left)
        with without_fast_math():
            if self_contact:
                if self._init_passes == 1:
                    self._launch_restart()
                else:
                    self._launch_p4_pass0()
                    self._finish_p4()
            else:
                self._launch_truncate()
                if self.self_contact is not None:
                    self._launch_p6_restart()

    def _finish_p4(self):
        for pass_idx in range(1, self._init_passes):
            self._launch_p4_refresh[pass_idx & 1]()
        self._launch_p6_restart()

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

    def flags_changed(self, solver: "NedoSolver") -> None:
        """Give every environment a fresh optimizer history (last gradient and update, initial log step scale) after
        a pin or an unpin; the adaptive scale stays, as in the PR (``NedoOptimizer.notify_flags_changed``). Nothing
        else of the stepper lasts from one step to the next.
        """
        if self.optimizer is not None:
            self.optimizer.notify_flags_changed()
