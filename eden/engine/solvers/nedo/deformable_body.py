"""Co-simulation of a recorded collision surface and a garment."""

import math
from dataclasses import dataclass

import numpy as np
import quadrants as qd
from genesis.utils.data import ENVS, Data, DataKind, field

from eden.engine.solvers.nedo.collision.self_contact import (
    NedoSelfContactPairs,
    NedoSelfContactTopology,
    _array,
    func_detect_self_contact,
    func_scatter_contact_force,
    without_fast_math,
)
from eden.engine.solvers.nedo.collision.truncation import NedoTruncationState, func_incremental_position
from eden.engine.solvers.nedo.constraints import ConstraintRows, func_attachment_force, func_seam_force
from eden.engine.solvers.nedo.data import NedoParticlesInfo
from eden.engine.solvers.nedo.forces import NedoForceBuffers, NedoForceElements, func_membrane_forces
from eden.engine.solvers.nedo.model import bending_edges, nedo_graph
from eden.engine.solvers.nedo.motion import (
    VERTICES,
    JointProjection,
    JointScratch,
    MotionState,
    func_joint_limits,
    func_pack,
)
from eden.engine.solvers.nedo.network.quadrants import NetworkBuffers, NetworkGraph, NetworkWeights, func_forward
from eden.engine.solvers.nedo.optimizer import (
    NedoOptimizer,
    NedoOptimizerData,
    NedoOptimizerGraph,
    NedoOptimizerHistory,
    NedoOptimizerScratch,
    func_nedo_commit,
    func_nedo_evaluate_inputs,
    func_nedo_evaluate_update,
    func_nedo_history_at_step_start,
)
from eden.engine.solvers.nedo.stepper import _step_kernel, func_nedo_iteration_inputs


@dataclass(frozen=True)
class DeformableBodyConfig:
    target_stiffness: float = 100.0
    membrane_stiffness: float = 800.0
    regularization: str = "membrane"
    refresh_interval: int | None = None
    init_substeps: int = 8
    self_contact: bool = False
    distance_bins: bool = False
    iteration_graph: bool = False
    query_radius_scale: float = 1.2

    def __post_init__(self):
        if self.regularization not in ("membrane", "laplacian", "none"):
            raise ValueError(f"Unknown body regularization {self.regularization!r}")
        for value in (self.target_stiffness, self.membrane_stiffness, self.query_radius_scale):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Expected finite, nonnegative body coefficients.")
        if self.query_radius_scale == 0:
            raise ValueError("query_radius_scale must be positive.")
        for value in (self.init_substeps, self.refresh_interval if self.refresh_interval is not None else 1):
            if type(value) is not int or value < 1:
                raise ValueError("Expected positive integer body substeps and refresh interval.")
        if type(self.iteration_graph) is not bool:
            raise ValueError("iteration_graph must be boolean.")
        if type(self.distance_bins) is not bool:
            raise ValueError("distance_bins must be boolean.")
        if type(self.self_contact) is not bool:
            raise ValueError("Body self_contact must be boolean.")


def body_config(plan):
    config = plan["deformable_body"]
    if config is True:
        return DeformableBodyConfig()
    if not isinstance(config, dict):
        raise TypeError(f"Expected a boolean or mapping for deformable_body, got {config!r}.")
    return DeformableBodyConfig(**config)


class SurfaceScratch(Data, kind=DataKind.SCRATCH, shape=(VERTICES, ENVS)):
    prediction: qd.Tensor = field((qd.f32, 3))
    force: qd.Tensor = field((qd.f32, 3))
    applied: qd.Tensor = field((qd.f32, 3))
    # Store non-negative FP32 bounds as their ordered integer bits for
    # native atomic max. All vertices contribute to these two reductions.
    motion_bound: qd.Tensor = field(qd.i32, shape=(ENVS,))
    reach: qd.Tensor = field(qd.i32, shape=(ENVS,))
    drift: qd.Tensor = field(qd.i32, shape=(ENVS,))
    detections: qd.Tensor = field(qd.i32, shape=(ENVS,))


@qd.kernel
def _predict(n: qd.template(), ids: qd.Tensor, full: MotionState, body: MotionState, scratch: SurfaceScratch):
    scratch.detections[0] = 0
    for i in range(n):
        target = full.target[ids[i], 0]
        body.previous[i, 0] = body.pos[i, 0]
        scratch.prediction[i, 0] = body.pos[i, 0] + (target - body.target[i, 0])
        body.target[i, 0] = target


@qd.func
def _apply_projection(
    cloth: qd.template(),
    combined: qd.template(),
    cloth_topology: NedoSelfContactTopology,
    cloth_pairs: NedoSelfContactPairs,
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    state: NedoTruncationState,
    joint: JointScratch,
    cloth_update: qd.Tensor,
    body_update: qd.Tensor,
    initial: qd.template(),
    pos: qd.Tensor,
    applied: qd.Tensor,
    body: MotionState,
    scratch: SurfaceScratch,
    ids: qd.Tensor,
    display: qd.Tensor,
    gamma: qd.template(),
    radius: qd.template(),
):
    scratch.detections[0] += state.refresh_a[0]
    state.refresh_a[0] = 0
    if qd.static(cloth.bin_um > 0 or combined.bin_um > 0):
        scratch.drift[0] = 0
        scratch.motion_bound[0] = 0
    for i in range(combined.particles):
        if i < cloth.particles:
            joint.delta[i, 0] = cloth_update[i, 0]
        else:
            joint.delta[i, 0] = body_update[i - cloth.particles, 0]
        if qd.static(initial):
            joint.delta[i, 0] -= joint.origin[i, 0]
        if qd.static(cloth.bin_um > 0 or combined.bin_um > 0):
            # Bound snapshot drift and the new proposal independently.
            drift = qd.abs(joint.origin[i, 0] - state.ref_pos[i, 0]).max()
            qd.atomic_max(scratch.drift[0], qd.bit_cast(drift, qd.i32))
            qd.atomic_max(scratch.motion_bound[0], qd.bit_cast(joint.delta[i, 0].norm_sqr(), qd.i32))
    if qd.static(cloth.bin_um > 0 or combined.bin_um > 0):
        # Drift D can close a gap by 2D and increase the combined extent by
        # 4D. _swept_overlap adds (2S + 0.01 * 4D) / 0.94 for proposal S.
        d = qd.bit_cast(scratch.drift[0], qd.f32)
        step = qd.sqrt(qd.bit_cast(scratch.motion_bound[0], qd.f32))
        scratch.reach[0] = qd.bit_cast(2.06 * d + 2.14 * step, qd.i32)
    func_joint_limits(
        cloth, combined, cloth_topology, cloth_pairs, topology, pairs, state, joint, gamma, scratch.reach, True
    )
    for i in range(combined.particles):
        x = func_incremental_position(state, joint.origin, joint.delta, radius, True, i, 0)
        joint.projected[i, 0] = x
        if i < cloth.particles:
            pos[i, 0] = x
            applied[i, 0] = x - joint.origin[i, 0]
        else:
            j = i - cloth.particles
            body.pos[j, 0] = x
            scratch.applied[j, 0] = x - joint.origin[i, 0]
            display[ids[j], 0] = x


@dataclass(frozen=True)
class _Query:
    topology: NedoSelfContactTopology
    pairs: NedoSelfContactPairs
    query_radius: qd.f32
    exclusion_radius: qd.f32
    edge_parallel_epsilon: qd.f32
    inv_cell: qd.f32
    vt_error: qd.i32
    ee_error: qd.i32
    penalty: qd.i32
    margin: qd.f32


@qd.func
def _search(
    sizes: qd.template(),
    query: _Query,
    pos: qd.template(),
    errno: qd.template(),
    refresh: qd.template(),
):
    func_detect_self_contact(
        sizes,
        query.topology,
        query.pairs,
        pos,
        query.query_radius,
        query.exclusion_radius,
        query.edge_parallel_epsilon,
        query.inv_cell,
        errno,
        query.vt_error,
        query.ee_error,
        True,
        refresh,
    )


@qd.func
def _prepare_queries(
    cloth: qd.template(),
    combined: qd.template(),
    cq: _Query,
    jq: _Query,
    state: NedoTruncationState,
    joint: JointScratch,
    body: MotionState,
    pos: qd.template(),
    prev: qd.template(),
    interval: qd.template(),
    errno: qd.template(),
):
    func_pack(
        cloth.particles,
        combined.particles,
        joint,
        body,
        pos,
        prev,
        state.ref_pos,
        state.refresh_a,
        state.refresh_b,
        False,
        interval,
    )
    _search(cloth, cq, pos, errno, state.refresh_a)
    _search(combined, jq, joint.origin, errno, state.refresh_a)


@qd.func
def _contact_pass(
    sizes: qd.template(),
    query: _Query,
    pos: qd.template(),
    prev: qd.template(),
    out: qd.template(),
    errno: qd.template(),
    refresh: qd.template(),
    dt: qd.template(),
    ke: qd.template(),
    kd: qd.template(),
    mu: qd.template(),
    epsilon: qd.template(),
    drift: qd.template(),
    snapshot: qd.template(),
    search: qd.template() = True,
):
    if qd.static(search):
        _search(sizes, query, pos, errno, refresh)
    # Reuse the previous pairs on masked steps, but always recompute forces.
    func_scatter_contact_force(
        sizes,
        query.topology,
        query.pairs,
        pos,
        prev,
        out,
        query.penalty,
        dt,
        query.margin,
        ke,
        kd,
        mu,
        epsilon,
        query.edge_parallel_epsilon,
        drift,
        snapshot,
    )


@qd.func
def _measure_drift(
    enabled: qd.template(),
    combined: qd.template(),
    joint: JointScratch,
    state: NedoTruncationState,
    drift: qd.template(),
):
    if qd.static(enabled):
        # Both lists share one snapshot. Each end of a pair can move
        # by at most this much along any axis since detection.
        drift[0] = 0
        for i in range(combined.particles):
            qd.atomic_max(drift[0], qd.bit_cast(qd.abs(joint.origin[i, 0] - state.ref_pos[i, 0]).max(), qd.i32))


@qd.kernel(graph=True)
def _coupled_queries(
    cloth: qd.template(),
    combined: qd.template(),
    cq: _Query,
    jq: _Query,
    state: NedoTruncationState,
    joint: JointScratch,
    body: MotionState,
    pos: qd.Tensor,
    prev: qd.Tensor,
    interval: qd.template(),
    errno: qd.Tensor,
    scatter: qd.template(),
    self_force: qd.Tensor,
    body_force: qd.Tensor,
    dt: qd.f32,
    ke: qd.f32,
    kd: qd.f32,
    mu: qd.f32,
    joint_ke: qd.f32,
    joint_mu: qd.f32,
    epsilon: qd.f32,
    drift: qd.Tensor,
):
    if qd.static(scatter):
        func_pack(
            cloth.particles,
            combined.particles,
            joint,
            body,
            pos,
            prev,
            state.ref_pos,
            state.refresh_a,
            state.refresh_b,
            False,
            interval,
        )
        _measure_drift(cloth.bin_um > 0 or combined.bin_um > 0, combined, joint, state, drift)
        # Separate pair pools and output buffers. Only the atomic overflow bits are shared.
        with qd.graph.parallel_context():
            with qd.graph.parallel():
                _contact_pass(
                    cloth,
                    cq,
                    pos,
                    prev,
                    self_force,
                    errno,
                    state.refresh_a,
                    dt,
                    ke,
                    kd,
                    mu,
                    epsilon,
                    drift,
                    state.ref_pos,
                )
            with qd.graph.parallel():
                _contact_pass(
                    combined,
                    jq,
                    joint.origin,
                    joint.previous,
                    joint.force,
                    errno,
                    state.refresh_a,
                    dt,
                    joint_ke,
                    0.0,
                    joint_mu,
                    epsilon,
                    drift,
                    state.ref_pos,
                )
                for i in range(cloth.particles):
                    body_force[i, 0] = joint.force[i, 0]
    else:
        _prepare_queries(cloth, combined, cq, jq, state, joint, body, pos, prev, interval, errno)


@qd.kernel(graph=True)
def _predict_coupled(
    cloth: qd.template(),
    combined: qd.template(),
    cq: _Query,
    jq: _Query,
    state: NedoTruncationState,
    joint: JointScratch,
    body: MotionState,
    pos: qd.Tensor,
    prev: qd.Tensor,
    interval: qd.template(),
    errno: qd.Tensor,
    passes: qd.template(),
    counter: qd.types.ndarray(),
    fresh: qd.i32,
    target: qd.Tensor,
    applied: qd.Tensor,
    scratch: SurfaceScratch,
    ids: qd.Tensor,
    display: qd.Tensor,
    gamma: qd.template(),
    radius: qd.template(),
):
    """Keep the conditional loop at graph top level so the runtime can replay its body."""
    for _ in range(1):
        counter[None] = passes
        if fresh != 0:
            state.refresh_a[0] = 1
    while qd.graph.do_while(counter):
        _prepare_queries(cloth, combined, cq, jq, state, joint, body, pos, prev, interval, errno)
        _apply_projection(
            cloth,
            combined,
            cq.topology,
            cq.pairs,
            jq.topology,
            jq.pairs,
            state,
            joint,
            target,
            scratch.prediction,
            True,
            pos,
            applied,
            body,
            scratch,
            ids,
            display,
            gamma,
            radius,
        )
        # A separation plane alone ends prediction. Preserve a pending
        # refresh on the final pass for the first learned iteration.
        for _ in range(1):
            counter[None] = counter[None] - 1 if state.refresh_a[0] != 0 else 0


def _project_coupled(
    cloth: qd.template(),
    combined: qd.template(),
    cloth_topology: NedoSelfContactTopology,
    cloth_pairs: NedoSelfContactPairs,
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    state: NedoTruncationState,
    joint: JointScratch,
    cloth_update: qd.Tensor,
    body_update: qd.Tensor,
    initial: qd.template(),
    pos: qd.Tensor,
    applied: qd.Tensor,
    body: MotionState,
    scratch: SurfaceScratch,
    ids: qd.Tensor,
    display: qd.Tensor,
    gamma: qd.template(),
    radius: qd.template(),
    cloth_sizes: qd.template(),
    cloth_opt: NedoOptimizerData,
    cloth_info: NedoParticlesInfo,
    body_sizes: qd.template(),
    body_opt: NedoOptimizerData,
    body_info: NedoParticlesInfo,
    cap: qd.template(),
):
    """Project both meshes and publish their applied updates in one strict graph."""
    _apply_projection(
        cloth,
        combined,
        cloth_topology,
        cloth_pairs,
        topology,
        pairs,
        state,
        joint,
        cloth_update,
        body_update,
        initial,
        pos,
        applied,
        body,
        scratch,
        ids,
        display,
        gamma,
        radius,
    )
    if qd.static(not initial):
        # Both histories must see the clipped displacement, never the raw proposal.
        func_nedo_commit(
            cloth_sizes, cloth_opt.graph, cloth_opt.history, cloth_opt.scratch, cloth_info, applied, True, cap
        )
        func_nedo_commit(
            body_sizes, body_opt.graph, body_opt.history, body_opt.scratch, body_info, scratch.applied, True, cap
        )


_commit_projection = qd.func(_project_coupled)
_project_coupled = _step_kernel(_project_coupled)


@dataclass(frozen=True)
class _SurfaceInputs:
    body: MotionState
    joint: JointScratch
    scratch: SurfaceScratch
    elements: qd.Tensor
    opt: NedoOptimizerData
    info: NedoParticlesInfo


@qd.func
def _surface_inputs(
    n: qd.template(),
    sizes: qd.template(),
    surface: _SurfaceInputs,
    target_stiffness: qd.template(),
    stiffness: qd.template(),
    regularize: qd.template(),
    membrane: qd.template(),
    num_elements: qd.template(),
):
    for i in range(sizes.particles):
        surface.scratch.force[i, 0] = surface.joint.force[n + i, 0] + target_stiffness * (
            surface.body.target[i, 0] - surface.body.pos[i, 0]
        )
    if qd.static(regularize):
        _regularize(num_elements, surface.elements, surface.body, surface.scratch.force, stiffness, membrane)
    func_nedo_evaluate_inputs(
        sizes,
        True,
        surface.opt.graph,
        surface.opt.history,
        surface.opt.scratch,
        surface.info,
        surface.scratch.force,
        surface.body.pos,
    )


@qd.kernel(graph=True)
def _paired_inputs(
    fs: qd.template(),
    terms: qd.template(),
    cloth_sizes: qd.template(),
    clear_vectors: qd.template(),
    reset_scale: qd.template(),
    dt: qd.Tensor,
    pos: qd.Tensor,
    prev: qd.Tensor,
    inertia: qd.Tensor,
    cloth_info: NedoParticlesInfo,
    elements: NedoForceElements,
    forces: NedoForceBuffers,
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
    scratch: NedoOptimizerScratch,
    sizes: qd.template(),
    surface: _SurfaceInputs,
    target_stiffness: qd.f32,
    stiffness: qd.f32,
    regularize: qd.template(),
    membrane: qd.template(),
    num_elements: qd.template(),
):
    with qd.graph.parallel_context():
        with qd.graph.parallel():
            func_nedo_iteration_inputs(
                fs,
                terms,
                cloth_sizes,
                clear_vectors,
                reset_scale,
                dt[None],
                pos,
                prev,
                inertia,
                cloth_info,
                elements,
                forces,
                graph,
                history,
                scratch,
            )
        with qd.graph.parallel():
            _surface_inputs(
                cloth_sizes.particles, sizes, surface, target_stiffness, stiffness, regularize, membrane, num_elements
            )


@qd.kernel(graph=True)
def _paired_updates(
    cloth_sizes: qd.template(),
    cloth: NedoOptimizerData,
    cloth_info: NedoParticlesInfo,
    sizes: qd.template(),
    surface: _SurfaceInputs,
):
    func_nedo_evaluate_update(cloth_sizes, cloth.graph, cloth.scratch, cloth_info)
    func_nedo_evaluate_update(sizes, surface.opt.graph, surface.opt.scratch, surface.info)


@_step_kernel
def _body_inputs(
    cloth_sizes: qd.template(),
    cloth: NedoOptimizerData,
    cloth_info: NedoParticlesInfo,
    sizes: qd.template(),
    surface: _SurfaceInputs,
    target_stiffness: qd.f32,
    stiffness: qd.f32,
    regularize: qd.template(),
    membrane: qd.template(),
    num_elements: qd.template(),
):
    """The sequential path keeps each Triton replay outside Quadrants."""
    func_nedo_evaluate_update(cloth_sizes, cloth.graph, cloth.scratch, cloth_info)
    _surface_inputs(
        cloth_sizes.particles, sizes, surface, target_stiffness, stiffness, regularize, membrane, num_elements
    )


@qd.func
def _proposal(
    ns: qd.template(),
    weights: NetworkWeights,
    net: NetworkGraph,
    buffers: NetworkBuffers,
    sizes: qd.template(),
    opt: NedoOptimizerData,
    info: NedoParticlesInfo,
):
    func_forward(
        ns,
        weights,
        net,
        buffers,
        opt.scratch.features,
        opt.scratch.log_scale,
        opt.scratch.direction,
        opt.scratch.new_log_scale,
    )
    func_nedo_evaluate_update(sizes, opt.graph, opt.scratch, info)


@qd.kernel(graph=True)
def _paired_proposals(
    cloth_ns: qd.template(),
    cloth_weights: NetworkWeights,
    cloth_net: NetworkGraph,
    cloth_buffers: NetworkBuffers,
    body_ns: qd.template(),
    body_weights: NetworkWeights,
    body_net: NetworkGraph,
    body_buffers: NetworkBuffers,
    cloth_sizes: qd.template(),
    cloth: NedoOptimizerData,
    cloth_info: NedoParticlesInfo,
    sizes: qd.template(),
    surface: _SurfaceInputs,
    target_stiffness: qd.f32,
    stiffness: qd.f32,
    regularize: qd.template(),
    membrane: qd.template(),
    num_elements: qd.template(),
):
    """The two optimizers share no writable data until joint projection."""
    with qd.graph.parallel_context():
        with qd.graph.parallel():
            _proposal(cloth_ns, cloth_weights, cloth_net, cloth_buffers, cloth_sizes, cloth, cloth_info)
        with qd.graph.parallel():
            _surface_inputs(
                cloth_sizes.particles, sizes, surface, target_stiffness, stiffness, regularize, membrane, num_elements
            )
            _proposal(body_ns, body_weights, body_net, body_buffers, sizes, surface.opt, surface.info)


@qd.func
def _regularize(
    count: qd.template(),
    elements: qd.template(),
    body: MotionState,
    force: qd.template(),
    k: qd.template(),
    membrane: qd.template(),
):
    for t in range(count):
        i, j = elements[t, 0], elements[t, 1]
        a, b = body.pos[i, 0], body.pos[j, 0]
        u, v = body.target[i, 0], body.target[j, 0]
        if qd.static(membrane):
            h = elements[t, 2]
            c = body.pos[h, 0]
            e1, e2 = v - u, body.target[h, 0] - u
            length = qd.max(e1.norm(), 1e-8)
            twice_area = qd.max(e1.cross(e2).norm(), 1e-12)
            x = e1.dot(e2) / length
            y = qd.max(twice_area / length, 1e-8)
            pose = qd.Matrix([[1.0 / length, -x / (length * y)], [0.0, 1.0 / y]])
            f0, f1, f2 = func_membrane_forces(a, b, c, a, b, c, pose, 0.5 * twice_area, k, 2.0 * k, 0.0, 1.0)
            force[i, 0] += f0
            force[j, 0] += f1
            force[h, 0] += f2
        else:
            f = k * ((u - a) - (v - b))
            force[i, 0] += f
            force[j, 0] -= f


@qd.kernel(graph=True)
def _learn_coupled(
    remaining: qd.Tensor,
    reuse: qd.Tensor,
    iterations: qd.template(),
    cloth: qd.template(),
    combined: qd.template(),
    cq: _Query,
    jq: _Query,
    state: NedoTruncationState,
    errno: qd.Tensor,
    interval: qd.template(),
    ids: qd.Tensor,
    display: qd.Tensor,
    applied: qd.Tensor,
    gamma: qd.template(),
    radius: qd.template(),
    cap: qd.template(),
    ke: qd.f32,
    kd: qd.f32,
    mu: qd.f32,
    joint_ke: qd.f32,
    joint_mu: qd.f32,
    epsilon: qd.f32,
    seams: qd.template(),
    seam: ConstraintRows,
    attachments: qd.template(),
    attachment: ConstraintRows,
    cloth_ns: qd.template(),
    cloth_weights: NetworkWeights,
    cloth_net: NetworkGraph,
    cloth_buffers: NetworkBuffers,
    body_ns: qd.template(),
    body_weights: NetworkWeights,
    body_net: NetworkGraph,
    body_buffers: NetworkBuffers,
    fs: qd.template(),
    terms: qd.template(),
    os: qd.template(),
    clear: qd.template(),
    reset: qd.template(),
    dt: qd.Tensor,
    pos: qd.Tensor,
    prev: qd.Tensor,
    inertia: qd.Tensor,
    info: NedoParticlesInfo,
    elements: NedoForceElements,
    forces: NedoForceBuffers,
    opt: NedoOptimizerData,
    bs: qd.template(),
    surface: _SurfaceInputs,
    target_k: qd.f32,
    stiffness: qd.f32,
    regularize: qd.template(),
    membrane: qd.template(),
    num_elements: qd.template(),
):
    """One graph per learned solve. Only return to the search when the snapshot expires."""
    if qd.static(clear or reset):
        func_nedo_history_at_step_start(os, clear, reset, opt.graph, opt.history)
    for _ in range(1):
        remaining[None] = iterations
    while qd.graph.do_while(remaining):
        _prepare_queries(cloth, combined, cq, jq, state, surface.joint, surface.body, pos, prev, interval, errno)
        while qd.graph.do_while(reuse):
            _measure_drift(
                cloth.bin_um > 0 or combined.bin_um > 0,
                combined,
                surface.joint,
                state,
                surface.scratch.drift,
            )
            with qd.graph.parallel_context():
                with qd.graph.parallel():
                    _contact_pass(
                        cloth,
                        cq,
                        pos,
                        prev,
                        forces.self_contact,
                        errno,
                        state.refresh_a,
                        dt[None],
                        ke,
                        kd,
                        mu,
                        epsilon,
                        surface.scratch.drift,
                        state.ref_pos,
                        False,
                    )
                with qd.graph.parallel():
                    _contact_pass(
                        combined,
                        jq,
                        surface.joint.origin,
                        surface.joint.previous,
                        surface.joint.force,
                        errno,
                        state.refresh_a,
                        dt[None],
                        joint_ke,
                        0.0,
                        joint_mu,
                        epsilon,
                        surface.scratch.drift,
                        state.ref_pos,
                        False,
                    )
            for i in range(cloth.particles):
                forces.body_contact[i, 0] = surface.joint.force[i, 0]
            if qd.static(seams):
                func_seam_force(
                    pos,
                    forces.body_contact,
                    seam.vertices,
                    seam.ptr,
                    seam.first,
                    seam.second,
                    seam.third,
                    seam.stiffness,
                )
            if qd.static(attachments):
                func_attachment_force(
                    pos,
                    display,
                    forces.body_contact,
                    attachment.vertices,
                    attachment.ptr,
                    attachment.first,
                    attachment.second,
                    attachment.third,
                    attachment.stiffness,
                )
            with qd.graph.parallel_context():
                with qd.graph.parallel():
                    func_nedo_iteration_inputs(
                        fs,
                        terms,
                        os,
                        False,
                        False,
                        dt[None],
                        pos,
                        prev,
                        inertia,
                        info,
                        elements,
                        forces,
                        opt.graph,
                        opt.history,
                        opt.scratch,
                    )
                    _proposal(cloth_ns, cloth_weights, cloth_net, cloth_buffers, os, opt, info)
                with qd.graph.parallel():
                    _surface_inputs(os.particles, bs, surface, target_k, stiffness, regularize, membrane, num_elements)
                    _proposal(body_ns, body_weights, body_net, body_buffers, bs, surface.opt, surface.info)
            _commit_projection(
                cloth,
                combined,
                cq.topology,
                cq.pairs,
                jq.topology,
                jq.pairs,
                state,
                surface.joint,
                opt.scratch.update,
                surface.opt.scratch.update,
                False,
                pos,
                applied,
                surface.body,
                surface.scratch,
                ids,
                display,
                gamma,
                radius,
                os,
                opt,
                info,
                bs,
                surface.opt,
                surface.info,
                cap,
            )
            # The predictor and the outer pack each age the snapshot once.
            # Only advance it here if the next iteration bypasses pack.
            for _ in range(1):
                remaining[None] -= 1
                reuse[None] = 0
                if remaining[None] > 0 and state.refresh_a[0] == 0 and (interval == 0 or state.refresh_b[0] < interval):
                    reuse[None] = 1
                    state.refresh_b[0] += 1
            for i in range(combined.particles):
                if reuse[None] != 0:
                    surface.joint.origin[i, 0] = surface.joint.projected[i, 0]


class DeformableBody:
    """Share checkpoint parameters, keeping independent histories for the two mesh graphs."""

    def __init__(self, motion, solver, weights):
        self._body_inputs = _body_inputs if solver.options.cuda_graph else _body_inputs.eager
        self._project = _project_coupled if solver.options.cuda_graph else _project_coupled.eager
        cfg = self.config = body_config(motion.plan)
        # Display-only vertices follow the recording directly and must not affect graph reductions.
        ids, inverse = np.unique(motion.faces, return_inverse=True)
        self.indices = ids
        vertices = motion.vertices[ids]
        faces = inverse.reshape(motion.faces.shape).astype(np.int32)
        self.edges = bending_edges(faces, contact_only=True)[:, 2:].astype(np.int32)
        self.count = count = len(ids)
        self.ids = _array(qd.i32, ids.shape, ids.astype(np.int32))
        elements = faces if cfg.regularization == "membrane" else self.edges
        self.elements = _array(qd.i32, elements.shape, elements)
        self.num_elements = len(elements)
        sizes = {"motion_vertices": count, "envs": 1}
        self.surface = MotionState(sizes=sizes, env_first=False)
        self.scratch = SurfaceScratch(sizes=sizes, env_first=False)
        for tensor in (self.surface.pos, self.surface.target):
            tensor.from_numpy(vertices[:, None, :].copy())
        physics = motion.plan["physics"]
        self.joint = JointProjection(
            solver,
            vertices,
            faces,
            {
                "pair_contact_radius": physics["body_contact_radius"],
                "pair_contact_stiffness": physics["body_contact_stiffness"],
                "refresh_interval": cfg.refresh_interval,
                "self_contact": cfg.self_contact,
                "distance_bins": cfg.distance_bins,
            },
            bilateral=True,
        )
        self._counter = None
        self._parallel_contacts = False
        if solver.options.cuda_graph and hasattr(qd.graph, "do_while"):
            self._counter = qd.ndarray(qd.i32, shape=())
            contacts = motion.self_contact, self.joint.contacts
            self._parallel_contacts = hasattr(qd.graph, "parallel_context") and all(c.sizes.scatter for c in contacts)
            self._queries = (
                motion.self_contact.sizes,
                self.joint.contacts.sizes,
                *(
                    _Query(
                        c.topology_data,
                        c.pairs,
                        c.query_radius,
                        c.exclusion_radius,
                        c.edge_parallel_epsilon,
                        c.inv_cell,
                        motion._vt_overflow_code,
                        motion._ee_overflow_code,
                        c.contact_penalty,
                        c.margin,
                    )
                    for c in contacts
                ),
            )
        if cfg.distance_bins and not (motion.self_contact.sizes.bin_um and self.joint.contacts.sizes.bin_um):
            raise ValueError(
                "distance_bins needs counting scatter contacts on both meshes with a query radius of at least 16 µm and at most 2^27 edges and faces per mesh. "
                "Use collision_backend='counting' without rest exclusions or disable distance_bins."
            )
        if cfg.iteration_graph:
            if not self._parallel_contacts or motion.network_backend != "quadrants":
                raise ValueError(
                    "iteration_graph requires Quadrants networks, CUDA graphs and counting scatter contacts."
                )
            self._reuse = qd.ndarray(qd.i32, shape=())
            self._rows = motion.constraints.graph_rows()
        self._cap = float(np.float32(math.log(self.joint.trunc.max_displacement)))
        source, target, row = nedo_graph(self.edges, count)
        self.optimizer = NedoOptimizer(
            source=source,
            row_ptr=row,
            rest_edge=vertices[source] - vertices[target],
            rest_frame=np.tile(np.eye(3), (count, 1, 1)),
            group=np.zeros(count, dtype=np.int32),
            n_envs=1,
            initial_log_scale=motion.optimizer.initial_log_scale,
            history_at_step_start="carry",
            scales=3,
        )
        self.info = NedoParticlesInfo(sizes={"particles": count})
        self.info.rest_pos.from_numpy(vertices)
        self.info.group.fill(0)
        for tensor in (self.info.mass, self.info.inv_mass, self.info.flags):
            tensor.fill(1)
        self._surface_inputs = _SurfaceInputs(
            self.surface, self.joint.data, self.scratch, self.elements, self.optimizer.data, self.info
        )
        self.network = motion._make_network(solver.options, weights, self.optimizer)
        self._paired_net = None
        if solver.options.cuda_graph and motion.network_backend == "triton" and hasattr(qd.graph, "parallel_context"):
            self._paired_net = motion._network.paired_graph(self.network)
        solver.register_struct("surface", self.surface)
        solver.register_struct("surface_scratch", self.scratch)
        solver.register_struct("surface_info", self.info)
        solver.register_struct("surface_optimizer", self.optimizer.data)
        for name, struct in self.network.arrays().items():
            solver.register_struct("surface_" + name, struct)

    def project(self, motion, cloth_info, cloth_update, body_update, initial):
        joint = self.joint
        cloth = motion.self_contact
        with without_fast_math():
            self._project(
                cloth.sizes,
                joint.contacts.sizes,
                cloth.topology_data,
                cloth.pairs,
                joint.contacts.topology_data,
                joint.contacts.pairs,
                joint.trunc.state,
                joint.data,
                cloth_update,
                body_update,
                initial,
                motion._pos,
                motion.scratch.applied,
                self.surface,
                self.scratch,
                self.ids,
                motion.body.pos,
                joint.trunc.relaxation,
                joint.trunc.max_displacement,
                motion.optimizer.sizes,
                motion.optimizer.data,
                cloth_info,
                self.optimizer.sizes,
                self.optimizer.data,
                self.info,
                self._cap,
            )

    def _run_queries(self, motion, errno, passes, opts):
        joint = self.joint
        with without_fast_math():
            inputs = (
                *self._queries,
                joint.trunc.state,
                joint.data,
                self.surface,
                motion._pos,
                motion._pos_prev,
                joint.interval or 0,
                errno,
            )
            if not passes:
                buffers = motion.forces.buffers
                _coupled_queries(
                    *inputs,
                    self._parallel_contacts,
                    buffers.self_contact,
                    buffers.body_contact,
                    motion._dt,
                    opts.soft_contact_ke,
                    opts.soft_contact_kd,
                    opts.soft_contact_mu,
                    joint.k,
                    motion.friction,
                    motion.epsilon,
                    self.scratch.drift,
                )
                return
            _predict_coupled(
                *inputs,
                passes,
                self._counter,
                int(not motion._continuous),
                motion.truncation.state.target,
                motion.scratch.applied,
                self.scratch,
                self.ids,
                motion.body.pos,
                joint.trunc.relaxation,
                joint.trunc.max_displacement,
            )

    def step(self, motion, solver):
        cfg = self.config
        opts = solver.options
        errors = (solver.nedo_state.errno, motion._vt_overflow_code, motion._ee_overflow_code)
        motion._start_kernel(*motion._start, solver.pin_steps_left)
        _predict(self.count, self.ids, motion.body, self.surface, self.scratch)
        prepare = (self.surface, motion._pos, motion._pos_prev, motion.self_contact, errors)
        if self._counter is not None:
            self._run_queries(motion, errors[0], cfg.init_substeps, opts)
        else:
            for i in range(cfg.init_substeps):
                self.joint.prepare(*prepare, i == 0 and not motion._continuous)
                self.project(
                    motion, solver.nedo_info.particles, motion.truncation.state.target, self.scratch.prediction, True
                )
                # A separation plane can stop the predictor without exhausting the
                # query budget. Only the latter warrants another projection.
                if i + 1 < cfg.init_substeps and not self.joint.refresh_pending():
                    break
        cloth, body = motion.optimizer, self.optimizer
        inputs = (
            cloth.sizes,
            cloth.data,
            solver.nedo_info.particles,
            body.sizes,
            self._surface_inputs,
            cfg.target_stiffness,
            cfg.membrane_stiffness,
            cfg.regularization != "none" and cfg.membrane_stiffness > 0,
            cfg.regularization == "membrane",
            self.num_elements,
        )
        paired = opts.cuda_graph and motion.network_backend == "quadrants" and hasattr(qd.graph, "parallel_context")
        if paired:
            a, b = motion._network.network, self.network.network
            networks = (a.sizes, a.weights, a.graph, a.buffers, b.sizes, b.weights, b.graph, b.buffers)
        if cfg.iteration_graph:
            joint = self.joint
            with without_fast_math():
                _learn_coupled(
                    self._counter,
                    self._reuse,
                    motion._iterations,
                    *self._queries,
                    joint.trunc.state,
                    errors[0],
                    joint.interval or 0,
                    self.ids,
                    motion.body.pos,
                    motion.scratch.applied,
                    joint.trunc.relaxation,
                    joint.trunc.max_displacement,
                    self._cap,
                    opts.soft_contact_ke,
                    opts.soft_contact_kd,
                    opts.soft_contact_mu,
                    joint.k,
                    motion.friction,
                    motion.epsilon,
                    *self._rows,
                    *networks,
                    *motion._inputs[True][:-3],
                    cloth.data,
                    *inputs[3:],
                )
            motion._launch_end()
            return
        for k in range(motion._iterations):
            if self._counter is not None:
                self._run_queries(motion, errors[0], 0, opts)
            else:
                self.joint.prepare(*prepare, False)
            buffers = motion.forces.buffers
            if not self._parallel_contacts:
                self.joint.pressure(buffers.body_contact, motion._dt, motion.friction, motion.epsilon)
                motion.self_contact.force(
                    motion._pos,
                    motion._pos_prev,
                    buffers.self_contact,
                    dt=motion._dt,
                    ke=opts.soft_contact_ke,
                    kd=opts.soft_contact_kd,
                    mu=opts.soft_contact_mu,
                    friction_epsilon=motion.epsilon,
                )
            motion.constraints.apply(motion._pos, motion.body.pos, buffers.body_contact)
            if self._paired_net is not None:
                _paired_inputs(*motion._inputs[k == 0], *inputs[3:])
                self._paired_net()
                _paired_updates(*inputs[:5])
            elif paired:
                motion._launch_inputs[k == 0]()
                _paired_proposals(*networks, *inputs)
            else:
                motion._launch_inputs[k == 0]()
                motion._network()
                self._body_inputs(*inputs)
                self.network()
                body.evaluate_update(self.info)
            self.project(motion, solver.nedo_info.particles, cloth.scratch.update, body.scratch.update, False)
        motion._launch_end()
