"""Prescribed or co-simulated triangle bodies and their shared DAT projection."""

import math

import genesis as gs
import numpy as np
import quadrants as qd
from genesis.utils.data import ENVS, Data, DataKind, Size, field
from genesis.utils.misc import qd_to_torch

from eden.engine.solvers.nedo.collision.animated import AnimatedContact
from eden.engine.solvers.nedo.collision.self_contact import (
    NedoSelfContactPairs,
    NedoSelfContactTopology,
    SelfContact,
    SelfContactTopology,
    without_fast_math,
)
from eden.engine.solvers.nedo.collision.truncation import (
    NedoTruncationState,
    Truncation,
    func_apply_incremental_truncation,
    func_planar_truncation_from,
)
from eden.engine.solvers.nedo.constraints import GarmentConstraints, stitched_topology
from eden.engine.solvers.nedo.model import bending_edges
from eden.engine.solvers.nedo.stepper import NedoLearnedStepper, _step_kernel

VERTICES = Size("motion_vertices")
COMBINED = Size("combined_vertices")


class MotionState(Data, kind=DataKind.STATE, shape=(VERTICES, ENVS)):
    pos: qd.Tensor = field((qd.f32, 3))
    target: qd.Tensor = field((qd.f32, 3))
    previous: qd.Tensor = field((qd.f32, 3), kind=DataKind.SCRATCH)


class JointScratch(Data, kind=DataKind.SCRATCH, shape=(COMBINED, ENVS)):
    origin: qd.Tensor = field((qd.f32, 3))
    previous: qd.Tensor = field((qd.f32, 3))
    delta: qd.Tensor = field((qd.f32, 3))
    projected: qd.Tensor = field((qd.f32, 3))
    force: qd.Tensor = field((qd.f32, 3))


@qd.kernel
def _advance(body: MotionState, count: qd.template(), joint: qd.template()):
    for i in range(count):
        body.previous[i, 0] = body.pos[i, 0]
        if qd.static(not joint):
            body.pos[i, 0] = body.target[i, 0]


def _pack(
    n: qd.template(),
    total: qd.template(),
    joint: JointScratch,
    body: MotionState,
    pos: qd.Tensor,
    prev: qd.Tensor,
    ref: qd.Tensor,
    refresh: qd.Tensor,
    age: qd.Tensor,
    initial: qd.template(),
    interval: qd.i32,
):
    if qd.static(initial):
        refresh[0] = 1
    if interval > 0 and age[0] >= interval:
        refresh[0] = 1
    if refresh[0] != 0:
        age[0] = 0
    age[0] += 1
    for i in range(total):
        if i < n:
            joint.origin[i, 0] = pos[i, 0]
            joint.previous[i, 0] = prev[i, 0]
        else:
            joint.origin[i, 0] = body.pos[i - n, 0]
            joint.previous[i, 0] = body.previous[i - n, 0]
        if refresh[0] != 0:
            ref[i, 0] = joint.origin[i, 0]


func_pack = qd.func(_pack)
_pack = qd.kernel(_pack)


@qd.kernel
def _propose(
    n: qd.template(),
    total: qd.template(),
    joint: JointScratch,
    body: MotionState,
    update: qd.Tensor,
    initial: qd.template(),
):
    for i in range(total):
        if i < n:
            joint.delta[i, 0] = update[i, 0]
        else:
            delta = qd.Vector.zero(qd.f32, 3)
            if qd.static(not initial):
                delta = body.target[i - n, 0] - body.pos[i - n, 0]
            joint.delta[i, 0] = delta


@qd.func
def func_joint_limits(
    cloth: qd.template(),
    combined: qd.template(),
    cloth_topology: NedoSelfContactTopology,
    cloth_pairs: NedoSelfContactPairs,
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    state: NedoTruncationState,
    joint: JointScratch,
    gamma: qd.template(),
    reach: qd.template() = None,
    bounded: qd.template() = False,
):
    # Initialize all vertices once. Cloth IDs are the prefix of the joint mesh,
    # so both passes can take atomic minima directly into the joint limits.
    func_planar_truncation_from(
        combined,
        topology,
        pairs,
        joint.origin,
        joint.delta,
        state.ts_bits,
        gamma,
        False,
        None,
        True,
        reach,
        bounded,
        state.ref_pos,
    )
    func_planar_truncation_from(
        cloth,
        cloth_topology,
        cloth_pairs,
        joint.origin,
        joint.delta,
        state.ts_bits,
        gamma,
        False,
        None,
        False,
        reach,
        bounded,
        state.ref_pos,
    )


@_step_kernel
def _project(
    cloth: qd.template(),
    combined: qd.template(),
    cloth_topology: NedoSelfContactTopology,
    cloth_pairs: NedoSelfContactPairs,
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    state: NedoTruncationState,
    joint: JointScratch,
    body: MotionState,
    pos: qd.Tensor,
    applied: qd.Tensor,
    gamma: qd.template(),
    radius: qd.template(),
):
    """Intersect both DAT limits before advancing either surface. One strict graph replay."""
    func_joint_limits(
        cloth,
        combined,
        cloth_topology,
        cloth_pairs,
        topology,
        pairs,
        state,
        joint,
        gamma,
    )
    func_apply_incremental_truncation(combined, state, joint.origin, joint.delta, joint.projected, radius, True)
    for i in range(combined.particles):
        x = joint.projected[i, 0]
        if i < cloth.particles:
            pos[i, 0] = x
            applied[i, 0] = x - joint.origin[i, 0]
        else:
            body.pos[i - cloth.particles, 0] = x


@qd.kernel
def _add_pressure(n: qd.template(), joint: JointScratch, out: qd.Tensor, bilateral: qd.template()):
    for i in range(n):
        if qd.static(bilateral):
            out[i, 0] = joint.force[i, 0]
        else:
            out[i, 0] += joint.force[i, 0]


class JointProjection:
    """Project the prescribed motion and cloth update against cross-surface VT and EE pairs.

    The cloth's own DAT pass handles cloth-cloth pairs. Body-body pairs are optional.
    Both pair sets share a reference and limit the same proposal before either mesh moves.
    """

    def __init__(self, solver, vertices, faces, config, *, bilateral=False):
        self._project = _project if solver.options.cuda_graph else _project.eager
        self.n = solver.n_particles
        self.total = self.n + len(vertices)
        options = solver.options
        self.interval = config.get("refresh_interval", 1)
        self.k = float(config["pair_contact_stiffness"])
        radius = float(config["pair_contact_radius"])
        model = solver.model
        edges = bending_edges(faces, contact_only=True)
        topology = SelfContactTopology.build(
            np.vstack((model.particle_q, vertices)),
            np.vstack((model.tri_indices, faces + self.n)),
            np.vstack((model.edge_indices, np.where(edges >= 0, edges + self.n, -1))),
            threshold=options.topological_contact_filter_threshold if config.get("self_contact") else 1,
        )
        self.contacts = SelfContact(
            topology,
            1,
            margin=radius,
            gap=options.self_contact_margin + options.self_contact_gap - radius,
            vt_capacity=options.vertex_contact_buffer_size,
            ee_capacity=options.edge_contact_buffer_size,
            cross_split=self.n,
            counting=options.collision_backend == "counting",
            bilateral=bilateral,
            standalone=bilateral,
            scatter=bilateral,
            distance_bins=config.get("distance_bins", False),
            body_self_contact=config.get("self_contact", False),
            force_storage="gather",
            edge_parallel_epsilon=options.edge_parallel_epsilon,
        )
        self.trunc = Truncation(self.total, 1, self.contacts, options.dat_conservative_bound_relaxation)
        self.device_refresh = bilateral and solver.options.cuda_graph and gs.backend == gs.cuda
        self._refresh = None
        if bilateral and gs.backend == gs.cuda and gs.use_ndarray:
            # A persistent view avoids staging a new NumPy array at every iteration.
            self._refresh = qd_to_torch(self.trunc.state.refresh_a, copy=False)
        self.data = JointScratch(sizes={"combined_vertices": self.total, "envs": 1}, env_first=False)
        solver.register_struct("motion_pairs", self.contacts.pairs)
        solver.register_struct("motion_topology", self.contacts.topology_data)
        solver.register_struct("motion_projection", self.trunc.state)
        solver.register_struct("motion_workspace", self.data)

    def refresh_pending(self):
        if self._refresh is not None:
            return self._refresh.item() != 0
        return self.trunc.state.refresh_a.to_numpy()[0] != 0

    def prepare(self, body, pos, prev, cloth, errors, initial):
        # The second P4 flag is unused by the joint projector. Keep its detection age on device.
        state = self.trunc.state
        _pack(
            self.n,
            self.total,
            self.data,
            body,
            pos,
            prev,
            state.ref_pos,
            state.refresh_a,
            state.refresh_b,
            initial,
            self.interval or 0,
        )
        if self.contacts.sizes.bilateral and not self.device_refresh and not initial and not self.refresh_pending():
            return
        cloth.detect(pos, *errors, active_envs=state.refresh_a, graph=self.device_refresh)
        self.contacts.detect(
            self.data.origin,
            *errors,
            active_envs=state.refresh_a,
            graph=self.device_refresh,
        )

    def project(self, body, pos, update, initial, cloth, applied):
        with without_fast_math():
            if update is not None:
                _propose(self.n, self.total, self.data, body, update, initial)
            self._project(
                cloth.sizes,
                self.contacts.sizes,
                cloth.topology_data,
                cloth.pairs,
                self.contacts.topology_data,
                self.contacts.pairs,
                self.trunc.state,
                self.data,
                body,
                pos,
                applied,
                self.trunc.relaxation,
                self.trunc.max_displacement,
            )

    def pressure(self, out, dt, mu, epsilon):
        self.contacts.force(
            self.data.origin,
            self.data.previous,
            self.data.force,
            dt=dt,
            ke=self.k,
            kd=0.0,
            mu=mu,
            friction_epsilon=epsilon,
        )
        _add_pressure(self.n, self.data, out, self.contacts.sizes.bilateral)


class MotionStepper(NedoLearnedStepper):
    """One recorded scene with a prescribed or deformable body and optional sewn garments.

    Set the next frame with set_target before scene.step. The target and actual
    positions participate in scene state, including the lag allowed by joint DAT.
    """

    def __init__(self, vertices, faces, garment, plan, *, display_faces=None):
        super().__init__()
        self.vertices = np.ascontiguousarray(vertices, dtype=np.float32)
        self.faces = np.asarray(faces)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or not np.isfinite(self.vertices).all():
            raise ValueError("Expected finite (V,3) body vertices.")
        if (
            self.faces.ndim != 2
            or self.faces.shape[1] != 3
            or self.faces.dtype.kind not in "iu"
            or not len(self.faces)
            or self.faces.min() < 0
            or self.faces.max() >= len(vertices)
        ):
            raise ValueError(f"Expected nonempty body triangles with indices in [0, {len(vertices)}).")
        self.display_faces = self.faces if display_faces is None else np.asarray(display_faces)
        if (
            self.display_faces.ndim != 2
            or self.display_faces.shape[1] != 3
            or self.display_faces.dtype.kind not in "iu"
            or not len(self.display_faces)
            or self.display_faces.min() < 0
            or self.display_faces.max() >= len(vertices)
        ):
            raise ValueError(f"Expected display triangles indexing the {len(vertices)} body vertices.")
        self.plan = plan
        self.garment = garment
        self._shape_contacts = True
        self._scatter_contacts = plan.get("deformable_body") not in (None, False)
        if self._scatter_contacts:
            from eden.engine.solvers.nedo.deformable_body import body_config

            self._distance_bins = body_config(plan).distance_bins
        self.joint = None
        self.deformable = None
        self.garment_graph = None

    def _build_auxiliary_optimizer(self, solver, weights):
        if self.plan.get("deformable_body") not in (None, False):
            from eden.engine.solvers.nedo.deformable_body import DeformableBody

            if self.self_contact is None or not self._dat:
                raise ValueError("Deformable bodies require cloth contact and DAT.")
            self.deformable = DeformableBody(self, solver, weights)
            self.joint = self.deformable.joint

    def _contact_topology(self, model, threshold):
        if self.constraints.seam is None:
            return super()._contact_topology(model, threshold)
        return stitched_topology(model, threshold, self.constraints.seams, self.constraints.ratios)

    def build(self, solver):
        if (
            solver.n_envs
            or solver.n_bodies
            or solver.n_colliders
            or solver.options.subcycles != 1
            or solver._sim.substeps != 1
        ):
            raise ValueError(
                "Recorded NeDO motion needs one unbatched scene, one substep, one subcycle and no other colliders."
            )
        if solver.options.warp_contacts:
            if gs.backend != gs.cuda or not gs.use_ndarray or not solver.model.particle_free.all():
                raise ValueError(
                    "warp_contacts requires CUDA ndarrays and unpinned cloth. Set warp_contacts=False for the native solver."
                )
        else:
            self.constraints = GarmentConstraints(self.garment, solver.n_particles, len(self.vertices), self.plan)
            super().build(solver)

        self.body = MotionState(sizes={"motion_vertices": len(self.vertices), "envs": 1}, env_first=False)
        self.body.pos.from_numpy(self.vertices[:, None, :].copy())
        self.set_target(self.vertices)
        solver.register_struct("motion_body", self.body)
        solver.render_body = (np.asarray(self.display_faces, dtype=gs.np_int), self.body.pos)
        if solver.options.warp_contacts:
            from eden.engine.solvers.nedo.garment.motion import GarmentMotion

            self.network_backend, self.precision = "triton", "fp16"
            self.garment_graph = GarmentMotion(solver, self)
            return
        self.contact = AnimatedContact(
            self.vertices,
            self.faces,
            solver.n_particles,
            gs.device,
            graph=solver.options.cuda_graph,
        )
        physics = self.plan["physics"]
        self.radius = float(physics["body_contact_radius"])
        self.query_reach = max(0.05, self.radius + self.plan["solver"]["query_radius"])
        self.stiffness = float(physics["body_contact_stiffness"])
        self.friction = float(self.plan["material"]["friction"])
        self.epsilon = solver.options.friction_epsilon
        if self.deformable is None and "body_motion" in self.plan:
            if self.self_contact is None:
                raise ValueError("Joint body motion requires self-contact.")
            self.joint = JointProjection(solver, self.vertices, self.faces, self.plan["body_motion"])

    def set_target(self, vertices):
        vertices = np.asarray(vertices, dtype=np.float32)
        if vertices.shape != self.vertices.shape or not np.isfinite(vertices).all():
            raise ValueError(f"Expected a finite frame of shape {self.vertices.shape}, got {vertices.shape}.")
        self.body.target.from_numpy(vertices[:, None, :].copy())

    def _query(self, pos):
        self.contact.query(pos, self.body.previous, self.body.pos, self.query_reach)

    def _particle_contact_forces(self):
        out = self.forces.buffers.body_contact
        self.contact.evaluate(
            self._pos,
            self._pos_prev,
            out,
            self.radius,
            self.stiffness,
            self.friction,
            self.epsilon * self._dt,
        )
        self.constraints.apply(self._pos, self.body.pos, out)

    def step(self, solver):
        if self.garment_graph is not None:
            self.garment_graph.step()
            return
        _advance(
            self.body,
            len(self.vertices),
            self.joint is not None and self.deformable is None,
        )
        if self.deformable is not None:
            self.deformable.step(self, solver)
            return
        if self.joint is None:
            self._query(self._pos)
            super().step(solver)
            return

        joint = self.joint
        errors = (
            solver.nedo_state.errno,
            self._vt_overflow_code,
            self._ee_overflow_code,
        )
        self._start_kernel(*self._start, solver.pin_steps_left)
        cloth = self.self_contact
        state = self.truncation.state
        applied = self.scratch.applied
        options = solver.options
        joint.prepare(self.body, self._pos, self._pos_prev, cloth, errors, True)
        joint.project(self.body, self._pos, state.displacement, True, cloth, applied)
        for k in range(self._iterations):
            joint.prepare(self.body, self._pos, self._pos_prev, cloth, errors, False)
            self._query(self._pos)
            self._particle_contact_forces()
            joint.pressure(self.forces.buffers.body_contact, self._dt, self.friction, self.epsilon)
            cloth.force(
                self._pos,
                self._pos_prev,
                self.forces.buffers.self_contact,
                dt=self._dt,
                ke=options.soft_contact_ke,
                kd=options.soft_contact_kd,
                mu=options.soft_contact_mu,
                friction_epsilon=self.epsilon,
            )
            self._launch_inputs[k == 0]()
            self._network()
            update = self.optimizer.evaluate_update(solver.nedo_info.particles)
            joint.project(self.body, self._pos, update, False, cloth, applied)
            with without_fast_math():
                self.optimizer.commit(
                    solver.nedo_info.particles,
                    applied,
                    math.log(joint.trunc.max_displacement),
                )
        self._launch_end()
