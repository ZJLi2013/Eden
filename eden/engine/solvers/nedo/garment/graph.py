# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c.
from dataclasses import replace
from weakref import proxy

import torch

from eden.engine.solvers.nedo.garment import kernels as garment
from eden.engine.solvers.nedo.garment.compat import launch_qd
from eden.engine.solvers.nedo.garment.energy import scalar_terms
from eden.engine.solvers.nedo.garment.recorded import (
    EE_COUNT,
    ITER,
    REFRESH,
    UPDATED,
    VT_COUNT,
    RecordedGraph,
)
from eden.engine.solvers.nedo.garment.state import ContactPairs, State


class IterationGraph(RecordedGraph):
    """Cloth graph with prescribed body motion."""

    joint = False

    def read(self, control, measure):
        terms = {}
        if measure:
            # Energies use the previous position, so complete the velocity
            # update only after the diagnostic pass on these frames.
            s = self.state
            energies = self.solver.energy.evaluate(
                s.candidate,
                s.inertial,
                s.positions,
                self.body,
                cloth_pairs=self.active_pairs(),
            )
            if self.stitch is not None:
                self.stitch.add_terms(s.candidate, energies)
            terms = scalar_terms(energies)
            self._launch_finish()
        return self.state.positions, control.body_next, terms

    def __init__(self, solver, state, control):
        # Release graph pools with the owning solver, not during a later capture's GC.
        self.solver = proxy(solver)
        self.network = solver.fused
        self._init_state(solver, state, control)
        self._init_contact_buffers(solver, state)
        self._capture_graph(state, control)

    def _init_state(self, solver, state, control):
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        self.state = State(
            state.positions.clone(),
            state.velocity.clone(),
            previous_velocity=prev_vel.clone(),
            history=state.history.clone(),
            candidate=state.candidate.clone(),
            inertial=state.inertial.clone(),
        )
        self.control = replace(
            control,
            body_current=control.body_current.clone(),
            body_next=control.body_next.clone(),
        )
        self.body = state.body_contact.clone() if state.body_contact is not None else None

    def _init_contact_buffers(self, solver, state):
        device = state.positions.device
        self._init_contacts(solver.detector, state.collision_snapshot, solver.config.query_radius)
        self.gradient = torch.empty_like(state.positions)
        self.proposed = torch.empty_like(state.positions)
        # A relaxed initial guess must never alias the inertial energy target.
        relax = solver.config.predictor_stretch is not None or (
            solver.config.initialization != "inertial" and solver.model.config.gravity != 0.0
        )
        target = self.proposed if relax else self.state.inertial
        self._init_predictor(self.state.candidate, target, torch.empty_like(state.positions), 7 if relax else 0)

        num_components = solver.body_query.n_comps if solver.body_query is not None else 1
        if num_components == 1:
            prev_face_shape = (len(state.positions),)
        else:
            prev_face_shape = (len(state.positions), num_components)
        self.body_prev_faces = torch.full(prev_face_shape, -1, dtype=torch.int32, device=device)

    def _launch_finish(self):
        state = self.state
        launch_qd(
            garment.finish,
            len(state.positions),
            [
                state.candidate,
                state.positions,
                state.velocity,
                state.previous_velocity,
                self.status,
                self.finish_flag,
                float(self.solver.model.config.dt),
                int(self.solver.config.iterations),
            ],
        )

    def load_controls(self, control):
        torch._foreach_copy_(
            [self.control.body_current, self.control.body_next], [control.body_current, control.body_next]
        )

    def load(self, state, control):
        targets = [
            self.state.positions,
            self.state.velocity,
            self.state.previous_velocity,
            self.state.history.last_gradient,
            self.state.history.last_update,
            self.state.history.log_scale,
            self.state.candidate,
            self.state.inertial,
        ]
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        sources = [
            state.positions,
            state.velocity,
            prev_vel,
            state.history.last_gradient,
            state.history.last_update,
            state.history.log_scale,
            state.candidate,
            state.inertial,
        ]
        if self.body is not None:
            contact = state.body_contact
            targets.extend((self.body.collision_points, self.body.collision_displacement, self.body.collision_normals))
            sources.extend((contact.collision_points, contact.collision_displacement, contact.collision_normals))
            if self.solver.body_query is not None:
                self.solver.body_query.invalidate_cache(self.body_prev_faces)
            else:
                self.body_prev_faces.fill_(-1)
        torch._foreach_copy_(targets, sources)
        self.load_controls(control)
        self.status[ITER].fill_(state.iteration)
        self.status[UPDATED].zero_()
        self.finish_flag.zero_()
        self.load_snapshot(state.collision_snapshot)

    def refit_body(self):
        body_query = self.solver.body_query
        if body_query is not None:
            body_query.refit(self.control.body_next)

    def prepare(self):
        state = self.state
        solver = self.solver
        control = self.control
        if solver.body_query is not None:
            cull_radius = max(0.05, solver.model.config.body_contact_radius + solver.config.query_radius)
            solver.body_query.query_into(
                state.positions,
                control.body_next,
                control.body_current,
                self.body,
                max_dist=1.0e8,
                cull_radius=cull_radius,
                prev_faces=self.body_prev_faces,
                refit=False,
            )
        self.status[REFRESH : REFRESH + 1].zero_()
        solver.predict(state.positions, state.velocity, state.previous_velocity, state.inertial, self.pred_target)
        self._project_prediction(state.positions)

    def iteration(self):
        state = self.state
        solver = self.solver
        current = state.candidate
        gradient = self.gradient
        cfg = solver.model.config
        solver.energy.cloth_gradient(
            current, state.inertial, state.positions, gradient, self.drift_stats, self.body, cfg.body_contact_stiffness
        )
        if cfg.cloth_contact_stiffness:
            self._add_contacts(current, state.positions, gradient)
        if self.stitch is not None:
            self.stitch.add_gradient(current, gradient)
        update, history = self.network(
            gradient=gradient[None],
            history=state.history,
            pinned=solver.model.pinned,
        )
        if self.body is None or cfg.body_contact_stiffness <= 0.0:
            torch.add(current, update[0], out=self.proposed)
        else:
            launch_qd(
                garment.propose,
                len(current),
                [
                    state.positions,
                    current,
                    update[0],
                    self.proposed,
                    solver.graph.neighbors,
                    solver.graph.row_ptr,
                    solver.model.rest,
                    solver.model.vertex_mass,
                    self.status,
                    self.body.collision_points,
                    self.body.collision_normals,
                    min(1.0, cfg.dt / 0.1),  # Relax excess strain over a 100 ms time scale.
                ],
            )
        self._project(self.proposed, current, self.projected)
        arrays = [
            tensor.reshape(-1, 3)
            for tensor in (
                current,
                self.projected,
                history.last_gradient,
                history.log_scale,
                state.candidate,
                state.history.last_gradient,
                state.history.last_update,
                state.history.log_scale,
            )
        ]
        launch_qd(
            garment.accept,
            len(current),
            [*arrays, self.status, self.condition, self.no_refresh, float(solver.max_log_scale)],
        )
        self._refresh_if_needed()

    def active_pairs(self) -> ContactPairs:
        vt_count = self.last_status[VT_COUNT]
        ee_count = self.last_status[EE_COUNT]
        return ContactPairs(
            self.pairs.vertex_ids[:vt_count],
            self.pairs.face_ids[:vt_count],
            self.pairs.edge_a[:ee_count],
            self.pairs.edge_b[:ee_count],
        )
