# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c.
"""Coupled cloth + deformable body solver with shared NeDO weights, joint DAT, and CUDA Graph."""

import math
from dataclasses import replace
from weakref import proxy

import torch

from eden.engine.solvers.nedo.deformable_body import DeformableBodyConfig
from eden.engine.solvers.nedo.garment import contact as gc
from eden.engine.solvers.nedo.garment import kernels as garment
from eden.engine.solvers.nedo.garment.compat import launch_qd
from eden.engine.solvers.nedo.garment.joint import BodyDAT
from eden.engine.solvers.nedo.garment.recorded import (
    DETECTIONS,
    ITER,
    REFRESH,
    UPDATED,
    RecordedGraph,
)
from eden.engine.solvers.nedo.garment.topology import mesh_topology
from eden.engine.solvers.nedo.network.garment import History, MeshGraph
from eden.engine.solvers.nedo.network.garment_triton import FusedOptimizer


class DeformableBodyGraph(RecordedGraph):
    """Joint cloth and deformable body graph."""

    joint = True

    def read(self, control, measure):
        owner = self.owner
        owner.body_surf.copy_(self.x_prev[owner.nv :])
        owner._sync_full_positions(control.body_next)
        if measure:
            owner._compute_metrics(control.body_current, control.body_next, self.last_status[DETECTIONS])
        return self.cloth_prev, owner.positions, {}

    def __init__(self, owner: "DeformableBody", state, control):
        self.owner = proxy(owner)
        self.solver = proxy(owner.solver)
        self.cloth_net = owner.solver.fused
        self.body_net = owner.body_net
        self._init_state(owner, state, control)
        self._init_contact_buffers(owner)
        self._capture_graph(owner, state, control)

    def _init_state(self, owner: "DeformableBody", state, control):
        dev, nv, n_surf = owner.device, owner.nv, owner.n_surf
        n_tot = nv + n_surf
        self.x_prev, self.x_curr, self.x_next, self.x_prop, self.x_pred, self.grad = [
            torch.empty((n_tot, 3), dtype=torch.float32, device=dev) for _ in range(6)
        ]
        self.cloth_prev, self.cloth_curr, self.cloth_pred, self.cloth_grad = (
            self.x_prev[:nv],
            self.x_curr[:nv],
            self.x_pred[:nv],
            self.grad[:nv],
        )
        self.body_curr, self.body_grad = self.x_curr[nv:], self.grad[nv:]

        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        self.cloth_vel, self.cloth_prev_vel = state.velocity.clone(), prev_vel.clone()
        self.cloth_inertial = torch.empty((nv, 3), dtype=torch.float32, device=dev)
        self.cloth_history, self.body_history = state.history.clone(), owner.body_history.clone()
        self.body_curr_target = torch.empty((n_surf, 3), dtype=torch.float32, device=dev)
        self.body_next_target = torch.empty((n_surf, 3), dtype=torch.float32, device=dev)
        self.body_dm = torch.empty((len(owner.surf_faces), 2, 2), dtype=torch.float32, device=dev)
        self.body_area = torch.empty((len(owner.surf_faces),), dtype=torch.float32, device=dev)

    def _init_contact_buffers(self, owner: "DeformableBody"):
        if owner.joint.has_large or not (
            owner.config.self_contact or owner.solver.config.collision_backend == "counting"
        ):
            raise ValueError("Recorded garments require graph-compatible counting contact.")
        self._init_contacts(owner.joint.detector, owner.joint.snapshot, owner.joint.dat.query_radius)
        self._init_predictor(self.x_curr, self.x_pred, self.x_next, owner.config.init_substeps - 1)
        if self.stitch is not None and len(self.stitch.attachment_ids):
            self.stitch.targets = self.cloth_curr.new_empty((len(self.stitch.attachment_ids), 3))

    def _launch_finish(self):
        owner = self.owner
        launch_qd(
            garment.finish,
            owner.nv + owner.n_surf,
            [
                self.x_curr,
                self.x_prev,
                self.cloth_vel,
                self.cloth_prev_vel,
                self.status,
                self.finish_flag,
                float(owner.solver.model.config.dt),
                int(owner.solver.config.iterations),
            ],
        )

    def load_controls(self, control):
        owner = self.owner
        if owner.has_unused:
            torch.index_select(control.body_current, 0, owner.surf_ids, out=self.body_curr_target)
            torch.index_select(control.body_next, 0, owner.surf_ids, out=self.body_next_target)
        else:
            self.body_curr_target.copy_(control.body_current)
            self.body_next_target.copy_(control.body_next)

    def load(self, owner: "DeformableBody", state, control):
        nv = owner.nv
        self.x_prev[:nv].copy_(state.positions)
        self.x_prev[nv:].copy_(owner.body_surf_prev)
        self.x_curr[:nv].copy_(state.candidate)
        self.x_curr[nv:].copy_(owner.body_surf)
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        torch._foreach_copy_(
            [
                self.cloth_vel,
                self.cloth_prev_vel,
                self.cloth_inertial,
                self.cloth_history.last_gradient,
                self.cloth_history.last_update,
                self.cloth_history.log_scale,
                self.body_history.last_gradient,
                self.body_history.last_update,
                self.body_history.log_scale,
            ],
            [
                state.velocity,
                prev_vel,
                state.inertial,
                state.history.last_gradient,
                state.history.last_update,
                state.history.log_scale,
                owner.body_history.last_gradient,
                owner.body_history.last_update,
                owner.body_history.log_scale,
            ],
        )
        self.load_controls(control)
        owner._launch_body_rest_shape(self.body_next_target, self.body_dm, self.body_area)
        self.status[ITER].fill_(state.iteration)
        self.status[UPDATED].zero_()
        self.status[DETECTIONS].zero_()
        self.finish_flag.zero_()
        self.load_snapshot(owner.joint.snapshot)

    def prepare(self):
        owner, solver = self.owner, self.solver
        nv, n_surf = owner.nv, owner.n_surf
        self.status[REFRESH : REFRESH + 1].zero_()
        solver.predict(self.cloth_prev, self.cloth_vel, self.cloth_prev_vel, self.cloth_inertial, self.cloth_pred)
        launch_qd(
            garment.animate,
            n_surf,
            [self.x_prev, self.body_curr_target, self.body_next_target, self.x_pred, int(nv)],
        )
        owner._launch_body_rest_shape(self.body_next_target, self.body_dm, self.body_area)
        self._project_prediction(self.x_prev)

    def iteration(self):
        owner, solver = self.owner, self.solver
        nv, n_surf = owner.nv, owner.n_surf
        n_tot = nv + n_surf
        solver.energy.cloth_gradient(
            self.cloth_curr, self.cloth_inertial, self.cloth_prev, self.cloth_grad, self.drift_stats
        )
        if self.stitch is not None:
            if self.stitch.targets is not None and owner._att_surf_ids is not None:
                launch_qd(
                    garment.attach,
                    len(self.stitch.attachment_ids),
                    [
                        self.x_curr,
                        owner._att_surf_ids,
                        owner._att_bary,
                        owner._att_offsets,
                        self.stitch.targets,
                        int(nv),
                    ],
                )
            self.stitch.add_gradient(self.cloth_curr, self.cloth_grad)

        launch_qd(
            garment.spring,
            n_surf,
            [self.x_curr, self.body_next_target, self.grad, int(nv), float(owner.config.target_stiffness)],
        )
        self._add_contacts(self.x_curr, self.x_prev, self.grad)
        owner._launch_body_regularization(
            self.x_curr,
            self.body_curr,
            self.body_next_target,
            self.body_dm,
            self.body_area,
            self.grad,
            self.body_grad,
        )

        c_update, c_hist = self.cloth_net(
            gradient=self.cloth_grad[None], history=self.cloth_history, pinned=solver.model.pinned
        )
        b_update, b_hist = self.body_net(
            gradient=self.body_grad[None], history=self.body_history, pinned=owner.body_pinned
        )
        launch_qd(
            garment.update,
            n_tot,
            [
                self.x_curr,
                c_update[0],
                b_update[0],
                self.x_prop,
                int(nv),
            ],
        )
        self._project(self.x_prop, self.x_curr, self.x_next)
        launch_qd(
            garment.joint,
            n_tot,
            [
                self.x_curr,
                self.x_next,
                c_hist.last_gradient.reshape(-1, 3),
                c_hist.log_scale.reshape(-1, 3),
                b_hist.last_gradient.reshape(-1, 3),
                b_hist.log_scale.reshape(-1, 3),
                self.cloth_history.last_gradient.reshape(-1, 3),
                self.cloth_history.last_update.reshape(-1, 3),
                self.cloth_history.log_scale.reshape(-1, 3),
                self.body_history.last_gradient.reshape(-1, 3),
                self.body_history.last_update.reshape(-1, 3),
                self.body_history.log_scale.reshape(-1, 3),
                self.status,
                self.refresh_flag,
                owner.config.refresh_interval or 0,
                int(nv),
                float(owner.max_log_scale),
            ],
        )
        self._refresh_if_needed()


class DeformableBody:
    """Coupled cloth + deformable surface body stepper with minimal 3-term body gradient:
    g_b = k_target * (x_b - x_target) + g_reg(x_b; x_target) + g_contact(x_c, x_b).
    """

    def __init__(
        self,
        solver,
        body: torch.Tensor,
        body_faces: torch.Tensor,
        config: DeformableBodyConfig | None = None,
        targets=None,
        attachments=None,
    ):
        if not len(body_faces):
            raise ValueError("DeformableBody requires a non-empty body surface mesh")
        self.solver, self.config, self.targets = solver, config or DeformableBodyConfig(), targets
        self.device, self.nv, self.nb = body.device, len(solver.model.rest), len(body)
        self.positions = body.clone()

        body_surface = torch.zeros(self.nb, dtype=torch.bool, device=self.device)
        body_surface[body_faces.flatten()] = True
        self.surf_ids = body_surface.nonzero().flatten()
        self.n_surf = len(self.surf_ids)
        self.has_unused = not bool(body_surface.all())

        local_map = torch.full((self.nb,), -1, dtype=torch.long, device=self.device)
        local_map[self.surf_ids] = torch.arange(self.n_surf, device=self.device)
        surf_faces = local_map[body_faces].contiguous()
        surf_edges, _ = mesh_topology(surf_faces)
        self.surf_faces = surf_faces.int().contiguous()
        self.surf_edges = surf_edges.int().contiguous()
        self.body_surf = body[self.surf_ids].contiguous().clone()
        self.body_surf_prev = self.body_surf.clone()

        joint_cfg = replace(solver.config, query_radius=solver.config.query_radius * self.config.query_radius_scale)
        self.joint = BodyDAT(solver.model, self.body_surf, surf_faces, surf_edges, joint_cfg, self.config.self_contact)
        self.max_log_scale = math.log(0.5 * self.joint.dat.gamma * self.joint.dat.query_radius)

        self._empty_hinges = torch.empty((0, 4), dtype=torch.int32, device=self.device)
        self._empty_bweight = torch.empty(0, dtype=torch.float32, device=self.device)
        self._att_surf_ids = None
        if attachments is not None and attachments[0].numel():
            remapped = local_map[attachments[0]]
            if bool((remapped >= 0).all()):
                self._att_surf_ids = remapped.int().contiguous()
                self._att_bary = attachments[1].float().contiguous()
                self._att_offsets = attachments[2].float().contiguous()

        self.body_pinned = torch.zeros(self.n_surf, dtype=torch.bool, device=self.device)
        self.body_net = FusedOptimizer(solver.fused.weights, MeshGraph.build(surf_edges, self.n_surf))
        self.body_history: History | None = None

        self.metrics: dict = {}

    def _launch_body_rest_shape(self, target, dm, area):
        if self.config.regularization == "membrane" and self.config.membrane_stiffness > 0.0:
            launch_qd(garment.rest, len(self.surf_faces), [target, self.surf_faces, dm, area])

    def _launch_body_regularization(self, x_curr, body_curr, body_target, body_dm, body_area, grad, body_grad):
        reg, k_reg = self.config.regularization, float(self.config.membrane_stiffness)
        if reg == "membrane" and k_reg > 0.0:
            bulk_b = 3.0 * k_reg
            slope_b = (bulk_b * (1.0e-10 - 1.0) - k_reg) / 2.0e-10
            launch_qd(
                garment.elastic,
                len(self.surf_faces),
                [
                    body_curr,
                    self.surf_faces,
                    body_dm,
                    body_area,
                    self._empty_hinges,
                    self._empty_bweight,
                    k_reg,
                    bulk_b,
                    slope_b,
                    body_grad,
                ],
            )
        elif reg == "laplacian" and k_reg > 0.0:
            launch_qd(
                gc.body_laplacian,
                len(self.surf_edges),
                [x_curr, body_target, self.surf_edges, grad, int(self.nv), k_reg],
            )

    def _sync_full_positions(self, target_full: torch.Tensor):
        if self.has_unused:
            self.positions.copy_(target_full)
            self.positions[self.surf_ids] = self.body_surf
        else:
            self.positions.copy_(self.body_surf)

    def _compute_metrics(self, prev_body_full: torch.Tensor, target_full: torch.Tensor, detections: int):
        surf_tgt = target_full[self.surf_ids] if self.has_unused else target_full
        err = (self.body_surf - surf_tgt).norm(dim=-1)
        e0, e1 = self.surf_edges[:, 0].long(), self.surf_edges[:, 1].long()
        e_cur = (self.body_surf[e1] - self.body_surf[e0]).norm(dim=-1)
        e_tgt = (surf_tgt[e1] - surf_tgt[e0]).norm(dim=-1).clamp_min(1e-6)
        self.metrics = {
            "iterations": self.solver.config.iterations,
            "body_motion_max_mm": float((target_full - prev_body_full).norm(dim=-1).max()) * 1000.0,
            "body_target_mean_mm": float(err.mean() * 1000.0),
            "body_target_rms_mm": float(err.square().mean().sqrt() * 1000.0),
            "body_target_p99_mm": float(torch.quantile(err, 0.99) * 1000.0),
            "body_target_max_mm": float(err.max() * 1000.0),
            "body_edge_max": float((e_cur / e_tgt).max()),
            "joint_detections": detections,
        }
