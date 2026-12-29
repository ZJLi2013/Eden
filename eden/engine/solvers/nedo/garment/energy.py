# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c.
import torch

from eden.engine.solvers.nedo.garment import contact as gc
from eden.engine.solvers.nedo.garment import kernels as garment
from eden.engine.solvers.nedo.garment.compat import launch_qd
from eden.engine.solvers.nedo.garment.config import SolverConfig

TERM_NAMES = (
    "inertia",
    "stretching",
    "bending",
    "gravity",
    "body_contact",
    "body_friction",
    "cloth_contact",
    "cloth_friction",
)


def scalar_terms(terms):
    return dict(zip(terms, torch.stack(tuple(terms.values())).tolist()))


def _stretching_coefficients(material):
    # Derivative d(density)/d(det) evaluated at det = 1e-20 (J = 1e-10) for C^1 extension.
    bulk = material.tri_ka + material.tri_ke
    slope = (bulk * (1e-10 - 1) - material.tri_ke) / 2e-10
    return bulk, slope


class Energy:
    """Physical incremental potential and analytical gradients (pure Quadrants)."""

    def __init__(self, model, solver_config: SolverConfig | None = None):
        self.model = model
        self.solver_config = solver_config or SolverConfig()
        self.bins = max(len(model.rest), len(model.faces), len(model.bending_indices))
        self._empty_body_planes = model.rest.new_empty((0, 0, 3))
        self._static_tensors = (
            model.vertex_mass,
            model.faces.int().contiguous(),
            model.dm_inverse.contiguous(),
            model.face_area.contiguous(),
            model.bending_indices.int().contiguous(),
            model.bending_weight.contiguous(),
            model.edges.int().contiguous(),
        )

    @torch.no_grad()
    def evaluate(self, candidate, inertial, current, body_contact=None, *, cloth_pairs):
        config, material = self.model.config, self.model.material
        mass, faces, dm, area, hinges, bending_weight, edges = self._static_tensors
        body = (
            (self._empty_body_planes, self._empty_body_planes, self._empty_body_planes)
            if body_contact is None
            else (
                body_contact.collision_points,
                body_contact.collision_displacement,
                body_contact.collision_normals,
            )
        )
        pairs = cloth_pairs.tensors()
        body_k = config.body_contact_stiffness
        cloth_k = config.cloth_contact_stiffness
        cloth_friction = material.friction if material.cloth_friction is None else material.cloth_friction
        bulk, slope = _stretching_coefficients(material)
        pair_count = len(pairs[0]) + len(pairs[2]) if cloth_k else 0
        count = max(self.bins, pair_count)
        values = candidate.new_zeros((len(TERM_NAMES), self.bins))
        launch_qd(
            gc.physical_values,
            count,
            [
                candidate,
                inertial,
                current,
                mass,
                faces,
                dm,
                area,
                hinges,
                bending_weight,
                edges,
                *pairs,
                *body,
                float(config.dt),
                float(config.friction_eps * config.dt),
                float(config.gravity),
                float(material.tri_ke),
                float(bulk),
                float(slope),
                float(config.body_contact_radius),
                float(config.cloth_contact_radius),
                float(body_k),
                float(cloth_k),
                float(material.friction),
                float(cloth_friction),
                float(self.solver_config.edge_eps),
                values,
            ],
        )
        totals = values.sum(1)
        return dict(zip(TERM_NAMES, totals.unbind(), strict=True))

    def cloth_gradient(self, candidate, inertial, current, gradient, drift_stats, body_contact=None, body_k=0.0):
        """Initialize cloth gradients before stitches and pair contact contributions."""
        config, material = self.model.config, self.model.material
        mass, faces, dm, area, hinges, bending_weight, _ = self._static_tensors
        body = (
            [self._empty_body_planes] * 3
            if body_contact is None
            else [body_contact.collision_points, body_contact.collision_displacement, body_contact.collision_normals]
        )
        launch_qd(
            garment.vertex,
            len(candidate),
            [
                candidate,
                inertial,
                current,
                mass,
                config.dt,
                config.gravity,
                *body,
                config.body_contact_radius,
                body_k,
                material.friction,
                config.friction_eps * config.dt,
                gradient,
                drift_stats,
            ],
        )
        count = max(len(faces), len(hinges))
        if count:
            bulk, slope = _stretching_coefficients(material)
            launch_qd(
                garment.elastic,
                count,
                [candidate, faces, dm, area, hinges, bending_weight, material.tri_ke, bulk, slope, gradient],
            )


class StitchEnergy:
    def __init__(self, indices, ratios, stiffness, attachment_ids, attachment_stiffness):
        self.indices = indices.contiguous()
        self.ratios = ratios.contiguous()
        self.stiffness = stiffness
        self.attachment_ids = attachment_ids.contiguous()
        self.attachment_stiffness = attachment_stiffness
        self.targets = None
        self.empty_values = ratios.new_empty(0)
        self.empty_vectors = ratios.new_empty((0, 3))

    def _constraints(self, candidate, values, gradient):
        if len(self.attachment_ids) and self.targets is None:
            raise ValueError("body attachment targets must be set before evaluation")
        count = max(len(self.indices), len(self.attachment_ids))
        if count:
            targets = self.empty_vectors if self.targets is None else self.targets
            launch_qd(
                garment.stitch,
                count,
                [
                    candidate,
                    self.indices,
                    self.ratios,
                    self.stiffness,
                    self.attachment_ids,
                    targets,
                    self.attachment_stiffness,
                    values,
                    gradient,
                ],
            )

    def add_gradient(self, candidate, gradient):
        self._constraints(candidate, self.empty_values, gradient)

    def add_terms(self, candidate, terms):
        values = candidate.new_zeros(2)
        self._constraints(candidate, values, self.empty_vectors)
        terms["stitch"] = values[0]
        if len(self.attachment_ids):
            terms["attachment"] = values[1]
