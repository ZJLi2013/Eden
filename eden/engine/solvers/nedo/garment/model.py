# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c.
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from eden.engine.solvers.nedo.garment.config import Material, PhysicsConfig
from eden.engine.solvers.nedo.garment.topology import (
    contact_filter_keys,
    mesh_topology,
)


@dataclass
class Model:
    rest: torch.Tensor
    faces: torch.Tensor
    edges: torch.Tensor
    bending_indices: torch.Tensor
    bending_weight: torch.Tensor
    dm_inverse: torch.Tensor
    face_area: torch.Tensor
    vertex_mass: torch.Tensor
    rest_edge_length: torch.Tensor
    pinned: torch.Tensor
    vertex_triangle_filter: torch.Tensor
    edge_edge_filter: torch.Tensor
    material: Material
    config: PhysicsConfig

    def edge_ratios(self, positions: torch.Tensor) -> torch.Tensor:
        start, end = self.edges.T
        return (positions[..., end, :] - positions[..., start, :]).norm(dim=-1) / self.rest_edge_length


class ModelBuilder:
    """Precompute cloth rest geometry, topology, and collision filters for reusable Model builds."""

    def __init__(self, rest, faces, *, pinned=None, stitches=None):
        self.rest = rest
        self.faces = faces
        self.pinned = pinned
        has_stitches = stitches is not None and stitches[0].numel() > 0
        self._stitches = tuple(t.detach().clone() for t in stitches) if has_stitches else None
        self._geometry = None
        self._filters = {}

    def build(self, material=None, config=None, *, filter_rings: int = 2) -> Model:
        material = material or Material()
        config = config or PhysicsConfig()
        if self._geometry is None:
            self._geometry = self._build_geometry()
        geometry, vertex_area, hinge_length = self._geometry
        if filter_rings not in self._filters:
            mesh = (geometry["faces"], geometry["edges"], len(geometry["rest"]), filter_rings)
            self._filters[filter_rings] = contact_filter_keys(*mesh, self._stitches)
        vt_filter, ee_filter = self._filters[filter_rings]
        return Model(
            **geometry,
            vertex_mass=vertex_area * material.density,
            bending_weight=material.edge_ke * hinge_length,
            vertex_triangle_filter=vt_filter,
            edge_edge_filter=ee_filter,
            material=material,
            config=config,
        )

    def _build_geometry(self):
        rest = self.rest.detach().clone()
        faces = self.faces.to(device=rest.device, dtype=torch.long).clone()
        triangles = rest[faces]
        first = triangles[:, 1] - triangles[:, 0]
        second = triangles[:, 2] - triangles[:, 0]
        cross = torch.cross(first, second, dim=-1)
        area = 0.5 * cross.norm(dim=-1)
        if (area <= 1e-12).any():
            raise ValueError("rest triangles must have positive area")

        basis0 = F.normalize(first, dim=-1)
        basis1 = F.normalize(torch.cross(F.normalize(cross, dim=-1), basis0, dim=-1), dim=-1)
        dm = torch.stack((basis0, basis1), dim=-2) @ torch.stack((first, second), dim=-1)

        vertex_area = rest.new_zeros(len(rest))
        for corner in range(3):
            vertex_area.index_add_(0, faces[:, corner], area / 3)

        edges, bending_indices = mesh_topology(faces)
        shared_edges = bending_indices[:, 2:]
        hinge_length = (rest[shared_edges[:, 1]] - rest[shared_edges[:, 0]]).norm(dim=-1)

        if self.pinned is None:
            pinned = torch.zeros(len(rest), dtype=torch.bool, device=rest.device)
        else:
            pinned = self.pinned.to(device=rest.device, dtype=torch.bool).clone()

        geometry = {
            "rest": rest,
            "faces": faces,
            "edges": edges,
            "bending_indices": bending_indices,
            "dm_inverse": torch.linalg.inv(dm),
            "face_area": area,
            "rest_edge_length": (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1),
            "pinned": pinned,
        }
        return geometry, vertex_area, hinge_length
