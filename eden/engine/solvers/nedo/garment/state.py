# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c.
from dataclasses import dataclass

import torch

from eden.engine.solvers.nedo.network.garment import History


@dataclass(frozen=True)
class ContactPlanes:
    collision_points: torch.Tensor
    collision_displacement: torch.Tensor
    collision_normals: torch.Tensor

    def clone(self) -> "ContactPlanes":
        return ContactPlanes(
            self.collision_points.clone(),
            self.collision_displacement.clone(),
            self.collision_normals.clone(),
        )


@dataclass(frozen=True)
class ContactPairs:
    vertex_ids: torch.Tensor
    face_ids: torch.Tensor
    edge_a: torch.Tensor
    edge_b: torch.Tensor
    bucket_ends: torch.Tensor | None = None
    bucket_radius: float = 0.0

    def tensors(self):
        return (self.vertex_ids, self.face_ids, self.edge_a, self.edge_b)


@dataclass(frozen=True)
class Control:
    body_current: torch.Tensor
    body_next: torch.Tensor


@dataclass(frozen=True)
class ContactSnapshot:
    reference: torch.Tensor
    contacts: ContactPairs


@dataclass
class State:
    positions: torch.Tensor
    velocity: torch.Tensor
    previous_velocity: torch.Tensor | None = None
    history: History | None = None
    candidate: torch.Tensor | None = None
    inertial: torch.Tensor | None = None
    iteration: int = 0
    collision_snapshot: ContactSnapshot | None = None
    body_contact: ContactPlanes | None = None
