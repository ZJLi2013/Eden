# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c.
import math
from dataclasses import dataclass

import torch


@dataclass
class History:
    last_gradient: torch.Tensor
    last_update: torch.Tensor
    log_scale: torch.Tensor

    @classmethod
    def zeros(cls, like: torch.Tensor, initial_scale: float = 1e-4) -> "History":
        return cls(
            torch.zeros_like(like),
            torch.zeros_like(like),
            like.new_full((*like.shape[:-2], 1, 3), math.log(initial_scale)),
        )

    def clone(self) -> "History":
        return History(self.last_gradient.clone(), self.last_update.clone(), self.log_scale.clone())


@dataclass(frozen=True)
class MeshGraph:
    neighbors: torch.Tensor
    row_ptr: torch.Tensor

    @classmethod
    def build(cls, edges: torch.Tensor, vertices: int) -> "MeshGraph":
        """CSR neighbors from undirected (E, 2) mesh edges, including one self-loop per vertex."""
        loops = torch.arange(vertices, device=edges.device).expand(2, -1)
        sources, destinations = torch.cat((edges.T, edges.T.flip(0), loops), dim=1)
        neighbors = sources[destinations.argsort(stable=True)]
        counts = torch.bincount(destinations, minlength=vertices)
        row_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        return cls(neighbors, row_ptr)
