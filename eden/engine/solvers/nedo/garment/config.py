# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c.
from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    density: float = 0.2
    tri_ke: float = 10.0  # N/m (includes thickness)
    tri_ka: float = 20.0
    edge_ke: float = 1e-3  # 0.5 * edge_ke * rest_length * angle^2
    friction: float = 0.6
    cloth_friction: float | None = None


@dataclass(frozen=True)
class PhysicsConfig:
    dt: float = 1 / 300
    gravity: float = 9.81
    damping_rate: float = 0.0
    body_contact_radius: float = 0.002
    body_contact_stiffness: float = 1000.0
    cloth_contact_radius: float = 0.002
    cloth_contact_stiffness: float = 1000.0
    friction_eps: float = 0.01


@dataclass(frozen=True)
class SolverConfig:
    iterations: int = 30
    cuda_graph: bool = True
    reuse_contacts: bool = False
    dat: bool = False
    query_radius: float = 0.02
    dat_gamma: float = 0.85
    initialization: str = "adaptive"
    predictor_stretch: float | None = None
    rest_exclusion_radius: float = 0.0
    filter_rings: int = 2
    edge_eps: float = 1e-5
    vt_buffer_size: int | None = None
    ee_buffer_size: int | None = None
    grid_row_reserve: tuple[int, int] | None = None
    graph_pair_reserve: tuple[int, int] | None = None
    collision_backend: str = "grid"

    def __post_init__(self):
        if self.collision_backend not in ("grid", "counting"):
            raise ValueError(f"Unknown collision backend: {self.collision_backend!r}")
        if self.initialization not in ("inertial", "adaptive", "gravity"):
            raise ValueError(f"Unknown initialization mode: {self.initialization!r}")
        if self.grid_row_reserve is not None:
            object.__setattr__(self, "grid_row_reserve", tuple(self.grid_row_reserve))
        if self.graph_pair_reserve is not None:
            object.__setattr__(self, "graph_pair_reserve", tuple(self.graph_pair_reserve))
