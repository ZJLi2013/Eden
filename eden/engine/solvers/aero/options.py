"""Scene-local MAC grid in SI units."""

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveFloat, PositiveInt, model_validator

GridAxis = Annotated[int, Field(ge=4)]
Face = Literal["wall", "inlet", "open"]
Vector = tuple[float, float, float]
FACE_NAMES: tuple[str, ...] = ("x-", "x+", "y-", "y+", "z-", "z+")


class AirSource(BaseModel):
    """Circular actuator in world coordinates. Speed is positive in m/s."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)
    kind: Literal["fan", "jet", "suction"]
    center: Vector
    direction: Vector = (1, 0, 0)
    radius: PositiveFloat
    speed: PositiveFloat

    @model_validator(mode="after")
    def check_direction(self):
        if not math.hypot(*self.direction):
            raise ValueError(f"AirSource direction must be nonzero, got {self.direction}.")
        return self


def validate_source(options: "AeroOptions", source: AirSource) -> None:
    """Validate an actuator against grid bounds, spacing, and boundary configuration."""
    if not isinstance(source, AirSource):
        raise TypeError(f"Expected AirSource, got {type(source).__name__}.")
    if options.boundaries is None and source.kind != "fan":
        raise ValueError(
            f"AirSource(kind={source.kind!r}) requires bounded `boundaries` with at least one 'open' face; "
            "periodic grids (`boundaries=None`) only support kind='fan'."
        )
    if source.radius < options.spacing:
        raise ValueError(
            f"AirSource radius ({source.radius} m) must be at least one grid cell (`spacing={options.spacing} m`)."
        )
    hi = tuple(a + n * options.spacing for a, n in zip(options.origin, options.resolution))
    if not all(a <= x < b for x, a, b in zip(source.center, options.origin, hi)):
        lo_fmt = tuple(round(a, 9) for a in options.origin)
        hi_fmt = tuple(round(b, 9) for b in hi)
        raise ValueError(f"AirSource center {source.center} is outside the air grid bounds [{lo_fmt}, {hi_fmt}).")


class AeroOptions(BaseModel):
    """Air box with face-centered velocities. The origin is the lower cell corner.

    All shells in an environment share the air, periodic by default. Air in different environments
    is independent. The wind is an initial condition, not an externally maintained velocity.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)
    resolution: tuple[GridAxis, GridAxis, GridAxis] = (24, 24, 32)
    spacing: PositiveFloat = 0.0125
    origin: Vector = (-0.15, -0.15, 0.2)
    wind: Vector = (0.0, 0.0, 0.0)
    density: PositiveFloat = 1.2
    viscosity: float = Field(default=1.5e-5, ge=0.0, description="Kinematic viscosity in m²/s")
    transport: Literal["donor", "muscl", "particles", "flowmap"] = "donor"
    """Donor-cell Euler, MUSCL RK2, remeshed particles or persistent forward flow maps.

    Under `"muscl"`, `"particles"` and `"flowmap"`, incoming `"open"` faces draw ambient
    `wind` momentum instead of extrapolating interior wake velocity.
    """
    map_steps: int = Field(default=3, ge=2, le=4)
    """Rebase the map after this many CFL steps to stay inside the periodic halo."""
    shell_sampling: Literal["vertex", "centroid"] = "vertex"
    """Enforce free slip at shell vertices or at each triangle centroid."""
    interface_kernel: Literal["linear", "peskin3"] = "linear"
    """Interpolation and spreading kernel for immersed surfaces, in grid cells."""
    coupling: Literal["split", "strong"] = "split"
    anderson_depth: int = Field(
        default=0, ge=0, le=16, description="Strong coupling load history. Zero selects Aitken relaxation."
    )
    coupling_iterations: PositiveInt = 32
    coupling_tolerance: PositiveFloat = 1e-4
    iterations: PositiveInt = 24
    tolerance: PositiveFloat = 1e-6
    max_subcycles: PositiveInt = 32
    check_interval: NonNegativeInt = Field(
        default=4,
        description="PCG iterations between early-exit convergence checks; 0 runs all iterations without host syncs.",
    )
    boundaries: tuple[Face, Face, Face, Face, Face, Face] | None = None
    """Face order x-, x+, y-, y+, z-, z+. None selects the periodic FFT solver."""
    inlet_velocity: Vector = (0, 0, 0)
    sources: tuple[AirSource, ...] = ()

    @model_validator(mode="after")
    def check_boundaries(self):
        if self.anderson_depth and self.coupling != "strong":
            raise ValueError(
                f"Anderson mixing (`anderson_depth={self.anderson_depth}`) requires strong coupling "
                f"(`coupling='strong'`, got {self.coupling!r})."
            )
        if self.map_steps != 3 and self.transport != "flowmap":
            raise ValueError(
                f"`map_steps={self.map_steps}` only applies to `transport='flowmap'`, got `transport={self.transport!r}`."
            )
        if self.boundaries is None:
            if any(self.inlet_velocity):
                raise ValueError(
                    f"`inlet_velocity={self.inlet_velocity}` requires bounded `boundaries` with at least one 'inlet' "
                    "face and one 'open' face (currently `boundaries=None`)."
                )
        else:
            if "open" not in self.boundaries:
                raise ValueError(
                    f"A bounded grid needs at least one 'open' pressure reference face, got boundaries={self.boundaries}."
                )
            if "inlet" not in self.boundaries and any(self.inlet_velocity):
                raise ValueError(
                    f"`inlet_velocity={self.inlet_velocity}` is nonzero, but boundaries={self.boundaries} has no "
                    "'inlet' face. Add an 'inlet' face or leave `inlet_velocity=(0.0, 0.0, 0.0)`."
                )
            for i, face in enumerate(self.boundaries):
                if face == "inlet" and (-1) ** (i % 2) * self.inlet_velocity[i // 2] <= 0:
                    sign = "positive" if i % 2 == 0 else "negative"
                    raise ValueError(
                        f"Inlet velocity {self.inlet_velocity} on face {FACE_NAMES[i]!r} must point into the domain "
                        f"({sign} along axis {'xyz'[i // 2]})."
                    )
        if self.coupling == "strong" and self.tolerance >= self.coupling_tolerance:
            raise ValueError(
                f"Strong AERO requires inner `tolerance` ({self.tolerance}) to be strictly less than "
                f"`coupling_tolerance` ({self.coupling_tolerance}). Lower `tolerance` or raise `coupling_tolerance`."
            )
        for source in self.sources:
            validate_source(self, source)
        return self
