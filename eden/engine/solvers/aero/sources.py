"""Regularized disk actuators. Fans exchange momentum only, ports also exchange volume."""

import math
from collections.abc import Sequence

import torch

from eden.engine.solvers.aero.options import AeroOptions, AirSource, validate_source


def source_fields(
    options: AeroOptions, sources: Sequence[AirSource], like: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dx = options.spacing
    size = options.resolution
    bounded = options.boundaries is not None
    lagrangian = options.transport in ("particles", "flowmap")
    rate = torch.zeros_like(like[:1])
    drive = torch.zeros_like(rate)
    divergence = like.new_zeros(size)
    cell_coords = [torch.arange(n, device=like.device, dtype=like.dtype) * dx + a for n, a in zip(size, options.origin)]
    face_coords = (
        [torch.arange(n + 1, device=like.device, dtype=like.dtype) * dx + a for n, a in zip(size, options.origin)]
        if bounded
        else cell_coords
    )
    for source in sources:
        validate_source(options, source)
        axis = [v / math.hypot(*source.direction) for v in source.direction]

        def disk(face: int | None, source: AirSource = source, axis: list[float] = axis) -> torch.Tensor:
            d = []
            for i in range(3):
                c = face_coords[i] if i == face else cell_coords[i]
                x = c + (0.0 if i == face else dx / 2) - source.center[i]
                if not bounded:
                    length = dx * size[i]
                    x = x - length * torch.round(x / length)
                d.append(x)
            offsets = torch.meshgrid(*d, indexing="ij")
            axial = offsets[0] * axis[0] + offsets[1] * axis[1] + offsets[2] * axis[2]
            r2 = (offsets[0].square() + offsets[1].square() + offsets[2].square() - axial.square()).clamp_min(0)
            return torch.exp(-0.5 * (axial / dx) ** 2 - 2 * (r2 / source.radius**2) ** 2)

        if source.kind == "fan":
            for i in range(3):
                k = disk(i) * source.speed / dx
                region = (slice(None), i, *(slice(n + int(bounded and i == j)) for j, n in enumerate(size)))
                rate[region] += k
                drive[region] += k * (source.speed * axis[i])
        else:
            weights = disk(None)
            flow = math.pi * source.radius**2 * source.speed
            volume = flow * weights / (weights.sum() * dx**3)
            divergence += volume if source.kind == "jet" else -volume
            # Conservative flux transport (-div(u u)) already supplies -(div u) u:
            # -k u for jets and +k u for suction. Lagrangian particle/flowmap
            # transport advances Du/Dt = 0 without -(div u) u, so jets must relax
            # toward the jet speed (rate += k) while suction withdraws fluid at
            # its local velocity without extra drag (rate = 0).
            for i in range(3):
                padded = torch.cat((volume.narrow(i, 0, 1), volume, volume.narrow(i, -1, 1)), i)
                k = (padded.narrow(i, 0, size[i] + 1) + padded.narrow(i, 1, size[i] + 1)) / 2
                region = (slice(None), i, *(slice(n + int(i == j)) for j, n in enumerate(size)))
                if source.kind == "jet":
                    if lagrangian:
                        rate[region] += k
                    drive[region] += k * (source.speed * axis[i])
                elif not lagrangian:
                    rate[region] += k
    return rate, drive, divergence
