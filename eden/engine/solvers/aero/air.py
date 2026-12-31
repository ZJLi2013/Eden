"""Staggered-grid incompressible flow, batched over independent environments.

Each component sits on the low face of its cell. Divergence and gradient are negative
adjoints. The pressure Poisson solve uses the eigenvalues of their discrete product.
"""

import itertools
import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import torch

from eden.engine.solvers.aero.boundaries import OpenBox, limited_slope
from eden.engine.solvers.aero.options import AeroOptions, AirSource
from eden.engine.solvers.aero.particles import FaceParticles, FlowMaps
from eden.engine.solvers.aero.sources import source_fields


class MACGrid:
    def __init__(
        self, options: AeroOptions, batch: int, *, device: torch.device | str | None, dtype: torch.dtype
    ) -> None:
        if min(options.resolution) < 4:
            raise ValueError(f"AERO needs at least four cells per axis, got {options.resolution}")
        if batch < 1:
            raise ValueError(f"AERO batch size must be positive, got {batch}")
        self.options = options
        self.dx = options.spacing
        self.cell_mass = options.density * self.dx**3
        self._origin = torch.tensor(options.origin, device=device, dtype=dtype)
        self._wind = torch.tensor(options.wind, device=device, dtype=dtype).view(3, 1, 1, 1)
        self._offsets = 0.5 * (1 - torch.eye(3, device=device, dtype=dtype))
        stencil = (-1, 0, 1) if options.interface_kernel == "peskin3" else (0, 1)
        self._corners = torch.tensor(list(itertools.product(stencil, repeat=3)), device=device, dtype=torch.long)
        self._corners_bool = self._corners.bool()
        self._resolution = torch.tensor(options.resolution, device=device, dtype=torch.long)
        self._last = self._resolution - 1 + torch.eye(3, device=device, dtype=torch.long)
        shape = tuple(n + int(options.boundaries is not None) for n in options.resolution)
        self.velocity = self._wind.unsqueeze(0).expand(batch, 3, *shape).contiguous()
        self.box = OpenBox(options, self.velocity) if options.boundaries is not None else None
        self.particles: FaceParticles | None = FaceParticles(self) if options.transport == "particles" else None
        self.maps: FlowMaps | None = FlowMaps(self) if options.transport == "flowmap" else None
        if self.maps is not None:
            self.particles = self.maps
        self.rate: torch.Tensor | None = None
        self.drive: torch.Tensor | None = None
        self.target_divergence: torch.Tensor | float = 0.0
        self.set_sources(options.sources)
        if self.box is not None:
            self.velocity = self.box.project(self.velocity, self.target_divergence)
            return
        frequencies = [
            (torch.fft.rfftfreq if i == 2 else torch.fft.fftfreq)(n, device=device, dtype=dtype)
            for i, n in enumerate(options.resolution)
        ]
        kx, ky, kz = torch.meshgrid(*frequencies, indexing="ij")
        laplacian = -4 * (torch.sin(math.pi * kx) ** 2 + torch.sin(math.pi * ky) ** 2 + torch.sin(math.pi * kz) ** 2)
        laplacian[0, 0, 0] = 1
        self._inv_laplacian = 1.0 / laplacian
        self._inv_laplacian[0, 0, 0] = 0

    def set_sources(self, sources: Iterable[AirSource]) -> None:
        """Replace actuators for subsequent advances, including moving nozzles."""
        sources_tuple = tuple(sources)
        if sources_tuple:
            self.rate, self.drive, self.target_divergence = source_fields(self.options, sources_tuple, self.velocity)
        else:
            self.rate = self.drive = None
            self.target_divergence = 0.0
        self.sources = sources_tuple

    def recenter(self, center: Sequence[float] | np.ndarray | torch.Tensor) -> None:
        """Recenter a source-free, still-air open box in whole cells without periodic wrap.

        Copies overlapping MAC faces in world coordinates, fills newly uncovered cells
        with zero velocity, and reprojects the truncated field to restore incompressibility.
        """
        opt = self.options
        if self.box is None or opt.boundaries is None:
            raise ValueError(
                "MACGrid.recenter requires bounded all-'open' boundaries, got `boundaries=None` (periodic grid)."
            )
        if any(face != "open" for face in opt.boundaries):
            raise ValueError(f"MACGrid.recenter requires all-'open' boundaries, got `boundaries={opt.boundaries}`.")
        if self.sources:
            raise ValueError(
                "MACGrid.recenter requires a source-free grid; clear active sources with `set_sources(())` first."
            )
        if any(opt.wind):
            raise ValueError(f"MACGrid.recenter requires zero background wind, got `wind={opt.wind}`.")
        coords = (
            center.detach().cpu().numpy().astype(float)
            if isinstance(center, torch.Tensor)
            else np.asarray(center, dtype=float)
        )
        if coords.shape != (3,) or not np.isfinite(coords).all():
            raise ValueError(
                f"MACGrid.recenter expected 3 finite world coordinates, got shape={coords.shape}, value={center!r}."
            )
        shift_f = np.rint((coords - opt.origin) / self.dx - np.array(opt.resolution) / 2)
        if np.any(np.abs(shift_f) >= opt.resolution):
            raise ValueError(
                f"Air windows do not overlap for center={tuple(float(v) for v in coords)} "
                f"(cell shift={tuple(float(s) for s in shift_f)}, resolution={opt.resolution})."
            )
        shift = shift_f.astype(int)
        if not shift.any():
            return
        moved = torch.zeros_like(self.velocity)
        for j in range(3):
            src = self.box.component(self.velocity, j)
            dst = self.box.component(moved, j)
            for axis, delta in enumerate(shift, 1):
                length = src.size(axis) - abs(int(delta))
                src = src.narrow(axis, max(int(delta), 0), length)
                dst = dst.narrow(axis, max(-int(delta), 0), length)
            dst.copy_(src)
        self.velocity.copy_(self.box.project(moved))
        if self.maps is not None:
            self.maps.shift(shift)
        self._set_origin(
            (
                opt.origin[0] + int(shift[0]) * self.dx,
                opt.origin[1] + int(shift[1]) * self.dx,
                opt.origin[2] + int(shift[2]) * self.dx,
            )
        )

    def _set_origin(self, origin: Sequence[float] | np.ndarray) -> None:
        new_origin: tuple[float, float, float] = (float(origin[0]), float(origin[1]), float(origin[2]))
        self.options = self.options.model_copy(update={"origin": new_origin})
        self._origin.copy_(torch.tensor(new_origin, device=self._origin.device, dtype=self._origin.dtype))

    def reset(self, idx: Any) -> None:
        if self.maps is not None:
            self.maps.reset(idx)
        if self.box is not None:
            wind = self.box.project(self._wind.unsqueeze(0), self.target_divergence)[0]
        else:
            wind = self._wind
        self.velocity[idx] = wind

    def divergence(self, velocity: torch.Tensor) -> torch.Tensor:
        if self.box is not None:
            return self.box.divergence(velocity)
        ux, uy, uz = velocity.unbind(1)
        return ((ux.roll(-1, 1) - ux) + (uy.roll(-1, 2) - uy) + (uz.roll(-1, 3) - uz)) / self.dx

    def _project_periodic_inplace(self, velocity: torch.Tensor) -> torch.Tensor:
        dims = (-3, -2, -1)
        ux, uy, uz = velocity.unbind(1)
        raw_div = (ux.roll(-1, 1) - ux) + (uy.roll(-1, 2) - uy) + (uz.roll(-1, 3) - uz)
        potential = torch.fft.irfftn(
            torch.fft.rfftn(raw_div, dim=dims) * self._inv_laplacian, s=self.options.resolution, dim=dims
        )
        for i in range(3):
            velocity[:, i].sub_(potential - torch.roll(potential, 1, i + 1))
        return velocity

    def _project_linear_inplace(self, velocity: torch.Tensor) -> torch.Tensor:
        """In-place homogeneous impulse projection on a caller-owned scratch grid."""
        if self.box is not None:
            return self.box._project_linear_inplace(velocity)
        return self._project_periodic_inplace(velocity)

    def project(self, velocity: torch.Tensor) -> torch.Tensor:
        """Linear projection of impulses. Prescribed velocities have zero increment."""
        if self.box is not None:
            return self.box.project(velocity)
        if torch.is_grad_enabled() and velocity.requires_grad:
            dims = (-3, -2, -1)
            ux, uy, uz = velocity.unbind(1)
            raw_div = (ux.roll(-1, 1) - ux) + (uy.roll(-1, 2) - uy) + (uz.roll(-1, 3) - uz)
            potential = torch.fft.irfftn(
                torch.fft.rfftn(raw_div, dim=dims) * self._inv_laplacian, s=self.options.resolution, dim=dims
            )
            gradient = torch.stack([potential - torch.roll(potential, 1, i + 1) for i in range(3)], 1)
            return velocity - gradient
        return self._project_periodic_inplace(velocity.clone())

    def commit(self, velocity: torch.Tensor) -> None:
        self.velocity.copy_(velocity)
        if self.maps is not None and self.maps.pending is not None:
            for dst, src in zip(self.maps.state, self.maps.pending):
                dst.copy_(src)
            self.maps.pending = None

    def _advance(self, dt: float) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Advance velocity and return ``(u, finite, cfl_ok)``.

        When ``max_subcycles == 1``, no host sync is performed and ``(finite, cfl_ok)`` are device
        boolean scalars for the caller to fuse into its end-of-step check. When ``max_subcycles > 1``,
        a single status read per subcycle exits early once all environments finish.
        """
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError(f"Expected positive finite air timestep, got {dt}")
        u = torch.where(self.box.mask, self.velocity, 0) if self.box is not None else self.velocity
        if self.maps is not None:
            self.maps.pending = self.maps.state
        nu = self.options.viscosity
        # Each environment owns its CFL clock. Completed rows must also skip
        # subsequent projections so their roundoff is independent of the batch.
        high_order = self.options.transport == "muscl"
        cfl = 0.45 if high_order or self.particles is not None else 0.85
        remaining = u.new_full((u.shape[0],), dt)
        max_subcycles = self.options.max_subcycles
        for subcycle in range(max_subcycles):
            rate = (u.abs().amax(dim=(-3, -2, -1)).sum(1) + 6 * nu / self.dx) / self.dx
            finite = torch.isfinite(rate).all()
            h = torch.where(finite, torch.minimum(remaining, cfl / rate.clamp_min(1e-12)), 0)
            step = h[:, None, None, None, None]
            projected = self._stage(u, step, nu)
            if high_order:
                projected = self._stage(projected, step, nu, initial=u)
            u = torch.where(step > 0, projected, u)
            remaining = remaining - h
            more = (remaining > 0).any()
            if subcycle + 1 < max_subcycles:
                # One host read per subcycle: 0 = done & finite, 1 = continue, >=2 = nonfinite.
                status = int((more.to(torch.int8) | ((~finite).to(torch.int8) << 1)).item())
                if status & 2:
                    raise FloatingPointError("Nonfinite AERO velocity")
                if status == 0:
                    return u, None, None
        return u, finite, ~more

    def _stage(
        self, u: torch.Tensor, step: torch.Tensor, nu: float, initial: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.particles is not None:
            trial = self.particles.transport(u, step / self.dx, nu / self.dx)
        else:
            delta = self.box.transport(u, nu) if self.box is not None else self._periodic_transport(u, nu)
            trial = u + (step / self.dx) * delta
        if self.rate is not None and self.drive is not None:
            trial = (trial + step * self.drive) / (1 + step * self.rate)
        if initial is not None:
            # Project the combination. Moving a jet can change the prescribed
            # divergence between steps, so the old velocity may violate it.
            trial = 0.5 * (initial + trial)
        return self.box.project(trial, self.target_divergence) if self.box is not None else self.project(trial)

    def advance(self, dt: float) -> torch.Tensor:
        """Momentum transport and explicit diffusion with bounded CFL substeps."""
        u, finite, cfl_ok = self._advance(dt)
        if finite is not None and cfl_ok is not None:
            status = int(((~cfl_ok).to(torch.int8) | ((~finite).to(torch.int8) << 1)).item())
            if status & 2:
                raise FloatingPointError("Nonfinite AERO velocity")
            if status & 1:
                raise RuntimeError(
                    "AERO CFL subcycle budget exceeded. Reduce the scene timestep or increase max_subcycles."
                )
        return u

    def _periodic_transport(self, u: torch.Tensor, nu: float) -> torch.Tensor:
        delta = torch.zeros_like(u)
        for j in range(3):
            # Flux through the high j-face of each component's staggered control volume.
            forward = torch.roll(u, -1, j + 2)
            speed = forward[:, j]
            advector = 0.5 * (speed[:, None] + torch.stack([torch.roll(speed, 1, i + 1) for i in range(3)], 1))
            diff = forward - u
            left, right = u, forward
            if self.options.transport == "muscl":
                slope = 0.5 * limited_slope(torch.roll(diff, 1, j + 2), diff)
                left = u + slope
                right = forward - torch.roll(slope, -1, j + 2)
            flux = advector * torch.where(advector >= 0, left, right) - (nu / self.dx) * diff
            delta += torch.roll(flux, 1, j + 2) - flux
        return delta
