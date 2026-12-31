"""Immersed free-slip boundaries. Interpolation and impulse spreading are exact transposes."""

from collections.abc import Callable
from typing import TYPE_CHECKING, NoReturn

import torch

if TYPE_CHECKING:
    from eden.engine.solvers.aero.air import MACGrid


def _raise_out_of_bounds(grid: "MACGrid", points: torch.Tensor) -> NoReturn:
    lo = tuple(round(a, 9) for a in grid.options.origin)
    hi = tuple(round(a + n * grid.dx, 9) for a, n in zip(grid.options.origin, grid.options.resolution))
    if not torch.isfinite(points).all():
        raise ValueError(
            f"AERO boundary samples contain nonfinite coordinates; all samples must be finite and inside [{lo}, {hi}]."
        )
    flat = points.reshape(-1, points.shape[-1])
    pmin = tuple(round(float(v), 6) for v in flat.amin(dim=0).tolist())
    pmax = tuple(round(float(v), 6) for v in flat.amax(dim=0).tolist())
    raise ValueError(
        f"AERO boundary samples (min={pmin}, max={pmax}) must stay inside the bounded air grid [{lo}, {hi}]."
    )


class Interface:
    def __init__(
        self, grid: "MACGrid", points: torch.Tensor, normals: torch.Tensor, *, check_bounds: bool = True
    ) -> None:
        self.shape = grid.velocity.shape
        local = (points - grid._origin) / grid.dx
        coord = local[:, :, None, :] - grid._offsets
        if grid.options.interface_kernel == "peskin3":
            # Three-point immersed-boundary delta. Both the first moment and
            # the sum of squared weights are independent of the grid phase.
            base = torch.nan_to_num(coord.round(), nan=0.0, posinf=0.0, neginf=0.0)
            offset = coord - base
            root = (1 - 3 * offset.square()).sqrt().unsqueeze(-2)
            distance = (offset.unsqueeze(-2) - grid._corners).abs()
            weights = torch.where(grid._corners == 0, (1 + root) / 3, (5 - 3 * distance - root) / 6).prod(-1)
        else:
            base = torch.nan_to_num(coord.floor(), nan=0.0, posinf=0.0, neginf=0.0)
            frac = (coord - base).unsqueeze(-2)
            weights = torch.where(grid._corners_bool, frac, 1 - frac).prod(-1)
        self.weights = (weights * normals.unsqueeze(-1)).transpose(1, 2)
        self.in_bounds: torch.Tensor | None = None
        if grid.box is None:
            ijk = (base.long().unsqueeze(-2) + grid._corners) % grid._resolution
        else:
            self.in_bounds = ((local >= 0) & (local <= grid._resolution)).all()
            if check_bounds and not self.in_bounds:
                _raise_out_of_bounds(grid, points)
            # Clamp before int64 conversion so deferred out-of-bounds samples cannot overflow or read out of range.
            base = base.clamp(min=-1).minimum(grid._resolution)
            ijk = torch.minimum((base.long().unsqueeze(-2) + grid._corners).clamp_min(0), grid._last[:, None, :])
        _, ny, nz = self.shape[-3:]
        i, j, k = ijk.unbind(-1)
        self.idx = ((i * ny + j) * nz + k).transpose(1, 2).flatten(2)

    def sample(self, u: torch.Tensor) -> torch.Tensor:
        samples = u.flatten(2).gather(2, self.idx).view_as(self.weights)
        return (samples * self.weights).sum((1, 3))

    def spread_into(self, impulse: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        values = (self.weights * impulse[:, None, :, None]).flatten(2)
        return out.zero_().flatten(2).scatter_add_(2, self.idx, values).view(self.shape)

    def spread(self, impulse: torch.Tensor) -> torch.Tensor:
        values = (self.weights * impulse[:, None, :, None]).flatten(2)
        if torch.is_grad_enabled() and values.requires_grad:
            return values.new_zeros(self.shape).flatten(2).scatter_add(2, self.idx, values).view(self.shape)
        return values.new_zeros(self.shape).flatten(2).scatter_add_(2, self.idx, values).view(self.shape)


class ShellMap:
    """Barycentric normal speed B and its work-conjugate impulse B^T."""

    def __init__(self, normals: torch.Tensor, inverse_mass: torch.Tensor, faces: torch.Tensor | None = None) -> None:
        self.normals = normals
        self.inverse_mass = inverse_mass
        self.faces = faces
        self.diagonal = inverse_mass if faces is None else inverse_mass[:, faces].sum(-1) / 9
        self._flat_faces: torch.Tensor | None = faces.T.reshape(-1) if faces is not None else None
        self._vert_buf: torch.Tensor | None = None

    def speed(self, v: torch.Tensor) -> torch.Tensor:
        if self.faces is not None:
            v = v[:, self.faces].mean(2)
        return (v * self.normals).sum(-1)

    def _impulse_into(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        assert self._flat_faces is not None
        traction = x.unsqueeze(-1) * self.normals
        out.zero_()
        out.index_add_(1, self._flat_faces, traction.repeat(1, 3, 1), alpha=1 / 3)
        return out

    def impulse(self, x: torch.Tensor) -> torch.Tensor:
        traction = x.unsqueeze(-1) * self.normals
        if self.faces is None:
            return traction
        assert self._flat_faces is not None
        if torch.is_grad_enabled() and traction.requires_grad:
            base = traction.new_zeros((*self.inverse_mass.shape, 3))
            return base.index_add(1, self._flat_faces, traction.repeat(1, 3, 1), alpha=1 / 3)
        return self._impulse_into(x, traction.new_empty((*self.inverse_mass.shape, 3)))

    def mobility(self, x: torch.Tensor) -> torch.Tensor:
        if self.faces is None:
            return self.inverse_mass * x
        if torch.is_grad_enabled() and (
            x.requires_grad or self.normals.requires_grad or self.inverse_mass.requires_grad
        ):
            return self.speed(self.inverse_mass.unsqueeze(-1) * self.impulse(x))
        out_dtype = torch.promote_types(torch.promote_types(x.dtype, self.normals.dtype), self.inverse_mass.dtype)
        if self._vert_buf is None or self._vert_buf.dtype != out_dtype:
            self._vert_buf = x.new_empty((*self.inverse_mass.shape, 3), dtype=out_dtype)
        buf = self._impulse_into(x, self._vert_buf)
        buf.mul_(self.inverse_mass.unsqueeze(-1))
        return self.speed(buf)


def _exchange(
    grid: "MACGrid",
    air: torch.Tensor,
    points: torch.Tensor,
    velocity: torch.Tensor,
    normals: torch.Tensor,
    inverse_mass: torch.Tensor,
    faces: torch.Tensor | None = None,
    *,
    check_bounds: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    shell = ShellMap(normals, inverse_mass, faces)
    updated, x, sampled, in_bounds = _project_interface(
        grid,
        air,
        points,
        normals,
        shell.speed(velocity),
        shell.diagonal,
        shell.mobility,
        check_bounds=check_bounds,
    )
    impulse = shell.impulse(x)
    projected = velocity + inverse_mass.unsqueeze(-1) * impulse
    return updated, projected, impulse, sampled - shell.speed(projected), in_bounds


def exchange(
    grid: "MACGrid",
    air: torch.Tensor,
    points: torch.Tensor,
    velocity: torch.Tensor,
    normals: torch.Tensor,
    inverse_mass: torch.Tensor,
    faces: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve (B M^-1 B^T + J P J^T / m_air) lambda = J u - B v."""
    updated, projected, impulse, slip, _ = _exchange(
        grid, air, points, velocity, normals, inverse_mass, faces, check_bounds=True
    )
    return updated, projected, impulse, slip


def _project_interface(
    grid: "MACGrid",
    air: torch.Tensor,
    points: torch.Tensor,
    normals: torch.Tensor,
    normal_speed: torch.Tensor,
    mobility_diagonal: torch.Tensor,
    mobility: Callable[[torch.Tensor], torch.Tensor],
    *,
    check_bounds: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    mapping = Interface(grid, points, normals, check_bounds=check_bounds)
    rhs = mapping.sample(air) - normal_speed
    inv_cell_mass = 1.0 / grid.cell_mass
    inv_diagonal = 1.0 / (mobility_diagonal + mapping.weights.square().sum((1, 3)) * inv_cell_mass)
    need_grad = torch.is_grad_enabled() and (
        rhs.requires_grad or inv_diagonal.requires_grad or mapping.weights.requires_grad
    )
    solve_dtype = torch.promote_types(rhs.dtype, inv_diagonal.dtype)
    if need_grad:

        def fluid(y: torch.Tensor) -> torch.Tensor:
            return grid.project(mapping.spread(y * inv_cell_mass))
    else:
        spread_dtype = torch.promote_types(mapping.weights.dtype, solve_dtype)
        spread_buf = air.new_empty(mapping.shape, dtype=spread_dtype)

        def fluid(y: torch.Tensor) -> torch.Tensor:
            nonlocal spread_buf
            req_dtype = torch.promote_types(mapping.weights.dtype, y.dtype)
            if spread_buf.dtype != req_dtype:
                spread_buf = air.new_empty(mapping.shape, dtype=req_dtype)
            # Returns the shared `spread_buf` scratch grid in-place; callers must consume it before the next call.
            return grid._project_linear_inplace(mapping.spread_into(y * inv_cell_mass, spread_buf))

    x = torch.zeros_like(rhs) if need_grad else rhs.new_zeros(rhs.shape, dtype=solve_dtype)
    r = rhs if need_grad else rhs.to(solve_dtype)
    z = r * inv_diagonal
    p = z if need_grad else z.clone()
    rz = (r * z).sum(-1, keepdim=True)
    tiny = torch.finfo(r.dtype).tiny
    # Re-evaluating the true slip from projected velocities adds roundoff.
    tol = grid.options.tolerance * (0.5 if grid.options.coupling == "strong" else 1.0)
    check_interval = grid.options.check_interval
    for iteration in range(grid.options.iterations):
        active = r.abs().amax(1, keepdim=True) > tol
        if check_interval and iteration % check_interval == 0 and not active.any():
            break
        ap = mobility(p) + mapping.sample(fluid(p))
        denom = (p * ap).sum(-1, keepdim=True)
        alpha = torch.where(active, rz / denom.clamp_min(tiny), 0)
        if need_grad:
            x = x + alpha * p
            r = r - alpha * ap
            z = r * inv_diagonal
            new = (r * z).sum(-1, keepdim=True)
            beta = torch.where(active, new / rz.clamp_min(tiny), 0)
            p = z + beta * p
        else:
            if ap.dtype != r.dtype:
                x = x.to(ap.dtype)
                r = r.to(ap.dtype)
                z = z.to(ap.dtype)
                p = p.to(ap.dtype)
                tiny = torch.finfo(r.dtype).tiny
            x.addcmul_(alpha, p)
            r.addcmul_(alpha, ap, value=-1.0)
            torch.mul(r, inv_diagonal, out=z)
            new = (r * z).sum(-1, keepdim=True)
            beta = torch.where(active, new / rz.clamp_min(tiny), 0)
            p.mul_(beta).add_(z)
        rz = new
    updated = air - fluid(x)
    return updated, x, mapping.sample(updated), mapping.in_bounds


def project_interface(
    grid: "MACGrid",
    air: torch.Tensor,
    points: torch.Tensor,
    normals: torch.Tensor,
    normal_speed: torch.Tensor,
    mobility_diagonal: torch.Tensor,
    mobility: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve for normal impulses. Mobility maps impulses into changes of boundary speed."""
    updated, x, sampled, _ = _project_interface(
        grid, air, points, normals, normal_speed, mobility_diagonal, mobility, check_bounds=True
    )
    return updated, x, sampled
