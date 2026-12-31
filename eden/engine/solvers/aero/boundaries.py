"""Staggered finite box. Each component has one extra face on its own axis."""

import torch

from eden.engine.solvers.aero._kernels import can_use_quadrants, qd_open_transport
from eden.engine.solvers.aero.options import AeroOptions, Face


def limited_slope(backward: torch.Tensor, forward: torch.Tensor) -> torch.Tensor:
    """Monotonized central slope. Opposing differences give zero at extrema."""
    centered = (backward + forward) * 0.5
    bound = 2 * torch.minimum(backward.abs(), forward.abs())
    return torch.where(backward * forward > 0, torch.clamp(centered, -bound, bound), 0.0)


class OpenBox:
    def __init__(self, options: AeroOptions, like: torch.Tensor) -> None:
        if options.boundaries is None:
            raise ValueError("OpenBox requires bounded `AeroOptions.boundaries` (got None).")
        self.muscl = options.transport == "muscl"
        self.faces: tuple[Face, Face, Face, Face, Face, Face] = options.boundaries
        self.inlet = options.inlet_velocity
        self.wind = options.wind
        self.size = options.resolution
        self.dx = options.spacing
        self.mask = torch.zeros_like(like[:1], dtype=torch.bool)
        self.free = torch.zeros_like(like[:1], dtype=torch.bool)
        self.fixed = torch.zeros_like(like[:1])
        self.basis: list[torch.Tensor] = []
        spectrum: torch.Tensor | None = None
        for axis, n in enumerate(self.size):
            # Factor D D^T in each dimension once. A fixed boundary removes
            # one column of D, an open face sees zero exterior pressure.
            off = torch.ones(n - 1, dtype=torch.float64).diag(1)
            a = 2 * torch.eye(n, dtype=torch.float64) - off - off.T
            self.component(self.mask, axis).fill_(True)
            free = self.component(self.free, axis)
            free.fill_(True)
            for side, edge in enumerate((0, -1)):
                kind = self.faces[2 * axis + side]
                if kind != "open":
                    a[edge, edge] -= 1
                    free.select(axis + 1, edge).zero_()
                    if kind == "inlet":
                        self.component(self.fixed, axis).select(axis + 1, edge).fill_(self.inlet[axis])
            values, vectors = torch.linalg.eigh(a)
            self.basis.append(vectors.to(like))
            shape = [1, 1, 1]
            shape[axis] = n
            term = values.reshape(shape)
            spectrum = term if spectrum is None else spectrum + term
        assert spectrum is not None
        self.basis_t: list[torch.Tensor] = [q.T.contiguous() for q in self.basis]
        self.inv_spectrum = torch.div(1.0, spectrum).to(like)
        self._fixed_mask = ~self.free
        self.open_lo = tuple(self.faces[2 * i] == "open" for i in range(3))
        self.open_hi = tuple(self.faces[2 * i + 1] == "open" for i in range(3))

    def component(self, u: torch.Tensor, axis: int) -> torch.Tensor:
        nx, ny, nz = self.size
        return u[:, axis, : nx + (axis == 0), : ny + (axis == 1), : nz + (axis == 2)]

    def _raw_divergence(self, u: torch.Tensor) -> torch.Tensor:
        dx_u = self.component(u, 0).diff(dim=1)
        dy_u = self.component(u, 1).diff(dim=2)
        dz_u = self.component(u, 2).diff(dim=3)
        return dx_u + dy_u + dz_u

    def divergence(self, u: torch.Tensor) -> torch.Tensor:
        return self._raw_divergence(u) / self.dx

    def _solve_pressure(self, result: torch.Tensor, target: torch.Tensor | float | None) -> torch.Tensor:
        p = self._raw_divergence(result)
        if target is not None and not (isinstance(target, (int, float)) and target == 0):
            p = p - target * self.dx
        b, nx, ny, nz = p.shape
        q0, q1, q2 = self.basis
        q0_t, q1_t, q2_t = self.basis_t
        inv_spectrum = self.inv_spectrum
        if q0.dtype != p.dtype:
            q0, q1, q2 = q0.to(p.dtype), q1.to(p.dtype), q2.to(p.dtype)
            q0_t, q1_t, q2_t = q0_t.to(p.dtype), q1_t.to(p.dtype), q2_t.to(p.dtype)
            inv_spectrum = inv_spectrum.to(p.dtype)
        # Zero-transpose contiguous batched GEMMs across all three axes;
        # the factors of dx in divergence and gradient cancel dx**2 in inverse.
        p = p @ q2
        p = q1_t @ p
        p = (q0_t @ p.reshape(b, nx, -1)).view(b, nx, ny, nz)
        p = p * inv_spectrum if (torch.is_grad_enabled() and p.requires_grad) else p.mul_(inv_spectrum)
        p = (q0 @ p.reshape(b, nx, -1)).view(b, nx, ny, nz)
        p = q1 @ p
        return p @ q2_t

    def _apply_pressure_inplace(self, result: torch.Tensor, target: torch.Tensor | float | None) -> torch.Tensor:
        p = self._solve_pressure(result, target)
        # Add discrete pressure gradient directly on free faces (no prepend/append copies).
        c0 = self.component(result, 0)
        c0[:, 1:-1].add_(p[:, 1:] - p[:, :-1])
        if self.open_lo[0]:
            c0[:, 0].add_(p[:, 0])
        if self.open_hi[0]:
            c0[:, -1].sub_(p[:, -1])
        c1 = self.component(result, 1)
        c1[:, :, 1:-1].add_(p[:, :, 1:] - p[:, :, :-1])
        if self.open_lo[1]:
            c1[:, :, 0].add_(p[:, :, 0])
        if self.open_hi[1]:
            c1[:, :, -1].sub_(p[:, :, -1])
        c2 = self.component(result, 2)
        c2[:, :, :, 1:-1].add_(p[:, :, :, 1:] - p[:, :, :, :-1])
        if self.open_lo[2]:
            c2[:, :, :, 0].add_(p[:, :, :, 0])
        if self.open_hi[2]:
            c2[:, :, :, -1].sub_(p[:, :, :, -1])
        return result

    def _project_linear_inplace(self, u: torch.Tensor) -> torch.Tensor:
        """In-place homogeneous impulse projection on a caller-owned scratch grid."""
        u.masked_fill_(self._fixed_mask, 0)
        return self._apply_pressure_inplace(u, None)

    def project(self, u: torch.Tensor, target: torch.Tensor | float | None = None) -> torch.Tensor:
        # target=None is the linear, homogeneous impulse operator used by PCG.
        result = torch.where(self.free, u, 0)
        if target is not None:
            result = result + self.fixed
        if torch.is_grad_enabled() and result.requires_grad:
            p = self._solve_pressure(result, target)
            grad = torch.zeros_like(result)
            for i in range(3):
                edge = torch.zeros_like(p.narrow(i + 1, 0, 1))
                g = torch.diff(p, dim=i + 1, prepend=edge, append=edge) * self.component(self.free, i)
                self.component(grad, i).copy_(g)
            return result + grad
        return self._apply_pressure_inplace(result, target)

    def transport(self, u: torch.Tensor, nu: float) -> torch.Tensor:
        """Conservative momentum fluxes. Extend outflow with zero gradient, prescribe inflow."""
        if can_use_quadrants(u):
            return qd_open_transport(u, self.size, self.faces, self.inlet, self.wind, nu / self.dx, muscl=self.muscl)
        return self._transport_torch(u, nu)

    def _transport_torch(self, u: torch.Tensor, nu: float) -> torch.Tensor:
        delta = torch.zeros_like(u)
        for i in range(3):
            v = self.component(u, i)
            change = self.component(delta, i)
            for j in range(3):
                # Interpolate the j face speed to the two sides of each i face.
                speed = self.component(u, j)
                padded = torch.cat((speed.narrow(i + 1, 0, 1), speed, speed.narrow(i + 1, -1, 1)), i + 1)
                adv = (
                    padded.narrow(i + 1, 0, padded.size(i + 1) - 1) + padded.narrow(i + 1, 1, padded.size(i + 1) - 1)
                ) * 0.5
                edges = []
                for side, k in enumerate((0, -1)):
                    ghost = v.narrow(j + 1, k, 1)
                    if self.faces[2 * j + side] == "inlet":
                        ghost = torch.full_like(ghost, self.inlet[i])
                    edges.append(ghost)
                left = torch.cat((edges[0], v), j + 1)
                right = torch.cat((v, edges[1]), j + 1)
                diff = right - left
                if self.muscl:
                    # No stencil wraps through a physical boundary. Keep the two
                    # exterior fluxes first order, including prescribed inlets.
                    dim = j + 1
                    slope = limited_slope(diff.narrow(dim, 0, v.size(dim)), diff.narrow(dim, 1, v.size(dim))) * 0.5
                    edge = torch.zeros_like(edges[0])
                    slope = torch.cat((edge, slope.narrow(dim, 1, v.size(dim) - 2), edge), dim)
                    # An open face may reverse. Extrapolating the outgoing
                    # wake back into the domain then injects kinetic energy.
                    # Use ambient wind momentum on incoming characteristics
                    # only. Diffusion still sees the zero-gradient ghost above.
                    ambient = torch.full_like(edges[0], self.wind[i])
                    lo = ambient if self.faces[2 * j] == "open" else edges[0]
                    hi = ambient if self.faces[2 * j + 1] == "open" else edges[1]
                    left = torch.cat((lo, v + slope), dim)
                    right = torch.cat((v - slope, hi), dim)
                flux = adv * torch.where(adv >= 0, left, right) - (nu / self.dx) * diff
                change -= flux.diff(dim=j + 1)
        return delta
