"""Two-way air projection with the Mochi elastic/contact solve.

An independent immersed-boundary implementation inspired by STRING AERO. The uniform
MAC grid imposes free slip on shells and sampled native links. Split mode corrects
velocities after the predictor. Strong mode iterates on the same backward Euler stage.
"""

from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np
import torch
from genesis.engine.solvers.rigid.rigid_solver import RigidSolver

from eden.engine._surface import require_members
from eden.engine.solvers.aero.air import MACGrid
from eden.engine.solvers.aero.coupling import _exchange, _raise_out_of_bounds
from eden.engine.solvers.aero.options import AeroOptions

if TYPE_CHECKING:
    from eden.engine.solvers.aero.rigid import PreparedBodies, RigidBoundaries

require_members(__name__, {RigidSolver: ("refresh_forward_kinematics",)})


def _mix_load(
    history: deque[tuple[torch.Tensor, torch.Tensor]], load: torch.Tensor, delta: torch.Tensor
) -> torch.Tensor:
    """Damped Anderson mixing of interface impulses, independently per environment."""
    trial = load + 0.7 * delta
    if history:
        # Minimize the norm of the affine combination of residuals relative
        # to the current iterate. Regularize nearly dependent histories.
        diffs = torch.stack([(d - delta).flatten(1) for d, _ in history], dim=1)
        gram = diffs @ diffs.mT
        scale = gram.diagonal(dim1=1, dim2=2).amax(1).clamp_min(torch.finfo(load.dtype).eps ** 2)
        gram.diagonal(dim1=1, dim2=2).add_(1e-5 * scale[:, None])
        coeff, _ = torch.linalg.solve_ex(gram, diffs @ delta.flatten(1).unsqueeze(2))
        past = torch.stack([(t - trial).flatten(1) for _, t in history], dim=1)
        mixed = trial - (past.mT @ coeff).view_as(trial)
    else:
        mixed = trial
    history.append((delta, trial))
    return mixed


class AeroSolver:
    def __init__(
        self, options: AeroOptions, shells, batch: int, *, device: torch.device | str | None, dtype: torch.dtype
    ) -> None:
        if not shells:
            raise ValueError("AERO requires at least one Mochi shell.")
        self.rigid: RigidBoundaries | None = None
        self.shells = shells
        self.grid = MACGrid(options, batch, device=device, dtype=dtype)
        triangles = []
        masses = []
        offset = 0
        for shell in shells:
            if shell.attachments:
                raise ValueError("AERO does not support rigid attachments. Use set_vertices_fixed for pins.")
            vertices = shell.init_positions
            faces = shell.elems
            a, b, c = vertices[faces].transpose(1, 0, 2)
            areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
            mass = np.zeros(len(vertices))
            triangle_mass = areas * shell.shell_density
            for corner in faces.T:
                np.add.at(mass, corner, triangle_mass / 3)
            if not np.all(mass > 0):
                raise ValueError("AERO needs nondegenerate shells with positive vertex masses.")
            masses.append(mass)
            triangles.append(faces + offset)
            offset += len(vertices)
        self.faces = torch.as_tensor(np.concatenate(triangles), device=device, dtype=torch.long)
        self.mass = torch.as_tensor(np.concatenate(masses), device=device, dtype=dtype)
        self.impulse = self.mass.new_zeros((batch, offset, 3))
        self.sample_faces: torch.Tensor | None = self.faces if options.shell_sampling == "centroid" else None
        self.slip = self.mass.new_zeros((batch, offset if self.sample_faces is None else len(self.faces)))

        self.strong = options.coupling == "strong"
        self.sweeps = torch.zeros(batch, dtype=torch.int32, device=device)
        self.residual = self.mass.new_zeros(batch)

    def _compute_normals(self, position: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a, b, c = position[:, self.faces].unbind(2)
        area = torch.linalg.cross(b - a, c - a)
        if self.sample_faces is None:
            normals = torch.zeros_like(position)
            for idx in self.faces.T:
                normals.index_add_(1, idx, area)
        else:
            normals = area
        length = normals.norm(dim=-1, keepdim=True)
        normals_ok = (length > 0).all()
        normals = torch.where(length > 0, normals / length.clamp_min(torch.finfo(position.dtype).tiny), 0)
        return normals, normals_ok

    def _normals(self, position: torch.Tensor) -> torch.Tensor:
        normals, normals_ok = self._compute_normals(position)
        if not normals_ok:
            raise ValueError("AERO encountered a collapsed or inconsistently wound shell.")
        return normals

    def _project_unchecked(
        self,
        predicted: torch.Tensor,
        position: torch.Tensor,
        velocity: torch.Tensor,
        normals: torch.Tensor,
        inv_mass: torch.Tensor,
        rigid: tuple[torch.Tensor, torch.Tensor, list[Any], "PreparedBodies | None"] | None,
        *,
        normals_ok: torch.Tensor,
        finite: torch.Tensor | None = None,
        cfl_ok: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        list[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
    ]:
        velocities: list[torch.Tensor] = []
        if self.sample_faces is not None:
            position = position[:, self.sample_faces].mean(2)
        if rigid is None:
            sample_points = position
            air, projected, impulse, slip, in_bounds = _exchange(
                self.grid, predicted, position, velocity, normals, inv_mass, self.sample_faces, check_bounds=False
            )
        else:
            from eden.engine.solvers.aero.rigid import _project_bodies

            points, directions, blocks, prepared = rigid
            sample_points = torch.cat((points, position), dim=1)
            air, velocities, impulse, slip, in_bounds = _project_bodies(
                self.grid,
                predicted,
                sample_points,
                torch.cat((directions, normals), dim=1),
                blocks,
                shell=(velocity, inv_mass),
                faces=self.sample_faces,
                check_bounds=False,
                prepared=prepared,
            )
            projected = velocities.pop()
        max_slip = slip.abs().max()
        ok = normals_ok & torch.isfinite(slip).all() & (max_slip <= self.grid.options.tolerance)
        if finite is not None and cfl_ok is not None:
            ok = ok & finite & cfl_ok
        if in_bounds is not None:
            ok = ok & in_bounds
        return air, projected, impulse, slip, velocities, ok, max_slip, in_bounds, sample_points

    def _raise_projection_error(
        self,
        max_slip: torch.Tensor,
        normals_ok: torch.Tensor,
        in_bounds: torch.Tensor | None,
        sample_points: torch.Tensor,
        *,
        finite: torch.Tensor | None = None,
        cfl_ok: torch.Tensor | None = None,
    ) -> NoReturn:
        if finite is not None and not finite:
            raise FloatingPointError("Nonfinite AERO velocity")
        if cfl_ok is not None and not cfl_ok:
            raise RuntimeError(
                "AERO CFL subcycle budget exceeded. Reduce the scene timestep or increase max_subcycles."
            )
        if in_bounds is not None and not in_bounds:
            _raise_out_of_bounds(self.grid, sample_points)
        if not normals_ok:
            raise ValueError("AERO encountered a collapsed or inconsistently wound shell.")
        raise RuntimeError(
            f"AERO projection residual {max_slip.item():.3g} m/s. Increase iterations or refine the air grid."
        )

    def _commit(
        self, air: torch.Tensor, impulse: torch.Tensor, slip: torch.Tensor, velocities: list[torch.Tensor]
    ) -> None:
        if self.rigid is not None:
            count = self.rigid.impulse.size(1)
            self.rigid.apply(velocities, impulse[:, :count], slip[:, :count])
            # Genesis commits derived arrays after this hook. Rebuild the link
            # velocities now so sensors and the next substep see the correction.
            self.rigid.scene.rigid_solver.refresh_forward_kinematics(None)
            impulse, slip = impulse[:, count:], slip[:, count:]
        self.grid.commit(air)
        self.impulse.copy_(impulse)
        self.slip.copy_(slip)

    @torch.no_grad()
    def step(self, dt: float, position: torch.Tensor, velocity: torch.Tensor, fixed: torch.Tensor) -> torch.Tensor:
        normals, normals_ok = self._compute_normals(position)
        inv_mass = (~fixed).to(velocity.dtype) / self.mass
        predicted, finite, cfl_ok = self.grid._advance(dt)
        rigid = (*self.rigid.gather(), None) if self.rigid is not None else None
        air, projected, impulse, slip, velocities, ok, max_slip, in_bounds, sample_points = self._project_unchecked(
            predicted, position, velocity, normals, inv_mass, rigid, normals_ok=normals_ok, finite=finite, cfl_ok=cfl_ok
        )
        if not ok:
            self._raise_projection_error(max_slip, normals_ok, in_bounds, sample_points, finite=finite, cfl_ok=cfl_ok)
        self._commit(air, impulse, slip, velocities)
        return projected

    @torch.no_grad()
    def solve_strong(
        self,
        dt: float,
        fixed: torch.Tensor,
        solve_shell: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """Partitioned implicit solve with per-environment Aitken or Anderson mixing.

        At trial load L, Mochi returns v(L). Approximate its response to the
        next load J by v(L) + W (J - L). This gives the same interface system
        as split mode with predictor v(L) - W L. At convergence W cancels.
        The Newton solve itself always uses Mochi's consistent mass.
        """
        options = self.grid.options
        predicted, finite, cfl_ok = self.grid._advance(dt)
        rigid = None
        if self.rigid is not None:
            from eden.engine.solvers.aero.rigid import _prepare_bodies

            points, directions, blocks = self.rigid.gather()
            rigid = (points, directions, blocks, _prepare_bodies(blocks))
        free_mask = (~fixed).to(predicted.dtype)
        free_vec = free_mask.unsqueeze(-1)
        mobility = free_mask / self.mass
        weight = mobility.unsqueeze(-1)
        # Keep trial loads zero on pinned vertices so support reaction impulses
        # never enter Aitken relaxation; _commit still records full impulses.
        load = self.impulse * free_vec
        sweeps = torch.zeros_like(self.sweeps)
        omega = torch.full_like(self.residual, 0.7)
        history: deque[tuple[torch.Tensor, torch.Tensor]] = deque(maxlen=options.anderson_depth)
        previous: torch.Tensor | None = None
        n = load.size(1)
        for k in range(options.coupling_iterations):
            active = sweeps == 0
            position, velocity = solve_shell(load, active)
            normals, normals_ok = self._compute_normals(position)
            step_finite = finite if k == 0 else None
            step_cfl_ok = cfl_ok if k == 0 else None
            air, projected, impulse, slip, velocities, proj_ok, max_slip, in_bounds, sample_points = (
                self._project_unchecked(
                    predicted,
                    position,
                    velocity - weight * load,
                    normals,
                    mobility,
                    rigid,
                    normals_ok=normals_ok,
                    finite=step_finite,
                    cfl_ok=step_cfl_ok,
                )
            )
            # Measure slip against the actual finite-difference velocity, not
            # the inner PCG solution. Also bound the full free-vertex mismatch.
            delta = (impulse[:, -n:] - load) * free_vec
            mismatch = projected - velocity
            sample_error = mismatch if self.sample_faces is None else mismatch[:, self.sample_faces].mean(2)
            slip[:, -normals.size(1) :] += (sample_error * normals).sum(-1)
            error = torch.maximum(slip.abs().amax(1), mismatch.norm(dim=-1).amax(1))
            error_finite = torch.isfinite(error).all()
            sweeps = torch.where(active & proj_ok & error_finite & (error <= options.coupling_tolerance), k + 1, sweeps)
            done = sweeps.all()
            if (~proj_ok) | (~error_finite) | done:
                if not proj_ok:
                    self._raise_projection_error(
                        max_slip, normals_ok, in_bounds, sample_points, finite=step_finite, cfl_ok=step_cfl_ok
                    )
                if not error_finite:
                    raise RuntimeError("Nonfinite strong AERO coupling residual.")
                self._commit(air, impulse, slip, velocities)
                self.sweeps.copy_(sweeps)
                self.residual.copy_(error)
                return
            if options.anderson_depth:
                mixed = _mix_load(history, load, delta)
                load = torch.where((sweeps == 0)[:, None, None], mixed, load)
                continue
            if previous is not None:
                change = delta - previous
                denom = change.square().sum((1, 2))
                ratio = -(previous * change).sum((1, 2)) / denom.clamp_min(torch.finfo(load.dtype).tiny)
                omega = (omega * ratio).clamp(0.1, 1.5)
            load = load + (omega * (sweeps == 0))[:, None, None] * delta
            previous = delta
        raise RuntimeError(
            f"Strong AERO did not converge in {options.coupling_iterations} sweeps "
            f"(residual {error.max().item():.3g} m/s). Reduce dt or increase coupling_iterations."
        )
