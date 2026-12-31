"""One incompressible projection across native Genesis rigid bodies and articulated links."""

import numpy as np
import torch
from genesis.engine.scene import Scene
from genesis.engine.sensors.sensor_manager import SensorManager
from genesis.engine.simulator import Simulator
from genesis.utils.geom import quat_to_R

from eden.engine._surface import require_members
from eden.engine.solvers.aero.air import MACGrid
from eden.engine.solvers.aero.coupling import ShellMap, _project_interface, _raise_out_of_bounds
from eden.engine.solvers.aero.options import AeroOptions

# Instance attributes (`Simulator._sensor_manager`, `RigidSolver._options`) are not class members.
require_members(
    __name__,
    {
        Scene: ("is_built", "sim", "step"),
        SensorManager: ("step",),
        Simulator: ("requires_grad", "sanitize_envs_idx"),
    },
)


def validate_rigid_solver_for_aero(scene, *, allow_hibernation: bool) -> None:
    """Reject native RigidSolver options that leave link poses stale or suppress wake-ups."""
    rigid_options = scene.rigid_solver._options
    if rigid_options.enable_mujoco_compatibility:
        raise ValueError(
            "AERO requires RigidOptions(enable_mujoco_compatibility=False): MuJoCo compatibility skips "
            "post-integration forward kinematics, leaving link poses and Jacobians a substep behind."
        )
    if not allow_hibernation and rigid_options.use_hibernation:
        raise ValueError(
            "Mixed AERO requires RigidOptions(use_hibernation=False): air impulses run inside Genesis's "
            "untracked substep hook and cannot wake hibernated rigid bodies."
        )


def validate_rigid_surfaces(scene, surfaces):
    """Validate and normalize (link, points, normals) bindings against a scene's native rigid solver."""
    validated = []
    seen = set()
    for link, points, normals in surfaces:
        if link.solver is not scene.rigid_solver or not link.entity.n_dofs:
            raise ValueError("Choose a moving link from this scene's native Genesis rigid solver.")
        if link.idx in seen:
            raise ValueError(f"Link {link.idx} appears twice. Combine its samples in one surface.")
        seen.add(link.idx)
        p = (
            points.detach().to(device="cpu", dtype=torch.float64).numpy()
            if isinstance(points, torch.Tensor)
            else np.asarray(points, dtype=np.float64)
        )
        n = (
            normals.detach().to(device="cpu", dtype=torch.float64).numpy()
            if isinstance(normals, torch.Tensor)
            else np.asarray(normals, dtype=np.float64)
        )
        if p.ndim != 2 or p.shape[1] != 3 or not len(p) or n.shape != p.shape:
            raise ValueError("Provide matching nonempty (N, 3) points and normals.")
        length = np.linalg.norm(n, axis=-1, keepdims=True)
        if not (np.isfinite(p).all() and np.isfinite(length).all() and (length > 0).all()):
            raise ValueError("Provide finite sample points and nonzero finite normals.")
        validated.append((link, p, n / length))
    if not validated:
        raise ValueError("Register at least one rigid link with sample points and normals.")
    return tuple(validated)


PreparedBodies = tuple[
    tuple[torch.Tensor, ...],
    list[int],
    list[torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    tuple[torch.Tensor, ...],
]


def _prepare_bodies(blocks) -> PreparedBodies:
    jacobians, masses, velocities = zip(*blocks)
    counts = [b.size(1) for b in jacobians]
    responses = [torch.linalg.solve(m, b.mT) for m, b in zip(masses, jacobians)]
    diagonal = torch.cat([(b * r.mT).sum(-1) for b, r in zip(jacobians, responses)], dim=1)
    normal_speed = torch.cat([(b @ v.unsqueeze(-1)).squeeze(-1) for b, v in zip(jacobians, velocities)], dim=1)
    return jacobians, counts, responses, diagonal, normal_speed, velocities


def _project_bodies(
    grid,
    air,
    points,
    normals,
    blocks,
    *,
    shell=None,
    faces=None,
    check_bounds: bool = False,
    prepared: PreparedBodies | None = None,
):
    if prepared is None:
        prepared = _prepare_bodies(blocks)
    jacobians, counts, responses, diagonal, normal_speed, velocities = prepared

    def speed(vs):
        return torch.cat([(b @ v.unsqueeze(-1)).squeeze(-1) for b, v in zip(jacobians, vs)], dim=1)

    def delta(x):
        return [(r @ p.unsqueeze(-1)).squeeze(-1) for r, p in zip(responses, x.split(counts, dim=1))]

    rigid_count = sum(counts)
    boundary: ShellMap | None = None
    if shell is not None:
        # Append the shell without constructing a dense vertex-by-vertex matrix.
        shell_velocity, inverse_mass = shell
        boundary = ShellMap(normals[:, rigid_count:], inverse_mass, faces)
        shell_speed = boundary.speed(shell_velocity)
        normal_speed = torch.cat((normal_speed, shell_speed), dim=1)
        diagonal = torch.cat((diagonal, boundary.diagonal), dim=1)

    def mobility(p):
        rigid = speed(delta(p[:, :rigid_count]))
        if boundary is None:
            return rigid
        return torch.cat((rigid, boundary.mobility(p[:, rigid_count:])), dim=1)

    updated, x, sampled, in_bounds = _project_interface(
        grid, air, points, normals, normal_speed, diagonal, mobility, check_bounds=check_bounds
    )
    projected = [v + change for v, change in zip(velocities, delta(x[:, :rigid_count]))]
    corrected = speed(projected)
    impulse = normals * x.unsqueeze(-1)
    if shell is not None and boundary is not None:
        nodal = boundary.impulse(x[:, rigid_count:])
        impulse = torch.cat((impulse[:, :rigid_count], nodal), dim=1)
        vertices = shell_velocity + inverse_mass.unsqueeze(-1) * nodal
        projected.append(vertices)
        corrected = torch.cat((corrected, boundary.speed(vertices)), dim=1)
    return updated, projected, impulse, sampled - corrected, in_bounds


def project_bodies(grid, air, points, normals, blocks, *, shell=None, faces=None):
    """Each (B, M, v) block covers one entity, including all its registered links.

    Form M^-1 B^T once per tree. The rigid mobility is block diagonal across
    entities, but pressure and interpolation couple every sample on the grid.
    When present, the shell occupies the final sample range and the last
    entry of the projected velocities, after the rigid generalized velocities.
    """
    updated, projected, impulse, slip, _ = _project_bodies(
        grid, air, points, normals, blocks, shell=shell, faces=faces, check_bounds=True
    )
    return updated, projected, impulse, slip


def rigid_exchange(grid, air, points, normals, jacobian, mass, velocity):
    """Single-entity version of the shared projection."""
    air, projected, impulse, slip = project_bodies(grid, air, points, normals, [(jacobian, mass, velocity)])
    return air, projected[0], impulse, slip


class RigidBoundaries:
    """Bind (link, points, normals) triples to one air grid per environment.

    Points and normals are in the internal link frame (relative=False). Group
    order follows first occurrence of each entity, then link registration order.
    Use sample_slices[link.idx] to index the impulse and slip arrays.
    """

    def __init__(self, scene, surfaces, grid: MACGrid):
        self.scene = scene
        self.grid = grid
        v = grid.velocity
        self.batch = v.shape[0]
        grouped = {}
        for link, points, normals in validate_rigid_surfaces(scene, surfaces):
            grouped.setdefault(link.entity, []).append((link, points, normals))
        self.sample_slices = {}
        self.groups = {}
        start = 0
        for entity, surfaces_for_entity in grouped.items():
            self.groups[entity] = []
            for link, points, normals in surfaces_for_entity:
                p = torch.as_tensor(points, dtype=v.dtype, device=v.device)
                n = torch.as_tensor(normals, dtype=v.dtype, device=v.device)
                self.groups[entity].append((link, p, n))
                self.sample_slices[link.idx] = slice(start, start + len(p))
                start += len(p)
        self.impulse = v.new_zeros((self.batch, start, 3))
        self.slip = v.new_zeros((self.batch, start))

    def _boundary(self, link, points, normals):
        rotation = quat_to_R(link.get_quat(relative=False).reshape(self.batch, 4))
        offset = points @ rotation.mT
        normals = normals @ rotation.mT
        points = link.get_pos(relative=False).reshape(self.batch, 1, 3) + offset
        spatial = link.entity.get_jacobian(link).reshape(self.batch, 6, -1)
        jacobian = torch.cat((normals, torch.linalg.cross(offset, normals)), dim=-1) @ spatial
        return points, normals, jacobian

    def gather(self):
        """Read the predicted native state once per entity."""
        points, normals, blocks = [], [], []
        for entity, surfaces in self.groups.items():
            jacobians = []
            for surface in surfaces:
                p, n, b = self._boundary(*surface)
                points.append(p)
                normals.append(n)
                jacobians.append(b)
            mass = entity.get_mass_mat().reshape(self.batch, entity.n_dofs, entity.n_dofs)
            v = entity.get_dofs_velocity().reshape(self.batch, -1)
            blocks.append((torch.cat(jacobians, dim=1), mass, v))
        return torch.cat(points, dim=1), torch.cat(normals, dim=1), blocks

    def apply(self, projected, impulse, slip):
        for entity, velocity in zip(self.groups, projected):
            entity.set_dofs_velocity((velocity if self.scene.n_envs else velocity[0]).contiguous())
        self.impulse.copy_(impulse)
        self.slip.copy_(slip)


class SharedRigidAero(RigidBoundaries):
    """Own one grid and step a native rigid scene. For mixed scenes use Mochi's bind_rigid_air."""

    def __init__(self, scene, surfaces, options: AeroOptions):
        if not scene.is_built:
            raise ValueError("Build the scene (`scene.build(...)`) before constructing SharedRigidAero.")
        if getattr(getattr(scene, "mochi_solver", None), "aero", None) is not None:
            raise ValueError("Mochi already owns the air grid. Use scene.mochi_solver.bind_rigid_air before build.")
        if scene.sim.requires_grad:
            raise ValueError("SharedRigidAero does not support differentiable scenes (`requires_grad=True`).")
        if scene.substeps != 1:
            raise ValueError("RigidAero needs SimOptions(substeps=1). Use a smaller dt for finer coupling.")
        validate_rigid_solver_for_aero(scene, allow_hibernation=True)
        import genesis as gs

        grid = MACGrid(options, max(1, scene.n_envs), device=gs.device, dtype=gs.tc_float)
        super().__init__(scene, surfaces, grid)

    def reset(self, envs_idx=None):
        idx = slice(None) if envs_idx is None else self.scene.sim.sanitize_envs_idx(envs_idx)
        self.grid.reset(idx)
        self.impulse[idx] = 0
        self.slip[idx] = 0

    @torch.no_grad()
    def step(self):
        """Apply the correction after dynamics, before Genesis samples its sensors."""
        # Genesis 1.6 exposes no public post-physics hook for a built rigid
        # scene. Scope the adapter to this manager and this step. A vetoed
        # scene step never samples sensors, so it also leaves the air alone.
        manager = self.scene.sim._sensor_manager
        sample = manager.step
        overridden = "step" in vars(manager)

        def project_then_sample():
            self._project_air()
            sample()

        manager.step = project_then_sample
        try:
            self.scene.step()
        finally:
            if overridden:
                manager.step = sample
            else:
                del manager.step

    def _project_air(self):
        points, normals, blocks = self.gather()
        predicted, finite, cfl_ok = self.grid._advance(self.scene.dt)
        air, projected, impulse, slip, in_bounds = _project_bodies(
            self.grid, predicted, points, normals, blocks, check_bounds=False
        )
        max_slip = slip.abs().max()
        ok = torch.isfinite(slip).all() & (max_slip <= self.grid.options.tolerance)
        if finite is not None and cfl_ok is not None:
            ok = ok & finite & cfl_ok
        if in_bounds is not None:
            ok = ok & in_bounds
        if not ok:
            if finite is not None and not finite:
                raise FloatingPointError("Nonfinite AERO velocity")
            if cfl_ok is not None and not cfl_ok:
                raise RuntimeError(
                    "AERO CFL subcycle budget exceeded. Reduce the scene timestep or increase max_subcycles."
                )
            if in_bounds is not None and not in_bounds:
                _raise_out_of_bounds(self.grid, points)
            raise RuntimeError(
                f"Rigid AERO slip reached {max_slip.item():.3g} m/s. "
                "Increase iterations or space samples farther apart."
            )
        self.apply(projected, impulse, slip)
        self.grid.commit(air)


class RigidAero(SharedRigidAero):
    """Single-link convenience wrapper around SharedRigidAero."""

    def __init__(self, scene, link, points, normals, options: AeroOptions):
        super().__init__(scene, [(link, points, normals)], options)
        self.entity = link.entity
        self.link, self.points, self.normals = self.groups[self.entity][0]

    def boundary(self):
        """Return world positions, normals and the scalar normal velocity Jacobian."""
        return self._boundary(self.link, self.points, self.normals)
