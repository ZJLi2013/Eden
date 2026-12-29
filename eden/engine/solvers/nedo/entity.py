"""The entities of the NeDO solver: a cloth and a tetrahedral solid, each a range of the solver's particles.

An entity turns its morph and material into the object that the host model takes (a
:class:`~eden.engine.solvers.nedo.model.ClothMesh` or :class:`~eden.engine.solvers.nedo.model.SolidMesh`) as it is
added, so a mesh NeDO cannot simulate fails at ``scene.add_entity``; the solver builds the scene's model from these
objects at ``scene.build``. Particles stand in Genesis' world frame, Z up, which is NeDO's frame as well (the
network's rest frames use Newton's default up axis, z): nothing is converted at the boundary. Every getter and setter
reads and writes float32, of shape ``(n_particles, 3)`` in a scene without parallel environments and
``(n_envs, n_particles, 3)`` otherwise; a setter also takes ``(n_particles, 3)`` for every selected environment.

Fixed particles are Newton's: their ``ACTIVE`` flag is clear, so they keep their position. Moving them along targets
set per step (``set_pin_targets``) is planned after the stepper, on the reserved array ``NedoParticles.pin_target``.
"""

import dataclasses
from typing import TYPE_CHECKING

import genesis as gs
import numpy as np
import torch
import trimesh
from genesis.engine.entities.base_entity import Entity, EntityDescription
from genesis.utils import element as gs_element
from genesis.utils import mesh as gs_mesh

from eden.engine.solvers.nedo import morphs as nedo_morphs
from eden.engine.solvers.nedo.model import ClothMesh, SolidMesh
from eden.engine.solvers.nedo.specs import NedoClothGrid, NedoMesh, NedoSoftGrid

if TYPE_CHECKING:
    from genesis.engine.scene import Scene

    from eden.engine.solvers.nedo.solver import NedoSolver


class NedoEntity(Entity):
    """A body simulated by the NeDO solver: the particles ``particle_start`` to ``particle_end`` of the solver.

    Note
    ----
    This class should *not* be instantiated directly: the solver creates a :class:`NedoClothEntity` or a
    :class:`NedoSolidEntity` from the spec.
    """

    _description_cls = EntityDescription

    def __init__(
        self,
        idx: int,
        scene: "Scene",
        solver: "NedoSolver",
        desc: EntityDescription,
        idx_in_solver: int,
        particle_start: int,
    ):
        super().__init__(idx, scene, solver, desc)
        self._idx_in_solver = idx_in_solver
        self._particle_start = particle_start
        try:
            if isinstance(self._morph, NedoMesh):
                mesh = self._morph.mesh
                expected = ClothMesh if isinstance(self, NedoClothEntity) else SolidMesh
                if not isinstance(mesh, expected):
                    raise TypeError(
                        f"{type(self.material).__name__} requires {expected.__name__}, got {type(mesh).__name__}."
                    )
            else:
                mesh = self._make_mesh()
        except (TypeError, ValueError) as error:
            gs.raise_exception_from(f"NeDO entity '{self.name}' cannot be simulated: {error}", error)
        self._mesh = self._fix_particles(mesh, self._spec.fixed_particles)

    def _get_morph_identifier(self) -> str:
        return f"nedo_{type(self._morph).__name__.lower()}"

    def _make_mesh(self) -> ClothMesh | SolidMesh:
        raise NotImplementedError

    def _load_surface(self) -> tuple[np.ndarray, np.ndarray]:
        """The welded vertices (in the mesh frame, scaled) and triangles of a ``gs.morphs.Mesh``."""
        meshes = gs.Mesh.from_morph_surface(self._morph, self._surface)
        verts, faces, _ = gs_mesh.merge_submeshes([mesh.verts for mesh in meshes], [mesh.faces for mesh in meshes])
        return np.asarray(verts), np.asarray(faces)

    def _fix_particles(self, mesh: ClothMesh | SolidMesh, fixed_particles: tuple[int, ...]) -> ClothMesh | SolidMesh:
        if not fixed_particles:
            return mesh
        count = len(mesh.positions)
        fixed = np.asarray(fixed_particles, dtype=np.int64)
        if fixed.max() >= count:
            gs.raise_exception(
                f"NeDO entity '{self.name}' has {count} particles (0 to {count - 1}); `fixed_particles` names "
                f"{sorted(int(i) for i in fixed[fixed >= count])}. Index the particles of `entity.init_pos`."
            )
        active = mesh.active.copy()
        active[fixed] = False
        return dataclasses.replace(mesh, active=active)

    def _build(self) -> None:
        """Mark the entity built, which the solver does once its arrays exist."""
        self._is_built = True

    # ------------------------------------------------------------------------------------
    # ---------------------------------------- io ----------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def _particles_idx(self) -> torch.Tensor:
        return torch.arange(self.particle_start, self.particle_end, dtype=gs.tc_int, device=gs.device)

    @gs.assert_built
    def get_particles_pos(self, envs_idx=None) -> torch.Tensor:
        """Positions of the particles in m, in the frame of each environment."""
        return self._solver.get_particles_pos(self._particles_idx, envs_idx)

    @gs.assert_built
    def get_particles_vel(self, envs_idx=None) -> torch.Tensor:
        """Velocities of the particles in m/s: the displacement of the last step over its duration, as Newton's."""
        return self._solver.get_particles_vel(self._particles_idx, envs_idx)

    @gs.assert_built
    def get_particles_external_force(self, envs_idx=None) -> torch.Tensor:
        """External forces on the particles in N."""
        return self._solver.get_particles_external_force(self._particles_idx, envs_idx)

    @gs.assert_built
    def set_particles_pos(self, pos, envs_idx=None) -> None:
        """Set the positions of the particles in m. The velocities are left as they are (see
        ``NedoSolver.set_particles_pos``).
        """
        self._solver.set_particles_pos(pos, self._particles_idx, envs_idx)

    @gs.assert_built
    def set_particles_vel(self, vel, envs_idx=None) -> None:
        """Set the velocities of the particles in m/s."""
        self._solver.set_particles_vel(vel, self._particles_idx, envs_idx)

    @gs.assert_built
    def set_particles_external_force(self, force, envs_idx=None) -> None:
        """Set the external forces on the particles in N, held until they are set again."""
        self._solver.set_particles_external_force(force, self._particles_idx, envs_idx)

    def _solver_particles_idx(self, particle_idx, *, check_device: bool = False) -> "torch.Tensor | np.ndarray":
        """Indices among the solver's particles of some of this entity's, all of them if None.

        Indices on the host are checked and stay there: Genesis' setters index with them reading nothing back from the
        device. A torch tensor on the device is offset there, unchecked unless ``check_device`` is True, so that this
        reads nothing back either (Genesis' setters still read back a device index of one element).
        """
        if particle_idx is None:
            return self._particles_idx
        if isinstance(particle_idx, torch.Tensor) and particle_idx.device.type != "cpu":
            if particle_idx.dtype == torch.bool:
                gs.raise_exception(f"`particle_idx` takes integer indices, got boolean tensor {particle_idx!r}.")
            if not check_device:
                return particle_idx.to(gs.tc_int) + self.particle_start
        idx = np.asarray(particle_idx.cpu() if isinstance(particle_idx, torch.Tensor) else particle_idx)
        if not np.issubdtype(idx.dtype, np.integer):
            gs.raise_exception(f"`particle_idx` takes integer indices, got {particle_idx!r}.")
        if idx.size and (idx.min() < 0 or idx.max() >= self.n_particles):
            gs.raise_exception(
                f"`particle_idx` {idx.flatten().tolist()[:10]} is out of the {self.n_particles} particles of NeDO "
                f"entity '{self.name}' [0, {self.n_particles}): it indexes the entity's own particles."
            )
        return idx.astype(np.int64, copy=False) + self.particle_start

    @gs.assert_built
    def get_pin_targets(self, particle_idx=None, envs_idx=None) -> torch.Tensor:
        """Pin targets of some particles of this entity in m (see :meth:`set_pin_targets`)."""
        return self._solver.get_pin_targets(self._solver_particles_idx(particle_idx), envs_idx)

    @gs.assert_built
    def set_pin_targets(self, positions, particle_idx=None, envs_idx=None) -> None:
        """Move pinned particles: each is on its target at the end of the next ``scene.step``, having moved there in
        a straight line at constant speed, and stays on it until the target is set again
        (``NedoSolver.set_pin_targets``).

        Parameters
        ----------
        positions : array_like, shape ([M,] [N,] 3)
            The targets in m, in the frame of each environment.
        particle_idx : None | int | array_like, shape ([M,] N), optional
            Indices among this entity's particles, all of them if None. Defaults to None.
        envs_idx : None | int | array_like, shape (M,), optional
            The environments, all of them if None. Defaults to None.
        """
        self._solver.set_pin_targets(positions, self._solver_particles_idx(particle_idx), envs_idx)

    @gs.assert_built
    def set_particles_pinned(self, pinned: bool, particle_idx=None) -> None:
        """Pin some particles of this entity, or free them, in every environment (``NedoSolver.set_particles_pinned``).

        Parameters
        ----------
        pinned : bool
            True to pin, False to free.
        particle_idx : None | int | array_like, shape (N,), optional
            Indices among this entity's particles, all of them if None. Defaults to None.
        """
        self._solver.set_particles_pinned(pinned, self._solver_particles_idx(particle_idx, check_device=True))

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def mesh(self) -> ClothMesh | SolidMesh:
        """The object of this entity that the solver hands to ``eden.engine.solvers.nedo.model.build_model``."""
        return self._mesh

    @property
    def init_pos(self) -> np.ndarray:
        """(n_particles, 3) initial positions in m, where a reset puts the particles back."""
        if isinstance(self._morph, NedoMesh) and self._morph.initial_positions is not None:
            return np.asarray(self._morph.initial_positions, dtype=np.float32)
        return self._mesh.positions

    @property
    def init_vel(self) -> np.ndarray:
        """(n_particles, 3) initial velocities in m/s."""
        return self._mesh.velocity

    @property
    def fixed_particles(self) -> np.ndarray:
        """Indices of the pinned particles of this entity (``ACTIVE`` flag clear), ascending: those of its morph
        before the build, then as ``set_particles_pinned`` leaves them.
        """
        if not self._is_built:
            return np.flatnonzero(~self._mesh.active)
        pinned = self._solver.get_particles_pinned(self._particles_idx)
        return np.flatnonzero(pinned.cpu().numpy())

    @property
    def surface_faces(self) -> np.ndarray:
        """(n_faces, 3) triangles drawn for this entity, indices into its particles."""
        return self._mesh.faces if isinstance(self._mesh, ClothMesh) else self._mesh.surface

    @property
    def n_particles(self) -> int:
        return len(self._mesh.positions)

    @property
    def idx_in_solver(self) -> int:
        return self._idx_in_solver

    @property
    def particle_start(self) -> int:
        """First particle of the entity among the solver's."""
        return self._particle_start

    @property
    def particle_end(self) -> int:
        return self._particle_start + self.n_particles


class NedoClothEntity(NedoEntity):
    """A cloth simulated by the NeDO solver (see ``NedoClothSpec``)."""

    def _make_mesh(self) -> ClothMesh:
        morph, material = self._morph, self.material
        common = {
            "tri_ke": material.tri_ke,
            "tri_ka": material.tri_ka,
            "tri_kd": material.tri_kd,
            "edge_ke": material.edge_ke,
            "edge_kd": material.edge_kd,
            "particle_radius": material.particle_radius,
            "quat": morph.quat,
            "pos": morph.pos,
            "label": self.name,
        }
        if isinstance(morph, NedoClothGrid):
            return nedo_morphs.cloth_grid(
                dim_x=morph.dim_x,
                dim_y=morph.dim_y,
                cell_x=morph.cell_x,
                cell_y=morph.cell_y,
                mass=material.density * morph.cell_x * morph.cell_y,
                vel=morph.vel,
                reverse_winding=morph.reverse_winding,
                fix_left=morph.fix_left,
                fix_right=morph.fix_right,
                fix_top=morph.fix_top,
                fix_bottom=morph.fix_bottom,
                **common,
            )
        verts, faces = self._load_surface()
        return nedo_morphs.cloth_mesh(vertices=verts, faces=faces, density=material.density, **common)


class NedoSolidEntity(NedoEntity):
    """A tetrahedral solid simulated by the NeDO solver (see ``NedoSolidSpec``)."""

    def _make_mesh(self) -> SolidMesh:
        morph, material = self._morph, self.material
        common = {
            "density": material.density,
            "k_mu": material.k_mu,
            "k_lambda": material.k_lambda,
            "k_damp": material.k_damp,
            "particle_radius": material.particle_radius,
            "quat": morph.quat,
            "pos": morph.pos,
            "vel": morph.vel if isinstance(morph, NedoSoftGrid) else (0.0, 0.0, 0.0),
            "label": self.name,
        }
        if isinstance(morph, NedoSoftGrid):
            return nedo_morphs.soft_grid(
                dim_x=morph.dim_x,
                dim_y=morph.dim_y,
                dim_z=morph.dim_z,
                cell_x=morph.cell_x,
                cell_y=morph.cell_y,
                cell_z=morph.cell_z,
                fix_left=morph.fix_left,
                fix_right=morph.fix_right,
                fix_top=morph.fix_top,
                fix_bottom=morph.fix_bottom,
                **common,
            )
        verts, faces = self._load_surface()
        surface = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        tet_verts, tets = gs_element.mesh_to_elements(surface, tet_cfg=gs_mesh.generate_tetgen_config_from_morph(morph))
        tet_verts, tets = np.asarray(tet_verts, dtype=np.float64), np.asarray(tets, dtype=np.int64)
        # Newton's tets have positive volume, (x1 - x0) . ((x2 - x0) x (x3 - x0)) > 0: swap two vertices of the others
        x0, x1, x2, x3 = (tet_verts[tets[:, k]] for k in range(4))
        negative = np.einsum("ij,ij->i", x1 - x0, np.cross(x2 - x0, x3 - x0)) < 0.0
        tets[negative] = tets[negative][:, [0, 2, 1, 3]]
        return nedo_morphs.soft_mesh(vertices=tet_verts, tets=tets, **common)
