"""The NeDO solver moves cloth, solids and NeDO rigid bodies in a Genesis scene.

This port of ``SolverNeDO`` (newton-neural pull request 8, head ``64911417``, Apache-2.0) couples particles and
NeDO bodies in both directions. Genesis' RigidSolver supplies additional colliders that receive no reaction.

One Genesis substep, in the order the simulator runs it (the hosting puts this solver ahead of the RigidSolver, see
:mod:`eden.engine.solvers.nedo.hosting`):

1. ``substep_pre_coupling``: the pose of every collider as the substep starts is copied to
   ``nedo_state.colliders.pos_start`` / ``quat_start``. A pose set between two steps is in place by then, the read of
   the geom poses refreshing them first;
2. the RigidSolver's substep, then the coupler;
3. ``substep_post_coupling``: the pose of every collider as the substep ends is copied to ``pos_end`` / ``quat_end``,
   then for each of the ``NedoOptions.subcycles`` NeDO steps ``k`` the poses at its start and end are written to
   ``pos_prev`` / ``quat_prev`` and ``pos`` / ``quat`` (Newton's ``body_q_prev`` and ``body_q``, interpolated linearly
   with several steps per substep), and the stepper advances the particles and NeDO bodies by one NeDO step;
4. the simulator commits the solver's change log, which redraws the bodies.

For ``NedoRigidSpec`` entities, :func:`~eden.engine.solvers.nedo.rigid.model.build_rigid_model` creates one body
per link not welded to the world. The solver stores the model in ``nedo_rigid_info`` and ``nedo_bodies`` with loop
bounds in :attr:`NedoSolver.rigid_sizes`. In such scenes the RigidSolver may hold only fixed entities.

The stepper is a :class:`NedoStepper`. Unless :meth:`NedoSolver.set_stepper` sets another before the build, it is the
NeDO step, :class:`~eden.engine.solvers.nedo.stepper.NedoLearnedStepper`, which needs ``NedoOptions.checkpoint``.

State. Everything a step reads before writing it lives in the arrays :attr:`NedoSolver.data` yields, each with its
``DataKind``: the simulator saves and restores the STATE arrays with ``scene.get_state()`` / ``scene.reset(state,
envs_idx)``, a full checkpoint holds the INFO and CONSTANT ones too, and ``scene.destroy()`` frees them all. A stepper
holding arrays of its own registers them (:meth:`NedoSolver.register_struct`), so the same holds for them: a reset of an
environment restores its particles and its optimizer history together.

Pins. A kinematic particle (``ACTIVE`` clear, or mass 0) does not stay put: it moves to its target,
``nedo_state.particles.pin_target``, at the end of each ``scene.step``, linearly over the NeDO steps of the scene step,
so its velocity is the target's displacement over the scene step. A stepper moves it with
:func:`func_nedo_pinned_position` and :attr:`NedoSolver.pin_steps_left`. The target starts at the initial position and
follows :meth:`NedoSolver.set_particles_pos`, so a pin nobody moves keeps its place, as in Newton.
:meth:`NedoSolver.set_pin_targets` moves it; :meth:`NedoSolver.set_particles_pinned` pins or frees particles after the
build, in every environment.
"""

import types
from collections.abc import Iterator
from enum import auto
from typing import TYPE_CHECKING, ClassVar

import genesis as gs
import numpy as np
import quadrants as qd
import torch
from genesis.engine.entities.base_entity import EntityDescription
from genesis.engine.entities.rigid_entity.description import RigidEntityDescription
from genesis.engine.render_context import (
    ArrayRef,
    DynamicMesh,
    MeshGeometry,
    MeshKey,
    ScopedRenderContext,
    SegmentationKeys,
    Shape,
    ShapeRoles,
    StaticMeshBatch,
    select_view_shapes,
)
from genesis.engine.simulator import Simulator
from genesis.engine.solvers.base_solver import ERROR_CODE, GravityMixin, Solver, TimeBasedMixin
from genesis.engine.solvers.rigid.data import GeomsState
from genesis.engine.state_change import StateChange, mutates
from genesis.utils.data import ArrayItem, Config, ConfigItem, DataItem, DataKind, eoa, iter_data
from genesis.utils.geom import transform_pos_quat_by_trans_quat
from genesis.utils.misc import qd_destroy_data

from eden.engine._surface import require_members
from eden.engine.solvers.nedo.collision.colliders import NedoColliderShape, collider_shape, owned_body_shape_mask
from eden.engine.solvers.nedo.data import (
    BODY_FLAG_KINEMATIC,
    PARTICLE_FLAG_ACTIVE,
    NedoBodies,
    NedoColliders,
    NedoCollidersInfo,
    NedoInfo,
    NedoRigidInfo,
    NedoSkin,
    NedoState,
)
from eden.engine.solvers.nedo.entity import NedoClothEntity, NedoEntity, NedoRigidEntity, NedoSolidEntity
from eden.engine.solvers.nedo.model import NedoModel, build_model
from eden.engine.solvers.nedo.options import NedoOptions
from eden.engine.solvers.nedo.rigid import model as rigid_model
from eden.engine.solvers.nedo.rigid.geom import func_tf_multiply, func_tf_pos, func_tf_quat
from eden.engine.solvers.nedo.rigid.model import NedoRigidModel
from eden.engine.solvers.nedo.specs import NedoClothSpec, NedoMesh, NedoRigidSpec, NedoSolidSpec

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity import RigidEntity
    from genesis.options.surfaces import Surface

# What the solver overrides or calls on Genesis' solver classes, and the rigid arrays its kernels read by field (see
# eden.engine._surface). `Simulator.rigid_solver` and `RigidSolver.dyn_state.geoms` are instance attributes, read at every
# substep; tests/engine/solvers/nedo/test_hosting.py pins what the solver reads through them.
require_members(
    __name__,
    {
        Solver: (
            "__setstate__",
            "_read_data",
            "_sanitize_io_variables",
            "_write_data",
            "build",
            "clear_errno",
            "data",
            "destroy",
            "register_errors",
            "set_state",
        ),
        GravityMixin: ("_build_gravity",),
        TimeBasedMixin: ("substep_dt",),
        Simulator: ("cur_substep_global", "sanitize_envs_idx", "substep_post_coupling", "substep_pre_coupling"),
        GeomsState: ("pos", "quat"),
        ScopedRenderContext: ("build", "update_shapes"),
    },
)


class NedoErrorCode(ERROR_CODE):
    """The errors the kernels of the NeDO solver flag per environment, raised at the start of the next step."""

    NEDO_NON_FINITE = auto()
    NEDO_BODY_CONTACT_OVERFLOW = auto()
    NEDO_SELF_CONTACT_VT_OVERFLOW = auto()
    NEDO_SELF_CONTACT_EE_OVERFLOW = auto()
    NEDO_RIGID_NON_FINITE = auto()


class NedoStepper:
    """What advances the particles by one NeDO step, given to the solver with :meth:`NedoSolver.set_stepper`.

    ``build`` runs once the solver's own arrays exist and before the initial state is saved, so a stepper allocating
    arrays registers them there (:meth:`NedoSolver.register_struct`) and a reset restores them. ``step`` runs once per
    NeDO step, with the colliders of the step in ``solver.nedo_state.colliders`` (``pos_prev`` / ``quat_prev`` at its
    start, ``pos`` / ``quat`` at its end), and writes the particles of ``solver.nedo_state``.
    """

    def build(self, solver: "NedoSolver") -> None:
        """Allocate what the stepper holds for the solver's model."""

    def step(self, solver: "NedoSolver") -> None:
        """Advance the particles of every environment by one NeDO step of ``solver.nedo_info.dt``."""
        raise NotImplementedError

    def flags_changed(self, solver: "NedoSolver") -> None:
        """The particle flags changed between two steps (:meth:`NedoSolver.set_particles_pinned`): drop what was
        learned under the old ones, as the PR's ``notify_model_changed`` binds its optimizer again
        (``PR/solver_nedo:368-376``). Nothing to drop by default.
        """


class NedoSolver(GravityMixin, TimeBasedMixin, Solver):
    """
    Cloth and tetrahedral solids stepped by NeDO, next to Genesis' RigidSolver, whose geoms they collide with.

    Installed on one scene by :func:`~eden.engine.solvers.nedo.hosting.install_nedo_solver`. See the module docstring
    for the substep it runs, and :mod:`eden.engine.solvers.nedo.data` for its arrays.
    """

    # The simulator reads this at its construction alone; `install_nedo_solver` maps both NeDO specs to the solver
    entity_spec_cls: ClassVar[type[gs.entities.Spec]] = NedoClothSpec
    # Its `data` declares every array it holds with its kind, so the simulator saves, restores and frees them
    is_checkpointable = True

    def __init__(self, sim: "Simulator", options: NedoOptions) -> None:
        super().__init__(sim, options)
        self._options: NedoOptions = options
        self._destroyed = False
        self._n_particles = 0
        self._n_bodies = 0
        # None until the build picks the NeDO step, unless `set_stepper` sets one first
        self._stepper: NedoStepper | None = None
        # The NeDO steps left in the current scene step, the running one included (see `pin_steps_left`)
        self._pin_steps_left = 1
        # Set at build
        self.nedo_state: NedoState | None = None
        self.nedo_info: NedoInfo | None = None
        self.render_verts: qd.Tensor | None = None
        self.render_skins: dict[int, NedoSkin] = {}
        self.render_body: tuple[np.ndarray, qd.Tensor] | None = None
        self._model: NedoModel | None = None
        self._collider_entities: list[RigidEntity] = []
        self._n_colliders = 0
        # The loop bounds of the hosting kernels, set by the build
        self._kernel_sizes: NedoHostingSizes | None = None
        # The NeDO bodies, set by the build of a scene holding at least one (see `_build_bodies`)
        self.nedo_bodies: NedoBodies | None = None
        self.nedo_rigid_info: NedoRigidInfo | None = None
        self._rigid_model: NedoRigidModel | None = None
        self._collider_build_poses: tuple[np.ndarray, np.ndarray] | None = None
        self._rigid_sizes: NedoRigidSizes | None = None
        # The visual geoms of the bodies, each drawn at its body's pose (see `NedoScopedRenderContext`)
        self.render_vgeoms_pos: qd.Tensor | None = None
        self.render_vgeoms_quat: qd.Tensor | None = None
        self.render_vgeoms_body: qd.Tensor | None = None
        self.render_vgeoms_local: qd.Tensor | None = None
        self._render_vgeoms: list = []
        # The structs registered by the stepper and the modules it builds on, which `data` yields (see
        # `register_struct`)
        self._structs = types.SimpleNamespace()

    def destroy(self) -> None:
        """Release the stepper (network weights, CUDA graphs) and any partially-built arrays not freed by
        ``Simulator.destroy``.
        """
        # Simulator.destroy clears its active systems after freeing their arrays. A second call must not
        # inspect those arrays as if this solver had only been partially built.
        if self._destroyed:
            return
        self._destroyed = True
        super().destroy()
        garment_graph = getattr(self._stepper, "garment_graph", None)
        if garment_graph is not None:
            garment_graph.close()
        self._stepper = None
        if self not in self._sim._active_systems:
            arrays = {
                id(item.array): item.array
                for item in self.data
                if isinstance(item, ArrayItem) and not isinstance(item.array, torch.Tensor)
            }
            for array in arrays.values():
                raw = array._unwrap() if isinstance(array, qd.Tensor) else array
                if isinstance(raw, qd.Ndarray) and raw.arr is not None:
                    qd_destroy_data(array)

    # ------------------------------------------------------------------------------------
    # ----------------------------------- add_entity -------------------------------------
    # ------------------------------------------------------------------------------------

    def add_entity(
        self,
        idx: int,
        surface: "Surface",
        spec: NedoClothSpec | NedoSolidSpec | NedoRigidSpec,
        desc: "EntityDescription | None" = None,
    ) -> NedoEntity | NedoRigidEntity:
        if desc is not None:
            spec = desc.spec
        if isinstance(spec, NedoRigidSpec):
            if desc is None:
                desc = RigidEntityDescription.resolve(spec, surface, self._sim.rigid_solver._options, False)
            entity = NedoRigidEntity(
                idx=idx,
                scene=self._sim.scene,
                solver=self,
                desc=desc,
                idx_in_solver=self.n_entities,
                body_start=self._n_bodies,
            )
            if entity.n_links == 0:
                gs.raise_exception(
                    f"NeDO rigid entity '{entity.name}' has no body that moves: its links are all welded to the world. "
                    "Add it as a fixed RigidSolver entity instead (`gs.materials.Rigid()` with a fixed morph), which "
                    "the NeDO bodies and particles collide with."
                )
            self._entities.append(entity)
            self._n_bodies += entity.n_links
            return entity
        if isinstance(spec, NedoClothSpec):
            entity_cls = NedoClothEntity
        elif isinstance(spec, NedoSolidSpec):
            entity_cls = NedoSolidEntity
        else:
            gs.raise_exception(
                "The NeDO solver simulates the entities of `NedoClothSpec`, `NedoSolidSpec` and `NedoRigidSpec` "
                f"(eden.engine.solvers.nedo.specs), got {type(spec).__name__}."
            )
        entity = entity_cls(
            idx=idx,
            scene=self._sim.scene,
            solver=self,
            desc=EntityDescription(spec, surface) if desc is None else desc,
            idx_in_solver=self.n_entities,
            particle_start=self._n_particles,
        )
        self._entities.append(entity)
        self._n_particles += entity.n_particles
        return entity

    # ------------------------------------------------------------------------------------
    # -------------------------------------- stepper -------------------------------------
    # ------------------------------------------------------------------------------------

    def set_stepper(self, stepper: NedoStepper) -> None:
        """Set what advances the particles by one NeDO step. Only before the scene is built, since the stepper builds
        with the solver.
        """
        if self._is_built:
            gs.raise_exception(
                "The stepper of the NeDO solver builds with the scene: set it before `scene.build()`, then build."
            )
        if not isinstance(stepper, NedoStepper):
            gs.raise_exception(f"`set_stepper` takes a NedoStepper, got {type(stepper).__name__}.")
        self._stepper = stepper

    @property
    def stepper(self) -> NedoStepper | None:
        """What advances the particles by one NeDO step (see :meth:`set_stepper`); None before the build if no stepper
        was set.
        """
        return self._stepper

    def register_struct(self, name: str, struct) -> None:
        """Hold a struct of arrays (a ``genesis.utils.data.Data``, or a dataclass of quadrants arrays with a ``kind``)
        so that the scene saves, restores and frees its arrays as it does the solver's own. Reachable as
        ``solver.structs.<name>``.

        Call it from ``NedoStepper.build``, before the initial state of the scene is saved.
        """
        if hasattr(self._structs, name):
            gs.raise_exception(
                f"The NeDO solver already holds a struct named '{name}'; the names held are {sorted(vars(self._structs))}."
            )
        setattr(self._structs, name, struct)
        if self._is_built:
            self.changelog.register_arrays(self.data)

    @property
    def structs(self) -> types.SimpleNamespace:
        """The structs registered with :meth:`register_struct`, by name."""
        return self._structs

    # ------------------------------------------------------------------------------------
    # ------------------------------------ build -----------------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_unbuilt
    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        if not self.is_active:
            self._is_built = True
            return
        if self._requires_grad:
            gs.raise_exception("The NeDO solver does not support differentiable simulation (`requires_grad=True`).")
        if self._force_fields.fields:
            gs.raise_exception(
                f"The NeDO solver applies no force field, and this scene holds "
                f"{[type(force_field).__name__ for force_field in self._force_fields.fields]}. Remove them, or set the "
                "force on the particles with `NedoEntity.set_particles_external_force`."
            )

        # A scene of NeDO bodies alone has no particle model, and particle arrays of no particle
        self._model = self._build_model() if self._n_particles else None
        colliders = self._resolve_colliders()
        self._n_colliders = len(colliders)
        self._kernel_sizes = NedoHostingSizes(
            particles=self._n_particles, envs=self.n_envs_, colliders=self._n_colliders
        )
        subcycles = self._options.subcycles
        sizes = {"envs": self.n_envs_, "particles": self._n_particles, "colliders": self._n_colliders}
        self.nedo_state = NedoState(sizes=sizes, env_first=False)
        self.nedo_info = NedoInfo(
            sizes=dict(
                sizes,
                subcycle_bounds=subcycles + 1,
                collider_verts=sum(len(c.verts) for c in colliders if c.verts is not None),
                collider_faces=sum(len(c.faces) for c in colliders if c.faces is not None),
            ),
            # The duration of a step is rounded once, from the substep the simulator settled (see `Simulator.build`)
            values={"dt": float(np.float32(self._substep_dt / subcycles))},
        )
        if self._n_particles:
            self.render_verts = qd.tensor(
                qd.types.vector(3, gs.qd_float),
                shape=(self._n_particles, self.n_envs_),
                backend=qd.Backend.NDARRAY if gs.use_ndarray else qd.Backend.FIELD,
            )
        self._fill_info(colliders)
        self._fill_state()
        self.register_errors(
            self.nedo_state.errno,
            {
                NedoErrorCode.NEDO_NON_FINITE: lambda: (
                    "A NeDO particle position became non-finite (nan or inf). Check the external forces and the pose "
                    "of the rigid colliders over the step, or shorten the step (`SimOptions.substeps` or "
                    "`NedoOptions.subcycles`)."
                ),
                NedoErrorCode.NEDO_RIGID_NON_FINITE: lambda: (
                    "A NeDO rigid body pose or velocity became non-finite (nan or inf). Check the body's pose, "
                    "velocity and joint targets, or shorten the step with `SimOptions.substeps` or `NedoOptions.subcycles`."
                ),
                NedoErrorCode.NEDO_BODY_CONTACT_OVERFLOW: self._body_contact_overflow_message,
                NedoErrorCode.NEDO_SELF_CONTACT_VT_OVERFLOW: lambda: (
                    "NeDO self-contact exhausted the vertex-triangle pool. "
                    "Increase NedoOptions.vertex_contact_buffer_size to reserve more shared slots."
                    if self._options.collision_backend == "counting"
                    else "NeDO self-contact: a vertex found more vertex-triangle pairs within self_contact_margin + "
                    "self_contact_gap than NedoOptions.vertex_contact_buffer_size "
                    f"({self._options.vertex_contact_buffer_size}) holds. The extra pairs were dropped, "
                    "so those vertices can pass through triangles. Fix: raise vertex_contact_buffer_size (each slot "
                    "costs 4 float32 vectors per particle per environment), or lower self_contact_margin / "
                    "self_contact_gap. Masking the error flag leaves the dropped pairs dropped."
                ),
                NedoErrorCode.NEDO_SELF_CONTACT_EE_OVERFLOW: lambda: (
                    "NeDO self-contact exhausted the edge-edge pool. "
                    "Increase NedoOptions.edge_contact_buffer_size to reserve more shared slots."
                    if self._options.collision_backend == "counting"
                    else "NeDO self-contact: an edge found more edge-edge pairs within self_contact_margin + "
                    "self_contact_gap than NedoOptions.edge_contact_buffer_size "
                    f"({self._options.edge_contact_buffer_size}) holds. The extra pairs were dropped, "
                    "so those edges can pass through each other. Fix: raise edge_contact_buffer_size (each slot costs "
                    "2 float32 vectors per bending edge per environment), or lower self_contact_margin / "
                    "self_contact_gap. Masking the error flag leaves the dropped pairs dropped."
                ),
            },
        )
        self._build_gravity(self.nedo_info.gravity)
        if self._n_bodies:
            self._build_bodies(colliders)
        for entity in self._entities:
            if isinstance(entity, NedoRigidEntity):
                entity._build(self._target_coords_of(entity))
            else:
                entity._build()
        if self._stepper is None:
            # stepper.py imports this module
            from eden.engine.solvers.nedo.stepper import NedoLearnedStepper

            self._stepper = NedoLearnedStepper()
        for entity in self._entities:
            if isinstance(entity, NedoEntity) and isinstance(entity.morph, NedoMesh) and entity.morph.skin is not None:
                skin = entity.morph.skin
                data = NedoSkin(
                    sizes={"skin_vertices": len(skin["skin_tets"]), "envs": self.n_envs_}, env_first={"vertices": False}
                )
                data.corners.from_numpy(np.ascontiguousarray(skin["skin_tets"], dtype=np.int32) + entity.particle_start)
                data.weights.from_numpy(np.ascontiguousarray(skin["skin_weights"], dtype=np.float32))
                self.register_struct(f"render_skin_{entity.idx}", data)
                self.render_skins[entity.idx] = data
        if self.options.warp_contacts:
            from eden.engine.solvers.nedo.motion import MotionStepper

            if not isinstance(self._stepper, MotionStepper):
                raise ValueError(
                    "warp_contacts needs a recorded MotionStepper. Disable it for regular cloth or rigid scenes."
                )
        self._stepper.build(self)
        self._is_built = True
        # The arrays are tracked once they exist (see `ChangeLog.register_arrays`)
        self.changelog.register_arrays(self.data)

    def _resolve_colliders(self) -> "list[NedoColliderShape]":
        """The rigid geoms the particles collide with, in the order of `NedoOptions.colliders`' entities and their geoms.

        The RigidSolver builds after this solver, so its entities, links and geoms are read from the scene as added.
        """
        rigid_entities = list(self._sim.rigid_solver.entities)
        names = [entity.name for entity in rigid_entities]
        options = self._options
        named = set(options.colliders) if options.colliders != "all" else set()
        unknown = sorted((named | set(options.colliders_contact)) - set(names))
        if unknown:
            gs.raise_exception(
                f"NedoOptions names the rigid entities {unknown} (`colliders` or `colliders_contact`), which no "
                f"RigidSolver entity of this scene is called. The rigid entities are {names}. Pass some of these names, "
                "or `colliders='all'`."
            )
        self._collider_entities = [
            entity for entity in rigid_entities if options.colliders == "all" or entity.name in named
        ]
        colliders = []
        for entity in self._collider_entities:
            if entity._is_heterogeneous:
                gs.raise_exception(
                    f"Rigid entity '{entity.name}' is heterogeneous (a morph per environment), which the NeDO colliders "
                    "do not follow yet: they hold one set of geoms for every environment. Leave it out of "
                    "`NedoOptions.colliders`."
                )
            contact = options.contact_of(entity.name)
            colliders.extend(collider_shape(geom, entity, contact) for geom in entity.geoms)
        return colliders

    def _build_model(self) -> NedoModel:
        """The host model of the scene's NeDO objects, in the order of the entities."""
        meshes = [entity.mesh for entity in self._entities if isinstance(entity, NedoEntity)]
        try:
            return build_model(meshes, scale_by=self._options.scale_by)
        except ValueError as error:
            gs.raise_exception_from(f"The NeDO objects of this scene cannot be simulated: {error}", error)

    def _build_bodies(self, colliders: "list[NedoColliderShape]") -> None:
        """Build the NeDO bodies: the host model of the NeDO rigid entities and of the colliders, their static shapes
        (:func:`~eden.engine.solvers.nedo.rigid.model.build_rigid_model`), then the arrays, at the authored poses.

        NeDO bodies move nothing of the RigidSolver, which moves its entities by itself: every RigidSolver entity of a
        scene with NeDO bodies must be fixed, the RigidSolver then moving none of them, so that the bodies collide with
        their geoms where they stand at the build.
        """
        moving = [entity.name for entity in self._sim.rigid_solver.entities if entity.n_dofs > 0]
        if moving:
            gs.raise_exception(
                f"The RigidSolver entities {moving} move (they have DOFs), and this scene has NeDO bodies, which "
                "collide with the RigidSolver's geoms where they stand at the build and push nothing of the RigidSolver "
                "back. Make each of them a NeDO body (`material=NedoRigid()`, or `NedoRigidSpec(kinematic=True)` for "
                "one you move by its pose), or fix it (`fixed=True` on its morph)."
            )
        sources = [(entity.idx, entity.source) for entity in self._entities if isinstance(entity, NedoRigidEntity)]
        i_collider = 0
        build_pos, build_quat = [], []
        for entity in self._collider_entities:
            geoms = [(geom, link) for link in rigid_model.authored_links(entity.desc) for geom in link.geoms]
            for geom, link in geoms:
                collider = colliders[i_collider]
                pos, quat = transform_pos_quat_by_trans_quat(geom.pos, geom.quat, link.world_pos, link.world_quat)
                if geom.type == gs.GEOM_TYPE.MESH:
                    gs.raise_exception(
                        f"Rigid entity '{entity.name}' has a mesh geom, which NeDO bodies do not collide with (they take "
                        "planes, spheres, capsules, cylinders and boxes). Leave it out of `NedoOptions.colliders` in a "
                        "scene with NeDO bodies, or give it primitive collision geoms."
                    )
                build_pos.append(np.asarray(pos, dtype=np.float64))
                build_quat.append(np.asarray(quat, dtype=np.float64))
                sources.append(
                    (
                        entity.idx,
                        rigid_model.StaticShapeSource(
                            name=f"{entity.name}/{link.name}",
                            collider=i_collider,
                            contype=geom.contype,
                            conaffinity=geom.conaffinity,
                            type=geom.type,
                            data=geom.data,
                            pos=pos,
                            quat=quat,
                            ke=collider.contact.ke,
                            kd=collider.contact.kd,
                            mu=collider.contact.mu,
                            margin=collider.contact.margin,
                            gap=collider.contact.gap,
                        ),
                    )
                )
                i_collider += 1
        # The shapes and bodies in the order of the scene's entities (a stable sort keeps an entity's geoms in order)
        sources.sort(key=lambda item: item[0])
        try:
            options = self._options
            model = rigid_model.build_rigid_model(
                [source for _, source in sources],
                joint_linear_ke=options.rigid_joint_linear_ke,
                joint_angular_ke=options.rigid_joint_angular_ke,
                joint_linear_kd=options.rigid_joint_linear_kd,
                joint_angular_kd=options.rigid_joint_angular_kd,
                scale_by=options.rigid_scale_by,
            )
        except ValueError as error:
            gs.raise_exception_from(f"The NeDO bodies of this scene cannot be simulated: {error}", error)
        self._rigid_model = model
        self._collider_build_poses = (
            np.asarray(build_pos, dtype=np.float64).reshape(-1, 3),
            np.asarray(build_quat, dtype=np.float64).reshape(-1, 4),
        )
        self._rigid_sizes = NedoRigidSizes(
            bodies=model.body_count,
            joints=model.joint_count,
            joint_dofs=model.joint_dof_count,
            joint_coords=model.joint_coord_count,
            joint_rows=model.joint_row_count,
            rigid_shapes=model.shape_count,
            shape_pairs=len(model.shape_contact_pairs),
            rigid_objects=model.object_count,
            rigid_groups=model.group_count,
            envs=self.n_envs_,
        )
        sizes = {
            "bodies": model.body_count,
            "joints": model.joint_count,
            "joint_dofs": model.joint_dof_count,
            "joint_rows": model.joint_row_count,
            "rigid_shapes": model.shape_count,
            "shape_pairs": len(model.shape_contact_pairs),
            "body_joint_entries": len(model.body_joint_entry),
        }
        self.nedo_rigid_info = NedoRigidInfo(sizes=sizes)
        self.nedo_bodies = NedoBodies(
            sizes={
                "envs": self.n_envs_,
                "bodies": model.body_count,
                "joint_dofs": model.joint_dof_count,
                "joint_coords": model.joint_coord_count,
            },
            env_first=False,
        )
        self._fill_rigid_info()
        self._fill_bodies()
        self._build_render_vgeoms()

    def _fill_rigid_info(self) -> None:
        model, info = self._rigid_model, self.nedo_rigid_info

        def put(array, values) -> None:
            # An array of no item is allocated with one, which nothing reads
            if len(values):
                array.from_numpy(np.ascontiguousarray(values))

        bodies = info.bodies
        for name, values in (
            ("q_rest", model.body_q),
            ("mass", model.body_mass),
            ("inv_mass", model.body_inv_mass),
            ("inv_mass_effective", model.body_inv_mass_effective),
            ("com", model.body_com),
            ("inertia", model.body_inertia),
            ("inv_inertia", model.body_inv_inertia),
            ("inv_inertia_effective", model.body_inv_inertia_effective),
            ("flags", model.body_flags),
            ("entity_idx", model.body_entity),
            ("joint_ptr", model.body_joint_ptr),
            ("joint_entry", model.body_joint_entry),
            ("shape_start", model.body_shape_start),
            ("shape_end", model.body_shape_end),
        ):
            put(getattr(bodies, name), values)
        joints = info.joints
        for name, values in (
            ("type", model.joint_type),
            ("parent", model.joint_parent),
            ("child", model.joint_child),
            ("X_p", model.joint_X_p),
            ("X_c", model.joint_X_c),
            ("q_start", model.joint_q_start),
            ("qd_start", model.joint_qd_start),
            ("dof_dim", model.joint_dof_dim),
            ("constraint_start", model.joint_constraint_start),
            ("constraint_dim", model.joint_constraint_dim),
            ("enabled", model.joint_enabled),
            ("articulation", model.joint_articulation),
            ("axis", model.joint_axis),
            ("rest_angle", model.joint_rest_angle),
            ("target_ke", model.joint_target_ke),
            ("target_kd", model.joint_target_kd),
            ("force_range", model.joint_force_range),
            ("passive", model.joint_passive),
            ("spring_ref", model.joint_spring_ref),
            ("limit_lower", model.joint_limit_lower),
            ("limit_upper", model.joint_limit_upper),
            ("limit_ke", model.joint_limit_ke),
            ("limit_kd", model.joint_limit_kd),
            ("material_k", model.joint_material_k),
            ("penalty_kd", model.joint_penalty_kd),
        ):
            put(getattr(joints, name), values)
        shapes = info.shapes
        for name, values in (
            ("type", model.shape_type),
            ("body", model.shape_body),
            ("transform", model.shape_transform),
            ("scale", model.shape_scale),
            ("collision_radius", model.shape_collision_radius),
            ("margin", model.shape_margin),
            ("gap", model.shape_gap),
            ("ke", model.shape_material_ke),
            ("kd", model.shape_material_kd),
            ("mu", model.shape_material_mu),
            ("collider", model.shape_collider),
            ("pair", model.shape_contact_pairs),
        ):
            put(getattr(shapes, name), values)

    def _fill_bodies(self) -> None:
        """Put the bodies of every environment at their authored pose, at rest, with no external wrench, and the joint
        targets at their initial values (Newton's ``State`` and ``Control`` as ``ModelBuilder.finalize`` leaves them).
        """
        model, bodies, n_envs = self._rigid_model, self.nedo_bodies, self.n_envs_

        def per_env(values: np.ndarray) -> np.ndarray:
            return np.ascontiguousarray(np.broadcast_to(values[:, None], (len(values), n_envs, *values.shape[1:])))

        bodies.q.from_numpy(per_env(model.body_q))
        bodies.q_prev.from_numpy(per_env(model.body_q))
        bodies.vel.from_numpy(per_env(model.body_qd))
        bodies.f.fill(0.0)
        bodies.adaptive_scale.fill(1.0)
        if model.joint_coord_count:
            bodies.joint_target_q.from_numpy(per_env(model.joint_target_q))
        if model.joint_dof_count:
            bodies.joint_target_qd.from_numpy(per_env(model.joint_target_qd))
            # VBD starts the unwrapped hinge angles at the rest angles (`joint_angle_prev = clone(joint_rest_angle)`);
            # a per-env reset restores them with the rest of the state saved after the build
            bodies.joint_angle_prev.from_numpy(per_env(model.joint_rest_angle))

    def _build_render_vgeoms(self) -> None:
        """The visual geoms of the NeDO bodies, each with its pose in its body's frame (in the world for a link welded
        to it), and the arrays their poses in each environment are written to when they are drawn.
        """
        vgeoms, bodies, local = [], [], []
        for entity in self._entities:
            if not isinstance(entity, NedoRigidEntity):
                continue
            links = entity.source.links
            link_body = dict(zip(NedoRigidEntity._body_links(links), range(entity.body_start, entity.body_end)))
            for i_l, link in enumerate(links):
                for vgeom in link.vgeoms:
                    body = link_body.get(i_l, -1)
                    pos, quat = vgeom.pos, vgeom.quat
                    if body == -1:
                        pos, quat = transform_pos_quat_by_trans_quat(pos, quat, link.world_pos, link.world_quat)
                    vgeoms.append((entity, vgeom))
                    bodies.append(body)
                    local.append(np.concatenate((pos, quat)))
        self._render_vgeoms = vgeoms
        if not vgeoms:
            return
        backend = qd.Backend.NDARRAY if gs.use_ndarray else qd.Backend.FIELD
        n_vgeoms = len(vgeoms)
        self.render_vgeoms_pos = qd.tensor(
            qd.types.vector(3, gs.qd_float), shape=(n_vgeoms, self.n_envs_), backend=backend
        )
        self.render_vgeoms_quat = qd.tensor(
            qd.types.vector(4, gs.qd_float), shape=(n_vgeoms, self.n_envs_), backend=backend
        )
        self.render_vgeoms_body = qd.tensor(qd.i32, shape=(n_vgeoms,), backend=backend)
        self.render_vgeoms_local = qd.tensor(qd.types.vector(7, qd.f32), shape=(n_vgeoms,), backend=backend)
        self.render_vgeoms_body.from_numpy(np.asarray(bodies, dtype=np.int32))
        self.render_vgeoms_local.from_numpy(np.asarray(local, dtype=np.float32))

    def _target_coords_of(self, entity: "NedoRigidEntity") -> np.ndarray:
        """The joint coordinates of the revolute and prismatic joints of a NeDO rigid entity, in body order."""
        model = self._rigid_model
        joints = range(entity.body_start, entity.body_end)
        return np.asarray(
            [model.joint_q_start[j] for j in joints if model.joint_type[j] in rigid_model.JOINTS_ONE_DOF],
            dtype=np.int64,
        )

    def _fill_info(self, colliders) -> None:
        model = self._model
        if model is not None:
            particles_info = self.nedo_info.particles
            particles_info.rest_pos.from_numpy(model.particle_q)
            particles_info.mass.from_numpy(model.particle_mass)
            particles_info.inv_mass.from_numpy(model.particle_inv_mass)
            particles_info.radius.from_numpy(model.particle_radius)
            particles_info.flags.from_numpy(model.particle_flags)
            # Particle objects are compactly numbered, skipping rigid entities in the solver.
            owners = np.asarray([e.idx_in_solver for e in self._entities if isinstance(e, NedoEntity)], dtype=np.int32)
            particles_info.entity_idx.from_numpy(owners[model.particle_object])
            particles_info.group.from_numpy(model.particle_group)

        if self._n_colliders:
            colliders_info = self.nedo_info.colliders

            def put(array, values, dtype) -> None:
                array.from_numpy(np.ascontiguousarray(np.array(values, dtype=dtype)))

            put(colliders_info.geom_idx, [c.geom_idx for c in colliders], np.int32)
            put(colliders_info.link_idx, [c.link_idx for c in colliders], np.int32)
            put(colliders_info.entity_idx, [c.entity_idx for c in colliders], np.int32)
            put(colliders_info.type, [c.type for c in colliders], np.int32)
            put(colliders_info.params, [c.params for c in colliders], np.float32)
            put(colliders_info.bound, [c.bound for c in colliders], np.float32)
            for name in ("ke", "kd", "mu", "margin"):
                put(getattr(colliders_info, name), [getattr(c.contact, name) for c in colliders], np.float32)
            # The meshes of the MESH colliders, one after the other, faces re-indexed into the joined vertices
            face_start, face_end, verts, faces = [], [], [], []
            n_verts = n_faces = 0
            for collider in colliders:
                face_start.append(n_faces)
                if collider.faces is not None:
                    verts.append(collider.verts)
                    faces.append(collider.faces + n_verts)
                    n_verts += len(collider.verts)
                    n_faces += len(collider.faces)
                face_end.append(n_faces)
            put(colliders_info.face_start, face_start, np.int32)
            put(colliders_info.face_end, face_end, np.int32)
            if n_faces:
                meshes = self.nedo_info.collider_meshes
                put(meshes.verts, np.concatenate(verts), np.float32)
                put(meshes.faces, np.concatenate(faces), np.int32)

        subcycles = self._options.subcycles
        bounds = np.arange(subcycles + 1, dtype=np.float64) / subcycles
        self.nedo_info.subcycle_bounds.from_numpy(bounds.astype(np.float32))

    def _fill_state(self) -> None:
        """Put the particles of every environment at their initial position and velocity, with no external force."""
        if self._model is None:
            return
        n_envs = self.n_envs_
        particles = self.nedo_state.particles
        # The arrays hold the environment last: (n_particles, n_envs, 3)
        pos = np.concatenate([e.init_pos for e in self._entities if isinstance(e, NedoEntity)]).astype(np.float32)
        vel = self._model.particle_qd
        particles.pos.from_numpy(np.ascontiguousarray(np.broadcast_to(pos[:, None], (len(pos), n_envs, 3))))
        particles.vel.from_numpy(np.ascontiguousarray(np.broadcast_to(vel[:, None], (len(vel), n_envs, 3))))
        particles.external_force.fill(0.0)
        particles.pos_prev.from_numpy(np.ascontiguousarray(np.broadcast_to(pos[:, None], (len(pos), n_envs, 3))))
        particles.pin_target.from_numpy(np.ascontiguousarray(np.broadcast_to(pos[:, None], (len(pos), n_envs, 3))))

    def _body_contact_overflow_message(self) -> str:
        n_body_shapes = 0
        if self._rigid_model is not None:
            n_body_shapes = int(
                owned_body_shape_mask(self._rigid_model.shape_body, self._rigid_model.shape_collider).sum()
            )
        n_shapes = max(self._n_colliders, n_body_shapes)
        return (
            f"A NeDO particle came within contact reach of more than "
            f"{min(self._options.body_contact_slots, n_shapes)} rigid geoms in one step, and the "
            "contacts past that were dropped. Raise `NedoOptions.body_contact_slots` (now "
            f"{self._options.body_contact_slots}; at most {n_shapes}, the number of colliders/body shapes), or "
            "shrink `NedoOptions.soft_contact_gap`."
        )

    # ------------------------------------------------------------------------------------
    # ------------------------------------- stepping -------------------------------------
    # ------------------------------------------------------------------------------------

    def substep_pre_coupling(self) -> None:
        if self.is_active and self._n_colliders:
            kernel_nedo_read_colliders(
                self._kernel_sizes,
                self.nedo_state.colliders,
                self.nedo_info.colliders,
                self._sim.rigid_solver.dyn_state.geoms,
            )

    def substep_post_coupling(self) -> None:
        if not self.is_active:
            return
        subcycles, substeps = self._options.subcycles, self._sim.substeps
        i_substep = self._sim.cur_substep_global % substeps
        for i_subcycle in range(subcycles):
            self.step_colliders(i_subcycle)
            self._pin_steps_left = (substeps - 1 - i_substep) * subcycles + (subcycles - i_subcycle)
            self._stepper.step(self)

    def step_colliders(self, i_subcycle: int) -> None:
        """Write the collider poses at the start and the end of NeDO step `i_subcycle` of the running substep, between
        the poses :meth:`substep_pre_coupling` read and the ones the rigid solver ends the substep on. The first NeDO step
        reads the end poses too, in the same launch. Nothing without colliders.
        """
        if self._n_colliders:
            kernel_nedo_step_colliders(
                self._kernel_sizes,
                i_subcycle == 0,
                i_subcycle,
                self.nedo_state.colliders,
                self.nedo_info,
                self._sim.rigid_solver.dyn_state.geoms,
            )

    @property
    def kernel_sizes(self) -> "NedoHostingSizes":
        """The loop bounds of the hosting kernels, a template argument of each (see :class:`NedoHostingSizes`)."""
        return self._kernel_sizes

    @property
    def pin_steps_left(self) -> int:
        """The NeDO steps left in the running ``scene.step``, the one being run included: 1 on its last NeDO step. A
        stepper hands it to :func:`func_nedo_pinned_position` as a kernel argument, so that the pins reach their
        targets as the scene step ends.
        """
        return self._pin_steps_left

    # ------------------------------------------------------------------------------------
    # ----------------------------------- state get/set ----------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield every array the solver and the structs registered with it hold, under its kind."""
        if self.nedo_info is not None:
            yield from iter_data(self, "nedo_info")
        if self.nedo_state is not None:
            yield from iter_data(self, "nedo_state")
        if self.render_verts is not None:
            # Written from the positions whenever the bodies are drawn
            yield from iter_data(self, "render_verts", DataKind.SCRATCH)
        if self.nedo_rigid_info is not None:
            yield from iter_data(self, "nedo_rigid_info")
            yield from iter_data(self, "nedo_bodies")
        if self.render_vgeoms_pos is not None:
            # Written from the body poses whenever the bodies are drawn
            yield from iter_data(self, "render_vgeoms_pos", DataKind.SCRATCH)
            yield from iter_data(self, "render_vgeoms_quat", DataKind.SCRATCH)
            yield from iter_data(self, "render_vgeoms_body", DataKind.CONSTANT)
            yield from iter_data(self, "render_vgeoms_local", DataKind.CONSTANT)
        garment_graph = getattr(self._stepper, "garment_graph", None)
        if garment_graph is not None:
            for name, tensor in garment_graph.state_arrays():
                yield ArrayItem(f"motion_warp.{name}", DataKind.STATE, tensor)
        for name in vars(self._structs):
            yield from iter_data(self._structs, name)

    # ------------------------------------------------------------------------------------
    # ---------------------------------------- io ----------------------------------------
    # ------------------------------------------------------------------------------------

    def _read_particles(self, array: qd.Tensor, particles_idx, envs_idx) -> torch.Tensor:
        tensor = self._read_data(array, envs_idx, particles_idx, copy=True)
        return tensor[0] if self.n_envs == 0 else tensor

    def get_particles_pos(self, particles_idx=None, envs_idx=None) -> torch.Tensor:
        """Position of some particles in m, in the frame of each environment, float32.

        Parameters
        ----------
        particles_idx : None | int | array_like, shape ([M,] N), optional
            Indices of the particles among the solver's, all of them if None. Defaults to None.
        envs_idx : None | int | array_like, shape (M,), optional
            The environments, all of them if None. Defaults to None.

        Returns
        -------
        torch.Tensor, shape ([M,] N, 3)
            The positions; no environment dimension in a scene without parallel environments.
        """
        return self._read_particles(self.nedo_state.particles.pos, particles_idx, envs_idx)

    def get_particles_vel(self, particles_idx=None, envs_idx=None) -> torch.Tensor:
        """Velocity of some particles in m/s, the displacement of the last step over its duration (see
        :meth:`get_particles_pos`).
        """
        return self._read_particles(self.nedo_state.particles.vel, particles_idx, envs_idx)

    def get_particles_external_force(self, particles_idx=None, envs_idx=None) -> torch.Tensor:
        """External force on some particles in N (see :meth:`get_particles_pos`)."""
        return self._read_particles(self.nedo_state.particles.external_force, particles_idx, envs_idx)

    def _write_particles(self, array: qd.Tensor, values, particles_idx, envs_idx) -> None:
        self._write_data(
            array,
            values,
            particles_idx,
            self._n_particles,
            "particles_idx",
            envs_idx,
            element_shape=(3,),
            dtype=torch.float32,
        )
        if gs.use_zerocopy and gs.backend == gs.metal:
            torch.mps.synchronize()

    @gs.assert_built
    @mutates(differentiable=False)
    def set_particles_pos(self, pos, particles_idx=None, envs_idx=None) -> None:
        """Set the position of some particles in m, in the frame of each environment. The velocity is left as it is.

        Particle-only scenes clear the environment's errors on a position write. In mixed scenes the
        error flags also cover rigid bodies and contacts. Reset the scene or call ``scene.clear_errno()``
        explicitly after correcting an error.

        Parameters
        ----------
        pos : array_like, shape ([M,] [N,] 3)
            The positions, rounded to float32.
        particles_idx : None | int | array_like, shape ([M,] N), optional
            Indices of the particles among the solver's, all of them if None. Defaults to None.
        envs_idx : None | int | array_like, shape (M,), optional
            The environments, all of them if None. Defaults to None.
        """
        particles = self.nedo_state.particles
        self._write_particles(particles.pos, pos, particles_idx, envs_idx)
        if self.options.warp_contacts:
            self._stepper.garment_graph.invalidate_positions()
        # A pin put somewhere stays there until its target is set
        self._write_particles(particles.pin_target, pos, particles_idx, envs_idx)
        if not self._n_bodies:
            self.clear_errno(envs_idx)

    @gs.assert_built
    @mutates(differentiable=False)
    def set_particles_vel(self, vel, particles_idx=None, envs_idx=None) -> None:
        """Set the velocity of some particles in m/s (see :meth:`set_particles_pos`)."""
        self._write_particles(self.nedo_state.particles.vel, vel, particles_idx, envs_idx)

    @gs.assert_built
    @mutates(differentiable=False)
    def set_particles_external_force(self, force, particles_idx=None, envs_idx=None) -> None:
        """Set the external force on some particles in N, held until it is set again (see :meth:`set_particles_pos`)."""
        if self.options.warp_contacts:
            raise ValueError("External force overrides require the Quadrants backend. Disable warp_contacts.")
        self._write_particles(self.nedo_state.particles.external_force, force, particles_idx, envs_idx)

    def get_pin_targets(self, particles_idx=None, envs_idx=None) -> torch.Tensor:
        """Where some particles go at the end of the next step if they are kinematic, in m (see
        :meth:`set_pin_targets` and :meth:`get_particles_pos`).
        """
        return self._read_particles(self.nedo_state.particles.pin_target, particles_idx, envs_idx)

    @gs.assert_built
    @mutates(differentiable=False)
    def set_pin_targets(self, pos, particles_idx=None, envs_idx=None) -> None:
        """Set where some particles are at the end of the next ``scene.step`` if they are kinematic (``ACTIVE``
        clear, or mass 0), in m, in the frame of each environment.

        Over the step a kinematic particle moves linearly from where it is to its target, so its velocity is the
        displacement over the step, and it ends on the target exactly. The target holds until it is set again: a pin
        stays on it. A free particle keeps its target unused until it is pinned (:meth:`set_particles_pinned`). The
        targets are part of the state that ``scene.get_state()`` saves. The write launches no read back to the host.

        Parameters
        ----------
        pos : array_like, shape ([M,] [N,] 3)
            The targets, rounded to float32.
        particles_idx : None | int | array_like, shape ([M,] N), optional
            Indices of the particles among the solver's, all of them if None. Defaults to None.
        envs_idx : None | int | array_like, shape (M,), optional
            The environments, all of them if None. Defaults to None.
        """
        self._write_particles(self.nedo_state.particles.pin_target, pos, particles_idx, envs_idx)

    def get_particles_pinned(self, particles_idx=None) -> torch.Tensor:
        """Whether some particles are pinned (``ACTIVE`` clear), the same in every environment.

        Parameters
        ----------
        particles_idx : None | int | array_like, shape (N,), optional
            Indices of the particles among the solver's, all of them if None. Defaults to None.

        Returns
        -------
        torch.Tensor, shape (N,)
            True where the particle is pinned. A particle of mass 0 does not move either, pinned or not.
        """
        flags = torch.as_tensor(self.nedo_info.particles.flags.to_numpy(), device=gs.device)
        pinned = (flags & PARTICLE_FLAG_ACTIVE) == 0
        return pinned if particles_idx is None else pinned[self._host_particles_idx(particles_idx)]

    @gs.assert_built
    def set_particles_pinned(self, pinned: bool, particles_idx=None) -> None:
        """Pin some particles, or free them, in every environment, between two steps.

        A pinned particle clears Newton's ``ACTIVE`` flag: the step neither moves it by its dynamics nor detects its
        contacts, and it follows its target (:meth:`set_pin_targets`), which pinning sets to where it is in each
        environment, so it stays there. A freed particle moves by its dynamics from the next step, starting from the
        velocity of its last step. The pins are part of the model, not of the state: ``scene.reset`` keeps them.

        Parameters
        ----------
        pinned : bool
            True to pin, False to free.
        particles_idx : None | int | array_like, shape (N,), optional
            Indices of the particles among the solver's, all of them if None. Defaults to None.
        """
        if self.options.warp_contacts:
            raise ValueError("Dynamic pins require the Quadrants backend. Disable warp_contacts.")
        idx = self._host_particles_idx(particles_idx)
        info = self.nedo_info.particles
        flags = info.flags.to_numpy()
        if not pinned:
            massless = idx[info.mass.to_numpy()[idx] <= 0.0]
            if len(massless):
                gs.raise_exception(
                    f"Cannot free NeDO particles {massless[:10].tolist()}{' ...' if len(massless) > 10 else ''}: their "
                    "mass is 0, so they would stay kinematic. A NedoClothGrid or NedoSoftGrid gives its fixed sides "
                    "(`fix_left`, ...) mass 0, as Newton's builder does. To free them later, build the grid without "
                    "fixed sides and pin those particles after the build with `set_particles_pinned(True, ...)`."
                )
            flags[idx] |= PARTICLE_FLAG_ACTIVE
        else:
            flags[idx] &= ~np.int32(PARTICLE_FLAG_ACTIVE)
            # A new pin stays where it is
            particles = self.nedo_state.particles
            self._write_particles(particles.pin_target, self._read_particles(particles.pos, idx, None), idx, None)
        info.flags.from_numpy(flags)
        self._stepper.flags_changed(self)

    def _host_particles_idx(self, particles_idx) -> np.ndarray:
        """Particle indices on the host, checked against the solver's particles."""
        if particles_idx is None:
            return np.arange(self._n_particles)
        if isinstance(particles_idx, torch.Tensor):
            particles_idx = particles_idx.cpu().numpy()
        idx = np.atleast_1d(np.asarray(particles_idx))
        if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer):
            gs.raise_exception(f"`particles_idx` takes integer indices in one dimension, got {particles_idx!r}.")
        if len(idx) and (idx.min() < 0 or idx.max() >= self._n_particles):
            gs.raise_exception(
                f"`particles_idx` {idx.tolist()[:10]} is out of the solver's {self._n_particles} particles "
                f"[0, {self._n_particles})."
            )
        return idx

    def get_colliders_pose(self, which: str = "end", envs_idx=None) -> tuple[torch.Tensor, torch.Tensor]:
        """The poses of the colliders the last substep read, float32: position (m) and quaternion (wxyz).

        Parameters
        ----------
        which : str
            "start" (before the rigid substep), "end" (after it), "prev" / "step" (the start / end of the last NeDO
            step).
        envs_idx : None | int | array_like, shape (M,), optional
            The environments, all of them if None. Defaults to None.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor], shapes ([M,] n_colliders, 3) and ([M,] n_colliders, 4)
            The positions and the orientations, in the order of :attr:`colliders_geom_idx`.
        """
        names = {
            "start": ("pos_start", "quat_start"),
            "end": ("pos_end", "quat_end"),
            "prev": ("pos_prev", "quat_prev"),
        }
        names["step"] = ("pos", "quat")
        if which not in names:
            gs.raise_exception(f"`which` is one of {sorted(names)}, got {which!r}.")
        colliders = self.nedo_state.colliders
        pos, quat = (self._read_particles(getattr(colliders, name), None, envs_idx) for name in names[which])
        return pos, quat

    # ------------------------------------------------------------------------------------
    # -------------------------------------- bodies --------------------------------------
    # ------------------------------------------------------------------------------------

    def _read_bodies(self, array: qd.Tensor, bodies_idx, envs_idx) -> torch.Tensor:
        if self.n_envs == 0 and envs_idx is not None:
            gs.raise_exception("`envs_idx` is not supported for non-parallelized scene.")
        tensor = self._read_data(array, envs_idx, bodies_idx, copy=True)
        return tensor[0] if self.n_envs == 0 else tensor

    def get_bodies_pose(self, bodies_idx=None, envs_idx=None) -> tuple[torch.Tensor, torch.Tensor]:
        """The pose of some NeDO bodies: the position of each body frame in m and its orientation, wxyz, float32.

        Parameters
        ----------
        bodies_idx : None | int | array_like, shape ([M,] N), optional
            Indices of the bodies among the solver's, all of them if None. Defaults to None.
        envs_idx : None | int | array_like, shape (M,), optional
            The environments, all of them if None. Defaults to None.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor], shapes ([M,] N, 3) and ([M,] N, 4)
            No environment dimension in a scene without parallel environments.
        """
        q = self._read_bodies(self.nedo_bodies.q, bodies_idx, envs_idx)
        return q[..., :3], q[..., 3:]

    def get_bodies_vel(self, bodies_idx=None, envs_idx=None) -> tuple[torch.Tensor, torch.Tensor]:
        """The linear velocity of the centre of mass (m/s) and the angular velocity (rad/s) of some NeDO bodies, world
        frame (see :meth:`get_bodies_pose`).
        """
        vel = self._read_bodies(self.nedo_bodies.vel, bodies_idx, envs_idx)
        return vel[..., :3], vel[..., 3:]

    def _write_bodies(self, array: qd.Tensor, values, bodies_idx, envs_idx, width: int) -> None:
        if gs.use_zerocopy:
            self._write_data(
                array,
                values,
                bodies_idx,
                self._n_bodies,
                "bodies_idx",
                envs_idx,
                element_shape=(width,),
                dtype=torch.float32,
            )
            if gs.backend == gs.metal:
                torch.mps.synchronize()
            return
        values, idx, envs_idx = self._sanitize_io_variables(
            values,
            bodies_idx,
            self._n_bodies,
            "bodies_idx",
            envs_idx,
            (width,),
            dtype=torch.float32,
            is_batched=True,
            batched_idx=True,
        )
        kernel_nedo_set_body_values(width, idx, envs_idx, values, array)

    @staticmethod
    def _broadcast_body_field(value, target: torch.Tensor, name: str) -> torch.Tensor:
        tensor = torch.as_tensor(value, dtype=torch.float32, device=target.device)
        if tensor.ndim == target.ndim - 1 and target.ndim >= 2 and target.shape[-2] == 1:
            tensor = tensor.unsqueeze(-2)
        try:
            return torch.broadcast_to(tensor, target.shape)
        except RuntimeError as error:
            gs.raise_exception_from(
                f"`{name}` of shape {tuple(tensor.shape)} cannot broadcast to {tuple(target.shape)}.", error
            )

    @gs.assert_built
    @mutates(differentiable=False)
    def set_bodies_pose(self, pos=None, quat=None, bodies_idx=None, envs_idx=None) -> None:
        """Put some NeDO bodies at a pose, as the start and the end of the last step alike (Newton's ``body_q`` and
        ``body_q_prev``), so that the move is no motion within a step. Velocities and pending solver errors
        are preserved. Reset the scene or call ``scene.clear_errno()`` explicitly after correcting an error.

        Parameters
        ----------
        pos : array_like, shape ([M,] [N,] 3), optional
            Position of each body frame in m, in the frame of each environment; None keeps it.
        quat : array_like, shape ([M,] [N,] 4), optional
            Orientation of each body, wxyz, normalized here; None keeps it. Zero-norm quaternions are rejected for host
            inputs (device tensors skip the check to avoid a synchronous readback).
        bodies_idx : None | int | array_like, shape ([M,] N), optional
            Indices of the bodies among the solver's, all of them if None. Defaults to None.
        envs_idx : None | int | array_like, shape (M,), optional
            The environments, all of them if None. Defaults to None.
        """
        q = self._read_bodies(self.nedo_bodies.q, bodies_idx, envs_idx)
        if pos is not None:
            q[..., :3] = self._broadcast_body_field(pos, q[..., :3], "pos")
        if quat is not None:
            if not (isinstance(quat, torch.Tensor) and quat.device.type != "cpu"):
                host_quat = torch.as_tensor(quat, dtype=torch.float32)
                if not (torch.linalg.norm(host_quat, dim=-1) > 0.0).all():
                    gs.raise_exception("`quat` has a zero-norm quaternion; pass unit or non-zero wxyz quaternions.")
            quat_t = self._broadcast_body_field(quat, q[..., 3:], "quat")
            quat_t = quat_t / torch.linalg.norm(quat_t, dim=-1, keepdim=True)
            q[..., 3:] = quat_t
        self._write_bodies(self.nedo_bodies.q, q, bodies_idx, envs_idx, 7)
        self._write_bodies(self.nedo_bodies.q_prev, q, bodies_idx, envs_idx, 7)

    @gs.assert_built
    @mutates(differentiable=False)
    def set_bodies_vel(self, vel=None, ang=None, bodies_idx=None, envs_idx=None) -> None:
        """Set the linear velocity of the centre of mass (m/s) and the angular velocity (rad/s) of some NeDO bodies,
        world frame, shapes ``([M,] [N,] 3)``; None keeps it (see :meth:`set_bodies_pose`).
        """
        values = self._read_bodies(self.nedo_bodies.vel, bodies_idx, envs_idx)
        if vel is not None:
            values[..., :3] = self._broadcast_body_field(vel, values[..., :3], "vel")
        if ang is not None:
            values[..., 3:] = self._broadcast_body_field(ang, values[..., 3:], "ang")
        self._write_bodies(self.nedo_bodies.vel, values, bodies_idx, envs_idx, 6)

    def get_joint_targets(self, coords_idx, envs_idx=None) -> torch.Tensor:
        """The drive targets of some joint coordinates (Newton's ``joint_target_q``), shape ``([M,] N)``."""
        tensor = self._read_data(self.nedo_bodies.joint_target_q, envs_idx, coords_idx, copy=True)
        return tensor[0] if self.n_envs == 0 else tensor

    @gs.assert_built
    @mutates(differentiable=False)
    def set_joint_targets(self, values, coords_idx, envs_idx=None) -> None:
        """Set the drive targets of some joint coordinates (Newton's ``joint_target_q``), shape ``([M,] N)``, held until
        they are set again.
        """
        self._write_data(
            self.nedo_bodies.joint_target_q,
            values,
            coords_idx,
            self._rigid_model.joint_coord_count,
            "coords_idx",
            envs_idx,
            dtype=torch.float32,
        )
        if gs.use_zerocopy and gs.backend == gs.metal:
            torch.mps.synchronize()

    def _update_render(self) -> None:
        """Write the render vertices of every environment from the particle positions, and the poses of the visual
        geoms of the bodies from the body poses.
        """
        if self._n_particles:
            kernel_nedo_render_verts(self._kernel_sizes, self.render_verts, self.nedo_state.particles.pos)
            for skin in self.render_skins.values():
                kernel_nedo_render_skin(skin, self.nedo_state.particles.pos)
        if self._render_vgeoms:
            kernel_nedo_render_vgeoms(
                self._rigid_sizes,
                len(self._render_vgeoms),
                self.render_vgeoms_pos,
                self.render_vgeoms_quat,
                self.render_vgeoms_body,
                self.render_vgeoms_local,
                self.nedo_bodies.q,
            )

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def is_active(self) -> bool:
        # Counted from the entities, so the answer stands before the build (see `Simulator.build`)
        return self._n_particles > 0 or self._n_bodies > 0

    @property
    def options(self) -> NedoOptions:
        return self._options

    @property
    def model(self) -> NedoModel | None:
        """The host model of the scene's NeDO objects (:func:`eden.engine.solvers.nedo.model.build_model`), None until
        the scene is built.
        """
        return self._model

    @property
    def n_particles(self) -> int:
        return self._n_particles

    @property
    def n_bodies(self) -> int:
        """The NeDO bodies of the scene, counted from the entities as they are added."""
        return self._n_bodies

    @property
    def rigid_model(self) -> NedoRigidModel | None:
        """The host model of the NeDO bodies and the shapes they collide with
        (:func:`eden.engine.solvers.nedo.rigid.model.build_rigid_model`), None until a scene with NeDO bodies is built.
        """
        return self._rigid_model

    @property
    def collider_build_poses(self) -> tuple[np.ndarray, np.ndarray]:
        """The world pose of every collider geom at the build, ``(C, 3)`` positions and ``(C, 4)`` quaternions (wxyz),
        from which the static shapes of the NeDO bodies were built; only in a scene with NeDO bodies.
        """
        return self._collider_build_poses

    @property
    def rigid_sizes(self) -> "NedoRigidSizes | None":
        """The loop bounds of the body kernels, a template argument of each (see :class:`NedoRigidSizes`); None without
        NeDO bodies.
        """
        return self._rigid_sizes

    @property
    def n_colliders(self) -> int:
        return self._n_colliders

    @property
    def collider_entities(self) -> "list[RigidEntity]":
        """The rigid entities the particles collide with, as `NedoOptions.colliders` resolved at build."""
        return self._collider_entities

    @property
    def colliders_geom_idx(self) -> np.ndarray:
        """The Genesis geom of each collider."""
        return self.nedo_info.colliders.geom_idx.to_numpy()[: self._n_colliders]


class NedoScopedRenderContext(ScopedRenderContext[NedoSolver]):
    """The surfaces of the NeDO bodies: one mesh per entity whose vertices stand at its particles, drawn with the
    entity's surface and redrawn after every change of the solver's geometry (a substep, a setter, a reset).

    A cloth draws its triangles, a solid the boundary triangles of its tetrahedra (``NedoEntity.surface_faces``).
    """

    def build(self) -> None:
        solver = self.owner
        # Every surface views the render vertices of the whole solver, so that a renderer reads them once for all
        verts = None if solver.render_verts is None else ArrayRef(solver.render_verts)
        shapes = []
        for entity in solver.entities:
            if any(isinstance(texture, gs.textures.DynamicTexture) for _, texture in entity.surface):
                gs.raise_exception(
                    f"NeDO entity '{entity.name}' declares a gs.textures.DynamicTexture on its surface, which the NeDO "
                    "solver does not draw. Give it a static texture or a color instead."
                )
            if isinstance(entity, NedoRigidEntity):
                continue
            skin = solver.render_skins.get(entity.idx)
            shapes.append(
                DynamicMesh(
                    entity.surface_faces if skin is None else np.asarray(entity.morph.skin["faces"], dtype=gs.np_int),
                    entity.surface,
                    verts if skin is None else ArrayRef(skin.vertices),
                    None,
                    SegmentationKeys(entity.idx, entity.idx, MeshKey(entity.idx, 0)),
                    verts_idx=np.arange(entity.particle_start, entity.particle_end, dtype=gs.np_int)
                    if skin is None
                    else None,
                    roles=ShapeRoles.of(entity.idx, is_looks=True, is_debug=False),
                    invalidated_by={solver: (StateChange.GEOMETRY,)},
                )
            )
        if solver.render_body is not None:
            faces, positions = solver.render_body
            # Recorded motion belongs to the unbatched deformable scene. Use a distinct mesh key
            # without introducing a second physics entity or changing particle indices.
            idx = solver.entities[0].idx
            shapes.append(
                DynamicMesh(
                    faces,
                    gs.surfaces.Default(color=(0.72, 0.75, 0.8), double_sided=True),
                    ArrayRef(positions),
                    None,
                    SegmentationKeys(idx, idx, MeshKey(idx, 1)),
                    roles=ShapeRoles.of(idx, is_looks=True, is_debug=False),
                    invalidated_by={solver: (StateChange.GEOMETRY,)},
                )
            )
        if solver._render_vgeoms:
            shapes.append(self._bodies_batch(solver))
        self._shapes = tuple(shapes)

    @staticmethod
    def _bodies_batch(solver: NedoSolver) -> StaticMeshBatch:
        """The visual geoms of the NeDO bodies, one static mesh each, posed by ``solver.render_vgeoms_pos`` /
        ``render_vgeoms_quat``.
        """
        geometries = []
        meshes_of_entity: dict[int, int] = {}
        for entity, vgeom in solver._render_vgeoms:
            i_mesh = meshes_of_entity.get(entity.idx, 0)
            meshes_of_entity[entity.idx] = i_mesh + 1
            mesh = vgeom.mesh
            geometries.append(
                MeshGeometry(
                    mesh.surface,
                    mesh.uvs,
                    mesh.trimesh.visual,
                    SegmentationKeys(entity.idx, entity.idx, MeshKey(entity.idx, i_mesh)),
                    verts_ref=ArrayRef(np.asarray(mesh.verts, dtype=gs.np_float)),
                    normals_ref=ArrayRef(np.asarray(mesh.normals, dtype=gs.np_float)),
                    faces_ref=ArrayRef(np.asarray(mesh.faces, dtype=gs.np_int)),
                )
            )
        return StaticMeshBatch(
            tuple(geometries),
            ArrayRef(solver.render_vgeoms_pos),
            ArrayRef(solver.render_vgeoms_quat),
            roles=ShapeRoles.of([entity.idx for entity, _ in solver._render_vgeoms], is_looks=True, is_debug=False),
            invalidated_by={solver: (StateChange.GEOMETRY,)},
        )

    def update_shapes(self, envs_idx: torch.Tensor | None, view: str) -> tuple[Shape, ...]:
        # The render vertices of every environment are written at once
        if envs_idx is not None:
            self.owner._update_render()
        return select_view_shapes(self._shapes, view)


# ------------------------------------------------------------------------------------
# -------------------------------------- kernels -------------------------------------
# ------------------------------------------------------------------------------------


class NedoHostingSizes(Config):
    """The loop bounds of the hosting kernels and Newton's ``ACTIVE`` bit, compile-time: a range over a runtime array
    shape would launch a saturating grid after a one-thread kernel that computes the bound.
    """

    particles: int
    envs: int
    colliders: int
    active_flag: int = PARTICLE_FLAG_ACTIVE


class NedoRigidSizes(Config):
    """The loop bounds of the body kernels, compile-time, with Newton's ``KINEMATIC`` bit: the sizes of the arrays of
    :class:`~eden.engine.solvers.nedo.data.NedoBodies` and ``NedoRigidInfo``, the objects and step-scale groups of NeDO
    rigid, and the environments. Built only for a scene with NeDO bodies (``NedoSolver.rigid_sizes``).
    """

    bodies: int
    joints: int
    joint_dofs: int
    joint_coords: int
    joint_rows: int
    rigid_shapes: int
    shape_pairs: int
    rigid_objects: int
    rigid_groups: int
    envs: int
    kinematic_flag: int = BODY_FLAG_KINEMATIC


@qd.kernel(fastcache=True)
def kernel_nedo_render_vgeoms(
    sizes: qd.template(),
    n_vgeoms: qd.template(),
    pos_out: qd.Tensor,
    quat_out: qd.Tensor,
    vgeoms_body: qd.Tensor,
    vgeoms_local: qd.Tensor,
    bodies_q: qd.Tensor,
):
    """Write the pose of every visual geom of the NeDO bodies in every environment, its body's pose composed with its
    pose in the body, in Genesis' precision and wxyz. A geom of a link welded to the world holds its world pose.
    """
    for i_v, i_b in qd.ndrange(n_vgeoms, sizes.envs):
        local = vgeoms_local[i_v]
        i_n = vgeoms_body[i_v]
        pose = local
        if i_n >= 0:
            pose = func_tf_multiply(bodies_q[i_n, i_b], local)
        pos_out[i_v, i_b] = qd.cast(func_tf_pos(pose), gs.qd_float)
        quat_out[i_v, i_b] = qd.cast(func_tf_quat(pose), gs.qd_float)


@qd.kernel(fastcache=True)
def kernel_nedo_read_colliders(
    sizes: qd.template(), colliders: NedoColliders, colliders_info: NedoCollidersInfo, geoms_state: GeomsState
):
    """Copy the pose of every collider's geom, rounded to float32, to the start poses of the substep."""
    for i_c, i_b in qd.ndrange(sizes.colliders, sizes.envs):
        i_g = colliders_info.geom_idx[i_c]
        colliders.pos_start[i_c, i_b] = qd.cast(geoms_state.pos[i_g, i_b], qd.f32)
        colliders.quat_start[i_c, i_b] = qd.cast(geoms_state.quat[i_g, i_b], qd.f32)


@qd.func
def func_nedo_pose_at(t, pos_start, quat_start, pos_end, quat_end):
    """The pose a fraction `t` of the way from the start pose to the end pose: the position interpolated linearly, the
    orientation by normalized linear interpolation on the hemisphere of the start. The two ends are exact copies.

    Everything is float32: a bare literal would be of Genesis' precision, which promotes the expression under 64 bits.
    """
    pos = pos_start
    quat = quat_start
    if t >= qd.f32(1.0):
        pos = pos_end
        quat = quat_end
    elif t > qd.f32(0.0):
        s = qd.f32(1.0) - t
        t_signed = t if quat_start.dot(quat_end) >= qd.f32(0.0) else -t
        pos = s * pos_start + t * pos_end
        quat = s * quat_start + t_signed * quat_end
        # Of norm at least 1/sqrt(2), the two ends lying on one hemisphere
        quat = quat / qd.sqrt(quat.dot(quat))
    return pos, quat


@qd.kernel(fastcache=True)
def kernel_nedo_step_colliders(
    sizes: qd.template(),
    read_end: qd.template(),
    i_subcycle: qd.i32,
    colliders: NedoColliders,
    nedo_info: NedoInfo,
    geoms_state: GeomsState,
):
    """Write the poses of the colliders at the start and the end of NeDO step `i_subcycle` of the substep. With
    `read_end`, first copy the pose of every collider's geom, rounded to float32, to the end poses of the substep.

    Every scalar is read inside the loop: a statement outside it would be a one-thread launch of its own.
    """
    for i_c, i_b in qd.ndrange(sizes.colliders, sizes.envs):
        if qd.static(read_end):
            i_g = nedo_info.colliders.geom_idx[i_c]
            colliders.pos_end[i_c, i_b] = qd.cast(geoms_state.pos[i_g, i_b], qd.f32)
            colliders.quat_end[i_c, i_b] = qd.cast(geoms_state.quat[i_g, i_b], qd.f32)
        t_prev = nedo_info.subcycle_bounds[i_subcycle]
        t = nedo_info.subcycle_bounds[i_subcycle + 1]
        pos_start, quat_start = colliders.pos_start[i_c, i_b], colliders.quat_start[i_c, i_b]
        pos_end, quat_end = colliders.pos_end[i_c, i_b], colliders.quat_end[i_c, i_b]
        pos_prev, quat_prev = func_nedo_pose_at(t_prev, pos_start, quat_start, pos_end, quat_end)
        pos, quat = func_nedo_pose_at(t, pos_start, quat_start, pos_end, quat_end)
        colliders.pos_prev[i_c, i_b] = pos_prev
        colliders.quat_prev[i_c, i_b] = quat_prev
        colliders.pos[i_c, i_b] = pos
        colliders.quat[i_c, i_b] = quat


@qd.func
def func_nedo_pinned_position(pos, target, steps_left: qd.i32):
    """Where a kinematic particle at `pos` is at the end of this NeDO step: on `target` when the scene step ends with
    it (`steps_left` 1, see :attr:`NedoSolver.pin_steps_left`), else a `1 / steps_left` share of the way there. Over
    the NeDO steps of a scene step that is a straight line at constant speed from where the particle started.
    """
    out = target
    if steps_left > 1:
        out = pos + (target - pos) / qd.cast(steps_left, qd.f32)
    return out


@qd.kernel(fastcache=True)
def kernel_nedo_set_body_values(
    width: qd.template(),
    items_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    values: qd.types.ndarray(),
    items_values: qd.Tensor,
):
    """Non-zerocopy fallback writer for 6- and 7-vector body fields (``nedo_bodies.q``, ``q_prev``, ``vel``)."""
    for i_i_, i_b_ in qd.ndrange(items_idx.shape[1], envs_idx.shape[0], axes=qd.static(eoa(items_values))):
        i_i = items_idx[i_b_, i_i_]
        i_b = envs_idx[i_b_]
        if i_i >= 0:
            for c in qd.static(range(width)):
                items_values[i_i, i_b][c] = values[i_b_, i_i_, c]


@qd.kernel(fastcache=True)
def kernel_nedo_render_verts(sizes: qd.template(), render_verts: qd.Tensor, pos: qd.Tensor):
    """Copy the particle positions to the render vertices, in Genesis' precision."""
    for i_p, i_b in qd.ndrange(sizes.particles, sizes.envs):
        render_verts[i_p, i_b] = qd.cast(pos[i_p, i_b], gs.qd_float)


@qd.kernel
def kernel_nedo_render_skin(skin: NedoSkin, pos: qd.Tensor):
    for v, b in qd.ndrange(skin.vertices.shape[0], skin.vertices.shape[1]):
        x = qd.Vector.zero(qd.f32, 3)
        for j in qd.static(range(4)):
            x += skin.weights[v][j] * pos[skin.corners[v][j], b]
        skin.vertices[v, b] = x
