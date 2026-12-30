"""Entity specs of the bodies the NeDO solver simulates, the NeDO counterparts of ``gs.entities.FEM`` and
``gs.entities.Rigid``, and the grid morphs that reproduce Newton's builder.

Genesis creates every entity from a spec, whose class decides the solver that simulates it (``Simulator.add_entity``
looks the class up along its MRO). :func:`~eden.engine.solvers.nedo.hosting.install_nedo_solver` maps the classes of
:data:`NEDO_SPEC_CLASSES` to the NeDO solver of the scene. Elsewhere no solver takes the cloth and solid specs, and
``NedoRigidSpec``, a ``gs.entities.Rigid``, goes to the RigidSolver.
"""

from collections.abc import Iterable
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

import genesis as gs
from genesis.options.morphs import Morph
from genesis.options.surfaces import Surface
from genesis.typing import PositiveFloat
from pydantic import Field, StrictBool, model_validator

from eden.engine.solvers.nedo import materials as nedo_materials

if TYPE_CHECKING:
    from eden.engine.solvers.nedo.entity import NedoEntity  # noqa: F401


class NedoMesh(Morph):
    """World-space ClothMesh or SolidMesh. Arrays carry the material, rest pose, pins and velocity.

    Optional initial_positions are independent of rest geometry, e.g. a flattened solid.
    """

    mesh: Any
    initial_positions: Any = None
    # Local tetrahedral indices and barycentric weights for each display vertex, plus display triangles.
    skin: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _check_arrays(self):
        import numpy as np

        from eden.engine.solvers.nedo.model import ClothMesh, SolidMesh

        if not isinstance(self.mesh, (ClothMesh, SolidMesh)):
            gs.raise_exception(f"NedoMesh requires ClothMesh or SolidMesh, got {type(self.mesh).__name__}.")
        if not np.allclose(self.pos, 0) or not np.allclose(self.quat, (1, 0, 0, 0)):
            gs.raise_exception("NedoMesh takes world-space coordinates. Apply the transform to the input vertices.")
        if self.skin is not None:
            if not isinstance(self.mesh, SolidMesh) or not {"skin_tets", "skin_weights", "faces"} <= self.skin.keys():
                gs.raise_exception("A render skin requires a SolidMesh and skin_tets, skin_weights and faces arrays.")
            ids, weights, faces = (np.asarray(self.skin[key]) for key in ("skin_tets", "skin_weights", "faces"))
            for name, indices, width, limit in (
                ("skin_tets", ids, 4, len(self.mesh.positions)),
                ("faces", faces, 3, len(ids)),
            ):
                if (
                    indices.ndim != 2
                    or indices.shape[1] != width
                    or indices.dtype.kind not in "iu"
                    or not len(indices)
                    or indices.min() < 0
                    or indices.max() >= limit
                ):
                    gs.raise_exception(
                        f"Expected {name} rows of {width} indices in [0, {limit}), got shape {indices.shape}."
                    )
            if (
                weights.shape != ids.shape
                or weights.dtype.kind != "f"
                or not np.isfinite(weights).all()
                or not np.allclose(weights.sum(1), 1.0, atol=1e-5)
            ):
                gs.raise_exception(f"Expected finite skin_weights of shape {ids.shape} summing to one per vertex.")
        if self.initial_positions is not None:
            initial = np.asarray(self.initial_positions, dtype=np.float32)
            if initial.shape != self.mesh.positions.shape or not np.isfinite(initial).all():
                gs.raise_exception(
                    f"Expected finite initial_positions of shape {self.mesh.positions.shape}, got {initial.shape}."
                )
        return self


class NedoClothGrid(Morph):
    """
    A planar cloth of ``dim_x`` by ``dim_y`` cells in its local XY plane: Newton's ``ModelBuilder.add_cloth_grid``.

    Vertex ``(x, y)`` has index ``y * (dim_x + 1) + x`` and local position ``(x cell_x, y cell_y, 0)``, rotated by
    ``quat`` and moved by ``pos``, so ``pos`` is the corner of vertex 0. Each particle weighs the material's area
    density times one cell's area, as the pull request's examples pass ``mass``; a fixed side weighs nothing and is
    pinned (its ``ACTIVE`` flag clear). See :func:`eden.engine.solvers.nedo.morphs.cloth_grid`.

    Parameters
    ----------
    dim_x, dim_y : int
        Cells along local x and y, each at least 1.
    cell_x, cell_y : float
        Cell size in m along local x and y.
    vel : tuple, shape (3,), optional
        Initial velocity of every particle in m/s. Defaults to zero.
    reverse_winding : bool, optional
        Split each cell along the other diagonal. Defaults to False.
    fix_left, fix_right, fix_top, fix_bottom : bool, optional
        Pin the side ``x = 0``, ``x = dim_x``, ``y = dim_y`` or ``y = 0``. Defaults to False.
    pos, euler, quat : optional
        Placement, as for every morph.
    """

    dim_x: Annotated[int, Field(ge=1)]
    dim_y: Annotated[int, Field(ge=1)]
    cell_x: PositiveFloat
    cell_y: PositiveFloat
    vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    reverse_winding: StrictBool = False
    fix_left: StrictBool = False
    fix_right: StrictBool = False
    fix_top: StrictBool = False
    fix_bottom: StrictBool = False


class NedoSoftGrid(Morph):
    """
    A box of ``dim_x`` by ``dim_y`` by ``dim_z`` cells, 5 tetrahedra per cell: Newton's ``ModelBuilder.add_soft_grid``.

    Placed as :class:`NedoClothGrid`: ``pos`` is the corner of vertex 0. Each particle weighs the material's density
    times one cell's volume; a fixed side weighs nothing but stays active, as in Newton. See
    :func:`eden.engine.solvers.nedo.morphs.soft_grid`.

    Parameters
    ----------
    dim_x, dim_y, dim_z : int
        Cells along local x, y and z, each at least 1.
    cell_x, cell_y, cell_z : float
        Cell size in m along local x, y and z.
    vel : tuple, shape (3,), optional
        Initial velocity of every particle in m/s. Defaults to zero.
    fix_left, fix_right, fix_top, fix_bottom : bool, optional
        Fix the side ``x = 0``, ``x = dim_x``, ``y = dim_y`` or ``y = 0``. Defaults to False.
    pos, euler, quat : optional
        Placement, as for every morph.
    """

    dim_x: Annotated[int, Field(ge=1)]
    dim_y: Annotated[int, Field(ge=1)]
    dim_z: Annotated[int, Field(ge=1)]
    cell_x: PositiveFloat
    cell_y: PositiveFloat
    cell_z: PositiveFloat
    vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    fix_left: StrictBool = False
    fix_right: StrictBool = False
    fix_top: StrictBool = False
    fix_bottom: StrictBool = False


def _refuse_morph_sequence(cls: type, data: Any) -> Any:
    """Refuse a sequence of morphs, a heterogeneous entity, which the NeDO solver does not simulate.

    Ahead of Genesis' own check, whose message names the class as ``gs.entities.<name>``, which a NeDO spec is not.
    """
    morph = data.get("morph") if isinstance(data, dict) else None
    if isinstance(morph, (tuple, list)):
        gs.raise_exception(
            f"The NeDO solver simulates no heterogeneous entity: pass {cls.__name__} one morph, not a sequence of "
            f"{len(morph)}."
        )
    return data


class _NedoSpec(gs.entities.Spec["NedoEntity"]):
    """Base of the NeDO specs.

    Parameters
    ----------
    fixed_particles : tuple[int, ...]
        Particles, as indices into the entity's particles, whose ``ACTIVE`` flag is cleared: they keep their position
        and take no update, as Newton's fixed particles. Added to those the morph fixes itself (the fixed sides of a
        grid). Defaults to none.
    """

    # The NeDO solver draws its bodies as they look alone, so the debug representations of the base, none, stay: a
    # spec asking the debug view for one is refused (see `Spec._check_vis`)

    # The morphs the spec takes
    _morph_types: ClassVar[tuple[type[Morph], ...]] = ()

    fixed_particles: tuple[int, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _check_one_morph(cls, data: Any) -> Any:
        return _refuse_morph_sequence(cls, data)

    # Genesis checks that a material belongs to the solver of the spec through a table of its own solvers, which holds
    # no NeDO material and would refuse every one. The field of each subclass admits the NeDO solver's alone.
    @model_validator(mode="before")
    @classmethod
    def _check_material_solver(cls, data: Any) -> Any:
        return data

    @model_validator(mode="after")
    def _check_morph_type(self):
        morph_types = self._morph_types
        if self.morph is not None and not isinstance(self.morph, morph_types):
            gs.raise_exception(
                f"{type(self).__name__} takes a morph among "
                f"{[f'{cls.__module__}.{cls.__name__}' for cls in morph_types]}, got {type(self.morph).__name__}."
            )
        return self

    @model_validator(mode="after")
    def _check_fixed_particles(self):
        if any(index < 0 for index in self.fixed_particles):
            gs.raise_exception(
                f"`fixed_particles` takes indices into the entity's particles, which are non-negative; got "
                f"{sorted(index for index in self.fixed_particles if index < 0)}."
            )
        return self


class NedoClothSpec(_NedoSpec):
    """Spec of a cloth simulated by the NeDO solver.

    Parameters
    ----------
    morph : NedoClothGrid | NedoMesh | Mesh
        The triangles of the cloth: a :class:`NedoClothGrid`, or a surface mesh (``gs.morphs.Mesh``) whose vertices are
        welded by position and placed as Newton's ``add_cloth_mesh`` places them (scaled, rotated about the mesh
        origin, moved).
    material : NedoCloth
        The cloth material. Defaults to ``NedoCloth()``.
    fixed_particles : tuple[int, ...]
        See ``_NedoSpec``.
    """

    _morph_types: ClassVar[tuple[type[Morph], ...]] = (NedoClothGrid, NedoMesh, gs.morphs.Mesh)

    material: nedo_materials.NedoCloth = Field(default_factory=nedo_materials.NedoCloth)


class NedoSolidSpec(_NedoSpec):
    """Spec of a tetrahedral solid simulated by the NeDO solver.

    Parameters
    ----------
    morph : NedoSoftGrid | NedoMesh | Mesh
        The volume of the solid: a :class:`NedoSoftGrid`, or a closed surface mesh (``gs.morphs.Mesh``)
        tetrahedralized with Genesis' ``mesh_to_elements`` and placed as Newton's ``add_soft_mesh`` places it.
    material : NedoElastic
        The solid material. Defaults to ``NedoElastic()``.
    fixed_particles : tuple[int, ...]
        See ``_NedoSpec``.
    """

    _morph_types: ClassVar[tuple[type[Morph], ...]] = (NedoSoftGrid, NedoMesh, gs.morphs.Mesh)

    material: nedo_materials.NedoElastic = Field(default_factory=nedo_materials.NedoElastic)


class NedoRigidSpec(gs.entities.Rigid):
    """Spec of rigid bodies NeDO moves itself, with their joints (spec section 12): each link of the entity is one
    NeDO body, and its joint one of Newton's.

    Genesis parses the morph as it parses a RigidSolver entity (``RigidEntityDescription.resolve``), so any rigid morph
    describes one: ``gs.morphs.Box``, ``Sphere``, ``Cylinder``, ``MJCF`` or ``URDF``. A capsule comes from an MJCF
    geom. What NeDO bodies cannot hold raises as the entity is added: a mesh collision geom, a link with several
    joints, a joint turned against its link or not at its rest pose, an equality, dry joint friction, or an unsupported
    actuator. Hinges and slides accept one instantaneous, fixed-gain position servo per joint.
    For MJCF use a direct ``joint`` transmission. NeDO rejects ``jointinparent`` and actuator dynamics such as
    a filter time constant. Passive springs use MJCF ``springref`` (zero by default), independently of
    ``ref`` and the joint-space target. Damping and armature are supported
    (see :func:`eden.engine.solvers.nedo.rigid.model.build_rigid_model`). A fixed root is welded
    to the world: its geoms are static shapes, as a fixed RigidSolver entity's are.

    Parameters
    ----------
    morph : Box | Sphere | Cylinder | MJCF | URDF
        The bodies, posed as the morph authors them.
    material : NedoRigid
        Density, friction, contact and joint-limit parameters. Defaults to ``NedoRigid()``.
    kinematic : bool, optional
        Make every body of the entity Newton's KINEMATIC: the step does not move it, and it stays where its pose is set
        (``NedoRigidEntity.set_links_pose``). Defaults to False.
    """

    _admits_variants = False
    # The NeDO solver draws its bodies as they look alone, so the debug view has nothing of them
    _debug_vis_modes = ()

    material: nedo_materials.NedoRigid = Field(default_factory=nedo_materials.NedoRigid)
    kinematic: StrictBool = False

    @model_validator(mode="before")
    @classmethod
    def _check_one_morph(cls, data: Any) -> Any:
        return _refuse_morph_sequence(cls, data)

    @model_validator(mode="after")
    def _check_rigid_morph(self):
        morph_types = (gs.morphs.Box, gs.morphs.Sphere, gs.morphs.Cylinder, gs.morphs.MJCF, gs.morphs.URDF)
        if self.morph is not None and not isinstance(self.morph, morph_types):
            gs.raise_exception(
                f"NedoRigidSpec takes a morph among {[f'gs.morphs.{cls.__name__}' for cls in morph_types]}, got "
                f"{type(self.morph).__name__}."
            )
        unsupported = [
            name
            for name, value in (
                ("visualize_contact", self.visualize_contact),
                ("dynamic_vertices", self.dynamic_vertices),
                ("use_visual_raycasting", self.use_visual_raycasting),
            )
            if value
        ]
        if unsupported:
            gs.raise_exception(
                f"NedoRigidSpec does not take {unsupported}: they draw or sense through Genesis' RigidSolver, which "
                "does not hold NeDO bodies. Leave them unset."
            )
        return self


#: The specs the NeDO solver takes, which the hosting maps to it.
NEDO_SPEC_CLASSES = (NedoClothSpec, NedoSolidSpec, NedoRigidSpec)


def nedo_spec(
    morph: Morph | tuple[Morph, ...],
    material: "nedo_materials.NedoMaterial | nedo_materials.NedoRigid",
    surface: Surface | None = None,
    visualize_contact: bool | None = None,
    name: str | None = None,
) -> "NedoClothSpec | NedoSolidSpec | NedoRigidSpec":
    """The NeDO spec the individual arguments of ``Scene.add_entity`` stand for, as ``get_entity_spec`` of
    ``genesis.options.entities`` returns the spec of a Genesis material.
    """
    if visualize_contact:
        gs.raise_exception(
            "`visualize_contact` draws the RigidSolver's contacts only; a NeDO entity has none to draw. Leave it unset."
        )
    if isinstance(material, nedo_materials.NedoRigid):
        spec_cls = NedoRigidSpec
    else:
        spec_cls = NedoClothSpec if isinstance(material, nedo_materials.NedoCloth) else NedoSolidSpec
    if isinstance(morph, Iterable) and not isinstance(morph, Morph):
        morph = tuple(morph)  # refused by the spec, with the reason
    fields = {"morph": morph, "material": material, "surface": surface, "name": name}
    return spec_cls(**{field: value for field, value in fields.items() if value is not None})
