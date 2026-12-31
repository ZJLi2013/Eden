"""Host the MochiSolver in a scene of stock Genesis.

Upstream Genesis has no seam for a solver it does not ship: ``Simulator.__init__`` builds a fixed list of solvers, and
``Scene.add_entity`` decides a surface's defaults from a closed chain of ``isinstance`` checks on the entity spec. (The
renderers need no seam: they read the render context, where the solver registers its own scoped context.) This module
stands in for the edits a Genesis fork would make, one scene at a time and never on a class, so a scene without a Mochi
entity runs exactly the upstream code:

* :func:`install_mochi_solver` builds the solver, appends it to the simulator's solvers and maps the Mochi entity specs
  (:mod:`~eden.engine.solvers.mochi.specs`) to it in the simulator's dispatch. From then on the scene takes Mochi
  materials and specs in ``scene.add_entity`` and holds the solver as ``scene.mochi_solver``. The solver draws its
  bodies through the render context every renderer reads (``MochiScopedRenderContext``). The simulator saves, restores
  and frees the solver's arrays as it does a stock solver's (see ``MochiSolver.data``). It refuses ``scene.export``,
  ``scene.save_checkpoint``, a trajectory recording and a pickle: Genesis rebuilds a scene from any of them on stock
  Genesis, without the solver;
* :func:`create_mochi_scene` is ``gs.Scene(..., mochi_options=...)`` of the fork: a new scene, installed;
* :func:`add_mochi_entity` is what ``scene.add_entity`` does for a Mochi material or spec;
* :func:`find_mochi_solver` returns the solver of a scene, or None.

What the solver itself needs beyond this (registering its error flags, clearing them when an environment is reset)
lives in :class:`~eden.engine.solvers.mochi.mochi_solver.MochiSolver`.
"""

from typing import TYPE_CHECKING

import genesis as gs
from genesis.engine.scene import Scene

from eden.engine.solvers.hosting import (
    bind_hosted_add_entity,
    bind_hosted_scene_files,
    check_hosted_install_preconditions,
    find_hosted_solver,
    refuse_debug_vis_mode,
    register_hosted_solver,
    resolve_hosted_surface,
)
from eden.engine.solvers.mochi import materials as mochi_materials
from eden.engine.solvers.mochi import specs as mochi_specs
from eden.engine.solvers.mochi.mochi_solver import MochiSolver
from eden.engine.solvers.mochi.options import MochiOptions

if TYPE_CHECKING:
    from genesis.engine.entities.base_entity import Entity
    from genesis.options.morphs import Morph
    from genesis.options.surfaces import Surface

_MOCHI_SPEC_CLASSES = (mochi_specs.MochiRigidSpec, mochi_specs.MochiSoftSpec)
_SOLVER_NAME = "MochiSolver"


def find_mochi_solver(scene: Scene) -> MochiSolver | None:
    """The MochiSolver installed in ``scene``, or None if no Mochi entity was ever added to it."""
    return find_hosted_solver(scene, MochiSolver)


def install_mochi_solver(scene: Scene, options: MochiOptions | None = None) -> MochiSolver:
    """Build a MochiSolver for ``scene`` and register it with its simulator and its visualizer.

    Call it once per scene, before the scene is built and before any Mochi entity is added.

    Parameters
    ----------
    scene : Scene
        The unbuilt scene. Its renderer must be the rasterizer, the only one Eden draws the solver's bodies with.
    options : MochiOptions | None
        The solver's options. Their unset ``dt`` and ``gravity`` come from the scene's ``SimOptions``.

    Returns
    -------
    MochiSolver
        The installed solver, also reachable as ``scene.mochi_solver``.
    """
    check_hosted_install_preconditions(
        scene,
        MochiSolver,
        solver_name=_SOLVER_NAME,
        entity_label="Mochi",
        render_context="MochiScopedRenderContext",
    )
    # SceneOptions fills the values a solver's options leave unset (dt, gravity) from SimOptions, for the solvers it
    # declares only.
    options = (options or MochiOptions()).model_copy_from(scene.options.sim)
    solver = MochiSolver(scene.sim, options)
    # A Mochi spec reaches this solver ahead of the RigidSolver `gs.entities.Rigid` maps to.
    register_hosted_solver(scene, solver, attr_name="mochi_solver", spec_classes=_MOCHI_SPEC_CLASSES)
    bind_hosted_add_entity(
        scene,
        route_fn=add_mochi_entity,
        spec_classes=_MOCHI_SPEC_CLASSES,
        material_base=mochi_materials.Base,
        on_wrong_spec=_refuse_genesis_spec_with_mochi_material,
    )
    bind_hosted_scene_files(
        scene,
        solver_name=_SOLVER_NAME,
        stock_genesis_impact="which has no MochiSolver, so every Mochi rigid body would load back as a RigidSolver body",
    )
    return solver


def create_mochi_scene(mochi_options: MochiOptions | None = None, **scene_kwargs) -> Scene:
    """A new ``gs.Scene(**scene_kwargs)`` with a MochiSolver installed (see :func:`install_mochi_solver`).

    Parameters
    ----------
    mochi_options : MochiOptions | None
        The solver's options, which a scene of the fork took as ``gs.Scene(mochi_options=...)``.
    **scene_kwargs
        Everything else ``gs.Scene`` takes.

    Returns
    -------
    Scene
        The unbuilt scene, holding the solver as ``scene.mochi_solver``.
    """
    scene = gs.Scene(**scene_kwargs)
    install_mochi_solver(scene, mochi_options)
    return scene


def add_mochi_entity(
    scene: Scene,
    morph: "Morph | None" = None,
    material: "mochi_materials.Base | None" = None,
    surface: "Surface | None" = None,
    visualize_contact: bool | None = None,
    vis_mode: str | None = None,
    name: str | None = None,
    *,
    spec: "mochi_specs.MochiRigidSpec | mochi_specs.MochiSoftSpec | None" = None,
) -> "Entity":
    """``Scene.add_entity`` for a Mochi material or spec, on a scene :func:`install_mochi_solver` was called on.

    The upstream ``Scene.add_entity`` cannot take one: it resolves a Mochi material to the spec of the Genesis solver
    it derives from (``MochiRigid`` to ``gs.entities.Rigid``, of the RigidSolver) or to none, and defaults the surface
    of a deformable Mochi body to the particles of a fluid. An installed scene's ``add_entity`` routes them here.
    """
    if find_mochi_solver(scene) is None:
        gs.raise_exception("No MochiSolver in this scene: call `install_mochi_solver(scene, options)` first.")
    if scene.is_built:
        gs.raise_exception("Entities can be added only before the scene is built.")
    if spec is None:
        if not isinstance(material, mochi_materials.Base):
            gs.raise_exception(f"`add_mochi_entity` takes a Mochi material, got {type(material).__name__}.")
        if vis_mode is not None:
            # Ahead of the spec, which refuses a debug mode on a deformable material with a message about debug views.
            refuse_debug_vis_mode(vis_mode, material, solver_name=_SOLVER_NAME)
            surface = (gs.surfaces.Default() if surface is None else surface).model_copy(update={"vis_mode": vis_mode})
        spec = mochi_specs.mochi_spec(morph, material, surface, visualize_contact, name)
    elif any(value is not None for value in (morph, material, surface, visualize_contact, vis_mode, name)):
        gs.raise_exception("Pass either an entity spec or individual entity arguments, never both.")
    elif not isinstance(spec, _MOCHI_SPEC_CLASSES):
        gs.raise_exception(
            "`add_mochi_entity` takes a spec of `eden.engine.solvers.mochi.specs` (MochiRigidSpec or MochiSoftSpec), "
            f"got {type(spec).__name__}."
        )
    if spec.morph is None:
        gs.raise_exception("Entity construction requires a morph.")

    surface, spec = resolve_hosted_surface(
        scene,
        spec,
        double_sided=isinstance(spec.material, mochi_materials.Shell),
        solver_name=_SOLVER_NAME,
    )
    # Mochi contact samples the authored collision triangles, so a file mesh is kept as it is unless asked otherwise.
    # The rigid-entity description would otherwise convexify it, since a `MochiRigid` is a `Rigid`. The morph resolves
    # in place, as upstream's does.
    for each_morph in spec.morphs:
        if isinstance(each_morph, gs.morphs.FileMorph) and each_morph.convexify is None:
            each_morph.convexify = False

    return scene.sim.add_entity(surface, spec)


def _refuse_genesis_spec_with_mochi_material(spec: object) -> None:
    if isinstance(getattr(spec, "material", None), mochi_materials.Base):
        gs.raise_exception(
            f"gs.entities.{type(spec).__name__} hands its entity to a Genesis solver, which cannot simulate the "
            f"Mochi material {type(spec.material).__name__}. Pass a spec of `eden.engine.solvers.mochi.specs` "
            "instead: `MochiRigidSpec` for a `MochiRigid`, `MochiSoftSpec` for the deformable materials."
        )
