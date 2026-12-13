"""Host the NeDO solver in a scene of stock Genesis.

Upstream Genesis has no seam for a solver it does not ship (see ``docs/guides/engine-addons.md``, "Hosting a solver").
This module makes the edits a Genesis fork would make, one scene at a time and never on a class, so a scene without a
NeDO entity runs exactly the upstream code. It follows the MochiSolver's hosting (:mod:`eden.engine.solvers.mochi.hosting`):

* :func:`install_nedo_solver` builds the solver, puts it in the simulator's solvers ahead of the RigidSolver, and maps
  the NeDO entity specs (:mod:`~eden.engine.solvers.nedo.specs`) to it in the simulator's dispatch. From then on the
  scene takes NeDO materials and specs in ``scene.add_entity`` and holds the solver as ``scene.nedo_solver``. The
  solver draws its bodies through the render context every renderer reads (``NedoScopedRenderContext``), and the
  simulator saves, restores and frees its arrays (see ``NedoSolver.data``). It refuses ``scene.export``,
  ``scene.save_checkpoint``, a trajectory recording and a pickle, since Genesis rebuilds a scene from any of them on
  stock Genesis, without the solver;
* :func:`add_nedo_entity` is what ``scene.add_entity`` does for a NeDO material or spec, ``NedoRigid`` and
  ``NedoRigidSpec`` included; a ``gs.entities.Rigid`` spec given ``NedoRigid`` is refused, since it would make a
  RigidSolver entity;
* :func:`find_nedo_solver` returns the solver of a scene, or None.

Why ahead of the RigidSolver: the simulator runs every active solver's ``substep_pre_coupling`` in list order, then the
coupler, then every ``substep_post_coupling``. The RigidSolver's whole substep runs in its ``substep_pre_coupling``
under the legacy coupler, so the NeDO solver placed first reads the rigid colliders where they stand as the substep
starts, in its own ``substep_pre_coupling``, and where the rigid substep left them, in its ``substep_post_coupling``,
where it steps. A pose set between two steps (``set_qpos``, a reset) is therefore the start of the next step, never
motion within it. Nothing in Genesis 1.5.0 assumes the RigidSolver comes first: the rigid-only shortcut of
``Simulator.build`` tests every active solver's class, ``Simulator.data``, the checkpoints and the coupler name or
reach the solvers by class, and ``Scene.export``, the one reader of ``sim.solvers[0]``, is refused here.
``tests/engine/solvers/nedo/test_hosting.py`` pins the order and the poses read.

The SAP and IPC couplers move the rigid bodies in their own phases, and MuJoCo compatibility leaves the geom poses at
the start of the substep, so a scene under any of them is refused at installation.
"""

import types
from typing import TYPE_CHECKING

import genesis as gs
from genesis.engine.scene import Scene
from genesis.engine.simulator import Simulator
from genesis.options.solvers import LegacyCouplerOptions
from genesis.utils.warnings import warn_once
from genesis.vis.visualizer import Visualizer

from eden.engine._surface import require_members
from eden.engine.solvers.nedo import materials as nedo_materials
from eden.engine.solvers.nedo import specs as nedo_specs
from eden.engine.solvers.nedo.options import NedoOptions
from eden.engine.solvers.nedo.solver import NedoSolver

# The instance attributes this module writes or reads (`Simulator._solvers`, `Simulator._solvers_by_spec_cls`,
# `Simulator.rigid_solver`, `Scene.options`) are not class members; tests/engine/solvers/nedo/test_hosting.py pins what they do.
require_members(
    __name__,
    {
        Scene: (
            "__reduce__",
            "add_entity",
            "export",
            "is_built",
            "save_checkpoint",
            "sim",
            "start_recording",
            "visualizer",
        ),
        Simulator: ("add_entity", "solvers"),
        Visualizer: ("batch_renderer", "raytracer"),
    },
)

if TYPE_CHECKING:
    from genesis.engine.entities.base_entity import Entity
    from genesis.options.morphs import Morph
    from genesis.options.surfaces import Surface

    from eden.engine.solvers.nedo.entity import NedoEntity


def find_nedo_solver(scene: Scene) -> NedoSolver | None:
    """The NeDO solver installed in ``scene``, or None if :func:`install_nedo_solver` was never called on it."""
    for solver in scene.sim.solvers:
        if isinstance(solver, NedoSolver):
            return solver
    return None


def install_nedo_solver(scene: Scene, options: NedoOptions | None = None) -> NedoSolver:
    """Build a NeDO solver for ``scene`` and register it with its simulator, ahead of the RigidSolver.

    Call it once per scene, before the scene is built and before any NeDO entity is added.

    Parameters
    ----------
    scene : Scene
        The unbuilt scene. Its coupler must be the legacy one, without MuJoCo compatibility, and its renderer the
        rasterizer.
    options : NedoOptions | None
        The solver's options. Their unset ``dt`` and ``gravity`` come from the scene's ``SimOptions``.

    Returns
    -------
    NedoSolver
        The installed solver, also reachable as ``scene.nedo_solver``.
    """
    if scene.is_built:
        gs.raise_exception("The NeDO solver must be installed before the scene is built.")
    if find_nedo_solver(scene) is not None:
        gs.raise_exception("This scene already has a NeDO solver: install it once, then add every NeDO entity to it.")
    coupler_options = scene.options.coupler
    if not isinstance(coupler_options, LegacyCouplerOptions):
        gs.raise_exception(
            f"The NeDO solver runs under the legacy coupler only, got {type(coupler_options).__name__}: it reads the "
            "rigid colliders before and after the RigidSolver's substep, which the SAP and IPC couplers move into "
            "phases of their own. Leave `coupler_options` unset, or pass `gs.options.LegacyCouplerOptions()`."
        )
    if scene.options.rigid.enable_mujoco_compatibility:
        gs.raise_exception(
            "The NeDO solver cannot read the rigid colliders under `RigidOptions(enable_mujoco_compatibility=True)`: "
            "the geom poses then stay at the start of the substep, so the particles would collide with the bodies "
            "where they were. Leave `enable_mujoco_compatibility` False."
        )
    renderer = scene.visualizer.raytracer or scene.visualizer.batch_renderer
    if renderer is not None:
        gs.raise_exception(
            f"The NeDO solver cannot be drawn by {type(renderer).__name__}: Eden draws its bodies with the rasterizer "
            "only (its render context, `NedoScopedRenderContext`, is checked against no other renderer). Pass "
            "`renderer=gs.renderers.Rasterizer()`."
        )

    sim = scene.sim
    # SceneOptions fills the values a solver's options leave unset (dt, gravity) from SimOptions, for the solvers it
    # declares only.
    options = (options or NedoOptions()).model_copy_from(scene.options.sim)
    solver = NedoSolver(sim, options)
    # Ahead of the RigidSolver, so that its hooks run before and after the rigid substep (see the module docstring)
    sim._solvers.insert(sim._solvers.index(sim.rigid_solver), solver)
    # `Simulator.add_entity` hands a spec to the solver its class maps to, the nearest along the MRO of the class
    for spec_cls in nedo_specs.NEDO_SPEC_CLASSES:
        sim._solvers_by_spec_cls[spec_cls] = solver
    scene.nedo_solver = solver
    _bind_add_entity(scene)
    _bind_scene_files(scene)
    return solver


def create_nedo_scene(nedo_options: NedoOptions | None = None, **scene_kwargs) -> Scene:
    """A new ``gs.Scene(**scene_kwargs)`` with a NeDO solver installed (see :func:`install_nedo_solver`)."""
    scene = gs.Scene(**scene_kwargs)
    install_nedo_solver(scene, nedo_options)
    return scene


def add_nedo_entity(
    scene: Scene,
    morph: "Morph | None" = None,
    material: "nedo_materials.NedoMaterial | None" = None,
    surface: "Surface | None" = None,
    visualize_contact: bool | None = None,
    vis_mode: str | None = None,
    name: str | None = None,
    *,
    spec: "nedo_specs.NedoClothSpec | nedo_specs.NedoSolidSpec | None" = None,
) -> "NedoEntity":
    """``Scene.add_entity`` for a NeDO material or spec, on a scene :func:`install_nedo_solver` was called on.

    The upstream ``Scene.add_entity`` cannot take one: it finds no Genesis solver for a NeDO material, and picks the
    surface defaults of a deformable body from a closed chain of ``isinstance`` checks on the spec. An installed
    scene's ``add_entity`` routes them here.
    """
    solver = find_nedo_solver(scene)
    if solver is None:
        gs.raise_exception("No NeDO solver in this scene: call `install_nedo_solver(scene, options)` first.")
    if scene.is_built:
        gs.raise_exception("Entities can be added only before the scene is built.")
    if spec is None:
        if not isinstance(material, (nedo_materials.NedoMaterial, nedo_materials.NedoRigid)):
            names = [cls.__name__ for cls in (*nedo_materials.NEDO_MATERIALS, nedo_materials.NedoRigid)]
            gs.raise_exception(
                f"`add_nedo_entity` takes a NeDO material ({', '.join(names)}), got {type(material).__name__}."
            )
        if vis_mode is not None:
            _refuse_debug_vis_mode(vis_mode, material)
        spec = nedo_specs.nedo_spec(morph, material, surface, visualize_contact, name)
    elif any(value is not None for value in (morph, material, surface, visualize_contact, vis_mode, name)):
        gs.raise_exception("Pass either an entity spec or individual entity arguments, never both.")
    elif not isinstance(spec, nedo_specs.NEDO_SPEC_CLASSES):
        gs.raise_exception(
            "`add_nedo_entity` takes a spec of `eden.engine.solvers.nedo.specs` (NedoClothSpec, NedoSolidSpec or "
            f"NedoRigidSpec), got {type(spec).__name__}."
        )
    if spec.morph is None:
        gs.raise_exception("Entity construction requires a morph.")

    # The surface resolves on a copy, since other entities may share it, as upstream's `Scene.add_entity` does
    surface = gs.surfaces.Default() if spec.surface is None else spec.surface.model_copy()
    if surface.double_sided is None:
        surface.double_sided = isinstance(spec.material, nedo_materials.NedoCloth)
    if surface.vis_mode is not None:
        _refuse_debug_vis_mode(surface.vis_mode, spec.material)
        warn_once(
            scene,
            "'vis_mode=\"visual\"' is deprecated. Leave it unset, since the material decides how an entity is drawn.",
        )
        surface.vis_mode = None
    vis = gs.options.EntityVisOptions() if spec.vis is None else spec.vis.model_copy()
    spec = spec._held_copy(update={"vis": vis})
    return scene.sim.add_entity(surface, spec)


def _refuse_debug_vis_mode(vis_mode: str, material) -> None:
    """Raise for a `vis_mode` other than "visual": the NeDO solver draws no debug representation of its bodies."""
    if vis_mode != "visual":
        gs.raise_exception(
            f"`vis_mode='{vis_mode}'` on a {type(material).__name__} body: the NeDO solver draws its bodies as they look "
            "only, so this body would be drawn by nothing. Leave `vis_mode` unset."
        )


def _bind_add_entity(scene: Scene) -> None:
    """Route the NeDO materials and specs ``scene.add_entity`` is given to :func:`add_nedo_entity`, the others
    upstream.
    """
    add_entity = scene.add_entity

    def add_entity_with_nedo(
        morph=None, material=None, surface=None, visualize_contact=None, vis_mode=None, name=None, *, spec=None
    ) -> "Entity":
        args = (morph, material, surface, visualize_contact, vis_mode, name)
        if isinstance(spec, nedo_specs.NEDO_SPEC_CLASSES) or (
            spec is None and isinstance(material, (nedo_materials.NedoMaterial, nedo_materials.NedoRigid))
        ):
            return add_nedo_entity(scene, *args, spec=spec)
        if spec is not None and isinstance(getattr(spec, "material", None), nedo_materials.NedoRigid):
            # A gs.entities.Rigid admits NedoRigid, a gs.materials.Rigid, and would hand it to the RigidSolver
            gs.raise_exception(
                f"{type(spec).__name__} was given the material NedoRigid, which would make a RigidSolver entity, not a "
                "NeDO body. Pass `NedoRigidSpec(morph=..., material=NedoRigid())`, or `material=NedoRigid()` to "
                "`scene.add_entity`."
            )
        # A Genesis spec refuses a NeDO material as it is constructed ("No entity spec class admits material ...")
        return add_entity(*args, spec=spec)

    scene.add_entity = add_entity_with_nedo


def _bind_scene_files(scene: Scene) -> None:
    """Refuse to write ``scene`` to a file or a pickle, which Genesis would rebuild without its NeDO solver.

    ``gs.Scene.load``, ``gs.Scene.load_checkpoint``, ``load_trajectory`` and unpickling create the scene from its
    description on stock Genesis, which has no NeDO solver to take its entities. The state itself is checkpointable:
    ``scene.get_state()`` / ``scene.reset(state)`` and the simulator's ``__getstate__`` / ``__setstate__`` restore it
    within the process.
    """

    def refuse(action):
        gs.raise_exception(
            f"Cannot {action}: this scene hosts Eden's NeDO solver, and Genesis rebuilds a scene from a file or a pickle "
            "on stock Genesis, which has no NeDO solver to take its cloth and solids. Rebuild the scene from the code or "
            "the Eden config that made it instead; within this process, `state = scene.get_state()` and "
            "`scene.reset(state)` save and restore it."
        )

    scene.export = types.MethodType(lambda self, path: refuse(f"export {path!s}"), scene)
    scene.save_checkpoint = types.MethodType(lambda self, path: refuse(f"save a checkpoint to {path!s}"), scene)
    scene.start_recording = types.MethodType(
        lambda self, rec_options: refuse(f"record a trajectory to {getattr(rec_options, 'filename', rec_options)!s}"),
        scene,
    )
    # `pickle` looks `__reduce__` up on the instance once the class defines its own, as Scene does
    scene.__reduce__ = types.MethodType(lambda self: refuse("pickle it"), scene)
