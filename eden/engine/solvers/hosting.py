"""Shared scene-hosting helpers for Genesis solvers that Eden hosts on stock Genesis.

Upstream Genesis has no seam for a solver it does not ship: ``Simulator.__init__`` builds a fixed list of solvers, and
``Scene.add_entity`` picks a surface's defaults from a closed chain of ``isinstance`` checks on the entity spec. Each
Eden-hosted solver (such as :mod:`eden.engine.solvers.mochi.hosting` and :mod:`eden.engine.solvers.nedo.hosting`) wires
itself into one scene at a time — never patching a Genesis class — using the helpers here so a scene without that solver
runs untouched upstream code.
"""

import types
from collections.abc import Callable
from typing import TYPE_CHECKING

import genesis as gs
from genesis.engine.scene import Scene
from genesis.engine.simulator import Simulator
from genesis.utils.warnings import warn_once
from genesis.vis.visualizer import Visualizer

from eden.engine._surface import require_members

# The instance attributes this module writes or reads (`Simulator._solvers`, `Simulator._solvers_by_spec_cls`,
# `Scene.options`) are not class members; tests/engine/solvers/{mochi,nedo}/test_hosting.py pin what they do.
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
    from genesis.options.surfaces import Surface


def find_hosted_solver[SolverT](scene: Scene, solver_cls: type[SolverT]) -> SolverT | None:
    """Return the solver of ``solver_cls`` installed in ``scene``, or ``None`` if none was installed."""
    for solver in scene.sim.solvers:
        if isinstance(solver, solver_cls):
            return solver
    return None


def check_hosted_install_preconditions(
    scene: Scene,
    solver_cls: type,
    *,
    solver_name: str,
    entity_label: str,
    render_context: str,
) -> None:
    """Verify ``scene`` is unbuilt, has no ``solver_cls`` yet, and uses the rasterizer."""
    if scene.is_built:
        gs.raise_exception(f"The {solver_name} must be installed before the scene is built.")
    if find_hosted_solver(scene, solver_cls) is not None:
        gs.raise_exception(
            f"This scene already has a {solver_name}: install it once, then add every {entity_label} entity to it."
        )
    renderer = scene.visualizer.raytracer or scene.visualizer.batch_renderer
    if renderer is not None:
        gs.raise_exception(
            f"The {solver_name} cannot be drawn by {type(renderer).__name__}: Eden draws its bodies with the "
            f"rasterizer only (its render context, `{render_context}`, is checked against no other renderer). Pass "
            "`renderer=gs.renderers.Rasterizer()`."
        )


def register_hosted_solver(
    scene: Scene,
    solver: object,
    *,
    attr_name: str,
    spec_classes: tuple[type, ...],
    before_solver: object | None = None,
) -> None:
    """Register ``solver`` on ``scene.sim`` (optionally before ``before_solver``), map its specs, and set ``scene.<attr_name>``."""
    sim = scene.sim
    if before_solver is None:
        sim._solvers.append(solver)
    else:
        sim._solvers.insert(sim._solvers.index(before_solver), solver)
    # `Simulator.add_entity` hands a spec to the solver its class maps to, the nearest along the MRO of the class.
    for spec_cls in spec_classes:
        sim._solvers_by_spec_cls[spec_cls] = solver
    setattr(scene, attr_name, solver)


def refuse_debug_vis_mode(vis_mode: str, material: object, *, solver_name: str) -> None:
    """Raise for a ``vis_mode`` other than ``"visual"``: hosted solvers draw no debug representation of their bodies."""
    if vis_mode != "visual":
        gs.raise_exception(
            f"`vis_mode='{vis_mode}'` on a {type(material).__name__} body: the {solver_name} draws its bodies as they "
            "look only, so this body would be drawn by nothing. Leave `vis_mode` unset."
        )


def resolve_hosted_surface(
    scene: Scene,
    spec,
    *,
    double_sided: bool,
    solver_name: str,
) -> tuple["Surface", object]:
    """Resolve a hosted entity spec's ``surface`` and ``vis`` copies with stock-Genesis defaults."""
    # The surface resolves on a copy, since other entities may share it, as upstream's `Scene.add_entity` does.
    surface = gs.surfaces.Default() if spec.surface is None else spec.surface.model_copy()
    first_morph = spec.morphs[0] if hasattr(spec, "morphs") else spec.morph
    if isinstance(first_morph, (gs.morphs.Box, gs.morphs.Cylinder)):
        surface.smooth = False
    if surface.double_sided is None:
        surface.double_sided = double_sided
    if surface.vis_mode is not None:
        refuse_debug_vis_mode(surface.vis_mode, spec.material, solver_name=solver_name)
        warn_once(
            scene,
            "'vis_mode=\"visual\"' is deprecated. Leave it unset, since the material decides how an entity is drawn.",
        )
        surface.vis_mode = None
    vis = gs.options.EntityVisOptions() if spec.vis is None else spec.vis.model_copy()
    return surface, spec._held_copy(update={"vis": vis})


def bind_hosted_add_entity(
    scene: Scene,
    *,
    route_fn: Callable,
    spec_classes: tuple[type, ...],
    material_base: type | tuple[type, ...],
    on_wrong_spec: Callable | None = None,
) -> None:
    """Route materials of ``material_base`` and specs of ``spec_classes`` given to ``scene.add_entity`` to ``route_fn``."""
    add_entity = scene.add_entity

    def add_entity_with_hosted(
        morph=None, material=None, surface=None, visualize_contact=None, vis_mode=None, name=None, *, spec=None
    ) -> "Entity":
        args = (morph, material, surface, visualize_contact, vis_mode, name)
        if isinstance(spec, spec_classes) or (spec is None and isinstance(material, material_base)):
            return route_fn(scene, *args, spec=spec)
        if on_wrong_spec is not None and spec is not None:
            on_wrong_spec(spec)
        return add_entity(*args, spec=spec)

    scene.add_entity = add_entity_with_hosted


def bind_hosted_scene_files(scene: Scene, *, solver_name: str, stock_genesis_impact: str) -> None:
    """Refuse to write ``scene`` to a file or a pickle, which Genesis would rebuild without its hosted solver.

    ``gs.Scene.load``, ``gs.Scene.load_checkpoint``, ``load_trajectory`` and unpickling create the scene from its
    description on stock Genesis, which lacks the hosted solver. Within the process, ``scene.get_state()`` /
    ``scene.reset(state)`` and the simulator's ``__getstate__`` / ``__setstate__`` still save and restore state.
    """

    def refuse(action: str) -> None:
        gs.raise_exception(
            f"Cannot {action}: this scene hosts Eden's {solver_name}, and Genesis rebuilds a scene from a file or a "
            f"pickle on stock Genesis, {stock_genesis_impact}. Rebuild the scene from the code or the Eden config that "
            "made it instead; within this process, `state = scene.get_state()` and `scene.reset(state)` save and "
            "restore it."
        )

    scene.export = types.MethodType(lambda self, path: refuse(f"export {path!s}"), scene)
    scene.save_checkpoint = types.MethodType(lambda self, path: refuse(f"save a checkpoint to {path!s}"), scene)
    scene.start_recording = types.MethodType(
        lambda self, rec_options: refuse(f"record a trajectory to {getattr(rec_options, 'filename', rec_options)!s}"),
        scene,
    )
    # `pickle` looks `__reduce__` up on the instance once the class defines its own, as Scene does.
    scene.__reduce__ = types.MethodType(lambda self: refuse("pickle it"), scene)
