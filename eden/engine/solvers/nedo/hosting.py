"""Host the NeDO solver in a scene of stock Genesis.

Upstream Genesis has no seam for a solver it does not ship (see ``docs/guides/engine-addons.md``, "Hosting a solver").
This module makes the edits a Genesis fork would make, one scene at a time and never on a class, so a scene without a
NeDO entity runs exactly the upstream code. It shares the scene-hosting plumbing of :mod:`eden.engine.solvers.hosting`:

* :func:`install_nedo_solver` builds the solver, puts it in the simulator's solvers ahead of the RigidSolver, and maps
  the NeDO entity specs (:mod:`~eden.engine.solvers.nedo.specs`) to it in the simulator's dispatch. From then on the
  scene takes NeDO materials and specs in ``scene.add_entity`` and holds the solver as ``scene.nedo_solver``. The
  solver draws its bodies through the render context every renderer reads (``NedoScopedRenderContext``), and the
  simulator saves, restores and frees its arrays (see ``NedoSolver.data``). It refuses ``scene.export``,
  ``scene.save_checkpoint``, a trajectory recording and a pickle, since Genesis rebuilds a scene from any of them on
  stock Genesis, without the solver;
* :func:`add_nedo_entity` is what ``scene.add_entity`` does for a NeDO material or spec;
* :func:`find_nedo_solver` returns the solver of a scene, or None.

Why ahead of the RigidSolver: the simulator runs every active solver's ``substep_pre_coupling`` in list order, then the
coupler, then every ``substep_post_coupling``. The RigidSolver's whole substep runs in its ``substep_pre_coupling``
under the legacy coupler, so the NeDO solver placed first reads the rigid colliders where they stand as the substep
starts, in its own ``substep_pre_coupling``, and where the rigid substep left them, in its ``substep_post_coupling``,
where it steps. A pose set between two steps (``set_qpos``, a reset) is therefore the start of the next step, never
motion within it. The Genesis 1.7 simulation loop does not assume the RigidSolver comes first: the rigid-only shortcut of
``Simulator.build`` tests every active solver's class, ``Simulator.data``, the checkpoints and the coupler name or
reach the solvers by class, and ``Scene.export``, the one reader of ``sim.solvers[0]``, is refused here.
``tests/engine/solvers/nedo/test_hosting.py`` pins the order and the poses read.

The SAP and IPC couplers move the rigid bodies in their own phases, and MuJoCo compatibility leaves the geom poses at
the start of the substep, so a scene under any of them is refused at installation.
"""

from typing import TYPE_CHECKING

import genesis as gs
from genesis.engine.scene import Scene
from genesis.options.solvers import LegacyCouplerOptions

from eden.engine.solvers.hosting import (
    bind_hosted_add_entity,
    bind_hosted_scene_files,
    check_hosted_install_preconditions,
    find_hosted_solver,
    refuse_debug_vis_mode,
    register_hosted_solver,
    resolve_hosted_surface,
)
from eden.engine.solvers.nedo import materials as nedo_materials
from eden.engine.solvers.nedo import specs as nedo_specs
from eden.engine.solvers.nedo.options import NedoOptions
from eden.engine.solvers.nedo.solver import NedoSolver

if TYPE_CHECKING:
    from genesis.options.morphs import Morph
    from genesis.options.surfaces import Surface

    from eden.engine.solvers.nedo.entity import NedoEntity, NedoRigidEntity

_SOLVER_NAME = "NeDO solver"
_NEDO_MATERIAL_BASES = (nedo_materials.NedoMaterial, nedo_materials.NedoRigid)


def find_nedo_solver(scene: Scene) -> NedoSolver | None:
    """The NeDO solver installed in ``scene``, or None if :func:`install_nedo_solver` was never called on it."""
    return find_hosted_solver(scene, NedoSolver)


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
    check_hosted_install_preconditions(
        scene,
        NedoSolver,
        solver_name=_SOLVER_NAME,
        entity_label="NeDO",
        render_context="NedoScopedRenderContext",
    )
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

    sim = scene.sim
    # SceneOptions fills the values a solver's options leave unset (dt, gravity) from SimOptions, for the solvers it
    # declares only.
    options = (options or NedoOptions()).model_copy_from(scene.options.sim)
    solver = NedoSolver(sim, options)
    # Ahead of the RigidSolver, so that its hooks run before and after the rigid substep (see the module docstring).
    register_hosted_solver(
        scene,
        solver,
        attr_name="nedo_solver",
        spec_classes=nedo_specs.NEDO_SPEC_CLASSES,
        before_solver=sim.rigid_solver,
    )
    bind_hosted_add_entity(
        scene,
        route_fn=add_nedo_entity,
        spec_classes=nedo_specs.NEDO_SPEC_CLASSES,
        material_base=_NEDO_MATERIAL_BASES,
        on_wrong_spec=_refuse_genesis_spec_with_nedo_rigid,
    )
    bind_hosted_scene_files(
        scene,
        solver_name=_SOLVER_NAME,
        stock_genesis_impact="which has no NeDO solver to take its cloth and solids",
    )
    return solver


def create_nedo_scene(nedo_options: NedoOptions | None = None, **scene_kwargs) -> Scene:
    """A new ``gs.Scene(**scene_kwargs)`` with a NeDO solver installed (see :func:`install_nedo_solver`)."""
    scene = gs.Scene(**scene_kwargs)
    install_nedo_solver(scene, nedo_options)
    return scene


def add_nedo_entity(
    scene: Scene,
    morph: "Morph | None" = None,
    material: "nedo_materials.NedoMaterial | nedo_materials.NedoRigid | None" = None,
    surface: "Surface | None" = None,
    visualize_contact: bool | None = None,
    vis_mode: str | None = None,
    name: str | None = None,
    *,
    spec: "nedo_specs.NedoClothSpec | nedo_specs.NedoSolidSpec | nedo_specs.NedoRigidSpec | None" = None,
) -> "NedoEntity | NedoRigidEntity":
    """``Scene.add_entity`` for a NeDO material or spec, on a scene :func:`install_nedo_solver` was called on.

    The upstream ``Scene.add_entity`` cannot take one: it finds no Genesis solver for a NeDO material, and picks the
    surface defaults of a deformable body from a closed chain of ``isinstance`` checks on the spec. An installed
    scene's ``add_entity`` routes them here.
    """
    if find_nedo_solver(scene) is None:
        gs.raise_exception("No NeDO solver in this scene: call `install_nedo_solver(scene, options)` first.")
    if scene.is_built:
        gs.raise_exception("Entities can be added only before the scene is built.")
    if spec is None:
        if not isinstance(material, _NEDO_MATERIAL_BASES):
            names = [cls.__name__ for cls in (*nedo_materials.NEDO_MATERIALS, nedo_materials.NedoRigid)]
            gs.raise_exception(
                f"`add_nedo_entity` takes a NeDO material ({', '.join(names)}), got {type(material).__name__}."
            )
        if vis_mode is not None:
            refuse_debug_vis_mode(vis_mode, material, solver_name=_SOLVER_NAME)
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

    surface, spec = resolve_hosted_surface(
        scene,
        spec,
        double_sided=isinstance(spec.material, nedo_materials.NedoCloth),
        solver_name=_SOLVER_NAME,
    )
    return scene.sim.add_entity(surface, spec)


def _refuse_genesis_spec_with_nedo_rigid(spec: object) -> None:
    if isinstance(getattr(spec, "material", None), nedo_materials.NedoRigid):
        # A gs.entities.Rigid admits NedoRigid, a gs.materials.Rigid, and would hand it to the RigidSolver.
        gs.raise_exception(
            f"{type(spec).__name__} was given the material NedoRigid, which would make a RigidSolver entity, not a "
            "NeDO body. Pass `NedoRigidSpec(morph=..., material=NedoRigid())`, or `material=NedoRigid()` to "
            "`scene.add_entity`."
        )
