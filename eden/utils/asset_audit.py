"""Physics audit of one entity: build it alone on a ground plane and check what Genesis made of the asset.

``eden audit`` (handler in :mod:`eden.utils.cli.audit`: a task's scene entity, an entity name or an asset file)
calls :func:`audit_entity`. The audit
reads the *built* model, so it sees what the solver will simulate rather than what the asset file says: the
armature Genesis filled in, the masses after scaling, the collision geometry after convexification.

Static checks (one build, no stepping):

- ``collision``: the entity has collision geometry at all.
- ``mass``: every movable link that carries collision geometry has a positive mass, and none is below
  :attr:`AuditThresholds.min_link_mass`.
- ``mass_ratio``: across every DOF-carrying joint between two movable links, the heavier link is at most
  :attr:`AuditThresholds.max_mass_ratio` times the lighter one. Larger ratios make the mass matrix ill-conditioned.
- ``armature``: the hinge and slide DOFs whose armature Genesis filled in from ``default_armature`` because the
  asset authored none (every URDF joint). See ``docs/guides/entities.md``, "Armature defaults and the URDF 0.1 trap".
- ``joint_limits``: hinge and slide DOFs with an empty range; unlimited ones are listed for information.

Dynamic checks:

- ``self_contact``: pairs of links of the entity whose collision shapes touch at its default pose, plus the shape
  pairs Genesis drops from collision for good because they overlap at the asset's zero pose (the candidate pairs a
  second build with ``enable_neutral_collision=True`` keeps and the audited build does not), per link pair.
- ``settle`` (free base): drop the entity from :attr:`AuditThresholds.drop_height` above the plane and simulate.
  Fails on non-finite state, a link faster than the explosion limits, falling through the plane, or ground
  penetration deeper than :attr:`AuditThresholds.max_penetration` over the final
  :attr:`AuditThresholds.rest_window` (the transient on impact is reported, not graded). Still moving at the end, it
  warns only when it jitters in place (net travel under :attr:`AuditThresholds.min_travel_ratio` of the path); a
  steady roll, or an unpowered robot still folding, passes with a note.
- ``hold`` (fixed base): command the default pose with the built PD gains and simulate. Each DOF is graded in its
  own unit: hinges against :attr:`AuditThresholds.max_dof_speed` and :attr:`AuditThresholds.max_hold_drift` (rad),
  slides against :attr:`AuditThresholds.max_dof_linear_speed` and :attr:`AuditThresholds.max_hold_drift_linear`
  (m). Fails on non-finite state or a DOF past its speed limit; warns on one past its drift limit.

The grading is :func:`grade_settle` / :func:`grade_hold`, pure functions of what the run measured
(:class:`SettleRun`, :class:`HoldRun`), so each verdict is testable without staging the physics that produces it.

The scene runs at the physics settings of the ``env_options`` given (a task's, for ``eden audit --task``), else
at :class:`~eden.options.EnvOptions`' defaults, with one env; the report records them under ``physics``.

Build errors are not caught: a non-physical inertia tensor or a URDF ``<inertial><density>`` raises from
Genesis with its own message, which is the finding.
"""

from __future__ import annotations

import math
import os
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from eden.entities.rigid import RigidEntity
    from eden.envs.base import EnvBase
    from eden.options import EnvOptions
    from eden.options.entities import EntityOptions

Status = Literal["pass", "warn", "fail", "skip"]

#: Name the audited entity takes in the scene.
AUDIT_ENTITY_NAME = "asset"

#: Time ``settle`` allows, after the entity first reaches the plane, for the landing to damp out before the graded
#: :attr:`AuditThresholds.rest_window` may begin, in s. An unpowered robot folds and bounces for a few tenths of a
#: second; its overshoot then is not a property of the asset.
LANDING_SECONDS = 0.5

#: Standard gravity, for the fall time of :attr:`AuditThresholds.drop_height`, in m/s^2.
_GRAVITY = 9.81

#: Relative tolerance for "a built armature equals ``default_armature``": the solver stores it in float32.
_ARMATURE_FILL_RTOL = 1e-6

#: Slack under ``ceil`` when counting substeps, so a ratio that is whole up to rounding is not rounded up.
_CEIL_SLACK = 1e-9

#: How many names a check message lists before it says how many more there are.
_MAX_LISTED = 8

#: File suffixes ``eden audit`` loads as a raw asset path: the ones ``Entity`` builds a rigid morph from
#: (``eden/entities/base.py``): URDF, MJCF (``.xml``), USD and the surface meshes of ``MESH_FILE_SUFFIXES``.
#: ``tests/utils/test_asset_audit.py`` pins the mesh part against that constant.
ASSET_FILE_SUFFIXES = (".urdf", ".xml", ".usd", ".usda", ".usdc", ".usdz", ".obj", ".stl", ".ply", ".glb", ".gltf")


@dataclass(frozen=True)
class AuditThresholds:
    """Limits the checks compare against. The defaults suit tabletop objects and robot arms in SI units."""

    #: Seconds simulated by ``settle`` and ``hold``.
    seconds: float = 2.0
    #: Gap between the entity's lowest point and the plane at the start of ``settle``, in m.
    drop_height: float = 0.05
    #: A movable link with collision geometry lighter than this warns, in kg.
    min_link_mass: float = 1e-4
    #: Heavier-to-lighter mass ratio across a DOF joint above which ``mass_ratio`` warns.
    max_mass_ratio: float = 100.0
    #: Deepest ground penetration ``settle`` accepts over the final :attr:`rest_window`, in m.
    max_penetration: float = 0.01
    #: Link linear speed treated as an explosion, in m/s.
    max_link_speed: float = 20.0
    #: Link angular speed treated as an explosion, in rad/s.
    max_link_ang_speed: float = 200.0
    #: Over the last :attr:`rest_window` seconds of ``settle``, link speed below this counts as at rest, in m/s.
    #: A link moving faster that also travels less than :attr:`min_travel_ratio` of its path is jittering.
    rest_speed: float = 0.05
    #: Over the last :attr:`rest_window` seconds of ``settle``, angular speed below this counts as at rest, in rad/s.
    rest_ang_speed: float = 0.5
    #: Length of the window at the end of ``settle`` that must be at rest, in s.
    rest_window: float = 0.25
    #: Over the :attr:`rest_window`, a link still moving whose net displacement is less than this fraction of the path
    #: it covered is jittering in place (warn); a larger fraction is a steady roll or fold (pass, with a note).
    min_travel_ratio: float = 0.25
    #: Largest angle a hinge DOF may drift from its commanded default during ``hold``, in rad.
    max_hold_drift: float = 0.05
    #: Largest distance a slide DOF may drift from its commanded default during ``hold``, in m.
    max_hold_drift_linear: float = 0.005
    #: Hinge DOF speed treated as an explosion during ``hold``, in rad/s.
    max_dof_speed: float = 50.0
    #: Slide DOF speed treated as an explosion during ``hold``, in m/s.
    max_dof_linear_speed: float = 5.0

    def __post_init__(self) -> None:
        not_positive = [f"{f.name}={getattr(self, f.name)!r}" for f in fields(self) if not getattr(self, f.name) > 0.0]
        if not_positive:
            raise ValueError(f"AuditThresholds: every limit must be a positive number; got {', '.join(not_positive)}.")
        if self.seconds < self.min_seconds:
            raise ValueError(
                f"AuditThresholds: seconds={self.seconds!r} is too short to grade settle: the drop from "
                f"drop_height={self.drop_height} m takes {self.fall_seconds:.2f} s, the landing is given "
                f"{LANDING_SECONDS} s to damp, and the graded rest_window={self.rest_window} s must come after both. "
                f"Pass seconds >= {self.min_seconds:.2f} (eden audit --seconds {math.ceil(self.min_seconds * 10) / 10}), "
                "or shorten rest_window."
            )

    @property
    def fall_seconds(self) -> float:
        """Time to fall :attr:`drop_height` from rest, in s."""
        return math.sqrt(2.0 * self.drop_height / _GRAVITY)

    @property
    def min_seconds(self) -> float:
        """Shortest :attr:`seconds` whose graded :attr:`rest_window` starts after the drop and the landing, in s."""
        return self.fall_seconds + LANDING_SECONDS + self.rest_window


@dataclass(frozen=True)
class AuditCheck:
    """The outcome of one check."""

    name: str
    status: Status
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AuditReport:
    """Every check run on one target, in the order they ran."""

    target: str
    checks: tuple[AuditCheck, ...]
    #: The physics settings the audit scene ran at: ``sim_dt``, ``sim_substeps``, ``integrator``.
    physics: dict[str, Any] = field(default_factory=dict)
    #: ``"single_entity"`` for an isolated entity audit, or ``"assembled"`` for a composite rig with welds.
    mode: Literal["single_entity", "assembled"] = "single_entity"
    #: Post-build assembly inventory (parts, DOFs, limits, gains, welds, covers, hashes, exclusions) in assembled mode.
    assembly: dict[str, Any] | None = None

    @property
    def failed(self) -> bool:
        """Whether any check failed."""
        return any(check.status == "fail" for check in self.checks)

    def check(self, name: str) -> AuditCheck:
        """The check called ``name``."""
        for check in self.checks:
            if check.name == name:
                return check
        raise KeyError(f"no audit check named {name!r}; this report has {[c.name for c in self.checks]}")

    def as_dict(self) -> dict[str, Any]:
        """A JSON-serializable form of the report."""
        out: dict[str, Any] = {
            "target": self.target,
            "mode": self.mode,
            "failed": self.failed,
            "physics": dict(self.physics),
            "checks": [asdict(check) for check in self.checks],
        }
        if self.assembly is not None:
            out["assembly"] = self.assembly
        return out

    def to_json(self, path: str) -> None:
        """Write :meth:`as_dict` to ``path`` as indented JSON."""
        import json

        with open(path, "w") as fh:
            json.dump(self.as_dict(), fh, indent=2)

    def render(self) -> str:
        """One line per check, status first, under a header naming the target and the physics."""
        width = max(len(check.name) for check in self.checks)
        physics = ", ".join(f"{key}={value}" for key, value in self.physics.items())
        mode_tag = f" [{self.mode}]" if self.mode != "single_entity" else ""
        lines = [f"Audit of {self.target}{mode_tag}" + (f" ({physics})" if physics else "")]
        lines += [f"  {check.status.upper():<4}  {check.name:<{width}}  {check.message}" for check in self.checks]
        counts = Counter(check.status for check in self.checks)
        lines.append(
            "  "
            + ", ".join(f"{counts[status]} {status}" for status in ("pass", "warn", "fail", "skip") if counts[status])
        )
        return "\n".join(lines)


def check_asset_file(path: str) -> None:
    """Raise unless ``path`` is an existing file with a suffix the entity loader builds (:data:`ASSET_FILE_SUFFIXES`)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"eden audit: no such asset file: {path!r}.")
    if not path.lower().endswith(ASSET_FILE_SUFFIXES):
        raise ValueError(
            f"eden audit: {path!r} is not an asset file Eden loads; expected one of {', '.join(ASSET_FILE_SUFFIXES)}."
        )


def options_for_file(path: str, *, fixed_base: bool | None = None) -> EntityOptions:
    """Entity options that load the asset file at ``path`` as it is, for auditing.

    ``fixed_base`` pins (``True``) or frees (``False``) the base. ``None`` reads an MJCF's own declaration (a
    top-level body with a free joint is free) and frees anything else, so a URDF arm needs ``fixed_base=True``.
    """
    from eden.options.entities import MESH_FILE_SUFFIXES, EntityOptions

    check_asset_file(path)
    if fixed_base is None:
        fixed_base = path.lower().endswith(".xml") and not mjcf_has_free_root(path)
    # A fixed base is what ``hold`` runs on, and it needs the file's PD gains, which load only on an actuated entity.
    # A mesh is one rigid body, so only a description file (URDF, MJCF, USD) can be articulated or actuated.
    articulated = not path.lower().endswith(MESH_FILE_SUFFIXES)
    return EntityOptions(
        file=os.path.abspath(path),
        is_fixed_base=fixed_base,
        is_articulated=articulated,
        is_actuated=articulated and fixed_base,
    )


def mjcf_has_free_root(path: str) -> bool:
    """Whether a top-level body of the MJCF at ``path`` carries a free joint (``<freejoint/>`` or ``type="free"``)."""
    import xml.etree.ElementTree as ET

    worldbody = ET.parse(path).getroot().find("worldbody")
    if worldbody is None:
        return False
    for body in worldbody.findall("body"):
        if body.find("freejoint") is not None:
            return True
        if any(joint.get("type") == "free" for joint in body.findall("joint")):
            return True
    return False


def check_auditable(options, target: str) -> None:
    """Raise unless ``options`` builds one rigid entity: a composite rig or a non-rigid entity cannot be audited."""
    from eden.options.entities import CompositeEntityOptions, EntityOptions, PrimitiveOptions
    from eden.options.materials import RigidMaterialOptions

    if isinstance(options, CompositeEntityOptions):
        parts = ", ".join(repr(type(o).__name__) for o in options.entity_options().values())
        raise TypeError(
            f"eden audit: {target!r} is a composite rig, which builds several entities welded together. "
            f"Pass --assembled to audit the welded assembly, or audit its arm and its gripper / parts separately: "
            f"{parts}."
        )
    if not isinstance(options, (EntityOptions, PrimitiveOptions)):
        raise TypeError(
            f"eden audit: {target!r} is a {type(options).__name__}; only rigid entities (EntityOptions or a "
            "primitive) can be audited."
        )
    material = getattr(options, "material", None)
    if material is not None and not isinstance(material, RigidMaterialOptions):
        raise TypeError(
            f"eden audit: {target!r} uses {type(material).__name__}; the audit scene is a rigid ground plane, so "
            "only entities with a RigidMaterialOptions (or no material) can be audited."
        )


def audit_entity(
    options: EntityOptions,
    *,
    env_options: EnvOptions | None = None,
    target: str | None = None,
    thresholds: AuditThresholds | None = None,
) -> AuditReport:
    """Build ``options`` alone on a ground plane and run every check on it.

    Eden must be initialized (``eden.init()``). ``options`` is not modified. Composite rigs are refused: audit
    the arm and the gripper as separate entities.

    Parameters
    ----------
    options : EntityOptions
        The entity to audit, as a task would declare it.
    env_options : EnvOptions, optional
        The physics to audit under, usually a task's ``config.env_options``: its ``sim_dt``, ``sim_substeps``,
        integrator and solver settings apply, with one env, no CUDA graph and no gradients. Defaults to
        ``EnvOptions()``.
    target : str, optional
        Label for the report. Defaults to the options class name.
    thresholds : AuditThresholds, optional
        Limits for the checks. Defaults to :class:`AuditThresholds`.

    Returns
    -------
    AuditReport
        One :class:`AuditCheck` per check, in the order they ran.
    """
    thresholds = thresholds or AuditThresholds()
    target = target or type(options).__name__
    check_auditable(options, target)

    def build_probe() -> EnvBase:
        """The same scene with ``enable_neutral_collision=True``, for ``self_contact``."""
        return _build_audit_env(options.model_copy(deep=True), env_options, enable_neutral_collision=True)

    env = _build_audit_env(options.model_copy(deep=True), env_options)
    try:
        checks = _run_checks(env, options, thresholds, build_probe)
        physics = {
            "sim_dt": env.env_options.sim_dt,
            "sim_substeps": env.env_options.sim_substeps,
            "integrator": env.env_options.integrator,
        }
    finally:
        env.destroy()
    return AuditReport(target=target, checks=tuple(checks), physics=physics)


def _run_checks(
    env: EnvBase, options, thresholds: AuditThresholds, build_probe: Callable[[], EnvBase]
) -> list[AuditCheck]:
    entity = env.entities[AUDIT_ENTITY_NAME]
    checks = [
        _check_collision(entity),
        _check_mass(entity, thresholds),
        _check_mass_ratio(entity, thresholds),
        _check_armature(entity, options),
        _check_joint_limits(entity),
        _check_self_contact(env, entity, build_probe),
    ]
    if entity.has_immobile_base:
        checks.append(AuditCheck("settle", "skip", "fixed base: nothing to drop"))
        checks.append(_check_hold(env, entity, thresholds))
        return checks
    if entity.geoms:
        checks.append(_check_settle(env, entity, thresholds))
    else:
        checks.append(AuditCheck("settle", "skip", "no collision geometry to land on (see collision)"))
    hint = " (pass --fixed-base to run it on an arm)" if _rotor_joints(entity) else ""
    checks.append(AuditCheck("hold", "skip", f"free base: holding a pose needs a fixed base{hint}"))
    return checks


# --- scene ----------------------------------------------------------------------------------------


def _build_audit_env(
    options, env_options: EnvOptions | None = None, *, enable_neutral_collision: bool = False
) -> EnvBase:
    """One env, a ground plane and the entity, at ``env_options``' physics and the substep a closed-loop gripper needs.

    ``enable_neutral_collision=True`` keeps the self-collision pairs that overlap at the zero pose; otherwise the
    setting of ``env_options`` stands.
    """
    from eden.envs.base import EnvBase
    from eden.options import EnvOptions, SceneOptions
    from eden.options.entities import PlaneOptions

    # One env on whatever backend Eden was initialized with: a captured CUDA graph or gradients serve training only.
    update: dict[str, Any] = {"num_envs": 1, "cuda_graph_options": None, "requires_grad": False}
    if enable_neutral_collision:
        update["enable_neutral_collision"] = True
    # Through validation, so an override that a field refuses raises here rather than deep in the build.
    base = env_options or EnvOptions()
    env_options = type(base).model_validate({**base.model_dump(), **update})
    max_substep_dt = getattr(options, "max_substep_dt", None)  # a closed-loop gripper's, on its options class
    if max_substep_dt is not None:
        needed = math.ceil(env_options.sim_dt / max_substep_dt - _CEIL_SLACK)
        env_options.sim_substeps = max(env_options.sim_substeps, needed)
    env = EnvBase(
        env_options=env_options,
        scene_options=SceneOptions(plane=PlaneOptions(), **{AUDIT_ENTITY_NAME: options}),
        show_viewer=False,
    )
    env.build()
    env.reset()
    return env


def _rotor_joints(entity: RigidEntity) -> list:
    """The entity's hinge and slide joints, in Genesis' joint order."""
    import genesis as gs

    return [joint for joint in entity.joints if joint.type in (gs.JOINT_TYPE.REVOLUTE, gs.JOINT_TYPE.PRISMATIC)]


def _rotors(entity: RigidEntity) -> tuple[list[int], list[str], list[bool]]:
    """The hinge and slide DOFs, one per joint: local DOF index, joint name, and whether it slides."""
    import genesis as gs

    joints = _rotor_joints(entity)
    return (
        [joint.dofs_idx_local[0] for joint in joints],
        [joint.name for joint in joints],
        [joint.type == gs.JOINT_TYPE.PRISMATIC for joint in joints],
    )


def _steps(env: EnvBase, seconds: float) -> int:
    return max(1, math.ceil(seconds / env.scene.dt))


def _names(items, limit: int = _MAX_LISTED) -> str:
    items = list(items)
    shown = ", ".join(str(item) for item in items[:limit])
    return shown + (f", ... ({len(items) - limit} more)" if len(items) > limit else "")


# --- static checks --------------------------------------------------------------------------------


def _check_collision(entity: RigidEntity) -> AuditCheck:
    n_geoms = len(entity.geoms)
    if n_geoms == 0:
        return AuditCheck(
            "collision",
            "fail",
            "no collision geometry: the entity passes through the ground and everything else. Check that the "
            "asset declares collision shapes and that the options do not set collision=False.",
        )
    return AuditCheck(
        "collision", "pass", f"{n_geoms} collision geoms on {entity.num_links} links", {"n_geoms": n_geoms}
    )


def _check_mass(entity: RigidEntity, thresholds: AuditThresholds) -> AuditCheck:
    masses = entity.get_links_inertial_mass()[0].tolist()
    movable = [(link.name, m) for link, m in zip(entity.links, masses) if not link.is_fixed and len(link.geoms) > 0]
    massless = [name for name, m in movable if m <= 0.0]
    light = [f"{name} ({m:.2e} kg)" for name, m in movable if 0.0 < m < thresholds.min_link_mass]
    details = {"total_mass": sum(masses), "links": dict(zip((link.name for link in entity.links), masses))}
    if massless:
        return AuditCheck(
            "mass",
            "fail",
            f"movable links with collision geometry and no mass: {_names(massless)}. Give them a <mass> in the "
            "asset, or set recompute_inertia=True to derive it from the collision geometry.",
            details,
        )
    if light:
        return AuditCheck(
            "mass",
            "warn",
            f"links lighter than {thresholds.min_link_mass} kg, which stiff contacts can destabilize: {_names(light)}",
            details,
        )
    return AuditCheck("mass", "pass", f"total {sum(masses):.4g} kg over {entity.num_links} links", details)


def _check_mass_ratio(entity: RigidEntity, thresholds: AuditThresholds) -> AuditCheck:
    masses = entity.get_links_inertial_mass()[0].tolist()
    offset = entity.link_start
    pairs = []
    for link in entity.links:
        parent = link.parent_idx - offset
        if parent < 0 or link.n_dofs == 0 or entity.links[parent].is_fixed:
            continue
        lo, hi = sorted((masses[link.idx_local], masses[parent]))
        if lo > 0.0:
            pairs.append((hi / lo, entity.links[parent].name, link.name))
    if not pairs:
        return AuditCheck("mass_ratio", "skip", "no DOF joint between two movable links")
    worst = max(pairs)
    over = [
        f"{parent}/{child} ({ratio:.0f}x)"
        for ratio, parent, child in sorted(pairs, reverse=True)
        if ratio > thresholds.max_mass_ratio
    ]
    details = {"worst_ratio": worst[0], "worst_pair": [worst[1], worst[2]]}
    if over:
        return AuditCheck(
            "mass_ratio",
            "warn",
            f"mass ratio across a joint above {thresholds.max_mass_ratio:.0f}x, which slows convergence and can "
            f"jitter: {_names(over)}",
            details,
        )
    return AuditCheck("mass_ratio", "pass", f"largest ratio {worst[0]:.1f}x ({worst[1]}/{worst[2]})", details)


def _configured_joint_names(entity: RigidEntity, patterns) -> set[str]:
    """The joint names ``patterns`` (DOF-name keys, as the entity options take them) select among all joints."""
    from eden.utils.string import resolve_matching_names

    if not patterns:
        return set()
    names = entity.joints_name
    _, matched = resolve_matching_names(list(patterns), names, literal_names=names)
    return set(matched)


def _check_armature(entity: RigidEntity, options) -> AuditCheck:
    """Name the hinge/slide DOFs whose armature came from ``default_armature`` rather than the asset or the options.

    The options set armature through ``default_dofs_armature`` and through every ``dofs_spec`` actuator spec (its
    ``ARMATURE()``); a DOF either selects is configured, whatever value it carries.
    """
    default = getattr(options, "default_armature", None)
    joints = _rotor_joints(entity)
    if not joints:
        return AuditCheck("armature", "skip", "no hinge or slide joints")
    built = entity.get_dofs_armature([joint.dofs_idx_local[0] for joint in joints])[0].tolist()
    configured = _configured_joint_names(entity, getattr(options, "default_dofs_armature", {}) or {})
    configured |= _configured_joint_names(entity, getattr(entity, "dofs_spec", {}) or {})
    filled = [
        joint.name
        for joint, value in zip(joints, built)
        if joint.name not in configured
        and not joint.desc.dofs_armature.any()
        and default
        and math.isclose(value, default, rel_tol=_ARMATURE_FILL_RTOL)
    ]
    details = {"armature": {joint.name: value for joint, value in zip(joints, built)}, "filled": filled}
    if filled:
        return AuditCheck(
            "armature",
            "warn",
            f"{len(filled)} of {len(joints)} DOFs carry the default_armature={default} Genesis fills in when the "
            f"asset authors none: {_names(filled)}. Set default_dofs_armature from the source asset or datasheet, "
            "or default_armature=0.0 (docs/guides/entities.md, 'Armature defaults and the URDF 0.1 trap').",
            details,
        )
    return AuditCheck("armature", "pass", f"{len(joints)} DOFs, armature from the asset or the options", details)


def _check_joint_limits(entity: RigidEntity) -> AuditCheck:
    dofs, names, _ = _rotors(entity)
    if not dofs:
        return AuditCheck("joint_limits", "skip", "no hinge or slide joints")
    lower, upper = (bound[0].tolist() for bound in entity.get_dofs_limit(dofs))
    empty = [f"{n} [{lo:.3g}, {hi:.3g}]" for n, lo, hi in zip(names, lower, upper) if lo >= hi]
    unlimited = [n for n, lo, hi in zip(names, lower, upper) if math.isinf(lo) or math.isinf(hi)]
    details = {"limits": {n: [lo, hi] for n, lo, hi in zip(names, lower, upper)}, "unlimited": unlimited}
    if empty:
        return AuditCheck(
            "joint_limits",
            "warn",
            f"DOFs whose range is empty, so they cannot move: {_names(empty)}. A fixed joint authored as a hinge "
            "should be a fixed joint.",
            details,
        )
    note = f"; unlimited: {_names(unlimited)}" if unlimited else ""
    return AuditCheck("joint_limits", "pass", f"{len(dofs)} DOFs with a non-empty range{note}", details)


# --- dynamic checks -------------------------------------------------------------------------------


def _link_pair(env: EnvBase, entity: RigidEntity, geom_a: int, geom_b: int) -> tuple[str, str] | None:
    """The sorted link names of two scene-global geoms, if both are on different links of ``entity``; else ``None``."""
    geoms = env.rigid_solver.geoms
    link_a, link_b = geoms[geom_a].link, geoms[geom_b].link
    start, end = entity.link_start, entity.link_end
    if link_a.idx == link_b.idx or not (start <= link_a.idx < end and start <= link_b.idx < end):
        return None
    return tuple(sorted((link_a.name, link_b.name)))


def _collision_pairs(env: EnvBase):
    """The scene's collision candidate geom pairs, after Genesis' adjacency and neutral-overlap filters.

    Genesis keeps them only in the private ``Collider._valid_geom_pairs``; it logs, but does not store, the
    pairs it dropped. ``tests/utils/test_asset_audit.py`` pins the attribute.
    """
    return env.rigid_solver.collider._valid_geom_pairs


def _check_self_contact(env: EnvBase, entity: RigidEntity, build_probe: Callable[[], EnvBase]) -> AuditCheck:
    """Link pairs touching at the default pose, and the shape pairs Genesis dropped from collision at build.

    Genesis drops, for good, every self-collision shape pair it finds overlapping at the asset's zero pose
    (``EnvOptions.enable_neutral_collision=False``, the default): those shapes pass through each other in every task
    that keeps the default. The neutral filter is the only difference between ``env`` and the probe that
    ``build_probe`` returns, and both number their geoms alike, so the candidate pairs only the probe keeps are
    exactly the dropped ones. They are reported per link pair, as dropped of all candidate shape pairs.
    """
    if entity.num_links < 2:
        return AuditCheck("self_contact", "skip", "single link")
    env.reset()
    pairs = entity.detect_collision(envs_idx=[0])[0]
    valid = (pairs[:, 0] >= 0) & (pairs[:, 1] >= 0)
    live = sorted({pair for a, b in pairs[valid].tolist() if (pair := _link_pair(env, entity, a, b)) is not None})
    probe = build_probe()
    try:
        if len(probe.rigid_solver.geoms) != len(env.rigid_solver.geoms):
            raise RuntimeError(
                f"eden audit: the probe build has {len(probe.rigid_solver.geoms)} geoms and the audited build "
                f"{len(env.rigid_solver.geoms)}; their collision pairs cannot be compared. This is a bug in the audit."
            )
        candidates = {tuple(pair) for pair in _collision_pairs(probe).tolist()}
    finally:
        probe.destroy()
    kept = {tuple(pair) for pair in _collision_pairs(env).tolist()}
    total, dropped = Counter(), Counter()
    for geom_a, geom_b in candidates:
        if (pair := _link_pair(env, entity, geom_a, geom_b)) is not None:
            total[pair] += 1
            if (geom_a, geom_b) not in kept:
                dropped[pair] += 1
    dropped = {f"{a}/{b}": [n, total[(a, b)]] for (a, b), n in sorted(dropped.items())}

    details = {"pairs": [f"{a}/{b}" for a, b in live], "dropped_pairs": dropped}
    note = ""
    if dropped:
        described = (f"{pair} ({n} of {of} shape pairs)" for pair, (n, of) in dropped.items())
        note = (
            f" Genesis also dropped shape pairs that overlap at the asset's zero pose, so those shapes never "
            f"collide: {_names(described)} (EnvOptions.enable_neutral_collision=True keeps them)."
        )
    if live:
        return AuditCheck(
            "self_contact",
            "warn",
            f"links in contact at the default pose: {_names(details['pairs'])}. Overlapping collision "
            f"shapes push the joints apart every step; trim the shapes or move the default pose.{note}",
            details,
        )
    return AuditCheck("self_contact", "pass", f"no link touches another at the default pose.{note}", details)


def _check_settle(env: EnvBase, entity: RigidEntity, thresholds: AuditThresholds) -> AuditCheck:
    """Drop the free entity onto the plane and watch it come to rest.

    Every per-step reading stays on the device and reaches the host once, after the run: the contacts are read
    padded, so not even their count is synced.
    """
    import torch

    env.reset()
    lowest = float(entity.get_AABB()[0, 0, 2])
    pos = entity.get_pos().clone()
    pos[:, 2] += thresholds.drop_height - lowest
    entity.set_pos(pos)
    entity.zero_all_dofs_velocity()

    plane = env.entities["plane"]
    n_steps = _steps(env, thresholds.seconds)
    rest_steps = min(n_steps, _steps(env, thresholds.rest_window))
    lin, ang, depth = (torch.empty(n_steps, device=env.device) for _ in range(3))
    finite = torch.empty(n_steps, dtype=torch.bool, device=env.device)
    rest_pos = torch.empty(rest_steps, entity.num_links, 3, device=env.device)  # link positions over the window
    for step in range(n_steps):
        env.scene.step()
        lin[step] = entity.get_links_vel()[0].norm(dim=-1).max()
        ang[step] = entity.get_links_ang()[0].norm(dim=-1).max()
        links_pos = entity.get_links_pos()[0]
        finite[step] = torch.isfinite(links_pos).all()
        # Padded: a fixed-size buffer, invalid slots zeroed, so its size is known without a sync.
        contacts = entity.get_contacts(with_entity=plane, is_padded=True)
        penetration = contacts["penetration"][0] * contacts["valid_mask"][0]
        depth[step] = penetration.amax() if penetration.numel() else 0.0
        if step >= n_steps - rest_steps:
            rest_pos[step - (n_steps - rest_steps)] = links_pos
    top = float(entity.get_AABB()[0, 1, 2])
    env.reset()

    # Over the rest window, per link: the path covered and the net displacement.
    path = rest_pos.diff(dim=0).norm(dim=-1).sum(dim=0).cpu()
    travel = (rest_pos[-1] - rest_pos[0]).norm(dim=-1).cpu()
    # One host transfer for the per-step readings.
    lin, ang, depth, finite = (t.cpu() for t in (lin, ang, depth, finite))
    non_finite = (~finite).nonzero()
    tail = slice(n_steps - rest_steps, n_steps)
    mover = int(path.argmax())  # the link that covered the longest path over the window
    run = SettleRun(
        # A reading follows its step, so step index i is the state after i + 1 steps.
        first_non_finite_s=(int(non_finite[0]) + 1) * env.scene.dt if len(non_finite) else None,
        top_z=top,
        max_speed=float(lin.max()),
        max_ang_speed=float(ang.max()),
        peak_penetration=float(depth.max()),
        rest_penetration=float(depth[tail].max()),
        tail_speed=float(lin[tail].max()),
        tail_ang_speed=float(ang[tail].max()),
        travel_ratio=float(travel[mover] / path[mover]) if float(path[mover]) > 0.0 else 1.0,
    )
    return grade_settle(run, thresholds)


@dataclass(frozen=True)
class SettleRun:
    """What ``settle`` measured, in SI units: everything :func:`grade_settle` decides on."""

    #: Sim time of the first step with a non-finite link position, or ``None``.
    first_non_finite_s: float | None
    #: Highest point of the entity at the end, in m; below zero, it fell through the plane.
    top_z: float
    max_speed: float
    max_ang_speed: float
    peak_penetration: float
    #: Deepest ground penetration over the rest window.
    rest_penetration: float
    #: Fastest link speed over the rest window.
    tail_speed: float
    tail_ang_speed: float
    #: Over the rest window, the net displacement of the link that moved furthest, over the path it covered.
    travel_ratio: float


def grade_settle(run: SettleRun, thresholds: AuditThresholds) -> AuditCheck:
    """The ``settle`` verdict for the measurements ``run``; its details are ``run``'s fields and ``seconds``."""
    if run.first_non_finite_s is not None:
        return AuditCheck("settle", "fail", f"state became non-finite at {run.first_non_finite_s:.3f} s")
    details = {"seconds": thresholds.seconds, **asdict(run)}
    if run.top_z < 0.0:
        return AuditCheck("settle", "fail", "fell through the ground plane", details)
    if run.max_speed > thresholds.max_link_speed or run.max_ang_speed > thresholds.max_link_ang_speed:
        return AuditCheck(
            "settle",
            "fail",
            f"exploded: peak link speed {run.max_speed:.3g} m/s, {run.max_ang_speed:.3g} rad/s (limits "
            f"{thresholds.max_link_speed} m/s, {thresholds.max_link_ang_speed} rad/s). Check mass, inertia and "
            "the collision shapes for overlaps.",
            details,
        )
    if run.rest_penetration > thresholds.max_penetration:
        return AuditCheck(
            "settle",
            "fail",
            f"rests {run.rest_penetration * 1000:.1f} mm deep in the ground over the last {thresholds.rest_window} s "
            f"(limit {thresholds.max_penetration * 1000:.0f} mm). Thin or concave collision shapes, or a very heavy "
            "body on soft contacts, do this.",
            details,
        )
    depth = f"{run.rest_penetration * 1000:.1f} mm deep"
    impact = f"(peak {run.max_speed:.2f} m/s and {run.peak_penetration * 1000:.1f} mm on impact)"
    moving = run.tail_speed > thresholds.rest_speed or run.tail_ang_speed > thresholds.rest_ang_speed
    if moving and run.travel_ratio < thresholds.min_travel_ratio:
        return AuditCheck(
            "settle",
            "warn",
            f"jitters in place after {thresholds.seconds} s: {run.tail_speed:.3g} m/s, {run.tail_ang_speed:.3g} rad/s "
            f"over the last {thresholds.rest_window} s while its fastest link gets only {run.travel_ratio:.0%} as far "
            "as it moves. That points at contacts or inertia: overlapping or thin collision shapes, a tiny link mass.",
            details,
        )
    if moving:
        return AuditCheck(
            "settle",
            "pass",
            f"still moving steadily after {thresholds.seconds} s ({run.tail_speed:.3g} m/s, {run.travel_ratio:.0%} of "
            f"its path is net travel): rolling, or an unpowered robot still folding, not jitter. {depth} {impact}",
            details,
        )
    return AuditCheck("settle", "pass", f"at rest after {thresholds.seconds} s, {depth} {impact}", details)


def _check_hold(env: EnvBase, entity: RigidEntity, thresholds: AuditThresholds) -> AuditCheck:
    """Command the default pose with the built PD gains and measure how far each DOF drifts.

    Hinge DOFs are graded in radians and slide DOFs in metres, each against its own limits. Readings stay on the
    device until the run ends.
    """
    import torch

    dofs, names, linear = _rotors(entity)
    if not dofs:
        return AuditCheck("hold", "skip", "no hinge or slide joints")
    env.reset()
    kp = entity.get_dofs_kp(dofs)[0].tolist()
    driven = [i for i, gain in enumerate(kp) if gain > 0.0]
    if not driven:
        return AuditCheck(
            "hold",
            "skip",
            "every DOF has kp = 0, so nothing holds a pose. Set default_dofs_kp / default_dofs_kd to audit the gains.",
        )
    dofs, names, linear = [dofs[i] for i in driven], [names[i] for i in driven], [linear[i] for i in driven]
    target = entity.get_dofs_pos(dofs).clone()
    entity.control_dofs_pos(target, dofs)

    max_drift = torch.zeros(len(dofs), device=target.device)
    max_speed = torch.zeros(len(dofs), device=target.device)
    finite = torch.ones((), dtype=torch.bool, device=target.device)
    for _ in range(_steps(env, thresholds.seconds)):
        env.scene.step()
        pos, vel = entity.get_dofs_pos(dofs)[0], entity.get_dofs_vel(dofs)[0]
        finite &= torch.isfinite(pos).all() & torch.isfinite(vel).all()
        max_drift = torch.maximum(max_drift, (pos - target[0]).abs())
        max_speed = torch.maximum(max_speed, vel.abs())
    env.reset()

    run = HoldRun(
        finite=bool(finite),
        drift=dict(zip(names, max_drift.tolist())),
        speed=dict(zip(names, max_speed.tolist())),
        linear=frozenset(n for n, is_linear in zip(names, linear) if is_linear),
    )
    return grade_hold(run, thresholds)


@dataclass(frozen=True)
class HoldRun:
    """What ``hold`` measured for each driven DOF: everything :func:`grade_hold` decides on."""

    #: Whether every position and velocity stayed finite.
    finite: bool
    #: Largest distance from the commanded default, per DOF name: rad for a hinge, m for a slide.
    drift: dict[str, float]
    #: Largest speed, per DOF name: rad/s for a hinge, m/s for a slide.
    speed: dict[str, float]
    #: The names of the slide DOFs; every other DOF is a hinge.
    linear: frozenset[str] = frozenset()


def grade_hold(run: HoldRun, thresholds: AuditThresholds) -> AuditCheck:
    """The ``hold`` verdict for the measurements ``run``, each DOF against the limits of its own unit."""
    if not run.finite:
        return AuditCheck(
            "hold", "fail", f"state became non-finite while holding the default pose for {thresholds.seconds} s"
        )
    names, drift, speed = list(run.drift), run.drift, run.speed
    details = {"seconds": thresholds.seconds, "drift": drift, "speed": speed, "linear_dofs": sorted(run.linear)}
    unit = {
        n: ("m", thresholds.max_hold_drift_linear, thresholds.max_dof_linear_speed)
        if n in run.linear
        else ("rad", thresholds.max_hold_drift, thresholds.max_dof_speed)
        for n in names
    }
    exploded = [f"{n} ({speed[n]:.3g} {unit[n][0]}/s)" for n in names if speed[n] > unit[n][2]]
    if exploded:
        return AuditCheck(
            "hold",
            "fail",
            f"exploded while holding its default pose: {_names(exploded)} (limits {thresholds.max_dof_speed} rad/s, "
            f"{thresholds.max_dof_linear_speed} m/s). Check armature, kd and the inertia of the distal links.",
            details,
        )
    drifting = [
        f"{n} ({drift[n]:.3g} {unit[n][0]})"
        for n in sorted(names, key=lambda n: -drift[n] / unit[n][1])
        if drift[n] > unit[n][1]
    ]
    if drifting:
        return AuditCheck(
            "hold",
            "warn",
            f"DOFs drift from the commanded default pose by more than {thresholds.max_hold_drift} rad "
            f"(hinges) or {thresholds.max_hold_drift_linear} m (slides): {_names(drifting)}. The gains do not hold "
            "the arm against gravity, or the default pose sits on a joint limit.",
            details,
        )
    worst = max(names, key=lambda n: drift[n] / unit[n][1])
    return AuditCheck(
        "hold",
        "pass",
        f"{len(names)} DOFs held for {thresholds.seconds} s, worst {worst} within {drift[worst]:.2g} {unit[worst][0]}",
        details,
    )


# --- assembled composite audit --------------------------------------------------------------------


def _file_sha256(path: str | None) -> str | None:
    """Return the hex SHA-256 digest of ``path`` if it is a readable file, else ``None``."""
    import hashlib

    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_options_source_file(options) -> str | None:
    """Best-effort local path of ``options.file`` for hashing and XML inspection."""
    file_attr = getattr(options, "file", None)
    if not file_attr:
        return None
    if os.path.isfile(file_attr):
        return os.path.abspath(file_attr)
    fetch = getattr(options, "fetch_asset", None)
    if callable(fetch):
        try:
            return fetch(file_attr)
        except OSError:
            return None
    return None


def _mjcf_excluded_pairs(path: str | None) -> list[list[str]]:
    """Return ``[body1, body2]`` contact excludes declared in an MJCF file (empty for non-MJCF)."""
    import xml.etree.ElementTree as ET

    if not path or not path.lower().endswith(".xml") or not os.path.isfile(path):
        return []
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError):
        return []
    pairs: list[list[str]] = []
    for exclude in root.findall(".//contact/exclude"):
        b1, b2 = exclude.get("body1"), exclude.get("body2")
        if b1 and b2:
            pairs.append([b1, b2])
    return pairs


def _infer_side(text: str) -> Literal["left", "right"] | None:
    """Infer left/right chirality from an entity, link, or asset name when unambiguous."""
    lower = text.lower()
    tokens = [t for t in lower.replace("-", "_").replace(".", "_").split("_") if t]
    has_left = "left" in tokens or lower.startswith("l_") or "_l_" in lower or lower.endswith("_l")
    has_right = "right" in tokens or lower.startswith("r_") or "_r_" in lower or lower.endswith("_r")
    if has_left and not has_right:
        return "left"
    if has_right and not has_left:
        return "right"
    return None


def _inspect_built_part(
    name: str,
    entity: RigidEntity,
    options,
    thresholds: AuditThresholds,
) -> dict[str, Any]:
    """Collect post-build joints, limits, gains, cover meshes, inertial fallbacks, hashes, and exclusions."""
    dofs, dof_names, _ = _rotors(entity)
    limits_dict: dict[str, list[float]] = {}
    kp_dict: dict[str, float] = {}
    kd_dict: dict[str, float] = {}
    armature_dict: dict[str, float] = {}

    if dofs:
        low_t, high_t = entity.get_dofs_limit(dofs)
        lows = low_t.tolist() if low_t.ndim == 1 else low_t[0].tolist()
        highs = high_t.tolist() if high_t.ndim == 1 else high_t[0].tolist()
        kps = entity.get_dofs_kp(dofs)[0].tolist()
        kds = entity.get_dofs_kd(dofs)[0].tolist()
        arms = entity.get_dofs_armature(dofs)[0].tolist()
        for jname, lo, hi, kp, kd, arm in zip(dof_names, lows, highs, kps, kds, arms):
            limits_dict[jname] = [float(lo), float(hi)]
            kp_dict[jname] = float(kp)
            kd_dict[jname] = float(kd)
            armature_dict[jname] = float(arm)

    masses = entity.get_links_inertial_mass()[0].tolist()
    link_names = [link.name for link in entity.links]
    cover_links: list[dict[str, Any]] = []
    inertial_fallbacks: list[str] = []
    for link, mass in zip(entity.links, masses):
        n_col = len(link.geoms)
        n_vis = len(getattr(link, "vgeoms", ()))
        if "cover" in link.name.lower():
            cover_links.append({"link": link.name, "collision_geoms": n_col, "visual_geoms": n_vis})
        if not link.is_fixed and n_col > 0 and mass < thresholds.min_link_mass:
            inertial_fallbacks.append(f"{link.name} (mass={mass:.3e} kg)")

    armature_check = _check_armature(entity, options)
    filled_armature = list(armature_check.details.get("filled", [])) if armature_check.details else []

    source_path = _resolve_options_source_file(options)
    return {
        "name": name,
        "options_class": type(options).__name__,
        "source_file": getattr(options, "file", None),
        "source_sha256": _file_sha256(source_path),
        "dof_count": len(dof_names),
        "dof_names": dof_names,
        "limits": limits_dict,
        "kp": kp_dict,
        "kd": kd_dict,
        "armature": armature_dict,
        "link_count": len(link_names),
        "link_names": link_names,
        "cover_meshes": cover_links,
        "inertial_fallbacks": {
            "low_mass_links": inertial_fallbacks,
            "default_armature_filled_dofs": filled_armature,
        },
        "excluded_contact_pairs": _mjcf_excluded_pairs(source_path),
    }


def _check_assembly_welds(
    env: EnvBase,
    attachments: dict[str, tuple],
    parts_options: dict[str, Any],
) -> tuple[AuditCheck, list[dict[str, Any]]]:
    """Validate every composite weld: link resolution, chirality/mount matching, and attachment frame."""
    import torch

    weld_records: list[dict[str, Any]] = []
    errors: list[str] = []

    for child_name, spec in attachments.items():
        parent_name = spec[0]
        parent_link_name = spec[1]
        attach_offset = list(spec[2]) if len(spec) > 2 else None
        attach_quat = list(spec[3]) if len(spec) > 3 else None

        parent_ent = env.entities.get(parent_name)
        child_ent = env.entities.get(child_name)
        rec: dict[str, Any] = {
            "child_entity": child_name,
            "parent_entity": parent_name,
            "parent_link": parent_link_name,
            "attach_offset": attach_offset,
            "attach_quat": attach_quat,
            "status": "ok",
        }
        if parent_ent is None or child_ent is None:
            rec["status"] = "missing_entity"
            errors.append(f"weld {child_name} -> {parent_name}:{parent_link_name} references missing entity")
            weld_records.append(rec)
            continue

        parent_links = {link.name: link for link in parent_ent.links}
        if parent_link_name not in parent_links:
            rec["status"] = "missing_parent_link"
            errors.append(f"weld {child_name}: parent {parent_name!r} has no link {parent_link_name!r}")
            weld_records.append(rec)
            continue

        # Check left/right mount swap between child entity / options / root link and parent mount link.
        parent_side = _infer_side(parent_link_name)
        child_opts = parts_options.get(child_name)
        child_root_name = child_ent.links[0].name if child_ent.links else ""
        child_sides = {
            s
            for s in (
                _infer_side(child_name),
                _infer_side(type(child_opts).__name__) if child_opts is not None else None,
                _infer_side(child_root_name),
            )
            if s is not None
        }
        if parent_side is not None and child_sides and (len(child_sides) > 1 or parent_side not in child_sides):
            rec["status"] = "swapped_mount"
            rec["parent_side"] = parent_side
            rec["child_sides"] = sorted(child_sides)
            errors.append(
                f"swapped mount: {child_name!r} (sides={sorted(child_sides)}, root={child_root_name!r}) "
                f"is welded to {parent_name}:{parent_link_name!r} (side={parent_side!r})"
            )

        parent_link = parent_links[parent_link_name]
        p_pos = parent_ent.get_links_pos([parent_link.idx_local])[0, 0]
        c_pos = child_ent.get_pos(relative=True)[0]
        rec["child_root_link"] = child_root_name
        rec["mount_distance_m"] = float(torch.linalg.norm(c_pos - p_pos).item())
        weld_records.append(rec)

    if errors:
        return (
            AuditCheck(
                "assembly_welds",
                "fail",
                f"{len(errors)} weld mismatch(es): {'; '.join(errors)}",
                {"welds": weld_records},
            ),
            weld_records,
        )
    return (
        AuditCheck(
            "assembly_welds",
            "pass",
            f"{len(weld_records)} weld(s) verified across assembled parts",
            {"welds": weld_records},
        ),
        weld_records,
    )


def _check_assembly_covers(
    env: EnvBase,
    expected_covers: dict[str, list[str]] | None = None,
) -> AuditCheck:
    """Verify cover links/meshes exist with geometry on the built assembly."""
    missing: list[str] = []
    empty_covers: list[str] = []
    present: dict[str, list[str]] = {}

    for part_name, entity in env.entities.items():
        if part_name == "plane":
            continue
        link_map = {link.name: link for link in entity.links}
        found_covers = [link.name for link in entity.links if "cover" in link.name.lower()]
        present[part_name] = found_covers
        for link_name in found_covers:
            link = link_map[link_name]
            if len(link.geoms) == 0 and len(getattr(link, "vgeoms", ())) == 0:
                empty_covers.append(f"{part_name}:{link_name}")

        if expected_covers and part_name in expected_covers:
            for req_cover in expected_covers[part_name]:
                if req_cover not in link_map:
                    missing.append(f"{part_name}:{req_cover}")
                else:
                    link = link_map[req_cover]
                    tag = f"{part_name}:{req_cover}"
                    if len(link.geoms) == 0 and len(getattr(link, "vgeoms", ())) == 0 and tag not in empty_covers:
                        empty_covers.append(tag)

    if expected_covers:
        for part_name, req_covers in expected_covers.items():
            if part_name not in env.entities:
                for req_cover in req_covers:
                    missing.append(f"{part_name}:{req_cover}")

    problems = [*(f"missing {m}" for m in missing), *(f"no geometry on {e}" for e in empty_covers)]
    details = {"present_cover_links": present, "missing": missing, "empty": empty_covers}
    if problems:
        return AuditCheck(
            "assembly_covers",
            "fail",
            f"cover mesh mismatch: {', '.join(problems)}",
            details,
        )
    total = sum(len(v) for v in present.values())
    return AuditCheck(
        "assembly_covers",
        "pass",
        f"{total} cover link(s) verified with geometry" if total else "no missing or empty cover links",
        details,
    )


def _build_composite_audit_env(
    composite,
    env_options: EnvOptions | None = None,
    *,
    enable_neutral_collision: bool = False,
) -> EnvBase:
    """Build one env with a ground plane and the expanded composite rig (including all its welds)."""
    from eden.envs.base import EnvBase
    from eden.options import EnvOptions, SceneOptions
    from eden.options.entities import PlaneOptions

    update: dict[str, Any] = {"num_envs": 1, "cuda_graph_options": None, "requires_grad": False}
    if enable_neutral_collision:
        update["enable_neutral_collision"] = True
    base = env_options or EnvOptions()
    resolved_env_opts = type(base).model_validate({**base.model_dump(), **update})

    for _, part_opts in composite.entity_parts():
        max_substep_dt = getattr(part_opts, "max_substep_dt", None)
        if max_substep_dt is not None:
            needed = math.ceil(resolved_env_opts.sim_dt / max_substep_dt - _CEIL_SLACK)
            resolved_env_opts.sim_substeps = max(resolved_env_opts.sim_substeps, needed)

    primary_name = composite.entity_parts()[0][0]
    env = EnvBase(
        env_options=resolved_env_opts,
        scene_options=SceneOptions(plane=PlaneOptions(), **{primary_name: composite.model_copy(deep=True)}),
        show_viewer=False,
    )
    env.build()
    env.reset()
    return env


def _check_assembly_hold(
    env: EnvBase,
    parts_options: dict[str, Any],
    thresholds: AuditThresholds,
) -> AuditCheck:
    """Command every assembled part's driven DOFs to hold default pose and grade drift/speed across all parts."""
    import torch

    env.reset()
    tracked: list[tuple[str, RigidEntity, list[int], list[str], list[bool], torch.Tensor]] = []
    for part_name in parts_options:
        entity = env.entities[part_name]
        dofs, names, linear = _rotors(entity)
        if not dofs:
            continue
        kp = entity.get_dofs_kp(dofs)[0].tolist()
        driven = [i for i, gain in enumerate(kp) if gain > 0.0]
        if not driven:
            continue
        d_dofs = [dofs[i] for i in driven]
        d_names = [f"{part_name}:{names[i]}" for i in driven]
        d_linear = [linear[i] for i in driven]
        target = entity.get_dofs_pos(d_dofs).clone()
        entity.control_dofs_pos(target, d_dofs)
        tracked.append((part_name, entity, d_dofs, d_names, d_linear, target))

    if not tracked:
        return AuditCheck("assembly_hold", "skip", "no driven hinge or slide joints across assembled parts")

    max_drifts = [torch.zeros(len(d_dofs), device=target.device) for _, _, d_dofs, _, _, target in tracked]
    max_speeds = [torch.zeros(len(d_dofs), device=target.device) for _, _, d_dofs, _, _, target in tracked]
    finite = True
    for _ in range(_steps(env, thresholds.seconds)):
        env.scene.step()
        for idx, (_, entity, d_dofs, _, _, target) in enumerate(tracked):
            pos, vel = entity.get_dofs_pos(d_dofs)[0], entity.get_dofs_vel(d_dofs)[0]
            if not bool(torch.isfinite(pos).all() & torch.isfinite(vel).all()):
                finite = False
            max_drifts[idx] = torch.maximum(max_drifts[idx], (pos - target[0]).abs())
            max_speeds[idx] = torch.maximum(max_speeds[idx], vel.abs())
    env.reset()

    drift: dict[str, float] = {}
    speed: dict[str, float] = {}
    linear_set: set[str] = set()
    for (_, _, _, d_names, d_linear, _), md, ms in zip(tracked, max_drifts, max_speeds):
        for name, is_lin, d_val, s_val in zip(d_names, d_linear, md.tolist(), ms.tolist()):
            drift[name] = d_val
            speed[name] = s_val
            if is_lin:
                linear_set.add(name)

    graded = grade_hold(HoldRun(finite=finite, drift=drift, speed=speed, linear=frozenset(linear_set)), thresholds)
    return AuditCheck("assembly_hold", graded.status, graded.message, graded.details)


def audit_composite(
    composite,
    *,
    env_options: EnvOptions | None = None,
    target: str | None = None,
    thresholds: AuditThresholds | None = None,
    expected_covers: dict[str, list[str]] | None = None,
    skip_dynamic: bool = False,
) -> AuditReport:
    """Build a :class:`CompositeEntityOptions` rig with all parts & welds and audit the assembled system.

    Reports post-build joint names, limits, PD gains, cover meshes, attachment frames, inertial
    fallbacks, source SHA-256 hashes, and excluded contact pairs under ``report.assembly``, and
    marks ``report.mode == "assembled"``.
    """
    from eden.options.entities import CompositeEntityOptions

    if not isinstance(composite, CompositeEntityOptions):
        raise TypeError(
            f"audit_composite expects a CompositeEntityOptions, got {type(composite).__name__}. "
            "Use audit_entity() for a single rigid entity."
        )
    thresholds = thresholds or AuditThresholds()
    target = target or type(composite).__name__
    parts_options = composite.entity_options()
    attachments = composite.attachments()

    env = _build_composite_audit_env(composite, env_options)
    try:
        checks: list[AuditCheck] = []
        parts_inventory: dict[str, Any] = {}

        for part_name, part_opts in parts_options.items():
            entity = env.entities[part_name]
            parts_inventory[part_name] = _inspect_built_part(part_name, entity, part_opts, thresholds)
            for check in (
                _check_collision(entity),
                _check_mass(entity, thresholds),
                _check_mass_ratio(entity, thresholds),
                _check_armature(entity, part_opts),
                _check_joint_limits(entity),
            ):
                checks.append(
                    AuditCheck(
                        name=f"{part_name}:{check.name}",
                        status=check.status,
                        message=check.message,
                        details=check.details,
                    )
                )

        weld_check, weld_records = _check_assembly_welds(env, attachments, parts_options)
        checks.append(weld_check)
        checks.append(_check_assembly_covers(env, expected_covers=expected_covers))

        if not skip_dynamic:
            primary_name = composite.entity_parts()[0][0]
            primary_entity = env.entities[primary_name]
            if primary_entity.has_immobile_base:
                checks.append(_check_assembly_hold(env, parts_options, thresholds))
            else:
                settle = _check_settle(env, primary_entity, thresholds)
                checks.append(AuditCheck("assembly_settle", settle.status, settle.message, settle.details))
                checks.append(_check_assembly_hold(env, parts_options, thresholds))
        else:
            checks.append(AuditCheck("assembly_dynamic", "skip", "dynamic simulation skipped by request"))

        physics = {
            "sim_dt": env.env_options.sim_dt,
            "sim_substeps": env.env_options.sim_substeps,
            "integrator": env.env_options.integrator,
        }
        assembly = {
            "rig_class": type(composite).__name__,
            "total_dofs": sum(p["dof_count"] for p in parts_inventory.values()),
            "parts": parts_inventory,
            "welds": weld_records,
        }
    finally:
        env.destroy()

    return AuditReport(
        target=target,
        checks=tuple(checks),
        physics=physics,
        mode="assembled",
        assembly=assembly,
    )
