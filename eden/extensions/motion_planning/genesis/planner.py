"""Genesis-native batched GPU-first motion planner."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from eden.extensions.motion_planning.base import MOTION_PLANNER_REGISTRY, MotionPlannerBase
from eden.options.extensions.motion_planning import PlannerOptions
from eden.utils.misc import resolve_named_entity

if TYPE_CHECKING:
    from genesis.engine.solvers.rigid.planner import PlannerPath

    from eden.envs.base import EnvBase


@MOTION_PLANNER_REGISTRY.register()
class GenesisPlanner(MotionPlannerBase):
    """Motion planner backed by Genesis's batched GPU-first rigid motion planner.

    Plans collision-free, time-parametrized joint trajectories across one or many environments in
    parallel using Genesis's native hybrid planner (MPPI + L-BFGS trajectory optimization with
    parallel RRT-Connect fallback, continuous-time swept collision certification, and time-optimal
    retiming). Leaves the live scene state untouched.

    Options (besides the shared ``entity_name``):

    - ``ee_link_name`` (str): optional default link for Cartesian goals and carried-entity
      attachment. Validated at construction when set.
    - ``max_retry`` (int): default maximum extra planning attempts for unsolved environments
      (default ``4``).
    - ``safety_margin`` (float): default minimum obstacle clearance in meters along the certified
      sweep (default ``0.0``).
    - ``attach_held_entities`` (bool): whether to auto-detect and carry entities squeezed between
      robot links during planning (default ``True``).

    Parameters
    ----------
    env : EnvBase
        The built environment instance.
    options : PlannerOptions
        From ``GenesisPlanner.configure()`` or ``PlannerOptions(...)``.
    """

    ee_link_name: str = ""
    max_retry: int = 4
    safety_margin: float = 0.0
    attach_held_entities: bool = True

    def __init__(self, env: EnvBase, options: PlannerOptions) -> None:
        super().__init__(env, options)

        import genesis as gs

        if not hasattr(self.entity, "plan_path") or not hasattr(self.entity, "_entity"):
            raise TypeError(
                f"GenesisPlanner requires a rigid entity with `plan_path()`, but entity {self.entity_name!r} "
                f"is a {type(self.entity).__name__}. Set PlannerOptions.entity_name to a RigidEntity."
            )
        gs_entity = self.entity._entity
        if not hasattr(gs_entity._solver, "planner"):
            raise TypeError(
                f"GenesisPlanner requires an entity owned by Genesis's RigidSolver, but entity "
                f"{self.entity_name!r} belongs to {type(gs_entity._solver).__name__} (which has no motion planner)."
            )
        if gs_entity.n_qs == 0:
            raise ValueError(
                f"GenesisPlanner requires an articulated entity with >= 1 DOF, but entity {self.entity_name!r} has 0 DOFs."
            )
        unsupported_joints = [
            f"{j.name} ({j.type.name})"
            for j in gs_entity.joints
            if j.type in (gs.JOINT_TYPE.FREE, gs.JOINT_TYPE.SPHERICAL)
        ]
        if unsupported_joints:
            raise ValueError(
                f"GenesisPlanner supports only 1-DOF (revolute/prismatic) fixed-base robots, but entity "
                f"{self.entity_name!r} has unsupported joint(s): {unsupported_joints}."
            )
        if isinstance(self.max_retry, bool) or not isinstance(self.max_retry, int) or self.max_retry < 0:
            raise ValueError(f"max_retry must be an integer >= 0, got {self.max_retry!r}.")
        if (
            isinstance(self.safety_margin, bool)
            or not isinstance(self.safety_margin, (int, float))
            or not math.isfinite(self.safety_margin)
            or self.safety_margin < 0.0
        ):
            raise ValueError(f"safety_margin must be a finite non-negative number, got {self.safety_margin!r}.")
        if self.ee_link_name:
            # Fail fast on typos in the configured default link name.
            self.entity.get_link(self.ee_link_name)

    def plan_motion(
        self,
        *,
        qpos_goal: Any = None,
        qpos_start: Any = None,
        goal_pos: Any = None,
        goal_quat: Any = None,
        goal_link_name: str | None = None,
        num_waypoints: int | None = None,
        max_retry: int | None = None,
        safety_margin: float | None = None,
        ignore_collision: bool = False,
        envs_idx: Any = None,
        with_entity_name: str | None = None,
        ee_link_name: str | None = None,
        attach_held_entities: bool | None = None,
        seed: int | None = None,
    ) -> PlannerPath:
        """Plan a collision-free, time-parametrized path to a joint-space or Cartesian goal.

        Pass **either** ``qpos_goal`` **or** a Cartesian goal (``goal_pos`` and/or ``goal_quat``
        in the world frame, wxyz quaternions). ``qpos_goal``, ``qpos_start``, and the returned
        trajectory use the entity's configured DOF column order (matching ``get_qpos()`` /
        ``set_qpos()``). Planning runs on scratch buffers and leaves the scene state unchanged.

        Parameters
        ----------
        qpos_goal : array-like | None, optional
            Joint-space goal of shape ``(n_cols,)`` or ``(B, n_cols)``.
        qpos_start : array-like | None, optional
            Start configuration of shape ``(n_cols,)`` or ``(B, n_cols)``. Defaults to the entity's
            current ``qpos``.
        goal_pos : array-like | None, optional
            World-frame target position for ``goal_link_name``, shape ``(3,)`` or ``(B, 3)``.
        goal_quat : array-like | None, optional
            World-frame target orientation (wxyz) for ``goal_link_name``, shape ``(4,)`` or
            ``(B, 4)``.
        goal_link_name : str | None, optional
            Target link name for a Cartesian goal. Defaults to ``PlannerOptions.ee_link_name``.
        num_waypoints : int | None, optional
            Fixed output waypoint count (``>= 2``). ``None`` (default) spaces waypoints at the
            scene ``dt`` (padded with a terminal hold to a shared batch length).
        max_retry : int | None, optional
            Maximum extra planning attempts for unsolved environments. Defaults to
            ``self.max_retry``.
        safety_margin : float | None, optional
            Minimum obstacle clearance in meters. Defaults to ``self.safety_margin``.
        ignore_collision : bool, optional
            Skip collision checking and return a retimed straight-line interpolation.
        envs_idx : int | array-like | None, optional
            Environments to plan for. ``None`` (default) plans all environments in parallel.
            Passing a scalar ``int`` (e.g. ``envs_idx=0``) still returns a batched trajectory with
            ``B = 1``.
        with_entity_name : str | None, optional
            Name of a non-articulated scene entity rigidly carried by ``ee_link_name`` during
            planning (excluded from obstacles and auto-grasp detection).
        ee_link_name : str | None, optional
            Link carrying ``with_entity_name``. Defaults to ``PlannerOptions.ee_link_name``.
        attach_held_entities : bool | None, optional
            Whether to auto-detect and carry entities squeezed between robot links. Defaults to
            ``self.attach_held_entities``.
        seed : int | None, optional
            Deterministic seed for this plan call.

        Returns
        -------
        PlannerPath
            Time-parametrized trajectory with ``qpos``, ``dofs_vel``, ``dofs_acc`` of shape
            ``(num_waypoints, B, n_cols)``, per-environment step spacing ``dt`` of shape ``(B,)``,
            and certification mask ``is_valid`` of shape ``(B,)``.
        """
        has_qpos_goal = qpos_goal is not None
        has_cartesian_goal = goal_pos is not None or goal_quat is not None
        if has_qpos_goal == has_cartesian_goal:
            raise ValueError(
                "Pass exactly one of `qpos_goal` or a Cartesian goal (`goal_pos` and/or `goal_quat`), not both or neither."
            )
        if goal_link_name is not None and not has_cartesian_goal:
            raise ValueError(
                f"`goal_link_name={goal_link_name!r}` is only valid with a Cartesian goal (`goal_pos` and/or "
                "`goal_quat`), not `qpos_goal`."
            )
        if ee_link_name is not None and with_entity_name is None:
            raise ValueError(
                f"`ee_link_name={ee_link_name!r}` specifies the link carrying `with_entity_name`; pass "
                "`with_entity_name=...` alongside it, or use `goal_link_name=...` for a Cartesian target link."
            )

        retry = self.max_retry if max_retry is None else max_retry
        if isinstance(retry, bool) or not isinstance(retry, int) or retry < 0:
            raise ValueError(f"max_retry must be an integer >= 0, got {retry!r}.")

        margin = self.safety_margin if safety_margin is None else safety_margin
        if (
            isinstance(margin, bool)
            or not isinstance(margin, (int, float))
            or not math.isfinite(margin)
            or margin < 0.0
        ):
            raise ValueError(f"safety_margin must be a finite non-negative number, got {margin!r}.")

        if num_waypoints is not None and (
            isinstance(num_waypoints, bool) or not isinstance(num_waypoints, int) or num_waypoints < 2
        ):
            raise ValueError(f"num_waypoints must be an integer >= 2 or None, got {num_waypoints!r}.")

        resolved_goal_link = None
        if has_cartesian_goal:
            link_name = goal_link_name or self.ee_link_name
            if not link_name:
                raise ValueError(
                    "Cartesian planning requires a target link: pass `goal_link_name=...` to `plan_motion()` "
                    "or set `ee_link_name=...` on `PlannerOptions`."
                )
            resolved_goal_link = self.entity.get_link(link_name)

        with_entity = None
        attach_link_name = None
        if with_entity_name is not None:
            with_entity = resolve_named_entity(
                self.env.entities,
                with_entity_name,
                hint="`with_entity_name` names the carried entity; pass one of those.",
            )
            if with_entity is self.entity:
                raise ValueError(
                    f"`with_entity_name={with_entity_name!r}` cannot be the planning robot itself ({self.entity_name!r})."
                )
            gs_with = getattr(with_entity, "_entity", None)
            if gs_with is None or not hasattr(gs_with, "links"):
                raise TypeError(
                    f"`with_entity_name={with_entity_name!r}` must be a rigid entity, got {type(with_entity).__name__}."
                )
            if len(gs_with.links) != 1:
                raise ValueError(
                    f"`with_entity_name={with_entity_name!r}` must be a single-link non-articulated entity, "
                    f"but it has {len(gs_with.links)} links."
                )
            attach_link_name = ee_link_name or self.ee_link_name
            if not attach_link_name:
                raise ValueError(
                    f"`with_entity_name={with_entity_name!r}` requires a carrying link: pass `ee_link_name=...` "
                    "to `plan_motion()` or set `ee_link_name=...` on `PlannerOptions`."
                )
            self.entity.get_link(attach_link_name)

        attach_held = self.attach_held_entities if attach_held_entities is None else attach_held_entities
        return self.entity.plan_path(
            qpos_goal=qpos_goal,
            qpos_start=qpos_start,
            num_waypoints=num_waypoints,
            max_retry=retry,
            safety_margin=margin,
            ignore_collision=ignore_collision,
            envs_idx=envs_idx,
            goal_link=resolved_goal_link,
            goal_pos=goal_pos,
            goal_quat=goal_quat,
            ee_link_name=attach_link_name,
            with_entity=with_entity,
            attach_held_entities=attach_held,
            seed=seed,
        )
