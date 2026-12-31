"""Base class for motion planners."""

from __future__ import annotations
from abc import abstractmethod
from typing import TYPE_CHECKING, Any

from eden.utils.common import ConfigurableMixin
from eden.utils.misc import resolve_named_entity
from eden.options.extensions.motion_planning import PlannerOptions
from eden.utils.registry import Registry

if TYPE_CHECKING:
    from eden.entities.base import Entity
    from eden.envs.base import EnvBase


MOTION_PLANNER_REGISTRY = Registry(
    "MOTION_PLANNER",
    populated_by=("eden.extensions.motion_planning.genesis.planner",),
)


class MotionPlannerBase(ConfigurableMixin[PlannerOptions]):
    """Abstract base class for motion planners.

    Subclasses provide backend-specific goal representations (joint-space, Cartesian, etc.)
    and return planned trajectories in joint space. The shared option ``entity_name`` names the
    entity to plan motions for (resolved at construction).

    Parameters
    ----------
    env : EnvBase
        The environment instance.
    options : PlannerOptions
        From the backend's ``configure()``.
    """

    entity_name: str = ""

    def __init__(self, env: EnvBase, options: PlannerOptions) -> None:
        super().__init__(options)
        self.env = env
        self._entity = resolve_named_entity(
            env.entities, self.entity_name, hint="PlannerOptions.entity_name names it; set it to one of those."
        )

    @property
    def entity(self) -> Entity:
        return self._entity

    @abstractmethod
    def plan_motion(self, **kwargs: Any) -> Any:
        """Plan motion to a target configuration.

        Subclasses define their own goal specification (joint-space, Cartesian, etc.)
        via keyword arguments.

        Returns
        -------
        Any
            Backend-specific planned trajectory (e.g. Genesis ``PlannerPath`` with ``qpos``,
            ``dofs_vel``, ``dofs_acc``, ``dt``, and ``is_valid``).
        """
        pass
