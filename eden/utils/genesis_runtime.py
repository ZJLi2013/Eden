"""Genesis runtime helpers — transient kinematics envs for preprocessing.

Shared infrastructure for any Eden preprocessing code that needs to spin up
a Genesis scene just to run forward kinematics or query a Jacobian, without
the full training-loop machinery. Callers include:

* :meth:`eden.datasets.base.DatasetBase._forward_velocity_kinematics` — fills
  in per-link velocity fields after dataset prepare.
* :class:`eden.datasets.modifiers.smooth_start_end.SmoothStartTransition` —
  builds a single-env scene for the smooth-start IK.
* :class:`eden.datasets.modifiers.ground.GroundFirstFrame` — FK of each clip's
  first frame to put the robot on the floor.
* :class:`eden.extensions.teleop.sonic.g1_fk.G1KeyFrameFk` — a scene held open
  for the process's FK queries.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Generator

if TYPE_CHECKING:
    from eden.entities.rigid import RigidEntity
    from eden.envs.base import EnvBase
    from eden.options.entities import EntityOptions


def _ensure_genesis_initialized() -> None:
    """Raise a clear preflight error if ``genesis.init`` hasn't been called.

    ``EnvBase()`` would otherwise fail deep inside Quadrants with a less
    actionable error. Probes the private ``_initialized`` flag because
    Genesis doesn't (yet) expose a public ``is_initialized()`` predicate.
    """
    import genesis as gs

    if not getattr(gs, "_initialized", False):
        raise RuntimeError(
            "Genesis is not initialized. Call ``eden.init(backend=gs.cpu)`` "
            "(or ``gs.init``) before spinning up a transient kinematics env."
        )


@contextmanager
def transient_robot_env(
    robot_options: "EntityOptions",
    *,
    num_envs: int = 1,
    sim_dt: float = 0.005,
) -> "Generator[tuple[EnvBase, RigidEntity], None, None]":
    """Yield ``(env, robot)`` for a single-shot kinematics scene.

    Destroys the env on exit. Use for preprocessing code that needs FK /
    Jacobian queries but doesn't run physics simulation.

    Parameters
    ----------
    robot_options:
        Eden ``RobotOptions`` (or any ``EntityOptions``) for the robot to
        spawn.
    num_envs:
        Scene env count. Most preprocessing wants 1; ``_forward_velocity_kinematics``
        uses ``len(motion_seq.buffer_length)`` to vectorise over clips.
    sim_dt:
        Doesn't affect kinematics queries, only matters for the constraint
        solver warmup. Set to the clip's dt when relevant, otherwise leave
        at the small default.

    Wall time: ~5–30 s on first call per Python process due to the Quadrants kernel
    compile; subsequent invocations within the same process reuse the
    compile cache.
    """
    _ensure_genesis_initialized()

    # Imports here (not at module scope) because ``EnvBase`` pulls in heavy
    # Genesis machinery — this helper should be cheap to ``from … import``
    # without paying the cost when the consumer doesn't actually need a
    # scene.
    from eden.entities.rigid import RigidEntity
    from eden.envs.base import EnvBase
    from eden.options import EnvOptions, SceneOptions

    env = EnvBase(
        env_options=EnvOptions(num_envs=num_envs, sim_dt=sim_dt),
        scene_options=SceneOptions(robot=robot_options),
    )
    env.build()
    try:
        robot = env.entities["robot"]
        assert isinstance(robot, RigidEntity)
        yield env, robot
    finally:
        env.destroy()
