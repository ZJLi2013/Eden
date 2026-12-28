"""RoboLab ``BlockStackingOrderAgnosticTask`` (robolab/tasks/benchmark/block_stacking_order_agnostic_task.py).

Scene ``colored_blocks.usda``: poses are the prims' ``xformOp:translate`` / ``xformOp:orient``. The blocks author an
identity root rotation and unit scale, so no block needs a scale or a rotation correction.
"""

from __future__ import annotations

from pydantic import Field

from eden import terminations
from eden.options.envs import EnvOptions
from eden.options.objects.robolab import ROBOLAB_REGISTRY
from eden.tasks import TASK_REGISTRY
from eden.tasks.robolab import custom_terms
from eden.tasks.robolab.base_config import RobolabBaseConfig, RobolabSceneOptions, robolab_env_options
from eden.terms import DoneTerm
from eden.utils.configs import TerminationManagerOptions


def _object(registry_name: str, pos, quat, **kwargs):
    return ROBOLAB_REGISTRY.get(registry_name)(default_root_pos=pos, default_root_quat=quat, **kwargs)


@TASK_REGISTRY.register(tags=("manipulation", "benchmarks"))
class RobolabBlockStackingOrderAgnosticConfig(RobolabBaseConfig):
    env_options: EnvOptions = Field(default_factory=lambda: robolab_env_options(episode_length_s=90))

    scene_options: RobolabSceneOptions = RobolabSceneOptions(
        # A dynamic rigid body in the scene (PhysicsRigidBodyAPI, not kinematic), standing on the ground plane.
        table=_object(
            "fixtures/table_oak",
            # Prim translate z -0.347 - 0.35: the table_oak URDF origin is the table's bottom centre, 0.35 m below the
            # asset root once table_01 keeps its authored (-0.35, 0, 0.35) offset.
            (0.5471952557563782, -0.00005710670302505605, -0.6970016121864319),
            (1.0, -6.443819e-7, 6.376373e-7, 0.00000234526),
            file="fixtures/table_oak_visual/table.urdf",
            is_fixed_base=False,
        ),
        blue_block=_object(
            "basic/blue_block",
            (0.4601268470287323, 1.1039082892239094e-7, 0.026294255629181862),
            (1.0, 0.0000018356787, -0.0000025344862, -3.6186512e-7),
        ),
        green_block=_object(
            "basic/green_block",
            (0.36935505270957947, 0.18831472098827362, 0.02629413641989231),
            (1.0, 0.000001869403, -0.0000026922648, 8.030081e-7),
        ),
        red_block=_object(
            "basic/red_block",
            (0.371458500623703, -0.1741129755973816, 0.02629457786679268),
            (1.0, 0.0000016951507, -0.0000026748025, 2.197256e-7),
        ),
        yellow_block=_object(
            "basic/yellow_block",
            (0.4753357470035553, 0.11556775867938995, 0.02629409171640873),
            (1.0, 0.0000018910245, -0.00000271512, -0.00000287095),
        ),
    )

    language_instructions: list[str] = [
        "Stack the blocks into a tower",
        "Build a tower",
        "Pick up the colored blocks and stack them vertically on top of each other, forming one tower",
    ]

    termination_options: TerminationManagerOptions = TerminationManagerOptions(
        timeout=DoneTerm.configure(func=terminations.time_out, time_out=True),
        success=custom_terms.Stacked.configure(objects=["red_block", "blue_block", "green_block", "yellow_block"]),
    )
