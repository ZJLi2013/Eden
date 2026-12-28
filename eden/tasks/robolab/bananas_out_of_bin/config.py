"""RoboLab ``BananasOutOfBinTask`` (robolab/tasks/benchmark/bananas_out_of_bin.py).

Scene ``bananas_5_grey_bin.usda``: poses are the prims' ``xformOp:translate`` / ``xformOp:orient``. The bananas author
an identity root rotation and unit scale, and the grey bin's scene scale 0.007 restates its root scale, so no object
needs a scale or a rotation correction. The scene's ground plane sits at z = -0.65, not the -0.697 of the base scene.

The table is the exception: the scene overrides ``table/table_01``'s authored offset (-0.35, 0, 0.35) with zero, and
Eden's ``table_oak`` URDF frame is the table's bottom centre, not the asset's root prim. The root pose below places
the URDF so the composed geometry matches the stage: top at z = 0.05, legs on the ground at z = -0.65.
"""

from __future__ import annotations

from pydantic import Field

from eden import terminations
from eden.options.entities import PlaneOptions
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
class RobolabBananasOutOfBinConfig(RobolabBaseConfig):
    env_options: EnvOptions = Field(default_factory=lambda: robolab_env_options(episode_length_s=90))

    scene_options: RobolabSceneOptions = RobolabSceneOptions(
        GroundPlane=PlaneOptions(default_root_pos=(0.0, 0.0, -0.65), visualization=False),
        # A dynamic rigid body in the scene (PhysicsRigidBodyAPI, not kinematic), standing on the ground plane.
        # Prim translate (0.19861, 0.02207, 0.05000) + (0.35, 0, -0.70) from table_01's frame to the URDF origin.
        table=_object(
            "fixtures/table_oak",
            (0.5486086070537567, 0.02207084558904171, -0.6499978497624397),
            (1.0, 1.2831386e-7, 0.0000066197404, -1.9700627e-7),
            file="fixtures/table_black_matte_visual/table.urdf",
            is_fixed_base=False,
        ),
        # The bin asset is a dynamic rigid body too, so it can be pushed or tipped.
        grey_bin=_object(
            "fixtures/grey_bin",
            (0.5017970623368689, -0.22697487965471644, 0.05000000000000005),
            (1.0, 0.0, 0.0, 0.0),
            is_fixed_base=False,
        ),
        banana=_object(
            "ycb/banana",
            (0.4572347104549408, 0.13281071186065674, 0.06881386041641235),
            (0.9998324, -0.00663888, -0.013671852, -0.010208471),
        ),
        banana_01=_object(
            "ycb/banana",
            (0.5051590204238892, 0.17553137242794037, 0.0916505679488182),
            (0.93830144, -0.070886046, 0.10610598, -0.32141414),
        ),
        banana_02=_object(
            "ycb/banana",
            (0.45876049995422363, -0.2314152717590332, 0.07583961635828018),
            (0.99230033, -0.002646508, -0.0031436053, -0.12378668),
        ),
        banana_03=_object(
            "ycb/banana",
            (0.5301897525787354, 0.016014935448765755, 0.06842733919620514),
            (-0.42526886, 0.0067487955, 0.00016480964, 0.9050419),
        ),
        banana_04=_object(
            "ycb/banana",
            (0.5551273226737976, -0.20309223234653473, 0.07596556842327118),
            (0.20901135, 0.005550578, -0.0035618197, 0.97789097),
        ),
    )

    language_instructions: list[str] = [
        "Take the bananas out",
        "Empty the grey bin",
        "Take all the bananas out of the grey bin and put it on the table.",
    ]

    termination_options: TerminationManagerOptions = TerminationManagerOptions(
        timeout=DoneTerm.configure(func=terminations.time_out, time_out=True),
        success=custom_terms.ObjectOutsideOf.configure(
            objects=["banana_02", "banana_04"],
            container="grey_bin",
            logical="all",
            require_gripper_detached=True,
        ),
    )
