"""RoboLab ``CannedFoodInBinTask`` (robolab/tasks/benchmark/canned_food_in_bin_task.py).

Scene ``bin_condiments.usda``: poses are the prims' ``xformOp:translate`` / ``xformOp:orient``. Every object asset
authors an identity root rotation and unit scale, and the grey bin's scene scale 0.007 restates its root scale, so
no entity needs a scale or a rotation correction.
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
class RobolabCannedFoodInBinConfig(RobolabBaseConfig):
    env_options: EnvOptions = Field(default_factory=lambda: robolab_env_options(episode_length_s=60))

    scene_options: RobolabSceneOptions = RobolabSceneOptions(
        # A dynamic rigid body in the scene (PhysicsRigidBodyAPI, not kinematic), standing on the ground plane.
        table=_object(
            "fixtures/table_oak",
            # Prim translate z -0.345 - 0.35: the table_oak URDF origin is the table's bottom centre, 0.35 m below the
            # asset root once table_01 keeps its authored (-0.35, 0, 0.35) offset.
            (0.547142744064331, 0.0000015474630572498427, -0.6949999988079071),
            (1.0, -1.1263119e-8, 1.0618574e-7, -1.2002102e-8),
            file="fixtures/table_black_matte_visual/table.urdf",
            is_fixed_base=False,
        ),
        # The bin asset is a dynamic rigid body too, so it can be pushed or tipped.
        grey_bin=_object(
            "fixtures/grey_bin",
            (0.5183134078979492, 0.28813523054122925, 0.005000017583370209),
            (1.0, 4.0153644e-8, 9.5240374e-8, -7.726773e-8),
            is_fixed_base=False,
        ),
        mug=_object(
            "ycb/mug",
            (0.5091613531112671, -0.18375848233699799, 0.045551568269729614),
            (0.9999986, -0.00032297557, -0.0015777769, 0.00030139624),
        ),
        mustard=_object(
            "ycb/mustard",
            (0.5899195075035095, 0.000027499947464093566, 0.10049289464950562),
            (0.9999996, -0.00016316528, -0.00091360207, 0.000017035247),
        ),
        bowl=_object(
            "ycb/bowl",
            (0.3650992810726166, -0.03975581377744675, 0.03235117718577385),
            (0.9999998, -0.00037979087, -0.0004471883, -0.000021386433),
        ),
        ranch_dressing=_object(
            "hope/ranch_dressing",
            (0.33993446826934814, -0.18289290368556976, 0.02666691318154335),
            (0.20743325, 0.6669874, -0.23441213, 0.67612886),
        ),
        bbq_sauce_bottle=_object(
            "hope/bbq_sauce_bottle",
            (0.367838591337204, -0.30065858364105225, 0.03341643884778023),
            (0.4790539, 0.5155713, 0.5496607, 0.45007417),
        ),
        oatmeal_raisin_cookies=_object(
            "hope/oatmeal_raisin_cookies",
            (0.7361661195755005, -0.001550795161165297, 0.025254851207137108),
            (-0.4759978, -0.5215876, -0.47726813, 0.52305603),
        ),
        canned_tuna=_object(
            "hope/canned_tuna",
            (0.48388510942459106, -0.000049625581596046686, 0.02115478925406933),
            (0.99999845, 0.0016990836, -0.00044067885, -0.000005181864),
        ),
        soft_scrub=_object(
            "ycb/soft_scrub",
            (0.7707796096801758, 0.42428383231163025, 0.1299397498369217),
            (0.8225454, -0.0046852687, 0.000008705014, -0.56868017),
        ),
        wood_block=_object(
            "ycb/wood_block",
            (0.7292099595069885, -0.4031379222869873, 0.04966840520501137),
            (0.7069171, -0.05756408, -0.7018841, 0.065675564),
        ),
        coffee_pot=_object(
            "hot3d/coffee_pot",
            (0.6630373597145081, -0.1867702305316925, 0.004819825291633606),
            (0.9999996, -0.0007952874, 0.00040187986, 0.000029320896),
        ),
        bbq_sauce_bottle_01=_object(
            "hot3d/bbq_sauce_bottle",
            (0.5509929656982422, -0.35545113682746887, 0.00486639142036438),
            (0.5262898, -0.0031640253, 0.0015523407, 0.850298),
        ),
    )

    language_instructions: list[str] = [
        "Put the canned food in the grey bin",
        "Put away cans",
        "Put the small canned tuna in the grey bin",
    ]

    termination_options: TerminationManagerOptions = TerminationManagerOptions(
        timeout=DoneTerm.configure(func=terminations.time_out, time_out=True),
        success=custom_terms.ObjectInContainer.configure(
            objects=["canned_tuna"],
            container="grey_bin",
            require_gripper_detached=True,
        ),
    )
