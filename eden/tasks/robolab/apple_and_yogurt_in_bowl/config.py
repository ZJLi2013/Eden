"""RoboLab ``AppleAndYogurtInBowlTask`` (robolab/tasks/benchmark/apple_and_yogurt_in_bowl_task.py).

Scene ``workdesk_snacks.usda``: poses are the prims' ``xformOp:translate`` / ``xformOp:orient``.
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
class RobolabAppleAndYogurtInBowlConfig(RobolabBaseConfig):
    env_options: EnvOptions = Field(default_factory=lambda: robolab_env_options(episode_length_s=120))

    scene_options: RobolabSceneOptions = RobolabSceneOptions(
        # A dynamic rigid body in the scene (PhysicsRigidBodyAPI, not kinematic), standing on the ground plane.
        table=_object(
            "fixtures/table_oak",
            # Prim translate z -0.347 - 0.35: the table_oak URDF origin is the table's bottom centre, 0.35 m below the
            # asset root once table_01 keeps its authored (-0.35, 0, 0.35) offset.
            (0.547195315361023, -0.000057022596593014896, -0.6970000624656677),
            (1.0, 1.41381165e-8, 3.2602415e-8, 8.334496e-9),
            file="fixtures/table_oak_visual/table.urdf",
            is_fixed_base=False,
        ),
        ceramic_mug=_object(
            "hot3d/ceramic_mug",
            (0.5655824542045593, 0.3956895172595978, 0.0027950406074523926),
            (0.9999956, -0.0013816436, 0.0026144474, 0.00016281614),
        ),
        glasses=_object(
            "hot3d/glasses",
            (0.43946224451065063, -0.05904073268175125, 0.032562579959630966),
            (0.42597258, -0.008855386, -0.01858494, 0.9045018),
        ),
        keyboard=_object(
            "hot3d/keyboard",
            (0.5687872767448425, 0.000005422276444733143, 0.01637859269976616),
            (-0.70057, -0.03918092, 0.039330773, 0.71142083),
        ),
        marker=_object(
            "ycb/dry_erase_marker",
            (0.27475279569625854, 0.10902655124664307, 0.012080775573849678),
            (0.99915266, -0.0007768961, 0.041144777, -0.0007133643),
        ),
        remote_control=_object(
            "hot3d/remote_control",
            (0.33648964762687683, -0.19671517610549927, -0.010286616161465645),
            (-0.42795074, 0.43069032, 0.56484914, -0.55884653),
        ),
        smartphone=_object(
            "hot3d/smartphone",
            (0.5133537650108337, 0.1342775821685791, 0.016583841294050217),
            (0.80650896, 0.041713055, -0.04535997, -0.5880015),
        ),
        # Scene xformOp:scale 0.5 over the asset's root scale 1.
        wooden_bowl=_object(
            "hot3d/wooden_bowl",
            (0.44627946615219116, -0.36308354139328003, 0.002888146787881851),
            (0.99999696, -0.00222771, 0.00041031028, 0.0009841059),
            scale=0.5,
        ),
        spoon_big=_object(
            "vomp/spoon_big",
            (0.39477843046188354, -0.368248850107193, 0.048863478004932404),
            (0.9490152, -0.0042125946, 0.315199, 0.0014124856),
        ),
        # The asset's root prim authors rotateXYZ (90, 0, 0), baked into the Eden mesh; the scene's xformOpOrder
        # drops it, so this is the scene orient (0.70580196, 0.7084092, 0.0000347, -0.0001059) times its inverse.
        computer_mouse=_object(
            "hot3d/computer_mouse",
            (0.34163978695869446, -0.3205063045024872, 0.023606425151228905),
            (0.9999982943631827, 0.0018435970714554273, 0.0000994252797247259, -0.00005035054209847165),
        ),
        yogurt_cup=_object(
            "hope/yogurt_cup",
            (0.43394234776496887, -0.2420373111963272, 0.02976848930120468),
            (0.99999905, 0.000055382967, -0.0013681819, 0.000009328011),
        ),
        pitcher=_object(
            "hot3d/pitcher",
            (0.6800341010093689, 0.3392566442489624, 0.0030554234981536865),
            (0.8288023, -0.001695528, -0.001269308, 0.55953753),
        ),
        plasticpail_a02=_object(
            "vomp/plasticpail_a02",
            (0.3327648341655731, 0.375302791595459, 0.0030000433325767517),
            (1.0, 1.3380857e-8, -4.463633e-7, -0.0000013746994),
            # workdesk_snacks.usda binds Black_Matte to the pail body and handle.
            color=(0.035, 0.035, 0.035),
        ),
        apple_01=_object(
            "objaverse/apple_01",
            (0.5420447587966919, -0.24566592276096344, 0.01951161026954651),
            (0.9922721, 0.021628587, 0.0088426685, 0.12186108),
        ),
    )

    language_instructions: list[str] = [
        "Put the apple and yogurt in the bowl",
        "Put the food items in the bowl",
        "Pick up the red apple and the small yogurt container and place both inside the bowl",
    ]

    termination_options: TerminationManagerOptions = TerminationManagerOptions(
        timeout=DoneTerm.configure(func=terminations.time_out, time_out=True),
        success=custom_terms.ObjectInContainer.configure(
            objects=["apple_01", "yogurt_cup"],
            container="wooden_bowl",
            logical="all",
            require_gripper_detached=True,
        ),
    )
