"""Shared base config and scene for RoboLab tasks on the DROID (Franka Panda + Robotiq 2F-85)."""

from __future__ import annotations

import numpy as np
from genesis.options.vis import PointLight
from pydantic import Field

from eden.managers.terms.actions.binary_actions import BinaryJointController
from eden.managers.terms.actions.task_space_actions import DifferentialIKController
from eden.options.entities import PlaneOptions, SceneOptions
from eden.options.envs import EnvOptions
from eden.options.managers.actions import ActionManagerOptions
from eden.options.materials import RigidMaterialOptions
from eden.options.objects.robolab.base import RoboLabObjectOptions
from eden.options.objects.robolab.fixtures import RoboLabFixtureFrankaTable
from eden.options.robots import Droid
from eden.options.robots.franka_emika_panda import FrankaEmikaPandaNoHand
from eden.utils.configs import EdenRLConfig

# ``init_state.joint_pos`` of RoboLab's DROID (robolab/robots/droid.py).
_ROBOLAB_FRANKA_HOME = {
    "joint1": 0.0,
    "joint2": -1 / 5 * np.pi,
    "joint3": 0.0,
    "joint4": -4 / 5 * np.pi,
    "joint5": 0.0,
    "joint6": 3 / 5 * np.pi,
    "joint7": 0.0,
}


def _robolab_droid() -> Droid:
    # RoboLab's DROID USD mounts the Robotiq base_link 18.2 mm along panda_link8 z, past Eden's flange weld.
    return Droid(
        arm=FrankaEmikaPandaNoHand(
            default_dofs_pos=dict(_ROBOLAB_FRANKA_HOME),
            material=RigidMaterialOptions(gravity_compensation=1.0),
        ),
        attach_offset=(0.0, 0.0, 0.0182),
    )


def robolab_env_options(*, episode_length_s: float) -> EnvOptions:
    """Single-env evaluation timing; substep dt 0.001 is what the 2F-85's stiff pad contact needs."""
    return EnvOptions(
        sim_dt=0.004,
        sim_substeps=4,
        decimation=5,
        num_envs=1,
        episode_length_s=episode_length_s,
        noslip_iterations=5,
        # The panorama supplies the visible background but does not illuminate the scene like an Isaac dome.
        ambient_light=(0.72, 0.72, 0.72),
        # Approximate RoboLab's sphere light at its authored position with a rasterizer point light.
        rasterizer_lights=[PointLight(pos=(0.0, -0.6, 0.7), color=(1.0, 1.0, 1.0), intensity=1.25)],
    )


class RobolabSceneOptions(SceneOptions):
    """The DROID at the world origin on its mount table, with the ground the RoboLab scenes share.

    Entities are named after the prims under ``/world`` of the RoboLab ``.usda``; a task adds its ``table`` and
    objects as extra keywords.
    """

    # Keep the collision plane invisible so cameras see the panorama below the horizon.
    GroundPlane: PlaneOptions = PlaneOptions(default_root_pos=(0.0, 0.0, -0.697), visualization=False)
    env_sphere: RoboLabObjectOptions = RoboLabObjectOptions(
        file="backgrounds/home_office/sphere_latlong.obj",
        is_fixed_base=True,
        collision=False,
    )
    # Prim translate z 0 - 0.7947: the franka_table USD hangs below its root (top at z = 0, where the DROID stands),
    # while the URDF origin is the table's bottom, 0.7947 m below the top.
    franka_table: RoboLabFixtureFrankaTable = RoboLabFixtureFrankaTable(
        default_root_pos=(-0.087, 0.0, -0.7947), default_root_quat=(0.0, 0.0, 0.0, 1.0)
    )
    robot: Droid = Field(default_factory=_robolab_droid)


class RobolabBaseConfig(EdenRLConfig):
    """Drives the DROID as the PolaRiS tasks do: end-effector differential IK plus a binary gripper."""

    action_options: ActionManagerOptions = ActionManagerOptions(
        ee_controller=DifferentialIKController.configure(
            entity_name="robot",
            ee_link_name="attachment",
            dofs_name=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"],
            position_scale=0.5,
            orientation_scale=0.5,
        ),
        gripper_controller=BinaryJointController.configure(
            entity_name="gripper",
            dofs_name=["left_driver_joint", "right_driver_joint"],
            open_action={"left_driver_joint": 0.0, "right_driver_joint": 0.0},
            close_action={"left_driver_joint": 0.8, "right_driver_joint": 0.8},
        ),
    )
