"""Genesis scenes of the six NeDO rigid examples of newton-neural PR 8, built from Genesis morphs and MJCF.

Each scene is built from the arguments the PR's example (``newton_neural/examples/example_nedo_<name>.py``) gives
Newton's builder, so that the solver's rigid model equals the recorded ``model.pt``:

- ``box_stack``: five boxes stacked on the ground, each smaller and turned a little more than the one below;
- ``rigid_chain``: six boxes hanging from the world by revolute joints, alternating axes, no contact;
- ``chain_on_ground``: six capsules joined by ball joints, the first free, falling on the ground;
- ``box_on_soft``: a box falling on a 10 x 10 x 4 soft block;
- ``cloth_on_boxes``: a 44 x 44 cloth falling on two boxes and a ball;
- ``grasp``: a palm on a prismatic lift with two prismatic fingers, above a 5 x 5 x 5 soft cube.

Boxes and the ball are Genesis primitives (``gs.morphs.Box`` / ``Sphere``); the chains and the gripper are MJCF
(:func:`write_mjcf`), capsules and joints coming only from there. The ground is a fixed RigidSolver plane, a static
shape of the bodies. The rigid examples step at 1/240 s (``box_stack``, ``rigid_chain``, ``chain_on_ground``) or
1/300 s, one substep.
"""

import math
import os
from pathlib import Path

import genesis as gs
import numpy as np
import pytest
import torch

from eden.engine.solvers.nedo import NedoCloth, NedoColliderContact, NedoElastic, NedoOptions, create_nedo_scene
from eden.engine.solvers.nedo.materials import NedoRigid
from eden.engine.solvers.nedo.specs import NedoClothGrid, NedoSoftGrid
from eden.utils.geom import axis_angle_to_quat, inv_quat, transform_by_quat, transform_quat_by_quat

#: The recordings of the rigid examples (task S3.0). They do not ship with Eden: the tests that compare against them skip
#: unless ``NEDO_RECORDINGS`` (or ``$NEDO_PROGRESS/recordings``) names them.
RECORDINGS = Path(
    os.environ.get("NEDO_RECORDINGS", Path(os.environ.get("NEDO_PROGRESS", "<NEDO_PROGRESS unset>")) / "recordings")
)
RIGID_EXAMPLES = ("box_stack", "rigid_chain", "chain_on_ground", "box_on_soft", "cloth_on_boxes", "grasp")
GRAVITY = (0.0, 0.0, -9.81)
#: The step of each example in s.
EXAMPLE_DT = {
    "box_stack": 1.0 / 240.0,
    "rigid_chain": 1.0 / 240.0,
    "chain_on_ground": 1.0 / 240.0,
    "box_on_soft": 1.0 / 300.0,
    "cloth_on_boxes": 1.0 / 300.0,
    "grasp": 1.0 / 300.0,
}


def load_rigid_recording(name: str) -> dict[str, torch.Tensor]:
    """The recorded ``model.pt`` of a rigid example, or a skip naming the variable to set."""
    path = RECORDINGS / name / "model.pt"
    if not path.is_file():
        pytest.skip(f"No recording at {path}: set NEDO_PROGRESS (or NEDO_RECORDINGS) to the recordings of task S3.0.")
    return torch.load(path, weights_only=True)


def xyzw_to_wxyz_quat(q: np.ndarray | torch.Tensor) -> np.ndarray:
    """Convert Newton/Warp ``(..., 4)`` xyzw quaternions to Eden's canonical wxyz order."""
    arr = q.numpy() if isinstance(q, torch.Tensor) else np.asarray(q)
    return np.ascontiguousarray(arr[..., [3, 0, 1, 2]])


def xyzw_to_wxyz_pose(pose: np.ndarray | torch.Tensor) -> np.ndarray:
    """Convert Newton/Warp ``(..., 7)`` poses ``(p, q_xyzw)`` to Eden's canonical ``(p, q_wxyz)`` order."""
    arr = pose.numpy() if isinstance(pose, torch.Tensor) else np.asarray(pose)
    return np.ascontiguousarray(arr[..., [0, 1, 2, 6, 3, 4, 5]])


# ---------------------------------------------------------------------------------------------------------------------
# MJCF
# ---------------------------------------------------------------------------------------------------------------------


def _quat_axis_angle(axis, angle: float) -> np.ndarray:
    axis_arr = np.asarray(axis, dtype=np.float64)
    axis_arr = axis_arr / np.linalg.norm(axis_arr)
    return axis_angle_to_quat(np.asarray(angle, dtype=np.float64), axis_arr)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return transform_quat_by_quat(np.asarray(b, dtype=np.float64), np.asarray(a, dtype=np.float64))


def _rotate(quat: np.ndarray, v) -> np.ndarray:
    return transform_by_quat(np.asarray(v, dtype=np.float64), np.asarray(quat, dtype=np.float64))


def _fmt(values) -> str:
    return " ".join(f"{float(v):.17g}" for v in values)


def _nest(header: list[str], bodies: list[list[str]]) -> str:
    """An MJCF document whose world holds `bodies` nested each in the previous one, each given as its lines."""
    lines = [*header, "  <worldbody>"]
    for depth, body in enumerate(bodies):
        indent = "    " + "  " * depth
        lines.append(indent + body[0])
        lines.extend(indent + "  " + line for line in body[1:])
    for depth in reversed(range(len(bodies))):
        lines.append("    " + "  " * depth + "</body>")
    return "\n".join([*lines, "  </worldbody>", "</mujoco>"])


def rigid_chain_mjcf() -> str:
    """``example_nedo_rigid_chain.py``: link ``i`` a box of half extents (0.1, 0.025, 0.025) at x = 0.1 + 0.2 i, z = 1.6,
    each hinged at its left end, the axis y on even links and (0, 0.7071, 0.7071) on odd ones.
    """
    hx, hy = 0.1, 0.025
    bodies = []
    for i in range(6):
        pos = (hx, 0.0, 1.6) if i == 0 else (2.0 * hx, 0.0, 0.0)
        axis = (0.0, 1.0, 0.0) if i % 2 == 0 else (0.0, 0.7071, 0.7071)
        bodies.append(
            [
                f'<body name="link{i}" pos="{_fmt(pos)}">',
                f'<joint name="hinge{i}" type="hinge" pos="{_fmt((-hx, 0.0, 0.0))}" axis="{_fmt(axis)}"/>',
                f'<geom type="box" size="{_fmt((hx, hy, hy))}" density="1000"/>',
            ]
        )
    return _nest(['<mujoco model="nedo_rigid_chain">', '  <compiler angle="radian"/>'], bodies)


def chain_on_ground_mjcf() -> str:
    """``example_nedo_chain_on_ground.py``: six capsules of radius 0.03 and half length 0.07 along their x, each
    pitched by +-0.55 rad about y then yawed by 0.25 (i - 2.5) rad, end to end from (-0.42, 0, 0.34); the first free,
    the others on ball joints at their left end.
    """
    radius, half = 0.03, 0.07
    reach = half + radius
    start = np.array([-0.42, 0.0, 0.34])
    poses = []
    for i in range(6):
        pitch = _quat_axis_angle((0.0, 1.0, 0.0), 0.55 if i % 2 == 0 else -0.55)
        rot = _quat_mul(_quat_axis_angle((0.0, 0.0, 1.0), 0.25 * (i - 2.5)), pitch)
        along = _rotate(rot, (reach, 0.0, 0.0))
        poses.append((start + along, rot))
        start = start + 2.0 * along
    capsule_quat = _quat_axis_angle((0.0, 1.0, 0.0), 0.5 * math.pi)
    bodies = []
    for i, (pos, rot) in enumerate(poses):
        if i == 0:
            rel_pos, rel_rot, joint = pos, rot, "<freejoint/>"
        else:
            parent_pos, parent_rot = poses[i - 1]
            inverse = inv_quat(parent_rot)
            rel_pos, rel_rot = _rotate(inverse, pos - parent_pos), _quat_mul(inverse, rot)
            joint = f'<joint name="ball{i}" type="ball" pos="{_fmt((-reach, 0.0, 0.0))}"/>'
        bodies.append(
            [
                f'<body name="link{i}" pos="{_fmt(rel_pos)}" quat="{_fmt(rel_rot)}">',
                joint,
                f'<geom type="capsule" size="{_fmt((radius, half))}" quat="{_fmt(capsule_quat)}" density="1000"/>',
            ]
        )
    return _nest(['<mujoco model="nedo_chain_on_ground">', '  <compiler angle="radian"/>'], bodies)


def grasp_mjcf() -> str:
    """``example_nedo_grasp.py``: a palm box at z = 0.3 on a prismatic lift along z (target_ke 4000, target_kd 40,
    limits [-0.3, 0.5]), two finger boxes 0.1 m to each side and 0.1 m below on prismatic joints along x (target_ke
    3000, target_kd 30, limits +-0.09, friction 1.0).
    """
    return """<mujoco model="nedo_grasp_gripper">
  <compiler angle="radian"/>
  <worldbody>
    <body name="palm" pos="0 0 0.3">
      <joint name="lift" type="slide" axis="0 0 1" range="-0.3 0.5" limited="true"/>
      <geom type="box" size="0.13 0.03 0.015" density="1000" friction="0.6"/>
      <body name="finger_left" pos="-0.1 0 -0.1">
        <joint name="close_left" type="slide" axis="1 0 0" range="-0.09 0.09" limited="true"/>
        <geom type="box" size="0.012 0.03 0.085" density="1000" friction="1.0"/>
      </body>
      <body name="finger_right" pos="0.1 0 -0.1">
        <joint name="close_right" type="slide" axis="1 0 0" range="-0.09 0.09" limited="true"/>
        <geom type="box" size="0.012 0.03 0.085" density="1000" friction="1.0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position joint="lift" kp="4000" kv="40"/>
    <position joint="close_left" kp="3000" kv="30"/>
    <position joint="close_right" kp="3000" kv="30"/>
  </actuator>
</mujoco>
"""


def write_mjcf(directory: Path, name: str, text: str) -> str:
    path = Path(directory) / f"{name}.xml"
    path.write_text(text)
    return str(path)


# ---------------------------------------------------------------------------------------------------------------------
# Scenes
# ---------------------------------------------------------------------------------------------------------------------


def _yaw(angle: float) -> tuple[float, float, float]:
    """Genesis' ``euler`` (degrees) of a turn of `angle` rad about z."""
    return (0.0, 0.0, math.degrees(angle))


def build_rigid_example(
    name: str, directory: Path, n_envs: int = 0, stepper=None, camera: bool = False, options: dict | None = None
):
    """The Genesis scene of rigid example `name`, built with `n_envs` environments.

    Parameters
    ----------
    name : str
        One of :data:`RIGID_EXAMPLES`.
    directory : Path
        Where the MJCF of the example is written.
    n_envs : int, optional
        Parallel environments. Defaults to 0.
    stepper : NedoStepper | None, optional
        Set on the solver before the build, the NeDO step if None.
    camera : bool, optional
        Add a small camera looking at the scene. Defaults to False.
    options : dict | None, optional
        More ``NedoOptions`` fields, for example ``{"precision": "fp32"}``; they override the example's. Defaults to
        None.

    Returns
    -------
    tuple
        The scene, its NeDO entities in the order added, and the camera (None without one).
    """
    ke = 3.0e4 if name in ("box_stack", "rigid_chain", "chain_on_ground") else 1.0e4
    soft = {
        "box_on_soft": {"soft_contact_ke": 1.0e4, "soft_contact_mu": 0.6},
        "cloth_on_boxes": {
            "soft_contact_ke": 1.0e3,
            "soft_contact_mu": 0.5,
            "enable_self_contact": True,
            "self_contact_margin": 0.005,
            "self_contact_gap": 0.005,
        },
        "grasp": {"soft_contact_ke": 1.0e4, "soft_contact_mu": 1.0},
    }.get(name, {})
    options = NedoOptions(
        **{"collider_contact": NedoColliderContact(ke=ke), "soft_contact_gap": 0.01, **soft, **(options or {})}
    )
    scene = create_nedo_scene(
        nedo_options=options,
        sim_options=gs.options.SimOptions(dt=EXAMPLE_DT[name], substeps=1, gravity=GRAVITY),
        show_viewer=False,
    )
    if stepper is not None:
        scene.nedo_solver.set_stepper(stepper)
    if name != "rigid_chain":
        scene.add_entity(gs.morphs.Plane(), name="ground")
    material = NedoRigid(friction=0.6, contact_ke=ke)
    entities = []
    if name == "box_stack":
        for i in range(5):
            half = (0.07 - 0.006 * i, 0.07 - 0.006 * i, 0.05)
            morph = gs.morphs.Box(
                size=tuple(2.0 * h for h in half), pos=(0.012 * i, -0.008 * i, 0.07 + 0.125 * i), euler=_yaw(0.25 * i)
            )
            entities.append(scene.add_entity(morph, material=material, name=f"box{i}"))
    elif name in ("rigid_chain", "chain_on_ground"):
        text = rigid_chain_mjcf() if name == "rigid_chain" else chain_on_ground_mjcf()
        morph = gs.morphs.MJCF(file=write_mjcf(directory, name, text))
        entities.append(scene.add_entity(morph, material=material, name="chain"))
    elif name == "box_on_soft":
        young, nu = 5.0e4, 0.3
        entities.append(
            scene.add_entity(
                NedoSoftGrid(
                    dim_x=10, dim_y=10, dim_z=4, cell_x=0.02, cell_y=0.02, cell_z=0.02, pos=(-0.1, -0.1, 0.008)
                ),
                material=NedoElastic.from_young(young, nu, density=400.0, particle_radius=0.004),
                name="block",
            )
        )
        morph = gs.morphs.Box(size=(0.1, 0.1, 0.08), pos=(0.015, -0.01, 0.2), euler=_yaw(0.4))
        entities.append(scene.add_entity(morph, material=material, name="box"))
    elif name == "cloth_on_boxes":
        for i, (x, y, h) in enumerate(((-0.12, -0.05, 0.06), (0.12, 0.06, 0.09))):
            morph = gs.morphs.Box(size=(0.14, 0.14, 2.0 * h), pos=(x, y, h + 0.005))
            entities.append(scene.add_entity(morph, material=material, name=f"box{i}"))
        ball = gs.morphs.Sphere(radius=0.05, pos=(0.0, 0.0, 0.26))
        entities.append(scene.add_entity(ball, material=material, name="ball"))
        n, cell = 44, 0.0125
        half = 0.5 * n * cell
        entities.append(
            scene.add_entity(
                NedoClothGrid(dim_x=n, dim_y=n, cell_x=cell, cell_y=cell, pos=(-half, -half, 0.42)),
                material=NedoCloth(density=0.2, particle_radius=0.003),
                name="cloth",
            )
        )
    elif name == "grasp":
        young, nu = 1.5e5, 0.3
        entities.append(
            scene.add_entity(
                NedoSoftGrid(
                    dim_x=5, dim_y=5, dim_z=5, cell_x=0.02, cell_y=0.02, cell_z=0.02, pos=(-0.05, -0.05, 0.008)
                ),
                material=NedoElastic.from_young(young, nu, density=300.0, particle_radius=0.004),
                name="cube",
            )
        )
        morph = gs.morphs.MJCF(file=write_mjcf(directory, name, grasp_mjcf()))
        # The friction of each geom is the MJCF's: 0.6 on the palm, 1.0 on the fingers
        entities.append(scene.add_entity(morph, material=NedoRigid(friction=None, contact_ke=ke), name="gripper"))
    else:
        raise ValueError(f"No rigid example named {name!r}; the examples are {RIGID_EXAMPLES}.")
    cam = None
    if camera:
        cam = scene.add_camera(res=(96, 72), pos=(0.9, -0.9, 0.7), lookat=(0.0, 0.0, 0.15), GUI=False)
    scene.build(n_envs=n_envs)
    return scene, entities, cam
