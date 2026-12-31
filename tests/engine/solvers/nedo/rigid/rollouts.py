"""Rollouts of the six NeDO rigid examples through the NeDO step, and the checks of their recordings (task S3.7).

:func:`run_example` steps a scene of :func:`~tests.engine.solvers.nedo.rigid.examples.build_rigid_example` the way the
PR's ``ExampleNeDO`` loop does (``tools/record_pr8_rigid.py`` of the recordings): one NeDO step per ``scene.step``, and
for ``grasp`` the example's ``drive`` once per frame of 1/60 s. :func:`example_criterion` is each example's
``test_final``, on the solver's arrays. :func:`load_recorded_start` puts a recording's model arrays and step-start
state into a built solver, so that a step starts from the PR's bits rather than from the float32 rounding of the
Genesis morphs (``rigid/test_model.py`` holds those within 3.1e-7 relative, which the 1e5 N/m joint rows turn into
forces of a few mN).
"""

import numpy as np
import torch

from eden.utils.geom import transform_by_quat
from tests.engine.solvers.nedo.rigid.examples import xyzw_to_wxyz_pose

#: The NeDO steps of one frame of each example: its ``substeps`` (``FRAME_DT / sim_dt``).
EXAMPLE_SUBSTEPS = {
    "box_stack": 4,
    "rigid_chain": 4,
    "chain_on_ground": 4,
    "box_on_soft": 5,
    "cloth_on_boxes": 5,
    "grasp": 5,
}
#: The steps of each example's recorded rollout.
EXAMPLE_STEPS = {
    "box_stack": 720,
    "rigid_chain": 480,
    "chain_on_ground": 720,
    "box_on_soft": 750,
    "cloth_on_boxes": 900,
    "grasp": 1200,
}
FRAME_DT = 1.0 / 60.0
#: Radius of chain_on_ground's capsules, which its criterion reads.
CAPSULE_RADIUS = 0.03


def grasp_targets(time_s: float) -> np.ndarray:
    """``Example.drive`` of ``example_nedo_grasp.py``: lower, close, lift; the targets of the lift and the two
    fingers at ``time_s``.
    """
    down = -0.135 * min(time_s / 0.8, 1.0)
    close = 0.042 * min(max((time_s - 0.9) / 0.7, 0.0), 1.0)
    up = 0.22 * min(max((time_s - 1.9) / 1.4, 0.0), 1.0)
    return np.array([down + up, close, -close], dtype=np.float32)


def run_example(scene, entities, name: str, steps: int, on_step=None) -> None:
    """Step the scene of example ``name`` ``steps`` NeDO steps from its start, as the PR's frame loop does; for grasp
    the gripper's targets are set at the start of every frame. ``on_step(n)`` runs after step ``n`` (from 1).
    """
    substeps = EXAMPLE_SUBSTEPS[name]
    time_s, n = 0.0, 0
    while n < steps:
        if name == "grasp":
            entities[-1].control_dofs_position(grasp_targets(time_s))
        for _ in range(min(substeps, steps - n)):
            scene.step()
            n += 1
            if on_step is not None:
                on_step(n)
        time_s += FRAME_DT


def body_poses(solver, env: int = 0) -> np.ndarray:
    """(N, 7) float64 wxyz poses of the bodies of environment ``env``."""
    return solver.nedo_bodies.q.to_numpy()[:, env].astype(np.float64)


def rotation_angles(q: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """(N,) angle in rad of the rotation between the quaternions of two (N, 7) poses."""
    dot = np.abs((q[:, 3:] * reference[:, 3:]).sum(axis=-1)) / (
        np.linalg.norm(q[:, 3:], axis=-1) * np.linalg.norm(reference[:, 3:], axis=-1)
    )
    return 2.0 * np.arccos(np.clip(dot, -1.0, 1.0))


def _anchor(pose: np.ndarray, local: np.ndarray) -> np.ndarray:
    return pose[:3] + transform_by_quat(np.asarray(local[:3], dtype=np.float64), np.asarray(pose[3:], dtype=np.float64))


def joint_openings(solver, env: int = 0) -> np.ndarray:
    """``ExampleNeDO.joint_gaps``: the distance in m between the two anchors of every joint between two bodies."""
    model, q = solver.rigid_model, body_poses(solver, env)
    openings = []
    for j in range(model.joint_count):
        parent, child = int(model.joint_parent[j]), int(model.joint_child[j])
        if parent < 0 or child < 0:
            continue
        a = _anchor(q[parent], model.joint_X_p[j])
        b = _anchor(q[child], model.joint_X_c[j])
        openings.append(np.linalg.norm(a - b))
    return np.array(openings)


def example_criterion(solver, name: str, env: int = 0) -> dict:
    """Each example's ``test_final`` on environment ``env``: ``{"pass": bool, "failed": [...], ...measures}``."""
    q = body_poses(solver, env)
    vel = solver.nedo_bodies.vel.to_numpy()[:, env].astype(np.float64)
    height = q[:, 2]
    checks, measures = {"finite": bool(np.isfinite(q).all() and np.isfinite(vel).all())}, {}
    if solver.n_particles:
        pos = solver.nedo_state.particles.pos.to_numpy()[:, env].astype(np.float64)
        checks["finite"] = checks["finite"] and bool(np.isfinite(pos).all())
    if name == "box_stack":
        speed = float(np.abs(vel[:, :3]).max())
        measures.update(heights=height.round(4).tolist(), speed=speed)
        checks.update(stacked=bool((np.diff(height) > 0.08).all()), above_ground=height[0] > 0.04, at_rest=speed < 0.1)
    elif name in ("rigid_chain", "chain_on_ground"):
        opening = float(joint_openings(solver, env).max())
        measures["joint_opening_m"] = opening
        checks["joints_closed"] = opening < 5.0e-3
        if name == "rigid_chain":
            measures["last_height"] = float(height[-1])
            checks["below_pivot"] = height[-1] < 1.6
        else:
            measures["heights"] = height.round(4).tolist()
            checks.update(above_ground=height.min() > CAPSULE_RADIUS - 0.01, on_ground=height.max() < 0.15)
    elif name == "box_on_soft":
        speed = float(np.abs(vel[0, :3]).max())
        measures.update(height=float(height[0]), speed=speed)
        checks.update(on_block=0.09 < height[0] < 0.14, at_rest=speed < 0.1)
    elif name == "cloth_on_boxes":
        lowest, highest = float(pos[:, 2].min()), float(pos[:, 2].max())
        measures.update(lowest=lowest, highest=highest, box_heights=height[:2].round(4).tolist())
        checks.update(
            above_ground=lowest > -0.005,
            boxes_on_ground=abs(height[0] - 0.06) < 0.01 and abs(height[1] - 0.09) < 0.01,
            over_boxes=highest > 0.12,
        )
    elif name == "grasp":
        lift = float(pos[:, 2].mean() - solver.model.particle_q[:, 2].astype(np.float64).mean())
        measures["lift"] = lift
        checks["lifted"] = lift > 0.1
    else:
        raise ValueError(f"No rigid example named {name!r}.")
    failed = [key for key, ok in checks.items() if not ok]
    return {"pass": not failed, "failed": failed, **measures}


def load_recorded_start(solver, model: dict, run: dict, step: int = 1) -> None:
    """Put a recording's model arrays (``model.pt``) and the state at the start of step ``step`` (``run``'s
    ``stepNNNN/pre/*``) into every environment of a built solver: the body and joint frames, masses and inertias,
    the shape frames and sizes, the body poses, ``q_prev`` and velocities, and the particle positions and velocities.
    """
    info, bodies = solver.nedo_rigid_info, solver.nedo_bodies
    n_envs = bodies.q.shape[1]
    pre = f"step{step:04d}/pre/"

    def put(array, value: torch.Tensor, *, pose: bool = False) -> None:
        v = xyzw_to_wxyz_pose(value) if pose else np.ascontiguousarray(value.numpy())
        array.from_numpy(v)

    def per_env(value: torch.Tensor, *, pose: bool = False) -> np.ndarray:
        v = xyzw_to_wxyz_pose(value) if pose else value.numpy()
        return np.ascontiguousarray(np.broadcast_to(v[:, None], (v.shape[0], n_envs, *v.shape[1:])))

    for field, key in (
        ("q_rest", "model/body_q"),
        ("mass", "model/body_mass"),
        ("inv_mass", "model/body_inv_mass"),
        ("inv_mass_effective", "solver/body_inv_mass_effective"),
        ("com", "model/body_com"),
        ("inertia", "model/body_inertia"),
        ("inv_inertia", "model/body_inv_inertia"),
        ("inv_inertia_effective", "solver/body_inv_inertia_effective"),
    ):
        put(getattr(info.bodies, field), model[key], pose=(field == "q_rest"))
    for field, key in (("X_p", "model/joint_X_p"), ("X_c", "model/joint_X_c"), ("axis", "model/joint_axis")):
        put(getattr(info.joints, field), model[key], pose=(field in ("X_p", "X_c")))
    for field, key in (("transform", "model/shape_transform"), ("scale", "model/shape_scale")):
        put(getattr(info.shapes, field), model[key], pose=(field == "transform"))
    bodies.q.from_numpy(per_env(run[pre + "body_q"], pose=True))
    bodies.q_prev.from_numpy(per_env(run[pre + "body_q_prev"], pose=True))
    bodies.vel.from_numpy(per_env(run[pre + "body_qd"]))
    if solver.n_particles:
        particles = solver.nedo_state.particles
        particles.pos.from_numpy(per_env(run[pre + "particle_q"]))
        particles.vel.from_numpy(per_env(run[pre + "particle_qd"]))
