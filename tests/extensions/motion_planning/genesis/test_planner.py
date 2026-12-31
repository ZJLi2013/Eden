"""``GenesisPlanner`` on a Franka arm beside a fixed obstacle box across joint-space, Cartesian, and batched calls."""

from __future__ import annotations

# isort: off
import eden as en
# isort: on

import genesis as gs
import pytest
import torch

from eden.extensions.motion_planning import GenesisPlanner, MOTION_PLANNER_REGISTRY
from eden.options import EnvOptions, SceneOptions
from eden.options.entities import BoxOptions
from eden.options.extensions.motion_planning import PlannerOptions
from eden.utils.configs import EdenConfig
from tests.support.envs import build_env

BOX_POS = (0.45, 0.0, 0.12)
DOWN = torch.tensor([[0.0, 1.0, 0.0, 0.0]])  # wxyz: the hand pointing at the floor


@pytest.fixture(scope="module")
def env():
    config = EdenConfig(
        env_options=EnvOptions(num_envs=2, env_spacing=(2.0, 2.0)),
        scene_options=SceneOptions(
            robot=en.robots.FrankaEmikaPanda(),
            table=BoxOptions(size=(1.0, 1.2, 0.05), fixed=True, default_root_pos=(0.45, 0.0, -0.025)),
            box=BoxOptions(size=(0.30, 0.08, 0.24), fixed=True, default_root_pos=BOX_POS),
        ),
    )
    return build_env(config, reset=True)


@pytest.fixture(scope="module")
def planner(env):
    return GenesisPlanner(env, PlannerOptions(entity_name="robot", ee_link_name="hand"))


def _goal(env, pos, env_idx: int = 0) -> torch.Tensor:
    robot = env.entities["robot"]
    return robot.inverse_kinematics(
        links_name="hand",
        poss=torch.tensor([pos], device=env.device),
        quats=DOWN.to(env.device),
        envs_idx=[env_idx],
    )[0]


def _collision_pairs(robot, env_idx: int) -> set[tuple[int, int]]:
    pairs = robot.detect_collision(envs_idx=[env_idx])[0]
    valid = (pairs[:, 0] >= 0) & (pairs[:, 1] >= 0)
    return {(int(a), int(b)) for a, b in pairs[valid].tolist()}


def test_motion_planner_registry_populates_genesis_planner():
    assert MOTION_PLANNER_REGISTRY.get("genesis_planner") is GenesisPlanner


def test_joint_space_plan_runs_from_start_to_goal_within_limits_and_preserves_scene(env, planner):
    robot = env.entities["robot"]
    start = robot.get_qpos(envs_idx=[0])[0].clone()
    goal = _goal(env, (0.42, 0.28, 0.32), env_idx=0)
    goal[7:] = start[7:]

    path = planner.plan_motion(qpos_goal=goal, num_waypoints=25, envs_idx=[0], seed=1)

    assert path.is_valid.shape == (1,) and bool(path.is_valid[0].item())
    assert path.qpos.shape == (25, 1, robot.n_qs)
    assert path.dofs_vel.shape == (25, 1, robot.n_qs)
    assert path.dofs_acc.shape == (25, 1, robot.n_qs)
    traj = path.qpos[:, 0, :].to(start.device)
    torch.testing.assert_close(traj[0], start, atol=1e-4, rtol=0.0)
    torch.testing.assert_close(traj[-1], goal.to(start.device), atol=1e-3, rtol=0.0)
    lower, upper = (limit[0].to(start.device) for limit in robot.get_qpos_limit(0))
    assert ((traj >= lower - 1e-4) & (traj <= upper + 1e-4)).all()
    # Scratch-buffer planning must leave the live robot untouched.
    torch.testing.assert_close(robot.get_qpos(envs_idx=[0])[0], start)


def test_cartesian_goal_plan_reaches_target_pose_across_batched_envs(env, planner):
    robot = env.entities["robot"]
    hand = robot.get_link("hand")
    goal_pos = torch.tensor([[0.42, 0.28, 0.32], [0.42, -0.28, 0.32]], device=env.device)
    goal_quat = DOWN.to(env.device).repeat(2, 1)

    path = planner.plan_motion(goal_pos=goal_pos, goal_quat=goal_quat, num_waypoints=30, seed=2)

    assert path.is_valid.shape == (2,) and bool(path.is_valid.all().item())
    assert path.qpos.shape == (30, 2, robot.n_qs)
    saved = robot.get_qpos().clone()
    try:
        robot.set_qpos(path.qpos[-1], zero_velocity=False)
        reached = hand.get_pos()
        err_m = torch.linalg.norm(reached - goal_pos, dim=-1)
        assert float(err_m.max().item()) < 0.01
    finally:
        robot.set_qpos(saved, zero_velocity=False)


def test_obstacle_avoidance_is_collision_free_along_dense_sweep(env, planner):
    robot = env.entities["robot"]
    saved = robot.get_qpos(envs_idx=[0])[0].clone()
    base_mask = _collision_pairs(robot, 0)
    try:
        # Start on the -Y side of the barrier box and plan to the +Y side.
        q_start = _goal(env, (0.44, -0.28, 0.20), env_idx=0)
        q_start[7:] = saved[7:]
        goal_pos = torch.tensor([0.44, 0.28, 0.20], device=env.device)
        goal_quat = DOWN[0].to(env.device)

        path = planner.plan_motion(
            qpos_start=q_start,
            goal_pos=goal_pos,
            goal_quat=goal_quat,
            num_waypoints=40,
            safety_margin=0.005,
            envs_idx=[0],
            seed=3,
        )
        assert bool(path.is_valid[0].item())
        traj = path.qpos[:, 0, :]
        for t in range(traj.shape[0]):
            robot.set_qpos(traj[t], zero_velocity=False, envs_idx=[0])
            assert not (_collision_pairs(robot, 0) - base_mask), f"collision at waypoint {t}"
    finally:
        robot.set_qpos(saved, zero_velocity=False, envs_idx=[0])


def test_infeasible_goal_inside_obstacle_is_rejected_and_ignore_collision_bypasses_it(env, planner):
    # Target hand pose embedded right inside the obstacle box.
    in_box_pos = torch.tensor([BOX_POS[0], BOX_POS[1], BOX_POS[2] + 0.02], device=env.device)
    goal_quat = DOWN[0].to(env.device)

    rejected = planner.plan_motion(goal_pos=in_box_pos, goal_quat=goal_quat, envs_idx=[0], max_retry=0, seed=4)
    assert not bool(rejected.is_valid[0].item())

    bypassed = planner.plan_motion(
        goal_pos=in_box_pos, goal_quat=goal_quat, ignore_collision=True, num_waypoints=10, envs_idx=[0], seed=4
    )
    assert bool(bypassed.is_valid[0].item())
    assert bypassed.qpos.shape[0] == 10


def test_default_retiming_scalar_envs_idx_and_carried_entity(env, planner):
    robot = env.entities["robot"]
    # Scalar envs_idx=0 still returns a batched (N, 1, n_cols) trajectory; num_waypoints=None uses scene dt.
    goal_pos = torch.tensor([0.42, 0.28, 0.32], device=env.device)
    goal_quat = DOWN[0].to(env.device)

    path = planner.plan_motion(goal_pos=goal_pos, goal_quat=goal_quat, num_waypoints=None, envs_idx=0, seed=5)
    assert path.is_valid.shape == (1,) and bool(path.is_valid[0].item())
    assert path.qpos.ndim == 3 and path.qpos.shape[1] == 1 and path.qpos.shape[2] == robot.n_qs
    assert path.qpos.shape[0] >= 2
    assert float(path.dt[0].item()) > 0.0 and torch.isfinite(path.qpos).all()

    # Carrying a small non-articulated prop rigidly attached to the hand succeeds cleanly.
    prop_env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=1),
            scene_options=SceneOptions(
                robot=en.robots.FrankaEmikaPanda(),
                prop=BoxOptions(size=(0.04, 0.04, 0.04), fixed=False, default_root_pos=(0.52, 0.0, 0.26)),
            ),
        ),
        reset=True,
    )
    try:
        prop_planner = GenesisPlanner(prop_env, PlannerOptions(entity_name="robot", ee_link_name="hand"))
        carried = prop_planner.plan_motion(
            goal_pos=torch.tensor([0.44, 0.22, 0.42], device=prop_env.device),
            goal_quat=DOWN[0].to(prop_env.device),
            num_waypoints=12,
            envs_idx=0,
            with_entity_name="prop",
            seed=5,
        )
        assert carried.is_valid.shape == (1,) and bool(carried.is_valid[0].item())
    finally:
        prop_env.destroy()


def test_reordered_and_subset_dofs_name_round_trip_in_eden_column_order():
    franka = en.robots.FrankaEmikaPanda()
    reversed_dofs = list(reversed(franka.dofs_name))
    reordered_env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=1),
            scene_options=SceneOptions(
                robot=en.robots.FrankaEmikaPanda(dofs_name=reversed_dofs),
            ),
        ),
        reset=True,
    )
    try:
        robot = reordered_env.entities["robot"]
        reordered_planner = GenesisPlanner(reordered_env, PlannerOptions(entity_name="robot", ee_link_name="hand"))
        start = robot.get_qpos(envs_idx=[0])[0].clone()
        goal = start.clone()
        # Move joint1 (now at the last Eden column because dofs_name is reversed) by +0.35 rad.
        goal[-1] += 0.35

        path = reordered_planner.plan_motion(qpos_goal=goal, num_waypoints=12, envs_idx=[0], seed=6)
        assert bool(path.is_valid[0].item())
        assert path.qpos.shape == (12, 1, len(reversed_dofs))
        torch.testing.assert_close(path.qpos[0, 0].to(start.device), start, atol=1e-4, rtol=0.0)
        torch.testing.assert_close(path.qpos[-1, 0].to(start.device), goal, atol=1e-3, rtol=0.0)
        # Only the Eden joint1 column (last column) moved materially.
        assert float((path.qpos[-1, 0, :-1].to(start.device) - start[:-1]).abs().max().item()) < 1e-2
    finally:
        reordered_env.destroy()

    # Subset of DOFs (7 arm joints only, omitting the 2 gripper fingers)
    arm_only = franka.dofs_name[:7]
    arm_set = set(arm_only)
    subset_franka = franka.model_copy(
        update={
            "dofs_name": arm_only,
            "default_dofs_pos": {k: v for k, v in (franka.default_dofs_pos or {}).items() if k in arm_set},
            "default_dofs_kp": {k: v for k, v in (franka.default_dofs_kp or {}).items() if k in arm_set},
            "default_dofs_kd": {k: v for k, v in (franka.default_dofs_kd or {}).items() if k in arm_set},
            "default_dofs_force_limits": {
                k: v for k, v in (franka.default_dofs_force_limits or {}).items() if k in arm_set
            },
            "default_dofs_armature": {k: v for k, v in (franka.default_dofs_armature or {}).items() if k in arm_set},
        }
    )
    subset_env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=1),
            scene_options=SceneOptions(robot=subset_franka),
        ),
        reset=True,
    )
    try:
        robot = subset_env.entities["robot"]
        subset_planner = GenesisPlanner(subset_env, PlannerOptions(entity_name="robot", ee_link_name="hand"))
        start = robot.get_qpos(envs_idx=[0])[0].clone()
        goal = start.clone()
        goal[0] += 0.30

        path = subset_planner.plan_motion(qpos_goal=goal, num_waypoints=10, envs_idx=[0], seed=7)
        assert bool(path.is_valid[0].item())
        assert path.qpos.shape == (10, 1, 7)
        torch.testing.assert_close(path.qpos[0, 0].to(start.device), start, atol=1e-4, rtol=0.0)
        torch.testing.assert_close(path.qpos[-1, 0].to(start.device), goal, atol=1e-3, rtol=0.0)
    finally:
        subset_env.destroy()


def test_constructor_and_plan_motion_fail_fast_on_bad_config_or_arguments(env, planner):
    with pytest.raises(KeyError, match="no_such_entity"):
        GenesisPlanner(env, PlannerOptions(entity_name="no_such_entity"))

    with pytest.raises(ValueError, match="0 DOFs"):
        GenesisPlanner(env, PlannerOptions(entity_name="box"))

    with pytest.raises(gs.GenesisException, match="no_such_link"):
        GenesisPlanner(env, PlannerOptions(entity_name="robot", ee_link_name="no_such_link"))

    with pytest.raises(ValueError, match="max_retry"):
        GenesisPlanner(env, PlannerOptions(entity_name="robot", max_retry=-1))

    with pytest.raises(ValueError, match="max_retry"):
        GenesisPlanner(env, PlannerOptions(entity_name="robot", max_retry=True))

    with pytest.raises(ValueError, match="safety_margin"):
        GenesisPlanner(env, PlannerOptions(entity_name="robot", safety_margin=-0.01))

    with pytest.raises(ValueError, match="safety_margin"):
        GenesisPlanner(env, PlannerOptions(entity_name="robot", safety_margin=False))

    with pytest.raises(ValueError, match="Pass exactly one"):
        planner.plan_motion()

    q0 = env.entities["robot"].get_qpos(envs_idx=[0])[0]
    with pytest.raises(ValueError, match="Pass exactly one"):
        planner.plan_motion(qpos_goal=q0, goal_pos=torch.tensor([0.4, 0.2, 0.3], device=env.device))

    for bad_n in (0, 1, -5, True):
        with pytest.raises(ValueError, match="num_waypoints"):
            planner.plan_motion(qpos_goal=q0, num_waypoints=bad_n)

    with pytest.raises(ValueError, match="goal_link_name"):
        planner.plan_motion(qpos_goal=q0, goal_link_name="hand")

    with pytest.raises(ValueError, match="ee_link_name"):
        planner.plan_motion(qpos_goal=q0, ee_link_name="hand")

    with pytest.raises(ValueError, match="ee_link_name"):
        planner.plan_motion(goal_pos=torch.tensor([0.4, 0.2, 0.3], device=env.device), ee_link_name="hand")

    bare_planner = GenesisPlanner(env, PlannerOptions(entity_name="robot"))
    with pytest.raises(ValueError, match="goal_link_name"):
        bare_planner.plan_motion(goal_pos=torch.tensor([0.4, 0.2, 0.3], device=env.device))

    with pytest.raises(ValueError, match="ee_link_name"):
        bare_planner.plan_motion(qpos_goal=q0, with_entity_name="box")

    with pytest.raises(KeyError, match="with_entity_name"):
        planner.plan_motion(qpos_goal=q0, with_entity_name="nonexistent_prop")

    with pytest.raises(ValueError, match="planning robot itself"):
        planner.plan_motion(qpos_goal=q0, with_entity_name="robot")
