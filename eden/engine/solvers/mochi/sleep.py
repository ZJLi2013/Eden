# Copyright (c) Meta Platforms, Inc. and affiliates.
# Portions of this file are derived from the "mochi" physics library (mochi_core / mochi_physics) of
# https://github.com/facebookresearch/project_superdex, licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Modified by the Eden authors: ported from C++ to Python
# (quadrants) and hosted on Genesis.
# SPDX-License-Identifier: Apache-2.0
"""Sleeping islands of the MochiSolver: islands whose bodies stay at rest stop being simulated until an awake body
comes near them or their state is set (see MochiOptions.use_sleeping).

Ported from Project SuperDex v1.2.0 (`mochi_physics/src/mochi_sleep.cpp`):
Sleep is decided per island node (an entity) and environment using a steady-state rest window heuristic:
1. Speed check: every dynamic body in the island must have been solved without diverging, and no point of its
   geometry may move faster than `sleep_max_speed` after filtering per-axis rounding noise
   (`sleep_rounding_noise_steps * eps * abs(coord) / dt`). Shapeless dynamic links with mass are judged by the
   motion of their mass (CoM + finite-rotation velocity at their radius of gyration); rods add twist speed at their
   twist radius of gyration.
2. Net displacement check: the first rest step of a window records each body's rest pose. Once consecutive rest steps
   satisfy both `sleep_min_steps` (>= 2) and `sleep_min_time`, the island sleeps only if no point moved farther than
   `sleep_max_displacement` from its rest pose after filtering per-axis rounding noise
   (`sleep_rounding_noise_steps * eps * abs(coord)`). Slow creep exceeding the displacement limit restarts the window.
3. Parking at rest: when an island goes to sleep, its velocities are zeroed immediately and its multistep integration
   history is parked at its frozen pose so a later wake starts cleanly without stale BDF2 history.

Sleeping nodes keep their conservative bounds in the broadphase, so an awake body whose bounds reach a sleeping one
joins its island and wakes the whole island before the solve.
"""

import genesis as gs
import genesis.utils.geom as gu
import quadrants as qd
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo

from eden.engine.solvers.mochi.data import (
    SOLVE_STATUS,
    MochiInfo,
    MochiIslandState,
    MochiSoftInfo,
    MochiSoftState,
    MochiState,
)
from eden.engine.solvers.mochi.kinematics import func_joint_q_end
from eden.engine.solvers.mochi.lie import skew
from eden.engine.solvers.mochi.skinned import MochiSkinnedInfo, MochiSkinnedState


@qd.func
def func_sync_asleep_flags(
    i_b: int,
    n_rigid_entities: int,
    mochi_state: MochiState,
    soft_state: MochiSoftState,
    island_state: MochiIslandState,
    has_soft: qd.template(),
):
    """Copy the sleep state of the nodes of an environment to its links and deformable entities."""
    n_links = island_state.links_node.shape[0]
    for i_l in range(n_links):
        i_n = island_state.links_node[i_l]
        is_asleep = False
        if i_n >= 0:
            is_asleep = island_state.nodes_is_asleep[i_n, i_b]
        mochi_state.links_is_asleep[i_l, i_b] = is_asleep
    if qd.static(has_soft):
        for i_e in range(soft_state.entities_is_asleep.shape[0]):
            soft_state.entities_is_asleep[i_e, i_b] = island_state.nodes_is_asleep[n_rigid_entities + i_e, i_b]


@qd.func
def func_wake_islands(
    i_b: int,
    n_rigid_entities: int,
    mochi_state: MochiState,
    soft_state: MochiSoftState,
    island_state: MochiIslandState,
    has_soft: qd.template(),
):
    """Wake every sleeping node of an environment whose island also holds an awake node, which happens when the bounds
    of an awake body reach a sleeping one. Islands made of sleeping nodes alone stay asleep.
    """
    n_nodes = island_state.nodes_parent.shape[0]
    for i_isl in range(island_state.n_islands[i_b]):
        island_state.islands_is_awake[i_isl, i_b] = False
    for i_n in range(n_nodes):
        if not island_state.nodes_is_asleep[i_n, i_b]:
            i_isl = island_state.nodes_island[i_n, i_b]
            island_state.islands_is_awake[i_isl, i_b] = True
    for i_n in range(n_nodes):
        i_isl = island_state.nodes_island[i_n, i_b]
        if island_state.nodes_is_asleep[i_n, i_b] and island_state.islands_is_awake[i_isl, i_b]:
            island_state.nodes_is_asleep[i_n, i_b] = False
            island_state.nodes_rest_steps[i_n, i_b] = 0
            island_state.nodes_rest_time[i_n, i_b] = 0.0
            island_state.nodes_has_rest_pose[i_n, i_b] = False
    func_sync_asleep_flags(i_b, n_rigid_entities, mochi_state, soft_state, island_state, has_soft)


@qd.func
def _above_rounding_noise(motion, position, noise_per_m):
    # A large offset along one axis cannot introduce coordinate rounding on another.
    # Keep the Euclidean speed/displacement threshold for all remaining components.
    result = motion
    for k in qd.static(range(3)):
        if qd.abs(motion[k]) <= noise_per_m * qd.abs(position[k]):
            result[k] = 0.0
    return result


@qd.func
def _link_speed(
    i_l: int,
    i_b: int,
    dyn_state: DynState,
    dyn_info: DynInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    rigid_config: qd.template(),
    noise_per_m,
):
    """Return ``(speed, is_shapeless_mass)`` for a dynamic link.

    Shapeless links with positive mass are judged by the motion of their mass (CoM speed plus finite-rotation speed
    at the radius of gyration); shaped links (and massless shapeless links, whose local box is the origin) are judged
    by the maximum speed over the 8 corners of their local geometry AABB.
    """
    EPS = mochi_info.EPS[None]
    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    com_local = dyn_info.links.inertial_pos[I_l]
    pos = dyn_state.links.pos[i_l, i_b]
    quat = dyn_state.links.quat[i_l, i_b]
    R = gu.qd_quat_to_R(quat, EPS)
    v_com = mochi_state.links_vel[i_l, i_b]
    F = skew(mochi_state.links_ang[i_l, i_b]) + mochi_state.links_vsym[i_l, i_b]
    FR = F @ R

    has_samples = mochi_info.links.sample_end[i_l] > mochi_info.links.sample_start[i_l]
    mass = mochi_info.links.mass[i_l]
    is_shapeless_mass = (not has_samples) and (mass > 0.0)

    speed = gs.qd_float(0.0)
    if is_shapeless_mass:
        S = mochi_info.links.second_moment[i_l]
        AS = FR @ S
        rot_speed_sq = gs.qd_float(0.0)
        for r, c in qd.static(qd.ndrange(3, 3)):
            rot_speed_sq += FR[r, c] * AS[r, c]
        com_world = pos + R @ com_local
        speed = _above_rounding_noise(v_com, com_world, noise_per_m).norm() + qd.sqrt(qd.abs(rot_speed_sq) / mass)
    else:
        lo = mochi_info.links.sleep_aabb_min[i_l]
        hi = mochi_info.links.sleep_aabb_max[i_l]
        max_speed_sq = gs.qd_float(0.0)
        for corner in qd.static(range(8)):
            p = qd.Vector(
                [
                    hi[0] if (corner & 1) else lo[0],
                    hi[1] if (corner & 2) else lo[1],
                    hi[2] if (corner & 4) else lo[2],
                ],
                dt=gs.qd_float,
            )
            v_p = v_com + FR @ (p - com_local)
            motion = _above_rounding_noise(v_p, pos + R @ p, noise_per_m)
            max_speed_sq = qd.max(max_speed_sq, motion.norm_sqr())
        speed = qd.sqrt(max_speed_sq)

    return speed, is_shapeless_mass


@qd.func
def _link_displacement(
    i_l: int,
    i_b: int,
    is_shapeless_mass,
    dyn_state: DynState,
    dyn_info: DynInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    rigid_config: qd.template(),
    noise_per_m,
):
    """Largest displacement [m] of a dynamic link since its recorded rest pose."""
    EPS = mochi_info.EPS[None]
    I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
    pos = dyn_state.links.pos[i_l, i_b]
    quat = dyn_state.links.quat[i_l, i_b]
    rest_pos = mochi_state.links_rest_pos[i_l, i_b]
    rest_quat = mochi_state.links_rest_quat[i_l, i_b]
    R = gu.qd_quat_to_R(quat, EPS)
    R_rest = gu.qd_quat_to_R(rest_quat, EPS)

    disp = gs.qd_float(0.0)
    if is_shapeless_mass:
        com_local = dyn_info.links.inertial_pos[I_l]
        com_now = pos + R @ com_local
        com_rest = rest_pos + R_rest @ com_local
        com_dist = _above_rounding_noise(com_now - com_rest, com_now, noise_per_m).norm()
        q_rel = gu.qd_quat_mul(gu.qd_inv_quat(rest_quat), quat)
        rotvec = gu.qd_quat_to_rotvec(q_rel)
        inertia = mochi_info.links.inertia[i_l]
        moment = rotvec.dot(inertia @ rotvec)
        disp = com_dist + qd.sqrt(qd.abs(moment) / mochi_info.links.mass[i_l])
    else:
        lo = mochi_info.links.sleep_aabb_min[i_l]
        hi = mochi_info.links.sleep_aabb_max[i_l]
        max_disp_sq = gs.qd_float(0.0)
        for corner in qd.static(range(8)):
            p = qd.Vector(
                [
                    hi[0] if (corner & 1) else lo[0],
                    hi[1] if (corner & 2) else lo[1],
                    hi[2] if (corner & 4) else lo[2],
                ],
                dt=gs.qd_float,
            )
            world = pos + R @ p
            d = _above_rounding_noise(world - (rest_pos + R_rest @ p), world, noise_per_m)
            max_disp_sq = qd.max(max_disp_sq, d.norm_sqr())
        disp = qd.sqrt(max_disp_sq)
    return disp


@qd.func
def func_update_sleep(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    n_rigid_entities: int,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    island_state: MochiIslandState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    has_soft: qd.template(),
    has_rod: qd.template(),
    has_nested_soft: qd.template(),
):
    """Judge every awake node's last solve under the steady-state rest window heuristic and put settled islands to
    sleep (parking their velocities and clearing their multistep integration history).
    """
    n_nodes = island_state.nodes_parent.shape[0]
    n_links = island_state.links_node.shape[0]
    n_joints = dyn_info.joints.type.shape[0]
    dt = mochi_info.dt[None]
    min_steps = mochi_info.sleep_min_steps[None]
    min_time = mochi_info.sleep_min_time[None]
    max_speed = mochi_info.sleep_max_speed[None]
    max_disp = mochi_info.sleep_max_displacement[None]
    rounding_disp_per_m = mochi_info.sleep_rounding_noise_steps[None] * mochi_info.sleep_real_eps[None]
    rounding_speed_per_m = rounding_disp_per_m / dt
    EPS = mochi_info.EPS[None]

    # Reset per-step scratch flags.
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_n, i_slot in qd.ndrange(n_nodes, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_nodes, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        island_state.nodes_is_restless[i_n, i_b] = False
        island_state.nodes_exceeded_disp[i_n, i_b] = False
        island_state.nodes_record_rest_pose[i_n, i_b] = False
        island_state.nodes_just_slept[i_n, i_b] = False

    # 1. Judge dynamic rigid / articulated links (speed and displacement from rest pose).
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_slot in qd.ndrange(n_links, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_links, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        i_n = island_state.links_node[i_l]
        if i_n >= 0 and mochi_info.links.is_dynamic[i_l] and not island_state.nodes_is_asleep[i_n, i_b]:
            speed, is_shapeless_mass = _link_speed(
                i_l, i_b, dyn_state, dyn_info, mochi_info, mochi_state, rigid_config, rounding_speed_per_m
            )
            # Negated <= so NaN fails the check.
            if not (speed >= 0.0 and speed <= max_speed):
                island_state.nodes_is_restless[i_n, i_b] = True
            elif island_state.nodes_has_rest_pose[i_n, i_b]:
                disp = _link_displacement(
                    i_l,
                    i_b,
                    is_shapeless_mass,
                    dyn_state,
                    dyn_info,
                    mochi_info,
                    mochi_state,
                    rigid_config,
                    rounding_disp_per_m,
                )
                if not (disp <= max_disp):
                    island_state.nodes_exceeded_disp[i_n, i_b] = True

    # 2. Judge deformable vertices (solids, shells, rods) and rod twist/frame axes.
    if qd.static(has_soft):
        n_verts = soft_state.verts_pos.shape[0]
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_v, i_slot in qd.ndrange(n_verts, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_verts, 1):
            i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
            i_e = soft_info.verts_entity_idx[i_v]
            i_n = n_rigid_entities + i_e
            if not island_state.nodes_is_asleep[i_n, i_b]:
                pos = soft_state.verts_pos[i_v, i_b]
                vel = soft_state.verts_vel[i_v, i_b]
                if qd.static(has_nested_soft):  # noqa: SIM102
                    if skinned_info.soft_is_nested[i_e]:
                        pos = skinned_state.soft_verts_posed_pos[i_v, i_b]
                        vel = skinned_state.soft_verts_posed_vel[i_v, i_b]
                speed = _above_rounding_noise(vel, pos, rounding_speed_per_m).norm()
                if not (speed >= 0.0 and speed <= max_speed):
                    island_state.nodes_is_restless[i_n, i_b] = True
                elif island_state.nodes_has_rest_pose[i_n, i_b]:
                    delta = pos - soft_state.verts_rest_pose[i_v, i_b]
                    disp = _above_rounding_noise(delta, pos, rounding_disp_per_m).norm()
                    if not (disp <= max_disp):
                        island_state.nodes_exceeded_disp[i_n, i_b] = True

        if qd.static(has_rod):
            n_rod_elems = soft_state.rod_elems_H.shape[0]
            qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
            for i_r, i_slot in (
                qd.ndrange(n_rod_elems, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_rod_elems, 1)
            ):
                i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
                if soft_info.rod_elems_L[i_r] <= 0.0:
                    continue
                i_e = soft_info.rod_elems_entity_idx[i_r]
                i_n = n_rigid_entities + i_e
                if not island_state.nodes_is_asleep[i_n, i_b]:
                    v = soft_info.rod_elems_v[i_r]
                    p0 = soft_state.verts_pos[v[0], i_b]
                    p1 = soft_state.verts_pos[v[1], i_b]
                    twist_radius = qd.sqrt(
                        qd.max(soft_info.entities_rot_inertia[i_e], 0.0) / qd.max(soft_info.entities_rho[i_e], EPS)
                    )
                    seg_speed = qd.max(
                        _above_rounding_noise(soft_state.verts_vel[v[0], i_b], p0, rounding_speed_per_m).norm(),
                        _above_rounding_noise(soft_state.verts_vel[v[1], i_b], p1, rounding_speed_per_m).norm(),
                    ) + twist_radius * qd.abs(soft_state.rod_elems_twist_vel[i_r, i_b])
                    if not (seg_speed >= 0.0 and seg_speed <= max_speed):
                        island_state.nodes_is_restless[i_n, i_b] = True
                    elif island_state.nodes_has_rest_pose[i_n, i_b]:
                        v_disp = qd.max(
                            _above_rounding_noise(
                                p0 - soft_state.verts_rest_pose[v[0], i_b], p0, rounding_disp_per_m
                            ).norm(),
                            _above_rounding_noise(
                                p1 - soft_state.verts_rest_pose[v[1], i_b], p1, rounding_disp_per_m
                            ).norm(),
                        )
                        axis_disp = (
                            twist_radius
                            * (soft_state.rod_elems_axis[i_r, i_b] - soft_state.rod_elems_rest_axis[i_r, i_b]).norm()
                        )
                        if not (v_disp + axis_disp <= max_disp):
                            island_state.nodes_exceeded_disp[i_n, i_b] = True

    # 3. Advance per-node rest windows and decide island sleep transitions.
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_slot in range(n_envs[None]) if qd.static(not per_env) else range(1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        is_diverged = mochi_state.status[i_b] == SOLVE_STATUS.DIVERGED
        for i_n in range(n_nodes):
            if not island_state.nodes_is_asleep[i_n, i_b]:
                if is_diverged or island_state.nodes_is_restless[i_n, i_b]:
                    island_state.nodes_rest_steps[i_n, i_b] = 0
                    island_state.nodes_rest_time[i_n, i_b] = 0.0
                    island_state.nodes_has_rest_pose[i_n, i_b] = False
                elif not island_state.nodes_has_rest_pose[i_n, i_b]:
                    # First rest solve of a new window: record rest pose; its duration does not count toward min_time.
                    island_state.nodes_rest_steps[i_n, i_b] = 1
                    island_state.nodes_rest_time[i_n, i_b] = 0.0
                    island_state.nodes_has_rest_pose[i_n, i_b] = True
                    island_state.nodes_record_rest_pose[i_n, i_b] = True
                else:
                    steps = qd.min(island_state.nodes_rest_steps[i_n, i_b] + 1, min_steps)
                    rtime = qd.min(island_state.nodes_rest_time[i_n, i_b] + dt, min_time)
                    if steps >= min_steps and rtime >= min_time and island_state.nodes_exceeded_disp[i_n, i_b]:
                        # Slow creep exceeded max displacement over the window: start a fresh window from this pose.
                        island_state.nodes_rest_steps[i_n, i_b] = 1
                        island_state.nodes_rest_time[i_n, i_b] = 0.0
                        island_state.nodes_record_rest_pose[i_n, i_b] = True
                    else:
                        island_state.nodes_rest_steps[i_n, i_b] = steps
                        island_state.nodes_rest_time[i_n, i_b] = rtime

        for i_isl in range(island_state.n_islands[i_b]):
            island_state.islands_is_awake[i_isl, i_b] = False
        for i_n in range(n_nodes):
            if not island_state.nodes_is_asleep[i_n, i_b]:
                ready = (
                    island_state.nodes_rest_steps[i_n, i_b] >= min_steps
                    and island_state.nodes_rest_time[i_n, i_b] >= min_time
                    and not island_state.nodes_record_rest_pose[i_n, i_b]
                )
                if not ready:
                    i_isl = island_state.nodes_island[i_n, i_b]
                    island_state.islands_is_awake[i_isl, i_b] = True
        for i_n in range(n_nodes):
            i_isl = island_state.nodes_island[i_n, i_b]
            if not island_state.islands_is_awake[i_isl, i_b] and not island_state.nodes_is_asleep[i_n, i_b]:
                island_state.nodes_is_asleep[i_n, i_b] = True
                island_state.nodes_has_rest_pose[i_n, i_b] = False
                island_state.nodes_just_slept[i_n, i_b] = True
        func_sync_asleep_flags(i_b, n_rigid_entities, mochi_state, soft_state, island_state, has_soft)

    # 4. Snapshot rest poses for nodes starting a rest window, and park newly-sleeping nodes at rest
    # (clearing their velocities and multistep integration history so a later wake starts from the frozen pose).
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_l, i_slot in qd.ndrange(n_links, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_links, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        i_n = island_state.links_node[i_l]
        if i_n >= 0 and mochi_info.links.is_dynamic[i_l]:
            if island_state.nodes_record_rest_pose[i_n, i_b]:
                mochi_state.links_rest_pos[i_l, i_b] = dyn_state.links.pos[i_l, i_b]
                mochi_state.links_rest_quat[i_l, i_b] = dyn_state.links.quat[i_l, i_b]
            if island_state.nodes_just_slept[i_n, i_b]:
                z3 = qd.Vector.zero(gs.qd_float, 3)
                z33 = qd.Matrix.zero(gs.qd_float, 3, 3)
                mochi_state.links_vel[i_l, i_b] = z3
                mochi_state.links_ang[i_l, i_b] = z3
                mochi_state.links_vsym[i_l, i_b] = z33
                mochi_state.links_vel_prev[0, i_l, i_b] = z3
                mochi_state.links_ang_prev[0, i_l, i_b] = z3
                mochi_state.links_vsym_prev[0, i_l, i_b] = z33

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_j, i_slot in qd.ndrange(n_joints, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_joints, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
        joint_type = dyn_info.joints.type[I_j]
        if joint_type == gs.JOINT_TYPE.FIXED:
            continue
        dof_start = dyn_info.joints.dof_start[I_j]
        i_n = island_state.dofs_node[dof_start]
        if island_state.nodes_just_slept[i_n, i_b]:
            q_start = dyn_info.joints.q_start[I_j]
            q_end = func_joint_q_end(q_start, joint_type)
            for i_q in range(q_start, q_end):
                mochi_state.qpos_prev[0, i_q, i_b] = rigid_info.qpos[i_q, i_b]
            for i_d in range(dof_start, dyn_info.joints.dof_end[I_j]):
                dyn_state.dofs.vel[i_d, i_b] = 0.0
                mochi_state.dofs_vel_prev[0, i_d, i_b] = 0.0

    if qd.static(has_soft):
        n_verts = soft_state.verts_pos.shape[0]
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_v, i_slot in qd.ndrange(n_verts, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_verts, 1):
            i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
            i_e = soft_info.verts_entity_idx[i_v]
            i_n = n_rigid_entities + i_e
            if island_state.nodes_record_rest_pose[i_n, i_b]:
                rest_p = soft_state.verts_pos[i_v, i_b]
                if qd.static(has_nested_soft):  # noqa: SIM102
                    if skinned_info.soft_is_nested[i_e]:
                        rest_p = skinned_state.soft_verts_posed_pos[i_v, i_b]
                soft_state.verts_rest_pose[i_v, i_b] = rest_p
            if island_state.nodes_just_slept[i_n, i_b]:
                z3 = qd.Vector.zero(gs.qd_float, 3)
                soft_state.verts_vel[i_v, i_b] = z3
                soft_state.verts_pos_prev[0, i_v, i_b] = soft_state.verts_pos[i_v, i_b]
                soft_state.verts_vel_prev[0, i_v, i_b] = z3
                if qd.static(has_nested_soft):  # noqa: SIM102
                    if skinned_info.soft_is_nested[i_e]:
                        skinned_state.soft_verts_posed_vel[i_v, i_b] = z3
                        skinned_state.soft_verts_posed_pos_prev[0, i_v, i_b] = skinned_state.soft_verts_posed_pos[
                            i_v, i_b
                        ]
                        skinned_state.soft_verts_posed_vel_prev[0, i_v, i_b] = z3
        if qd.static(has_rod):
            n_rod_elems = soft_state.rod_elems_H.shape[0]
            qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
            for i_r, i_slot in (
                qd.ndrange(n_rod_elems, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_rod_elems, 1)
            ):
                i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
                if soft_info.rod_elems_L[i_r] <= 0.0:
                    continue
                i_n = n_rigid_entities + soft_info.rod_elems_entity_idx[i_r]
                if island_state.nodes_record_rest_pose[i_n, i_b]:
                    soft_state.rod_elems_rest_axis[i_r, i_b] = soft_state.rod_elems_axis[i_r, i_b]
                if island_state.nodes_just_slept[i_n, i_b]:
                    soft_state.rod_elems_twist[i_r, i_b] = 0.0
                    soft_state.rod_elems_twist_vel[i_r, i_b] = 0.0
                    soft_state.rod_elems_twist_prev[0, i_r, i_b] = 0.0
                    soft_state.rod_elems_twist_vel_prev[0, i_r, i_b] = 0.0


@qd.kernel
def kernel_update_sleep(
    n_rigid_entities: int,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    island_state: MochiIslandState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    has_soft: qd.template(),
    has_rod: qd.template(),
    has_nested_soft: qd.template(),
):
    func_update_sleep(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        n_rigid_entities,
        dyn_state,
        dyn_info,
        rigid_info,
        mochi_info,
        mochi_state,
        soft_info,
        soft_state,
        island_state,
        skinned_info,
        skinned_state,
        rigid_config,
        has_soft,
        has_rod,
        has_nested_soft,
    )


@qd.kernel
def kernel_wake_nodes(
    envs_idx: qd.types.ndarray(),
    idx: qd.types.ndarray(),
    n_rigid_entities: int,
    idx_node: qd.types.ndarray(),
    mochi_state: MochiState,
    soft_state: MochiSoftState,
    island_state: MochiIslandState,
    rigid_config: qd.template(),
    has_soft: qd.template(),
):
    """Wake the island nodes of the given items in the given environments and restart their rest windows.

    `idx` selects items (degrees of freedom, or nodes themselves) and `idx_node` maps every item to its island node.
    The island of a woken node wakes with it at the next step (see func_wake_islands).
    """
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        for i_ in range(idx.shape[0]):
            i_x = idx[i_]
            i_n = idx_node[i_x]
            island_state.nodes_is_asleep[i_n, i_b] = False
            island_state.nodes_rest_steps[i_n, i_b] = 0
            island_state.nodes_rest_time[i_n, i_b] = 0.0
            island_state.nodes_has_rest_pose[i_n, i_b] = False
        func_sync_asleep_flags(i_b, n_rigid_entities, mochi_state, soft_state, island_state, has_soft)
