# Copyright (c) Meta Platforms, Inc. and affiliates.
# Portions of this file are derived from the "mochi" physics library (mochi_core / mochi_physics) of
# https://github.com/facebookresearch/project_superdex, licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Modified by the Eden authors: ported from C++ to Python
# (quadrants) and hosted on Genesis.
# SPDX-License-Identifier: Apache-2.0
"""Per-environment control of the damped Newton iterations: residual norms, line search and convergence."""

import genesis as gs
import genesis.utils.geom as gu
import quadrants as qd
from genesis.engine.solvers.rigid.data import DynInfo, RigidInfo

from eden.engine.solvers.mochi.data import (
    LINEAR_TOLERANCE,
    LINESEARCH,
    PCG_STOPPING_NORM,
    SOLVE_STATUS,
    MochiInfo,
    MochiIslandState,
    MochiSoftState,
    MochiState,
    linesearch_uses_merit,
)
from eden.engine.solvers.mochi.error_codes import MochiErrorCode
from eden.engine.solvers.mochi.kinematics import func_joint_q_end

# Forcing term of the adaptive linear tolerance ('choice 2' of Eisenstat and Walker): the tolerance of the next linear
# solve is EW_GAMMA * (res / res_prev) ** EW_ALPHA, capped at EW_MAX_ETA (also the tolerance of the first iteration,
# where no ratio exists yet) and floored at EW_MIN_ETA_EPS times the machine epsilon so it stays above the noise
# floor. The cap is much tighter than the textbook 0.9 because an assembly costs more than a linear solve here.
EW_GAMMA = 0.9
EW_ALPHA = 1.618033988749895
EW_MAX_ETA = 0.01
EW_MIN_ETA_EPS = 100.0


@qd.func
def func_is_env_active(i_b, mochi_state: MochiState, skip_ls_done):
    """Whether the Newton solve of an environment is still running, optionally excluding the environments whose line
    search has already accepted an iterate.
    """
    is_active = mochi_state.is_active[i_b]
    if skip_ls_done:
        is_active = is_active and not mochi_state.ls_is_done[i_b]
    return is_active


@qd.func
def func_reset_newton(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    mochi_state: MochiState,
    rigid_config: qd.template(),
):
    _B = mochi_state.is_active.shape[0]
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_slot in range(n_envs[None]) if qd.static(not per_env) else range(1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        mochi_state.is_active[i_b] = True
        mochi_state.status[i_b] = SOLVE_STATUS.RUNNING
        mochi_state.n_iter[i_b] = 0
        mochi_state.n_pcg_iter[i_b] = 0
        mochi_state.ls_alpha[i_b] = 1.0
        mochi_state.ls_alpha_min[i_b] = 0.0
        mochi_state.ls_alpha_max[i_b] = 1.0
        mochi_state.ls_accept_next[i_b] = False
        mochi_state.ls_is_done[i_b] = False
        mochi_state.res_norm0[i_b] = 0.0


@qd.kernel
def kernel_reset_newton(mochi_state: MochiState, rigid_config: qd.template()):
    func_reset_newton(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        mochi_state,
        rigid_config,
    )


@qd.func
def func_residual_norms(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    mochi_state: MochiState,
    island_state: MochiIslandState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
    skip_ls_done,
):
    """Plain squared residual norm per running environment and convergence-weighted squared norm per entity.
    The residual of a sleeping entity is zeroed first, which keeps it in place (see sleep.py).
    """
    n_dofs = mochi_state.res.shape[0]
    n_nodes = island_state.nodes_res_w_sq.shape[0]
    _B = mochi_state.res.shape[1]
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_slot in range(n_envs[None]) if qd.static(not per_env) else range(1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        if func_is_env_active(i_b, mochi_state, skip_ls_done):
            mochi_state.res_norm_sq[i_b] = 0.0
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_n, i_slot in qd.ndrange(n_nodes, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_nodes, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        if func_is_env_active(i_b, mochi_state, skip_ls_done):
            island_state.nodes_res_w_sq[i_n, i_b] = 0.0
    qd.loop_config(
        # A per-environment scalar accumulation contends on one cache line per environment: keep it
        # serial on the CPU backend unless environments themselves are the parallel axis.
        serialize=qd.static(
            rigid_config.para_level < gs.PARA_LEVEL.PARTIAL
            or (rigid_config.backend == gs.cpu and rigid_config.para_level < gs.PARA_LEVEL.ALL)
        )
    )
    for i_d, i_slot in qd.ndrange(n_dofs, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_dofs, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        if func_is_env_active(i_b, mochi_state, skip_ls_done):
            r = mochi_state.res[i_d, i_b]
            if qd.static(mochi_config.use_sleeping):
                i_n = island_state.dofs_node[i_d]
                if island_state.nodes_is_asleep[i_n, i_b]:
                    r = 0.0
                    mochi_state.res[i_d, i_b] = 0.0
                    if qd.static(linesearch_uses_merit(mochi_config.linesearch_type)):
                        mochi_state.non_pot_res[i_d, i_b] = 0.0
            r_w_sq = mochi_state.conv_w[i_d, i_b] * r * r
            qd.atomic_add(mochi_state.res_norm_sq[i_b], r * r)
            qd.atomic_add(island_state.nodes_res_w_sq[island_state.dofs_node[i_d], i_b], r_w_sq)


@qd.kernel
def kernel_residual_norms(
    mochi_state: MochiState,
    island_state: MochiIslandState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
    skip_ls_done: qd.i32,
):
    func_residual_norms(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        mochi_state,
        island_state,
        rigid_config,
        mochi_config,
        skip_ls_done,
    )


@qd.func
def func_store_initial_norms(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    rigid_info: RigidInfo,
    mochi_state: MochiState,
    island_state: MochiIslandState,
    rigid_config: qd.template(),
):
    """Record the residual norms of the initial iterate, the reference of the relative convergence and divergence
    tests, and take it as the first line search reference.
    """
    n_qs = rigid_info.qpos.shape[0]
    n_nodes = island_state.nodes_res_w_sq.shape[0]
    _B = mochi_state.is_active.shape[0]
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_slot in range(n_envs[None]) if qd.static(not per_env) else range(1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        mochi_state.res_norm0[i_b] = qd.sqrt(mochi_state.res_norm_sq[i_b])
        mochi_state.ls_ref_norm_sq[i_b] = mochi_state.res_norm_sq[i_b]
        mochi_state.obj_ref[i_b] = mochi_state.obj[i_b]
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_n, i_slot in qd.ndrange(n_nodes, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_nodes, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        island_state.nodes_res_norm0_w[i_n, i_b] = qd.sqrt(island_state.nodes_res_w_sq[i_n, i_b])
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_q, i_slot in qd.ndrange(n_qs, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_qs, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        mochi_state.qpos_ls_ref[i_q, i_b] = rigid_info.qpos[i_q, i_b]


@qd.kernel
def kernel_store_initial_norms(
    rigid_info: RigidInfo,
    mochi_state: MochiState,
    island_state: MochiIslandState,
    rigid_config: qd.template(),
):
    func_store_initial_norms(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        rigid_info,
        mochi_state,
        island_state,
        rigid_config,
    )


@qd.func
def func_linesearch_begin(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    rigid_info: RigidInfo,
    mochi_state: MochiState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
):
    """Open a line search along the freshly solved Newton step: full step first, the current (accepted) iterate as
    reference, and the directional derivative of the merit (including non-potential work) along the step.
    """
    n_qs = rigid_info.qpos.shape[0]
    n_dofs = mochi_state.res.shape[0]
    _B = mochi_state.is_active.shape[0]
    uses_merit = qd.static(linesearch_uses_merit(mochi_config.linesearch_type))
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_slot in range(n_envs[None]) if qd.static(not per_env) else range(1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        if mochi_state.is_active[i_b]:
            mochi_state.ls_alpha[i_b] = 1.0
            mochi_state.ls_alpha_min[i_b] = 0.0
            mochi_state.ls_alpha_max[i_b] = 1.0
            mochi_state.ls_accept_next[i_b] = False
            mochi_state.ls_is_done[i_b] = False
            mochi_state.ls_ref_norm_sq[i_b] = mochi_state.res_norm_sq[i_b]
            mochi_state.obj_ref[i_b] = mochi_state.obj[i_b]
            mochi_state.ls_slope[i_b] = 0.0
            if qd.static(uses_merit):
                mochi_state.ls_non_pot_obj_ref[i_b] = mochi_state.non_pot_obj[i_b]
                mochi_state.ls_non_pot_slope_ref[i_b] = 0.0
                mochi_state.ls_dx_norm_sq[i_b] = 0.0
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_q, i_slot in qd.ndrange(n_qs, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_qs, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        if mochi_state.is_active[i_b]:
            mochi_state.qpos_ls_ref[i_q, i_b] = rigid_info.qpos[i_q, i_b]
    if qd.static(uses_merit):
        qd.loop_config(
            # A per-environment scalar accumulation contends on one cache line per environment: keep it
            # serial on the CPU backend unless environments themselves are the parallel axis.
            serialize=qd.static(
                rigid_config.para_level < gs.PARA_LEVEL.PARTIAL
                or (rigid_config.backend == gs.cpu and rigid_config.para_level < gs.PARA_LEVEL.ALL)
            )
        )
        for i_d, i_slot in qd.ndrange(n_dofs, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_dofs, 1):
            i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
            if mochi_state.is_active[i_b]:
                # The step taken is d = -dx, so the merit slope along it is res . d.
                d_step = -mochi_state.dx[i_d, i_b]
                qd.atomic_add(mochi_state.ls_slope[i_b], mochi_state.res[i_d, i_b] * d_step)
                qd.atomic_add(mochi_state.ls_non_pot_slope_ref[i_b], mochi_state.non_pot_res[i_d, i_b] * d_step)
                qd.atomic_add(mochi_state.ls_dx_norm_sq[i_b], d_step * d_step)


@qd.kernel
def kernel_linesearch_begin(
    rigid_info: RigidInfo,
    mochi_state: MochiState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
):
    func_linesearch_begin(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        rigid_info,
        mochi_state,
        rigid_config,
        mochi_config,
    )


@qd.func
def func_apply_increment(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    rigid_config: qd.template(),
):
    """Move every joint of the environments still searching to the trial iterate: the line search reference minus the
    scaled Newton step, composed in the tangent space of the joint (body-frame rotation increment for the quaternion
    coordinates of free and spherical joints, as the kinematic solver's velocity convention).
    """
    n_joints = dyn_info.joints.type.shape[0]
    _B = mochi_state.is_active.shape[0]
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_j, i_slot in qd.ndrange(n_joints, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_joints, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        if not func_is_env_active(i_b, mochi_state, True):
            continue
        I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
        joint_type = dyn_info.joints.type[I_j]
        if joint_type == gs.JOINT_TYPE.FIXED:
            continue
        q_start = dyn_info.joints.q_start[I_j]
        q_end = func_joint_q_end(q_start, joint_type)
        dof_start = dyn_info.joints.dof_start[I_j]
        alpha = mochi_state.ls_alpha[i_b]
        if joint_type == gs.JOINT_TYPE.FREE or joint_type == gs.JOINT_TYPE.SPHERICAL:
            rot_offset = 0
            if joint_type == gs.JOINT_TYPE.FREE:
                rot_offset = 3
                for k in qd.static(range(3)):
                    rigid_info.qpos[q_start + k, i_b] = (
                        mochi_state.qpos_ls_ref[q_start + k, i_b] - alpha * mochi_state.dx[dof_start + k, i_b]
                    )
            rotvec = -alpha * qd.Vector(
                [
                    mochi_state.dx[dof_start + rot_offset, i_b],
                    mochi_state.dx[dof_start + rot_offset + 1, i_b],
                    mochi_state.dx[dof_start + rot_offset + 2, i_b],
                ],
                dt=gs.qd_float,
            )
            quat_ref = qd.Vector(
                [
                    mochi_state.qpos_ls_ref[q_start + rot_offset, i_b],
                    mochi_state.qpos_ls_ref[q_start + rot_offset + 1, i_b],
                    mochi_state.qpos_ls_ref[q_start + rot_offset + 2, i_b],
                    mochi_state.qpos_ls_ref[q_start + rot_offset + 3, i_b],
                ],
                dt=gs.qd_float,
            )
            quat = gu.qd_transform_quat_by_quat(gu.qd_rotvec_to_quat(rotvec), quat_ref)
            for k in qd.static(range(4)):
                rigid_info.qpos[q_start + rot_offset + k, i_b] = quat[k]
        else:
            for i_q_ in range(q_end - q_start):
                rigid_info.qpos[q_start + i_q_, i_b] = (
                    mochi_state.qpos_ls_ref[q_start + i_q_, i_b] - alpha * mochi_state.dx[dof_start + i_q_, i_b]
                )


@qd.kernel
def kernel_apply_increment(
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    rigid_config: qd.template(),
):
    func_apply_increment(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        dyn_info,
        rigid_info,
        mochi_info,
        mochi_state,
        rigid_config,
    )


@qd.func
def func_is_finite(val):
    return not (qd.math.isnan(val) or qd.math.isinf(val))


@qd.func
def func_is_diverged(res_norm, initial_norm, abs_limit, rel_limit):
    """Use the same unweighted limits for trial rejection and the final convergence check."""
    diverged = qd.math.isnan(res_norm)
    if abs_limit > 0.0:
        diverged = not func_is_finite(res_norm) or res_norm > qd.min(rel_limit * initial_norm, abs_limit)
    return diverged


@qd.func
def func_linesearch_decide(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    rigid_info: RigidInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_state: MochiSoftState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
    has_rod: qd.template(),
    is_last,
):
    """Evaluate the line search acceptance rule on every searching environment (SuperDex v1.2.0):
    - ``residual_norm``: accepts when the residual norm does not increase.
    - ``armijo``: tests the work-corrected merit with Hager-Zhang rounding-error slope test and divergence limit.
    - ``wolfe_weak`` / ``wolfe_strong``: bisected Wolfe bracket capped at the full Newton step; if exhausted with a
      positive lower bound ``ls_alpha_min``, restores and accepts that longest Armijo trial on a finalization round.
    """
    n_qs = rigid_info.qpos.shape[0]
    n_dofs = mochi_state.res.shape[0]
    _B = mochi_state.is_active.shape[0]
    uses_merit = qd.static(linesearch_uses_merit(mochi_config.linesearch_type))
    eps_m = gs.qd_float(1.1920929e-07) if qd.static(gs.qd_float == qd.f32) else gs.qd_float(2.220446049250313e-16)
    c1 = mochi_info.linesearch_wolfe1[None]
    c2 = mochi_info.linesearch_wolfe2[None]
    alpha_red = mochi_info.linesearch_alpha[None]
    div_abs_tol = mochi_info.explosion_abs_tol[None]
    div_rel_tol = mochi_info.explosion_rel_tol[None]

    if qd.static(uses_merit):
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
        for i_slot in range(n_envs[None]) if qd.static(not per_env) else range(1):
            i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
            if func_is_env_active(i_b, mochi_state, True):
                mochi_state.ls_trial_slope[i_b] = 0.0
                mochi_state.ls_trial_non_pot_slope[i_b] = 0.0
                mochi_state.ls_x_norm_sq[i_b] = 0.0
        qd.loop_config(
            serialize=qd.static(
                rigid_config.para_level < gs.PARA_LEVEL.PARTIAL
                or (rigid_config.backend == gs.cpu and rigid_config.para_level < gs.PARA_LEVEL.ALL)
            )
        )
        for i_d, i_slot in qd.ndrange(n_dofs, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_dofs, 1):
            i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
            if func_is_env_active(i_b, mochi_state, True):
                d_step = -mochi_state.dx[i_d, i_b]
                qd.atomic_add(mochi_state.ls_trial_slope[i_b], mochi_state.res[i_d, i_b] * d_step)
                qd.atomic_add(mochi_state.ls_trial_non_pot_slope[i_b], mochi_state.non_pot_res[i_d, i_b] * d_step)
        qd.loop_config(
            serialize=qd.static(
                rigid_config.para_level < gs.PARA_LEVEL.PARTIAL
                or (rigid_config.backend == gs.cpu and rigid_config.para_level < gs.PARA_LEVEL.ALL)
            )
        )
        for i_q, i_slot in qd.ndrange(n_qs, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_qs, 1):
            i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
            if func_is_env_active(i_b, mochi_state, True):
                q_val = rigid_info.qpos[i_q, i_b]
                qd.atomic_add(mochi_state.ls_x_norm_sq[i_b], q_val * q_val)
        if qd.static(mochi_config.has_soft):
            n_verts = soft_state.verts_pos.shape[0]
            qd.loop_config(
                serialize=qd.static(
                    rigid_config.para_level < gs.PARA_LEVEL.PARTIAL
                    or (rigid_config.backend == gs.cpu and rigid_config.para_level < gs.PARA_LEVEL.ALL)
                )
            )
            for i_v, i_slot in qd.ndrange(n_verts, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_verts, 1):
                i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
                if func_is_env_active(i_b, mochi_state, True):
                    qd.atomic_add(mochi_state.ls_x_norm_sq[i_b], soft_state.verts_pos[i_v, i_b].norm_sqr())
            if qd.static(has_rod):
                n_rods = soft_state.rod_elems_twist.shape[0]
                qd.loop_config(
                    serialize=qd.static(
                        rigid_config.para_level < gs.PARA_LEVEL.PARTIAL
                        or (rigid_config.backend == gs.cpu and rigid_config.para_level < gs.PARA_LEVEL.ALL)
                    )
                )
                for i_r, i_slot in (
                    qd.ndrange(n_rods, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_rods, 1)
                ):
                    i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
                    if func_is_env_active(i_b, mochi_state, True):
                        tw = soft_state.rod_elems_twist[i_r, i_b]
                        qd.atomic_add(mochi_state.ls_x_norm_sq[i_b], tw * tw)

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_slot in range(n_envs[None]) if qd.static(not per_env) else range(1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        if not func_is_env_active(i_b, mochi_state, True):
            continue
        if mochi_state.ls_accept_next[i_b]:
            mochi_state.ls_accept_next[i_b] = False
            mochi_state.ls_is_done[i_b] = True
            mochi_state.ls_ref_norm_sq[i_b] = mochi_state.res_norm_sq[i_b]
            mochi_state.obj_ref[i_b] = mochi_state.obj[i_b]
        elif qd.static(mochi_config.linesearch_type == LINESEARCH.NONE):
            mochi_state.ls_is_done[i_b] = True
            mochi_state.ls_ref_norm_sq[i_b] = mochi_state.res_norm_sq[i_b]
            mochi_state.obj_ref[i_b] = mochi_state.obj[i_b]
        elif qd.static(mochi_config.linesearch_type == LINESEARCH.RESIDUAL_NORM):
            ref_sq = mochi_state.ls_ref_norm_sq[i_b]
            cur_sq = mochi_state.res_norm_sq[i_b]
            is_improved = func_is_finite(ref_sq) and func_is_finite(cur_sq) and (cur_sq <= ref_sq)
            if is_improved or is_last:
                mochi_state.ls_is_done[i_b] = True
                mochi_state.ls_ref_norm_sq[i_b] = cur_sq
                mochi_state.obj_ref[i_b] = mochi_state.obj[i_b]
            else:
                mochi_state.ls_alpha[i_b] = mochi_state.ls_alpha[i_b] * alpha_red
        elif qd.static(uses_merit):
            alpha = mochi_state.ls_alpha[i_b]
            obj_ref = mochi_state.obj_ref[i_b]
            slope0 = mochi_state.ls_slope[i_b]
            trial_slope = mochi_state.ls_trial_slope[i_b]
            merit = mochi_state.obj[i_b] + (
                mochi_state.ls_non_pot_obj_ref[i_b]
                - mochi_state.non_pot_obj[i_b]
                + 0.5 * alpha * (mochi_state.ls_non_pot_slope_ref[i_b] + mochi_state.ls_trial_non_pot_slope[i_b])
            )
            finite_start = func_is_finite(obj_ref) and func_is_finite(slope0)
            # Hager-Zhang approximate Armijo slope test within rounding-error band or step floor.
            band = 2000.0 * eps_m * qd.abs(obj_ref)
            slope_bound = (2.0 * c1 - 1.0) * slope0
            within_band = qd.abs(merit - obj_ref) <= band
            within_floor = alpha * qd.sqrt(mochi_state.ls_dx_norm_sq[i_b]) <= 10.0 * eps_m * qd.sqrt(
                mochi_state.ls_x_norm_sq[i_b]
            )
            passes_slope_test = (
                func_is_finite(slope_bound)
                and (within_band or within_floor)
                and func_is_finite(trial_slope)
                and (trial_slope <= slope_bound)
            )
            res_norm = qd.sqrt(mochi_state.res_norm_sq[i_b])
            within_div_limit = not func_is_diverged(res_norm, mochi_state.res_norm0[i_b], div_abs_tol, div_rel_tol)
            # Adding a small required decrease to a large objective can round it away and accept an uphill tie.
            meets_armijo = (
                finite_start
                and func_is_finite(merit)
                and ((merit - obj_ref <= alpha * c1 * slope0) or passes_slope_test)
                and within_div_limit
            )
            if qd.static(mochi_config.linesearch_type == LINESEARCH.ARMIJO):
                if meets_armijo or is_last:
                    mochi_state.ls_is_done[i_b] = True
                    mochi_state.ls_ref_norm_sq[i_b] = mochi_state.res_norm_sq[i_b]
                    mochi_state.obj_ref[i_b] = mochi_state.obj[i_b]
                else:
                    mochi_state.ls_alpha[i_b] = alpha * alpha_red
            else:
                # WolfeWeak / WolfeStrong (capped at full step alpha == 1.0).
                is_strong = qd.static(mochi_config.linesearch_type == LINESEARCH.WOLFE_STRONG)
                t2 = c2 * slope0
                fails_upper = (
                    (not meets_armijo)
                    or (not func_is_finite(trial_slope))
                    or (qd.static(is_strong) and (trial_slope > qd.abs(t2)))
                )
                fails_lower = ((trial_slope < -qd.abs(t2)) if qd.static(is_strong) else (trial_slope < t2)) and (
                    alpha < 1.0
                )
                if fails_upper:
                    mochi_state.ls_alpha_max[i_b] = alpha
                    alpha_min = mochi_state.ls_alpha_min[i_b]
                    alpha_new = alpha_min + alpha_red * (alpha - alpha_min)
                    if (not is_last) and (alpha_min < alpha_new) and (alpha_new < alpha):
                        mochi_state.ls_alpha[i_b] = alpha_new
                    elif alpha_min > 0.0:
                        mochi_state.ls_alpha[i_b] = alpha_min
                        mochi_state.ls_accept_next[i_b] = True
                    else:
                        mochi_state.ls_is_done[i_b] = True
                        mochi_state.ls_ref_norm_sq[i_b] = mochi_state.res_norm_sq[i_b]
                        mochi_state.obj_ref[i_b] = mochi_state.obj[i_b]
                elif fails_lower:
                    mochi_state.ls_alpha_min[i_b] = alpha
                    alpha_max = mochi_state.ls_alpha_max[i_b]
                    alpha_new = 0.5 * (alpha + alpha_max)
                    if (not is_last) and (alpha < alpha_new) and (alpha_new < alpha_max):
                        mochi_state.ls_alpha[i_b] = alpha_new
                    else:
                        mochi_state.ls_is_done[i_b] = True
                        mochi_state.ls_ref_norm_sq[i_b] = mochi_state.res_norm_sq[i_b]
                        mochi_state.obj_ref[i_b] = mochi_state.obj[i_b]
                else:
                    mochi_state.ls_is_done[i_b] = True
                    mochi_state.ls_ref_norm_sq[i_b] = mochi_state.res_norm_sq[i_b]
                    mochi_state.obj_ref[i_b] = mochi_state.obj[i_b]
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_q, i_slot in qd.ndrange(n_qs, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_qs, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        if mochi_state.is_active[i_b] and mochi_state.ls_is_done[i_b]:
            mochi_state.qpos_ls_ref[i_q, i_b] = rigid_info.qpos[i_q, i_b]


@qd.kernel
def kernel_linesearch_decide(
    rigid_info: RigidInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_state: MochiSoftState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
    has_rod: qd.template(),
    is_last: qd.template(),
):
    func_linesearch_decide(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        rigid_info,
        mochi_info,
        mochi_state,
        soft_state,
        rigid_config,
        mochi_config,
        has_rod,
        is_last,
    )


@qd.func
def func_convergence_check(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    island_state: MochiIslandState,
    rigid_config: qd.template(),
    increment_iter,
    errno: qd.Tensor,
):
    """Classify every running environment from the residual of its accepted iterate: converged when every entity's
    weighted norm is within the absolute tolerance or the relative tolerance of its initial value (mochi's per-actor
    test), diverged on residual blow-up of the environment, stopped at the iteration budget.
    """
    n_nodes = island_state.nodes_res_w_sq.shape[0]
    _B = mochi_state.is_active.shape[0]
    abs_tol = mochi_info.newton_abs_tol[None]
    rel_tol = mochi_info.newton_rel_tol[None]
    div_abs_tol = mochi_info.explosion_abs_tol[None]
    div_rel_tol = mochi_info.explosion_rel_tol[None]
    max_iter = mochi_info.n_newton_iterations[None]
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_slot in range(n_envs[None]) if qd.static(not per_env) else range(1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        if not mochi_state.is_active[i_b]:
            continue
        if increment_iter:
            mochi_state.n_iter[i_b] = mochi_state.n_iter[i_b] + 1
        res_norm = qd.sqrt(mochi_state.res_norm_sq[i_b])
        # The last trial may be kept after the search budget runs out. A small weighted residual
        # cannot override explosion control on that fallback.
        is_diverged = func_is_diverged(res_norm, mochi_state.res_norm0[i_b], div_abs_tol, div_rel_tol)
        is_converged = True
        for i_n in range(n_nodes):
            node_norm_w = qd.sqrt(island_state.nodes_res_w_sq[i_n, i_b])
            node_norm0_w = island_state.nodes_res_norm0_w[i_n, i_b]
            if not (node_norm_w <= abs_tol or (node_norm0_w > 0.0 and node_norm_w <= rel_tol * node_norm0_w)):
                is_converged = False
        if is_diverged:
            mochi_state.status[i_b] = SOLVE_STATUS.DIVERGED
            mochi_state.is_active[i_b] = False
            qd.atomic_or(errno[i_b], MochiErrorCode.MOCHI_DIVERGED)
        elif is_converged:
            mochi_state.status[i_b] = SOLVE_STATUS.CONVERGED
            mochi_state.is_active[i_b] = False
        elif mochi_state.n_iter[i_b] >= max_iter:
            mochi_state.status[i_b] = SOLVE_STATUS.STOPPED
            mochi_state.is_active[i_b] = False


@qd.kernel
def kernel_convergence_check(
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    island_state: MochiIslandState,
    rigid_config: qd.template(),
    increment_iter: qd.template(),
    errno: qd.Tensor,
):
    func_convergence_check(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        mochi_info,
        mochi_state,
        island_state,
        rigid_config,
        increment_iter,
        errno,
    )


@qd.func
def func_update_linear_tolerance(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    island_state: MochiIslandState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
):
    """Linear tolerances and per-actor residual weights for the coming linear solve."""
    _B = mochi_state.is_active.shape[0]
    EPS = mochi_info.EPS[None]
    n_nodes = island_state.nodes_res_w_sq.shape[0]
    n_dofs = mochi_state.res.shape[0]
    abs_tol_nl = mochi_info.newton_abs_tol[None]
    abs_tol_lin = mochi_info.pcg_abs_tol[None]
    float_max = gs.qd_float(3.4028235e38) if qd.static(gs.qd_float == qd.f32) else gs.qd_float(1.7976931348623157e308)
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_slot in range(n_envs[None]) if qd.static(not per_env) else range(1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        if not mochi_state.is_active[i_b]:
            continue
        if qd.static(mochi_config.pcg_stopping_norm == PCG_STOPPING_NORM.RESIDUAL_PER_ACTOR_WEIGHTED):
            max_actor_norm = gs.qd_float(0.0)
            for i_n in range(n_nodes):
                max_actor_norm = qd.max(max_actor_norm, qd.sqrt(island_state.nodes_res_w_sq[i_n, i_b]))
            # Each actor's weighted residual is bounded by its scale times the normalized norm.
            # Dividing by the largest scale enforces the absolute tolerance for every actor.
            max_scale = qd.max(max_actor_norm, abs_tol_nl)
            mochi_state.pcg_abs_tol_eff[i_b] = abs_tol_lin / max_scale if max_scale > 0.0 else abs_tol_lin
            res_sq = gs.qd_float(0.0)
            weighted_res_sq = gs.qd_float(0.0)
            for i_n in range(n_nodes):
                actor_norm = qd.sqrt(island_state.nodes_res_w_sq[i_n, i_b])
                if mochi_state.n_iter[i_b] > 0:
                    prev_scale = island_state.nodes_pcg_scale[i_n, i_b]
                    if prev_scale > 0.0:
                        r_prev = actor_norm / prev_scale
                        res_sq += r_prev * r_prev
                scale = qd.max(actor_norm, abs_tol_nl)
                if scale == 0.0:
                    scale = max_actor_norm
                island_state.nodes_pcg_scale[i_n, i_b] = scale
                if scale > 0.0:
                    r_w = actor_norm / scale
                    weighted_res_sq += r_w * r_w
            if qd.static(mochi_config.linear_tolerance == LINEAR_TOLERANCE.ADAPTIVE):
                eta = gs.qd_float(EW_MAX_ETA)
                if mochi_state.n_iter[i_b] > 0 and mochi_state.res_norm_prev[i_b] > 0.0:
                    eta = EW_GAMMA * qd.pow(qd.sqrt(res_sq) / mochi_state.res_norm_prev[i_b], EW_ALPHA)
                    eta = qd.min(qd.max(eta, EW_MIN_ETA_EPS * EPS), EW_MAX_ETA)
                mochi_state.pcg_rel_tol[i_b] = eta
                mochi_state.res_norm_prev[i_b] = qd.sqrt(weighted_res_sq)
            else:
                mochi_state.pcg_rel_tol[i_b] = mochi_info.pcg_rel_tol[None]
        else:
            mochi_state.pcg_abs_tol_eff[i_b] = abs_tol_lin
            if qd.static(mochi_config.linear_tolerance == LINEAR_TOLERANCE.ADAPTIVE):
                res_norm = qd.sqrt(mochi_state.res_norm_sq[i_b])
                eta = gs.qd_float(EW_MAX_ETA)
                if mochi_state.n_iter[i_b] > 0 and mochi_state.res_norm_prev[i_b] > 0.0:
                    eta = EW_GAMMA * qd.pow(res_norm / mochi_state.res_norm_prev[i_b], EW_ALPHA)
                    eta = qd.min(qd.max(eta, EW_MIN_ETA_EPS * EPS), EW_MAX_ETA)
                mochi_state.pcg_rel_tol[i_b] = eta
                mochi_state.res_norm_prev[i_b] = res_norm
            else:
                mochi_state.pcg_rel_tol[i_b] = mochi_info.pcg_rel_tol[None]
    if qd.static(mochi_config.pcg_stopping_norm == PCG_STOPPING_NORM.RESIDUAL_PER_ACTOR_WEIGHTED):
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_d, i_slot in qd.ndrange(n_dofs, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_dofs, 1):
            i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
            if mochi_state.is_active[i_b]:
                scale = island_state.nodes_pcg_scale[island_state.dofs_node[i_d], i_b]
                inv_scale = 1.0 / scale if scale > 0.0 else gs.qd_float(0.0)
                w_dof = mochi_state.conv_w[i_d, i_b]
                mochi_state.pcg_res_w[i_d, i_b] = qd.min((w_dof * inv_scale) * inv_scale, float_max)


@qd.kernel
def kernel_update_linear_tolerance(
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    island_state: MochiIslandState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
):
    func_update_linear_tolerance(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        mochi_info,
        mochi_state,
        island_state,
        rigid_config,
        mochi_config,
    )


@qd.kernel
def kernel_any_active(mochi_state: MochiState, skip_ls_done: qd.template()) -> qd.i32:
    n_active = 0
    for i_b in range(mochi_state.is_active.shape[0]):
        if func_is_env_active(i_b, mochi_state, skip_ls_done):
            n_active += 1
    return n_active
