# Copyright (c) Meta Platforms, Inc. and affiliates.
# Portions of this file are derived from the "mochi" physics library (mochi_core / mochi_physics) of
# https://github.com/facebookresearch/project_superdex, licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Modified by the Eden authors: ported from C++ to Python
# (quadrants) and hosted on Genesis.
# SPDX-License-Identifier: Apache-2.0
"""Articulated Linear Blend Skinning (LBS) surfaces, nested soft actors, and blended outer skins for the MochiSolver.

Ported from Project SuperDex v1.2.0 (`mochi_core/utils/dskinning.h`, `mochi_core/utils/blending.h`,
`mochi_physics/src/mochi_skinned_contact.cpp`, `mochi_physics/src/mochi_soft_skinned.cpp`, and
`mochi_physics/src/mochi_blended.cpp`):

- **Articulated LBS skins (5a):** A triangle surface bound to links of an articulated ``MochiEntity`` by sparse bone
  weights: ``x_i(q) = sum_k w_{ik} T_{l_k}(q) T_{l_k,0}^{-1} x_{i,0}``. Contact samples on the deformed surface probe
  rigid colliders and pull contact residuals and Gauss-Newton Hessians back into joint degrees of freedom.
- **Nested soft actors (5b):** A tetrahedral ``MochiSoftEntity`` whose unknowns are unposed coordinates
  ``p_v = x_{v,0} + u_v`` mapped to world space through the parent articulation's LBS map ``x_v(q, u_v) = T_v(q)(p_v)``,
  with Dirichlet-constrained attachment nodes (``u_v = 0``), per-pad ``stress_mode`` / ``inertia_mode``
  (``"posed"`` vs ``"unposed"``), and exact coupled residuals and 2x2 Hessian blocks
  (``J_u^T A J_u``, ``J_q^T A J_q``, ``J_u^T A J_q``).
- **Blended outer skins (5c):** A continuous outer skinned surface over rigid links and nested soft pads via
  ``x_i(q, u) = T_i(q)(x_{i,0} + alpha_i u_{s(i)})``, propagating outer glove contact forces and stiffness Hessians
  into both nested soft-pad DOFs and articulated joint DOFs.
"""

import dataclasses
from typing import ClassVar

import genesis as gs
import genesis.utils.geom as gu
import numpy as np
import quadrants as qd
from genesis.engine.entities.rigid_entity import RigidLink
from genesis.engine.solvers.rigid.data import DynInfo, DynState
from genesis.utils.data import DataKind, field
from genesis.utils.sdf import SDFInfo

from eden.engine.solvers.mochi.articulated import (
    func_jacobian_column_dot,
    func_jacobian_times_dofs,
    func_jacobian_transpose_add,
    func_link_dof_jacobian,
)
from eden.engine.solvers.mochi.colliders import query_collider
from eden.engine.solvers.mochi.contact import CONSERVATIVE_MAX_ACCEL, CONSERVATIVE_SPEED_SCALE
from eden.engine.solvers.mochi.contact_utils import (
    anchor_radial_return,
    collision_response,
    compute_alignment_gate,
    compute_dissipation_normal,
    func_commit_sample_anchors,
    func_lookup_anchor,
    func_mat3_to_sym6,
    func_sym6_to_mat3,
)
from eden.engine.solvers.mochi.data import (
    COLLIDER_TYPE,
    INTEGRATOR,
    N_HISTORY,
    SOLVE_STATUS,
    V_MAT,
    V_VEC,
    MochiContactState,
    MochiHitReadback,
    MochiInfo,
    MochiIslandState,
    MochiSoftInfo,
    MochiSoftState,
    MochiState,
    V,
    _scalar,
    _state_shape,
)
from eden.engine.solvers.mochi.error_codes import MochiErrorCode
from eden.engine.solvers.mochi.integration import BDF2_ALPHA_2
from eden.engine.solvers.mochi.lie import skew
from eden.engine.solvers.mochi.newton import func_is_env_active
from eden.engine.solvers.mochi.soft_materials import (
    func_elastic_energy,
    func_elastic_stress,
    func_stiffness_damping_block,
    func_stiffness_damping_stress,
    func_tet_stiffness,
)

# Consistent mass matrix of a linear tetrahedron, in units of rho V / 20.
_CONSISTENT_MASS = ((2.0, 1.0, 1.0, 1.0), (1.0, 2.0, 1.0, 1.0), (1.0, 1.0, 2.0, 1.0), (1.0, 1.0, 1.0, 2.0))


# =========================================== data structs ===========================================


@dataclasses.dataclass(eq=True, kw_only=True, frozen=True)
class MochiSkinnedInfo:
    kind: ClassVar[DataKind] = DataKind.CONSTANT
    # Build-time world pose (t_{l,0}, q_{l,0}) of every rigid link: LBS maps unposed p via
    # T_l(q) T_{l,0}^{-1} p = t_l(q) + R_l(q) R_{l,0}^T (p - t_{l,0}).
    links_rest_pos: qd.Tensor
    links_rest_quat: qd.Tensor

    # Nested soft actors (indexed by soft entity / soft vertex / soft tet element).
    soft_is_nested: qd.Tensor
    soft_parent_entity: qd.Tensor
    soft_stress_posed: qd.Tensor
    soft_inertia_posed: qd.Tensor
    soft_gravity_posed: qd.Tensor
    soft_has_stress: qd.Tensor
    soft_has_inertia: qd.Tensor
    soft_vert_bone_start: qd.Tensor
    soft_vert_bone_end: qd.Tensor
    soft_bone_link: qd.Tensor
    soft_bone_weight: qd.Tensor
    elems_nested_idx: qd.Tensor
    nested_posed_elems: qd.Tensor
    n_nested_posed_elems: qd.Tensor

    # Articulated LBS skins and blended outer skins (indexed by skin / skin vertex / skin sample).
    n_skins: qd.Tensor
    n_skin_verts: qd.Tensor
    n_skin_samples: qd.Tensor
    skins_parent_entity: qd.Tensor
    skins_vert_start: qd.Tensor
    skins_vert_end: qd.Tensor
    skins_sample_start: qd.Tensor
    skins_sample_end: qd.Tensor
    skins_enable_collision: qd.Tensor
    skins_has_blending: qd.Tensor
    skins_contact_override: qd.Tensor
    skins_penalty_coefficient: qd.Tensor = field(kind=DataKind.INFO)
    skins_penalty_smoothing_half_distance: qd.Tensor = field(kind=DataKind.INFO)
    skins_penalty_threshold: qd.Tensor = field(kind=DataKind.INFO)
    skins_friction: qd.Tensor = field(kind=DataKind.INFO)
    skins_friction_falloff_vel: qd.Tensor = field(kind=DataKind.INFO)
    skins_viscous_friction: qd.Tensor = field(kind=DataKind.INFO)
    skins_normal_viscous_damping: qd.Tensor = field(kind=DataKind.INFO)
    skins_max_alignment_normals: qd.Tensor = field(kind=DataKind.INFO)
    skins_alignment_smoothing_fraction: qd.Tensor = field(kind=DataKind.INFO)
    skins_prefer_elasto_plastic_friction: qd.Tensor = field(kind=DataKind.INFO)
    skins_presliding_displacement: qd.Tensor = field(kind=DataKind.INFO)
    skins_links_pair_enabled: qd.Tensor = field(kind=DataKind.INFO)
    skin_verts_rest: qd.Tensor
    skin_verts_skin_idx: qd.Tensor
    skin_verts_bone_start: qd.Tensor
    skin_verts_bone_end: qd.Tensor
    skin_bone_link: qd.Tensor
    skin_bone_weight: qd.Tensor
    skin_verts_blend_soft_vert: qd.Tensor
    skin_verts_blend_weight: qd.Tensor
    skin_samples_verts: qd.Tensor
    skin_samples_bary: qd.Tensor
    skin_samples_weight: qd.Tensor
    skin_samples_skin_idx: qd.Tensor


@dataclasses.dataclass(eq=True, kw_only=True, frozen=True)
class MochiSkinnedState:
    kind: ClassVar[DataKind] = DataKind.SCRATCH
    # Nested soft actor posed world coordinates, posed velocities, BDF2 history, and LBS vertex Jacobians J_u.
    soft_verts_posed_pos: qd.Tensor = field(kind=DataKind.STATE)
    soft_verts_posed_vel: qd.Tensor = field(kind=DataKind.STATE)
    soft_verts_posed_pos_prev: qd.Tensor = field(kind=DataKind.STATE)
    soft_verts_posed_vel_prev: qd.Tensor = field(kind=DataKind.STATE)
    soft_verts_posed_pos_step_start: qd.Tensor
    soft_verts_posed_pos_stage_start: qd.Tensor = field(kind=DataKind.STATE)
    soft_verts_posed_vel_stage_start: qd.Tensor
    soft_verts_skin_J: qd.Tensor
    nested_elems_F_posed_stage_start: qd.Tensor
    nested_elems_H_posed: qd.Tensor

    # Articulated LBS / blended outer skin vertex poses, Jacobians, broadphase, contact hits, and friction anchors.
    skin_verts_pos: qd.Tensor
    skin_verts_pos_stage_start: qd.Tensor = field(kind=DataKind.STATE)
    skin_verts_skin_J: qd.Tensor
    skins_step_aabb_min: qd.Tensor
    skins_step_aabb_max: qd.Tensor
    n_skin_pairs: qd.Tensor
    skin_pair_skin_a: qd.Tensor
    skin_pair_link_b: qd.Tensor
    skin_pair_geom_b: qd.Tensor
    n_skin_hits: qd.Tensor
    n_skin_hits_max: qd.Tensor
    skin_hit_sample: qd.Tensor
    skin_hit_link_b: qd.Tensor
    skin_hit_r_b: qd.Tensor
    skin_hit_D: qd.Tensor
    skin_anchor_geom: qd.Tensor = field(kind=DataKind.STATE)
    skin_anchor_point: qd.Tensor = field(kind=DataKind.STATE)
    skin_next_anchor_count: qd.Tensor
    skin_next_anchor_geom: qd.Tensor
    skin_next_anchor_point: qd.Tensor


def get_mochi_skinned_info(solver):
    has_any = solver._has_skinned or solver._has_nested_soft
    n_links_ = solver.n_links_ if has_any else 1
    n_soft_entities_ = solver.n_soft_entities_ if solver._has_nested_soft else 1
    n_soft_verts_ = solver.n_soft_verts_ if solver._has_nested_soft else 1
    n_soft_elems_ = solver.n_soft_elems_ if solver._has_nested_soft else 1
    n_nested_bones_ = max(1, solver._n_nested_bones) if solver._has_nested_soft else 1
    n_nested_posed_elems_ = max(1, solver._n_nested_posed_elems) if solver._has_nested_soft else 1
    n_skins_ = max(1, solver._n_skins) if solver._has_skinned else 1
    n_skin_verts_ = max(1, solver._n_skin_verts) if solver._has_skinned else 1
    n_skin_bones_ = max(1, solver._n_skin_bones) if solver._has_skinned else 1
    n_skin_samples_ = max(1, solver._n_skin_samples) if solver._has_skinned else 1
    return MochiSkinnedInfo(
        links_rest_pos=V_VEC(3, dtype=gs.qd_float, shape=(n_links_,)),
        links_rest_quat=V_VEC(4, dtype=gs.qd_float, shape=(n_links_,)),
        soft_is_nested=V(dtype=gs.qd_bool, shape=(n_soft_entities_,)),
        soft_parent_entity=V(dtype=gs.qd_int, shape=(n_soft_entities_,)),
        soft_stress_posed=V(dtype=gs.qd_bool, shape=(n_soft_entities_,)),
        soft_inertia_posed=V(dtype=gs.qd_bool, shape=(n_soft_entities_,)),
        soft_gravity_posed=V(dtype=gs.qd_bool, shape=(n_soft_entities_,)),
        soft_has_stress=V(dtype=gs.qd_bool, shape=(n_soft_entities_,)),
        soft_has_inertia=V(dtype=gs.qd_bool, shape=(n_soft_entities_,)),
        soft_vert_bone_start=V(dtype=gs.qd_int, shape=(n_soft_verts_,)),
        soft_vert_bone_end=V(dtype=gs.qd_int, shape=(n_soft_verts_,)),
        soft_bone_link=V(dtype=gs.qd_int, shape=(n_nested_bones_,)),
        soft_bone_weight=V(dtype=gs.qd_float, shape=(n_nested_bones_,)),
        elems_nested_idx=V(dtype=gs.qd_int, shape=(n_soft_elems_,)),
        nested_posed_elems=V(dtype=gs.qd_int, shape=(n_nested_posed_elems_,)),
        n_nested_posed_elems=_scalar(gs.qd_int, solver._n_nested_posed_elems if solver._has_nested_soft else 0),
        n_skins=_scalar(gs.qd_int, solver._n_skins if solver._has_skinned else 0),
        n_skin_verts=_scalar(gs.qd_int, solver._n_skin_verts if solver._has_skinned else 0),
        n_skin_samples=_scalar(gs.qd_int, solver._n_skin_samples if solver._has_skinned else 0),
        skins_parent_entity=V(dtype=gs.qd_int, shape=(n_skins_,)),
        skins_vert_start=V(dtype=gs.qd_int, shape=(n_skins_,)),
        skins_vert_end=V(dtype=gs.qd_int, shape=(n_skins_,)),
        skins_sample_start=V(dtype=gs.qd_int, shape=(n_skins_,)),
        skins_sample_end=V(dtype=gs.qd_int, shape=(n_skins_,)),
        skins_enable_collision=V(dtype=gs.qd_bool, shape=(n_skins_,)),
        skins_has_blending=V(dtype=gs.qd_bool, shape=(n_skins_,)),
        skins_contact_override=V(dtype=gs.qd_bool, shape=(n_skins_, 4)),
        skins_penalty_coefficient=V(dtype=gs.qd_float, shape=(n_skins_,)),
        skins_penalty_smoothing_half_distance=V(dtype=gs.qd_float, shape=(n_skins_,)),
        skins_penalty_threshold=V(dtype=gs.qd_float, shape=(n_skins_,)),
        skins_friction=V(dtype=gs.qd_float, shape=(n_skins_,)),
        skins_friction_falloff_vel=V(dtype=gs.qd_float, shape=(n_skins_,)),
        skins_viscous_friction=V(dtype=gs.qd_float, shape=(n_skins_,)),
        skins_normal_viscous_damping=V(dtype=gs.qd_float, shape=(n_skins_,)),
        skins_max_alignment_normals=V(dtype=gs.qd_float, shape=(n_skins_,)),
        skins_alignment_smoothing_fraction=V(dtype=gs.qd_float, shape=(n_skins_,)),
        skins_prefer_elasto_plastic_friction=V(dtype=gs.qd_bool, shape=(n_skins_,)),
        skins_presliding_displacement=V(dtype=gs.qd_float, shape=(n_skins_,)),
        skins_links_pair_enabled=V(dtype=gs.qd_bool, shape=(n_skins_, n_links_)),
        skin_verts_rest=V_VEC(3, dtype=gs.qd_float, shape=(n_skin_verts_,)),
        skin_verts_skin_idx=V(dtype=gs.qd_int, shape=(n_skin_verts_,)),
        skin_verts_bone_start=V(dtype=gs.qd_int, shape=(n_skin_verts_,)),
        skin_verts_bone_end=V(dtype=gs.qd_int, shape=(n_skin_verts_,)),
        skin_bone_link=V(dtype=gs.qd_int, shape=(n_skin_bones_,)),
        skin_bone_weight=V(dtype=gs.qd_float, shape=(n_skin_bones_,)),
        skin_verts_blend_soft_vert=V(dtype=gs.qd_int, shape=(n_skin_verts_,)),
        skin_verts_blend_weight=V(dtype=gs.qd_float, shape=(n_skin_verts_,)),
        skin_samples_verts=V_VEC(3, dtype=gs.qd_int, shape=(n_skin_samples_,)),
        skin_samples_bary=V_VEC(3, dtype=gs.qd_float, shape=(n_skin_samples_,)),
        skin_samples_weight=V(dtype=gs.qd_float, shape=(n_skin_samples_,)),
        skin_samples_skin_idx=V(dtype=gs.qd_int, shape=(n_skin_samples_,)),
    )


def get_mochi_skinned_state(solver):
    _B = solver.n_envs_
    has_nested = solver._has_nested_soft
    has_skinned = solver._has_skinned
    has_ep_skin = has_skinned and solver._has_elasto_plastic_friction
    n_soft_verts_ = solver.n_soft_verts_ if has_nested else 1
    n_nested_posed_elems_ = max(1, solver._n_nested_posed_elems) if has_nested else 1
    n_skins_ = max(1, solver._n_skins) if has_skinned else 1
    n_skin_verts_ = max(1, solver._n_skin_verts) if has_skinned else 1
    n_skin_samples_ = max(1, solver._n_skin_samples) if has_skinned else 1
    max_skin_pairs = max(1, solver._max_skin_pairs) if has_skinned else 1
    max_skin_hits = max(1, solver._max_skin_hits) if has_skinned else 1
    max_anchors = solver._options.max_friction_anchors_per_sample
    return MochiSkinnedState(
        soft_verts_posed_pos=V_VEC(3, dtype=gs.qd_float, shape=_state_shape(has_nested, n_soft_verts_, _B)),
        soft_verts_posed_vel=V_VEC(3, dtype=gs.qd_float, shape=_state_shape(has_nested, n_soft_verts_, _B)),
        soft_verts_posed_pos_prev=V_VEC(
            3, dtype=gs.qd_float, shape=_state_shape(has_nested, N_HISTORY, n_soft_verts_, _B)
        ),
        soft_verts_posed_vel_prev=V_VEC(
            3, dtype=gs.qd_float, shape=_state_shape(has_nested, N_HISTORY, n_soft_verts_, _B)
        ),
        soft_verts_posed_pos_step_start=V_VEC(3, dtype=gs.qd_float, shape=(n_soft_verts_, _B) if has_nested else (1,)),
        soft_verts_posed_pos_stage_start=V_VEC(3, dtype=gs.qd_float, shape=_state_shape(has_nested, n_soft_verts_, _B)),
        soft_verts_posed_vel_stage_start=V_VEC(3, dtype=gs.qd_float, shape=(n_soft_verts_, _B) if has_nested else (1,)),
        soft_verts_skin_J=V_MAT(n=3, m=3, dtype=gs.qd_float, shape=(n_soft_verts_, _B) if has_nested else (1,)),
        nested_elems_F_posed_stage_start=V_MAT(
            n=3, m=3, dtype=gs.qd_float, shape=(n_nested_posed_elems_, _B) if has_nested else (1,)
        ),
        nested_elems_H_posed=V_MAT(
            n=12, m=12, dtype=gs.qd_float, shape=(n_nested_posed_elems_, _B) if has_nested else (1,)
        ),
        skin_verts_pos=V_VEC(3, dtype=gs.qd_float, shape=(n_skin_verts_, _B) if has_skinned else (1,)),
        skin_verts_pos_stage_start=V_VEC(3, dtype=gs.qd_float, shape=_state_shape(has_skinned, n_skin_verts_, _B)),
        skin_verts_skin_J=V_MAT(n=3, m=3, dtype=gs.qd_float, shape=(n_skin_verts_, _B) if has_skinned else (1,)),
        skins_step_aabb_min=V_VEC(3, dtype=gs.qd_float, shape=(n_skins_, _B) if has_skinned else (1,)),
        skins_step_aabb_max=V_VEC(3, dtype=gs.qd_float, shape=(n_skins_, _B) if has_skinned else (1,)),
        n_skin_pairs=V(dtype=gs.qd_int, shape=(_B,) if has_skinned else (1,)),
        skin_pair_skin_a=V(dtype=gs.qd_int, shape=(max_skin_pairs, _B) if has_skinned else (1,)),
        skin_pair_link_b=V(dtype=gs.qd_int, shape=(max_skin_pairs, _B) if has_skinned else (1,)),
        skin_pair_geom_b=V(dtype=gs.qd_int, shape=(max_skin_pairs, _B) if has_skinned else (1,)),
        n_skin_hits=V(dtype=gs.qd_int, shape=(_B,) if has_skinned else (1,)),
        n_skin_hits_max=_scalar(gs.qd_int, 0),
        skin_hit_sample=V(dtype=gs.qd_int, shape=(max_skin_hits, _B) if has_skinned else (1,)),
        skin_hit_link_b=V(dtype=gs.qd_int, shape=(max_skin_hits, _B) if has_skinned else (1,)),
        skin_hit_r_b=V_VEC(3, dtype=gs.qd_float, shape=(max_skin_hits, _B) if has_skinned else (1,)),
        skin_hit_D=V_VEC(6, dtype=gs.qd_float, shape=(max_skin_hits, _B) if has_skinned else (1,)),
        skin_anchor_geom=V(dtype=gs.qd_int, shape=_state_shape(has_ep_skin, n_skin_samples_, max_anchors, _B)),
        skin_anchor_point=V_VEC(
            3, dtype=gs.qd_float, shape=_state_shape(has_ep_skin, n_skin_samples_, max_anchors, _B)
        ),
        skin_next_anchor_count=V(dtype=gs.qd_int, shape=(n_skin_samples_, _B) if has_ep_skin else (1,)),
        skin_next_anchor_geom=V(dtype=gs.qd_int, shape=(n_skin_samples_, max_anchors, _B) if has_ep_skin else (1,)),
        skin_next_anchor_point=V_VEC(
            3, dtype=gs.qd_float, shape=(n_skin_samples_, max_anchors, _B) if has_ep_skin else (1,)
        ),
    )


# =========================================== LBS math helpers ===========================================


@qd.func
def _soft_dof(i_v, k, soft_info: MochiSoftInfo):
    return soft_info.dof_start[None] + 3 * i_v + k


@qd.func
def _read_soft_vec(dofs: qd.Tensor, i_v, i_b, soft_info: MochiSoftInfo):
    i_d = _soft_dof(i_v, 0, soft_info)
    return qd.Vector([dofs[i_d, i_b], dofs[i_d + 1, i_b], dofs[i_d + 2, i_b]], dt=gs.qd_float)


@qd.func
def _add_soft_vec(dofs: qd.Tensor, i_v, i_b, vec, soft_info: MochiSoftInfo):
    i_d = _soft_dof(i_v, 0, soft_info)
    for k in qd.static(range(3)):
        qd.atomic_add(dofs[i_d + k, i_b], vec[k])


@qd.func
def func_bone_delta_R(i_l, i_b, dyn_state: DynState, skinned_info: MochiSkinnedInfo, eps):
    """Relative world rotation dR_l = R_l(q) R_{l,0}^T from build pose to current pose."""
    q_rel = gu.qd_quat_mul(dyn_state.links.quat[i_l, i_b], gu.qd_inv_quat(skinned_info.links_rest_quat[i_l]))
    return gu.qd_quat_to_R(q_rel, eps)


@qd.func
def func_bone_lever_arm(p_unposed, i_l, i_b, dyn_state: DynState, skinned_info: MochiSkinnedInfo, eps):
    """Lever arm r_{l}(q, p) = R_l(q) R_{l,0}^T (p - t_{l,0}) from link origin t_l(q) to bone-transformed p."""
    dR = func_bone_delta_R(i_l, i_b, dyn_state, skinned_info, eps)
    return dR @ (p_unposed - skinned_info.links_rest_pos[i_l])


@qd.func
def func_lbs_pose_and_J(
    p_unposed,
    bone_start,
    bone_end,
    bone_links: qd.Tensor,
    bone_weights: qd.Tensor,
    i_b,
    dyn_state: DynState,
    skinned_info: MochiSkinnedInfo,
    eps,
):
    """Evaluate x = sum_k w_k (t_l(q) + dR_l (p - t_{l,0})) and J_u = dx/dp = sum_k w_k dR_l."""
    x = qd.Vector.zero(gs.qd_float, 3)
    J = qd.Matrix.zero(gs.qd_float, 3, 3)
    for k in range(bone_start, bone_end):
        i_l = bone_links[k]
        w = bone_weights[k]
        dR = func_bone_delta_R(i_l, i_b, dyn_state, skinned_info, eps)
        r_l = dR @ (p_unposed - skinned_info.links_rest_pos[i_l])
        x += w * (dyn_state.links.pos[i_l, i_b] + r_l)
        J += w * dR
    return x, J


@qd.func
def func_lbs_pose(
    p_unposed,
    bone_start,
    bone_end,
    bone_links: qd.Tensor,
    bone_weights: qd.Tensor,
    i_b,
    dyn_state: DynState,
    skinned_info: MochiSkinnedInfo,
    eps,
):
    """Evaluate x = sum_k w_k (t_l(q) + dR_l (p - t_{l,0})) without assembling the 3x3 Jacobian."""
    x = qd.Vector.zero(gs.qd_float, 3)
    for k in range(bone_start, bone_end):
        i_l = bone_links[k]
        w = bone_weights[k]
        dR = func_bone_delta_R(i_l, i_b, dyn_state, skinned_info, eps)
        r_l = dR @ (p_unposed - skinned_info.links_rest_pos[i_l])
        x += w * (dyn_state.links.pos[i_l, i_b] + r_l)
    return x


@qd.func
def func_link_point_displacement(
    i_l,
    i_b,
    r_l,
    src: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    v6 = func_jacobian_times_dofs(i_l, i_b, src, dyn_state, dyn_info, rigid_config)
    vel = qd.Vector([v6[0], v6[1], v6[2]], dt=gs.qd_float)
    ang = qd.Vector([v6[3], v6[4], v6[5]], dt=gs.qd_float)
    return vel + ang.cross(r_l)


@qd.func
def func_link_point_force_add(
    i_l,
    i_b,
    r_l,
    g,
    dst: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    torque = r_l.cross(g)
    func_jacobian_transpose_add(
        i_l,
        i_b,
        qd.Vector([g[0], g[1], g[2], torque[0], torque[1], torque[2]], dt=gs.qd_float),
        dst,
        dyn_state,
        dyn_info,
        rigid_config,
    )


@qd.func
def _add_link_point_pair_block(
    i_la,
    r_a,
    i_lb,
    r_b,
    M,
    i_b,
    H_dense: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    """H_dense += J_la^T (Phi(r_a)^T M Phi(r_b)) J_lb, where Phi(r) = [I, -skew(r)]."""
    S_a = skew(r_a)
    S_b = skew(r_b)
    MS_b = M @ S_b
    S_aM = S_a @ M
    S_aMS_b = S_a @ MS_b
    block = qd.Matrix.zero(gs.qd_float, 6, 6)
    for r, c in qd.static(qd.ndrange(3, 3)):
        block[r, c] = M[r, c]
        block[r, 3 + c] = -MS_b[r, c]
        block[3 + r, c] = S_aM[r, c]
        block[3 + r, 3 + c] = -S_aMS_b[r, c]
    i_a = i_la
    while i_a != -1:
        I_a = [i_a, i_b] if qd.static(rigid_config.batch_links_info) else i_a
        for i_d in range(dyn_info.links.dof_start[I_a], dyn_info.links.dof_end[I_a]):
            vel, ang = func_link_dof_jacobian(i_la, i_d, i_b, dyn_state)
            col = qd.Vector([vel[0], vel[1], vel[2], ang[0], ang[1], ang[2]], dt=gs.qd_float)
            row = block.transpose() @ col
            i_c = i_lb
            while i_c != -1:
                I_c = [i_c, i_b] if qd.static(rigid_config.batch_links_info) else i_c
                for j_d in range(dyn_info.links.dof_start[I_c], dyn_info.links.dof_end[I_c]):
                    val = func_jacobian_column_dot(i_lb, j_d, i_b, row, dyn_state)
                    qd.atomic_add(H_dense[i_b, i_d, j_d], val)
                i_c = dyn_info.links.parent_idx[I_c]
        i_a = dyn_info.links.parent_idx[I_a]


@qd.func
def _add_link_point_diag(
    i_l,
    r_l,
    D_mat,
    i_b,
    pcg_diag: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_config: qd.template(),
):
    """Accumulate diagonal of J_l^T Phi(r_l)^T D_mat Phi(r_l) J_l into pcg_diag."""
    i_a = i_l
    while i_a != -1:
        I_a = [i_a, i_b] if qd.static(rigid_config.batch_links_info) else i_a
        for i_d in range(dyn_info.links.dof_start[I_a], dyn_info.links.dof_end[I_a]):
            vel, ang = func_link_dof_jacobian(i_l, i_d, i_b, dyn_state)
            v = vel + ang.cross(r_l)
            qd.atomic_add(pcg_diag[i_d, i_b], v.dot(D_mat @ v))
        i_a = dyn_info.links.parent_idx[I_a]


# =========================================== forward LBS updates ===========================================


@qd.func
def func_update_nested_posed(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    dyn_state: DynState,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    skip_ls_done,
    all_envs_unconditional: qd.template(),
):
    """Update posed world positions and vertex Jacobians J_u for all nested soft vertices."""
    n_verts = soft_state.verts_pos.shape[0]
    EPS = mochi_info.EPS[None]
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_v, i_slot in qd.ndrange(n_verts, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_verts, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        if qd.static(not all_envs_unconditional):  # noqa: SIM102
            if not func_is_env_active(i_b, mochi_state, skip_ls_done):
                continue
        i_e = soft_info.verts_entity_idx[i_v]
        if not skinned_info.soft_is_nested[i_e]:
            continue
        p = soft_state.verts_pos[i_v, i_b]
        x, J = func_lbs_pose_and_J(
            p,
            skinned_info.soft_vert_bone_start[i_v],
            skinned_info.soft_vert_bone_end[i_v],
            skinned_info.soft_bone_link,
            skinned_info.soft_bone_weight,
            i_b,
            dyn_state,
            skinned_info,
            EPS,
        )
        skinned_state.soft_verts_posed_pos[i_v, i_b] = x
        skinned_state.soft_verts_skin_J[i_v, i_b] = J


@qd.kernel
def kernel_update_nested_posed(
    dyn_state: DynState,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    skip_ls_done: qd.i32,
    all_envs_unconditional: qd.template(),
):
    func_update_nested_posed(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        dyn_state,
        mochi_info,
        mochi_state,
        soft_info,
        soft_state,
        skinned_info,
        skinned_state,
        rigid_config,
        skip_ls_done,
        all_envs_unconditional,
    )


@qd.func
def func_skin_vertex_unposed(
    i_sv,
    i_b,
    soft_info: MochiSoftInfo,
    verts_pos: qd.Tensor,
    skinned_info: MochiSkinnedInfo,
    mochi_config: qd.template(),
):
    """Unposed coordinate p_i = x_{i,0} + alpha_i (p_{s(i)} - x_{s(i),0}) of a skinned/blended vertex."""
    p = skinned_info.skin_verts_rest[i_sv]
    if qd.static(mochi_config.has_blended_skin):
        i_soft_v = skinned_info.skin_verts_blend_soft_vert[i_sv]
        if i_soft_v >= 0:
            alpha = skinned_info.skin_verts_blend_weight[i_sv]
            u = verts_pos[i_soft_v, i_b] - soft_info.verts_rest[i_soft_v]
            p = p + alpha * u
    return p


@qd.func
def func_update_skinned_verts(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    dyn_state: DynState,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
    skip_ls_done,
    all_envs_unconditional: qd.template(),
    collision_only: qd.template(),
):
    """Update world positions (and J_u for blended vertices) of articulated LBS / blended skin vertices."""
    n_verts = skinned_info.n_skin_verts[None]
    EPS = mochi_info.EPS[None]
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_sv, i_slot in qd.ndrange(n_verts, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_verts, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        if qd.static(not all_envs_unconditional):  # noqa: SIM102
            if not func_is_env_active(i_b, mochi_state, skip_ls_done):
                continue
        if qd.static(collision_only):  # noqa: SIM102
            if not skinned_info.skins_enable_collision[skinned_info.skin_verts_skin_idx[i_sv]]:
                continue
        p = func_skin_vertex_unposed(i_sv, i_b, soft_info, soft_state.verts_pos, skinned_info, mochi_config)
        x, J = func_lbs_pose_and_J(
            p,
            skinned_info.skin_verts_bone_start[i_sv],
            skinned_info.skin_verts_bone_end[i_sv],
            skinned_info.skin_bone_link,
            skinned_info.skin_bone_weight,
            i_b,
            dyn_state,
            skinned_info,
            EPS,
        )
        skinned_state.skin_verts_pos[i_sv, i_b] = x
        skinned_state.skin_verts_skin_J[i_sv, i_b] = J


@qd.kernel
def kernel_update_skinned_verts(
    dyn_state: DynState,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
    skip_ls_done: qd.i32,
    all_envs_unconditional: qd.template(),
    collision_only: qd.template(),
):
    func_update_skinned_verts(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        dyn_state,
        mochi_info,
        mochi_state,
        soft_info,
        soft_state,
        skinned_info,
        skinned_state,
        rigid_config,
        mochi_config,
        skip_ls_done,
        all_envs_unconditional,
        collision_only,
    )


@qd.kernel
def kernel_update_visual_skinned_verts(
    dyn_state: DynState,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
):
    """Update world positions of visual-only (enable_collision=False) skinned meshes on render or readback."""
    n_verts = skinned_info.n_skin_verts[None]
    _B = mochi_state.n_envs_all[None]
    EPS = mochi_info.EPS[None]
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_sv, i_b in qd.ndrange(n_verts, _B):
        if skinned_info.skins_enable_collision[skinned_info.skin_verts_skin_idx[i_sv]]:
            continue
        p = func_skin_vertex_unposed(i_sv, i_b, soft_info, soft_state.verts_pos, skinned_info, mochi_config)
        skinned_state.skin_verts_pos[i_sv, i_b] = func_lbs_pose(
            p,
            skinned_info.skin_verts_bone_start[i_sv],
            skinned_info.skin_verts_bone_end[i_sv],
            skinned_info.skin_bone_link,
            skinned_info.skin_bone_weight,
            i_b,
            dyn_state,
            skinned_info,
            EPS,
        )


# =========================================== 5b: nested soft lifecycle ===========================================


@qd.func
def func_nested_soft_step_start(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    dyn_state: DynState,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
):
    """Shift posed multistep history, evaluate stage-start posed positions/velocities, and posed F_stage_start.

    Runs after forward kinematics on the stage-start configuration so ``dyn_state.links`` holds stage-start link poses.
    """
    n_verts = soft_state.verts_pos.shape[0]
    n_posed_elems = skinned_info.n_nested_posed_elems[None]
    EPS = mochi_info.EPS[None]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_v, i_slot in qd.ndrange(n_verts, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_verts, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        i_e = soft_info.verts_entity_idx[i_v]
        if not skinned_info.soft_is_nested[i_e]:
            continue
        is_asleep = False
        if qd.static(mochi_config.use_sleeping):
            is_asleep = soft_state.entities_is_asleep[i_e, i_b]
        # Shift posed history from end of previous step.
        x_prev = skinned_state.soft_verts_posed_pos[i_v, i_b]
        v_prev = skinned_state.soft_verts_posed_vel[i_v, i_b]
        skinned_state.soft_verts_posed_pos_prev[1, i_v, i_b] = skinned_state.soft_verts_posed_pos_prev[0, i_v, i_b]
        skinned_state.soft_verts_posed_pos_prev[0, i_v, i_b] = x_prev
        skinned_state.soft_verts_posed_vel_prev[1, i_v, i_b] = skinned_state.soft_verts_posed_vel_prev[0, i_v, i_b]
        skinned_state.soft_verts_posed_vel_prev[0, i_v, i_b] = v_prev

        pos_step_start = x_prev
        vel_stage_start = v_prev
        if qd.static(mochi_config.integrator == INTEGRATOR.BDF2):  # noqa: SIM102
            if mochi_state.n_hist[i_b] >= 2 and not is_asleep:
                pos_step_start = x_prev + BDF2_ALPHA_2 * (skinned_state.soft_verts_posed_pos_prev[1, i_v, i_b] - x_prev)
                vel_stage_start = v_prev + BDF2_ALPHA_2 * (
                    skinned_state.soft_verts_posed_vel_prev[1, i_v, i_b] - v_prev
                )
        skinned_state.soft_verts_posed_pos_step_start[i_v, i_b] = pos_step_start
        skinned_state.soft_verts_posed_vel_stage_start[i_v, i_b] = vel_stage_start

        # Evaluate current stage-start posed position at (q_stage_start, p_stage_start).
        x_now, J_now = func_lbs_pose_and_J(
            soft_state.verts_pos[i_v, i_b],
            skinned_info.soft_vert_bone_start[i_v],
            skinned_info.soft_vert_bone_end[i_v],
            skinned_info.soft_bone_link,
            skinned_info.soft_bone_weight,
            i_b,
            dyn_state,
            skinned_info,
            EPS,
        )
        skinned_state.soft_verts_posed_pos[i_v, i_b] = x_now
        skinned_state.soft_verts_posed_pos_stage_start[i_v, i_b] = pos_step_start
        skinned_state.soft_verts_skin_J[i_v, i_b] = J_now

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_nel, i_slot in (
        qd.ndrange(n_posed_elems, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_posed_elems, 1)
    ):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        i_el = skinned_info.nested_posed_elems[i_nel]
        v = soft_info.elems_v[i_el]
        x3 = skinned_state.soft_verts_posed_pos_stage_start[v[3], i_b]
        Ds = qd.Matrix.cols(
            [
                skinned_state.soft_verts_posed_pos_stage_start[v[0], i_b] - x3,
                skinned_state.soft_verts_posed_pos_stage_start[v[1], i_b] - x3,
                skinned_state.soft_verts_posed_pos_stage_start[v[2], i_b] - x3,
            ]
        )
        skinned_state.nested_elems_F_posed_stage_start[i_nel, i_b] = Ds @ soft_info.elems_Dm_inv[i_el]


@qd.kernel
def kernel_nested_soft_step_start(
    dyn_state: DynState,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
):
    func_nested_soft_step_start(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        dyn_state,
        mochi_info,
        mochi_state,
        soft_info,
        soft_state,
        skinned_info,
        skinned_state,
        rigid_config,
        mochi_config,
    )


@qd.func
def func_nested_soft_post_stage(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    dyn_state: DynState,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
):
    """Recover finite-difference posed velocities of nested soft vertices; handle divergence and sleeping."""
    n_verts = soft_state.verts_pos.shape[0]
    EPS = mochi_info.EPS[None]
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_v, i_slot in qd.ndrange(n_verts, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_verts, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        i_e = soft_info.verts_entity_idx[i_v]
        if not skinned_info.soft_is_nested[i_e]:
            continue
        x_now, J_now = func_lbs_pose_and_J(
            soft_state.verts_pos[i_v, i_b],
            skinned_info.soft_vert_bone_start[i_v],
            skinned_info.soft_vert_bone_end[i_v],
            skinned_info.soft_bone_link,
            skinned_info.soft_bone_weight,
            i_b,
            dyn_state,
            skinned_info,
            EPS,
        )
        skinned_state.soft_verts_posed_pos[i_v, i_b] = x_now
        skinned_state.soft_verts_skin_J[i_v, i_b] = J_now
        is_at_rest = mochi_state.status[i_b] == SOLVE_STATUS.DIVERGED
        if qd.static(mochi_config.use_sleeping):
            is_at_rest = is_at_rest or soft_state.entities_is_asleep[i_e, i_b]
        if is_at_rest:
            skinned_state.soft_verts_posed_vel[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)
            if mochi_state.status[i_b] == SOLVE_STATUS.DIVERGED:
                for j in qd.static(range(N_HISTORY)):
                    skinned_state.soft_verts_posed_pos_prev[j, i_v, i_b] = x_now
                    skinned_state.soft_verts_posed_vel_prev[j, i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)
        else:
            h = mochi_state.dt_stage[i_b]
            skinned_state.soft_verts_posed_vel[i_v, i_b] = (
                x_now - skinned_state.soft_verts_posed_pos_step_start[i_v, i_b]
            ) / h


@qd.kernel
def kernel_nested_soft_post_stage(
    dyn_state: DynState,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
):
    func_nested_soft_post_stage(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        dyn_state,
        mochi_info,
        mochi_state,
        soft_info,
        soft_state,
        skinned_info,
        skinned_state,
        rigid_config,
        mochi_config,
    )


@qd.func
def _nested_frame_velocity(
    p,
    i_v,
    i_b,
    dyn_state: DynState,
    dyn_info: DynInfo,
    mochi_info: MochiInfo,
    skinned_info: MochiSkinnedInfo,
    rigid_config: qd.template(),
):
    """Velocity induced by the parent at a fixed unposed coordinate."""
    vel = qd.Vector.zero(gs.qd_float, 3)
    for k in range(skinned_info.soft_vert_bone_start[i_v], skinned_info.soft_vert_bone_end[i_v]):
        i_l = skinned_info.soft_bone_link[k]
        if mochi_info.links.is_dynamic[i_l]:
            r = func_bone_lever_arm(p, i_l, i_b, dyn_state, skinned_info, mochi_info.EPS[None])
            vel += skinned_info.soft_bone_weight[k] * func_link_point_displacement(
                i_l, i_b, r, dyn_state.dofs.vel, dyn_state, dyn_info, rigid_config
            )
    return vel


@qd.kernel
def kernel_nested_world_to_local(
    envs: qd.types.ndarray(),
    vertices: qd.types.ndarray(),
    indexed: qd.template(),
    v_start: qd.i32,
    world: qd.types.ndarray(),
    local: qd.types.ndarray(),
    velocity: qd.template(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    mochi_info: MochiInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    rigid_config: qd.template(),
):
    """Convert only the requested vertices. A singular blend leaves a nonfinite result for the caller to reject."""
    eps = mochi_info.EPS[None]
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for row, col in qd.ndrange(envs.shape[0], world.shape[1]):
        i_b = envs[row]
        v = col
        if qd.static(indexed):
            v = vertices[row, col]
        if v < 0:
            for k in qd.static(range(3)):
                local[row, col, k] = 0.0
            continue
        i_v = v_start + v
        p = soft_state.verts_pos[i_v, i_b]
        x, J = func_lbs_pose_and_J(
            p,
            skinned_info.soft_vert_bone_start[i_v],
            skinned_info.soft_vert_bone_end[i_v],
            skinned_info.soft_bone_link,
            skinned_info.soft_bone_weight,
            i_b,
            dyn_state,
            skinned_info,
            eps,
        )
        target = qd.Vector([world[row, col, k] for k in qd.static(range(3))], dt=gs.qd_float)
        if qd.abs(J.determinant()) > eps:
            result = qd.Vector.zero(gs.qd_float, 3)
            if qd.static(velocity):
                frame_vel = _nested_frame_velocity(
                    p, i_v, i_b, dyn_state, dyn_info, mochi_info, skinned_info, rigid_config
                )
                result = J.inverse() @ (target - frame_vel)
            else:
                result = p + J.inverse() @ (target - x)
            for k in qd.static(range(3)):
                local[row, col, k] = result[k]


@qd.kernel
def kernel_reset_nested_history(
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    mochi_info: MochiInfo,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    reset_history: qd.template(),
):
    """Rebuild posed positions and posed velocities of nested soft vertices from current (qpos, dofs.vel, verts_pos,
    verts_vel) after external state edits or initialization.
    """
    n_verts = soft_state.verts_pos.shape[0]
    EPS = mochi_info.EPS[None]
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_v, i_b_ in qd.ndrange(n_verts, envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        i_e = soft_info.verts_entity_idx[i_v]
        if not skinned_info.soft_is_nested[i_e]:
            continue
        p = soft_state.verts_pos[i_v, i_b]
        x, J = func_lbs_pose_and_J(
            p,
            skinned_info.soft_vert_bone_start[i_v],
            skinned_info.soft_vert_bone_end[i_v],
            skinned_info.soft_bone_link,
            skinned_info.soft_bone_weight,
            i_b,
            dyn_state,
            skinned_info,
            EPS,
        )
        vel = J @ soft_state.verts_vel[i_v, i_b] + _nested_frame_velocity(
            p, i_v, i_b, dyn_state, dyn_info, mochi_info, skinned_info, rigid_config
        )
        skinned_state.soft_verts_posed_pos[i_v, i_b] = x
        skinned_state.soft_verts_posed_vel[i_v, i_b] = vel
        skinned_state.soft_verts_skin_J[i_v, i_b] = J
        if qd.static(reset_history):
            for j in qd.static(range(N_HISTORY)):
                skinned_state.soft_verts_posed_pos_prev[j, i_v, i_b] = x
                skinned_state.soft_verts_posed_vel_prev[j, i_v, i_b] = vel


# =========================================== 5b: nested soft element assembly ===========================================


@qd.func
def func_nested_soft_assemble_elements(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    dyn_state: DynState,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
    assem_obj: qd.template(),
    assem_res: qd.template(),
    assem_dres,
    skip_ls_done,
):
    """Assemble nested soft tetrahedral elements with per-entity posed/unposed inertia, gravity, and elastic stress.

    Unposed terms assemble directly in unposed coordinates ``p = x_0 + u`` into ``res`` and ``csr_values`` (zero
    articulated coupling). Posed terms evaluate in world coordinates ``x = T(q)(p)``, pull residuals back to both soft
    DOFs (``J_u^T r_x``) and articulated links (``sum w (r_x, r_l x r_x)``), scatter ``J_u^T K_x J_u`` into
    ``csr_values`` and ``verts_H_diag``, and store ``K_x`` in ``nested_elems_H_posed`` for the coupled linear solver.
    """
    n_elems = soft_info.elems_v.shape[0]
    EPS = mochi_info.EPS[None]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_el, i_slot in qd.ndrange(n_elems, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_elems, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        if not func_is_env_active(i_b, mochi_state, skip_ls_done):
            continue
        vol = soft_info.elems_vol[i_el]
        if vol <= 0.0:
            continue
        i_e = soft_info.elems_entity_idx[i_el]
        if not skinned_info.soft_is_nested[i_e]:
            continue
        if qd.static(mochi_config.use_sleeping):  # noqa: SIM102
            if soft_state.entities_is_asleep[i_e, i_b]:
                continue

        v = soft_info.elems_v[i_el]
        h = mochi_state.dt_stage[i_b]
        rho = soft_info.entities_rho[i_e]
        mu = soft_info.entities_mu[i_e]
        lam = soft_info.entities_lam[i_e]
        model = soft_info.entities_model[i_e]
        Dm_inv = soft_info.elems_Dm_inv[i_el]

        has_inertia = skinned_info.soft_has_inertia[i_e]
        has_stress = skinned_info.soft_has_stress[i_e]
        has_gravity = soft_info.entities_has_gravity[i_e]
        inertia_posed = skinned_info.soft_inertia_posed[i_e]
        stress_posed = skinned_info.soft_stress_posed[i_e]
        i_nel = skinned_info.elems_nested_idx[i_el]

        energy = gs.qd_float(0.0)
        res_u = qd.Matrix.zero(gs.qd_float, 4, 3)
        res_x = qd.Matrix.zero(gs.qd_float, 4, 3)
        K_u = qd.Matrix.zero(gs.qd_float, 12, 12)
        K_x = qd.Matrix.zero(gs.qd_float, 12, 12)

        # ---- Inertia & mass damping ----
        if has_inertia:
            m_unit = rho * vol / 20.0
            c_inertia = m_unit / (h * h)
            c_damping = m_unit * soft_info.entities_mass_damping[i_e] / h
            a = qd.Matrix.zero(gs.qd_float, 4, 3)
            b = qd.Matrix.zero(gs.qd_float, 4, 3)
            for f in qd.static(range(4)):
                pos = (
                    skinned_state.soft_verts_posed_pos[v[f], i_b] if inertia_posed else soft_state.verts_pos[v[f], i_b]
                )
                pos_ss = (
                    skinned_state.soft_verts_posed_pos_stage_start[v[f], i_b]
                    if inertia_posed
                    else soft_state.verts_pos_stage_start[v[f], i_b]
                )
                vel_ss = (
                    skinned_state.soft_verts_posed_vel_stage_start[v[f], i_b]
                    if inertia_posed
                    else soft_state.verts_vel_stage_start[v[f], i_b]
                )
                for k in qd.static(range(3)):
                    a[f, k] = pos[k] - pos_ss[k] - h * vel_ss[k]
                    b[f, k] = pos[k] - pos_ss[k]
            for f in qd.static(range(4)):
                for g in qd.static(range(4)):
                    m_fg = gs.qd_float(_CONSISTENT_MASS[f][g])
                    for k in qd.static(range(3)):
                        r_val = m_fg * (c_inertia * a[g, k] + c_damping * b[g, k])
                        if inertia_posed:
                            res_x[f, k] += r_val
                        else:
                            res_u[f, k] += r_val
                        if qd.static(assem_obj):
                            energy += 0.5 * m_fg * (c_inertia * a[f, k] * a[g, k] + c_damping * b[f, k] * b[g, k])
                    if assem_dres:
                        k_fg = m_fg * (c_inertia + c_damping)
                        for k in qd.static(range(3)):
                            if inertia_posed:
                                K_x[3 * f + k, 3 * g + k] += k_fg
                            else:
                                K_u[3 * f + k, 3 * g + k] += k_fg

        # ---- Gravity (always posed when enabled) ----
        if has_gravity:
            gravity = mochi_info.gravity[i_b]
            for f in qd.static(range(4)):
                pos = skinned_state.soft_verts_posed_pos[v[f], i_b]
                for k in qd.static(range(3)):
                    res_x[f, k] -= 0.25 * rho * vol * gravity[k]
                    if qd.static(assem_obj):
                        energy -= 0.25 * rho * vol * gravity[k] * pos[k]

        # ---- Elastic stress & stiffness damping ----
        if has_stress:
            x0 = skinned_state.soft_verts_posed_pos[v[0], i_b] if stress_posed else soft_state.verts_pos[v[0], i_b]
            x1 = skinned_state.soft_verts_posed_pos[v[1], i_b] if stress_posed else soft_state.verts_pos[v[1], i_b]
            x2 = skinned_state.soft_verts_posed_pos[v[2], i_b] if stress_posed else soft_state.verts_pos[v[2], i_b]
            x3 = skinned_state.soft_verts_posed_pos[v[3], i_b] if stress_posed else soft_state.verts_pos[v[3], i_b]
            F = qd.Matrix.cols([x0 - x3, x1 - x3, x2 - x3]) @ Dm_inv
            g0 = qd.Vector([Dm_inv[0, 0], Dm_inv[0, 1], Dm_inv[0, 2]], dt=gs.qd_float)
            g1 = qd.Vector([Dm_inv[1, 0], Dm_inv[1, 1], Dm_inv[1, 2]], dt=gs.qd_float)
            g2 = qd.Vector([Dm_inv[2, 0], Dm_inv[2, 1], Dm_inv[2, 2]], dt=gs.qd_float)
            grads = qd.Matrix.rows([g0, g1, g2, -(g0 + g1 + g2)])
            P = func_elastic_stress(model, F, mu, lam)
            if qd.static(assem_obj):
                energy += vol * func_elastic_energy(model, F, mu, lam)
            kappa = soft_info.entities_stiffness_damping[i_e] / h
            has_stiffness_damping = kappa > 0.0
            if has_stiffness_damping:
                F_ss = (
                    skinned_state.nested_elems_F_posed_stage_start[i_nel, i_b]
                    if (stress_posed and i_nel >= 0)
                    else soft_state.elems_F_stage_start[i_el, i_b]
                )
                energy_damping, S_visc = func_stiffness_damping_stress(F, F_ss, mu, lam, kappa)
                P += F @ S_visc
                if qd.static(assem_obj):
                    energy += vol * energy_damping
            for f in qd.static(range(4)):
                g_f = qd.Vector([grads[f, 0], grads[f, 1], grads[f, 2]], dt=gs.qd_float)
                Pg = vol * (P @ g_f)
                for k in qd.static(range(3)):
                    if stress_posed:
                        res_x[f, k] += Pg[k]
                    else:
                        res_u[f, k] += Pg[k]
            if assem_dres:
                K_el = func_tet_stiffness(model, F, mu, lam, EPS, True, grads, vol)
                if has_stiffness_damping:
                    for f in qd.static(range(4)):
                        g_f = qd.Vector([grads[f, 0], grads[f, 1], grads[f, 2]], dt=gs.qd_float)
                        for g in qd.static(range(4)):
                            g_g = qd.Vector([grads[g, 0], grads[g, 1], grads[g, 2]], dt=gs.qd_float)
                            damping = vol * func_stiffness_damping_block(F, g_f, g_g, mu, lam, kappa)
                            for r, c in qd.static(qd.ndrange(3, 3)):
                                K_el[3 * f + r, 3 * g + c] += damping[r, c]
                if stress_posed:
                    K_x += K_el
                else:
                    K_u += K_el

        # ---- Objective & residual pullback ----
        if qd.static(assem_obj):
            qd.atomic_add(mochi_state.obj[i_b], energy)

        if qd.static(assem_res):
            for f in qd.static(range(4)):
                i_v = v[f]
                r_u_f = qd.Vector([res_u[f, 0], res_u[f, 1], res_u[f, 2]], dt=gs.qd_float)
                if inertia_posed or stress_posed or has_gravity:
                    r_x_f = qd.Vector([res_x[f, 0], res_x[f, 1], res_x[f, 2]], dt=gs.qd_float)
                    J_f = skinned_state.soft_verts_skin_J[i_v, i_b]
                    r_u_f += J_f.transpose() @ r_x_f
                    p_f = soft_state.verts_pos[i_v, i_b]
                    for kb in range(skinned_info.soft_vert_bone_start[i_v], skinned_info.soft_vert_bone_end[i_v]):
                        i_l = skinned_info.soft_bone_link[kb]
                        if mochi_info.links.is_dynamic[i_l]:
                            w = skinned_info.soft_bone_weight[kb]
                            r_l = func_bone_lever_arm(p_f, i_l, i_b, dyn_state, skinned_info, EPS)
                            wf = w * r_x_f
                            wq = r_l.cross(wf)
                            for kk in qd.static(range(3)):
                                qd.atomic_add(mochi_state.links_res[i_l, i_b][kk], wf[kk])
                                qd.atomic_add(mochi_state.links_res[i_l, i_b][3 + kk], wq[kk])
                _add_soft_vec(mochi_state.res, i_v, i_b, r_u_f, soft_info)

        # ---- Hessian pullback: soft-soft into CSR & verts_H_diag, posed K_x stored for coupled solve ----
        if assem_dres:
            has_posed_K = i_nel >= 0
            if has_posed_K:
                skinned_state.nested_elems_H_posed[i_nel, i_b] = K_x
                # Transform K_x into soft-soft J_u^T K_x J_u and add to K_u.
                for f in qd.static(range(4)):
                    J_f = skinned_state.soft_verts_skin_J[v[f], i_b]
                    for g in qd.static(range(4)):
                        J_g = skinned_state.soft_verts_skin_J[v[g], i_b]
                        blk = qd.Matrix.zero(gs.qd_float, 3, 3)
                        for r, c in qd.static(qd.ndrange(3, 3)):
                            blk[r, c] = K_x[3 * f + r, 3 * g + c]
                        blk_u = J_f.transpose() @ blk @ J_g
                        for r, c in qd.static(qd.ndrange(3, 3)):
                            K_u[3 * f + r, 3 * g + c] += blk_u[r, c]

            for f in qd.static(range(4)):
                block = qd.Matrix.zero(gs.qd_float, 3, 3)
                for r, c in qd.static(qd.ndrange(3, 3)):
                    block[r, c] = K_u[3 * f + r, 3 * f + c]
                qd.atomic_add(soft_state.verts_H_diag[v[f], i_b], block)
            for f in qd.static(range(4)):
                for r in qd.static(range(3)):
                    row_start = soft_info.csr_start[3 * v[f] + r]
                    for g in qd.static(range(4)):
                        pos = row_start + soft_info.elems_csr_block[i_el, 4 * f + g]
                        for c in qd.static(range(3)):
                            qd.atomic_add(soft_state.csr_values[pos + c, i_b], K_u[3 * f + r, 3 * g + c])


@qd.kernel
def kernel_nested_soft_assemble_elements(
    dyn_state: DynState,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
    assem_obj: qd.template(),
    assem_res: qd.template(),
    assem_dres: qd.i32,
    skip_ls_done: qd.i32,
):
    func_nested_soft_assemble_elements(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        dyn_state,
        mochi_info,
        mochi_state,
        soft_info,
        soft_state,
        skinned_info,
        skinned_state,
        rigid_config,
        mochi_config,
        assem_obj,
        assem_res,
        assem_dres,
        skip_ls_done,
    )


# =========================================== 5a & 5c: skinned/blended contact ===========================================


@qd.func
def func_skinned_store_stage_start(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    dyn_state: DynState,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
):
    """Evaluate and snapshot stage-start world positions of all articulated LBS / blended skin vertices."""
    n_verts = skinned_info.n_skin_verts[None]
    EPS = mochi_info.EPS[None]
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_sv, i_slot in qd.ndrange(n_verts, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_verts, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        if not skinned_info.skins_enable_collision[skinned_info.skin_verts_skin_idx[i_sv]]:
            continue
        # Prescribed vertices already hold their targets. Friction needs the pose before that motion.
        p = func_skin_vertex_unposed(i_sv, i_b, soft_info, soft_state.verts_pos_stage_start, skinned_info, mochi_config)
        x, J = func_lbs_pose_and_J(
            p,
            skinned_info.skin_verts_bone_start[i_sv],
            skinned_info.skin_verts_bone_end[i_sv],
            skinned_info.skin_bone_link,
            skinned_info.skin_bone_weight,
            i_b,
            dyn_state,
            skinned_info,
            EPS,
        )
        skinned_state.skin_verts_pos[i_sv, i_b] = x
        skinned_state.skin_verts_pos_stage_start[i_sv, i_b] = x
        skinned_state.skin_verts_skin_J[i_sv, i_b] = J


@qd.kernel
def kernel_skinned_store_stage_start(
    dyn_state: DynState,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
):
    func_skinned_store_stage_start(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        dyn_state,
        mochi_info,
        mochi_state,
        soft_info,
        soft_state,
        skinned_info,
        skinned_state,
        rigid_config,
        mochi_config,
    )


@qd.func
def func_skinned_conservative_bounds(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    dyn_info: DynInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    mochi_info: MochiInfo,
    contact_state: MochiContactState,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
):
    """Conservative step AABB of every articulated LBS / blended outer skin from stage-start vertex poses and bone pads."""
    n_skins = skinned_info.n_skins[None]
    n_verts = skinned_info.n_skin_verts[None]
    dt = mochi_info.dt[None]
    margin = mochi_info.broadphase_margin[None]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_sk, i_slot in qd.ndrange(n_skins, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_skins, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        skinned_state.skins_step_aabb_min[i_sk, i_b] = qd.Vector([gs.qd_float(1e30)] * 3, dt=gs.qd_float)
        skinned_state.skins_step_aabb_max[i_sk, i_b] = qd.Vector([gs.qd_float(-1e30)] * 3, dt=gs.qd_float)

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_sv, i_slot in qd.ndrange(n_verts, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_verts, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        i_sk = skinned_info.skin_verts_skin_idx[i_sv]
        if not skinned_info.skins_enable_collision[i_sk]:
            continue
        pos = skinned_state.skin_verts_pos_stage_start[i_sv, i_b]
        pad = margin + CONSERVATIVE_MAX_ACCEL * dt * dt
        p = func_skin_vertex_unposed(i_sv, i_b, soft_info, soft_state.verts_pos, skinned_info, mochi_config)
        for kb in range(skinned_info.skin_verts_bone_start[i_sv], skinned_info.skin_verts_bone_end[i_sv]):
            i_l = skinned_info.skin_bone_link[kb]
            pad = qd.max(pad, contact_state.links_step_pad[i_l, i_b])
            if mochi_info.links.is_dynamic[i_l]:
                # The rigid sample cloud may be empty or much smaller than the skin.
                # Bound the lever arm about the COM in the bone's rest frame.
                I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
                com = dyn_info.links.inertial_pos[I_l]
                rest_com = (
                    skinned_info.links_rest_pos[i_l]
                    + gu.qd_quat_to_R(skinned_info.links_rest_quat[i_l], mochi_info.EPS[None]) @ com
                )
                spin = (
                    mochi_state.links_ang_stage_start[i_l, i_b].norm()
                    + mochi_state.links_vsym_stage_start[i_l, i_b].norm()
                )
                speed = mochi_state.links_vel_stage_start[i_l, i_b].norm() + spin * (p - rest_com).norm()
                accel = CONSERVATIVE_MAX_ACCEL
                if mochi_info.links.has_gravity[i_l]:
                    accel += mochi_info.gravity[i_b].norm()
                pad = qd.max(pad, margin + (CONSERVATIVE_SPEED_SCALE * speed + accel * dt) * dt)
        if qd.static(mochi_config.has_blended_skin):
            i_soft_v = skinned_info.skin_verts_blend_soft_vert[i_sv]
            if i_soft_v >= 0:
                speed = soft_state.verts_vel_stage_start[i_soft_v, i_b].norm()
                # A prescribed displacement can exceed the velocity prediction.
                displacement = (
                    soft_state.verts_pos[i_soft_v, i_b] - soft_state.verts_pos_stage_start[i_soft_v, i_b]
                ).norm()
                pad += skinned_info.skin_verts_blend_weight[i_sv] * (
                    displacement + CONSERVATIVE_SPEED_SCALE * speed * dt
                )
        for k in qd.static(range(3)):
            qd.atomic_min(skinned_state.skins_step_aabb_min[i_sk, i_b][k], pos[k] - pad)
            qd.atomic_max(skinned_state.skins_step_aabb_max[i_sk, i_b][k], pos[k] + pad)


@qd.kernel
def kernel_skinned_conservative_bounds(
    dyn_info: DynInfo,
    soft_info: MochiSoftInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    contact_state: MochiContactState,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
):
    func_skinned_conservative_bounds(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        dyn_info,
        mochi_state,
        soft_info,
        mochi_info,
        contact_state,
        soft_state,
        skinned_info,
        skinned_state,
        rigid_config,
        mochi_config,
    )


@qd.func
def _skin_contact_params(i_sk, i_gb, skinned_info: MochiSkinnedInfo, mochi_info: MochiInfo):
    """Explicit skin overrides take precedence over the collider, independently per field."""
    thr = mochi_info.geoms.penalty_threshold[i_gb]
    h = mochi_info.geoms.penalty_smoothing_half_distance[i_gb]
    max_align = mochi_info.geoms.max_alignment_normals[i_gb]
    smooth = mochi_info.geoms.alignment_smoothing_fraction[i_gb]
    if skinned_info.skins_contact_override[i_sk, 0]:
        thr = skinned_info.skins_penalty_threshold[i_sk]
    if skinned_info.skins_contact_override[i_sk, 1]:
        h = skinned_info.skins_penalty_smoothing_half_distance[i_sk]
    if skinned_info.skins_contact_override[i_sk, 2]:
        max_align = skinned_info.skins_max_alignment_normals[i_sk]
    if skinned_info.skins_contact_override[i_sk, 3]:
        smooth = skinned_info.skins_alignment_smoothing_fraction[i_sk]
    return thr, h, max_align, smooth


@qd.func
def func_skinned_broadphase(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    contact_state: MochiContactState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    errno: qd.Tensor,
    readback: qd.template(),
):
    """Enumerate candidate (skin, rigid collider geom) pairs whose conservative bounds overlap."""
    n_skins = skinned_info.n_skins[None]
    n_geoms = dyn_state.geoms.pos.shape[0]
    max_pairs = skinned_state.skin_pair_skin_a.shape[0]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_slot in range(n_envs[None]) if qd.static(not per_env) else range(1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        skinned_state.n_skin_pairs[i_b] = 0

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_sk, i_gb, i_slot in (
        qd.ndrange(n_skins, n_geoms, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_skins, n_geoms, 1)
    ):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        if not mochi_state.is_active[i_b]:
            continue
        if not skinned_info.skins_enable_collision[i_sk]:
            continue
        if skinned_info.skins_sample_end[i_sk] <= skinned_info.skins_sample_start[i_sk]:
            continue
        if mochi_info.geoms.collider_type[i_gb] == COLLIDER_TYPE.NONE:
            continue
        i_lb = dyn_info.geoms.link_idx[i_gb]
        if not skinned_info.skins_links_pair_enabled[i_sk, i_lb]:
            continue
        if mochi_info.geoms.collider_type[i_gb] != COLLIDER_TYPE.PLANE:
            thr, _, _, _ = _skin_contact_params(i_sk, i_gb, skinned_info, mochi_info)
            band = qd.max(thr, 0.0)
            if qd.static(not readback):
                band += contact_state.links_step_pad[i_lb, i_b]
            geom_min = dyn_state.geoms.aabb_min[i_gb, i_b] - band
            geom_max = dyn_state.geoms.aabb_max[i_gb, i_b] + band
            if (skinned_state.skins_step_aabb_max[i_sk, i_b] < geom_min).any():
                continue
            if (skinned_state.skins_step_aabb_min[i_sk, i_b] > geom_max).any():
                continue
        i_p = qd.atomic_add(skinned_state.n_skin_pairs[i_b], 1)
        if i_p < max_pairs:
            skinned_state.skin_pair_skin_a[i_p, i_b] = i_sk
            skinned_state.skin_pair_link_b[i_p, i_b] = i_lb
            skinned_state.skin_pair_geom_b[i_p, i_b] = i_gb
        else:
            qd.atomic_or(errno[i_b], MochiErrorCode.OVERFLOW_MOCHI_CONTACT_PAIRS)

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_slot in range(n_envs[None]) if qd.static(not per_env) else range(1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        skinned_state.n_skin_pairs[i_b] = qd.min(skinned_state.n_skin_pairs[i_b], max_pairs)


@qd.kernel
def kernel_skinned_broadphase(
    dyn_state: DynState,
    dyn_info: DynInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    contact_state: MochiContactState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    errno: qd.Tensor,
    readback: qd.template(),
):
    if qd.static(readback):
        # Fixed colliders can move between steps. Refit from current positions without changing friction history.
        for i_sk, i_b in qd.ndrange(skinned_info.n_skins[None], mochi_state.n_envs_all[None]):
            if not skinned_info.skins_enable_collision[i_sk]:
                continue
            lower = qd.Vector([gs.qd_float(1e30)] * 3, dt=gs.qd_float)
            upper = -lower
            for i_sv in range(skinned_info.skins_vert_start[i_sk], skinned_info.skins_vert_end[i_sk]):
                pos = skinned_state.skin_verts_pos[i_sv, i_b]
                lower = qd.min(lower, pos)
                upper = qd.max(upper, pos)
            skinned_state.skins_step_aabb_min[i_sk, i_b] = lower
            skinned_state.skins_step_aabb_max[i_sk, i_b] = upper
    func_skinned_broadphase(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        dyn_state,
        dyn_info,
        mochi_info,
        mochi_state,
        contact_state,
        skinned_info,
        skinned_state,
        rigid_config,
        errno,
        readback,
    )


@qd.func
def func_skinned_zero_assembly(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    mochi_state: MochiState,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    skip_ls_done,
):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_slot in range(n_envs[None]) if qd.static(not per_env) else range(1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        if func_is_env_active(i_b, mochi_state, skip_ls_done):
            skinned_state.n_skin_hits[i_b] = 0


@qd.kernel
def kernel_skinned_zero_assembly(
    mochi_state: MochiState,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    skip_ls_done: qd.i32,
):
    func_skinned_zero_assembly(
        0, False, mochi_state.all_envs, mochi_state.n_envs_all, mochi_state, skinned_state, rigid_config, skip_ls_done
    )


@qd.func
def func_skinned_contact_eval(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    sdf_info: SDFInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    island_state: MochiIslandState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
    max_samples_per_skin: int,
    assem_obj: qd.template(),
    assem_res: qd.template(),
    assem_dres,
    skip_ls_done,
    hit_readback: MochiHitReadback,
    record: qd.template(),
    errno: qd.Tensor,
):
    """Evaluate articulated LBS / blended skin contact samples against rigid colliders.

    Pulls contact forces (and non-potential dissipation forces for merit line search) back into both bone link
    residuals and blended nested soft vertex DOFs, accumulates soft-side 3x3 diagonal blocks into ``verts_H_diag``,
    and records active hits for the linear solver (dense Cholesky and matrix-free PCG).
    """
    max_pairs = skinned_state.skin_pair_skin_a.shape[0]
    max_hits = skinned_state.skin_hit_sample.shape[0]
    EPS = mochi_info.EPS[None]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_p, i_s_, i_slot in (
        qd.ndrange(max_pairs, max_samples_per_skin, n_envs[None])
        if qd.static(not per_env)
        else qd.ndrange(max_pairs, max_samples_per_skin, 1)
    ):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        if not func_is_env_active(i_b, mochi_state, skip_ls_done):
            continue
        if i_p >= skinned_state.n_skin_pairs[i_b]:
            continue
        i_sk = skinned_state.skin_pair_skin_a[i_p, i_b]
        i_ss = skinned_info.skins_sample_start[i_sk] + i_s_
        if i_ss >= skinned_info.skins_sample_end[i_sk]:
            continue
        if qd.static(mochi_config.use_sleeping and not record):  # noqa: SIM102
            if island_state.nodes_is_asleep[skinned_info.skins_parent_entity[i_sk], i_b]:
                continue
        i_lb = skinned_state.skin_pair_link_b[i_p, i_b]
        i_gb = skinned_state.skin_pair_geom_b[i_p, i_b]

        sverts = skinned_info.skin_samples_verts[i_ss]
        bary = skinned_info.skin_samples_bary[i_ss]
        x0 = skinned_state.skin_verts_pos[sverts[0], i_b]
        x1 = skinned_state.skin_verts_pos[sverts[1], i_b]
        x2 = skinned_state.skin_verts_pos[sverts[2], i_b]
        pos = bary[0] * x0 + bary[1] * x1 + bary[2] * x2

        thr, h, max_align, align_smooth = _skin_contact_params(i_sk, i_gb, skinned_info, mochi_info)

        aabb_pad = qd.max(thr, 0.0)
        if mochi_info.geoms.collider_type[i_gb] != COLLIDER_TYPE.PLANE:
            if (pos < dyn_state.geoms.aabb_min[i_gb, i_b] - aabb_pad).any():
                continue
            if (pos > dyn_state.geoms.aabb_max[i_gb, i_b] + aabb_pad).any():
                continue

        pos_g = dyn_state.geoms.pos[i_gb, i_b]
        quat_g = dyn_state.geoms.quat[i_gb, i_b]
        pos_geom = gu.qd_inv_transform_by_trans_quat(pos, pos_g, quat_g)
        is_valid, d, grad = query_collider(i_gb, pos_geom, dyn_info.geoms, mochi_info.geoms, sdf_info, mochi_config)
        if not is_valid or d > thr:
            continue

        normal_world = gu.qd_normalize((x1 - x0).cross(x2 - x0), EPS)
        normal_geom = gu.qd_inv_transform_by_quat(normal_world, quat_g)
        pos_start = (
            bary[0] * skinned_state.skin_verts_pos_stage_start[sverts[0], i_b]
            + bary[1] * skinned_state.skin_verts_pos_stage_start[sverts[1], i_b]
            + bary[2] * skinned_state.skin_verts_pos_stage_start[sverts[2], i_b]
        )
        pos_geom_start = gu.qd_inv_transform_by_trans_quat(
            pos_start, mochi_state.geoms_pos_stage_start[i_gb, i_b], mochi_state.geoms_quat_stage_start[i_gb, i_b]
        )
        p_rel = pos_geom - pos_geom_start
        d_start = d - grad.dot(p_rel)

        is_static_b = not mochi_info.links.is_dynamic[i_lb]
        k = qd.sqrt(skinned_info.skins_penalty_coefficient[i_sk] * mochi_info.geoms.penalty_coefficient[i_gb])
        falloff = qd.sqrt(skinned_info.skins_friction_falloff_vel[i_sk] * mochi_info.geoms.friction_falloff_vel[i_gb])
        if is_static_b:
            k = skinned_info.skins_penalty_coefficient[i_sk]
            falloff = skinned_info.skins_friction_falloff_vel[i_sk]
        mu = qd.sqrt(skinned_info.skins_friction[i_sk] * mochi_info.geoms.friction[i_gb])
        c_visc = qd.sqrt(skinned_info.skins_viscous_friction[i_sk] * mochi_info.geoms.viscous_friction[i_gb])
        c_ndamp = qd.sqrt(
            skinned_info.skins_normal_viscous_damping[i_sk] * mochi_info.geoms.normal_viscous_damping[i_gb]
        )

        use_elasto_plastic = False
        presliding = gs.qd_float(1e-4)
        anchor_offset = qd.Vector.zero(gs.qd_float, 3)
        if qd.static(mochi_config.has_elasto_plastic_friction):
            use_elasto_plastic = (
                mu > 0.0
                and skinned_info.skins_prefer_elasto_plastic_friction[i_sk]
                and mochi_info.geoms.prefer_elasto_plastic_friction[i_gb]
            )
            if use_elasto_plastic:
                presliding = qd.sqrt(
                    skinned_info.skins_presliding_displacement[i_sk] * mochi_info.geoms.presliding_displacement[i_gb]
                )
                if is_static_b:
                    presliding = skinned_info.skins_presliding_displacement[i_sk]
                _, anchor_offset = func_lookup_anchor(
                    skinned_state.skin_anchor_geom,
                    skinned_state.skin_anchor_point,
                    i_ss,
                    i_gb,
                    i_b,
                    pos_geom_start,
                    mochi_config.max_friction_anchors_per_sample,
                )

        energy, force_geom, dforce_geom, _, e_diss, f_diss_geom = collision_response(
            d,
            grad,
            normal_geom,
            p_rel,
            d_start,
            k,
            h,
            thr,
            mu,
            falloff,
            c_visc,
            c_ndamp,
            max_align,
            align_smooth,
            use_elasto_plastic,
            presliding,
            anchor_offset,
            mochi_state.dt_stage[i_b],
            EPS,
            mochi_config,
        )

        w = skinned_info.skin_samples_weight[i_ss]
        R_g = gu.qd_quat_to_R(quat_g, EPS)
        wf = w * (R_g @ force_geom)
        D = -w * (R_g @ dforce_geom @ R_g.transpose())
        if qd.static(record):
            # One contact per quadrature point. Split the resultant across its bone links.
            i_la = skinned_info.skin_bone_link[skinned_info.skin_verts_bone_start[sverts[0]]]
            multi = False
            for a in qd.static(range(3)):
                i_sv = sverts[a]
                for kb in range(skinned_info.skin_verts_bone_start[i_sv], skinned_info.skin_verts_bone_end[i_sv]):
                    i_l = skinned_info.skin_bone_link[kb]
                    multi = multi or i_l != i_la
                    qd.atomic_add(
                        mochi_state.links_contact_force[i_l, i_b], bary[a] * skinned_info.skin_bone_weight[kb] * wf
                    )
                if qd.static(mochi_config.has_blended_skin):
                    i_v = skinned_info.skin_verts_blend_soft_vert[i_sv]
                    if i_v >= 0:
                        qd.atomic_add(
                            soft_state.verts_contact_force[i_v, i_b],
                            bary[a] * skinned_info.skin_verts_blend_weight[i_sv] * wf,
                        )
            qd.atomic_add(mochi_state.links_contact_force[i_lb, i_b], -wf)
            idx = qd.atomic_add(hit_readback.n_hits_total[i_b], 1)
            if idx < hit_readback.hit_sample.shape[0]:
                hit_readback.hit_link_a[idx, i_b] = i_la
                hit_readback.hit_multi_link[idx, i_b] = multi
                hit_readback.hit_geom_a[idx, i_b] = -1
                hit_readback.hit_link_b[idx, i_b] = i_lb
                hit_readback.hit_geom_b[idx, i_b] = i_gb
                hit_readback.hit_sample[idx, i_b] = i_ss
                hit_readback.hit_pos[idx, i_b] = pos
                hit_readback.hit_normal[idx, i_b] = gu.qd_normalize(R_g @ grad, EPS)
                hit_readback.hit_force[idx, i_b] = wf
                hit_readback.hit_distance[idx, i_b] = d
                hit_readback.hit_weight[idx, i_b] = w
            else:
                qd.atomic_or(errno[i_b], MochiErrorCode.OVERFLOW_MOCHI_CONTACTS)

        r_b = pos - dyn_state.links.pos[i_lb, i_b]

        if qd.static(assem_obj):
            qd.atomic_add(mochi_state.obj[i_b], w * energy)
            qd.atomic_add(mochi_state.non_pot_obj[i_b], w * e_diss)
            wf_diss = w * (R_g @ f_diss_geom)
            if not is_static_b:
                wq_diss = r_b.cross(wf_diss)
                for kk in qd.static(range(3)):
                    qd.atomic_add(mochi_state.links_non_pot_res[i_lb, i_b][kk], wf_diss[kk])
                    qd.atomic_add(mochi_state.links_non_pot_res[i_lb, i_b][3 + kk], wq_diss[kk])
            for a in qd.static(range(3)):
                i_sv = sverts[a]
                g_diss_a = -bary[a] * wf_diss
                p_sv = func_skin_vertex_unposed(i_sv, i_b, soft_info, soft_state.verts_pos, skinned_info, mochi_config)
                for kb in range(skinned_info.skin_verts_bone_start[i_sv], skinned_info.skin_verts_bone_end[i_sv]):
                    i_l = skinned_info.skin_bone_link[kb]
                    if mochi_info.links.is_dynamic[i_l]:
                        wb = skinned_info.skin_bone_weight[kb]
                        r_l = func_bone_lever_arm(p_sv, i_l, i_b, dyn_state, skinned_info, EPS)
                        wfg = wb * g_diss_a
                        wqg = r_l.cross(wfg)
                        for kk in qd.static(range(3)):
                            qd.atomic_add(mochi_state.links_non_pot_res[i_l, i_b][kk], wfg[kk])
                            qd.atomic_add(mochi_state.links_non_pot_res[i_l, i_b][3 + kk], wqg[kk])
                if qd.static(mochi_config.has_blended_skin):
                    i_soft_v = skinned_info.skin_verts_blend_soft_vert[i_sv]
                    if i_soft_v >= 0:
                        alpha = skinned_info.skin_verts_blend_weight[i_sv]
                        J_sv = skinned_state.skin_verts_skin_J[i_sv, i_b]
                        _add_soft_vec(
                            mochi_state.non_pot_res, i_soft_v, i_b, alpha * (J_sv.transpose() @ g_diss_a), soft_info
                        )

        if qd.static(assem_res):
            if not is_static_b:
                wq = r_b.cross(wf)
                for kk in qd.static(range(3)):
                    qd.atomic_add(mochi_state.links_res[i_lb, i_b][kk], wf[kk])
                    qd.atomic_add(mochi_state.links_res[i_lb, i_b][3 + kk], wq[kk])
            for a in qd.static(range(3)):
                i_sv = sverts[a]
                g_a = -bary[a] * wf
                p_sv = func_skin_vertex_unposed(i_sv, i_b, soft_info, soft_state.verts_pos, skinned_info, mochi_config)
                for kb in range(skinned_info.skin_verts_bone_start[i_sv], skinned_info.skin_verts_bone_end[i_sv]):
                    i_l = skinned_info.skin_bone_link[kb]
                    if mochi_info.links.is_dynamic[i_l]:
                        wb = skinned_info.skin_bone_weight[kb]
                        r_l = func_bone_lever_arm(p_sv, i_l, i_b, dyn_state, skinned_info, EPS)
                        wfg = wb * g_a
                        wqg = r_l.cross(wfg)
                        for kk in qd.static(range(3)):
                            qd.atomic_add(mochi_state.links_res[i_l, i_b][kk], wfg[kk])
                            qd.atomic_add(mochi_state.links_res[i_l, i_b][3 + kk], wqg[kk])
                if qd.static(mochi_config.has_blended_skin):
                    i_soft_v = skinned_info.skin_verts_blend_soft_vert[i_sv]
                    if i_soft_v >= 0:
                        alpha = skinned_info.skin_verts_blend_weight[i_sv]
                        J_sv = skinned_state.skin_verts_skin_J[i_sv, i_b]
                        _add_soft_vec(mochi_state.res, i_soft_v, i_b, alpha * (J_sv.transpose() @ g_a), soft_info)

        if assem_dres:
            if qd.static(mochi_config.has_blended_skin):
                for a in qd.static(range(3)):
                    i_sv = sverts[a]
                    i_soft_v = skinned_info.skin_verts_blend_soft_vert[i_sv]
                    if i_soft_v >= 0:
                        c_a = bary[a] * skinned_info.skin_verts_blend_weight[i_sv]
                        J_sv = skinned_state.skin_verts_skin_J[i_sv, i_b]
                        qd.atomic_add(
                            soft_state.verts_H_diag[i_soft_v, i_b], (c_a * c_a) * (J_sv.transpose() @ D @ J_sv)
                        )
            i_h = qd.atomic_add(skinned_state.n_skin_hits[i_b], 1)
            if i_h < max_hits:
                skinned_state.skin_hit_sample[i_h, i_b] = i_ss
                skinned_state.skin_hit_link_b[i_h, i_b] = -1 if is_static_b else i_lb
                skinned_state.skin_hit_r_b[i_h, i_b] = r_b
                skinned_state.skin_hit_D[i_h, i_b] = func_mat3_to_sym6(D)
            else:
                qd.atomic_or(errno[i_b], MochiErrorCode.OVERFLOW_MOCHI_CONTACTS)


@qd.kernel
def kernel_skinned_contact_eval(
    dyn_state: DynState,
    dyn_info: DynInfo,
    sdf_info: SDFInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    island_state: MochiIslandState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
    max_samples_per_skin: int,
    assem_obj: qd.template(),
    assem_res: qd.template(),
    assem_dres: qd.i32,
    skip_ls_done: qd.i32,
    hit_readback: MochiHitReadback,
    record: qd.template(),
    errno: qd.Tensor,
):
    func_skinned_contact_eval(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        dyn_state,
        dyn_info,
        sdf_info,
        mochi_info,
        mochi_state,
        island_state,
        soft_info,
        soft_state,
        skinned_info,
        skinned_state,
        rigid_config,
        mochi_config,
        max_samples_per_skin,
        assem_obj,
        assem_res,
        assem_dres,
        skip_ls_done,
        hit_readback,
        record,
        errno,
    )


@qd.func
def func_skinned_update_friction_anchors(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    sdf_info: SDFInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    island_state: MochiIslandState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
    max_samples_per_skin: int,
    errno: qd.Tensor,
):
    """Advance elasto-plastic contact friction anchors for articulated LBS / blended skin samples at step end."""
    if qd.static(not (mochi_config.has_skinned and mochi_config.has_elasto_plastic_friction)):
        return
    max_pairs = skinned_state.skin_pair_skin_a.shape[0]
    n_samples = skinned_info.n_skin_samples[None]
    max_anchors = qd.static(mochi_config.max_friction_anchors_per_sample)
    EPS = mochi_info.EPS[None]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_ss, i_slot in qd.ndrange(n_samples, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_samples, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        skinned_state.skin_next_anchor_count[i_ss, i_b] = 0

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_p, i_s_, i_slot in (
        qd.ndrange(max_pairs, max_samples_per_skin, n_envs[None])
        if qd.static(not per_env)
        else qd.ndrange(max_pairs, max_samples_per_skin, 1)
    ):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        if mochi_state.status[i_b] == SOLVE_STATUS.DIVERGED or i_p >= skinned_state.n_skin_pairs[i_b]:
            continue
        i_sk = skinned_state.skin_pair_skin_a[i_p, i_b]
        i_ss = skinned_info.skins_sample_start[i_sk] + i_s_
        if i_ss >= skinned_info.skins_sample_end[i_sk]:
            continue
        if qd.static(mochi_config.use_sleeping):  # noqa: SIM102
            if island_state.nodes_is_asleep[skinned_info.skins_parent_entity[i_sk], i_b]:
                continue
        i_lb = skinned_state.skin_pair_link_b[i_p, i_b]
        i_gb = skinned_state.skin_pair_geom_b[i_p, i_b]
        if not (
            skinned_info.skins_prefer_elasto_plastic_friction[i_sk]
            and mochi_info.geoms.prefer_elasto_plastic_friction[i_gb]
        ):
            continue
        if skinned_info.skins_friction[i_sk] <= 0.0 or mochi_info.geoms.friction[i_gb] <= 0.0:
            continue
        sverts = skinned_info.skin_samples_verts[i_ss]
        bary = skinned_info.skin_samples_bary[i_ss]
        x0 = skinned_state.skin_verts_pos[sverts[0], i_b]
        x1 = skinned_state.skin_verts_pos[sverts[1], i_b]
        x2 = skinned_state.skin_verts_pos[sverts[2], i_b]
        pos = bary[0] * x0 + bary[1] * x1 + bary[2] * x2
        thr, _, max_align, align_smooth = _skin_contact_params(i_sk, i_gb, skinned_info, mochi_info)
        aabb_pad = qd.max(thr, 0.0)
        if mochi_info.geoms.collider_type[i_gb] != COLLIDER_TYPE.PLANE:
            if (pos < dyn_state.geoms.aabb_min[i_gb, i_b] - aabb_pad).any():
                continue
            if (pos > dyn_state.geoms.aabb_max[i_gb, i_b] + aabb_pad).any():
                continue
        pos_g = dyn_state.geoms.pos[i_gb, i_b]
        quat_g = dyn_state.geoms.quat[i_gb, i_b]
        pos_geom = gu.qd_inv_transform_by_trans_quat(pos, pos_g, quat_g)
        is_valid, d, grad = query_collider(i_gb, pos_geom, dyn_info.geoms, mochi_info.geoms, sdf_info, mochi_config)
        if not is_valid or d >= thr:
            continue
        normal_world = gu.qd_normalize((x1 - x0).cross(x2 - x0), EPS)
        normal_geom = gu.qd_inv_transform_by_quat(normal_world, quat_g)
        _, mask, _ = compute_alignment_gate(
            grad,
            normal_geom,
            max_align,
            align_smooth,
        )
        if mask <= 0.0:
            continue
        has_normal, normal = compute_dissipation_normal(grad, normal_geom, EPS, mochi_config)
        if not has_normal:
            continue
        pos_start = (
            bary[0] * skinned_state.skin_verts_pos_stage_start[sverts[0], i_b]
            + bary[1] * skinned_state.skin_verts_pos_stage_start[sverts[1], i_b]
            + bary[2] * skinned_state.skin_verts_pos_stage_start[sverts[2], i_b]
        )
        pos_geom_start = gu.qd_inv_transform_by_trans_quat(
            pos_start, mochi_state.geoms_pos_stage_start[i_gb, i_b], mochi_state.geoms_quat_stage_start[i_gb, i_b]
        )
        has_anchor, old_offset = func_lookup_anchor(
            skinned_state.skin_anchor_geom,
            skinned_state.skin_anchor_point,
            i_ss,
            i_gb,
            i_b,
            pos_geom_start,
            max_anchors,
        )
        is_static_b = not mochi_info.links.is_dynamic[i_lb]
        presliding = qd.sqrt(
            skinned_info.skins_presliding_displacement[i_sk] * mochi_info.geoms.presliding_displacement[i_gb]
        )
        if is_static_b:
            presliding = skinned_info.skins_presliding_displacement[i_sk]
        d_start = d - grad.dot(pos_geom - pos_geom_start)
        new_point = pos_geom
        if has_anchor or qd.static(mochi_config.implicit_normal_force_for_dissipation) or d_start < thr:
            new_point = anchor_radial_return(pos_geom, pos_geom_start, old_offset, normal, presliding)
        slot = qd.atomic_add(skinned_state.skin_next_anchor_count[i_ss, i_b], 1)
        if slot < max_anchors:
            skinned_state.skin_next_anchor_geom[i_ss, slot, i_b] = i_gb
            skinned_state.skin_next_anchor_point[i_ss, slot, i_b] = new_point
        else:
            qd.atomic_or(errno[i_b], MochiErrorCode.OVERFLOW_MOCHI_FRICTION_ANCHORS)

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_ss, i_slot in qd.ndrange(n_samples, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_samples, 1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        is_diverged = mochi_state.status[i_b] == SOLVE_STATUS.DIVERGED
        if is_diverged:
            func_commit_sample_anchors(
                skinned_state.skin_anchor_geom,
                skinned_state.skin_anchor_point,
                skinned_state.skin_next_anchor_count,
                skinned_state.skin_next_anchor_geom,
                skinned_state.skin_next_anchor_point,
                i_ss,
                i_b,
                True,
                max_anchors,
            )
        else:
            i_sk = skinned_info.skin_samples_skin_idx[i_ss]
            is_asleep = False
            if qd.static(mochi_config.use_sleeping):
                is_asleep = island_state.nodes_is_asleep[skinned_info.skins_parent_entity[i_sk], i_b]
            if not is_asleep:
                func_commit_sample_anchors(
                    skinned_state.skin_anchor_geom,
                    skinned_state.skin_anchor_point,
                    skinned_state.skin_next_anchor_count,
                    skinned_state.skin_next_anchor_geom,
                    skinned_state.skin_next_anchor_point,
                    i_ss,
                    i_b,
                    False,
                    max_anchors,
                )


@qd.kernel
def kernel_skinned_update_friction_anchors(
    dyn_state: DynState,
    dyn_info: DynInfo,
    sdf_info: SDFInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    island_state: MochiIslandState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
    max_samples_per_skin: int,
    errno: qd.Tensor,
):
    func_skinned_update_friction_anchors(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        dyn_state,
        dyn_info,
        sdf_info,
        mochi_info,
        mochi_state,
        island_state,
        skinned_info,
        skinned_state,
        rigid_config,
        mochi_config,
        max_samples_per_skin,
        errno,
    )


@qd.kernel
def kernel_clear_skinned_anchors(
    envs_idx: qd.types.ndarray(),
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
):
    if qd.static(mochi_config.has_skinned and mochi_config.has_elasto_plastic_friction):
        n_samples = skinned_state.skin_anchor_geom.shape[0]
        max_anchors = qd.static(mochi_config.max_friction_anchors_per_sample)
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_ss, i_b_ in qd.ndrange(n_samples, envs_idx.shape[0]):
            i_b = envs_idx[i_b_]
            for slot in qd.static(range(max_anchors)):
                skinned_state.skin_anchor_geom[i_ss, slot, i_b] = -1


# =========================================== linear solver: PCG & dense ===========================================


@qd.func
def func_skinned_hit_counts_max(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
):
    skinned_state.n_skin_hits_max[None] = 0
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_slot in range(n_envs[None]) if qd.static(not per_env) else range(1):
        i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
        qd.atomic_max(skinned_state.n_skin_hits_max[None], skinned_state.n_skin_hits[i_b])


@qd.func
def _nested_hit(
    index,
    i_b,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    mochi_config: qd.template(),
):
    """Read a nested sample against a rigid link or a tetrahedron. Skip unrelated and padded hits."""
    sample = -1
    link = -1
    tet = -1
    lever = qd.Vector.zero(gs.qd_float, 3)
    weights = qd.Vector.zero(gs.qd_float, 4)
    D = qd.Matrix.zero(gs.qd_float, 3, 3)
    if index < soft_state.n_soft_hits[i_b]:
        sample = soft_state.hit_sample[index, i_b]
        link = soft_state.hit_link_b[index, i_b]
        lever = soft_state.hit_r_b[index, i_b]
        D = func_sym6_to_mat3(soft_state.hit_D[index, i_b])
    if qd.static(mochi_config.has_soft_colliders):
        h = index - soft_state.n_soft_hits_max[None]
        if 0 <= h and h < soft_state.n_sc_hits[i_b]:  # noqa: SIM102, PLR1716
            if soft_state.sc_hit_kind_a[h, i_b] == 1:
                sample = soft_state.sc_hit_sample_a[h, i_b]
                tet = soft_state.sc_hit_elem_b[h, i_b]
                weights = soft_state.sc_hit_bary_b[h, i_b]
                D = func_sym6_to_mat3(soft_state.sc_hit_D[h, i_b])
    if sample >= 0:  # noqa: SIM102
        if not skinned_info.soft_is_nested[soft_info.samples_entity_idx[sample]]:
            sample = -1
    return sample, link, lever, tet, weights, D


@qd.func
def func_skinned_pcg_diag(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
):
    """Add rigid/articulated DOF diagonal contributions to ``pcg_diag`` from nested posed elements, nested soft
    contacts, and articulated LBS / blended skin contacts.
    """
    EPS = mochi_info.EPS[None]

    if qd.static(mochi_config.has_nested_soft):
        # 1. Nested soft posed elements: sum_f sum_k w^2 diag(J_l^T Phi^T K_{ff} Phi J_l).
        n_posed_elems = skinned_info.n_nested_posed_elems[None]
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_nel, i_slot in (
            qd.ndrange(n_posed_elems, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_posed_elems, 1)
        ):
            i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
            if not mochi_state.pcg_is_active[i_b]:
                continue
            i_el = skinned_info.nested_posed_elems[i_nel]
            if qd.static(mochi_config.use_sleeping):  # noqa: SIM102
                if soft_state.entities_is_asleep[soft_info.elems_entity_idx[i_el], i_b]:
                    continue
            v = soft_info.elems_v[i_el]
            K_x = skinned_state.nested_elems_H_posed[i_nel, i_b]
            for f in qd.static(range(4)):
                i_v = v[f]
                p_f = soft_state.verts_pos[i_v, i_b]
                K_ff = qd.Matrix.zero(gs.qd_float, 3, 3)
                for r, c in qd.static(qd.ndrange(3, 3)):
                    K_ff[r, c] = K_x[3 * f + r, 3 * f + c]
                for kb in range(skinned_info.soft_vert_bone_start[i_v], skinned_info.soft_vert_bone_end[i_v]):
                    i_l = skinned_info.soft_bone_link[kb]
                    if mochi_info.links.is_dynamic[i_l]:
                        w = skinned_info.soft_bone_weight[kb]
                        r_l = func_bone_lever_arm(p_f, i_l, i_b, dyn_state, skinned_info, EPS)
                        _add_link_point_diag(
                            i_l, r_l, (w * w) * K_ff, i_b, mochi_state.pcg_diag, dyn_state, dyn_info, rigid_config
                        )

        # 2. Nested soft contact hits (both bones and collider link).
        n_hits = soft_state.n_soft_hits_max[None] + soft_state.n_sc_hits_max[None]
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_h, i_slot in qd.ndrange(n_hits, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_hits, 1):
            i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
            if not mochi_state.pcg_is_active[i_b]:
                continue
            i_s, i_lb, r_b, _tet, _weights, D = _nested_hit(i_h, i_b, soft_info, soft_state, skinned_info, mochi_config)
            if i_s < 0:
                continue
            sample_verts = soft_info.samples_verts[i_s]
            bary = soft_info.samples_bary[i_s]

            for a in qd.static(range(sample_verts.n)):
                i_v = sample_verts[a]
                p_v = soft_state.verts_pos[i_v, i_b]
                for kb in range(skinned_info.soft_vert_bone_start[i_v], skinned_info.soft_vert_bone_end[i_v]):
                    i_l = skinned_info.soft_bone_link[kb]
                    if mochi_info.links.is_dynamic[i_l]:
                        c_b = bary[a] * skinned_info.soft_bone_weight[kb]
                        r_l = func_bone_lever_arm(p_v, i_l, i_b, dyn_state, skinned_info, EPS)
                        _add_link_point_diag(
                            i_l, r_l, (c_b * c_b) * D, i_b, mochi_state.pcg_diag, dyn_state, dyn_info, rigid_config
                        )

            if i_lb >= 0:
                _add_link_point_diag(i_lb, r_b, D, i_b, mochi_state.pcg_diag, dyn_state, dyn_info, rigid_config)

    if qd.static(mochi_config.has_skinned):
        func_skinned_hit_counts_max(i_b_env, per_env, envs, n_envs, skinned_state, rigid_config)
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_h, i_slot in (
            qd.ndrange(skinned_state.n_skin_hits_max[None], n_envs[None])
            if qd.static(not per_env)
            else qd.ndrange(skinned_state.n_skin_hits_max[None], 1)
        ):
            i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
            if not mochi_state.pcg_is_active[i_b] or i_h >= skinned_state.n_skin_hits[i_b]:
                continue
            i_ss = skinned_state.skin_hit_sample[i_h, i_b]
            sverts = skinned_info.skin_samples_verts[i_ss]
            bary = skinned_info.skin_samples_bary[i_ss]
            D = func_sym6_to_mat3(skinned_state.skin_hit_D[i_h, i_b])
            for a in qd.static(range(3)):
                i_sv = sverts[a]
                p_sv = func_skin_vertex_unposed(i_sv, i_b, soft_info, soft_state.verts_pos, skinned_info, mochi_config)
                for kb in range(skinned_info.skin_verts_bone_start[i_sv], skinned_info.skin_verts_bone_end[i_sv]):
                    i_l = skinned_info.skin_bone_link[kb]
                    if mochi_info.links.is_dynamic[i_l]:
                        c_b = bary[a] * skinned_info.skin_bone_weight[kb]
                        r_l = func_bone_lever_arm(p_sv, i_l, i_b, dyn_state, skinned_info, EPS)
                        _add_link_point_diag(
                            i_l, r_l, (c_b * c_b) * D, i_b, mochi_state.pcg_diag, dyn_state, dyn_info, rigid_config
                        )
            i_lb = skinned_state.skin_hit_link_b[i_h, i_b]
            if i_lb >= 0:
                _add_link_point_diag(
                    i_lb,
                    skinned_state.skin_hit_r_b[i_h, i_b],
                    D,
                    i_b,
                    mochi_state.pcg_diag,
                    dyn_state,
                    dyn_info,
                    rigid_config,
                )


@qd.func
def func_skinned_matvec(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    src: qd.Tensor,
    dst: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
):
    """Matrix-free Hessian-vector product ``dst += H_skinned src`` for nested posed elements, nested soft contact hits,
    and articulated LBS / blended outer skin contact hits.
    """
    EPS = mochi_info.EPS[None]

    if qd.static(mochi_config.has_nested_soft):
        # 1. Nested soft posed elements (soft-soft already applied via CSR; apply cross and art-art blocks).
        n_posed_elems = skinned_info.n_nested_posed_elems[None]
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_nel, i_slot in (
            qd.ndrange(n_posed_elems, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_posed_elems, 1)
        ):
            i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
            if not mochi_state.pcg_is_active[i_b]:
                continue
            i_el = skinned_info.nested_posed_elems[i_nel]
            if qd.static(mochi_config.use_sleeping):  # noqa: SIM102
                if soft_state.entities_is_asleep[soft_info.elems_entity_idx[i_el], i_b]:
                    continue
            v = soft_info.elems_v[i_el]
            K_x = skinned_state.nested_elems_H_posed[i_nel, i_b]

            dx_q = qd.Matrix.zero(gs.qd_float, 4, 3)
            dx_tot = qd.Matrix.zero(gs.qd_float, 4, 3)
            for f in qd.static(range(4)):
                i_v = v[f]
                p_f = soft_state.verts_pos[i_v, i_b]
                dq_f = qd.Vector.zero(gs.qd_float, 3)
                for kb in range(skinned_info.soft_vert_bone_start[i_v], skinned_info.soft_vert_bone_end[i_v]):
                    i_l = skinned_info.soft_bone_link[kb]
                    if mochi_info.links.is_dynamic[i_l]:
                        w = skinned_info.soft_bone_weight[kb]
                        r_l = func_bone_lever_arm(p_f, i_l, i_b, dyn_state, skinned_info, EPS)
                        dq_f += w * func_link_point_displacement(i_l, i_b, r_l, src, dyn_state, dyn_info, rigid_config)
                du_f = qd.Vector.zero(gs.qd_float, 3)
                if not soft_state.verts_is_fixed[i_v, i_b]:
                    du_f = skinned_state.soft_verts_skin_J[i_v, i_b] @ _read_soft_vec(src, i_v, i_b, soft_info)
                for k in qd.static(range(3)):
                    dx_q[f, k] = dq_f[k]
                    dx_tot[f, k] = dq_f[k] + du_f[k]

            for f in qd.static(range(4)):
                i_v = v[f]
                q_from_q = qd.Vector.zero(gs.qd_float, 3)
                q_from_tot = qd.Vector.zero(gs.qd_float, 3)
                for g in qd.static(range(4)):
                    for r, c in qd.static(qd.ndrange(3, 3)):
                        k_rc = K_x[3 * f + r, 3 * g + c]
                        q_from_q[r] += k_rc * dx_q[g, c]
                        q_from_tot[r] += k_rc * dx_tot[g, c]
                if not soft_state.verts_is_fixed[i_v, i_b]:
                    J_f = skinned_state.soft_verts_skin_J[i_v, i_b]
                    _add_soft_vec(dst, i_v, i_b, J_f.transpose() @ q_from_q, soft_info)
                p_f = soft_state.verts_pos[i_v, i_b]
                for kb in range(skinned_info.soft_vert_bone_start[i_v], skinned_info.soft_vert_bone_end[i_v]):
                    i_l = skinned_info.soft_bone_link[kb]
                    if mochi_info.links.is_dynamic[i_l]:
                        w = skinned_info.soft_bone_weight[kb]
                        r_l = func_bone_lever_arm(p_f, i_l, i_b, dyn_state, skinned_info, EPS)
                        func_link_point_force_add(i_l, i_b, r_l, w * q_from_tot, dst, dyn_state, dyn_info, rigid_config)

        # 2. Nested soft contact hits (full symmetric (dp_s - dp_b)^T D (dp_s - dp_b)).
        n_hits = soft_state.n_soft_hits_max[None] + soft_state.n_sc_hits_max[None]
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_h, i_slot in qd.ndrange(n_hits, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_hits, 1):
            i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
            if not mochi_state.pcg_is_active[i_b]:
                continue
            i_s, i_lb, r_b, tet, weights, D = _nested_hit(i_h, i_b, soft_info, soft_state, skinned_info, mochi_config)
            if i_s < 0:
                continue
            sample_verts = soft_info.samples_verts[i_s]
            bary = soft_info.samples_bary[i_s]

            dp = qd.Vector.zero(gs.qd_float, 3)
            for a in qd.static(range(sample_verts.n)):
                i_v = sample_verts[a]
                if not soft_state.verts_is_fixed[i_v, i_b]:
                    dp += bary[a] * (
                        skinned_state.soft_verts_skin_J[i_v, i_b] @ _read_soft_vec(src, i_v, i_b, soft_info)
                    )
                p_v = soft_state.verts_pos[i_v, i_b]
                for kb in range(skinned_info.soft_vert_bone_start[i_v], skinned_info.soft_vert_bone_end[i_v]):
                    i_l = skinned_info.soft_bone_link[kb]
                    if mochi_info.links.is_dynamic[i_l]:
                        c_b = bary[a] * skinned_info.soft_bone_weight[kb]
                        r_l = func_bone_lever_arm(p_v, i_l, i_b, dyn_state, skinned_info, EPS)
                        dp += c_b * func_link_point_displacement(i_l, i_b, r_l, src, dyn_state, dyn_info, rigid_config)
            if i_lb >= 0:
                dp -= func_link_point_displacement(i_lb, i_b, r_b, src, dyn_state, dyn_info, rigid_config)

            if qd.static(mochi_config.has_soft_colliders):  # noqa: SIM102
                if tet >= 0:
                    verts = soft_info.elems_v[tet]
                    for j in qd.static(range(4)):
                        if not soft_state.verts_is_fixed[verts[j], i_b]:
                            dp -= weights[j] * _read_soft_vec(src, verts[j], i_b, soft_info)

            g = D @ dp
            for a in qd.static(range(sample_verts.n)):
                i_v = sample_verts[a]
                if not soft_state.verts_is_fixed[i_v, i_b]:
                    _add_soft_vec(
                        dst, i_v, i_b, bary[a] * (skinned_state.soft_verts_skin_J[i_v, i_b].transpose() @ g), soft_info
                    )
                p_v = soft_state.verts_pos[i_v, i_b]
                for kb in range(skinned_info.soft_vert_bone_start[i_v], skinned_info.soft_vert_bone_end[i_v]):
                    i_l = skinned_info.soft_bone_link[kb]
                    if mochi_info.links.is_dynamic[i_l]:
                        c_b = bary[a] * skinned_info.soft_bone_weight[kb]
                        r_l = func_bone_lever_arm(p_v, i_l, i_b, dyn_state, skinned_info, EPS)
                        func_link_point_force_add(i_l, i_b, r_l, c_b * g, dst, dyn_state, dyn_info, rigid_config)
            if i_lb >= 0:
                func_link_point_force_add(i_lb, i_b, r_b, -g, dst, dyn_state, dyn_info, rigid_config)
            if qd.static(mochi_config.has_soft_colliders):  # noqa: SIM102
                if tet >= 0:
                    for j in qd.static(range(4)):
                        v = soft_info.elems_v[tet][j]
                        if not soft_state.verts_is_fixed[v, i_b]:
                            _add_soft_vec(dst, v, i_b, -weights[j] * g, soft_info)

    if qd.static(mochi_config.has_skinned):
        # 3. Articulated LBS / blended outer skin contact hits.
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_h, i_slot in (
            qd.ndrange(skinned_state.n_skin_hits_max[None], n_envs[None])
            if qd.static(not per_env)
            else qd.ndrange(skinned_state.n_skin_hits_max[None], 1)
        ):
            i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
            if not mochi_state.pcg_is_active[i_b] or i_h >= skinned_state.n_skin_hits[i_b]:
                continue
            i_ss = skinned_state.skin_hit_sample[i_h, i_b]
            sverts = skinned_info.skin_samples_verts[i_ss]
            bary = skinned_info.skin_samples_bary[i_ss]
            D = func_sym6_to_mat3(skinned_state.skin_hit_D[i_h, i_b])
            i_lb = skinned_state.skin_hit_link_b[i_h, i_b]
            r_b = skinned_state.skin_hit_r_b[i_h, i_b]

            dp = qd.Vector.zero(gs.qd_float, 3)
            for a in qd.static(range(3)):
                i_sv = sverts[a]
                if qd.static(mochi_config.has_blended_skin):
                    i_soft_v = skinned_info.skin_verts_blend_soft_vert[i_sv]
                    if i_soft_v >= 0 and not soft_state.verts_is_fixed[i_soft_v, i_b]:
                        c_a = bary[a] * skinned_info.skin_verts_blend_weight[i_sv]
                        dp += c_a * (
                            skinned_state.skin_verts_skin_J[i_sv, i_b] @ _read_soft_vec(src, i_soft_v, i_b, soft_info)
                        )
                p_sv = func_skin_vertex_unposed(i_sv, i_b, soft_info, soft_state.verts_pos, skinned_info, mochi_config)
                for kb in range(skinned_info.skin_verts_bone_start[i_sv], skinned_info.skin_verts_bone_end[i_sv]):
                    i_l = skinned_info.skin_bone_link[kb]
                    if mochi_info.links.is_dynamic[i_l]:
                        c_b = bary[a] * skinned_info.skin_bone_weight[kb]
                        r_l = func_bone_lever_arm(p_sv, i_l, i_b, dyn_state, skinned_info, EPS)
                        dp += c_b * func_link_point_displacement(i_l, i_b, r_l, src, dyn_state, dyn_info, rigid_config)
            if i_lb >= 0:
                dp -= func_link_point_displacement(i_lb, i_b, r_b, src, dyn_state, dyn_info, rigid_config)

            g = D @ dp
            for a in qd.static(range(3)):
                i_sv = sverts[a]
                if qd.static(mochi_config.has_blended_skin):
                    i_soft_v = skinned_info.skin_verts_blend_soft_vert[i_sv]
                    if i_soft_v >= 0 and not soft_state.verts_is_fixed[i_soft_v, i_b]:
                        c_a = bary[a] * skinned_info.skin_verts_blend_weight[i_sv]
                        _add_soft_vec(
                            dst,
                            i_soft_v,
                            i_b,
                            c_a * (skinned_state.skin_verts_skin_J[i_sv, i_b].transpose() @ g),
                            soft_info,
                        )
                p_sv = func_skin_vertex_unposed(i_sv, i_b, soft_info, soft_state.verts_pos, skinned_info, mochi_config)
                for kb in range(skinned_info.skin_verts_bone_start[i_sv], skinned_info.skin_verts_bone_end[i_sv]):
                    i_l = skinned_info.skin_bone_link[kb]
                    if mochi_info.links.is_dynamic[i_l]:
                        c_b = bary[a] * skinned_info.skin_bone_weight[kb]
                        r_l = func_bone_lever_arm(p_sv, i_l, i_b, dyn_state, skinned_info, EPS)
                        func_link_point_force_add(i_l, i_b, r_l, c_b * g, dst, dyn_state, dyn_info, rigid_config)
            if i_lb >= 0:
                func_link_point_force_add(i_lb, i_b, r_b, -g, dst, dyn_state, dyn_info, rigid_config)


@qd.func
def func_skinned_condense_dense(
    i_b_env,
    per_env: qd.template(),
    envs: qd.Tensor,
    n_envs: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    island_state: MochiIslandState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
):
    """Add exact coupled blocks into ``H_dense`` for nested posed elements, nested soft contact hits, and articulated
    LBS / blended outer skin contact hits, then re-enforce fixed-vertex Dirichlet rows/columns.
    """
    EPS = mochi_info.EPS[None]

    if qd.static(mochi_config.has_nested_soft):
        # 1. Nested soft posed elements: art-art and cross blocks (soft-soft is already in CSR).
        n_posed_elems = skinned_info.n_nested_posed_elems[None]
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_nel, i_slot in (
            qd.ndrange(n_posed_elems, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_posed_elems, 1)
        ):
            i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
            if not (mochi_state.is_active[i_b] and island_state.uses_dense[i_b]):
                continue
            i_el = skinned_info.nested_posed_elems[i_nel]
            if qd.static(mochi_config.use_sleeping):  # noqa: SIM102
                if soft_state.entities_is_asleep[soft_info.elems_entity_idx[i_el], i_b]:
                    continue
            v = soft_info.elems_v[i_el]
            K_x = skinned_state.nested_elems_H_posed[i_nel, i_b]

            for f in qd.static(range(4)):
                i_vf = v[f]
                p_f = soft_state.verts_pos[i_vf, i_b]
                for kb_f in range(skinned_info.soft_vert_bone_start[i_vf], skinned_info.soft_vert_bone_end[i_vf]):
                    i_la = skinned_info.soft_bone_link[kb_f]
                    if not mochi_info.links.is_dynamic[i_la]:
                        continue
                    w_a = skinned_info.soft_bone_weight[kb_f]
                    r_a = func_bone_lever_arm(p_f, i_la, i_b, dyn_state, skinned_info, EPS)

                    # Art-art: (f, kb_f) vs (g, kb_g).
                    for g in qd.static(range(4)):
                        i_vg = v[g]
                        p_g = soft_state.verts_pos[i_vg, i_b]
                        K_fg = qd.Matrix.zero(gs.qd_float, 3, 3)
                        for r, c in qd.static(qd.ndrange(3, 3)):
                            K_fg[r, c] = K_x[3 * f + r, 3 * g + c]
                        for kb_g in range(
                            skinned_info.soft_vert_bone_start[i_vg], skinned_info.soft_vert_bone_end[i_vg]
                        ):
                            i_lb = skinned_info.soft_bone_link[kb_g]
                            if not mochi_info.links.is_dynamic[i_lb]:
                                continue
                            w_b = skinned_info.soft_bone_weight[kb_g]
                            r_b = func_bone_lever_arm(p_g, i_lb, i_b, dyn_state, skinned_info, EPS)
                            _add_link_point_pair_block(
                                i_la,
                                r_a,
                                i_lb,
                                r_b,
                                (w_a * w_b) * K_fg,
                                i_b,
                                mochi_state.H_dense,
                                dyn_state,
                                dyn_info,
                                rigid_config,
                            )

                    # Soft-art cross: soft vertex g vs art DOF j_d of bone (f, kb_f).
                    i_anc = i_la
                    while i_anc != -1:
                        I_anc = [i_anc, i_b] if qd.static(rigid_config.batch_links_info) else i_anc
                        for j_d in range(dyn_info.links.dof_start[I_anc], dyn_info.links.dof_end[I_anc]):
                            vel, ang = func_link_dof_jacobian(i_la, j_d, i_b, dyn_state)
                            v_f = w_a * (vel + ang.cross(r_a))
                            for g in qd.static(range(4)):
                                i_vg = v[g]
                                if not soft_state.verts_is_fixed[i_vg, i_b]:
                                    K_gf = qd.Matrix.zero(gs.qd_float, 3, 3)
                                    for r, c in qd.static(qd.ndrange(3, 3)):
                                        K_gf[r, c] = K_x[3 * g + r, 3 * f + c]
                                    col_g = skinned_state.soft_verts_skin_J[i_vg, i_b].transpose() @ (K_gf @ v_f)
                                    g_d = _soft_dof(i_vg, 0, soft_info)
                                    for r in qd.static(range(3)):
                                        qd.atomic_add(mochi_state.H_dense[i_b, g_d + r, j_d], col_g[r])
                                        qd.atomic_add(mochi_state.H_dense[i_b, j_d, g_d + r], col_g[r])
                        i_anc = dyn_info.links.parent_idx[I_anc]

        # 2. Nested soft contact hits.
        n_hits = soft_state.n_soft_hits_max[None] + soft_state.n_sc_hits_max[None]
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_h, i_slot in qd.ndrange(n_hits, n_envs[None]) if qd.static(not per_env) else qd.ndrange(n_hits, 1):
            i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
            if not (mochi_state.is_active[i_b] and island_state.uses_dense[i_b]):
                continue
            i_s, i_lb, r_b, tet, weights, D = _nested_hit(i_h, i_b, soft_info, soft_state, skinned_info, mochi_config)
            if i_s < 0:
                continue
            sample_verts = soft_info.samples_verts[i_s]
            bary = soft_info.samples_bary[i_s]

            # Soft-soft: bary_a bary_b J_a^T D J_b.
            for a in qd.static(range(sample_verts.n)):
                i_va = sample_verts[a]
                if not soft_state.verts_is_fixed[i_va, i_b]:
                    J_a = skinned_state.soft_verts_skin_J[i_va, i_b]
                    a_d = _soft_dof(i_va, 0, soft_info)
                    for b in qd.static(range(sample_verts.n)):
                        i_vb = sample_verts[b]
                        if not soft_state.verts_is_fixed[i_vb, i_b]:
                            J_b = skinned_state.soft_verts_skin_J[i_vb, i_b]
                            b_d = _soft_dof(i_vb, 0, soft_info)
                            blk = (bary[a] * bary[b]) * (J_a.transpose() @ D @ J_b)
                            for r, c in qd.static(qd.ndrange(3, 3)):
                                qd.atomic_add(mochi_state.H_dense[i_b, a_d + r, b_d + c], blk[r, c])
                    if qd.static(mochi_config.has_soft_colliders):  # noqa: SIM102
                        if tet >= 0:
                            for j in qd.static(range(4)):
                                v = soft_info.elems_v[tet][j]
                                if not soft_state.verts_is_fixed[v, i_b]:
                                    d = _soft_dof(v, 0, soft_info)
                                    cross = (-bary[a] * weights[j]) * (J_a.transpose() @ D)
                                    for r, c in qd.static(qd.ndrange(3, 3)):
                                        qd.atomic_add(mochi_state.H_dense[i_b, a_d + r, d + c], cross[r, c])
                                        qd.atomic_add(mochi_state.H_dense[i_b, d + c, a_d + r], cross[r, c])

            # Bone-bone, bone-collider, bone-soft.
            for a in qd.static(range(sample_verts.n)):
                i_va = sample_verts[a]
                p_va = soft_state.verts_pos[i_va, i_b]
                for kb_a in range(skinned_info.soft_vert_bone_start[i_va], skinned_info.soft_vert_bone_end[i_va]):
                    i_la = skinned_info.soft_bone_link[kb_a]
                    if not mochi_info.links.is_dynamic[i_la]:
                        continue
                    s_a = bary[a] * skinned_info.soft_bone_weight[kb_a]
                    r_a = func_bone_lever_arm(p_va, i_la, i_b, dyn_state, skinned_info, EPS)

                    for b in qd.static(range(sample_verts.n)):
                        i_vb = sample_verts[b]
                        p_vb = soft_state.verts_pos[i_vb, i_b]
                        for kb_b in range(
                            skinned_info.soft_vert_bone_start[i_vb], skinned_info.soft_vert_bone_end[i_vb]
                        ):
                            i_lc = skinned_info.soft_bone_link[kb_b]
                            if not mochi_info.links.is_dynamic[i_lc]:
                                continue
                            s_b = bary[b] * skinned_info.soft_bone_weight[kb_b]
                            r_c = func_bone_lever_arm(p_vb, i_lc, i_b, dyn_state, skinned_info, EPS)
                            _add_link_point_pair_block(
                                i_la,
                                r_a,
                                i_lc,
                                r_c,
                                (s_a * s_b) * D,
                                i_b,
                                mochi_state.H_dense,
                                dyn_state,
                                dyn_info,
                                rigid_config,
                            )
                    if i_lb >= 0:
                        _add_link_point_pair_block(
                            i_la,
                            r_a,
                            i_lb,
                            r_b,
                            (-s_a) * D,
                            i_b,
                            mochi_state.H_dense,
                            dyn_state,
                            dyn_info,
                            rigid_config,
                        )
                        _add_link_point_pair_block(
                            i_lb,
                            r_b,
                            i_la,
                            r_a,
                            (-s_a) * D,
                            i_b,
                            mochi_state.H_dense,
                            dyn_state,
                            dyn_info,
                            rigid_config,
                        )

                    # Bone-soft cross.
                    i_anc = i_la
                    while i_anc != -1:
                        I_anc = [i_anc, i_b] if qd.static(rigid_config.batch_links_info) else i_anc
                        for k_d in range(dyn_info.links.dof_start[I_anc], dyn_info.links.dof_end[I_anc]):
                            vel, ang = func_link_dof_jacobian(i_la, k_d, i_b, dyn_state)
                            Dv = s_a * (D @ (vel + ang.cross(r_a)))
                            for b in qd.static(range(sample_verts.n)):
                                i_vb = sample_verts[b]
                                if not soft_state.verts_is_fixed[i_vb, i_b]:
                                    col_b = bary[b] * (skinned_state.soft_verts_skin_J[i_vb, i_b].transpose() @ Dv)
                                    b_d = _soft_dof(i_vb, 0, soft_info)
                                    for r in qd.static(range(3)):
                                        qd.atomic_add(mochi_state.H_dense[i_b, b_d + r, k_d], col_b[r])
                                        qd.atomic_add(mochi_state.H_dense[i_b, k_d, b_d + r], col_b[r])
                            if qd.static(mochi_config.has_soft_colliders):  # noqa: SIM102
                                if tet >= 0:
                                    for j in qd.static(range(4)):
                                        v = soft_info.elems_v[tet][j]
                                        if not soft_state.verts_is_fixed[v, i_b]:
                                            d = _soft_dof(v, 0, soft_info)
                                            for r in qd.static(range(3)):
                                                qd.atomic_add(mochi_state.H_dense[i_b, d + r, k_d], -weights[j] * Dv[r])
                                                qd.atomic_add(mochi_state.H_dense[i_b, k_d, d + r], -weights[j] * Dv[r])
                        i_anc = dyn_info.links.parent_idx[I_anc]

            # Collider-collider and collider-soft.
            if i_lb >= 0:
                _add_link_point_pair_block(
                    i_lb, r_b, i_lb, r_b, D, i_b, mochi_state.H_dense, dyn_state, dyn_info, rigid_config
                )
                i_anc = i_lb
                while i_anc != -1:
                    I_anc = [i_anc, i_b] if qd.static(rigid_config.batch_links_info) else i_anc
                    for k_d in range(dyn_info.links.dof_start[I_anc], dyn_info.links.dof_end[I_anc]):
                        vel, ang = func_link_dof_jacobian(i_lb, k_d, i_b, dyn_state)
                        Dv = -(D @ (vel + ang.cross(r_b)))
                        for b in qd.static(range(sample_verts.n)):
                            i_vb = sample_verts[b]
                            if not soft_state.verts_is_fixed[i_vb, i_b]:
                                col_b = bary[b] * (skinned_state.soft_verts_skin_J[i_vb, i_b].transpose() @ Dv)
                                b_d = _soft_dof(i_vb, 0, soft_info)
                                for r in qd.static(range(3)):
                                    qd.atomic_add(mochi_state.H_dense[i_b, b_d + r, k_d], col_b[r])
                                    qd.atomic_add(mochi_state.H_dense[i_b, k_d, b_d + r], col_b[r])
                    i_anc = dyn_info.links.parent_idx[I_anc]

    if qd.static(mochi_config.has_skinned):
        func_skinned_hit_counts_max(i_b_env, per_env, envs, n_envs, skinned_state, rigid_config)
        qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
        for i_h, i_slot in (
            qd.ndrange(skinned_state.n_skin_hits_max[None], n_envs[None])
            if qd.static(not per_env)
            else qd.ndrange(skinned_state.n_skin_hits_max[None], 1)
        ):
            i_b = envs[i_slot] if qd.static(not per_env) else i_b_env
            if (
                not (mochi_state.is_active[i_b] and island_state.uses_dense[i_b])
                or i_h >= skinned_state.n_skin_hits[i_b]
            ):
                continue
            i_ss = skinned_state.skin_hit_sample[i_h, i_b]
            sverts = skinned_info.skin_samples_verts[i_ss]
            bary = skinned_info.skin_samples_bary[i_ss]
            D = func_sym6_to_mat3(skinned_state.skin_hit_D[i_h, i_b])
            i_lb = skinned_state.skin_hit_link_b[i_h, i_b]
            r_b = skinned_state.skin_hit_r_b[i_h, i_b]

            if qd.static(mochi_config.has_blended_skin):
                for a in qd.static(range(3)):
                    i_sva = sverts[a]
                    i_soft_a = skinned_info.skin_verts_blend_soft_vert[i_sva]
                    if i_soft_a >= 0 and not soft_state.verts_is_fixed[i_soft_a, i_b]:
                        c_a = bary[a] * skinned_info.skin_verts_blend_weight[i_sva]
                        J_a = skinned_state.skin_verts_skin_J[i_sva, i_b]
                        a_d = _soft_dof(i_soft_a, 0, soft_info)
                        for b in qd.static(range(3)):
                            i_svb = sverts[b]
                            i_soft_b = skinned_info.skin_verts_blend_soft_vert[i_svb]
                            if i_soft_b >= 0 and not soft_state.verts_is_fixed[i_soft_b, i_b]:
                                c_b = bary[b] * skinned_info.skin_verts_blend_weight[i_svb]
                                J_b = skinned_state.skin_verts_skin_J[i_svb, i_b]
                                b_d = _soft_dof(i_soft_b, 0, soft_info)
                                blk = (c_a * c_b) * (J_a.transpose() @ D @ J_b)
                                for r, c in qd.static(qd.ndrange(3, 3)):
                                    qd.atomic_add(mochi_state.H_dense[i_b, a_d + r, b_d + c], blk[r, c])

            for a in qd.static(range(3)):
                i_sva = sverts[a]
                p_sva = func_skin_vertex_unposed(
                    i_sva, i_b, soft_info, soft_state.verts_pos, skinned_info, mochi_config
                )
                for kb_a in range(skinned_info.skin_verts_bone_start[i_sva], skinned_info.skin_verts_bone_end[i_sva]):
                    i_la = skinned_info.skin_bone_link[kb_a]
                    if not mochi_info.links.is_dynamic[i_la]:
                        continue
                    s_a = bary[a] * skinned_info.skin_bone_weight[kb_a]
                    r_a = func_bone_lever_arm(p_sva, i_la, i_b, dyn_state, skinned_info, EPS)

                    for b in qd.static(range(3)):
                        i_svb = sverts[b]
                        p_svb = func_skin_vertex_unposed(
                            i_svb, i_b, soft_info, soft_state.verts_pos, skinned_info, mochi_config
                        )
                        for kb_b in range(
                            skinned_info.skin_verts_bone_start[i_svb], skinned_info.skin_verts_bone_end[i_svb]
                        ):
                            i_lc = skinned_info.skin_bone_link[kb_b]
                            if not mochi_info.links.is_dynamic[i_lc]:
                                continue
                            s_b = bary[b] * skinned_info.skin_bone_weight[kb_b]
                            r_c = func_bone_lever_arm(p_svb, i_lc, i_b, dyn_state, skinned_info, EPS)
                            _add_link_point_pair_block(
                                i_la,
                                r_a,
                                i_lc,
                                r_c,
                                (s_a * s_b) * D,
                                i_b,
                                mochi_state.H_dense,
                                dyn_state,
                                dyn_info,
                                rigid_config,
                            )
                    if i_lb >= 0:
                        _add_link_point_pair_block(
                            i_la,
                            r_a,
                            i_lb,
                            r_b,
                            (-s_a) * D,
                            i_b,
                            mochi_state.H_dense,
                            dyn_state,
                            dyn_info,
                            rigid_config,
                        )
                        _add_link_point_pair_block(
                            i_lb,
                            r_b,
                            i_la,
                            r_a,
                            (-s_a) * D,
                            i_b,
                            mochi_state.H_dense,
                            dyn_state,
                            dyn_info,
                            rigid_config,
                        )

                    if qd.static(mochi_config.has_blended_skin):
                        i_anc = i_la
                        while i_anc != -1:
                            I_anc = [i_anc, i_b] if qd.static(rigid_config.batch_links_info) else i_anc
                            for k_d in range(dyn_info.links.dof_start[I_anc], dyn_info.links.dof_end[I_anc]):
                                vel, ang = func_link_dof_jacobian(i_la, k_d, i_b, dyn_state)
                                Dv = s_a * (D @ (vel + ang.cross(r_a)))
                                for b in qd.static(range(3)):
                                    i_svb = sverts[b]
                                    i_soft_b = skinned_info.skin_verts_blend_soft_vert[i_svb]
                                    if i_soft_b >= 0 and not soft_state.verts_is_fixed[i_soft_b, i_b]:
                                        c_b = bary[b] * skinned_info.skin_verts_blend_weight[i_svb]
                                        col_b = c_b * (skinned_state.skin_verts_skin_J[i_svb, i_b].transpose() @ Dv)
                                        b_d = _soft_dof(i_soft_b, 0, soft_info)
                                        for r in qd.static(range(3)):
                                            qd.atomic_add(mochi_state.H_dense[i_b, b_d + r, k_d], col_b[r])
                                            qd.atomic_add(mochi_state.H_dense[i_b, k_d, b_d + r], col_b[r])
                            i_anc = dyn_info.links.parent_idx[I_anc]

            if i_lb >= 0:
                _add_link_point_pair_block(
                    i_lb, r_b, i_lb, r_b, D, i_b, mochi_state.H_dense, dyn_state, dyn_info, rigid_config
                )
                if qd.static(mochi_config.has_blended_skin):
                    i_anc = i_lb
                    while i_anc != -1:
                        I_anc = [i_anc, i_b] if qd.static(rigid_config.batch_links_info) else i_anc
                        for k_d in range(dyn_info.links.dof_start[I_anc], dyn_info.links.dof_end[I_anc]):
                            vel, ang = func_link_dof_jacobian(i_lb, k_d, i_b, dyn_state)
                            Dv = -(D @ (vel + ang.cross(r_b)))
                            for b in qd.static(range(3)):
                                i_svb = sverts[b]
                                i_soft_b = skinned_info.skin_verts_blend_soft_vert[i_svb]
                                if i_soft_b >= 0 and not soft_state.verts_is_fixed[i_soft_b, i_b]:
                                    c_b = bary[b] * skinned_info.skin_verts_blend_weight[i_svb]
                                    col_b = c_b * (skinned_state.skin_verts_skin_J[i_svb, i_b].transpose() @ Dv)
                                    b_d = _soft_dof(i_soft_b, 0, soft_info)
                                    for r in qd.static(range(3)):
                                        qd.atomic_add(mochi_state.H_dense[i_b, b_d + r, k_d], col_b[r])
                                        qd.atomic_add(mochi_state.H_dense[i_b, k_d, b_d + r], col_b[r])
                        i_anc = dyn_info.links.parent_idx[I_anc]


@qd.kernel
def kernel_skinned_condense_dense(
    dyn_state: DynState,
    dyn_info: DynInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    island_state: MochiIslandState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
):
    func_skinned_condense_dense(
        0,
        False,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        dyn_state,
        dyn_info,
        mochi_info,
        mochi_state,
        soft_info,
        soft_state,
        island_state,
        skinned_info,
        skinned_state,
        rigid_config,
        mochi_config,
    )


# =========================================== rendering & readback ===========================================


@qd.kernel
def kernel_skinned_get_state_render(
    vverts_render: qd.Tensor,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
):
    n_verts = vverts_render.shape[0]
    _B = vverts_render.shape[1]
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_sv, i_b in qd.ndrange(n_verts, _B):
        pos = skinned_state.skin_verts_pos[i_sv, i_b]
        for k in qd.static(range(3)):
            vverts_render[i_sv, i_b][k] = qd.cast(pos[k], qd.f32)


@qd.kernel
def kernel_skinned_get_verts_pos(
    envs_idx: qd.types.ndarray(),
    v_start: qd.i32,
    out: qd.types.ndarray(),
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
):
    n_verts = out.shape[1]
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_v_, i_b_ in qd.ndrange(n_verts, envs_idx.shape[0]):
        pos = skinned_state.skin_verts_pos[v_start + i_v_, envs_idx[i_b_]]
        for k in qd.static(range(3)):
            out[i_b_, i_v_, k] = pos[k]


@qd.kernel
def kernel_skinned_set_links_pair_enabled(
    skins_links_pair_enabled: qd.types.ndarray(),
    skinned_info: MochiSkinnedInfo,
    rigid_config: qd.template(),
):
    n_skins = skins_links_pair_enabled.shape[0]
    n_links = skins_links_pair_enabled.shape[1]
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_sk, i_l in qd.ndrange(n_skins, n_links):
        skinned_info.skins_links_pair_enabled[i_sk, i_l] = skins_links_pair_enabled[i_sk, i_l]


# =========================================== Python-side validation & CSR helpers ===========================================


def _resolve_entity_link_global_idx(parent_entity, link_ref) -> int:
    """Resolve a link reference (RigidLink, link name str, or entity-local int) to a global solver link index."""
    if isinstance(link_ref, RigidLink):
        if link_ref.entity is not parent_entity:
            gs.raise_exception(
                f"Link '{link_ref.name}' belongs to entity '{link_ref.entity.name}', not '{parent_entity.name}'."
            )
        return int(link_ref.idx)
    if isinstance(link_ref, str):
        names = [link.name for link in parent_entity.links]
        if link_ref not in names:
            gs.raise_exception(
                f"Entity '{parent_entity.name}' has no link named '{link_ref}'; available links are {names}."
            )
        return int(parent_entity.get_link(link_ref).idx)
    if isinstance(link_ref, (int, np.integer)) and not isinstance(link_ref, bool):
        idx_local = int(link_ref)
        if not 0 <= idx_local < parent_entity.n_links:
            gs.raise_exception(
                f"Entity-local link index {idx_local} is out of range [0, {parent_entity.n_links}) for "
                f"entity '{parent_entity.name}'."
            )
        return int(parent_entity.links[idx_local].idx)
    gs.raise_exception(
        f"Expected a RigidLink, link name (str), or entity-local link index (int), got {type(link_ref).__name__}."
    )


def parse_skinning_weights(n_verts: int, parent_entity, *, link=None, bone_links=None, bone_weights=None):
    """Validate and pack per-vertex LBS bone links and weights into CSR-style arrays.

    Zero weights are dropped, duplicate bone indices within a vertex are summed, and bones are stored in ascending
    global link index order (matching upstream ``DSkinningTransform``). Returns
    ``(bone_start, bone_end, bone_link_global, bone_weight)``.
    """
    if link is not None and (bone_links is not None or bone_weights is not None):
        gs.raise_exception("Specify either `link` (single-link binding) or `bone_links`/`bone_weights`, not both.")
    if link is None and bone_links is None:
        gs.raise_exception("Skinning requires either `link` or `bone_links` (with `bone_weights`).")

    if link is not None:
        g_idx = _resolve_entity_link_global_idx(parent_entity, link)
        bone_start = np.arange(n_verts, dtype=gs.np_int)
        bone_end = bone_start + 1
        bone_link = np.full(n_verts, g_idx, dtype=gs.np_int)
        bone_weight = np.ones(n_verts, dtype=gs.np_float)
        return bone_start, bone_end, bone_link, bone_weight

    links_arr = np.asarray(bone_links, dtype=object)
    if links_arr.ndim == 1:
        links_arr = links_arr[:, None]
    if links_arr.ndim != 2 or links_arr.shape[0] != n_verts or links_arr.shape[1] == 0:
        gs.raise_exception(
            f"`bone_links` must have shape ({n_verts},) or ({n_verts}, K) with K >= 1, got {links_arr.shape}."
        )
    if bone_weights is None:
        if links_arr.shape[1] != 1:
            gs.raise_exception("`bone_weights` is required when `bone_links` has more than one bone column.")
        weights_arr = np.ones((n_verts, 1), dtype=np.float64)
    else:
        weights_arr = np.asarray(bone_weights, dtype=np.float64)
        if weights_arr.ndim == 1:
            weights_arr = weights_arr[:, None]
        if weights_arr.shape != links_arr.shape:
            gs.raise_exception(
                f"`bone_weights` shape {weights_arr.shape} must match `bone_links` shape {links_arr.shape}."
            )
    if not np.isfinite(weights_arr).all() or (weights_arr < 0.0).any():
        gs.raise_exception("`bone_weights` must contain finite non-negative numbers.")

    # Cache link resolution for speed on large meshes.
    link_cache = {}
    bone_start = np.empty(n_verts, dtype=gs.np_int)
    bone_end = np.empty(n_verts, dtype=gs.np_int)
    out_links = []
    out_weights = []
    for i_v in range(n_verts):
        merged: dict[int, float] = {}
        for k in range(links_arr.shape[1]):
            w = float(weights_arr[i_v, k])
            if w == 0.0:
                continue
            ref = links_arr[i_v, k]
            if isinstance(ref, np.generic):
                ref = ref.item()
            if ref not in link_cache:
                link_cache[ref] = _resolve_entity_link_global_idx(parent_entity, ref)
            g_idx = link_cache[ref]
            merged[g_idx] = merged.get(g_idx, 0.0) + w
        if not merged:
            gs.raise_exception(
                f"Vertex {i_v} has no positive skinning weights (every vertex must be bound to at least one link)."
            )
        total = sum(merged.values())
        if not np.isclose(total, 1.0, rtol=0.0, atol=1e-6):
            gs.raise_exception(
                f"Vertex {i_v} bone weights must sum to 1, got {total}. Normalize each row of `bone_weights`."
            )
        bone_start[i_v] = len(out_links)
        for g_idx in sorted(merged):
            out_links.append(g_idx)
            out_weights.append(merged[g_idx] / total)
        bone_end[i_v] = len(out_links)

    return (
        bone_start,
        bone_end,
        np.asarray(out_links, dtype=gs.np_int),
        np.asarray(out_weights, dtype=gs.np_float),
    )
