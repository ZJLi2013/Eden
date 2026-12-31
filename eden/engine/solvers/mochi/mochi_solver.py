# Copyright (c) Meta Platforms, Inc. and affiliates.
# Portions of this file are derived from the "mochi" physics library (mochi_core / mochi_physics) of
# https://github.com/facebookresearch/project_superdex, licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Modified by the Eden authors: ported from C++ to Python
# (quadrants) and hosted on Genesis.
# SPDX-License-Identifier: Apache-2.0
import math
from collections.abc import Iterator
from typing import TYPE_CHECKING, NamedTuple

import genesis as gs
import genesis.utils.geom as gu
import igl
import numpy as np
import quadrants as qd
import torch
from genesis.constants import link_ref_frame
from genesis.engine.entities.rigid_entity import RigidLink
from genesis.engine.render_context import ArrayRef, DynamicMesh, ScopedRenderContext, Shape, ShapeRoles
from genesis.engine.solvers.base_solver import GravityMixin, TimeBasedMixin
from genesis.engine.solvers.kinematic_solver import KinematicScopedRenderContext, KinematicSolver
from genesis.engine.solvers.rigid.abd.accessor import (
    kernel_control_dofs_force,
    kernel_control_dofs_position,
    kernel_control_dofs_position_velocity,
    kernel_control_dofs_velocity,
    kernel_set_dofs_armature,
    kernel_set_dofs_damping,
    kernel_set_dofs_frictionloss,
    kernel_set_dofs_kp,
    kernel_set_dofs_kv,
    kernel_set_dofs_limit,
    kernel_set_dofs_stiffness,
)
from genesis.engine.solvers.rigid.abd.forward_kinematics import kernel_forward_kinematics
from genesis.engine.solvers.rigid.abd.misc import (
    kernel_init_entity_fields,
    kernel_init_geom_fields,
    kernel_init_link_dynamics,
    kernel_init_vert_fields,
)
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from genesis.engine.state_change import StateChange, Subscriber, mutates
from genesis.engine.states.solvers import SolverCheckpoint
from genesis.options.morphs import Morph
from genesis.utils.data import ArrayItem, ConfigItem, DataItem, DataKind, iter_data, namespace, opt_in
from genesis.utils.misc import (
    get_gpu_shared_tile_sizes,
    qd_to_numpy,
    qd_to_torch,
    sanitize_index,
    tensor_to_array,
)
from genesis.utils.sdf import SDF, SDFInfo

from eden.engine._surface import require_members
from eden.engine.solvers.mochi import materials as mochi_materials
from eden.engine.solvers.mochi import specs as mochi_specs
from eden.engine.solvers.mochi.articulated import (
    kernel_assemble_joints,
    kernel_project_links_residual,
    kernel_record_dofs_control_force,
    kernel_update_conv_weights,
)
from eden.engine.solvers.mochi.backend import cpu_threads_effective
from eden.engine.solvers.mochi.colliders import query_collider
from eden.engine.solvers.mochi.contact import (
    TRIANGLE_QUADRATURES,
    build_geom_samples,
    kernel_broadphase_pairs,
    kernel_clear_contact_anchors,
    kernel_conservative_bounds,
    kernel_contact_eval,
    kernel_count_contact_records,
    kernel_gather_contact_records,
    kernel_init_mochi_fields,
    kernel_pairs_to_blocks,
    kernel_set_links_pair_enabled,
    kernel_update_friction_anchors,
    kernel_zero_assembly,
)
from eden.engine.solvers.mochi.data import (
    COLLIDER_TYPE,
    FRICTION_MODEL,
    INTEGRATOR,
    LINEAR_TOLERANCE,
    LINESEARCH,
    PCG_STOPPING_NORM,
    V_VEC,
    MochiCollisionData,
    MochiConfig,
    MochiInfo,
    MochiState,
    V,
    get_mochi_contact_state,
    get_mochi_hit_readback,
    get_mochi_info,
    get_mochi_island_state,
    get_mochi_soft_info,
    get_mochi_soft_state,
    get_mochi_state,
    linesearch_is_wolfe,
    linesearch_uses_merit,
)
from eden.engine.solvers.mochi.equalities import (
    get_mochi_equalities_info,
    get_mochi_equalities_state,
    kernel_assemble_equalities,
    kernel_equalities_stage_start,
)
from eden.engine.solvers.mochi.error_codes import MochiErrorCode
from eden.engine.solvers.mochi.integration import (
    kernel_clear_joint_anchors,
    kernel_post_stage,
    kernel_reset_history,
    kernel_step_start,
    kernel_store_stage_start_poses,
)
from eden.engine.solvers.mochi.islands import kernel_build_islands, kernel_cholesky_solve_islands
from eden.engine.solvers.mochi.kinematics import (
    kernel_update_geom_aabbs,
    kernel_update_geoms,
    kernel_update_kinematics,
)
from eden.engine.solvers.mochi.linear_solver import (
    kernel_condense_dense,
    kernel_pcg_any_active,
    kernel_pcg_init,
    kernel_pcg_iter,
)
from eden.engine.solvers.mochi.linear_solver_tiled import kernel_cholesky_solve_tiled
from eden.engine.solvers.mochi.mochi_entity import MochiEntity
from eden.engine.solvers.mochi.mochi_soft_entity import MochiSoftEntity, MochiSoftEntityDescription
from eden.engine.solvers.mochi.morphs import Rod
from eden.engine.solvers.mochi.newton import (
    kernel_any_active,
    kernel_apply_increment,
    kernel_convergence_check,
    kernel_linesearch_begin,
    kernel_linesearch_decide,
    kernel_reset_newton,
    kernel_residual_norms,
    kernel_store_initial_norms,
    kernel_update_linear_tolerance,
)
from eden.engine.solvers.mochi.options import MochiOptions
from eden.engine.solvers.mochi.rigid_assembly import kernel_assemble_links
from eden.engine.solvers.mochi.sample_tree import build_sample_tree
from eden.engine.solvers.mochi.skinned import (
    get_mochi_skinned_info,
    get_mochi_skinned_state,
    kernel_clear_skinned_anchors,
    kernel_nested_soft_assemble_elements,
    kernel_nested_soft_post_stage,
    kernel_nested_soft_step_start,
    kernel_nested_world_to_local,
    kernel_reset_nested_history,
    kernel_skinned_broadphase,
    kernel_skinned_condense_dense,
    kernel_skinned_conservative_bounds,
    kernel_skinned_contact_eval,
    kernel_skinned_get_state_render,
    kernel_skinned_get_verts_pos,
    kernel_skinned_set_links_pair_enabled,
    kernel_skinned_store_stage_start,
    kernel_skinned_update_friction_anchors,
    kernel_skinned_zero_assembly,
    kernel_update_nested_posed,
    kernel_update_skinned_verts,
    kernel_update_visual_skinned_verts,
)
from eden.engine.solvers.mochi.sleep import kernel_update_sleep, kernel_wake_nodes
from eden.engine.solvers.mochi.soft import (
    ENTITY_PARAMS,
    SOFT_KIND_ROD,
    SOFT_KIND_SHELL,
    SOFT_KIND_SOLID,
    build_skin_samples,
    build_soft_samples,
    kernel_assemble_attachments,
    kernel_attachments_stage_start,
    kernel_init_rod_fields,
    kernel_init_shell_fields,
    kernel_init_soft_fields,
    kernel_pc_collider_eval,
    kernel_pc_hash_build,
    kernel_rod_apply_increment,
    kernel_rod_assemble,
    kernel_rod_get_state_render,
    kernel_rod_init_render,
    kernel_rod_post_stage,
    kernel_rod_step_start,
    kernel_rod_store_ls_ref,
    kernel_rod_update_conv_weights,
    kernel_shell_air_load,
    kernel_shell_assemble,
    kernel_shell_expand_bounds_air,
    kernel_shell_failure_flags,
    kernel_shell_restart,
    kernel_shell_stage_start,
    kernel_soft_apply_increment,
    kernel_soft_assemble_elements,
    kernel_soft_broadphase,
    kernel_soft_collider_eval,
    kernel_soft_condense_dense,
    kernel_soft_conservative_bounds,
    kernel_soft_contact_eval,
    kernel_soft_dirichlet,
    kernel_soft_get_entity_state,
    kernel_soft_get_state_render,
    kernel_soft_get_vertices_field,
    kernel_soft_init_render,
    kernel_soft_pairs_to_blocks,
    kernel_soft_post_stage,
    kernel_soft_set_entity_contact_params,
    kernel_soft_set_links_pair_enabled,
    kernel_soft_set_pair_enabled,
    kernel_soft_set_vertices_fixed,
    kernel_soft_set_vertices_positions,
    kernel_soft_set_vertices_target,
    kernel_soft_set_vertices_velocities,
    kernel_soft_step_start,
    kernel_soft_store_ls_ref,
    kernel_soft_update_conv_weights,
    kernel_soft_update_friction_anchors,
    kernel_soft_zero_assembly,
    kernel_tet_tree_refit,
)
from eden.engine.solvers.mochi.soft_materials import ELASTIC_MODEL_BY_NAME
from eden.engine.solvers.mochi.step_graph import kernel_step_graph
from eden.engine.solvers.mochi.step_monolith import kernel_step_monolith
from eden.engine.solvers.mochi.tet_tree import build_tet_tree

if TYPE_CHECKING:
    from genesis.engine.entities.base_entity import EntityDescription
    from genesis.engine.entities.rigid_entity import RigidGeom
    from genesis.engine.entities.rigid_entity.rigid_equality import RigidEquality
    from genesis.engine.simulator import Simulator
    from genesis.options.surfaces import Surface

# Conjugate gradient iterations between two host-side checks of the per-environment convergence flags.
PCG_CHECK_PERIOD = 8

_COLLIDER_TYPE_BY_NAME = {
    "none": COLLIDER_TYPE.NONE,
    "plane": COLLIDER_TYPE.PLANE,
    "sphere": COLLIDER_TYPE.SPHERE,
    "box": COLLIDER_TYPE.BOX,
    "sdf": COLLIDER_TYPE.GRID,
}
# Rest-shape signed distance grid of a deformable collider: cell size relative to the mean boundary edge length,
# padding around the rest bounds and minimum resolution per axis.
SOFT_SDF_CELL_RATIO = 0.25
SOFT_SDF_PADDING = 5e-3
SOFT_SDF_MIN_RES = 6

_AUTO_COLLIDER_TYPE_BY_GEOM_TYPE = {
    gs.GEOM_TYPE.PLANE: COLLIDER_TYPE.PLANE,
    gs.GEOM_TYPE.SPHERE: COLLIDER_TYPE.SPHERE,
    gs.GEOM_TYPE.BOX: COLLIDER_TYPE.BOX,
}


# The KinematicSolver members this solver overrides or relies on beyond its imports (see eden.engine._surface), and
# the fields of the kinematic tree `_create_data_manager` puts the collision arrays and the geom rest boxes in: written
# through `object.__setattr__`, a renamed one would only add an attribute no kernel reads.
require_members(
    __name__,
    {
        DynInfo: ("edges", "faces", "geoms", "verts"),
        DynState: ("fixed_verts", "free_verts", "geoms"),
        RigidInfo: ("geoms_AABB0",),
        KinematicSolver: (
            "_build_config",
            "_create_data_manager",
            "_init_entity_fields",
            "_init_link_fields",
            "_sanitize_io_variables",
            "add_entity",
            "clear_errno",
            "destroy",
            "register_errors",
            "set_base_links_pos",
            "set_base_links_quat",
            "set_dofs_position",
            "set_qpos",
        ),
    },
)


class SoftCSRLayout(NamedTuple):
    """Scalar compressed sparse row (CSR) sparsity of the deformable Hessian and the CSR index tables of the element
    blocks (see `MochiSolver._soft_csr_layout`).
    """

    start: np.ndarray
    col: np.ndarray
    elems: np.ndarray
    shell: np.ndarray
    rod_elems: np.ndarray
    rod_stencils: np.ndarray
    elems_block: np.ndarray
    shell_block: np.ndarray


class RodBandLayout(NamedTuple):
    """Band ordering of the open rods' degrees of freedom and the rod ranges per entity (see
    `MochiSolver._rod_band_layout`).
    """

    dofs_row: np.ndarray
    rows_dof: np.ndarray
    rows_entity: np.ndarray
    band_start: np.ndarray
    band_n: np.ndarray
    rod_elem_start: np.ndarray
    rod_elem_end: np.ndarray
    rod_stencil_start: np.ndarray
    rod_stencil_end: np.ndarray


def _next_power_of_two(n):
    return 1 << max(0, int(n) - 1).bit_length()


# The attributes of the solver holding its structs, whose fields carry their kinds (see `MochiSolver.data`). The soft
# structs are None in a scene without deformable bodies.
_STRUCTS = (
    "mochi_info",
    "mochi_state",
    "contact_state",
    "island_state",
    "eq_info",
    "eq_state",
    "hit_readback",
    "sdf_info",
    "soft_info",
    "soft_state",
    "skinned_info",
    "skinned_state",
)
_CONSTANT_ARRAYS = (
    "_soft_vverts_vert_idx",
    "_soft_vverts_elem",
    "_soft_vverts_bary",
    "_rod_vverts_vvert",
    "_rod_vverts_node",
    "_rod_vverts_elem",
    "_rod_vverts_offset",
)
_SCRATCH_ARRAYS = (
    "_soft_vverts_render",
    "_skinned_vverts_render",
    "_newton_counter",
    "_round_counter",
    "_pcg_counter",
)


class MochiSolver(GravityMixin, TimeBasedMixin, KinematicSolver):
    """
    Fully-implicit multi-physics solver with smooth penalty contact.

    Every substep solves one nonlinear system over the generalized coordinates of all rigid and articulated bodies and
    the vertex positions of all deformable bodies, whose residual is the gradient of an incremental potential (inertia,
    gravity, damping, elasticity and the contact penalty with its friction and damping terms) and whose Hessian is
    assembled from per-link, per-contact-pair and per-tetrahedron blocks. The solve is a damped Newton iteration with a
    line search; contact is re-detected at every iterate.
    """

    # Both spec classes reach this solver once it is installed (see `eden.engine.solvers.mochi.hosting`); the simulator
    # reads this one at its construction alone, before any MochiSolver exists.
    entity_spec_cls = mochi_specs.MochiRigidSpec
    _entity_classes = ((Morph, MochiEntity),)
    # Its `data` declares every array it holds with its kind (see `eden.engine.solvers.mochi.data`), so the simulator
    # saves, restores, records and frees it as it does the rigid solver.
    is_checkpointable = True

    def __init__(self, sim: "Simulator", options: MochiOptions) -> None:
        super().__init__(sim, options)
        self._options: MochiOptions = options
        self.aero = None
        self._air_load = None
        self._air_surfaces = ()
        # The collision structure of the entities added so far, which `add_entity` keeps up to date as the RigidSolver
        # does its own: the KinematicSolver tracks the links, joints and visual geoms alone.
        self._geoms: list[RigidGeom] = gs.List()
        self._equalities: list[RigidEquality] = gs.List()
        self._n_verts = 0
        self._n_free_verts = 0
        self._n_fixed_verts = 0
        self._n_faces = 0
        self._n_edges = 0
        self.sdf_info: SDFInfo | None = None
        self._is_contacts_recorded = False
        # Environments whose kinematic state was changed from outside the solver; their multistep history is rebuilt
        # at the start of the next step. Allocated at build, once the batch size is known.
        self._external_state_dirty_mask = None
        self._external_geometry_dirty_mask = None
        self._external_state_subscriber = Subscriber(
            frozenset({StateChange.GEOMETRY, StateChange.DYNAMICS}), callback=self._on_external_state_change
        )
        # Island node of every degree of freedom and the index of every node, for the setters to wake what they change.
        # Allocated at build when sleeping is enabled.
        self._dofs_node = None
        self._nodes_idx = None
        # Deformable bodies live outside the kinematic tree.
        self._soft_entities = gs.List()
        self.soft_info = None
        self.soft_state = None
        self.skinned_info = None
        self.skinned_state = None
        self._soft_vverts_render = None
        self._soft_vverts_vert_idx = None
        self._skinned_vverts_render = None
        self._skinned_entries = []
        self._has_skinned = False
        self._has_nested_soft = False
        self._has_blended_skin = False
        self._has_visual_only_skinned = False
        self._visual_skinned_dirty = False
        self._n_skins = 0
        self._n_skin_verts = 0
        self._n_skin_bones = 0
        self._n_skin_samples = 0
        self._n_nested_bones = 0
        self._n_nested_posed_elems = 0
        self._max_skin_pairs = 1
        self._max_skin_hits = 1
        self._max_samples_per_skin = 1

    # ------------------------------------------------------------------------------------
    # ----------------------------------- add_entity -------------------------------------
    # ------------------------------------------------------------------------------------

    def add_entity(
        self,
        idx: int,
        surface: "Surface",
        spec: "mochi_specs.MochiRigidSpec | mochi_specs.MochiSoftSpec | None",
        desc: "EntityDescription | None" = None,
    ) -> "MochiEntity | MochiSoftEntity":
        if desc is not None:
            spec = desc.spec
        morph = spec.morphs[0]
        if isinstance(morph, (gs.morphs.Terrain, gs.morphs.USD, gs.morphs.Drone)):
            gs.raise_exception(f"Morph {type(morph).__name__} is not supported by the MochiSolver.")

        if isinstance(spec, mochi_specs.MochiSoftSpec):
            is_rod = isinstance(spec.material, mochi_materials.Rod)
            if not is_rod and not isinstance(
                morph,
                (
                    gs.morphs.Box,
                    gs.morphs.Sphere,
                    gs.morphs.Cylinder,
                    gs.morphs.Capsule,
                    gs.morphs.Ellipsoid,
                    gs.morphs.Mesh,
                ),
            ):
                gs.raise_exception(
                    f"Morph {type(morph).__name__} is not supported for deformable Mochi bodies (Box, Sphere, "
                    "Cylinder, Capsule, Ellipsoid or Mesh expected)."
                )
            if is_rod and not isinstance(morph, Rod):
                gs.raise_exception(
                    "A `Rod` material (eden.engine.solvers.mochi.materials) requires a `Rod` morph "
                    "(eden.engine.solvers.mochi.morphs)."
                )
            entity = MochiSoftEntity(
                scene=self._sim.scene,
                solver=self,
                desc=desc if desc is not None else MochiSoftEntityDescription(spec, surface),
                idx=idx,
                idx_in_solver=self.n_soft_entities,
                v_start=self.n_soft_verts,
                vvert_start=self.n_soft_vverts,
                vface_start=self.n_soft_vfaces,
            )
            self._soft_entities.append(entity)
            return entity

        if not isinstance(spec, mochi_specs.MochiRigidSpec):
            gs.raise_exception(
                "The MochiSolver simulates the entities of `MochiRigidSpec` and `MochiSoftSpec` "
                f"(eden.engine.solvers.mochi.specs), got {type(spec).__name__}."
            )
        entity = super().add_entity(idx, surface, spec, desc)
        # As `RigidSolver.add_entity` does
        self._geoms.extend(entity.geoms)
        self._equalities.extend(entity.equalities)
        self._n_verts += entity.n_verts
        self._n_faces += entity.n_faces
        self._n_edges += entity.n_edges
        # The vertices of a link the world carries are stored once for every environment (see 'batch_fixed_verts').
        # The entity comes last, so its vertices end both pools, wherever an attachment restored above moved them.
        n_free_verts, n_fixed_verts = entity._free_verts_state_start, entity._fixed_verts_state_start
        for link in entity.links:
            if link.is_fixed and not entity._batch_fixed_verts:
                n_fixed_verts += link.n_verts
            else:
                n_free_verts += link.n_verts
        self._n_free_verts, self._n_fixed_verts = n_free_verts, n_fixed_verts
        return entity

    # ------------------------------------------------------------------------------------
    # ------------------------------------ build -----------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def n_attachments(self):
        """Number of rigid-deformable vertex attachments registered on the deformable entities."""
        return sum(len(att["verts_idx"]) for entity in self._soft_entities for att in entity.attachments)

    def bind_rigid_air(self, surfaces):
        """Opt in to air-only interaction with native rigid links before scene.build().

        Register all (link, local points, local normals) triples in one call. No
        direct contact or attachment constraints exist between the two solvers.
        """
        if self.sim.scene.is_built or self._air_surfaces:
            raise ValueError("Bind all rigid air surfaces together once before scene.build().")
        if self._options.aero is None:
            raise ValueError("Set MochiOptions(aero=AeroOptions()) before calling bind_rigid_air.")
        from eden.engine.solvers.aero.rigid import validate_rigid_surfaces

        self._air_surfaces = validate_rigid_surfaces(self.sim.scene, surfaces)

    def _build_config(self):
        super()._build_config()
        # The kinematic kernels run at the level this solver resolves, which may exceed the scene's (see below). Static
        # configs are immutable and cached via OwnedCache (Genesis 1.6.0 #4071), so keep the cached instance when the
        # level already matches and strip private Quadrants attributes (`_qd_nd_paths`) when rebuilding.
        para_level = self._resolve_para_level()
        if para_level != self.rigid_config.para_level:
            fields = {k: v for k, v in vars(self.rigid_config).items() if not k.startswith("_")}
            self.rigid_config = type(self.rigid_config)(**{**fields, "para_level": para_level})

    def _resolve_para_level(self):
        # On a CPU backend initialized with more than one quadrants thread (QD_NUM_THREADS), the solver's item loops
        # run in parallel even at one environment. The scene-global level and the other solvers are unaffected: this
        # solver builds its own static configs.
        if gs.backend == gs.cpu and cpu_threads_effective() > 1:
            return max(self.sim.para_level, gs.PARA_LEVEL.PARTIAL)
        return self.sim.para_level

    def build(self, n_envs: int) -> None:
        # A link the world carries holds None where its asset states nothing, which the RigidSolver zeroes as it builds
        # (see 'RigidLinkDescription'): the solver stores a value for every link, and such a link never moves.
        for link in self.links:
            if link.is_fixed:
                desc = link.desc
                if desc.mass is None:
                    desc.mass = 0.0
                if desc.inertial_pos is None:
                    desc.inertial_pos = gu.zero_pos()
                if desc.inertial_quat is None:
                    desc.inertial_quat = gu.identity_quat()
                if desc.inertia is None:
                    desc.inertia = np.zeros((3, 3), dtype=gs.np_float)

        if self._air_surfaces and not self._soft_entities:
            raise ValueError("Mixed AERO needs at least one Mochi shell. Use SharedRigidAero for rigid-only scenes.")
        if self._options.aero is not None and not self.is_active:
            raise ValueError(
                "MochiOptions(aero=...) requires at least one Mochi shell. "
                "Add a Mochi shell entity, or use SharedRigidAero for rigid-only scenes."
            )
        if self.is_active:
            other_solvers = [
                solver
                for solver in self.sim.solvers
                if solver is not self and solver.is_active and type(solver) is not KinematicSolver
            ]
            if self._air_surfaces:
                from genesis.engine.couplers import LegacyCoupler

                from eden.engine.solvers.aero.rigid import validate_rigid_solver_for_aero

                if self._entities or any(not e.is_shell for e in self._soft_entities):
                    raise ValueError("Mixed AERO requires Mochi shells only. Add rigid bodies through native Genesis.")
                if not isinstance(self.sim.coupler, LegacyCoupler):
                    raise ValueError("Mixed AERO requires the default Genesis LegacyCoupler.")
                validate_rigid_solver_for_aero(self.sim.scene, allow_hibernation=False)
                other_solvers = [solver for solver in other_solvers if solver is not self.sim.rigid_solver]
            if other_solvers:
                gs.raise_exception(
                    "MochiSolver cannot run alongside other physics solvers: "
                    f"{[type(solver).__name__ for solver in other_solvers]}."
                )
            if self.sim.requires_grad:
                gs.raise_exception("MochiSolver does not support differentiable simulation.")

        self.n_geoms_ = max(1, self.n_geoms)
        self.n_verts_ = max(1, self.n_verts)
        self.n_faces_ = max(1, self.n_faces)
        self.n_edges_ = max(1, self.n_edges)
        self.n_free_verts_ = max(1, self.n_free_verts)
        self.n_fixed_verts_ = max(1, self.n_fixed_verts)

        super().build(n_envs)
        self._init_default_armature()
        self._external_state_dirty_mask = np.zeros((self.n_envs_,), dtype=bool)
        self._external_geometry_dirty_mask = np.zeros((self.n_envs_,), dtype=bool)
        # Which of the two linear arms have environments to solve; refreshed at every substep by _select_linear_arms.
        self._has_dense_envs = False
        self._has_pcg_envs = False

        if not self.is_active:
            return

        self._has_nested_soft = any(entity.is_nested for entity in self._soft_entities)
        self._has_skinned = any(entity.n_skins > 0 for entity in self._entities)
        self._has_blended_skin = any(
            skin["blend"] is not None for entity in self._entities for skin in entity.skinned_meshes
        )
        self._has_elasto_plastic_friction = any(
            entity.material.prefer_elasto_plastic_friction for entity in (*self._entities, *self._soft_entities)
        ) or any(
            skin["contact_params"].get("prefer_elasto_plastic_friction", entity.material.prefer_elasto_plastic_friction)
            for entity in self._entities
            for skin in entity.skinned_meshes
        )
        self._has_spherical_joints = any(joint.type == gs.JOINT_TYPE.SPHERICAL for joint in self.joints)
        if self.n_dofs > 0:
            self._validate_dofs_frictionloss(qd_to_numpy(self.dyn_info.dofs.frictionloss))

        self.n_soft_entities_ = max(1, self.n_soft_entities)
        self.n_soft_verts_ = max(1, self.n_soft_verts)
        self.n_soft_elems_ = max(1, self.n_soft_elems)
        self.n_shell_elems_ = max(1, self.n_shell_elems)
        self.n_rod_elems_ = max(1, self.n_rod_elems)
        self.n_rod_stencils_ = max(1, self.n_rod_stencils)
        self.n_attachments_ = max(1, self.n_attachments)
        self.n_dofs_total_ = max(1, self.n_dofs_total)

        if gs.qd_float == qd.f32 and any(
            entity.material.penalty_coefficient >= 1e8 for entity in (*self._entities, *self._soft_entities)
        ):
            gs.logger.warning(
                "MochiSolver runs in single precision with a contact stiffness of 1e8 Pa/m or more: the Newton system "
                "is ill-conditioned and contact accuracy degrades. Consider `gs.init(precision='64')`."
            )

        self._init_vert_fields()
        self._init_geom_fields()
        kernel_update_geoms(self._envs_idx, self.dyn_state, self.dyn_info, self.rigid_info, self.rigid_config, True)
        self._init_mochi()
        # The base solver latches these flags at the end of each step and raises them at the start of the next, with the
        # message the report of the first one returns, and a setter of the state of some envs clears theirs (see
        # ErrnoMixin.register_errors)
        self.register_errors(
            self.data_manager.errno,
            {
                MochiErrorCode.OVERFLOW_MOCHI_CONTACT_PAIRS: lambda: (
                    f"Exceeding max number of contact pairs ({self._max_pairs}). Please increase the value of "
                    "MochiSolver's option 'max_contact_pairs_per_env'."
                ),
                MochiErrorCode.OVERFLOW_MOCHI_CONTACTS: lambda: (
                    "Exceeding the capacity of a contact list: increase MochiSolver's option "
                    "'max_soft_hits_per_sample', 'max_deformable_collider_hits_per_query' or "
                    "'max_point_cloud_hits_per_query' (see `get_contact_capacity_usage()`). With "
                    "record_contacts=True the rigid contact record (2 slots per sample, not configurable) can fill too."
                ),
                MochiErrorCode.OVERFLOW_MOCHI_FRICTION_ANCHORS: lambda: (
                    f"Exceeding max number of simultaneous rigid collider friction anchors per sample "
                    f"({self._options.max_friction_anchors_per_sample}). Please increase "
                    "MochiOptions.max_friction_anchors_per_sample."
                ),
                MochiErrorCode.MOCHI_DIVERGED: lambda: (
                    "MochiSolver diverged: the residual of the implicit solve blew up. Reduce the time step or the "
                    "contact stiffness, or increase 'n_newton_iterations'."
                ),
            },
        )
        self._init_soft()
        self._init_skinned()
        if self._options.aero is not None:
            from eden.engine.solvers.aero.aero_solver import AeroSolver

            if self._options.aero.coupling == "strong":
                non_shells = [type(e.material).__name__ for e in self._soft_entities if not e.is_shell]
                if self.n_dofs or non_shells:
                    details = []
                    if self.n_dofs:
                        details.append(f"{self.n_dofs} Mochi rigid DOF(s)")
                    if non_shells:
                        details.append(f"non-shell soft material(s) {non_shells}")
                    raise ValueError(
                        f"Strong AERO requires Mochi shells and fixed colliders only, but found {' and '.join(details)}. "
                        "Bind moving rigid links through native Genesis."
                    )
                if self._options.step_kernel not in ("auto", "pipeline"):
                    raise ValueError(
                        f"Strong AERO requires `step_kernel` to be 'auto' or 'pipeline', got {self._options.step_kernel!r}."
                    )
            self.aero = AeroSolver(
                self._options.aero,
                [e for e in self._soft_entities if e.is_shell],
                self.n_envs_,
                device=gs.device,
                dtype=gs.tc_float,
            )
            if self._air_surfaces:
                from eden.engine.solvers.aero.rigid import RigidBoundaries

                self.aero.rigid = RigidBoundaries(self.sim.scene, self._air_surfaces, self.aero.grid)
        self._step_kernel = self._resolve_step_kernel()
        # loop counters of the graph step kernel (the same physical arrays every launch)
        self._newton_counter = qd.ndarray(qd.i32, shape=())
        self._round_counter = qd.ndarray(qd.i32, shape=())
        self._pcg_counter = qd.ndarray(qd.i32, shape=())
        # The contact points recorded for readback are allocated at the first readback (see `_record_contacts`).
        self.hit_readback = get_mochi_hit_readback(self, 1, 1, 1, 1)
        self._is_hit_readback_allocated = False
        self._links_entity_idx = np.array([link.entity.idx for link in self.links] or [-1], dtype=gs.np_int)
        # Host copies the base-pose setters read: whether the kinematic subtree a move of a link carries (the links of
        # an entity attached below it included) holds a fixed link with collision geoms, which the step never places,
        # and whether the link takes one pose in every environment (see `_check_pose_shared_by_envs`).
        self._links_moves_fixed_geoms = np.zeros(self.n_links, dtype=bool)
        for link in self.links:
            if link.is_fixed and link.geoms:
                i_l = link.idx
                while i_l >= 0:
                    self._links_moves_fixed_geoms[i_l] = True
                    i_l = self._links_parent_idx[i_l]
        self._links_has_shared_pose = np.array(
            [link.is_fixed and bool(link.geoms) and not link.entity._batch_fixed_verts for link in self.links],
            dtype=bool,
        )
        self._base_links_idx_host = tensor_to_array(self._base_links_idx)
        self._geoms_link_idx = np.array([geom.link.idx for geom in self.geoms] or [-1], dtype=gs.np_int)
        self._soft_entities_idx = np.array([entity.idx for entity in self._soft_entities] or [-1], dtype=gs.np_int)
        links_node, dofs_node = self._island_nodes()
        self.island_state = get_mochi_island_state(self, links_node, dofs_node)
        if self._options.use_sleeping:
            self._dofs_node = torch.as_tensor(dofs_node, device=gs.device)
            n_nodes = len(self._entities) + len(self._soft_entities)
            self._nodes_idx = torch.arange(n_nodes, dtype=gs.tc_int, device=gs.device)
        self._init_sdf()
        self.changelog.subscribe(self._external_state_subscriber)
        kernel_reset_history(
            self._envs_idx, self.dyn_state, self.dyn_info, self.mochi_info, self.mochi_state, self.rigid_config
        )
        self.mochi_state.dt_stage.fill(self.substep_dt)
        self._forward_kinematics()
        if self._has_nested_soft:
            kernel_reset_nested_history(
                self._envs_idx,
                self.dyn_state,
                self.dyn_info,
                self.mochi_info,
                self.soft_info,
                self.soft_state,
                self.skinned_info,
                self.skinned_state,
                self.rigid_config,
                True,
            )
        if self._has_skinned:
            kernel_update_skinned_verts(
                self.dyn_state,
                self.mochi_info,
                self.mochi_state,
                self.soft_info,
                self.soft_state,
                self.skinned_info,
                self.skinned_state,
                self.rigid_config,
                self.mochi_config,
                0,
                True,
                False,
            )
        # The base solver built the entities of the kinematic tree; the deformable ones read the arrays of `_init_soft`
        for entity in self._soft_entities:
            entity._build()
        # The base solver tracked the arrays of the kinematic tree as it built them; the solver's own structs exist only
        # now. Those already tracked are skipped (see `ChangeLog.register_arrays`).
        self.changelog.register_arrays(self.data)

    def _create_data_manager(self):
        super()._create_data_manager()
        # The kinematic data manager leaves the collision geoms and vertices, and the rest boxes of the geoms, as 0-d
        # placeholders; the contact model needs the real ones (see MochiCollisionData), and Genesis' geom kernels read
        # and write `rigid_info.geoms_AABB0`. The structs are frozen dataclasses, which `Data` itself fills through
        # `object.__setattr__`.
        self.geoms_init_AABB = V_VEC(3, dtype=gs.qd_float, shape=(self.n_geoms_, 8))
        collision = MochiCollisionData(
            sizes={
                "envs": self.n_envs_,
                "geoms": self.n_geoms_,
                "verts": self.n_verts_,
                "faces": self.n_faces_,
                "edges": self.n_edges_,
                "free_verts": self.n_free_verts_,
                "fixed_verts": self.n_fixed_verts_,
            }
        )
        for struct, name, array in (
            (self.dyn_info, "geoms", collision.geoms_info),
            (self.dyn_info, "verts", collision.verts_info),
            (self.dyn_info, "faces", collision.faces_info),
            (self.dyn_info, "edges", collision.edges_info),
            (self.dyn_state, "geoms", collision.geoms_state),
            (self.dyn_state, "free_verts", collision.free_verts_state),
            (self.dyn_state, "fixed_verts", collision.fixed_verts_state),
            (self.rigid_info, "geoms_AABB0", self.geoms_init_AABB),
            # The kinematic data manager leaves the dynamics of the dofs as 0-d placeholders too; the
            # solver records the control force each step applied.
            (self.dyn_state.dofs, "qf_applied", V(dtype=gs.qd_float, shape=(self.n_dofs_, self.n_envs_))),
        ):
            object.__setattr__(struct, name, array)

    def _init_default_armature(self):
        """Fill in the default rotor inertia of the rotor joints whose armature the model leaves unset.

        A rotor joint is the single revolute or prismatic joint of a link. Only a scene or robot description file yields
        one, and its morph states the default armature (see 'KinematicVariantDescription').
        """
        dofs_idx, dofs_default = [], []
        for entity in self._entities:
            for link in entity.links:
                if (
                    link.n_dofs == 1
                    and link.joints[0].type in (gs.JOINT_TYPE.REVOLUTE, gs.JOINT_TYPE.PRISMATIC)
                    and entity.main_morph.default_armature
                ):
                    dofs_idx.append(link.dof_start)
                    dofs_default.append(entity.main_morph.default_armature)
        if not dofs_idx:
            return
        dofs_idx, dofs_default = np.array(dofs_idx), np.array(dofs_default)
        # Field layout, batch last, since the array is written back as a field
        dofs_armature = qd_to_numpy(self.dyn_info.dofs.armature, transpose=False, copy=True)
        is_default = (np.atleast_2d(dofs_armature[dofs_idx].T) <= 0.0).all(axis=0)
        if self._options.batch_dofs_info:
            dofs_armature[dofs_idx[is_default]] = dofs_default[is_default, None]
        else:
            dofs_armature[dofs_idx[is_default]] = dofs_default[is_default]
        self.dyn_info.dofs.armature.from_numpy(dofs_armature)

    def _init_link_fields(self):
        if self.links:
            links = self.links
            kernel_init_link_dynamics(
                np.array([link.desc.invweight for link in links], dtype=gs.np_float),
                np.array([link.desc.inertial_pos for link in links], dtype=gs.np_float),
                np.array([link.desc.inertial_quat for link in links], dtype=gs.np_float),
                np.array([link.desc.inertia for link in links], dtype=gs.np_float),
                np.array([link.desc.mass for link in links], dtype=gs.np_float),
                self.dyn_info,
            )
        super()._init_link_fields()

    def _init_vert_fields(self):
        if self.n_verts > 0:
            geoms = self.geoms
            kernel_init_vert_fields(
                np.concatenate([np.full(geom.n_verts, geom.idx) for geom in geoms], dtype=gs.np_int),
                np.concatenate(
                    [np.arange(geom.verts_state_start, geom.verts_state_start + geom.n_verts) for geom in geoms],
                    dtype=gs.np_int,
                ),
                np.concatenate([geom.init_verts for geom in geoms], dtype=gs.np_float),
                np.concatenate([geom.init_faces + geom.vert_start for geom in geoms], dtype=gs.np_int),
                np.concatenate([geom.init_edges + geom.vert_start for geom in geoms], dtype=gs.np_int),
                np.concatenate([geom.init_normals for geom in geoms], dtype=gs.np_float),
                np.concatenate(
                    [np.full(geom.n_verts, geom.is_fixed and not geom.entity._batch_fixed_verts) for geom in geoms],
                    dtype=gs.np_bool,
                ),
                self.dyn_info,
                self.rigid_config,
            )

    def _init_geom_fields(self):
        if self.n_geoms == 0:
            return
        geoms = self.geoms
        geoms_center = []
        for geom in geoms:
            tmesh = geom.mesh.trimesh
            geoms_center.append(tmesh.center_mass if tmesh.is_watertight else np.mean(tmesh.vertices, axis=0))
        kernel_init_geom_fields(
            np.array([geom.link.idx for geom in geoms], dtype=gs.np_int),
            np.array([geom.vert_start for geom in geoms], dtype=gs.np_int),
            np.array([geom.face_start for geom in geoms], dtype=gs.np_int),
            np.array([geom.edge_start for geom in geoms], dtype=gs.np_int),
            np.array([geom.verts_state_start for geom in geoms], dtype=gs.np_int),
            np.array([geom.vert_end for geom in geoms], dtype=gs.np_int),
            np.array([geom.face_end for geom in geoms], dtype=gs.np_int),
            np.array([geom.edge_end for geom in geoms], dtype=gs.np_int),
            np.array([geom.init_pos for geom in geoms], dtype=gs.np_float),
            np.array(geoms_center, dtype=gs.np_float),
            np.array([geom.init_quat for geom in geoms], dtype=gs.np_float),
            np.array([geom.type for geom in geoms], dtype=gs.np_int),
            np.array([geom.desc.friction for geom in geoms], dtype=gs.np_float),
            np.array([geom.desc.friction_torsional for geom in geoms], dtype=gs.np_float),
            np.array([geom.desc.friction_rolling for geom in geoms], dtype=gs.np_float),
            np.array([geom.desc.sol_params for geom in geoms], dtype=gs.np_float),
            np.array([geom.data for geom in geoms], dtype=gs.np_float),
            np.array([geom.is_convex for geom in geoms], dtype=gs.np_bool),
            np.array([geom.needs_coup for geom in geoms], dtype=gs.np_int),
            np.array([geom.contype for geom in geoms], dtype=np.int32),
            np.array([geom.conaffinity for geom in geoms], dtype=np.int32),
            np.array([geom.coup_softness for geom in geoms], dtype=gs.np_float),
            np.array([geom.coup_friction for geom in geoms], dtype=gs.np_float),
            np.array([geom.coup_restitution for geom in geoms], dtype=gs.np_float),
            np.array([geom.is_fixed for geom in geoms], dtype=gs.np_bool),
            self.dyn_state,
            self.dyn_info,
            self.rigid_info,
            self.rigid_config,
        )

    def _init_entity_fields(self):
        if not self._entities:
            return
        entities = self._entities
        kernel_init_entity_fields(
            np.array([entity.dof_start for entity in entities], dtype=gs.np_int),
            np.array([entity.dof_end for entity in entities], dtype=gs.np_int),
            np.array([entity.link_start for entity in entities], dtype=gs.np_int),
            np.array([entity.link_end for entity in entities], dtype=gs.np_int),
            np.array([entity.geom_start for entity in entities], dtype=gs.np_int),
            np.array([entity.geom_end for entity in entities], dtype=gs.np_int),
            np.zeros(len(entities), dtype=gs.np_float),
            self.dyn_state,
            self.dyn_info,
            self.rigid_config,
        )

    def _resolve_collider_type(self, geom):
        collider_type = geom.entity.material.collider_type
        auto_collider_type = _AUTO_COLLIDER_TYPE_BY_GEOM_TYPE.get(geom.type, COLLIDER_TYPE.GRID)
        if collider_type == "auto":
            return auto_collider_type
        resolved_collider_type = _COLLIDER_TYPE_BY_NAME[collider_type]
        # An analytic field reads the primitive dimensions of the geom, which only the matching primitive holds.
        is_analytic = resolved_collider_type in _AUTO_COLLIDER_TYPE_BY_GEOM_TYPE.values()
        if is_analytic and resolved_collider_type != auto_collider_type:
            gs.raise_exception(
                f"Collider type '{collider_type}' requires a {collider_type} primitive, got geom type {geom.type}. "
                "Use 'sdf' for any other geometry."
            )
        return resolved_collider_type

    def _init_mochi(self):
        options = self._options
        links = self.links
        geoms = self.geoms

        # Equality constraints (connect, weld, joint couplings) are enforced as stiff penalties.
        self._equalities = [equality for entity in self._entities for equality in entity.equalities]
        dofs_entity_mass = np.zeros(self.n_dofs_total_, dtype=gs.np_float)
        for entity in self._entities:
            dofs_entity_mass[entity.dof_start : entity.dof_end] = sum(link.desc.mass for link in entity.links)
        for entity in self._soft_entities:
            dof_start = self.n_dofs + 3 * entity.v_start
            dofs_entity_mass[dof_start : dof_start + entity.n_dofs] = entity.mass

        skin_layers = {
            skin["contact_layer"]
            for entity in self._entities
            for skin in entity.skinned_meshes
            if skin["contact_layer"] is not None
        }
        self._layers = sorted(
            {entity.material.contact_layer for entity in (*self._entities, *self._soft_entities)} | skin_layers
        )
        n_layers = len(self._layers)
        self._layers_pair_enabled = np.ones((n_layers, n_layers), dtype=bool)
        self._entities_pair_enabled = np.ones((self.n_entities, self.n_entities), dtype=bool)
        self._soft_entities_pair_enabled = np.ones((self.n_soft_entities, self.n_soft_entities), dtype=bool)
        self._soft_rigid_entities_pair_enabled = np.ones((self.n_soft_entities, self.n_entities), dtype=bool)
        self._link_pair_overrides: dict[tuple[int, int], bool] = {}

        geoms_collider_type = np.array([self._resolve_collider_type(geom) for geom in geoms], dtype=gs.np_int)
        self._has_grid_colliders = bool((geoms_collider_type == COLLIDER_TYPE.GRID).any())
        geoms_contact_params = np.array(
            [
                (
                    geom.entity.material.penalty_coefficient,
                    geom.entity.material.penalty_smoothing_half_distance,
                    geom.entity.material.penalty_threshold,
                    geom.desc.friction,
                    geom.entity.material.friction_falloff_vel,
                    geom.entity.material.viscous_friction,
                    geom.entity.material.normal_viscous_damping,
                    geom.entity.material.max_alignment_normals,
                    geom.entity.material.alignment_smoothing_fraction,
                    float(geom.entity.material.prefer_elasto_plastic_friction),
                    geom.entity.material.presliding_displacement,
                )
                for geom in geoms
            ],
            dtype=gs.np_float,
        ).reshape((-1, 11))

        # Contact samples of every collision geom that is not an unbounded plane, gathered per link.
        samples_pos, samples_normal, samples_weight, samples_link_idx, samples_geom_idx = [], [], [], [], []
        links_sample_start = np.zeros(self.n_links, dtype=gs.np_int)
        links_sample_end = np.zeros(self.n_links, dtype=gs.np_int)
        links_samples_aabb_min = np.zeros((self.n_links, 3), dtype=gs.np_float)
        links_samples_aabb_max = np.zeros((self.n_links, 3), dtype=gs.np_float)
        if options.use_sleeping:
            # Contact quadrature may retain just one point. Sleep needs the entire collision geometry.
            sleep_min = np.zeros((self.n_links_, 3), dtype=gs.np_float)
            sleep_max = np.zeros_like(sleep_min)
        n_samples = 0
        for link in links:
            links_sample_start[link.idx] = n_samples
            for geom in link.geoms:
                if geom.type == gs.GEOM_TYPE.PLANE or not (geom.contype or geom.conaffinity):
                    continue
                if options.use_sleeping and len(geom.init_verts):
                    verts = gu.transform_by_trans_quat(geom.init_verts, geom.init_pos, geom.init_quat)
                    lo, hi = verts.min(axis=0), verts.max(axis=0)
                    if n_samples > links_sample_start[link.idx]:
                        lo = np.minimum(lo, sleep_min[link.idx])
                        hi = np.maximum(hi, sleep_max[link.idx])
                    sleep_min[link.idx], sleep_max[link.idx] = lo, hi
                pos, normal, weight = build_geom_samples(
                    geom,
                    options.boundary_element_type,
                    subsampling_density=geom.entity.material.boundary_subsampling_density,
                    subsampling_strategy=geom.entity.material.boundary_subsampling_strategy,
                )
                samples_pos.append(pos)
                samples_normal.append(normal)
                samples_weight.append(weight)
                samples_link_idx.append(np.full(len(weight), link.idx, dtype=gs.np_int))
                samples_geom_idx.append(np.full(len(weight), geom.idx, dtype=gs.np_int))
                n_samples += len(weight)
            links_sample_end[link.idx] = n_samples
        # Bounding boxes of the sample clouds, per link.
        if n_samples > 0:
            samples_pos = np.concatenate(samples_pos).astype(gs.np_float)
            samples_normal = np.concatenate(samples_normal).astype(gs.np_float)
            samples_weight = np.concatenate(samples_weight).astype(gs.np_float)
            samples_link_idx = np.concatenate(samples_link_idx)
            samples_geom_idx = np.concatenate(samples_geom_idx)
            for link in links:
                start, end = links_sample_start[link.idx], links_sample_end[link.idx]
                if end > start:
                    links_samples_aabb_min[link.idx] = samples_pos[start:end].min(axis=0)
                    links_samples_aabb_max[link.idx] = samples_pos[start:end].max(axis=0)
        else:
            samples_pos = np.zeros((0, 3), dtype=gs.np_float)
            samples_normal = np.zeros((0, 3), dtype=gs.np_float)
            samples_weight = np.zeros((0,), dtype=gs.np_float)
            samples_link_idx = np.zeros((0,), dtype=gs.np_int)
            samples_geom_idx = np.zeros((0,), dtype=gs.np_int)
        # Bounding-sphere hierarchy of every link's samples; the samples of a link are permuted so that the samples of
        # a leaf are contiguous.
        tree_arrays = [[] for _ in range(6)]
        links_tree_start = np.zeros(self.n_links, dtype=gs.np_int)
        links_tree_end = np.zeros(self.n_links, dtype=gs.np_int)
        n_tree_nodes = 0
        for link in links:
            start, end = links_sample_start[link.idx], links_sample_end[link.idx]
            links_tree_start[link.idx] = n_tree_nodes
            if end > start:
                order, centers, radii, first, count, escape, is_leaf = build_sample_tree(samples_pos[start:end])
                for arrays in (samples_pos, samples_normal, samples_weight, samples_link_idx, samples_geom_idx):
                    arrays[start:end] = arrays[start:end][order]
                for values, chunk in zip(
                    tree_arrays, (centers, radii, first + start, count, escape + n_tree_nodes, is_leaf)
                ):
                    values.append(chunk)
                n_tree_nodes += len(radii)
            links_tree_end[link.idx] = n_tree_nodes
        self._n_samples = n_samples
        self.n_samples_ = max(1, n_samples)
        self.n_tree_nodes_ = max(1, n_tree_nodes)

        n_collider_geoms = int((geoms_collider_type != COLLIDER_TYPE.NONE).sum())
        n_links_with_samples = int((links_sample_end > links_sample_start).sum())
        self._max_pairs = options.max_contact_pairs_per_env
        if self._max_pairs is None:
            self._max_pairs = max(1, n_links_with_samples * n_collider_geoms)
        self._max_hits = max(1, 2 * n_samples) if options.record_contacts else 1

        # The dense matrix is allocated for systems up to `dense_matrix_max_dofs`; an environment is solved directly,
        # island by island, when its largest island fits `dense_solver_max_dofs` (every island under "ldlt").
        has_dense = options.linear_solver != "pcg" and self.n_dofs_total <= options.dense_matrix_max_dofs
        if options.linear_solver == "ldlt" and not has_dense:
            gs.raise_exception(
                f"The system has {self.n_dofs_total} degrees of freedom, more than 'dense_matrix_max_dofs' "
                f"({options.dense_matrix_max_dofs}): increase it or use the 'pcg' linear solver."
            )
        self._dense_max_dofs = self.n_dofs_total if options.linear_solver == "ldlt" else options.dense_solver_max_dofs
        # GPU: fused tiled factorization and solve of the whole matrix when the factor fits in shared memory.
        cholesky_tile_size = 16 if (self.n_dofs_total <= 16 or 32 < self.n_dofs_total <= 48) else 32
        tiled_n_dofs = max(math.ceil(self.n_dofs_total / cholesky_tile_size), 1) * cholesky_tile_size
        use_tiled_cholesky = (
            has_dense
            and gs.backend != gs.cpu
            and self.n_dofs_total >= 16
            and tiled_n_dofs <= get_gpu_shared_tile_sizes(max_n_sizes=1)[-1]
        )
        self._n_pcg_iterations = options.n_pcg_iterations
        if self._n_pcg_iterations is None:
            self._n_pcg_iterations = min(max(1, self.n_dofs_total), 500)

        self._resolve_soft_collider_flags()
        self.mochi_config = MochiConfig(
            backend=gs.backend,
            para_level=self._resolve_para_level(),
            integrator=INTEGRATOR.BDF2 if options.integrator == "bdf2" else INTEGRATOR.BACKWARD_EULER,
            use_newton_euler_inertia=options.use_newton_euler_inertia,
            friction_model=FRICTION_MODEL.CINF if options.friction_model == "cinf" else FRICTION_MODEL.C1,
            linesearch_type={
                "none": LINESEARCH.NONE,
                "residual_norm": LINESEARCH.RESIDUAL_NORM,
                "armijo": LINESEARCH.ARMIJO,
                "wolfe_weak": LINESEARCH.WOLFE_WEAK,
                "wolfe_strong": LINESEARCH.WOLFE_STRONG,
            }[options.linesearch_type],
            linear_tolerance=(
                LINEAR_TOLERANCE.ADAPTIVE
                if options.linear_tolerance_strategy == "adaptive"
                else LINEAR_TOLERANCE.CONSTANT
            ),
            pcg_stopping_norm=(
                PCG_STOPPING_NORM.RESIDUAL_PER_ACTOR_WEIGHTED
                if options.pcg_stopping_norm == "residual_per_actor_weighted"
                else PCG_STOPPING_NORM.PRECONDITIONED_RESIDUAL
            ),
            use_fitted_friction_hessian=options.use_fitted_friction_hessian,
            friction_with_collider_normal=options.friction_with_collider_normal,
            fade_friction=options.fade_friction,
            implicit_normal_force_for_dissipation=options.implicit_normal_force_for_dissipation,
            has_dense=has_dense,
            use_tiled_cholesky=use_tiled_cholesky,
            cholesky_tile_size=cholesky_tile_size,
            tiled_n_dofs=tiled_n_dofs,
            has_grid_colliders=self._has_grid_colliders,
            record_contacts=options.record_contacts,
            batch_links_info=self._options.batch_links_info,
            has_soft=self.has_soft,
            has_tets=self.n_soft_elems > 0,
            has_pc_colliders=self._has_pc_colliders,
            has_rod_band=any(e.is_rod and not e.morph.is_closed_loop for e in self._soft_entities),
            has_soft_colliders=self._has_soft_colliders,
            tet_tree_levels=self.n_tet_levels,
            use_sleeping=options.use_sleeping,
            has_elasto_plastic_friction=self._has_elasto_plastic_friction,
            max_friction_anchors_per_sample=options.max_friction_anchors_per_sample,
            has_spherical_joints=self._has_spherical_joints,
            has_skinned=self._has_skinned,
            has_nested_soft=self._has_nested_soft,
            has_blended_skin=self._has_blended_skin,
            has_equalities=len(self._equalities) > 0,
            has_attachments=self.n_attachments > 0,
        )
        self.mochi_info = get_mochi_info(self)
        if options.use_sleeping:
            self.mochi_info.links.sleep_aabb_min.from_numpy(sleep_min)
            self.mochi_info.links.sleep_aabb_max.from_numpy(sleep_max)
        self._build_gravity(self.mochi_info.gravity)
        self.mochi_state = get_mochi_state(self, self._max_pairs, has_dense)
        self.mochi_state.all_envs.from_numpy(np.arange(self.n_envs_, dtype=gs.np_int))
        self.mochi_state.joint_anchors_valid.fill(False)
        self.mochi_state.qpos_joint_anchor.fill(0.0)
        self.contact_state = get_mochi_contact_state(self, self._max_pairs)
        if self._has_elasto_plastic_friction:
            self.contact_state.anchor_geom.fill(-1)
            self.contact_state.anchor_point.fill(0.0)
        self.eq_info = get_mochi_equalities_info(self._equalities)
        self.eq_state = get_mochi_equalities_state(self, len(self._equalities))

        kernel_init_mochi_fields(
            np.array([not link.is_fixed for link in links], dtype=gs.np_bool),
            np.array([link.entity.material.has_gravity for link in links], dtype=gs.np_bool),
            np.array([link.desc.mass for link in links], dtype=gs.np_float),
            np.array([link.desc.inertia for link in links], dtype=gs.np_float).reshape((-1, 3, 3)),
            links_sample_start,
            links_sample_end,
            links_samples_aabb_min,
            links_samples_aabb_max,
            geoms_collider_type,
            geoms_contact_params,
            samples_pos,
            samples_normal,
            samples_weight,
            samples_link_idx,
            samples_geom_idx,
            self._compute_links_pair_enabled(),
            dofs_entity_mass,
            self.mochi_info,
            self.rigid_config,
        )
        if self.n_links > 0:
            self.mochi_info.links.tree_start.from_numpy(links_tree_start)
            self.mochi_info.links.tree_end.from_numpy(links_tree_end)
        if n_tree_nodes > 0:
            tree_center, tree_radius, tree_first, tree_count, tree_escape, tree_is_leaf = (
                np.concatenate(values) for values in tree_arrays
            )
            self.mochi_info.samples.tree_center.from_numpy(tree_center)
            self.mochi_info.samples.tree_radius.from_numpy(tree_radius)
            self.mochi_info.samples.tree_first.from_numpy(tree_first)
            self.mochi_info.samples.tree_count.from_numpy(tree_count)
            self.mochi_info.samples.tree_escape.from_numpy(tree_escape)
            self.mochi_info.samples.tree_is_leaf.from_numpy(tree_is_leaf)

    def _init_soft(self):
        """Rest data, contact samples and material parameters of the deformable bodies."""
        options = self._options
        entities = self._soft_entities
        _B = self.n_envs_

        if self.has_soft:
            verts_rest = np.concatenate([entity.init_positions for entity in entities]).astype(gs.np_float)
            verts_entity_idx = np.concatenate(
                [np.full(entity.n_vertices, entity.idx_in_solver, dtype=gs.np_int) for entity in entities]
            )
            solids = [entity for entity in entities if not (entity.is_shell or entity.is_rod)]
            shells = [entity for entity in entities if entity.is_shell]
            rods = [entity for entity in entities if entity.is_rod]
            rod_elems_v = np.concatenate(
                [np.zeros((0, 2), dtype=gs.np_int)] + [entity.elems + entity.v_start for entity in rods]
            ).astype(gs.np_int)
            rod_elems_entity_idx = np.concatenate(
                [np.zeros((0,), dtype=gs.np_int)]
                + [np.full(entity.n_elements, entity.idx_in_solver, dtype=gs.np_int) for entity in rods]
            )
            rod_elems_axis_ref = np.concatenate(
                [np.zeros((0, 3), dtype=gs.np_float)] + [entity.rod_axes_ref for entity in rods]
            ).astype(gs.np_float)
            rod_stencils_v, rod_stencils_e = self._rod_stencils(rods)
            elems_v = np.concatenate(
                [np.zeros((0, 4), dtype=gs.np_int)] + [entity.elems + entity.v_start for entity in solids]
            ).astype(gs.np_int)
            elems_entity_idx = np.concatenate(
                [np.zeros((0,), dtype=gs.np_int)]
                + [np.full(entity.n_elements, entity.idx_in_solver, dtype=gs.np_int) for entity in solids]
            )
            shell_elems_v = np.concatenate(
                [np.zeros((0, 3), dtype=gs.np_int)] + [entity.elems + entity.v_start for entity in shells]
            ).astype(gs.np_int)
            shell_elems_hinge = np.concatenate(
                [np.zeros((0, 3), dtype=gs.np_int)] + [self._shell_hinges(entity) for entity in shells]
            ).astype(gs.np_int)
            shell_elems_entity_idx = np.concatenate(
                [np.zeros((0,), dtype=gs.np_int)]
                + [np.full(entity.n_elements, entity.idx_in_solver, dtype=gs.np_int) for entity in shells]
            )
            bary, ref_weights = TRIANGLE_QUADRATURES[options.boundary_element_type]
            samples_verts, samples_bary, samples_weight, samples_entity_idx = [], [], [], []
            skin_samples_idx, skin_samples_normal = [np.zeros((0,), dtype=gs.np_int)], [np.zeros((0, 3))]
            entities_sample_range = np.zeros((len(entities), 2), dtype=gs.np_int)
            n_samples = 0
            for entity in entities:
                if entity.is_rod:
                    verts, sample_bary, weight = self._rod_samples(entity)
                elif entity.contact_skin is not None:
                    verts, sample_bary, weight, normal_rest = build_skin_samples(
                        entity.contact_skin,
                        entity.init_positions,
                        entity.elems,
                        bary,
                        ref_weights,
                        subsampling_density=entity.material.boundary_subsampling_density,
                        subsampling_strategy=entity.material.boundary_subsampling_strategy,
                    )
                    skin_samples_idx.append(n_samples + np.arange(len(weight), dtype=gs.np_int))
                    skin_samples_normal.append(normal_rest)
                else:
                    verts, sample_bary, weight = build_soft_samples(
                        entity.init_positions,
                        entity.surface_triangles,
                        bary,
                        ref_weights,
                        subsampling_density=entity.material.boundary_subsampling_density,
                        subsampling_strategy=entity.material.boundary_subsampling_strategy,
                    )
                samples_verts.append(verts + entity.v_start)
                samples_bary.append(sample_bary)
                samples_weight.append(weight)
                samples_entity_idx.append(np.full(len(weight), entity.idx_in_solver, dtype=gs.np_int))
                entities_sample_range[entity.idx_in_solver] = (n_samples, n_samples + len(weight))
                n_samples += len(weight)
            samples_verts = np.concatenate(samples_verts).astype(gs.np_int)
            samples_bary = np.concatenate(samples_bary).astype(gs.np_float)
            samples_weight = np.concatenate(samples_weight).astype(gs.np_float)
            samples_entity_idx = np.concatenate(samples_entity_idx)
            skin_samples_idx = np.concatenate(skin_samples_idx)
            skin_samples_normal = np.concatenate(skin_samples_normal).astype(gs.np_float)
            if len(skin_samples_idx) == 0:
                samples_verts, samples_bary = samples_verts[:, :3].copy(), samples_bary[:, :3].copy()
            sdf_grids = [self._build_soft_sdf_grid(entity) for entity in entities]
            sdf_values = np.concatenate([grid["values"] for grid in sdf_grids]).astype(gs.np_float)
            sdf_starts = np.cumsum([0] + [len(grid["values"]) for grid in sdf_grids[:-1]])
            entities_params = np.array(
                [
                    [
                        entity.mass,
                        float(entity.nested_spec["has_gravity"] if entity.is_nested else entity.material.has_gravity),
                        *self._solid_material_params(entity),
                        entity.material.mass_damping,
                        entity.material.stiffness_damping,
                        entity.material.penalty_coefficient,
                        entity.material.penalty_smoothing_half_distance,
                        entity.material.penalty_threshold,
                        entity.material.friction,
                        entity.material.friction_falloff_vel,
                        entity.material.viscous_friction,
                        entity.material.normal_viscous_damping,
                        entity.material.max_alignment_normals,
                        entity.material.alignment_smoothing_fraction,
                        entity.v_start,
                        entity.v_end,
                        entities_sample_range[entity.idx_in_solver, 0],
                        entities_sample_range[entity.idx_in_solver, 1],
                        float(grid["collider_type"]),
                        float(sdf_start),
                        *grid["res"],
                        *grid["origin"],
                        *grid["cell"],
                        float(
                            SOFT_KIND_ROD if entity.is_rod else SOFT_KIND_SHELL if entity.is_shell else SOFT_KIND_SOLID
                        ),
                        *self._shell_material_params(entity),
                        *self._rod_material_params(entity),
                        *self._self_contact_params(entity),
                        float(entity.material.prefer_elasto_plastic_friction),
                        entity.material.presliding_displacement,
                    ]
                    for entity, grid, sdf_start in zip(entities, sdf_grids, sdf_starts)
                ],
                dtype=gs.np_float,
            ).reshape((-1, len(ENTITY_PARAMS)))
        else:
            verts_rest = np.zeros((0, 3), dtype=gs.np_float)
            verts_entity_idx = np.zeros((0,), dtype=gs.np_int)
            elems_v = np.zeros((0, 4), dtype=gs.np_int)
            elems_entity_idx = np.zeros((0,), dtype=gs.np_int)
            shell_elems_v = np.zeros((0, 3), dtype=gs.np_int)
            shell_elems_hinge = np.zeros((0, 3), dtype=gs.np_int)
            shell_elems_entity_idx = np.zeros((0,), dtype=gs.np_int)
            rod_elems_v = np.zeros((0, 2), dtype=gs.np_int)
            rod_elems_entity_idx = np.zeros((0,), dtype=gs.np_int)
            rod_elems_axis_ref = np.zeros((0, 3), dtype=gs.np_float)
            rod_stencils_v = np.zeros((0, 3), dtype=gs.np_int)
            rod_stencils_e = np.zeros((0, 2), dtype=gs.np_int)
            samples_verts = np.zeros((0, 3), dtype=gs.np_int)
            samples_bary = np.zeros((0, 3), dtype=gs.np_float)
            skin_samples_idx = np.zeros((0,), dtype=gs.np_int)
            skin_samples_normal = np.zeros((0, 3), dtype=gs.np_float)
            samples_weight = np.zeros((0,), dtype=gs.np_float)
            samples_entity_idx = np.zeros((0,), dtype=gs.np_int)
            entities_params = np.zeros((0, len(ENTITY_PARAMS)), dtype=gs.np_float)
            entities_sample_range = np.zeros((0, 2), dtype=gs.np_int)
            sdf_values = np.zeros((0,), dtype=gs.np_float)
            n_samples = 0
        self.n_soft_samples_ = max(1, n_samples)
        self.n_skin_samples = len(skin_samples_idx)
        self.n_skin_samples_ = max(1, self.n_skin_samples)
        self._max_samples_per_soft_entity = int(
            max(1, (entities_sample_range[:, 1] - entities_sample_range[:, 0]).max(initial=0))
        )

        n_collider_geoms = sum(1 for geom in self.geoms if self._resolve_collider_type(geom) != COLLIDER_TYPE.NONE)
        self._max_soft_pairs = options.max_contact_pairs_per_env
        if self._max_soft_pairs is None:
            self._max_soft_pairs = max(1, len(entities) * n_collider_geoms)
        self._max_soft_hits = max(1, options.max_soft_hits_per_sample * n_samples)
        self.n_soft_sdf_voxels_ = max(1, len(sdf_values))

        # Deformable colliders: the query list holds the rigid samples (dynamic links query the deformed tetrahedra
        # only) followed by the deformable samples (tetrahedra of other entities; spheres for point-cloud entities),
        # located through structures rebuilt at every assembly (the flags are resolved in `_init_mochi`).
        self._n_soft_queries = self.n_samples + n_samples
        self._max_sc_hits = (
            max(1, options.max_deformable_collider_hits_per_query * self._n_soft_queries)
            if self._has_soft_colliders
            else 1
        )
        # A deformable sample under self-contact sees the spheres of the opposing layer of its own body (up to
        # about a dozen within the contact range); only point-cloud entities query spheres.
        has_self_contact = any((e.is_shell or e.is_rod) and e.material.self_contact for e in entities)
        pc_hits_per_query = options.max_point_cloud_hits_per_query
        if pc_hits_per_query is None:
            pc_hits_per_query = 4 if has_self_contact else 2
        self._max_pc_hits = max(1, pc_hits_per_query * n_samples) if self._has_pc_colliders else 1
        bins_per_item = options.spatial_hash_bins_per_item
        # every item occupies up to eight entries (the cells its bounds overlap)
        self.n_pc_bins_ = _next_power_of_two(bins_per_item * 8 * self.n_soft_verts) if self._has_pc_colliders else 1
        band = self._rod_band_layout()
        self.n_band_rows_ = max(1, len(band.rows_dof))
        csr = self._soft_csr_layout(
            elems_v, shell_elems_v, shell_elems_hinge, rod_elems_v, rod_stencils_v, rod_stencils_e
        )
        self.n_soft_dofs_ = max(1, len(csr.start) - 1)
        self.n_csr_ = max(1, len(csr.col))
        self.soft_info = get_mochi_soft_info(self)
        self.soft_state = get_mochi_soft_state(
            self, self._max_soft_pairs, self._max_soft_hits, self._max_sc_hits, self._max_pc_hits
        )
        self.soft_info.dofs_band_row.from_numpy(band.dofs_row)
        if self._tet_tree is not None:
            self.soft_info.tet_tree_first.from_numpy(self._tet_tree.first)
            self.soft_info.tet_tree_count.from_numpy(self._tet_tree.count)
            self.soft_info.tet_tree_escape.from_numpy(self._tet_tree.escape)
            self.soft_info.tet_tree_is_leaf.from_numpy(self._tet_tree.is_leaf)
            self.soft_info.tet_tree_level_nodes.from_numpy(self._tet_tree.level_nodes)
            self.soft_info.tet_tree_level_start.from_numpy(self._tet_tree.level_start)
            self.soft_info.tet_tree_elems.from_numpy(self._tet_tree_elems)
        if len(csr.col) > 0:
            self.soft_info.csr_start.from_numpy(csr.start)
            self.soft_info.csr_col.from_numpy(csr.col)
            for field, table in (
                (self.soft_info.elems_csr_block, csr.elems_block),
                (self.soft_info.shell_csr_block, csr.shell_block),
                (self.soft_info.rod_elems_csr, csr.rod_elems),
                (self.soft_info.rod_stencils_csr, csr.rod_stencils),
            ):
                if len(table) > 0:
                    field.from_numpy(table)
        if len(band.rows_dof) > 0:
            self.soft_info.band_rows_dof.from_numpy(band.rows_dof)
            self.soft_info.band_rows_entity.from_numpy(band.rows_entity)
        if self.n_soft_entities > 0:
            self.soft_info.entities_band_start.from_numpy(band.band_start)
            self.soft_info.entities_band_n.from_numpy(band.band_n)
            self.soft_info.entities_rod_elem_start.from_numpy(band.rod_elem_start)
            self.soft_info.entities_rod_elem_end.from_numpy(band.rod_elem_end)
            self.soft_info.entities_rod_stencil_start.from_numpy(band.rod_stencil_start)
            self.soft_info.entities_rod_stencil_end.from_numpy(band.rod_stencil_end)
        kernel_init_soft_fields(
            verts_rest,
            verts_entity_idx,
            elems_v,
            elems_entity_idx,
            samples_verts,
            samples_bary,
            samples_weight,
            samples_entity_idx,
            skin_samples_idx,
            skin_samples_normal,
            entities_params,
            self._compute_soft_links_pair_enabled(),
            self._compute_soft_pair_enabled(),
            sdf_values,
            self.soft_info,
            self.soft_state,
            self.rigid_config,
        )
        if self.has_soft and self._has_elasto_plastic_friction:
            self.soft_state.anchor_geom.fill(-1)
            self.soft_state.anchor_point.fill(0.0)
        # A sample only queries the colliders it can hit: the tetrahedra of other entities, and, for point-cloud
        # entities only, the spheres of other point-cloud entities or of its own body under self-contact (mochi's
        # rule: point-cloud colliders only collide with each other, never with rigid bodies or solids).
        kinds = [self._soft_collider_kind(entity) for entity in entities]
        queries_tets = np.zeros((self.n_soft_entities_,), dtype=gs.np_int)
        queries_spheres = np.zeros((self.n_soft_entities_,), dtype=gs.np_int)
        for i, entity in enumerate(entities):
            others = [kind for j, kind in enumerate(kinds) if j != i]
            queries_tets[i] = int(any(kind == COLLIDER_TYPE.GRID for kind in others))
            queries_spheres[i] = int(
                kinds[i] == COLLIDER_TYPE.POINT_CLOUD
                and (
                    any(kind == COLLIDER_TYPE.POINT_CLOUD for kind in others)
                    or ((entity.is_shell or entity.is_rod) and entity.material.self_contact)
                )
            )
        self.soft_info.entities_queries_tets.from_numpy(queries_tets)
        self.soft_info.entities_queries_spheres.from_numpy(queries_spheres)
        if self.n_shell_elems > 0:
            self.soft_info.shell_elems_density.from_numpy(np.concatenate([entity.shell_density for entity in shells]))
            kernel_init_shell_fields(
                shell_elems_v, shell_elems_hinge, shell_elems_entity_idx, self.soft_info, self.rigid_config
            )
        if self.n_rod_elems > 0:
            kernel_init_rod_fields(
                rod_elems_v,
                rod_elems_entity_idx,
                rod_elems_axis_ref,
                rod_stencils_v,
                rod_stencils_e,
                self.soft_info,
                self.soft_state,
                self.rigid_config,
            )

        # Render geometry of the deformable surfaces. The render-vertex offsets are renormalized here because an
        # entity's visual geoms may have been replaced after later entities were added (`set_visual_mesh`).
        vvert_start, vface_start = 0, 0
        for entity in entities:
            entity._vvert_start, entity._vface_start = vvert_start, vface_start
            for vgeom in entity.vgeoms:
                vgeom._vvert_start, vgeom._vface_start = vvert_start, vface_start
                vvert_start += vgeom.n_vverts
                vface_start += vgeom.n_vfaces
        n_soft_vverts_ = max(1, self.n_soft_vverts)
        self._soft_vverts_render = V_VEC(3, dtype=qd.f32, shape=(n_soft_vverts_, _B))
        self._soft_vverts_vert_idx = V(dtype=gs.qd_int, shape=(n_soft_vverts_,))
        self._soft_vverts_elem = V(dtype=gs.qd_int, shape=(n_soft_vverts_,))
        self._soft_vverts_bary = V_VEC(4, dtype=gs.qd_float, shape=(n_soft_vverts_,))
        if self.n_soft_vverts > 0:
            # Global tetrahedron offset of every solid entity, in the concatenation order of the element tables.
            tet_start, n_tets = {}, 0
            for entity in entities:
                if not (entity.is_shell or entity.is_rod):
                    tet_start[entity.idx_in_solver] = n_tets
                    n_tets += entity.n_elements
            vert_idx, elems_idx, bary = [], [], []
            for entity in entities:
                for vgeom in entity.vgeoms:
                    if vgeom.elems_idx is not None:
                        vert_idx.append(np.zeros(vgeom.n_vverts, dtype=gs.np_int))
                        elems_idx.append(vgeom.elems_idx + tet_start[entity.idx_in_solver])
                        bary.append(vgeom.bary)
                    else:
                        vert_idx.append(vgeom.sim_verts_idx + entity.v_start)
                        elems_idx.append(np.full(vgeom.n_vverts, -1, dtype=gs.np_int))
                        bary.append(np.zeros((vgeom.n_vverts, 4), dtype=gs.np_float))
            kernel_soft_init_render(
                np.concatenate(vert_idx).astype(gs.np_int),
                np.concatenate(elems_idx).astype(gs.np_int),
                np.concatenate(bary).astype(gs.np_float),
                self._soft_vverts_vert_idx,
                self._soft_vverts_elem,
                self._soft_vverts_bary,
            )
        rods = [entity for entity in entities if entity.is_rod]
        self._n_rod_vverts = sum(entity.n_vverts for entity in rods)
        n_rod_vverts_ = max(1, self._n_rod_vverts)
        self._rod_vverts_vvert = V(dtype=gs.qd_int, shape=(n_rod_vverts_,))
        self._rod_vverts_node = V(dtype=gs.qd_int, shape=(n_rod_vverts_,))
        self._rod_vverts_elem = V(dtype=gs.qd_int, shape=(n_rod_vverts_,))
        self._rod_vverts_offset = V(dtype=gs.qd_vec2, shape=(n_rod_vverts_,))
        if self._n_rod_vverts > 0:
            rod_elem_start = {}
            n_rod_elems = 0
            for entity in rods:
                rod_elem_start[entity.idx_in_solver] = n_rod_elems
                n_rod_elems += entity.n_elements
            kernel_rod_init_render(
                np.concatenate(
                    [np.arange(entity.vvert_start, entity.vvert_start + entity.n_vverts) for entity in rods]
                ).astype(gs.np_int),
                np.concatenate([entity.rod_vverts_node + entity.v_start for entity in rods]).astype(gs.np_int),
                np.concatenate(
                    [entity.rod_vverts_elem + rod_elem_start[entity.idx_in_solver] for entity in rods]
                ).astype(gs.np_int),
                np.concatenate([entity.rod_vverts_offset for entity in rods]).astype(gs.np_float),
                self._rod_vverts_vvert,
                self._rod_vverts_node,
                self._rod_vverts_elem,
                self._rod_vverts_offset,
            )
        if self.n_attachments > 0:
            self._init_attachments(verts_rest)

    def _init_skinned(self):
        """Static bone-weight, posed-element, and contact-sample tables for articulated LBS skins (5a), nested soft
        actors (5b), and blended outer skins (5c).
        """
        options = self._options
        _B = self.n_envs_
        self._skinned_entries = []

        if not (self._has_nested_soft or self._has_skinned):
            self._n_skins = 0
            self._n_skin_verts = 0
            self._n_skin_bones = 0
            self._n_skin_samples = 0
            self._n_nested_bones = 0
            self._n_nested_posed_elems = 0
            self._max_skin_pairs = 1
            self._max_skin_hits = 1
            self._max_samples_per_skin = 1
            self.skinned_info = get_mochi_skinned_info(self)
            self.skinned_state = get_mochi_skinned_state(self)
            self._has_visual_only_skinned = False
            self._visual_skinned_dirty = False
            self._skinned_vverts_render = None
            return

        # Build-pose world link transforms (env 0) define the reference pose T_{l,0} for LBS.
        self._forward_kinematics(with_velocity=False)
        links_rest_pos = qd_to_numpy(self.dyn_state.links.pos)[:, 0].astype(gs.np_float)
        links_rest_quat = qd_to_numpy(self.dyn_state.links.quat)[:, 0].astype(gs.np_float)

        # ---- 5b: Nested soft actors ----
        soft_is_nested = np.zeros(self.n_soft_entities_, dtype=gs.np_bool)
        soft_parent_entity = np.full(self.n_soft_entities_, -1, dtype=gs.np_int)
        soft_stress_posed = np.zeros(self.n_soft_entities_, dtype=gs.np_bool)
        soft_inertia_posed = np.zeros(self.n_soft_entities_, dtype=gs.np_bool)
        soft_gravity_posed = np.zeros(self.n_soft_entities_, dtype=gs.np_bool)
        soft_has_stress = np.ones(self.n_soft_entities_, dtype=gs.np_bool)
        soft_has_inertia = np.ones(self.n_soft_entities_, dtype=gs.np_bool)
        soft_vert_bone_start = np.zeros(self.n_soft_verts_, dtype=gs.np_int)
        soft_vert_bone_end = np.zeros(self.n_soft_verts_, dtype=gs.np_int)
        soft_bone_links_list = []
        soft_bone_weights_list = []
        soft_bone_offset = 0
        elems_nested_idx = np.full(self.n_soft_elems_, -1, dtype=gs.np_int)
        nested_posed_elems_list = []
        fixed_groups_cache: dict[int, list[int]] = {}
        constrained_global_verts = []

        tet_offset = 0
        for entity in self._soft_entities:
            if entity.is_nested:
                i_e = entity.idx_in_solver
                spec = entity.nested_spec
                parent = spec["parent_entity"]
                if spec["stress_mode"] == "posed":
                    stress_posed = True
                elif spec["stress_mode"] == "unposed":
                    stress_posed = False
                else:
                    # "auto": unposed iff every bound link lies in one fixed/welded link group.
                    if parent.idx not in fixed_groups_cache:
                        fixed_groups_cache[parent.idx] = self._fixed_link_groups(parent)
                    groups = fixed_groups_cache[parent.idx]
                    bound_groups = {groups[int(g_l) - parent.link_start] for g_l in spec["bone_link"]}
                    stress_posed = len(bound_groups) > 1
                spec["resolved_stress_posed"] = stress_posed

                inertia_posed = spec["inertia_mode"] == "posed"
                gravity_posed = True
                soft_is_nested[i_e] = True
                soft_parent_entity[i_e] = parent.idx_local
                soft_stress_posed[i_e] = stress_posed
                soft_inertia_posed[i_e] = inertia_posed
                soft_gravity_posed[i_e] = gravity_posed
                soft_has_stress[i_e] = spec["has_stress"]
                soft_has_inertia[i_e] = spec["has_inertia"]

                soft_vert_bone_start[entity.v_start : entity.v_end] = soft_bone_offset + spec["bone_start"]
                soft_vert_bone_end[entity.v_start : entity.v_end] = soft_bone_offset + spec["bone_end"]
                soft_bone_links_list.append(spec["bone_link"])
                soft_bone_weights_list.append(spec["bone_weight"])
                soft_bone_offset += len(spec["bone_link"])

                if (spec["has_stress"] and stress_posed) or (spec["has_inertia"] and inertia_posed):
                    for local_el in range(entity.n_elements):
                        g_el = tet_offset + local_el
                        elems_nested_idx[g_el] = len(nested_posed_elems_list)
                        nested_posed_elems_list.append(g_el)
                constrained_global_verts.append(entity.v_start + spec["constrained_verts"])

            if not (entity.is_shell or entity.is_rod):
                tet_offset += entity.n_elements

        self._n_nested_bones = soft_bone_offset
        self._n_nested_posed_elems = len(nested_posed_elems_list)
        if constrained_global_verts:
            all_cv = np.concatenate(constrained_global_verts)
            verts_fixed = qd_to_numpy(self.soft_state.verts_is_fixed, copy=True)
            verts_fixed[all_cv, :] = True
            self.soft_state.verts_is_fixed.from_numpy(verts_fixed)

        # ---- 5a & 5c: Articulated LBS & blended outer skins ----
        bary_q, ref_weights_q = TRIANGLE_QUADRATURES[options.boundary_element_type]
        skin_verts_list, skin_verts_skin_list = [], []
        skin_vert_bone_start_list, skin_vert_bone_end_list = [], []
        skin_bone_links_list, skin_bone_weights_list = [], []
        skin_blend_soft_vert_list, skin_blend_weight_list = [], []
        skin_samples_verts_list, skin_samples_bary_list = [], []
        skin_samples_weight_list, skin_samples_skin_list = [], []

        skins_parent_entity = []
        skins_vert_start, skins_vert_end = [], []
        skins_sample_start, skins_sample_end = [], []
        skins_enable_collision, skins_has_blending = [], []
        skins_param_rows = []
        skin_overrides = []

        skin_vert_offset = 0
        skin_bone_offset = 0
        skin_sample_offset = 0
        max_samples_per_skin = 1

        for entity in self._entities:
            mat = entity.material
            for local_idx, skin in enumerate(entity.skinned_meshes):
                i_sk = len(self._skinned_entries)
                verts = skin["verts"]
                faces = skin["faces"]
                n_v = len(verts)
                v_start = skin_vert_offset
                v_end = v_start + n_v
                skin_vert_offset = v_end

                skin_verts_list.append(verts)
                skin_verts_skin_list.append(np.full(n_v, i_sk, dtype=gs.np_int))
                skin_vert_bone_start_list.append(skin_bone_offset + skin["bone_start"])
                skin_vert_bone_end_list.append(skin_bone_offset + skin["bone_end"])
                skin_bone_links_list.append(skin["bone_link"])
                skin_bone_weights_list.append(skin["bone_weight"])
                skin_bone_offset += len(skin["bone_link"])

                blend_sv = np.full(n_v, -1, dtype=gs.np_int)
                blend_w = np.zeros(n_v, dtype=gs.np_float)
                blend = skin["blend"]
                if blend is not None:
                    soft_list = blend["soft_entities"]
                    be = blend["soft_entity_idx"]
                    bv = blend["soft_verts"]
                    bw = blend["weights"]
                    for i_v in range(n_v):
                        if bw[i_v] > 0.0:
                            blend_sv[i_v] = soft_list[int(be[i_v])].v_start + int(bv[i_v])
                            blend_w[i_v] = bw[i_v]
                skin_blend_soft_vert_list.append(blend_sv)
                skin_blend_weight_list.append(blend_w)

                cp = skin["contact_params"]
                sub_density = cp.get("boundary_subsampling_density", mat.boundary_subsampling_density)
                sub_strategy = cp.get("boundary_subsampling_strategy", mat.boundary_subsampling_strategy)

                s_start = skin_sample_offset
                if skin["enable_collision"] and len(faces) > 0:
                    s_verts, s_bary, s_weight = build_soft_samples(
                        verts,
                        faces,
                        bary_q,
                        ref_weights_q,
                        subsampling_density=sub_density,
                        subsampling_strategy=sub_strategy,
                    )
                    n_s = len(s_weight)
                    if n_s > 0:
                        skin_samples_verts_list.append(s_verts[:, :3].astype(gs.np_int) + v_start)
                        skin_samples_bary_list.append(s_bary[:, :3].astype(gs.np_float))
                        skin_samples_weight_list.append(s_weight.astype(gs.np_float))
                        skin_samples_skin_list.append(np.full(n_s, i_sk, dtype=gs.np_int))
                        skin_sample_offset += n_s
                        max_samples_per_skin = max(max_samples_per_skin, n_s)
                s_end = skin_sample_offset

                skins_parent_entity.append(entity.idx_local)
                skins_vert_start.append(v_start)
                skins_vert_end.append(v_end)
                skins_sample_start.append(s_start)
                skins_sample_end.append(s_end)
                effective_enable_collision = bool(skin["enable_collision"] and s_end > s_start)
                skins_enable_collision.append(effective_enable_collision)
                skins_has_blending.append(blend is not None)
                skin_overrides.append(
                    tuple(
                        key in cp
                        for key in (
                            "penalty_threshold",
                            "penalty_smoothing_half_distance",
                            "max_alignment_normals",
                            "alignment_smoothing_fraction",
                        )
                    )
                )
                skins_param_rows.append(
                    (
                        cp.get("penalty_coefficient", mat.penalty_coefficient),
                        cp.get("penalty_smoothing_half_distance", mat.penalty_smoothing_half_distance),
                        cp.get("penalty_threshold", mat.penalty_threshold),
                        cp.get("friction", mat.friction),
                        cp.get("friction_falloff_vel", mat.friction_falloff_vel),
                        cp.get("viscous_friction", mat.viscous_friction),
                        cp.get("normal_viscous_damping", mat.normal_viscous_damping),
                        cp.get("max_alignment_normals", mat.max_alignment_normals),
                        cp.get("alignment_smoothing_fraction", mat.alignment_smoothing_fraction),
                        bool(cp.get("prefer_elasto_plastic_friction", mat.prefer_elasto_plastic_friction)),
                        cp.get("presliding_displacement", mat.presliding_displacement),
                    )
                )
                self._skinned_entries.append(
                    {
                        "entity": entity,
                        "local_idx": local_idx,
                        "v_start": v_start,
                        "v_end": v_end,
                        "faces": faces,
                        "surface": skin["surface"],
                        "uvs": skin["uvs"],
                        "enable_collision": effective_enable_collision,
                        "visible": skin["visible"],
                        "contact_layer": skin["contact_layer"]
                        if skin["contact_layer"] is not None
                        else mat.contact_layer,
                    }
                )

        self._n_skins = len(self._skinned_entries)
        self._n_skin_verts = skin_vert_offset
        self._n_skin_bones = skin_bone_offset
        self._n_skin_samples = skin_sample_offset
        self._max_samples_per_skin = max_samples_per_skin

        n_collider_geoms = sum(1 for geom in self.geoms if self._resolve_collider_type(geom) != COLLIDER_TYPE.NONE)
        self._max_skin_pairs = options.max_contact_pairs_per_env
        if self._max_skin_pairs is None:
            self._max_skin_pairs = max(1, self._n_skins * n_collider_geoms)
        self._max_skin_hits = max(1, options.max_soft_hits_per_sample * self._n_skin_samples)

        self.skinned_info = get_mochi_skinned_info(self)
        self.skinned_state = get_mochi_skinned_state(self)

        if self.n_links > 0:
            self.skinned_info.links_rest_pos.from_numpy(links_rest_pos)
            self.skinned_info.links_rest_quat.from_numpy(links_rest_quat)

        if self._has_nested_soft:
            self.skinned_info.soft_is_nested.from_numpy(soft_is_nested)
            self.skinned_info.soft_parent_entity.from_numpy(soft_parent_entity)
            self.skinned_info.soft_stress_posed.from_numpy(soft_stress_posed)
            self.skinned_info.soft_inertia_posed.from_numpy(soft_inertia_posed)
            self.skinned_info.soft_gravity_posed.from_numpy(soft_gravity_posed)
            self.skinned_info.soft_has_stress.from_numpy(soft_has_stress)
            self.skinned_info.soft_has_inertia.from_numpy(soft_has_inertia)
            self.skinned_info.soft_vert_bone_start.from_numpy(soft_vert_bone_start)
            self.skinned_info.soft_vert_bone_end.from_numpy(soft_vert_bone_end)
            if soft_bone_links_list:
                self.skinned_info.soft_bone_link.from_numpy(np.concatenate(soft_bone_links_list).astype(gs.np_int))
                self.skinned_info.soft_bone_weight.from_numpy(
                    np.concatenate(soft_bone_weights_list).astype(gs.np_float)
                )
            self.skinned_info.elems_nested_idx.from_numpy(elems_nested_idx)
            if nested_posed_elems_list:
                self.skinned_info.nested_posed_elems.from_numpy(np.asarray(nested_posed_elems_list, dtype=gs.np_int))

        if self._has_skinned:
            self.skinned_info.skins_parent_entity.from_numpy(np.asarray(skins_parent_entity, dtype=gs.np_int))
            self.skinned_info.skins_vert_start.from_numpy(np.asarray(skins_vert_start, dtype=gs.np_int))
            self.skinned_info.skins_vert_end.from_numpy(np.asarray(skins_vert_end, dtype=gs.np_int))
            self.skinned_info.skins_sample_start.from_numpy(np.asarray(skins_sample_start, dtype=gs.np_int))
            self.skinned_info.skins_sample_end.from_numpy(np.asarray(skins_sample_end, dtype=gs.np_int))
            self.skinned_info.skins_enable_collision.from_numpy(np.asarray(skins_enable_collision, dtype=gs.np_bool))
            self.skinned_info.skins_has_blending.from_numpy(np.asarray(skins_has_blending, dtype=gs.np_bool))
            self.skinned_info.skins_contact_override.from_numpy(np.asarray(skin_overrides, dtype=gs.np_bool))
            self.skinned_info.skins_penalty_coefficient.from_numpy(
                np.asarray([r[0] for r in skins_param_rows], dtype=gs.np_float)
            )
            self.skinned_info.skins_penalty_smoothing_half_distance.from_numpy(
                np.asarray([r[1] for r in skins_param_rows], dtype=gs.np_float)
            )
            self.skinned_info.skins_penalty_threshold.from_numpy(
                np.asarray([r[2] for r in skins_param_rows], dtype=gs.np_float)
            )
            self.skinned_info.skins_friction.from_numpy(np.asarray([r[3] for r in skins_param_rows], dtype=gs.np_float))
            self.skinned_info.skins_friction_falloff_vel.from_numpy(
                np.asarray([r[4] for r in skins_param_rows], dtype=gs.np_float)
            )
            self.skinned_info.skins_viscous_friction.from_numpy(
                np.asarray([r[5] for r in skins_param_rows], dtype=gs.np_float)
            )
            self.skinned_info.skins_normal_viscous_damping.from_numpy(
                np.asarray([r[6] for r in skins_param_rows], dtype=gs.np_float)
            )
            self.skinned_info.skins_max_alignment_normals.from_numpy(
                np.asarray([r[7] for r in skins_param_rows], dtype=gs.np_float)
            )
            self.skinned_info.skins_alignment_smoothing_fraction.from_numpy(
                np.asarray([r[8] for r in skins_param_rows], dtype=gs.np_float)
            )
            self.skinned_info.skins_prefer_elasto_plastic_friction.from_numpy(
                np.asarray([r[9] for r in skins_param_rows], dtype=gs.np_bool)
            )
            self.skinned_info.skins_presliding_displacement.from_numpy(
                np.asarray([r[10] for r in skins_param_rows], dtype=gs.np_float)
            )
            self.skinned_info.skins_links_pair_enabled.from_numpy(self._compute_skins_links_pair_enabled())

            self.skinned_info.skin_verts_rest.from_numpy(np.concatenate(skin_verts_list).astype(gs.np_float))
            self.skinned_info.skin_verts_skin_idx.from_numpy(np.concatenate(skin_verts_skin_list).astype(gs.np_int))
            self.skinned_info.skin_verts_bone_start.from_numpy(
                np.concatenate(skin_vert_bone_start_list).astype(gs.np_int)
            )
            self.skinned_info.skin_verts_bone_end.from_numpy(np.concatenate(skin_vert_bone_end_list).astype(gs.np_int))
            self.skinned_info.skin_bone_link.from_numpy(np.concatenate(skin_bone_links_list).astype(gs.np_int))
            self.skinned_info.skin_bone_weight.from_numpy(np.concatenate(skin_bone_weights_list).astype(gs.np_float))
            self.skinned_info.skin_verts_blend_soft_vert.from_numpy(
                np.concatenate(skin_blend_soft_vert_list).astype(gs.np_int)
            )
            self.skinned_info.skin_verts_blend_weight.from_numpy(
                np.concatenate(skin_blend_weight_list).astype(gs.np_float)
            )
            if skin_samples_verts_list:
                self.skinned_info.skin_samples_verts.from_numpy(
                    np.concatenate(skin_samples_verts_list).astype(gs.np_int)
                )
                self.skinned_info.skin_samples_bary.from_numpy(
                    np.concatenate(skin_samples_bary_list).astype(gs.np_float)
                )
                self.skinned_info.skin_samples_weight.from_numpy(
                    np.concatenate(skin_samples_weight_list).astype(gs.np_float)
                )
                self.skinned_info.skin_samples_skin_idx.from_numpy(
                    np.concatenate(skin_samples_skin_list).astype(gs.np_int)
                )
            if self._has_elasto_plastic_friction:
                self.skinned_state.skin_anchor_geom.fill(-1)
                self.skinned_state.skin_anchor_point.fill(0.0)
            self._has_visual_only_skinned = any(not entry["enable_collision"] for entry in self._skinned_entries)
            self._visual_skinned_dirty = False
            has_visible_skinned = any(entry["visible"] for entry in self._skinned_entries)
            self._skinned_vverts_render = (
                V_VEC(3, dtype=qd.f32, shape=(max(1, self._n_skin_verts), _B)) if has_visible_skinned else None
            )
        else:
            self._has_visual_only_skinned = False
            self._visual_skinned_dirty = False
            self._skinned_vverts_render = None

    @staticmethod
    def _shell_hinges(entity):
        """Opposite vertex (global index) of the neighboring triangle across each edge of every shell triangle, -1
        across a boundary edge. Edge e is the edge opposite the local vertex e.
        """
        faces = np.asarray(entity.elems, dtype=np.int64)
        edge_to_faces = {}
        for i_f, face in enumerate(faces):
            for e in range(3):
                key = tuple(sorted((int(face[(e + 1) % 3]), int(face[(e + 2) % 3]))))
                edge_to_faces.setdefault(key, []).append(i_f)
        hinges = np.full((len(faces), 3), -1, dtype=gs.np_int)
        for i_f, face in enumerate(faces):
            for e in range(3):
                key = tuple(sorted((int(face[(e + 1) % 3]), int(face[(e + 2) % 3]))))
                for j_f in edge_to_faces[key]:
                    if j_f != i_f:
                        other = [int(v) for v in faces[j_f] if int(v) not in key]
                        hinges[i_f, e] = other[0] + entity.v_start
                        break
        return hinges

    @staticmethod
    def _rod_samples(entity):
        """Centerline contact samples of a rod: 3-point Gauss-Legendre quadrature of every segment, weighted by the rest
        segment length, in the four-vertex layout of `build_soft_samples`: (v0, v1, v1, v1) with weights
        (1 - s, s, 0, 0).
        """
        elems = np.asarray(entity.elems, dtype=gs.np_int)
        lengths = np.linalg.norm(entity.init_positions[elems[:, 1]] - entity.init_positions[elems[:, 0]], axis=1)
        points = np.array([0.5 * (1.0 - np.sqrt(0.6)), 0.5, 0.5 * (1.0 + np.sqrt(0.6))])
        weights = np.array([2.5 / 9.0, 4.0 / 9.0, 2.5 / 9.0])
        verts = np.repeat(np.stack([elems[:, 0], elems[:, 1], elems[:, 1], elems[:, 1]], axis=-1), 3, axis=0)
        bary = np.tile(np.stack([1.0 - points, points, np.zeros(3), np.zeros(3)], axis=-1), (len(elems), 1))
        sample_weights = (weights[None, :] * lengths[:, None]).reshape((-1,))
        return verts, bary, sample_weights

    def _init_attachments(self, verts_rest):
        """Static tables of the rigid-deformable attachments, with the anchors expressed in the link frames of the
        build pose so that every attachment starts at zero violation.
        """
        # The link poses of the build configuration (the deformable rest state is already in world coordinates).
        self._forward_kinematics(with_velocity=False)
        att_vert, att_link, att_is_dynamic, att_stiffness, att_damping = [], [], [], [], []
        for entity in self._soft_entities:
            for att in entity.attachments:
                verts_idx = np.asarray(att["verts_idx"], dtype=gs.np_int)
                link = att["link"]
                if not (0 <= link.idx < self.n_links):
                    gs.raise_exception(f"Attachment link '{link.name}' is not simulated by this solver.")
                att_vert.append(verts_idx + entity.v_start)
                att_link.append(np.full(len(verts_idx), link.idx, dtype=gs.np_int))
                att_is_dynamic.append(np.full(len(verts_idx), 0 if link.is_fixed else 1, dtype=gs.np_int))
                att_stiffness.append(np.full(len(verts_idx), att["stiffness"], dtype=gs.np_float))
                att_damping.append(np.full(len(verts_idx), att["damping"], dtype=gs.np_float))
        att_vert = np.concatenate(att_vert)
        att_link = np.concatenate(att_link)
        links_pos = qd_to_numpy(self.dyn_state.links.pos, row_mask=0, col_mask=att_link, keepdim=False, transpose=True)
        links_quat = qd_to_numpy(
            self.dyn_state.links.quat, row_mask=0, col_mask=att_link, keepdim=False, transpose=True
        )
        pos_local = gu.inv_transform_by_trans_quat(verts_rest[att_vert], links_pos, links_quat)
        self.soft_info.att_vert.from_numpy(att_vert.astype(gs.np_int))
        self.soft_info.att_link.from_numpy(att_link)
        self.soft_info.att_link_is_dynamic.from_numpy(np.concatenate(att_is_dynamic))
        self.soft_info.att_pos_local.from_numpy(pos_local.astype(gs.np_float))
        self.soft_info.att_stiffness.from_numpy(np.concatenate(att_stiffness))
        self.soft_info.att_damping.from_numpy(np.concatenate(att_damping))

    def _soft_csr_layout(self, elems_v, shell_elems_v, shell_elems_hinge, rod_elems_v, rod_stencils_v, rod_stencils_e):
        """Scalar CSR sparsity of the deformable Hessian (local dofs: 3 i_v + k for the vertices, then one twist dof
        per rod segment) and, for every element kind, the CSR index of each entry of the element block.
        """
        n_dofs = 3 * self.n_soft_verts + self.n_rod_elems

        def vertex_dofs(verts):
            return (3 * verts[..., None] + np.arange(3)).reshape(len(verts), 3 * verts.shape[1])

        def element_dofs():
            yield "elems", vertex_dofs(elems_v.astype(np.int64))
            nodes = np.concatenate([shell_elems_v, shell_elems_hinge], axis=1).astype(np.int64)
            dofs = vertex_dofs(nodes)
            dofs[np.repeat(nodes < 0, 3, axis=1)] = -1
            yield "shell", dofs
            yield "rod_elems", vertex_dofs(rod_elems_v.astype(np.int64))
            v, e = rod_stencils_v.astype(np.int64), rod_stencils_e.astype(np.int64)
            dofs = np.empty((len(v), 11), dtype=np.int64)
            for a in range(3):
                dofs[:, 4 * a : 4 * a + 3] = 3 * v[:, a : a + 1] + np.arange(3)
            dofs[:, 3] = 3 * self.n_soft_verts + e[:, 0]
            dofs[:, 7] = 3 * self.n_soft_verts + e[:, 1]
            yield "rod_stencils", dofs

        # diagonal of every dof, and the whole 3x3 block of every vertex so that its three rows share one column
        # sequence (the matvec walks it once per vertex)
        keys = [np.arange(n_dofs, dtype=np.int64) * (n_dofs + 1)]
        if self.n_soft_verts > 0:
            v_dofs = 3 * np.arange(self.n_soft_verts, dtype=np.int64)[:, None] + np.arange(3)
            keys.append((v_dofs[:, :, None] * n_dofs + v_dofs[:, None, :]).ravel())
        blocks = {}
        for name, dofs in element_dofs():
            rows = np.repeat(dofs[:, :, None], dofs.shape[1], axis=2)
            cols = np.repeat(dofs[:, None, :], dofs.shape[1], axis=1)
            valid = (rows >= 0) & (cols >= 0)
            block_keys = np.where(valid, rows * n_dofs + cols, -1)
            blocks[name] = (block_keys, valid)
            keys.append(block_keys[valid])
        unique_keys = np.unique(np.concatenate(keys))
        start = np.searchsorted(unique_keys // n_dofs, np.arange(n_dofs + 1))
        col = unique_keys % n_dofs
        if self.n_soft_verts > 0:
            # the three rows of a vertex must hold the same columns in the same order
            lengths = np.diff(start)[: 3 * self.n_soft_verts].reshape(-1, 3)
            assert (lengths[:, 1:] == lengths[:, :1]).all(), "vertex rows with different lengths"
            n_cols = lengths[:, 0]
            entries_offset = np.arange(n_cols.sum()) - np.repeat(np.cumsum(n_cols) - n_cols, n_cols)
            entries_first = np.repeat(start[0 : 3 * self.n_soft_verts : 3], n_cols) + entries_offset
            for k in (1, 2):
                entries_row = np.repeat(start[k : 3 * self.n_soft_verts : 3], n_cols) + entries_offset
                assert (col[entries_first] == col[entries_row]).all(), "vertex rows with different columns"
        tables = {}
        for name, (block_keys, valid) in blocks.items():
            index = np.searchsorted(unique_keys, np.where(valid, block_keys, 0))
            n_block = block_keys.shape[1] * block_keys.shape[2]
            tables[name] = np.where(valid, index, -1).reshape(len(block_keys), n_block)
        # Tetrahedra and shells scatter per 3x3 vertex block: the position of the block's first column in the shared
        # column sequence of the row vertex (the scalar index is csr_start[3 f + r] + position + c).
        for name, n_nodes in (("elems", 4), ("shell", 6)):
            table = tables[name].reshape(-1, 3 * n_nodes, 3 * n_nodes)
            first = table[:, ::3, ::3]  # entry (3 f, 3 g) of every block
            row_dof = np.where(first >= 0, unique_keys[np.maximum(first, 0)] // n_dofs, 0)
            position = np.where(first >= 0, first - start[row_dof], -1)
            tables[f"{name}_block"] = position.reshape(len(table), n_nodes * n_nodes)
        return SoftCSRLayout(
            start=start.astype(gs.np_int),
            col=col.astype(gs.np_int),
            **{name: table.astype(gs.np_int) for name, table in tables.items()},
        )

    def _rod_band_layout(self):
        """Node-interleaved ordering [x_0, theta_0, x_1, theta_1, ..., x_(n-1)] of every open rod's degrees of freedom
        (band rows), the inverse map for all degrees of freedom, and the rod element / stencil ranges per entity.
        """
        n_entities = self.n_soft_entities
        dofs_row = np.full(self.n_dofs_total_, -1, dtype=gs.np_int)
        rows_dof = []
        rows_entity = []
        band_start, band_n, rod_elem_start, rod_elem_end, rod_stencil_start, rod_stencil_end = np.zeros(
            (6, max(1, n_entities)), dtype=gs.np_int
        )
        elem_offset, stencil_offset = 0, 0
        for entity in self._soft_entities:
            if not entity.is_rod:
                continue
            i_e = entity.idx_in_solver
            n_nodes, n_elems = entity.n_vertices, entity.n_elements
            n_stencils = n_nodes if entity.morph.is_closed_loop else n_nodes - 2
            rod_elem_start[i_e], rod_elem_end[i_e] = elem_offset, elem_offset + n_elems
            rod_stencil_start[i_e], rod_stencil_end[i_e] = stencil_offset, stencil_offset + n_stencils
            if not entity.morph.is_closed_loop:
                band_start[i_e] = len(rows_dof)
                for i_n in range(n_nodes):
                    for k in range(3):
                        rows_dof.append(self.n_dofs + 3 * (entity.v_start + i_n) + k)
                    if i_n < n_elems:
                        rows_dof.append(self.n_dofs + 3 * self.n_soft_verts + elem_offset + i_n)
                band_n[i_e] = len(rows_dof) - band_start[i_e]
                rows_entity.extend([i_e] * band_n[i_e])
            elem_offset += n_elems
            stencil_offset += n_stencils
        rows_dof = np.array(rows_dof, dtype=gs.np_int)
        dofs_row[rows_dof] = np.arange(len(rows_dof), dtype=gs.np_int)
        return RodBandLayout(
            dofs_row=dofs_row,
            rows_dof=rows_dof,
            rows_entity=np.array(rows_entity, dtype=gs.np_int),
            band_start=band_start,
            band_n=band_n,
            rod_elem_start=rod_elem_start,
            rod_elem_end=rod_elem_end,
            rod_stencil_start=rod_stencil_start,
            rod_stencil_end=rod_stencil_end,
        )

    @staticmethod
    def _rod_stencils(rods):
        """Interior-node stencils of the rods: the three vertices and the two segments meeting at the node."""
        stencils_v, stencils_e = [], []
        elem_start = 0
        for entity in rods:
            n_nodes = entity.n_vertices
            n_elems = entity.n_elements
            nodes = range(n_nodes) if entity.morph.is_closed_loop else range(1, n_nodes - 1)
            for i_n in nodes:
                stencils_v.append(
                    [
                        (i_n - 1) % n_nodes + entity.v_start,
                        i_n + entity.v_start,
                        (i_n + 1) % n_nodes + entity.v_start,
                    ]
                )
                stencils_e.append([(i_n - 1) % n_elems + elem_start, i_n % n_elems + elem_start])
            elem_start += n_elems
        return (
            np.array(stencils_v, dtype=gs.np_int).reshape((-1, 3)),
            np.array(stencils_e, dtype=gs.np_int).reshape((-1, 2)),
        )

    @staticmethod
    def _rod_material_params(entity):
        """(axial stiffness, torsional stiffness, linear rotational inertia, axial collapse barrier stiffness) columns
        of a rod, zeros otherwise.
        """
        if entity.is_rod:
            params = entity.material.resolve(entity.rod_radius)
            axial = params["axial_stiffness"]
            return (
                axial,
                params["torsional_stiffness"],
                params["linear_rotational_inertia"],
                entity.material.axial_collapse_barrier_scale * axial,
            )
        return (0.0, 0.0, 0.0, 0.0)

    def _island_nodes(self):
        """Island node of every link and of every degree of freedom: the rigid entities first (all links of an
        articulation share one node), then the deformable entities.
        """
        rigid_node = {entity.idx: i for i, entity in enumerate(self._entities)}
        links_node = np.array([rigid_node[link.entity.idx] for link in self.links], dtype=gs.np_int)
        dofs_node = np.zeros(self.n_dofs_total_, dtype=gs.np_int)
        for link in self.links:
            dofs_node[link.dof_start : link.dof_end] = rigid_node[link.entity.idx]
        n_rigid = len(self._entities)
        offset = self.n_dofs
        for i_e, entity in enumerate(self._soft_entities):
            dofs_node[offset : offset + 3 * entity.n_vertices] = n_rigid + i_e
            offset += 3 * entity.n_vertices
        for i_e, entity in enumerate(self._soft_entities):
            if entity.is_rod:
                dofs_node[offset : offset + len(entity.elems)] = n_rigid + i_e
                offset += len(entity.elems)
        return links_node, dofs_node

    @staticmethod
    def _self_contact_params(entity):
        """(self-contact flag, rest-configuration exclusion ratio) columns of a point-cloud collider."""
        if entity.is_shell or entity.is_rod:
            return (float(entity.material.self_contact), entity.material.self_contact_exclusion_ratio)
        return (0.0, 1.5)

    @staticmethod
    def _solid_material_params(entity):
        """(model, mu, lambda, density) columns: the elastic model of a solid, the areal density of a shell, the linear
        density of a rod.
        """
        material = entity.material
        if entity.is_rod:
            return (0.0, 0.0, 0.0, material.resolve(entity.rod_radius)["linear_density"])
        if entity.is_shell:
            return (0.0, 0.0, 0.0, material.areal_density)
        return (float(ELASTIC_MODEL_BY_NAME[material.model]), material.mu, material.lam, material.rho)

    @staticmethod
    def _shell_material_params(entity):
        """(membrane mu, membrane lambda, bending alpha, bending beta, collapse barrier stiffness, strain stiffening
        stiffness, collider radius) of a shell; a rod stores its two flexural stiffnesses in the first two columns and
        its radius in the last.
        """
        material = entity.material
        if entity.is_rod:
            params = material.resolve(entity.rod_radius)
            return (params["flexural_stiffness"], params["flexural_stiffness"], 0.0, 0.0, 0.0, 0.0, entity.rod_radius)
        if entity.is_shell:
            membrane_mu, membrane_lambda, bending_alpha, bending_beta = material.stiffness
            return (
                membrane_mu,
                membrane_lambda,
                bending_alpha,
                bending_beta,
                2.0 * material.membrane_collapse_barrier_scale * membrane_mu,
                material.membrane_strain_stiffening_scale * membrane_mu,
                material.collider_radius,
            )
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def _build_soft_sdf_grid(self, entity):
        """Rest-shape signed distance grid of a deformable solid collider (igl over the boundary triangles); shells,
        rods, and nested soft actors do not build an SDF grid.
        """
        if entity.is_nested or entity.material.collider_type == "none" or entity.is_shell or entity.is_rod:
            collider_type = COLLIDER_TYPE.NONE
            if (entity.is_shell or entity.is_rod) and entity.material.collider_type != "none":
                collider_type = COLLIDER_TYPE.POINT_CLOUD
            return {
                "collider_type": collider_type,
                "values": np.zeros((0,), dtype=gs.np_float),
                "res": (1, 1, 1),
                "origin": (0.0, 0.0, 0.0),
                "cell": (1.0, 1.0, 1.0),
            }
        verts = np.asarray(entity.init_positions, dtype=np.float64)
        faces = np.asarray(entity.surface_triangles, dtype=np.int64)
        edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        mean_edge = float(np.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], axis=1).mean())
        lower = verts.min(axis=0) - SOFT_SDF_PADDING
        upper = verts.max(axis=0) + SOFT_SDF_PADDING
        # Voxels of at most a quarter of the mean boundary edge, and at least SOFT_SDF_MIN_RES per axis so that thin
        # bodies are resolved through their thickness.
        res = np.maximum(np.ceil((upper - lower) / (SOFT_SDF_CELL_RATIO * mean_edge)).astype(int) + 1, SOFT_SDF_MIN_RES)
        cell = (upper - lower) / (res - 1)
        axes = [lower[k] + cell[k] * np.arange(res[k]) for k in range(3)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape((-1, 3))
        values, *_ = igl.signed_distance(grid, verts, faces.astype(np.int32))
        return {
            "collider_type": COLLIDER_TYPE.GRID,
            "values": np.asarray(values, dtype=gs.np_float),
            "res": tuple(int(r) for r in res),
            "origin": tuple(float(x) for x in lower),
            "cell": tuple(float(c) for c in cell),
        }

    @property
    def _pc_hash_cell(self):
        """Hash cell size of the point-cloud collider spheres.

        The cell is the largest diameter of the contact range of a point-cloud collider (radius plus penalty threshold,
        as mochi's, with a rounding margin): the range of a sphere then overlaps at most two cells per axis, and a
        sample within it lies in one of them. It follows the penalty thresholds changed after the build.
        """
        pc_bands = [
            (entity.rod_radius if entity.is_rod else entity.material.collider_radius)
            + entity.material.penalty_threshold
            for entity in self._soft_entities
            if self._soft_collider_kind(entity) == COLLIDER_TYPE.POINT_CLOUD
        ]
        if not pc_bands:
            return 1.0
        if min(pc_bands) <= 0.0:
            gs.raise_exception(
                "The contact range of a shell or rod (collider radius plus penalty threshold) must be positive."
            )
        return 2.0 * max(pc_bands) * (1.0 + 1e-3)

    @staticmethod
    def _soft_collider_kind(entity):
        """Collider of a deformable entity: none, the spheres of its vertices (shells and rods) or the signed distance
        field of its rest shape sampled in its deformed tetrahedra (solids). Nested soft actors act as contact samplers
        only (no SDF collider, matching upstream SuperDex).
        """
        if entity.is_nested:
            return COLLIDER_TYPE.NONE
        if entity.material.collider_type == "none":
            return COLLIDER_TYPE.NONE
        if entity.is_shell or entity.is_rod:
            return COLLIDER_TYPE.POINT_CLOUD
        return COLLIDER_TYPE.GRID

    def _resolve_soft_collider_flags(self):
        """Whether the scene has deformable colliders that something can query. Tetrahedral colliders are queried by
        the samples of dynamic rigid links and of other deformable entities; point-cloud colliders only collide with
        each other (mochi's rule): they are queried solely by the samples of other point-cloud entities, or by their
        own under self-contact, never by rigid bodies or solids.
        """
        entities = self._soft_entities
        kinds = [self._soft_collider_kind(entity) for entity in entities]
        has_self_contact = any((e.is_shell or e.is_rod) and e.material.self_contact for e in entities)
        has_queries = self.n_samples > 0 or len(entities) > 1
        self._has_soft_colliders = has_queries and any(kind == COLLIDER_TYPE.GRID for kind in kinds)
        n_pc = sum(1 for kind in kinds if kind == COLLIDER_TYPE.POINT_CLOUD)
        self._has_pc_colliders = n_pc > 1 or (n_pc > 0 and has_self_contact)
        self._build_tet_tree(kinds)

    def _build_tet_tree(self, kinds):
        """Bounding-box hierarchy over the collider tetrahedra, built over the rest shape (see tet_tree.py); the
        element indices follow the solids' concatenation order of the element arrays.
        """
        self._tet_tree = None
        self._tet_tree_elems = np.zeros((0,), dtype=gs.np_int)
        aabb_min, aabb_max, elems = [], [], []
        e_start = 0
        for entity, kind in zip(self._soft_entities, kinds):
            if entity.is_shell or entity.is_rod:
                continue
            if self._has_soft_colliders and kind == COLLIDER_TYPE.GRID and entity.n_elements > 0:
                rest = np.asarray(entity.init_positions, dtype=np.float64)[np.asarray(entity.elems)]
                aabb_min.append(rest.min(axis=1))
                aabb_max.append(rest.max(axis=1))
                elems.append(e_start + np.arange(entity.n_elements))
            e_start += entity.n_elements
        if elems:
            self._tet_tree = build_tet_tree(np.concatenate(aabb_min), np.concatenate(aabb_max))
            self._tet_tree_elems = np.concatenate(elems)[self._tet_tree.order].astype(gs.np_int)
        self.n_tet_levels = self._tet_tree.n_levels if self._tet_tree is not None else 0
        self.n_tet_nodes_ = max(1, len(self._tet_tree.first)) if self._tet_tree is not None else 1
        self.n_tet_tree_elems_ = max(1, len(self._tet_tree_elems))

    def _compute_soft_pair_enabled(self):
        """Deformable entity pair contact filter from the contact layers (an entity never collides with itself)."""
        enabled = np.ones((self.n_soft_entities_, self.n_soft_entities_), dtype=bool)
        if self.has_soft:
            entities_layer = np.array(
                [self._layers.index(entity.material.contact_layer) for entity in self._soft_entities], dtype=int
            )
            n = self.n_soft_entities
            enabled[:n, :n] = self._layers_pair_enabled[entities_layer[:, None], entities_layer[None, :]]
            enabled[:n, :n] &= self._soft_entities_pair_enabled
            np.fill_diagonal(enabled, False)
        return enabled

    def _compute_soft_links_pair_enabled(self):
        """Deformable entity / rigid link contact filter from the contact layers, entity pairs, and nested-soft
        default exclusions against bound links, their weld group, and immediate joint neighbors.
        """
        links = self.links
        enabled = np.ones((self.n_soft_entities_, self.n_links_), dtype=bool)
        if self.has_soft and self.n_links > 0:
            entities_layer = np.array(
                [self._layers.index(entity.material.contact_layer) for entity in self._soft_entities], dtype=int
            )
            links_layer = np.array(
                [self._layers.index(link.entity.material.contact_layer) for link in links], dtype=int
            )
            links_entity = np.array([link.entity.idx_local for link in links], dtype=int)
            enabled[: self.n_soft_entities, : self.n_links] = self._layers_pair_enabled[
                entities_layer[:, None], links_layer[None, :]
            ]
            enabled[: self.n_soft_entities, : self.n_links] &= self._soft_rigid_entities_pair_enabled[:, links_entity]
            for i_e, entity in enumerate(self._soft_entities):
                if entity.is_nested and entity.nested_spec["disable_parent_link_contact"]:
                    for g_l in self._collect_nested_soft_no_contact_links(entity):
                        enabled[i_e, g_l] = False
        return enabled

    def _compute_skins_links_pair_enabled(self):
        """Articulated LBS / blended skin vs rigid link contact filter: layers, entity pairs, and never against own
        parent articulation links.
        """
        n_skins_ = max(1, self._n_skins)
        enabled = np.ones((n_skins_, self.n_links_), dtype=bool)
        if self._n_skins > 0 and self.n_links > 0:
            links = self.links
            skins_layer = np.array(
                [self._layers.index(entry["contact_layer"]) for entry in self._skinned_entries], dtype=int
            )
            skins_entity = np.array([entry["entity"].idx_local for entry in self._skinned_entries], dtype=int)
            links_layer = np.array(
                [self._layers.index(link.entity.material.contact_layer) for link in links], dtype=int
            )
            links_entity = np.array([link.entity.idx_local for link in links], dtype=int)
            enabled[: self._n_skins, : self.n_links] = self._layers_pair_enabled[
                skins_layer[:, None], links_layer[None, :]
            ]
            enabled[: self._n_skins, : self.n_links] &= self._entities_pair_enabled[
                skins_entity[:, None], links_entity[None, :]
            ]
            for i_sk, entry in enumerate(self._skinned_entries):
                parent = entry["entity"]
                enabled[i_sk, parent.link_start : parent.link_end] = False
        return enabled

    @staticmethod
    def _entity_link_graph(entity):
        """Undirected link adjacency ``adj[i] = [(nbr, is_hard), ...]`` and per-link shape presence for an entity."""
        links = entity.links
        n_links = len(links)
        link_start = entity.link_start
        link_has_shape = [
            any(geom.type != gs.GEOM_TYPE.PLANE and (geom.contype or geom.conaffinity) for geom in link.geoms)
            for link in links
        ]
        adj = [[] for _ in range(n_links)]
        for i, link in enumerate(links):
            parent = link.parent_idx - link_start
            if 0 <= parent < n_links and parent != i:
                is_hard = all(joint.type == gs.JOINT_TYPE.FIXED for joint in link.joints)
                adj[parent].append((i, is_hard))
                adj[i].append((parent, is_hard))
        for eq in entity.equalities:
            if eq.type in (gs.EQUALITY_TYPE.CONNECT, gs.EQUALITY_TYPE.WELD):
                a = eq.eq_obj1id - link_start
                b = eq.eq_obj2id - link_start
                if 0 <= a < n_links and 0 <= b < n_links and a != b:
                    is_hard = eq.type == gs.EQUALITY_TYPE.WELD
                    adj[a].append((b, is_hard))
                    adj[b].append((a, is_hard))
        return adj, link_has_shape

    @classmethod
    def _fixed_link_groups(cls, entity):
        """Connected-component id per local link index under fixed joints and weld equalities."""
        n_links = len(entity.links)
        adj, _ = cls._entity_link_graph(entity)
        group = [-1] * n_links
        for i in range(n_links):
            if group[i] != -1:
                continue
            group[i] = i
            stack = [i]
            while stack:
                cur = stack.pop()
                for nbr, is_hard in adj[cur]:
                    if is_hard and group[nbr] == -1:
                        group[nbr] = i
                        stack.append(nbr)
        return group

    @classmethod
    def _collect_nested_soft_no_contact_links(cls, soft_entity):
        """Global link indices on ``parent_entity`` disabled from contacting ``soft_entity`` by default: every link
        skinning a constrained vertex, its fixed/welded group, and direct joint neighbors of that group (bridging
        shapeless links), matching SuperDex ``CollectDefaultNoContactPairs``.
        """
        spec = soft_entity.nested_spec
        parent = spec["parent_entity"]
        n_links = len(parent.links)
        if n_links == 0:
            return []
        link_start = parent.link_start
        adj, link_has_shape = cls._entity_link_graph(parent)
        constrained_local = {
            int(spec["bone_link"][kb]) - link_start
            for i_v in spec["constrained_verts"]
            for kb in range(int(spec["bone_start"][i_v]), int(spec["bone_end"][i_v]))
        }
        disabled_local = set()
        for start in constrained_local:
            # 1. Fixed/welded group containing `start`.
            weld_group = {start}
            stack = [start]
            while stack:
                cur = stack.pop()
                for nbr, is_hard in adj[cur]:
                    if is_hard and nbr not in weld_group:
                        weld_group.add(nbr)
                        stack.append(nbr)
            disabled_local.update(weld_group)
            # 2. Immediate neighbors across movable edges (bridging through shapeless links).
            visited = set(weld_group)
            frontier = []
            for u in weld_group:
                for nbr, is_hard in adj[u]:
                    if not is_hard and nbr not in visited:
                        visited.add(nbr)
                        disabled_local.add(nbr)
                        if not link_has_shape[nbr]:
                            frontier.append(nbr)
            while frontier:
                cur = frontier.pop()
                for nbr, _ in adj[cur]:
                    if nbr not in visited:
                        visited.add(nbr)
                        disabled_local.add(nbr)
                        if not link_has_shape[nbr]:
                            frontier.append(nbr)
        return sorted(link_start + i_l for i_l in disabled_local)

    def _init_sdf(self):
        # An SDF info registers in the namespace it is built in, where the rigid collider of the scene binds the one it
        # finds, so the solver builds its own in a child namespace. `SDF` loads the grids only once opted in: building
        # them is the costly part, so a scene without grid colliders only allocates the fields its kernels take and
        # never read.
        with namespace("mochi"):
            if self._has_grid_colliders:
                opt_in(SDFInfo)
                self.sdf_info = SDF(self).sdf_info
            else:
                self.sdf_info = SDFInfo(
                    sizes={
                        "geoms": self.n_geoms,
                        "sdf_tile_idx": 0,
                        "sdf_tiles": 0,
                        "sdf_tile_cells": 0,
                        "sdf_coarse_cells": 0,
                    }
                )

    @staticmethod
    def _collect_default_no_contact_link_pairs(entity):
        """Default intra-entity link pairs with contact disabled, matching SuperDex v1.2.0: links adjacent via a joint
        or loop-closure equality, links joined only through fixed joints or shapeless links, and MJCF contact
        exclusions. Returns global link-index pairs ``(i_a, i_b)``.
        """
        links = entity.links
        n_links = len(links)
        if n_links <= 1:
            return []
        link_start = entity.link_start
        link_has_shape = [
            any(geom.type != gs.GEOM_TYPE.PLANE and (geom.contype or geom.conaffinity) for geom in link.geoms)
            for link in links
        ]
        # Undirected graph over local link indices: (neighbor, is_hard).
        adj = [[] for _ in range(n_links)]
        for i, link in enumerate(links):
            parent = link.parent_idx - link_start
            if 0 <= parent < n_links and parent != i:
                is_hard = all(joint.type == gs.JOINT_TYPE.FIXED for joint in link.joints)
                adj[parent].append((i, is_hard))
                adj[i].append((parent, is_hard))
        for eq in entity.equalities:
            if eq.type in (gs.EQUALITY_TYPE.CONNECT, gs.EQUALITY_TYPE.WELD):
                a = eq.eq_obj1id - link_start
                b = eq.eq_obj2id - link_start
                if 0 <= a < n_links and 0 <= b < n_links and a != b:
                    is_hard = eq.type == gs.EQUALITY_TYPE.WELD
                    adj[a].append((b, is_hard))
                    adj[b].append((a, is_hard))

        # Treat each fixed/welded component as one body on both sides of a movable joint.
        group = [-1] * n_links
        shaped = {}
        for i in range(n_links):
            if group[i] != -1:
                continue
            group[i] = i
            shaped[i] = []
            stack = [i]
            while stack:
                cur = stack.pop()
                if link_has_shape[cur]:
                    shaped[i].append(cur + link_start)
                for nbr, is_hard in adj[cur]:
                    if is_hard and group[nbr] == -1:
                        group[nbr] = i
                        stack.append(nbr)

        neighbors = {g: set() for g in shaped}
        for i, edges in enumerate(adj):
            neighbors[group[i]].update(group[j] for j, _ in edges if group[j] != group[i])

        # Exclude pairs within a body and across adjacent bodies, skipping shapeless bridges.
        pairs = set()
        for g, members in shaped.items():
            if not members:
                continue
            seen = {g}
            stack = [g]
            while stack:
                cur = stack.pop()
                pairs.update((a, b) for a in members for b in shaped[cur] if a < b)
                if cur == g or not shaped[cur]:
                    for nbr in neighbors[cur] - seen:
                        seen.add(nbr)
                        stack.append(nbr)

        # Respect MJCF <contact><exclude> link pairs parsed onto the link descriptions.
        for link, l_desc in zip(links, entity.desc.links):
            for excluded_name in l_desc.contact_exclusions:
                other = entity.get_link(excluded_name)
                if other.idx != link.idx:
                    pairs.add((min(link.idx, other.idx), max(link.idx, other.idx)))
        return sorted(pairs)

    def _compute_links_pair_enabled(self):
        """Link pair filter: layers, entity pairs, articulated self-contact defaults, and per-link-pair overrides."""
        links = self.links
        links_layer = np.array([self._layers.index(link.entity.material.contact_layer) for link in links], dtype=int)
        links_entity = np.array([link.entity.idx_local for link in links], dtype=int)
        enabled = np.ones((len(links), len(links)), dtype=bool)
        for entity in self._entities:
            s, e = entity.link_start, entity.link_end
            if not entity.material.self_contact:
                enabled[s:e, s:e] = False
            else:
                for i_a, i_b in self._collect_default_no_contact_link_pairs(entity):
                    enabled[i_a, i_b] = False
                    enabled[i_b, i_a] = False
        for (i_a, i_b), is_enabled in self._link_pair_overrides.items():
            enabled[i_a, i_b] = is_enabled
            enabled[i_b, i_a] = is_enabled
        # Link overrides replace self-contact defaults only while both broader filters allow contact.
        enabled &= self._layers_pair_enabled[links_layer[:, None], links_layer[None, :]]
        enabled &= self._entities_pair_enabled[links_entity[:, None], links_entity[None, :]]
        np.fill_diagonal(enabled, False)
        return enabled

    # ------------------------------------------------------------------------------------
    # ------------------------------------ stepping --------------------------------------
    # ------------------------------------------------------------------------------------

    def _forward_kinematics(self, with_velocity=True):
        """Link and geom poses (and bounds) of the current joint coordinates; the joint-space velocities only when the
        kinematic state is final (the Newton iterates never read them).
        """
        if with_velocity:
            kernel_forward_kinematics(self._envs_idx, self.dyn_state, self.dyn_info, self.rigid_info, self.rigid_config)
            kernel_update_geoms(
                self._envs_idx, self.dyn_state, self.dyn_info, self.rigid_info, self.rigid_config, False
            )
            kernel_update_geom_aabbs(self.geoms_init_AABB, self.dyn_state, self.dyn_info, self.rigid_config)
        else:
            kernel_update_kinematics(
                self._envs_idx,
                self.geoms_init_AABB,
                self.dyn_state,
                self.dyn_info,
                self.rigid_info,
                self.rigid_config,
            )

    def _on_external_state_change(self, change, envs_idx=None):
        envs = self._sim.sanitize_envs_idx(envs_idx)
        self._mark_external_state_dirty(envs)
        if change == StateChange.GEOMETRY:
            self._external_geometry_dirty_mask[tensor_to_array(envs)] = True

    def _mark_external_state_dirty(self, envs_idx):
        """Record the environments whose state was set from outside the solver, from an already sanitized index."""
        self._external_state_dirty_mask[tensor_to_array(envs_idx)] = True

    def _dirty_envs_idx(self):
        if self._external_state_dirty_mask.all():
            return self._envs_idx
        return self._sim.sanitize_envs_idx(np.flatnonzero(self._external_state_dirty_mask))

    def _sync_external_state(self):
        # State set from outside the solver invalidates the multistep history and the rotation-derivative correction
        # of the environments it touched. Untouched environments keep theirs, so that setting the state of one
        # environment leaves the trajectories of the others unchanged.
        if self._external_state_dirty_mask.any():
            envs_idx = self._dirty_envs_idx()
            kernel_reset_history(
                envs_idx,
                self.dyn_state,
                self.dyn_info,
                self.mochi_info,
                self.mochi_state,
                self.rigid_config,
            )
            if self._has_nested_soft:
                kernel_reset_nested_history(
                    envs_idx,
                    self.dyn_state,
                    self.dyn_info,
                    self.mochi_info,
                    self.soft_info,
                    self.soft_state,
                    self.skinned_info,
                    self.skinned_state,
                    self.rigid_config,
                    True,
                )
            if self._has_skinned:
                kernel_update_skinned_verts(
                    self.dyn_state,
                    self.mochi_info,
                    self.mochi_state,
                    self.soft_info,
                    self.soft_state,
                    self.skinned_info,
                    self.skinned_state,
                    self.rigid_config,
                    self.mochi_config,
                    0,
                    True,
                    True,
                )
                if self._has_visual_only_skinned:
                    self._visual_skinned_dirty = True
            self._wake_nodes(self._nodes_idx, self._nodes_idx, envs_idx)
            self._external_state_dirty_mask[:] = False
        if self._external_geometry_dirty_mask.any():
            geom_envs_idx = (
                self._envs_idx
                if self._external_geometry_dirty_mask.all()
                else self._sim.sanitize_envs_idx(np.nonzero(self._external_geometry_dirty_mask)[0])
            )
            kernel_clear_joint_anchors(geom_envs_idx, self.mochi_state, self.rigid_config)
            if self._has_elasto_plastic_friction:
                kernel_clear_contact_anchors(
                    geom_envs_idx, self.contact_state, self.soft_state, self.rigid_config, self.mochi_config
                )
                if self._has_skinned:
                    kernel_clear_skinned_anchors(
                        geom_envs_idx, self.skinned_state, self.rigid_config, self.mochi_config
                    )
            self._external_geometry_dirty_mask[:] = False

    def _wake_nodes(self, idx, idx_node, envs_idx):
        """Wake the island nodes of the items `idx` (mapped to nodes by `idx_node`) in the given environments."""
        if self.mochi_config.use_sleeping:
            kernel_wake_nodes(
                envs_idx,
                idx,
                len(self._entities),
                idx_node,
                self.mochi_state,
                self.soft_state,
                self.island_state,
                self.rigid_config,
                self.has_soft,
            )

    def _resolve_step_kernel(self):
        """How a step runs: "monolith" (one kernel, one thread per environment; the CPU, and small rigid scenes on
        the GPU), "pipeline" (one kernel per stage, the host driving the loops; deformable and large scenes on the
        GPU, and deformable scenes of at least 3000 vertices on a multi-threaded CPU) or "graph" (one graph-launched
        kernel whose loops run on the device, parallel over items and environments). The graph kernel is opt-in: on
        GPUs without device-side graph conditionals it replays its loop bodies from the host and runs at the
        pipeline's speed, while compiling as one module several times slower than the pipeline's kernels.
        """
        if self.aero is not None and self.aero.strong:
            return "pipeline"
        step_kernel = self._options.step_kernel
        if step_kernel != "auto":
            return step_kernel
        if gs.backend == gs.cpu:
            # With several quadrants CPU threads, a deformable scene with enough work per loop runs the pipeline so
            # its element and contact loops parallelize. The threshold is empirical: each offloaded task costs
            # ~15-70 us of fork/join on the CPU pool, so a scene whose conjugate-gradient iteration does less serial
            # work than that overhead (a small solid: 0.21 ms across ~20 tasks) is faster in the single-launch
            # monolith, while a larger cloth (0.71 ms per iteration) gains ~1.2x.
            if cpu_threads_effective() > 1 and self.has_soft and self.n_soft_verts >= 3000:
                return "pipeline"
            return "monolith"
        if self.n_dofs_total <= 64 and not self.has_soft and not self._has_skinned:
            return "monolith"
        return "pipeline"

    def substep_pre_coupling(self):
        if not self.is_active:
            return
        self._sync_external_state()
        if self._step_kernel == "graph":
            options = self._options
            n_linesearch = (
                0 if self.mochi_config.linesearch_type == LINESEARCH.NONE else options.n_linesearch_iterations
            )
            pcg_unroll = options.graph_pcg_unroll
            kernel_step_graph(
                self._newton_counter,
                self._round_counter,
                self._pcg_counter,
                self.dyn_state,
                self.dyn_info,
                self.rigid_info,
                self.sdf_info,
                self.mochi_info,
                self.mochi_state,
                self.contact_state,
                self.hit_readback,
                self.island_state,
                self.eq_info,
                self.eq_state,
                self.soft_info,
                self.soft_state,
                self.skinned_info,
                self.skinned_state,
                self.rigid_config,
                self.mochi_config,
                self.n_shell_elems > 0,
                self.n_rod_elems > 0,
                pcg_unroll,
                max(1, n_linesearch),
                self._dense_max_dofs,
                len(self._entities),
                options.n_newton_iterations,
                self._n_pcg_iterations,
                -(-self._n_pcg_iterations // pcg_unroll),
                self._max_samples_per_soft_entity,
                self._max_samples_per_skin,
                self._errno,
            )
            self._is_contacts_recorded = False
            return
        if self._step_kernel == "monolith":
            options = self._options
            n_linesearch = (
                0 if self.mochi_config.linesearch_type == LINESEARCH.NONE else options.n_linesearch_iterations
            )
            kernel_step_monolith(
                self.dyn_state,
                self.dyn_info,
                self.rigid_info,
                self.sdf_info,
                self.mochi_info,
                self.mochi_state,
                self.contact_state,
                self.hit_readback,
                self.island_state,
                self.eq_info,
                self.eq_state,
                self.soft_info,
                self.soft_state,
                self.skinned_info,
                self.skinned_state,
                self.rigid_config,
                self.mochi_config,
                self.n_shell_elems > 0,
                self.n_rod_elems > 0,
                max(1, n_linesearch),
                self._dense_max_dofs,
                len(self._entities),
                options.n_newton_iterations,
                self._n_pcg_iterations,
                self._max_samples_per_soft_entity,
                self._max_samples_per_skin,
                self._errno,
            )
            self._is_contacts_recorded = False
            return

        kernel_step_start(
            self.dyn_state,
            self.dyn_info,
            self.rigid_info,
            self.mochi_info,
            self.mochi_state,
            self.island_state,
            self.rigid_config,
            self.mochi_config,
        )
        if self.has_soft:
            kernel_soft_step_start(
                self.mochi_state, self.soft_info, self.soft_state, self.rigid_config, self.mochi_config
            )
            if self.n_shell_elems > 0:
                kernel_shell_stage_start(self.mochi_state, self.soft_info, self.soft_state, self.rigid_config)
            if self.n_rod_elems > 0:
                kernel_rod_step_start(
                    self.mochi_state, self.soft_info, self.soft_state, self.rigid_config, self.mochi_config
                )
        self._forward_kinematics(with_velocity=False)
        kernel_store_stage_start_poses(self.dyn_state, self.mochi_state, self.rigid_config)
        if self._has_nested_soft:
            kernel_nested_soft_step_start(
                self.dyn_state,
                self.mochi_info,
                self.mochi_state,
                self.soft_info,
                self.soft_state,
                self.skinned_info,
                self.skinned_state,
                self.rigid_config,
                self.mochi_config,
            )
        if self._has_skinned:
            kernel_skinned_store_stage_start(
                self.dyn_state,
                self.mochi_info,
                self.mochi_state,
                self.soft_info,
                self.soft_state,
                self.skinned_info,
                self.skinned_state,
                self.rigid_config,
                self.mochi_config,
            )
        if self.mochi_config.has_equalities:
            kernel_equalities_stage_start(
                self.dyn_info,
                self.rigid_info,
                self.mochi_info,
                self.mochi_state,
                self.eq_info,
                self.eq_state,
                self.rigid_config,
            )
        if self.mochi_config.has_attachments:
            kernel_attachments_stage_start(self.mochi_state, self.soft_info, self.soft_state, self.rigid_config)
        kernel_reset_newton(self.mochi_state, self.rigid_config)
        kernel_conservative_bounds(
            self.dyn_state, self.dyn_info, self.mochi_info, self.mochi_state, self.contact_state, self.rigid_config
        )
        kernel_broadphase_pairs(
            self.dyn_state,
            self.dyn_info,
            self.mochi_info,
            self.mochi_state,
            self.contact_state,
            self.rigid_config,
            self._errno,
        )
        if self.has_soft:
            kernel_soft_conservative_bounds(
                self.mochi_state,
                self.mochi_info,
                self.contact_state,
                self.soft_info,
                self.soft_state,
                self.skinned_info,
                self.skinned_state,
                self.rigid_config,
                self.mochi_config,
            )
            self._soft_broadphase(readback=False)
        if self._has_skinned:
            kernel_skinned_conservative_bounds(
                self.dyn_info,
                self.soft_info,
                self.mochi_info,
                self.mochi_state,
                self.contact_state,
                self.soft_state,
                self.skinned_info,
                self.skinned_state,
                self.rigid_config,
                self.mochi_config,
            )
            self._skinned_broadphase(readback=False)
        kernel_build_islands(
            self.dyn_info,
            self.mochi_info,
            self.mochi_state,
            self.contact_state,
            self.soft_info,
            self.soft_state,
            self.island_state,
            self.eq_info,
            self.skinned_info,
            self.skinned_state,
            self._dense_max_dofs,
            len(self._entities),
            self.rigid_config,
            self.has_soft,
            self.mochi_config.has_dense,
            self.mochi_config.has_equalities,
            self.mochi_config.use_sleeping,
            self._has_nested_soft,
            self._has_skinned,
        )
        self._select_linear_arms()
        if self.aero is not None and self.aero.strong:
            # Native link predictors are available in the post-coupling hook.
            return
        self._newton_solve()
        self._finish_stage()

    def _finish_stage(self, *, soft_post_stage: bool = True):
        if self._has_elasto_plastic_friction:
            kernel_update_friction_anchors(
                self.dyn_state,
                self.dyn_info,
                self.sdf_info,
                self.mochi_info,
                self.mochi_state,
                self.contact_state,
                self.rigid_config,
                self.mochi_config,
                self._errno,
            )
            if self.has_soft:
                kernel_soft_update_friction_anchors(
                    self.dyn_state,
                    self.dyn_info,
                    self.sdf_info,
                    self.mochi_info,
                    self.mochi_state,
                    self.soft_info,
                    self.soft_state,
                    self.skinned_info,
                    self.skinned_state,
                    self.rigid_config,
                    self.mochi_config,
                    self._max_samples_per_soft_entity,
                    self._errno,
                )
            if self._has_skinned:
                kernel_skinned_update_friction_anchors(
                    self.dyn_state,
                    self.dyn_info,
                    self.sdf_info,
                    self.mochi_info,
                    self.mochi_state,
                    self.island_state,
                    self.skinned_info,
                    self.skinned_state,
                    self.rigid_config,
                    self.mochi_config,
                    self._max_samples_per_skin,
                    self._errno,
                )
        kernel_post_stage(
            self.dyn_state,
            self.dyn_info,
            self.rigid_info,
            self.mochi_info,
            self.mochi_state,
            self.island_state,
            self.rigid_config,
            self.mochi_config,
        )
        if self.has_soft:
            if soft_post_stage:
                kernel_soft_post_stage(
                    self.mochi_state, self.soft_info, self.soft_state, self.rigid_config, self.mochi_config
                )
            if self.n_rod_elems > 0:
                kernel_rod_post_stage(
                    self.mochi_state, self.soft_info, self.soft_state, self.rigid_config, self.mochi_config
                )
        if self._has_nested_soft:
            kernel_nested_soft_post_stage(
                self.dyn_state,
                self.mochi_info,
                self.mochi_state,
                self.soft_info,
                self.soft_state,
                self.skinned_info,
                self.skinned_state,
                self.rigid_config,
                self.mochi_config,
            )
        if self.mochi_config.use_sleeping:
            kernel_update_sleep(
                len(self._entities),
                self.dyn_state,
                self.dyn_info,
                self.rigid_info,
                self.mochi_info,
                self.mochi_state,
                self.soft_info,
                self.soft_state,
                self.island_state,
                self.skinned_info,
                self.skinned_state,
                self.rigid_config,
                self.has_soft,
                self.n_rod_elems > 0,
                self._has_nested_soft,
            )
        self._forward_kinematics()
        if self._has_nested_soft:
            kernel_update_nested_posed(
                self.dyn_state,
                self.mochi_info,
                self.mochi_state,
                self.soft_info,
                self.soft_state,
                self.skinned_info,
                self.skinned_state,
                self.rigid_config,
                0,
                True,
            )
        if self._has_skinned:
            kernel_update_skinned_verts(
                self.dyn_state,
                self.mochi_info,
                self.mochi_state,
                self.soft_info,
                self.soft_state,
                self.skinned_info,
                self.skinned_state,
                self.rigid_config,
                self.mochi_config,
                0,
                True,
                True,
            )
        self._is_contacts_recorded = False

    def _soft_broadphase(self, readback):
        kernel_soft_broadphase(
            self.dyn_state,
            self.dyn_info,
            self.mochi_info,
            self.mochi_state,
            self.contact_state,
            self.soft_info,
            self.soft_state,
            self.skinned_info,
            self.skinned_state,
            self.rigid_config,
            self._errno,
            readback,
        )

    def _skinned_broadphase(self, readback):
        kernel_skinned_broadphase(
            self.dyn_state,
            self.dyn_info,
            self.mochi_info,
            self.mochi_state,
            self.contact_state,
            self.skinned_info,
            self.skinned_state,
            self.rigid_config,
            self._errno,
            readback,
        )

    def _assemble(self, *, assem_res, assem_dres, skip_ls_done, record=False):
        assem_obj = linesearch_uses_merit(self.mochi_config.linesearch_type) and not record
        if self._has_nested_soft:
            kernel_update_nested_posed(
                self.dyn_state,
                self.mochi_info,
                self.mochi_state,
                self.soft_info,
                self.soft_state,
                self.skinned_info,
                self.skinned_state,
                self.rigid_config,
                skip_ls_done,
                False,
            )
        if self._has_skinned:
            kernel_update_skinned_verts(
                self.dyn_state,
                self.mochi_info,
                self.mochi_state,
                self.soft_info,
                self.soft_state,
                self.skinned_info,
                self.skinned_state,
                self.rigid_config,
                self.mochi_config,
                skip_ls_done,
                False,
                True,
            )
        if record and (self._has_nested_soft or self._has_skinned):
            kernel_update_geom_aabbs(self.geoms_init_AABB, self.dyn_state, self.dyn_info, self.rigid_config)
            if self._has_nested_soft:
                self._soft_broadphase(readback=True)
            if self._has_skinned:
                self._skinned_broadphase(readback=True)
        kernel_zero_assembly(
            self.dyn_state,
            self.mochi_state,
            self.contact_state,
            self.hit_readback,
            self.rigid_config,
            assem_obj,
            assem_res,
            assem_dres,
            skip_ls_done,
            record,
        )
        if self.has_soft:
            kernel_soft_zero_assembly(
                self.mochi_state, self.soft_state, self.rigid_config, assem_dres, skip_ls_done, record
            )
        if self._has_skinned and not record:
            kernel_skinned_zero_assembly(self.mochi_state, self.skinned_state, self.rigid_config, skip_ls_done)
        kernel_contact_eval(
            self.dyn_state,
            self.dyn_info,
            self.sdf_info,
            self.mochi_info,
            self.mochi_state,
            self.contact_state,
            self.hit_readback,
            self.rigid_config,
            self.mochi_config,
            assem_obj,
            assem_dres,
            skip_ls_done,
            record,
            self._errno,
        )
        if self.has_soft:
            kernel_soft_contact_eval(
                self.dyn_state,
                self.dyn_info,
                self.sdf_info,
                self.mochi_info,
                self.mochi_state,
                self.soft_info,
                self.soft_state,
                self.skinned_info,
                self.skinned_state,
                self.hit_readback,
                self.rigid_config,
                self.mochi_config,
                self._max_samples_per_soft_entity,
                assem_obj,
                assem_res,
                assem_dres,
                skip_ls_done,
                record,
                self._errno,
            )
            if self._has_pc_colliders:
                kernel_pc_hash_build(self.mochi_state, self.soft_info, self.soft_state, self.rigid_config, skip_ls_done)
                kernel_pc_collider_eval(
                    self.dyn_state,
                    self.dyn_info,
                    self.mochi_info,
                    self.mochi_state,
                    self.soft_info,
                    self.soft_state,
                    self.hit_readback,
                    self.rigid_config,
                    self.mochi_config,
                    assem_obj,
                    assem_res,
                    assem_dres,
                    skip_ls_done,
                    record,
                    self._errno,
                )
            if self._has_soft_colliders:
                kernel_tet_tree_refit(
                    self.mochi_state,
                    self.soft_info,
                    self.soft_state,
                    self.rigid_config,
                    self.mochi_config,
                    skip_ls_done,
                )
                kernel_soft_collider_eval(
                    self.dyn_state,
                    self.dyn_info,
                    self.mochi_info,
                    self.mochi_state,
                    self.soft_info,
                    self.soft_state,
                    self.skinned_info,
                    self.skinned_state,
                    self.hit_readback,
                    self.rigid_config,
                    self.mochi_config,
                    assem_obj,
                    assem_res,
                    assem_dres,
                    skip_ls_done,
                    record,
                    self._errno,
                )
        if self._has_skinned:
            kernel_skinned_contact_eval(
                self.dyn_state,
                self.dyn_info,
                self.sdf_info,
                self.mochi_info,
                self.mochi_state,
                self.island_state,
                self.soft_info,
                self.soft_state,
                self.skinned_info,
                self.skinned_state,
                self.rigid_config,
                self.mochi_config,
                self._max_samples_per_skin,
                assem_obj,
                assem_res,
                assem_dres,
                skip_ls_done,
                self.hit_readback,
                record,
                self._errno,
            )
        kernel_pairs_to_blocks(
            self.dyn_state,
            self.dyn_info,
            self.mochi_info,
            self.mochi_state,
            self.contact_state,
            self.rigid_config,
            assem_obj,
            assem_res,
            assem_dres,
            skip_ls_done,
        )
        kernel_assemble_links(
            self.dyn_state,
            self.dyn_info,
            self.mochi_info,
            self.mochi_state,
            self.rigid_config,
            self.mochi_config,
            assem_obj,
            assem_res,
            assem_dres,
            skip_ls_done,
        )
        kernel_assemble_joints(
            self.dyn_state,
            self.dyn_info,
            self.rigid_info,
            self.mochi_info,
            self.mochi_state,
            self.rigid_config,
            self.mochi_config,
            assem_obj,
            assem_res,
            assem_dres,
            skip_ls_done,
        )
        if self.mochi_config.has_equalities:
            kernel_assemble_equalities(
                self.dyn_state,
                self.dyn_info,
                self.rigid_info,
                self.mochi_info,
                self.mochi_state,
                self.eq_info,
                self.eq_state,
                self.rigid_config,
                assem_obj,
                assem_res,
                assem_dres,
                skip_ls_done,
            )
        if self.mochi_config.has_attachments:
            kernel_assemble_attachments(
                self.dyn_state,
                self.mochi_state,
                self.soft_info,
                self.soft_state,
                self.rigid_config,
                assem_obj,
                assem_res,
                assem_dres,
                skip_ls_done,
            )
        if self.has_soft:
            kernel_soft_pairs_to_blocks(
                self.dyn_state,
                self.mochi_info,
                self.mochi_state,
                self.soft_state,
                self.rigid_config,
                assem_obj,
                assem_res,
                assem_dres,
                skip_ls_done,
            )
            if self.n_soft_elems > 0:
                kernel_soft_assemble_elements(
                    self.mochi_info,
                    self.mochi_state,
                    self.soft_info,
                    self.soft_state,
                    self.skinned_info,
                    self.rigid_config,
                    self.mochi_config,
                    assem_obj,
                    assem_res,
                    assem_dres,
                    skip_ls_done,
                )
                if self._has_nested_soft:
                    kernel_nested_soft_assemble_elements(
                        self.dyn_state,
                        self.mochi_info,
                        self.mochi_state,
                        self.soft_info,
                        self.soft_state,
                        self.skinned_info,
                        self.skinned_state,
                        self.rigid_config,
                        self.mochi_config,
                        assem_obj,
                        assem_res,
                        assem_dres,
                        skip_ls_done,
                    )
            if self.n_shell_elems > 0:
                kernel_shell_assemble(
                    self.mochi_info,
                    self.mochi_state,
                    self.soft_info,
                    self.soft_state,
                    self.rigid_config,
                    self.mochi_config,
                    assem_obj,
                    assem_res,
                    assem_dres,
                    skip_ls_done,
                )
                if self._air_load is not None:
                    kernel_shell_air_load(
                        self._air_load,
                        self.mochi_state,
                        self.soft_info,
                        self.soft_state,
                        self.rigid_config,
                        assem_obj,
                        assem_res,
                        skip_ls_done,
                    )
            if self.n_rod_elems > 0:
                kernel_rod_assemble(
                    self.mochi_info,
                    self.mochi_state,
                    self.soft_info,
                    self.soft_state,
                    self.rigid_config,
                    self.mochi_config,
                    assem_obj,
                    assem_res,
                    assem_dres,
                    skip_ls_done,
                )
        if assem_res:
            if self.has_soft:
                kernel_soft_dirichlet(
                    self.mochi_state, self.soft_info, self.soft_state, self.rigid_config, assem_obj, skip_ls_done
                )
            kernel_project_links_residual(
                self.dyn_state,
                self.dyn_info,
                self.mochi_info,
                self.mochi_state,
                self.rigid_config,
                assem_obj,
                skip_ls_done,
            )
            kernel_residual_norms(
                self.mochi_state, self.island_state, self.rigid_config, self.mochi_config, skip_ls_done
            )

    def _select_linear_arms(self):
        """Decide, once per substep, which of the two linear arms have work to do. Islands are rebuilt at the start of
        the substep and the split they induce holds for every Newton iteration, so a single readback spares the dead
        arm all of its dispatches (and, on the conjugate gradient side, its per-iteration convergence readbacks).
        """
        if self._options.linear_solver == "auto" and self.mochi_config.has_dense:
            uses_dense = qd_to_numpy(self.island_state.uses_dense)
            self._has_dense_envs = bool((uses_dense != 0).any())
            self._has_pcg_envs = bool((uses_dense == 0).any())
        else:
            self._has_dense_envs = self.mochi_config.has_dense
            self._has_pcg_envs = not self.mochi_config.has_dense

    def _linear_solve(self):
        # Environments whose largest island fits the dense limit are solved island by island by a direct
        # factorization, the others by the matrix-free conjugate gradient.
        if self._has_pcg_envs:
            kernel_pcg_init(
                self.dyn_state,
                self.dyn_info,
                self.mochi_info,
                self.mochi_state,
                self.soft_info,
                self.soft_state,
                self.island_state,
                self.skinned_info,
                self.skinned_state,
                self.rigid_config,
                self.mochi_config,
            )
            for i_iter in range(self._n_pcg_iterations):
                kernel_pcg_iter(
                    self.dyn_state,
                    self.dyn_info,
                    self.mochi_info,
                    self.mochi_state,
                    self.contact_state,
                    self.soft_info,
                    self.soft_state,
                    self.eq_info,
                    self.eq_state,
                    self.skinned_info,
                    self.skinned_state,
                    self.rigid_config,
                    self.mochi_config,
                )
                if (i_iter + 1) % PCG_CHECK_PERIOD == 0 and kernel_pcg_any_active(self.mochi_state) == 0:
                    break
        if self._has_dense_envs:
            kernel_condense_dense(
                self.dyn_state,
                self.dyn_info,
                self.mochi_info,
                self.mochi_state,
                self.contact_state,
                self.island_state,
                self.eq_info,
                self.eq_state,
                self.rigid_config,
                self.mochi_config.has_equalities,
                self.mochi_config.has_spherical_joints,
            )
            if self.has_soft:
                kernel_soft_condense_dense(
                    self.dyn_state,
                    self.dyn_info,
                    self.mochi_state,
                    self.soft_info,
                    self.soft_state,
                    self.island_state,
                    self.skinned_info,
                    self.rigid_config,
                    self.mochi_config,
                )
            if self._has_nested_soft or self._has_skinned:
                kernel_skinned_condense_dense(
                    self.dyn_state,
                    self.dyn_info,
                    self.mochi_info,
                    self.mochi_state,
                    self.soft_info,
                    self.soft_state,
                    self.island_state,
                    self.skinned_info,
                    self.skinned_state,
                    self.rigid_config,
                    self.mochi_config,
                )
            if self.mochi_config.use_tiled_cholesky:
                kernel_cholesky_solve_tiled(self.mochi_info, self.mochi_state, self.island_state, self.mochi_config)
            else:
                kernel_cholesky_solve_islands(self.mochi_info, self.mochi_state, self.island_state, self.rigid_config)

    def _newton_solve(self):
        options = self._options
        kernel_update_conv_weights(self.dyn_state, self.dyn_info, self.mochi_info, self.mochi_state, self.rigid_config)
        if self.has_soft:
            kernel_soft_update_conv_weights(
                self.mochi_info, self.mochi_state, self.soft_info, self.soft_state, self.rigid_config
            )
            if self.n_rod_elems > 0:
                kernel_rod_update_conv_weights(
                    self.mochi_info, self.mochi_state, self.soft_info, self.soft_state, self.rigid_config
                )
        self._assemble(assem_res=True, assem_dres=True, skip_ls_done=False)
        kernel_store_initial_norms(self.rigid_info, self.mochi_state, self.island_state, self.rigid_config)
        if self.has_soft:
            kernel_soft_store_ls_ref(self.mochi_state, self.soft_state, self.rigid_config, False)
            if self.n_rod_elems > 0:
                kernel_rod_store_ls_ref(self.mochi_state, self.soft_state, self.rigid_config, False)
        kernel_convergence_check(
            self.mochi_info, self.mochi_state, self.island_state, self.rigid_config, False, self._errno
        )

        n_linesearch = options.n_linesearch_iterations
        if self.mochi_config.linesearch_type == LINESEARCH.NONE:
            n_linesearch = 0
        for i_iter in range(options.n_newton_iterations):
            if i_iter > 0:
                self._assemble(assem_res=True, assem_dres=True, skip_ls_done=False)
                kernel_convergence_check(
                    self.mochi_info, self.mochi_state, self.island_state, self.rigid_config, False, self._errno
                )
            if kernel_any_active(self.mochi_state, False) == 0:
                break
            if self._has_pcg_envs:
                kernel_update_linear_tolerance(
                    self.mochi_info, self.mochi_state, self.island_state, self.rigid_config, self.mochi_config
                )
            self._linear_solve()
            kernel_linesearch_begin(self.rigid_info, self.mochi_state, self.rigid_config, self.mochi_config)
            if self.has_soft:
                kernel_soft_store_ls_ref(self.mochi_state, self.soft_state, self.rigid_config, False)
                if self.n_rod_elems > 0:
                    kernel_rod_store_ls_ref(self.mochi_state, self.soft_state, self.rigid_config, False)
            is_wolfe = linesearch_is_wolfe(self.mochi_config.linesearch_type)
            n_trials = max(1, n_linesearch)
            n_trials_loop = n_trials + (1 if is_wolfe else 0)
            for i_ls in range(n_trials_loop):
                kernel_apply_increment(
                    self.dyn_info, self.rigid_info, self.mochi_info, self.mochi_state, self.rigid_config
                )
                if self.has_soft:
                    kernel_soft_apply_increment(self.mochi_state, self.soft_info, self.soft_state, self.rigid_config)
                    if self.n_rod_elems > 0:
                        kernel_rod_apply_increment(
                            self.mochi_state, self.soft_info, self.soft_state, self.rigid_config, self.mochi_config
                        )
                self._forward_kinematics(with_velocity=False)
                self._assemble(assem_res=True, assem_dres=False, skip_ls_done=True)
                kernel_linesearch_decide(
                    self.rigid_info,
                    self.mochi_info,
                    self.mochi_state,
                    self.soft_state,
                    self.rigid_config,
                    self.mochi_config,
                    self.n_rod_elems > 0,
                    i_ls >= n_trials - 1,
                )
                if self.has_soft:
                    kernel_soft_store_ls_ref(self.mochi_state, self.soft_state, self.rigid_config, True)
                    if self.n_rod_elems > 0:
                        kernel_rod_store_ls_ref(self.mochi_state, self.soft_state, self.rigid_config, True)
                # Every remaining trial would re-evaluate the accepted iterate of every environment, which leaves the
                # state it writes unchanged; the readback is worth it because a trial costs a full assembly.
                if i_ls + 1 < n_trials_loop and kernel_any_active(self.mochi_state, True) == 0:
                    break
            kernel_convergence_check(
                self.mochi_info, self.mochi_state, self.island_state, self.rigid_config, True, self._errno
            )

    def _solve_strong_air(self):
        state = self.soft_state
        fixed = qd_to_torch(state.verts_is_fixed, transpose=True, copy=True).bool()

        def solve_shell(load, active):
            self._air_load = load.contiguous()
            kernel_reset_newton(self.mochi_state, self.rigid_config)
            if self.n_geoms > 0:
                kernel_soft_conservative_bounds(
                    self.mochi_state,
                    self.mochi_info,
                    self.contact_state,
                    self.soft_info,
                    state,
                    self.skinned_info,
                    self.skinned_state,
                    self.rigid_config,
                    self.mochi_config,
                )
                kernel_shell_expand_bounds_air(
                    self._air_load, self.mochi_info, self.soft_info, state, self.rigid_config
                )
                self._soft_broadphase(readback=False)
            kernel_shell_restart(active.int(), self.mochi_state, state, self.rigid_config, False)
            self._newton_solve()
            failure = kernel_shell_failure_flags(self.mochi_state, self.rigid_config)
            if failure:
                reasons = []
                if failure & 2:
                    reasons.append("diverged")
                if failure & 1:
                    reasons.append(f"exhausted n_newton_iterations={self._options.n_newton_iterations}")
                raise RuntimeError(
                    f"Mochi Newton solve failed during strong AERO coupling ({' and '.join(reasons)}). "
                    "Check `n_newton_iterations`, `newton_abs_tol`, precision, and timestep."
                )
            kernel_soft_post_stage(self.mochi_state, self.soft_info, state, self.rigid_config, self.mochi_config)
            return (
                qd_to_torch(state.verts_pos, transpose=True, copy=True),
                qd_to_torch(state.verts_vel, transpose=True, copy=True),
            )

        try:
            self.aero.solve_strong(self.substep_dt, fixed, solve_shell)
        except Exception:
            kernel_shell_restart(torch.ones_like(self.aero.sweeps), self.mochi_state, state, self.rigid_config, True)
            self.clear_errno()
            raise
        finally:
            self._air_load = None
        self._finish_stage(soft_post_stage=False)

    def _project_air(self):
        shells = self.aero.shells

        def gather(field):
            batch = qd_to_torch(field, transpose=True, copy=True)
            return torch.cat([batch[:, e.v_start : e.v_end] for e in shells], dim=1)

        velocity = self.aero.step(
            self.substep_dt,
            gather(self.soft_state.verts_pos),
            gather(self.soft_state.verts_vel),
            gather(self.soft_state.verts_is_fixed).bool(),
        )
        for e, v in zip(shells, velocity.split([s.n_vertices for s in shells], dim=1)):
            kernel_soft_set_vertices_velocities(
                self._envs_idx, e.v_start, v.contiguous(), self.soft_state, self.rigid_config
            )

    def substep_post_coupling(self):
        if self.aero is not None:
            if self.aero.strong:
                self._solve_strong_air()
            else:
                self._project_air()
        if self.is_active and self.n_dofs > 0:
            kernel_record_dofs_control_force(self.dyn_state, self.dyn_info, self.rigid_info, self.rigid_config)
        if self._has_visual_only_skinned:
            self._visual_skinned_dirty = True

    # ------------------------------------------------------------------------------------
    # ------------------------------------ render ----------------------------------------
    # ------------------------------------------------------------------------------------

    def _update_soft_render(self):
        """Write the render vertices of the deformable surfaces (`_soft_vverts_render`, shape (n_vverts, B)) from the
        simulated ones, in the frame of each environment: the renderers place each at its offset.
        """
        if self._has_nested_soft and self._external_state_dirty_mask.any():
            self._refresh_skinned_kinematics()
        kernel_soft_get_state_render(
            self._soft_vverts_render,
            self._soft_vverts_vert_idx,
            self._soft_vverts_elem,
            self._soft_vverts_bary,
            self.soft_info,
            self.soft_state,
            self.skinned_info,
            self.skinned_state,
            self.rigid_config,
            self._has_nested_soft,
        )
        if self._n_rod_vverts > 0:
            kernel_rod_get_state_render(
                self._soft_vverts_render,
                self._rod_vverts_vvert,
                self._rod_vverts_node,
                self._rod_vverts_elem,
                self._rod_vverts_offset,
                self.soft_info,
                self.soft_state,
                self.rigid_config,
            )

    def _update_skinned_render(self):
        """Write the render vertices of articulated LBS and blended outer skins (`_skinned_vverts_render`)."""
        if self._external_state_dirty_mask.any():
            self._refresh_skinned_kinematics()
        elif self._visual_skinned_dirty:
            self._refresh_visual_skinned_verts()
        kernel_skinned_get_state_render(self._skinned_vverts_render, self.skinned_state, self.rigid_config)

    def _refresh_visual_skinned_verts(self):
        """Evaluate world positions for visual-only (enable_collision=False) skinned meshes on render or readback."""
        kernel_update_visual_skinned_verts(
            self.dyn_state,
            self.mochi_info,
            self.mochi_state,
            self.soft_info,
            self.soft_state,
            self.skinned_info,
            self.skinned_state,
            self.rigid_config,
            self.mochi_config,
        )
        self._visual_skinned_dirty = False

    def _refresh_skinned_kinematics(self):
        """Recompute posed nested-soft and skinned-mesh world vertices from the current link poses and soft positions."""
        if self._has_nested_soft:
            kernel_update_nested_posed(
                self.dyn_state,
                self.mochi_info,
                self.mochi_state,
                self.soft_info,
                self.soft_state,
                self.skinned_info,
                self.skinned_state,
                self.rigid_config,
                0,
                True,
            )
        if self._has_skinned:
            kernel_update_skinned_verts(
                self.dyn_state,
                self.mochi_info,
                self.mochi_state,
                self.soft_info,
                self.soft_state,
                self.skinned_info,
                self.skinned_state,
                self.rigid_config,
                self.mochi_config,
                0,
                True,
                False,
            )
            self._visual_skinned_dirty = False

    # ------------------------------------------------------------------------------------
    # -------------------------------- state get/set -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield the arrays of the kinematic tree, then every array of the solver's own structs under its kind.

        A test walks the attributes of a built solver and fails on an array this leaves out, so a new array is declared
        here or in its struct (see `tests/engine/solvers/mochi/test_checkpoint.py`). The kinematic build registers
        the data in the change log before the solver's own structs exist (see `build`), so a struct not built yet is
        skipped.
        """
        yield from super().data
        if getattr(self, "aero", None) is not None:
            yield ArrayItem("aero.grid.origin", DataKind.STATE, self.aero.grid._origin, envs_axis=None)
            yield ArrayItem("aero.grid.velocity", DataKind.STATE, self.aero.grid.velocity.movedim(0, -1), envs_axis=-1)
            if self.aero.grid.maps is not None:
                for name, field in zip(("displacement", "reference", "deposit", "age"), self.aero.grid.maps.state):
                    yield ArrayItem(f"aero.grid.maps.{name}", DataKind.STATE, field.movedim(0, -1), envs_axis=-1)
            yield ArrayItem("aero.impulse", DataKind.STATE, self.aero.impulse.movedim(0, -1), envs_axis=-1)
            yield ArrayItem("aero.slip", DataKind.STATE, self.aero.slip.movedim(0, -1), envs_axis=-1)
            if self.aero.strong:
                yield ArrayItem("aero.sweeps", DataKind.STATE, self.aero.sweeps, envs_axis=0)
                yield ArrayItem("aero.residual", DataKind.STATE, self.aero.residual, envs_axis=0)
            if self.aero.rigid is not None:
                yield ArrayItem(
                    "aero.rigid.impulse", DataKind.STATE, self.aero.rigid.impulse.movedim(0, -1), envs_axis=-1
                )
                yield ArrayItem("aero.rigid.slip", DataKind.STATE, self.aero.rigid.slip.movedim(0, -1), envs_axis=-1)
        if getattr(self, "mochi_config", None) is not None:
            yield from iter_data(self, "mochi_config")
        for name in _STRUCTS:
            struct = getattr(self, name, None)
            if struct is not None:
                is_state_struct = name in (
                    "mochi_state",
                    "soft_state",
                    "skinned_state",
                    "island_state",
                    "contact_state",
                    "hit_readback",
                )
                for item in iter_data(self, name, getattr(type(struct), "kind", None)):
                    if isinstance(item, ArrayItem) and len(item.array.shape) > 0:
                        # Rebuild candidates on readback, but retain the relative motion of the contact solve.
                        if (
                            (self._has_skinned or self._has_nested_soft)
                            and item.name
                            in (
                                "mochi_state.geoms_pos_stage_start",
                                "mochi_state.geoms_quat_stage_start",
                                "mochi_state.dt_stage",
                            )
                        ) or (self._has_nested_soft and item.name == "soft_state.verts_pos_stage_start"):
                            item = item._replace(kind=DataKind.STATE)
                        if item.name in ("mochi_state.H_dense", "mochi_info.gravity"):
                            item = item._replace(envs_axis=0)
                        elif (
                            is_state_struct and item.kind != DataKind.CONSTANT and item.array.shape[-1] == self.n_envs_
                        ):
                            # Non-negative axis: `array.shape` omits vector/matrix element dims that the torch view appends.
                            item = item._replace(envs_axis=len(item.array.shape) - 1)
                    yield item
        # The render maps of the deformable surfaces, and the scratch of the render and of the graph step kernel
        for name in _CONSTANT_ARRAYS:
            if getattr(self, name, None) is not None:
                yield from iter_data(self, name, DataKind.CONSTANT)
        for name in _SCRATCH_ARRAYS:
            if getattr(self, name, None) is not None:
                yield from iter_data(self, name, DataKind.SCRATCH)

    def save_checkpoint(self, *, boundary_only: bool = False) -> SolverCheckpoint:
        if self.is_active:
            self._sync_external_state()
            if self._visual_skinned_dirty:
                self._refresh_visual_skinned_verts()
        return super().save_checkpoint(boundary_only=boundary_only)

    def set_state(self, state: SolverCheckpoint, envs_idx=None) -> None:
        """Restore the state `get_state` returned, in the given environments (all of them if None).

        The kinematic solver restores the arrays of kind STATE and runs the forward kinematics, which notifies the
        subscribers, this solver among them (`_on_external_state_change`). The multistep history is part of that state,
        so the environments are marked in sync again, or the next step would rebuild their history and take a
        backward-Euler step instead.
        """
        super().set_state(state, envs_idx)
        self._resume(self._sim.sanitize_envs_idx(envs_idx))

    def __setstate__(self, state: SolverCheckpoint) -> None:
        super().__setstate__(state)
        self._resume(self._envs_idx)

    def _resume(self, envs_idx) -> None:
        """Bring what a step reads before writing it up to date with a restored state, in the given environments."""
        # Every geom, the fixed ones included, since the state may hold a fixed link moved since (see
        # `_set_base_links_pose`); their boxes are fitted along. In every environment, as `_set_base_links_pose` does.
        kernel_update_geoms(self._envs_idx, self.dyn_state, self.dyn_info, self.rigid_info, self.rigid_config, True)
        if self._has_nested_soft or self._has_skinned:
            self._refresh_skinned_kinematics()
        if getattr(self, "aero", None) is not None:
            grid = self.aero.grid
            origin: tuple[float, float, float] = (
                float(grid._origin[0].item()),
                float(grid._origin[1].item()),
                float(grid._origin[2].item()),
            )
            if origin != grid.options.origin:
                grid.options = grid.options.model_copy(update={"origin": origin})
            if grid.maps is not None:
                grid.maps.pending = None
        self._external_state_dirty_mask[tensor_to_array(envs_idx)] = False
        self._external_geometry_dirty_mask[tensor_to_array(envs_idx)] = False
        self._is_contacts_recorded = False

    def set_qpos(self, qpos, qs_idx=None, envs_idx=None):
        super().set_qpos(qpos, qs_idx, envs_idx)
        # Setting the configuration of an environment clears its error, as restoring its state does.
        self.clear_errno(envs_idx)

    def set_dofs_position(self, position, dofs_idx=None, envs_idx=None):
        super().set_dofs_position(position, dofs_idx, envs_idx)
        self.clear_errno(envs_idx)

    # The base-pose setters are tagged themselves so that the subscribers are notified once the geoms are placed.
    @mutates
    def set_base_links_pos(self, pos, links_idx=None, envs_idx=None, *, relative=False):
        self._set_base_links_pose(super().set_base_links_pos, "pos", pos, links_idx, envs_idx, relative)

    @mutates
    def set_base_links_quat(self, quat, links_idx=None, envs_idx=None, *, relative=False):
        self._set_base_links_pose(super().set_base_links_quat, "quat", quat, links_idx, envs_idx, relative)

    def _set_base_links_pose(self, set_pose, kind, value, links_idx, envs_idx, relative):
        """Set the position (`kind` "pos") or orientation ("quat") of base links with the parent setter `set_pose`, and
        place the fixed geoms the move carries.

        Genesis' forward kinematics places no collision geom, and this solver's step places only those of movable
        links, so the geoms of a fixed link moved by `set_pos` or `set_quat`, or attached below one, would otherwise go
        on colliding where they were. Placing them reads the link poses, which Genesis refreshes first from the pose
        just written. Every geom of the moved environments is placed then, the movable ones included; after a setter
        that moves no fixed geom, the movable geoms follow at the next step, as the step places them.
        """
        if links_idx is None:
            targeted_links_idx = self._base_links_idx_host
        else:
            targeted_links_idx = tensor_to_array(sanitize_index(links_idx, -1, self.n_links, 0, "links_idx"))
        self._check_pose_shared_by_envs(targeted_links_idx, kind, value, envs_idx)
        set_pose(value, links_idx, envs_idx, relative=relative)
        if self._links_moves_fixed_geoms[targeted_links_idx].any():
            # Every environment, though only some moved: Genesis counts the geoms computed by the latest launch writing
            # them, and a launch over some environments leaves them unreadable in the others (see `ChangeLog.is_fresh`).
            kernel_update_geoms(self._envs_idx, self.dyn_state, self.dyn_info, self.rigid_info, self.rigid_config, True)
            # The contacts read back before the move were found against the geoms where they were
            self._is_contacts_recorded = False

    def _check_pose_shared_by_envs(self, targeted_links_idx, kind, value, envs_idx):
        """Raise when a targeted fixed link with collision geoms, of an entity built without `batch_fixed_verts=True`,
        would get a pose of its own in some environments, the links Genesis' rigid solver refuses to pose so.

        Genesis stores the vertices of such a link once for every environment. Nothing the MochiSolver runs reads them,
        and its contact reads the geoms of each environment, so it would follow the pose; the refusal keeps a scene
        that raises on the rigid solver from passing here. It accepts two calls the rigid solver refuses, both of which
        keep every such link at one pose: q and -q in different environments, and a free body moved per environment in
        the same call (only the values of such links must agree). It compares every environment with the first rather
        than with the one before, so values that drift by less than `gs.EPS` from one environment to the next, but more
        overall, raise here only. The value is compared as given: `relative` composes it with the link's offset and
        current orientation, the same in every environment for such a link unless a partial state restore gave it
        another pose.
        """
        if not self._links_has_shared_pose[targeted_links_idx].any():
            return
        value_size = 3 if kind == "pos" else 4
        value, links_idx, envs_idx = self._sanitize_io_variables(
            value, targeted_links_idx, self.n_links, "links_idx", envs_idx, (value_size,), skip_allocation=True
        )
        # The sanitized links, a repeated one dropped, are the columns of the sanitized value.
        links_idx = tensor_to_array(links_idx)
        has_shared_pose = self._links_has_shared_pose[links_idx]
        if self.n_envs == 0:
            value = value[None]
        value = value[:, torch.as_tensor(np.flatnonzero(has_shared_pose), device=value.device)]
        is_all_envs = torch.equal(torch.sort(envs_idx).values, self._envs_idx)
        delta = (value - value[:1]).abs().amax(dim=-1)
        if kind == "quat":
            # q and -q are one orientation
            delta = torch.minimum(delta, (value + value[:1]).abs().amax(dim=-1))
        is_differing = delta >= gs.EPS
        if is_all_envs and not bool(is_differing.any()):
            return

        quantity = "position" if kind == "pos" else "orientation"
        name = f"`set_{kind}` (`set_base_links_{kind}`)"
        envs = tensor_to_array(envs_idx).tolist()
        shared_links_idx = links_idx[has_shared_pose]
        if is_all_envs:
            i_differing = int(np.flatnonzero(tensor_to_array(is_differing.any(dim=0)))[0])
            i_env = int(np.flatnonzero(tensor_to_array(is_differing[:, i_differing]))[0])
            shared_links_idx = shared_links_idx[[i_differing]]
        names = [f"'{name_}'" for name_ in sorted({self.links[i_l].entity.name for i_l in shared_links_idx})]
        if len(names) == 1:
            what = f"the fixed entity {names[0]}, which carries collision geoms and was built"
            whose, fix_on = "it has one pose", names[0]
        else:
            what = f"the fixed entities {', '.join(names)}, which carry collision geoms and were built"
            whose, fix_on = "each has one pose", "each"
        why = (
            f"{what} without `batch_fixed_verts=True`, so {whose} in every environment. Fix: set "
            f"`batch_fixed_verts=True` on {fix_on} (in its entity options or morph) to pose it per environment"
        )
        if not is_all_envs:
            shown = ", ".join(map(str, envs[:8])) + (", ..." if len(envs) > 8 else "")
            gs.raise_exception(
                f"{name} was called on {len(envs)} of the {self.n_envs} environments (envs_idx [{shown}]) for {why}. "
                "Calling it with `envs_idx=None` instead moves it in every environment, the running ones included."
            )
        # In full: the values may differ by little more than gs.EPS
        first, other = (tensor_to_array(value[i_b, i_differing]).tolist() for i_b in (0, i_env))
        gs.raise_exception(
            f"{name} was given a different {quantity} in different environments ({first} in env {envs[0]}, {other} "
            f"in env {envs[i_env]}) for {why}, or pass one {quantity} for every environment."
        )

    def destroy(self) -> None:
        """Destroy the entities, the deformable ones included. `Simulator.destroy` frees the arrays `data` yields."""
        super().destroy()
        for entity in self._soft_entities:
            entity._destroy()

    # ------------------------------------------------------------------------------------
    # ----------------------------------- contact API ------------------------------------
    # ------------------------------------------------------------------------------------

    def _record_contacts(self):
        if self._is_contacts_recorded:
            return
        if not self._options.record_contacts:
            gs.raise_exception("Contact readback requires MochiSolver option 'record_contacts=True'.")
        if not self._is_hit_readback_allocated:
            self.hit_readback = get_mochi_hit_readback(
                self,
                self._max_hits + (self._max_skin_hits if self._has_skinned else 0),
                self._max_soft_hits,
                self._max_sc_hits,
                self._max_pc_hits,
            )
            self._is_hit_readback_allocated = True
        _kernel_activate_all_envs(self.mochi_state, self.rigid_config)
        self._assemble(assem_res=False, assem_dres=False, skip_ls_done=False, record=True)
        self._is_contacts_recorded = True

    def get_contacts(self, as_tensor: bool = True, to_torch: bool = True, is_padded: bool = False):
        """
        Contact points of the current state, as a dict of arrays laid out (n_envs, n_contacts, ...) (see
        `MochiEntity.get_contacts` and `MochiSoftEntity.get_contacts`). The contact axis holds the largest
        per-environment count; shorter environments carry -1 indices and zeros in their unused slots.
        """
        self._record_contacts()
        n_contacts = torch.zeros((self.n_envs_,), dtype=gs.tc_int, device=gs.device)
        kernel_count_contact_records(self.hit_readback, self.soft_state, n_contacts, self.rigid_config, self.has_soft)
        n_max = max(1, int(n_contacts.max()))

        def ints(*shape):
            return torch.full((self.n_envs_, n_max, *shape), -1, dtype=gs.tc_int, device=gs.device)

        def floats(*shape):
            return torch.zeros((self.n_envs_, n_max, *shape), dtype=gs.tc_float, device=gs.device)

        contact_data = {
            "entity_a": ints(),
            "entity_b": ints(),
            "link_a": ints(),
            "link_b": ints(),
            "geom_a": ints(),
            "geom_b": ints(),
            "verts_a": ints(4),
            "bary_a": floats(4),
            "verts_b": ints(4),
            "bary_b": floats(4),
            "position": floats(3),
            "normal": floats(3),
            "distance": floats(),
            "force_a": floats(3),
            "weight": floats(),
        }
        kernel_gather_contact_records(
            self._links_entity_idx,
            self._geoms_link_idx,
            self._soft_entities_idx,
            self.mochi_info.samples,
            self.hit_readback,
            self.soft_info,
            self.soft_state,
            self.rigid_config,
            self.has_soft,
            contact_data["entity_a"],
            contact_data["entity_b"],
            contact_data["link_a"],
            contact_data["link_b"],
            contact_data["geom_a"],
            contact_data["geom_b"],
            contact_data["verts_a"],
            contact_data["bary_a"],
            contact_data["verts_b"],
            contact_data["bary_b"],
            contact_data["position"],
            contact_data["normal"],
            contact_data["force_a"],
            contact_data["distance"],
            contact_data["weight"],
        )
        contact_data["force_b"] = -contact_data["force_a"]
        if is_padded:
            contact_data["n_contacts"] = n_contacts if self.n_envs > 0 else n_contacts[0]
        if self.n_envs == 0:
            contact_data = {key: value[0] for key, value in contact_data.items()}
        if not to_torch:
            contact_data = {key: tensor_to_array(value) for key, value in contact_data.items()}
        return contact_data

    def get_collider_distances(self, geom_idx, points_world, envs_idx=None):
        """
        Signed distance and distance gradient of world points to a collider geom, in the world frame, as seen by the
        contact model (a grid collider only answers inside its grid; other points are flagged invalid).

        Returns
        -------
        (distances, gradients, is_valid) : tuple of arrays of shape (n_points,), (n_points, 3), (n_points,)
        """
        envs_idx = self._sim.sanitize_envs_idx(envs_idx)
        points = torch.as_tensor(points_world, dtype=gs.tc_float, device=gs.device).reshape((-1, 3)).contiguous()
        distances = torch.zeros((points.shape[0],), dtype=gs.tc_float, device=gs.device)
        gradients = torch.zeros((points.shape[0], 3), dtype=gs.tc_float, device=gs.device)
        is_valid = torch.zeros((points.shape[0],), dtype=torch.bool, device=gs.device)
        _kernel_get_collider_distances(
            int(geom_idx),
            int(envs_idx[0]),
            points,
            distances,
            gradients,
            is_valid,
            self.dyn_state,
            self.dyn_info,
            self.sdf_info,
            self.mochi_info,
            self.mochi_config,
        )
        return distances, gradients, is_valid

    def get_convergence_info(self):
        """Per-environment outcome of the last solve: number of Newton iterations, number of conjugate-gradient
        iterations summed over the Newton iterations, status (0 running, 1 converged, 2 stopped at the iteration budget,
        3 diverged), and the plain residual norm before and after the solve.
        """
        return {
            "n_iter": qd_to_torch(self.mochi_state.n_iter, copy=True),
            "n_pcg_iter": qd_to_torch(self.mochi_state.n_pcg_iter, copy=True),
            "status": qd_to_torch(self.mochi_state.status, copy=True),
            "res_norm0": qd_to_torch(self.mochi_state.res_norm0, copy=True),
            "res_norm": qd_to_torch(self.mochi_state.res_norm_sq, copy=True).sqrt(),
        }

    def get_contact_capacity_usage(self):
        """Per bounded contact list, the largest per-environment count of the last full assembly (the one the last
        linear solve used) and the capacity of the list (what the `max_*` options size), to tune the capacities of a
        scene.
        """
        usage = {"contact_pairs": (int(qd_to_numpy(self.contact_state.n_pairs).max()), self._max_pairs)}
        if self.has_soft:
            usage["soft_hits"] = (int(qd_to_numpy(self.soft_state.n_soft_hits_max)), self._max_soft_hits)
            usage["soft_collider_hits"] = (int(qd_to_numpy(self.soft_state.n_sc_hits_max)), self._max_sc_hits)
            usage["point_cloud_hits"] = (int(qd_to_numpy(self.soft_state.n_pc_hits_max)), self._max_pc_hits)
        if self._has_skinned:
            usage["skin_pairs"] = (int(qd_to_numpy(self.skinned_state.n_skin_pairs).max()), self._max_skin_pairs)
            usage["skin_hits"] = (int(qd_to_numpy(self.skinned_state.n_skin_hits_max)), self._max_skin_hits)
        return usage

    # ------------------------------------------------------------------------------------
    # ------------------------------------ control ---------------------------------------
    # ------------------------------------------------------------------------------------

    @mutates
    def _set_dofs_info(self, tensor_list, dofs_idx, name, envs_idx=None):
        tensor_list = list(tensor_list)
        for j, tensor in enumerate(tensor_list):
            tensor, dofs_idx, envs_idx_ = self._sanitize_io_variables(
                tensor,
                dofs_idx,
                self.n_dofs,
                "dofs_idx",
                envs_idx,
                is_batched=self._options.batch_dofs_info,
                skip_allocation=True,
            )
            if self.n_envs == 0 and self._options.batch_dofs_info:
                tensor = tensor[None]
            tensor_list[j] = tensor
        if name == "kp":
            kernel_set_dofs_kp(dofs_idx, envs_idx_, *tensor_list, self.dyn_info, self.rigid_config)
        elif name == "kv":
            kernel_set_dofs_kv(dofs_idx, envs_idx_, *tensor_list, self.dyn_info, self.rigid_config)
        elif name == "stiffness":
            kernel_set_dofs_stiffness(dofs_idx, envs_idx_, *tensor_list, self.dyn_info, self.rigid_config)
        elif name == "armature":
            kernel_set_dofs_armature(dofs_idx, envs_idx_, *tensor_list, self.dyn_info, self.rigid_config)
        elif name == "damping":
            kernel_set_dofs_damping(dofs_idx, envs_idx_, *tensor_list, self.dyn_info, self.rigid_config)
        elif name == "frictionloss":
            kernel_set_dofs_frictionloss(dofs_idx, envs_idx_, *tensor_list, self.dyn_info, self.rigid_config)
        elif name == "limit":
            kernel_set_dofs_limit(dofs_idx, envs_idx_, *tensor_list, self.dyn_info, self.rigid_config)
        else:
            gs.raise_exception(f"Invalid `name` {name}.")
        self._wake_nodes(dofs_idx, self._dofs_node, envs_idx_ if self._options.batch_dofs_info else self._envs_idx)

    def set_dofs_kp(self, kp, dofs_idx=None, envs_idx=None):
        self._set_dofs_info([kp], dofs_idx, "kp", envs_idx)

    def set_dofs_kv(self, kv, dofs_idx=None, envs_idx=None):
        self._set_dofs_info([kv], dofs_idx, "kv", envs_idx)

    def set_dofs_stiffness(self, stiffness, dofs_idx=None, envs_idx=None):
        self._set_dofs_info([stiffness], dofs_idx, "stiffness", envs_idx)

    def set_dofs_armature(self, armature, dofs_idx=None, envs_idx=None):
        self._set_dofs_info([armature], dofs_idx, "armature", envs_idx)

    def set_dofs_damping(self, damping, dofs_idx=None, envs_idx=None):
        self._set_dofs_info([damping], dofs_idx, "damping", envs_idx)

    def set_dofs_limit(self, lower, upper, dofs_idx=None, envs_idx=None):
        self._set_dofs_info([lower, upper], dofs_idx, "limit", envs_idx)

    @staticmethod
    def _sanitize_ref_frame(ref: link_ref_frame, *, has_root_COM: bool = True) -> int:
        """Check that a reference frame is supported and return it as a plain int (as ``RigidSolver`` does)."""
        frames = tuple(link_ref_frame) if has_root_COM else (link_ref_frame.link_origin, link_ref_frame.link_COM)
        if not isinstance(ref, link_ref_frame) or ref not in frames:
            refs = ", ".join(f"'gs.link_ref_frame.{frame.name}'" for frame in frames)
            gs.raise_exception(f"'ref' must be one of {refs}.")
        return int(ref)

    def get_links_pos(
        self,
        links_idx=None,
        envs_idx=None,
        *,
        ref: link_ref_frame = link_ref_frame.link_origin,
        relative=False,
    ):
        """Link positions in the requested reference frame, as ``RigidSolver.get_links_pos``.

        ``KinematicSolver``'s own getter knows only the link origin; the inertial frames the other references name
        are maintained by this solver as well, so the whole ``ref`` vocabulary is answered here.
        """
        ref_frame = self._sanitize_ref_frame(ref)
        if ref_frame == link_ref_frame.root_COM:
            tensor = qd_to_torch(self.dyn_state.links.root_COM, envs_idx, links_idx, transpose=True, copy=True)
        elif ref_frame == link_ref_frame.link_COM:
            i_pos = qd_to_torch(self.dyn_state.links.inertial_pos, envs_idx, links_idx, transpose=True)
            root_COM = qd_to_torch(self.dyn_state.links.root_COM, envs_idx, links_idx, transpose=True)
            tensor = i_pos + root_COM
        else:
            return super().get_links_pos(links_idx, envs_idx, relative=relative)
        return tensor[0] if self.n_envs == 0 else tensor

    def get_links_net_contact_force(self, links_idx=None, envs_idx=None, *, copy: bool | None = True):
        """Net contact force on each link from the last step, matching ``RigidSolver.get_links_net_contact_force``."""
        tensor = qd_to_torch(self.mochi_state.links_contact_force, envs_idx, links_idx, transpose=True, copy=copy)
        return tensor if tensor is None or self.n_envs > 0 else tensor[0]

    def get_links_vel(
        self, links_idx=None, envs_idx=None, *, ref: link_ref_frame = link_ref_frame.link_origin, relative=False
    ):
        """Link velocities in the requested reference frame, as ``RigidSolver.get_links_vel``."""
        ref_frame = self._sanitize_ref_frame(ref, has_root_COM=False)
        if ref_frame == link_ref_frame.link_origin:
            return super().get_links_vel(links_idx, envs_idx, relative=relative)
        cd_vel = qd_to_torch(self.dyn_state.links.cd_vel, envs_idx, links_idx, transpose=True, copy=True)
        cd_ang = qd_to_torch(self.dyn_state.links.cd_ang, envs_idx, links_idx, transpose=True)
        i_pos = qd_to_torch(self.dyn_state.links.inertial_pos, envs_idx, links_idx, transpose=True)
        tensor = cd_vel + cd_ang.cross(i_pos, dim=-1)
        return tensor[0] if self.n_envs == 0 else tensor

    def _get_dofs_info(self, field, dofs_idx=None, envs_idx=None):
        """Read one per-DOF info field, honoring the same batching rule as the setters."""
        if not self._options.batch_dofs_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched dofs info.")
        tensor = qd_to_torch(field, envs_idx, dofs_idx, transpose=True, copy=True)
        return tensor[0] if self.n_envs == 0 and self._options.batch_dofs_info else tensor

    def _get_dofs_pd_gains(self, dofs_idx=None, envs_idx=None):
        gain = self._get_dofs_info(self.dyn_info.dofs.act_gain, dofs_idx, envs_idx)
        bias = self._get_dofs_info(self.dyn_info.dofs.act_bias, dofs_idx, envs_idx)
        if not (torch.abs(gain + bias[..., 1]) < gs.EPS * torch.clamp(torch.abs(gain), min=1.0)).all():
            gs.raise_exception(
                "Some DOFs use a non-PD-reducible actuator (act_gain != -act_bias[1]). "
                "Use get_dofs_act_gain() and get_dofs_act_bias() instead."
            )
        if not (torch.abs(bias[..., 0]) < gs.EPS).all():
            gs.raise_exception(
                "Some DOFs use a non-PD-reducible actuator (act_bias[0] != 0). "
                "Use get_dofs_act_gain() and get_dofs_act_bias() instead."
            )
        return gain, -bias[..., 2]

    def get_dofs_kp(self, dofs_idx=None, envs_idx=None):
        return self._get_dofs_pd_gains(dofs_idx, envs_idx)[0]

    def get_dofs_kv(self, dofs_idx=None, envs_idx=None):
        return self._get_dofs_pd_gains(dofs_idx, envs_idx)[1]

    def get_dofs_act_gain(self, dofs_idx=None, envs_idx=None):
        return self._get_dofs_info(self.dyn_info.dofs.act_gain, dofs_idx, envs_idx)

    def get_dofs_act_bias(self, dofs_idx=None, envs_idx=None):
        tensor = self._get_dofs_info(self.dyn_info.dofs.act_bias, dofs_idx, envs_idx)
        return tensor[..., 0], tensor[..., 1], tensor[..., 2]

    def get_dofs_force_range(self, dofs_idx=None, envs_idx=None):
        tensor = self._get_dofs_info(self.dyn_info.dofs.force_range, dofs_idx, envs_idx)
        return tensor[..., 0], tensor[..., 1]

    def get_dofs_stiffness(self, dofs_idx=None, envs_idx=None):
        return self._get_dofs_info(self.dyn_info.dofs.stiffness, dofs_idx, envs_idx)

    def get_dofs_invweight(self, dofs_idx=None, envs_idx=None):
        return self._get_dofs_info(self.dyn_info.dofs.invweight, dofs_idx, envs_idx)

    def get_dofs_armature(self, dofs_idx=None, envs_idx=None):
        return self._get_dofs_info(self.dyn_info.dofs.armature, dofs_idx, envs_idx)

    def get_dofs_damping(self, dofs_idx=None, envs_idx=None):
        return self._get_dofs_info(self.dyn_info.dofs.damping, dofs_idx, envs_idx)

    def get_dofs_frictionloss(self, dofs_idx=None, envs_idx=None):
        return self._get_dofs_info(self.dyn_info.dofs.frictionloss, dofs_idx, envs_idx)

    def set_dofs_force_range(self, lower, upper, dofs_idx=None, envs_idx=None):
        gs.raise_exception(
            "`set_dofs_force_range` is not supported by the MochiSolver: drive forces are not clamped to a force "
            "range, so a new range would silently have no effect."
        )

    def _validate_dofs_frictionloss(self, values: np.ndarray) -> None:
        """Validate per-DOF dry frictionloss values: finite, non-negative, zero on FREE joints, isotropic on SPHERICAL."""
        arr = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            gs.raise_exception("Joint `frictionloss` must be finite (got NaN or Inf).")
        if np.any(arr < 0.0):
            gs.raise_exception(f"Joint `frictionloss` must be non-negative (got minimum {float(arr.min()):.6g}).")
        # Normalize shape to (n_dofs, n_cols) so both batched (n_dofs, n_envs) and unbatched (n_dofs,) work uniformly.
        mat = arr[:, None] if arr.ndim == 1 else arr
        for joint in self.joints:
            if joint.type == gs.JOINT_TYPE.FREE:
                block = mat[joint.dof_start : joint.dof_end]
                if np.any(block != 0.0):
                    gs.raise_exception(
                        f"Nonzero joint `frictionloss` is not supported on FREE joint '{joint.name}' "
                        f"(DOFs {joint.dof_start}..{joint.dof_end - 1}); set frictionloss to 0.0 on free joints."
                    )
            elif joint.type == gs.JOINT_TYPE.SPHERICAL:
                block = mat[joint.dof_start : joint.dof_end]
                if block.shape[0] == 3 and not np.allclose(block, block[0:1], rtol=0.0, atol=1e-12):
                    gs.raise_exception(
                        f"SPHERICAL joint '{joint.name}' requires equal `frictionloss` across all 3 rotational DOFs "
                        f"(DOFs {joint.dof_start}..{joint.dof_end - 1}); Mochi models spherical joint dry friction "
                        f"isotropically."
                    )

    def set_dofs_frictionloss(self, frictionloss, dofs_idx=None, envs_idx=None):
        tensor, dofs_idx_s, envs_idx_s = self._sanitize_io_variables(
            frictionloss,
            dofs_idx,
            self.n_dofs,
            "dofs_idx",
            envs_idx,
            is_batched=self._options.batch_dofs_info,
            skip_allocation=True,
        )
        if self.n_envs == 0 and self._options.batch_dofs_info:
            tensor = tensor[None]
        merged = qd_to_numpy(self.dyn_info.dofs.frictionloss, copy=True)
        dofs_np = tensor_to_array(dofs_idx_s).reshape((-1,))
        vals_np = tensor_to_array(tensor)
        valid_d = dofs_np >= 0
        if self._options.batch_dofs_info:
            envs_np = tensor_to_array(envs_idx_s).reshape((-1,))
            valid_e = envs_np >= 0
            merged[np.ix_(dofs_np[valid_d], envs_np[valid_e])] = vals_np[np.ix_(valid_e, valid_d)].T
        else:
            merged[dofs_np[valid_d]] = vals_np.reshape((-1,))[valid_d]
        self._validate_dofs_frictionloss(merged)
        self._set_dofs_info([frictionloss], dofs_idx, "frictionloss", envs_idx)

    def set_dofs_act_gain(self, act_gain, dofs_idx=None, envs_idx=None):
        gs.raise_exception("`set_dofs_act_gain` is not supported by the MochiSolver: use `set_dofs_kp`.")

    def set_dofs_act_bias(self, act_bias, dofs_idx=None, envs_idx=None):
        gs.raise_exception(
            "`set_dofs_act_bias` is not supported by the MochiSolver: use `set_dofs_kp` / `set_dofs_kv`."
        )

    def _sanitize_control(self, tensor, dofs_idx, envs_idx):
        tensor, dofs_idx, envs_idx = self._sanitize_io_variables(
            tensor, dofs_idx, self.n_dofs, "dofs_idx", envs_idx, skip_allocation=True
        )
        if self.n_envs == 0:
            tensor = tensor[None]
        return tensor, dofs_idx, envs_idx

    def control_dofs_force(self, force, dofs_idx=None, envs_idx=None):
        force, dofs_idx, envs_idx = self._sanitize_control(force, dofs_idx, envs_idx)
        kernel_control_dofs_force(dofs_idx, envs_idx, force, self.dyn_state, self.rigid_config)
        self._wake_nodes(dofs_idx, self._dofs_node, envs_idx)

    def control_dofs_velocity(self, velocity, dofs_idx=None, envs_idx=None):
        velocity, dofs_idx, envs_idx = self._sanitize_control(velocity, dofs_idx, envs_idx)
        kernel_control_dofs_velocity(dofs_idx, envs_idx, velocity, self.dyn_state, self.rigid_config)
        self._wake_nodes(dofs_idx, self._dofs_node, envs_idx)

    def control_dofs_position(self, position, dofs_idx=None, envs_idx=None):
        position, dofs_idx, envs_idx = self._sanitize_control(position, dofs_idx, envs_idx)
        kernel_control_dofs_position(dofs_idx, envs_idx, position, self.dyn_state, self.rigid_config)
        self._wake_nodes(dofs_idx, self._dofs_node, envs_idx)

    def control_dofs_position_velocity(self, position, velocity, dofs_idx=None, envs_idx=None):
        position, dofs_idx, envs_idx_ = self._sanitize_control(position, dofs_idx, envs_idx)
        velocity, _, _ = self._sanitize_control(velocity, dofs_idx, envs_idx)
        kernel_control_dofs_position_velocity(
            dofs_idx, envs_idx_, position, velocity, self.dyn_state, self.rigid_config
        )
        self._wake_nodes(dofs_idx, self._dofs_node, envs_idx_)

    def get_dofs_control_force(self, dofs_idx=None, envs_idx=None):
        """The control force the last step applied, as the rigid solver reports it (see `substep_post_coupling`), None
        after a change of the state or of the model until the next step computes it.
        """
        tensor = self._read_data(self.dyn_state.dofs.qf_applied, envs_idx, dofs_idx, copy=True)
        return tensor if tensor is None or self.n_envs > 0 else tensor[0]

    @mutates
    def set_links_contact_params(self, links_idx, **params):
        links_idx = tensor_to_array(links_idx).reshape((-1,))
        links = self.links  # a copy on every access
        geoms_idx = np.concatenate(
            [np.arange(links[i_l].geom_start, links[i_l].geom_end) for i_l in links_idx], dtype=gs.np_int
        )
        # Validate the whole update before touching device fields, including per-geom arrays.
        updates = {}
        for name, value in params.items():
            if value is None:
                continue
            values = np.asarray(value)
            for item in values.flat:
                mochi_materials.Rigid.model_validate({name: item.item() if hasattr(item, "item") else item})
            if name == "prefer_elasto_plastic_friction" and np.any(values) and not self._has_elasto_plastic_friction:
                gs.raise_exception(
                    "Cannot enable `prefer_elasto_plastic_friction=True` after build when no entity enabled it at "
                    "build time (anchor buffers are allocated at build). Set `prefer_elasto_plastic_friction=True` on "
                    "at least one material before `scene.build()`."
                )
            updates[name] = np.broadcast_to(values, geoms_idx.shape)
        for name, value in updates.items():
            field = getattr(self.mochi_info.geoms, name)
            # A copy: genesis-world 1.5 hands out its zero-copy numpy views read-only; the array is written back whole
            values = qd_to_numpy(field, copy=True)
            values[geoms_idx] = value
            field.from_numpy(values)
        self._wake_nodes(self._nodes_idx, self._nodes_idx, self._envs_idx)

    @property
    def is_links_info_batched(self) -> bool:
        """Whether the inertial properties of a link are stored per environment rather than shared by the batch."""
        return self._options.batch_links_info

    def get_links_mass(self, links_idx=None, envs_idx=None):
        """The mass of each link, as the solver currently uses it."""
        if not self._options.batch_links_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched links info.")
        tensor = qd_to_torch(self.dyn_info.links.inertial_mass, envs_idx, links_idx, transpose=True, copy=True)
        return tensor[0] if self.n_envs == 0 and self._options.batch_links_info else tensor

    def get_links_inertia(self, links_idx=None, envs_idx=None):
        """The inertia matrix of each link, in its inertial frame, as the solver currently uses it."""
        if not self._options.batch_links_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched links info.")
        tensor = qd_to_torch(self.dyn_info.links.inertial_i, envs_idx, links_idx, transpose=True, copy=True)
        return tensor[0] if self.n_envs == 0 and self._options.batch_links_info else tensor

    def get_links_COM(self, links_idx=None, envs_idx=None):
        """The center of mass (COM) of each link, as an offset from the origin of its local frame."""
        if not self._options.batch_links_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched links info.")
        tensor = qd_to_torch(self.dyn_info.links.inertial_pos, envs_idx, links_idx, transpose=True, copy=True)
        return tensor[0] if self.n_envs == 0 and self._options.batch_links_info else tensor

    def get_links_invweight(self, links_idx=None, envs_idx=None):
        if not self._options.batch_links_info and envs_idx is not None:
            gs.raise_exception("`envs_idx` cannot be specified for non-batched links info.")
        tensor = qd_to_torch(self.dyn_info.links.invweight, envs_idx, links_idx, transpose=True, copy=True)
        return tensor[0] if self.n_envs == 0 and self._options.batch_links_info else tensor

    def set_links_mass(self, mass, links_idx=None, envs_idx=None, scale_inertia=False):
        gs.raise_exception("`set_links_mass` is not supported by the MochiSolver: link masses are fixed at build.")

    def set_links_inertia(self, inertia, links_idx=None, envs_idx=None):
        gs.raise_exception("`set_links_inertia` is not supported by the MochiSolver: link inertias are fixed at build.")

    def set_links_COM(self, com, links_idx=None, envs_idx=None):
        gs.raise_exception("`set_links_COM` is not supported by the MochiSolver: link inertials are fixed at build.")

    @mutates
    def set_links_has_gravity(self, links_idx, has_gravity):
        links_idx = tensor_to_array(links_idx).reshape((-1,))
        values = qd_to_numpy(self.mochi_info.links.has_gravity)
        values[links_idx] = has_gravity
        self.mochi_info.links.has_gravity.from_numpy(values)
        self._wake_nodes(self._nodes_idx, self._nodes_idx, self._envs_idx)

    def set_gravity(self, gravity, envs_idx=None):
        """Set the gravity acting on the bodies of this solver, in m/s^2, and wake the environments it reaches."""
        super().set_gravity(gravity, envs_idx)
        if self.mochi_config.use_sleeping:
            self._wake_nodes(self._nodes_idx, self._nodes_idx, self._sim.sanitize_envs_idx(envs_idx))

    @mutates
    def enable_layer_contact(self, layer_a: str, layer_b: str, is_enabled: bool = True):
        """Enable or disable contact between two contact layers (symmetric)."""
        i_a, i_b = self._layers.index(layer_a), self._layers.index(layer_b)
        self._layers_pair_enabled[i_a, i_b] = self._layers_pair_enabled[i_b, i_a] = is_enabled
        self._update_contact_filters()

    @mutates
    def enable_entity_contact(self, entity_a, entity_b, is_enabled: bool = True):
        """Enable or disable contact between two entities (symmetric)."""
        is_soft_a = isinstance(entity_a, MochiSoftEntity)
        is_soft_b = isinstance(entity_b, MochiSoftEntity)
        i_a, i_b = entity_a.idx_local, entity_b.idx_local
        if is_soft_a and is_soft_b:
            self._soft_entities_pair_enabled[i_a, i_b] = self._soft_entities_pair_enabled[i_b, i_a] = is_enabled
        elif is_soft_a:
            self._soft_rigid_entities_pair_enabled[i_a, i_b] = is_enabled
        elif is_soft_b:
            self._soft_rigid_entities_pair_enabled[i_b, i_a] = is_enabled
        else:
            self._entities_pair_enabled[i_a, i_b] = self._entities_pair_enabled[i_b, i_a] = is_enabled
        self._update_contact_filters()

    def _update_contact_filters(self):
        self._is_contacts_recorded = False
        kernel_set_links_pair_enabled(self._compute_links_pair_enabled(), self.mochi_info, self.rigid_config)
        if self.has_soft:
            kernel_soft_set_links_pair_enabled(
                self._compute_soft_links_pair_enabled(), self.soft_info, self.rigid_config
            )
            kernel_soft_set_pair_enabled(self._compute_soft_pair_enabled(), self.soft_info, self.rigid_config)
        if self._has_skinned:
            kernel_skinned_set_links_pair_enabled(
                self._compute_skins_links_pair_enabled(), self.skinned_info, self.rigid_config
            )
        self._wake_nodes(self._nodes_idx, self._nodes_idx, self._envs_idx)

    def _contact_link_index(self, link):
        if isinstance(link, (int, np.integer)) and not isinstance(link, bool):
            idx = int(link)
        elif isinstance(link, RigidLink) and link.solver is self:
            idx = link.idx
        else:
            gs.raise_exception(f"Expected a link from this solver or a global link index, got {link!r}.")
        if not 0 <= idx < self.n_links:
            gs.raise_exception(f"Invalid link index {idx}. Use a global index in [0, {self.n_links}).")
        return idx

    @mutates
    def enable_link_contact(self, link_a, link_b, is_enabled: bool = True):
        """Override contact for two rigid links or their global indices, subject to layer and entity filters."""
        i_a = self._contact_link_index(link_a)
        i_b = self._contact_link_index(link_b)
        if i_a == i_b:
            gs.raise_exception("Cannot enable or disable contact of a link with itself.")
        key = (min(i_a, i_b), max(i_a, i_b))
        self._link_pair_overrides[key] = bool(is_enabled)
        kernel_set_links_pair_enabled(self._compute_links_pair_enabled(), self.mochi_info, self.rigid_config)
        self._wake_nodes(self._nodes_idx, self._nodes_idx, self._envs_idx)

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def n_geoms(self) -> int:
        return len(self._geoms)

    @property
    def n_verts(self) -> int:
        return self._n_verts

    @property
    def n_free_verts(self) -> int:
        return self._n_free_verts

    @property
    def n_fixed_verts(self) -> int:
        return self._n_fixed_verts

    @property
    def n_faces(self) -> int:
        return self._n_faces

    @property
    def n_edges(self) -> int:
        return self._n_edges

    @property
    def n_equalities(self) -> int:
        return len(self._equalities)

    @property
    def geoms(self) -> "gs.List[RigidGeom]":
        """The collision geoms of the solver, as a copy."""
        return gs.List(self._geoms)

    @property
    def equalities(self) -> "gs.List[RigidEquality]":
        """The equality constraints of the solver, as a copy."""
        return gs.List(self._equalities)

    @property
    def n_samples(self):
        return self._n_samples

    # ------------------------------------------------------------------------------------
    # --------------------------------- deformable bodies --------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def is_active(self):
        return self.n_links > 0 or self.n_soft_entities > 0

    @property
    def has_soft(self):
        return self.n_soft_entities > 0

    @property
    def soft_entities(self):
        return self._soft_entities

    @property
    def n_soft_entities(self):
        return len(self._soft_entities)

    @property
    def n_soft_verts(self):
        return sum(entity.n_vertices for entity in self._soft_entities)

    @property
    def n_soft_elems(self):
        return sum(entity.n_elements for entity in self._soft_entities if not (entity.is_shell or entity.is_rod))

    @property
    def n_shell_elems(self):
        return sum(entity.n_elements for entity in self._soft_entities if entity.is_shell)

    @property
    def n_rod_elems(self):
        return sum(entity.n_elements for entity in self._soft_entities if entity.is_rod)

    @property
    def n_rod_stencils(self):
        return sum(entity.n_rod_stencils for entity in self._soft_entities)

    @property
    def n_soft_vverts(self):
        return sum(entity.n_vverts for entity in self._soft_entities)

    @property
    def n_soft_vfaces(self):
        return sum(entity.n_vfaces for entity in self._soft_entities)

    @property
    def n_dofs_total(self):
        """Degrees of freedom of the Newton system: rigid, then 3 per deformable vertex, then one twist per rod
        segment.
        """
        return self.n_dofs + 3 * self.n_soft_verts + self.n_rod_elems

    def _soft_field_of_entity(self, entity, field, envs_idx):
        envs_idx = self._sim.sanitize_envs_idx(envs_idx)
        out = torch.empty((len(envs_idx), entity.n_vertices, 3), dtype=gs.tc_float, device=gs.device)
        kernel_soft_get_vertices_field(envs_idx, entity.v_start, out, field, self.rigid_config)
        return out[0] if self.n_envs == 0 else out

    def _soft_values_of_entity(self, entity, values, envs_idx):
        envs_idx = self._sim.sanitize_envs_idx(envs_idx)
        values = torch.as_tensor(values, dtype=gs.tc_float, device=gs.device)
        if values.ndim == 2:
            values = values[None].expand(len(envs_idx), -1, -1)
        if values.shape != (len(envs_idx), entity.n_vertices, 3):
            gs.raise_exception(
                f"Expected an array of shape ({len(envs_idx)}, {entity.n_vertices}, 3) or ({entity.n_vertices}, 3), "
                f"got {tuple(values.shape)}."
            )
        return envs_idx, values.contiguous()

    def _refresh_nested_state(self):
        """Recompute externally edited environments without advancing their integration history."""
        if self._external_state_dirty_mask.any():
            envs = self._dirty_envs_idx()
            kernel_reset_nested_history(
                envs,
                self.dyn_state,
                self.dyn_info,
                self.mochi_info,
                self.soft_info,
                self.soft_state,
                self.skinned_info,
                self.skinned_state,
                self.rigid_config,
                False,
            )

    def get_soft_entity_state(self, entity, pos, vel):
        if entity.is_nested:
            self._refresh_nested_state()

            envs_idx = self._envs_idx
            kernel_soft_get_vertices_field(
                envs_idx, entity.v_start, pos, self.skinned_state.soft_verts_posed_pos, self.rigid_config
            )
            kernel_soft_get_vertices_field(
                envs_idx, entity.v_start, vel, self.skinned_state.soft_verts_posed_vel, self.rigid_config
            )
            return
        kernel_soft_get_entity_state(entity.v_start, pos, vel, self.soft_state, self.rigid_config)

    def get_soft_vertices_position(self, entity, envs_idx=None):
        if entity.is_nested:
            if self._external_state_dirty_mask.any():
                self._refresh_skinned_kinematics()
            return self._soft_field_of_entity(entity, self.skinned_state.soft_verts_posed_pos, envs_idx)
        return self._soft_field_of_entity(entity, self.soft_state.verts_pos, envs_idx)

    def get_soft_unposed_vertices_position(self, entity, envs_idx=None):
        """Unposed vertex coordinates ``p = x_0 + u`` (equals world positions for non-nested soft entities)."""
        return self._soft_field_of_entity(entity, self.soft_state.verts_pos, envs_idx)

    def get_soft_vertices_velocity(self, entity, envs_idx=None):
        if entity.is_nested:
            self._refresh_nested_state()
            return self._soft_field_of_entity(entity, self.skinned_state.soft_verts_posed_vel, envs_idx)
        return self._soft_field_of_entity(entity, self.soft_state.verts_vel, envs_idx)

    def get_skinned_vertices_position(self, entity, skin_idx: int = 0, envs_idx=None):
        """World positions of an attached articulated LBS or blended outer skin mesh."""
        if not 0 <= skin_idx < entity.n_skins:
            gs.raise_exception(
                f"Skin index {skin_idx} is out of range [0, {entity.n_skins}) for entity '{entity.name}'."
            )
        entry = next(e for e in self._skinned_entries if e["entity"] is entity and e["local_idx"] == skin_idx)
        if self._external_state_dirty_mask.any():
            self._refresh_skinned_kinematics()
        elif self._visual_skinned_dirty and not entry["enable_collision"]:
            self._refresh_visual_skinned_verts()
        envs_idx = self._sim.sanitize_envs_idx(envs_idx)
        n_v = entry["v_end"] - entry["v_start"]
        out = torch.empty((len(envs_idx), n_v, 3), dtype=gs.tc_float, device=gs.device)
        kernel_skinned_get_verts_pos(envs_idx, entry["v_start"], out, self.skinned_state, self.rigid_config)
        return out[0] if self.n_envs == 0 else out

    def get_soft_vertices_contact_force(self, entity, envs_idx=None):
        self._record_contacts()
        return self._soft_field_of_entity(entity, self.soft_state.verts_contact_force, envs_idx)

    def _nested_world_to_local(self, entity, envs_idx, values, *, velocity=False, vertices=None):
        """Invert the per-vertex affine map at the current parent pose.

        At fixed q and qdot, world position and velocity changes both have Jacobian sum(w R).
        Using the instantaneous velocity as the reference removes parent translation and spin.
        """
        local = torch.full_like(values, float("nan"), memory_format=torch.contiguous_format)
        kernel_nested_world_to_local(
            envs_idx,
            vertices if vertices is not None else envs_idx[:, None],
            vertices is not None,
            entity.v_start,
            values.contiguous(),
            local,
            velocity,
            self.dyn_state,
            self.dyn_info,
            self.mochi_info,
            self.soft_state,
            self.skinned_info,
            self.rigid_config,
        )
        if not torch.isfinite(local).all():
            gs.raise_exception(
                f"Cannot convert world coordinates for '{entity.name}'. Check for nonfinite inputs or a singular "
                "skin transform at the current pose. Adjust the pose or bone weights if necessary."
            )
        return local

    def set_soft_vertices_position(self, entity, pos, envs_idx=None):
        envs_idx, pos = self._soft_values_of_entity(entity, pos, envs_idx)
        if entity.is_nested:
            pos = self._nested_world_to_local(entity, envs_idx, pos)
        kernel_soft_set_vertices_positions(envs_idx, entity.v_start, pos, self.soft_state, self.rigid_config)
        self._mark_external_state_dirty(envs_idx)
        self._external_geometry_dirty_mask[tensor_to_array(envs_idx)] = True
        # Setting the configuration of a deformable body clears the error of its environments, as `set_qpos` does.
        self.clear_errno(envs_idx)
        self._is_contacts_recorded = False

    def set_soft_vertices_velocity(self, entity, vel, envs_idx=None):
        envs_idx, vel = self._soft_values_of_entity(entity, vel, envs_idx)
        if entity.is_nested:
            vel = self._nested_world_to_local(entity, envs_idx, vel, velocity=True)
        kernel_soft_set_vertices_velocities(envs_idx, entity.v_start, vel, self.soft_state, self.rigid_config)
        self._mark_external_state_dirty(envs_idx)

    def _per_env_vertices(self, verts_idx, envs_idx):
        """Lay out a vertex set as one row per environment of `envs_idx`, from a set shared by all of them or one per
        environment.
        """
        if verts_idx.ndim == 1:
            return verts_idx[None].expand(len(envs_idx), -1).contiguous()
        if verts_idx.shape[0] != len(envs_idx):
            gs.raise_exception(
                f"A per-environment vertex set must have one row per environment: got {verts_idx.shape[0]} rows "
                f"for {len(envs_idx)} environments."
            )
        return verts_idx.contiguous()

    def set_soft_vertices_fixed(self, entity, verts_idx, is_fixed, envs_idx=None):
        envs_idx = self._sim.sanitize_envs_idx(envs_idx)
        verts_idx = self._per_env_vertices(verts_idx, envs_idx)
        kernel_soft_set_vertices_fixed(
            envs_idx, verts_idx, entity.v_start, int(bool(is_fixed)), self.soft_state, self.rigid_config
        )
        self._mark_external_state_dirty(envs_idx)

    def set_soft_vertices_target(self, entity, verts_idx, pos, envs_idx=None):
        envs_idx = self._sim.sanitize_envs_idx(envs_idx)
        is_shared = verts_idx.ndim == 1
        verts_idx = self._per_env_vertices(verts_idx, envs_idx)
        n_verts = verts_idx.shape[1]
        # A tensor already on the device goes straight to the kernel: this is called every control step.
        pos = torch.as_tensor(pos, dtype=gs.tc_float, device=gs.device)
        if is_shared and pos.shape == (n_verts, 3):
            pos = pos[None].expand(len(envs_idx), -1, -1)
        if pos.shape != (len(envs_idx), n_verts, 3):
            gs.raise_exception(
                f"Expected an array of shape ({len(envs_idx)}, {n_verts}, 3)"
                + (f" or ({n_verts}, 3)" if is_shared else "")
                + f", got {tuple(pos.shape)}."
            )
        if entity.is_nested:
            pos = self._nested_world_to_local(entity, envs_idx, pos, vertices=verts_idx)
        kernel_soft_set_vertices_target(
            envs_idx, verts_idx, entity.v_start, pos.contiguous(), self.soft_state, self.rigid_config
        )
        if self.mochi_config.use_sleeping:
            i_n = len(self._entities) + entity.idx_in_solver
            self._wake_nodes(self._nodes_idx[i_n : i_n + 1], self._nodes_idx, envs_idx)

    @mutates
    def set_soft_entity_contact_params(self, entity, **params):
        material = entity.material
        keys = (
            "penalty_coefficient",
            "friction",
            "penalty_smoothing_half_distance",
            "penalty_threshold",
            "friction_falloff_vel",
            "viscous_friction",
            "normal_viscous_damping",
            "max_alignment_normals",
            "alignment_smoothing_fraction",
            "prefer_elasto_plastic_friction",
            "presliding_displacement",
        )
        updates = {key: params[key] for key in keys if params.get(key) is not None}
        updated_material = material
        if updates:
            # Materials are frozen in Genesis 1.5.1 (#3859): validate an updated copy before mutating state.
            updated_material = type(material).model_validate({**material.model_dump(), **updates})
            if updated_material.prefer_elasto_plastic_friction and not self._has_elasto_plastic_friction:
                gs.raise_exception(
                    "Cannot enable `prefer_elasto_plastic_friction=True` after build when no entity enabled it at "
                    "build time (anchor buffers are allocated at build). Set `prefer_elasto_plastic_friction=True` on "
                    "at least one material before `scene.build()`."
                )
            entity._spec = entity._spec._held_copy(update={"material": updated_material})
            entity._desc.spec = entity._spec
        values = [float(getattr(updated_material, key)) for key in keys]
        kernel_soft_set_entity_contact_params(
            entity.idx_in_solver, self._pc_hash_cell, np.array(values, dtype=gs.np_float), self.soft_info
        )
        self._wake_nodes(self._nodes_idx, self._nodes_idx, self._envs_idx)
        self._is_contacts_recorded = False


# Like Genesis's RigidScopedRenderContext, we must repeat the generic base with the concrete owner.
# Genesis reads __orig_bases__ at runtime. Omitting it replaces the renderer for every KinematicSolver.
class MochiScopedRenderContext(KinematicScopedRenderContext, ScopedRenderContext[MochiSolver]):  # ty: ignore[invalid-generic-class]
    """The visual geoms of the MochiSolver's rigid bodies, posed by their link as a kinematic solver's are, and the
    surfaces of its deformable bodies.

    Each render vertex of a deformable surface is written from the simulated vertices by `_update_soft_render`, as the
    surface is read after its vertices moved: a step, or a setter of them.
    """

    owner: MochiSolver

    def build(self) -> None:
        super().build()
        solver = self.owner
        self._has_soft_shapes = solver.is_active and solver.has_soft and solver.n_soft_vverts > 0
        self._has_skinned_shapes = (
            solver.is_active
            and solver._has_skinned
            and solver._n_skin_verts > 0
            and any(entry["visible"] for entry in solver._skinned_entries)
        )
        extra_shapes = []
        if self._has_soft_shapes:
            # Every surface views the render vertices of the whole solver, so that a renderer reads them once for all
            verts = ArrayRef(solver._soft_vverts_render)
            for entity in solver.soft_entities:
                for vgeom in entity.vgeoms:
                    surface = vgeom.surface
                    if any(isinstance(texture, gs.textures.DynamicTexture) for _, texture in surface):
                        gs.raise_exception(
                            f"Deformable Mochi entity '{entity.name}' declares a gs.textures.DynamicTexture on its "
                            "surface, which the MochiSolver does not draw. Give it a static texture or a color instead."
                        )
                    extra_shapes.append(
                        DynamicMesh(
                            vgeom.vmesh.faces,
                            surface,
                            verts,
                            vgeom.uvs,
                            vgeom.seg_keys,
                            verts_idx=torch.arange(
                                vgeom.vvert_start, vgeom.vvert_end, dtype=gs.tc_int, device=gs.device
                            ),
                            roles=ShapeRoles.of(entity.idx, is_looks=True, is_debug=False),
                            invalidated_by={solver: (StateChange.GEOMETRY,)},
                        )
                    )
        if self._has_skinned_shapes:
            skin_verts = ArrayRef(solver._skinned_vverts_render)
            for entry in solver._skinned_entries:
                if not entry["visible"]:
                    continue
                entity = entry["entity"]
                surface = entry["surface"] if entry["surface"] is not None else entity.surface
                if surface is None:
                    surface = gs.surfaces.Default()
                if any(isinstance(texture, gs.textures.DynamicTexture) for _, texture in surface):
                    gs.raise_exception(
                        f"Skinned mesh on Mochi entity '{entity.name}' declares a gs.textures.DynamicTexture on its "
                        "surface, which the MochiSolver does not draw. Give it a static texture or a color instead."
                    )
                faces_t = torch.as_tensor(entry["faces"], dtype=gs.tc_int, device=gs.device)
                extra_shapes.append(
                    DynamicMesh(
                        faces_t,
                        surface,
                        skin_verts,
                        entry["uvs"],
                        None,
                        verts_idx=torch.arange(entry["v_start"], entry["v_end"], dtype=gs.tc_int, device=gs.device),
                        roles=ShapeRoles.of(entity.idx, is_looks=True, is_debug=False),
                        invalidated_by={solver: (StateChange.GEOMETRY,)},
                    )
                )
        if extra_shapes:
            self._shapes = (*self._shapes, *extra_shapes)

    def update_shapes(self, envs_idx: torch.Tensor | None, view: str) -> tuple[Shape, ...]:
        # The render vertices of every environment are written at once, as the kinematic solver places its visual geoms
        if envs_idx is not None:
            if self._has_soft_shapes:
                self.owner._update_soft_render()
            if self._has_skinned_shapes:
                self.owner._update_skinned_render()
        return super().update_shapes(envs_idx, view)


@qd.kernel
def _kernel_activate_all_envs(mochi_state: MochiState, rigid_config: qd.template()):
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.ALL))
    for i_b in range(mochi_state.is_active.shape[0]):
        mochi_state.is_active[i_b] = True
        mochi_state.ls_is_done[i_b] = False


@qd.kernel
def _kernel_get_collider_distances(
    geom_idx: qd.i32,
    env_idx: qd.i32,
    points: qd.types.ndarray(),
    distances: qd.types.ndarray(),
    gradients: qd.types.ndarray(),
    is_valid: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    sdf_info: SDFInfo,
    mochi_info: MochiInfo,
    mochi_config: qd.template(),
):
    for i_p in range(points.shape[0]):
        pos_world = qd.Vector([points[i_p, 0], points[i_p, 1], points[i_p, 2]], dt=gs.qd_float)
        pos_g = dyn_state.geoms.pos[geom_idx, env_idx]
        quat_g = dyn_state.geoms.quat[geom_idx, env_idx]
        pos_geom = gu.qd_inv_transform_by_trans_quat(pos_world, pos_g, quat_g)
        valid, sd, grad = query_collider(geom_idx, pos_geom, dyn_info.geoms, mochi_info.geoms, sdf_info, mochi_config)
        grad_world = gu.qd_transform_by_quat(grad, quat_g)
        distances[i_p] = sd
        is_valid[i_p] = valid
        for k in qd.static(range(3)):
            gradients[i_p, k] = grad_world[k]
