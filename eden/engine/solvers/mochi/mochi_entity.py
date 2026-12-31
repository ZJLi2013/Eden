from typing import TYPE_CHECKING

import genesis as gs
import numpy as np
import torch
from genesis.engine.entities.rigid_entity import RigidEntity

from eden.engine.solvers.mochi import materials as mochi_materials
from eden.engine.solvers.mochi.skinned import parse_skinning_weights

if TYPE_CHECKING:
    from eden.engine.solvers.mochi import MochiSolver


def filter_entity_contacts(solver, entity, with_entity, exclude_self_contact, is_padded):
    """Contact points of the solver involving `entity` (and `with_entity`), see `MochiEntity.get_contacts`."""
    contact_data = solver.get_contacts(as_tensor=True, to_torch=True, is_padded=is_padded)
    n_contacts = contact_data["n_contacts"] if is_padded else None
    if is_padded:
        del contact_data["n_contacts"]

    logical_operation = torch.logical_xor if exclude_self_contact else torch.logical_or
    if with_entity is not None and entity.idx == with_entity.idx:
        if exclude_self_contact:
            gs.raise_exception("`with_entity` is self but `exclude_self_contact` is True.")
        logical_operation = torch.logical_and

    valid_mask = logical_operation(contact_data["entity_a"] == entity.idx, contact_data["entity_b"] == entity.idx)
    if with_entity is not None and entity.idx != with_entity.idx:
        valid_mask = torch.logical_and(
            valid_mask,
            torch.logical_or(contact_data["entity_a"] == with_entity.idx, contact_data["entity_b"] == with_entity.idx),
        )
    if n_contacts is not None:
        slots = torch.arange(valid_mask.shape[-1], device=valid_mask.device)
        if solver.n_envs == 0:
            valid_mask = torch.logical_and(valid_mask, slots < n_contacts.reshape(()))
        else:
            valid_mask = torch.logical_and(valid_mask, slots[None, :] < n_contacts[:, None])

    if solver.n_envs == 0 and not is_padded:
        contact_data = {key: value[valid_mask] for key, value in contact_data.items()}
    else:
        contact_data["valid_mask"] = valid_mask
    return contact_data


class MochiEntity(RigidEntity):
    """
    Rigid entity simulated by the MochiSolver.

    Loading, kinematics, pose/velocity access and joint control are shared with RigidEntity. Contact is the solver's
    smooth penalty model, so the contact readback exposes the sample-based contact points; the mass-matrix and
    constraint-solver specific accessors of the rigid solver are unavailable.
    """

    _solver: "MochiSolver"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._skinned_meshes: list[dict] = []

    @property
    def skinned_meshes(self) -> list[dict]:
        """Articulated LBS / blended outer skin registrations attached to this entity."""
        return self._skinned_meshes

    @property
    def n_skins(self) -> int:
        return len(self._skinned_meshes)

    def attach_skinned_mesh(
        self,
        verts,
        faces,
        *,
        link=None,
        bone_links=None,
        bone_weights=None,
        contact_layer: str | None = None,
        enable_collision: bool = True,
        surface=None,
        uvs=None,
        visible: bool = True,
        blend_soft_entities=None,
        blend_soft_verts=None,
        blend_soft_entity_idx=None,
        blend_weights=None,
        **contact_params,
    ) -> int:
        """Attach an articulated Linear Blend Skinned (LBS) surface mesh — optionally blended over nested soft actors —
        to this entity (pre-build only).

        Vertices are authored in world coordinates at the build configuration (every joint at zero / initial qpos).
        Under joint motion, each vertex transforms as ``x_i = sum_k w_{ik} T_{l_k}(q) T_{l_k,0}^{-1} p_i``, where
        ``p_i = x_{i,0}`` for a pure LBS skin (Phase 5a) or ``p_i = x_{i,0} + alpha_i u_{s(i)}`` when blended over
        nested soft actor vertices (Phase 5c). Contact samples on the triangle surface probe rigid colliders and pull
        residuals and Gauss-Newton Hessians back into both joint DOFs and blended nested soft DOFs.

        Each row of bone weights must sum to one within 1e-6. Explicit penalty threshold, smoothing half-distance,
        maximum normal alignment and alignment smoothing overrides replace the corresponding collider settings.
        Omitted fields retain the collider defaults.

        Optional ``uvs`` of shape ``(V, 2)`` supply per-vertex texture coordinates (top-left image V convention,
        matching Genesis's ``ImageTexture`` and ``DynamicMesh``; flip ``1 - v`` when importing glTF UVs) for textured
        surfaces. Set ``visible=False`` to attach a physics-only collision skin without creating a render shape (for
        instance, when pairing a coarse collision skin with a higher-resolution ``enable_collision=False`` visual skin,
        whose vertex positions update lazily on render or readback rather than every Newton iteration). At least one of
        ``enable_collision`` or ``visible`` must be True.

        Returns the entity-local skin index.
        """
        if self._is_built:
            gs.raise_exception("Skinned meshes must be attached before the scene is built.")
        if not isinstance(enable_collision, (bool, np.bool_)):
            gs.raise_exception(
                f"`enable_collision` must be a bool, got {type(enable_collision).__name__} ({enable_collision!r})."
            )
        if not isinstance(visible, (bool, np.bool_)):
            gs.raise_exception(f"`visible` must be a bool, got {type(visible).__name__} ({visible!r}).")
        if not enable_collision and not visible:
            gs.raise_exception(
                "At least one of `enable_collision` or `visible` must be True in `attach_skinned_mesh`; "
                "a skin with both False neither collides nor renders."
            )
        if surface is not None and not isinstance(surface, gs.surfaces.Surface):
            gs.raise_exception(
                f"`surface` must be a gs.surfaces.Surface or None, got {type(surface).__name__} ({surface!r}). "
                "Pass gs.surfaces.Default(...) or another gs.surfaces.Surface subclass."
            )
        verts_arr = np.asarray(verts, dtype=gs.np_float)
        faces_arr = np.asarray(faces, dtype=gs.np_int)
        if verts_arr.ndim != 2 or verts_arr.shape[1] != 3 or len(verts_arr) == 0:
            gs.raise_exception(f"`verts` must have shape (V, 3) with V >= 1, got {verts_arr.shape}.")
        if not np.isfinite(verts_arr).all():
            gs.raise_exception("`verts` must contain finite coordinates.")
        if faces_arr.ndim != 2 or faces_arr.shape[1] != 3 or len(faces_arr) == 0:
            gs.raise_exception(f"`faces` must have shape (F, 3) with F >= 1, got {faces_arr.shape}.")
        if faces_arr.min() < 0 or faces_arr.max() >= len(verts_arr):
            gs.raise_exception(f"`faces` indices must lie in [0, {len(verts_arr)}).")
        uvs_arr = None
        if uvs is not None:
            uvs_arr = np.asarray(uvs, dtype=np.float32)
            if uvs_arr.shape != (len(verts_arr), 2):
                gs.raise_exception(f"`uvs` must have shape ({len(verts_arr)}, 2), got {uvs_arr.shape}.")
            if not np.isfinite(uvs_arr).all():
                gs.raise_exception("`uvs` must contain finite texture coordinates.")

        bone_start, bone_end, bone_link, bone_weight = parse_skinning_weights(
            len(verts_arr), self, link=link, bone_links=bone_links, bone_weights=bone_weights
        )

        # Validate optional contact-parameter overrides against Mochi Rigid material rules.
        valid_override_keys = {
            "penalty_coefficient",
            "friction",
            "penalty_smoothing_half_distance",
            "penalty_threshold",
            "friction_falloff_vel",
            "prefer_elasto_plastic_friction",
            "presliding_displacement",
            "viscous_friction",
            "normal_viscous_damping",
            "max_alignment_normals",
            "alignment_smoothing_fraction",
            "boundary_subsampling_density",
            "boundary_subsampling_strategy",
        }
        unknown_keys = set(contact_params) - valid_override_keys
        if unknown_keys:
            gs.raise_exception(
                f"Unknown contact parameter override(s) {sorted(unknown_keys)} in `attach_skinned_mesh`; "
                f"supported overrides are {sorted(valid_override_keys)}."
            )
        if contact_params:
            mochi_materials.Rigid.model_validate(contact_params)

        # Validate optional 5c blending over nested soft actors.
        has_blending = blend_weights is not None or blend_soft_entities is not None or blend_soft_verts is not None
        blend_spec = None
        if has_blending:
            if blend_soft_entities is None or blend_soft_verts is None or blend_weights is None:
                gs.raise_exception(
                    "Blended skins require `blend_soft_entities`, `blend_soft_verts`, and `blend_weights` together."
                )
            if not isinstance(blend_soft_entities, (list, tuple)):
                soft_list = [blend_soft_entities]
            else:
                soft_list = list(blend_soft_entities)
            if not soft_list:
                gs.raise_exception("`blend_soft_entities` must be non-empty when blending is enabled.")
            for soft_ent in soft_list:
                if not getattr(soft_ent, "is_nested", False):
                    gs.raise_exception(
                        f"Blended skin target '{getattr(soft_ent, 'name', soft_ent)}' is not a nested soft actor. "
                        "Call `attach_nested(...)` on the soft entity before attaching the blended skin."
                    )
                if soft_ent.nested_spec["parent_entity"] is not self:
                    gs.raise_exception(
                        f"Blended skin target '{soft_ent.name}' is nested under "
                        f"'{soft_ent.nested_spec['parent_entity'].name}', not '{self.name}'."
                    )
            bw = np.asarray(blend_weights, dtype=gs.np_float).reshape((-1,))
            bv = np.asarray(blend_soft_verts, dtype=gs.np_int).reshape((-1,))
            if len(bw) != len(verts_arr) or len(bv) != len(verts_arr):
                gs.raise_exception(
                    f"`blend_weights` ({len(bw)}) and `blend_soft_verts` ({len(bv)}) must match `verts` ({len(verts_arr)})."
                )
            if not np.isfinite(bw).all() or (bw < 0.0).any() or (bw > 1.0).any():
                gs.raise_exception("`blend_weights` must be finite values in [0, 1].")
            if blend_soft_entity_idx is None:
                if len(soft_list) != 1:
                    gs.raise_exception(
                        "`blend_soft_entity_idx` is required when `blend_soft_entities` has more than one entity."
                    )
                be = np.zeros(len(verts_arr), dtype=gs.np_int)
            else:
                be = np.asarray(blend_soft_entity_idx, dtype=gs.np_int).reshape((-1,))
                if len(be) != len(verts_arr):
                    gs.raise_exception(
                        f"`blend_soft_entity_idx` length ({len(be)}) must match `verts` ({len(verts_arr)})."
                    )
            for i_v in range(len(verts_arr)):
                if bw[i_v] > 0.0:
                    e_i = int(be[i_v])
                    v_i = int(bv[i_v])
                    if not 0 <= e_i < len(soft_list):
                        gs.raise_exception(
                            f"Blended vertex {i_v} references soft entity index {e_i} outside [0, {len(soft_list)})."
                        )
                    if not 0 <= v_i < soft_list[e_i].n_vertices:
                        gs.raise_exception(
                            f"Blended vertex {i_v} references soft vertex {v_i} outside "
                            f"[0, {soft_list[e_i].n_vertices}) of '{soft_list[e_i].name}'."
                        )
            blend_spec = {
                "soft_entities": soft_list,
                "soft_entity_idx": be,
                "soft_verts": bv,
                "weights": bw,
            }

        skin_idx = len(self._skinned_meshes)
        self._skinned_meshes.append(
            {
                "verts": verts_arr.copy(),
                "faces": faces_arr.copy(),
                "bone_start": bone_start,
                "bone_end": bone_end,
                "bone_link": bone_link,
                "bone_weight": bone_weight,
                "contact_layer": contact_layer,
                "enable_collision": bool(enable_collision),
                "surface": surface,
                "uvs": None if uvs_arr is None else uvs_arr.copy(),
                "visible": bool(visible),
                "contact_params": dict(contact_params),
                "blend": blend_spec,
            }
        )
        return skin_idx

    def attach_nested_soft_actor(
        self,
        soft_entity,
        constrained_verts,
        *,
        link=None,
        bone_links=None,
        bone_weights=None,
        stress_mode: str = "auto",
        inertia_mode: str = "posed",
        gravity_mode: str = "posed",
        has_stress: bool = True,
        has_inertia: bool = True,
        has_gravity: bool | None = None,
        disable_parent_link_contact: bool = True,
    ) -> None:
        """Attach a tetrahedral ``MochiSoftEntity`` as a nested soft actor in this entity's skinned coordinate frame."""
        soft_entity.attach_nested(
            self,
            constrained_verts,
            link=link,
            bone_links=bone_links,
            bone_weights=bone_weights,
            stress_mode=stress_mode,
            inertia_mode=inertia_mode,
            gravity_mode=gravity_mode,
            has_stress=has_stress,
            has_inertia=has_inertia,
            has_gravity=has_gravity,
            disable_parent_link_contact=disable_parent_link_contact,
        )

    def get_skinned_vertices_position(self, skin_idx: int = 0, envs_idx=None) -> torch.Tensor:
        """World positions of the vertices of skinned mesh ``skin_idx``, shape (V, 3) or (n_envs, V, 3)."""
        if not 0 <= skin_idx < len(self._skinned_meshes):
            gs.raise_exception(
                f"Skin index {skin_idx} out of range [0, {len(self._skinned_meshes)}) for entity '{self.name}'."
            )
        return self._solver.get_skinned_vertices_position(self, skin_idx, envs_idx)

    def get_contacts(self, with_entity=None, exclude_self_contact=False, is_padded=False):
        """
        Returns the contact points of the current geometry, filtered to those involving this entity (and `with_entity`
        if given). They are computed on the first read after a `scene.step()` and kept until the next step. The setters
        that place geoms or vertices at once discard them, so the next read computes them again: `set_pos` / `set_quat`
        on an entity whose move carries a fixed link with collision geoms, a state restore, and the soft vertex and
        soft contact-parameter setters. After any other setter (`set_qpos`, `set_pos` on a free body or on a fixed base
        carrying only movable geoms) the geoms, and so the contacts, follow at the next step.

        Skin samples report their parent entity and geom_a = -1. A sample influenced by multiple links has
        link_a = -1 and contributes to each link's contact force according to its interpolated bone weights.

        A contact point is a sample of the collision surface of side A pressed into the distance field of side B
        (a rigid geom, or a deformable body). The returned dict has the keys 'entity_a', 'entity_b' (scene entity
        indices), 'link_a', 'link_b', 'geom_a', 'geom_b' (-1 for a deformable side), 'verts_a', 'bary_a', 'verts_b',
        'bary_b' (entity-local vertices and weights a deformable side is spread over, -1 padded), 'position', 'normal'
        (unit, pointing away from B), 'distance' (signed, negative when penetrating), 'force_a' (force on A),
        'force_b' (= -force_a), 'weight' (surface measure the sample stands for) and, for a parallelized scene or
        with `is_padded`, 'valid_mask'. Shapes are (n_envs, n_contacts, ...) for a parallelized scene and
        (n_contacts, ...) otherwise; an unparallelized scene without `is_padded` keeps only the matching contacts.
        """
        return filter_entity_contacts(self._solver, self, with_entity, exclude_self_contact, is_padded)

    def get_links_net_contact_force(self, envs_idx=None):
        self._solver._record_contacts()
        return super().get_links_net_contact_force(envs_idx)

    def set_contact_params(
        self,
        *,
        penalty_coefficient=None,
        friction=None,
        penalty_smoothing_half_distance=None,
        penalty_threshold=None,
        friction_falloff_vel=None,
        prefer_elasto_plastic_friction=None,
        presliding_displacement=None,
        viscous_friction=None,
        normal_viscous_damping=None,
        max_alignment_normals=None,
        alignment_smoothing_fraction=None,
        links_idx_local=None,
    ):
        """
        Update the contact parameters of the collision geoms of the given links (all links by default). See
        `eden.engine.solvers.mochi.materials.Rigid` for the meaning of each parameter.
        """
        links_idx = self._get_global_idx(links_idx_local, self.n_links, self._link_start, unsafe=True)
        self._solver.set_links_contact_params(
            links_idx,
            penalty_coefficient=penalty_coefficient,
            friction=friction,
            penalty_smoothing_half_distance=penalty_smoothing_half_distance,
            penalty_threshold=penalty_threshold,
            friction_falloff_vel=friction_falloff_vel,
            prefer_elasto_plastic_friction=prefer_elasto_plastic_friction,
            presliding_displacement=presliding_displacement,
            viscous_friction=viscous_friction,
            normal_viscous_damping=normal_viscous_damping,
            max_alignment_normals=max_alignment_normals,
            alignment_smoothing_fraction=alignment_smoothing_fraction,
        )

    def set_friction(self, friction):
        self.set_contact_params(friction=friction)

    def set_has_gravity(self, has_gravity):
        """Enable or disable gravity on every link of the entity."""
        links_idx = self._get_global_idx(None, self.n_links, self._link_start, unsafe=True)
        self._solver.set_links_has_gravity(links_idx, has_gravity)

    def _raise_unsupported(self, name):
        gs.raise_exception(f"`{name}` is not supported by entities simulated by the MochiSolver.")

    def get_dofs_force(self, dofs_idx_local=None, envs_idx=None):
        self._raise_unsupported("get_dofs_force")

    def get_mass_mat(self, envs_idx=None, decompose=False):
        self._raise_unsupported("get_mass_mat")

    def set_friction_ratio(self, friction_ratio, links_idx_local=None, envs_idx=None):
        self._raise_unsupported("set_friction_ratio")

    def set_friction_torsional(self, friction_torsional):
        self._raise_unsupported("set_friction_torsional")

    def set_friction_rolling(self, friction_rolling):
        self._raise_unsupported("set_friction_rolling")

    def set_mass_shift(self, mass_shift, links_idx_local=None, envs_idx=None):
        self._raise_unsupported("set_mass_shift")

    def set_COM_shift(self, com_shift, links_idx_local=None, envs_idx=None):
        self._raise_unsupported("set_COM_shift")

    def apply_links_external_wrench(self, *args, **kwargs):
        self._raise_unsupported("apply_links_external_wrench")

    def detect_collision(
        self, envs_idx=None, with_entity=None, exclude_self_contact: bool = False, is_padded: bool = False
    ):
        self._raise_unsupported("detect_collision")

    def plan_path(self, *args, **kwargs):
        self._raise_unsupported("plan_path")

    def get_kinetic_energy(self, envs_idx=None):
        self._raise_unsupported("get_kinetic_energy")

    def get_potential_energy(self, envs_idx=None):
        self._raise_unsupported("get_potential_energy")

    def get_total_energy(self, envs_idx=None):
        self._raise_unsupported("get_total_energy")

    def get_links_acc(self, links_idx_local=None, envs_idx=None):
        self._raise_unsupported("get_links_acc")

    def get_links_acc_ang(self, links_idx_local=None, envs_idx=None):
        self._raise_unsupported("get_links_acc_ang")

    def get_AABB(self, envs_idx=None, *, allow_fast_approx: bool = False):
        self._raise_unsupported("get_AABB")

    def get_verts(self):
        self._raise_unsupported("get_verts")

    def set_geoms_friction_ratio(self, friction_ratio, geoms_idx_local=None, envs_idx=None):
        self._raise_unsupported("set_geoms_friction_ratio")
