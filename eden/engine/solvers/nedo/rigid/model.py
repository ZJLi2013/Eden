"""The host model of the NeDO bodies: Genesis rigid entity descriptions turned into Newton's model arrays.

NeDO owns its bodies (spec section 12): a NeDO rigid entity (``NedoRigidSpec``) is parsed by Genesis'
``RigidEntityDescription.resolve`` from any rigid morph (``gs.morphs.Box``, ``Sphere``, ``Cylinder``, ``MJCF``,
``URDF``), and :func:`build_rigid_model` turns the descriptions of the scene's NeDO rigid entities, with the fixed geoms
of the RigidSolver the bodies collide with, into the arrays Newton's ``ModelBuilder.finalize`` and ``SolverVBD``'s
constructor make for the same bodies: bodies, joints and their VBD constraint rows, shapes, the shape pairs that may
touch, and the graph, objects and groups of NeDO rigid (``PR/rigid:45-149``). The six rigid examples of newton-neural
PR 8 rebuilt from Genesis morphs give the arrays of their recorded ``model.pt`` (``tests/engine/solvers/nedo/
rigid/test_model.py``).

Each link of an entity is one body, entity after entity in link order, and joint ``j`` has body ``j`` as its child.
A link's joint maps to Newton's: FREE to FREE and a root with no joint (``fixed=True``) to FIXED, both with parent -1;
REVOLUTE, PRISMATIC and SPHERICAL to REVOLUTE, PRISMATIC and BALL; a link with no joint below another to FIXED. Frames:

- the body pose is the link origin, Genesis' ``link.pos`` / ``link.quat`` composed down the tree (a root's holds the
  morph pose);
- ``body_com`` is ``inertial_pos``, ``body_inertia`` ``R I R^T`` with ``R`` from ``inertial_quat``;
- ``joint_X_c`` is the joint anchor in the child frame (``joint.pos``), and ``joint_X_p`` the same point in the parent
  frame, ``link.pos + R(link.quat) joint.pos``. Its rotation is ``link.quat`` for FIXED, REVOLUTE and PRISMATIC joints,
  so the joint axis, stated in the child frame by Genesis, is the axis in both joint frames at the rest pose; BALL,
  FREE and DISTANCE rows read no joint rotation, and theirs is the identity, as Newton's builder gives;
- a shape's transform is the geom pose in its link frame; a RigidSolver geom is a static shape (body -1) whose
  transform is its world pose at the build.

Genesis re-expresses an aligned free root in its centre of mass and principal axes (``_align_free_roots``); the model
undoes it, so that a body's frame is the frame the morph authored (spec 12.6).

Numbers are computed in float64 and stored in float32, as the GPU arrays hold them. Quaternions are Eden's canonical
wxyz in every array here, and poses are 7-vectors ``(px, py, pz, qw, qx, qy, qz)``.
"""

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING

import genesis as gs
import numpy as np
from genesis.utils import geom as gu

from eden.engine.solvers.nedo.data import BODY_FLAG_DYNAMIC, BODY_FLAG_KINEMATIC

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity.description import RigidEntityDescription

#: Newton's ``GeoType`` codes of the shapes NeDO bodies take (``NW/geometry/types.py``).
GEO_PLANE = 1
GEO_SPHERE = 3
GEO_CAPSULE = 4
GEO_CYLINDER = 6
GEO_BOX = 7
#: Newton's ``JointType`` codes (``NW/sim/enums.py``).
JOINT_PRISMATIC = 0
JOINT_REVOLUTE = 1
JOINT_BALL = 2
JOINT_FIXED = 3
JOINT_FREE = 4
JOINT_DISTANCE = 5
#: The joints of one coordinate and one DOF, which a drive target moves.
JOINTS_ONE_DOF = (JOINT_PRISMATIC, JOINT_REVOLUTE)
#: VBD's scalar constraint rows per joint type (``SolverVBD._init_joint_constraint_layout``, ``NW/vbd:2097-2160``);
#: DISTANCE is hidden from VBD as FREE (``PR/vbd_access``).
JOINT_ROWS_OF_TYPE = {
    JOINT_PRISMATIC: 3,
    JOINT_REVOLUTE: 3,
    JOINT_BALL: 1,
    JOINT_FIXED: 2,
    JOINT_FREE: 0,
    JOINT_DISTANCE: 0,
}
#: Newton's bound of an unlimited joint coordinate (``MAXVAL``, ``NW/core/types.py:72``).
JOINT_LIMIT_NONE = 1.0e10
#: Newton's bounding radius of an infinite plane (``compute_shape_radius``).
PLANE_RADIUS = 1.0e6
#: Values of the grouping of NeDO rigid's step scales (``PR/rigid:81``, ``NedoOptions.rigid_scale_by``): every body of
#: an environment, or each object.
RIGID_SCALE_BY = ("world", "articulation")

#: Genesis' geom types a NeDO body or a static shape may take, with Newton's code.
_GEO_OF_GEOM = {
    gs.GEOM_TYPE.PLANE: GEO_PLANE,
    gs.GEOM_TYPE.SPHERE: GEO_SPHERE,
    gs.GEOM_TYPE.CAPSULE: GEO_CAPSULE,
    gs.GEOM_TYPE.CYLINDER: GEO_CYLINDER,
    gs.GEOM_TYPE.BOX: GEO_BOX,
}
#: Genesis' joint types and Newton's.
_JOINT_OF_JOINT = {
    gs.JOINT_TYPE.FIXED: JOINT_FIXED,
    gs.JOINT_TYPE.REVOLUTE: JOINT_REVOLUTE,
    gs.JOINT_TYPE.PRISMATIC: JOINT_PRISMATIC,
    gs.JOINT_TYPE.SPHERICAL: JOINT_BALL,
    gs.JOINT_TYPE.FREE: JOINT_FREE,
}


@dataclasses.dataclass(frozen=True)
class NedoRigidModel:
    """
    The NeDO bodies of a scene as Newton's model and SolverVBD hold them, on the host.

    Array names are Newton's (``model.<name>``, ``solver.<name>``), shapes as listed, float arrays float32 and index
    arrays int32. ``B`` bodies, ``J`` joints (``J == B``), ``D`` joint DOFs, ``C`` joint coordinates, ``R`` VBD rows,
    ``S`` shapes, ``P`` shape pairs, ``O`` objects, ``G`` step-scale groups.

    Bodies: ``body_q`` (B, 7) the authored pose, ``body_qd`` (B, 6) the initial velocity, ``body_com`` (B, 3),
    ``body_mass`` (B,), ``body_inv_mass`` (B,), ``body_inertia`` / ``body_inv_inertia`` (B, 3, 3),
    ``body_inv_mass_effective`` / ``body_inv_inertia_effective`` (0 for a kinematic body or a body of zero mass),
    ``body_flags`` (B,) ``BODY_FLAG_DYNAMIC`` or ``BODY_FLAG_KINEMATIC``, ``body_entity`` (B,) the NeDO entity, by its
    index among the solver's entities, and ``body_shape_start`` / ``body_shape_end`` (B,) the range of its shapes.

    Joints: ``joint_type``, ``joint_parent``, ``joint_child`` (J,), ``joint_X_p`` / ``joint_X_c`` (J, 7),
    ``joint_q_start`` / ``joint_qd_start`` (J + 1,), ``joint_dof_dim`` (J, 2), ``joint_enabled`` (J,),
    ``joint_articulation`` (J,); per DOF ``joint_axis`` (D, 3), ``joint_target_ke``, ``joint_target_kd``,
    ``joint_limit_lower``, ``joint_limit_upper``, ``joint_limit_ke``, ``joint_limit_kd``, ``joint_target_qd``,
    ``joint_rest_angle`` (D,), Genesis' actuator bounds ``joint_force_range`` (D, 2) and passive parameters
    ``joint_passive`` (D, 3) for stiffness, damping and armature, ``joint_spring_ref`` (D,) for spring equilibrium; per coordinate
    ``joint_target_q`` (C,), the initial targets; VBD's rows
    ``joint_constraint_start`` / ``joint_constraint_dim`` (J,) and ``joint_material_k`` / ``joint_penalty_kd`` (R,).

    Shapes: ``shape_type`` (Newton ``GeoType``), ``shape_body`` (-1 for a static shape), ``shape_transform`` (S, 7),
    ``shape_scale`` (S, 3), ``shape_collision_radius``, ``shape_margin``, ``shape_gap``, ``shape_material_ke``,
    ``shape_material_kd``, ``shape_material_mu`` (S,), ``shape_collider`` (S,) the stage 1 collider of a static shape,
    -1 for a body's, and ``shape_contact_pairs`` (P, 2).

    Joint wrench gather: ``body_joint_ptr`` (B + 1,) and ``body_joint_entry``, each entry ``2 * joint + side`` (side 0
    the child, 1 the parent), in joint order.

    NeDO rigid (``PR/rigid:45-149``): ``body_object`` (B,) (``body_objects``), ``body_group`` (B,), ``object_count``,
    ``group_count``, ``object_body_ptr`` (O + 1,) / ``object_bodies`` (B,) the bodies of each object in body order,
    ``graph_pairs`` (E, 2) the (parent, child) of the joints the network's graph joins, ``body_free`` (B,) bool.
    """

    body_q: np.ndarray
    body_qd: np.ndarray
    body_com: np.ndarray
    body_mass: np.ndarray
    body_inv_mass: np.ndarray
    body_inertia: np.ndarray
    body_inv_inertia: np.ndarray
    body_inv_mass_effective: np.ndarray
    body_inv_inertia_effective: np.ndarray
    body_flags: np.ndarray
    body_entity: np.ndarray
    body_shape_start: np.ndarray
    body_shape_end: np.ndarray

    joint_type: np.ndarray
    joint_parent: np.ndarray
    joint_child: np.ndarray
    joint_X_p: np.ndarray
    joint_X_c: np.ndarray
    joint_q_start: np.ndarray
    joint_qd_start: np.ndarray
    joint_dof_dim: np.ndarray
    joint_enabled: np.ndarray
    joint_articulation: np.ndarray
    joint_axis: np.ndarray
    joint_target_ke: np.ndarray
    joint_target_kd: np.ndarray
    joint_force_range: np.ndarray
    joint_passive: np.ndarray
    joint_spring_ref: np.ndarray
    joint_limit_lower: np.ndarray
    joint_limit_upper: np.ndarray
    joint_limit_ke: np.ndarray
    joint_limit_kd: np.ndarray
    joint_target_q: np.ndarray
    joint_target_qd: np.ndarray
    joint_rest_angle: np.ndarray
    joint_constraint_start: np.ndarray
    joint_constraint_dim: np.ndarray
    joint_material_k: np.ndarray
    joint_penalty_kd: np.ndarray

    shape_type: np.ndarray
    shape_body: np.ndarray
    shape_transform: np.ndarray
    shape_scale: np.ndarray
    shape_collision_radius: np.ndarray
    shape_margin: np.ndarray
    shape_gap: np.ndarray
    shape_material_ke: np.ndarray
    shape_material_kd: np.ndarray
    shape_material_mu: np.ndarray
    shape_collider: np.ndarray
    shape_contact_pairs: np.ndarray

    body_joint_ptr: np.ndarray
    body_joint_entry: np.ndarray

    body_object: np.ndarray
    body_group: np.ndarray
    object_count: int
    group_count: int
    object_body_ptr: np.ndarray
    object_bodies: np.ndarray
    graph_pairs: np.ndarray
    body_free: np.ndarray

    @property
    def body_count(self) -> int:
        return len(self.body_mass)

    @property
    def joint_count(self) -> int:
        return len(self.joint_type)

    @property
    def joint_dof_count(self) -> int:
        return len(self.joint_axis)

    @property
    def joint_coord_count(self) -> int:
        return len(self.joint_target_q)

    @property
    def joint_row_count(self) -> int:
        return len(self.joint_material_k)

    @property
    def shape_count(self) -> int:
        return len(self.shape_type)


# ---------------------------------------------------------------------------------------------------------------------
# Inputs: the links of a NeDO rigid entity as authored, and the static geoms of the RigidSolver
# ---------------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class AuthoredGeom:
    """A geom of a link in the frame the morph authored: Genesis' type and size data, and its pose in the link frame
    (quaternion wxyz). `friction` is the geom's resolved friction (NeDO's ``mu``); `mesh` the drawn mesh of a visual
    geom, None for a collision geom.
    """

    type: int
    data: np.ndarray | None
    pos: np.ndarray
    quat: np.ndarray
    contype: int
    conaffinity: int
    friction: float = 0.0
    mesh: "gs.Mesh | None" = None


@dataclasses.dataclass(frozen=True)
class AuthoredLink:
    """A link of a Genesis rigid entity description in the frame its morph authored.

    `parent` is the index of the parent link in the entity (-1 for a root). `pos` / `quat` are the link frame in the
    parent's (in the world for a root), `world_pos` / `world_quat` the link frame in the world at the initial pose, all
    quaternions wxyz. `mass`, `com` (centre of mass in the link frame) and `inertia` (about it, in the link axes) are the
    link's inertial; `mass` is 0 and the rest zero where Genesis gives none (a link the world carries). `joints` are the
    link's Genesis joint descriptions.
    """

    name: str
    parent: int
    pos: np.ndarray
    quat: np.ndarray
    world_pos: np.ndarray
    world_quat: np.ndarray
    mass: float
    com: np.ndarray
    inertia: np.ndarray
    joints: tuple
    geoms: tuple[AuthoredGeom, ...]
    vgeoms: tuple[AuthoredGeom, ...]
    contact_exclusions: tuple[str, ...]
    spring_ref: float | None = None


_IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0])


def _f64(value) -> np.ndarray:
    return np.asarray(value, dtype=np.float64)


def rigid_links(description: "RigidEntityDescription") -> tuple[AuthoredLink, ...]:
    """Validate MJCF drives and restore the spring positions omitted by Genesis.

    The resolved gains cannot distinguish direct drives from filtered servos,
    and can omit a second transmission even when the first has a nonzero gain.
    """
    links = authored_links(description)
    morph = description.spec.morphs[0]
    if not isinstance(morph, gs.morphs.MJCF):
        return links

    import mujoco
    from genesis.utils import mjcf

    model = mjcf.build_model(morph.file, not morph.visualization, exclude_ground_plane=morph.exclude_ground_plane)
    driven = {}
    for i, transmission in enumerate(model.actuator_trntype):
        if transmission not in (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT)):
            gs.raise_exception(
                f"MJCF actuator {i} uses an unsupported transmission. NeDO requires a direct joint position servo."
            )
        index = int(model.actuator_trnid[i, 0])
        name = model.joint(index).name or str(index)
        if model.jnt_type[index] in (int(mujoco.mjtJoint.mjJNT_BALL), int(mujoco.mjtJoint.mjJNT_FREE)):
            gs.raise_exception(
                f"Joint '{name}' has an actuator. NeDO supports position servos only on hinges and slides. "
                "Remove the actuator or use the Genesis rigid solver."
            )
        if index in driven:
            gs.raise_exception(
                f"Joint '{name}' has multiple actuators. Use one position servo with kp and kv for this joint."
            )
        driven[index] = i

    for index, i in driven.items():
        name = model.joint(index).name or str(index)
        if model.actuator_trntype[i] == int(mujoco.mjtTrn.mjTRN_JOINTINPARENT):
            gs.raise_exception(
                f"Joint '{name}' uses jointinparent, which Genesis omits when resolving drives. "
                "Use joint instead for a hinge or slide."
            )
        if model.actuator_gaintype[i] != int(mujoco.mjtGain.mjGAIN_FIXED):
            gs.raise_exception(
                f"Joint '{name}' uses {mujoco.mjtGain(model.actuator_gaintype[i]).name}. "
                "NeDO requires a fixed gain. Use a <position> servo or gaintype='fixed'."
            )
        if model.actuator_biastype[i] not in (int(mujoco.mjtBias.mjBIAS_NONE), int(mujoco.mjtBias.mjBIAS_AFFINE)):
            gs.raise_exception(f"Joint '{name}' requires an affine bias for a NeDO position servo.")
        if model.actuator_dyntype[i] != int(mujoco.mjtDyn.mjDYN_NONE):
            gs.raise_exception(
                f"Joint '{name}' has an actuator with internal dynamics. NeDO requires an instantaneous "
                "position servo. Remove the time constant or use a solver that integrates actuator state."
            )

    # Genesis keeps MuJoCo's depth-first joint order. Match only hinges and slides
    # so fixed links, free roots and unnamed joints do not shift the spring coordinates.
    scalar = np.flatnonzero(
        np.isin(model.jnt_type, (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)))
    )
    indices = [
        i
        for i, link in enumerate(links)
        for joint in link.joints
        if joint.type in (gs.JOINT_TYPE.REVOLUTE, gs.JOINT_TYPE.PRISMATIC)
    ]
    resolved = list(links)
    for i, j in zip(indices, scalar, strict=True):
        # qpos_spring is in radians for hinges, and in unscaled asset units for slides.
        ref = float(model.qpos_spring[model.jnt_qposadr[j]])
        if model.jnt_type[j] == int(mujoco.mjtJoint.mjJNT_SLIDE):
            ref *= morph.scale
        resolved[i] = dataclasses.replace(links[i], spring_ref=ref)
    return tuple(resolved)


def authored_links(description: "RigidEntityDescription") -> tuple[AuthoredLink, ...]:
    """The links of a resolved Genesis rigid description in the frames its morph authored.

    ``RigidEntityDescription.resolve`` moves the frame of an aligned free root onto the centre of mass and principal
    axes of its fixed subtree (``KinematicEntityDescription._align_free_roots``), re-expresses the geoms and the
    inertial of each link of that subtree, and records the move in the root's offset (``offset = morph offset * A``).
    This undoes it: the root frame goes back by ``A^-1``, and a link of the subtree at ``L`` in the root takes its geoms
    and inertial back by ``L^-1 A L``. A primitive's frame is its principal frame already, so for a box, a sphere or a
    cylinder ``A`` is the identity.
    """
    links = description.links
    morph = description.spec.morphs[0]
    n_links = len(links)
    pos = [_f64(link.pos) for link in links]
    quat = [_f64(link.quat) for link in links]
    # The move of each link's own geoms and inertial back to its authored frame, identity unless aligned
    undo = [(np.zeros(3), _IDENTITY_QUAT) for _ in range(n_links)]
    morph_offset = (_f64(morph.offset_pos), _f64(morph.offset_quat))
    for i_root, root in enumerate(links):
        if root.parent_idx != -1 or not root.is_aligned:
            continue
        # A = morph_offset^-1 * root_offset
        anchor_pos, anchor_quat = gu.inv_transform_pos_quat_by_trans_quat(
            _f64(root.offset_pos), _f64(root.offset_quat), *morph_offset
        )
        if np.abs(anchor_pos).max() <= 1e-12 and _is_identity_quat(anchor_quat, 1e-12):
            continue
        # The root frame back by A^-1: root_authored = root * A^-1
        inv_pos, inv_quat = gu.inv_transform_pos_quat_by_trans_quat(
            np.zeros(3), _IDENTITY_QUAT.copy(), anchor_pos, anchor_quat
        )
        pos[i_root], quat[i_root] = gu.transform_pos_quat_by_trans_quat(inv_pos, inv_quat, pos[i_root], quat[i_root])
        # The links welded to the root, with their pose in the root frame
        in_root = {i_root: (np.zeros(3), _IDENTITY_QUAT.copy())}
        for i_l in range(i_root + 1, n_links):
            parent = links[i_l].parent_idx
            if parent in in_root and not any(joint.n_dofs for joint in links[i_l].joints):
                in_root[i_l] = gu.transform_pos_quat_by_trans_quat(
                    _f64(links[i_l].pos), _f64(links[i_l].quat), *in_root[parent]
                )
        for i_l, (l_pos, l_quat) in in_root.items():
            # L^-1 A L
            a_l = gu.transform_pos_quat_by_trans_quat(l_pos, l_quat, anchor_pos, anchor_quat)
            undo[i_l] = gu.inv_transform_pos_quat_by_trans_quat(*a_l, l_pos, l_quat)

    world_pos, world_quat = [], []
    for i_l, link in enumerate(links):
        if link.parent_idx == -1:
            world_pos.append(pos[i_l])
            world_quat.append(quat[i_l])
        else:
            p, q = gu.transform_pos_quat_by_trans_quat(
                pos[i_l], quat[i_l], world_pos[link.parent_idx], world_quat[link.parent_idx]
            )
            world_pos.append(p)
            world_quat.append(q)

    out = []
    for i_l, link in enumerate(links):
        move = undo[i_l]
        mass = 0.0 if link.mass is None else float(link.mass)
        com = np.zeros(3)
        inertia = np.zeros((3, 3))
        if mass > 0.0:
            com, inertial_quat = gu.transform_pos_quat_by_trans_quat(
                _f64(link.inertial_pos), _f64(link.inertial_quat), *move
            )
            rot = gu.quat_to_R(inertial_quat)
            inertia = rot @ _f64(link.inertia) @ rot.T
        geoms = []
        for geom in link.geoms:
            g_pos, g_quat = gu.transform_pos_quat_by_trans_quat(_f64(geom.pos), _f64(geom.quat), *move)
            data = None if geom.data is None else _f64(geom.data)
            geoms.append(
                AuthoredGeom(int(geom.type), data, g_pos, g_quat, geom.contype, geom.conaffinity, float(geom.friction))
            )
        vgeoms = []
        for vgeom in link.vgeoms:
            g_pos, g_quat = gu.transform_pos_quat_by_trans_quat(_f64(vgeom.pos), _f64(vgeom.quat), *move)
            vgeoms.append(AuthoredGeom(int(gs.GEOM_TYPE.MESH), None, g_pos, g_quat, 0, 0, mesh=vgeom.vmesh))
        out.append(
            AuthoredLink(
                name=link.name,
                parent=link.parent_idx,
                pos=pos[i_l],
                quat=quat[i_l],
                world_pos=world_pos[i_l],
                world_quat=world_quat[i_l],
                mass=mass,
                com=com,
                inertia=inertia,
                joints=tuple(link.joints),
                geoms=tuple(geoms),
                vgeoms=tuple(vgeoms),
                contact_exclusions=tuple(link.contact_exclusions),
            )
        )
    return tuple(out)


@dataclasses.dataclass(frozen=True)
class RigidEntitySource:
    """A NeDO rigid entity, as :func:`build_rigid_model` takes it.

    `links` are its authored links (:func:`authored_links`). `kinematic` makes each of its bodies Newton's KINEMATIC.
    `ke`, `kd`, `margin` and `gap` are the contact parameters of its shapes (the friction is each geom's), and
    `joint_limit_ke` / `joint_limit_kd` the limit stiffness and damping of each DOF of its joints but a free one: the
    fields of its ``NedoRigid`` material.
    """

    name: str
    entity_idx: int
    links: tuple[AuthoredLink, ...]
    kinematic: bool
    ke: float
    kd: float
    margin: float
    gap: float
    joint_limit_ke: float
    joint_limit_kd: float


@dataclasses.dataclass(frozen=True)
class StaticShapeSource:
    """A geom the NeDO bodies collide with that no NeDO body carries: a geom of a fixed RigidSolver entity. `pos` /
    `quat` (wxyz) are its world pose at the build, `collider` its index among the solver's colliders, and the contact
    parameters those of its ``NedoColliderContact``.
    """

    name: str
    collider: int
    type: int
    data: np.ndarray | None
    pos: np.ndarray
    quat: np.ndarray
    contype: int
    conaffinity: int
    ke: float
    kd: float
    mu: float
    margin: float
    gap: float


# ---------------------------------------------------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------------------------------------------------


def _transform(pos, quat_wxyz) -> np.ndarray:
    """A 7-vector pose ``(p, q_wxyz)`` from a position and a wxyz quaternion."""
    return np.concatenate((_f64(pos), _f64(quat_wxyz)))


def _is_identity_quat(quat, tol: float = 1e-9) -> bool:
    quat = _f64(quat)
    return abs(abs(quat[0]) - 1.0) <= tol and np.abs(quat[1:]).max() <= tol


def _shape_of_geom(owner: str, geom_type: int, data) -> tuple[int, np.ndarray, np.ndarray]:
    """Newton's type, scale and the rotation (wxyz) of the shape frame in the geom frame, for a Genesis geom.

    A Genesis box holds its full extents, Newton's its half extents; a capsule and a cylinder hold the radius and the
    full length along z, Newton's the radius and the half length. A Genesis plane holds its normal in the geom frame;
    Newton's plane is the shape's xy plane, so the shape frame turns z onto that normal.
    """
    if geom_type not in _GEO_OF_GEOM:
        supported = ", ".join(t.name for t in _GEO_OF_GEOM)
        raise ValueError(
            f"{owner} has a geom of type {gs.GEOM_TYPE(geom_type).name}, which NeDO body contact does not take; it takes "
            f"{supported}. Give the body primitive collision geoms (a Box, Sphere or Cylinder morph, or MJCF box, "
            "sphere, capsule and cylinder geoms)."
        )
    data = np.zeros(0) if data is None else _f64(data)
    rotation = _IDENTITY_QUAT.copy()
    if geom_type == gs.GEOM_TYPE.BOX:
        scale = 0.5 * data[:3]
    elif geom_type == gs.GEOM_TYPE.SPHERE:
        scale = np.array([data[0], 0.0, 0.0])
    elif geom_type in (gs.GEOM_TYPE.CAPSULE, gs.GEOM_TYPE.CYLINDER):
        scale = np.array([data[0], 0.5 * data[1], 0.0])
    else:
        scale = np.zeros(3)
        rotation = gu.z_to_quat(data[:3] / np.linalg.norm(data[:3]))
    return _GEO_OF_GEOM[geom_type], scale, rotation


def _collision_radius(geo: int, scale: np.ndarray) -> float:
    """Newton's ``compute_shape_radius`` of a primitive shape."""
    if geo == GEO_SPHERE:
        return abs(scale[0])
    if geo == GEO_BOX:
        return float(np.linalg.norm(np.abs(scale)))
    if geo in (GEO_CAPSULE, GEO_CYLINDER):
        return abs(scale[0]) + abs(scale[1])
    return PLANE_RADIUS


class _Builder:
    """Collects the rows of the model arrays in the order Newton's builder appends them."""

    def __init__(self, joint_ke: tuple[float, float], joint_kd: tuple[float, float]):
        self.joint_ke = joint_ke
        self.joint_kd = joint_kd
        self.body = {k: [] for k in ("q", "com", "mass", "inertia", "flags", "entity", "shape_start", "shape_end")}
        self.joint = {
            k: []
            for k in (
                "type",
                "parent",
                "child",
                "X_p",
                "X_c",
                "q_start",
                "qd_start",
                "dof_dim",
                "articulation",
                "row_start",
                "row_dim",
            )
        }
        self.dof = {
            k: []
            for k in (
                "axis",
                "target_ke",
                "target_kd",
                "force_range",
                "passive",
                "spring_ref",
                "limit_lower",
                "limit_upper",
                "limit_ke",
                "limit_kd",
                "rest_angle",
            )
        }
        self.row = {"material_k": [], "penalty_kd": []}
        self.target_q = []
        self.shape = {
            k: []
            for k in (
                "type",
                "body",
                "transform",
                "scale",
                "radius",
                "margin",
                "gap",
                "ke",
                "kd",
                "mu",
                "collider",
                "contype",
                "conaffinity",
            )
        }
        self.n_articulations = 0
        self.excluded_pairs: set[tuple[int, int]] = set()

    def add_shape(self, geo, body, transform, scale, *, ke, kd, mu, margin, gap, collider, contype, conaffinity):
        for key, value in (
            ("type", geo),
            ("body", body),
            ("transform", transform),
            ("scale", scale),
            ("radius", _collision_radius(geo, scale)),
            ("ke", ke),
            ("kd", kd),
            ("mu", mu),
            ("margin", margin),
            ("gap", gap),
            ("collider", collider),
            ("contype", contype),
            ("conaffinity", conaffinity),
        ):
            self.shape[key].append(value)

    def add_static(self, owner, geom_type, data, pos, quat, **material):
        geo, scale, rotation = _shape_of_geom(owner, geom_type, data)
        s_pos, s_quat = gu.transform_pos_quat_by_trans_quat(np.zeros(3), rotation, _f64(pos), _f64(quat))
        self.add_shape(geo, -1, _transform(s_pos, s_quat), scale, **material)

    def add_entity(self, source: RigidEntitySource):
        links = source.links
        # A link the world carries: a root with no joint or fixed joints only, or such a link's child of the same kind
        welded = []
        for link in links:
            is_fixed = all(joint.type == gs.JOINT_TYPE.FIXED for joint in link.joints)
            welded.append(is_fixed and (link.parent == -1 or welded[link.parent]))
        link_body = {}
        link_shapes = []
        for i_l, link in enumerate(links):
            owner = f"NeDO rigid entity '{source.name}', link '{link.name}'"
            material = {"ke": source.ke, "kd": source.kd, "margin": source.margin, "gap": source.gap, "collider": -1}
            start = len(self.shape["type"])
            link_shapes.append(range(start, start + len(link.geoms)))
            if welded[i_l]:
                for geom in link.geoms:
                    g_pos, g_quat = gu.transform_pos_quat_by_trans_quat(
                        geom.pos, geom.quat, link.world_pos, link.world_quat
                    )
                    self.add_static(
                        owner,
                        geom.type,
                        geom.data,
                        g_pos,
                        g_quat,
                        mu=geom.friction,
                        contype=geom.contype,
                        conaffinity=geom.conaffinity,
                        **material,
                    )
                continue
            if len(link.joints) > 1:
                raise ValueError(
                    f"{owner} has {len(link.joints)} joints ({[joint.name for joint in link.joints]}); a NeDO body "
                    "takes one joint per link, as Newton's joints do. Split the link into one link per joint in the "
                    "asset."
                )
            body = len(self.body["mass"])
            link_body[i_l] = body
            parent_body = -1 if link.parent == -1 or welded[link.parent] else link_body[link.parent]
            for key, value in (
                ("q", _transform(link.world_pos, link.world_quat)),
                ("com", link.com),
                ("mass", link.mass),
                ("inertia", link.inertia),
                ("flags", BODY_FLAG_KINEMATIC if source.kinematic else BODY_FLAG_DYNAMIC),
                ("entity", source.entity_idx),
            ):
                self.body[key].append(value)
            self._add_joint(owner, source, link, links, welded, body, parent_body)
            self.body["shape_start"].append(len(self.shape["type"]))
            for geom in link.geoms:
                geo, scale, rotation = _shape_of_geom(owner, geom.type, geom.data)
                if geo == GEO_PLANE:
                    raise ValueError(f"{owner} carries a plane, which only the world may carry. Make the plane fixed.")
                s_pos, s_quat = gu.transform_pos_quat_by_trans_quat(np.zeros(3), rotation, geom.pos, geom.quat)
                self.add_shape(
                    geo,
                    body,
                    _transform(s_pos, s_quat),
                    scale,
                    mu=geom.friction,
                    contype=geom.contype,
                    conaffinity=geom.conaffinity,
                    **material,
                )
            self.body["shape_end"].append(len(self.shape["type"]))

        # Resolve Genesis' link names within this entity. Use shape pairs because welded links
        # all share body -1, but only the named link (or direct parent) should be excluded.
        # Unnamed MJCF links share the empty string. Only explicit exclusions use names.
        named = {link.name: i for i, link in enumerate(links) if link.name}
        for i, link in enumerate(links):
            excluded = [named[name] for name in link.contact_exclusions]
            if link.parent != -1:
                excluded.append(link.parent)
            for other in excluded:
                for a in link_shapes[i]:
                    for b in link_shapes[other]:
                        self.excluded_pairs.add((min(a, b), max(a, b)))

    def _add_joint(self, owner, source, link, links, welded, body, parent_body):
        joint = link.joints[0] if link.joints else None
        joint_type = JOINT_FIXED if joint is None else _JOINT_OF_JOINT[gs.JOINT_TYPE(joint.type)]
        if joint is not None and not _is_identity_quat(joint.quat):
            raise ValueError(
                f"{owner}: joint '{joint.name}' is turned against its link (quat {_f64(joint.quat).tolist()}), which "
                "a NeDO joint cannot hold: its axis is read in the link frame. Author the joint without a rotation of "
                "its own."
            )
        anchor = np.zeros(3) if joint is None else _f64(joint.pos)
        if joint_type == JOINT_FREE:
            x_p = x_c = _transform(np.zeros(3), _IDENTITY_QUAT)
        else:
            # The anchor in the parent frame, in the world for a parent the world carries or no parent
            p_pos = link.pos + gu.transform_by_quat(anchor, link.quat)
            p_quat = link.quat
            if link.parent != -1 and welded[link.parent]:
                parent = links[link.parent]
                p_pos, p_quat = gu.transform_pos_quat_by_trans_quat(p_pos, p_quat, parent.world_pos, parent.world_quat)
            x_p = _transform(p_pos, _IDENTITY_QUAT if joint_type == JOINT_BALL else p_quat)
            x_c = _transform(anchor, _IDENTITY_QUAT)
        if parent_body == -1:
            articulation = self.n_articulations
            self.n_articulations += 1
        else:
            articulation = self.joint["articulation"][parent_body]

        if joint is not None:
            if np.any(joint.dofs_frictionloss):
                raise ValueError(
                    f"{owner}: joint '{joint.name}' has frictionloss {joint.dofs_frictionloss}. NeDO has no dry "
                    "joint friction. Set frictionloss='0' or use the Genesis rigid solver."
                )
            if joint_type not in JOINTS_ONE_DOF:
                if np.any(joint.dofs_act_gain) or np.any(joint.dofs_act_bias):
                    raise ValueError(
                        f"{owner}: joint '{joint.name}' has an actuator. NeDO supports position servos only on "
                        "hinges and slides. Remove this actuator or use the Genesis rigid solver."
                    )
                for name in ("stiffness", "damping", "armature"):
                    values = getattr(joint, f"dofs_{name}")
                    if np.any(values):
                        raise ValueError(
                            f"{owner}: joint '{joint.name}' has {name} {values}. NeDO supports {name} only on "
                            f"hinges and slides. Set {name}='0' or use the Genesis rigid solver."
                        )

        unlimited = (-JOINT_LIMIT_NONE, JOINT_LIMIT_NONE)
        limit_gains = (source.joint_limit_ke, source.joint_limit_kd)
        if joint_type == JOINT_FREE:
            dof_dim, axes = (3, 3), np.concatenate((np.eye(3), np.eye(3)))
            dof_values = [(0.0, 0.0, *unlimited, 0.0, 0.0, 0.0)] * 6
            target_q = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        elif joint_type == JOINT_BALL:
            if not _is_identity_quat(joint.init_qpos):
                raise ValueError(
                    f"{owner}: ball joint '{joint.name}' starts at {_f64(joint.init_qpos).tolist()}, not at its rest "
                    "pose; a NeDO body starts at the pose its link authors. Pose the link in the asset."
                )
            dof_dim, axes = (0, 3), np.eye(3)
            dof_values = [(0.0, 0.0, *unlimited, *limit_gains, 0.0)] * 3
            target_q = [1.0, 0.0, 0.0, 0.0]
        elif joint_type in (JOINT_REVOLUTE, JOINT_PRISMATIC):
            linear = joint_type == JOINT_PRISMATIC
            # The link authors the pose at the joint's reference coordinate (MJCF `ref`, Genesis' qpos0). A hinge
            # measures its angle against that pose, so VBD keeps the reference as the DOF's rest angle
            # (`SolverVBD._init_joint_rest_angle`); a slide measures its travel along the axis from the anchor, which
            # reads 0 at the authored pose whatever the reference.
            reference = float(_f64(joint.init_qpos)[0])
            if linear and reference != 0.0:
                raise ValueError(
                    f"{owner}: slide joint '{joint.name}' has reference {reference}, not 0; a NeDO slide measures its "
                    "travel from the authored pose, so its coordinates would be offset from the asset's. Drop the "
                    "`ref` of the slide joint in the asset."
                )
            gain, bias = float(joint.dofs_act_gain[0]), _f64(joint.dofs_act_bias[0])
            if (gain != 0.0 or np.any(bias != 0.0)) and (bias[0] != 0.0 or bias[1] != -gain):
                raise ValueError(
                    f"{owner}: joint '{joint.name}' has an actuator of gain {gain} and bias {bias.tolist()}, which is "
                    "not a position servo (gain kp, bias [0, -kp, -kv]). A NeDO joint drive is Newton's target_ke / "
                    "target_kd: use an MJCF <position kp=... kv=...> actuator."
                )
            # Genesis folds the signed transmission into both gain and bias. Our targets
            # are in joint coordinates, so reversing the actuator reverses both together.
            damping = -bias[2] if gain >= 0.0 else bias[2]
            if damping < 0.0:
                raise ValueError(f"{owner}: joint '{joint.name}' has negative servo damping {damping}. Use kv >= 0.")
            axis = _f64(joint.dofs_motion_vel[0] if linear else joint.dofs_motion_ang[0])
            lower, upper = _f64(joint.dofs_limit[0])
            lower = lower if np.isfinite(lower) else -JOINT_LIMIT_NONE
            upper = upper if np.isfinite(upper) else JOINT_LIMIT_NONE
            dof_dim, axes = ((1, 0) if linear else (0, 1)), (axis / np.linalg.norm(axis))[None]
            dof_values = [(abs(gain), damping, lower, upper, *limit_gains, reference)]
            # The drive holds the authored pose until a target is set
            target_q = [reference]
        else:
            dof_dim, axes, dof_values, target_q = (0, 0), np.zeros((0, 3)), [], []

        n_rows = JOINT_ROWS_OF_TYPE[joint_type]
        for key, value in (
            ("type", joint_type),
            ("parent", parent_body),
            ("child", body),
            ("X_p", x_p),
            ("X_c", x_c),
            ("q_start", len(self.target_q)),
            ("qd_start", len(self.dof["axis"])),
            ("dof_dim", dof_dim),
            ("articulation", articulation),
            ("row_start", len(self.row["material_k"])),
            ("row_dim", n_rows),
        ):
            self.joint[key].append(value)
        for axis, values in zip(axes, dof_values, strict=True):
            self.dof["axis"].append(axis)
            for key, value in zip(
                ("target_ke", "target_kd", "limit_lower", "limit_upper", "limit_ke", "limit_kd", "rest_angle"),
                values,
                strict=True,
            ):
                self.dof[key].append(value)
        self.target_q.extend(target_q)
        if joint_type in JOINTS_ONE_DOF:
            # Genesis resolves actuator and joint effort limits into the same DOF range.
            self.dof["force_range"].append(joint.dofs_force_range[0])
            self.dof["spring_ref"].append(reference if link.spring_ref is None else link.spring_ref)
            self.dof["passive"].append((joint.dofs_stiffness[0], joint.dofs_damping[0], joint.dofs_armature[0]))
        else:
            self.dof["force_range"].extend([(-np.inf, np.inf)] * len(dof_values))
            self.dof["spring_ref"].extend([0.0] * len(dof_values))
            self.dof["passive"].extend([(0.0, 0.0, 0.0)] * len(dof_values))
        # VBD's rows (`SolverVBD._init_joint_penalty_k`): linear, angular, then the drive and limit row of a 1-DOF joint
        row_values = [(self.joint_ke[0], self.joint_kd[0]), (self.joint_ke[1], self.joint_kd[1])]
        if n_rows == 3:
            row_values.append((max(dof_values[0][0], dof_values[0][4]), 0.0))
        for material_k, penalty_kd in row_values[:n_rows]:
            self.row["material_k"].append(material_k)
            self.row["penalty_kd"].append(penalty_kd)


def build_rigid_model(
    sources: Sequence["RigidEntitySource | StaticShapeSource"],
    *,
    joint_linear_ke: float,
    joint_angular_ke: float,
    joint_linear_kd: float,
    joint_angular_kd: float,
    scale_by: str,
) -> NedoRigidModel:
    """Newton's model arrays of the NeDO bodies and the static shapes they collide with.

    Parameters
    ----------
    sources : Sequence[RigidEntitySource | StaticShapeSource]
        The NeDO rigid entities and the static geoms, in the order of the scene's entities: bodies, joints and shapes
        are numbered in that order.
    joint_linear_ke, joint_angular_ke, joint_linear_kd, joint_angular_kd : float
        SolverVBD's ``rigid_joint_*`` penalty values of the structural joint rows (``NedoOptions.rigid_joint_*``).
    scale_by : str
        NeDO rigid's step-scale groups, one of :data:`RIGID_SCALE_BY` (``NedoOptions.rigid_scale_by``).

    Raises
    ------
    ValueError
        For what a NeDO body cannot hold, naming the entity and the link: a link with several joints, a joint turned
        against its link, a ball joint not at its rest pose, a drive that is not a position servo, a geom of a type
        body contact does not take.
    """
    if scale_by not in RIGID_SCALE_BY:
        raise ValueError(f"`scale_by` is one of {RIGID_SCALE_BY}, got {scale_by!r}.")
    builder = _Builder((joint_linear_ke, joint_angular_ke), (joint_linear_kd, joint_angular_kd))
    for source in sources:
        if isinstance(source, StaticShapeSource):
            builder.add_static(
                f"Rigid geom '{source.name}'",
                source.type,
                source.data,
                source.pos,
                source.quat,
                ke=source.ke,
                kd=source.kd,
                mu=source.mu,
                margin=source.margin,
                gap=source.gap,
                collider=source.collider,
                contype=source.contype,
                conaffinity=source.conaffinity,
            )
        else:
            builder.add_entity(source)
    return _finalize(builder, scale_by)


def _finalize(builder: _Builder, scale_by: str) -> NedoRigidModel:
    f32, i32 = np.float32, np.int32
    body, joint, dof, row, shape = builder.body, builder.joint, builder.dof, builder.row, builder.shape
    n_bodies, n_dofs, n_rows, n_shapes = len(body["mass"]), len(dof["axis"]), len(row["material_k"]), len(shape["type"])

    def floats(values, shape_):
        return np.asarray(values, dtype=np.float64).reshape(shape_).astype(f32)

    def ints(values, shape_):
        return np.asarray(values, dtype=np.int64).reshape(shape_).astype(i32)

    mass = _f64(body["mass"]).reshape(n_bodies)
    inertia = _f64(body["inertia"]).reshape(n_bodies, 3, 3)
    flags = ints(body["flags"], n_bodies)
    has_mass = mass > 0.0
    inv_mass = np.where(has_mass, 1.0 / np.where(has_mass, mass, 1.0), 0.0)
    inv_inertia = np.zeros_like(inertia)
    for b in np.flatnonzero(has_mass):
        inv_inertia[b] = np.linalg.inv(inertia[b])
    moved = (flags & BODY_FLAG_KINEMATIC) == 0
    inv_mass_effective = np.where(moved, inv_mass, 0.0)
    inv_inertia_effective = np.where(moved[:, None, None], inv_inertia, 0.0)

    joint_type = ints(joint["type"], n_bodies)
    joint_parent = ints(joint["parent"], n_bodies)
    joint_child = ints(joint["child"], n_bodies)

    # Keep Newton's body and joint exclusions. Genesis allows contact if either geom accepts the other's type.
    shape_body = ints(shape["body"], n_shapes)
    contype, conaffinity = shape["contype"], shape["conaffinity"]
    pairs = [
        (s0, s1)
        for s0 in range(n_shapes)
        for s1 in range(s0 + 1, n_shapes)
        if shape_body[s0] != shape_body[s1]
        and ((contype[s0] & conaffinity[s1]) or (contype[s1] & conaffinity[s0]))
        and (s0, s1) not in builder.excluded_pairs
    ]

    # The joint wrench slots each body sums, in joint order: 2 j for the child of joint j, 2 j + 1 for its parent
    entries = [[] for _ in range(n_bodies)]
    for j in range(n_bodies):
        entries[joint_child[j]].append(2 * j)
        if joint_parent[j] >= 0:
            entries[joint_parent[j]].append(2 * j + 1)
    body_joint_ptr = ints(np.concatenate(([0], np.cumsum([len(e) for e in entries], dtype=np.int64))), n_bodies + 1)
    body_joint_entry = ints([e for body_entries in entries for e in sorted(body_entries)], -1)

    # NeDO rigid's objects (`body_objects`, PR/rigid:45-61): each body labelled by the articulation of a joint it is
    # the parent, then the child of, compacted over (world, label) by np.unique
    articulation = np.asarray(joint["articulation"], dtype=np.int64).reshape(n_bodies)
    label = -1 - np.arange(n_bodies, dtype=np.int64)
    for index in (joint_parent, joint_child):
        valid = index >= 0
        label[index[valid]] = articulation[valid]
    if n_bodies:
        keys = np.stack((np.zeros(n_bodies, dtype=np.int64), label), axis=1)
        _, compact = np.unique(keys, axis=0, return_inverse=True)
        body_object = compact.reshape(-1).astype(i32)
    else:
        body_object = np.zeros(0, dtype=i32)
    object_count = int(body_object.max()) + 1 if n_bodies else 0
    if scale_by == "world":
        body_group, group_count = np.zeros(n_bodies, dtype=i32), int(n_bodies > 0)
    else:
        body_group, group_count = body_object.copy(), object_count
    object_body_ptr = np.concatenate(([0], np.cumsum(np.bincount(body_object, minlength=object_count)))).astype(i32)
    keep = (joint_parent >= 0) & (joint_child >= 0) & (joint_type != JOINT_FREE)
    graph_pairs = np.stack((joint_parent[keep], joint_child[keep]), axis=-1).astype(np.int64).reshape(-1, 2)

    return NedoRigidModel(
        body_q=floats(body["q"], (n_bodies, 7)),
        body_qd=np.zeros((n_bodies, 6), dtype=f32),
        body_com=floats(body["com"], (n_bodies, 3)),
        body_mass=mass.astype(f32),
        body_inv_mass=inv_mass.astype(f32),
        body_inertia=inertia.astype(f32),
        body_inv_inertia=inv_inertia.astype(f32),
        body_inv_mass_effective=inv_mass_effective.astype(f32),
        body_inv_inertia_effective=inv_inertia_effective.astype(f32),
        body_flags=flags,
        body_entity=ints(body["entity"], n_bodies),
        body_shape_start=ints(body["shape_start"], n_bodies),
        body_shape_end=ints(body["shape_end"], n_bodies),
        joint_type=joint_type,
        joint_parent=joint_parent,
        joint_child=joint_child,
        joint_X_p=floats(joint["X_p"], (n_bodies, 7)),
        joint_X_c=floats(joint["X_c"], (n_bodies, 7)),
        joint_q_start=ints([*joint["q_start"], len(builder.target_q)], n_bodies + 1),
        joint_qd_start=ints([*joint["qd_start"], n_dofs], n_bodies + 1),
        joint_dof_dim=ints(joint["dof_dim"], (n_bodies, 2)),
        joint_enabled=np.ones(n_bodies, dtype=i32),
        joint_articulation=articulation.astype(i32),
        joint_axis=floats(dof["axis"], (n_dofs, 3)),
        joint_target_ke=floats(dof["target_ke"], n_dofs),
        joint_target_kd=floats(dof["target_kd"], n_dofs),
        joint_force_range=floats(dof["force_range"], (n_dofs, 2)),
        joint_spring_ref=floats(dof["spring_ref"], n_dofs),
        joint_passive=floats(dof["passive"], (n_dofs, 3)),
        joint_limit_lower=floats(dof["limit_lower"], n_dofs),
        joint_limit_upper=floats(dof["limit_upper"], n_dofs),
        joint_limit_ke=floats(dof["limit_ke"], n_dofs),
        joint_limit_kd=floats(dof["limit_kd"], n_dofs),
        joint_target_q=floats(builder.target_q, len(builder.target_q)),
        joint_target_qd=np.zeros(n_dofs, dtype=f32),
        joint_rest_angle=floats(dof["rest_angle"], n_dofs),
        joint_constraint_start=ints(joint["row_start"], n_bodies),
        joint_constraint_dim=ints(joint["row_dim"], n_bodies),
        joint_material_k=floats(row["material_k"], n_rows),
        joint_penalty_kd=floats(row["penalty_kd"], n_rows),
        shape_type=ints(shape["type"], n_shapes),
        shape_body=shape_body,
        shape_transform=floats(shape["transform"], (n_shapes, 7)),
        shape_scale=floats(shape["scale"], (n_shapes, 3)),
        shape_collision_radius=floats(shape["radius"], n_shapes),
        shape_margin=floats(shape["margin"], n_shapes),
        shape_gap=floats(shape["gap"], n_shapes),
        shape_material_ke=floats(shape["ke"], n_shapes),
        shape_material_kd=floats(shape["kd"], n_shapes),
        shape_material_mu=floats(shape["mu"], n_shapes),
        shape_collider=ints(shape["collider"], n_shapes),
        shape_contact_pairs=ints(pairs, (-1, 2)),
        body_joint_ptr=body_joint_ptr,
        body_joint_entry=body_joint_entry,
        body_object=body_object,
        body_group=body_group,
        object_count=object_count,
        group_count=group_count,
        object_body_ptr=object_body_ptr,
        object_bodies=np.argsort(body_object, kind="stable").astype(i32),
        graph_pairs=graph_pairs,
        body_free=inv_mass_effective > 0.0,
    )
