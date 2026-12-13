"""Arrays of the NeDO solver, declared as Genesis data structs (``genesis.utils.data.Data``).

Every array is float32 or int32 whatever ``gs.init(precision=...)`` is, but the gravity, which Genesis' ``GravityMixin``
reads and writes in its own precision. A per-environment array holds the environment as its last index, ``[i, b]``,
and as its outermost memory axis on no backend (``env_first=False``), so a kernel looping over the items of one
environment reads them contiguously. Each field carries its ``DataKind``, so the simulator saves, restores and frees
the arrays through ``NedoSolver.data`` as it does a stock solver's:

* STATE: positions, velocities, external forces and the error flags, which a checkpoint and a reset restore;
* INFO: per-particle and per-collider parameters a setter may change (mass, radius, flags, contact parameters);
* CONSTANT: indices and the rest configuration, computed once at build;
* SCRATCH: what a substep writes before it reads it, such as the collider poses of the step.

The body-particle contact records are declared with the contact detection (``collision/colliders.py``).

NeDO bodies (stage 3, spec section 12) have structs of their own, allocated only in a scene holding at least one
NeDO body, so that a particle-only scene allocates, passes and launches nothing for them: the state
:class:`NedoBodies` (``NedoSolver.nedo_bodies``) and the model :class:`NedoRigidInfo` (``NedoSolver.nedo_rigid_info``),
filled from the host model :class:`~eden.engine.solvers.nedo.rigid_model.NedoRigidModel`. They keep Newton's layouts,
so that a kernel ported from Newton reads them as Newton's arrays: a pose is a Newton transform of 7 float32 ``(px, py,
pz, qx, qy, qz, qw)`` (quaternion xyzw, unlike Genesis' wxyz), a body velocity or wrench is 6 float32 ``(linear,
angular)`` in the world frame, the linear velocity that of the centre of mass and the torque about it.

The element structs of the model (triangles, tetrahedra, bending edges, springs, the graph of the network and the
rest frames) and the per-iteration buffers of the stepper are declared by the modules that read them (``model.py``,
``forces.py``, ``optimizer.py``, ``stepper.py``) and registered with ``NedoSolver.register_struct``.
"""

import quadrants as qd
from genesis.engine.state_change import StateChange
from genesis.utils.data import ENVS, Data, DataKind, Size, field

#: The particles of every NeDO entity of the scene, one range per entity.
PARTICLES = Size("particles")
#: The rigid geoms the particles collide with, one collider per Genesis geom.
COLLIDERS = Size("colliders")
#: The NeDO steps of a substep plus one: the fractions of the substep at which they start and end.
SUBCYCLE_BOUNDS = Size("subcycle_bounds")
#: The vertices and triangles of the collision meshes of the colliders of type MESH, in the frame of their geom.
COLLIDER_VERTS = Size("collider_verts")
COLLIDER_FACES = Size("collider_faces")

#: Newton's ``ParticleFlags.ACTIVE``: a particle with the bit clear is fixed (a pin) and keeps its position.
PARTICLE_FLAG_ACTIVE = 1

#: The NeDO bodies of the scene: the links of every NeDO rigid entity, entity after entity, in link order.
BODIES = Size("bodies")
#: Newton's joints, one per body (body ``j`` is the child of joint ``j``), and their velocity DOFs, position
#: coordinates and VBD constraint rows (``joint_qd_start``, ``joint_q_start``, ``joint_constraint_start``).
JOINTS = Size("joints")
JOINT_DOFS = Size("joint_dofs")
JOINT_COORDS = Size("joint_coords")
JOINT_ROWS = Size("joint_rows")
#: Newton's shapes of the rigid model: the collision geoms of the NeDO bodies and of the RigidSolver's colliders.
RIGID_SHAPES = Size("rigid_shapes")
#: Newton's ``shape_contact_pairs``: the shape pairs that may touch, ``(s0, s1)`` with ``s0 < s1``, sorted.
SHAPE_PAIRS = Size("shape_pairs")
#: The entries of the per-body list of joint wrench slots (two per joint whose parent is a body, one otherwise).
BODY_JOINT_ENTRIES = Size("body_joint_entries")

#: Newton's ``BodyFlags``: a body is DYNAMIC or KINEMATIC (moved by the caller, no inertia, no update).
BODY_FLAG_DYNAMIC = 1
BODY_FLAG_KINEMATIC = 2


class NedoParticlesInfo(Data, kind=DataKind.INFO, shape=(PARTICLES,)):
    """
    Parameters of the particles, shared by every environment.

    The arrays of the host model (``NedoModel.particle_*``). `rest_pos` is the position of the particle as the model is
    built, in the frame of every environment, where a reset puts it back. `inv_mass` is the model's ``1 / mass``, 0 for
    a zero mass; kernels read it rather than divide, so that a fast-math kernel rounds as Newton does. `flags` holds
    Newton's particle flags (`PARTICLE_FLAG_ACTIVE`). `group` is the normalisation group of the optimizer
    (`NedoOptions.scale_by`; cloths are numbered before solids), `entity_idx` the NeDO entity holding the particle (its
    index among the solver's entities, the model's object).
    """

    rest_pos: qd.Tensor = field((qd.f32, 3), kind=DataKind.CONSTANT)
    mass: qd.Tensor = field(qd.f32)
    inv_mass: qd.Tensor = field(qd.f32)
    radius: qd.Tensor = field(qd.f32)
    flags: qd.Tensor = field(qd.i32)
    group: qd.Tensor = field(qd.i32, kind=DataKind.CONSTANT)
    entity_idx: qd.Tensor = field(qd.i32, kind=DataKind.CONSTANT)


class NedoParticles(Data, kind=DataKind.STATE, shape=(PARTICLES, ENVS)):
    """
    State of the particles in every environment, in the frame of the environment (Genesis' world frame, Z up).

    `vel` is Newton's velocity, the displacement of the last step over its duration. `external_force` is added to the
    forces of every step until it is set again. `pos_prev` is the position at the start of the step being run, which
    the velocity update reads (Newton's `particle_q_prev`). `pin_target` is where a kinematic particle (``ACTIVE``
    clear, or mass 0) is at the end of the current `scene.step`, moving there linearly over the NeDO steps of the scene
    step (an Eden addition the PR does not have, spec 8.2); free particles keep one too, which they ignore until they
    are pinned.
    """

    pos: qd.Tensor = field((qd.f32, 3), change=StateChange.GEOMETRY)
    vel: qd.Tensor = field((qd.f32, 3), change=StateChange.DYNAMICS)
    external_force: qd.Tensor = field((qd.f32, 3), change=StateChange.DYNAMICS)
    pos_prev: qd.Tensor = field((qd.f32, 3), kind=DataKind.SCRATCH)
    pin_target: qd.Tensor = field((qd.f32, 3), change=StateChange.DYNAMICS)


class NedoCollidersInfo(Data, kind=DataKind.CONSTANT, shape=(COLLIDERS,)):
    """
    The rigid geoms the particles collide with: their shape, read from Genesis at build, and their NeDO contact
    parameters (`NedoColliderContact`).

    `geom_idx` and `link_idx` are the Genesis geom and its link, the link being where a contact reaction would apply
    (spec 8.4). `entity_idx` is the Genesis entity of the geom. `type` is the geom's ``gs.GEOM_TYPE``; `params` its
    size in the frame of the geom, in Newton's terms: the unit normal for a plane, the radius for a sphere, the half
    extents for a box, the radius and the half height of the straight part (along z) for a capsule or a cylinder.
    `bound` is the radius of a sphere about the geom's origin that holds the whole geom, and -1 for a plane, which
    nothing bounds. A MESH collider's triangles are `NedoColliderMeshes.faces[face_start:face_end]`.
    """

    geom_idx: qd.Tensor = field(qd.i32)
    link_idx: qd.Tensor = field(qd.i32)
    entity_idx: qd.Tensor = field(qd.i32)
    type: qd.Tensor = field(qd.i32)
    params: qd.Tensor = field((qd.f32, 4))
    bound: qd.Tensor = field(qd.f32)
    face_start: qd.Tensor = field(qd.i32)
    face_end: qd.Tensor = field(qd.i32)
    ke: qd.Tensor = field(qd.f32, kind=DataKind.INFO)
    kd: qd.Tensor = field(qd.f32, kind=DataKind.INFO)
    mu: qd.Tensor = field(qd.f32, kind=DataKind.INFO)
    margin: qd.Tensor = field(qd.f32, kind=DataKind.INFO)


class NedoColliderMeshes(Data, kind=DataKind.CONSTANT):
    """
    The collision meshes of the MESH colliders (Genesis' ``RigidGeom.init_verts`` / ``init_faces``), in float32 and in
    the frame of their geom. `faces` index `verts` directly.
    """

    verts: qd.Tensor = field((qd.f32, 3), shape=(COLLIDER_VERTS,))
    faces: qd.Tensor = field((qd.i32, 3), shape=(COLLIDER_FACES,))


class NedoColliders(Data, kind=DataKind.SCRATCH, shape=(COLLIDERS, ENVS)):
    """
    Poses of the colliders in every environment, in float32 (the geom pose, `quat` wxyz).

    `pos_start` / `quat_start` are the poses as the substep starts, before the rigid solver moves, and `pos_end` /
    `quat_end` as it ends. `pos_prev` / `quat_prev` and `pos` / `quat` are those of the NeDO step being run, Newton's
    `body_q_prev` and `body_q`: the substep's own with one NeDO step per substep, interpolated linearly between them
    with several (`NedoOptions.subcycles`).
    """

    pos_start: qd.Tensor = field((qd.f32, 3))
    quat_start: qd.Tensor = field((qd.f32, 4))
    pos_end: qd.Tensor = field((qd.f32, 3))
    quat_end: qd.Tensor = field((qd.f32, 4))
    pos_prev: qd.Tensor = field((qd.f32, 3))
    quat_prev: qd.Tensor = field((qd.f32, 4))
    pos: qd.Tensor = field((qd.f32, 3))
    quat: qd.Tensor = field((qd.f32, 4))


class NedoState(Data, kind=DataKind.STATE):
    """State of the solver in every environment: its particles, the poses of its colliders and its error flags."""

    particles: NedoParticles
    colliders: NedoColliders
    # The error flags of each environment (see `NedoErrorCode`)
    errno: qd.Tensor = field(qd.i32, shape=(ENVS,))


class NedoInfo(Data, kind=DataKind.CONSTANT):
    """
    Parameters of the solver: of its particles and colliders, its gravity and the timing of its steps.

    `dt` is the duration of one NeDO step, the substep over `NedoOptions.subcycles`. `subcycle_bounds[k]` is
    `k / subcycles`, the fraction of the substep at which NeDO step `k` starts. `gravity` is in Genesis' precision, as
    `GravityMixin` reads and writes it.
    """

    particles: NedoParticlesInfo
    colliders: NedoCollidersInfo
    collider_meshes: NedoColliderMeshes
    gravity: qd.Tensor = field((float, 3), shape=(ENVS,), kind=DataKind.INFO)
    dt: qd.Tensor = field(qd.f32, shape=())
    subcycle_bounds: qd.Tensor = field(qd.f32, shape=(SUBCYCLE_BOUNDS,))


# ---------------------------------------------------------------------------------------------------------------------
# NeDO bodies (stage 3)
# ---------------------------------------------------------------------------------------------------------------------


class NedoBodies(Data, kind=DataKind.STATE, shape=(BODIES, ENVS)):
    """
    State of the NeDO bodies in every environment, in Genesis' world frame (Z up), Newton's layouts (module docstring).

    `q` is the pose of the body origin (Newton's ``body_q``), the iterate during a step. `vel` is the velocity
    (``body_qd``): the linear velocity of the centre of mass, then the angular velocity, world frame. `q_prev` is the
    pose at the end of the last step (``body_q_prev``), which damping, friction and the velocity update read; a setter
    writes it with `q`, so a pose set between two steps is a teleport rather than motion within the next step. `f` is
    the external wrench (``body_f``: force, then torque about the centre of mass, world frame), held until it is set
    again. `adaptive_scale` is the share of gravity of the adaptive start (``_body_adaptive_scale``, 1 at the start and
    after a reset).

    `q_start` / `qd_start` (``_body_q_start``, ``_body_qd_start``) are the pose and velocity as the step starts, and
    `inertia_q` the inertial target of the forward step (``body_inertia_q``): SCRATCH, written by the step before it
    reads them.

    `joint_target_q` (one per joint coordinate, indexed by ``joint_q_start``, Newton's ``joint_target_q`` with
    ``joint_target_q_start == joint_q_start``) and `joint_target_qd` (one per joint DOF) are the drive targets, held until
    set. `joint_angle_prev` is the unwrapped angle of each revolute DOF at the last step (VBD's ``joint_angle_prev``).
    """

    q: qd.Tensor = field((qd.f32, 7), change=StateChange.GEOMETRY)
    vel: qd.Tensor = field((qd.f32, 6), change=StateChange.DYNAMICS)
    q_prev: qd.Tensor = field((qd.f32, 7), change=StateChange.DYNAMICS)
    f: qd.Tensor = field((qd.f32, 6), change=StateChange.DYNAMICS)
    adaptive_scale: qd.Tensor = field(qd.f32, change=StateChange.DYNAMICS)
    q_start: qd.Tensor = field((qd.f32, 7), kind=DataKind.SCRATCH)
    qd_start: qd.Tensor = field((qd.f32, 6), kind=DataKind.SCRATCH)
    inertia_q: qd.Tensor = field((qd.f32, 7), kind=DataKind.SCRATCH)
    joint_target_q: qd.Tensor = field(qd.f32, shape=(JOINT_COORDS, ENVS), change=StateChange.DYNAMICS)
    joint_target_qd: qd.Tensor = field(qd.f32, shape=(JOINT_DOFS, ENVS), change=StateChange.DYNAMICS)
    joint_angle_prev: qd.Tensor = field(qd.f32, shape=(JOINT_DOFS, ENVS), change=StateChange.DYNAMICS)


class NedoBodiesInfo(Data, kind=DataKind.INFO, shape=(BODIES,)):
    """
    Parameters of the NeDO bodies, shared by every environment: Newton's model arrays of the same names.

    `q_rest` is the authored pose (Newton's ``model.body_q``), where a reset puts the body and the rest pose of the
    angular joint rows. `com` is the centre of mass in the body frame, `inertia` the inertia about it in the body
    axes. `inv_mass_effective` / `inv_inertia_effective` are 0 for a kinematic body or a body of zero mass
    (``SolverVBD.body_inv_mass_effective``). `flags` is `BODY_FLAG_DYNAMIC` or `BODY_FLAG_KINEMATIC`. `entity_idx` is the
    NeDO entity of the body (its index among the solver's entities).

    `joint_ptr` / `joint_entry` list the joint wrench slots each body sums, in joint order: body ``b`` sums the slots
    ``joint_entry[joint_ptr[b]:joint_ptr[b + 1]]``, each ``2 * joint + side`` with side 0 for the joint's child and 1
    for its parent. `shape_start` / `shape_end` bound the body's shapes, which are contiguous.
    """

    q_rest: qd.Tensor = field((qd.f32, 7), kind=DataKind.CONSTANT)
    mass: qd.Tensor = field(qd.f32)
    inv_mass: qd.Tensor = field(qd.f32)
    inv_mass_effective: qd.Tensor = field(qd.f32)
    com: qd.Tensor = field((qd.f32, 3))
    inertia: qd.Tensor = field((qd.f32, (3, 3)))
    inv_inertia: qd.Tensor = field((qd.f32, (3, 3)))
    inv_inertia_effective: qd.Tensor = field((qd.f32, (3, 3)))
    flags: qd.Tensor = field(qd.i32)
    entity_idx: qd.Tensor = field(qd.i32, kind=DataKind.CONSTANT)
    joint_ptr: qd.Tensor = field(qd.i32, shape=(BODIES + 1,), kind=DataKind.CONSTANT)
    joint_entry: qd.Tensor = field(qd.i32, shape=(BODY_JOINT_ENTRIES,), kind=DataKind.CONSTANT)
    shape_start: qd.Tensor = field(qd.i32, kind=DataKind.CONSTANT)
    shape_end: qd.Tensor = field(qd.i32, kind=DataKind.CONSTANT)


class NedoJointsInfo(Data, kind=DataKind.CONSTANT, shape=(JOINTS,)):
    """
    Newton's joints of the NeDO bodies and SolverVBD's constraint rows, the arrays of the same names.

    Per joint: `type` (Newton's ``JointType``), `parent` (-1 for the world) and `child`, `X_p` / `X_c` (the joint frame
    in the parent's and in the child's body frame, Newton transforms), `q_start` / `qd_start` (joints + 1, the first
    coordinate and DOF of each joint), `dof_dim` (linear, angular DOF counts), `constraint_start` / `constraint_dim`
    (VBD's scalar rows: FREE 0, BALL 1, FIXED 2, REVOLUTE and PRISMATIC 3), `enabled` and `articulation`.

    Per DOF (``JOINT_DOFS``): `axis` (in the joint frame), the drive `target_ke` / `target_kd`, the limits
    `limit_lower` / `limit_upper` (``-+1e10`` for none, Newton's ``MAXVAL``) and `limit_ke` / `limit_kd`, and
    `rest_angle`. Per row (``JOINT_ROWS``): `material_k`, the penalty stiffness of the plain-penalty form, and
    `penalty_kd`, its damping.
    """

    type: qd.Tensor = field(qd.i32)
    parent: qd.Tensor = field(qd.i32)
    child: qd.Tensor = field(qd.i32)
    X_p: qd.Tensor = field((qd.f32, 7))
    X_c: qd.Tensor = field((qd.f32, 7))
    q_start: qd.Tensor = field(qd.i32, shape=(JOINTS + 1,))
    qd_start: qd.Tensor = field(qd.i32, shape=(JOINTS + 1,))
    dof_dim: qd.Tensor = field((qd.i32, 2))
    constraint_start: qd.Tensor = field(qd.i32)
    constraint_dim: qd.Tensor = field(qd.i32)
    enabled: qd.Tensor = field(qd.i32)
    articulation: qd.Tensor = field(qd.i32)
    axis: qd.Tensor = field((qd.f32, 3), shape=(JOINT_DOFS,))
    rest_angle: qd.Tensor = field(qd.f32, shape=(JOINT_DOFS,))
    target_ke: qd.Tensor = field(qd.f32, shape=(JOINT_DOFS,), kind=DataKind.INFO)
    target_kd: qd.Tensor = field(qd.f32, shape=(JOINT_DOFS,), kind=DataKind.INFO)
    limit_lower: qd.Tensor = field(qd.f32, shape=(JOINT_DOFS,), kind=DataKind.INFO)
    limit_upper: qd.Tensor = field(qd.f32, shape=(JOINT_DOFS,), kind=DataKind.INFO)
    limit_ke: qd.Tensor = field(qd.f32, shape=(JOINT_DOFS,), kind=DataKind.INFO)
    limit_kd: qd.Tensor = field(qd.f32, shape=(JOINT_DOFS,), kind=DataKind.INFO)
    material_k: qd.Tensor = field(qd.f32, shape=(JOINT_ROWS,), kind=DataKind.INFO)
    penalty_kd: qd.Tensor = field(qd.f32, shape=(JOINT_ROWS,), kind=DataKind.INFO)


class NedoRigidShapesInfo(Data, kind=DataKind.CONSTANT, shape=(RIGID_SHAPES,)):
    """
    Newton's shapes of the rigid model and the pairs of them that may touch, the arrays of the same names.

    `type` is Newton's ``GeoType`` (PLANE 1, SPHERE 3, CAPSULE 4, BOX 7), `body` the NeDO body (-1 for a geom of the
    RigidSolver, a static shape), `transform` the shape's pose in its body's frame, or its world pose for a static
    shape, as the geom stands at the build (Newton transform). `scale` is Newton's size: the radius for a sphere, the
    radius and half height (along the shape's z) for a capsule, the half extents for a box, zeros for an infinite plane
    (whose normal is the shape's z). `collision_radius` bounds the shape about its origin (1e6 for a plane).
    `margin`, `gap`, `ke`, `kd` and `mu` are the contact parameters. `collider` is the stage 1 collider of a static
    shape (its index in ``NedoInfo.colliders``), -1 for a body's. `pair` (``SHAPE_PAIRS``) is Newton's
    ``shape_contact_pairs``: same-body, static-static and joint parent-child pairs left out, ``s0 < s1``, sorted.
    """

    type: qd.Tensor = field(qd.i32)
    body: qd.Tensor = field(qd.i32)
    transform: qd.Tensor = field((qd.f32, 7))
    scale: qd.Tensor = field((qd.f32, 3))
    collision_radius: qd.Tensor = field(qd.f32)
    margin: qd.Tensor = field(qd.f32, kind=DataKind.INFO)
    gap: qd.Tensor = field(qd.f32, kind=DataKind.INFO)
    ke: qd.Tensor = field(qd.f32, kind=DataKind.INFO)
    kd: qd.Tensor = field(qd.f32, kind=DataKind.INFO)
    mu: qd.Tensor = field(qd.f32, kind=DataKind.INFO)
    collider: qd.Tensor = field(qd.i32)
    pair: qd.Tensor = field((qd.i32, 2), shape=(SHAPE_PAIRS,))


class NedoRigidInfo(Data, kind=DataKind.CONSTANT):
    """The model of the NeDO bodies: bodies, joints and shapes (see each struct)."""

    bodies: NedoBodiesInfo
    joints: NedoJointsInfo
    shapes: NedoRigidShapesInfo
