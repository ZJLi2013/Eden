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

The element structs of the model (triangles, tetrahedra, bending edges, springs, the graph of the network and the
rest frames) and the per-iteration buffers of the stepper are declared by the modules that read them (``model.py``,
``forces.py``, ``optimizer.py``, ``stepper.py``) and registered with ``NedoSolver.register_struct``.
"""

import quadrants as qd
from genesis.engine.state_change import StateChange
from genesis.utils.data import ENVS, Data, DataKind, Size, field

SKIN_VERTICES = Size("skin_vertices")


class NedoSkin(Data, kind=DataKind.CONSTANT):
    """Tetrahedral embedding of an independent visual surface."""

    corners: qd.Tensor = field((qd.i32, 4), shape=(SKIN_VERTICES,))
    weights: qd.Tensor = field((qd.f32, 4), shape=(SKIN_VERTICES,))
    vertices: qd.Tensor = field((qd.f32, 3), shape=(SKIN_VERTICES, ENVS), labels="vertices", kind=DataKind.SCRATCH)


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
