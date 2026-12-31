"""Options configuring the NeDO solver.

Upstream Genesis declares a solver's options as a field of its ``SceneOptions``. The NeDO solver is hosted by Eden, so
its options class lives here and :func:`eden.engine.solvers.nedo.hosting.install_nedo_solver` hands it to the solver.

The names and defaults follow ``SolverNeDO`` of newton-neural pull request 8 (``PR/solver:116-146``) and the example
scenes of that pull request (``PR/examples/nedo_scene.py``): a Newton name ``particle_<x>`` is ``<x>`` here.
"""

from typing import Annotated, Literal

from genesis.options.options import Options
from genesis.options.solvers import GravityMixin, TimeBasedMixin
from genesis.typing import NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt
from pydantic import Field, StrictBool

#: Values of ``NedoOptions.initialization`` (``PR/solver:36``), the first the default.
INITIALIZATION = ("inertia-adaptive", "inertia-full", "inertia-velocity-only")
#: Values of ``NedoOptions.history_at_step_start`` (``PR/learned:39``), the first the default of NeDO deformable.
HISTORY_AT_STEP_START = ("clear", "carry", "keep_scale", "reset_scale")


class NedoColliderContact(Options):
    """
    Contact parameters of one Genesis rigid entity as a collider of the NeDO particles.

    Genesis geoms carry no parameters for NeDO's particle contact, so the NeDO options hold them per rigid entity. They
    are Newton's ``ShapeConfig`` values of a shape; the defaults are those of ``shape_cfg`` in the pull request's
    example scenes (``PR/examples/nedo_scene.py:36-40``).

    Parameters
    ----------
    ke : float, optional
        Contact stiffness of the shape in N/m. Defaults to 3e4.
    kd : float, optional
        Contact damping of the shape in N s/m. Defaults to 0.
    mu : float, optional
        Coulomb friction coefficient of the shape. Defaults to 0.6.
    margin : float, optional
        Margin of the shape in m: the particles collide with the surface offset outwards by this distance. Defaults to
        0.0025.
    gap : float, optional
        Contact gap of the shape in m, read by the contact of NeDO bodies only: a body shape and this one closer than
        the sum of their gaps hold contact records. The particles reach with ``NedoOptions.soft_contact_gap`` instead.
        Defaults to 0.1, Newton's ``ModelBuilder.rigid_gap``, which the shapes of the PR's examples take.
    """

    ke: PositiveFloat = 3.0e4
    kd: NonNegativeFloat = 0.0
    mu: NonNegativeFloat = 0.6
    margin: NonNegativeFloat = 0.0025
    gap: NonNegativeFloat = 0.1


class NedoOptions(GravityMixin, TimeBasedMixin):
    """
    Options configuring the NeDO solver: the step of Newton's ``SolverVBD`` whose iteration is a force pass followed
    by NeDO's learned optimizer, for cloth and tetrahedral solids colliding one way with Genesis' rigid bodies.

    One NeDO step runs per Genesis substep, or ``subcycles`` of them, each over the substep divided by ``subcycles``.
    The deformable network trained at 1/300 s.

    Parameters
    ----------
    iterations : int, optional
        NeDO iterations per step, each one force pass and one network pass. Defaults to 10.
    friction_epsilon : float, optional
        Slip speed in m/s below which friction is smoothed, for every contact kind. Defaults to 1e-2.
    initialization : str, optional
        Where the iterate starts in a step: "inertia-adaptive" (``x + dt v + dt^2 s g``, ``s`` the share of gravity the
        node followed in its last step), "inertia-full" (the inertial target) or "inertia-velocity-only"
        (``x + dt v``). Defaults to "inertia-adaptive".
    contact_penalty : str, optional
        Normal load ``N`` of a particle contact of penetration ``p``, stiffness ``k`` and band ``r``: "cubic" is
        ``k p^2 / r``, the law NeDO deformable trained with, "quadratic" is ``k p``. Defaults to "cubic".
    enable_self_contact : bool, optional
        Whether the triangles and edges of the particles collide with each other. Defaults to False.
    self_contact_margin : float, optional
        Distance in m at which a self-contact pair starts to interact, the band ``r`` of that contact. Defaults to 0.2,
        the value ``SolverVBD`` takes when ``SolverNeDO`` is given none.
    self_contact_gap : float, optional
        Extra distance in m for self-contact detection only: detection queries margin + gap. Defaults to 0.
    vertex_contact_buffer_size : int, optional
        Vertex-triangle pairs kept per vertex; more pairs are dropped. Defaults to 32.
    edge_contact_buffer_size : int, optional
        Edge-edge pairs kept per edge; more pairs are dropped. Defaults to 64.
    self_contact_force_storage : str, optional
        How the self-contact force holds its pair contributions: "per_slot" (a force array per pair slot, then a sum
        per particle; fastest with few environments, about 14 MB per environment on cloth_sphere and at most 798
        environments there), "gather" (no force arrays: each particle recomputes its pairs' contributions), or
        "auto": per_slot below ``collision.self_contact.GATHER_MIN_THREADS`` (2^18) particles x environments and
        wherever its arrays fit a quadrants tensor, gather otherwise (cloth_sphere gathers from 110 environments). Both give the same forces, bit for bit; per_slot past the tensor limit
        raises at build. Defaults to "auto".
    edge_parallel_epsilon : float, optional
        Below this value two edges count as parallel in edge-edge contact. Defaults to 1e-5.
    topological_contact_filter_threshold : int, optional
        Self-contact pairs closer than this number of mesh rings are ignored. Defaults to 2.
    rest_shape_contact_exclusion_radius : float, optional
        Self-contact pairs closer than this distance in m in the rest shape are ignored. Defaults to 0.
    dat_conservative_bound_relaxation : float, optional
        Scale in (0, 1) of the bound Divide and Truncate puts on a displacement. Defaults to 0.85.
    warp_contacts : bool, optional
        Use the CUDA garment graph for an unbatched MotionStepper. Defaults to False.
    collision_backend : str, optional
        Use fixed grid rows or a counted contact pool. The standalone solver uses gather storage for both.
        Coupled counting runs with symmetric contacts and no rest exclusion scatter each force to its four
        endpoints with atomic additions. Summation order can vary on the GPU.
    dat : bool, optional
        Apply displacement-aware truncation. Standalone plans can disable this and still evaluate contact forces.
    reuse_contacts : bool, optional
        Retain valid standalone DAT queries across initialization passes and continuous, unpinned rollouts.
    cuda_graph : bool, optional
        Enable graph replay of the learned particle step kernels and network on CUDA. Defaults to True.
    dat_init_max_passes : int, optional
        Maximum number of Divide-and-Truncate refresh passes during P4 initialization when self-contact is enabled.
        A single pass caps each particle's inertial prediction at ``0.5 * (self_contact_margin + self_contact_gap) *
        dat_conservative_bound_relaxation``; when fast motion hits that cap, each extra pass re-runs self-contact
        detection at the advanced iterate (only for environments that hit the cap, with no host readback) and
        continues toward the inertial target, matching original NeDO's 8-pass ``prepare()``. Set to 1 for single-pass
        initialization. Newton scenes with NeDO rigid bodies or a 22-input checkpoint
        default to one pass and accumulate displacement from the detection position. Other scenes default to
        8 passes. Explicit multi-pass runs use incremental truncation.
    history_at_step_start : str, optional
        What the first iteration of a step sees of the last step: "clear", "carry", "keep_scale" or "reset_scale" (see
        ``LearnedOptimizer`` of the pull request). Defaults to "clear" for the original 9 inputs and "carry" for the 22-input PR checkpoint.
    scale_by : str, optional
        The particles that share one gradient RMS and one step scale: "object" (one entity) or "world" (one
        environment). Defaults to "object".
    checkpoint_format : str, optional
        "standalone" uses the zhojyu/nedo three-axis weights, world-space features and persistent history.
    damping_rate : float, optional
        Exponential velocity decay rate per second for deformable particles.
    checkpoint : str, optional
        The NeDO deformable weights, a file in the selected checkpoint format, a local path, or a repo path of the
        Hub dataset Kashu7100/eden_policies, downloaded on first use. Defaults to "nedo/nedo_deformable.pt",
        the original 9-input file. Pass the latest PR 8 nedo_deformable.pt path for 22 inputs.
    network_backend : str, optional
        "quadrants" runs the float32 reference. "triton" requires CUDA or ROCm with zero-copy ndarrays.
        "auto" selects Triton for Newton checkpoints on CUDA ndarrays and Quadrants otherwise, including on AMD.
    precision : str, optional
        Network product format. Both networks support "fp32". The Triton network also supports "tf32" and
        "fp16" with float32 accumulation. The default "auto" selects TF32 for Triton where supported and FP32 otherwise.
    subcycles : int, optional
        NeDO steps per Genesis substep. The rigid colliders move linearly between the substep's start and end poses
        over them. Defaults to 1.
    soft_contact_ke : float, optional
        Particle contact stiffness of the model in N/m, Newton's ``model.soft_contact_ke``. Defaults to 1e3.
    soft_contact_kd : float, optional
        Particle contact damping of the model in N s/m. Defaults to 0.
    soft_contact_mu : float, optional
        Particle friction coefficient of the model. Defaults to 0.6.
    soft_contact_gap : float, optional
        Detection-only distance in m added to the particle radius for particle-collider contact queries. Defaults to
        0.01, Newton's ``CollisionPipeline`` default.
    colliders : str | tuple[str, ...], optional
        The Genesis rigid entities the particles collide with, by name, or "all". Defaults to "all".
    collider_contact : NedoColliderContact, optional
        Contact parameters of every collider not named in ``colliders_contact``. Defaults to ``NedoColliderContact()``.
    colliders_contact : dict[str, NedoColliderContact], optional
        Contact parameters of some colliders, by rigid entity name. Defaults to none.
    body_contact_slots : int, optional
        Most collider contacts one particle keeps per step. Newton keeps one per (particle, collider) pair; the port
        keeps a fixed number of slots per particle, filled in collider order, so that each particle sums its contacts
        in a fixed order. A particle within reach of more colliders raises at the next step. Defaults to 8.
    bound_launches : bool, optional
        Launch the NeDO step's kernels through :class:`~eden.engine.solvers.nedo.launch.NedoBoundLaunch`, which
        skips quadrants' per-call dispatch (about 9 us of host time per call on an RTX 3080, 33 calls per step) and
        gives the same results. It uses quadrants internals, checked at build. False launches through quadrants' own
        call. Defaults to True.
    rigid_joint_linear_ke : float, optional
        Penalty stiffness of the position constraints of the joints of NeDO bodies in N/m (``rigid_joint_linear_ke``
        of ``SolverNeDO``, ``PR/solver:98-103``): the linear row of every joint but a free one. Defaults to 1e5, the
        PR's value when the scene sets none.
    rigid_joint_angular_ke : float, optional
        The same for the rotation constraints, in N m/rad. Defaults to 1e5.
    rigid_joint_linear_kd : float, optional
        Damping of the position constraints of the joints in N s/m. Defaults to 0, the PR's value.
    rigid_joint_angular_kd : float, optional
        The same for the rotation constraints, in N m s/rad. Defaults to 0.
    rigid_single_body_gemv : bool, optional
        For a single body in a single CUDA environment, use full float32 matrix-vector products for the
        rigid network alongside the Triton particle network. Disabled by default to preserve identical
        rounding between one environment and a batch. Larger scenes keep the selected network backend.
    rigid_scale_by : str, optional
        The NeDO bodies that share one pair of step scales of NeDO rigid (``scale_by`` of ``NeDORigid``,
        ``PR/rigid:73-81``): "world", every body of an environment, the grouping the network of the package trained
        with; "articulation", the bodies of one articulation, a body in none being its own group. Defaults to
        "world".
    rigid_checkpoint : str, optional
        The NeDO rigid weights, which move the NeDO bodies, in the format and from the places of ``checkpoint``.
        Loaded only for a scene with NeDO bodies. Defaults to "nedo/nedo_rigid.pt", the PR 8 rigid weights.
    rigid_history_at_step_start : str, optional
        ``history_at_step_start`` of the NeDO bodies' optimizer (``NeDORigid``, ``PR/rigid:82``). Defaults to "carry",
        what NeDO rigid trained with: the history goes on from the last step, with the log step scales clamped to the
        checkpoint's carry bounds.
    dt : float, optional
        See ``TimeBasedMixin``: the substep every active solver of the scene takes. Defaults to None.
    gravity : tuple, optional
        Acceleration of the particles in m/s^2. Defaults to the scene's ``SimOptions.gravity``.
    """

    iterations: PositiveInt = 10
    friction_epsilon: PositiveFloat = 1.0e-2
    initialization: Literal["inertia-adaptive", "inertia-full", "inertia-velocity-only"] = "inertia-adaptive"
    contact_penalty: Literal["cubic", "quadratic"] = "cubic"
    enable_self_contact: StrictBool = False
    warp_contacts: StrictBool = False
    collision_backend: Literal["grid", "counting"] = "grid"
    dat: StrictBool = True
    reuse_contacts: StrictBool = False
    cuda_graph: StrictBool = True
    self_contact_margin: PositiveFloat = 0.2
    self_contact_gap: NonNegativeFloat = 0.0
    vertex_contact_buffer_size: PositiveInt = 32
    edge_contact_buffer_size: PositiveInt = 64
    self_contact_force_storage: Literal["auto", "per_slot", "gather"] = "auto"
    edge_parallel_epsilon: PositiveFloat = 1.0e-5
    topological_contact_filter_threshold: NonNegativeInt = 2
    rest_shape_contact_exclusion_radius: NonNegativeFloat = 0.0
    dat_conservative_bound_relaxation: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.85
    dat_init_max_passes: PositiveInt = 8
    history_at_step_start: Literal["clear", "carry", "keep_scale", "reset_scale"] = "clear"
    scale_by: Literal["object", "world"] = "object"
    # Standalone NeDO uses three world-space scales and carries history across time steps.
    checkpoint_format: Literal["newton", "standalone"] = "newton"
    damping_rate: NonNegativeFloat = 0.0
    checkpoint: str = "nedo/nedo_deformable.pt"
    network_backend: Literal["auto", "quadrants", "triton"] = "auto"
    precision: Literal["auto", "fp32", "tf32", "fp16"] = "auto"
    subcycles: PositiveInt = 1
    soft_contact_ke: PositiveFloat = 1.0e3
    soft_contact_kd: NonNegativeFloat = 0.0
    soft_contact_mu: NonNegativeFloat = 0.6
    soft_contact_gap: NonNegativeFloat = 0.01
    colliders: Literal["all"] | tuple[str, ...] = "all"
    collider_contact: NedoColliderContact = Field(default_factory=NedoColliderContact)
    colliders_contact: dict[str, NedoColliderContact] = Field(default_factory=dict)
    body_contact_slots: PositiveInt = 8
    bound_launches: bool = True
    rigid_joint_linear_ke: PositiveFloat = 1.0e5
    rigid_joint_angular_ke: PositiveFloat = 1.0e5
    rigid_joint_linear_kd: NonNegativeFloat = 0.0
    rigid_joint_angular_kd: NonNegativeFloat = 0.0
    rigid_single_body_gemv: StrictBool = False
    rigid_scale_by: Literal["world", "articulation"] = "world"
    rigid_checkpoint: str = "nedo/nedo_rigid.pt"
    rigid_history_at_step_start: Literal["clear", "carry", "keep_scale", "reset_scale"] = "carry"

    def contact_of(self, entity_name: str) -> NedoColliderContact:
        """The contact parameters of the rigid entity of this name as a collider."""
        return self.colliders_contact.get(entity_name, self.collider_contact)
