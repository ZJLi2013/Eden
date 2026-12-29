"""The NeDO deformable optimizer around its network: everything of a NeDO iteration of the particles but the network.

A port to quadrants of the particle half of newton-neural PR 8's optimizer (``_src/nedo/deformable.py``,
``_src/nedo/learned.py``, ``_src/nedo/optimizer_kernels.py`` and the start, frame and filter kernels of
``_src/nedo/kernels.py``), for ``B`` environments in one launch. Each environment holds its own copy of every group,
history and adaptive scale, and nothing one environment computes reads another, so environment ``b`` alone gives the
bits it gives in a batch.

One NeDO step, as the stepper drives it (spec sections 1.4, 1.5, 1.7):

1. :func:`func_nedo_initialize` (P4): Newton's ``forward_step`` (the step-start position, the inertial target
   ``y = x + dt (v + dt (g + f / m))``), then the start displacement of ``initialization``:
   ``"inertia-adaptive"`` ``dt v + dt^2 s g`` with the particle's adaptive scale ``s``, ``"inertia-velocity-only"``
   ``dt v``, ``"inertia-full"`` ``dt (v + dt (g + f / m))``. Zero on a kinematic particle.
2. Per iteration, after the force pass:

   - :func:`func_nedo_history_at_step_start` at the first iteration of a step applies ``history_at_step_start``;
   - :func:`func_nedo_evaluate_inputs`: the gradient ``-f`` (zero on a kinematic particle), per group its peak
     ``max |g|_inf``, the sum of ``(g / peak)^2``, the free count and the RMS; the frame of each particle; the 9 or 22 soft-
     clipped features;
   - the network (:meth:`NedoOptimizer.run_network` or the stepper's own call) writes ``direction`` and
     ``new_log_scale``;
   - :meth:`NedoOptimizer.evaluate_update`: the proposed update ``F (exp(new_log_scale) direction)`` in the world
     frame, zero on a kinematic particle, and the update the solver applies: the proposed one, or zero on a kinematic
     particle or a row that is not finite;
   - the stepper applies it (displacement, truncation) and passes the position change of the iteration to
     :meth:`NedoOptimizer.commit`, which stores the history.
3. :func:`func_nedo_update_adaptive_scale` (P9), before the velocity update: ``s = clamp(a.g / g.g, 0, 1)`` with the
   acceleration of the step, 1 in free fall and 0 at rest on a support.

Frames. The frame of particle ``i`` is its rest frame ``Q_i`` carried by the best rotation of its rest 1-ring onto the
current one: ``A = sum c_e r_e^T - (sum c_e)(sum r_e)^T / n`` over the CSR row of ``i`` (the self loop included),
``A = U S V^T``, ``F_i = U diag(1, 1, sign(det U det V)) V^T Q_i``. The SVD is Warp's ``svd3`` (``warp/native/svd.h``,
after E. Jang's ``svd3``, MIT): four Jacobi sweeps on ``A^T A``, then a Givens QR of ``A V``. It is ported operation for
operation so that the frames match the PR's to float32 rounding, isolated particles included: their ``A`` is zero, and
``svd3`` then returns a fixed rotation ``V`` from its Jacobi sweeps, not the identity.

Groups and determinism. The groups are the model's (``NedoModel.particle_group``), group ``g`` of environment ``b``
being the copy of object ``g`` in that environment. Every group reduction runs in a fixed order with no atomic: the
nodes of each group are cut into chunks of at most ``chunk_rows`` nodes in node order (``NetworkTopology.chunks``), and
one block of ``threads`` threads per (chunk, environment) reduces its chunk: thread ``t`` takes nodes ``t``,
``t + threads``, ... in order, then a tree in shared memory with a fixed pairing combines the threads
(:func:`func_nedo_block_reduce`). A block that needs a group's value combines the group's chunk results the same way.
The bits depend on ``chunk_rows`` and ``threads`` only, never on the batch. The PR's reductions are atomic adds; on the
CPU, Warp runs them in node order. On the CPU a block is one thread and a chunk a whole group by default, so the sum of
squares is the PR's CPU sum, term for term. On a GPU the defaults are chunks of :data:`CHUNK_ROWS` nodes and blocks of
as many threads, and the RMS differs from a node-order sum by its rounding (a few 1e-6 relative on the recorded
scenes). Every top-level loop is bounded by :class:`NedoOptimizerSizes`, so each is one launch of the size it needs.

Free particles. A particle is free when its ``ACTIVE`` flag is set and its mass positive, read from
``NedoParticlesInfo`` at every call, so a pin or a mass set between steps takes effect at the next step. The free count
of a group is counted with the peak, at every iteration. The PR computes the free mask and the free counts once, in
``bind``, and binds again in ``SolverNeDO.notify_model_changed``, which also gives every world a fresh history (zero
stored vectors, the initial log step scale) and keeps the adaptive scale; :meth:`NedoOptimizer.notify_flags_changed` is
that reset, for the solver to call after it changes the flags.

Layout. Per-particle arrays are ``(N, B)`` with a 3-vector or 3x3 element; the network's arrays are plain row-major
``(N, B, C)`` (``features``, ``direction``) and ``(G, B, 1)`` (``scratch.log_scale``, ``new_log_scale``), the
layout :class:`eden.engine.solvers.nedo.network.NedoNetwork` takes. The history (the last gradient and update, the log
step scale and the adaptive scale) is STATE, so ``scene.reset(state, envs_idx)`` restores it with the particles. Genesis
selects the environments of a STATE array on its last axis, so every history array has the environment last: the log
step scale is ``history.log_scale`` (G, 1, B), and :func:`func_nedo_evaluate_inputs` copies it into the network's
``scratch.log_scale`` (G, B, 1) at every iteration.

Not done here: the force pass (``forces.py``), the truncation (``collision/truncation.py``) and the order of the phases
(``stepper.py``).
"""

import dataclasses
import math

import genesis as gs
import numpy as np
import quadrants as qd
from genesis.utils.data import ENVS, Config, Data, DataKind, Size, field
from genesis.utils.misc import qd_isfinite

from eden.engine.solvers.nedo.data import PARTICLES, NedoParticlesInfo
from eden.engine.solvers.nedo.network import NetworkTopology

#: Normalisation groups of the optimizer (objects, or one per scene with ``scale_by="world"``).
GROUPS = Size("groups")
#: Chunks of the fixed-order group reductions; a chunk lies inside one group.
GROUP_CHUNKS = Size("group_chunks")
#: Directed edges of the NeDO graph, self loops included.
GRAPH_EDGES = Size("graph_edges")

#: Nodes per chunk of the group reductions on a GPU, and threads per block (a power of two).
CHUNK_ROWS = 128
#: Threads per block of the frame fit on a GPU.
FRAME_THREADS = 64
#: Step scales per group of NeDO deformable (the network's ``scale_size``).
SCALE_SIZE = Size("scales")
FEATURES = Size("features")
OLDER_ROWS = Size("older_rows")
#: Values of ``initialization`` (``NedoOptions.initialization``), and the code each kernel branches on.
INITIALIZATIONS = {"inertia-full": 0, "inertia-adaptive": 1, "inertia-velocity-only": 2}
#: Values of ``history_at_step_start``: (clear the stored vectors, reset the log step scale) at the first iteration.
HISTORY_AT_STEP_START = {
    "clear": (True, True),
    "carry": (False, False),
    "keep_scale": (True, False),
    "reset_scale": (False, True),
}


class NedoOptimizerGraph(Data, kind=DataKind.CONSTANT):
    """
    The graph, rest frames and groups of the optimizer, shared by every environment.

    `source` / `row_ptr` are the NeDO graph as a CSR by target (`NedoModel.graph_source` / `graph_row_ptr`), `rest_edge`
    the rest vector of each graph edge and `rest_frame` the rest frame of each particle (columns u, v, N). `pool_nodes`
    lists the particles group by group in node order; chunk `ch` is `pool_nodes[chunk_start[ch]:chunk_start[ch] +
    chunk_count[ch]]`, inside group `chunk_group[ch]`, and group `g` holds chunks `group_chunk_ptr[g]` to
    `group_chunk_ptr[g + 1]`. `initial_log_scale` is the log step scale a group starts with (`log(initial_scale)` of the
    checkpoint).
    """

    source: qd.Tensor = field(qd.i32, shape=(GRAPH_EDGES,))
    row_ptr: qd.Tensor = field(qd.i32, shape=(PARTICLES + 1,))
    rest_edge: qd.Tensor = field((qd.f32, 3), shape=(GRAPH_EDGES,))
    rest_frame: qd.Tensor = field((qd.f32, (3, 3)), shape=(PARTICLES,))
    group: qd.Tensor = field(qd.i32, shape=(PARTICLES,))
    pool_nodes: qd.Tensor = field(qd.i32, shape=(PARTICLES,))
    chunk_start: qd.Tensor = field(qd.i32, shape=(GROUP_CHUNKS,))
    chunk_count: qd.Tensor = field(qd.i32, shape=(GROUP_CHUNKS,))
    chunk_group: qd.Tensor = field(qd.i32, shape=(GROUP_CHUNKS,))
    group_chunk_ptr: qd.Tensor = field(qd.i32, shape=(GROUPS + 1,))
    initial_log_scale: qd.Tensor = field(qd.f32, shape=())


class NedoOptimizerHistory(Data, kind=DataKind.STATE, shape=(PARTICLES, ENVS)):
    """
    What one iteration or step of the optimizer leaves for the next, per environment.

    `last_gradient` / `last_update` are the gradient and the applied update of the last iteration in the world frame,
    zero on a kinematic particle; `log_scale` the log step scale of each group, read by the next iteration's features
    and network; `adaptive_scale` the share of gravity in the start of the next step (`"inertia-adaptive"`). The
    environment is the last axis of every array, where `scene.reset(state, envs_idx)` selects it.
    """

    last_gradient: qd.Tensor = field((qd.f32, 3))
    last_update: qd.Tensor = field((qd.f32, 3))
    # Four consecutive world vectors per particle (gradient, applied update), newest pair first.
    older: qd.Tensor = field((qd.f32, 3), shape=(OLDER_ROWS, ENVS))
    log_scale: qd.Tensor = field(qd.f32, shape=(GROUPS, SCALE_SIZE, ENVS))
    adaptive_scale: qd.Tensor = field(qd.f32)


class NedoOptimizerScratch(Data, kind=DataKind.SCRATCH, shape=(PARTICLES, ENVS)):
    """
    What one iteration of the optimizer writes before it reads it, per environment.

    Per particle: the `gradient` (world frame), its `squares` over the peak of its group (then their running sum), the
    `frames` (columns: two tangents, normal), the network's `features`
    and `direction`, the `proposed` update and the `update` the solver applies (both world frame), and the `stored`
    update (the applied one, zero on a kinematic particle). Per group: the `peak` of the gradient, its `scaled_squares`,
    the `free_count`, the `rms`, the `log_scale` of the history in the network's layout, the network's `new_log_scale`
    and the `flag` of a group whose history restarts. The
    `chunk_*` arrays hold the partial results of each chunk of the group reductions.
    """

    gradient: qd.Tensor = field((qd.f32, 3))
    squares: qd.Tensor = field(qd.f32)
    frames: qd.Tensor = field((qd.f32, (3, 3)))
    features: qd.Tensor = field(qd.f32, shape=(PARTICLES, ENVS, FEATURES))
    direction: qd.Tensor = field(qd.f32, shape=(PARTICLES, ENVS, 3))
    proposed: qd.Tensor = field((qd.f32, 3))
    update: qd.Tensor = field((qd.f32, 3))
    stored: qd.Tensor = field((qd.f32, 3))
    log_scale: qd.Tensor = field(qd.f32, shape=(GROUPS, ENVS, SCALE_SIZE))
    new_log_scale: qd.Tensor = field(qd.f32, shape=(GROUPS, ENVS, SCALE_SIZE))
    peak: qd.Tensor = field(qd.f32, shape=(GROUPS, ENVS))
    scaled_squares: qd.Tensor = field(qd.f32, shape=(GROUPS, ENVS))
    free_count: qd.Tensor = field(qd.f32, shape=(GROUPS, ENVS))
    rms: qd.Tensor = field(qd.f32, shape=(GROUPS, ENVS))
    flag: qd.Tensor = field(qd.i32, shape=(GROUPS, ENVS))
    chunk_peak: qd.Tensor = field(qd.f32, shape=(GROUP_CHUNKS, ENVS))
    chunk_free: qd.Tensor = field(qd.i32, shape=(GROUP_CHUNKS, ENVS))
    chunk_squares: qd.Tensor = field(qd.f32, shape=(GROUP_CHUNKS, ENVS))
    chunk_flag: qd.Tensor = field(qd.i32, shape=(GROUP_CHUNKS, ENVS))


@dataclasses.dataclass(frozen=True)
class NedoOptimizerData:
    """The three structs of the optimizer, registered with the solver as one (``NedoSolver.register_struct``)."""

    graph: NedoOptimizerGraph
    history: NedoOptimizerHistory
    scratch: NedoOptimizerScratch


class NedoOptimizerSizes(Config):
    """
    Compile-time sizes of the optimizer kernels; every top-level loop is bounded by them, so each loop is one launch.

    `threads` is the block size of the group reductions (a power of two; 1 on the CPU, where a block is one thread)
    and `rows_per_thread` the nodes each thread of a block takes, `ceil(largest chunk / threads)`. `exact_fma` (the
    CPU) emulates Warp's `fmaf` in the frame fit's 3x3 products in float64 (:func:`func_nedo_mat_mul`).
    """

    particles: int
    envs: int
    groups: int
    chunks: int
    threads: int
    rows_per_thread: int
    exact_fma: bool
    scales: int
    inputs: int
    velocity_decay_bits: int
    separate_gravity: bool


def _row_major(*arrays_and_ndims) -> dict:
    """A layout table storing each array of ``(field, ndim)`` row-major: the environment after the particle or group
    and the channel innermost, ``[i, b, c]``, on every backend (Genesis would put the environment first on the CPU).
    """
    return {array: tuple(range(ndim)) for array, ndim in arrays_and_ndims}


_HISTORY_LAYOUT = _row_major(
    (NedoOptimizerHistory.last_gradient, 2),
    (NedoOptimizerHistory.last_update, 2),
    (NedoOptimizerHistory.older, 2),
    (NedoOptimizerHistory.log_scale, 3),
    (NedoOptimizerHistory.adaptive_scale, 2),
)
_SCRATCH_LAYOUT = _row_major(
    *[
        (getattr(NedoOptimizerScratch, name), 2)
        for name in ("gradient", "squares", "frames", "proposed", "update", "stored")
    ],
    (NedoOptimizerScratch.features, 3),
    (NedoOptimizerScratch.direction, 3),
    (NedoOptimizerScratch.log_scale, 3),
    (NedoOptimizerScratch.new_log_scale, 3),
    *[
        (getattr(NedoOptimizerScratch, name), 2)
        for name in ("peak", "scaled_squares", "free_count", "rms", "flag")
        + ("chunk_peak", "chunk_free", "chunk_squares", "chunk_flag")
    ],
)


# ----------------------------------------------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def func_nedo_is_free(particles_info: NedoParticlesInfo, i_p):
    """A particle the optimizer moves: ``ACTIVE`` (bit 1 of the flags) and of positive mass."""
    return (particles_info.flags[i_p] & 1) != 0 and particles_info.mass[i_p] > qd.f32(0.0)


@qd.func
def func_nedo_at_least(value, lower):
    """``value``, or ``lower`` when it is below; a value that is not a number stays (``PR/OK:45-51``)."""
    result = value
    if value < lower:
        result = lower
    return result


@qd.func
def func_nedo_soft_clip(x):
    """``10 tanh(x / 10)``, the smooth limit on every network input."""
    return qd.f32(10.0) * qd.tanh(x / qd.f32(10.0))


@qd.func
def func_nedo_to_local(frame, v):
    """``F^T v``: a world vector in the frame ``F`` (columns: two tangents, normal)."""
    return qd.Vector(
        [
            frame[0, 0] * v[0] + frame[1, 0] * v[1] + frame[2, 0] * v[2],
            frame[0, 1] * v[0] + frame[1, 1] * v[1] + frame[2, 1] * v[2],
            frame[0, 2] * v[0] + frame[1, 2] * v[1] + frame[2, 2] * v[2],
        ],
        dt=qd.f32,
    )


@qd.func
def func_nedo_fma(a, b, c):
    """``a b + c`` with one rounding to float32, as ``fmaf``: the float64 product of two float32 is exact. (Rounding
    the float64 sum to float32 differs from a fused rounding only when it lands on a float32 tie.)
    """
    return qd.cast(qd.cast(a, qd.f64) * qd.cast(b, qd.f64) + qd.cast(c, qd.f64), qd.f32)


@qd.func
def func_nedo_mat_mul(a, b, exact_fma: qd.template()):
    """``a b`` for 3x3 matrices as Warp's ``mul``: each entry a chain of ``fmaf`` over ``k`` in order. With
    ``exact_fma`` (the CPU) each ``fmaf`` is emulated in float64, which matches Warp's CPU build bit for bit; on CUDA
    the chain is written as multiply-adds, which fast math contracts to the hardware's ``fma`` (float64 runs at 1/64
    of the float32 rate on a consumer GPU).
    """
    m = qd.Matrix.zero(qd.f32, 3, 3)
    for i, j in qd.static(qd.ndrange(3, 3)):
        if qd.static(exact_fma):
            m[i, j] = func_nedo_fma(
                a[i, 2], b[2, j], func_nedo_fma(a[i, 1], b[1, j], func_nedo_fma(a[i, 0], b[0, j], qd.f32(0.0)))
            )
        else:
            m[i, j] = a[i, 2] * b[2, j] + (a[i, 1] * b[1, j] + a[i, 0] * b[0, j])
    return m


@qd.func
def func_nedo_det3(m):
    """``det m`` as Warp computes it: ``row0 . (row1 x row2)``."""
    c0 = m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1]
    c1 = m[1, 2] * m[2, 0] - m[1, 0] * m[2, 2]
    c2 = m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]
    return m[0, 0] * c0 + m[0, 1] * c1 + m[0, 2] * c2


@qd.func
def func_nedo_jacobi_conjugation(s, q, x: qd.template(), y: qd.template(), z: qd.template()):
    """One Jacobi rotation of Warp's ``svd3`` (``jacobiConjugation``): ``s`` holds the symmetric matrix as
    ``(s11, s21, s22, s31, s32, s33)``, ``q`` the accumulated rotation as a quaternion ``(x, y, z, w)``. Returns both,
    the matrix rearranged for the next pair.
    """
    # approximateGivensQuaternion; 5.828... is 3 + sqrt(8), the other two cos(pi / 8) and sin(pi / 8)
    ch = qd.f32(2.0) * (s[0] - s[2])
    sh = s[1]
    use_angle = qd.f32(5.82842712474619) * sh * sh < ch * ch
    w = qd.f32(1.0) / qd.sqrt(ch * ch + sh * sh)
    if use_angle:
        ch = w * ch
        sh = w * sh
    else:
        ch = qd.f32(0.9238795325112867)
        sh = qd.f32(0.3826834323650898)
    scale = ch * ch + sh * sh
    a = (ch * ch - sh * sh) / scale
    b = (qd.f32(2.0) * sh * ch) / scale
    s11 = a * (a * s[0] + b * s[1]) + b * (a * s[1] + b * s[2])
    s21 = a * (-b * s[0] + a * s[1]) + b * (-b * s[1] + a * s[2])
    s22 = -b * (-b * s[0] + a * s[1]) + a * (-b * s[1] + a * s[2])
    s31 = a * s[3] + b * s[4]
    s32 = -b * s[3] + a * s[4]
    s33 = s[5]
    t = qd.Vector([q[0] * sh, q[1] * sh, q[2] * sh], dt=qd.f32)
    sh = sh * q[3]
    r = q * ch
    r[z] = r[z] + sh
    r[3] = r[3] - t[z]
    r[x] = r[x] + t[y]
    r[y] = r[y] - t[x]
    # the next pair: (s22, s32, s33, s21, s31, s11)
    return qd.Vector([s22, s32, s33, s21, s31, s11], dt=qd.f32), r


@qd.func
def func_nedo_qr_givens(a1, a2):
    """``QRGivensQuaternion`` of Warp's ``svd3``: the (cos, sin) of the half angle that zeroes ``a2`` against ``a1``."""
    epsilon = qd.f32(1.0e-6)
    rho = qd.sqrt(a1 * a1 + a2 * a2)
    sh = qd.select(rho > epsilon, a2, qd.f32(0.0))
    ch = qd.abs(a1) + qd.max(rho, epsilon)
    if a1 < qd.f32(0.0):
        swapped = sh
        sh = ch
        ch = swapped
    w = qd.f32(1.0) / qd.sqrt(ch * ch + sh * sh)
    return ch * w, sh * w


@qd.func
def func_nedo_svd3_uv(m):
    """``U`` and ``V`` of ``m = U S V^T`` as Warp's ``svd3`` computes them in float32 (``warp/native/svd.h:449-499``)."""
    # A^T A, the entries the Jacobi sweeps read (multAtB)
    s = qd.Vector(
        [
            m[0, 0] * m[0, 0] + m[1, 0] * m[1, 0] + m[2, 0] * m[2, 0],
            m[0, 1] * m[0, 0] + m[1, 1] * m[1, 0] + m[2, 1] * m[2, 0],
            m[0, 1] * m[0, 1] + m[1, 1] * m[1, 1] + m[2, 1] * m[2, 1],
            m[0, 2] * m[0, 0] + m[1, 2] * m[1, 0] + m[2, 2] * m[2, 0],
            m[0, 2] * m[0, 1] + m[1, 2] * m[1, 1] + m[2, 2] * m[2, 1],
            m[0, 2] * m[0, 2] + m[1, 2] * m[1, 2] + m[2, 2] * m[2, 2],
        ],
        dt=qd.f32,
    )
    q = qd.Vector([qd.f32(0.0), qd.f32(0.0), qd.f32(0.0), qd.f32(1.0)], dt=qd.f32)
    for _ in qd.static(range(4)):
        s, q = func_nedo_jacobi_conjugation(s, q, 0, 1, 2)
        s, q = func_nedo_jacobi_conjugation(s, q, 1, 2, 0)
        s, q = func_nedo_jacobi_conjugation(s, q, 2, 0, 1)

    # quatToMat3
    qxx, qyy, qzz = q[0] * q[0], q[1] * q[1], q[2] * q[2]
    qxz, qxy, qyz = q[0] * q[2], q[0] * q[1], q[1] * q[2]
    qwx, qwy, qwz = q[3] * q[0], q[3] * q[1], q[3] * q[2]
    v = qd.Matrix(
        [
            [qd.f32(1.0) - qd.f32(2.0) * (qyy + qzz), qd.f32(2.0) * (qxy - qwz), qd.f32(2.0) * (qxz + qwy)],
            [qd.f32(2.0) * (qxy + qwz), qd.f32(1.0) - qd.f32(2.0) * (qxx + qzz), qd.f32(2.0) * (qyz - qwx)],
            [qd.f32(2.0) * (qxz - qwy), qd.f32(2.0) * (qyz + qwx), qd.f32(1.0) - qd.f32(2.0) * (qxx + qyy)],
        ],
        dt=qd.f32,
    )

    # B = A V (multAB, sums left to right)
    bm = qd.Matrix.zero(qd.f32, 3, 3)
    for i, j in qd.static(qd.ndrange(3, 3)):
        bm[i, j] = m[i, 0] * v[0, j] + m[i, 1] * v[1, j] + m[i, 2] * v[2, j]

    # sortSingularValues: columns by decreasing norm, a swapped column negated to keep det V
    rho = qd.Vector(
        [
            bm[0, 0] * bm[0, 0] + bm[1, 0] * bm[1, 0] + bm[2, 0] * bm[2, 0],
            bm[0, 1] * bm[0, 1] + bm[1, 1] * bm[1, 1] + bm[2, 1] * bm[2, 1],
            bm[0, 2] * bm[0, 2] + bm[1, 2] * bm[1, 2] + bm[2, 2] * bm[2, 2],
        ],
        dt=qd.f32,
    )
    for c0, c1 in qd.static(((0, 1), (0, 2), (1, 2))):
        if rho[c0] < rho[c1]:
            for r in qd.static(range(3)):
                swapped = bm[r, c0]
                bm[r, c0] = bm[r, c1]
                bm[r, c1] = -swapped
                swapped = v[r, c0]
                v[r, c0] = v[r, c1]
                v[r, c1] = -swapped
            if qd.static(c0 == 0):
                swapped = rho[c0]
                rho[c0] = rho[c1]
                rho[c1] = swapped

    # QRDecomposition: three Givens rotations; U is their product
    ch1, sh1 = func_nedo_qr_givens(bm[0, 0], bm[1, 0])
    a = qd.f32(1.0) - qd.f32(2.0) * sh1 * sh1
    b = qd.f32(2.0) * ch1 * sh1
    # the entries of R that the next two rotations read
    r11 = a * bm[0, 0] + b * bm[1, 0]
    r12 = a * bm[0, 1] + b * bm[1, 1]
    r22 = -b * bm[0, 1] + a * bm[1, 1]
    r31 = bm[2, 0]
    r32 = bm[2, 1]

    ch2, sh2 = func_nedo_qr_givens(r11, r31)
    a = qd.f32(1.0) - qd.f32(2.0) * sh2 * sh2
    b = qd.f32(2.0) * ch2 * sh2
    b22 = r22
    b32 = -b * r12 + a * r32

    ch3, sh3 = func_nedo_qr_givens(b22, b32)

    sh12 = sh1 * sh1
    sh22 = sh2 * sh2
    sh32 = sh3 * sh3
    u = qd.Matrix(
        [
            [
                (-qd.f32(1.0) + qd.f32(2.0) * sh12) * (-qd.f32(1.0) + qd.f32(2.0) * sh22),
                qd.f32(4.0) * ch2 * ch3 * (-qd.f32(1.0) + qd.f32(2.0) * sh12) * sh2 * sh3
                + qd.f32(2.0) * ch1 * sh1 * (-qd.f32(1.0) + qd.f32(2.0) * sh32),
                qd.f32(4.0) * ch1 * ch3 * sh1 * sh3
                - qd.f32(2.0) * ch2 * (-qd.f32(1.0) + qd.f32(2.0) * sh12) * sh2 * (-qd.f32(1.0) + qd.f32(2.0) * sh32),
            ],
            [
                qd.f32(2.0) * ch1 * sh1 * (qd.f32(1.0) - qd.f32(2.0) * sh22),
                -qd.f32(8.0) * ch1 * ch2 * ch3 * sh1 * sh2 * sh3
                + (-qd.f32(1.0) + qd.f32(2.0) * sh12) * (-qd.f32(1.0) + qd.f32(2.0) * sh32),
                -qd.f32(2.0) * ch3 * sh3
                + qd.f32(4.0) * sh1 * (ch3 * sh1 * sh3 + ch1 * ch2 * sh2 * (-qd.f32(1.0) + qd.f32(2.0) * sh32)),
            ],
            [
                qd.f32(2.0) * ch2 * sh2,
                qd.f32(2.0) * ch3 * (qd.f32(1.0) - qd.f32(2.0) * sh22) * sh3,
                (-qd.f32(1.0) + qd.f32(2.0) * sh22) * (-qd.f32(1.0) + qd.f32(2.0) * sh32),
            ],
        ],
        dt=qd.f32,
    )
    return u, v


@qd.func
def func_nedo_fit_frame(sizes: qd.template(), graph: NedoOptimizerGraph, positions: qd.template(), i_p, i_b):
    """The frame of particle ``i_p`` in environment ``i_b``: its rest frame carried by the best rotation of its rest
    1-ring onto the current one (``PR/K:1205-1240``).
    """
    origin = positions[i_p, i_b]
    mean = qd.Vector.zero(qd.f32, 3)
    rest_mean = qd.Vector.zero(qd.f32, 3)
    covariance = qd.Matrix.zero(qd.f32, 3, 3)
    begin = graph.row_ptr[i_p]
    end = graph.row_ptr[i_p + 1]
    for e in range(begin, end):
        current = positions[graph.source[e], i_b] - origin
        rest = graph.rest_edge[e]
        mean = mean + current
        rest_mean = rest_mean + rest
        for r, c in qd.static(qd.ndrange(3, 3)):
            covariance[r, c] = covariance[r, c] + current[r] * rest[c]
    count = qd.cast(qd.max(end - begin, 1), qd.f32)
    for r, c in qd.static(qd.ndrange(3, 3)):
        covariance[r, c] = covariance[r, c] - (mean[r] * rest_mean[c]) / count
    u, v = func_nedo_svd3_uv(covariance)
    side = qd.f32(1.0)
    if func_nedo_det3(u) * func_nedo_det3(v) < qd.f32(0.0):
        side = qd.f32(-1.0)
    for r in qd.static(range(3)):
        u[r, 2] = u[r, 2] * side
    rotation = func_nedo_mat_mul(u, v.transpose(), sizes.exact_fma)
    return func_nedo_mat_mul(rotation, graph.rest_frame[i_p], sizes.exact_fma)


#: The smallest normal float32 (``2^-126``).
TINY = 1.1754943508222875e-38


@qd.func
def func_nedo_group_rms(peak, scaled_squares, free_count):
    """RMS of the gradient over the free coordinates of a group from its peak and scaled squares (``PR/OK:108-112``):
    the peak keeps the squares of a stiff gradient finite.
    """
    tiny = qd.f32(TINY)
    mean_square = scaled_squares / qd.max(qd.f32(3.0) * free_count, qd.f32(1.0))
    return func_nedo_at_least(peak * qd.sqrt(func_nedo_at_least(mean_square, tiny)), tiny)


@qd.func
def func_nedo_block_reduce(value, t, sizes: qd.template(), dtype: qd.template(), op: qd.template()):
    """``value`` of the ``sizes.threads`` threads of a block combined and returned to each of them; ``op`` is
    ``"sum"`` or ``"max"``. A tree in shared memory with a fixed pairing (thread ``t`` takes ``t + stride``, the stride
    halving from ``threads / 2`` to 1) and no atomic, so the bits depend on the block size alone, never on the launch
    or the batch. With one thread per block (the CPU) it is ``value``. Every thread of the block must call it.
    """
    total = value
    if qd.static(sizes.threads > 1):
        shared = qd.simt.block.SharedArray((sizes.threads,), dtype)
        shared[t] = value
        qd.simt.block.sync()
        for level in qd.static(range(sizes.threads.bit_length() - 1)):
            stride = qd.static(sizes.threads >> (level + 1))
            if t < stride:
                if qd.static(op == "sum"):
                    shared[t] = shared[t] + shared[t + stride]
                if qd.static(op == "max"):
                    shared[t] = qd.max(shared[t], shared[t + stride])
            qd.simt.block.sync()
        total = shared[0]
        qd.simt.block.sync()
    return total


# ----------------------------------------------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------------------------------------------
#
# Two loop shapes, both bounded by ``sizes`` (compile-time) so that each top-level loop is one launch of the size it
# needs. Flat: one thread per (particle, environment), ``i = i_p * B + i_b``. Block: one block of ``sizes.threads``
# threads per (chunk, environment); thread ``t`` takes the nodes ``t``, ``t + threads``, ... of the chunk in order,
# then the block combines the threads with :func:`func_nedo_block_reduce`. A block that needs a group's value
# combines the group's chunk results itself the same way, so no launch is spent on a group-level pass.


@qd.func
def func_clear_particle_history(sizes: qd.template(), history: NedoOptimizerHistory, i_p, i_b):
    history.last_gradient[i_p, i_b] = qd.Vector.zero(qd.f32, 3)
    history.last_update[i_p, i_b] = qd.Vector.zero(qd.f32, 3)
    if qd.static(sizes.inputs == 22):
        for k in qd.static(range(4)):
            history.older[4 * i_p + k, i_b] = qd.Vector.zero(qd.f32, 3)


@qd.func
def func_nedo_history_at_step_start(
    sizes: qd.template(),
    clear_vectors: qd.template(),
    reset_scale: qd.template(),
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
):
    """``history_at_step_start`` at the first iteration of a step (``PR/learned:267-272``). Thread ``(i_p, i_b)`` also
    resets group ``i_p``'s log step scale: every group has a node, so there are at least as many particles as groups.
    """
    for i in range(qd.static(sizes.particles * sizes.envs)):
        i_p = i // sizes.envs
        i_b = i % sizes.envs
        if qd.static(clear_vectors):
            func_clear_particle_history(sizes, history, i_p, i_b)
        if qd.static(reset_scale):  # noqa: SIM102 (a static branch around a run-time one)
            if i_p < sizes.groups:
                for i_s in qd.static(range(sizes.scales)):
                    history.log_scale[i_p, i_s, i_b] = graph.initial_log_scale[None]


@qd.kernel
def kernel_nedo_history_at_step_start(
    sizes: qd.template(),
    clear_vectors: qd.template(),
    reset_scale: qd.template(),
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
):
    func_nedo_history_at_step_start(sizes, clear_vectors, reset_scale, graph, history)


@qd.func
def func_nedo_evaluate_inputs(
    sizes: qd.template(),
    fit_frames: qd.template(),
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
    scratch: NedoOptimizerScratch,
    particles_info: NedoParticlesInfo,
    forces: qd.template(),
    positions: qd.template(),
):
    """The network inputs of one iteration in four top-level loops (one CUDA graph in
    the unfused test kernel).

    0. Unless ``fit_frames`` is false, the frame of each particle (``PR/K:1205-1240``), flat in blocks of
       :data:`FRAME_THREADS`: the fit is a long dependent chain per particle (an SVD), so it is spread over many small
       blocks rather than over the few blocks of the reductions.
    1. The gradient ``-f`` (zero on a kinematic particle, ``PR/OK:116-135``) and the peak ``max |g|_inf`` and the free
       count of each chunk (a max is exact in any order; the count is an integer).
    2. The peak and free count of the chunk's group from its chunks, then the sum over the chunk of the squares of the
       gradient over that peak (``PR/OK:295-330``). The first chunk of a group writes the group's peak and free count.
       A thread writes the squares of its nodes, then sums them in node order and stores the running sum back over
       ``scratch.squares``: under fast math the compiler would otherwise fuse or vectorize the sum and change its
       order (and its bits; on the CPU the PR's sum is a node-order sum of the stored squares).
    3. The group's sum of scaled squares from its chunks in order and its RMS (``PR/OK:331-353``), then the 9 or 22 features
       of each node: gradient and last gradient over the RMS, last update over the step scale, in the frame,
       soft-clipped. The first chunk of a group writes the group's sum, RMS and log step scale in the network's
       layout.
    """
    # 0. frames
    if qd.static(fit_frames):
        qd.loop_config(block_dim=FRAME_THREADS)
        for i in range(qd.static(sizes.particles * sizes.envs)):
            i_p = i // sizes.envs
            i_b = i % sizes.envs
            if qd.static(sizes.scales == 3):
                # The standalone checkpoint sees world-space vectors, including on collapsed tets.
                scratch.frames[i_p, i_b] = qd.Matrix.identity(qd.f32, 3)
            else:
                scratch.frames[i_p, i_b] = func_nedo_fit_frame(sizes, graph, positions, i_p, i_b)

    # 1. gradient, chunk peak and free count
    qd.loop_config(block_dim=sizes.threads)
    for i in range(qd.static(sizes.chunks * sizes.envs * sizes.threads)):
        t = i % sizes.threads
        i_c = i // sizes.threads // sizes.envs
        i_b = i // sizes.threads % sizes.envs
        first = graph.chunk_start[i_c]
        count = graph.chunk_count[i_c]
        peak = qd.f32(0.0)
        free = 0
        for r in range(sizes.rows_per_thread):
            k = t + r * sizes.threads
            if k < count:
                i_p = graph.pool_nodes[first + k]
                value = qd.Vector.zero(qd.f32, 3)
                if func_nedo_is_free(particles_info, i_p):
                    value = -forces[i_p, i_b]
                    free = free + 1
                scratch.gradient[i_p, i_b] = value
                peak = qd.max(peak, qd.max(qd.max(qd.abs(value[0]), qd.abs(value[1])), qd.abs(value[2])))
        peak = func_nedo_block_reduce(peak, t, sizes, qd.f32, "max")
        free = func_nedo_block_reduce(free, t, sizes, qd.i32, "sum")
        if t == 0:
            scratch.chunk_peak[i_c, i_b] = peak
            scratch.chunk_free[i_c, i_b] = free
    # 2. group peak and free count, chunk sum of scaled squares
    qd.loop_config(block_dim=sizes.threads)
    for i in range(qd.static(sizes.chunks * sizes.envs * sizes.threads)):
        t = i % sizes.threads
        i_c = i // sizes.threads // sizes.envs
        i_b = i // sizes.threads % sizes.envs
        i_g = graph.chunk_group[i_c]
        begin = graph.group_chunk_ptr[i_g]
        end = graph.group_chunk_ptr[i_g + 1]
        peak = qd.f32(0.0)
        free = 0
        j = begin + t
        while j < end:
            peak = qd.max(peak, scratch.chunk_peak[j, i_b])
            free = free + scratch.chunk_free[j, i_b]
            j = j + sizes.threads
        peak = func_nedo_block_reduce(peak, t, sizes, qd.f32, "max")
        free = func_nedo_block_reduce(free, t, sizes, qd.i32, "sum")
        divisor = peak
        if not divisor > qd.f32(0.0):
            divisor = qd.f32(1.0)
        first = graph.chunk_start[i_c]
        count = graph.chunk_count[i_c]
        for r in range(sizes.rows_per_thread):
            k = t + r * sizes.threads
            if k < count:
                i_p = graph.pool_nodes[first + k]
                g = scratch.gradient[i_p, i_b]
                x = g[0] / divisor
                y = g[1] / divisor
                z = g[2] / divisor
                scratch.squares[i_p, i_b] = x * x + y * y + z * z
        total = qd.f32(0.0)
        for r in range(sizes.rows_per_thread):
            k = t + r * sizes.threads
            if k < count:
                i_p = graph.pool_nodes[first + k]
                total = total + scratch.squares[i_p, i_b]
                scratch.squares[i_p, i_b] = total
        total = func_nedo_block_reduce(total, t, sizes, qd.f32, "sum")
        if t == 0:
            scratch.chunk_squares[i_c, i_b] = total
            if i_c == begin:
                scratch.peak[i_g, i_b] = peak
                scratch.free_count[i_g, i_b] = qd.cast(free, qd.f32)
    # 3. group sum of scaled squares, RMS, features
    qd.loop_config(block_dim=sizes.threads)
    for i in range(qd.static(sizes.chunks * sizes.envs * sizes.threads)):
        t = i % sizes.threads
        i_c = i // sizes.threads // sizes.envs
        i_b = i // sizes.threads % sizes.envs
        i_g = graph.chunk_group[i_c]
        begin = graph.group_chunk_ptr[i_g]
        end = graph.group_chunk_ptr[i_g + 1]
        total = qd.f32(0.0)
        j = begin + t
        while j < end:
            total = total + scratch.chunk_squares[j, i_b]
            j = j + sizes.threads
        total = func_nedo_block_reduce(total, t, sizes, qd.f32, "sum")
        rms = func_nedo_group_rms(scratch.peak[i_g, i_b], total, scratch.free_count[i_g, i_b])
        if t == 0 and i_c == begin:
            scratch.scaled_squares[i_g, i_b] = total
            scratch.rms[i_g, i_b] = rms
            for i_s in qd.static(range(sizes.scales)):
                scratch.log_scale[i_g, i_b, i_s] = history.log_scale[i_g, i_s, i_b]
        scale = func_nedo_at_least(qd.exp(history.log_scale[i_g, 0, i_b]), qd.f32(TINY))
        first = graph.chunk_start[i_c]
        count = graph.chunk_count[i_c]
        for r in range(sizes.rows_per_thread):
            k = t + r * sizes.threads
            if k < count:
                i_p = graph.pool_nodes[first + k]
                frame = scratch.frames[i_p, i_b]
                current = scratch.gradient[i_p, i_b]
                last = history.last_gradient[i_p, i_b]
                local_gradient = func_nedo_to_local(
                    frame, qd.Vector([current[0] / rms, current[1] / rms, current[2] / rms], dt=qd.f32)
                )
                local_last = func_nedo_to_local(
                    frame, qd.Vector([last[0] / rms, last[1] / rms, last[2] / rms], dt=qd.f32)
                )
                local_update = func_nedo_to_local(frame, history.last_update[i_p, i_b])
                for c in qd.static(range(3)):
                    scratch.features[i_p, i_b, c] = func_nedo_soft_clip(local_gradient[c])
                    scratch.features[i_p, i_b, 3 + c] = func_nedo_soft_clip(local_last[c])
                    component_scale = scale
                    if qd.static(sizes.scales == 3):
                        component_scale = func_nedo_at_least(qd.exp(history.log_scale[i_g, c, i_b]), qd.f32(TINY))
                    scratch.features[i_p, i_b, 6 + c] = func_nedo_soft_clip(local_update[c] / component_scale)
                if qd.static(sizes.inputs == 22):
                    # PR 8 fits all three pairs in the current local frame and uses the current RMS and scale.
                    for j in qd.static(range(2)):
                        old = history.older[4 * i_p + 2 * j, i_b]
                        grad = func_nedo_to_local(frame, old / rms)
                        move = func_nedo_to_local(frame, history.older[4 * i_p + 2 * j + 1, i_b])
                        for c in qd.static(range(3)):
                            scratch.features[i_p, i_b, 9 + 6 * j + c] = func_nedo_soft_clip(grad[c])
                            scratch.features[i_p, i_b, 12 + 6 * j + c] = func_nedo_soft_clip(move[c] / scale)
                    scratch.features[i_p, i_b, 21] = func_nedo_soft_clip(qd.log(rms) * qd.f32(0.4342944819032518))


@qd.func
def func_nedo_evaluate_update(
    sizes: qd.template(),
    graph: NedoOptimizerGraph,
    scratch: NedoOptimizerScratch,
    particles_info: NedoParticlesInfo,
):
    """The proposed update from the network's direction and new log step scale (``PR/OK:356-383``), and the update
    the solver applies: the proposed one, or zero on a kinematic particle or a row that is not finite
    (``PR/K:517-532``). Flat.
    """
    for i in range(qd.static(sizes.particles * sizes.envs)):
        i_p = i // sizes.envs
        i_b = i % sizes.envs
        proposed = qd.Vector.zero(qd.f32, 3)
        update = qd.Vector.zero(qd.f32, 3)
        if func_nedo_is_free(particles_info, i_p):
            scale = qd.exp(scratch.new_log_scale[graph.group[i_p], i_b, 0])
            step = qd.Vector(
                [
                    scale * scratch.direction[i_p, i_b, 0],
                    scale * scratch.direction[i_p, i_b, 1],
                    scale * scratch.direction[i_p, i_b, 2],
                ],
                dt=qd.f32,
            )
            if qd.static(sizes.scales == 3):
                for c in qd.static(range(3)):
                    step[c] = qd.exp(scratch.new_log_scale[graph.group[i_p], i_b, c]) * scratch.direction[i_p, i_b, c]
            frame = scratch.frames[i_p, i_b]
            for r in qd.static(range(3)):
                proposed[r] = frame[r, 0] * step[0] + frame[r, 1] * step[1] + frame[r, 2] * step[2]
            if qd_isfinite(proposed):
                update = proposed
        scratch.proposed[i_p, i_b] = proposed
        scratch.update[i_p, i_b] = update


@qd.kernel
def kernel_nedo_evaluate_update(
    sizes: qd.template(), graph: NedoOptimizerGraph, scratch: NedoOptimizerScratch, particles_info: NedoParticlesInfo
):
    func_nedo_evaluate_update(sizes, graph, scratch, particles_info)


@qd.func
def func_nedo_commit(
    sizes: qd.template(),
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
    scratch: NedoOptimizerScratch,
    particles_info: NedoParticlesInfo,
    applied: qd.template(),
    clamp_log_scale: qd.template() = False,
    max_log_scale: qd.template() = None,
):
    """Store the gradient and the applied update of this iteration and take the new log step scale; a group with a
    value that is not finite gets the start history (``PR/OK:386-484``). Two top-level block loops (one CUDA graph in
    :func:`kernel_nedo_commit`).

    1. The stored update (the applied one, zero on a kinematic particle) and whether the chunk has a value that is not
       finite in its gradient, stored update or proposed update.
    2. The group's flag from its chunks and its new log step scale, then the history of each node: its gradient and
       stored update, or zero in a flagged group. The first chunk of a group writes the group's flag and log step
       scale (the initial one in a flagged group).
    """
    # 1. stored update, chunk flag
    qd.loop_config(block_dim=sizes.threads)
    for i in range(qd.static(sizes.chunks * sizes.envs * sizes.threads)):
        t = i % sizes.threads
        i_c = i // sizes.threads // sizes.envs
        i_b = i // sizes.threads % sizes.envs
        first = graph.chunk_start[i_c]
        count = graph.chunk_count[i_c]
        flag = 0
        for r in range(sizes.rows_per_thread):
            k = t + r * sizes.threads
            if k < count:
                i_p = graph.pool_nodes[first + k]
                stored = qd.Vector.zero(qd.f32, 3)
                if func_nedo_is_free(particles_info, i_p):
                    stored = applied[i_p, i_b]
                scratch.stored[i_p, i_b] = stored
                g = scratch.gradient[i_p, i_b]
                p = scratch.proposed[i_p, i_b]
                if not (qd_isfinite(g) and qd_isfinite(stored) and qd_isfinite(p)):
                    flag = 1
        flag = func_nedo_block_reduce(flag, t, sizes, qd.i32, "max")
        if t == 0:
            scratch.chunk_flag[i_c, i_b] = flag
    # 2. group flag, history
    qd.loop_config(block_dim=sizes.threads)
    for i in range(qd.static(sizes.chunks * sizes.envs * sizes.threads)):
        t = i % sizes.threads
        i_c = i // sizes.threads // sizes.envs
        i_b = i // sizes.threads % sizes.envs
        i_g = graph.chunk_group[i_c]
        begin = graph.group_chunk_ptr[i_g]
        end = graph.group_chunk_ptr[i_g + 1]
        flag = 0
        j = begin + t
        while j < end:
            flag = qd.max(flag, scratch.chunk_flag[j, i_b])
            j = j + sizes.threads
        flag = func_nedo_block_reduce(flag, t, sizes, qd.i32, "max")
        for i_s in qd.static(range(sizes.scales)):
            if not qd_isfinite(scratch.new_log_scale[i_g, i_b, i_s]):
                flag = 1
        first = graph.chunk_start[i_c]
        count = graph.chunk_count[i_c]
        for r in range(sizes.rows_per_thread):
            k = t + r * sizes.threads
            if k < count:
                i_p = graph.pool_nodes[first + k]
                if flag != 0:
                    func_clear_particle_history(sizes, history, i_p, i_b)
                else:
                    if qd.static(sizes.inputs == 22):
                        base = 4 * i_p
                        history.older[base + 2, i_b] = history.older[base, i_b]
                        history.older[base + 3, i_b] = history.older[base + 1, i_b]
                        history.older[base, i_b] = history.last_gradient[i_p, i_b]
                        history.older[base + 1, i_b] = history.last_update[i_p, i_b]
                    history.last_gradient[i_p, i_b] = scratch.gradient[i_p, i_b]
                    history.last_update[i_p, i_b] = scratch.stored[i_p, i_b]
        if t == 0 and i_c == begin:
            scratch.flag[i_g, i_b] = flag
            for i_s in qd.static(range(sizes.scales)):
                if flag != 0:
                    history.log_scale[i_g, i_s, i_b] = graph.initial_log_scale[None]
                else:
                    val = scratch.new_log_scale[i_g, i_b, i_s]
                    if qd.static(clamp_log_scale):
                        val = qd.min(val, max_log_scale)
                    history.log_scale[i_g, i_s, i_b] = val


@qd.kernel(graph=True)
def kernel_nedo_commit(
    sizes: qd.template(),
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
    scratch: NedoOptimizerScratch,
    particles_info: NedoParticlesInfo,
    applied: qd.Tensor,
):
    func_nedo_commit(sizes, graph, history, scratch, particles_info, applied)


@qd.kernel(graph=True)
def kernel_nedo_commit_clamped(
    sizes: qd.template(),
    graph: NedoOptimizerGraph,
    history: NedoOptimizerHistory,
    scratch: NedoOptimizerScratch,
    particles_info: NedoParticlesInfo,
    applied: qd.Tensor,
    max_log_scale: qd.f32,
):
    func_nedo_commit(sizes, graph, history, scratch, particles_info, applied, True, max_log_scale)


@qd.func
def func_nedo_initialize(
    sizes: qd.template(),
    initialization: qd.template(),
    dt: qd.template(),
    history: NedoOptimizerHistory,
    particles_info: NedoParticlesInfo,
    gravity: qd.template(),
    pos: qd.template(),
    vel: qd.template(),
    external_force: qd.template(),
    pos_prev: qd.template(),
    inertia: qd.template(),
    displacement: qd.template(),
):
    """The start of a step (``NW/pk:1414-1441``, ``PR/K:559-574``, ``1244-1263``): ``pos_prev = x``, the inertial target
    ``inertia = x + dt v'`` with ``v' = v + dt (g + f inv_mass)``, and the start displacement of ``initialization``
    (0: ``dt v'``, 1: ``dt v + dt^2 s g``, 2: ``dt v``). A kinematic particle keeps its position: target ``x``,
    displacement zero. Flat.
    """
    for i in range(qd.static(sizes.particles * sizes.envs)):
        i_p = i // sizes.envs
        i_b = i % sizes.envs
        x = pos[i_p, i_b]
        pos_prev[i_p, i_b] = x
        inv_mass = particles_info.inv_mass[i_p]
        if (particles_info.flags[i_p] & 1) == 0 or inv_mass == qd.f32(0.0):
            inertia[i_p, i_b] = x
            displacement[i_p, i_b] = qd.Vector.zero(qd.f32, 3)
        else:
            h = dt[None]
            g = qd.cast(gravity[i_b], qd.f32)
            v = vel[i_p, i_b]
            if qd.static(sizes.velocity_decay_bits != 0x3F800000):
                v = v * qd.bit_cast(qd.i32(sizes.velocity_decay_bits), qd.f32)
            vel_new = v + (g + external_force[i_p, i_b] * inv_mass) * h
            if qd.static(sizes.separate_gravity):
                # NeDO adds gravity to the force, avoiding roundoff from subtracting two
                # world-space coordinates to recover the small gravity displacement.
                inertia[i_p, i_b] = x + (v + external_force[i_p, i_b] * inv_mass * h) * h
            else:
                inertia[i_p, i_b] = x + vel_new * h
            if qd.static(initialization == 0):
                displacement[i_p, i_b] = vel_new * h
            if qd.static(initialization == 1):
                displacement[i_p, i_b] = v * h + g * (history.adaptive_scale[i_p, i_b] * h * h)
            if qd.static(initialization == 2):
                displacement[i_p, i_b] = v * h


@qd.func
def func_nedo_update_adaptive_scale(
    sizes: qd.template(),
    dt: qd.template(),
    history: NedoOptimizerHistory,
    particles_info: NedoParticlesInfo,
    gravity: qd.template(),
    pos_start: qd.template(),
    pos: qd.template(),
    vel_start: qd.template(),
):
    """The adaptive scale of each particle for the next step (``PR/K:1304-1328``): ``clamp(a.g / g.g, 0, 1)`` with
    the acceleration ``a`` of this step, 0 on a kinematic particle or without gravity. Runs before the velocity
    update, while ``vel_start`` still holds the step-start velocity. Flat.
    """
    for i in range(qd.static(sizes.particles * sizes.envs)):
        i_p = i // sizes.envs
        i_b = i % sizes.envs
        g = qd.cast(gravity[i_b], qd.f32)
        gg = g.dot(g)
        scale = qd.f32(0.0)
        if gg != qd.f32(0.0) and (particles_info.flags[i_p] & 1) != 0 and particles_info.inv_mass[i_p] != qd.f32(0.0):
            h = dt[None]
            vel_new = (pos[i_p, i_b] - pos_start[i_p, i_b]) / h
            acceleration = (vel_new - vel_start[i_p, i_b]) / h
            scale = qd.min(qd.max(acceleration.dot(g) / gg, qd.f32(0.0)), qd.f32(1.0))
        history.adaptive_scale[i_p, i_b] = scale


@qd.kernel
def kernel_nedo_optimizer_reset(
    sizes: qd.template(), envs_mask: qd.Tensor, graph: NedoOptimizerGraph, history: NedoOptimizerHistory
):
    """Give the masked environments their start history (``PR/learned:304-322``) and adaptive scale 0
    (``PR/K:1359-1374``). Flat; thread ``(i_p, i_b)`` also resets group ``i_p``.
    """
    for i in range(qd.static(sizes.particles * sizes.envs)):
        i_p = i // sizes.envs
        i_b = i % sizes.envs
        if envs_mask[i_b] != 0:
            func_clear_particle_history(sizes, history, i_p, i_b)
            history.adaptive_scale[i_p, i_b] = qd.f32(0.0)
            if i_p < sizes.groups:
                for i_s in qd.static(range(sizes.scales)):
                    history.log_scale[i_p, i_s, i_b] = graph.initial_log_scale[None]


# ----------------------------------------------------------------------------------------------------------------
# Python interface
# ----------------------------------------------------------------------------------------------------------------


class NedoOptimizer:
    """The NeDO deformable optimizer of one model over ``n_envs`` environments, without its network.

    Args:
        source: (E,) source node of each directed graph edge, CSR by target, self loops included.
        row_ptr: (N + 1,) start of each node's row in ``source``.
        rest_edge: (E, 3) rest vector ``rest[source[e]] - rest[target[e]]`` of each graph edge.
        rest_frame: (N, 3, 3) rest frame of each particle, columns u, v, N.
        group: (N,) normalisation group of each particle, ids 0 to G - 1.
        n_envs: Environments B of every array; Genesis' ``max(1, n_envs)``.
        initial_log_scale: Log step scale a group starts with, ``log(initial_scale)`` of the checkpoint.
        initialization: ``NedoOptions.initialization``.
        history_at_step_start: ``NedoOptions.history_at_step_start``.
        chunk_rows: Nodes per chunk of the group reductions; ``None`` takes whole groups on the CPU (the PR's CPU sums,
            bit for bit) and :data:`CHUNK_ROWS` on a GPU. A GPU block has ``min(CHUNK_ROWS, chunk_rows)`` threads,
            rounded up to a power of two.

    Use :meth:`from_model` for a built :class:`~eden.engine.solvers.nedo.model.NedoModel`. The arrays are in
    :attr:`data` (``graph``, ``history``, ``scratch``); register them with the solver (``register_struct``) so that a
    reset and a checkpoint hold the history.
    """

    def __init__(
        self,
        *,
        source: np.ndarray,
        row_ptr: np.ndarray,
        rest_edge: np.ndarray,
        rest_frame: np.ndarray,
        group: np.ndarray,
        n_envs: int,
        initial_log_scale: float,
        initialization: str = "inertia-adaptive",
        history_at_step_start: str = "clear",
        scales: int = 1,
        inputs: int = 9,
        velocity_decay: float = 1.0,
        separate_gravity: bool = False,
        chunk_rows: int | None = None,
    ):
        group = np.asarray(group, dtype=np.int64).ravel()
        if initialization not in INITIALIZATIONS:
            raise ValueError(
                f"NedoOptimizer: initialization={initialization!r}; the values are {sorted(INITIALIZATIONS)} "
                "(NedoOptions.initialization)."
            )
        if history_at_step_start not in HISTORY_AT_STEP_START:
            raise ValueError(
                f"NedoOptimizer: history_at_step_start={history_at_step_start!r}; the values are "
                f"{sorted(HISTORY_AT_STEP_START)} (NedoOptions.history_at_step_start)."
            )
        if n_envs < 1:
            raise ValueError(f"NedoOptimizer: n_envs={n_envs!r}; pass max(1, scene.n_envs).")
        if chunk_rows is None:
            chunk_rows = max(len(group), 1) if gs.backend == gs.cpu else CHUNK_ROWS
        if chunk_rows < 1:
            raise ValueError(f"NedoOptimizer: chunk_rows={chunk_rows!r}; it must be at least 1.")
        if not math.isfinite(initial_log_scale):
            raise ValueError(
                f"NedoOptimizer: initial_log_scale={initial_log_scale!r} is not finite; pass log(initial_scale) of "
                "the checkpoint (NedoCheckpoint.initial_log_scale[0])."
            )
        source = np.asarray(source, dtype=np.int64).ravel()
        row_ptr = np.asarray(row_ptr, dtype=np.int64).ravel()
        rest_edge = np.asarray(rest_edge, dtype=np.float32)
        rest_frame = np.asarray(rest_frame, dtype=np.float32)
        node_count, edge_count = len(group), len(source)
        if rest_edge.shape != (edge_count, 3) or rest_frame.shape != (node_count, 3, 3):
            raise ValueError(
                f"NedoOptimizer: rest_edge has shape {rest_edge.shape} and rest_frame {rest_frame.shape}; expected "
                f"({edge_count}, 3) for the {edge_count} graph edges and ({node_count}, 3, 3) for the {node_count} "
                "particles."
            )
        # NetworkTopology checks the CSR against the groups and cuts the groups into chunks
        topology = NetworkTopology(source, row_ptr, group)
        chunk_start, chunk_count, group_chunk_ptr = topology.chunks(chunk_rows)
        chunk_group = np.repeat(np.arange(topology.group_count), np.diff(group_chunk_ptr))

        self.topology = topology
        self.n_envs = int(n_envs)
        self.initialization = initialization
        self.history_at_step_start = history_at_step_start
        self.initial_log_scale = float(np.float32(initial_log_scale))
        if gs.backend == gs.cpu:
            threads = 1
        else:
            threads = 1 << (min(chunk_rows, CHUNK_ROWS) - 1).bit_length()
        largest_chunk = int(chunk_count.max()) if len(chunk_count) else 0
        if scales not in (1, 3):
            raise ValueError(f"Expected one local or three world scales, got {scales}.")
        if inputs not in (9, 22) or (inputs == 22 and scales != 1):
            raise ValueError(f"Unsupported deformable inputs={inputs}, scales={scales}.")
        self.sizes = NedoOptimizerSizes(
            inputs=inputs,
            scales=scales,
            separate_gravity=separate_gravity,
            velocity_decay_bits=int(np.float32(velocity_decay).view(np.int32)),
            particles=node_count,
            envs=self.n_envs,
            groups=topology.group_count,
            chunks=len(chunk_start),
            threads=threads,
            rows_per_thread=-(-largest_chunk // threads),
            exact_fma=gs.backend == gs.cpu,
        )
        sizes = {
            "scales": scales,
            "features": inputs,
            "older_rows": 4 * node_count if inputs == 22 else 1,
            "particles": node_count,
            "envs": self.n_envs,
            "groups": topology.group_count,
            "group_chunks": len(chunk_start),
            "graph_edges": edge_count,
        }

        def sizes_of(*names: str) -> dict[str, int]:
            return {name: sizes[name] for name in names}

        graph = NedoOptimizerGraph(
            sizes=sizes_of("particles", "groups", "group_chunks", "graph_edges"),
            values={"initial_log_scale": self.initial_log_scale},
        )
        history = NedoOptimizerHistory(
            sizes=sizes_of("scales", "particles", "envs", "groups", "older_rows"), layout=_HISTORY_LAYOUT
        )
        scratch = NedoOptimizerScratch(
            sizes=sizes_of("scales", "particles", "envs", "groups", "group_chunks", "features"), layout=_SCRATCH_LAYOUT
        )
        if node_count:
            graph.source.from_numpy(source.astype(np.int32))
            graph.row_ptr.from_numpy(row_ptr.astype(np.int32))
            graph.rest_edge.from_numpy(np.ascontiguousarray(rest_edge))
            graph.rest_frame.from_numpy(np.ascontiguousarray(rest_frame))
            graph.group.from_numpy(group.astype(np.int32))
            graph.pool_nodes.from_numpy(topology.pool_nodes.astype(np.int32))
            graph.chunk_start.from_numpy(chunk_start.astype(np.int32))
            graph.chunk_count.from_numpy(chunk_count.astype(np.int32))
            graph.chunk_group.from_numpy(chunk_group.astype(np.int32))
            graph.group_chunk_ptr.from_numpy(group_chunk_ptr.astype(np.int32))
        self.data = NedoOptimizerData(graph=graph, history=history, scratch=scratch)
        self._all_envs = _array(qd.i32, (self.n_envs,), np.ones(self.n_envs, dtype=np.int32))
        self.reset()

    @classmethod
    def from_model(cls, model, n_envs: int, initial_log_scale: float, **kwargs) -> "NedoOptimizer":
        """The optimizer of a :class:`~eden.engine.solvers.nedo.model.NedoModel`: its graph, rest frames and groups."""
        return cls(
            source=model.graph_source,
            row_ptr=model.graph_row_ptr,
            rest_edge=model.rest_edge,
            rest_frame=model.rest_frame,
            group=model.particle_group,
            n_envs=n_envs,
            initial_log_scale=initial_log_scale,
            **kwargs,
        )

    @property
    def graph(self) -> NedoOptimizerGraph:
        return self.data.graph

    @property
    def history(self) -> NedoOptimizerHistory:
        return self.data.history

    @property
    def scratch(self) -> NedoOptimizerScratch:
        return self.data.scratch

    # ------------------------------------------------------------------------------------------------------------
    # One step
    # ------------------------------------------------------------------------------------------------------------

    def notify_flags_changed(self) -> None:
        """Give every environment a fresh history after the particle flags or masses changed (a pin or an unpin),
        as the PR's ``notify_model_changed`` does by binding its optimizer again (``PR/solver_nedo:368-377``): zero
        last gradient and update, the initial log step scale. The adaptive scale stays, as the PR's solver keeps it.

        The free mask and the free count of each group need no refresh: every iteration reads them from the live
        ``NedoParticlesInfo`` flags and masses on the device. One launch, no host read.
        """
        kernel_nedo_history_at_step_start(self.sizes, True, True, self.graph, self.history)

    def run_network(self, network) -> None:
        """Run ``network`` (a :class:`~eden.engine.solvers.nedo.network.NedoNetwork`) on the features and the log
        step scale; it writes ``direction`` and ``new_log_scale``.
        """
        scratch = self.scratch
        network.forward(scratch.features, scratch.log_scale, scratch.direction, scratch.new_log_scale)

    def evaluate_update(self, particles_info: NedoParticlesInfo) -> qd.Tensor:
        """The proposed update and the update the solver applies, from the network's outputs; returns the latter,
        ``scratch.update`` (N, B).
        """
        kernel_nedo_evaluate_update(self.sizes, self.graph, self.scratch, particles_info)
        return self.scratch.update

    def commit(self, particles_info: NedoParticlesInfo, applied: qd.Tensor, max_log_scale: float | None = None) -> None:
        """Store the history from ``applied`` (N, B), the position change of the iteration after truncation. When
        ``max_log_scale`` is given (e.g. ``log(max_displacement)`` under self-contact DAT), clamps the committed
        ``log_scale`` to at most that bound to prevent runaway scale feedback (matching ``zhojyu/nedo``). One call,
        two loops.
        """
        if max_log_scale is None:
            kernel_nedo_commit(self.sizes, self.graph, self.history, self.scratch, particles_info, applied)
        else:
            kernel_nedo_commit_clamped(
                self.sizes, self.graph, self.history, self.scratch, particles_info, applied,
                float(np.float32(max_log_scale)),
            )  # fmt: skip

    def reset(self, envs_mask: qd.Tensor | None = None) -> None:
        """Give the environments of ``envs_mask`` ((B,) bool or int, None for all) their start history and adaptive
        scale.
        """
        if envs_mask is None:
            envs_mask = self._all_envs
        kernel_nedo_optimizer_reset(self.sizes, envs_mask, self.graph, self.history)


def _array(dtype, shape, values: np.ndarray | None = None) -> qd.Tensor:
    """A quadrants array of Genesis' backend (ndarray, or field in performance mode), filled from ``values``."""
    array = qd.tensor(dtype, shape, backend=qd.Backend.NDARRAY if gs.use_ndarray else qd.Backend.FIELD)
    if values is not None:
        array.from_numpy(np.ascontiguousarray(values))
    return array
