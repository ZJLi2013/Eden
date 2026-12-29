"""The NeDO network in float32 quadrants: the reference implementation of ``NeDONetwork.forward`` for both optimizers.

It computes what ``NeDONetwork.forward`` of newton-neural PR 8 computes (``_src/nedo/network.py:174-195``), in float32
with no float atomic, for one graph and ``B`` environments in one launch. The two checkpoints differ in sizes and in
the scale response only:

- NeDO deformable: one node per particle, input 9, width 96, vector 3, scale 1, ``"original"``.
- NeDO rigid: one node per body, input ``6 + 12 history_window`` (42), width 192, vector 6 (translation, rotation),
  scale 2 (a length and an angle per group), ``"log_reciprocal"`` in PR 8's file.

Both have depth 1. The steps:

1. Encoder: ``h = L2(SiLU(L1(x)))``.
2. Block: ``m_i = (1 / deg_i) sum_{e in row i} LN1(h)[source e]`` (self loop included, CSR by target);
   ``h = h + P(m)``; ``h = h + M2(GELU(M1(LN2(h))))``. LayerNorm eps 1e-5, GELU with the exact erf.
3. ``z = LN_out(h)``; direction ``tanh(D2(SiLU(D1(z))))``.
4. Scale head: ``pooled_g = (sum_{i in g} z_i) / size_g`` over every node of group ``g``, kinematic nodes included;
   ``c = S2(SiLU(S1(pooled_g)))``, one value per step scale; ``new_log_scale = log_scale + change(c)``, where the
   change is ``2 tanh(c / 2) - 1`` for ``"original"`` and ``sign(c) log(1 + log(1 + |c|))`` for ``"log_reciprocal"``.

Layout (one graph, ``B`` environments, the environment after the node as in the solver's arrays):

- node arrays ``(N, B, C)``: ``features`` (C = input size), ``direction`` (C = vector size), and the hidden buffers;
- group arrays ``(G, B, S)``: ``log_scale`` and ``new_log_scale``, group ``g`` of environment ``b`` being the copy of
  object ``g`` in that environment;
- the graph and the groups are shared by every environment (:class:`NetworkTopology`).

Determinism: every value is written by one thread and every sum runs in a fixed order. The neighbour mean loops over a
CSR row in order. The group pool sums each chunk of ``pool_rows`` nodes of a group in node order, then the chunks of the
group in order; a chunk never spans two groups. Nothing an environment computes reads another environment, so
environment ``b`` alone gives the bits it gives in a batch. The PR's sums (``index_add_``) are scatter-adds, atomic on
CUDA, so the port matches it to rounding, not bit for bit.

Each kernel loop is bounded by a :class:`NetworkSizes` attribute, a compile-time constant, so no loop needs a serial
task to evaluate its bound (memory note ``quadrants-loop-bound-locals``). The response is the static flag
``NetworkSizes.log_reciprocal``, so the deformable network compiles the kernel it compiled before the rigid one existed.

Use::

    checkpoint = load_nedo_checkpoint(path)
    topology = NetworkTopology(source, row_ptr, group)        # host arrays of the model's graph CSR and groups
    network = NedoNetwork(checkpoint, topology, n_envs)
    network.forward(features, log_scale, direction, new_log_scale)   # quadrants arrays in the layout above

Interface for the rigid optimizer (task S3.6). The rigid network is the same two classes with the rigid checkpoint:

    checkpoint = load_nedo_checkpoint(fetch_nedo_weights(RIGID_WEIGHTS), model="NeDORigid")
    topology = NetworkTopology.from_pairs(pairs, body_count, group)
    network = NedoNetwork(checkpoint, topology, n_envs)                       # or NedoTritonNetwork on CUDA
    network.forward(features, log_scale, direction, new_log_scale)

- ``pairs`` (M, 2): the (parent, child) bodies of every joint that is enabled, is not free and has both a parent and a
  child body (``_src/nedo/rigid.py:110-116``); a body's index is its node. ``group`` (N,): the step-scale group of each
  body within one environment, ids 0 to G - 1 (``scale_by="world"``, the PR's default: one group, all zeros;
  ``"articulation"``: the body's object). Kinematic bodies are nodes and count in their group's pool, as in the PR.
- ``features`` (N, B, 42): per body, in its body frame, ``[g, g_1, u_1, g_2, u_2, g_3, u_3]``, each a 6-vector
  (translation, rotation): ``g`` the gradient, ``g_k`` and ``u_k`` the gradient and the network's direction of the
  iteration k back. Every gradient is divided by its part's RMS over the free bodies of its object, the directions
  by nothing; every value is soft-clipped, and a kinematic body has zeros (``evaluate_rigid_features``,
  ``_src/nedo/optimizer_kernels.py:204-239``). The network reads the 42 numbers as given.
- ``log_scale`` and ``new_log_scale`` (G, B, 2): the log of the translation [m] and rotation [rad] step scales.
- ``direction`` (N, B, 6) in (-1, 1), translation then rotation, body frame.
- The arrays are float32 quadrants arrays of Genesis' backend; ``NedoTritonNetwork.forward`` takes torch CUDA views
  of the same layout (its module docstring).
"""

import dataclasses

import genesis as gs
import numpy as np
import quadrants as qd
from genesis.utils.data import Config

from eden.engine.solvers.nedo.checkpoint import NedoCheckpoint
from eden.engine.solvers.nedo.network.common import LAYER_NORM_EPS, SCALE_RESPONSES, NetworkTopology, transposed_weights

#: Nodes per chunk of the group pool in the quadrants network.
POOL_ROWS = 256

# ----------------------------------------------------------------------------------------------------------------
# Quadrants structs
# ----------------------------------------------------------------------------------------------------------------


class NetworkSizes(Config):
    """Compile-time sizes of a network launch; every kernel loop is bounded by one of them."""

    nodes: int
    envs: int
    groups: int
    chunks: int
    inputs: int
    width: int
    hidden: int
    vectors: int
    scales: int
    #: The scale response: ``"log_reciprocal"`` (True) or ``"original"`` (False).
    log_reciprocal: bool = False
    rows: int = 1
    columns: int = 1
    unroll: int = 1
    norm_unroll: int = 1
    norm_rows: int = 0


@dataclasses.dataclass(frozen=True)
class NetworkWeights:
    """Parameters of the network; Linear weights transposed to (in, out) so that neighbouring output channels read
    neighbouring words.
    """

    enc1_wt: qd.Tensor
    enc1_b: qd.Tensor
    enc2_wt: qd.Tensor
    enc2_b: qd.Tensor
    norm1_g: qd.Tensor
    norm1_b: qd.Tensor
    proj_wt: qd.Tensor
    proj_b: qd.Tensor
    norm2_g: qd.Tensor
    norm2_b: qd.Tensor
    mlp1_wt: qd.Tensor
    mlp1_b: qd.Tensor
    mlp2_wt: qd.Tensor
    mlp2_b: qd.Tensor
    out_g: qd.Tensor
    out_b: qd.Tensor
    dir1_wt: qd.Tensor
    dir1_b: qd.Tensor
    dir2_wt: qd.Tensor
    dir2_b: qd.Tensor
    sc1_wt: qd.Tensor
    sc1_b: qd.Tensor
    sc2_wt: qd.Tensor
    sc2_b: qd.Tensor


@dataclasses.dataclass(frozen=True)
class NetworkGraph:
    """:class:`NetworkTopology` on the device, with the pool chunks of :data:`POOL_ROWS` nodes."""

    source: qd.Tensor
    row_ptr: qd.Tensor
    inv_degree: qd.Tensor
    pool_nodes: qd.Tensor
    chunk_start: qd.Tensor
    chunk_count: qd.Tensor
    group_chunk_ptr: qd.Tensor
    inv_group_size: qd.Tensor


@dataclasses.dataclass(frozen=True)
class NetworkBuffers:
    """Scratch of one call: ``hidden`` the residual stream or direction head, ``normed`` a LayerNorm or encoder output,
    ``wide`` the MLP's 4-width layer (its first ``width`` channels also hold the neighbour mean), ``partial`` the
    pool's chunk sums, ``pooled`` and ``scale_hidden`` the scale head's input and hidden layer.
    """

    hidden: qd.Tensor
    normed: qd.Tensor
    wide: qd.Tensor
    partial: qd.Tensor
    pooled: qd.Tensor
    scale_hidden: qd.Tensor


def _array(dtype, shape, values: np.ndarray | None = None) -> qd.Tensor:
    """A quadrants array of Genesis' backend (ndarray, or field in performance mode), filled from ``values``."""
    array = qd.tensor(dtype, shape, backend=qd.Backend.NDARRAY if gs.use_ndarray else qd.Backend.FIELD)
    if values is not None:
        array.from_numpy(np.ascontiguousarray(values))
    return array


# ----------------------------------------------------------------------------------------------------------------
# Kernel
# ----------------------------------------------------------------------------------------------------------------


@qd.func
def _silu(x):
    return x / (qd.f32(1.0) + qd.exp(-x))


@qd.func
def _erf(a):
    """Erf in float32 to within 1 ulp (N. Juffa's two-piece minimax approximation); quadrants has no erf."""
    t = qd.abs(a)
    s = a * a
    r = qd.f32(0.0)
    if t > qd.f32(0.927734375):
        p = qd.f32(-1.72853470e-5) * t + qd.f32(3.83197126e-4)
        u = qd.f32(-3.88396438e-3) * t + qd.f32(2.42546219e-2)
        p = p * s + u
        p = p * t - qd.f32(1.06777877e-1)
        p = p * t - qd.f32(6.34846687e-1)
        p = p * t - qd.f32(1.28717512e-1)
        p = p * t - t
        r = qd.f32(1.0) - qd.exp(p)
        if a < qd.f32(0.0):
            r = -r
    else:
        p = qd.f32(-5.96761703e-4)
        p = p * s + qd.f32(4.99119423e-3)
        p = p * s - qd.f32(2.67681349e-2)
        p = p * s + qd.f32(1.12819925e-1)
        p = p * s - qd.f32(3.76125336e-1)
        p = p * s + qd.f32(1.28379166e-1)
        r = p * a + a
    return r


@qd.func
def _log1p(x):
    """``log(1 + x)`` for ``x >= 0`` to a few ulp in float32 (the correction of Goldberg's "What every computer
    scientist should know about floating-point arithmetic", theorem 4); quadrants has no log1p.
    """
    one = qd.f32(1.0)
    u = one + x
    r = qd.log(u)
    if x < one and u != one:
        r = r * x / (u - one)
    elif u == one:
        r = x
    return r


@qd.func
def _gelu(x):
    return qd.f32(0.5) * x * (qd.f32(1.0) + _erf(x * qd.f32(0.7071067811865476)))


@qd.func
def _layer_norm(sizes: qd.template(), x: qd.template(), y: qd.template(), gain: qd.template(), bias: qd.template()):
    """``y = LayerNorm(x)`` over the channels of every (node, environment); two passes, mean then variance."""
    width_f = qd.f32(float(sizes.width))
    eps = qd.f32(LAYER_NORM_EPS)
    if qd.static(sizes.norm_rows > 0):
        # Cooperatively load a tile in channel order. A padded row lets
        # consecutive threads read the same channel without bank conflicts.
        # Each thread still sums its own node in the original FP32 order.
        rows = qd.static(sizes.norm_rows)
        qd.loop_config(block_dim=rows)
        for idx in range(((sizes.nodes + rows - 1) // rows) * sizes.envs * rows):
            tid = idx % rows
            b = idx // rows % sizes.envs
            first = idx // rows // sizes.envs * rows
            tile = qd.simt.block.SharedArray((rows, sizes.width + 1), qd.f32)
            for k in range(sizes.width):
                slot = k * rows + tid
                row, channel = slot // sizes.width, slot % sizes.width
                tile[row, channel] = x[qd.min(first + row, sizes.nodes - 1), b, channel]
            qd.simt.block.sync()
            mean = qd.f32(0.0)
            for block in range(sizes.width // sizes.norm_unroll):
                for j in qd.static(range(sizes.norm_unroll)):
                    c = block * sizes.norm_unroll + j
                    mean = mean + tile[tid, c]
            mean = mean / width_f
            var = qd.f32(0.0)
            for block in range(sizes.width // sizes.norm_unroll):
                for j in qd.static(range(sizes.norm_unroll)):
                    c = block * sizes.norm_unroll + j
                    d = tile[tid, c] - mean
                    var = var + d * d
            rstd = qd.f32(1.0) / qd.sqrt(var / width_f + eps)
            for block in range(sizes.width // sizes.norm_unroll):
                for j in qd.static(range(sizes.norm_unroll)):
                    c = block * sizes.norm_unroll + j
                    tile[tid, c] = (tile[tid, c] - mean) * rstd * gain[c] + bias[c]
            qd.simt.block.sync()
            for k in range(sizes.width):
                slot = k * rows + tid
                row, channel = slot // sizes.width, slot % sizes.width
                if first + row < sizes.nodes:
                    y[first + row, b, channel] = tile[row, channel]
    else:
        for i, b in qd.ndrange(sizes.nodes, sizes.envs):
            mean = qd.f32(0.0)
            for block in range(sizes.width // sizes.norm_unroll):
                for j in qd.static(range(sizes.norm_unroll)):
                    c = block * sizes.norm_unroll + j
                    mean = mean + x[i, b, c]
            mean = mean / width_f
            var = qd.f32(0.0)
            for block in range(sizes.width // sizes.norm_unroll):
                for j in qd.static(range(sizes.norm_unroll)):
                    c = block * sizes.norm_unroll + j
                    d = x[i, b, c] - mean
                    var = var + d * d
            rstd = qd.f32(1.0) / qd.sqrt(var / width_f + eps)
            for block in range(sizes.width // sizes.norm_unroll):
                for j in qd.static(range(sizes.norm_unroll)):
                    c = block * sizes.norm_unroll + j
                    y[i, b, c] = (x[i, b, c] - mean) * rstd * gain[c] + bias[c]


@qd.func
def _linear(
    sizes: qd.template(),
    inputs: qd.template(),
    outputs: qd.template(),
    x: qd.template(),
    wt: qd.template(),
    bias: qd.template(),
    y: qd.template(),
    activation: qd.template(),
):
    # Share weights across nodes and inputs across columns without reordering
    # any dot product. Duplicate the last input for inactive rows of a tail tile.
    groups = (sizes.nodes + sizes.rows - 1) // sizes.rows
    for group, b, tile in qd.ndrange(groups, sizes.envs, outputs // sizes.columns):
        acc = qd.Matrix.zero(qd.f32, sizes.rows, sizes.columns)
        for j in qd.static(range(sizes.columns)):
            for r in qd.static(range(sizes.rows)):
                acc[r, j] = bias[tile + j * (outputs // sizes.columns)]
        for block in range(inputs // sizes.unroll):
            for offset in qd.static(range(sizes.unroll)):
                k = block * sizes.unroll + offset
                weights = qd.Vector.zero(qd.f32, sizes.columns)
                for j in qd.static(range(sizes.columns)):
                    weights[j] = wt[k, tile + j * (outputs // sizes.columns)]
                for r in qd.static(range(sizes.rows)):
                    i = qd.min(group * sizes.rows + r, sizes.nodes - 1)
                    v = x[i, b, k]
                    for j in qd.static(range(sizes.columns)):
                        acc[r, j] = acc[r, j] + v * weights[j]
        for r in qd.static(range(sizes.rows)):
            i = group * sizes.rows + r
            if i < sizes.nodes:
                for j in qd.static(range(sizes.columns)):
                    o = tile + j * (outputs // sizes.columns)
                    value = acc[r, j]
                    if qd.static(activation == "silu"):
                        value = _silu(value)
                    elif qd.static(activation == "gelu"):
                        value = _gelu(value)
                    elif qd.static(activation == "residual"):
                        value = y[i, b, o] + value
                    y[i, b, o] = value


def _forward_impl(
    sizes: qd.template(),
    weights: NetworkWeights,
    graph: NetworkGraph,
    buffers: NetworkBuffers,
    features: qd.Tensor,
    log_scale: qd.Tensor,
    direction: qd.Tensor,
    new_log_scale: qd.Tensor,
):
    """One network call; see the module docstring. Writes ``direction`` (N, B, V) and ``new_log_scale`` (G, B, S)."""
    # encoder: normed = SiLU(L1 x), hidden = L2 normed
    for i, b, o in qd.ndrange(sizes.nodes, sizes.envs, sizes.width):
        acc = weights.enc1_b[o]
        for k in range(sizes.inputs):
            acc = acc + features[i, b, k] * weights.enc1_wt[k, o]
        buffers.normed[i, b, o] = _silu(acc)
    _linear(
        sizes, sizes.width, sizes.width, buffers.normed, weights.enc2_wt, weights.enc2_b, buffers.hidden, "identity"
    )

    # block: neighbour mean of LN1(hidden) into wide[..., :width], then hidden += P(mean)
    _layer_norm(sizes, buffers.hidden, buffers.normed, weights.norm1_g, weights.norm1_b)
    for i, b, c in qd.ndrange(sizes.nodes, sizes.envs, sizes.width):
        acc = qd.f32(0.0)
        for e in range(graph.row_ptr[i], graph.row_ptr[i + 1]):
            acc = acc + buffers.normed[graph.source[e], b, c]
        buffers.wide[i, b, c] = acc * graph.inv_degree[i]
    _linear(sizes, sizes.width, sizes.width, buffers.wide, weights.proj_wt, weights.proj_b, buffers.hidden, "residual")

    # block: hidden += M2(GELU(M1(LN2(hidden))))
    _layer_norm(sizes, buffers.hidden, buffers.normed, weights.norm2_g, weights.norm2_b)
    _linear(sizes, sizes.width, sizes.hidden, buffers.normed, weights.mlp1_wt, weights.mlp1_b, buffers.wide, "gelu")
    _linear(sizes, sizes.hidden, sizes.width, buffers.wide, weights.mlp2_wt, weights.mlp2_b, buffers.hidden, "residual")

    # Keep z in normed for pooling and reuse hidden for the direction head.
    _layer_norm(sizes, buffers.hidden, buffers.normed, weights.out_g, weights.out_b)
    _linear(sizes, sizes.width, sizes.width, buffers.normed, weights.dir1_wt, weights.dir1_b, buffers.hidden, "silu")
    for i, b, o in qd.ndrange(sizes.nodes, sizes.envs, sizes.vectors):
        acc = weights.dir2_b[o]
        for k in range(sizes.width):
            acc = acc + buffers.hidden[i, b, k] * weights.dir2_wt[k, o]
        direction[i, b, o] = qd.tanh(acc)

    # scale head: mean of z per group, chunk by chunk in a fixed order
    for ch, b, c in qd.ndrange(sizes.chunks, sizes.envs, sizes.width):
        acc = qd.f32(0.0)
        first = graph.chunk_start[ch]
        for j in range(first, first + graph.chunk_count[ch]):
            acc = acc + buffers.normed[graph.pool_nodes[j], b, c]
        buffers.partial[ch, b, c] = acc
    for g, b, c in qd.ndrange(sizes.groups, sizes.envs, sizes.width):
        acc = qd.f32(0.0)
        for ch in range(graph.group_chunk_ptr[g], graph.group_chunk_ptr[g + 1]):
            acc = acc + buffers.partial[ch, b, c]
        buffers.pooled[g, b, c] = acc * graph.inv_group_size[g]
    for g, b, o in qd.ndrange(sizes.groups, sizes.envs, sizes.width):
        acc = weights.sc1_b[o]
        for k in range(sizes.width):
            acc = acc + buffers.pooled[g, b, k] * weights.sc1_wt[k, o]
        buffers.scale_hidden[g, b, o] = _silu(acc)
    for g, b, s in qd.ndrange(sizes.groups, sizes.envs, sizes.scales):
        acc = weights.sc2_b[s]
        for k in range(sizes.width):
            acc = acc + buffers.scale_hidden[g, b, k] * weights.sc2_wt[k, s]
        if qd.static(sizes.log_reciprocal):
            magnitude = _log1p(_log1p(qd.abs(acc)))
            change = -magnitude
            if acc >= qd.f32(0.0):
                change = magnitude
            new_log_scale[g, b, s] = log_scale[g, b, s] + change
        else:
            value = log_scale[g, b, s] + qd.f32(2.0) * qd.tanh(qd.f32(0.5) * acc) - qd.f32(1.0)
            if qd.static(sizes.scales == 3):
                value = qd.max(value, qd.f32(-20.0))
            new_log_scale[g, b, s] = value


# ----------------------------------------------------------------------------------------------------------------
# Python interface
# ----------------------------------------------------------------------------------------------------------------


func_forward = qd.func(_forward_impl)
_kernel_forward = qd.kernel(graph=True)(_forward_impl)
_eager_forward = qd.kernel(graph=False)(_forward_impl)


class NedoNetwork:
    """The float32 quadrants network of one checkpoint over one graph and ``n_envs`` environments.

    Args:
        checkpoint: A checked checkpoint of either optimizer
            (:func:`eden.engine.solvers.nedo.checkpoint.load_nedo_checkpoint`).
        topology: The graph and the groups of the model.
        n_envs: Environments B of every array; Genesis' ``max(1, n_envs)``.
        pool_rows: Nodes per chunk of the group pool.
    """

    def __init__(self, checkpoint: NedoCheckpoint, topology: NetworkTopology, n_envs: int, pool_rows: int = POOL_ROWS):
        settings = checkpoint.settings
        if settings["depth"] != 1 or settings["scale_response"] not in SCALE_RESPONSES:
            raise ValueError(
                f"NedoNetwork: depth={settings['depth']!r}, scale_response={settings['scale_response']!r}; the "
                f"quadrants network implements depth 1 with the responses {SCALE_RESPONSES}.\n"
                "Fix: load the checkpoint with load_nedo_checkpoint(path, model=...), which refuses other settings."
            )
        if n_envs < 1:
            raise ValueError(f"NedoNetwork: n_envs={n_envs!r}; pass max(1, scene.n_envs).")
        self.checkpoint = checkpoint
        self.topology = topology
        self.n_envs = int(n_envs)
        width = settings["width"]
        chunk_start, chunk_count, group_chunk_ptr = topology.chunks(pool_rows)
        tiled = gs.backend == gs.cuda and width == 96
        # Larger tiles reuse inputs and weights but need enough nodes to fill the GPU.
        rows = 4 if tiled and topology.node_count >= 4096 else 1
        wide = tiled and topology.node_count >= 16384
        self.sizes = NetworkSizes(
            nodes=topology.node_count,
            envs=self.n_envs,
            groups=topology.group_count,
            chunks=len(chunk_start),
            inputs=settings["input_size"],
            width=width,
            hidden=4 * width,
            rows=8 if wide else rows,
            columns=6 if wide else (3 if tiled else 1),
            unroll=2 if wide else (4 if tiled else 1),
            norm_unroll=8 if rows > 1 else 1,
            norm_rows=32 if rows > 1 else 0,
            vectors=settings["vector_size"],
            scales=settings["scale_size"],
            log_reciprocal=settings["scale_response"] == "log_reciprocal",
        )
        host = transposed_weights(checkpoint)
        self.weights = NetworkWeights(
            **{name: _array(qd.f32, value.shape, value) for name, value in host.items()},
        )
        self.graph = NetworkGraph(
            source=_array(qd.i32, (max(topology.edge_count, 1),), _padded(topology.source)),
            row_ptr=_array(qd.i32, (topology.node_count + 1,), topology.row_ptr),
            inv_degree=_array(qd.f32, (max(topology.node_count, 1),), _padded(topology.inv_degree)),
            pool_nodes=_array(qd.i32, (max(topology.node_count, 1),), _padded(topology.pool_nodes)),
            chunk_start=_array(qd.i32, (max(len(chunk_start), 1),), _padded(chunk_start)),
            chunk_count=_array(qd.i32, (max(len(chunk_count), 1),), _padded(chunk_count)),
            group_chunk_ptr=_array(qd.i32, (len(group_chunk_ptr),), group_chunk_ptr),
            inv_group_size=_array(qd.f32, (max(topology.group_count, 1),), _padded(topology.inv_group_size)),
        )
        nodes, groups, envs = max(topology.node_count, 1), max(topology.group_count, 1), self.n_envs
        self.buffers = NetworkBuffers(
            hidden=_array(qd.f32, (nodes, envs, width)),
            normed=_array(qd.f32, (nodes, envs, width)),
            wide=_array(qd.f32, (nodes, envs, 4 * width)),
            partial=_array(qd.f32, (max(len(chunk_start), 1), envs, width)),
            pooled=_array(qd.f32, (groups, envs, width)),
            scale_hidden=_array(qd.f32, (groups, envs, width)),
        )

    use_graph = True

    def forward(self, features: qd.Tensor, log_scale: qd.Tensor, direction: qd.Tensor, new_log_scale: qd.Tensor):
        """Write ``direction`` (N, B, V) in (-1, 1) and ``new_log_scale`` (G, B, S) from ``features`` (N, B, IN) and
        ``log_scale`` (G, B, S); float32 quadrants arrays.
        """
        launch = _kernel_forward if self.use_graph else _eager_forward
        launch(self.sizes, self.weights, self.graph, self.buffers, features, log_scale, direction, new_log_scale)


def _padded(values: np.ndarray) -> np.ndarray:
    """``values``, or one zero when it is empty: a quadrants array has at least one element."""
    return values if len(values) else np.zeros(1, dtype=values.dtype)
