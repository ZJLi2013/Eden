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

#: LayerNorm epsilon of the network (PyTorch's default).
LAYER_NORM_EPS = 1.0e-5
#: Nodes per chunk of the group pool in the quadrants network.
POOL_ROWS = 256
#: The scale responses of ``NeDONetwork`` (``_src/nedo/network.py:26``).
SCALE_RESPONSES = ("original", "log_reciprocal")


# ----------------------------------------------------------------------------------------------------------------
# Host side: the graph, the groups and the weights
# ----------------------------------------------------------------------------------------------------------------


class NetworkTopology:
    """The graph and the groups of the network on the host, shared by every environment.

    Built from the CSR (the particle model's) or from undirected node pairs with :meth:`from_pairs` (the bodies').

    Args:
        source: (E,) source node of each directed edge, sorted by target (CSR by target), both directions of every
            mesh edge and a self loop per node (``Graph`` of the PR, ``_src/nedo/network.py:38-61``).
        row_ptr: (N + 1,) start of each node's row in ``source``.
        group: (N,) group of each node, ids 0 to G - 1.

    The derived arrays are float32 as in the PR: ``inv_degree = 1 / max(degree, 1)`` and
    ``inv_group_size = 1 / max(size, 1)``. ``pool_nodes`` lists the nodes group by group, in node order within a group
    (a stable sort by group); :meth:`chunks` cuts it into chunks that never span two groups.
    """

    def __init__(self, source: np.ndarray, row_ptr: np.ndarray, group: np.ndarray):
        source = np.asarray(source, dtype=np.int64).ravel()
        row_ptr = np.asarray(row_ptr, dtype=np.int64).ravel()
        group = np.asarray(group, dtype=np.int64).ravel()
        node_count = len(group)
        if len(row_ptr) != node_count + 1 or row_ptr[0] != 0 or row_ptr[-1] != len(source):
            raise ValueError(
                f"NetworkTopology: row_ptr has {len(row_ptr)} entries from {row_ptr[:1].tolist()} to "
                f"{row_ptr[-1:].tolist()}; a CSR of {node_count} nodes and {len(source)} edges needs {node_count + 1} "
                f"entries from 0 to {len(source)}.\n"
                "Fix: pass the graph CSR of the model (row_ptr of the PR's Graph) with the group of every node."
            )
        if np.any(np.diff(row_ptr) < 0) or (len(source) and (source.min() < 0 or source.max() >= node_count)):
            raise ValueError(
                f"NetworkTopology: row_ptr decreases or a source node lies outside 0..{node_count - 1}.\n"
                "Fix: pass the graph CSR of the model (source and row_ptr of the PR's Graph)."
            )
        group_count = int(group.max()) + 1 if node_count else 0
        sizes = np.bincount(group, minlength=group_count) if node_count else np.zeros(0, dtype=np.int64)
        if node_count and (group.min() < 0 or np.any(sizes == 0)):
            raise ValueError(
                f"NetworkTopology: group ids must be 0..G-1 with every id used; got ids {np.unique(group).tolist()[:20]}."
                "\nFix: compact the group ids, as the PR's object_groups does with np.unique(..., return_inverse=True)."
            )
        self.node_count = node_count
        self.edge_count = len(source)
        self.group_count = group_count
        self.source = source.astype(np.int32)
        self.row_ptr = row_ptr.astype(np.int32)
        degree = np.diff(row_ptr)
        self.max_degree = int(degree.max()) if node_count else 0
        self.inv_degree = (np.float32(1.0) / np.maximum(degree, 1).astype(np.float32)).astype(np.float32)
        self.group = group.astype(np.int32)
        self.group_size = sizes.astype(np.int32)
        self.inv_group_size = (np.float32(1.0) / np.maximum(sizes, 1).astype(np.float32)).astype(np.float32)
        self.pool_nodes = np.argsort(group, kind="stable").astype(np.int32)

    @classmethod
    def from_pairs(cls, pairs: np.ndarray, node_count: int, group: np.ndarray) -> "NetworkTopology":
        """The PR's ``Graph`` (``_src/nedo/network.py:38-61``) from ``pairs`` (M, 2), undirected node pairs: both
        directions of every pair and a self loop per node, sorted by target with a stable sort.
        """
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        if len(pairs) and (pairs.min() < 0 or pairs.max() >= node_count):
            raise ValueError(
                f"NetworkTopology.from_pairs: a pair names node {int(pairs.min())} or {int(pairs.max())}, outside "
                f"0..{node_count - 1}.\n"
                "Fix: pass pairs of node indices, without the joints whose parent is the world (-1)."
            )
        loops = np.arange(node_count, dtype=np.int64)
        source = np.concatenate((pairs[:, 0], pairs[:, 1], loops))
        target = np.concatenate((pairs[:, 1], pairs[:, 0], loops))
        order = np.argsort(target, kind="stable")
        row_ptr = np.concatenate(([0], np.cumsum(np.bincount(target, minlength=node_count))))
        return cls(source[order], row_ptr, group)

    def chunks(self, rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cut ``pool_nodes`` into chunks of at most ``rows`` nodes of one group each.

        Returns ``(start, count, group_ptr)``: each chunk's first position in ``pool_nodes`` and its node count, and
        the first chunk of each group (G + 1 entries). The chunks depend on the group sizes alone, so on neither the
        environment count nor the GPU.
        """
        group_start = np.concatenate(([0], np.cumsum(self.group_size)))
        starts, counts, group_ptr = [], [], [0]
        for g in range(self.group_count):
            first, size = int(group_start[g]), int(self.group_size[g])
            offsets = np.arange(0, size, rows)
            starts.append(first + offsets)
            counts.append(np.minimum(rows, size - offsets))
            group_ptr.append(group_ptr[-1] + len(offsets))
        start = np.concatenate(starts) if starts else np.zeros(0, dtype=np.int64)
        count = np.concatenate(counts) if counts else np.zeros(0, dtype=np.int64)
        return start.astype(np.int32), count.astype(np.int32), np.asarray(group_ptr, dtype=np.int32)


def transposed_weights(checkpoint: NedoCheckpoint) -> dict[str, np.ndarray]:
    """The parameters of a depth-1 network as float32 numpy arrays, each Linear weight transposed to (in, out)."""
    state = {name: value.detach().cpu().numpy().astype(np.float32) for name, value in checkpoint.state.items()}
    linear = {
        "enc1": "input_encoder.0",
        "enc2": "input_encoder.2",
        "proj": "blocks.0.projection",
        "mlp1": "blocks.0.mlp.0",
        "mlp2": "blocks.0.mlp.2",
        "dir1": "direction_head.0",
        "dir2": "direction_head.2",
        "sc1": "scale_head.0",
        "sc2": "scale_head.2",
    }
    norm = {"norm1": "blocks.0.norm1", "norm2": "blocks.0.norm2", "out": "output_norm"}
    weights = {}
    for short, name in linear.items():
        weights[f"{short}_wt"] = np.ascontiguousarray(state[f"{name}.weight"].T)
        weights[f"{short}_b"] = state[f"{name}.bias"]
    for short, name in norm.items():
        weights[f"{short}_g"] = state[f"{name}.weight"]
        weights[f"{short}_b"] = state[f"{name}.bias"]
    return weights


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
    """Scratch of one call: ``hidden`` the residual stream, ``normed`` a LayerNorm output or a head's hidden layer,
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
    return x / (1.0 + qd.exp(-x))


@qd.func
def _erf(a):
    """Erf in float32 to within 1 ulp (N. Juffa's two-piece minimax approximation); quadrants has no erf."""
    t = qd.abs(a)
    s = a * a
    r = 0.0
    if t > 0.927734375:
        p = -1.72853470e-5 * t + 3.83197126e-4
        u = -3.88396438e-3 * t + 2.42546219e-2
        p = p * s + u
        p = p * t - 1.06777877e-1
        p = p * t - 6.34846687e-1
        p = p * t - 1.28717512e-1
        p = p * t - t
        r = 1.0 - qd.exp(p)
        if a < 0.0:
            r = -r
    else:
        p = -5.96761703e-4
        p = p * s + 4.99119423e-3
        p = p * s - 2.67681349e-2
        p = p * s + 1.12819925e-1
        p = p * s - 3.76125336e-1
        p = p * s + 1.28379166e-1
        r = p * a + a
    return r


@qd.func
def _log1p(x):
    """``log(1 + x)`` for ``x >= 0`` to a few ulp in float32 (the correction of Goldberg's "What every computer
    scientist should know about floating-point arithmetic", theorem 4); quadrants has no log1p.
    """
    u = 1.0 + x
    r = qd.log(u)
    if x < 1.0 and u != 1.0:
        r = r * x / (u - 1.0)
    elif u == 1.0:
        r = x
    return r


@qd.func
def _gelu(x):
    return 0.5 * x * (1.0 + _erf(x * 0.7071067811865476))


@qd.func
def _layer_norm(sizes: qd.template(), x: qd.template(), y: qd.template(), gain: qd.template(), bias: qd.template()):
    """``y = LayerNorm(x)`` over the channels of every (node, environment); two passes, mean then variance."""
    for i, b in qd.ndrange(sizes.nodes, sizes.envs):
        mean = 0.0
        for c in range(sizes.width):
            mean = mean + x[i, b, c]
        mean = mean / sizes.width
        var = 0.0
        for c in range(sizes.width):
            d = x[i, b, c] - mean
            var = var + d * d
        rstd = 1.0 / qd.sqrt(var / sizes.width + LAYER_NORM_EPS)
        for c in range(sizes.width):
            y[i, b, c] = (x[i, b, c] - mean) * rstd * gain[c] + bias[c]


@qd.kernel
def _kernel_forward(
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
    for i, b, o in qd.ndrange(sizes.nodes, sizes.envs, sizes.width):
        acc = weights.enc2_b[o]
        for k in range(sizes.width):
            acc = acc + buffers.normed[i, b, k] * weights.enc2_wt[k, o]
        buffers.hidden[i, b, o] = acc

    # block: neighbour mean of LN1(hidden) into wide[..., :width], then hidden += P(mean)
    _layer_norm(sizes, buffers.hidden, buffers.normed, weights.norm1_g, weights.norm1_b)
    for i, b, c in qd.ndrange(sizes.nodes, sizes.envs, sizes.width):
        acc = 0.0
        for e in range(graph.row_ptr[i], graph.row_ptr[i + 1]):
            acc = acc + buffers.normed[graph.source[e], b, c]
        buffers.wide[i, b, c] = acc * graph.inv_degree[i]
    for i, b, o in qd.ndrange(sizes.nodes, sizes.envs, sizes.width):
        acc = weights.proj_b[o]
        for k in range(sizes.width):
            acc = acc + buffers.wide[i, b, k] * weights.proj_wt[k, o]
        buffers.hidden[i, b, o] = buffers.hidden[i, b, o] + acc

    # block: hidden += M2(GELU(M1(LN2(hidden))))
    _layer_norm(sizes, buffers.hidden, buffers.normed, weights.norm2_g, weights.norm2_b)
    for i, b, o in qd.ndrange(sizes.nodes, sizes.envs, sizes.hidden):
        acc = weights.mlp1_b[o]
        for k in range(sizes.width):
            acc = acc + buffers.normed[i, b, k] * weights.mlp1_wt[k, o]
        buffers.wide[i, b, o] = _gelu(acc)
    for i, b, o in qd.ndrange(sizes.nodes, sizes.envs, sizes.width):
        acc = weights.mlp2_b[o]
        for k in range(sizes.hidden):
            acc = acc + buffers.wide[i, b, k] * weights.mlp2_wt[k, o]
        buffers.hidden[i, b, o] = buffers.hidden[i, b, o] + acc

    # output norm into hidden (z), direction head through normed
    _layer_norm(sizes, buffers.hidden, buffers.normed, weights.out_g, weights.out_b)
    for i, b, c in qd.ndrange(sizes.nodes, sizes.envs, sizes.width):
        buffers.hidden[i, b, c] = buffers.normed[i, b, c]
    for i, b, o in qd.ndrange(sizes.nodes, sizes.envs, sizes.width):
        acc = weights.dir1_b[o]
        for k in range(sizes.width):
            acc = acc + buffers.hidden[i, b, k] * weights.dir1_wt[k, o]
        buffers.normed[i, b, o] = _silu(acc)
    for i, b, o in qd.ndrange(sizes.nodes, sizes.envs, sizes.vectors):
        acc = weights.dir2_b[o]
        for k in range(sizes.width):
            acc = acc + buffers.normed[i, b, k] * weights.dir2_wt[k, o]
        direction[i, b, o] = qd.tanh(acc)

    # scale head: mean of z per group, chunk by chunk in a fixed order
    for ch, b, c in qd.ndrange(sizes.chunks, sizes.envs, sizes.width):
        acc = 0.0
        first = graph.chunk_start[ch]
        for j in range(first, first + graph.chunk_count[ch]):
            acc = acc + buffers.hidden[graph.pool_nodes[j], b, c]
        buffers.partial[ch, b, c] = acc
    for g, b, c in qd.ndrange(sizes.groups, sizes.envs, sizes.width):
        acc = 0.0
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
            if acc >= 0.0:
                change = magnitude
            new_log_scale[g, b, s] = log_scale[g, b, s] + change
        else:
            new_log_scale[g, b, s] = log_scale[g, b, s] + 2.0 * qd.tanh(0.5 * acc) - 1.0


# ----------------------------------------------------------------------------------------------------------------
# Python interface
# ----------------------------------------------------------------------------------------------------------------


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
        self.sizes = NetworkSizes(
            nodes=topology.node_count,
            envs=self.n_envs,
            groups=topology.group_count,
            chunks=len(chunk_start),
            inputs=settings["input_size"],
            width=width,
            hidden=4 * width,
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

    def forward(self, features: qd.Tensor, log_scale: qd.Tensor, direction: qd.Tensor, new_log_scale: qd.Tensor):
        """Write ``direction`` (N, B, V) in (-1, 1) and ``new_log_scale`` (G, B, S) from ``features`` (N, B, IN) and
        ``log_scale`` (G, B, S); float32 quadrants arrays.
        """
        _kernel_forward(
            self.sizes, self.weights, self.graph, self.buffers, features, log_scale, direction, new_log_scale
        )


def _padded(values: np.ndarray) -> np.ndarray:
    """``values``, or one zero when it is empty: a quadrants array has at least one element."""
    return values if len(values) else np.zeros(1, dtype=values.dtype)
