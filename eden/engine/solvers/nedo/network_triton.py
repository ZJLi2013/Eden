"""The NeDO network in Triton on CUDA and AMD GPUs: the fast path of the computation that :mod:`eden.engine.solvers.nedo.network`
defines in float32 quadrants.

Two precisions, both float32 tensors throughout:

- ``"tf32"`` (the PR's default precision): the matrix products run on tensor cores in TF32 (10-bit mantissa inputs,
  float32 accumulation). The PR accepts 2e-2 of the output against IEEE float32 for this precision.
- ``"fp32"``: IEEE float32 products (FMA, no tensor cores), within 1e-4 of the quadrants network.

In TF32 the product operands are rounded to the nearest TF32 value (activations in the kernel, weights on the host).
Triton's TF32 ``tl.dot`` truncates them otherwise, which put the parity-file inputs at 3.5e-2 of the output instead of
7.0e-3 (the PR's own TF32 network: 3.5e-3).

Use::

    network = NedoTritonNetwork(checkpoint, topology, n_envs, precision="tf32")
    direction, new_log_scale = network.forward(features, log_scale)   # or pass the outputs to write in place

The class runs both checkpoints: NeDO deformable (one node per particle) and NeDO rigid (one node per body, the joint
graph of ``NetworkTopology.from_pairs``; :mod:`eden.engine.solvers.nedo.network` describes its inputs).

Interface for the stepper. ``forward`` takes torch CUDA float32 tensors only, contiguous, of shapes ``features``
(N, B, IN), ``log_scale`` (G, B, S), ``direction`` (N, B, V) and ``new_log_scale`` (G, B, S): IN, V, S are 9, 3, 1 for
NeDO deformable and 42, 6, 2 for NeDO rigid. It raises on any other shape, dtype or stride. The optimizer
(:mod:`eden.engine.solvers.nedo.optimizer`) keeps these four as quadrants arrays, stored row-major with the environment
second, and the quadrants network takes them as they are. To run this network on
them, pass zero-copy torch views of the same memory, ``genesis.utils.misc.qd_to_torch(array, copy=False)`` on CUDA
ndarrays, built once at solver build. Zero-copy views of the optimizer's arrays are untested: check once at build
that each view is contiguous with the shape above and shares memory with its array (write through one, read through
the other). A copy in place of a view would make the network read stale features and leave ``direction`` unwritten
in the optimizer's array. The network reads nothing back to the host, so its three launches can go in the step's
CUDA stream or a CUDA graph; a captured replay gives the bits of the eager call.

Either precision is deterministic and batch-invariant: two calls on the same inputs give the same bits, and environment
``b`` alone gives the bits it gives in a batch, whatever the number of environments per program. Every sum has a fixed
order:

- The encoder's program is one (tile, environment), so its layout is set by the mesh and the GPU alone.
- In TF32 a block program holds E environments, so its layout changes with E; a row's results there do not depend
  on it. Products accumulate their K dimension in order. The LayerNorm sums are fixed pairwise trees over the channels, not
  ``tl.sum``, whose order follows the layout, and the two LayerNorm steps the compiler would contract differently in
  different layouts are pinned PTX instructions (measured: with ``tl.sum``, TF32 directions at 2, 4 and 8
  environments per program differed from one environment's by up to 1.2e-3).
- In TF32 a pool partial is one environment's rows of one tile, summed in row order by an IEEE product with a 0/1
  selector; the rows of the program's other environments add exact zeros.
- IEEE float32 runs one environment per block program, so its layout is fixed like the encoder's, and it keeps the
  S2.4 kernel's ``tl.sum`` LayerNorm and pool, which are cheaper, and its bits.
  Giving it more environments per program means giving it the TF32 path first. Tiles cut the nodes group by group
  (``NetworkTopology.pool_nodes``), so a tile lies inside one group. The scale head sums the partials of a group in
  blocks of :data:`POOL_BLOCK` tiles, in order. The tile therefore sets the pool's bits, and the tile depends on the
  mesh and the GPU, never on the environment count.
- The neighbour mean loops over each CSR row in order.

Layout as in the quadrants network: node arrays ``(N, B, C)``, group arrays ``(G, B, S)``, torch CUDA float32 tensors.
Triton blocks are powers of two, so a hidden row of W = 96 channels is held as two parts, ``WA`` = 64 and ``WB`` = 32
channels (W = 192, the rigid width: 128 and 64), and every product over the width is two products, the WA rows of the
weight then the WB rows. Padding the row to 128 channels (S1.7) spent a quarter of the products on zeros; the split is
1.35 times faster per row at 1,024 environments of 1,089 nodes.

A call is three kernels:

1. ``_encode`` per (tile, env): ``h = L2(SiLU(L1(x)))``, writes ``h`` and ``LN1(h)``.
2. ``_block`` per (tile, E envs): neighbour mean, projection, MLP, output norm, each env's pool partial, direction head.
3. ``_finish`` per (group, env): the pooled mean, the scale head and the new log scale.

The grids are (tiles, B), (tiles, B / E) and (groups, B): they grow with the environment count. A block program runs
its tile's nodes for E environments (:func:`envs_per_program_for`), each environment its own rows, so every weight
block it loads serves E times the rows: 1.17 times faster per call at 1,024 environments of 1,089 nodes in TF32. A
row reads only its own environment.

Every pair of Linear layers runs over its hidden layer :data:`CHUNK` (32) channels at a time: ``u_k = act(x @ A[:, k])``
then ``y += u_k @ B[k, :]``, the chunks in order. The neighbour mean gathers both parts of a source row per edge, so
each edge index is read once. In TF32 an activation is rounded once per layer, before the products that read it.

Tiles and warps: the first of :data:`TILE_CHOICES` that gives :data:`TILES_PER_SM` tiles per SM, from the mesh, the GPU
and the precision alone. Small meshes take 16-row tiles to keep the SMs busy; large ones take 64-row tiles so that each
weight block loaded serves more rows (64 in TF32, 32 in IEEE float32, whose FMA products hold more registers per
row). The tile sets the pool's bits, which is why the batch never picks it. ``tile_rows=``, ``num_warps=`` and
``envs_per_program=`` override the choices.

Triton's FMA contraction is set explicitly (``enable_fp_fusion=True``): its default changes in Triton 3.10, which would
move the last bits.

NeDO rigid (task S3.1) runs the same three kernels with other ``tl.constexpr`` sizes; whatever only the rigid network
needs is a branch on a constexpr, so the deformable network compiles the kernels it compiled before:

- ``_finish``'s ``LOG_RECIPROCAL`` selects the response ``sign(c) log(1 + log(1 + |c|))``.
- Above :data:`FINISH_WIDTH` padded channels (the rigid width pads to 256), ``_finish`` runs its scale head's hidden
  layer in :data:`CHUNK`-wide chunks summed in chunk order, and pools :data:`POOL_BLOCK` ``* FINISH_WIDTH / WP`` tile
  partials at a time, so that a program holds no 256 x 256 weight block in registers.
- A block-kernel program of E environments holds at most :data:`CHOSEN_PROGRAM_ROWS` ``* 96 / W`` rows, so the rigid
  width takes half the environments per program of the deformable one, and never more than :func:`max_program_rows`
  (32 at width 192 against 99 KiB of shared memory per block, 16 against less).
- A graph whose groups have at most :data:`SMALL_GROUP` nodes (a robot's bodies) takes tiles of 4 or 8 rows, and every
  program, the encoder's too, holds 16 / tile environments at least, so a 16-row product holds several environments'
  bodies instead of padding. With more than one environment per program, IEEE float32 sums its pool with the TF32
  path's selector product, and holds a fixed count of environments, so its layout stays the tile's alone.
"""

import functools

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError as error:  # pragma: no cover - depends on the environment
    raise ImportError(
        f"The Triton NeDO network needs the triton package, which is not importable here ({error}).\n"
        "Fix: install the triton build that matches your torch, or use the quadrants network "
        "(eden.engine.solvers.nedo.network.NedoNetwork), which runs on any backend."
    ) from error

from eden.engine.solvers.nedo.checkpoint import NedoCheckpoint
from eden.engine.solvers.nedo.network import LAYER_NORM_EPS, SCALE_RESPONSES, NetworkTopology, transposed_weights

#: Precisions of the Triton network and the ``input_precision`` of ``tl.dot`` each uses.
PRECISIONS = {"fp32": "ieee", "tf32": "tf32"}
#: Tile partials per block of the scale head's fixed-order pool, at most FINISH_WIDTH padded channels.
POOL_BLOCK = 64
#: Padded width up to which ``_finish`` holds the scale head's first weight whole (the deformable 128); a wider one (the
#: rigid 256) runs that layer in chunks of CHUNK output channels and pools fewer partials at a time.
FINISH_WIDTH = 128
#: Channels of a chunk of a hidden layer: each Linear pair runs over its hidden layer CHUNK channels at a time.
CHUNK = 32
#: Tile rows a caller may ask for (``tile_rows=``).
TILE_ROWS = (128, 64, 32, 16, 8, 4)
#: Rows of the smallest product ``tl.dot`` takes: a program of tiles under 16 rows holds 16 / rows environments at
#: least, in the encoder and in the block kernel alike.
PRODUCT_ROWS = 16
#: Groups of at most this many nodes (the bodies of one articulation or world, for NeDO rigid) take tiles of the next
#: power of two of rows, at least 4, so that a 16-row program holds several environments instead of padding rows.
SMALL_GROUP = 8
#: The (tile rows, warps) the network chooses from for each precision, largest tile first: it takes the first that
#: gives at least TILES_PER_SM tiles per SM, else the last. Measured on an RTX 3080 at 1,089, 10,201 and 100,489 nodes.
TILE_CHOICES = {"tf32": ((64, 4), (16, 4)), "fp32": ((32, 4), (16, 4))}
TILES_PER_SM = 4
#: Environments per block-kernel program for each precision: the program runs its tile's nodes for this many
#: environments, each environment its own rows, with every weight block loaded once for all of them. Measured on an
#: RTX 3080 at 1,089 nodes: 4 in TF32 (15.1 against 17.7 ms per call at 1,024 environments). IEEE float32 must keep 1
#: (see the module docstring); 2 was slower there anyway (40.8 against 35.9 ms). The table applies to programs of at most CHOSEN_PROGRAM_ROWS rows, the
#: size measured; programs of larger tiles take one environment.
ENVS_PER_PROGRAM = {"tf32": 4, "fp32": 1}
CHOSEN_PROGRAM_ROWS = 64
#: The width CHOSEN_PROGRAM_ROWS was measured at: a wider network allows proportionally fewer rows per program.
CHOSEN_PROGRAM_WIDTH = 96
#: Rows per block program that ``envs_per_program=`` may ask for at width 96: 256 rows exceed an RTX 3080's shared
#: memory. :func:`max_program_rows` scales it to other widths.
MAX_PROGRAM_ROWS = 128
#: Shared memory per block of the GPUs :func:`max_program_rows` was measured on (an L40S, an RTX 3080) [bytes].
MEASURED_SHARED_MEMORY = 99 * 1024
#: Warps per program of the encoder and the block kernel for a tile asked for by ``tile_rows=``.
NUM_WARPS = {"tf32": {4: 4, 8: 4, 16: 4, 32: 2, 64: 4, 128: 8}, "fp32": {4: 4, 8: 4, 16: 4, 32: 4, 64: 16, 128: 16}}


@triton.jit
def _silu(x):
    return x / (1.0 + tl.exp(-x))


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))


#: Whether the kernels compile for an AMD GPU (ROCm torch), where the pinned PTX instructions below do not exist: there
#: the same roundings come from ``tl.fma`` and integer rounding, which the compiler does not contract either.
ON_HIP = tl.constexpr(torch.version.hip is not None)


@triton.jit
def _round_tf32(x):
    """``x`` rounded to the nearest TF32 value, ties away from zero; ``tl.dot`` in TF32 would drop the low 13 mantissa
    bits instead.
    """
    if ON_HIP:
        # :func:`_round_tf32_host`'s rounding; NaN and infinity keep their bits, which the carry would corrupt
        bits = x.to(tl.uint32, bitcast=True)
        bits = tl.where((bits & 0x7F800000) == 0x7F800000, bits, (bits + 0x1000) & 0xFFFFE000)
    else:
        bits = tl.inline_asm_elementwise(
            "cvt.rna.tf32.f32 $0, $1;", "=r,r", [x.to(tl.uint32, bitcast=True)], dtype=tl.uint32, is_pure=True, pack=1
        )
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _halve(x, M: tl.constexpr, W: tl.constexpr):
    """``x[:, 2c] + x[:, 2c + 1]`` for every pair c of the W channels of ``x`` [M, W]."""
    left, right = tl.split(tl.reshape(x, (M, W // 2, 2)))
    return left + right


@triton.jit
def _tree_sum(x, M: tl.constexpr, W: tl.constexpr):
    """The sum of every row of ``x`` [M, W] (W = 32, 64 or 128) as a fixed pairwise tree: neighbouring channels, then
    neighbouring pairs, and so on. The channel index sets the pairing, not the layout (``tl.sum``'s order follows the
    layout), so a row's sum has the same bits in any tile.
    """
    if W >= 128:
        x = _halve(x, M, 128)
    if W >= 64:
        x = _halve(x, M, 64)
    x = _halve(x, M, 32)
    x = _halve(x, M, 16)
    x = _halve(x, M, 8)
    x = _halve(x, M, 4)
    x = _halve(x, M, 2)
    return tl.reshape(x, (M,))


@triton.jit
def _row_sums(a, b, WA: tl.constexpr, WB: tl.constexpr):
    """The sum of every row of ``[a b]``: the pairwise tree of each part, then the two parts."""
    return _tree_sum(a, a.shape[0], WA) + _tree_sum(b, b.shape[0], WB)


@triton.jit
def _square(x):
    """``x * x`` rounded on its own (``mul.rn``): the compiler may not contract it into the sum that reads it."""
    if ON_HIP:
        return tl.fma(x, x, 0.0)
    return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _fma(x, y, z):
    """``x * y + z`` with one rounding (``fma.rn``), whatever the compiler would contract."""
    if ON_HIP:
        return tl.fma(x, y, z)
    return tl.inline_asm_elementwise(
        "fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", [x, y, z], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _layer_norm_parts(a, b, gain, bias, ca, cb, W: tl.constexpr, EPS: tl.constexpr):
    """LayerNorm of every row of the parts ``a`` [T, WA] and ``b`` [T, WB] of a W-channel row.

    A row's bits do not depend on the layout the compiler picks for the tile: the sums are fixed pairwise trees, and
    the two steps it would contract differently in different layouts (the squares into the variance sum, and the
    gain and bias) are pinned PTX instructions.
    """
    WA: tl.constexpr = a.shape[1]
    WB: tl.constexpr = b.shape[1]
    mean = _row_sums(a, b, WA, WB) / W
    da = a - mean[:, None]
    db = b - mean[:, None]
    var = _row_sums(_square(da), _square(db), WA, WB) / W
    rstd = 1.0 / tl.sqrt(var + EPS)
    ga = tl.broadcast_to(tl.load(gain + ca)[None, :], a.shape)
    gb = tl.broadcast_to(tl.load(gain + cb)[None, :], b.shape)
    ba = tl.broadcast_to(tl.load(bias + ca)[None, :], a.shape)
    bb = tl.broadcast_to(tl.load(bias + cb)[None, :], b.shape)
    na = _fma(da * rstd[:, None], ga, ba)
    nb = _fma(db * rstd[:, None], gb, bb)
    return na, nb


@triton.jit
def _layer_norm_free(a, b, gain, bias, ca, cb, W: tl.constexpr, EPS: tl.constexpr):
    """:func:`_layer_norm_parts` with ``tl.sum`` and free contraction, for the encoder: its program is always one
    (tile, environment), so the layout is fixed by the mesh and the GPU, and the pinned steps would cost it up to 14
    times its time at 64-row tiles (118 registers against 64).
    """
    mean = (tl.sum(a, axis=1) + tl.sum(b, axis=1)) / W
    da = a - mean[:, None]
    db = b - mean[:, None]
    var = (tl.sum(da * da, axis=1) + tl.sum(db * db, axis=1)) / W
    rstd = 1.0 / tl.sqrt(var + EPS)
    na = da * rstd[:, None] * tl.load(gain + ca)[None, :] + tl.load(bias + ca)[None, :]
    nb = db * rstd[:, None] * tl.load(gain + cb)[None, :] + tl.load(bias + cb)[None, :]
    return na, nb


@triton.jit
def _weights(wt, row0, ROWS: tl.constexpr, col0, COLS: tl.constexpr, STRIDE: tl.constexpr):
    """The block ``wt[row0 : row0 + ROWS, col0 : col0 + COLS]`` of a row-major weight with STRIDE columns."""
    r = row0 + tl.arange(0, ROWS)
    c = col0 + tl.arange(0, COLS)
    return tl.load(wt + r[:, None] * STRIDE + c[None, :])


@triton.jit
def _product(a, b, acc, PRECISION: tl.constexpr):
    """``acc + a @ b`` with ``a`` already rounded to TF32 in TF32 (see :func:`_tf32`)."""
    return tl.dot(a, b, acc, input_precision=PRECISION)


@triton.jit
def _tf32(x, PRECISION: tl.constexpr):
    """``x`` rounded once for the products that read it: to TF32 in TF32, unchanged in IEEE."""
    if PRECISION == "tf32":
        x = _round_tf32(x)
    return x


@triton.jit
def _columns(
    xa,
    xb,
    wt,
    col0,
    COLS: tl.constexpr,
    acc,
    WA: tl.constexpr,
    WB: tl.constexpr,
    STRIDE: tl.constexpr,
    PRECISION: tl.constexpr,
):
    """``acc + [xa xb] @ wt[:, col0 : col0 + COLS]``, the first WA rows of the weight then the next WB, in order."""
    acc = _product(xa, _weights(wt, 0, WA, col0, COLS, STRIDE), acc, PRECISION)
    return _product(xb, _weights(wt, WA, WB, col0, COLS, STRIDE), acc, PRECISION)


@triton.jit
def _tile_rows(pool_nodes, tile_start, tile_count, B, TN: tl.constexpr, E: tl.constexpr):
    """Rows of program (tile, k): the TN nodes of the tile for environments ``k * E`` to ``k * E + E - 1``, env after
    env. Returns ``node``, ``valid``, ``row = node * B + env``, each (TN * E,), and
    ``env``, (TN * E,) or a scalar at E = 1.
    """
    tile = tl.program_id(0)
    start = tl.load(tile_start + tile)
    count = tl.load(tile_count + tile)
    if E == 1:
        # a scalar environment: the vector form costs the IEEE float32 block kernel 8 more spilled registers and up
        # to a third of its time
        env = tl.program_id(1)
        i = tl.arange(0, TN)
        valid = i < count
    else:
        r = tl.arange(0, TN * E)
        i = r % TN
        env = tl.program_id(1) * E + r // TN
        valid = (i < count) & (env < B)
    node = tl.load(pool_nodes + start + i, mask=valid, other=0)
    return node, valid, node.to(tl.int64) * B + env, env


@triton.jit
def _encode(
    features,
    hidden,
    normed,
    pool_nodes,
    tile_start,
    tile_count,
    enc1_wt,
    enc1_b,
    enc2_wt,
    enc2_b,
    norm1_g,
    norm1_b,
    B,
    IN: tl.constexpr,
    INP: tl.constexpr,
    W: tl.constexpr,
    WA: tl.constexpr,
    WB: tl.constexpr,
    BC: tl.constexpr,
    TN: tl.constexpr,
    E: tl.constexpr,
    PRECISION: tl.constexpr,
    EPS: tl.constexpr,
):
    T: tl.constexpr = TN * E
    _, valid, row, _ = _tile_rows(pool_nodes, tile_start, tile_count, B, TN, E)
    k = tl.arange(0, INP)
    ca = tl.arange(0, WA)
    cb = WA + tl.arange(0, WB)
    j = tl.arange(0, BC)
    x = tl.load(features + row[:, None] * IN + k[None, :], mask=valid[:, None] & (k[None, :] < IN), other=0.0)
    x = _tf32(x, PRECISION)
    # L2(SiLU(L1 x)), the hidden layer in BC-wide chunks summed in chunk order
    ha = tl.zeros((T, WA), dtype=tl.float32)
    hb = tl.zeros((T, WB), dtype=tl.float32)
    for chunk in tl.static_range(W // BC):
        col = chunk * BC
        a = _product(x, _weights(enc1_wt, 0, INP, col, BC, W), None, PRECISION)
        a = _tf32(_silu(a + tl.load(enc1_b + col + j)[None, :]), PRECISION)
        ha = _product(a, _weights(enc2_wt, col, BC, 0, WA, W), ha, PRECISION)
        hb = _product(a, _weights(enc2_wt, col, BC, WA, WB, W), hb, PRECISION)
    ha = ha + tl.load(enc2_b + ca)[None, :]
    hb = hb + tl.load(enc2_b + cb)[None, :]
    tl.store(hidden + row[:, None] * W + ca[None, :], ha, mask=valid[:, None])
    tl.store(hidden + row[:, None] * W + cb[None, :], hb, mask=valid[:, None])
    na, nb = _layer_norm_free(ha, hb, norm1_g, norm1_b, ca, cb, W, EPS)
    tl.store(normed + row[:, None] * W + ca[None, :], na, mask=valid[:, None])
    tl.store(normed + row[:, None] * W + cb[None, :], nb, mask=valid[:, None])


@triton.jit
def _block(
    hidden,
    normed,
    direction,
    partial,
    pool_nodes,
    tile_start,
    tile_count,
    source,
    row_ptr,
    inv_degree,
    proj_wt,
    proj_b,
    norm2_g,
    norm2_b,
    mlp1_wt,
    mlp1_b,
    mlp2_wt,
    mlp2_b,
    out_g,
    out_b,
    dir1_wt,
    dir1_b,
    dir2_wt,
    dir2_b,
    B,
    W: tl.constexpr,
    WA: tl.constexpr,
    WB: tl.constexpr,
    WP: tl.constexpr,
    V: tl.constexpr,
    VP: tl.constexpr,
    BC: tl.constexpr,
    TN: tl.constexpr,
    E: tl.constexpr,
    DEGREE: tl.constexpr,
    PRECISION: tl.constexpr,
    EPS: tl.constexpr,
):
    T: tl.constexpr = TN * E
    node, valid, row, b = _tile_rows(pool_nodes, tile_start, tile_count, B, TN, E)
    ca = tl.arange(0, WA)
    cb = WA + tl.arange(0, WB)
    j = tl.arange(0, BC)

    # neighbour mean of LN1(h): each row sums its CSR row in order, both parts of a source row per edge
    first = tl.load(row_ptr + node, mask=valid, other=0)
    last = tl.load(row_ptr + node + 1, mask=valid, other=0)
    ma = tl.zeros((T, WA), dtype=tl.float32)
    mb = tl.zeros((T, WB), dtype=tl.float32)
    for e in range(DEGREE):
        live = valid & (first + e < last)
        s = tl.load(source + first + e, mask=live, other=0)
        at = (s.to(tl.int64) * B + b)[:, None] * W
        ma += tl.load(normed + at + ca[None, :], mask=live[:, None], other=0.0)
        mb += tl.load(normed + at + cb[None, :], mask=live[:, None], other=0.0)
    inv = tl.load(inv_degree + node, mask=valid, other=0.0)[:, None]
    ma = _tf32(ma * inv, PRECISION)
    mb = _tf32(mb * inv, PRECISION)
    # h + P(mean)
    pa = _columns(ma, mb, proj_wt, 0, WA, None, WA, WB, W, PRECISION)
    pb = _columns(ma, mb, proj_wt, WA, WB, None, WA, WB, W, PRECISION)
    ha = tl.load(hidden + row[:, None] * W + ca[None, :], mask=valid[:, None], other=0.0)
    hb = tl.load(hidden + row[:, None] * W + cb[None, :], mask=valid[:, None], other=0.0)
    ha = ha + (pa + tl.load(proj_b + ca)[None, :])
    hb = hb + (pb + tl.load(proj_b + cb)[None, :])

    # h += M2(GELU(M1(LN2(h)))), the 4W hidden channels in BC-wide chunks summed in chunk order
    if PRECISION == "tf32":
        xa, xb = _layer_norm_parts(ha, hb, norm2_g, norm2_b, ca, cb, W, EPS)
    else:
        xa, xb = _layer_norm_free(ha, hb, norm2_g, norm2_b, ca, cb, W, EPS)
    xa = _tf32(xa, PRECISION)
    xb = _tf32(xb, PRECISION)
    ya = tl.zeros((T, WA), dtype=tl.float32)
    yb = tl.zeros((T, WB), dtype=tl.float32)
    for chunk in range(4 * W // BC):
        col = chunk * BC
        u = _columns(xa, xb, mlp1_wt, col, BC, None, WA, WB, 4 * W, PRECISION)
        u = _tf32(_gelu(u + tl.load(mlp1_b + col + j)[None, :]), PRECISION)
        ya = _product(u, _weights(mlp2_wt, col, BC, 0, WA, W), ya, PRECISION)
        yb = _product(u, _weights(mlp2_wt, col, BC, WA, WB, W), yb, PRECISION)
    ha = ha + (ya + tl.load(mlp2_b + ca)[None, :])
    hb = hb + (yb + tl.load(mlp2_b + cb)[None, :])
    tile = tl.program_id(0)
    if PRECISION == "tf32":
        za, zb = _layer_norm_parts(ha, hb, out_g, out_b, ca, cb, W, EPS)
    else:
        za, zb = _layer_norm_free(ha, hb, out_g, out_b, ca, cb, W, EPS)
    if PRECISION == "tf32" or E > 1:
        # each environment's share of its group's pool: an IEEE product with a 0/1 selector sums the rows in row
        # order, whatever the layout, and the other environments' rows add exact zeros
        e = tl.arange(0, 16)
        select = tl.where(((tl.arange(0, T)[None, :] // TN) == e[:, None]) & valid[None, :], 1.0, 0.0)
        env = tl.program_id(1) * E + e
        at = ((tile * B + env) * WP)[:, None]
        keep = ((e < E) & (env < B))[:, None]
        tl.store(partial + at + ca[None, :], tl.dot(select, za, input_precision="ieee"), mask=keep)
        tl.store(partial + at + cb[None, :], tl.dot(select, zb, input_precision="ieee"), mask=keep)
    else:
        # IEEE float32 with one environment per program: the layout is the tile's alone, S2.4's kernel
        at = (tile * B + tl.program_id(1)) * WP
        tl.store(partial + at + ca, tl.sum(tl.where(valid[:, None], za, 0.0), axis=0))
        tl.store(partial + at + cb, tl.sum(tl.where(valid[:, None], zb, 0.0), axis=0))

    # direction head, its hidden layer in BC-wide chunks
    za = _tf32(za, PRECISION)
    zb = _tf32(zb, PRECISION)
    o = tl.arange(0, VP)
    d = tl.zeros((T, VP), dtype=tl.float32)
    for chunk in range(W // BC):
        col = chunk * BC
        v = _columns(za, zb, dir1_wt, col, BC, None, WA, WB, W, PRECISION)
        v = _tf32(_silu(v + tl.load(dir1_b + col + j)[None, :]), PRECISION)
        d = _product(v, _weights(dir2_wt, col, BC, 0, VP, VP), d, PRECISION)
    d = libdevice.tanh(d + tl.load(dir2_b + o)[None, :])
    tl.store(direction + row[:, None] * V + o[None, :], d, mask=valid[:, None] & (o[None, :] < V))


@triton.jit
def _finish(
    partial,
    log_scale,
    new_log_scale,
    group_tile_ptr,
    inv_group_size,
    sc1_wt,
    sc1_b,
    sc2_wt,
    sc2_b,
    B,
    WP: tl.constexpr,
    S: tl.constexpr,
    SP: tl.constexpr,
    BLOCK: tl.constexpr,
    SC: tl.constexpr,
    LOG_RECIPROCAL: tl.constexpr,
):
    g = tl.program_id(0)
    b = tl.program_id(1)
    c = tl.arange(0, WP)
    first = tl.load(group_tile_ptr + g)
    last = tl.load(group_tile_ptr + g + 1)
    pooled = tl.zeros((WP,), dtype=tl.float32)
    for start in range(first, last, BLOCK):
        tile = start + tl.arange(0, BLOCK)
        block = tl.load(partial + (tile * B + b)[:, None] * WP + c[None, :], mask=(tile < last)[:, None], other=0.0)
        pooled += tl.sum(block, axis=0)
    pooled = pooled * tl.load(inv_group_size + g)
    o = tl.arange(0, SP)
    if SC == WP:
        wt = tl.load(sc1_wt + c[:, None] * WP + c[None, :])
        s1 = _silu(tl.sum(pooled[:, None] * wt, axis=0) + tl.load(sc1_b + c))
        wt = tl.load(sc2_wt + c[:, None] * SP + o[None, :])
        control = tl.sum(s1[:, None] * wt, axis=0) + tl.load(sc2_b + o)
    else:
        # the hidden layer SC channels at a time, each chunk's share of the output summed in chunk order
        control = tl.zeros((SP,), dtype=tl.float32)
        for chunk in tl.static_range(WP // SC):
            j = chunk * SC + tl.arange(0, SC)
            wt = tl.load(sc1_wt + c[:, None] * WP + j[None, :])
            s1 = _silu(tl.sum(pooled[:, None] * wt, axis=0) + tl.load(sc1_b + j))
            wt = tl.load(sc2_wt + j[:, None] * SP + o[None, :])
            control += tl.sum(s1[:, None] * wt, axis=0)
        control = control + tl.load(sc2_b + o)
    if LOG_RECIPROCAL:
        magnitude = libdevice.log1p(libdevice.log1p(tl.abs(control)))
        change = tl.where(control >= 0.0, magnitude, -magnitude)
    else:
        change = 2.0 * libdevice.tanh(0.5 * control) - 1.0
    at = (g * B + b) * S + o
    old = tl.load(log_scale + at, mask=o < S, other=0.0)
    tl.store(new_log_scale + at, old + change, mask=o < S)


def _pad(value: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    out = np.zeros(shape, dtype=np.float32)
    out[tuple(slice(0, n) for n in value.shape)] = value
    return out


def _round_tf32_host(value: np.ndarray) -> np.ndarray:
    """``value`` rounded to the nearest TF32 value, ties away from zero, as ``cvt.rna.tf32.f32`` rounds."""
    bits = np.ascontiguousarray(value, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x1000)) & np.uint32(0xFFFFE000)).view(np.float32)


def _power_of_two(n: int, least: int = 16) -> int:
    return max(least, 1 << (int(n) - 1).bit_length())


@functools.cache
def _shared_memory_of(index: int) -> int:
    return triton.runtime.driver.active.utils.get_device_properties(index)["max_shared_mem"]


def _shared_memory_per_block(device: torch.device | None = None) -> int:
    """The shared memory a block of ``device`` (the current GPU by default) may use [bytes]:
    :data:`MEASURED_SHARED_MEMORY` when torch sees no GPU, as at test collection on a machine without one.
    """
    if not torch.cuda.is_available():
        return MEASURED_SHARED_MEMORY
    index = device.index if device is not None and device.index is not None else torch.cuda.current_device()
    return _shared_memory_of(index)


@functools.cache
def hip_arch_has_tf32(arch: str) -> bool:
    """Whether Triton's AMD backend allows ``tl.dot(input_precision="tf32")`` on the architecture ``arch`` (gfx942,
    not gfx950 or gfx90a).
    """
    from triton.backends.amd.compiler import HIPBackend
    from triton.backends.compiler import GPUTarget

    return "tf32" in HIPBackend(GPUTarget("hip", arch, 64)).parse_options({}).allowed_dot_input_precisions


def supports_tf32(device: torch.device | None = None) -> bool:
    """Whether the Triton network has TF32 products on ``device`` (the current GPU by default): always on CUDA, on AMD
    GPUs per :func:`hip_arch_has_tf32` of the device's architecture.
    """
    if torch.version.hip is None:
        return True
    index = device.index if device is not None and device.index is not None else torch.cuda.current_device()
    return hip_arch_has_tf32(torch.cuda.get_device_properties(index).gcnArchName.split(":")[0])


def max_program_rows(width: int, device: torch.device | None = None) -> int:
    """The most rows a block-kernel program of a ``width``-channel network may hold: :data:`MAX_PROGRAM_ROWS` at width
    96, and a quarter per doubling of the width, whose weight blocks and rows both grow. Measured: at width 192 a
    program of 64 rows asks for 112 KiB of shared memory (TF32) and one of 128 rows for 160 KiB, over the 99 KiB an L40S
    or an RTX 3080 gives a block; 32 rows fit. A GPU with less shared memory per block than that holds half the rows of
    a wider network: on an MI325X (64 KiB) a 32-row program at width 192 asks for 80 KiB in TF32, while 128 rows at
    width 96 fit. ``device`` is the network's GPU, the current one by default.
    """
    rows = MAX_PROGRAM_ROWS
    wide = width > CHOSEN_PROGRAM_WIDTH
    while width > CHOSEN_PROGRAM_WIDTH and rows > min(TILE_ROWS):
        rows //= 4
        width //= 2
    if wide and _shared_memory_per_block(device) < MEASURED_SHARED_MEMORY:
        rows //= 2
    return rows


def tile_rows_for(
    topology: NetworkTopology, device: torch.device, precision: str = "tf32", width: int = CHOSEN_PROGRAM_WIDTH
) -> tuple[int, int]:
    """``(tile rows, warps)``: the first of :data:`TILE_CHOICES` that gives at least :data:`TILES_PER_SM` tiles per SM
    of ``device``, else the last, among those that fit :func:`max_program_rows` of ``width``; from the mesh, the GPU,
    the width and the precision alone, so the batch never changes it. A graph whose groups have at most
    :data:`SMALL_GROUP` nodes takes the next power of two of its largest group, at least 4 rows, and 4 warps.
    """
    largest = int(topology.group_size.max()) if topology.group_count else 1
    if largest <= SMALL_GROUP:
        return _power_of_two(largest, 4), 4
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    choices = tuple(choice for choice in TILE_CHOICES[precision] if choice[0] <= max_program_rows(width, device))
    for rows, warps in choices:
        tiles = int(np.sum((topology.group_size + rows - 1) // rows))
        if tiles >= TILES_PER_SM * sms:
            return rows, warps
    return choices[-1]


def min_envs_per_program(tile_rows: int) -> int:
    """The fewest environments a program of ``tile_rows``-row tiles holds: :data:`PRODUCT_ROWS` rows at least."""
    return max(1, PRODUCT_ROWS // tile_rows)


def envs_per_program_for(
    tiles: int, tile_rows: int, n_envs: int, device: torch.device, precision: str, width: int = CHOSEN_PROGRAM_WIDTH
) -> int:
    """Environments per block-kernel program: the most of :data:`ENVS_PER_PROGRAM`, halving, for which the batch fills
    them, the grid keeps :data:`TILES_PER_SM` programs per SM and a program holds at most
    :data:`CHOSEN_PROGRAM_ROWS` ``* 96 / width`` rows, else 1. At width 96 that is the table's value or 1. It may follow
    the batch: a row's bits are the same at any count (``test_network_triton.py`` checks every count at batches of 3 to
    1,024). Tiles under 16 rows hold :func:`min_envs_per_program` environments at least; IEEE float32 holds exactly
    that many, so that its program's layout stays the tile's alone.
    """
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    rows = min(CHOSEN_PROGRAM_ROWS * CHOSEN_PROGRAM_WIDTH // width, max_program_rows(width, device))
    least = min_envs_per_program(tile_rows)
    if least > 1:
        # tiles under 16 rows: the fewest environments that fill a product, or for TF32 the most that fit and keep
        # TILES_PER_SM programs per SM
        if precision == "fp32":
            return least
        per_program = min(8, rows // tile_rows)
        while per_program > least and tiles * -(-n_envs // per_program) < TILES_PER_SM * sms:
            per_program //= 2
        return per_program
    per_program = ENVS_PER_PROGRAM[precision]
    if width > CHOSEN_PROGRAM_WIDTH:
        while per_program > 1 and per_program * tile_rows > rows:
            per_program //= 2
    if n_envs < per_program or per_program * tile_rows > rows or tiles * -(-n_envs // per_program) < TILES_PER_SM * sms:
        return 1
    return per_program


class NedoTritonNetwork:
    """The network of one checkpoint over one graph and ``n_envs`` environments, in Triton on a CUDA device.

    Args:
        checkpoint: A checked checkpoint of either optimizer.
        topology: The graph and the groups of the model.
        n_envs: Environments B of every array.
        precision: ``"tf32"`` (default, the PR's) or ``"fp32"`` (IEEE); see the module docstring.
        device: The CUDA device.
        tile_rows: Rows per tile, one of :data:`TILE_ROWS`; ``None`` picks the tile and the warps by
            :func:`tile_rows_for`.
        num_warps: Warps per program of the encoder and the block kernels; ``None`` takes the chosen tile's, or
            :data:`NUM_WARPS` for a ``tile_rows=`` given.
        envs_per_program: Environments per block-kernel program; ``None`` picks by :func:`envs_per_program_for`.
            Any value gives the same bits.
        num_stages: Software pipeline stages of Triton's loops; 1 keeps the block kernel within the shared memory of
            an RTX 3080 at 128-row tiles.
    """

    def __init__(
        self,
        checkpoint: NedoCheckpoint,
        topology: NetworkTopology,
        n_envs: int,
        precision: str = "tf32",
        device: str | torch.device = "cuda",
        tile_rows: int | None = None,
        num_warps: int | None = None,
        num_stages: int = 1,
        envs_per_program: int | None = None,
    ):
        if precision not in PRECISIONS:
            raise ValueError(
                f"NedoTritonNetwork: precision={precision!r}; supported: {sorted(PRECISIONS)}.\n"
                "Fix: precision='tf32' (TF32 tensor-core products) or precision='fp32' (IEEE float32)."
            )
        device = torch.device(device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError(
                f"NedoTritonNetwork: device={str(device)!r}; the Triton network runs on CUDA and AMD GPUs only "
                f"(torch.cuda.is_available() = {torch.cuda.is_available()}).\n"
                "Fix: use the quadrants network, eden.engine.solvers.nedo.network.NedoNetwork, on other devices."
            )
        if precision == "tf32" and not supports_tf32(device):
            raise ValueError(
                f"NedoTritonNetwork: precision='tf32' on {torch.cuda.get_device_properties(device).gcnArchName}, "
                "whose Triton target has no TF32 products (on AMD GPUs only gfx942 has them).\n"
                "Fix: precision='fp32' (IEEE float32), or precision='auto' through NedoOptions, which picks it here."
            )
        if tile_rows is not None and tile_rows not in TILE_ROWS:
            raise ValueError(f"NedoTritonNetwork: tile_rows={tile_rows!r}; supported: {TILE_ROWS}.")
        settings = checkpoint.settings
        if settings["depth"] != 1 or settings["scale_response"] not in SCALE_RESPONSES:
            raise ValueError(
                f"NedoTritonNetwork: depth={settings['depth']!r}, scale_response={settings['scale_response']!r}; the "
                f"Triton network implements depth 1 with the responses {SCALE_RESPONSES}.\n"
                "Fix: load the checkpoint with load_nedo_checkpoint(path, model=...), which refuses other settings."
            )
        if n_envs < 1:
            raise ValueError(f"NedoTritonNetwork: n_envs={n_envs!r}; pass max(1, scene.n_envs).")
        self.precision = precision
        self.device = device
        self.n_envs = int(n_envs)
        self.topology = topology
        width = settings["width"]
        self.sizes = {
            "IN": settings["input_size"],
            "INP": _power_of_two(settings["input_size"]),
            "W": width,
            "WP": _power_of_two(width),
            "V": settings["vector_size"],
            "VP": _power_of_two(settings["vector_size"]),
            "S": settings["scale_size"],
            "SP": _power_of_two(settings["scale_size"]),
            "WA": 1 << (int(width).bit_length() - 1),
            "LOG_RECIPROCAL": settings["scale_response"] == "log_reciprocal",
        }
        self.sizes["WB"] = width - self.sizes["WA"]
        wp, wb = self.sizes["WP"], self.sizes["WB"]
        if width % CHUNK or wb < 16 or wb & (wb - 1):
            raise ValueError(
                f"NedoTritonNetwork: width={width!r}; the Triton network holds a row as two power-of-two parts of at "
                f"least 16 channels ({self.sizes['WA']} + {wb} here) and runs its hidden layers in chunks of {CHUNK}, "
                "so the width must be such a sum and a multiple of the chunk (96 = 64 + 32 and 192 = 128 + 64 are)."
            )
        if tile_rows is None:
            self.tile_rows, warps = tile_rows_for(topology, device, precision, width)
        else:
            self.tile_rows, warps = tile_rows, NUM_WARPS[precision][tile_rows]
        self.num_warps = warps if num_warps is None else num_warps
        self.num_stages = num_stages
        most = max_program_rows(width, device)
        if self.tile_rows > most:
            raise ValueError(
                f"NedoTritonNetwork: tile_rows={self.tile_rows!r} at width {width}; a block program of this width holds "
                f"at most {most} rows, and a larger one exceeds the GPU's shared memory.\n"
                f"Fix: tile_rows=None (the network's choice) or one of {[rows for rows in TILE_ROWS if rows <= most]}."
            )

        host = transposed_weights(checkpoint)
        inp, vp, sp = self.sizes["INP"], self.sizes["VP"], self.sizes["SP"]
        padded = {
            "enc1_wt": (inp, width),
            "dir2_wt": (width, vp),
            "dir2_b": (vp,),
            "sc1_wt": (wp, wp),
            "sc1_b": (wp,),
            "sc2_wt": (wp, sp),
            "sc2_b": (sp,),
        }
        if precision == "tf32":
            host = {name: _round_tf32_host(value) if name.endswith("_wt") else value for name, value in host.items()}
        self.weights = {
            name: torch.from_numpy(_pad(value, padded.get(name, value.shape))).to(device)
            for name, value in host.items()
        }

        start, count, group_ptr = topology.chunks(self.tile_rows)
        self.tile_count = len(start)
        if envs_per_program is None:
            envs_per_program = envs_per_program_for(
                self.tile_count, self.tile_rows, self.n_envs, device, precision, width
            )
        least = min_envs_per_program(self.tile_rows)
        if precision == "fp32" and envs_per_program != least:
            raise ValueError(
                f"NedoTritonNetwork: envs_per_program={envs_per_program!r} with precision='fp32'; IEEE float32 runs "
                f"{'one environment' if least == 1 else f'{least} environments'} per program with tiles of "
                f"{self.tile_rows} rows (the fewest that fill a 16-row product), whose LayerNorm sums follow the "
                "program's layout, so another count would change a row's bits with the batch.\nFix: leave envs_per_program=None, or use precision='tf32'. "
                "Enabling it means giving fp32 the pinned LayerNorm of tf32 first."
            )
        if envs_per_program not in (1, 2, 4, 8) or envs_per_program < least or envs_per_program * self.tile_rows > most:
            raise ValueError(
                f"NedoTritonNetwork: envs_per_program={envs_per_program!r} with tiles of {self.tile_rows} rows; it "
                f"must be 1, 2, 4 or 8, at least {least} (16 rows per program) and with at most {most} rows per "
                f"program at width {width} (a larger program exceeds the GPU's shared memory).\n"
                "Fix: leave envs_per_program=None to take the GPU's table."
            )
        self.envs_per_program = envs_per_program
        #: Environments per encoder program: the fewest that fill a product, whatever the batch.
        self.encode_envs_per_program = least

        def tensor(values, dtype):
            values = np.asarray(values)
            return torch.from_numpy(values if len(values) else np.zeros(1, dtype=values.dtype)).to(device, dtype)

        self.graph = {
            "pool_nodes": tensor(topology.pool_nodes, torch.int32),
            "tile_start": tensor(start, torch.int32),
            "tile_count": tensor(count, torch.int32),
            "group_tile_ptr": tensor(group_ptr, torch.int32),
            "source": tensor(topology.source, torch.int32),
            "row_ptr": tensor(topology.row_ptr, torch.int32),
            "inv_degree": tensor(topology.inv_degree, torch.float32),
            "inv_group_size": tensor(topology.inv_group_size, torch.float32),
        }
        nodes, envs = max(topology.node_count, 1), self.n_envs
        self.hidden = torch.zeros((nodes, envs, width), dtype=torch.float32, device=device)
        self.normed = torch.zeros_like(self.hidden)
        self.partial = torch.zeros((max(self.tile_count, 1), envs, wp), dtype=torch.float32, device=device)

    def forward(
        self,
        features: torch.Tensor,
        log_scale: torch.Tensor,
        direction: torch.Tensor | None = None,
        new_log_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(direction (N, B, V), new_log_scale (G, B, S))`` from ``features`` (N, B, IN) and ``log_scale``
        (G, B, S); contiguous float32 CUDA tensors. Pass ``direction`` and ``new_log_scale`` to write in place.
        """
        top, s, g, w = self.topology, self.sizes, self.graph, self.weights
        envs = self.n_envs
        expected = {"features": (top.node_count, envs, s["IN"]), "log_scale": (top.group_count, envs, s["S"])}
        for name, value in (("features", features), ("log_scale", log_scale)):
            if tuple(value.shape) != expected[name] or value.dtype != torch.float32 or not value.is_contiguous():
                raise ValueError(
                    f"NedoTritonNetwork.forward: {name} is {value.dtype} of shape {tuple(value.shape)} "
                    f"(contiguous: {value.is_contiguous()}); expected contiguous float32 of shape {expected[name]} "
                    "(nodes or groups, environments, channels)."
                )
        if direction is None:
            direction = torch.empty((top.node_count, envs, s["V"]), dtype=torch.float32, device=self.device)
        if new_log_scale is None:
            new_log_scale = torch.empty_like(log_scale)
        if top.node_count == 0:
            new_log_scale.copy_(log_scale)
            return direction, new_log_scale
        precision = PRECISIONS[self.precision]
        grid = (self.tile_count, triton.cdiv(envs, self.envs_per_program))
        common = {
            "TN": self.tile_rows,
            "E": self.envs_per_program,
            "BC": CHUNK,
            "PRECISION": precision,
            "EPS": LAYER_NORM_EPS,
            "num_warps": self.num_warps,
            "num_stages": self.num_stages,
            "enable_fp_fusion": True,
        }
        _encode[(self.tile_count, triton.cdiv(envs, self.encode_envs_per_program))](
            features,
            self.hidden,
            self.normed,
            g["pool_nodes"],
            g["tile_start"],
            g["tile_count"],
            w["enc1_wt"],
            w["enc1_b"],
            w["enc2_wt"],
            w["enc2_b"],
            w["norm1_g"],
            w["norm1_b"],
            envs,
            IN=s["IN"],
            INP=s["INP"],
            W=s["W"],
            WA=s["WA"],
            WB=s["WB"],
            **{**common, "E": self.encode_envs_per_program},
        )
        _block[grid](
            self.hidden,
            self.normed,
            direction,
            self.partial,
            g["pool_nodes"],
            g["tile_start"],
            g["tile_count"],
            g["source"],
            g["row_ptr"],
            g["inv_degree"],
            w["proj_wt"],
            w["proj_b"],
            w["norm2_g"],
            w["norm2_b"],
            w["mlp1_wt"],
            w["mlp1_b"],
            w["mlp2_wt"],
            w["mlp2_b"],
            w["out_g"],
            w["out_b"],
            w["dir1_wt"],
            w["dir1_b"],
            w["dir2_wt"],
            w["dir2_b"],
            envs,
            W=s["W"],
            WA=s["WA"],
            WB=s["WB"],
            WP=s["WP"],
            V=s["V"],
            VP=s["VP"],
            DEGREE=max(top.max_degree, 1),
            **common,
        )
        _finish[(top.group_count, envs)](
            self.partial,
            log_scale,
            new_log_scale,
            g["group_tile_ptr"],
            g["inv_group_size"],
            w["sc1_wt"],
            w["sc1_b"],
            w["sc2_wt"],
            w["sc2_b"],
            envs,
            WP=s["WP"],
            S=s["S"],
            SP=s["SP"],
            BLOCK=POOL_BLOCK if s["WP"] <= FINISH_WIDTH else POOL_BLOCK * FINISH_WIDTH // s["WP"],
            SC=s["WP"] if s["WP"] <= FINISH_WIDTH else CHUNK,
            LOG_RECIPROCAL=s["LOG_RECIPROCAL"],
            num_warps=4,
            enable_fp_fusion=True,
        )
        return direction, new_log_scale
