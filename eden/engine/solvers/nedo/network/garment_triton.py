# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c.
"""Fused 4-stage Triton inference pipeline for the width-96 garment network.

Pipeline per solver iteration (batch size 1):
1. fused_reduce: mask pinned gradients and compute partial peak/square statistics for free-vertex RMS.
2. fused_encode: build normalized 9-channel node features, run input_encoder (9->96->96) + norm1.
3. fused_update: gather neighbor mean, run graph block (projection + norm2 + 96->384->96 GELU MLP)
                 + output_norm, accumulate fixed-point mean pool, and compute direction head.
4. fused_finish: run scale_head on pooled features, update log_scale, and scale direction -> update.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from eden.engine.solvers.nedo.network.common import LAYER_NORM_EPS
from eden.engine.solvers.nedo.network.garment import History
from eden.engine.solvers.nedo.network.triton import _layer_norm_free, _linear, _mlp, _normalize, _weights

WIDTH = 96
BLOCK = 64
FINISH_ROWS = 1024
TINY = tl.constexpr(1.1754943508222875e-38)
POOL_SCALE = tl.constexpr(4294967296.0)  # 2**32 fixed-point for deterministic atomic_add
MIN_LOG_SCALE = tl.constexpr(-20.0)


@triton.jit
def _silu(x):
    # Preserve the released garment model’s multiply-by-reciprocal rounding.
    return x * tl.sigmoid(x)


@triton.jit
def fused_reduce(G, PIN, RAW, STAT, POOL, N, PARTS: tl.constexpr, ROWS: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 4)
    valid = rows < N
    mask = valid[:, None] & (col < 3)[None, :]
    at = rows[:, None] * 3 + col[None, :]
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    raw = tl.where(free[:, None], tl.load(G + at, mask, 0.0), 0.0)
    tl.store(RAW + at, raw, mask)
    peak = tl.max(tl.max(tl.abs(raw), 1), 0)
    scaled = raw / tl.where(peak > 0, peak, 1.0)
    tl.store(STAT + pid, peak)
    tl.store(STAT + PARTS + pid, tl.sum(tl.sum(scaled * scaled, 1), 0))
    tl.store(STAT + 2 * PARTS + pid, tl.sum(free.to(tl.float32), 0))
    if pid == 0:
        tl.store(POOL + tl.arange(0, 128), tl.zeros((128,), tl.int64))


@triton.jit
def fused_encode(
    RAW,
    LG,
    LU,
    LS,
    PIN,
    STAT,
    W1,
    B1,
    W2,
    B2,
    GAMMA,
    BETA,
    H0,
    V,
    N,
    NPARTS,
    PARTS: tl.constexpr,
    BM: tl.constexpr,
    EPS: tl.constexpr,
):
    part = tl.arange(0, PARTS)
    peaks = tl.load(STAT + part, part < NPARTS, 0.0)
    squares = tl.load(STAT + PARTS + part, part < NPARTS, 0.0)
    free = tl.load(STAT + 2 * PARTS + part, part < NPARTS, 0.0)
    peak = tl.max(peaks, 0)
    ratio = peaks / tl.where(peak > 0, peak, 1.0)
    mean_square = tl.sum(squares * ratio * ratio, 0) / tl.maximum(3.0 * tl.sum(free, 0), 1.0)
    rms = tl.maximum(peak * tl.sqrt(tl.maximum(mean_square, TINY)), TINY)

    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.arange(0, 16)
    valid = (rows < N)[:, None]
    at = rows[:, None] * 3 + col[None, :]
    is_update = (col >= 6) & (col < 9)
    x = tl.load(RAW + at, valid & (col < 3)[None, :], 0.0)
    x += tl.load(LG + at - 3, valid & ((col >= 3) & (col < 6))[None, :], 0.0)
    x += tl.load(LU + at - 6, valid & is_update[None, :], 0.0)
    pinned = tl.load(PIN + rows, rows < N, 1) != 0
    x = tl.where(pinned[:, None] & (col >= 3)[None, :], 0.0, x)
    step = tl.maximum(tl.exp(tl.load(LS + col - 6, is_update, 0.0)), TINY)
    x = x / tl.where(col < 6, rms, step)[None, :]
    dtype = W1.dtype.element_ty
    f = (10.0 * libdevice.tanh(x * 0.1)).to(dtype)

    w = _weights(W1, 0, 16, 0, 64, 96)
    xa = _silu(tl.dot(f, w, out_dtype=tl.float32) + tl.load(B1 + tl.arange(0, 64))[None, :]).to(dtype)
    w = _weights(W1, 0, 16, 64, 32, 96)
    xb = _silu(tl.dot(f, w, out_dtype=tl.float32) + tl.load(B1 + 64 + tl.arange(0, 32))[None, :]).to(dtype)
    ha = _linear(xa, xb, W2, B2, 0, 96, 64, "fp16")
    hb = _linear(xa, xb, W2, B2, 64, 96, 32, "fp16")
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    tl.store(H0 + rows[:, None] * 96 + ca[None, :], ha.to(H0.dtype.element_ty))
    tl.store(H0 + rows[:, None] * 96 + cb[None, :], hb.to(H0.dtype.element_ty))
    ha, hb = _layer_norm_free(ha, hb, GAMMA, BETA, ca, cb, 96, EPS)
    tl.store(V + rows[:, None] * 96 + ca[None, :], ha.to(V.dtype.element_ty))
    tl.store(V + rows[:, None] * 96 + cb[None, :], hb.to(V.dtype.element_ty))


@triton.jit
def fused_update(
    V,
    NEIGHBORS,
    BLOCK_DEGREE,
    INV_DEGREE,
    H0,
    P,
    BP,
    W3,
    B3,
    W4,
    B4,
    D1,
    BD1,
    D2,
    BD2,
    POOL,
    DIRECTION,
    N,
    PADDED: tl.constexpr,
    BM: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    dtype = W3.dtype.element_ty

    ma = tl.zeros((BM, 64), tl.float32)
    mb = tl.zeros((BM, 32), tl.float32)
    deg_limit = tl.load(BLOCK_DEGREE + pid)
    for slot in range(deg_limit):
        source = tl.load(NEIGHBORS + slot * PADDED + rows)
        ma += tl.load(V + source[:, None] * 96 + ca[None, :]).to(tl.float32)
        mb += tl.load(V + source[:, None] * 96 + cb[None, :]).to(tl.float32)
    inverse = tl.load(INV_DEGREE + rows)[:, None]
    ma *= inverse
    mb *= inverse
    ra = tl.load(H0 + rows[:, None] * 96 + ca[None, :]).to(tl.float32)
    rb = tl.load(H0 + rows[:, None] * 96 + cb[None, :]).to(tl.float32)
    pa = ma.to(dtype)
    pb = mb.to(dtype)
    ra += _linear(pa, pb, P, BP, 0, 96, 64, "fp16")
    rb += _linear(pa, pb, P, BP, 64, 96, 32, "fp16")
    xa, xb = _normalize(ra, rb, 96, EPS)
    ha, hb = _mlp(xa.to(dtype), xb.to(dtype), W3, B3, W4, 64, "fp16")
    ha += tl.load(B4 + ca)[None, :] + ra
    hb += tl.load(B4 + cb)[None, :] + rb

    ha, hb = _normalize(ha, hb, 96, EPS)
    keep = (rows < N)[:, None]
    # Only the following kernel reads the pool. The launch boundary orders those reads.
    tl.atomic_add(POOL + ca, (tl.sum(tl.where(keep, ha, 0.0), 0) * POOL_SCALE).to(tl.int64), sem="relaxed")
    tl.atomic_add(POOL + cb, (tl.sum(tl.where(keep, hb, 0.0), 0) * POOL_SCALE).to(tl.int64), sem="relaxed")
    xa = ha.to(dtype)
    xb = hb.to(dtype)
    ua = _silu(_linear(xa, xb, D1, BD1, 0, 96, 64, "fp16")).to(dtype)
    ub = _silu(_linear(xa, xb, D1, BD1, 64, 96, 32, "fp16")).to(dtype)
    direction = libdevice.tanh(_linear(ua, ub, D2, BD2, 0, 16, 16, "fp16"))
    dcol = tl.arange(0, 16)
    tl.store(DIRECTION + rows[:, None] * 4 + dcol[None, :], direction, mask=(dcol < 4)[None, :])


@triton.jit
def fused_finish(POOL, DIRECTION, LS, S1, BS1, S2, BS2, UPDATE, LS_NEW, N, ROWS: tl.constexpr):
    k = tl.arange(0, 128)
    pooled = tl.load(POOL + k).to(tl.float32) * (1.0 / POOL_SCALE) / N
    y = _silu(tl.sum(pooled[:, None] * tl.load(S1 + k[:, None] * 128 + k[None, :]), 0) + tl.load(BS1 + k))
    col = tl.arange(0, 4)
    z = tl.sum(y[:, None] * tl.load(S2 + k[:, None] * 4 + col[None, :]), 0) + tl.load(BS2 + col)
    log_scale = tl.maximum(tl.load(LS + col, col < 3, 0.0) + (2.0 * libdevice.tanh(z * 0.5) - 1.0), MIN_LOG_SCALE)
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(LS_NEW + col, log_scale, col < 3)
    rows = pid * ROWS + tl.arange(0, ROWS)
    mask = (rows < N)[:, None] & (col < 3)[None, :]
    direction = tl.load(DIRECTION + rows[:, None] * 4 + col[None, :], mask, 0.0)
    tl.store(UPDATE + rows[:, None] * 3 + col[None, :], tl.exp(log_scale)[None, :] * direction, mask)


class FusedOptimizer:
    """Fused FP16 Triton inference kernel for the width-96 garment network."""

    def __init__(self, weights, graph):
        vertices = graph.row_ptr.numel() - 1
        device = graph.row_ptr.device
        self.vertices = vertices
        padded = triton.cdiv(vertices, BLOCK) * BLOCK

        self.weights = weights
        self.padded = padded
        counts = graph.row_ptr[1:] - graph.row_ptr[:-1]
        degree = max(int(counts.max()), 1)
        # Coalesced SoA neighbor table (degree, padded) + per-block max degree to skip padded slots.
        self.neighbors = torch.full((degree, padded), padded, dtype=torch.int32, device=device)
        rows = torch.repeat_interleave(torch.arange(vertices, device=device), counts)
        slots = torch.arange(len(rows), device=device) - graph.row_ptr[rows]
        self.neighbors[slots, rows] = graph.neighbors.to(torch.int32)
        padded_counts = torch.zeros(padded, dtype=torch.int32, device=device)
        padded_counts[:vertices] = counts.to(torch.int32)
        self.block_degree = padded_counts.view(-1, BLOCK).amax(dim=1).clamp_min(1).contiguous()
        self.inverse_degree = torch.ones(padded, device=device)
        self.inverse_degree[:vertices] = 1 / counts.clamp_min(1)

        self.stat_rows = max(64, triton.next_power_of_2(triton.cdiv(vertices, 256)))
        self.parts = triton.cdiv(vertices, self.stat_rows)
        self.parts_padded = triton.next_power_of_2(self.parts)
        self.stat = torch.zeros(3 * self.parts_padded, device=device)
        self.h0 = torch.zeros(padded, WIDTH, dtype=torch.float16, device=device)
        # Extra zero row at index `padded` acts as a sentinel for padded neighbor slots.
        self.v = torch.zeros(padded + 1, WIDTH, dtype=torch.float16, device=device)
        self.pool = torch.zeros(128, dtype=torch.int64, device=device)
        self.direction = torch.zeros(padded, 4, device=device)

    def __call__(self, *, gradient, history, pinned):
        if gradient.shape[0] != 1:
            raise ValueError(f"fused inference requires batch size 1, got {gradient.shape[0]}")
        w = self.weights
        n = self.vertices
        raw = torch.empty_like(gradient)
        update = torch.empty_like(gradient)
        log_scale = torch.empty_like(history.log_scale)
        pinned_u8 = pinned.view(torch.uint8)
        fused_reduce[(self.parts,)](
            gradient, pinned_u8, raw, self.stat, self.pool, n, self.parts_padded, self.stat_rows, num_warps=4
        )
        fused_encode[(triton.cdiv(n, BLOCK),)](
            raw,
            history.last_gradient,
            history.last_update,
            history.log_scale,
            pinned_u8,
            self.stat,
            w["enc1_wt"],
            w["enc1_b"],
            w["enc2_wt"],
            w["enc2_b"],
            w["norm1_g"],
            w["norm1_b"],
            self.h0,
            self.v,
            n,
            self.parts,
            self.parts_padded,
            BLOCK,
            LAYER_NORM_EPS,
            num_warps=4,
            num_stages=1,
        )
        fused_update[(triton.cdiv(n, BLOCK),)](
            self.v,
            self.neighbors,
            self.block_degree,
            self.inverse_degree,
            self.h0,
            w["proj_wt"],
            w["proj_b"],
            w["mlp1_wt"],
            w["mlp1_b"],
            w["mlp2_wt"],
            w["mlp2_b"],
            w["dir1_wt"],
            w["dir1_b"],
            w["dir2_wt"],
            w["dir2_b"],
            self.pool,
            self.direction,
            n,
            self.padded,
            BLOCK,
            LAYER_NORM_EPS,
            num_warps=4,
            num_stages=3,
        )
        fused_finish[(triton.cdiv(n, FINISH_ROWS),)](
            self.pool,
            self.direction,
            history.log_scale,
            w["sc1_wt"],
            w["sc1_b"],
            w["sc2_wt"],
            w["sc2_b"],
            update,
            log_scale,
            n,
            FINISH_ROWS,
            num_warps=4,
        )
        return update, History(raw, update, log_scale)
