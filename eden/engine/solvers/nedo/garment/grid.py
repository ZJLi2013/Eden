# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden from zhojyu/nedo 7fdfb8c.
"""Build the garment counting grid and resolve broad-phase candidates.

Faces and edges share a prefix scan. Each half contains the fine cells followed
by 16³ overflow cells, with cloth before body within each tier. The CUDA query
uses the same order to visit each undirected edge pair once.
"""

import quadrants as qd

from eden.engine.solvers.nedo.collision.colliders import func_triangle_closest_point
from eden.engine.solvers.nedo.collision.self_contact import func_closest_point_edge_edge
from eden.engine.solvers.nedo.garment.contact import _bucket_index, _reserve_slot
from eden.engine.solvers.nedo.garment.kernels import IntArray, M, V

Meta = qd.types.ndarray(dtype=qd.types.vector(4, qd.i32), ndim=1)
Boxes = qd.types.ndarray(dtype=qd.types.vector(3, qd.f32), ndim=2)


@qd.func
def _inverse_cell(radius, bound, ee):
    inv = 1.0 / ((radius + (bound if ee else 0.5 * bound)) * 0.675 * 1.001 + 1.0e-6)
    # X is contiguous in the hash. Halving its cell width reduces false
    # candidates without increasing the number of YZ strips. Match grid.cu.
    return qd.Vector([inv * 2.0, inv, inv])


@qd.func
def _insert(i, center, inv, side, start, counts: qd.template(), slots: qd.template()):
    cell = qd.floor(center * inv, qd.i32) & (side - 1)
    key = start + (cell[2] * side + cell[1]) * side + cell[0]
    slots[i, 0] = key
    slots[i, 1] = qd.atomic_add(counts[key], 1)


@qd.kernel
def count(
    size: qd.template(),
    x: V,
    prim: Meta,
    nf: qd.i32,
    nb: qd.i32,
    side: qd.template(),
    radius: qd.f32,
    f_thr: qd.f32,
    e_thr: qd.f32,
    f_split: qd.i32,
    e_split: qd.i32,
    bounds: Boxes,
    counts: IntArray,
    slots: M,
    large: IntArray,
    stats: IntArray,
):
    # Pad each group to full warps so only one lane per warp updates the maximum.
    for tid in range(size):
        face_threads = (nf + 31) & ~31
        ee = qd.i32(tid >= face_threads)
        i = tid - ee * (face_threads - nf)
        extent = 0.0
        if i < (prim.shape[0] if ee else nf):
            p = prim[i]
            a, b, c = x[p[0]], x[p[1]], x[p[2]]
            lo, hi = qd.min(a, b, c), qd.max(a, b, c)
            bounds[i, 0], bounds[i, 1] = lo, hi
            extent = (hi - lo).max()
            threshold = e_thr if ee else f_thr
            if extent <= threshold:
                split = e_split if ee else f_split
                start = ee * nb + (side**3 if split >= 0 and p[3] >= split else 0)
                _insert(i, (lo + hi) * 0.5, _inverse_cell(radius, threshold, ee), side, start, counts, slots)
            else:
                # Overflow lists grow from opposite ends of the shared array.
                j = qd.atomic_add(stats[6 + ee], 1)
                large[prim.shape[0] - 1 - j if ee else j] = i
        for k in qd.static(range(5)):
            extent = qd.max(extent, qd.simt.warp.shfl_down_f32(qd.u32(0xFFFFFFFF), extent, 16 >> k))
        if tid & 31 == 0:
            qd.atomic_max(stats[ee], qd.bit_cast(extent, qd.i32))


@qd.kernel
def count_large(
    size: qd.template(),
    large: IntArray,
    stats: IntArray,
    nf: qd.i32,
    nb: qd.i32,
    radius: qd.f32,
    f_split: qd.i32,
    e_split: qd.i32,
    bounds: Boxes,
    counts: IntArray,
    slots: M,
):
    for tid in range(size):
        j = tid
        while j < stats[6] + stats[7]:
            ee = qd.cast(j >= stats[6], qd.i32)
            i = large[large.shape[0] - 1 - (j - stats[6]) if ee else j]
            split = e_split if ee else f_split
            body = split >= 0 and i - ee * nf >= split
            start = (1 + ee) * nb - (8192 if split >= 0 and not body else 4096)
            center = (bounds[i, 0] + bounds[i, 1]) * 0.5
            _insert(i, center, _inverse_cell(radius, qd.bit_cast(stats[ee], qd.f32), ee), 16, start, counts, slots)
            j += size


@qd.kernel
def scatter(
    size: qd.template(),
    offsets: IntArray,
    slots: M,
    prim: Meta,
    bounds: Boxes,
    meta: Meta,
    x_bounds: qd.types.ndarray(dtype=qd.types.vector(2, qd.f32), ndim=1),
    yz_bounds: qd.types.ndarray(dtype=qd.types.vector(4, qd.f32), ndim=1),
):
    for i in range(size):
        j = offsets[slots[i, 0]] + slots[i, 1]
        meta[j] = prim[i]
        lo, hi = bounds[i, 0], bounds[i, 1]
        x_bounds[j] = qd.Vector([lo[0], hi[0]])
        yz_bounds[j] = qd.Vector([lo[1], hi[1], lo[2], hi[2]])


@qd.kernel
def narrow(
    size: qd.template(),
    ee: qd.template(),
    x: V,
    meta: Meta,
    rows: IntArray,
    targets: IntArray,
    stats: IntArray,
    sources: IntArray,
    destinations: IntArray,
    radius: qd.f32,
    epsilon: qd.f32,
):
    qd.loop_config(block_dim=256)
    for tid in range(size):
        hist = qd.simt.block.SharedArray((16,), qd.i32)
        thread = tid & 255
        if thread < 16:
            hist[thread] = 0
        qd.simt.block.sync()
        lane = tid & 31
        n = qd.min(stats[2 + ee], rows.shape[0])
        # Each warp owns consecutive chunks. Keep all lanes active for the final ballot.
        chunks = (n + size - 1) // size
        start = (tid - lane) * chunks
        for chunk in range(chunks):
            i = start + chunk * 32 + lane
            src, dst, ok, bucket = 0, 0, 0, 0
            if i < n:
                row, p = rows[i], meta[targets[i]]
                dst = p[3]
                c, d = x[p[0]], x[p[1]]
                dist = 0.0
                if qd.static(ee):
                    q = meta[row]
                    a, b = x[q[0]], x[q[1]]
                    src, dst = qd.min(q[3], dst), qd.max(q[3], dst)
                    s, t, _ = func_closest_point_edge_edge(a, b, c, d, epsilon)
                    # Subtract the origins first to retain precision at the cutoff.
                    dist = ((c - a) - s * (b - a) + t * (d - c)).norm()
                    ok = qd.i32(dist < radius)
                    # Inclusion uses the endpoint fallback. DAT needs a geometric lower bound.
                    if ok and qd.min((a - b).norm_sqr(), (c - d).norm_sqr()) <= epsilon:
                        _, _, actual = func_closest_point_edge_edge(a, b, c, d, 1.0e-24)
                        dist = qd.min(dist, actual)
                else:
                    src = row
                    closest, _ = func_triangle_closest_point(c, d, x[p[2]], x[row])
                    dist = (x[row] - closest).norm()
                    ok = qd.i32(dist < radius)
                if ok:
                    bucket = _bucket_index(dist - 2.0e-5, radius * 1.002)
            slot = _reserve_slot(ok, lane, stats, 4 + ee)
            if ok and slot < sources.shape[0]:
                sources[slot] = src
                destinations[slot] = dst | (bucket << 28)
                qd.atomic_add(hist[bucket], 1)
        qd.simt.block.sync()
        if thread < 16:
            qd.atomic_add(stats[8 + 16 * ee + thread], hist[thread])
