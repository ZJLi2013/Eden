# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden from zhojyu/nedo 7fdfb8c.
"""Quadrants operators on the recorded garment graph's packed arrays."""

import quadrants as qd
from genesis.utils.geom import qd_normalize

Long = qd.types.ndarray(dtype=qd.i64, ndim=1)
V = qd.types.ndarray(dtype=qd.types.vector(3, qd.f32), ndim=1)
Planes = qd.types.ndarray(dtype=qd.types.vector(3, qd.f32), ndim=2)
IntArray = qd.types.ndarray(dtype=qd.i32, ndim=1)
F = qd.types.ndarray(dtype=qd.f32, ndim=1)
M = qd.types.ndarray(dtype=qd.i32, ndim=2)
D = qd.types.ndarray(dtype=qd.f32, ndim=3)
B = qd.types.ndarray(dtype=qd.f32, ndim=2)


@qd.kernel
def predict(
    size: qd.template(),
    x: V,
    v: V,
    prev: V,
    scale: qd.f32,
    dt: qd.f32,
    g: qd.f32,
    mode: qd.i32,
    inertia: V,
    target: V,
    neighbors: Long,
    row_ptr: Long,
    rest: V,
    mass: F,
    stretch: qd.template(),
):
    for i in range(size):
        p = x[i] + scale * v[i]
        inertia[i] = p
        if mode == 2:
            p[1] -= g
        elif mode == 1:
            p[1] -= qd.min(g, qd.max(0.0, (prev[i][1] - v[i][1]) * dt))
        if qd.static(stretch > 0.0):
            # One Jacobi sweep from the last accepted state. The graph already
            # contains both orientations of each edge and a zero-length self loop.
            correction = qd.Vector.zero(qd.f32, 3)
            count = 0
            for k in range(qd.cast(row_ptr[i], qd.i32), qd.cast(row_ptr[i + 1], qd.i32)):
                j = qd.cast(neighbors[k], qd.i32)
                d = x[j] - x[i]
                length2 = d.dot(d)
                limit2 = (rest[j] - rest[i]).norm_sqr() * (stretch * stretch)
                if length2 > limit2:
                    count += 1
                    correction += (1.0 - qd.sqrt(limit2 / length2)) * mass[j] / (mass[i] + mass[j]) * d
            p += correction / qd.max(count, 1)
        target[i] = p


@qd.kernel
def propose(
    size: qd.template(),
    x: V,
    candidate: V,
    update: V,
    out: V,
    neighbors: Long,
    row_ptr: Long,
    rest: V,
    mass: F,
    status: IntArray,
    points: Planes,
    normals: Planes,
    relaxation: qd.f32,
):
    """Stabilize overstretched edges and body crossings before the last DAT projection."""
    for i in range(size):
        p = candidate[i] + update[i]
        if status[0] + 1 == status[2]:
            correction = qd.Vector.zero(qd.f32, 3)
            count = 0
            for k in range(qd.cast(row_ptr[i], qd.i32), qd.cast(row_ptr[i + 1], qd.i32)):
                j = qd.cast(neighbors[k], qd.i32)
                d = x[j] - x[i]
                length2 = d.dot(d)
                limit2 = 4.0 * (rest[j] - rest[i]).norm_sqr()
                if length2 > limit2:
                    delta = (candidate[j] + update[j] - x[j]) - (p - x[i])
                    # Bias the relative velocity back toward the strain limit
                    # without slowing edges that already recover faster.
                    weight = delta.dot(d) / length2 + relaxation * (1.0 - qd.sqrt(limit2 / length2))
                    if weight > 0.0:
                        correction += weight * mass[j] / (mass[i] + mass[j]) * d
                        count += 1
            p += correction / qd.max(count, 1)
            # A deep crossing can persist after the soft penalty iterations.
            # Use the same moving contact planes, then let DAT limit the move.
            for c in range(points.shape[1]):
                n = normals[i, c]
                gap = (p - points[i, c]).dot(n)
                if gap < 0.0:
                    p -= gap * n
        out[i] = p


@qd.kernel
def finish(
    size: qd.template(), x: V, old: V, vel: V, prev: V, status: IntArray, flag: IntArray, dt: qd.f32, limit: qd.i32
):
    for i in range(size):
        if flag[0] != 0 and status[0] == limit and status[1] == 0:
            if i < vel.shape[0]:
                prev[i] = vel[i]
                vel[i] = (x[i] - old[i]) / dt
            old[i] = x[i]


@qd.kernel
def spring(size: qd.template(), x: V, target: V, grad: V, n: qd.i32, k: qd.f32):
    for i in range(size):
        grad[n + i] = k * (x[n + i] - target[i])


@qd.kernel
def animate(size: qd.template(), x: V, old: V, new: V, pred: V, n: qd.i32):
    for i in range(size):
        pred[n + i] = x[n + i] + (new[i] - old[i])


@qd.kernel
def update(size: qd.template(), x: V, cloth: V, body: V, out: V, n: qd.i32):
    for i in range(size):
        if i < n:
            out[i] = x[i] + cloth[i]
        else:
            out[i] = x[i] + body[i - n]


@qd.kernel
def rest(size: qd.template(), x: V, faces: M, dm: D, area: F):
    for i in range(size):
        p = x[faces[i, 0]]
        a = x[faces[i, 1]] - p
        b = x[faces[i, 2]] - p
        length = qd.max(a.norm(), 1e-8)
        u = a / length
        normal = a.cross(b)
        twice = qd.max(normal.norm(), 1e-12)
        v = (normal / twice).cross(u)
        height = qd.max(b.dot(v), 1e-8)
        dm[i, 0, 0] = 1.0 / length
        dm[i, 0, 1] = -b.dot(u) / (length * height)
        dm[i, 1, 0] = 0.0
        dm[i, 1, 1] = 1.0 / height
        area[i] = 0.5 * twice


@qd.kernel
def attach(size: qd.template(), x: V, ids: M, bary: B, offset: V, out: V, n: qd.i32):
    for i in range(size):
        a = x[n + ids[i, 0]]
        b = x[n + ids[i, 1]]
        c = x[n + ids[i, 2]]
        first = qd_normalize(b - a, 1.0e-12)
        normal = qd_normalize(first.cross(c - a), 1.0e-12)
        second = normal.cross(first)
        d = offset[i]
        out[i] = bary[i, 0] * a + bary[i, 1] * b + bary[i, 2] * c + d[0] * first + d[1] * second + d[2] * normal


@qd.kernel
def project(
    size: qd.template(),
    ref: V,
    x: V,
    delta: V,
    f: F,
    r: qd.f32,
    out: V,
    threshold: qd.f32,
    start: qd.i32,
    refresh: IntArray,
    stats: IntArray,
):
    for i in range(size):
        if i == 0:
            for j in qd.static(range(12)):
                val = qd.static(2139095040 if 3 <= j < 6 else (-2139095041 if 6 <= j < 9 else 0))
                stats[j] = val
        p = x[i]
        d = delta[i] * f[i]
        offset = p - ref[i]
        a = d.dot(d)
        b = 2.0 * offset.dot(d)
        c = offset.dot(offset) - r * r
        t = 1.0
        if (offset + d).norm() > r and a > 0.0:
            disc = qd.sqrt(qd.max(b * b - 4.0 * a * c, 0.0))
            if b >= 0.0:
                t = -2.0 * c / qd.max(b + disc, 1e-30)
            else:
                t = (-b + disc) / qd.max(2.0 * a, 1e-30)
            t = qd.min(1.0, qd.max(0.0, t))
        y = p + d * t
        out[i] = y
        if t < 1.0 or (y - ref[i]).norm() >= threshold:
            qd.atomic_max(refresh[0], 1)
        if start >= 0 and i >= start and (y != p).any():
            qd.atomic_max(refresh[1], 1)


@qd.func
def normal_derivative(n, length, g):
    return (g - n * n.dot(g)) / length


@qd.func
def _add_gradient(grad: qd.template(), vertex, value):
    # Faces, hinges and seams share vertices. Vector += can lose contributions on CUDA.
    for axis in qd.static(range(3)):
        qd.atomic_add(grad[vertex][axis], value[axis])


@qd.kernel
def elastic(
    size: qd.template(),
    x: V,
    faces: M,
    dm: D,
    area: F,
    hinges: M,
    weight: F,
    mu: qd.f32,
    bulk: qd.f32,
    slope: qd.f32,
    grad: V,
):
    for row in range(size):
        if row < faces.shape[0]:
            i, j, k = faces[row, 0], faces[row, 1], faces[row, 2]
            a, b = x[j] - x[i], x[k] - x[i]
            u = dm[row, 0, 0] * a + dm[row, 1, 0] * b
            v = dm[row, 0, 1] * a + dm[row, 1, 1] * b
            cross = u.cross(v)
            det = cross.dot(cross)
            ratio = qd.sqrt(qd.max(det, 1e-20))
            deriv = (bulk * (ratio - 1.0) - mu) / (2.0 * ratio)
            if det < 1e-20:
                deriv = slope
            p = area[row] * (mu * u + 2.0 * deriv * v.cross(cross))
            q = area[row] * (mu * v + 2.0 * deriv * cross.cross(u))
            g = p * dm[row, 0, 0] + q * dm[row, 0, 1]
            h = p * dm[row, 1, 0] + q * dm[row, 1, 1]
            _add_gradient(grad, i, -g - h)
            _add_gradient(grad, j, g)
            _add_gradient(grad, k, h)
        if row < hinges.shape[0]:
            i, j, k, fourth = hinges[row, 0], hinges[row, 1], hinges[row, 2], hinges[row, 3]
            a, b, c, d = x[k] - x[i], x[fourth] - x[i], x[fourth] - x[j], x[k] - x[j]
            first, second, edge = a.cross(b), c.cross(d), x[fourth] - x[k]
            al, bl, el = first.norm(), second.norm(), edge.norm()
            if al >= 1e-6 and bl >= 1e-6 and el >= 1e-6:
                u, v, t = first / al, second / bl, edge / el
                cross = u.cross(v)
                co, si = u.dot(v), t.dot(cross)
                scale = weight[row] * qd.atan2(si, co) / (co * co + si * si)
                dc, ds = -si * scale, co * scale
                g = normal_derivative(u, al, dc * v + ds * v.cross(t))
                h = normal_derivative(v, bl, dc * u + ds * t.cross(u))
                ge = normal_derivative(t, el, ds * cross)
                ga, gb, gc, gd = b.cross(g), g.cross(a), d.cross(h), h.cross(c)
                _add_gradient(grad, i, -ga - gb)
                _add_gradient(grad, j, -gc - gd)
                _add_gradient(grad, k, ga + gd - ge)
                _add_gradient(grad, fourth, gb + gc + ge)


@qd.kernel
def accept(
    size: qd.template(),
    old: V,
    new: V,
    gradient: V,
    scale: V,
    x: V,
    last: V,
    delta: V,
    log: V,
    status: IntArray,
    cond: IntArray,
    refresh: IntArray,
    limit: qd.f32,
):
    for i in range(size):
        delta[i] = new[i] - old[i]
        last[i] = gradient[i]
        x[i] = new[i]
        if i < log.shape[0]:
            log[i] = qd.min(scale[i], limit)
        if i == 0:
            step = status[0] + 1
            status[0] = step
            status[1] = refresh[0]
            cond[0] = qd.cast(step < status[2] and refresh[0] == 0, qd.i32)


@qd.kernel
def joint(
    size: qd.template(),
    x: V,
    y: V,
    cg: V,
    cs: V,
    bg: V,
    bs: V,
    clg: V,
    clu: V,
    cls: V,
    blg: V,
    blu: V,
    bls: V,
    status: IntArray,
    refresh: IntArray,
    interval: qd.i32,
    n: qd.i32,
    limit: qd.f32,
):
    for i in range(size):
        d = y[i] - x[i]
        x[i] = y[i]
        if i < n:
            clu[i] = d
            clg[i] = cg[i]
        else:
            blu[i - n] = d
            blg[i - n] = bg[i - n]
        if i == 0:
            cls[0] = qd.min(cs[0], limit)
            bls[0] = qd.min(bs[0], limit)
            status[0] = status[0] + 1
            if interval > 0:
                age = status[8] + 1
                status[8] = age
                if age >= interval:
                    refresh[0] = 1


LongRows = qd.types.ndarray(dtype=qd.i64, ndim=2)


@qd.kernel
def vertex(
    size: qd.template(),
    x: V,
    inertia: V,
    prev: V,
    mass: F,
    dt: qd.f32,
    gravity: qd.f32,
    points: Planes,
    motion: Planes,
    normals: Planes,
    radius: qd.f32,
    k: qd.f32,
    mu: qd.f32,
    eps: qd.f32,
    grad: V,
    stats: IntArray,
):
    for i in range(size):
        if i == 0 and stats.shape[0] >= 11:
            for j in qd.static(range(11)):
                val = qd.static(2139095040 if 2 <= j < 5 else (-2139095041 if 5 <= j < 8 else 0))
                stats[j] = val
        total = mass[i] * (x[i] - inertia[i]) / (dt * dt)
        total[1] += gravity * mass[i]
        normal = qd.Vector.zero(qd.f32, 3)
        slip = qd.Vector.zero(qd.f32, 3)
        for j in range(points.shape[1]):
            n = normals[i, j]
            gap = qd.max(radius - (x[i] - points[i, j]).dot(n), 0.0)
            load = k * (gap / radius) * gap
            if load > 0:
                normal -= load * n
                rel = x[i] - prev[i] - motion[i, j]
                t = rel - rel.dot(n) * n
                length = t.norm()
                if length > 0:
                    ratio = qd.min(length / eps, 1.0)
                    g = (mu * load * ratio * (2.0 - ratio)) * (t / length)
                    slip += g - g.dot(n) * n
        grad[i] = total + (normal + slip)


@qd.kernel
def stitch(
    size: qd.template(), x: V, ids: LongRows, r: F, k: qd.f32, att: Long, target: V, ak: qd.f32, values: F, grad: V
):
    for row in range(size):
        if row < ids.shape[0]:
            i = qd.cast(ids[row, 0], qd.i32)
            j = qd.cast(ids[row, 1], qd.i32)
            h = qd.cast(ids[row, 2], qd.i32)
            gap = (x[i] - x[j]) - r[row] * (x[h] - x[j])
            if values.shape[0] > 0:
                values[0] += 0.5 * k * gap.dot(gap)
            if grad.shape[0] > 0:
                f = k * gap
                _add_gradient(grad, i, f)
                _add_gradient(grad, j, (r[row] - 1.0) * f)
                _add_gradient(grad, h, -r[row] * f)
        if row < att.shape[0]:
            i = qd.cast(att[row], qd.i32)
            d = x[i] - target[row]
            if values.shape[0] > 0:
                values[1] += 0.5 * ak * d.dot(d)
            if grad.shape[0] > 0:
                _add_gradient(grad, i, ak * d)


@qd.kernel
def verify_adjacency(
    size: qd.template(),
    vt: qd.template(),
    adj: M,
    prim: M,
    offsets: IntArray,
    ids: IntArray,
    keys: Long,
    ok: IntArray,
    src_split: qd.i32,
    dst_split: qd.i32,
):
    """The fast one-ring rejection may only discard pairs already excluded by topology."""
    for src in range(size):
        for side in qd.static(range(1 if vt else 2)):
            u = src
            if qd.static(not vt):
                u = prim[src, side]
            for k in range(8):
                w = adj[u, k]
                if w < 0:
                    break
                for p in range(offsets[w], offsets[w + 1]):
                    dst = ids[p]
                    if src_split >= 0 and src >= src_split and dst >= dst_split:
                        continue
                    shared = False
                    if qd.static(vt):
                        for j in qd.static(range(3)):
                            shared = shared or src == prim[dst, j]
                    else:
                        for a, b in qd.static(qd.ndrange(2, 2)):
                            shared = shared or prim[src, a] == prim[dst, b]
                    if not shared:
                        key = qd.cast(src, qd.i64) * prim.shape[0] + dst
                        lo, hi = 0, keys.shape[0]
                        while lo < hi:
                            mid = lo + (hi - lo) // 2
                            if keys[mid] < key:
                                lo = mid + 1
                            else:
                                hi = mid
                        if lo == keys.shape[0]:  # noqa: SIM114 - guard the out-of-bounds read
                            qd.atomic_min(ok[0], 0)
                        elif keys[lo] != key:
                            qd.atomic_min(ok[0], 0)


@qd.kernel
def build_bloom(size: qd.template(), rows: IntArray, cols: IntArray, low: Long, high: Long):
    for i in range(size):
        u = qd.cast(cols[i], qd.u32)
        # Same two bit positions as the counting grid's is_filtered().
        h = (u * qd.u32(2654435761)) >> 26
        qd.atomic_or(low[rows[i]], qd.i64(1) << (u & 63))
        qd.atomic_or(high[rows[i]], qd.i64(1) << h)


@qd.func
def _bucket_prefix(hist: qd.template(), cur: qd.template(), ends: qd.template()):
    for group in qd.static(range(2)):
        acc = 0
        for b in qd.static(range(16)):
            j = group * 16 + b
            cur[j] = acc
            acc += hist[8 + j]
            ends[j] = acc


@qd.kernel
def bucket_prefix(size: qd.template(), hist: IntArray, cur: IntArray, ends: IntArray):
    for i in range(size):
        _bucket_prefix(hist, cur, ends)


@qd.kernel
def snapshot(
    size: qd.template(),
    x: V,
    ref: V,
    candidate_capacity: qd.i32,
    vt: qd.i32,
    ee: qd.i32,
    rows_v: qd.i32,
    rows_e: qd.i32,
    status: IntArray,
    hist: IntArray,
    cur: IntArray,
    ends: IntArray,
):
    for i in range(size):
        ref[i] = x[i]
        if i == 0:
            # The counting grid writes candidate counts at 2:4 and actual hits at 4:6.
            if (
                hist[2] > candidate_capacity
                or hist[3] > candidate_capacity
                or hist[4] > qd.min(vt, rows_v)
                or hist[5] > qd.min(ee, rows_e)
            ):
                status[6] = 1
                status[4] = 0
                status[5] = 0
            else:
                status[4] = hist[4]
                status[5] = hist[5]
                status[3] = 1
                if status.shape[0] > 7:
                    status[7] += 1
                if status.shape[0] > 8:
                    status[8] = 0
            _bucket_prefix(hist, cur, ends)


@qd.func
def distribute(
    tid,
    stride,
    n,
    shift: qd.template(),
    src: qd.template(),
    dst: qd.template(),
    cur: qd.template(),
    a: qd.template(),
    b: qd.template(),
):
    lane = tid & 255
    counts = qd.simt.block.SharedArray((16,), qd.i32)
    base = tid - lane
    while base < n:
        if lane < 16:
            counts[lane] = 0
        qd.simt.block.sync()
        i = base + lane
        bucket = 0
        rank = 0
        raw = 0
        source = 0
        if i < n:
            raw = dst[i]
            source = src[i]
            bucket = (raw >> 28) & 15
            rank = qd.atomic_add(counts[bucket], 1)
        qd.simt.block.sync()
        # Reserve each bucket's output range in parallel, then use the
        # thread's original local rank to write directly into that range.
        if lane < 16:
            count = counts[lane]
            if count > 0:
                counts[lane] = qd.atomic_add(cur[shift + lane], count)
        qd.simt.block.sync()
        if i < n:
            write = counts[bucket] + rank
            a[write] = source
            b[write] = raw & 0xFFFFFFF
        qd.simt.block.sync()
        base += stride


@qd.kernel
def scatter(
    size: qd.template(),
    status: IntArray,
    cur: IntArray,
    sv: IntArray,
    sf: IntArray,
    sa: IntArray,
    sb: IntArray,
    v: IntArray,
    f: IntArray,
    a: IntArray,
    b: IntArray,
):
    # One block cooperatively reorders 256 pairs.
    qd.loop_config(block_dim=256)
    for i in range(size):
        distribute(i, size, status[4], 0, sv, sf, cur, v, f)
        distribute(i, size, status[5], 16, sa, sb, cur, a, b)
