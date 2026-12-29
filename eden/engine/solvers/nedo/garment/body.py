# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c.
"""Quadrants BVH refit and sign-cached closest-plane queries for recorded triangle bodies."""

import numpy as np
import quadrants as qd
import torch
from genesis.utils.raycast_qd import triangle_face_normal

from eden.engine.solvers.nedo.collision.animated import (
    _aabb_dist_sq,
    _forest,
    _ray_hits_aabb,
    _RefitLevels,
    body_components,
)
from eden.engine.solvers.nedo.collision.colliders import func_triangle_closest_point
from eden.engine.solvers.nedo.garment.compat import launch_qd

V = qd.types.ndarray(dtype=qd.types.vector(3, qd.f32), ndim=1)
Planes = qd.types.ndarray(dtype=qd.types.vector(3, qd.f32), ndim=2)
IntArray = qd.types.ndarray(dtype=qd.i32, ndim=1)
Int2D = qd.types.ndarray(dtype=qd.i32, ndim=2)
F = qd.types.ndarray(dtype=qd.f32, ndim=1)
F2D = qd.types.ndarray(dtype=qd.f32, ndim=2)
V2D = qd.types.ndarray(dtype=qd.types.vector(3, qd.f32), ndim=2)


@qd.func
def _edge_side(a, b):
    # Opposite windings must give opposite answers even on a shared edge.
    # Products of two float32 coordinates are exact in float64.
    area = qd.f64(a[1]) * qd.f64(b[2]) - qd.f64(a[2]) * qd.f64(b[1])
    return area > 0.0 or (area == 0.0 and (a[1] < b[1] or (a[1] == b[1] and a[2] < b[2])))


@qd.func
def _shear(v):
    # Map NeDO's (1, 1, 1) ray to +X, preserving the parameter along the ray.
    return qd.Vector([v[0], v[1] - v[0], v[2] - v[0]])


@qd.func
def _crosses_diagonal(a, b, c):
    # Half-open projected triangles count a shared edge only once. An
    # inclusive raycast can double-count it and invert the cached sign.
    a, b, c = _shear(a), _shear(b), _shear(c)
    side = _edge_side(a, b)
    hit = False
    if side == _edge_side(b, c) and side == _edge_side(c, a):
        normal = (b - a).cross(c - a)
        hit = normal[0] * normal.dot(a) > 0.0
    return hit


@qd.func
def _parity_sign(
    p,
    root: qd.i32,
    nodes: qd.template(),
    faces: qd.template(),
    body: qd.template(),
    lo: qd.template(),
    hi: qd.template(),
) -> qd.f32:
    """Single-ray odd-even parity inside/outside test (+1 outside, -1 inside)."""
    inv_dir = qd.Vector([1.0, 1.0, 1.0], dt=qd.f32)
    hits = 0
    end = nodes[root, 0]
    i = root
    while i < end:
        nxt = nodes[i, 0]
        if _ray_hits_aabb(p, inv_dir, lo[i], hi[i]) != 0:
            first, count = nodes[i, 1], nodes[i, 2]
            for f in range(first, first + count):
                if _crosses_diagonal(body[faces[f, 0]] - p, body[faces[f, 1]] - p, body[faces[f, 2]] - p):
                    hits += 1
            nxt = i + 1
        i = nxt
    return -1.0 if (hits & 1) != 0 else 1.0


@qd.kernel
def body_bvh_refit(
    levels: qd.template(),
    order: IntArray,
    nodes: Int2D,
    faces: Int2D,
    body: V,
    lo: V,
    hi: V,
):
    for depth in qd.static(range(len(levels.offsets) - 1)):
        start = qd.static(levels.offsets[depth])
        stop = qd.static(levels.offsets[depth + 1])
        for k in range(start, stop):
            i = order[k]
            first, count = nodes[i, 1], nodes[i, 2]
            low = qd.Vector.zero(qd.f32, 3)
            high = qd.Vector.zero(qd.f32, 3)
            if count > 0:
                low = body[faces[first, 0]]
                high = low
                for f in range(first, first + count):
                    for j in qd.static(range(3)):
                        v = body[faces[f, j]]
                        low = qd.min(low, v)
                        high = qd.max(high, v)
            else:
                left = i + 1
                right = nodes[left, 0]
                low = qd.min(lo[left], lo[right])
                high = qd.max(hi[left], hi[right])
            lo[i] = low
            hi[i] = high


@qd.kernel
def body_track_motion(
    size: qd.template(),
    current: V,
    nxt: V,
    vert_ids: IntArray,
    comp_ids: IntArray,
    comp_disp_bits: IntArray,
    body_accum: F,
):
    qd.loop_config(block_dim=256)
    for tid in range(size):
        if tid < comp_disp_bits.shape[0]:
            comp_disp_bits[tid] = 0
    for tid in range(size):
        if tid < vert_ids.shape[0]:
            v = vert_ids[tid]
            c = comp_ids[tid]
            d = (nxt[v] - current[v]).norm()
            if d > 0.0:
                qd.atomic_max(comp_disp_bits[c], qd.bit_cast(d, qd.i32))
    for tid in range(size):
        if tid < body_accum.shape[0]:
            body_accum[tid] += qd.bit_cast(comp_disp_bits[tid], qd.f32)


@qd.kernel
def body_query_planes(
    size: qd.template(),
    n_comps: qd.template(),
    candidate: V,
    current: V,
    nxt: V,
    roots: IntArray,
    nodes: Int2D,
    faces: Int2D,
    lo: V,
    hi: V,
    comp_closed: IntArray,
    boundary: Int2D,
    body_accum: F,
    prev_faces: Int2D,
    cache_pos: V2D,
    cache_bacc: F2D,
    cache_val: F2D,
    max_dist: qd.f32,
    cull_radius: qd.f32,
    points: Planes,
    motion: Planes,
    normals: Planes,
):
    qd.loop_config(block_dim=128)
    for idx in range(size):
        pt = candidate[idx]
        up = qd.Vector([0.0, 1.0, 0.0], dt=qd.f32)
        for comp in qd.static(range(n_comps)):
            root = roots[comp]
            rlo, rhi = lo[root], hi[root]
            pf = prev_faces[idx, comp]
            outside = cull_radius > 0.0 and (
                pt[0] < rlo[0] - cull_radius
                or pt[0] > rhi[0] + cull_radius
                or pt[1] < rlo[1] - cull_radius
                or pt[1] > rhi[1] + cull_radius
                or pt[2] < rlo[2] - cull_radius
                or pt[2] > rhi[2] + cull_radius
            )
            if outside:
                if pf != -2:
                    points[idx, comp] = pt - 1.0e8 * up
                    motion[idx, comp] = qd.Vector.zero(qd.f32, 3)
                    normals[idx, comp] = up
                    prev_faces[idx, comp] = -2
                cache_val[idx, comp] = 0.0
            else:
                bacc = body_accum[comp]
                is_closed = comp_closed[comp] != 0
                sign_valid = 0
                cached_sign = qd.f32(1.0)
                if pf != -1:
                    cv = cache_val[idx, comp]
                    if cv != 0.0:
                        bdiff = bacc - cache_bacc[idx, comp]
                        if bdiff >= 0.0:
                            if bdiff > 0.0:
                                bdiff = bdiff * 1.0001 + 1.0e-5
                            move = (pt - cache_pos[idx, comp]).norm() + bdiff
                            if is_closed and pf >= 0 and move < qd.abs(cv) * 0.995:
                                sign_valid = 1
                                cached_sign = 1.0 if cv > 0.0 else -1.0

                best_sq = max_dist * max_dist
                winner = -1
                best_pt = pt
                best_bary = qd.Vector.zero(qd.f32, 3)
                if pf >= 0 and pf < faces.shape[0]:
                    pa = nxt[faces[pf, 0]]
                    pb = nxt[faces[pf, 1]]
                    pc = nxt[faces[pf, 2]]
                    cl, bw = func_triangle_closest_point(pa, pb, pc, pt)
                    d_sq = (pt - cl).norm_sqr()
                    if d_sq <= best_sq:
                        best_sq = d_sq * 1.002 + 1.0e-8
                        winner = pf
                        best_pt = cl
                        best_bary = bw

                # The previous face already gives a tight upper bound. Skip
                # whole subtrees via the preorder end index, as for parity.
                node = root
                end = nodes[root, 0]
                while node < end:
                    skip = nodes[node, 0]
                    if _aabb_dist_sq(pt, lo[node], hi[node]) <= best_sq:
                        first, count = nodes[node, 1], nodes[node, 2]
                        if count > 0:
                            for f in range(first, first + count):
                                a, b, c = faces[f, 0], faces[f, 1], faces[f, 2]
                                cl, bw = func_triangle_closest_point(nxt[a], nxt[b], nxt[c], pt)
                                d_sq = (pt - cl).norm_sqr()
                                if d_sq < best_sq:
                                    best_sq = d_sq
                                    winner = f
                                    best_pt = cl
                                    best_bary = bw
                        skip = node + 1
                    node = skip

                if winner < 0:
                    if pf != -2:
                        points[idx, comp] = pt - 1.0e8 * up
                        motion[idx, comp] = qd.Vector.zero(qd.f32, 3)
                        normals[idx, comp] = up
                        prev_faces[idx, comp] = -2
                    cache_val[idx, comp] = 0.0
                else:
                    a, b, c = faces[winner, 0], faces[winner, 1], faces[winner, 2]
                    pa, pb, pc = nxt[a], nxt[b], nxt[c]
                    rel = pt - best_pt
                    length = rel.norm()
                    if length >= max_dist:
                        if pf != -2:
                            points[idx, comp] = pt - 1.0e8 * up
                            motion[idx, comp] = qd.Vector.zero(qd.f32, 3)
                            normals[idx, comp] = up
                            prev_faces[idx, comp] = -2
                        cache_val[idx, comp] = 0.0
                    else:
                        prev_faces[idx, comp] = winner
                        points[idx, comp] = best_pt
                        motion[idx, comp] = (
                            (pa - current[a]) * best_bary[0]
                            + (pb - current[b]) * best_bary[1]
                            + (pc - current[c]) * best_bary[2]
                        )
                        if length > 1.0e-7:
                            sign = cached_sign
                            if not is_closed:
                                # The back side of a face ends at its exposed rim. There the
                                # distance is unsigned, so cloth outside a cutout is not pulled in.
                                rim = False
                                for j in qd.static(range(3)):
                                    if best_bary[j] == 0.0 and boundary[winner, j] != 0:
                                        rim = True
                                    if best_bary[j] == 1.0 and boundary[winner, j + 3] != 0:
                                        rim = True
                                if not rim and rel.dot((pb - pa).cross(pc - pa)) < 0.0:
                                    sign = -1.0
                            elif sign_valid == 0:
                                sign = _parity_sign(pt, root, nodes, faces, nxt, lo, hi)
                            normals[idx, comp] = sign * (rel / length)
                            cache_pos[idx, comp] = pt
                            cache_bacc[idx, comp] = bacc
                            cache_val[idx, comp] = sign * length
                        else:
                            normals[idx, comp] = triangle_face_normal(pa, pb, pc, 1.0e-12)
                            cache_val[idx, comp] = 0.0


def _edge_counts(faces):
    # Column j is the edge opposite vertex j, where barycentric weight j vanishes.
    edges = faces[:, [[1, 2], [2, 0], [0, 1]]].reshape(-1, 2)
    _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    return counts[inverse].reshape(-1, 3)


class GarmentBodyQuery:
    """Drop-in Quadrants BVH replacement for recorded-body closest-plane contact queries."""

    def __init__(self, body_faces: torch.Tensor, initial_vertices: torch.Tensor | None = None):
        self._device = body_faces.device
        self._faces_np = body_faces.detach().cpu().numpy().astype(np.int32)
        n_verts = int(self._faces_np.max()) + 1 if len(self._faces_np) else 0
        labels = body_components(n_verts, self._faces_np)
        # Match the forest's sorted component order and omit unused body vertices.
        vertices = np.unique(self._faces_np)
        components, ids = np.unique(labels[vertices], return_inverse=True)
        counts = _edge_counts(self._faces_np)
        closed = [bool((counts[labels[self._faces_np[:, 0]] == c] == 2).all()) for c in components]
        self.n_comps = len(components)
        self.all_closed = all(closed)
        self.comp_closed = torch.as_tensor(closed, dtype=torch.int32, device=self._device)
        self.vert_ids = torch.as_tensor(vertices, dtype=torch.int32, device=self._device)
        self.comp_ids = torch.as_tensor(ids, dtype=torch.int32, device=self._device)
        self._built = False
        self._cache_shape = None
        self._cache_pos = None
        self._cache_bacc = None
        self._cache_val = None
        if initial_vertices is not None:
            self._build(initial_vertices)

    def _build(self, vertices: torch.Tensor):
        dev = self._device
        verts_np = vertices.detach().cpu().numpy().astype(np.float32)
        nodes, roots, ordered_faces, levels = _forest(verts_np, self._faces_np)
        boundary = np.empty((0, 6), dtype=np.int32)
        if not self.all_closed:
            exposed = _edge_counts(ordered_faces) == 1
            endpoints = ordered_faces[:, [[1, 2], [2, 0], [0, 1]]][exposed]
            boundary = np.column_stack((exposed, np.isin(ordered_faces, endpoints)))
        self.boundary = torch.as_tensor(boundary, dtype=torch.int32, device=dev)
        self.levels = _RefitLevels(levels)
        self.order = torch.as_tensor(np.concatenate(levels), dtype=torch.int32, device=dev)
        self.nodes = torch.as_tensor(np.asarray(nodes, dtype=np.int32), device=dev)
        self.roots = torch.as_tensor(np.asarray(roots, dtype=np.int32), device=dev)
        self.faces = torch.as_tensor(np.asarray(ordered_faces, dtype=np.int32), device=dev)
        self.lo = torch.empty((len(nodes), 3), dtype=torch.float32, device=dev)
        self.hi = torch.empty((len(nodes), 3), dtype=torch.float32, device=dev)

        self.comp_disp = torch.zeros(self.n_comps, dtype=torch.int32, device=dev)
        self.body_accum = torch.zeros(self.n_comps, dtype=torch.float32, device=dev)
        self._built = True

    def allocate_planes(self, num_verts: int, device):
        from eden.engine.solvers.nedo.garment.state import ContactPlanes

        return ContactPlanes(
            torch.empty((num_verts, self.n_comps, 3), dtype=torch.float32, device=device),
            torch.empty((num_verts, self.n_comps, 3), dtype=torch.float32, device=device),
            torch.empty((num_verts, self.n_comps, 3), dtype=torch.float32, device=device),
        )

    def state_arrays(self):
        yield "body_accum", self.body_accum
        yield "cache_pos", self._cache_pos
        yield "cache_bacc", self._cache_bacc
        yield "cache_val", self._cache_val

    def invalidate_cache(self, prev_faces: torch.Tensor):
        prev_faces.fill_(-1)
        if self._cache_val is not None:
            self._cache_val.zero_()

    def refit(self, body_next: torch.Tensor):
        if not self._built:
            self._build(body_next)
        launch_qd(body_bvh_refit, self.levels, [self.order, self.nodes, self.faces, body_next, self.lo, self.hi])

    def query_into(
        self,
        candidate: torch.Tensor,
        body_next: torch.Tensor,
        body_current: torch.Tensor,
        planes,
        *,
        max_dist: float = 1.0e8,
        cull_radius: float = 0.0,
        prev_faces: torch.Tensor | None = None,
        refit: bool = True,
    ):
        n = len(candidate)
        dev = candidate.device
        if not self._built:
            self._build(body_next)
        if refit:
            self.refit(body_next)
        if self._cache_shape != (n, self.n_comps):
            self._cache_shape = (n, self.n_comps)
            self._cache_pos = torch.zeros((n, self.n_comps, 3), dtype=torch.float32, device=dev)
            self._cache_bacc = torch.zeros((n, self.n_comps), dtype=torch.float32, device=dev)
            self._cache_val = torch.zeros((n, self.n_comps), dtype=torch.float32, device=dev)
        if prev_faces is None:
            pf = torch.full((n, self.n_comps), -1, dtype=torch.int32, device=dev)
        elif prev_faces.ndim == 1:
            pf = prev_faces[:, None]
        else:
            pf = prev_faces

        launch_qd(
            body_track_motion,
            ((max(len(self.vert_ids), self.n_comps) + 255) // 256) * 256,
            [body_current, body_next, self.vert_ids, self.comp_ids, self.comp_disp, self.body_accum],
        )
        launch_qd(
            body_query_planes,
            n,
            [
                self.n_comps,
                candidate,
                body_current,
                body_next,
                self.roots,
                self.nodes,
                self.faces,
                self.lo,
                self.hi,
                self.comp_closed,
                self.boundary,
                self.body_accum,
                pf,
                self._cache_pos,
                self._cache_bacc,
                self._cache_val,
                float(max_dist),
                float(cull_radius),
                planes.collision_points,
                planes.collision_displacement,
                planes.collision_normals,
            ],
        )
