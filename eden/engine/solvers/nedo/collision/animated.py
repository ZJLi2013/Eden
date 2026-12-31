"""Contact against a prescribed, fixed-topology triangle sequence.

Build one stackless bounding volume hierarchy per connected surface. Refit the same
nodes bottom-up each step. A particle can touch several components (e.g. the table
and a gripper finger). Keep their planes separate until the force reduction.
"""

import numpy as np
import quadrants as qd
import torch
from genesis.utils.raycast_qd import func_sphere_intersects_aabb, triangle_face_normal
from scipy import sparse

from eden.engine.solvers.nedo.collision.colliders import func_ray_hits_triangle, func_triangle_closest_point
from eden.engine.solvers.nedo.collision.self_contact import _array
from eden.engine.solvers.nedo.forces import func_contact_load, func_standalone_friction


def body_components(vertex_count, faces):
    """Label connected surfaces in original body vertex order."""
    edges = faces[:, [1, 2, 0]]
    adjacency = sparse.coo_matrix((np.ones(faces.size), (faces.ravel(), edges.ravel())), shape=(vertex_count,) * 2)
    _, labels = sparse.csgraph.connected_components(adjacency, directed=False)
    return labels


def _forest(vertices, faces):
    """Preorder nodes (end, first triangle, count), roots, reordered faces and refit levels."""
    centers = vertices[faces].mean(axis=1)
    labels = body_components(len(vertices), faces)
    components = labels[faces[:, 0]]
    nodes, order, levels = [], [], []

    def split(ids, depth):
        node = len(nodes)
        nodes.append(None)
        if depth == len(levels):
            levels.append([])
        levels[depth].append(node)
        first, count = len(order), 0
        if len(ids) <= 4:
            order.extend(ids)
            count = len(ids)
        else:
            pts = centers[ids]
            axis = np.ptp(pts, axis=0).argmax()
            middle = len(ids) // 2
            ids = ids[np.argpartition(pts[:, axis], middle)]
            split(ids[:middle], depth + 1)
            split(ids[middle:], depth + 1)
        nodes[node] = (len(nodes), first, count)
        return node

    roots = [split(np.flatnonzero(components == c), 0) for c in np.unique(components)]
    return nodes, roots, faces[order], levels[::-1]


@qd.func
def _row(a: qd.template(), i):
    return qd.Vector([a[i, 0], a[i, 1], a[i, 2]], dt=qd.f32)


class _RefitLevels:
    """Static ranges in a single array of node IDs, from leaves to roots."""

    def __init__(self, levels):
        self.offsets = tuple(map(int, np.cumsum([0, *map(len, levels)])))


def _refit(
    levels: qd.template(),
    order: qd.Tensor,
    nodes: qd.Tensor,
    faces: qd.Tensor,
    body: qd.Tensor,
    lo: qd.Tensor,
    hi: qd.Tensor,
):
    # Separate ordered loops keep the child-before-parent dependency inside
    # the graph without dispatching a kernel from Python for each tree depth.
    for depth in qd.static(range(len(levels.offsets) - 1)):
        for k in range(levels.offsets[depth], levels.offsets[depth + 1]):
            i = order[k]
            first, count = nodes[i, 1], nodes[i, 2]
            low = qd.Vector.zero(qd.f32, 3)
            high = qd.Vector.zero(qd.f32, 3)
            if count > 0:
                low = body[faces[first, 0], 0]
                high = low
                for f in range(first, first + count):
                    for j in qd.static(range(3)):
                        v = body[faces[f, j], 0]
                        low = qd.min(low, v)
                        high = qd.max(high, v)
            else:
                left = i + 1
                right = nodes[left, 0]
                low = qd.min(_row(lo, left), _row(lo, right))
                high = qd.max(_row(hi, left), _row(hi, right))
            for j in qd.static(range(3)):
                lo[i, j] = low[j]
                hi[i, j] = high[j]


_graph_refit = qd.kernel(graph=True)(_refit)
_eager_refit = qd.kernel(graph=False)(_refit)


@qd.func
def _aabb_dist_sq(p, lo, hi) -> qd.f32:
    d = p - qd.max(lo, qd.min(hi, p))
    return d.dot(d)


@qd.func
def _ray_hits_aabb(p, inv_dir, lo, hi) -> qd.i32:
    t0 = (lo - p) * inv_dir
    t1 = (hi - p) * inv_dir
    tmin = qd.min(t0, t1)
    tmax = qd.max(t0, t1)
    t_enter = qd.max(qd.f32(0.0), qd.max(tmin[0], qd.max(tmin[1], tmin[2])))
    t_exit = qd.min(tmax[0], qd.min(tmax[1], tmax[2]))
    return 1 if t_exit >= t_enter else 0


@qd.func
def _inside(
    p, root, nodes: qd.template(), faces: qd.template(), body: qd.template(), lo: qd.template(), hi: qd.template()
):
    votes = 0
    for ray in range(3):
        direction = qd.Vector([0.5774, 0.5774, 0.5774], dt=qd.f32)
        if ray == 1:
            direction = qd.Vector([-0.3511, 0.8619, 0.3658], dt=qd.f32)
        if ray == 2:
            direction = qd.Vector([0.2672, -0.5345, 0.8018], dt=qd.f32)
        inv_dir = qd.f32(1.0) / direction
        hits = 0
        i = root
        while i < nodes[root, 0]:
            nxt = nodes[i, 0]
            if _ray_hits_aabb(p, inv_dir, _row(lo, i), _row(hi, i)) != 0:
                first, count = nodes[i, 1], nodes[i, 2]
                for f in range(first, first + count):
                    if func_ray_hits_triangle(
                        p, direction, body[faces[f, 0], 0], body[faces[f, 1], 0], body[faces[f, 2], 0]
                    ):
                        hits += 1
                nxt = i + 1
            i = nxt
        votes += hits % 2
    return votes >= 2


@qd.kernel
def _query(
    pos: qd.Tensor,
    old: qd.Tensor,
    body: qd.Tensor,
    roots: qd.Tensor,
    nodes: qd.Tensor,
    faces: qd.Tensor,
    lo: qd.Tensor,
    hi: qd.Tensor,
    planes: qd.types.ndarray(),
    hints: qd.Tensor,
    reach: qd.f32,
):
    for v, c in qd.ndrange(planes.shape[0], roots.shape[0]):
        p = pos[v, 0]
        root = roots[c]
        i = root
        best = qd.f32(1.0e16)
        winner = -1
        point = p
        weights = qd.Vector.zero(qd.f32, 3)
        low, high = _row(lo, i), _row(hi, i)
        enclosed = ((p >= low) & (p <= high)).all()
        # Cull whole components. Within a retained box upstream searches the
        # entire component, including open sheets with a distant closest face.
        if (p < low - reach).any() or (p > high + reach).any():
            i = nodes[root, 0]
        # A vertex of the previous winning triangle is still on the current
        # component, even after a reset or a large motion. Use its new distance
        # only as an upper bound. Traverse in the usual order to preserve ties.
        hint = hints[v, c]
        if hint >= 0:
            best = (body[hint, 0] - p).norm_sqr() * 1.001 + 1.0e-8
        while i < nodes[root, 0]:
            nxt = nodes[i, 0]
            if func_sphere_intersects_aabb(p, best, _row(lo, i), _row(hi, i)):
                first, count = nodes[i, 1], nodes[i, 2]
                for f in range(first, first + count):
                    a, b, d = faces[f, 0], faces[f, 1], faces[f, 2]
                    q, w = func_triangle_closest_point(body[a, 0], body[b, 0], body[d, 0], p)
                    distance = (q - p).norm_sqr()
                    if distance < best:
                        point, weights, best, winner = q, w, distance, f
                nxt = i + 1
            i = nxt
        normal = qd.Vector.zero(qd.f32, 3)
        motion = qd.Vector.zero(qd.f32, 3)
        if winner >= 0:
            hints[v, c] = faces[winner, 0]
            a, b, d = faces[winner, 0], faces[winner, 1], faces[winner, 2]
            if best > qd.f32(1.0e-14):
                normal = (p - point) / qd.sqrt(best)
                if enclosed:  # noqa: SIM102 - avoid eager ray traversal in Quadrants
                    if _inside(p, root, nodes, faces, body, lo, hi):
                        normal = -normal
            else:
                normal = triangle_face_normal(body[a, 0], body[b, 0], body[d, 0], 1.0e-12)
            for j in qd.static(range(3)):
                index = faces[winner, j]
                motion += weights[j] * (body[index, 0] - old[index, 0])
        for j in qd.static(range(3)):
            planes[v, c, j] = point[j]
            planes[v, c, j + 3] = normal[j]
            planes[v, c, j + 6] = motion[j]


@qd.kernel
def _evaluate(
    planes: qd.types.ndarray(),
    pos: qd.Tensor,
    prev: qd.Tensor,
    out: qd.Tensor,
    radius: qd.f32,
    stiffness: qd.f32,
    mu: qd.f32,
    eps: qd.f32,
):
    for v in range(planes.shape[0]):
        total = qd.Vector.zero(qd.f32, 3)
        friction = qd.Vector.zero(qd.f32, 3)
        for c in range(planes.shape[1]):
            point = qd.Vector([planes[v, c, 0], planes[v, c, 1], planes[v, c, 2]], dt=qd.f32)
            normal = qd.Vector([planes[v, c, 3], planes[v, c, 4], planes[v, c, 5]], dt=qd.f32)
            motion = qd.Vector([planes[v, c, 6], planes[v, c, 7], planes[v, c, 8]], dt=qd.f32)
            if normal.norm_sqr() > 0:
                load = func_contact_load(0, normal.dot(pos[v, 0] - point), radius, stiffness)
                if load > 0:
                    slip = pos[v, 0] - prev[v, 0] - motion
                    total += load * normal
                    friction += func_standalone_friction(mu, load, normal, slip, eps)
        out[v, 0] = total + friction


class AnimatedContact:
    """Workspace for one recorded example. Transient BVH and planes are recomputed after reset."""

    def __init__(self, vertices, faces, particles, device, *, graph=False):
        nodes, roots, faces, levels = _forest(vertices, faces)

        def indices(values):
            data = np.asarray(values, dtype=np.int32)
            return _array(qd.i32, data.shape, data)

        self.nodes, self.roots, self.faces = map(indices, (nodes, roots, faces))
        self.levels = _RefitLevels(levels)
        self.order = indices(np.concatenate(levels))
        self.lo = _array(qd.f32, (len(nodes), 3))
        self.hi = _array(qd.f32, (len(nodes), 3))
        self._refit = _graph_refit if graph else _eager_refit
        self.hints = indices(np.full((particles, len(roots)), -1, dtype=np.int32))
        self.planes = torch.empty((particles, len(roots), 9), device=device, dtype=torch.float32)

    def query(self, pos, old, body, reach):
        self._refit(self.levels, self.order, self.nodes, self.faces, body, self.lo, self.hi)
        _query(pos, old, body, self.roots, self.nodes, self.faces, self.lo, self.hi, self.planes, self.hints, reach)

    def evaluate(self, pos, prev, out, radius, stiffness, mu, eps):
        _evaluate(self.planes, pos, prev, out, radius, stiffness, mu, eps)
