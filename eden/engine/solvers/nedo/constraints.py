"""Finite-stiffness garment seams and material points on animated body triangles."""

from dataclasses import dataclass

import numpy as np
import quadrants as qd
from genesis.utils.geom import qd_normalize
from genesis.utils.raycast_qd import triangle_face_normal
from scipy import sparse

from eden.engine.solvers.nedo.collision.self_contact import SelfContactTopology, _array


def stitched_filters(n, triangles, edge_vertices, rings, seams, ratios):
    """Return sparse vertex-face and edge-edge exclusions across garment seams."""
    # Endpoint seams identify two vertices. An interior seam inserts a vertex into
    # the incidence of its partner edge and each triangle incident on that edge.
    endpoint = (ratios == 0) | (ratios == 1)
    i, j, k = seams[endpoint].T
    partners = np.where(ratios[endpoint] == 0, j, k)
    graph = sparse.coo_matrix((np.ones(len(i)), (i, partners)), shape=(n, n))
    count, group = sparse.csgraph.connected_components(graph, directed=False)
    inserts = {}
    for v, a, b in group[seams[~endpoint]]:
        inserts.setdefault(tuple(sorted((a, b))), set()).add(v)

    def incidence(elements):
        ids = group[elements]
        row = np.repeat(np.arange(len(ids)), ids.shape[1]).tolist()
        col = ids.ravel().tolist()
        for r, corners in enumerate(ids):
            for a, b in zip(corners, (*corners[1:], corners[0]), strict=True):
                for v in inserts.get(tuple(sorted((a, b))), ()):
                    row.append(r)
                    col.append(v)
        return sparse.csr_matrix((np.ones(len(row), bool), (row, col)), shape=(len(ids), count))

    edges = incidence(edge_vertices)
    faces = incidence(triangles)
    near = sparse.eye(count, format="csr", dtype=bool)
    adjacency = edges.T @ edges
    for _ in range(rings - 1):
        near = near + near @ adjacency

    return near[group] @ faces.T, edges @ near @ edges.T


def stitched_topology(model, rings, seams, ratios):
    """Filter contacts through seams without merging particles in the mechanics graph."""
    vt, ee = stitched_filters(len(model.particle_q), model.tri_indices, model.edge_indices[:, 2:], rings, seams, ratios)

    def extra(matrix):
        return {r: set(cols) for r, cols in enumerate(matrix.tolil().rows) if cols}

    return SelfContactTopology.from_model(
        model,
        threshold=1,
        external_vertex_triangle_map=extra(vt),
        external_edge_edge_map=extra(ee),
    )


def _seam_force(
    pos: qd.Tensor,
    out: qd.Tensor,
    vertices: qd.Tensor,
    ptr: qd.Tensor,
    entries: qd.Tensor,
    ids: qd.Tensor,
    ratio: qd.Tensor,
    stiffness: qd.f32,
):
    # One thread per constrained particle, gathering all three roles in source order. No floating atomics.
    for row in range(ptr.shape[0] - 1):
        v = vertices[row]
        force = qd.Vector.zero(qd.f32, 3)
        for t in range(ptr[row], ptr[row + 1]):
            code = entries[t]
            r, role = code // 3, code % 3
            u = ratio[r]
            i, j, k = ids[r, 0], ids[r, 1], ids[r, 2]
            residual = pos[i, 0] - pos[j, 0] - u * (pos[k, 0] - pos[j, 0])
            weight = qd.f32(1.0)
            if role == 1:
                weight = u - 1
            if role == 2:
                weight = -u
            force -= stiffness * weight * residual
        out[v, 0] += force


def _attachment_force(
    pos: qd.Tensor,
    body: qd.Tensor,
    out: qd.Tensor,
    vertices: qd.Tensor,
    ptr: qd.Tensor,
    ids: qd.Tensor,
    weights: qd.Tensor,
    offset: qd.Tensor,
    stiffness: qd.f32,
):
    for row in range(ptr.shape[0] - 1):
        v = vertices[row]
        force = qd.Vector.zero(qd.f32, 3)
        for r in range(ptr[row], ptr[row + 1]):
            a, b, c = body[ids[r, 0], 0], body[ids[r, 1], 0], body[ids[r, 2], 0]
            u = qd_normalize(b - a, 1.0e-12)
            n = triangle_face_normal(a, b, c, 1.0e-12)
            target = weights[r, 0] * a + weights[r, 1] * b + weights[r, 2] * c
            target += offset[r, 0] * u + offset[r, 1] * n.cross(u) + offset[r, 2] * n
            force += stiffness * (target - pos[v, 0])
        out[v, 0] += force


func_seam_force = qd.func(_seam_force)
func_attachment_force = qd.func(_attachment_force)
_seam_force = qd.kernel(_seam_force)
_attachment_force = qd.kernel(_attachment_force)


@dataclass(frozen=True)
class ConstraintRows:
    vertices: qd.Tensor
    ptr: qd.Tensor
    first: qd.Tensor
    second: qd.Tensor
    third: qd.Tensor
    stiffness: qd.f32


def _triangle_ids(data, key, limit):
    ids = np.asarray(data[key])
    if ids.ndim != 2 or ids.shape[1] != 3 or ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= limit).any():
        raise ValueError(f"{key} must hold rows of 3 indices in [0, {limit}), got shape {ids.shape}.")
    return ids.astype(np.int32, copy=False)


def validated_stitches(data, n, plan):
    if not len(data.get("stitch_indices", ())):
        return np.empty((0, 3), dtype=np.int32), np.empty(0, dtype=np.float32), 0.0
    seams = _triangle_ids(data, "stitch_indices", n)
    ratios = np.asarray(data["stitch_ratio"]).reshape(-1)
    if len(seams) != len(ratios) or not ((ratios >= 0) & (ratios <= 1)).all():
        raise ValueError("Expected a stitch_ratio in [0, 1] for every stitch_indices row.")
    stiffness = plan.get("stitch_stiffness")
    if type(stiffness) not in (int, float) or not np.isfinite(stiffness) or stiffness < 0:
        raise ValueError("Set stitch_stiffness to a finite nonnegative number for garments with seams.")
    return seams, ratios, float(stiffness)


def validated_attachments(data, n, body_count):
    cloth = np.asarray(data["cloth_vertex_ids"]).reshape(-1)
    if cloth.dtype.kind not in "iu" or (cloth < 0).any() or (cloth >= n).any():
        raise ValueError(f"cloth_vertex_ids must be indices in [0, {n}).")
    links = _triangle_ids(data, "body_vertex_ids", body_count)
    bary, offset = np.asarray(data["barycentric"]), np.asarray(data["local_offset"])
    if any(x.shape != (len(cloth), 3) for x in (links, bary, offset)) or not np.isfinite([bary, offset]).all():
        raise ValueError("Each attachment requires one body triangle, barycentric triple and finite local offset.")
    return cloth, links, bary, offset


class GarmentConstraints:
    """CSR rows for the source garment.npz schema, indexed in the original vertex order."""

    def __init__(self, data, n, body_count, plan):
        def tensor(x, dtype=qd.f32):
            x = np.asarray(x, dtype=np.int32 if dtype == qd.i32 else np.float32)
            return _array(dtype, x.shape, x)

        def csr(row):
            # Skip empty rows without changing the per-vertex summation order.
            vertices, counts = np.unique(row, return_counts=True)
            ptr = np.r_[0, np.cumsum(counts)]
            return tensor(vertices, qd.i32), tensor(ptr, qd.i32), np.argsort(row, kind="stable")

        self.seam = self.attachment = None
        self.seams, self.ratios, stiffness = validated_stitches(data, n, plan)
        if len(self.seams):
            vertices, ptr, order = csr(self.seams.ravel())
            self.seam = (
                vertices,
                ptr,
                tensor(order, qd.i32),
                tensor(self.seams, qd.i32),
                tensor(self.ratios),
                stiffness,
            )
        if plan.get("attachment_stiffness", 0):
            cloth, links, bary, offset = validated_attachments(data, n, body_count)
            vertices, ptr, order = csr(cloth)
            self.attachment = (
                vertices,
                ptr,
                tensor(links[order], qd.i32),
                tensor(bary[order]),
                tensor(offset[order]),
                float(plan["attachment_stiffness"]),
            )

    def graph_rows(self):
        # Absent constraints are specialized away. Supply a valid unused
        # tensor for each field so the graph signature stays fixed.
        empty = _array(qd.i32, (1,))
        unused = ConstraintRows(empty, empty, empty, empty, empty, 0.0)
        return (
            self.seam is not None,
            ConstraintRows(*self.seam) if self.seam is not None else unused,
            self.attachment is not None,
            ConstraintRows(*self.attachment) if self.attachment is not None else unused,
        )

    def apply(self, pos, body, out):
        if self.seam is not None:
            _seam_force(pos, out, *self.seam)
        if self.attachment is not None:
            _attachment_force(pos, body, out, *self.attachment)
