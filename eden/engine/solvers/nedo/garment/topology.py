# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c.
import numpy as np
import torch
from scipy import sparse

from eden.engine.solvers.nedo.constraints import stitched_filters
from eden.engine.solvers.nedo.model import bending_edges


def mesh_topology(faces: torch.Tensor):
    """Use the solver's hinges in the lexicographic edge order of the recorded network."""
    rows = bending_edges(faces.cpu().numpy())
    rows[:, 2:].sort(axis=1)
    rows = rows[np.lexsort((rows[:, 3], rows[:, 2]))]
    edges = torch.as_tensor(rows[:, 2:].copy(), device=faces.device)
    hinges = torch.as_tensor(rows[rows[:, 1] >= 0], device=faces.device)
    return edges, hinges


def vertex_incidence(elements, vertices):
    rows = np.repeat(np.arange(len(elements)), elements.shape[1])
    cols = elements.ravel()
    return sparse.csr_matrix((np.ones(len(cols), dtype=bool), (rows, cols)), shape=(len(elements), vertices))


def sparse_pair_keys(matrix):
    matrix.eliminate_zeros()
    matrix.sort_indices()
    entries = matrix.tocoo()
    return torch.from_numpy(entries.row.astype(np.int64) * matrix.shape[1] + entries.col)


def contact_filter_keys(faces, edges, vertex_count, rings, stitches=None):
    f, e = faces.cpu().numpy(), edges.cpu().numpy()
    if stitches is not None:
        indices, ratios = stitches
        vt, ee = stitched_filters(vertex_count, f, e, rings, indices.cpu().numpy(), ratios.cpu().numpy())
    else:
        face_vertices = vertex_incidence(f, vertex_count)
        edge_vertices = vertex_incidence(e, vertex_count)
        adjacent = edge_vertices.T @ edge_vertices
        near = sparse.eye(vertex_count, dtype=bool, format="csr")
        for _ in range(rings - 1):
            near = near @ adjacent
        vt = near @ face_vertices.T
        ee = edge_vertices @ near @ edge_vertices.T
    ee.setdiag(False)
    return tuple(sparse_pair_keys(matrix.tocsr()).to(faces.device) for matrix in (vt, ee))
