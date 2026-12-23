# Copyright (c) Meta Platforms, Inc. and affiliates.
# Portions of this file are derived from the "mochi" physics library (mochi_core / mochi_physics) of
# https://github.com/facebookresearch/project_superdex, licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Modified by the Eden authors: ported from C++ to Python
# and hosted on Genesis.
# SPDX-License-Identifier: Apache-2.0
"""Mesh locality reordering (Reverse Cuthill-McKee) and area-preserving boundary surface subsampling.

Ported from Project SuperDex v1.2.0:
- ``mochi_core/src/numbering/rcm.cpp`` (``RenumberByRCM``)
- ``mochi_core/src/geometry/model_utils.cpp`` (``ReorderForLocality``)
- ``mochi_physics/src/mochi_discretization_functions.cpp`` (``SelectActiveBoundaryFaceIndices``)
- ``mochi_physics/src/mochi_discretization_components.h`` (``CActiveBoundaryFaces::UpdateWeights``)
"""

import math
from typing import Literal

import numpy as np

# Fixed deterministic seed matching upstream SuperDex (`kSubsamplingSeed = 21`).
SUBSAMPLING_SEED = 21


def renumber_by_rcm(adj: list[list[int]]) -> np.ndarray:
    """Reverse Cuthill-McKee ordering of an undirected graph given by adjacency lists.

    Uses the George-Liu pseudo-peripheral starting vertex heuristic per connected component, breaking ties by
    ``(degree, label)``. Returns ``old_from_new`` of length ``len(adj)`` such that output vertex ``i`` corresponds
    to input vertex ``old_from_new[i]``.
    """
    n = len(adj)
    if n == 0:
        return np.zeros((0,), dtype=np.int64)

    # Deduplicate neighbors and exclude self-loops once so BFS visits each edge at most once.
    neighbors: list[list[int]] = []
    degree = [0] * n
    for v in range(n):
        seen = set(adj[v])
        seen.discard(v)
        nbrs = list(seen)
        neighbors.append(nbrs)
        degree[v] = len(nbrs)

    def by_degree(node: int) -> tuple[int, int]:
        return (degree[node], node)

    perm: list[int] = []
    is_visited = [False] * n

    def search(root: int, component_begin: int) -> tuple[int, int]:
        for i in range(component_begin, len(perm)):
            is_visited[perm[i]] = False
        del perm[component_begin:]

        perm.append(root)
        is_visited[root] = True
        num_levels = 0
        level_begin = component_begin
        level_end = component_begin
        head = component_begin
        while head < len(perm):
            if head == level_end:
                num_levels += 1
                level_begin = head
                level_end = len(perm)
            neighbors_begin = len(perm)
            for w in neighbors[perm[head]]:
                if not is_visited[w]:
                    is_visited[w] = True
                    perm.append(w)
            if len(perm) - neighbors_begin > 1:
                perm[neighbors_begin:] = sorted(perm[neighbors_begin:], key=by_degree)
            head += 1

        candidate = min(perm[level_begin:], key=by_degree)
        return num_levels, candidate

    for v in range(n):
        if is_visited[v]:
            continue
        component_begin = len(perm)
        search(v, component_begin)
        root = min(perm[component_begin:], key=by_degree)
        prev_levels = 0
        while True:
            num_levels, candidate = search(root, component_begin)
            if num_levels <= prev_levels:
                break
            prev_levels = num_levels
            root = candidate

    perm.reverse()
    return np.asarray(perm, dtype=np.int64)


def reorder_for_locality(
    verts: np.ndarray,
    elems: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reorder mesh nodes (RCM) and elements (lexicographic) for memory locality.

    For a triangle (``elems.shape[1] == 3``) or tetrahedral (``elems.shape[1] == 4``) mesh, distinct node
    positions are labeled lexicographically by ``(x, y, z)``, renumbered by Reverse Cuthill-McKee on the
    position-element adjacency graph, and elements are renumbered and sorted by their sorted new node indices
    (breaking ties by corner order). Each element preserves its exact corner order, so orientation and winding
    are unchanged. Reordering a mesh twice produces the same result as once.

    Polylines (``elems.shape[1] == 2``) are returned unchanged with the identity permutation.

    Parameters
    ----------
    verts : np.ndarray, shape (N, 3)
        Vertex rest coordinates.
    elems : np.ndarray, shape (E, K)
        Element connectivity with ``K in (2, 3, 4)``.

    Returns
    -------
    reordered_verts : np.ndarray, shape (N, 3)
        Vertices in the new locality order (same dtype as input).
    reordered_elems : np.ndarray, shape (E, K)
        Elements with renumbered node indices, sorted for locality (same dtype as input).
    old_from_new : np.ndarray, shape (N,), dtype int64
        Permutation such that ``reordered_verts[i] == verts[old_from_new[i]]``.
    """
    verts_arr = np.asarray(verts)
    elems_arr = np.asarray(elems)
    if verts_arr.ndim != 2 or verts_arr.shape[1] != 3:
        raise ValueError(f"`verts` must have shape (N, 3), got {verts_arr.shape}.")
    if elems_arr.ndim != 2 or elems_arr.shape[1] not in (2, 3, 4):
        raise ValueError(f"`elems` must have shape (E, K) with K in (2, 3, 4), got {elems_arr.shape}.")

    n_nodes = verts_arr.shape[0]
    n_elems, nodes_per_elem = elems_arr.shape
    if n_elems > 0:
        min_idx = int(elems_arr.min())
        max_idx = int(elems_arr.max())
        if min_idx < 0 or max_idx >= n_nodes:
            raise ValueError(
                f"`elems` contains out-of-range vertex index (min={min_idx}, max={max_idx}, n_nodes={n_nodes})."
            )

    if nodes_per_elem == 2 or n_nodes == 0:
        return verts_arr.copy(), elems_arr.copy(), np.arange(n_nodes, dtype=np.int64)

    # Canonicalize node labels by lexicographic order of (x, y, z) so the result is independent of input numbering.
    coords64 = np.asarray(verts_arr, dtype=np.float64)
    old_from_canonical = np.lexsort((coords64[:, 2], coords64[:, 1], coords64[:, 0]))
    sorted_coords = coords64[old_from_canonical]

    # Collapse coincident positions into a single graph vertex, keeping coincident nodes in input order.
    is_new_pos = np.ones(n_nodes, dtype=bool)
    if n_nodes > 1:
        is_new_pos[1:] = np.any(sorted_coords[1:] != sorted_coords[:-1], axis=1)
    position_starts = np.flatnonzero(is_new_pos)
    num_positions = len(position_starts)
    position_ends = np.empty(num_positions, dtype=np.int64)
    position_ends[:-1] = position_starts[1:]
    position_ends[-1] = n_nodes

    pos_ids_canonical = np.cumsum(is_new_pos, dtype=np.int64) - 1
    position_from_old = np.empty(n_nodes, dtype=np.int64)
    position_from_old[old_from_canonical] = pos_ids_canonical

    # Build the undirected position adjacency graph from elements.
    adj: list[list[int]] = [[] for _ in range(num_positions)]
    if n_elems > 0:
        pos_elems = position_from_old[elems_arr]
        src_chunks = []
        dst_chunks = []
        for a in range(nodes_per_elem):
            for b in range(a + 1, nodes_per_elem):
                pa = pos_elems[:, a]
                pb = pos_elems[:, b]
                diff = pa != pb
                if diff.any():
                    src_chunks.append(pa[diff])
                    dst_chunks.append(pb[diff])
                    src_chunks.append(pb[diff])
                    dst_chunks.append(pa[diff])
        if src_chunks:
            src = np.concatenate(src_chunks)
            dst = np.concatenate(dst_chunks)
            # Deduplicate edges in vectorized form before populating adjacency lists.
            edge_keys = src * num_positions + dst
            _, uniq_idx = np.unique(edge_keys, return_index=True)
            for u, v in zip(src[uniq_idx].tolist(), dst[uniq_idx].tolist()):
                adj[u].append(v)

    pos_order = renumber_by_rcm(adj)

    # Expand each RCM-ordered position back to its original node indices (preserving input order for coincident nodes).
    if num_positions == n_nodes:
        old_from_new = old_from_canonical[pos_order].astype(np.int64, copy=False)
    else:
        chunks = [old_from_canonical[position_starts[p] : position_ends[p]] for p in pos_order.tolist()]
        old_from_new = np.concatenate(chunks).astype(np.int64, copy=False)

    new_from_old = np.empty(n_nodes, dtype=np.int64)
    new_from_old[old_from_new] = np.arange(n_nodes, dtype=np.int64)

    reordered_verts = verts_arr[old_from_new].copy()
    if n_elems == 0:
        reordered_elems = elems_arr.copy()
    else:
        corner_nodes = new_from_old[elems_arr]
        ascending_nodes = np.sort(corner_nodes, axis=1)
        # Lexicographic sort by (ascending_nodes, corner_nodes); np.lexsort sorts by last key first.
        sort_keys = [corner_nodes[:, k] for k in range(nodes_per_elem - 1, -1, -1)] + [
            ascending_nodes[:, k] for k in range(nodes_per_elem - 1, -1, -1)
        ]
        elem_order = np.lexsort(sort_keys)
        reordered_elems = corner_nodes[elem_order].astype(elems_arr.dtype, copy=False)

    return reordered_verts, reordered_elems, old_from_new


def mesh_bandwidth(elems: np.ndarray) -> int:
    """Maximum vertex-index span ``max(e) - min(e)`` over all elements of a mesh (0 if empty)."""
    elems_arr = np.asarray(elems)
    if elems_arr.size == 0:
        return 0
    return int((elems_arr.max(axis=1) - elems_arr.min(axis=1)).max())


def _ordered_pivotal_sample(probabilities: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """Round inclusion probabilities summing to count to a fixed-size sample, preserving each marginal.

    Combine neighboring fractional entries until one becomes 0 or 1. Carry the other forward, so the number
    selected in any prefix differs from its expected count by less than one. Independent pair draws avoid a
    shared periodic offset on ring and grid meshes.
    """
    selected = probabilities >= 1.0
    fractional = np.flatnonzero((probabilities > 0.0) & ~selected)
    if not fractional.size:
        return np.flatnonzero(selected)

    carry = fractional[0]
    a = probabilities[carry]
    for i, u in zip(fractional[1:], rng.random(len(fractional) - 1)):
        b = probabilities[i]
        if a + b < 1.0:
            # The survivor carries the entire probability of the pair.
            if u * (a + b) < b:
                carry = i
            a += b
        else:
            # Select one face now. The survivor carries the excess above one.
            if u * ((1.0 - a) + (1.0 - b)) < 1.0 - b:
                selected[carry] = True
                carry = i
            else:
                selected[i] = True
            a = a + b - 1.0

    # The remaining probability is zero or one up to rounding.
    selected[carry] = np.count_nonzero(selected) < count
    return np.flatnonzero(selected)


def subsample_surface_faces(
    areas: np.ndarray,
    density: float,
    strategy: Literal["uniform", "area_proportional"] = "uniform",
    seed: int = SUBSAMPLING_SEED,
) -> tuple[np.ndarray | None, float | np.ndarray]:
    """Select an active subset of boundary faces and compute the area-preserving weight scale.

    Parameters
    ----------
    areas : np.ndarray, shape (F,)
        Non-negative face measures (area or twice-area; only ratios matter).
    density : float
        Target fraction of faces to retain, in ``(0, 1]``. When ``1.0``, returns ``(None, 1.0)`` without subsampling.
    strategy : {"uniform", "area_proportional"}, optional
        - ``"uniform"``: equal inclusion probabilities, stratified in face order.
        - ``"area_proportional"``: inclusion probabilities proportional to area, capped at one.
          Selected faces are weighted by inverse inclusion probability.
    seed : int, optional
        Deterministic RNG seed. Default is ``21`` (upstream SuperDex ``kSubsamplingSeed``).

    Returns
    -------
    active_idx : np.ndarray | None
        Sorted indices of active faces, or ``None`` when all faces are active.
    area_scale : float or np.ndarray
        Multiply the selected areas by this scalar or aligned vector to recover the total surface area.
    """
    if not (0.0 < density <= 1.0):
        raise ValueError(f"`boundary_subsampling_density` must lie in (0, 1], got {density}.")
    if strategy not in ("uniform", "area_proportional"):
        raise ValueError(f"`boundary_subsampling_strategy` must be 'uniform' or 'area_proportional', got {strategy!r}.")
    areas_arr = np.asarray(areas, dtype=np.float64)
    n_faces = len(areas_arr)
    if n_faces == 0 or density >= 1.0:
        return None, 1.0

    n_active = max(1, min(n_faces, math.ceil(n_faces * density)))
    if n_active >= n_faces:
        return None, 1.0

    rng = np.random.default_rng(seed)
    if strategy == "area_proportional":
        positive = np.flatnonzero(areas_arr > 0.0)
        if positive.size <= n_active:
            # All positive faces fit. Pad the budget with zero-weight faces without dividing by zero.
            padding = np.flatnonzero(areas_arr == 0.0)[: n_active - positive.size]
            return np.sort(np.concatenate((positive, padding))), 1.0

        # Find the area represented by one draw. Faces above that threshold are certain selections
        # and retain their own area. Each remaining draw represents an equal share of the rest.
        # Sum smallest first so removing very large faces cannot erase the smaller ones by cancellation.
        ordered = np.sort(areas_arr[positive])
        remaining = np.cumsum(ordered)[-n_active:]
        threshold = np.min(remaining / np.arange(1, n_active + 1))
        probabilities = np.minimum(areas_arr / threshold, 1.0)
        active_idx = _ordered_pivotal_sample(probabilities, n_active, rng)
        return active_idx, 1.0 / probabilities[active_idx]

    if n_faces % n_active == 0:
        # Preserve the seeded one-per-window draw when every window has equal width.
        width = n_faces // n_active
        active_idx = np.arange(n_active, dtype=np.int64) * width + rng.integers(width, size=n_active)
    else:
        active_idx = _ordered_pivotal_sample(np.full(n_faces, n_active / n_faces), n_active, rng)

    total_area = float(areas_arr.sum())
    active_area = float(areas_arr[active_idx].sum())
    if active_area == 0.0 and total_area > 0.0:
        # A uniform draw can land entirely on degenerate faces. Keep the sample count and sorted indices.
        replacement = np.argmax(areas_arr)
        active_idx[0] = replacement
        active_idx.sort()
        active_area = float(areas_arr[replacement])
    area_scale = (total_area / active_area) if active_area > 0.0 else 1.0
    return active_idx, area_scale
