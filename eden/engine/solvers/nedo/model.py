"""Host-side model of the NeDO solver: the static arrays of every cloth and solid of one scene.

:func:`build_model` runs once per scene, on the host, in numpy. It takes the scene's NeDO objects in order (each a
:class:`ClothMesh` or a :class:`SolidMesh`, from the helpers in :mod:`eden.engine.solvers.nedo.morphs` or from a mesh)
and returns a :class:`NedoModel`: particles, element arrays with their rest shapes and materials, the per-particle
incidence lists of the force gather, the NeDO graph, the normalisation groups and the rest frames. Rest geometry is
computed in float64 from the float32 particle positions and stored as float32; integer arrays are int32.

The arrays equal what Newton 1.8.0's ``ModelBuilder`` (``add_cloth_mesh``, ``add_cloth_grid``, ``add_soft_grid``,
``add_soft_mesh``, then ``finalize``) and the bind of PR 8's ``NeDODeformable`` compute for the same calls;
``tests/engine/solvers/nedo/test_model.py`` checks them against recordings of both. Newton computes the rest shapes of
solids in float32, so there they agree to a few ulp. Unlike Newton, which drops the element or skips the extra
triangle with a warning, build_model raises on a degenerate triangle, a tet of non-positive volume or a non-manifold
edge.

Layout
------
Particles are numbered object after object, in the order of ``objects``. Within one object the order is the order of
the object's vertices. Each element kind is numbered the same way, in the order Newton's builder appends them:

- a cloth adds its triangles (its faces, in order), then its bending edges, then its springs;
- a solid adds its tets, then its surface triangles (zero stiffness by default, used by contact and the rest
  frames), then the bending edges of its surface.

``object_*_start`` / ``object_*_end`` give each object's range of particles, triangles, edges, tets and springs.

Bending edges follow Newton's ``MeshAdjacency``: rows ``(o0, o1, v0, v1)``, the shared edge ``v0 - v1`` with the two
opposite vertices, ``o1 = -1`` on a boundary edge; edges in order of their first appearance in the object's faces.

Force slots and incidence. The force pass writes the per-vertex force of each element into an element-local slot and
then sums, per particle, the slots that touch it in a fixed order (no float atomics). Only elements that the force
pass evaluates get slots: triangles and tets unless ``mu <= 0`` and ``lambda <= 0``, bending edges with ``ke > 0`` and
two opposite vertices, and every spring (the skip rules of PR 8's ``accumulate_*`` kernels). Their ids are in
``tri_force``, ``edge_force``, ``tet_force`` and ``spring_force`` (ascending). The slot of local vertex ``i`` of the
``k``-th entry of a list is ``<kind>_slot_base + k * arity + i`` with arity 3 (triangle), 4 (edge, in the order
``o0, o1, v0, v1``), 4 (tet) and 2 (spring), the kinds in that order; ``slot_count`` slots in all. Particle ``p``
sums ``incidence_slots[incidence_offsets[p]:incidence_offsets[p + 1]]``, which are ascending: by kind, then element,
then local vertex.

NeDO graph. One node per particle; the undirected pairs are the unique triangle and tet edges (bending edges, springs
and contacts add none). ``graph_source`` / ``graph_target`` list both directions of every pair plus a self loop per
node, stably sorted by target, so ``graph_row_ptr`` is a CSR by target: the in-neighbours of node ``i`` (itself
included) are ``graph_source[graph_row_ptr[i]:graph_row_ptr[i + 1]]``. ``rest_edge[e] = rest[source[e]] -
rest[target[e]]`` and ``rest_frame[p]`` (columns ``u, v, N``) are taken at the build positions, with up axis 2.

Groups. ``scale_by="object"``: one group per object, cloths numbered first and solids after them (each in scene order),
which is the order of PR 8's ``object_groups``; ``scale_by="world"``: group 0 for every particle. A particle is free
(moved by the optimizer) when it is active and its mass is positive.

Environments. The model has no environment axis: every environment of a scene holds the same objects with the same
rest shapes, and only the state differs. Batched arrays put the environment last, so per-group data is ``[G, B]`` and
the group of particle ``p`` in environment ``b`` is ``(particle_group[p], b)``.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

ACTIVE = 1
"""Bit of ``particle_flags``, clear on a pinned particle (Newton's ``ParticleFlags.ACTIVE``). A particle moves when the
bit is set and its mass is positive."""

UP_AXIS = 2
"""Up axis of the rest frames: Z, the same in Genesis and Newton."""

REFERENCE_TILT = 0.1
"""Share of the side axis in the reference direction of a rest frame's tangent (PR 8 ``deformable.py``)."""

TRI_ARITY, EDGE_ARITY, TET_ARITY, SPRING_ARITY = 3, 4, 4, 2
"""Force slots per element of each kind (see "Force slots and incidence" above)."""

# Newton's TetMesh.compute_surface_triangles: the four faces of tet (v0, v1, v2, v3), wound outwards.
_TET_FACES = np.array([[0, 2, 1], [1, 2, 3], [0, 1, 3], [0, 3, 2]])

ScaleBy = Literal["object", "world"]


def _float_rows(name: str, value, columns: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != columns:
        raise ValueError(f"'{name}' must have shape (n, {columns}), got {array.shape}.")
    if not np.isfinite(array).all():
        rows = np.unique(np.nonzero(~np.isfinite(array))[0])[:10].tolist()
        raise ValueError(f"'{name}' has non-finite values in rows {rows}.")
    return np.ascontiguousarray(array)


def _index_rows(name: str, value, columns: int, count: int) -> np.ndarray:
    array = np.asarray(value)
    if array.size == 0:
        return np.zeros((0, columns), dtype=np.int64)
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"'{name}' must hold integer vertex indices, got dtype {array.dtype}.")
    if array.ndim != 2 or array.shape[1] != columns:
        raise ValueError(f"'{name}' must have shape (m, {columns}), got {array.shape}.")
    array = array.astype(np.int64)
    bad = (array < 0) | (array >= count)
    if bad.any():
        row = int(np.nonzero(bad.any(axis=1))[0][0])
        raise ValueError(
            f"'{name}' row {row} is {array[row].tolist()}: indices must be in [0, {count}) for an object with "
            f"{count} vertices."
        )
    repeated = np.sort(array, axis=1)
    repeated = (repeated[:, 1:] == repeated[:, :-1]).any(axis=1)
    if repeated.any():
        row = int(np.nonzero(repeated)[0][0])
        raise ValueError(f"'{name}' row {row} is {array[row].tolist()}: an element repeats a vertex.")
    return np.ascontiguousarray(array)


def _per_vertex(name: str, value, count: int, dtype) -> np.ndarray:
    array = np.asarray(value, dtype=dtype)
    if array.ndim == 0:
        return np.full(count, array, dtype=dtype)
    if array.shape != (count,):
        raise ValueError(f"'{name}' must be a scalar or have shape ({count},), got {array.shape}.")
    return array.copy()


def _per_element(name: str, value, count: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        return np.full(count, float(array))
    if array.shape != (count,):
        raise ValueError(f"'{name}' must be a scalar or have shape ({count},), got {array.shape}.")
    return array.copy()


def _check_masses(name: str, masses: np.ndarray) -> None:
    if not np.isfinite(masses).all() or (masses < 0.0).any():
        row = int(np.nonzero(~np.isfinite(masses) | (masses < 0.0))[0][0])
        raise ValueError(f"'{name}' must be finite and >= 0; vertex {row} has {masses[row]}.")


@dataclass(frozen=True, eq=False)
class ClothMesh:
    """One cloth: a triangle surface, as one ``add_cloth_mesh`` or ``add_cloth_grid`` call gives Newton.

    Parameter names and defaults are Newton's (``ModelBuilder.default_*``).

    Args:
        positions: (n, 3) world positions at build [m], rounded to float32.
        faces: (t, 3) vertex indices of the triangles, counter-clockwise seen from the front.
        density: Area density [kg/m^2]: each triangle gives ``density * area / 3`` to each of its vertices. Give
            either ``density`` or ``masses``.
        masses: (n,) particle masses [kg] that replace the lumped ones (``add_cloth_grid`` sets them).
        active: (n,) False for a pinned particle (Newton's ``ACTIVE`` flag clear); None means all active.
        radius: Contact radius [m], scalar or (n,).
        velocity: Initial velocity [m/s], (3,) or (n, 3).
        tri_ke, tri_ka, tri_kd: Membrane stiffness ``mu`` and ``lambda`` [N/m] and damping.
        edge_ke, edge_kd: Bending stiffness and damping.
        flat_bending_rest: Use zero rest dihedral angles, including for curved rest panels.
        add_springs: Add a spring per bending stencil pair, as ``add_cloth_mesh(add_springs=True)``.
        spring_ke, spring_kd: Spring stiffness and damping.
        label: Name of the object, for messages.
    """

    positions: np.ndarray
    faces: np.ndarray
    density: float | None = None
    masses: np.ndarray | None = None
    active: np.ndarray | None = None
    radius: float | np.ndarray = 0.1
    velocity: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0)
    tri_ke: float = 100.0
    tri_ka: float = 100.0
    tri_kd: float = 10.0
    edge_ke: float = 100.0
    edge_kd: float = 0.0
    add_springs: bool = False
    spring_ke: float = 100.0
    spring_kd: float = 0.0
    label: str = "cloth"
    flat_bending_rest: bool = False

    def __post_init__(self) -> None:
        positions = _float_rows(f"{self.label}.positions", self.positions, 3)
        count = len(positions)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "faces", _index_rows(f"{self.label}.faces", self.faces, 3, count))
        if len(self.faces) == 0:
            raise ValueError(f"Cloth '{self.label}' has no faces; a cloth needs at least one triangle.")
        if (self.density is None) == (self.masses is None):
            raise ValueError(
                f"Cloth '{self.label}' needs exactly one of density (area density, kg/m^2) and masses (per particle, "
                f"kg); got density={self.density!r} and masses {'given' if self.masses is not None else 'None'}."
            )
        _common_particle_fields(self, count)


@dataclass(frozen=True, eq=False)
class SolidMesh:
    """One solid: a tet mesh, as one ``add_soft_mesh`` or ``add_soft_grid`` call gives Newton.

    Args:
        positions: (n, 3) world positions at build [m], rounded to float32.
        tets: (k, 4) vertex indices of the tets, positive volume (``(x1 - x0) . ((x2 - x0) x (x3 - x0)) > 0``).
        surface: (s, 3) surface triangles. None derives them from ``tets`` as Newton's
            ``TetMesh.compute_surface_triangles`` does (the faces of one tet only, wound outwards).
        density: Density [kg/m^3]: each tet gives ``density * volume / 4`` to each of its vertices. Ignored when
            ``masses`` is given.
        masses: (n,) particle masses [kg] that replace the lumped ones (``add_soft_grid`` sets them).
        active: (n,) False for a pinned particle; None means all active.
        radius: Contact radius [m], scalar or (n,).
        velocity: Initial velocity [m/s], (3,) or (n, 3).
        k_mu, k_lambda, k_damp: Lame parameters [Pa] and damping [Pa s], scalar or (k,).
        tri_ke, tri_ka, tri_kd: Membrane material of the surface triangles; 0 makes them contact-only.
        add_surface_edges: Add the bending edges of the surface (Newton's ``add_surface_mesh_edges``).
        edge_ke, edge_kd: Bending material of those edges.
        label: Name of the object, for messages.
    """

    positions: np.ndarray
    tets: np.ndarray
    surface: np.ndarray | None = None
    density: float = 1.0
    masses: np.ndarray | None = None
    active: np.ndarray | None = None
    radius: float | np.ndarray = 0.1
    velocity: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0)
    k_mu: float | np.ndarray = 1.0e3
    k_lambda: float | np.ndarray = 1.0e3
    k_damp: float | np.ndarray = 0.0
    tri_ke: float = 0.0
    tri_ka: float = 0.0
    tri_kd: float = 0.0
    add_surface_edges: bool = True
    edge_ke: float = 0.0
    edge_kd: float = 0.0
    label: str = "solid"

    def __post_init__(self) -> None:
        positions = _float_rows(f"{self.label}.positions", self.positions, 3)
        count = len(positions)
        object.__setattr__(self, "positions", positions)
        tets = _index_rows(f"{self.label}.tets", self.tets, 4, count)
        if len(tets) == 0:
            raise ValueError(f"Solid '{self.label}' has no tets; a solid needs at least one tetrahedron.")
        object.__setattr__(self, "tets", tets)
        surface = surface_triangles(tets) if self.surface is None else self.surface
        object.__setattr__(self, "surface", _index_rows(f"{self.label}.surface", surface, 3, count))
        for name in ("k_mu", "k_lambda", "k_damp"):
            object.__setattr__(self, name, _per_element(f"{self.label}.{name}", getattr(self, name), len(tets)))
        _common_particle_fields(self, count)


def _common_particle_fields(mesh: ClothMesh | SolidMesh, count: int) -> None:
    label = mesh.label
    if mesh.masses is not None:
        masses = _per_vertex(f"{label}.masses", mesh.masses, count, np.float64)
        _check_masses(f"{label}.masses", masses)
        object.__setattr__(mesh, "masses", masses)
    active = np.ones(count, dtype=bool) if mesh.active is None else np.asarray(mesh.active)
    if active.dtype != bool or active.shape != (count,):
        raise ValueError(
            f"'{label}.active' must be a bool array of shape ({count},), got {active.dtype} {active.shape}."
        )
    object.__setattr__(mesh, "active", active.copy())
    radius = _per_vertex(f"{label}.radius", mesh.radius, count, np.float32)
    if not np.isfinite(radius).all() or (radius < 0.0).any():
        raise ValueError(f"'{label}.radius' must be finite and >= 0, got min {radius.min()}.")
    object.__setattr__(mesh, "radius", radius)
    velocity = np.asarray(mesh.velocity, dtype=np.float32)
    velocity = np.broadcast_to(velocity, (count, 3)) if velocity.shape == (3,) else velocity
    object.__setattr__(mesh, "velocity", _float_rows(f"{label}.velocity", velocity, 3))


def surface_triangles(tets: np.ndarray) -> np.ndarray:
    """Faces that belong to one tet only, wound outwards, in tet order: Newton's
    ``TetMesh.compute_surface_triangles``. (k, 4) -> (s, 3) int64.
    """
    tets = np.asarray(tets, dtype=np.int64).reshape(-1, 4)
    if len(tets) == 0:
        return np.zeros((0, 3), dtype=np.int64)
    faces = tets[:, _TET_FACES].reshape(-1, 3)
    _, inverse, counts = np.unique(np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True)
    return faces[counts[inverse.reshape(-1)] == 1]


# --- rest geometry (Newton's newton/_src/geometry/rest_shape.py, in float64) ---


def _normalize(vectors: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    lengths[lengths == 0.0] = 1.0
    return vectors / lengths


def triangle_rest(positions: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rest shape of triangles: the edge matrix ``D`` (t, 2, 2) in each triangle's own 2D basis, and the area (t,)."""
    x = positions.astype(np.float64)
    p = x[triangles[:, 0]]
    qp, rp = x[triangles[:, 1]] - p, x[triangles[:, 2]] - p
    normal = _normalize(np.cross(qp, rp))
    e1 = _normalize(qp)
    e2 = _normalize(np.cross(normal, e1))
    basis = np.swapaxes(np.stack((e1, e2), axis=-1), -2, -1) @ np.stack((qp, rp), axis=-1)
    return basis, np.linalg.det(basis) / 2.0


def tet_rest(positions: np.ndarray, tets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rest shape of tets: the edge matrix ``Dm = [x1 - x0, x2 - x0, x3 - x0]`` (k, 3, 3) and the signed volume."""
    x = positions.astype(np.float64)
    p = x[tets[:, 0]]
    matrices = np.stack((x[tets[:, 1]] - p, x[tets[:, 2]] - p, x[tets[:, 3]] - p), axis=-1)
    return matrices, np.linalg.det(matrices) / 6.0


def dihedral_angles(positions: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Signed rest angle of bending edges ``(o0, o1, v0, v1)`` between triangles ``(o0, v0, v1)`` and
    ``(o1, v1, v0)``; 0 for a boundary edge.
    """
    x = positions.astype(np.float64)
    angle = np.zeros(len(edges))
    inner = (edges[:, 0] != -1) & (edges[:, 1] != -1)
    o0, o1, v0, v1 = (x[edges[inner, c]] for c in range(4))
    n1 = _normalize(np.cross(v0 - o0, v1 - o0))
    n2 = _normalize(np.cross(v1 - o1, v0 - o1))
    edge = _normalize(v1 - v0)
    cos_theta = np.clip((n1 * n2).sum(axis=-1), -1.0, 1.0)
    sin_theta = (np.cross(n1, n2) * edge).sum(axis=-1)
    angle[inner] = np.arctan2(sin_theta, cos_theta)
    return angle


def bending_edges(triangles: np.ndarray, label: str = "mesh", *, contact_only: bool = False) -> np.ndarray:
    """Bending edges ``(o0, o1, v0, v1)`` of a triangle mesh in order of first appearance, as Newton's
    ``MeshAdjacency``: each triangle's local edges are ``(v0, v1 | v2)``, ``(v1, v2 | v0)``, ``(v2, v0 | v1)``; the
    first triangle of an edge gives ``o0, v0, v1``, the second ``o1``; ``o1 = -1`` on a boundary. (e, 4) int64.
    """
    tris = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if len(tris) == 0:
        return np.zeros((0, 4), dtype=np.int64)
    entry_v0 = tris.reshape(-1)
    entry_v1 = tris[:, [1, 2, 0]].reshape(-1)
    entry_opposite = tris[:, [2, 0, 1]].reshape(-1)
    keys = np.stack((np.minimum(entry_v0, entry_v1), np.maximum(entry_v0, entry_v1)), axis=1)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    remap = np.empty(len(first), dtype=np.int64)
    remap[np.argsort(first, kind="stable")] = np.arange(len(first))
    entry_edge = remap[inverse]
    order = np.argsort(entry_edge, kind="stable")  # entries of each edge, in entry order
    counts = np.bincount(entry_edge, minlength=len(first))
    if not contact_only and (counts > 2).any():
        edge = int(np.nonzero(counts > 2)[0][0])
        entries = order[np.cumsum(counts)[edge] - counts[edge] :][: counts[edge]]
        raise ValueError(
            f"Mesh '{label}' has a non-manifold edge ({entry_v0[entries[0]]}, {entry_v1[entries[0]]}): "
            f"it is shared by {counts[edge]} triangles {sorted(set((entries // 3).tolist()))}, at most 2 are allowed.\n"
            "Fix: split the mesh at that edge, or remove the extra faces (e.g. trimesh's "
            "`mesh.update_faces(mesh.unique_faces())`, then check `mesh.is_winding_consistent`)."
        )
    rank = np.arange(len(order)) - np.repeat(np.cumsum(counts) - counts, counts)
    edges = np.full((len(first), 4), -1, dtype=np.int64)
    side0 = order[rank == 0]
    # A non-manifold contact edge has two endpoints but no unique pair of opposite vertices.
    # Preserve a single collision edge without inventing a bending hinge.
    side1 = order[(rank == 1) & (counts[entry_edge[order]] == 2)]
    edges[entry_edge[side0], 0] = entry_opposite[side0]
    edges[entry_edge[side0], 2] = entry_v0[side0]
    edges[entry_edge[side0], 3] = entry_v1[side0]
    edges[entry_edge[side1], 1] = entry_opposite[side1]
    return edges


def _bending_springs(edges: np.ndarray) -> list[tuple[int, int]]:
    """Spring pairs of ``add_cloth_mesh(add_springs=True)``, in the iteration order of Newton's Python set."""
    pairs: set[tuple[int, int]] = set()
    for i, j, k, m in edges.tolist():
        pairs.add((min(k, m), max(k, m)))
        if i != -1:
            pairs.add((min(i, k), max(i, k)))
            pairs.add((min(i, m), max(i, m)))
        if j != -1:
            pairs.add((min(j, k), max(j, k)))
            pairs.add((min(j, m), max(j, m)))
        if i != -1 and j != -1:
            pairs.add((min(i, j), max(i, j)))
    return list(pairs)


# --- NeDO bind (PR 8 deformable.py and network.py) ---


def element_edges(triangles: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Unique undirected particle pairs (m, 2) of the triangle and tet edges, smaller index first, sorted."""
    pairs = []
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    tets = np.asarray(tets, dtype=np.int64).reshape(-1, 4)
    if len(triangles):
        pairs += [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
    if len(tets):
        pairs += [tets[:, [a, b]] for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))]
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.unique(np.sort(np.concatenate(pairs), axis=1), axis=0)


def nedo_graph(pairs: np.ndarray, node_count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Directed graph of PR 8's ``Graph``: both directions of every pair plus a self loop per node, stably sorted by
    target. Returns ``(source, target, row_ptr)``, int64, ``row_ptr`` of length ``node_count + 1``.
    """
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    loops = np.arange(node_count, dtype=np.int64)
    source = np.concatenate((pairs[:, 0], pairs[:, 1], loops))
    target = np.concatenate((pairs[:, 1], pairs[:, 0], loops))
    order = np.argsort(target, kind="stable")
    degree = np.bincount(target, minlength=node_count)
    row_ptr = np.concatenate(([0], np.cumsum(degree))).astype(np.int64)
    return source[order], target[order], row_ptr


def rest_frames(rest: np.ndarray, triangles: np.ndarray, up_axis: int = UP_AXIS) -> np.ndarray:
    """Rest frames (p, 3, 3), columns ``u, v, N``, float32: PR 8's ``rest_frames``.

    ``N`` is the normalized sum over the particle's triangles of ``(b - a) x (c - a)``; a particle without a triangle
    gets the axis ``(up + 2) % 3``. ``u`` is ``e_up + 0.1 e_side`` projected onto the tangent plane (``e_side``
    projected instead when that is shorter than 1e-3), normalized; ``v = N x u``. Float64, summed in triangle order.
    """
    points = np.asarray(rest, dtype=np.float32).astype(np.float64)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    normal = np.zeros_like(points)
    if len(triangles):
        a, b, c = (points[triangles[:, k]] for k in range(3))
        np.add.at(normal, triangles.reshape(-1), np.repeat(np.cross(b - a, c - a), 3, axis=0))
    axes = np.eye(3)
    up, side, other = axes[up_axis], axes[(up_axis + 1) % 3], axes[(up_axis + 2) % 3]
    length = np.linalg.norm(normal, axis=-1, keepdims=True)
    normal = np.where(length > 0, normal / np.maximum(length, 1e-300), other)
    reference = up + REFERENCE_TILT * side
    tangent = reference - (normal @ reference)[:, None] * normal
    fallback = side - (normal @ side)[:, None] * normal
    tangent = np.where(np.linalg.norm(tangent, axis=-1, keepdims=True) > 1e-3, tangent, fallback)
    u = tangent / np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), 1e-12)
    return np.stack((u, np.cross(normal, u), normal), axis=-1).astype(np.float32)


# --- the model ---


@dataclass(frozen=True, eq=False)
class NedoModel:
    """Static arrays of the NeDO objects of one scene. See the module docstring for the layout.

    P particles, T triangles, E bending edges, K tets, S springs, O objects, G groups, D directed graph edges.
    Float arrays are float32, index arrays int32.

    Attributes
    ----------
        particle_q: (P, 3) positions at build [m]; also the rest positions of the frames and the graph.
        particle_qd: (P, 3) initial velocities [m/s].
        particle_mass, particle_inv_mass: (P,) [kg], [1/kg]; the inverse is 0 for a zero mass.
        particle_radius: (P,) contact radius [m].
        particle_flags: (P,) bit ``ACTIVE`` set on a particle that the solver moves.
        particle_free: (P,) bool, active and of positive mass: a node that the optimizer updates.
        particle_object, particle_group: (P,) object and group of each particle.
        tri_indices: (T, 3). tri_poses: (T, 2, 2) inverse rest edge matrix ``Dm^-1``. tri_areas: (T,) [m^2].
        tri_materials: (T, 3) ``(ke, ka, kd)``: ``mu``, ``lambda``, damping.
        edge_indices: (E, 4) ``(o0, o1, v0, v1)``. edge_rest_angle, edge_rest_length: (E,) [rad], [m].
        edge_bending_properties: (E, 2) ``(ke, kd)``.
        tet_indices: (K, 4). tet_poses: (K, 3, 3) ``Dm^-1``. tet_materials: (K, 3) ``(mu, lambda, damping)``.
        spring_indices: (S, 2). spring_rest_length, spring_stiffness, spring_damping: (S,).
        object_kind: (O,) 0 cloth, 1 solid. object_label: object names.
        object_{particle,tri,edge,tet,spring}_{start,end}: (O,) ranges.
        group_count: G. group_free_count: (G,) free particles per group. group_inv_size: (G,) 1 / particles per group.
        tri_force, edge_force, tet_force, spring_force: element ids that the force pass evaluates.
        {tri,edge,tet,spring}_slot_base, slot_count: the slot numbering of the force gather.
        incidence_offsets: (P + 1,). incidence_slots: slots summed by each particle, ascending.
        graph_source, graph_target: (D,) NeDO graph, CSR by target. graph_row_ptr: (P + 1,).
        graph_inv_degree: (P,) 1 / in-degree (self loop included).
        rest_edge: (D, 3) ``particle_q[source] - particle_q[target]``. rest_frame: (P, 3, 3) columns ``u, v, N``.
        up_axis: axis of the rest frames' reference direction (2).
        scale_by: how ``particle_group`` was formed.
    """

    particle_q: np.ndarray
    particle_qd: np.ndarray
    particle_mass: np.ndarray
    particle_inv_mass: np.ndarray
    particle_radius: np.ndarray
    particle_flags: np.ndarray
    particle_free: np.ndarray
    particle_object: np.ndarray
    particle_group: np.ndarray
    tri_indices: np.ndarray
    tri_poses: np.ndarray
    tri_areas: np.ndarray
    tri_materials: np.ndarray
    edge_indices: np.ndarray
    edge_rest_angle: np.ndarray
    edge_rest_length: np.ndarray
    edge_bending_properties: np.ndarray
    tet_indices: np.ndarray
    tet_poses: np.ndarray
    tet_materials: np.ndarray
    spring_indices: np.ndarray
    spring_rest_length: np.ndarray
    spring_stiffness: np.ndarray
    spring_damping: np.ndarray
    object_kind: np.ndarray
    object_label: tuple[str, ...]
    object_particle_start: np.ndarray
    object_particle_end: np.ndarray
    object_tri_start: np.ndarray
    object_tri_end: np.ndarray
    object_edge_start: np.ndarray
    object_edge_end: np.ndarray
    object_tet_start: np.ndarray
    object_tet_end: np.ndarray
    object_spring_start: np.ndarray
    object_spring_end: np.ndarray
    group_count: int
    group_free_count: np.ndarray
    group_inv_size: np.ndarray
    tri_force: np.ndarray
    edge_force: np.ndarray
    tet_force: np.ndarray
    spring_force: np.ndarray
    tri_slot_base: int
    edge_slot_base: int
    tet_slot_base: int
    spring_slot_base: int
    slot_count: int
    incidence_offsets: np.ndarray
    incidence_slots: np.ndarray
    graph_source: np.ndarray
    graph_target: np.ndarray
    graph_row_ptr: np.ndarray
    graph_inv_degree: np.ndarray
    rest_edge: np.ndarray
    rest_frame: np.ndarray
    up_axis: int = UP_AXIS
    scale_by: ScaleBy = "object"

    @property
    def particle_count(self) -> int:
        return len(self.particle_q)

    @property
    def tri_count(self) -> int:
        return len(self.tri_indices)

    @property
    def edge_count(self) -> int:
        return len(self.edge_indices)

    @property
    def tet_count(self) -> int:
        return len(self.tet_indices)

    @property
    def spring_count(self) -> int:
        return len(self.spring_indices)

    @property
    def object_count(self) -> int:
        return len(self.object_kind)


def _raise_degenerate(kind: str, label: str, ids: np.ndarray, values: np.ndarray, local: np.ndarray, what: str) -> None:
    shown = ", ".join(f"{int(i)} {local[i].tolist()} ({what} {values[i]:.3g})" for i in ids[:5])
    more = f" and {len(ids) - 5} more" if len(ids) > 5 else ""
    if kind == "triangle":
        fix = (
            "Fix: remove zero-area faces from the mesh before building (e.g. trimesh's "
            "`mesh.update_faces(mesh.nondegenerate_faces())`), or merge the coincident vertices."
        )
    else:
        fix = (
            "Fix: reorder each listed tet to (v0, v2, v1, v3) if it is inverted, or remove flat tets; a tet "
            "needs (x1 - x0) . ((x2 - x0) x (x3 - x0)) > 0."
        )
    raise ValueError(
        f"Object '{label}' has {len(ids)} {kind}{'' if len(ids) == 1 else 's'} with {what} <= 0: {shown}{more}.\n"
        f"{fix}\nNewton drops such elements with a warning; build_model raises instead, because a dropped element "
        "leaves its vertices without the stiffness and mass that the mesh describes."
    )


def build_model(objects, *, scale_by: ScaleBy = "object") -> NedoModel:
    """Build the :class:`NedoModel` of a scene's NeDO objects, in scene order.

    Args:
        objects: The :class:`ClothMesh` and :class:`SolidMesh` of the scene; particles and elements are numbered in
            this order.
        scale_by: ``"object"``: one normalisation group per object; ``"world"``: one group for all particles.
    """
    objects = list(objects)
    if not objects:
        raise ValueError("build_model needs at least one ClothMesh or SolidMesh; got an empty list.")
    for k, obj in enumerate(objects):
        if not isinstance(obj, (ClothMesh, SolidMesh)):
            raise TypeError(f"objects[{k}] is a {type(obj).__name__}; build_model takes ClothMesh and SolidMesh.")
    if scale_by not in ("object", "world"):
        raise ValueError(f"scale_by must be 'object' or 'world', got {scale_by!r}.")

    q, qd, mass, radius, flags, owner = [], [], [], [], [], []
    tri, tri_pose, tri_area, tri_mat = [], [], [], []
    edge, edge_angle, edge_length, edge_prop = [], [], [], []
    tet, tet_pose, tet_mat = [], [], []
    spring, spring_length, spring_ke, spring_kd = [], [], [], []
    ranges = {key: ([], []) for key in ("particle", "tri", "edge", "tet", "spring")}
    counts = dict.fromkeys(ranges, 0)
    kinds = []

    def open_ranges() -> None:
        for key in ranges:
            ranges[key][0].append(counts[key])

    def close_ranges() -> None:
        for key in ranges:
            ranges[key][1].append(counts[key])

    for index, obj in enumerate(objects):
        offset = counts["particle"]
        x = obj.positions
        n = len(x)
        open_ranges()
        masses = np.zeros(n) if obj.masses is None else obj.masses.copy()

        def add_triangles(
            local: np.ndarray, ke: float, ka: float, kd: float, *, obj=obj, x=x, offset=offset
        ) -> np.ndarray:
            basis, area = triangle_rest(x, local)
            bad = np.nonzero(~(area > 0.0))[0]
            if len(bad):
                _raise_degenerate("triangle", obj.label, bad, area, local, "area")
            tri.append(local + offset)
            tri_pose.append(np.linalg.inv(basis))
            tri_area.append(area)
            tri_mat.append(np.tile(np.array([ke, ka, kd], dtype=np.float64), (len(local), 1)))
            counts["tri"] += len(local)
            return area

        def add_edges(local_tris: np.ndarray, ke: float, kd: float, *, obj=obj, x=x, offset=offset) -> np.ndarray:
            local = bending_edges(local_tris, obj.label, contact_only=isinstance(obj, SolidMesh) and ke == kd == 0)
            edge.append(np.where(local >= 0, local + offset, -1))
            flat = isinstance(obj, ClothMesh) and obj.flat_bending_rest
            edge_angle.append(np.zeros(len(local)) if flat else dihedral_angles(x, local))
            edge_length.append(np.linalg.norm(x[local[:, 3]].astype(np.float64) - x[local[:, 2]], axis=1))
            edge_prop.append(np.tile(np.float32([ke, kd]), (len(local), 1)))
            counts["edge"] += len(local)
            return local

        if isinstance(obj, ClothMesh):
            kinds.append(0)
            area = add_triangles(obj.faces, obj.tri_ke, obj.tri_ka, obj.tri_kd)
            if obj.masses is None:
                np.add.at(masses, obj.faces.reshape(-1), np.repeat(obj.density * area / 3.0, 3))
            local_edges = add_edges(obj.faces, obj.edge_ke, obj.edge_kd)
            if obj.add_springs:
                # global ids: the iteration order of Newton's set depends on the values
                global_edges = np.where(local_edges >= 0, local_edges + offset, -1)
                pairs = np.array(_bending_springs(global_edges), dtype=np.int64).reshape(-1, 2)
                delta = x[pairs[:, 0] - offset] - x[pairs[:, 1] - offset]  # float32, as Newton's add_spring
                spring.append(pairs)
                spring_length.append(np.sqrt((delta * delta).sum(axis=1)))
                spring_ke.append(np.full(len(pairs), obj.spring_ke))
                spring_kd.append(np.full(len(pairs), obj.spring_kd))
                counts["spring"] += len(pairs)
        else:
            kinds.append(1)
            matrices, volume = tet_rest(x, obj.tets)
            bad = np.nonzero(~(volume > 0.0))[0]
            if len(bad):
                _raise_degenerate("tet", obj.label, bad, volume, obj.tets, "volume")
            tet.append(obj.tets + offset)
            tet_pose.append(np.linalg.inv(matrices))
            tet_mat.append(np.stack((obj.k_mu, obj.k_lambda, obj.k_damp), axis=1))
            counts["tet"] += len(obj.tets)
            if obj.masses is None:
                np.add.at(masses, obj.tets.reshape(-1), np.repeat(obj.density * volume / 4.0, 4))
            if len(obj.surface):
                add_triangles(obj.surface, obj.tri_ke, obj.tri_ka, obj.tri_kd)
                if obj.add_surface_edges:
                    add_edges(obj.surface, obj.edge_ke, obj.edge_kd)

        q.append(x)
        qd.append(obj.velocity)
        mass.append(masses)
        radius.append(obj.radius)
        flags.append(np.where(obj.active, ACTIVE, 0))
        owner.append(np.full(n, index))
        counts["particle"] += n
        close_ranges()

    def cat(parts: list, shape: tuple[int, ...], dtype) -> np.ndarray:
        if not parts:
            return np.zeros((0, *shape), dtype=dtype)
        return np.ascontiguousarray(np.concatenate(parts).astype(dtype, copy=False).reshape(-1, *shape))

    particle_q = cat(q, (3,), np.float32)
    count = len(particle_q)
    particle_mass = cat(mass, (), np.float32)
    particle_inv_mass = np.divide(
        np.float32(1.0), particle_mass, out=np.zeros_like(particle_mass), where=particle_mass != 0.0
    )
    particle_flags = cat(flags, (), np.int32)
    particle_free = ((particle_flags & ACTIVE) != 0) & (particle_mass > 0.0)
    particle_object = cat(owner, (), np.int32)

    tri_indices = cat(tri, (3,), np.int32)
    tri_materials = cat(tri_mat, (3,), np.float32)
    edge_indices = cat(edge, (4,), np.int32)
    edge_bending = cat(edge_prop, (2,), np.float32)
    tet_indices = cat(tet, (4,), np.int32)
    tet_materials = cat(tet_mat, (3,), np.float32)
    spring_indices = cat(spring, (2,), np.int32)
    object_kind = np.asarray(kinds, dtype=np.int32)

    # groups: cloths first, then solids, as PR 8's object_groups orders Newton's surfaces and volumes
    if scale_by == "world":
        object_group = np.zeros(len(objects), dtype=np.int32)
    else:
        order = np.argsort(object_kind, kind="stable")
        object_group = np.empty(len(objects), dtype=np.int32)
        object_group[order] = np.arange(len(objects), dtype=np.int32)
    particle_group = object_group[particle_object]
    group_count = int(object_group.max()) + 1
    group_free_count = np.bincount(particle_group, weights=particle_free, minlength=group_count).astype(np.float32)
    group_size = np.bincount(particle_group, minlength=group_count)
    group_inv_size = np.float32(1.0) / np.maximum(group_size, 1).astype(np.float32)

    # force elements and the incidence of their slots
    tri_force = np.nonzero(~((tri_materials[:, 0] <= 0.0) & (tri_materials[:, 1] <= 0.0)))[0]
    edge_force = np.nonzero((edge_bending[:, 0] > 0.0) & (edge_indices[:, 0] != -1) & (edge_indices[:, 1] != -1))[0]
    tet_force = np.nonzero(~((tet_materials[:, 0] <= 0.0) & (tet_materials[:, 1] <= 0.0)))[0]
    spring_force = np.arange(len(spring_indices))
    slot_vertices = [
        tri_indices[tri_force].reshape(-1),
        edge_indices[edge_force].reshape(-1),
        tet_indices[tet_force].reshape(-1),
        spring_indices[spring_force].reshape(-1),
    ]
    bases = np.concatenate(([0], np.cumsum([len(v) for v in slot_vertices])))
    slot_particle = np.concatenate(slot_vertices).astype(np.int64)
    slot_order = np.argsort(slot_particle, kind="stable")
    incidence_offsets = np.concatenate(([0], np.cumsum(np.bincount(slot_particle, minlength=count))))

    # NeDO graph, rest edges and frames
    source, target, row_ptr = nedo_graph(element_edges(tri_indices, tet_indices), count)
    degree = np.diff(row_ptr)
    graph_inv_degree = np.float32(1.0) / np.maximum(degree, 1).astype(np.float32)

    def int32(name: str, value: np.ndarray) -> np.ndarray:
        value = np.asarray(value)
        if value.size and int(value.max()) > np.iinfo(np.int32).max:
            raise ValueError(f"'{name}' exceeds int32 ({int(value.max())}); the scene is too large for one model.")
        return np.ascontiguousarray(value.astype(np.int32))

    starts_ends = {}
    for key, (starts, ends) in ranges.items():
        starts_ends[f"object_{key}_start"] = np.asarray(starts, dtype=np.int32)
        starts_ends[f"object_{key}_end"] = np.asarray(ends, dtype=np.int32)

    return NedoModel(
        particle_q=particle_q,
        particle_qd=cat(qd, (3,), np.float32),
        particle_mass=particle_mass,
        particle_inv_mass=particle_inv_mass,
        particle_radius=cat(radius, (), np.float32),
        particle_flags=particle_flags,
        particle_free=particle_free,
        particle_object=particle_object,
        particle_group=particle_group.astype(np.int32),
        tri_indices=tri_indices,
        tri_poses=cat(tri_pose, (2, 2), np.float32),
        tri_areas=cat(tri_area, (), np.float32),
        tri_materials=tri_materials,
        edge_indices=edge_indices,
        edge_rest_angle=cat(edge_angle, (), np.float32),
        edge_rest_length=cat(edge_length, (), np.float32),
        edge_bending_properties=edge_bending,
        tet_indices=tet_indices,
        tet_poses=cat(tet_pose, (3, 3), np.float32),
        tet_materials=tet_materials,
        spring_indices=spring_indices,
        spring_rest_length=cat(spring_length, (), np.float32),
        spring_stiffness=cat(spring_ke, (), np.float32),
        spring_damping=cat(spring_kd, (), np.float32),
        object_kind=object_kind,
        object_label=tuple(obj.label for obj in objects),
        **starts_ends,
        group_count=group_count,
        group_free_count=group_free_count,
        group_inv_size=group_inv_size,
        tri_force=int32("tri_force", tri_force),
        edge_force=int32("edge_force", edge_force),
        tet_force=int32("tet_force", tet_force),
        spring_force=int32("spring_force", spring_force),
        tri_slot_base=int(bases[0]),
        edge_slot_base=int(bases[1]),
        tet_slot_base=int(bases[2]),
        spring_slot_base=int(bases[3]),
        slot_count=int(bases[4]),
        incidence_offsets=int32("incidence_offsets", incidence_offsets),
        incidence_slots=int32("incidence_slots", slot_order),
        graph_source=int32("graph_source", source),
        graph_target=int32("graph_target", target),
        graph_row_ptr=int32("graph_row_ptr", row_ptr),
        graph_inv_degree=graph_inv_degree,
        rest_edge=particle_q[source] - particle_q[target],
        rest_frame=rest_frames(particle_q, tri_indices, UP_AXIS),
        up_axis=UP_AXIS,
        scale_by=scale_by,
    )
