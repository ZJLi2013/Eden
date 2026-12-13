"""Cloth and solid inputs of the NeDO model: grid helpers equal to Newton's builder, and generic meshes.

Each helper returns the :class:`~eden.engine.solvers.nedo.model.ClothMesh` or
:class:`~eden.engine.solvers.nedo.model.SolidMesh` that one call of Newton 1.8.0's ``ModelBuilder`` describes:

- :func:`cloth_grid` is ``add_cloth_grid``: vertex order, triangle split, per-particle mass, and fixed sides with
  mass 0 and the ``ACTIVE`` flag clear.
- :func:`cloth_mesh` is ``add_cloth_mesh``: masses lumped as ``density * area / 3`` per incident triangle.
- :func:`soft_grid` is ``add_soft_grid``: 5 tets per cell, ``cell volume * density`` per particle, fixed sides with
  mass 0 but still active, zero-stiffness surface triangles in the order of Newton's open-face dictionary.
- :func:`soft_mesh` is ``add_soft_mesh``: masses lumped as ``density * volume / 4`` per incident tet.

Placement is computed in float32 with the arithmetic of Warp's ``quat_rotate`` and ``quat_to_matrix``, so the
positions equal Newton's to the bit; the rest shapes that :func:`~eden.engine.solvers.nedo.model.build_model`
derives from them then match Newton's builder. Quaternions are ``(w, x, y, z)``, as everywhere in Eden (Newton and
Warp store ``(x, y, z, w)``).
"""

from collections.abc import Sequence

import numpy as np

from eden.engine.solvers.nedo.model import ClothMesh, SolidMesh

Vec3 = Sequence[float] | np.ndarray


def _quat(quat: Vec3) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float32)
    if q.shape != (4,):
        raise ValueError(f"quat must be (w, x, y, z), got shape {q.shape}: {quat!r}.")
    norm = float(np.linalg.norm(q.astype(np.float64)))
    if not abs(norm - 1.0) < 1e-5:
        raise ValueError(
            f"quat {q.tolist()} has norm {norm:.7g}; it must be a unit quaternion (w, x, y, z).\n"
            "Fix: pass quat / np.linalg.norm(quat)."
        )
    return q


def _vec3(name: str, value: Vec3) -> np.ndarray:
    v = np.asarray(value, dtype=np.float32)
    if v.shape != (3,):
        raise ValueError(f"'{name}' must be a 3-vector, got shape {v.shape}: {value!r}.")
    return v


def quat_rotate(quat: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Rotate float32 ``points`` (n, 3) by the float32 quaternion ``(w, x, y, z)`` with Warp's float32 formula."""
    w, qx, qy, qz = (np.float32(c) for c in quat)
    x = np.asarray(points, dtype=np.float32)
    two, one = np.float32(2.0), np.float32(1.0)
    c = two * w * w - one
    d = two * (qx * x[:, 0] + qy * x[:, 1] + qz * x[:, 2])
    out = np.empty_like(x)
    out[:, 0] = x[:, 0] * c + qx * d + (qy * x[:, 2] - qz * x[:, 1]) * w * two
    out[:, 1] = x[:, 1] * c + qy * d + (qz * x[:, 0] - qx * x[:, 2]) * w * two
    out[:, 2] = x[:, 2] * c + qz * d + (qx * x[:, 1] - qy * x[:, 0]) * w * two
    return out


def rotation_matrix(quat: np.ndarray) -> np.ndarray:
    """Float32 rotation matrix of ``(w, x, y, z)``: Warp's ``quat_to_matrix``, whose columns are the rotated axes."""
    return quat_rotate(quat, np.eye(3, dtype=np.float32)).T.copy()


def _place_cloth(vertices: np.ndarray, pos: np.ndarray, quat: np.ndarray, scale: float) -> np.ndarray:
    """``add_cloth_mesh``'s placement: ``vertices * scale @ R^T + pos`` in float32."""
    local = np.asarray(vertices, dtype=np.float32) * np.float32(scale)
    return (np.dot(local, rotation_matrix(quat).T) + pos).astype(np.float32)


def _place_solid(vertices: np.ndarray, pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """``add_soft_grid``'s placement: ``quat_rotate(rot, v) + pos`` in float32."""
    return quat_rotate(quat, vertices) + pos


def cloth_grid(
    *,
    dim_x: int,
    dim_y: int,
    cell_x: float,
    cell_y: float,
    mass: float,
    pos: Vec3 = (0.0, 0.0, 0.0),
    quat: Vec3 = (1.0, 0.0, 0.0, 0.0),
    vel: Vec3 = (0.0, 0.0, 0.0),
    reverse_winding: bool = False,
    fix_left: bool = False,
    fix_right: bool = False,
    fix_top: bool = False,
    fix_bottom: bool = False,
    tri_ke: float = 100.0,
    tri_ka: float = 100.0,
    tri_kd: float = 10.0,
    edge_ke: float = 100.0,
    edge_kd: float = 0.0,
    add_springs: bool = False,
    spring_ke: float = 100.0,
    spring_kd: float = 0.0,
    particle_radius: float = 0.1,
    label: str = "cloth_grid",
) -> ClothMesh:
    """A planar cloth of ``dim_x`` by ``dim_y`` cells in its local XY plane: Newton's ``add_cloth_grid``.

    Vertex ``(x, y)`` (``0 <= x <= dim_x``, ``0 <= y <= dim_y``) has index ``y * (dim_x + 1) + x`` and local position
    ``(x cell_x, y cell_y, 0)``. Cell ``(x, y)`` with corners ``v0 = (x-1, y-1)``, ``v1 = (x, y-1)``, ``v2 = (x, y)``,
    ``v3 = (x-1, y)`` splits into ``(v0, v1, v3), (v1, v2, v3)``, or ``(v0, v1, v2), (v0, v2, v3)`` with
    ``reverse_winding``. Every particle has mass ``mass`` [kg]; a fixed side (left ``x = 0``, right ``x = dim_x``,
    bottom ``y = 0``, top ``y = dim_y``) has mass 0 and is pinned.
    """
    for name, value in (("dim_x", dim_x), ("dim_y", dim_y)):
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"cloth_grid {name} must be an int >= 1, got {value!r}.")
    xs, ys = np.meshgrid(np.arange(dim_x + 1), np.arange(dim_y + 1))
    xs, ys = xs.reshape(-1), ys.reshape(-1)
    # the product in float64, rounded once, as wp.vec3(x * cell_x, y * cell_y, 0.0)
    local = np.stack((xs * float(cell_x), ys * float(cell_y), np.zeros(len(xs))), axis=1).astype(np.float32)
    cx, cy = np.meshgrid(np.arange(1, dim_x + 1), np.arange(1, dim_y + 1))
    cx, cy = cx.reshape(-1), cy.reshape(-1)
    row = dim_x + 1
    v0, v1, v2, v3 = (cy - 1) * row + cx - 1, (cy - 1) * row + cx, cy * row + cx, cy * row + cx - 1
    if reverse_winding:
        faces = np.stack((v0, v1, v2, v0, v2, v3), axis=1)
    else:
        faces = np.stack((v0, v1, v3, v1, v2, v3), axis=1)
    fixed = (fix_left & (xs == 0)) | (fix_right & (xs == dim_x)) | (fix_bottom & (ys == 0)) | (fix_top & (ys == dim_y))
    return ClothMesh(
        positions=_place_cloth(local, _vec3("pos", pos), _quat(quat), 1.0),
        faces=faces.reshape(-1, 3),
        masses=np.where(fixed, 0.0, float(mass)),
        active=~fixed,
        radius=particle_radius,
        velocity=_vec3("vel", vel),
        tri_ke=tri_ke,
        tri_ka=tri_ka,
        tri_kd=tri_kd,
        edge_ke=edge_ke,
        edge_kd=edge_kd,
        add_springs=add_springs,
        spring_ke=spring_ke,
        spring_kd=spring_kd,
        label=label,
    )


def cloth_mesh(
    *,
    vertices: np.ndarray,
    faces: np.ndarray,
    density: float,
    pos: Vec3 = (0.0, 0.0, 0.0),
    quat: Vec3 = (1.0, 0.0, 0.0, 0.0),
    scale: float = 1.0,
    vel: Vec3 = (0.0, 0.0, 0.0),
    active: np.ndarray | None = None,
    tri_ke: float = 100.0,
    tri_ka: float = 100.0,
    tri_kd: float = 10.0,
    edge_ke: float = 100.0,
    edge_kd: float = 0.0,
    add_springs: bool = False,
    spring_ke: float = 100.0,
    spring_kd: float = 0.0,
    particle_radius: float | np.ndarray = 0.1,
    label: str = "cloth_mesh",
) -> ClothMesh:
    """A cloth from a triangle mesh: Newton's ``add_cloth_mesh``.

    ``vertices`` (n, 3) in the mesh frame are rounded to float32, scaled, rotated by ``quat`` and moved by ``pos``;
    ``faces`` is (t, 3) or flat. Each particle gets ``density * area / 3`` [kg] from each of its triangles. The
    vertices are used as given: weld duplicates first, since an unwelded seam is two separate edges.
    """
    vertices = np.asarray(vertices)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"cloth_mesh vertices must have shape (n, 3), got {vertices.shape}.")
    return ClothMesh(
        positions=_place_cloth(vertices, _vec3("pos", pos), _quat(quat), scale),
        faces=np.asarray(faces).reshape(-1, 3),
        density=float(density),
        active=active,
        radius=particle_radius,
        velocity=_vec3("vel", vel),
        tri_ke=tri_ke,
        tri_ka=tri_ka,
        tri_kd=tri_kd,
        edge_ke=edge_ke,
        edge_kd=edge_kd,
        add_springs=add_springs,
        spring_ke=spring_ke,
        spring_kd=spring_kd,
        label=label,
    )


def _soft_grid_surface(tets: np.ndarray) -> np.ndarray:
    """Open faces of ``add_soft_grid``, in the order of Newton's dictionary: a face seen a second time is removed,
    and one seen again after that goes to the end.
    """
    faces: dict[tuple[int, ...], tuple[int, int, int]] = {}
    for i, j, k, m in tets.tolist():
        for face in ((i, k, j), (j, k, m), (i, j, m), (i, m, k)):
            key = tuple(sorted(face))
            if key in faces:
                del faces[key]
            else:
                faces[key] = face
    return np.array(list(faces.values()), dtype=np.int64).reshape(-1, 3)


def soft_grid(
    *,
    dim_x: int,
    dim_y: int,
    dim_z: int,
    cell_x: float,
    cell_y: float,
    cell_z: float,
    density: float,
    k_mu: float,
    k_lambda: float,
    k_damp: float,
    pos: Vec3 = (0.0, 0.0, 0.0),
    quat: Vec3 = (1.0, 0.0, 0.0, 0.0),
    vel: Vec3 = (0.0, 0.0, 0.0),
    fix_left: bool = False,
    fix_right: bool = False,
    fix_top: bool = False,
    fix_bottom: bool = False,
    tri_ke: float = 0.0,
    tri_ka: float = 0.0,
    tri_kd: float = 0.0,
    add_surface_mesh_edges: bool = True,
    edge_ke: float = 0.0,
    edge_kd: float = 0.0,
    particle_radius: float = 0.1,
    label: str = "soft_grid",
) -> SolidMesh:
    """A box of ``dim_x`` by ``dim_y`` by ``dim_z`` cells, 5 tets per cell: Newton's ``add_soft_grid``.

    Vertex ``(x, y, z)`` has index ``(dim_x + 1)(dim_y + 1) z + (dim_x + 1) y + x`` and local position
    ``(x cell_x, y cell_y, z cell_z)``; the split of a cell alternates with the parity of ``x + y + z``. Every
    particle has mass ``cell_x cell_y cell_z density`` [kg]; a fixed side (left ``x = 0``, right ``x = dim_x``,
    bottom ``y = 0``, top ``y = dim_y``) has mass 0 and, as in Newton, stays active.
    """
    for name, value in (("dim_x", dim_x), ("dim_y", dim_y), ("dim_z", dim_z)):
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"soft_grid {name} must be an int >= 1, got {value!r}.")
    zs, ys, xs = (
        a.reshape(-1)
        for a in np.meshgrid(np.arange(dim_z + 1), np.arange(dim_y + 1), np.arange(dim_x + 1), indexing="ij")
    )
    local = np.stack((xs * float(cell_x), ys * float(cell_y), zs * float(cell_z)), axis=1).astype(np.float32)
    cell_mass = float(cell_x) * float(cell_y) * float(cell_z) * float(density)
    fixed = (fix_left & (xs == 0)) | (fix_right & (xs == dim_x)) | (fix_top & (ys == dim_y)) | (fix_bottom & (ys == 0))

    def index(x, y, z):
        return (dim_x + 1) * (dim_y + 1) * z + (dim_x + 1) * y + x

    tets = []
    for z in range(dim_z):
        for y in range(dim_y):
            for x in range(dim_x):
                v0, v1, v2, v3 = index(x, y, z), index(x + 1, y, z), index(x + 1, y, z + 1), index(x, y, z + 1)
                v4, v5, v6, v7 = (
                    index(x, y + 1, z),
                    index(x + 1, y + 1, z),
                    index(x + 1, y + 1, z + 1),
                    index(x, y + 1, z + 1),
                )
                if (x & 1) ^ (y & 1) ^ (z & 1):
                    tets += [(v0, v1, v4, v3), (v2, v3, v6, v1), (v5, v4, v1, v6), (v7, v6, v3, v4), (v4, v1, v6, v3)]
                else:
                    tets += [(v1, v2, v5, v0), (v3, v0, v7, v2), (v4, v7, v0, v5), (v6, v5, v2, v7), (v5, v2, v7, v0)]
    tets = np.array(tets, dtype=np.int64)
    return SolidMesh(
        positions=_place_solid(local, _vec3("pos", pos), _quat(quat)),
        tets=tets,
        surface=_soft_grid_surface(tets),
        masses=np.where(fixed, 0.0, cell_mass),
        radius=particle_radius,
        velocity=_vec3("vel", vel),
        k_mu=k_mu,
        k_lambda=k_lambda,
        k_damp=k_damp,
        tri_ke=tri_ke,
        tri_ka=tri_ka,
        tri_kd=tri_kd,
        add_surface_edges=add_surface_mesh_edges,
        edge_ke=edge_ke,
        edge_kd=edge_kd,
        label=label,
    )


def soft_mesh(
    *,
    vertices: np.ndarray,
    tets: np.ndarray,
    density: float = 1.0,
    k_mu: float | np.ndarray = 1.0e3,
    k_lambda: float | np.ndarray = 1.0e3,
    k_damp: float | np.ndarray = 0.0,
    pos: Vec3 = (0.0, 0.0, 0.0),
    quat: Vec3 = (1.0, 0.0, 0.0, 0.0),
    scale: float = 1.0,
    vel: Vec3 = (0.0, 0.0, 0.0),
    active: np.ndarray | None = None,
    tri_ke: float = 0.0,
    tri_ka: float = 0.0,
    tri_kd: float = 0.0,
    add_surface_mesh_edges: bool = True,
    edge_ke: float = 0.0,
    edge_kd: float = 0.0,
    particle_radius: float | np.ndarray = 0.1,
    label: str = "soft_mesh",
) -> SolidMesh:
    """A solid from a tet mesh: Newton's ``add_soft_mesh``.

    ``vertices`` (n, 3) in the mesh frame are rounded to float32, scaled, rotated by ``quat`` and moved by ``pos``;
    ``tets`` is (k, 4) or flat. Each particle gets ``density * volume / 4`` [kg] from each of its tets. The surface
    triangles are the faces of one tet only (``TetMesh.compute_surface_triangles``).
    """
    vertices = np.asarray(vertices)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"soft_mesh vertices must have shape (n, 3), got {vertices.shape}.")
    local = vertices.astype(np.float32) * np.float32(scale)
    return SolidMesh(
        positions=_place_solid(local, _vec3("pos", pos), _quat(quat)),
        tets=np.asarray(tets).reshape(-1, 4),
        density=float(density),
        active=active,
        radius=particle_radius,
        velocity=_vec3("vel", vel),
        k_mu=k_mu,
        k_lambda=k_lambda,
        k_damp=k_damp,
        tri_ke=tri_ke,
        tri_ka=tri_ka,
        tri_kd=tri_kd,
        add_surface_edges=add_surface_mesh_edges,
        edge_ke=edge_ke,
        edge_kd=edge_kd,
        label=label,
    )
