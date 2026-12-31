"""Wind tunnel models from procedural solids and the installed Genesis assets."""

from importlib.resources import files

import numpy as np
import trimesh
import trimesh.visual
from scipy.spatial import cKDTree

# Textured OBJ, longest dimension in metres. The Genesis assets are y-up.
GENESIS_MESHES = {
    "airplane": ("Airplane/airplane.obj", 0.43),
    "dragon": ("dragon/dragon.obj", 0.32),
    "duck": ("duck/duck.obj", 0.265),
}


def genesis_mesh(model):
    """Center each OBJ at its bounding box midpoint and face it into the wind."""
    filename, size = GENESIS_MESHES[model]
    path = files("genesis").joinpath("assets", "meshes", filename)
    mesh = trimesh.load_mesh(str(path), process=False)
    x, y, z = (mesh.vertices - mesh.bounds.mean(0)).T
    # Dragon faces -x in the source. The duck and airplane face +z.
    axes = (x, -z, y) if model == "dragon" else (-z, -x, y)
    mesh.vertices = np.column_stack(axes) * (size / mesh.extents.max())
    return mesh


def model_parts(model):
    """Return procedural solids authored in millimetres, symmetric about y=0."""
    parts = []

    def add(mesh, color):
        mesh.apply_scale(0.001)
        mesh.visual.face_colors = trimesh.visual.color.hex_to_rgba(color)
        parts.append(mesh)

    def oval(center, radii, color):
        mesh = trimesh.creation.icosphere(subdivisions=2)
        mesh.vertices = mesh.vertices * radii + center
        add(mesh, color)

    def hull(sections, color):
        # Loft convex bodywork through rounded transverse sections.
        t = np.arange(24) * np.pi / 12
        ring = np.stack([np.cos(t), np.sin(t)], 1)
        ring = np.sign(ring) * np.sqrt(np.abs(ring))
        vertices = []
        for x, w, bottom, top in sections:
            yz = ring * [w, (top - bottom) / 2] + [0, (top + bottom) / 2]
            vertices.extend(np.column_stack((np.full(len(t), x), yz)))
        add(trimesh.convex.convex_hull(np.array(vertices)), color)

    glass, ivory, orange = "#265776", "#f3f1dd", "#ff8141"
    if model == "plane":
        hull([(-185, 4, -1, 7), (-143, 23, -20, 24), (15, 24, -23, 24), (182, 5, 5, 16)], ivory)
        oval((-82, 0, 20), (52, 19, 19), glass)
        for side in (-1, 1):
            for x, span, width, sweep, z, color in [(-25, 206, 104, 46, -6, ivory), (142, 79, 51, 23, 15, orange)]:
                vertices = []
                for fraction in (0, 1):
                    for t in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                        chord = width * (1 - 0.55 * fraction)
                        s = chord * np.cos(t)
                        vertices.append(
                            [
                                x + sweep * fraction + 0.5 * s,
                                side * span * fraction,
                                z + 12 * fraction - 0.09 * s + 0.10 * chord * np.sin(t),
                            ]
                        )
                add(trimesh.convex.convex_hull(np.array(vertices)), color)
        hull([(90, 4, 9, 12), (157, 4, 10, 77), (181, 3, 11, 77)], orange)
    else:
        raise ValueError(f"Unknown tunnel model {model}")
    return parts


def surface_samples(surface, dx, *, symmetric):
    """Thin surface samples to avoid redundant constraints within a grid cell."""
    points, faces = trimesh.sample.sample_surface(surface, 20000, seed=0)
    normals = surface.face_normals[faces]
    if symmetric:
        positive = points[:, 1] >= dx / 2
        points, normals = points[positive], normals[positive]
    tree = cKDTree(points)
    selected = []
    blocked = np.zeros(len(points), dtype=bool)
    for i, point in enumerate(points):
        if not blocked[i]:
            selected.append(i)
            blocked[tree.query_ball_point(point, dx)] = True

    if not symmetric:
        return points[selected], normals[selected]

    def mirror(a):
        return np.concatenate([a[selected], a[selected] * [1, -1, 1]])

    return mirror(points), mirror(normals)


def tunnel_model(model, dx):
    """Use the same geometry for airflow and replay, preserving the OBJ texture coordinates."""
    if model in GENESIS_MESHES:
        mesh = genesis_mesh(model)
        points, normals = surface_samples(mesh, dx, symmetric=False)
        visual = {
            "triangles": mesh.triangles,
            "uv": mesh.visual.uv[mesh.faces],
            "texture": np.asarray(mesh.visual.material.image.convert("RGB")),
        }
    else:
        parts = model_parts(model)
        points, normals = surface_samples(trimesh.boolean.union(parts, engine="manifold"), dx, symmetric=True)
        visual = {
            "triangles": np.concatenate([p.triangles for p in parts]),
            "colors": np.concatenate([p.visual.face_colors[:, :3] for p in parts]),
        }
    return points, normals, visual
