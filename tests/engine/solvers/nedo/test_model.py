"""Tests of the NeDO host model (``eden.engine.solvers.nedo.model``) and its grid helpers (``...nedo.morphs``).

The parity tests compare against two oracles, and skip when their files are missing:

- Newton 1.8.0's ``ModelBuilder`` plus PR 8's ``NeDODeformable`` bind, recorded per scene as ``.npz`` by
  ``export_builder.py`` (run in the PR 8 venv) into ``$NEDO_BUILDER_RECORDINGS``.
- PR 8's ``tests/reference/nedo_deformable_parity.pt`` under ``$NEDO_PR8_ROOT``.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from eden.engine.solvers.nedo import morphs
from eden.engine.solvers.nedo.model import (
    ACTIVE,
    ClothMesh,
    SolidMesh,
    bending_edges,
    build_model,
    element_edges,
    nedo_graph,
    rest_frames,
)

PROGRESS = Path(os.environ.get("NEDO_PROGRESS", "<NEDO_PROGRESS unset>"))
RECORDINGS = Path(os.environ.get("NEDO_BUILDER_RECORDINGS", PROGRESS / "recordings" / "builder"))
EXPORTER = PROGRESS / "tools" / "export_builder.py"
PR8_ROOT = Path(os.environ.get("NEDO_PR8_ROOT", "<NEDO_PR8_ROOT unset>"))
PARITY_FILE = PR8_ROOT / "newton_neural" / "tests" / "reference" / "nedo_deformable_parity.pt"

CLOTH = {"tri_ke": 10.0, "tri_ka": 20.0, "tri_kd": 0.0, "edge_ke": 1.0e-3, "edge_kd": 0.0}  # PR 8 nedo_scene.CLOTH
SCENES = ("cloth_hang", "cloth_sphere", "tet_drop", "two_layer", "cloth_extra", "soft_mesh", "mixed")


# --- oracles ---


def _recording(name: str) -> dict[str, np.ndarray]:
    path = RECORDINGS / f"{name}.npz"
    if not path.exists():
        pytest.skip(
            f"Newton builder recording {path} is missing. Record it with the PR 8 venv: "
            f"cd {PR8_ROOT} && .venv/bin/python {EXPORTER} (or set NEDO_BUILDER_RECORDINGS)."
        )
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


@pytest.fixture(scope="module")
def parity() -> dict:
    if not PARITY_FILE.exists():
        pytest.skip(f"PR 8 parity file {PARITY_FILE} is missing; set NEDO_PR8_ROOT to the PR 8 checkout.")
    import torch

    data = torch.load(PARITY_FILE, map_location="cpu", weights_only=True)
    return {k: v.numpy() if isinstance(v, torch.Tensor) else v for k, v in data.items()}


def _scene_objects(name: str, r: dict[str, np.ndarray]) -> list[ClothMesh | SolidMesh]:
    """The objects of a recorded scene, built by the helpers from the arguments the scene gave Newton's builder."""
    if name in ("cloth_hang", "cloth_sphere"):
        dim, cell = int(r["input_dim"]), float(r["input_cell"])
        return [
            morphs.cloth_grid(
                dim_x=dim,
                dim_y=dim,
                cell_x=cell,
                cell_y=cell,
                mass=float(r["input_mass"]),
                pos=r["input_pos"],
                quat=r["input_rot"],
                fix_left=bool(r["input_fix_left"]),
                particle_radius=float(r["input_radius"]),
                **CLOTH,
            )
        ]
    if name == "tet_drop":
        dim, cell = int(r["input_dim"]), float(r["input_cell"])
        return [
            morphs.soft_grid(
                dim_x=dim,
                dim_y=dim,
                dim_z=dim,
                cell_x=cell,
                cell_y=cell,
                cell_z=cell,
                density=float(r["input_density"]),
                k_mu=float(r["input_k_mu"][k]),
                k_lambda=float(r["input_k_lambda"][k]),
                k_damp=0.0,
                pos=r["input_pos"][k],
                quat=r["input_rot"][k],
                particle_radius=float(r["input_radius"]),
            )
            for k in range(2)
        ]
    if name == "two_layer":
        active = np.ones(len(r["input_vertices"]), dtype=bool)
        active[: int(r["input_inactive_count"])] = False
        return [
            morphs.cloth_mesh(
                vertices=r["input_vertices"],
                faces=r["input_faces"],
                density=float(r["input_density"]),
                pos=r["input_pos"],
                quat=r["input_rot"],
                active=active,
                particle_radius=float(r["input_radius"]),
                **CLOTH,
            )
        ]
    if name == "cloth_extra":
        keys = ("dim_x", "dim_y", "cell_x", "cell_y", "mass", "reverse_winding", "fix_right", "fix_top", "add_springs")
        args = {k: r[f"input_{k}"].item() for k in (*keys, "spring_ke", "spring_kd", "particle_radius")}
        return [morphs.cloth_grid(pos=r["input_pos"], quat=r["input_rot"], vel=r["input_vel"], **args, **CLOTH)]
    if name == "soft_mesh":
        return [
            morphs.soft_mesh(
                vertices=r["input_vertices"],
                tets=r["input_tets"],
                density=float(r["input_density"]),
                k_mu=r["input_k_mu"],
                k_lambda=float(r["input_k_lambda"]),
                k_damp=float(r["input_k_damp"]),
                pos=r["input_pos"],
                quat=r["input_rot"],
                scale=float(r["input_scale"]),
                particle_radius=float(r["input_radius"]),
            )
        ]
    if name == "mixed":  # export_builder._mixed_model
        solid = {
            "dim_x": 2,
            "dim_y": 2,
            "dim_z": 1,
            "cell_x": 0.05,
            "cell_y": 0.05,
            "cell_z": 0.05,
            "density": 300.0,
            "k_mu": 1.0e4,
            "k_lambda": 2.0e4,
            "k_damp": 0.0,
            "particle_radius": 0.004,
        }
        return [
            morphs.soft_grid(pos=(0.0, 0.0, 0.2), fix_left=True, **solid),
            morphs.cloth_grid(
                pos=(-0.1, 0.0, 0.5),
                dim_x=3,
                dim_y=2,
                cell_x=0.05,
                cell_y=0.05,
                mass=0.002,
                fix_bottom=True,
                particle_radius=0.003,
                **CLOTH,
            ),
            morphs.soft_grid(pos=(0.3, 0.0, 0.2), fix_top=True, **solid),
        ]
    raise AssertionError(f"no objects for scene {name!r}")


def _ulps(actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
    def ordered(x: np.ndarray) -> np.ndarray:
        bits = np.ascontiguousarray(x, dtype=np.float32).view(np.int32).astype(np.int64)
        return np.where(bits < 0, -(bits & 0x7FFFFFFF), bits)

    return np.abs(ordered(actual) - ordered(expected))


def _assert_floats(
    name: str, actual: np.ndarray, expected: np.ndarray, *, per_matrix: bool = False, floor: float = 0.0
):
    """Within 1 ulp of Newton's float32, or within 1e-6 relative: relative to the element, to the largest entry of
    its matrix (``per_matrix``), or ``floor`` absolute (angles, whose exact value 0 Newton's float32 misses).
    """
    assert actual.shape == expected.shape, f"{name}: shape {actual.shape} != {expected.shape}"
    assert actual.dtype == np.float32, f"{name}: dtype {actual.dtype}"
    expected = expected.astype(np.float32)
    scale = np.abs(expected.astype(np.float64))
    if per_matrix and expected.ndim >= 3:
        scale = np.broadcast_to(scale.max(axis=(-2, -1), keepdims=True), scale.shape)
    tolerance = np.maximum(1e-6 * scale, floor)
    error = np.abs(actual.astype(np.float64) - expected)
    bad = (_ulps(actual, expected) > 1) & (error > tolerance)
    if bad.any():
        where = tuple(int(i) for i in np.argwhere(bad)[0])
        raise AssertionError(
            f"{name}: {int(bad.sum())} of {bad.size} values off by more than 1 ulp and 1e-6 relative; first at "
            f"{where}: {actual[where]!r} vs Newton {expected[where]!r}"
        )


# --- parity with Newton's builder ---


@pytest.fixture(scope="module", params=SCENES)
def scene(request) -> tuple[str, dict, object]:
    recording = _recording(request.param)
    return request.param, recording, build_model(_scene_objects(request.param, recording))


def test_indices_equal_newton(scene) -> None:
    name, r, model = scene
    for ours, newton in (
        ("tri_indices", "tri_indices"),
        ("edge_indices", "edge_indices"),
        ("tet_indices", "tet_indices"),
        ("particle_flags", "particle_flags"),
    ):
        np.testing.assert_array_equal(getattr(model, ours), r[newton].reshape(getattr(model, ours).shape), err_msg=name)
    np.testing.assert_array_equal(model.spring_indices.reshape(-1), r["spring_indices"], err_msg=name)


def test_floats_match_newton(scene) -> None:
    name, r, model = scene
    for field in (
        "particle_q",
        "particle_qd",
        "particle_mass",
        "particle_inv_mass",
        "particle_radius",
        "tri_areas",
        "edge_rest_length",
        "edge_bending_properties",
        "tet_materials",
        "spring_rest_length",
        "spring_stiffness",
        "spring_damping",
    ):
        _assert_floats(f"{name}.{field}", getattr(model, field), r[field])
    _assert_floats(f"{name}.tri_materials", model.tri_materials, r["tri_materials"][:, :3])
    _assert_floats(f"{name}.tri_poses", model.tri_poses, r["tri_poses"], per_matrix=True)
    _assert_floats(f"{name}.tet_poses", model.tet_poses, r["tet_poses"], per_matrix=True)
    _assert_floats(f"{name}.edge_rest_angle", model.edge_rest_angle, r["edge_rest_angle"], floor=1e-6)


def test_object_ranges_equal_newton(scene) -> None:
    name, r, model = scene
    cloth, solid = model.object_kind == 0, model.object_kind == 1
    np.testing.assert_array_equal(model.object_particle_start[cloth], r["surface_particle_start"], err_msg=name)
    np.testing.assert_array_equal(model.object_particle_end[cloth], r["surface_particle_end"], err_msg=name)
    np.testing.assert_array_equal(model.object_particle_start[solid], r["volume_particle_start"], err_msg=name)
    np.testing.assert_array_equal(model.object_particle_end[solid], r["volume_particle_end"], err_msg=name)


def test_graph_groups_and_frames_equal_nedo_bind(scene) -> None:
    name, r, model = scene
    np.testing.assert_array_equal(model.graph_source, r["nedo_source"], err_msg=name)
    np.testing.assert_array_equal(model.graph_target, r["nedo_target"], err_msg=name)
    np.testing.assert_array_equal(model.graph_row_ptr, r["nedo_row_ptr"], err_msg=name)
    np.testing.assert_array_equal(model.graph_inv_degree, r["nedo_inv_degree"], err_msg=name)
    np.testing.assert_array_equal(model.particle_group, r["nedo_group"], err_msg=name)
    np.testing.assert_array_equal(model.particle_free, r["nedo_free"], err_msg=name)
    np.testing.assert_array_equal(model.group_free_count, r["nedo_free_count"], err_msg=name)
    np.testing.assert_array_equal(model.group_inv_size, r["nedo_inv_group_size"], err_msg=name)
    assert np.abs(model.rest_frame - r["nedo_rest_frame"]).max() <= 1e-7, name
    np.testing.assert_array_equal(model.rest_edge, r["nedo_rest_edge"], err_msg=name)


# --- parity with PR 8's deformable parity file ---


def test_graph_and_rest_frames_equal_parity_file(parity) -> None:
    rest, faces = parity["rest"], parity["faces"]
    pairs = element_edges(faces, np.zeros((0, 4), dtype=np.int64))
    np.testing.assert_array_equal(pairs, parity["mesh_edges"])
    source, target, row_ptr = nedo_graph(pairs, len(rest))
    np.testing.assert_array_equal(source, parity["graph_edges"][0])
    np.testing.assert_array_equal(target, parity["graph_edges"][1])
    np.testing.assert_array_equal(row_ptr, parity["row_ptr"])
    assert np.abs(rest_frames(rest, faces, parity["up_axis"]) - parity["rest_frame"]).max() <= 1e-7
    np.testing.assert_array_equal(rest[source] - rest[target], parity["rest_edge"])


def test_built_model_equals_parity_file(parity) -> None:
    """The parity file's two cloth pieces as two objects: graph, frames and groups of the built model."""
    rest, faces = parity["rest"], parity["faces"]
    starts = np.concatenate(([0], np.cumsum(parity["lengths"])))
    objects = []
    for k in range(len(parity["lengths"])):
        lo, hi = int(starts[k]), int(starts[k + 1])
        local = faces[(faces >= lo).all(axis=1) & (faces < hi).all(axis=1)] - lo
        objects.append(ClothMesh(positions=rest[lo:hi], faces=local, density=0.2, active=~parity["pinned"][lo:hi]))
    model = build_model(objects)
    assert model.tri_count == len(faces)
    np.testing.assert_array_equal(model.graph_source, parity["graph_edges"][0])
    np.testing.assert_array_equal(model.graph_target, parity["graph_edges"][1])
    np.testing.assert_array_equal(model.graph_row_ptr, parity["row_ptr"])
    assert np.abs(model.rest_frame - parity["rest_frame"]).max() <= 1e-7
    np.testing.assert_array_equal(model.rest_edge, parity["rest_edge"])
    np.testing.assert_array_equal(model.particle_group, parity["node_ids"])


# --- helpers and layout ---


def test_cloth_grid_vertex_order_split_and_pins() -> None:
    cloth = morphs.cloth_grid(dim_x=2, dim_y=1, cell_x=0.1, cell_y=0.2, mass=0.5, pos=(1.0, 2.0, 3.0), fix_left=True)
    np.testing.assert_allclose(
        cloth.positions[[0, 1, 2, 3, 5]] - (1.0, 2.0, 3.0),
        [[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0], [0, 0.2, 0], [0.2, 0.2, 0]],
        atol=1e-6,
    )
    np.testing.assert_array_equal(cloth.faces, [[0, 1, 3], [1, 4, 3], [1, 2, 4], [2, 5, 4]])
    reverse = morphs.cloth_grid(dim_x=2, dim_y=1, cell_x=0.1, cell_y=0.2, mass=0.5, reverse_winding=True)
    np.testing.assert_array_equal(reverse.faces, [[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]])
    np.testing.assert_array_equal(cloth.masses, [0.0, 0.5, 0.5, 0.0, 0.5, 0.5])
    np.testing.assert_array_equal(cloth.active, [False, True, True, False, True, True])
    model = build_model([cloth])
    np.testing.assert_array_equal(model.particle_flags & ACTIVE, [0, 1, 1, 0, 1, 1])
    np.testing.assert_array_equal(model.particle_free, [False, True, True, False, True, True])


def test_soft_grid_cells_volume_masses_and_surface() -> None:
    solid = morphs.soft_grid(
        dim_x=1, dim_y=1, dim_z=1, cell_x=0.1, cell_y=0.2, cell_z=0.3, density=1000.0, k_mu=1.0, k_lambda=1.0,
        k_damp=0.0, fix_left=True,
    )  # fmt: skip
    assert solid.tets.shape == (5, 4)
    assert solid.surface.shape == (12, 3)  # two triangles per face of the cube
    model = build_model([solid])
    volume = (1.0 / (6.0 * np.linalg.det(model.tet_poses.astype(np.float64)))).sum()
    np.testing.assert_allclose(volume, 0.1 * 0.2 * 0.3, rtol=1e-6)
    fixed = model.particle_q[:, 0] == 0.0
    np.testing.assert_allclose(model.particle_mass[~fixed], 0.1 * 0.2 * 0.3 * 1000.0, rtol=1e-7)
    np.testing.assert_array_equal(model.particle_mass[fixed], 0.0)
    assert (model.particle_flags & ACTIVE).all()  # Newton keeps a fixed soft-grid particle active
    assert not model.particle_free[fixed].any()
    assert len(model.tri_force) == 0 and len(model.edge_force) == 0  # zero-stiffness surface: contact only
    np.testing.assert_array_equal(model.tet_force, np.arange(5))


def test_lumped_masses_sum_to_density_times_size() -> None:
    cloth = morphs.cloth_mesh(
        vertices=[[0, 0, 0], [0.3, 0, 0], [0, 0.2, 0], [0.3, 0.2, 0.05]], faces=[[0, 1, 2], [1, 3, 2]], density=0.4
    )
    model = build_model([cloth])
    np.testing.assert_allclose(model.particle_mass.sum(), 0.4 * model.tri_areas.astype(np.float64).sum(), rtol=1e-6)
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.float64) * 0.2
    solid = morphs.soft_mesh(vertices=vertices, tets=[[0, 1, 2, 3], [1, 2, 3, 4]], density=500.0, scale=2.0)
    model = build_model([solid])
    volume = (1.0 / (6.0 * np.linalg.det(model.tet_poses.astype(np.float64)))).sum()
    np.testing.assert_allclose(model.particle_mass.sum(), 500.0 * volume, rtol=1e-6)


def test_incidence_lists_every_slot_once_in_slot_order() -> None:
    model = build_model(
        [
            morphs.cloth_grid(dim_x=3, dim_y=2, cell_x=0.1, cell_y=0.1, mass=0.01, add_springs=True, **CLOTH),
            morphs.soft_grid(
                dim_x=2, dim_y=1, dim_z=1, cell_x=0.1, cell_y=0.1, cell_z=0.1, density=100.0, k_mu=1.0e3,
                k_lambda=1.0e3, k_damp=0.0, tri_ke=5.0, edge_ke=1.0,
            ),
        ]
    )  # fmt: skip
    arity = {"tri": 3, "edge": 4, "tet": 4, "spring": 2}
    indices = {
        "tri": model.tri_indices,
        "edge": model.edge_indices,
        "tet": model.tet_indices,
        "spring": model.spring_indices,
    }
    slot_particle = np.full(model.slot_count, -1)
    for kind, n in arity.items():
        elements = getattr(model, f"{kind}_force")
        base = getattr(model, f"{kind}_slot_base")
        slot_particle[base : base + n * len(elements)] = indices[kind][elements].reshape(-1)
    assert (slot_particle >= 0).all()
    assert model.spring_slot_base + 2 * len(model.spring_force) == model.slot_count
    np.testing.assert_array_equal(np.sort(model.incidence_slots), np.arange(model.slot_count))
    for p in range(model.particle_count):
        slots = model.incidence_slots[model.incidence_offsets[p] : model.incidence_offsets[p + 1]]
        assert (np.diff(slots) > 0).all()
        assert (slot_particle[slots] == p).all()
    # boundary bending edges have no slots: one opposite vertex is -1
    boundary = (model.edge_indices[:, 0] == -1) | (model.edge_indices[:, 1] == -1)
    assert not np.isin(np.nonzero(boundary)[0], model.edge_force).any()
    assert boundary.any() and len(model.edge_force) == (~boundary).sum()


def test_groups_number_cloths_before_solids_and_world_is_one_group() -> None:
    solid = morphs.soft_grid(
        dim_x=1, dim_y=1, dim_z=1, cell_x=0.1, cell_y=0.1, cell_z=0.1, density=100.0, k_mu=1.0, k_lambda=1.0,
        k_damp=0.0,
    )  # fmt: skip
    cloth = morphs.cloth_grid(dim_x=1, dim_y=1, cell_x=0.1, cell_y=0.1, mass=0.01, fix_left=True)
    model = build_model([solid, cloth, solid])
    np.testing.assert_array_equal(model.particle_group, np.repeat([1, 0, 2], [8, 4, 8]))
    assert model.group_count == 3
    np.testing.assert_array_equal(model.group_free_count, [2.0, 8.0, 8.0])
    np.testing.assert_array_equal(model.group_inv_size, np.float32(1.0) / np.float32([4, 8, 8]))
    world = build_model([solid, cloth, solid], scale_by="world")
    np.testing.assert_array_equal(world.particle_group, 0)
    assert world.group_count == 1


def test_bending_edges_follow_first_appearance() -> None:
    edges = bending_edges(np.array([[0, 1, 2], [2, 1, 3]]))
    np.testing.assert_array_equal(edges, [[2, -1, 0, 1], [0, 3, 1, 2], [1, -1, 2, 0], [2, -1, 1, 3], [1, -1, 3, 2]])


# --- errors ---


def test_degenerate_triangle_raises_with_its_index() -> None:
    positions = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0]]  # vertices 0, 1, 3 are collinear
    with pytest.raises(ValueError, match=r"'flat' has 1 triangle with area <= 0: 1 \[0, 1, 3\]"):
        build_model([ClothMesh(positions=positions, faces=[[0, 1, 2], [0, 1, 3]], density=1.0, label="flat")])


def test_inverted_tet_raises_with_the_fix() -> None:
    with pytest.raises(ValueError, match=r"tet with volume <= 0: 0 \[0, 2, 1, 3\].*\nFix: reorder"):
        build_model([SolidMesh(positions=np.eye(4, 3)[[3, 0, 1, 2]], tets=[[0, 2, 1, 3]])])


def test_non_manifold_edge_raises() -> None:
    positions = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]]
    with pytest.raises(ValueError, match=r"non-manifold edge \(0, 1\): it is shared by 3 triangles \[0, 1, 2\]"):
        build_model([ClothMesh(positions=positions, faces=[[0, 1, 2], [1, 0, 3], [0, 1, 4]], density=1.0)])


def test_bad_inputs_raise() -> None:
    with pytest.raises(ValueError, match=r"'cloth.faces' row 0 is \[0, 1, 5\]: indices must be in \[0, 3\)"):
        ClothMesh(positions=np.zeros((3, 3)), faces=[[0, 1, 5]])
    with pytest.raises(ValueError, match="needs exactly one of density"):
        ClothMesh(positions=np.eye(3), faces=[[0, 1, 2]])
    with pytest.raises(ValueError, match="unit quaternion"):
        morphs.cloth_grid(dim_x=1, dim_y=1, cell_x=0.1, cell_y=0.1, mass=1.0, quat=(1.0, 1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="scale_by must be 'object' or 'world'"):
        build_model([morphs.cloth_grid(dim_x=1, dim_y=1, cell_x=0.1, cell_y=0.1, mass=1.0)], scale_by="env")
    with pytest.raises(ValueError, match="needs at least one"):
        build_model([])
