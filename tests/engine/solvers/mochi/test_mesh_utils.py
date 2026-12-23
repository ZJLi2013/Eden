"""Tests for Phase 4 mesh locality reordering (RCM) and area-preserving boundary surface subsampling."""

import genesis as gs
import numpy as np
import pytest
import trimesh
from genesis.utils.misc import tensor_to_array
from pydantic import ValidationError

from eden.engine.solvers.mochi import (
    MochiOptions,
    create_mochi_scene,
    mesh_bandwidth,
    reorder_for_locality,
)
from eden.engine.solvers.mochi import materials as mochi_materials
from eden.engine.solvers.mochi.contact import TRIANGLE_QUADRATURES
from eden.engine.solvers.mochi.mesh_utils import subsample_surface_faces
from eden.engine.solvers.mochi.mochi_soft_entity import ContactSkin
from eden.engine.solvers.mochi.soft import build_skin_samples, build_soft_samples
from eden.options.materials import (
    MochiElasticMaterialOptions,
    MochiRigidMaterialOptions,
    MochiRodMaterialOptions,
    MochiShellMaterialOptions,
)
from tests.support.asserts import assert_allclose


def _grid_tri_mesh(n_cols: int, n_rows: int):
    """Regular 2D triangle grid stored row-by-row with 2 triangles per cell (periodic column structure)."""
    xs = np.linspace(0.0, 1.0, n_cols + 1)
    ys = np.linspace(0.0, 1.0, n_rows + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    verts = np.stack([gx.reshape(-1), gy.reshape(-1), np.zeros(gx.size)], axis=-1)
    faces = []
    for r in range(n_rows):
        for c in range(n_cols):
            a = r * (n_cols + 1) + c
            b = a + 1
            d = (r + 1) * (n_cols + 1) + c
            e = d + 1
            faces.append([a, b, e])
            faces.append([a, e, d])
    return verts, np.asarray(faces, dtype=np.int64)


def _grid_tet_mesh(nx: int, ny: int, nz: int):
    """Structured cube divided into 5 positively-oriented tetrahedra per voxel."""
    xs = np.linspace(0.0, 0.2, nx + 1)
    ys = np.linspace(0.0, 0.2, ny + 1)
    zs = np.linspace(0.0, 0.2, nz + 1)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    verts = np.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], axis=-1)

    def vid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    tets = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                v000 = vid(i, j, k)
                v100 = vid(i + 1, j, k)
                v010 = vid(i, j + 1, k)
                v110 = vid(i + 1, j + 1, k)
                v001 = vid(i, j, k + 1)
                v101 = vid(i + 1, j, k + 1)
                v011 = vid(i, j + 1, k + 1)
                v111 = vid(i + 1, j + 1, k + 1)
                if (i + j + k) % 2 == 0:
                    cell = [
                        [v000, v100, v110, v101],
                        [v000, v110, v010, v011],
                        [v000, v011, v001, v101],
                        [v110, v111, v011, v101],
                        [v000, v110, v011, v101],
                    ]
                else:
                    cell = [
                        [v100, v110, v010, v111],
                        [v000, v100, v010, v001],
                        [v100, v111, v101, v001],
                        [v010, v011, v111, v001],
                        [v100, v010, v111, v001],
                    ]
                tets.extend(cell)
    elems = np.asarray(tets, dtype=np.int64)
    # Orient every tet positively (det([x0-x3, x1-x3, x2-x3]) > 0).
    D = np.stack([verts[elems[:, c]] - verts[elems[:, 3]] for c in range(3)], axis=-1)
    inv = np.linalg.det(D) < 0.0
    elems[inv, 1], elems[inv, 2] = elems[inv, 2].copy(), elems[inv, 1].copy()
    return verts, elems


def _write_tet_files(stem, verts, elems):
    node_path = str(stem) + ".node"
    ele_path = str(stem) + ".ele"
    with open(node_path, "w") as f:
        f.write(f"{len(verts)} 3 0 0\n")
        f.writelines(f"{i} {p[0]:.17g} {p[1]:.17g} {p[2]:.17g}\n" for i, p in enumerate(verts))
    with open(ele_path, "w") as f:
        f.write(f"{len(elems)} 4 0\n")
        f.writelines(f"{i} {t[0]} {t[1]} {t[2]} {t[3]}\n" for i, t in enumerate(elems))
    return node_path


# ------------------------------------------------------------------------------------
# ------------------------------- unit tests: RCM ------------------------------------
# ------------------------------------------------------------------------------------


def test_reorder_for_locality_invariance_idempotence_and_bandwidth():
    """RCM reordering is idempotent, invariant to input vertex/element permutations, preserves positive tet
    orientation, and substantially reduces bandwidth on a randomly numbered mesh.
    """
    verts, elems = _grid_tet_mesh(4, 4, 4)
    rng = np.random.default_rng(7)
    perm_v = rng.permutation(len(verts))
    inv_perm_v = np.empty_like(perm_v)
    inv_perm_v[perm_v] = np.arange(len(verts))
    perm_e = rng.permutation(len(elems))

    shuffled_verts = verts[perm_v]
    shuffled_elems = inv_perm_v[elems[perm_e]]
    bw_shuffled = mesh_bandwidth(shuffled_elems)

    v1, e1, old_from_new_1 = reorder_for_locality(verts, elems)
    v2, e2, _ = reorder_for_locality(shuffled_verts, shuffled_elems)

    # Canonical invariance: independent of input vertex and element order.
    np.testing.assert_array_equal(v1, v2)
    np.testing.assert_array_equal(e1, e2)
    np.testing.assert_array_equal(v1, verts[old_from_new_1])

    # Idempotence: reordering a second time is the identity.
    v3, e3, old_from_new_3 = reorder_for_locality(v1, e1)
    np.testing.assert_array_equal(v3, v1)
    np.testing.assert_array_equal(e3, e1)
    np.testing.assert_array_equal(old_from_new_3, np.arange(len(verts)))

    # Bandwidth reduction over shuffled mesh.
    bw_reordered = mesh_bandwidth(e1)
    assert bw_reordered < 0.5 * bw_shuffled, f"Expected RCM bandwidth ({bw_reordered}) << shuffled ({bw_shuffled})."

    # Positive tet orientation preserved for every element.
    D = np.stack([v1[e1[:, c]] - v1[e1[:, 3]] for c in range(3)], axis=-1)
    assert (np.linalg.det(D) > 0.0).all()


def test_reorder_for_locality_coincident_nodes_polylines_and_validation():
    """Coincident vertices stay consecutive in input order, polylines stay unchanged, and invalid inputs fail fast."""
    # Two triangles sharing a split edge (coincident vertices 1 and 4 at (1, 0, 0)).
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [4, 3, 2]], dtype=np.int64)
    v_out, f_out, order = reorder_for_locality(verts, faces)
    pos_1 = int(np.flatnonzero(order == 1)[0])
    pos_4 = int(np.flatnonzero(order == 4)[0])
    assert pos_4 == pos_1 + 1, "Coincident nodes must remain consecutive in input order."
    # Winding preserved: all triangles still point in +z.
    tri = v_out[f_out]
    cross_z = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2]
    assert (cross_z > 0.0).all()

    # Polyline left unchanged.
    poly_v = np.array([[2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    poly_e = np.array([[0, 1], [1, 2]], dtype=np.int64)
    pv, pe, po = reorder_for_locality(poly_v, poly_e)
    np.testing.assert_array_equal(pv, poly_v)
    np.testing.assert_array_equal(pe, poly_e)
    np.testing.assert_array_equal(po, np.arange(3))

    # Out-of-range vertex index raises immediately.
    with pytest.raises(ValueError, match="out-of-range"):
        reorder_for_locality(verts, np.array([[0, 1, 99]]))


# ------------------------------------------------------------------------------------
# ---------------------------- unit tests: subsampling -------------------------------
# ------------------------------------------------------------------------------------


def test_uniform_subsampling_samples_every_column_of_periodic_grid():
    """Jittered stratified uniform subsampling avoids aliasing on periodic face orders where fixed stride skips
    entire columns (port of SuperDex UniformBoundarySubsamplingSamplesEveryColumn).
    """
    n_cols, n_rows = 8, 32
    verts, faces = _grid_tri_mesh(n_cols, n_rows)
    tri = verts[faces]
    areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=-1)

    active, scale = subsample_surface_faces(areas, density=0.25, strategy="uniform")
    assert active is not None
    assert len(active) == len(faces) // 4
    # Deterministic across repeated calls.
    active2, scale2 = subsample_surface_faces(areas, density=0.25, strategy="uniform")
    np.testing.assert_array_equal(active, active2)
    assert scale == scale2
    # One pick in each consecutive window of 4 faces, hitting every column.
    np.testing.assert_array_equal(active // 4, np.arange(len(active)))
    sampled_cols = set(((active // 2) % n_cols).tolist())
    assert len(sampled_cols) == n_cols
    # Area preservation.
    assert np.isclose(areas[active].sum() * scale, areas.sum(), rtol=1e-12)


def test_area_proportional_subsampling_favors_large_faces_and_preserves_area():
    """Area-proportional subsampling favors large triangles and preserves total surface area."""
    # 10 large triangles (area 10.0) and 100 tiny triangles (area 0.01).
    areas = np.concatenate([np.full(10, 10.0), np.full(100, 0.01)])
    active, scale = subsample_surface_faces(areas, density=0.1, strategy="area_proportional")
    assert active is not None
    assert len(active) == 11
    # The ten large faces exceed the sampling threshold and must retain their full area.
    assert (active < 10).sum() == 10
    weights = areas[active] * scale
    np.testing.assert_allclose(weights[:10], 10.0)
    assert np.isclose(weights.sum(), areas.sum(), rtol=1e-12)


def test_uniform_fractional_windows_do_not_favor_a_periodic_column():
    # Two samples per three faces. Rounding each window down used to select every first face.
    areas = np.ones(3000)
    active, scale = subsample_surface_faces(areas, 2 / 3)
    assert len(active) == 2000 and np.all(np.diff(active) > 0)
    counts = np.bincount(active % 3, weights=areas[active] * scale)
    np.testing.assert_allclose(counts, 1000.0, rtol=0.08)


def test_area_proportional_balances_equal_patches_with_different_tessellations():
    # Two patches of equal area. The second has ten times as many triangles.
    areas = np.repeat([1.0, 0.1], [1000, 10000])
    active, scale = subsample_surface_faces(areas, 0.05, "area_proportional")
    assert len(active) == 550 and np.all(np.diff(active) > 0)
    weights = areas[active] * scale
    np.testing.assert_allclose([weights[active < 1000].sum(), weights[active >= 1000].sum()], 1000.0)
    repeated, repeated_scale = subsample_surface_faces(areas, 0.05, "area_proportional")
    np.testing.assert_array_equal(active, repeated)
    np.testing.assert_array_equal(scale, repeated_scale)


def test_area_proportional_quadrature_on_soft_faces_and_embedded_skin():
    # The large face always carries its own area. One of the two small faces represents both.
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0.1]])
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1]])
    tets = np.array([[0, 1, 2, 3]])
    bary, weights = TRIANGLE_QUADRATURES["P1Q3"]
    _, _, surface = build_soft_samples(verts, faces, bary, weights, 2 / 3, "area_proportional")
    _, _, skin, _ = build_skin_samples(
        ContactSkin(verts, faces), verts, tets, bary, weights, 2 / 3, "area_proportional"
    )
    for samples in (surface, skin):
        np.testing.assert_allclose(samples.reshape(2, 3).sum(axis=1), [0.5, 0.1])


@pytest.mark.parametrize("areas", [[0.0, 1.0, 0.0, 0.0], [0.0] * 4])
def test_area_proportional_pads_zero_area_faces_without_division(areas):
    areas = np.asarray(areas)
    active, scale = subsample_surface_faces(areas, 0.5, "area_proportional")
    assert len(active) == 2 and np.all(np.diff(active) > 0)
    assert (areas[active] * scale).sum() == areas.sum()


def test_subsampling_and_sleep_option_validation():
    """Fail-fast validation on MochiOptions sleep params and Mochi material subsampling/locality options."""
    with pytest.raises(gs.GenesisException, match="sleep_min_steps"):
        MochiOptions(sleep_min_steps=1)
    with pytest.raises(ValidationError):
        MochiRigidMaterialOptions(boundary_subsampling_density=0.0)
    with pytest.raises(ValidationError):
        MochiRigidMaterialOptions(boundary_subsampling_density=1.5)
    with pytest.raises(ValueError, match="boundary_subsampling_density"):
        MochiRodMaterialOptions(boundary_subsampling_density=0.5)
    with pytest.raises(Exception, match="boundary_subsampling_density"):
        mochi_materials.Rod(boundary_subsampling_density=0.5)

    # Round-trip options -> Genesis material.
    for opt_cls in (MochiElasticMaterialOptions, MochiShellMaterialOptions):
        opt = opt_cls(
            boundary_subsampling_density=0.5,
            boundary_subsampling_strategy="area_proportional",
            reorder_for_locality=True,
        )
        mat = opt.to_genesis_material()
        assert mat.boundary_subsampling_density == 0.5
        assert mat.boundary_subsampling_strategy == "area_proportional"
        assert mat.reorder_for_locality is True


# ------------------------------------------------------------------------------------
# --------------------- physics integration: subsampling parity ----------------------
# ------------------------------------------------------------------------------------


@pytest.mark.precision("64")
@pytest.mark.parametrize("strategy", ["uniform", "area_proportional"])
def test_subsampled_rigid_box_preserves_surface_area_and_penetration_depth(tmp_path, show_viewer, strategy):
    """A refined rigid box subsampled to 25% of its faces integrates the exact same total area (6 L^2) and settles
    at the same equilibrium penetration depth as the full-mesh box (instead of sinking 4x deeper).
    """
    L = 0.2
    mesh = trimesh.creation.box(extents=(L, L, L)).subdivide().subdivide()
    assert len(mesh.faces) == 192
    obj_path = tmp_path / "refined_box.obj"
    mesh.export(obj_path)

    def run(density: float):
        scene = create_mochi_scene(
            sim_options=gs.options.SimOptions(dt=0.01, gravity=(0.0, 0.0, -9.81)),
            mochi_options=MochiOptions(n_newton_iterations=8, boundary_element_type="P1Q1"),
            show_viewer=show_viewer,
        )
        # Soft enough penalty so equilibrium penetration is clearly measurable (~1e-3 m).
        scene.add_entity(
            gs.morphs.Plane(),
            material=mochi_materials.Rigid(penalty_coefficient=1e6, penalty_threshold=1e-3),
        )
        box = scene.add_entity(
            gs.morphs.Mesh(file=str(obj_path), pos=(0.0, 0.0, 0.5 * L)),
            material=mochi_materials.Rigid(
                penalty_coefficient=1e6,
                penalty_threshold=1e-3,
                boundary_subsampling_density=density,
                boundary_subsampling_strategy=strategy,
            ),
        )
        scene.build()
        n_samples = scene.mochi_solver.n_samples
        total_weight = float(scene.mochi_solver.mochi_info.samples.weight.to_numpy()[:n_samples].sum())
        for _ in range(60):
            scene.step()
        z_eq = float(tensor_to_array(box.get_pos())[2])
        return n_samples, total_weight, z_eq

    n_full, area_full, z_full = run(1.0)
    n_sub, area_sub, z_sub = run(0.25)

    assert n_full == 192
    assert n_sub == 48
    assert_allclose(area_full, 6.0 * L * L, rtol=1e-10)
    assert_allclose(area_sub, 6.0 * L * L, rtol=1e-10)
    # Penetration depth matches full mesh closely (without area reweighting, a 0.25x box sinks ~4x deeper).
    assert abs(z_sub - z_full) < 1e-3, f"Subsampled z_eq ({z_sub:.6f}) diverged from full ({z_full:.6f})."


# ------------------------------------------------------------------------------------
# ------------------ physics integration: mesh locality reordering -------------------
# ------------------------------------------------------------------------------------


@pytest.mark.precision("64")
def test_reordered_soft_solid_and_shell_match_physics_and_visual_mesh(tmp_path, show_viewer):
    """Enabling `reorder_for_locality=True` on a shuffled tet solid and a shuffled cloth shell reduces bandwidth,
    matches the un-reordered physical trajectory, and keeps the visual mesh mapping consistent.
    """
    verts, elems = _grid_tet_mesh(3, 3, 3)
    rng = np.random.default_rng(13)
    perm_v = rng.permutation(len(verts))
    inv_v = np.empty_like(perm_v)
    inv_v[perm_v] = np.arange(len(verts))
    shuf_v = verts[perm_v]
    shuf_e = inv_v[elems[rng.permutation(len(elems))]]
    node_path = _write_tet_files(tmp_path / "shuf_cube", shuf_v, shuf_e)

    s_verts, s_faces = _grid_tri_mesh(5, 5)
    s_verts = s_verts * 0.3
    sp = rng.permutation(len(s_verts))
    inv_sp = np.empty_like(sp)
    inv_sp[sp] = np.arange(len(s_verts))
    shuf_sv = s_verts[sp]
    shuf_sf = inv_sp[s_faces[rng.permutation(len(s_faces))]]
    sheet_path = tmp_path / "shuf_sheet.obj"
    trimesh.Trimesh(vertices=shuf_sv, faces=shuf_sf, process=False).export(sheet_path)

    def run(reorder: bool):
        scene = create_mochi_scene(
            sim_options=gs.options.SimOptions(dt=0.01, gravity=(0.0, 0.0, -9.81)),
            mochi_options=MochiOptions(n_newton_iterations=8, linear_solver="pcg"),
            show_viewer=show_viewer,
        )
        scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
        solid = scene.add_entity(
            gs.morphs.Mesh(file=node_path, pos=(0.0, 0.0, 0.05)),
            material=mochi_materials.Elastic(E=1e5, nu=0.4, reorder_for_locality=reorder),
        )
        shell = scene.add_entity(
            gs.morphs.Mesh(file=str(sheet_path), pos=(0.6, 0.0, 0.2)),
            material=mochi_materials.Shell(
                E=1e4, thickness=1e-3, penalty_coefficient=1e7, reorder_for_locality=reorder
            ),
        )
        scene.build()
        bw_solid = mesh_bandwidth(solid.elems)
        bw_shell = mesh_bandwidth(shell.elems)
        for _ in range(25):
            scene.step()
        solid_pos = tensor_to_array(solid.get_vertices_position())
        shell_pos = tensor_to_array(shell.get_vertices_position())
        # Verify visual mesh vertices align with simulation vertices for both entities.
        scene.mochi_solver._update_soft_render()
        render_v = scene.mochi_solver._soft_vverts_render.to_numpy()[:, 0, :]
        for ent, sim_pos in ((solid, solid_pos), (shell, shell_pos)):
            for vg in ent.vgeoms:
                expected_render = sim_pos[vg.sim_verts_idx]
                actual_render = render_v[vg.vvert_start : vg.vvert_end]
                assert_allclose(actual_render, expected_render, atol=1e-6)
        return bw_solid, bw_shell, solid_pos.mean(axis=0), shell_pos.mean(axis=0)

    bw_s0, bw_sh0, com_s0, com_sh0 = run(False)
    bw_s1, bw_sh1, com_s1, com_sh1 = run(True)

    assert bw_s1 < bw_s0, f"Expected reordered solid bandwidth ({bw_s1}) < original ({bw_s0})."
    assert bw_sh1 < bw_sh0, f"Expected reordered shell bandwidth ({bw_sh1}) < original ({bw_sh0})."
    assert_allclose(com_s1, com_s0, atol=1e-6)
    assert_allclose(com_sh1, com_sh0, atol=1e-6)


def test_uniform_subsampling_preserves_area_when_selected_face_is_degenerate():
    areas = np.array([0.0, 1.0])
    active, scale = subsample_surface_faces(areas, 0.5)
    np.testing.assert_array_equal(active, [1])
    assert areas[active].sum() * scale == areas.sum()
