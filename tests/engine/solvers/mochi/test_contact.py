"""Penalty contact in the MochiSolver: the response and its derivatives, collider distance fields, the contact records
read back for soft bodies, and the self-contact of shells and rods.
"""

import genesis as gs
import numpy as np
import pytest
import trimesh
from genesis.utils.misc import tensor_to_array

from eden.engine.solvers.mochi import MochiOptions, Rod, create_mochi_scene
from eden.engine.solvers.mochi import materials as mochi_materials
from tests.engine.solvers.mochi.conftest import make_config, plane_collision_response
from tests.support.asserts import assert_allclose

CONTACT_PARAMS = {
    "coulomb": (1e9, 5e-3, 1e-3, 0.5, 1e-2, 0.0, 0.0, 0.0),
    "viscous": (1e9, 5e-3, 1e-3, 0.0, 1e-2, 100.0, 0.0, 0.0),
    "damping": (1e9, 5e-3, 1e-3, 0.3, 1e-2, 0.0, 50.0, 0.0),
}


@pytest.mark.precision("64")
@pytest.mark.parametrize("params_name", ["coulomb", "viscous", "damping"])
@pytest.mark.parametrize("friction_model", ["c1", "cinf"])
def test_collision_response_is_gradient_of_potential(params_name, friction_model):
    from eden.engine.solvers.mochi.data import FRICTION_MODEL

    params = CONTACT_PARAMS[params_name]
    dt_stage = 0.01
    rng = np.random.default_rng(0)
    normal = np.array([0.3, -0.2, 0.93])
    normal /= np.linalg.norm(normal)
    colliding_normal = -normal
    # Samples over the whole penalty ramp, displaced from their stage-start position along and across the plane.
    distances = np.array([0.003, -0.001, 0.002, -0.005, -0.012, 0.0005])
    points = distances[:, None] * normal[None, :] + rng.normal(scale=0.01, size=(len(distances), 3)) * (1 - normal)
    points_stage_start = points - rng.normal(scale=0.5 * dt_stage, size=points.shape)
    for k, sliding in enumerate((1e-6, 1e-4, 3e-3)):
        points_stage_start[k] = points[k] - sliding * np.array([0.0, 1.0, 0.0])

    for use_fitted in (True, False):
        config = make_config(
            friction_model=FRICTION_MODEL.CINF if friction_model == "cinf" else FRICTION_MODEL.C1,
            use_fitted_friction_hessian=use_fitted,
        )
        energy, force, dforce = plane_collision_response(
            points, points_stage_start, normal, colliding_normal, params, dt_stage, config
        )
        assert np.all(energy >= 0.0)
        assert energy[distances > 0.001].max() == 0.0

        # Central finite differences of the energy and of the force with respect to the sample position. The stage
        # displacement moves with the sample, so the dissipation terms are differentiated too.
        eps = 1e-7
        force_fd = np.zeros_like(force)
        dforce_fd = np.zeros_like(dforce)
        for axis in range(3):
            delta = np.zeros(3)
            delta[axis] = eps
            energy_p, force_p, _ = plane_collision_response(
                points + delta, points_stage_start, normal, colliding_normal, params, dt_stage, config
            )
            energy_m, force_m, _ = plane_collision_response(
                points - delta, points_stage_start, normal, colliding_normal, params, dt_stage, config
            )
            force_fd[:, axis] = -(energy_p - energy_m) / (2 * eps)
            dforce_fd[:, :, axis] = (force_p - force_m) / (2 * eps)
        scale = np.abs(force).max()
        assert_allclose(force, force_fd, atol=1e-5 * scale, rtol=1e-5)
        if not use_fitted:
            # The exact derivative is checked away from the stick-slip regularization width, where the C1 model has a
            # kink in the second derivative.
            hess_scale = np.abs(dforce).max()
            assert_allclose(dforce, dforce_fd, atol=1e-4 * hess_scale, rtol=1e-4)
        # Symmetric and negative semi-definite by construction.
        assert_allclose(dforce, np.swapaxes(dforce, 1, 2), tol=1e-9 * max(np.abs(dforce).max(), 1.0))
        assert np.all(np.linalg.eigvalsh(dforce) <= 1e-6 * max(np.abs(dforce).max(), 1.0))


@pytest.mark.precision("64")
def test_collider_distance_fields(show_viewer):
    scene_mismatched = create_mochi_scene()
    scene_mismatched.add_entity(gs.morphs.Sphere(radius=1.0), material=mochi_materials.Rigid(collider_type="box"))
    with pytest.raises(gs.GenesisException, match="requires a box primitive"):
        scene_mismatched.build()

    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=0.01, gravity=(0.0, 0.0, 0.0)),
        show_viewer=show_viewer,
    )
    center = (0.1, 0.2, 0.3)
    box = scene.add_entity(
        gs.morphs.Box(size=(1.0, 1.0, 1.0), pos=center, fixed=True), material=mochi_materials.Rigid()
    )
    grid_box = scene.add_entity(
        gs.morphs.Box(size=(1.0, 1.0, 1.0), pos=(center[0], center[1] + 5.0, center[2]), fixed=True),
        material=mochi_materials.Rigid(collider_type="sdf", sdf_cell_size=0.02),
    )
    sphere = scene.add_entity(
        gs.morphs.Sphere(radius=1.0, pos=(center[0], center[1] - 5.0, center[2]), fixed=True),
        material=mochi_materials.Rigid(),
    )
    plane = scene.add_entity(gs.morphs.Plane(pos=(0.0, 0.0, 1.0)), material=mochi_materials.Rigid())
    scene.build()
    solver = scene.mochi_solver

    # Probes along x through the cube center: outside, inside near the face, inside, outside, far outside.
    x_offsets = np.array([-0.6, 0.3, -0.4, 0.9, 1.4])
    expected = np.array([0.1, -0.2, -0.1, 0.4, 0.9])
    expected_grad = np.array([[-1, 0, 0], [1, 0, 0], [-1, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=float)
    points = np.array(box.get_pos().cpu().numpy())[None, :] + x_offsets[:, None] * np.array([[1.0, 0.0, 0.0]])
    distances, gradients, is_valid = solver.get_collider_distances(box.geoms[0].idx, points)
    assert bool(is_valid.all())
    assert_allclose(distances, expected, tol=1e-9)
    assert_allclose(gradients, expected_grad, tol=1e-9)
    # The grid spans 10% of the size beyond the surface. Beyond it, the field adds the distance to the grid to the
    # value at the closest grid point, which is exact along the face normal.
    grid_offsets = np.array([0.3, -0.4, -0.55, 0.55, 1.4, -0.9])
    grid_expected = np.array([-0.2, -0.1, 0.05, 0.05, 0.9, 0.4])
    grid_expected_grad = np.array([[1, 0, 0], [-1, 0, 0], [-1, 0, 0], [1, 0, 0], [1, 0, 0], [-1, 0, 0]], dtype=float)
    points = np.array(grid_box.get_pos().cpu().numpy())[None, :] + grid_offsets[:, None] * np.array([[1.0, 0.0, 0.0]])
    distances, gradients, is_valid = solver.get_collider_distances(grid_box.geoms[0].idx, points)
    assert bool(is_valid.all())
    assert_allclose(distances, grid_expected, atol=5e-4, rtol=0.0)
    assert_allclose(gradients, grid_expected_grad, atol=5e-2, rtol=0.0)

    points = np.array(sphere.get_pos().cpu().numpy())[None, :] + np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]]
    )
    distances, gradients, is_valid = solver.get_collider_distances(sphere.geoms[0].idx, points)
    assert_allclose(distances, [-1.0, 0.0, 1.0, np.sqrt(2.0) - 1.0], tol=1e-9)
    assert_allclose(np.linalg.norm(gradients[1:].cpu().numpy(), axis=-1), 1.0, tol=1e-9)

    points = np.array([[0.0, 0.0, -1.0], [3.0, -2.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 2.0]])
    distances, gradients, is_valid = solver.get_collider_distances(plane.geoms[0].idx, points)
    assert_allclose(distances, [-2.0, -1.0, 0.0, 1.0], tol=1e-9)
    assert_allclose(gradients, np.tile([[0.0, 0.0, 1.0]], (4, 1)), tol=1e-9)


@pytest.mark.precision("64")
@pytest.mark.parametrize("params_name", ["coulomb", "viscous", "damping"])
@pytest.mark.parametrize("friction_model", ["c1", "cinf"])
def test_collision_response_tangent_is_symmetric(params_name, friction_model):
    # The contact force derivative is built from grad grad^T, I - n n^T and n n^T terms only, so it is symmetric by
    # construction: the solver stores it as six floats (see func_mat3_to_sym6), which is exact only as long as every
    # response path keeps the symmetry.
    from eden.engine.solvers.mochi.data import FRICTION_MODEL

    params = CONTACT_PARAMS[params_name]
    dt_stage = 0.01
    rng = np.random.default_rng(1)
    normal = np.array([0.1, 0.4, 0.911])
    normal /= np.linalg.norm(normal)
    distances = np.array([0.003, -0.001, 0.002, -0.005, -0.012, 0.0005])
    points = distances[:, None] * normal[None, :] + rng.normal(scale=0.01, size=(len(distances), 3)) * (1 - normal)
    points_stage_start = points - rng.normal(scale=0.5 * dt_stage, size=points.shape)
    for use_fitted in (True, False):
        for implicit_normal in (True, False):
            config = make_config(
                friction_model=FRICTION_MODEL.CINF if friction_model == "cinf" else FRICTION_MODEL.C1,
                use_fitted_friction_hessian=use_fitted,
                implicit_normal_force_for_dissipation=implicit_normal,
            )
            _, _, dforce = plane_collision_response(
                points, points_stage_start, normal, -normal, params, dt_stage, config
            )
            assert_allclose(dforce, np.swapaxes(dforce, -1, -2), tol=1e-12)


def _mochi_scene(show_viewer, dt, **mochi_kwargs):
    return create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=dt, gravity=(0.0, 0.0, -9.8)),
        mochi_options=MochiOptions(**mochi_kwargs),
        show_viewer=show_viewer,
    )


def _sheet_obj(path, n_cells, size):
    axis = np.linspace(-0.5 * size, 0.5 * size, n_cells + 1)
    X, Y = np.meshgrid(axis, axis, indexing="ij")
    verts = np.stack([X.reshape(-1), Y.reshape(-1), np.zeros(X.size)], axis=-1)
    faces = []
    for i in range(n_cells):
        for j in range(n_cells):
            a = i * (n_cells + 1) + j
            faces.append([a, a + 1, a + n_cells + 2])
            faces.append([a, a + n_cells + 2, a + n_cells + 1])
    trimesh.Trimesh(vertices=verts, faces=np.array(faces), process=False).export(path)
    return str(path)


def _as_arrays(contacts):
    return {key: tensor_to_array(value) for key, value in contacts.items()}


def _scatter(contacts, side, n_vertices, entity_idx):
    """Force on the vertices of a deformable entity from the records where it is on the given side ('a' or 'b')."""
    is_side = contacts[f"entity_{side}"] == entity_idx
    verts = contacts[f"verts_{side}"][is_side]
    bary = contacts[f"bary_{side}"][is_side]
    force = contacts[f"force_{side}"][is_side]
    out = np.zeros((n_vertices, 3))
    for k in range(verts.shape[1]):
        valid = verts[:, k] >= 0
        np.add.at(out, verts[valid, k], bary[valid, k, None] * force[valid])
    return out


@pytest.mark.precision("64")
def test_soft_on_rigid_contacts(show_viewer):
    size, threshold = 0.2, 1e-3
    scene = _mochi_scene(show_viewer, 1.0 / 60.0, n_newton_iterations=8)
    plane = scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid(penalty_threshold=threshold))
    cube = scene.add_entity(
        gs.morphs.Box(size=(size, size, size), pos=(0.0, 0.0, 0.5 * size + 0.01), maxvolume=0.0005, nobisect=False),
        material=mochi_materials.Elastic(E=1e5, nu=0.45, rho=1000.0, penalty_threshold=threshold),
    )
    scene.build()
    for _ in range(90):
        scene.step()
    contacts = _as_arrays(cube.get_contacts())
    n_contacts = len(contacts["entity_a"])
    assert n_contacts > 0
    assert np.all(contacts["entity_a"] == cube.idx)
    assert np.all(contacts["entity_b"] == plane.idx)
    assert np.all(contacts["link_a"] == -1)
    assert np.all(contacts["geom_a"] == -1)
    assert np.all(contacts["link_b"] == plane.base_link.idx)
    assert np.all(contacts["geom_b"] == plane.geoms[0].idx)
    # Boundary samples spread over a triangle: the fourth slot is unused.
    assert np.all((contacts["verts_a"][:, :3] >= 0) & (contacts["verts_a"][:, :3] < cube.n_vertices))
    assert np.all(contacts["verts_a"][:, 3] == -1)
    assert_allclose(contacts["bary_a"].sum(axis=1), 1.0, tol=1e-12)
    assert np.all(contacts["verts_b"] == -1)
    assert_allclose(contacts["normal"], np.tile((0.0, 0.0, 1.0), (n_contacts, 1)), tol=1e-12)
    assert np.all(contacts["distance"] < threshold)
    assert np.all(contacts["distance"] > threshold - 5e-3)
    assert_allclose(contacts["position"][:, 2], contacts["distance"], tol=1e-12)
    assert np.all(contacts["weight"] > 0.0)
    # The records account for the whole contact force on the vertices of the body, which balances its weight.
    force_verts = tensor_to_array(cube.get_vertices_contact_force())
    assert_allclose(_scatter(contacts, "a", cube.n_vertices, cube.idx), force_verts, atol=1e-9)
    assert_allclose(contacts["force_a"].sum(axis=0), (0.0, 0.0, cube.mass * 9.8), atol=2e-3)
    # The same records are seen from the collider's side, and with the pair filter.
    for entity, other in ((plane, cube), (cube, plane)):
        view = _as_arrays(entity.get_contacts(with_entity=other))
        assert len(view["entity_a"]) == n_contacts
        assert_allclose(view["force_a"], contacts["force_a"], tol=0.0)
    assert len(plane.get_contacts(with_entity=plane)["entity_a"]) == 0


@pytest.mark.precision("64")
def test_soft_on_soft_contacts(show_viewer):
    scene = _mochi_scene(show_viewer, 1.0 / 60.0, n_newton_iterations=8)
    plane = scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    bottom = scene.add_entity(
        gs.morphs.Box(size=(0.3, 0.3, 0.1), pos=(0.0, 0.0, 0.05), maxvolume=0.0005, nobisect=False),
        material=mochi_materials.Elastic(E=1e5, nu=0.45, rho=1000.0),
    )
    top = scene.add_entity(
        gs.morphs.Box(size=(0.12, 0.12, 0.12), pos=(0.0, 0.0, 0.2), maxvolume=0.0005, nobisect=False),
        material=mochi_materials.Elastic(E=1e5, nu=0.45, rho=1000.0),
    )
    scene.build()
    assert scene.mochi_solver._has_soft_colliders
    for _ in range(150):
        scene.step()
    contacts = _as_arrays(top.get_contacts(with_entity=bottom))
    n_contacts = len(contacts["entity_a"])
    assert n_contacts > 0
    is_top_a = contacts["entity_a"] == top.idx
    assert np.all(contacts["entity_b"][is_top_a] == bottom.idx)
    assert np.all(contacts["entity_a"][~is_top_a] == bottom.idx)
    assert np.all(contacts["entity_b"][~is_top_a] == top.idx)
    for key in ("link_a", "link_b", "geom_a", "geom_b"):
        assert np.all(contacts[key] == -1)
    # The sample side spreads over a boundary triangle (the fourth slot unused), the collider side over a tetrahedron.
    for side, n_slots in (("a", 3), ("b", 4)):
        n_vertices = np.where(contacts[f"entity_{side}"] == top.idx, top.n_vertices, bottom.n_vertices)
        verts = contacts[f"verts_{side}"][:, :n_slots]
        assert np.all((verts >= 0) & (verts < n_vertices[:, None]))
        assert_allclose(contacts[f"bary_{side}"].sum(axis=1), 1.0, tol=1e-12)
    assert np.all(contacts["verts_a"][:, 3] == -1)
    # A sample point is located inside the collider body (non-negative barycentric weights) and recorded within the
    # smoothing band of the penalty (the rest-shape distance field is slightly positive near the surface).
    assert np.all(contacts["bary_b"] > -1e-12)
    assert np.all(contacts["distance"] < 1e-2)
    assert_allclose(contacts["position"][:, 2], 0.1, atol=1e-2)
    # Records where the upper body is the sample side and where it is the collider side together account for its
    # vertex contact forces, which balance its weight.
    force_top = _scatter(contacts, "a", top.n_vertices, top.idx) + _scatter(contacts, "b", top.n_vertices, top.idx)
    assert_allclose(force_top, tensor_to_array(top.get_vertices_contact_force()), atol=1e-9)
    # Slow frictional creep of the upper body leaves a small lateral component.
    assert_allclose(force_top.sum(axis=0), (0.0, 0.0, top.mass * 9.8), atol=1e-2)
    assert len(bottom.get_contacts(with_entity=top)["entity_a"]) == n_contacts
    # The lower body also touches the ground.
    all_bottom = _as_arrays(bottom.get_contacts())
    assert set(np.unique(all_bottom["entity_b"])) == {plane.idx, bottom.idx} or set(
        np.unique(np.concatenate([all_bottom["entity_a"], all_bottom["entity_b"]]))
    ) == {plane.idx, bottom.idx, top.idx}


@pytest.mark.precision("64")
def test_point_cloud_contacts(tmp_path, show_viewer):
    # A rigid ball and a small cloth patch rest on a corner-held net: the ball is carried by the net's samples
    # colliding against its sphere collider (point-cloud colliders never collide with rigid bodies, as mochi), the
    # patch by the point-cloud contact between the two cloths.
    radius, collider_radius, n_cells, size = 0.05, 0.02, 10, 0.5
    obj_path = _sheet_obj(tmp_path / "sheet.obj", n_cells, size)
    patch_path = _sheet_obj(tmp_path / "patch.obj", 4, 0.15)
    scene = _mochi_scene(show_viewer, 1.0 / 60.0, n_newton_iterations=8)
    cloth = scene.add_entity(
        gs.morphs.Mesh(file=obj_path, pos=(0.0, 0.0, 0.5)),
        material=mochi_materials.Shell(
            E=1e6, nu=0.3, rho=1000.0, thickness=2e-3, collider_radius=collider_radius, mass_damping=2.0
        ),
    )
    patch = scene.add_entity(
        gs.morphs.Mesh(file=patch_path, pos=(0.15, 0.15, 0.55)),
        material=mochi_materials.Shell(
            E=1e6, nu=0.3, rho=1000.0, thickness=2e-3, collider_radius=collider_radius, mass_damping=2.0
        ),
    )
    ball = scene.add_entity(
        gs.morphs.Sphere(radius=radius, pos=(0.0, 0.0, 0.5 + radius + 0.01)),
        material=mochi_materials.Rigid(rho=500.0),
    )
    scene.build()
    assert scene.mochi_solver._has_pc_colliders
    verts = tensor_to_array(cloth.get_vertices_position())
    corners = np.flatnonzero((np.abs(verts[:, 0]) > 0.5 * size - 1e-6) & (np.abs(verts[:, 1]) > 0.5 * size - 1e-6))
    assert len(corners) == 4
    cloth.set_vertices_fixed(corners)
    for _ in range(240):
        scene.step()
    # The ball's contacts are shell samples of the net against its sphere collider.
    contacts = _as_arrays(ball.get_contacts())
    n_contacts = len(contacts["entity_a"])
    assert n_contacts > 0
    assert np.all(contacts["entity_a"] == cloth.idx)
    assert np.all(contacts["entity_b"] == ball.idx)
    assert np.all(contacts["link_a"] == -1)
    assert np.all(contacts["geom_a"] == -1)
    assert np.all(contacts["link_b"] == ball.base_link.idx)
    assert np.all(contacts["geom_b"] == ball.geoms[0].idx)
    # Boundary samples spread over a triangle: the fourth slot is unused.
    assert np.all((contacts["verts_a"][:, :3] >= 0) & (contacts["verts_a"][:, :3] < cloth.n_vertices))
    assert np.all(contacts["verts_a"][:, 3] == -1)
    assert_allclose(contacts["bary_a"].sum(axis=1), 1.0, tol=1e-12)
    assert np.all(contacts["verts_b"] == -1)
    # Records cover the contact range of the penalty (the threshold).
    assert np.all(contacts["distance"] < 1.1e-3)
    # The collider gradient points away from the ball at every contact.
    ball_pos = tensor_to_array(ball.get_pos())
    assert np.all(np.einsum("ij,ij->i", contacts["normal"], contacts["position"] - ball_pos) > 0.0)
    # Records are consistent with the per-body readbacks: net force on the ball, force on the cloth vertices.
    ball_force = tensor_to_array(ball.get_links_net_contact_force())[0]
    assert_allclose(-contacts["force_a"].sum(axis=0), ball_force, atol=1e-9)
    # The ball still rolls slowly in the sag of the net: only the vertical balance is tight.
    assert_allclose(ball_force[2], float(tensor_to_array(ball.get_mass())) * 9.8, atol=1e-2)
    assert np.linalg.norm(ball_force[:2]) < 0.05
    assert len(cloth.get_contacts(with_entity=ball)["entity_a"]) == n_contacts
    # The patch rests on the net through point-cloud contacts: single-vertex collider records between the two cloths.
    pc_contacts = _as_arrays(patch.get_contacts(with_entity=cloth))
    n_pc = len(pc_contacts["entity_a"])
    assert n_pc > 0
    assert set(np.unique(pc_contacts["entity_a"])) | set(np.unique(pc_contacts["entity_b"])) == {cloth.idx, patch.idx}
    assert np.all(pc_contacts["link_a"] == -1)
    assert np.all(pc_contacts["link_b"] == -1)
    assert np.all(pc_contacts["verts_b"][:, 0] >= 0)
    assert np.all(pc_contacts["verts_b"][:, 1:] == -1)
    assert_allclose(pc_contacts["bary_b"], np.tile((1.0, 0.0, 0.0, 0.0), (n_pc, 1)), tol=0.0)
    # All records involving the cloth scattered onto its vertices match the vertex force readback.
    cloth_contacts = _as_arrays(cloth.get_contacts())
    assert_allclose(
        _scatter(cloth_contacts, "a", cloth.n_vertices, cloth.idx)
        + _scatter(cloth_contacts, "b", cloth.n_vertices, cloth.idx),
        tensor_to_array(cloth.get_vertices_contact_force()),
        atol=1e-9,
    )


def _mochi_scene(show_viewer, dt, gravity=(0.0, 0.0, -9.8), **mochi_kwargs):
    return create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=dt, gravity=gravity),
        mochi_options=MochiOptions(**mochi_kwargs),
        show_viewer=show_viewer,
    )


def _strip_obj(path, n_x, n_y, length, width):
    xs = np.linspace(-0.5 * length, 0.5 * length, n_x + 1)
    ys = np.linspace(-0.5 * width, 0.5 * width, n_y + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    verts = np.stack([X.reshape(-1), Y.reshape(-1), np.zeros(X.size)], axis=-1)
    faces = []
    for i in range(n_x):
        for j in range(n_y):
            a = i * (n_y + 1) + j
            faces.append([a, a + 1, a + n_y + 2])
            faces.append([a, a + n_y + 2, a + n_y + 1])
    trimesh.Trimesh(vertices=verts, faces=np.array(faces), process=False).export(path)
    return str(path)


def _hairpin_points(leg_length, gap, n_leg, n_arc, z_offset=0.0):
    """Two parallel legs joined by a half circle; the second leg is raised by z_offset."""
    x = np.linspace(0.0, leg_length, n_leg + 1)
    leg_a = np.stack([x, np.full_like(x, -0.5 * gap), np.zeros_like(x)], axis=-1)
    angles = np.linspace(-0.5 * np.pi, 0.5 * np.pi, n_arc + 1)[1:-1]
    arc = np.stack(
        [
            leg_length + 0.5 * gap * np.cos(angles),
            0.5 * gap * np.sin(angles),
            z_offset * (angles + 0.5 * np.pi) / np.pi,
        ],
        axis=-1,
    )
    leg_b = np.stack([x[::-1], np.full_like(x, 0.5 * gap), np.full_like(x, z_offset)], axis=-1)
    return np.concatenate([leg_a, arc, leg_b])


@pytest.mark.precision("64")
@pytest.mark.parametrize("self_contact", [True, False])
def test_shell_self_contact(tmp_path, show_viewer, self_contact):
    length, width, n_x, n_y, radius = 0.6, 0.15, 12, 3, 0.02
    obj_path = _strip_obj(tmp_path / "strip.obj", n_x, n_y, length, width)
    scene = _mochi_scene(show_viewer, 1.0 / 60.0, n_newton_iterations=8)
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid(penalty_coefficient=1e7))
    cloth = scene.add_entity(
        gs.morphs.Mesh(file=obj_path, pos=(0.0, 0.0, 1e-3)),
        material=mochi_materials.Shell(
            E=1e5,
            nu=0.3,
            rho=200.0,
            thickness=1e-3,
            collider_radius=radius,
            penalty_coefficient=1e7,
            mass_damping=5.0,
            self_contact=self_contact,
        ),
    )
    scene.build()
    rest = tensor_to_array(cloth.get_vertices_position())
    pinned = np.flatnonzero(rest[:, 0] < -0.5 * length + 1e-6)
    driven = np.flatnonzero(rest[:, 0] > 0.5 * length - 1e-6)
    cloth.set_vertices_fixed(pinned)
    # Fold the strip over onto itself: the free edge travels along a half circle about the middle of the strip and
    # lands above the pinned edge.
    n_fold = 90
    for i_step in range(n_fold):
        angle = np.pi * (i_step + 1) / n_fold
        target = rest[driven].copy()
        target[:, 0] = 0.5 * length * np.cos(angle)
        target[:, 2] = 0.5 * length * np.sin(angle) + 1.5 * radius * (i_step + 1) / n_fold + 1e-3
        cloth.set_vertices_target(driven, target)
        scene.step()
    for _ in range(150):
        scene.step()
    pos = tensor_to_array(cloth.get_vertices_position())
    # Interior vertices of the folded half (excluding the driven edge and the fold).
    upper = np.flatnonzero((rest[:, 0] > 0.1 * length) & (rest[:, 0] < 0.5 * length - 1e-6))
    lower = np.flatnonzero(rest[:, 0] < -0.1 * length)
    height = np.median(pos[upper, 2]) - np.median(pos[lower, 2])
    if self_contact:
        # The upper layer rests on the collider spheres of the lower layer.
        assert 0.6 * radius < height < 1.3 * radius
    else:
        # Without self-contact the upper layer falls through onto the ground.
        assert height < 0.3 * radius


def _segments_min_distance(pa, pb):
    """Smallest distance between the segments of two polylines (pa, pb: (n, 3) node arrays)."""
    best = np.inf
    for i in range(len(pa) - 1):
        for j in range(len(pb) - 1):
            p0, u = pa[i], pa[i + 1] - pa[i]
            q0, v = pb[j], pb[j + 1] - pb[j]
            w = p0 - q0
            a, b, c, d, e = u @ u, u @ v, v @ v, u @ w, v @ w
            den = a * c - b * b
            s_ = np.clip((b * e - c * d) / den, 0.0, 1.0) if den > 1e-14 else 0.0
            t_ = (b * s_ + e) / c
            if t_ < 0.0:
                t_, s_ = 0.0, np.clip(-d / a, 0.0, 1.0)
            elif t_ > 1.0:
                t_, s_ = 1.0, np.clip((b - d) / a, 0.0, 1.0)
            best = min(best, np.linalg.norm(w + s_ * u - t_ * v))
    return best


@pytest.mark.precision("64")
@pytest.mark.parametrize("self_contact", [True, False])
def test_rod_self_contact(show_viewer, self_contact):
    # Segments as long as the radius so that the chain of collider spheres has no gaps a rod could slip through; the
    # second leg is slightly raised so that the legs can pass over each other instead of meeting head-on in a plane.
    leg_length, gap, radius, n_leg, n_arc = 0.4, 0.1, 0.01, 40, 16
    points = _hairpin_points(leg_length, gap, n_leg, n_arc, z_offset=0.3 * radius)
    scene = _mochi_scene(show_viewer, 0.01, gravity=(0.0, 0.0, 0.0), n_newton_iterations=8)
    rod = scene.add_entity(
        Rod(points=points, radius=radius),
        material=mochi_materials.Rod(
            E=1e7,
            nu=0.3,
            rho=1000.0,
            mass_damping=1.0,
            self_contact=self_contact,
            self_contact_exclusion_ratio=3.0,
        ),
    )
    scene.build()
    rest = tensor_to_array(rod.get_vertices_position())
    n_nodes = len(points)
    # Swap the sides of the two clamped ends (two nodes each) so that the legs have to pass each other.
    ends = np.array([0, 1, n_nodes - 2, n_nodes - 1])
    # The prescribed end segments cross by construction: measure the free parts of the legs.
    leg_a = np.arange(3, n_leg + 1)
    leg_b = n_nodes - 1 - leg_a
    n_press = 100
    distance = np.inf
    for i_step in range(n_press + 150):
        if i_step < n_press:
            s = (i_step + 1) / n_press
            target = rest[ends].copy()
            target[:, 1] = rest[ends, 1] * (1.0 - 2.0 * s)
            rod.set_vertices_target(ends, target)
        scene.step()
        pos = tensor_to_array(rod.get_vertices_position())
        assert np.all(np.isfinite(pos))
        # Closest approach of the two legs over the whole motion (they end up on swapped sides either way).
        distance = min(distance, _segments_min_distance(pos[leg_a], pos[leg_b]))
    if self_contact:
        # The legs pass over each other, kept apart by the collider spheres of their nodes.
        assert distance > 0.6 * radius
    else:
        # Without self-contact the legs pass through each other's spheres at their initial offset.
        assert distance < 0.45 * radius


@pytest.mark.precision("64")
def test_alignment_smoothing_gate_and_fade():
    """Smooth normal-alignment gate (x^2 (3 - 2x)) scales contact stiffness linearly and shifts friction fade cutoff."""
    normal = np.array([0.0, 0.0, 1.0])
    dt_stage = 0.01
    point = np.array([[0.0, 0.0, -0.002]])
    point_start = np.array([[-0.001, 0.0, -0.002]])
    # Pure normal penalty (no friction/damping) to verify the smoothstep mask directly.
    max_align = 0.0
    align_smooth = 0.2
    width = align_smooth * (max_align + 1.0)  # 0.2
    cutoff = max_align + 0.5 * width  # 0.1
    params_smooth = (1e9, 5e-3, 1e-3, 0.0, 1e-2, 0.0, 0.0, max_align, align_smooth)
    params_sharp = (1e9, 5e-3, 1e-3, 0.0, 1e-2, 0.0, 0.0, max_align, 0.0)
    config = make_config(fade_friction=False)

    e_ref, f_ref, d_ref = plane_collision_response(
        point, point_start, normal, np.array([0.0, 0.0, -1.0]), params_smooth, dt_stage, config
    )
    assert e_ref[0] > 0.0

    for align in (-0.15, -0.05, 0.0, 0.05, 0.15):
        n_colliding = np.array([np.sqrt(max(1.0 - align * align, 0.0)), 0.0, align])
        e, f, d = plane_collision_response(point, point_start, normal, n_colliding, params_smooth, dt_stage, config)
        x = np.clip((max_align - align) / width + 0.5, 0.0, 1.0)
        expected_mask = x * x * (3.0 - 2.0 * x)
        assert_allclose(e, expected_mask * e_ref, rtol=1e-12, atol=1e-12)
        assert_allclose(f, expected_mask * f_ref, rtol=1e-12, atol=1e-12)
        assert_allclose(d, expected_mask * d_ref, rtol=1e-12, atol=1e-12)

    # Sharp cutoff (align_smooth == 0): full response just below max_align, zero just above.
    e_below, _, _ = plane_collision_response(
        point, point_start, normal, np.array([np.sqrt(1.0 - 1e-8), 0.0, -1e-4]), params_sharp, dt_stage, config
    )
    e_above, _, _ = plane_collision_response(
        point, point_start, normal, np.array([np.sqrt(1.0 - 1e-8), 0.0, 1e-4]), params_sharp, dt_stage, config
    )
    assert_allclose(e_below, e_ref, rtol=1e-12, atol=1e-12)
    assert_allclose(e_above, 0.0, atol=0.0)

    # Friction fade uses cutoff = max_align + 0.5 * width: at align = 0.05 (> max_align, < cutoff), fade is positive.
    params_fric = (1e9, 5e-3, 1e-3, 0.5, 1e-4, 0.0, 0.0, max_align, align_smooth)
    align = 0.05
    n_colliding = np.array([np.sqrt(1.0 - align * align), 0.0, align])
    _, f_fade, _ = plane_collision_response(
        point, point_start, normal, n_colliding, params_fric, dt_stage, make_config(fade_friction=True)
    )
    _, f_nofade, _ = plane_collision_response(
        point, point_start, normal, n_colliding, params_fric, dt_stage, make_config(fade_friction=False)
    )
    expected_fade = (cutoff - align) / (cutoff + 1.0)
    assert abs(f_nofade[0, 0]) > 0.0
    assert_allclose(f_fade[0, 0], expected_fade * f_nofade[0, 0], rtol=1e-12, atol=1e-12)


@pytest.mark.precision("64")
def test_dissipation_normal_is_normalized_when_using_colliding_normal():
    """When friction_with_collider_normal is False, dissipation uses unit(-n_colliding) regardless of |n_colliding|."""
    normal = np.array([0.0, 0.0, 1.0])
    n_unit = np.array([0.3, -0.2, -0.93])
    n_unit /= np.linalg.norm(n_unit)
    dt_stage = 0.01
    point = np.array([[0.0, 0.0, -0.002]])
    point_start = np.array([[-0.002, 0.001, -0.001]])
    # max_alignment_normals=1.0 disables the alignment gate so only the dissipation normal path is tested.
    params = (1e9, 5e-3, 1e-3, 0.5, 1e-3, 100.0, 50.0, 1.0, 0.0)
    config = make_config(friction_with_collider_normal=False, fade_friction=False)

    e_unit, f_unit, d_unit = plane_collision_response(point, point_start, normal, n_unit, params, dt_stage, config)
    e_scaled, f_scaled, d_scaled = plane_collision_response(
        point, point_start, normal, 2.5 * n_unit, params, dt_stage, config
    )
    assert_allclose(e_scaled, e_unit, rtol=1e-12, atol=1e-12)
    assert_allclose(f_scaled, f_unit, rtol=1e-12, atol=1e-12)
    assert_allclose(d_scaled, d_unit, rtol=1e-12, atol=1e-12)
    assert_allclose(d_scaled, np.swapaxes(d_scaled, 1, 2), tol=1e-9 * max(np.abs(d_scaled).max(), 1.0))
    assert np.all(np.linalg.eigvalsh(d_scaled) <= 1e-6 * max(np.abs(d_scaled).max(), 1.0))

    # Friction-only check: tangential dissipation force is perpendicular to n_unit (not the collider normal).
    params_fric_only = (1e9, 5e-3, 1e-3, 0.5, 1e-3, 0.0, 0.0, 1.0, 0.0)
    _, f_normal_only, _ = plane_collision_response(
        point, point_start, normal, n_unit, (1e9, 5e-3, 1e-3, 0.0, 1e-3, 0.0, 0.0, 1.0, 0.0), dt_stage, config
    )
    _, f_with_fric, _ = plane_collision_response(point, point_start, normal, n_unit, params_fric_only, dt_stage, config)
    f_fric = f_with_fric[0] - f_normal_only[0]
    assert np.linalg.norm(f_fric) > 1.0
    assert_allclose(np.dot(f_fric, n_unit), 0.0, atol=1e-9 * np.linalg.norm(f_fric))


@pytest.mark.precision("64")
def test_degenerate_sample_uses_collider_normal_for_dissipation():
    """Normal motion produces no tangential friction even when the sample triangle collapses."""
    point = np.array([[0.0, 0.0, -0.002]])
    start = np.array([[0.0, 0.0, -0.001]])
    normal = np.array([0.0, 0.0, 1.0])
    config = make_config(friction_with_collider_normal=False, fade_friction=False)
    params = (1e9, 5e-3, 1e-3, 0.5, 1e-3, 100.0, 50.0, 1.0, 0.0)

    def response(sample_normal):
        return plane_collision_response(point, start, normal, sample_normal, params, 0.01, config)

    for actual, expected in zip(response(np.zeros(3)), response(-normal)):
        assert_allclose(actual, expected, tol=0.0)


@pytest.mark.precision("64")
def test_rigid_contact_update_validates_before_writing(show_viewer):
    from genesis.utils.misc import qd_to_numpy

    scene = _mochi_scene(show_viewer, 0.01)
    body = scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1)), material=mochi_materials.Rigid())
    scene.build()
    geoms = scene.mochi_solver.mochi_info.geoms
    body.set_contact_params(friction=0.25, alignment_smoothing_fraction=0.0)
    for invalid in (-0.1, 3.0, np.nan):
        with pytest.raises(gs.GenesisException, match="alignment_smoothing_fraction"):
            body.set_contact_params(friction=0.75, alignment_smoothing_fraction=invalid)
    assert qd_to_numpy(geoms.friction)[0] == 0.25
    assert qd_to_numpy(geoms.alignment_smoothing_fraction)[0] == 0.0
    body.set_contact_params(alignment_smoothing_fraction=1.0)
    assert qd_to_numpy(geoms.alignment_smoothing_fraction)[0] == 1.0


@pytest.mark.precision("64")
@pytest.mark.parametrize("collider_type", ["box", "sdf"])
def test_negative_penalty_threshold_does_not_erode_aabb(collider_type, show_viewer):
    """Negative penalty_threshold delays contact activation to penetration without shrinking broadphase AABBs."""
    thr = -0.01
    scene = _mochi_scene(show_viewer, 1.0 / 60.0, n_newton_iterations=8)
    scene.add_entity(
        gs.morphs.Box(size=(1.0, 1.0, 0.2), pos=(0.0, 0.0, 0.1), fixed=True),
        material=mochi_materials.Rigid(
            collider_type=collider_type,
            penalty_coefficient=1e7,
            penalty_smoothing_half_distance=5e-3,
            penalty_threshold=thr,
        ),
    )
    box = scene.add_entity(
        gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.3)),
        material=mochi_materials.Rigid(penalty_coefficient=1e7, penalty_threshold=thr),
    )
    soft_cube = scene.add_entity(
        gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.25, 0.0, 0.3), maxvolume=0.0005, nobisect=False),
        material=mochi_materials.Elastic(E=1e5, nu=0.4, rho=1000.0, penalty_coefficient=1e7, penalty_threshold=thr),
    )
    scene.build()
    for _ in range(120):
        scene.step()
    # Nominal surface is z = 0.2; with penalty_threshold = -0.01, the box center settles near 0.2 + 0.05 - 0.01 = 0.24.
    box_z = float(tensor_to_array(box.get_pos())[2])
    assert 0.233 < box_z < 0.242
    assert_allclose(box.get_vel(), 0.0, atol=1e-3)
    mass = float(tensor_to_array(box.get_mass()))
    assert_allclose(tensor_to_array(box.get_links_net_contact_force())[0], (0.0, 0.0, mass * 9.8), atol=1e-2)
    # The soft cube also rests ~1 cm sunk into the surface rather than falling through.
    soft_z_min = float(tensor_to_array(soft_cube.get_vertices_position())[:, 2].min())
    assert 0.183 < soft_z_min < 0.192
    assert_allclose(
        tensor_to_array(soft_cube.get_vertices_contact_force()).sum(axis=0),
        (0.0, 0.0, soft_cube.mass * 9.8),
        atol=2e-2,
    )


@pytest.mark.precision("64")
def test_negative_threshold_on_solid_collider(show_viewer):
    """A shallow overlap activates only after the solid collider's threshold is raised."""
    scene = _mochi_scene(show_viewer, 1e-4, gravity=(0.0, 0.0, 0.0))
    bottom = scene.add_entity(
        gs.morphs.Box(size=(0.3, 0.3, 0.1), pos=(0.0, 0.0, 0.05), maxvolume=0.0005, nobisect=False),
        material=mochi_materials.Elastic(E=1e5, nu=0.4, rho=1000.0, penalty_threshold=-0.03),
    )
    top = scene.add_entity(
        gs.morphs.Box(size=(0.12, 0.12, 0.12), pos=(0.0, 0.0, 0.15), maxvolume=0.0005, nobisect=False),
        material=mochi_materials.Elastic(E=1e5, nu=0.4, rho=1000.0, penalty_threshold=-0.03),
    )
    scene.build()
    scene.step()
    assert len(top.get_contacts(with_entity=bottom)["entity_a"]) == 0
    bottom.set_contact_params(penalty_threshold=-0.002)
    scene.step()
    contacts = _as_arrays(top.get_contacts(with_entity=bottom))
    assert len(contacts["entity_a"]) > 0
    assert np.all(contacts["entity_b"] == bottom.idx)
    assert np.all(contacts["distance"] <= -0.002)
    assert np.linalg.norm(contacts["force_a"]) > 0


@pytest.mark.precision("64")
@pytest.mark.parametrize("friction_model", ["c1", "cinf"])
def test_elasto_plastic_collision_response_is_gradient_of_potential(friction_model):
    """Elasto-plastic Coulomb friction response matches central finite differences of its energy and force."""
    from eden.engine.solvers.mochi.data import FRICTION_MODEL

    params = CONTACT_PARAMS["coulomb"]
    dt_stage = 0.01
    presliding = 1e-4
    rng = np.random.default_rng(7)
    normal = np.array([0.2, -0.3, 0.933])
    normal /= np.linalg.norm(normal)
    colliding_normal = -normal
    # Mix of sticking (|slip| < presliding) and sliding (|slip| > presliding) points with nonzero anchor offsets.
    distances = np.array([-0.003, -0.004, -0.002, -0.005, 0.002])
    points = distances[:, None] * normal[None, :] + rng.normal(scale=1e-3, size=(len(distances), 3)) * (1 - normal)
    points_stage_start = points - rng.normal(scale=5e-5, size=points.shape)
    anchor_offsets = np.array(
        [
            [2e-5, -1e-5, 0.0],
            [3e-4, 1e-4, 0.0],
            [0.0, 4e-5, 2e-4],
            [-5e-4, 2e-4, -1e-4],
            [1e-4, 0.0, 0.0],
        ]
    )
    config = make_config(
        friction_model=FRICTION_MODEL.CINF if friction_model == "cinf" else FRICTION_MODEL.C1,
        use_fitted_friction_hessian=False,
        has_elasto_plastic_friction=True,
    )
    _energy, force, dforce = plane_collision_response(
        points,
        points_stage_start,
        normal,
        colliding_normal,
        params,
        dt_stage,
        config,
        use_elasto_plastic=True,
        presliding_disp=presliding,
        anchor_offsets=anchor_offsets,
    )
    eps = 1e-8
    force_fd = np.zeros_like(force)
    dforce_fd = np.zeros_like(dforce)
    for axis in range(3):
        delta = np.zeros(3)
        delta[axis] = eps
        e_p, f_p, _ = plane_collision_response(
            points + delta,
            points_stage_start,
            normal,
            colliding_normal,
            params,
            dt_stage,
            config,
            use_elasto_plastic=True,
            presliding_disp=presliding,
            anchor_offsets=anchor_offsets,
        )
        e_m, f_m, _ = plane_collision_response(
            points - delta,
            points_stage_start,
            normal,
            colliding_normal,
            params,
            dt_stage,
            config,
            use_elasto_plastic=True,
            presliding_disp=presliding,
            anchor_offsets=anchor_offsets,
        )
        force_fd[:, axis] = -(e_p - e_m) / (2.0 * eps)
        dforce_fd[:, :, axis] = (f_p - f_m) / (2.0 * eps)
    scale = np.abs(force).max()
    assert_allclose(force, force_fd, atol=1e-5 * scale, rtol=1e-5)
    hess_scale = np.abs(dforce).max()
    assert_allclose(dforce, dforce_fd, atol=1e-4 * hess_scale, rtol=1e-4)
    assert_allclose(dforce, np.swapaxes(dforce, 1, 2), tol=1e-9 * max(hess_scale, 1.0))
    assert np.all(np.linalg.eigvalsh(dforce) <= 1e-6 * max(hess_scale, 1.0))


@pytest.mark.precision("64")
def test_elasto_plastic_inclined_plane_zero_creep_and_slip(show_viewer):
    """Elasto-plastic friction holds a static block on an inclined plane below mu without creep, and slips smoothly
    at a = g (sin theta - mu cos theta) above mu.
    """
    dt = 0.005
    g = 9.81

    # 1) Below Coulomb limit: theta = 15 deg (tan theta = 0.268 < mu = 0.5). Gravity tilted in XZ so plane stays flat.
    theta_hold = np.deg2rad(15.0)
    gravity_hold = (g * np.sin(theta_hold), 0.0, -g * np.cos(theta_hold))
    drifts = {}
    for ep in (False, True):
        scene = create_mochi_scene(
            sim_options=gs.options.SimOptions(dt=dt, gravity=gravity_hold),
            mochi_options=MochiOptions(
                n_newton_iterations=8,
                linesearch_type="wolfe_strong",
                n_linesearch_iterations=8,
                newton_rel_tol=0.0,
                use_sleeping=False,
            ),
            show_viewer=show_viewer,
        )
        mat = mochi_materials.Rigid(
            friction=0.5,
            prefer_elasto_plastic_friction=ep,
            presliding_displacement=1e-4,
            friction_falloff_vel=0.05,
        )
        scene.add_entity(gs.morphs.Plane(), material=mat)
        box = scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.05)), material=mat)
        scene.build()
        for _ in range(80):
            scene.step()
        x_mid = float(tensor_to_array(box.get_pos())[0])
        for _ in range(80):
            scene.step()
        x_end = float(tensor_to_array(box.get_pos())[0])
        drifts[ep] = x_end - x_mid
        scene.destroy()
    # Velocity-regularized friction creeps steadily; elasto-plastic friction holds with near-zero creep.
    assert drifts[False] > 5e-3
    assert abs(drifts[True]) < 1e-6

    # 2) Above Coulomb limit: theta = 25 deg (tan theta = 0.466 > mu = 0.2).
    theta_slip = np.deg2rad(25.0)
    mu_slip = 0.2
    gravity_slip = (g * np.sin(theta_slip), 0.0, -g * np.cos(theta_slip))
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=dt, gravity=gravity_slip),
        mochi_options=MochiOptions(
            n_newton_iterations=8,
            linesearch_type="wolfe_strong",
            n_linesearch_iterations=8,
            newton_rel_tol=0.0,
        ),
        show_viewer=show_viewer,
    )
    mat_slip = mochi_materials.Rigid(
        friction=mu_slip,
        prefer_elasto_plastic_friction=True,
        presliding_displacement=1e-4,
    )
    scene.add_entity(gs.morphs.Plane(), material=mat_slip)
    box = scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.05)), material=mat_slip)
    scene.build()
    for _ in range(20):
        scene.step()
    vx_0 = float(tensor_to_array(box.get_vel())[0])
    n_measure = 60
    for _ in range(n_measure):
        scene.step()
    vx_1 = float(tensor_to_array(box.get_vel())[0])
    a_measured = (vx_1 - vx_0) / (n_measure * dt)
    a_expected = g * (np.sin(theta_slip) - mu_slip * np.cos(theta_slip))
    assert_allclose(a_measured, a_expected, rtol=0.03, atol=0.05)


@pytest.mark.precision("64")
def test_elasto_plastic_soft_on_rigid_and_grasp_hold(show_viewer):
    """Elasto-plastic friction eliminates creep both for a soft solid on an inclined rigid plane and for a rigid box
    held vertically by a horizontal pinch grasp under gravity.
    """
    dt = 0.005
    g = 9.81
    theta = np.deg2rad(15.0)
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=dt, gravity=(g * np.sin(theta), 0.0, -g * np.cos(theta))),
        mochi_options=MochiOptions(
            n_newton_iterations=8,
            linesearch_type="wolfe_strong",
            n_linesearch_iterations=8,
            newton_rel_tol=0.0,
            use_sleeping=False,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
        material=mochi_materials.Rigid(friction=0.5, prefer_elasto_plastic_friction=True),
    )
    soft_cube = scene.add_entity(
        gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.05), maxvolume=0.0005, nobisect=False),
        material=mochi_materials.Elastic(
            E=1e5,
            nu=0.4,
            rho=1000.0,
            stiffness_damping=1e-2,
            friction=0.5,
            prefer_elasto_plastic_friction=True,
            presliding_displacement=1e-4,
        ),
    )
    scene.build()
    for _ in range(100):
        scene.step()
    x_mid = float(tensor_to_array(soft_cube.get_vertices_position())[:, 0].mean())
    for _ in range(80):
        scene.step()
    x_end = float(tensor_to_array(soft_cube.get_vertices_position())[:, 0].mean())
    assert abs(x_end - x_mid) < 1e-6
    scene.destroy()

    # Horizontal pinch grasp: two fixed rigid walls squeeze a 0.1 m box by 2 mm per side -> huge normal force.
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=dt, gravity=(0.0, 0.0, -g)),
        mochi_options=MochiOptions(
            n_newton_iterations=8,
            linesearch_type="wolfe_strong",
            n_linesearch_iterations=8,
            newton_rel_tol=0.0,
            use_sleeping=False,
        ),
        show_viewer=show_viewer,
    )
    pad_mat = mochi_materials.Rigid(
        friction=0.6,
        penalty_coefficient=1e8,
        prefer_elasto_plastic_friction=True,
        presliding_displacement=1e-4,
    )
    scene.add_entity(gs.morphs.Box(size=(0.04, 0.14, 0.14), pos=(-0.068, 0.0, 0.3), fixed=True), material=pad_mat)
    scene.add_entity(gs.morphs.Box(size=(0.04, 0.14, 0.14), pos=(0.068, 0.0, 0.3), fixed=True), material=pad_mat)
    held_box = scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.3)), material=pad_mat)
    scene.build()
    for _ in range(80):
        scene.step()
    z_mid = float(tensor_to_array(held_box.get_pos())[2])
    for _ in range(80):
        scene.step()
    z_end = float(tensor_to_array(held_box.get_pos())[2])
    assert abs(z_end - z_mid) < 1e-6


@pytest.mark.precision("64")
def test_elasto_plastic_checkpoint_reset_and_three_kernel_parity(show_viewer):
    """Elasto-plastic contact friction matches across pipeline, monolith and graph kernels, preserves preload across
    SolverCheckpoint save/restore, clears preload on external pose resets, and refuses enabling EP post-build if
    no entity opted in at build.
    """
    dt = 0.005
    g = 9.81
    theta = np.deg2rad(15.0)
    gravity = (g * np.sin(theta), 0.0, -g * np.cos(theta))

    def build_scene(step_kernel):
        scene = create_mochi_scene(
            sim_options=gs.options.SimOptions(dt=dt, gravity=gravity),
            mochi_options=MochiOptions(
                integrator="bdf2",
                n_newton_iterations=8,
                linesearch_type="wolfe_strong",
                n_linesearch_iterations=8,
                newton_rel_tol=0.0,
                step_kernel=step_kernel,
            ),
            show_viewer=show_viewer,
        )
        mat = mochi_materials.Rigid(friction=0.5, prefer_elasto_plastic_friction=True, presliding_displacement=1e-4)
        scene.add_entity(gs.morphs.Plane(), material=mat)
        box = scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.05)), material=mat)
        scene.build(n_envs=2)
        return scene, box

    # 3-kernel parity
    final_pos = {}
    for sk in ("pipeline", "monolith", "graph"):
        scene, box = build_scene(sk)
        for _ in range(30):
            scene.step()
        final_pos[sk] = tensor_to_array(box.get_pos()).copy()
        scene.destroy()
    assert_allclose(final_pos["monolith"], final_pos["pipeline"], atol=1e-12, rtol=0.0)
    assert_allclose(final_pos["graph"], final_pos["pipeline"], atol=1e-12, rtol=0.0)

    # Checkpoint save/restore bit-exact continuity with active friction preload
    scene, box = build_scene("pipeline")
    for _ in range(15):
        scene.step()
    ckpt = scene.mochi_solver.get_state()
    for _ in range(15):
        scene.step()
    expected_pos = tensor_to_array(box.get_pos()).copy()
    expected_anchors = scene.mochi_solver.contact_state.anchor_point.to_numpy().copy()

    # Poison scratch buffers and restore checkpoint
    scene.mochi_solver.contact_state.next_anchor_count.fill(-1)
    scene.mochi_solver.contact_state.next_anchor_geom.fill(-1)
    scene.mochi_solver.set_state(ckpt)
    for _ in range(15):
        scene.step()
    assert_allclose(tensor_to_array(box.get_pos()), expected_pos, atol=0.0, rtol=0.0)
    assert_allclose(scene.mochi_solver.contact_state.anchor_point.to_numpy(), expected_anchors, atol=0.0, rtol=0.0)

    # External pose reset flushes cleared friction anchors before get_state() on the reset env only.
    box.set_pos(np.array([[0.2, 0.0, 0.2]]), envs_idx=[0])
    ckpt_after_reset = scene.mochi_solver.get_state()
    anchor_geoms_pre_step = scene.mochi_solver.contact_state.anchor_geom.to_numpy()
    assert np.all(anchor_geoms_pre_step[:, :, 0] == -1)
    assert np.any(anchor_geoms_pre_step[:, :, 1] >= 0)
    scene.step()
    scene.mochi_solver.set_state(ckpt_after_reset)
    anchor_geoms = scene.mochi_solver.contact_state.anchor_geom.to_numpy()
    assert np.all(anchor_geoms[:, :, 0] == -1)
    assert np.any(anchor_geoms[:, :, 1] >= 0)
    scene.destroy()

    # Post-build enabling of prefer_elasto_plastic_friction fails loudly when no entity enabled it at build,
    # and invalid non-boolean inputs fail material validation rather than raising a NumPy TypeError or ValueError.
    scene_no_ep = create_mochi_scene(show_viewer=show_viewer)
    plane = scene_no_ep.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    soft_box = scene_no_ep.add_entity(
        gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.2), maxvolume=0.001, nobisect=False),
        material=mochi_materials.Elastic(E=1e5),
    )
    scene_no_ep.build()
    for ent in (plane, soft_box):
        with pytest.raises(gs.GenesisException, match="prefer_elasto_plastic_friction"):
            ent.set_contact_params(prefer_elasto_plastic_friction=True)
        with pytest.raises(gs.GenesisException, match="should be a valid boolean"):
            ent.set_contact_params(prefer_elasto_plastic_friction="yes")
    scene_no_ep.destroy()


@pytest.mark.precision("64")
def test_elasto_plastic_curved_collider_impact_anchor_stays_on_surface(show_viewer):
    """On a fresh drop onto a curved collider, anchors initialize on the contact tangent plane (zero normal drift)
    rather than storing the pre-impact airborne pose.
    """
    dt = 0.01
    radius = 0.2
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=dt, gravity=(0.0, 0.0, -9.81)),
        mochi_options=MochiOptions(
            n_newton_iterations=8,
            linesearch_type="wolfe_strong",
            n_linesearch_iterations=8,
            newton_rel_tol=0.0,
        ),
        show_viewer=show_viewer,
    )
    mat = mochi_materials.Rigid(friction=0.5, prefer_elasto_plastic_friction=True, presliding_displacement=1e-4)
    sphere = scene.add_entity(gs.morphs.Sphere(radius=radius, pos=(0.0, 0.0, radius), fixed=True), material=mat)
    # Drop a box from 3 cm above the sphere apex with small horizontal velocity.
    box = scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 2.0 * radius + 0.08)), material=mat)
    scene.build()
    box.set_dofs_velocity([0.05, 0.0, -1.0, 0.0, 0.0, 0.0])

    contact_state = scene.mochi_solver.contact_state
    sphere_geom_idx = sphere.geoms[0].idx
    found_impact = False
    for _ in range(15):
        scene.step()
        ageom = contact_state.anchor_geom.to_numpy()[:, :, 0]
        apoint = contact_state.anchor_point.to_numpy()[:, :, 0]
        mask = ageom == sphere_geom_idx
        if np.any(mask):
            found_impact = True
            # Every anchor point on the sphere collider (in sphere-local frame) must lie near radius, not centimeters
            # in mid-air from the pre-impact step start.
            radii = np.linalg.norm(apoint[mask], axis=-1)
            assert np.all(np.abs(radii - radius) < 2e-3)
            break
    assert found_impact
    scene.destroy()
