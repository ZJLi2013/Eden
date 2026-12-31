"""Thin shells in the MochiSolver: stencil derivatives, the cloth drop against mochi, hanging and draping sheets."""

import genesis as gs
import numpy as np
import pytest
import quadrants as qd
import trimesh
from genesis.utils.misc import tensor_to_array

from eden.engine.solvers.mochi import MochiOptions, create_mochi_scene
from eden.engine.solvers.mochi import materials as mochi_materials
from eden.engine.solvers.mochi.shell import func_shell_elastic, func_shell_rest_data
from tests.engine.solvers.mochi.conftest import load_reference, mochi_to_genesis
from tests.support.asserts import assert_allclose


def _mochi_scene(show_viewer, dt, gravity=(0.0, 0.0, -9.8), **mochi_kwargs):
    return create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=dt, gravity=gravity),
        mochi_options=MochiOptions(**mochi_kwargs),
        show_viewer=show_viewer,
    )


def _sheet_mesh(n_cells, size):
    """Square sheet in the x-y plane, consistently wound (normals along +z)."""
    axis = np.linspace(-0.5 * size, 0.5 * size, n_cells + 1)
    X, Y = np.meshgrid(axis, axis, indexing="ij")
    verts = np.stack([X.reshape(-1), Y.reshape(-1), np.zeros(X.size)], axis=-1)
    faces = []
    for i in range(n_cells):
        for j in range(n_cells):
            a = i * (n_cells + 1) + j
            faces.append([a, a + 1, a + n_cells + 2])
            faces.append([a, a + n_cells + 2, a + n_cells + 1])
    return verts, np.array(faces)


def _write_obj(path, verts, faces):
    trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(path)
    return str(path)


@qd.kernel
def _kernel_shell_stencil(
    x_in: qd.types.ndarray(),
    X_in: qd.types.ndarray(),
    missing: qd.types.ndarray(),
    lam: float,
    mu: float,
    alpha: float,
    beta: float,
    k_collapse: float,
    k_stiffen: float,
    energy: qd.types.ndarray(),
    res: qd.types.ndarray(),
    K: qd.types.ndarray(),
    project: qd.template(),
):
    x = qd.Matrix.zero(gs.qd_float, 6, 3)
    X = qd.Matrix.zero(gs.qd_float, 6, 3)
    for a in qd.static(range(6)):
        for i in qd.static(range(3)):
            x[a, i] = x_in[a, i]
            X[a, i] = X_in[a, i]
    is_missing = qd.Vector([missing[0] != 0, missing[1] != 0, missing[2] != 0])
    area, A_inv, B = func_shell_rest_data(X, is_missing, 1e-30)
    zero = qd.Matrix.zero(gs.qd_float, 2, 2)
    e, r, Km, _eps_m, _s = func_shell_elastic(
        x,
        X,
        is_missing,
        area,
        A_inv,
        B,
        lam,
        mu,
        alpha,
        beta,
        k_collapse,
        k_stiffen,
        0.0,
        zero,
        zero,
        1e-30,
        project,
        True,
    )
    energy[0] = e
    for p in qd.static(range(18)):
        res[p] = r[p]
        for q in qd.static(range(18)):
            K[p, q] = Km[p, q]


def _shell_stencil(x, X, missing, params, project, k_collapse=0.0, k_stiffen=0.0):
    energy = np.zeros(1, dtype=gs.np_float)
    res = np.zeros(18, dtype=gs.np_float)
    K = np.zeros((18, 18), dtype=gs.np_float)
    _kernel_shell_stencil(
        np.ascontiguousarray(x, dtype=gs.np_float),
        np.ascontiguousarray(X, dtype=gs.np_float),
        np.asarray(missing, dtype=np.int32),
        *params,
        float(k_collapse),
        float(k_stiffen),
        energy,
        res,
        K,
        project,
    )
    return float(energy[0]), res.astype(np.float64), K.astype(np.float64)


@pytest.mark.precision("64")
@pytest.mark.parametrize("missing", [(0, 0, 0), (1, 0, 0), (0, 1, 1)])
def test_shell_stencil_finite_difference(missing):
    rng = np.random.default_rng(3)
    params = (300.0, 400.0, 2e-3, 7e-3)
    X = np.array(
        [[0, 0, 0], [0.1, 0, 0], [0.03, 0.09, 0], [0.13, 0.09, 0.02], [-0.06, 0.05, -0.01], [0.05, -0.08, 0.015]],
        dtype=float,
    )
    X[:3] += 0.005 * rng.standard_normal((3, 3))
    # Rest state: no energy, no residual, positive-semidefinite tangent.
    energy, res, K = _shell_stencil(X, X, missing, params, True)
    assert_allclose(energy, 0.0, atol=1e-14)
    assert_allclose(res, 0.0, atol=1e-12)
    assert np.linalg.eigvalsh(K).min() > -1e-9 * np.abs(K).max()
    # Generic deformation: the residual is the gradient of the energy, the tangent its derivative up to the dropped
    # geometric bending term.
    x = X + 0.01 * rng.standard_normal(X.shape)
    energy, res, K = _shell_stencil(x, X, missing, params, False)
    h = 1e-6
    res_fd = np.zeros(18)
    K_fd = np.zeros((18, 18))
    for p in range(18):
        dx = np.zeros(18)
        dx[p] = h
        e_plus, r_plus, _ = _shell_stencil(x + dx.reshape(6, 3), X, missing, params, False)
        e_minus, r_minus, _ = _shell_stencil(x - dx.reshape(6, 3), X, missing, params, False)
        res_fd[p] = (e_plus - e_minus) / (2.0 * h)
        K_fd[:, p] = (r_plus - r_minus) / (2.0 * h)
    assert_allclose(res, res_fd, atol=1e-8 * np.abs(res).max(), rtol=0.0)
    assert_allclose(K, K.T, atol=1e-12 * np.abs(K).max(), rtol=0.0)
    assert_allclose(K, K_fd, atol=5e-3 * np.abs(K).max(), rtol=0.0)
    for v in range(3):
        if missing[v]:
            assert_allclose(res[3 * (3 + v) : 3 * (4 + v)], 0.0, atol=0.0)
    # Compression: the projected membrane tangent is positive-semidefinite.
    x = X.copy()
    x[:3] = X[:3].mean(axis=0) + 0.9 * (X[:3] - X[:3].mean(axis=0))
    _, _, K_proj = _shell_stencil(x, X, missing, params, True)
    assert np.linalg.eigvalsh(K_proj).min() > -1e-9 * np.abs(K_proj).max()


@pytest.mark.precision("64")
def test_cloth_drop_matches_mochi(tmp_path, show_viewer):
    reference = load_reference("cloth_drop")
    dt = float(reference["dt"])
    verts = mochi_to_genesis(reference["rest_positions"])
    obj_path = _write_obj(tmp_path / "cloth.obj", verts, reference["faces"])
    scene = _mochi_scene(show_viewer, dt, n_newton_iterations=8, newton_abs_tol=1e-10, newton_rel_tol=1e-12)
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid(friction=0.5))
    cloth = scene.add_entity(
        gs.morphs.Mesh(file=obj_path),
        material=mochi_materials.Shell(E=1e4, nu=0.3, rho=200.0, thickness=1e-3, friction=0.5, collider_type="none"),
    )
    scene.build()
    assert cloth.is_shell
    assert cloth.n_vertices == 25
    assert cloth.n_elements == 32
    assert_allclose(cloth.get_vertices_position(), verts, tol=1e-12)
    assert_allclose(cloth.mass, 200.0 * 1e-3 * 0.16, tol=1e-12)

    positions = []
    for _ in range(len(reference["positions"])):
        scene.step()
        positions.append(tensor_to_array(cloth.get_vertices_position()))
    assert_allclose(positions, mochi_to_genesis(reference["positions"]), atol=1e-5, rtol=0.0)


@pytest.mark.precision("64")
def test_shell_free_fall(tmp_path, show_viewer):
    dt, g = 0.01, 9.8
    verts, faces = _sheet_mesh(3, 0.3)
    obj_path = _write_obj(tmp_path / "sheet.obj", verts, faces)
    scene = _mochi_scene(show_viewer, dt, gravity=(0.0, 0.0, -g))
    cloth = scene.add_entity(
        gs.morphs.Mesh(file=obj_path, pos=(0.0, 0.0, 1.0), euler=(30.0, 0.0, 0.0)),
        material=mochi_materials.Shell(),
    )
    scene.build()
    rest = tensor_to_array(cloth.get_vertices_position())
    n_steps = 30
    for _ in range(n_steps):
        scene.step()
    pos = tensor_to_array(cloth.get_vertices_position())
    assert_allclose(pos[:, 2].mean() - rest[:, 2].mean(), -g * dt * dt * n_steps * (n_steps + 1) / 2, tol=1e-9)
    assert_allclose(tensor_to_array(cloth.get_vertices_velocity())[:, 2], -g * dt * n_steps, tol=1e-9)
    assert_allclose(pos - pos.mean(axis=0), rest - rest.mean(axis=0), tol=1e-10)


@pytest.mark.precision("64")
def test_shell_hanging_sheet(tmp_path, show_viewer):
    E, rho, t, size = 1e5, 1000.0, 2e-3, 0.5
    verts, faces = _sheet_mesh(10, size)
    obj_path = _write_obj(tmp_path / "sheet.obj", verts, faces)
    scene = _mochi_scene(show_viewer, 1.0 / 60.0, n_newton_iterations=8)
    cloth = scene.add_entity(
        gs.morphs.Mesh(file=obj_path, pos=(0.0, 0.0, 1.0), euler=(90.0, 0.0, 0.0)),
        material=mochi_materials.Shell(E=E, nu=0.3, rho=rho, thickness=t, mass_damping=2.0),
    )
    scene.build()
    rest = tensor_to_array(cloth.get_vertices_position())
    top = np.flatnonzero(rest[:, 2] > rest[:, 2].max() - 1e-6)
    cloth.set_vertices_fixed(top)
    for _ in range(200):
        scene.step()
    pos = tensor_to_array(cloth.get_vertices_position())
    assert_allclose(pos[top], rest[top], tol=1e-12)
    assert_allclose(cloth.get_vertices_velocity(), 0.0, atol=1e-6)
    # Elongation of a sheet hanging under its own weight: rho_2d g L^2 / (2 E t) (membrane stiffness E t).
    elongation = rest[:, 2].min() - pos[:, 2].min()
    assert_allclose(elongation, 0.5 * rho * t * 9.8 * size * size / (E * t), rtol=0.1)
    # Released, it falls freely.
    cloth.set_vertices_fixed(top, is_fixed=False)
    for _ in range(10):
        scene.step()
    assert tensor_to_array(cloth.get_vertices_velocity())[:, 2].max() < -0.5


@pytest.mark.precision("64")
def test_rigid_ball_on_cloth(tmp_path, show_viewer):
    radius, collider_radius = 0.05, 0.02
    verts, faces = _sheet_mesh(10, 0.5)
    obj_path = _write_obj(tmp_path / "sheet.obj", verts, faces)
    scene = _mochi_scene(show_viewer, 1.0 / 60.0, n_newton_iterations=8)
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    cloth = scene.add_entity(
        gs.morphs.Mesh(file=obj_path, pos=(0.0, 0.0, 0.5)),
        material=mochi_materials.Shell(E=1e5, nu=0.3, rho=1000.0, thickness=2e-3, collider_radius=collider_radius),
    )
    ball = scene.add_entity(
        gs.morphs.Sphere(radius=radius, pos=(0.0, 0.0, 0.7)), material=mochi_materials.Rigid(rho=500.0)
    )
    scene.build()
    # A single cloth without self-contact leaves the point-cloud collider with nothing to collide with: the spheres
    # only act against other point-cloud entities (mochi's rule), never against rigid bodies.
    assert not scene.mochi_solver._has_pc_colliders
    for _ in range(240):
        scene.step()
    # The ball rests on the cloth lying on the ground: its bottom sits within the contact band of the shell samples
    # colliding against its sphere collider.
    cloth_top = tensor_to_array(cloth.get_vertices_position())[:, 2].max()
    ball_z = float(tensor_to_array(ball.get_pos())[2])
    assert cloth_top + radius - 5e-3 < ball_z < cloth_top + radius + 2e-3
    # A residual slow roll on the (not perfectly symmetric) cloth remains.
    ball_vel = tensor_to_array(ball.get_dofs_velocity())
    assert_allclose(ball_vel[:3], 0.0, atol=1e-4)
    assert_allclose(ball_vel[3:], 0.0, atol=1e-2)
    ball_mass = float(tensor_to_array(ball.get_mass()))
    assert_allclose(tensor_to_array(ball.get_links_net_contact_force())[0], (0.0, 0.0, ball_mass * 9.8), atol=1e-3)
    assert_allclose(
        tensor_to_array(cloth.get_vertices_contact_force()).sum(axis=0), (0.0, 0.0, cloth.mass * 9.8), atol=1e-3
    )


@pytest.mark.precision("64")
def test_cloth_drapes_over_box(tmp_path, show_viewer):
    # A sheet draped over a fixed box settles on its faces and edges: the box's samples must not act on the cloth's
    # collider spheres (point-cloud colliders never collide with rigid bodies) or the two contact models fight,
    # the drape oscillates on the box and is ejected once the residual blows up.
    box_pos, box_half = np.array([0.0, 0.0, 0.15]), np.array([0.15, 0.15, 0.15])
    verts, faces = _sheet_mesh(12, 0.8)
    obj_path = _write_obj(tmp_path / "sheet.obj", verts, faces)
    scene = _mochi_scene(show_viewer, 1.0 / 60.0, n_newton_iterations=8)
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    scene.add_entity(
        gs.morphs.Box(size=(0.3, 0.3, 0.3), pos=tuple(box_pos), fixed=True), material=mochi_materials.Rigid()
    )
    cloth = scene.add_entity(
        gs.morphs.Mesh(file=obj_path, pos=(0.0, 0.0, 0.6)),
        material=mochi_materials.Shell(
            E=2e4, nu=0.3, rho=200.0, thickness=2e-3, friction=0.6, collider_radius=0.02, penalty_coefficient=1e7
        ),
    )
    scene.build()
    for _ in range(300):
        scene.step()
    pos = tensor_to_array(cloth.get_vertices_position())
    # The drape rests: no oscillation of the cloth on the box.
    assert np.abs(tensor_to_array(cloth.get_vertices_velocity())).max() < 0.05
    # The lowest cloth vertex hangs down the sides without tunnelling under the box, and the center lies on the top
    # face: no vertex sits deeper than the contact ramp of the penalty.
    q = np.abs(pos - box_pos) - box_half
    sdf = np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)
    assert sdf.min() > -2.5e-3
    # The center of the sheet ends on the top face: within the contact ramp below it, small wrinkles above it.
    center = np.linalg.norm(pos[:, :2] - box_pos[:2], axis=-1) < 0.1
    box_top = box_pos[2] + box_half[2]
    assert np.all(pos[center, 2] > box_top - 2.5e-3)
    assert np.all(pos[center, 2] < box_top + 1e-2)


@pytest.mark.precision("64")
def test_shell_collapse_barrier_and_strain_stiffening_finite_difference():
    """Shell membrane strain stiffening (pure tension, mixed eigenvalues, pure compression) and membrane collapse
    barrier (tension, compression, regularized extreme collapse) match central finite differences and stay PSD.
    """
    X = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.03, 0.09, 0.0],
            [0.13, 0.09, 0.0],
            [-0.07, 0.09, 0.0],
            [0.07, -0.09, 0.0],
        ],
        dtype=float,
    )
    missing = (0, 0, 0)
    zero_svk = (0.0, 0.0, 0.0, 0.0)
    h = 1e-6

    def fd_check(x, k_collapse, k_stiffen, check_hessian):
        e, res, K = _shell_stencil(x, X, missing, zero_svk, False, k_collapse=k_collapse, k_stiffen=k_stiffen)
        res_fd = np.zeros(9)
        K_fd = np.zeros((9, 9))
        for p in range(9):
            dx = np.zeros((6, 3))
            dx[p // 3, p % 3] = h
            ep, rp, _ = _shell_stencil(x + dx, X, missing, zero_svk, False, k_collapse=k_collapse, k_stiffen=k_stiffen)
            em, rm, _ = _shell_stencil(x - dx, X, missing, zero_svk, False, k_collapse=k_collapse, k_stiffen=k_stiffen)
            res_fd[p] = (ep - em) / (2.0 * h)
            K_fd[:, p] = (rp[:9] - rm[:9]) / (2.0 * h)
        assert_allclose(res[:9], res_fd, atol=1e-7 * max(np.abs(res[:9]).max(), 1.0), rtol=0.0)
        assert_allclose(K[:9, :9], K[:9, :9].T, atol=1e-12 * max(np.abs(K[:9, :9]).max(), 1.0), rtol=0.0)
        assert np.linalg.eigvalsh(K[:9, :9]).min() > -1e-9 * max(np.abs(K[:9, :9]).max(), 1.0)
        if check_hessian:
            assert_allclose(K[:9, :9], K_fd, atol=1e-5 * max(np.abs(K[:9, :9]).max(), 1.0), rtol=0.0)
        return e, res, K

    # 1. Strain stiffening: inactive under pure compression, exact gradient and exact Hessian under tension and mixed.
    x_comp = X.copy()
    x_comp[:3] *= 0.8
    e, res, K = _shell_stencil(x_comp, X, missing, zero_svk, False, k_stiffen=100.0)
    assert_allclose(e, 0.0, atol=1e-18)
    assert_allclose(res, 0.0, atol=1e-18)
    assert_allclose(K, 0.0, atol=1e-18)

    x_tens = X.copy()
    x_tens[:3, 0] *= 1.25
    x_tens[:3, 1] *= 1.15
    e_t, _, _ = fd_check(x_tens, k_collapse=0.0, k_stiffen=100.0, check_hessian=True)
    assert e_t > 0.0

    # Mixed principal strains (tension along x, compression along y -> det(eps_m) < 0, exercising the mixed branch).
    x_mixed = X.copy()
    x_mixed[:3, 0] *= 1.25
    x_mixed[:3, 1] *= 0.75
    e_m, _, _ = fd_check(x_mixed, k_collapse=0.0, k_stiffen=100.0, check_hessian=True)
    assert e_m > 0.0

    # 2. Membrane collapse barrier: inactive under tension, exact gradient & PSD Gauss-Newton tangent under compression.
    e_bt, res_bt, K_bt = _shell_stencil(x_tens, X, missing, zero_svk, False, k_collapse=50.0)
    assert_allclose(e_bt, 0.0, atol=1e-18)
    assert_allclose(res_bt, 0.0, atol=1e-18)
    assert_allclose(K_bt, 0.0, atol=1e-18)

    x_bcomp = X.copy()
    x_bcomp[:3, 0] *= 0.85
    x_bcomp[:3, 1] *= 0.70
    e_bc, _, _ = fd_check(x_bcomp, k_collapse=50.0, k_stiffen=0.0, check_hessian=False)
    assert e_bc > 0.0

    # Extreme collapse below u0 = 2^-128 in fp64: finite energy, residual, and PSD tangent.
    x_col = X.copy()
    x_col[2, 1] = 1e-22
    e_col, res_col, K_col = _shell_stencil(x_col, X, missing, zero_svk, False, k_collapse=50.0)
    assert np.isfinite(e_col) and np.all(np.isfinite(res_col)) and np.all(np.isfinite(K_col))
    assert e_col > e_bc
    assert np.linalg.eigvalsh(0.5 * (K_col[:9, :9] + K_col[:9, :9].T)).min() > -1e-7 * np.abs(K_col[:9, :9]).max()


@pytest.mark.precision("32")
def test_shell_collapse_barrier_fp32_regularization():
    """In single precision, the collapse barrier regularizes below u0 = 2^-16 without NaN/Inf."""
    X = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.03, 0.09, 0.0],
            [0.13, 0.09, 0.0],
            [-0.07, 0.09, 0.0],
            [0.07, -0.09, 0.0],
        ],
        dtype=np.float32,
    )
    x_col = X.copy()
    x_col[2, 1] = 1e-4  # det_C / tr_C << 2^-16
    e_col, res_col, K_col = _shell_stencil(x_col, X, (0, 0, 0), (0.0, 0.0, 0.0, 0.0), False, k_collapse=50.0)
    assert np.isfinite(e_col) and e_col > 0.0
    assert np.all(np.isfinite(res_col)) and np.all(np.isfinite(K_col))
    assert np.linalg.eigvalsh(0.5 * (K_col[:9, :9] + K_col[:9, :9].T)).min() > -1e-5 * np.abs(K_col[:9, :9]).max()


@pytest.mark.precision("64")
def test_shell_collapse_barrier_and_stiffening_simulation(tmp_path, show_viewer):
    """Compressing a shell sheet with the collapse barrier and tension stiffening stays finite and well-behaved."""
    size = 0.2
    verts, faces = _sheet_mesh(4, size)
    obj_path = _write_obj(tmp_path / "sheet_barrier.obj", verts, faces)
    scene = _mochi_scene(show_viewer, 1.0 / 60.0, gravity=(0.0, 0.0, 0.0), n_newton_iterations=8)
    cloth = scene.add_entity(
        gs.morphs.Mesh(file=obj_path, pos=(0.0, 0.0, 0.5)),
        material=mochi_materials.Shell(
            E=1e4,
            nu=0.3,
            rho=200.0,
            thickness=1e-3,
            membrane_collapse_barrier_scale=1e-3,
            membrane_strain_stiffening_scale=0.1,
        ),
    )
    scene.build()
    rest = tensor_to_array(cloth.get_vertices_position())
    left = np.flatnonzero(rest[:, 0] < -0.5 * size + 1e-6)
    right = np.flatnonzero(rest[:, 0] > 0.5 * size - 1e-6)
    cloth.set_vertices_fixed(left)
    for i_step in range(30):
        s = (i_step + 1) / 30.0
        target = rest[right].copy()
        target[:, 0] = rest[right, 0] - 0.85 * size * s
        cloth.set_vertices_target(right, target)
        scene.step()
    assert np.all(np.isfinite(tensor_to_array(cloth.get_vertices_position())))
    assert np.all(np.isfinite(tensor_to_array(cloth.get_vertices_velocity())))
