"""The MochiSolver end to end on rigid bodies against mochi, its state reset, the step kernels agreeing, single
precision against mochi's floor, and its multi-threaded CPU pipeline.
"""

import os
import subprocess
import sys

import genesis as gs
import numpy as np
import pytest
from genesis.utils.misc import qd_to_torch, tensor_to_array

from eden.engine.solvers.mochi import MochiOptions, create_mochi_scene
from eden.engine.solvers.mochi import materials as mochi_materials
from eden.engine.solvers.mochi.data import SOLVE_STATUS
from eden.engine.solvers.mochi.newton import kernel_convergence_check, kernel_linesearch_decide, kernel_residual_norms
from eden.utils.assets import get_asset_path
from tests.engine.solvers.mochi.conftest import load_reference, mochi_to_genesis
from tests.support.asserts import assert_allclose, assert_array_equal


def _mochi_scene(show_viewer, dt, gravity=(0.0, 0.0, -10.0), **mochi_kwargs):
    return create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=dt, gravity=gravity),
        mochi_options=MochiOptions(**mochi_kwargs),
        show_viewer=show_viewer,
    )


@pytest.mark.precision("64")
def test_free_fall_impact_and_rest_match_mochi(show_viewer):
    reference = load_reference("box_drop_plane")
    ref_pos = mochi_to_genesis(reference["pos"])
    ref_vel = mochi_to_genesis(reference["vel"])
    ref_force = mochi_to_genesis(reference["contact_force"])
    dt = float(reference["dt"])
    gravity = float(reference["gravity"])

    scene = _mochi_scene(show_viewer, dt, gravity=(0.0, 0.0, -gravity))
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    box = scene.add_entity(gs.morphs.Box(size=(1.0, 1.0, 1.0), pos=(0.0, 0.0, 1.0)), material=mochi_materials.Rigid())
    scene.build()

    pos, vel, force = [], [], []
    for _ in range(len(ref_pos)):
        scene.step()
        pos.append(tensor_to_array(box.get_pos()))
        vel.append(tensor_to_array(box.get_vel()))
        force.append(tensor_to_array(box.get_links_net_contact_force())[0])
    pos, vel, force = np.array(pos), np.array(vel), np.array(force)

    # Backward Euler free fall: the velocity is integrated first, so z_1 = z_0 - g dt^2.
    assert_allclose(pos[0], [0.0, 0.0, 1.0 - gravity * dt**2], tol=1e-9)
    # Resting contact: the box floats a fraction of the smoothing ramp inside the penalty threshold, its weight is
    # carried by the contact force, and it is at rest.
    mass = box.get_mass()
    assert -3e-3 < pos[-1, 2] - 0.5 < 1e-3
    assert_allclose(force[-1], [0.0, 0.0, mass * gravity], rtol=1e-2, atol=1e-6)
    assert_allclose(vel[-1], 0.0, atol=1e-6)
    contacts = box.get_contacts()
    assert len(contacts["distance"]) == 6
    assert_allclose(contacts["normal"], np.tile([[0.0, 0.0, 1.0]], (6, 1)), tol=1e-9)
    assert bool((contacts["distance"] < 0.0).all())
    assert_allclose(contacts["force_a"].sum(dim=0), force[-1], tol=1e-9)
    # Parity with the original engine through impact and rest.
    assert_allclose(pos, ref_pos, atol=1e-8, rtol=0.0)
    assert_allclose(vel, ref_vel, atol=1e-6, rtol=0.0)
    assert_allclose(force, ref_force, atol=1e-3, rtol=1e-6)


@pytest.mark.precision("64")
def test_stacking_matches_mochi(show_viewer):
    reference = load_reference("two_boxes_stack")
    dt = float(reference["dt"])
    scene = _mochi_scene(show_viewer, dt)
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    bottom = scene.add_entity(
        gs.morphs.Box(size=(1.0, 1.0, 1.0), pos=(0.0, 0.0, 0.5)), material=mochi_materials.Rigid()
    )
    top = scene.add_entity(gs.morphs.Box(size=(0.5, 0.5, 0.5), pos=(0.0, 0.0, 1.3)), material=mochi_materials.Rigid())
    scene.build()

    pos_bottom, pos_top = [], []
    for _ in range(len(reference["pos_top"])):
        scene.step()
        pos_bottom.append(tensor_to_array(bottom.get_pos()))
        pos_top.append(tensor_to_array(top.get_pos()))
    assert_allclose(pos_bottom, mochi_to_genesis(reference["pos_bottom"]), atol=1e-8, rtol=0.0)
    assert_allclose(pos_top, mochi_to_genesis(reference["pos_top"]), atol=1e-8, rtol=0.0)

    # The interface between the boxes sits within the penalty threshold of the nominal height and each body carries
    # the weight above it.
    assert abs(pos_top[-1][2] - 0.25 - (pos_bottom[-1][2] + 0.5)) < 3e-3
    assert_allclose(top.get_links_net_contact_force()[0], [0.0, 0.0, top.get_mass() * 10.0], rtol=1e-2, atol=1e-6)
    assert_allclose(bottom.get_links_net_contact_force()[0], [0.0, 0.0, bottom.get_mass() * 10.0], rtol=1e-2, atol=1e-6)
    contacts = top.get_contacts(with_entity=bottom)
    assert len(contacts["distance"]) >= 4
    assert_allclose(contacts["force_a"].sum(dim=0), [0.0, 0.0, top.get_mass() * 10.0], rtol=1e-2, atol=1e-6)
    assert_allclose(top.get_vel(), 0.0, atol=1e-6)


@pytest.mark.precision("64")
@pytest.mark.parametrize("friction_model", ["c1", "cinf"])
def test_coulomb_friction_slide_and_stick(friction_model, show_viewer):
    reference = load_reference("box_slide_friction")
    dt = float(reference["dt"])
    mu = 0.5
    scene = _mochi_scene(show_viewer, dt, n_newton_iterations=12, friction_model=friction_model)
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid(friction=mu))
    box = scene.add_entity(
        gs.morphs.Box(size=(0.4, 0.4, 0.05), pos=(0.0, 0.0, 0.025)), material=mochi_materials.Rigid(friction=mu)
    )
    scene.build()
    for _ in range(20):
        scene.step()
    box.set_dofs_velocity([2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    pos, vel = [], []
    for _ in range(len(reference["vel"])):
        scene.step()
        pos.append(tensor_to_array(box.get_pos()))
        vel.append(tensor_to_array(box.get_vel()))
    pos, vel = np.array(pos), np.array(vel)

    # Sliding decelerates at mu g and the box stops after v0^2 / (2 mu g) = 0.4 m, then sticks.
    times = dt * np.arange(1, 30)
    assert_allclose(vel[:29, 0], 2.0 - mu * 10.0 * times, rtol=2e-3, atol=2e-3)
    assert_allclose(vel[-1], 0.0, atol=1e-6)
    assert abs(pos[-1, 0] - 0.4) < 0.02
    assert_allclose(box.get_ang(), 0.0, atol=1e-6)
    if friction_model == "c1":
        assert_allclose(pos, mochi_to_genesis(reference["pos"]), atol=1e-8, rtol=0.0)
        assert_allclose(vel, mochi_to_genesis(reference["vel"]), atol=1e-7, rtol=0.0)


@pytest.mark.precision("64")
def test_batched_envs_are_independent(show_viewer):
    n_envs = 4
    scene = _mochi_scene(show_viewer, 0.02)
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    box = scene.add_entity(gs.morphs.Box(size=(0.4, 0.4, 0.4), pos=(0.0, 0.0, 0.6)), material=mochi_materials.Rigid())
    scene.build(n_envs=n_envs)
    state = scene.get_state()
    # Different drop heights per environment; the other environments must not see the change.
    heights = 0.6 + 0.1 * np.arange(n_envs)
    box.set_pos(np.stack([np.zeros(n_envs), np.zeros(n_envs), heights], axis=-1))
    for _ in range(50):
        scene.step()
    pos = tensor_to_array(box.get_pos())
    assert pos.shape == (n_envs, 3)
    # Every environment ends at rest on the plane, at the same height whatever the drop height.
    assert_allclose(pos[:, 2], pos[0, 2], tol=1e-6)
    assert -3e-3 < pos[0, 2] - 0.2 < 1e-3
    assert_allclose(box.get_vel(), 0.0, atol=1e-6)

    # A pose set in one environment only affects that environment.
    box.set_pos(np.array([[0.0, 0.0, 1.0]]), envs_idx=[1])
    scene.step()
    pos = tensor_to_array(box.get_pos())
    assert pos[1, 2] > 0.9
    assert_allclose(pos[[0, 2, 3], 2], pos[0, 2], tol=1e-6)

    contacts = box.get_contacts(is_padded=True)
    assert contacts["valid_mask"].shape[0] == n_envs
    n_contacts = contacts["valid_mask"].sum(dim=1)
    assert n_contacts[1] == 0 and bool((n_contacts[[0, 2, 3]] == 6).all())

    # A NaN velocity makes the solve of environments 1 and 2 diverge: the mask names them alone, and the error check
    # raises.
    solver = scene.mochi_solver
    box.set_dofs_velocity(np.nan, envs_idx=[1, 2])
    scene.step()
    assert_array_equal(solver.get_error_envs_mask(), [False, True, True, False])
    with pytest.raises(gs.GenesisException, match="diverged"):
        solver.check_errno()
    # Restoring the state of an environment or setting its configuration clears its error, setting its velocity leaves
    # the error in place. Every environment goes on from there.
    scene.reset(state=state, envs_idx=[1])
    box.set_dofs_velocity(0.0, envs_idx=[2])
    assert_array_equal(solver.get_error_envs_mask(), [False, False, True, False])
    box.set_qpos(box.get_qpos(envs_idx=[0])[0], envs_idx=(1, 2))
    assert_array_equal(solver.get_error_envs_mask(), [False, False, False, False])
    scene.step()
    assert np.isfinite(tensor_to_array(box.get_pos())).all()


@pytest.mark.precision("64")
@pytest.mark.parametrize("integrator", ["backward_euler", "bdf2"])
@pytest.mark.parametrize("use_newton_euler_inertia", [False, True])
def test_free_rotation_angular_momentum(integrator, use_newton_euler_inertia, show_viewer):
    dt = 0.01
    scene = _mochi_scene(
        show_viewer,
        dt,
        gravity=(0.0, 0.0, 0.0),
        integrator=integrator,
        use_newton_euler_inertia=use_newton_euler_inertia,
    )
    box = scene.add_entity(
        gs.morphs.Box(size=(0.2, 0.4, 0.6), pos=(0.0, 0.0, 1.0)), material=mochi_materials.Rigid(has_gravity=False)
    )
    scene.build()
    box.set_dofs_velocity([0.3, 0.0, 0.0, 0.0, 0.0, 4.0])
    for _ in range(100):
        scene.step()
    # Uniform translation is exact; the spin about a principal axis is exact for the Newton-Euler inertia while the
    # variational merit dissipates a fraction (omega dt)^2 of the spin per backward Euler step, much less with BDF2.
    assert_allclose(box.get_pos(), [0.3, 0.0, 1.0], tol=1e-9)
    ang = tensor_to_array(box.get_ang())
    assert_allclose(ang[:2], 0.0, atol=1e-9)
    if use_newton_euler_inertia:
        assert_allclose(ang[2], 4.0, rtol=1e-4, atol=0.0)
    elif integrator == "bdf2":
        assert 3.5 < ang[2] < 4.0 + 1e-9
    else:
        assert 3.3 < ang[2] < 3.6


@pytest.mark.precision("64")
def test_grid_collider_and_pcg_rest(show_viewer):
    scene = _mochi_scene(show_viewer, 0.01, linear_solver="pcg", n_newton_iterations=6)
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    scene.add_entity(
        gs.morphs.Box(size=(2.0, 2.0, 0.2), pos=(0.0, 0.0, 0.1), fixed=True),
        material=mochi_materials.Rigid(collider_type="sdf"),
    )
    cube = scene.add_entity(
        gs.morphs.Box(size=(0.3, 0.3, 0.3), pos=(0.2, 0.1, 0.6), euler=(20.0, 30.0, 0.0)),
        material=mochi_materials.Rigid(),
    )
    sphere = scene.add_entity(gs.morphs.Sphere(radius=0.1, pos=(-0.5, -0.3, 0.5)), material=mochi_materials.Rigid())
    # Soft contact over a band wider than the grid padding of a small collider (10% of its size): the pebble resting on
    # the grid collider floats as high as the one on the analytic box.
    pebbles = []
    for i, collider_type in enumerate(("box", "sdf")):
        scene.add_entity(
            gs.morphs.Box(
                size=(0.02, 0.02, 0.02),
                pos=(3.0, 0.5 * i, 0.01),
                fixed=True,
            ),
            material=mochi_materials.Rigid(
                penalty_threshold=8e-3,
                collider_type=collider_type,
            ),
        )
        pebble = scene.add_entity(
            gs.morphs.Sphere(
                radius=0.01,
                pos=(3.0, 0.5 * i, 0.035),
            ),
            material=mochi_materials.Rigid(
                penalty_coefficient=1e6,
            ),
        )
        pebbles.append(pebble)
    scene.build()
    for _ in range(200):
        scene.step()
    gaps = [pebble.get_pos()[2].item() - 0.03 for pebble in pebbles]
    assert gaps[0] > 2e-3
    assert_allclose(gaps[1], gaps[0], atol=1e-6)
    # Both bodies come to rest on the table top (z = 0.2) within the contact threshold, lying flat.
    assert -3e-3 < cube.get_pos()[2].item() - 0.35 < 1e-3
    assert -3e-3 < sphere.get_pos()[2].item() - 0.3 < 1e-3
    assert_allclose(cube.get_vel(), 0.0, atol=1e-4)
    assert_allclose(sphere.get_vel(), 0.0, atol=1e-4)
    quat = tensor_to_array(cube.get_quat())
    assert_allclose(quat[1:3], 0.0, atol=1e-3)
    info = scene.mochi_solver.get_convergence_info()
    assert int(info["status"][0]) == 1


@pytest.mark.precision("64")
def test_state_reset_restores_trajectory(show_viewer):
    scene = _mochi_scene(show_viewer, 0.02, integrator="bdf2")
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    box = scene.add_entity(
        gs.morphs.Box(size=(0.4, 0.4, 0.4), pos=(0.0, 0.0, 0.6), euler=(10.0, 5.0, 0.0)),
        material=mochi_materials.Rigid(),
    )
    scene.build()
    for _ in range(10):
        scene.step()
    state = scene.get_state()
    trajectory = []
    for _ in range(30):
        scene.step()
        trajectory.append(tensor_to_array(box.get_pos()))
    scene.reset(state)
    for i_step in range(30):
        scene.step()
        assert_allclose(box.get_pos(), trajectory[i_step], tol=1e-9)


def _is_inside_geom(solver, geom, points, env_idx):
    distances, _, _ = solver.get_collider_distances(geom.idx, points, envs_idx=[env_idx])
    return tensor_to_array(distances < 0.0)


@pytest.mark.precision("64")
def test_moving_a_fixed_body_moves_its_collision_geom(show_viewer):
    scene = _mochi_scene(show_viewer, 1.0 / 60.0, n_newton_iterations=8)
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    table = scene.add_entity(
        gs.morphs.Box(size=(0.4, 0.4, 0.2), pos=(0.0, 0.0, 0.1), fixed=True, batch_fixed_verts=True),
        material=mochi_materials.Rigid(),
    )
    ball = scene.add_entity(gs.morphs.Sphere(radius=0.05, pos=(0.0, 0.0, 0.3)), material=mochi_materials.Rigid())
    scene.build(n_envs=2)
    solver = scene.mochi_solver
    for _ in range(20):
        scene.step()
    state = scene.get_state()
    assert_allclose(ball.get_pos()[:, 2], 0.25, atol=2e-3)

    def is_inside_table(points, env_idx):
        return _is_inside_geom(solver, table.geoms[0], points, env_idx)

    def is_ball_touching_table():
        return tensor_to_array(ball.get_contacts(with_entity=table)["valid_mask"].any(dim=-1))

    # The table moved away in environment 0 alone collides at its new place there at once, its box with it, and the
    # ball drops onto the ground. Environment 1 keeps the table and the ball resting on it. The contacts read back
    # before the move are found again against the moved geom.
    assert_array_equal(is_ball_touching_table(), [True, True])
    table.set_pos(np.array([[5.0, 0.0, 0.1]]), envs_idx=[0])
    assert_array_equal(is_inside_table([[5.0, 0.0, 0.1], [0.0, 0.0, 0.1]], 0), [True, False])
    assert_array_equal(is_inside_table([[5.0, 0.0, 0.1], [0.0, 0.0, 0.1]], 1), [False, True])
    aabb_min = qd_to_torch(solver.dyn_state.geoms.aabb_min)[table.geoms[0].idx]
    assert_allclose(aabb_min[:, 0], [4.8, -0.2], tol=1e-9)
    assert_array_equal(is_ball_touching_table(), [False, True])
    for _ in range(30):
        scene.step()
    ball_z = tensor_to_array(ball.get_pos()[:, 2])
    assert_allclose(ball_z[0], 0.05, atol=2e-3)
    assert_allclose(ball_z[1], 0.25, atol=2e-3)

    # A second move, and a rotation, move the geom too: a quarter turn about x stands the 0.2 m tall table 0.4 m tall.
    table.set_pos(np.array([[0.0, 5.0, 0.1]]), envs_idx=[0])
    assert_array_equal(is_inside_table([[0.0, 5.0, 0.1], [5.0, 0.0, 0.1]], 0), [True, False])
    table.set_quat(np.array([[np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]]), envs_idx=[0])
    assert_array_equal(is_inside_table([[0.0, 5.0, 0.28]], 0), [True])

    # Restoring the state taken before the moves in environment 0 puts the geom back there and leaves environment 1,
    # moved since, as it is. Restoring every environment puts it back in both.
    table.set_pos(np.array([[0.0, 5.0, 0.1]]), envs_idx=[1])
    scene.reset(state, envs_idx=[0])
    assert_array_equal(is_inside_table([[0.0, 0.0, 0.1], [0.0, 5.0, 0.1]], 0), [True, False])
    assert_array_equal(is_inside_table([[0.0, 0.0, 0.1], [0.0, 5.0, 0.1]], 1), [False, True])
    aabb_min = qd_to_torch(solver.dyn_state.geoms.aabb_min)[table.geoms[0].idx]
    assert_allclose(aabb_min[:, :2], [[-0.2, -0.2], [-0.2, 4.8]], tol=1e-9)
    scene.reset(state)
    for env_idx in range(2):
        assert_array_equal(is_inside_table([[0.0, 0.0, 0.1], [0.0, 5.0, 0.1]], env_idx), [True, False])


@pytest.mark.precision("64")
@pytest.mark.parametrize("n_envs", [0, 2])
def test_fixed_body_with_shared_vertices_takes_one_pose_in_every_env(n_envs, show_viewer):
    scene = _mochi_scene(show_viewer, 1.0 / 60.0)
    tables = [
        scene.add_entity(
            gs.morphs.Box(size=(0.4, 0.4, 0.2), pos=(x, 0.0, 0.1), fixed=True, batch_fixed_verts=False),
            material=mochi_materials.Rigid(),
            name=name,
        )
        for x, name in ((0.0, "a"), (1.0, "b"))
    ]
    scene.build(n_envs=n_envs)
    solver = scene.mochi_solver
    links_idx = [table.base_link_idx for table in tables]

    def assert_tables_at(xs):
        for table, x in zip(tables, xs):
            assert_allclose(table.get_pos(), np.broadcast_to([x, 0.0, 0.1], (max(n_envs, 1), 3)).squeeze(), tol=1e-12)
            if n_envs > 0:
                for env_idx in range(n_envs):
                    is_inside = _is_inside_geom(solver, table.geoms[0], [[x, 0.0, 0.1], [x + 0.5, 0.0, 0.1]], env_idx)
                    assert_array_equal(is_inside, [True, False])

    # One pose per table, the same in every environment, moves each table and its geom, whether the solver is given
    # the tables' links, all its base links, a slice of them, or a link twice (the last pose wins).
    solver.set_base_links_pos(np.array([[2.0, 0.0, 0.1], [4.0, 0.0, 0.1]]), links_idx)
    assert_tables_at([2.0, 4.0])
    solver.set_base_links_pos(np.array([[3.0, 0.0, 0.1], [5.0, 0.0, 0.1]]))
    assert_tables_at([3.0, 5.0])
    solver.set_base_links_pos(np.array([[6.0, 0.0, 0.1]]), slice(links_idx[1], links_idx[1] + 1))
    assert_tables_at([3.0, 6.0])
    solver.set_base_links_pos(np.array([[7.0, 0.0, 0.1], [8.0, 0.0, 0.1]]), [links_idx[1], links_idx[1]])
    assert_tables_at([3.0, 8.0])

    if n_envs > 0:
        # A pose of its own in some environments is refused before the pose is written (the entity setter zeroes the
        # DOF velocities first, as on the rigid solver). The error names the table at fault and the poses that differ.
        with pytest.raises(gs.GenesisException, match=r"called on 1 of the 2 environments \(envs_idx \[0\]\)"):
            tables[0].set_pos(np.array([[5.0, 0.0, 0.1]]), envs_idx=[0])
        with pytest.raises(gs.GenesisException, match=r"different orientation .* in env 1\) for the fixed entity 'b'"):
            tables[1].set_quat(np.array([[1.0, 0.0, 0.0, 0.0], [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]]))
        assert_tables_at([3.0, 8.0])
        assert_allclose(tables[1].get_quat(), [[1.0, 0.0, 0.0, 0.0]] * n_envs, tol=1e-12)
        # q and -q are one orientation, the same in every environment (the rigid solver refuses this call).
        tables[1].set_quat(np.array([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]]))
        assert_tables_at([3.0, 8.0])


_FIXED_BASE_WITH_CHILD_MJCF = """
<mujoco>
  <worldbody>
    <body name="base" pos="0 0 0.1">
      <geom type="box" size="0.2 0.2 0.1"/>
      <body name="top" pos="0 0 0.15">
        <geom type="box" size="0.05 0.05 0.05"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.mark.precision("64")
def test_moving_a_fixed_body_moves_the_geoms_of_its_fixed_descendants(tmp_path, show_viewer):
    path = tmp_path / "fixed_base_with_child.xml"
    path.write_text(_FIXED_BASE_WITH_CHILD_MJCF)
    scene = _mochi_scene(show_viewer, 1.0 / 60.0)
    stand = scene.add_entity(gs.morphs.MJCF(file=str(path)), material=mochi_materials.Rigid(), name="stand")
    scene.build(n_envs=2)
    solver = scene.mochi_solver
    top = stand.get_link("top")
    assert top.is_fixed and top.geoms and not stand.base_link.geoms

    def assert_top_at(xs):
        for env_idx, x in enumerate(xs):
            is_inside = _is_inside_geom(solver, top.geoms[0], [[x, 0.0, 0.25], [5.0 - x, 0.0, 0.25]], env_idx)
            assert_array_equal(is_inside, [True, False])

    # Its base link, MJCF's world body at the origin, carries no geom, so it takes a pose per environment, as on the
    # rigid solver, and the child's geom follows in that environment alone. The forward kinematics Genesis runs as the
    # link poses are next read would carry the child link to its new pose, but not its geom.
    stand.set_pos(np.array([[5.0, 0.0, 0.0]]), envs_idx=[0])
    assert_top_at([5.0, 0.0])
    scene.step()
    assert_allclose(top.get_pos(), [[5.0, 0.0, 0.25], [0.0, 0.0, 0.25]], tol=1e-9)
    assert_top_at([5.0, 0.0])


@pytest.mark.precision("64")
def test_moving_a_fixed_body_moves_the_geom_of_an_entity_attached_to_it(show_viewer):
    scene = _mochi_scene(show_viewer, 1.0 / 60.0)
    mount = scene.add_entity(
        gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.0), fixed=True, collision=False, batch_fixed_verts=False),
        material=mochi_materials.Rigid(),
        name="mount",
    )
    fixture = scene.add_entity(
        gs.morphs.Box(size=(0.4, 0.4, 0.2), pos=(0.0, 0.0, 0.1), fixed=True, batch_fixed_verts=False),
        material=mochi_materials.Rigid(),
        name="fixture",
    )
    fixture.attach(mount, mount.base_link.name)
    scene.build(n_envs=2)
    solver = scene.mochi_solver
    assert not mount.geoms

    def assert_fixture_at(xs):
        for env_idx, x in enumerate(xs):
            is_inside = _is_inside_geom(solver, fixture.geoms[0], [[x, 0.0, 0.1], [5.0 - x, 0.0, 0.1]], env_idx)
            assert_array_equal(is_inside, [True, False])

    # The mount carries no geom, so it takes a pose per environment, as on the rigid solver, and moving it moves the
    # fixture welded below it in that environment alone.
    mount.set_pos(np.array([[5.0, 0.0, 0.0]]), envs_idx=[0])
    assert_fixture_at([5.0, 0.0])
    mount.set_pos(np.array([5.0, 0.0, 0.0]))
    assert_fixture_at([5.0, 5.0])


def _normal_damping_for_restitution(restitution, impact_speed):
    """Normal viscous damping coefficient producing a given coefficient of restitution at a given approach speed
    (rational fit of the Hunt-Crossley-like response of the penalty contact).
    """
    if restitution >= 1.0:
        return 0.0
    return (
        (1.0 - restitution) * (1.0 + 4.5 * restitution) / (restitution * (1.0 + 8.0 / 3.0 * restitution)) / impact_speed
    )


@pytest.mark.precision("64")
@pytest.mark.parametrize(
    "restitution, speed, linesearch_type",
    [
        (0.3, 1.0, "residual_norm"),
        (0.6, 3.0, "residual_norm"),
        (1.0, 1.0, "residual_norm"),
        (0.6, 3.0, "armijo"),
        (0.6, 3.0, "wolfe_weak"),
        (0.6, 3.0, "wolfe_strong"),
    ],
)
def test_coefficient_of_restitution_from_normal_damping(restitution, speed, linesearch_type, show_viewer):
    scene = _mochi_scene(
        show_viewer,
        1e-4,
        gravity=(0.0, 0.0, 0.0),
        integrator="bdf2",
        linesearch_type=linesearch_type,
        implicit_normal_force_for_dissipation=True,
        n_newton_iterations=8,
    )
    damping = _normal_damping_for_restitution(restitution, 2.0 * speed)
    size_1, size_2 = 0.1, 0.15
    gap = 0.5 * (size_1 + size_2) + 0.003
    material = mochi_materials.Rigid(has_gravity=False, normal_viscous_damping=damping, friction=0.0)
    box_1 = scene.add_entity(gs.morphs.Box(size=(size_1,) * 3, pos=(-0.5 * gap, 0.0, 1.0)), material=material)
    box_2 = scene.add_entity(gs.morphs.Box(size=(size_2,) * 3, pos=(0.5 * gap, 0.0, 1.0)), material=material)
    scene.build()
    box_1.set_dofs_velocity([speed, 0.0, 0.0, 0.0, 0.0, 0.0])
    box_2.set_dofs_velocity([-speed, 0.0, 0.0, 0.0, 0.0, 0.0])
    for _ in range(200):
        scene.step()

    # One-dimensional restitution law for the head-on collision.
    mass_1, mass_2 = box_1.get_mass(), box_2.get_mass()
    v_1 = ((mass_1 - restitution * mass_2) * speed - (1.0 + restitution) * mass_2 * speed) / (mass_1 + mass_2)
    v_2 = (-(mass_2 - restitution * mass_1) * speed + (1.0 + restitution) * mass_1 * speed) / (mass_1 + mass_2)
    vel_1, vel_2 = tensor_to_array(box_1.get_vel()), tensor_to_array(box_2.get_vel())
    assert_allclose(vel_1[0], v_1, atol=0.02 * 2.0 * speed, rtol=0.0)
    assert_allclose(vel_2[0], v_2, atol=0.02 * 2.0 * speed, rtol=0.0)
    assert_allclose(vel_1[1:], 0.0, atol=0.02 * speed)
    assert_allclose(vel_2[1:], 0.0, atol=0.02 * speed)
    assert box_2.get_pos()[0].item() - box_1.get_pos()[0].item() > gap


STEP_KERNELS = ("pipeline", "monolith", "graph")


def _scene(step_kernel, show_viewer, **mochi_kwargs):
    return create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 60.0, gravity=(0.0, 0.0, -9.8)),
        mochi_options=MochiOptions(step_kernel=step_kernel, **mochi_kwargs),
        show_viewer=show_viewer,
    )


def _step_and_record(scene, n_steps):
    """Step, recording the Newton iteration counts and statuses of every environment after every step."""
    n_iter, status = [], []
    for _ in range(n_steps):
        scene.step()
        info = scene.mochi_solver.get_convergence_info()
        n_iter.append(tensor_to_array(info["n_iter"]))
        status.append(tensor_to_array(info["status"]))
    return np.array(n_iter), np.array(status)


def _run_rigid(step_kernel, show_viewer, n_steps):
    scene = _scene(step_kernel, show_viewer, n_newton_iterations=4)
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    lower = scene.add_entity(gs.morphs.Box(size=(0.3, 0.3, 0.1), pos=(0.0, 0.0, 0.3)), material=mochi_materials.Rigid())
    upper = scene.add_entity(
        gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.05, 0.0, 0.6)), material=mochi_materials.Rigid()
    )
    scene.build(n_envs=4)
    # different heights per environment so that the Newton solves of the batch are heterogeneous
    upper.set_pos(np.array([[0.05, 0.0, 0.6 + 0.1 * i_b] for i_b in range(4)]))
    n_iter, status = _step_and_record(scene, n_steps)
    return (
        tensor_to_array(lower.get_pos()),
        tensor_to_array(upper.get_pos()),
        tensor_to_array(upper.get_quat()),
        n_iter,
        status,
    )


def _run_soft(step_kernel, show_viewer, n_steps):
    scene = _scene(step_kernel, show_viewer, n_newton_iterations=4)
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    slab = scene.add_entity(
        gs.morphs.Box(size=(0.4, 0.4, 0.1), pos=(0.0, 0.0, 0.05), maxvolume=0.001, nobisect=False),
        material=mochi_materials.Elastic(E=2e5, nu=0.4, rho=1000.0),
    )
    box = scene.add_entity(gs.morphs.Box(size=(0.12, 0.12, 0.1), pos=(0.0, 0.0, 0.2)), material=mochi_materials.Rigid())
    scene.build(n_envs=3)
    box.set_pos(np.array([[0.0, 0.0, 0.2], [0.05, 0.0, 0.25], [-0.05, 0.03, 0.3]]))
    n_iter, status = _step_and_record(scene, n_steps)
    return tensor_to_array(slab.get_vertices_position()), tensor_to_array(box.get_pos()), n_iter, status


@pytest.mark.precision("64")
def test_step_kernels_agree_rigid(show_viewer):
    results = {kernel: _run_rigid(kernel, show_viewer, 40) for kernel in STEP_KERNELS}
    reference = results["pipeline"]
    assert reference[3].max() >= 1
    for kernel in STEP_KERNELS[1:]:
        for a, b in zip(reference[:3], results[kernel][:3]):
            np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-9)
        np.testing.assert_array_equal(reference[3], results[kernel][3])
        np.testing.assert_array_equal(reference[4], results[kernel][4])


@pytest.mark.precision("64")
def test_step_kernels_agree_soft(show_viewer):
    results = {kernel: _run_soft(kernel, show_viewer, 30) for kernel in STEP_KERNELS}
    reference = results["pipeline"]
    assert reference[2].max() >= 1
    for kernel in STEP_KERNELS[1:]:
        # The batched assembly and the per-environment assembly sum the same terms in different orders; the
        # conjugate gradient then differs at rounding level.
        for a, b in zip(reference[:2], results[kernel][:2]):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(reference[2], results[kernel][2])
        np.testing.assert_array_equal(reference[3], results[kernel][3])


MOCHI_PROBE = {
    "soft_duck": (-0.002267668808590001, 2.6e-9),
    "cloth_tshirt": (0.2098612281289445, 3.64e-3),
}


def _build_fp32_parity_scene(scene_name, show_viewer):
    """Build the mochi tetrahedral duck or self-colliding t-shirt drop scene for fp32 parity regression checks."""
    if scene_name == "soft_duck":
        scene = _mochi_scene(show_viewer, dt=1.0 / 60.0, gravity=(0.0, 0.0, -9.8), n_newton_iterations=20)
        scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
        body = scene.add_entity(
            gs.morphs.Mesh(file=get_asset_path("objects/mochi/duck_1899.node"), pos=(-0.5, 1.0, 1.0)),
            material=mochi_materials.Elastic(E=1e5, nu=0.45, rho=1000.0),
        )
        scene.build(n_envs=1)
        return scene, lambda: float(tensor_to_array(body.get_vertices_position()).reshape(-1, 3)[:, 2].min())

    if scene_name == "cloth_tshirt":
        scene = _mochi_scene(
            show_viewer,
            dt=1.0 / 60.0,
            gravity=(0.0, 0.0, -9.8),
            n_newton_iterations=2,
            implicit_normal_force_for_dissipation=True,
        )
        scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
        body = scene.add_entity(
            gs.morphs.Mesh(file=get_asset_path("objects/mochi/tshirt_3593.obj"), pos=(-0.5, 0.0, 0.1)),
            material=mochi_materials.Shell(
                E=1e5, nu=0.25, rho=1000.0, thickness=2e-3, collider_radius=1.5e-2, self_contact=True
            ),
        )
        scene.build(n_envs=1)
        return scene, lambda: float(tensor_to_array(body.get_vertices_position()).reshape(-1, 3)[:, 2].max())

    raise ValueError(f"Unknown fp32 parity scene {scene_name!r}")


@pytest.mark.precision("32")
@pytest.mark.parametrize("scene_name", sorted(MOCHI_PROBE))
def test_fp32_probe_within_mochi_floor(scene_name, show_viewer):
    scene, probe = _build_fp32_parity_scene(scene_name, show_viewer)
    for _ in range(5 + 3 * 30):
        scene.step()
    reference, floor = MOCHI_PROBE[scene_name]
    assert abs(float(probe()) - reference) <= 4.0 * floor + 1e-3


# A multi-threaded quadrants CPU runtime is configured at gs.init (through QD_NUM_THREADS), so each thread count runs in
# its own process: the script below steps a cloth draped over a box with the pipeline step kernel (whose item loops
# parallelize at more than one thread) and dumps the trajectory. Parallel loops accumulate atomics in a nondeterministic
# order, so the trajectories agree to a tolerance, not bit-exactly.
_THREADED_CLOTH_SCRIPT = """
import sys

import numpy as np
import trimesh

import genesis as gs
from eden.engine.solvers.mochi import MochiOptions, create_mochi_scene
from eden.engine.solvers.mochi import materials as mochi_materials

out_path, cpu_threads = sys.argv[1], int(sys.argv[2])
gs.init(backend=gs.cpu, precision="64", logging_level="warning")

n_cells, size = 12, 0.8
axis = np.linspace(-0.5 * size, 0.5 * size, n_cells + 1)
X, Y = np.meshgrid(axis, axis, indexing="ij")
verts = np.stack([X.reshape(-1), Y.reshape(-1), np.zeros(X.size)], axis=-1)
faces = []
for i in range(n_cells):
    for j in range(n_cells):
        a = i * (n_cells + 1) + j
        faces.append([a, a + 1, a + n_cells + 2])
        faces.append([a, a + n_cells + 2, a + n_cells + 1])
obj_path = out_path + ".obj"
trimesh.Trimesh(verts, np.array(faces), process=False).export(obj_path)

scene = create_mochi_scene(
    sim_options=gs.options.SimOptions(dt=1.0 / 60.0, gravity=(0.0, 0.0, -9.8)),
    mochi_options=MochiOptions(n_newton_iterations=8, step_kernel="pipeline"),
    show_viewer=False,
)
scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
scene.add_entity(gs.morphs.Box(size=(0.3, 0.3, 0.3), pos=(0.0, 0.0, 0.15), fixed=True), material=mochi_materials.Rigid())
# Offset slightly off-center so no diagonal vertex lands on the box's 45-degree interior medial plane (|x| == |y|),
# where a 1e-16 atomic accumulation difference between thread counts would flip the box SDF normal by 90 degrees.
cloth = scene.add_entity(
    gs.morphs.Mesh(file=obj_path, pos=(0.02, 0.01, 0.6)),
    material=mochi_materials.Shell(
        E=2e4, nu=0.3, rho=200.0, thickness=2e-3, friction=0.6, collider_radius=0.02, penalty_coefficient=1e7
    ),
)
scene.build()
expected = gs.PARA_LEVEL.PARTIAL if cpu_threads > 1 else gs.PARA_LEVEL.NEVER
assert scene.mochi_solver._resolve_para_level() == expected
assert scene.mochi_solver.rigid_config.para_level == expected
positions = []
for _ in range(40):
    scene.step()
    positions.append(cloth.get_vertices_position().cpu().numpy())
np.save(out_path, np.array(positions))
"""


@pytest.mark.precision("64")
def test_threaded_pipeline_matches_single_thread(tmp_path):
    script_path = tmp_path / "run_threads.py"
    script_path.write_text(_THREADED_CLOTH_SCRIPT)
    trajectories = {}
    for cpu_threads in (1, 8):
        out_path = tmp_path / f"traj_{cpu_threads}.npy"
        env = {**os.environ, "QD_NUM_THREADS": str(cpu_threads)}
        subprocess.run([sys.executable, script_path, out_path, str(cpu_threads)], check=True, env=env, timeout=1200)
        trajectories[cpu_threads] = np.load(out_path)
    np.testing.assert_allclose(trajectories[8], trajectories[1], rtol=1e-6, atol=1e-6)


def test_phase2_options_validation():
    opts = MochiOptions(
        linesearch_type="wolfe_strong",
        n_linesearch_iterations=8,
        linesearch_wolfe1=1e-4,
        linesearch_wolfe2=0.9,
        newton_rel_tol=0.0,
        pcg_stopping_norm="residual_per_actor_weighted",
    )
    assert opts.linesearch_type == "wolfe_strong"
    assert opts.newton_rel_tol == 0.0
    assert opts.pcg_stopping_norm == "residual_per_actor_weighted"

    with pytest.raises(gs.GenesisException, match="linesearch_wolfe2"):
        MochiOptions(linesearch_wolfe1=0.5, linesearch_wolfe2=0.5)
    with pytest.raises(gs.GenesisException, match="linesearch_wolfe2"):
        MochiOptions(linesearch_wolfe1=1e-4, linesearch_wolfe2=1.0)
    with pytest.raises(gs.GenesisException, match="linesearch_wolfe1"):
        MochiOptions(linesearch_wolfe1=1.0, linesearch_wolfe2=0.9)


@pytest.mark.precision("32")
def test_armijo_rejects_rounded_tie_with_uphill_slope(show_viewer):
    scene = _mochi_scene(show_viewer, 0.01, linesearch_type="armijo")
    scene.add_entity(gs.morphs.Box(size=(1.0, 1.0, 1.0)), material=mochi_materials.Rigid(penalty_coefficient=1e6))
    scene.build()
    solver = scene.mochi_solver
    state = solver.mochi_state
    # A quadratic with slopes -0.01 and +0.03 increases by 0.01. At 1e6 both that increase
    # and the required 1e-6 decrease round away in float32.
    state.is_active.fill(True)
    state.ls_is_done.fill(False)
    state.ls_accept_next.fill(False)
    state.ls_alpha.fill(1.0)
    state.obj_ref.fill(1e6)
    state.obj.fill(1e6 + 0.01)
    state.ls_slope.fill(-0.01)
    state.ls_dx_norm_sq.fill(1.0)
    state.dx.fill(0.0)
    state.res.fill(0.0)
    state.dx[0, 0] = -1.0
    state.res[0, 0] = 0.03
    state.res_norm0.fill(0.01)
    state.res_norm_sq.fill(0.03**2)
    state.non_pot_res.fill(0.0)
    state.non_pot_obj.fill(0.0)
    state.ls_non_pot_obj_ref.fill(0.0)
    state.ls_non_pot_slope_ref.fill(0.0)
    kernel_linesearch_decide(
        solver.rigid_info,
        solver.mochi_info,
        state,
        solver.soft_state,
        solver.rigid_config,
        solver.mochi_config,
        False,
        False,
    )
    assert state.ls_alpha.to_numpy()[0] == 0.5


@pytest.mark.precision("64")
@pytest.mark.parametrize("linesearch_type", ["armijo", "wolfe_weak", "wolfe_strong"])
def test_final_trial_respects_relative_explosion_limit(linesearch_type, show_viewer):
    scene = _mochi_scene(show_viewer, 0.01, linesearch_type=linesearch_type, explosion_rel_tol=2.0)
    scene.add_entity(gs.morphs.Box(size=(1.0, 1.0, 1.0)), material=mochi_materials.Rigid())
    scene.build()
    solver = scene.mochi_solver
    state = solver.mochi_state
    # The residual moves to a low-weight direction. Its weighted norm passes the absolute
    # convergence test (0.0003 < 0.001), but its unweighted norm triples.
    state.is_active.fill(True)
    state.ls_is_done.fill(False)
    state.ls_accept_next.fill(False)
    state.ls_alpha.fill(1.0)
    state.ls_alpha_min.fill(0.0)
    state.obj_ref.fill(20.0)
    state.obj.fill(19.5)
    state.ls_slope.fill(-1.0)
    state.ls_dx_norm_sq.fill(1.0)
    state.dx.fill(0.0)
    state.dx[0, 0] = -1.0
    state.res_norm0.fill(1.0)
    state.conv_w.fill(1.0)
    state.conv_w[1, 0] = 1e-8
    state.res.fill(0.0)
    state.res[1, 0] = 3.0
    state.non_pot_res.fill(0.0)
    state.non_pot_obj.fill(0.0)
    state.ls_non_pot_obj_ref.fill(0.0)
    state.ls_non_pot_slope_ref.fill(0.0)
    solver.island_state.nodes_res_norm0_w.fill(1.0)
    kernel_residual_norms(state, solver.island_state, solver.rigid_config, solver.mochi_config, True)
    kernel_linesearch_decide(
        solver.rigid_info,
        solver.mochi_info,
        state,
        solver.soft_state,
        solver.rigid_config,
        solver.mochi_config,
        False,
        True,
    )
    assert state.ls_is_done.to_numpy()[0]
    kernel_convergence_check(solver.mochi_info, state, solver.island_state, solver.rigid_config, True, solver._errno)
    assert int(state.status.to_numpy()[0]) == SOLVE_STATUS.DIVERGED
    assert solver.get_error_envs_mask()[0]


@pytest.mark.precision("64")
@pytest.mark.parametrize(("abs_tol", "stop_after_one"), [(20.0, True), (0.2, False)])
def test_weighted_pcg_absolute_tolerance(show_viewer, abs_tol, stop_after_one):
    # Off-center contact couples translation and rotation. After one PCG step the normalized
    # residual is about 0.08, but the actor's weighted residual before normalization is about 10.8.
    scene = _mochi_scene(
        show_viewer,
        0.01,
        gravity=(0.0, 0.0, 0.0),
        linear_solver="pcg",
        pcg_stopping_norm="residual_per_actor_weighted",
        linear_tolerance_strategy="constant",
        pcg_abs_tol=abs_tol,
        n_newton_iterations=1,
    )
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid(penalty_coefficient=1e8, friction=0.0))
    scene.add_entity(
        gs.morphs.Box(size=(0.2, 0.4, 0.6), pos=(0.0, 0.0, 0.3), euler=(45.0, 0.0, 0.0)),
        material=mochi_materials.Rigid(rho=1000.0, penalty_coefficient=1e8, friction=0.0),
    )
    scene.build()
    scene.step()
    solver = scene.mochi_solver
    iterations = int(solver.get_convergence_info()["n_pcg_iter"][0])
    # The plane has no DOFs, so all residual entries belong to the box.
    residual = solver.mochi_state.pcg_r.to_numpy()[:, 0]
    weights = solver.mochi_state.conv_w.to_numpy()[:, 0]
    assert np.sqrt(weights @ (residual**2)) <= abs_tol
    if stop_after_one:
        assert iterations == 1
    else:
        assert iterations > 1


@pytest.mark.precision("64")
@pytest.mark.parametrize("linesearch_type", ["armijo", "wolfe_weak", "wolfe_strong"])
def test_merit_line_searches_with_dissipation_and_newton_euler(linesearch_type, show_viewer):
    """Armijo, WolfeWeak, and WolfeStrong with work-corrected non-potential merit converge cleanly on sliding
    friction and Newton-Euler rotation under an applied torque.
    """
    # 1. Sliding Coulomb friction + stopping distance.
    dt = 0.01
    mu = 0.5
    scene = _mochi_scene(
        show_viewer,
        dt,
        n_newton_iterations=12,
        linesearch_type=linesearch_type,
        n_linesearch_iterations=8,
        newton_rel_tol=0.0,
        friction_model="cinf",
    )
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid(friction=mu))
    box = scene.add_entity(
        gs.morphs.Box(size=(0.4, 0.4, 0.05), pos=(0.0, 0.0, 0.025)), material=mochi_materials.Rigid(friction=mu)
    )
    scene.build()
    for _ in range(15):
        scene.step()
    box.set_dofs_velocity([2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    for _ in range(60):
        scene.step()
        info = scene.mochi_solver.get_convergence_info()
        assert int(info["status"][0]) == 1
    assert_allclose(box.get_vel(), 0.0, atol=1e-4)
    assert abs(float(tensor_to_array(box.get_pos())[0]) - 0.4) < 0.025

    # 2. Newton-Euler rotational inertia (non-potential gyroscopic term) with non-zero external torque.
    scene_rot = _mochi_scene(
        show_viewer,
        dt,
        gravity=(0.0, 0.0, 0.0),
        integrator="bdf2",
        use_newton_euler_inertia=True,
        linesearch_type=linesearch_type,
        n_linesearch_iterations=8,
        newton_rel_tol=0.0,
        n_newton_iterations=8,
    )
    spinner = scene_rot.add_entity(
        gs.morphs.Box(size=(0.2, 0.4, 0.6), pos=(0.0, 0.0, 1.0)), material=mochi_materials.Rigid(has_gravity=False)
    )
    scene_rot.build()
    spinner.control_dofs_force(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 2.0]))
    scene_rot.step()
    assert float(tensor_to_array(spinner.get_ang())[2]) > 0.0
    # On this principal axis the projected inertial torque and the applied torque must both enter the work.
    state = scene_rot.mochi_solver.mochi_state
    inertia_z = state.links_non_pot_res.to_numpy()[0, 0, 5]
    assert state.non_pot_res.to_numpy()[5, 0] == pytest.approx(inertia_z - 2.0, abs=1e-9)
    spinner.set_dofs_velocity([0.0, 0.0, 0.0, 1.5, 2.0, 4.0])
    for _ in range(40):
        scene_rot.step()
        info = scene_rot.mochi_solver.get_convergence_info()
        assert int(info["status"][0]) == 1
    assert np.isfinite(tensor_to_array(spinner.get_ang())).all()


@pytest.mark.precision("64")
def test_slender_fast_spinning_body_spd_hessian_floor(show_viewer):
    """A very slender rod spinning past pi/2 per step produces an indefinite raw variational rotational Hessian;
    the SuperDex v1.2.0 SPD curvature floor keeps Newton steps descending and finite under WolfeStrong.
    """
    dt = 0.02
    scene = _mochi_scene(
        show_viewer,
        dt,
        gravity=(0.0, 0.0, 0.0),
        linesearch_type="wolfe_strong",
        n_linesearch_iterations=8,
        n_newton_iterations=12,
        newton_rel_tol=0.0,
    )
    rod = scene.add_entity(
        gs.morphs.Box(size=(0.01, 0.01, 1.0), pos=(0.0, 0.0, 1.0)), material=mochi_materials.Rigid(has_gravity=False)
    )
    scene.build()
    # |omega| * dt ~ 1.75 rad > pi/2 with oblique spin across slender + transverse principal axes.
    omega0 = np.array([30.0, 20.0, 80.0])
    rod.set_dofs_velocity([0.0, 0.0, 0.0, *omega0])
    for _ in range(50):
        scene.step()
        info = scene.mochi_solver.get_convergence_info()
        assert int(info["status"][0]) == 1
        ang = tensor_to_array(rod.get_ang())
        assert np.isfinite(ang).all()
        assert np.linalg.norm(ang) <= np.linalg.norm(omega0) + 1e-3


@pytest.mark.precision("64")
@pytest.mark.parametrize("linear_tolerance_strategy", ["adaptive", "constant"])
def test_pcg_residual_per_actor_weighted_heavy_and_light_bodies(linear_tolerance_strategy, show_viewer):
    """Per-actor weighted PCG stopping norm resolves a light body alongside a 10000x heavier body to match LDLt."""
    dt = 1.0 / 60.0

    def _run(linear_solver, pcg_stopping_norm="preconditioned_residual"):
        scene = _mochi_scene(
            show_viewer,
            dt,
            linear_solver=linear_solver,
            pcg_stopping_norm=pcg_stopping_norm,
            linear_tolerance_strategy=linear_tolerance_strategy,
            linesearch_type="wolfe_strong",
            n_linesearch_iterations=8,
            n_newton_iterations=16,
            newton_rel_tol=0.0,
        )
        scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
        heavy = scene.add_entity(
            gs.morphs.Box(size=(0.5, 0.5, 0.5), pos=(-1.0, 0.0, 0.4)),
            material=mochi_materials.Rigid(rho=1e4),
        )
        light = scene.add_entity(
            gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(1.0, 0.0, 0.25)),
            material=mochi_materials.Rigid(rho=10.0),
        )
        scene.build()
        for _ in range(40):
            scene.step()
            info = scene.mochi_solver.get_convergence_info()
            assert int(info["status"][0]) == 1
        return tensor_to_array(heavy.get_pos()), tensor_to_array(light.get_pos())

    ref_heavy, ref_light = _run("ldlt")
    pcg_heavy, pcg_light = _run("pcg", "residual_per_actor_weighted")
    assert_allclose(pcg_heavy, ref_heavy, atol=1e-6, rtol=1e-6)
    assert_allclose(pcg_light, ref_light, atol=1e-6, rtol=1e-6)


@pytest.mark.precision("64")
def test_step_kernels_agree_wolfe_strong_and_per_actor_pcg(show_viewer):
    """Pipeline, monolith, and graph step kernels agree under WolfeStrong line search and per-actor weighted PCG."""

    def _run(step_kernel):
        scene = _scene(
            step_kernel,
            show_viewer,
            n_newton_iterations=6,
            linesearch_type="wolfe_strong",
            n_linesearch_iterations=8,
            newton_rel_tol=0.0,
            linear_solver="pcg",
            pcg_stopping_norm="residual_per_actor_weighted",
        )
        scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
        lower = scene.add_entity(
            gs.morphs.Box(size=(0.3, 0.3, 0.1), pos=(0.0, 0.0, 0.3)), material=mochi_materials.Rigid()
        )
        upper = scene.add_entity(
            gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.05, 0.0, 0.6)), material=mochi_materials.Rigid()
        )
        scene.build(n_envs=4)
        upper.set_pos(np.array([[0.05, 0.0, 0.6 + 0.1 * i_b] for i_b in range(4)]))
        upper.set_dofs_velocity(np.array([[0.5 * i_b, 0.0, 0.0, 5.0 * i_b, 0.0, 10.0 * i_b] for i_b in range(4)]))
        n_iter, status = _step_and_record(scene, 30)
        return (
            tensor_to_array(lower.get_pos()),
            tensor_to_array(upper.get_pos()),
            tensor_to_array(upper.get_quat()),
            n_iter,
            status,
        )

    results = {kernel: _run(kernel) for kernel in STEP_KERNELS}
    reference = results["pipeline"]
    assert reference[3].max() >= 1
    for kernel in STEP_KERNELS[1:]:
        for a, b in zip(reference[:3], results[kernel][:3]):
            np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-8)
        np.testing.assert_array_equal(reference[3], results[kernel][3])
        np.testing.assert_array_equal(reference[4], results[kernel][4])
