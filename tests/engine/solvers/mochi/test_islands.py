"""Island decomposition of the MochiSolver's Newton system, and sleeping islands freezing and waking."""

import genesis as gs
import numpy as np
import pytest
from genesis.utils.misc import qd_to_numpy, tensor_to_array

from eden.engine.solvers.mochi import MochiOptions, create_mochi_scene
from eden.engine.solvers.mochi import materials as mochi_materials
from tests.support.asserts import assert_allclose


def _mochi_scene(show_viewer, dt, **mochi_kwargs):
    return create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=dt, gravity=(0.0, 0.0, -9.8)),
        mochi_options=MochiOptions(**mochi_kwargs),
        show_viewer=show_viewer,
    )


@pytest.mark.precision("64")
@pytest.mark.parametrize("linear_solver", ["auto", "pcg"])
def test_islands_box_piles(show_viewer, linear_solver):
    size = 0.2
    # Three piles of two boxes and two single boxes: 48 degrees of freedom in five islands of at most 12.
    scene = _mochi_scene(
        show_viewer, 1.0 / 60.0, n_newton_iterations=8, linear_solver=linear_solver, dense_solver_max_dofs=12
    )
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    boxes = []
    for x in (-0.6, 0.0, 0.6):
        for z in (0.5 * size, 1.5 * size + 2e-3):
            boxes.append(
                scene.add_entity(
                    gs.morphs.Box(size=(size, size, size), pos=(x, 0.0, z)), material=mochi_materials.Rigid()
                )
            )
    for x in (-1.2, 1.2):
        boxes.append(
            scene.add_entity(
                gs.morphs.Box(size=(size, size, size), pos=(x, 0.0, 0.5 * size + 1e-3)),
                material=mochi_materials.Rigid(),
            )
        )
    scene.build()
    solver = scene.mochi_solver
    assert solver.n_dofs_total == 48
    assert solver.mochi_config.has_dense == (linear_solver == "auto")
    for _ in range(120):
        scene.step()
    islands = solver.island_state
    # The static plane is a node of its own, without degrees of freedom.
    assert int(qd_to_numpy(islands.n_islands)[0]) == 6
    assert int(qd_to_numpy(islands.island_max_dofs)[0]) == 12
    assert bool(qd_to_numpy(islands.uses_dense)[0]) == (linear_solver == "auto")
    n_dofs_islands = qd_to_numpy(islands.island_n_dofs)[:6, 0]
    assert sorted(n_dofs_islands.tolist()) == [0, 6, 6, 12, 12, 12]
    dofs = qd_to_numpy(islands.island_dofs)[:, 0]
    assert sorted(dofs.tolist()) == list(range(48))
    # Every pile rests: the net contact force on each box balances its own weight.
    for i_pile in range(3):
        lower, upper = boxes[2 * i_pile], boxes[2 * i_pile + 1]
        mass = float(tensor_to_array(lower.get_mass()))
        for box in (lower, upper):
            assert_allclose(
                tensor_to_array(box.get_links_net_contact_force())[0], (0.0, 0.0, mass * 9.8), rtol=1e-3, atol=1e-3
            )
        assert_allclose(
            float(tensor_to_array(upper.get_pos())[2]) - float(tensor_to_array(lower.get_pos())[2]), size, atol=2e-3
        )
    for box in boxes:
        assert_allclose(box.get_dofs_velocity(), 0.0, atol=1e-4)


@pytest.mark.precision("64")
def test_islands_soft_and_rigid(show_viewer):
    scene = _mochi_scene(show_viewer, 1.0 / 60.0, n_newton_iterations=8, dense_solver_max_dofs=400)
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    support = scene.add_entity(
        gs.morphs.Box(size=(0.3, 0.3, 0.1), pos=(0.0, 0.0, 0.05)),
        material=mochi_materials.Rigid(collider_type="box"),
    )
    cube = scene.add_entity(
        gs.morphs.Box(size=(0.12, 0.12, 0.12), pos=(0.0, 0.0, 0.17), maxvolume=0.0005, nobisect=False),
        material=mochi_materials.Elastic(E=1e5, nu=0.45, rho=1000.0),
    )
    loose = scene.add_entity(
        gs.morphs.Box(size=(0.2, 0.2, 0.2), pos=(1.0, 0.0, 0.11)), material=mochi_materials.Rigid()
    )
    scene.build()
    solver = scene.mochi_solver
    assert solver.mochi_config.has_dense
    for _ in range(120):
        scene.step()
    islands = solver.island_state
    # Islands: {plane}, {support, soft cube}, {loose box}.
    assert int(qd_to_numpy(islands.n_islands)[0]) == 3
    assert int(qd_to_numpy(islands.island_max_dofs)[0]) == 6 + 3 * cube.n_vertices
    assert bool(qd_to_numpy(islands.uses_dense)[0])
    dofs_island = qd_to_numpy(islands.dofs_island)[:, 0]
    support_island = dofs_island[support.dof_start]
    cube_dof_start = solver.n_dofs + 3 * cube.v_start
    assert np.all(dofs_island[cube_dof_start : cube_dof_start + 3 * cube.n_vertices] == support_island)
    assert dofs_island[loose.dof_start] != support_island
    # Rest: the ground carries the support and the soft cube, so the net contact force on the support (ground push
    # minus the cube's weight) balances its own weight; the loose box rests on the ground.
    assert_allclose(cube.get_vertices_velocity(), 0.0, atol=1e-5)
    assert_allclose(
        tensor_to_array(cube.get_vertices_contact_force()).sum(axis=0), (0.0, 0.0, cube.mass * 9.8), atol=2e-3
    )
    assert_allclose(
        tensor_to_array(support.get_links_net_contact_force())[0],
        (0.0, 0.0, float(tensor_to_array(support.get_mass())) * 9.8),
        rtol=1e-3,
        atol=2e-3,
    )
    assert_allclose(loose.get_dofs_velocity(), 0.0, atol=1e-4)


@pytest.mark.precision("64")
@pytest.mark.parametrize("n_envs", [0, 2])
def test_sleeping_islands_freeze_and_wake(n_envs, show_viewer):
    size = 0.1
    scene = _mochi_scene(show_viewer, 0.01, use_sleeping=True)
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    resting = scene.add_entity(
        gs.morphs.Box(
            size=(size, size, size),
            pos=(0.0, 0.0, 0.5 * size),
        ),
        material=mochi_materials.Rigid(),
    )
    struck = scene.add_entity(
        gs.morphs.Box(
            size=(size, size, size),
            pos=(1.0, 0.0, 0.5 * size),
        ),
        material=mochi_materials.Rigid(),
    )
    dropped = scene.add_entity(
        gs.morphs.Box(
            size=(size, size, size),
            pos=(1.0, 0.0, 1.5),
        ),
        material=mochi_materials.Rigid(),
    )
    pushed = scene.add_entity(
        gs.morphs.Box(
            size=(size, size, size),
            pos=(0.0, 1.0, 0.5 * size),
        ),
        material=mochi_materials.Rigid(),
    )
    soft_cube = scene.add_entity(
        gs.morphs.Box(
            size=(2.0 * size, 2.0 * size, 2.0 * size),
            pos=(-1.0, 0.0, size),
            maxvolume=0.001,
        ),
        material=mochi_materials.Elastic(
            E=1e6,
            nu=0.45,
        ),
    )
    pinned_cube = scene.add_entity(
        gs.morphs.Box(
            size=(2.0 * size, 2.0 * size, 2.0 * size),
            pos=(-1.0, -1.0, 0.5),
            maxvolume=0.001,
        ),
        material=mochi_materials.Elastic(
            E=1e6,
            nu=0.45,
        ),
    )
    scene.build(n_envs=n_envs)
    pinned_cube.set_vertices_fixed(range(pinned_cube.n_vertices))

    # The boxes resting on the plane settle, then sleep: their pose stops changing at all, to the last bit.
    for _ in range(40):
        scene.step()
    resting_pos = tensor_to_array(resting.get_pos())
    struck_pos = tensor_to_array(struck.get_pos())
    pushed_pos = tensor_to_array(pushed.get_pos())
    soft_cube_pos = tensor_to_array(soft_cube.get_vertices_position())
    for _ in range(5):
        scene.step()
        assert_allclose(resting.get_pos(), resting_pos, tol=0.0)
        assert_allclose(struck.get_pos(), struck_pos, tol=0.0)
        assert_allclose(soft_cube.get_vertices_position(), soft_cube_pos, tol=0.0)
        assert_allclose(resting.get_dofs_velocity(), 0.0, tol=0.0)
        assert_allclose(soft_cube.get_vertices_velocity(), 0.0, tol=0.0)

    # The falling box reaches the sleeping one, whose island wakes and gives way under the impact, while the resting
    # box away from it sleeps on.
    for _ in range(15):
        scene.step()
    assert np.all(np.abs(tensor_to_array(struck.get_pos()) - struck_pos).max(axis=-1) > 1e-6)
    assert np.all(tensor_to_array(dropped.get_pos())[..., 2] < 1.6 * size)
    assert_allclose(resting.get_pos(), resting_pos, tol=0.0)

    # A control command wakes the body it drives alone: pushed sideways, the sleeping box slides.
    assert_allclose(pushed.get_pos(), pushed_pos, tol=0.0)
    pushed.control_dofs_force(20.0, dofs_idx_local=0)
    for _ in range(10):
        scene.step()
    assert np.all(tensor_to_array(pushed.get_pos())[..., 0] > pushed_pos[..., 0] + 0.02)
    assert_allclose(soft_cube.get_vertices_position(), soft_cube_pos, tol=0.0)

    # Releasing pinned vertices wakes their body, the vertex set given per environment: the sleeping cube falls.
    pinned_cube_pos = tensor_to_array(pinned_cube.get_vertices_position())
    pinned_cube.set_vertices_fixed(np.tile(np.arange(pinned_cube.n_vertices), (max(n_envs, 1), 1)), is_fixed=False)
    for _ in range(10):
        scene.step()
    pinned_cube_drop = pinned_cube_pos[..., 2] - tensor_to_array(pinned_cube.get_vertices_position())[..., 2]
    assert np.all(pinned_cube_drop.min(axis=-1) > 0.02)

    # A change of gravity wakes every body: tilted beyond the friction cone, it drags the sleeping soft cube sideways.
    scene.mochi_solver.set_gravity((9.8, 0.0, -9.8))
    for _ in range(10):
        scene.step()
    soft_cube_shift = tensor_to_array(soft_cube.get_vertices_position())[..., 0] - soft_cube_pos[..., 0]
    assert np.all(soft_cube_shift.mean(axis=-1) > 0.01)

    # Setting the state of a body wakes it: lifted, it falls back onto the plane.
    resting.set_pos(resting_pos + np.array([0.0, 0.0, 0.1]))
    for _ in range(10):
        scene.step()
    assert np.all(tensor_to_array(resting.get_pos())[..., 2] < resting_pos[..., 2] + 0.1 - 0.02)


@pytest.mark.precision("64")
@pytest.mark.strict_math
@pytest.mark.parametrize("step_kernel", ["monolith", "pipeline", "graph"])
@pytest.mark.parametrize("n_envs", [0, 2])
def test_sleeping_box_velocity_is_zero_under_strict_math(n_envs, step_kernel, show_viewer):
    """A sleeping body's velocity is exactly zero without fast-math too, where the finite difference of its unchanged
    quaternion leaves a rounding residue.
    """
    size = 0.1
    scene = _mochi_scene(show_viewer, 0.01, use_sleeping=True, step_kernel=step_kernel)
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    box = scene.add_entity(
        gs.morphs.Box(
            size=(size, size, size),
            pos=(0.0, 0.0, 0.5 * size),
        ),
        material=mochi_materials.Rigid(),
    )
    scene.build(n_envs=n_envs)
    for _ in range(40):
        scene.step()
    node = scene.mochi_solver.entities.index(box)
    assert scene.mochi_solver.island_state.nodes_is_asleep.to_numpy()[node].all()
    box_pos = tensor_to_array(box.get_pos())
    box_quat = tensor_to_array(box.get_quat())
    for _ in range(5):
        scene.step()
        assert_allclose(box.get_pos(), box_pos, tol=0.0)
        assert_allclose(box.get_quat(), box_quat, tol=0.0)
        assert_allclose(box.get_dofs_velocity(), 0.0, tol=0.0)


@pytest.mark.precision("64")
def test_sleeping_slow_creep_stays_awake_while_stiction_sleeps(show_viewer):
    """The steady-state net-displacement window keeps a slowly creeping box awake even when its speed is below
    `sleep_max_speed`, whereas the same box held without creep by elasto-plastic friction falls asleep.
    """
    import math

    angle = math.radians(15.0)
    g = 9.81
    gravity = (g * math.sin(angle), 0.0, -g * math.cos(angle))

    def run(prefer_ep: bool):
        scene = create_mochi_scene(
            sim_options=gs.options.SimOptions(dt=0.01, gravity=gravity),
            mochi_options=MochiOptions(
                n_newton_iterations=8,
                use_sleeping=True,
                sleep_min_steps=10,
                sleep_min_time=0.1,
                # Deliberately raise speed threshold above creep speed (~3e-4 m/s) so only the net-displacement
                # window (1e-6 m over 0.1 s -> 1e-5 m/s) catches the slow creep!
                sleep_max_speed=5e-3,
                sleep_max_displacement=1e-6,
            ),
            show_viewer=show_viewer,
        )
        mat_kwargs = {
            "friction": 0.6,
            "prefer_elasto_plastic_friction": prefer_ep,
            "presliding_displacement": 1e-4,
        }
        scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid(**mat_kwargs))
        box = scene.add_entity(
            gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.05)),
            material=mochi_materials.Rigid(**mat_kwargs),
        )
        scene.build()
        node = scene.mochi_solver.entities.index(box)
        for _ in range(80):
            scene.step()
        is_asleep = bool(scene.mochi_solver.island_state.nodes_is_asleep.to_numpy()[node, 0])
        x_end = float(tensor_to_array(box.get_pos())[0])
        return is_asleep, x_end

    creep_asleep, creep_x = run(prefer_ep=False)
    ep_asleep, ep_x = run(prefer_ep=True)
    assert not creep_asleep, "Slowly creeping box should restart its rest window and stay awake."
    assert creep_x > 1e-3, f"Expected visible downhill creep, got {creep_x}."
    assert ep_asleep, "Box held by elasto-plastic stiction should fall asleep."
    assert abs(ep_x) < 5e-4 and creep_x > 5.0 * abs(ep_x), (
        f"Expected near-zero downhill displacement under stiction ({ep_x}) vs creep ({creep_x})."
    )


@pytest.mark.precision("32")
def test_sleeping_tolerates_fp32_rounding_noise_far_from_origin(show_viewer):
    """In single precision far from the origin, resting geometry jitters by a few ULPs; the rounding-noise
    allowance lets the island still fall asleep cleanly.
    """
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=0.01, gravity=(0.0, 0.0, -9.8)),
        mochi_options=MochiOptions(
            n_newton_iterations=8,
            use_sleeping=True,
            sleep_min_steps=10,
            sleep_min_time=0.1,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid(penalty_coefficient=1e6))
    box = scene.add_entity(
        gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(10.0, -5.0, 0.05)),
        material=mochi_materials.Rigid(penalty_coefficient=1e6),
    )
    scene.build()
    node = scene.mochi_solver.entities.index(box)
    for _ in range(80):
        scene.step()
    assert bool(scene.mochi_solver.island_state.nodes_is_asleep.to_numpy()[node, 0])
    assert_allclose(box.get_dofs_velocity(), 0.0, tol=0.0)


@pytest.mark.precision("64")
def test_sleeping_articulated_with_shapeless_mass_link_and_rod(tmp_path, show_viewer):
    """Articulated robots with shapeless links that carry mass and discrete elastic rods both sleep cleanly once
    settled, clear BDF2 history, and wake when disturbed.
    """
    from eden.engine.solvers.mochi import Rod

    urdf_path = tmp_path / "shapeless_pendulum.urdf"
    urdf_path.write_text(
        """<?xml version="1.0"?>
<robot name="shapeless_pendulum">
  <link name="base">
    <inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
  </link>
  <link name="arm">
    <inertial>
      <origin xyz="0 0 -0.25" rpy="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="0.02" iyy="0.02" izz="0.005" ixy="0" ixz="0" iyz="0"/>
    </inertial>
  </link>
  <joint name="hinge" type="revolute">
    <parent link="base"/>
    <child link="arm"/>
    <origin xyz="0 0 1.0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <dynamics damping="1.0"/>
    <limit lower="-3.14" upper="3.14" effort="100" velocity="10"/>
  </joint>
</robot>
"""
    )
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=0.01, gravity=(0.0, 0.0, -9.8)),
        mochi_options=MochiOptions(
            n_newton_iterations=8,
            integrator="bdf2",
            use_sleeping=True,
            sleep_min_steps=8,
            sleep_min_time=0.08,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    arm = scene.add_entity(
        gs.morphs.URDF(file=str(urdf_path), fixed=True),
        material=mochi_materials.Rigid(),
    )
    points = np.stack([np.linspace(0.0, 0.3, 6), np.full(6, 1.0), np.full(6, 0.02)], axis=-1)
    rod = scene.add_entity(
        Rod(points=points, radius=0.01),
        material=mochi_materials.Rod(E=1e7, mass_damping=20.0),
    )
    scene.build()
    arm.set_dofs_kp([20.0])
    arm.set_dofs_kv([3.0])
    arm.set_dofs_position([0.3])
    arm.control_dofs_position([0.0])
    arm_node = scene.mochi_solver.entities.index(arm)
    rod_node = len(scene.mochi_solver.entities) + rod.idx_in_solver

    # While swinging, the shapeless-mass link stays awake.
    for _ in range(10):
        scene.step()
    assert not bool(scene.mochi_solver.island_state.nodes_is_asleep.to_numpy()[arm_node, 0])

    # After damping out, both the shapeless-link articulation (under PD hold) and the rod fall asleep and park cleanly.
    for _ in range(200):
        scene.step()
    assert bool(scene.mochi_solver.island_state.nodes_is_asleep.to_numpy()[arm_node, 0])
    assert bool(scene.mochi_solver.island_state.nodes_is_asleep.to_numpy()[rod_node, 0])
    assert_allclose(arm.get_dofs_velocity(), 0.0, tol=0.0)
    assert_allclose(rod.get_vertices_velocity(), 0.0, tol=0.0)

    arm_q_frozen = tensor_to_array(arm.get_dofs_position()).copy()
    rod_pos_frozen = tensor_to_array(rod.get_vertices_position()).copy()
    rod_axis_frozen = scene.mochi_solver.soft_state.rod_elems_axis.to_numpy().copy()
    for _ in range(5):
        scene.step()
        assert_allclose(arm.get_dofs_position(), arm_q_frozen, tol=0.0)
        assert_allclose(rod.get_vertices_position(), rod_pos_frozen, tol=0.0)
        np.testing.assert_array_equal(scene.mochi_solver.soft_state.rod_elems_axis.to_numpy(), rod_axis_frozen)

    # Applying torque wakes the shapeless-mass articulation cleanly (without stale BDF2 spikes).
    arm.control_dofs_force([2.0])
    for _ in range(10):
        scene.step()
    assert not bool(scene.mochi_solver.island_state.nodes_is_asleep.to_numpy()[arm_node, 0])
    assert abs(float(tensor_to_array(arm.get_dofs_position())[0]) - float(arm_q_frozen[0])) > 1e-3


@pytest.mark.precision("64")
def test_sleeping_subsampled_spinner_stays_awake(show_viewer):
    """The sole contact sample lies on the spin axis while the cube corners move."""
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=0.01, gravity=(0.0, 0.0, 0.0)),
        mochi_options=MochiOptions(
            boundary_element_type="P1Q1", use_sleeping=True, sleep_min_steps=3, sleep_min_time=0.0
        ),
        show_viewer=show_viewer,
    )
    box = scene.add_entity(
        gs.morphs.Box(size=(0.1, 0.1, 0.1)),
        material=mochi_materials.Rigid(boundary_subsampling_density=0.001),
    )
    scene.build()
    assert scene.mochi_solver.n_samples == 1
    axis = scene.mochi_solver.mochi_info.samples.pos.to_numpy()[0]
    box.set_dofs_velocity([0.0, 0.0, 0.0, *(axis / np.linalg.norm(axis))])
    for _ in range(6):
        scene.step()
    assert not scene.mochi_solver.island_state.nodes_is_asleep.to_numpy()[0, 0]
    assert np.linalg.norm(tensor_to_array(box.get_dofs_velocity())[3:]) > 0.9


@pytest.mark.precision("32")
@pytest.mark.parametrize("speed_limit", [2e-5, 0.01])
def test_sleeping_cross_axis_creep_stays_awake(show_viewer, speed_limit):
    """A distant X coordinate must not hide Z motion in either the speed or displacement check."""
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=0.01, gravity=(0.0, 0.0, 0.0)),
        mochi_options=MochiOptions(use_sleeping=True, sleep_max_speed=speed_limit),
        show_viewer=show_viewer,
    )
    box = scene.add_entity(
        gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(1000.0, 0.0, 0.0)),
        material=mochi_materials.Rigid(penalty_coefficient=1e6),
    )
    scene.build()
    box.set_dofs_velocity([0.0, 0.0, 0.001, 0.0, 0.0, 0.0])
    for _ in range(40):
        scene.step()
    assert not scene.mochi_solver.island_state.nodes_is_asleep.to_numpy()[0, 0]
    assert float(tensor_to_array(box.get_pos())[2]) > 0.00035
