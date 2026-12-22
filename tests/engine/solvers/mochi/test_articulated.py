"""Articulated bodies in the MochiSolver: pendulum period and energy, PD control and joint limits, free-base chains,
the double pendulum against mochi, and a collider placed after an articulated body.
"""

import math
import xml.etree.ElementTree as ET

import genesis as gs
import numpy as np
import pytest
from genesis.engine.state_change import StateChange, Subscriber
from genesis.utils.misc import tensor_to_array

from eden.engine.solvers.mochi import MochiOptions, create_mochi_scene
from eden.engine.solvers.mochi import materials as mochi_materials
from tests.engine.solvers.mochi.conftest import load_reference
from tests.support.asserts import assert_allclose


@pytest.fixture(scope="session")
def pendulum_urdf_path(tmp_path_factory):
    """Planar pendulum: a massless arm on a continuous joint about x carrying a point mass 1 m below the pivot."""
    robot = ET.Element("robot", name="pendulum")
    ET.SubElement(robot, "link", name="base")
    joint = ET.SubElement(robot, "joint", name="pivot", type="continuous")
    ET.SubElement(joint, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(joint, "axis", xyz="1 0 0")
    ET.SubElement(joint, "parent", link="base")
    ET.SubElement(joint, "child", link="arm")
    arm = ET.SubElement(robot, "link", name="arm")
    inertial = ET.SubElement(arm, "inertial")
    ET.SubElement(inertial, "origin", xyz="0 0 -1", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value="1")
    ET.SubElement(inertial, "inertia", ixx="1e-6", iyy="1e-6", izz="1e-6", ixy="0", ixz="0", iyz="0")
    visual = ET.SubElement(arm, "visual")
    ET.SubElement(visual, "origin", xyz="0 0 -0.5", rpy="0 0 0")
    ET.SubElement(ET.SubElement(visual, "geometry"), "box", size="0.02 0.02 1")
    path = tmp_path_factory.mktemp("mochi") / "pendulum.urdf"
    ET.ElementTree(robot).write(path)
    return str(path)


def _mochi_scene(show_viewer, dt, gravity=(0.0, 0.0, -10.0), **mochi_kwargs):
    return create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=dt, gravity=gravity),
        mochi_options=MochiOptions(**mochi_kwargs),
        show_viewer=show_viewer,
    )


@pytest.mark.precision("64")
@pytest.mark.parametrize("integrator", ["backward_euler", "bdf2"])
def test_pendulum_period_and_energy(pendulum_urdf_path, integrator, show_viewer):
    dt = 0.005
    gravity = 10.0
    armature = 0.1
    theta_0 = 0.1
    scene = _mochi_scene(show_viewer, dt, gravity=(0.0, 0.0, -gravity), integrator=integrator, n_newton_iterations=8)
    pendulum = scene.add_entity(
        gs.morphs.URDF(file=pendulum_urdf_path, pos=(0.0, 0.0, 2.0), fixed=True, default_armature=armature),
        material=mochi_materials.Rigid(),
    )
    # A pendulum turned so that its pivot axis is vertical spins freely under gravity, its rotor inertia dominating.
    spinner = scene.add_entity(
        gs.morphs.URDF(
            file=pendulum_urdf_path,
            pos=(3.0, 0.0, 2.0),
            euler=(0.0, 90.0, 0.0),
            fixed=True,
            default_armature=100.0,
        ),
        material=mochi_materials.Rigid(),
    )
    scene.build()
    assert scene.mochi_solver.n_dofs == 2

    pendulum.set_dofs_position([theta_0])
    # Half a radian per step, where a sine-based joint rate would lose 4% at every step.
    spin_rate = 0.5 / dt
    spinner.set_dofs_velocity([spin_rate])
    # Period of a point mass on a massless arm with rotor inertia, including the first amplitude correction.
    period = 2.0 * math.pi * math.sqrt((1.0 + armature) / gravity) * (1.0 + theta_0**2 / 16.0)
    n_periods = 5
    angles = []
    for i_step in range(round(n_periods * period / dt)):
        scene.step()
        angles.append(tensor_to_array(pendulum.get_dofs_position())[0])
        if i_step == 9:
            # The spinner keeps its rate up to the rotational dissipation of the link inertia, ~(w dt)^2 per step.
            assert 0.97 * spin_rate < tensor_to_array(spinner.get_dofs_velocity())[0] <= spin_rate
    angles = np.array(angles)
    crossings = np.flatnonzero(np.diff(np.sign(angles)))
    periods = 2.0 * dt * np.diff(crossings)
    assert_allclose(periods.mean(), period, rtol=1e-2, atol=0.0)
    amplitude = np.abs(angles[-int(period / dt) :]).max()
    # Backward Euler damps the swing; BDF2 keeps the amplitude within a fraction of a percent over 5 periods.
    if integrator == "bdf2":
        assert 0.99 * theta_0 < amplitude <= theta_0 + 1e-9
    else:
        assert 0.7 * theta_0 < amplitude < 0.95 * theta_0
    assert int(scene.mochi_solver.get_convergence_info()["status"][0]) == 1


@pytest.mark.precision("64")
def test_the_control_force_is_the_one_the_last_step_applied(pendulum_urdf_path, show_viewer):
    """As in Genesis' rigid solver (genesis-world#3642): the PD force of the converged state the step left, which a
    target set since leaves alone until the next step.
    """
    kp, kv = 20.0, 2.0
    scene = _mochi_scene(show_viewer, 0.005, n_newton_iterations=8)
    pendulum = scene.add_entity(
        gs.morphs.URDF(file=pendulum_urdf_path, pos=(0.0, 0.0, 2.0), fixed=True), material=mochi_materials.Rigid()
    )
    scene.build()
    pendulum.set_dofs_kp([kp])
    pendulum.set_dofs_kv([kv])
    # No step has computed one since the gains were written, which genesis-world 1.5 reports as unknown
    assert pendulum.get_dofs_control_force() is None

    pendulum.control_dofs_position([0.3])
    scene.step()
    q, v = tensor_to_array(pendulum.get_dofs_position()), tensor_to_array(pendulum.get_dofs_velocity())
    applied = tensor_to_array(pendulum.get_dofs_control_force())
    assert_allclose(applied, kp * (0.3 - q) - kv * v, rtol=1e-9, atol=1e-12)
    assert applied[0] > 1.0

    pendulum.control_dofs_position([-0.3])
    assert_allclose(pendulum.get_dofs_control_force(), applied, atol=0.0)
    scene.step()
    assert tensor_to_array(pendulum.get_dofs_control_force())[0] < 0.0


@pytest.mark.precision("64")
def test_a_drive_on_a_free_joint_reports_no_control_force(show_viewer):
    """The solve drives revolute and prismatic joints only, so a position target on a free one applies nothing."""
    scene = _mochi_scene(show_viewer, 0.01)
    box = scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 1.0)), material=mochi_materials.Rigid())
    scene.build()
    box.set_dofs_kp(np.full(6, 100.0))
    box.control_dofs_position(np.full(6, 0.5))
    scene.step()
    assert_allclose(box.get_dofs_control_force(), 0.0, atol=0.0)


@pytest.mark.precision("64")
def test_arm_pd_control_limits_and_contact(show_viewer):
    dt = 0.01
    scene = _mochi_scene(show_viewer, dt, gravity=(0.0, 0.0, -9.81), n_newton_iterations=8)
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    franka = scene.add_entity(gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"), material=mochi_materials.Rigid())
    box = scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.65, 0.0, 0.05)), material=mochi_materials.Rigid())
    scene.build()
    assert franka.n_dofs == 9

    # Position control: the arm settles at the target up to the gravity sag kp allows.
    kp = np.array([4500.0, 4500.0, 3500.0, 3500.0, 2000.0, 2000.0, 2000.0, 100.0, 100.0])
    kv = np.array([450.0, 450.0, 350.0, 350.0, 200.0, 200.0, 200.0, 10.0, 10.0])
    q_target = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8, 0.02, 0.02])
    # Setting the gains notifies the subscribers of model changes.
    model_changes = []
    model_subscriber = Subscriber(frozenset((StateChange.MODEL,)), lambda change, **_: model_changes.append(change))
    scene.mochi_solver.changelog.subscribe(model_subscriber)
    franka.set_dofs_kp(kp)
    franka.set_dofs_kv(kv)
    assert model_changes == [StateChange.MODEL, StateChange.MODEL]
    # The per-DOF info written by the setters reads back through the same getters the rigid solver has.
    assert_allclose(franka.get_dofs_kp(), kp, atol=0.0, rtol=1e-12)
    assert_allclose(franka.get_dofs_kv(), kv, atol=0.0, rtol=1e-12)
    for getter in (
        franka.get_dofs_stiffness,
        franka.get_dofs_damping,
        franka.get_dofs_armature,
        franka.get_dofs_frictionloss,
        franka.get_dofs_invweight,
    ):
        assert tensor_to_array(getter()).shape == (9,)
    lower, upper = franka.get_dofs_force_range()
    assert tensor_to_array(lower).shape == tensor_to_array(upper).shape == (9,)
    assert_allclose(franka.get_dofs_armature(dofs_idx_local=[0, 1]), franka.get_dofs_armature()[:2], atol=0.0)
    # Fields the MochiSolver never reads are refused instead of silently accepted.
    with pytest.raises(gs.GenesisException, match="set_dofs_force_range"):
        franka.set_dofs_force_range(-np.ones(9), np.ones(9))
    # Elasto-plastic dry joint friction loss is supported and reads back cleanly.
    franka.set_dofs_frictionloss(np.full(9, 0.25))
    assert_allclose(franka.get_dofs_frictionloss(), np.full(9, 0.25), atol=0.0, rtol=1e-12)
    franka.set_dofs_frictionloss(np.zeros(9))
    franka.control_dofs_position(q_target)
    for _ in range(200):
        scene.step()
    q = tensor_to_array(franka.get_dofs_position())
    assert_allclose(q, q_target, atol=2e-2, rtol=0.0)
    assert_allclose(franka.get_dofs_velocity(), 0.0, atol=1e-4)
    # The control force balances gravity at rest: the joint-space residual of the arm vanishes.
    control_force = tensor_to_array(franka.get_dofs_control_force())
    assert np.abs(control_force[:7]).max() > 1.0
    assert int(scene.mochi_solver.get_convergence_info()["status"][0]) == 1
    # The box rests on the plane next to the arm, untouched.
    assert -3e-3 < tensor_to_array(box.get_pos())[2] - 0.05 < 1e-3

    # Gravity compensation through force control holds the pose.
    franka.control_dofs_force(control_force)
    for _ in range(50):
        scene.step()
    assert_allclose(franka.get_dofs_position(), q, atol=2e-3, rtol=0.0)

    # Released, the arm falls onto its joint limits, which hold up to the penalty compliance.
    franka.control_dofs_force(np.zeros(9))
    for _ in range(500):
        scene.step()
    q = tensor_to_array(franka.get_dofs_position())
    lower, upper = (tensor_to_array(limit) for limit in franka.get_dofs_limit())
    violation = np.maximum(np.maximum(q - upper, lower - q), 0.0)
    assert violation.max() < 5e-3
    assert violation.max() > 0.0
    assert_allclose(franka.get_dofs_velocity(), 0.0, atol=2e-2)


@pytest.mark.precision("64")
def test_articulated_free_base_chain_and_batching(pendulum_urdf_path, show_viewer):
    # A floating-base pendulum (free root + revolute joint) dropped in a batch: every environment must reproduce the
    # single-body free fall of the total mass and keep the revolute joint at rest under symmetric initial conditions.
    dt = 0.01
    n_envs = 3
    scene = _mochi_scene(show_viewer, dt, gravity=(0.0, 0.0, -10.0), n_newton_iterations=8)
    pendulum = scene.add_entity(
        gs.morphs.URDF(file=pendulum_urdf_path, pos=(0.0, 0.0, 3.0), fixed=False, default_armature=0.0),
        material=mochi_materials.Rigid(has_gravity=True),
    )
    sphere = scene.add_entity(
        gs.morphs.Sphere(
            radius=0.1,
            pos=(5.0, 0.0, 0.3),
        ),
        material=mochi_materials.Rigid(),
    )
    # The table is the third kinematic root but the fourth link, the two links of the pendulum coming before it.
    table = scene.add_entity(
        gs.morphs.Box(
            size=(1.0, 1.0, 0.2),
            pos=(5.0, 0.0, 0.1),
            fixed=True,
        ),
        material=mochi_materials.Rigid(
            collider_type="sdf",
        ),
    )
    scene.build(n_envs=n_envs)
    assert pendulum.n_dofs == 7
    # The grid collider of the table stands where the table is from the build on.
    distances, _, is_valid = scene.mochi_solver.get_collider_distances(
        table.geoms[0].idx, [[5.0, 0.0, 0.2], [5.0, 0.0, 0.3]]
    )
    assert is_valid.all()
    assert_allclose(distances, [0.0, 0.1], atol=1e-3)
    heights = 3.0 + 0.5 * np.arange(n_envs)
    pendulum.set_pos(np.stack([np.zeros(n_envs), np.zeros(n_envs), heights], axis=-1))
    n_steps = 40
    for _ in range(n_steps):
        scene.step()
    # Backward Euler free fall of the base: z = z0 - g dt^2 n (n + 1) / 2.
    z_expected = heights - 10.0 * dt**2 * n_steps * (n_steps + 1) / 2.0
    assert_allclose(tensor_to_array(pendulum.get_pos())[:, 2], z_expected, atol=1e-6, rtol=0.0)
    assert_allclose(tensor_to_array(pendulum.get_dofs_position())[:, 6], 0.0, atol=1e-9)
    assert_allclose(tensor_to_array(pendulum.get_dofs_velocity())[:, 6], 0.0, atol=1e-9)
    # The sphere set on the table rests on its top (z = 0.2).
    sphere_drop = 0.3 - tensor_to_array(sphere.get_pos())[:, 2]
    assert np.all((sphere_drop > -1e-3) & (sphere_drop < 3e-3))


@pytest.fixture(scope="session")
def double_pendulum_urdf_path(tmp_path_factory):
    """Two 1 m links on revolute joints about x hanging from a fixed base, each carrying a 0.1 m cube at its lower
    end whose mass and inertia follow from the density (the mochi reference model).
    """
    robot = ET.Element("robot", name="double_pendulum")
    ET.SubElement(robot, "link", name="base")
    parent = "base"
    for i_link in range(2):
        joint = ET.SubElement(robot, "joint", name=f"joint_{i_link}", type="continuous")
        ET.SubElement(joint, "origin", xyz="0 0 0" if i_link == 0 else "0 0 -1", rpy="0 0 0")
        ET.SubElement(joint, "axis", xyz="1 0 0")
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=f"link_{i_link}")
        link = ET.SubElement(robot, "link", name=f"link_{i_link}")
        collision = ET.SubElement(link, "collision")
        ET.SubElement(collision, "origin", xyz="0 0 -1", rpy="0 0 0")
        ET.SubElement(ET.SubElement(collision, "geometry"), "box", size="0.1 0.1 0.1")
        parent = f"link_{i_link}"
    path = tmp_path_factory.mktemp("mochi") / "double_pendulum.urdf"
    ET.ElementTree(robot).write(path)
    return str(path)


@pytest.mark.precision("64")
def test_double_pendulum_matches_mochi(double_pendulum_urdf_path, show_viewer):
    reference = load_reference("double_pendulum")
    dt = float(reference["dt"])
    scene = _mochi_scene(
        show_viewer, dt, gravity=(0.0, 0.0, -10.0), n_newton_iterations=8, newton_abs_tol=1e-10, newton_rel_tol=1e-12
    )
    pendulum = scene.add_entity(
        gs.morphs.URDF(file=double_pendulum_urdf_path, pos=(0.0, 0.0, 3.0), fixed=True, default_armature=0.0),
        material=mochi_materials.Rigid(),
    )
    scene.build()
    assert scene.mochi_solver.n_dofs == 2
    assert_allclose([link.desc.mass for link in pendulum.links[1:]], 1.0, tol=1e-9)

    pendulum.set_dofs_position([0.6, -0.3])
    angles, velocities = [], []
    for _ in range(len(reference["angles"])):
        scene.step()
        angles.append(tensor_to_array(pendulum.get_dofs_position()))
        velocities.append(tensor_to_array(pendulum.get_dofs_velocity()))
    assert_allclose(angles, reference["angles"], atol=1e-7, rtol=0.0)
    # Revolute joint velocities are exact angle rates, as mochi reports them since it dropped the sine-based finite
    # difference sin(dq) / dt that the reference recorded.
    assert_allclose(velocities, np.arcsin(reference["velocities"] * dt) / dt, atol=1e-6, rtol=0.0)


def test_static_collider_after_articulated_body_is_placed(double_pendulum_urdf_path, show_viewer):
    """A fixed collider added after an articulated body is placed at the build (kinematics.kernel_update_geoms)."""
    # The table is the third kinematic root but not the third link: the pendulum's two links come before it.
    scene = _mochi_scene(show_viewer, 0.01, n_newton_iterations=6)
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    scene.add_entity(
        gs.morphs.URDF(file=double_pendulum_urdf_path, pos=(3.0, 0.0, 3.0), fixed=True, default_armature=0.0),
        material=mochi_materials.Rigid(),
    )
    table = scene.add_entity(
        gs.morphs.Box(size=(1.0, 1.0, 0.2), pos=(0.0, 0.0, 0.1), fixed=True),
        material=mochi_materials.Rigid(collider_type="sdf"),
    )
    sphere = scene.add_entity(gs.morphs.Sphere(radius=0.1, pos=(0.0, 0.0, 0.5)), material=mochi_materials.Rigid())
    scene.build()

    # The table's grid collider stands where the table is from the build on.
    distances, _, is_valid = scene.mochi_solver.get_collider_distances(
        table.geoms[0].idx, [[0.0, 0.0, 0.2], [0.0, 0.0, 0.3]]
    )
    assert bool(is_valid.all())
    assert_allclose(distances, [0.0, 0.1], atol=1e-3)
    # A sphere dropped on it comes to rest on its top (z = 0.2), not on the floor under it.
    for _ in range(100):
        scene.step()
    assert -3e-3 < sphere.get_pos()[2].item() - 0.3 < 1e-3


def _chain_urdf(path, joint_types=("revolute", "revolute", "revolute"), shapeless_links=()):
    """Four-link serial chain (l0 -> l1 -> l2 -> l3) along +x with configurable joint types and collision shapes."""
    robot = ET.Element("robot", name="chain4")
    for idx in range(4):
        link = ET.SubElement(robot, "link", name=f"l{idx}")
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(inertial, "mass", value="1.0")
        ET.SubElement(inertial, "inertia", ixx="1e-3", iyy="1e-3", izz="1e-3", ixy="0", ixz="0", iyz="0")
        if idx not in shapeless_links:
            collision = ET.SubElement(link, "collision")
            ET.SubElement(collision, "origin", xyz="0 0 0", rpy="0 0 0")
            ET.SubElement(ET.SubElement(collision, "geometry"), "box", size="0.08 0.08 0.08")
        if idx > 0:
            jtype = joint_types[idx - 1]
            joint = ET.SubElement(robot, "joint", name=f"j{idx}", type=jtype)
            ET.SubElement(joint, "origin", xyz="0.2 0 0", rpy="0 0 0")
            if jtype != "fixed":
                ET.SubElement(joint, "axis", xyz="0 1 0")
                ET.SubElement(joint, "limit", lower="-3.14", upper="3.14", effort="100", velocity="10")
            ET.SubElement(joint, "parent", link=f"l{idx - 1}")
            ET.SubElement(joint, "child", link=f"l{idx}")
    ET.ElementTree(robot).write(path)
    return str(path)


@pytest.mark.precision("64")
def test_articulated_self_contact_defaults_and_overrides(tmp_path, show_viewer):
    """Articulated self-contact is enabled by default for non-adjacent links, excludes fixed-joint and
    shapeless-link bridges as well as MJCF contact exclusions, and supports runtime per-link-pair overrides.
    """
    from genesis.utils.misc import qd_to_numpy

    # Case 1: all revolute, all shaped -> adjacent disabled, non-adjacent enabled.
    urdf_rev = _chain_urdf(tmp_path / "chain_rev.urdf")
    scene = _mochi_scene(show_viewer, 0.01)
    chain = scene.add_entity(
        gs.morphs.URDF(file=urdf_rev, pos=(0.0, 0.0, 1.0), fixed=True),
        material=mochi_materials.Rigid(),
    )
    scene.build()
    mat = qd_to_numpy(scene.mochi_solver.mochi_info.links_pair_enabled).astype(bool)
    l_idx = [chain.get_link(f"l{i}").idx for i in range(4)]
    for a, b, expected in (
        (0, 1, False),
        (1, 2, False),
        (2, 3, False),
        (0, 2, True),
        (0, 3, True),
        (1, 3, True),
    ):
        assert bool(mat[l_idx[a], l_idx[b]]) is expected
        assert bool(mat[l_idx[b], l_idx[a]]) is expected

    # Runtime override via enable_link_contact updates both directions symmetrically.
    scene.mochi_solver.enable_link_contact(chain.get_link("l0"), chain.get_link("l2"), False)
    scene.mochi_solver.enable_link_contact(chain.get_link("l0"), chain.get_link("l1"), True)
    mat = qd_to_numpy(scene.mochi_solver.mochi_info.links_pair_enabled).astype(bool)
    assert not mat[l_idx[0], l_idx[2]] and not mat[l_idx[2], l_idx[0]]
    assert mat[l_idx[0], l_idx[1]] and mat[l_idx[1], l_idx[0]]

    # Case 2: fixed joint between l1 and l2 disables (0, 2) and (1, 3) in addition to adjacent pairs.
    urdf_fixed = _chain_urdf(tmp_path / "chain_fixed.urdf", joint_types=("revolute", "fixed", "revolute"))
    scene_f = _mochi_scene(show_viewer, 0.01)
    chain_f = scene_f.add_entity(
        gs.morphs.URDF(file=urdf_fixed, pos=(0.0, 0.0, 1.0), fixed=True, merge_fixed_links=False),
        material=mochi_materials.Rigid(),
    )
    scene_f.build()
    mat_f = qd_to_numpy(scene_f.mochi_solver.mochi_info.links_pair_enabled).astype(bool)
    lf = [chain_f.get_link(f"l{i}").idx for i in range(4)]
    assert not mat_f[lf[0], lf[2]]
    assert not mat_f[lf[1], lf[3]]
    assert mat_f[lf[0], lf[3]]

    # Each side of the hinge has a fixed extension. All four links belong to two adjacent bodies.
    urdf_groups = _chain_urdf(tmp_path / "groups.urdf", joint_types=("fixed", "revolute", "fixed"))
    grouped = _mochi_scene(show_viewer, 0.01)
    body = grouped.add_entity(
        gs.morphs.URDF(file=urdf_groups, fixed=True, merge_fixed_links=False),
        material=mochi_materials.Rigid(),
    )
    grouped.build()
    solver = grouped.mochi_solver
    assert not qd_to_numpy(solver.mochi_info.links_pair_enabled).any()

    # Rejected overrides must leave the next valid update usable.
    for invalid in (-1, solver.n_links):
        with pytest.raises(gs.GenesisException, match="Invalid link index"):
            solver.enable_link_contact(0, invalid)
    with pytest.raises(gs.GenesisException, match="from this solver"):
        solver.enable_link_contact(chain.get_link("l0"), body.get_link("l3"))
    solver.enable_link_contact(0, 1)
    enabled = qd_to_numpy(solver.mochi_info.links_pair_enabled)
    assert enabled[0, 1] and enabled[1, 0] and np.count_nonzero(enabled) == 2

    # Both broader switches gate the override without erasing it.
    solver.enable_entity_contact(body, body, False)
    assert not qd_to_numpy(solver.mochi_info.links_pair_enabled).any()
    solver.enable_layer_contact("default", "default", False)
    solver.enable_entity_contact(body, body)
    assert not qd_to_numpy(solver.mochi_info.links_pair_enabled).any()
    solver.enable_layer_contact("default", "default")
    assert np.array_equal(qd_to_numpy(solver.mochi_info.links_pair_enabled), enabled)

    # Case 3: shapeless middle link l1 bridges l0 and l2 -> (0, 2) disabled, (0, 3) enabled.
    urdf_shapeless = _chain_urdf(tmp_path / "chain_shapeless.urdf", shapeless_links=(1,))
    scene_s = _mochi_scene(show_viewer, 0.01)
    chain_s = scene_s.add_entity(
        gs.morphs.URDF(file=urdf_shapeless, pos=(0.0, 0.0, 1.0), fixed=True),
        material=mochi_materials.Rigid(),
    )
    scene_s.build()
    mat_s = qd_to_numpy(scene_s.mochi_solver.mochi_info.links_pair_enabled).astype(bool)
    ls = [chain_s.get_link(f"l{i}").idx for i in range(4)]
    assert not mat_s[ls[0], ls[2]]
    assert mat_s[ls[0], ls[3]]

    # Case 4: MJCF <contact><exclude> disables the excluded non-adjacent pair; self_contact=False disables all.
    mjcf_path = tmp_path / "chain_exclude.xml"
    mjcf_path.write_text(
        """<mujoco>
  <worldbody>
    <body name="l0" pos="0 0 1">
      <geom type="box" size="0.04 0.04 0.04" mass="1"/>
      <body name="l1" pos="0.2 0 0">
        <joint name="j1" type="hinge" axis="0 1 0"/>
        <geom type="box" size="0.04 0.04 0.04" mass="1"/>
        <body name="l2" pos="0.2 0 0">
          <joint name="j2" type="hinge" axis="0 1 0"/>
          <geom type="box" size="0.04 0.04 0.04" mass="1"/>
          <body name="l3" pos="0.2 0 0">
            <joint name="j3" type="hinge" axis="0 1 0"/>
            <geom type="box" size="0.04 0.04 0.04" mass="1"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude body1="l0" body2="l3"/>
  </contact>
</mujoco>"""
    )
    scene_e = _mochi_scene(show_viewer, 0.01)
    chain_e = scene_e.add_entity(gs.morphs.MJCF(file=str(mjcf_path)), material=mochi_materials.Rigid())
    chain_off = scene_e.add_entity(
        gs.morphs.MJCF(file=str(mjcf_path), pos=(0.0, 2.0, 0.0)),
        material=mochi_materials.Rigid(self_contact=False),
    )
    scene_e.build()
    mat_e = qd_to_numpy(scene_e.mochi_solver.mochi_info.links_pair_enabled).astype(bool)
    le = [chain_e.get_link(f"l{i}").idx for i in range(4)]
    assert mat_e[le[0], le[2]]
    assert mat_e[le[1], le[3]]
    assert not mat_e[le[0], le[3]]
    lo = [chain_off.get_link(f"l{i}").idx for i in range(4)]
    for i in range(4):
        for j in range(4):
            assert not mat_e[lo[i], lo[j]]
    # Override enables a specific pair even when self_contact=False.
    scene_e.mochi_solver.enable_link_contact(chain_off.get_link("l0"), chain_off.get_link("l3"), True)
    mat_e = qd_to_numpy(scene_e.mochi_solver.mochi_info.links_pair_enabled).astype(bool)
    assert mat_e[lo[0], lo[3]] and mat_e[lo[3], lo[0]]


@pytest.mark.precision("64")
@pytest.mark.parametrize("self_contact", [True, False])
def test_articulated_self_contact_blocks_folding_link(tmp_path, show_viewer, self_contact):
    """Folding link 2 back onto base link 0 stops on contact under self_contact=True and penetrates under False."""
    robot = ET.Element("robot", name="fold3")
    for idx, box_xyz in enumerate(("0 0 0", "0 0 0", "0.3 0 0")):
        link = ET.SubElement(robot, "link", name=f"l{idx}")
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "origin", xyz=box_xyz, rpy="0 0 0")
        ET.SubElement(inertial, "mass", value="1.0")
        ET.SubElement(inertial, "inertia", ixx="1e-3", iyy="1e-3", izz="1e-3", ixy="0", ixz="0", iyz="0")
        collision = ET.SubElement(link, "collision")
        ET.SubElement(collision, "origin", xyz=box_xyz, rpy="0 0 0")
        ET.SubElement(ET.SubElement(collision, "geometry"), "box", size="0.1 0.1 0.1")
        if idx > 0:
            joint = ET.SubElement(robot, "joint", name=f"j{idx}", type="revolute")
            ET.SubElement(joint, "origin", xyz="0.15 0 0", rpy="0 0 0")
            ET.SubElement(joint, "axis", xyz="0 1 0")
            ET.SubElement(joint, "limit", lower="-3.5", upper="3.5", effort="100", velocity="10")
            ET.SubElement(joint, "parent", link=f"l{idx - 1}")
            ET.SubElement(joint, "child", link=f"l{idx}")
    urdf_path = tmp_path / "fold3.urdf"
    ET.ElementTree(robot).write(urdf_path)

    scene = _mochi_scene(show_viewer, 0.01, gravity=(0.0, 0.0, 0.0), n_newton_iterations=8)
    chain = scene.add_entity(
        gs.morphs.URDF(file=str(urdf_path), pos=(0.0, 0.0, 1.0), fixed=True),
        material=mochi_materials.Rigid(self_contact=self_contact, penalty_coefficient=1e7),
    )
    scene.build()
    # Joint 1 stays at 0; joint 2 is driven to pi so l2's box (0.3 m from j2) swings directly onto l0's box at x=0.
    chain.set_dofs_kp([200.0, 50.0])
    chain.set_dofs_kv([20.0, 5.0])
    chain.control_dofs_position([0.0, math.pi])
    for _ in range(150):
        scene.step()
    q2 = float(tensor_to_array(chain.get_dofs_position())[1])
    if self_contact:
        # The two 0.1 m cubes meet ~0.33 rad before pi.
        assert q2 < math.pi - 0.25
    else:
        assert abs(q2 - math.pi) < 0.05


@pytest.mark.precision("64")
def test_armature_convergence_weights_scale_by_link_fraction(pendulum_urdf_path, show_viewer):
    """Joint armature D scales the DOF convergence weight by g^2 = (M_ii / (M_ii + D))^2 (SuperDex v1.2.0)."""
    dt = 0.005
    gravity = 10.0
    armature = 10.0
    scene = _mochi_scene(
        show_viewer,
        dt,
        gravity=(0.0, 0.0, -gravity),
        integrator="bdf2",
        linesearch_type="wolfe_strong",
        n_linesearch_iterations=8,
        newton_rel_tol=0.0,
        n_newton_iterations=8,
    )
    pend_zero = scene.add_entity(
        gs.morphs.URDF(file=pendulum_urdf_path, pos=(0.0, 0.0, 2.0), fixed=True, default_armature=0.0),
        material=mochi_materials.Rigid(),
    )
    pend_arm = scene.add_entity(
        gs.morphs.URDF(file=pendulum_urdf_path, pos=(2.0, 0.0, 2.0), fixed=True, default_armature=armature),
        material=mochi_materials.Rigid(),
    )
    scene.build()
    pend_zero.set_dofs_position([0.1])
    pend_arm.set_dofs_position([0.1])
    scene.step()

    conv_w = scene.mochi_solver.mochi_state.conv_w.to_numpy()[:, 0]
    m_ii = 1.0 + 1e-6  # m * L^2 + I_xx about pivot
    expected_g = m_ii / (m_ii + armature)
    assert_allclose(conv_w[1] / conv_w[0], expected_g**2, rtol=1e-6, atol=0.0)
    # High-armature pendulum converges cleanly with the expected slowed oscillation period.
    info = scene.mochi_solver.get_convergence_info()
    assert int(info["status"][0]) == 1
    period = 2.0 * math.pi * math.sqrt((1.0 + armature) / gravity)
    angles = [float(tensor_to_array(pend_arm.get_dofs_position())[0])]
    for _ in range(round(0.6 * period / dt)):
        scene.step()
        angles.append(float(tensor_to_array(pend_arm.get_dofs_position())[0]))
    crossings = np.flatnonzero(np.diff(np.sign(angles)))
    assert len(crossings) >= 1
    # First zero crossing occurs at T / 4.
    assert_allclose((crossings[0] + 1) * dt, 0.25 * period, rtol=0.03, atol=dt)


def _prismatic_urdf(tmp_path):
    path = tmp_path / "prismatic.urdf"
    path.write_text(
        """<robot name="slider">
  <link name="base"/>
  <link name="mass">
    <inertial>
      <origin xyz="0 0 0"/>
      <mass value="2.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
    <collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>
  </link>
  <joint name="slide" type="prismatic">
    <parent link="base"/>
    <child link="mass"/>
    <axis xyz="1 0 0"/>
    <limit lower="-5.0" upper="5.0" effort="100.0" velocity="10.0"/>
  </joint>
</robot>
"""
    )
    return str(path)


def _spherical_mjcf(tmp_path):
    path = tmp_path / "ball_joint.xml"
    path.write_text(
        """<mujoco model="ball">
  <worldbody>
    <body name="pendulum" pos="0 0 1">
      <joint name="ball" type="ball"/>
      <inertial pos="0 0 -0.5" mass="1.0" diaginertia="0.05 0.05 0.05"/>
      <geom type="sphere" pos="0 0 -0.5" size="0.05"/>
    </body>
  </worldbody>
</mujoco>
"""
    )
    return str(path)


@pytest.mark.precision("64")
def test_joint_dry_friction_stiction_breakaway_and_radial_return(pendulum_urdf_path, tmp_path, show_viewer):
    """Elasto-plastic dry joint friction on revolute and prismatic joints: holds sub-threshold loads without creep,
    breaks away cleanly above frictionloss, advances the anchor by radial return, matches across
    pipeline/monolith/graph, and preserves preload across SolverCheckpoint restore.
    """
    dt = 0.005
    tau_f = 4.0
    presliding = 1e-4

    # 1) Revolute joint (zero gravity so only applied torque and dry friction act; I = m L^2 = 1.0 kg m^2).
    def run_revolute(step_kernel):
        scene = _mochi_scene(
            show_viewer,
            dt,
            gravity=(0.0, 0.0, 0.0),
            integrator="bdf2",
            linesearch_type="wolfe_strong",
            n_linesearch_iterations=8,
            newton_rel_tol=0.0,
            n_newton_iterations=8,
            joint_friction_presliding_displacement=presliding,
            step_kernel=step_kernel,
            use_sleeping=False,
        )
        pend = scene.add_entity(
            gs.morphs.URDF(file=pendulum_urdf_path, pos=(0.0, 0.0, 2.0), fixed=True, default_armature=0.0),
            material=mochi_materials.Rigid(),
        )
        scene.build()
        pend.set_dofs_frictionloss([tau_f])

        # Phase A: sub-threshold torque (0.5 * tau_f) -> holds at exact analytical presliding equilibrium with zero creep.
        pend.control_dofs_force([0.5 * tau_f])
        for _ in range(80):
            scene.step()
        q_a_mid = float(tensor_to_array(pend.get_dofs_position())[0])
        for _ in range(60):
            scene.step()
        q_a_end = float(tensor_to_array(pend.get_dofs_position())[0])

        # Phase B: super-threshold torque (2.0 * tau_f) -> breaks away at a = (2 tau_f - tau_f) / I.
        pend.control_dofs_force([2.0 * tau_f])
        for _ in range(10):
            scene.step()
        v_b0 = float(tensor_to_array(pend.get_dofs_velocity())[0])
        for _ in range(40):
            scene.step()
        v_b1 = float(tensor_to_array(pend.get_dofs_velocity())[0])
        q_b_end = float(tensor_to_array(pend.get_dofs_position())[0])

        # Phase C: release torque, wait for dry friction to stop the pendulum, then hold against reverse sub-threshold.
        pend.control_dofs_force([0.0])
        for _ in range(120):
            scene.step()
        q_c_rest = float(tensor_to_array(pend.get_dofs_position())[0])
        pend.control_dofs_force([-0.5 * tau_f])
        for _ in range(60):
            scene.step()
        q_c_hold = float(tensor_to_array(pend.get_dofs_position())[0])
        scene.destroy()
        return q_a_mid, q_a_end, (v_b1 - v_b0) / (40 * dt), q_b_end, q_c_rest, q_c_hold

    res = {sk: run_revolute(sk) for sk in ("pipeline", "monolith", "graph")}
    q_a_mid, q_a_end, accel_b, q_b_end, q_c_rest, q_c_hold = res["pipeline"]
    q_eq = presliding * (1.0 - np.sqrt(0.5))
    assert_allclose(q_a_end, q_eq, atol=1e-7, rtol=0.0)
    assert abs(q_a_end - q_a_mid) < 1e-8
    assert_allclose(accel_b, tau_f / 1.0, rtol=0.02, atol=0.05)
    assert q_b_end > 0.1
    # After stopping at q_c_rest, reverse sub-threshold torque moves at most ~2 * presliding and holds.
    assert abs(q_c_hold - q_c_rest) < 2.5 * presliding
    assert_allclose(res["monolith"], res["pipeline"], atol=1e-11, rtol=0.0)
    assert_allclose(res["graph"], res["pipeline"], atol=1e-11, rtol=0.0)

    # 2) Prismatic joint + SolverCheckpoint continuity under active joint friction preload.
    scene = _mochi_scene(
        show_viewer,
        dt,
        gravity=(0.0, 0.0, 0.0),
        integrator="bdf2",
        linesearch_type="wolfe_strong",
        n_linesearch_iterations=8,
        newton_rel_tol=0.0,
        n_newton_iterations=8,
        joint_friction_presliding_displacement=presliding,
    )
    slider = scene.add_entity(
        gs.morphs.URDF(file=_prismatic_urdf(tmp_path), fixed=True, default_armature=0.0),
        material=mochi_materials.Rigid(),
    )
    scene.build(n_envs=2)
    slider.set_dofs_frictionloss([6.0])
    slider.control_dofs_force([[10.0], [3.0]])
    for _ in range(20):
        scene.step()
    ckpt = scene.mochi_solver.get_state()
    for _ in range(20):
        scene.step()
    q_expected = tensor_to_array(slider.get_dofs_position()).copy()
    # Env 0 (10 N > 6 N) slid substantially; env 1 (3 N < 6 N) stuck within presliding.
    assert q_expected[0, 0] > 0.03
    assert 0.0 < q_expected[1, 0] < presliding
    scene.mochi_solver.set_state(ckpt)
    for _ in range(20):
        scene.step()
    assert_allclose(tensor_to_array(slider.get_dofs_position()), q_expected, atol=0.0, rtol=0.0)
    scene.destroy()


@pytest.mark.precision("64")
def test_spherical_joint_dry_friction_and_validation(tmp_path, show_viewer):
    """Elasto-plastic dry friction on a 3-DOF spherical joint holds sub-threshold 3D torque, breaks away above
    frictionloss, matches between ldlt and pcg (3x3 rotational Hessian block), and rejects invalid frictionloss.
    """
    dt = 0.005
    tau_f = 2.0
    presliding = 1e-4
    mjcf_path = _spherical_mjcf(tmp_path)

    def run_ball(linear_solver, step_kernel):
        scene = _mochi_scene(
            show_viewer,
            dt,
            gravity=(0.0, 0.0, 0.0),
            linesearch_type="wolfe_strong",
            n_linesearch_iterations=8,
            newton_rel_tol=0.0,
            n_newton_iterations=8,
            linear_solver=linear_solver,
            linear_tolerance_strategy="constant",
            pcg_rel_tol=1e-10,
            pcg_abs_tol=1e-12,
            joint_friction_presliding_displacement=presliding,
            step_kernel=step_kernel,
        )
        ball = scene.add_entity(gs.morphs.MJCF(file=mjcf_path), material=mochi_materials.Rigid())
        scene.build()
        ball.set_dofs_frictionloss([tau_f, tau_f, tau_f])
        # Sub-threshold off-axis torque: |tau| = 1.0 < 2.0 -> holds within presliding.
        ball.control_dofs_force([0.6, 0.8, 0.0])
        for _ in range(40):
            scene.step()
        q_hold = tensor_to_array(ball.get_qpos()).copy()
        # Super-threshold off-axis torque: |tau| = 4.0 > 2.0 -> rotates freely.
        ball.control_dofs_force([2.4, 3.2, 0.0])
        for _ in range(40):
            scene.step()
        q_slide = tensor_to_array(ball.get_qpos()).copy()
        vel_slide = tensor_to_array(ball.get_dofs_velocity()).copy()
        scene.destroy()
        return q_hold, q_slide, vel_slide

    q_hold_ldlt, q_slide_ldlt, vel_ldlt = run_ball("ldlt", "pipeline")
    q_hold_pcg, q_slide_pcg, vel_pcg = run_ball("pcg", "pipeline")
    _q_hold_mono, q_slide_mono, _ = run_ball("ldlt", "monolith")
    _q_hold_graph, q_slide_graph, _ = run_ball("ldlt", "graph")

    # Sub-threshold angle from identity <= presliding.
    angle_hold = 2.0 * np.arccos(np.clip(abs(q_hold_ldlt[0]), 0.0, 1.0))
    assert 0.0 < angle_hold < presliding
    # Super-threshold rotated substantially and built angular velocity along (0.6, 0.8, 0).
    angle_slide = 2.0 * np.arccos(np.clip(abs(q_slide_ldlt[0]), 0.0, 1.0))
    assert angle_slide > 0.05
    assert np.linalg.norm(vel_ldlt) > 0.5
    assert_allclose(q_hold_pcg, q_hold_ldlt, atol=1e-9, rtol=0.0)
    assert_allclose(q_slide_pcg, q_slide_ldlt, atol=1e-7, rtol=0.0)
    assert_allclose(vel_pcg, vel_ldlt, atol=1e-7, rtol=0.0)
    assert_allclose(q_slide_mono, q_slide_ldlt, atol=1e-12, rtol=0.0)
    assert_allclose(q_slide_graph, q_slide_ldlt, atol=1e-12, rtol=0.0)

    # Validation: reject nonzero frictionloss on FREE joints, negative/NaN values, and non-isotropic spherical friction,
    # and handle duplicate DOF/env indices cleanly under batch_dofs_info=True without indexing -1 into another joint.
    scene = _mochi_scene(show_viewer, dt, batch_dofs_info=True)
    slider = scene.add_entity(
        gs.morphs.URDF(file=_prismatic_urdf(tmp_path), fixed=True, default_armature=0.0),
        material=mochi_materials.Rigid(),
    )
    ball = scene.add_entity(gs.morphs.MJCF(file=mjcf_path), material=mochi_materials.Rigid())
    free_box = scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1)), material=mochi_materials.Rigid())
    scene.build(n_envs=2)
    # Duplicate DOF and env indices: last value wins, and dropped -1 slots must not index into free_box's last DOF.
    scene.mochi_solver.set_dofs_frictionloss(
        [[1.0, 2.0], [3.0, 4.0]],
        dofs_idx=[slider.dof_start, slider.dof_start],
        envs_idx=[0, 0],
    )
    assert_allclose(slider.get_dofs_frictionloss(), [[4.0], [0.0]], atol=0.0, rtol=1e-12)
    with pytest.raises(gs.GenesisException, match="FREE"):
        free_box.set_dofs_frictionloss(np.ones((2, 6)))
    with pytest.raises(gs.GenesisException, match="non-negative"):
        ball.set_dofs_frictionloss([[-0.1, -0.1, -0.1], [0.0, 0.0, 0.0]])
    with pytest.raises(gs.GenesisException, match="finite"):
        ball.set_dofs_frictionloss([[np.nan, np.nan, np.nan], [0.0, 0.0, 0.0]])
    with pytest.raises(gs.GenesisException, match="SPHERICAL"):
        ball.set_dofs_frictionloss([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0]])
    scene.destroy()
