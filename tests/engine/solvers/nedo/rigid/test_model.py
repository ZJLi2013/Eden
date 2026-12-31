"""The host model of the NeDO bodies (``eden.engine.solvers.nedo.rigid.model``): the six rigid examples of newton-neural
PR 8, built from Genesis morphs and MJCF in a real scene, against the arrays Newton's builder and SolverVBD recorded
(``model.pt`` of task S3.0), and what a NeDO body refuses.

The recordings do not ship with Eden; the comparisons skip unless ``NEDO_PROGRESS`` (or ``NEDO_RECORDINGS``) names
them.
"""

import math

import genesis as gs
import numpy as np
import pytest
import torch
import trimesh

from eden.engine.solvers.nedo import NedoColliderContact, NedoOptions, create_nedo_scene
from eden.engine.solvers.nedo.materials import NedoRigid
from eden.engine.solvers.nedo.network import NetworkTopology
from eden.engine.solvers.nedo.rigid.model import (
    JOINT_BALL,
    JOINT_FIXED,
    JOINT_FREE,
    JOINT_PRISMATIC,
    JOINT_REVOLUTE,
    JOINT_ROWS_OF_TYPE,
)
from tests.engine.solvers.nedo.free_fall import NedoFreeFallStepper
from tests.engine.solvers.nedo.rigid.examples import (
    RIGID_EXAMPLES,
    build_rigid_example,
    load_rigid_recording,
    xyzw_to_wxyz_pose,
    xyzw_to_wxyz_quat,
)

#: Relative tolerance of the float arrays, against the largest magnitude of each recorded array.
RTOL = 1.0e-6


pytestmark = pytest.mark.usefixtures("genesis_on_cpu")


def _relative_error(mine, recorded) -> float:
    mine, recorded = np.asarray(mine, dtype=np.float64), np.asarray(recorded, dtype=np.float64)
    assert mine.shape == recorded.shape, f"shape {mine.shape} against the recorded {recorded.shape}"
    if mine.size == 0:
        return 0.0
    return float(np.abs(mine - recorded).max() / max(np.abs(recorded).max(), 1e-30))


#: The float arrays of the recorded model and solver compared within RTOL, and the index arrays compared exactly.
FLOAT_ARRAYS = (
    "model/body_q",
    "model/body_qd",
    "model/body_com",
    "model/body_mass",
    "model/body_inv_mass",
    "model/body_inertia",
    "model/body_inv_inertia",
    "model/joint_X_p",
    "model/joint_X_c",
    "model/joint_axis",
    "model/joint_target_ke",
    "model/joint_target_kd",
    "model/joint_target_q",
    "model/joint_target_qd",
    "model/joint_limit_lower",
    "model/joint_limit_upper",
    "model/joint_limit_ke",
    "model/joint_limit_kd",
    "model/shape_transform",
    "model/shape_scale",
    "model/shape_margin",
    "model/shape_gap",
    "model/shape_material_ke",
    "model/shape_material_kd",
    "model/shape_material_mu",
    "model/shape_collision_radius",
    "solver/body_inv_mass_effective",
    "solver/body_inv_inertia_effective",
    "solver/joint_rest_angle",
)
INDEX_ARRAYS = (
    "model/body_flags",
    "model/joint_type",
    "model/joint_parent",
    "model/joint_child",
    "model/joint_q_start",
    "model/joint_qd_start",
    "model/joint_dof_dim",
    "model/joint_enabled",
    "model/joint_articulation",
    "model/shape_type",
    "model/shape_body",
    "model/shape_contact_pairs",
    "solver/joint_constraint_start",
    "solver/joint_constraint_dim",
)


@pytest.fixture(scope="module", params=RIGID_EXAMPLES)
def example(request, tmp_path_factory):
    """A rigid example built in a Genesis scene, with its recording."""
    recorded = load_rigid_recording(request.param)
    scene, entities, _ = build_rigid_example(
        request.param, tmp_path_factory.mktemp(request.param), stepper=NedoFreeFallStepper()
    )
    yield request.param, scene, entities, recorded
    scene.destroy()


POSE_KEYS = {"model/body_q", "model/joint_X_p", "model/joint_X_c", "model/shape_transform"}


def _recorded_float(recorded: dict, key: str) -> np.ndarray:
    arr = recorded[key].numpy()
    if key in POSE_KEYS:
        return xyzw_to_wxyz_pose(arr)
    if key == "model/joint_target_q":
        out = arr.copy()
        jtype = recorded["model/joint_type"].numpy()
        q_start = recorded["model/joint_q_start"].numpy()
        for j, t in enumerate(jtype):
            s = int(q_start[j])
            if int(t) == JOINT_FREE:
                out[s : s + 7] = xyzw_to_wxyz_pose(out[s : s + 7])
            elif int(t) == JOINT_BALL:
                out[s : s + 4] = xyzw_to_wxyz_quat(out[s : s + 4])
        return out
    return arr


def test_the_model_arrays_equal_newtons(example):
    _, scene, _, recorded = example
    model = scene.nedo_solver.rigid_model
    errors = {
        key: _relative_error(getattr(model, key.split("/")[1]), _recorded_float(recorded, key)) for key in FLOAT_ARRAYS
    }
    assert max(errors.values()) <= RTOL, {key: error for key, error in errors.items() if error > RTOL}
    for key in INDEX_ARRAYS:
        np.testing.assert_array_equal(
            np.asarray(getattr(model, key.split("/")[1]), dtype=np.int64), recorded[key].numpy().astype(np.int64), key
        )


def test_the_joint_rows_take_the_penalties_newtons_solver_gives_them(example):
    """SolverVBD's ``joint_material_k``: the linear and angular rows ``rigid_joint_*_ke``, and the drive-and-limit row
    of a one-DOF joint ``max(target_ke, limit_ke)`` of its DOF.
    """
    _, scene, _, recorded = example
    model = scene.nedo_solver.rigid_model
    linear_ke = float(recorded["solver/rigid_joint_linear_ke"])
    angular_ke = float(recorded["solver/rigid_joint_angular_ke"])
    target_ke, limit_ke = recorded["model/joint_target_ke"].numpy(), recorded["model/joint_limit_ke"].numpy()
    expected = []
    for joint_type, qd_start in zip(recorded["model/joint_type"].numpy(), recorded["model/joint_qd_start"].numpy()):
        rows = [linear_ke, angular_ke, max(target_ke[qd_start], limit_ke[qd_start]) if qd_start < len(target_ke) else 0]
        expected.extend(rows[: JOINT_ROWS_OF_TYPE[int(joint_type)]])
    np.testing.assert_array_equal(model.joint_material_k, np.asarray(expected, dtype=np.float32))
    np.testing.assert_array_equal(np.diff(model.joint_constraint_start), model.joint_constraint_dim[:-1])


def test_the_graph_and_the_objects_equal_nedo_rigids(example):
    _, scene, _, recorded = example
    model = scene.nedo_solver.rigid_model
    np.testing.assert_array_equal(model.body_object, recorded["rnedo/body_object"].numpy())
    topology = NetworkTopology.from_pairs(model.graph_pairs, model.body_count, model.body_group)
    np.testing.assert_array_equal(topology.source, recorded["rnedo/graph_source"].numpy())
    np.testing.assert_array_equal(topology.row_ptr, recorded["rnedo/graph_row_ptr"].numpy())
    np.testing.assert_array_equal(topology.group, recorded["rnedo/graph_group"].numpy())
    np.testing.assert_array_equal(topology.inv_degree[:, None], recorded["rnedo/graph_inv_degree"].numpy())
    np.testing.assert_array_equal(model.body_free, recorded["rnedo/graph_free"].numpy())


def test_the_solver_arrays_hold_the_model(example):
    _, scene, entities, _ = example
    solver = scene.nedo_solver
    model = solver.rigid_model
    info, bodies = solver.nedo_rigid_info, solver.nedo_bodies
    np.testing.assert_array_equal(info.bodies.q_rest.to_numpy(), model.body_q)
    np.testing.assert_array_equal(bodies.q.to_numpy()[:, 0], model.body_q)
    np.testing.assert_array_equal(bodies.q_prev.to_numpy()[:, 0], model.body_q)
    np.testing.assert_array_equal(info.joints.X_p.to_numpy(), model.joint_X_p)
    np.testing.assert_array_equal(
        info.shapes.pair.to_numpy()[: len(model.shape_contact_pairs)], model.shape_contact_pairs
    )
    np.testing.assert_array_equal(bodies.adaptive_scale.to_numpy(), np.ones((model.body_count, 1), dtype=np.float32))
    # The entity reads its bodies back in Genesis' convention, quaternions wxyz
    rigid = [entity for entity in entities if hasattr(entity, "get_links_quat")]
    pos = np.concatenate([entity.get_links_pos().numpy() for entity in rigid])
    quat = np.concatenate([entity.get_links_quat().numpy() for entity in rigid])
    np.testing.assert_array_equal(pos, model.body_q[:, :3])
    np.testing.assert_array_equal(quat, model.body_q[:, 3:])


# ---------------------------------------------------------------------------------------------------------------------
# Frames and joints a primitive example does not reach
# ---------------------------------------------------------------------------------------------------------------------


def _scene():
    scene = create_nedo_scene(sim_options=gs.options.SimOptions(dt=0.01), show_viewer=False)
    scene.nedo_solver.set_stepper(NedoFreeFallStepper())
    return scene


def _mjcf(tmp_path, body: str, name: str = "asset") -> str:
    path = tmp_path / f"{name}.xml"
    path.write_text(f'<mujoco model="{name}"><compiler angle="radian"/><worldbody>{body}</worldbody></mujoco>')
    return str(path)


def test_a_free_body_keeps_the_frame_its_asset_authors_not_its_centre_of_mass(tmp_path):
    """Genesis moves an aligned free body's frame onto its centre of mass and principal axes; a NeDO body keeps the
    authored frame, its centre of mass and inertia stated in it, as Newton's builder does.
    """
    turn = (math.cos(0.3), 0.0, 0.0, math.sin(0.3))
    file = _mjcf(
        tmp_path,
        '<body name="b" pos="0.1 0.2 0.5"><freejoint/>'
        f'<geom type="box" size="0.1 0.05 0.02" pos="0.03 0 0" quat="{" ".join(map(str, turn))}" density="1000"/>'
        "</body>",
    )
    scene = _scene()
    body = scene.add_entity(gs.morphs.MJCF(file=file), material=NedoRigid())
    scene.build()
    model = scene.nedo_solver.rigid_model
    np.testing.assert_allclose(model.body_q[0], [0.1, 0.2, 0.5, 1.0, 0.0, 0.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(model.body_com[0], [0.03, 0.0, 0.0], atol=1e-7)
    mass = 1000.0 * 0.2 * 0.1 * 0.04
    principal = mass / 12.0 * np.diag([0.1**2 + 0.04**2, 0.2**2 + 0.04**2, 0.2**2 + 0.1**2])
    rot = np.array([[math.cos(0.6), -math.sin(0.6), 0.0], [math.sin(0.6), math.cos(0.6), 0.0], [0.0, 0.0, 1.0]])
    assert _relative_error(model.body_inertia[0], rot @ principal @ rot.T) <= RTOL
    np.testing.assert_allclose(model.shape_transform[0, :3], [0.03, 0.0, 0.0], atol=1e-7)
    assert model.joint_type[0] == JOINT_FREE
    np.testing.assert_allclose(body.get_links_pos().numpy(), [[0.1, 0.2, 0.5]], atol=1e-7)


def test_unnamed_links_exclude_only_their_actual_parent(tmp_path):
    link = '<body pos="0 0 .09"><joint type="hinge"/><geom type="box" size=".05 .05 .05"/>'
    scene = _scene()
    scene.add_entity(gs.morphs.MJCF(file=_mjcf(tmp_path, link * 3 + "</body>" * 3)), material=NedoRigid())
    scene.build()
    try:
        np.testing.assert_array_equal(scene.nedo_solver.rigid_model.shape_contact_pairs, [[0, 2]])
    finally:
        scene.destroy()


def test_mjcf_exclusions_cover_all_geoms_and_stay_within_the_entity(tmp_path):
    file = tmp_path / "excluded.xml"
    file.write_text(
        """<mujoco><worldbody>
        <body name="base"><geom type="box" size=".1 .1 .1"/></body>
        <body name="left"><joint type="slide" axis="1 0 0"/>
            <geom type="box" size=".05 .05 .05"/><geom type="box" size=".02 .02 .02" pos="0 .1 0"/>
        </body>
        <body name="right"><joint type="slide" axis="1 0 0"/><geom type="box" size=".05 .05 .05"/></body>
        </worldbody><contact>
        <exclude body1="right" body2="left"/><exclude body1="base" body2="right"/>
        </contact></mujoco>"""
    )
    scene = _scene()
    for name in ("a", "b"):
        scene.add_entity(gs.morphs.MJCF(file=str(file)), material=NedoRigid(), name=name)
    scene.build()
    try:
        model = scene.nedo_solver.rigid_model
        np.testing.assert_array_equal(model.shape_body, [-1, 0, 0, 1, -1, 2, 2, 3])
        pairs = set(map(tuple, model.shape_contact_pairs))
        for base in (0, 4):
            assert all((base + i, base + 3) not in pairs for i in range(3))
            assert (base, base + 1) in pairs
        assert {(0, 7), (1, 7), (2, 7), (3, 4), (3, 5), (3, 6)} <= pairs
    finally:
        scene.destroy()


def test_hinges_slides_balls_and_welds_take_newtons_joint_layout(tmp_path):
    file = _mjcf(
        tmp_path,
        '<body name="a" pos="0 0 1"><joint type="hinge" axis="0 0 2"/><geom type="sphere" size="0.05"/>'
        '<body name="b" pos="0.2 0 0"><joint type="slide" axis="1 0 0"/><geom type="sphere" size="0.05"/>'
        '<body name="c" pos="0.2 0 0"><joint type="ball"/><geom type="sphere" size="0.05"/>'
        '<body name="d" pos="0.2 0 0"><geom type="sphere" size="0.05"/></body></body></body></body>',
    )
    scene = _scene()
    scene.add_entity(gs.morphs.MJCF(file=file), material=NedoRigid())
    scene.build()
    model = scene.nedo_solver.rigid_model
    np.testing.assert_array_equal(model.joint_type, [JOINT_REVOLUTE, JOINT_PRISMATIC, JOINT_BALL, JOINT_FIXED])
    np.testing.assert_array_equal(model.joint_parent, [-1, 0, 1, 2])
    np.testing.assert_array_equal(model.joint_q_start, [0, 1, 2, 6, 6])
    np.testing.assert_array_equal(model.joint_qd_start, [0, 1, 2, 5, 5])
    np.testing.assert_array_equal(model.joint_constraint_dim, [3, 3, 1, 2])
    np.testing.assert_allclose(model.joint_axis[:2], [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    np.testing.assert_array_equal(model.joint_target_q, [0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    # A welded child is still a body: the joint keeps it in place, and the world is the parent of the hinge
    np.testing.assert_allclose(model.joint_X_p[0], [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], atol=1e-7)
    np.testing.assert_array_equal(model.body_joint_ptr, [0, 2, 4, 6, 7])
    np.testing.assert_array_equal(model.body_joint_entry, [0, 3, 2, 5, 4, 7, 6])


def test_a_hinge_reference_is_its_rest_angle_and_the_unwrap_starts_there_at_build_and_reset(tmp_path):
    """A link authors its pose at the hinge's reference coordinate (MJCF `ref`). VBD keeps that as the DOF's rest angle
    and starts the unwrapped angle there (``joint_angle_prev = joint_rest_angle``), and the drive holds the authored
    pose. A per-env reset puts the angle back.
    """
    file = _mjcf(
        tmp_path,
        '<body name="arm" pos="0 0 1"><joint type="hinge" axis="0 1 0" ref="0.3" range="-1 1" limited="true"/>'
        '<geom type="box" size="0.1 0.02 0.02"/></body>',
    )
    scene = _scene()
    arm = scene.add_entity(gs.morphs.MJCF(file=file), material=NedoRigid())
    scene.build(n_envs=2)
    model = scene.nedo_solver.rigid_model
    np.testing.assert_array_equal(model.joint_rest_angle, np.float32([0.3]))
    np.testing.assert_array_equal(model.joint_target_q, np.float32([0.3]))
    # The limits stay in the asset's coordinates, which the rest angle turns the measured angle into
    np.testing.assert_array_equal(model.joint_limit_lower, np.float32([-1.0]))
    np.testing.assert_array_equal(model.joint_limit_upper, np.float32([1.0]))
    bodies = scene.nedo_solver.nedo_bodies
    np.testing.assert_array_equal(bodies.joint_angle_prev.to_numpy(), np.float32([[0.3, 0.3]]))
    torch.testing.assert_close(arm.get_dofs_position_target(), torch.full((2, 1), 0.3), rtol=0.0, atol=0.0)

    init = scene.get_state()
    bodies.joint_angle_prev.from_numpy(np.float32([[2.0, 2.5]]))
    scene.reset(init, envs_idx=[1])
    np.testing.assert_array_equal(bodies.joint_angle_prev.to_numpy(), np.float32([[2.0, 0.3]]))


def test_a_slide_with_a_reference_is_refused(tmp_path):
    file = _mjcf(
        tmp_path,
        '<body name="cart" pos="0 0 1"><joint name="rail" type="slide" axis="1 0 0" ref="0.05"/>'
        '<geom type="sphere" size="0.05"/></body>',
    )
    scene = _scene()
    with pytest.raises(gs.GenesisException, match=r"'cart'.*slide joint 'rail' has reference 0.05"):
        scene.add_entity(gs.morphs.MJCF(file=file), material=NedoRigid(), name="cart")


# ---------------------------------------------------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------------------------------------------------


def test_a_moving_rigid_solver_entity_is_refused_naming_it():
    scene = _scene()
    scene.add_entity(gs.morphs.Plane(), name="ground")
    scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.5)), material=NedoRigid(), name="nedo_box")
    scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.5, 0.0, 0.5)), name="genesis_box")
    with pytest.raises(gs.GenesisException, match=r"\['genesis_box'\] move.*NedoRigid"):
        scene.build()


def test_a_genesis_rigid_spec_given_the_nedo_rigid_material_is_refused():
    scene = _scene()
    with pytest.raises(gs.GenesisException, match="would make a RigidSolver entity"):
        scene.add_entity(spec=gs.entities.Rigid(morph=gs.morphs.Box(size=(0.1, 0.1, 0.1)), material=NedoRigid()))


def test_a_nedo_rigid_entity_with_no_moving_body_is_refused():
    scene = _scene()
    morph = gs.morphs.Box(size=(0.1, 0.1, 0.1), fixed=True)
    with pytest.raises(gs.GenesisException, match="no body that moves"):
        scene.add_entity(morph, material=NedoRigid(), name="welded")


def test_a_mesh_collision_geom_is_refused_naming_the_entity_and_the_link(tmp_path):
    trimesh.creation.box((0.1, 0.1, 0.1)).export(tmp_path / "cube.obj")
    file = tmp_path / "asset.xml"
    file.write_text(
        '<mujoco model="m"><asset><mesh name="cube" file="cube.obj"/></asset><worldbody>'
        '<body name="hull" pos="0 0 1"><freejoint/><geom type="mesh" mesh="cube"/></body></worldbody></mujoco>'
    )
    scene = _scene()
    with pytest.raises(gs.GenesisException, match=r"'meshy', link 'hull' has a geom of type MESH"):
        scene.add_entity(gs.morphs.MJCF(file=str(file)), material=NedoRigid(), name="meshy")


@pytest.mark.parametrize(
    ("drives", "reason"),
    [
        ('<position joint="j" kp="100"/><velocity joint="j" kv="1"/>', "multiple actuators"),
        ('<position joint="j" kp="100"/><velocity jointinparent="j" kv="1"/>', "multiple actuators"),
        ('<position jointinparent="j" kp="100"/>', "jointinparent"),
        ('<position joint="j" kp="100" timeconst=".1"/>', "internal dynamics"),
        (
            '<general joint="j" gaintype="affine" gainprm="100 10 0" biastype="affine" biasprm="0 -100 0"/>',
            "fixed gain",
        ),
        ('<general joint="j" gainprm="100" biastype="user" biasprm="0 -100 0"/>', "affine bias"),
    ],
)
def test_unsupported_mjcf_drives_are_refused(tmp_path, drives, reason):
    file = tmp_path / "drives.xml"
    file.write_text(
        '<mujoco><worldbody><body><joint name="j" type="hinge"/><geom size=".05"/></body></worldbody>'
        f"<actuator>{drives}</actuator></mujoco>"
    )
    with pytest.raises(gs.GenesisException, match=f"j.*{reason}"):
        _scene().add_entity(gs.morphs.MJCF(file=str(file)), material=NedoRigid())


def test_mjcf_spring_references_follow_joint_units_and_morph_scale(tmp_path):
    file = tmp_path / "springs.xml"
    file.write_text(
        """<mujoco><compiler angle="degree"/><worldbody>
        <body name="arm"><joint type="hinge" springref="30"/><geom size=".05"/>
            <body name="slider" pos="0 0 1"><joint type="slide" springref=".02"/><geom size=".05"/></body>
        </body></worldbody></mujoco>"""
    )
    scene = _scene()
    try:
        scene.add_entity(gs.morphs.MJCF(file=str(file), scale=2.0), material=NedoRigid())
        scene.build()
        np.testing.assert_allclose(scene.nedo_solver.nedo_rigid_info.joints.spring_ref.to_numpy(), [np.pi / 6, 0.04])
    finally:
        scene.destroy()


def test_a_drive_that_is_not_a_position_servo_is_refused(tmp_path):
    file = tmp_path / "motor.xml"
    file.write_text(
        '<mujoco model="m"><worldbody><body name="arm" pos="0 0 1"><joint name="j" type="hinge" axis="0 1 0"/>'
        '<geom type="box" size="0.1 0.02 0.02"/></body></worldbody>'
        '<actuator><motor joint="j" gear="1"/></actuator></mujoco>'
    )
    scene = _scene()
    with pytest.raises(gs.GenesisException, match="not a position servo"):
        scene.add_entity(gs.morphs.MJCF(file=str(file)), material=NedoRigid(), name="motor")


@pytest.mark.parametrize("kind", ["ball", "free"])
@pytest.mark.parametrize("gear", ["1 1 1 1 1 1", "0 1 0 0 0 0"])
def test_a_multi_axis_actuator_is_refused(tmp_path, kind, gear):
    file = tmp_path / "motor.xml"
    file.write_text(
        f'<mujoco><worldbody><body name="arm"><joint name="motorized" type="{kind}"/>'
        '<geom type="sphere" size=".05"/></body></worldbody>'
        f'<actuator><motor joint="motorized" gear="{gear}"/></actuator></mujoco>'
    )
    with pytest.raises(gs.GenesisException, match="motorized.*actuator.*hinges and slides"):
        _scene().add_entity(gs.morphs.MJCF(file=str(file)), material=NedoRigid())


@pytest.mark.parametrize(("kind", "term"), [("slide", "frictionloss"), ("ball", "damping")])
def test_unsupported_passive_terms_name_the_joint(tmp_path, kind, term):
    file = _mjcf(tmp_path, f'<body><joint name="j" type="{kind}" {term}="1"/><geom size=".05"/></body>')
    with pytest.raises(gs.GenesisException, match=f"joint 'j'.*{term}"):
        _scene().add_entity(gs.morphs.MJCF(file=file), material=NedoRigid())


def test_the_joint_penalties_scale_grouping_and_collider_gap_come_from_the_options(tmp_path):
    scene = create_nedo_scene(
        nedo_options=NedoOptions(
            rigid_joint_linear_ke=2.0e5,
            rigid_joint_angular_ke=3.0e5,
            rigid_joint_linear_kd=1.0,
            rigid_joint_angular_kd=2.0,
            rigid_scale_by="articulation",
            collider_contact=NedoColliderContact(gap=0.05),
        ),
        sim_options=gs.options.SimOptions(dt=0.01),
        show_viewer=False,
    )
    scene.nedo_solver.set_stepper(NedoFreeFallStepper())
    scene.add_entity(gs.morphs.Plane(), name="ground")
    scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.5)), material=NedoRigid())
    hinge = '<body name="arm" pos="0.5 0 1"><joint type="hinge" axis="0 1 0"/><geom type="sphere" size="0.05"/></body>'
    scene.add_entity(gs.morphs.MJCF(file=_mjcf(tmp_path, hinge)), material=NedoRigid())
    scene.build()
    model = scene.nedo_solver.rigid_model
    # The free box holds no joint row; the hinge its linear, angular and limit rows (limit_ke 1e4, no drive)
    np.testing.assert_array_equal(model.joint_material_k, np.float32([2.0e5, 3.0e5, 1.0e4]))
    np.testing.assert_array_equal(model.joint_penalty_kd, np.float32([1.0, 2.0, 0.0]))
    # Two objects, each its own group under "articulation"
    assert model.group_count == 2
    np.testing.assert_array_equal(model.body_group, [0, 1])
    np.testing.assert_array_equal(model.shape_gap, np.float32([0.05, 0.1, 0.1]))


def test_the_rigid_options_refuse_what_newton_does_not_take():
    with pytest.raises(gs.GenesisException):
        NedoOptions(rigid_joint_linear_ke=0.0)
    with pytest.raises(gs.GenesisException):
        NedoOptions(rigid_joint_angular_kd=-1.0)
    with pytest.raises(gs.GenesisException):
        NedoOptions(rigid_scale_by="object")
