"""Native Genesis rigid coupling, with a control run under identical external loads."""

import genesis as gs
import pytest
import torch

from eden.engine.solvers.aero import AeroOptions
from eden.engine.solvers.aero.rigid import RigidAero, SharedRigidAero
from examples.recipes.physics.aero_rigid import CASES, DT, model


@pytest.mark.parametrize("case", CASES)
def test_rigid_feedback(tmp_path, case):
    xml, points, normals, _ = model(case)
    path = tmp_path / "test.xml"
    path.write_text(xml)
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0, 0, -9.81 if case == "plate" else 0)),
        show_viewer=False,
    )
    body = scene.add_entity(gs.morphs.MJCF(file=str(path), default_armature=0.0, align=False))
    imu = scene.add_sensor(body.get_link("body"), gs.sensors.IMU(history_length=2)) if case == "card" else None
    scene.build(n_envs=2)
    try:
        opts = AeroOptions(
            resolution=(24, 24, 32), spacing=0.015, origin=(-0.18, -0.18, -0.24), iterations=80, tolerance=1e-5
        )
        link = body.get_link("body")
        aero = RigidAero(scene, link, points, normals, opts)
        u = aero.grid.velocity
        if case == "turbine":
            u[0, 0].fill_(2.5)
        if case == "plate":
            with pytest.raises(ValueError, match="nonzero"):
                RigidAero(scene, link, points, 0 * normals, opts)

        def drive():
            if case == "card":
                v = torch.zeros_like(body.get_dofs_velocity())
                v[0, 4] = 12
                body.set_dofs_velocity(v)
            elif case == "piston":
                body.control_dofs_force(u.new_tensor([[0.2], [0.0]]))

        drive()
        scene.step()
        control = body.get_dofs_velocity().clone()
        scene.reset()
        drive()
        air_before = u.clone()
        aero.step()
        velocity = body.get_dofs_velocity()
        assert aero.slip.abs().max() <= opts.tolerance
        # Bound the net face speed in units of float32 roundoff at the flow scale.
        assert opts.spacing * aero.grid.divergence(u).abs().max() < 32 * torch.finfo(u.dtype).eps * u.abs().max()
        assert (u[0] - air_before[0]).abs().max() > 1e-4
        # Integrate the air reaction and compare to the native change in generalized momentum.
        impulse = aero.impulse.sum(1)
        torch.testing.assert_close(
            (u - air_before).sum((2, 3, 4)) * aero.grid.cell_mass, -impulse, rtol=1e-4, atol=1e-9
        )
        pos, _, _ = aero.boundary()
        torque = torch.linalg.cross(pos - link.get_pos(relative=False)[:, None, :], aero.impulse).sum(1)
        predicted = body.get_jacobian(link).mT @ torch.cat((impulse, torque), 1).unsqueeze(-1)
        measured = body.get_mass_mat() @ (velocity - control).unsqueeze(-1)
        torch.testing.assert_close(measured, predicted, atol=1e-9, rtol=1e-4)
        if case == "plate":
            assert control[0, 2] < velocity[0, 2] < 0
        elif case == "card":
            assert 0 < velocity[0, 4] < control[0, 4]
            history = imu.read_ground_truth().ang_vel[:, :, 1]
            torch.testing.assert_close(history[:, 0], velocity[:, 4])
            assert not history[:, 1].any()
        elif case == "turbine":
            assert velocity[0, 0] > control[0, 0] == 0
        else:
            assert 0 < velocity[0, 0] < control[0, 0]
        if case != "plate":
            assert not u[1].any() and not velocity[1].any()
        saved = u[0].clone()
        aero.reset([1])
        torch.testing.assert_close(u[0], saved)
        assert not u[1].any()
        aero.reset()
        assert not u.any() and not aero.impulse.any()
    finally:
        scene.destroy()


def test_rigid_aero_rejects_unbuilt_and_incompatible_scenes():
    opts = AeroOptions(resolution=(8, 8, 8), spacing=0.05)
    points = [[0.0, 0.0, 0.0]]
    normals = [[0.0, 0.0, 1.0]]

    unbuilt = gs.Scene(sim_options=gs.options.SimOptions(dt=DT, substeps=1), show_viewer=False)
    try:
        box = unbuilt.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.002)))
        with pytest.raises(ValueError, match="scene.build"):
            RigidAero(unbuilt, box.links[0], points, normals, opts)
    finally:
        unbuilt.destroy()

    mujoco_scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1),
        rigid_options=gs.options.RigidOptions(enable_mujoco_compatibility=True),
        show_viewer=False,
    )
    try:
        box = mujoco_scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.002)))
        mujoco_scene.build()
        with pytest.raises(ValueError, match="enable_mujoco_compatibility"):
            RigidAero(mujoco_scene, box.links[0], points, normals, opts)
    finally:
        mujoco_scene.destroy()

    grad_scene = gs.Scene(sim_options=gs.options.SimOptions(dt=DT, substeps=1, requires_grad=True), show_viewer=False)
    try:
        box = grad_scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.002)))
        grad_scene.build()
        with pytest.raises(ValueError, match="requires_grad"):
            RigidAero(grad_scene, box.links[0], points, normals, opts)
    finally:
        grad_scene.destroy()


def test_shared_rigid_aero_open_box_reset_and_out_of_bounds():
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0, 0, 0)), show_viewer=False)
    box = scene.add_entity(gs.morphs.Box(size=(0.04, 0.04, 0.004), pos=(0.1, 0.08, 0.06)))
    scene.build(n_envs=2)
    try:
        opts = AeroOptions(
            resolution=(10, 8, 6),
            spacing=0.02,
            origin=(0.0, 0.0, 0.0),
            boundaries=("inlet", "open", "wall", "wall", "wall", "wall"),
            inlet_velocity=(1.0, 0.0, 0.0),
            max_subcycles=1,
            check_interval=0,
        )
        aero = SharedRigidAero(scene, [(box.links[0], [[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]])], opts)
        init_u = aero.grid.velocity.clone()
        aero.step()
        assert (box.get_vel()[:, 0] > 0).all()
        assert aero.slip.abs().max() <= opts.tolerance
        after_u = aero.grid.velocity.clone()
        aero.reset(envs_idx=[0])
        torch.testing.assert_close(aero.grid.velocity[0], init_u[0], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(aero.grid.velocity[1], after_u[1])
        assert not aero.impulse[0].any() and aero.impulse[1].any()
        # Moving a rigid link outside the bounded box raises cleanly via the deferred check without mutating air.
        before_oob = aero.grid.velocity.clone()
        box.set_pos(before_oob.new_tensor([[2.0, 0.08, 0.06]]), envs_idx=[0])
        with pytest.raises(ValueError, match="inside"):
            aero.step()
        torch.testing.assert_close(aero.grid.velocity, before_oob)
    finally:
        scene.destroy()
