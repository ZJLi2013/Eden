"""Mochi shells and native rigid links in one Genesis simulator."""

import genesis as gs
import pytest
import torch

from eden.engine.solvers.aero.rigid import SharedRigidAero
from eden.engine.solvers.mochi import MochiOptions, create_mochi_scene
from examples.recipes.physics.aero_shared import DT, add_sheet, build, settings


def make_scene(substeps=1):
    return create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=substeps, gravity=(0.0, 0.0, 0.0)),
        mochi_options=MochiOptions(aero=settings(tolerance=1e-5)),
        show_viewer=False,
    )


def test_native_rigid_requires_explicit_opt_in():
    scene = make_scene()
    try:
        add_sheet(scene, "launch")
        scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.002)))
        with pytest.raises(ValueError, match="at least one"):
            scene.mochi_solver.bind_rigid_air([])
        with pytest.raises(gs.GenesisException, match="cannot run alongside"):
            scene.build()
    finally:
        scene.destroy()


def test_binding_requires_a_shell(tmp_path):
    scene = make_scene()
    try:
        with pytest.raises(ValueError, match="at least one Mochi shell"):
            build("launch", scene, tmp_path)
    finally:
        scene.destroy()


def test_aero_without_mochi_entities_raises():
    scene = make_scene()
    try:
        with pytest.raises(ValueError, match="at least one Mochi shell"):
            scene.build()
    finally:
        scene.destroy()


def test_bind_rigid_air_validates_surfaces_before_build():
    scene = make_scene()
    try:
        add_sheet(scene, "launch")
        fixed_box = scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.002), fixed=True))
        free_box = scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.002)))
        with pytest.raises(ValueError, match="moving link"):
            scene.mochi_solver.bind_rigid_air([(fixed_box.links[0], [[0, 0, 0]], [[0, 0, 1]])])
        with pytest.raises(ValueError, match="nonzero"):
            scene.mochi_solver.bind_rigid_air([(free_box.links[0], [[0, 0, 0]], [[0, 0, 0]])])
        with pytest.raises(ValueError, match="appears twice"):
            scene.mochi_solver.bind_rigid_air(
                [
                    (free_box.links[0], [[0, 0, 0]], [[0, 0, 1]]),
                    (free_box.links[0], [[0.01, 0, 0]], [[0, 0, 1]]),
                ]
            )
    finally:
        scene.destroy()


@pytest.mark.parametrize(
    "rigid_kwargs, match",
    [
        ({"use_hibernation": True}, "use_hibernation"),
        ({"enable_mujoco_compatibility": True}, "enable_mujoco_compatibility"),
    ],
)
def test_mixed_aero_rejects_incompatible_rigid_options(rigid_kwargs, match):
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0.0, 0.0, 0.0)),
        rigid_options=gs.options.RigidOptions(**rigid_kwargs),
        mochi_options=MochiOptions(aero=settings(tolerance=1e-5)),
        show_viewer=False,
    )
    try:
        add_sheet(scene, "launch")
        box = scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.002)))
        scene.mochi_solver.bind_rigid_air([(box.links[0], [[0, 0, 0]], [[0, 0, 1]])])
        with pytest.raises(ValueError, match=match):
            scene.build()
    finally:
        scene.destroy()


def test_bidirectional_exchange_and_restore(tmp_path):
    scene = make_scene()
    sheet = add_sheet(scene, "launch")
    (plate,), bindings, _ = build("launch", scene, tmp_path, batch=3)
    try:
        aero = scene.mochi_solver.aero
        u = aero.grid.velocity
        assert aero.rigid.grid is aero.grid
        with pytest.raises(ValueError, match="already owns"):
            SharedRigidAero(scene, bindings, settings())
        with pytest.raises(ValueError, match="before scene.build"):
            scene.mochi_solver.bind_rigid_air(bindings)
        # Shell alone moves in env 0. Plate alone moves in env 1. Env 2 is quiescent.
        sheet.set_velocity([[0.0, 0.0, 0.4]], envs_idx=[0])
        plate.set_dofs_velocity(u.new_tensor([[0.0, 0.0, -0.4, 0.0, 0.0, 0.0]]), envs_idx=[1])
        v0 = plate.get_dofs_velocity().clone()
        w0 = sheet.get_vertices_velocity().clone()
        scene.step()
        v = plate.get_dofs_velocity()
        w = sheet.get_vertices_velocity()
        assert v[0, 2] > 1e-4 and w[1, :, 2].mean() < -1e-4
        assert w[0, :, 2].mean() < 0.4 and v[1, 2] > -0.4
        assert not u[2].any() and not v[2].any()
        torch.testing.assert_close(plate.get_vel(), v[:, :3], atol=1e-6, rtol=1e-5)
        rigid_impulse = aero.rigid.impulse.sum(1)
        shell_impulse = aero.impulse.sum(1)
        torch.testing.assert_close((v - v0)[:, :3] * 0.0006, rigid_impulse, atol=1e-9, rtol=1e-4)
        torch.testing.assert_close(((w - w0) * aero.mass[None, :, None]).sum(1), shell_impulse, atol=1e-8, rtol=1e-4)
        torch.testing.assert_close(
            u.sum((2, 3, 4)) * aero.grid.cell_mass, -rigid_impulse - shell_impulse, atol=1e-9, rtol=1e-4
        )
        assert max(aero.slip.abs().max(), aero.rigid.slip.abs().max()) <= aero.grid.options.tolerance
        saved = scene.get_state()
        initial = [t.clone() for t in (u, aero.rigid.impulse, aero.impulse)]
        scene.step()
        expected = [t.clone() for t in (u, plate.get_dofs_velocity(), sheet.get_vertices_position())]
        scene.reset(state=saved, envs_idx=[0])
        for t, ref in zip((u, aero.rigid.impulse, aero.impulse), initial):
            torch.testing.assert_close(t[0], ref[0])
        torch.testing.assert_close(u[1], expected[0][1])
        scene.reset(state=saved)
        scene.step()
        for t, ref in zip((u, plate.get_dofs_velocity(), sheet.get_vertices_position()), expected):
            torch.testing.assert_close(t, ref, atol=1e-5, rtol=1e-4)
    finally:
        scene.destroy()


def test_robot_shell_and_plate(tmp_path):
    scene = make_scene(substeps=2)
    sheet = add_sheet(scene, "stack")
    (robot, plate), bindings, _ = build("stack", scene, tmp_path, batch=1)
    try:
        aero = scene.mochi_solver.aero
        robot.set_dofs_velocity(aero.grid.velocity.new_tensor([[-2.0, 0.5]]))
        scene.step()
        assert sheet.get_vertices_velocity().abs().max() > 1e-4
        assert plate.get_vel().abs().max() > 1e-5
        for link, _, _ in bindings:
            impulses = aero.rigid.impulse[:, aero.rigid.sample_slices[link.idx]]
            assert impulses.abs().max() > 0
            v = link.entity.get_dofs_velocity()
            j = link.entity.get_jacobian(link)
            torch.testing.assert_close(
                link.get_vel(relative=False), (j[:, :3] @ v.unsqueeze(-1)).squeeze(-1), atol=1e-5, rtol=1e-4
            )
        assert max(aero.slip.abs().max(), aero.rigid.slip.abs().max()) <= aero.grid.options.tolerance
    finally:
        scene.destroy()


def test_open_inlet_drives_both_solids(tmp_path):
    options = settings(tolerance=1e-5).model_copy(
        update={"boundaries": ("wall", "wall", "wall", "wall", "inlet", "open"), "inlet_velocity": (0, 0, 0.4)}
    )
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0.0, 0.0, 0.0)),
        mochi_options=MochiOptions(aero=options),
        show_viewer=False,
    )
    try:
        sheet = add_sheet(scene, "launch")
        (plate,), _, _ = build("launch", scene, tmp_path, batch=2)
        aero = scene.mochi_solver.aero
        initial = aero.grid.velocity.clone()
        scene.step()
        assert (sheet.get_vertices_velocity()[..., 2].mean(1) > 0).all()
        assert (plate.get_vel()[:, 2] > 0).all()
        assert max(aero.slip.abs().max(), aero.rigid.slip.abs().max()) < options.tolerance
        torch.testing.assert_close(aero.grid.velocity[:, 2, :, :, 0], initial[:, 2, :, :, 0])
        after = aero.grid.velocity.clone()
        scene.reset(envs_idx=[0])
        torch.testing.assert_close(aero.grid.velocity[0], initial[0])
        torch.testing.assert_close(aero.grid.velocity[1], after[1])
        before_oob = aero.grid.velocity.clone()
        sheet.set_position([[2.0, 0.0, 0.0]], envs_idx=[0])
        with pytest.raises(ValueError, match="inside"):
            scene.step()
        torch.testing.assert_close(aero.grid.velocity, before_oob)
    finally:
        scene.destroy()
