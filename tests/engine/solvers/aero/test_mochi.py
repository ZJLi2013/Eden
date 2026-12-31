"""Live Mochi predictors, two-way air response and subset state restoration."""

import genesis as gs
import numpy as np
import torch

from eden.engine.solvers.aero import AeroOptions
from eden.engine.solvers.mochi import MochiOptions, create_mochi_scene
from eden.engine.solvers.mochi.materials import Shell
from eden.utils.procedural_meshes import grid_sheet_file


def test_air_and_shell_checkpoint_and_pins():
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=0.002, substeps=2, gravity=(0.0, 0.0, -9.81)),
        mochi_options=MochiOptions(
            aero=AeroOptions(
                resolution=(12, 12, 12), spacing=0.025, origin=(-0.15, -0.15, -0.15), iterations=48, tolerance=1e-5
            )
        ),
        show_viewer=False,
    )
    sheet = scene.add_entity(
        gs.morphs.Mesh(file=grid_sheet_file((0.1, 0.1), (4, 4))),
        material=Shell(E=2e5, rho=80, thickness=0.001, penalty_coefficient=1e6, collider_type="none"),
    )
    try:
        scene.build(n_envs=2)
        aero = scene.mochi_solver.aero
        u = aero.grid.velocity
        pins = np.arange(sheet.n_vertices)
        sheet.set_vertices_fixed(pins, envs_idx=[1])
        for _ in range(5):
            scene.step()
        assert u[0, 2].mean() < 0 and u[1].abs().max() == 0
        assert aero.slip.abs().max() <= aero.grid.options.tolerance
        assert aero.impulse[0, :, 2].sum() > 0
        assert aero.grid.divergence(u).abs().max() < 1e-4
        z = sheet.get_vertices_position()[:, :, 2]
        assert -0.00055 < z[0].mean() < 0
        assert z[1].abs().max() < 1e-8
        initial_probe = u.clone()
        scene.reset()
        assert u.abs().max() == 0
        assert aero.impulse.abs().max() == 0
        sheet.set_vertices_fixed(pins, envs_idx=[1])
        for _ in range(5):
            scene.step()
        torch.testing.assert_close(u, initial_probe)
        saved = scene.get_state()
        prior = u.clone()
        scene.step()
        expected = u.clone()
        expected_pos = sheet.get_vertices_position().clone()
        u[1].fill_(0.12)
        scene.reset(state=saved, envs_idx=[0])
        torch.testing.assert_close(u[0], prior[0])
        assert (u[1] == 0.12).all()
        scene.reset(state=saved)
        torch.testing.assert_close(u, prior)
        scene.step()
        torch.testing.assert_close(u, expected)
        torch.testing.assert_close(sheet.get_vertices_position(), expected_pos)
        # An explicit reset(state=...) becomes Genesis's new default reset target.
        scene.reset()
        torch.testing.assert_close(u, prior)
    finally:
        scene.destroy()
