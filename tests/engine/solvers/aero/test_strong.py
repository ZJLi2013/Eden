"""Same-substep coupling tests against live Mochi stages."""

import genesis as gs
import numpy as np
import pytest
import torch

from eden.engine.solvers.aero import AeroOptions, AirSource
from eden.engine.solvers.aero.coupling import Interface
from eden.engine.solvers.mochi import MochiOptions, create_mochi_scene
from eden.engine.solvers.mochi.materials import Elastic, Rigid, Shell
from eden.utils.procedural_meshes import grid_sheet_file
from examples.recipes.physics.aero_shared import add_sheet, build, settings

DT = 0.002


def scene_for(options):
    return create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0, 0, 0)),
        mochi_options=MochiOptions(
            aero=options, n_newton_iterations=16, newton_abs_tol=0.06, linear_tolerance_strategy="constant"
        ),
        show_viewer=False,
    )


def sheet_scene(budget=32, depth=0, layered=False, sampling="vertex", flow=False):
    scene = scene_for(
        AeroOptions(
            coupling="strong",
            coupling_iterations=budget,
            anderson_depth=depth,
            shell_sampling=sampling,
            transport="flowmap" if flow else "particles" if sampling == "centroid" else "donor",
            resolution=(12, 12, 12),
            spacing=0.025,
            origin=(-0.15, -0.15, -0.15),
            iterations=64,
            tolerance=1e-5,
        )
    )
    sheet = scene.add_entity(
        gs.morphs.Mesh(file=grid_sheet_file((0.1, 0.1), (4, 4))),
        material=Shell(E=2e5, rho=80, thickness=0.001, penalty_coefficient=1e6, collider_type="none"),
    )
    if layered:
        density = sheet.shell_density
        np.testing.assert_allclose(density, 0.08)
        for invalid in (density[:-1], density * 0, density * np.nan):
            with pytest.raises(ValueError, match="positive"):
                sheet.set_shell_density(invalid)
        density[sheet.init_positions[sheet.elems, 0].mean(1) > 0] *= 2
        sheet.set_shell_density(density)
        density[:] = 0
    scene.build(n_envs=2)
    return scene, sheet


@pytest.mark.parametrize(
    ("depth", "sampling", "flow"),
    [(0, "vertex", False), (8, "vertex", False), (8, "centroid", False), (8, "centroid", True)],
)
def test_strong_checkpoint_and_pins(depth, sampling, flow):
    scene, sheet = sheet_scene(depth=depth, sampling=sampling, flow=flow)
    try:
        aero = scene.mochi_solver.aero
        u = aero.grid.velocity
        pins = np.flatnonzero(sheet.init_positions[:, 0] < -0.049)
        sheet.set_vertices_fixed(pins)
        u[0, 2] = 0.35
        initial = sheet.get_vertices_position().clone()
        scene.step()
        x = sheet.get_vertices_position()
        v = sheet.get_vertices_velocity()
        assert aero.sweeps[0] > 1 and aero.sweeps[1] == 1
        assert not u[1].any() and not v[1].any()
        assert x[0, :, 2].mean() > 0 and not v[0, pins].any()
        torch.testing.assert_close((x - initial) / DT, v, atol=1e-6, rtol=1e-5)
        normals = aero._normals(x)
        if sampling == "centroid":
            x = x[:, aero.faces].mean(2)
            v = v[:, aero.faces].mean(2)
        measured = Interface(aero.grid, x, normals).sample(u) - (normals * v).sum(-1)
        torch.testing.assert_close(aero.slip, measured, rtol=1e-5, atol=2e-7)
        assert measured.abs().max() <= aero.grid.options.coupling_tolerance
        saved = scene.get_state()
        if flow:
            history = [t.clone() for t in aero.grid.maps.state]
        prior = [t.clone() for t in (aero.sweeps, aero.residual, aero.impulse, u)]
        scene.step()
        expected = sheet.get_vertices_position().clone()
        u[1].fill_(0.12)
        scene.reset(state=saved, envs_idx=[0])
        if flow:
            for current, prior_map in zip(aero.grid.maps.state, history):
                torch.testing.assert_close(current[0], prior_map[0])
        for t, ref in zip((aero.sweeps, aero.residual, aero.impulse, u), prior):
            torch.testing.assert_close(t[0], ref[0])
        assert (u[1] == 0.12).all()
        scene.reset(state=saved)
        scene.step()
        torch.testing.assert_close(sheet.get_vertices_position(), expected)
    finally:
        scene.destroy()


def test_exhausted_sweeps_leave_air_and_shell_uncommitted():
    scene, sheet = sheet_scene(1)
    try:
        aero = scene.mochi_solver.aero
        aero.grid.velocity[:, 2] = 0.3
        initial = aero.grid.velocity.clone()
        x = sheet.get_vertices_position().clone()
        with pytest.raises(RuntimeError, match="did not converge"):
            scene.step()
        torch.testing.assert_close(aero.grid.velocity, initial)
        torch.testing.assert_close(sheet.get_vertices_position(), x)
        assert not aero.impulse.any() and not aero.sweeps.any()
    finally:
        scene.destroy()


@pytest.mark.parametrize("sampling", ["vertex", "centroid"])
def test_strong_native_plate_impulse_once(tmp_path, sampling):
    scene = scene_for(
        settings(tolerance=1e-5).model_copy(
            update={"coupling": "strong", "coupling_tolerance": 3e-4, "shell_sampling": sampling}
        )
    )
    try:
        sheet = add_sheet(scene, "launch")
        (plate,), _, _ = build("launch", scene, tmp_path, batch=2)
        aero = scene.mochi_solver.aero
        assert aero.slip.shape == (2, len(sheet.elems) if sampling == "centroid" else len(sheet.init_positions))
        sheet.set_velocity([[0, 0, 0.25]], envs_idx=[0])
        before = sheet.get_vertices_velocity().clone()
        initial = sheet.get_vertices_position().clone()
        scene.step()
        assert aero.sweeps[0] > 1 and aero.sweeps[1] == 1
        velocity = plate.get_vel()
        assert velocity[0, 2] > 0 and not velocity[1].any()
        torch.testing.assert_close(velocity * 0.0006, aero.rigid.impulse.sum(1), atol=1e-9, rtol=1e-4)
        torch.testing.assert_close(
            (sheet.get_vertices_position() - initial) / DT, sheet.get_vertices_velocity(), atol=2e-6, rtol=1e-5
        )
        # The row sums of the consistent mass matrix give total momentum.
        change = (sheet.get_vertices_velocity() - before) * aero.mass[None, :, None]
        bound = aero.mass.sum() * (aero.grid.options.coupling_tolerance + DT * 0.06)
        assert (change.sum(1) - aero.impulse.sum(1)).norm(dim=1).max() < bound
        air = aero.grid.velocity.sum((2, 3, 4)) * aero.grid.cell_mass
        torch.testing.assert_close(air, -aero.impulse.sum(1) - aero.rigid.impulse.sum(1), atol=1e-9, rtol=1e-4)
    finally:
        scene.destroy()


def test_contact_and_air_in_one_stage():
    options = AeroOptions(
        coupling="strong",
        coupling_tolerance=3e-4,
        resolution=(12, 12, 12),
        spacing=0.025,
        origin=(-0.15, -0.15, -0.15),
        iterations=64,
        tolerance=1e-5,
    )
    scene = scene_for(options)
    scene.add_entity(gs.morphs.Plane(), material=Rigid())
    sheet = scene.add_entity(
        gs.morphs.Mesh(file=grid_sheet_file((0.1, 0.1), (4, 4)), pos=(0, 0, 0.0002)),
        material=Shell(E=1e5, rho=95, thickness=0.001, penalty_coefficient=1e6, collider_type="none"),
    )
    try:
        scene.build(n_envs=1)
        sheet.set_velocity([[0, 0, -0.25]])
        initial = sheet.get_vertices_position().clone()
        scene.step()
        aero = scene.mochi_solver.aero
        assert aero.sweeps.item() > 1
        assert sheet.get_vertices_contact_force()[0, :, 2].sum() > 0
        assert aero.impulse.abs().max() > 0
        torch.testing.assert_close(
            (sheet.get_vertices_position() - initial) / DT, sheet.get_vertices_velocity(), atol=1e-6, rtol=1e-5
        )
    finally:
        scene.destroy()


def test_strong_config_and_build_validation():
    with pytest.raises(ValueError, match="strictly less than"):
        AeroOptions(coupling="strong", tolerance=1e-4, coupling_tolerance=1e-4)
    with pytest.raises(ValueError, match="strictly less than"):
        AeroOptions(coupling="strong", tolerance=1e-3, coupling_tolerance=1e-4)
    for bad_kernel in ("monolith", "graph"):
        with pytest.raises(Exception, match="step_kernel"):
            MochiOptions(aero=AeroOptions(coupling="strong"), step_kernel=bad_kernel)

    # Dynamic Mochi rigid body (n_dofs > 0) must be rejected in strong mode.
    scene = scene_for(
        AeroOptions(coupling="strong", resolution=(12, 12, 12), spacing=0.025, origin=(-0.15, -0.15, -0.15))
    )
    scene.add_entity(gs.morphs.Box(size=(0.04, 0.04, 0.04), pos=(0, 0, 0.05)), material=Rigid())
    scene.add_entity(
        gs.morphs.Mesh(file=grid_sheet_file((0.1, 0.1), (4, 4))),
        material=Shell(E=2e5, rho=80, thickness=0.001, penalty_coefficient=1e6, collider_type="none"),
    )
    try:
        with pytest.raises(ValueError, match="Mochi rigid DOF"):
            scene.build(n_envs=1)
    finally:
        scene.destroy()

    # Non-shell soft material must be rejected in strong mode.
    scene = scene_for(
        AeroOptions(coupling="strong", resolution=(12, 12, 12), spacing=0.025, origin=(-0.15, -0.15, -0.15))
    )
    scene.add_entity(gs.morphs.Box(size=(0.04, 0.04, 0.04), pos=(0, 0, 0.05)), material=Elastic(E=1e5))
    scene.add_entity(
        gs.morphs.Mesh(file=grid_sheet_file((0.1, 0.1), (4, 4))),
        material=Shell(E=2e5, rho=80, thickness=0.001, penalty_coefficient=1e6, collider_type="none"),
    )
    try:
        with pytest.raises(ValueError, match="non-shell soft material"):
            scene.build(n_envs=1)
    finally:
        scene.destroy()


@pytest.mark.parametrize("depth", [0, 8])
def test_aitken_ignores_pinned_reactions(depth):
    scene, sheet = sheet_scene(depth=depth)
    try:
        aero = scene.mochi_solver.aero
        pins = np.flatnonzero(sheet.init_positions[:, 0] < 0.0)
        sheet.set_vertices_fixed(pins)
        aero.grid.velocity[:, 2] = 0.35
        # Seed env 1 with large reaction impulses on pinned vertices only; free-vertex
        # Aitken relaxation and the converged state must match env 0 identically.
        aero.impulse[1, pins, 2] = 50.0
        scene.step()
        assert aero.sweeps[0] > 1
        assert aero.sweeps[0].item() == aero.sweeps[1].item()
        torch.testing.assert_close(aero.residual[0], aero.residual[1], atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(aero.impulse[0], aero.impulse[1], atol=1e-12, rtol=1e-12)
        assert aero.impulse[0, pins, 2].abs().max() > 0
        x = sheet.get_vertices_position()
        torch.testing.assert_close(x[0], x[1], atol=1e-12, rtol=1e-12)
    finally:
        scene.destroy()


def test_strong_armijo_linesearch_and_multiple_shells():
    options = AeroOptions(
        coupling="strong",
        coupling_tolerance=3e-4,
        resolution=(12, 12, 12),
        spacing=0.025,
        origin=(-0.15, -0.15, -0.15),
        iterations=64,
        tolerance=1e-5,
    )
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0, 0, 0)),
        mochi_options=MochiOptions(
            aero=options,
            linesearch_type="armijo",
            n_newton_iterations=16,
            newton_abs_tol=0.06,
            linear_tolerance_strategy="constant",
        ),
        show_viewer=False,
    )
    sheet_a = scene.add_entity(
        gs.morphs.Mesh(file=grid_sheet_file((0.08, 0.08), (3, 3)), pos=(0, 0, -0.02)),
        material=Shell(E=2e5, rho=80, thickness=0.001, penalty_coefficient=1e6, collider_type="none"),
    )
    sheet_b = scene.add_entity(
        gs.morphs.Mesh(file=grid_sheet_file((0.08, 0.08), (3, 3)), pos=(0, 0, 0.02)),
        material=Shell(E=2e5, rho=80, thickness=0.001, penalty_coefficient=1e6, collider_type="none"),
    )
    try:
        scene.build(n_envs=1)
        aero = scene.mochi_solver.aero
        aero.grid.velocity[:, 2] = 0.3
        init_a = sheet_a.get_vertices_position().clone()
        init_b = sheet_b.get_vertices_position().clone()
        scene.step()
        assert aero.sweeps.item() > 1
        assert aero.residual.item() <= options.coupling_tolerance
        for sheet, init in ((sheet_a, init_a), (sheet_b, init_b)):
            x = sheet.get_vertices_position()
            v = sheet.get_vertices_velocity()
            assert x[0, :, 2].mean() > init[0, :, 2].mean()
            torch.testing.assert_close((x - init) / DT, v, atol=1e-6, rtol=1e-5)
    finally:
        scene.destroy()


def test_strong_open_boundaries_jet_and_oob_rollback():
    options = AeroOptions(
        coupling="strong",
        coupling_tolerance=3e-4,
        resolution=(12, 12, 12),
        spacing=0.025,
        origin=(-0.15, -0.15, -0.15),
        boundaries=("open", "open", "wall", "wall", "open", "open"),
        sources=(AirSource(kind="jet", center=(0, 0, -0.05), direction=(0, 0, 1), radius=0.04, speed=0.8),),
        iterations=64,
        tolerance=1e-5,
    )
    scene = scene_for(options)
    sheet = scene.add_entity(
        gs.morphs.Mesh(file=grid_sheet_file((0.1, 0.1), (4, 4)), pos=(0, 0, 0.02)),
        material=Shell(E=2e5, rho=80, thickness=0.001, penalty_coefficient=1e6, collider_type="none"),
    )
    try:
        scene.build(n_envs=1)
        aero = scene.mochi_solver.aero
        initial = sheet.get_vertices_position().clone()
        scene.step()
        x = sheet.get_vertices_position()
        v = sheet.get_vertices_velocity()
        assert aero.sweeps.item() > 1
        assert x[0, :, 2].mean() > initial[0, :, 2].mean()
        assert aero.residual.item() <= options.coupling_tolerance
        torch.testing.assert_close((x - initial) / DT, v, atol=1e-6, rtol=1e-5)

        # Out-of-bounds shell must raise and roll back both air and shell state.
        sheet.set_position([0.12, 0.0, 0.0])
        sheet.set_velocity([0.0, 0.0, 0.0])
        saved_air = aero.grid.velocity.clone()
        saved_pos = sheet.get_vertices_position().clone()
        saved_vel = sheet.get_vertices_velocity().clone()
        with pytest.raises(ValueError, match="must stay inside the bounded air grid"):
            scene.step()
        torch.testing.assert_close(aero.grid.velocity, saved_air)
        torch.testing.assert_close(sheet.get_vertices_position(), saved_pos)
        torch.testing.assert_close(sheet.get_vertices_velocity(), saved_vel)
    finally:
        scene.destroy()


@pytest.mark.parametrize("depth", [0, 8])
def test_strong_staggered_nontrivial_convergence(depth):
    scene, sheet = sheet_scene(depth=depth)
    try:
        aero = scene.mochi_solver.aero
        u = aero.grid.velocity
        u[0, 2] = 0.08
        u[1, 2] = 0.55
        initial = sheet.get_vertices_position().clone()
        scene.step()
        x = sheet.get_vertices_position()
        v = sheet.get_vertices_velocity()
        assert 1 < aero.sweeps[0].item() < aero.sweeps[1].item()
        torch.testing.assert_close((x - initial) / DT, v, atol=1e-6, rtol=1e-5)
        normals = aero._normals(x)
        measured = Interface(aero.grid, x, normals).sample(u) - (normals * v).sum(-1)
        assert measured.abs().max() <= aero.grid.options.coupling_tolerance
        assert x[1, :, 2].mean() > x[0, :, 2].mean() > 0
    finally:
        scene.destroy()


def test_strong_moving_pins_and_newton_failure_rollback():
    options = AeroOptions(
        coupling="strong",
        coupling_tolerance=3e-4,
        resolution=(12, 12, 12),
        spacing=0.025,
        origin=(-0.15, -0.15, -0.15),
        iterations=64,
        tolerance=1e-5,
    )
    scene = scene_for(options)
    sheet = scene.add_entity(
        gs.morphs.Mesh(file=grid_sheet_file((0.1, 0.1), (4, 4))),
        material=Shell(E=2e5, rho=80, thickness=0.001, penalty_coefficient=1e6, collider_type="none"),
    )
    try:
        scene.build(n_envs=1)
        aero = scene.mochi_solver.aero
        pins = np.flatnonzero(sheet.init_positions[:, 0] < -0.049)
        initial = sheet.get_vertices_position().clone()
        target = initial[:, pins].clone()
        target[:, :, 2] += 0.002
        sheet.set_vertices_target(pins, target)
        scene.step()
        x = sheet.get_vertices_position()
        v = sheet.get_vertices_velocity()
        assert aero.sweeps.item() > 1
        torch.testing.assert_close(x[:, pins], target, atol=1e-9, rtol=0)
        torch.testing.assert_close((x - initial) / DT, v, atol=1e-6, rtol=1e-5)
        assert aero.residual.item() <= options.coupling_tolerance
    finally:
        scene.destroy()

    # Newton failure (exhausted budget) must raise with reason, roll back moved pins and air, and clear _errno.
    failing = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0, 0, 0)),
        mochi_options=MochiOptions(
            aero=options,
            n_newton_iterations=1,
            newton_abs_tol=1e-12,
            newton_rel_tol=1e-12,
            linear_tolerance_strategy="constant",
        ),
        show_viewer=False,
    )
    sheet = failing.add_entity(
        gs.morphs.Mesh(file=grid_sheet_file((0.1, 0.1), (4, 4))),
        material=Shell(E=2e5, rho=80, thickness=0.001, penalty_coefficient=1e6, collider_type="none"),
    )
    try:
        failing.build(n_envs=1)
        aero = failing.mochi_solver.aero
        pins = np.flatnonzero(sheet.init_positions[:, 0] < -0.049)
        aero.grid.velocity[:, 2] = 0.5
        saved_air = aero.grid.velocity.clone()
        saved_pos = sheet.get_vertices_position().clone()
        saved_vel = sheet.get_vertices_velocity().clone()
        target = saved_pos[:, pins].clone()
        target[:, :, 2] += 0.01
        sheet.set_vertices_target(pins, target)
        with pytest.raises(RuntimeError, match="exhausted n_newton_iterations=1"):
            failing.step()
        torch.testing.assert_close(aero.grid.velocity, saved_air)
        torch.testing.assert_close(sheet.get_vertices_position(), saved_pos)
        torch.testing.assert_close(sheet.get_vertices_velocity(), saved_vel)
        assert not failing.mochi_solver._errno.to_numpy().any()
    finally:
        failing.destroy()


def test_strong_refreshes_broadphase_for_air_driven_box_contact():
    # Unforced combined reach for a fixed Box is 2 * margin + 400 * dt^2 + penalty_threshold
    # = 2 * 0.0005 + 0.0016 + 0.001 = 3.6 mm < gap (4.2 mm). Only per-sweep broadphase refresh
    # discovers the box contact on step 0 when the upward gust drives the sheet into it.
    gap = 0.0042
    options = AeroOptions(
        coupling="strong",
        coupling_iterations=48,
        coupling_tolerance=5e-4,
        resolution=(12, 12, 12),
        spacing=0.025,
        origin=(-0.15, -0.15, -0.15),
        iterations=64,
        tolerance=1e-5,
    )
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0, 0, 0)),
        mochi_options=MochiOptions(
            aero=options,
            broadphase_margin=0.0005,
            n_newton_iterations=24,
            newton_abs_tol=0.06,
            linear_tolerance_strategy="constant",
        ),
        show_viewer=False,
    )
    scene.add_entity(
        gs.morphs.Box(size=(0.20, 0.20, 0.04), pos=(0.0, 0.0, gap + 0.02), fixed=True),
        material=Rigid(penalty_coefficient=1e6),
    )
    sheet = scene.add_entity(
        gs.morphs.Mesh(file=grid_sheet_file((0.1, 0.1), (4, 4)), pos=(0.0, 0.0, 0.0)),
        material=Shell(E=1e5, rho=80, thickness=0.001, penalty_coefficient=1e6, collider_type="none", mass_damping=1.0),
    )
    try:
        scene.build(n_envs=1)
        aero = scene.mochi_solver.aero
        aero.grid.velocity[:, 2] = 3.0
        initial = sheet.get_vertices_position().clone()
        scene.step()
        assert int(scene.mochi_solver.soft_state.n_pairs.to_numpy()[0]) == 1
        assert sheet.get_vertices_contact_force()[0, :, 2].sum() < 0
        assert aero.residual.item() <= options.coupling_tolerance
        torch.testing.assert_close(
            (sheet.get_vertices_position() - initial) / DT, sheet.get_vertices_velocity(), atol=1e-5, rtol=1e-4
        )
    finally:
        scene.destroy()


def test_comparison_frame_uses_saved_trajectories():
    from examples.recipes.physics._strong_video import frame

    data: dict[str, object] = {"dt": DT}
    for mode in ("strong", "split"):
        axis = np.linspace(-0.06, 0.06, 7)
        x, y = np.meshgrid(axis, axis, indexing="ij")
        verts = np.stack([x, y, x**2], axis=-1).reshape(1, 49, 3)
        if mode == "split":
            verts[:, 0] = verts[:, 1]  # Exercise degenerate quad guard.
        data[mode + "_vertices"] = verts
        data[mode + "_air"] = np.ones((1, 2, 24, 28))
        data[mode + "_stats"] = np.zeros((1, 5))
    assert frame(data, "gust", 0).size == (1920, 1080)


def test_anderson_requires_strong_coupling():
    with pytest.raises(ValueError, match="requires strong coupling"):
        AeroOptions(anderson_depth=3)


def test_anderson_mixing_does_not_cross_environments():
    from collections import deque

    from eden.engine.solvers.aero.aero_solver import _mix_load

    history = deque(maxlen=3)
    isolated = deque(maxlen=3)
    load = torch.zeros((2, 2, 3), dtype=torch.float64)
    for _ in range(6):
        # Identical residuals test regularization. One environment has converged.
        delta = torch.full_like(load, 1e-5)
        delta[1] = 0
        single = _mix_load(isolated, load[:1], delta[:1])
        load = _mix_load(history, load, delta)
        torch.testing.assert_close(load[:1], single)
        assert not load[1].any()


def test_folded_sheet_mass():
    # Non-shell soft entities must reject set_shell_density and shell_density.
    non_shell_scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0, 0, 0)), show_viewer=False
    )
    solid = non_shell_scene.add_entity(gs.morphs.Box(size=(0.04, 0.04, 0.04)), material=Elastic(E=1e5))
    try:
        with pytest.raises(ValueError, match="Only shell"):
            solid.set_shell_density([1.0])
        with pytest.raises(ValueError, match="Only shells"):
            _ = solid.shell_density
    finally:
        non_shell_scene.destroy()

    scene, sheet = sheet_scene(layered=True)
    try:
        solver = scene.mochi_solver
        with pytest.raises(ValueError, match="before"):
            sheet.set_shell_density(sheet.shell_density)
        assert sheet.mass == pytest.approx(0.0012)
        mass = solver.aero.mass.cpu().numpy()
        np.testing.assert_allclose(solver.soft_info.verts_mass.to_numpy()[: len(mass)], mass, rtol=1e-5)
        assert mass.sum() == pytest.approx(sheet.mass)
        assert np.average(sheet.init_positions[:, 0], weights=mass) == pytest.approx(0.025 / 3)
        # Uniform upward wind must accelerate the lighter half (x < 0) faster than the 2x-dense half (x > 0),
        # verifying that func_shell_assemble uses per-triangle shell_elems_density dynamically.
        solver.aero.grid.velocity[0, 2] = 0.4
        scene.step()
        z = sheet.get_vertices_position()[0, :, 2]
        light = sheet.init_positions[:, 0] < -0.02
        heavy = sheet.init_positions[:, 0] > 0.02
        assert z[light].mean() > z[heavy].mean() > 0
    finally:
        scene.destroy()
