"""The NeDO step (``NedoLearnedStepper``) on the CPU: against the PR's CPU recording, its own reruns, environments
alone and in a batch, resets, and the options it refuses.

Genesis runs on the CPU in single precision, where the stepper takes the float32 quadrants network. The tests that
need CUDA (the Triton network, the examples' long runs) are in ``test_stepper_cuda.py``.
"""

import hashlib
from pathlib import Path

import genesis as gs
import numpy as np
import pytest
import torch

from eden.engine.solvers.nedo import NedoCloth, NedoOptions, create_nedo_scene
from eden.engine.solvers.nedo.checkpoint import DEFORMABLE_WEIGHTS, fetch_nedo_weights
from eden.engine.solvers.nedo.specs import NedoClothGrid
from eden.engine.solvers.nedo.stepper import NedoLearnedStepper
from tests.engine.solvers.nedo.free_fall import NedoFreeFallStepper
from tests.engine.solvers.nedo.recorded_scenes import (
    GRAVITY,
    PR_WEIGHTS,
    assert_drag_follows_targets,
    assert_folded_step_matches_module_by_module,
    build_scene,
    dragged_cloth,
    load_recording,
    max_distance,
    nedo_step,
    run_drag,
    step_arrays,
    use_module_by_module_step,
    weights_path,
)

DT = 1.0 / 60.0

#: sha256 of newton-neural PR 8's newton_neural/_src/nedo/weights/nedo_deformable.pt.
PR_DEFORMABLE_SHA256 = "11fa281bfa2ab8ab1f95cc37f8f547c54a741297f90e9ccb58b104c077806005"


pytestmark = pytest.mark.usefixtures("genesis_on_cpu")


def _cloths_on_box(n_envs: int = 0, **options):
    """Two 8 x 8 cloths 8 mm apart, a few millimetres above a box, falling onto it: body contact and self-contact
    (between the two cloths, closer than the 1 cm query radius) from the first step. Returns the scene and its solver.
    """
    scene = create_nedo_scene(
        nedo_options=NedoOptions(
            checkpoint=str(weights_path()),
            enable_self_contact=True,
            self_contact_margin=0.005,
            self_contact_gap=0.005,
            **options,
        ),
        sim_options=gs.options.SimOptions(dt=DT, substeps=2, gravity=GRAVITY),
        show_viewer=False,
    )
    for height in (0.21, 0.218):
        scene.add_entity(
            NedoClothGrid(dim_x=8, dim_y=8, cell_x=0.04, cell_y=0.04, pos=(-0.16, -0.16, height)), material=NedoCloth()
        )
    scene.add_entity(gs.morphs.Box(size=(0.2, 0.2, 0.2), pos=(0.0, 0.0, 0.1), fixed=True), name="box")
    scene.nedo_solver.set_stepper(NedoLearnedStepper())
    scene.build(n_envs=n_envs)
    return scene, scene.nedo_solver


# ---------------------------------------------------------------------------------------------------------------------
# Against the PR
# ---------------------------------------------------------------------------------------------------------------------


def test_one_step_of_the_hanging_cloth_is_within_1e5_m_of_the_pr_cpu_recording():
    """Spec S1.8: on the CPU in float32 with the quadrants network, cloth_hang after one step within 1e-5 m of the PR's
    CPU recording, and its velocity within the same distance over the step.
    """
    record = load_recording("cloth_hang", "cpu-fp32-run0")
    scene = build_scene("cloth_hang")
    solver = scene.nedo_solver
    assert solver.stepper.network_backend == "quadrants"
    nedo_step(scene)
    dt = float(solver.nedo_info.dt.to_numpy())
    assert max_distance(solver.get_particles_pos(), record["step001/final/particle_q"]) < 1.0e-5
    assert max_distance(solver.get_particles_vel(), record["step001/final/particle_qd"]) < 1.0e-5 / dt


@pytest.mark.parametrize("scene_name", ["cloth_hang", "tet_drop", "two_layer"])
def test_the_start_of_the_iterate_and_the_inertial_target_equal_the_pr_bit_for_bit(scene_name, tmp_path):
    """P4 at step 1: the inertial target and the start of the iterate (adaptive start with scale 0, after the
    truncation) equal the PR's CPU recording.
    """
    record = load_recording(scene_name, "cpu-fp32-run0")
    scene = build_scene(scene_name, tmp_path=tmp_path, iterations=1)
    stepper = scene.nedo_solver.stepper
    nedo_step(scene)
    inertia = stepper.scratch.inertia.to_numpy()[:, 0]
    np.testing.assert_array_equal(inertia, record["step001/init/inertia"].numpy())
    # The iterate before the first update: the start of the iterate
    np.testing.assert_array_equal(
        stepper.scratch.pos_before.to_numpy()[:, 0], record["step001/init/particle_q"].numpy()
    )


def test_the_pinned_particles_of_the_hanging_cloth_do_not_move():
    scene = build_scene("cloth_hang")
    solver = scene.nedo_solver
    pinned = solver.model.particle_inv_mass == 0.0
    start = solver.get_particles_pos()
    for _ in range(3):
        nedo_step(scene)
    pos, vel = solver.get_particles_pos(), solver.get_particles_vel()
    assert pinned.sum() == 33
    torch.testing.assert_close(pos[pinned], start[pinned], rtol=0.0, atol=0.0)
    assert torch.all(vel[pinned] == 0.0)
    assert torch.all(pos[~pinned][:, 2] < start[~pinned][:, 2])


# ---------------------------------------------------------------------------------------------------------------------
# Determinism, batches and resets
# ---------------------------------------------------------------------------------------------------------------------


def _contacts_seen(scene) -> tuple[int, int]:
    """Body contact records and self-contact pairs of the last step, over every environment."""
    stepper = scene.nedo_solver.stepper
    records = int(np.count_nonzero(stepper.body_contacts.records.count.to_numpy()))
    pairs = stepper.self_contact.pairs
    return records, int(pairs.vt_count.to_numpy().sum() + pairs.ee_count.to_numpy().sum())


def test_a_restored_state_replays_the_same_steps_bit_for_bit():
    """Bitwise repeatable, with body contact and self-contact: four steps from a saved state twice."""
    scene, solver = _cloths_on_box(n_envs=2)
    solver.set_particles_vel(torch.tensor([0.2, -0.1, -1.0]).expand(solver.n_particles, 3))
    scene.step()
    state = scene.get_state()
    for _ in range(4):
        scene.step()
    first = solver.get_particles_pos(), solver.get_particles_vel()
    assert all(count > 0 for count in _contacts_seen(scene))
    scene.reset(state)
    for _ in range(4):
        scene.step()
    torch.testing.assert_close(solver.get_particles_pos(), first[0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(solver.get_particles_vel(), first[1], rtol=0.0, atol=0.0)


def test_each_environment_of_a_batch_steps_as_a_scene_of_its_own():
    """S1.2's batch independence with the NeDO step: env b of a 4-env scene equals a 1-env scene given env b's
    velocities, external forces and box position, bit for bit, with body contact and self-contact.
    """
    n_envs, n_steps, n_particles = 4, 4, 162
    rng = np.random.default_rng(0)
    vel = torch.from_numpy(rng.uniform(-0.5, 0.5, (n_envs, n_particles, 3)).astype(np.float32))
    vel[..., 2] -= 1.0
    force = torch.from_numpy(rng.uniform(-1e-3, 1e-3, (n_envs, n_particles, 3)).astype(np.float32))
    box_pos = torch.from_numpy(rng.uniform((-0.03, -0.03, 0.09), (0.03, 0.03, 0.1), (n_envs, 3)).astype(np.float32))

    def run(envs):
        scene, solver = _cloths_on_box(n_envs=len(envs))
        scene.entities[-1].set_pos(box_pos[envs])
        solver.set_particles_vel(vel[envs])
        solver.set_particles_external_force(force[envs])
        for _ in range(n_steps):
            scene.step()
        assert all(count > 0 for count in _contacts_seen(scene))
        box = solver.get_colliders_pose("end")[0][:, 0]
        return solver.get_particles_pos(), solver.get_particles_vel(), box

    batch_pos, batch_vel, batch_box = run(list(range(n_envs)))
    torch.testing.assert_close(batch_box, box_pos, rtol=0.0, atol=1e-7)
    for env in range(n_envs):
        pos, vel_env, _ = run([env])
        torch.testing.assert_close(batch_pos[env], pos[0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(batch_vel[env], vel_env[0], rtol=0.0, atol=0.0)


def test_resetting_one_environment_restores_its_particles_and_its_optimizer_history():
    """Spec 1.8: after a reset of env 1 to the initial state, env 1 steps as a fresh scene, and env 0 as if nothing
    happened. The adaptive scale (``inertia-adaptive``) carries the last step into the next, so a reset that left it
    would show.
    """
    scene, solver = _cloths_on_box(n_envs=2)
    init = scene.get_state()
    for _ in range(3):
        scene.step()
    history = solver.stepper.optimizer.history
    assert np.abs(history.adaptive_scale.to_numpy()[:, 1]).max() > 0.0
    scene.reset(init, envs_idx=[1])
    for _ in range(2):
        scene.step()
    reset_pos = solver.get_particles_pos()

    fresh, fresh_solver = _cloths_on_box(n_envs=2)
    for _ in range(2):
        fresh.step()
    torch.testing.assert_close(reset_pos[1], fresh_solver.get_particles_pos()[1], rtol=0.0, atol=0.0)

    unreset, unreset_solver = _cloths_on_box(n_envs=2)
    for _ in range(5):
        unreset.step()
    torch.testing.assert_close(reset_pos[0], unreset_solver.get_particles_pos()[0], rtol=0.0, atol=0.0)


def test_a_non_finite_particle_flags_its_environment_alone():
    scene, solver = _cloths_on_box(n_envs=2)
    pos = solver.get_particles_pos(envs_idx=[1])
    pos[0, 3, 0] = float("nan")
    solver.set_particles_pos(pos, envs_idx=[1])
    scene.step()
    assert scene.get_error_envs_mask().tolist() == [False, True]
    assert torch.isfinite(solver.get_particles_pos(envs_idx=[0])).all()
    with pytest.raises(gs.GenesisException, match=r"became non-finite.*Failing environments: \[1\]"):
        scene.step()


# ---------------------------------------------------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------------------------------------------------


def _hang_scene(stepper, **options):
    scene = create_nedo_scene(
        nedo_options=NedoOptions(**options),
        sim_options=gs.options.SimOptions(dt=DT, gravity=GRAVITY),
        show_viewer=False,
    )
    scene.add_entity(
        NedoClothGrid(dim_x=2, dim_y=2, cell_x=0.1, cell_y=0.1, pos=(0.0, 0.0, 1.0), fix_left=True),
        material=NedoCloth(),
    )
    scene.nedo_solver.set_stepper(stepper)
    return scene


def test_the_default_weights_are_the_hub_copy_of_the_pr_file_and_the_step_builds_with_them():
    assert NedoOptions().checkpoint == DEFORMABLE_WEIGHTS
    path = Path(fetch_nedo_weights())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PR_DEFORMABLE_SHA256
    scene = _hang_scene(NedoLearnedStepper())
    scene.build()
    scene.step()


def test_a_checkpoint_path_that_holds_no_file_raises_at_build(tmp_path):
    scene = _hang_scene(NedoLearnedStepper(), checkpoint=str(tmp_path / "missing.pt"))
    with pytest.raises(
        gs.GenesisException, match=r"NedoOptions\.checkpoint cannot be used: No such local file: .*missing\.pt"
    ):
        scene.build()


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"network_backend": "triton"}, r"network_backend='triton'\) requires CUDA or ROCm"),
        ({"network_backend": "quadrants", "precision": "tf32"}, r"precision='tf32'\) is a precision of the Triton"),
    ],
)
def test_a_network_the_backend_cannot_run_raises_at_build(options, match):
    scene = _hang_scene(NedoLearnedStepper(), checkpoint=str(weights_path()), **options)
    with pytest.raises(gs.GenesisException, match=match):
        scene.build()


def test_the_free_fall_stand_in_still_steps_without_weights():
    scene = _hang_scene(NedoFreeFallStepper())
    scene.build()
    scene.step()


# ---------------------------------------------------------------------------------------------------------------------
# Moving pins
# ---------------------------------------------------------------------------------------------------------------------


def test_a_corner_dragged_along_a_circle_lands_on_its_target_and_pulls_the_cloth():
    """Each scene step of three NeDO steps ends with the corner on its target, at the target's displacement over the
    step as velocity; the rest of the held edge stays, and the cloth next to the corner follows it, against the same
    cloth with the corner held still.
    """
    still = run_drag([0.0], n_steps=8, batched=False, radius=0.0)
    assert_drag_follows_targets(run_drag([0.0], n_steps=8, batched=False), still)


def test_each_environment_drags_its_corner_as_a_scene_of_its_own():
    """Env b of a 3-env drag, each env on its own circle, equals a 1-env drag on env b's circle, bit for bit."""
    phases = [0.0, 1.0, 2.5]
    batch = run_drag(phases, n_steps=5)
    assert_drag_follows_targets(batch)
    for env, phase in enumerate(phases):
        alone = run_drag([phase], n_steps=5)
        for key in ("pos", "vel"):
            torch.testing.assert_close(batch[key][:, env], alone[key][:, 0], rtol=0.0, atol=0.0)
    assert not torch.equal(batch["pos"][-1, 0], batch["pos"][-1, 1])


def test_pinning_a_particle_after_build_restarts_the_optimizer_history():
    """`set_particles_pinned` calls the stepper's `flags_changed`, which gives every env the history a fresh optimizer
    starts with (zero last gradient and update, the initial log step scale), as the PR's `notify_model_changed` does;
    the particle then stays where it was pinned.
    """
    scene, corner = dragged_cloth(n_envs=2)
    solver = scene.nedo_solver
    history = solver.stepper.optimizer.history
    fresh = {name: getattr(history, name).to_numpy() for name in ("last_gradient", "last_update", "log_scale")}
    scene.step()
    assert not np.array_equal(history.last_update.to_numpy(), fresh["last_update"])
    where = solver.get_particles_pos()[:, corner + 1].clone()
    solver.set_particles_pinned(True, particles_idx=[corner + 1])
    for name, value in fresh.items():
        np.testing.assert_array_equal(getattr(history, name).to_numpy(), value)
    scene.step()
    torch.testing.assert_close(solver.get_particles_pos()[:, corner + 1], where, rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------------------------------------------------
# The folded kernels
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scene_name", "n_envs"), [("cloth_hang", 0), ("tet_drop", 2), ("two_layer", 0), ("cloth_sphere", 0)]
)
def test_the_folded_step_has_the_bits_of_its_modules_launched_one_by_one(scene_name, n_envs, tmp_path):
    """The stepper's graph=True kernels (each module's loops as its qd.func, several per kernel) against the same
    modules launched one by one, after each of 3 steps: body contact (tet_drop, cloth_sphere), self-contact (two_layer,
    cloth_sphere), a batch (tet_drop).
    """
    assert_folded_step_matches_module_by_module(scene_name, 3, n_envs=n_envs, tmp_path=tmp_path)


def test_multipass_p4_dat_tracks_fast_cloth_and_preserves_batch_independence():
    """Issue #1432 regression: when env 0 moves faster than the single-pass P4 DAT cap (``max_displacement / dt``)
    while env 1 stays below it, multi-pass P4 lets env 0 advance past the single-pass cap without artificial braking,
    and each environment matches its own 1-env run bit for bit.
    """
    n_particles = 162
    vel = torch.zeros((2, n_particles, 3), dtype=torch.float32)
    vel[0, :, 2] = 3.0  # 25 mm/substep > 4.25 mm cap -> triggers multiple P4 refresh passes
    vel[1, :, 2] = 0.1  # 0.83 mm/substep < 4.25 mm cap -> finishes in pass 0

    def run(envs, module_by_module: bool = False, **options):
        scene, solver = _cloths_on_box(n_envs=len(envs), **options)
        if module_by_module:
            use_module_by_module_step(scene)
        try:
            solver.set_particles_vel(vel[envs])
            for _ in range(2):
                nedo_step(scene)
            return solver.get_particles_pos(), solver.get_particles_vel(), step_arrays(scene)
        finally:
            scene.destroy()

    batch_pos, batch_vel, batch_arrays = run([0, 1])
    ref_pos, ref_vel, ref_arrays = run([0, 1], module_by_module=True)
    single_pass_pos, _, _ = run([0], dat_init_max_passes=1)
    # Multi-pass P4 advances fast env 0 substantially further than the 1-pass cap allows
    assert float(batch_pos[0, :, 2].mean() - single_pass_pos[0, :, 2].mean()) > 0.015
    # Folded graph=True P4 refresh kernels match step_module_by_module bit for bit when refresh actually fires
    differ = [name for name in ref_arrays if not np.array_equal(batch_arrays[name], ref_arrays[name], equal_nan=True)]
    assert not differ, f"folded multi-pass P4 step differs from module-by-module in {differ}"
    torch.testing.assert_close(batch_pos, ref_pos, rtol=0.0, atol=0.0)
    torch.testing.assert_close(batch_vel, ref_vel, rtol=0.0, atol=0.0)
    # Batch independence: env 0 (multi-pass) and env 1 (single-pass) each match their 1-env run bit for bit
    for env in (0, 1):
        alone_pos, alone_vel, _ = run([env])
        torch.testing.assert_close(batch_pos[env], alone_pos[0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(batch_vel[env], alone_vel[0], rtol=0.0, atol=0.0)


def test_commit_clamps_log_scale_to_dat_max_displacement_when_given():
    """Guardrail matching original NeDO: ``optimizer.commit(..., max_log_scale=...)`` caps runaway ``new_log_scale``
    at ``log(max_displacement)`` while leaving smaller values untouched.
    """
    scene, solver = _cloths_on_box(n_envs=2)
    try:
        stepper = solver.stepper
        opt = stepper.optimizer
        cap = float(np.float32(np.log(stepper.truncation.max_displacement)))
        # Seed finite scratch arrays and set env 0 above cap, env 1 below cap
        opt.scratch.gradient.fill(0.0)
        opt.scratch.proposed.fill(0.0)
        stepper.scratch.applied.fill(0.0)
        nls = opt.scratch.new_log_scale.to_numpy()
        nls[:, 0, :] = cap + 2.0
        nls[:, 1, :] = cap - 2.0
        opt.scratch.new_log_scale.from_numpy(nls)
        opt.commit(solver.nedo_info.particles, stepper.scratch.applied, max_log_scale=cap)
        committed = opt.history.log_scale.to_numpy()
        np.testing.assert_array_equal(committed[:, :, 0], np.float32(cap))
        np.testing.assert_array_equal(committed[:, :, 1], np.float32(cap - 2.0))
    finally:
        scene.destroy()


@pytest.mark.parametrize("override", [None, "clear"])
def test_pr_checkpoint_history_across_scene_reset(override):
    if not PR_WEIGHTS.is_file():
        pytest.skip("Set NEDO_PR8_ROOT to the Newton PR 8 checkout.")
    kwargs = {} if override is None else {"history_at_step_start": override}
    stepper = NedoLearnedStepper()
    scene = _hang_scene(stepper, checkpoint=str(PR_WEIGHTS), iterations=4, **kwargs)
    scene.build()
    try:
        opt = stepper.optimizer
        expected = "carry" if opt.sizes.inputs == 22 else "clear"
        assert opt.history_at_step_start == (override or expected)
        scene.step()
        state = scene.get_state()
        older = opt.history.older.to_numpy().copy()
        if opt.sizes.inputs == 22:
            assert older.any()
        scene.step()
        expected_pos = scene.nedo_solver.get_particles_pos().clone()
        scene.reset(state)
        np.testing.assert_array_equal(opt.history.older.to_numpy(), older)
        scene.step()
        torch.testing.assert_close(scene.nedo_solver.get_particles_pos(), expected_pos, atol=0, rtol=0)
    finally:
        scene.destroy()


def test_pr_self_contact_matches_separate_modules(tmp_path):
    if not PR_WEIGHTS.is_file():
        pytest.skip("Set NEDO_PR8_ROOT to the Newton PR 8 checkout.")
    assert_folded_step_matches_module_by_module(
        "two_layer", 2, tmp_path=tmp_path, checkpoint=str(PR_WEIGHTS), iterations=4
    )
