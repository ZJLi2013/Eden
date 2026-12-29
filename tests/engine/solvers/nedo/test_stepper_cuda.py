"""The NeDO step on CUDA with the Triton network: one step of each recorded scene against the PR's CUDA runs, the
criteria of the PR's examples and solver tests over their whole runs, repeatability and batches.

A whole step on CUDA cannot be held to the PR's CPU recording: from the third iteration on, the network inputs of two
float32 evaluations in different orders differ by order 1 (``recordings/README.md``, "Repeatability and spread"). The
one-step check takes the lead's tolerance instead (``BRIEF.md``, 2026-12-09): 3 times the largest of the PR's TF32
run-to-run spread, its CPU float32 against CUDA float32 difference, its CUDA float32 run-to-run difference and its CPU
float32 run's distance from its TF32 mean, all at step 1 (``spreads.<scene>.step_tolerance_q_m`` and ``_qd_mps`` of ``recordings/manifest.json``), measured from the mean
of the PR's five TF32 runs.
"""

import json

import genesis as gs
import numpy as np
import pytest
import torch

import eden as en
from tests.engine.solvers.nedo.recorded_scenes import (
    FRAME_DT,
    HANG_HEIGHT,
    HANG_SIZE,
    RECORDINGS,
    SPHERE,
    SPHERE_RADIUS,
    SUBSTEPS,
    assert_drag_follows_targets,
    assert_folded_step_matches_module_by_module,
    build_scene,
    circle_target,
    dragged_cloth,
    hanging_cloth_of_the_vbd_test,
    load_recording,
    max_distance,
    nedo_step,
    nedo_step_untracked,
    run_drag,
    step_arrays,
    step_with_recorded_box,
)

if not torch.cuda.is_available():
    pytest.skip("the Triton network runs on CUDA, and torch sees no CUDA device", allow_module_level=True)
pytest.importorskip("eden.engine.solvers.nedo.network.triton", reason="needs the triton package")

#: The precision the PR runs on CUDA by default, and the one the step is held to.
PRECISION = "tf32"


@pytest.fixture(scope="module", autouse=True)
def genesis_on_cuda():
    """Initialize Genesis on CUDA in single precision for this module, then leave it as the suite's session fixture
    (``tests/conftest.py``) left it.
    """
    gs.destroy()
    gs.init(backend=gs.cuda, precision="32", seed=0, logging_level="warning", theme="raw")
    yield
    gs.destroy()
    en.init(debug=True)


def _step_tolerance(scene: str) -> tuple[float, float]:
    """The lead's step-1 tolerance of a scene from the manifest: positions [m] and velocities [m/s]."""
    path = RECORDINGS / "manifest.json"
    if not path.is_file():
        pytest.skip(f"needs the PR 8 recordings manifest {path} (task S1.0)")
    spread = json.loads(path.read_text())["spreads"][scene]
    step = spread["steps"].index(1)
    return spread["step_tolerance_q_m"][step], spread["step_tolerance_qd_mps"][step]


# ---------------------------------------------------------------------------------------------------------------------
# One step against the PR
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scene_name",
    [
        "cloth_hang",
        "cloth_sphere",
        "tet_drop",
        "two_layer",
        "cloth_moving_box",
    ],
)
def test_one_step_of_each_recorded_scene_is_within_3x_the_pr_spread_of_its_cuda_mean(scene_name, tmp_path):
    runs = [load_recording(scene_name, f"cuda-tf32-compiled-run{i}") for i in range(5)]
    mean_q = torch.stack([run["rollout/particle_q"][0] for run in runs]).mean(0)
    mean_qd = torch.stack([run["rollout/particle_qd"][0] for run in runs]).mean(0)
    tolerance, speed_tolerance = _step_tolerance(scene_name)

    scene = build_scene(scene_name, tmp_path=tmp_path, network_backend="triton", precision=PRECISION)
    solver = scene.nedo_solver
    assert (solver.stepper.network_backend, solver.stepper.precision) == ("triton", PRECISION)
    if scene_name == "cloth_moving_box":
        step_with_recorded_box(scene, runs[0], 1)
    else:
        nedo_step(scene)
    distance = max_distance(solver.get_particles_pos().cpu(), mean_q)
    speed = max_distance(solver.get_particles_vel().cpu(), mean_qd)
    assert distance < tolerance, f"{distance:.3e} m from the PR's TF32 mean; tolerance {tolerance:.3e} m"
    assert speed < speed_tolerance, f"{speed:.3e} m/s from the PR's TF32 mean; tolerance {speed_tolerance:.3e} m/s"


# ---------------------------------------------------------------------------------------------------------------------
# The PR's examples and solver tests
# ---------------------------------------------------------------------------------------------------------------------


def _run_frames(scene_name: str, frames: int, **options):
    scene = build_scene(scene_name, network_backend="triton", precision=PRECISION, **options)
    solver = scene.nedo_solver
    start = solver.get_particles_pos().cpu().numpy()
    for _ in range(frames):
        scene.step()
    pos, vel = solver.get_particles_pos().cpu().numpy(), solver.get_particles_vel().cpu().numpy()
    assert np.isfinite(pos).all() and np.isfinite(vel).all()
    return solver, start, pos, vel


def test_the_hanging_cloth_example_swings_down_unstretched_and_keeps_its_held_edge():
    """``example_nedo_cloth_hang.py`` test_final after 120 frames."""
    solver, start, pos, _ = _run_frames("cloth_hang", 120)
    held = solver.model.particle_inv_mass == 0.0
    assert np.abs(pos[held] - start[held]).max() == 0.0
    assert pos[:, 2].min() < HANG_HEIGHT - 0.5 * HANG_SIZE
    assert np.hypot(pos[:, 0], pos[:, 2] - HANG_HEIGHT).max() < 1.1 * HANG_SIZE


def test_the_cloth_on_the_sphere_example_drapes_over_the_sphere():
    """``example_nedo_cloth_sphere.py`` test_final after 180 frames."""
    _, _, pos, _ = _run_frames("cloth_sphere", 180)
    assert np.linalg.norm(pos - np.array(SPHERE), axis=1).min() > SPHERE_RADIUS - 0.005
    assert pos[:, 2].min() > -0.005
    assert pos[len(pos) // 2, 2] > SPHERE[2] + SPHERE_RADIUS - 0.005


def test_the_tet_blocks_example_lands_and_comes_to_rest():
    """``example_nedo_tet_drop.py`` test_final after 300 frames."""
    _, _, pos, vel = _run_frames("tet_drop", 300)
    assert pos[:, 2].min() > -0.005
    assert pos[:, 2].max() < 0.25
    assert np.linalg.norm(vel, axis=1).max() < 0.2


def test_a_hanging_cloth_follows_the_vbd_reference():
    """``test_hanging_cloth_follows_the_vbd_reference`` (``PR/tests:829-842``): after 150 steps of 1/300 s with 30
    iterations, the cloth is within 2e-3 m of Newton's ``SolverVBD`` (100 iterations, recorded) on average, and its
    held particles have not moved.
    """
    record = load_recording("vbd_hang", "cpu-run0")
    scene = hanging_cloth_of_the_vbd_test(network_backend="triton", precision=PRECISION)
    solver = scene.nedo_solver
    np.testing.assert_array_equal(solver.model.particle_q, record["model/particle_q"].numpy())
    for _ in range(150):
        scene.step()
    pos = solver.get_particles_pos().cpu().numpy()
    error = np.linalg.norm(pos - record["vbd/particle_q"].numpy(), axis=-1)
    assert error.mean() < 2.0e-3
    pinned = solver.model.particle_inv_mass == 0.0
    assert pinned.any()
    np.testing.assert_array_equal(pos[pinned], solver.model.particle_q[pinned])


def test_two_layers_of_one_cloth_stay_apart_through_self_contact(tmp_path):
    """``test_cloth_self_contact`` (``PR/tests:1398-1448``): 200 steps of 1/300 s, the upper sheet falls and rests on
    the pinned lower one, inside the contact band.
    """
    scene = build_scene("two_layer", tmp_path=tmp_path, network_backend="triton", precision=PRECISION)
    solver = scene.nedo_solver
    start = solver.get_particles_pos().cpu().numpy()
    for _ in range(200):
        scene.step()
    pos, vel = solver.get_particles_pos().cpu().numpy(), solver.get_particles_vel().cpu().numpy()
    lower = len(pos) // 2
    margin = solver.options.self_contact_margin
    assert np.isfinite(pos).all()
    np.testing.assert_array_equal(pos[:lower], start[:lower])
    gap = pos[lower:, 2] - 0.5
    assert gap.max() < 0.02
    assert gap.min() > 0.2 * margin
    assert np.abs(vel[lower:, 2]).max() < 0.05


# ---------------------------------------------------------------------------------------------------------------------
# Repeatability and batches
# ---------------------------------------------------------------------------------------------------------------------


def test_steps_on_cuda_repeat_bit_for_bit(tmp_path):
    """Two runs of 30 NeDO steps of cloth_sphere's start (body contact, self-contact, Triton in TF32) give the same
    bits.
    """
    results = []
    for _ in range(2):
        scene = build_scene("cloth_sphere", network_backend="triton", precision=PRECISION)
        for _ in range(6):
            scene.step()
        results.append((scene.nedo_solver.get_particles_pos().cpu(), scene.nedo_solver.get_particles_vel().cpu()))
        scene.destroy()
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=0.0, atol=0.0)


def test_each_environment_of_a_batch_steps_on_cuda_as_a_scene_of_its_own(tmp_path):
    """Env b of a 3-env two_layer scene equals a 1-env scene given env b's velocities, bit for bit (self-contact,
    Triton in TF32).
    """
    n_envs, n_steps = 3, 10
    rng = np.random.default_rng(1)
    vel = torch.from_numpy(rng.uniform(-0.3, 0.3, (n_envs, 98, 3)).astype(np.float32))

    def run(envs):
        scene = build_scene(
            "two_layer", n_envs=len(envs), tmp_path=tmp_path, network_backend="triton", precision=PRECISION
        )
        solver = scene.nedo_solver
        solver.set_particles_vel(vel[envs])
        for _ in range(n_steps):
            scene.step()
        result = solver.get_particles_pos().cpu()
        scene.destroy()
        return result

    batch = run(list(range(n_envs)))
    for env in range(n_envs):
        torch.testing.assert_close(batch[env], run([env])[0], rtol=0.0, atol=0.0)


def test_a_step_reads_nothing_back_from_the_device(monkeypatch):
    """No host read inside a NeDO step: neither a quadrants synchronization nor a torch one, with body contact,
    self-contact and the Triton network (cloth_sphere). The first step compiles the kernels outside the check.
    """
    from quadrants.lang.impl import PyQuadrants

    scene = build_scene("cloth_sphere", network_backend="triton", precision=PRECISION)
    nedo_step(scene)

    def refuse(_runtime):
        raise AssertionError("a NeDO step synchronized with the device")

    monkeypatch.setattr(PyQuadrants, "sync", refuse)
    torch.cuda.set_sync_debug_mode("error")
    try:
        for _ in range(2):
            nedo_step(scene)
    finally:
        torch.cuda.set_sync_debug_mode("default")


# ---------------------------------------------------------------------------------------------------------------------
# Moving pins
# ---------------------------------------------------------------------------------------------------------------------


def test_a_corner_dragged_along_a_circle_lands_on_its_target_and_pulls_the_cloth():
    """Each scene step of three NeDO steps ends with the corner on its target, at the target's displacement over the
    step as velocity; the rest of the held edge stays, and the cloth next to the corner follows it, against the same
    cloth with the corner held still.
    """
    options = {"network_backend": "triton", "precision": PRECISION}
    still = run_drag([0.0], n_steps=8, batched=False, radius=0.0, **options)
    assert_drag_follows_targets(run_drag([0.0], n_steps=8, batched=False, **options), still)


def test_each_environment_drags_its_corner_as_a_scene_of_its_own():
    """Env b of a 3-env drag, each env on its own circle, equals a 1-env drag on env b's circle, bit for bit."""
    phases = [0.0, 1.0, 2.5]
    batch = run_drag(phases, n_steps=5, network_backend="triton", precision=PRECISION)
    assert_drag_follows_targets(batch)
    for env, phase in enumerate(phases):
        alone = run_drag([phase], n_steps=5, network_backend="triton", precision=PRECISION)
        for key in ("pos", "vel"):
            torch.testing.assert_close(batch[key][:, env], alone[key][:, 0], rtol=0.0, atol=0.0)
    assert not torch.equal(batch["pos"][-1, 0], batch["pos"][-1, 1])


# ---------------------------------------------------------------------------------------------------------------------
# The folded kernels and the captured network
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scene_name", "n_envs"), [("cloth_hang", 0), ("tet_drop", 0), ("cloth_sphere", 0), ("cloth_sphere", 3)]
)
def test_the_folded_step_on_cuda_has_the_bits_of_its_modules_launched_one_by_one(scene_name, n_envs):
    """The stepper's graph=True kernels and the captured Triton network, replayed, against the same modules launched
    one by one and the network called eagerly, after each of 10 steps; so replays are compared, not only the captures.
    """
    assert_folded_step_matches_module_by_module(
        scene_name, 10, n_envs=n_envs, network_backend="triton", precision=PRECISION
    )


@pytest.mark.parametrize("scene_name", ["cloth_sphere", "tet_drop"])
def test_a_step_duration_written_between_steps_reaches_every_folded_kernel(scene_name):
    """The folded kernels read the step duration from the 0-d array ``nedo_info.dt``. A duration written there after
    their graphs are captured (halved before step 4, then 1.5 times the start before step 7) gives the bits of the
    modules launched one by one with the new duration as a float, after each of 9 steps (body contact, and
    self-contact on cloth_sphere).
    """
    dt = FRAME_DT / SUBSTEPS
    assert_folded_step_matches_module_by_module(
        scene_name, 9, step_dt={3: 0.5 * dt, 6: 1.5 * dt}, network_backend="triton", precision=PRECISION
    )


#: The kernels (none of them serial) and host-to-device copies the GPU runs in one NeDO step of a one-env scene with
#: the Triton network in TF32, by case: (scene, options, kernels, copies). nsys counted the same before the stepper's
#: floats became 0-d arrays (S2.10 A). The gather storage of the self-contact force has one loop fewer than the
#: per-slot one (``"auto"`` at one env), and the force runs 10 times a step: in the restart and in 9 of the 10 commits.
#: Each extra P4 DAT refresh pass beyond 1 adds 13 loops (9 masked self-contact detection, 1 prepare, 2 planar
#: truncation, 1 apply) and 1 bound-launch argument copy, plus 1 split copy between pass 0 and P6, so
#: ``dat_init_max_passes=8`` adds 91 loops and 8 copies over ``dat_init_max_passes=1``.
STEP_WORK = {
    "cloth_hang": ("cloth_hang", {}, 168, 33),
    "cloth_sphere": ("cloth_sphere", {}, 322, 44),
    "cloth_sphere_single_pass": ("cloth_sphere", {"dat_init_max_passes": 1}, 231, 36),
    "cloth_sphere_gather": ("cloth_sphere", {"self_contact_force_storage": "gather"}, 312, 44),
    "tet_drop": ("tet_drop", {}, 181, 35),
}


@pytest.mark.parametrize("step", [nedo_step, nedo_step_untracked], ids=["tracked", "untracked"])
@pytest.mark.parametrize("case", STEP_WORK)
def test_a_step_launches_the_kernels_and_copies_it_did_with_floats_as_arguments(case, step):
    """Counted by torch.profiler, which sees the kernels inside CUDA graphs, over 4 steps after 3 that compile and
    capture; with the launch tracker recording (quadrants' own calls) and suspended as in a scene step (the bound
    launches).
    """
    scene_name, options, kernels, copies = STEP_WORK[case]
    scene = build_scene(scene_name, network_backend="triton", precision=PRECISION, **options)
    for _ in range(3):
        step(scene)
    torch.cuda.synchronize()
    n_steps = 4
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiler:
        for _ in range(n_steps):
            step(scene)
        torch.cuda.synchronize()
    names = [e.name for e in profiler.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    launched = [name for name in names if not name.startswith(("Memcpy", "Memset"))]
    serial = sorted({name for name in launched if name.endswith("_serial")})
    copied = [name for name in names if name.startswith("Memcpy HtoD")]
    other = sorted(set(names) - set(launched) - set(copied))
    assert not serial, f"serial kernels in a step of {scene_name}: {serial}"
    got = (len(launched) / n_steps, len(copied) / n_steps)
    assert got == (kernels, copies), (
        f"{scene_name}: {got[0]} kernels and {got[1]} host-to-device copies per step, expected {kernels} and "
        f"{copies}; other CUDA work: {other}"
    )
    scene.destroy()


# ---------------------------------------------------------------------------------------------------------------------
# Bound launches
# ---------------------------------------------------------------------------------------------------------------------


def _took_the_bound_path(scene) -> bool:
    """Whether the stepper's update launch kept a launch context, which only its bound path does."""
    return bool(scene.nedo_solver.stepper._launch_update._contexts)


def test_two_dragged_cloths_stepped_in_turn_with_bound_launches_give_the_bits_of_quadrants_calls():
    """Two dragged cloths, each corner on its own circle, stepped in turn through ``scene.step()`` with bound launches
    (the same kernels on two sets of arrays), each against the same drag with ``bound_launches=False``, after each of
    5 scene steps of 3 NeDO steps with a moving pin.
    """
    options = {"network_backend": "triton", "precision": PRECISION}
    phases, n_steps = (0.0, 2.5), 5
    plain = [run_drag([phase], n_steps=n_steps, batched=False, bound_launches=False, **options) for phase in phases]
    scenes = [dragged_cloth(bound_launches=True, **options) for _ in phases]
    try:
        for k in range(1, n_steps + 1):
            for (scene, corner), phase in zip(scenes, phases, strict=True):
                scene.nedo_solver.set_pin_targets(circle_target(k, [phase]), particles_idx=[corner])
                scene.step()
            for (scene, _), want in zip(scenes, plain, strict=True):
                solver = scene.nedo_solver
                torch.testing.assert_close(solver.get_particles_pos().cpu(), want["pos"][k - 1, 0], rtol=0.0, atol=0.0)
                torch.testing.assert_close(solver.get_particles_vel().cpu(), want["vel"][k - 1, 0], rtol=0.0, atol=0.0)
        assert all(_took_the_bound_path(scene) for scene, _ in scenes)
    finally:
        for scene, _ in scenes:
            scene.destroy()


def test_the_cloth_on_the_sphere_with_bound_launches_steps_with_the_bits_of_quadrants_calls():
    """Body contact and self-contact through ``scene.step()``: every array a NeDO step writes, with
    ``bound_launches`` on and off, after each of 3 scene steps of 5 NeDO steps.
    """
    options = {"network_backend": "triton", "precision": PRECISION}
    bound = build_scene("cloth_sphere", bound_launches=True, **options)
    plain = build_scene("cloth_sphere", bound_launches=False, **options)
    try:
        for step in range(3):
            bound.step()
            plain.step()
            got, want = step_arrays(bound), step_arrays(plain)
            differ = [name for name in want if not np.array_equal(got[name], want[name], equal_nan=True)]
            assert not differ, f"scene step {step + 1}: bound launches differ in {differ}"
        assert _took_the_bound_path(bound)
    finally:
        bound.destroy()
        plain.destroy()
