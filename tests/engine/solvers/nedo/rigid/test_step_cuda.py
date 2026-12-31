"""The coupled NeDO step of bodies and particles on CUDA and ROCm with the Triton network (task S3.7): the six rigid examples of
newton-neural PR 8 over their full rollouts, held to their own ``test_final`` and to the PR's babel CUDA runs, and
reruns and batches bit for bit.

A CUDA rollout cannot be held to the CPU recording: the PR's own CUDA runs part from it by up to 77 mm (rigid_chain,
spec 12.10). It is held instead to the mean final body origins of the PR's CUDA runs of the same number format,
within ``max(3 spread, 1.5 d)``: the spread is the largest distance of one CUDA run's body origin from that mean, and
``d`` the largest distance from it of any PR run, the CPU run included; the 1.5 allows one more sample of a cloud of
three or five runs. ``tools/extract_rigid_cuda_finals.py`` writes the mean and the bound to
``recordings/rigid-cuda-finals.pt``. The bound takes in the PR's CPU run because a swinging chain is chaotic: rigid_chain
amplifies a 1e-7 m difference into tens of mm over its 480 steps, in the PR's own reruns too
(``rigid/test_step.py::test_rigid_chain_parts_from_the_recording_no_faster_than_the_pr_from_itself``).
"""

import genesis as gs
import numpy as np
import pytest
import torch

from eden.engine.solvers.nedo.network.target import triton_precision
from tests.engine.solvers.nedo.rigid.examples import RECORDINGS, RIGID_EXAMPLES, build_rigid_example
from tests.engine.solvers.nedo.rigid.rollouts import EXAMPLE_STEPS, body_poses, example_criterion, run_example

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA or ROCm GPU", allow_module_level=True)
pytest.importorskip("eden.engine.solvers.nedo.network.triton", reason="needs the triton package")

#: The port's network precision and the config of the PR's babel runs it is held to.
CONFIGS = {"fp32": "cuda-fp32", "tf32": "cuda-tf32-compiled"}

pytestmark = pytest.mark.usefixtures("genesis_on_gpu")


def _cuda_finals() -> dict[str, torch.Tensor]:
    path = RECORDINGS / "rigid-cuda-finals.pt"
    if not path.is_file():
        pytest.skip(
            f"No {path}: set NEDO_PROGRESS (or NEDO_RECORDINGS) to the recordings of task S3.0, and run "
            "tools/extract_rigid_cuda_finals.py there once."
        )
    return torch.load(path, weights_only=True)


@pytest.mark.slow
@pytest.mark.parametrize("precision", list(CONFIGS))
@pytest.mark.parametrize("name", RIGID_EXAMPLES)
def test_the_example_ends_among_the_pr_cuda_runs(name, precision, tmp_path):
    """Each example over its full rollout passes its ``test_final``, and every final body origin is within
    ``max(3 spread, 1.5 d)`` of the mean of the PR's CUDA runs of the same precision (module docstring).
    """
    if precision == "tf32" and triton_precision("auto", gs.device) != "tf32":
        pytest.skip("TF32 products unavailable on this GPU")
    finals = _cuda_finals()
    config = CONFIGS[precision]
    scene, entities, _ = build_rigid_example(
        name, tmp_path, options={"network_backend": "triton", "precision": precision}
    )
    assert scene.nedo_solver.stepper.network_backend == "triton"
    run_example(scene, entities, name, EXAMPLE_STEPS[name])
    result = example_criterion(scene.nedo_solver, name)
    assert result["pass"], f"{name} ({precision}) fails {result['failed']} after {EXAMPLE_STEPS[name]} steps: {result}"
    mean = finals[f"{name}/{config}/mean_body_pos"].numpy()
    spread = float(finals[f"{name}/{config}/final_spread_m"])
    cpu_distance = float(finals[f"{name}/{config}/cpu_distance_m"])
    bound = float(finals[f"{name}/{config}/final_bound_m"])
    distance = np.linalg.norm(body_poses(scene.nedo_solver)[:, :3] - mean, axis=-1)
    print(f"{name} {precision}: {result}; {1000 * distance.max():.3f} mm from the mean, bound {1000 * bound:.3f} mm")
    assert distance.max() <= bound, (
        f"{name} ({precision}): a final body origin is {1000 * distance.max():.2f} mm from the mean of the PR's "
        f"{config} runs, beyond the bound of {1000 * bound:.2f} mm (3 x their spread of {1000 * spread:.2f} mm, or "
        f"1.5 x the PR CPU run's {1000 * cpu_distance:.2f} mm); per body {np.round(1000 * distance, 2).tolist()} mm"
    )


def _state(solver) -> list[np.ndarray]:
    bodies = solver.nedo_bodies
    history = solver.structs.rigid_optimizer.history
    arrays = [bodies.q.to_numpy(), bodies.q_prev.to_numpy(), bodies.vel.to_numpy(), history.log_scale.to_numpy()]
    if solver.n_particles:
        arrays += [solver.nedo_state.particles.pos.to_numpy(), solver.nedo_state.particles.vel.to_numpy()]
    return arrays


@pytest.mark.skipif(torch.version.hip is not None, reason="The bound rigid contact graph requires CUDA.")
def test_bound_rigid_step_matches_individual_launches(tmp_path):
    """Compare the contact graph and combined update against the same functions launched separately."""
    states = []
    for bound in (False, True):
        scene, entities, _ = build_rigid_example(
            "box_stack", tmp_path, options={"bound_launches": bound, "precision": "tf32"}
        )
        try:
            assert (scene.nedo_solver.stepper.rigid._pair_forces is not None) == bound
            run_example(scene, entities, "box_stack", 80)
            states.append(_state(scene.nedo_solver))
        finally:
            scene.destroy()
    for a, b in zip(*states, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("name", ["box_stack", "grasp"])
def test_reruns_give_the_same_bits(name, tmp_path):
    """Two runs of 40 steps from a reset end with the same bits."""
    scene, entities, _ = build_rigid_example(name, tmp_path, options={"network_backend": "triton"})
    assert scene.nedo_solver.stepper.network_backend == "triton"
    run_example(scene, entities, name, 40)
    first = _state(scene.nedo_solver)
    scene.reset()
    run_example(scene, entities, name, 40)
    for a, b in zip(_state(scene.nedo_solver), first, strict=True):
        np.testing.assert_array_equal(a, b)


def test_an_environment_alone_gives_its_bits_in_a_batch(tmp_path):
    """The grasp scene in a batch of 4 environments, the gripper started at a different place in each: environment 2
    has the bits of the same scene of one environment started where environment 2 is.
    """
    n_envs, b = 4, 2
    batch, batch_entities, _ = build_rigid_example(
        "grasp", tmp_path, n_envs=n_envs, options={"network_backend": "triton"}
    )
    gripper = batch_entities[-1]
    start = gripper.get_links_pos()
    offsets = torch.tensor(
        [[0.002 * e, -0.001 * e, 0.003 * e] for e in range(n_envs)], dtype=start.dtype, device=start.device
    )[:, None, :]
    gripper.set_links_pose(pos=start + offsets)
    run_example(batch, batch_entities, "grasp", 40)
    alone, alone_entities, _ = build_rigid_example("grasp", tmp_path, options={"network_backend": "triton"})
    gripper = alone_entities[-1]
    gripper.set_links_pose(pos=gripper.get_links_pos() + offsets[b])
    run_example(alone, alone_entities, "grasp", 40)
    np.testing.assert_array_equal(body_poses(batch.nedo_solver, b), body_poses(alone.nedo_solver))
    np.testing.assert_array_equal(
        batch.nedo_solver.nedo_state.particles.pos.to_numpy()[:, b],
        alone.nedo_solver.nedo_state.particles.pos.to_numpy()[:, 0],
    )
