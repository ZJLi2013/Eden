"""GPU rollouts of the recorded scenes with Triton against the PR's CUDA runs, at every saved step to
step 200: the port stays within the S1.8 step tolerance of that step, 3x the largest of the PR's own spreads there
(``validation/rollout.py``).
"""

import numpy as np
import pytest

from tests.engine.solvers.nedo.recorded_scenes import FRAME_DT, RECORDED_SCENES, RECORDINGS, SUBSTEPS, load_recording
from tests.engine.solvers.nedo.validation.rollout import moving_box_pose, rollout_statistics


def test_the_moving_box_poses_equal_the_recorded_ones_bit_for_bit():
    record = load_recording("cloth_moving_box", "cpu-fp32-run0")
    dt = FRAME_DT / SUBSTEPS
    for step in (1, 30, 60):
        for key, t in (("body_q_in", (step - 1) * dt), ("body_q_out", step * dt)):
            pose = record[f"step{step:03d}/pre/{key}"][0].numpy()
            position, quat = moving_box_pose(t)
            np.testing.assert_array_equal(position, pose[:3])
            np.testing.assert_array_equal(quat, pose[[6, 3, 4, 5]])


@pytest.mark.parametrize("scene_name", RECORDED_SCENES)
def test_a_rollout_stays_within_the_step_tolerance_at_every_saved_step(scene_name, tmp_path, genesis_on_gpu):
    if not (RECORDINGS / "manifest.json").is_file():
        pytest.skip(f"needs the PR 8 recordings manifest {RECORDINGS / 'manifest.json'} (task S1.0)")
    pytest.importorskip("triton")
    stats = rollout_statistics(scene_name, tmp_path, network_backend="triton", precision="auto")
    steps = np.array(stats["steps"])
    for kind in ("q_m", "qd_mps"):
        port, tolerance = np.array(stats[f"port_{kind}"]), np.array(stats[f"pr_step_tolerance_{kind}"])
        outside = port > tolerance
        assert not outside.any(), (
            f"{scene_name}: {kind} past the step tolerance at steps {steps[outside].tolist()}; at the first, "
            f"{port[outside][0]:.3e} against {tolerance[outside][0]:.3e}"
        )
