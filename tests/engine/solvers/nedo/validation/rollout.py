"""Rollouts of the recorded scenes and their distance from the PR's CUDA runs at every saved step.

The PR's runs separate over a rollout too, so each step's distance is set beside the PR's own spreads at that step
(``spreads.<scene>`` of ``recordings/manifest.json``, defined in its ``spread_definitions``):

- ``tf32_spread``: the PR's TF32 runs about their mean (run to run, one backend);
- ``cpu_fp32_vs_tf32_mean``: the PR's CPU float32 run from that mean (one code, two backends), the closest analogue of
  the port, whose Triton TF32 network rounds differently from torch's;
- ``step_tolerance``: 3x the largest of the four spreads, the S1.8 rule.

The port's distance is measured from the mean of the five TF32 runs, like every spread but the CUDA float32 ones.

Run as a script to print the statistics as JSON (CUDA, Triton TF32 network)::

    uv run --no-sync python -m tests.engine.solvers.nedo.validation.rollout --out stats.json
"""

import argparse
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from tests.engine.solvers.nedo.recorded_scenes import (
    FRAME_DT,
    RECORDINGS,
    SUBSTEPS,
    build_scene,
    load_recording,
    nedo_step,
    write_moving_box_poses,
)

#: Spreads of the manifest set beside the port's distance (positions; the velocity keys end in ``_qd_mps``).
PR_SPREADS = ("tf32_spread", "cpu_fp32_vs_tf32_mean", "cuda_fp32_spread", "cpu_vs_cuda_fp32", "step_tolerance")
#: Steps of the drift summary.
SUMMARY_STEPS = (1, 10, 30, 60, 100, 200)

# The moving box of cloth_moving_box (``tools/record_pr8.py``: BOX_START, BOX_VELOCITY, BOX_AXIS, BOX_OMEGA).
BOX_START = (0.0, 0.0, 0.10)
BOX_VELOCITY = (0.0, 0.2, 0.05)
BOX_AXIS = (0.2, 0.1, 1.0)
BOX_OMEGA = 1.5


def manifest_spreads(scene: str) -> dict:
    """``spreads.<scene>`` of the recordings manifest."""
    return json.loads((RECORDINGS / "manifest.json").read_text())["spreads"][scene]


def moving_box_pose(t: float) -> tuple[np.ndarray, np.ndarray]:
    """Position and quaternion (w, x, y, z) of the moving box at time ``t`` [s], in float32 as the recorder's Warp
    calls build them (``record_pr8.box_pose``): position in float64 then rounded, axis normalised and the half-angle
    sine and cosine in float32.
    """
    position = np.array([BOX_START[i] + BOX_VELOCITY[i] * t for i in range(3)], dtype=np.float32)
    axis = np.array(BOX_AXIS, dtype=np.float32)
    axis = axis / np.sqrt(np.sum(axis * axis, dtype=np.float32), dtype=np.float32)
    half = np.float32(np.float32(BOX_OMEGA * t) * np.float32(0.5))
    quat = np.concatenate([[np.cos(half, dtype=np.float32)], axis * np.sin(half, dtype=np.float32)]).astype(np.float32)
    return position, quat


def step_scene(scene_name: str, scene, n: int) -> None:
    """NeDO step ``n`` (from 1) of a recorded scene; cloth_moving_box's box moves from t = (n - 1) dt to n dt, with
    the recorder's float64 dt (``FRAME_DT / SUBSTEPS``), which gives its poses bit for bit.
    """
    if scene_name == "cloth_moving_box":
        dt = FRAME_DT / SUBSTEPS
        write_moving_box_poses(scene, moving_box_pose((n - 1) * dt), moving_box_pose(n * dt))
    else:
        nedo_step(scene)


def run_rollout(scene_name: str, steps: list[int], tmp_path: Path, **options) -> tuple[np.ndarray, np.ndarray]:
    """Positions and velocities of a recorded scene after each of ``steps`` (sorted), [len(steps), P, 3]."""
    scene = build_scene(scene_name, tmp_path=tmp_path, **options)
    solver = scene.nedo_solver
    wanted = set(steps)
    q, qd = [], []
    for n in range(1, max(steps) + 1):
        step_scene(scene_name, scene, n)
        if n in wanted:
            q.append(solver.get_particles_pos().cpu().numpy())
            qd.append(solver.get_particles_vel().cpu().numpy())
    scene.destroy()
    return np.stack(q), np.stack(qd)


def tf32_mean(scene: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The saved steps of the PR's TF32 runs and their mean positions and velocities at each."""
    runs = [load_recording(scene, f"cuda-tf32-compiled-run{i}") for i in range(5)]
    steps = runs[0]["rollout/steps"].numpy()
    q = torch.stack([r["rollout/particle_q"] for r in runs]).double().mean(0).numpy()
    qd = torch.stack([r["rollout/particle_qd"] for r in runs]).double().mean(0).numpy()
    return steps, q, qd


def max_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per step, the largest per-particle distance between ``a`` and ``b`` ([S, P, 3] each)."""
    return np.linalg.norm(a.astype(np.float64) - b, axis=-1).max(axis=-1)


def rollout_statistics(scene: str, tmp_path: Path, **options) -> dict:
    """The port's distance from the PR's TF32 mean at every saved step, the PR's spreads there, and a summary."""
    steps, mean_q, mean_qd = tf32_mean(scene)
    spreads = manifest_spreads(scene)
    if list(spreads["steps"]) != steps.tolist():
        raise ValueError(f"{scene}: the manifest's steps {spreads['steps']} differ from the recordings' {steps}")
    q, qd = run_rollout(scene, steps.tolist(), tmp_path, **options)
    if not (np.isfinite(q).all() and np.isfinite(qd).all()):
        raise ValueError(f"{scene}: the port's rollout is not finite")
    stats = {
        "steps": steps.tolist(),
        "port_q_m": max_distance(q, mean_q).tolist(),
        "port_qd_mps": max_distance(qd, mean_qd).tolist(),
    }
    for key in PR_SPREADS:
        stats[f"pr_{key}_q_m"] = spreads[f"{key}_q_m"]
        stats[f"pr_{key}_qd_mps"] = spreads[f"{key}_qd_mps"]
    stats["summary"] = summarize(stats)
    return stats


def summarize(stats: dict) -> dict:
    """Where the port leaves the step tolerance, and its distance against the PR's spreads over the rollout."""
    steps = stats["steps"]
    port, tol = np.array(stats["port_q_m"]), np.array(stats["pr_step_tolerance_q_m"])
    port_v, tol_v = np.array(stats["port_qd_mps"]), np.array(stats["pr_step_tolerance_qd_mps"])
    cross = np.array(stats["pr_cpu_fp32_vs_tf32_mean_q_m"])
    run = np.array(stats["pr_tf32_spread_q_m"])
    outside = [s for s, p, t in zip(steps, port, tol, strict=True) if p > t]
    outside_v = [s for s, p, t in zip(steps, port_v, tol_v, strict=True) if p > t]
    at = {s: steps.index(s) for s in SUMMARY_STEPS if s in steps}
    return {
        "steps_within_tolerance_q": len(steps) - len(outside),
        "steps_within_tolerance_qd": len(steps) - len(outside_v),
        "saved_steps": len(steps),
        "first_step_outside_tolerance_q": outside[0] if outside else None,
        "first_step_outside_tolerance_qd": outside_v[0] if outside_v else None,
        "max_port_over_tolerance_q": float((port / tol).max()),
        "max_port_over_tolerance_qd": float((port_v / tol_v).max()),
        "port_over_pr_cpu_vs_tf32_mean_q": {s: float(port[i] / cross[i]) for s, i in at.items()},
        "port_over_pr_tf32_spread_q": {s: float(port[i] / run[i]) for s, i in at.items()},
        "port_q_m": {s: float(port[i]) for s, i in at.items()},
        "pr_cpu_vs_tf32_mean_q_m": {s: float(cross[i]) for s, i in at.items()},
        "pr_tf32_spread_q_m": {s: float(run[i]) for s, i in at.items()},
        "growth_1_to_last_q": {
            "port": float(port[-1] / port[0]),
            "pr_cpu_vs_tf32_mean": float(cross[-1] / cross[0]),
            "pr_tf32_spread": float(run[-1] / run[0]),
        },
        "doubling_steps_q": {
            "port": _doubling_steps(steps, port),
            "pr_cpu_vs_tf32_mean": _doubling_steps(steps, cross),
            "pr_tf32_spread": _doubling_steps(steps, run),
        },
    }


def _doubling_steps(steps: list[int], distance: np.ndarray) -> float | None:
    """Steps per doubling of the distance, from a least-squares line through log2(distance) against the step;
    None when the distance does not grow.
    """
    slope = np.polyfit(np.array(steps, dtype=np.float64), np.log2(np.maximum(distance, 1e-30)), 1)[0]
    return float(1.0 / slope) if slope > 0.0 and math.isfinite(slope) else None


def main() -> None:
    import genesis as gs

    import eden as en  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenes", default="cloth_hang,cloth_sphere,tet_drop,two_layer,cloth_moving_box")
    parser.add_argument("--network", default="triton", choices=("triton", "quadrants"))
    parser.add_argument("--precision", default="auto", choices=("auto", "fp32", "tf32"))
    args = parser.parse_args()
    gs.init(backend=gs.gpu, precision="32", seed=0, logging_level="warning", theme="raw")
    stats = {}
    with tempfile.TemporaryDirectory() as tmp:
        for scene in args.scenes.split(","):
            stats[scene] = rollout_statistics(scene, Path(tmp), network_backend=args.network, precision=args.precision)
            print(scene, json.dumps(stats[scene]["summary"]), flush=True)
    args.out.write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
