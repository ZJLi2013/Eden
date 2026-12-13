"""Step time of the NeDO port at one environment on CUDA, next to the PR's in ``recordings/timing/pr8-rtx3080.json``.

The same scenes, step counts and idle-GPU guard as the PR's ``tools/time_pr8.py``: cloth_hang at 32, 100 and 316 cells
per side, cloth_sphere and tet_drop; 10 iterations, the Triton network in TF32 (the PR: tf32, compiled). Each scene
runs 50 NeDO steps of warm-up (the first compiles), then 3 repeats of 1000 steps (300 for cloth_hang_316), each between
two device synchronisations.

The guard (:func:`wait_idle`, :func:`clean_repeats`) goes by the GPU's compute processes, not its utilisation: the
desktop's graphics processes keep the utilisation at 25 to 35 % with nothing computing, and the outside test scripts
start and stop every minute or two. The GPU is idle once no compute process but this one has shown for 30 s (checked
every 5 s). A repeat is kept only if the compute processes are this one alone right before and right after it;
otherwise it is discarded and timed again once the GPU is idle again (at most 20 discards, then the run fails). The
utilisation seen while idle is recorded with each repeat as the background. A row reports the minimum, median and mean
over its clean repeats.

What is timed is the NeDO solver's part of a substep (``nedo_step``: reading the colliders and one NeDO step), with no
rigid substep and no graph capture; the PR replays one captured frame of 5 substeps. ``--untracked`` steps with
Genesis' launch tracker suspended, as a scene step runs its substeps (``nedo_step_untracked``); the stepper's bound
launches (``NedoOptions.bound_launches``) take their bound path only there. Run on the GPU it times::

    uv run --no-sync python -m tests.engine.solvers.nedo.validation.time_nedo --out timing.json
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import ClassVar

import numpy as np

from tests.engine.solvers.nedo.recorded_scenes import RECORDINGS, build_scene, nedo_step, nedo_step_untracked

IDLE_HOLD_S = 30.0
IDLE_POLL_S = 5.0
GUARD_TIMEOUT_S = 3600.0
MAX_DISCARDS = 20
#: ``NEDO_TIMING_GUARD=off`` turns the guard off, for a smoke run of the tools: every check then sees nothing, and each
#: repeat's guard reads ``{"guard": "off"}``. Its times are not timings.
GUARD = os.environ.get("NEDO_TIMING_GUARD", "on")
if GUARD not in ("on", "off"):
    raise ValueError(f"NEDO_TIMING_GUARD={GUARD!r}; it takes 'on' (the default) or 'off' (smoke runs only)")
WARMUP_STEPS = 50
#: Scene -> (recorded scene, cloth_hang cells, steps per repeat), as ``tools/time_pr8.py`` times them.
SCENES = {
    "cloth_hang_32": ("cloth_hang", 32, 1000),
    "cloth_hang_100": ("cloth_hang", 100, 1000),
    "cloth_hang_316": ("cloth_hang", 316, 300),
    "cloth_sphere": ("cloth_sphere", 32, 1000),
    "tet_drop": ("tet_drop", 32, 1000),
}


def _smi(*query: str) -> list[list[str]]:
    out = subprocess.run(
        ["nvidia-smi", *query, "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True
    ).stdout
    return [[field.strip() for field in line.split(",")] for line in out.strip().splitlines()]


def foreign_compute() -> dict[int, int]:
    """The compute processes on the GPU other than this one: pid -> memory [MB]."""
    return {int(pid): int(mb) for pid, mb in _smi("--query-compute-apps=pid,used_memory") if int(pid) != os.getpid()}


def gpu_utilisation() -> int:
    """The GPU's utilisation [%], graphics processes included."""
    return int(_smi("--query-gpu=utilization.gpu")[0][0])


class IdleWatch:
    """When the GPU was last seen without a foreign compute process in an unbroken run of checks (None: it was not
    at the last check), and the utilisation seen over that run.
    """

    since: ClassVar[float | None] = None
    utilisation: ClassVar[list[int]] = []

    @classmethod
    def check(cls) -> dict[int, int]:
        if GUARD == "off":
            return {}
        foreign = foreign_compute()
        if foreign:
            cls.since, cls.utilisation = None, []
        else:
            if cls.since is None:
                cls.since = time.time()
            cls.utilisation.append(gpu_utilisation())
        return foreign


def wait_idle() -> dict:
    """Wait until no foreign compute process has shown for ``IDLE_HOLD_S``; returns what the guard saw. A run of
    clean checks carries over from the last call, so back-to-back clean repeats wait no further.
    """
    if GUARD == "off":
        return {"guard": "off"}
    start = time.time()
    foreign_seen: set[int] = set()
    while True:
        foreign_seen |= set(IdleWatch.check())
        if IdleWatch.since is not None and time.time() - IdleWatch.since >= IDLE_HOLD_S:
            return {
                "waited_s": round(time.time() - start, 1),
                "foreign_pids_waited_out": sorted(foreign_seen),
                "background_util_pct": float(np.median(IdleWatch.utilisation[-7:])),
            }
        if time.time() - start > GUARD_TIMEOUT_S:
            raise RuntimeError(
                f"the GPU had a foreign compute process at least every {IDLE_HOLD_S:.0f} s for {GUARD_TIMEOUT_S:.0f} s "
                f"(pids seen: {sorted(foreign_seen)}); nothing was timed. Rerun once they are gone: "
                "nvidia-smi --query-compute-apps=pid,process_name --format=csv"
            )
        time.sleep(IDLE_POLL_S)


def clean_repeats(run_repeat, repeats: int, label: str) -> dict:
    """Time ``run_repeat()`` (returns ms per step) until ``repeats`` of its runs had no foreign compute process right
    before or right after them, each after :func:`wait_idle`. Returns the clean times, their minimum, median and mean,
    the guard of each, and the discarded times with the pids that discarded them.
    """
    per_step, guards, discarded = [], [], []
    while len(per_step) < repeats:
        guard = wait_idle()
        before = IdleWatch.check()
        ms = run_repeat()
        after = IdleWatch.check()
        if before or after:
            discarded.append({"ms": ms, "foreign_pids": sorted(set(before) | set(after))})
            print(f"{label}: discarded {ms:.3f} ms/step, foreign compute {discarded[-1]['foreign_pids']}", flush=True)
            if len(discarded) > MAX_DISCARDS:
                raise RuntimeError(
                    f"{label}: {len(discarded)} repeats discarded for foreign compute processes; nothing was recorded"
                )
            continue
        per_step.append(ms)
        guards.append(guard)
        print(f"{label}: {ms:.3f} ms/step {guard}", flush=True)
    return {
        "repeats_ms_per_step": per_step,
        "min_ms": float(np.min(per_step)),
        "median_ms": float(np.median(per_step)),
        "mean_ms": float(np.mean(per_step)),
        "guard": guards,
        "discarded": discarded,
    }


def time_scene(
    name: str, repeats: int = 3, untracked: bool = False, steps: int | None = None, warmup: int = WARMUP_STEPS
) -> dict:
    import quadrants as qd
    import torch

    scene_name, cells, scene_steps = SCENES[name]
    steps = steps or scene_steps
    step = nedo_step_untracked if untracked else nedo_step
    scene = build_scene(scene_name, hang_cells=cells)
    particles = scene.nedo_solver.n_particles
    for _ in range(warmup):
        step(scene)
    qd.sync()
    torch.cuda.synchronize()

    def run_repeat() -> float:
        qd.sync()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            step(scene)
        qd.sync()
        torch.cuda.synchronize()
        return 1e3 * (time.perf_counter() - t0) / steps

    timing = clean_repeats(run_repeat, repeats, name)
    scene.destroy()
    return {
        "scene": name,
        "particles": particles,
        "iterations": 10,
        "network": "triton",
        "precision": "tf32",
        "launch_tracker": "suspended" if untracked else "recording",
        "steps_per_repeat": steps,
        **timing,
    }


def main() -> None:
    import genesis as gs

    import eden as en  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenes", default=",".join(SCENES))
    parser.add_argument(
        "--untracked", action="store_true", help="step with the launch tracker suspended, as a scene step"
    )
    parser.add_argument("--steps", type=int, help="steps per repeat (default: the scene's, as the PR times it)")
    parser.add_argument("--warmup", type=int, default=WARMUP_STEPS)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    gs.init(backend=gs.gpu, precision="32", seed=0, logging_level="warning", theme="raw")
    reference = json.loads((RECORDINGS / "timing" / "pr8-rtx3080.json").read_text())["results"]
    results = {}
    for name in args.scenes.split(","):
        results[name] = time_scene(name, args.repeats, untracked=args.untracked, steps=args.steps, warmup=args.warmup)
        pr = reference.get(name)
        if pr is not None:
            results[name]["pr_median_ms"] = pr["median_ms"]
            results[name]["pr_mean_ms"] = pr["mean_ms"]
            results[name]["port_over_pr_median"] = results[name]["median_ms"] / pr["median_ms"]
        args.out.write_text(json.dumps({"gpu": torch_device_name(), "results": results}, indent=1))
    for name, r in results.items():
        print(
            f"{name:16s} {r['particles']:7d} port {r['median_ms']:8.3f} ms  PR {r.get('pr_median_ms', float('nan')):8.3f} ms"
        )


def torch_device_name() -> str:
    import torch

    return torch.cuda.get_device_name()


if __name__ == "__main__":
    main()
