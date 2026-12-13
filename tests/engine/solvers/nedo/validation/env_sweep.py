"""Step time of the NeDO port against the number of environments on CUDA (task S2.7): cloth_hang_32 and tet_drop at
1, 16, 256, 1024 and 4096 envs, the Triton TF32 network, 10 iterations.

The method of ``time_nedo.py`` (the NeDO part of a substep, its idle-GPU guard, 3 clean repeats, minimum, median and
mean), with the steps of a repeat chosen from a 5-step probe so that a repeat lasts about 2 s (at most 1000 steps).
Every count is a batched scene (``n_envs`` = the count, 1 included). A count that runs out of device memory is recorded as such and the
sweep goes on. Throughput is env-steps per second, ``n_envs * 1000 / median_ms``. ``--untracked`` steps with
Genesis' launch tracker suspended, as a scene step runs its substeps (see ``time_nedo.py``)::

    uv run --no-sync python -m tests.engine.solvers.nedo.validation.env_sweep --out sweep.json
"""

import argparse
import json
import time
from pathlib import Path

from tests.engine.solvers.nedo.recorded_scenes import build_scene, nedo_step, nedo_step_untracked
from tests.engine.solvers.nedo.validation.time_nedo import WARMUP_STEPS, clean_repeats

SCENES = {"cloth_hang_32": ("cloth_hang", 32), "tet_drop": ("tet_drop", 32)}
ENVS = (1, 16, 256, 1024, 4096)
REPEAT_S, MAX_STEPS, MIN_STEPS = 2.0, 1000, 10


def time_envs(name: str, n_envs: int, repeats: int = 3, untracked: bool = False) -> dict:
    import quadrants as qd
    import torch

    def sync():
        qd.sync()
        torch.cuda.synchronize()

    step = nedo_step_untracked if untracked else nedo_step
    scene_name, cells = SCENES[name]
    scene = build_scene(scene_name, n_envs=n_envs, hang_cells=cells)
    particles = scene.nedo_solver.n_particles
    for _ in range(WARMUP_STEPS if n_envs <= 256 else 10):
        step(scene)
    sync()
    t0 = time.perf_counter()
    for _ in range(5):
        step(scene)
    sync()
    probe_s = (time.perf_counter() - t0) / 5
    steps = int(min(MAX_STEPS, max(MIN_STEPS, REPEAT_S / probe_s)))

    def run_repeat() -> float:
        sync()
        t0 = time.perf_counter()
        for _ in range(steps):
            step(scene)
        sync()
        return 1e3 * (time.perf_counter() - t0) / steps

    timing = clean_repeats(run_repeat, repeats, f"{name} {n_envs} envs")
    finite = bool(torch.isfinite(scene.nedo_solver.get_particles_pos()).all())
    memory_mb = torch.cuda.max_memory_allocated() / 2**20
    scene.destroy()
    median = timing["median_ms"]
    result = {
        "scene": name,
        "n_envs": n_envs,
        "launch_tracker": "suspended" if untracked else "recording",
        "particles_per_env": particles,
        "steps_per_repeat": steps,
        **timing,
        "env_steps_per_s": n_envs * 1e3 / median,
        "finite": finite,
        "torch_max_allocated_mb": memory_mb,
    }
    print(f"{name} {n_envs:5d} envs: {median:9.3f} ms/step, {result['env_steps_per_s']:12.0f} env-steps/s", flush=True)
    return result


def main() -> None:
    import genesis as gs

    import eden as en  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenes", default=",".join(SCENES))
    parser.add_argument("--envs", default=",".join(map(str, ENVS)))
    parser.add_argument(
        "--untracked", action="store_true", help="step with the launch tracker suspended, as a scene step"
    )
    args = parser.parse_args()
    gs.init(backend=gs.gpu, precision="32", seed=0, logging_level="warning", theme="raw")
    import torch

    results = []
    for name in args.scenes.split(","):
        for n_envs in map(int, args.envs.split(",")):
            try:
                results.append(time_envs(name, n_envs, untracked=args.untracked))
            except Exception as error:  # a count past the device memory is a result of the sweep, not a failure of it
                if "out of memory" not in str(error).lower() and "OUT_OF_MEMORY" not in str(error):
                    raise
                results.append({"scene": name, "n_envs": n_envs, "error": str(error)[:300]})
                print(f"{name} {n_envs:5d} envs: out of device memory", flush=True)
            torch.cuda.empty_cache()
            args.out.write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "results": results}, indent=1))


if __name__ == "__main__":
    main()
