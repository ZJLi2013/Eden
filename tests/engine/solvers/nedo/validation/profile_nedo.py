r"""Per-phase breakdown of one NeDO step on CUDA: calls, CUDA launches and GPU time of each phase of spec section 1.

Two parts. ``run`` builds a recorded scene (Triton TF32 network, one env), steps it 50 times outside the capture (the
first compiles), then steps it ``--steps`` times between ``cudaProfilerStart`` and ``cudaProfilerStop`` with an NVTX
range around each NeDO step and each phase. The ranges come from wrapping the stepper module's kernels (each the
folded loops of a phase) and the network, so the step is the stepper's own ``step`` and nothing of it is copied here.
``analyze`` reads the ``nsys`` export and attributes every kernel, memset and memcpy to the innermost range open on its
launching thread when its launch call started (matched by CUPTI correlation id)::

    nsys profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \\
        -o cloth_hang uv run --no-sync python -m tests.engine.solvers.nedo.validation.profile_nedo run --scene cloth_hang
    nsys export --type sqlite -o cloth_hang.sqlite cloth_hang.nsys-rep
    uv run --no-sync python -m tests.engine.solvers.nedo.validation.profile_nedo analyze cloth_hang.sqlite

Kernel durations under nsys are the GPU's own; range (CPU) times include the profiler's overhead per launch. Without
``--cuda-graph-trace=node`` nsys records a ``graph=True`` kernel's replay as one graph, not its kernels; with it, each
kernel of the graph carries the correlation id of the graph launch and lands in the range of that launch.
``host_launches_per_step`` counts the kernel and graph launches the host makes, ``kernels_per_step`` the kernels the
GPU runs.
"""

import argparse
import functools
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

WARMUP_STEPS = 50
STEP_RANGE = "nedo step"
OUTSIDE = "outside the stepper (colliders)"
#: Driver and runtime calls that launch work on the GPU: a kernel or a CUDA graph
LAUNCH_CALLS = ("cuLaunchKernel", "cuGraphLaunch", "cudaLaunchKernel", "cudaGraphLaunch")


def _nvtx(name: str, call):
    import torch

    @functools.wraps(call)
    def wrapped(*args, **kwargs):
        torch.cuda.nvtx.range_push(name)
        try:
            return call(*args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()

    return wrapped


def instrument(stepper) -> None:
    """Wrap the phases of ``stepper.step`` in NVTX ranges named after spec section 1: the stepper module's kernels (each
    the folded loops of a phase), the stepper's launches where it has them, and the network.

    A launch binds a kernel to its arguments at build, so it holds the module's kernel from before this wrap. Both are
    wrapped so that one function serves both kinds of stepper. A stepper from before the launches (the snapshots of
    the S2.8 and A rows) calls every module kernel by name. One with launches calls only the step start by name, and
    the rest through its launches.
    """
    import eden.engine.solvers.nedo.stepper as stepper_module

    stepper._network = _nvtx("P7 network", stepper._network)
    for kernel, name in (
        ("kernel_nedo_detect_self_contact", "P2 self-contact detection"),
        ("kernel_nedo_step_start", "P2/P4 step start"),
        ("kernel_nedo_step_start_with_bodies", "P2/P4 step start"),
        ("kernel_nedo_truncate", "P4 truncation"),
        ("kernel_nedo_self_contact_restart", "P4/P6 truncation, detection, first self-contact force"),
        ("kernel_nedo_iteration_inputs", "P7 inputs"),
        ("kernel_nedo_iteration_inputs_with_bodies", "P7 inputs"),
        ("kernel_nedo_iteration_update", "P7 update"),
        ("kernel_nedo_iteration_commit", "P7 commit"),
        ("kernel_nedo_iteration_commit_with_self_contact", "P7 commit"),
        ("kernel_nedo_step_end", "P9/P10 step end"),
    ):
        setattr(stepper_module, kernel, _nvtx(name, getattr(stepper_module, kernel)))
    for attribute, name in (
        ("_launch_detect_pairs", "P2 self-contact detection"),
        ("_launch_truncate", "P4 truncation"),
        ("_launch_restart", "P4/P6 truncation, detection, first self-contact force"),
        ("_launch_inputs", "P7 inputs"),
        ("_launch_update", "P7 update"),
        ("_launch_commit", "P7 commit"),
        ("_launch_end", "P9/P10 step end"),
    ):
        launch = getattr(stepper, attribute, None)
        if isinstance(launch, dict):
            setattr(stepper, attribute, {key: _nvtx(name, call) for key, call in launch.items()})
        elif launch is not None:
            setattr(stepper, attribute, _nvtx(name, launch))
    stepper.step = _nvtx("stepper", stepper.step)


def run(
    scene_name: str, steps: int, hang_cells: int, n_envs: int = 0, untracked: bool = False, warmup: int = WARMUP_STEPS
) -> None:
    import genesis as gs
    import quadrants as qd
    import torch

    import eden as en  # noqa: F401

    gs.init(backend=gs.gpu, precision="32", seed=0, logging_level="warning", theme="raw")
    from tests.engine.solvers.nedo.recorded_scenes import build_scene, nedo_step, nedo_step_untracked

    step = nedo_step_untracked if untracked else nedo_step

    scene = build_scene(scene_name, n_envs=n_envs, hang_cells=hang_cells, network_backend="triton", precision="tf32")
    for _ in range(warmup):
        step(scene)
    instrument(scene.nedo_solver.stepper)
    for _ in range(3):  # the wrappers' first calls
        step(scene)
    qd.sync()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    for _ in range(steps):
        torch.cuda.nvtx.range_push(STEP_RANGE)
        step(scene)
        torch.cuda.nvtx.range_pop()
    qd.sync()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def _strings(db) -> dict[int, str]:
    return dict(db.execute("SELECT id, value FROM StringIds"))


def _launch_shape(grid_x: int, grid_y: int, grid_z: int, block_x: int, block_y: int, block_z: int) -> str:
    """``<<<grid, block>>>`` with every dimension above one, e.g. ``<<<69x1024, 128>>>`` for a grid 69 wide and 1024
    tall: a launch whose grid grows along y with the env count must not read as a fixed grid.
    """

    def dims(x: int, y: int, z: int) -> str:
        return "x".join(str(d) for d in ((x, y, z) if z > 1 else (x, y) if y > 1 else (x,)))

    return f"<<<{dims(grid_x, grid_y, grid_z)}, {dims(block_x, block_y, block_z)}>>>"


def analyze(path: Path) -> dict:
    """Per phase and per NeDO step: range calls, CUDA kernels, memsets and memcpys, GPU and range time; and the
    kernels of each phase by GPU time.
    """
    db = sqlite3.connect(path)
    strings = _strings(db)
    ranges = defaultdict(list)  # thread -> [(start, end, name)]
    for start, end, text, text_id, tid in db.execute(
        "SELECT start, end, text, textId, globalTid FROM NVTX_EVENTS WHERE end IS NOT NULL"
    ):
        ranges[tid].append((start, end, text if text is not None else strings[text_id]))
    launches = {}
    for correlation, start, tid, name_id in db.execute(
        "SELECT correlationId, start, globalTid, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME"
    ):
        launches[correlation] = (start, tid, strings[name_id])

    def phase_of(correlation: int) -> str:
        start, tid, _ = launches[correlation]
        inside = [r for r in ranges[tid] if r[0] <= start <= r[1]]
        if not inside:
            return "outside any range"
        name = min(inside, key=lambda r: r[1] - r[0])[2]
        return OUTSIDE if name == STEP_RANGE else ("stepper (between phases)" if name == "stepper" else name)

    n_steps = sum(1 for rs in ranges.values() for r in rs if r[2] == STEP_RANGE)
    phases = defaultdict(
        lambda: {"kernels": 0, "serial": 0, "memsets": 0, "memcpys": 0, "gpu_ns": 0, "by_kernel": defaultdict(int)}
    )
    grids = defaultdict(lambda: [0, 0])  # launch shape -> [launches, ns]
    for correlation, start, end, name_id, *dims in db.execute(
        "SELECT correlationId, start, end, demangledName, gridX, gridY, gridZ, blockX, blockY, blockZ"
        " FROM CUPTI_ACTIVITY_KIND_KERNEL"
    ):
        shape = _launch_shape(*dims)
        p = phases[phase_of(correlation)]
        name = strings[name_id]
        p["kernels"] += 1
        p["serial"] += name.endswith("_serial")
        p["gpu_ns"] += end - start
        p["by_kernel"][f"{name} {shape}"] += end - start
        grids[shape][0] += 1
        grids[shape][1] += end - start
    for table, key in (("CUPTI_ACTIVITY_KIND_MEMSET", "memsets"), ("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpys")):
        exists = db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
        if exists:
            for correlation, start, end in db.execute(f"SELECT correlationId, start, end FROM {table}"):
                p = phases[phase_of(correlation)]
                p[key] += 1
                p["gpu_ns"] += end - start
    range_ns, range_calls = defaultdict(int), defaultdict(int)
    for rs in ranges.values():
        for start, end, name in rs:
            range_ns[name] += end - start
            range_calls[name] += 1
    api = defaultdict(int)
    for start, tid, name in launches.values():
        api[name] += 1

    def per_step(x):
        return x / n_steps

    table = {}
    for name, p in sorted(phases.items(), key=lambda kv: -kv[1]["gpu_ns"]):
        table[name] = {
            "calls_per_step": per_step(range_calls.get(name, 0)),
            "kernels_per_step": per_step(p["kernels"]),
            "serial_kernels_per_step": per_step(p["serial"]),
            "memsets_per_step": per_step(p["memsets"]),
            "memcpys_per_step": per_step(p["memcpys"]),
            "gpu_us_per_step": per_step(p["gpu_ns"]) / 1e3,
            "range_us_per_step": per_step(range_ns.get(name, 0)) / 1e3,
            "top_kernels_us_per_step": {
                k: per_step(v) / 1e3 for k, v in sorted(p["by_kernel"].items(), key=lambda kv: -kv[1])[:6]
            },
        }
    total_gpu = sum(p["gpu_ns"] for p in phases.values())
    return {
        "steps": n_steps,
        "step_range_us": per_step(range_ns[STEP_RANGE]) / 1e3,
        "gpu_busy_us_per_step": per_step(total_gpu) / 1e3,
        "kernels_per_step": per_step(sum(p["kernels"] for p in phases.values())),
        "memsets_per_step": per_step(sum(p["memsets"] for p in phases.values())),
        "memcpys_per_step": per_step(sum(p["memcpys"] for p in phases.values())),
        "serial_kernels_per_step": per_step(sum(p["serial"] for p in phases.values())),
        "host_launches_per_step": per_step(sum(n for name, n in api.items() if name.startswith(LAUNCH_CALLS))),
        "api_calls_per_step": {k: per_step(v) for k, v in sorted(api.items(), key=lambda kv: -kv[1])},
        "launch_shapes_per_step": {
            shape: {"kernels": per_step(n), "gpu_us": per_step(ns) / 1e3}
            for shape, (n, ns) in sorted(grids.items(), key=lambda kv: -kv[1][1])
        },
        "phases": table,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--scene", required=True)
    run_parser.add_argument("--steps", type=int, default=20)
    run_parser.add_argument("--hang-cells", type=int, default=32)
    run_parser.add_argument("--warmup", type=int, default=WARMUP_STEPS)
    run_parser.add_argument("--envs", type=int, default=0, help="0: one unbatched env")
    run_parser.add_argument(
        "--untracked", action="store_true", help="step with the launch tracker suspended, as a scene step"
    )
    analyze_parser = sub.add_parser("analyze")
    analyze_parser.add_argument("sqlite", type=Path)
    analyze_parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        run(args.scene, args.steps, args.hang_cells, args.envs, untracked=args.untracked, warmup=args.warmup)
    else:
        result = analyze(args.sqlite)
        text = json.dumps(result, indent=1)
        if args.out:
            args.out.write_text(text)
        print(text)


if __name__ == "__main__":
    main()
