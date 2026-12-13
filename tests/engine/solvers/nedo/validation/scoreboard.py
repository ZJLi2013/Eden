"""The stage 2 scoreboard (task S2.7): step time, host time and GPU time per phase of cloth_hang_32, cloth_sphere and
tet_drop at one env on the 3080, one row per landing, kept in ``data/S2.7.json``.

Each row runs ``time_nedo.py`` (its idle-GPU guard, 3 clean repeats, minimum, median and mean) and ``profile_nedo.py``
under ``nsys`` (20 profiled steps, the kernels of graph replays included; GPU µs, kernels and serial kernels per
phase, host launches), each in a process of its own. Each scene gets two clean captures, each after the guard; a
capture with a foreign compute process right before or after it is discarded and taken again. Of the two, the capture
with less GPU time is kept: a kernel only gets slower when another process shares the GPU, and the guard does not see
a burst that starts and ends inside the 20 steps::

    uv run --no-sync python -m tests.engine.solvers.nedo.validation.scoreboard --label "S2.3 stepper static bounds"

A row with the label of an earlier row replaces it.
"""

import argparse
import datetime
import json
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

from tests.engine.solvers.nedo.validation.time_nedo import GUARD, MAX_DISCARDS, IdleWatch, wait_idle

PROGRESS = Path(os.environ.get("NEDO_PROGRESS", "<NEDO_PROGRESS unset>"))
SCOREBOARD = PROGRESS / "data" / "S2.7.json"
SCENES = {"cloth_hang_32": ("cloth_hang", 32), "cloth_sphere": ("cloth_sphere", 32), "tet_drop": ("tet_drop", 32)}
REPO = Path(__file__).resolve().parents[5]


def run(command: list[str], **kwargs) -> None:
    env = dict(os.environ, PYTHONPATH=str(REPO))
    subprocess.run(command, check=True, cwd=REPO, env=env, **kwargs)


def profile(
    scene: str, cells: int, folder: Path, attempt: int, untracked: bool, steps: int, warmup: int | None
) -> dict:
    report = folder / f"{scene}_{attempt}"
    run(
        [
            "nsys", "profile", "-t", "cuda,nvtx", "--cuda-graph-trace=node", "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop", "--force-overwrite=true", "-o", str(report), sys.executable, "-m",
            "tests.engine.solvers.nedo.validation.profile_nedo", "run", "--scene", scene, "--steps", str(steps),
            "--hang-cells", str(cells), *(["--untracked"] if untracked else []),
            *(["--warmup", str(warmup)] if warmup is not None else []),
        ],
        stdout=subprocess.DEVNULL,
    )  # fmt: skip
    run(["nsys", "export", "--type", "sqlite", "--force-overwrite=true", "-o", f"{report}.sqlite", f"{report}.nsys-rep"],
        stdout=subprocess.DEVNULL)  # fmt: skip
    out = folder / f"{scene}_{attempt}.json"
    run([sys.executable, "-m", "tests.engine.solvers.nedo.validation.profile_nedo", "analyze", f"{report}.sqlite",
         "--out", str(out)], stdout=subprocess.DEVNULL)  # fmt: skip
    return json.loads(out.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--label", required=True, help="what landed before this row")
    parser.add_argument("--keep", type=Path, help="a folder to keep the timing and profile files in")
    parser.add_argument(
        "--untracked", action="store_true", help="step with the launch tracker suspended, as a scene step"
    )
    parser.add_argument("--board", type=Path, default=SCOREBOARD, help="the scoreboard file the row goes in")
    parser.add_argument("--steps", type=int, help="time_nedo's steps per repeat (default: each scene's)")
    parser.add_argument("--warmup", type=int, help="warm-up steps of time_nedo and the profile (default: theirs)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile-steps", type=int, default=20)
    args = parser.parse_args()
    folder = args.keep or Path(tempfile.mkdtemp())
    folder.mkdir(parents=True, exist_ok=True)
    timing_file = folder / "timing.json"
    run([sys.executable, "-m", "tests.engine.solvers.nedo.validation.time_nedo", "--out", str(timing_file),
         "--scenes", ",".join(SCENES), *(["--untracked"] if args.untracked else []), "--repeats", str(args.repeats),
         *(["--steps", str(args.steps)] if args.steps else []),
         *(["--warmup", str(args.warmup)] if args.warmup is not None else [])])  # fmt: skip
    timing_run = json.loads(timing_file.read_text())
    timing = timing_run["results"]
    row = {
        "label": args.label,
        "launch_tracker": "suspended" if args.untracked else "recording",
        "node": socket.gethostname(),
        "gpu": timing_run.get("gpu"),
        "guard": GUARD,
        "options": {
            "steps": args.steps,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "profile_steps": args.profile_steps,
        },
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "scenes": {},
    }
    for name, (scene, cells) in SCENES.items():
        # A capture is kept only if no foreign compute process showed right before or right after it (time_nedo.py)
        captures, discarded = [], []
        while len(captures) < 2:
            guard = wait_idle()
            before = IdleWatch.check()
            attempt = len(captures) + len(discarded) + 1
            capture = profile(scene, cells, folder, attempt, args.untracked, args.profile_steps, args.warmup)
            after = IdleWatch.check()
            if before or after:
                discarded.append(sorted(set(before) | set(after)))
                if len(discarded) > MAX_DISCARDS:
                    raise RuntimeError(
                        f"{name}: {len(discarded)} nsys captures discarded for foreign compute processes"
                    )
                continue
            captures.append((capture, guard))
        p, _ = min(captures, key=lambda c: c[0]["gpu_busy_us_per_step"])
        row["scenes"][name] = {
            "min_ms": timing[name]["min_ms"],
            "median_ms": timing[name]["median_ms"],
            "mean_ms": timing[name]["mean_ms"],
            "repeats_ms": timing[name]["repeats_ms_per_step"],
            "pr_median_ms": timing[name].get("pr_median_ms"),
            "nsys_step_range_us": p["step_range_us"],
            "nsys_gpu_busy_us": p["gpu_busy_us_per_step"],
            "nsys_captures": [
                {"gpu_busy_us": c["gpu_busy_us_per_step"], "step_range_us": c["step_range_us"], "guard": g}
                for c, g in captures
            ],
            "nsys_captures_discarded_for_foreign_pids": discarded,
            "repeats_discarded": timing[name]["discarded"],
            "kernels_per_step": p["kernels_per_step"],
            "host_launches_per_step": p.get("host_launches_per_step"),
            "serial_kernels_per_step": p["serial_kernels_per_step"],
            "quadrants_calls_per_step": p["memcpys_per_step"],
            "phases_gpu_us": {k: round(v["gpu_us_per_step"], 1) for k, v in p["phases"].items()},
            "phases_kernels": {k: v["kernels_per_step"] for k, v in p["phases"].items()},
        }
    board = (
        json.loads(args.board.read_text())
        if args.board.is_file()
        else {"subtask": "S2.7", "status": "in progress", "checks": [], "timings": [], "notes": "", "rows": []}
    )
    board["rows"] = [r for r in board.get("rows", []) if r["label"] != args.label] + [row]
    args.board.write_text(json.dumps(board, indent=1))
    for name, s in row["scenes"].items():
        print(
            f"{name}: {s['median_ms']:.3f} ms/step (PR {s['pr_median_ms']}), GPU {s['nsys_gpu_busy_us']:.0f} us, "
            f"host {s['nsys_step_range_us']:.0f} us under nsys, {s['host_launches_per_step']:.0f} launches, "
            f"{s['kernels_per_step']:.0f} kernels ({s['serial_kernels_per_step']:.0f} serial)"
        )


if __name__ == "__main__":
    main()
