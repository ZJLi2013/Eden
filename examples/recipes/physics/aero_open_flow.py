"""Visualize an open tunnel, a fan, a sweeping jet and suction with passive smoke.

---
tier: recipe
capabilities: [solver.aero]
hardware: gpu-fp64
optional_deps: []
run: uv run python examples/recipes/physics/aero_open_flow.py
---
"""

import argparse
import math
import shutil
from pathlib import Path

import numpy as np

import eden as en
from eden.engine.solvers.aero import AeroOptions, AirSource
from eden.engine.solvers.aero.air import MACGrid
from eden.engine.solvers.aero.coupling import exchange

CASES = ("tunnel", "fan", "jet", "suction")
DT = 0.004


def actuator(case, time):
    if case == "fan":
        return AirSource(kind="fan", center=(-0.27, 0, 0), radius=0.09, speed=2.8)
    if case == "jet":
        angle = 0.32 * math.sin(2 * math.pi * time / 1.2)
        return AirSource(
            kind="jet", center=(-0.32, 0, 0), direction=(math.cos(angle), 0, math.sin(angle)), radius=0.045, speed=3.2
        )
    return AirSource(kind="suction", center=(0.18, 0, 0), radius=0.085, speed=3.0)


def simulate(case, steps, device):
    import torch

    with torch.no_grad():
        tunnel = case == "tunnel"
        speed = 1.3 if tunnel else 0.22 if case == "suction" else 0
        options = AeroOptions(
            resolution=(64, 20, 32),
            spacing=0.015,
            origin=(-0.48, -0.15, -0.24),
            boundaries=("inlet" if speed else "open", "open", "wall", "wall", "wall", "wall"),
            inlet_velocity=(speed, 0, 0),
            sources=() if tunnel else (actuator(case, 0),),
            iterations=100,
        )
        grid = MACGrid(options, 1, device=device, dtype=torch.float64)
        u = grid.velocity
        if tunnel:
            # Fixed inclined plate at midspan. Resolve each sample separately.
            xy = torch.cartesian_prod((u.new_tensor(range(11)) - 5) * 0.018, (u.new_tensor(range(9)) - 4) * 0.018)
            x, y = xy.T
            points = torch.stack((x, y, -0.5 * x), 1)[None]
            normal = u.new_tensor([1, 0, 2]).expand_as(points) / math.sqrt(5)
        fields, diagnostics, poses = [], [], []
        for step in range(steps):
            if case == "jet":
                grid.set_sources([actuator(case, step * DT)])
            air = grid.advance(DT)
            if tunnel:
                air, _, _, slip = exchange(
                    grid, air, points, torch.zeros_like(points), normal, torch.zeros_like(points[..., 0])
                )
                if slip.abs().max() > options.tolerance:
                    raise RuntimeError("Plate projection failed to converge.")
            u.copy_(air)
            error = (grid.divergence(u) - grid.target_divergence).abs().max()
            assert grid.box is not None
            vx = grid.box.component(u, 0)[0]
            vz = grid.box.component(u, 2)[0]
            flux = (vx[-1].sum() - vx[0].sum()) * grid.dx**2
            diagnostics.append(torch.stack((error, flux, u.abs().max())))
            mid = options.resolution[1] // 2
            plane = torch.stack(((vx[1:] + vx[:-1]) / 2, (vz[:, :, 1:] + vz[:, :, :-1]) / 2))
            fields.append(plane[:, :, mid - 1 : mid + 1].mean(2).float())
            if not tunnel:
                port = grid.sources[0]
                poses.append((*port.center, *port.direction, port.radius, port.speed))
        stats = torch.stack(diagnostics).cpu().numpy()
        expected = 0.0
        if case in ("jet", "suction"):
            expected = math.copysign(math.pi * port.radius**2 * port.speed, 1 if case == "jet" else -1)
        if not np.isfinite(stats).all() or stats[:, 0].max() > 1e-8 or np.max(np.abs(stats[:, 1] - expected)) > 1e-9:
            raise RuntimeError("Volume balance failed.")
        print(
            case,
            "max residual (1/s), mean net outflow (m³/s), peak component (m/s)",
            stats[:, 0].max(),
            stats[:, 1].mean(),
            stats[:, 2].max(),
            flush=True,
        )
        return {
            "air": torch.stack(fields).cpu().numpy(),
            "stats": stats,
            "poses": np.array(poses),
            "dt": DT,
            "dx": grid.dx,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*CASES, "all"), default="tunnel", help="Flow experiment")
    parser.add_argument("-s", "--steps", type=int, default=360, help="Number of 4 ms steps")
    parser.add_argument("-c", "--cpu", action="store_true", help="Run on CPU")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("renders/aero"), help="Recording directory")
    parser.add_argument("-r", "--record", action="store_true", help="Save the midplane and flux diagnostics")
    parser.add_argument("--video", action="store_true", help="Record and encode an MP4")
    parser.add_argument("--replay", action="store_true", help="Render an existing recording")
    args = parser.parse_args()
    if args.steps < 1 or (args.replay and (args.video or args.record)):
        parser.error("Choose positive steps and use --replay separately from recording.")
    if (args.replay or args.video) and not shutil.which("ffmpeg"):
        parser.error("Install FFmpeg or use --record alone.")
    for case in CASES if args.case == "all" else (args.case,):
        path = args.output_dir / f"open_{case}.npz"
        if not args.replay:
            data = simulate(case, 3 if en.is_smoke() else args.steps, "cpu" if args.cpu else "cuda")
            if args.video or args.record:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, **data)
        if args.video or args.replay:
            if __package__:
                from examples.recipes.physics._open_flow_video import render
            else:
                from _open_flow_video import render
            render(path, case)


if __name__ == "__main__":
    main()
