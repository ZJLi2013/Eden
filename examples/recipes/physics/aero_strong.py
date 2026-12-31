"""Compare split and strong air coupling on a moving Mochi shell.

---
tier: recipe
capabilities: [solver.aero, solver.mochi]
hardware: gpu-fp64
optional_deps: []
run: uv run python examples/recipes/physics/aero_strong.py
---
"""

import argparse
import shutil
from pathlib import Path

import numpy as np

import eden as en
from eden.engine.solvers.aero import AeroOptions, AirSource
from eden.engine.solvers.mochi import MochiOptions, create_mochi_scene
from eden.engine.solvers.mochi.materials import Rigid, Shell
from eden.utils.procedural_meshes import grid_sheet_file

CASES = ("gust", "jet", "landing")
DT = 0.002


def simulate(case, mode, steps):
    import genesis as gs
    import torch

    landing = case == "landing"
    jet = case == "jet"
    options = AeroOptions(
        resolution=(24, 16, 28),
        spacing=0.015,
        origin=(-0.18, -0.12, -0.12),
        coupling=mode,
        iterations=100,
        tolerance=1e-7,
        coupling_iterations=40,
        coupling_tolerance=5e-5,
        boundaries=("open", "open", "wall", "wall", "open", "open"),
        wind=(0.25, 0, 0.85) if case == "gust" else (0, 0, 0),
        sources=(AirSource(kind="jet", center=(0, 0, -0.045), direction=(0, 0, 1), radius=0.045, speed=1.8),)
        if jet
        else (),
    )
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0, 0, -9.81 if landing else 0)),
        mochi_options=MochiOptions(
            aero=options,
            step_kernel="pipeline",
            n_newton_iterations=32,
            pcg_abs_tol=1e-12,
            newton_abs_tol=1e-4,
            linear_tolerance_strategy="constant",
        ),
        show_viewer=False,
    )
    scene.options.profiling.show_FPS = False
    if landing:
        scene.add_entity(gs.morphs.Plane(), material=Rigid())
    sheet = scene.add_entity(
        gs.morphs.Mesh(file=grid_sheet_file((0.12, 0.12), (6, 6)), pos=(0, 0, 0.045 if landing else 0.03)),
        material=Shell(
            E=1e5,
            nu=0.3,
            rho=95,
            thickness=0.001,
            penalty_coefficient=1e6,
            collider_type="none",
            mass_damping=2.0,
        ),
    )
    try:
        scene.build(n_envs=1)
        pins = np.flatnonzero(sheet.init_positions[:, 0] < -0.059) if case == "gust" else np.array([], dtype=int)
        if len(pins):
            sheet.set_vertices_fixed(pins)
        aero = scene.mochi_solver.aero
        grid = aero.grid
        previous = sheet.get_vertices_position()[0].clone()
        records = []
        for _ in range(steps):
            scene.step()
            x = sheet.get_vertices_position()[0].clone()
            v = sheet.get_vertices_velocity()[0]
            defect = ((x - previous) / DT - v).norm(dim=1).max()
            previous = x
            fields = []
            for j in (0, 2):
                u = grid.box.component(grid.velocity, j)[0]
                avg = 0.5 * (u.narrow(j, 1, options.resolution[j]) + u.narrow(j, 0, options.resolution[j]))
                fields.append(avg[:, 7:9].mean(1))
            records.append(
                (
                    x,
                    torch.stack(fields),
                    torch.stack(
                        (
                            defect,
                            aero.slip.abs().max(),
                            aero.residual[0],
                            aero.sweeps[0],
                            aero.impulse[0, :, 2].sum() / DT,
                        )
                    ),
                )
            )
        result = {
            key: torch.stack(values).cpu().numpy() for key, values in zip(("vertices", "air", "stats"), zip(*records))
        }
        stats = result["stats"]
        print(
            case,
            mode,
            "max velocity defect, slip, outer error, sweeps, force",
            np.abs(stats).max(0),
            "z range",
            result["vertices"][:, :, 2].min(),
            result["vertices"][:, :, 2].max(),
            flush=True,
        )
        if not all(np.isfinite(a).all() for a in result.values()) or (mode == "strong" and stats[:, 0].max() > 1e-8):
            raise RuntimeError("Invalid coupled trajectory.")
        return result
    finally:
        scene.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*CASES, "all"), default="gust", help="Sheet experiment")
    parser.add_argument("-s", "--steps", type=int, default=140, help="Number of 2 ms substeps")
    parser.add_argument("-c", "--cpu", action="store_true", help="Run on CPU")
    parser.add_argument("-r", "--record", action="store_true", help="Save both trajectories as NPZ")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("renders/aero"), help="Recording directory")
    parser.add_argument("--video", action="store_true", help="Record and render an MP4")
    parser.add_argument("--replay", action="store_true", help="Render previously recorded data")
    args = parser.parse_args()
    if args.steps < 1 or (args.replay and (args.record or args.video)):
        parser.error("Use positive steps and replay separately from recording.")
    if (args.video or args.replay) and not shutil.which("ffmpeg"):
        parser.error("Install FFmpeg with libx264 or use --record.")
    if not args.replay:
        import genesis as gs

        en.init(backend=gs.cpu if args.cpu else gs.gpu, precision="64")
    for case in CASES if args.case == "all" else (args.case,):
        path = args.output_dir / f"strong_{case}.npz"
        if not args.replay:
            data = {}
            for mode in ("strong", "split"):
                result = simulate(case, mode, 3 if en.is_smoke() else args.steps)
                data.update({mode + "_" + key: value for key, value in result.items()})
            if args.record or args.video:
                path.parent.mkdir(exist_ok=True, parents=True)
                np.savez_compressed(path, dt=DT, origin=np.array((-0.18, -0.12, -0.12)), spacing=0.015, **data)
        if args.video or args.replay:
            if __package__:
                from examples.recipes.physics._strong_video import render
            else:
                from _strong_video import render
            render(path, case)


if __name__ == "__main__":
    main()
