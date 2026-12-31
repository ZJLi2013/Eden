"""Couple a free plate, tumbling card, wind turbine or driven piston to a 3D air grid.

---
tier: recipe
capabilities: [solver.aero, solver.rigid]
hardware: gpu-fp64
optional_deps: []
run: uv run python examples/recipes/physics/aero_rigid.py --case plate
---

Choose --case plate, card, turbine, piston or all. Use --vis for the live
Genesis viewer and --record to save the actual trajectories and air slices.
Use --video to also export MP4s via FFmpeg or --replay to render existing traces.
"""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import eden as en
from eden.engine.solvers.aero import AeroOptions
from eden.engine.solvers.aero.rigid import RigidAero

CASES = ("plate", "card", "turbine", "piston")
DT = 0.002


def model(case):
    """Use the same physical dimensions and poses for MJCF boxes and air samples."""
    geoms, points, normals, corners = [], [], [], []

    def vector(a):
        return " ".join(map(str, a))

    def panel(size, mass, center, rotation):
        axes = rotation.as_matrix()
        half = np.array([*size, 0.002]) / 2
        geoms.append(
            f'<geom type="box" size="{vector(half)}" mass="{mass}" pos="{vector(center)}" '
            f'quat="{vector(rotation.as_quat(scalar_first=True))}" rgba="0.98 0.56 0.15 1"/>'
        )
        nx, ny = np.maximum(1, np.rint(np.array(size) / 0.02).astype(int))
        for i, j in np.ndindex(nx, ny):
            offset = np.array([(2 * i + 1) / nx - 1, (2 * j + 1) / ny - 1, 0]) * half
            points.append(center + axes @ offset)
            normals.append(axes[:, 2])
        signs = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
        corners.append(center + (signs * half) @ axes.T)

    if case == "turbine":
        joint = '<joint type="hinge" axis="1 0 0"/>'
        for angle in [0, 120, 240]:
            around = Rotation.from_euler("x", angle, degrees=True)
            panel(
                (0.045, 0.10), 0.0012, around.apply([0, 0.08, 0]), around * Rotation.from_euler("y", 55, degrees=True)
            )
    else:
        joint = '<joint type="slide" axis="0 0 1"/>' if case == "piston" else "<freejoint/>"
        size, mass = {"plate": ((0.14, 0.12), 0.0009), "card": ((0.12, 0.08), 0.003), "piston": ((0.16, 0.16), 0.004)}[
            case
        ]
        panel(size, mass, np.zeros(3), Rotation.identity())
    z = 0.14 if case in ("plate", "card") else 0.0
    xml = f'<mujoco><worldbody><body name="body" pos="0 0 {z}">{joint}{"".join(geoms)}</body></worldbody></mujoco>'
    return xml, np.array(points), np.array(normals), np.array(corners)


def simulate(case, steps, live, output):
    import genesis as gs
    import torch

    falling = case in ("plate", "card")
    options = AeroOptions(
        resolution=(24, 24, 40),
        spacing=0.015,
        origin=(-0.18, -0.18, -0.30),
        wind=(2.5 if case == "turbine" else 0.0, 0.0, 0.0),
        iterations=80,
        tolerance=1e-6,
    )
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0, 0, -9.81 if falling else 0)),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.58, -0.32, 0.16) if case == "turbine" else (0.26, -0.54, 0.18), camera_lookat=(0, 0, 0)
        ),
        show_viewer=live,
    )
    scene.options.profiling.show_FPS = False
    xml, points, normals, corners = model(case)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "body.xml"
        path.write_text(xml)
        body = scene.add_entity(gs.morphs.MJCF(file=str(path), default_armature=0.0, align=False))
        scene.build(n_envs=1)
    try:
        link = body.get_link("body")
        aero = RigidAero(scene, link, points, normals, options)
        if case == "card":
            body.set_dofs_velocity(aero.grid.velocity.new_tensor([[0, 0, 0, 0, 85, 0]]))
        frames = []
        worst_div = worst_slip = 0.0
        for i in range(steps + 1):
            if i:
                if case == "piston":
                    # Force-driven slider. Air reaction changes its actual stroke.
                    target = 0.055 * np.sin(2 * np.pi * 5 * i * DT)
                    body.control_dofs_force(16 * (target - body.get_qpos()) - 0.32 * body.get_dofs_velocity())
                aero.step()
                if live:
                    time.sleep(0.03)
            u = aero.grid.velocity
            worst_div = max(worst_div, aero.grid.divergence(u).abs().max().item())
            worst_slip = max(worst_slip, aero.slip.abs().max().item())
            if output is not None:
                centered = torch.stack([(v + v.roll(-1, k)) * 0.5 for k, v in enumerate(u[0])])
                mid = centered.shape[2] // 2
                frames.append(
                    tuple(
                        t.detach().cpu().numpy().copy()
                        for t in (
                            link.get_pos(relative=False)[0],
                            link.get_quat(relative=False)[0],
                            body.get_dofs_velocity()[0],
                            centered[:, :, mid - 1 : mid + 1].mean(2),
                            aero.impulse[0],
                        )
                    )
                )
        if output is not None:
            output.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                output / f"{case}.npz",
                time=np.arange(steps + 1) * DT,
                corners=corners,
                points=points,
                dx=options.spacing,
                origin=options.origin,
                **dict(zip(("position", "quat", "velocity", "air", "impulse"), map(np.array, zip(*frames)))),
            )
        print(
            json.dumps(
                {
                    "case": case,
                    "position": link.get_pos(relative=False)[0].tolist(),
                    "q": body.get_qpos()[0].tolist(),
                    "velocity": body.get_dofs_velocity()[0].tolist(),
                    "slip": worst_slip,
                    "divergence": worst_div,
                },
                allow_nan=False,
            ),
            flush=True,
        )
    finally:
        scene.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*CASES, "all"), default="plate", help="Rigid mechanism to simulate")
    parser.add_argument("-c", "--cpu", action="store_true", help="Use the CPU")
    parser.add_argument("-s", "--steps", type=int, default=144, help="Number of 2 ms physics steps")
    parser.add_argument("-v", "--vis", action="store_true", help="Show the live rigid body in slow motion")
    parser.add_argument("-r", "--record", action="store_true", help="Record rigid motion, air and impulses")
    parser.add_argument("--video", action="store_true", help="Save traces and render MP4 with FFmpeg")
    parser.add_argument("--replay", action="store_true", help="Render existing NPZ traces without simulation")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("renders/aero"), help="Recording directory")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    cases = CASES if args.case == "all" else [args.case]
    if args.video or args.replay:
        if shutil.which("ffmpeg") is None:
            parser.error("Install FFmpeg with libx264 support or use --record for NPZ only.")
        if __package__:
            from examples.recipes.physics._aero_video import render
        else:
            from _aero_video import render
    if args.replay:
        if args.vis or args.record or args.video:
            parser.error("Use --replay alone with --case and --output-dir.")
        for case in cases:
            render(args.output_dir / f"{case}.npz", case)
        return

    import genesis as gs

    en.init(backend=gs.cpu if args.cpu else gs.gpu, precision="64")
    for case in cases:
        simulate(
            case,
            3 if en.is_smoke() else args.steps,
            args.vis and not en.is_smoke(),
            args.output_dir if args.record or args.video else None,
        )
        if args.video:
            render(args.output_dir / f"{case}.npz", case)


if __name__ == "__main__":
    main()
