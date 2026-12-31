"""Couple Mochi shells, free plates and articulated arms on one air grid.

---
tier: recipe
capabilities: [solver.aero, solver.rigid, solver.mochi]
hardware: gpu-fp64
optional_deps: []
run: uv run python examples/recipes/physics/aero_shared.py --case arms
---

Use --case mixed for the three shell examples (launch, flag, stack).
Use --vis to see the native scene, --video for a side-by-side recording, or
--record followed by --replay to render on a separate workstation.
"""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

import eden as en
from eden.engine.solvers.aero import AeroOptions
from eden.engine.solvers.aero.rigid import SharedRigidAero

CASES = ("plates", "paddle", "arms")
MIXED_CASES = ("launch", "flag", "stack")
DT = 0.002


def build(case, scene, directory, batch=1):
    """Create separate native entities. Only the lower mechanism receives a drive."""
    import genesis as gs

    surfaces, corners, entities = [], [], []
    # The shell replaces one panel in launch and flag. Stack keeps both.
    indices = {"launch": (1,), "flag": (0,)}.get(case, (0, 1))
    for index in indices:
        arm = case == "arms" or (case in ("paddle", "flag", "stack") and index == 0)
        color = "0.98 0.56 0.15 1" if index == 0 else "0.25 0.7 0.98 1"
        z = (-0.055, 0.035)[index] if case == "plates" else (-0.035, 0.03)[index]
        if case == "stack":
            z = (-0.078, 0.068)[index]
        elif case == "flag":
            z = -0.045
        if arm:
            # Local origin at the hinge. Keep a small gap between the two panels.
            geom = f'<geom type="box" size=".048 .065 .001" pos=".05 0 0" mass=".001" rgba="{color}"/>'
            segment = f'<joint type="hinge" axis="0 1 0"/>{geom}'
            xml = f'<body name="shoulder" pos="-.1 0 {z}">{segment}<body name="elbow" pos=".1 0 0">{segment}</body></body>'
            names = ["shoulder", "elbow"]
            x0, width = 0.05, 0.096
        else:
            x0, width = 0.0, 0.14
            x = 0.035 if case == "paddle" else 0.0
            xml = (
                f'<body name="plate" pos="{x} 0 {z}"><freejoint/>'
                f'<geom type="box" size=".07 .065 .001" mass=".0006" rgba="{color}"/></body>'
            )
            names = ["plate"]
        path = directory / f"body{index}.xml"
        path.write_text(f"<mujoco><worldbody>{xml}</worldbody></mujoco>")
        entity = scene.add_entity(gs.morphs.MJCF(file=str(path), default_armature=0.0, align=False))
        entities.append(entity)
        for name in names:
            nx = round(width / 0.02)
            samples = [
                (x0 + width * ((i + 0.5) / nx - 0.5), 0.13 * ((j + 0.5) / 6 - 0.5), 0.0) for i, j in np.ndindex(nx, 6)
            ]
            surfaces.append((entity, name, samples))
            corners.append([(x0 + i * width / 2, j * 0.065, 0.0) for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])
    bindings = [(e.get_link(name), points, [(0.0, 0.0, 1.0)] * len(points)) for e, name, points in surfaces]
    if case in MIXED_CASES:
        scene.mochi_solver.bind_rigid_air(bindings)
    scene.build(n_envs=batch)
    return entities, bindings, np.array(corners)


def settings(tolerance=1e-6):
    return AeroOptions(
        resolution=(32, 20, 28), spacing=0.015, origin=(-0.24, -0.15, -0.21), iterations=100, tolerance=tolerance
    )


def add_sheet(scene, case):
    import genesis as gs

    from eden.engine.solvers.mochi.materials import Shell
    from eden.utils.procedural_meshes import grid_sheet_file

    height = {"launch": -0.055, "flag": 0.02, "stack": 0.0}[case]
    return scene.add_entity(
        gs.morphs.Mesh(file=grid_sheet_file((0.16, 0.12), (8, 6)), pos=(0, 0, height)),
        material=Shell(E=2e5, nu=0.3, rho=60, thickness=0.001, penalty_coefficient=1e6, collider_type="none"),
        surface=gs.surfaces.Default(color=(0.27, 0.87, 0.70, 1.0)),
    )


def simulate(case, steps, live, output):
    import genesis as gs
    import torch

    options = settings()
    mixed = case in MIXED_CASES
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0.0, 0.0, 0.0)),
        viewer_options=gs.options.ViewerOptions(camera_pos=(0.19, -0.52, 0.16), camera_lookat=(0.0, 0.0, 0.0)),
        show_viewer=live,
    )
    scene.options.profiling.show_FPS = False
    if mixed:
        from eden.engine.solvers.mochi import MochiOptions
        from eden.engine.solvers.mochi.hosting import install_mochi_solver

        install_mochi_solver(scene, MochiOptions(aero=options, n_newton_iterations=10))
        sheet = add_sheet(scene, case)
    with tempfile.TemporaryDirectory() as directory:
        entities, bindings, corners = build(case, scene, Path(directory))
    try:
        driver, receiver = entities[0], entities[-1]
        if mixed:
            aero = scene.mochi_solver.aero
            rigid = aero.rigid
            step = scene.step
            pins = np.flatnonzero(sheet.init_positions[:, 0] < -0.079) if case == "flag" else np.empty(0, dtype=int)
            if len(pins):
                sheet.set_vertices_fixed(pins)
            if case == "launch":
                sheet.set_velocity([[0.0, 0.0, 0.52]])
        else:
            aero = rigid = SharedRigidAero(scene, bindings, options)
            step = aero.step
        links = [link for link, _, _ in bindings]
        u = aero.grid.velocity
        if case == "plates":
            driver.set_dofs_velocity(u.new_tensor([[0.0, 0.0, 0.85, 0.0, 0.0, 0.0]]))
        frames = []
        slip = div = 0.0
        for i in range(steps + 1):
            if i:
                if case not in ("plates", "launch"):
                    target = u.new_tensor([[-0.32, 0.42]]) * np.sin(2 * np.pi * 4 * i * DT)
                    driver.control_dofs_force(
                        u.new_tensor([[0.18, 0.06]]) * (target - driver.get_qpos())
                        - u.new_tensor([[0.003, 0.00065]]) * driver.get_dofs_velocity()
                    )
                if case == "arms":
                    receiver.control_dofs_force(-0.009 * receiver.get_qpos() - 0.0002 * receiver.get_dofs_velocity())
                step()
                if live:
                    time.sleep(0.03)
            slip = max(slip, aero.slip.abs().max().item(), rigid.slip.abs().max().item())
            div = max(div, aero.grid.divergence(u).abs().max().item())
            if output is not None:
                center = torch.stack([(v + v.roll(-1, k)) * 0.5 for k, v in enumerate(u[0])])
                mid = center.shape[2] // 2
                fields = (
                    torch.stack([link.get_pos(relative=False)[0] for link in links]),
                    torch.stack([link.get_quat(relative=False)[0] for link in links]),
                    torch.cat([e.get_dofs_velocity()[0] for e in entities]),
                    center[:, :, mid - 1 : mid + 1].mean(2),
                    rigid.impulse[0],
                    torch.cat([e.get_qpos()[0] for e in entities]),
                )
                if mixed:
                    fields += (sheet.get_vertices_position()[0], sheet.get_vertices_velocity()[0], aero.impulse[0])
                frames.append(tuple(v.cpu().numpy().copy() for v in fields))
        if output is not None:
            output.mkdir(exist_ok=True, parents=True)
            keys = ("position", "quat", "velocity", "air", "impulse", "q")
            extra = {}
            if mixed:
                keys += ("vertices", "shell_velocity", "shell_impulse")
                extra = {"pins": pins, "faces": sheet.elems, "shell_mass": aero.mass.cpu().numpy()}
            np.savez_compressed(
                output / f"{case}.npz",
                time=np.arange(steps + 1) * DT,
                corners=corners,
                dx=options.spacing,
                origin=options.origin,
                points=np.concatenate([p for _, p, _ in bindings]),
                counts=[len(p) for _, p, _ in bindings],
                **extra,
                **dict(zip(keys, map(np.array, zip(*frames)))),
            )
        print(
            json.dumps(
                {
                    "case": case,
                    "slip": slip,
                    "divergence": div,
                    "entities": [e.get_qpos()[0].tolist() for e in entities],
                },
                allow_nan=False,
            ),
            flush=True,
        )
    finally:
        scene.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", choices=(*CASES, *MIXED_CASES, "mixed", "all"), default="arms", help="Shared air example to simulate"
    )
    parser.add_argument("-c", "--cpu", action="store_true", help="Use the CPU")
    parser.add_argument("-s", "--steps", type=int, default=180, help="Number of 2 ms physics steps")
    parser.add_argument("-v", "--vis", action="store_true", help="Show the live bodies in slow motion")
    parser.add_argument("-r", "--record", action="store_true", help="Record rigid motion, air and impulses")
    parser.add_argument("--video", action="store_true", help="Save traces and render MP4 with FFmpeg")
    parser.add_argument("--replay", action="store_true", help="Render existing NPZ traces without simulation")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("renders/aero"), help="Recording directory")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    cases = {"all": (*CASES, *MIXED_CASES), "mixed": MIXED_CASES}.get(args.case, [args.case])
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
