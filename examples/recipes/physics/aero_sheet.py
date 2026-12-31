"""Drop a sheet in still air or lift a pinned sheet in a gust using Mochi and a 3D MAC grid.

---
tier: recipe
capabilities: [solver.aero, solver.mochi]
hardware: gpu-fp64
optional_deps: []
run: uv run python examples/recipes/physics/aero_sheet.py --record
---

Use --case gust for the supported sheet. Use --vis for the 3D viewer or --record
for a headless WebP animation of the shell and air velocity plus the underlying NPZ trace.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import eden as en
from eden.engine.solvers.aero import AeroOptions
from eden.engine.solvers.mochi.data import SOLVE_STATUS
from eden.engine.solvers.mochi.options import MochiOptions
from eden.envs.base import EnvBase
from eden.options import EnvOptions, SceneOptions
from eden.options.entities import EntityOptions
from eden.options.materials import MochiShellMaterialOptions
from eden.utils.procedural_meshes import grid_sheet_file


def save_animation(path, positions, air, pins, options, dt):
    """Render the actual shell and the x-z air slice without a display server."""
    from PIL import Image, ImageDraw, ImageFont

    # grid_sheet_file produces a regular square mesh. Follow rows of material
    # vertices through time, even if the free edge folds back over the pins.
    rest = positions[0]
    side = round(len(rest) ** 0.5)
    rows = np.lexsort((rest[:, 0], rest[:, 1])).reshape(side, side)
    height = 0.43 if len(pins) else 0.47
    speed_limit = 2.2 if len(pins) else 0.6
    font = ImageFont.load_default(size=16)
    palette = np.array([[15, 32, 54], [28, 87, 123], [25, 160, 162], [95, 219, 174], [255, 232, 141]])
    colors = np.stack([np.interp(np.linspace(0, 4, 256), range(5), channel) for channel in palette.T], axis=1)

    def render(step):
        image = Image.new("RGB", (800, 416), "#0a1523")
        draw = ImageDraw.Draw(image)
        draw.text((20, 14), "Pinned sheet in a gust" if len(pins) else "Free drop", font=font)
        draw.text((418, 14), "Air velocity at y = 0", font=font)
        vertices = positions[step]
        x, y, z = vertices.T
        points = np.column_stack(
            (198 + 2380 * (0.9 * x - 0.44 * y), 205 - 2380 * (0.15 * x + 0.31 * y + 0.94 * (z - height)))
        )
        for j in range(side - 2, -1, -1):
            for i in range(side - 2, -1, -1):
                quad = rows[[j, j, j + 1, j + 1], [i, i + 1, i + 1, i]]
                draw.polygon(points[quad].ravel().tolist(), fill="#ffe3b1", outline="#b9865b")
        for p in points[pins]:
            draw.circle(tuple(p), 4, fill="#ff6655")

        # One pixel scale for both axes. Cell (0,0) sits half a cell from the lower corner.
        u, w = air[step][[0, 2]]
        nx, nz = u.shape
        scale = 360 / (nx * options.spacing)
        top = round(205 - (options.origin[2] + nz * options.spacing - height) * scale)
        speed = np.hypot(u, w)
        pixels = colors[np.clip(speed.T[::-1] * 255 / speed_limit, 0, 255).astype(int)]
        field = Image.fromarray(pixels.astype("uint8")).resize((360, round(360 * nz / nx)), Image.Resampling.BILINEAR)
        image.paste(field.crop((0, 50 - top, 360, 360 - top)), (418, 50))
        for i in range(1, nx, 2):
            for k in range(1, nz, 2):
                start = np.array([418 + (i + 0.5) * 360 / nx, top + (nz - k - 0.5) * 360 / nx])
                if not 70 <= start[1] <= 340 or speed[i, k] < 0.02 * speed_limit:
                    continue
                direction = np.array([u[i, k], -w[i, k]]) / speed[i, k]
                end = start + direction * (4 + 14 * min(1, speed[i, k] / speed_limit))
                wing = np.array([-direction[1], direction[0]]) * 2
                draw.line([tuple(start), tuple(end)], fill="#e2f4ff")
                draw.line(
                    [tuple(end - 3 * direction + wing), tuple(end), tuple(end - 3 * direction - wing)], fill="#e2f4ff"
                )
        edge = [(598 + scale * x[i], 205 - scale * (z[i] - height)) for i in rows[side // 2]]
        draw.line(edge, fill="#091727", width=7)
        draw.line(edge, fill="#ffcb80", width=3)
        draw.text((20, 378), f"{step * dt * 1000:.0f} ms     Mean height  {1000 * z.mean():.1f} mm", font=font)
        draw.text((418, 378), "0", font=font)
        image.paste(Image.fromarray(colors[None].astype("uint8")).resize((250, 10)), (444, 384))
        draw.text((708, 378), f"{speed_limit} m/s", font=font)
        return image

    frames = [render(i) for i in range(len(positions))]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=60, loop=0, quality=85)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-v", "--vis", action="store_true", help="Open the 3D shell viewer in slow motion")
    parser.add_argument("-c", "--cpu", action="store_true", help="Use CPU instead of CUDA")
    parser.add_argument("--case", choices=("drop", "gust"), default="drop", help="Initial conditions")
    parser.add_argument("-s", "--steps", type=int, default=100, help="Number of 2 ms steps")
    parser.add_argument("-r", "--record", action="store_true", help="Save a WebP animation and NPZ trace")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("renders/aero"), help="Directory for traces")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    import genesis as gs
    import torch

    en.init(backend=gs.cpu if args.cpu else gs.gpu, precision="64")
    dt = 0.002
    gust = args.case == "gust"
    options = AeroOptions(wind=(0.65, 0.0, 1.2) if gust else (0.0, 0.0, 0.0), iterations=48)
    live = args.vis and not en.is_smoke()
    env = EnvBase(
        env_options=EnvOptions(
            num_envs=1,
            sim_dt=dt,
            decimation=1,
            mochi_options=MochiOptions(aero=options, gravity=(0.0, 0.0, -9.81), n_newton_iterations=10),
        ),
        scene_options=SceneOptions(
            sheet=EntityOptions(
                file=grid_sheet_file((0.1, 0.1), (8, 8)),
                default_root_pos=(0, 0, 0.4 if gust else 0.5),
                material=MochiShellMaterialOptions(
                    E=2e6, nu=0.3, rho=80, thickness=0.001, collider_type="none", penalty_coefficient=1e7
                ),
            )
        ),
        show_viewer=live,
    )
    env.build()
    try:
        sheet = env.entities["sheet"]
        aero = env.mochi_solver.aero
        pins = np.flatnonzero(sheet.init_positions[:, 0] < -0.049) if gust else np.empty(0, dtype=int)
        if gust:
            sheet.set_vertices_fixed(pins)
        if live:
            env.scene.viewer.set_camera_pose(pos=(-0.10, -0.23, 0.55), lookat=(0, 0, 0.43 if gust else 0.47))
        frames = []
        steps = 3 if en.is_smoke() else args.steps
        worst_slip = worst_div = 0.0
        for step in range(steps + 1):
            if step:
                env.scene.step()
                if live:
                    time.sleep(0.06)
                status = env.mochi_solver.get_convergence_info()["status"].item()
                if status == SOLVE_STATUS.DIVERGED:
                    raise RuntimeError(f"Mochi diverged at step {step}")
            u = aero.grid.velocity
            pos = sheet.get_vertex_positions()[0]
            worst_slip = max(worst_slip, aero.slip.abs().max().item())
            worst_div = max(worst_div, aero.grid.divergence(u).abs().max().item())
            if args.record:
                center = torch.stack([(v + v.roll(-1, j)) * 0.5 for j, v in enumerate(u[0])])
                frames.append(
                    (
                        pos.cpu().numpy().copy(),
                        center[:, :, (center.shape[2] // 2 - 1) : (center.shape[2] // 2 + 1)].mean(2).cpu().numpy(),
                    )
                )
        if args.record:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            positions, air = zip(*frames)
            save_animation(args.output_dir / f"{args.case}.webp", positions, air, pins, options, dt)
            np.savez_compressed(
                args.output_dir / f"{args.case}.npz",
                time=np.arange(steps + 1) * dt,
                vertices=positions,
                faces=sheet.elems,
                pins=pins,
                air=air,
                origin=options.origin,
                dx=options.spacing,
            )
        print(
            json.dumps(
                {
                    "case": args.case,
                    "time_s": steps * dt,
                    "mean_z_m": pos[:, 2].mean().item(),
                    "max_slip_m_s": worst_slip,
                    "max_divergence_s_inv": worst_div,
                },
                allow_nan=False,
            )
        )
    finally:
        env.destroy()


if __name__ == "__main__":
    main()
