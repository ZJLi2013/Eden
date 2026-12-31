"""Measure lift and drag on plates and 3D models in a virtual wind tunnel.

---
tier: recipe
capabilities: [solver.aero]
hardware: gpu-fp64
optional_deps: []
run: uv run python examples/recipes/physics/aero_wind_tunnel.py --video
---

Choose --model airplane, dragon or duck for textured Genesis assets.
Use --cpu for CPU simulation or --record and --replay on separate machines.
Each angle has its own periodic grid. A uniform body force drives the mean
flow before each projection. The free-slip panels have no skin friction.
"""

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np

import eden as en
from eden.engine.solvers.aero import AeroOptions
from eden.engine.solvers.aero.air import MACGrid
from eden.engine.solvers.aero.coupling import exchange

DT = 0.002
CHORD = 0.2
SPAN = 0.15
FEED_LENGTH = 1.04


def simulate(device, steps, speed, angles=(0, 15, 35)):
    import torch

    with torch.no_grad():
        options = AeroOptions(resolution=(96, 32, 32), spacing=0.0125, origin=(-0.6, -0.2, -0.2), iterations=100)
        grid = MACGrid(options, len(angles), device=device, dtype=torch.float64)
        u = grid.velocity
        # The upstream edge is high at positive incidence. Sample each mid-surface once.
        theta = u.new_tensor(angles).deg2rad()
        zero = torch.zeros_like(theta)
        chord = torch.stack((theta.cos(), zero, -theta.sin()), dim=1)
        normal = torch.stack((theta.sin(), zero, theta.cos()), dim=1)
        xy = torch.cartesian_prod((u.new_tensor(range(12)) - 5.5) * CHORD / 12, (u.new_tensor(range(9)) - 4) * SPAN / 9)
        points = chord[:, None] * xy[:, :1] + u.new_tensor([0, 1, 0]) * xy[:, 1:]
        normals = normal[:, None].expand_as(points)
        history = run(grid, points, normals, steps, speed)
    return dict(angles=np.array(angles), chord=CHORD, **history)


def smoke_seeds():
    """Seed seven ribbons in a feed region upstream of the model, in metres."""
    rng = np.random.default_rng(31)
    # Vary the width and center along the feed, so the same coherent wisps
    # travel through the tunnel over time. No noise is added to the air.
    x = rng.uniform(-0.21 - FEED_LENGTH, -0.21, (7, 8192))
    y, z = rng.normal(size=(2, *x.shape))
    for j, row in enumerate(x):

        def variation(spacing, row=row):
            knots = np.arange(-1.3, -0.15, spacing)
            return np.interp(row, knots, rng.normal(size=len(knots)))

        width = 0.004 * np.exp(0.36 * variation(0.023))
        y[j] = 3.5 * width * y[j] + 0.009 * variation(0.042)
        z[j] = (j - 3) * 0.035 + width * z[j] + 0.003 * variation(0.03) + 0.001 * variation(0.007)
    return np.stack((x, y, z), axis=-1).reshape(-1, 3)


def advance_tracers(grid, markers, target, seeds, travel):
    """Interpolate each staggered velocity component at the 3D tracer positions."""
    import torch

    u = grid.velocity
    size = u.new_tensor(grid.options.resolution)
    origin = u.new_tensor(grid.options.origin)
    extent = grid.dx * size
    offsets = 0.5 * torch.eye(3, dtype=u.dtype, device=u.device)
    # Each component is staggered half a cell toward its low face.
    coord = 2 * (markers[None] + offsets[:, None] * grid.dx - origin) / extent - 1
    velocity = (
        torch.nn.functional.grid_sample(
            u.transpose(0, 1), coord.flip(-1)[:, None, None], align_corners=False, padding_mode="border"
        )
        .reshape(3, -1)
        .T
    )
    # Schedule each particle by distance through the feed. Waiting for slow
    # particles in the wake to exit would leave gaps at the inlet.
    inlet = grid.options.origin[0]
    outlet = inlet + grid.options.resolution[0] * grid.dx
    phase = (seeds[:, :1] + travel - inlet) % FEED_LENGTH
    emitted = torch.cat((inlet + phase, seeds[:, 1:]), dim=1)
    moved = markers + DT * velocity
    active = (markers[:, :1] >= inlet) & (moved[:, :1] < outlet)
    parked = seeds.new_tensor([inlet - 0.1, 0, 0])
    return torch.where(phase < target * DT, emitted, torch.where(active, moved, parked))


def simulate_model(device, steps, speed, model):
    import torch

    if __package__:
        from examples.recipes.physics._tunnel_models import tunnel_model
    else:
        from _tunnel_models import tunnel_model

    with torch.no_grad():
        options = AeroOptions(resolution=(96, 56, 40), spacing=0.01, origin=(-0.48, -0.28, -0.2), iterations=150)
        grid = MACGrid(options, 1, device=device, dtype=torch.float64)
        points, normals, visual = tunnel_model(model, grid.dx)
        samples = grid.velocity.new_tensor(points)[None]
        seeds = grid.velocity.new_tensor(smoke_seeds())
        history = run(grid, samples, grid.velocity.new_tensor(normals)[None], steps, speed, seeds)
    return dict(
        model=model,
        points=points,
        normals=normals,
        **visual,
        **history,
    )


def run(grid, points, normals, steps, speed, seeds=None):
    import torch

    u = grid.velocity
    travel = 0.0
    markers = seeds
    trails = []
    fixed = torch.zeros_like(points)
    inverse_mass = torch.zeros_like(points[..., 0])
    frames = []
    for i in range(steps + 1):
        target = speed * (1 - math.cos(math.pi * min(i / 40, 1))) / 2
        if i:
            # A constant velocity increment preserves discrete incompressibility.
            air = grid.advance(DT)
            air += (u.new_tensor([target, 0, 0]) - air.mean((2, 3, 4)))[:, :, None, None, None]
            projected, _, impulse, slip = exchange(grid, air, points, fixed, normals, inverse_mass)
            u.copy_(projected)
            if not torch.isfinite(slip).all() or slip.abs().max() > grid.options.tolerance:
                raise RuntimeError("Wind tunnel projection failed to converge. Reduce the wind speed.")
        else:
            impulse, slip = fixed, inverse_mass
        if seeds is not None:
            if i:
                travel += DT * target
                markers = advance_tracers(grid, markers, target, seeds, travel)
            trails.append(markers.half())
        # Average the staggered x and z faces to cell centers, then interpolate to y=0.
        mid = u.shape[3] // 2
        section = u[:, :, :, mid - 1 : mid + 1].mean(3)
        field = torch.stack([(section[:, k] + section[:, k].roll(-1, axis)) / 2 for k, axis in [(0, 1), (2, 2)]], 1)
        force = impulse.sum(1) / DT
        frames.append(
            (field.float(), force, u.mean((2, 3, 4)), slip.abs().amax(1), grid.divergence(u).abs().flatten(1).amax(1))
        )
    fields = ("air", "force", "mean_velocity", "slip", "divergence")
    history = {name: torch.stack(values).cpu().numpy() for name, values in zip(fields, zip(*frames))}
    if trails:
        history["smoke"] = torch.stack(trails).cpu().numpy()
    return dict(
        time=np.arange(steps + 1) * DT,
        speed=speed,
        dx=grid.dx,
        **history,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("plates", "plane", "airplane", "dragon", "duck"),
        default="plates",
        help="Test article",
    )
    parser.add_argument("-c", "--cpu", action="store_true", help="Simulate on CPU instead of CUDA")
    parser.add_argument("--speed", type=float, default=2.0, help="Target mean air speed in m/s")
    parser.add_argument("-s", "--steps", type=int, default=600, help="Number of 2 ms steps")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("renders/aero"), help="Recording directory")
    parser.add_argument("-r", "--record", action="store_true", help="Save flow and force histories")
    parser.add_argument("--video", action="store_true", help="Save the recording and render MP4")
    parser.add_argument("--replay", action="store_true", help="Render an existing recording")
    args = parser.parse_args()
    if args.steps < 1 or not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("Use positive steps and finite positive speed.")
    if args.replay and (args.record or args.video):
        parser.error("Use --replay alone with --output-dir.")
    if (args.video or args.replay) and not shutil.which("ffmpeg"):
        parser.error("Install FFmpeg with libx264 or use --record.")
    case = "wind_tunnel" if args.model == "plates" else f"wind_tunnel_{args.model}"
    path = args.output_dir / f"{case}.npz"
    if not args.replay:
        settings = ("cpu" if args.cpu else "cuda", 3 if en.is_smoke() else args.steps, args.speed)
        data = simulate(*settings) if args.model == "plates" else simulate_model(*settings, args.model)
        for j in range(data["force"].shape[1]):
            drag, _, lift = data["force"][-50:, j].mean(0)
            print(
                json.dumps(
                    {
                        **({"angle_deg": int(data["angles"][j])} if args.model == "plates" else {"model": args.model}),
                        "drag_N": drag,
                        "lift_N": lift,
                        "slip": data["slip"][:, j].max(),
                        "divergence": data["divergence"][:, j].max(),
                    },
                    allow_nan=False,
                )
            )
        if args.record or args.video:
            path.parent.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(path, **data)
    if args.video or args.replay:
        if __package__:
            from examples.recipes.physics._aero_video import render
        else:
            from _aero_video import render

        render(path, case)


if __name__ == "__main__":
    main()
