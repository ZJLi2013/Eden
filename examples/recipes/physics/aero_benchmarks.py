"""Measure a paper airplane launch, card drop, flutter and A4 landing in still air.

---
tier: recipe
capabilities: [solver.aero, solver.mochi]
hardware: gpu-fp64
optional_deps: []
run: uv run python examples/recipes/physics/aero_benchmarks.py
---
"""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import eden as en

# Duration in 5 ms samples, mesh subdivisions, grid spacing, grid size and lower corner.
CASES = {
    "plane": (600, None, 0.01, (48, 32, 48), (-0.24, -0.16, 0.6975)),
    "card": (160, (8, 8), 0.003, (48, 48, 56), (-0.072, -0.072, 1.416)),
    "flutter": (160, (8, 20), 0.003, (48, 72, 56), (-0.072, -0.108, 1.416)),
    "landing": (140, (10, 8), 0.03, (22, 18, 14), (-0.33, -0.27, -0.015)),
}
DT = 0.0025
# S7 reports 10,300 fixed steps across 100 V5 frames.
RELEASE_DT = 0.005 / 103
LAUNCH = np.deg2rad(5)


# Published single runs, not acceptance thresholds. See docs/guides/aero-benchmarks.md.
STRING = {
    "plane": {"glide_ratio": 0.809},
    "card": {"release_ratio": 0.8827, "net_pitch_deg": 276.0, "regime": "tumble"},
    "flutter": {"release_ratio": 0.8388, "net_pitch_deg": 17.4, "regime": "flutter"},
    "landing": {"first_contact_s": 0.56372},
}


def dart():
    """Half of the folded A4 outline, mirrored about the keel."""
    import trimesh
    from scipy.spatial import Delaunay

    d, gap = 0.02, 0.003
    semi = 0.105 - d
    points = []
    # Fold from (192,105) to (297,0) in the original half sheet, mm.
    for x in np.linspace(0, 0.192, 9):
        points.extend((x, y) for y in np.linspace(0, semi, 5))
    for i in range(1, 5):
        points.extend((0.192 + semi * i / 4, semi * j / 4) for j in range(5 - i))
    uv = np.array(points)
    x, y = uv.T
    wing = np.column_stack(
        [x, gap + y * np.cos(np.deg2rad(7.5)), np.sqrt(d * d - gap * gap) + y * np.sin(np.deg2rad(7.5))]
    )
    root = np.flatnonzero(y == 0)
    keel = np.zeros((len(root) + 1, 3))
    keel[:-1, 0] = x[root]
    keel[-1, 0] = 0.297
    vertices = np.vstack([wing, wing * [1, -1, 1], keel])
    bottom = 2 * len(wing) + np.arange(len(keel))
    panels = Delaunay(uv).simplices.tolist()
    for i, (a, b) in enumerate(zip(root, root[1:])):
        panels.extend([(bottom[i], bottom[i + 1], a), (bottom[i + 1], b, a)])
    panels.append((bottom[-2], bottom[-1], root[-1]))
    faces = np.array(panels)
    p, q, r = vertices[faces].transpose(1, 0, 2)
    faces = faces[np.linalg.norm(np.cross(q - p, r - p), axis=1) > 1e-12]
    mirror = np.where(faces < len(wing), faces + len(wing), faces)
    return trimesh.Trimesh(vertices, np.vstack([faces, mirror[:, ::-1]]), process=False)


def layers(vertices, faces, angle):
    """Folded nose triangles carry two layers of stock on a single air surface."""
    chord = vertices @ np.array([np.cos(angle), 0, np.sin(angle)])
    return np.where(chord[faces].mean(1) - chord.min() > 0.192, 2.0, 1.0)


def paper(case):
    import trimesh

    if case == "plane":
        mesh = dart()
        pitch, height, mass = 5, 0.9375, 0.0049896
    else:
        nx, ny = CASES[case][1]
        u, v = np.mgrid[0 : nx + 1, 0 : ny + 1]
        u, v = u / nx, v / ny - 0.5
        dx, dy = {"landing": (0.297, 0.21), "card": (0.05, 0.05), "flutter": (0.05, 0.125)}[case]
        x, y, z = u * dx, v * dy, u * 0
        pitch, height, mass = (0, 0.2, dx * dy * 0.08) if case == "landing" else (-10, 1.5, dx * dy * 0.2)
        vertices = np.column_stack([a.ravel() for a in (x, y, z)])
        faces = []
        for i in range(nx):
            for j in range(ny):
                a = i * (ny + 1) + j
                b = a + ny + 1
                faces.extend([(a, b, b + 1), (a, b + 1, a + 1)] if (i + j) % 2 else [(a, b, a + 1), (a + 1, b, b + 1)])
        mesh = trimesh.Trimesh(vertices, faces, process=False)
    center = mesh.centroid
    if case == "plane":
        center = np.average(
            mesh.triangles_center, weights=mesh.area_faces * layers(mesh.vertices, mesh.faces, 0), axis=0
        )
    mesh.apply_translation(-center)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(-pitch), [0, 1, 0]))
    mesh.apply_translation([0, 0, height])
    return mesh, mass


def simulate(
    case,
    samples,
    card_kernel="peskin3",
    card_steps=4,
    transport="donor",
    adaptive=False,
    fine_landing=False,
    sampling="vertex",
):
    data = run(
        case,
        samples,
        card_kernel,
        transport,
        adaptive,
        fine_landing=fine_landing,
        sampling=sampling,
        fine=card_steps == 103 and case in ("card", "flutter"),
    )
    if case in ("card", "flutter"):
        # A separate short solve resolves the first ten coupled steps without
        # changing dt mid-flight or interpolating the much coarser movie.
        probe = run(case, samples, card_kernel, transport, adaptive, release=True, sampling=sampling)
        _, v = trajectory(probe)
        data.update(
            release_time=probe["time"],
            release_velocity=v,
            release_residuals=probe["residuals"],
            release_sweeps=probe["sweeps"],
        )
    return data


def run(
    case, samples, card_kernel, transport, adaptive, *, release=False, fine=False, fine_landing=False, sampling="vertex"
):
    import genesis as gs

    from eden.engine.solvers.aero import AeroOptions
    from eden.engine.solvers.aero.refinement import MovingPatch
    from eden.engine.solvers.mochi import MochiOptions, create_mochi_scene
    from eden.engine.solvers.mochi.materials import Rigid, Shell

    _, _, h, size, origin = CASES[case]
    if case == "landing" and (fine_landing or transport != "donor"):
        # Keep the floor half a cell above the air boundary. The 30 mm
        # MUSCL run failed the contact solve near touchdown on Babel.
        h, size, origin = 0.02, (34, 28, 21), (-0.34, -0.28, -0.01)
    card = case in ("card", "flutter")
    subdivisions = 103 if fine else (2 if card and not release else 1)
    interval = RELEASE_DT if release else (0.005 if fine else DT)
    air = AeroOptions(
        resolution=size,
        spacing=h,
        transport=transport,
        shell_sampling=sampling,
        max_subcycles=128 if transport != "donor" else 32,
        interface_kernel=card_kernel if card else ("peskin3" if case == "plane" else "linear"),
        origin=origin,
        anderson_depth=0 if card else 8,
        coupling="strong",
        iterations=120,
        tolerance=1e-7,
        coupling_iterations=180,
        coupling_tolerance=1e-5 if release or fine else 0.002,
        boundaries=("open",) * 4 + ("wall" if case == "landing" else "open", "open"),
    )
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=interval / subdivisions, substeps=1, gravity=(0, 0, -9.81)),
        mochi_options=MochiOptions(
            aero=air,
            boundary_element_type="vertex" if case == "landing" else "P1Q3",
            step_kernel="pipeline",
            n_newton_iterations=64,
            pcg_abs_tol=1e-12,
            newton_abs_tol=1e-4,
            linear_tolerance_strategy="constant",
        ),
        show_viewer=False,
    )
    scene.options.profiling.show_FPS = False
    if case == "landing":
        scene.add_entity(
            gs.morphs.Plane(), material=Rigid(penalty_threshold=0.00015, penalty_smoothing_half_distance=0.00005)
        )
    mesh, mass = paper(case)
    rigidity = 10 * 2e9 * 0.0001**3 / (12 * (1 - 0.3**2))
    with TemporaryDirectory() as directory:
        path = Path(directory) / "paper.obj"
        mesh.export(path)
        sheet = scene.add_entity(
            gs.morphs.Mesh(file=str(path)),
            # E1 has a tenfold enhancement of the paper's plate rigidity.
            material=Shell(
                E={"plane": 2e9, "landing": 3.5e6}.get(case, 3.5e9),
                nu=0.3,
                bending_alpha=rigidity * 0.3 if case == "plane" else None,
                bending_beta=rigidity * 0.7 if case == "plane" else None,
                rho=800 if case != "landing" else mass / mesh.area / 0.001,
                thickness=0.00025 if card else (0.0001 if case == "plane" else 0.001),
                penalty_coefficient=1e8 if case == "landing" else 1e6,
                collider_type="none",
                mass_damping=0.0,
            ),
        )
        if case == "plane":
            sheet.set_shell_density(0.08 * layers(sheet.init_positions, sheet.elems, LAUNCH))
        try:
            scene.build(n_envs=1)
            if case == "plane":
                sheet.set_velocity([[2.7893451546568873, 0, 0.24403607969344285]])
            records = []
            drift = []
            aero = scene.mochi_solver.aero
            patch = MovingPatch(aero.grid) if adaptive and case != "landing" else None
            sweeps = []
            residuals = []
            intervals = samples if fine else 2 * samples
            for i in range(11 if release else intervals + 1):
                if i:
                    for _ in range(subdivisions):
                        scene.step()
                        if card and not release:
                            vx = sheet.get_vertices_velocity()[0, :, 0]
                            drift.append(float((vx * aero.mass).sum() / aero.mass.sum()))
                        sweeps.append(aero.sweeps.item())
                        residuals.append(aero.residual.item())
                x = sheet.get_vertices_position()[0].cpu().numpy().copy()
                contact = case == "landing" and bool(sheet.get_vertices_contact_force().abs().max().item())
                if case != "landing":
                    center = (x.min(0) + x.max(0)) / 2
                    if patch is None:
                        aero.grid.recenter(center)
                    elif i:
                        patch.sync(center, interval)
                    origin = aero.grid.options.origin
                if np.any(x < origin) or np.any(x > np.array(origin) + h * np.array(size)):
                    raise RuntimeError(f"Left air domain at {i * interval}s")
                records.append((i * interval, x, sheet.get_vertices_velocity()[0].cpu().numpy().copy(), contact))
                if case == "plane" and x[:, 2].min() <= 0:
                    break
            return dict(
                faces=sheet.elems,
                drift=np.asarray(drift),
                density=sheet.shell_density,
                sweeps=np.array(sweeps),
                residuals=np.array(residuals),
                **{k: np.asarray(v) for k, v in zip(("time", "vertices", "velocity", "contact"), zip(*records))},
            )
        finally:
            scene.destroy()


def turns(angles):
    """Count direction changes confirmed by a pitch excursion over two degrees."""
    low = high = angles[0]
    direction = count = 0
    for angle in angles[1:]:
        low, high = min(low, angle), max(high, angle)
        if direction <= 0 and angle - low > 2:
            count += int(direction != 0)
            high, direction = angle, 1
        elif direction >= 0 and high - angle > 2:
            count += int(direction != 0)
            low, direction = angle, -1
    return count


def trajectory(data):
    """Integrate over rest triangles, so stretching does not redistribute mass."""
    vertices = data["vertices"]
    faces = data["faces"]
    a, b, c = vertices[0, faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    area = area * data.get("density", 1.0)
    weights = np.bincount(faces.ravel(), weights=area.repeat(3), minlength=vertices.shape[1])
    weights /= weights.sum()
    return tuple(np.einsum("i,tij->tj", weights, data[key]) for key in ("vertices", "velocity"))


def plane_pitch(vertices):
    """Track the initial longitudinal axis using the best rigid fit to the folded shell."""
    centered = vertices - vertices.mean(axis=1, keepdims=True)
    u, _, vh = np.linalg.svd(centered[0].T @ centered)
    u[:, :, 2] *= np.linalg.det(u @ vh)[:, None]
    nose = np.array([np.cos(LAUNCH), 0, np.sin(LAUNCH)]) @ (u @ vh)
    return np.rad2deg(np.arcsin(nose[:, 2].clip(-1, 1)))


def pitch_history(vertices):
    x = vertices[0, :, 0]
    chord = vertices[:, np.isclose(x, x.max())].mean(1) - vertices[:, np.isclose(x, x.min())].mean(1)
    return np.rad2deg(np.unwrap(np.arctan2(chord[:, 2], chord[:, 0])))


def card_motion(vertices, vx):
    """Classify the specified observation window at STRING's 5 ms cadence."""
    pitch = pitch_history(vertices)
    net = float(pitch[-1] - pitch[0])
    reversals = int(np.count_nonzero(np.diff(np.sign(vx[np.abs(vx) > 0.01]))))
    n = turns(pitch)
    regime = "tumble" if abs(net) >= 180 else "flutter" if n >= 2 and reversals else "transient"
    return dict(
        pitch_span_deg=float(np.ptp(pitch)), net_pitch_deg=net, pitch_turns=n, drift_reversals=reversals, regime=regime
    )


def measure(case, data):
    t, x = data["time"], data["vertices"]
    center, v = trajectory(data)
    if not all(np.isfinite(a).all() for a in (t, x, center, v)):
        raise ValueError("Non-finite trajectory")
    result = dict(case=case, duration_s=float(t[-1]), drop_m=float(center[0, 2] - center[-1, 2]))
    if "sweeps" in data:
        result.update(max_sweeps=int(data["sweeps"].max()), max_residual_m_s=float(data["residuals"].max()))
    if case == "plane":
        distance = float(np.linalg.norm(center[-1, :2] - center[0, :2]))
        result.update(
            range_m=distance,
            peak_pitch_deg=float(plane_pitch(x).max()),
            max_forward_m=float((center[:, 0] - center[0, 0]).max()),
            glide_ratio=distance / result["drop_m"] if x[-1, :, 2].min() <= 0 and result["drop_m"] > 0 else None,
        )
    elif case == "landing":
        hits = t[data["contact"]]
        result.update(
            first_contact_s=float(hits[0]) if hits.size else None, minimum_clearance_m=float(x[:, :, 2].min())
        )
    else:
        frame_stride = round(0.005 / (t[1] - t[0]))
        k = 10 * frame_stride
        result["speed_ratio_50ms"] = float(-v[k, 2] / (9.81 * t[k])) if len(t) > k else None
        result["release_ratio"] = None
        if "release_time" in data:
            elapsed = float(data["release_time"][10])
            result.update(
                release_time_s=elapsed,
                release_ratio=float(-data["release_velocity"][10, 2] / (9.81 * elapsed)),
                release_max_residual_m_s=float(data["release_residuals"].max()),
            )
        last = np.searchsorted(t, 0.5, side="right")
        drift = data.get("drift", v[1:, 0])
        stride = len(drift) // (len(t) - 1)
        result.update(card_motion(x[:last:frame_stride], drift[: (last - 1) * stride]))
        if t[-1] < 0.5:
            result["regime"] = None
        if last < len(t):
            result["extended"] = card_motion(x[::frame_stride], drift)
    result["string"] = STRING[case]
    result["eden_minus_string"] = {
        key: result[key] - value
        for key, value in STRING[case].items()
        if isinstance(value, float) and result[key] is not None and (key != "net_pitch_deg" or t[-1] >= 0.5)
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*CASES, "all"), default="card", help="Benchmark to run")
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Track flying shells with two levels of air resolution (fixed grid for landing)",
    )
    parser.add_argument(
        "--fine-landing", action="store_true", help="Use 20 mm air cells for donor landing to match the MUSCL grid"
    )
    parser.add_argument(
        "--sampling", choices=("vertex", "centroid"), default="vertex", help="Air contact locations on the sheet"
    )
    parser.add_argument(
        "--transport",
        choices=("donor", "muscl", "particles", "flowmap"),
        default="donor",
        help="Air momentum transport",
    )
    parser.add_argument(
        "--card-steps",
        type=int,
        choices=(4, 103),
        default=4,
        help="Solver steps per 5 ms for free cards. Use 103 for the S7 timing study.",
    )
    parser.add_argument(
        "--card-kernel", choices=("linear", "peskin3"), default="peskin3", help="Air interpolation for both free cards"
    )
    parser.add_argument(
        "-s", "--steps", type=int, help="Number of 5 ms samples to simulate (defaults to each case's benchmark length)"
    )
    parser.add_argument("-c", "--cpu", action="store_true", help="Run on CPU")
    parser.add_argument("-r", "--record", action="store_true", help="Save NPZ and JSON")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("renders/aero"), help="Recording directory")
    parser.add_argument("--video", action="store_true", help="Record and render MP4")
    parser.add_argument("--replay", action="store_true", help="Render saved NPZ")
    args = parser.parse_args()
    if (args.steps is not None and args.steps < 1) or (
        args.replay and (args.video or args.record or args.steps is not None)
    ):
        parser.error("Use positive steps and replay separately from recording.")
    if (args.video or args.replay) and not shutil.which("ffmpeg"):
        parser.error("Install FFmpeg with libx264 or use --record.")
    if not args.replay:
        import genesis as gs

        en.init(backend=gs.cpu if args.cpu else gs.gpu, precision="64")
    for case in CASES if args.case == "all" else (args.case,):
        path = args.output_dir / f"aero_bench_{case}.npz"
        if args.replay:
            with np.load(path) as archive:
                data = dict(archive)
        else:
            data = simulate(
                case,
                3 if en.is_smoke() else (args.steps if args.steps is not None else CASES[case][0]),
                args.card_kernel,
                args.card_steps,
                args.transport,
                args.adaptive,
                args.fine_landing,
                args.sampling,
            )
        report = json.dumps(measure(case, data), indent=2, allow_nan=False)
        print(report)
        if args.record or args.video:
            path.parent.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(path, **data)
            path.with_suffix(".json").write_text(report + "\n")
        if args.video or args.replay:
            if __package__:
                from examples.recipes.physics._benchmark_video import render
            else:
                from _benchmark_video import render
            render(path, case, data)


if __name__ == "__main__":
    main()
