"""Run a NeDO simulation from a standalone YAML plan and export its trajectory.

---
tier: recipe
capabilities: [solver.nedo]
hardware: cpu
run: uv run python examples/recipes/nedo/standalone.py --config ../nedo/examples/configs/beam-stiffness-ratio.yaml --weights ../nedo/checkpoints/2026-12-05.pt -o outputs/beam -s 1
---

Use the plans and weights from https://github.com/zhojyu/nedo at 7fdfb8c.
See docs/guides/nedo.md for asset setup and CUDA garment examples.
"""

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import permutations
from pathlib import Path

import eden  # isort: skip
import genesis as gs  # isort: skip
import numpy as np
import torch
import trimesh
import yaml
from genesis.engine.state_change import untracked_launches
from genesis.utils.geom import euler_to_R
from genesis.utils.misc import qd_to_torch

from eden.engine.solvers.nedo import (
    ClothMesh,
    NedoCloth,
    NedoColliderContact,
    NedoElastic,
    NedoMesh,
    NedoOptions,
    SolidMesh,
    create_nedo_scene,
)
from eden.engine.solvers.nedo.model import bending_edges
from eden.engine.solvers.nedo.motion import MotionStepper
from eden.engine.solvers.nedo.solver import NedoErrorCode

if __package__:
    from examples.recipes.nedo._cuda import run as run_cuda
    from examples.recipes.nedo._garments import load_garments
    from examples.recipes.nedo._metrics import measure
else:
    from _cuda import run as run_cuda
    from _garments import load_garments
    from _metrics import measure


def _reuse_contacts(plan):
    """Moving garment attachments can pull panels far from a cached contact configuration."""
    if plan.get("deformable_body") not in (None, False):
        # Joint DAT bounds both surfaces relative to the shared query snapshot.
        return plan["solver"].get("reuse_contacts", False)
    if plan.get("attachment_stiffness", 0) > 0 and "body_motion" not in plan:
        return False
    return plan["solver"].get("reuse_contacts", False)


def _contact_capacities(config, mesh, default):
    """Convert row and aggregate reservations to storage per vertex and edge."""

    def reserve(key):
        pair = config.get(key)
        if pair is None:
            return (0, 0)
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or any(type(x) is not int or x < 0 for x in pair):
            raise ValueError(f"{key} must contain two nonnegative integers.")
        return pair

    vt, ee = reserve("grid_row_reserve")
    total_vt, total_ee = reserve("graph_pair_reserve")
    if total_ee and config.get("ee_buffer_size") is None:
        faces = mesh.faces if isinstance(mesh, ClothMesh) else mesh.surface
        edges = max(1, len(bending_edges(faces, contact_only=True)))
        ee = max(ee, (total_ee + edges - 1) // edges)
    vertices = len(mesh.positions)
    vt = max(vt, (total_vt + vertices - 1) // vertices)
    return (
        max(default, vt) if config.get("vt_buffer_size") is None else config["vt_buffer_size"],
        max(2 * default, ee) if config.get("ee_buffer_size") is None else config["ee_buffer_size"],
    )


@dataclass
class Example:
    plan: dict
    mesh: ClothMesh | SolidMesh
    start: np.ndarray
    components: np.ndarray
    duration: float
    body_at: Callable[[float], np.ndarray] | None = None
    body_faces: np.ndarray | None = None
    collision_faces: np.ndarray | None = None
    garment: dict | None = None
    skin: dict | None = None

    @property
    def dt(self):
        return self.plan["physics"]["dt"]

    @property
    def steps(self):
        return self.plan.get("steps", int(np.floor(self.duration / self.dt + 1e-7)))

    def build(self, weights, *, camera=None, **overrides):
        ph, m, c = (self.plan[k] for k in ("physics", "material", "solver"))
        margin = ph["cloth_contact_radius"]
        query_radius = c["query_radius"]
        if self.plan.get("deformable_body") not in (None, False):
            from eden.engine.solvers.nedo.deformable_body import body_config

            if self.body_at is None or self.plan.get("scene", {}).get("type") == "squishy_ball":
                raise ValueError("Deformable body requires a recorded triangle surface.")
            query_radius *= body_config(self.plan).query_radius_scale
        ke = ph["cloth_contact_stiffness"]
        capacity = 384 if self.plan.get("scene", {}).get("type") == "squishy_ball" else 128
        if c["query_radius"] >= 0.02 and self.garment and "cloth_positions" in self.garment:
            # Deep folds in the recorded dances exceed 320 vertex candidates at a 2 cm radius.
            # Joint motion also allocates a separate body contact workspace.
            capacity = 1536 if "body_motion" in self.plan else 640
        backend = overrides.pop("collision_backend", c.get("collision_backend", "grid"))
        if backend not in ("counting", "grid"):
            raise ValueError(f"Unknown collision backend {backend!r}. Choose grid or counting.")
        # Explicit row limits request deterministic truncation, which requires the grid layout.
        if any(c.get(k) is not None for k in ("vt_buffer_size", "ee_buffer_size")) or any(
            k in overrides for k in ("vertex_contact_buffer_size", "edge_contact_buffer_size")
        ):
            backend = "grid"
        if backend == "counting":
            capacity = min(capacity, 256)
        vt, ee = _contact_capacities(c, self.mesh, capacity)
        # Coupled scatter needs no triangle reverse index. Spend its former
        # storage on direct VT rows so dense folds avoid a second search.
        if (
            backend == "counting"
            and self.plan.get("deformable_body") not in (None, False)
            and not overrides.get("rest_shape_contact_exclusion_radius", c.get("rest_exclusion_radius", 0))
        ):
            vt = max(vt, 2 * capacity)
        modes = {"adaptive": "inertia-adaptive", "gravity": "inertia-full", "inertial": "inertia-velocity-only"}
        stretch = c.get("predictor_stretch")
        if stretch is not None:
            if not overrides.get("warp_contacts", c.get("warp_contacts")):
                raise ValueError("solver.predictor_stretch requires warp_contacts=True.")
            if not isinstance(stretch, (int, float)) or not np.isfinite(stretch) or stretch <= 1.0:
                raise ValueError("Set solver.predictor_stretch to a finite rest length ratio greater than 1.")
        mode = c.get("initialization", "adaptive")
        if mode not in modes:
            raise ValueError(f"Unknown initialization {mode!r}. Choose one of {tuple(modes)}.")
        if "body_motion" in self.plan and not c.get("dat", True):
            raise ValueError("Joint body motion requires solver.dat=true.")
        opts = {
            "initialization": modes[mode],
            "collision_backend": backend,
            "dat": c.get("dat", True),
            "reuse_contacts": _reuse_contacts(self.plan),
            "cuda_graph": c.get("cuda_graph", True),
            "checkpoint": str(Path(weights).resolve()),
            "checkpoint_format": "standalone",
            "network_backend": "triton" if overrides.get("warp_contacts", c.get("warp_contacts")) else "quadrants",
            "warp_contacts": c.get("warp_contacts", False),
            "scale_by": "world",
            "iterations": c["iterations"],
            "damping_rate": ph.get("damping_rate", 0),
            "enable_self_contact": ke > 0,
            "soft_contact_ke": ke or 1000,
            "soft_contact_mu": m["friction"] if m.get("cloth_friction") is None else m["cloth_friction"],
            "self_contact_margin": margin,
            "self_contact_gap": query_radius - margin,
            "edge_parallel_epsilon": c["edge_eps"],
            "topological_contact_filter_threshold": c["filter_rings"],
            "rest_shape_contact_exclusion_radius": c.get("rest_exclusion_radius", 0),
            "dat_conservative_bound_relaxation": c.get("dat_gamma", 0.85),
            "friction_epsilon": ph["friction_eps"],
            "vertex_contact_buffer_size": vt,
            "edge_contact_buffer_size": ee,
            "self_contact_force_storage": "gather",
            "collider_contact": NedoColliderContact(
                ke=ph["body_contact_stiffness"] or 1000, mu=m["friction"], margin=0
            ),
        }
        if overrides.get("warp_contacts", opts["warp_contacts"]):
            # The captured energy and detector use the recorded material
            # and contact settings. Never silently discard scene overrides.
            unsupported = overrides.keys() - {
                "warp_contacts",
                "iterations",
                "network_backend",
                "precision",
                "dat",
                "reuse_contacts",
                "cuda_graph",
                "edge_parallel_epsilon",
                "topological_contact_filter_threshold",
                "dat_conservative_bound_relaxation",
            }
            if unsupported:
                raise ValueError(f"Set {sorted(unsupported)} in the garment plan or disable warp_contacts.")
        scene = create_nedo_scene(
            nedo_options=NedoOptions(**(opts | overrides)),
            sim_options=gs.options.SimOptions(dt=self.dt, gravity=(0.0, -ph["gravity"], 0.0)),
            show_viewer=False,
        )
        motion = None
        sc = self.plan.get("scene", {})
        if sc.get("type") == "squishy_ball":
            side, h = sc["ground_side"], sc["ground_thickness"]
            scene.add_entity(gs.morphs.Box(size=(side, h, side), pos=(0.0, -h / 2, 0.0), fixed=True))
        elif self.body_at is not None:
            motion = MotionStepper(
                self.body_at(0),
                self.collision_faces if self.collision_faces is not None else self.body_faces,
                self.garment or {},
                self.plan,
                display_faces=self.body_faces,
            )
            scene.nedo_solver.set_stepper(motion)
        entity = scene.add_entity(
            NedoMesh(mesh=self.mesh, initial_positions=self.start, skin=self.skin),
            material=NedoCloth() if isinstance(self.mesh, ClothMesh) else NedoElastic(),
        )
        if camera is not None:
            scene.add_camera(**camera)
        scene.build()
        return scene, entity, motion

    def advance(self, scene, motion, step):
        if motion is not None:
            motion.set_target(self.body_at(step * self.dt))
        sc = self.plan.get("scene", {})
        if sc.get("type") == "twist":
            # The position setter clears latched errors. Check them before prescribing the next pin pose.
            scene.nedo_solver.check_errno()
            ids = np.flatnonzero(~self.mesh.active)
            points = self.start[ids].copy()
            angle = np.rad2deg((step - 1) * self.dt * sc["angular_velocity"])
            for sign in (-1, 1):
                mask = np.sign(points[:, 1]) == sign
                points[mask] = points[mask] @ euler_to_R([0.0, sign * angle, 0.0]).T
            scene.nedo_solver.set_particles_pos(points.astype(np.float32), particles_idx=ids)
        scene.step(update_visualizer=False)


def _align(rest, start, labels):
    """Fit each panel independently, preserving its metric and handedness."""
    result = np.empty_like(rest)
    for label in np.unique(labels):
        subset = labels == label
        x, y = rest[subset], start[subset]
        x = x - x.mean(0)
        u, _, vt = np.linalg.svd(x.T @ (y - y.mean(0)))
        u[:, -1] *= np.linalg.det(u @ vt)
        result[subset] = x @ u @ vt + y.mean(0)
    return result


def _ground(sc):
    side, h = sc["ground_side"], sc["ground_thickness"]
    return trimesh.creation.box(extents=(side, h, side)).apply_translation([0, -h / 2, 0])


def _sphere(sc):
    n, layers, r = sc["resolution"], sc["layers"], sc["sphere_radius"]
    grid = np.linspace(-0.5, 0.5, n) * sc["side"]
    x, z = np.meshgrid(grid, grid, indexing="ij")
    base = np.column_stack((x.ravel(), np.full(n * n, 2 * r + sc["height"]), z.ravel()))
    rest = np.vstack(
        [
            base @ euler_to_R([0.0, i * sc["layer_rotation_step_degrees"], 0.0]).T + [0, i * sc["layer_gap"], 0]
            for i in range(layers)
        ]
    )
    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    tri = np.column_stack((a, a + n + 1, a + n, a, a + 1, a + n + 1)).reshape(-1, 3)
    cloth = {
        "rest": rest,
        "triangles": np.vstack([tri + i * n * n for i in range(layers)]),
        "component_id": np.repeat(np.arange(layers), n * n),
    }
    sphere = trimesh.creation.icosphere(subdivisions=sc["sphere_subdivisions"], radius=r)
    ground = _ground(sc)
    for _ in range(3):
        ground = ground.subdivide()

    def sample(t):
        u = np.clip((t - sc["settle_seconds"]) / sc["rotation_seconds"], 0, 1)
        degrees = 360 * u**3 * (10 - 15 * u + 6 * u * u)
        return np.vstack((sphere.vertices @ euler_to_R([0.0, degrees, 0.0]).T + [0, r, 0], ground.vertices))

    duration = sum(sc[k + "_seconds"] for k in ("settle", "rotation", "hold"))
    return cloth, duration, sample, np.vstack((sphere.faces, ground.faces + len(sphere.vertices)))


@dataclass(frozen=True)
class _RecordedTrajectory:
    times: np.ndarray
    frames: np.ndarray

    def __call__(self, t):
        times, frames = self.times, self.frames
        i = np.searchsorted(times, t)
        if i == 0 or i == len(times):
            return frames[0 if i == 0 else -1]
        return frames[i - 1] + np.float32((t - times[i - 1]) / (times[i] - times[i - 1])) * (frames[i] - frames[i - 1])

    def sample_batch(self, t, frames):
        """Interpolate a batch on the device holding the recording."""
        if len(self.times) == 1:
            return frames[:1].expand(len(t), -1, -1)
        i = (np.searchsorted(self.times, t, side="right") - 1).clip(0, len(self.times) - 2)
        weight = ((t - self.times[i]) / (self.times[i + 1] - self.times[i])).clip(0, 1)
        ids = torch.as_tensor(i, device=frames.device)
        w = torch.as_tensor(weight, device=frames.device, dtype=frames.dtype)
        return torch.lerp(frames[ids], frames[ids + 1], w[:, None, None])


def _trajectory(body, plan):
    times = body["timestamps"].astype(float)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all():
        raise ValueError("Expected a non-empty vector of finite body timestamps.")
    times -= times[0]
    frames = body["vertices"]
    if len(times) != len(frames) or not np.all(np.diff(times) > 0):
        raise ValueError("Body timestamps must increase and match the number of frames.")

    return times[-1] + plan.get("hold_seconds", 0), _RecordedTrajectory(times, frames)


def _cloth(plan, path):
    sc, m = plan.get("scene", {}), plan["material"]
    kind = sc.get("type", "recorded")
    active = sample = faces = collision = None
    if kind == "cloth_sphere":
        garment, duration, sample, faces = _sphere(sc)
    else:
        if kind == "recorded":
            garment = load_garments(path, plan.get("garment_files", ["garment.npz"]), plan.get("component_ids"))
            if plan.get("attachment_stiffness", 0) and "cloth_vertex_ids" not in garment:
                raise ValueError("attachment_stiffness requires body attachment data in the garment archives.")
            if plan.get("attachment_stiffness", 0) and not len(garment["cloth_vertex_ids"]):
                plan = dict(plan, attachment_stiffness=0)
        else:
            with np.load(path / "garment.npz") as archive:
                garment = dict(archive)
        if kind == "twist":
            y = garment["rest"][:, 1]
            active = ~(np.isclose(y, y.min()) | np.isclose(y, y.max()))
            dt = plan["physics"]["dt"]
            duration = dt * (1 + round(2 * np.pi * sc["turns_per_side"] / sc["angular_velocity"] / dt))
        elif kind == "recorded":
            with np.load(path / "body.npz") as body:
                duration, sample = _trajectory(body, plan)
                faces = body["body_triangles"]
                if plan.get("exclude_hand_contact"):
                    collision = body["body_triangles_without_hands"]
        else:
            raise ValueError(f"Unknown scene type {kind!r}")
    rest, labels = garment["rest"], garment["component_id"]
    start = garment.get("cloth_positions", rest) if kind == "recorded" else rest
    if len(garment.get("stitch_indices", ())):
        rest = _align(rest, start, labels)
    mesh = ClothMesh(
        rest,
        garment["triangles"],
        density=m["density"],
        active=active,
        velocity=garment.get("cloth_velocities", (0.0, 0.0, 0.0)),
        radius=plan["physics"]["cloth_contact_radius"],
        tri_ke=m["tri_ke"],
        tri_ka=m["tri_ka"],
        tri_kd=0.0,
        edge_ke=m["edge_ke"],
        edge_kd=0.0,
        flat_bending_rest=True,
    )
    return Example(plan, mesh, start, labels, duration, sample, faces, collision, garment)


def _beam(sc):
    dims = np.array(sc["cells"])
    h = sc["cell_size"]
    x = np.indices(dims + 1).reshape(3, -1).T * h
    origins = np.ravel_multi_index(np.indices(dims).reshape(3, -1), dims + 1)
    strides = ((dims[1] + 1) * (dims[2] + 1), dims[2] + 1, 1)
    tets = np.vstack([origins[:, None] + np.cumsum((0, *order)) for order in permutations(strides)])
    flip = np.linalg.det(x[tets[:, 1:]] - x[tets[:, :1]]) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    active = x[:, 0] > 0
    bands = (x[tets, 0].mean(1) * sc["bands"] / x[:, 0].max()).astype(int) % 2
    masses = young = None
    if sc["vertical"]:
        x = x[:, [1, 0, 2]].copy()
        x[:, 1] *= -1
        masses = np.bincount(tets.ravel(), np.repeat(np.array(sc["band_densities"])[bands] * h**3 / 24, 4))
    else:
        young = np.array(sc["band_young"])[bands]
    return x, tets, active, masses, young


def _solid(plan, path):
    sc, m = plan["scene"], plan["material"]
    skin = active = masses = sample = faces = young = None
    if sc["type"] == "layered_beam":
        x, tets, active, masses, young = _beam(sc)
        start = x
    else:
        with np.load(path) as data:
            tets = data["tets"]
            if sc["type"] == "teapot":
                x = data["rest"].astype(float)
                skin = {k: data[k] for k in ("skin_tets", "skin_weights", "faces")}
                if sc["initialization"] == "random":
                    start = np.random.default_rng(sc["seed"]).uniform(x.min(0), x.max(0), x.shape)
                elif sc["initialization"] == "flat":
                    start = x.copy()
                    start[:, 1] = 0
                else:
                    raise ValueError("Expected random or flat teapot initialization.")
            else:
                x = data["vertices"].astype(float)
                x = (x - (x.max(0) + x.min(0)) / 2) * (sc["diameter"] / np.ptp(x, axis=0).max())
                x = x @ euler_to_R(sc["tilt_degrees"]).T
                x[:, 1] += sc["drop_height"] - x[:, 1].min()
                start = x
                ground = _ground(sc)
                faces = ground.faces

                def sample(t):
                    return ground.vertices

    if young is None:
        young = m["young_modulus"]
    nu = m["poisson_ratio"]
    mu = young / (2 * (1 + nu))
    lam = 2 * mu * nu / (1 - 2 * nu)
    # Newton adds mu to the volumetric coefficient in the force kernel.
    mesh = SolidMesh(
        x,
        tets,
        density=m["density"],
        masses=masses,
        active=active,
        radius=plan["physics"]["cloth_contact_radius"],
        k_mu=mu,
        k_lambda=lam if m["lame_shift"] else lam - mu,
    )
    return Example(
        plan,
        mesh,
        start,
        np.zeros(len(x) if skin is None else len(skin["skin_tets"]), dtype=int),
        sc["duration"],
        sample,
        faces,
        skin=skin,
    )


def load_example(config, assets=None, *, component_ids=None):
    """Read a standalone example YAML. assets points at the extracted nedo-examples directory."""
    config = Path(config)
    plan = yaml.safe_load(config.read_text())
    base = yaml.safe_load((config.parent / plan["base_config"]).read_text())
    for key in ("solver", "physics", "material"):
        plan[key] = base[key] | plan.get(key, {})
    if component_ids is not None:
        plan["component_ids"] = list(component_ids)
    if ("component_ids" in plan or "garment_files" in plan) and plan.get("scene", {}).get(
        "type", "recorded"
    ) != "recorded":
        raise ValueError("component_ids and garment_files require a recorded cloth sequence.")
    path = Path(plan.get("sequence", "."))
    if assets is not None and "nedo-examples" in path.parts:
        path = Path(assets).joinpath(*path.parts[path.parts.index("nedo-examples") + 1 :])
    else:
        path = config.parent / path
    if plan.get("scene", {}).get("type") in ("layered_beam", "teapot", "squishy_ball"):
        return _solid(plan, path)
    return _cloth(plan, path)


def _morton_order(example):
    """Reindex the simulation only. Preserve the source order of pins, body and output vertices."""
    mesh = example.mesh
    if not mesh.active.all():
        return example, None
    x = mesh.positions
    grid = ((x - x.min(0)) / np.maximum(np.ptp(x, axis=0), 1e-6) * 1023).clip(0, 1023).astype(np.uint32)
    code = np.zeros(len(x), np.uint32)
    for bit in range(10):
        for axis in range(3):
            code |= ((grid[:, axis] >> bit) & 1) << (3 * bit + axis)
    order = np.argsort(code, kind="stable")
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    fields = {key: getattr(mesh, key)[order] for key in ("positions", "radius", "active", "velocity")}
    if mesh.masses is not None:
        fields["masses"] = mesh.masses[order]
    cloth = isinstance(mesh, ClothMesh)
    cells = inverse[mesh.faces if cloth else mesh.tets]
    elements = np.argsort(cells.min(1), kind="stable")
    if cloth:
        fields["faces"] = cells[elements]
    else:
        fields["tets"] = cells[elements]
        fields["surface"] = inverse[mesh.surface]
        for key in ("k_mu", "k_lambda", "k_damp"):
            fields[key] = getattr(mesh, key)[elements]
    garment = example.garment
    if garment is not None:
        garment = garment.copy()
        for key in ("stitch_indices", "cloth_vertex_ids"):
            if key in garment:
                garment[key] = inverse[garment[key]]
    skin = example.skin
    if skin is not None:
        skin = skin | {"skin_tets": inverse[skin["skin_tets"]]}
    return replace(
        example, mesh=replace(mesh, **fields), start=example.start[order], garment=garment, skin=skin
    ), inverse


class _RetryContacts(Exception):
    """Replay a failed private rollout without carrying its invalid state forward."""


def _contact_retry(solver, config, overrides, continuous):
    """Only retry a latched pair overflow. Never relax an explicit capacity or caller override."""
    flags = int(np.bitwise_or.reduce(solver.nedo_state.errno.to_numpy()))
    overflow = False
    for code, key, option in (
        (NedoErrorCode.NEDO_SELF_CONTACT_VT_OVERFLOW, "vt_buffer_size", "vertex_contact_buffer_size"),
        (NedoErrorCode.NEDO_SELF_CONTACT_EE_OVERFLOW, "ee_buffer_size", "edge_contact_buffer_size"),
    ):
        if flags & int(code):
            if config.get(key) is not None or option in overrides:
                return None
            overflow = True
    if overflow and continuous and "reuse_contacts" not in overrides:
        return "fresh_contacts"
    return None


def rollout(example, weights, output, steps=None, *, morton=False, **overrides):
    """Export saved frames. Recover from implicit pair overflows by replaying from frame zero."""
    retries = []
    while True:
        try:
            return _rollout(example, weights, output, steps, morton, overrides, retries)
        except _RetryContacts as exc:
            # Leave this exception scope before allocating another scene.
            action, step = exc.args
            retries.append({"action": action, "step": step})
            overrides["reuse_contacts"] = False
            gs.logger.warning(f"Contact overflow at step {step}. Replaying from step zero with {action}.")


def _save_rollout(output, example, saved, positions, bodies, faces, body_faces, result, **extra):
    """Serialize both solver paths with identical mesh, timing and metadata conventions."""
    result["backend"] = gs.backend.name
    np.savez(
        output / "rollout.npz",
        positions=positions,
        body_positions=bodies,
        faces=faces,
        body_faces=body_faces,
        component_id=example.components,
        saved_steps=saved,
        times=saved * example.dt,
        dt=example.dt * example.plan["save_stride"],
        metadata_json=json.dumps(result),
        **extra,
    )
    (output / "plan.yaml").write_text(yaml.safe_dump(example.plan))
    (output / "result.json").write_text(json.dumps(result, indent=2))


def _rollout(example, weights, output, steps, morton, overrides, retries):
    count = example.steps if steps is None else steps
    if not 0 <= count <= example.steps:
        raise ValueError(f"Expected steps in [0, {example.steps}], got {count}.")
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    stride = example.plan["save_stride"]
    if stride <= 0 or example.plan.get("check_stride", stride) <= 0:
        raise ValueError("save_stride and check_stride must be positive.")
    saved = np.unique(np.append(np.arange(0, count, stride, dtype=int), count))
    if overrides.get("warp_contacts", example.plan["solver"].get("warp_contacts")):
        cfg = example.plan["solver"] | overrides
        if (
            not count
            or gs.backend != gs.cuda
            or example.garment is None
            or not isinstance(example.body_at, _RecordedTrajectory)
            or not example.mesh.active.all()
            or "body_motion" in example.plan
            or not example.plan.get("check_stride")
            or not cfg.get("dat")
            or not cfg.get("reuse_contacts")
            or not cfg.get("cuda_graph", True)
            or cfg.get("collision_backend") != "counting"
            or cfg.get("iterations", 0) <= 0
            or overrides.keys()
            - {"warp_contacts", "collision_backend", "reuse_contacts", "network_backend", "precision"}
            or overrides.get("network_backend", "triton") != "triton"
            or overrides.get("precision", "auto") not in ("auto", "fp16")
            or cfg.get("vt_buffer_size") is not None
            or cfg.get("ee_buffer_size") is not None
        ):
            raise ValueError(
                "warp_contacts requires recorded CUDA cloth, Triton FP16, counting DAT and contact reuse. Use --no-warp-contacts for the native solver."
            )
        simulation, inverse = _morton_order(example)
        try:
            scene, _, motion = simulation.build(weights, **overrides)
        except ModuleNotFoundError as exc:
            if exc.name is None or exc.name.split(".")[0] not in ("cuda", "triton"):
                raise
            raise ImportError("Install the nedo-warp extra and Triton or disable --warp-contacts.") from exc
        try:
            positions, bodies, result = run_cuda(scene, motion, example, inverse, weights, output, count, saved)
            return _save_rollout(
                output, example, saved, positions, bodies, example.mesh.faces, example.body_faces, result
            )
        finally:
            scene.destroy()
    simulation, inverse = _morton_order(example) if morton else (example, None)
    scene, entity, motion = simulation.build(weights, **overrides)
    try:
        skin = example.skin
        faces = example.mesh.faces if isinstance(example.mesh, ClothMesh) else example.mesh.surface
        if skin is not None:
            faces = skin["faces"]
        body_faces = example.body_faces if example.body_faces is not None else np.empty((0, 3), dtype=int)
        positions = np.empty((len(saved), len(example.components), 3), dtype=np.float32)
        bodies = np.empty((len(saved), 0 if example.body_at is None else len(example.body_at(0)), 3), dtype=np.float32)
        check_stride = example.plan.get("check_stride", stride)
        solver = scene.nedo_solver
        continuous = (
            solver.options.reuse_contacts
            and solver.options.dat
            and solver.options.dat_init_max_passes > 1
            and solver.stepper.self_contact is not None
            and solver.stepper.body_contacts is None
            and (motion is None or motion.joint is None or motion.deformable is not None)
            and bool(np.all(solver.model.particle_free))
        )
        # This private, autonomous scene has no callbacks or other solvers to update.
        direct = (
            isinstance(simulation.mesh, SolidMesh)
            and motion is None
            and solver.stepper._free_iteration is not None
            and solver.stepper.network_backend == "triton"
            and simulation.plan.get("scene", {}).get("type") not in ("twist", "squishy_ball")
        )
        # Recorded scenes also have a single solver. Stage targets in small chunks so
        # frame uploads do not force a device synchronization on every substep.
        recorded_cuda = (
            motion is not None
            and gs.backend == gs.cuda
            and gs.use_ndarray
            and solver.stepper.network_backend == "triton"
        )
        if recorded_cuda:
            target = qd_to_torch(motion.body.target, copy=False)[:, 0]
            body_view = qd_to_torch(motion.body.pos, copy=False)[:, 0]
            chunk_size = 64
            direct = True
        live_pos = qd_to_torch(solver.nedo_state.particles.pos, copy=False)[:, 0] if direct else None
        events = range(count + 1)
        started = time.monotonic()
        recorded = 0
        failure = None
        try:
            with (output / "metrics.jsonl").open("w") as log:
                for step in events:
                    if step and direct:
                        if recorded_cuda:
                            offset = (step - 1) % chunk_size
                            if offset == 0:
                                frames = np.stack(
                                    [
                                        simulation.body_at(i * simulation.dt)
                                        for i in range(step, min(step + chunk_size, count + 1))
                                    ]
                                ).astype(np.float32, copy=False)
                                if frames.shape[1:] != motion.vertices.shape or not np.isfinite(frames).all():
                                    raise ValueError(f"Invalid body targets starting at step {step}.")
                                targets = torch.as_tensor(frames, device=target.device)
                            target.copy_(targets[offset])
                            solver.stepper._continuous = continuous and step > 1
                        with untracked_launches(refresh=True):
                            solver.substep_post_coupling()
                    elif step:
                        # This private scene has no state restores, edits or callbacks between steps.
                        solver.stepper._continuous = continuous and step > 1
                        simulation.advance(scene, motion, step)
                    record = step == saved[recorded]
                    check = step > 0 and (step % check_stride == 0 or step == count)
                    if not (record or check):
                        continue
                    scene.nedo_solver.check_errno()
                    pos = (live_pos if direct else entity.get_particles_pos()).cpu().numpy()
                    body = None
                    if motion is not None:
                        body = body_view.cpu().numpy() if recorded_cuda else motion.body.pos.to_numpy()[:, 0]
                    elif example.body_at is not None:
                        body = example.body_at(step * example.dt)
                    if not np.isfinite(pos).all() or (body is not None and not np.isfinite(body).all()):
                        raise FloatingPointError(f"Non-finite frame at step {step}.")
                    if record:
                        display = pos[inverse] if inverse is not None else pos
                        if skin is not None:
                            display = np.einsum("ijk,ij->ik", display[skin["skin_tets"]], skin["skin_weights"])
                        if not np.isfinite(display).all():
                            raise FloatingPointError(f"Non-finite display mesh at step {step}.")
                        positions[recorded] = display
                        if body is not None:
                            bodies[recorded] = body
                        recorded += 1
                    if check:
                        row = measure(
                            simulation, scene.nedo_solver, motion, step, time.monotonic() - started, pos, body
                        )
                        print(json.dumps(row, allow_nan=False), file=log, flush=True)
        except (Exception, KeyboardInterrupt) as exc:
            failure = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, gs.GenesisException):
                retry = _contact_retry(solver, example.plan["solver"], overrides, continuous)
                if retry:
                    raise _RetryContacts(retry, step) from exc
            raise
        finally:
            if recorded:
                extra = {}
                sc = example.plan.get("scene", {})
                if sc.get("type") == "layered_beam":
                    axis = int(sc["vertical"])
                    dist = np.abs(example.start[faces, axis]).mean(1)
                    extra["face_component_id"] = (
                        np.minimum(
                            (dist * sc["bands"] / np.abs(example.start[:, axis]).max()).astype(int), sc["bands"] - 1
                        )
                        % 2
                    )
                result = {
                    "steps": int(saved[recorded - 1]),
                    "status": "complete" if failure is None else "failed",
                    "failure": failure,
                    "requested_steps": count,
                    "seconds": time.monotonic() - started,
                    "network_backend": scene.nedo_solver.stepper.network_backend,
                    "precision": scene.nedo_solver.stepper.precision,
                    "contact_retries": retries,
                    "contact_rows": [
                        solver.options.vertex_contact_buffer_size,
                        solver.options.edge_contact_buffer_size,
                    ],
                    "cuda_graph": solver.options.cuda_graph,
                    "collision_backend": solver.options.collision_backend,
                    "deformable_body": example.plan.get("deformable_body", False),
                    "dat": solver.options.dat,
                    "reuse_contacts": solver.options.reuse_contacts,
                    "initialization": solver.options.initialization,
                    "continuous_contacts": continuous,
                    "morton": inverse is not None,
                    "total_steps": example.steps,
                    "checkpoint": str(weights),
                    "iterations": scene.nedo_solver.options.iterations,
                }
                _save_rollout(
                    output,
                    example,
                    saved[:recorded],
                    positions[:recorded],
                    bodies[:recorded],
                    faces,
                    body_faces,
                    result,
                    **extra,
                )
    finally:
        scene.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="Standalone NeDO YAML plan.")
    parser.add_argument("--weights", type=Path, required=True, help="Released NeDO checkpoint.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Directory for the trajectory, plan and metrics.",
    )
    parser.add_argument("--assets", type=Path, help="Root of the extracted nedo-examples assets.")
    parser.add_argument(
        "--component-ids",
        type=int,
        nargs="+",
        help="Simulate only these recorded garment panels, keeping complete seams.",
    )
    contacts = parser.add_mutually_exclusive_group()
    contacts.add_argument(
        "--fresh-contacts", dest="reuse", action="store_false", help="Rebuild the contact list every step."
    )
    contacts.add_argument(
        "--reuse-contacts", dest="reuse", action="store_true", help="Force reuse even for moving attachments."
    )
    parser.set_defaults(reuse=None)
    parser.add_argument(
        "--predictor-stretch", type=float, help="Relax edges above this rest length ratio in the CUDA initial guess."
    )
    parser.add_argument(
        "--warp-contacts", action=argparse.BooleanOptionalAction, help="Use the optional NeDO CUDA garment backend."
    )
    parser.add_argument("-s", "--steps", type=int, help="Steps to export (default: the entire plan).")
    parser.add_argument("--network-backend", choices=("quadrants", "triton"), help="Backend for the learned optimizer.")
    parser.add_argument(
        "--precision", choices=("auto", "fp32", "tf32", "fp16"), default="auto", help="Network arithmetic precision."
    )
    parser.add_argument(
        "--morton", action="store_true", help="Spatially order unpinned meshes while preserving exported vertex order."
    )
    parser.add_argument(
        "--deformable-body", action=argparse.BooleanOptionalAction, help="Override the plan’s deformable body setting."
    )
    parser.add_argument("--body-target-stiffness", type=float, help="Body target spring stiffness.")
    parser.add_argument("--body-membrane-stiffness", type=float, help="Body surface regularization stiffness.")
    parser.add_argument(
        "--body-regularization", choices=("membrane", "laplacian", "none"), help="Body surface regularization model."
    )
    parser.add_argument("--body-query-radius-scale", type=float, help="Multiplier for the joint contact query radius.")
    parser.add_argument("--collision-backend", choices=("grid", "counting"), help="Broad-phase contact search.")
    backends = {"cpu": gs.cpu, "cuda": gs.cuda, "amdgpu": gs.amdgpu}
    parser.add_argument("--backend", choices=tuple(backends), default="cpu", help="Simulation device (default: cpu).")
    args = parser.parse_args()
    eden.init(backend=backends[args.backend])
    try:
        example = load_example(args.config, args.assets, component_ids=args.component_ids)
        if args.predictor_stretch is not None:
            example.plan["solver"]["predictor_stretch"] = args.predictor_stretch
        settings = {
            name.removeprefix("body_"): value
            for name, value in vars(args).items()
            if name.startswith("body_") and value is not None
        }
        if args.deformable_body is False:
            if settings:
                parser.error("Body parameters conflict with --no-deformable-body.")
            example.plan["deformable_body"] = False
        elif args.deformable_body or settings:
            config = example.plan.get("deformable_body")
            example.plan["deformable_body"] = (config if isinstance(config, dict) else {}) | settings
        warp_contacts = args.warp_contacts
        if warp_contacts is None:
            warp_contacts = example.plan["solver"].get("warp_contacts", False)
        rollout(
            example,
            args.weights,
            args.output,
            min(example.steps if args.steps is None else args.steps, 1) if eden.is_smoke() else args.steps,
            warp_contacts=warp_contacts,
            morton=args.morton,
            network_backend=args.network_backend or ("triton" if warp_contacts else "quadrants"),
            precision=args.precision,
            **({"collision_backend": args.collision_backend} if args.collision_backend else {}),
            **({"reuse_contacts": args.reuse} if args.reuse is not None else {}),
        )
    finally:
        gs.destroy()


if __name__ == "__main__":
    main()
