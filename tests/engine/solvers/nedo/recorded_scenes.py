"""Genesis scenes of the NeDO scenes recorded from newton-neural PR 8, and access to the weights and the recordings.

Each scene is built from the arguments the PR's example (or test) gives Newton's builder and ``SolverNeDO``, so that
the solver's model equals the recorded ``model.pt`` and one step starts from the recorded state:

- ``cloth_hang``: ``example_nedo_cloth_hang.py``, a 32 x 32 cloth held along its left edge, no contact;
- ``cloth_sphere``: ``example_nedo_cloth_sphere.py``, a 48 x 48 cloth above a fixed sphere on the ground, body contact
  and self-contact;
- ``tet_drop``: ``example_nedo_tet_drop.py``, two tilted 6 x 6 x 6 tet blocks above the ground;
- ``two_layer``: ``PR/tests/test_nedo.py:1398-1448``, two sheets of one cloth mesh 2 cm apart, the lower one pinned,
  self-contact, 20 iterations;
- ``cloth_moving_box``: spec 7.2(d), not a PR scene: a 41 x 41 cloth 1 cm above a box that an external solver moves, a
  fixed box and a fixed sphere, over the ground. Here every rigid body is fixed, and :func:`step_with_recorded_box`
  gives the moving box the recorded poses of the step.

The examples step at 1/60 s with 5 substeps of 1/300 s; ``two_layer`` steps at 1/300 s. The recorder's
``cloth_springs`` (cloth_hang with springs, not a PR scene) has no Genesis scene: ``NedoClothGrid`` takes no springs.
"""

import math
import os
from pathlib import Path

import genesis as gs
import numpy as np
import pytest
import quadrants as qd
import torch
from genesis.engine.state_change import untracked_launches

from eden.engine.solvers.nedo import NedoCloth, NedoColliderContact, NedoElastic, NedoOptions, create_nedo_scene
from eden.engine.solvers.nedo.checkpoint import fetch_nedo_weights
from eden.engine.solvers.nedo.collision.truncation import NedoTruncationState
from eden.engine.solvers.nedo.data import NedoParticles, NedoParticlesInfo
from eden.engine.solvers.nedo.forces import NedoForceBuffers, NedoForceElements, func_nedo_forces
from eden.engine.solvers.nedo.specs import NedoClothGrid, NedoClothSpec, NedoSoftGrid
from eden.engine.solvers.nedo.stepper import (
    NedoLearnedStepper,
    func_nedo_add_update,
    func_nedo_applied,
    func_nedo_finalize,
    func_nedo_pin,
)
from eden.utils.geom import transform_by_quat
from tests.engine.solvers.nedo.reference_contact import (
    detect_self_contact,
    p4_prepare_pass,
    reset_reference,
    truncate,
    truncate_incremental,
    truncate_p4_pass,
)
from tests.engine.solvers.nedo.reference_optimizer import evaluate_inputs, initialize, start_step, update_adaptive_scale

#: A newton-neural PR 8 checkout and the recordings of task S1.0 made from it. Neither ships with Eden: the tests that
#: compare against them skip unless ``NEDO_PR8_ROOT`` names the checkout and ``NEDO_RECORDINGS`` (or ``$NEDO_PROGRESS/recordings``) the
#: recordings.
PR8_ROOT = Path(os.environ.get("NEDO_PR8_ROOT", "<NEDO_PR8_ROOT unset>"))
PR_WEIGHTS = PR8_ROOT / "newton_neural/_src/nedo/weights/nedo_deformable.pt"
PR_PARITY = PR8_ROOT / "newton_neural/tests/reference/nedo_deformable_parity.pt"
RECORDINGS = Path(
    os.environ.get("NEDO_RECORDINGS", Path(os.environ.get("NEDO_PROGRESS", "<NEDO_PROGRESS unset>")) / "recordings")
)
RECORDED_SCENES = ("cloth_hang", "cloth_sphere", "tet_drop", "two_layer", "cloth_moving_box")
GRAVITY = (0.0, 0.0, -9.81)

#: The examples' frame and substeps.
FRAME_DT, SUBSTEPS = 1.0 / 60.0, 5
#: Sphere of cloth_sphere: centre and radius [m].
SPHERE, SPHERE_RADIUS = (0.0, 0.0, 0.22), 0.18
#: Edge length of the hanging cloth [m] and the height of its held edge.
HANG_SIZE, HANG_HEIGHT = 0.64, 1.2


def weights_path() -> Path:
    """The NeDO deformable weights (PR 8's file, from the Hub dataset Kashu7100/eden_policies)."""
    return Path(fetch_nedo_weights())


def load_recording(scene: str, run: str) -> dict[str, torch.Tensor]:
    """A recording of task S1.0 (``recordings/README.md``), or a skip naming the missing file."""
    path = RECORDINGS / scene / f"{run}.pt"
    if not path.is_file():
        pytest.skip(f"needs the PR 8 recording {path} (task S1.0)")
    return torch.load(path, map_location="cpu", weights_only=True)


def two_layer_mesh(n: int = 6, cell: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """The two sheets of ``test_cloth_self_contact`` (``PR/tests:1398-1448``) as one mesh: vertices and triangles."""
    vertices, indices = [], []
    for layer, height in enumerate((0.0, 0.02)):
        offset = len(vertices)
        shift = 0.007 * layer
        vertices += [(cell * i + shift, cell * j + shift, height) for j in range(n + 1) for i in range(n + 1)]
        for j in range(n):
            for i in range(n):
                a = offset + j * (n + 1) + i
                indices += [a, a + 1, a + n + 2, a, a + n + 2, a + n + 1]
    return np.array(vertices, dtype=np.float32), np.array(indices, dtype=np.int64).reshape(-1, 3)


def tet_block_placement(k: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Corner and orientation (wxyz) of block ``k`` of tet_drop, computed in float32 as Warp computes them."""
    f32 = np.float32
    axis = np.array([1.0, 0.4, 0.0], f32)
    axis = axis / np.sqrt(f32(axis @ axis))
    half_angle = f32(0.5 + 0.3 * k) * f32(0.5)
    quat = np.array([np.cos(half_angle, dtype=f32), *(axis * np.sin(half_angle, dtype=f32))], f32)
    half = np.full((1, 3), f32(0.5 * 6 * 0.025), f32)
    corner = np.array([(-0.2, 0.2)[k], 0.0, 0.3], f32) - transform_by_quat(half, quat)[0]
    return tuple(map(float, corner)), tuple(map(float, quat))


def scene_options(scene: str, **overrides) -> NedoOptions:
    """The solver options of a recorded scene, with ``overrides``."""
    options = {"checkpoint": str(weights_path())}
    if scene in ("cloth_sphere", "cloth_moving_box"):
        options.update(
            soft_contact_ke=1.0e3,
            soft_contact_mu=0.5,
            soft_contact_gap=0.01,
            collider_contact=NedoColliderContact(ke=1.0e3),
        )
        if scene == "cloth_sphere":
            options.update(enable_self_contact=True, self_contact_margin=0.005, self_contact_gap=0.005)
    elif scene == "tet_drop":
        options.update(
            soft_contact_ke=1.0e4,
            soft_contact_mu=0.6,
            soft_contact_gap=0.01,
            collider_contact=NedoColliderContact(ke=1.0e4),
        )
    elif scene == "two_layer":
        options.update(
            iterations=20,
            soft_contact_ke=1.0e3,
            soft_contact_mu=0.5,
            enable_self_contact=True,
            self_contact_margin=0.005,
            self_contact_gap=0.005,
        )
    options.update(overrides)
    return NedoOptions(**options)


def build_scene(scene: str, n_envs: int = 0, tmp_path: Path | None = None, hang_cells: int = 32, **overrides):
    """The built Genesis scene of a recorded scene, stepped by :class:`NedoLearnedStepper`. ``two_layer`` writes its
    mesh to ``tmp_path``. ``hang_cells`` sets the cells per side of cloth_hang over the same 0.64 m (the PR's timing
    scenes ``cloth_hang_N``, ``recordings/README.md``); the recorded scene has 32.
    """
    if scene == "two_layer":
        dt, substeps = 1.0 / 300.0, 1
    else:
        dt, substeps = FRAME_DT, SUBSTEPS
    gs_scene = create_nedo_scene(
        nedo_options=scene_options(scene, **overrides),
        sim_options=gs.options.SimOptions(dt=dt, substeps=substeps, gravity=GRAVITY),
        show_viewer=False,
    )
    if scene == "cloth_hang":
        n = hang_cells
        gs_scene.add_entity(
            NedoClothGrid(
                dim_x=n, dim_y=n, cell_x=HANG_SIZE / n, cell_y=HANG_SIZE / n, pos=(0.0, 0.0, HANG_HEIGHT), fix_left=True
            ),
            material=NedoCloth(),
        )
    elif scene == "cloth_sphere":
        gs_scene.add_entity(gs.morphs.Plane(), name="ground")
        gs_scene.add_entity(gs.morphs.Sphere(radius=SPHERE_RADIUS, pos=SPHERE, fixed=True), name="sphere")
        n, cell = 48, 0.0125
        gs_scene.add_entity(
            NedoClothGrid(dim_x=n, dim_y=n, cell_x=cell, cell_y=cell, pos=(-0.5 * n * cell, -0.5 * n * cell, 0.5)),
            material=NedoCloth(particle_radius=0.003),
        )
    elif scene == "tet_drop":
        gs_scene.add_entity(gs.morphs.Plane(), name="ground")
        nu = 0.3
        for k, young in enumerate((3.0e4, 6.0e5)):
            corner, quat = tet_block_placement(k)
            gs_scene.add_entity(
                NedoSoftGrid(
                    dim_x=6, dim_y=6, dim_z=6, cell_x=0.025, cell_y=0.025, cell_z=0.025, pos=corner, quat=quat
                ),
                material=NedoElastic(
                    density=600.0,
                    k_mu=young / (2 * (1 + nu)),
                    k_lambda=young * nu / ((1 + nu) * (1 - 2 * nu)),
                    particle_radius=0.004,
                ),
            )
    elif scene == "two_layer":
        vertices, faces = two_layer_mesh()
        path = tmp_path / "two_layer.obj"
        lines = [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in vertices] + [
            f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces
        ]
        path.write_text("\n".join(lines) + "\n")
        gs_scene.add_entity(
            spec=NedoClothSpec(
                morph=gs.morphs.Mesh(file=str(path), pos=(0.0, 0.0, 0.5)),
                material=NedoCloth(particle_radius=0.004),
                fixed_particles=tuple(range(len(vertices) // 2)),
            )
        )
    elif scene == "cloth_moving_box":
        gs_scene.add_entity(gs.morphs.Plane(), name="ground")
        gs_scene.add_entity(gs.morphs.Box(size=(0.12, 0.12, 0.08), pos=(0.0, 0.0, 0.10), fixed=True), name="moving_box")
        gs_scene.add_entity(gs.morphs.Box(size=(0.08, 0.10, 0.14), pos=(0.17, 0.0, 0.07), fixed=True), name="box")
        gs_scene.add_entity(gs.morphs.Sphere(radius=0.06, pos=(-0.17, 0.0, 0.08), fixed=True), name="sphere")
        n, cell = 40, 0.012
        gs_scene.add_entity(
            NedoClothGrid(dim_x=n, dim_y=n, cell_x=cell, cell_y=cell, pos=(-0.5 * n * cell, -0.5 * n * cell, 0.15)),
            material=NedoCloth(particle_radius=0.003),
        )
    else:
        raise ValueError(f"no recorded scene {scene!r}; the scenes are {RECORDED_SCENES}")
    gs_scene.nedo_solver.set_stepper(NedoLearnedStepper())
    gs_scene.build(n_envs=n_envs)
    return gs_scene


def nedo_step(scene) -> None:
    """One NeDO step of the scene's solver alone (one substep's worth), without the rigid solver's substep: the
    colliders of these scenes are fixed, and a scene step runs 5 NeDO steps.
    """
    solver = scene.nedo_solver
    solver.substep_pre_coupling()
    solver.substep_post_coupling()


def nedo_step_untracked(scene) -> None:
    """:func:`nedo_step` with Genesis' launch tracker suspended, as ``Simulator._step`` suspends it around a scene
    step's substeps. The stepper's bound launches (``NedoOptions.bound_launches``) take their bound path only there;
    under a recording tracker they go through quadrants' own call.
    """
    with untracked_launches(refresh=True):
        nedo_step(scene)


def write_moving_box_poses(scene, start: tuple[np.ndarray, np.ndarray], end: tuple[np.ndarray, np.ndarray]) -> None:
    """One NeDO step of cloth_moving_box with the moving box (collider 1) at the ``start`` and ``end`` poses of the step,
    each ``(position, quaternion wxyz)``; the other colliders stay where Genesis holds them.
    """
    solver = scene.nedo_solver
    solver.substep_pre_coupling()
    solver.step_colliders(0)
    colliders = solver.nedo_state.colliders
    for suffix, (position, quat) in (("_prev", start), ("", end)):
        for name, value in (("pos", position), ("quat", quat)):
            array = getattr(colliders, name + suffix)
            values = array.to_numpy()
            values[1, :] = value
            array.from_numpy(np.ascontiguousarray(values))
    solver.stepper.step(solver)


def step_with_recorded_box(scene, record: dict[str, torch.Tensor], step: int = 1) -> None:
    """One NeDO step of cloth_moving_box with the moving box at the recorded poses of the step's start and end
    (``pre/body_q_in`` and ``pre/body_q_out``, Warp's ``(p, q_xyzw)``).
    """
    poses = []
    for key in ("body_q_in", "body_q_out"):
        pose = record[f"step{step:03d}/pre/{key}"][0].numpy()
        poses.append((pose[:3], pose[[6, 3, 4, 5]]))
    write_moving_box_poses(scene, *poses)


def hanging_cloth_of_the_vbd_test(n_envs: int = 0, **overrides):
    """The cloth of ``test_hanging_cloth_follows_the_vbd_reference`` (``PR/tests:116-141``, ``829-842``): 12 x 12
    cells of 2 cm, held along its left edge at 1 m, stepped at 1/300 s by NeDO with 30 iterations.
    """
    gs_scene = create_nedo_scene(
        nedo_options=NedoOptions(checkpoint=str(weights_path()), iterations=30, **overrides),
        sim_options=gs.options.SimOptions(dt=1.0 / 300.0, substeps=1, gravity=GRAVITY),
        show_viewer=False,
    )
    gs_scene.add_entity(
        NedoClothGrid(dim_x=12, dim_y=12, cell_x=0.02, cell_y=0.02, pos=(0.0, 0.0, 1.0), fix_left=True),
        material=NedoCloth(),
    )
    gs_scene.nedo_solver.set_stepper(NedoLearnedStepper())
    gs_scene.build(n_envs=n_envs)
    return gs_scene


#: The dragged cloth: cells per side and their size [m], scene step and NeDO steps per scene step.
DRAG_CELLS, DRAG_CELL, DRAG_DT, DRAG_SUBSTEPS = 12, 0.02, 1.0 / 100.0, 3


def dragged_cloth(n_envs: int = 0, **overrides):
    """A 12 x 12 cloth of 2 cm cells held along its left edge at 1 m, stepped by NeDO at 1/300 s, three NeDO steps per
    scene step (so a pin moves a third of the way to its target in each). Returns the scene and the held corner
    particle at the cloth's origin, whose target :func:`circle_target` moves.
    """
    gs_scene = create_nedo_scene(
        nedo_options=NedoOptions(checkpoint=str(weights_path()), **overrides),
        sim_options=gs.options.SimOptions(dt=DRAG_DT, substeps=DRAG_SUBSTEPS, gravity=GRAVITY),
        show_viewer=False,
    )
    gs_scene.add_entity(
        NedoClothGrid(
            dim_x=DRAG_CELLS, dim_y=DRAG_CELLS, cell_x=DRAG_CELL, cell_y=DRAG_CELL, pos=(0.0, 0.0, 1.0), fix_left=True
        ),
        material=NedoCloth(),
    )
    gs_scene.nedo_solver.set_stepper(NedoLearnedStepper())
    gs_scene.build(n_envs=n_envs)
    model = gs_scene.nedo_solver.model
    corner = int(np.flatnonzero((model.particle_inv_mass == 0.0) & (np.abs(model.particle_q[:, :2]).sum(-1) == 0.0))[0])
    return gs_scene, corner


def circle_target(k: int, phases, radius: float = 0.05) -> torch.Tensor:
    """The corner's target after scene step ``k`` of a drag along a circle of ``radius`` [m] in the cloth's plane
    through its start, one ``phase`` [rad] per environment: (n_envs, 3) float32. Radius 0 holds the corner still.
    """
    phases = torch.as_tensor(phases, dtype=torch.float64)
    angle = 0.25 * k + phases
    x = radius * (torch.cos(angle) - torch.cos(phases))
    y = radius * (torch.sin(angle) - torch.sin(phases))
    return torch.stack([x, y, torch.full_like(x, 1.0)], dim=-1).float()


def run_drag(phases, n_steps: int, batched: bool = True, radius: float = 0.05, **overrides) -> dict:
    """Drag the corner of :func:`dragged_cloth` along :func:`circle_target` for ``n_steps`` scene steps, one env per
    phase (``batched=False``: one unbatched env); returns the corner, the start positions and, after each step, the
    targets, positions and velocities ([n_steps, n_envs, ...], float32 on the CPU).
    """
    n_envs = len(phases)
    scene, corner = dragged_cloth(n_envs=n_envs if batched else 0, **overrides)
    solver = scene.nedo_solver

    def read(tensor):
        tensor = tensor.cpu()
        return tensor if batched else tensor[None]

    start = read(solver.get_particles_pos())
    targets, pos, vel = [], [], []
    for k in range(1, n_steps + 1):
        target = circle_target(k, phases, radius)
        solver.set_pin_targets(target[:, None] if batched else target, particles_idx=[corner])
        scene.step()
        targets.append(target)
        pos.append(read(solver.get_particles_pos()))
        vel.append(read(solver.get_particles_vel()))
    pinned = torch.from_numpy(solver.model.particle_inv_mass == 0.0)
    scene.destroy()
    return {
        "corner": corner,
        "pinned": pinned,
        "start": start,
        "targets": torch.stack(targets),
        "pos": torch.stack(pos),
        "vel": torch.stack(vel),
    }


def assert_drag_follows_targets(result: dict, still: dict | None = None) -> None:
    """The corner is on its target after every scene step, moved at constant speed over it, and the other held
    particles stay put. With ``still`` (the same cloth with the corner held, ``run_drag(..., radius=0.0)``): the free
    particle next to the corner ends displaced from where ``still`` has it, along the corner's displacement (cosine
    above 0.5) and by more than a fifth of it, so the drag pulls the cloth along.
    """
    corner, pinned, start = result["corner"], result["pinned"].clone(), result["start"]
    pos, vel, targets = result["pos"], result["vel"], result["targets"]
    assert torch.isfinite(pos).all() and torch.isfinite(vel).all()
    torch.testing.assert_close(pos[:, :, corner], targets, rtol=0.0, atol=0.0)
    previous = torch.cat([start[None, :, corner], targets[:-1]])
    torch.testing.assert_close(vel[:, :, corner], (targets - previous) / DRAG_DT, rtol=0.0, atol=2e-4)
    pinned[corner] = False
    held = pos[:, :, pinned]
    torch.testing.assert_close(held, start[None, :, pinned].expand_as(held), rtol=0.0, atol=0.0)
    if still is not None:
        moved = targets[-1] - start[:, corner]
        offset = pos[-1, :, corner + 1] - still["pos"][-1, :, corner + 1]
        cosine = (offset * moved).sum(-1) / (torch.linalg.norm(offset, dim=-1) * torch.linalg.norm(moved, dim=-1))
        assert (cosine > 0.5).all(), cosine
        assert (torch.linalg.norm(offset, dim=-1) > 0.2 * torch.linalg.norm(moved, dim=-1)).all(), (offset, moved)


def max_distance(a, b) -> float:
    """Largest per-particle distance between two (..., P, 3) arrays."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b, axis=-1).max()) if a.size else math.nan


# ---------------------------------------------------------------------------------------------------------------------
# The step module by module: the reference of the stepper's folded kernels
# ---------------------------------------------------------------------------------------------------------------------


@qd.kernel(fastcache=True)
def _kernel_fast_forces(
    sizes: qd.template(),
    terms: qd.template(),
    dt: qd.f32,
    pos: qd.Tensor,
    pos_prev: qd.Tensor,
    inertia_target: qd.Tensor,
    particles_info: NedoParticlesInfo,
    elements: NedoForceElements,
    buffers: NedoForceBuffers,
):
    """Match the folded kernel’s fast math. The diagnostic force pass disables it."""
    func_nedo_forces(sizes, terms, dt, pos, pos_prev, inertia_target, particles_info, elements, buffers)


@qd.kernel
def _kernel_add_update(
    sizes: qd.template(), update: qd.Tensor, pos: qd.Tensor, pos_before: qd.Tensor, displacement: qd.Tensor
):
    func_nedo_add_update(sizes, update, pos, pos_before, displacement)


@qd.kernel
def _kernel_applied(sizes: qd.template(), pos: qd.Tensor, pos_before: qd.Tensor, applied: qd.Tensor):
    func_nedo_applied(sizes, pos, pos_before, applied)


@qd.kernel
def _kernel_pin(
    sizes: qd.template(),
    particles_info: NedoParticlesInfo,
    particles: NedoParticles,
    inertia: qd.Tensor,
    truncation: NedoTruncationState,
    steps_left: qd.i32,
):
    func_nedo_pin(sizes, particles_info, particles, inertia, truncation, steps_left)


@qd.kernel
def _kernel_finalize(
    sizes: qd.template(), dt: qd.Tensor, particles: NedoParticles, errno: qd.Tensor, non_finite_code: qd.i32
):
    func_nedo_finalize(sizes, dt, particles, errno, non_finite_code)


def step_module_by_module(solver) -> None:
    """One NeDO step of a built ``NedoLearnedStepper`` with each module's kernel launched on its own through the
    modules' public methods, and the network called eagerly, in the order of spec section 1: the reference that the
    stepper's graph=True kernels are checked against bit for bit. :func:`use_module_by_module_step` installs it.
    """
    stepper = solver.stepper
    dt, info, options = stepper._dt, solver.nedo_info, solver.options
    particles_info = info.particles
    particles = solver.nedo_state.particles
    pos, pos_prev = particles.pos, particles.pos_prev
    forces, optimizer, truncation, scratch = stepper.forces, stepper.optimizer, stepper.truncation, stepper.scratch
    displacement = truncation.state.displacement
    body_contacts, self_contact = stepper.body_contacts, stepper.self_contact

    if body_contacts is not None:
        body_contacts.detect(pos)
    if self_contact is not None:
        detect_self_contact(stepper, solver, pos)
    reset_reference(truncation, pos)
    initialize(
        optimizer,
        info.dt, particles_info, info.gravity, pos, particles.vel, particles.external_force, pos_prev,
        scratch.inertia, displacement,
    )  # fmt: skip
    _kernel_pin(stepper.sizes, particles_info, particles, scratch.inertia, truncation.state, solver.pin_steps_left)
    if self_contact is not None and stepper._init_passes > 1:
        truncate_p4_pass(truncation, pos, truncation.state.refresh_b)
        for pass_idx in range(1, stepper._init_passes):
            cur, nxt = (
                (truncation.state.refresh_b, truncation.state.refresh_a)
                if pass_idx % 2 == 1
                else (truncation.state.refresh_a, truncation.state.refresh_b)
            )
            detect_self_contact(stepper, solver, pos, active_envs=cur)
            p4_prepare_pass(truncation, pos, cur, nxt)
            truncate_p4_pass(truncation, pos, nxt, active_envs=cur)
    else:
        truncate(truncation, pos)
    if self_contact is not None:
        detect_self_contact(stepper, solver, pos)
        reset_reference(truncation, pos)
    for k in range(stepper._iterations):
        if body_contacts is not None:
            body_contacts.evaluate(pos, pos_prev, forces.buffers.body_contact, dt)
        if self_contact is not None:
            self_contact.force(
                pos, pos_prev, forces.buffers.self_contact, dt=dt, ke=options.soft_contact_ke,
                kd=options.soft_contact_kd, mu=options.soft_contact_mu, friction_epsilon=options.friction_epsilon,
            )  # fmt: skip
        _kernel_fast_forces(
            forces.sizes,
            forces.default_terms,
            dt,
            pos,
            pos_prev,
            scratch.inertia,
            particles_info,
            forces.elements,
            forces.buffers,
        )
        if k == 0:
            start_step(optimizer)
        evaluate_inputs(optimizer, particles_info, forces.force, pos)
        stepper._network.forward()
        update = optimizer.evaluate_update(particles_info)
        _kernel_add_update(stepper.sizes, update, pos, scratch.pos_before, displacement)
        incremental = self_contact is not None and (optimizer.sizes.inputs != 22 or stepper._init_passes > 1)
        if incremental:
            truncate_incremental(truncation, pos, scratch.pos_before, update)
        else:
            truncate(truncation, pos)
        _kernel_applied(stepper.sizes, pos, scratch.pos_before, scratch.applied)
        optimizer.commit(
            particles_info,
            scratch.applied,
            max_log_scale=math.log(truncation.max_displacement) if incremental else None,
        )
    update_adaptive_scale(optimizer, info.dt, particles_info, info.gravity, pos_prev, pos, particles.vel)
    _kernel_finalize(stepper.sizes, info.dt, particles, solver.nedo_state.errno, stepper._non_finite_code)


def use_module_by_module_step(scene) -> None:
    """Make every later NeDO step of ``scene`` run :func:`step_module_by_module`."""
    solver = scene.nedo_solver
    solver.stepper.step = lambda _solver: step_module_by_module(solver)


def step_arrays(scene) -> dict[str, np.ndarray]:
    """Every array a NeDO step writes that a later step or a reader sees, by name (copies device memory)."""
    solver = scene.nedo_solver
    stepper = solver.stepper
    forces = stepper.forces
    force_names = ["force"]
    if forces.has_body_contact:
        force_names.append("body_contact")
    if forces.has_self_contact:
        force_names.append("self_contact")
    groups = {
        "particles": (solver.nedo_state.particles, ("pos", "vel", "pos_prev")),
        "history": (stepper.optimizer.history, ("last_gradient", "last_update", "log_scale", "adaptive_scale")),
        "optimizer": (stepper.optimizer.scratch, ("features", "direction", "new_log_scale", "update", "frames")),
        "truncation": (stepper.truncation.state, ("ref_pos", "displacement", "ts_bits")),
        "forces": (forces.buffers, force_names),
        "stepper": (stepper.scratch, ("inertia", "pos_before", "applied")),
    }
    arrays = {"errno": solver.nedo_state.errno.to_numpy()}
    for group, (struct, names) in groups.items():
        for name in names:
            arrays[f"{group}.{name}"] = getattr(struct, name).to_numpy()
    if stepper.body_contacts is not None:
        for name in ("count", "force", "point"):
            arrays[f"body_contacts.{name}"] = getattr(stepper.body_contacts.records, name).to_numpy()
    return arrays


def assert_folded_step_matches_module_by_module(
    scene_name: str, n_steps: int, n_envs: int = 0, step_dt: dict[int, float] | None = None, **overrides
) -> None:
    """Step one scene with the stepper's folded kernels and another with :func:`step_module_by_module`, and require
    every array of :func:`step_arrays` to have the same bits after each step.

    ``step_dt`` maps a step index to the step duration from that step on. The folded scene gets it only in
    ``nedo_info.dt``, the 0-d array its kernels read; the reference also launches with the Python float
    ``stepper._dt``, so it gets that too.
    """
    folded = build_scene(scene_name, n_envs=n_envs, **overrides)
    reference = build_scene(scene_name, n_envs=n_envs, **overrides)
    use_module_by_module_step(reference)
    try:
        for step in range(n_steps):
            if step_dt and step in step_dt:
                dt = float(np.float32(step_dt[step]))
                for scene in (folded, reference):
                    scene.nedo_solver.nedo_info.dt.fill(dt)
                reference.nedo_solver.stepper._dt = dt
            nedo_step(folded)
            nedo_step(reference)
            got, want = step_arrays(folded), step_arrays(reference)
            differ = [name for name in want if not np.array_equal(got[name], want[name], equal_nan=True)]
            assert not differ, f"step {step + 1} of {scene_name}: the folded step differs in {differ}"
    finally:
        folded.destroy()
        reference.destroy()
