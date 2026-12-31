"""The hosting of the NeDO solver in a scene of stock Genesis, with the free-fall stepper that stands in for the NeDO step.

Each test builds a real scene on the CPU in single precision. The private Genesis attributes ``hosting`` writes
(``Simulator._solvers``, ``Simulator._solvers_by_spec_cls``) are read only where a test pins what the solver relies
on: its place ahead of the RigidSolver.
"""

import pickle

import genesis as gs
import numpy as np
import pytest
import torch

from eden.engine.solvers.nedo import (
    NedoCloth,
    NedoClothSpec,
    NedoColliderContact,
    NedoElastic,
    NedoOptions,
    NedoSolidSpec,
    NedoSolver,
    create_nedo_scene,
    find_nedo_solver,
    install_nedo_solver,
)
from eden.engine.solvers.nedo.materials import NedoRigid
from eden.engine.solvers.nedo.specs import NedoClothGrid, NedoRigidSpec, NedoSoftGrid
from tests.engine.solvers.nedo.free_fall import NedoFreeFallStepper

DT = 1.0 / 60.0
GRAVITY = (0.0, 0.0, -9.81)
GRID = {"dim_x": 4, "dim_y": 3, "cell_x": 0.1, "cell_y": 0.1, "pos": (-0.2, -0.15, 1.0)}
BOX_POS = (0.6, 0.0, 0.5)


pytestmark = pytest.mark.usefixtures("genesis_on_cpu")


def _scene(nedo_options=None, substeps=1, **scene_kwargs):
    """A NeDO scene stepped by the free-fall stand-in, so that the hosting is checked without the network."""
    scene = create_nedo_scene(
        nedo_options=nedo_options,
        sim_options=gs.options.SimOptions(dt=DT, substeps=substeps, gravity=GRAVITY),
        show_viewer=False,
        **scene_kwargs,
    )
    scene.nedo_solver.set_stepper(NedoFreeFallStepper())
    return scene


def _cloth_and_box(nedo_options=None, substeps=1, n_envs=0, camera=False, **grid):
    scene = _scene(nedo_options, substeps)
    cloth = scene.add_entity(
        NedoClothGrid(**{**GRID, "fix_left": True, **grid}),
        material=NedoCloth(),
        surface=gs.surfaces.Default(color=(1.0, 0.0, 0.0)),
    )
    box = scene.add_entity(gs.morphs.Box(size=(0.2, 0.2, 0.2), pos=BOX_POS), name="box")
    cam = scene.add_camera(res=(96, 72), pos=(0.6, -0.6, 2.2), lookat=(0.0, 0.0, 0.8), GUI=False) if camera else None
    scene.build(n_envs=n_envs)
    return scene, cloth, box, cam


def _geoms_pose(scene):
    rigid = scene.sim.rigid_solver
    return rigid.get_geoms_pos().clone(), rigid.get_geoms_quat().clone()


# ---------------------------------------------------------------------------------------------------------------------
# Installing and dispatching
# ---------------------------------------------------------------------------------------------------------------------


def test_the_nedo_solver_sits_ahead_of_the_rigid_solver_and_takes_the_nedo_materials():
    """The solver's pre-coupling hook must run before the rigid substep and its post-coupling hook after it, which the
    simulator does in the order of its solvers: the solver is inserted right before the RigidSolver.
    """
    scene = _scene()
    solver = scene.nedo_solver
    assert isinstance(solver, NedoSolver) and find_nedo_solver(scene) is solver
    cloth = scene.add_entity(NedoClothGrid(**GRID), material=NedoCloth())
    solid = scene.add_entity(
        spec=NedoSolidSpec(morph=NedoSoftGrid(dim_x=1, dim_y=1, dim_z=1, cell_x=0.1, cell_y=0.1, cell_z=0.1))
    )
    box = scene.add_entity(gs.morphs.Box(size=(0.2, 0.2, 0.2), pos=BOX_POS))
    scene.build()

    solvers = scene.sim.solvers
    assert solvers.index(solver) + 1 == solvers.index(scene.sim.rigid_solver)
    active = scene.sim.active_solvers
    assert active.index(solver) < active.index(scene.sim.rigid_solver)
    assert not scene.sim._rigid_only
    assert list(solver.entities) == [cloth, solid] and list(scene.sim.rigid_solver.entities) == [box]
    # The solver took the scene's gravity, which SceneOptions hands only to the solvers it declares
    np.testing.assert_allclose(solver.options.gravity, GRAVITY)
    # Particles are numbered entity after entity
    assert (cloth.particle_start, cloth.particle_end) == (0, 20)
    assert (solid.particle_start, solid.particle_end) == (20, 28)
    assert solver.n_particles == 28 and solver.n_colliders == 1


def test_a_genesis_spec_of_a_nedo_material_a_morph_a_spec_cannot_simulate_and_a_missing_particle_are_refused():
    scene = _scene()
    # Genesis' own specs refuse a NeDO material as they are constructed
    with pytest.raises(gs.GenesisException, match="No entity spec class admits material NedoCloth"):
        gs.entities.FEM(morph=gs.morphs.Box(size=(0.1, 0.1, 0.1)), material=NedoCloth())
    with pytest.raises(gs.GenesisException, match="NedoClothSpec takes a morph among"):
        NedoClothSpec(morph=gs.morphs.Box(size=(0.1, 0.1, 0.1)))
    with pytest.raises(gs.GenesisException, match="NedoSolidSpec takes a morph among"):
        NedoSolidSpec(morph=NedoClothGrid(**GRID), material=NedoElastic())
    with pytest.raises(gs.GenesisException, match=r"has 20 particles \(0 to 19\); `fixed_particles` names \[20\]"):
        scene.add_entity(spec=NedoClothSpec(morph=NedoClothGrid(**GRID), fixed_particles=(3, 20)))


def test_fixed_particles_of_the_spec_join_the_fixed_sides_of_the_grid():
    scene = _scene()
    cloth = scene.add_entity(spec=NedoClothSpec(morph=NedoClothGrid(**GRID, fix_left=True), fixed_particles=(4,)))
    scene.build()
    # The left side, x = 0, is every fifth particle of a 4-cell-wide grid; particle 4 is the bottom-right corner
    np.testing.assert_array_equal(cloth.fixed_particles, [0, 4, 5, 10, 15])
    pos = cloth.get_particles_pos()
    scene.step()
    moved = cloth.get_particles_pos() - pos
    assert torch.all(moved[cloth.fixed_particles] == 0.0)
    free = np.setdiff1d(np.arange(cloth.n_particles), cloth.fixed_particles)
    assert torch.all(moved[free, 2] < 0.0)


def test_a_surface_mesh_makes_a_cloth_and_a_closed_one_a_tetrahedralized_solid_weighing_their_density():
    scene = _scene()
    cloth = scene.add_entity(
        gs.morphs.Mesh(file="meshes/cloth.obj", scale=0.5, pos=(0.0, 0.0, 1.0)), material=NedoCloth()
    )
    solid = scene.add_entity(
        gs.morphs.Mesh(file="meshes/sphere.obj", scale=0.1, pos=(0.5, 0.0, 0.5)), material=NedoElastic(density=600.0)
    )
    scene.build()
    model = scene.nedo_solver.model
    cloth_mass = model.particle_mass[cloth.particle_start : cloth.particle_end].sum()
    solid_mass = model.particle_mass[solid.particle_start : solid.particle_end].sum()
    # Each triangle gives a third of its mass to each vertex; sphere.obj has a radius of 1 m, scaled to 0.1 m
    x0, x1, x2 = (cloth.init_pos[cloth.surface_faces[:, k]].astype(np.float64) for k in range(3))
    area = 0.5 * np.linalg.norm(np.cross(x1 - x0, x2 - x0), axis=1).sum()
    np.testing.assert_allclose(cloth_mass, NedoCloth().density * area, rtol=1e-5)
    np.testing.assert_allclose(solid_mass, 600.0 * 4.0 / 3.0 * np.pi * 0.1**3, rtol=0.02)
    assert len(model.tet_indices) > 0 and len(solid.surface_faces) > 0
    np.testing.assert_allclose(cloth.init_pos.mean(axis=0)[2], 1.0, atol=1e-6)


@pytest.mark.parametrize(
    ("scene_kwargs", "match"),
    [
        ({"coupler_options": gs.options.SAPCouplerOptions()}, "runs under the legacy coupler only"),
        ({"rigid_options": gs.options.RigidOptions(enable_mujoco_compatibility=True)}, "enable_mujoco_compatibility"),
    ],
)
def test_installing_refuses_a_scene_whose_rigid_substep_it_cannot_bracket(scene_kwargs, match):
    scene = gs.Scene(show_viewer=False, **scene_kwargs)
    with pytest.raises(gs.GenesisException, match=match):
        install_nedo_solver(scene)


def test_installing_twice_or_after_the_build_is_refused():
    scene = _scene()
    with pytest.raises(gs.GenesisException, match="already has a NeDO solver"):
        install_nedo_solver(scene)
    scene.add_entity(NedoClothGrid(**GRID), material=NedoCloth())
    scene.build()
    other = gs.Scene(show_viewer=False)
    other.build()
    with pytest.raises(gs.GenesisException, match="before the scene is built"):
        install_nedo_solver(other)


def test_the_default_stepper_is_the_nedo_step_with_the_default_weights():
    scene = create_nedo_scene(sim_options=gs.options.SimOptions(dt=DT), show_viewer=False)
    scene.add_entity(NedoClothGrid(**GRID), material=NedoCloth())
    assert scene.nedo_solver.stepper is None
    scene.build()
    assert type(scene.nedo_solver.stepper).__name__ == "NedoLearnedStepper"


def test_the_build_refuses_a_collider_name_no_rigid_entity_has_and_names_the_rigid_entities():
    scene = _scene(NedoOptions(colliders=("box", "table")))
    scene.add_entity(NedoClothGrid(**GRID), material=NedoCloth())
    scene.add_entity(gs.morphs.Box(size=(0.2, 0.2, 0.2), pos=BOX_POS), name="box")
    with pytest.raises(
        gs.GenesisException, match=r"names the rigid entities \['table'\].*The rigid entities are \['box'\]"
    ):
        scene.build()


def test_the_build_refuses_a_force_field():
    scene = _scene()
    scene.add_entity(NedoClothGrid(**GRID), material=NedoCloth())
    scene.add_force_field(gs.engine.force_fields.Wind(direction=(1.0, 0.0, 0.0), strength=1.0))
    with pytest.raises(gs.GenesisException, match="applies no force field"):
        scene.build()


def test_colliders_and_their_contact_parameters_follow_the_options():
    contact = NedoColliderContact(ke=1.0e4, mu=0.3)
    scene = _scene(NedoOptions(colliders=("box",), colliders_contact={"box": contact}))
    scene.add_entity(NedoClothGrid(**GRID), material=NedoCloth())
    box = scene.add_entity(gs.morphs.Box(size=(0.2, 0.2, 0.2), pos=BOX_POS), name="box")
    scene.add_entity(gs.morphs.Plane(), name="ground")
    scene.build()
    solver = scene.nedo_solver
    assert solver.collider_entities == [box]
    np.testing.assert_array_equal(solver.colliders_geom_idx, [geom.idx for geom in box.geoms])
    info = solver.nedo_info.colliders
    np.testing.assert_array_equal(info.link_idx.to_numpy(), [box.base_link.idx])
    np.testing.assert_array_equal(info.ke.to_numpy(), np.float32([1.0e4]))
    np.testing.assert_array_equal(info.mu.to_numpy(), np.float32([0.3]))
    np.testing.assert_array_equal(info.margin.to_numpy(), np.float32([NedoColliderContact().margin]))


@pytest.mark.parametrize(
    ("action", "match"),
    [
        (lambda scene, path: scene.export(path), "Cannot export"),
        (lambda scene, path: scene.save_checkpoint(path), "Cannot save a checkpoint"),
        (lambda scene, path: pickle.dumps(scene), "Cannot pickle it"),
    ],
)
def test_a_scene_hosting_the_solver_refuses_what_rebuilds_it_from_a_file(action, match, tmp_path):
    scene, *_ = _cloth_and_box()
    with pytest.raises(gs.GenesisException, match=match):
        action(scene, tmp_path / "scene")


# ---------------------------------------------------------------------------------------------------------------------
# Stepping, colliders, state
# ---------------------------------------------------------------------------------------------------------------------


def test_a_step_moves_the_free_particles_by_one_semi_implicit_euler_step_and_keeps_the_fixed_ones():
    scene, cloth, _, _ = _cloth_and_box()
    pos = cloth.get_particles_pos()
    scene.step()
    new_pos = cloth.get_particles_pos()
    fixed = cloth.fixed_particles
    free = np.setdiff1d(np.arange(cloth.n_particles), fixed)
    torch.testing.assert_close(new_pos[fixed], pos[fixed], rtol=0.0, atol=0.0)
    dt, g = np.float32(DT), np.float32(GRAVITY[2])
    expected = pos[free, 2] + dt * (dt * g)
    torch.testing.assert_close(new_pos[free, 2], expected, rtol=0.0, atol=1e-7)
    torch.testing.assert_close(
        cloth.get_particles_vel()[free, 2], torch.full((len(free),), dt * g), rtol=0.0, atol=1e-6
    )
    assert cloth.get_particles_pos().dtype == torch.float32


@pytest.mark.parametrize("subcycles", [1, 3])
def test_the_colliders_hold_the_geom_poses_before_and_after_the_rigid_substep(subcycles):
    """Start and end poses equal Genesis' geom poses before and after each substep, a pose set between two steps
    included; with several NeDO steps per substep, the last step ends at the end pose.
    """
    scene, _, box, _ = _cloth_and_box(NedoOptions(subcycles=subcycles), substeps=2, n_envs=2)
    solver = scene.nedo_solver
    for i_step in range(3):
        if i_step == 1:
            # A pose set between two steps, which leaves the geom poses stale until they are refreshed
            box.set_pos(torch.tensor([[0.7, 0.1, 0.6], [0.5, -0.1, 0.4]]))
        before = _geoms_pose(scene)
        scene.step()
        after = _geoms_pose(scene)
        # The last substep starts where the second to last ended, so compare that one to a single-substep scene below;
        # here, the end of the step is the end of its last substep
        end = solver.get_colliders_pose("end")
        torch.testing.assert_close(end[0], after[0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(end[1], after[1], rtol=0.0, atol=0.0)
        step = solver.get_colliders_pose("step")
        torch.testing.assert_close(step[0], after[0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(step[1], after[1], rtol=0.0, atol=0.0)
        assert not torch.equal(before[0], after[0])

    # One substep per step: the start pose of the step is the geom pose before it
    scene, _, box, _ = _cloth_and_box(NedoOptions(subcycles=subcycles), n_envs=2)
    solver = scene.nedo_solver
    for i_step in range(3):
        if i_step == 1:
            box.set_pos(torch.tensor([[0.7, 0.1, 0.6], [0.5, -0.1, 0.4]]))
        before = _geoms_pose(scene)
        scene.step()
        start = solver.get_colliders_pose("start")
        torch.testing.assert_close(start[0], before[0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(start[1], before[1], rtol=0.0, atol=0.0)
        if subcycles == 1:
            prev = solver.get_colliders_pose("prev")
            torch.testing.assert_close(prev[0], before[0], rtol=0.0, atol=0.0)

    # A pose set right before a step, with no read in between to refresh the geom poses: the substep refreshes them
    new_pos = torch.tensor([[0.3, 0.2, 0.7], [0.9, -0.2, 0.3]])
    box.set_pos(new_pos)
    scene.step()
    torch.testing.assert_close(solver.get_colliders_pose("start")[0][:, 0], new_pos, rtol=0.0, atol=0.0)


def test_the_colliders_of_a_middle_nedo_step_lie_between_the_substep_poses():
    scene, _, _, _ = _cloth_and_box(NedoOptions(subcycles=2))
    scene.step()
    solver = scene.nedo_solver
    # The pose read after the last of the two NeDO steps is the midpoint at its start
    start, end, prev = (solver.get_colliders_pose(which)[0] for which in ("start", "end", "prev"))
    torch.testing.assert_close(prev, 0.5 * (start + end), rtol=0.0, atol=1e-7)


def test_resetting_one_environment_restores_its_particles_and_leaves_the_others_stepping():
    scene, cloth, _, _ = _cloth_and_box(n_envs=3)
    init = scene.get_state()
    for _ in range(3):
        scene.step()
    stepped = cloth.get_particles_pos()
    scene.reset(init, envs_idx=[1])
    pos = cloth.get_particles_pos()
    torch.testing.assert_close(pos[1], torch.from_numpy(cloth.init_pos), rtol=0.0, atol=0.0)
    torch.testing.assert_close(pos[[0, 2]], stepped[[0, 2]], rtol=0.0, atol=0.0)
    assert torch.all(cloth.get_particles_vel(envs_idx=[1]) == 0.0)


def test_a_saved_state_replays_the_same_steps_bit_for_bit():
    scene, cloth, _, _ = _cloth_and_box(n_envs=2)
    cloth.set_particles_vel(torch.tensor([0.1, 0.0, 0.5]).expand(cloth.n_particles, 3))
    scene.step()
    state = scene.get_state()
    for _ in range(4):
        scene.step()
    first = cloth.get_particles_pos(), cloth.get_particles_vel()
    scene.reset(state)
    for _ in range(4):
        scene.step()
    torch.testing.assert_close(cloth.get_particles_pos(), first[0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(cloth.get_particles_vel(), first[1], rtol=0.0, atol=0.0)


def test_each_environment_of_a_batch_steps_as_a_scene_of_its_own():
    """Env b of a 4-env scene equals a 1-env scene set to env b's state: per-env velocities, forces and box poses."""
    n_envs, n_steps = 4, 5
    rng = np.random.default_rng(0)
    vel = torch.from_numpy(rng.uniform(-1.0, 1.0, (n_envs, 20, 3)).astype(np.float32))
    force = torch.from_numpy(rng.uniform(-1e-3, 1e-3, (n_envs, 20, 3)).astype(np.float32))
    box_pos = torch.from_numpy(rng.uniform(0.4, 0.8, (n_envs, 3)).astype(np.float32))

    def run(envs):
        scene, cloth, box, _ = _cloth_and_box(n_envs=len(envs))
        cloth.set_particles_vel(vel[envs])
        cloth.set_particles_external_force(force[envs])
        box.set_pos(box_pos[envs])
        for _ in range(n_steps):
            scene.step()
        return cloth.get_particles_pos(), scene.nedo_solver.get_colliders_pose("end")[0]

    batch_pos, batch_colliders = run(list(range(n_envs)))
    for env in range(n_envs):
        pos, colliders = run([env])
        torch.testing.assert_close(batch_pos[env], pos[0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(batch_colliders[env], colliders[0], rtol=0.0, atol=0.0)


def test_a_non_finite_particle_raises_at_the_next_step_and_a_reset_of_its_environment_clears_it():
    scene, cloth, _, _ = _cloth_and_box(n_envs=2)
    init = scene.get_state()
    pos = cloth.get_particles_pos(envs_idx=[1])
    pos[0, 3, 0] = float("nan")
    cloth.set_particles_pos(pos, envs_idx=[1])
    # The step flags the environment, and Genesis raises the flags at the start of the next step
    scene.step()
    assert scene.get_error_envs_mask().tolist() == [False, True]
    with pytest.raises(gs.GenesisException, match=r"became non-finite.*Failing environments: \[1\]"):
        scene.step()
    scene.reset(init, envs_idx=[1])
    assert not scene.get_error_envs_mask().any()
    scene.step()
    scene.step()


@pytest.fixture
def genesis_in_double_precision():
    gs.destroy()
    gs.init(backend=gs.cpu, precision="64", seed=0, logging_level="warning", theme="raw")
    yield
    gs.destroy()
    gs.init(backend=gs.cpu, precision="32", seed=0, logging_level="warning", theme="raw")


@pytest.mark.usefixtures("genesis_in_double_precision")
def test_the_solver_arrays_stay_float32_in_a_double_precision_scene():
    scene, cloth, _, _ = _cloth_and_box(NedoOptions(subcycles=2), n_envs=2)
    scene.step()
    assert cloth.get_particles_pos().dtype == torch.float32
    end = scene.nedo_solver.get_colliders_pose("end")
    assert end[0].dtype == torch.float32
    after = _geoms_pose(scene)
    torch.testing.assert_close(end[0], after[0].to(torch.float32), rtol=0.0, atol=0.0)
    torch.testing.assert_close(end[1], after[1].to(torch.float32), rtol=0.0, atol=0.0)


def test_destroying_the_scene_frees_the_solver_arrays():
    """``Simulator.destroy`` frees the arrays the solver's ``data`` lists: state, info and scratch."""
    if not gs.use_ndarray:
        pytest.skip("only ndarrays are freed with their scene; fields go with `qd.reset`")
    scene, *_ = _cloth_and_box(n_envs=2)
    scene.step()
    solver = scene.nedo_solver
    arrays = [
        solver.nedo_state.particles.pos,
        solver.nedo_state.colliders.pos_end,
        solver.nedo_info.particles.mass,
        solver.render_verts,
    ]
    assert all(array._unwrap().arr is not None for array in arrays)
    scene.destroy()
    assert all(array._unwrap().arr is None for array in arrays)


# ---------------------------------------------------------------------------------------------------------------------
# Pins
# ---------------------------------------------------------------------------------------------------------------------


def _circle(k: int, n_envs: int = 0) -> torch.Tensor:
    """Point k of a circle of radius 5 cm about the grid's first corner, in the corner's height; one per env, each env
    a quarter turn ahead of the one before.
    """
    corner = np.array(GRID["pos"], dtype=np.float64)
    phase = 0.3 * k + 0.5 * np.pi * np.arange(max(n_envs, 1))
    points = corner + 0.05 * np.stack([np.cos(phase) - 1.0, np.sin(phase), np.zeros_like(phase)], axis=-1)
    points = torch.from_numpy(points.astype(np.float32))
    return points[0] if n_envs == 0 else points


@pytest.mark.parametrize(("substeps", "subcycles"), [(1, 1), (2, 3)])
def test_a_pinned_corner_dragged_along_a_circle_is_on_its_target_at_the_end_of_each_step(substeps, subcycles):
    """The target is reached as each scene step ends, however many NeDO steps it holds, and the velocity is the
    target's displacement over the scene step: the pin moved at constant speed in a straight line. The other pins
    stay put, and a target read back is the one written.
    """
    scene, cloth, _, _ = _cloth_and_box(NedoOptions(subcycles=subcycles), substeps=substeps)
    corner, others = cloth.fixed_particles[0], cloth.fixed_particles[1:]
    others_pos = cloth.get_particles_pos()[others]
    previous = cloth.get_particles_pos()[corner]
    for k in range(1, 9):
        target = _circle(k)
        cloth.set_pin_targets(target[None], particle_idx=[corner])
        torch.testing.assert_close(cloth.get_pin_targets(particle_idx=[corner])[0], target, rtol=0.0, atol=0.0)
        scene.step()
        pos = cloth.get_particles_pos()
        torch.testing.assert_close(pos[corner], target, rtol=0.0, atol=0.0)
        torch.testing.assert_close(cloth.get_particles_vel()[corner], (target - previous) / DT, rtol=0.0, atol=2e-4)
        torch.testing.assert_close(pos[others], others_pos, rtol=0.0, atol=0.0)
        previous = target
    # A target left alone holds the pin there, at rest
    scene.step()
    torch.testing.assert_close(cloth.get_particles_pos()[corner], previous, rtol=0.0, atol=0.0)
    torch.testing.assert_close(cloth.get_particles_vel()[corner], torch.zeros(3), rtol=0.0, atol=0.0)


def test_each_environment_follows_its_own_targets_as_a_scene_of_its_own():
    """Env b of a 3-env scene, each env dragging its corner along its own circle, equals a 1-env scene given env b's
    targets: every particle, bit for bit.
    """
    n_envs, n_steps = 3, 5

    def run(envs):
        scene, cloth, _, _ = _cloth_and_box(NedoOptions(subcycles=2), n_envs=len(envs))
        corner = int(cloth.fixed_particles[0])
        for k in range(1, n_steps + 1):
            cloth.set_pin_targets(_circle(k, n_envs)[envs][:, None], particle_idx=[corner])
            scene.step()
        return cloth.get_particles_pos(), cloth.get_particles_vel()

    batch = run(list(range(n_envs)))
    for env in range(n_envs):
        alone = run([env])
        for batch_tensor, alone_tensor in zip(batch, alone):
            torch.testing.assert_close(batch_tensor[env], alone_tensor[0], rtol=0.0, atol=0.0)
    assert not torch.equal(batch[0][0], batch[0][1])


def test_a_saved_state_holds_the_pin_targets():
    """``scene.get_state()`` saves the targets: after a reset to it the targets are back, and the steps replay bit for
    bit, though other targets were set in between.
    """
    scene, cloth, _, _ = _cloth_and_box(n_envs=2)
    corner = int(cloth.fixed_particles[0])
    cloth.set_pin_targets(_circle(1, 2)[:, None], particle_idx=[corner])
    scene.step()
    cloth.set_pin_targets(_circle(2, 2)[:, None], particle_idx=[corner])
    state = scene.get_state()
    saved_targets = cloth.get_pin_targets()
    for _ in range(3):
        scene.step()
    first = cloth.get_particles_pos()
    cloth.set_pin_targets(_circle(7, 2)[:, None], particle_idx=[corner])
    scene.step()
    scene.reset(state)
    torch.testing.assert_close(cloth.get_pin_targets(), saved_targets, rtol=0.0, atol=0.0)
    for _ in range(3):
        scene.step()
    torch.testing.assert_close(cloth.get_particles_pos(), first, rtol=0.0, atol=0.0)
    torch.testing.assert_close(cloth.get_particles_pos()[:, corner], _circle(2, 2), rtol=0.0, atol=0.0)


def test_a_pin_put_somewhere_stays_there():
    """Setting a pinned particle's position moves its target with it, so it does not spring back."""
    scene, cloth, _, _ = _cloth_and_box()
    corner = int(cloth.fixed_particles[0])
    pos = cloth.get_particles_pos()
    pos[corner] += torch.tensor([0.0, 0.0, 0.2])
    cloth.set_particles_pos(pos)
    scene.step()
    scene.step()
    torch.testing.assert_close(cloth.get_particles_pos()[corner], pos[corner], rtol=0.0, atol=0.0)


def test_particles_pinned_after_the_build_stay_and_freed_ones_fall():
    """Pinning holds a falling particle where it is in every environment; freeing it lets it fall again from rest
    (its last step did not move it). A particle of mass 0, a fixed side of the grid, cannot be freed.
    """
    scene, cloth, _, _ = _cloth_and_box(n_envs=2)
    free = np.setdiff1d(np.arange(cloth.n_particles), cloth.fixed_particles)
    particle = int(free[-1])
    scene.step()
    cloth.set_particles_pinned(True, particle_idx=[particle])
    assert particle in cloth.fixed_particles
    held = cloth.get_particles_pos()[:, particle]
    torch.testing.assert_close(cloth.get_pin_targets(particle_idx=[particle])[:, 0], held, rtol=0.0, atol=0.0)
    scene.step()
    scene.step()
    torch.testing.assert_close(cloth.get_particles_pos()[:, particle], held, rtol=0.0, atol=0.0)
    cloth.set_particles_pinned(False, particle_idx=[particle])
    assert particle not in cloth.fixed_particles
    scene.step()
    dt, g = np.float32(DT), np.float32(GRAVITY[2])
    torch.testing.assert_close(
        cloth.get_particles_pos()[:, particle, 2], held[:, 2] + dt * (dt * g), rtol=0.0, atol=1e-7
    )
    with pytest.raises(gs.GenesisException, match=r"Cannot free NeDO particles \[.*mass is 0.*fix_left"):
        cloth.set_particles_pinned(False, particle_idx=cloth.fixed_particles[:1])


class _FlagsCountingStepper(NedoFreeFallStepper):
    """The free-fall stepper, counting the flag changes the solver tells it of."""

    def __init__(self):
        self.flags_changes = 0

    def flags_changed(self, solver):
        self.flags_changes += 1


def test_pinning_tells_the_stepper_the_flags_changed():
    """The learned stepper clears its optimizer history on a flag change, as the PR's ``notify_model_changed``."""
    scene = _scene()
    stepper = _FlagsCountingStepper()
    scene.nedo_solver.set_stepper(stepper)
    cloth = scene.add_entity(NedoClothGrid(**GRID), material=NedoCloth())
    scene.build()
    cloth.set_particles_pinned(True, particle_idx=[3])
    cloth.set_particles_pinned(False, particle_idx=[3])
    assert stepper.flags_changes == 2


def test_a_particle_index_outside_the_entity_is_refused_naming_its_range():
    _, cloth, _, _ = _cloth_and_box()
    with pytest.raises(gs.GenesisException, match=r"`particle_idx` \[20\] is out of the 20 particles of NeDO entity"):
        cloth.set_pin_targets(torch.zeros(1, 3), particle_idx=[cloth.n_particles])


# ---------------------------------------------------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------------------------------------------------


def _red_pixels(cam):
    rgb = np.asarray(cam.render()[0])
    return (rgb[..., 0] > 150) & (rgb[..., 1] < 80) & (rgb[..., 2] < 80)


def test_the_rasterizer_draws_the_cloth_where_its_particles_are():
    scene, cloth, _, cam = _cloth_and_box(camera=True)
    red = _red_pixels(cam)
    assert red.sum() > 100
    # Moving every particle moves the drawn cloth with it, once the visualizer syncs, as for any body set outside a step
    cloth.set_particles_pos(cloth.get_particles_pos() + torch.tensor([0.0, 0.3, 0.0]))
    scene.visualizer.update()
    moved = _red_pixels(cam)
    assert moved.sum() > 100 and not np.array_equal(red, moved)
    # A step redraws it as well
    scene.step()
    fallen = _red_pixels(cam)
    assert fallen.sum() > 100 and not np.array_equal(moved, fallen)


# ---------------------------------------------------------------------------------------------------------------------
# NeDO bodies
# ---------------------------------------------------------------------------------------------------------------------

#: Two boxes and a ball the NeDO solver owns, above a fixed ground, and a cloth over them.
BODY_BOXES = ((0.0, 0.0, 0.3), (0.3, 0.0, 0.5))


def _bodies(n_envs=0, camera=False, cloth=False, body_color=(0.2, 0.2, 0.9)):
    scene = _scene()
    scene.add_entity(gs.morphs.Plane(), name="ground")
    surface = gs.surfaces.Default(color=body_color)
    boxes = [
        scene.add_entity(
            gs.morphs.Box(size=(0.2, 0.2, 0.1), pos=pos, euler=(0.0, 0.0, 20.0 * i)),
            material=NedoRigid(),
            surface=surface,
            name=f"body{i}",
        )
        for i, pos in enumerate(BODY_BOXES)
    ]
    sheet = None
    if cloth:
        sheet = scene.add_entity(
            NedoClothGrid(**GRID), material=NedoCloth(), surface=gs.surfaces.Default(color=(1.0, 0.0, 0.0))
        )
    cam = None
    if camera:
        cam = scene.add_camera(res=(96, 72), pos=(1.2, -1.2, 1.0), lookat=(0.15, 0.0, 0.3), GUI=False)
    scene.build(n_envs=n_envs)
    return scene, boxes, sheet, cam


def test_a_scene_of_particles_alone_builds_no_body_array_and_launches_no_body_kernel():
    scene, _, _, _ = _cloth_and_box()
    solver = scene.nedo_solver
    assert solver.n_bodies == 0
    assert solver.nedo_bodies is None and solver.nedo_rigid_info is None and solver.rigid_sizes is None
    assert not any("rigid" in item.name or "bodies" in item.name for item in solver.data)


def test_nedo_bodies_alone_make_the_solver_active_and_fall_under_the_free_fall_stand_in():
    scene, boxes, _, _ = _bodies()
    solver = scene.nedo_solver
    assert solver.is_active and solver.n_particles == 0 and solver.n_bodies == 2
    assert [box.body_start for box in boxes] == [0, 1]
    pos = boxes[1].get_links_pos()
    scene.step()
    vel = boxes[1].get_links_vel()
    torch.testing.assert_close(vel, torch.tensor([[0.0, 0.0, GRAVITY[2] * DT]]), rtol=1e-6, atol=0.0)
    torch.testing.assert_close(boxes[1].get_links_pos(), pos + vel * DT, rtol=0.0, atol=1e-7)


def test_a_kinematic_body_stays_where_its_pose_is_set():
    scene = _scene()
    spec = NedoRigidSpec(morph=gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.5)), kinematic=True)
    body = scene.add_entity(spec=spec)
    scene.build()
    body.set_links_pose(pos=[[0.2, 0.0, 0.4]], quat=[[0.0, 0.0, 0.0, 1.0]])
    scene.step()
    torch.testing.assert_close(body.get_links_pos(), torch.tensor([[0.2, 0.0, 0.4]]), rtol=0.0, atol=0.0)
    torch.testing.assert_close(body.get_links_quat(), torch.tensor([[0.0, 0.0, 0.0, 1.0]]), rtol=0.0, atol=0.0)


def test_the_joint_drive_targets_follow_the_entity_and_start_at_zero(tmp_path):
    file = tmp_path / "slider.xml"
    file.write_text(
        '<mujoco model="slider"><worldbody><body name="carriage" pos="0 0 0.5">'
        '<joint name="x" type="slide" axis="1 0 0"/><geom type="box" size="0.05 0.05 0.05"/></body></worldbody>'
        '<actuator><position joint="x" kp="100" kv="10"/></actuator></mujoco>'
    )
    scene = _scene()
    slider = scene.add_entity(gs.morphs.MJCF(file=str(file)), material=NedoRigid())
    scene.build(n_envs=2)
    assert slider.n_dofs == 1
    torch.testing.assert_close(slider.get_dofs_position_target(), torch.zeros(2, 1))
    slider.control_dofs_position(torch.tensor([[0.1], [-0.2]]))
    torch.testing.assert_close(slider.get_dofs_position_target(), torch.tensor([[0.1], [-0.2]]))
    assert scene.nedo_solver.rigid_model.joint_target_ke[0] == 100.0


def test_particle_owners_use_solver_indices_while_the_optimizer_uses_compact_objects():
    scene = _scene()
    for i in range(2):
        scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1)), material=NedoRigid(), name=f"box{i}")
        scene.add_entity(NedoClothGrid(**GRID), material=NedoCloth(), name=f"cloth{i}")
    scene.build()
    try:
        solver = scene.nedo_solver
        owners = solver.nedo_info.particles.entity_idx.to_numpy()
        for obj, cloth in enumerate((solver.entities[1], solver.entities[3])):
            particles = slice(cloth.particle_start, cloth.particle_end)
            np.testing.assert_array_equal(owners[particles], cloth.idx_in_solver)
            np.testing.assert_array_equal(solver.model.particle_object[particles], obj)
    finally:
        scene.destroy()


def test_setting_a_body_pose_preserves_pending_particle_errors():
    scene, boxes, cloth, _ = _bodies(n_envs=2, cloth=True)
    try:
        pos = cloth.get_particles_pos(envs_idx=[1])
        pos[0, 1, 0] = float("nan")
        cloth.set_particles_pos(pos, envs_idx=[1])
        scene.step()
        boxes[0].set_links_pose(pos=[[0.1, 0.0, 0.5]], envs_idx=[1])
        assert scene.get_error_envs_mask().tolist() == [False, True]
        with pytest.raises(
            gs.GenesisException, match=r"particle position became non-finite.*Failing environments: \[1\]"
        ):
            scene.step()
        scene.reset(envs_idx=[1])
        assert not scene.get_error_envs_mask().any()
    finally:
        scene.destroy()


def test_a_saved_state_of_bodies_and_particles_replays_bit_for_bit():
    scene, boxes, cloth, _ = _bodies(n_envs=2, cloth=True)
    boxes[0].set_links_vel(vel=[[[0.2, 0.0, 1.0]], [[0.0, -0.3, 0.5]]], ang=[[[0.0, 0.0, 3.0]], [[1.0, 0.0, 0.0]]])
    scene.step()
    state = scene.get_state()
    for _ in range(4):
        scene.step()
    solver = scene.nedo_solver
    first = solver.nedo_bodies.q.to_numpy(), solver.nedo_bodies.vel.to_numpy(), cloth.get_particles_pos()
    scene.reset(state)
    for _ in range(4):
        scene.step()
    np.testing.assert_array_equal(solver.nedo_bodies.q.to_numpy(), first[0])
    np.testing.assert_array_equal(solver.nedo_bodies.vel.to_numpy(), first[1])
    torch.testing.assert_close(cloth.get_particles_pos(), first[2], rtol=0.0, atol=0.0)


def test_resetting_one_environment_restores_its_bodies_and_leaves_the_others_stepping():
    scene, boxes, _, _ = _bodies(n_envs=3)
    init = scene.get_state()
    boxes[1].set_links_vel(ang=torch.tensor([0.0, 2.0, 0.0]).expand(3, 1, 3))
    for _ in range(3):
        scene.step()
    solver = scene.nedo_solver
    stepped = solver.nedo_bodies.q.to_numpy(), solver.nedo_bodies.vel.to_numpy()
    scene.reset(init, envs_idx=[1])
    q, vel = solver.nedo_bodies.q.to_numpy(), solver.nedo_bodies.vel.to_numpy()
    np.testing.assert_array_equal(q[:, 1], solver.rigid_model.body_q)
    assert np.all(vel[:, 1] == 0.0)
    np.testing.assert_array_equal(q[:, [0, 2]], stepped[0][:, [0, 2]])
    np.testing.assert_array_equal(vel[:, [0, 2]], stepped[1][:, [0, 2]])


def test_the_rasterizer_draws_the_bodies_where_they_are():
    scene, boxes, _, cam = _bodies(camera=True, body_color=(1.0, 0.0, 0.0))
    red = _red_pixels(cam)
    assert red.sum() > 100
    boxes[1].set_links_pose(pos=[[0.3, 0.0, 5.0]])
    scene.visualizer.update()
    moved = _red_pixels(cam)
    assert 0 < moved.sum() < red.sum()
    # A step redraws them as well
    scene.step()
    assert not np.array_equal(_red_pixels(cam), moved)


def test_the_collider_poses_follow_a_fixed_rigid_geom_moved_per_environment_in_a_scene_with_bodies():
    """Body contact reads a static shape's pose per environment from the colliders (``shape.collider``), which a
    scene with NeDO bodies refreshes every substep as a scene of particles does.
    """
    scene = _scene()
    table = scene.add_entity(gs.morphs.Box(size=(0.4, 0.4, 0.1), pos=(0.0, 0.0, 0.05), fixed=True), name="table")
    scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.5)), material=NedoRigid(), name="body")
    scene.build(n_envs=2)
    solver = scene.nedo_solver
    assert solver.rigid_model.shape_collider.tolist() == [0, -1]
    table.set_pos(torch.tensor([[0.0, 0.0, 0.05], [0.3, -0.2, 0.1]]))
    scene.step()
    pos, _ = solver.get_colliders_pose("step")
    torch.testing.assert_close(pos[:, 0], torch.tensor([[0.0, 0.0, 0.05], [0.3, -0.2, 0.1]]), rtol=0.0, atol=1e-7)


def test_bodies_pose_and_vel_setters_non_zerocopy_broadcast_and_validation(monkeypatch):
    """``set_bodies_pose`` / ``set_bodies_vel`` work when ``gs.use_zerocopy`` is False, broadcast ``(M, 3)`` for scalar
    ``bodies_idx``, reject zero-norm quaternions, and reject ``envs_idx`` on ``n_envs=0``.
    """
    scene, boxes, _, _ = _bodies(n_envs=2)
    try:
        solver = scene.nedo_solver
        # Box NedoRigid morphs default to flat shading like Genesis Rigid
        assert boxes[0].surface.smooth is False

        # Scalar bodies_idx with (M, 3) pos and vel
        target_pos = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        target_vel = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        solver.set_bodies_pose(pos=target_pos, bodies_idx=0)
        solver.set_bodies_vel(vel=target_vel, bodies_idx=0)
        got_pos, _ = solver.get_bodies_pose(bodies_idx=0)
        got_vel, _ = solver.get_bodies_vel(bodies_idx=0)
        torch.testing.assert_close(got_pos[:, 0], target_pos, atol=1e-6, rtol=0.0)
        torch.testing.assert_close(got_vel[:, 0], target_vel, atol=1e-6, rtol=0.0)

        # Non-zerocopy write path (Vulkan / GS_ENABLE_ZEROCOPY=0)
        monkeypatch.setattr(gs.use_zerocopy, "_is_disabled", True)
        assert not gs.use_zerocopy
        alt_pos = torch.tensor([[7.0, 8.0, 9.0], [-1.0, -2.0, -3.0]])
        alt_vel = torch.tensor([[1.1, 1.2, 1.3], [-0.4, -0.5, -0.6]])
        solver.set_bodies_pose(pos=alt_pos, bodies_idx=0)
        solver.set_bodies_vel(vel=alt_vel, bodies_idx=0)
        got_pos2, _ = solver.get_bodies_pose(bodies_idx=0)
        got_vel2, _ = solver.get_bodies_vel(bodies_idx=0)
        torch.testing.assert_close(got_pos2[:, 0], alt_pos, atol=1e-6, rtol=0.0)
        torch.testing.assert_close(got_vel2[:, 0], alt_vel, atol=1e-6, rtol=0.0)

        # Zero-norm quaternion rejected
        with pytest.raises(gs.GenesisException, match="zero-norm quaternion"):
            solver.set_bodies_pose(quat=torch.zeros((2, 1, 4)), bodies_idx=0)
    finally:
        sim = scene.sim
        scene.destroy()
        # Repeated simulator destroy (e.g. atexit after explicit destroy) must be idempotent
        sim.destroy()
    assert solver._stepper is None

    # n_envs=0 rejects envs_idx cleanly on both getters and setters
    single, _, _, _ = _bodies(n_envs=0)
    try:
        with pytest.raises(gs.GenesisException, match="envs_idx"):
            single.nedo_solver.get_bodies_pose(bodies_idx=0, envs_idx=0)
        with pytest.raises(gs.GenesisException, match="envs_idx"):
            single.nedo_solver.set_bodies_pose(pos=[0.0, 0.0, 1.0], bodies_idx=0, envs_idx=0)
    finally:
        single.destroy()


def test_from_young_and_boolean_particle_idx_rejected():
    with pytest.raises(gs.GenesisException, match="0 <= nu < 0.5"):
        NedoElastic.from_young(1.0e4, -0.2)
    with pytest.raises(gs.GenesisException, match="finite E > 0"):
        NedoElastic.from_young(float("inf"), 0.3)

    scene, cloth, _, _ = _cloth_and_box(n_envs=0)
    try:
        mask = torch.zeros(cloth.n_particles, dtype=torch.bool)
        with pytest.raises(gs.GenesisException, match="integer indices"):
            cloth.get_pin_targets(mask)
    finally:
        scene.destroy()


def test_rigid_contact_pairs_respect_both_directions_of_genesis_masks():
    scene = _scene()
    try:
        scene.add_entity(gs.morphs.Plane(contype=1, conaffinity=1))
        for contype, conaffinity in ((2, 2), (4, 1), (2, 4)):
            scene.add_entity(
                gs.morphs.Box(size=(0.2, 0.2, 0.2), contype=contype, conaffinity=conaffinity), material=NedoRigid()
            )
        scene.build()
        # Plane -> second box, third box -> first box, second box -> third box.
        np.testing.assert_array_equal(scene.nedo_solver.rigid_model.shape_contact_pairs, [[0, 2], [1, 3], [2, 3]])
    finally:
        scene.destroy()


def test_small_integer_pin_indices_do_not_wrap_into_another_cloth():
    scene = _scene()
    try:
        first, second = [
            scene.add_entity(NedoClothGrid(dim_x=19, dim_y=9, cell_x=0.1, cell_y=0.1), material=NedoCloth())
            for _ in range(2)
        ]
        scene.build()
        before = first.get_pin_targets()
        target = torch.tensor([[2.0, 3.0, 4.0]])
        second.set_pin_targets(target, particle_idx=np.array([100], dtype=np.uint8))
        torch.testing.assert_close(second.get_pin_targets([100]), target)
        torch.testing.assert_close(first.get_pin_targets(), before)
    finally:
        scene.destroy()
