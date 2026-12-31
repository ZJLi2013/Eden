"""Tests of body-particle contact (``eden.engine.solvers.nedo.collision.colliders``).

Oracles:

- PR 8's recorded runs (``recordings/<scene>/cpu-fp32-run0.pt`` of the progress folder): the soft contact records
  Newton's pipeline made at a detail step, and the body-contact force term at every iterate of that step;
- Newton's records for the primitives the example scenes lack (``recordings/soft_primitives``), when recorded;
- a float64 transcription of ``body_particle_contact`` (``PR/K:632-805``) on scenes built here, with moving bodies;
- the analytic box against the same box as a collision mesh;
- the port itself: reruns, and one environment against the same environment in a batch.

Every test builds a real Genesis scene on the CPU in single precision, the configuration of the recordings.
"""

import os
from pathlib import Path

import genesis as gs
import numpy as np
import pytest
import quadrants as qd
import torch
import trimesh

from eden.engine.solvers.nedo import (
    NedoCloth,
    NedoColliderContact,
    NedoElastic,
    NedoOptions,
    create_nedo_scene,
)
from eden.engine.solvers.nedo.collision.colliders import NedoBodyContacts, NedoBodyShapeContacts
from eden.engine.solvers.nedo.data import NedoBodies, NedoBodiesInfo, NedoRigidShapesInfo
from eden.engine.solvers.nedo.specs import NedoClothGrid, NedoSoftGrid
from eden.utils.geom import axis_angle_to_quat, quat_to_R, transform_pos_quat_by_trans_quat
from tests.engine.solvers.nedo.free_fall import NedoFreeFallStepper
from tests.engine.solvers.nedo.rigid.examples import xyzw_to_wxyz_pose

PROGRESS = Path(os.environ.get("NEDO_PROGRESS", "<NEDO_PROGRESS unset>"))
RECORDINGS = Path(os.environ.get("NEDO_RUN_RECORDINGS", PROGRESS / "recordings"))

#: (scene, detail step) of the recorded runs with soft contact records.
RECORDED = (("cloth_sphere", "step077"), ("tet_drop", "step065"))
DT = 1.0 / 300.0


# Debug mode turns fast math off, as the recordings are judged (BRIEF, force tolerance). With fast math the moving
# box's forces differ from the PR's by up to 3e-5 of their largest row: the friction direction of a slip of a few
# eps_u amplifies the reassociated rounding of ``(bx - bx_prev) / dt * dt``.
pytestmark = pytest.mark.usefixtures("genesis_on_cpu_debug")


# ----------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------


def _recording(scene: str) -> tuple[dict, dict]:
    folder = RECORDINGS / scene
    paths = [folder / "model.pt", folder / "cpu-fp32-run0.pt"]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        pytest.skip(
            f"PR 8 recordings {missing} are missing; record them with the PR 8 venv "
            f"({PROGRESS / 'tools' / 'record_pr8.py'}) or set NEDO_RUN_RECORDINGS"
        )
    return tuple(torch.load(path, map_location="cpu", weights_only=True) for path in paths)


def _scene(**kwargs):
    """A NeDO scene stepped by the free-fall stand-in: these tests drive the contacts themselves, without the network."""
    scene = create_nedo_scene(**kwargs)
    scene.nedo_solver.set_stepper(NedoFreeFallStepper())
    return scene


def _vec3_array(n_rows: int, n_envs: int, values: np.ndarray | None = None) -> qd.Tensor:
    array = qd.tensor(
        qd.types.vector(3, qd.f32),
        shape=(n_rows, n_envs),
        backend=qd.Backend.NDARRAY if gs.use_ndarray else qd.Backend.FIELD,
    )
    if values is not None:
        array.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
    return array


def _example_scene(scene: str, model: dict, n_envs: int = 0):
    """The PR example's scene in Genesis: its cloth or blocks, the ground and (cloth_sphere) the fixed sphere, with the
    model's contact parameters. Particle positions are set from the recording by the tests.
    """
    contact = NedoColliderContact(
        ke=float(model["model/shape_material_ke"][0]),
        kd=float(model["model/shape_material_kd"][0]),
        mu=float(model["model/shape_material_mu"][0]),
        margin=float(model["model/shape_margin"][0]),
    )
    options = NedoOptions(
        soft_contact_ke=float(model["model/soft_contact_ke"]),
        soft_contact_kd=float(model["model/soft_contact_kd"]),
        soft_contact_mu=float(model["model/soft_contact_mu"]),
        soft_contact_gap=0.01,
        collider_contact=contact,
    )
    genesis_scene = _scene(
        nedo_options=options,
        sim_options=gs.options.SimOptions(dt=DT, gravity=(0.0, 0.0, -9.81)),
        show_viewer=False,
    )
    if scene == "cloth_sphere":
        genesis_scene.add_entity(
            NedoClothGrid(dim_x=48, dim_y=48, cell_x=0.0125, cell_y=0.0125, pos=(-0.3, -0.3, 0.5)),
            material=NedoCloth(particle_radius=0.003),
        )
        genesis_scene.add_entity(gs.morphs.Plane())
        genesis_scene.add_entity(gs.morphs.Sphere(radius=0.18, pos=(0.0, 0.0, 0.22), fixed=True))
    else:
        genesis_scene.add_entity(gs.morphs.Plane())
        for k, young in enumerate((3.0e4, 6.0e5)):
            genesis_scene.add_entity(
                NedoSoftGrid(dim_x=6, dim_y=6, dim_z=6, cell_x=0.025, cell_y=0.025, cell_z=0.025, pos=(0.5 * k, 0, 1)),
                material=NedoElastic.from_young(young, 0.3, particle_radius=0.004),
            )
    genesis_scene.build(n_envs=n_envs)
    solver = genesis_scene.nedo_solver
    assert solver.n_particles == len(model["model/particle_q"])
    np.testing.assert_array_equal(solver.nedo_info.particles.radius.to_numpy(), model["model/particle_radius"].numpy())
    np.testing.assert_array_equal(solver.nedo_info.particles.flags.to_numpy(), model["model/particle_flags"].numpy())
    # Both colliders are static: one step puts their poses in place
    genesis_scene.step()
    return genesis_scene, solver


def _records(contacts: NedoBodyContacts, env: int = 0) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    """The records of one environment as {(particle, collider): (body_pos in the geom frame, world normal)}."""
    records = contacts.records
    count = records.count.to_numpy()[:, env]
    collider = records.collider.to_numpy()[:, :, env]
    body_pos = records.body_pos.to_numpy()[:, :, env]
    normal = records.normal.to_numpy()[:, :, env]
    return {
        (p, int(collider[p, k])): (body_pos[p, k], normal[p, k]) for p in range(len(count)) for k in range(count[p])
    }


def _rotation(quat: np.ndarray) -> np.ndarray:
    return quat_to_R(np.asarray(quat, dtype=np.float64))


def _reference_force(x, x_prev, radius, body_pos, n, pose, pose_prev, collider, options, dt, law):
    """``body_particle_contact`` (``PR/K:632-735``) in float64, ``body_vel = 0``."""
    bx = _rotation(pose[1]) @ body_pos + pose[0]
    distance = n @ (x - bx)
    band = radius + collider.margin
    if band - distance <= 0.0:
        return np.zeros(3)
    ke = 0.5 * (options.soft_contact_ke + collider.ke)
    kd = 0.5 * (options.soft_contact_kd + collider.kd)
    mu = np.sqrt(options.soft_contact_mu * collider.mu)
    p = max(band - distance, 0.0)
    load = ke * p if law == "quadratic" else ke * p * p / band
    force = load * n
    bx_prev = _rotation(pose_prev[1]) @ body_pos + pose_prev[0]
    u = (x - x_prev) - (bx - bx_prev)
    if n @ u < 0.0:
        force = force - (kd / dt) * (n @ u) * n
    u_t = u - n * (n @ u)
    u_norm = np.linalg.norm(u_t)
    eps = options.friction_epsilon * dt
    if u_norm > 0.0:
        coulomb = 1.0 / u_norm if u_norm > eps else (-u_norm / eps + 2.0) / eps
        force = force - mu * load * coulomb * u_t
    return force


def _cloth_over_moving_box(n_envs=0, law="cubic", slots=8, **options):
    """A cloth inside the contact band of the top of a free box that slides and turns, without gravity."""
    options = NedoOptions(
        contact_penalty=law,
        body_contact_slots=slots,
        soft_contact_kd=5.0,
        collider_contact=NedoColliderContact(ke=2.0e3, kd=1.0, mu=0.4),
        **options,
    )
    scene = _scene(
        nedo_options=options,
        sim_options=gs.options.SimOptions(dt=DT, gravity=(0.0, 0.0, 0.0)),
        show_viewer=False,
    )
    cloth = scene.add_entity(
        NedoClothGrid(dim_x=7, dim_y=7, cell_x=0.015, cell_y=0.015, pos=(-0.05, -0.05, 0.952)),
        material=NedoCloth(particle_radius=0.004),
    )
    box = scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.9), euler=(0.0, 0.0, 10.0)))
    scene.build(n_envs=n_envs)
    return scene, cloth, box


# ----------------------------------------------------------------------------------------------------------------
# The PR's records and forces
# ----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("scene", "step"), RECORDED)
def test_detection_at_the_recorded_positions_gives_newtons_records(scene, step):
    """Check (b) for the plane and the sphere: the same (particle, shape) set as Newton's pipeline, the same normals
    (1e-5), distances (1e-6 m) and contact points.
    """
    model, run = _recording(scene)
    _, solver = _example_scene(scene, model)
    detect = f"{step}/detect/00_pre_init/"
    q = run[detect + "particle_q"].numpy()
    contacts = NedoBodyContacts(solver)
    contacts.detect(_vec3_array(len(q), 1, q[:, None]))
    mine = _records(contacts)

    # Both shapes are static, so Newton's body_pos is in the world frame; the geoms here do not turn
    geom_pos = solver.get_colliders_pose("prev")[0].numpy()
    reference = {
        (int(p), int(s)): (body_pos - geom_pos[s], normal)
        for p, s, body_pos, normal in zip(
            run[detect + "soft/particle"].numpy(),
            run[detect + "soft/shape"].numpy(),
            run[detect + "soft/body_pos"].numpy(),
            run[detect + "soft/normal"].numpy(),
        )
    }
    assert len(reference) == int(run[detect + "soft/count"]) > 0
    assert set(mine) == set(reference)
    for key, (body_pos, normal) in reference.items():
        my_body_pos, my_normal = mine[key]
        np.testing.assert_allclose(my_normal, normal, rtol=0.0, atol=1e-5)
        distance = normal @ (q[key[0]] - geom_pos[key[1]] - body_pos)
        my_distance = my_normal @ (q[key[0]] - geom_pos[key[1]] - my_body_pos)
        assert abs(my_distance - distance) <= 1e-6
        np.testing.assert_allclose(my_body_pos, body_pos, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize(("scene", "step"), RECORDED)
def test_forces_of_the_recorded_records_match_the_pr_at_every_iterate(scene, step):
    """Check (a): fed the PR's records, the body-contact term at each recorded iterate within 1e-5 of its largest
    row; and the records detected here give the same forces bit for bit.
    """
    model, run = _recording(scene)
    _, solver = _example_scene(scene, model)
    detect = f"{step}/detect/00_pre_init/"
    n_particles = solver.n_particles
    contacts = NedoBodyContacts(solver)
    contacts.detect(_vec3_array(n_particles, 1, run[detect + "particle_q"].numpy()[:, None]))
    detected = {
        name: getattr(contacts.records, name).to_numpy() for name in ("count", "collider", "body_pos", "normal")
    }

    # The recorded records, in slot order: sorted by particle, then shape
    geom_pos = solver.get_colliders_pose("prev")[0].numpy()
    particle, shape = run[detect + "soft/particle"].numpy(), run[detect + "soft/shape"].numpy()
    slots = contacts.cfg.slots
    count = np.zeros((n_particles, 1), np.int32)
    collider = np.zeros((n_particles, slots, 1), np.int32)
    body_pos = np.zeros((n_particles, slots, 1, 3), np.float32)
    normal = np.zeros((n_particles, slots, 1, 3), np.float32)
    for i in np.lexsort((shape, particle)):
        p, k = particle[i], count[particle[i], 0]
        collider[p, k, 0] = shape[i]
        body_pos[p, k, 0] = run[detect + "soft/body_pos"][i].numpy() - geom_pos[shape[i]]
        normal[p, k, 0] = run[detect + "soft/normal"][i].numpy()
        count[p, 0] += 1

    pos_prev = _vec3_array(n_particles, 1, run[f"{step}/init/particle_q_prev"].numpy()[:, None])
    pos, out = _vec3_array(n_particles, 1), _vec3_array(n_particles, 1)
    for iteration in range(int(model["solver/iterations"])):
        prefix = f"{step}/it{iteration:02d}/forces/"
        pos.from_numpy(run[prefix + "particle_q"].numpy()[:, None].copy())
        expected = run[prefix + "body_contact"].numpy()
        for name, values in (("count", count), ("collider", collider), ("body_pos", body_pos), ("normal", normal)):
            getattr(contacts.records, name).from_numpy(values)
        contacts.evaluate(pos, pos_prev, out, DT)
        force = out.to_numpy()[:, 0]
        assert np.abs(expected).max() > 0.0
        assert np.abs(force - expected).max() <= 1e-5 * np.abs(expected).max()

        for name, values in detected.items():
            getattr(contacts.records, name).from_numpy(values)
        contacts.evaluate(pos, pos_prev, out, DT)
        np.testing.assert_array_equal(out.to_numpy()[:, 0], force)


# ----------------------------------------------------------------------------------------------------------------
# Shapes
# ----------------------------------------------------------------------------------------------------------------


def _wxyz(xyzw) -> tuple[float, ...]:
    x, y, z, w = (float(v) for v in xyzw)
    return (w, x, y, z)


def _compose(pose_a, pose_b):
    """``pose_a * pose_b`` for poses (position, wxyz quaternion)."""
    pos, quat = transform_pos_quat_by_trans_quat(
        np.asarray(pose_b[0], dtype=np.float64),
        np.asarray(pose_b[1], dtype=np.float64),
        np.asarray(pose_a[0], dtype=np.float64),
        np.asarray(pose_a[1], dtype=np.float64),
    )
    return pos, tuple(float(v) for v in quat)


@pytest.mark.parametrize("run_file", ["cpu-run0.pt", "cuda-run0.pt"])
def test_detection_on_the_primitives_gives_newtons_records(run_file, tmp_path):
    """Check (b) for every primitive: a turned box, a sphere, a turned capsule and cylinder, a box offset on a turned
    body, and the ground (``recordings/soft_primitives``). The same (particle, shape) set as Newton's pipeline, normals
    within 1e-5, distances within 1e-6 m; inactive particles get no record. The CUDA recording differs from the CPU
    one by up to 8.8e-6 in the normals, so the port, run on the CPU, is held to both.

    Near a box edge the normal turns fast with the point (by 1/d), so the 1e-5 holds only for the same geom pose to
    the bit: the test checks that Genesis places each geom within 1e-7 of Newton's pose, then hands the detection
    Newton's float32 poses, as it hands it the recorded particle positions.
    """
    path = RECORDINGS / "soft_primitives" / run_file
    if not path.is_file():
        pytest.skip(
            f"needs the soft-primitives recording {path} (tools/record_soft_primitives.py of the progress folder)"
        )
    run = torch.load(path, map_location="cpu", weights_only=True)
    types = run["model/shape_type"].tolist()
    assert types == [7, 3, 4, 6, 7, 1]  # Newton's BOX, SPHERE, CAPSULE, CYLINDER, BOX, PLANE
    transform, scale = run["model/shape_transform"].double().numpy(), run["model/shape_scale"].double().numpy()
    poses = [(transform[s, :3], _wxyz(transform[s, 3:])) for s in range(6)]
    body_pose = (run["state/body_q"][0, :3].double().numpy(), _wxyz(run["state/body_q"][0, 3:]))
    poses[4] = _compose(body_pose, poses[4])

    # One fixed Genesis entity per shape, in Newton's order; the capsule from MJCF, which has no morph of its own
    capsule = tmp_path / "capsule.xml"
    capsule.write_text(
        f'<mujoco><worldbody><geom type="capsule" size="{scale[2, 0]} {scale[2, 1]}" '
        f'pos="{" ".join(map(str, poses[2][0]))}" quat="{" ".join(map(str, poses[2][1]))}"/></worldbody></mujoco>'
    )
    contact = NedoColliderContact(ke=1.0e3, kd=0.0, mu=0.6, margin=float(run["model/shape_margin"][0]))
    scene = _scene(
        nedo_options=NedoOptions(soft_contact_gap=0.01, collider_contact=contact),
        sim_options=gs.options.SimOptions(dt=DT),
        show_viewer=False,
    )
    n_particles = len(run["model/particle_q"])
    scene.add_entity(
        NedoClothGrid(dim_x=51, dim_y=n_particles // 52 - 1, cell_x=0.01, cell_y=0.01), material=NedoCloth()
    )
    pose = {s: {"pos": tuple(poses[s][0]), "quat": tuple(poses[s][1]), "fixed": True} for s in range(5)}
    scene.add_entity(gs.morphs.Box(size=tuple(2 * scale[0]), **pose[0]))
    scene.add_entity(gs.morphs.Sphere(radius=scale[1, 0], **pose[1]))
    scene.add_entity(gs.morphs.MJCF(file=str(capsule)))
    scene.add_entity(gs.morphs.Cylinder(radius=scale[3, 0], height=2 * scale[3, 1], **pose[3]))
    scene.add_entity(gs.morphs.Box(size=tuple(2 * scale[4]), **pose[4]))
    scene.add_entity(gs.morphs.Plane())
    scene.build()
    scene.step()
    solver = scene.nedo_solver
    assert solver.nedo_info.colliders.type.to_numpy().tolist() == [
        int(t) for t in (gs.GEOM_TYPE.BOX, gs.GEOM_TYPE.SPHERE, gs.GEOM_TYPE.CAPSULE, gs.GEOM_TYPE.CYLINDER)
    ] + [int(gs.GEOM_TYPE.BOX), int(gs.GEOM_TYPE.PLANE)]
    # Newton's float32 shape poses in the world (body_q * shape_transform for the shape on the body, converted to wxyz)
    newton_pose = [
        (np.asarray(transform[s, :3], np.float32), np.asarray(transform[s, 3:], np.float32)[[3, 0, 1, 2]])
        for s in range(6)
    ]
    body_pos = np.asarray(run["state/body_q"][0, :3], np.float32)
    body_quat = np.asarray(run["state/body_q"][0, 3:], np.float32)[[3, 0, 1, 2]]
    newton_pose[4] = transform_pos_quat_by_trans_quat(newton_pose[4][0], newton_pose[4][1], body_pos, body_quat)
    newton_pos = np.stack([np.asarray(p, np.float32) for p, _ in newton_pose])
    newton_quat = np.stack([np.asarray(q, np.float32) for _, q in newton_pose])
    colliders = solver.nedo_state.colliders
    np.testing.assert_allclose(colliders.pos_prev.to_numpy()[:, 0], newton_pos, rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(colliders.quat_prev.to_numpy()[:, 0], newton_quat, rtol=0.0, atol=1e-7)
    colliders.pos_prev.from_numpy(newton_pos[:, None].copy())
    colliders.quat_prev.from_numpy(newton_quat[:, None].copy())
    # The recording's per-particle radii and flags, which a cloth grid does not take
    solver.nedo_info.particles.radius.from_numpy(run["model/particle_radius"].numpy())
    solver.nedo_info.particles.flags.from_numpy(run["model/particle_flags"].numpy())
    q = run["model/particle_q"].numpy()
    contacts = NedoBodyContacts(solver)
    contacts.detect(_vec3_array(n_particles, 1, q[:, None]))

    # Both record sets with the surface point in the world frame
    geom_pos, geom_quat = (array.numpy().astype(np.float64) for array in solver.get_colliders_pose("prev"))
    mine = {
        key: (_rotation(geom_quat[key[1]]) @ body_pos + geom_pos[key[1]], normal)
        for key, (body_pos, normal) in _records(contacts).items()
    }
    reference = {}
    for p, s, body_pos, normal in zip(
        run["soft/particle"].tolist(),
        run["soft/shape"].tolist(),
        run["soft/body_pos"].double().numpy(),
        run["soft/normal"].numpy(),
    ):
        # Newton's body_pos is in the frame of the shape's body: the world for a static shape
        if s == 4:
            body_pos = _rotation(body_pose[1]) @ body_pos + body_pose[0]
        reference[(p, s)] = (body_pos, normal)
    assert len(reference) == int(run["soft/count"])
    assert {s for _, s in reference} == set(range(6))
    assert set(mine) == set(reference)
    assert not any(run["model/particle_flags"][p] == 0 for p, _ in mine)
    for key, (point, normal) in reference.items():
        my_point, my_normal = mine[key]
        np.testing.assert_allclose(my_normal, normal, rtol=0.0, atol=1e-5)
        x = q[key[0]].astype(np.float64)
        assert abs(my_normal @ (x - my_point) - normal @ (x - point)) <= 1e-6


@pytest.mark.parametrize("step", ["step001", "step030", "step060"])
def test_a_moving_box_gives_newtons_records_and_the_prs_forces(step):
    """Checks (a) and (b) with a moving body (``recordings/cloth_moving_box``, spec 7.2(d)): a box that slides and
    turns, driven from outside the solver, under a cloth with a static box, a sphere and the ground. Given the PR's
    start and end poses of the box, detection at the recorded positions gives Newton's records, and the forces of the
    recorded records match the PR's at every iterate, the body-motion term ``(bx - bx_prev) / dt`` included.
    """
    model, run = _recording("cloth_moving_box")
    contact = NedoColliderContact(ke=1.0e3, kd=0.0, mu=0.6, margin=float(model["model/shape_margin"][0]))
    options = NedoOptions(
        soft_contact_ke=float(model["model/soft_contact_ke"]),
        soft_contact_kd=float(model["model/soft_contact_kd"]),
        soft_contact_mu=float(model["model/soft_contact_mu"]),
        friction_epsilon=float(model["solver/friction_epsilon"]),
        soft_contact_gap=0.01,
        collider_contact=contact,
    )
    scene = _scene(nedo_options=options, sim_options=gs.options.SimOptions(dt=DT), show_viewer=False)
    scene.add_entity(
        NedoClothGrid(dim_x=40, dim_y=40, cell_x=0.012, cell_y=0.012, pos=(-0.24, -0.24, 0.2)),
        material=NedoCloth(particle_radius=0.003),
    )
    scale = model["model/shape_scale"].double().numpy()
    transform = model["model/shape_transform"].numpy()
    scene.add_entity(gs.morphs.Plane())
    scene.add_entity(gs.morphs.Box(size=tuple(2 * scale[1]), pos=(0.0, 0.0, 0.1)))
    scene.add_entity(gs.morphs.Box(size=tuple(2 * scale[2]), pos=tuple(transform[2, :3].astype(float)), fixed=True))
    scene.add_entity(gs.morphs.Sphere(radius=scale[3, 0], pos=tuple(transform[3, :3].astype(float)), fixed=True))
    scene.build()
    scene.step()
    solver = scene.nedo_solver
    n_particles = solver.n_particles
    assert n_particles == len(model["model/particle_q"])
    np.testing.assert_array_equal(solver.nedo_info.particles.radius.to_numpy(), model["model/particle_radius"].numpy())

    # The PR's poses: the box at the start (detection, X_prev) and the end (X) of the step, the static shapes still
    detect = f"{step}/detect/00_pre_init/"
    np.testing.assert_array_equal(run[detect + "body_q"].numpy(), run[f"{step}/pre/body_q_in"].numpy())
    xyzw_to_wxyz = [3, 0, 1, 2]
    pos_start, quat_start = transform[:, :3].copy(), transform[:, 3:][:, xyzw_to_wxyz].copy()
    pos_end, quat_end = pos_start.copy(), quat_start.copy()
    for pose, pos, quat in (
        (f"{step}/pre/body_q_in", pos_start, quat_start),
        (f"{step}/pre/body_q_out", pos_end, quat_end),
    ):
        pos[1], quat[1] = run[pose][0, :3].numpy(), run[pose][0, 3:].numpy()[xyzw_to_wxyz]
    colliders = solver.nedo_state.colliders
    for array, values in (
        (colliders.pos_prev, pos_start),
        (colliders.quat_prev, quat_start),
        (colliders.pos, pos_end),
        (colliders.quat, quat_end),
    ):
        array.from_numpy(np.ascontiguousarray(values[:, None], dtype=np.float32))

    # Detection: the box shape sits at its body's origin, so Newton's body_pos is in the frame of the geom
    q = run[detect + "particle_q"].numpy()
    contacts = NedoBodyContacts(solver)
    contacts.detect(_vec3_array(n_particles, 1, q[:, None]))
    mine = _records(contacts)
    particle, shape = run[detect + "soft/particle"].numpy(), run[detect + "soft/shape"].numpy()
    body_pos = run[detect + "soft/body_pos"].numpy() - np.where((shape == 1)[:, None], 0.0, pos_start[shape])
    normal = run[detect + "soft/normal"].numpy()
    reference = {(int(p), int(s)): (b, n) for p, s, b, n in zip(particle, shape, body_pos, normal)}
    assert len(reference) == int(run[detect + "soft/count"]) > 0
    assert set(mine) == set(reference)
    start = (pos_start.astype(np.float64), quat_start.astype(np.float64))
    for (p, s), (b, n) in reference.items():
        my_b, my_n = mine[(p, s)]
        np.testing.assert_allclose(my_n, n, rtol=0.0, atol=1e-5)
        surface, my_surface = (_rotation(start[1][s]) @ v.astype(np.float64) + start[0][s] for v in (b, my_b))
        assert abs(my_n @ (q[p] - my_surface) - n @ (q[p] - surface)) <= 1e-6

    # Forces of the recorded records, in slot order
    slots = contacts.cfg.slots
    count = np.zeros((n_particles, 1), np.int32)
    collider = np.zeros((n_particles, slots, 1), np.int32)
    slot_body_pos = np.zeros((n_particles, slots, 1, 3), np.float32)
    slot_normal = np.zeros((n_particles, slots, 1, 3), np.float32)
    for i in np.lexsort((shape, particle)):
        p, k = particle[i], count[particle[i], 0]
        collider[p, k, 0], slot_body_pos[p, k, 0], slot_normal[p, k, 0] = shape[i], body_pos[i], normal[i]
        count[p, 0] += 1
    for name, values in (
        ("count", count),
        ("collider", collider),
        ("body_pos", slot_body_pos),
        ("normal", slot_normal),
    ):
        getattr(contacts.records, name).from_numpy(values)
    pos_prev = _vec3_array(n_particles, 1, run[f"{step}/init/particle_q_prev"].numpy()[:, None])
    pos, out = _vec3_array(n_particles, 1), _vec3_array(n_particles, 1)
    for iteration in range(int(model["solver/iterations"])):
        prefix = f"{step}/it{iteration:02d}/forces/"
        pos.from_numpy(run[prefix + "particle_q"].numpy()[:, None].copy())
        contacts.evaluate(pos, pos_prev, out, DT)
        expected = run[prefix + "body_contact"].numpy()
        # At step 1 the cloth is within the records' reach but outside every band: the forces are exactly 0
        assert (np.abs(expected).max() > 0.0) == (step != "step001")
        assert np.abs(out.to_numpy()[:, 0] - expected).max() <= 1e-5 * np.abs(expected).max()


def test_a_box_as_a_collision_mesh_gives_the_analytic_box_records(tmp_path):
    """The exact closest point on a box's collision mesh, signed by ray parity, equals the analytic box: same records,
    distances and normals, inside and outside, for points away from the box's edges and medial planes.

    The points stay 2 mm or more off the surface: the mesh normal is the direction from the float32 closest point to
    the point, so its rounding grows as the distance shrinks, in Newton's mesh contacts as here.
    """
    half = np.array([0.08, 0.05, 0.03])
    mesh_file = tmp_path / "box.obj"
    trimesh.creation.box(extents=2 * half).export(mesh_file)
    rng = np.random.default_rng(0)
    # Points near the faces: one coordinate 2 mm to 2 cm off a face, the others well inside its extent
    points = []
    for axis in range(3):
        for side in (-1.0, 1.0):
            local = rng.uniform(-0.6, 0.6, (40, 3)) * half
            offset = rng.uniform(0.002, 0.02, 40) * rng.choice([-0.6, 1.0], 40)
            local[:, axis] = side * (half[axis] + offset)
            points.append(local)
    local_points = np.concatenate(points)
    center = np.array([0.1, -0.2, 0.4])
    world_points = local_points + center

    records = []
    for morph in (
        gs.morphs.Box(size=tuple(2 * half), pos=tuple(center), fixed=True),
        gs.morphs.Mesh(file=str(mesh_file), pos=tuple(center), fixed=True, convexify=True),
    ):
        scene = _scene(sim_options=gs.options.SimOptions(dt=DT), show_viewer=False)
        scene.add_entity(
            NedoClothGrid(dim_x=len(world_points) - 1, dim_y=1, cell_x=0.01, cell_y=0.01),
            material=NedoCloth(particle_radius=0.003),
        )
        scene.add_entity(morph)
        scene.build()
        scene.step()
        solver = scene.nedo_solver
        geom_type = solver.nedo_info.colliders.type.to_numpy()[0]
        assert geom_type == int(gs.GEOM_TYPE.BOX if isinstance(morph, gs.morphs.Box) else gs.GEOM_TYPE.MESH)
        contacts = NedoBodyContacts(solver)
        q = np.zeros((solver.n_particles, 1, 3), np.float32)
        q[: len(world_points), 0] = world_points
        q[len(world_points) :, 0] = (5.0, 5.0, 5.0)
        contacts.detect(_vec3_array(solver.n_particles, 1, q))
        records.append(_records(contacts))
        scene.destroy()

    analytic, mesh = records
    assert len(analytic) > 100 and set(mesh) == set(analytic)
    for key, (body_pos, normal) in analytic.items():
        np.testing.assert_allclose(mesh[key][1], normal, rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(mesh[key][0], body_pos, rtol=0.0, atol=1e-6)


def test_an_ellipsoid_collider_is_refused_at_build_with_its_geom_named(tmp_path):
    mjcf = tmp_path / "ellipsoid.xml"
    mjcf.write_text(
        '<mujoco><worldbody><body name="egg" pos="0 0 0.5"><geom type="ellipsoid" size="0.1 0.05 0.04"/></body>'
        "</worldbody></mujoco>"
    )
    scene = _scene(sim_options=gs.options.SimOptions(dt=DT), show_viewer=False)
    scene.add_entity(NedoClothGrid(dim_x=2, dim_y=2, cell_x=0.01, cell_y=0.01), material=NedoCloth())
    scene.add_entity(gs.morphs.MJCF(file=str(mjcf)), name="egg")
    with pytest.raises(
        gs.GenesisException, match=r"Geom 0 of rigid entity 'egg' has type ELLIPSOID.*`NedoOptions.colliders`"
    ):
        scene.build()


def test_a_fixed_particle_gets_no_record():
    """Newton skips a particle whose ACTIVE flag is clear (``NW/gk:1222``)."""
    scene = _scene(sim_options=gs.options.SimOptions(dt=DT), show_viewer=False)
    cloth = scene.add_entity(
        NedoClothGrid(dim_x=3, dim_y=1, cell_x=0.01, cell_y=0.01, pos=(0.0, 0.0, 0.002), fix_left=True),
        material=NedoCloth(),
    )
    scene.add_entity(gs.morphs.Plane())
    scene.build()
    scene.step()
    cloth.set_particles_pos(torch.from_numpy(cloth.init_pos))
    contacts = NedoBodyContacts(scene.nedo_solver)
    contacts.detect(scene.nedo_solver.nedo_state.particles.pos)
    recorded = {p for p, _ in _records(contacts)}
    assert recorded == set(range(cloth.n_particles)) - set(cloth.fixed_particles.tolist())


# ----------------------------------------------------------------------------------------------------------------
# Force law on a moving body, reaction, determinism
# ----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("law", ["cubic", "quadratic"])
def test_forces_against_a_moving_turning_box_equal_the_float64_law(law):
    """Load, damping on approach and friction against a box that moved and turned over the step, record by record,
    against a float64 transcription of the PR's ``body_particle_contact``.
    """
    scene, _, box = _cloth_over_moving_box(law=law)
    solver = scene.nedo_solver
    box.set_dofs_velocity(torch.tensor([0.3, -0.2, 0.05, 0.4, -0.3, 2.0]))
    scene.step()
    contacts = NedoBodyContacts(solver)
    pos_prev = solver.nedo_state.particles.pos_prev
    contacts.detect(pos_prev)
    # An iterate pressed into the box and slid sideways
    rng = np.random.default_rng(1)
    start = pos_prev.to_numpy()
    iterate = start + rng.uniform(-1.0, 1.0, start.shape).astype(np.float32) * np.float32(2.0e-3)
    iterate[..., 2] -= np.float32(3.0e-3)
    pos, out = _vec3_array(solver.n_particles, 1, iterate), _vec3_array(solver.n_particles, 1)
    contacts.evaluate(pos, pos_prev, out, DT)

    pose_end = [array.numpy()[0].astype(np.float64) for array in solver.get_colliders_pose("step")]
    pose_start = [array.numpy()[0].astype(np.float64) for array in solver.get_colliders_pose("prev")]
    assert not np.allclose(pose_end[1], pose_start[1])
    collider = solver.options.collider_contact
    records = _records(contacts)
    radius = solver.nedo_info.particles.radius.to_numpy()
    # The box is the only collider, so each particle has its record in slot 0
    force = contacts.records.force.to_numpy()[:, 0, 0]
    expected = np.zeros((solver.n_particles, 3))
    for p, c in records:
        body_pos, normal = records[(p, c)]
        expected[p] = _reference_force(
            iterate[p, 0].astype(np.float64),
            start[p, 0].astype(np.float64),
            float(radius[p]),
            body_pos.astype(np.float64),
            normal.astype(np.float64),
            pose_end,
            pose_start,
            collider,
            solver.options,
            DT,
            law,
        )
    assert np.count_nonzero(np.abs(expected).max(axis=1)) > 10
    # float32 rounds the distance to the scale of the band, not of the force: a record near the band's edge carries a
    # tiny force with a large relative error, so the tolerance scales with the largest record
    tolerance = 1e-4 * np.abs(expected).max()
    np.testing.assert_allclose(force, expected, rtol=0.0, atol=tolerance)
    np.testing.assert_allclose(out.to_numpy()[:, 0], expected, rtol=0.0, atol=tolerance)


def test_the_reaction_on_the_body_cancels_the_force_on_the_particles():
    """Check (c), ``PR/tests:923-946``: at the step-start positions the forces on the particles and the reactions on
    the box cancel within 1e-3 of the reaction; each record names the box's link and a contact point on its top.
    """
    scene, _, box = _cloth_over_moving_box()
    solver = scene.nedo_solver
    scene.step()
    contacts = NedoBodyContacts(solver)
    pos_prev = solver.nedo_state.particles.pos_prev
    contacts.detect(pos_prev)
    out = _vec3_array(solver.n_particles, 1)
    contacts.evaluate(pos_prev, pos_prev, out, DT)
    on_particles = out.to_numpy()[:, 0].astype(np.float64).sum(axis=0)
    records = contacts.records
    count = records.count.to_numpy()[:, 0]
    force = records.force.to_numpy()[:, :, 0]
    reaction = -sum(force[p, k].astype(np.float64) for p in range(len(count)) for k in range(count[p]))
    assert np.linalg.norm(reaction) > 1e-4
    assert np.linalg.norm(on_particles + reaction) <= 1e-3 * np.linalg.norm(reaction)
    link_idx = records.link_idx.to_numpy()[:, :, 0]
    point = records.point.to_numpy()[:, :, 0]
    box_top = box.get_pos().numpy()[2] + 0.05
    for p in range(len(count)):
        for k in range(count[p]):
            assert link_idx[p, k] == box.base_link.idx
            assert abs(point[p, k, 2] - box_top) < 2e-3


def test_records_and_forces_repeat_bit_for_bit_and_each_environment_equals_a_scene_of_its_own():
    """A rerun gives the same bits, and environment b of a batch of 4 (its own box motion and particle offsets) gives
    the bits of a 1-environment scene set to it.
    """
    n_envs = 4
    rng = np.random.default_rng(2)
    velocity = torch.from_numpy(rng.uniform(-0.5, 0.5, (n_envs, 6)).astype(np.float32))
    offset = rng.uniform(-2.0e-3, 2.0e-3, (n_envs, 64, 3)).astype(np.float32)

    def run(envs):
        scene, cloth, box = _cloth_over_moving_box(n_envs=len(envs))
        solver = scene.nedo_solver
        box.set_dofs_velocity(velocity[envs])
        cloth.set_particles_pos(torch.from_numpy(cloth.init_pos + offset[envs]))
        scene.step()
        contacts = NedoBodyContacts(solver)
        pos_prev = solver.nedo_state.particles.pos_prev
        results = []
        for _ in range(2):
            contacts.detect(pos_prev)
            out = _vec3_array(solver.n_particles, len(envs))
            contacts.evaluate(solver.nedo_state.particles.pos, pos_prev, out, DT)
            records = contacts.records
            # Each array with the environment as its first axis
            results.append(
                (
                    np.moveaxis(out.to_numpy(), 1, 0),
                    np.moveaxis(records.count.to_numpy(), 1, 0),
                    np.moveaxis(records.body_pos.to_numpy(), 2, 0),
                    np.moveaxis(records.force.to_numpy(), 2, 0),
                )
            )
        for first, second in zip(*results):
            np.testing.assert_array_equal(first, second)
        return results[0]

    batch = run(list(range(n_envs)))
    assert batch[1].sum() > 0
    for env in range(n_envs):
        for batch_array, alone_array in zip(batch, run([env])):
            np.testing.assert_array_equal(batch_array[env], alone_array[0])


def test_a_particle_past_its_contact_slots_raises_at_the_next_step():
    """With one slot, a particle within reach of the ground and the box flags the overflow, which Genesis raises at
    the start of the next step with the option to raise.
    """
    scene = _scene(
        nedo_options=NedoOptions(body_contact_slots=1), sim_options=gs.options.SimOptions(dt=DT), show_viewer=False
    )
    scene.add_entity(
        NedoClothGrid(dim_x=1, dim_y=1, cell_x=0.01, cell_y=0.01, pos=(0.045, 0.045, 0.003)), material=NedoCloth()
    )
    scene.add_entity(gs.morphs.Plane())
    scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.05), fixed=True))
    scene.build()
    scene.step()
    contacts = NedoBodyContacts(scene.nedo_solver)
    contacts.detect(scene.nedo_solver.nedo_state.particles.pos)
    assert contacts.records.count.to_numpy().max() == 1
    with pytest.raises(gs.GenesisException, match=r"more than 1 rigid geoms.*Raise `NedoOptions.body_contact_slots`"):
        scene.step()


def test_genesis_double_precision_gives_the_same_bits():
    """The kernels compute in float32 whatever Genesis' precision: at precision 64, detection and forces on the
    recorded cloth_sphere step give the bits of precision 32 (a bare literal or ``Vector.norm`` would promote them).
    """
    model, run = _recording("cloth_sphere")
    step = "step077"

    def contact_arrays():
        _, solver = _example_scene("cloth_sphere", model)
        n_particles = solver.n_particles
        contacts = NedoBodyContacts(solver)
        contacts.detect(_vec3_array(n_particles, 1, run[f"{step}/detect/00_pre_init/particle_q"].numpy()[:, None]))
        out = _vec3_array(n_particles, 1)
        contacts.evaluate(
            _vec3_array(n_particles, 1, run[f"{step}/it03/forces/particle_q"].numpy()[:, None]),
            _vec3_array(n_particles, 1, run[f"{step}/init/particle_q_prev"].numpy()[:, None]),
            out,
            DT,
        )
        records = contacts.records
        return [records.count.to_numpy(), records.body_pos.to_numpy(), records.normal.to_numpy(), out.to_numpy()]

    single = contact_arrays()
    gs.destroy()
    gs.init(backend=gs.cpu, precision="64", seed=0, debug=True, logging_level="warning", theme="raw")
    try:
        double = contact_arrays()
    finally:
        gs.destroy()
        gs.init(backend=gs.cpu, precision="32", seed=0, debug=True, logging_level="warning", theme="raw")
    assert single[0].sum() == 1153
    for single_array, double_array in zip(single, double):
        assert double_array.dtype == single_array.dtype
        np.testing.assert_allclose(double_array, single_array, rtol=1e-6, atol=1e-6)


# ----------------------------------------------------------------------------------------------------------------
# NeDO body shapes, two way
# ----------------------------------------------------------------------------------------------------------------

#: The PR's examples with NeDO bodies and particles, each with the ground as its one static shape (shape 0).
TWO_WAY_EXAMPLES = ("box_on_soft", "cloth_on_boxes", "grasp")
#: The fields of Newton's model each array of ``NedoRigidShapesInfo`` holds.
SHAPE_FIELDS = {
    "type": "shape_type",
    "body": "shape_body",
    "transform": "shape_transform",
    "scale": "shape_scale",
    "collision_radius": "shape_collision_radius",
    "margin": "shape_margin",
    "gap": "shape_gap",
    "ke": "shape_material_ke",
    "kd": "shape_material_kd",
    "mu": "shape_material_mu",
}


def _array(n_rows: int, n_envs: int, dim: int, values: np.ndarray | None = None) -> qd.Tensor:
    array = qd.tensor(
        qd.types.vector(dim, qd.f32),
        shape=(n_rows, n_envs),
        backend=qd.Backend.NDARRAY if gs.use_ndarray else qd.Backend.FIELD,
    )
    if values is not None:
        array.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
    return array


def _errno(n_envs: int) -> qd.Tensor:
    errno = qd.tensor(qd.i32, shape=(n_envs,), backend=qd.Backend.NDARRAY if gs.use_ndarray else qd.Backend.FIELD)
    errno.fill(0)
    return errno


def _shapes_info(arrays: dict[str, np.ndarray]) -> NedoRigidShapesInfo:
    """The S3.2 shape struct holding Newton's shape arrays (``arrays`` keyed by Newton's names, without ``model/``)."""
    shapes = NedoRigidShapesInfo(sizes={"rigid_shapes": len(arrays["shape_type"]), "shape_pairs": 1})
    for name, key in SHAPE_FIELDS.items():
        getattr(shapes, name).from_numpy(np.ascontiguousarray(arrays[key]))
    return shapes


def _bodies(n_bodies: int, n_envs: int, com: np.ndarray) -> tuple[NedoBodies, NedoBodiesInfo]:
    """The S3.2 body structs: poses (set by the tests) and the centres of mass."""
    bodies = NedoBodies(sizes={"bodies": n_bodies, "joint_coords": 1, "joint_dofs": 1, "envs": n_envs}, env_first=False)
    info = NedoBodiesInfo(sizes={"bodies": n_bodies, "body_joint_entries": 1})
    info.com.from_numpy(np.ascontiguousarray(com, dtype=np.float32))
    return bodies, info


def _set_poses(array: qd.Tensor, poses: np.ndarray) -> None:
    """Write (BODIES, 7) poses into every environment of a (BODIES, B) pose array, or (B, BODIES, 7) per environment."""
    poses = np.asarray(poses, dtype=np.float32)
    n_envs = array.shape[1]
    values = np.moveaxis(poses, 0, 1) if poses.ndim == 3 else np.repeat(poses[:, None], n_envs, axis=1)
    array.from_numpy(np.ascontiguousarray(values))


def _two_way_example(example: str, model: dict):
    """The particles of a rigid example in Genesis (its soft block or cloth, and the ground as the one collider), its
    bodies and shapes in the S3.2 structs from the recorded model, and both contact modules.
    """
    contact = NedoColliderContact(
        ke=float(model["model/shape_material_ke"][0]),
        kd=float(model["model/shape_material_kd"][0]),
        mu=float(model["model/shape_material_mu"][0]),
        margin=float(model["model/shape_margin"][0]),
    )
    options = NedoOptions(
        soft_contact_ke=float(model["model/soft_contact_ke"]),
        soft_contact_kd=float(model["model/soft_contact_kd"]),
        soft_contact_mu=float(model["model/soft_contact_mu"]),
        friction_epsilon=float(model["solver/friction_epsilon"]),
        soft_contact_gap=0.01,
        collider_contact=contact,
    )
    scene = _scene(nedo_options=options, sim_options=gs.options.SimOptions(dt=DT), show_viewer=False)
    scene.add_entity(gs.morphs.Plane())
    if example == "cloth_on_boxes":
        scene.add_entity(
            NedoClothGrid(dim_x=44, dim_y=44, cell_x=0.0125, cell_y=0.0125, pos=(-0.275, -0.275, 0.42)),
            material=NedoCloth(particle_radius=0.003),
        )
    else:
        n, dim_z, young, corner = (10, 4, 5.0e4, -0.1) if example == "box_on_soft" else (5, 5, 1.5e5, -0.05)
        scene.add_entity(
            NedoSoftGrid(
                dim_x=n, dim_y=n, dim_z=dim_z, cell_x=0.02, cell_y=0.02, cell_z=0.02, pos=(corner, corner, 0.008)
            ),
            material=NedoElastic.from_young(young, 0.3, particle_radius=0.004),
        )
    scene.build()
    # The ground is static: one step puts its pose in place
    scene.step()
    solver = scene.nedo_solver
    np.testing.assert_allclose(
        solver.nedo_info.particles.rest_pos.to_numpy(), model["model/particle_q"].numpy(), rtol=0.0, atol=1e-6
    )
    np.testing.assert_array_equal(solver.nedo_info.particles.radius.to_numpy(), model["model/particle_radius"].numpy())
    np.testing.assert_array_equal(solver.nedo_info.particles.flags.to_numpy(), model["model/particle_flags"].numpy())
    shape_body = model["model/shape_body"].numpy()
    assert shape_body[0] == -1 and (shape_body[1:] >= 0).all() and solver.n_colliders == 1

    arrays = {key: model["model/" + key].numpy() for key in SHAPE_FIELDS.values()}
    arrays["shape_transform"] = xyzw_to_wxyz_pose(arrays["shape_transform"])
    n_bodies = int(model["model/body_count"])
    bodies, bodies_info = _bodies(n_bodies, 1, model["model/body_com"].numpy())
    colliders = NedoBodyContacts(solver)
    two_way = NedoBodyShapeContacts(
        n_particles=solver.n_particles,
        n_envs=1,
        shape_type=arrays["shape_type"],
        shape_body=shape_body,
        shape_scale=arrays["shape_scale"],
        n_bodies=n_bodies,
        slots=options.body_contact_slots,
        contact_penalty=options.contact_penalty,
        after_colliders=True,
    )
    return {
        "scene": scene,
        "solver": solver,
        "options": options,
        "shapes": _shapes_info(arrays),
        "shape_body": shape_body,
        "bodies": bodies,
        "bodies_info": bodies_info,
        "colliders": colliders,
        "two_way": two_way,
    }


def _soft_record_steps(run: dict) -> list[str]:
    """The detail steps whose one detection (``pre_init``, the rigid slot) made soft records."""
    steps = sorted({key.split("/")[0] for key in run if key.startswith("step")})
    return [step for step in steps if int(run[f"{step}/detect/00_pre_init/soft/count"]) > 0]


def _transform_point(pose, point) -> np.ndarray:
    """A wxyz pose (7 numbers) applied to ``point``, in float64."""
    pose = np.asarray(pose, dtype=np.float64)
    return _rotation(pose[3:]) @ np.asarray(point, dtype=np.float64) + pose[:3]


def _place_recorded_records(env, run: dict, step: str) -> None:
    """Put the PR's records of ``step`` into the slots of both modules, sorted by particle, then shape: the ground's into
    the collider records (in the frame of its geom), the body shapes' into the body-shape records.
    """
    detect = f"{step}/detect/00_pre_init/soft/"
    particle, shape = run[detect + "particle"].numpy(), run[detect + "shape"].numpy()
    body_pos, normal = run[detect + "body_pos"].numpy(), run[detect + "normal"].numpy()
    geom_pos = env["solver"].get_colliders_pose("prev")[0].cpu().numpy()
    slots = {}
    for module, index in ((env["colliders"], "collider"), (env["two_way"], "shape")):
        slots[index] = {name: np.zeros_like(getattr(module.records, name).to_numpy()) for name in ("count", index)}
        for name in ("body_pos", "normal"):
            slots[index][name] = np.zeros_like(getattr(module.records, name).to_numpy())
    for i in np.lexsort((shape, particle)):
        p, s = particle[i], shape[i]
        index = "collider" if env["shape_body"][s] < 0 else "shape"
        arrays = slots[index]
        k = arrays["count"][p, 0]
        arrays[index][p, k, 0] = 0 if index == "collider" else s
        arrays["body_pos"][p, k, 0] = body_pos[i] - geom_pos[0] if index == "collider" else body_pos[i]
        arrays["normal"][p, k, 0] = normal[i]
        arrays["count"][p, 0] += 1
    for module, index in ((env["colliders"], "collider"), (env["two_way"], "shape")):
        for name, values in slots[index].items():
            getattr(module.records, name).from_numpy(values)


def _evaluate_both(env, pos, pos_prev, out, out_force, out_torque) -> None:
    """The collider forces, then the body-shape forces and the reaction, as a force pass runs them."""
    options, bodies = env["options"], env["bodies"]
    env["colliders"].evaluate(pos, pos_prev, out, DT)
    env["two_way"].evaluate(
        pos,
        pos_prev,
        env["solver"].nedo_info.particles,
        bodies.q,
        bodies.q_prev,
        env["bodies_info"].com,
        env["shapes"],
        out,
        out_force,
        out_torque,
        DT,
        options.friction_epsilon,
        options.soft_contact_ke,
        options.soft_contact_kd,
        options.soft_contact_mu,
    )


@pytest.mark.parametrize("example", TWO_WAY_EXAMPLES)
def test_body_shape_detection_at_the_recorded_positions_gives_newtons_records(example):
    """Detection at the recorded step-start particle positions and body poses, at every detail step with soft records:
    the colliders' and the body shapes' records together have Newton's (particle, shape) set, normals within 1e-5 and
    distances within 1e-6 m.
    """
    model, run = _recording(example)
    env = _two_way_example(example, model)
    solver, two_way, shape_body = env["solver"], env["two_way"], env["shape_body"]
    n_particles = solver.n_particles
    steps = _soft_record_steps(run)
    body_records = 0
    for step in steps:
        detect = f"{step}/detect/00_pre_init/"
        q = run[detect + "particle_q"].numpy()
        body_q = xyzw_to_wxyz_pose(run[detect + "body_q"])
        pos = _vec3_array(n_particles, 1, q[:, None])
        _set_poses(env["bodies"].q, body_q)
        env["colliders"].detect(pos)
        two_way.detect(pos, solver.nedo_info.particles, env["bodies"].q, env["shapes"], solver.nedo_state.errno, 0.01)

        # Both record sets as {(particle, shape): (world surface point, world normal)}
        geom_pos = solver.get_colliders_pose("prev")[0].cpu().numpy()
        mine = {
            (p, 0): (body_pos + geom_pos[c], normal)
            for (p, c), (body_pos, normal) in _records(env["colliders"]).items()
        }
        records = two_way.records
        count = records.count.to_numpy()[:, 0]
        shape = records.shape.to_numpy()[:, :, 0]
        body_pos = records.body_pos.to_numpy()[:, :, 0]
        normal = records.normal.to_numpy()[:, :, 0]
        for p in range(n_particles):
            for k in range(count[p]):
                s = int(shape[p, k])
                mine[(p, s)] = (_transform_point(body_q[shape_body[s]], body_pos[p, k]), normal[p, k])
        reference = {}
        for p, s, point, n in zip(
            run[detect + "soft/particle"].tolist(),
            run[detect + "soft/shape"].tolist(),
            run[detect + "soft/body_pos"].double().numpy(),
            run[detect + "soft/normal"].numpy(),
        ):
            reference[(p, s)] = (_transform_point(body_q[shape_body[s]], point) if shape_body[s] >= 0 else point, n)
        assert len(reference) == int(run[detect + "soft/count"])
        assert set(mine) == set(reference), step
        for key, (point, n) in reference.items():
            my_point, my_normal = mine[key]
            np.testing.assert_allclose(my_normal, n, rtol=0.0, atol=1e-5)
            x = q[key[0]].astype(np.float64)
            assert abs(my_normal @ (x - my_point) - n @ (x - point)) <= 1e-6
        body_records += int(count.sum())
    # The bodies get records: box_on_soft's box, cloth_on_boxes' boxes and ball, grasp's fingers
    assert body_records > 0


@pytest.mark.parametrize("example", TWO_WAY_EXAMPLES)
def test_body_shape_forces_of_the_recorded_records_match_the_pr_at_every_iterate(example):
    """Fed the PR's records, at each recorded iterate of the particles and the bodies: the particle side
    (``body_contact``, colliders and body shapes) and the reaction on the bodies (``body_contact_body_force`` /
    ``_torque``) within 1e-5 of the largest row of each term. The records detected here give the same bits.
    """
    model, run = _recording(example)
    env = _two_way_example(example, model)
    solver, bodies = env["solver"], env["bodies"]
    n_particles, n_bodies = solver.n_particles, bodies.q.shape[0]
    loaded = 0
    for step in _soft_record_steps(run):
        detect = f"{step}/detect/00_pre_init/"
        pos = _vec3_array(n_particles, 1, run[detect + "particle_q"].numpy()[:, None])
        _set_poses(bodies.q, xyzw_to_wxyz_pose(run[detect + "body_q"]))
        env["colliders"].detect(pos)
        env["two_way"].detect(pos, solver.nedo_info.particles, bodies.q, env["shapes"], solver.nedo_state.errno, 0.01)
        detected = {
            module: {name: getattr(module.records, name).to_numpy() for name in names}
            for module, names in (
                (env["colliders"], ("count", "collider", "body_pos", "normal")),
                (env["two_way"], ("count", "shape", "body_pos", "normal")),
            )
        }
        _place_recorded_records(env, run, step)
        recorded = {
            module: {name: getattr(module.records, name).to_numpy() for name in names}
            for module, names in detected.items()
        }

        pos_prev = _vec3_array(n_particles, 1, run[f"{step}/init/particle_q_prev"].numpy()[:, None])
        _set_poses(bodies.q_prev, xyzw_to_wxyz_pose(run[f"{step}/init/body_q_prev"]))
        out, out_force, out_torque = _vec3_array(n_particles, 1), _array(n_bodies, 1, 3), _array(n_bodies, 1, 3)
        for iteration in range(int(model["solver/iterations"])):
            prefix = f"{step}/it{iteration:02d}/forces/"
            pos.from_numpy(run[prefix + "particle_q"].numpy()[:, None].copy())
            _set_poses(bodies.q, xyzw_to_wxyz_pose(run[prefix + "body_q"]))
            for module, arrays in recorded.items():
                for name, values in arrays.items():
                    getattr(module.records, name).from_numpy(values)
            _evaluate_both(env, pos, pos_prev, out, out_force, out_torque)
            results = [out.to_numpy()[:, 0], out_force.to_numpy()[:, 0], out_torque.to_numpy()[:, 0]]
            for result, term in zip(results, ("body_contact", "body_contact_body_force", "body_contact_body_torque")):
                expected = run[prefix + term].numpy()
                assert np.abs(result - expected).max() <= 1e-5 * np.linalg.norm(expected, axis=-1).max(), (step, term)
            loaded += np.abs(results[1]).max() > 0.0

            for module, arrays in detected.items():
                for name, values in arrays.items():
                    getattr(module.records, name).from_numpy(values)
            _evaluate_both(env, pos, pos_prev, out, out_force, out_torque)
            for result, again in zip(results, (out, out_force, out_torque)):
                np.testing.assert_array_equal(again.to_numpy()[:, 0], result)
    # Each example has iterates where the particles push a body
    assert loaded > 0


@pytest.mark.parametrize("example", TWO_WAY_EXAMPLES)
def test_the_reaction_on_each_body_balances_the_force_of_its_records_on_the_particles(example):
    """``PR/tests:923-946`` on the recorded iterates: per body, the forces its records put on the particles and its
    reaction cancel within 1e-3 of the reaction.
    """
    model, run = _recording(example)
    env = _two_way_example(example, model)
    solver, bodies, shape_body = env["solver"], env["bodies"], env["shape_body"]
    n_particles, n_bodies = solver.n_particles, bodies.q.shape[0]
    step = _soft_record_steps(run)[-1]
    _place_recorded_records(env, run, step)
    pos = _vec3_array(n_particles, 1, run[f"{step}/it00/forces/particle_q"].numpy()[:, None])
    pos_prev = _vec3_array(n_particles, 1, run[f"{step}/init/particle_q_prev"].numpy()[:, None])
    _set_poses(bodies.q, xyzw_to_wxyz_pose(run[f"{step}/it00/forces/body_q"]))
    _set_poses(bodies.q_prev, xyzw_to_wxyz_pose(run[f"{step}/init/body_q_prev"]))
    out, out_force, out_torque = _vec3_array(n_particles, 1), _array(n_bodies, 1, 3), _array(n_bodies, 1, 3)
    _evaluate_both(env, pos, pos_prev, out, out_force, out_torque)

    records = env["two_way"].records
    count = records.count.to_numpy()[:, 0]
    shape = records.shape.to_numpy()[:, :, 0]
    force = records.force.to_numpy()[:, :, 0].astype(np.float64)
    on_particles = np.zeros((n_bodies, 3))
    for p in range(n_particles):
        for k in range(count[p]):
            on_particles[shape_body[shape[p, k]]] += force[p, k]
    reaction = out_force.to_numpy()[:, 0].astype(np.float64)
    pushed = np.linalg.norm(reaction, axis=1) > 0.0
    assert pushed.any()
    for body in np.flatnonzero(pushed):
        assert np.linalg.norm(on_particles[body] + reaction[body]) <= 1e-3 * np.linalg.norm(reaction[body])


# Shapes of the scenes built here: a static plane, and four bodies with a box (on an offset, turned shape frame), a
# capsule, a straight cylinder and a sphere. Newton's codes: PLANE 1, SPHERE 3, CAPSULE 4, CYLINDER 6, BOX 7.
SYNTHETIC_SHAPES = {
    "shape_type": np.array([1, 7, 4, 6, 3], np.int32),
    "shape_body": np.array([-1, 0, 1, 2, 3], np.int32),
    "shape_transform": np.array(
        [
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.01, -0.02, 0.005, np.cos(0.175), np.sin(0.175), 0.0, 0.0],
            [0.0, 0.0, 0.0, np.cos(0.4), 0.0, np.sin(0.4), 0.0],
            [0.0, 0.01, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        ],
        np.float32,
    ),
    "shape_scale": np.array(
        [[0.0, 0.0, 0.0], [0.05, 0.04, 0.03], [0.03, 0.05, 0.0], [0.04, 0.03, 0.0], [0.035, 0.0, 0.0]], np.float32
    ),
    "shape_collision_radius": np.array([1.0e6, 0.0707107, 0.08, 0.05, 0.035], np.float32),
    "shape_margin": np.full(5, 0.0025, np.float32),
    "shape_gap": np.full(5, 0.1, np.float32),
    "shape_material_ke": np.array([1.0e4, 2.0e3, 3.0e3, 2.5e3, 1.5e3], np.float32),
    "shape_material_kd": np.array([0.0, 1.0, 0.5, 2.0, 0.0], np.float32),
    "shape_material_mu": np.array([0.6, 0.4, 0.8, 0.5, 0.3], np.float32),
}
#: The bodies' centres of mass, off their origins, and their poses at the step start and at the iterate (wxyz).
SYNTHETIC_COM = np.array([[0.003, -0.002, 0.004], [0.0, 0.0, 0.01], [-0.005, 0.0, 0.0], [0.0, 0.0, 0.0]], np.float32)


def _synthetic_poses(turn: float, shift: float) -> np.ndarray:
    """Poses of the four bodies, apart from each other, turned by ``turn`` about an oblique axis and shifted."""
    axis = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    centres = np.array([[0.0, 0.0, 0.3], [0.3, 0.0, 0.3], [0.0, 0.3, 0.3], [0.3, 0.3, 0.3]])
    quats = [axis_angle_to_quat(np.asarray(turn + k, dtype=np.float64), axis) for k in range(4)]
    return np.array([np.concatenate((c + shift * np.array([1.0, -0.5, 0.25]), q)) for c, q in zip(centres, quats)])


def _local_sdf(shape_type: int, scale: np.ndarray, p: np.ndarray) -> tuple[float, np.ndarray]:
    """Newton's SDF and outward normal of the four body shape types in float64, for points off edges and axes."""
    if shape_type == 3:
        return np.linalg.norm(p) - scale[0], p / np.linalg.norm(p)
    if shape_type == 4:
        axial = np.clip(p[2], -scale[1], scale[1])
        v = p - np.array([0.0, 0.0, axial])
        return np.linalg.norm(v) - scale[0], v / np.linalg.norm(v)
    if shape_type == 6:
        radial, height = np.hypot(p[0], p[1]) - scale[0], abs(p[2]) - scale[1]
        if radial > height:
            return max(radial, 0.0) if height > 0 else radial, np.array([p[0], p[1], 0.0]) / np.hypot(p[0], p[1])
        return height, np.array([0.0, 0.0, np.sign(p[2])])
    q = np.abs(p) - scale
    axis = int(np.argmax(q))
    normal = np.zeros(3)
    normal[axis] = np.sign(p[axis])
    return q[axis], normal


def _synthetic_points(n_particles: int, poses: np.ndarray, rng) -> np.ndarray:
    """Points near the faces of the body shapes, 4 mm inside to 15 mm outside, off the edges of boxes and cylinders."""
    points = np.zeros((n_particles, 3))
    transform = SYNTHETIC_SHAPES["shape_transform"].astype(np.float64)
    scale = SYNTHETIC_SHAPES["shape_scale"].astype(np.float64)
    for i in range(n_particles):
        s = 1 + i % 4
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        if s in (1, 3):
            # A face of the box or the side or a cap of the cylinder, its point within 70% of the face
            local = rng.uniform(-0.7, 0.7, 3) * scale[s]
            if s == 1:
                axis = rng.integers(3)
                local[axis] = np.sign(rng.uniform(-1, 1)) * scale[s][axis]
            elif rng.uniform() < 0.5:
                local[:2] = scale[s][0] * direction[:2] / np.linalg.norm(direction[:2])
            else:
                local[:2] = 0.7 * scale[s][0] * rng.uniform(-0.7, 0.7, 2)
                local[2] = np.sign(rng.uniform(-1, 1)) * scale[s][1]
            _, normal = _local_sdf(int(SYNTHETIC_SHAPES["shape_type"][s]), scale[s], local * 1.001)
        elif s == 2:
            local = np.array([0.0, 0.0, rng.uniform(-1.5, 1.5) * scale[s][1]])
            local = local + scale[s][0] * direction
            _, normal = _local_sdf(4, scale[s], local)
        else:
            local, normal = scale[s][0] * direction, direction
        local = local + normal * rng.uniform(-0.004, 0.015)
        shape_pose = transform[s]
        body_pose = poses[SYNTHETIC_SHAPES["shape_body"][s]]
        points[i] = _transform_point(body_pose, _transform_point(shape_pose, local))
    return points


def _first_normal(mine: dict, normal: np.ndarray, n_particles: int) -> np.ndarray:
    """The world normal of each particle's first record (zero for a particle without one)."""
    out = np.zeros((n_particles, 3))
    for (p, _), k in sorted(mine.items(), reverse=True):
        out[p] = normal[p, k]
    return out


def _synthetic_scene(n_envs: int, slots: int = 8, law: str = "cubic"):
    """Particles (a cloth grid whose positions the tests set) in a scene without colliders, and the bodies and shapes of
    :data:`SYNTHETIC_SHAPES` in the S3.2 structs.
    """
    options = NedoOptions(contact_penalty=law, soft_contact_kd=5.0, soft_contact_mu=0.5, body_contact_slots=slots)
    scene = _scene(nedo_options=options, sim_options=gs.options.SimOptions(dt=DT), show_viewer=False)
    scene.add_entity(
        NedoClothGrid(dim_x=11, dim_y=9, cell_x=0.01, cell_y=0.01), material=NedoCloth(particle_radius=0.004)
    )
    scene.build()
    solver = scene.nedo_solver
    assert solver.n_colliders == 0
    bodies, bodies_info = _bodies(4, n_envs, SYNTHETIC_COM)
    contacts = NedoBodyShapeContacts(
        n_particles=solver.n_particles,
        n_envs=n_envs,
        shape_type=SYNTHETIC_SHAPES["shape_type"],
        shape_body=SYNTHETIC_SHAPES["shape_body"],
        shape_scale=SYNTHETIC_SHAPES["shape_scale"],
        n_bodies=4,
        slots=slots,
        contact_penalty=law,
        after_colliders=False,
    )
    return scene, solver, bodies, bodies_info, _shapes_info(SYNTHETIC_SHAPES), contacts


def _evaluate_synthetic(solver, bodies, bodies_info, shapes, contacts, pos, pos_prev, n_envs):
    out, out_force, out_torque = _vec3_array(solver.n_particles, n_envs), _array(4, n_envs, 3), _array(4, n_envs, 3)
    options = solver.options
    contacts.evaluate(
        pos, pos_prev, solver.nedo_info.particles, bodies.q, bodies.q_prev, bodies_info.com, shapes, out, out_force,
        out_torque, DT, options.friction_epsilon, options.soft_contact_ke, options.soft_contact_kd,
        options.soft_contact_mu,
    )  # fmt: skip
    return out, out_force, out_torque


@pytest.mark.parametrize("law", ["cubic", "quadratic"])
def test_body_shapes_that_move_and_turn_give_newtons_records_and_the_float64_forces(law):
    """A box on an offset, turned shape frame, a capsule, a straight cylinder and a sphere, each on a body with its
    centre of mass off its origin, that moves and turns over the step. Detection gives the records of Newton's SDFs in
    float64 (the static plane none, an inactive particle none); per record, the force on the particle and the torque on
    the body, and per body the reaction, equal a float64 transcription of ``body_particle_contact`` with
    ``write_body``.
    """
    scene, solver, bodies, bodies_info, shapes, contacts = _synthetic_scene(1, law=law)
    n_particles = solver.n_particles
    rng = np.random.default_rng(3)
    start, iterate_poses = _synthetic_poses(0.0, 0.0), _synthetic_poses(0.02, 0.0015)
    start_points = _synthetic_points(n_particles, start, rng)
    inactive = 7
    solver.nedo_info.particles.flags.from_numpy(
        np.where(np.arange(n_particles) == inactive, 0, solver.nedo_info.particles.flags.to_numpy()).astype(np.int32)
    )
    _set_poses(bodies.q, start)
    pos_prev = _vec3_array(n_particles, 1, start_points[:, None])
    errno = _errno(1)
    contacts.detect(pos_prev, solver.nedo_info.particles, bodies.q, shapes, errno, solver.options.soft_contact_gap)
    assert errno.to_numpy()[0] == 0

    radius = solver.nedo_info.particles.radius.to_numpy().astype(np.float64)
    reach = solver.options.soft_contact_gap + SYNTHETIC_SHAPES["shape_margin"].astype(np.float64)
    expected_set = {}
    for p in range(n_particles):
        if p == inactive:
            continue
        for s in range(1, 5):
            body_pose = start[SYNTHETIC_SHAPES["shape_body"][s]].astype(np.float64)
            shape_pose = SYNTHETIC_SHAPES["shape_transform"][s].astype(np.float64)
            # The point in the shape's frame: through the body frame, then the shape frame
            in_body = _rotation(body_pose[3:]).T @ (start_points[p] - body_pose[:3])
            local = _rotation(shape_pose[3:]).T @ (in_body - shape_pose[:3])
            d, n = _local_sdf(int(SYNTHETIC_SHAPES["shape_type"][s]), SYNTHETIC_SHAPES["shape_scale"][s], local)
            if abs(d - (reach[s] + radius[p])) < 1e-6:
                pytest.fail(f"particle {p} sits on the edge of the reach of shape {s}; change the seed")
            if d < reach[s] + radius[p]:
                world_normal = _rotation(body_pose[3:]) @ _rotation(shape_pose[3:]) @ n
                expected_set[(p, s)] = (d, world_normal)
    records = contacts.records
    count = records.count.to_numpy()[:, 0]
    shape = records.shape.to_numpy()[:, :, 0]
    body_pos = records.body_pos.to_numpy()[:, :, 0].astype(np.float64)
    normal = records.normal.to_numpy()[:, :, 0].astype(np.float64)
    mine = {(p, int(shape[p, k])): k for p in range(n_particles) for k in range(count[p])}
    assert set(mine) == set(expected_set)
    assert {s for _, s in mine} == {1, 2, 3, 4}
    for (p, s), k in mine.items():
        d, n = expected_set[(p, s)]
        np.testing.assert_allclose(normal[p, k], n, rtol=0.0, atol=1e-5)
        surface = _transform_point(start[SYNTHETIC_SHAPES["shape_body"][s]], body_pos[p, k])
        assert abs(n @ (start_points[p] - surface) - d) <= 1e-6

    # Forces at an iterate pressed into the shapes and slid, with the bodies moved and turned
    _set_poses(bodies.q_prev, start)
    _set_poses(bodies.q, iterate_poses)
    iterate = (
        start_points
        + rng.uniform(-1.0, 1.0, start_points.shape) * 2.0e-3
        - 2.0e-3 * _first_normal(mine, normal, n_particles)
    )
    pos = _vec3_array(n_particles, 1, iterate[:, None])
    out, out_force, out_torque = _evaluate_synthetic(solver, bodies, bodies_info, shapes, contacts, pos, pos_prev, 1)

    options = solver.options
    force = records.force.to_numpy()[:, :, 0]
    torque = records.torque.to_numpy()[:, :, 0]
    expected_particles = np.zeros((n_particles, 3))
    expected_force, expected_torque = np.zeros((4, 3)), np.zeros((4, 3))
    expected_records = {}
    for (p, s), k in mine.items():
        b = SYNTHETIC_SHAPES["shape_body"][s]
        material = NedoColliderContact(
            ke=float(SYNTHETIC_SHAPES["shape_material_ke"][s]),
            kd=float(SYNTHETIC_SHAPES["shape_material_kd"][s]),
            mu=float(SYNTHETIC_SHAPES["shape_material_mu"][s]),
            margin=float(SYNTHETIC_SHAPES["shape_margin"][s]),
        )
        pose, pose_prev = (
            (array[b, :3].astype(np.float64), array[b, 3:].astype(np.float64)) for array in (iterate_poses, start)
        )
        f = _reference_force(
            iterate[p],
            start_points[p],
            radius[p],
            body_pos[p, k],
            normal[p, k],
            pose,
            pose_prev,
            material,
            options,
            DT,
            law,
        )
        lever = _transform_point(iterate_poses[b], body_pos[p, k]) - _transform_point(
            iterate_poses[b], SYNTHETIC_COM[b]
        )
        expected_records[(p, k)] = (f, np.cross(lever, -f))
        expected_particles[p] += f
        expected_force[b] -= f
        expected_torque[b] += np.cross(lever, -f)
    loaded = [key for key, (f, _) in expected_records.items() if np.abs(f).max() > 0.0]
    assert len(loaded) > 20
    # float32 rounds the distance to the scale of the band: the tolerance scales with the largest record
    f_tol = 1e-4 * max(np.abs(f).max() for f, _ in expected_records.values())
    t_tol = 1e-4 * max(np.abs(t).max() for _, t in expected_records.values())
    for (p, k), (f, t) in expected_records.items():
        np.testing.assert_allclose(force[p, k], f, rtol=0.0, atol=f_tol)
        np.testing.assert_allclose(torque[p, k], t, rtol=0.0, atol=t_tol)
    np.testing.assert_allclose(out.to_numpy()[:, 0], expected_particles, rtol=0.0, atol=f_tol)
    np.testing.assert_allclose(out_force.to_numpy()[:, 0], expected_force, rtol=0.0, atol=10 * f_tol)
    np.testing.assert_allclose(out_torque.to_numpy()[:, 0], expected_torque, rtol=0.0, atol=10 * t_tol)
    assert (np.linalg.norm(expected_force, axis=1) > 0.0).all()
    scene.destroy()


def test_body_shape_records_and_forces_repeat_bit_for_bit_and_each_environment_equals_a_scene_of_its_own():
    """A rerun gives the same bits, and environment b of a batch of 4 (its own body poses and particle positions)
    gives the bits of a 1-environment batch set to it: records, particle forces, record torques, block sums and the
    reaction.
    """
    n_envs = 4
    starts = np.stack([_synthetic_poses(0.1 * b, 0.002 * b) for b in range(n_envs)])
    iterates = np.stack([_synthetic_poses(0.1 * b + 0.03, 0.002 * b + 0.001) for b in range(n_envs)])

    def run(envs):
        scene, solver, bodies, bodies_info, shapes, contacts = _synthetic_scene(len(envs))
        n_particles = solver.n_particles
        points = np.stack([_synthetic_points(n_particles, starts[b], np.random.default_rng(10 + b)) for b in envs], 1)
        moved = points + np.stack(
            [np.random.default_rng(20 + b).uniform(-3e-3, 3e-3, (n_particles, 3)) for b in envs], 1
        )
        pos_prev, pos = _vec3_array(n_particles, len(envs), points), _vec3_array(n_particles, len(envs), moved)
        _set_poses(bodies.q_prev, starts[envs])
        results = []
        for _ in range(2):
            _set_poses(bodies.q, starts[envs])
            contacts.detect(pos_prev, solver.nedo_info.particles, bodies.q, shapes, _errno(len(envs)), 0.01)
            _set_poses(bodies.q, iterates[envs])
            out, out_force, out_torque = _evaluate_synthetic(
                solver, bodies, bodies_info, shapes, contacts, pos, pos_prev, len(envs)
            )
            records = contacts.records
            # Each array with the environment as its first axis
            results.append(
                [np.moveaxis(array.to_numpy(), 1, 0) for array in (out, out_force, out_torque, records.count)]
                + [
                    np.moveaxis(getattr(records, name).to_numpy(), 2, 0)
                    for name in ("shape", "body_pos", "force", "torque")
                ]
                + [np.moveaxis(getattr(records, name).to_numpy(), 2, 0) for name in ("block_force", "block_torque")]
            )
        scene.destroy()
        for first, second in zip(*results):
            np.testing.assert_array_equal(first, second)
        return results[0]

    batch = run(list(range(n_envs)))
    assert batch[3].sum() > 0 and np.abs(batch[1]).max() > 0.0
    for env in range(n_envs):
        for batch_array, alone_array in zip(batch, run([env])):
            np.testing.assert_array_equal(batch_array[env], alone_array[0])


def test_a_particle_past_its_body_shape_slots_flags_the_overflow():
    """With one slot, a particle within reach of two body shapes keeps the first and flags
    ``NEDO_BODY_CONTACT_OVERFLOW`` in its environment, as the colliders do.
    """
    scene, solver, bodies, _, shapes, contacts = _synthetic_scene(1, slots=1)
    poses = _synthetic_poses(0.0, 0.0)
    # The sphere's body next to the box's, so that one point is within reach of both
    poses[3, :3] = poses[0, :3] + np.array([0.0, 0.0, 0.075])
    poses[0, 3:] = (1.0, 0.0, 0.0, 0.0)
    _set_poses(bodies.q, poses)
    points = np.full((solver.n_particles, 3), 5.0)
    points[0] = poses[0, :3] + np.array([0.01, -0.02, 0.005 + 0.03 + 0.004])
    errno = _errno(1)
    contacts.detect(
        _vec3_array(solver.n_particles, 1, points[:, None]), solver.nedo_info.particles, bodies.q, shapes, errno, 0.01
    )
    assert contacts.records.count.to_numpy()[:, 0].tolist() == [1] + [0] * (solver.n_particles - 1)
    assert contacts.records.shape.to_numpy()[0, 0, 0] == 1
    assert errno.to_numpy()[0] & contacts.overflow_code
    scene.destroy()


@pytest.mark.parametrize(
    ("shape_type", "shape_body", "scale", "match"),
    [
        ([1, 1], [-1, 0], [[0, 0, 0]] * 2, r"Shape 1 of NeDO body 0 has Newton type 1.*\['BOX', 'CAPSULE'"),
        ([1, 6], [-1, 0], [[0, 0, 0], [0.1, 0.1, 0.5]], r"Shape 1 of NeDO body 0 is a cylinder with a curved side"),
        ([1, 7], [-1, -1], [[0, 0, 0], [0.1, 0.1, 0.1]], r"got 2 rigid shapes and none on a NeDO body"),
    ],
    ids=["plane_on_a_body", "curved_cylinder", "no_body_shape"],
)
def test_body_shapes_the_particles_cannot_collide_with_are_refused_at_construction(
    shape_type, shape_body, scale, match
):
    with pytest.raises(gs.GenesisException, match=match):
        NedoBodyShapeContacts(
            n_particles=4,
            n_envs=1,
            shape_type=np.array(shape_type),
            shape_body=np.array(shape_body),
            shape_scale=np.array(scale, dtype=np.float32),
            n_bodies=1,
            slots=8,
            contact_penalty="cubic",
            after_colliders=False,
        )


def test_sdf_box_edge_normal_and_mesh_deep_interior_and_face_normal(tmp_path):
    """Edge points on a box get an incident face normal (not the orthogonal edge tangent), particles deep inside a
    closed mesh collider still receive negative signed distance, and particles sitting directly on a mesh face receive
    the face's outward normal (not hardcoded +Z).
    """
    from eden.engine.solvers.nedo.collision.colliders import func_sdf_box, func_triangle_closest_point

    @qd.kernel
    def _eval_box_and_tri(out_n: qd.types.ndarray(), out_pt: qd.types.ndarray()):
        _d, n = func_sdf_box(qd.Vector([0.0, 1.0, 1.0], dt=qd.f32), qd.f32(1.0), qd.f32(1.0), qd.f32(1.0))
        for k in qd.static(range(3)):
            out_n[k] = n[k]
        cp, _ = func_triangle_closest_point(
            qd.Vector([0.0, 0.0, 0.0], dt=qd.f32),
            qd.Vector([0.0, 0.0, 0.0], dt=qd.f32),
            qd.Vector([0.0, 1.0, 0.0], dt=qd.f32),
            qd.Vector([0.0, 0.5, 0.0], dt=qd.f32),
        )
        for k in qd.static(range(3)):
            out_pt[k] = cp[k]

    out_n = qd.ndarray(qd.f32, shape=(3,))
    out_pt = qd.ndarray(qd.f32, shape=(3,))
    _eval_box_and_tri(out_n, out_pt)
    n_edge = out_n.to_numpy()
    assert abs(n_edge[0]) < 1e-6 and np.isclose(np.linalg.norm(n_edge), 1.0)
    assert np.isfinite(out_pt.to_numpy()).all()

    mesh_path = tmp_path / "cube.obj"
    trimesh.creation.box(extents=(2.0, 2.0, 2.0)).export(mesh_path)
    scene = _scene(sim_options=gs.options.SimOptions(dt=DT, gravity=(0.0, 0.0, -9.81)), show_viewer=False)
    scene.add_entity(gs.morphs.Mesh(file=str(mesh_path), fixed=True, convexify=False, decimate=False))
    scene.add_entity(
        NedoClothGrid(dim_x=1, dim_y=1, cell_x=0.1, cell_y=0.1, pos=(0.0, 0.0, 2.0)),
        material=NedoCloth(particle_radius=0.005),
    )
    scene.build()
    try:
        scene.step()
        solver = scene.nedo_solver
        contacts = NedoBodyContacts(solver)
        pts = np.array(
            [
                [[0.0, 0.0, 0.0]],  # deep interior of [-1, 1]^3
                [[0.0, 0.0, -1.0]],  # exactly on -Z face
                [[0.0, 0.0, 3.0]],  # outside
                [[0.0, 0.0, 3.0]],
            ],
            dtype=np.float32,
        )
        contacts.detect(_vec3_array(4, 1, pts))
        counts = contacts.records.count.to_numpy()[:, 0]
        assert counts[0] == 1, "particle deep inside mesh collider must be detected"
        assert counts[1] == 1, "particle on -Z face must be detected"
        np.testing.assert_allclose(contacts.records.normal.to_numpy()[1, 0, 0], [0.0, 0.0, -1.0], atol=1e-5)
    finally:
        scene.destroy()


def test_welded_nedo_rigid_link_collides_with_cloth_not_child_and_fixed_joint_no_oob(tmp_path):
    """A fixed-base MJCF NedoRigidEntity's welded base link:
    1) does not self-collide with its own child link;
    2) is visible to NeDO particle collision (NedoBodyShapeContacts);
    3) a fixed child joint reads no per-DOF arrays during NedoRigidForcePass.evaluate.
    """
    from eden.engine.solvers.nedo.materials import NedoRigid
    from eden.engine.solvers.nedo.rigid.forces import NedoRigidForcePass

    mjcf = tmp_path / "welded_arm.xml"
    mjcf.write_text(
        """<mujoco model="welded_arm">
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="base" pos="0 0 0.1">
      <geom name="base_box" type="box" size="0.2 0.2 0.1"/>
      <body name="arm" pos="0 0 0.25">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <geom name="arm_box" type="box" size="0.05 0.05 0.15"/>
        <body name="tip" pos="0 0 0.2">
          <geom name="tip_box" type="box" size="0.04 0.04 0.04"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    )
    scene = _scene(show_viewer=False)
    scene.add_entity(gs.morphs.MJCF(file=str(mjcf)), material=NedoRigid(), name="robot")
    scene.add_entity(
        NedoClothGrid(dim_x=2, dim_y=2, cell_x=0.05, cell_y=0.05, pos=(-0.05, -0.05, 0.201)),
        material=NedoCloth(particle_radius=0.005),
        name="cloth",
    )
    scene.build()
    try:
        solver = scene.nedo_solver
        model = solver.rigid_model
        # Shape 0 is the welded floor plane, shape 1 is the welded base box, shape 2 is the child arm (body 0).
        # Base box (shape 1) must NOT pair with its direct child arm (shape 2).
        pairs = set(map(tuple, model.shape_contact_pairs.tolist()))
        assert (1, 2) not in pairs

        # The fixed tip's first DOF index is one past the last valid entry.
        assert model.joint_qd_start[-2] == model.joint_dof_count
        fpass = NedoRigidForcePass.from_model(
            model,
            1,
            distance_ke=solver.options.rigid_joint_linear_ke,
            distance_kd=solver.options.rigid_joint_linear_kd,
        )
        info = solver.nedo_rigid_info
        fpass.start(solver.nedo_bodies, info.bodies, info.joints, solver.nedo_info.dt, solver.nedo_info.gravity)
        fpass.evaluate(solver.nedo_bodies, info.bodies, info.joints, solver.nedo_info.dt)
        assert np.isfinite(fpass.force.to_numpy()).all()
        assert np.isfinite(fpass.torque.to_numpy()).all()

        # Particles hovering at z=0.201 right on top of the welded base box (top at z=0.2) must detect contacts
        contacts = NedoBodyShapeContacts(
            n_particles=solver.n_particles,
            n_envs=1,
            shape_type=model.shape_type,
            shape_body=model.shape_body,
            shape_scale=model.shape_scale,
            n_bodies=model.body_count,
            slots=solver.options.body_contact_slots,
            contact_penalty=solver.options.contact_penalty,
            after_colliders=False,
            shape_collider=model.shape_collider,
        )
        contacts.detect(
            solver.nedo_state.particles.pos,
            solver.nedo_info.particles,
            solver.nedo_bodies.q,
            info.shapes,
            solver.nedo_state.errno,
            solver.options.soft_contact_gap,
        )
        assert int(contacts.records.count.to_numpy().sum()) > 0
    finally:
        scene.destroy()
