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

import eden as en
from eden.engine.solvers.nedo import (
    NedoCloth,
    NedoColliderContact,
    NedoElastic,
    NedoOptions,
    create_nedo_scene,
)
from eden.engine.solvers.nedo.collision.colliders import NedoBodyContacts
from eden.engine.solvers.nedo.solver import NedoFreeFallStepper
from eden.engine.solvers.nedo.specs import NedoClothGrid, NedoSoftGrid

PROGRESS = Path(os.environ.get("NEDO_PROGRESS", "<NEDO_PROGRESS unset>"))
RECORDINGS = Path(os.environ.get("NEDO_RUN_RECORDINGS", PROGRESS / "recordings"))

#: (scene, detail step) of the recorded runs with soft contact records.
RECORDED = (("cloth_sphere", "step077"), ("tet_drop", "step065"))
DT = 1.0 / 300.0


@pytest.fixture(scope="module", autouse=True)
def genesis_on_cpu():
    """Initialize Genesis on the CPU in single precision for this module, then leave it as the suite's session fixture
    (``tests/conftest.py``) left it.

    Debug mode turns fast math off, as the recordings are judged (BRIEF, force tolerance). With fast math the moving
    box's forces differ from the PR's by up to 3e-5 of their largest row: the friction direction of a slip of a few
    eps_u amplifies the reassociated rounding of ``(bx - bx_prev) / dt * dt``.
    """
    gs.destroy()
    gs.init(backend=gs.cpu, precision="32", seed=0, debug=True, logging_level="warning", theme="raw")
    yield
    gs.destroy()
    en.init(debug=True)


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
    w, x, y, z = np.asarray(quat, dtype=np.float64) / np.linalg.norm(quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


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
    w1, v1 = pose_a[1][0], np.asarray(pose_a[1][1:])
    w2, v2 = pose_b[1][0], np.asarray(pose_b[1][1:])
    quat = (w1 * w2 - v1 @ v2, *(w1 * v2 + w2 * v1 + np.cross(v1, v2)))
    return _rotation(pose_a[1]) @ np.asarray(pose_b[0]) + np.asarray(pose_a[0]), quat


def _warp_transform_multiply(pose_a, pose_b):
    """Warp's ``transform_multiply`` in float32, for poses (position, xyzw quaternion), its operations in its order."""
    (pa, qa), (pb, qb) = ((np.asarray(p, np.float32), np.asarray(q, np.float32)) for p, q in (pose_a, pose_b))
    two = np.float32(2.0)
    c = two * qa[3] * qa[3] - np.float32(1.0)
    d = two * (qa[0] * pb[0] + qa[1] * pb[1] + qa[2] * pb[2])
    cross = np.array([qa[1] * pb[2] - qa[2] * pb[1], qa[2] * pb[0] - qa[0] * pb[2], qa[0] * pb[1] - qa[1] * pb[0]])
    pos = pb * c + qa[:3] * d + cross * qa[3] * two + pa
    ax, ay, az, aw = qa
    bx, by, bz, bw = qb
    quat = np.array(
        [
            aw * bx + bw * ax + ay * bz - by * az,
            aw * by + bw * ay + az * bx - bz * ax,
            aw * bz + bw * az + ax * by - bx * ay,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        np.float32,
    )
    return pos.astype(np.float32), quat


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
    # Newton's float32 shape poses in the world (Warp's body_q * shape_transform for the shape on the body)
    newton_pose = [(transform[s, :3], transform[s, 3:]) for s in range(6)]
    newton_pose[4] = _warp_transform_multiply((run["state/body_q"][0, :3], run["state/body_q"][0, 3:]), newton_pose[4])
    newton_pos = np.stack([np.asarray(p, np.float32) for p, _ in newton_pose])
    newton_quat = np.stack([np.asarray(q, np.float32)[[3, 0, 1, 2]] for _, q in newton_pose])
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
    scene.step()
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
        np.testing.assert_array_equal(double_array, single_array)
