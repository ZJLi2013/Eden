"""Tests of body-body contact (``eden.engine.solvers.nedo.collision.rigid_pairs``).

Oracles:

- PR 8's recorded runs of the six rigid examples (``recordings/<example>/cpu-fp32-run0.pt`` of the progress folder):
  the rigid contact records Newton's pipeline made at each detail step's start poses, the body-body contact force
  term at every iterate of that step, and the contact force export at the step's final iterate;
- the equilibrium of a box resting on the ground, where four corner loads carry its weight (``PR/tests:844-856``);
- Newton's third law between two free bodies;
- the port itself: reruns, and one environment against the same environment in a batch.

The model arrays come from the recordings' ``model.pt`` (Newton's shape and body arrays), or are written here for the
hand-built scenes, until the NeDO body entities build them from Genesis morphs (task S3.2).

Kernels run on the CPU in single precision with fast math off, the configuration the recordings are judged in.
"""

import json
import os
from pathlib import Path

import genesis as gs
import numpy as np
import pytest
import quadrants as qd
import torch

from eden.engine.solvers.nedo.collision.rigid_pairs import (
    NEWTON_BOX,
    NEWTON_CAPSULE,
    NEWTON_PLANE,
    NEWTON_SPHERE,
    NedoRigidPairs,
    RigidShapeArrays,
    collider_shape_offsets,
    rigid_pair_table,
)
from eden.utils.geom import transform_by_quat, transform_quat_by_quat
from tests.engine.solvers.nedo.rigid.examples import xyzw_to_wxyz_pose

PROGRESS = Path(os.environ.get("NEDO_PROGRESS", "<NEDO_PROGRESS unset>"))
RECORDINGS = PROGRESS / "recordings"

#: The PR's rigid examples with a collision pipeline (rigid_chain has none).
EXAMPLES = ("box_stack", "chain_on_ground", "box_on_soft", "cloth_on_boxes", "grasp")
#: ``SolverNeDO``'s default ``friction_epsilon`` [m/s], which every example keeps.
FRICTION_EPSILON = 1.0e-2
RECORD_KEYS = ("point0", "point1", "offset0", "offset1", "normal", "margin0", "margin1")


pytestmark = pytest.mark.usefixtures("genesis_on_cpu_debug")


# ----------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------


def _tensor(dtype, shape, values=None) -> qd.Tensor:
    array = qd.tensor(dtype, shape=shape, backend=qd.Backend.NDARRAY if gs.use_ndarray else qd.Backend.FIELD)
    if values is not None:
        array.from_numpy(np.ascontiguousarray(values, dtype=np.int32 if dtype == qd.i32 else np.float32))
    return array


VEC3 = qd.types.vector(3, qd.f32)
TF = qd.types.vector(7, qd.f32)
WRENCH = qd.types.vector(6, qd.f32)


class Model:
    """Newton's shape and body arrays of a model on the device, its pair table and its body-body contacts."""

    def __init__(self, arrays: dict[str, np.ndarray], n_envs: int = 1):
        self.arrays = arrays
        self.body_count = len(arrays["body_com"])
        self.n_envs = n_envs
        shape_count = len(arrays["shape_type"])
        rows = max(self.body_count, 1)
        self.shapes = RigidShapeArrays(
            shape_body=_tensor(qd.i32, (shape_count,), arrays["shape_body"]),
            shape_transform=_tensor(TF, (shape_count,), arrays["shape_transform"]),
            shape_scale=_tensor(VEC3, (shape_count,), arrays["shape_scale"]),
            shape_margin=_tensor(qd.f32, (shape_count,), arrays["shape_margin"]),
            shape_gap=_tensor(qd.f32, (shape_count,), arrays["shape_gap"]),
            shape_ke=_tensor(qd.f32, (shape_count,), arrays["shape_ke"]),
            shape_kd=_tensor(qd.f32, (shape_count,), arrays["shape_kd"]),
            shape_mu=_tensor(qd.f32, (shape_count,), arrays["shape_mu"]),
            body_com=_tensor(VEC3, (rows,), arrays["body_com"] if self.body_count else np.zeros((1, 3))),
            **(
                {
                    "shape_collider": _tensor(qd.i32, (shape_count,), arrays["shape_collider"]),
                    "shape_collider_offset": _tensor(TF, (shape_count,), arrays["shape_collider_offset"]),
                }
                if "shape_collider" in arrays
                else {}
            ),
        )
        self.table = rigid_pair_table(
            arrays["shape_type"], arrays["shape_body"], arrays["contact_pairs"], self.body_count
        )
        self.pairs = NedoRigidPairs(self.table, self.body_count, n_envs, colliders="shape_collider" in arrays)
        self.body_q = _tensor(TF, (rows, n_envs))
        self.body_q_prev = _tensor(TF, (rows, n_envs))
        self.force = _tensor(VEC3, (rows, n_envs))
        self.torque = _tensor(VEC3, (rows, n_envs))
        self.export_rows = _tensor(WRENCH, (max(self.table.slot_count, 1), n_envs))

    def set_poses(self, body_q: np.ndarray, body_q_prev: np.ndarray | None = None) -> None:
        """Pose every environment: ``body_q`` (B, 7) for all of them, or (B, n_envs, 7)."""
        shape = (self.body_count, self.n_envs, 7)
        self.body_q.from_numpy(np.ascontiguousarray(np.broadcast_to(_per_env(body_q), shape), dtype=np.float32))
        prev = body_q if body_q_prev is None else body_q_prev
        self.body_q_prev.from_numpy(np.ascontiguousarray(np.broadcast_to(_per_env(prev), shape), dtype=np.float32))

    def detect(self, body_q: np.ndarray, collider_pos=None, collider_quat=None) -> None:
        """Detect at ``body_q`` and, for a model with collider shapes, the collider poses (C, n_envs, 3 / 4 wxyz)."""
        self.set_poses(body_q)
        if collider_pos is None:
            self.pairs.detect(self.body_q, self.shapes)
        else:
            pos = _tensor(VEC3, collider_pos.shape[:2], collider_pos)
            quat = _tensor(qd.types.vector(4, qd.f32), collider_quat.shape[:2], collider_quat)
            self.pairs.detect(self.body_q, self.shapes, pos, quat)

    def evaluate(self, body_q, body_q_prev, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Each body's contact force and torque (B, n_envs, 3) at the iterate ``body_q``."""
        self.set_poses(body_q, body_q_prev)
        self.pairs.evaluate(self.body_q, self.body_q_prev, self.shapes, dt, FRICTION_EPSILON, self.force, self.torque)
        return self.force.to_numpy()[: self.body_count], self.torque.to_numpy()[: self.body_count]

    def export(self, body_q, body_q_prev, dt: float) -> np.ndarray:
        self.set_poses(body_q, body_q_prev)
        self.pairs.export(self.body_q, self.body_q_prev, self.shapes, dt, FRICTION_EPSILON, self.export_rows)
        return self.export_rows.to_numpy()

    def records(self, i_b: int = 0) -> dict[str, np.ndarray]:
        """The records of environment ``i_b`` in row order, with their two shapes."""
        contacts = self.pairs.contacts
        count = int(contacts.count.to_numpy()[i_b])
        slots = contacts.slot_of_row.to_numpy()[:count, i_b]
        records = {key: getattr(contacts, key).to_numpy()[slots, i_b] for key in RECORD_KEYS}
        records["shape0"] = self.table.shape_a[self.table.slot_pair[slots]]
        records["shape1"] = self.table.shape_b[self.table.slot_pair[slots]]
        return records

    def load_records(self, recorded: dict[str, np.ndarray], i_b: int = 0) -> None:
        """Put recorded records into the slots of their pairs, in their order, as detection would have."""
        contacts, table = self.pairs.contacts, self.table
        columns = {key: getattr(contacts, key).to_numpy() for key in (*RECORD_KEYS, "valid", "slot_of_row", "row")}
        count = contacts.count.to_numpy()
        columns["valid"][:, i_b] = 0
        columns["row"][:, i_b] = -1
        pair_index = {(int(a), int(b)): p for p, (a, b) in enumerate(zip(table.shape_a, table.shape_b))}
        used = {}
        slots = []
        for r, pair in enumerate(zip(recorded["shape0"].tolist(), recorded["shape1"].tolist())):
            p = pair_index[pair]
            slot = int(table.slot_start[p]) + used.get(p, 0)
            used[p] = used.get(p, 0) + 1
            assert slot < table.slot_start[p + 1], f"pair {pair} has more records than slots"
            for key in RECORD_KEYS:
                columns[key][slot, i_b] = recorded[key][r]
            columns["valid"][slot, i_b] = 1
            slots.append(slot)
        slots.sort()
        for row, slot in enumerate(slots):
            columns["row"][slot, i_b] = row
            columns["slot_of_row"][row, i_b] = slot
        count[i_b] = len(slots)
        for key, values in columns.items():
            getattr(contacts, key).from_numpy(np.ascontiguousarray(values))
        contacts.count.from_numpy(count)


def _per_env(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    return q[:, None, :] if q.ndim == 2 else q


def _recording(example: str) -> tuple[dict, dict, float]:
    folder = RECORDINGS / example
    paths = [folder / "model.pt", folder / "cpu-fp32-run0.pt"]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        pytest.skip(
            f"PR 8 recordings {missing} are missing; set NEDO_PROGRESS to the progress folder holding "
            "recordings/<example>/ (recorded by tools/record_pr8_rigid.py)"
        )
    model, run = (torch.load(path, map_location="cpu", weights_only=True) for path in paths)
    dt = json.loads((folder / "cpu-fp32-run0.json").read_text())["dt"]
    return model, run, dt


def _recorded_arrays(model: dict) -> dict[str, np.ndarray]:
    def get(key):
        return model[key].numpy()

    return {
        "shape_type": get("model/shape_type"),
        "shape_body": get("model/shape_body"),
        "shape_transform": xyzw_to_wxyz_pose(get("model/shape_transform")),
        "shape_scale": get("model/shape_scale"),
        "shape_margin": get("model/shape_margin"),
        "shape_gap": get("model/shape_gap"),
        "shape_ke": get("model/shape_material_ke"),
        "shape_kd": get("model/shape_material_kd"),
        "shape_mu": get("model/shape_material_mu"),
        "body_com": get("model/body_com"),
        "contact_pairs": get("model/shape_contact_pairs"),
    }


def _detections(run: dict) -> list[str]:
    return sorted({key.rsplit("/rigidc/", 1)[0] for key in run if "/rigidc/" in key})


def _recorded_records(run: dict, detection: str) -> dict[str, np.ndarray]:
    """The records of a detection in canonical order: by (shape0, shape1), then in the order the CPU wrote them."""
    order = run[f"{detection}/rigidc/canonical_order"].numpy()
    return {key: run[f"{detection}/rigidc/{key}"].numpy()[order] for key in ("shape0", "shape1", *RECORD_KEYS)}


def _box_arrays(height: float, ground: bool = True, mu: float = 0.6) -> dict[str, np.ndarray]:
    """``_box_model`` of ``PR/tests:177-186``: a free 0.12 x 0.12 x 0.1 m box (density 1000) above the ground plane,
    ke 3e4, margin 2.5 mm, Newton's default gap 0.1 m.
    """
    shapes = [(NEWTON_PLANE, -1, (0.0, 0.0, 0.0))] if ground else []
    shapes.append((NEWTON_BOX, 0, (0.06, 0.06, 0.05)))
    n = len(shapes)
    return {
        "shape_type": np.array([s[0] for s in shapes]),
        "shape_body": np.array([s[1] for s in shapes]),
        "shape_transform": np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (n, 1)),
        "shape_scale": np.array([s[2] for s in shapes]),
        "shape_margin": np.full(n, 0.0025),
        "shape_gap": np.full(n, 0.1),
        "shape_ke": np.full(n, 3.0e4),
        "shape_kd": np.zeros(n),
        "shape_mu": np.full(n, mu),
        "body_com": np.zeros((1, 3)),
        "contact_pairs": np.array([[0, 1]]) if ground else np.zeros((0, 2)),
        "body_q": np.array([[0.0, 0.0, height, 1.0, 0.0, 0.0, 0.0]]),
    }


def _assert_term_close(port: np.ndarray, reference: np.ndarray, what: str) -> float:
    """Spec 12.11's term tolerance: max abs difference below 1e-5 of the term's max norm. Returns the ratio."""
    scale = float(np.linalg.norm(reference, axis=-1).max())
    error = float(np.abs(port - reference).max())
    assert error <= 1.0e-5 * scale or error == 0.0, f"{what}: max abs error {error:.3e} over max norm {scale:.3e}"
    return error / scale if scale > 0.0 else 0.0


# ----------------------------------------------------------------------------------------------------------------
# Against the recordings
# ----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("example", EXAMPLES)
def test_records_match_newton_at_recorded_poses(example):
    """At each detail step's start poses, every shape pair, box-box included, gets Newton's record count, normals and
    points within 1e-5, margins and offsets within 1e-6.
    """
    model_pt, run, _dt = _recording(example)
    model = Model(_recorded_arrays(model_pt))
    for detection in _detections(run):
        model.detect(xyzw_to_wxyz_pose(run[f"{detection}/body_q"]))
        port = model.records()
        reference = _recorded_records(run, detection)
        np.testing.assert_array_equal(port["shape0"], reference["shape0"], err_msg=detection)
        np.testing.assert_array_equal(port["shape1"], reference["shape1"], err_msg=detection)
        for key in RECORD_KEYS:
            tolerance = 1.0e-5 if key in ("point0", "point1", "normal") else 1.0e-6
            np.testing.assert_allclose(
                port[key], reference[key], rtol=0.0, atol=tolerance, err_msg=f"{detection} {key}"
            )


@pytest.mark.parametrize("example", EXAMPLES)
def test_force_of_recorded_records_matches_pr(example):
    """Fed the recorded records, the body-body contact force and torque of every body at every recorded iterate are
    within the term tolerance of ``body_body_contact_body_{force,torque}``.
    """
    model_pt, run, dt = _recording(example)
    model = Model(_recorded_arrays(model_pt))
    for detection in _detections(run):
        step = detection.split("/")[0]
        model.load_records(_recorded_records(run, detection))
        body_q_prev = xyzw_to_wxyz_pose(run[f"{step}/init/body_q_prev"])
        iterations = sorted({key.split("/")[1] for key in run if key.startswith(f"{step}/it")})
        for it in iterations:
            prefix = f"{step}/{it}/forces"
            force, torque = model.evaluate(xyzw_to_wxyz_pose(run[f"{prefix}/body_q"]), body_q_prev, dt)
            _assert_term_close(force[:, 0], run[f"{prefix}/body_body_contact_body_force"].numpy(), f"{prefix} force")
            _assert_term_close(torque[:, 0], run[f"{prefix}/body_body_contact_body_torque"].numpy(), f"{prefix} torque")


@pytest.mark.parametrize("example", EXAMPLES)
def test_export_of_recorded_records_matches_pr(example):
    """Fed the recorded records, the export at the step's final iterate gives the PR's rigid rows of ``contact_f``,
    record by record, and zero rows past the record count.
    """
    model_pt, run, dt = _recording(example)
    model = Model(_recorded_arrays(model_pt))
    for detection in _detections(run):
        step = detection.split("/")[0]
        model.load_records(_recorded_records(run, detection))
        rows = model.export(
            xyzw_to_wxyz_pose(run[f"{step}/final/body_q_iterate"]),
            xyzw_to_wxyz_pose(run[f"{step}/final/body_q_prev_before"]),
            dt,
        )
        count = int(run[f"{detection}/rigidc/count"])
        order = run[f"{detection}/rigidc/canonical_order"].numpy()
        reference = run[f"{step}/final/contact_f"].numpy()[order]
        _assert_term_close(rows[:count, 0, :3], reference[:, :3], f"{step} export force")
        _assert_term_close(rows[:count, 0, 3:], reference[:, 3:], f"{step} export torque")
        assert not rows[count:].any()


# ----------------------------------------------------------------------------------------------------------------
# Hand-built scenes
# ----------------------------------------------------------------------------------------------------------------


def test_resting_box_carries_its_weight_on_four_corners():
    """At ``PR/tests:844-856``'s rest height ``0.05 + 2 margin - m g / (4 k)``, the four corner records of a free box
    on the ground push it up with its weight, with no net torque, and the export rows, signed by which side the box
    is on, sum to the same weight (``PR/tests:948-966``).
    """
    mass, ke, margin, dt = 0.12 * 0.12 * 0.1 * 1000.0, 3.0e4, 0.0025, 1.0 / 240.0
    height = 0.05 + 2.0 * margin - mass * 9.81 / (4.0 * ke)
    arrays = _box_arrays(height)
    model = Model(arrays)
    model.detect(arrays["body_q"])
    records = model.records()
    assert len(records["normal"]) == 4
    np.testing.assert_allclose(records["normal"], np.tile([0.0, 0.0, 1.0], (4, 1)), atol=0.0)
    force, torque = model.evaluate(arrays["body_q"], arrays["body_q"], dt)
    np.testing.assert_allclose(force[0, 0], [0.0, 0.0, mass * 9.81], rtol=1.0e-4, atol=1.0e-5)
    np.testing.assert_allclose(torque[0, 0], 0.0, atol=1.0e-5)
    rows = model.export(arrays["body_q"], arrays["body_q"], dt)
    # a row holds the force on the body of shape a, the static plane here
    box_is_first = arrays["shape_body"][records["shape0"]] >= 0
    sign = np.where(box_is_first, 1.0, -1.0)
    np.testing.assert_allclose((sign * rows[:4, 0, 2]).sum(), mass * 9.81, rtol=1.0e-4)
    assert not rows[4:].any()


def _two_body_arrays() -> dict[str, np.ndarray]:
    """A free sphere (body 0) resting into a free tilted box (body 1), and a free capsule (body 2) crossing a fourth
    free capsule (body 3), all within each other's margins, the bodies off their centres of mass.
    """
    tilt = np.array([np.cos(0.2), np.sin(0.2), 0.0, 0.0])
    return {
        "shape_type": np.array([NEWTON_SPHERE, NEWTON_BOX, NEWTON_CAPSULE, NEWTON_CAPSULE]),
        "shape_body": np.array([0, 1, 2, 3]),
        "shape_transform": np.array(
            [
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.01, 0.0, 0.0, *tilt],
                [0.0, 0.0, 0.0, np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0],
                [0.0, 0.0, 0.0, np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0],
            ]
        ),
        "shape_scale": np.array([[0.05, 0.0, 0.0], [0.1, 0.08, 0.06], [0.03, 0.1, 0.0], [0.03, 0.1, 0.0]]),
        "shape_margin": np.full(4, 0.0025),
        "shape_gap": np.full(4, 0.1),
        "shape_ke": np.array([1.0e4, 3.0e4, 2.0e4, 1.0e4]),
        "shape_kd": np.array([0.0, 20.0, 10.0, 0.0]),
        "shape_mu": np.array([0.6, 0.4, 0.8, 0.5]),
        "body_com": np.array([[0.0, 0.01, 0.0], [0.02, 0.0, -0.01], [0.0, 0.0, 0.01], [0.01, 0.0, 0.0]]),
        "contact_pairs": np.array([[0, 1], [2, 3]]),
    }


def _two_body_poses() -> tuple[np.ndarray, np.ndarray]:
    body_q = np.array(
        [
            [0.0, 0.0, 0.11, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 0.02, 0.058, np.cos(0.15), 0.0, 0.0, np.sin(0.15)],
        ]
    )
    # every body moved its own way since the step start, so damping and friction act
    moved = np.array([[0.002, -0.001, 0.003], [-0.001, 0.002, 0.0], [-0.002, 0.001, 0.002], [0.001, 0.0, -0.001]])
    body_q_prev = body_q.copy()
    body_q_prev[:, :3] -= moved
    return body_q, body_q_prev


@pytest.mark.parametrize("friction", [True, False])
def test_contact_forces_are_equal_and_opposite(friction):
    """Between two free bodies the forces cancel; without friction the moments about the world origin cancel too, the
    wrench on each body being taken about its own centre of mass (friction acts at the surface anchors, which sit a
    penetration apart, so it leaves a moment of that lever). The export row is the wrench on the body of shape a.
    """
    arrays = _two_body_arrays()
    if not friction:
        arrays["shape_mu"] = np.zeros(4)
    model = Model(arrays)
    body_q, body_q_prev = _two_body_poses()
    model.detect(body_q)
    records = model.records()
    np.testing.assert_array_equal(records["shape0"], [0, 2])
    dt = 1.0 / 240.0
    force32, torque32 = model.evaluate(body_q, body_q_prev, dt)
    force, torque = force32[:, 0].astype(np.float64), torque32[:, 0].astype(np.float64)
    com_world = body_q[:, :3] + transform_by_quat(arrays["body_com"], body_q[:, 3:])
    for b0, b1 in ((0, 1), (2, 3)):
        scale = np.linalg.norm(force[b0])
        assert scale > 1.0
        np.testing.assert_allclose(force[b0] + force[b1], 0.0, atol=1.0e-6 * scale)
        if not friction:
            moment = torque[b0] + np.cross(com_world[b0], force[b0]) + torque[b1] + np.cross(com_world[b1], force[b1])
            np.testing.assert_allclose(moment, 0.0, atol=1.0e-5 * scale)
    rows = model.export(body_q, body_q_prev, dt)
    np.testing.assert_allclose(rows[:2, 0, :3], force32[[0, 2], 0], rtol=1.0e-6)
    np.testing.assert_allclose(rows[:2, 0, 3:], torque32[[0, 2], 0], rtol=1.0e-6)


def _box_on_fixed_box(collider: bool) -> dict[str, np.ndarray]:
    """A free 0.1 m cube (body 0) on a fixed 0.4 x 0.4 x 0.1 m box (static, at the world origin), and a free sphere
    (body 1) on the ground plane (static), as fixed RigidSolver geoms are: collider 0 the box, collider 1 the plane.
    """
    arrays = {
        "shape_type": np.array([NEWTON_PLANE, NEWTON_BOX, NEWTON_BOX, NEWTON_SPHERE]),
        "shape_body": np.array([-1, -1, 0, 1]),
        "shape_transform": np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (4, 1)),
        "shape_scale": np.array([[0.0, 0.0, 0.0], [0.2, 0.2, 0.05], [0.05, 0.05, 0.05], [0.04, 0.0, 0.0]]),
        "shape_margin": np.full(4, 0.0025),
        "shape_gap": np.full(4, 0.1),
        "shape_ke": np.full(4, 3.0e4),
        "shape_kd": np.zeros(4),
        "shape_mu": np.full(4, 0.6),
        "body_com": np.zeros((2, 3)),
        "contact_pairs": np.array([[0, 2], [0, 3], [1, 2], [1, 3]]),
    }
    if collider:
        arrays["shape_collider"] = np.array([1, 0, -1, -1])
        arrays["shape_collider_offset"] = collider_shape_offsets(
            arrays["shape_collider"], arrays["shape_transform"], np.zeros((2, 3)), np.tile([1.0, 0.0, 0.0, 0.0], (2, 1))
        )
    return arrays


def test_fixed_geoms_follow_their_collider_pose_in_each_environment():
    """Static shapes that are colliders take the collider poses of each environment at detection: raising the fixed
    box by 1 cm and tilting the ground in environment 1 only moves environment 1's records, which then equal those of
    a model whose static transforms hold the moved poses; environments 0 and 2 keep the records at the built poses.
    """
    body_q = np.array([[0.03, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0], [0.6, 0.0, 0.04, 1.0, 0.0, 0.0, 0.0]])
    collider_pos = np.zeros((2, 3, 3))
    collider_quat = np.tile([1.0, 0.0, 0.0, 0.0], (2, 3, 1))
    collider_pos[0, 1, 2] = 0.01
    tilt = 0.02
    collider_quat[1, 1] = [np.cos(tilt / 2), np.sin(tilt / 2), 0.0, 0.0]
    model = Model(_box_on_fixed_box(collider=True), n_envs=3)
    model.detect(body_q, collider_pos, collider_quat)
    built = Model(_box_on_fixed_box(collider=False))
    built.detect(body_q)
    moved_arrays = _box_on_fixed_box(collider=False)
    moved_arrays["shape_transform"][1, 2] = 0.01
    moved_arrays["shape_transform"][0, 3:] = [np.cos(tilt / 2), np.sin(tilt / 2), 0.0, 0.0]
    moved = Model(moved_arrays)
    moved.detect(body_q)
    for b, reference in ((0, built), (1, moved), (2, built)):
        records, expected = model.records(b), reference.records()
        assert len(expected["shape0"]) >= 5
        for key in ("shape0", "shape1", *RECORD_KEYS):
            np.testing.assert_array_equal(records[key], expected[key], err_msg=f"{key} env {b}")
    assert not np.array_equal(built.records()["point0"], moved.records()["point0"])


def test_collider_offsets_recover_the_built_shape_pose():
    """A box collider's offset is the exact identity; a plane whose normal is the geom's +y gets the rotation that
    turns +z onto it, so that the geom pose times the offset gives back the built shape transform.
    """
    turn = np.array([np.cos(np.pi / 4), -np.sin(np.pi / 4), 0.0, 0.0])  # +z onto +y, wxyz
    geom_quat = np.array([np.cos(0.15), 0.0, 0.0, np.sin(0.15)])  # wxyz, 0.3 rad about z
    geom_pos = np.array([0.5, -0.2, 0.1])
    shape_transform = np.array(
        [
            [*geom_pos, *transform_quat_by_quat(turn, geom_quat)],
            [*geom_pos, *geom_quat],
            [0.0, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0],
        ]
    ).astype(np.float32)
    offsets = collider_shape_offsets(
        np.array([0, 1, -1]), shape_transform, np.stack([geom_pos, geom_pos]), np.stack([geom_quat, geom_quat])
    )
    np.testing.assert_allclose(offsets[0], [0.0, 0.0, 0.0, *turn], atol=1e-6)
    np.testing.assert_array_equal(offsets[1:], np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (2, 1)))


def test_detect_without_collider_poses_names_what_is_missing():
    model = Model(_box_on_fixed_box(collider=True))
    model.set_poses(np.array([[0.03, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0], [0.6, 0.0, 0.04, 1.0, 0.0, 0.0, 0.0]]))
    with pytest.raises(ValueError, match=r"colliders=True.*missing: collider_pos, collider_quat.*pos_prev / quat_prev"):
        model.pairs.detect(model.body_q, model.shapes)


def test_unsupported_pair_is_refused_with_the_shapes_named():
    arrays = _two_body_arrays()
    arrays["contact_pairs"] = np.array([[0, 1], [0, 2]])
    with pytest.raises(ValueError, match=r"Shapes 0 \(SPHERE\) and 2 \(CAPSULE\).*SPHERE-CAPSULE.*PLANE-BOX"):
        rigid_pair_table(arrays["shape_type"], arrays["shape_body"], arrays["contact_pairs"], 4)


# ----------------------------------------------------------------------------------------------------------------
# Determinism
# ----------------------------------------------------------------------------------------------------------------


def test_detection_and_force_are_repeatable_and_batch_independent():
    """Detection, force and export of environment b in a batch of 4 equal those of b alone, bit for bit, and a rerun
    gives the same bits.
    """
    model_pt, run, dt = _recording("chain_on_ground")
    arrays = _recorded_arrays(model_pt)
    steps = [detection.split("/")[0] for detection in _detections(run)][-4:]
    poses = np.stack([xyzw_to_wxyz_pose(run[f"{step}/detect/00_pre_init/body_q"]) for step in steps], axis=1)
    iterates = np.stack([xyzw_to_wxyz_pose(run[f"{step}/it05/forces/body_q"]) for step in steps], axis=1)
    prev = np.stack([xyzw_to_wxyz_pose(run[f"{step}/init/body_q_prev"]) for step in steps], axis=1)

    def outputs(model: Model, q, iterate, q_prev):
        model.detect(q)
        force, torque = model.evaluate(iterate, q_prev, dt)
        rows = model.export(iterate, q_prev, dt)
        out = {"force": force, "torque": torque, "rows": rows}
        for b in range(model.n_envs):
            out.update({f"{key} {b}": value for key, value in model.records(b).items()})
        return out

    batch = Model(arrays, n_envs=4)
    first = outputs(batch, poses, iterates, prev)
    again = outputs(batch, poses, iterates, prev)
    for key in first:
        np.testing.assert_array_equal(first[key], again[key], err_msg=key)
    assert len({len(first[f"normal {b}"]) for b in range(4)}) > 1, "the environments should differ in record count"
    single = Model(arrays, n_envs=1)
    for b in range(4):
        alone = outputs(single, poses[:, b], iterates[:, b], prev[:, b])
        for key in ("force", "torque", "rows"):
            np.testing.assert_array_equal(first[key][:, b], alone[key][:, 0], err_msg=f"{key} env {b}")
        for key in ("shape0", "shape1", *RECORD_KEYS):
            np.testing.assert_array_equal(first[f"{key} {b}"], alone[f"{key} 0"], err_msg=f"{key} env {b}")


def _capsule_pair(half1, half2, radius=0.1, *, margin=0.0025, gap=0.01) -> Model:
    return Model(
        {
            "shape_type": np.full(2, NEWTON_CAPSULE),
            "shape_body": np.arange(2),
            "shape_transform": np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (2, 1)),
            "shape_scale": np.array([[radius, half1, 0.0], [radius, half2, 0.0]]),
            "shape_margin": np.full(2, margin),
            "shape_gap": np.full(2, gap),
            "shape_ke": np.full(2, 3e4),
            "shape_kd": np.full(2, 10.0),
            "shape_mu": np.full(2, 0.5),
            "body_com": np.zeros((2, 3)),
            "contact_pairs": np.array([[0, 1]]),
        }
    )


@pytest.mark.parametrize("z", [0.0, 0.3])
def test_shallow_capsule_crossing_has_an_interior_contact(z):
    # The axes are 1.9 mm apart at the crossing. The radii sum to 2 mm, but the
    # separation at both ends of the overlap exceeds 2 mm.
    model = _capsule_pair(1.0, 1.0, radius=0.001, margin=0.0, gap=0.0)
    angle = 0.0009
    pose = np.array(
        [[0, 0, 0, 1, 0, 0, 0], [0.0019, 0, z, np.cos(angle / 2), np.sin(angle / 2), 0, 0]], dtype=np.float32
    )
    model.detect(pose)
    np.testing.assert_allclose(model.records()["point0"], [[0.0, 0.0, z]], atol=1e-6)
    force, _ = model.evaluate(pose, pose, 1.0 / 300.0)
    np.testing.assert_allclose(force[:, 0, 0], [-3.0, 3.0], atol=1e-4)


@pytest.mark.parametrize(("half", "count"), [(0.0, 1), (1e-9, 1), (0.0005, 2)])
def test_plane_capsule_counts_distinct_endpoints_once(half, count):
    arrays = _box_arrays(0.099)
    arrays["shape_type"][1] = NEWTON_CAPSULE
    arrays["shape_scale"][1] = [0.1, half, 0.0]
    arrays["shape_margin"].fill(0)
    model = Model(arrays)
    q = arrays["body_q"]
    model.detect(q)
    assert len(model.records()["normal"]) == count
    force, _ = model.evaluate(q, q, 1.0 / 300.0)
    np.testing.assert_allclose(force[0, 0, 2], 30.0 * count, atol=2e-4)


def test_capsules_with_coincident_endpoints_have_one_load():
    model = _capsule_pair(1e-9, 1e-9, margin=0.0)
    pose = np.array([[0, 0, 0.5, 1, 0, 0, 0], [0.199, 0, 0.5, 1, 0, 0, 0]], dtype=np.float32)
    model.detect(pose)
    assert len(model.records()["normal"]) == 1
    force, _ = model.evaluate(pose, pose, 1 / 300)
    np.testing.assert_allclose(force[:, 0, 0], [-30, 30], atol=2e-4)


def test_skew_capsule_contact_clamps_to_the_segment_endpoint():
    # The closest approach of the infinite lines is beyond capsule 1's top end.
    model = _capsule_pair(0.5, 0.3)
    c = np.sqrt(0.5)
    model.detect(np.array([[0, 0, 0, 1, 0, 0, 0], [0.1, 0.1, 0.6, c, c, 0, 0]]))
    contact = model.records()
    np.testing.assert_allclose(contact["point0"], [[0, 0, 0.5]], atol=1e-6)
    np.testing.assert_allclose(contact["normal"], [[c, 0, c]], atol=1e-6)


def test_parallel_and_degenerate_capsule_capsule_contacts():
    """Parallel unequal-length capsules detect penetration, staggered parallel capsules get the lateral normal on
    slot 1, and zero-length capsules (half=0) produce valid finite contacts without NaN.
    """
    # 1. Unequal-length penetrating parallel capsules
    m1 = _capsule_pair(1.0, 0.1)
    m1.detect(np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.15, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    r1 = m1.records()
    assert len(r1["normal"]) >= 1
    np.testing.assert_allclose(r1["normal"], np.broadcast_to([1.0, 0.0, 0.0], r1["normal"].shape), atol=1e-5)

    # 2. Staggered parallel capsules: both endpoints on the overlapping z in [0, 0.1] have lateral normal (1, 0, 0)
    m2 = _capsule_pair(0.5, 0.55)
    m2.detect(np.array([[0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0], [0.15, 0.0, -0.45, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    r2 = m2.records()
    assert len(r2["normal"]) == 2
    np.testing.assert_allclose(r2["normal"], np.broadcast_to([1.0, 0.0, 0.0], r2["normal"].shape), atol=1e-5)

    # The same side contact survives float32 rounding of unequal half-lengths and a common rotation.
    parallel = _capsule_pair(0.3, 0.12)
    for angle in (0.0, 0.2):
        quat = [np.cos(angle / 2), np.sin(angle / 2), 0.0, 0.0]
        offset = [0.15, -0.32 * np.sin(angle), 0.32 * np.cos(angle)]
        parallel.detect(np.array([[0.0, 0.0, 0.0, *quat], [*offset, *quat]], dtype=np.float32))
        records = parallel.records()
        np.testing.assert_allclose(records["normal"], [[1.0, 0.0, 0.0]] * 2, atol=1e-5)
        np.testing.assert_allclose(np.sort(records["point0"][:, 2]), [0.2, 0.3], atol=1e-6)

    # Short perpendicular segments still have just one closest pair, at their midpoints.
    short = _capsule_pair(1.0e-4, 1.0e-4, radius=5.0e-5)
    c = np.sqrt(0.5)
    short.detect(np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [9.0e-5, 0.0, 0.0, c, c, 0.0, 0.0]]))
    np.testing.assert_allclose(short.records()["normal"], [[1.0, 0.0, 0.0]], atol=1e-5)

    # 3. Zero-length capsule (half2 == 0): no 0/0 NaN
    m3 = _capsule_pair(0.5, 0.0)
    m3.detect(np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.15, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    r3 = m3.records()
    assert len(r3["normal"]) == 1
    assert np.isfinite(r3["normal"]).all()
    np.testing.assert_allclose(r3["normal"][0], [1.0, 0.0, 0.0], atol=1e-5)
