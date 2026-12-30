"""Tests of the box-box contact query (``eden.engine.solvers.nedo.collision.box_box``), through the body-body contact
detection that calls it.

Oracles:

- Newton 1.8's pipeline at synthetic box-box poses (``recordings/box_box_cases/cpu-fp32.pt`` of the progress folder,
  recorded by ``tools/record_box_box_cases.py``): stacked, tilted, turned, edge on edge, deep, flush, against a static
  box, with shape transforms off the body frame (MPR's separated distance query and its raycast stay unreached: a
  search over 80,000 random box poses found none that takes them); the box-box records of the PR's examples are
  checked in ``test_rigid_pairs.py``;
- geometry: two flush boxes touch at the four corners of the smaller face at the face gap, and a deep overlap reports
  the separating-axis depth along the separating axis;
- the port itself: reruns, and one environment against the same environment in a batch.

Kernels run on the CPU in single precision with fast math off, the configuration the recordings are judged in.
"""

import numpy as np
import pytest
import torch

from eden.engine.solvers.nedo.collision.rigid_pairs import NEWTON_BOX
from eden.utils.geom import axis_angle_to_quat, quat_to_R
from tests.engine.solvers.nedo.collision.test_rigid_pairs import PROGRESS, RECORD_KEYS, Model
from tests.engine.solvers.nedo.rigid.examples import xyzw_to_wxyz_pose

pytestmark = pytest.mark.usefixtures("genesis_on_cpu_debug")

CASES = PROGRESS / "recordings" / "box_box_cases" / "cpu-fp32.pt"
#: The case kinds of ``tools/record_box_box_cases.py``, in its order.
KINDS = ("stack", "tilted", "random", "edge", "deep", "aligned", "static", "offset")


@pytest.fixture(scope="module")
def cases() -> dict:
    """The recorded cases and a model of them, detected once at the recorded poses."""
    if not CASES.is_file():
        pytest.skip(
            f"Newton's box-box cases {CASES} are missing; set NEDO_PROGRESS to the progress folder holding "
            "recordings/box_box_cases/ (recorded by tools/record_box_box_cases.py)"
        )
    data = torch.load(CASES, map_location="cpu", weights_only=True)

    def get(key):
        return data[key].numpy()

    arrays = {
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
    order = get("rigidc/canonical_order")
    reference = {key: get(f"rigidc/{key}")[order] for key in ("shape0", "shape1", *RECORD_KEYS)}
    body_q = xyzw_to_wxyz_pose(get("body_q"))
    model = Model(arrays)
    model.detect(body_q)
    return {
        "arrays": arrays,
        "model": model,
        "body_q": body_q,
        "port": model.records(),
        "reference": reference,
        "case_of_body": get("case_of_body"),
        "case_kind": get("case_kind"),
    }


def _shape_case(cases: dict) -> np.ndarray:
    """The case of every shape: its body's, or for a static box the case of the body it pairs with."""
    arrays = cases["arrays"]
    out = np.full(len(arrays["shape_type"]), -1)
    bodies = arrays["shape_body"]
    out[bodies >= 0] = cases["case_of_body"][bodies[bodies >= 0]]
    for a, b in arrays["contact_pairs"]:
        out[a] = out[a] if out[a] >= 0 else out[b]
        out[b] = out[b] if out[b] >= 0 else out[a]
    return out


@pytest.mark.parametrize("kind", KINDS)
def test_records_match_newton_at_synthetic_poses(cases, kind):
    """For every case of a kind, the records of its box pair match Newton's: the same count and order, normals and
    points within 1e-5, margins and offsets within 1e-6.
    """
    shape_case = _shape_case(cases)
    in_kind = np.flatnonzero(cases["case_kind"] == KINDS.index(kind))

    def of_kind(records):
        keep = np.isin(shape_case[records["shape0"]], in_kind)
        return {key: value[keep] for key, value in records.items()}

    port, reference = of_kind(cases["port"]), of_kind(cases["reference"])
    assert len(reference["shape0"]) > 0, f"no {kind} case touches"
    np.testing.assert_array_equal(port["shape0"], reference["shape0"])
    np.testing.assert_array_equal(port["shape1"], reference["shape1"])
    for key in RECORD_KEYS:
        tolerance = 1.0e-5 if key in ("point0", "point1", "normal") else 1.0e-6
        np.testing.assert_allclose(port[key], reference[key], rtol=0.0, atol=tolerance, err_msg=f"{kind} {key}")


# ----------------------------------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------------------------------


def _two_boxes(half_a, half_b, margin: float = 0.0025, gap: float = 0.1) -> dict[str, np.ndarray]:
    """Two free boxes, body 0 and body 1, ke 3e4, the examples' margin and Newton's default gap."""
    return {
        "shape_type": np.array([NEWTON_BOX, NEWTON_BOX]),
        "shape_body": np.array([0, 1]),
        "shape_transform": np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (2, 1)),
        "shape_scale": np.array([half_a, half_b], dtype=np.float64),
        "shape_margin": np.full(2, margin),
        "shape_gap": np.full(2, gap),
        "shape_ke": np.full(2, 3.0e4),
        "shape_kd": np.zeros(2),
        "shape_mu": np.full(2, 0.6),
        "body_com": np.zeros((2, 3)),
        "contact_pairs": np.array([[0, 1]]),
    }


@pytest.mark.parametrize("face_gap", [0.004, 0.0, -0.002])
def test_flush_boxes_touch_at_the_corners_of_the_smaller_face(face_gap):
    """A 0.08 x 0.06 x 0.04 m box centred over a wider one, faces parallel: four records at the corners of its bottom
    face, normal +z, the skeleton points a face gap apart (no effective radius for a box).
    """
    half_a, half_b = (0.1, 0.1, 0.05), (0.04, 0.03, 0.02)
    model = Model(_two_boxes(half_a, half_b))
    height = half_a[2] + half_b[2] + face_gap
    body_q = np.array([[0.2, -0.1, 0.3, 1.0, 0.0, 0.0, 0.0], [0.2, -0.1, 0.3 + height, 1.0, 0.0, 0.0, 0.0]])
    model.detect(body_q)
    records = model.records()
    assert len(records["normal"]) == 4
    np.testing.assert_allclose(records["normal"], np.tile([0.0, 0.0, 1.0], (4, 1)), atol=1.0e-6)
    # point1 is in the frame of the upper box: the corners of its bottom face
    corners = np.sort(records["point1"][:, :2], axis=0)
    np.testing.assert_allclose(np.abs(corners), np.tile(half_b[:2], (4, 1)), atol=1.0e-6)
    np.testing.assert_allclose(records["point1"][:, 2], -half_b[2], atol=1.0e-6)
    np.testing.assert_allclose(records["point0"][:, 2], half_a[2], atol=1.0e-6)
    np.testing.assert_allclose(records["margin0"], 0.0025)


def _rotation(q: np.ndarray) -> np.ndarray:
    return quat_to_R(np.asarray(q, dtype=np.float64))


def _separating_axis_depth(half_a, half_b, pose_a, pose_b) -> tuple[float, np.ndarray]:
    """The minimum overlap of two boxes over the 15 separating axes, and its axis from A toward B, in float64."""
    ra, rb = _rotation(pose_a[3:]), _rotation(pose_b[3:])
    offset = pose_b[:3] - pose_a[:3]
    axes = [ra[:, i] for i in range(3)] + [rb[:, i] for i in range(3)]
    axes += [np.cross(ra[:, i], rb[:, j]) for i in range(3) for j in range(3)]
    best, best_axis = np.inf, None
    for axis in axes:
        length = np.linalg.norm(axis)
        if length < 1.0e-9:
            continue
        axis = axis / length
        radius = np.abs(ra.T @ axis) @ half_a + np.abs(rb.T @ axis) @ half_b
        overlap = radius - abs(axis @ offset)
        if overlap < best:
            best, best_axis = overlap, axis * np.sign(axis @ offset)
    return best, best_axis


def test_deep_overlap_reports_the_separating_axis_depth():
    """Two turned boxes overlapping by centimetres: every record's normal is the minimum separating axis, and the
    deepest record's skeleton points are that depth apart against the normal.
    """
    half_a, half_b = np.array([0.1, 0.07, 0.05]), np.array([0.06, 0.05, 0.04])
    turn_a = axis_angle_to_quat(np.asarray(0.4, dtype=np.float64), np.array([0.0, 0.0, 1.0]))
    axis = np.array([1.0, 2.0, 0.5]) / np.linalg.norm([1.0, 2.0, 0.5])
    turn_b = axis_angle_to_quat(np.asarray(0.7, dtype=np.float64), axis)
    pose_a = np.concatenate([[0.1, 0.2, 0.3], turn_a])
    pose_b = np.concatenate([[0.1, 0.2, 0.3 + 0.09], turn_b])
    depth, axis_ab = _separating_axis_depth(half_a, half_b, pose_a, pose_b)
    assert depth > 0.01
    model = Model(_two_boxes(half_a, half_b))
    model.detect(np.stack([pose_a, pose_b]))
    records = model.records()
    assert len(records["normal"]) >= 1
    np.testing.assert_allclose(records["normal"], np.tile(axis_ab, (len(records["normal"]), 1)), atol=1.0e-5)
    world_a = pose_a[:3] + records["point0"] @ _rotation(pose_a[3:]).T
    world_b = pose_b[:3] + records["point1"] @ _rotation(pose_b[3:]).T
    distances = np.einsum("ij,ij->i", world_b - world_a, records["normal"])
    np.testing.assert_allclose(distances.min(), -depth, atol=1.0e-5)


# ----------------------------------------------------------------------------------------------------------------
# Determinism
# ----------------------------------------------------------------------------------------------------------------


def test_box_box_detection_is_repeatable_and_batch_independent(cases):
    """The records of environment b in a batch of 4 (the recorded poses, the upper boxes raised by 0, 4, 12 and 40 mm)
    equal those of b alone, bit for bit, and a rerun gives the same bits.
    """
    arrays, body_q = cases["arrays"], cases["body_q"]
    poses = np.repeat(body_q[:, None, :], 4, axis=1).copy()
    second = np.zeros(len(body_q), dtype=bool)
    second[1:] = cases["case_of_body"][1:] == cases["case_of_body"][:-1]
    for b, lift in enumerate((0.0, 0.004, 0.012, 0.04)):
        poses[second, b, 2] += lift

    def records(model: Model, q) -> dict[str, np.ndarray]:
        model.detect(q)
        out = {}
        for b in range(model.n_envs):
            out.update({f"{key} {b}": value for key, value in model.records(b).items()})
        return out

    batch = Model(arrays, n_envs=4)
    first = records(batch, poses)
    again = records(batch, poses)
    for key in first:
        np.testing.assert_array_equal(first[key], again[key], err_msg=key)
    assert len({len(first[f"normal {b}"]) for b in range(4)}) > 1, "the environments should differ in record count"
    single = Model(arrays, n_envs=1)
    for b in range(4):
        alone = records(single, poses[:, b])
        for key in ("shape0", "shape1", *RECORD_KEYS):
            np.testing.assert_array_equal(first[f"{key} {b}"], alone[f"{key} 0"], err_msg=f"{key} env {b}")


def test_barely_touching_tilted_boxes_never_emit_zero_normal():
    """Touching boxes with a tiny tilt (< 1e-6 rad, where MPR center-ties misses and GJK finds overlap) must never
    produce a valid contact record with a zero normal.
    """
    half = 0.5
    margin = 0.0025
    tilt = 5.0e-7
    arrays = _two_boxes((half, half, half), (half, half, half), margin=margin)
    model = Model(arrays)
    body_q = np.array(
        [
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, np.cos(tilt / 2), np.sin(tilt / 2), 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    model.detect(body_q)
    records = model.records()
    assert len(records["normal"]) >= 1
    norms = np.linalg.norm(records["normal"], axis=-1)
    assert np.all(norms > 0.99), f"expected unit normals, got {records['normal']}"
