"""Tests of the rigid objective of a NeDO step (``eden.engine.solvers.nedo.rigid.forces``).

Oracles:

- PR 8's per-phase dumps of the six rigid examples on the CPU in float32 (``recordings/<scene>/cpu-fp32-run0.pt`` of
  the progress folder, ``recordings/README-rigid.md``): the step start, each body term of the force pass at every
  recorded iterate, and the finalize, each fed the recorded inputs of its phase;
- the PR's own kernels run on those inputs on the CPU and on CUDA (``data/S3.3/pr_terms.pt`` of the progress folder,
  made by ``data/S3.3/pr_terms_on_device.py``): their difference is the PR's own spread from fused multiply-adds, the
  measure of a check under fast math;
- PR 8's reference tensors of the training code: ``nedo_distance_joint_parity.pt`` and the ``start`` entry of
  ``nedo_rigid_parity.pt``;
- PR 8's unit tests ``test_adaptive_scale``, ``test_adaptive_body_start_parity`` and
  ``test_distance_joint_force_parity`` (``tests/test_nedo.py`` 1189-1300), with the arrays their solver would build
  written directly;
- closed forms (a hinge drive and limit, a kinematic body), and the port itself: reruns, one environment against the
  same environment in a batch.

The bodies' arrays are the S3.2 structs (``NedoBodies``, ``NedoBodiesInfo``, ``NedoJointsInfo``), filled here from
Newton's arrays as ``model.pt`` holds them. Every test runs on the CPU in single precision, the configuration of the
recordings.
"""

import json
import math
import os
from pathlib import Path

import genesis as gs
import numpy as np
import pytest
import quadrants as qd
import torch

from eden.engine.solvers.nedo import NedoRigid, create_nedo_scene
from eden.engine.solvers.nedo.data import NedoBodies, NedoBodiesInfo, NedoJointsInfo
from eden.engine.solvers.nedo.rigid.forces import NedoRigidForcePass, RigidForceTerms
from eden.engine.solvers.nedo.rigid.model import (
    GEO_CAPSULE,
    GEO_SPHERE,
    JOINT_DISTANCE,
    JOINT_FREE,
    JOINT_LIMIT_NONE,
    JOINT_REVOLUTE,
)
from eden.utils.geom import transform_by_quat
from tests.engine.solvers.nedo.free_fall import NedoFreeFallStepper
from tests.engine.solvers.nedo.recorded_scenes import PR8_ROOT, RECORDINGS
from tests.engine.solvers.nedo.rigid.examples import build_rigid_example, xyzw_to_wxyz_pose, xyzw_to_wxyz_quat

RIGID_SCENES = ("box_stack", "rigid_chain", "chain_on_ground", "box_on_soft", "cloth_on_boxes", "grasp")
REFERENCE = PR8_ROOT / "newton_neural/tests/reference"
PR_TERMS = Path(os.environ.get("NEDO_PROGRESS", "<NEDO_PROGRESS unset>")) / "data/S3.3/pr_terms.pt"
GRAVITY = (0.0, 0.0, -9.81)
#: The term tolerance of spec 12.11: a max abs difference below 1e-5 of the term's largest norm.
TERM_TOLERANCE = 1.0e-5
#: ``NedoOptions``' default distance-joint gains, those of PR 8's examples (``rigid_joint_linear_ke`` / ``_kd``).
DISTANCE_KE, DISTANCE_KD = 1.0e5, 0.0


pytestmark = pytest.mark.usefixtures("genesis_on_cpu")


# ----------------------------------------------------------------------------------------------------------------
# The bodies' structs from Newton's arrays
# ----------------------------------------------------------------------------------------------------------------


def _f32(values) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=np.float32)


def _i32(values) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=np.int32)


def joint_csr(parent: np.ndarray, child: np.ndarray, body_count: int) -> tuple[np.ndarray, np.ndarray]:
    """The joint wrench slots of each body in joint order, ``2 j`` as child and ``2 j + 1`` as parent (the layout of
    ``NedoBodiesInfo.joint_ptr`` / ``joint_entry``).
    """
    ptr, entry = [0], []
    for body in range(body_count):
        for j in range(len(child)):
            if child[j] == body:
                entry.append(2 * j)
            if parent[j] == body:
                entry.append(2 * j + 1)
        ptr.append(len(entry))
    return _i32(ptr), _i32(entry)


def newton_structs(arrays: dict, n_envs: int = 1) -> tuple[NedoBodies, NedoBodiesInfo, NedoJointsInfo]:
    """The S3.2 structs of a model given by Newton's arrays under ``model.pt``'s keys (``model/<name>``,
    ``solver/<name>``); the state is left for the caller to write.
    """

    def model(name):
        return np.asarray(arrays["model/" + name])

    def solver(name, dtype=np.float32):
        key = "solver/" + name
        return np.asarray(arrays[key]) if key in arrays else np.zeros(0, dtype)

    body_count, joint_count = len(model("body_mass")), len(model("joint_type"))
    dof_count, coord_count = len(model("joint_axis")), len(model("joint_q_start")) and int(model("joint_q_start")[-1])
    row_count = len(solver("joint_material_k"))
    ptr, entry = joint_csr(model("joint_parent"), model("joint_child"), body_count)
    bodies = NedoBodies(
        sizes={"bodies": body_count, "envs": n_envs, "joint_coords": coord_count, "joint_dofs": dof_count},
        env_first=False,
    )
    info = NedoBodiesInfo(sizes={"bodies": body_count, "body_joint_entries": len(entry)})
    joints = NedoJointsInfo(sizes={"joints": joint_count, "joint_dofs": dof_count, "joint_rows": row_count})
    info.q_rest.from_numpy(_f32(model("body_q")))
    info.mass.from_numpy(_f32(model("body_mass")))
    info.inv_mass.from_numpy(_f32(model("body_inv_mass")))
    info.inv_mass_effective.from_numpy(_f32(solver("body_inv_mass_effective")))
    info.com.from_numpy(_f32(model("body_com")))
    info.inertia.from_numpy(_f32(model("body_inertia")))
    info.inv_inertia.from_numpy(_f32(model("body_inv_inertia")))
    info.inv_inertia_effective.from_numpy(_f32(solver("body_inv_inertia_effective")))
    info.flags.from_numpy(_i32(model("body_flags")))
    info.joint_ptr.from_numpy(ptr)
    if len(entry):
        info.joint_entry.from_numpy(entry)
    for name in ("type", "parent", "child", "q_start", "qd_start", "dof_dim"):
        getattr(joints, name).from_numpy(_i32(model("joint_" + name)))
    joints.enabled.from_numpy(_i32(model("joint_enabled")))
    joints.constraint_start.from_numpy(_i32(solver("joint_constraint_start", np.int32)))
    joints.constraint_dim.from_numpy(_i32(solver("joint_constraint_dim", np.int32)))
    joints.X_p.from_numpy(_f32(model("joint_X_p")))
    joints.X_c.from_numpy(_f32(model("joint_X_c")))
    joints.axis.from_numpy(_f32(model("joint_axis")))
    joints.rest_angle.from_numpy(_f32(solver("joint_rest_angle")))
    # Newton recordings have no passive terms or actuator force bounds.
    joints.passive.fill(0.0)
    joints.spring_ref.fill(0.0)
    joints.force_range.from_numpy(_f32(np.tile([-np.inf, np.inf], (dof_count, 1))))
    for name in ("target_ke", "target_kd", "limit_lower", "limit_upper", "limit_ke", "limit_kd"):
        getattr(joints, name).from_numpy(_f32(model("joint_" + name)))
    if row_count:
        joints.material_k.from_numpy(_f32(solver("joint_material_k")))
        joints.penalty_kd.from_numpy(_f32(solver("joint_penalty_kd")))
    bodies.joint_target_qd.from_numpy(per_env(model("joint_target_qd"), n_envs))
    bodies.joint_angle_prev.from_numpy(per_env(solver("joint_angle_prev"), n_envs))
    return bodies, info, joints


def rigid_pass(arrays: dict, n_envs: int = 1, **kwargs) -> NedoRigidForcePass:
    """The pass of a model given by Newton's arrays, with the distance-joint gains of ``NedoOptions``' defaults (the
    examples' ``rigid_joint_linear_ke`` / ``_kd``) unless ``kwargs`` give others.
    """
    kwargs = {"distance_ke": DISTANCE_KE, "distance_kd": DISTANCE_KD, **kwargs}
    return NedoRigidForcePass(len(arrays["model/body_mass"]), np.asarray(arrays["model/joint_type"]), n_envs, **kwargs)


def per_env(values, n_envs: int = 1) -> np.ndarray:
    """(N, ...) rows as (N, n_envs, ...): the same rows in every environment."""
    values = _f32(values)
    return np.ascontiguousarray(np.repeat(values[:, None], n_envs, axis=1))


def scalar(value: float) -> qd.Tensor:
    """A 0-d float32 array, as ``NedoInfo.dt``."""
    array = qd.tensor(qd.f32, ())
    array.from_numpy(np.array(value, dtype=np.float32))
    return array


def gravity_array(g=GRAVITY, n_envs: int = 1) -> qd.Tensor:
    """(B,) gravity in Genesis' precision, as ``NedoInfo.gravity``."""
    array = qd.tensor(qd.types.vector(3, gs.qd_float), (n_envs,))
    array.from_numpy(np.ascontiguousarray(np.repeat(np.asarray(g, dtype=np.float32)[None], n_envs, axis=0)))
    return array


def max_abs(value, expected) -> float:
    value, expected = np.asarray(value, np.float64), np.asarray(expected, np.float64)
    return float(np.abs(value - expected).max()) if expected.size else 0.0


def term_error(value, expected) -> float:
    """The largest difference over the largest norm of ``expected`` (the difference itself when that is zero)."""
    value, expected = np.asarray(value, np.float64), np.asarray(expected, np.float64)
    if not expected.size:
        return 0.0
    scale = np.linalg.norm(expected, axis=-1).max()
    difference = np.abs(value - expected).max()
    return float(difference / scale) if scale > 0 else float(difference)


# ----------------------------------------------------------------------------------------------------------------
# PR 8 on the CPU in float32 (recordings)
# ----------------------------------------------------------------------------------------------------------------

#: The checked outputs of each phase: (recording key, kind), "abs" within 1e-6 abs, "term" within the term tolerance.
PHASE_CHECKS = (
    ("init/body_inertia_q", "abs"),
    ("init/body_q", "abs"),
    ("body_inertia_body_force", "term"),
    ("body_inertia_body_torque", "term"),
    ("joint_body_force", "term"),
    ("joint_body_torque", "term"),
    ("final/body_qd_linear", "abs"),
    ("final/body_qd_angular", "abs"),
    ("final/body_adaptive_scale_next", "abs"),
)
#: Under fast math the inertia torque is judged body by body (:func:`inertia_torque_per_body`), a ratio to its tolerance.
INERTIA_PER_BODY = "body_inertia_body_torque_per_body"
#: One term of the force pass at a time, unmasked, as the PR's per-term recordings hold them.
TERM_ONLY = {
    "body_inertia": RigidForceTerms(joint=False, distance_joint=False, mask_kinematic=False),
    "joint": RigidForceTerms(inertia=False, distance_joint=False, mask_kinematic=False),
}


def _scene_recording(scene: str) -> tuple[dict, dict, float]:
    """``model.pt``, ``cpu-fp32-run0.pt`` and the step of a rigid example, or a skip naming the missing files."""
    paths = [RECORDINGS / scene / "model.pt", RECORDINGS / scene / "cpu-fp32-run0.pt"]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        pytest.skip(f"needs the PR 8 rigid recordings {missing} (task S3.0; set NEDO_PROGRESS)")
    model, run = (torch.load(path, map_location="cpu", weights_only=True) for path in paths)
    with open(RECORDINGS / scene / "cpu-fp32-run0.json") as file:
        dt = json.load(file)["dt"]
    model_np = {key: value.numpy() for key, value in model.items()}
    for pose_key in ("model/body_q", "model/joint_X_p", "model/joint_X_c", "model/shape_transform"):
        if pose_key in model_np:
            model_np[pose_key] = xyzw_to_wxyz_pose(model_np[pose_key])
    return model_np, run, dt


def phase_outputs(scene: str, structs=None, rigid=None) -> tuple[dict[str, np.ndarray], dict]:
    """The port's outputs of every phase at every detail step and iteration of a recorded example, each phase fed its
    recorded inputs, keyed as the recording. ``structs`` (bodies, bodies' info, joints' info) and ``rigid`` replace
    the ones built from ``model.pt``.
    """
    model, run, dt = _scene_recording(scene)
    bodies, info, joints = newton_structs(model) if structs is None else structs
    rigid = rigid_pass(model) if rigid is None else rigid
    step, gravity = scalar(dt), gravity_array(model["model/gravity"][0])
    out = {}
    for prefix in sorted({key.split("/")[0] + "/" for key in run if key.startswith("step")}):

        def put(array, key, *, pose: bool = False, prefix=prefix):
            v = xyzw_to_wxyz_pose(run[prefix + key]) if pose else run[prefix + key].numpy()
            array.from_numpy(per_env(v))

        put(bodies.q, "init/body_q_in", pose=True)
        put(bodies.vel, "init/body_qd_in")
        put(bodies.f, "init/body_f")
        put(bodies.q_prev, "init/body_q_prev_in", pose=True)
        put(bodies.adaptive_scale, "init/body_adaptive_scale")
        put(bodies.joint_target_q, "pre/joint_target_q")
        rigid.start(bodies, info, joints, step, gravity)
        out[prefix + "init/body_inertia_q"] = bodies.inertia_q.to_numpy()[:, 0]
        out[prefix + "init/body_q"] = bodies.q.to_numpy()[:, 0]
        # The force pass at each recorded iterate, with the step's recorded body_q_prev (rebaselined at step 1)
        put(bodies.q_prev, "init/body_q_prev", pose=True)
        put(bodies.inertia_q, "init/body_inertia_q", pose=True)
        for iteration in sorted({key.split("/")[1] for key in run if key.startswith(prefix + "it")}):
            forces = f"{prefix}{iteration}/forces/"
            bodies.q.from_numpy(per_env(xyzw_to_wxyz_pose(run[forces + "body_q"])))
            for name, terms in TERM_ONLY.items():
                rigid.evaluate(bodies, info, joints, step, terms)
                out[f"{forces}{name}_body_force"] = rigid.force.to_numpy()[:, 0]
                out[f"{forces}{name}_body_torque"] = rigid.torque.to_numpy()[:, 0]
        put(bodies.q, "final/body_q_iterate", pose=True)
        put(bodies.q_prev, "final/body_q_prev_before", pose=True)
        put(bodies.qd_start, "init/body_qd_start")
        rigid.finalize(bodies, info, step, gravity)
        out[prefix + "final/body_qd"] = bodies.vel.to_numpy()[:, 0]
        out[prefix + "final/body_adaptive_scale_next"] = bodies.adaptive_scale.to_numpy()[:, 0]
    return out, run


def term_floors(model: dict) -> dict[str, float]:
    """The absolute floor of each term's scale in a scene: the largest ``m |g|`` of its bodies for a force and the
    largest ``m |g| h`` for a torque, ``h`` a body's half extent (the largest half size of a box, a sphere's radius, a
    capsule's radius plus half height). A term whose largest norm is near zero is judged against it.
    """
    gravity = float(np.linalg.norm(model["model/gravity"][0]))
    half = np.zeros(len(model["model/body_mass"]))
    for kind, body, scale in zip(
        model["model/shape_type"], model["model/shape_body"], model["model/shape_scale"], strict=True
    ):
        if body >= 0:
            size = scale[0] + scale[1] if kind == GEO_CAPSULE else (scale[0] if kind == GEO_SPHERE else scale.max())
            half[body] = max(half[body], float(size))
    weight = model["model/body_mass"].astype(np.float64) * gravity
    return {"force": float(weight.max()), "torque": float((weight * half).max())}


def worst_errors(scene: str, structs=None, rigid=None) -> tuple[dict[str, float], dict[str, float], dict[str, dict]]:
    """Per checked output, the port's worst error against the PR's CPU recording and (when ``pr_terms.pt`` holds
    CUDA terms) the PR's own worst CUDA-vs-CPU error on the same inputs; ``structs`` and ``rigid`` as
    :func:`phase_outputs`'.

    An "abs" output is measured by its largest absolute difference. A force term is measured by its largest absolute
    difference over the larger of the term's largest norm and the scene's floor (:func:`term_floors`), so that a term
    near zero is judged against the bodies' weight rather than its own rounding. The third result holds, per output,
    the absolute difference and the scale at the worst iterate.
    """
    model, _, dt = _scene_recording(scene)
    floors = term_floors(model)
    out, run = phase_outputs(scene, structs, rigid)
    pr_terms = torch.load(PR_TERMS, weights_only=True) if PR_TERMS.is_file() else None
    port, spread, detail = {}, {}, {}

    def measure(kind, key, value, expected):
        difference = max_abs(value, expected)
        if kind == "abs":
            return difference, difference, 0.0
        norm = float(np.linalg.norm(np.asarray(expected, np.float64), axis=-1).max()) if expected.size else 0.0
        scale = max(norm, floors["torque" if key.endswith("torque") else "force"])
        return difference / scale, difference, norm

    def parts(key, value):
        """The checked parts of an output: the velocity of the finalize is judged linear and angular apart."""
        if key.endswith("final/body_qd"):
            return [("final/body_qd_linear", value[..., :3]), ("final/body_qd_angular", value[..., 3:])]
        return [(next(check for check, _ in PHASE_CHECKS if key.endswith(check)), value)]

    kinds = dict(PHASE_CHECKS)
    for key, value in out.items():
        cuda = pr_terms.get(f"{scene}/cuda/{key}") if pr_terms is not None else None
        convert = xyzw_to_wxyz_pose if key.endswith(("init/body_inertia_q", "init/body_q")) else np.asarray
        expected_parts = parts(key, convert(run[key]))
        cuda_parts = parts(key, convert(cuda)) if cuda is not None else [(None, None)] * len(expected_parts)
        for (name, part), (_, expected), (_, cuda_part) in zip(
            parts(key, value), expected_parts, cuda_parts, strict=True
        ):
            error, difference, norm = measure(kinds[name], key, part, expected)
            if error >= port.get(name, -1.0):
                port[name] = error
                detail[name] = {"abs": difference, "max_norm": norm}
            if cuda_part is not None:
                cuda_error, _, _ = measure(kinds[name], key, cuda_part, expected)
                spread[name] = max(spread.get(name, 0.0), cuda_error)
    name = "body_inertia_body_torque"
    resolution = inertia_torque_floor(model, dt)
    port[INERTIA_PER_BODY] = 0.0
    for key, value in out.items():
        if key.endswith(name):
            expected = run[key].numpy().astype(np.float64)
            error = np.abs(np.asarray(value, np.float64) - expected).max(axis=-1)
            scale = max(float(np.linalg.norm(expected, axis=-1).max()), floors["torque"])
            allowed = np.maximum(max(TERM_TOLERANCE, 2.0 * spread.get(name, 0.0)) * scale, resolution)
            ratio = error / allowed
            body = int(ratio.argmax())
            if ratio[body] >= port[INERTIA_PER_BODY]:
                port[INERTIA_PER_BODY] = float(ratio[body])
                detail[INERTIA_PER_BODY] = {
                    "body": body,
                    "abs": float(error[body]),
                    "allowed": float(allowed[body]),
                    "floor": float(resolution[body]),
                }
    return port, spread, detail


def angular_velocity_floor(dt: float) -> float:
    """The resolution of the finalize's angular velocity in float32 [rad/s]: one ulp of a unit quaternion component
    (``eps`` = 2^-23) moves the rotation of ``q q_prev^-1`` by up to ``2 eps`` rad, over ``dt``.
    """
    return 2.0 * float(np.finfo(np.float32).eps) / dt


def inertia_torque_floor(model: dict, dt: float) -> np.ndarray:
    """(B,) the float32 resolution of each body's inertia torque [N m]: ``R I (axis angle of q^-1 q*) / dt^2`` moves
    by up to ``I_b,max 2 eps / dt^2`` when a quaternion moves by one ulp (``2 eps`` rad, ``eps`` = 2^-23), ``I_b,max``
    the body's largest principal inertia.
    """
    principal = np.linalg.eigvalsh(np.asarray(model["model/body_inertia"], np.float64)).max(axis=-1)
    return principal * 2.0 * float(np.finfo(np.float32).eps) / dt**2


def phase_tolerances(spread: dict[str, float], dt: float) -> dict[str, float]:
    """The tolerance of each checked output: 1e-6 abs or the term tolerance; under fast math at least twice the PR's
    own CUDA-vs-CPU difference (``spread``, from :func:`worst_errors`), or a skip when that is not measured, and for
    the angular velocity of the finalize at least its float32 resolution (:func:`angular_velocity_floor`), which a
    contraction of the quaternion products under fast math can move by itself.
    """
    tolerance = {name: (1.0e-6 if kind == "abs" else TERM_TOLERANCE) for name, kind in PHASE_CHECKS}
    if qd.lang.impl.current_cfg().fast_math:
        if not spread:
            pytest.skip(f"under fast math the check needs the PR's CUDA terms at {PR_TERMS} (set NEDO_PROGRESS)")
        tolerance = {name: max(value, 2.0 * spread[name]) for name, value in tolerance.items()}
        tolerance["final/body_qd_angular"] = max(tolerance["final/body_qd_angular"], angular_velocity_floor(dt))
        # The lead's decision for S3.3: body by body, within max(2x the PR's spread, the body's float32 resolution)
        tolerance["body_inertia_body_torque"] = math.inf
        tolerance[INERTIA_PER_BODY] = 1.0
    else:
        tolerance[INERTIA_PER_BODY] = math.inf  # without fast math the scene-wide check above holds
    return tolerance


@pytest.mark.parametrize("scene", RIGID_SCENES)
def test_each_phase_matches_the_pr_cpu_recording(scene):
    """S3.3 acceptance: fed the recorded inputs of each phase at every detail step, the step start (``init/
    body_inertia_q``, ``init/body_q``) and the finalize (``final/body_qd``, ``final/body_adaptive_scale_next``) within
    1e-6 abs, and the inertia and joint terms of the force pass within the term tolerance, at every recorded iterate.
    The term tolerance is 1e-5 of the term's largest norm, or of the scene's floor when that is larger (the largest
    ``m |g|``, or ``m |g| h`` for a torque; :func:`term_floors`): a body at rest has an inertia torque near zero.

    Without fast math every output equals the recording bit for bit but rigid_chain's joint torque, within 1e-7 of its
    largest norm (Warp fuses the products of ``J = R_wp R_align Jr^-T``). Under fast math (the test suite's setting)
    the compiler contracts products into fused multiply-adds as CUDA does, which moves the noise-dominated values: the
    inertia torque of a body that barely turns, and the angular velocity of the finalize (rounding of a rotation of
    1e-7 rad over ``dt``). Each check then passes within twice the PR's own CUDA-vs-CPU difference on the same inputs;
    the angular velocity of the finalize, also within its float32 resolution ``2 eps / dt`` (5.7e-5 rad/s at 1/240 s),
    and the inertia torque body by body, also within its body's float32 resolution ``I_b,max 2 eps / dt^2``
    (:func:`inertia_torque_floor`), as the lead decided for S3.3. The linear velocity keeps the rule of the other
    outputs.
    """
    port, spread, detail = worst_errors(scene)
    if spread:
        # Both recordings store xyzw. The maximum component error is invariant under
        # a common permutation, so compare to the spread in the original layout.
        _, recording, _ = _scene_recording(scene)
        terms = torch.load(PR_TERMS, weights_only=True)
        for pose in ("init/body_inertia_q", "init/body_q"):
            assert spread[pose] == max(
                max_abs(terms[f"{scene}/cuda/{key}"].numpy(), value.numpy())
                for key, value in recording.items()
                if key.endswith("/" + pose)
            )
    tolerance = phase_tolerances(spread, _scene_recording(scene)[2])
    for name, value in port.items():
        assert value <= tolerance[name], (scene, name, port, spread, detail)


@pytest.mark.parametrize("scene", RIGID_SCENES)
def test_each_phase_matches_the_pr_cpu_recording_on_the_genesis_scene(scene, tmp_path):
    """The same check on the arrays the NeDO solver fills from the example rebuilt as a Genesis scene (S3.2's
    ``rigid/examples.py``), its pass built with :meth:`NedoRigidForcePass.from_model`.
    """
    _scene_recording(scene)
    built, _, _ = build_rigid_example(scene, tmp_path, stepper=NedoFreeFallStepper())
    try:
        solver = built.nedo_solver
        info = solver.nedo_rigid_info
        structs = (solver.nedo_bodies, info.bodies, info.joints)
        port, spread, detail = worst_errors(
            scene,
            structs,
            NedoRigidForcePass.from_model(
                solver.rigid_model,
                1,
                distance_ke=solver.options.rigid_joint_linear_ke,
                distance_kd=solver.options.rigid_joint_linear_kd,
            ),
        )
    finally:
        built.destroy()
    tolerance = phase_tolerances(spread, _scene_recording(scene)[2])
    for name, value in port.items():
        assert value <= tolerance[name], (scene, name, port, spread, detail)


# ----------------------------------------------------------------------------------------------------------------
# PR 8's reference tensors of the training code
# ----------------------------------------------------------------------------------------------------------------


def _reference(name: str) -> dict:
    path = REFERENCE / name
    if not path.is_file():
        pytest.skip(f"needs the reference tensors of newton-neural PR 8 at {path} (set NEDO_PR8_ROOT)")
    return torch.load(path, weights_only=True)


def _free_bodies(count: int, **overrides) -> dict:
    """Newton's arrays of ``count`` free unit bodies (FREE joints to the world, unit mass and inertia); ``overrides``
    replace any of them.
    """
    arrays = {
        "model/body_q": np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (count, 1)),
        "model/body_mass": np.ones(count),
        "model/body_inv_mass": np.ones(count),
        "model/body_com": np.zeros((count, 3)),
        "model/body_inertia": np.tile(np.eye(3), (count, 1, 1)),
        "model/body_inv_inertia": np.tile(np.eye(3), (count, 1, 1)),
        "model/body_flags": np.ones(count),
        "model/joint_type": np.full(count, JOINT_FREE),
        "model/joint_parent": np.full(count, -1),
        "model/joint_child": np.arange(count),
        "model/joint_X_p": np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (count, 1)),
        "model/joint_X_c": np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (count, 1)),
        "model/joint_q_start": np.arange(count + 1) * 7,
        "model/joint_qd_start": np.arange(count + 1) * 6,
        "model/joint_dof_dim": np.tile([3, 3], (count, 1)),
        "model/joint_enabled": np.ones(count),
        "model/joint_axis": np.zeros((6 * count, 3)),
        "model/joint_target_qd": np.zeros(6 * count),
        "model/joint_target_ke": np.zeros(6 * count),
        "model/joint_target_kd": np.zeros(6 * count),
        "model/joint_limit_lower": np.full(6 * count, -JOINT_LIMIT_NONE),
        "model/joint_limit_upper": np.full(6 * count, JOINT_LIMIT_NONE),
        "model/joint_limit_ke": np.zeros(6 * count),
        "model/joint_limit_kd": np.zeros(6 * count),
        "solver/joint_constraint_start": np.zeros(count),
        "solver/joint_constraint_dim": np.zeros(count),
        "solver/joint_rest_angle": np.zeros(6 * count),
        "solver/joint_angle_prev": np.zeros(6 * count),
    }
    arrays.update(overrides)
    arrays.setdefault("solver/body_inv_mass_effective", arrays["model/body_inv_mass"])
    arrays.setdefault("solver/body_inv_inertia_effective", arrays["model/body_inv_inertia"])
    return arrays


def _distance_forces(ref: dict, linear_kd: float, limit_upper: np.ndarray | None = None):
    """Force and torque of the reference's distance joints on each body (``_launch_distance_joint_force`` of the PR's
    test): the iterate ``body_q``, the step start ``body_q_start`` as ``q_prev``.
    """
    count = len(ref["body_q"])
    arrays = _free_bodies(
        count,
        **{
            "model/body_com": ref["body_com"].numpy(),
            "model/joint_type": ref["joint_type"].numpy(),
            "model/joint_parent": ref["joint_parent"].numpy(),
            "model/joint_child": ref["joint_child"].numpy(),
            "model/joint_X_p": xyzw_to_wxyz_pose(ref["joint_X_p"]),
            "model/joint_X_c": xyzw_to_wxyz_pose(ref["joint_X_c"]),
            "model/joint_qd_start": ref["joint_qd_start"].numpy(),
            "model/joint_limit_lower": ref["joint_limit_lower"].numpy(),
            "model/joint_limit_upper": ref["joint_limit_upper"].numpy() if limit_upper is None else limit_upper,
        },
    )
    bodies, info, joints = newton_structs(arrays)
    bodies.q.from_numpy(per_env(xyzw_to_wxyz_pose(ref["body_q"])))
    bodies.q_prev.from_numpy(per_env(xyzw_to_wxyz_pose(ref["body_q_start"])))
    rigid = rigid_pass(arrays, distance_ke=float(ref["linear_ke"]), distance_kd=linear_kd)
    rigid.evaluate(bodies, info, joints, scalar(ref["dt"]), RigidForceTerms(inertia=False, joint=False))
    return rigid.force.to_numpy()[:, 0], rigid.torque.to_numpy()[:, 0]


def test_distance_joint_matches_the_training_recording():
    """PR ``test_distance_joint_force_parity`` (``tests/test_nedo.py`` 1294-1314) and the S3.3 acceptance (1e-5 of the
    largest norm): joints to the world and between bodies, beyond the upper limit, below the lower limit and inside the
    range, with and without the damper; a negative upper limit is no upper limit.
    """
    ref = _reference("nedo_distance_joint_parity.pt")
    assert float(ref["force"][5].norm()) > 1.0e3
    assert float(ref["force"][2].norm()) == 0.0  # the joint of body 2 is inside its range
    for linear_kd, suffix in ((float(ref["linear_kd"]), ""), (0.0, "_undamped")):
        force, torque = _distance_forces(ref, linear_kd)
        assert term_error(force, ref["force" + suffix].numpy()) <= 1.0e-5
        assert term_error(torque, ref["torque" + suffix].numpy()) <= 1.0e-5
        np.testing.assert_array_equal(force[2], 0.0)
    upper = ref["joint_limit_upper"].numpy().copy()
    upper[int(ref["joint_qd_start"][5])] = -1.0
    force, torque = _distance_forces(ref, 0.0, limit_upper=upper)
    np.testing.assert_array_equal(force[5], 0.0)
    np.testing.assert_array_equal(torque[5], 0.0)
    np.testing.assert_allclose(force[4], ref["force_undamped"][4].numpy(), atol=2.0e-2)


def test_adaptive_start_matches_the_training_recording():
    """PR ``test_adaptive_body_start_parity`` (``tests/test_nedo.py`` 1226-1253): the start pose of a free body is the
    training code's, the free motion with the angular velocity, the gyroscopic torque, an external force and torque, and
    gravity times the adaptive scale; within 1e-6 (S3.3 acceptance; the PR test allows 2e-6).
    """
    ref = _reference("nedo_rigid_parity.pt")["start"]
    count = len(ref["mass"])
    inertia = ref["inertia"].numpy()
    arrays = _free_bodies(
        count,
        **{
            "model/body_mass": ref["mass"].numpy(),
            "model/body_inv_mass": 1.0 / ref["mass"].numpy(),
            "model/body_inertia": inertia,
            "model/body_inv_inertia": np.linalg.inv(inertia),
        },
    )
    bodies, info, joints = newton_structs(arrays)
    q = xyzw_to_wxyz_quat(ref["q"])
    bodies.q.from_numpy(per_env(np.concatenate([ref["com"].numpy(), q], axis=-1)))
    bodies.q_prev.from_numpy(per_env(np.concatenate([ref["com"].numpy(), q], axis=-1)))
    omega_world = transform_by_quat(ref["omega_body"].numpy().astype(np.float64), q.astype(np.float64))
    bodies.vel.from_numpy(per_env(np.concatenate([ref["velocity"].numpy(), omega_world], axis=-1)))
    bodies.f.from_numpy(per_env(ref["wrench"].numpy()))
    bodies.adaptive_scale.from_numpy(per_env(ref["gravity_weight"].numpy()))
    rigid = rigid_pass(arrays)
    rigid.start(bodies, info, joints, scalar(ref["dt"]), gravity_array(ref["gravity"].numpy()))
    start = bodies.q.to_numpy()[:, 0]
    start_q_ref = xyzw_to_wxyz_quat(ref["start_q"])
    assert max_abs(start[:, :3], ref["start_com"].numpy()) <= 1.0e-6
    sign = np.sign((start[:, 3:] * start_q_ref).sum(-1, keepdims=True))
    assert max_abs(sign * start[:, 3:], start_q_ref) <= 1.0e-6


# ----------------------------------------------------------------------------------------------------------------
# PR 8's unit tests and closed forms
# ----------------------------------------------------------------------------------------------------------------


def _step_without_iterations(rigid, bodies, info, joints, dt, gravity):
    """A NeDO step with zero iterations: the start, then the finalize on the start pose."""
    rigid.start(bodies, info, joints, dt, gravity)
    rigid.finalize(bodies, info, dt, gravity)


def test_adaptive_scale():
    """PR ``test_adaptive_scale`` (``tests/test_nedo.py`` 1189-1224), its parts that need no optimizer: a body in free
    fall keeps the scale 1 and starts the next step at ``x + dt v + dt^2 s g``; a body that did not move over a step
    gets 0, and so do a body with no gravity and a kinematic body.
    """
    dt = 1.0 / 240.0
    arrays = _free_bodies(1, **{"model/body_q": np.array([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]])})
    bodies, info, joints = newton_structs(arrays)
    pose = per_env(arrays["model/body_q"])
    bodies.q.from_numpy(pose)
    bodies.q_prev.from_numpy(pose)
    bodies.adaptive_scale.from_numpy(per_env([1.0]))
    rigid, step, gravity = rigid_pass(arrays), scalar(dt), gravity_array()
    for _ in range(3):
        _step_without_iterations(rigid, bodies, info, joints, step, gravity)
    assert float(bodies.adaptive_scale.to_numpy()[0, 0]) > 0.95
    com, vel = bodies.q.to_numpy()[0, 0, :3].copy(), bodies.vel.to_numpy()[0, 0, :3].copy()
    scale = float(bodies.adaptive_scale.to_numpy()[0, 0])
    rigid.start(bodies, info, joints, step, gravity)
    expected = com + dt * vel + dt * dt * scale * np.asarray(GRAVITY)
    assert max_abs(bodies.q.to_numpy()[0, 0, :3], expected) <= 1.0e-6

    # At rest: the iterate ends where the step started, from rest
    bodies.q.from_numpy(pose)
    bodies.q_prev.from_numpy(pose)
    bodies.qd_start.from_numpy(per_env(np.zeros((1, 6))))
    rigid.finalize(bodies, info, step, gravity)
    assert float(bodies.adaptive_scale.to_numpy()[0, 0]) == 0.0

    # No gravity, or a kinematic body: 0
    for gravity_case, inv_mass in ((gravity_array((0.0, 0.0, 0.0)), 1.0), (gravity, 0.0)):
        kinematic = _free_bodies(1, **{"solver/body_inv_mass_effective": np.array([inv_mass])})
        bodies, info, joints = newton_structs(kinematic)
        bodies.q.from_numpy(pose)
        bodies.q_prev.from_numpy(pose + np.array([0.0, 0.0, 1.0e-3, 0, 0, 0, 0], np.float32))
        bodies.adaptive_scale.from_numpy(per_env([1.0]))
        rigid_pass(kinematic).finalize(bodies, info, step, gravity_case)
        assert float(bodies.adaptive_scale.to_numpy()[0, 0]) == 0.0


def _hinge(angle: float, **dof) -> dict:
    """One body on a revolute joint about z to the world at the origin, turned by ``angle``; ``dof`` sets the drive
    and limit arrays of its DOF.
    """
    turned = [0.0, 0.0, 0.0, math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)]
    arrays = _free_bodies(
        1,
        **{
            "model/body_q": np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]),
            "model/joint_type": np.array([JOINT_REVOLUTE]),
            "model/joint_q_start": np.array([0, 1]),
            "model/joint_qd_start": np.array([0, 1]),
            "model/joint_dof_dim": np.array([[0, 1]]),
            "model/joint_axis": np.array([[0.0, 0.0, 1.0]]),
            "model/joint_target_qd": np.zeros(1),
            "model/joint_target_ke": np.array([dof.get("target_ke", 0.0)]),
            "model/joint_target_kd": np.zeros(1),
            "model/joint_limit_lower": np.array([dof.get("lower", -JOINT_LIMIT_NONE)]),
            "model/joint_limit_upper": np.array([dof.get("upper", JOINT_LIMIT_NONE)]),
            "model/joint_limit_ke": np.array([dof.get("limit_ke", 0.0)]),
            "model/joint_limit_kd": np.zeros(1),
            "solver/joint_constraint_start": np.array([0]),
            "solver/joint_constraint_dim": np.array([3]),
            "solver/joint_material_k": np.array(
                [1.0e5, 1.0e5, max(dof.get("target_ke", 0.0), dof.get("limit_ke", 0.0))]
            ),
            "solver/joint_penalty_kd": np.zeros(3),
            "solver/joint_rest_angle": np.zeros(1),
            "solver/joint_angle_prev": np.zeros(1),
        },
    )
    arrays["pose"] = per_env([turned])
    return arrays


def _hinge_torque(arrays: dict, target: float = 0.0) -> np.ndarray:
    bodies, info, joints = newton_structs(arrays)
    bodies.q.from_numpy(arrays["pose"])
    bodies.q_prev.from_numpy(arrays["pose"])
    bodies.joint_target_q.from_numpy(per_env([target]))
    rigid = rigid_pass(arrays)
    rigid.evaluate(bodies, info, joints, scalar(1.0 / 240.0), RigidForceTerms(inertia=False, mask_kinematic=False))
    np.testing.assert_allclose(rigid.force.to_numpy()[0, 0], 0.0, atol=1.0e-3)  # the anchor stays at the origin
    return rigid.torque.to_numpy()[0, 0]


def test_hinge_drive_and_limit():
    """A body turned by ``theta`` about its hinge at rest: the drive pulls it toward the target with ``target_ke
    (target - theta)``, a limit it is beyond overrides the drive with ``limit_ke (bound - theta)``, and the target is
    clamped into the limits (the legacy rule, ``NW/rk:2465-2590``). The angular row leaves the hinge axis free.
    """
    theta = 0.3
    torque = _hinge_torque(_hinge(theta))
    np.testing.assert_allclose(torque, 0.0, atol=1.0e-3)
    torque = _hinge_torque(_hinge(theta, target_ke=50.0), target=0.1)
    np.testing.assert_allclose(torque, [0.0, 0.0, 50.0 * (0.1 - theta)], rtol=1.0e-5, atol=1.0e-4)
    torque = _hinge_torque(_hinge(theta, target_ke=50.0, limit_ke=400.0, lower=-0.2, upper=0.25), target=0.1)
    np.testing.assert_allclose(torque, [0.0, 0.0, 400.0 * (0.25 - theta)], rtol=1.0e-5, atol=1.0e-4)
    torque = _hinge_torque(_hinge(0.2, target_ke=50.0, limit_ke=400.0, lower=-0.2, upper=0.25), target=0.5)
    np.testing.assert_allclose(torque, [0.0, 0.0, 50.0 * (0.25 - 0.2)], rtol=1.0e-5, atol=1.0e-4)


def test_genesis_effort_ranges_bound_slide_and_hinge_drives_but_leave_joint_stops_free(tmp_path):
    file = tmp_path / "servo.xml"
    file.write_text(
        """<mujoco><worldbody>
        <body name="slider"><joint name="x" type="slide" axis="1 0 0" limited="true" range="-.2 .2"/>
            <geom type="box" size=".05 .05 .05"/></body>
        <body name="arm" pos="0 0 1"><joint name="z" type="hinge" axis="0 0 1"/>
            <geom type="box" size=".05 .05 .05"/></body>
        </worldbody><actuator>
        <position joint="x" kp="100" forcelimited="true" forcerange="-2 1"/>
        <position joint="z" kp="100" forcelimited="true" forcerange="-3 4"/>
        </actuator></mujoco>"""
    )
    scene = create_nedo_scene(show_viewer=False)
    scene.nedo_solver.set_stepper(NedoFreeFallStepper())
    robot = scene.add_entity(gs.morphs.MJCF(file=str(file)), material=NedoRigid())
    scene.build(n_envs=3)
    try:
        solver = scene.nedo_solver
        info = solver.nedo_rigid_info
        rigid = NedoRigidForcePass.from_model(solver.rigid_model, 3, distance_ke=DISTANCE_KE, distance_kd=DISTANCE_KD)
        robot.control_dofs_position([[0.15, 0.15], [-0.15, -0.15], [0.0, 0.005]])
        # The last slider is 1 cm beyond its upper stop. Its passive restoring load
        # is 100 N regardless of the 2 N limit on the actuator's negative effort.
        solver.set_bodies_pose(pos=[0.21, 0.0, 0.0], bodies_idx=0, envs_idx=[2])
        rigid.evaluate(
            solver.nedo_bodies, info.bodies, info.joints, solver.nedo_info.dt, RigidForceTerms(inertia=False)
        )
        np.testing.assert_allclose(rigid.force.to_numpy()[0, :, 0], [1.0, -2.0, -100.0], atol=2e-4)
        np.testing.assert_allclose(rigid.torque.to_numpy()[1, :, 2], [4.0, -3.0, 0.5], atol=1e-5)
    finally:
        scene.destroy()


@pytest.mark.parametrize(
    ("spring", "spring_torque"),
    [("", -8.0), ('springref=".3"', -2.0), ('springref=".4"', 0.0)],
)
def test_passive_loads_are_independent_of_the_joint_space_servo(tmp_path, spring, spring_torque):
    file = tmp_path / "passive.xml"
    file.write_text(
        f"""<mujoco><compiler angle="radian"/><worldbody>
        <body name="slide"><joint name="x" type="slide" axis="1 0 0" stiffness="100" springref=".02" damping="10" armature="1"/>
            <geom type="box" size=".05 .05 .05"/></body>
        <body name="arm" pos="0 0 1"><joint name="z" type="hinge" ref=".3" stiffness="20" {spring}/>
            <geom type="box" size=".05 .05 .05"/></body>
        </worldbody><actuator>
        <position joint="z" kp="100" kv="5" gear="-1" forcelimited="true" forcerange="-2 1"/>
        </actuator></mujoco>"""
    )
    scene = create_nedo_scene(sim_options=gs.options.SimOptions(dt=0.01), show_viewer=False)
    scene.nedo_solver.set_stepper(NedoFreeFallStepper())
    robot = scene.add_entity(gs.morphs.MJCF(file=str(file)), material=NedoRigid())
    scene.build()
    try:
        solver = scene.nedo_solver
        info, bodies = solver.nedo_rigid_info, solver.nedo_bodies
        rigid = NedoRigidForcePass.from_model(solver.rigid_model, 1, distance_ke=DISTANCE_KE, distance_kd=DISTANCE_KD)
        robot.control_dofs_position([0.0, 0.5])
        np.testing.assert_array_equal(info.joints.target_kd.to_numpy(), [0, 5])
        solver.set_bodies_pose(pos=[0.1, 0, 0], bodies_idx=0)
        solver.set_bodies_pose(quat=[np.cos(0.05), 0, 0, np.sin(0.05)], bodies_idx=1)
        # A step from 0.10 to 0.11 m gives 1 m/s, up from 0.8 m/s.
        q = bodies.q.to_numpy()
        q[0, 0, 0] = 0.11
        bodies.q.from_numpy(q)
        velocity = np.zeros((2, 1, 6), dtype=np.float32)
        velocity[0, 0, 0] = 0.8
        bodies.qd_start.from_numpy(velocity)
        rigid.evaluate(bodies, info.bodies, info.joints, solver.nedo_info.dt, RigidForceTerms(inertia=False))
        np.testing.assert_allclose(rigid.force.to_numpy()[0, 0, 0], -9 - 10 - 20, atol=1e-4)
        # The servo at q=0.4 rad is clipped to +1 Nm. Only the spring sees springref.
        np.testing.assert_allclose(rigid.torque.to_numpy()[1, 0, 2], 1 + spring_torque, atol=1e-5)
    finally:
        scene.destroy()


def test_hinge_angle_unwraps_across_pi():
    """The step start unwraps the hinge angle against the last step's (``NW/rk:4440-4464``): a hinge at 3.0 rad that
    turns past pi reads ``2 pi - 3.0``, not ``-3.0``, and the drive sees the unwrapped angle.
    """
    arrays = _hinge(-3.0, target_ke=10.0)
    bodies, info, joints = newton_structs(arrays)
    bodies.q.from_numpy(arrays["pose"])
    bodies.q_prev.from_numpy(arrays["pose"])
    bodies.joint_angle_prev.from_numpy(per_env([3.0]))
    rigid_pass(arrays).start(bodies, info, joints, scalar(1.0 / 240.0), gravity_array())
    np.testing.assert_allclose(bodies.joint_angle_prev.to_numpy()[0, 0], 2.0 * math.pi - 3.0, atol=1.0e-5)


def test_a_kinematic_body_is_moved_only_by_its_caller():
    """A body with zero effective inverse mass keeps its pose at the start and is its own inertial target; its force
    and torque are 0 with the mask and its joints' wrenches without it; the finalize gives it the velocity of the motion
    its caller set (``PR/K:403-414``, ``NW/rk:4108-4111``, ``7407-7470``).
    """
    arrays = _hinge(0.3, target_ke=50.0)
    arrays["solver/body_inv_mass_effective"] = np.zeros(1)
    bodies, info, joints = newton_structs(arrays)
    bodies.q.from_numpy(arrays["pose"])
    bodies.q_prev.from_numpy(arrays["pose"])
    bodies.vel.from_numpy(per_env([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]))
    rigid, step = rigid_pass(arrays), scalar(1.0 / 240.0)
    rigid.start(bodies, info, joints, step, gravity_array())
    np.testing.assert_array_equal(bodies.q.to_numpy(), arrays["pose"])
    np.testing.assert_array_equal(bodies.inertia_q.to_numpy(), arrays["pose"])
    rigid.evaluate(bodies, info, joints, step)
    np.testing.assert_array_equal(rigid.force.to_numpy(), 0.0)
    np.testing.assert_array_equal(rigid.torque.to_numpy(), 0.0)
    rigid.evaluate(bodies, info, joints, step, RigidForceTerms(mask_kinematic=False))
    assert abs(float(rigid.torque.to_numpy()[0, 0, 2])) > 1.0  # the drive still acts on the joint
    moved = arrays["pose"].copy()
    moved[0, 0, 0] += 0.01
    bodies.q.from_numpy(moved)
    rigid.finalize(bodies, info, step, gravity_array())
    np.testing.assert_allclose(bodies.vel.to_numpy()[0, 0], [2.4, 0.0, 0.0, 0.0, 0.0, 0.0], rtol=1.0e-5, atol=1.0e-6)
    np.testing.assert_array_equal(bodies.q_prev.to_numpy(), moved)


# ----------------------------------------------------------------------------------------------------------------
# Determinism, batches and misuse
# ----------------------------------------------------------------------------------------------------------------


def _batch_run(scene: str, envs: list[int]) -> dict[str, np.ndarray]:
    """Every phase of grasp's or rigid_chain's step 2 (start, the force pass at the first recorded iterate, the
    finalize) on the environments ``envs`` of a batch of 4 whose environments differ: environment ``b`` has its bodies
    moved by ``b`` mm along x and turned by ``b`` mrad.
    """
    model, run, dt = _scene_recording(scene)
    prefix = "step0002/"
    n = len(envs)
    bodies, info, joints = newton_structs(model, n)
    rigid = rigid_pass(model, n)

    def batch(key):
        values = run[prefix + key].numpy().astype(np.float32)
        out = np.repeat(values[:, None], n, axis=1).copy()
        if values.shape[-1] == 7:
            for i, b in enumerate(envs):
                half = 0.5e-3 * b
                turn = np.array([0.0, 0.0, math.sin(half), math.cos(half)])
                q = values[:, 3:].astype(np.float64)
                out[:, i, 0] += 1.0e-3 * b
                out[:, i, 3:] = np.stack(
                    [
                        turn[3] * q[:, 0] + q[:, 3] * turn[0] + turn[1] * q[:, 2] - q[:, 1] * turn[2],
                        turn[3] * q[:, 1] + q[:, 3] * turn[1] + turn[2] * q[:, 0] - q[:, 2] * turn[0],
                        turn[3] * q[:, 2] + q[:, 3] * turn[2] + turn[0] * q[:, 1] - q[:, 0] * turn[1],
                        turn[3] * q[:, 3] - turn[0] * q[:, 0] - turn[1] * q[:, 1] - turn[2] * q[:, 2],
                    ],
                    axis=-1,
                )
        return np.ascontiguousarray(out)

    bodies.q.from_numpy(batch("init/body_q_in"))
    bodies.vel.from_numpy(batch("init/body_qd_in"))
    bodies.f.from_numpy(batch("init/body_f"))
    bodies.q_prev.from_numpy(batch("init/body_q_prev_in"))
    bodies.adaptive_scale.from_numpy(batch("init/body_adaptive_scale"))
    bodies.joint_target_q.from_numpy(batch("pre/joint_target_q"))
    step, gravity = scalar(dt), gravity_array(model["model/gravity"][0], n)
    rigid.start(bodies, info, joints, step, gravity)
    out = {"inertia_q": bodies.inertia_q.to_numpy(), "start": bodies.q.to_numpy()}
    bodies.q.from_numpy(batch("it00/forces/body_q"))
    rigid.evaluate(bodies, info, joints, step)
    out.update(force=rigid.force.to_numpy(), torque=rigid.torque.to_numpy())
    out.update(joint_force=rigid.buffers.joint_force.to_numpy(), joint_torque=rigid.buffers.joint_torque.to_numpy())
    rigid.finalize(bodies, info, step, gravity)
    out.update(vel=bodies.vel.to_numpy(), scale=bodies.adaptive_scale.to_numpy(), q_prev=bodies.q_prev.to_numpy())
    out.update(angle=bodies.joint_angle_prev.to_numpy())
    return out


@pytest.mark.parametrize("scene", ("rigid_chain", "grasp"))
def test_reruns_give_the_same_bits(scene):
    """Three reruns of every phase give the same bits, joint slots included."""
    first = _batch_run(scene, [0, 1, 2, 3])
    for _ in range(2):
        again = _batch_run(scene, [0, 1, 2, 3])
        for key, value in first.items():
            np.testing.assert_array_equal(again[key], value, err_msg=key)


@pytest.mark.parametrize("scene", ("rigid_chain", "grasp"))
def test_an_environment_alone_gives_its_bits_in_a_batch(scene):
    """Environment ``b`` of a batch of 4 gives the same bits whatever the other environments hold, and run alone it
    gives the bits it gives in the batch.

    Alone, the kernels are compiled for one environment, a different kernel from the batch's. Without fast math the two
    give the same bits. Under fast math the CPU compiler vectorizes the quaternion update of the step start differently
    in the two kernels, which moves one component of ``inertia_q`` and of the start pose by an ulp in some environments
    (rigid_chain, grasp: 3e-11 on a quaternion component); every other output keeps its bits.
    ``rigid/test_forces_cuda.py`` checks the GPU, where a kernel's arithmetic does not depend on the env count.
    """
    batch = _batch_run(scene, [0, 1, 2, 3])
    assert not np.array_equal(batch["force"][:, 0], batch["force"][:, 3])  # the environments do differ
    fast_math = qd.lang.impl.current_cfg().fast_math
    for b in range(4):
        same_neighbours = _batch_run(scene, [b] * 4)
        alone = _batch_run(scene, [b])
        for key, value in alone.items():  # every array here has the environment second
            np.testing.assert_array_equal(batch[key][:, b], same_neighbours[key][:, b], err_msg=f"{key}, env {b}")
            if fast_math and key in ("inertia_q", "start"):
                np.testing.assert_allclose(batch[key][:, b], value[:, 0], rtol=0.0, atol=1.0e-9, err_msg=key)
            else:
                np.testing.assert_array_equal(batch[key][:, b], value[:, 0], err_msg=f"{key}, env {b}")


def test_bad_arguments_raise_with_the_values():
    """A pass with no body, no environment or an unknown initialization refuses to build, and a contact term the pass
    has no buffer for is refused at the call, each naming the value and the fix.
    """
    gains = {"distance_ke": DISTANCE_KE, "distance_kd": DISTANCE_KD}
    with pytest.raises(ValueError, match=r"body_count=0"):
        NedoRigidForcePass(0, np.zeros(0, np.int32), 1, **gains)
    with pytest.raises(ValueError, match=r"n_envs=0"):
        NedoRigidForcePass(1, np.full(1, JOINT_FREE), 0, **gains)
    with pytest.raises(ValueError, match=r"'adaptive'.*inertia-adaptive"):
        NedoRigidForcePass(1, np.full(1, JOINT_FREE), 1, initialization="adaptive", **gains)
    arrays = _free_bodies(1)
    bodies, info, joints = newton_structs(arrays)
    rigid = rigid_pass(arrays)
    with pytest.raises(ValueError, match=r"(?s)body_contact=True.*Fix: build it with"):
        rigid.evaluate(bodies, info, joints, scalar(0.01), RigidForceTerms(body_contact=True))


def test_distance_joints_are_summed_after_the_other_joints():
    """A body with a revolute joint and a distance joint sums the revolute wrench first, the PR's order of launches:
    its total equals the sum of the two terms evaluated apart, in that order, bit for bit.
    """
    hinge = _hinge(0.3, target_ke=50.0)
    arrays = _free_bodies(
        2,
        **{
            "model/body_q": np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -0.8, 1.0, 0.0, 0.0, 0.0]]),
            "model/joint_type": np.array([JOINT_REVOLUTE, JOINT_DISTANCE]),
            "model/joint_parent": np.array([-1, 0]),
            "model/joint_q_start": np.array([0, 1, 2]),
            "model/joint_qd_start": np.array([0, 1, 2]),
            "model/joint_dof_dim": np.array([[0, 1], [1, 0]]),
            "model/joint_axis": np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]),
            "model/joint_target_qd": np.zeros(2),
            "model/joint_target_ke": np.array([50.0, 0.0]),
            "model/joint_target_kd": np.zeros(2),
            "model/joint_limit_lower": np.array([-JOINT_LIMIT_NONE, 0.0]),
            "model/joint_limit_upper": np.array([JOINT_LIMIT_NONE, 0.5]),
            "model/joint_limit_ke": np.zeros(2),
            "model/joint_limit_kd": np.zeros(2),
            "solver/joint_constraint_start": np.array([0, 3]),
            "solver/joint_constraint_dim": np.array([3, 0]),
            "solver/joint_material_k": hinge["solver/joint_material_k"],
            "solver/joint_penalty_kd": np.zeros(3),
            "solver/joint_rest_angle": np.zeros(2),
            "solver/joint_angle_prev": np.zeros(2),
        },
    )
    bodies, info, joints = newton_structs(arrays)
    pose = np.concatenate([hinge["pose"], per_env([[0.1, 0.0, -0.8, 1.0, 0.0, 0.0, 0.0]])], axis=0)
    bodies.q.from_numpy(pose)
    bodies.q_prev.from_numpy(pose)
    rigid, step = rigid_pass(arrays, distance_ke=2.0e4), scalar(1.0 / 240.0)
    totals = {}
    for name, terms in (
        ("both", RigidForceTerms(inertia=False, mask_kinematic=False)),
        ("joint", RigidForceTerms(inertia=False, distance_joint=False, mask_kinematic=False)),
        ("distance", RigidForceTerms(inertia=False, joint=False, mask_kinematic=False)),
    ):
        rigid.evaluate(bodies, info, joints, step, terms)
        totals[name] = (rigid.force.to_numpy()[0, 0], rigid.torque.to_numpy()[0, 0])
    assert np.abs(totals["distance"][0]).max() > 1.0  # the distance joint is stretched
    assert np.abs(totals["joint"][1]).max() > 1.0  # the hinge drive acts
    for part in range(2):
        np.testing.assert_array_equal(totals["both"][part], totals["joint"][part] + totals["distance"][part])


def test_contact_buffers_are_folded_after_the_joints_and_masked_once():
    """The contact buffers, which the contact modules write before the pass, are added after the joints, the soft
    contact before the body-body contact; the kinematic mask zeroes the total of a body with zero effective inverse
    mass, its contacts included.
    """
    hinge = _hinge(0.3, target_ke=50.0)
    arrays = _free_bodies(
        2,
        **{
            "model/joint_type": np.array([JOINT_REVOLUTE, JOINT_FREE]),
            "model/joint_q_start": np.array([0, 1, 8]),
            "model/joint_qd_start": np.array([0, 1, 7]),
            "model/joint_dof_dim": np.array([[0, 1], [3, 3]]),
            "model/joint_axis": np.concatenate([[[0.0, 0.0, 1.0]], np.zeros((6, 3))]),
            "model/joint_target_qd": np.zeros(7),
            "model/joint_target_ke": np.concatenate([[50.0], np.zeros(6)]),
            "model/joint_target_kd": np.zeros(7),
            "model/joint_limit_lower": np.full(7, -JOINT_LIMIT_NONE),
            "model/joint_limit_upper": np.full(7, JOINT_LIMIT_NONE),
            "model/joint_limit_ke": np.zeros(7),
            "model/joint_limit_kd": np.zeros(7),
            "solver/joint_constraint_start": np.array([0, 3]),
            "solver/joint_constraint_dim": np.array([3, 0]),
            "solver/joint_material_k": hinge["solver/joint_material_k"],
            "solver/joint_penalty_kd": np.zeros(3),
            "solver/joint_rest_angle": np.zeros(7),
            "solver/joint_angle_prev": np.zeros(7),
            "solver/body_inv_mass_effective": np.array([1.0, 0.0]),
        },
    )
    bodies, info, joints = newton_structs(arrays)
    pose = np.concatenate([hinge["pose"], per_env([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])], axis=0)
    bodies.q.from_numpy(pose)
    bodies.q_prev.from_numpy(pose)
    bodies.inertia_q.from_numpy(pose + np.array([0.0, 0.0, -1.0e-4, 0.0, 0.0, 0.0, 0.0], np.float32))
    bodies.joint_target_q.from_numpy(per_env(np.zeros(8)))
    rigid, step = rigid_pass(arrays, soft_contact=True, body_contact=True), scalar(1.0 / 240.0)
    soft = per_env([[0.5, 0.25, 2.0], [3.0, 3.0, 3.0]])
    body = per_env([[-1.0, 0.125, 4.0], [5.0, 5.0, 5.0]])
    rigid.buffers.soft_contact_force.from_numpy(soft)
    rigid.buffers.soft_contact_torque.from_numpy(2.0 * soft)
    rigid.buffers.body_contact_force.from_numpy(body)
    rigid.buffers.body_contact_torque.from_numpy(2.0 * body)
    rigid.evaluate(bodies, info, joints, step, RigidForceTerms())
    no_contact = rigid.force.to_numpy()[0, 0].copy(), rigid.torque.to_numpy()[0, 0].copy()
    assert np.abs(no_contact[0]).max() > 1.0 and np.abs(no_contact[1]).max() > 1.0  # the inertia and the drive act
    rigid.evaluate(bodies, info, joints, step)
    for i, total in enumerate((rigid.force.to_numpy(), rigid.torque.to_numpy())):
        expected = (no_contact[i] + (1 + i) * soft[0, 0]) + (1 + i) * body[0, 0]
        np.testing.assert_array_equal(total[0, 0], expected)
        np.testing.assert_array_equal(total[1, 0], 0.0)  # the kinematic body, contacts included
