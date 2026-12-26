"""Run π0.5 (``droid_jointpos``) closed loop on Eden's RoboLab tasks with RoboLab's policy cameras, and log the loop.

Matches RoboLab's ``Pi0DroidJointposClient``: the left over-shoulder and wrist cameras at 1280x720 (poses from
``robolab/variations/camera.py`` and ``robolab/robots/droid.py``), 15-row joint-position chunks executed in full, at
RoboLab's 15 Hz (sim dt 1/120, decimation 8). Each episode ends on the task's ``success`` term or its time limit.
The cameras are drawn on the GPU by HIPRT_Render's Genesis frontend (``instinct_render`` on ``PYTHONPATH``).

Writes ``<out>/<Task>/`` with ``steps.jsonl`` (per control step: commanded and measured joints and gripper),
``requests.jsonl`` (per request: step, state, image hashes, returned chunk), ``frames.jsonl`` (per rendered frame: the
control step it observes, camera, hash), ``frames/`` (the policy's 224x224 inputs at every request) and
``episode.json`` (termination and timing).

Usage::

    python tools/robolab_closed_loop.py --task robolab_bananas_out_of_bin --out runs/cl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import time

import numpy as np
import torch

# RoboLab TiledCameraCfg pinhole: horizontal / vertical aperture 5.376 / 3.024 mm.
_V_APERTURE = 3.024
# (pos, quat wxyz, focal length mm), OpenGL camera convention (looks along -z, +y up), as Genesis cameras use.
_OVER_SHOULDER_LEFT = ((0.05, 0.57, 0.66), (-0.393, -0.195, 0.399, 0.805), 2.1)
_WRIST = ((0.011, -0.031, -0.074), (-0.420, 0.570, 0.576, -0.409), 2.8)
# Columns: RoboLab's Robotiq ``base_link`` axes in Eden's gripper ``base`` frame. Isaac's fingers point along +x, Eden's
# along +z, 45 deg apart about that axis; from the two links' world orientations at the home pose (RoboLab ``ee_pose``
# (0.708, 0, 0.706, 0) vs Eden (0, 0.924, -0.383, 0)).
_S = math.sqrt(0.5)
_ISAAC_TO_EDEN_BASE = np.array([[0.0, -_S, _S], [0.0, -_S, -_S], [1.0, 0.0, 0.0]])


def _vfov(focal: float) -> float:
    return math.degrees(2 * math.atan(_V_APERTURE / 2 / focal))


def _rotation(q) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _rotate(q, v):
    return _rotation(q) @ np.asarray(v, dtype=np.float64)


def _quat(r: np.ndarray) -> tuple[float, float, float, float]:
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(r).as_quat()
    return (float(w), float(x), float(y), float(z))


def robolab_cameras(wrist_link: str):
    from eden.options.camera import CameraOptions, CamerasOptions

    pos, quat, focal = _OVER_SHOULDER_LEFT
    q = np.asarray(quat) / np.linalg.norm(quat)
    exterior = CameraOptions(
        cam_pos=pos,
        cam_lookat=tuple(np.asarray(pos) + _rotate(q, (0, 0, -1))),
        cam_up=tuple(_rotate(q, (0, 1, 0))),
        cam_fov=_vfov(focal),
        cam_resolution=(1280, 720),
    )
    pos, quat, focal = _WRIST
    m = _ISAAC_TO_EDEN_BASE
    r = m @ _rotation(np.asarray(quat) / np.linalg.norm(quat))
    wrist = CameraOptions(
        attach_entity_name="gripper",
        attach_link_name=wrist_link,
        attach_offset=tuple(m @ np.asarray(pos)),
        attach_quat=_quat(r),
        cam_fov=_vfov(focal),
        cam_resolution=(1280, 720),
    )
    return CamerasOptions(exterior=exterior, wrist=wrist)


def _hash(a) -> str:
    a = a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a)
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:12]


def _list(t) -> list:
    return np.round(np.asarray(t.detach().cpu() if isinstance(t, torch.Tensor) else t, dtype=np.float64), 5).tolist()


_SETUP = "droid_jointpos"


_HIPRT_STATS = {"frames": 0, "render_s": 0.0, "devices": set()}
# The control step whose observation is being rendered (0 at reset, s + 1 after the step-s action), and one
# {"step", "camera", "hash"} row per rendered frame.
_STEP = [0]
_FRAME_LOG: list[dict] = []


def route_cameras_to_hiprt(env):
    """Draw every Eden camera with HIPRT_Render's Genesis frontend instead of Genesis' rasterizer.

    One renderer is bound to the built scene and shared by the cameras (same resolution, fov set per call); each raw
    render pass traces the camera's current Genesis pose. Genesis 1.7 refreshes vgeom poses on read, so the frontend's
    ``update_vgeoms`` call (absent in 1.7) has nothing to do.
    """
    from eden.entities.camera import Camera
    from instinct_render.genesis import HiprtRenderer

    cams = list(env.cameras.values())
    names = {id(c): key for key, c in env.cameras.items()}
    res = {tuple(c._cam.res) for c in cams}
    assert len(res) == 1, f"one shared HIPRT renderer needs one resolution, got {res}"
    first = cams[0]._cam
    renderer = HiprtRenderer(eye=first.pos, lookat=first.lookat, up=first.up, fovy_deg=first.fov, resolution=res.pop())
    solver = type(env.scene.sim.rigid_solver)
    if not hasattr(solver, "update_vgeoms"):
        solver.update_vgeoms = lambda self: None
    renderer.bind(env.scene)

    def _render(self, rgb=True, depth=False, segmentation=False, colorize_seg=False, normal=False):
        assert not (depth or segmentation or normal), "the HIPRT route draws RGB only"
        cam = self._cam
        if cam._attached_link is not None:
            cam.move_to_attach()
        renderer.fovy_deg = float(cam.fov)
        t = time.time()
        image = renderer.render_views([(cam.pos, cam.lookat, cam.up)])[0]
        _HIPRT_STATS["render_s"] += time.time() - t
        _HIPRT_STATS["frames"] += 1
        _HIPRT_STATS["devices"].add(str(image.device))
        rgb = (image * 255).round_().to(torch.uint8)
        _FRAME_LOG.append({"step": _STEP[0], "camera": names[id(self)], "hash": _hash(rgb)})
        return rgb, None, None, None

    Camera._render = _render
    return renderer


def build_env(task: str, wrist_link: str):
    import eden as en
    import genesis as gs

    from eden.envs.base import env_class_for_config
    from eden.extensions.policies.pi.policy import PiPolicy
    from eden.options.managers.actions import ActionManagerOptions
    from eden.options.managers.observations import ObservationManagerOptions
    from eden.tasks import TASK_REGISTRY

    en.init(backend=gs.gpu)
    setup = _SETUP
    cfg = TASK_REGISTRY.build(task)
    cfg.env_options = cfg.env_options.model_copy(update={"sim_dt": 1 / 120, "decimation": 8, "sim_substeps": 9})
    cfg.cameras_options = robolab_cameras(wrist_link)
    cfg.observation_options = ObservationManagerOptions(
        **PiPolicy.observation_options(
            policy_setup=setup, camera_name="exterior", wrist_camera_name="wrist", gripper_entity_name="gripper"
        )
    )
    cfg.action_options = ActionManagerOptions(**PiPolicy.action_options(policy_setup=setup, gripper_entity_name="gripper"))
    env = env_class_for_config(cfg).from_config(cfg, show_viewer=False, eval_mode=True)
    env.build()
    route_cameras_to_hiprt(env)
    return env, cfg


def make_policy(env, cfg, host: str, port: int):
    from eden.extensions.policies.pi.policy import PiPolicy

    policy = PiPolicy(
        env, PiPolicy.configure(host=host, port=port, policy_setup=_SETUP, pred_action_horizon=15, exec_horizon=15)
    )
    policy.set_task(cfg.language_instructions[0])
    return policy


def render_route() -> dict:
    return {
        "renderer": "instinct_render.genesis.HiprtRenderer",
        "frames": _HIPRT_STATS["frames"],
        "render_s": round(_HIPRT_STATS["render_s"], 1),
        "devices": sorted(_HIPRT_STATS["devices"]),
    }


def run_episode(env, policy, out: pathlib.Path, max_steps: int | None = None) -> dict:
    from PIL import Image

    robot, gripper = env.entities["robot"], env.entities["gripper"]
    arm_idx = robot.find_named_dofs([f"joint{i}" for i in range(1, 8)]).dofs_idx_local
    grip_idx = gripper.find_named_dofs(["left_driver_joint"]).dofs_idx_local
    (out / "frames").mkdir(parents=True, exist_ok=True)
    steps_f, req_f = open(out / "steps.jsonl", "w"), open(out / "requests.jsonl", "w")
    _STEP[0] = 0
    _FRAME_LOG.clear()
    obs, _ = env.reset()
    policy.reset_server()
    t_infer = t_env = 0.0
    n_req, termination, step = 0, "timeout", 0
    max_steps = min(int(env.max_episode_length), max_steps or int(env.max_episode_length))
    t0 = time.time()
    for step in range(max_steps):
        policy.observe(obs)
        if policy.needs_inference:
            payload = policy.pack_request(obs)
            t = time.time()
            chunk = policy.infer_payload(payload)
            t_infer += time.time() - t
            ext, wri = payload["observation/exterior_image_1_left"], payload["observation/wrist_image_left"]
            req_f.write(json.dumps({
                "step": step,
                "joint_position": _list(payload["observation/joint_position"]),
                "gripper_position": _list(payload["observation/gripper_position"]),
                "render_hash": {"exterior": _hash(obs["image"]), "wrist": _hash(obs["wrist_image"])},
                "payload_hash": {"exterior": _hash(ext), "wrist": _hash(wri)},
                "chunk": _list(np.asarray(chunk).reshape(-1, 8)),
            }) + "\n")
            Image.fromarray(np.asarray(ext)).save(out / "frames" / f"req{n_req}_exterior.png")
            Image.fromarray(np.asarray(wri)).save(out / "frames" / f"req{n_req}_wrist.png")
            n_req += 1
            policy.accept_chunk(chunk)
        action = policy.pop_action()
        _STEP[0] = step + 1
        t = time.time()
        obs, _, terminated, truncated, _ = env.step(action)
        t_env += time.time() - t
        steps_f.write(json.dumps({
            "step": step,
            "command": {k: _list(v[0]) for k, v in action.items()},
            "arm": _list(robot.get_dofs_pos(dofs_idx_local=arm_idx)[0]),
            "gripper": _list(gripper.get_dofs_pos(dofs_idx_local=grip_idx)[0]),
        }) + "\n")
        tm = env.termination_manager
        if bool(tm.get_term_dones("success")[0]):
            termination = "success"
            break
        if (terminated is not None and bool(terminated[0])) or (truncated is not None and bool(truncated[0])):
            break
    steps_f.close()
    req_f.close()
    (out / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _FRAME_LOG))
    return {
        "termination": termination,
        "steps": step + 1,
        "requests": n_req,
        "wall_s": round(time.time() - t0, 1),
        "infer_s": round(t_infer, 1),
        "env_s": round(t_env, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--wrist-link", default="base")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max-steps", type=int, default=None, help="stop earlier than the task's time limit (smoke runs)")
    args = p.parse_args()
    env, cfg = build_env(args.task, args.wrist_link)
    policy = make_policy(env, cfg, args.host, args.port)
    out = pathlib.Path(args.out) / args.task
    episode = run_episode(env, policy, out, args.max_steps)
    episode["render_route"] = render_route()
    (out / "episode.json").write_text(json.dumps(episode, indent=1))
    print(json.dumps({"task": args.task, "instruction": cfg.language_instructions[0], **episode}))


if __name__ == "__main__":
    main()
