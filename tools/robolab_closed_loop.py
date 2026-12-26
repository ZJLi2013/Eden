"""Run π0.5 (``droid_jointpos``) closed loop on Eden's RoboLab tasks with RoboLab's policy cameras, and log the loop.

Matches RoboLab's ``Pi0DroidJointposClient``: the left over-shoulder and wrist cameras at 1280x720 (poses from
``robolab/variations/camera.py`` and ``robolab/robots/droid.py``), 15-row joint-position chunks executed in full, at
RoboLab's 15 Hz (sim dt 1/120, decimation 8). Each episode ends on the task's ``success`` term or its time limit.
The cameras are drawn on the GPU by HIPRT_Render's Genesis frontend (``instinct_render`` on ``PYTHONPATH``).

Writes ``<out>/<Task>/`` with ``steps.jsonl`` (per control step: commanded and measured joints and gripper),
``requests.jsonl`` (per request: step, state, image hashes, returned chunk), ``frames/`` (the policy's 224x224 inputs
at the first two requests) and ``episode.json`` (termination and timing).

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


def route_cameras_to_hiprt(env):
    """Draw every Eden camera with HIPRT_Render's Genesis frontend instead of Genesis' rasterizer.

    One renderer is bound to the built scene and shared by the cameras (same resolution, fov set per call); each raw
    render pass traces the camera's current Genesis pose. Genesis 1.7 refreshes vgeom poses on read, so the frontend's
    ``update_vgeoms`` call (absent in 1.7) has nothing to do.
    """
    from eden.entities.camera import Camera
    from instinct_render.genesis import HiprtRenderer

    cams = list(env.cameras.values())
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
        return (image * 255).round_().to(torch.uint8), None, None, None

    Camera._render = _render
    return renderer


def hold_reset_pose(env, n: int) -> None:
    """Command the reset joints for ``n`` steps without a policy and print the measured arm after each."""
    robot, gripper = env.entities["robot"], env.entities["gripper"]
    arm_idx = robot.find_named_dofs([f"joint{i}" for i in range(1, 8)]).dofs_idx_local
    env.reset()
    q = robot.get_dofs_pos(dofs_idx_local=arm_idx).clone()
    term = env.action_manager.get_term("ee_controller")
    print("reset", _list(q[0]), "dt", env.dt, "term", type(term).__name__)
    base = gripper.get_link("base")
    print("gripper base pos", _list(base.get_pos()), "quat", _list(base.get_quat()))
    zero_ik = torch.zeros(1, 6, device=q.device)
    for i in range(n):
        arm_cmd = q if type(term).__name__ == "ImplicitPDController" else zero_ik
        env.step({"ee_controller": arm_cmd, "gripper_controller": torch.zeros(1, 1, device=q.device)})
        print(i, "target", _list(term._processed_action[0]), "arm", _list(robot.get_dofs_pos(dofs_idx_local=arm_idx)[0]))
        c = robot.get_contacts()
        links = env.scene.sim.rigid_solver.links
        pairs = {}
        valid = c["valid_mask"].reshape(-1) if "valid_mask" in c else torch.ones_like(c["link_a"].reshape(-1), dtype=bool)
        la, lb = c["link_a"].reshape(-1)[valid], c["link_b"].reshape(-1)[valid]
        fa = c["force_a"].reshape(-1, 3)[valid].norm(dim=-1)
        for a, b, f in zip(la.tolist(), lb.tolist(), fa.tolist()):
            key = f"{links[a].entity.idx}:{links[a].name}-{links[b].entity.idx}:{links[b].name}"
            pairs[key] = round(max(pairs.get(key, 0.0), f), 1)
        print("  contacts", pairs)


def build_env(task: str, wrist_link: str, port_timing: bool = False, task_actions: bool = False):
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
    if not port_timing:
        cfg.env_options = cfg.env_options.model_copy(update={"sim_dt": 1 / 120, "decimation": 8, "sim_substeps": 9})
    cfg.cameras_options = robolab_cameras(wrist_link)
    cfg.observation_options = ObservationManagerOptions(
        **PiPolicy.observation_options(
            policy_setup=setup, camera_name="exterior", wrist_camera_name="wrist", gripper_entity_name="gripper"
        )
    )
    if not task_actions:
        cfg.action_options = ActionManagerOptions(
            **PiPolicy.action_options(policy_setup=setup, gripper_entity_name="gripper")
        )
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
            if n_req < 2:
                Image.fromarray(np.asarray(ext)).save(out / "frames" / f"req{n_req}_exterior.png")
                Image.fromarray(np.asarray(wri)).save(out / "frames" / f"req{n_req}_wrist.png")
            n_req += 1
            policy.accept_chunk(chunk)
        action = policy.pop_action()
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
    p.add_argument("--list-links", action="store_true", help="print the gripper's links and exit")
    p.add_argument("--hold", type=int, default=0, help="diagnose: hold the reset joints this many steps and exit")
    p.add_argument("--port-timing", action="store_true", help="diagnose: keep the task's own sim timing")
    p.add_argument("--task-actions", action="store_true", help="diagnose: keep the task's own action terms")
    args = p.parse_args()
    env, cfg = build_env(args.task, args.wrist_link, args.port_timing, args.task_actions)
    if args.hold:
        hold_reset_pose(env, args.hold)
        return
    if args.list_links:
        gripper = env.entities["gripper"]
        print([link.name for link in getattr(gripper, "links", None) or gripper._entity.links])
        return
    policy = make_policy(env, cfg, args.host, args.port)
    out = pathlib.Path(args.out) / args.task
    episode = run_episode(env, policy, out, args.max_steps)
    episode["render_route"] = render_route()
    (out / "episode.json").write_text(json.dumps(episode, indent=1))
    print(json.dumps({"task": args.task, "instruction": cfg.language_instructions[0], **episode}))


if __name__ == "__main__":
    main()
