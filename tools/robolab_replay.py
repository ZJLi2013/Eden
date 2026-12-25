"""Replay RoboLab (Isaac Lab) recordings through a ported Eden task and compare success verdicts.

No physics and no policy: every recorded frame (robot joints + object root poses) is written into the
Eden scene, collision detection runs at those poses, and the task's ``success`` termination term is
read. Frames of one episode are spread over the parallel envs, so one batch evaluates ``num_envs``
frames at once. Per episode it reports Eden's and RoboLab's verdicts and first success frame, plus
replay-fidelity checks: object centroid error against the recorded bbox centroid, gripper-base error
against the recorded end-effector pose, and gripper-contact agreement with the grasp events of the
episode log.

    python tools/robolab_replay.py --task robolab_apple_and_yogurt_in_bowl \
        --recordings /data/robolab_results/AppleAndYogurtInBowlTask --out replay.json

``--reference <module.py>`` replaces the task's success term with ``success(env, task) -> (num_envs,)
bool`` from that module (an independent transliteration of the source predicate).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import time
from pathlib import Path

import h5py
import numpy as np
import torch

ARM_DOFS = [f"joint{i}" for i in range(1, 8)]
# RoboLab DROID joint vector: panda_joint1..7, then finger_joint and its five mimic joints (+/- finger_joint).
# Eden's Robotiq follower joints turn the opposite way to RoboLab's (mimic -1 there): with +theta the
# pads close parallel to a 3 mm gap at theta=0.785; with -theta they cross at theta=0.4.
FINGER_COL = 7
GRIPPER_DOFS_SIGN = {
    "left_driver_joint": 1.0,
    "right_driver_joint": 1.0,
    "left_spring_link_joint": 1.0,
    "right_spring_link_joint": 1.0,
    "left_follower": 1.0,
    "right_follower_joint": 1.0,
}
GRAB_RE = re.compile(r"object_grabbed\(object=(\w+)\)")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--task", required=True, help="Eden task name, e.g. robolab_apple_and_yogurt_in_bowl")
    p.add_argument("--recordings", required=True, help="RoboLab results dir of one task (run_*.hdf5, log_*.json)")
    p.add_argument("--out", required=True)
    p.add_argument("--runs", default=None, help="comma-separated run ids (default: all run_*.hdf5)")
    p.add_argument("--demos", default=None, help="comma-separated demo ids (default: all)")
    p.add_argument("--num-envs", type=int, default=128, help="frames evaluated per batch")
    p.add_argument("--reference", default=None, help="module with success(env, task) replacing the task's term")
    p.add_argument("--gripper-contact-link", default="left_pad")
    p.add_argument("--step", action="store_true",
                   help="judge frame t on the state simulated one recording period from frame t-1")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


def load_reference(path):
    spec = importlib.util.spec_from_file_location("robolab_reference", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_env(task: str, num_envs: int, cpu: bool):
    import eden as en
    import genesis as gs

    from eden.envs.base import env_class_for_config
    from eden.tasks import TASK_REGISTRY

    en.init(backend=gs.cpu if cpu else gs.gpu, performance_mode=True)
    cfg = TASK_REGISTRY.build(task)
    cfg.env_options.num_envs = num_envs
    env = env_class_for_config(cfg).from_config(cfg, eval_mode=True)
    env.build()
    env.reset()
    return env


def quat_rotate(q, v):
    """Rotate vectors v (..., 3) by wxyz quaternions q (..., 4)."""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def local_aabb_centres(env, names):
    """Each object's mesh AABB centre in its own (URDF / USD prim) frame, from env 0's current state."""
    centres = {}
    for name in names:
        ent = env.entities[name]
        verts = ent._entity.get_verts()
        verts = (verts[0] if verts.ndim == 3 else verts).detach().cpu().numpy().astype(np.float64)
        pos = ent.get_pos(relative=True)[0].detach().cpu().numpy().astype(np.float64)
        quat = ent.get_quat(relative=True)[0].detach().cpu().numpy().astype(np.float64)
        inv = quat * np.array([1.0, -1.0, -1.0, -1.0])
        local = quat_rotate(np.broadcast_to(inv, (len(verts), 4)), verts - pos)
        centres[name] = (local.min(0) + local.max(0)) / 2
    return centres


class Replayer:
    def __init__(self, env, contact_link: str):
        self.env = env
        self.n = env.num_envs
        self.device = env.device
        self.robot = env.entities["robot"]
        self.gripper = env.entities["gripper"]
        self.arm_idx = self.robot.find_named_dofs(ARM_DOFS).dofs_idx_local
        names = list(GRIPPER_DOFS_SIGN)
        self.grip_idx = self.gripper.find_named_dofs(names).dofs_idx_local
        self.grip_sign = torch.tensor([GRIPPER_DOFS_SIGN[k] for k in names], device=self.device)
        _, (pad_local,) = self.gripper.find_named_links_idx_local([contact_link])
        self.pad_global = self.gripper.link_start + pad_local

    def apply(self, q, poses, k):
        """Write k frames (robot joints q (k, 13), object poses {name: (k, 7)}) into envs 0..k-1."""
        envs = torch.arange(k, device=self.device)
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.device)
        self.robot.set_dofs_pos(t(q[:, :7]), dofs_idx_local=self.arm_idx, envs_idx=envs)
        finger = t(q[:, FINGER_COL : FINGER_COL + 1])
        self.gripper.set_dofs_pos(finger * self.grip_sign, dofs_idx_local=self.grip_idx, envs_idx=envs)
        for name, pose in poses.items():
            ent = self.env.entities[name]
            ent.set_pos(t(pose[:, :3]), envs_idx=envs, relative=True)
            ent.set_quat(t(pose[:, 3:7]), envs_idx=envs, relative=True)
        self.env.rigid_solver.detect_collision()
        # Eden zeroes the contacts of envs written since their last step (eden.entities.step_outputs); these
        # contacts were just detected at the written state, so lift the marks.
        self.env.step_output_staleness(self.env.rigid_solver)._is_written.zero_()

    def step_from(self, q, qd, poses, vels, q_next, k, seconds):
        """Write frame t-1 (joints, object poses and velocities), drive the joints toward frame t and simulate
        ``seconds``. RoboLab's contact is a PhysX sensor force, which a static pose cannot show: a block still
        falling the last millimetres already pushes, an opened pad still touching does not."""
        self.apply(q, poses, k)
        envs = torch.arange(k, device=self.device)
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.device)
        self.robot.set_dofs_vel(t(qd[:, :7]), dofs_idx_local=self.arm_idx, envs_idx=envs)
        self.gripper.set_dofs_vel(t(qd[:, FINGER_COL : FINGER_COL + 1]) * self.grip_sign,
                                  dofs_idx_local=self.grip_idx, envs_idx=envs)
        for name, vel in vels.items():
            ent = self.env.entities[name]
            if ent._entity.n_dofs == 6:
                ent.set_dofs_vel(t(vel), envs_idx=envs)
        self.robot.control_dofs_pos(t(q_next[:, :7]), dofs_idx_local=self.arm_idx, envs_idx=envs)
        self.gripper.control_dofs_pos(t(q_next[:, FINGER_COL : FINGER_COL + 1]) * self.grip_sign,
                                      dofs_idx_local=self.grip_idx, envs_idx=envs)
        for _ in range(max(1, round(seconds / self.env.scene.dt))):
            self.env.scene.step()

    def success(self, reference, task):
        if reference is not None:
            return reference.success(self.env, task).bool()
        tm = self.env.termination_manager
        tm.compute()
        return tm.get_term_dones("success").clone()

    def pad_contact(self, name):
        c = self.gripper.get_contacts(with_entity=self.env.entities[name], is_padded=True)
        if c is None:
            return torch.zeros(self.n, dtype=torch.bool, device=self.device)
        on_pad = (c["link_a"] == self.pad_global) | (c["link_b"] == self.pad_global)
        return (c["valid_mask"] & on_pad).any(dim=-1)

    def ee_pos(self):
        return self.gripper.get_pos(relative=True)


def grab_events(log):
    out = []
    for ev in log.get("events", []):
        if ev["name"] in ("OBJECT_GRABBED_SUCCESS", "OBJECT_GRABBED_FAILURE"):
            m = GRAB_RE.search(ev.get("info", ""))
            if m:
                out.append((ev["step"], m.group(1), ev["name"] == "OBJECT_GRABBED_SUCCESS"))
    return out


def contact_agreement(events, contact, window=3):
    """For each grasp event, the smallest |frame - step| within the window where Eden contact matches it."""
    diffs = []
    for step, obj, grabbed in events:
        if obj not in contact:
            continue
        series = contact[obj]
        best = None
        for d in range(window + 1):
            for f in (step - d, step + d):
                if 0 <= f < len(series) and bool(series[f]) == grabbed:
                    best = d
                    break
            if best is not None:
                break
        diffs.append(best)
    return {
        "n": len(diffs),
        "within_1": sum(d is not None and d <= 1 for d in diffs),
        "within_3": sum(d is not None for d in diffs),
        "diffs": diffs,
    }


def eden_origin_poses(poses, rec_centroid, centres, tol=0.01):
    """Recorded root poses moved onto Eden's origin where the two differ by more than ``tol`` m (fixtures whose
    URDF origin is not the USD root), so the recorded bbox centroid lands where RoboLab had it."""
    out = {}
    for n, p in poses.items():
        p = p.astype(np.float64).copy()
        if n in rec_centroid:
            inv = p[0, 3:7] * np.array([1.0, -1.0, -1.0, -1.0])
            shift = quat_rotate(inv, rec_centroid[n][0] - p[0, :3]) - centres[n]
            if np.linalg.norm(shift) > tol:
                p[:, :3] += quat_rotate(p[:, 3:7], np.broadcast_to(shift, (len(p), 3)))
        out[n] = p
    return out


def stepped_success(rp: Replayer, demo, log, task, reference, names, poses):
    """Success of frame t judged on the state one recording period after frame t-1 (frame 0 statically),
    plus each object's drift from its recorded frame-t position, which bounds what the stepping changed."""
    q = demo["states/articulation/robot/joint_position"][()]
    qd = demo["states/articulation/robot/joint_velocity"][()]
    vels = {n: demo[f"states/rigid_object/{n}/root_velocity"][()] for n in names}
    T, dt = len(q), float(log.get("dt", 1 / 15))
    success = np.zeros(T, dtype=bool)
    drift = {n: np.zeros(T) for n in names}
    rp.apply(q[:1], {n: p[:1] for n, p in poses.items()}, 1)
    success[0] = bool(rp.success(reference, task)[0])
    for start in range(1, T, rp.n):
        k = min(rp.n, T - start)
        prev, cur = slice(start - 1, start - 1 + k), slice(start, start + k)
        rp.step_from(q[prev], qd[prev], {n: p[prev] for n, p in poses.items()},
                     {n: v[prev] for n, v in vels.items()}, q[cur], k, dt)
        success[cur] = rp.success(reference, task)[:k].cpu().numpy()
        for n in names:
            pos = rp.env.entities[n].get_pos(relative=True)[:k].detach().cpu().numpy()
            drift[n][cur] = np.linalg.norm(pos - poses[n][cur, :3], axis=1)
    return success, {
        n: {"median": round(float(np.median(d) * 1000), 2), "max": round(float(d.max() * 1000), 2),
            "first_over_20": int(np.argmax(d > 0.02)) if (d > 0.02).any() else None}
        for n, d in drift.items()
    }


def replay_episode(rp: Replayer, demo, log, task, reference, centres, step=False):
    q = demo["states/articulation/robot/joint_position"][()]
    T = len(q)
    names = [n for n in demo["states/rigid_object"] if n in rp.env.entities]
    missing = [n for n in demo["states/rigid_object"] if n not in rp.env.entities]
    poses = {n: demo[f"states/rigid_object/{n}/root_pose"][()] for n in names}
    rec_centroid = {n: demo[f"bbox/centroid/{n}"][()].astype(np.float64) for n in names if f"bbox/centroid/{n}" in demo}
    rec_ee = demo["ee_pose/position"][()].astype(np.float64)
    grab_objs = sorted({o for _, o, _ in grab_events(log)} & set(names))

    success = np.zeros(T, dtype=bool)
    contact = {o: np.zeros(T, dtype=bool) for o in grab_objs}
    ee = np.zeros((T, 3))
    for start in range(0, T, rp.n):
        k = min(rp.n, T - start)
        sl = slice(start, start + k)
        rp.apply(q[sl], {n: p[sl] for n, p in poses.items()}, k)
        success[sl] = rp.success(reference, task)[:k].cpu().numpy()
        for o in grab_objs:
            contact[o][sl] = rp.pad_contact(o)[:k].cpu().numpy()
        ee[sl] = rp.ee_pos()[:k].detach().cpu().numpy()
    step_drift = None
    if step:
        stepped_poses = eden_origin_poses(poses, rec_centroid, centres)
        success, step_drift = stepped_success(rp, demo, log, task, reference, names, stepped_poses)

    centroid_err = {}
    for n, cen in rec_centroid.items():
        p = poses[n].astype(np.float64)
        pred = quat_rotate(p[:, 3:7], np.broadcast_to(centres[n], (T, 3))) + p[:, :3]
        centroid_err[n] = round(float(np.linalg.norm(pred - cen, axis=1).max() * 1000), 2)

    ee_err = np.linalg.norm(ee - rec_ee, axis=1)
    rl_success = bool(demo.attrs["success"])
    first = int(np.argmax(success)) if success.any() else None
    return {
        "n_frames": T,
        "robolab_success": rl_success,
        "robolab_first_step": T - 1 if rl_success else None,
        "eden_success": bool(success.any()),
        "eden_first_step": first,
        "eden_success_frames": int(success.sum()),
        "eden_success_last_frame": bool(success[-1]),
        "centroid_err_max_mm": centroid_err,
        "ee_err_mm": {"median": round(float(np.median(ee_err) * 1000), 2), "max": round(float(ee_err.max() * 1000), 2)},
        "contact_vs_events": contact_agreement(grab_events(log), contact),
        "missing_entities": missing,
        "step_drift_max_mm": step_drift,
    }


def main():
    args = parse_args()
    rec = Path(args.recordings)
    runs = [int(r) for r in args.runs.split(",")] if args.runs else sorted(
        int(p.stem.split("_")[1]) for p in rec.glob("run_*.hdf5")
    )
    demos_filter = {int(d) for d in args.demos.split(",")} if args.demos else None
    reference = load_reference(args.reference) if args.reference else None

    env = build_env(args.task, args.num_envs, args.cpu)
    rp = Replayer(env, args.gripper_contact_link)
    out = {"task": args.task, "recordings": str(rec), "mode": "reference" if reference else "task",
           "step": args.step, "episodes": []}
    centres = None
    for run in runs:
        with h5py.File(rec / f"run_{run}.hdf5") as f:
            for demo_name in sorted(f["data"], key=lambda s: int(s.split("_")[1])):
                env_id = int(demo_name.split("_")[1])
                if demos_filter is not None and env_id not in demos_filter:
                    continue
                demo = f["data"][demo_name]
                if centres is None:
                    names = [n for n in demo["states/rigid_object"] if n in env.entities]
                    centres = local_aabb_centres(env, names)
                log = json.loads((rec / f"log_{run}_env{env_id}.json").read_text())
                t0 = time.time()
                ep = replay_episode(rp, demo, log, args.task, reference, centres, step=args.step)
                ep.update(run=run, env=env_id, seconds=round(time.time() - t0, 1))
                out["episodes"].append(ep)
                print(json.dumps({k: ep[k] for k in ("run", "env", "robolab_success", "eden_success",
                                                     "eden_first_step", "robolab_first_step", "ee_err_mm")}))
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
