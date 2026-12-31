"""Tests for ``eden.utils.stage_replay``: named-entity stage recording, contact pair load, and intervention replay."""

from __future__ import annotations

import math

import numpy as np
import pytest

import eden as en
from eden.envs.base import EnvBase
from eden.options import EnvOptions, SceneOptions
from eden.options.entities import EntityOptions, PlaneOptions, RobotOptions
from eden.utils.stage_replay import (
    ContactPairSpec,
    StageDiagnosticRecorder,
    StageRecording,
    reexecute_stage,
    replay_visual,
    summarize_pair_contacts,
)

# Fixed bottle base with a freely rotating twist cap (hinge around Z).
_CAP_MJCF = """
<mujoco model="bottle_cap">
  <worldbody>
    <body name="bottle_base" pos="0 0 0.08">
      <geom type="cylinder" size="0.035 0.08" mass="1.0" contype="0" conaffinity="0"/>
      <body name="cap_link" pos="0 0 0.10">
        <joint name="{joint_name}" type="hinge" axis="0 0 1" damping="0.002"/>
        <geom type="cylinder" size="0.04 0.02" mass="0.05" friction="1.0 0.005 0.0001"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

# Actuated 2-DOF finger pad: pushes radially into the cap (-Y) and sweeps tangentially (+X).
_FINGER_MJCF = """
<mujoco model="finger_pad">
  <worldbody>
    <body name="finger_base" pos="-0.02 0.065 0.18">
      <body name="finger_x" pos="0 0 0">
        <joint name="finger_tangent" type="slide" axis="1 0 0" range="-0.08 0.08"/>
        <geom type="box" size="0.005 0.005 0.005" mass="0.05" contype="0" conaffinity="0"/>
        <body name="finger_pad" pos="0 0 0">
          <joint name="finger_normal" type="slide" axis="0 -1 0" range="-0.02 0.04"/>
          <geom type="box" size="0.012 0.012 0.015" mass="0.1" friction="1.0 0.005 0.0001"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _ensure_eden_cpu() -> None:
    import genesis as gs

    if not gs._initialized:
        en.init(backend=gs.cpu)


def _build_cap_env(tmp_path, *, reverse_entities: bool = False, cap_joint_name: str = "cap_twist_joint") -> EnvBase:
    cap_xml = tmp_path / f"cap_{cap_joint_name}.xml"
    finger_xml = tmp_path / "finger.xml"
    cap_xml.write_text(_CAP_MJCF.format(joint_name=cap_joint_name), encoding="utf-8")
    finger_xml.write_text(_FINGER_MJCF, encoding="utf-8")

    cap_opts = EntityOptions(
        file=str(cap_xml),
        is_fixed_base=True,
        is_articulated=True,
        dofs_name=[cap_joint_name],
        default_dofs_armature={cap_joint_name: 1e-4},
    )
    finger_opts = RobotOptions(
        file=str(finger_xml),
        is_fixed_base=True,
        dofs_name=["finger_tangent", "finger_normal"],
        default_dofs_kp={"finger_tangent": 80.0, "finger_normal": 80.0},
        default_dofs_kd={"finger_tangent": 6.0, "finger_normal": 6.0},
        default_dofs_armature={"finger_tangent": 0.005, "finger_normal": 0.005},
    )

    entities = (
        {"cap": cap_opts, "finger": finger_opts} if reverse_entities else {"finger": finger_opts, "cap": cap_opts}
    )
    env = EnvBase(
        env_options=EnvOptions(num_envs=1, sim_dt=0.01, sim_substeps=4),
        scene_options=SceneOptions(plane=PlaneOptions(), **entities),
        show_viewer=False,
    )
    env.build()
    env.reset()
    return env


def _twist_controller(env: EnvBase, step_idx: int) -> None:
    finger = env.entities["finger"]
    sel = finger.find_named_dofs(["finger_tangent", "finger_normal"])
    # Press into the cap rim (normal=0.018 m) and sweep tangentially from 0 -> 0.055 m.
    tangent_target = min(0.055, 0.0012 * max(0, step_idx - 5))
    normal_target = 0.018
    finger.control_dofs_pos([tangent_target, normal_target], dofs_idx_local=sel.dofs_idx_local)


def _cap_angle_deg(env: EnvBase) -> dict[str, float]:
    cap = env.entities["cap"]
    sel = cap.find_named_dofs(["cap_twist_joint"])
    rad = float(cap.get_dofs_pos(dofs_idx_local=sel.dofs_idx_local)[0, 0].item())
    return {"cap_rotation_deg": abs(math.degrees(rad))}


def test_cap_opening_friction_intervention_entity_reordering_and_visual_guard(tmp_path):
    _ensure_eden_cpu()
    env = _build_cap_env(tmp_path, reverse_entities=False)
    try:
        recorder = StageDiagnosticRecorder(
            env,
            stage_name="cap_twist",
            entity_names=["finger", "cap"],
            contact_pairs=[
                ContactPairSpec(
                    name="finger_vs_cap",
                    entity_a="finger",
                    entity_b="cap",
                    links_a=("finger_pad",),
                    links_b=("cap_link",),
                )
            ],
            window_steps=6,
            camera_fn=lambda: np.full((16, 16, 3), 120, dtype=np.uint8),
        )
        n_steps = 55
        for step in range(n_steps):
            _twist_controller(env, step)
            env.scene.step()
            recorder.record_step(step)
            if step == 10:
                recorder.check_assertion("minimum_early_twist", False, "cap had not started turning by step 10")

        normal_deg = _cap_angle_deg(env)["cap_rotation_deg"]
        rec_path = tmp_path / "cap_twist.json"
        recorder.recording.save(str(rec_path))
        loaded = StageRecording.load(str(rec_path))

        # Shared clock, named DOFs, contact load, and first-failure window captured.
        assert len(loaded.timestamps_s) == n_steps
        assert loaded.entities_meta["cap"]["dofs_name"] == ["cap_twist_joint"]
        assert loaded.pose_frame == "authored_urdf_relative"
        assert max(c["summed_load_n"] for c in loaded.contacts["finger_vs_cap"]) > 0.1
        assert loaded.first_failure is not None
        assert loaded.first_failure["assertion"] == "minimum_early_twist"
        assert loaded.first_failure["step"] == 10
        assert len(loaded.failure_window) == 6
        assert loaded.failure_window[-1]["camera_summary"]["shape"] == [16, 16, 3]

        # Visual replay refuses physics overrides (cannot pass counterfactual intervention).
        with pytest.raises(ValueError, match="cannot evaluate physics_overrides"):
            replay_visual(loaded, env, physics_overrides={"friction": {"finger": 0.01}})

        # Plain visual replay maps cleanly by entity/DOF name.
        vis_res = replay_visual(loaded, env)
        assert vis_res["mode"] == "visual_playback"
        assert vis_res["steps_replayed"] == n_steps

        # Controller re-execution under normal vs reduced friction demonstrates real physics sensitivity.
        reexec_normal = reexecute_stage(
            loaded,
            env,
            _twist_controller,
            start_step=0,
            physics_overrides={"friction": {"finger": 1.5, "cap": 1.5}},
            metric_fn=_cap_angle_deg,
        )
        reexec_low_fric = reexecute_stage(
            loaded,
            env,
            _twist_controller,
            start_step=0,
            physics_overrides={"friction": {"finger": 0.01, "cap": 0.01}},
            metric_fn=_cap_angle_deg,
        )
        deg_high = reexec_normal["metrics"]["cap_rotation_deg"]
        deg_low = reexec_low_fric["metrics"]["cap_rotation_deg"]
        assert normal_deg > 10.0
        assert deg_high > 10.0
        assert deg_low < deg_high * 0.25, f"expected reduced friction to drop twist: high={deg_high}, low={deg_low}"

        # Friction overrides must be restored on env after reexecute_stage exits.
        reexec_after_restore = reexecute_stage(
            loaded,
            env,
            _twist_controller,
            start_step=0,
            metric_fn=_cap_angle_deg,
        )
        assert reexec_after_restore["metrics"]["cap_rotation_deg"] > 10.0
    finally:
        env.destroy()

    # Reordering entities in SceneOptions preserves the re-execution result.
    env_reordered = _build_cap_env(tmp_path, reverse_entities=True)
    try:
        reexec_reordered = reexecute_stage(
            loaded,
            env_reordered,
            _twist_controller,
            start_step=0,
            physics_overrides={"friction": {"finger": 1.5, "cap": 1.5}},
            metric_fn=_cap_angle_deg,
        )
        assert math.isclose(reexec_reordered["metrics"]["cap_rotation_deg"], deg_high, rel_tol=1e-2, abs_tol=0.2)
    finally:
        env_reordered.destroy()

    # Renaming a DOF fails loudly with a named mapping error.
    env_renamed = _build_cap_env(tmp_path, cap_joint_name="renamed_cap_joint")
    try:
        with pytest.raises(ValueError, match="cap_twist_joint"):
            reexecute_stage(loaded, env_renamed, _twist_controller)
    finally:
        env_renamed.destroy()


def test_summarize_pair_contacts_handles_unbatched_valid_mask_with_multiple_contacts():
    class _FakeEntity:
        def __init__(self, link_start: int, num_links: int, raw: dict | None = None):
            self.link_start = link_start
            self.num_links = num_links
            self._raw = raw

        def get_contacts(self, with_entity=None, is_padded=False):
            return self._raw

    raw = {
        "link_a": np.array([1, 1], dtype=np.int64),
        "link_b": np.array([5, 5], dtype=np.int64),
        "force_a": np.array([[0.0, 0.0, 3.0], [0.0, 0.0, -3.0]], dtype=np.float32),
        "force_b": np.array([[0.0, 0.0, -3.0], [0.0, 0.0, 3.0]], dtype=np.float32),
        "normal": np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32),
        "valid_mask": np.array([True, True], dtype=bool),
    }
    ent_a = _FakeEntity(0, 3, raw=raw)
    ent_b = _FakeEntity(4, 3)

    summary = summarize_pair_contacts(ent_a, ent_b)
    assert summary["contact_count"] == 2
    assert math.isclose(summary["net_force_norm_n"], 0.0, abs_tol=1e-6)
    assert math.isclose(summary["summed_load_n"], 6.0, rel_tol=1e-5)
