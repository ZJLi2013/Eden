"""Tests for ``eden.utils.episode_provenance`` and linked ``run.json`` records."""

from __future__ import annotations

import json

import eden as en
from eden.envs.base import EnvBase
from eden.options import EnvOptions, SceneOptions
from eden.options.entities import EntityOptions, PlaneOptions
from eden.utils.episode_provenance import (
    EpisodeProvenanceTracker,
    evaluate_unassisted_claim,
    sha256_file,
    write_episode_record,
)
from eden.utils.run_manifest import build_run_manifest, read_run_manifest, write_run_manifest

_BOTTLE_MJCF = """
<mujoco model="bottle">
  <worldbody>
    <body name="bottle" pos="0 0 0.2">
      <freejoint/>
      <geom type="cylinder" size="0.035 0.09" mass="0.3"/>
    </body>
  </worldbody>
</mujoco>
"""


def _ensure_eden_cpu() -> None:
    import genesis as gs

    if not gs._initialized:
        en.init(backend=gs.cpu)


def test_clean_instrumented_episode_certifies_and_bottle_overwrite_identifies_object_and_first_step(tmp_path):
    _ensure_eden_cpu()
    bottle_xml = tmp_path / "bottle.xml"
    bottle_xml.write_text(_BOTTLE_MJCF, encoding="utf-8")

    env = EnvBase(
        env_options=EnvOptions(num_envs=1, sim_dt=0.01),
        scene_options=SceneOptions(
            plane=PlaneOptions(),
            bottle=EntityOptions(file=str(bottle_xml), is_fixed_base=False),
        ),
        show_viewer=False,
    )
    env.build()

    tracker = EpisodeProvenanceTracker()
    tracker.attach(env, stage_name="carry", backend="genesis")
    try:
        with tracker.reset_scope():
            env.reset()

        for step in range(1, 5):
            tracker.record_step(step)
            env.scene.step()

        clean_record = tracker.build_record()
        assert clean_record["certification"]["unassisted_physics_certified"] is True
        assert clean_record["measured"]["post_init_state_writes"] == []

        # Insert a mid-run bottle pose overwrite at step 5.
        tracker.record_step(5)
        env.entities["bottle"].set_pos([0.2, 0.0, 0.3])
        env.scene.step()

        tampered = tracker.build_record()
        assert tampered["certification"]["unassisted_physics_certified"] is False
        writes = tampered["measured"]["post_init_state_writes"]
        assert len(writes) == 1
        assert writes[0]["entity"] == "bottle"
        assert writes[0]["step"] == 5
        assert writes[0]["method"] == "set_pos"
        assert any("bottle" in r and "step_5" in r for r in tampered["certification"]["reasons"])
    finally:
        tracker.detach()
        env.destroy()


def test_v6_multi_stage_record_distinguishes_solver_playback_assists_and_welds(tmp_path):
    parent_rec = tmp_path / "v6_mujoco.npz"
    parent_rec.write_bytes(b"synthetic-v6-recording")

    tracker = EpisodeProvenanceTracker(run_manifest_path=str(tmp_path / "run.json"))
    tracker.set_parent_recording(str(parent_rec))
    tracker.declare_stage(name="rigid_solve", backend="mujoco", mode="simulated", instrumentation="declared")
    tracker.declare_stage(
        name="water_solve",
        backend="genesis_sph",
        mode="simulated",
        instrumentation="declared",
        fluid_coupling="one_way",
    )
    tracker.declare_stage(name="render_pass", backend="nyx", mode="playback", instrumentation="measured")
    tracker.declare_constraint("robot:left_hand_mount", "left_hand", "assembly_weld")
    tracker.declare_constraint("robot:right_hand_mount", "right_hand", "assembly_weld")
    tracker.declare_external_force("robot:pelvis", peak_force_n=1460.0)
    tracker.declare_prop_actuator("fridge_door:hinge", peak_torque_nm=61.0)

    record = tracker.build_record()
    assert record["parent_recording"]["sha256"] == sha256_file(str(parent_rec))
    assert record["stages"][0]["backend"] == "mujoco"
    assert record["stages"][1]["fluid_coupling"] == "one_way"
    assert record["stages"][2]["backend"] == "nyx"
    assert record["stages"][2]["mode"] == "playback"
    assert record["declared"]["external_forces"]["robot:pelvis"]["peak_force_n"] == 1460.0
    assert record["declared"]["prop_actuators"]["fridge_door:hinge"]["peak_torque_nm"] == 61.0
    assert record["certification"]["unassisted_physics_certified"] is False
    reasons = record["certification"]["reasons"]
    assert any("one_way_fluid_coupling" in r for r in reasons)
    assert any("non_simulated_stage:render_pass:playback" in r for r in reasons)
    assert any("declared_external_force:robot:pelvis" in r for r in reasons)
    assert any("declared_prop_actuator:fridge_door:hinge" in r for r in reasons)
    # Assembly welds are NOT flagged as grasp attachments.
    assert not any("assembly_weld" in r for r in reasons)

    # Link into run.json and verify round-trip.
    manifest = build_run_manifest(
        log_dir=str(tmp_path),
        run_id="abcd1234",
        timestamp="26Dec14T030000",
        task="kitchen_v6",
        seed=0,
        world_size=1,
        run_name="v6",
        argv=["eden", "datagen"],
    )
    write_run_manifest(str(tmp_path), manifest)
    rec_path = write_episode_record(str(tmp_path), record)
    updated_manifest = read_run_manifest(str(tmp_path))
    assert updated_manifest is not None
    assert updated_manifest["episode_record"]["path"] == rec_path
    assert updated_manifest["episode_record"]["parent_recording_sha256"] == sha256_file(str(parent_rec))
    assert updated_manifest["episode_record"]["unassisted_physics_certified"] is False
    with open(rec_path, encoding="utf-8") as fh:
        assert json.load(fh)["schema_version"] == 1


def test_missing_instrumentation_or_grasp_attachment_cannot_certify():
    unobserved = {
        "stages": [{"name": "sim", "backend": "genesis", "mode": "simulated", "instrumentation": "unobserved"}],
        "measured": {},
        "declared": {},
        "unobserved": {"direct_backend_calls_possible": True, "uninstrumented_stages": ["sim"]},
    }
    res_unobs = evaluate_unassisted_claim(unobserved)
    assert res_unobs["unassisted_physics_certified"] is False
    assert "unobserved_direct_backend_calls" in res_unobs["reasons"]

    with_grasp_weld = {
        "stages": [{"name": "sim", "backend": "genesis", "mode": "simulated", "instrumentation": "measured"}],
        "measured": {
            "constraints": [
                {"parent": "robot:wrist", "child": "right_hand", "kind": "assembly_weld"},
                {"parent": "right_hand:palm", "child": "bottle", "kind": "grasp_attachment"},
            ]
        },
        "declared": {},
        "unobserved": {"direct_backend_calls_possible": False, "uninstrumented_stages": []},
    }
    res_grasp = evaluate_unassisted_claim(with_grasp_weld)
    assert res_grasp["unassisted_physics_certified"] is False
    assert any("grasp_attachment" in r for r in res_grasp["reasons"])
    assert not any("assembly_weld" in r for r in res_grasp["reasons"])

    mid_reset = {
        "stages": [{"name": "sim", "backend": "genesis", "mode": "simulated", "instrumentation": "measured"}],
        "measured": {"resets": [0, 12], "post_init_state_writes": []},
        "declared": {},
        "unobserved": {"direct_backend_calls_possible": False, "uninstrumented_stages": []},
    }
    res_reset = evaluate_unassisted_claim(mid_reset)
    assert res_reset["unassisted_physics_certified"] is False
    assert "mid_episode_reset:step_12" in res_reset["reasons"]

    uninit = {
        "stages": [{"name": "sim", "backend": "genesis", "mode": "simulated", "instrumentation": "measured"}],
        "measured": {"initialization_recorded": False, "post_init_state_writes": []},
        "declared": {},
        "unobserved": {"direct_backend_calls_possible": False, "uninstrumented_stages": []},
    }
    res_uninit = evaluate_unassisted_claim(uninit)
    assert res_uninit["unassisted_physics_certified"] is False
    assert "tracker_never_initialized" in res_uninit["reasons"]
