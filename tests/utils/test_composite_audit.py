"""Tests for assembled composite rig auditing (``audit_composite`` and ``eden audit --assembled``)."""

from __future__ import annotations

import json
import sys

from pydantic import Field

import eden as en
import eden.__main__ as m
from eden.options.entities import RobotOptions
from eden.options.robots.composite.base import HumanoidOptions
from eden.options.robots.composite.oli_wuji import OliWuji
from eden.utils.asset_audit import AuditThresholds, audit_composite, audit_entity
from eden.utils.cli.audit import _resolve_audit_target

_BODY_MJCF = """
<mujoco model="mini_body">
  <worldbody>
    <body name="torso" pos="0 0 0.6">
      <freejoint/>
      <geom type="box" size="0.08 0.08 0.12" mass="4.0"/>
      <body name="left_arm" pos="0 0.12 0.05">
        <joint name="left_shoulder_joint" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.025" mass="0.6"/>
        <body name="left_hand_mount" pos="0 0 -0.22">
          <geom type="box" size="0.02 0.02 0.01" mass="0.1"/>
        </body>
      </body>
      <body name="right_arm" pos="0 -0.12 0.05">
        <joint name="right_shoulder_joint" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.025" mass="0.6"/>
        <body name="right_hand_mount" pos="0 0 -0.22">
          <geom type="box" size="0.02 0.02 0.01" mass="0.1"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _hand_mjcf(side: str, *, include_cover: bool = True) -> str:
    prefix = "l" if side == "left" else "r"
    cover_body = (
        f"""
        <body name="{prefix}_palm_cover" pos="0 0 -0.02">
          <geom type="box" size="0.015 0.015 0.005" mass="0.02"/>
        </body>
        """
        if include_cover
        else ""
    )
    exclude_block = (
        f"""
      <contact>
        <exclude body1="{prefix}_mount" body2="{prefix}_palm_cover"/>
      </contact>
        """
        if include_cover
        else ""
    )
    return f"""
    <mujoco model="{prefix}_hand">
      <worldbody>
        <body name="{prefix}_mount" pos="0 0 0.3">
          <freejoint/>
          <geom type="box" size="0.02 0.02 0.01" mass="0.1"/>
          {cover_body}
          <body name="{prefix}_finger" pos="0 0 -0.04">
            <joint name="{prefix}_finger_joint" type="hinge" axis="0 1 0" range="0 1.2"/>
            <geom type="capsule" fromto="0 0 0 0 0 -0.05" size="0.008" mass="0.03"/>
          </body>
        </body>
      </worldbody>
      {exclude_block}
    </mujoco>
    """


def _make_mini_rig(tmp_path, *, include_right_cover: bool = True, swap_mounts: bool = False) -> HumanoidOptions:
    body_path = tmp_path / "body.xml"
    left_path = tmp_path / "left_hand.xml"
    right_path = tmp_path / "right_hand.xml"
    body_path.write_text(_BODY_MJCF, encoding="utf-8")
    left_path.write_text(_hand_mjcf("left", include_cover=True), encoding="utf-8")
    right_path.write_text(_hand_mjcf("right", include_cover=include_right_cover), encoding="utf-8")

    body_opts = RobotOptions(
        file=str(body_path),
        is_fixed_base=False,
        dofs_name=["left_shoulder_joint", "right_shoulder_joint"],
        default_dofs_kp={"left_shoulder_joint": 50.0, "right_shoulder_joint": 50.0},
        default_dofs_kd={"left_shoulder_joint": 5.0, "right_shoulder_joint": 5.0},
        default_dofs_armature={"left_shoulder_joint": 0.02, "right_shoulder_joint": 0.02},
    )
    left_opts = RobotOptions(
        file=str(left_path),
        is_fixed_base=False,
        dofs_name=["l_finger_joint"],
        default_dofs_kp={"l_finger_joint": 3.0},
        default_dofs_kd={"l_finger_joint": 0.05},
        default_dofs_armature={"l_finger_joint": 0.001},
    )
    right_opts = RobotOptions(
        file=str(right_path),
        is_fixed_base=False,
        dofs_name=["r_finger_joint"],
        default_dofs_kp={"r_finger_joint": 3.0},
        default_dofs_kd={"r_finger_joint": 0.05},
        default_dofs_armature={"r_finger_joint": 0.001},
    )

    class _MiniRig(HumanoidOptions):
        robot: RobotOptions = Field(default_factory=lambda: body_opts.model_copy(deep=True))
        left_hand: RobotOptions = Field(default_factory=lambda: left_opts.model_copy(deep=True))
        right_hand: RobotOptions = Field(default_factory=lambda: right_opts.model_copy(deep=True))
        left_ee_link: str = "right_hand_mount" if swap_mounts else "left_hand_mount"
        right_ee_link: str = "left_hand_mount" if swap_mounts else "right_hand_mount"

    return _MiniRig()


def _ensure_eden_cpu() -> None:
    import genesis as gs

    if not gs._initialized:
        en.init(backend=gs.cpu)


def test_oli_wuji_preset_resolves_31_body_and_20_joints_per_hand():
    rig = OliWuji()
    assert len(rig.robot_dofs) == 31
    assert len(rig.left_hand_dofs) == 20
    assert len(rig.right_hand_dofs) == 20
    resolved = _resolve_audit_target("OliWuji", None, assembled=True)
    assert isinstance(resolved, OliWuji)


def test_assembled_audit_reports_inventory_hashes_welds_and_excludes(tmp_path):
    _ensure_eden_cpu()
    rig = _make_mini_rig(tmp_path)

    report = audit_composite(rig, thresholds=AuditThresholds(seconds=0.9), skip_dynamic=True)
    assert report.mode == "assembled"
    assert not report.failed, report.render()
    assert report.assembly is not None
    assert report.assembly["total_dofs"] == 4

    parts = report.assembly["parts"]
    assert parts["robot"]["dof_names"] == ["left_shoulder_joint", "right_shoulder_joint"]
    assert parts["left_hand"]["dof_names"] == ["l_finger_joint"]
    assert parts["right_hand"]["dof_names"] == ["r_finger_joint"]
    assert parts["robot"]["source_sha256"] and len(parts["robot"]["source_sha256"]) == 64
    assert ["l_mount", "l_palm_cover"] in parts["left_hand"]["excluded_contact_pairs"]
    assert any(c["link"] == "l_palm_cover" for c in parts["left_hand"]["cover_meshes"])
    assert parts["left_hand"]["kp"]["l_finger_joint"] == 3.0


def test_swapped_mounts_fail_by_name(tmp_path):
    _ensure_eden_cpu()
    rig = _make_mini_rig(tmp_path, swap_mounts=True)

    report = audit_composite(rig, skip_dynamic=True)
    weld_check = report.check("assembly_welds")
    assert weld_check.status == "fail"
    assert "left_hand" in weld_check.message
    assert "right_hand_mount" in weld_check.message


def test_missing_cover_fails_by_name(tmp_path):
    _ensure_eden_cpu()
    rig = _make_mini_rig(tmp_path, include_right_cover=False)

    report = audit_composite(
        rig,
        expected_covers={"left_hand": ["l_palm_cover"], "right_hand": ["r_palm_cover"]},
        skip_dynamic=True,
    )
    cover_check = report.check("assembly_covers")
    assert cover_check.status == "fail"
    assert "right_hand:r_palm_cover" in cover_check.message


def test_isolated_single_hand_pass_never_marks_assembly_verified(tmp_path):
    _ensure_eden_cpu()
    rig = _make_mini_rig(tmp_path)
    single_report = audit_entity(rig.right_hand, thresholds=AuditThresholds(seconds=0.9))
    assert single_report.mode == "single_entity"
    assert single_report.assembly is None
    assert single_report.as_dict()["mode"] == "single_entity"


def test_cli_composite_without_assembled_suggests_assembled_flag(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["eden", "audit", "OliWuji", "--result-json"])
    try:
        m.main()
        code = 0
    except SystemExit as exit_:
        code = exit_.code
    assert code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["reason_code"] == "composite_rig_not_single_entity"
    assert payload["next_actions"][0]["suggested_args"] == ["--assembled"]
