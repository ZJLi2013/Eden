"""Tests for the shared ``--result-json`` machine-readable CLI envelope and ``eden list --json``."""

from __future__ import annotations

import json
import sys

import eden.__main__ as m
from eden.utils.cli.result import RESULT_SCHEMA_VERSION

FREE_BOX = """
<mujoco model="box">
  <worldbody>
    <body name="box" pos="0 0 0.5">
      <freejoint/>
      <geom type="box" size="0.05 0.04 0.03" mass="0.2"/>
    </body>
  </worldbody>
</mujoco>
"""


def _run_main(monkeypatch, *argv: str) -> int | None:
    monkeypatch.setattr(sys, "argv", ["eden", *argv])
    try:
        m.main()
    except SystemExit as exit_:
        return exit_.code
    return None


def test_eden_list_json_emits_task_records(monkeypatch, capsys):
    assert _run_main(monkeypatch, "list", "--tag", "manipulation", "--tag", "dexterous", "--json") is None
    records = json.loads(capsys.readouterr().out)
    assert records
    by_name = {r["name"]: r for r in records}
    assert "reorient" in by_name
    assert by_name["reorient"]["source"] == "eden"
    assert "dexterous" in by_name["reorient"]["tags"]


def test_eden_list_result_json_envelope(monkeypatch, capsys):
    assert _run_main(monkeypatch, "list", "--tag", "locomotion", "--tag", "deformable", "--result-json") is None
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == RESULT_SCHEMA_VERSION
    assert payload["command"] == "list"
    assert payload["status"] == "ok"
    assert payload["reason_code"] == "no_matches"
    assert payload["data"]["tasks"] == []


def test_eden_smoke_result_json_reports_invalid_task_without_prose_on_stdout(monkeypatch, capsys):
    assert _run_main(monkeypatch, "smoke", "--task", "definitely_not_a_task", "--result-json") == 2
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["schema_version"] == RESULT_SCHEMA_VERSION
    assert payload["command"] == "smoke"
    assert payload["status"] == "invalid_input"
    assert payload["reason_code"] == "unknown_task"
    assert payload["next_actions"][0]["command"] == ["eden", "list", "--json"]


def test_eden_audit_short_seconds_preserves_0_9_recommendation_in_envelope(monkeypatch, tmp_path, capsys):
    path = tmp_path / "box.xml"
    path.write_text(FREE_BOX, encoding="utf-8")

    assert _run_main(monkeypatch, "audit", str(path), "--seconds", "0.25", "--result-json") == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "audit"
    assert payload["status"] == "invalid_input"
    assert payload["reason_code"] == "invalid_duration"
    assert "--seconds 0.9" in payload["message"]
    assert payload["next_actions"][0]["suggested_args"] == ["--seconds", "0.9"]


def test_eden_audit_unknown_target_emits_structured_envelope(monkeypatch, capsys):
    assert _run_main(monkeypatch, "audit", "NoSuchEntityAnywhere", "--result-json") == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "audit"
    assert payload["status"] == "invalid_input"
    assert payload["reason_code"] == "invalid_target"
    assert "No entity options found" in payload["message"]


def test_eden_audit_success_and_failure_envelopes_keep_stdout_pure_json(monkeypatch, tmp_path, capsys):
    box = tmp_path / "box.xml"
    box.write_text(FREE_BOX, encoding="utf-8")
    raw_json = tmp_path / "raw_report.json"

    assert (
        _run_main(
            monkeypatch,
            "audit",
            str(box),
            "--cpu",
            "--seconds",
            "1.0",
            "--json",
            str(raw_json),
            "--result-json",
        )
        is None
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["reason_code"] == "ok"
    assert payload["artifacts"]["report_json"] == str(raw_json.resolve())
    assert any(c["name"] == "settle" and c["status"] == "pass" for c in payload["checks"])
    assert any(c["name"] == "hold" and c["status"] == "skip" for c in payload["checks"])
    assert "hold" in payload["data"]["skipped_checks"]

    ghost = tmp_path / "ghost.xml"
    ghost.write_text(FREE_BOX.replace('mass="0.2"/>', 'mass="0.2" contype="0" conaffinity="0"/>'), encoding="utf-8")
    out_env = tmp_path / "envelope.json"
    assert _run_main(monkeypatch, "audit", str(ghost), "--cpu", "--result-json", str(out_env)) == 1
    fail_payload = json.loads(out_env.read_text(encoding="utf-8"))
    assert fail_payload["status"] == "failed"
    assert fail_payload["reason_code"] == "audit_checks_failed"
    assert any(c["name"] == "collision" and c["status"] == "fail" for c in fail_payload["checks"])


def test_eden_examples_list_result_json(monkeypatch, capsys):
    assert _run_main(monkeypatch, "examples", "list", "--search", "nyx", "--hardware", "cpu", "--result-json") is None
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "examples list"
    assert payload["status"] == "ok"
    assert payload["reason_code"] == "no_matches"
    assert payload["data"]["examples"] == []


def test_eden_smoke_profile_result_json_writes_to_stdout_not_stderr(monkeypatch, tmp_path, capsys):
    import eden as en
    import eden.tasks.parser as task_parser
    import eden.utils.profiling as profiling

    monkeypatch.setattr(en, "init", lambda **kwargs: print("banner noise"))
    monkeypatch.setattr(task_parser, "get_task_config_from_args", lambda args, run_name=None: object())

    class _FakeReport:
        def render(self) -> str:
            return "fake report"

    out_path = tmp_path / "term_cost.json"
    monkeypatch.setattr(profiling, "run_smoke_profile", lambda *a, **kw: (_FakeReport(), out_path))

    assert _run_main(monkeypatch, "smoke", "--task", "reacher", "--cpu", "--profile", "--result-json") is None
    captured = capsys.readouterr()
    assert "banner noise" in captured.err
    payload = json.loads(captured.out)
    assert payload["command"] == "smoke"
    assert payload["status"] == "ok"
    assert payload["artifacts"]["term_cost"] == str(out_path)


def test_argparse_errors_emit_result_json_envelope(monkeypatch, capsys):
    assert _run_main(monkeypatch, "smoke", "--not-a-real-flag", "--result-json") == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "smoke"
    assert payload["status"] == "invalid_input"
    assert payload["reason_code"] == "invalid_arguments"

    assert _run_main(monkeypatch, "audit", "--seconds", "not_a_float", "--result-json") == 2
    audit_payload = json.loads(capsys.readouterr().out)
    assert audit_payload["command"] == "audit"
    assert audit_payload["status"] == "invalid_input"
    assert audit_payload["reason_code"] == "invalid_arguments"
