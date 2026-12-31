"""Tests for ``eden.utils.doctor`` and the ``eden doctor`` CLI command."""

from __future__ import annotations

import json
import sys

import eden.__main__ as m
from eden.utils import doctor
from eden.utils.assets import inspect_asset_cache


def _run_doctor_cli(monkeypatch, *argv: str) -> int | None:
    monkeypatch.setattr(sys, "argv", ["eden", "doctor", *argv])
    try:
        m.main()
    except SystemExit as exit_:
        return exit_.code
    return None


def test_source_overlay_version_mismatch_is_detected(monkeypatch):
    monkeypatch.setattr(
        doctor,
        "get_eden_run_provenance",
        lambda: {"version": "0.1.0", "commit": "59ddacc0f6b2db14cac21145deaf09551ae4d905", "dirty": False},
    )
    monkeypatch.setattr(doctor, "get_eden_source_version", lambda: "0.1.3")

    check, actions = doctor.check_eden_version()
    assert check["status"] == "fail"
    assert check["reason_code"] == "eden_version_mismatch"
    assert check["details"]["source_version"] == "0.1.3"
    assert check["details"]["distribution_version"] == "0.1.0"
    assert actions


def test_incompatible_nyx_stack_identifies_old_renderer_and_missing_plugin(monkeypatch):
    monkeypatch.setattr(doctor.platform, "system", lambda: "Linux")
    monkeypatch.setattr(doctor, "installed_version", lambda name: "0.1.4" if name == "gs-nyx" else None)

    check, actions = doctor._evaluate_extra("nyx")
    assert check["status"] == "fail"
    assert check["reason_code"] == "renderer_dep_incompatible"
    by_pkg = {p["package"]: p for p in check["details"]["packages"]}
    assert by_pkg["gs-nyx"]["status"] == "incompatible"
    assert by_pkg["gs-nyx"]["installed_version"] == "0.1.4"
    assert by_pkg["gs-nyx-plugin"]["status"] == "missing"
    assert actions and "nyx" in actions[0].summary


def test_inaccessible_gpu_reports_cuda_unavailable(monkeypatch):
    class _FakeCuda:
        @staticmethod
        def is_available():
            return False

        @staticmethod
        def device_count():
            return 0

    class _FakeTorch:
        cuda = _FakeCuda()

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch())
    check, actions = doctor.check_device_visibility(require_cuda=True, check_torch=True)
    assert check["status"] == "fail"
    assert check["reason_code"] == "cuda_unavailable"
    assert check["details"]["cuda_device_count"] == 0
    assert actions


def test_offline_asset_miss_names_file_dataset_cache_and_marks_unknown_deps(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("EDEN_ASSETS_DIR", str(tmp_path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(
        doctor,
        "check_genesis_api",
        lambda: ({"name": "genesis_api", "status": "pass", "reason_code": "ok", "message": "ok", "details": {}}, []),
    )

    exit_code = _run_doctor_cli(monkeypatch, "--task", "reacher", "--cpu", "--offline", "--json")
    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "doctor"
    assert payload["status"] == "blocked"
    assert payload["reason_code"] == "offline_asset_missing"
    assert "task_assets" in payload["data"]["checks_executed"]

    asset_check = next(c for c in payload["checks"] if c["name"] == "task_assets")
    assert asset_check["status"] == "fail"
    assert asset_check["details"]["missing_count"] >= 1
    first_missing = next(a for a in asset_check["details"]["assets"] if a["status"] == "missing")
    assert first_missing["file"]
    assert first_missing["repo_id"] == "Kashu7100/eden_assets"
    assert str(tmp_path) in first_missing["local_dir"]
    assert first_missing["transitive_deps_status"] == "unknown"
    assert payload["next_actions"]


def test_inspect_asset_cache_checks_local_urdf_dependencies_read_only(tmp_path):
    urdf = tmp_path / "robot.urdf"
    urdf.write_text(
        '<robot name="r"><link name="base"><visual><geometry><mesh filename="meshes/base.obj"/></geometry></visual></link></robot>',
        encoding="utf-8",
    )
    info = inspect_asset_cache("robot.urdf", registry="Kashu7100", dataset="eden_assets", local_dir=str(tmp_path))
    assert info["status"] == "missing_dependencies"
    assert info["transitive_deps_status"] == "checked"
    assert info["missing_dependencies"][0]["ref"] == "meshes/base.obj"

    mesh = tmp_path / "meshes" / "base.obj"
    mesh.parent.mkdir()
    mesh.write_text("# empty obj\n", encoding="utf-8")
    info_ok = inspect_asset_cache("robot.urdf", registry="Kashu7100", dataset="eden_assets", local_dir=str(tmp_path))
    assert info_ok["status"] == "ok"


def test_unknown_extra_stays_marked_unknown():
    check, actions = doctor._evaluate_extra("no_such_extra_anywhere")
    assert check["status"] == "unknown"
    assert check["reason_code"] == "unknown_extra"
    assert actions == []


def test_evaluate_extra_handles_wheel_metadata_extra_marker(monkeypatch):
    monkeypatch.setattr(doctor.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        doctor,
        "get_extra_requirements",
        lambda extra: ['gs-nyx==0.2.0; platform_system == "Linux" and extra == "nyx"'],
    )
    monkeypatch.setattr(doctor, "installed_version", lambda name: "0.2.0" if name == "gs-nyx" else None)

    check, actions = doctor._evaluate_extra("nyx")
    assert check["status"] == "pass"
    assert check["reason_code"] == "ok"
    assert actions == []


def test_doctor_cpu_mode_passes_when_environment_is_healthy(monkeypatch, capsys):
    monkeypatch.setattr(
        doctor,
        "check_eden_version",
        lambda: ({"name": "eden_version", "status": "pass", "reason_code": "ok", "message": "ok", "details": {}}, []),
    )
    monkeypatch.setattr(
        doctor,
        "check_genesis_api",
        lambda: ({"name": "genesis_api", "status": "pass", "reason_code": "ok", "message": "ok", "details": {}}, []),
    )

    assert _run_doctor_cli(monkeypatch, "--cpu", "--json") is None
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert "task_assets" in payload["data"]["checks_skipped"]
    assert "python_and_paths" in payload["data"]["checks_executed"]
