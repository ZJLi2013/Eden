"""Tests for ``eden.utils.nyx_smoke`` and ``minimal_nyx.py`` smoke-gate instrumentation."""

from __future__ import annotations

import numpy as np
import pytest

from eden.utils import doctor, example_smoke
from eden.utils.examples_catalog import CATALOG
from eden.utils.nyx_smoke import (
    NyxFrameVerificationError,
    run_nyx_smoke,
    verify_moving_frames,
)


def _draw_disk(res: tuple[int, int], center: tuple[int, int], radius: int = 12) -> np.ndarray:
    w, h = res
    yy, xx = np.ogrid[:h, :w]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    mask = (xx - center[0]) ** 2 + (yy - center[1]) ** 2 <= radius**2
    img[mask] = (230, 80, 150)
    return img


def test_verify_moving_frames_passes_on_displaced_object():
    res = (80, 60)
    f0 = _draw_disk(res, center=(30, 30))
    f1 = _draw_disk(res, center=(50, 30))

    metrics = verify_moving_frames(f0, f1, expected_res=res, expected_roi=(15, 45, 15, 65))
    assert metrics["shape"] == [60, 80, 3]
    assert metrics["mean_abs_diff"] > 1.0
    assert metrics["changed_fraction"] > 0.0


def test_verify_moving_frames_rejects_static_image():
    res = (80, 60)
    f0 = _draw_disk(res, center=(30, 30))
    with pytest.raises(NyxFrameVerificationError) as excinfo:
        verify_moving_frames(f0, f0.copy(), expected_res=res)
    assert excinfo.value.reason_code == "static_frame"


def test_verify_moving_frames_rejects_blank_image():
    res = (80, 60)
    blank = np.zeros((60, 80, 3), dtype=np.uint8)
    with pytest.raises(NyxFrameVerificationError) as excinfo:
        verify_moving_frames(blank, blank, expected_res=res)
    assert excinfo.value.reason_code == "blank_frame"


def test_verify_moving_frames_rejects_wrong_dimensions():
    f0 = _draw_disk((80, 60), center=(30, 30))
    f1 = _draw_disk((80, 60), center=(50, 30))
    with pytest.raises(NyxFrameVerificationError) as excinfo:
        verify_moving_frames(f0, f1, expected_res=(320, 240))
    assert excinfo.value.reason_code == "wrong_dimensions"


def test_run_nyx_smoke_preserves_failing_stage_and_stderr_from_subprocess(tmp_path):
    script = tmp_path / "failing_probe.py"
    script.write_text(
        "import sys\n"
        "print('NYX_SMOKE_STAGE:init', file=sys.stderr, flush=True)\n"
        "print('NYX_SMOKE_STAGE:frame_0', file=sys.stderr, flush=True)\n"
        "print('unresolved reference warning: mat_42', file=sys.stderr, flush=True)\n"
        "sys.exit(3)\n",
        encoding="utf-8",
    )
    res = run_nyx_smoke(script_path=script, skip_preflight=True)
    assert res.status == "failed"
    assert res.returncode == 3
    assert res.last_stage == "frame_0"
    assert "unresolved reference warning" in res.stderr_tail


def test_run_nyx_smoke_reports_blocked_when_gpu_unavailable(monkeypatch):
    monkeypatch.setattr(
        doctor,
        "_evaluate_extra",
        lambda extra: (
            {"name": f"extra:{extra}", "status": "pass", "reason_code": "ok", "message": "ok", "details": {}},
            [],
        ),
    )
    monkeypatch.setattr(
        doctor,
        "check_device_visibility",
        lambda *, require_cuda, check_torch=True: (
            {
                "name": "device_visibility",
                "status": "fail",
                "reason_code": "cuda_unavailable",
                "message": "0 CUDA devices visible",
                "details": {"cuda_device_count": 0},
            },
            [],
        ),
    )

    res = run_nyx_smoke()
    assert res.status == "blocked"
    assert res.reason_code == "cuda_unavailable"


def test_minimal_nyx_passes_is_smoke_marker_gate(monkeypatch):
    spec = CATALOG.get("recipes/rendering/minimal_nyx")
    monkeypatch.setattr(example_smoke, "_dep_installed", lambda dep: True)
    assert example_smoke.skip_reason(spec, has_gpu=True) is None
    assert example_smoke.skip_reason(spec, has_gpu=False) == "needs a CUDA GPU"
