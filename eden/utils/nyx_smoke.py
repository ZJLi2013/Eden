"""Headless 2-frame moving-image verification and subprocess smoke driver for Nyx rendering.

Pure image checks (:func:`verify_moving_frames`) validate frame dimensions, visible non-blank
geometry, and pixel-level movement between two frames captured with a fixed camera and a known
object displacement. :func:`run_nyx_smoke` runs the bounded Nyx probe in a child subprocess so
native crashes preserve the last reached stage marker and stderr output, while returning an
explicit ``blocked`` result when CUDA or matching Nyx packages are unavailable.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from eden.utils.examples_catalog import REPO_ROOT

#: Prefix printed to stderr by the Nyx smoke script at each lifecycle stage.
STAGE_PREFIX = "NYX_SMOKE_STAGE:"

#: Default bounded headless Nyx recipe.
DEFAULT_NYX_SMOKE_SCRIPT = REPO_ROOT / "examples" / "recipes" / "rendering" / "minimal_nyx.py"

_STAGE_RE = re.compile(r"^NYX_SMOKE_STAGE:([A-Za-z0-9_.-]+)$", re.MULTILINE)


class NyxFrameVerificationError(ValueError):
    """Raised when a rendered Nyx frame pair fails dimension, visibility, or motion checks."""

    def __init__(self, reason_code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.details = details or {}


def verify_moving_frames(
    frame0: np.ndarray,
    frame1: np.ndarray,
    *,
    expected_res: tuple[int, int],
    min_std: float = 1.0,
    min_mean_diff: float = 0.25,
    expected_roi: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Verify two RGB frames show expected dimensions, visible geometry, and motion between frames.

    Parameters
    ----------
    frame0 : np.ndarray
        First RGB image array of shape ``(H, W, 3)`` (uint8 or float in ``[0, 1]``/``[0, 255]``).
    frame1 : np.ndarray
        Second RGB image array of shape ``(H, W, 3)`` after a known object displacement.
    expected_res : tuple[int, int]
        Expected ``(width, height)`` resolution as passed to ``NyxCameraOptions(res=...)``.
    min_std : float
        Minimum channel-averaged standard deviation (on 0–255 scale) proving non-blank geometry.
    min_mean_diff : float
        Minimum mean absolute pixel difference (on 0–255 scale) proving the scene moved.
    expected_roi : tuple[int, int, int, int], optional
        Optional ``(y0, y1, x0, x1)`` region of interest where movement must occur.

    Returns
    -------
    dict[str, Any]
        Diagnostic metrics (``shape``, ``frame0_std``, ``frame1_std``, ``mean_abs_diff``,
        ``changed_fraction``, ``roi_mean_abs_diff``).
    """
    expected_w, expected_h = expected_res
    expected_shape = (expected_h, expected_w, 3)

    arr0 = np.asarray(frame0)
    arr1 = np.asarray(frame1)
    if arr0.shape != expected_shape or arr1.shape != expected_shape:
        raise NyxFrameVerificationError(
            "wrong_dimensions",
            f"Expected RGB frame shape {expected_shape} for res={expected_res}, "
            f"got frame0={arr0.shape} and frame1={arr1.shape}.",
            {
                "expected_shape": list(expected_shape),
                "frame0_shape": list(arr0.shape),
                "frame1_shape": list(arr1.shape),
            },
        )

    f0 = arr0.astype(np.float32)
    f1 = arr1.astype(np.float32)
    if not (np.isfinite(f0).all() and np.isfinite(f1).all()):
        raise NyxFrameVerificationError("non_finite_pixels", "Rendered frames contain NaN or Inf pixel values.")

    # Normalize float [0, 1] images onto a [0, 255] scale so thresholds stay consistent across dtypes.
    if np.issubdtype(arr0.dtype, np.floating) and float(max(f0.max(), f1.max())) <= 1.0:
        f0 = f0 * 255.0
        f1 = f1 * 255.0

    std0 = float(f0.std())
    std1 = float(f1.std())
    if std0 < min_std or std1 < min_std:
        raise NyxFrameVerificationError(
            "blank_frame",
            f"Rendered frame appears blank or uniform (std0={std0:.3f}, std1={std1:.3f}, min_std={min_std}).",
            {"frame0_std": std0, "frame1_std": std1, "min_std": min_std},
        )

    diff_map = np.abs(f1 - f0).mean(axis=-1)
    mean_diff = float(diff_map.mean())
    changed_fraction = float((diff_map > 1.0).mean())

    roi_diff = mean_diff
    if expected_roi is not None:
        y0, y1, x0, x1 = expected_roi
        roi_diff = float(diff_map[y0:y1, x0:x1].mean())

    if mean_diff < min_mean_diff or roi_diff < min_mean_diff:
        raise NyxFrameVerificationError(
            "static_frame",
            f"No movement detected between frame 0 and frame 1 "
            f"(mean_abs_diff={mean_diff:.4f}, roi_mean_abs_diff={roi_diff:.4f}, threshold={min_mean_diff}).",
            {"mean_abs_diff": mean_diff, "roi_mean_abs_diff": roi_diff, "changed_fraction": changed_fraction},
        )

    return {
        "shape": list(expected_shape),
        "frame0_std": std0,
        "frame1_std": std1,
        "mean_abs_diff": mean_diff,
        "roi_mean_abs_diff": roi_diff,
        "changed_fraction": changed_fraction,
    }


@dataclass(frozen=True)
class NyxSmokeResult:
    """Structured outcome of :func:`run_nyx_smoke`."""

    status: Literal["ok", "failed", "blocked"]
    reason_code: str
    message: str
    last_stage: str | None = None
    returncode: int | None = None
    details: dict[str, Any] = field(default_factory=dict)
    stderr_tail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_last_stage(stderr_text: str) -> str | None:
    matches = _STAGE_RE.findall(stderr_text)
    return matches[-1] if matches else None


def run_nyx_smoke(
    *,
    timeout: int = 120,
    script_path: Path | None = None,
    cwd: Path | None = None,
    skip_preflight: bool = False,
) -> NyxSmokeResult:
    """Run the bounded headless Nyx moving-image smoke probe in a child subprocess.

    Pre-checks CUDA visibility and the ``nyx`` extra unless ``skip_preflight=True`` (used by unit
    tests exercising subprocess stage capture on synthetic scripts).
    """
    if not skip_preflight:
        from eden.utils.doctor import _evaluate_extra, check_device_visibility

        extra_check, _ = _evaluate_extra("nyx")
        if extra_check["status"] == "fail":
            return NyxSmokeResult(
                status="blocked",
                reason_code=str(extra_check["reason_code"]),
                message=str(extra_check["message"]),
                details=dict(extra_check["details"]),
            )
        gpu_check, _ = check_device_visibility(require_cuda=True)
        if gpu_check["status"] == "fail":
            return NyxSmokeResult(
                status="blocked",
                reason_code=str(gpu_check["reason_code"]),
                message=str(gpu_check["message"]),
                details=dict(gpu_check["details"]),
            )

    target = Path(script_path) if script_path is not None else DEFAULT_NYX_SMOKE_SCRIPT
    if not target.is_file():
        return NyxSmokeResult(
            status="blocked",
            reason_code="smoke_script_missing",
            message=f"Nyx smoke script not found at {target}.",
            details={"script_path": str(target)},
        )

    try:
        proc = subprocess.run(
            [sys.executable, str(target)],
            cwd=cwd,
            env={**os.environ, "EDEN_SMOKE": "1"},
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stderr_str = (
            exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        )
        stage = _extract_last_stage(stderr_str)
        return NyxSmokeResult(
            status="failed",
            reason_code="timeout",
            message=f"Nyx smoke timed out after {timeout}s (last stage: {stage or 'unknown'}).",
            last_stage=stage,
            returncode=None,
            stderr_tail=stderr_str[-2000:],
        )

    stage = _extract_last_stage(proc.stderr)
    if proc.returncode != 0:
        return NyxSmokeResult(
            status="failed",
            reason_code="subprocess_crashed" if proc.returncode < 0 else "subprocess_failed",
            message=f"Nyx smoke exited {proc.returncode} (last stage: {stage or 'unknown'}).",
            last_stage=stage,
            returncode=proc.returncode,
            stderr_tail=proc.stderr[-2000:],
        )

    return NyxSmokeResult(
        status="ok",
        reason_code="ok",
        message=f"Nyx smoke passed (last stage: {stage or 'shutdown'}).",
        last_stage=stage,
        returncode=0,
        stderr_tail=proc.stderr[-2000:],
    )
