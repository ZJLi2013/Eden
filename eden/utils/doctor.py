"""Read-only environment and task preflight diagnostics (``eden doctor``).

Checks Python interpreter, imported paths, source vs installed distribution versions, Genesis API
compatibility, optional renderer stacks (e.g. Nyx), CUDA device visibility, and cached task assets
without initializing Genesis, building a scene, or downloading from the network.
"""

from __future__ import annotations

import glob
import importlib.util
import os
import platform
import sys
from typing import Any

from packaging.requirements import Requirement
from packaging.version import InvalidVersion, Version

from eden.utils.cli.result import CommandResult, NextAction
from eden.utils.distribution import (
    DISTRIBUTION_NAME,
    get_core_requirement,
    get_eden_source_version,
    get_extra_requirements,
    install_hint,
    installed_version,
)
from eden.utils.misc import get_assets_dir, get_eden_run_provenance

#: Built-in renderer names accepted by ``eden doctor --renderer``.
SUPPORTED_RENDERERS = ("rasterizer", "raytracer", "batch", "nyx")

#: Renderer -> (optional extra name or None, requires_cuda).
_RENDERER_SPECS: dict[str, tuple[str | None, bool]] = {
    "rasterizer": (None, False),
    "raytracer": (None, False),
    "batch": ("madrona", True),
    "nyx": ("nyx", True),
}


def _find_package_locations(module_name: str) -> list[str]:
    """Locate a top-level package on disk without importing it."""
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        return []
    if spec.submodule_search_locations:
        return [os.path.abspath(loc) for loc in spec.submodule_search_locations]
    if spec.origin:
        return [os.path.abspath(spec.origin)]
    return []


def check_python_and_paths() -> tuple[dict[str, Any], list[NextAction]]:
    """Report Python interpreter, imported ``eden`` path, ``genesis`` spec path, and asset root."""
    import eden

    eden_path = os.path.abspath(eden.__file__)
    genesis_locations = _find_package_locations("genesis")
    assets_error: str | None = None
    try:
        assets_dir = get_assets_dir()
    except ValueError as err:
        assets_dir = None
        assets_error = str(err)

    status = "fail" if assets_error else "pass"
    reason_code = "invalid_assets_dir" if assets_error else "ok"
    message = assets_error or f"Python {platform.python_version()} at {sys.executable}; eden={eden_path}"
    actions = [NextAction(summary="Export an absolute EDEN_ASSETS_DIR path")] if assets_error else []
    return (
        {
            "name": "python_and_paths",
            "status": status,
            "reason_code": reason_code,
            "message": message,
            "details": {
                "executable": sys.executable,
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "eden_file": eden_path,
                "genesis_locations": genesis_locations,
                "assets_dir": assets_dir,
                "eden_assets_dir_env": os.environ.get("EDEN_ASSETS_DIR"),
            },
        },
        actions,
    )


def check_eden_version() -> tuple[dict[str, Any], list[NextAction]]:
    """Compare source checkout version (``pyproject.toml``) against installed ``eden-world`` metadata."""
    provenance = get_eden_run_provenance()
    dist_version = provenance.get("version")
    source_version = get_eden_source_version()
    commit = provenance.get("commit")
    dirty = provenance.get("dirty")

    details = {
        "distribution": DISTRIBUTION_NAME,
        "distribution_version": dist_version,
        "source_version": source_version,
        "commit": commit,
        "dirty": dirty,
    }
    if source_version and dist_version and source_version != dist_version:
        return (
            {
                "name": "eden_version",
                "status": "fail",
                "reason_code": "eden_version_mismatch",
                "message": (
                    f"Source checkout declares {DISTRIBUTION_NAME} {source_version} (commit "
                    f"{commit[:7] if commit else 'unknown'}), but installed distribution metadata reports "
                    f"{dist_version}. Likely a PYTHONPATH source overlay over an older installed wheel."
                ),
                "details": details,
            },
            [
                NextAction(
                    summary="Install/sync this checkout into the active Python environment so metadata matches source",
                    command=["uv", "sync"],
                )
            ],
        )
    if source_version and not dist_version:
        return (
            {
                "name": "eden_version",
                "status": "warn",
                "reason_code": "eden_distribution_not_installed",
                "message": (
                    f"Running from source tree ({source_version}) without installed {DISTRIBUTION_NAME} metadata."
                ),
                "details": details,
            },
            [NextAction(summary="Install the checkout editable or run via `uv run`", command=["uv", "sync"])],
        )
    return (
        {
            "name": "eden_version",
            "status": "pass",
            "reason_code": "ok",
            "message": f"{DISTRIBUTION_NAME} {dist_version or source_version or 'unknown'}"
            + (f" ({commit[:7]})" if commit else ""),
            "details": details,
        },
        [],
    )


def check_genesis_api() -> tuple[dict[str, Any], list[NextAction]]:
    """Run Eden's disk-only Genesis API check plus compare installed ``genesis-world`` against Eden's pin."""
    from eden import _require_genesis_api

    locations = _find_package_locations("genesis")
    dist_ver = installed_version("genesis-world")
    declared_req_str = get_core_requirement("genesis-world")
    details: dict[str, Any] = {
        "genesis_locations": locations,
        "installed_version": dist_ver,
        "declared_requirement": declared_req_str,
    }

    if not locations:
        return (
            {
                "name": "genesis_api",
                "status": "fail",
                "reason_code": "genesis_not_installed",
                "message": "genesis-world is not installed in this Python environment.",
                "details": details,
            },
            [NextAction(summary="Sync Eden dependencies including genesis-world", command=["uv", "sync"])],
        )

    try:
        _require_genesis_api()
    except ImportError as err:
        return (
            {
                "name": "genesis_api",
                "status": "fail",
                "reason_code": "genesis_api_incompatible",
                "message": str(err),
                "details": details,
            },
            [NextAction(summary="Install the genesis-world release Eden pins", command=["uv", "sync"])],
        )

    if declared_req_str and dist_ver:
        req = Requirement(declared_req_str)
        try:
            compatible = Version(dist_ver) in req.specifier
        except InvalidVersion:
            compatible = False
        if not compatible:
            return (
                {
                    "name": "genesis_api",
                    "status": "fail",
                    "reason_code": "genesis_version_mismatch",
                    "message": (
                        f"Installed genesis-world {dist_ver} does not satisfy Eden's declared requirement "
                        f"{declared_req_str!r}."
                    ),
                    "details": details,
                },
                [NextAction(summary=f"Install {declared_req_str}", command=["uv", "sync"])],
            )

    return (
        {
            "name": "genesis_api",
            "status": "pass",
            "reason_code": "ok",
            "message": f"genesis-world {dist_ver or 'unknown'} satisfies Eden's Genesis API check.",
            "details": details,
        },
        [],
    )


def _evaluate_extra(extra: str) -> tuple[dict[str, Any], list[NextAction]]:
    """Evaluate all requirements for optional extra ``extra`` against current platform & installed versions."""
    raw_reqs = get_extra_requirements(extra)
    if not raw_reqs:
        return (
            {
                "name": f"extra:{extra}",
                "status": "unknown",
                "reason_code": "unknown_extra",
                "message": f"No requirements metadata found for optional extra {extra!r}.",
                "details": {"extra": extra, "packages": []},
            },
            [],
        )

    env = {"platform_system": platform.system(), "sys_platform": sys.platform, "extra": extra}
    pkg_results: list[dict[str, Any]] = []
    blockers: list[str] = []
    unsupported_platform = False

    for entry in raw_reqs:
        req = Requirement(entry)
        marker_ok = True if req.marker is None else req.marker.evaluate(env)
        ver = installed_version(req.name)
        if not marker_ok:
            unsupported_platform = True
            pkg_results.append(
                {
                    "package": req.name,
                    "requirement": entry,
                    "installed_version": ver,
                    "status": "unsupported_platform",
                }
            )
            blockers.append(f"{req.name} is not supported on {platform.system()}")
            continue

        if ver is None:
            pkg_results.append(
                {
                    "package": req.name,
                    "requirement": entry,
                    "installed_version": None,
                    "status": "missing",
                }
            )
            blockers.append(f"{req.name} is not installed (requires {req.specifier or 'any'})")
            continue

        try:
            ok = Version(ver) in req.specifier
        except InvalidVersion:
            ok = False
        pkg_results.append(
            {
                "package": req.name,
                "requirement": entry,
                "installed_version": ver,
                "status": "ok" if ok else "incompatible",
            }
        )
        if not ok:
            blockers.append(f"{req.name} {ver} does not satisfy {req.specifier}")

    if blockers:
        if unsupported_platform and all(p["status"] == "unsupported_platform" for p in pkg_results):
            reason_code = "unsupported_platform"
            actions = [NextAction(summary=f"Run on a supported Linux host for the {extra!r} extra")]
        elif any(p["status"] == "incompatible" for p in pkg_results):
            reason_code = "renderer_dep_incompatible"
            actions = [NextAction(summary=f"Install matching {extra!r} extra: {install_hint(extra)}")]
        else:
            reason_code = "renderer_dep_missing"
            actions = [NextAction(summary=f"Install {extra!r} extra: {install_hint(extra)}")]
        return (
            {
                "name": f"extra:{extra}",
                "status": "fail",
                "reason_code": reason_code,
                "message": f"Extra {extra!r} is not ready: {'; '.join(blockers)}.",
                "details": {"extra": extra, "packages": pkg_results},
            },
            actions,
        )

    return (
        {
            "name": f"extra:{extra}",
            "status": "pass",
            "reason_code": "ok",
            "message": f"Extra {extra!r} requirements satisfied ({len(pkg_results)} package(s)).",
            "details": {"extra": extra, "packages": pkg_results},
        },
        [],
    )


def check_device_visibility(*, require_cuda: bool, check_torch: bool = True) -> tuple[dict[str, Any], list[NextAction]]:
    """Report CUDA visibility without initializing Genesis or launching a GPU kernel."""
    cuda_visible_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    nvidia_devs = sorted(glob.glob("/dev/nvidia*"))
    torch_cuda_available: bool | None = None
    device_count: int | None = None
    device_names: list[str] = []

    if check_torch:
        try:
            import torch

            torch_cuda_available = bool(torch.cuda.is_available())
            device_count = int(torch.cuda.device_count()) if torch_cuda_available else 0
            if torch_cuda_available:
                device_names = [torch.cuda.get_device_name(i) for i in range(device_count)]
        except (ImportError, RuntimeError, OSError):
            torch_cuda_available = None

    details = {
        "require_cuda": require_cuda,
        "cuda_visible_devices_env": cuda_visible_env,
        "dev_nvidia_nodes": nvidia_devs,
        "torch_cuda_available": torch_cuda_available,
        "cuda_device_count": device_count,
        "cuda_device_names": device_names,
    }

    if require_cuda and not torch_cuda_available:
        actions = [
            NextAction(
                summary=(
                    "Run in a host/container with CUDA GPU access (Eden cannot grant sandbox device access), "
                    "or pass --cpu for CPU-compatible tasks."
                )
            )
        ]
        return (
            {
                "name": "device_visibility",
                "status": "fail",
                "reason_code": "cuda_unavailable",
                "message": (
                    f"CUDA GPU required but 0 CUDA devices are visible "
                    f"(CUDA_VISIBLE_DEVICES={cuda_visible_env!r}, /dev/nvidia*={len(nvidia_devs)})."
                ),
                "details": details,
            },
            actions,
        )

    return (
        {
            "name": "device_visibility",
            "status": "pass",
            "reason_code": "ok",
            "message": (
                f"{device_count} CUDA device(s) visible ({', '.join(device_names)})."
                if torch_cuda_available
                else "CPU mode requested; CUDA GPU not required."
            ),
            "details": details,
        },
        [],
    )


def check_task_assets(task: str, *, offline: bool) -> tuple[dict[str, Any], list[NextAction]]:
    """Inspect whether ``task``'s scene entity assets are cached locally, without building a scene."""
    from eden.options.entities import EntityOptions
    from eden.tasks import TASK_REGISTRY
    from eden.utils.assets import inspect_asset_cache

    if task not in TASK_REGISTRY:
        return (
            {
                "name": "task_assets",
                "status": "fail",
                "reason_code": "unknown_task",
                "message": TASK_REGISTRY.missing_task_message(task),
                "details": {"task": task},
            },
            [NextAction(summary="List registered tasks", command=["eden", "list", "--json"])],
        )

    config = TASK_REGISTRY.build(task)
    entities = config.scene_options.named_entities()
    inspected: list[dict[str, Any]] = []
    missing_entries: list[dict[str, Any]] = []

    for entity_name, opts in sorted(entities.items()):
        if not isinstance(opts, EntityOptions) or not getattr(opts, "file", None):
            continue
        info = inspect_asset_cache(
            opts.file,
            registry=opts.registry,
            dataset=opts.dataset,
            local_dir=opts.resolve_local_dir(),
        )
        entry = {"entity": entity_name, **info}
        inspected.append(entry)
        if info["status"] != "ok":
            missing_entries.append(entry)

    effective_offline = offline or os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    details = {
        "task": task,
        "offline": effective_offline,
        "inspected_count": len(inspected),
        "missing_count": len(missing_entries),
        "assets": inspected,
    }

    if missing_entries:
        first = missing_entries[0]
        summary_parts = [
            f"{m['entity']}: file={m['file']!r}, dataset={m['repo_id']!r}, cache={m['local_dir']!r} "
            f"(transitive_deps={m['transitive_deps_status']})"
            for m in missing_entries[:3]
        ]
        if effective_offline:
            return (
                {
                    "name": "task_assets",
                    "status": "fail",
                    "reason_code": "offline_asset_missing",
                    "message": (
                        f"Offline mode enabled and {len(missing_entries)} asset(s) for task {task!r} are not "
                        f"cached locally: {'; '.join(summary_parts)}."
                    ),
                    "details": details,
                },
                [
                    NextAction(
                        summary=(
                            f"Pre-fetch assets while online into {first['local_dir']!r} or point "
                            "EDEN_ASSETS_DIR at an existing populated cache."
                        )
                    )
                ],
            )
        return (
            {
                "name": "task_assets",
                "status": "warn",
                "reason_code": "asset_not_cached",
                "message": (
                    f"{len(missing_entries)} asset(s) for task {task!r} are not cached locally and will require "
                    f"network download on first build: {'; '.join(summary_parts)}."
                ),
                "details": details,
            },
            [NextAction(summary="Pre-fetch assets or export EDEN_ASSETS_DIR before offline runs")],
        )

    return (
        {
            "name": "task_assets",
            "status": "pass",
            "reason_code": "ok",
            "message": f"All {len(inspected)} entity asset(s) for task {task!r} are cached locally.",
            "details": details,
        },
        [],
    )


def run_doctor(
    *,
    task: str | None = None,
    renderer: str | None = None,
    extras: tuple[str, ...] = (),
    offline: bool = False,
    cpu: bool = False,
    check_torch: bool = True,
) -> CommandResult:
    """Run read-only environment & task preflight checks and return a :class:`CommandResult`."""
    checks: list[dict[str, Any]] = []
    next_actions: list[NextAction] = []
    checks_executed: list[str] = []
    checks_skipped: list[str] = []

    def _record(check: dict[str, Any], actions: list[NextAction]) -> None:
        checks.append(check)
        checks_executed.append(str(check["name"]))
        next_actions.extend(actions)

    _record(*check_python_and_paths())
    _record(*check_eden_version())
    _record(*check_genesis_api())

    extras_to_check: list[str] = list(dict.fromkeys(extras))
    renderer_requires_cuda = False
    if renderer is not None:
        if renderer not in _RENDERER_SPECS:
            return CommandResult(
                command="doctor",
                status="invalid_input",
                reason_code="unknown_renderer",
                message=f"Unknown renderer {renderer!r}; expected one of {list(SUPPORTED_RENDERERS)}.",
                data={"supported_renderers": list(SUPPORTED_RENDERERS)},
            )
        renderer_extra, renderer_requires_cuda = _RENDERER_SPECS[renderer]
        if renderer_extra and renderer_extra not in extras_to_check:
            extras_to_check.insert(0, renderer_extra)

    if extras_to_check:
        for extra in extras_to_check:
            _record(*_evaluate_extra(extra))
    else:
        checks_skipped.append("renderer_or_extras")

    require_cuda = (not cpu) or renderer_requires_cuda
    _record(*check_device_visibility(require_cuda=require_cuda, check_torch=check_torch))

    if task is not None:
        _record(*check_task_assets(task, offline=offline))
    else:
        checks_skipped.append("task_assets")

    failed_checks = [c for c in checks if c["status"] == "fail"]
    unknown_checks = [c for c in checks if c["status"] == "unknown"]
    if failed_checks:
        primary_reason = str(failed_checks[0]["reason_code"])
        status = "invalid_input" if primary_reason == "unknown_task" else "blocked"
        msg = (
            f"Preflight blocked ({len(failed_checks)} failing check(s): {', '.join(c['name'] for c in failed_checks)})."
        )
    else:
        primary_reason = "ok"
        status = "ok"
        msg = f"Preflight passed ({len(checks_executed)} check(s) ran, {len(unknown_checks)} unknown)."

    return CommandResult(
        command="doctor",
        status=status,
        reason_code=primary_reason,
        message=msg,
        data={
            "task": task,
            "renderer": renderer,
            "offline": offline,
            "cpu": cpu,
            "checks_executed": checks_executed,
            "checks_skipped": checks_skipped,
        },
        checks=checks,
        next_actions=next_actions,
    )


def render_doctor_report(result: CommandResult) -> str:
    """Format a human-readable summary of a :func:`run_doctor` result."""
    lines = [result.message]
    width = max((len(c["name"]) for c in result.checks), default=8)
    for check in result.checks:
        lines.append(f"  {check['status'].upper():<7} {check['name']:<{width}}  {check['message']}")
    if result.next_actions:
        lines.append("Next actions:")
        for action in result.next_actions:
            cmd = f" (`{' '.join(action.command)}`)" if action.command else ""
            lines.append(f"  - {action.summary}{cmd}")
    return "\n".join(lines)
