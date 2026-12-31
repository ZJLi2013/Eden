"""Shared machine-readable CLI result envelope for coding agents and automation.

Every command that adopts :class:`CommandResult` exposes ``--result-json [PATH]`` (defaulting to
stdout ``"-"`` when passed with no value). Existing human output and command-specific ``--json``
formats remain untouched for backwards compatibility.

This module uses only the standard library so importing it during CLI parser construction never
pulls ``torch`` or ``genesis``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Generator
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

#: Schema version of :class:`CommandResult` payloads.
RESULT_SCHEMA_VERSION = 1

ResultStatus = Literal["ok", "failed", "blocked", "invalid_input", "skipped"]


@dataclass(frozen=True)
class NextAction:
    """One concrete, machine-parseable follow-up or recovery action."""

    summary: str
    command: list[str] | None = None
    suggested_args: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CommandResult:
    """Uniform JSON envelope emitted on both success and failure by ``--result-json``.

    Parameters
    ----------
    command : str
        Subcommand name (e.g. ``"list"``, ``"smoke"``, ``"audit"``, ``"doctor"``).
    status : ResultStatus
        Machine-readable outcome distinguishing ``"ok"``, ``"failed"`` (check/execution failed),
        ``"blocked"`` (missing prerequisite/device/asset), ``"invalid_input"`` (bad arguments),
        and ``"skipped"``.
    reason_code : str
        Stable snake_case identifier a caller can branch on without regex-matching prose.
    message : str
        Human-readable one-line summary.
    data : dict[str, Any]
        Command-specific structured payload.
    checks : list[dict[str, Any]]
        Optional per-check breakdown (used by ``audit``, ``doctor``, etc.), preserving pass,
        warn, fail, skip, and unknown outcomes separately.
    artifacts : dict[str, str]
        Named paths to files written by the command (e.g. reports, logs, profiles).
    next_actions : list[NextAction]
        Ordered suggested recovery or next-step actions.
    schema_version : int
        Envelope schema version (currently ``1``).
    """

    command: str
    status: ResultStatus
    reason_code: str
    message: str
    data: dict[str, Any] = field(default_factory=dict)
    checks: list[dict[str, Any]] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)
    next_actions: list[NextAction] = field(default_factory=list)
    schema_version: int = RESULT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)

    def exit_code(self) -> int:
        """Canonical process exit code for :attr:`status`."""
        if self.status in ("ok", "skipped"):
            return 0
        if self.status == "invalid_input":
            return 2
        return 1

    def emit(self, destination: str | None = "-") -> None:
        """Write indented JSON to stdout (when ``destination`` is ``None`` or ``"-"``) or to a file."""
        payload = json.dumps(self.to_dict(), indent=2)
        if destination and destination != "-":
            with open(destination, "w", encoding="utf-8") as fh:
                fh.write(payload + "\n")
        else:
            print(payload)


def add_result_json_arg(parser: argparse.ArgumentParser) -> None:
    """Register ``--result-json [PATH]`` on ``parser``."""
    parser.add_argument(
        "--result-json",
        nargs="?",
        const="-",
        default=None,
        metavar="PATH",
        help="Emit a unified machine-readable JSON result envelope (to stdout by default, or to PATH). "
        "Keeps logs on stderr so stdout stays parseable.",
    )


def extract_result_json_arg(argv: list[str]) -> str | None:
    """Scan raw ``argv`` for ``--result-json [PATH]`` before argparse runs.

    Used by commands that need to emit a structured ``invalid_input`` envelope even if
    argument validation fails before normal command execution.
    """
    for idx, token in enumerate(argv):
        if token == "--result-json":
            if idx + 1 < len(argv) and not argv[idx + 1].startswith("-"):
                return argv[idx + 1]
            return "-"
        if token.startswith("--result-json="):
            value = token.split("=", 1)[1]
            return value or "-"
    return None


@contextmanager
def stdout_to_stderr_if(enabled: bool) -> Generator[None, None, None]:
    """Redirect Python ``sys.stdout`` writes to ``sys.stderr`` while ``enabled`` is True.

    Keeps banners, progress lines, and solver chatter off stdout when a command is emitting a
    JSON envelope on stdout.
    """
    if not enabled:
        yield
        return
    with redirect_stdout(sys.stderr):
        yield


def emit_and_exit(result: CommandResult, destination: str | None = "-") -> None:
    """Emit ``result`` and exit with its canonical status code (returns normally when exit code is 0)."""
    result.emit(destination)
    code = result.exit_code()
    if code != 0:
        raise SystemExit(code)


def parse_args_with_result_json(
    parser: argparse.ArgumentParser,
    argv: list[str],
    *,
    command: str,
    result_json: str | None,
) -> argparse.Namespace:
    """Run ``parser.parse_args(argv)``, emitting a structured ``invalid_input`` envelope on argparse errors."""
    if result_json is None:
        return parser.parse_args(argv)
    orig_error = parser.error

    def _structured_error(message: str):
        emit_and_exit(
            CommandResult(
                command=command,
                status="invalid_input",
                reason_code="invalid_arguments",
                message=message,
            ),
            result_json,
        )
        raise SystemExit(2)

    parser.error = _structured_error  # type: ignore[method-assign]
    try:
        return parser.parse_args(argv)
    finally:
        parser.error = orig_error  # type: ignore[method-assign]
