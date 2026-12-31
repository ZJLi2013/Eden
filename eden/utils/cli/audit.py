"""Asset audit command: ``eden audit [<entity-or-file>] [--task <task> [--entity <name>]]``.

The checks live in :mod:`eden.utils.asset_audit`. This module parses the arguments through the shared task parser
(so ``--task``, ``--config``, ``--override``, the task's variant flags and ``--cpu`` behave as in ``eden smoke``),
picks the entity to audit, runs the checks, prints the report and sets the exit status (1 when a check fails).

The entity comes from one of two places:

- a target: an entity name or registry key, or an asset file. With ``--task`` it is audited at that task's
  physics, without it at ``EnvOptions()``'s.
- ``--task`` alone: the task's own scene entity named ``--entity`` (default ``robot``), at the task's physics, so
  both come from the config the task builds. An entity the task welds to another (a composite rig's gripper, an
  ``attachments_dict`` child) declares a free base for its weld; audited alone, it gets back the base its parent
  gives it in the task (see :func:`_as_held`).
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Generator
from contextlib import contextmanager

#: The scene entity ``eden audit --task`` audits when ``--entity`` is not given.
DEFAULT_TASK_ENTITY = "robot"


class AuditArgumentError(ValueError):
    """An argument of ``eden audit`` names nothing it can audit; the command reports it as a usage error.

    Raised only where the arguments are judged (an unknown name, a missing or unsupported file, a composite rig, a
    base the asset cannot take, a scene entity the task lacks). Any other exception keeps its traceback.
    """


@contextmanager
def _argument_errors(*types: type[Exception]) -> Generator[None, None, None]:
    """Re-raise exactly the exceptions ``types`` from the block as :class:`AuditArgumentError`."""
    try:
        yield
    except types as err:
        raise AuditArgumentError(err.args[0]) from err


def _resolve_audit_target(target: str, fixed_base: bool | None, *, assembled: bool = False):
    """Entity options for ``target``: an asset file when it exists or ends in a known suffix, else an entity name.

    ``fixed_base`` pins or frees the base; ``None`` keeps the declaration (an entity's class, or what
    :func:`~eden.utils.asset_audit.options_for_file` reads from a file). When ``assembled=True``, a
    :class:`~eden.options.entities.CompositeEntityOptions` target is returned directly for
    :func:`~eden.utils.asset_audit.audit_composite`.
    """
    from eden.options.catalog import base_follows_is_fixed_base, find_entity_or_rig_options
    from eden.options.entities import CompositeEntityOptions
    from eden.utils.asset_audit import ASSET_FILE_SUFFIXES, check_asset_file, check_auditable, options_for_file

    if os.path.isfile(target) or target.lower().endswith(ASSET_FILE_SUFFIXES):
        if assembled:
            raise AuditArgumentError(
                f"eden audit: --assembled applies to a composite rig, not raw asset file {target!r}."
            )
        with _argument_errors(FileNotFoundError, ValueError):
            check_asset_file(target)
        return options_for_file(target, fixed_base=fixed_base)

    with _argument_errors(ValueError):  # the catalog's "no entity options found", with its suggestions
        options_cls = find_entity_or_rig_options(target)
    options = options_cls()
    if assembled:
        if not isinstance(options, CompositeEntityOptions):
            raise AuditArgumentError(
                f"eden audit: --assembled expects a composite rig; {target!r} is a single {type(options).__name__}. "
                "Drop --assembled to audit it directly."
            )
        return options
    with _argument_errors(TypeError):  # a composite rig names its parts; a terrain or a soft body is refused
        check_auditable(options, target)
    if fixed_base is None or fixed_base == options.is_fixed_base:
        return options
    if not base_follows_is_fixed_base(options):
        flag = "--fixed-base" if fixed_base else "--free-base"
        raise AuditArgumentError(
            f"eden audit: {flag} cannot change {target!r}: its MJCF ({options.file}) declares the base itself "
            f"(is_fixed_base={options.is_fixed_base}). Drop {flag}, or audit a copy of the file whose root body "
            "has the joint you want."
        )
    # Through the constructor, where a primitive reconciles ``fixed`` with ``is_fixed_base``.
    return options_cls(is_fixed_base=fixed_base)


def _welds(scene_options) -> dict[str, str]:
    """Scene entity name -> the entity it is welded to: the scene's ``attachments_dict`` and every rig's own welds."""
    from eden.options.entities import CompositeEntityOptions

    welds = {child: spec[0] for child, spec in scene_options.attachments_dict.items()}
    for value in (scene_options.model_extra or {}).values():
        if isinstance(value, CompositeEntityOptions):
            welds.update({child: spec[0] for child, spec in value.attachments().items()})
    return welds


def _as_held(options):
    """A welded entity's options with the base its parent gives it in the task, and whether that base is fixed.

    A part welded to an arm declares ``is_fixed_base=False`` so the weld can carry it, but in the task its base never
    moves on its own. Built alone that declaration would drop it, or contradict an MJCF whose root has no free joint,
    so it is pinned wherever the flag reaches the asset; a plain MJCF keeps the base its file declares.
    """
    from eden.options.catalog import base_follows_is_fixed_base
    from eden.options.entities import PrimitiveOptions
    from eden.utils.asset_audit import mjcf_has_free_root

    if base_follows_is_fixed_base(options):
        fixed = True
    else:
        fixed = not mjcf_has_free_root(options.fetch_asset(options.resolve_runtime_file()))
    update = {"is_fixed_base": fixed}
    if isinstance(options, PrimitiveOptions):
        update["fixed"] = fixed  # a primitive's own switch, kept in step with is_fixed_base
    return options.model_copy(deep=True, update=update), fixed


def _task_entity_options(config, task: str, entity: str):
    """The options of scene entity ``entity`` in the built task ``config``, and the label to report it under.

    Composite rigs are expanded into their parts. A welded entity comes back as :func:`_as_held` makes it, and its
    label says so.
    """
    from eden.utils.asset_audit import check_auditable

    entities = config.scene_options.named_entities()
    if entity not in entities:
        raise AuditArgumentError(
            f"eden audit: task {task!r} has no scene entity {entity!r}; its entities are {sorted(entities)}. "
            f"Pass one with --entity, or name an entity or asset file as the target."
        )
    label = f"{task}:{entity}"
    with _argument_errors(TypeError):  # a terrain, a soft body or a grouped entity is refused
        check_auditable(entities[entity], label)
    parent = _welds(config.scene_options).get(entity)
    if parent is None:
        return entities[entity], label
    options, fixed = _as_held(entities[entity])
    return options, f"{label} (welded to {parent}; audited alone with a {'fixed' if fixed else 'free'} base)"


def _audit_usage_error(
    parser: argparse.ArgumentParser,
    result_json: str | None,
    message: str,
    *,
    reason_code: str = "invalid_arguments",
    next_actions: list | None = None,
) -> None:
    """Emit a structured ``invalid_input`` envelope when ``--result-json`` is active, else ``parser.error``."""
    if result_json is not None:
        from eden.utils.cli.result import CommandResult, emit_and_exit

        emit_and_exit(
            CommandResult(
                command="audit",
                status="invalid_input",
                reason_code=reason_code,
                message=message,
                next_actions=next_actions or [],
            ),
            result_json,
        )
    parser.error(message)


def _parse_args(extra_args: list[str]):
    """Parse and check ``eden audit``'s arguments: ``(parser, args, thresholds)``, or exit 2 with a usage message."""
    import math

    from eden.tasks import TASK_REGISTRY
    from eden.tasks.parser import get_task_argparser
    from eden.utils.asset_audit import AuditThresholds
    from eden.utils.cli.result import (
        NextAction,
        add_result_json_arg,
        extract_result_json_arg,
        parse_args_with_result_json,
    )

    result_json_hint = extract_result_json_arg(extra_args)
    parser = get_task_argparser(
        description="Build one entity alone on a ground plane and check it for physics problems.",
        argv=extra_args,
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Entity name or registry key (e.g. ur5e, YCB003CrackerBox), or a path to a URDF / MJCF / USD / mesh "
        "file. Omit it with --task to audit the task's own scene entity.",
    )
    parser.add_argument(
        "--entity",
        default=None,
        help=f"With --task and no target: the scene entity to audit (default: {DEFAULT_TASK_ENTITY}).",
    )
    base = parser.add_mutually_exclusive_group()
    base.add_argument(
        "--fixed-base",
        dest="fixed_base",
        action="store_const",
        const=True,
        help="Pin the target's base (a URDF arm needs this).",
    )
    base.add_argument(
        "--free-base",
        dest="fixed_base",
        action="store_const",
        const=False,
        help="Free the target's base, so the settle check drops it.",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=2.0,
        help="Simulated time for the settle and hold checks (default: 2.0; at least about 0.85, so the drop and the "
        "landing finish before the graded rest window).",
    )
    parser.add_argument(
        "--assembled",
        action="store_true",
        help="Audit a composite rig (e.g. OliWuji, ur5e_2f85) assembled with all its parts and welds.",
    )
    parser.add_argument("--json", default=None, help="Also write the report as JSON to this path.")
    add_result_json_arg(parser)
    args = parse_args_with_result_json(parser, extra_args, command="audit", result_json=result_json_hint)
    result_json = args.result_json if args.result_json is not None else result_json_hint

    # The shared task parser adds these for the commands that train or replay; the audit has no use for them.
    unused = [flag for flag, value in (("--checkpoint", args.checkpoint), ("--run_name", args.run_name)) if value]
    if unused:
        verb = "does" if len(unused) == 1 else "do"
        _audit_usage_error(
            parser,
            result_json,
            f"{' and '.join(unused)} {verb} nothing in eden audit, which loads no policy and writes no run.",
            reason_code="unsupported_flag",
        )
    if args.target is None and not args.task:
        _audit_usage_error(
            parser,
            result_json,
            "name an entity or asset file to audit, or pass --task to audit the task's own entity.",
            reason_code="missing_target",
        )
    if args.task and args.task not in TASK_REGISTRY:
        _audit_usage_error(
            parser, result_json, TASK_REGISTRY.missing_task_message(args.task), reason_code="unknown_task"
        )
    if args.entity is not None and (args.target is not None or not args.task):
        _audit_usage_error(
            parser,
            result_json,
            "--entity picks a scene entity of --task; it cannot be combined with a target.",
            reason_code="conflicting_flags",
        )
    if args.target is None and args.fixed_base is not None:
        _audit_usage_error(
            parser,
            result_json,
            "--fixed-base / --free-base apply to a target; a task's entity is audited as the task builds it.",
            reason_code="conflicting_flags",
        )
    if args.json:
        json_dir = os.path.dirname(os.path.abspath(args.json))
        if not os.path.isdir(json_dir):
            _audit_usage_error(
                parser,
                result_json,
                f"--json {args.json!r}: the directory {json_dir!r} does not exist.",
                reason_code="missing_output_dir",
            )
    try:
        thresholds = AuditThresholds(seconds=args.seconds)
    except ValueError as err:
        next_actions = []
        default_min = AuditThresholds().min_seconds
        if args.seconds is not None and not math.isnan(args.seconds) and 0 < args.seconds < default_min:
            recommended = math.ceil(default_min * 10) / 10
            next_actions.append(
                NextAction(
                    summary=f"Pass --seconds {recommended} (or larger) so the drop and landing finish before grading.",
                    suggested_args=["--seconds", str(recommended)],
                )
            )
        _audit_usage_error(
            parser,
            result_json,
            str(err),
            reason_code="invalid_duration",
            next_actions=next_actions,
        )
    return parser, args, thresholds


def _resolve(parser: argparse.ArgumentParser, args):
    """The entity to audit, the physics to audit it at, and its report label: ``(options, env_options, label)``."""
    from eden.options.entities import CompositeEntityOptions
    from eden.tasks.parser import get_task_config_from_args
    from eden.utils.cli.result import NextAction

    config = get_task_config_from_args(args) if args.task else None
    try:
        if args.target is not None:
            options, label = _resolve_audit_target(args.target, args.fixed_base, assembled=args.assembled), args.target
        elif args.assembled:
            composites = {
                k: v
                for k, v in (config.scene_options.model_extra or {}).items()
                if isinstance(v, CompositeEntityOptions)
            }
            chosen = args.entity or DEFAULT_TASK_ENTITY
            if chosen not in composites:
                raise AuditArgumentError(
                    f"eden audit --assembled: task {args.task!r} has no composite rig named {chosen!r}; "
                    f"composite rigs in this task: {sorted(composites)}."
                )
            options, label = composites[chosen], f"{args.task}:{chosen}"
        else:
            options, label = _task_entity_options(config, args.task, args.entity or DEFAULT_TASK_ENTITY)
    except AuditArgumentError as err:
        msg = str(err)
        is_composite = "composite rig" in msg
        reason_code = "composite_rig_not_single_entity" if is_composite else "invalid_target"
        next_actions = (
            [
                NextAction(
                    summary="Re-run with --assembled to audit the welded composite rig", suggested_args=["--assembled"]
                )
            ]
            if is_composite
            else []
        )
        _audit_usage_error(parser, args.result_json, msg, reason_code=reason_code, next_actions=next_actions)
    return options, (config.env_options if config is not None else None), label


def audit_command(extra_args: list[str]) -> None:
    """Parse ``eden audit``'s arguments, audit the chosen entity, print the report; exit 1 when a check fails.

    Every argument is checked before Eden initializes or anything is built.
    """
    from eden.utils.cli.result import CommandResult, emit_and_exit, stdout_to_stderr_if

    parser, args, thresholds = _parse_args(extra_args)
    options, env_options, label = _resolve(parser, args)

    try:
        with stdout_to_stderr_if(args.result_json == "-"):
            # ``eden`` is already imported (through ``eden.tasks`` in the parsing), so genesis loads after it as required.
            import genesis as gs

            import eden as en
            from eden.options.entities import CompositeEntityOptions
            from eden.utils.asset_audit import audit_composite, audit_entity

            en.init(backend=gs.cpu if args.cpu else gs.gpu)
            if isinstance(options, CompositeEntityOptions):
                report = audit_composite(options, env_options=env_options, target=label, thresholds=thresholds)
            else:
                report = audit_entity(options, env_options=env_options, target=label, thresholds=thresholds)
            if args.result_json is None:
                print(report.render())
            if args.json:
                report.to_json(args.json)
                if args.result_json is None:
                    print(f"Report written to {args.json}")
    except Exception as exc:
        if args.result_json is None:
            raise
        err_name = type(exc).__name__
        is_offline_or_missing = isinstance(exc, FileNotFoundError) or "LocalEntryNotFoundError" in err_name
        emit_and_exit(
            CommandResult(
                command="audit",
                status="blocked" if is_offline_or_missing else "failed",
                reason_code="missing_prerequisite" if is_offline_or_missing else f"runtime_error:{err_name}",
                message=f"{err_name}: {exc}",
                data={"target": label, "assembled": bool(args.assembled), "cpu": bool(args.cpu)},
            ),
            args.result_json,
        )
        return

    if args.result_json is not None:
        report_dict = report.as_dict()
        artifacts = {"report_json": os.path.abspath(args.json)} if args.json else {}
        skipped = [c["name"] for c in report_dict["checks"] if c["status"] == "skip"]
        failed = [c["name"] for c in report_dict["checks"] if c["status"] == "fail"]
        data: dict[str, object] = {
            "target": report_dict["target"],
            "mode": report_dict["mode"],
            "failed": report_dict["failed"],
            "physics": report_dict["physics"],
            "skipped_checks": skipped,
        }
        if "assembly" in report_dict:
            data["assembly"] = report_dict["assembly"]
        emit_and_exit(
            CommandResult(
                command="audit",
                status="failed" if report.failed else "ok",
                reason_code="audit_checks_failed" if report.failed else "ok",
                message=(
                    f"Audit of {label} failed ({len(failed)} check(s): {', '.join(failed)})."
                    if report.failed
                    else f"Audit of {label} passed ({len(skipped)} skipped)."
                ),
                data=data,
                checks=report_dict["checks"],
                artifacts=artifacts,
            ),
            args.result_json,
        )
        return

    if report.failed:
        raise SystemExit(1)
