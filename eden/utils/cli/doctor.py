"""``eden doctor`` CLI command: read-only preflight checks for environment, renderer, GPU, and task assets."""

from __future__ import annotations

import argparse


def _configure_doctor(parser: argparse.ArgumentParser) -> None:
    from eden.utils.cli.result import add_result_json_arg

    parser.add_argument(
        "--task", default=None, help="Check cached assets for this registered task without building it."
    )
    parser.add_argument(
        "--renderer",
        choices=["rasterizer", "raytracer", "batch", "nyx"],
        default=None,
        help="Validate optional packages and device requirements for this renderer.",
    )
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        metavar="NAME",
        help="Validate installed versions for this optional extra (repeatable).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Treat uncached task assets as a hard blocker (never downloads).",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Indicate a CPU-only run (do not fail when CUDA is unavailable, unless the renderer requires GPU).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the structured doctor result envelope as JSON to stdout (alias for --result-json -).",
    )
    add_result_json_arg(parser)


def _run_doctor(args) -> None:
    from eden.utils.cli.result import emit_and_exit
    from eden.utils.doctor import render_doctor_report, run_doctor

    result = run_doctor(
        task=args.task,
        renderer=args.renderer,
        extras=tuple(args.extra),
        offline=bool(args.offline),
        cpu=bool(args.cpu),
    )

    dest = args.result_json if args.result_json is not None else ("-" if args.json else None)
    if dest is not None:
        emit_and_exit(result, dest)
        return

    print(render_doctor_report(result))
    code = result.exit_code()
    if code != 0:
        raise SystemExit(code)
