"""Examples catalog commands: list/filter the runnable examples under ``examples/``, and smoke-run one."""

from __future__ import annotations

import argparse
import shutil


def _configure_examples_smoke(parser: argparse.ArgumentParser) -> None:
    from eden.utils.cli.result import add_result_json_arg

    parser.add_argument("key", help="example key, e.g. 'recipes/physics/mpm_tutorial' (see 'eden examples list')")
    parser.add_argument("--timeout", type=int, default=900, help="per-example timeout in seconds (default: 900)")
    add_result_json_arg(parser)


def _run_examples_smoke(args) -> None:
    import sys

    from eden.utils.cli.result import CommandResult, NextAction, emit_and_exit
    from eden.utils.example_smoke import has_gpu, skip_reason, smoke_run
    from eden.utils.examples_catalog import CATALOG, EXAMPLES

    if not CATALOG.is_available:
        msg = (
            f"Examples catalog unavailable: directory {EXAMPLES} does not exist and no bundled catalog was found. "
            "Clone Eden or run `git sparse-checkout add examples` to run examples."
        )
        if args.result_json is not None:
            emit_and_exit(
                CommandResult(
                    command="examples smoke",
                    status="blocked",
                    reason_code="examples_catalog_unavailable",
                    message=msg,
                    next_actions=[
                        NextAction(
                            summary="Fetch examples directory", command=["git", "sparse-checkout", "add", "examples"]
                        )
                    ],
                ),
                args.result_json,
            )
            return
        print(msg, file=sys.stderr)
        sys.exit(1)

    try:
        spec = CATALOG.get(args.key)
    except KeyError as e:
        msg = str(e).strip("'")
        if args.result_json is not None:
            emit_and_exit(
                CommandResult(
                    command="examples smoke",
                    status="invalid_input",
                    reason_code="unknown_example",
                    message=msg,
                    next_actions=[
                        NextAction(summary="Browse available examples", command=["eden", "examples", "list", "--json"])
                    ],
                ),
                args.result_json,
            )
            return
        print(msg)
        sys.exit(2)

    reason = skip_reason(spec, has_gpu=has_gpu())
    if reason:
        if args.result_json is not None:
            emit_and_exit(
                CommandResult(
                    command="examples smoke",
                    status="blocked",
                    reason_code="example_unrunnable",
                    message=f"cannot smoke {spec.key}: {reason}",
                    data={"key": spec.key, "hardware": spec.hardware, "skip_reason": reason},
                ),
                args.result_json,
            )
            return
        print(f"cannot smoke {spec.key}: {reason}")
        sys.exit(2)

    if args.result_json is not None:
        result = smoke_run(spec, timeout=args.timeout, capture=True)
        emit_and_exit(
            CommandResult(
                command="examples smoke",
                status="ok" if result.returncode == 0 else "failed",
                reason_code="ok" if result.returncode == 0 else "smoke_failed",
                message=f"{spec.key}: {'PASS' if result.returncode == 0 else f'FAIL (exit {result.returncode})'}",
                data={
                    "key": spec.key,
                    "hardware": spec.hardware,
                    "returncode": result.returncode,
                    "stderr_tail": result.stderr[-2000:],
                },
            ),
            args.result_json,
        )
        return

    print(f"smoking {spec.key}  [{spec.hardware}]  (EDEN_SMOKE=1, timeout {args.timeout}s) ...")
    result = smoke_run(spec, timeout=args.timeout, capture=False)
    print("PASS" if result.returncode == 0 else f"FAIL (exit {result.returncode})")
    sys.exit(result.returncode)


def _configure_examples_list(parser: argparse.ArgumentParser) -> None:
    from eden.utils.cli.result import add_result_json_arg

    parser.add_argument("--tier", choices=["project", "policy", "recipe"], help="filter by tier")
    parser.add_argument(
        "--capability",
        metavar="TAG",
        help="filter by capability — a full 'namespace.leaf' tag (e.g. sensor.lidar) or just a namespace (e.g. sensor)",
    )
    parser.add_argument(
        "--hardware", choices=["cpu", "gpu", "gpu-fp64", "real-robot"], help="filter by hardware requirement"
    )
    parser.add_argument("--search", metavar="QUERY", help="substring search over key/purpose/capabilities")
    parser.add_argument("--json", action="store_true", help="emit JSON records instead of a table")
    add_result_json_arg(parser)


def _run_examples_list(args) -> None:
    import json
    import sys
    from dataclasses import asdict

    from eden.utils.cli.result import CommandResult, NextAction, emit_and_exit
    from eden.utils.examples_catalog import CATALOG, EXAMPLES

    source = CATALOG.source
    if source == "unavailable":
        hint = "Clone Eden or run `git sparse-checkout add examples` to browse examples."
        if args.result_json is not None:
            emit_and_exit(
                CommandResult(
                    command="examples list",
                    status="blocked",
                    reason_code="examples_catalog_unavailable",
                    message=f"Examples catalog unavailable: directory {EXAMPLES} does not exist and no bundled catalog was found.",
                    data={"examples_dir": str(EXAMPLES), "catalog_source": source, "examples": []},
                    next_actions=[NextAction(summary=hint, command=["git", "sparse-checkout", "add", "examples"])],
                ),
                args.result_json,
            )
            return
        if args.json:
            print(
                json.dumps(
                    {
                        "status": "catalog_unavailable",
                        "reason_code": "examples_catalog_unavailable",
                        "examples_dir": str(EXAMPLES),
                        "hint": hint,
                        "examples": [],
                    },
                    indent=2,
                )
            )
        else:
            print(
                f"Examples catalog unavailable: directory {EXAMPLES} does not exist and no bundled catalog "
                f"was found. {hint}",
                file=sys.stderr,
            )
        sys.exit(1)

    cap = cap_kind = None
    if args.capability:
        cap, cap_kind = (args.capability, None) if "." in args.capability else (None, args.capability)
    keys = CATALOG.names(tier=args.tier, capability=cap, capability_kind=cap_kind, hardware=args.hardware)
    if args.search is not None:
        try:
            matches = set(CATALOG.search(args.search))
        except ValueError as err:
            if args.result_json is not None:
                emit_and_exit(
                    CommandResult(
                        command="examples list",
                        status="invalid_input",
                        reason_code="empty_search_query",
                        message=f"eden examples list: {err}",
                    ),
                    args.result_json,
                )
                return
            print(f"eden examples list: {err}", file=sys.stderr)
            sys.exit(2)
        keys = [k for k in keys if k in matches]
    specs = [CATALOG.get(k) for k in keys]

    if args.result_json is not None:
        records = [{**asdict(s), "local_available": CATALOG.is_local_file_present(s)} for s in specs]
        emit_and_exit(
            CommandResult(
                command="examples list",
                status="ok",
                reason_code="ok" if records else "no_matches",
                message=f"Found {len(records)} example(s) (source: {source}).",
                data={"catalog_source": source, "count": len(records), "examples": records},
            ),
            args.result_json,
        )
        return

    if source == "bundled":
        print(
            f"Note: showing bundled examples catalog (examples/ is absent at {EXAMPLES}); "
            "scripts are not locally runnable here. Clone Eden or run `git sparse-checkout add examples` to fetch them.",
            file=sys.stderr,
        )

    if args.json:
        records = [{**asdict(s), "local_available": CATALOG.is_local_file_present(s)} for s in specs]
        print(json.dumps(records, indent=2))
        return

    if not specs:
        print("No examples match the given filters.")
        return

    # One capability per line so wrapping breaks at tag boundaries, not mid-token.
    rows = [(i, s.key, s.tier, s.hardware, "\n".join(s.capabilities), s.purpose) for i, s in enumerate(specs, 1)]

    try:
        from eden.utils.format import format_table

        # Wrap only Purpose to fit the terminal; capabilities already wrap per-tag.
        term_cols = shutil.get_terminal_size(fallback=(100, 24)).columns
        key_w = max(len("Example"), max(len(r[1]) for r in rows))
        cap_w = max(len("Capabilities"), max((len(c) for s in specs for c in s.capabilities), default=12))
        fixed = len("No.") + key_w + len("recipe") + len("real-robot") + cap_w + 18  # borders/padding
        table = format_table(
            f"Eden examples ({len(rows)})",
            ["No.", "Example", "Tier", "HW", "Capabilities", "Purpose"],
            rows,
            align={col: "l" for col in ("Example", "Capabilities", "Purpose")},
            max_width={"Purpose": max(20, term_cols - fixed)},
        )
        print(table)
    except ImportError:
        width = max(len(r[1]) for r in rows)
        for i, s in enumerate(specs, 1):
            print(f"  {i:>3}. {s.key:<{width}}  [{s.tier}/{s.hardware}]  {s.purpose}")
