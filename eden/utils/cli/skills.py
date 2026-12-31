"""Discover Eden workflows from the active installation or source checkout."""

import argparse
import json
import sys
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parents[2]
_BUNDLE = _PACKAGE / "resources/workflows"
_ROOT = _BUNDLE if _BUNDLE.is_dir() else _PACKAGE.parent


def _skills() -> dict[str, Path]:
    directory = _ROOT / ".agents/skills"
    paths = {
        path.parent.name: path
        for path in directory.glob("*/SKILL.md")
        if path.parent.name.startswith("eden-")
        or path.parent.name in {"mjlab-to-eden", "wire-vla", "writing-eden-terms"}
    }
    if not paths:
        raise SystemExit(f"No Eden workflows found in {directory}. Reinstall eden-world or restore the checkout.")
    return dict(sorted(paths.items()))


def _configure_skills_list(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="Include absolute skill and reference paths")


def _run_skills_list(args) -> None:
    import yaml

    entries = []
    for name, path in _skills().items():
        header = yaml.safe_load(path.read_text(encoding="utf-8").split("---", 2)[1])
        entries.append({"name": name, "description": header["description"], "path": str(path)})
    if args.json:
        print(json.dumps({"root": str(_ROOT), "package": str(_PACKAGE), "skills": entries}))
    else:
        for entry in entries:
            print(f"{entry['name']}  {entry['description']}")


def _configure_skills_show(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("name", help="Workflow name from 'eden skills list'")


def _run_skills_show(args) -> None:
    skills = _skills()
    if args.name not in skills:
        print(f"Unknown Eden skill {args.name!r}. Choose from {', '.join(skills)}.", file=sys.stderr)
        raise SystemExit(2)
    content = skills[args.name].read_text(encoding="utf-8")
    if _ROOT == _BUNDLE:
        print("Installed Eden: work in your own project. Treat packaged files as read-only references.")
        print("Skip Eden checkout-only steps and use your project's tests.\n")
    print(content, end="")
    print(f"\nResolve .agents/, docs/ and examples/ under {_ROOT} and eden/ under {_PACKAGE.parent}.")
    if ".agents/rules/hardware-safety.md" in content:
        print((_ROOT / ".agents/rules/hardware-safety.md").read_text(encoding="utf-8"))
