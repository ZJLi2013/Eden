"""Tests for ``examples/examples_catalog.json``: it is current, stays out of the wheel, and round-trips."""

from __future__ import annotations

import json
import tomllib
from fnmatch import fnmatch
from pathlib import Path

import eden
from eden.utils.examples_catalog import (
    CATALOG_RESOURCE,
    EXAMPLES,
    REPO_ROOT,
    ExampleCatalog,
    ExampleSpec,
    render_catalog_json,
)


def test_the_checked_in_examples_catalog_is_current():
    assert CATALOG_RESOURCE.exists(), (
        f"{CATALOG_RESOURCE} is missing — run: uv run python -m eden.utils.examples_catalog"
    )
    live = ExampleCatalog()
    assert live.source == "filesystem"
    expected = render_catalog_json(live.specs())
    assert CATALOG_RESOURCE.read_text(encoding="utf-8") == expected, (
        f"{CATALOG_RESOURCE.relative_to(REPO_ROOT)} is stale — run: uv run python -m eden.utils.examples_catalog"
    )


def test_the_examples_catalog_lives_under_examples_and_is_not_packaged():
    """The catalog lives under ``examples/`` rather than ``eden/resources/`` because PyPI wheels omit examples."""
    eden_pkg = Path(eden.__file__).resolve().parent
    resource = CATALOG_RESOURCE.resolve()
    assert resource.is_relative_to(EXAMPLES.resolve()), f"{resource} is outside {EXAMPLES}"
    assert not resource.is_relative_to(eden_pkg), f"{resource} should not live inside the eden package"

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package_data = pyproject.get("tool", {}).get("setuptools", {}).get("package-data", {})
    resource_patterns = package_data.get("eden.resources", [])
    assert not any(fnmatch(resource.name, pat) for pat in resource_patterns), (
        f"[tool.setuptools.package-data] for 'eden.resources' should not ship {resource.name}"
    )


def test_bundled_records_round_trip_to_live_specs():
    live = {s.key: s for s in ExampleCatalog().specs()}
    raw = json.loads(CATALOG_RESOURCE.read_text(encoding="utf-8"))
    loaded = {spec.key: spec for spec in (ExampleSpec.from_dict(r) for r in raw)}
    assert loaded == live
