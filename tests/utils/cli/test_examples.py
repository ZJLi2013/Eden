"""Tests for ``eden examples list`` and ``eden examples smoke`` through ``eden.__main__.main``."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

import eden.__main__ as m
from eden.utils import example_smoke, examples_catalog
from eden.utils.examples_catalog import ExampleCatalog, render_catalog_json

_MINIMAL_NYX_SRC = Path(__file__).resolve().parents[3] / "examples" / "recipes" / "rendering" / "minimal_nyx.py"


def _run_examples(monkeypatch, *argv: str) -> int | None:
    """Run ``eden examples <argv>`` in-process and return the ``SystemExit`` code, or ``None``."""
    monkeypatch.setattr(sys, "argv", ["eden", "examples", *argv])
    try:
        m.main()
    except SystemExit as exit_:
        return exit_.code
    return None


@pytest.fixture
def single_nyx_catalog(tmp_path, monkeypatch):
    """Isolated checkout containing only ``examples/recipes/rendering/minimal_nyx.py``."""
    dest = tmp_path / "examples" / "recipes" / "rendering" / "minimal_nyx.py"
    dest.parent.mkdir(parents=True)
    shutil.copy2(_MINIMAL_NYX_SRC, dest)
    monkeypatch.setattr(examples_catalog, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(examples_catalog, "EXAMPLES", tmp_path / "examples")
    monkeypatch.setattr(examples_catalog, "CATALOG", ExampleCatalog())
    monkeypatch.setattr(example_smoke, "REPO_ROOT", tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    ("extra_args", "expected_count"),
    [
        (["--hardware", "cpu"], 0),
        (["--search", "nyx", "--hardware", "cpu"], 0),
        (["--search", "nyx", "--tier", "policy"], 0),
        (["--search", "nyx", "--capability", "sensor.lidar"], 0),
        (["--search", "nyx", "--hardware", "gpu", "--tier", "recipe", "--capability", "render.nyx"], 1),
        (["--search", "nyx"], 1),
        (["--capability", "render"], 1),
    ],
    ids=[
        "hardware-cpu",
        "search-and-hardware-cpu",
        "search-and-tier-policy",
        "search-and-capability-lidar",
        "search-and-all-matching-filters",
        "search-alone",
        "capability-namespace-alone",
    ],
)
def test_search_intersects_all_filters_on_isolated_catalog(
    single_nyx_catalog, monkeypatch, capsys, extra_args, expected_count
):
    """``--search`` must combine with ``--tier``, ``--capability``, and ``--hardware`` instead of bypassing them."""
    assert _run_examples(monkeypatch, "list", "--json", *extra_args) is None
    records = json.loads(capsys.readouterr().out)
    assert len(records) == expected_count
    if expected_count:
        assert records[0]["key"] == "recipes/rendering/minimal_nyx"
        assert records[0]["local_available"] is True


@pytest.mark.parametrize(
    ("extra_args", "predicate"),
    [
        (["--search", "nyx", "--hardware", "cpu"], lambda r: r["hardware"] == "cpu"),
        (["--search", "nyx", "--tier", "recipe"], lambda r: r["tier"] == "recipe"),
        (["--search", "nyx", "--capability", "render.nyx"], lambda r: "render.nyx" in r["capabilities"]),
        (
            ["--search", "nyx", "--capability", "sensor"],
            lambda r: any(c.startswith("sensor.") for c in r["capabilities"]),
        ),
        (
            ["--search", "nyx", "--hardware", "gpu", "--tier", "recipe", "--capability", "render.nyx"],
            lambda r: r["hardware"] == "gpu" and r["tier"] == "recipe" and "render.nyx" in r["capabilities"],
        ),
    ],
)
def test_full_catalog_every_row_satisfies_every_supplied_filter(monkeypatch, capsys, extra_args, predicate):
    """On the full checkout catalog, every returned record matches both ``--search`` and all facet filters."""
    assert _run_examples(monkeypatch, "list", "--json", *extra_args) is None
    records = json.loads(capsys.readouterr().out)
    for row in records:
        haystack = " ".join([row["key"], row["purpose"], *row["capabilities"]]).lower()
        assert "nyx" in haystack
        assert predicate(row)


def test_empty_search_query_exits_two(single_nyx_catalog, monkeypatch, capsys):
    assert _run_examples(monkeypatch, "list", "--search", "   ", "--json") == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "empty search query" in captured.err


def test_absent_examples_and_absent_bundle_reports_catalog_unavailable(tmp_path, monkeypatch, capsys):
    """Absent ``examples/`` with no bundled catalog fails loudly instead of silently returning ``[]`` with exit 0."""
    monkeypatch.setattr(examples_catalog, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(examples_catalog, "EXAMPLES", tmp_path / "examples")
    monkeypatch.setattr(examples_catalog, "CATALOG_RESOURCE", tmp_path / "no_such_bundle.json")
    monkeypatch.setattr(examples_catalog, "CATALOG", ExampleCatalog())

    assert _run_examples(monkeypatch, "list", "--json") == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "catalog_unavailable"
    assert payload["reason_code"] == "examples_catalog_unavailable"
    assert payload["examples"] == []
    assert "sparse-checkout" in payload["hint"]

    # Text mode reports on stderr and exits 1 too.
    assert _run_examples(monkeypatch, "list") == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Examples catalog unavailable" in captured.err


def test_actual_zero_matches_differs_from_unavailable_catalog(single_nyx_catalog, monkeypatch, capsys):
    """A valid catalog whose filters match zero examples returns ``[]`` and exits 0."""
    assert _run_examples(monkeypatch, "list", "--json", "--hardware", "cpu") is None
    captured = capsys.readouterr()
    assert json.loads(captured.out) == []
    assert captured.err == ""


def test_bundled_catalog_lists_examples_and_marks_locally_unrunnable(tmp_path, monkeypatch, capsys):
    """In a wheel install or sparse checkout without ``examples/``, the bundled catalog serves discovery while
    reporting ``local_available: false`` and refusing ``eden examples smoke`` with a clear checkout hint.
    """
    live_specs = [examples_catalog.CATALOG.get("recipes/rendering/minimal_nyx")]
    bundle = tmp_path / "examples_catalog.json"
    bundle.write_text(render_catalog_json(live_specs), encoding="utf-8")

    monkeypatch.setattr(examples_catalog, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(examples_catalog, "EXAMPLES", tmp_path / "examples")
    monkeypatch.setattr(examples_catalog, "CATALOG_RESOURCE", bundle)
    monkeypatch.setattr(examples_catalog, "CATALOG", ExampleCatalog())
    monkeypatch.setattr(example_smoke, "REPO_ROOT", tmp_path)

    assert _run_examples(monkeypatch, "list", "--json", "--search", "nyx") is None
    captured = capsys.readouterr()
    records = json.loads(captured.out)
    assert len(records) == 1
    assert records[0]["key"] == "recipes/rendering/minimal_nyx"
    assert records[0]["local_available"] is False
    assert "bundled examples catalog" in captured.err

    # Available in the bundled catalog, but not locally runnable because the file is absent on disk.
    assert _run_examples(monkeypatch, "smoke", "recipes/rendering/minimal_nyx") == 2
    smoke_out = capsys.readouterr().out
    assert "example file not present locally" in smoke_out
    assert "sparse-checkout" in smoke_out
