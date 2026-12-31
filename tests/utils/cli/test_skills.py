"""Exercise the public discovery contract against Eden's real workflow files."""

import json
import re
import sys
from pathlib import Path

import pytest
import yaml

from eden.__main__ import main


def test_skills_list(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["eden", "skills", "list", "--json"])
    main()
    catalog = json.loads(capsys.readouterr().out)
    root = Path(catalog["root"])
    assert (Path(catalog["package"]) / "__init__.py").is_file()
    assert (root / "docs/guides/terms.md").is_file()
    assert (root / ".agents/rules/hardware-safety.md").is_file()
    assert [entry["name"] for entry in catalog["skills"]] == [
        "eden-asset-audit",
        "eden-hardware-bringup",
        "eden-iterate",
        "eden-manipulation",
        "eden-rl-task",
        "eden-sim2sim",
        "mjlab-to-eden",
        "wire-vla",
        "writing-eden-terms",
    ]
    for entry in catalog["skills"]:
        path = Path(entry["path"])
        assert path == root / ".agents/skills" / entry["name"] / "SKILL.md"
        content = path.read_text(encoding="utf-8")
        for reference in re.findall(r"(?:docs/|examples/|\.agents/)[\w./-]+?\.(?:md|py)\b", content):
            assert (root / reference).is_file(), f"{entry['name']} needs {reference}"
        header = yaml.safe_load(content.split("---", 2)[1])
        assert entry["name"] == header["name"]
        assert entry["description"] == header["description"]


@pytest.mark.parametrize("name", ["eden-iterate", "eden-sim2sim", "eden-hardware-bringup"])
def test_show_includes_hardware_rule(name, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["eden", "skills", "show", name])
    main()
    output = capsys.readouterr().out
    assert f"name: {name}" in output
    assert "Approval for one command does not extend to the next." in output


def test_hand_demos_are_separate_from_read_only_checks(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["eden", "skills", "show", "eden-hardware-bringup"])
    main()
    output = capsys.readouterr().out
    checks, motion = output.split("**Physical motion.**")
    assert "real_g1_states.py" in checks
    for demo in ("real_xhand.py", "real_wuji_hand2.py"):
        assert demo not in checks and demo in motion
    assert "Never run either as a state check" in motion
    assert motion.index("wait for explicit confirmation") < motion.index("eden deploy --task")


@pytest.mark.parametrize(
    ("name", "project_step"),
    [("wire-vla", "my_project/policies/"), ("eden-rl-task", "eden.tasks"), ("mjlab-to-eden", "my_project/tasks/")],
)
def test_project_workflows_have_external_targets(name, project_step, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["eden", "skills", "show", name])
    main()
    output = capsys.readouterr().out
    assert project_step in output
    if "tests/" in output:
        assert output.index("Eden checkout only") < output.index("tests/")


def test_show_rejects_paths(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["eden", "skills", "show", "../code-review"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    output = capsys.readouterr()
    assert not output.out
    assert "eden-rl-task" in output.err
