"""``eden g1 mode``: prints the onboard mode, and changes it only on a confirmation the robot then echoes.

The robot is the one fake (the SDK's DDS channel and ``MotionSwitcherClient``); the command, its
parser and the mode helpers are real.
"""

from __future__ import annotations

import argparse

import pytest

from eden.extensions.deployment.utils import unitree_motion_mode, unitree_sdk2
from eden.utils.cli.devices import _configure_g1_mode, _run_g1_mode


class _Robot:
    def __init__(self, mode: str) -> None:
        self.mode = mode

    def CheckMode(self):
        return 0, {"form": "0", "name": self.mode}

    def ReleaseMode(self):
        self.mode = ""
        return 0, None

    def SelectMode(self, name):
        self.mode = name
        return 0, None


@pytest.fixture
def run(monkeypatch):
    """Run ``eden g1 mode <argv>`` against a robot in ``mode``; ``answer`` is typed at the prompt (None: no terminal)."""

    def _run(mode: str, *argv: str, answer: str | None = None) -> _Robot:
        robot = _Robot(mode)
        monkeypatch.setattr(unitree_sdk2, "init_unitree_channel", lambda interface=None: interface or "eth-test")
        monkeypatch.setattr(unitree_motion_mode, "open_motion_switcher", lambda timeout_s=5.0: robot)
        monkeypatch.setattr(unitree_motion_mode.time, "sleep", lambda _s: None)
        monkeypatch.setattr("sys.stdin.isatty", lambda: answer is not None)
        monkeypatch.setattr("builtins.input", lambda _prompt="": answer)
        parser = argparse.ArgumentParser()
        _configure_g1_mode(parser)
        try:
            _run_g1_mode(parser.parse_args(list(argv)))
        except SystemExit as exit_:
            robot.exit = exit_.code
        return robot

    return _run


def test_without_a_target_it_only_reports(run, capsys):
    robot = run("ai")
    assert robot.mode == "ai"
    assert "G1 on eth-test: onboard motion mode is 'ai'" in capsys.readouterr().out


def test_dev_releases_after_a_yes_and_prints_what_the_robot_reports(run, capsys):
    robot = run("ai", "dev", answer="yes")
    assert robot.mode == ""
    out = capsys.readouterr().out
    assert "the motors go limp" in out
    assert "Confirmed by the robot: onboard motion mode is now none (develop mode" in out


@pytest.mark.parametrize("answer", ["", "n", "y"])
def test_anything_but_yes_leaves_the_mode_alone(run, answer):
    robot = run("ai", "dev", answer=answer)
    assert robot.mode == "ai"
    assert robot.exit == "Not confirmed; the mode is unchanged."


def test_without_a_terminal_it_refuses_instead_of_assuming_yes(run):
    robot = run("ai", "dev")
    assert robot.mode == "ai"
    assert "no terminal to ask on" in robot.exit


def test_yes_flag_skips_the_prompt(run):
    assert run("ai", "dev", "--yes").mode == ""


def test_a_mode_name_selects_it(run, capsys):
    robot = run("", "ai", "--interface", "enp6s0", answer="yes")
    assert robot.mode == "ai"
    out = capsys.readouterr().out
    assert "G1 on enp6s0" in out
    assert "onboard motion mode is now 'ai'" in out


def test_asking_for_the_mode_it_is_already_in_changes_nothing_and_does_not_prompt(run, capsys):
    robot = run("", "dev")
    assert not hasattr(robot, "exit")
    assert "Already there" in capsys.readouterr().out


@pytest.mark.parametrize(("initial", "target"), [("ai", "dev"), ("", "ai")])
def test_reverted_mode_is_not_reported_as_success(run, monkeypatch, capsys, initial, target):
    check = _Robot.CheckMode
    observed_change = False

    def revert_after_first_confirmation(robot):
        nonlocal observed_change
        if observed_change:
            robot.mode = initial
        observed_change = robot.mode != initial
        return check(robot)

    monkeypatch.setattr(_Robot, "CheckMode", revert_after_first_confirmation)
    with pytest.raises(RuntimeError, match="robot now reports"):
        run(initial, target, "--yes")
    assert "Confirmed by the robot" not in capsys.readouterr().out


@pytest.mark.parametrize("new_mode", ["other", ""])
def test_release_refuses_a_changed_mode_after_confirmation(run, monkeypatch, new_mode):
    modes = iter(["ai", new_mode])
    monkeypatch.setattr(_Robot, "CheckMode", lambda self: (0, {"name": next(modes)}))
    monkeypatch.setattr(_Robot, "ReleaseMode", lambda self: pytest.fail("Unexpected release"))
    with pytest.raises(RuntimeError, match="Onboard mode changed"):
        run("ai", "dev", answer="yes")
