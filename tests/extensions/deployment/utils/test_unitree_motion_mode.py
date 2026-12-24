"""``eden.extensions.deployment.utils.unitree_motion_mode``: the onboard mode is read, changed, and re-read.

The SDK's ``MotionSwitcherClient`` is the hardware boundary, so it is the one fake: a robot that
holds a mode, answers ``CheckMode``, and takes (or ignores) ``ReleaseMode`` / ``SelectMode``.
"""

from __future__ import annotations

import pytest

from eden.extensions.deployment.utils.unitree_motion_mode import (
    read_motion_mode,
    release_motion_mode,
    select_motion_mode,
)


class _Robot:
    """``MotionSwitcherClient``: ``mode`` is what runs onboard; ``releases_needed`` requests clear it."""

    def __init__(self, mode: str = "", *, releases_needed: int = 1, check_code: int = 0, known=("ai",)) -> None:
        self.mode = mode
        self.releases_needed = releases_needed
        self.check_code = check_code
        self.known = known
        self.release_calls = 0

    def CheckMode(self):
        if self.check_code:
            return self.check_code, None
        return 0, {"form": "0", "name": self.mode}

    def ReleaseMode(self):
        self.release_calls += 1
        if self.release_calls >= self.releases_needed:
            self.mode = ""
        return 0, None

    def SelectMode(self, name):
        if name not in self.known:
            return 7002, None
        self.mode = name
        return 0, None


def _no_sleep(_seconds: float) -> None:
    pass


def test_an_empty_name_reads_as_no_mode_and_a_running_one_by_its_name():
    assert read_motion_mode(_Robot("")) is None
    assert read_motion_mode(_Robot("ai")) == "ai"


def test_an_unanswered_query_raises_rather_than_reading_as_no_mode():
    """A timeout must not look like develop mode: the deploy would go on to fight the onboard controller."""
    with pytest.raises(RuntimeError, match=r"did not answer the motion-mode query \(SDK code 3104\)"):
        read_motion_mode(_Robot("ai", check_code=3104))


def test_release_reports_the_mode_it_cleared_and_leaves_none_active():
    robot = _Robot("ai")
    assert release_motion_mode(robot, sleep=_no_sleep) == ["ai"]
    assert robot.mode == ""


def test_release_with_nothing_active_sends_no_request():
    robot = _Robot("")
    assert release_motion_mode(robot, sleep=_no_sleep) == []
    assert robot.release_calls == 0


def test_release_repeats_until_the_robot_reports_the_mode_gone():
    robot = _Robot("ai", releases_needed=3)
    assert release_motion_mode(robot, sleep=_no_sleep) == ["ai"]
    assert robot.release_calls == 3


def test_a_release_that_never_takes_raises_and_names_the_mode_and_the_fix():
    robot = _Robot("ai", releases_needed=99)
    with pytest.raises(RuntimeError, match=r"'ai' is still active after 2 release request") as err:
        release_motion_mode(robot, attempts=2, sleep=_no_sleep)
    assert robot.release_calls == 2
    assert "eden g1 mode dev" in str(err.value)


def test_select_enters_the_named_mode():
    robot = _Robot("")
    select_motion_mode(robot, "ai", sleep=_no_sleep)
    assert robot.mode == "ai"


def test_selecting_a_mode_the_robot_does_not_have_raises_with_the_mode_it_is_in():
    with pytest.raises(RuntimeError, match=r"did not enter the onboard motion mode 'walk' \(SDK code 7002\).*none"):
        select_motion_mode(_Robot(""), "walk", sleep=_no_sleep)


@pytest.mark.parametrize("result", [{}, {"name": None}, {"name": False}, {"name": 0}, []])
def test_malformed_reply_cannot_confirm_develop_mode(result, monkeypatch):
    robot = _Robot("ai")
    monkeypatch.setattr(robot, "CheckMode", lambda: (0, result))
    with pytest.raises(RuntimeError, match="Invalid motion-mode response"):
        release_motion_mode(robot, sleep=_no_sleep)
    assert robot.release_calls == 0


def test_retry_does_not_release_a_different_mode():
    robot = _Robot("ai", releases_needed=2)

    def change_mode(_seconds):
        robot.mode = "other"

    with pytest.raises(RuntimeError, match="Onboard mode changed"):
        release_motion_mode(robot, expected_mode="ai", sleep=change_mode)
    assert robot.release_calls == 1
    assert robot.mode == "other"
