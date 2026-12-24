"""The Unitree onboard motion mode: read it, release it, select it, and check that the change took.

A Unitree robot boots with its own high-level controller running (``ai`` on a G1). Low-level
``LowCmd_`` control has to release it first: with both commanding the motors, every joint buzzes
and holds only a fraction of the commanded torque. "Develop" / "debug" mode on the remote is this
same state, no onboard mode active.

Every function takes the SDK's ``MotionSwitcherClient`` (or anything with its three calls), so the
logic is exercised without a robot. :func:`open_motion_switcher` builds the real one, and needs the
DDS channel up first (:func:`~eden.extensions.deployment.utils.unitree_sdk2.init_unitree_channel`):
the SDK raises an opaque ``AttributeError`` otherwise.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from eden.extensions.deployment.utils import unitree_sdk2

__all__ = [
    "open_motion_switcher",
    "read_motion_mode",
    "release_motion_mode",
    "select_motion_mode",
]

#: What to type to look at, or change, the mode by hand.
_MODE_COMMAND = "uv run eden g1 mode"


def open_motion_switcher(timeout_s: float = 5.0) -> Any:
    """The SDK's ``MotionSwitcherClient``, initialized. The DDS channel must already be up."""
    unitree_sdk2.ensure_unitree_sdk()
    client = unitree_sdk2.MotionSwitcherClient()
    client.SetTimeout(timeout_s)
    client.Init()
    return client


def read_motion_mode(client: Any) -> str | None:
    """The active onboard mode's name, or ``None`` when none is active (develop mode)."""
    code, result = client.CheckMode()
    if code != 0 or result is None:
        raise RuntimeError(
            f"The robot did not answer the motion-mode query (SDK code {code}), so whether its onboard "
            "controller is running is unknown. Check that the robot is on, that this machine is on its "
            "network (GS_UNITREE_NETWORK_INTERFACE names the interface), and that nothing else holds the "
            f"DDS domain; `{_MODE_COMMAND}` repeats the query. Do not skip this check: low-level control "
            "under a running onboard controller shakes every joint."
        )
    if not isinstance(result, dict) or not isinstance(result.get("name"), str):
        raise RuntimeError(  # noqa: TRY004 -- malformed SDK reply, not a caller argument
            f"Invalid motion-mode response {result!r}. Expected a string 'name' (empty for develop mode). "
            f"Cannot confirm controller state. Retry with `{_MODE_COMMAND}`."
        )
    return result["name"] or None


def release_motion_mode(
    client: Any,
    *,
    expected_mode: str | None = None,
    attempts: int = 5,
    settle_s: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
) -> list[str]:
    """Release the onboard mode and confirm none is left; returns the names released (empty if none was active).

    When expected_mode is set, only release that mode, including on retries.
    The motors stop holding the moment the release succeeds, so the robot has to be supported.
    """
    released: list[str] = []
    codes: list[int] = []
    while True:
        mode = read_motion_mode(client)
        if mode is None and codes:
            return released
        if expected_mode is not None and mode != expected_mode:
            raise RuntimeError(
                f"Onboard mode changed from {expected_mode!r} to {mode!r}. "
                f"Stopping release requests. Check the robot with `{_MODE_COMMAND}` before retrying."
            )
        if mode is None:
            return released
        if len(codes) == attempts:
            raise RuntimeError(
                f"The robot's onboard motion mode {mode!r} is still active after {attempts} release request(s) "
                f"(SDK codes {codes}). Low-level control would fight it: every joint shakes and holds a fraction "
                "of the commanded torque. Put the robot in damping (L2+B) on a hoist and retry with "
                f"`{_MODE_COMMAND} dev`; if it stays active, enter develop mode from the remote (L2+R2 in damping)."
            )
        code, _ = client.ReleaseMode()
        codes.append(code)
        if mode not in released:
            released.append(mode)
        sleep(settle_s)


def select_motion_mode(
    client: Any,
    name: str,
    *,
    settle_s: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Hand the motors to the onboard mode ``name`` (``ai`` on a G1) and confirm it is the active one."""
    code, _ = client.SelectMode(name)
    sleep(settle_s)
    mode = read_motion_mode(client)
    if mode != name:
        raise RuntimeError(
            f"The robot did not enter the onboard motion mode {name!r} (SDK code {code}): the active mode is "
            f"{'none' if mode is None else repr(mode)}. A G1's stock mode is 'ai'; if the name is right, release "
            f"first with `{_MODE_COMMAND} dev`, or power-cycle the robot, which boots into its stock mode."
        )
