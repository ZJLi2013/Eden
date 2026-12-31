"""Device commands: gello, metaquest, pico, wuji, and the Unitree G1's onboard motion mode.

Handlers lazily import their (optional-dependency) backends so a plain
``eden --help`` never pays for them.
"""

from __future__ import annotations

import argparse
import sys


def _run_gello_calibrate(extra_args: list[str]) -> None:
    from eden.utils.devices.gello.calibration import calibrate_gello_leader

    calibrate_gello_leader(extra_args)


def _run_gello_leader(extra_args: list[str]) -> None:
    from eden.utils.devices.gello.leader import run_gello_leader

    run_gello_leader(extra_args)


def _run_metaquest_bridge(extra_args: list[str]) -> None:
    from eden.utils.devices.metaquest.xr_bridge import main as run_xr_bridge

    run_xr_bridge(extra_args)


def _run_pico_bridge(extra_args: list[str]) -> None:
    from eden.utils.devices.pico.bridge import main as run_pico_bridge

    run_pico_bridge(extra_args)


def _run_wuji_scan(extra_args: list[str]) -> None:
    from eden.utils.devices.wuji.monitor import main as run_wuji

    raise SystemExit(run_wuji(["scan", *extra_args]))


def _run_wuji_monitor(extra_args: list[str]) -> None:
    from eden.utils.devices.wuji.monitor import main as run_wuji

    raise SystemExit(run_wuji(["monitor", *extra_args]))


def _configure_g1_mode(parser: argparse.ArgumentParser) -> None:
    def interface_name(value: str) -> str:
        if not value.strip():
            raise argparse.ArgumentTypeError(
                "Provide a nonblank interface name or omit --interface for auto-detection."
            )
        return value

    # Only the full --yes flag can skip the operator prompt.
    parser.allow_abbrev = False
    parser.add_argument(
        "target",
        nargs="?",
        help="Omit to print the active onboard mode. 'dev' releases it (develop mode: nothing onboard commands the "
        "motors, which low-level control needs). Any other name selects that onboard mode; a G1's stock one is 'ai'.",
    )
    parser.add_argument(
        "--interface",
        type=interface_name,
        help="Network interface the robot is on (default: GS_UNITREE_NETWORK_INTERFACE, else the first wired one up).",
    )
    parser.add_argument("--timeout", type=float, default=5.0, help="Seconds to wait for each answer (default 5).")
    parser.add_argument("--yes", action="store_true", help="Change the mode without asking for confirmation.")


def _run_g1_mode(args: argparse.Namespace) -> None:
    from eden.extensions.deployment.utils.unitree_motion_mode import (
        open_motion_switcher,
        read_motion_mode,
        release_motion_mode,
        select_motion_mode,
    )
    from eden.extensions.deployment.utils.unitree_sdk2 import init_unitree_channel

    def describe(mode: str | None) -> str:
        if mode is None:
            return "none (develop mode: ready for low-level control)"
        return f"{mode!r} (the onboard controller commands the motors)"

    interface = init_unitree_channel(args.interface)
    client = open_motion_switcher(args.timeout)
    current = read_motion_mode(client)
    print(f"G1 on {interface}: onboard motion mode is {describe(current)}")
    if args.target is None:
        return

    wanted = None if args.target == "dev" else args.target
    if wanted == current:
        print("Already there; nothing changed.")
        return

    if wanted is None:
        effect = (
            f"Releasing {current!r} stops the onboard controller: the motors go limp at once. The robot must hang "
            "on a hoist or lie down, with someone next to it."
        )
    else:
        effect = (
            f"Selecting {wanted!r} hands the motors to the onboard controller, and the remote drives the robot "
            "again. The robot must be supported, with someone next to it."
        )
    print(effect)
    if not args.yes:
        if not sys.stdin.isatty():
            raise SystemExit(
                "Refusing to change the G1's motion mode without a confirmation: no terminal to ask on. "
                "Run it in a terminal, or pass --yes once someone at the robot has confirmed it is supported."
            )
        if input("Type 'yes' to continue: ").strip().lower() != "yes":
            raise SystemExit("Not confirmed; the mode is unchanged.")

    if wanted is None:
        release_motion_mode(client, expected_mode=current)
    else:
        select_motion_mode(client, wanted)
    final = read_motion_mode(client)
    if final != wanted:
        raise RuntimeError(
            f"Expected {describe(wanted)}, but the robot now reports {describe(final)}. "
            "Check the active mode with `eden g1 mode` before continuing."
        )
    print(f"Confirmed by the robot: onboard motion mode is now {describe(final)}")
