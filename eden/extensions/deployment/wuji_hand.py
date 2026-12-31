"""Wuji Hand 1 / Hand 2 real-robot deployment backend.

Both generations are 20-DOF hands (5 fingers x 4 joints) whose SDKs speak joint angles in radians,
finger-major (thumb first), in the MJCF joint directions -- no sign or offset conversion. The SDK
order is the same for a right and a left hand; the side is a property of the joint *names*, which
:data:`WUJI_JOINT_IDX` maps for both sides and both naming schemes in Eden:

- ``{right,left}_finger{1..5}_joint{1..4}`` (:class:`~eden.options.robots.wuji_hand1.WujiHand1_R` and
  the ``wuji-mjlab`` task models), and
- ``{r,l}_{thumb_cmc_flex, ..., pinky_dip}`` (:class:`~eden.options.robots.wuji_hand2_2.WujiHand2_2_R`),
  whose declaration order is the same finger-major order (upstream ``WUJI_HAND2_TASK_NAMES``).

A :class:`HandTransport` is the wire to one hand: :class:`Hand1Transport` (``wujihandpy``) or
:class:`Hand2Transport` (``wuji_sdk``). It streams targets the way upstream ``wuji-mjlab`` does:

- ``"sync"`` (upstream reorient): :meth:`HandTransport.command` blocks for one control period,
  writing ``servo_hz`` linearly interpolated sub-targets from the previous command to the new one.
- ``"thread"`` (upstream pen spin): :meth:`HandTransport.command` starts a new ramp and returns;
  a background thread streams it at ``servo_hz`` and holds the target once the ramp ends.

:class:`WujiHandDeployment` drives one hand through a transport it builds at :meth:`connect`, or
one handed to it with :meth:`WujiHandDeployment.use_transport` (a simulator, for sim-to-sim).
"""

from __future__ import annotations

import itertools
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np

import eden as en
from eden.extensions.deployment.base import (
    DEPLOYMENT_REGISTRY,
    DeployStop,
    DeploymentBase,
    bind_deployment,
    resolve_dof_index_map,
    resolve_dofs_values,
)
from eden.extensions.deployment.utils.state import RobotCommand, RobotState
from eden.options.actuators import (
    WujiHand2Actuator,
    WujiHand2Finger,
    WujiHand2Flex,
    WujiHand2Pinky,
    WujiHand2PinkyFlex,
    WujiHand2ThumbAbd,
    WujiHand2ThumbIp,
    WujiHand2ThumbMcp,
)
from eden.options.robots.wuji_hand1 import _WujiHand1
from eden.options.robots.wuji_hand2_2 import _WujiHand2_2
from eden.utils.string import first_few, resolve_matching_names_values

if TYPE_CHECKING:
    from eden.envs.base import EnvBase
    from eden.options.extensions.deployment import DeploymentOptions

NUM_JOINTS = 20
_SDK_JOINTS = tuple(f"sdk[{i}]" for i in range(NUM_JOINTS))  # joint names when a transport is given none

#: The easing curves :meth:`HandTransport.ease_to` knows: upstream's ``home`` and its start-pose ramp.
EASE_PROFILES = ("cosine", "smoothstep")

#: Hand 2's motor in each SDK slot (finger-major, thumb first), whatever motors the robot options model.
_HAND2_SDK_MOTORS: tuple[type[WujiHand2Actuator], ...] = (
    (WujiHand2Flex, WujiHand2ThumbAbd, WujiHand2ThumbMcp, WujiHand2ThumbIp)
    + (WujiHand2Flex, WujiHand2Finger, WujiHand2Finger, WujiHand2Finger) * 3
    + (WujiHand2PinkyFlex, WujiHand2Pinky, WujiHand2Pinky, WujiHand2Pinky)
)
#: The highest current any of Wuji's MIT_V2 configurations programs (docs.wuji.tech, Wuji Hand best practices,
#: firmware 3.1.0+: the "Base" configuration, 1.5 A times each joint's torque constant on every joint). Wuji
#: publishes no motor rating, and the firmware clamps a higher limit silently, to a ceiling it does not publish.
_HAND2_MAX_CURRENT_A = 1.5

#: ``StatusWord.ext_state`` of a joint whose motor is enabled (``wuji_sdk``: 0 Init, 1 Ready, 2 Enabled, 3 Stopped).
_HAND2_ENABLED = 2

# Per finger, thumb first: the Wuji Hand 2's anatomical joint names in SDK (finger-major) order.
_HAND2_ANATOMICAL = (
    ("thumb", ("cmc_flex", "cmc_abd", "mcp", "ip")),
    ("index_finger", ("mcp_flex", "mcp_abd", "pip", "dip")),
    ("middle_finger", ("mcp_flex", "mcp_abd", "pip", "dip")),
    ("ring_finger", ("mcp_flex", "mcp_abd", "pip", "dip")),
    ("pinky", ("mcp_flex", "mcp_abd", "pip", "dip")),
)


def _joint_index_table() -> tuple[dict[str, int], dict[str, str]]:
    index: dict[str, int] = {}
    side: dict[str, str] = {}
    for long, short in (("right", "r"), ("left", "l")):
        for f in range(5):
            for j in range(4):
                index[f"{long}_finger{f + 1}_joint{j + 1}"] = 4 * f + j
                side[f"{long}_finger{f + 1}_joint{j + 1}"] = long
            finger, joints = _HAND2_ANATOMICAL[f]
            for j, joint in enumerate(joints):
                index[f"{short}_{finger}_{joint}"] = 4 * f + j
                side[f"{short}_{finger}_{joint}"] = long
    return index, side


WUJI_JOINT_IDX, _JOINT_SIDE = _joint_index_table()
"""Joint name (either side, either naming scheme) -> index in the SDK's finger-major joint array."""

_NAMING_HINT = "Wuji joints are named {right,left}_finger{1-5}_joint{1-4} or {r,l}_thumb_cmc_flex ... {r,l}_pinky_dip."


def sdk_index_map(names: Sequence[str], owner: str) -> np.ndarray:
    """Each of ``names``' index in the SDK's joint array, raising (as ``owner``) unless they cover the 20 once each."""
    index = resolve_dof_index_map(names, WUJI_JOINT_IDX, owner=owner, what="Wuji SDK joint index", hint=_NAMING_HINT)
    if sorted(index) != list(range(NUM_JOINTS)):
        by_index = {i: [n for n, j in zip(names, index) if j == i] for i in sorted(set(index))}
        missing = sorted(set(range(NUM_JOINTS)) - set(index))
        twice = {i: dup for i, dup in by_index.items() if len(dup) > 1}
        raise ValueError(
            f"{owner}: the joints must cover each of the {NUM_JOINTS} Wuji SDK joints once; SDK joints {missing} "
            f"have no joint and {twice} have several (SDK index: joint names). {_NAMING_HINT}"
        )
    return np.asarray(index)


# --------------------------------------------------------------------------------------------- #
# The wire: upstream's drivers (``deploy/reorient/.../drivers``, ``deploy/pen_spin/lib/hand2_adapter.py``)
# --------------------------------------------------------------------------------------------- #


@dataclass
class StreamOptions:
    """How targets reach the hand.

    Parameters
    ----------
    mode : {"sync", "thread"}
        See the module docstring.
    servo_hz : float
        Rate of the interpolated sub-targets.
    interp_s : float
        Duration of one ramp: the control period.
    """

    mode: Literal["sync", "thread"] = "sync"
    servo_hz: float = 200.0
    interp_s: float = 0.02


class HandTransport:
    """The contract every Wuji transport keeps (upstream ``HandDriverBase``): 20 joint angles, SDK order.

    Parameters
    ----------
    stream : StreamOptions
        How :meth:`command` streams a target.
    joint_names : Sequence[str] | None
        The 20 joints' names in SDK order, for error messages (:attr:`WujiHandDeployment.sdk_joint_names`);
        ``None`` names them by SDK index.
    """

    def __init__(self, stream: StreamOptions, joint_names: Sequence[str] | None = None) -> None:
        self.stream = stream
        self.joint_names = _SDK_JOINTS if joint_names is None else tuple(joint_names)
        if len(self.joint_names) != NUM_JOINTS:
            raise ValueError(f"joint_names needs the {NUM_JOINTS} joints in SDK order, got {list(self.joint_names)}")
        self._cmd: np.ndarray | None = None
        self._deadline: float | None = None
        self._lock = threading.Lock()
        self._seg_start: np.ndarray | None = None
        self._seg_target: np.ndarray | None = None
        self._seg_t0 = 0.0
        self._servo_thread: threading.Thread | None = None
        self._servo_stop = threading.Event()
        self._servo_error: BaseException | None = None

    # --- driver primitives -------------------------------------------------

    def connect(self) -> None:
        raise NotImplementedError

    def write(self, qpos: np.ndarray) -> None:
        """Send one joint-position target to the hand now."""
        raise NotImplementedError

    def read(self) -> np.ndarray:
        """The latest measured joint positions."""
        raise NotImplementedError

    def fault(self) -> str | None:
        """A latched hardware fault, described, or ``None``."""
        return None

    def stale(self) -> str | None:
        """Why the joint feedback can no longer be trusted (a lost link), or ``None``."""
        return None

    def disabled(self) -> str | None:
        """Which joints stopped following commands since the connect (motors no longer enabled), or ``None``."""
        return None

    def clock(self) -> float:
        """The time joint readings are stamped with (wall clock; a simulation's own time in sim-to-sim)."""
        return time.perf_counter()

    def temp_summary(self) -> str | None:
        return None

    def disconnect(self) -> None:
        raise NotImplementedError

    # --- streaming -----------------------------------------------------------

    def command(self, target: np.ndarray) -> None:
        """Stream ``target`` from the previous command, as upstream does for this task."""
        target = _checked(target, self.joint_names)
        if self._cmd is None:
            self._cmd = self.read().copy()
        if self.stream.mode == "sync":
            self._ramp(self._cmd, target, self.stream.interp_s)
            self._cmd = target.copy()
            return
        self._ensure_servo()
        self._set_segment(None, target)

    def hold(self) -> None:
        """Let one control period pass with no new target, holding the last one.

        ``"sync"`` re-streams the last command across the period through :meth:`_ramp`, so a tick
        that sends nothing still lasts one control period (on a simulator's clock too); before any
        command there is nothing to hold, and it only waits. ``"thread"`` returns at once: the servo
        thread is already holding, and the base rate limiter paces the loop.
        """
        if self.stream.mode != "sync":
            self._raise_if_servo_failed()
            return
        if self._cmd is None:
            time.sleep(self.stream.interp_s)
            return
        self._ramp(self._cmd, self._cmd, self.stream.interp_s)

    def ease_to(
        self,
        goal: np.ndarray,
        duration_s: float,
        rate_hz: float,
        profile: str,
        guard: Callable[[], None] | None = None,
    ) -> None:
        """Move from the measured pose to ``goal``: upstream's ``home`` (cosine, 100 Hz) or start-pose smoothstep.

        ``guard`` runs before every waypoint, so a safety check that raises stops a multi-second
        move where it is, holding the last waypoint, instead of only before it starts.
        """
        if not (duration_s >= 0.0 and rate_hz > 0.0):
            raise ValueError(f"ease_to needs duration_s >= 0 and rate_hz > 0; got {duration_s!r}, {rate_hz!r}.")
        goal = _checked(goal, self.joint_names)
        start = self.read().copy()
        n = max(1, round(duration_s * rate_hz))
        path = [start + ease(i / n, profile) * (goal - start) for i in range(1, n + 1)]
        if self.stream.mode == "sync":
            for prev, q in zip([start, *path], path):
                if guard is not None:
                    guard()
                self._ramp(prev, q, 1.0 / rate_hz)
                self._cmd = q.copy()
            return
        if self._servo_thread is None:
            self._cmd = start
        for q in path:
            if guard is not None:
                guard()
            self._ensure_servo()
            self._set_segment(q, q)
            time.sleep(1.0 / rate_hz)

    def _ramp(self, start: np.ndarray, target: np.ndarray, seconds: float) -> None:
        """Write ``servo_hz`` sub-targets from ``start`` to ``target`` over ``seconds`` (every ``"sync"`` motion).

        Paced to the wall clock against a deadline chained from the previous ramp, as upstream anchors
        each period before inference: time spent between ramps (inference, observation) is absorbed
        rather than added, and a gap longer than ``seconds`` restarts the chain. This is the one place
        a ``"sync"`` transport meets time, so a simulator overrides it to step its own clock instead.
        """
        n_sub = max(1, round(seconds * self.stream.servo_hz))
        dt = seconds / n_sub
        now = time.monotonic()
        t0 = self._deadline if self._deadline is not None and now - self._deadline < seconds else now
        for i in range(1, n_sub + 1):
            self.write(start + (i / n_sub) * (target - start))
            if (wait := t0 + dt * i - time.monotonic()) > 0:
                time.sleep(wait)
        self._deadline = t0 + seconds

    def _set_segment(self, start: np.ndarray | None, target: np.ndarray) -> None:
        """Hand the servo thread a ramp from ``start`` (``None``: where it is now) to ``target`` over ``interp_s``."""
        with self._lock:
            start = self._cmd if start is None else start
            self._seg_start, self._seg_target, self._seg_t0 = start.copy(), target.copy(), time.monotonic()

    def _raise_if_servo_failed(self) -> None:
        if self._servo_error is not None:
            raise RuntimeError(f"hand servo stream stopped: {self._servo_error}") from self._servo_error

    def _ensure_servo(self) -> None:
        """Surface a servo thread's error, or start the thread holding :attr:`_cmd` if it is not running."""
        self._raise_if_servo_failed()
        if self._servo_thread is None:
            self._set_segment(self._cmd, self._cmd)
            self._servo_stop.clear()
            self._servo_thread = threading.Thread(target=self._servo_loop, daemon=True, name="wuji-hand-servo")
            self._servo_thread.start()

    def _servo_loop(self) -> None:
        dt = 1.0 / self.stream.servo_hz
        next_t = time.monotonic()
        while not self._servo_stop.is_set():
            now = time.monotonic()
            with self._lock:
                s = min(max((now - self._seg_t0) / self.stream.interp_s, 0.0), 1.0)
                cmd = self._seg_start + s * (self._seg_target - self._seg_start)
                self._cmd = cmd
            try:
                self.write(cmd)
            except BaseException as e:  # surfaced on the next command() / ease_to(), never swallowed
                self._servo_error = e
                en.logger.error(f"[wuji] servo stream error, stopped: {e}")
                return
            next_t += dt
            wait = next_t - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            else:
                next_t = time.monotonic()  # fell behind: resync, don't burst

    def stop_servo(self) -> None:
        self._servo_stop.set()
        if self._servo_thread is not None:
            self._servo_thread.join(timeout=1.0)
            if self._servo_thread.is_alive():
                en.logger.error("[wuji] servo thread did not stop within 1 s; disconnecting anyway")
        self._servo_thread = None

    def close(self) -> None:
        self.stop_servo()
        # A reconnect streams from the pose it then measures, not from the previous connection's last target.
        self._cmd = self._deadline = self._servo_error = None
        self.disconnect()


def ease(x: float, profile: str) -> float:
    """Progress along an :data:`EASE_PROFILES` curve at ``x`` in [0, 1]; 0 and 1 at the ends, zero slope at both."""
    if profile not in EASE_PROFILES:
        raise ValueError(f"ease profile must be one of {EASE_PROFILES}; got {profile!r}.")
    return 0.5 * (1.0 - np.cos(np.pi * x)) if profile == "cosine" else x * x * (3.0 - 2.0 * x)


def _checked(qpos: np.ndarray, joint_names: Sequence[str] = _SDK_JOINTS) -> np.ndarray:
    qpos = np.asarray(qpos, dtype=np.float64).reshape(-1)
    if qpos.shape != (NUM_JOINTS,):
        raise ValueError(f"a Wuji hand target has {NUM_JOINTS} joint angles, got shape {qpos.shape}")
    # Never stream NaN/Inf to the motors: an EMA would latch it for good.
    if not np.isfinite(qpos).all():
        bad = [joint_names[i] for i in np.flatnonzero(~np.isfinite(qpos))]
        raise ValueError(f"refusing a non-finite joint target for {bad}: {qpos.tolist()}")
    return qpos


def _nid_index(nid: int) -> int | None:
    """``wuji_sdk`` joint ``nid`` (1-based, stride 5 per finger) -> finger-major index, or ``None`` for a non-joint node."""
    finger, jw = divmod(int(nid) - 1, 5)
    return finger * 4 + jw if jw < 4 and 0 <= finger < 5 else None


class Hand1Transport(HandTransport):
    """Wuji Hand 1 via ``wujihandpy``'s realtime position controller (upstream ``WujiHand1Driver``).

    The hand runs its own position loop behind a low-pass; command gains do not apply. Every
    :meth:`read` is a checked bus round-trip (``read_joint_actual_position``), so the feedback cannot
    freeze silently the way a subscribed feed can: a read that gets no answer within
    ``stale_after_s`` raises :class:`DeployStop`, and :meth:`stale` reports it from then on.

    Parameters
    ----------
    stream : StreamOptions
        How targets are streamed.
    effort_limit_a : float
        Joint current limit, A.
    lowpass_cutoff_hz : float
        Cutoff of the controller's target low-pass.
    joint_names : Sequence[str] | None
        See :class:`HandTransport`.
    stale_after_s : float
        Timeout of each joint-position read.
    """

    def __init__(
        self,
        stream: StreamOptions,
        effort_limit_a: float = 0.5,
        lowpass_cutoff_hz: float = 3.0,
        joint_names: Sequence[str] | None = None,
        stale_after_s: float = 0.5,
    ) -> None:
        super().__init__(stream, joint_names)
        self.effort_limit_a = effort_limit_a
        self.lowpass_cutoff_hz = lowpass_cutoff_hz
        self.stale_after_s = stale_after_s
        self._hand = None
        self._ctrl = None
        self._ctrl_cm = None
        self._stale: str | None = None

    def connect(self) -> None:
        self._stale = None
        try:
            import wujihandpy
        except ImportError as e:
            raise ImportError(
                "Wuji Hand 1 needs wujihandpy (upstream pins 1.5.1): pip install wujihandpy==1.5.1"
            ) from e
        self._hand = wujihandpy.Hand()
        self._hand.write_joint_effort_limit(float(self.effort_limit_a))
        # Energized from here on: any failure must de-energize before propagating.
        try:
            self._hand.write_joint_enabled(True)
            self._ctrl_cm = self._hand.realtime_controller(
                enable_upstream=True, filter=wujihandpy.filter.LowPass(cutoff_freq=float(self.lowpass_cutoff_hz))
            )
            self._ctrl = self._ctrl_cm.__enter__()
        except BaseException:
            self.disconnect()
            raise
        en.logger.info(
            f"[wuji] Hand 1 enabled: current limit {self.effort_limit_a:g} A, target low-pass "
            f"{self.lowpass_cutoff_hz:g} Hz, {self.stream.mode} streaming at {self.stream.servo_hz:g} Hz"
        )

    def write(self, qpos: np.ndarray) -> None:
        self._ctrl.set_joint_target_position(_checked(qpos, self.joint_names).reshape(5, 4))

    def read(self) -> np.ndarray:
        try:
            q = self._hand.read_joint_actual_position(timeout=self.stale_after_s)
        except Exception as e:
            self._stale = (
                f"read_joint_actual_position(timeout={self.stale_after_s:g}) failed with "
                f"{type(e).__name__}: {e} (USB link lost?)"
            )
            raise DeployStop(f"hand feedback lost: {self._stale}") from e
        return np.asarray(q, dtype=np.float64).flatten()

    def stale(self) -> str | None:
        return self._stale

    def disconnect(self) -> None:
        try:
            if self._ctrl_cm is not None:
                self._ctrl_cm.__exit__(None, None, None)
        except BaseException as e:
            en.logger.warning(f"[wuji] Hand 1 realtime_controller close failed: {e}")
        finally:
            self._ctrl = self._ctrl_cm = None
        if self._hand is not None:
            try:
                self._hand.write_joint_enabled(False)
            except BaseException as e:
                en.logger.warning(f"[wuji] Hand 1 disable failed: {e}")


#: The first firmware with MIT_V2 (``wuji_sdk`` 2026.11.23 docs): older firmware is refused at connect.
_MIT_V2_FIRMWARE = (3, 1, 0)
#: The firmware Wuji's 2026-11-23 release notes ship, the first whose diagnostics cover the device, the host
#: connection, the finger bus and the joints: older (MIT_V2-capable) firmware connects with a warning.
_RECOMMENDED_FIRMWARE = (3, 1, 1)


def _version(v: tuple[int, ...]) -> str:
    return ".".join(map(str, v))


def firmware_upgrade_steps(sn: str) -> str:
    """How to update a Wuji Hand 2's firmware, for a message (Wuji Hand quick start, step 3)."""
    return (
        "To update it, install the Wuji CLI (`curl -fsSL https://get.wuji.tech/cli | bash`), list what is available "
        f"with `wuji upgrade --check`, then run `wuji upgrade --sn {sn}`. Do not cut power or unplug the Ethernet cable "
        "while it flashes: the hand reboots by itself, so wait for its status light to return to white breathing "
        "before reconnecting."
    )


@dataclass
class Hand2Gains:
    """The MIT_V2 gains and torque limit programmed on a Wuji Hand 2 at connect.

    MIT_V2 computes ``kp * (q_des - q) + kd * (dq_des - dq) + tau_ff`` in joint space and clamps it to the
    limit, the joint PD actuator a policy trains with, so these are the robot options' units.

    Parameters
    ----------
    kp, kd : list[float]
        Per-joint stiffness [N·m/rad] and damping [N·m·s/rad], SDK (finger-major) order.
    effort_limit : list[float]
        Per-joint torque limit [N·m], SDK order.
    """

    kp: list[float]
    kd: list[float]
    effort_limit: list[float]

    def __post_init__(self) -> None:
        for name in ("kp", "kd", "effort_limit"):
            if len(getattr(self, name)) != NUM_JOINTS:
                raise ValueError(f"Hand2Gains.{name} needs {NUM_JOINTS} values, got {len(getattr(self, name))}")


def _parse_firmware(version: str) -> tuple[int, ...] | None:
    """``"v2.13.1"`` -> ``(2, 13, 1)``; ``None`` for a string in another format (the mode readback still checks)."""
    parts = version.strip().lstrip("vV").split(".")
    return tuple(int(p) for p in parts) if parts and all(p.isdigit() for p in parts) else None


#: ``device_name`` is the handle ``wuji_sdk`` registers a connection under and ``disconnect``
#: resolves by, so two hands (or a hand and a :class:`~eden.utils.devices.wuji.glove.WujiGlove`) in
#: one process must never share one: each would tear down the other's link on close.
_device_seq = itertools.count()


class Hand2Transport(HandTransport):
    """Wuji Hand 2 via ``wuji_sdk`` in MIT_V2 (upstream ``WujiHand2Driver`` and pen spin's ``Hand2Compat``).

    Connects to ``serial_number`` (or the single hand on the bus), checks its firmware (refused below 3.1.0,
    warned about below 3.1.1, both with :func:`firmware_upgrade_steps`), checks that all 20 joints are online,
    selects MIT_V2 on the disabled joints, programs the gains and the torque limit and reads them back,
    enables the motors and waits until every joint reports Enabled, then streams ``JointCommand(q, 0, 0)``.
    Joint positions arrive on the SDK's ``joint_states`` callback; ``joint_diagnostics`` reports each
    joint's status word and fault code, which feed the Enabled wait and :meth:`fault`, and the age of the
    joint feed feeds :meth:`stale`.

    Parameters
    ----------
    stream : StreamOptions
        How targets are streamed.
    gains : Hand2Gains
        Programmed once at connect. MIT_V2's gains reset to 0 when the hand reboots, so every connect
        writes and verifies them before enabling.
    serial_number : str
        The hand; empty connects the only hand on the bus.
    feedback_timeout_s : float
        How long :meth:`connect` waits for every joint to report Enabled, and then for the first fresh
        reading of every joint.
    stale_after_s : float
        A joint (or the whole feed) older than this is stale.
    joint_names : Sequence[str] | None
        See :class:`HandTransport`.
    """

    def __init__(
        self,
        stream: StreamOptions,
        gains: Hand2Gains,
        serial_number: str = "",
        feedback_timeout_s: float = 2.0,
        stale_after_s: float = 0.5,
        joint_names: Sequence[str] | None = None,
    ) -> None:
        super().__init__(stream, joint_names)
        self.gains = gains
        self.serial_number = serial_number
        self.feedback_timeout_s = feedback_timeout_s
        self.stale_after_s = stale_after_s
        self.device_name = f"eden_wuji_hand_2_{next(_device_seq)}"
        self._sdk = self._mgr = self._hand = self._pub = self._sub = self._diag_sub = None
        self._state_lock = threading.Lock()
        self._latest = np.zeros(NUM_JOINTS)
        self._joint_t = np.full(NUM_JOINTS, -np.inf)
        self._last_state_t = 0.0
        # Every (nid, code) ever reported, in arrival order, never replaced: a joint's later warning must
        # not un-latch the error it reported first. (Insertion-ordered dict: a set would lose the order.)
        self._errors: dict[tuple[int, int], None] = {}
        self._temps: dict[int, float] = {}
        self._dismissed: set[tuple[int, int]] = set()
        # Per joint, the last status word's ext_state and its name (-1: none reported yet).
        self._ext_state = np.full(NUM_JOINTS, -1)
        self._ext_state_name = ["none reported"] * NUM_JOINTS
        # Set once every joint has reported Enabled; from then on a joint that leaves Enabled is reported by
        # :meth:`disabled`.
        self._armed = False

    def _reset_connection_state(self) -> None:
        """Forget what the previous connection reported, so a reconnect waits for its own Enabled and faults.

        A joint's state from before the last disconnect would otherwise read Enabled and let the connect stream
        before the joints have re-enabled, and an error the hand reported then (cleared by the power-cycle its
        message asks for) would refuse the new connection.
        """
        with self._state_lock:
            self._latest[:] = 0.0
            self._joint_t[:] = -np.inf
            self._last_state_t = 0.0
            self._errors.clear()
            self._temps.clear()
            self._dismissed.clear()
            self._ext_state[:] = -1
            self._ext_state_name[:] = ["none reported"] * NUM_JOINTS
            self._armed = False

    def connect(self) -> None:
        from eden.utils.devices.wuji.glove import load_sdk

        self._sdk = wuji_sdk = load_sdk()
        self._mgr = wuji_sdk.SdkManager.instance()
        self._reset_connection_state()
        sn = self.serial_number or self._only_hand_on_the_bus()
        self._hand = self._mgr.connect(
            sn=sn, device_name=self.device_name, options=wuji_sdk.ConnectOptions(enable_bridge=False)
        )
        self._firmware = self._firmware_version()
        en.logger.info(f"[wuji] connected Wuji Hand 2 sn={self._hand.serial_number}, firmware {self._firmware}")
        # Connected from here on: any failure must disable and release the link before propagating.
        try:
            self._check_firmware()
            if (n_online := self._hand.online_joints_count().get()) != NUM_JOINTS:
                raise RuntimeError(
                    f"Wuji Hand 2 {sn}: {n_online}/{NUM_JOINTS} joints online. MIT_V2 is selected and programmed for "
                    "the whole hand, and a missing joint reads back as its default pose, so the deploy refuses an "
                    "incomplete hand. Power-cycle it, check the finger cables, and run `wuji device list` to see "
                    "which joints answer."
                )
            g = self.gains
            self._select_mit_v2()
            self._hand.effort_limit().set([float(a) for a in g.effort_limit])
            self._hand.mit_params().set(
                [wuji_sdk.MitParam(float(p), float(d)) for p, d in zip(g.kp, g.kd, strict=True)]
            )
            self._verify_programmed(g)
            self._sub = self._hand.joint_states().subscribe_with_callback(self._on_state)
            self._diag_sub = self._hand.joint_diagnostics().subscribe_with_callback(self._on_diag)
            self._hand.enable()
            self._await_enabled()
            self._pub = self._hand.joint_command().publish()
            self._await_feedback()
        except BaseException:
            self.disconnect()
            raise
        en.logger.info(
            f"[wuji] Hand 2 enabled in MIT_V2: kp {min(g.kp):.3g}-{max(g.kp):.3g} N·m/rad, "
            f"kd {min(g.kd):.3g}-{max(g.kd):.3g} N·m·s/rad, torque limit "
            f"{min(g.effort_limit):.3g}-{max(g.effort_limit):.3g} N·m, {self.stream.mode} streaming at "
            f"{self.stream.servo_hz:g} Hz"
        )

    def _firmware_version(self) -> str:
        """The hand's firmware version for the connect log and :meth:`_check_firmware`; a failed read is not fatal."""
        try:
            return str(self._hand.firmware_version().get())
        except Exception as e:  # noqa: BLE001 - diagnostic only; the mode readback still checks
            return f"unknown ({type(e).__name__}: {e})"

    def _check_firmware(self) -> None:
        """Refuse firmware without MIT_V2, and warn on firmware older than the release Wuji ships.

        A version string that does not parse (or a failed read) is warned about and left to
        :meth:`_select_mit_v2`'s mode readback, which refuses a hand that does not switch to MIT_V2.
        """
        sn = self._hand.serial_number
        if (version := _parse_firmware(self._firmware)) is None:
            en.logger.warning(
                f"[wuji] Wuji Hand 2 {sn}: could not check its firmware version ({self._firmware}). MIT_V2 needs "
                f"{_version(_MIT_V2_FIRMWARE)} or later, and the control-mode readback refuses a hand that does not "
                "switch to it. Check the version with `wuji upgrade --check`."
            )
        elif version < _MIT_V2_FIRMWARE:
            raise RuntimeError(
                f"Wuji Hand 2 {sn} runs firmware {self._firmware}, and MIT_V2 (the only mode the deploy runs; legacy "
                f"MIT is deprecated) needs {_version(_MIT_V2_FIRMWARE)} or later. {firmware_upgrade_steps(sn)}"
            )
        elif version < _RECOMMENDED_FIRMWARE:
            en.logger.warning(
                f"[wuji] Wuji Hand 2 {sn} runs firmware {self._firmware}. It supports MIT_V2, but Wuji's diagnostics "
                "cover the device, the host connection, the finger bus and the joints only from "
                f"v{_version(_RECOMMENDED_FIRMWARE)}. {firmware_upgrade_steps(sn)}"
            )

    def _select_mit_v2(self) -> None:
        """Put the disabled hand in MIT_V2, the mode whose units the gains and torque limit are in.

        The hand stays in whatever mode the last program set, and the effort limit is in A in legacy MIT and
        in N·m in Position and MIT_V2, which store their gains separately. The SDK switches modes only on
        disabled joints. Its readback covers the whole hand, and when joints disagree it logs a warning
        (listing them) and returns the mode last written; ``wuji_sdk`` has no per-joint mode read to check
        further.
        """
        sn = self._hand.serial_number
        if not hasattr(self._sdk.ControlMode, "MitV2"):
            raise RuntimeError(
                f"wuji_sdk {getattr(self._sdk, '__version__', '(unknown version)')} has no ControlMode.MitV2; "
                "the Wuji Hand 2 deploy needs wuji-sdk 2026.11.23 or later: `uv sync --inexact --extra wuji`."
            )
        want = self._sdk.ControlMode.MitV2
        self._hand.disable()
        self._hand.control_mode().set(want)
        if (mode := self._hand.control_mode().get()) != want:
            raise RuntimeError(
                f"Wuji Hand 2 {sn}: control mode reads {mode} after selecting {want}, so the gains and torque "
                f"limit would be read in another mode's units; do not enable it in this mode. MIT_V2 needs firmware "
                f"{_version(_MIT_V2_FIRMWARE)} or later (this hand reports {self._firmware}): power-cycle the hand, "
                f"check the version with `wuji upgrade --check`, and update it if it is older. "
                f"{firmware_upgrade_steps(sn)}"
            )

    def _verify_programmed(self, g: Hand2Gains) -> None:
        """Read the torque limits and MIT_V2 gains back; a joint holding other values refuses the run."""
        limits, params = self._hand.effort_limit().get(), self._hand.mit_params().get()
        wrong = []
        for i, (limit, p) in enumerate(zip(limits, params, strict=True)):
            want = (g.effort_limit[i], g.kp[i], g.kd[i])
            got = (limit, getattr(p, "kp", None), getattr(p, "kd", None))
            if None in got or not np.allclose(got, want, rtol=1e-4, atol=1e-6):
                wrong.append(f"{self.joint_names[i]} (limit N·m, kp, kd) wrote {want}, read {got}")
        if wrong:
            raise RuntimeError(
                f"Wuji Hand 2 {self._hand.serial_number}: {len(wrong)} joint(s) read back other values than were "
                f"written: {'; '.join(wrong)}. Power-cycle the hand and reconnect; do not enable it with these "
                "values."
            )

    def _only_hand_on_the_bus(self) -> str:
        """The serial number of the one Wuji hand ``scan()`` finds; a Wuji Glove on the bus is not a hand."""
        devs = [d for d in self._mgr.scan() if d.device_type != self._sdk.DeviceType.WujiGlove]
        if len(devs) != 1:
            listing = ", ".join(f"sn={d.sn} ip={d.ip} type={d.device_type}" for d in devs)
            raise RuntimeError(
                f"found {len(devs)} Wuji hands on the bus ({listing or 'none'}); power on exactly one, "
                "or pin one with its serial number (WujiHandDeployment.configure(serial_number=...))."
            )
        return devs[0].sn

    def _await_enabled(self) -> None:
        """Wait until every joint's status word reads Enabled; a fault or the timeout refuses the run.

        ``enable()`` returns once the request is sent, and a joint that cannot enable (MIT_V2 gains left at 0
        report ``MitV2GainsUninitialized``, 0x2124) says so only on the diagnostics stream.
        """
        t0 = time.monotonic()
        while True:
            if (fault := self.fault()) is not None:
                raise RuntimeError(
                    f"Wuji Hand 2 {self._hand.serial_number}: {fault} while enabling. Clear it (power-cycle the hand) "
                    "and reconnect, so the deploy writes the gains again."
                )
            with self._state_lock:
                states, names = self._ext_state.copy(), list(self._ext_state_name)
            if (states == _HAND2_ENABLED).all():
                self._armed = True
                return
            if time.monotonic() - t0 > self.feedback_timeout_s:
                pending = [f"{self.joint_names[i]} ({names[i]})" for i in np.flatnonzero(states != _HAND2_ENABLED)]
                raise RuntimeError(
                    f"Wuji Hand 2 {self._hand.serial_number}: {len(pending)} joint(s) did not report Enabled within "
                    f"{self.feedback_timeout_s:g} s of enable(): {first_few(pending)}. Raise the wait with "
                    "WujiHandDeployment.configure(connect_timeout_s=...) if they are only slow; otherwise "
                    "power-cycle the hand. Do not stream commands to a hand that has not enabled."
                )
            time.sleep(0.02)

    def _await_feedback(self) -> None:
        """Wait for a fresh reading of every joint."""
        t0 = time.monotonic()
        while True:
            fresh = time.monotonic() - self._joint_t <= self.stale_after_s
            if fresh.all():
                return
            if time.monotonic() - t0 > self.feedback_timeout_s:
                silent = [self.joint_names[i] for i in np.flatnonzero(~fresh)]
                raise RuntimeError(
                    f"Wuji Hand 2: no fresh joint_states within {self.feedback_timeout_s:g} s for joints {silent} "
                    f"({int(fresh.sum())} reporting). Raise the wait with "
                    "WujiHandDeployment.configure(connect_timeout_s=...)."
                )
            time.sleep(0.02)

    def _on_state(self, frame) -> None:
        now = time.monotonic()
        with self._state_lock:
            self._last_state_t = now
            for e in frame.joints:
                i = _nid_index(e.nid)
                if i is not None:
                    self._latest[i] = e.position
                    self._joint_t[i] = now

    def _on_diag(self, frame) -> None:
        for e in frame.joints:
            nid = int(e.nid)
            self._temps[nid] = float(e.mcu_temp_c_fb)
            if code := int(e.error_code_current):
                self._errors.setdefault((nid, code))
            if (i := _nid_index(nid)) is not None:
                with self._state_lock:
                    self._ext_state[i] = int(e.status_word.ext_state)
                    self._ext_state_name[i] = str(e.status_word.ext_state_name)

    def fault(self) -> str | None:
        for nid, code in list(self._errors):
            if (nid, code) in self._dismissed:
                continue
            i = _nid_index(nid)
            joint = f"joint {self.joint_names[i]!r} (nid={nid})" if i is not None else f"node nid={nid}"
            detail, severity = f"0x{code:04X}", ""
            try:
                d = self._hand.describe_error(code)
                if isinstance(d, dict):
                    severity = str(d.get("severity", ""))
                    detail = f"0x{code:04X} {d.get('name')} [{severity}] {d.get('desc')} ({d.get('resolution')})"
            except Exception:
                pass  # the bare code is still reported below
            if "warn" in severity.lower():
                en.logger.warning(f"[wuji] {joint} warning {detail}")
                self._dismissed.add((nid, code))
                continue
            return f"{joint} error {detail}"
        return None

    def disabled(self) -> str | None:
        if not self._armed:
            return None
        with self._state_lock:
            states, names = self._ext_state.copy(), list(self._ext_state_name)
        if left := [f"{self.joint_names[i]} ({names[i]})" for i in np.flatnonzero(states != _HAND2_ENABLED)]:
            return f"joints left Enabled: {first_few(left)}"
        return None

    def stale(self) -> str | None:
        now = time.monotonic()
        with self._state_lock:
            ages, last = now - self._joint_t, self._last_state_t
        if (feed_age := now - last) > self.stale_after_s:
            return f"joint_states feed stale for {feed_age:.1f} s (bus or link lost?)"
        if missing := [self.joint_names[i] for i in np.flatnonzero(ages > self.stale_after_s)]:
            return f"joint feedback stale for {missing}"
        return None

    def temp_summary(self) -> str | None:
        if not self._temps:
            return None
        t = np.array(list(self._temps.values()))
        return f"{t.min():.1f}-{t.max():.1f} C (mean {t.mean():.1f})"

    def write(self, qpos: np.ndarray) -> None:
        jc = self._sdk.JointCommand
        self._pub.send([jc(float(x), 0.0, 0.0) for x in _checked(qpos, self.joint_names)])

    def read(self) -> np.ndarray:
        with self._state_lock:
            return self._latest.copy()

    def disconnect(self) -> None:
        if self._hand is None:
            return
        try:
            self._hand.disable()
        except Exception as e:
            en.logger.warning(f"[wuji] Hand 2 disable failed: {e}")
        for sub in (self._diag_sub, self._sub):
            try:
                if sub is not None:
                    sub.close()
            except Exception as e:
                en.logger.warning(f"[wuji] Hand 2 subscription close failed: {e}")
        # This connection only: ``disconnect_all`` would also drop a glove or the other hand.
        try:
            self._mgr.disconnect(self.device_name)
        except Exception as e:
            en.logger.warning(f"[wuji] Hand 2 disconnect failed: {e}")
        self._hand = self._pub = self._sub = self._diag_sub = None


# --------------------------------------------------------------------------------------------- #
# The backend
# --------------------------------------------------------------------------------------------- #


@DEPLOYMENT_REGISTRY.register()
class WujiHandDeployment(DeploymentBase):
    """A Wuji Hand 1 or Hand 2, right or left, on a fixed mount.

    The side comes from the robot's joint names (see :data:`WUJI_JOINT_IDX`); the deployment DOF
    order may be any permutation of the 20 joints, and is scattered into the SDK's order on the way
    out and gathered back on the way in. The hand has no IMU: :meth:`read_state` reports the mount
    orientation (the robot's ``default_root_quat``) as the base's.

    **Joint velocity is a finite difference** of consecutive reads over the transport's clock, like
    the XHand's (neither SDK reports one), optionally low-passed (``vel_lowpass_hz``).

    **Gains are programmed once at connect, never per command.** Hand 2 runs MIT_V2 (firmware 3.1.0+), a
    joint-space PD loop in the robot options' units: it takes ``kp`` / ``kd`` [N·m/rad, N·m·s/rad]
    (default the payload's nominal gains: the robot's ``default_dofs_kp`` / ``default_dofs_kd`` times
    ``deploy_kp_kd_scale``) and a torque limit [N·m] (default the robot's ``default_dofs_force_limits``),
    all programmed as they are. Hand 1 runs its own position loop and has no gain to set. So
    ``disable_joints`` (which works by zeroing command gains) is refused for both, and
    ``deploy_kp_kd_scale`` / ``kp`` / ``kd`` for Hand 1.

    **Loop order.** The base control tick (:meth:`DeploymentBase.step`, the operator state machine
    every backend runs) with this backend's hooks: :meth:`check_safety` first, then the command is
    sent and the period waited out, then the env's episode clock advances (``episode_length_buf``:
    the scene is never stepped here, and action warm-ups and clip clocks read it), then the hand is
    read and :meth:`sync_scene` -- the hook a subclass uses to write anything else it observes (a
    camera-tracked object) into the scene -- runs, and only then do the commands publish
    (``sync_before_commands``), so a command that grades the new state sees it this tick. In
    ``stream_mode="sync"`` sending the command *is* the wait (it streams sub-targets across one
    control period, as upstream does), so the base's rate limiter is not used on top of it: a tick
    takes one control period, and the inference time is absorbed into it (each period's deadline
    is chained from the previous one, as upstream anchors its loop before inference). A tick with
    nothing to send (``action=None`` before a slot has written targets) holds the last target for
    the period instead (:meth:`HandTransport.hold`), so it still lasts one period and the episode
    clock and the reference cannot race ahead at the speed of the loop.

    **Boot, INIT and START.** :meth:`reset` restarts the episode clock and the velocity estimate and
    boots in STOP, holding the measured pose. The operator's INIT ramps from the pose measured at
    the press to ``init_target`` over ``init_steps`` ticks and holds it; START hands the hand to the
    policy. :meth:`check_safety` runs before every one of those ticks, and :meth:`ease_to` runs
    :meth:`check_hand` before every waypoint.

    Parameters
    ----------
    hand : {"hand1", "hand2"} | None
        Hardware generation. ``None`` infers it from the robot options (``WujiHand1*`` -> ``"hand1"``,
        ``WujiHand2_2*`` -> ``"hand2"``); any other robot must set it.
    serial_number : str
        Hand 2 to connect; empty connects the only hand on the bus.
    stream_mode : {"sync", "thread"}
        How targets are streamed (see the module docstring).
    servo_hz : float
        Rate of the interpolated sub-targets.
    effort_limit_a : float | None
        Joint current limit, A. Hand 1: ``None`` is 0.5 (upstream's default). Hand 2: a set value becomes
        each joint's MIT_V2 torque limit through its motor's ``TORQUE_CONSTANT`` (so the robot needs
        ``WujiHand2Actuator`` specs); ``None`` programs the robot's ``default_dofs_force_limits``, the
        ceiling the policy trained with. Either way a limit above 1.5 A through the hand's motor (the most
        Wuji's MIT_V2 configurations program) is refused.
    lowpass_cutoff_hz : float
        Hand 1's target low-pass cutoff.
    kp, kd : float | dict[str, float] | None
        Hand 2's MIT_V2 gains (the SDK's ``mit_params``), N·m/rad and N·m·s/rad: one value for every joint,
        or a pattern-keyed dict covering all 20. ``None``: the payload's nominal gains. (Before MIT_V2 these
        were ``mit_kp`` / ``mit_kd``, in firmware MIT units; :meth:`configure` refuses the old names.)
    stop_on_fault : bool
        :meth:`check_hand` raises :class:`DeployStop` on a latched hand fault. Stale joint feedback and a
        Hand 2 joint that leaves Enabled stop the run regardless: a policy must never run on a frozen reading
        or on a limp joint.
    stale_after_s : float
        Hand 2: joint feedback older than this is stale. ``connect_timeout_s`` bounds the wait for
        the first fresh reading at connect. Hand 1: the timeout of each joint-position read.
    vel_lowpass_hz : float | None
        First-order low-pass on the finite-difference joint velocity; ``None`` uses it raw.
    clip_targets_to_joint_limits : bool
        Clamp every sent target (and every :meth:`ease_to` goal) to the built robot's joint range.
    auto_yaw_align : bool
        Off: the hand has no IMU, so its reported base orientation is the fixed mount's and there
        is no yaw to align.
    """

    # Gains are programmed once at connect (see the class docstring), never per command.
    sends_command_gains: bool = False
    # A command grades this tick's hand (and whatever sync_scene writes): see "Loop order".
    sync_before_commands: ClassVar[bool] = True
    # The scene is never stepped here, and action warm-ups and clip clocks read the episode clock.
    advances_episode_clock: ClassVar[bool] = True

    hand: Literal["hand1", "hand2"] | None = None
    serial_number: str = ""
    stream_mode: Literal["sync", "thread"] = "sync"
    servo_hz: float = 200.0
    effort_limit_a: float | None = None
    lowpass_cutoff_hz: float = 3.0
    kp: float | dict[str, float] | None = None
    kd: float | dict[str, float] | None = None
    stop_on_fault: bool = True
    stale_after_s: float = 0.5
    vel_lowpass_hz: float | None = None
    clip_targets_to_joint_limits: bool = False
    auto_yaw_align: bool = False

    @classmethod
    def configure(cls, **kwargs):
        # The legacy-MIT names, refused by name: a value carried over would be read in other units.
        if old := [k for k in ("mit_kp", "mit_kd") if k in kwargs]:
            raise ValueError(
                f"{cls.__name__}.configure got {', '.join(f'{k}={kwargs[k]!r}' for k in old)}, but mit_kp / mit_kd are "
                "gone. They were legacy-MIT gains in firmware units, and Hand 2 now runs MIT_V2, whose gains are joint-space: "
                "pass kp= / kd= in N·m/rad and N·m·s/rad, or leave them unset to program the robot's default_dofs_kp "
                "/ default_dofs_kd. Do not copy an MIT value across (MIT kp 3.0 is 0.64 to 2.6 N·m/rad depending on "
                "the motor); convert one with its motor spec's JOINT_GAIN."
            )
        return super().configure(**kwargs)

    def __init__(self, env: EnvBase, options: DeploymentOptions) -> None:
        self._transport: HandTransport | None = None
        self._connected = False
        super().__init__(env, options)
        self.reset_velocity_filter()

    def _resolve_options(self) -> None:
        """Resolve the side, the SDK index map, the generation, the gains and the target limits."""
        super()._resolve_options()
        owner = type(self).__name__
        robot = type(self.robot_options).__name__
        self._check_option_values()
        if self.num_dofs != NUM_JOINTS:
            raise ValueError(
                f"{owner} drives a {NUM_JOINTS}-joint Wuji hand; robot {robot} deploys {self.num_dofs} DOFs "
                f"{self.dofs_name}. Deploy the hand as its own entity (entity_name=...)."
            )
        self._dof_index = sdk_index_map(self.dofs_name, owner=f"{owner} (robot {robot})")
        #: The deployment's joint names in SDK order, for a transport's messages.
        self.sdk_joint_names = [self.dofs_name[k] for k in np.argsort(self._dof_index)]
        sides = {_JOINT_SIDE[name] for name in self.dofs_name}
        if len(sides) != 1:
            raise ValueError(f"{owner}: robot {robot} mixes right- and left-hand joints: {self.dofs_name}")
        self.side = sides.pop()

        if self.hand is None:
            if isinstance(self.robot_options, _WujiHand1):
                self.hand = "hand1"
            elif isinstance(self.robot_options, _WujiHand2_2):
                self.hand = "hand2"
            else:
                raise ValueError(
                    f"{owner} cannot tell which Wuji generation robot {robot} is. Name it: "
                    f"{owner}.configure(hand='hand1') for wujihandpy, or hand='hand2' for wuji_sdk."
                )
        if self.effort_limit_a is None and self.hand == "hand1":
            self.effort_limit_a = 0.5
        self._reject_unforwarded_gain_options()
        if self.hand == "hand2":
            self._effort_limit = self._resolve_hand2_torque_limit()
            self._check_hand2_torque_ceiling()
            self._kp = self._resolve_gain("kp", self.kp, self.default_dof_kp)
            self._kd = self._resolve_gain("kd", self.kd, self.default_dof_kd)

        self.stream = StreamOptions(mode=self.stream_mode, servo_hz=self.servo_hz, interp_s=self.control_dt)
        if self.stream_mode == "sync":
            self._rate = None  # command() already blocks for the period; see "Loop order"
        self._lower = self._upper = None
        if self.clip_targets_to_joint_limits:
            lower, upper = self._env.entities[self.entity_name].get_dofs_limit()
            self._lower, self._upper = lower[0].cpu().numpy(), upper[0].cpu().numpy()
        self._mount_quat = np.asarray(self.robot_options.default_root_quat, dtype=np.float64)

    def _check_option_values(self) -> None:
        """Refuse an option value the SDKs or the loop cannot act on (the ``Literal`` hints are not enforced)."""
        owner = type(self).__name__
        choices = {
            "hand": (None, "hand1", "hand2"),
            "stream_mode": ("sync", "thread"),
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{owner}: {name}={getattr(self, name)!r} is not one of {allowed}.")
        positive = {
            "servo_hz": self.servo_hz,
            "lowpass_cutoff_hz": self.lowpass_cutoff_hz,
            "stale_after_s": self.stale_after_s,
            "connect_timeout_s": self.connect_timeout_s,
        }
        for name, optional in (("effort_limit_a", self.effort_limit_a), ("vel_lowpass_hz", self.vel_lowpass_hz)):
            if optional is not None:
                positive[name] = optional
        for name, value in positive.items():
            if not (isinstance(value, (int, float)) and value > 0):
                raise ValueError(f"{owner}: {name} must be a positive number; got {value!r}.")

    def _reject_unforwarded_gain_options(self) -> None:
        """Refuse the options that act through per-command gains, which never reach a Wuji hand."""
        owner = type(self).__name__
        if self.init_dofs_kp_scale != 1.0 or self.init_dofs_kd_scale != 1.0:
            raise ValueError(
                f"{owner}: init_dofs_kp_scale={self.init_dofs_kp_scale:g} / init_dofs_kd_scale="
                f"{self.init_dofs_kd_scale:g} act through per-command gains, and a Wuji hand's gains are programmed "
                "once at connect. Leave both at 1.0; soften the INIT ramp with init_steps instead."
            )
        if self.disabled_dofs:
            raise ValueError(
                f"{owner}: disable_joints matched {list(self.disabled_dofs)}, but a Wuji hand cannot leave a single "
                "joint limp: disable_joints sends kp=kd=0 per command, and the hand's gains are programmed once at "
                "connect. Remove disable_joints."
            )
        if self.hand != "hand1":
            return
        if self.deploy_kp_kd_scale != 1.0 or self.kp is not None or self.kd is not None:
            raise ValueError(
                f"{owner}: Wuji Hand 1 runs its own position loop (wujihandpy realtime controller), so gains cannot "
                f"reach it; got deploy_kp_kd_scale={self.deploy_kp_kd_scale:g}, kp={self.kp!r}, "
                f"kd={self.kd!r}. To soften it, lower the current limit instead: "
                f"{owner}.configure(effort_limit_a=0.3)."
            )

    def programmed_gains(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Hand 2's MIT_V2 gains, already in joint space (a policy's units); ``None`` for Hand 1."""
        if self.hand != "hand2":
            return None
        return self._kp.copy(), self._kd.copy()

    def programmed_torque_limit(self) -> np.ndarray | None:
        """Hand 2's per-DOF MIT_V2 torque limit [N·m], deployment order; ``None`` for Hand 1 (a current limit)."""
        return self._effort_limit.copy() if self.hand == "hand2" else None

    def _resolve_hand2_torque_limit(self) -> np.ndarray:
        """MIT_V2's per-DOF torque limit [N·m]: the robot's force limits, or ``effort_limit_a`` through each motor.

        Unset, it is the robot's ``default_dofs_force_limits`` as the built entity resolved them (spec and asset
        fallbacks included): for a checkpoint replayed from its ``config.json``, the limits it trained at. An
        explicit ``effort_limit_a`` is a current, so each joint gets it times its motor's ``TORQUE_CONSTANT``, and
        every joint where that differs from the trained limit is named in a warning.
        """
        entity = self._env.entities[self.entity_name]
        trained = entity.get_default_dofs_force_limits(self.dofs_name)[0].cpu().numpy().astype(np.float64)
        if self.effort_limit_a is None:
            return trained
        torque = float(self.effort_limit_a) * self._hand2_torque_constants()
        differing = [
            f"{name} (trained {t:.3g} N·m, hand {c:.3g} N·m" + (f", {c / t:.0%})" if t > 0 else ")")
            for name, t, c in zip(self.dofs_name, trained, torque, strict=True)
            if not np.isclose(c, t, rtol=1e-3)
        ]
        if differing:
            en.logger.warning(
                f"[wuji] The hand's torque limit is not the force limit {type(self.robot_options).__name__} trained "
                f"with on {len(differing)} of {self.num_dofs} joints: {first_few(differing)}. The hand gets "
                f"effort_limit_a={self.effort_limit_a:g} A times each motor's TORQUE_CONSTANT. Leave effort_limit_a "
                "unset to program the robot's force limits."
            )
        return torque

    def _check_hand2_torque_ceiling(self) -> None:
        """Refuse a torque limit above ``_HAND2_MAX_CURRENT_A`` through the motor of any joint.

        The limit comes from the policy's own ``config.json`` unless ``effort_limit_a`` is set, so this is what stops
        a checkpoint trained on another hand model (the pre-calibration 5 N·m) from running the hand at its limits.
        """
        ceiling = _HAND2_MAX_CURRENT_A * np.array([m.TORQUE_CONSTANT for m in _HAND2_SDK_MOTORS])
        limit = self.to_sdk(self._effort_limit)
        over = [
            f"{name} ({lim:.3g} N·m, ceiling {cap:.3g} N·m)"
            for name, lim, cap in zip(self.sdk_joint_names, limit, ceiling, strict=True)
            if lim > cap * (1 + 1e-3)
        ]
        if not over:
            return
        owner, robot = type(self).__name__, type(self.robot_options).__name__
        if self.effort_limit_a is not None:
            source = f"effort_limit_a={self.effort_limit_a:g} A"
            fix = (
                f"Set effort_limit_a to {_HAND2_MAX_CURRENT_A:g} or less, or leave it unset for the robot's force "
                "limits."
            )
        else:
            source = f"robot {robot}'s default_dofs_force_limits"
            fix = (
                "A replayed policy's force limits come from its config.json, and a checkpoint saved before the Wuji "
                "Hand 2 calibration (5 N·m force limits, kp 50 / kd 5) trained on another hand model: retrain it on "
                "WujiHand2_2. Otherwise set default_dofs_force_limits within the ceiling, or effort_limit_a."
            )
        raise ValueError(
            f"{owner}: {source} would give the Hand 2 a torque limit above {_HAND2_MAX_CURRENT_A:g} A through its "
            f"motor on {len(over)} of {NUM_JOINTS} joints: {first_few(over)}. {_HAND2_MAX_CURRENT_A:g} A is the "
            f"highest current Wuji's own MIT_V2 configurations program. {fix} Clipping the limit to the ceiling "
            "instead would run the policy at a torque it never trained with."
        )

    def _hand2_torque_constants(self) -> np.ndarray:
        """Each deployment DOF's motor ``TORQUE_CONSTANT`` [N·m/A], from its ``WujiHand2Actuator`` in ``dofs_spec``."""
        owner, robot = type(self).__name__, type(self.robot_options).__name__
        motors = {}
        if spec := getattr(self.robot_options, "dofs_spec", None):
            _, names, values = resolve_matching_names_values(spec, self.dofs_name)
            motors = {n: m for n, m in zip(names, values) if isinstance(m, type) and issubclass(m, WujiHand2Actuator)}
        if missing := [name for name in self.dofs_name if name not in motors]:
            raise ValueError(
                f"{owner}: effort_limit_a={self.effort_limit_a:g} A cannot become an MIT_V2 torque limit (N·m): "
                f"robot {robot} maps joints {first_few(missing)} to no WujiHand2Actuator spec in dofs_spec, so they "
                "have no torque constant. Leave effort_limit_a unset to program the robot's default_dofs_force_limits, "
                "or set those to the torque you want."
            )
        return np.array([motors[n].TORQUE_CONSTANT for n in self.dofs_name])

    def _resolve_gain(self, name: str, value: float | dict[str, float] | None, nominal: np.ndarray) -> np.ndarray:
        """One MIT_V2 gain per deployment DOF: ``None`` -> the nominal gains, a float -> every joint, a dict -> by pattern."""
        if value is None:
            return np.asarray(nominal, dtype=np.float64)
        if self.deploy_kp_kd_scale != 1.0:
            raise ValueError(
                f"{type(self).__name__}: {name} is set explicitly and deploy_kp_kd_scale="
                f"{self.deploy_kp_kd_scale:g} too; the scale applies only to the nominal gains. Scale {name} itself "
                "and leave deploy_kp_kd_scale at 1.0."
            )
        if isinstance(value, (int, float)):
            return np.full(self.num_dofs, float(value))
        matched = set(resolve_matching_names_values(value, self.dofs_name)[0])
        if missing := [n for i, n in enumerate(self.dofs_name) if i not in matched]:
            raise ValueError(
                f"{type(self).__name__}: {name} leaves joints {missing} without a gain; add a pattern for them "
                "(a Wuji hand has no default gain to fall back on)."
            )
        return resolve_dofs_values(value, self.dofs_name)

    # --- the SDK order ------------------------------------------------------------------------

    def to_sdk(self, dofs_values: np.ndarray) -> np.ndarray:
        """Scatter a deployment-order vector into the SDK's finger-major order."""
        out = np.empty(NUM_JOINTS)
        out[self._dof_index] = np.asarray(dofs_values, dtype=np.float64)
        return out

    def from_sdk(self, sdk_values: np.ndarray) -> np.ndarray:
        """Gather an SDK-order vector into the deployment DOF order."""
        return np.asarray(sdk_values, dtype=np.float64)[self._dof_index]

    # --- the transport ------------------------------------------------------------------------

    def use_transport(self, transport: HandTransport) -> None:
        """Drive ``transport`` (e.g. a simulator for sim-to-sim) instead of the hardware one :meth:`connect` builds."""
        owner = type(self).__name__
        if self._connected:
            raise RuntimeError(f"{owner}.use_transport must be called before connect().")
        if transport.stream.mode != self.stream_mode:
            kind = type(transport).__name__
            raise ValueError(
                f"{owner}.use_transport: {kind} streams {transport.stream.mode!r}, but the deployment is configured "
                f"with stream_mode={self.stream_mode!r} (which decides whether the base rate limiter paces the loop). "
                f"Build it with the deployment's StreamOptions: {kind}(dep.stream, ...)."
            )
        self._transport = transport

    @property
    def transport(self) -> HandTransport:
        if self._transport is None:
            raise RuntimeError(f"{type(self).__name__} is not connected: call connect() first.")
        return self._transport

    def _make_transport(self) -> HandTransport:
        if self.hand == "hand1":
            return Hand1Transport(
                self.stream,
                self.effort_limit_a,
                self.lowpass_cutoff_hz,
                self.sdk_joint_names,
                stale_after_s=self.stale_after_s,
            )
        gains = Hand2Gains(
            kp=self.to_sdk(self._kp).tolist(),
            kd=self.to_sdk(self._kd).tolist(),
            effort_limit=self.to_sdk(self._effort_limit).tolist(),
        )
        return Hand2Transport(
            self.stream,
            gains,
            self.serial_number,
            feedback_timeout_s=self.connect_timeout_s,
            stale_after_s=self.stale_after_s,
            joint_names=self.sdk_joint_names,
        )

    # --- DeploymentBase interface --------------------------------------------------------------

    def connect(self) -> None:
        if self._transport is None:
            self._transport = self._make_transport()
        en.logger.info(f"[wuji] {self.side} Wuji {'Hand 1' if self.hand == 'hand1' else 'Hand 2'}")
        self._transport.connect()
        self._connected = True
        self.reset_velocity_filter()

    def close(self) -> None:
        try:
            self._teardown_common()
        finally:
            # De-energize the hand even if flushing the record or restoring a command raised.
            if self._transport is not None:
                self._transport.close()
            self._connected = False

    @property
    def blocks_for_the_period(self) -> bool:
        return self.stream_mode == "sync"

    def _prepare_reset(self) -> None:
        # A new episode, on the clock this backend advances (``advances_episode_clock``): warm-ups and
        # phase observations start over, and no velocity is differenced across the reset.
        self._env.episode_length_buf.zero_()
        self.reset_velocity_filter()

    def read_state(self) -> RobotState:
        q = self.from_sdk(self.transport.read())
        t = self.transport.clock()
        if self._prev_q is not None and t > self._prev_t:
            dt = t - self._prev_t
            vel = (q - self._prev_q) / dt
            if self.vel_lowpass_hz:
                a = dt / (dt + 1.0 / (2.0 * np.pi * self.vel_lowpass_hz))
                vel = a * vel + (1.0 - a) * self._vel
            self._vel = vel
        self._prev_q, self._prev_t = q.copy(), t
        return RobotState(
            stamp=t,
            base_quat=self._mount_quat,
            base_ang_vel=np.zeros(3),
            base_lin_acc=np.zeros(3),
            dofs_pos=q,
            dofs_vel=self._vel.copy(),
            dofs_torque=np.zeros(self.num_dofs),
        )

    def reset_velocity_filter(self) -> None:
        """Start the finite-difference velocity afresh from the next read (upstream does, entering a new phase)."""
        self._prev_q = self._prev_t = None
        self._vel = np.zeros(self.num_dofs)

    def send_payload(self, payload: RobotCommand) -> None:
        # The payload carries what is sent, so a debug record logs the filtered, clipped target.
        payload.dofs_pos = self._clip(self._apply_target_lpf(np.asarray(payload.dofs_pos, dtype=np.float64)))
        self.transport.command(self.to_sdk(payload.dofs_pos))

    def _clip(self, target: np.ndarray) -> np.ndarray:
        return target if self._lower is None else np.clip(target, self._lower, self._upper)

    # --- the control tick --------------------------------------------------------------------

    def check_hand(self) -> None:
        """Raise :class:`DeployStop` on stale feedback, joints that left Enabled, or a latched fault (``stop_on_fault``)."""
        if stale := self.transport.stale():
            raise DeployStop(f"hand feedback lost: {stale}")
        if disabled := self.transport.disabled():
            raise DeployStop(f"hand stopped following commands: {disabled}")
        if self.stop_on_fault and (fault := self.transport.fault()):
            raise DeployStop(f"hand fault: {fault}")

    def check_safety(self) -> None:
        """Run before every policy tick: :meth:`check_hand`. Subclasses extend it with their own guards."""
        self.check_hand()

    def sync_scene(self) -> None:
        """Write what else the run observes into the scene after the hand is read; a no-op here."""

    def _sync_state(self, state: RobotState) -> None:
        super()._sync_state(state)
        self.sync_scene()

    def observe(self) -> dict[str, Any]:
        """Read the hand and return the observation, advancing nothing."""
        self.state = self.read_state()
        return self.state_to_observation(self.state)

    # --- hooks of the base control tick (see "Loop order") -------------------------------------

    def _before_step(self) -> None:
        self.check_safety()

    def _idle_tick(self) -> None:
        self.transport.hold()  # in "sync" the send is the wait; nothing to send must not skip it

    def ease_to(self, target: np.ndarray, duration_s: float, rate_hz: float, profile: str = "cosine") -> None:
        """Move the hand from its measured pose to ``target`` (deployment DOF order), ``"cosine"`` or ``"smoothstep"``.

        :meth:`check_hand` runs before every waypoint. The eased path is not low-passed (it is smooth
        already), but ``target_lpf`` restarts from ``target``, so the next command filters from where
        the hand was eased to rather than pulling it back toward the target before the ease.
        """
        self.check_hand()
        en.logger.info(f"[wuji] easing the hand to its target over {duration_s:g} s ({profile})")
        target = self._clip(np.asarray(target, dtype=np.float64))
        self.transport.ease_to(self.to_sdk(target), duration_s, rate_hz, profile, guard=self.check_hand)
        if self.target_lpf < 1.0:
            self._lpf_prev = target.copy()


bind_deployment(_WujiHand1, "wuji_hand_deployment")
bind_deployment(_WujiHand2_2, "wuji_hand_deployment")
