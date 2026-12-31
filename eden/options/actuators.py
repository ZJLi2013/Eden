"""Actuator specification options and motor presets (Unitree, DAMIAO, LimX, Wuji)."""

from __future__ import annotations
from typing import ClassVar

from eden.options.options import ConfigurableOptions
from eden.utils.actuator import (
    reflected_inertia,
    reflected_inertia_from_two_stage_planetary,
    raibert_heuristic_kp,
    raibert_heuristic_kd,
    raibert_heuristic_action_scale,
)


class ActuatorSpecOptions(ConfigurableOptions):
    """Specification of a single actuator's physical and control parameters.

    Attributes
    ----------
    STIFFNESS : float | None
        Stiffness of the actuator (different from control stiffness, i.e., kp) [N*m/rad]. ``None`` keeps the
        asset's.
    DAMPING : float | None
        Damping of the actuator (different from control damping, i.e., kd) [N*m*s/rad]. ``None`` keeps the
        asset's.
    FULL_TORQUE_SPEED : float
        (X1) Maximum Speed at Full Torque (T-N Curve Knee Point) [rad/s]
    NO_LOAD_SPEED : float
        (X2) No-Load Speed Test Result [rad/s]
    DRIVING_TORQUE_LIMIT : float
        (Y1) Driving Torque Limit, i.e., Torque and Speed in the Same Direction [N*m]
    BRAKING_TORQUE_LIMIT : float | None
        (Y2) Braking Torque Limit, i.e., Torque and Speed in the Opposite Direction [N*m]
    EFFORT_LIMIT : float
        Maximum torque limit to prevent mechanical damage [N*m]
    STATIC_FRICTION : float
        Static Friction Coefficient
    DYNAMIC_FRICTION : float
        Dynamic Friction Coefficient
    FRICTION_ACTIVATION_SPEED : float
        Velocity at which the friction is fully activated [rad/s]
    FRICTIONLOSS : float | None
        Passive joint dry friction the solver applies, the DOF's ``frictionloss`` [N*m]. ``None`` keeps the
        asset's. (``STATIC_FRICTION`` / ``DYNAMIC_FRICTION`` feed the actuator action modifier's torque model
        instead.)
    ROTOR_INERTIA : float | tuple[float, float, float]
        Rotor inertia of the motor [kg*m^2]
    GEAR_RATIO : float | tuple[float, float, float]
        Gear ratio of the gearbox

    NOTE
    ----
    Per-joint motor torque-speed envelope parameters.

    The torque-speed curve is defined as follows:

            Torque Limit, N·m
                ^
    Y2──────────|
                |──────────────Y1
                |              │\
                |              │ \
                |              │  \
                |              |   \
    ------------+--------------|------> velocity: rad/s
                              X1   X2
    """

    STIFFNESS: ClassVar[float | None] = None
    DAMPING: ClassVar[float | None] = None
    FULL_TORQUE_SPEED: ClassVar[float] = 1e9
    NO_LOAD_SPEED: ClassVar[float] = 1e9
    DRIVING_TORQUE_LIMIT: ClassVar[float] = 1e9
    BRAKING_TORQUE_LIMIT: ClassVar[float] = 1e9
    EFFORT_LIMIT: ClassVar[float] = 1e9
    STATIC_FRICTION: ClassVar[float] = 0.0
    DYNAMIC_FRICTION: ClassVar[float] = 0.0
    FRICTION_ACTIVATION_SPEED: ClassVar[float] = 0.01
    FRICTIONLOSS: ClassVar[float | None] = None

    ROTOR_INERTIA: ClassVar[float | tuple[float, float, float]] = 0.0
    GEAR_RATIO: ClassVar[float | tuple[float, float, float]] = 1.0

    @classmethod
    def ARMATURE(cls) -> float:
        if isinstance(cls.ROTOR_INERTIA, float):
            assert isinstance(cls.GEAR_RATIO, float), "Expected single-stage gearbox (1 gear ratio)"
            return reflected_inertia(cls.ROTOR_INERTIA, cls.GEAR_RATIO)
        elif isinstance(cls.ROTOR_INERTIA, tuple):
            assert isinstance(cls.GEAR_RATIO, tuple), "Expected two-stage planetary gearbox (3 gear ratios)"
            assert len(cls.ROTOR_INERTIA) == len(cls.GEAR_RATIO)
            assert len(cls.GEAR_RATIO) == 3, "Expected two-stage planetary gearbox (3 gear ratios)"
            return reflected_inertia_from_two_stage_planetary(cls.ROTOR_INERTIA, cls.GEAR_RATIO)
        else:
            return 0.0

    @classmethod
    def RAIBERT_HEURISTIC_KP(cls) -> float:
        """Return the control stiffness (kp) computed using the Raibert Heuristic [N*m/rad]."""
        return raibert_heuristic_kp(cls)

    @classmethod
    def RAIBERT_HEURISTIC_KD(cls, damping_ratio: float = 2.0) -> float:
        """Return the control damping (kd) computed using the Raibert Heuristic [N*m*s/rad]."""
        return raibert_heuristic_kd(cls, damping_ratio=damping_ratio)

    @classmethod
    def RAIBERT_HEURISTIC_ACTION_SCALE(cls) -> float:
        return raibert_heuristic_action_scale(cls)


class Unitree7520_22(ActuatorSpecOptions):
    """Unitree N7520-22.5 motor used in G1 robot."""

    FULL_TORQUE_SPEED: ClassVar[float] = 14.5
    NO_LOAD_SPEED: ClassVar[float] = 22.7
    DRIVING_TORQUE_LIMIT: ClassVar[float] = 111.0
    BRAKING_TORQUE_LIMIT: ClassVar[float] = 131.0
    EFFORT_LIMIT: ClassVar[float] = 139.0
    STATIC_FRICTION: ClassVar[float] = 2.4
    DYNAMIC_FRICTION: ClassVar[float] = 0.24
    ROTOR_INERTIA: ClassVar[tuple[float, float, float]] = (
        0.489e-4,
        0.109e-4,
        0.738e-4,
    )
    GEAR_RATIO: ClassVar[tuple[float, float, float]] = (1.0, 4.5, 5.0)


class Unitree7520_14(ActuatorSpecOptions):
    """Unitree N7520-14.3 motor used in G1 robot."""

    FULL_TORQUE_SPEED: ClassVar[float] = 22.63
    NO_LOAD_SPEED: ClassVar[float] = 35.52
    DRIVING_TORQUE_LIMIT: ClassVar[float] = 71.0
    BRAKING_TORQUE_LIMIT: ClassVar[float] = 83.3
    EFFORT_LIMIT: ClassVar[float] = 88.0
    STATIC_FRICTION: ClassVar[float] = 1.6
    DYNAMIC_FRICTION: ClassVar[float] = 0.16
    ROTOR_INERTIA: ClassVar[tuple[float, float, float]] = (
        0.489e-4,
        0.098e-4,
        0.533e-4,
    )
    GEAR_RATIO: ClassVar[tuple[float, float, float]] = (1.0, 4.5, 1.0 + (48 / 22))


class Unitree5020_16(ActuatorSpecOptions):
    """Unitree N5020-16 motor used in G1 robot."""

    FULL_TORQUE_SPEED: ClassVar[float] = 30.86
    NO_LOAD_SPEED: ClassVar[float] = 40.13
    DRIVING_TORQUE_LIMIT: ClassVar[float] = 24.8
    BRAKING_TORQUE_LIMIT: ClassVar[float] = 31.9
    EFFORT_LIMIT: ClassVar[float] = 25.0
    STATIC_FRICTION: ClassVar[float] = 0.6
    DYNAMIC_FRICTION: ClassVar[float] = 0.06
    ROTOR_INERTIA: ClassVar[tuple[float, float, float]] = (
        0.139e-4,
        0.017e-4,
        0.169e-4,
    )
    GEAR_RATIO: ClassVar[tuple[float, float, float]] = (1.0, 1.0 + (46 / 18), 1.0 + (56 / 16))


class Unitree5020_16_DOUBLE(Unitree5020_16):
    """Two Unitree N5020-16 motors driving a single joint via a 4-bar linkage.

    Used for G1 waist pitch/roll and G1 ankle pitch/roll.

    Assumes a nominal 1:1 linkage ratio. Under this assumption:
      - Joint speed limits are identical to a single motor (rotors spin
        synchronously at joint speed).
      - Joint torque, friction, and reflected inertia are the sum of both
        motors' contributions.

    Note that the true effective armature is configuration-dependent because of the linkage geometry.
    """

    DRIVING_TORQUE_LIMIT: ClassVar[float] = Unitree5020_16.DRIVING_TORQUE_LIMIT * 2
    BRAKING_TORQUE_LIMIT: ClassVar[float] = Unitree5020_16.BRAKING_TORQUE_LIMIT * 2
    EFFORT_LIMIT: ClassVar[float] = Unitree5020_16.EFFORT_LIMIT * 2
    STATIC_FRICTION: ClassVar[float] = Unitree5020_16.STATIC_FRICTION * 2
    DYNAMIC_FRICTION: ClassVar[float] = Unitree5020_16.DYNAMIC_FRICTION * 2
    ROTOR_INERTIA: ClassVar[tuple[float, float, float]] = (
        Unitree5020_16.ROTOR_INERTIA[0] * 2.0,
        Unitree5020_16.ROTOR_INERTIA[1] * 2.0,
        Unitree5020_16.ROTOR_INERTIA[2] * 2.0,
    )


class Unitree4010_25(ActuatorSpecOptions):
    """Unitree W4010-25 motor used in G1 robot."""

    FULL_TORQUE_SPEED: ClassVar[float] = 15.3
    NO_LOAD_SPEED: ClassVar[float] = 24.76
    DRIVING_TORQUE_LIMIT: ClassVar[float] = 4.8
    BRAKING_TORQUE_LIMIT: ClassVar[float] = 8.6
    EFFORT_LIMIT: ClassVar[float] = 5.0
    STATIC_FRICTION: ClassVar[float] = 0.6
    DYNAMIC_FRICTION: ClassVar[float] = 0.06
    ROTOR_INERTIA: ClassVar[tuple[float, float, float]] = (
        0.068e-4,
        0.0,
        0.0,
    )
    GEAR_RATIO: ClassVar[tuple[float, float, float]] = (1.0, 5.0, 5.0)


class Unitree8010_6(ActuatorSpecOptions):
    """Unitree M8010-6 motor used in Go1 robot."""

    FULL_TORQUE_SPEED: ClassVar[float] = 13.5
    NO_LOAD_SPEED: ClassVar[float] = 30.0
    DRIVING_TORQUE_LIMIT: ClassVar[float] = 20.2
    BRAKING_TORQUE_LIMIT: ClassVar[float] = 23.4
    EFFORT_LIMIT: ClassVar[float] = 23.7
    ROTOR_INERTIA: ClassVar[float] = 0.000111842
    GEAR_RATIO: ClassVar[float] = 6.33


class Unitree8010_6Calf(Unitree8010_6):
    """Unitree M8010-6 motor used in Go1 robot with 1.5 gear ratio (linkage ratio) for calf joint."""

    FULL_TORQUE_SPEED: ClassVar[float] = Unitree8010_6.FULL_TORQUE_SPEED / 1.5
    NO_LOAD_SPEED: ClassVar[float] = Unitree8010_6.NO_LOAD_SPEED / 1.5
    DRIVING_TORQUE_LIMIT: ClassVar[float] = Unitree8010_6.DRIVING_TORQUE_LIMIT * 1.5
    BRAKING_TORQUE_LIMIT: ClassVar[float] = Unitree8010_6.BRAKING_TORQUE_LIMIT * 1.5
    EFFORT_LIMIT: ClassVar[float] = Unitree8010_6.EFFORT_LIMIT * 1.5
    GEAR_RATIO: ClassVar[float] = Unitree8010_6.GEAR_RATIO * 1.5


class UnitreeGo2HV(ActuatorSpecOptions):
    """Unitree Go2 HV motor used in Go2 robot (this is a best guess)."""

    FULL_TORQUE_SPEED: ClassVar[float] = 16.0
    NO_LOAD_SPEED: ClassVar[float] = 36.0
    DRIVING_TORQUE_LIMIT: ClassVar[float] = 30.0
    BRAKING_TORQUE_LIMIT: ClassVar[float] = 34.5
    EFFORT_LIMIT: ClassVar[float] = 35.55
    ROTOR_INERTIA: ClassVar[float] = 0.000125
    GEAR_RATIO: ClassVar[float] = 6.22


class UnitreeGo2HVCalf(UnitreeGo2HV):
    """Unitree Go2 HV motor used in Go2 robot with 1.5 gear ratio (linkage ratio) for calf joint."""

    FULL_TORQUE_SPEED: ClassVar[float] = UnitreeGo2HV.FULL_TORQUE_SPEED / 1.5
    NO_LOAD_SPEED: ClassVar[float] = UnitreeGo2HV.NO_LOAD_SPEED / 1.5
    DRIVING_TORQUE_LIMIT: ClassVar[float] = UnitreeGo2HV.DRIVING_TORQUE_LIMIT * 1.5
    BRAKING_TORQUE_LIMIT: ClassVar[float] = UnitreeGo2HV.BRAKING_TORQUE_LIMIT * 1.5
    EFFORT_LIMIT: ClassVar[float] = UnitreeGo2HV.EFFORT_LIMIT * 1.5
    GEAR_RATIO: ClassVar[float] = UnitreeGo2HV.GEAR_RATIO * 1.5


class DamiaoDM4310(ActuatorSpecOptions):
    """DAMIAO DM-J4310-2EC servo motor used as the wrist-joint and gripper motor on the i2rt YAM arm.

    24V, 10:1 internal planetary gearbox, gearbox-output peak torque 7 N·m, driving
    J4-J6 plus the fingers.

    Speed/torque values are at the gearbox output shaft per the data sheet;
    ``ROTOR_INERTIA`` is the motor-side rotor inertia and ``GEAR_RATIO``
    folds in the internal planetary, so :meth:`ARMATURE` returns the
    joint-side reflected armature.
    """

    FULL_TORQUE_SPEED: ClassVar[float] = 12.57  # 120 rpm
    NO_LOAD_SPEED: ClassVar[float] = 20.94  # 200 rpm
    DRIVING_TORQUE_LIMIT: ClassVar[float] = 3.0
    BRAKING_TORQUE_LIMIT: ClassVar[float] = 3.0
    EFFORT_LIMIT: ClassVar[float] = 7.0
    ROTOR_INERTIA: ClassVar[float] = 0.000018  # TODO
    GEAR_RATIO: ClassVar[float] = 10.0


class DamiaoDM4340(ActuatorSpecOptions):
    """DAMIAO DM-J4340-2EC servo motor (24V variant).

    40:1 internal planetary gearbox, joint-side nominal/peak torque 9 / 27 N·m.

    Datasheet (24V): nominal current 2.5 A, peak current 8 A,
    nominal torque 9 N·m, peak torque 27 N·m,
    nominal speed 36 rpm, max no-load speed 52 rpm.

    Speed/torque values are at the gearbox output shaft per the data sheet;
    ``ROTOR_INERTIA`` is the motor-side rotor inertia and ``GEAR_RATIO``
    folds in the internal planetary, so :meth:`ARMATURE` returns the
    joint-side reflected armature (≈ 0.032 kg·m²).
    """

    FULL_TORQUE_SPEED: ClassVar[float] = 3.77  # 36 rpm
    NO_LOAD_SPEED: ClassVar[float] = 5.45  # 52 rpm
    DRIVING_TORQUE_LIMIT: ClassVar[float] = 9.0
    BRAKING_TORQUE_LIMIT: ClassVar[float] = 9.0
    EFFORT_LIMIT: ClassVar[float] = 27.0
    ROTOR_INERTIA: ClassVar[float] = 2e-5  # TODO
    GEAR_RATIO: ClassVar[float] = 40.0


class LimxOliActuator(ActuatorSpecOptions):
    """LimX Oli (HU_D04) actuator base.

    LimX publishes no datasheets, so only EFFORT_LIMIT (the deployed
    ``user_torque_limit``) and the joint-side reflected armature are set; speed and
    friction stay at defaults (TODO). The gearbox split is unknown, so the reflected
    armature (the ``armature`` in the RL MJCF ``HU_D04_01_agmr.xml``) is encoded
    directly as ``ROTOR_INERTIA`` with ``GEAR_RATIO = 1``.
    """

    GEAR_RATIO: ClassVar[float] = 1.0


class LimxOliHipKnee(LimxOliActuator):
    """Oli hip + knee actuator (140 N·m class)."""

    EFFORT_LIMIT: ClassVar[float] = 140.0
    ROTOR_INERTIA: ClassVar[float] = 0.14125  # reflected armature [kg*m^2]


class LimxOliAnkleWaist(LimxOliActuator):
    """Oli ankle + waist actuator (42 N·m class).

    Ankle (``*_achilles`` push-rods) and waist roll/pitch (``waist_A``/``waist_B``)
    are parallel linkages, so the effective reflected armature (0.09488) is ~14%
    above the physical single-joint value (0.0835).
    """

    EFFORT_LIMIT: ClassVar[float] = 42.0
    ROTOR_INERTIA: ClassVar[float] = 0.09488  # reflected armature [kg*m^2]


class LimxOliShoulderElbow(LimxOliActuator):
    """Oli shoulder + elbow actuator (42 N·m class, direct drive)."""

    EFFORT_LIMIT: ClassVar[float] = 42.0
    ROTOR_INERTIA: ClassVar[float] = 0.0886706  # reflected armature [kg*m^2]


class LimxOliWristHead(LimxOliActuator):
    """Oli wrist + head actuator (19 N·m class)."""

    EFFORT_LIMIT: ClassVar[float] = 19.0
    ROTOR_INERTIA: ClassVar[float] = 0.0153218  # reflected armature [kg*m^2]


class WujiHand2Actuator(ActuatorSpecOptions):
    """Wuji Hand 2 finger actuator base: an MIT-impedance servo driven through ``wuji_sdk``.

    Legacy MIT firmware took kp / kd in MIT units and a current limit in amperes. One MIT unit is
    ``AMPS_PER_MIT_UNIT`` A, and ``TORQUE_CONSTANT`` is the joint-side output torque per ampere, so a
    joint-space gain is the MIT gain times ``AMPS_PER_MIT_UNIT * TORQUE_CONSTANT``. The presets use
    :meth:`JOINT_GAIN` to derive their default gains from pen spin's MIT gains; the deploy runs the hand in
    MIT_V2 (firmware 3.1.0+), whose gains are already in joint space, and converts nothing. Values from wuji-mjlab
    v2026.10.22 ``tasks/pen_spin/config/wuji_hand2/hand2_constants.py``; upstream does not name the motors,
    so the subclasses are named by the joints they drive.

    ``AMPS_PER_MIT_UNIT`` is 1.91147, the factor of Wuji's published pen-spin configuration, so the simulated
    gains reproduce that training setup. (Legacy-MIT firmware v2.13.1 and v3.0.0 converted at 1.98413 A per
    unit.)

    Each subclass is one of the hand's seven motor models, as Wuji groups them. ``ROTOR_INERTIA`` (with
    ``GEAR_RATIO`` 1, so it is the joint-side armature, as the LimX specs encode theirs) and ``FRICTIONLOSS``
    are the mean of upstream's per-joint values over the joints that model drives. Upstream's armature is
    Wuji's per-joint table and its friction loss was identified on one right hand (the left-hand presets use
    the same values), and every joint sits within upstream's domain-randomization band of its model's mean
    (armature x0.5-2, friction loss x0.5-1.5), so the spread within a model is treated as unit spread. A model
    driving one joint takes that joint's value.

    ``DAMPING`` stays ``None``: upstream identified joint damping per joint on the same hand, from 0 to
    4.3e-3 N*m*s/rad, and does not randomize it, so a model's mean would move some joints off zero and cut
    others to a third. Damping is the robot's to set per joint (``_WujiHand2_2`` sets zero, as wuji-sim does).

    The current a task runs the hand at, and so its torque ceiling, is the robot's operating point
    (``_WujiHand2_2.current_limit_a``), so ``EFFORT_LIMIT`` keeps the base's unknown default.
    """

    TORQUE_CONSTANT: ClassVar[float] = 0.0  # [N*m/A]
    AMPS_PER_MIT_UNIT: ClassVar[float] = 1.9114709702965849

    @classmethod
    def JOINT_GAIN(cls, mit_gain: float) -> float:
        """The joint-space kp [N*m/rad] or kd [N*m*s/rad] of an MIT-unit gain."""
        return mit_gain * cls._joint_gain_per_mit_unit()

    @classmethod
    def MIT_GAIN(cls, joint_gain: float) -> float:
        """The MIT-unit gain of a joint-space kp or kd; the inverse of :meth:`JOINT_GAIN`."""
        return joint_gain / cls._joint_gain_per_mit_unit()

    @classmethod
    def _joint_gain_per_mit_unit(cls) -> float:
        if not cls.TORQUE_CONSTANT > 0:
            motors = ", ".join(sub.__name__ for sub in WujiHand2Actuator.__subclasses__())
            raise ValueError(
                f"{cls.__name__}.TORQUE_CONSTANT is {cls.TORQUE_CONSTANT!r}, so no gain converts between MIT units and "
                f"joint space through it. Map the joint to a Wuji Hand 2 motor ({motors}), or give "
                f"{cls.__name__} its motor's TORQUE_CONSTANT in N*m/A. Do not skip the conversion: the firmware would "
                "run the joint at other gains than the policy trained at."
            )
        return cls.AMPS_PER_MIT_UNIT * cls.TORQUE_CONSTANT


class WujiHand2Flex(WujiHand2Actuator):
    """Thumb CMC flexion and index / middle / ring MCP flexion."""

    TORQUE_CONSTANT: ClassVar[float] = 0.4136
    ROTOR_INERTIA: ClassVar[float] = 1.4981e-4  # mean of 4 joints
    GEAR_RATIO: ClassVar[float] = 1.0
    FRICTIONLOSS: ClassVar[float] = 4.0709e-2


class WujiHand2ThumbAbd(WujiHand2Actuator):
    """Thumb CMC abduction."""

    TORQUE_CONSTANT: ClassVar[float] = 0.3545
    ROTOR_INERTIA: ClassVar[float] = 1.366389e-4
    GEAR_RATIO: ClassVar[float] = 1.0
    FRICTIONLOSS: ClassVar[float] = 0.0342266392


class WujiHand2ThumbMcp(WujiHand2Actuator):
    """Thumb MCP."""

    TORQUE_CONSTANT: ClassVar[float] = 0.2216
    ROTOR_INERTIA: ClassVar[float] = 1.273553e-4
    GEAR_RATIO: ClassVar[float] = 1.0
    FRICTIONLOSS: ClassVar[float] = 0.0187921182


class WujiHand2ThumbIp(WujiHand2Actuator):
    """Thumb IP."""

    TORQUE_CONSTANT: ClassVar[float] = 0.1329
    ROTOR_INERTIA: ClassVar[float] = 8.768902e-5
    GEAR_RATIO: ClassVar[float] = 1.0
    FRICTIONLOSS: ClassVar[float] = 0.0122545518


class WujiHand2Finger(WujiHand2Actuator):
    """Index / middle / ring MCP abduction, PIP and DIP."""

    TORQUE_CONSTANT: ClassVar[float] = 0.1673
    ROTOR_INERTIA: ClassVar[float] = 5.7249e-5  # mean of 9 joints
    GEAR_RATIO: ClassVar[float] = 1.0
    FRICTIONLOSS: ClassVar[float] = 1.9409e-2


class WujiHand2PinkyFlex(WujiHand2Actuator):
    """Pinky MCP flexion."""

    TORQUE_CONSTANT: ClassVar[float] = 0.4461
    ROTOR_INERTIA: ClassVar[float] = 9.706259e-5
    GEAR_RATIO: ClassVar[float] = 1.0
    FRICTIONLOSS: ClassVar[float] = 0.0338251954


class WujiHand2Pinky(WujiHand2Actuator):
    """Pinky MCP abduction, PIP and DIP."""

    TORQUE_CONSTANT: ClassVar[float] = 0.1115
    ROTOR_INERTIA: ClassVar[float] = 4.4114e-5  # mean of 3 joints
    GEAR_RATIO: ClassVar[float] = 1.0
    FRICTIONLOSS: ClassVar[float] = 1.7760e-2
