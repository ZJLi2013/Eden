"""Wuji Hand 2 hand2_2 built, covered and skeleton, both sides: wuji-sim's joint dynamics, the frames, the mount
root, and a fist that does not collide with itself.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch
from genesis.utils import geom as gu

from eden.options.robots import (
    DexManipulatorOptions,
    FrankaResearch3,
    WujiHand2_2_L,
    WujiHand2_2_R,
    WujiHand2_2Skeleton_L,
    WujiHand2_2Skeleton_R,
)
from tests.options.robots.conftest import build_scene, dofs_in_declared_order, link_pose, links_pos, set_dofs
from tests.support.wuji import WUJI_SIM_FIST

pytestmark = pytest.mark.requires_genesis

_TIPS = ["thumb_tip", "index_finger_tip", "middle_finger_tip", "ring_finger_tip", "pinky_tip"]
# Entity name -> (options class, joint prefix, is_fixed_base, with_mount). The ``free_*`` hands keep the presets'
# default free base, a free joint on the root; the others are welded to the world. The ``wrist_*`` hands drop the
# mount plate and are rooted at the wrist.
_HANDS = {
    "r": (WujiHand2_2_R, "r", True, True),
    "l": (WujiHand2_2_L, "l", True, True),
    "skeleton_r": (WujiHand2_2Skeleton_R, "r", True, True),
    "skeleton_l": (WujiHand2_2Skeleton_L, "l", True, True),
    "free_r": (WujiHand2_2_R, "r", False, True),
    "free_skeleton_l": (WujiHand2_2Skeleton_L, "l", False, True),
    "wrist_r": (WujiHand2_2_R, "r", True, False),
    "free_wrist_skeleton_l": (WujiHand2_2Skeleton_L, "l", False, False),
}


def _options(name: str, **overrides):
    cls, _, fixed, mount = _HANDS[name]
    return cls(**({"is_fixed_base": True} if fixed else {}), **({} if mount else {"with_mount": False}), **overrides)


@pytest.fixture(scope="module")
def _env():
    hands = {name: _options(name, default_root_pos=(0.5 * i, 0.0, 0.3)) for i, name in enumerate(_HANDS)}
    # An arm rig with the hand at its preset defaults, as ``test_g1_wuji`` / ``test_oli_wuji`` weld it to the
    # humanoids. The FR3 flange's +z points out of the arm and the Wuji fingers run along the hand's -z, so the mount
    # turns the hand half a turn about x; at the identity, the hand folds back into link5 and link6.
    arm_rig = DexManipulatorOptions(
        arm=FrankaResearch3(default_root_pos=(4.0, 0.0, 0.0)),
        ee_link="attachment",
        attach_quat=(0.0, 1.0, 0.0, 0.0),
        hand=WujiHand2_2_R(),
    )
    return build_scene(**hands, robot=arm_rig)


def _frames(prefix: str) -> list[str]:
    return [f"{prefix}_wrist", f"{prefix}_wrist_imu_frame"] + [f"{prefix}_{t}" for t in _TIPS]


@pytest.fixture
def env(_env):
    yield _env
    _env.reset()


@pytest.mark.parametrize("name", _HANDS)
def test_every_declared_joint_and_frame_resolves_on_the_root(env, name):
    """The fingertip and IMU frames are sites in upstream's MJCF; Eden's MJCF wraps each in a body Genesis keeps. The
    root is the mount plate, or the wrist without it.
    """
    hand, (cls, prefix, _, mount) = env.entities[name], _HANDS[name]
    declared = cls.model_fields["dofs_name"].default
    assert hand.num_dofs == 20
    assert dofs_in_declared_order(hand, declared) == declared
    assert hand.base_link_name == f"{prefix}_{'mount' if mount else 'wrist'}"
    kept = _frames(prefix)
    assert set(hand.find_named_links_idx_local(kept, preserve_order=True)[0]) == set(kept)


@pytest.mark.parametrize("name", _HANDS)
def test_is_fixed_base_decides_whether_the_root_carries_a_free_joint(env, name):
    """Upstream's MJCF has no free joint: a free hand (the default) gets one on its root at load, so a composite rig
    can weld it. The saved ``file`` stays upstream's either way.
    """
    hand, (cls, _, fixed, _) = env.entities[name], _HANDS[name]
    assert _options(name).file == cls.model_fields["file"].default
    assert hand.has_immobile_base is fixed
    assert len(hand.free_joints) == (0 if fixed else 1)
    assert cls().is_fixed_base is False


def test_a_default_hand_welds_to_an_arm_flange_and_stays_on_it(env):
    """The weld removes the hand's free joint, seats the mount on the flange, and holds it there while the
    hand tracks its own PD targets without touching the arm.
    """
    arm, hand = env.entities["robot"], env.entities["hand"]
    assert (hand.num_dofs, hand.has_immobile_base, hand.free_joints) == (20, True, [])

    def seat():
        flange_pos, flange_quat = link_pose(arm, "attachment")
        mount_pos, mount_quat = link_pose(hand, "r_mount")
        return mount_pos - flange_pos, gu.quat_to_R(flange_quat).T @ gu.quat_to_R(mount_quat)

    offset0, rot0 = seat()
    np.testing.assert_allclose(offset0, 0.0, atol=1e-6)
    flange_pos, flange_quat = link_pose(arm, "attachment")
    tips = (links_pos(hand, [f"r_{t}" for t in _TIPS]) - flange_pos) @ gu.quat_to_R(flange_quat)
    assert tips[:, 2].mean() > 0.1  # out along the flange axis, not back along the arm
    probe = ("r_index_finger_mcp_flex", "r_middle_finger_mcp_flex", "r_thumb_cmc_flex")
    target = hand.get_dofs_pos().clone()
    for name in probe:
        target[:, hand.dofs_name.index(name)] = 0.8
    hand.control_dofs_pos(target)
    try:
        for _ in range(300):
            env.scene.step()
        offset, rot = seat()
        np.testing.assert_allclose(offset, 0.0, atol=1e-4)
        np.testing.assert_allclose(rot, rot0, atol=1e-4)
        assert int(hand.get_contacts(with_entity=arm)["valid_mask"].sum()) == 0
        reached = hand.get_dofs_pos()
        for name in probe:
            assert float(reached[0, hand.dofs_name.index(name)]) == pytest.approx(0.8, abs=0.05)
    finally:
        hand.control_dofs_pos(torch.zeros_like(target))


def test_is_fixed_base_reaches_an_mjcf_of_your_own(tmp_path):
    """The flag holds for any ``file``: at load, a root body without a joint gets a free joint for a free base, and
    one with a free joint loses it when fixed.
    """
    box = '<geom type="box" size="0.01 0.01 0.01"/>'
    bare, free = tmp_path / "bare.xml", tmp_path / "free.xml"
    bare.write_text(f'<mujoco><worldbody><body name="base">{box}</body></worldbody></mujoco>')
    free.write_text(f'<mujoco><worldbody><body name="base"><freejoint/>{box}</body></worldbody></mujoco>')

    def root_joints(options) -> list[str]:
        body = ET.parse(options.resolve_runtime_file()).getroot().find("worldbody/body")
        return [child.tag for child in body if child.tag in ("freejoint", "joint")]

    assert WujiHand2_2_R.mjcf_follows_is_fixed_base
    assert root_joints(WujiHand2_2_R(file=str(bare))) == ["freejoint"]
    assert root_joints(WujiHand2_2_R(file=str(bare), is_fixed_base=True)) == []
    assert root_joints(WujiHand2_2_R(file=str(free), is_fixed_base=True)) == []


@pytest.mark.parametrize("name", ["skeleton_r", "skeleton_l", "r"])
def test_genesis_draws_each_surface_once_and_still_collides_with_it(env, name):
    """The MJCF pairs each visual geom with a group-2 collision geom of the same mesh, which Genesis would draw too.
    Loaded, those collision geoms are in group 3: the hand draws the MJCF's visual geoms alone and keeps every
    collision geom.
    """
    hand, cls = env.entities[name], _HANDS[name][0]
    source = ET.parse(cls().fetch_asset()).getroot()
    visual = [g for g in source.iter("geom") if g.get("contype") == "0" and g.get("conaffinity") == "0"]
    assert sum(len(link.vgeoms) for link in hand.links) == len(visual)
    assert len(hand.geoms) == len(list(source.iter("geom"))) - len(visual)
    if name.startswith("skeleton"):  # one visual mesh per link; the covered hand adds visual-only cylinders
        assert all(len(link.vgeoms) == len(link.geoms) for link in hand.links)


def test_without_the_mount_the_hand_is_the_same_hand_rooted_at_its_wrist(env):
    """``with_mount=False`` drops the 69 g plate and puts the wrist where the root was asked to be; every frame keeps
    its place against the wrist, and the fist still brings no kept pair into contact (the fist test covers it).
    """
    mounted, bare = env.entities["r"], env.entities["wrist_r"]
    for hand in (mounted, bare):
        set_dofs(hand, {})
    np.testing.assert_allclose(
        link_pose(bare, "r_wrist")[0], (0.5 * list(_HANDS).index("wrist_r"), 0.0, 0.3), atol=1e-6
    )
    rel = [links_pos(h, _frames("r")) - links_pos(h, _frames("r"))[:1] for h in (mounted, bare)]
    # Upstream turns the wrist 8e-6 rad from the plate, which goes with the plate: 1 um at the fingertips.
    np.testing.assert_allclose(rel[0], rel[1], atol=1e-5)
    masses = [sum(float(link.get_mass()) for link in h.links) for h in (mounted, bare)]
    np.testing.assert_allclose(masses, [0.7836, 0.7146], atol=1e-6)
    assert "r_mount" not in {link.name for link in bare.links}


@pytest.mark.parametrize(("covered", "skeleton", "prefix"), [("r", "skeleton_r", "r"), ("l", "skeleton_l", "l")])
def test_the_cover_adds_contact_geometry_and_mass_on_the_same_frames(env, covered, skeleton, prefix):
    """wuji-description v2026.11.26: 21 cover pieces, 95.8 g in all, so 783.6 g against the bare hand's 687.8 g."""
    hands = env.entities[covered], env.entities[skeleton]
    for hand in hands:
        set_dofs(hand, {})
    rel = [links_pos(h, _frames(prefix)) - links_pos(h, _frames(prefix))[:1] for h in hands]
    np.testing.assert_allclose(rel[0], rel[1], atol=1e-6)
    masses = [sum(float(link.get_mass()) for link in h.links) for h in hands]
    np.testing.assert_allclose(masses, [0.7836, 0.6878], atol=1e-6)
    assert [len(h.geoms) for h in hands] == [48, 27]


# wuji-sim v2026.11.23 ``wuji_sim/model_overrides.toml``, in ``dofs_name`` order: ``joint_armature`` and
# ``joint_torque_limit`` ("1.5 A current limit x torque constant", given to 1e-3 N*m).
_WUJI_SIM = {
    "armature": [
        1.457162066834878e-4, 1.3663892981144644e-4, 1.2735528418833324e-4, 8.768902139971928e-5,
        1.1304740105532539e-4, 5.1271605241470905e-5, 4.843782959990254e-5, 7.906192627320932e-5,
        2.0110478286346846e-4, 7.106655434321573e-5, 6.05474605842666e-5, 5.659271669130923e-5,
        1.3938973043403448e-4, 3.544107855351169e-5, 5.233973575843903e-5, 6.0479482928204684e-5,
        9.70625901007757e-5, 3.8260542056944675e-5, 4.664456024117704e-5, 4.74377771614785e-5,
    ],
    "force_limits": [
        0.620, 0.532, 0.332, 0.200, 0.620, 0.251, 0.251, 0.251, 0.620, 0.251, 0.251, 0.251,
        0.620, 0.251, 0.251, 0.251, 0.669, 0.167, 0.167, 0.167,
    ],
}  # fmt: skip
# wuji-sim's pen-spin example (``examples/_shared/pen_spin.py``): MIT kp 3.0 and kd by joint position, through
# 1.91147 A per MIT unit and each joint's torque constant.
_TORQUE_CONSTANT = (
    [0.4136, 0.3545, 0.2216, 0.1329] + [0.4136, 0.1673, 0.1673, 0.1673] * 3 + [0.4461, 0.1115, 0.1115, 0.1115]
)
_JOINT_GAIN = [kt * 1.9114709702965849 for kt in _TORQUE_CONSTANT]
_MIT_KD = [0.075, 0.07, 0.05, 0.05] * 5


@pytest.mark.parametrize("name", _HANDS)
def test_the_solver_runs_wuji_sims_joint_dynamics(env, name):
    """Per-joint armature, wuji-sim's torque limits, zero friction loss and damping, and the pen-spin gains, in place
    of the MJCF's own armature and position-actuator gains.
    """
    hand = env.entities[name]
    lower, upper = hand.get_dofs_force_range()
    expected = {
        "kp": [3.0 * g for g in _JOINT_GAIN],
        "kd": [kd * g for kd, g in zip(_MIT_KD, _JOINT_GAIN)],
        "armature": _WUJI_SIM["armature"],
        "damping": [0.0] * 20,
        "frictionloss": [0.0] * 20,
    }
    for field, got in (
        ("kp", hand.get_dofs_kp()),
        ("kd", hand.get_dofs_kd()),
        ("armature", hand.get_dofs_armature()),
        ("damping", hand.get_dofs_damping()),
        ("frictionloss", hand.get_dofs_frictionloss()),
    ):
        got = got.reshape(-1, hand.num_dofs)[0].cpu().double()
        torch.testing.assert_close(got, torch.tensor(expected[field]).double(), atol=1e-9, rtol=1e-5, msg=field)
    for bound in (upper, -lower):
        got = bound.reshape(-1, hand.num_dofs)[0].cpu().double()
        torch.testing.assert_close(got, 1.5 * torch.tensor(_TORQUE_CONSTANT).double())
        # Within wuji-sim's rounding, except thumb IP: wuji-sim lists 0.200 N*m, and 1.5 A times its 0.1329 N*m/A
        # (the torque constant its pen-spin example also uses) is 0.19935.
        torch.testing.assert_close(got, torch.tensor(_WUJI_SIM["force_limits"]).double(), atol=7e-4, rtol=0)


@pytest.mark.parametrize("name", _HANDS)
def test_up_and_front_load_the_hand_fingers_up_palm_forward(env, name):
    """``up``/``front`` map the model's finger axis (-Z) to world +Z and the palm normal (+/-Y) to world +X."""
    hand, prefix = env.entities[name], _HANDS[name][1]
    frames = [f"{prefix}_wrist"] + [f"{prefix}_{t}" for t in _TIPS]
    set_dofs(hand, {})
    rest = links_pos(hand, frames)
    finger_axis = rest[1:].mean(axis=0) - rest[0]
    assert finger_axis[2] / np.linalg.norm(finger_axis) > 0.9

    set_dofs(
        hand, {f"{prefix}_{f}_{j}": 0.5 for f in ("index_finger", "middle_finger") for j in ("mcp_flex", "pip", "dip")}
    )
    curl = (links_pos(hand, frames)[1:] - rest[1:]).mean(axis=0)
    assert curl[0] / np.linalg.norm(curl) > 0.5


@pytest.mark.parametrize("name", _HANDS)
def test_closing_into_wuji_sims_fist_brings_no_pair_the_mjcf_keeps_into_contact(env, name):
    """The MJCF's contact excludes reach Genesis: loaded from the URDF, which cannot carry them, the covered hand
    touches itself within the first fifth of the way, and the bare hand near the fist.

    Only the pairs the MJCF keeps can collide. On the covered hand that leaves out most cover-piece and sensor-pad
    pairs, so this shows the excludes are honoured, not that the cover never meets the fingers.
    """
    hand, prefix = env.entities[name], _HANDS[name][1]
    for alpha in np.linspace(0.0, 1.0, 11):
        set_dofs(hand, {f"{prefix}_{joint}": alpha * q for joint, q in WUJI_SIM_FIST.items()})
        pairs = hand.detect_collision(envs_idx=[0])[0]
        n_contacts = int(((pairs[:, 0] >= 0) & (pairs[:, 1] >= 0)).sum().item())
        assert n_contacts == 0, f"self-contact at {alpha:.1f} of the way to the fist"
