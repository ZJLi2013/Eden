"""GMT policy unit tests: robot config overrides and pure-PyTorch policy network."""

from __future__ import annotations

import torch

from eden.extensions.policies.gmt.policy import _GMTPolicyNet, gmt_g1_robot


def test_overrides_reach_the_robot_and_keep_the_training_values():
    """e.g. ``file=`` for exact-MJCF fidelity."""
    stock = gmt_g1_robot()
    robot = gmt_g1_robot(file="custom_g1.xml")
    assert robot.file == "custom_g1.xml"
    assert robot.default_dofs_pos == stock.default_dofs_pos and robot.default_dofs_pos
    assert robot.default_dofs_armature == stock.default_dofs_armature and robot.default_dofs_armature


def test_gmt_policy_net_runs_on_cpu_without_torch_jit():
    net = _GMTPolicyNet().eval()
    with torch.no_grad():
        out = net(torch.zeros(3, 2154))
    assert out.shape == (3, 23)
    assert torch.isfinite(out).all()
