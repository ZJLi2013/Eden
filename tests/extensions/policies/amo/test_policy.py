"""AMO policy unit tests: pure-PyTorch policy and adapter networks without ``torch.jit``."""

from __future__ import annotations

import torch

from eden.extensions.policies.amo.custom_terms.observations import _AMOAdapterNet
from eden.extensions.policies.amo.policy import _AMOPolicyNet


def test_amo_policy_and_adapter_nets_run_on_cpu_without_torch_jit():
    policy = _AMOPolicyNet().eval()
    adapter = _AMOAdapterNet().eval()
    with torch.no_grad():
        actions = policy(torch.zeros(2, 1043), torch.zeros(2, 2325))
        adapted = adapter(torch.zeros(2, 12))
    assert actions.shape == (2, 15)
    assert adapted.shape == (2, 15)
    assert torch.isfinite(actions).all() and torch.isfinite(adapted).all()
