"""Shared rsl_rl helpers in ``eden.envs.wrappers.rsl_rl_compat`` on ``rsl-rl-lib >= 6.1``."""

from __future__ import annotations

import logging
import types
from collections import deque

import pytest
import torch
from tensordict import TensorDict

from eden.envs.wrappers.rsl_rl_compat import (
    FINAL_OBS_KEY,
    MEAN_REWARD_KEY,
    current_iteration,
    episode_buffers,
    next_start_iteration,
    ppo_stats,
    raise_if_nonfinite,
    record_env_step_nonfinite,
    stock_nan_check_reads_nested_groups,
)
from eden.utils.warning import warn_once


def test_ppo_stats_reports_learning_rate_and_optional_mean_policy_std():
    assert ppo_stats(1e-3, torch.tensor([0.5, 1.5])) == {
        "Optimizer/learning_rate": 1e-3,
        "Model/mean_policy_std": 1.0,
    }
    assert ppo_stats(1e-3, None) == {"Optimizer/learning_rate": 1e-3}


def test_episode_buffers_read_rsl_rl_and_custom_logger_layouts_and_name_both_when_missing():
    custom = types.SimpleNamespace(rewbuffer=deque([1.0]), lenbuffer=deque([5.0]))
    stock = types.SimpleNamespace(step_buffers={MEAN_REWARD_KEY: deque([2.0])}, length_buffer=deque([6.0]))
    before_any_episode = types.SimpleNamespace(step_buffers={}, length_buffer=deque())
    assert episode_buffers(custom) == (custom.rewbuffer, custom.lenbuffer)
    assert episode_buffers(stock) == (stock.step_buffers[MEAN_REWARD_KEY], stock.length_buffer)
    assert [list(buffer) for buffer in episode_buffers(before_any_episode)] == [[], []]
    with pytest.raises(AttributeError, match=r"SimpleNamespace holds no episode buffers.*'step_buffers'.*'rewbuffer'"):
        episode_buffers(types.SimpleNamespace())


def test_a_logger_whose_algorithm_reports_no_mean_reward_warns_once_and_reads_no_rewards(eden_caplog):
    """Episodes finished, but the algorithm's ``process_env_step()`` returned no ``Training/mean_reward`` to sum."""
    warn_once.cache_clear()
    logger = types.SimpleNamespace(step_buffers={"Custom/bonus": deque([0.5])}, length_buffer=deque([6.0]))

    for _ in range(2):
        rewards, lengths = episode_buffers(logger)
        assert (list(rewards), list(lengths)) == ([], [6.0])

    warnings = [r.getMessage() for r in eden_caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "sums no 'Training/mean_reward' per episode (it sums 'Custom/bonus')" in warnings[0]
    assert "mean_reward stays null" in warnings[0]


def test_nonfinite_flags_add_up_over_a_rollout_and_raise_once_naming_every_output():
    obs = TensorDict({"policy": torch.zeros(2, 3)}, batch_size=[2])
    dones = torch.zeros(2)
    flags: dict[str, torch.Tensor] = {}
    record_env_step_nonfinite(flags, obs, torch.zeros(2), dones, {})
    raise_if_nonfinite(flags)  # a finite step raises nothing
    raise_if_nonfinite({})  # nor does an empty rollout

    record_env_step_nonfinite(flags, obs, torch.tensor([0.0, float("nan")]), dones, {})
    record_env_step_nonfinite(flags, obs, torch.zeros(2), dones, {})  # a finite step after it keeps the flag
    record_env_step_nonfinite(flags, obs.apply(lambda x: x / 0.0), torch.zeros(2), dones, {})
    with pytest.raises(
        ValueError,
        match=r"^The observation group 'policy', rewards returned by the environment "
        r"contained NaN or Inf values\..*eden smoke --task <task>",
    ):
        raise_if_nonfinite(flags)


def test_a_nonfinite_final_observation_is_flagged_only_for_an_env_that_is_done():
    obs = TensorDict({"policy": torch.zeros(2, 3)}, batch_size=[2])
    final = TensorDict({"policy": torch.tensor([[0.0, 0.0, 0.0], [float("inf"), 0.0, 0.0]])}, batch_size=[2])

    flags: dict[str, torch.Tensor] = {}
    record_env_step_nonfinite(flags, obs, torch.zeros(2), torch.tensor([1, 0]), {FINAL_OBS_KEY: final})
    raise_if_nonfinite(flags)  # env 1 is not done: its final observation is the cache's stale row

    record_env_step_nonfinite(flags, obs, torch.zeros(2), torch.tensor([0, 1]), {FINAL_OBS_KEY: final})
    with pytest.raises(ValueError, match=r"^The final observation group 'policy' returned by the environment"):
        raise_if_nonfinite(flags)


def test_a_group_whose_terms_are_not_concatenated_is_checked_term_by_term():
    """Such a group is a nested TensorDict; ``~torch.isfinite(td).all()`` on it is an ``int``, never a flag."""
    obs = TensorDict({"policy": torch.zeros(2, 3), "critic": {"dofs_pos": torch.zeros(2, 1)}}, batch_size=[2])
    dones = torch.tensor([1, 0])
    final = obs.clone()
    flags: dict[str, torch.Tensor] = {}
    record_env_step_nonfinite(flags, obs, torch.zeros(2), dones, {FINAL_OBS_KEY: final})
    assert all(isinstance(flag, torch.Tensor) for flag in flags.values())
    assert {"observation group 'critic/dofs_pos'", "final observation group 'critic/dofs_pos'"} <= set(flags)
    raise_if_nonfinite(flags)  # finite: nothing to raise

    obs["critic", "dofs_pos"][1] = float("nan")
    final["critic", "dofs_pos"][0] = float("inf")  # env 0 is done, so its final observation counts
    record_env_step_nonfinite(flags, obs, torch.zeros(2), dones, {FINAL_OBS_KEY: final})
    with pytest.raises(
        ValueError,
        match=r"^The observation group 'critic/dofs_pos', final observation group 'critic/dofs_pos' returned",
    ):
        raise_if_nonfinite(flags)


def test_the_stock_nan_check_probe_finds_rsl_rl_6_unable_to_read_a_nested_group():
    """rsl-rl-lib 6.1's ``find_nonfinite`` cannot read nested TensorDicts. A future release that fixes
    ``find_nonfinite`` turns this red, which is the signal to drop ``StockNanCheckGuardMixin``.
    """
    assert stock_nan_check_reads_nested_groups() is False


def test_current_and_next_start_iteration_handle_none_int_and_starts_at_current():
    from rsl_rl.runners import OnPolicyRunner

    class _StubRunner:
        def __init__(self, it):
            self.current_learning_iteration = it

    class _OnPolicyStub(OnPolicyRunner):
        def __init__(self, it):
            self.current_learning_iteration = it

    class _OffPolicyStub(OnPolicyRunner):
        _starts_at_current_iteration = True

        def __init__(self, it):
            self.current_learning_iteration = it

    assert current_iteration(_StubRunner(None)) == 0
    assert current_iteration(_StubRunner(5)) == 5
    assert current_iteration(object()) == 0
    assert next_start_iteration(_StubRunner(None)) == 0
    assert next_start_iteration(_StubRunner(5)) == 5
    assert next_start_iteration(_OnPolicyStub(None)) == 0
    assert next_start_iteration(_OnPolicyStub(5)) == 6
    assert next_start_iteration(_OffPolicyStub(0)) == 0
    assert next_start_iteration(_OffPolicyStub(5)) == 5
