"""Shared helpers for Eden's rsl_rl runners, mixins and custom algorithms on ``rsl-rl-lib >= 6.1``.

Covers the pieces shared across rsl_rl's stock runners and Eden's custom learners:

* Logging conventions (:data:`MEAN_REWARD_KEY`, :data:`FINAL_OBS_KEY`, :func:`ppo_stats`, :func:`episode_buffers` —
  which reads both rsl_rl's ``step_buffers``/``length_buffer`` and custom Eden loggers such as SuperMimic's
  ``RunLogger`` that keep ``rewbuffer``/``lenbuffer``).
* Nested-group NaN checks (:func:`stock_nan_check_reads_nested_groups`, :func:`record_env_step_nonfinite`,
  :func:`raise_if_nonfinite`) for observation groups with ``concatenate_terms=False``.
* Iteration-index helpers (:func:`current_iteration`, :func:`next_start_iteration`) bridging rsl-rl-lib 6.1's
  ``OnPolicyRunner`` (``current_learning_iteration`` starts at ``None`` and resumes at ``current + 1``) and custom
  runners such as FlashSAC / SuperMimic that start at ``0``.
"""

from __future__ import annotations

import functools
from collections.abc import Iterator, Sequence
from typing import Any

import torch

from eden.utils.warning import warn_once

#: The ``step_dict`` key rsl-rl-lib >= 6.1's ``Logger`` reports as the mean episode reward.
MEAN_REWARD_KEY = "Training/mean_reward"

#: The ``extras`` key rsl-rl-lib >= 6.1 reads a done env's last observation from (its NaN check, SAC's bootstrap).
#: Eden's env publishes it as ``extras["final_observations"]``;
#: :class:`~eden.envs.wrappers.rsl_rl_env.RslRlVecEnvWrapper` adds this key for rsl_rl.
FINAL_OBS_KEY = "final_obs"


def ppo_stats(learning_rate: float, policy_std: torch.Tensor | None) -> dict[str, float]:
    """The ``stats_dict`` rsl-rl-lib's PPO reports: the learning rate and, for a stochastic policy, its mean std.

    Parameters
    ----------
    learning_rate : float
        The current learning rate.
    policy_std : torch.Tensor or None
        The policy's action std, of any shape; ``None`` for a deterministic policy.

    Returns
    -------
    dict[str, float]
        ``Optimizer/learning_rate``, plus ``Model/mean_policy_std`` when ``policy_std`` is given.
    """
    stats = {"Optimizer/learning_rate": float(learning_rate)}
    if policy_std is not None:
        stats["Model/mean_policy_std"] = policy_std.mean().item()
    return stats


def _terms(groups: Any, prefix: str = "") -> Iterator[tuple[str, torch.Tensor]]:
    """``(path, tensor)`` for each tensor in an observation TensorDict, through groups whose terms are not concatenated.

    ``torch.isfinite(td).all()`` on a nested TensorDict returns a Python ``bool``, which ``~`` turns into an ``int``
    (``~True == -2``), so a nested group is read term by term.
    """
    for key, value in groups.items():
        path = f"{prefix}{key}"
        if isinstance(value, torch.Tensor):
            yield path, value
        else:
            yield from _terms(value, f"{path}/")


@functools.cache
def stock_nan_check_reads_nested_groups() -> bool:
    """Whether the installed rsl_rl runner's NaN check reads an observation group whose terms are not concatenated.

    Such a group (``ObservationGroupOptions.concatenate_terms=False``) reaches rsl_rl as a nested TensorDict.
    rsl-rl-lib 6.x's ``find_nonfinite`` reduces it to a Python ``bool`` and inverts that into an ``int``, so its
    ``raise_if_nonfinite`` fails with ``AttributeError: 'int' object has no attribute 'to'`` at the end of the first
    rollout. Probed by running the release's own ``find_nonfinite`` on a one-env nested TensorDict, so a future
    release that fixes it reads as fixed.
    """
    import rsl_rl.utils as rsl_rl_utils
    from tensordict import TensorDict

    nested = TensorDict({"group": {"term": torch.zeros(1, 1)}}, batch_size=[1])
    flags = rsl_rl_utils.find_nonfinite(nested, torch.zeros(1), torch.zeros(1), None)
    return all(isinstance(flag, torch.Tensor) for flag in flags.values())


def record_env_step_nonfinite(
    flags: dict[str, torch.Tensor], obs: Any, rewards: torch.Tensor, dones: torch.Tensor, extras: dict
) -> None:
    """OR one env step's NaN / Inf flags into ``flags``, without a host sync; :func:`raise_if_nonfinite` reads them.

    Mirrors rsl-rl-lib's ``rsl_rl.utils.find_nonfinite`` for a runner that drives its own loop, while also handling
    groups whose terms are not concatenated (``concatenate_terms=False``), which get one flag per term
    (``'critic/dofs_pos'``). Record every step of a rollout into one dict and raise once after it, which costs one
    host sync per rollout instead of one per step.

    Parameters
    ----------
    flags : dict[str, torch.Tensor]
        The rollout's flags so far, keyed by output name; updated in place.
    obs : TensorDict
        The step's observations.
    rewards, dones : torch.Tensor
        The step's rewards and dones.
    extras : dict
        The step's extras. :class:`~eden.envs.wrappers.rsl_rl_env.RslRlVecEnvWrapper` publishes the done envs' last
        observations under ``"final_obs"`` when the env records them (``EnvOptions.record_final_observations``).
    """
    step = {f"observation group '{path}'": ~torch.isfinite(term).all() for path, term in _terms(obs)}
    step["rewards"] = ~torch.isfinite(rewards).all()
    step["dones"] = ~torch.isfinite(dones).all()
    final_obs = extras.get(FINAL_OBS_KEY)
    if final_obs is not None:
        done = dones.reshape(-1).bool()
        for path, term in _terms(final_obs):
            mask = done.to(term.device).reshape(-1, *([1] * (term.ndim - 1)))
            step[f"final observation group '{path}'"] = ~(torch.isfinite(term) | ~mask).all()
    for source, flag in step.items():
        flags[source] = flags[source] | flag if source in flags else flag


def raise_if_nonfinite(flags: dict[str, torch.Tensor]) -> None:
    """Raise a ``ValueError`` naming every output :func:`record_env_step_nonfinite` flagged.

    Parameters
    ----------
    flags : dict[str, torch.Tensor]
        The rollout's flags, keyed by output name.

    Raises
    ------
    ValueError
        If any flag is set.
    """
    if not flags:
        return
    device = next(iter(flags.values())).device
    values = torch.stack([flag.to(device) for flag in flags.values()]).tolist()
    sources = [source for source, value in zip(flags, values) if value]
    if sources:
        raise ValueError(
            f"The {', '.join(sources)} returned by the environment contained NaN or Inf values. This usually indicates "
            "a bug in the environment's step() or reset() function, such as a reward or observation term. Fix: find "
            "the term with `eden smoke --task <task>`; setting runner_options.check_for_nan=False only hides it."
        )


def episode_buffers(logger: Any) -> tuple[Sequence[float], Sequence[float]]:
    """The last completed episodes' rewards and lengths a runner's logger holds (up to 100 each, oldest first).

    Read by structure: ``step_buffers["Training/mean_reward"]`` / ``length_buffer`` on rsl_rl's ``Logger``, or
    ``rewbuffer`` / ``lenbuffer`` on an Eden runner's own logger (such as
    ``eden.learning.wrappers.rsl_rl.supermimic.logger.RunLogger``). Read them after ``Logger.log`` has run for the
    iteration: rsl_rl moves the finished episodes into its buffers there.

    Parameters
    ----------
    logger : Any
        The runner's logger.

    Returns
    -------
    tuple[Sequence[float], Sequence[float]]
        The episode rewards and the episode lengths; empty before the first episode ends.

    Raises
    ------
    AttributeError
        If ``logger`` holds neither layout.
    """
    if hasattr(logger, "rewbuffer") and hasattr(logger, "lenbuffer"):
        return logger.rewbuffer, logger.lenbuffer
    if hasattr(logger, "step_buffers") and hasattr(logger, "length_buffer"):
        rewards = logger.step_buffers.get(MEAN_REWARD_KEY)
        if rewards is None and (logger.step_buffers or logger.length_buffer):
            summed = ", ".join(map(repr, logger.step_buffers)) or "nothing"
            warn_once(
                f"The rsl_rl Logger has recorded env steps but sums no {MEAN_REWARD_KEY!r} per episode (it sums "
                f"{summed}), so the mean episode reward reads as none: progress.json's mean_reward stays null. "
                "rsl-rl-lib's Logger sums only what the algorithm's process_env_step() returns. Fix: return "
                f"{{{MEAN_REWARD_KEY!r}: rewards}} from process_env_step(), as rsl_rl's PPO does."
            )
        return (rewards if rewards is not None else ()), logger.length_buffer
    raise AttributeError(
        f"{type(logger).__module__}.{type(logger).__qualname__} holds no episode buffers: neither 'step_buffers' / "
        "'length_buffer' (rsl_rl Logger) nor 'rewbuffer' / 'lenbuffer' (custom Eden logger). Fix: a runner with its "
        "own logger gives it 'rewbuffer' and 'lenbuffer' deques of finished-episode rewards and lengths, as "
        "eden.learning.wrappers.rsl_rl.supermimic.logger.RunLogger does."
    )


def current_iteration(runner: Any) -> int:
    """The runner's ``current_learning_iteration`` as an ``int``, mapping ``None`` to ``0``.

    rsl-rl-lib >= 6.1 initializes ``current_learning_iteration`` to ``None`` before the first iteration runs. Call
    sites that record or compare the iteration count read it through this helper instead of
    ``int(getattr(runner, "current_learning_iteration", 0))``, which raises ``TypeError`` when the attribute exists
    with value ``None``.

    Parameters
    ----------
    runner : Any
        An rsl_rl runner (or subclass/mixin).

    Returns
    -------
    int
        ``0`` when ``current_learning_iteration`` is missing or ``None``, otherwise ``int(value)``.
    """
    value = getattr(runner, "current_learning_iteration", None)
    return 0 if value is None else int(value)


def next_start_iteration(runner: Any) -> int:
    """The first iteration index the next ``runner.learn(...)`` call will execute.

    rsl-rl-lib >= 6.1's ``OnPolicyRunner`` (and subclasses using its convention) initializes
    ``current_learning_iteration`` to ``None`` (the last *completed* iteration) and starts ``learn()`` at
    ``0 if current is None else current + 1``. Custom runners that do not inherit ``OnPolicyRunner``, or subclasses
    that override ``learn()`` to start at ``current_learning_iteration`` directly (marked with
    ``_starts_at_current_iteration = True``, such as FlashSAC's ``OffPolicyRunner``), start at ``int(current)``.

    Parameters
    ----------
    runner : Any
        An rsl_rl runner (or subclass/mixin).

    Returns
    -------
    int
        The starting iteration index for ``runner.learn(...)``.
    """
    value = getattr(runner, "current_learning_iteration", None)
    if value is None:
        return 0
    from rsl_rl.runners import OnPolicyRunner

    if isinstance(runner, OnPolicyRunner) and not getattr(runner, "_starts_at_current_iteration", False):
        return int(value) + 1
    return int(value)
