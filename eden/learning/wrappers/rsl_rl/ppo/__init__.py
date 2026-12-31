"""CUDA-graphed, sync-free PPO algorithm for rsl-rl-lib >= 6.

Selected automatically by :func:`~eden.options.learning.rsl_rl.translate.translate_runner_dict`
when :class:`~eden.options.learning.rsl_rl.rl.RslRlPpoAlgorithmOptions` sets
``use_cuda_graph=True``.
"""

#: ``class_name`` string rsl_rl resolves to :class:`~eden.learning.wrappers.rsl_rl.ppo.ppo.PPO`.
PPO_CLASS_NAME = "eden.learning.wrappers.rsl_rl.ppo.ppo:PPO"

__all__ = ["PPO_CLASS_NAME"]
