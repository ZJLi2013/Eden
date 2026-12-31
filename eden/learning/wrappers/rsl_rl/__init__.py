"""Models, algorithms and runners for rsl-rl-lib >= 6.1, selected through their options' ``class_name``.

- :mod:`.ppo` — CUDA-graphed, sync-free PPO (selected automatically via ``RslRlPpoAlgorithmOptions.use_cuda_graph``).
- :mod:`.simba` — a SimBaV2 actor / critic behind one encoder per observation group.
- :mod:`.muon_ppo` — PPO whose optimizer is Muon for the 2-D weights and AdamW for the rest.
- :mod:`.him` — HIMLoco (OpenHomie's ``HIMPPO``): a self-supervised history estimator feeding the
  actor, plus rollout-time symmetry and mirror losses.
- :mod:`.amp_ppo` — PPO plus an adversarial-motion-prior style reward (HUSKY).
- :mod:`.rma` — the RMA teacher (actor with estimator + scan / privileged / history encoders, PPO with
  privileged-latent regularization and DAgger) and its depth-student distillation runner (extreme parkour).

Each subpackage ships an options class subclassing the rsl_rl option it replaces (``RslRlModelOptions`` /
``RslRlPpoAlgorithmOptions`` / ``RslRlBaseRunnerOptions``) whose ``class_name`` defaults to its implementation, so a
task selects it with ``actor=<Options>(...)``, ``algorithm=<Options>(...)`` or ``runner_options=<Options>(...)``.
"""

from eden.options.learning.rsl_rl.translate import MIN_RSL_RL_VERSION

__all__ = ["MIN_RSL_RL_VERSION"]
