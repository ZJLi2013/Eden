"""PPO with a Muon + AdamW optimizer pair on rsl-rl-lib >= 6.1.

Select it with :class:`RslRlMuonPpoAlgorithmOptions` as the runner's ``algorithm``. Only the option class is
re-exported here: rsl_rl imports :class:`~.ppo.MuonPPO` lazily when it resolves its ``class_name``, so importing this
package does not require ``torch.optim.Muon``.
"""

from eden.learning.wrappers.rsl_rl.muon_ppo.options import RslRlMuonPpoAlgorithmOptions

__all__ = ["RslRlMuonPpoAlgorithmOptions"]
