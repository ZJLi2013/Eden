"""CUDA-graphed, sync-free PPO algorithm subclassing ``rsl_rl.algorithms.PPO``."""

from __future__ import annotations

from itertools import chain

import torch
from rsl_rl.algorithms.ppo import PPO as BasePPO
from tensordict import TensorDict
from torch import nn

import eden as en


class PPO(BasePPO):
    """CUDA-graphed, sync-free PPO for non-recurrent MLP actor-critic policies on CUDA.

    Eliminates the two main sources of PPO host overhead in stock ``rsl_rl``:
    1. **~80 GPU->CPU syncs per iteration** inside ``update()`` (adaptive-KL host branches and
       3× ``.item()`` loss reads per minibatch) by keeping adaptive LR and loss accumulators on
       device and reading them once at the end of ``update()``.
    2. **Per-minibatch and per-rollout-step kernel-launch overhead** by capturing both ``act()``
       and the minibatch forward/loss/backward/clip/Adam step into CUDA graphs (using fused,
       capturable Adam).

    Checkpoints use the exact stock ``rsl_rl`` PPO layout and replay under stock
    ``rsl_rl.algorithms.PPO`` without conversion. Falls back transparently to stock
    :class:`~rsl_rl.algorithms.ppo.PPO` when ``use_cuda_graph=False``, on CPU/Metal, or when
    recurrent models, multi-GPU DDP, RND, or symmetry augmentation are enabled.
    """

    def __init__(self, *args, use_cuda_graph: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._device_obj = torch.device(self.device)
        fallback_reasons: list[str] = []
        if use_cuda_graph:
            if self._device_obj.type != "cuda":
                fallback_reasons.append(f"device={self._device_obj.type!r} (CUDA required)")
            if self.is_multi_gpu:
                fallback_reasons.append("multi-GPU DDP is enabled")
            if self.rnd is not None:
                fallback_reasons.append("RND is enabled")
            if self.symmetry is not None:
                fallback_reasons.append("symmetry augmentation is enabled")
            if self.actor.is_recurrent:
                fallback_reasons.append("actor is recurrent")
            if self.critic.is_recurrent:
                fallback_reasons.append("critic is recurrent")
            if fallback_reasons:
                en.logger.info(
                    f"PPO(use_cuda_graph=True) falling back to eager stock rsl_rl PPO: {', '.join(fallback_reasons)}."
                )
        self._fast_cuda = use_cuda_graph and not fallback_reasons

        # Graph state (allocated lazily on first call).
        self._act_graph: torch.cuda.CUDAGraph | None = None
        self._act_static_obs: TensorDict | None = None
        self._act_static_out: tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]] | None = None
        self._act_training: bool | None = None
        self._act_warmup = 2

        self._upd_graph: torch.cuda.CUDAGraph | None = None
        self._upd_static: dict[str, torch.Tensor | TensorDict] | None = None
        self._upd_warmup = 2
        self._upd_stream: torch.cuda.Stream | None = None

        if self._fast_cuda:
            # 0-dim CUDA learning rate tensor so adaptive KL updates stay 100% on-device inside
            # the CUDA graph with fused + capturable Adam.
            self._lr_tensor = torch.tensor(float(self.learning_rate), dtype=torch.float32, device=self._device_obj)
            self._last_synced_lr = float(self.learning_rate)
            params = list(dict.fromkeys(chain(self.actor.parameters(), self.critic.parameters())))
            self.optimizer = torch.optim.Adam(params, lr=self._lr_tensor, fused=True, capturable=True)
            self._val_loss_acc = torch.zeros((), dtype=torch.float32, device=self._device_obj)
            self._surr_loss_acc = torch.zeros((), dtype=torch.float32, device=self._device_obj)
            self._ent_loss_acc = torch.zeros((), dtype=torch.float32, device=self._device_obj)
            self._upd_stream = torch.cuda.Stream(device=self._device_obj)

    def release_cuda_graphs(self) -> None:
        self._act_graph = None
        self._act_static_obs = None
        self._act_static_out = None
        self._act_training = None
        self._act_warmup = 2
        self._upd_graph = None
        self._upd_static = None
        self._upd_warmup = 2

    def load(self, loaded_dict: dict, load_cfg: dict | None = None, strict: bool = True) -> bool:
        self.release_cuda_graphs()
        resumed = super().load(loaded_dict, load_cfg, strict)
        if self._fast_cuda:
            # ``optimizer.load_state_dict`` overwrites ``param_group["lr"]`` with a Python float
            # (or detached tensor) and may leave Adam ``step`` tensors on CPU, which breaks
            # ``capturable=True`` and decouples adaptive KL from ``self._lr_tensor``.
            for param_group in self.optimizer.param_groups:
                lr = param_group.get("lr", self.learning_rate)
                lr_val = float(lr.item() if isinstance(lr, torch.Tensor) else lr)
                self._lr_tensor.fill_(lr_val)
                param_group["lr"] = self._lr_tensor
                param_group["capturable"] = True
                param_group["fused"] = True
            for state in self.optimizer.state.values():
                if isinstance(state.get("step"), torch.Tensor):
                    state["step"] = state["step"].to(self._device_obj)
            self.learning_rate = float(self._lr_tensor.item())
            self._last_synced_lr = self.learning_rate
        return resumed

    def _act_body(self, obs: TensorDict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        actions = self.actor(obs, stochastic_output=True).detach()
        values = self.critic(obs).detach()
        log_prob = self.actor.get_output_log_prob(actions).detach()  # type: ignore[union-attr]
        dist_params = tuple(p.detach() for p in self.actor.output_distribution_params)
        return actions, values, log_prob, dist_params

    def act(self, obs: TensorDict) -> torch.Tensor:
        if not self._fast_cuda:
            return super().act(obs)

        self.transition.hidden_states = (None, None)
        training = self.actor.training
        if self._act_graph is not None and (
            self._act_training != training or obs.batch_size != self._act_static_obs.batch_size  # type: ignore[union-attr]
        ):
            if self._act_training != training:
                self._act_graph = None
                self._act_static_obs = None
                self._act_static_out = None
                self._act_warmup = 2
            else:
                actions, values, log_prob, dist_params = self._act_body(obs)
                self.transition.actions = actions
                self.transition.values = values
                self.transition.actions_log_prob = log_prob
                self.transition.distribution_params = dist_params
                self.transition.observations = obs
                return actions

        if self._act_graph is None:
            if self._act_warmup > 0:
                self._act_warmup -= 1
                actions, values, log_prob, dist_params = self._act_body(obs)
            else:
                # Allocate outside inference_mode so static_obs stays writable both inside and
                # outside torch.inference_mode().
                with torch.inference_mode(False):
                    self._act_static_obs = obs.clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self._act_static_out = self._act_body(self._act_static_obs)
                graph.replay()
                self._act_graph = graph
                self._act_training = training
                assert self._act_static_out is not None
                actions, values, log_prob, dist_params = self._act_static_out
        else:
            assert self._act_static_obs is not None and self._act_static_out is not None
            self._act_static_obs.copy_(obs)
            self._act_graph.replay()
            actions, values, log_prob, dist_params = self._act_static_out

        self.transition.actions = actions
        self.transition.values = values
        self.transition.actions_log_prob = log_prob
        self.transition.distribution_params = dist_params
        self.transition.observations = obs
        return actions

    def _minibatch_step(
        self,
        obs: TensorDict,
        actions: torch.Tensor,
        old_values: torch.Tensor,
        returns: torch.Tensor,
        advantages: torch.Tensor,
        old_actions_log_prob: torch.Tensor,
        old_dist_params: tuple[torch.Tensor, ...],
    ) -> None:
        if self.normalize_advantage_per_mini_batch and advantages.numel() > 1:
            with torch.no_grad():
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        with torch.amp.autocast(  # type: ignore[attr-defined]
            device_type="cuda", enabled=self.use_mixed_precision, dtype=torch.bfloat16
        ):
            self.actor(obs, stochastic_output=True)
            actions_log_prob = self.actor.get_output_log_prob(actions)  # type: ignore[union-attr]
            values = self.critic(obs)
            distribution_params = self.actor.output_distribution_params
            entropy = self.actor.output_entropy

            # Device-side adaptive KL learning rate update (zero GPU->CPU syncs).
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.no_grad():
                    kl = self.actor.get_kl_divergence(old_dist_params, distribution_params)  # type: ignore[union-attr]
                    kl_mean = torch.mean(kl)
                    lr = self._lr_tensor
                    lr_down = torch.clamp(lr / 1.5, min=1e-5)
                    lr_up = torch.clamp(lr * 1.5, max=1e-2)
                    lr_next = torch.where(
                        kl_mean > self.desired_kl * 2.0,
                        lr_down,
                        torch.where((kl_mean < self.desired_kl / 2.0) & (kl_mean > 0.0), lr_up, lr),
                    )
                    self._lr_tensor.copy_(lr_next)

            ratio = torch.exp(actions_log_prob - old_actions_log_prob.squeeze(-1))
            adv = advantages.squeeze(-1)
            surrogate = -adv * ratio
            surrogate_clipped = -adv * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = old_values + (values - old_values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - returns).pow(2)
                value_losses_clipped = (value_clipped - returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns - values).pow(2).mean()

            entropy_loss = -entropy.mean()
            loss = surrogate_loss + self.value_loss_coef * value_loss + self.entropy_coef * entropy_loss

        self.optimizer.zero_grad(set_to_none=False)
        loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.optimizer.step()

        with torch.no_grad():
            self._val_loss_acc.add_(value_loss.detach().float())
            self._surr_loss_acc.add_(surrogate_loss.detach().float())
            self._ent_loss_acc.add_(entropy_loss.detach().float())

    def update(self) -> tuple[dict[str, float], dict[str, float]]:
        if not self._fast_cuda:
            return super().update()

        if float(self.learning_rate) != self._last_synced_lr:
            self._lr_tensor.fill_(float(self.learning_rate))
            self._last_synced_lr = float(self.learning_rate)

        self._val_loss_acc.zero_()
        self._surr_loss_acc.zero_()
        self._ent_loss_acc.zero_()

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for batch in generator:
            if self._upd_graph is None:
                if self._upd_warmup > 0:
                    self._upd_warmup -= 1
                    assert self._upd_stream is not None
                    self._upd_stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(self._upd_stream):
                        self._minibatch_step(
                            batch.observations,
                            batch.actions,
                            batch.values,
                            batch.returns,
                            batch.advantages,
                            batch.old_actions_log_prob,
                            batch.old_distribution_params,
                        )
                    torch.cuda.current_stream().wait_stream(self._upd_stream)
                else:
                    static_obs = batch.observations.clone()
                    static_act = batch.actions.clone()
                    static_val = batch.values.clone()
                    static_ret = batch.returns.clone()
                    static_adv = batch.advantages.clone()
                    static_lp = batch.old_actions_log_prob.clone()
                    static_dp = tuple(p.clone() for p in batch.old_distribution_params)
                    self._upd_static = {
                        "obs": static_obs,
                        "actions": static_act,
                        "values": static_val,
                        "returns": static_ret,
                        "advantages": static_adv,
                        "old_lp": static_lp,
                        "old_dp": static_dp,  # type: ignore[dict-item]
                    }
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=self._upd_stream):
                        self._minibatch_step(
                            static_obs, static_act, static_val, static_ret, static_adv, static_lp, static_dp
                        )
                    graph.replay()
                    self._upd_graph = graph
            else:
                assert self._upd_static is not None
                if batch.observations.batch_size != self._upd_static["obs"].batch_size:  # type: ignore[union-attr]
                    # Trailing minibatch with a different shape: run eagerly rather than mis-copying.
                    self._minibatch_step(
                        batch.observations,
                        batch.actions,
                        batch.values,
                        batch.returns,
                        batch.advantages,
                        batch.old_actions_log_prob,
                        batch.old_distribution_params,
                    )
                    continue
                self._upd_static["obs"].copy_(batch.observations)  # type: ignore[union-attr]
                self._upd_static["actions"].copy_(batch.actions)  # type: ignore[union-attr]
                self._upd_static["values"].copy_(batch.values)  # type: ignore[union-attr]
                self._upd_static["returns"].copy_(batch.returns)  # type: ignore[union-attr]
                self._upd_static["advantages"].copy_(batch.advantages)  # type: ignore[union-attr]
                self._upd_static["old_lp"].copy_(batch.old_actions_log_prob)  # type: ignore[union-attr]
                for dst, src in zip(self._upd_static["old_dp"], batch.old_distribution_params):  # type: ignore[arg-type]
                    dst.copy_(src)
                self._upd_graph.replay()

        # Update observation normalizers once per iteration (same as stock PPO).
        obs = self.storage.observations.flatten(0, 1)
        self.actor.update_normalization(obs)  # type: ignore[operator]
        self.critic.update_normalization(obs)  # type: ignore[operator]

        # Single batched GPU->CPU read at the end of update() instead of 4 per minibatch.
        num_updates = self.num_learning_epochs * self.num_mini_batches
        scalars = torch.stack(
            [
                self._val_loss_acc / num_updates,
                self._surr_loss_acc / num_updates,
                self._ent_loss_acc / num_updates,
                self._lr_tensor,
                self.actor.output_std.mean().detach().float(),
            ]
        ).tolist()
        mean_value_loss, mean_surrogate_loss, mean_entropy_loss, lr_val, mean_std = scalars
        self.learning_rate = float(lr_val)
        self._last_synced_lr = self.learning_rate

        self.storage.clear()
        return (
            {
                "value": mean_value_loss,
                "surrogate": mean_surrogate_loss,
                "entropy": mean_entropy_loss,
            },
            {
                "Optimizer/learning_rate": self.learning_rate,
                "Model/mean_policy_std": mean_std,
            },
        )
