"""Tests for Eden's CUDA-graphed PPO options routing, translation, training step, and checkpoint resume."""

from __future__ import annotations

import pytest
import torch
from tensordict import TensorDict

from eden.learning.wrappers.rsl_rl.ppo import PPO_CLASS_NAME
from eden.options.learning.rsl_rl.rl import (
    RslRlActorOptions,
    RslRlCriticOptions,
    RslRlOnPolicyRunnerOptions,
    RslRlPpoAlgorithmOptions,
)
from eden.options.learning.rsl_rl.translate import translate_runner_dict


def test_ppo_use_cuda_graph_translation():
    # Default (use_cuda_graph=False): routes to stock rsl_rl PPO and strips use_cuda_graph.
    default_opt = RslRlOnPolicyRunnerOptions(
        actor=RslRlActorOptions(),
        critic=RslRlCriticOptions(),
        algorithm=RslRlPpoAlgorithmOptions(learning_rate=3e-4),
    )
    default_raw = default_opt.dict()
    assert default_raw["algorithm"]["class_name"] == "PPO"
    assert default_raw["algorithm"]["use_cuda_graph"] is False
    default_translated = translate_runner_dict(default_raw, algorithm=default_opt.algorithm)
    assert default_translated["algorithm"]["class_name"] == "PPO"
    assert "use_cuda_graph" not in default_translated["algorithm"]

    # Opt-in (use_cuda_graph=True): routes to eden.learning.wrappers.rsl_rl.ppo.ppo:PPO.
    opt = RslRlOnPolicyRunnerOptions(
        actor=RslRlActorOptions(),
        critic=RslRlCriticOptions(),
        algorithm=RslRlPpoAlgorithmOptions(
            learning_rate=3e-4,
            use_mixed_precision=True,
            use_cuda_graph=True,
        ),
        torch_compile_mode="default",
    )
    raw = opt.dict()
    assert raw["algorithm"]["class_name"] == "PPO"
    assert raw["algorithm"]["use_mixed_precision"] is True
    assert raw["algorithm"]["use_cuda_graph"] is True
    assert raw["torch_compile_mode"] == "default"

    d6 = translate_runner_dict(raw, algorithm=opt.algorithm)
    assert d6["torch_compile_mode"] == "default"
    assert d6["algorithm"]["class_name"] == PPO_CLASS_NAME
    assert d6["algorithm"]["use_mixed_precision"] is True
    assert d6["algorithm"]["use_cuda_graph"] is True


def test_ppo_use_cuda_graph_rejects_custom_algorithm_class():
    opt = RslRlOnPolicyRunnerOptions(
        actor=RslRlActorOptions(),
        critic=RslRlCriticOptions(),
        algorithm=RslRlPpoAlgorithmOptions(
            class_name="eden.learning.wrappers.rsl_rl.muon_ppo.ppo:MuonPPO",
            use_cuda_graph=True,
        ),
    )
    with pytest.raises(ValueError, match=r"algorithm\.use_cuda_graph=True is only supported for PPO"):
        translate_runner_dict(opt.dict(), algorithm=opt.algorithm)


def _make_ppo(device: str) -> tuple[object, TensorDict]:
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage

    from eden.learning.wrappers.rsl_rl.ppo.ppo import PPO

    num_envs, obs_dim, act_dim, horizon = 8, 6, 3, 4
    obs = TensorDict({"policy": torch.randn(num_envs, obs_dim, device=device)}, batch_size=[num_envs], device=device)
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = MLPModel(
        obs,
        obs_groups,
        "actor",
        act_dim,
        hidden_dims=[16],
        activation="elu",
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "log"},
    ).to(device)
    critic = MLPModel(obs, obs_groups, "critic", 1, hidden_dims=[16], activation="elu").to(device)
    storage = RolloutStorage("rl", num_envs, horizon, obs, [act_dim], device)
    alg = PPO(
        actor=actor,
        critic=critic,
        storage=storage,
        num_learning_epochs=2,
        num_mini_batches=2,
        learning_rate=1e-3,
        schedule="adaptive",
        desired_kl=0.01,
        use_mixed_precision=(device == "cuda"),
        use_cuda_graph=True,
        device=device,
    )
    return alg, obs


def test_ppo_logs_fallback_reason_on_cpu(monkeypatch):
    import eden as en

    infos: list[str] = []
    monkeypatch.setattr(en.logger, "info", infos.append)
    alg, _ = _make_ppo("cpu")
    assert alg._fast_cuda is False
    assert any("falling back to eager stock rsl_rl PPO" in msg and "device='cpu'" in msg for msg in infos)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_ppo_rollout_update_and_checkpoint_resume(device: str):
    alg, obs = _make_ppo(device)
    num_envs = obs.batch_size[0]

    for _ in range(3):
        with torch.inference_mode():
            for _ in range(4):
                actions = alg.act(obs)
                assert actions.shape == (num_envs, 3)
                rewards = torch.randn(num_envs, device=device)
                dones = torch.zeros(num_envs, dtype=torch.long, device=device)
                alg.process_env_step(obs, rewards, dones, {})
            alg.compute_returns(obs)
        losses, stats = alg.update()
        assert {"value", "surrogate", "entropy"} <= set(losses)
        assert "Optimizer/learning_rate" in stats

    # Save and reload into a fresh PPO; verify optimizer LR binding survives resume.
    ckpt = alg.save()
    alg2, obs2 = _make_ppo(device)
    alg2.load(ckpt)
    if device == "cuda":
        assert alg2.optimizer.param_groups[0]["lr"] is alg2._lr_tensor
        assert alg2.optimizer.param_groups[0]["capturable"] is True
    with torch.inference_mode():
        for _ in range(4):
            alg2.act(obs2)
            alg2.process_env_step(
                obs2,
                torch.zeros(num_envs, device=device),
                torch.zeros(num_envs, dtype=torch.long, device=device),
                {},
            )
        alg2.compute_returns(obs2)
    losses2, _ = alg2.update()
    assert all(torch.isfinite(torch.tensor(v)) for v in losses2.values())
    alg.release_cuda_graphs()
    alg2.release_cuda_graphs()
