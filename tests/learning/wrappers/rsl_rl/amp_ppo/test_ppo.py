"""AmpPPO on rsl-rl-lib >= 5, built by rsl_rl from the husky task's own runner options over synthetic observations."""

from __future__ import annotations

import types

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from eden.envs.wrappers.rsl_rl_compat import MEAN_REWARD_KEY
from eden.extensions.policies.husky.constants import NUM_JOINTS
from eden.options.learning.rsl_rl.translate import translate_runner_dict
from eden.tasks import TASK_REGISTRY
from tests.support.ddp import ddp_spawn

NUM_ENVS = 6
NUM_STEPS = 4
NUM_ACTIONS = 3
WINDOW = 5 * NUM_JOINTS


def _obs(gate: torch.Tensor, seed: int = 0) -> TensorDict:
    g = torch.Generator().manual_seed(seed)
    amp = torch.cat([0.3 * torch.randn(NUM_ENVS, WINDOW, generator=g), gate.float().unsqueeze(-1)], dim=-1)
    return TensorDict(
        {"policy": torch.randn(NUM_ENVS, 7, generator=g), "critic": torch.randn(NUM_ENVS, 9, generator=g), "amp": amp},
        batch_size=[NUM_ENVS],
    )


def _husky_amp_ppo(obs: TensorDict, multi_gpu: dict | None = None, obs_groups: dict | None = None, **alg_overrides):
    """rsl_rl's own ``construct_algorithm`` over the husky runner options (its ``algorithm`` is the AMP options)."""
    from rsl_rl.utils import resolve_callable

    options = TASK_REGISTRY.build("husky").runner_options
    cfg = translate_runner_dict(options.dict())
    cfg["algorithm"].update(alg_overrides)
    cfg["obs_groups"].update(obs_groups or {})
    cfg["num_steps_per_env"] = NUM_STEPS
    cfg["multi_gpu"] = multi_gpu
    # rsl_rl scales the RND weight by ``env.unwrapped.step_dt``; any positive step will do here.
    env = types.SimpleNamespace(
        num_envs=NUM_ENVS, num_actions=NUM_ACTIONS, unwrapped=types.SimpleNamespace(step_dt=0.02)
    )
    return resolve_callable(cfg["algorithm"]["class_name"]).construct_algorithm(obs, env, cfg, "cpu")


def test_the_option_class_name_resolves_to_the_algorithm():
    from rsl_rl.utils import resolve_callable

    from eden.learning.wrappers.rsl_rl.amp_ppo import RslRlAmpPpoAlgorithmOptions
    from eden.learning.wrappers.rsl_rl.amp_ppo.ppo import AMP_PPO_CLASS_NAME, AmpPPO

    assert RslRlAmpPpoAlgorithmOptions.model_fields["class_name"].default == AMP_PPO_CLASS_NAME
    assert resolve_callable(AMP_PPO_CLASS_NAME) is AmpPPO


def test_the_style_reward_lands_only_where_the_gate_is_set():
    gate = torch.tensor([1, 0, 1, 0, 0, 1], dtype=torch.bool)
    obs = _obs(gate)
    alg = _husky_amp_ppo(obs)
    alg.act(obs)
    rewards = torch.zeros(NUM_ENVS)
    step = alg.process_env_step(obs, rewards, torch.zeros(NUM_ENVS, dtype=torch.long), {})

    stored = alg.storage.rewards[0].squeeze(-1)
    assert (stored[~gate] == 0.0).all()
    assert (stored[gate] > 0.0).all()  # LSGAN reward is non-negative and a fresh discriminator scores near 0
    # The logged episode reward is the env's own; the style reward has its own metric.
    assert torch.equal(step[MEAN_REWARD_KEY], rewards)
    assert len(alg.amp_replay) == NUM_ENVS  # every window is banked, gated or not


def test_with_rnd_the_logged_rewards_keep_the_intrinsic_reward_and_leave_out_the_style_reward():
    """What rsl-rl-lib 5.x's runner logged with RND: the env's reward plus the intrinsic one, and the env's alone."""
    gate = torch.ones(NUM_ENVS, dtype=torch.bool)
    obs = _obs(gate)
    rnd_cfg = {"weight": 50.0, "num_outputs": 4, "predictor_hidden_dims": [8], "target_hidden_dims": [8]}
    alg = _husky_amp_ppo(obs, obs_groups={"rnd_state": ["critic"]}, rnd_cfg=rnd_cfg)
    alg.act(obs)
    rewards = torch.linspace(-1.0, 1.0, NUM_ENVS)
    step = alg.process_env_step(obs, rewards, torch.zeros(NUM_ENVS, dtype=torch.long), {})

    assert alg.intrinsic_rewards.abs().sum() > 0
    torch.testing.assert_close(step[MEAN_REWARD_KEY], rewards + alg.intrinsic_rewards)
    torch.testing.assert_close(step["Rnd/mean_extrinsic_reward"], rewards)
    torch.testing.assert_close(step["Rnd/mean_intrinsic_reward"], alg.intrinsic_rewards)
    # PPO still trains on the style reward: every gate is set, and the style reward is positive.
    assert (alg.storage.rewards[0].squeeze(-1) > step[MEAN_REWARD_KEY]).all()


def test_an_update_trains_the_discriminator_and_a_checkpoint_round_trips_it():
    gate = torch.ones(NUM_ENVS, dtype=torch.bool)
    obs = _obs(gate)
    alg = _husky_amp_ppo(obs, num_mini_batches=2, num_learning_epochs=1)
    before = {k: v.clone() for k, v in alg.discriminator.state_dict().items()}
    for step in range(NUM_STEPS):
        alg.act(obs)
        alg.process_env_step(
            _obs(gate, seed=step + 1), torch.randn(NUM_ENVS), torch.zeros(NUM_ENVS, dtype=torch.long), {}
        )
    alg.compute_returns(obs)
    losses, stats = alg.update()
    assert isinstance(stats, dict)

    for key in ("amp", "amp_grad_pen", "amp_expert_d", "amp_policy_d", "amp_style_reward"):
        assert torch.isfinite(torch.tensor(losses[key])), key
    assert any(not torch.equal(before[k], v) for k, v in alg.discriminator.state_dict().items())

    fresh = _husky_amp_ppo(obs)
    fresh.load(alg.save(), load_cfg=None, strict=True)
    for key, value in alg.discriminator.state_dict().items():
        assert torch.equal(fresh.discriminator.state_dict()[key], value), key
    assert torch.equal(fresh.amp_normalizer.mean, alg.amp_normalizer.mean)


def test_a_mis_sized_amp_group_names_the_expected_layout():
    obs = _obs(torch.ones(NUM_ENVS, dtype=torch.bool))
    alg = _husky_amp_ppo(obs)
    short = obs.clone()
    short["amp"] = short["amp"][:, 1:]
    alg.act(short)
    with pytest.raises(ValueError, match=r"5 frames x 23 joints.*history_length"):
        alg.process_env_step(short, torch.zeros(NUM_ENVS), torch.zeros(NUM_ENVS, dtype=torch.long), {})


def _rollout_and_update(alg, gate: torch.Tensor, seed: int = 0) -> tuple[dict[str, float], dict[str, float]]:
    with torch.inference_mode():
        for step in range(NUM_STEPS):
            alg.act(_obs(gate, seed=seed + step))
            alg.process_env_step(
                _obs(gate, seed=seed + step + 1), torch.randn(NUM_ENVS), torch.zeros(NUM_ENVS, dtype=torch.long), {}
            )
        alg.compute_returns(_obs(gate, seed=seed + NUM_STEPS))
    return alg.update()


def test_construction_checks_the_amp_group_against_the_first_observation():
    obs = _obs(torch.ones(NUM_ENVS, dtype=torch.bool))
    without = obs.exclude("amp")
    with pytest.raises(ValueError, match=r"amp_obs_group='amp'.*groups: \['critic', 'policy'\]"):
        _husky_amp_ppo(without)
    short = obs.clone()
    short["amp"] = short["amp"][:, 1:]
    with pytest.raises(ValueError, match=r"5 frames x 23 joints"):
        _husky_amp_ppo(short)


def test_a_plain_ppo_checkpoint_is_refused_unless_amp_warm_start_says_so():
    obs = _obs(torch.ones(NUM_ENVS, dtype=torch.bool))
    plain = {key: value for key, value in _husky_amp_ppo(obs).save().items() if not key.startswith("amp_")}
    plain["iter"] = 7

    with pytest.raises(ValueError, match=r"no AMP state .*trained as plain PPO.*amp_warm_start=True"):
        _husky_amp_ppo(obs).load(plain, load_cfg=None, strict=True)

    warm = _husky_amp_ppo(obs, amp_warm_start=True)
    fresh_discriminator = {k: v.clone() for k, v in warm.discriminator.state_dict().items()}
    assert warm.load(plain, load_cfg=None, strict=True)
    for key, value in warm.discriminator.state_dict().items():
        assert torch.equal(value, fresh_discriminator[key]), key  # the discriminator starts fresh


def test_replay_options_are_stock_ppo_with_the_same_ppo_fields():
    from eden.learning.wrappers.rsl_rl.amp_ppo import RslRlAmpPpoAlgorithmOptions
    from eden.options.learning.rsl_rl import RslRlPpoAlgorithmOptions

    amp = TASK_REGISTRY.build("husky").runner_options.algorithm
    assert isinstance(amp, RslRlAmpPpoAlgorithmOptions)
    replay = amp.for_inference()
    assert type(replay) is RslRlPpoAlgorithmOptions and replay.class_name == "PPO"
    assert replay.dict() == {**{k: v for k, v in amp.dict().items() if not k.startswith("amp_")}, "class_name": "PPO"}


def test_preflight_loads_the_expert_clips_and_names_a_bad_file(tmp_path):
    from eden.learning.wrappers.rsl_rl.amp_ppo import RslRlAmpPpoAlgorithmOptions

    TASK_REGISTRY.build("husky").runner_options.algorithm.preflight()  # the shipped clips load
    short = tmp_path / "short.npz"
    np.savez(short, motion_0=np.zeros((3, NUM_JOINTS)), fps=50.0, num_motions=1)
    with pytest.raises(ValueError, match=r"motion_0 in .*short\.npz is too short \(3 frames\)"):
        RslRlAmpPpoAlgorithmOptions(amp_motion_file=str(short)).preflight()


def _ddp_amp_worker(rank: int, world_size: int, out_dir: str) -> None:
    torch.manual_seed(100 + rank)  # each rank starts from its own init, as rank-offset seeds give it
    gate = torch.ones(NUM_ENVS, dtype=torch.bool)
    alg = _husky_amp_ppo(_obs(gate), multi_gpu={"global_rank": rank, "world_size": world_size})
    initial = {k: v.clone() for k, v in alg.discriminator.state_dict().items()}
    alg.broadcast_parameters()
    _rollout_and_update(alg, gate, seed=10 * rank)  # each rank rolls out its own data
    torch.save(
        {
            "initial": initial,
            "discriminator": alg.discriminator.state_dict(),
            "normalizer": alg.amp_normalizer.state_dict(),
        },
        f"{out_dir}/rank_{rank}.pt",
    )


def test_under_ddp_every_rank_keeps_the_same_discriminator_and_normalizer():
    with ddp_spawn(_ddp_amp_worker, world_size=2) as out_dir:
        ranks = [torch.load(out_dir / f"rank_{rank}.pt", weights_only=False) for rank in range(2)]
    assert any(not torch.equal(ranks[0]["initial"][k], ranks[1]["initial"][k]) for k in ranks[0]["initial"])
    for part in ("discriminator", "normalizer"):
        for key, value in ranks[0][part].items():
            assert torch.allclose(value, ranks[1][part][key]), f"{part}.{key}"
    assert any(not torch.equal(ranks[0]["initial"][k], v) for k, v in ranks[0]["discriminator"].items())


@pytest.mark.slow
def test_the_installed_runner_trains_it_on_the_husky_env(tmp_path):
    """One iteration through the installed rsl_rl ``OnPolicyRunner``: the only check of what the runner unpacks from
    ``process_env_step()`` and ``update()``, which the algorithm-level tests above cannot make.
    """
    from eden.envs.wrappers.rsl_rl_env import RslRlVecEnvWrapper, make_rsl_rl_runner

    cfg = TASK_REGISTRY.build("husky")
    cfg.env_options.num_envs = 4
    cfg.runner_options.num_steps_per_env = 4
    cfg.runner_options.algorithm.num_mini_batches = 2
    cfg.runner_options.logger = "tensorboard"
    runner = make_rsl_rl_runner(RslRlVecEnvWrapper.from_config(cfg), log_dir=str(tmp_path))
    before = {k: v.clone() for k, v in runner.alg.discriminator.state_dict().items()}

    runner.learn(num_learning_iterations=1)

    assert (tmp_path / "model_0.pt").exists()
    assert any(not torch.equal(before[k], v) for k, v in runner.alg.discriminator.state_dict().items())
