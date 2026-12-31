"""Drive ``EnvOptions.cuda_graph_options`` on CUDA and report what it did, for ``tests/envs/test_graded_graph.py``.

Run as ``python -m tests.support.graded_graph SCENARIO [TASK]`` from the repo root; prints one line,
``RESULT {...}``. A process of its own because the test suite initialises Genesis on ``gs.cpu``, where a CUDA
graph cannot exist, and Genesis cannot be re-initialised in-process. Scenarios:

* ``task TASK`` — step a registered task in graph mode, four envs timing out every step so the reset path runs
  between replays, then double a reward term's weight (as a curriculum would) and step on. Reports how many
  captures ran (a weight is read from the device, so it needs none) and whether the doubled weight reached
  the replayed reward. Every capture, and the replays after it, are checked against eager runs by the graph
  itself, so finishing without an error is the equivalence result.
* ``task_replay TASK`` — exercise both default graphs across changing reset masks and scheduled updates.
* ``masked_reset`` — compare the graphed rigid restore with Genesis on identical state for three mask shapes.
* ``observation_replay`` — compare history windows with eager previews across partial resets.
* ``observation_contact_reset`` — a box resting on a plane whose observation reads ``GroupedContactFlags`` before
  and after forced auto-resets with a pose write through the transient ``env.reset_buf`` mask. Verifies
  zero recaptures and exact parity with eager contact observations (regression for the ``contrack`` recapture storm).
* ``python_state`` — a box env whose reward reads a Python counter it advances in ``compute()``. Reports the
  error a validated replay raises.
* ``host_read`` — a box env whose reward reads a value back with ``.item()``. Reports the capture error.
* ``field_change`` — a box env whose reward has a configured ``scale``, changed once, long after the capture.
* ``rebind`` — a box env whose reward reads a buffer of its own, rebound to a new tensor long after the
  capture (as a ``load_state_dict`` might).
* ``rebind_holder`` — a box env whose reward reads a buffer from a dict of its own, the whole dict replaced long
  after the capture: the buffer's own binding (in the old dict) never changes.
* ``env_constant`` — the ``field_change`` reward, with ``env.max_episode_length`` changed long after the capture.
* ``term_replaced`` — the ``field_change`` reward, swapped in its manager for a copy of itself long after the
  capture: the graph would neither replay the new term nor watch its fields.
* ``term_added`` — the ``field_change`` reward, with a second term installed on the reward manager
  (``RewardManager.check_term`` / ``install_term``) long after the capture, which gives every per-term buffer a new
  column. Reports whether the replays after it weighted and summed the new column.
* ``one_off`` — the ``field_change`` reward with its ``scale`` changed once, on the step right after the capture.
* ``storm`` — the ``field_change`` reward with its ``scale`` changed on every step after the capture.
* ``counter_read`` — a box env whose reward branches on ``env.common_step_counter``. Reports the capture error.
* ``side_stream`` — a box env whose reward reads a buffer it writes on a CUDA stream of its own, as a kernel
  launched outside torch's stream would: a capture does not record that write. Reports the validation error.
* ``hidden_state`` — a box env whose reward counts its calls in a tensor no Eden attribute reaches, allocated
  lazily inside ``compute()`` (so under ``RewardManager.compute``'s inference mode). Reports the count after
  12 steps: each validation has to put that tensor back as well, or the count runs ahead of the steps.
* ``fresh_cache`` — a box env whose reward pads a fresh tensor in place and leaves it in a per-step cache, as
  Genesis' contact query does. Reports the steps after which the cache held anything but the box height.
* ``contacts`` — a box resting on a plane, whose reward sums the contact forces over the contact axis. Reports
  the contact-axis widths the reward saw (the warm-up, the eager runs of each validation and the capture all
  read the padded form) and any error: a float sum over a trimmed axis in the eager runs and a padded one in
  the graph can differ in its last bits.
* ``stale_contacts`` — the ``contacts`` box, whose reward counts its contacts per env, and an env whose pose is
  written (in place) between the physics step and the graded phase on every third step, a different env each time.
  The write drops that env's contacts until its next step (``eden.entities.step_outputs``). Reports the steps whose replayed
  reward kept or dropped the wrong envs' contacts, and any error.
"""

from __future__ import annotations

import argparse
import json

#: The envs forced to time out in every step of the ``task`` scenario.
RESET_ENVS = slice(0, 4)

#: The ``fresh_cache`` reward's per-step cache, emptied before every step.
FRESH_CACHE: dict = {}


def _box_env(reward_name: str, num_envs: int = 16, on_a_plane: bool = False, **config_kwargs):
    from eden.envs.base import env_class_for_config
    from eden.options import BoxOptions, CudaGraphOptions, EnvOptions, PlaneOptions, SceneOptions
    from eden.options.managers.rewards import RewardManagerOptions, RewardTermOptions
    from eden.utils.configs import EdenRLConfig

    if on_a_plane:  # resting on it, so every step has contacts
        scene = SceneOptions(
            plane=PlaneOptions(), box=BoxOptions(size=(0.1, 0.1, 0.1), default_root_pos=(0.0, 0.0, 0.05))
        )
    else:
        scene = SceneOptions(box=BoxOptions(size=(0.1, 0.1, 0.1), default_root_pos=(0.0, 0.0, 0.5)))
    config = EdenRLConfig(
        env_options=EnvOptions(num_envs=num_envs, cuda_graph_options=CudaGraphOptions()),
        scene_options=scene,
        reward_options=RewardManagerOptions(probe=RewardTermOptions(name=reward_name)),
        **config_kwargs,
    )
    env = env_class_for_config(config).from_config(config, show_viewer=False)
    env.build()
    env.reset()
    return env


def _register_probe_terms() -> None:
    from types import SimpleNamespace

    import torch

    from eden.managers.reward_manager import REWARD_TERM_REGISTRY, RewardTerm

    @REWARD_TERM_REGISTRY.register()
    class PythonCounterReward(RewardTerm):
        """Breaks the term contract: its value depends on a Python int it advances in ``compute()``."""

        def build(self) -> None:
            self._calls = 0

        def compute(self, envs_idx=None) -> torch.Tensor:
            self._calls += 1
            return torch.full((self.num_envs,), float(self._calls), device=self.device)

    @REWARD_TERM_REGISTRY.register()
    def host_read_reward(env) -> torch.Tensor:
        height = env.entities["box"].get_pos()[:, 2]
        return height * height.max().item()

    @REWARD_TERM_REGISTRY.register()
    class ScaledHeightReward(RewardTerm):
        """A configured field a capture bakes in as a constant."""

        scale: float = 1.0

        def compute(self, envs_idx=None) -> torch.Tensor:
            return self._env.entities["box"].get_pos()[:, 2] * self.scale

    @REWARD_TERM_REGISTRY.register()
    class OffsetHeightReward(RewardTerm):
        """A buffer of its own the graph reads where it lives."""

        def build(self) -> None:
            self._offset = torch.zeros(self.num_envs, device=self.device)

        def compute(self, envs_idx=None) -> torch.Tensor:
            return self._env.entities["box"].get_pos()[:, 2] + self._offset

    @REWARD_TERM_REGISTRY.register()
    class HeldOffsetReward(RewardTerm):
        """A buffer the graph reads, held in a dict of its own."""

        def build(self) -> None:
            self._held = {"offset": torch.zeros(self.num_envs, device=self.device)}

        def compute(self, envs_idx=None) -> torch.Tensor:
            return self._env.entities["box"].get_pos()[:, 2] + self._held["offset"]

    @REWARD_TERM_REGISTRY.register()
    def counter_gated_reward(env) -> torch.Tensor:
        height = env.entities["box"].get_pos()[:, 2]
        return 2.0 * height if env.common_step_counter % 5 == 0 else height

    @REWARD_TERM_REGISTRY.register()
    class SideStreamReward(RewardTerm):
        """Reads a buffer it writes as a foreign kernel would (Warp, Quadrants): on a stream of its own, unseen by
        torch's dispatch. A capture runs that write once instead of recording it, and a validation cannot undo it.
        """

        def build(self) -> None:
            self._steps = torch.zeros(self.num_envs, device=self.device)
            self._side = torch.cuda.Stream(device=self.device)

        def compute(self, envs_idx=None) -> torch.Tensor:
            from torch.utils._python_dispatch import _disable_current_modes

            # Under a capture the side-stream copy runs at once, unrecorded, and no cross-stream sync is legal
            # (torch.cuda.graph synchronized the device on entry, so the step count is already written; the
            # replay launches after the capture ends, long after this 16-element copy).
            capturing = torch.cuda.is_current_stream_capturing()
            if not capturing:
                self._side.wait_stream(torch.cuda.current_stream(self.device))
            with _disable_current_modes(), torch.cuda.stream(self._side):
                self._steps.copy_(self._env.episode_length_buf)
            if not capturing:
                torch.cuda.current_stream(self.device).wait_stream(self._side)
            return self._steps + 0.0

    @REWARD_TERM_REGISTRY.register()
    class HiddenCounterReward(RewardTerm):
        """Keeps its state where no Eden attribute reaches (``SimpleNamespace`` is not walked), allocated on its
        first call, so under the reward manager's inference mode, and advanced in place.
        """

        def build(self) -> None:
            self._hidden = SimpleNamespace(count=None)

        def compute(self, envs_idx=None) -> torch.Tensor:
            if self._hidden.count is None:
                self._hidden.count = torch.zeros(self.num_envs, device=self.device)
            self._hidden.count.add_(1.0)
            return self._hidden.count * 1.0

    @REWARD_TERM_REGISTRY.register()
    def fresh_cache_reward(env) -> torch.Tensor:
        height = env.entities["box"].get_pos()[:, 2]
        padded = torch.zeros_like(height)
        padded.add_(height)  # a fresh tensor written in place, then kept by a cache
        FRESH_CACHE["height"] = padded
        return padded * 1.0

    @REWARD_TERM_REGISTRY.register()
    class ContactForceReward(RewardTerm):
        """Sums the box's contact-force magnitudes over the contact axis.

        A float reduction whose bits depend on how many slots it runs over. Records each width it saw (the
        eager runs and the capture; a replay runs no Python).
        """

        def build(self) -> None:
            self.widths: list[int] = []

        def compute(self, envs_idx=None) -> torch.Tensor:
            box = self._env.entities["box"]
            contacts = box.get_contacts(with_entity=self._env.entities["plane"])
            self.widths.append(contacts["valid_mask"].shape[-1])
            return torch.sum(torch.norm(contacts["force_a"], dim=-1) * contacts["valid_mask"], dim=-1)

    @REWARD_TERM_REGISTRY.register()
    def contact_count_reward(env) -> torch.Tensor:
        contacts = env.entities["box"].get_contacts(with_entity=env.entities["plane"])
        return contacts["valid_mask"].sum(dim=-1).float()


BOX_REWARDS = {
    "python_state": "python_counter_reward",
    "host_read": "host_read_reward",
    "field_change": "scaled_height_reward",
    "rebind": "offset_height_reward",
    "rebind_holder": "held_offset_reward",
    "env_constant": "scaled_height_reward",
    "term_replaced": "scaled_height_reward",
    "term_added": "scaled_height_reward",
    "one_off": "scaled_height_reward",
    "storm": "scaled_height_reward",
    "counter_read": "counter_gated_reward",
    "side_stream": "side_stream_reward",
    "hidden_state": "hidden_counter_reward",
    "fresh_cache": "fresh_cache_reward",
    "contacts": "contact_force_reward",
    "stale_contacts": "contact_count_reward",
}


def _change_late(env, scenario: str) -> None:
    """What changes, once, long after the capture, in the scenarios that re-capture.

    ``field_change``, ``rebind``, ``rebind_holder``, ``env_constant``, ``term_replaced`` and ``term_added``.
    """
    import copy

    import torch

    from eden.options.managers.rewards import RewardTermOptions

    term = env.reward_manager.get_term("probe")
    for _ in range(env.env_options.cuda_graph_options.recapture_window + 10):
        env.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device))
    if scenario == "field_change":
        term.scale = 2.0
    elif scenario == "env_constant":
        env.max_episode_length += 1
    elif scenario == "term_replaced":
        env.reward_manager.terms["probe"] = copy.copy(term)
    elif scenario == "term_added":
        checked = env.reward_manager.check_term(
            "added", RewardTermOptions(name="scaled_height_reward", weight=3.0), allow_untracked=True
        )
        env.reward_manager.install_term(checked)
    elif scenario == "rebind_holder":
        term._held = {"offset": torch.ones(env.num_envs, device=env.device)}
    else:
        term._offset = torch.ones(env.num_envs, device=env.device)


def _step_until_error(env, steps: int = 12, every_step=None) -> str | None:
    import torch

    action = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    try:
        for _ in range(steps):
            env.step(action)
            if every_step is not None:
                every_step()
    except RuntimeError as exc:
        return str(exc)
    return None


def _stale_contacts(env, captures) -> dict:
    """Step the ``stale_contacts`` scenario: the steps whose graded reward dropped other envs than the written one."""
    import torch

    box, run_sim_steps = env.entities["box"], env._run_sim_steps
    written: list[int | None] = []

    def run_then_write(**kwargs) -> None:
        run_sim_steps(**kwargs)
        step = len(written) + 1
        i = step % env.num_envs if step % 3 == 0 else None
        if i is not None:  # the pose it holds, so only the marks change
            envs_idx = torch.tensor([i], device=env.device)
            box.set_pos(box.get_pos(envs_idx=envs_idx), envs_idx=envs_idx)
        written.append(i)

    env._run_sim_steps = run_then_write
    action = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    wrong, error = [], None
    try:
        for step in range(1, 25):
            env.step(action)
            dropped = (env.reward_manager._step_raw_reward[:, 0] == 0).nonzero().flatten().tolist()
            if dropped != ([] if written[-1] is None else [written[-1]]):
                wrong.append({"step": step, "written": written[-1], "dropped": dropped})
    except RuntimeError as exc:
        error = str(exc)
    return {"captures": captures(), "error": error, "wrong_steps": wrong}


def _masked_reset() -> dict:
    """Compare two restores from the same live state, including derived fields absent from checkpoints."""
    import torch
    from genesis.utils.data import ArrayItem, DataKind
    from genesis.utils.misc import qd_to_torch

    env = _box_env("contact_count_reward", on_a_plane=True)
    fast = env._masked_reset
    assert fast is not None, "A plain rigid box scene must activate masked reset"
    solver = env.rigid_solver
    live = {
        item.name: qd_to_torch(item.array, copy=False)
        for item in solver.data
        if isinstance(item, ArrayItem)
        and item.kind == DataKind.STATE
        and item.name in env.reset_state.solvers["RigidSolver"].arrays
    }
    live["steps"] = env.scene.sim._steps
    live["dynamic"] = qd_to_torch(solver.dyn_info.equalities.n_dynamic_constraints, copy=False)
    collider = solver.collider.collider_state
    live["contacts"] = qd_to_torch(collider.n_contacts, copy=False)
    for field in ("link_a_idx", "link_b_idx", "geom_a_idx", "geom_b_idx", "pos", "normal", "force", "penetration"):
        live[f"contact.{field}"] = qd_to_torch(getattr(collider.contact_data, field), copy=False)
    for field in ("n_rows", "n_rows_equality", "n_rows_frictionloss", "n_rows_cone"):
        live[field] = qd_to_torch(getattr(solver.constraint_solver.constraint_state, field), copy=False)

    ids = torch.arange(env.num_envs, device=env.device)
    for _ in range(16):
        env.scene.step()
    assert live["contacts"].any() and live["contact.force"].any()
    solver.add_weld_constraint(env.entities["box"].links[0].idx, env.entities["plane"].links[0].idx)
    assert live["dynamic"].all()
    # Exercise vector components and counters that are normally zero for a free box.
    live["dyn_state.links.cfrc_input_ang"].fill_(1)
    live["n_rows_equality"].fill_(2)
    live["errno"].fill_(1)  # Genesis 1.6 keeps errors in the solver until each row resets.
    before = {k: v.clone() for k, v in live.items()}
    for mask in (ids < 0, ids % 2 == 0, ids >= 0):
        for key, value in live.items():
            value.copy_(before[key])
        if mask.any():
            env.scene.reset(state=env.reset_state, envs_idx=ids[mask])
        expected = {k: v.clone() for k, v in live.items()}
        for key, value in live.items():
            value.copy_(before[key])
        fast(mask)
        torch.testing.assert_close(live, expected, rtol=0, atol=0, equal_nan=True)
    assert fast._graph is not None
    return {"masks": 3}


def _observation_replay() -> dict:
    """Preview each frame eagerly without advancing history, then commit that frame through the graph."""
    import torch

    from eden.managers.terms.observations.common import episode_phase
    from eden.managers.terms.observations.proprio import base_pos
    from eden.options import ObservationGroupOptions, ObservationManagerOptions
    from eden.terms import ObsTerm

    options = ObservationManagerOptions(
        policy=ObservationGroupOptions(
            position=ObsTerm.configure(func=base_pos, params={"entity_name": "box"}),
            phase=ObsTerm.configure(func=episode_phase),
            history_length=3,
        )
    )
    env = _box_env("scaled_height_reward", observation_options=options)
    graph = env._obs_graph
    assert graph is not None
    previous = snapshot = captured = None
    replays = 0
    for step in range(12):
        env.scene.step()
        env.episode_length_buf.add_(1)
        if step in (4, 8):
            env.reset(envs_idx=slice(0, env.num_envs // 2))
        expected = env.observation_manager.compute(update_history=False)["policy"].clone()
        actual = graph()["policy"]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if previous is not None:
            assert torch.equal(previous, snapshot)
        previous, snapshot = actual, actual.clone()
        if captured is not None:
            assert graph._graph is captured
            replays += 1
        captured = graph._graph
    return {"replays": replays}


def _observation_contact_reset() -> dict:
    """Contact observation (GroupedContactFlags) across forced bool-mask auto-resets under ObservationPhaseGraph."""
    import torch

    from eden.constants import EventMode
    from eden.envs.base import env_class_for_config
    from eden.managers.event_manager import EVENT_TERM_REGISTRY
    from eden.managers.terms.observations.contact import GroupedContactFlags
    from eden.managers.terms.terminations.common import time_out
    from eden.options import (
        BoxOptions,
        CudaGraphOptions,
        EnvOptions,
        EventManagerOptions,
        ObservationGroupOptions,
        ObservationManagerOptions,
        PlaneOptions,
        SceneOptions,
        TerminationManagerOptions,
    )
    from eden.terms import DoneTerm, EventTerm
    from eden.utils.configs import EdenRLConfig

    @EVENT_TERM_REGISTRY.register()
    def reset_contact_probe_box(env, envs_idx):
        # Scene reset uses integer IDs. Keep the bool mask on this write so Genesis
        # must merge both selections when the observation reads contacts.
        box = env.entities["box"]
        pos, _ = box.get_default_root_pose()
        box.set_pos(pos[envs_idx], envs_idx=envs_idx)

    config = EdenRLConfig(
        env_options=EnvOptions(
            num_envs=8,
            # Read contacts before reset to consume the full-batch physics change.
            # Otherwise it hides the later partial writes from the collider tracker.
            record_final_observations=True,
            cuda_graph_options=CudaGraphOptions(
                warmup_steps=2,
                validation_steps=1,
                max_recaptures_per_window=2,
                capture_observations=True,
                fast_masked_reset=False,
            ),
        ),
        event_options=EventManagerOptions(
            reset_box=EventTerm.configure(func=reset_contact_probe_box, mode=EventMode.RESET),
        ),
        termination_options=TerminationManagerOptions(time_out=DoneTerm.configure(func=time_out, time_out=True)),
        scene_options=SceneOptions(
            plane=PlaneOptions(),
            box=BoxOptions(size=(0.1, 0.1, 0.1), default_root_pos=(0.0, 0.0, 0.05)),
        ),
        observation_options=ObservationManagerOptions(
            policy=ObservationGroupOptions(
                contact=GroupedContactFlags.configure(
                    entity_name="box",
                    object_entity_name="plane",
                    links_name=[".*"],
                ),
            ),
        ),
    )
    env = env_class_for_config(config).from_config(config, show_viewer=False)
    env.build()
    env.reset(seed=0)
    graph = env._obs_graph
    assert graph is not None
    action = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    with torch.inference_mode():
        for step in range(10):
            # Force a partial timeout every step so _reset_idx receives a fresh env.reset_buf bool mask.
            rows = slice(step % 4, step % 4 + 2)
            expected_reset = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            expected_reset[rows] = True
            env.episode_length_buf[rows] = env.max_episode_length - 1
            obs, _, _, truncated, _ = env.step(action)
            torch.testing.assert_close(truncated, expected_reset)
            torch.testing.assert_close(env.episode_length_buf == 0, expected_reset)
            if graph._graph is not None:
                eager = env.observation_manager.compute(update_history=False)
                torch.testing.assert_close(obs["policy"], eager["policy"], rtol=0, atol=0)
    assert graph._graph is not None
    return {"recaptures": len(graph._recaptures), "steps": graph._steps}


def _task_replay(task: str) -> int:
    import torch

    from eden.envs.base import env_class_for_config
    from eden.tasks import TASK_REGISTRY

    cfg = TASK_REGISTRY.build(task)
    cfg.env_options.num_envs = 32
    parkour = task == "extreme_parkour_teacher"
    if parkour:
        cfg.env_options.batch_dofs_info = True
    env = env_class_for_config(cfg).from_config(cfg, show_viewer=False)
    env.build()
    if parkour:
        env.load_state_dict({"common_step_counter": 24})
    env.reset(seed=0)
    action = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    with torch.inference_mode():
        for step in range(20):
            if step >= 6:
                env.episode_length_buf[step % 4] = env.max_episode_length - 1
            obs, *_ = env.step(action)
            if task in ("assistmimic_bed", "piano") and step in (7, 18):
                # Pose writes during reset invalidate Genesis' derived link state.
                # Check the replay before any eager read can refresh those links.
                eager = env.observation_manager.compute(update_history=False)
                torch.testing.assert_close(obs, eager)
            if parkour and step == 0:
                assert obs["policy"][:, 53:185].abs().max() > 0  # scan due on restored step 25
        graph = env._obs_graph
        assert graph is not None and graph._graph is not None
        if parkour:
            # An interval event can write gains after post_reset, immediately before observations.
            robot = env.entities["robot"]
            kp = robot.default_dofs_kp.expand(env.num_envs, -1)
            robot.set_dofs_kp(kp * 1.2, dofs_idx_local=robot.dofs_idx_local)
            replayed = graph()["policy"][:, 199:211].clone()
            eager = env.observation_manager.compute()["policy"][:, 199:211]
            assert eager.abs().max() > 0.1
            torch.testing.assert_close(replayed, eager, rtol=0, atol=0)
    return len(graph._recaptures)


def main(scenario: str, task: str | None) -> None:
    import eden as en  # isort: skip  # before genesis and torch (DDP import order)
    import genesis as gs

    en.init(backend=gs.gpu, logging_level="WARNING")
    import torch

    from eden.envs.graded_graph import GradedPhaseGraph

    captures = 0
    capture = GradedPhaseGraph._capture

    def counting_capture(self, *args):
        nonlocal captures
        captures += 1
        return capture(self, *args)

    GradedPhaseGraph._capture = counting_capture

    if scenario in ("masked_reset", "observation_replay", "observation_contact_reset"):
        _register_probe_terms()
        if scenario == "masked_reset":
            result = _masked_reset()
        elif scenario == "observation_replay":
            result = _observation_replay()
        else:
            result = _observation_contact_reset()
        print("RESULT " + json.dumps(result))
        return

    if scenario == "task_replay":
        recaptures = _task_replay(task)
        print("RESULT " + json.dumps({"captures": captures, "observation_recaptures": recaptures}))
        return

    if scenario == "task":
        from eden.envs.base import env_class_for_config
        from eden.options import CudaGraphOptions
        from eden.tasks import TASK_REGISTRY

        cfg = TASK_REGISTRY.build(task)
        cfg.env_options.num_envs = 16
        cfg.env_options.cuda_graph_options = CudaGraphOptions()
        env = env_class_for_config(cfg).from_config(cfg)
        env.build()
        env.reset(seed=0)
        generator = torch.Generator(device=env.device).manual_seed(0)
        dim = env.action_manager.total_action_dim
        rewards = env.reward_manager
        term = next(iter(rewards._terms.values()))
        with torch.inference_mode():
            for step in range(16):
                if step == 10:
                    term.weight = 2.0 * term.weight
                env.episode_length_buf[RESET_ENVS] = int(env.max_episode_length) - 1
                env.step(torch.rand(env.num_envs, dim, device=env.device, generator=generator) * 2 - 1)
        # The last replay weighted the first term's raw value by the doubled weight, read from the device.
        weight_applied = bool(
            torch.equal(rewards._step_reward[:, 0], rewards._step_raw_reward[:, 0] * term.weight)
            and rewards._weights[0].item() == term.weight
        )
        print("RESULT " + json.dumps({"captures": captures, "weight_applied": weight_applied}))
    else:
        _register_probe_terms()
        env = _box_env(BOX_REWARDS[scenario], on_a_plane=scenario in ("contacts", "stale_contacts"))
        term = env.reward_manager.get_term("probe")
        if scenario in ("field_change", "rebind", "rebind_holder", "env_constant", "term_replaced", "term_added"):
            _change_late(env, scenario)
        if scenario == "storm":
            error = _step_until_error(env, steps=8, every_step=lambda: setattr(term, "scale", term.scale + 1.0))
        elif scenario == "one_off":
            steps = 0

            def change_after_the_capture() -> None:
                nonlocal steps
                steps += 1
                if steps == env.env_options.cuda_graph_options.warmup_steps + 1:
                    term.scale = 2.0

            error = _step_until_error(env, every_step=change_after_the_capture)
        elif scenario == "term_added":
            import torch

            error = _step_until_error(env)
            rewards = env.reward_manager
            height = env.entities["box"].get_pos()[:, 2]
            scored = bool(
                torch.equal(rewards._step_raw_reward[:, 1], height)
                and torch.equal(rewards._step_reward[:, 1], rewards._step_raw_reward[:, 1] * 3.0)
                and torch.allclose(rewards._reward_buf, rewards._step_reward.sum(dim=1) * env.dt)
            )
            print("RESULT " + json.dumps({"captures": captures, "error": error, "scored": scored}))
            return
        elif scenario == "hidden_state":
            error = _step_until_error(env)
            counts = term._hidden.count.unique().tolist()
            print("RESULT " + json.dumps({"captures": captures, "error": error, "counts": counts}))
            return
        elif scenario == "contacts":
            error = _step_until_error(env)
            print("RESULT " + json.dumps({"captures": captures, "error": error, "widths": sorted(set(term.widths))}))
            return
        elif scenario == "stale_contacts":
            print("RESULT " + json.dumps(_stale_contacts(env, lambda: captures)))
            return
        elif scenario == "fresh_cache":
            import torch

            action = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
            stale = []
            for step in range(1, 13):
                FRESH_CACHE.clear()
                env.step(action)
                cached = FRESH_CACHE.get("height")
                if cached is not None and not torch.equal(cached, env.entities["box"].get_pos()[:, 2]):
                    stale.append(step)
            print("RESULT " + json.dumps({"captures": captures, "stale_cache_steps": stale}))
            return
        else:
            error = _step_until_error(env)
        print("RESULT " + json.dumps({"captures": captures, "error": error}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "scenario",
        choices=(
            "task",
            "task_replay",
            "masked_reset",
            "observation_replay",
            "observation_contact_reset",
            *BOX_REWARDS,
        ),
    )
    parser.add_argument("task", nargs="?")
    args = parser.parse_args()
    main(args.scenario, args.task)
