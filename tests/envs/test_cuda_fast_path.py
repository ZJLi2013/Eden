"""Unit tests for ObservationPhaseGraph helpers, ActionTerm.needs_substep_apply, and CommandTerm sync-free flag."""

from __future__ import annotations

import pytest
import torch

from eden.envs.graded_graph import MotionPhaseGraph, ObservationPhaseGraph, _capture_error, _clone_obs_tree
from eden.managers.modifiers.actions.actuators import ActionDelay
from eden.managers.terms.actions.binary_actions import BinaryJointController
from eden.managers.terms.actions.free_base_actions import FreeBasePoseController
from eden.managers.terms.actions.joint_actions import (
    ExplicitPDController,
    ImplicitPDController,
    ImplicitVelocityController,
    NullJointAction,
)
from eden.managers.terms.actions.task_space_actions import DifferentialIKController, OperationalSpaceController
from eden.managers.terms.commands.gait import GaitPhaseCommand
from eden.managers.terms.commands.oracle import UniformSE3Command, UniformT3Command
from eden.managers.terms.commands.velocity import ConstantVelocityCommand, UniformVelocityCommand
from eden.options.envs import CudaGraphOptions
from eden.tasks.homie.custom_terms.commands import HomieCommand
from eden.tasks.husky.custom_terms.commands import ConstantSkateCommand
from eden.tasks.piano.custom_terms.commands import SongCommand
from eden.tasks.reorient.custom_terms.commands import InHandReorientCommand


def test_clone_obs_tree_breaks_aliasing_for_flat_and_nested_dicts():
    a = torch.tensor([[1.0, 2.0]])
    b = torch.tensor([[3.0, 4.0]])
    src = {"policy": a, "nested": {"x": b}}
    cloned = _clone_obs_tree(src)

    # Mutating source buffers in place (as a CUDA graph replay does) must not mutate the returned obs.
    a.fill_(99.0)
    b.fill_(-5.0)
    assert torch.equal(cloned["policy"], torch.tensor([[1.0, 2.0]]))
    assert torch.equal(cloned["nested"]["x"], torch.tensor([[3.0, 4.0]]))


def test_capture_error_names_requested_phase():
    err = _capture_error(RuntimeError("boom"), phase="observation phase")
    assert "capturing the observation phase failed" in str(err)
    err_motion = _capture_error(RuntimeError("boom"), phase="motion phase")
    assert "capturing the motion phase failed" in str(err_motion)


def test_observation_and_motion_graphs_reject_non_cuda_device():
    class _CpuEnv:
        device = torch.device("cpu")

    with pytest.raises(ValueError, match="CUDA device"):
        ObservationPhaseGraph(_CpuEnv(), CudaGraphOptions())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="CUDA device"):
        MotionPhaseGraph(_CpuEnv(), None, CudaGraphOptions())  # type: ignore[arg-type]


def test_needs_substep_apply_for_joint_controllers():
    # ImplicitPDController / ImplicitVelocityController without a per-substep modifier need apply only on substep 0.
    imp = object.__new__(ImplicitPDController)
    imp._modifier = None
    assert imp.needs_substep_apply is False

    imp_vel = object.__new__(ImplicitVelocityController)
    imp_vel._modifier = None
    assert imp_vel.needs_substep_apply is False

    # With a per-substep modifier (ActionDelay overrides modify_applied_target), it must run every substep.
    imp_delayed = object.__new__(ImplicitPDController)
    imp_delayed._modifier = object.__new__(ActionDelay)
    assert imp_delayed.needs_substep_apply is True

    # Explicit torque controller computes -kd * qdot each substep, so it always runs every substep.
    exp = object.__new__(ExplicitPDController)
    exp._modifier = None
    assert exp.needs_substep_apply is True

    # NullJointAction always holds default_dofs_pos via control_dofs_pos.
    null_act = object.__new__(NullJointAction)
    assert null_act.needs_substep_apply is False

    # Persistent control_dofs_pos controllers need apply only on substep 0; torque OSC runs every substep.
    assert object.__new__(FreeBasePoseController).needs_substep_apply is False
    assert object.__new__(DifferentialIKController).needs_substep_apply is False
    assert object.__new__(BinaryJointController).needs_substep_apply is False
    assert object.__new__(OperationalSpaceController).needs_substep_apply is True

    # Subclasses that override apply_actions() (e.g. Mochi's _PinningGripper, EnvsTraceAction) must still run every substep.
    class _CustomBinaryGripper(BinaryJointController):
        def apply_actions(self) -> None:
            super().apply_actions()

    class _CustomImplicitPD(ImplicitPDController):
        def apply_actions(self) -> None:
            super().apply_actions()

    class _CustomImplicitVel(ImplicitVelocityController):
        def apply_actions(self) -> None:
            super().apply_actions()

    class _CustomNullAction(NullJointAction):
        def apply_actions(self) -> None:
            super().apply_actions()

    assert object.__new__(_CustomBinaryGripper).needs_substep_apply is True
    for cls in (_CustomImplicitPD, _CustomImplicitVel):
        inst = object.__new__(cls)
        inst._modifier = None
        assert inst.needs_substep_apply is True
    assert object.__new__(_CustomNullAction).needs_substep_apply is True


def test_sync_free_command_terms_opt_in_to_empty_mask_resample():
    for cls in (
        UniformVelocityCommand,
        ConstantVelocityCommand,
        UniformT3Command,
        UniformSE3Command,
        GaitPhaseCommand,
        InHandReorientCommand,
        HomieCommand,
        SongCommand,
        ConstantSkateCommand,
    ):
        assert cls._resample_accepts_empty_mask is True, f"{cls.__name__} missing _resample_accepts_empty_mask"


def test_apply_fast_training_flags():
    from eden.options.envs import CudaGraphOptions
    from eden.options.learning.rsl_rl import (
        RslRlActorOptions,
        RslRlCriticOptions,
        RslRlOnPolicyRunnerOptions,
        RslRlPpoAlgorithmOptions,
    )
    from eden.utils.cli.tasks import _apply_fast_training_flags
    from eden.utils.configs import EdenRLConfig, EnvOptions

    def _make_cfg(*, cuda_graph_options=None, class_name="PPO"):
        return EdenRLConfig(
            env_options=EnvOptions(cuda_graph_options=cuda_graph_options),
            runner_options=RslRlOnPolicyRunnerOptions(
                actor=RslRlActorOptions(),
                critic=RslRlCriticOptions(),
                check_for_nan=True,
                algorithm=RslRlPpoAlgorithmOptions(
                    class_name=class_name,
                    use_cuda_graph=False,
                    use_mixed_precision=False,
                ),
            ),
        )

    # Non-CUDA: no-op
    cfg_cpu = _make_cfg()
    assert _apply_fast_training_flags(cfg_cpu, cuda_available=False, bf16_supported=False, rsl_rl_major=6) == []
    assert cfg_cpu.runner_options.check_for_nan is True
    assert cfg_cpu.runner_options.algorithm.use_cuda_graph is False
    assert cfg_cpu.runner_options.algorithm.use_mixed_precision is False

    # CUDA on rsl_rl v4: no-op (v4 has neither check_for_nan nor v6 PPO fast flags)
    cfg_v4 = _make_cfg()
    assert _apply_fast_training_flags(cfg_v4, cuda_available=True, bf16_supported=True, rsl_rl_major=4) == []
    assert cfg_v4.runner_options.check_for_nan is True
    assert cfg_v4.runner_options.algorithm.use_cuda_graph is False
    assert cfg_v4.runner_options.algorithm.use_mixed_precision is False

    # CUDA on rsl_rl v5: disables check_for_nan, does not set v6-only PPO flags
    cfg_v5 = _make_cfg()
    changes_v5 = _apply_fast_training_flags(cfg_v5, cuda_available=True, bf16_supported=True, rsl_rl_major=5)
    assert cfg_v5.runner_options.check_for_nan is False
    assert cfg_v5.runner_options.algorithm.use_cuda_graph is False
    assert cfg_v5.runner_options.algorithm.use_mixed_precision is False
    assert len(changes_v5) == 1

    # CUDA without bf16 (e.g. V100/T4): enables PPO CUDA graph + disables NaN check, keeps FP32
    cfg_no_bf16 = _make_cfg()
    changes = _apply_fast_training_flags(cfg_no_bf16, cuda_available=True, bf16_supported=False, rsl_rl_major=6)
    assert cfg_no_bf16.env_options.cuda_graph_options is None  # leaves unverified/None tasks untouched
    assert cfg_no_bf16.runner_options.check_for_nan is False
    assert cfg_no_bf16.runner_options.algorithm.use_cuda_graph is True
    assert cfg_no_bf16.runner_options.algorithm.use_mixed_precision is False
    assert len(changes) == 2

    # CUDA with bf16 (Ampere+): enables PPO CUDA graph + bf16 + disables NaN check
    cfg_bf16 = _make_cfg(cuda_graph_options=CudaGraphOptions(require_cuda=False))
    changes = _apply_fast_training_flags(cfg_bf16, cuda_available=True, bf16_supported=True, rsl_rl_major=6)
    assert cfg_bf16.env_options.cuda_graph_options is not None
    assert cfg_bf16.runner_options.check_for_nan is False
    assert cfg_bf16.runner_options.algorithm.use_cuda_graph is True
    assert cfg_bf16.runner_options.algorithm.use_mixed_precision is True
    assert len(changes) == 3

    # Explicit user overrides (--override / --config) are respected and not clobbered
    cfg_ovr = _make_cfg()
    changes_ovr = _apply_fast_training_flags(
        cfg_ovr,
        cuda_available=True,
        bf16_supported=True,
        rsl_rl_major=6,
        explicit_overrides=[
            {"runner_options": {"check_for_nan": True}},
            {"runner_options": {"algorithm": {"use_mixed_precision": False}}},
        ],
    )
    assert cfg_ovr.runner_options.check_for_nan is True
    assert cfg_ovr.runner_options.algorithm.use_cuda_graph is True
    assert cfg_ovr.runner_options.algorithm.use_mixed_precision is False
    assert len(changes_ovr) == 1

    # Custom algorithm subclass: leaves algorithm flags untouched, only disables NaN check
    cfg_custom = _make_cfg(class_name="CustomPPO")
    changes_custom = _apply_fast_training_flags(cfg_custom, cuda_available=True, bf16_supported=True, rsl_rl_major=6)
    assert cfg_custom.runner_options.check_for_nan is False
    assert cfg_custom.runner_options.algorithm.use_cuda_graph is False
    assert cfg_custom.runner_options.algorithm.use_mixed_precision is False
    assert len(changes_custom) == 1


def test_observation_phase_graph_term_fingerprint_tracks_scale_and_clip():
    class _FakeOpts:
        clip = (-10.0, 10.0)

    class _FakeTerm:
        def __init__(self) -> None:
            self._options = _FakeOpts()
            self._resolved_scale: float | torch.Tensor | None = None
            self.threshold = 1.0

        def configured_fingerprint(self, names: tuple[str, ...]) -> tuple:
            return tuple((n, getattr(self, n)) for n in names)

    term = _FakeTerm()
    fp0 = ObservationPhaseGraph._term_obs_fingerprint(term, ("threshold",))

    term._resolved_scale = 2.0
    fp1 = ObservationPhaseGraph._term_obs_fingerprint(term, ("threshold",))
    assert fp1 != fp0

    term._resolved_scale = torch.tensor([1.0, 2.0])
    fp2 = ObservationPhaseGraph._term_obs_fingerprint(term, ("threshold",))
    assert fp2 != fp1

    term._resolved_scale = torch.tensor([1.0, 2.0])  # new storage address
    fp3 = ObservationPhaseGraph._term_obs_fingerprint(term, ("threshold",))
    assert fp3 != fp2

    term._options.clip = (-5.0, 5.0)
    fp4 = ObservationPhaseGraph._term_obs_fingerprint(term, ("threshold",))
    assert fp4 != fp3


def test_motion_phase_graph_watches_frame_selection_and_outputs(tmp_path):
    from tests.support.motion import build_mimic_env, write_library

    env = build_mimic_env(write_library(tmp_path, [30, 40]))
    mm = env.motion_manager
    graph = object.__new__(MotionPhaseGraph)
    graph._motion_manager = mm
    term = mm._terms["default"]
    for owner, field in (
        (mm, "_timestamp"),
        (mm, "_frame_interval_s"),
        (mm._data["robot"], "dofs_pos"),
        (term, "_assigned_env_motion_selection"),
        (term, "_motion_buffer_start_time_s"),
    ):
        before = graph._current_input_addrs()
        setattr(owner, field, getattr(owner, field).clone())
        assert graph._current_input_addrs() != before, field


def test_masked_reset_log_filter_drops_zero_reset_entries():
    from eden.envs.wrappers.rsl_rl_env import MaskedResetLogFilterMixin

    logged_ep_extras: list = []

    class _FakeLogger:
        def __init__(self) -> None:
            self._pending_sums = [
                (torch.tensor([False, False]), torch.zeros(2)),
                (torch.tensor([True, False]), torch.ones(2)),
                (torch.tensor([False, False]), torch.zeros(2)),
            ]
            self.ep_extras = [{"r": 0.0}, {"r": 5.0}, {"r": 0.0}]

        def log(self, *args, **kwargs) -> None:
            logged_ep_extras.extend(self.ep_extras)

    class _BaseRunner:
        def __init__(self) -> None:
            self.logger = _FakeLogger()
            self.env = type("_Env", (), {"unwrapped": type("_U", (), {"_masked_reset": object()})()})()

    class _Runner(MaskedResetLogFilterMixin, _BaseRunner):
        pass

    runner = _Runner()
    runner.logger.log()
    assert logged_ep_extras == [{"r": 5.0}]


def test_flush_collider_detected_tracker_on_real_genesis_collider():
    from eden.entities.step_outputs import flush_collider_detected_tracker, validate_collider_detected_tracker
    from eden.options import BoxOptions, EnvOptions, PlaneOptions, SceneOptions
    from eden.utils.configs import EdenConfig
    from tests.support.envs import build_env

    # Missing private attributes fail loud at validation time.
    with pytest.raises(RuntimeError, match="validate_collider_detected_tracker"):
        validate_collider_detected_tracker(object())

    config = EdenConfig(
        env_options=EnvOptions(num_envs=4),
        scene_options=SceneOptions(
            plane=PlaneOptions(),
            box=BoxOptions(size=(0.1, 0.1, 0.1), default_root_pos=(0.0, 0.0, 0.05)),
        ),
    )
    env = build_env(config, reset=True)
    collider = env.rigid_solver.collider
    validate_collider_detected_tracker(collider)

    # Trigger collision detection across all envs so _is_all_detected is True.
    env.step()
    env.entities["box"].detect_collision()
    assert collider._is_all_detected is True

    # Branch 1: partial bool-mask pose write while _is_all_detected is True.
    mask_a = torch.tensor([True, False, True, False], device=env.device)
    env.entities["box"].set_pos(torch.tensor([[0.0, 0.0, 0.1], [0.0, 0.0, 0.1]], device=env.device), envs_idx=mask_a)
    flush_collider_detected_tracker(collider)
    assert collider._is_all_detected is False
    assert collider._is_all_contacts_valid is False
    assert collider._detected_contacts_cache == {}
    assert collider._detected_envs_mask is not None
    assert torch.equal(collider._detected_envs_mask, ~mask_a)

    # Branch 2: second partial bool-mask pose write while _detected_envs_mask is not None.
    mask_b = torch.tensor([False, True, False, False], device=env.device)
    env.entities["box"].set_pos(torch.tensor([[0.0, 0.0, 0.12]], device=env.device), envs_idx=mask_b)
    flush_collider_detected_tracker(collider)
    assert torch.equal(collider._detected_envs_mask, ~(mask_a | mask_b))

    # No-op when no changes are pending.
    flush_collider_detected_tracker(collider)
    assert torch.equal(collider._detected_envs_mask, ~(mask_a | mask_b))

    # Branch 3: full-batch pose write (record.envs is None) clears _detected_envs_mask.
    env.entities["box"].set_pos(torch.tensor([[0.0, 0.0, 0.15]] * 4, device=env.device))
    flush_collider_detected_tracker(collider)
    assert collider._is_all_detected is False
    assert collider._detected_envs_mask is None
