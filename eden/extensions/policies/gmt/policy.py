"""GMT whole-body motion-tracking policy."""

from __future__ import annotations
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from eden.extensions.policies.base import PolicyBase, PolicyOptions, POLICY_REGISTRY
from eden.utils.torch import load_torchscript_archive_state_dict
from eden.options.managers.observations import ObservationGroupOptions
from eden.options.robots.unitree_g1 import G1_UCSD_NO_WRIST_DOFS_NAME, G1Dofs29NoWristDof
from eden.terms import ObsTerm
from eden import actions, observations
from eden.extensions.policies.gmt.custom_terms.commands import GMTMotionLibCommand
from eden.extensions.policies.gmt.custom_terms.observations import dofs_vel_no_ankle_gmt
from eden.constants import ReferenceSource

if TYPE_CHECKING:
    from eden.envs.base import EnvBase
    from eden.options.managers.actions import ActionTermOptions
    from eden.options.managers.commands import CommandTermOptions


# GMT training default pose / PD gains for the 23-DOF G1 (from the GMT release).
GMT_DEFAULT_DOFS_POS: dict[str, float] = {
    "*_hip_pitch_joint": -0.2,
    "*_hip_roll_joint": 0.0,
    "*_hip_yaw_joint": 0.0,
    "*_knee_joint": 0.4,
    "*_ankle_pitch_joint": -0.2,
    "*_ankle_roll_joint": 0.0,
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "*_shoulder_pitch_joint": 0.0,
    "left_shoulder_roll_joint": 0.4,
    "*_shoulder_yaw_joint": 0.0,
    "*_elbow_joint": 1.2,
    "right_shoulder_roll_joint": -0.4,
}
GMT_DEFAULT_DOFS_KP: dict[str, float] = {
    "*_hip_pitch_joint": 100.0,
    "*_hip_roll_joint": 100.0,
    "*_hip_yaw_joint": 100.0,
    "*_knee_joint": 150.0,
    "*_ankle_pitch_joint": 40.0,
    "*_ankle_roll_joint": 40.0,
    "waist_yaw_joint": 150.0,
    "waist_roll_joint": 150.0,
    "waist_pitch_joint": 150.0,
    "*_shoulder_pitch_joint": 40.0,
    "*_shoulder_roll_joint": 40.0,
    "*_shoulder_yaw_joint": 40.0,
    "*_elbow_joint": 40.0,
}
GMT_DEFAULT_DOFS_KD: dict[str, float] = {
    "*_hip_pitch_joint": 2.0,
    "*_hip_roll_joint": 2.0,
    "*_hip_yaw_joint": 2.0,
    "*_knee_joint": 4.0,
    "*_ankle_pitch_joint": 2.0,
    "*_ankle_roll_joint": 2.0,
    "waist_yaw_joint": 4.0,
    "waist_roll_joint": 4.0,
    "waist_pitch_joint": 4.0,
    "*_shoulder_pitch_joint": 5.0,
    "*_shoulder_roll_joint": 5.0,
    "*_shoulder_yaw_joint": 5.0,
    "*_elbow_joint": 5.0,
}
# Per-joint armature + damping from GMT's vendored MJCF. waist_pitch has no armature
# in the MJCF (MuJoCo=0); matched to its waist siblings rather than Eden's 0.1 default.
GMT_DEFAULT_DOFS_ARMATURE: dict[str, float] = {
    "*_hip_pitch_joint": 0.0103,
    "*_hip_roll_joint": 0.0251,
    "*_hip_yaw_joint": 0.0103,
    "*_knee_joint": 0.0251,
    "*_ankle_pitch_joint": 0.003597,
    "*_ankle_roll_joint": 0.003597,
    "waist_yaw_joint": 0.0103,
    "waist_roll_joint": 0.0103,
    "waist_pitch_joint": 0.0103,
    "*_shoulder_pitch_joint": 0.003597,
    "*_shoulder_roll_joint": 0.003597,
    "*_shoulder_yaw_joint": 0.003597,
    "*_elbow_joint": 0.003597,
}
GMT_DEFAULT_DOFS_DAMPING: dict[str, float] = {"*_joint": 2.0}


def gmt_g1_robot(**overrides: Any) -> G1Dofs29NoWristDof:
    """Build a ``G1Dofs29NoWristDof`` (GMT's 3-DOF-waist / no-wrist robot) matching GMT's training setup.

    Adds GMT's pose/gain/armature/damping overrides. Not reproduced (need GMT's
    vendored XML): ``frictionloss=0.2`` and a ~1.036 kg ``head_link``. For exact
    fidelity pass ``file=<GMT g1.xml>``.
    """
    return G1Dofs29NoWristDof(
        default_dofs_pos=GMT_DEFAULT_DOFS_POS,
        default_dofs_kp=GMT_DEFAULT_DOFS_KP,
        default_dofs_kd=GMT_DEFAULT_DOFS_KD,
        default_dofs_armature=GMT_DEFAULT_DOFS_ARMATURE,
        default_dofs_damping=GMT_DEFAULT_DOFS_DAMPING,
        **overrides,
    )


class _GMTConvEncoder(nn.Module):
    """20-frame temporal 1D-CNN encoder used by GMT's ``history_encoder`` and ``motion_encoder``."""

    def __init__(self, in_dim: int, hid_dim: int, conv1_ch: int, conv2_ch: int, out_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.SiLU())
        self.conv_layers = nn.Sequential(
            nn.Conv1d(hid_dim, conv1_ch, kernel_size=6, stride=2),
            nn.SiLU(),
            nn.Conv1d(conv1_ch, conv2_ch, kernel_size=4, stride=2),
            nn.SiLU(),
            nn.Flatten(1),
        )
        self.linear_output = nn.Linear(conv2_ch * 3, out_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        batch = obs.shape[0]
        h = self.encoder(obs.reshape(batch * 20, -1)).reshape(batch, 20, -1).permute(0, 2, 1)
        return self.linear_output(self.conv_layers(h))


class _GMTNormalizer(nn.Module):
    """Frozen observation normalizer matching ``gmt_g1_23dofs.pt``'s ``normalizer``."""

    _count: torch.Tensor
    _mean: torch.Tensor
    _std: torch.Tensor

    def __init__(self, dim: int = 2154) -> None:
        super().__init__()
        self.register_buffer("_count", torch.zeros(1, dtype=torch.int64))
        self.register_buffer("_mean", torch.zeros(dim))
        self.register_buffer("_std", torch.ones(dim))


class _GMTPolicyNet(nn.Module):
    """Pure-PyTorch reconstruction of ``gmt_g1_23dofs.pt`` (``HardwareRefNN``)."""

    def __init__(self) -> None:
        super().__init__()
        self.history_encoder = _GMTConvEncoder(74, 30, 20, 10, 64)
        self.motion_encoder = _GMTConvEncoder(30, 60, 40, 20, 128)
        self.actor_backbone = nn.Sequential(
            nn.Linear(296, 1024),
            nn.SiLU(),
            nn.Linear(1024, 1024),
            nn.SiLU(),
            nn.Linear(1024, 512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 23),
        )
        self.normalizer = _GMTNormalizer(2154)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs = ((obs - self.normalizer._mean) / (self.normalizer._std + 1e-4)).to(torch.float32)
        obs_mimic = obs[:, :600]
        obs_mimic_single = obs_mimic[:, :30]
        obs_prop = obs[:, 600:674]
        obs_hist = obs[:, 674:]
        hist_latent = self.history_encoder(obs_hist)
        motion_latent = self.motion_encoder(obs_mimic)
        return self.actor_backbone(torch.cat([obs_prop, obs_mimic_single, motion_latent, hist_latent], dim=1))


def _load_gmt_policy(checkpoint_path: str, device: torch.device | str) -> _GMTPolicyNet:
    model = _GMTPolicyNet()
    model.load_state_dict(load_torchscript_archive_state_dict(checkpoint_path, map_location=device), strict=True)
    return model.to(device).eval()


@POLICY_REGISTRY.register()
class GMTPolicy(PolicyBase):
    """
    GMT: General Motion Tracking for Humanoid Whole-Body Control.

    NOTE
    ----
    This policy only supports 23 dofs G1 robot.
    """

    # step() reads the observation dict the env publishes, so this policy owns the deploy env.
    reads_env_observations = True

    checkpoint_path: str = "gmt_g1_23dofs.pt"
    # ``str | None`` like every sibling: pointing ``checkpoint_path`` at local weights
    # means clearing the pinned hash, or ``_verify_md5`` rejects them.
    md5_hash: str | None = "eb4cfef3de37d27c3b7eae0ac7baa8bf"

    def __init__(self, env: EnvBase, options: PolicyOptions):
        super().__init__(env, options)

        self._policy = _load_gmt_policy(self.checkpoint_path, env.device)

    @classmethod
    def robot_options(cls) -> G1Dofs29NoWristDof:
        """Return a ``G1Dofs29NoWristDof`` matching GMT's training pose / gains / armature / damping."""
        return gmt_g1_robot()

    @classmethod
    def env_options(cls) -> dict[str, Any]:
        return dict(
            sim_dt=0.001,
            decimation=20,
        )

    @classmethod
    def action_options(cls, entity_name: str = "robot") -> dict[str, ActionTermOptions]:
        return dict(
            dofs_pos_controller=actions.ImplicitPDController.configure(
                reference_source=ReferenceSource.DEFAULT,
                scale=0.5,
                entity_name=entity_name,
                # NOTE: only 23 dofs are used for the GMT
                dofs_name=list(G1_UCSD_NO_WRIST_DOFS_NAME),
            ),
        )

    @classmethod
    def command_options(cls, motion_file: str, debug_vis: bool = False) -> dict[str, CommandTermOptions]:
        return dict(
            motion=GMTMotionLibCommand.configure(
                resampling_time_range=(60.0, 60.0),
                debug_vis=debug_vis,
                motion_file=motion_file,
            )
        )

    @classmethod
    def observation_options(cls, entity_name: str = "robot") -> dict[str, ObservationGroupOptions]:
        return dict(
            mimic_obs=ObservationGroupOptions(
                command=ObsTerm.configure(
                    func=observations.generated_commands,
                    params={"command_name": "motion"},
                ),
            ),
            obs_prop=ObservationGroupOptions(
                concatenate_terms=True,
                history_length=21,
                flatten_history_dim=True,
                backfill=False,
                ang_vel=ObsTerm.configure(
                    func=observations.base_ang_vel,
                    scale=0.25,
                    params={"entity_name": entity_name, "frame": "body"},
                ),
                rpy=ObsTerm.configure(
                    func=observations.base_rpy,
                    # NOTE: only roll and pitch are used for the GMT
                    params={"entity_name": entity_name, "terms_idx": [0, 1]},
                ),
                dofs_pos=observations.DofsPos.configure(scale=1.0, entity_name=entity_name, offset_from_default=True),
                dofs_vel=ObsTerm.configure(
                    func=dofs_vel_no_ankle_gmt,
                    scale=0.05,
                    params={"entity_name": entity_name},
                ),
                last_action=ObsTerm.configure(
                    func=observations.last_action,
                    scale=1.0,
                    params={"action_name": "dofs_pos_controller"},
                ),
                terms_order=["ang_vel", "rpy", "dofs_pos", "dofs_vel", "last_action"],
            ),
        )

    def step(self, obs: dict[str, torch.Tensor | dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """Get action from policy."""
        with torch.no_grad():
            obs_prop = obs["obs_prop"][..., -74:]
            obs_hist = obs["obs_prop"][..., :-74]
            raw_action = self._policy(torch.cat([obs["mimic_obs"], obs_prop, obs_hist], dim=1))
            raw_action = torch.clamp(raw_action, -10, 10)
        return dict(dofs_pos_controller=raw_action)
