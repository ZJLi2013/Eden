"""Serve RLinf's RoboLab π0.5 (``pi05_droid_robolab``) over the OpenPI websocket protocol for Eden's ``PiPolicy``.

The checkpoint ``RLinf/RLinf-Pi05-RoboLab-droid-jointpos`` is loaded the way RLinf's own RoboLab evaluation loads it
(``evaluations/robolab/robolab_pi05_droid_jointpos.yaml``), so its normalisation and joint-position output transforms
are RLinf's. Requests carry RoboLab's ``Pi0DroidJointposClient`` keys; they are repacked into RLinf's env-obs batch.

Usage (in a container with RLinf's openpi venv and an RLinf checkout)::

    PYTHONPATH=/path/to/RLinf python tools/robolab_pi05_server.py \
        --model-path /data/models/RLinf-Pi05-RoboLab-droid-jointpos --port 8000
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib

import numpy as np
import torch


def model_cfg(model_path: str):
    from omegaconf import OmegaConf

    return OmegaConf.create(
        {
            "model_path": model_path,
            "model_type": "openpi",
            "action_dim": 8,
            "num_action_chunks": 15,
            "num_steps": 10,
            "add_value_head": False,
            "precision": "bf16",
            "openpi": {
                "task": "eval",
                "config_name": "pi05_droid_robolab",
                "num_images_in_input": 2,
                "action_chunk": 15,
                "action_env_dim": 8,
                "num_steps": 10,
                "model_action_dim": 32,
                "paligemma_variant": "gemma_2b",
                "action_expert_variant": "gemma_300m",
                "max_token_len": 200,
                "pytorch_numerics": True,
                "eval_batch_size": 1,
                "eval_seed": 0,
                "sample_compile": False,
                "torch_compile": False,
            },
        }
    )


class RobolabPi05:
    def __init__(self, model_path: str):
        from rlinf.models.embodiment.openpi import get_model

        self.model = get_model(model_cfg(model_path)).to("cuda").eval()
        norm = pathlib.Path(model_path) / "assets" / "droid" / "norm_stats.json"
        self.metadata = {
            "config_name": self.model.config_name,
            "norm_stats": str(norm) if norm.is_file() else None,
            "action_horizon": 15,
        }
        logging.info("loaded %s", json.dumps(self.metadata))

    def infer(self, obs: dict) -> dict:
        state = np.concatenate([obs["observation/joint_position"], obs["observation/gripper_position"]])
        env_obs = {
            "main_images": torch.from_numpy(np.asarray(obs["observation/exterior_image_1_left"]))[None],
            "wrist_images": torch.from_numpy(np.asarray(obs["observation/wrist_image_left"]))[None],
            "states": torch.from_numpy(state.astype(np.float32))[None],
            "task_descriptions": [obs["prompt"]],
        }
        with torch.no_grad():
            actions, _ = self.model.predict_action_batch(env_obs, mode="eval")
        return {"actions": actions[0].float().cpu().numpy()}

    def reset(self) -> None:
        pass


def main() -> None:
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    policy = RobolabPi05(args.model_path)
    WebsocketPolicyServer(policy, host="0.0.0.0", port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()
