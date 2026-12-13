"""Tests of the newton-neural checkpoint reader and the closed settings check of NeDO deformable."""

import math
from pathlib import Path

import pytest
import torch

from eden.engine.solvers.nedo.checkpoint import (
    expected_state_shapes,
    fetch_nedo_weights,
    load_nedo_checkpoint,
    read_checkpoint,
)


@pytest.fixture(scope="module")
def deformable_weights() -> Path:
    return Path(fetch_nedo_weights())


def _write(path: Path, manifest: dict, state: dict) -> Path:
    torch.save({"manifest": manifest, "state": state}, path)
    return path


def test_loads_the_deformable_checkpoint(deformable_weights):
    checkpoint = load_nedo_checkpoint(deformable_weights)
    assert checkpoint.model == "NeDODeformable"
    assert checkpoint.settings == {
        "input_size": 9,
        "width": 96,
        "vector_size": 3,
        "scale_size": 1,
        "depth": 1,
        "initial_scale": 1.0e-4,
        "history_window": 1,
        "initial_rotational_scale": None,
        "scale_carry_ratio": None,
        "scale_response": "original",
    }
    assert checkpoint.metadata["source"] == "particle_local_iso_500k"
    assert checkpoint.metadata["training_step"] == 500000
    assert checkpoint.initial_log_scale == [math.log(1.0e-4)]
    shapes = {name: tuple(value.shape) for name, value in checkpoint.state.items()}
    assert shapes == expected_state_shapes(checkpoint.settings)
    assert all(value.dtype == torch.float32 and value.device.type == "cpu" for value in checkpoint.state.values())


# The PR's refusals (tests/test_nedo.py:287-320) and the patterns its test matches, then the port's own.
@pytest.mark.parametrize(
    ("key", "value", "pattern"),
    [
        ("scale_carry_ratio", 10.0, "network setting scale_carry_ratio = 10.0; this optimizer supports"),
        ("scale_response", "log_reciprocal", "network setting scale_response = 'log_reciprocal'"),
        ("width", 97, "network setting width = 97"),
        ("neighbours", 2, r"differ from the arguments of NeDONetwork in \['neighbours'\]"),
        ("input_size", 18, "network setting input_size = 18"),
        ("vector_size", 6, "network setting vector_size = 6"),
        ("scale_size", 2, "network setting scale_size = 2"),
        ("depth", 2, "network setting depth = 2"),
        ("history_window", 3, "network setting history_window = 3"),
        ("initial_rotational_scale", 0.01, "network setting initial_rotational_scale = 0.01"),
        ("width", 96.0, "network setting width = 96.0"),  # compared by type as well
        ("initial_scale", 0.0, "initial_scale = 0.0; it must be a positive number"),
        ("initial_scale", 1, "initial_scale = 1; it must be a positive number"),
    ],
)
def test_refuses_each_unsupported_setting(deformable_weights, tmp_path, key, value, pattern):
    manifest, state = read_checkpoint(deformable_weights)
    path = _write(tmp_path / "changed.pt", {**manifest, "settings": {**manifest["settings"], key: value}}, state)
    with pytest.raises(ValueError, match=pattern) as raised:
        load_nedo_checkpoint(path)
    assert "\nFix: " in str(raised.value)


def test_refuses_a_missing_setting(deformable_weights, tmp_path):
    manifest, state = read_checkpoint(deformable_weights)
    settings = {key: value for key, value in manifest["settings"].items() if key != "scale_response"}
    path = _write(tmp_path / "changed.pt", {**manifest, "settings": settings}, state)
    with pytest.raises(ValueError, match=r"differ from the arguments of NeDONetwork in \['scale_response'\]"):
        load_nedo_checkpoint(path)


@pytest.mark.parametrize(
    ("model", "pattern"),
    [
        ("NeDORigid", "holds the weights of NeDORigid, and NeDODeformable was asked to load it"),
        ("SolverNeDO", "unknown NeuralDynamicsOptimizer 'SolverNeDO'. The registered ones are"),
    ],
)
def test_refuses_the_weights_of_another_model(deformable_weights, tmp_path, model, pattern):
    manifest, state = read_checkpoint(deformable_weights)
    path = _write(tmp_path / "changed.pt", {**manifest, "model": model}, state)
    with pytest.raises(ValueError, match=pattern):
        load_nedo_checkpoint(path)


def test_refuses_the_rigid_optimizer_until_stage_3(deformable_weights):
    with pytest.raises(ValueError, match="model='NeDORigid': the NeDO port loads the networks of"):
        load_nedo_checkpoint(deformable_weights, model="NeDORigid")


def test_refuses_another_format_and_files_that_are_no_checkpoint(deformable_weights, tmp_path):
    manifest, state = read_checkpoint(deformable_weights)
    with pytest.raises(ValueError, match="has checkpoint format 2, written by newton_neural"):
        load_nedo_checkpoint(_write(tmp_path / "format.pt", {**manifest, "format": 2}, state))
    with pytest.raises(ValueError, match="is not a newton_neural checkpoint: its manifest has no integer 'format'"):
        load_nedo_checkpoint(_write(tmp_path / "noformat.pt", {"model": "NeDODeformable"}, state))
    torch.save({"network": state}, tmp_path / "training.pt")
    with pytest.raises(ValueError, match=r"is not a newton_neural checkpoint: it holds \['network'\]"):
        load_nedo_checkpoint(tmp_path / "training.pt")
    with pytest.raises(FileNotFoundError, match="No NeDO checkpoint at"):
        load_nedo_checkpoint(tmp_path / "missing.pt")


def test_refuses_a_state_that_does_not_match_the_settings(deformable_weights, tmp_path):
    manifest, state = read_checkpoint(deformable_weights)
    missing = {name: value for name, value in state.items() if name != "output_norm.bias"}
    with pytest.raises(ValueError, match=r"Missing parameters: \['output_norm.bias'\]; unexpected parameters: \[\]"):
        load_nedo_checkpoint(_write(tmp_path / "missing.pt", manifest, missing))
    resized = {**state, "scale_head.2.weight": torch.zeros(2, 96)}
    with pytest.raises(ValueError, match=r"parameter 'scale_head.2.weight' is torch.float32 of shape \(2, 96\)"):
        load_nedo_checkpoint(_write(tmp_path / "resized.pt", manifest, resized))
    halved = {**state, "input_encoder.0.weight": state["input_encoder.0.weight"].half()}
    with pytest.raises(ValueError, match="parameter 'input_encoder.0.weight' is torch.float16"):
        load_nedo_checkpoint(_write(tmp_path / "halved.pt", manifest, halved))
