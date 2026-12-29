"""Tests of the newton-neural checkpoint reader and the closed settings checks of NeDO deformable and NeDO rigid."""

import math
from pathlib import Path

import pytest
import torch

from eden.engine.solvers.nedo.checkpoint import (
    RIGID_WEIGHTS,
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


def test_refuses_an_optimizer_the_port_does_not_have(deformable_weights):
    with pytest.raises(ValueError, match=r"model='NeDOCloth': the NeDO port loads the networks of \['NeDODeformable'"):
        load_nedo_checkpoint(deformable_weights, model="NeDOCloth")


# ----------------------------------------------------------------------------------------------------------------
# NeDO rigid
# ----------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def rigid_weights() -> Path:
    return Path(fetch_nedo_weights(RIGID_WEIGHTS))


def test_loads_the_rigid_checkpoint(rigid_weights):
    """The PR's ``test_packaged_checkpoints_load`` for the rigid file."""
    checkpoint = load_nedo_checkpoint(rigid_weights, model="NeDORigid")
    assert checkpoint.model == "NeDORigid"
    assert checkpoint.settings == {
        "input_size": 42,
        "width": 192,
        "vector_size": 6,
        "scale_size": 2,
        "depth": 1,
        "initial_scale": 1.0e-4,
        "history_window": 3,
        "initial_rotational_scale": 1.0e-4,
        "scale_carry_ratio": 1.0e8,
        "scale_response": "log_reciprocal",
    }
    assert checkpoint.metadata == {
        "source": "a7-uniform-dt",
        "training_step": 1000025,
        "scale_by": "world",
        "history_at_step_start": "carry",
        "initialization": "mixed",
        "skipped_training_steps": 25,
    }
    assert sum(value.numel() for value in checkpoint.state.values()) == 455048
    shapes = {name: tuple(value.shape) for name, value in checkpoint.state.items()}
    assert shapes == expected_state_shapes(checkpoint.settings)
    assert checkpoint.initial_log_scale == [math.log(1.0e-4), math.log(1.0e-4)]
    lower, upper = checkpoint.carry_log_scale_bounds
    assert lower == pytest.approx([math.log(1.0e-12)] * 2) and upper == pytest.approx([math.log(1.0e4)] * 2)
    assert load_nedo_checkpoint(fetch_nedo_weights()).carry_log_scale_bounds is None


# The PR's rigid refusals (tests/test_nedo.py:300-320) with the patterns of its test made precise, then the port's own.
@pytest.mark.parametrize(
    ("key", "value", "pattern"),
    [
        ("input_size", 18, "input_size = 18; a rigid network with a history window of 3 has 42 inputs"),
        ("scale_carry_ratio", 0.5, "scale_carry_ratio = 0.5; it must be a number of at least 1"),
        ("initial_rotational_scale", 0.0, "initial_rotational_scale = 0.0; it must be a positive number"),
        ("scale_size", 6, "network setting scale_size = 6; this optimizer supports"),
        ("scale_response", "linear", "network setting scale_response = 'linear'"),
        ("width", 96, "network setting width = 96"),
        ("vector_size", 3, "network setting vector_size = 3"),
        ("depth", 2, "network setting depth = 2"),
        ("history_window", 0, "history_window = 0; it must be a positive integer"),
        ("history_window", 3.0, "history_window = 3.0; it must be a positive integer"),
        ("history_window", 2, "input_size = 42; a rigid network with a history window of 2 has 30 inputs"),
        ("initial_rotational_scale", None, "initial_rotational_scale = None; it must be a positive number"),
        ("initial_rotational_scale", math.inf, "initial_rotational_scale = inf; it must be a positive number"),
        ("scale_carry_ratio", None, "scale_carry_ratio = None; it must be a number of at least 1"),
        ("scale_carry_ratio", math.nan, "scale_carry_ratio = nan; it must be a number of at least 1"),
        ("initial_scale", -1.0e-4, "initial_scale = -0.0001; it must be a positive number"),
    ],
)
def test_refuses_each_unsupported_rigid_setting(rigid_weights, tmp_path, key, value, pattern):
    manifest, state = read_checkpoint(rigid_weights)
    path = _write(tmp_path / "changed.pt", {**manifest, "settings": {**manifest["settings"], key: value}}, state)
    with pytest.raises(ValueError, match=pattern) as raised:
        load_nedo_checkpoint(path, model="NeDORigid")
    assert "\nFix: " in str(raised.value)


def test_loads_a_rigid_checkpoint_with_the_original_response(rigid_weights, tmp_path):
    """The PR's rigid optimizer supports both responses (``_src/nedo/rigid.py:35-41``)."""
    manifest, state = read_checkpoint(rigid_weights)
    settings = {**manifest["settings"], "scale_response": "original", "history_window": 1, "input_size": 18}
    state = {**state, "input_encoder.0.weight": state["input_encoder.0.weight"][:, :18].contiguous()}
    path = _write(tmp_path / "original.pt", {**manifest, "settings": settings}, state)
    assert load_nedo_checkpoint(path, model="NeDORigid").settings["scale_response"] == "original"


def test_each_optimizer_refuses_the_other_ones_weights(deformable_weights, rigid_weights):
    with pytest.raises(ValueError, match="holds the weights of NeDODeformable, and NeDORigid was asked to load it"):
        load_nedo_checkpoint(deformable_weights, model="NeDORigid")
    with pytest.raises(ValueError, match="holds the weights of NeDORigid, and NeDODeformable was asked to load it"):
        load_nedo_checkpoint(rigid_weights)


def test_refuses_a_rigid_file_of_an_unknown_optimizer(rigid_weights, tmp_path):
    manifest, state = read_checkpoint(rigid_weights)
    path = _write(tmp_path / "changed.pt", {**manifest, "model": "SolverNeDO"}, state)
    with pytest.raises(ValueError, match="unknown NeuralDynamicsOptimizer 'SolverNeDO'"):
        load_nedo_checkpoint(path, model="NeDORigid")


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


def test_rejects_bool_format_infinite_initial_scale_and_float_input_size(deformable_weights, tmp_path):
    manifest, state = read_checkpoint(deformable_weights)
    bad_fmt = {**manifest, "format": True}
    with pytest.raises(ValueError, match="integer 'format'"):
        load_nedo_checkpoint(_write(tmp_path / "bool_fmt.pt", bad_fmt, state))

    inf_scale = {**manifest, "settings": {**manifest["settings"], "initial_scale": float("inf")}}
    with pytest.raises(ValueError, match="initial_scale"):
        load_nedo_checkpoint(_write(tmp_path / "inf_scale.pt", inf_scale, state))

    rigid_manifest = {
        **manifest,
        "model": "NeDORigid",
        "settings": {
            **manifest["settings"],
            "input_size": 42.0,
            "vector_size": 6,
            "scale_size": 2,
            "width": 192,
            "scale_response": "log_reciprocal",
            "history_window": 3,
            "initial_rotational_scale": 1.0e-3,
            "scale_carry_ratio": 1.0,
        },
    }
    with pytest.raises(ValueError, match="input_size"):
        load_nedo_checkpoint(_write(tmp_path / "float_inputs.pt", rigid_manifest, state), model="NeDORigid")
