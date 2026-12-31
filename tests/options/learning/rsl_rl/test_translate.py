"""``eden.options.learning.rsl_rl.translate``: runner-dict preparation and version checks for ``rsl-rl-lib >= 6.1``."""

from __future__ import annotations

import copy
import types
from importlib.metadata import PackageNotFoundError, version

import pytest
from packaging.version import Version

from eden.options.learning.rsl_rl import translate
from eden.options.learning.rsl_rl.translate import (
    MIN_RSL_RL_VERSION,
    detect_rsl_rl_major_version,
    detect_rsl_rl_version,
    require_rsl_rl_version,
    translate_runner_dict,
)


def _runner_dict() -> dict:
    return {
        "seed": 7100,
        "device": "cuda:0",
        "num_steps_per_env": 24,
        "max_iterations": 100,
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "clip_actions": None,
        "save_interval": 50,
        "check_for_nan": True,
        "torch_compile_mode": None,
        "experiment_name": "test",
        "run_name": "",
        "logger": "tensorboard",
        "class_name": "OnPolicyRunner",
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [256, 128],
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "log"},
        },
        "critic": {"class_name": "MLPModel", "hidden_dims": [512, 256], "activation": "elu", "obs_normalization": True},
        "algorithm": {
            "class_name": "PPO",
            "learning_rate": 1e-3,
            "share_cnn_encoders": False,
            "use_mixed_precision": False,
            "use_cuda_graph": False,
            "rnd_cfg": None,
            "symmetry_cfg": None,
        },
    }


def test_translation_deep_copies_its_input_and_preserves_runner_fields():
    runner = _runner_dict() | {"keep_last_checkpoints": 1, "torch_compile_mode": "default"}
    original = copy.deepcopy(runner)

    out = translate_runner_dict(runner)

    assert runner == original
    assert out["keep_last_checkpoints"] == 1
    assert out["torch_compile_mode"] == "default"
    assert out["actor"]["distribution_cfg"] == original["actor"]["distribution_cfg"]
    assert "use_cuda_graph" not in out["algorithm"]


def test_translation_runs_the_algorithms_optional_adapt_runner_dict_hook():
    seen: list[tuple[dict, int]] = []

    def adapt(runner_dict: dict, major: int) -> dict:
        seen.append((runner_dict, major))
        runner_dict["custom_flag"] = True
        return runner_dict

    out = translate_runner_dict(_runner_dict(), algorithm=types.SimpleNamespace(adapt_runner_dict=adapt))

    assert out["custom_flag"] is True
    assert len(seen) == 1 and seen[0][1] == detect_rsl_rl_major_version()


@pytest.fixture
def installed_version(monkeypatch):
    def set_version(value):
        def metadata_version(name):
            assert name == "rsl-rl-lib"
            if value is None:
                raise PackageNotFoundError(name)
            return value

        monkeypatch.setattr(translate, "version", metadata_version)
        translate._installed_version.cache_clear()

    yield set_version
    translate._installed_version.cache_clear()


@pytest.mark.parametrize("old_version", ["3.3.0", "4.0.1", "5.5.2", "6.0.0", "6.1.0rc1", "6.1.dev0"])
def test_translation_refuses_rsl_rl_below_minimum_with_upgrade_fix(installed_version, old_version):
    installed_version(old_version)
    assert detect_rsl_rl_major_version() == Version(old_version).major
    with pytest.raises(
        ValueError,
        match=r"Eden requires rsl-rl-lib >= 6\.1\. Fix: `uv pip install 'rsl-rl-lib>=6\.1'`\.",
    ) as exc:
        translate_runner_dict(_runner_dict())
    assert old_version in str(exc.value)
    with pytest.raises(ImportError):
        require_rsl_rl_version(MIN_RSL_RL_VERSION, "my.module", "foo")


@pytest.mark.parametrize("supported", ["6.1", "6.1.0", "6.1.0+local", "6.1.post1"])
def test_translation_accepts_the_minimum_release_and_its_builds(installed_version, supported):
    installed_version(supported)
    translate_runner_dict(_runner_dict())
    require_rsl_rl_version((6, 1, 0), "my.module", "foo")


def test_translation_names_missing_metadata_when_version_is_unknown(installed_version):
    installed_version(None)
    with pytest.raises(
        ValueError,
        match=r"package metadata missing.*Eden requires rsl-rl-lib >= 6\.1",
    ):
        translate_runner_dict(_runner_dict())


def test_a_module_needing_a_newer_rsl_rl_names_the_upgrade_not_a_missing_name(installed_version):
    installed_version("6.0.0")
    with pytest.raises(
        ImportError,
        match=r"^my\.module needs rsl-rl-lib >= 6\.1 \(foo\); the installed version is 6\.0\.0\. "
        r"Upgrade with `uv pip install 'rsl-rl-lib>=6\.1'`\.$",
    ):
        require_rsl_rl_version((6, 1), "my.module", "foo")
    require_rsl_rl_version((6, 0), "my.module", "foo")  # new enough: no error


def test_the_installed_rsl_rl_version_is_a_comparable_release_tuple():
    release = detect_rsl_rl_version()
    assert release >= MIN_RSL_RL_VERSION
    assert release[0] == detect_rsl_rl_major_version()
    assert release == Version(version("rsl-rl-lib")).release
