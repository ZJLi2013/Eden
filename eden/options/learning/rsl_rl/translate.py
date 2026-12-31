"""Runner-dict preparation and version checks for ``rsl-rl-lib >= 6.1``.

Typical usage::

    from eden.options.learning.rsl_rl.translate import translate_runner_dict

    runner_dict = translate_runner_dict(config.runner_options.dict())
    runner = OnPolicyRunner(env, runner_dict, ...)
"""

from __future__ import annotations

import copy
import functools
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from packaging.version import InvalidVersion, Version

_EDEN_PPO_CLASS_NAME = "eden.learning.wrappers.rsl_rl.ppo.ppo:PPO"

#: The oldest ``rsl-rl-lib`` release Eden supports.
MIN_RSL_RL_VERSION: tuple[int, ...] = (6, 1)


# ---------------------------------------------------------------------------
# Version detection
# ---------------------------------------------------------------------------


def detect_rsl_rl_major_version() -> int:
    """Return the major version of the installed ``rsl-rl-lib`` package.

    Falls back to ``0`` if the package metadata is unavailable.
    """
    return detect_rsl_rl_version()[0]


@functools.lru_cache(maxsize=1)
def _installed_version() -> Version | None:
    """Keep prerelease and development suffixes for minimum-version checks."""
    try:
        return Version(version("rsl-rl-lib"))
    except (PackageNotFoundError, InvalidVersion):
        return None


def detect_rsl_rl_version() -> tuple[int, ...]:
    """Return the installed ``rsl-rl-lib`` release as a tuple (e.g. ``(6, 1, 0)``).

    Falls back to ``(0,)`` if the package metadata is unavailable.
    """
    installed = _installed_version()
    return installed.release if installed is not None else (0,)


def require_rsl_rl_version(minimum: tuple[int, ...], module: str, needs: str) -> None:
    """Raise an ``ImportError`` that names the upgrade when the installed ``rsl-rl-lib`` is older than ``minimum``.

    Parameters
    ----------
    minimum : tuple[int, ...]
        The oldest release the module runs on.
    module : str
        The module's dotted name, for the message.
    needs : str
        What it uses that older releases lack, for the message.
    """
    installed = _installed_version()
    wanted = ".".join(map(str, minimum))
    if installed is None or installed < Version(wanted):
        raise ImportError(
            f"{module} needs rsl-rl-lib >= {wanted} ({needs}); the installed version is "
            f"{installed if installed is not None else 'unknown'}. Upgrade with `uv pip install 'rsl-rl-lib>={wanted}'`."
        )


def translate_runner_dict(runner_dict: dict, algorithm: Any = None) -> dict:
    """Prepare *runner_dict* for ``rsl-rl-lib >= 6.1``.

    Validates that the installed ``rsl-rl-lib`` satisfies :data:`MIN_RSL_RL_VERSION`, routes
    ``algorithm.use_cuda_graph=True`` to Eden's CUDA-graphed PPO, and runs any optional
    ``algorithm.adapt_runner_dict(runner_dict, major)`` hook.

    Parameters
    ----------
    runner_dict : dict
        A runner configuration dict (separate ``actor`` / ``critic`` with ``distribution_cfg``).
        **Not modified in-place** — a deep copy is returned.
    algorithm : ConfigurableOptions, optional
        The runner's algorithm options. When they define ``adapt_runner_dict(runner_dict, major)``,
        it runs on the copied dict.

    Returns
    -------
    dict
        A runner dict ready for ``rsl-rl-lib >= 6.1``.
    """
    installed = _installed_version()
    wanted = ".".join(map(str, MIN_RSL_RL_VERSION))
    if installed is None or installed < Version(wanted):
        if installed is None:
            found = "Could not determine the installed rsl-rl-lib version (package metadata missing)"
        else:
            found = f"Detected rsl-rl-lib {installed}, which Eden does not support"
        raise ValueError(
            f"{found}: Eden requires rsl-rl-lib >= {wanted}. Fix: `uv pip install 'rsl-rl-lib>={wanted}'`."
        )

    raw_alg = runner_dict.get("algorithm")
    use_cuda_graph = bool(raw_alg.get("use_cuda_graph", False)) if isinstance(raw_alg, dict) else False
    if use_cuda_graph and isinstance(raw_alg, dict):
        raw_class = raw_alg.get("class_name", "PPO")
        if raw_class not in ("PPO", _EDEN_PPO_CLASS_NAME):
            raise ValueError(
                f"algorithm.use_cuda_graph=True is only supported for PPO (class_name='PPO'), got {raw_class!r}. "
                "Leave use_cuda_graph=False for custom algorithm subclasses."
            )

    out = copy.deepcopy(runner_dict)
    alg = out.get("algorithm")
    if isinstance(alg, dict):
        if use_cuda_graph:
            alg["class_name"] = _EDEN_PPO_CLASS_NAME
        elif alg.get("class_name") != _EDEN_PPO_CLASS_NAME:
            alg.pop("use_cuda_graph", None)

    adapt = getattr(algorithm, "adapt_runner_dict", None)  # an optional hook, not a required field
    return adapt(out, installed.major) if adapt is not None else out
