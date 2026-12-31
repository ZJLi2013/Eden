"""Reading NeDO network checkpoints in the newton-neural format, with the closed settings check of the optimizer.

A newton-neural checkpoint (``newton_neural/_src/core/checkpoint.py`` of PR 8) is one ``torch.save`` of
``{"manifest": dict, "state": state_dict}``. The manifest holds ``format`` (1), ``library`` and ``newton`` (the versions
that wrote it), ``model`` (the optimizer class the weights belong to), ``settings`` (the ten constructor arguments of
``NeDONetwork``) and ``metadata`` (the training's provenance). Every file is read with ``torch.load(weights_only=True)``,
so a checkpoint can hold tensors and plain data only.

The settings check is closed, as ``_check_settings`` of the two optimizers is in the PR
(``_src/nedo/deformable.py:31-41``, ``_src/nedo/rigid.py:85-100`` and ``_check_closed_settings`` in
``_src/nedo/rigid.py:230-253``): the keys must be exactly the ten arguments, every setting listed in
:data:`SUPPORTED_SETTINGS` must equal a supported value in type and value, and ``initial_scale`` must be a positive
float. ``NeDORigid`` checks four more settings on their own, as the PR does: the history window is a positive int ``w``,
``input_size`` is ``6 + 12 w``, ``initial_rotational_scale`` is a positive finite float and ``scale_carry_ratio`` a
finite float of at least 1. A checkpoint outside the list is refused; nothing falls back to a default. The first line of
each message is the PR's, so the PR's checkpoint tests (``tests/test_nedo.py:287-320``) match the same patterns here.

The two optimizers' networks:

- ``NeDODeformable``: input 9 or 22, width 96, vector 3, scale 1, depth 1, history window 1 or 3, ``"original"`` response.
- ``NeDORigid``: width 192, vector 6, scale 2, depth 1, either response. PR 8's file has history window 3 (input 42),
  start scales 1e-4 m and 1e-4 rad, carry ratio 1e8 and ``"log_reciprocal"``.

The original PR 8 weight files are mirrored on the Hub dataset ``Kashu7100/eden_policies`` under ``nedo/``
(:data:`DEFORMABLE_WEIGHTS`, :data:`RIGID_WEIGHTS`). :func:`fetch_nedo_weights` turns that repo path into a local file,
downloading it into the policies cache on first use.

Use::

    checkpoint = load_nedo_checkpoint(fetch_nedo_weights())   # NedoCheckpoint: settings, metadata, CPU state dict
    rigid = load_nedo_checkpoint(fetch_nedo_weights(RIGID_WEIGHTS), model="NeDORigid")
"""

import dataclasses
import math
import os
from pathlib import Path
from typing import Any

import torch

from eden.utils.assets import get_asset_path
from eden.utils.misc import resolve_local_dir

#: Checkpoint schema version this module reads; newton-neural refuses any other one as well.
FORMAT = 1

#: The Hub dataset holding the NeDO weights, and the cache folder they download into (the policies' one).
WEIGHTS_REGISTRY, WEIGHTS_DATASET, WEIGHTS_CACHE_SUBDIR = "Kashu7100", "eden_policies", "policies"
#: Repo paths of PR 8's ``newton_neural/_src/nedo/weights/`` files, unchanged (sha256 ``11fa281b...``, ``1fd90fe1...``).
DEFORMABLE_WEIGHTS = "nedo/nedo_deformable.pt"
RIGID_WEIGHTS = "nedo/nedo_rigid.pt"


def fetch_nedo_weights(file: str = DEFORMABLE_WEIGHTS) -> str:
    """The local path of a NeDO checkpoint: ``file`` itself if it exists on disk, else its repo path in
    ``Kashu7100/eden_policies``, downloaded on first use under ``EDEN_ASSETS_DIR``'s ``policies/`` folder.

    Raises
    ------
        FileNotFoundError: for an absolute path that does not exist (never fetched) or a repo path the dataset lacks.
    """
    return get_asset_path(
        file,
        registry=WEIGHTS_REGISTRY,
        dataset=WEIGHTS_DATASET,
        local_dir=resolve_local_dir(None, WEIGHTS_CACHE_SUBDIR),
    )


#: The constructor arguments of ``NeDONetwork`` (``_src/nedo/network.py:110-122``): the keys of ``settings``.
NETWORK_SETTINGS = (
    "input_size",
    "width",
    "vector_size",
    "scale_size",
    "depth",
    "initial_scale",
    "history_window",
    "initial_rotational_scale",
    "scale_carry_ratio",
    "scale_response",
)

#: The optimizers of newton-neural that own a network checkpoint (the PR's ``NeuralDynamicsOptimizer`` registry).
KNOWN_MODELS = ("NeDODeformable", "NeDORigid")

#: Per optimizer, the settings the port implements and their supported values (compared by type and value).
#: ``initial_scale`` is checked apart: any positive float.
SUPPORTED_SETTINGS: dict[str, dict[str, tuple]] = {
    "NeDODeformable": {
        "input_size": (9, 22),
        "width": (96,),
        "vector_size": (3,),
        "scale_size": (1,),
        "depth": (1,),
        "history_window": (1, 3),
        "initial_rotational_scale": (None,),
        "scale_carry_ratio": (None,),
        "scale_response": ("original",),
    },
    # history_window, input_size, initial_rotational_scale and scale_carry_ratio: _check_rigid_settings
    "NeDORigid": {
        "width": (192,),
        "vector_size": (6,),
        "scale_size": (2,),
        "depth": (1,),
        "scale_response": ("original", "log_reciprocal"),
    },
}


@dataclasses.dataclass(frozen=True)
class NedoCheckpoint:
    """A checked NeDO network checkpoint.

    ``state`` holds the parameters under the PR's names (``input_encoder.0.weight``, ``blocks.0.norm1.weight``, ...),
    float32 tensors on the CPU; :func:`expected_state_shapes` lists them.
    """

    path: Path
    model: str
    settings: dict[str, Any]
    metadata: dict[str, Any]
    library: str | None
    newton: str | None
    state: dict[str, torch.Tensor]

    @property
    def initial_log_scale(self) -> list[float]:
        """Logarithm of each start step scale, ``scale_size`` values (``NeDONetwork.initial_log_scale``)."""
        rotational = self.settings["initial_rotational_scale"]
        if rotational is None:
            return [math.log(self.settings["initial_scale"])] * self.settings["scale_size"]
        return [math.log(self.settings["initial_scale"]), math.log(rotational)]

    @property
    def carry_log_scale_bounds(self) -> tuple[list[float], list[float]] | None:
        """NeDO rigid: ``(lower, upper)``, the bounds that a log step scale carried into a new time step is clamped to,
        ``initial_log_scale -+ log(scale_carry_ratio)`` (``_src/nedo/rigid.py:131-135``). ``None`` without a carry
        ratio (NeDO deformable).
        """
        ratio = self.settings["scale_carry_ratio"]
        if ratio is None:
            return None
        radius = math.log(ratio)
        return [v - radius for v in self.initial_log_scale], [v + radius for v in self.initial_log_scale]


def read_checkpoint(path: str | os.PathLike[str]) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Read the manifest and the state of a newton-neural checkpoint, with the format check of its ``read``.

    Raises
    ------
        FileNotFoundError: if ``path`` is not a file.
        ValueError: if the file is not a newton-neural checkpoint or has another format than :data:`FORMAT`.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"No NeDO checkpoint at '{path}'.\n"
            "Fix: pass the path of a newton-neural checkpoint, such as fetch_nedo_weights() "
            f"(the Hub file {WEIGHTS_REGISTRY}/{WEIGHTS_DATASET}:{DEFORMABLE_WEIGHTS})."
        )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    keys = sorted(map(str, payload)) if isinstance(payload, dict) else type(payload).__name__
    if not isinstance(payload, dict) or payload.keys() != {"manifest", "state"}:
        raise ValueError(
            f"{path} is not a newton_neural checkpoint: it holds {keys}, and a checkpoint holds the keys "
            "['manifest', 'state'].\n"
            "Fix: write it with newton_neural's checkpoint.write, or convert a NeDO training file with "
            "newton_neural's convert_training_checkpoint."
        )
    manifest = payload["manifest"]
    written = manifest.get("format") if isinstance(manifest, dict) else None
    if type(written) is not int:
        raise ValueError(
            f"{path} is not a newton_neural checkpoint: its manifest has no integer 'format' (found {written!r}).\n"
            "Fix: write it with newton_neural's checkpoint.write."
        )
    if written != FORMAT:
        raise ValueError(
            f"{path} has checkpoint format {written}, written by newton_neural {manifest.get('library')}. "
            f"This version reads format {FORMAT}.\n"
            f"Fix: rewrite the file in format {FORMAT} with the newton_neural version that reads both."
        )
    state = payload["state"]
    if not isinstance(state, dict) or not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError(
            f"{path} is not a newton_neural checkpoint: its 'state' is not a dict of tensors.\n"
            "Fix: write it with newton_neural's checkpoint.write from the network's state_dict()."
        )
    return manifest, state


def check_settings(path: str | os.PathLike[str], settings: dict[str, Any], model: str = "NeDODeformable") -> None:
    """Raise ``ValueError`` when the network ``settings`` of a checkpoint lack an argument of ``NeDONetwork``, hold
    another key, or hold a value outside :data:`SUPPORTED_SETTINGS` of ``model``.
    """
    if set(settings) != set(NETWORK_SETTINGS):
        different = sorted(set(settings) ^ set(NETWORK_SETTINGS))
        raise ValueError(
            f"{path}: the network settings differ from the arguments of NeDONetwork in {different}.\n"
            f"The settings hold {sorted(settings)}; NeDONetwork takes {sorted(NETWORK_SETTINGS)}.\n"
            "Fix: write the checkpoint from NeDONetwork.settings() of the trained network."
        )
    supported = SUPPORTED_SETTINGS[model]
    for key, values in supported.items():
        value = settings[key]
        if not any(type(value) is type(option) and value == option for option in values):
            raise ValueError(
                f"{path}: network setting {key} = {value!r}; this optimizer supports {values} (compared by type and value).\n"
                "Fix: load a checkpoint trained with a supported value. Do not edit the setting in the file: the "
                "weights were trained for it, and the network would run with weights of another shape or meaning."
            )
    if model == "NeDODeformable" and (settings["input_size"], settings["history_window"]) not in ((9, 1), (22, 3)):
        raise ValueError(
            f"{path}: network setting history_window = {settings['history_window']} is incompatible with "
            f"input_size = {settings['input_size']}.\nFix: use 9 inputs with one iteration or 22 with three."
        )
    initial_scale = settings["initial_scale"]
    if not (isinstance(initial_scale, float) and math.isfinite(initial_scale) and initial_scale > 0.0):
        raise ValueError(
            f"{path}: initial_scale = {initial_scale!r}; it must be a positive number (a float, in meters).\n"
            "Fix: write the start step scale the network trained with, such as 1e-4."
        )
    if model == "NeDORigid":
        _check_rigid_settings(path, settings)


def _check_rigid_settings(path: str | os.PathLike[str], settings: dict[str, Any]) -> None:
    """The settings ``NeDORigid._check_settings`` checks apart from the closed table (``_src/nedo/rigid.py:85-100``)."""
    fix = (
        "Fix: load a checkpoint trained with a valid value. Do not edit the setting in the file: the weights were "
        "trained for it."
    )
    window = settings["history_window"]
    if type(window) is not int or window < 1:
        raise ValueError(f"{path}: history_window = {window!r}; it must be a positive integer.\n{fix}")
    inputs = settings["input_size"]
    if type(inputs) is not int or inputs != 6 + 12 * window:
        raise ValueError(
            f"{path}: input_size = {inputs!r}; a rigid network with a history window of {window} has "
            f"{6 + 12 * window} inputs (6 for the gradient, 12 per iteration of the window).\n{fix}"
        )
    scale = settings["initial_rotational_scale"]
    if not (isinstance(scale, float) and math.isfinite(scale) and scale > 0.0):
        raise ValueError(
            f"{path}: initial_rotational_scale = {scale!r}; it must be a positive number (a finite float, in "
            f"radians).\n{fix}"
        )
    ratio = settings["scale_carry_ratio"]
    if not (isinstance(ratio, float) and math.isfinite(ratio) and ratio >= 1.0):
        raise ValueError(
            f"{path}: scale_carry_ratio = {ratio!r}; it must be a number of at least 1 (a finite float).\n{fix}"
        )


def expected_state_shapes(settings: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    """Parameter names and shapes of ``NeDONetwork(**settings)``'s state dict (``_src/nedo/network.py:146-151``)."""
    width, inputs = settings["width"], settings["input_size"]
    shapes: dict[str, tuple[int, ...]] = {
        "input_encoder.0.weight": (width, inputs),
        "input_encoder.0.bias": (width,),
        "input_encoder.2.weight": (width, width),
        "input_encoder.2.bias": (width,),
    }
    for block in range(settings["depth"]):
        prefix = f"blocks.{block}."
        shapes |= {
            prefix + "norm1.weight": (width,),
            prefix + "norm1.bias": (width,),
            prefix + "projection.weight": (width, width),
            prefix + "projection.bias": (width,),
            prefix + "norm2.weight": (width,),
            prefix + "norm2.bias": (width,),
            prefix + "mlp.0.weight": (4 * width, width),
            prefix + "mlp.0.bias": (4 * width,),
            prefix + "mlp.2.weight": (width, 4 * width),
            prefix + "mlp.2.bias": (width,),
        }
    for head, outputs in (("direction_head", settings["vector_size"]), ("scale_head", settings["scale_size"])):
        shapes |= {
            f"{head}.0.weight": (width, width),
            f"{head}.0.bias": (width,),
            f"{head}.2.weight": (outputs, width),
            f"{head}.2.bias": (outputs,),
        }
    shapes |= {"output_norm.weight": (width,), "output_norm.bias": (width,)}
    return shapes


def check_state(path: str | os.PathLike[str], state: dict[str, torch.Tensor], settings: dict[str, Any]) -> None:
    """Raise ``ValueError`` unless ``state`` holds exactly the float32 parameters of ``NeDONetwork(**settings)`` in
    their shapes; the PR loads the state with ``load_state_dict(strict=True)``.
    """
    expected = expected_state_shapes(settings)
    missing, unexpected = sorted(expected.keys() - state.keys()), sorted(state.keys() - expected.keys())
    if missing or unexpected:
        raise ValueError(
            f"{path}: the state dict does not match NeDONetwork with these settings.\n"
            f"Missing parameters: {missing}; unexpected parameters: {unexpected}.\n"
            "Fix: write the checkpoint from the state_dict() of the network whose settings() the manifest holds."
        )
    for name, shape in expected.items():
        value = state[name]
        if tuple(value.shape) != shape or value.dtype != torch.float32:
            raise ValueError(
                f"{path}: parameter '{name}' is {value.dtype} of shape {tuple(value.shape)}; NeDONetwork with these "
                f"settings has float32 of shape {shape}.\n"
                "Fix: write the checkpoint from the float32 state_dict() of the trained network."
            )


def load_nedo_checkpoint(path: str | os.PathLike[str], model: str = "NeDODeformable") -> NedoCheckpoint:
    """Read a newton-neural checkpoint and check that it holds a ``model`` network the port implements.

    Args:
        path: The checkpoint file on disk, for example ``fetch_nedo_weights()``.
        model: The optimizer that loads the weights, ``"NeDODeformable"`` or ``"NeDORigid"``.

    Raises
    ------
        ValueError: for a file that is not a newton-neural checkpoint of format 1, holds the weights of another
            optimizer, or has a setting or a parameter outside the closed list.
    """
    if model not in SUPPORTED_SETTINGS:
        raise ValueError(
            f"model={model!r}: the NeDO port loads the networks of {sorted(SUPPORTED_SETTINGS)}.\n"
            "Fix: load_nedo_checkpoint(path, model='NeDODeformable') for the particles' weights "
            f"({DEFORMABLE_WEIGHTS}), or model='NeDORigid' for the bodies' ({RIGID_WEIGHTS})."
        )
    path = Path(path)
    manifest, state = read_checkpoint(path)
    holder = manifest.get("model")
    if holder not in KNOWN_MODELS:
        raise ValueError(
            f"{path}: unknown NeuralDynamicsOptimizer {holder!r}. The registered ones are {', '.join(KNOWN_MODELS)}.\n"
            "Fix: load a checkpoint whose manifest 'model' names the optimizer that trained it."
        )
    if holder != model:
        raise ValueError(
            f"{path} holds the weights of {holder}, and {model} was asked to load it.\n"
            f"Fix: pass the {model} checkpoint (nedo_deformable.pt for NeDODeformable, nedo_rigid.pt for NeDORigid)."
        )
    settings = manifest.get("settings", {})
    if not isinstance(settings, dict):
        raise ValueError(  # noqa: TRY004 -- a file that is no checkpoint, ValueError as in the PR
            f"{path}: the manifest's 'settings' is {type(settings).__name__}, not a dict of NeDONetwork arguments.\n"
            "Fix: write the checkpoint with settings=NeDONetwork.settings()."
        )
    check_settings(path, settings, model)
    check_state(path, state, settings)
    metadata = manifest.get("metadata", {})
    return NedoCheckpoint(
        path=path,
        model=holder,
        settings=dict(settings),
        metadata=dict(metadata) if isinstance(metadata, dict) else {},
        library=manifest.get("library"),
        newton=manifest.get("newton"),
        state={name: value.contiguous() for name, value in state.items()},
    )


def load_standalone_checkpoint(path: str | os.PathLike[str]) -> NedoCheckpoint:
    """Read zhojyu/nedo's three-axis inference weights without converting or averaging the scale head."""
    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("network"), dict):
        raise TypeError(f"{path}: expected standalone NeDO network and config. Use a released standalone .pt file.")
    config = payload.get("config", {})
    network = config.get("network") if isinstance(config, dict) else None
    if not isinstance(network, dict) or network.get("width") != 96 or network.get("depth") != 1:
        raise ValueError(f"{path}: expected a width 96, depth 1 standalone network, got {network!r}.")
    scale = network.get("initial_scale")
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"{path}: expected finite positive initial_scale, got {scale!r}.")
    settings = {
        "width": 96,
        "depth": 1,
        "input_size": 9,
        "vector_size": 3,
        "scale_size": 3,
        "initial_scale": scale,
        "initial_rotational_scale": None,
        "scale_carry_ratio": None,
        "history_window": 1,
        "scale_response": "original",
    }
    check_state(path, payload["network"], settings)
    return NedoCheckpoint(path, "NeDOStandalone", settings, {}, None, None, payload["network"])
