"""Tests for ``eden.utils.torch``: lazy ``compile_model``, ``read_checkpoint_index``, ``device_constant`` and the
numpy<->torch conversions.

``compile_model`` must not compile at decoration time: building the ``torch.compile`` wrapper imports
``torch._dynamo`` (~170 MB), which ran on every ``import eden``. ``torch.compile`` is replaced only to make it
fail or to keep a test off dynamo.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest
import torch

from eden.utils.torch import (
    compile_model,
    device_constant,
    load_torchscript_archive_state_dict,
    numpy_to_tensor,
    read_checkpoint_index,
    to_numpy,
    to_numpy_unbatched,
)


def _raise(*args, **kwargs):
    raise RuntimeError("nope")


def test_neither_importing_eden_nor_decorating_imports_dynamo_but_the_first_call_does():
    """In a fresh interpreter: anything earlier in this session may already have compiled something."""
    script = textwrap.dedent(
        """
        import sys, torch
        import eden  # noqa: F401
        assert "torch._dynamo" not in sys.modules, "importing eden imported torch._dynamo"
        from eden.utils.torch import compile_model

        @compile_model
        def double(x):
            return x * 2

        assert "torch._dynamo" not in sys.modules, "decorating with compile_model compiled eagerly"
        assert torch.equal(double(torch.arange(4.0)), torch.arange(4.0) * 2)
        assert "torch._dynamo" in sys.modules, "calling a compiled function should have compiled it"
        print("OK")
        """
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)

    assert result.returncode == 0 and "OK" in result.stdout, result.stderr


def test_the_compiled_function_returns_what_the_eager_one_does_and_keeps_its_identity():
    def rowwise_square_sum(x):
        """Doc."""
        return torch.sum(torch.square(x), dim=1)

    compiled = compile_model(rowwise_square_sum)
    x = torch.arange(12, dtype=torch.float32).reshape(4, 3)

    torch.testing.assert_close(compiled(x), torch.tensor([5.0, 50.0, 149.0, 302.0]))
    assert (compiled.__name__, compiled.__doc__, compiled.__wrapped__) == (
        "rowwise_square_sum",
        "Doc.",
        rowwise_square_sum,
    )


def test_a_failed_compile_warns_at_the_call_and_runs_eagerly(monkeypatch):
    compiled = compile_model(lambda x: x + 1)  # nothing compiled yet, so nothing to fail
    monkeypatch.setattr(torch, "compile", _raise)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.testing.assert_close(compiled(torch.ones(3)), torch.full((3,), 2.0))

    assert any("torch.compile failed" in str(w.message) for w in caught)


def test_a_module_comes_back_as_a_module(monkeypatch):
    """A deferred closure would drop ``.parameters()``, ``.to()``, ``.state_dict()`` and ``isinstance``."""

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.full((3,), 2.0))

        def forward(self, x):
            return x * self.scale

    monkeypatch.setattr(torch, "compile", lambda model, **kw: model)  # keeps this test off dynamo
    compiled = compile_model(Tiny())

    assert isinstance(compiled, torch.nn.Module)
    assert [name for name, _ in compiled.named_parameters()] == ["scale"]
    assert compiled.eval() is compiled
    torch.testing.assert_close(compiled(torch.ones(3)), torch.full((3,), 2.0))


def test_a_module_whose_compile_fails_is_returned_unchanged_with_a_warning(monkeypatch):
    module = torch.nn.Linear(2, 2)
    monkeypatch.setattr(torch, "compile", _raise)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert compile_model(module) is module

    assert any("torch.compile failed" in str(w.message) for w in caught)


def test_a_pre_zipfile_checkpoint_is_indexed_by_a_full_read(tmp_path):
    """Pre-1.6 checkpoints cannot be memory-mapped, so the index falls back to reading them."""
    path = str(tmp_path / "ancient.pt")
    torch.save({"model_state_dict": {"actor.0.weight": torch.zeros(4)}}, path, _use_new_zipfile_serialization=False)

    with pytest.raises(RuntimeError, match="mmap can only be used"):
        torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    assert sorted(read_checkpoint_index(path)) == ["model_state_dict"]


def test_device_constant_is_built_once_per_value(count_cuda_syncs):
    first = device_constant([0.1, 0.2], "cuda")
    assert device_constant((0.1, 0.2), "cuda") is first
    assert count_cuda_syncs(lambda: device_constant([0.1, 0.2], "cuda")) == 0
    assert device_constant([0.1, 0.3], "cuda") is not first


@pytest.mark.parametrize(("allow_tf32", "legacy", "cuda"), [(True, "high", "tf32"), (False, "highest", "ieee")])
def test_backend_configuration_leaves_both_precision_getters_readable(allow_tf32, legacy, cuda):
    """Inductor reads the legacy precisions when it lowers a matmul or a convolution; a precision set through the new
    API alone made those getters raise (matmul: torch 2.10 and 2.14; cuDNN with ``allow_tf32=False``: 2.14), so a
    ``torch.compile`` of a network died on its first call after ``eden.init()``. On 2.10 the new cuDNN field alone
    also left ``cudnn.conv`` / ``cudnn.rnn`` at TF32.
    """
    from eden.utils.torch import configure_torch_backends

    before_matmul = torch.get_float32_matmul_precision()
    before_cudnn = (torch.backends.cudnn.allow_tf32, torch.backends.cudnn.fp32_precision)
    try:
        configure_torch_backends(allow_tf32=allow_tf32)
        assert torch.get_float32_matmul_precision() == legacy
        assert torch.backends.cuda.matmul.fp32_precision == cuda
        assert torch.backends.cudnn.allow_tf32 is allow_tf32
        assert torch.backends.cudnn.conv.fp32_precision == cuda
        assert torch.backends.cudnn.rnn.fp32_precision == cuda
    finally:
        # The rest of the session runs on these globals: restore both cuDNN APIs, legacy first, as the code under test.
        torch.set_float32_matmul_precision(before_matmul)
        torch.backends.cudnn.allow_tf32, torch.backends.cudnn.fp32_precision = before_cudnn


def test_numpy_to_tensor_shares_a_contiguous_array_and_copies_a_flipped_one():
    """``torch.from_numpy`` refuses negative strides, which is how the rasterizer hands back a flipped image."""
    array = np.arange(6, dtype=np.float32).reshape(2, 3)
    shared = numpy_to_tensor(array)
    array[0, 0] = 42.0
    assert shared[0, 0] == 42.0

    flipped = numpy_to_tensor(array[:, ::-1])
    assert flipped.tolist() == [[2.0, 1.0, 42.0], [5.0, 4.0, 3.0]]


def test_numpy_to_tensor_converts_only_when_asked():
    array = np.arange(3, dtype=np.float64)
    assert numpy_to_tensor(array).dtype == torch.float64
    assert numpy_to_tensor(array, dtype=torch.float32).dtype == torch.float32
    tensor = torch.arange(3)
    assert numpy_to_tensor(tensor) is tensor
    assert numpy_to_tensor(tensor, dtype=torch.float32).dtype == torch.float32


def test_to_numpy_detaches_a_tensor_and_converts_array_likes():
    leaf = torch.ones(2, requires_grad=True)
    assert to_numpy(leaf * 2).tolist() == [2.0, 2.0]  # ``.numpy()`` alone raises on a tensor that requires grad
    assert to_numpy(torch.ones(2), np.float64).dtype == np.float64
    assert to_numpy([1, 2], np.float32).dtype == np.float32
    array = np.zeros(2)
    assert to_numpy(array) is array


def test_to_numpy_unbatched_drops_only_a_unit_batch_axis():
    np.testing.assert_array_equal(to_numpy_unbatched(torch.tensor([[1.0, 2.0]])), [1.0, 2.0])
    np.testing.assert_array_equal(to_numpy_unbatched(torch.tensor([1.0, 2.0])), [1.0, 2.0])
    with pytest.raises(ValueError, match="leading axis 1"):
        to_numpy_unbatched(torch.zeros(2, 3))


def _write_synthetic_torchscript_archive(path, tensors: dict[str, torch.Tensor], *, byteorder: str = "little"):
    """Write a minimal TorchScript-format zip archive (``data.pkl`` + ``data/<idx>``) without ``torch.jit``."""
    import collections
    import io
    import pickle
    import sys
    import types
    import zipfile

    dtype_to_storage = {
        torch.float32: "FloatStorage",
        torch.float64: "DoubleStorage",
        torch.int64: "LongStorage",
    }

    class _FakeStub:
        def __init__(self, state):
            self._state = state

        def __reduce__(self):
            return (self.__class__, (), self._state)

    _FakeStub.__module__ = "__torch__"
    _FakeStub.__qualname__ = "Module"
    _FakeStub.__name__ = "Module"

    # Build a nested stub tree from dotted keys.
    tree: dict = {}
    for dotted, tensor in tensors.items():
        node = tree
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = tensor.contiguous()

    def _wrap(node):
        if isinstance(node, dict):
            return _FakeStub(({k: _wrap(v) for k, v in node.items()},))
        return node

    storage_blobs: dict[str, bytes] = {}

    class _TensorPickler(pickle.Pickler):
        def persistent_id(self, obj):
            if isinstance(obj, tuple) and len(obj) == 2 and obj[0] == "__storage__":
                return obj[1]
            return None

    def _replace_tensors(obj):
        if isinstance(obj, _FakeStub):
            return _FakeStub(tuple(_replace_tensors(x) for x in obj._state))
        if isinstance(obj, dict):
            return {k: _replace_tensors(v) for k, v in obj.items()}
        if isinstance(obj, torch.Tensor):
            key = str(len(storage_blobs))
            storage_blobs[key] = obj.numpy().tobytes()

            class _Rebuild:
                def __reduce__(self):
                    storage_cls = getattr(torch, dtype_to_storage[obj.dtype])
                    pid = ("storage", storage_cls, key, "cpu", obj.numel())
                    return (
                        torch._utils._rebuild_tensor_v2,
                        (
                            ("__storage__", pid),
                            0,
                            tuple(obj.shape),
                            tuple(obj.stride()),
                            False,
                            collections.OrderedDict(),
                        ),
                    )

            return _Rebuild()
        return obj

    fake_mod = types.ModuleType("__torch__")
    fake_mod.Module = _FakeStub  # type: ignore[attr-defined]
    buf = io.BytesIO()
    sys.modules["__torch__"] = fake_mod
    try:
        _TensorPickler(buf, protocol=2).dump(_replace_tensors(_wrap(tree)))
    finally:
        sys.modules.pop("__torch__", None)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/version", "3\n")
        zf.writestr("archive/byteorder", byteorder)
        zf.writestr("archive/data.pkl", buf.getvalue())
        for key, raw in storage_blobs.items():
            zf.writestr(f"archive/data/{key}", raw)


def test_load_torchscript_archive_state_dict_reads_nested_tensors_without_torch_jit(tmp_path):
    expected = {
        "encoder.0.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "encoder.0.bias": torch.tensor([0.5, -0.25], dtype=torch.float32),
        "normalizer._count": torch.tensor([42], dtype=torch.int64),
    }
    archive = tmp_path / "model_jit.pt"
    _write_synthetic_torchscript_archive(archive, expected)

    loaded = load_torchscript_archive_state_dict(archive, map_location="cpu")
    assert set(loaded) == set(expected)
    for key, ref in expected.items():
        assert torch.equal(loaded[key], ref)


def test_load_torchscript_archive_state_dict_rejects_bad_archives_and_disallowed_globals(tmp_path):
    import pickle
    import zipfile

    bad_endian = tmp_path / "big_endian.pt"
    _write_synthetic_torchscript_archive(bad_endian, {"w": torch.zeros(2)}, byteorder="big")
    with pytest.raises(ValueError, match="unsupported byteorder 'big'"):
        load_torchscript_archive_state_dict(bad_endian)

    missing_data = tmp_path / "no_data.pt"
    with zipfile.ZipFile(missing_data, "w") as zf:
        zf.writestr("archive/version", "3\n")
    with pytest.raises(ValueError, match="missing 'archive/data.pkl'"):
        load_torchscript_archive_state_dict(missing_data)

    evil = tmp_path / "evil.pt"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps(eval, protocol=2))
    with pytest.raises(pickle.UnpicklingError, match="Disallowed global"):
        load_torchscript_archive_state_dict(evil)
