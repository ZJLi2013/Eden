"""CUDA regressions for the shared-memory Quadrants paths."""

import genesis as gs
import numpy as np
import pytest
import quadrants as qd
import torch

import eden as en
from eden.engine.solvers.nedo.collision.self_contact import _bin_rows
from eden.engine.solvers.nedo.network.quadrants import NetworkSizes, _array, _layer_norm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture(scope="module", autouse=True)
def genesis_on_cuda():
    gs.destroy()
    gs.init(backend=gs.cuda, precision="32", seed=0, logging_level="warning", theme="raw")
    yield
    gs.destroy()
    en.init(debug=True)


@qd.kernel(graph=True)
def _normalize(sizes: qd.template(), x: qd.Tensor, y: qd.Tensor, gain: qd.Tensor, bias: qd.Tensor):
    _layer_norm(sizes, x, y, gain, bias)


def test_tiled_normalization_preserves_fp32_order():
    rng = np.random.default_rng(82)
    shape = (4099, 3, 96)
    x, gain, bias = [_array(qd.f32, s, rng.normal(size=s).astype(np.float32)) for s in (shape, (96,), (96,))]
    outputs = []
    for rows in (0, 32):
        sizes = NetworkSizes(
            nodes=shape[0],
            envs=3,
            groups=1,
            chunks=1,
            inputs=9,
            width=96,
            hidden=384,
            vectors=3,
            scales=1,
            norm_unroll=8,
            norm_rows=rows,
        )
        y = _array(qd.f32, shape)
        _normalize(sizes, x, y, gain, bias)
        outputs.append(y.to_numpy())
    np.testing.assert_array_equal(*outputs)


@qd.kernel(graph=True)
def _split(
    rows: qd.template(),
    stride: qd.template(),
    starts: qd.Tensor,
    counts: qd.Tensor,
    table: qd.Tensor,
    ends: qd.Tensor,
    active: qd.Tensor,
):
    _bin_rows(rows, 1, stride, True, starts, counts, table, ends, True, active)


def test_bin_scatter_survives_shared_memory_reuse():
    # More rows than resident blocks, so both warps must finish before reuse.
    rng = np.random.default_rng(2345)
    rows, stride = 50000, 128
    counts = rng.integers(0, stride + 1, size=(rows, 1), dtype=np.int32)
    starts = (np.arange(rows, dtype=np.int32) * stride)[:, None]
    raw = rng.integers(0, 16, size=(rows, stride), dtype=np.int32)
    partners = np.arange(stride, dtype=np.int32)[None, :]
    encoded = ((raw << 27) | partners)[:, :, None]
    table = _array(qd.i32, encoded.shape, encoded)
    ends = _array(qd.i32, (rows, 1, 16))
    _split(
        rows,
        stride,
        _array(qd.i32, starts.shape, starts),
        _array(qd.i32, counts.shape, counts),
        table,
        ends,
        _array(qd.i32, (1,), np.ones(1, np.int32)),
    )
    result = table.to_numpy()[:, :, 0]
    valid = partners < counts
    np.testing.assert_array_equal(np.sort(np.where(valid, result, stride), axis=1), np.where(valid, partners, stride))
    ordered = np.take_along_axis(raw, np.where(valid, result, 0), axis=1)
    np.testing.assert_array_equal(np.sort(np.where(valid, raw, 16), axis=1), np.where(valid, ordered, 16))
    np.testing.assert_array_equal(
        ends.to_numpy()[:, 0], np.stack([np.count_nonzero((raw <= j) & valid, axis=1) for j in range(16)], axis=1)
    )


def test_pooled_row_above_shared_capacity_keeps_all_partners():
    # The first span crosses several physical rows. All bins fall back to
    # scanning the entire span, including partners in the last bin.
    stride = 128
    starts = np.array([[2], [-1], [-1], [-1], [-1]], np.int32)
    counts = np.array([[513], [0], [0], [0], [0]], np.int32)
    encoded = np.full((5, stride, 1), -1, dtype=np.int32)
    partners = np.arange(513, dtype=np.int32)
    encoded.reshape(-1)[2:515] = ((partners % 16) << 27) | partners
    table = _array(qd.i32, encoded.shape, encoded)
    ends = _array(qd.i32, (5, 1, 16))
    _split(
        5,
        stride,
        _array(qd.i32, starts.shape, starts),
        _array(qd.i32, counts.shape, counts),
        table,
        ends,
        _array(qd.i32, (1,), np.ones(1, np.int32)),
    )
    encoded.reshape(-1)[2:515] = partners
    np.testing.assert_array_equal(table.to_numpy(), encoded)
    np.testing.assert_array_equal(ends.to_numpy(), np.repeat(counts[:, :, None], 16, axis=2))
