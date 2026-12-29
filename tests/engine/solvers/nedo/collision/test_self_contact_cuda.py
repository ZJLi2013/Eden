"""The self-contact force storages on CUDA: "per_slot" and "gather" give the same bits there too (the CPU half is in
test_self_contact.py).
"""

import genesis as gs
import numpy as np
import pytest
import quadrants as qd
import torch

import eden as en
from eden.engine.solvers.nedo.collision.self_contact import SCAN_TILE, _array, _tiled_scan
from tests.engine.solvers.nedo.collision.test_self_contact import RECORDED, per_slot_and_gather_forces

if not torch.cuda.is_available():
    pytest.skip("the GPU half of the storage test needs a CUDA device", allow_module_level=True)


@pytest.fixture(scope="module", autouse=True)
def genesis_on_cuda():
    """Initialize Genesis on CUDA in single precision for this module, then leave it as the suite's session fixture
    (``tests/conftest.py``) left it.
    """
    gs.destroy()
    gs.init(backend=gs.cuda, precision="32", seed=0, logging_level="warning", theme="raw")
    yield
    gs.destroy()
    en.init(debug=True)


@pytest.mark.parametrize("capacities", [(32, 64), (2, 3)], ids=["capacities 32-64", "capacities 2-3"])
@pytest.mark.parametrize("n_envs", [1, 3])
@pytest.mark.parametrize("scene, step, _iterations", RECORDED)
def test_gather_storage_gives_the_per_slot_forces_bit_for_bit_on_cuda(scene, step, _iterations, n_envs, capacities):
    per_slot, gather, nonzero = per_slot_and_gather_forces(scene, step, n_envs, capacities)
    assert nonzero > 0
    np.testing.assert_array_equal(gather.view(np.int32), per_slot.view(np.int32))


@qd.kernel
def _scan_grid(counts: qd.Tensor, offsets: qd.Tensor, sums: qd.Tensor, active: qd.Tensor, size: qd.template()):
    _tiled_scan(counts, offsets, sums, size, True, active)


@pytest.mark.parametrize("size", [413, 32768, 131072, 262144])
def test_single_scene_grid_scan(size):
    values = np.random.default_rng(22).integers(0, 19, size=(size, 1), dtype=np.int32)
    counts = _array(qd.i32, values.shape, values)
    offsets = _array(qd.i32, (size + 1, 1))
    offsets.fill(-1)
    sums = _array(qd.i32, ((size + SCAN_TILE - 1) // SCAN_TILE, 1))
    active = _array(qd.i32, (1,))
    active.fill(0)
    _scan_grid(counts, offsets, sums, active, size)
    np.testing.assert_array_equal(counts.to_numpy(), values)
    np.testing.assert_array_equal(offsets.to_numpy(), -1)
    active.fill(1)
    _scan_grid(counts, offsets, sums, active, size)
    np.testing.assert_array_equal(counts.to_numpy(), 0)
    np.testing.assert_array_equal(offsets.to_numpy()[:, 0], np.r_[0, values.cumsum()])
