"""Shared pytest fixtures for NeDO solver tests."""

import genesis as gs
import pytest
import torch

import eden as en


def _genesis_on_cpu(*, debug: bool):
    gs.destroy()
    gs.init(backend=gs.cpu, precision="32", seed=0, debug=debug, logging_level="warning", theme="raw")
    yield
    gs.destroy()
    en.init(debug=True)


@pytest.fixture(scope="module")
def genesis_on_cpu():
    """Initialize Genesis on the CPU in single precision for a module, then restore the suite's session fixture."""
    yield from _genesis_on_cpu(debug=False)


@pytest.fixture(scope="module")
def genesis_on_cpu_debug():
    """Initialize Genesis on the CPU in single precision with fast math off (``debug=True``), then restore."""
    yield from _genesis_on_cpu(debug=True)


@pytest.fixture(scope="module")
def genesis_on_gpu():
    """Use PyTorch's GPU backend (CUDA or ROCm) and restore the CPU session even if GPU setup fails."""
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA or ROCm GPU")
    gs.destroy()
    try:
        gs.init(backend=gs.gpu, precision="32", seed=0, logging_level="warning", theme="raw")
        assert gs.backend == (gs.amdgpu if torch.version.hip else gs.cuda)
        yield
    finally:
        gs.destroy()
        en.init(debug=True)
