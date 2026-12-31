"""Test GPU selection at the device boundary, including on hosts without Triton."""

from types import SimpleNamespace

import genesis as gs
import pytest
import torch
from genesis.utils.misc import ZeroCopyMode

from eden.engine.solvers.nedo import NedoOptions
from eden.engine.solvers.nedo.network import target
from eden.engine.solvers.nedo.stepper import NedoLearnedStepper


def test_network_defaults(monkeypatch):
    resolve = NedoLearnedStepper._resolve_network
    monkeypatch.setattr(gs, "use_ndarray", True)
    monkeypatch.setattr(gs, "use_zerocopy", ZeroCopyMode(True))
    monkeypatch.setattr(gs, "backend", gs.amdgpu)
    assert resolve(NedoOptions()) == ("quadrants", "fp32")
    assert resolve(NedoOptions(checkpoint_format="standalone")) == ("quadrants", "fp32")
    monkeypatch.setattr(gs, "backend", gs.cuda)
    monkeypatch.setattr(torch.version, "hip", None)
    assert resolve(NedoOptions()) == ("triton", "tf32")
    assert resolve(NedoOptions(checkpoint_format="standalone")) == ("quadrants", "fp32")
    monkeypatch.setattr(gs, "use_ndarray", False)
    assert resolve(NedoOptions()) == ("quadrants", "fp32")


@pytest.mark.parametrize("ndarray, zero_copy", [(False, True), (True, False)])
def test_triton_requires_shared_ndarrays(monkeypatch, ndarray, zero_copy):
    monkeypatch.setattr(gs, "backend", gs.amdgpu)
    monkeypatch.setattr(gs, "use_ndarray", ndarray)
    monkeypatch.setattr(gs, "use_zerocopy", ZeroCopyMode(zero_copy))
    with pytest.raises(gs.GenesisException, match="zero-copy ndarrays"):
        NedoLearnedStepper._resolve_network(NedoOptions(network_backend="triton"))


def test_triton_precision_follows_selected_device(monkeypatch):
    monkeypatch.setattr(gs, "backend", gs.amdgpu)
    monkeypatch.setattr(gs, "use_ndarray", True)
    monkeypatch.setattr(gs, "use_zerocopy", ZeroCopyMode(True))
    monkeypatch.setattr(torch.version, "hip", "7.2")
    devices = [
        SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-", warp_size=64),
        SimpleNamespace(gcnArchName="gfx950:sramecc+:xnack-", warp_size=64),
    ]
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: devices[device.index])
    monkeypatch.setattr(target, "_hip_arch_has_tf32", lambda arch, warp: (arch, warp) == ("gfx942", 64))

    def resolve(precision):
        return NedoLearnedStepper._resolve_network(NedoOptions(network_backend="triton", precision=precision))

    monkeypatch.setattr(gs, "device", torch.device("cuda:0"))
    assert resolve("auto") == resolve("tf32") == ("triton", "tf32")
    monkeypatch.setattr(gs, "device", torch.device("cuda:1"))
    assert resolve("auto") == resolve("fp32") == ("triton", "fp32")
    assert resolve("fp16") == ("triton", "fp16")
    with pytest.raises(ValueError, match="precision='tf32'.*gfx950"):
        resolve("tf32")


def test_rigid_program_limit_follows_selected_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(target, "_shared_memory_of", lambda index: (99, 64)[index] * 1024)
    assert target.max_program_rows(192, torch.device("cuda:0")) == 32
    assert target.max_program_rows(192, torch.device("cuda:1")) == 16
    assert target.max_program_rows(192, torch.device("cuda")) == 16
    assert target.max_program_rows(96) == 128
