import pytest
import torch

from stem_separator import devices


def test_auto_prefers_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert devices.resolve_device("auto").type == "cuda"


def test_auto_uses_mps_only_on_apple_silicon(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(devices, "_mps_available", lambda: True)
    monkeypatch.setattr(devices, "is_apple_silicon", lambda: True)
    assert devices.resolve_device("auto").type == "mps"
    monkeypatch.setattr(devices, "is_apple_silicon", lambda: False)  # Intel Mac
    assert devices.resolve_device("auto").type == "cpu"
    assert devices.resolve_device("mps").type == "mps"  # still possible on request


def test_explicit_unavailable_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="NVIDIA"):
        devices.resolve_device("cuda")
    with pytest.raises(ValueError):
        devices.resolve_device("tpu")


def test_cpu_always_listed():
    assert devices.available_devices()[-1].name == "cpu"
