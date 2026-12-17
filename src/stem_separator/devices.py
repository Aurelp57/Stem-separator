"""Choice of the compute device (NVIDIA GPU, Apple GPU or CPU)."""

from __future__ import annotations

import platform
import typing as tp
from dataclasses import dataclass

if tp.TYPE_CHECKING:
    import torch

DEVICE_CHOICES = ("auto", "cuda", "mps", "cpu")


@dataclass(frozen=True)
class DeviceInfo:
    """A device the separation can run on."""

    name: str  # "cuda", "mps" or "cpu", as understood by PyTorch
    label: str  # human readable description


def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def _mps_available() -> bool:
    import torch

    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def available_devices() -> list[DeviceInfo]:
    """Devices usable on this machine, the preferred one first."""
    import torch

    devices = []
    if torch.cuda.is_available():
        devices.append(DeviceInfo("cuda", f"NVIDIA GPU ({torch.cuda.get_device_name(0)})"))
    if _mps_available():
        if is_apple_silicon():
            devices.append(DeviceInfo("mps", "Apple GPU (Metal)"))
        else:
            # Intel Macs with an AMD GPU: Metal works for some models, not all.
            devices.append(DeviceInfo("mps", "Mac GPU (Metal, experimental on Intel Macs)"))
    devices.append(DeviceInfo("cpu", f"CPU ({torch.get_num_threads()} threads)"))
    return devices


def resolve_device(requested: str = "auto") -> torch.device:
    """Turn a user choice (``auto``, ``cuda``, ``mps`` or ``cpu``) into a torch device.

    ``auto`` picks an NVIDIA GPU, then an Apple Silicon GPU, then the CPU.
    The Metal backend of Intel Macs is never picked automatically: it is slower
    or unsupported for these models on most of them.
    """
    import torch

    requested = requested.lower()
    if requested not in DEVICE_CHOICES:
        raise ValueError(f"Unknown device {requested!r}, expected one of {DEVICE_CHOICES}.")
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if is_apple_silicon() and _mps_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "No usable NVIDIA GPU: PyTorch was installed without CUDA support or no "
            "compatible driver was found. Use the 'auto' or 'cpu' device instead."
        )
    if requested == "mps" and not _mps_available():
        raise RuntimeError("The Metal (MPS) backend is not available on this machine.")
    return torch.device(requested)
