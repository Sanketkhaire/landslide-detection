"""Choose the hardware that runs the calculations."""

import torch

DEVICE_NAMES = ("cpu", "mps", "cuda", "auto")


def choose_device(name: str = "cpu") -> torch.device:
    """Return the requested device, or raise an error if it is unavailable.

    "cpu" is the normal processor, "mps" is the GPU in an Apple chip and
    "cuda" is an NVIDIA GPU. "auto" picks cuda, then mps, then cpu.
    """
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if name == "auto":
        name = next(device for device, works in available.items() if works)
    if name not in available:
        raise ValueError(f"Unknown device '{name}'. Choose from {', '.join(DEVICE_NAMES)}.")
    if not available[name]:
        raise RuntimeError(f"Device '{name}' is not available on this computer.")
    return torch.device(name)
