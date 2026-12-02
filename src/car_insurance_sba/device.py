import os
import torch

def get_device(prefer_mps: bool = True) -> torch.device:
    """Select a device. Set CAR_INSURANCE_DEVICE=cpu|mps|cuda|auto to override."""
    requested = os.getenv("CAR_INSURANCE_DEVICE", "auto").strip().lower()
    if requested not in {"auto", "cpu", "mps", "cuda"}:
        raise ValueError("CAR_INSURANCE_DEVICE must be one of: auto, cpu, mps, cuda")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("CAR_INSURANCE_DEVICE=mps was requested, but MPS is unavailable")
        return torch.device("mps")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CAR_INSURANCE_DEVICE=cuda was requested, but CUDA is unavailable")
        return torch.device("cuda")
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
