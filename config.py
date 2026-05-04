"""Device and dtype configuration for multi-platform inference."""

import torch


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_torch_dtype(device: str) -> torch.dtype:
    return torch.float16 if device in ("cuda", "mps") else torch.float32


DEVICE = get_device()
TORCH_DTYPE = get_torch_dtype(DEVICE)
