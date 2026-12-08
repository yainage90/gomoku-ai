"""학습 및 추론에서 공통으로 사용하는 난수 시드, 장치(device), AMP 유틸리티."""

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Python, NumPy, PyTorch 난수 시드를 고정합니다."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_str: str) -> torch.device:
    """문자열(`auto`, `cuda`, `cpu` 등)을 `torch.device`로 변환합니다."""
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def resolve_amp_dtype(device: torch.device, use_amp: bool) -> torch.dtype | None:
    """CUDA 환경에서 AMP(Automatic Mixed Precision) 데이터 타입을 결정합니다."""
    if not use_amp or device.type != "cuda":
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16
