"""실행 device 자동감지 (cuda > mps > cpu)."""
from __future__ import annotations

import torch


def get_device(prefer: str | None = None) -> torch.device:
    """사용 가능한 최적 device 반환. prefer 지정 시 가능하면 그것을 우선."""
    if prefer:
        if prefer == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if prefer == "mps" and torch.backends.mps.is_available():
            return torch.device("mps")
        if prefer == "cpu":
            return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def is_cuda(device: torch.device) -> bool:
    return device.type == "cuda"


def synchronize(device: torch.device) -> None:
    """device별 동기화. 정확한 시간 측정 전후에 호출."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    # cpu는 동기 실행이라 불필요


def describe(device: torch.device) -> str:
    """결과 기록용 device 설명 문자열."""
    if device.type == "cuda":
        return f"cuda:{torch.cuda.get_device_name(0)}"
    return device.type
