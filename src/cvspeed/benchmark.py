"""device-agnostic 추론 시간 측정.

CUDA: torch.cuda.Event + synchronize (가장 정확)
MPS/CPU: time.perf_counter (+ mps.synchronize)

두 종류를 분리해서 측정한다:
- model-only: forward 만 (입력은 미리 device로 올림)
- end-to-end: H2D 전송 + forward
전처리/디코딩 시간은 DataLoader 쪽이라 여기에 포함되지 않는다(experiment에서 별도 측정).
"""
from __future__ import annotations

import time
from contextlib import nullcontext
from typing import Dict, List

import numpy as np
import torch

from .device import is_cuda, synchronize


def _summarize(times_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()) if arr.size else float("nan"),
        "p50_ms": float(np.percentile(arr, 50)) if arr.size else float("nan"),
        "p95_ms": float(np.percentile(arr, 95)) if arr.size else float("nan"),
        "num_batches": int(arr.size),
    }


def _amp_ctx(device: torch.device, amp: bool):
    if amp and is_cuda(device):
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


@torch.inference_mode()
def benchmark_model_only(
    model, loader, device: torch.device, warmup: int = 10, amp: bool = False
) -> Dict[str, float]:
    """forward 시간만 측정. 입력은 루프 안에서 device로 올린 뒤 타이머 시작."""
    model = model.to(device).eval()
    times_ms: List[float] = []
    use_events = is_cuda(device)
    if use_events:
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)

    # warmup
    for i, (x, _) in enumerate(loader):
        if i >= warmup:
            break
        x = x.to(device, non_blocking=True)
        with _amp_ctx(device, amp):
            _ = model(x)
    synchronize(device)

    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        synchronize(device)  # 전송 완료 보장 후 forward만 측정
        if use_events:
            starter.record()
            with _amp_ctx(device, amp):
                _ = model(x)
            ender.record()
            torch.cuda.synchronize()
            times_ms.append(starter.elapsed_time(ender))
        else:
            t0 = time.perf_counter()
            with _amp_ctx(device, amp):
                _ = model(x)
            synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    return _summarize(times_ms)


@torch.inference_mode()
def benchmark_end_to_end(
    model, loader, device: torch.device, warmup: int = 10, amp: bool = False
) -> Dict[str, float]:
    """H2D 전송 + forward 시간 측정 (배치가 CPU에 준비된 상태에서 시작)."""
    model = model.to(device).eval()
    times_ms: List[float] = []

    for i, (x, _) in enumerate(loader):
        if i >= warmup:
            break
        x = x.to(device, non_blocking=True)
        with _amp_ctx(device, amp):
            _ = model(x)
    synchronize(device)

    for x, _ in loader:
        t0 = time.perf_counter()
        x = x.to(device, non_blocking=True)
        with _amp_ctx(device, amp):
            _ = model(x)
        synchronize(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return _summarize(times_ms)
