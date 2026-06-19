"""실험 1군 실행 — 정확도 + (model-only/end-to-end) 시간 측정 후 결과 저장."""
from __future__ import annotations

import json
import os
import platform
import time
from contextlib import nullcontext
from dataclasses import asdict
from typing import Dict, Optional

import numpy as np
import torch

from . import __version__
from .benchmark import benchmark_end_to_end, benchmark_model_only
from .device import describe, get_device, is_cuda, synchronize
from .datasets import build_loader
from .metrics import classification_scores, topk_accuracy
from .models import build_model, get_weights
from .preprocess import PreprocessConfig


def _amp_ctx(device, amp):
    if amp and is_cuda(device):
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


@torch.inference_mode()
def evaluate_accuracy(model, loader, device, amp: bool = False) -> Dict:
    """전체 로더에 대해 top-1/top-5 및 precision/recall/f1 계산."""
    model = model.to(device).eval()
    n = 0
    top1 = 0
    top5 = 0
    all_preds = []
    all_targets = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with _amp_ctx(device, amp):
            logits = model(x).float()
        logits = logits.cpu().numpy()
        y = y.numpy()
        acc = topk_accuracy(logits, y, ks=(1, 5))
        bs = len(y)
        top1 += acc["top1"] / 100.0 * bs
        top5 += acc["top5"] / 100.0 * bs
        n += bs
        all_preds.append(np.argmax(logits, axis=1))
        all_targets.append(y)
    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    out = {
        "top1": float(top1 / n * 100.0),
        "top5": float(top5 / n * 100.0),
        "num_samples": int(n),
    }
    out.update(classification_scores(preds, targets))
    return out


def run_experiment(cfg: dict, results_dir: str = "results") -> dict:
    """config dict 한 개를 실행하고 결과 dict 반환(+ json 저장)."""
    name = cfg.get("name", "exp")
    model_name = cfg["model"]
    data_dir = cfg["data_dir"]
    limit = cfg.get("limit")
    pre_cfg = PreprocessConfig.from_dict(cfg.get("preprocess"))
    loader_cfg = cfg.get("loader", {})
    bench_cfg = cfg.get("benchmark", {})
    use_official = bool(cfg.get("official_baseline", False))
    amp = bool(bench_cfg.get("amp", False))

    device = get_device(cfg.get("device"))
    model = build_model(model_name)

    official_transform = None
    if use_official:
        official_transform = get_weights(model_name).transforms()

    loader = build_loader(
        data_dir,
        pre_cfg,
        batch_size=int(loader_cfg.get("batch_size", 32)),
        num_workers=int(loader_cfg.get("num_workers", 4)),
        pin_memory=bool(loader_cfg.get("pin_memory", True)),
        limit=limit,
        official_transform=official_transform,
    )

    t0 = time.perf_counter()
    accuracy = evaluate_accuracy(model, loader, device, amp=amp)
    eval_wall_s = time.perf_counter() - t0

    warmup = int(bench_cfg.get("warmup", 10))
    timing_model = benchmark_model_only(model, loader, device, warmup=warmup, amp=amp)
    timing_e2e = benchmark_end_to_end(model, loader, device, warmup=warmup, amp=amp)

    result = {
        "name": name,
        "accuracy": accuracy,
        "timing_model_only_ms": timing_model,
        "timing_end_to_end_ms": timing_e2e,
        "eval_wall_seconds": eval_wall_s,
        "config": {
            "model": model_name,
            "data_dir": data_dir,
            "limit": limit,
            "official_baseline": use_official,
            "preprocess": asdict(pre_cfg),
            "loader": loader_cfg,
            "benchmark": bench_cfg,
        },
        "env": {
            "device": describe(device),
            "amp_fp16": amp,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cvspeed": __version__,
        },
    }

    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, f"{name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    result["_saved_to"] = out_path
    return result
