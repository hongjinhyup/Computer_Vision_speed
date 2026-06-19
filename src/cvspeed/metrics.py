"""정확도 지표 — top-1/top-5 직접 계산, precision/recall/f1 은 sklearn."""
from __future__ import annotations

from typing import Dict, List

import numpy as np


def topk_accuracy(logits: np.ndarray, targets: np.ndarray, ks=(1, 5)) -> Dict[str, float]:
    """logits: (N, C), targets: (N,). top-k accuracy(%) 반환."""
    if logits.ndim != 2:
        raise ValueError("logits 는 (N, C) 형태여야 합니다.")
    maxk = max(ks)
    # 내림차순 상위 maxk 인덱스
    topk = np.argsort(-logits, axis=1)[:, :maxk]
    correct = topk == targets[:, None]
    out = {}
    for k in ks:
        out[f"top{k}"] = float(correct[:, :k].any(axis=1).mean() * 100.0)
    return out


def classification_scores(
    preds: np.ndarray, targets: np.ndarray
) -> Dict[str, float]:
    """precision/recall/f1 (macro, weighted). sklearn 사용."""
    from sklearn.metrics import precision_recall_fscore_support

    p_m, r_m, f_m, _ = precision_recall_fscore_support(
        targets, preds, average="macro", zero_division=0
    )
    p_w, r_w, f_w, _ = precision_recall_fscore_support(
        targets, preds, average="weighted", zero_division=0
    )
    return {
        "precision_macro": float(p_m),
        "recall_macro": float(r_m),
        "f1_macro": float(f_m),
        "precision_weighted": float(p_w),
        "recall_weighted": float(r_w),
        "f1_weighted": float(f_w),
    }
