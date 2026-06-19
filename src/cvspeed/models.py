"""TorchVision 사전학습 모델 팩토리.

각 모델의 공식 weights enum을 사용한다. 공식 transform(meta)이 곧
"모델이 요구하는 최소 전처리"(= baseline 정의)다.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torchvision.models as tvm

_REGISTRY = {
    "resnet50": (tvm.resnet50, tvm.ResNet50_Weights.IMAGENET1K_V2),
    "mobilenet_v3_small": (
        tvm.mobilenet_v3_small,
        tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
    ),
    "efficientnet_b0": (
        tvm.efficientnet_b0,
        tvm.EfficientNet_B0_Weights.IMAGENET1K_V1,
    ),
}


def available_models() -> Tuple[str, ...]:
    return tuple(_REGISTRY.keys())


def build_model(name: str) -> torch.nn.Module:
    """사전학습 가중치를 로드한 eval 모드 모델 반환."""
    if name not in _REGISTRY:
        raise ValueError(
            f"알 수 없는 모델: {name!r}. 사용 가능: {available_models()}"
        )
    ctor, weights = _REGISTRY[name]
    model = ctor(weights=weights)
    model.eval()
    return model


def get_weights(name: str):
    """공식 weights enum 반환 (official transform/meta 접근용)."""
    if name not in _REGISTRY:
        raise ValueError(f"알 수 없는 모델: {name!r}")
    return _REGISTRY[name][1]
