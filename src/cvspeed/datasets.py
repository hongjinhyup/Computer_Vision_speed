"""ImageNet val 로더 — cv2 전처리 파이프라인 + ImageNet 정규화.

폴더 레이아웃은 표준 ImageFolder: <root>/<wnid>/<img>.JPEG
중요: 폴더명을 wnid(n01440764 ...)로 두면 알파벳 정렬 순서가
TorchVision 사전학습 모델의 표준 클래스 인덱스 순서와 일치한다. → 라벨 매핑 정확.

두 가지 경로:
- cv2 경로(기본): PreprocessConfig 로 픽셀 가공 후 정규화 (실험 대상)
- official 경로: 모델의 공식 transform 사용 (baseline 정의용)
"""
from __future__ import annotations

import os
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .preprocess import PreprocessConfig, preprocess_image_cv2

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_EXTS = (".jpeg", ".jpg", ".png", ".bmp")


def _list_samples(root: str) -> Tuple[List[Tuple[str, int]], List[str]]:
    """(경로, 라벨) 목록과 정렬된 클래스명 목록 반환."""
    if not os.path.isdir(root):
        raise FileNotFoundError(
            f"데이터 디렉토리가 없습니다: {root}\n"
            "ImageFolder 형식(<root>/<wnid>/*.JPEG)으로 배치하세요. README 참고."
        )
    classes = sorted(
        d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))
    )
    if not classes:
        raise FileNotFoundError(f"{root} 아래에 클래스 폴더가 없습니다.")
    class_to_idx = {c: i for i, c in enumerate(classes)}
    samples: List[Tuple[str, int]] = []
    for c in classes:
        cdir = os.path.join(root, c)
        for fn in sorted(os.listdir(cdir)):
            if fn.lower().endswith(_EXTS):
                samples.append((os.path.join(cdir, fn), class_to_idx[c]))
    if not samples:
        raise FileNotFoundError(f"{root} 아래에 이미지가 없습니다.")
    return samples, classes


class CvImageNetDataset(Dataset):
    """cv2 로 읽어 PreprocessConfig 적용 후 정규화된 (C,H,W) float tensor 반환."""

    def __init__(
        self,
        root: str,
        pre_cfg: PreprocessConfig,
        limit: Optional[int] = None,
    ):
        samples, classes = _list_samples(root)
        if limit is not None:
            samples = samples[:limit]
        self.samples = samples
        self.classes = classes
        self.pre_cfg = pre_cfg

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)  # 항상 3채널 BGR
        if img_bgr is None:
            raise RuntimeError(f"이미지를 읽지 못했습니다: {path}")
        rgb = preprocess_image_cv2(img_bgr, self.pre_cfg)  # uint8 HxWx3
        arr = rgb.astype(np.float32) / 255.0
        arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).contiguous()
        return tensor, label


class OfficialTransformDataset(Dataset):
    """모델 공식 transform(PIL 기반)을 적용 — baseline 정의용."""

    def __init__(self, root: str, transform: Callable, limit: Optional[int] = None):
        samples, classes = _list_samples(root)
        if limit is not None:
            samples = samples[:limit]
        self.samples = samples
        self.classes = classes
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        # PIL 모듈을 인스턴스에 저장하면 spawn 워커에서 pickle 불가 → 여기서 import
        from PIL import Image

        path, label = self.samples[idx]
        with Image.open(path) as im:
            im = im.convert("RGB")
            tensor = self.transform(im)
        return tensor, label


def build_loader(
    root: str,
    pre_cfg: PreprocessConfig,
    *,
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
    limit: Optional[int] = None,
    official_transform: Optional[Callable] = None,
) -> DataLoader:
    """실험용 DataLoader 생성. official_transform 주면 baseline 경로 사용."""
    if official_transform is not None:
        ds: Dataset = OfficialTransformDataset(root, official_transform, limit=limit)
    else:
        ds = CvImageNetDataset(root, pre_cfg, limit=limit)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
