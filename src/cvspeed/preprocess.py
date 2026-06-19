"""OpenCV 기반 전처리.

연구 문서(docs/research_data_preprocessing.md)의 preprocess_image_cv2 를 모듈화한 것.
모든 함수는 BGR numpy 배열을 입력받아 RGB numpy 배열(HxWx3, uint8)을 반환한다.
정규화/Tensor 변환은 datasets.py 에서 처리한다(여기서는 픽셀 도메인 가공만).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class PreprocessConfig:
    """전처리 파라미터.

    out_size: 출력 정사각 한 변 크기(px). 축소가 핵심 속도 레버.
    use_gray: 그레이스케일 변환 후 3채널 복제 여부.
    denoise:  None | "gaussian" | "median" | "nlm"
    clahe:    지역 대비 향상 적용 여부.
    """

    out_size: int = 224
    use_gray: bool = False
    denoise: Optional[str] = None
    clahe: bool = False
    clip_limit: float = 2.0
    tile_grid_size: Tuple[int, int] = (8, 8)

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "PreprocessConfig":
        d = dict(d or {})
        if "tile_grid_size" in d and d["tile_grid_size"] is not None:
            d["tile_grid_size"] = tuple(d["tile_grid_size"])
        # 알 수 없는 키는 무시 (config 호환성)
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})


_VALID_DENOISE = {None, "gaussian", "median", "nlm"}


def preprocess_image_cv2(img_bgr: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """BGR 이미지를 받아 전처리된 RGB(uint8, out_size x out_size x 3) 반환."""
    if img_bgr is None or getattr(img_bgr, "size", 0) == 0:
        raise ValueError("입력 이미지가 비어 있습니다.")
    if cfg.denoise not in _VALID_DENOISE:
        raise ValueError(f"알 수 없는 denoise 옵션: {cfg.denoise!r}")

    # OpenCV는 기본 BGR이므로 모델 입력에 맞게 RGB로 변환한다.
    if cfg.use_gray:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    else:
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    if cfg.denoise == "gaussian":
        img = cv2.GaussianBlur(img, (3, 3), 0.8)
    elif cfg.denoise == "median":
        img = cv2.medianBlur(img, 3)
    elif cfg.denoise == "nlm":
        img = cv2.fastNlMeansDenoisingColored(img, None, 3, 3, 7, 21)

    if cfg.clahe:
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=cfg.clip_limit, tileGridSize=cfg.tile_grid_size
        )
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    h, w = img.shape[:2]
    # 축소에는 INTER_AREA, 확대에는 INTER_LINEAR (OpenCV 권장)
    interp = cv2.INTER_AREA if cfg.out_size < min(h, w) else cv2.INTER_LINEAR
    img = cv2.resize(img, (cfg.out_size, cfg.out_size), interpolation=interp)

    return np.ascontiguousarray(img)
