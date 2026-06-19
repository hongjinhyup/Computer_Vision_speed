"""전처리/지표/설정 단위 테스트 (torch 불필요한 경량 테스트)."""
import numpy as np
import pytest

from cvspeed.preprocess import PreprocessConfig, preprocess_image_cv2
from cvspeed.metrics import topk_accuracy, classification_scores


def _synthetic_bgr(h=300, w=400):
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_basic_resize_shape_and_dtype():
    img = _synthetic_bgr()
    out = preprocess_image_cv2(img, PreprocessConfig(out_size=224))
    assert out.shape == (224, 224, 3)
    assert out.dtype == np.uint8


@pytest.mark.parametrize("size", [160, 192, 224])
def test_various_sizes(size):
    out = preprocess_image_cv2(_synthetic_bgr(), PreprocessConfig(out_size=size))
    assert out.shape == (size, size, 3)


@pytest.mark.parametrize("denoise", ["gaussian", "median", "nlm"])
def test_denoise_options(denoise):
    out = preprocess_image_cv2(
        _synthetic_bgr(), PreprocessConfig(out_size=128, denoise=denoise)
    )
    assert out.shape == (128, 128, 3)


def test_gray_produces_three_channels():
    out = preprocess_image_cv2(
        _synthetic_bgr(), PreprocessConfig(out_size=128, use_gray=True)
    )
    assert out.shape == (128, 128, 3)
    # 회색은 3채널이 동일해야 함
    assert np.array_equal(out[..., 0], out[..., 1])
    assert np.array_equal(out[..., 1], out[..., 2])


def test_clahe_runs():
    out = preprocess_image_cv2(
        _synthetic_bgr(), PreprocessConfig(out_size=128, clahe=True)
    )
    assert out.shape == (128, 128, 3)


def test_empty_input_raises():
    with pytest.raises(ValueError):
        preprocess_image_cv2(None, PreprocessConfig())


def test_invalid_denoise_raises():
    with pytest.raises(ValueError):
        preprocess_image_cv2(_synthetic_bgr(), PreprocessConfig(denoise="bogus"))


def test_config_from_dict_tuple_coercion():
    cfg = PreprocessConfig.from_dict(
        {"out_size": 160, "tile_grid_size": [4, 4], "unknown": 1}
    )
    assert cfg.out_size == 160
    assert cfg.tile_grid_size == (4, 4)


def test_topk_accuracy():
    # 2 샘플, 3 클래스. 첫째는 정답이 top1, 둘째는 top1 틀리고 top2 안에 있음
    logits = np.array([[0.1, 0.9, 0.0], [0.7, 0.2, 0.1]])
    targets = np.array([1, 1])
    acc = topk_accuracy(logits, targets, ks=(1, 2))
    assert acc["top1"] == 50.0
    assert acc["top2"] == 100.0


def test_classification_scores_perfect():
    preds = np.array([0, 1, 2, 1])
    targets = np.array([0, 1, 2, 1])
    s = classification_scores(preds, targets)
    assert s["f1_macro"] == pytest.approx(1.0)
