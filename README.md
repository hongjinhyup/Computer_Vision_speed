# cvspeed — 데이터 전처리 기반 이미지 인식 추론 속도 개선

이미지 전처리(해상도 축소·크롭·denoise·CLAHE 등)로 **정확도를 거의 유지하면서 추론 속도를 줄이는** 실험 하니스.
사양·배경은 [docs/research_data_preprocessing.md](docs/research_data_preprocessing.md) 참고.

## 핵심 아이디어

- **가장 큰 속도 레버 = 입력 해상도 축소** (224→192→160). 정확도 허용 하락폭(Top-1 ≤ 0.5%p) 안에서 가장 빠른 조합을 고른다.
- **기준선(baseline)** = "전처리 없음"이 아니라 *모델이 요구하는 최소 전처리*(TorchVision 공식 transform).
- **시간은 두 종류로 분리** 측정: 모델 순수 추론 시간 vs 엔드투엔드 시간.
- **denoise/CLAHE는 데이터가 실제로 나쁠 때만** 보조로 사용 (기본은 후순위).

## 설치

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .            # cvspeed 패키지 + 의존성
pip install -e ".[dev]"     # 테스트까지 (pytest)
```

> 로컬 Mac은 CPU/MPS, Colab은 GPU(CUDA). 벤치마크 코드는 device를 자동감지한다.

## 데이터 준비 (ImageNet val subset)

`data/imagenet_val/` 에 ImageFolder 형식으로 배치한다:

```
data/imagenet_val/
  n01440764/ILSVRC2012_val_00000293.JPEG ...
  n01443537/...
```

> 폴더명을 wnid로 두면 알파벳 정렬이 TorchVision 표준 클래스 인덱스와 일치해 라벨 매핑이 정확하다.

원본 val 폴더가 있으면 클래스당 N장 subset 구성:

```bash
python scripts/prepare_subset.py --src /path/to/imagenet/val --dst data/imagenet_val --per-class 10
```

데이터 출처 2가지:
1. **Colab + HuggingFace** `datasets` 의 `imagenet-1k` val (gated, 토큰 필요)
2. 보유한 ImageNet val 폴더를 수동 배치

## 사용법

```bash
# 단위 테스트 (데이터/torch 추론 불필요한 경량 테스트)
pytest

# 스모크 테스트 (샘플 몇 장으로 파이프라인 끝까지 확인)
python -m cvspeed.cli run --config configs/default.yaml --limit 16

# 해상도 스윕 실험 (baseline + 224/192/160 비교 표)
python scripts/run_resolution_sweep.py --config configs/default.yaml
```

Colab GPU 실행은 [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb) 사용.

## 구조

```
src/cvspeed/   preprocess · device · benchmark · models · metrics · datasets · experiment · cli
scripts/       prepare_subset.py · run_resolution_sweep.py
configs/       default.yaml (실험 1군 = config 1개)
results/       실험 결과 json (gitignore)
docs/          연구 문서(사양서)
```

## 결과 해석

각 실험은 `results/<name>.json` 에 정확도(top-1/5, f1) + model-only/end-to-end 시간 + 환경(device, torch 버전 등)을 함께 기록한다.
스윕 스크립트는 baseline 대비 Top-1 하락이 0.5%p 이내면 `PASS`로 표시한다.

## 로드맵 (범위 밖)

객체 탐지(YOLO/COCO) 확장 · denoise/CLAHE noisy-subset 실험 · ONNX/TensorRT 배포 비교 · 학습형 리사이저.
