"""해상도 스윕 실험 (연구 문서 R-Only 실험군).

baseline(공식 transform) + 해상도 224/192/160 cv2 경로를 차례로 실행하고,
정확도/속도를 한 표로 비교한다. baseline 대비 Top-1 하락 ≤ 0.5%p 표시.

    python scripts/run_resolution_sweep.py --config configs/default.yaml
    python scripts/run_resolution_sweep.py --config configs/default.yaml --limit 64
"""
from __future__ import annotations

import argparse
import copy
import os
import sys

import yaml

# src/ 를 import 경로에 추가 (설치 없이 실행 가능)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cvspeed.experiment import run_experiment  # noqa: E402

DEFAULT_SIZES = [224, 192, 160]
TOLERANCE_PP = 0.5  # Top-1 허용 하락폭(%p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sizes", type=int, nargs="*", default=DEFAULT_SIZES)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        base = yaml.safe_load(f)
    if args.limit is not None:
        base["limit"] = args.limit

    runs = []

    # 1) baseline: 모델 공식 transform
    bcfg = copy.deepcopy(base)
    bcfg["name"] = f"{base.get('name','exp')}__baseline_official"
    bcfg["official_baseline"] = True
    runs.append(("baseline(official)", run_experiment(bcfg, results_dir=args.out)))

    # 2) cv2 해상도 스윕
    for size in args.sizes:
        ccfg = copy.deepcopy(base)
        ccfg["name"] = f"{base.get('name','exp')}__r{size}"
        ccfg["official_baseline"] = False
        ccfg.setdefault("preprocess", {})
        ccfg["preprocess"]["out_size"] = size
        runs.append((f"cv2 r{size}", run_experiment(ccfg, results_dir=args.out)))

    base_top1 = runs[0][1]["accuracy"]["top1"]

    print("\n" + "=" * 78)
    print(f"{'실험':<22}{'top-1':>9}{'Δtop1':>9}{'model ms':>11}{'e2e ms':>10}{'판정':>10}")
    print("-" * 78)
    for label, res in runs:
        t1 = res["accuracy"]["top1"]
        d = t1 - base_top1
        mo = res["timing_model_only_ms"]["mean_ms"]
        e2e = res["timing_end_to_end_ms"]["mean_ms"]
        verdict = "-" if label.startswith("baseline") else ("PASS" if d >= -TOLERANCE_PP else "FAIL")
        print(f"{label:<22}{t1:>8.2f}%{d:>+8.2f}{mo:>11.2f}{e2e:>10.2f}{verdict:>10}")
    print("=" * 78)
    print(f"기준: baseline 대비 Top-1 하락 ≤ {TOLERANCE_PP}%p 이면 PASS\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
