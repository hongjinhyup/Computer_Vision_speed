"""커맨드라인 진입점.

    python -m cvspeed.cli run --config configs/default.yaml
    python -m cvspeed.cli run --config configs/default.yaml --limit 8
"""
from __future__ import annotations

import argparse
import sys

import yaml

from .experiment import run_experiment


def _load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _print_summary(res: dict) -> None:
    acc = res["accuracy"]
    mo = res["timing_model_only_ms"]
    e2e = res["timing_end_to_end_ms"]
    print(f"\n=== {res['name']} ===")
    print(f"device      : {res['env']['device']}  (amp_fp16={res['env']['amp_fp16']})")
    print(f"samples     : {acc['num_samples']}")
    print(f"top-1 / top-5: {acc['top1']:.2f}% / {acc['top5']:.2f}%")
    print(f"f1 (macro)  : {acc['f1_macro']:.4f}")
    print(f"model-only  : mean {mo['mean_ms']:.2f} ms  p50 {mo['p50_ms']:.2f}  p95 {mo['p95_ms']:.2f}")
    print(f"end-to-end  : mean {e2e['mean_ms']:.2f} ms  p50 {e2e['p50_ms']:.2f}  p95 {e2e['p95_ms']:.2f}")
    print(f"saved       : {res.get('_saved_to')}\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="cvspeed")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="config 1개 실험 실행")
    p_run.add_argument("--config", required=True, help="yaml config 경로")
    p_run.add_argument("--limit", type=int, default=None, help="샘플 수 제한(스모크용)")
    p_run.add_argument("--out", default="results", help="결과 저장 디렉토리")

    args = parser.parse_args(argv)

    if args.cmd == "run":
        cfg = _load_config(args.config)
        if args.limit is not None:
            cfg["limit"] = args.limit
        res = run_experiment(cfg, results_dir=args.out)
        _print_summary(res)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
