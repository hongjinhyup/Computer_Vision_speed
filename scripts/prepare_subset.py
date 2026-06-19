"""ImageNet val 폴더에서 클래스당 N장 subset 구성.

원본 ImageFolder(<src>/<wnid>/*.JPEG)에서 클래스마다 앞쪽 N장을 골라
<dst>/<wnid>/ 로 복사(또는 심볼릭 링크)한다.

    python scripts/prepare_subset.py --src /path/to/imagenet/val \
        --dst data/imagenet_val --per-class 10
"""
from __future__ import annotations

import argparse
import os
import shutil

_EXTS = (".jpeg", ".jpg", ".png", ".bmp")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="원본 ImageNet val 디렉토리")
    ap.add_argument("--dst", default="data/imagenet_val", help="출력 디렉토리")
    ap.add_argument("--per-class", type=int, default=10, help="클래스당 이미지 수")
    ap.add_argument("--link", action="store_true", help="복사 대신 심볼릭 링크")
    ap.add_argument("--max-classes", type=int, default=None, help="클래스 수 제한")
    args = ap.parse_args()

    if not os.path.isdir(args.src):
        raise SystemExit(f"원본 디렉토리가 없습니다: {args.src}")

    classes = sorted(
        d for d in os.listdir(args.src) if os.path.isdir(os.path.join(args.src, d))
    )
    if args.max_classes:
        classes = classes[: args.max_classes]

    total = 0
    for c in classes:
        src_dir = os.path.join(args.src, c)
        dst_dir = os.path.join(args.dst, c)
        os.makedirs(dst_dir, exist_ok=True)
        files = sorted(
            f for f in os.listdir(src_dir) if f.lower().endswith(_EXTS)
        )[: args.per_class]
        for f in files:
            s = os.path.join(src_dir, f)
            d = os.path.join(dst_dir, f)
            if os.path.exists(d):
                continue
            if args.link:
                os.symlink(os.path.abspath(s), d)
            else:
                shutil.copy2(s, d)
            total += 1

    print(f"완료: {len(classes)}개 클래스, 총 {total}장 → {args.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
