"""scaffold 划分验收 CLI。

用法::

    # 验收组长给的正式划分
    python -m molbo.wp2.check_split --endpoint herg --split data/splits/herg_scaffold.json

    # 只生成先导划分并顺带验收（正式划分到位前自测用）
    python -m molbo.wp2.check_split --endpoint herg --pilot-split --write-pilot /tmp/herg_pilot.json

退出码：0 通过，1 不通过（有 problems）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data import ENDPOINTS, load_endpoint
from .splits import (
    DEFAULT_K_GRID,
    load_split,
    make_pilot_split,
    validate_split,
    write_report,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="scaffold 划分验收")
    p.add_argument("--endpoint", required=True, choices=sorted(ENDPOINTS))
    p.add_argument("--data-dir", default="data/tdc")
    p.add_argument("--split", help="正式划分 JSON 路径")
    p.add_argument("--pilot-split", action="store_true", help="用先导划分代替正式划分")
    p.add_argument("--write-pilot", help="把先导划分写到该路径")
    p.add_argument("--pilot-seed", type=int, default=0)
    p.add_argument("--index-base", type=int, choices=(0, 1), help="强制索引基准，默认自动检测")
    p.add_argument("--k", type=int, nargs="+", default=list(DEFAULT_K_GRID))
    p.add_argument("--out", help="验收报告 JSON 输出路径")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    molecules = load_endpoint(args.endpoint, args.data_dir)

    if args.pilot_split:
        split = make_pilot_split(molecules, seed=args.pilot_seed)
        print(f"[先导划分] seed={args.pilot_seed}，非正式划分，仅供流水线自测")
        if args.write_pilot:
            Path(args.write_pilot).parent.mkdir(parents=True, exist_ok=True)
            Path(args.write_pilot).write_text(
                json.dumps(split, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            print(f"[先导划分] 已写入 {args.write_pilot}")
    elif args.split:
        split = load_split(args.split)
    else:
        print("必须给 --split 或 --pilot-split", file=sys.stderr)
        return 2

    report = validate_split(
        split,
        molecules,
        endpoint=args.endpoint,
        index_base=args.index_base,
        k_grid=args.k,
    )
    print(report.render())
    if args.out:
        write_report(report, args.out)
        print(f"[报告] 已写入 {args.out}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
