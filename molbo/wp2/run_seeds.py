"""WP2 多 seed 编排：对每个 (端点, seed) 调一次 :mod:`run_pilot`，再汇总。

为什么不改 ``run_pilot.py``
--------------------------
单 seed 那条路径已经有 30 项单测覆盖，重构它只为了循环没有收益。
这里做纯编排：逐 (端点, seed) 调用同一个入口，产物仍是每组一份 ``RunRecord``，
汇总只是把各 seed 的 ``summary.tsv`` 拼起来做**描述性**统计。

**不做任何检验**。配对 Wilcoxon / Holm / bootstrap 是组长单点执行的事，
本脚本只给 mean/median 与逐 seed 明细，供看趋势与核对管线。

种子口径
--------
``--seeds 0 1 2 3 4`` 是**预跑种子**，产物必须标 ``pilot``，不进主表。
正式表用 ``--seeds 1000 ... 1009``，且必须在预注册签字之后。
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path
from typing import List

import numpy as np

from . import run_pilot

PILOT_SEEDS = [0, 1, 2, 3, 4]
FORMAL_SEEDS = list(range(1000, 1010))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="WP2 多 seed 编排")
    p.add_argument("--endpoints", nargs="+", default=["bbb_martins", "herg"])
    p.add_argument("--seeds", type=int, nargs="+", default=PILOT_SEEDS)
    p.add_argument("--data-dir", default="data/tdc")
    p.add_argument("--split-dir", default="configs/splits")
    p.add_argument("--pilot-split", action="store_true", help="没有正式划分时才用")
    p.add_argument("--k", type=int, nargs="+", default=[10, 25, 50, 100])
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--members", type=int, default=5)
    # 回归端点（Caco2）必须显式给阈值——data.py 不提供默认值，这是刻意的显式失败
    p.add_argument("--hit-threshold", type=float, default=None)
    p.add_argument("--hit-direction", default="ge", choices=("ge", "le"))
    p.add_argument("--out", default="runs_online/A_wp2_pilot")
    p.add_argument("--label", default="pilot", help="写入汇总的行标签")
    p.add_argument("--quiet", action="store_true", help="不打印单 seed 日志")
    return p


def run_one(args, endpoint: str, seed: int, out_root: Path) -> bool:
    argv: List[str] = [
        "--endpoint", endpoint,
        "--data-dir", args.data_dir,
        "--seed", str(seed),
        "--k", *[str(k) for k in args.k],
        "--alpha", str(args.alpha),
        "--members", str(args.members),
    ]
    if args.hit_threshold is not None:
        argv += ["--hit-threshold", str(args.hit_threshold),
                 "--hit-direction", args.hit_direction]
    argv += [
        "--out", str(out_root / endpoint / f"s{seed}"),
    ]
    split = Path(args.split_dir) / f"{endpoint}.json"
    if args.pilot_split:
        argv.append("--pilot-split")
    elif not split.is_file():
        # **不允许静默退回先导划分**：那会让 --label formal 的汇总实际建立在
        # 先导划分上，而且不报错。缺文件时必须显式失败。
        print(
            f"[错误] 缺正式划分 {split}。\n"
            "       若确实要用先导划分，请显式传 --pilot-split 并把 --label 改成 pilot；\n"
            "       正式表不允许在先导划分上产出。",
            file=sys.stderr,
        )
        return False
    else:
        argv += ["--split", str(split)]

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf if args.quiet else sys.stdout):
            rc = run_pilot.main(argv)
    except SystemExit as exc:  # run_pilot 用 SystemExit 表达非零
        rc = int(exc.code or 0)
    if rc != 0:
        print(f"  [失败] {endpoint} seed={seed} rc={rc}")
        return False
    return True


def collect(out_root: Path, endpoints, seeds, label: str):
    import csv

    rows = []
    for ep in endpoints:
        for s in seeds:
            path = out_root / ep / f"s{s}" / "summary.tsv"
            if not path.is_file():
                continue
            with path.open(encoding="utf-8") as fh:
                for r in csv.DictReader(fh, delimiter="\t"):
                    r.update(endpoint=ep, seed=s, label=label)
                    rows.append(r)
    return rows


def summarise(rows) -> str:
    if not rows:
        return "（无数据）"
    groups = {}
    for r in rows:
        groups.setdefault((r["endpoint"], r["strategy"]), []).append(r)

    lines = [
        "| 端点 | 策略 | K | n_seed | hit_rate 均值 | excess AURC 均值 | EF 均值 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (ep, strat), items in sorted(groups.items()):
        by_k = {}
        for r in items:
            by_k.setdefault(int(r["K"]), []).append(r)
        for k in sorted(by_k):
            batch = by_k[k]
            hr = float(np.mean([float(b["hit_rate"]) for b in batch]))
            au = float(np.mean([float(b["excess_aurc"]) for b in batch]))
            ef = float(np.mean([float(b["EF"]) for b in batch]))
            lines.append(
                f"| {ep} | {strat} | {k} | {len(batch)} | {hr:.3f} | {au:+.4f} | {ef:.3f} |"
            )
    return "\n".join(lines)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.label == "formal" and args.seeds != FORMAL_SEEDS:
        print(f"[警告] label=formal 但 seeds={args.seeds}，正式口径应为 {FORMAL_SEEDS}", file=sys.stderr)
    if args.label != "formal" and any(s >= 1000 for s in args.seeds):
        print(
            "[警告] 用了正式种子区间但 label 不是 formal —— 这等于先看结果再冻结，"
            "预注册会失效。",
            file=sys.stderr,
        )

    total = len(args.endpoints) * len(args.seeds)
    done = 0
    ok = 0
    for ep in args.endpoints:
        for s in args.seeds:
            done += 1
            print(f"[{done}/{total}] {ep} seed={s}", flush=True)
            if run_one(args, ep, s, out_root):
                ok += 1

    rows = collect(out_root, args.endpoints, args.seeds, args.label)
    all_csv = out_root / "aggregate.csv"
    if rows:
        import csv

        with all_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
            w.writeheader()
            w.writerows(rows)

    table = summarise(rows)
    (out_root / "aggregate.md").write_text(
        f"# WP2 汇总（{args.label}）\n\n"
        f"- 端点：{', '.join(args.endpoints)}\n"
        f"- seeds：{args.seeds}\n"
        f"- 成功 run：{ok}/{total}\n\n{table}\n"
        "> 仅为描述性均值；配对检验由组长单点执行。\n",
        encoding="utf-8",
    )
    print(f"\n成功 {ok}/{total}。汇总：{all_csv}\n")
    print(table)
    return 0 if ok == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
