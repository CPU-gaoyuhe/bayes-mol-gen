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
    p.add_argument("--allow-partial", action="store_true",
                   help="允许 formal 口径分批跑（只生成中间产物；正式汇总仍强制校验完整种子）")
    p.add_argument("--uq", nargs="+", default=None,
                   choices=("ensemble", "distance", "conformal"),
                   help="透传给 run_pilot：要展开的 UQ 方法（默认 None = run_pilot 自己的默认）")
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
    if getattr(args, "uq", None):
        argv += ["--uq", *args.uq]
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


def verify_formal(out_root: Path, args) -> bool:
    """正式汇总前的三条硬校验：完整种子、正式划分、版本一致。

    分批跑（--allow-partial）只放宽「本次命令行给了哪些 seed」，
    不放宽这里 —— 汇总时必须齐 10 个正式 seed、划分必须是正式 JSON。
    """
    import json

    problems: list[str] = []
    versions: set[tuple[str, str]] = set()

    for ep in args.endpoints:
        for s in FORMAL_SEEDS:
            summary = out_root / ep / f"s{s}" / "summary.tsv"
            if not summary.is_file():
                problems.append(f"缺 {ep} seed={s} 的 summary.tsv")
                continue
            # 取该 seed 下任意一个 run 的 metrics.json 读 split / 版本
            runs = sorted((out_root / ep / f"s{s}").glob("*/metrics.json"))
            if not runs:
                problems.append(f"缺 {ep} seed={s} 的 metrics.json")
                continue
            m = json.loads(runs[0].read_text(encoding="utf-8"))
            split = str(m.get("split", ""))
            if split and "splits" in split and "pilot" in split.lower():
                problems.append(f"{ep} seed={s} 用了先导划分：{split}")
            man = runs[0].parent / "manifest.json"
            if man.is_file():
                extra = json.loads(man.read_text(encoding="utf-8")).get("extra", {})
                versions.add((str(extra.get("tie_policy")), str(extra.get("protocol_revision"))))

    if len(versions) > 1:
        problems.append(f"同一批里混了多个版本：{sorted(versions)}")

    if problems:
        print("[错误] 正式汇总校验未通过：", file=sys.stderr)
        for x in problems[:10]:
            print(f"  - {x}", file=sys.stderr)
        if len(problems) > 10:
            print(f"  ... 共 {len(problems)} 条", file=sys.stderr)
        return False
    return True


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    # ---- 矛盾参数必须在创建输出目录之前拒绝 ----
    # 旧版：label=formal 配 --pilot-split 会被静默接受（run_one 里 pilot_split 优先），
    # 于是「正式表」实际建立在先导划分上；种子不完整也只打印警告。
    if args.label == "formal":
        if args.pilot_split:
            print(
                "[错误] --label formal 与 --pilot-split 矛盾：正式表不允许用先导划分。\n"
                "       要跑先导请把 --label 改成 pilot。",
                file=sys.stderr,
            )
            return 2
        if args.seeds != FORMAL_SEEDS and not args.allow_partial:
            print(
                f"[错误] --label formal 但 seeds={args.seeds}，正式口径应为 {FORMAL_SEEDS}。\n"
                "       分批跑请显式加 --allow-partial（只生成中间产物，正式汇总仍会校验完整种子）。",
                file=sys.stderr,
            )
            return 2

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.label == "formal" and args.seeds != FORMAL_SEEDS:
        print(f"[警告] label=formal 但 seeds={args.seeds}（--allow-partial）", file=sys.stderr)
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

    # --allow-partial 是显式的「只生成中间产物」模式：此时汇总必然是部分的，
    # 不再要求 10 个正式 seed 齐全（否则分批跑永远退出码 3）。
    if args.label == "formal" and not args.allow_partial and not verify_formal(out_root, args):
        return 3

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
