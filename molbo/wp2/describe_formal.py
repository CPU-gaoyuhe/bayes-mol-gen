"""WP2 正式表的**描述性**配对汇总（不产生任何检验）。

预注册规定 A 席只出描述性汇总；配对 Wilcoxon、Holm、bootstrap CI、``P(Δ>0)``
由组长单点执行。本模块只算：配对中位差、极差、胜/平/负计数。

输入是 ``run_seeds`` 产出的 ``aggregate.csv``（逐 seed × 策略 × K 一行）。

用法::

    python -m molbo.wp2.describe_formal runs_online/A_wp2_formal/aggregate.csv
    python -m molbo.wp2.describe_formal ... --out 结果.md
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EPS = 1e-12


def _load(path: Path):
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if not rows:
        raise SystemExit(f"{path} 为空")
    return rows


def _value(row, metric):
    return float(row["hit_rate"] if metric == "hit" else row["excess_aurc"])


def paired(rows, endpoint, metric, k, a, b):
    """按 seed 配对求差 ``a − b``；``k=None`` 时按 seed 去重（AURC 与 K 无关）。"""
    got = defaultdict(dict)
    for r in rows:
        if r["endpoint"] != endpoint:
            continue
        if k is not None and int(r["K"]) != k:
            continue
        if r["strategy"] not in (a, b):
            continue
        got[int(r["seed"])][r["strategy"]] = _value(r, metric)
    return [d[a] - d[b] for d in got.values() if a in d and b in d]


def describe(diffs, higher_better):
    if not diffs:
        return None
    if higher_better:
        wins = sum(1 for d in diffs if d > EPS)
        losses = sum(1 for d in diffs if d < -EPS)
    else:
        wins = sum(1 for d in diffs if d < -EPS)
        losses = sum(1 for d in diffs if d > EPS)
    return (
        st.median(diffs),
        min(diffs),
        max(diffs),
        wins,
        len(diffs) - wins - losses,
        losses,
    )


def build(rows, a="calibrated_ucb", b="ucb"):
    endpoints = sorted({r["endpoint"] for r in rows})
    ks = sorted({int(r["K"]) for r in rows})
    out = []
    out.append("# WP2 正式表 · 描述性配对汇总")
    out.append("")
    out.append(f"- 端点：{', '.join(endpoints)}")
    out.append(f"- 种子：{sorted({int(r['seed']) for r in rows})}")
    out.append(f"- 比较：`{a}` − `{b}`")
    out.append("- **只有描述性统计**（配对中位差 / 极差 / 胜·平·负）。")
    out.append("  配对 Wilcoxon、Holm 校正、bootstrap CI、`P(Δ>0)` 由组长单点执行。")
    out.append("")

    for metric, title, higher in (
        ("hit", "hit rate@K（越大越好）", True),
        ("aurc", "excess AURC（越小越好）", False),
    ):
        out.append(f"### {title}")
        out.append("")
        out.append("| 端点 | K | n | 中位差 | 最小 | 最大 | 胜/平/负 |")
        out.append("|---|---:|---:|---:|---:|---:|---:|")
        for ep in endpoints:
            for k in ([None] if metric == "aurc" else ks):
                d = paired(rows, ep, metric, k, a, b)
                r = describe(d, higher)
                if r is None:
                    continue
                med, lo, hi, w, t, l = r
                out.append(
                    f"| {ep} | {'—' if k is None else k} | {len(d)} | "
                    f"{med:+.4f} | {lo:+.4f} | {hi:+.4f} | {w}/{t}/{l} |"
                )
        out.append("")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="WP2 描述性配对汇总")
    ap.add_argument(
        "csv",
        nargs="?",
        default=str(ROOT / "runs_online" / "A_wp2_formal" / "aggregate.csv"),
    )
    ap.add_argument("--a", default="calibrated_ucb")
    ap.add_argument("--b", default="ucb")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    path = Path(a.csv)
    if not path.is_file():
        raise SystemExit(f"找不到 {path}；先跑 run_seeds 生成 aggregate.csv")
    text = build(_load(path), a.a, a.b)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
        print(f"\n[输出] {a.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
