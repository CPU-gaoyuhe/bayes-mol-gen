"""A-1：把 ``records_uq/records.csv`` 汇总成描述性表（**不含 p 值**）。

口径纪律（《补加清单》§3）：本席不自行发布 p 值、不判定「显著」。
本脚本只给每格的 n 与均值；检验归组长侧。

用法::

    python -m molbo.wp2.uq_summary runs_incoming/A/wp2_uq_records
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="A-1 UQ 维度描述性汇总")
    ap.add_argument("records_dir", type=Path, help="含 records.csv 的目录")
    ap.add_argument("--out", type=Path, default=None, help="输出的 md 路径")
    a = ap.parse_args()

    src = a.records_dir / "records.csv"
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    if not rows:
        raise SystemExit(f"{src} 为空")

    uq_key = "uq" if "uq" in rows[0] else None
    if uq_key is None:
        raise SystemExit("records.csv 缺 uq 列（该表不是 A-1 产物）")

    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        cells[(r["endpoint"], r["uq"], r["strategy"], int(r["k"]))].append(r)

    lines = [
        "# A-1 UQ 维度描述性汇总",
        "",
        "> 实验 A（urica001）· **只有描述量，不含 p 值**（检验归组长侧）",
        "> 环境号 E2；划分 `configs/splits/*.json`（正式）；`tie_policy=seeded`。",
        "",
        f"来源：`{src.as_posix()}`（{len(rows)} 行）",
        "",
        "## 每格 n 与均值",
        "",
        "| 端点 | UQ | 选点臂 | K | n | hit_rate 均值 | excess_AURC 均值 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for key in sorted(cells):
        ep, uq, strat, k = key
        v = cells[key]
        hr = st.mean(float(x["hit_rate"]) for x in v)
        au = st.mean(float(x["excess_aurc"]) for x in v)
        lines.append(
            f"| {ep} | {uq} | {strat} | {k} | {len(v)} | {hr:.3f} | {au:+.4f} |"
        )

    lines += [
        "",
        "## 口径说明",
        "",
        "- `hit_rate` 是 top-K 命中率；`excess_AURC = AURC − (1 − 基线阳性率)`，**越小越好**。",
        "- 同一 `(端点, K)` 下的不同臂共享同一 test 集与 seed，可做配对比较；",
        "  配对检验方法由组长侧按预注册执行（双侧 Wilcoxon `zero_method=\"wilcox\"` + Holm）。",
        "- `random` 臂与 UQ 无关，只出现一次（`uq=na`），作为各 UQ 臂的共同基线。",
        "- 被排除的退化格（如 `mu_top@distance`）见各 run 的 `note` 与 `run_pilot.UQ_DEGENERATE`。",
    ]

    text = "\n".join(lines) + "\n"
    out = a.out or (a.records_dir / "aggregate.md")
    out.write_text(text, encoding="utf-8")
    print(f"[out] {out}  （{len(cells)} 格，{len(rows)} 行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
