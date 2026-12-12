"""预算扫描族（A8）统计：把 B∈{20,50,200} 从"未检验"提升为"检验点"。

**不修改 `molbo/stats.py`（冻结文件）**，只在进程内覆写模块常量
``KEY_BUDGETS``，随后复用其 ``load_runs`` / ``align_pair`` / ``compare_one`` /
``holm_family`` —— 即与主表**完全相同**的估计量、bootstrap 与 Holm 实现，
避免任何重写导致的数值分叉。

族声明：**每个方法对内部** 5 oracle × 3 预算 = m=15（与主表"每方法对 m=10"
的结构同构）。n=10 双侧 Wilcoxon 最小可达 p=2/2^10≈1.953e-3，
Holm 首要阈值 α/m=0.05/15=3.33e-3 > 1.953e-3 ⇒ **仍可能拒绝**（m≤25 为数学上限）。

用法：
    python -m molbo.stats_sweep --runs runs --out deliver/stats
"""

from __future__ import annotations

import argparse
import json
import os

import molbo.stats as S

SWEEP_BUDGETS = (20, 50, 200)     # A8 预算扫描族
FAMILY_NAME = "budget_sweep_a8"
OUT_CSV = "stats_sweep.csv"
OUT_JSON = "stats_sweep.json"

COLS = [
    "method_a", "method_b", "oracle", "budget", "n",
    "n_positive", "n_negative", "mean_x", "mean_y",
    "delta_mean", "delta_ci_lo", "delta_ci_hi",
    "p_wilcoxon", "p_holm", "reject_holm", "family_size",
    "p_pos", "cliff_delta", "r_rank_biserial", "note",
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="A8 预算扫描族：B∈{20,50,200} 配对检验")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="deliver/stats")
    ap.add_argument("--refstats", default="configs/oracle_refstats.json")
    ap.add_argument("--n-boot", type=int, default=S.N_BOOT)
    args = ap.parse_args(argv)

    # 唯一的"接线"：把 Holm 族的预算范围从冻结的 (100,500) 换成扫描族。
    # 这是进程内属性覆写，磁盘上的 stats.py 字节不变（可自行 diff 验证）。
    assert S.KEY_BUDGETS == (100, 500), f"上游已改动：{S.KEY_BUDGETS}"
    S.KEY_BUDGETS = SWEEP_BUDGETS

    df = S.load_runs(args.runs)
    have = sorted(df["budget"].unique().tolist())
    missing = [b for b in SWEEP_BUDGETS if b not in have]
    if missing:
        raise SystemExit(f"[FAIL] 扫描族预算缺 run：{missing}（现有 {have}）")

    tbl = S.build_table(df, refstats=S.load_refstats(args.refstats), n_boot=args.n_boot)
    tbl = tbl[COLS].copy()
    tbl["family"] = FAMILY_NAME
    tbl["holm_alpha"] = S.HOLM_ALPHA

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, OUT_CSV)
    tbl.to_csv(csv_path, index=False, encoding="utf-8")

    per_pair = tbl.groupby(["method_a", "method_b"])["p_holm"].count().to_dict()
    meta = {
        "family": FAMILY_NAME,
        "budgets": list(SWEEP_BUDGETS),
        "oracles": sorted(df["oracle"].unique().tolist()),
        "methods": sorted(df["method"].unique().tolist()),
        "n_seeds": int(df["seed"].nunique()),
        "family_size_per_method_pair": int(max(tbl["family_size"])),
        "holm_alpha": S.HOLM_ALPHA,
        "min_attainable_p_two_sided_n10": 2 / 2 ** 10,
        "holm_first_threshold": S.HOLM_ALPHA / int(max(tbl["family_size"])),
        "max_family_size_for_rejection": 25,
        "cells": int(len(tbl)),
        "reject": int((tbl["reject_holm"] == True).sum()),
        "fail": int((tbl["reject_holm"] == False).sum()),
        "na": int(tbl["reject_holm"].isna().sum()),
        "counts_per_pair": {f"{a}|{b}": int(c) for (a, b), c in per_pair.items()},
        "note": (
            "A8 事后族扩展：run 由冻结流水线在 12/10 前产出，"
            "仅**分析阶段**由 {100,500} 扩到 {20,50,200}；主族 m=10 不变、独立校正。"
            "扩展方向保守（族变大 ⇒ 更难拒绝），不放大第一类错误。"
        ),
    }
    with open(os.path.join(args.out, OUT_JSON), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2, default=str)

    print(f"[out] {csv_path}  cells={len(tbl)}  reject={meta['reject']} "
          f"fail={meta['fail']} na={meta['na']}")
    rej = tbl[tbl["reject_holm"] == True]
    print(f"[reject] {len(rej)} 格：")
    for _, r in rej.iterrows():
        print(f"  {r['method_a']}−{r['method_b']} @ {r['oracle']}/B={r['budget']}  "
              f"Δ={r['delta_mean']:+.4f}  p={r['p_wilcoxon']:.6f}  p_holm={r['p_holm']:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
