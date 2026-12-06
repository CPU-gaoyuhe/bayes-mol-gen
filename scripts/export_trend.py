"""导出主矩阵趋势数据（每个 run × 每个预算的末步 best）。

以 manifest 顶层字段为权威来源（method/oracle/seed/budget），不做目录名解析
（oracle 名含数字：drd2/jnk3/gsk3b，目录名正则容易切错）。
只认 `runs/lead_m1_*` 与 `runs/lead_b1000_*` 目录（不含 verify/smoke 等旁路 run），
只收官方 seed 与 status=ok。

预算分两层（Amendment A6）：
- KEY：20/50/100/200/500，正式检验预算，写 trend_main.csv / trend_summary.csv，语义不变。
- EXT_KEY：1000，事后描述性扩展，单独写 trend_b1000.csv / trend_summary_b1000.csv，
  永不进入检验族，也不与 KEY 混算。
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

OFFICIAL = tuple(range(1000, 1010))
# 正式检验预算（Amendment A6：B=1000 属事后描述性扩展，永不进入检验族）
KEY = (20, 50, 100, 200, 500)
# 描述性扩展预算：单独成表
EXT_KEY = (1000,)
DIR_PATTERNS = ("runs/lead_m1_*", "runs/lead_b1000_*")


def main() -> int:
    out_dir = "deliver/stats"
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    skipped = {"no_files": 0, "bad_status": 0, "not_official_seed": 0, "non_key_budget": 0, "truncated": 0}
    for d in sorted({p for pat in DIR_PATTERNS for p in glob.glob(pat)}):
        if not os.path.isdir(d):
            skipped["no_files"] += 1
            continue
        name = os.path.basename(d)
        mp = os.path.join(d, "metrics.parquet")
        mf = os.path.join(d, "manifest.json")
        if not (os.path.isfile(mp) and os.path.isfile(mf)):
            skipped["no_files"] += 1
            continue
        man = json.load(open(mf, encoding="utf-8"))
        method = str(man["method"])
        oracle = str(man["oracle"])
        budget = int(man["budget"])
        seed = int(man["seed"])
        if man.get("status") != "ok":
            skipped["bad_status"] += 1
            continue
        if seed not in OFFICIAL:
            skipped["not_official_seed"] += 1
            continue
        if budget not in KEY and budget not in EXT_KEY:
            skipped["non_key_budget"] += 1
            continue
        df = pd.read_parquet(mp)
        last = df.loc[df["step"].idxmax()]
        if int(last["step"]) != budget:
            skipped["truncated"] += 1
            print("[WARN] %s 末步 %d != %d" % (name, int(last["step"]), budget))
            continue
        # metrics 与 manifest 的一致性（不静默容忍）
        if str(last["method"]) != method or str(last["oracle"]) != oracle or int(last["seed"]) != seed:
            return sys.exit("[FAIL] %s: metrics 与 manifest 的 method/oracle/seed 不一致" % name)
        rows.append(dict(oracle=oracle, method=method, seed=seed, budget=budget, best=float(last["best_so_far"])))

    if not rows:
        return sys.exit("[FAIL] 没读到任何 run")
    t = pd.DataFrame(rows).sort_values(["oracle", "method", "budget", "seed"]).reset_index(drop=True)
    print("rows", len(t), "skipped", {k: v for k, v in skipped.items() if v})
    print("cells", t.groupby(["oracle", "method", "budget"]).size().unstack(fill_value=0).to_string())

    # 同一 (oracle, method, seed, budget) 只能有一条：`lead_m1_*_b1000_*` 空壳与 `lead_b1000_*`
    # 若同时带 metrics.parquet 会重复计数，这里显式否决，不静默去重。
    dup = t.duplicated(subset=["oracle", "method", "seed", "budget"], keep=False)
    if bool(dup.any()):
        print("[FAIL] 重复键（同一 oracle/method/seed/budget 出现多条）：")
        print(t.loc[dup, ["oracle", "method", "seed", "budget"]].to_string())
        return 1

    t_formal = t[t["budget"].isin(KEY)].reset_index(drop=True)
    t_desc = t[t["budget"].isin(EXT_KEY)].reset_index(drop=True)

    for frame, budgets, label in ((t_formal, KEY, "正式"), (t_desc, EXT_KEY, "描述性 B=1000")):
        if frame.empty:
            print("[WARN] %s 层没有任何 run" % label)
            continue
        g = frame.groupby(["oracle", "method", "budget"])["seed"].nunique()
        if (g != 10).any():
            print("[FAIL] %s 单元格 seed 数不是 10：" % label)
            print(g[g != 10])
            return 1
        expect = len(frame["oracle"].unique()) * len(frame["method"].unique()) * len(budgets)
        if len(g) != expect:
            print("[FAIL] %s 单元格数 %d != 期望 %d" % (label, len(g), expect))
            return 1

    def _summary(frame):
        return (
            frame.groupby(["oracle", "method", "budget"], as_index=False)["best"]
            .agg(n="count", mean="mean", sd=lambda s: float(np.std(s.to_numpy(), ddof=1)), min="min", max="max")
            .sort_values(["oracle", "method", "budget"])
        )

    t_formal.to_csv(os.path.join(out_dir, "trend_main.csv"), index=False, encoding="utf-8")
    summ = _summary(t_formal)
    summ.to_csv(os.path.join(out_dir, "trend_summary.csv"), index=False, encoding="utf-8")

    if not t_desc.empty:
        # Amendment A6：B=1000 为事后描述性扩展，单独成表，不得与 KEY 混算、不得进入检验族。
        t_desc.assign(family="descriptive_a6").to_csv(
            os.path.join(out_dir, "trend_b1000.csv"), index=False, encoding="utf-8"
        )
        _summary(t_desc).to_csv(os.path.join(out_dir, "trend_summary_b1000.csv"), index=False, encoding="utf-8")

    for oracle, sub in summ.groupby("oracle"):
        piv = sub.pivot(index="budget", columns="method", values="mean").round(4)
        print("\n[%s] mean best_so_far" % oracle)
        print(piv.to_string())
    print("\n[ok] deliver/stats/trend_{main,summary}.csv（B=1000 另出 trend_b1000.csv / trend_summary_b1000.csv）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
