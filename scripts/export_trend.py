"""导出主矩阵趋势数据（每个 run × 每个预算的末步 best）。

以 manifest 顶层字段为权威来源（method/oracle/seed/budget），不做目录名解析
（oracle 名含数字：drd2/jnk3/gsk3b，目录名正则容易切错）。
只认 `runs/lead_m1_*` 目录（不含 verify/smoke 等旁路 run），只收官方 seed 与 status=ok。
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
KEY = (20, 50, 100, 200, 500)


def main() -> int:
    out_dir = "deliver/stats"
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    skipped = {"no_files": 0, "bad_status": 0, "not_official_seed": 0, "non_key_budget": 0, "truncated": 0}
    for d in sorted(glob.glob("runs/lead_m1_*")):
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
        if budget not in KEY:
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

    g = t.groupby(["oracle", "method", "budget"])["seed"].nunique()
    if (g != 10).any():
        print("[FAIL] 单元格 seed 数不是 10：")
        print(g[g != 10])
        return 1
    expect = len(t["oracle"].unique()) * len(t["method"].unique()) * len(KEY)
    if len(g) != expect:
        print("[FAIL] 单元格数 %d != 期望 %d" % (len(g), expect))
        return 1

    t.to_csv(os.path.join(out_dir, "trend_main.csv"), index=False, encoding="utf-8")
    summ = (
        t.groupby(["oracle", "method", "budget"], as_index=False)["best"]
        .agg(n="count", mean="mean", sd=lambda s: float(np.std(s.to_numpy(), ddof=1)), min="min", max="max")
        .sort_values(["oracle", "method", "budget"])
    )
    summ.to_csv(os.path.join(out_dir, "trend_summary.csv"), index=False, encoding="utf-8")

    for oracle, sub in summ.groupby("oracle"):
        piv = sub.pivot(index="budget", columns="method", values="mean").round(4)
        print("\n[%s] mean best_so_far" % oracle)
        print(piv.to_string())
    print("\n[ok] deliver/stats/trend_main.csv, deliver/stats/trend_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
