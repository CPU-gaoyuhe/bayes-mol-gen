"""派生前缀（derived b500，来自 B=1000 run 的截断）与独立 B=500 run 的逐位等价性抽验。

背景：27/200 个 b500 目录由 B=1000 run 前缀截断生成（manifest note 记 `[derived:...]`，
`extra.config.budget=1000`）。BO 是确定性算法（同 seed/pool/核/初始设计 ⇒ 同轨迹），
前缀与独立跑应逐位相同。本脚本校验这一点，以证明 b500 单元格可混用两类目录。

用法（需先在本地重跑抽验 run，见 docs/主表_池化BO_20261206.md §6.1）：
    python scripts/verify_derived_prefix.py [--derived-root runs] [--verify-root .agents/verify_runs]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

CASES = [
    ("lead_m1_ei_qed_b500_s1000", "lead_verify_ei_ei_qed_b500_s1000", 1000),
    ("lead_m1_vp_ei_qed_b500_s1005", "lead_verify_vp_vp_ei_qed_b500_s1005", 1005),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--derived-root", default="runs")
    ap.add_argument("--verify-root", default=".agents/verify_runs")
    a = ap.parse_args()

    ok = True
    for derived, verify, seed in CASES:
        pa = os.path.join(a.derived_root, derived, "metrics.parquet")
        pb = os.path.join(a.verify_root, verify, "metrics.parquet")
        for p in (pa, pb):
            if not os.path.isfile(p):
                return sys.exit("[FAIL] 缺文件：%s（先重跑抽验 run）" % p)
        da = pd.read_parquet(pa)
        db = pd.read_parquet(pb)
        checks = {
            "rows": len(da) == len(db) == 500,
            "step": np.array_equal(da["step"].to_numpy(), db["step"].to_numpy()),
            "best_bitwise": np.array_equal(da["best_so_far"].to_numpy(), db["best_so_far"].to_numpy()),
            "picked_idx": np.array_equal(da["picked_idx"].to_numpy(), db["picked_idx"].to_numpy()),
            "picked_smiles": da["picked_smiles"].tolist() == db["picked_smiles"].tolist(),
            "same_seed": set(da["seed"].unique()) == set(db["seed"].unique()) == {seed},
            "same_method": set(da["method"].unique()) == set(db["method"].unique()),
        }
        maxdiff = float(np.max(np.abs(da["best_so_far"].to_numpy() - db["best_so_far"].to_numpy())))
        verdict = all(checks.values())
        ok = ok and verdict
        print(
            "%-42s vs %-42s %s  max_abs_diff=%.3e  best: %.6f vs %.6f"
            % (derived, verify, "PASS" if verdict else "FAIL", maxdiff,
               float(da["best_so_far"].iloc[-1]), float(db["best_so_far"].iloc[-1]))
        )
        failed = [k for k, v in checks.items() if not v]
        if failed:
            print("   failed:", failed)

    print("[verdict]", "PASS derived == independent (bit-identical)" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
