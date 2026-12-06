"""三方逐位比对：续跑版(B=1000) vs 原全量版(B=1000) vs 已冻结的 b500 前缀。

用途：证明 `run_bo(resume_picks=...)` 续跑与全量重跑等价，从而让「把 b500 续到 b1000」
作为可信的数据追加方式（见 docs/预注册_Amendment_A6_预算1000补录.md）。

判据（全部要求严格相等 / 差值恒零）：
  1. 行数：续跑版 1000 == 全量版 1000，b500 版 500
  2. step 序列均为 1..N
  3. picked_idx / picked_smiles 全序列相等
  4. best_so_far / picked_score 逐位相等（max_abs_diff == 0）
  5. 续跑版前 500 步 == 已冻结的 b500 run（同一份前缀，不是重算的）
  6. 同 seed 不同方法的初始设计相同（前 n_init 步一致）——initial_design 只依赖 seed

用法：
  python scripts/verify_b1000_resume.py --methods ei ucb vp_ei --seed 1001
  python scripts/verify_b1000_resume.py --resume-root .agents/resumeck_runs   # 验证 run 移出 runs/ 后

退出码 0 = PASS，1 = FAIL。任何一项不符即视为续跑实现有缺陷，禁止铺开。
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

N_FULL = 1000
N_HALF = 500


def cmp_one(method: str, seed: int, runs_root: str, resume_root: str) -> dict:
    name = f"lead_m1_{method}_qed_b1000_s{seed}"
    p_res = os.path.join(resume_root, f"lead_resumeck_{method}_qed_b1000_s{seed}", "metrics.parquet")
    p_full = os.path.join(runs_root, name, "metrics.parquet")
    p_500 = os.path.join(runs_root, f"lead_m1_{method}_qed_b500_s{seed}", "metrics.parquet")

    missing = [p for p in (p_res, p_full, p_500) if not os.path.exists(p)]
    if missing:
        return {"method": method, "ok": False, "reason": f"缺文件 {missing}"}

    dr = pd.read_parquet(p_res)
    df = pd.read_parquet(p_full)
    d5 = pd.read_parquet(p_500)

    steps = list(range(1, N_FULL + 1))
    res = {
        "method": method,
        "n": len(dr) == len(df) == N_FULL and len(d5) == N_HALF,
        "step": dr["step"].tolist() == df["step"].tolist() == steps,
        "idx": dr["picked_idx"].tolist() == df["picked_idx"].tolist(),
        "smiles": dr["picked_smiles"].tolist() == df["picked_smiles"].tolist(),
        "prefix500": dr["picked_idx"].iloc[:N_HALF].tolist() == d5["picked_idx"].tolist(),
        "best_diff": float(np.max(np.abs(dr["best_so_far"].to_numpy() - df["best_so_far"].to_numpy()))),
        "score_diff": float(
            np.max(np.abs(dr["picked_score"].to_numpy() - df["picked_score"].to_numpy()))
        ),
        "best500_diff": float(
            np.max(
                np.abs(
                    dr["best_so_far"].to_numpy()[:N_HALF] - d5["best_so_far"].to_numpy()
                )
            )
        ),
        "head10": dr["picked_idx"].tolist()[:10],
        "final": float(dr["best_so_far"].to_numpy()[-1]),
    }
    res["ok"] = all(
        [
            res["n"],
            res["step"],
            res["idx"],
            res["smiles"],
            res["prefix500"],
            res["best_diff"] == 0.0,
            res["score_diff"] == 0.0,
            res["best500_diff"] == 0.0,
        ]
    )
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=["ei", "ucb", "vp_ei"])
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--oracle-tag", default="qed", choices=["qed"])
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--resume-root", default=".agents/resumeck_runs")
    args = ap.parse_args(argv)

    ok = True
    rows = []
    for m in args.methods:
        r = cmp_one(m, args.seed, args.runs_root, args.resume_root)
        rows.append(r)
        if "reason" in r:
            print(f"[SKIP] {m}: {r['reason']}")
            ok = False
            continue
        ok &= r["ok"]
        print(
            f"{m:8} n={str(r['n']):5} step={str(r['step']):5} idx={str(r['idx']):5} "
            f"smiles={str(r['smiles']):5} prefix500={str(r['prefix500']):5} "
            f"best={r['best_diff']:.3e} score={r['score_diff']:.3e} "
            f"best500={r['best500_diff']:.3e} final={r['final']:.6f} "
            f"{'PASS' if r['ok'] else 'FAIL'}"
        )

    heads = [r["head10"] for r in rows if "head10" in r]
    if len(heads) == len(args.methods) and heads:
        same = all(h == heads[0] for h in heads)
        print(f"[head10] 同 seed 各方法初始设计一致 = {same}  {heads[0]}")
        ok &= same

    print(f"[verdict] {'PASS' if ok else 'FAIL'}  (seed={args.seed}, "
          f"runs_root={args.runs_root}, resume_root={args.resume_root})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
