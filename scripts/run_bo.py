#!/usr/bin/env python
"""scripts/run_bo.py —— 跑一次池化 BO，落 ``runs/<run_id>/{metrics.parquet,manifest.json}``。

用法
----
    python scripts/run_bo.py --method random --oracle drd2 --seed 0 --budget 20 \
        --pool runs/_pools/drd2_s0.parquet --tag smoke

约定（`molbo.contracts.RunRecord`）：
- ``run_id`` 必须以 ``lead_`` 开头（席位前缀），否则自检不通过；
- ``pool_sha256`` 取**池文件字节哈希**，三机校验同一池时以此比对；
- 非 ``ok`` 状态必须写 ``note``，失败 run 也要落盘（不许删）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from molbo.contracts import RunRecord  # noqa: E402
from molbo.loop import run_bo  # noqa: E402


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def _read_pool(path: str):
    import pandas as pd

    df = pd.read_parquet(path)
    for col in ("smiles", "score"):
        if col not in df.columns:
            raise SystemExit(f"池文件缺列 {col!r}：{path}（实际列={list(df.columns)}）")
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["random", "ei", "ucb", "vp_ei"])
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--tag", default="t1")
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--init-n", type=int, default=10)
    ap.add_argument(
        "--kernel",
        default="tanimoto",
        choices=["tanimoto", "matern"],
        help="GP 核：tanimoto（默认，二值指纹相似度核）或 matern（旧口径，仅复现用）",
    )
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument(
        "--resume-from",
        default=None,
        metavar="RUN_DIR",
        help="从该 run 目录的 metrics.parquet 恢复观测序列并续跑（仅 GP 方法）",
    )
    ap.add_argument("--smoke", action="store_true", help="烟测：budget 压到 ≤20 并标注")
    args = ap.parse_args(argv)

    budget = min(args.budget, 20) if args.smoke else args.budget
    if args.smoke:
        budget = min(budget, 20)

    df = _read_pool(args.pool)
    smiles = df["smiles"].tolist()
    scores = df["score"].to_numpy(dtype=np.float64)

    # ---- 续跑：从已落盘的 metrics 恢复观测序列 ----
    resume_picks = None
    if args.resume_from:
        if args.smoke:
            raise SystemExit("[resume] --resume-from 与 --smoke 不能同时使用")
        rpath = os.path.join(args.resume_from, "metrics.parquet")
        if not os.path.exists(rpath):
            raise SystemExit(f"[resume] 找不到 {rpath}")
        import pandas as pd  # noqa: F401  （局部导入，避免影响非续跑路径）

        rdf = pd.read_parquet(rpath)
        for col, want in (
            ("method", args.method),
            ("oracle", args.oracle),
            ("seed", args.seed),
        ):
            got = rdf[col].unique().tolist()
            if got != [want]:
                raise SystemExit(
                    f"[resume] {rpath} 的 {col}={got} 与本次 {want!r} 不一致"
                )
        picks_arr = rdf["picked_idx"].to_numpy(dtype=np.int64)
        if len(rdf) != int(rdf["budget"].unique()[0]):
            raise SystemExit(f"[resume] {rpath} 行数 {len(rdf)} != budget")
        if rdf["step"].tolist() != list(range(1, len(rdf) + 1)):
            raise SystemExit(f"[resume] {rpath} 的 step 不是 1..{len(rdf)} 连续")
        if len(set(picks_arr.tolist())) != len(picks_arr):
            raise SystemExit(f"[resume] {rpath} 有重复 picked_idx")
        # 池子漂移校验：用当前池分数重算 picked_score，必须逐位相等
        drift = np.abs(scores[picks_arr] - rdf["picked_score"].to_numpy(dtype=np.float64))
        if not np.all(drift == 0.0):
            raise SystemExit(
                f"[resume] 池子漂移：max|score-picked_score|={drift.max():.3e}"
            )
        if len(picks_arr) >= budget:
            raise SystemExit(
                f"[resume] metrics 已有 {len(picks_arr)} 步 >= budget={budget}，无步可续"
            )
        resume_picks = picks_arr.tolist()
        print(f"[resume] {rpath}: 恢复 {len(resume_picks)} 步 -> 续到 budget={budget}")

    run_id = f"lead_{args.tag}_{args.method}_{args.oracle}_b{budget}_s{args.seed}"
    out_dir = os.path.join(args.runs_dir, run_id)
    os.makedirs(out_dir, exist_ok=True)

    stamp = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    pool_sha = sha256_file(args.pool)
    cfg = {
        "method": args.method,
        "oracle": args.oracle,
        "seed": args.seed,
        "budget": budget,
        "lam": args.lam,
        "beta": args.beta,
        "init_n": args.init_n,
        "kernel": args.kernel,
        "pool_sha256": pool_sha,
        "molbo_version": "0.1.0",
    }
    cfg_sha = hashlib.sha256(
        json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    rec = RunRecord(
        run_id=run_id,
        seat="lead",
        method=args.method,
        oracle=args.oracle,
        budget=int(budget),
        seed=int(args.seed),
        pool_sha256=pool_sha,
        config_sha256=cfg_sha,
        git_commit=git_commit(),
        ckpt_sha256="",
        env_id="E1",
        host=os.environ.get("COMPUTERNAME", "unknown"),
        gpu="RTX 3070 Ti 8GB",
        torch=_torch_version(),
        rdkit=_rdkit_version(),
        status="ok",
        created_at=stamp,
        metrics_path=f"{out_dir}/metrics.parquet",
        trace_path=f"{out_dir}/trace.json",
        note="smoke：池为小规模替代池，不进任何统计表" if args.smoke else "",
        extra={"config": cfg, "n_pool": int(len(smiles))},
    )

    try:
        res = run_bo(
            method=args.method,
            oracle=args.oracle,
            seed=args.seed,
            budget=budget,
            smiles=smiles,
            scores=scores,
            lam=args.lam,
            beta=args.beta,
            init_n=args.init_n,
            kernel=args.kernel,
            resume_picks=resume_picks,
        )
    except Exception as exc:  # noqa: BLE001 —— 失败必须留痕，不许静默丢 run
        rec.status = "failed"
        rec.note = f"{type(exc).__name__}: {exc}"
        rec.dump(os.path.join(out_dir, "manifest.json"))
        raise

    import pandas as pd

    picks = res.picks
    rows = []
    for step, idx in enumerate(picks, start=1):
        rows.append(
            {
                "run_id": run_id,
                "method": args.method,
                "oracle": args.oracle,
                "seed": int(args.seed),
                "budget": int(budget),
                "step": step,
                "best_so_far": float(res.best_trace[step - 1]),
                "picked_idx": int(idx),
                "picked_smiles": smiles[int(idx)],
                "picked_score": float(scores[int(idx)]),
            }
        )
    metrics = pd.DataFrame(rows)
    metrics.to_parquet(os.path.join(out_dir, "metrics.parquet"), index=False)

    with open(os.path.join(out_dir, "trace.json"), "w", encoding="utf-8") as fh:
        json.dump(res.to_dict(), fh, ensure_ascii=False, indent=2)

    rec.dump(os.path.join(out_dir, "manifest.json"))

    print(
        f"[ok] {run_id}  best={res.best_trace[-1]:.6f}  "
        f"n_valid={res.n_valid} n_invalid={res.n_invalid} wall={res.wall_time:.2f}s"
    )
    print(f"     metrics: {rec.metrics_path}")
    print(f"     manifest: {out_dir}/manifest.json")
    return 0


def _torch_version() -> str:
    try:
        import torch

        return torch.__version__
    except Exception:
        return ""


def _rdkit_version() -> str:
    try:
        import rdkit

        return rdkit.__version__
    except Exception:
        return ""


if __name__ == "__main__":
    sys.exit(main())
