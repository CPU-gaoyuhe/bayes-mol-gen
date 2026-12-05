"""主矩阵驱动：跑满最大预算 → 前缀截断出其余预算。

## 为什么截断是合法的（不是省算力的借口）

`molbo/loop.py:run_bo` 里 `budget` 只出现在两处：

1. `n_init = int(min(init_n, budget))`（loop.py:209）
   → 六个预算 20/50/100/200/500/1000 **全部 ≥ init_n=10**，故 `n_init` 恒为 10；
2. `while len(picks) < budget:`（loop.py:238）
   → 纯循环上界，不进入任何状态。

初始设计只依赖 `(n_valid, init_n, seed)`（配对前提要求它只依赖 seed）；
采集函数只依赖已观测集 `(X_obs, y_obs)`, `best`；
GP 只依赖已观测集。
**没有任何一处读 budget 去做自适应**（λ 是外部常量，不走"随预算自适应"那条分支）。

所以 `B=1000` 的前 100 步与单独跑 `B=100` 逐位相同 —— 由 `--verify` 子命令实测确认，
不靠推理签字。

## 产物

- 父 run：`runs/lead_<tag>_<method>_<oracle>_b<max>_s<seed>/`（由 `scripts/run_bo.py` 写，唯一 manifest 作者）
- 派生 run：同上但 `b<budget>`，manifest 继承父的 22 字段，
  只改 `run_id`/`budget`，另加 `derivation` 块标注来源与截断方案。
  `cfg_sha` **继承父级**（父 cfg 里的 budget=max），识别派生 run 一律看 `derivation` 字段。

## 用法

    python scripts/run_matrix.py run --method ei --oracle drd2 --seed 1000 \
        --pool runs/_pools50k/pool50k_drd2.parquet --max-budget 1000 --tag m1
    python scripts/run_matrix.py verify --oracle drd2 --seed 1000 \
        --pool runs/_pools50k/pool50k_drd2.parquet
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BUDGETS = (20, 50, 100, 200, 500, 1000)


def _run_bo_cmd(args, budget: int, tag: str) -> list[str]:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_bo.py"),
        "--method", args.method,
        "--oracle", args.oracle,
        "--seed", str(args.seed),
        "--budget", str(budget),
        "--pool", str(args.pool),
        "--tag", tag,
        "--kernel", args.kernel,
    ]
    if args.method == "vp_ei":
        cmd += ["--lam", str(args.lam)]
    if args.method == "ucb":
        cmd += ["--beta", str(args.beta)]
    return cmd


def _run_dir(prefix: str, method: str, oracle: str, budget: int, seed: int) -> Path:
    return ROOT / "runs" / f"{prefix}_{method}_{oracle}_b{budget}_s{seed}"


def derive(parent: Path, budgets, tag: str, method: str, oracle: str, seed: int) -> list[Path]:
    """把父 run（最大预算）前缀截断成各档预算的 run 目录。"""
    man_p = parent / "manifest.json"
    met_p = parent / "metrics.parquet"
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    df = pd.read_parquet(met_p)
    parent_run_id = manifest["run_id"]
    parent_budget = int(manifest["budget"])
    assert df["step"].max() == parent_budget, (
        f"父 run 不完整：step 最大 {df['step'].max()} != budget {parent_budget}"
    )

    out = []
    for b in budgets:
        if b >= parent_budget:
            continue
        d = _run_dir(f"lead_{tag}", method, oracle, b, seed)
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
        sub = df[df["step"] <= b].copy()
        sub["run_id"] = f"lead_{tag}_{method}_{oracle}_b{b}_s{seed}"
        sub["budget"] = b
        sub.to_parquet(d / "metrics.parquet", index=False)

        m = dict(manifest)
        m["run_id"] = sub["run_id"].iloc[0]
        m["budget"] = b
        m["derivation"] = {
            "parent_run_id": parent_run_id,
            "parent_budget": parent_budget,
            "scheme": "prefix_truncation_v1",
            "why_legal": "run_bo 的 budget 仅作循环上界；n_init 在 B>=10 时恒为 10",
            "cfg_sha": "inherited_from_parent",
        }
        m["note"] = (m.get("note") or "") + f" [derived:{parent_run_id}]"
        (d / "manifest.json").write_text(
            json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (d / "trace.json").write_text(
            json.dumps(
                {
                    "run_id": m["run_id"],
                    "budget": b,
                    "derived_from": parent_run_id,
                    "best_trace": [float(x) for x in sub.sort_values("step")["best_so_far"]],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        out.append(d)
    return out


def cmd_run(args) -> int:
    tag = args.tag
    parent = _run_dir(f"lead_{tag}", args.method, args.oracle, args.max_budget, args.seed)
    if (parent / "manifest.json").exists() and not args.force:
        ok = json.loads((parent / "manifest.json").read_text(encoding="utf-8"))
        if ok.get("status") == "ok":
            print(f"[skip] {parent.name} 已完成", flush=True)
            derive(parent, args.budgets, tag, args.method, args.oracle, args.seed)
            return 0

    cmd = _run_bo_cmd(args, args.max_budget, tag)
    r = subprocess.run(cmd, capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()
    for line in tail[-4:]:
        if "warn" not in line.lower():
            print("   " + line, flush=True)
    if r.returncode != 0:
        print(f"[FAIL] {args.method}/{args.oracle}/s{args.seed} rc={r.returncode}", flush=True)
        return r.returncode
    derive(parent, args.budgets, tag, args.method, args.oracle, args.seed)
    print(f"[ok] {args.method}/{args.oracle}/s{args.seed} 派生 {len(args.budgets)} 档", flush=True)
    return 0


def cmd_verify(args) -> int:
    """实测：单独跑 B=100 vs 从 B=1000 截断出的 B=100，逐位比对。"""
    tag_v = "nestchk"
    solo = _run_dir(f"lead_{tag_v}", args.method, args.oracle, 100, args.seed)
    if solo.exists():
        shutil.rmtree(solo)
    cmd = _run_bo_cmd(argparse.Namespace(**{**vars(args), "lam": args.lam, "beta": args.beta}),
                      100, tag_v)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("[FAIL] 独立 B=100 跑失败\n" + r.stderr[-2000:])
        return 1
    a = pd.read_parquet(solo / "metrics.parquet").sort_values("step").reset_index(drop=True)

    parent = _run_dir("lead_nestchk", args.method, args.oracle, 1000, args.seed)
    if not (parent / "manifest.json").exists():
        cmd2 = _run_bo_cmd(argparse.Namespace(**{**vars(args), "lam": args.lam, "beta": args.beta}),
                           1000, tag_v)
        r2 = subprocess.run(cmd2, capture_output=True, text=True)
        if r2.returncode != 0:
            print("[FAIL] B=1000 跑失败\n" + r2.stderr[-2000:])
            return 1
    ds = derive(parent, [100], tag_v, args.method, args.oracle, args.seed)
    b = pd.read_parquet(ds[0] / "metrics.parquet").sort_values("step").reset_index(drop=True)

    same_pick = bool((a["picked_idx"].values == b["picked_idx"].values).all())
    same_best = bool((a["best_so_far"].values == b["best_so_far"].values).all())
    print(f"verify method={args.method} oracle={args.oracle} seed={args.seed}")
    print(f"  picks identical : {same_pick}")
    print(f"  best  identical : {same_best}")
    print(f"  best  tail      : {a['best_so_far'].iloc[-1]:.6f} vs {b['best_so_far'].iloc[-1]:.6f}")
    verdict = "PASS" if (same_pick and same_best) else "FAIL"
    print(f"  verdict={verdict}")
    return 0 if verdict == "PASS" else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "verify"])
    ap.add_argument("--method", required=True)
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--max-budget", type=int, default=1000)
    ap.add_argument("--budgets", type=int, nargs="*", default=list(BUDGETS))
    ap.add_argument("--tag", default="m1")
    ap.add_argument("--kernel", default="tanimoto")
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.cmd == "run":
        return cmd_run(args)
    args.method = "ei"
    return cmd_verify(args)


if __name__ == "__main__":
    raise SystemExit(main())
