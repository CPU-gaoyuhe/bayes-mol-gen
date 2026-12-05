"""VP-EI 的 λ 选择：只在 JNK3 + 预跑 seed 0-4 上做，选完冻结。

## 为什么必须做这一步（否则整个 VP-EI 对比是空的）

`molbo/acq.py:VPEI(lam)` 的分数是 `EI(x) - lam * sigma_hat(x)`。
λ=0 时它就是 EI —— 不是"近似 EI"，是**逐位相同**。
而 `scripts/run_bo.py` 的 `--lam` 默认值正是 0.0。
照默认跑，主表里 `vp_ei` 和 `ei` 两行会完全相同，论文里等于没做这个方法的对照。

## 选择口径（预注册 Amendment A2 记录）

- 只在 **JNK3** 上选（方案定稿 §3.2 原文："JNK3 上调，其余四个 oracle 上验"）
- 只用 **预跑 seed 0-4**（官方 seed 1000-1009 在此之前一行结果都没有 → 未看数据）
- 候选 λ ∈ {0, 0.1, 0.5, 1.0}，λ=0 即 EI 基线
- 判据：B=500 时 5 个 seed 的 `best_so_far` 均值最大者；并列取更小的 λ（更保守）
- 同时报 B=100 的均值（关键预算的另一档），**但不用它选** —— 只看一个预算选，
  另一个预算才算"样本外"，否则等于在两个预算上同时挑参数

## 输出

`configs/vp_ei_lambda.json`：`lam` + 全部候选的实测均值（含 n、seed 列表、B 档）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SEEDS = list(range(0, 5))
ORACLE = "jnk3"
SEL_BUDGET = 500
ALT_BUDGET = 100
CANDS = [("lam000", "ei", 0.0), ("lam010", "vp_ei", 0.1),
         ("lam050", "vp_ei", 0.5), ("lam100", "vp_ei", 1.0)]


def best_at(runs_dir: Path, tag: str, method: str, budget: int) -> list[float]:
    out = []
    for s in SEEDS:
        d = runs_dir / f"lead_{tag}_{method}_{ORACLE}_b{budget}_s{s}"
        mp = d / "metrics.parquet"
        if not mp.exists():
            raise SystemExit(f"缺 run：{mp}")
        df = pd.read_parquet(mp)
        if int(df["budget"].iloc[0]) != budget or int(df["step"].max()) != budget:
            raise SystemExit(f"{d} 预算不符（期望 {budget}）")
        out.append(float(df.sort_values("step")["best_so_far"].iloc[-1]))
    return out


def main() -> int:
    runs = ROOT / "runs"
    rows = []
    for tag, method, lam in CANDS:
        b_sel = best_at(runs, tag, method, SEL_BUDGET)
        b_alt = best_at(runs, tag, method, ALT_BUDGET)
        rows.append({
            "lam": lam,
            "tag": tag,
            "method": method,
            "mean_b500": sum(b_sel) / len(b_sel),
            "sd_b500": float(pd.Series(b_sel).std(ddof=1)),
            "mean_b100": sum(b_alt) / len(b_alt),
            "sd_b100": float(pd.Series(b_alt).std(ddof=1)),
            "per_seed_b500": b_sel,
        })

    base = rows[0]["mean_b500"]
    for r in rows:
        r["delta_vs_ei_b500"] = r["mean_b500"] - base
    # 选：B=500 均值最大；并列取更小 lam
    best = max(rows, key=lambda r: (round(r["mean_b500"], 9), -r["lam"]))

    print(f"λ 选择（oracle={ORACLE}, seeds={SEEDS}, 选于 B={SEL_BUDGET}）")
    print(f"{'lam':>6} {'mean_b500':>11} {'sd':>8} {'ΔvsEI':>9} {'mean_b100':>10} {'sd':>8}")
    for r in rows:
        print(f"{r['lam']:>6.2f} {r['mean_b500']:>11.6f} {r['sd_b500']:>8.6f} "
              f"{r['delta_vs_ei_b500']:>+9.6f} {r['mean_b100']:>10.6f} {r['sd_b100']:>8.6f}")
    print(f"\n选中 lam={best['lam']}  (B=500 均值 {best['mean_b500']:.6f})")
    if best["lam"] == 0.0:
        print("!! 选中 0 —— 说明惩罚项在 JNK3 上没有帮助，主表 vp_ei 与 ei 会完全相同，"
              "正文必须如实写“VP-EI 在该 oracle 上退化为 EI”，不得当作两个方法报。")

    out = {
        "schema": "vp_ei_lambda/v1",
        "lam": best["lam"],
        "selected_on": {"oracle": ORACLE, "seeds": SEEDS, "budget": SEL_BUDGET},
        "alternate_budget_reported_only": ALT_BUDGET,
        "candidates": rows,
        "note": "λ=0 时 VPEI 与 EI 逐位相同；本文件是 VP-EI 唯一的 λ 来源",
    }
    p = ROOT / "configs" / "vp_ei_lambda.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
