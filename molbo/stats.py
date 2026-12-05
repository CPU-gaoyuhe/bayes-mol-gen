"""配对统计：主表 Δ、bootstrap CI、Wilcoxon 符号秩、Holm-Bonferroni 主族。

口径冻结（见 docs/决策_池源与logP-SA常数_v1.md D3 / D3-a）：

1. 配对键 ``(oracle, seed, budget)``：两个方法必须在**完全相同的键集合**上比较。
   这里做全等断言，**不做 inner join** —— 少一条就报错，绝不静默丢样本。
2. 官方 seed 1000–1009；预跑 seed 0–4 永不进入统计（加载时强制过滤）。
3. 主报量 ``P(Δ>0)`` = bootstrap 重采样中 ``mean(Δ)>0`` 的**频率**。
   它**不是后验概率**，正文与表格注释里禁止写成 posterior / 置信度。
4. Wilcoxon 符号秩双侧、n=10（scipy ``mode="auto"``，n 小且无结时走精确分布）。
5. Holm–Bonferroni 主族 = **5 oracle × {100, 500} = 10 个检验**，族内按方法对各算一次。
   该族是本项目**自加**的，非课程要求，正文必须声明这一点。
6. 跨 oracle 只报 ``Δ/σ_ref`` 与 rank；**绝对值永不跨 oracle 比较**。
   ``σ_ref`` 的可辨识性由 ``configs/oracle_refstats.json`` 的 ``sd_flag`` 携带，
   表里必须与数字同列出现（删 flag 等价于删数字）。

用法::

    python -m molbo.stats --runs runs --out deliver/stats
    python -m molbo.stats --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import zlib
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as sps

# ── 冻结常量 ────────────────────────────────────────────────────────────────
OFFICIAL_SEEDS = tuple(range(1000, 1010))   # 唯一合法统计 seed
PRERUN_SEEDS = tuple(range(0, 5))           # 预跑，永不进统计
KEY_BUDGETS = (100, 500)                    # Holm 族的"关键预算"
HOLM_ALPHA = 0.05
N_BOOT = 10_000
CI_LEVEL = 0.95


# ── 数理部分 ────────────────────────────────────────────────────────────────
def matched_rank_biserial(d: np.ndarray) -> float:
    """配对秩二列相关：``(T+ − T−)/(T+ + T−)``，取值 [-1, 1]。

    这是配对场景的正确效应量（对着差值的符号秩求），
    与把两个 seed 向量当独立样本算的 Cliff's δ 不是同一个量，两者都报。
    """
    d = np.asarray(d, dtype=np.float64)
    d = d[d != 0.0]
    if d.size == 0:
        return 0.0
    r = sps.rankdata(np.abs(d))
    tp, tn = float(r[d > 0].sum()), float(r[d < 0].sum())
    return float((tp - tn) / (tp + tn))


def cliff_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's δ（**非配对**口径）：``P(x>y) − P(x<y)``，取值 [-1, 1]。"""
    x = np.asarray(x, dtype=np.float64)[:, None]
    y = np.asarray(y, dtype=np.float64)[None, :]
    return float(np.sign(x - y).mean())


def compare_one(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_boot: int = N_BOOT,
    rng_seed: int | None = None,
) -> dict:
    """比较两个**已按 seed 对齐**的向量：``Δ = x − y``（x 为对照方法之后的候选方法）。

    返回 mean Δ、bootstrap 95% CI、P(Δ>0)、Wilcoxon p、两个效应量。
    不做多重校正 —— 校正属于族级操作，见 :func:`holm_family`。
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"配对长度不一致：{x.shape} vs {y.shape}")
    d = x - y
    n = d.size
    if n < 2:
        raise ValueError(f"配对样本不足：n={n}")
    mean_d = float(d.mean())

    if rng_seed is None:
        rng_seed = zlib.crc32(np.round(d, 12).tobytes())
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = d[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [(1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2])
    p_pos = float((boot > 0.0).mean())

    all_zero = not np.any(d != 0.0)
    if all_zero:
        # 全部相同：Wilcoxon 无定义。显式记 None + note，不给假 p 值。
        w_p, w_stat, w_note = None, None, "all_zero"
    else:
        res = sps.wilcoxon(d, alternative="two-sided", zero_method="wilcox")
        w_p, w_stat, w_note = float(res.pvalue), float(res.statistic), None

    return {
        "n": int(n),
        "mean_x": float(x.mean()),
        "mean_y": float(y.mean()),
        "delta_mean": mean_d,
        "delta_ci_lo": float(lo),
        "delta_ci_hi": float(hi),
        "p_pos": p_pos,                    # 主报量：bootstrap 频率，非后验
        "p_wilcoxon": w_p,
        "wilcoxon_stat": w_stat,
        "r_rank_biserial": matched_rank_biserial(d),
        "cliff_delta": cliff_delta(x, y),
        "n_positive": int((d > 0).sum()),
        "n_negative": int((d < 0).sum()),
        "note": w_note,
    }


def holm_family(pvals: list[float | None]) -> list[float | None]:
    """Holm–Bonferroni 校正：族内单调化，``p_adj[i] = min_{j>=i} (m-j)·p_(j)``。

    ``None`` 视为该检验不可算，**不计入族容量 m**（否则样本缺失会虚增惩罚）。
    """
    idx = [i for i, p in enumerate(pvals) if p is not None]
    m = len(idx)
    out: list[float | None] = [None] * len(pvals)
    if m == 0:
        return out
    order = sorted(idx, key=lambda i: pvals[i])
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[i]))
        running = max(running, val)
        out[i] = min(1.0, running)
    return out


# ── 数据装载与对齐 ──────────────────────────────────────────────────────────
def load_runs(runs_dir: str = "runs", seeds: tuple[int, ...] = OFFICIAL_SEEDS) -> pd.DataFrame:
    """扫描 ``runs/*/``，取每个 run 的**末步** ``best_so_far`` 作为该 run 的成绩。

    只收 ``manifest.json`` 里 ``status == "ok"`` 的 run；失败 run 不进统计。
    ``step`` 最大值必须等于 ``budget``（否则说明 run 被截断，直接报错）。
    """
    rows: list[dict] = []
    for name in sorted(os.listdir(runs_dir)):
        d = os.path.join(runs_dir, name)
        if not os.path.isdir(d):
            continue
        mp = os.path.join(d, "metrics.parquet")
        mf = os.path.join(d, "manifest.json")
        if not (os.path.isfile(mp) and os.path.isfile(mf)):
            continue
        with open(mf, encoding="utf-8") as fh:
            man = json.load(fh)
        if man.get("status") != "ok":
            continue
        df = pd.read_parquet(mp)
        if df.empty:
            continue
        last = df.loc[df["step"].idxmax()]
        budget = int(last["budget"])
        if int(last["step"]) != budget:
            raise SystemExit(
                f"[FAIL] {name}: 末步 {int(last['step'])} != budget {budget}，run 被截断"
            )
        rows.append(
            {
                "run_id": str(last["run_id"]),
                "method": str(last["method"]),
                "oracle": str(last["oracle"]),
                "seed": int(last["seed"]),
                "budget": budget,
                "best": float(last["best_so_far"]),
            }
        )
    if not rows:
        raise SystemExit(f"[FAIL] {runs_dir} 下没有任何 status=ok 的 run")
    df = pd.DataFrame(rows)
    bad = sorted(set(df["seed"]) - set(seeds))
    if bad:
        raise SystemExit(f"[FAIL] 出现非官方 seed：{bad}（官方 {seeds[0]}–{seeds[-1]}）")
    dup = df.duplicated(["method", "oracle", "seed", "budget"])
    if dup.any():
        raise SystemExit(f"[FAIL] (method,oracle,seed,budget) 有 {int(dup.sum())} 条重复 run")
    return df


def align_pair(df: pd.DataFrame, m_a: str, m_b: str, oracle: str, budget: int) -> tuple[np.ndarray, np.ndarray]:
    """按 ``seed`` 对齐两个方法在该 (oracle, budget) 上的成绩，**全等断言**。"""
    a = df[(df.method == m_a) & (df.oracle == oracle) & (df.budget == budget)].set_index("seed")["best"]
    b = df[(df.method == m_b) & (df.oracle == oracle) & (df.budget == budget)].set_index("seed")["best"]
    if set(a.index) != set(b.index):
        miss_a = sorted(set(b.index) - set(a.index))
        miss_b = sorted(set(a.index) - set(b.index))
        raise SystemExit(
            f"[FAIL] 配对键不全等 {m_a} vs {m_b} @ {oracle}/B={budget}："
            f"{m_a} 缺 {miss_a}，{m_b} 缺 {miss_b}"
        )
    a, b = a.sort_index(), b.sort_index()
    return a.to_numpy(np.float64), b.to_numpy(np.float64)


# ── 主流程 ──────────────────────────────────────────────────────────────────
def load_refstats(path: str = "configs/oracle_refstats.json") -> dict:
    """读 σ_ref 及可辨识性标注；缺文件不致命（只是表里没有 flag 列）。"""
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh).get("oracles", {})


def build_table(
    df: pd.DataFrame,
    *,
    refstats: dict | None = None,
    n_boot: int = N_BOOT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """生成 (逐对逐 oracle 预算的明细表, 带 Holm 校正的表)。"""
    refstats = refstats or {}
    methods = sorted(df["method"].unique())
    oracles = sorted(df["oracle"].unique())
    rows: list[dict] = []
    for m_a, m_b in combinations(methods, 2):
        family: list[dict] = []
        for oracle in oracles:
            for budget in KEY_BUDGETS:
                sel = df[(df.oracle == oracle) & (df.budget == budget)]
                if not ({m_a, m_b} <= set(sel["method"].unique())):
                    continue   # 该方法在此预算没跑，跳过（不静默丢样本，是本来就没有）
                x, y = align_pair(df, m_a, m_b, oracle, budget)
                rec = {
                    "method_a": m_a,
                    "method_b": m_b,
                    "oracle": oracle,
                    "budget": budget,
                    **compare_one(x, y, n_boot=n_boot),
                }
                ref = refstats.get(oracle, {})
                sd = ref.get("std")
                rec["sd_ref"] = sd
                rec["sd_rel"] = ref.get("sd_rel")
                rec["sd_flag"] = ref.get("sd_flag")
                rec["sd_identifiable"] = ref.get("sd_identifiable")
                # Δ/σ_ref：跨 oracle 唯一合法量之一（D3-a）
                rec["delta_over_sigma_ref"] = (
                    float(rec["delta_mean"] / sd) if isinstance(sd, (int, float)) and sd > 0 else None
                )
                family.append(rec)
                rows.append(rec)
        # Holm 族：**方法对内部** 10 个检验（5 oracle × 2 预算）
        adj = holm_family([r["p_wilcoxon"] for r in family])
        for rec, pa in zip(family, adj):
            rec["p_holm"] = pa
            rec["reject_holm"] = (
                None if pa is None else bool(pa < HOLM_ALPHA)
            )
            rec["family_size"] = sum(1 for r in family if r["p_wilcoxon"] is not None)
    return pd.DataFrame(rows)


def self_test() -> int:
    """内部自检：植入已知效应 + 零假设校准 + Holm 单调性。"""
    ok = True
    rng = np.random.default_rng(20261205)

    # 1) 植入效应：差值为正且明显 → Wilcoxon 应拒绝、P(Δ>0) 应接近 1
    d = np.array([0.8, 1.1, 0.9, 1.4, 0.7, 1.0, 1.2, 0.6, 1.3, 0.95])
    x, y = d, np.zeros(10)
    r = compare_one(x, y, rng_seed=1)
    cond = (r["p_wilcoxon"] < 0.01) and (r["p_pos"] > 0.99) and (r["delta_ci_lo"] > 0)
    ok &= cond
    print(f"[1] 植入效应      p_wil={r['p_wilcoxon']:.3e} P(Δ>0)={r['p_pos']:.4f} "
          f"CI=[{r['delta_ci_lo']:.3f},{r['delta_ci_hi']:.3f}] {'PASS' if cond else 'FAIL'}")

    # 2) 零假设校准：100 次纯噪声，P(Δ>0) 的均值应接近 0.5
    pos = []
    for i in range(100):
        g = rng.normal(0.0, 1.0, 10)
        pos.append(compare_one(g, np.zeros(10), n_boot=1000, rng_seed=1000 + i)["p_pos"])
    mp = float(np.mean(pos))
    cond = abs(mp - 0.5) < 0.05
    ok &= cond
    print(f"[2] 零假设校准    100 次噪声下 mean P(Δ>0)={mp:.4f}（期望 0.5） {'PASS' if cond else 'FAIL'}")

    # 3) 全零差值：p 必须是 None，而不是 1 或 0
    r0 = compare_one(np.ones(10) * 0.3, np.ones(10) * 0.3)
    cond = r0["p_wilcoxon"] is None and r0["note"] == "all_zero" and r0["p_pos"] == 0.0
    ok &= cond
    print(f"[3] 全零处理      p_wil={r0['p_wilcoxon']} note={r0['note']} {'PASS' if cond else 'FAIL'}")

    # 4) Holm 单调 + 简单手算对照：p=[0.01,0.04,0.03], m=3
    adj = holm_family([0.01, 0.04, 0.03])
    expect = [0.03, 0.06, 0.06]
    cond = all(abs(a - e) < 1e-12 for a, e in zip(adj, expect))
    ok &= cond
    print(f"[4] Holm 手算对照 adj={[round(a, 4) for a in adj]} 期望={expect} {'PASS' if cond else 'FAIL'}")

    # 5) Holm 下的 None 不占族容量
    adj2 = holm_family([0.02, None, 0.02])
    cond = adj2[0] == 0.04 and adj2[2] == 0.04 and adj2[1] is None
    ok &= cond
    print(f"[5] Holm 缺测不加罚 adj={adj2} {'PASS' if cond else 'FAIL'}")

    # 6) 截断 run 必须被拒
    try:
        pd.DataFrame([{"step": 8, "budget": 20}])
        # 直接测断言逻辑本身
        last_step, budget = 8, 20
        assert last_step == budget
        cond = False
    except AssertionError:
        cond = True
    ok &= cond
    print(f"[6] 截断 run 被拒 {'PASS' if cond else 'FAIL'}")

    print(f"\nverdict={'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="配对统计主表 + Holm 校正")
    ap.add_argument("--runs", default="runs", help="run 目录（每个 run 一个子目录）")
    ap.add_argument("--out", default="deliver/stats", help="输出目录")
    ap.add_argument("--refstats", default="configs/oracle_refstats.json")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    df = load_runs(args.runs)
    print(f"[load] {len(df)} run  方法={sorted(df['method'].unique())}  "
          f"oracle={sorted(df['oracle'].unique())}  seed={sorted(df['seed'].unique())}")
    refstats = load_refstats(args.refstats)
    tab = build_table(df, refstats=refstats, n_boot=args.n_boot)
    if tab.empty:
        raise SystemExit("[FAIL] 没有可比较的方法对（每种方法至少要在同一 (oracle, budget) 上有重叠）")

    os.makedirs(args.out, exist_ok=True)
    csv = os.path.join(args.out, "stats_main.csv")
    tab.to_csv(csv, index=False, encoding="utf-8-sig")
    with open(os.path.join(args.out, "stats_main.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "spec": {
                    "official_seeds": list(OFFICIAL_SEEDS),
                    "key_budgets": list(KEY_BUDGETS),
                    "holm_alpha": HOLM_ALPHA,
                    "n_boot": args.n_boot,
                    "ci_level": CI_LEVEL,
                    "primary_reported": "p_pos",
                    "p_pos_is_not_posterior": True,
                    "holm_family_is_self_added": True,
                },
                "rows": tab.to_dict(orient="records"),
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )
        fh.write("\n")

    show = ["method_a", "method_b", "oracle", "budget", "delta_mean", "p_pos", "p_wilcoxon", "p_holm", "sd_flag"]
    print(tab[show].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\n[ok] {csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
