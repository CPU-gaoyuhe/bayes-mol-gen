"""主矩阵学习曲线图（论文图 1）。

数据源：deliver/stats/trend_{main,summary}.csv（正式预算 20–500）
        与 deliver/stats/trend_summary_b1000.csv（Amendment A6 的事后描述性扩展）
        二者均由 scripts/export_trend.py 生成。
每个 oracle 独立 y 轴（logP-SA 为无界 z 复合量，与 QED 的 [0,1] 不同尺度，禁止共享）。
误差带 = 均值 ± t(0.975, n-1)·sd/√n（n=10，小样本用 t 而非正态）。
B=500→1000 段一律画虚线：该段不进检验族，视觉上不得与正式段混淆。
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as tdist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

METHODS = ("random", "ei", "ucb", "vp_ei")
LABEL = {"random": "Random", "ei": "LSBO-EI", "ucb": "LSBO-UCB", "vp_ei": "VP-EI (λ=0.1)"}
COLOR = {"random": "#7f7f7f", "ei": "#1f77b4", "ucb": "#ff7f0e", "vp_ei": "#d62728"}
ORDER = ("qed", "drd2", "jnk3", "gsk3b", "logp_sa")
ONAME = {"qed": "QED", "drd2": "DRD2", "jnk3": "JNK3", "gsk3b": "GSK3β", "logp_sa": "logP-SA"}
# 正式预算 20–500；B=1000 为 Amendment A6 的事后描述性扩展，图中以虚线段区分
BUDGETS = (20, 50, 100, 200, 500, 1000)
FORMAL_MAX = 500


def main() -> int:
    summ = pd.read_csv("deliver/stats/trend_summary.csv")
    ext_path = "deliver/stats/trend_summary_b1000.csv"
    if not os.path.isfile(ext_path):
        raise SystemExit("[FAIL] 缺 %s（先跑 scripts/export_trend.py）" % ext_path)
    # Amendment A6：B=1000 是事后描述性扩展，不进入检验族；此处只拼接绘图，不参与任何检验
    summ = pd.concat([summ, pd.read_csv(ext_path)], ignore_index=True)
    os.makedirs("deliver/figs", exist_ok=True)

    fig, axes = plt.subplots(1, 5, figsize=(21, 4.2))
    for ax, o in zip(axes, ORDER):
        for m in METHODS:
            sub = summ[(summ["oracle"] == o) & (summ["method"] == m)].sort_values("budget")
            if sub.empty:
                raise SystemExit("[FAIL] 缺 %s/%s" % (o, m))
            n = sub["n"].to_numpy()
            mean = sub["mean"].to_numpy()
            sd = sub["sd"].to_numpy()
            ci = tdist.ppf(0.975, n - 1) * sd / np.sqrt(n)
            bud = sub["budget"].to_numpy()
            form = bud <= FORMAL_MAX
            tail = bud >= FORMAL_MAX
            ax.plot(bud[form], mean[form], marker="o", ms=4.5, lw=1.7, color=COLOR[m], label=LABEL[m])
            ax.fill_between(bud[form], (mean - ci)[form], (mean + ci)[form], color=COLOR[m], alpha=0.16, lw=0)
            # B=500→1000 段用虚线：事后描述性扩展（A6），不得与正式段混读
            ax.plot(bud[tail], mean[tail], marker="o", ms=4.5, lw=1.7, ls="--", color=COLOR[m])
            ax.fill_between(bud[tail], (mean - ci)[tail], (mean + ci)[tail], color=COLOR[m], alpha=0.10, lw=0)
        ax.set_xscale("log")
        ax.set_xticks(list(BUDGETS))
        ax.set_xticklabels([str(b) for b in BUDGETS], fontsize=9)
        ax.minorticks_off()
        ax.set_title(ONAME[o], fontsize=12)
        ax.set_xlabel("budget B", fontsize=10)
        ax.grid(alpha=0.3, lw=0.6)
    axes[0].set_ylabel("mean best-so-far ± 95% CI (n=10)", fontsize=10)
    axes[0].legend(loc="lower right", fontsize=8.5, framealpha=0.9)
    fig.suptitle(
        "Pooled BO on 5 PMO oracles (50,000-molecule pool, Tanimoto-kernel GP, official seeds 1000–1009)\n"
        "solid: formal budgets 20–500 (test family)   |   dashed: B=1000 post-hoc descriptive (Amendment A6, not in test family)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = "deliver/figs/trend_best_so_far.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("[ok]", out, os.path.getsize(out), "B")

    # 数值摘要：每个 oracle 相对 Random 的 mean best 提升（全部为描述性，非检验）
    print("\n[描述性] 相对 Random 的 mean best 提升（B=1000 属 A6 描述性扩展）：")
    for o in ORDER:
        for b in (100, 500, 1000):
            base = float(summ[(summ.oracle == o) & (summ.method == "random") & (summ.budget == b)]["mean"].iloc[0])
            parts = []
            for m in ("ei", "ucb", "vp_ei"):
                v = float(summ[(summ.oracle == o) & (summ.method == m) & (summ.budget == b)]["mean"].iloc[0])
                parts.append("%s %+.4f" % (LABEL[m], v - base))
            tag = "  [A6 描述性]" if b > FORMAL_MAX else ""
            print("  %-8s B=%-4d base=%.4f | %s%s" % (o, b, base, "  ".join(parts), tag))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
