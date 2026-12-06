"""主矩阵学习曲线图（论文图 1）。

数据源：deliver/stats/trend_{main,summary}.csv（由 scripts/export_trend.py 生成）。
每个 oracle 独立 y 轴（logP-SA 为无界 z 复合量，与 QED 的 [0,1] 不同尺度，禁止共享）。
误差带 = 均值 ± t(0.975, n-1)·sd/√n（n=10，小样本用 t 而非正态）。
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
BUDGETS = (20, 50, 100, 200, 500)


def main() -> int:
    summ = pd.read_csv("deliver/stats/trend_summary.csv")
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
            ax.plot(sub["budget"], mean, marker="o", ms=4.5, lw=1.7, color=COLOR[m], label=LABEL[m])
            ax.fill_between(sub["budget"], mean - ci, mean + ci, color=COLOR[m], alpha=0.16, lw=0)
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
        "Pooled BO on 5 PMO oracles (50,000-molecule pool, Tanimoto-kernel GP, official seeds 1000–1009)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = "deliver/figs/trend_best_so_far.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("[ok]", out, os.path.getsize(out), "B")

    # 数值摘要：每个 oracle 的 B=100 与 B=500 相对 Random 的提升（描述性，非检验）
    print("\n[描述性] 相对 Random 的 mean best 提升：")
    for o in ORDER:
        for b in (100, 500):
            base = float(summ[(summ.oracle == o) & (summ.method == "random") & (summ.budget == b)]["mean"].iloc[0])
            parts = []
            for m in ("ei", "ucb", "vp_ei"):
                v = float(summ[(summ.oracle == o) & (summ.method == m) & (summ.budget == b)]["mean"].iloc[0])
                parts.append("%s %+.4f" % (LABEL[m], v - base))
            print("  %-8s B=%-3d base=%.4f | %s" % (o, b, base, "  ".join(parts)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
