"""A-4：WP2 主族的两张矢量图（PDF）。

产出（``deliver/wp2/fig/``）：

- ``fig_wp2_hitk.pdf``：两分类端点 × 4 策略 × K=10/25/50/100 的 top-K 命中率
- ``fig_wp2_aurc.pdf``：excess AURC 点估计 + 95% bootstrap CI（按 seed 重采样 10k 次）

数据源固定为 A7 权威集（``protocol_revision=A7``、``tie_policy=seeded``）。
**只画描述量**：CI 是按 seed 的重采样区间，不是检验结果；p 值归组长侧。
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ENDPOINT_LABEL = {"bbb_martins": "BBB (bbb_martins)", "herg": "hERG (herg)"}
STRATEGY_ORDER = ["mu_top", "ucb", "calibrated_ucb", "random"]
STRATEGY_LABEL = {
    "mu_top": r"$\mu$-top",
    "ucb": "UCB",
    "calibrated_ucb": "calibrated UCB",
    "random": "random",
}
STYLE = {
    # μ-top 用空心标记：bbb 上它与 UCB 完全重合（都 1.000），实心会被完全遮住
    "mu_top": dict(color="#1f77b4", marker="o", linestyle="-",
                   markerfacecolor="none", markeredgewidth=1.6),
    "ucb": dict(color="#ff7f0e", marker="s", linestyle="-"),
    "calibrated_ucb": dict(color="#2ca02c", marker="^", linestyle="-"),
    "random": dict(color="#7f7f7f", marker="x", linestyle="--"),
}


def bootstrap_ci(values: list[float], n_boot: int = 10_000,
                 seed: int = 0) -> tuple[float, float]:
    """按 seed 重采样的 95% 百分位区间（描述性，不是检验）。"""
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load(path: Path) -> dict[tuple[str, str, int], list[dict]]:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if not rows:
        raise SystemExit(f"{path} 为空")
    ver = {(r.get("tie_policy"), r.get("protocol_revision")) for r in rows}
    if ver != {("seeded", "A7")}:
        raise SystemExit(f"{path} 版本不是 A7：{ver}（本图只允许 A7 权威集）")
    cells: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for r in rows:
        cells[(r["endpoint"], r["strategy"], int(r["k"]))].append(r)
    return cells


def fig_hitk(cells, out: Path, n_boot: int = 10_000) -> None:
    endpoints = sorted({k[0] for k in cells})
    ks = sorted({k[2] for k in cells})
    fig, axes = plt.subplots(1, len(endpoints), figsize=(5.2 * len(endpoints), 3.8), sharey=False)
    if len(endpoints) == 1:
        axes = [axes]

    for ax, ep in zip(axes, endpoints):
        for si, strat in enumerate(STRATEGY_ORDER):
            # 横向错位：bbb 上 mu_top 与 ucb 完全重合（都 1.000），不错位会被遮住
            dodge = 1.0 + (si - 1.5) * 0.018
            xs, ys, los, his = [], [], [], []
            for k in ks:
                v = cells.get((ep, strat, k))
                if not v:
                    continue
                vals = [float(x["hit_rate"]) for x in v]
                xs.append(k * dodge)
                ys.append(st.mean(vals))
                lo, hi = bootstrap_ci(vals, n_boot)
                los.append(lo)
                his.append(hi)
            if not xs:
                continue
            ax.errorbar(
                xs, ys,
                yerr=[np.array(ys) - np.array(los), np.array(his) - np.array(ys)],
                capsize=3, elinewidth=1, linewidth=1.6, markersize=5,
                label=STRATEGY_LABEL[strat], **STYLE[strat],
            )
        # 随机期望参考线（端点基线阳性率）
        sample = next(iter(cells[(ep, "random", ks[0])]))
        base = float(sample["base_rate"])
        ax.axhline(base, color="k", linewidth=0.8, linestyle=":", zorder=0,
                   label=f"base rate = {base:.3f}")
        ax.set_title(ENDPOINT_LABEL.get(ep, ep), fontsize=10)
        ax.set_xlabel("K (top-K budget)", fontsize=9)
        ax.set_xscale("log")
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlim(ks[0] * 0.92, ks[-1] * 1.08)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.25, linewidth=0.6)
    axes[0].set_ylabel("hit rate @ K", fontsize=9)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out}")


def fig_aurc(cells, out: Path, n_boot: int = 10_000) -> None:
    endpoints = sorted({k[0] for k in cells})
    fig, axes = plt.subplots(1, len(endpoints), figsize=(4.6 * len(endpoints), 3.8), sharey=True)
    if len(endpoints) == 1:
        axes = [axes]

    for ax, ep in zip(axes, endpoints):
        xs = np.arange(len(STRATEGY_ORDER))
        means, los, his = [], [], []
        for strat in STRATEGY_ORDER:
            v = cells.get((ep, strat, 10))  # AURC 与 K 无关，取任一 K 的行
            vals = [float(x["excess_aurc"]) for x in v] if v else []
            means.append(st.mean(vals) if vals else np.nan)
            lo, hi = bootstrap_ci(vals, n_boot) if vals else (np.nan, np.nan)
            los.append(lo)
            his.append(hi)
        ax.errorbar(
            xs, means,
            yerr=[np.array(means) - np.array(los), np.array(his) - np.array(means)],
            fmt="o", capsize=4, elinewidth=1.2, markersize=6, color="#333333",
        )
        for x, strat, m in zip(xs, STRATEGY_ORDER, means):
            ax.scatter([x], [m], s=48, zorder=3, **{k: v for k, v in STYLE[strat].items()
                                                    if k in ("color", "marker")})
        ax.axhline(0.0, color="k", linewidth=0.8, linestyle=":",
                   label="parity with random")
        ax.set_xticks(xs)
        ax.set_xticklabels([STRATEGY_LABEL[s] for s in STRATEGY_ORDER], fontsize=8, rotation=20)
        ax.set_title(ENDPOINT_LABEL.get(ep, ep), fontsize=10)
        ax.grid(alpha=0.25, axis="y", linewidth=0.6)
    axes[0].set_ylabel("excess AURC  (lower = better)", fontsize=9)
    axes[0].legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description="A-4 WP2 矢量图")
    ap.add_argument("--records", type=Path,
                    default=Path("deliver/wp2/records/records.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("deliver/wp2/fig"))
    ap.add_argument("--n-boot", type=int, default=10_000)
    a = ap.parse_args()

    cells = load(a.records)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    fig_hitk(cells, a.out_dir / "fig_wp2_hitk.pdf", a.n_boot)
    fig_aurc(cells, a.out_dir / "fig_wp2_aurc.pdf", a.n_boot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
