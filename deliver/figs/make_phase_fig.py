"""生成「增益—预算相图」（方案 C2 / PPT 第 9 页）。

设计要点
--------
- 2×3 分面：5 个 oracle 各一格 + 第 6 格放图例与口径说明。
- 纵轴 = 相对 random 的配对学生增益 mean_seed[best(method) − best(random)]，
  配对键 (oracle, seed, budget)，与统计口径一致。
- **统一 y 轴**：QED 的增益贴着零线，这本身就是「无增益」的证据；
  独立缩放会把 0.003 放大成假象。
- 实心点 + 黑边 = Holm 显著（仅 B=100/500 有检验）；
  空心点 = 不显著；灰 × = 不可检验（JNK3 B=500 all_zero）。
- B=1000 段用虚线 + 灰底，标 A6 描述性、不配 p 值。

数据源
------
deliver/stats/trend_main.csv      逐 seed，正式预算 {20,50,100,200,500}
deliver/stats/trend_b1000.csv     逐 seed，B=1000（family=descriptive_a6）
deliver/stats/stats_main.csv      60 格，取 reject_holm 与 note
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path("/mnt/i/论文/bayes-mol-gen/.agents/worktrees/lead-core-loop")
D = ROOT / "deliver" / "stats"
OUT = ROOT / "deliver" / "figs"

METHODS = ["ei", "ucb", "vp_ei"]
COLORS = {"ei": "#1f77b4", "ucb": "#ff7f0e", "vp_ei": "#2ca02c"}
LABELS = {"ei": "EI", "ucb": "UCB", "vp_ei": "VP-EI"}
BUDGETS = [20, 50, 100, 200, 500, 1000]
TITLES = {
    "drd2": "DRD2  (saturating)",
    "gsk3b": "GSK3β  (saturating)",
    "jnk3": "JNK3  (window artefact)",
    "logp_sa": "logP-SA  (narrowing)",
    "qed": "QED  (no gain)",
}


def load(path, need=()):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    if not rows:
        raise SystemExit(f"空文件：{path}")
    miss = set(need) - set(rows[0])
    if miss:
        raise SystemExit(f"{path.name} 缺列 {miss}，实际列 {list(rows[0])}")
    return rows


def paired_gain(rows):
    """返回 {(oracle, method, budget): (mean_delta, n_seeds)}。"""
    best = {}
    for r in rows:
        best[(r["oracle"], r["method"], int(r["seed"]), int(r["budget"]))] = float(r["best"])
    buckets = defaultdict(list)
    for (orc, meth, seed, bud), v in best.items():
        if meth == "random":
            continue
        ref = best.get((orc, "random", seed, bud))
        if ref is None:
            continue
        buckets[(orc, meth, bud)].append(v - ref)
    return {k: (sum(v) / len(v), len(v)) for k, v in buckets.items()}


TREND_COLS = ("oracle", "method", "seed", "budget", "best")
main = load(D / "trend_main.csv", TREND_COLS)
b1k = load(D / "trend_b1000.csv", TREND_COLS)
gains = paired_gain(main)
gains1k = paired_gain(b1k)
gains.update(gains1k)

stats = load(D / "stats_main.csv",
             ("method_a", "method_b", "oracle", "budget", "reject_holm", "note"))
sig = {}
for r in stats:
    a, b = r["method_a"].strip(), r["method_b"].strip()
    if "random" not in (a, b):
        continue                       # 三支 GP 两两对比不进本图
    meth = b if a == "random" else a   # 非 random 的一支即被比较的方法
    key = (meth, r["oracle"].strip(), int(r["budget"]))
    sig[key] = (r["reject_holm"].strip().lower() == "true", r["note"].strip())

# A8 预算扫描族（B∈{20,50,200}）：独立族、独立 Holm，标记方式与主族一致。
# 两族在预算上不相交（主族 100/500，扫描族 20/50/200），故直接并入同一 sig 字典。
sweep = load(D / "stats_sweep.csv",
             ("method_a", "method_b", "oracle", "budget", "reject_holm", "note"))
for r in sweep:
    a, b = r["method_a"].strip(), r["method_b"].strip()
    if "random" not in (a, b):
        continue
    meth = b if a == "random" else a
    key = (meth, r["oracle"].strip(), int(r["budget"]))
    sig[key] = (r["reject_holm"].strip().lower() == "true", r["note"].strip())

oracles = ["drd2", "gsk3b", "jnk3", "logp_sa", "qed"]
xs = list(range(len(BUDGETS)))

allv = [v[0] for v in gains.values()]
ylo, yhi = min(allv + [0.0]), max(allv + [0.0])
pad = 0.08 * (yhi - ylo)
ylim = (ylo - pad, yhi + pad)

fig, axes = plt.subplots(2, 3, figsize=(13.33, 7.5))
axes = axes.ravel()

for ax, orc in zip(axes, oracles):
    ax.axvspan(4.5, 5.5, color="0.92", zorder=0)
    ax.axhline(0.0, color="0.45", lw=1.0, ls="-", zorder=1)
    for meth in METHODS:
        ys, xs_solid, xs_dash = [], [], []
        for k, bud in enumerate(BUDGETS):
            g = gains.get((orc, meth, bud))
            ys.append(g[0] if g else float("nan"))
        ax.plot(xs[:5], ys[:5], "-", color=COLORS[meth], lw=1.9, zorder=3)
        ax.plot(xs[4:], ys[4:], "--", color=COLORS[meth], lw=1.9, zorder=3)
        for k, bud in enumerate(BUDGETS[:5]):
            if (meth, orc, bud) not in sig:
                ax.plot(xs[k], ys[k], "o", ms=5, mfc="white",
                        mec=COLORS[meth], mew=1.5, zorder=4)
                continue
            rej, note = sig[(meth, orc, bud)]
            if note == "all_zero":
                ax.plot(xs[k], ys[k], "x", ms=8, color="0.4", mew=2.0, zorder=5)
            elif rej:
                ax.plot(xs[k], ys[k], "o", ms=7, mfc=COLORS[meth],
                        mec="black", mew=1.2, zorder=5)
            else:
                ax.plot(xs[k], ys[k], "o", ms=5, mfc="white",
                        mec=COLORS[meth], mew=1.5, zorder=4)
        ax.plot(xs[5], ys[5], "o", ms=5, mfc="white", mec=COLORS[meth],
                mew=1.2, alpha=0.75, zorder=4)

    ax.set_title(TITLES[orc], fontsize=13, pad=6)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(b) for b in BUDGETS], fontsize=11)
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.35, 5.35)
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(axis="y", ls=":", color="0.85", lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if orc == "jnk3":
        ax.text(0.97, 0.95,
                "GM arms indistinguishable at B=500\n(three pairwise diffs structurally zero)",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=8.5, color="0.4", style="italic")
    if orc == "qed":
        ax.text(0.5, 0.42, "all gains ≤ 0.007, well below the axis scale",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=9.5, color="0.35", style="italic")

for ax in axes[5:]:
    ax.axis("off")

leg = [
    Line2D([], [], color="0.25", lw=1.9, label="formal budgets B ≤ 500"),
    Line2D([], [], color="0.25", lw=1.9, ls="--", label="B = 1000 (A6, descriptive only)"),
    Line2D([], [], marker="o", ls="", ms=7, mfc="0.25", mec="black",
           mew=1.2, label="Holm-significant vs random"),
    Line2D([], [], marker="o", ls="", ms=5.5, mfc="white", mec="0.25",
           mew=1.5, label="not significant"),
]
for meth in METHODS:
    leg.append(Line2D([], [], color=COLORS[meth], lw=2.4, label=LABELS[meth]))
axes[5].legend(handles=leg, loc="upper left", fontsize=10.5, frameon=False,
               handletextpad=0.6, labelspacing=0.45)
axes[5].text(
    0.0, 0.03,
    "Gain vs random, paired on (oracle, seed, budget);\n"
    "mean over 10 seeds.  Holm correction, m = 10 per pair.\n"
    "Coincident lines = identical arms (DRD2 at B = 1000: +0.280).",
    transform=axes[5].transAxes, fontsize=9, color="0.3", va="bottom", linespacing=1.5,
)

fig.supxlabel("annotation budget B", fontsize=12, y=0.045)
fig.supylabel("gain over random (best-so-far)", fontsize=12, x=0.035)
fig.tight_layout(rect=(0.045, 0.075, 1, 1))

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "phase_gain_vs_budget.pdf")
fig.savefig(OUT / "phase_gain_vs_budget.svg")          # 矢量版：Word/PPT 嵌入不再依赖位图
fig.savefig(OUT / "phase_gain_vs_budget.png", dpi=300)  # 300 dpi 位图：旧版 Word 的回退显示
plt.close(fig)

with open(OUT / "phase_gain_vs_budget_data.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["oracle", "method", "budget", "mean_gain_over_random", "n_seeds", "holm_reject", "note"])
    for orc in oracles:
        for meth in METHODS:
            for bud in BUDGETS:
                g = gains.get((orc, meth, bud))
                if not g:
                    continue
                rej, note = sig.get((meth, orc, bud), ("", ""))
                w.writerow([orc, meth, bud, f"{g[0]:.6f}", g[1], rej, note])

print("written:", OUT / "phase_gain_vs_budget.pdf")
print("y-range:", tuple(round(v, 4) for v in ylim))
n_pts = sum(1 for orc in oracles for m in METHODS for b in BUDGETS if (orc, m, b) in gains)
print("points:", n_pts, "significant-marks:", sum(1 for v in sig.values() if v[0]),
      "all-zero:", sum(1 for v in sig.values() if v[1] == "all_zero"))
for orc in oracles:
    g = gains.get((orc, "ei", 1000))
    print(f"  {orc:<8} EI@1000 gain = {g[0]:+.4f}" if g else orc)
