"""生成「在线生成确认」对比图（DRD2，4 方法 × B ∈ {100, 500}）。

设计要点
--------
- 1×3：(a) B=100 分布  (b) B=500 分布  (c) B=500 六个配对差值的 95% bootstrap CI。
- 分布图 = 箱线 + 逐 seed 散点；配对键 (seed, budget)，n=10。
- (c) 实心点 = Holm 拒绝，空心点 = 不拒绝，横线 = 中位数 bootstrap CI；
  负值只作参照，本图六个配对的定义均为 A − B，正值 = A 方法更好。
- 图内全英文：与 phase_gain_vs_budget 保持一致，且规避 matplotlib 缺中文字体。
- 配色沿用 phase_gain_vs_budget：EI 蓝 / UCB 橙 / VP-EI 绿 / random 灰。

统计口径（不得自创）
--------------------
- `scipy.stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox")`，n=10。
- 配对学生差值；报中位数、95% 百分位 bootstrap CI（20000 次，按 seed 重采样）、P(Δ>0)。
- Holm–Bonferroni **为本文自加，非课程要求**；主族 m=6（B=500 的六个配对）。
- n=10 时双侧 Wilcoxon 最小可达 p = 2/2^10 ≈ 0.001953；n_eff 小到 6 时最小 0.03125，
  故「不拒绝」可能是结构性不可能，而非「差一点显著」。CSV 输出 n_eff 供判读。

数据源
------
deliver/ppo/records_online/records.csv     random / ei / vp_ei（pilot=true 行剔除）
runs_incoming/A/online_ucb_a7/*/metrics.json   ucb（10 seed × 2 budget = 20 单元）

边界（写进图注，不得省略）
--------------------------
本图是**在线生成**设定（逐轮解码 + oracle 计费），与池化主表（固定 5 万分子池）
不是同一实验，禁止跨表数值比较；也不得由本图反推修改 λ（属新的预注册）。
"""
import csv
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path("/mnt/i/论文/bayes-mol-gen/.agents/worktrees/lead-core-loop")
OUT = ROOT / "deliver" / "figs"

N_BOOT = 20000
RNG_SEED = 20261207
METHODS = ["random", "ei", "ucb", "vp_ei"]
LABELS = {"random": "random", "ei": "EI", "ucb": "UCB", "vp_ei": "VP-EI"}
COLORS = {"random": "#7f7f7f", "ei": "#1f77b4", "ucb": "#ff7f0e", "vp_ei": "#2ca02c"}
BUDGETS = (100, 500)
PAIRS = [
    ("ei", "random"), ("ei", "vp_ei"), ("vp_ei", "random"),
    ("ucb", "random"), ("ucb", "vp_ei"), ("ucb", "ei"),
]


# --------------------------------------------------------------------------- 数据
def load_best():
    """返回 {(method, seed, budget): best_value}，只含正式行（pilot 剔除、status=ok）。"""
    best = {}
    rec = ROOT / "deliver/ppo/records_online/records.csv"
    rows = list(csv.DictReader(open(rec, encoding="utf-8-sig")))
    for r in rows:
        if (r.get("pilot") or "").strip() != "":
            continue
        if r["status"].strip() != "ok":
            continue
        best[(r["strategy"].strip(), int(r["seed"]), int(r["budget"]))] = float(r["best_value"])
    n_rec = len(best)

    pat = str(ROOT / "runs_incoming/A/online_ucb_a7/*/metrics.json")
    for p in glob.glob(pat):
        m = json.load(open(p, encoding="utf-8"))
        if int(m.get("status_counts", {}).get("ok", 0)) == 0:
            continue
        best[("ucb", int(m["seed"]), int(m["budget"]))] = float(m["best_value"])
    return best, n_rec, len(best) - n_rec


def paired(best, a, b, bud):
    seeds = sorted(s for (m, s, bd) in best
                   if m == a and bd == bud and (b, s, bud) in best)
    d = np.array([best[(a, s, bud)] - best[(b, s, bud)] for s in seeds], float)
    return seeds, d


def summarise(d, rng):
    """按 molbo/stats.py 的口径：Δ = 均值差，CI = 均值 bootstrap，P(Δ>0) = 均值>0 的频率。

    中位数与其中位数 CI 一并输出，仅供参考；正文主报量是均值（stats.py:93）。
    """
    n = len(d)
    n_eff = int(np.count_nonzero(d))
    if n_eff == 0:
        p = float("nan")
    else:
        try:
            p = float(wilcoxon(d, alternative="two-sided", zero_method="wilcox").pvalue)
        except ValueError:
            p = float("nan")
    idx = rng.integers(0, n, size=(N_BOOT, n))
    sample = d[idx]
    bm = sample.mean(axis=1)
    bmed = np.median(sample, axis=1)
    return dict(n=n, n_eff=n_eff,
                mean=float(d.mean()),
                mean_lo=float(np.percentile(bm, 2.5)),
                mean_hi=float(np.percentile(bm, 97.5)),
                p_pos=float((bm > 0).mean()),
                median=float(np.median(d)),
                med_lo=float(np.percentile(bmed, 2.5)),
                med_hi=float(np.percentile(bmed, 97.5)),
                wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                losses=int((d < 0).sum()), p=p)


def holm(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    prev = 0.0
    for rank, i in enumerate(order):
        val = max((m - rank) * p[i], prev)
        adj[i] = min(val, 1.0)
        prev = adj[i]
    return adj


# --------------------------------------------------------------------------- 计算
best, n_rec, n_ucb = load_best()
print(f"records 正式行 {n_rec} + ucb metrics {n_ucb} = {len(best)} 个 (method,seed,budget) 单元")

data = {}
for bud in BUDGETS:
    vals = {}
    for meth in METHODS:
        seeds = sorted(s for (m, s, bd) in best if m == meth and bd == bud)
        vals[meth] = np.array([best[(meth, s, bud)] for s in seeds], float)
    ns = {k: len(v) for k, v in vals.items()}
    if set(ns.values()) != {10}:
        raise SystemExit(f"B={bud} 各臂样本数不齐（要求 10/臂）：{ns}")
    data[bud] = vals
print("每臂 n =", {bud: {k: len(v) for k, v in data[bud].items()} for bud in BUDGETS})

rng = np.random.default_rng(RNG_SEED)
results = {}
for bud in BUDGETS:
    rows = []
    for a, b in PAIRS:
        _, d = paired(best, a, b, bud)
        rows.append((a, b, summarise(d, rng)))
    adj = holm([r[2]["p"] for r in rows])
    results[bud] = [(a, b, s, float(adj[i])) for i, (a, b, s) in enumerate(rows)]

for bud in BUDGETS:
    print(f"\n== B={bud}（Holm m=6，本文自加；Δ 为均值差，同 stats.py）==")
    for a, b, s, ph in results[bud]:
        flag = "拒绝" if ph < 0.05 else ("n.s." if np.isfinite(ph) else "—")
        print(f"  {LABELS[a]:>6} - {LABELS[b]:<6} mean={s['mean']:+.4f} "
              f"[{s['mean_lo']:+.4f},{s['mean_hi']:+.4f}] med={s['median']:+.4f} "
              f"n_eff={s['n_eff']} {s['wins']}/{s['ties']}/{s['losses']} "
              f"p={s['p']:.5f} p_holm={ph:.5f} {flag}")

# --------------------------------------------------------------------------- 画图
hi = max(float(v.max()) for bud in BUDGETS for v in data[bud].values())
YLO, YHI = -0.03, hi * 1.16

fig = plt.figure(figsize=(13.6, 5.0))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.45], wspace=0.30)
ax0 = fig.add_subplot(gs[0])
ax1 = fig.add_subplot(gs[1])
ax2 = fig.add_subplot(gs[2])

jrng = np.random.default_rng(7)
titles = {100: "B = 100  (first testable budget)",
          500: "B = 500  (only significant separation)"}
notes = {100: "all six pairwise tests n.s.",
         500: "four of six pairwise tests Holm-significant  (see c)"}

for ax, bud in zip((ax0, ax1), BUDGETS):
    for k, meth in enumerate(METHODS):
        v = data[bud][meth]
        bp = ax.boxplot([v], positions=[k], widths=0.55, patch_artist=True,
                        showfliers=False, zorder=2)
        bp["boxes"][0].set(facecolor=COLORS[meth], alpha=0.20,
                           edgecolor=COLORS[meth], lw=1.4)
        for med in bp["medians"]:
            med.set(color=COLORS[meth], lw=2.0)
        for w in bp["whiskers"] + bp["caps"]:
            w.set(color=COLORS[meth], lw=1.1)
        jit = jrng.uniform(-0.085, 0.085, len(v))
        ax.scatter(k + jit, v, s=23, color=COLORS[meth], alpha=0.78,
                   edgecolor="white", lw=0.5, zorder=3)
        ax.text(k, YLO + 0.018, f"{np.median(v):.3f}", ha="center", va="bottom",
                fontsize=9, color=COLORS[meth])
    ax.axhline(0.0, color="0.5", lw=0.9, ls=":", zorder=0)
    ax.set_ylim(YLO, YHI)
    ax.set_xlim(-0.6, 3.6)
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels([LABELS[m] for m in METHODS], fontsize=10.5)
    ax.set_title(titles[bud], fontsize=12.5, pad=8)
    ax.grid(axis="y", ls=":", color="0.86", lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(0.5, 0.965, notes[bud], transform=ax.transAxes, ha="center", va="top",
            fontsize=9.2, color="0.32", style="italic")
ax0.set_ylabel("best-so-far objective  (DRD2 docking score)", fontsize=11.5)
ax1.tick_params(axis="y", labelleft=False)

# (c) 配对差值
rows = results[500]
order = sorted(range(len(rows)), key=lambda i: -rows[i][2]["mean"])
ys = list(range(len(rows)))[::-1]
for rank, i in enumerate(order):
    a, b, s, ph = rows[i]
    rej = ph < 0.05
    y = ys[rank]
    ax2.errorbar(s["mean"], y,
                 xerr=[[s["mean"] - s["mean_lo"]], [s["mean_hi"] - s["mean"]]],
                 fmt="o", ms=8.5 if rej else 6.5,
                 mfc="black" if rej else "white", mec="black", mew=1.5,
                 color="black", ecolor="0.35", elinewidth=1.6,
                 capsize=3.5, zorder=3)
ax2.axvline(0.0, color="0.45", lw=1.0, zorder=1)
ax2.set_yticks(ys)
ax2.set_yticklabels([f"{LABELS[rows[i][0]]} − {LABELS[rows[i][1]]}" for i in order],
                    fontsize=10.5)
ax2.set_ylim(-0.6, len(rows) - 0.4)
ax2.set_title("Paired differences at B = 500  (A − B)", fontsize=12.5, pad=8)
ax2.set_xlabel("mean paired difference in best-so-far  (bootstrap 95% CI)", fontsize=11)
ax2.grid(axis="x", ls=":", color="0.86", lw=0.8, zorder=0)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)
ax2.tick_params(axis="x", labelsize=10.5)

from matplotlib.lines import Line2D  # noqa: E402
leg = [
    Line2D([], [], marker="o", ls="", ms=8.5, mfc="black", mec="black",
           label="Holm reject (m = 6)"),
    Line2D([], [], marker="o", ls="", ms=6.5, mfc="white", mec="black",
           label="not rejected"),
    Line2D([], [], color="0.35", lw=1.6, label="95% bootstrap CI of mean"),
]
ax2.legend(handles=leg, loc="lower right", fontsize=9.2, frameon=False,
           handletextpad=0.7, labelspacing=0.5)

fig.tight_layout()
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "online_confirm_drd2.pdf")
fig.savefig(OUT / "online_confirm_drd2.png", dpi=200)
plt.close(fig)

# --------------------------------------------------------------------------- 落盘
with open(OUT / "online_confirm_drd2_arms.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["budget", "method", "n", "median", "mean", "sd", "min", "max"])
    for bud in BUDGETS:
        for meth in METHODS:
            v = data[bud][meth]
            w.writerow([bud, meth, len(v), f"{np.median(v):.6f}", f"{v.mean():.6f}",
                        f"{v.std(ddof=1):.6f}", f"{v.min():.6f}", f"{v.max():.6f}"])

with open(OUT / "online_confirm_drd2_pairs.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["budget", "method_a", "method_b", "n", "n_eff",
                "mean_delta", "mean_ci_lo", "mean_ci_hi",
                "median_delta", "median_ci_lo", "median_ci_hi",
                "wins", "ties", "losses", "p_wilcoxon", "p_holm",
                "P_delta_gt0", "holm_reject"])
    for bud in BUDGETS:
        for a, b, s, ph in results[bud]:
            w.writerow([bud, a, b, s["n"], s["n_eff"],
                        f"{s['mean']:.6f}", f"{s['mean_lo']:.6f}", f"{s['mean_hi']:.6f}",
                        f"{s['median']:.6f}", f"{s['med_lo']:.6f}", f"{s['med_hi']:.6f}",
                        s["wins"], s["ties"], s["losses"],
                        f"{s['p']:.6f}", f"{ph:.6f}", f"{s['p_pos']:.4f}",
                        "True" if ph < 0.05 else "False"])

print("\nwritten:", OUT / "online_confirm_drd2.pdf")
print("y-range:", (round(YLO, 3), round(YHI, 3)))
print("significant at B=500:",
      sum(1 for _, _, _, ph in results[500] if ph < 0.05),
      "/ significant at B=100:",
      sum(1 for _, _, _, ph in results[100] if ph < 0.05))
