# 图注：增益—预算相图

文件：`deliver/figs/phase_gain_vs_budget.pdf`（矢量）/ `.png`（300 dpi 位图）/ `.svg`（矢量，Word 与 PPT 嵌入用）
数据：`deliver/figs/phase_gain_vs_budget_data.csv`（90 点，可与图逐点核对）
脚本：`deliver/figs/make_phase_fig.py`

对应方案贡献 **C2（增益—预算相图）**，PPT 第 9 页「生死页」。

---

## 中文图题（Word 用）

**图 X　相对随机采样的增益随标注预算的变化。** 纵轴为 `best-so-far(method) − best-so-far(random)` 的 10 个种子配对均值，配对键 `(oracle, seed, budget)`；横轴为标注预算 B。实线覆盖正式预算 B ≤ 500，虚线为事后追加的 B = 1000（amendment A6，描述性，不配 p 值、不进检验族）。实心点加黑边表示该格在 Holm–Bonferroni 校正后显著；空心点表示不显著。显著标记来自**两个彼此独立校正的族**：主族覆盖 B = 100 / 500（每个方法对内部 m = 10，A3 冻结），扫描族覆盖 B = 20 / 50 / 200（每个方法对内部 m = 15，amendment A8 事后扩族、方向保守）；两族预算不相交，不合并校正。五个分面共用**同一纵轴刻度**，因此 QED 的曲线贴着零线是「增益可忽略」的直接证据，而非缩放造成的假象。重合的线表示不同采集准则给出逐位相同的选点（DRD2 与 GSK3β 在 B = 1000 处三支同解）。

## 英文 caption（`fig_caption_en`）

**Figure X. Gain over random sampling as a function of annotation budget.** Vertical axis: seed-paired mean of `best-so-far(method) − best-so-far(random)`, paired on `(oracle, seed, budget)`. Solid lines cover the formal budgets B ≤ 500; dashed segments show the post-hoc B = 1000 extension (amendment A6, descriptive only — no p-values, outside the test family). Filled markers with black edges mark Holm-significant cells within each method pair (m = 10, five oracles × {B = 100, 500}); open markers are non-significant. All panels share one vertical scale, so QED's curve lying on zero is direct evidence of negligible gain rather than an artefact of scaling. Coincident lines indicate arms that selected identical molecules (three arms coincide at B = 1000 for DRD2 and GSK3β).

---

## 三条必读（讲稿与正文都要用）

1. **QED 贴零不是画错。** 统一纵轴下 QED 全部格 |Δ| ≤ 0.0070。EI 在 B=100 / B=500 两格**不显著**（p_holm = 0.0547 / 0.0840）；UCB 与 VP-EI 在这两格虽然 Holm 显著，效应量同样只有 0.002–0.007。**统计显著与实质增益在这里是分离的**——这正是「增益边界」要表达的区分，不能说成「QED 上全不显著」。

2. **JNK3 的曲线在 B=500 之后才分开。** EI / VP-EI 从 0.263 升到 0.440，UCB 只升到 0.293，三支在 B=500 处挤在 0.263 是 500 步窗口的巧合，不是池上限。「池上限饱和」只对 DRD2 / GSK3β 成立。

3. **三支方法彼此从不显著。** EI / UCB / VP-EI 之间的可检验格**全部不拒绝**：主族 30 格（`stats_main.csv` 中 `ei−ucb` / `ei−vp_ei` / `ucb−vp_ei` 各 0/10）加扫描族 42 格（`stats_sweep.csv`，同三对各 0/15、有两格差值恒零标不可检验），合计 **72 格 0 拒绝**。图上三线贴近是真实的统计不可区分，不是绘图压缩。

---

## 使用边界（不得违反）

- B = 1000 段**不得**标显著性、不得给 p 值、不得并入任何检验族。
- 扫描族（B=20/50/200）**不得**与主族合并成 m = 25 再校正；两族独立报告。
- 不得由本图读出「B=200 的增益显著高于 B=500」——两档各自显著，但两档之差的检验未做。
- 不得由本图读出「VP-EI 优于 EI」——两者在主族里不显著。
- 不得由 QED 的贴零曲线写「BO 在 QED 上有效」，也不得写「QED 上全部不显著」（EI 不显著，UCB / VP-EI 显著但效应量为零）。
- 图内已印「Holm correction, m = 10 per pair」；正文另需披露 **Holm–Bonferroni 为本文自加，非课程要求**。

## 重建

```bash
wsl -e bash -lc 'cd <repo> && /root/envs/molbo-lead/bin/python deliver/figs/make_phase_fig.py'
```

输入：`deliver/stats/trend_main.csv`（1000 行逐 seed，B ∈ {20,50,100,200,500}）、`deliver/stats/trend_b1000.csv`（200 行逐 seed，B = 1000，`family=descriptive_a6`）、`deliver/stats/stats_main.csv`（60 格，取 `reject_holm`）。
