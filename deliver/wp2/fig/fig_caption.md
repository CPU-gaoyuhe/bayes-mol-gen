# WP2 主族图注（A-4）

> 2026-12-07 · 实验 A（urica001）
> 对应《补加清单_20261207》A-4。两张矢量图（PDF），放在 `deliver/wp2/fig/`。
> **数据源**：`deliver/wp2/records/records.csv`（A7 权威集，320 行）。
> **生成方式**：`python -m molbo.wp2.make_figs`（脚本已入库，可复现）。

---

## 图 1 · `fig_wp2_hitk.pdf`

**题注（可直接用）**

> **图 1**　两个分类端点上 top-K 命中率随 K 的变化。
> 每个点为 10 个官方 seed（1000–1009）的均值，误差棒为按 seed 重采样 10,000 次得到的
> 95% 百分位区间（描述性区间，非检验结果）。虚线为端点基线阳性率
> （BBB 0.760、hERG 0.740），即随机选点的期望命中率。
> 三种 BO 选点策略（μ-top、UCB、calibrated UCB）均高于基线；
> calibrated UCB 在两个端点上均低于 μ-top 与 UCB。

**技术说明**

| 项 | 内容 |
|---|---|
| 端点 | `bbb_martins`（分类）、`herg`（分类） |
| 策略 | `mu_top`、`ucb`、`calibrated_ucb`、`random` |
| K | 10 / 25 / 50 / 100 |
| n | **10**（官方 seed 1000–1009） |
| 纵轴 | 原始 top-K 命中率 |
| 误差棒 | 按 seed bootstrap 10,000 次，95% 百分位 |

**与统计表的口径对应**：正文主表用的是 `excess hit rate@K = hit_rate − base_rate`。
同一端点内 `base_rate` 为常数，故**排序与原始命中率完全一致**；本图画原始值是为了
让基线（虚线）可直接对照，避免"富集到 1.31 倍"这种脱离基线的读数。

**关于两条线重合**：BBB 上 `mu_top` 与 `ucb` 在 **K=10 与 K=25 时均为 1.000**（EF 上限 1.31 已饱和），
两点完全重合；**K=50 时为 0.998 对 1.000**（非常接近但不相等）。为让两条线都可见，
`μ-top` 使用**空心圆标记**并做了 1.8% 的横向错位（仅为可读性，不改变数值）。

---

## 图 2 · `fig_wp2_aurc.pdf`

**题注（可直接用）**

> **图 2**　两个分类端点上的 excess AURC（风险—覆盖曲线下面积相对随机排序的差值）。
> 每个点为 10 个官方 seed 的均值，误差棒为按 seed 重采样 10,000 次的 95% 百分位区间。
> **数值越小越好**；虚线为 0（与随机排序持平），低于虚线表示优于随机。
> 三种 BO 策略均低于 0，但提升幅度依次为 μ-top ≈ UCB > calibrated UCB。

**技术说明**

| 项 | 内容 |
|---|---|
| 指标 | `excess_aurc = AURC − (1 − 基线阳性率)`，**越小越好** |
| AURC 定义 | 风险—覆盖曲线下面积；风险 = 前 c 个候选中的未命中比例（`molbo/wp2/metrics.py:93`） |
| n | **10** |
| 误差棒 | 按 seed bootstrap 10,000 次，95% 百分位 |
| 与 K 的关系 | AURC 与 K 无关（整条排序曲线的面积），故每端点一个点 |

---

## 两张图共同的口径声明（建议一并写进图注或正文）

| 项 | 内容 |
|---|---|
| 数据版本 | **`protocol_revision = A7`**、`tie_policy = seeded`（平局由 seed 派生，不依赖数据集行序） |
| 环境 | **E2**（Windows；rdkit 2023.09.6，scikit-learn 集成 5 成员；核心依赖与 E1 对齐，GPU 构建按机器分别 pin） |
| 划分 | 正式 scaffold 划分 `configs/splits/*.json`（Murcko 骨架分组，conflict 行三分区整行剔除） |
| 检验 | 配对双侧 Wilcoxon（`zero_method="wilcox"`）+ **Holm 校正**（m=10）。**Holm 校正为本文自加，非课程要求** |
| 谁做检验 | **p 值与显著性判定由组长侧执行**；本图只呈现点估计与 bootstrap 区间 |
| 复现 | `python -m molbo.wp2.make_figs`（读 `deliver/wp2/records/records.csv`，版本不符会直接报错退出） |

---

## 未被本图覆盖的内容

- **主族配对检验的 p 值**：不在这两张图里，见 `deliver/stats/stats_wp2.csv`（组长产出）。
- **UQ 维度展开（A-1）**：那是另一批数据（`runs_incoming/A/wp2_uq_records/`），
  不在主族图上；若需并列展示，需另出一图并明确它是**探索性**的。
