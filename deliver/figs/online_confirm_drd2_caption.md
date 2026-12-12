# 图注：在线生成确认（DRD2）

**文件**：`deliver/figs/online_confirm_drd2.pdf`（矢量）/ `.png`（200 dpi 预览）
**数据**：`online_confirm_drd2_arms.csv`（8 行 = 4 臂 × 2 预算）、`online_confirm_drd2_pairs.csv`（12 行 = 6 配对 × 2 预算）
**重建**：`/root/envs/molbo-lead/bin/python deliver/figs/make_online_fig.py`
**对应正文**：第 5 章「在线生成确认」节（内容包 §5.6 之后的独立节）

---

## 中文图题（图下居中，五号宋体）

图 5-x　在线生成确认：DRD2 上四种取点准则的终点分布与配对差值

## 英文 caption（**不进入报告正文**；2026-12-12 定稿已删除全部英文图题，本节仅留作英文摘要 / 投稿版备用）

**Figure 5-x. Online-generation confirmation on DRD2.** (a) Best-so-far objective after
B = 100 oracle calls; (b) after B = 500. Boxes span the interquartile range with the
median marked; dots are individual seeds (n = 10 per arm). (c) Mean paired differences
at B = 500 with 95% percentile bootstrap confidence intervals. Filled markers denote
Holm rejections (m = 6, self-added, not a course requirement); open markers denote
non-rejections. This is an *online generation* experiment (molecules decoded round by
round and scored by the oracle), **not** a pool-based experiment, and its axes are not
comparable to those of the pool-based main matrix.

---

## 三条必读（谁引用这张图都必须先知道）

### 1. VP-EI 在在线设定下方向反转，且是显著的反转

池化实验里 λ = 0.1 在 JNK3 上是 **+0.044** 的正收益（0.548 → 0.592），这个 λ 因此被冻结。
把同一个 λ 搬到 DRD2 的**在线**设定，`EI − VP-EI = +0.1698`，95% CI `[+0.1115, +0.2215]`，
`p_holm = 0.02344`，9 胜 0 负 1 平 —— **VP-EI 显著更差**。

机制不在 λ 的取值，在候选的来源：池化设定里高 σ 意味着"池子里没见过的角落"，罚它是保守；
在线设定里候选由随机解码产生、多样性本来就由采样提供，罚 σ 等于掐掉唯一的探索渠道。
**λ 的语义依赖"候选是怎么来的"**，这句话是本图的中心结论。

### 2. B=100 六格全不显著，"在线生成已全面确认"写不得

B=100 的六个配对 `p_holm` 全部为 1.000（`ucb − ei` 为 0.875），无一可拒绝。
最容易被误读的是 `EI − random`：`P(Δ>0) = 0.9905`，但 `p_wilcoxon = 0.0977`、
`p_holm = 0.586`。**`P(Δ>0)` 是配对 bootstrap 的频率量，不是后验概率，也不能替代检验**
——这条必须与图同时出现，否则读者会把 0.99 读成"显著"。

### 3. 两个"不显著"是结构性的，不是"差一点"

- `vp_ei − random`：`n_eff = 6`（10 个种子里 4 个差值恰为零）。n=10 双侧 Wilcoxon 在
  n_eff = 6 时最小可达 p = 0.03125，因此它**在数学上几乎不可能被拒绝**。
- `ucb − ei`：`n_eff = 2`（8/10 个种子差值恰为零），均值差 +0.0161 全部由 2 个种子驱动。
  `p_holm = 0.875`，`P(Δ>0) = 0.8879` —— 同样是频率量高、检验无力的组合。

所以正文只能写「不可区分」，**不得写「最优方法从 EI 变为 UCB」**。UCB 的均值（0.4307）确实
略高于 EI（0.4145），但 0.0161 的差值统计上不可分辨。

---

## 使用边界（禁做清单）

- ❌ 与池化主表（固定 5 万分子池、`deliver/stats/stats_main.csv`）做跨表数值比较。
- ❌ 由本图反推修改 λ —— 另起预注册，不是本图的推论。
- ❌ 把 B=100 的 `P(Δ>0) = 0.99` 写成"显著"或"已验证"。
- ❌ 写"在线生成已全面确认" —— 确认范围限定 DRD2 单一 oracle。
- ❌ 写"VP-EI 优于 EI" —— 方向相反且显著。
- ❌ 写"最优方法从 EI 变 UCB" —— 两者不可区分。
- ❌ 删掉图注里「online generation, not pool-based」这句限定。

---

## 数据与统计口径

| 项 | 值 |
|---|---|
| 端点 | DRD2（PPO-latent oracle，`ppo:drd2`） |
| 方法 | `random` / `ei` / `ucb` / `vp_ei` |
| 预算 | B ∈ {100, 500}（oracle 计费调用数） |
| 种子 | 1000–1009，n = 10/臂（预跑 seed 0–4 已剔除，`pilot=true` 行不进任何统计） |
| 主报量 Δ | **均值差**（`molbo/stats.py:93`，bootstrap 统计量为 `d[idx].mean(axis=1)`） |
| 95% CI | 20000 次均值 bootstrap 百分位区间，`RNG_SEED = 20261207` |
| 检验 | `scipy.stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox")` |
| 多重比较 | Holm–Bonferroni，m = 6（B=500 六个配对），**本文自加、非课程要求** |
| n=10 可达下界 | 双侧 Wilcoxon 最小 p = 2/2¹⁰ ≈ 0.001953；`n_eff = 6` 时最小 0.03125 |

### B=500 全表

| 比较 | 均值差 | 95% CI | n_eff | 胜/平/负 | p | p_holm | 拒绝 |
|---|---:|---|---:|---:|---:|---:|---|
| `ucb − random` | +0.2328 | [+0.1459, +0.3220] | 9 | 9/1/0 | 0.003906 | **0.02344** | 是 |
| `ei − random` | +0.2167 | [+0.1263, +0.3120] | 10 | 9/0/1 | 0.003906 | **0.02344** | 是 |
| `ucb − vp_ei` | +0.1860 | [+0.1330, +0.2293] | 9 | 9/1/0 | 0.003906 | **0.02344** | 是 |
| `ei − vp_ei` | +0.1698 | [+0.1115, +0.2215] | 9 | 9/1/0 | 0.003906 | **0.02344** | 是 |
| `vp_ei − random` | +0.0469 | [−0.0528, +0.1450] | 6 | 4/4/2 | 0.437500 | 0.87500 | 否 |
| `ucb − ei` | +0.0161 | [+0.0000, +0.0472] | 2 | 2/8/0 | 0.500000 | 0.87500 | 否 |

### B=100 全表（全不显著）

| 比较 | 均值差 | 95% CI | n_eff | p_holm |
|---|---:|---|---:|---:|
| `ei − random` | +0.1078 | [+0.0102, +0.2286] | 9 | 0.586 |
| `ucb − random` | +0.0783 | [−0.0405, +0.2135] | 10 | 1.000 |
| `vp_ei − random` | +0.0777 | [−0.0451, +0.2156] | 10 | 1.000 |
| `ei − vp_ei` | +0.0302 | [−0.0155, +0.1060] | 2 | 1.000 |
| `ucb − vp_ei` | +0.0007 | [−0.0091, +0.0104] | 4 | 1.000 |
| `ucb − ei` | −0.0295 | [−0.1022, +0.0158] | 5 | 1.000 |

### 四臂终点（均值 ± 标准差）

| 臂 | B=100 | B=500 |
|---|---|---|
| `random` | 0.1079 ± 0.0896 | 0.1978 ± 0.1263 |
| `ei` | 0.2158 ± 0.1955 | 0.4145 ± 0.1182 |
| `ucb` | 0.1863 ± 0.1806 | 0.4307 ± 0.0910 |
| `vp_ei` | 0.1856 ± 0.1812 | 0.2447 ± 0.1229 |

**为什么 (a) 和 (b) 共用同一纵轴**：B=100 的绝对值整体低于 B=500，这是预算效应本身；
分轴会掩盖"B=100 的 EI 上限已经触及 B=500 的 UCB 中位数"这类事实。本图不缩放单格。

---

## 与池化节的边界（写给 Reader 的一段话）

本节与第 5 章主矩阵（池化设定）回答的是两个不同问题：主矩阵问「固定候选池里，准则能否
在有限预算内挑出更好的分子」，本节问「候选由模型逐轮解码时，同一准则的行为是否保持」。
两者共享 oracle 与种子，但**候选生成机制不同**，因此：

- 数值不可跨表比较（0.4307 与主表的任何数没有对应关系）；
- 结论不可外推（DRD2 单点，未覆盖其余 4 个 oracle）；
- λ 的适用性不可外推（这正是本节的主要发现）。
