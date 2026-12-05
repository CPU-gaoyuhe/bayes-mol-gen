# WP2 预注册 v1（实验 A · 席位 4）

> **冻结前不得跑主表。** 本文件在看 10-seed 正式结果之前写定；之后任何改动进 §8 CHANGELOG。
> 依据：`docs/答复_A问题清单_v1.md` §2-#7（主报量改 excess hit rate + AURC）、
> `docs/预注册_统计分析_v1.md`（全组统计口径）、`docs/方案_定稿_v1.0.md` §5。
> 作者：A 席 · 日期：2026-12-06 · 状态：**待组长签字**

## 1. 研究问题

C3：**σ 校准得好，是否真的转化为决策收益？**

具体拆成两个可检验问题：

- **Q1（校准 → 选点）**：在 same-pool / same-K / same-β 下，
  校准后的 UCB 是否优于未校准的 UCB？
- **Q2（选点策略的相对位置）**：μ-top、UCB、随机三者在低预算标注场景下的排序如何？

## 2. 端点与数据

| 项 | 取值 |
|---|---|
| 端点 | **BBB_Martins**、**hERG** 两个分类端点 |
| Caco2_Wang | **不跑**（单位/是否取 log/阈值方向未冻结，组长 12/10 另发） |
| 数据源 | TDC 官方 `.tab`，`data/tdc/<endpoint>.tab` |
| 划分 | 组长 `configs/splits/<endpoint>.json`（schema `scaffold_split/v1`，`indices_base=0`，`dedup=false`） |
| 评价范围 | **test 分区内部**，不与任何 5 万池求交 |
| conflict 行 | `conflict_rows` 留在表内但**不计入任何指标**，单独报 `N_conflict` |
| 预训练模型 | BBB/hERG 用 TDC 官方模型（`oracle/bbb_martins_current.pkl` 等），版本与 sha256 进 manifest |

## 3. 预测与选点

**UQ（预测不确定度）**

| 名称 | 做法 | 状态 |
|---|---|---|
| `ensemble` | MLP 集成 5 成员，bootstrap 子样本，`σ` = 成员标准差 | 已实现 |
| `isotonic` | 校准集上 isotonic 校准概率，`σ = √(p(1−p))` | 已实现 |
| `distance` | `σ = 1 − max Tanimoto(train)`，不看标签 | 已实现 |
| `mc_dropout` / `evidential` | — | **分类端点不跑**（组长 §2-#11） |

**选点策略（4 个，全部固定）**

| 名称 | 打分 |
|---|---|
| `random` | 均匀随机排列（`random_order`，非「排序后的子集」） |
| `mu_top` | `μ` |
| `ucb` | `μ + β·σ` |
| `calibrated_ucb` | `μ_cal + β·σ_cal`（isotonic 校准后） |

**β**：在 **calibration 集**上选，网格 `{0.5, 1.0, 2.0}`；选定值写入 config 并进 manifest。
不同策略共用同一个 β（公平性要求）。

## 4. 主报量与次报量

**主报量（Q1 主检验用）**

| 量 | 定义 |
|---|---|
| `excess hit rate@K` | `hit_rate@K − base_rate(test)`，即相对随机基线的净提升 |
| `AURC` | 风险—覆盖曲线下面积（越小越好），全 test 排序 |

理由：三端点阳性率 69% / 76%，`EF` 的理论上限只有 **1.45 / 1.31**（组长 v1.1 §0 实测），
`EF` 在 K 大时必然趋近 1，不具备区分力。此改动属**设计期决策**，不是看到结果后改指标。

**次报量（附表）**

`hit rate@K`、`EF@K`、`cost_per_hit`、`n_hits`、`N_conflict`、`n_evaluable`。

## 5. K 网格与配对

- **K ∈ {10, 25, 50, 100}**（组长 §0-#5）。
- K 超过该端点 test 可评价数时，**保留单元格**并标 `n_evaluable` 与原因，不删（§2-#6）。
- 配对键 = **`(endpoint, seed, K)`**；对齐后断言两侧集合完全相等，不许 inner join 静默丢半边。

## 6. 检验族与多重比较

| 层 | 比较 | 检验 | 校正 |
|---|---|---|---|
| **主族** | `calibrated_ucb` vs `ucb` | 配对 Wilcoxon 双侧，n=10 | **Holm**，对 2 端点 × 4 K = **8 个检验** |
| 次族（描述性） | `mu_top` vs `random`、`ucb` vs `random` | 同左 | 报 95% 配对 bootstrap CI 与 `P(Δ>0)`，不做校正 |

- `n<10` 直接报错，不许降级 t 检验。
- Δ = 本策略 − 对照；`P(Δ>0)` 由配对 bootstrap（10k 次）估计，**不是后验概率**。
- 效应量：Cliff's δ。

## 7. 排除与失败规则

| 情形 | 处理 |
|---|---|
| `isnan` 预测 | 该分子不参与排序，但**计入 `n_evaluable` 与失败计数**，并在表中注明 |
| 选点落在 conflict 行 | 跳过并取下一个，记录跳过次数 |
| 拟合失败 / 收敛警告 | run 标 `status=failed` + `note`，**保留进表**，不删 |
| 同一 (endpoint, seed, K) 缺失 | 不插补、不外推，整格标缺并在表中保留 |

## 8. 负结果表述预案（事先写定）

- `calibrated_ucb` 不优于 `ucb` → 写「校准改善未转化为决策收益」，作为**增益边界在评估层的第二条独立证据**，写入 5.2 与第 6 章，**不重跑、不换指标**。
- 全部策略都不优于随机 → 写「该数据规模与指标下无可测的选点收益」，同样不返工。
- CI 跨 0 → 一律写「无显著差异」，不得表述为「更好」或「趋势性更好」。

## 9. CHANGELOG

| 日期 | 变更 | 理由 |
|---|---|---|
| 2026-12-06 | 建立 v1 | 依组长 §2-#7 把主报量改为 excess hit rate + AURC |

## 10. 冻结前待确认 → **已由组长关闭（2026-12-05）**

| # | 问题 | 裁定 |
|---|---|---|
| 1 | BBB/hERG 的命中类别与计数单位 | **确认**：命中 = `label == 1`（bbb/herg 的正类即 TDC 原表的 `Y==1`）；同结构多次测量**每行独立计**，`conflict_rows` 里的行**整行剔除**、不进任何指标，单独报 `N_conflict`。注意 `conflict_rows` 散布在三个分区，只有落在 test 的那部分降低可评价数（实测 bbb 3 行、caco2 10 行、herg 0 行 → 可评价 405/172/131）。 |
| 2 | β 按 calib AURC 选还是按 hit rate@K 选 | **按 calib AURC**，与主报量同向。三档差 <0.005 取 1.0 报"β 不敏感"，不得挑最好。 |
| 3 | 主族是否缩到 2 端点 × 2 关键 K | **不缩，维持 m=8（2 端点 × 4 K）**。n=10 时 Wilcoxon 最小可及 p=2/2¹⁰=0.001953，Holm 校正后 8×p_min=0.0156<0.05，**在可行域内**（可行上界 m≤25）；缩到 4 只换一点功效，代价是丢掉 K 依赖性。代价写 Limitation（m=8 时只有 p≤0.0059 能存活），**不许看到结果再改回 4**。 |

## 11. 组长签字

**签字状态：有条件通过（2026-12-05，lead 席）。** 条件已在同批提交中修复：

1. `molbo/wp2/splits.py::load_split` 原先读不了组长发布的任何一份划分文件
   （组长 schema 把分区嵌在 `partitions` 下），已改为兼容两种布局；
   新增 `load_conflict_rows()`。**这是签字前必须修的**——否则 §2 的
   "划分只用组长给的索引"这条硬规则在代码里根本执行不了。
2. `molbo/wp2/metrics.py` 的 `aurc_random` 原写成基线阳性率（0.765），
   应为 `1 - 基线阳性率`（0.235），已修，`excess_aurc = aurc - aurc_random`。
3. `configs/A_wp2.yaml` 的划分路径 / `index_base` / `output.runs` 三处已改死
   （正式路径 `configs/splits/`，索引基准 0 起，WP2 永不写 `runs/`）。

**对 §4 主报量的独立提醒（不构成签字条件，但请在设计上考虑）：**
AURC 的随机基线噪声在 test 规模下有量级问题。以 base=0.70、n=2000 实测，
随机排序的 `excess_aurc` 标准差约 **0.0145**（1σ）；hERG test 仅 131 行缩放后
1σ 约 **0.057**。配对差分能抵掉一部分（同一批分子、同一排序比的不是绝对值），
但 K 很小时 `hit rate@K` 的方差明显更小。建议主表**两列并报**
（`excess hit rate@K` 与 `AURC`），不要让 AURC 单独承担 8 个检验里的 4 个
而 hit rate 只作次报量。若采纳，走 §8 CHANGELOG 记一条，不重跑已跑结果。

