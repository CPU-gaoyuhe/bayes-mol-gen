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

## 10. 冻结前待确认

1. BBB/hERG 的**命中类别**（当前取 `label == 1`）与**同结构多次测量的计数单位**（当前：每行独立计，conflict 行整组剔除）。
2. β 的**选定方式**：在 calibration 集上按 AURC 选，还是按 hit rate@K 选？当前默认 AURC。
3. 主族是否只保留 2 端点 × 2 关键 K（10、50），把 K=25/100 降为描述性——取决于组长的统计口径。
