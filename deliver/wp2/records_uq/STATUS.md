# `records_uq`：UQ 维度展开（A-1，路线甲-部分）

> 2026-12-07 · 实验 A（urica001）
> 位置与列结构按组长第五轮 **Q7** 裁定：表在 `deliver/wp2/records_uq/`，
> **`strategy` 保持 4 个固定值**，UQ 维度放独立列 `uq`。

## 1. 内容

| 项 | 值 |
|---|---|
| 行数 | **480**（2 端点 × 10 正式 seed × 6 臂 × 4 K） |
| `strategy` 取值 | `random` / `mu_top` / `ucb` / `calibrated_ucb`（**4 个固定值，未改语义**） |
| `uq` 取值 | `na`（random 臂）/ `ensemble` / `distance` / `conformal` |
| K | 10 / 25 / 50 / 100 |
| seed | 1000–1009（正式） |
| 原始 run | `runs_incoming/A/wp2_uq_a1c/`（480 个 run 目录） |
| 环境 | E2；`tie_policy=seeded`、`protocol_revision=A7` |

**6 个臂**：`na/random`、`ensemble/mu_top`、`ensemble/ucb`、`distance/ucb`、
`conformal/mu_top`、`conformal/calibrated_ucb`。

## 2. ⚠ `conformal` 这个标签的实际算法是 `isotonic`

分类端点（bbb / hERG）走的是**保序回归校准**：

```python
mu_cal    = iso.apply(fit_te.mu)                        # μ 被重估
sigma_cal = IsotonicCalibrator.bernoulli_sigma(mu_cal)  # σ 由新 μ 推出
```

**μ 与 σ 都变了**。所以：

- `conformal/mu_top` **不是** `ensemble/mu_top` 的重复臂，必须单独跑（已跑）；
- 产物用 `calibration_kind` 列记录真实算法：`conformal` 臂 → `isotonic`，其余 → `none`；
- 正文应写 **isotonic**，不要写 split-conformal（后者只用于回归端点 Caco2）。

`conformal` 这个 uq 标签保留**仅为与已交付的 run ID 对齐**（`A_wp2_conformal_*`）。

## 3. 结果（K=10，10 seed 均值）

| 端点 | ensemble/μ-top | ensemble/ucb | **conformal/μ-top** | conformal/calibrated | random | **distance/ucb** |
|---|---:|---:|---:|---:|---:|---:|
| bbb | **1.000** | 1.000 | 0.970 | 0.920 | 0.680 | **0.600** |
| herg | 0.960 | **0.970** | 0.950 | 0.890 | 0.780 | **0.400** |

**excess_AURC**（越小越好）：

| 端点 | ensemble/μ-top | ensemble/ucb | conformal/μ-top | conformal/calibrated | random | distance/ucb |
|---|---:|---:|---:|---:|---:|---:|
| bbb | **−0.1658** | −0.1643 | −0.1594 | −0.1345 | +0.0091 | **+0.0378** |
| herg | −0.1429 | **−0.1437** | −0.1299 | −0.1172 | −0.0119 | **+0.1145** |

**排序在两个端点、两类度量上完全一致**：
`ensemble` > `conformal/μ-top` > `conformal/calibrated_ucb` > `random` > `distance`。

**三条结论**：

1. **isotonic 的 μ 单独就有害**：`conformal/μ-top`（0.970/0.950）< `ensemble/μ-top`（1.000/0.960）；
2. **再加校准后的 σ 更差**：`calibrated_ucb`（0.920/0.890）又低一档；
3. **距离新颖度是负收益**：两个端点上**都低于 random**，AURC 也是唯一为正的臂。

## 4. 未跑的格（理由）

| 格 | 理由 |
|---|---|
| `mu_top@distance` | μ 是训练集阳性率**常数**（实测 405 个分子仅 1 个唯一值），全同分，取前 K 只由平局规则决定 |
| `calibrated_ucb@distance` | 对常数预测做 σ 校准无语义 |
| `ucb@conformal` | `ucb` 与 `calibrated_ucb` **函数体完全相同**（`score = μ + βσ`），只保留后者 |
| `mc_dropout` / `evidential` | 只有契约、实现未完成（**不是缺 torch**：`_HAS_TORCH=True`） |

## 5. 口径纪律

- **不含 p 值**：`aggregate.md` 只有描述量；配对检验由组长侧出。
- 10 个 seed 共享同一测试划分，4 个 K 又共用同一条排序的 AURC，**都不是额外独立样本**。
- 本表**未并入** `deliver/wp2/records/`（那是 A7 主族 320 条），两者不可混合统计。

## 6. 复现

```bash
python -m molbo.wp2.uq_summary deliver/wp2/records_uq   # 只出描述量
```
