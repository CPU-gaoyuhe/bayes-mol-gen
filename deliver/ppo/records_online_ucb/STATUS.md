# `records_online_ucb`：在线 `ucb` 补跑（A7 第 6 项）

> 2026-12-07 · 实验 A（urica001）
> 依据：组长第五轮裁定 §5（`docs/决策_组长裁定_第五轮_20261207.md`）——**另起表，不并入 `records_online`**。

## 1. 为什么是单独一张表

`records_online/records.csv` 是 **3 策略 × 2 预算 × 15 seed（10 正式 + 5 先导）= 90 行**，
它的配对完整性建立在「三策略共享同一批 seed」之上。

把 `ucb` 并进去会：

- 改变该表的策略数（3 → 4），破坏既有配对假设；
- 让「90 行」这个被多处引用的口径失效。

另起一张 20 行的表、并在正文注明「`ucb` 臂为 A7 第 6 项补跑」更可追溯。

## 2. 内容

| 项 | 值 |
|---|---|
| 行数 | **20**（10 正式 seed × 2 预算） |
| 策略 | 只有 `ucb` |
| seed | 1000–1009（正式） |
| 预算 | 100 / 500 |
| oracle | `ppo:drd2` |
| β | `ACQSelector` 默认 **2.0**（未扫描、未按 calib 选） |
| 原始 run | `runs_incoming/A/online_ucb_a7/`（20 个 run 目录） |

## 3. ⚠ 结论口径：`ucb ≈ ei`，不是「最优方法变了」

**不得写**「在线最优方法从 EI 变成 UCB」。复核事实：

| 项 | 值 |
|---|---|
| `ucb − ei`（B=500）逐位相同的 seed | **8/10**（1000/1001/1002/1003/1005/1006/1007/1009） |
| ucb 更高的 seed | 2 个（1004、1008） |
| ucb 更低的 seed | **0 个** |
| 中位差 | **+0.0000** |
| 均值差 | +0.0161（完全由那 2 个 seed 驱动） |
| 有效样本 `n_eff` | **2** |

中位差为 0、有效样本只有 2 个 ⇒ **结构性不可拒绝**。

**正确的完整图景**（B=500，组长复算，Holm m=6）：

```
ucb ≈ ei  ≫  vp_ei ≈ random
```

| 对比 | 中位差 | 胜/负/平 | n_eff | p_holm |
|---|---:|---|---:|---:|
| `ucb − ei` | +0.0000 | 2/0/8 | 2 | 1.0000（不显著） |
| `ucb − vp_ei` | +0.2075 | 9/0/1 | 9 | **0.0234（显著）** |
| `ucb − random` | +0.2323 | 9/0/1 | 9 | **0.0234（显著）** |
| `vp_ei − random` | +0.0469 | — | 6 | 0.4375（不显著） |

⇒ VP-EI 在在线设定上**与不做主动选择（random）无统计差异**。

## 4. 机制含义（组长裁定 §5.4）

σ 的符号在两种设定下**相反**：

- **池化**设定：候选来自固定池，高 σ = 池里没见过的角落 ⇒ **罚 σ 有用**（JNK3 +0.044）；
- **在线**设定：候选由解码器生成，多样性已由采样提供 ⇒ **鼓励 σ 才对**。
  证据：`ucb`（μ+2σ）≈ `ei`，而 `vp_ei`（罚 σ）落到 random 水平。

**任何在池化设定上调出的 σ 缩放系数，不得直接迁移到在线/生成设定。**

## 5. 复现

```bash
# 原始数据
python -m molbo.wp2.export_records --runs runs_incoming/A/online_ucb_a7 \
  --out deliver/ppo/records_online_ucb

# 或从交付表直接读
python - <<'PY'
import csv, statistics as st
rows = [r for r in csv.DictReader(open("deliver/ppo/records_online_ucb/records.csv", encoding="utf-8"))
        if r["budget"] == "500"]
print("ucb best 均值", st.mean(float(r["best_value"]) for r in rows))
PY
```

## 6. 本席未做的事

- **未出 p 值**：上表的 p 值来自组长侧复算，本席只做描述与配对差核对。
- **未做 β 扫描**：`ucb` 用默认 β=2.0，与 WP2 的「按 calib 选 β」不一致，已报备。
