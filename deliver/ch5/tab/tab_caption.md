## 表注骨架（Word 席按此补 表号；数字以 tab/*.csv 为准）

每张表的表注必须含：**n（配对数）/ 检验方法 / 多重比较校正 / 效应量 / 环境号**。
环境号 = 该批 run 的 manifest id（待补，见 MISSING.md）。

| 表文件 | 内容 | n | 检验方法 | 校正 | 备注 |
|---|---|---|---|---|---|
| tab_主矩阵60格.csv | 4 方法 × 5 oracle × 2 预算 = 60 格，`vp_ei/ei/ucb/random` 两两对比 | 10（每 oracle 10 seed） | 双侧 Wilcoxon 符号秩，`zero_method="wilcox"`，精确检验 | Holm–Bonferroni，族 m=10；**本文自加，非课程要求** | 28 拒绝 / 29 不拒绝 / 3 不可检验（`jnk3` B=500 `all_zero`，差值恒零，标"不可检验"，不得写"无显著差异"） |
| tab_WP2主族10格.csv | `calibrated_ucb` vs `ucb`，2 端点 × 4 K + 2 AURC | 10 | 同上 | Holm，族 m=10 | 4 格拒绝，方向全为"校准更差"；AURC 列 Δ>0 表示更差 |
| tab_趋势B500.csv | 正式预算 best-so-far 末值汇总 | 10 | 描述性，**无检验** | — | 与主矩阵同源 |
| tab_趋势B1000_A6.csv | B=1000（A6 事后描述性） | 10 | **不得配 p 值** | — | `family="descriptive_a6"`，不进 m=10 族 |
| tab_Caco2四策略.csv | Caco2 回归端点，4 策略 × 4 K + AURC | 10 | 同上 | 附录 A4 口径 | 阈值 −5.0、`hit_direction=ge`；BO 在该端点**不优于随机**，正文按边界写 |

单位：`hit@K` 是命中率（0–1）；AURC 越小越好，`excess AURC` 负值优于随机；`best_value` 为 oracle 原始尺度（QED 0–1、logP-SA 无界）。
