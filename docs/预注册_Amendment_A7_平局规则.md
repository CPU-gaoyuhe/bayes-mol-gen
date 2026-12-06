# 预注册 Amendment A7：WP2 平局打破规则

> 声明时点：2026-12-06 21:45（组长 lead）
> 生效范围：`deliver/wp2/records/`（320 条）+ `deliver/wp2/records_caco2/`（160 条）

## 1. 触发事实

`molbo/wp2/run_pilot.py` 调用各选点器时未传 `tie_seed`，
`rank_indices(..., tie_seed=None)` 对同分候选按**数据集原始行号**稳定排序。

`calibrated_ucb` 的输出经 isotonic 校准后高度离散：
bbb_martins test 405 个分子仅 **21 个不同取值**，最大同分块 **92 个分子**。
因此 K=10 时的实际规则是「从 92 个同分分子中永远取表内最前面 10 个」——
数据集行序这一与实验无关的偶然属性成了决策变量。

单 seed 诊断（A 席，同分随机 40 次）：
hit@10 `0.855 ± 0.086`（随机化）vs `0.600`（行序）；AURC `0.1142` vs `0.1320`。
即约一半的观测量级来自平局打破方式。

## 2. 变更内容

所有选点器统一传 `tie_seed=seed`（不只 `calibrated_ucb`）。除此之外**不改**：
模型、特征、β 选择、划分、命中阈值、指标定义、检验方法、检验族全部不变。

## 3. 不变项（明确列举，避免误读）

- 主族仍为 m=10 Holm：2 端点 × 4 个 `excess hit rate@K`（K=10/25/50/100）+ 2 个 AURC，
  比较对象仍为 `calibrated_ucb vs ucb`。
- 配对 Wilcoxon n=10 双侧、`zero_method="wilcox"`、bootstrap 10,000 百分位 95% CI、
  主报量 `P(Δ>0)`（**非后验**）、效应量双报（配对秩二列 + Cliff's δ）。
- 官方 seed 1000–1009；AURC 随机基线 = 1 − 基线阳性率。
- Caco2 阈值 −5.0 / `ge`（A4）；Caco2 只进附表。
- WP2 表与池化主表永不合并、不做跨表比较。

## 4. 事前声明

本裁定作出时，**未查看任何官方 seed 重跑后的数字**；仅见过 A 席单 seed 的 40 次
随机化诊断（用于判断是否需要重跑，而非用于挑选结果）。

预先承诺：

1. 方向不变（重跑后 bbb 仍更差、herg 方向不翻转）这一预期**不具有约束力**——
   若结果与预期相反，照实报告并重写结论段，不得重跑第二次。
2. 显著性可能下降。若某格从拒绝变为不拒绝，正确写法是「更严格口径下该格不显著」，
   不得改回行序版本、不得换指标、不得缩检验族（m=10 冻结）。
3. 若某格因平局随机化出现 10 个 seed 全等而使 Wilcoxon 退化，按 `molbo/stats.py`
   既有约定记 `note`，`p_holm` 记 `NaN`、`p_pos` 标「不可检验」，不补样本。
4. 旧 320 + 160 条记录**保留不删**，标 `superseded: tie_row_order`，
   其数字自此不得在任何表格或正文中引用（包括作为"敏感性分析"——除非明确标注为
   已作废口径的对照）。
5. 12/12 主表与预注册冻结前必须完成重跑；冻结后再改需另起补充实验并标注非预注册。

## 5. 复现

```bash
# 重跑后
/root/envs/molbo-lead/bin/python scripts/stats_wp2.py --check   # 只校验
/root/envs/molbo-lead/bin/python scripts/stats_wp2.py           # 出 deliver/stats/stats_wp2.*
```

输出必须与旧版逐格对照一次，差异清单进 `docs/答复_A_AURC判词更正与平局重跑_v1.md` 的追加节。
