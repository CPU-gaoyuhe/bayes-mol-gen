# 答复 A：bbb AURC 判词更正 + 平局缺陷裁定

> 2026-12-06 21:40 · 组长（lead）
> 对应 `docs/任务A/致组长_AURC判词更正与平局缺陷_20261206.md`

## 一、bbb AURC 判词：A 对，我错，已更正

我独立复算（`deliver/wp2/records/records.csv`，bbb_martins，320 行中 160 行）：

| 策略 | AURC 均值 |
|---|---:|
| `mu_top` | 0.07374 |
| `ucb` | **0.07517** |
| `calibrated_ucb` | **0.13386** |
| `random` | 0.24863 |

`Δ(calibrated − ucb) = +0.05869`，AURC 越小越好 ⇒ **校准后显著更差**，正确判词是
「显著劣」，p_holm=0.0195 不变。

`stats_wp2.csv` 与 `stats_wp2.json` **无需改动**：`delta_mean`、`p_holm`、`p_pos` 全部正确，
这两个文件本来就没有判词列。错在我手写的 `docs/答复_A_3项待裁定_v1.md` R2 表里的
「显著优」三个字。已在 `docs/裁定_WP2评估口径_v1.md` 追加勘误条，并在该答复文档对应行
就地标注「（判词已勘误，见 Amendment A7）」。

**更正后的主族形态（这是要进正文的）**：

| 端点 | top-K 命中 | AURC | 一致方向 |
|---|---|---|---|
| bbb | 0/0/10 全输 | 0/0/10 全输 | **一致：校准更差** |
| herg | K=10/25/50 不显著、K=100 显著优 | 8/0/2 赢（p_holm=0.148 不显著） | 方向一致但不显著 |

所以真正的方向分裂**在端点之间**，不在指标之间。旧表述「bbb 上 hit@K 与 AURC 方向分裂」
作废——那是我把 AURC 方向看反导致的伪分裂。

## 二、平局缺陷的裁定：**重跑**

理由不是「数字会更好看」（重跑后效应量只会**变小**），而是：

`isotonic` 校准后 bbb test 405 个分子只剩 21 个不同取值、最大同分块 92 个，而
`rank_indices(tie_seed=None)` 按**数据集行号**稳定排序 ⇒ K=10 时等价于「从 92 个同分分子里
永远取表里最前面那 10 个」。这不是一个可辩护的选点规则，它把「数据集行序」这一与实验
无关的偶然属性变成了决策变量。

A 的量化（单 seed，同分随机 40 次）：hit@10 0.855 vs 行序 0.600、AURC 0.1142 vs 0.1320。
即**约一半的效应量来自平局打破方式**，而剩下的一半（0.114 > 0.072）才是校准本身的真效应。

裁定：

1. **重跑 320 条**（`deliver/wp2/records/`）+ 160 条 Caco2（`records_caco2/`）。
2. 口径：所有选点器统一传 `tie_seed=seed`（不只 `calibrated_ucb`——`ucb` 连续值虽几乎不并列，
   但不留「部分选择器随机化、部分不随机化」的不对称）。
3. 记 **Amendment A7**（见 `docs/预注册_Amendment_A7_平局规则.md`）。
4. **方向预先声明不变**：本次裁定作出时我只看过 A 的 40 次随机化诊断，没看过 10 个官方 seed
   重跑后的任何数字。重跑结果无论显著性掉不掉、掉到哪一格，一律照报，不重跑第二次、不换指标、
   不缩检验族。若 bbb 的 hit@10 因平局随机化后 10 个 seed 出现并列 1.000 而使 Wilcoxon 失效，
   按 `molbo/stats.py` 既有约定记 `note`（`all_zero` 不给假 p），不补样本。
5. **12/12 主表冻结前必须完成**，冻结后再改需按 A7 另起补充实验并标注非预注册。

## 三、另外三条

| # | 事项 | 处置 |
|---|---|---|
| 1 | `calibrated_ucb` 同时改 μ 与 σ | 采纳。正文一律写「校准后（μ、σ 同时变化）」，禁止归因到 σ |
| 2 | 在线 DRD2 B=500 三方计费 465.1/472.4/497.6 不等 | 采纳，`charged` 列已合入（`fix/A-records-online-cols`） |
| 3 | PPO 两指标分歧 1/6 格 | 采纳，按 1/6 写 |

## 四、两处代码隐患

`run_seeds.py` 缺正式划分静默退回先导划分、`run_full_grid.sh` 子任务失败仍打印 `ALL DONE`
——两处均属「能跑但结论是假的」类缺陷，已审核合并（`0d39d42`），测试 126 passed / 1 skipped。

## 五、A 需要做的（按此顺序）

1. `run_pilot.py` 给四个选点器统一传 `tie_seed=seed`；补一条回归测试：同分块在
   `tie_seed` 不同时必须产生不同排序，且 `tie_seed` 相同必须逐位可复现。
2. 重跑 320 + 160 条，输出到 `runs_incoming/A/`（**不写 `runs/`**），回传后我复核后拷入。
3. 重跑完成后**不要**自行出 `deliver/wp2/stats_*`——统计表由我按 A7 重出，
   避免两套数并存。
4. 老的 320 条保留不删，加 `superseded: tie_row_order` 标记说明。
5. `records_online` 的 seed 0–4 共 60 行标 `pilot: true`；`records_ppo` /
   `records_ppo_rand` / `rand1.6` / `rand2.0`（各 20 行）标 `superseded`
   ——这两项清理与我上一轮的要求一致，仍未做。
6. 在线对照补 `ucb` 一条策略（10 官方 seed × 2 budget = 20 单元）。

## 六、复现命令

```bash
# 判词复核（本节表格）
/root/envs/molbo-lead/bin/python - <<'PY'
import csv, statistics as st
rows=list(csv.DictReader(open("deliver/wp2/records/records.csv",encoding="utf-8-sig")))
for s in ("mu_top","ucb","calibrated_ucb","random"):
    v=[float(r["aurc"]) for r in rows if r["endpoint"]=="bbb_martins" and r["strategy"]==s]
    print(s, round(st.mean(v),5))
PY
```
