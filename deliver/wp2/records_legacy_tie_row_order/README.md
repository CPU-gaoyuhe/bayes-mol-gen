# WP2 正式表 · RunRecord 汇总

> 实验 A（席位 4）· 2026-12-05 22:47 导出
> 对应组长答复 §5：「320 个 RunRecord 汇总到 `deliver/wp2/records/` 下提交」

## 1. 这是什么

WP2 正式 10-seed 主表的**全部 320 条** `RunRecord`，已摊平成纯文本。
每组 `(endpoint, seed, strategy, K)` 一条。

| 维度 | 取值 |
|---|---|
| 端点 | `bbb_martins`、`herg` |
| 种子 | **1000–1009**（预注册规定的正式区间） |
| 策略 | `random`、`mu_top`、`ucb`、`calibrated_ucb` |
| K | 10、25、50、100 |
| 合计 | 2 × 10 × 4 × 4 = **320** |

源目录：`runs_online/A_wp2_formal/`（被 `.gitignore` 挡住，故汇总后提交于此）
产出时的 git 提交：`94af8bd`（A3 三分区剔除 + 测试清理）

## 2. 文件

| 文件 | 大小 | 内容 |
|---|---|---|
| `records.jsonl` | 543 KB | 每行一条完整记录（manifest 22 字段 + metrics 24 字段 + `cell` 摊平） |
| `records.csv` | 115 KB | 扁平表，36 列，`pandas.read_csv` 直接读 |
| `checksums.txt` | 160 B | 上述两文件的 sha256 |

## 3. `records.csv` 的列

**键**：`run_id, endpoint, oracle, seed, strategy, k, budget, status`

**选点指标**（`cell` 内）：`hit_rate, n_hits, n_evaluable, precision_at_k, recall_at_k, enrichment_factor, cost_per_hit, zero_hit`

**排序指标**：`aurc, aurc_random, excess_aurc, base_rate, ef_ceiling, n_positives`

**数据口径**：`n_conflict_rows, n_conflict_train, n_conflict_calib, n_conflict_test, beta, alpha, split`

**环境**：`ckpt_sha256, env_id, rdkit, torch, cuda, git_commit, created_at`

## 4. 两个全空的列（**不是缺失，是如实为空**）

### `ckpt_sha256` = 空（320/320）

WP2 **不加载任何预训练编码器**（组长裁定 §4：用真实标签评估）。因此该字段
对 WP2 天然不适用。若配对断言无条件要求它非空，请对 `wp2:*` 命名空间放行，
不要把它当成「未知指纹」处理。

### `created_at` = 空（320/320）

`run_pilot` 当时没有写这个字段，**我不回填** —— 事后补时间戳等于编造。
若需要时间线索，`runs_online/A_wp2_formal/` 下各文件的 mtime 可作为近似
（整批跑于 2026-12-05 20:40–20:44）。

其余 35 列**无空值**。

## 5. 复现

```bash
python -m molbo.wp2.export_records \
  --runs runs_online/A_wp2_formal \
  --out deliver/wp2/records
```

导出后本目录的 `records.jsonl` / `records.csv` 应与 `checksums.txt` 一致。

## 6. 校验

```bash
sha256sum -c checksums.txt   # 或 Windows 下用 certutil
```
