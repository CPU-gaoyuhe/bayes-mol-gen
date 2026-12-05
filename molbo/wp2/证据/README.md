# 证据：E2 侧验收产物

这里放**静态证据文件**，对应三个可复跑的脚本。体积小、可追溯，
与 `runs_online/`（被 `.gitignore` 挡住、走共享盘）分开。

| 文件 | 由谁生成 | 说明 |
|---|---|---|
| `interop_report_E2.json` | `python -m molbo.wp2.verify_interop --pkl-dir oracle --out <此文件>` | 跨机一致性 5/5 的原始报告：每列 `nan_mask_match` / `max_abs_diff` / `n_drift` |
| `WP2_formal_paired_20261205.csv` | `run_seeds` 产出的 `aggregate.csv` 副本 | **逐 seed 配对数据**（endpoint / seed / strategy / K / hit_rate / EF / excess_aurc）。`runs_online/` 不进 git，这是唯一能进库的原始配对表，供组长做 Wilcoxon + Holm |
| `herg_scaffold_E2.tsv` | 本机 RDKit 2023.09.6 重算 | 655 行的 `idx / partition / inchikey / scaffold`，用于与组长 `deliver/splits/herg_rows.tsv` 逐行 diff |

## 复现

```bash
# 1. 跨机一致性（需要 oracle/*.pkl，.gitignore 挡住，走共享盘）
.venv/Scripts/python.exe -m molbo.wp2.verify_interop --pkl-dir oracle

# 2. 划分验收
.venv/Scripts/python.exe -m molbo.wp2.acceptance

# 3. 正式表的描述性配对汇总
.venv/Scripts/python.exe -m molbo.wp2.describe_formal \
  runs_online/A_wp2_formal/aggregate.csv
```

## 一致性判据（组长 `deliver/interop/README.md`）

- **NaN 掩码逐行必须一致**；
- `drd2 / jnk3 / gsk3b`：`max_abs_diff ≤ 1e-9`；
- `qed / logp_sa`：允许 RDKit 版本漂移，报每列 `max_abs_diff` 与漂移行号。

本轮实测：qed `4.995e-13`、logp_sa `4.672e-12`、drd2 `2.778e-13`、
**jnk3 与 gsk3b 为 `0.000e+00`**（逐位相同）。

> 1e-13 量级的差异来自参考 CSV 只存 12 位小数的序列化截断，不是环境差异。
> jnk3/gsk3b 那两列分值本身就是 0.01 的整数倍（100 棵树的 RF），
> 所以 CSV 里看起来只有两位小数是正常的。
