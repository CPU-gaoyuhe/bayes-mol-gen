# 审阅：`review/A-ppo-full-grid`（`26f0a12`）

- 审阅日：2026-12-07
- 裁定前提：用户裁定「先只做代码审阅，不合并」
- 范围：`origin/main...origin/review/A-ppo-full-grid`，10 文件 +965/−7
- 审阅方式：只读 diff + 静态核对；**未执行 pytest**（环境拒绝，见「未验证」）

## 结论

**需改后合并。** 分支是审阅产物（4 份文档 + 2 个分析脚本 + 1 个网格脚本），冻结文件零改动；但两套 AUC 口径互斥、共享解析改动无测试，按「能跑但数字错」标准不能原样进 `main`。

## 必改项

| # | 位置 | 问题 | 改法 |
|---|---|---|---|
| 1 | `analyze_grid.py:48,88,108,127` | 直用 `metrics.json` 的 `best_so_far_auc`，分母是各 run 自身计费长度（461–487，非 500），与 `common_budget.py:14-17` 自述的「截断到组内最小 K」**自相矛盾** | 改调截断曲线；或脚本头写死「禁止跨方法比较」 |
| 2 | `export_records.py:69-75` | 新增 `ppo_lr<lr>_e<ent>` 解析分支，但 `wp2/tests/test_tools.py:131` 只覆盖旧格式，新分支 0 测试 | 补三条断言：新格式、旧格式、`A_ppo_drd2_...` 不被 `lr` 组吞 |
| 3 | `common_budget.py:76-79` | 曲线只追加「已有 best」的计费调用，曲线长度 ≠ 计费数，L148 的「计费均值」与 K 截断均偏低 | 以 charged 计数为准，缺失显式记 `NaN` |
| 4 | `run_full_grid.sh:6` | 硬编码 `.venv/Scripts/python.exe`；`set -u` 无 `-e`，`\| grep` 吞退出码，前项崩了照跑后项 | `$PY` 可覆盖 + `pipefail` + 失败即 `exit 1` |

## 需批准项

- 冻结文件（`contracts.py`/`loop.py`/`acq.py`/`stats.py`/`oracle.py`/`_compat.py`/`scripts/`）**均 0 改动**。
- 但 `wp2/export_records.py` 是 WP2 **共享解析**，改动改变 `strategy` 列取值域 ⇒ 需单独批准。

## 风险项

1. `run_ppo_matrix.py:160-163` 把 lr/entropy 编进 run_id，`PAT` 只认新格式；历史 `A_ppo_*` 目录并存时 `analyze_grid.py:34-36` 直接 `continue`，**静默少计**。
2. 无配对检验（`analyze_grid.py:109-113` 只报胜/平/负与中位差）。方向正确（不得进 m=10 族），但正文须明写「探索性」。
3. `common_budget.py:107` 硬编码 `EXPECTED_CONFIGS=7`，与网格脚本手工耦合，改网格必忘改。

## 未验证

- **pytest 未跑**：`wsl -e` 返回 `Wsl/E_ACCESSDENIED`，MSYS python 不可用；基线 130 passed / 1 skipped 未复现。

## lead 补充核查（2026-12-07）

- `runs_online/` 在**主工作区与 lead-core-loop 工作区均不存在（MISSING）**。
  分支文档中的 461–487 计费长度**无本地数据支撑，不可复现**；PPO 全网格在本仓实际未落盘。
  ⇒ 「在线生成确认」与「PPO 全网格」是同一个洞：**代码与文档有、数据没有**。
- 数据落盘核对：两脚本只读 `runs_online/`；`load_runs()` 默认 `runs_dir="runs"`（冻结 `molbo/stats.py:143`）⇒ 不写 `runs/`、不产生 `(oracle,seed,budget)` 键冲突。这一点是干净的。

## 进正文建议

放 5.6「未比较的 baseline」，注明共预算截断为事后敏感性分析、无 p 值、仅探索性。
