# 协作规范（组内 5 人）

> 目标：三台异构机器上产出的结果**可比、可汇总、可复现**，且任何人不阻塞任何人。

## 1. 分支

| 分支 | 谁写 | 说明 |
|---|---|---|
| `main` | 组长合并 | 只接受 PR，不直接 push |
| `feat/<席位>-<主题>` | A / B | 例：`feat/A-ppo`、`feat/B-bfn-gflownet` |
| `docs/<席位>-<主题>` | Word / PPT 席 | 例：`docs/word-chapter4`、`docs/ppt-deck` |
| `lead/*` | 组长 | 核心链路、统计、图表 |

小改动（typo、注释）直接推 `main` 也不算违纪，但**不许**改别人的目录。

## 2. 谁写哪里（写域隔离）

- `molbo/contracts.py`：**组长独占，只读件**。任何人不得修改；需要加字段 → 提 issue → 组长签字后当天同步全员。
- `molbo/baselines/`、`molbo/wp2/`：实验 A。
- `molbo/gen/bfn/`、`molbo/gen/gflownet/`：实验 B。
- `molbo/gen/vae/`、`molbo/acq/`、`molbo/loop/`、`molbo/stats/`、`molbo/plot/`：组长。
- `report/`：Word 席；`slides/`：PPT 席。
- `configs/` 每人只管自己的文件，命名带席位前缀。

## 3. 每日节奏

- **22:00 前**：推代码到远端，并把当日 `runs_A_YYYYMMDD.tar.zst` / `runs_B_YYYYMMDD.tar.zst` 传到共享网盘。
- 缺一天 → 视为进度报警，当天补。
- **统计只由组长执行**（`scripts/collect_stats.py`）。A/B **不许**自行发布 p 值、图或结论，避免三个版本的结论互相打脸。

## 4. 提交信息

```
<类型>(<范围>): <一句话>

例：
feat(acq): 加 VP-EI 采集函数（λ 可配）
fix(loop): 修正候选池采样后未去重导致的重复打分
docs(word): 第 4 章表格改三线表
chore(env): 更新 requirements.lock 到 rdkit 2024.09
```

类型：`feat` / `fix` / `docs` / `chore` / `exp`（实验记录）。`exp` 类型必须在正文写 run_id。

## 5. run 与 manifest

- `run_id` 必须带席位前缀：`lead_*` / `A_*` / `B_*`。
- 每份 `manifest.json` 必须由 `RunRecord` 落盘（见 `molbo/contracts.py`），`env_id` 填 E1（组长机）/ E2（A）/ E3（B）。
- 结果以落盘文件为准：**聊天里的数字、截图、口头结论一律不进主表。**

## 6. 绝不做

1. 把 `pools/`、`runs/`、`ckpt/` 提交进 git（`.gitignore` 已挡，但别强推）。
2. 重建候选池（会改变 `pool_sha256` → 配对实验失效）。
3. 改主方法、碰 headline 图（那是组长与第 5 章的事）。
4. 12/10 范围冻结后加新方法/新 oracle/新骨干。
5. 在 git 里存 token、密钥、数据集原始文件。
