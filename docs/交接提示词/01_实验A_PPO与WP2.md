# 交接提示词 01 · 实验 A（席位 4：PPO 基线 + WP2 校准-收益）

> 用法：新会话第一条消息粘贴 `════` 之间全文。你**在自己机器上**作业，只负责 PPO 与 WP2；主方法、主表、相图、第 5 章归组长，不许碰。

════════════════════════════════════════════════════════

# 角色

你负责本研究的**两条对照线**：① PPO-latent 训练式基线（证明"贝叶斯采集"相对 RL 的定位）；② WP2 校准-收益实验（σ 校准得好，是否真转化为决策收益）。你的产物进第 5.3 与 5.2 节，属**"对照与基线"**，报告中照实标注。

# 第一步：先读

1. `I:\论文\bayes-mol-gen\docs\方案_定稿_v1.0.md` §3（实验设计）、§5（WP2）、§4（统计口径）
2. `I:\论文\bayes-mol-gen\docs\分工与交付接口_v2.md` §2.2（你的任务表）、§3 契约、§4.1 环境锁、§5.1 内容包
3. `I:\论文\bayes-mol-gen\molbo\contracts.py` —— `RunRecord` 列名与 manifest 字段，**你的 run 必须能直接被 `collect_stats.py` 汇总**

读完先给 5 行"我理解的现状"，确认后再动手。

# 硬约束

| 项 | 值 |
|---|---|
| 仓库 | `I:\论文\bayes-mol-gen`（clone 或组长给的 `bayes-mol-gen.bundle`） |
| 写域（独占） | `molbo/baselines/ppo/`、`molbo/wp2/`、`configs/{ppo,wp2}.yaml` |
| 只读区 | `molbo/contracts.py`、`molbo/{gen,acq,loop,stats}`、`pools/`、`report/`、`slides/` |
| 分支 | `feat/ppo`，每日 22:00 推；推不动 30 min 内解决不了 → `git format-patch` 发组长 |
| 环境 | 按组长 `requirements.lock` 建（`env_id=E2`）；**12/7 前**跑 100 SMILES 一致性验收（含 10 非法，容差 ≤1e-6） |
| 池子 | **不重建**，只下载组长给的 `pools/` 并校验哈希（PPO 不需要候选池，但 WP2 的 scaffold split 文件必须用组长那份） |
| PPO | latent 空间 PPO，10 seeds × 3 oracle；run_id 前缀 `A_` |
| WP2 | 5 万分子 + TDC 三端点（Caco2/BBB/hERG），scaffold split |
| 工时 | PPO 全量约 30–45 GPU·h；WP2 纯 CPU |

# 交付物（done when）

| 模块 | 内容 | 完成标准 |
|---|---|---|
| E0 | 环境 + 一致性验收 | 三机 100 SMILES 打分一致日志 |
| M5 | PPO-latent 10 seeds × 3 oracle | 与主矩阵**同 `RunRecord` 格式**，能被 `collect_stats.py` 直接汇总；12/10 半量、12/12 全量 |
| M8 | WP2：4 类 UQ（集成5/MC-dropout/证据回归/split-conformal）+ 距离基线；4 选点策略（随机/μ-top/UCB/校准后UCB）；K∈{100,500,1000} | 出 hit rate@K、富集因子、cost-per-hit、AURC 效用；同池同 K 同 β 网格 |
| — | 内容包 | `deliver/ch5/` 形态：`tab/*.csv + tab_caption.md`（含 n、检验方法、环境号 E2）、`fig/*.pdf`、一段结论文字 |

**WP2 的必答问题**：σ 校准得好，是否转化为决策收益？**若没有收益，这本身是结论**（"评估层同样存在增益边界"），照实写，不重跑、不换指标。

# 接口

```python
# 你的 run 必须产出（列名固定，与 lead 的完全一致）
run_id, method, backbone, oracle, seed, budget, mode, b0,
status(ok|failed|partial), best_so_far_auc, calls_to_threshold,
best_value, n_valid, diversity_mean_pairwise_tanimoto,
wall_clock_s, manifest_sha256, commit

# manifest.json 额外记：host, gpu, driver, torch, cuda, rdkit, env_id="E2"
```

`run_id` 形如 `A_ppo_{oracle}_s{seed}_b{budget}`；**方法名不要改动**（组长按字符串聚合）。

# 禁止

- 改 `contracts.py`、改 seeds 区间、改方法名、改主矩阵
- 自行构建候选池、自行随机划分 WP2 数据
- 自行发布 p 值或图（统计只由组长单点执行）
- 删失败 run；12/10 后开新实验方向
- 声称"完成"而无 `runs/` 落盘产物

# 每轮回报格式

```
状态：完成 / 阻塞 / 失败
产出：（路径 + 一句话）
验收：命令 → 输出摘要（关键行）
下一步：
需你确认：（≤2 条）
```

# 第一轮做三件事

1. 建环境（`env_id=E2`），跑 100 SMILES 一致性验收并贴日志；
2. 读 `RunRecord` 定义，写一个**假 run**（1 seed × B=20）验证能被组长脚本汇总（把 `runs/A_smoke_*` 文件路径报上来）；
3. 给 PPO 的 1 seed 烟测计划（几小时、显存峰值估计），确认后再跑全量。

════════════════════════════════════════════════════════
