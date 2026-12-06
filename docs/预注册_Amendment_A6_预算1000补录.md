# 预注册 Amendment A6 — B=1000 档补录（描述性扩展）

- **声明时点**：2026-12-06 15:45（+08:00）
- **声明状态**：**已查看主表结果后**追加。这是本 Amendment 与 A1–A5 的根本区别，必须在正文声明。
- **关联文档**：`docs/预注册_Amendment_A3_预算降档.md`（本文件修订其生效范围，不撤销其记录）
- **主表基线**：`deliver/stats/stats_main.{csv,json}`（commit `c5ca47a`，60 格 × Holm m=10）

---

## 1. 变更内容

A3 曾把 `max_budget` 由 1000 降为 500，理由是该时点**未看任何统计结果**、B=1000 单 run 1.5 h 且 5 并发在 20 核上超订（load 74）。现补回 B=1000 档，但**只作为描述性扩展档**：

| 项 | A3 | A6（本文件） |
|---|---|---|
| `max_budget` | 500 | 1000 |
| B=1000 的统计角色 | 不产生 | **不进入任何检验**，仅作趋势曲线展示 |
| 主族检验 | m=10（5 oracle × {100,500}） | **不变** |
| Holm α、`P(Δ>0)`、配对 Wilcoxon、官方 seed | — | **全部不变** |
| B=1000 的正文措辞 | — | 必须写明「在查看主表结果后补录，仅用于趋势展示」 |

## 2. 为什么这仍然是可接受的

1. **不改变任何已报告的推断**：主族（关键预算 100/500）的 60 格、28 个拒绝、Holm 校正、效应量全部不受影响。B=1000 不参与 `holm_family`，也不进入 `stats_main.*`。
2. **方向性风险已提前披露**：主表已显示 BO 增益主要来自 oracle 头部密度（QED 上 random 0.9438 vs ucb 0.9466，+0.0028）。B=1000 大概率呈现「random 追上来、差距收窄」，即**弱化**而非强化结论。补录不是为了救结论。
3. **探索性数据如实标注**：正文与图注均需标明该档为 post-hoc 追加，不与 100/500 的推断混述。若 B=1000 出现与主表相反的方向，照报，不删档、不改主表。

## 3. 数据获取方式：续跑而非全量重跑

已冻结的 200 个 b500 run（`runs/lead_m1_*_b500_s*`，含 27 个由 b1000 前缀派生者，见 commit `534a83e`）保留不动。B=1000 通过**续跑**得到：从该 b500 run 的观测集恢复，继续跑到 1000 步。

- 实现：`molbo/loop.py::run_bo(..., resume_picks=)`；CLI `scripts/run_bo.py --resume-from <b500 run dir>`。
- 硬校验（缺一即 `SystemExit`）：`method/oracle/seed` 匹配、`step` 连续 1..N、`picked_idx` 无重复、`scores[picks] == picked_score`（池漂移检查）、`observed[:n_init] == valid[initial_design(...)]`。
- `method="random"` **禁止续跑**（RNG 状态无法从 metrics 恢复）→ random 臂全量重跑。random 打分是 O(1) 查表，wall ≈ 0.02 s，成本可忽略。

### 3.1 等价性证据（三方逐位比对）

在 `qed` / seed `1001` 上，对 `ei`、`ucb`、`vp_ei` 三个方法各做三方比对：续跑版(B=1000) vs 原全量版(B=1000, A3 之前跑的) vs 已冻结的 b500 前缀。脚本 `scripts/verify_b1000_resume.py`，实测输出：

```
ei       n=True  step=True  idx=True  smiles=True  prefix500=True  best=0.000e+00 score=0.000e+00 best500=0.000e+00 final=0.947853 PASS
ucb      n=True  step=True  idx=True  smiles=True  prefix500=True  best=0.000e+00 score=0.000e+00 best500=0.000e+00 final=0.946734 PASS
vp_ei    n=True  step=True  idx=True  smiles=True  prefix500=True  best=0.000e+00 score=0.000e+00 best500=0.000e+00 final=0.946734 PASS
[head10] 同 seed 各方法初始设计一致 = True  [784, 3809, 9006, 9383, 25395, 30624, 38370, 41005, 42892, 45161]
[verdict] PASS
```

- 1000 行 `step` 序列、`picked_idx`、`picked_smiles` 全等；`best_so_far`、`picked_score` `max_abs_diff = 0.000e+00`。
- 续跑版前 500 步与已冻结的 b500 run 逐位相同 → 续跑复用的是同一份物理数据，没有重算前缀。
- 同 seed 三个方法前 10 步一致 → `initial_design` 只依赖 seed（配对前提）。
- 三个续跑 run 实测 wall ≈ 1143 / 1145 / 1149 s（约 19 min/run，`OMP_NUM_THREADS=4`）。
- 复现：`python scripts/verify_b1000_resume.py --methods ei ucb vp_ei --seed 1001`（验证 run 在 `.agents/resumeck_runs/`，不入 git；跨机复现须先按 §3 续跑生成）。

## 4. 范围与成本

- 剩余待补 173 个单元格：`random` 42 个（全量重跑，秒级）+ GP 方法 131 个（续跑，约 19 min/run）。
- 5 并发 → 131 × 19 / 5 ≈ **8.3 h**（对比全量重跑 173 个 ≈ 2 天）。
- 已存在的 27 个 qed B=1000 全量 run 直接复用，不重跑。

## 5. 正文必须出现的声明

1. 「B=1000 档在查看主表 60 格结果之后补录，仅用于趋势展示，不参与任何假设检验；主族推断（m=10, Holm, 关键预算 100/500）在补录前已冻结。」
2. 「B=1000 的 GP 方法数据由已冻结的 B=500 run 续跑获得，续跑与全量重跑在本配置下逐位等价（`max_abs_diff = 0`，见 `scripts/verify_b1000_resume.py`）。」
3. 「若正文出现『大预算下仍占优』一类断言，其上限为 B=1000，不得外推。」

## 6. 对他人影响

- **A 席（PPO / WP2）**：零影响。不同机器、不同实验族；其预算网格 K∈{10,25,50,100} 与在线 budget 100/500 均不涉及 B=1000。仅需同步 `docs/任务A/` 中引用 A3「max budget 500」的句子为「池化主矩阵 max budget 500；B=1000 为事后描述性扩展」。
- **B 席（BFN / GFlowNet）**：零影响，其缺席已由 Amendment A5 预声明处理。
- **交付期**：12/14 WP2、12/15 结论冻结、12/22 硬截止，均不变。
