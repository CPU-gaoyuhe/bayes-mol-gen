# 给实验 A 的数据需求答复（v1，2026-12-05）

> 对应你提的 4 个「现在」问题 + 那张「已有/缺什么」表。**结论在前**：2 项已定可直接开工；2 项给了默认口径，按此执行不必等我；另有一处定稿方案的表述必须修正（§2.2），否则你会拿到做不到的任务。
> 权限口径：`pools/`、`data/splits/` 只有组长生成，你只做 `sha256sum -c` 校验；其余数据你自己下载、自己登记哈希。

## 1. 四问速答

| # | 你的问题 | 答复 |
|---|---|---|
| 1 | WP2 用哪三份标签 | **Caco2_Wang、BBB_Martins、hERG（Karim 2015 版，TDC 里的 `hERG`）**；不用 `hERG_Karim` |
| 2 | 收益在哪些分子上算 | **改成在 TDC 各端点数据集内部算**，不与 5 万池取交集；5 万池只服务 BO |
| 3 | PPO 进哪张表、和谁比 | **不进池化 BO 主表**；单开「在线生成」表，与 LSBO-EI-online / VP-EI-online / Random-online 比 |
| 4 | PPO 跑哪些任务 | **DRD2 / JNK3 / GSK3β 三个 oracle × 10 seeds × B∈{100,500}**；QED 与 logP-SA 不跑 PPO |

## 2. 逐条说明

### 2.1 标签（问 1）

- 三份都用 TDC 标准集：`Caco2_Wang`、`BBB_Martins`、`hERG`。TDC 里 `hERG_Karim` 是另一份（规模大、来源与切分口径不同），**混用会让 ECE/NLL 无法与文献对比**，答辩时会被问为什么换。
- 下载后登记进 `data/tdc/MANIFEST.sha256`，字段：`tdc.__version__`、文件名、sha256、行数、标签列名、标签含义（BBB/hERG 是 0/1 分类；Caco2 是回归，注意单位与是否取 log）。
- 数据本体不进 git（`.gitignore` 已挡 `*.parquet`），只提交哈希与 `data/tdc/README.md` 里的字段说明。
- 需要原始表的**行号 ↔ SMILES ↔ 标签**三列对齐，后面 scaffold split 与配对都靠行号。

### 2.2 scaffold 与「收益算在哪」（问 2）——这里定稿方案要改一句

定稿 §5 写的是「5 万分子（ZINC/ChEMBL）+ TDC 三端点真实标签」。**这句做不到**：Caco2/BBB/hERG 的真值只覆盖 TDC 各自的数据集（千级），ZINC/ChEMBL 的 5 万分子没有这些端点的实验真值。硬要做只能填预测值，那就不是「真值收益」，论证会崩。

改为：

- **5 万池**：只作 BO 的候选空间（`pools/{oracle}/seed{id}.parquet`，10 seeds × 5 oracle），由组长单点生成 + `MANIFEST.sha256`。
- **WP2**：在 TDC 三个数据集内部做。scaffold split → train / calib / test；UQ 在 test 上评估（ECE、NLL、OOD AUROC、AURC）。
- **收益**：在 test 上按 UQ 排序取 top-K（K 取 {10, 25, 50, 100}），报命中率、富集因子、成本，对照 Random 与距离基线。**证据链是「同一批 test 分子，选点策略不同 → 命中率不同」**，不需要 5 万池。
- scaffold 文件由组长给：`data/splits/{caco2,bbb,herg}_scaffold.json`，格式 `{"train":[idx...],"calib":[idx...],"test":[idx...]}`，行号 + InChIKey 双保险，**12/06 前交付**，不许自己随机划。

### 2.3 PPO 的归属（问 3）

池化 BO 的配对强度来自「同一候选池、同一初始标签」。PPO 自由解码新分子、候选空间随时间变化，**与池化矩阵不可配对**，硬塞进主表会让整列失去可比性（Holm 校正族也会被污染）。

所以：

- 主表（方法 × oracle(5) × 预算(6) × seed(10)）只有 4 个池化方法：Random / LSBO-EI / LSBO-UCB / VP-EI。
- PPO 单开「在线生成」表：DRD2、B∈{100,500}、10 seeds、每轮解码 2000 候选；对照 LSBO-EI-online / VP-EI-online / Random-online（同样在线解码，不查表）。
- 论文里表述为「池化筛选 vs 在线生成」两个 regime 的对齐实验，这本身就是讨论章的一节（回应「池化把生成偷换成筛选」的质疑）。

### 2.4 PPO 跑哪些任务（问 4）

- oracle：**DRD2、JNK3、GSK3β**（PMO 可微，PPO 才能反传）；QED、logP-SA 不跑（QED 直接解析式最优，PPO 无信息量）。
- 预算：B∈{100, 500} 两档，与在线表一致；不跑 1000（在线解码 1000 轮成本高、收益饱和，附录给收敛曲线即可）。
- seeds：10；训练超参按定稿 §3.5 的预注册（λ × β × batch 网格在 JNK3 5 个预跑 seed 上选，结果只进附录 A）。
- 算力口径：定稿 T1 表给 PPO-latent「10 seeds × 3 oracle」= 30–45 GPU·h，这就是上限；超了先降 seeds 到 5 并标 `reduced`，不许静默缩。

## 3. 你手上的「旧资产」我在共享目录里没找到

你截图里列的可复用资产——600 个 DRD2 离线标签、`epoch-3.pt`、2,600 个唯一分子、DRD2 四种策略 × 20 条轨迹（80 条）、600 快照——在 `bayes-mol-gen/`（`data/`、`pools/`、`runs/`、`ckpt/` 全空）和 `redbutton-a/runs/` 里**都没有**；我只能看到 stub 运行（`a_budget/`、`a_smoke/`、`wp2_smoke/`）。

**请把这些文件放到 `runs_incoming/A/` 或给我确切路径**，我需要它们来做：

- 12/09 闸门的基线对照（旧 DRD2 轨迹可当 pilot，写进附录）；
- VAE `epoch-3.pt` 的 SHA-256 入 manifest（配对五要素之一）；
- 旧 WP2 快照（覆盖率/选点回放）作为校准章的 pilot 图。

没有这些，正式实验只能从零训 VAE，12/12 主表冻结会紧。

## 4. 什么时候交什么

| 日期 | 你交 | 备注 |
|---|---|---|
| 12/06 | `data/tdc/` 三份数据 + MANIFEST；环境锁 `requirements.lock`；跨机一致性 100 SMILES 打分结果 | 容差 1e-6，非法项 nan 位置一致 |
| 12/08 | WP2 UQ 四类 + 距离基线的校准表（pilot，1 seed） | 先出 ECE/NLL 趋势，不追求最终数字 |
| 12/09 | 闸门：PPO-latent 单 seed 端到端跑通 + 在线表 pilot | 跑不通则 PPO 降为附录 |
| 12/12 | 主表冻结：在线表 10 seeds × 2 预算 × 3 oracle | 池化主表由组长汇总 |
| 12/15 | WP2 最终表 + 图（AURC、命中率-成本曲线） | 与 Word 席对接 |

## 5. 我这边的待办（你不用等，但会影响你）

- `pools/` 10 seeds × 5 oracle × 5 万生成 + 预打分（1.5–3 GPU·h）→ 12/06 前出 `MANIFEST.sha256`；
- `data/splits/*_scaffold.json`（scaffold split）→ 12/06 前；
- 定稿方案 §5 的「5 万 + 真值」表述按 §2.2 修正，会同步进 `docs/方案_定稿_v1.0.md` 的 v1.1。
