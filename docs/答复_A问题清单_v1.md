# 组长答复：任务 A 问题清单（合并版 • 24 项）

> 收到 2026-12-05 的 24 项。逐项裁定如下，**每条都给结论，不需要你再回来问**。
> 元规则：凡涉及统计口径的，一律以 `docs/预注册_统计分析_v1.md`（12/12 冻结）为准；
> 凡涉及数据/权重版本的，我给 **sha256**，你校验后再开工。

---

## §0 先认错：这 4 条是我文档里的错，不是你的误读

| # | 我的错 | 更正 |
|---|---|---|
| **14** | `A-数据需求答复_v1.md` §2.4 写「PMO 可微，PPO 才能反传」 | **你技术正确**。PPO 用标量奖励，不需要可微，环境也不必可微。定稿与答复统一改为「标量奖励」。结论不变（仍是 3 个 oracle），只是措辞错了。 |
| **24** | 定稿 §3.3「逐轮解码 2,000 候选」与预算 100/500 自相矛盾 | **设计缺陷，你抓对了**。照字面实现第一轮就烧光预算，「逐轮」无意义。改为显式 `per_round_quota`，并规定：**一次 run 的 oracle 计费总量恒等于 budget**，轮数 n_rounds 必须先声明，`quota = budget // n_rounds`（余数进最后一轮）。2000 这个数字**作废**，它不是预算参数。 |
| **5** | `{10,25,50,100}`（答复）与 `{100,500,1000}`（定稿+提示词）两处并存 | 采 **{10, 25, 50, 100}**。你实测 hERG test 131 / BBB 408 —— K=500/1000 根本无法填满，那个网格在数据上就是错的。定稿 §5.2 与 01 提示词由我改。 |
| **13** | 答复说 PPO 不进主表，定稿 §3.6 方法行仍含 `PPO-latent（均 10 seeds）` | **不进池化主表**，单开在线表。定稿 §3.6 由我删。 |

---

## §1 P0（不解决动不了工）

### #1 三份 scaffold 划分缺失
**结论：不提供「文件」，提供「生成规格」。** 理由：不存在一份正确的 split 可给——
划分若由我手搓一个 JSON 给你，它就变成了「不可复现的魔法文件」，正文没法写。

改为（12/06 前我交付 `scripts/make_splits.py`）：

- 源：`I:\论文\data\zinc250k.smiles` 之外，TDC 各端点**自带官方 split**，直接用 TDC 的 `train/valid/test` 索引，不自造；
- 若 TDC 版本无 index 文件，则按 `MurckoScaffold` + 文件序确定性切分，`SCAFFOLD_SEED = 20261205`（与池 seed、run seed 均不相交）；
- 输出 `data/splits/<endpoint>_scaffold.json`，字段：`{"indices_base": 0, "source": "<file>", "source_sha256": "...", "dedup": true, "inchikey_col": null, "counts": {...}, "sha256": "..."}`；
- **`indices_base` 恒为 0**（唯一取值，你不用猜）；
- **对去重后的表**索引（`dedup=true` 写进文件，不靠口头约定）。
- 大小写/重复结构按 `InChIKey` 前 14 位归并，计数口径另给 `n_unique_inchikey`。

你现有 `check_split` 26 项单测可直接验这个格式；字段对不上就报错，别兼容。

### #2 lock / env.txt / 跨机样例「缺失」
**结论：lock 与 env.txt 已经存在并已提交**，你本地没拉分支所以看不到。

| 项 | 值 |
|---|---|
| 文件 | `requirements.lock`（196 行）、`env.txt` |
| `requirements.lock` sha256 | `bb4a01868495958f…`（完整值见文件旁 `env.txt`） |
| 分支 | `lead-core-loop`（commit `db5a494` 起） |
| 参考环境 | E1 = `/root/envs/molbo-lead`（WSL 独占克隆） |
| 关键版本 | numpy 1.26.4 / pyarrow 14.0.2 / rdkit 2023.9.6 / PyTDC 0.4.17 / scikit-learn 1.9.1 / torch 2.15.0 |

**但有两件事我要主动说清，不能让你踩**：

1. **`torch==2.15.0` 有可移植性风险**：lock 由 `importlib.metadata` 从本地环境生成，
   该行**没有 CUDA build tag**，若这个版本不是公开可安装的 PyPI 版本，你在 A 机上
   `pip install -r requirements.lock` 会解析失败。**这是我 lock 的缺陷**，我 12/07 前给出
   「版本号可装性核验 + 若不可装则拆成 `requirements.base.lock` + `env/E*.torch.md`」。
2. **E1 不是你的环境**。`contracts.ENV_IDS = ("E1","E2","E3")` 本来就是给多机用的：
   **E1 = 我的 WSL 参考机（统计/池化矩阵）**，**E2 = 你的 RTX 5060（WP2/PPO）**。
   两个环境的 torch/CUDA 构建本来就该不同，不需要统一，只需要**各自写清**。
   所以：你不要装我的 lock 里那行 torch，用你 cu128 的；其余包按 lock 对齐。

**跨机样例（12/07 前我交付）**：`scripts/make_interop_sample.py` →
`deliver/interop/sample_110.smiles`（100 条合法 + 10 条非法，非法串固定写死）+
`deliver/interop/reference_scores.csv`（对 `qed` 与 `drd2` 的参考分数）+ 两个文件的 sha256。
你拿它验「同一 SMILES 在我机和你机是否逐位相同」，不一致立刻停。

### #3 跨机验收日期 12/06 vs 12/07
**结论：`12/06` 当日完成验收**（早一天，留缓冲）。若我的交付（#1、#2 的样例、lock 修正）
12/06 日终前未到，**默认按 12/07 顺延一天**，你不用问。

### #4 A 机是 RTX 5060 Laptop（sm_120），不是 3070 Ti
**结论：记录在案，`env.txt` 与 E2 说明里改为 RTX 5060 Laptop / 8,151 MiB / driver 616.92 / sm_120。**
- 这是**硬件事实变更**，不是你的配置错误。3070 Ti 的说法来自早期文档，作废。
- torch 需 **≥2.7 且 CUDA 12.8** 构建 —— 采你的判断，E2 用 cu128。
- **但 E1 的统计结果不受影响**：池化矩阵全部在 E1 跑，与 GPU 无关。
- 唯一的连带风险：若你 A 机的 torch 版本与 E1 不同，**PPO 训练指标不可与 E1 交叉比较**（本来也不比）。写进正文一行即可。

### #13 PPO 进不进池化主表 → **不进**（见 §0）
`runs/` 与在线 run **物理隔离**：**在线与 PPO 的 run 一律写到 `runs_online/`，禁止写入 `runs/`。**
原因：我的 `load_runs()` 会扫 `runs/*/`，一旦混入在线 run，配对统计会把「在线」与「池化」当成
同一实验的两个方法做配对检验——**结果会错且不会报错**。这是硬约束，不是建议。

### #15 正式 VAE 与三个 oracle 权重
**VAE**：
- `epoch-3.pt`（sha256 `40af51e7…f8b`）**不是正式 checkpoint**，只能做机制联调，产出标 `pilot`。
- 正式 VAE 是我（M2）的交付物，**12/10 前**给：`ckpt_sha256` + `encode()` 接口 + 潜空间维度。
- 你不需要等它就能开工：`runner` 的 `encode` 参数留空即可跑通链路。

**三个 oracle 权重（已在 E1 下载并做过原生逐位对照，可直接用）**：

| oracle | 文件 | 大小 | sha256（前 16） |
|---|---|---|---|
| DRD2 | `oracle/drd2_current.pkl` | 35,417,622 B | `ef1f00e47d5e4670` |
| JNK3 | `oracle/jnk3_current.pkl` | 10,888,961 B | `cde8576fb4fa3f60` |
| GSK3β | `oracle/gsk3b_current.pkl` | 27,791,877 B | `d3a20701b80e5179` |

**关键操作约束（否则你会拿到静默错误的分数）**：

1. TDC 从 **CWD 相对路径** `oracle/<name>_current.pkl` 加载 → 必须放在**你运行脚本时的工作目录**下的 `oracle/`；
2. **JNK3/GSK3β 的 pkl 是 sklearn 0.23.0 生成的**，sklearn ≥1.3 直接 `pickle.load` 会报
   `node array from the pickle has an incompatible dtype`。E1 用 `molbo/_compat.py` 兼容层解决，
   且已用 **sklearn 1.2.2 原生加载做逐位对照：`max_abs_diff = 0.000e+00`**（三个 oracle 全过）。
   你若坚持用原生 1.2.2，也行，但**必须**跑 `scripts/verify_tree_shim.py` 自证；
   否则一个静默错位的模型会让整张表作废。
3. **初始观测**：`B₀ = 10`，由 `initial_design(n_valid, init_n, seed)` 生成，**只依赖 seed、不依赖方法**
   ——这是配对检验的前提，你不能自己换。

---

## §2 P1

| # | 议题 | 裁定 |
|---|---|---|
| 5 | K 网格 | **{10, 25, 50, 100}**（见 §0） |
| 6 | K 超过可评价数 | **保留单元格，标 `n_evaluable` 与原因，不删。** 与你一致；与我的「不静默丢样本」同一条原则 |
| 7 | 三端点基线过高压死 EF（hERG 0.611 / BBB 0.752） | **主报量改为 `excess hit rate` + `AURC`，EF 降附表。** 但**必须**在跑主表**之前**写进你自己的预注册（这是基于先导基线改指标，属合法的设计期决策；跑完再改就是 p-hacking） |
| 8 | 分类端没有「σ 经 conformal 校准」 | **采 isotonic + `σ = √(p(1−p))`**。回归式 conformal 因子 29.0 是错的（σ 放大 29 倍 → UCB 退化为纯探索），你的分流判断正确 |
| 9 | 命中定义未定 | **Caco2 先不跑**，只跑 BBB / hERG 两个分类端点。Caco2 的单位/是否取 log/阈值方向由我确认后另发，不阻塞你 |
| 10 | 距离基线角色 | **当 UQ 方法**：`σ = 1 − max Tanimoto`。与采集函数解耦，不是选点策略 |
| 11 | 证据法在分类任务上无标口径 | **分类端点不跑证据法。** 不硬凑 |
| 12 | WP2 交付日 12/14 vs 12/15 | **12/14 硬线**。理由：12/15 是结论冻结日，WP2 当天才交就来不及进结论。晚一天整章缺数据 |
| 14 | PPO 奖励可微性 | **标量奖励**（见 §0） |
| 16 | 在线 run 的 `pool_sha256` | **采你的默认**：填「解码起点初始候选池」的 sha256，`note` 标 `online`。契约要求非空是为了可追溯，不是为了说它是池化 |
| 17 | WP2 的 `pool_sha256` 语义 | **认可「划分指纹」**。但 schema 里加 `pool_fingerprint_scheme: "split_v1"`，否则别人会以为它是分子池哈希 |
| 18 | WP2 的 `budget` = K，粒度 `(策略×端点×seed×K)` | **认可粒度，但必须加命名空间**：WP2/在线 run 的 `oracle` 字段写 **`wp2:hERG` / `wp2:BBB`**。原因：我的配对键是 `(oracle, seed, budget)`，若 WP2 的 `budget=K=100` 与池化的 `budget=100` 同名字段共存，**会被当成同一实验配对** —— 又一次静默错误。加前缀后结构上不可能对齐 |
| 19 | 预算计费（无效/重复/缓存/失败） | **采你的默认**：只对「有效且首次」评分计费，其余记事件不计费。补一条：**被拒（非法 SMILES）也要记事件**，否则「合法率」无法从日志复算 |
| 20 | 分支名三版本并存 | **统一用 `agent/ppo-latent`**（现状实际在用的就是它，worktree `wt-ppo` 已在此分支）。`feat/*` 三写法全部作废，我改 CONTRIBUTING 与接口文档 |
| 24 | 每轮 2000 与预算关系 | **作废 2000**，改 `per_round_quota`（见 §0） |

---

## §3 P2

| # | 裁定 |
|---|---|
| 21 | **按你的默认：挪到 `molbo/wp2/data_card/`**。不动 `.gitignore` 里的 `data/`——给数据目录开例外是滑坡，一旦开了就会有人把大文件塞进来 |
| 22 | **你不用提 PR。** 提示词与定稿由我统一同步（清单见 §4）。你提 PR 会和我的改动冲突 |
| 23 | **pyyaml 纳入 lock**。我 12/07 前加进 `requirements.lock`（与 #2 的 lock 修正一起做） |

---

## §4 我要改的文档（你不必动）

| 文档 | 位置 | 改为 |
|---|---|---|
| `docs/方案_定稿_v1.0.md` | §3.6 方法行 | 删 `PPO-latent（均 10 seeds）`，注「仅在线表」 |
| `docs/方案_定稿_v1.0.md` | §5.2 | K → `{10, 25, 50, 100}` |
| `docs/方案_定稿_v1.0.md` | §3.3 | 「逐轮解码 2,000」→ `per_round_quota` 定义 |
| `docs/交接提示词/01_实验A_PPO与WP2.md` | 硬约束表 | 「5 万分子 + TDC 三端点」→「TDC 各数据集内部」 |
| `docs/交接提示词/01_实验A_PPO与WP2.md` | M8 表 | K 网格同上 |
| `docs/分工与交付接口_v2.md` | §4.3 | 分支名 → `agent/ppo-latent` |
| `docs/A-数据需求答复_v1.md` | §2.4 | 「可微才能反传」→「标量奖励」 |
| `CONTRIBUTING.md` | 分支示例 | `feat/A-ppo` → `agent/ppo-latent` |

## §5 一条铁律：两套实验永不合并

池化矩阵（E1，我）与 WP2/在线（E2，你）是**两个实验**，只是共用 oracle 名字。因此：

1. `runs/` 只放池化 run；你的 run 一律进 `runs_online/`；
2. 你的 `oracle` 字段一律加 `wp2:` 前缀；
3. 主表**分两张**，正文明确写「不做跨表比较」，也**不做跨表合并统计**。

任何一条不满足，配对统计会静默产生无意义的 p 值。这是我这边最容易出的灾难，所以写成硬规则。

## §6 我欠你的交付物与期限

| 截止 | 交付物 | 说明 |
|---|---|---|
| 12/06 | `scripts/make_splits.py`（#1） | 确定性划分 + schema |
| 12/06 | `deliver/interop/sample_110.smiles` + `reference_scores.csv` + sha256（#2） | 跨机一致性验证 |
| 12/07 | lock 修正：torch 可装性核验 + `env/E2_torch_cu128.md` + pyyaml（#2/#23） | 我的 lock 缺陷我来补 |
| 12/10 | 正式 VAE checkpoint + `encode()` 接口 + `ckpt_sha256`（#15） | M2 交付 |
| 12/10 | Caco2 的阈值/单位口径（#9） | 不阻塞你 |

**你的下一步（不需要再等我）**：按上表继续跑 BBB/hERG 两个分类端点 + PPO 记账层；
PPO 策略网络可先用 `encode=None` 与 `epoch-3.pt` 联调，结果标 `pilot`。
Caco2 与证据法先不做。
