# 差异清单：`agent/bo-core` vs `main`

- 出具人：lead
- 日期：2026-12-05 20:15
- 分叉点：`9ab52d4`（"docs: 答复实验A数据需求…"）
- 对比命令：`git diff --stat $(git merge-base origin/main agent/bo-core)..agent/bo-core`
- 规模：**40 文件 / +7746 / −3**。其中 34 个是 main 上完全不存在的文件，6 个两边都有内容不同。
- 关系：`agent/bo-core` 领先分叉点 14 个提交、落后 main 33 个提交。**两条线互不知情，各写了一套。**

---

## 0. 一句话结论

`agent/bo-core` 不是零散实验，而是一套**完整可运行、覆盖 s 更宽**的实现（三模式 pooled/online/free、含 GFlowNet 与 PPO、含 VAE 训练、含 6 个 pytest 文件、含离线包与远程窗口规划）。它在**设计完整性**上强于我这条线；我这条线在**统计推断的严格性、算力优化、以及已落地的实验资产**上强于它。

**但存在一个必须先解决的程序问题：两份预注册并存，且都声称已冻结。**（详见 §4）

---

## 1. 六个重叠文件：冲突性质与建议

| 文件 | 它的版本 | 我的版本 | 冲突性质 | 建议 |
|---|---|---|---|---|
| `molbo/contracts.py` | +12/−3：加 `MODES=("pooled","online","free")`、`ENV_IDS` 加 `E4`、`RunRecord` 加 `mode`/`b0` 字段，`pool_sha256` 改为仅 `pooled` 模式必需 | 自 `9ab52d4` **零改动**（冻结件） | **设计冲突，不是文本冲突**。它的方案从根上区分三模式；我的方案是"在线 run 填起点池哈希 + `note=online`"的补丁 | **它的更好，建议采纳**。但要同步改我的 `molbo/stats.py` 配对断言（现在无条件要求 `pool_sha256`） |
| `molbo/stats.py` | +421/−348，**两套几乎无共同代码** | 见右 | 功能互补，不是重复：它的核心是**描述性汇总**（`mean/median/q25/q75/IQR` + `_bootstrap_ci(n_boot=2000)`，`GROUP_KEYS=("method","oracle","budget")`）；我的核心是**推断性检验**（配对 Wilcoxon、bootstrap 10k、Holm–Bonferroni、Cliff's δ、`P(Δ>0)`、`Δ/σ_ref` 与可辨识性标注） | **保留我的为唯一推断层**，从它的版本吸收 `METHOD_ALIASES` 与 `resolve_metric` 这类工具函数。注意：它**没有** wilcoxon/holm/cliff 任何一个（grep 确认），不能用作主表 |
| `env.txt` | +247/−30 | 196 行，`label=lead-dedicated-wsl` | 环境快照，必然不同（它是主 checkout 的环境） | 各自保留。**只有一份能作为正式 lock**，我这份已按 E1 独占 venv 冻结并写入 `requirements_lock_sha256` |
| `requirements.lock` | +229/−196 | 同上 | 同上。推测它的 lock 含 `pyyaml`（对应 A 的 #23）与我这边没有的依赖 | 合并时取**并集**再重冻，由我执行 |
| `scripts/run_all.sh` | +107/−42 | 我的 `run_pipeline.sh` 是主驱动 | 两套驱动脚本，都会写 `runs/` | **只能留一套**。建议保留我的 `run_pipeline.sh`（已含四阶段、嵌套截断、λ 选择），把它的停点恢复逻辑吸收进来 |
| `docs/单人作战_远程算力窗口执行规划_v1.0.md` | +101/−0（纯追加） | 同名文件在 main 上已有 | 它追加了 101 行 | 大概率是纯增量，可直接合 |

---

## 2. 仅该线存在的 34 个文件：按移植价值分级

### 2.1 建议移植（真资产，main 上没有等价物）

| 文件 | 行数量级 | 为什么值得要 |
|---|---|---|
| `molbo/gen/vae.py` | 215 | `VAEConfig` + `SmilesVAE`（Embedding→GRU enc→`fc_mu`/`fc_logvar`→GRU dec→`fc_out`，`cfg.latent` 可配 56/128）。**但缺 A 固化的全部 5 条推理契约**（`load_vae`/`encode(smiles)`/`decode(z)->list[str]`/`latent_dim`/`ckpt_sha256`），需我补一层 |
| `scripts/train_vae.py` | 201 | 训练脚本，`sha256_of(path)` 已在里面。M2 交付物 |
| `molbo/miniparquet.py` | ~200+ | **手写 parquet 编解码**（Thrift + PLAIN/RLE，纯 Python）。这是给"装不上 pyarrow 的环境"兜底的——A 的 E2 正是这种环境。我整条链路硬依赖 `pyarrow==14.0.2`，这是个单点风险 |
| `tests/`（`conftest.py` + 6 个 `test_*.py` + `fixtures/oracle_ref.json`） | ~700 | 我这边零 pytest，全靠 `--self-test` 内建断言。`test_stats.py` 143 行、`test_bo.py` 尤其有价值 |

### 2.2 有参考价值，建议摘取片段而非整文件

| 文件 | 值得摘的东西 |
|---|---|
| `molbo/oracles.py` | `ORACLE_NAMES=("qed","sa","logp","drd2","jnk3","gsk3b","logpsa")` 把 **SA 与 logP 分开**再加 `logpsa` 复合，比我的 5 个单名更细；`ZINC_REFERENCE` 常量与我的 `configs/oracle_refstats.json` 是同一思路的两种实现 |
| `molbo/pool.py` | `SCHEMA=("smiles","score","ok","src")` **与我的完全一致**（巧合，说明字段选对了）；`_sample_zinc(seed,n)`、`load_vae(ckpt_path,device)` 支持 VAE 解码建池 |
| `scripts/probe_diversity.py` | 池多样性探针，我没有 |
| `scripts/merge_pool_summary.py` | 合并池汇总 |
| `scripts/check_pairing.py` | **配对性检查**——我只有 `molbo/stats.py` 里的断言，没有独立检查器 |
| `docs/事故_池假绿_2026-12-05.md` | "池假绿"事故复盘。它那边的建池曾把非法分子全打成合法，这是**教训文档**，我该读 |
| `docs/interfaces_v1.md` | 63 行，就是一直只存在于主 checkout、我 worktree 里没有的那份接口文档 |
| `scripts/build_bundle.sh` + `MANIFEST.sha256` | 离线包（tier-1，约 120MB），`checkout-index` 规避 CJK tar 失败 |
| `scripts/preflight_remote.sh` | 远程自检 |

### 2.3 不建议移植（与我的实现功能重复或方案更弱）

| 文件 | 理由 |
|---|---|
| `molbo/bo.py` | 我的 `molbo/loop.py` 的等价物，但 GP 方案不同且我这边更快（见 §3.1） |
| `molbo/ppo.py` | A 的 `molbo/baselines/ppo/` 更完整（有 VAE 适配层、预算记账、β 选法、50 项单测） |
| `scripts/build_pools.py` / `pool_smoke.py` / `bo_smoke.py` / `ppo_smoke.py` | 与 `scripts/build_pool.py`、`run_bo.py` 重复 |
| `scripts/collect_stats.py` | 我的 `molbo/stats.py` 自带 CLI |
| `scripts/oracle_selftest.py` | 我有 `scripts/verify_tree_shim*.py` 三段验证链，更严 |
| `scripts/make_manifest.py` | 我有 `RunRecord.to_dict()` + `run_bo.py` 写 manifest |
| `docs/交付说明_bo-core_v1.md` / `交付说明_ppo-latent_v1.md` / `ops_pack_report.md` | 属于它的交付说明，若整支不合入则无意义 |
| `docs/预注册_v1.md` | **不能直接采用**，见 §4 |

---

## 3. 四个架构分歧（这些不是"谁对谁错"，是必须二选一）

### 3.1 GP 代理方案：降维+固定超参+树兜底 ⟷ 全维+Tanimoto 核+可优化超参

| | 它 | 我 |
|---|---|---|
| 输入 | Morgan 2048 位 → **固定随机投影到 64 维**（`PROJ_DIMS=64`，`PROJ_SEED=0`） | Morgan 2048 位**直接**入 GP，Tanimoto 核预计算 |
| 超参 | **固定**（`GP_LENGTH_SCALE=8.0`、`GP_NOISE=1e-3`），不优化 | ConstantKernel×Matern 可优化（或 Tanimoto+White） |
| 大规模兜底 | `GP_MAX_TRAIN=256` 或 `GP_MAX_CAND=20000` 超限 → **切 ExtraTrees**（`ET_TREES=128`） | 无兜底，靠 Tanimoto 核把 50k×50k 压到 3.81 s |
| 初始设计 | `N_INIT=5` | `N_INIT_DEFAULT=10` |

**我的实测支撑**：Matern 在 n_train=1000/n_test=50000 下 50.65 s，Tanimoto 3.81 s（**13.3×**）。它的"切 ExtraTrees"是另一条路：ET 无平滑不确定性，`sd` 的语义变了，而 VP-EI 的整个机制依赖 `σ` 可比。**这条我不建议让步。**

但它的 `N_INIT=5` 值得看一眼——初始点少意味着几乎全部预算用于采集，统计上更敏感。

### 3.2 池方案：55 池（每 seed 一个）⟷ 5 池（跨 seed 复用）

- 它：`5 oracle × 10 正式 seed = 50` 池，外加 `jnk3 × 5` 预跑 = **55**。池按 `_sample_zinc(seed, n)` 采样，seed 与 run seed 绑定。
- 我：每 oracle **一个** 50k 池（seed=0 固定），所有 run 共用。五池分子集已实测与 qed 逐位一致。

**两者配对都合法**（配对键含 seed，同 seed 同池）。差别：

| | 55 池 | 5 池 |
|---|---|---|
| 打分成本 | ×10（jnk3/gsk3b 各约 23 min 一次 → 约 4 h） | ×1 |
| 统计 | 池间变异也被采样，结论更抗"池选择偏差" | 池固定，配对差分只反映方法差异，**方差更小、功效更高** |
| 风险 | 不同池的分数分布不同，方差变大，n=10 时可能压掉真效应 | 若这一池恰好特殊，结论不能外推到别的池 |

**建议保留 5 池**（时间只有 7 天，且 n=10 的功效已经紧张）。但要在 Limitation 里写明"结论仅就固定池成立"。

### 3.3 方法集：五方法（含 PI）⟷ 四方法

- 它：`METHODS=("random","ei","ucb","pi","vpei")` —— 多一个 **PI**（Probability of Improvement）。
- 我：`("random","ei","ucb","vp_ei")`；PPO 单开在线表，不进池化主表。

PI 是标准采集函数，加上它几乎没有成本（一行），而且**让"方差惩罚"的说服力更强**：如果 VP-EI 只赢 EI/UCB 但输给 PI，故事就不同了。建议采纳 PI（`molbo/acq.py` 加一个类即可）。

### 3.4 三模式 vs 补丁

见 §1 第一行。它的 `mode/b0/E4` 是对的方向。

---

## 4. ⚠ 两份预注册并存，且都声称已冻结

| | 它的 `docs/预注册_v1.md` | 我的 `docs/预注册_统计分析_v1.md` |
|---|---|---|
| 冻结时刻 | **2026-12-05T15:10+08:00**（原定 12/09 18:00，提前） | commit `a4efbf6`，12/05 更早 |
| 假设 | H1 VP-EI 优于 EI 且不劣于 UCB/PI；H2 λ 跨 oracle；**H3 GFlowNet（free 模式）**；**H4 single-step PPO** | 6 个方法对两两比较 |
| 检验 | bootstrap CI（n_boot=2000），描述性 | 配对 Wilcoxon + Holm（m=10）+ `P(Δ>0)` + Cliff's δ |
| 关键差异 | **包含 GFlowNet 与 PPO**，即覆盖 B 席与 A 席的交付 | 只覆盖池化四方法 |

这不是技术分歧，是**程序风险**：如果两边的文档都进了 main，预注册就失去"事前承诺"的意义——事后可以挑一份对自己有利的引用。而且它的 H3/H4 恰好补上了我缺的两席。

**建议**：以我这份的**统计口径**（Wilcoxon/Holm/m=10 与`P(Δ>0)`）为推断层，合并它的**假设集**（H1–H4，含 GFlowNet/PPO），出**单一份 v2**，落款注明"合并 15:10 冻结版与 lead 统统计版，合并时刻 XXXX，此前的数据采集不受影响"。合并必须在 12/12 主表冻结前完成。

---

## 5. 建议路径与工作量

**不整体合并**（33 个提交落后、6 个文件硬冲突、两套 `runs/` 命名空间会互相污染）。定向移植：

| 步骤 | 内容 | 预计 |
|---|---|---|
| 1 | 移植 `molbo/gen/vae.py` + `scripts/train_vae.py`，补 5 条契约 → 今晚可交付 | 2 h |
| 2 | 移植 `molbo/miniparquet.py`，在跑批链路加"pyarrow 缺失时自动降级" | 1.5 h |
| 3 | 移植 `tests/`（先跑通 `test_stats.py`/`test_bo.py`，与我的断言对齐） | 2 h |
| 4 | 摘 `check_pairing.py`、`probe_diversity.py`、`merge_pool_summary.py` | 1.5 h |
| 5 | `contracts.py` 采纳 `mode/b0/E4` + 同步改 `stats.py` 断言 | 1.5 h |
| 6 | 加 PI 方法（`acq.py` + 方法集 + 预注册修订） | 0.5 h |
| 7 | 读 `事故_池假绿` 并把教训写进建池闸门（它的 `n_valid < 0.9n` FAIL） | 1 h |
| 8 | 合并两份预注册为 v2 | 1 h |

合计约 **11 小时**，不含跑实验。

---

## 6. 需要你裁定的三件事

1. **§3.2 池方案**：55 池（更稳健、约 +4 h）还是 5 池（功效更高、现有资产可复用）？我倾向 5 池。
2. **§3.1 GP 方案**：是否接受它"超限切 ExtraTrees"的兜底？我倾向**不接受**，理由：ET 的 `σ` 与 GP 的 `σ` 不同量纲，VP-EI 跨这两个区间不可比。
3. **§4 预注册**：是否按我建议出合并 v2（推断口径取我的、假设集含 GFlowNet/PPO）？

> 另：我今晚按你的选择，已在做 `SmilesVAE` 上的契约适配层，**不改它原文件**，先落成独立模块，等 §6 定了再定归属。
