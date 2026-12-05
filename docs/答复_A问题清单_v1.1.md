# 组长答复 v1.1（增补与更正）· 2026-12-06

> 本文是 `docs/答复_A问题清单_v1.md` 的**增补与更正**，只列变化项，未提及的条目以 v1 为准。
> 依据：你的 `feat/A-first-delivery` 已合入 `main`（merge `026aac1`），我读完了
> `molbo/wp2/{标签清点.tsv,inventory.py,实验A首批交付.md,任务A操作执行指南.md}`。

---

## 0. 你的数据替我改了两个错数，我先更正

v1 的 #7 里我给 hERG 0.611 / BBB 0.752，是二手印象。按你清点的原始行反算：

| 端点 | v1（错） | **实测** | EF 上限 |
|---|---|---|---|
| hERG | 0.611 → 1.64 | **451/655 = 0.689** | **1.45** |
| BBB | 0.752 → 1.33 | **1560/2039 = 0.765** | **1.31** |

（这是整表阳性率；test 划分内的阳性率见 §3 表，EF 上限用被评价集自身的值算。）
**结论不变且更硬**：EF 天花板 1.3–1.5，主报量必须换 `excess hit rate` + `AURC`，且必须在跑主表前写进你的预注册。

另外三份源表我这边重新下载核对，**sha256 与你的清点表逐字节一致**：

```
caco2_wang  447d9f1af487c06b080145a2361dbe45af5b27afc83e1a975dd29b9ea535d6ab  (910 行)
bbb_martins eb32676c7bf6e2bcd98b7625186bbb2ba4e4644c1d1468dfa18b6be665bd5e98  (2039 行)
herg        dfce97b6a89b710d20c93cf211f005fbee0d8445a60ca7df584cac430798a379  (655 行)
```

→ 两边是同一份数据，划分可跨机验证。

---

## 1. 撤回 v1 的 #20（分支名）

你已经在 `feat/A-first-delivery` 上完成首批交付并合入 main了。**再让你改分支名只是白做一次 rebase。**

撤回，改为：

| 用途 | 分支 |
|---|---|
| 集成主干 | `main`（所有人从这里拉） |
| A 席 PPO 代码 | `agent/ppo-latent`（该 worktree 已存在） |
| A 席 WP2 代码 | 沿用 `feat/A-first-delivery`，或新开 `feat/A-wp2`，你定 |
| v1 里的 `feat/A-ppo` / `feat/ppo` | **作废** |

CONTRIBUTING 的示例由我改成 `agent/ppo-latent`。

## 2. v1 §1 的划分方案作废，改为自建 scaffold 划分

v1 说「直接用 TDC 自带 train/valid/test 索引」。**改掉**，原因：TDC 对这三个端点的官方划分是随机划分，不含 scaffold 约束，跨区结构重叠无法排除；而正文要做「跨分区 scaffold 不重叠」这条检查，随机划分过不了。

新方案（已实现，见 §3）：Murcko scaffold 成组、整组进同一分区、按 70/10/20 分配。

## 3. 【12/06 交付 1】三份正式划分

脚本：`scripts/make_splits.py`（唯一生成入口，确定性，无随机数）
产物：`configs/splits/<endpoint>.json` + `configs/splits/SHA256SUMS`

| 端点 | train | calib | test | conflict 行 | 组数 | 无环自组 | 最大组 | JSON sha256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| caco2_wang | 637 | 91 | 182 | 22 | 474 | 25 | 47 | `e8cc98f664b3f155…` |
| bbb_martins | 1427 | 204 | 408 | 22 | 1119 | 99 | 137 | `134e572e22065f54…` |
| herg | 458 | 66 | 131 | 6 | 410 | 18 | 32 | `e1458e197b24269b…` |

**口径（全部写进 JSON 字段，不靠口头约定）**：

- `indices_base: 0`，行序 = 源表数据行序，**不删任何行**（含重复行、含同键异值行）。行数恒为 910 / 2039 / 655。
- `dedup: false`。你清点出的「同键异值 11/11/3 组」对应 **22/22/6 行**，这些行全部留在表里，索引登记在 `conflict_rows`，**但不计入任何指标**，单独报 `N_conflict`。
- 同一 Murcko scaffold 整组进同一分区 → 跨区结构重叠为 0。无环分子 scaffold 为空串，改用其 InChIKey 单独成组（否则全表并成一个巨组），`n_acyclic_grouped_by_self` 给你计数。
- 比例 **70/10/20**，不是 55 分。理由：test 必须能装下 K=100。你文档里写的「hERG test 131 / BBB test 408」正好是 20% test —— 我用 10% 时 hERG 只有 66，K=100 无法填满；用 20% 得到 **131 / 408 / 182**，与你的数字完全吻合。若你原本按别的比例算的，以这里为准。

**K 可评价性（test 内扣除 conflict 行）**：

| 端点 | test | conflict∩test | 可评价 | K=10 | K=25 | K=50 | K=100 |
|---|---:|---:|---:|---|---|---|---|
| bbb_martins | 408 | 3 | **405** | OK | OK | OK | OK |
| caco2_wang | 182 | 10 | **172** | OK | OK | OK | OK |
| herg | 131 | 0 | **131** | OK | OK | OK | OK |

> **2026-12-05 更正**：本表上一版写的是 386 / 160 / 125，错在把**全部** conflict 行都从 test 里扣掉了。`conflict_rows` 是散布在三个分区里的，只有落在 test 的那部分才降低可评价数：bbb 3 行、caco2 10 行、herg 0 行。全表 conflict 计数 22 / 22 / 6 本身没错，错的是把它当成了 test 内的扣除量。实测复核见 `molbo/wp2/splits.py::load_conflict_rows` + 下方命令。

四档 K 全部可填满，#6 的「保留单元格标 N」这条这次用不上 —— 但仍保留规则，将来换划分时可能触发。

**你（E2）的验收步骤**：

1. 把同一份 `.tab` 放到 `data/tdc/<endpoint>.tab`（三份 sha256 见 §0，先验）；
2. 跑 `python scripts/make_splits.py --check configs/splits/<endpoint>.json`；
3. 逐层看三个布尔值，**顺序有意义**：
   - `smiles_only`：与 RDKit 版本无关，**必须 True**；
   - `scaffold_only`：True 则分组一致；
   - `inchikey_only`：False 说明 **RDKit 版本漂移**（你用 2026.09.3，我用 2023.09.6），不是划分错误；
4. 若 `scaffold_only` 为 False 而 `smiles_only` 为 True → 是 scaffold 串生成差异，回传不一致的 scaffold 与行号，我评估是否要换分组键。

## 4. 【12/06 交付 2】跨机一致性样例

脚本：`scripts/make_interop_sample.py`；产物 `deliver/interop/`。

| 文件 | 说明 | sha256 |
|---|---|---|
| `sample_110.smiles` | 第 0–99 合法（ZINC250k，文件序首次出现可解析），第 100–109 **刻意非法**（10 种失败模式） | `ed4ad57dd747cfec…` |
| `reference_scores.csv` | E1 上 5 个 oracle 的参考分，`nan` 为契约要求行为 | `fcacb74aeff4ea05…` |
| `README.md` | 判据与复现命令 | — |

E1 参考范围（合法 100 条）：`qed` 0.1556–0.9411、`drd2` 0.000027–0.1674、`jnk3` 0–0.22、`gsk3b` 0–0.39、`logp_sa` −3.075–1.472。已断言：**非法串全部 NaN、合法串全部有限**，5 个 oracle 全过。

**判据**：

- **NaN 掩码逐行必须一致**；
- `drd2/jnk3/gsk3b` 三列 `max_abs_diff ≤ 1e-9`（同一 pkl 输出，任何非零差异都是环境问题：权重不同 / 指纹参数不同 / shim 未生效）；
- `qed/logp_sa` 允许跨 RDKit 版本漂移，但**回报每列 max_abs_diff 与漂移行号**。

**提醒**：JNK3/GSK3β 的 pkl 是 sklearn 0.23.0 生成，你在 sklearn ≥1.3 上必须走 `molbo/_compat.py`（我已与 sklearn 1.2.2 原生加载逐位对照，三个 oracle 全部 `max_abs_diff=0`）。不用 shim 就要用自己的 1.2.2 验证，否则分数静默错位。

## 5. 关于 `runs_incoming/A/`

你的约定**保留**，只是加上边界：

- `runs_incoming/A/` = **传输暂存区**（你打包 + 哈希放这里）；
- 我这边校验后**拷进 `runs_online/`** 才进分析；
- 我的 `load_runs()` **永不读** `runs_incoming/`，也不读 `runs/` 以外的任何目录。

配合 v1 §5 已定的命名空间：WP2 端点的 `oracle` 字段写 `wp2:bbb_martins` / `wp2:herg` / `wp2:caco2_wang`；PPO 在线的写 `ppo:drd2` / `ppo:jnk3` / `ppo:gsk3b`。**不加前缀就会被当成池化实验做配对检验，且不会报错。** 这条我重复一次，因为它是最容易静默出错的地方。

## 6. 重申两条你最关心的裁定（v1 已定，这里只给结论）

- **「每轮解码 2,000 候选」作废**。改 `per_round_quota`，且一次 run 的 oracle 计费总量恒等于 budget，`n_rounds` 先声明。你的在线对照方法（LSBO-EI-online / VP-EI-online / Random-online）只覆盖 DRD2，JNK3/GSK3β 不出对照方法 —— 这与 v1 一致。
- **PPO 不进池化主表、不进其 Holm 族**，单开在线表，30 个种子–oracle 组合、60 个预算截点这一规模我不反对；若降到 5 seeds，标 `reduced`。

## 7. 我还欠你的

| 截止 | 交付物 |
|---|---|
| **12/07** | `requirements.lock` 修正：torch 行可装性核验（v1 已承认这是我的缺陷）、补 `pyyaml`、`env/E2_torch_cu128.md`（RTX 5060 / sm_120 / cu128 组合说明） |
| 12/10 | 正式 VAE checkpoint + `encode()` 接口 + `ckpt_sha256`；Caco2 阈值/单位口径 |

**你现在就能继续的**：拉 `main`（现含本文件、划分、样例），按 §3 验划分、按 §4 验跨机一致性；BBB/hERG 两分类端点 + PPO 记账层可并行推进。
