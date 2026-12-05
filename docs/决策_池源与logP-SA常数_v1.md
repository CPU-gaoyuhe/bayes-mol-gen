# 决策：池源固化 / logP-SA 归一化常数（v1）

> 组级决策，2026-12-05，组长（统计口径负责人）。两条都影响 12/12 主表，**冻结前不得再改**。
> 本章为对 `docs/方案_定稿_v1.0.md` 的**补充口径**：方案未定义的项，在此定死。

## 决策 D1：池源固化到本地 ZINC 文件

**结论**：所有官方候选池一律从本地文档化文件 `zinc250k.smiles` 取源；**禁止运行时联网取源**。

- 身份标识用 sha256，不用路径：`sha256 = df0aa677c770f15c9943684d6600cba8e7076c67be6a090c12f24da3aaa55b70`，249,455 行。
- 文件位置由环境决定（`data/`、`../data/`、`/mnt/i/论文/data/` 依次探测），**校验的是 sha256**。
- 代码强制：`scripts/build_pool.py` 的 `--source` 默认 `file:zinc250k.smiles`；`--source tdc:ZINC`
  直接 `SystemExit`，除非显式加 `--allow-network-source`。

**为什么**（不是偏好，是踩过的坑）：

1. TDC 的 ZINC 缓存坏了还看不出来——`data/zinc.tab` 只有 241,275 行且末行截断，
   `pandas` 报 `EOF inside string starting at row 241274`；同一命令在 12-05 15:03 之前能跑通，
   说明该缓存会在无提示的情况下变成坏文件。
2. TDC 的 `zinc.tab` 与 `zinc250k.smiles` 的**行级指纹不同**（引号/表头差异），
   但分子**集合同序**：已验证 `set(抽样) == set(qed_s0 池)` 且 `顺序一致`。
   所以"换源"不等于"换分子"，只要 sha256 固定就能跨机器复现。
3. 联网取源让"池"变成时间函数：同一命令换天跑就可能是另一批分子，配对检验直接失效。

**验收命令**

```bash
python scripts/build_pool.py --oracle drd2 --seed 0 --n 2000 --out runs/_pools
# → [skip] 已存在且完整：runs/_pools/drd2_s0.parquet（n_valid=2000）
python scripts/build_pool.py --oracle logp_sa --seed 0 --n 200 --source tdc:ZINC --out runs/_tmp
# → SystemExit：禁止运行时联网取源
```

## 决策 D2：logP-SA 归一化常数取自独立参考集

**结论**：`score = 0.5·z(logP) + 0.5·(−z(SA))`，z 的均值/标准差来自**独立参考集**，
不是候选池，因此常数是"先于实验固定"的量，跨批次可比。

| 项 | 值 |
|---|---|
| 参考集来源 | `zinc250k.smiles`（sha256 同上） |
| 规模 / 种子 | n = 10,000 / seed = 20261205（`REF_SEED`，与任何 run/pool seed 不相交） |
| 抽样方式 | `sorted(set(raw))` 后 `default_rng(REF_SEED).choice`，与 `build_pool.py` 同算法 |
| 参考集指纹 | `2bd542d5b3c4baeb…`（见 `configs/oracle_logpsa.json`） |
| logP | μ = 2.4401，σ = 1.4621（ddof=0），q01/q99 = −1.545 / 5.159 |
| SA | μ = 3.0709，σ = 0.8516（ddof=0），q01/q99 = 1.777 / 5.563 |
| 参考集上的分数 | min −4.177 / mean 0.000 / max 1.821 |

**生成命令（唯一入口，常数不硬编码）**

```bash
python scripts/calibrate_logpsa.py          # → configs/oracle_logpsa.json
```

**必须写进正文的两句**：

- logP-SA 的分数是**无界 z 复合量**（参考集上约 [−4.2, 1.8]），**不与 QED 的 [0,1] 同尺度**。
  因此五 oracle 之间**禁止比较绝对 `best_so_far`**；所有统计量只在**同 oracle 内配对**（`(oracle, seed, budget)` 对齐），
  这也是 A/B 席方法对比的唯一合法读法。
- 常数来自 ZINC 参考集而非候选池，属**自定口径**（方案未定义）；换参考集必须重生成并更新 manifest 引用，
  否则前后实验不可比。

## 决策 D3：跨 oracle 的唯一合法聚合量 = "参考集 σ 单位"

**问题**：能不能既让五 oracle 的数值可跨 oracle 读，又保留"参考集均值为 0"的解释？

**答**：能，但要换的是"报什么量"，不是"怎么归一化"。

1. **z-score 本身就是同一把尺**：`z = (score − μ_ref)/σ_ref`。只要**五个 oracle 用同一个参考集、同一份样本**定 μ_ref/σ_ref，
   那么 z 在生产上就是可加的，读数 = "比参考集均值多出几个 σ"。参考集均值 0 与跨 oracle 可比**在定义上同时成立**。
2. **min-max 反而两样都毁**：它把均值 0 抹掉，且 QED（本来就 [0,1] 且左偏）与 DRD2（预测值集中在 0.005 附近）
   会被压成形状完全不同的分布，最小最大值还随参考集抖动。**不采用**。
3. **但"跨 oracle 比绝对值"在任何归一化下都不做**——0.7 的 QED 与 0.7 的 DRD2 不是同一个物理量，
   尺度对齐不等于语义对齐。因此分级：
   - **主表**：oracle 内配对 Δ 与 P(Δ>0)，永不跨 oracle 混排；
   - **跨 oracle 唯一聚合**：`Δ/σ_ref`（方法把目标推进了几个参考 σ）与 rank。这两者才是有定义的跨 oracle 量。
4. **前提检查（必须做）**：σ_ref 得可辨识。若某 oracle 在参考集上几乎常数（ML 打分器饱和），
   `Δ/σ_ref` 会被放大成噪声 → 该 oracle 只报 rank，并在此文档登记。
   实现：`scripts/calibrate_oracles_ref.py` → `configs/oracle_refstats.json`（含 `sd_rel`、`n_unique_10k`、`deterministic` 三项可辨识性指标）。

## logP-SA 计算源声明（写进正文，逐条可复现）

| 项 | 声明值 |
|---|---|
| 库 / 版本 | RDKit（E1 实测版本见 `configs/oracle_refstats.json` 的 `tooling.rdkit`） |
| logP 实现 | `rdkit.Chem.Crippen.MolLogP`，**原始值，不做任何变换/截断** |
| SA 实现 | `rdkit.Chem.RDConfig.sascorer.calculateScore`（Ertl & Schuffenhauer, 2009） |
| 复合方式 | `score = 0.5·z(logP) + 0.5·(−z(SA))`，两项等权 |
| z 常数 | `logp_mean=2.4401, logp_std=1.4621, sa_mean=3.0709, sa_std=0.8516`（ddof=0） |
| 常数来源 | `zinc250k.smiles`（sha256 `df0aa677…`）的 **n=10000、REF_SEED=20261205** 子集 |
| 参考集指纹 | `sample_sha256` 前缀 `2bd542d5b3c4baeb`（`configs/oracle_logpsa.json`） |
| 常数冻结声明 | 常数**不来自候选池**、不由实验期间重算；参考集与任何 run seed(0–4/1000–1009)、池 seed 不相交 |
| 取值域 | 无界 z 复合量，参考集上约 [−4.2, 1.8]，**不在 [0,1]**；非法 SMILES → `nan`（不填 0） |
| 生成命令 | `python scripts/calibrate_logpsa.py`（唯一入口，代码内无硬编码常数） |

## 与 12/12 主表的关系

- 五 oracle 的池全部用同一 `--source`（D1）与同一 seed 抽样，保证**跨 oracle 同一批分子**；
  已验证 `drd2_s0` 与 `qed_s0` 的 2000 个 SMILES **逐位一致**。
- logP-SA 池的 A/B 方法对比照常做，但**不参与"跨 oracle 的分数高低"任何论述**。
- 若 12/10 范围冻结前要改参考集，只允许**换一次**并整表重跑；之后一律不动。

## 追加裁定 D3-a：`Δ/σ_ref` 一律报，另加可辨识性标注列

**背景**：D3 定了跨 oracle 唯一合法量是 `Δ/σ_ref` 与 rank。但 JNK3 / GSK3β 的权重是随机森林分类器，
输出是离散概率，σ 可能只是格点量化伪影——此时"分母"不代表分布宽度。

**裁定**：`Δ/σ_ref` **数值照报，永不因不稳而删列**；同时在表里加 `sd_flag` 标注列。
判据全部写死在代码（`scripts/calibrate_oracles_ref.py` 顶部常量），不做事后人工判断：

| flag | 判据 | 含义 |
|---|---|---|
| `ok` | 三项全过 | σ 可辨识 |
| `nondeterministic` | 同一 SMILES 两次打分不同 | σ 无定义 |
| `degenerate` | `q99 − q01 == 0` | 分母恒 0 |
| `noise_floor` | `sd_rel = σ/(q99−q01) ≤ 1e-3` | σ 只有浮点噪声量级 |
| `low_resolution` | 10k 参考集上不同取值数 `< 100` | 取值格点过粗，σ 含量化伪影 |

**实测（`configs/oracle_refstats.json`，参考集 n=10000，`REF_SEED=20261205`）**：

| oracle | mean | sd | q01 | q99 | sd_rel | uniq | det | flag |
|---|---|---|---|---|---|---|---|---|
| qed | 0.7294 | 0.1410 | 0.3283 | 0.9331 | 0.233 | 9990 | True | `ok` |
| drd2 | 0.0088 | 0.0376 | 0.0000 | 0.1342 | 0.280 | 9999 | True | `ok` |
| jnk3 | 0.0161 | 0.0253 | 0.0000 | 0.1200 | 0.211 | **29** | True | `low_resolution` |
| gsk3b | 0.0301 | 0.0449 | 0.0000 | 0.2200 | 0.204 | **66** | True | `low_resolution` |
| logp_sa | 0.0000 | 0.8736 | −2.5198 | 1.3933 | 0.223 | 10000 | True | `ok` |

**三点必须写进正文**：

1. 五个 oracle 的 `sd_rel` 落在 0.20–0.28 的窄带内 → `Δ/σ_ref` 相对 `Δ/σ` 的放大倍数
   各 oracle 基本一致（约 3.5–5 倍），**跨 oracle 比较没有被某一个 oracle 的分母主导**。
2. 但 JNK3（29 个不同取值）/ GSK3β（66 个）的 σ 里含量化成分，**只能读 rank 与方向，
   不读 `Δ/σ_ref` 的绝对大小**；两列的 flag 必须与数字同时出现，删 flag 等删数字。
3. 这里是**标注**不是校正——不做离散化去伪、不改 oracle 分数，因为改了就不再是 TDC 原始语义。

## 追加裁定 D4：Holm 主族按方法对分族（不并全局族）

A/B 席成果接入后是否并入同一个多重校正族 —— 裁定为 **不并入**：统计以「方法对」为单位组织，
每个方法对自成一个 Holm 族（5 oracle × {100, 500} = 10 个检验），跨方法对不做合并校正。

**这不是审美选择**：n=10 时配对 Wilcoxon 双侧 p 有硬下界 `2/2^10 = 0.001953`，
Holm 把最小 p 乘以族容量，故 **n=10 的族硬容量上限为 25 个检验**（m=26 时 `26×0.001953=0.0508 > 0.05`，
显著性在数学上不可能）。把 15 个方法对合成全局族（m=60~100）会让任何真实效应都无法被检出。

**已知局限（必须写进 Limitation）**：分族只控制「每对内部」的 FWER，跨方法对的错误率不校正。
这是自觉取舍，非疏忽。

完整口径见 `docs/预注册_统计分析_v1.md`（12/12 冻结，冻结时尚无官方 seed 结果）。
