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

## 与 12/12 主表的关系

- 五 oracle 的池全部用同一 `--source`（D1）与同一 seed 抽样，保证**跨 oracle 同一批分子**；
  已验证 `drd2_s0` 与 `qed_s0` 的 2000 个 SMILES **逐位一致**。
- logP-SA 池的 A/B 方法对比照常做，但**不参与"跨 oracle 的分数高低"任何论述**。
- 若 12/10 范围冻结前要改参考集，只允许**换一次**并整表重跑；之后一律不动。
