# 跨机一致性验收样例（12/06 交付）

生成于 E1 = `/root/envs/molbo-lead`。**本文件由 `scripts/make_interop_sample.py` 生成，勿手改。**

## 文件与指纹

| 文件 | sha256 |
|---|---|
| `sample_110.smiles` | `ed4ad57dd747cfec6d9982c7c320cf65065e05741792e2d51510b488a1db535e` |
| `reference_scores.csv` | `fcacb74aeff4ea05de2e93221d7916387e4d5cb05f7de83edb6f1a2ac7b217b9` |

源文件 `zinc250k.smiles` sha256 = `df0aa677c770f15c9943684d6600cba8e7076c67be6a090c12f24da3aaa55b70`（249,455 行，已在 `--source file:` 分支里强校验）。

## 内容

- `sample_110.smiles`：第 0–99 行合法（取自 ZINC250k，文件序首次出现的可解析分子），
  第 100–109 行**刻意非法**（10 种不同失败模式，顺序固定）。
- `reference_scores.csv`：`idx,kind,smiles,qed,drd2,jnk3,gsk3b,logp_sa`，共 110 行。
  `nan` 表示 oracle 判为不可评价——**这不是缺数据，是契约要求的行为**。

## 你（E2）要做的

1. 校验两个文件 sha256 与上表一致；不一致就停，不要继续。
2. 用**同一份 `sample_110.smiles`**、同一批 oracle 权重（`oracle/<name>_current.pkl`），
   按同一行序跑一遍，输出同格式 CSV。
3. 逐列比对：
   - **NaN 掩码必须完全一致**（哪些行是 nan，逐行相等）。不一致 = 非法/合法判定不同，
     通常是 RDKit 版本或清洗逻辑不同。
   - `drd2 / jnk3 / gsk3b`：`max_abs_diff` 必须 **≤ 1e-9**。这三个是同一 pkl 的模型输出，
     任何非零差异都是环境问题（权重不同、指纹参数不同、shim 未生效），必须查。
   - `qed / logp_sa`：允许跨 RDKit 版本漂移，但请回报每列 `max_abs_diff` 与漂移行号。
4. 回传：解释器、RDKit、Torch、CUDA、GPU、驱动、三个权重 sha256、逐列 `max_abs_diff`、
   NaN 掩码一致性布尔值。

## 已知版本差

E1 的 RDKit = `2023.09.6`；A 席清点用的 RDKit = 2026.09.3。
QED 与 logP-SA 由此可能漂移；三个 oracle 的分数**不应**漂移（同 pkl、Morgan 2048/radius 2）。

## 复现

```bash
python scripts/make_interop_sample.py
```
