# 候选池身份清单（pool identity manifest）

主矩阵所用 5 个候选池的身份指纹。**池本体不入库**——`runs/` 在 `.gitignore` 中，
按 `00_组长.md` 契约走共享网盘分发。本清单只负责一件事：**验证池没有被替换**。

## 为什么这份清单是充分的

`pool_sha256` 的计算方式是 `hashlib.sha256(池 parquet 文件全部字节)`
（`scripts/build_pool.py:159` 的 `_sha256_file(pool_path)`），不是对 SMILES 文本重算。
因此文件一旦有任何字节变化（含重建时的 parquet 编码差异），哈希必变。

200 个正式 run 的 `manifest.json` 都记了 `pool_sha256`，且**每 oracle 唯一**
（同 oracle 的 40 个 run 逐位相同）。所以：

```
run.manifest.pool_sha256  ==  sha256_file(池文件)  ==  本清单对应行
```
三步全等即证明「该 run 用的是这个池」，这是配对检验 `(oracle,seed,budget)` 可用的前提。

## 内容

| oracle | n | 文件 | 字节 | sha256（前 16 位） |
|---|---:|---|---:|---|
| `drd2` | 50000 | `runs/_pools50k/pool50k_drd2.parquet/drd2_s0.parquet` | 1715939 | `5fc0c898684266c7` |
| `qed` | 50000 | `runs/_pools50k/pool50k_qed.parquet/qed_s0.parquet` | 1714987 | `f916d27c64af1f9e` |
| `jnk3` | 50000 | `runs/_pools50k/pool50k_jnk3.parquet/jnk3_s0.parquet` | 1249249 | `cd285835d23939a8` |
| `gsk3b` | 50000 | `runs/_pools50k/pool50k_gsk3b.parquet/gsk3b_s0.parquet` | 1259238 | `69db459f76d2886e` |
| `logp_sa` | 50000 | `runs/_pools50k/pool50k_logp_sa.parquet/logp_sa_s0.parquet` | 1716243 | `771951cc27be2384` |

n 均为 50000（`run.manifest.extra.n_pool = 50000` 逐 run 核对一致）。

## 校验

在仓库根目录（池文件已按网盘分发落位后）执行：

```bash
sha256sum -c pools/MANIFEST.sha256
```

5 行全部 `OK` 即池与主矩阵实验时逐字节一致。任一 `FAILED` 则主矩阵不可复现、
配对前提失效，须重新取池并**重新跑全部 200 个 run**（不可只重跑失败项）。

## 池从哪来

```bash
python scripts/build_pool.py --oracle <name> --n 50000 --source data/zinc250k.smiles \
    --out runs/_pools50k/pool50k_<name>.parquet --seed 0
```

源文件 `data/zinc250k.smiles` 指纹 `df0aa677…aaa55b70`（`sha256sum` 全值见随附网盘归档）。
注意：重建虽然用同一 seed，但 parquet 写入器版本变化会改变字节，**哈希不同不等于池内容不同**；
此时须先比对规范化 SMILES 集合，再决定是否重跑，不要直接判失败。

## 已知命名瑕疵

`pool50k_<oracle>.parquet` 实际是**目录**（带 `.parquet` 后缀的目录名），池文件在它下面叫
`<oracle>_s0.parquet`。历史产物，未改名（改名会连带破坏 run manifest 的路径假设）。
