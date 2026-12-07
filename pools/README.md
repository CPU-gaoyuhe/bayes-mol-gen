# 候选池（随仓库分发，不再依赖网盘）

主矩阵所用的 5 个候选池，**直接入库**，合计 7.3 MB。
`pools/MANIFEST.sha256` 是身份指纹，用来证明「实验用的就是这个池」。

## 校验（clone 后直接可用）

```bash
sha256sum -c pools/MANIFEST.sha256
```

5 行全 `OK` 即池与主矩阵实验时**逐字节一致**，无需任何外部下载。
任一 `FAILED` 则主矩阵不可复现、配对前提失效，须重新取池并**重跑全部 200 个正式 run**
（不可只补跑失败项——池变了所有 seed 都得重来）。

## 为什么这个哈希可信

`pool_sha256` = `sha256_file(池 parquet 全部字节)`，见 `scripts/build_pool.py:159`。
200 个正式 run 的 `manifest.json` 都记了这个值，且**每 oracle 唯一**
（同 oracle 的 40 个 run 逐位相同）。于是：

```
run.manifest.pool_sha256  ==  sha256_file(pools/pool50k_<oracle>.parquet)  ==  MANIFEST 对应行
```

三步全等即证明该 run 用的是这个池。这是配对键 `(oracle,seed,budget)` 成立的前提。

## 内容

| oracle | 行数 | 字节 | sha256（前 16） |
|---|---:|---:|---|
| `drd2` | 50000 | 1715939 | `5fc0c898684266c7` |
| `qed` | 50000 | 1714987 | `f916d27c64af1f9e` |
| `jnk3` | 50000 | 1249249 | `cd285835d23939a8` |
| `gsk3b` | 50000 | 1259238 | `69db459f76d2886e` |
| `logp_sa` | 50000 | 1716243 | `771951cc27be2384` |

5 个池均为 n=50000（与 `run.manifest.extra.n_pool` 逐 run 核对一致）。

## 跑实验前：铺工作副本

run 脚本从 `runs/_pools50k/` 读池，而 `runs/` 不入库。clone 后先铺一次：

```bash
for o in drd2 qed jnk3 gsk3b logp_sa; do
  mkdir -p "runs/_pools50k/pool50k_${o}.parquet"
  cp "pools/pool50k_${o}.parquet" "runs/_pools50k/pool50k_${o}.parquet/${o}_s0.parquet"
done
```

`runs/_pools50k/*/` 下那个 `<oracle>_s0.parquet` 才是脚本实际读的路径；
`pools/` 下是权威副本。两者 sha256 相同，`sha256sum -c` 只校验后者。

## 重建（一般不需要）

```bash
python scripts/build_pool.py --oracle <name> --n 50000 --source data/zinc250k.smiles \
    --out runs/_pools50k/pool50k_<name>.parquet --seed 0
```

⚠️ 重建**不能保证字节一致**：parquet 写入器版本变化会改编码。哈希不同**不等于**池内容不同，
须先比对规范化 SMILES 集合，再决定是否判定「池已变」并重跑，不要直接按失败处理。

## 历史

原本按 `00_组长.md` 契约走共享网盘 + MANIFEST.sha256，`pools/` 被 `.gitignore` 整目录排除。
因 5 个池合计仅 7.4 MB（远低于 GitHub 单文件 100 MB 上限与 50 MB LFS 阈值），改为直接入库：
clone 即可复现，消除了「网盘里是哪一版」这一不确定性。`runs/` 仍走外部归档（体积数百 MB 量级）。
