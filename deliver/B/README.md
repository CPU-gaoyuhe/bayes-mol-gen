# 实验 B 数据交付

两套对照的结果按方法独立保存。VAE + BO 由队友负责，后续可以分别读取以下两张同格式的 CSV。

| 方法 | 逐种子最高分 | 评分预算 | 数据来源 |
|---|---|---|---|
| [作者权重 ChemBFN + BO](chembfn/README.md) | [best_by_budget.csv](chembfn/best_by_budget.csv) · 36 行 | 20、50、100、200、500、1000 | 本地固定候选池上的 GP–EI 搜索轨迹 |
| [GFlowNet](gflownet/README.md) | [best_by_budget.csv](gflownet/best_by_budget.csv) · 6 行 | 1000 | Slurm 数组 2580821 的六份原始摘要及 [6000 条逐次评分](gflownet/calls.csv) |

两表均以 `oracle, seed, budget` 唯一标识一行。任务为 `drd2` 和 `jnk3`，种子为 1000、1001、1002。`budget` 的单位是评分器调用次数，`best` 是截至该次调用观察到的最高 PyTDC 预测活性分数，范围 0–1。生成有效率另存于各自的方法目录。按组长第五轮裁定，ChemBFN 的独立 GP–EI 结果只作定性旁证，三个种子仅作描述性汇总，不与主矩阵 60 格作数值对比。相同种子编号只标识重复实验，各方法的候选分子可能不同。

既有审核图见 [ChemBFN 池内 BO 与随机选点](chembfn/bo_vs_random.pdf)、[预算 1000 的逐种子终点](server_best_scores.png) 和 [服务器生成有效性与去重计数](server_generation_quality.png)。

## 重算与入口

在仓库根目录执行示例命令。重绘图表使用本目录 CSV、Python、NumPy 和 Matplotlib。BO 图的 12 条曲线由最高分变化点无损重建，并逐一与六个预算档的终点和曲线均值差核对。

```bash
python deliver/B/plot_server.py
python deliver/B/chembfn/plot_bo_random.py
```

集群运行环境使用 [B_environment.yml](../../configs/B_environment.yml)。GFlowNet 适配源码与 MIT 许可放在 [vendor/GFNOrg](../../molbo/gen/gflownet/vendor/GFNOrg)。ChemBFN 从作者仓库固定版本加载，预训练权重的发布版本和完整 SHA-256 写在 [阳性对照脚本](../../molbo/gen/bfn/positive_control.sh) 及 [比较配置](chembfn/comparison.json) 中。

```bash
conda env create -p "$PWD/.envs/bys-e3" -f configs/B_environment.yml
git clone https://github.com/Augus1999/bayesian-flow-network-for-chemistry.git .envs/ChemBFN
git -C .envs/ChemBFN checkout --detach 583dc00588cfebf40889974a63fc168ef2c9514a
bash molbo/gen/bfn/positive_control.sh
bash molbo/gen/gflownet/submit_full.sh
```

脚本默认选择本次实验用的 Slurm 分区。离线权重与评分文件可放入 `B_UPLOAD_DIR`，提交时会校验。仅准备 BO 评分环境时，执行 `bash molbo/gen/gflownet/submit_full.sh --preflight-only`。环境修复和两项评分测试会记录在 `env-records/`。归档的 BFN 自训入口为 [train_reference.sbatch](../../molbo/gen/bfn/train_reference.sbatch)，需事先提供结构数据 `data/zinc250k.smi`。

重算时从仓库根目录执行以下命令。[三个原始候选池](chembfn/pools/) 按生成时的字节归档，权重与评分环境沿用上文配置。

```bash
export B_RUN_DIR="$PWD/runs/B_chembfn_bo"
( cd deliver/B/chembfn/pools && sha256sum -c SHA256SUMS ) || exit 1
for seed in 1000 1001 1002; do
    mkdir -p "$B_RUN_DIR/seed$seed"
    cp "deliver/B/chembfn/pools/seed$seed/pool.smi" "$B_RUN_DIR/seed$seed/pool.smi"
    cp "deliver/B/chembfn/pool_metadata/seed$seed.json" "$B_RUN_DIR/seed$seed/pool.json"
done
export ORACLE_DIR="$PWD/oracle"
export GEN_PYTHON="$PWD/.envs/bys-e3/bin/python"
export BO_PYTHON="$PWD/.envs/gfn-tdc041/bin/python"
bash molbo/gen/bfn/run_all.sh
```

环境核验见 [E3 工作站逐行评分及复算说明](environment/README.md)。
