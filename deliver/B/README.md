# 实验 B 审核材料

**本组主方法是 VAE + 贝叶斯优化（BO）。实验 B 提供两条分别与主方法比较的对照。** 两个任务采用 PyTDC 的 DRD2、JNK3 预测活性评分。

| 预定主比较 | 要回答的问题 | 当前可供对齐的数据 |
|---|---|---|
| 作者 ChemBFN + BO 对 VAE + BO | 使用相同评分预算时，两套生成与选点流程找到高分分子的速度和最高分有何差异？ | ChemBFN 有六档预算的逐种子终点和曲线指标。作者权重 93/100 的有效性结果单列为生成阳性对照。 |
| GFlowNet 对 VAE + BO | 同样的评分机会下，按奖励在线生成分子与 VAE + BO 的搜索表现有何差异？ | GFlowNet 已有预算 1000 的六个终点。比较早期预算或曲线指标需要对应的逐次评分轨迹。 |

主比较按任务、种子（1000、1001、1002）和评分预算匹配，核对评分器版本与指纹、初始评分计费以及最高分定义。记录各方法的候选来源、空间大小和搜索表示；这些条件有差异时，分差反映整套方法。VAE 侧需能追溯到实际使用的 VAE 权重及其在生成或选点中的作用。[现有池化 BO 入口](../../scripts/run_bo.py) 读取已有分子池，[默认搜索实现](../../molbo/loop.py) 使用 Morgan 指纹；仅凭一行名为 EI 的结果，无法确认它来自 VAE + BO。目前本交付中的主方法分数留待对应运行记录核验。

## 结果与证据来源

| 文件 | 内容与口径 |
|---|---|
| [paired.csv](paired.csv) | ChemBFN 本地轨迹汇总。每行对应一个评分任务、种子和预算，记录两种策略的最高分、曲线均值与配对差值。 |
| [summary.csv](summary.csv) | 按任务和预算汇总三个种子。曲线指标取从第 1 次到第 B 次评分的历史最高分的算术平均。 |
| [comparison.json](comparison.json)、[pool_metadata](pool_metadata) | 执行时的配置、软件版本、权重和候选池摘要。完整轨迹与分子池由实验席保管。 |
| [chembfn_server.csv](chembfn_server.csv) | 从服务器显示的两份作业摘要转录。自训参考模型 2/100，作者权重阳性对照 93/100。两组各抽取 100 次，每次生成使用 1000 个采样步。 |
| [gflownet_server.csv](gflownet_server.csv) | 从 Slurm 数组 2580821 的六份终端摘要转录，保留任务号供查验。每组训练计入 1000 次评分；另抽取 1000 次计算有效性与去重数。原始服务器 JSON 尚待归档。 |

种子为 1000、1001、1002。ChemBFN + BO 每个种子抽取 1536 次，每次生成使用 100 个采样步，严格解码及去重后池大小依次为 1455、1460、1466。每个池的前 10 个观测由两种策略共享并计入预算。EI 使用半径 2 的 2048 位 Morgan 指纹和 Tanimoto 核高斯过程。20、50、100、200、500、1000 六个预算是同一条轨迹的前缀。这个本地固定池实验的规模小于原方案的 5 万池。

### 辅助分析一：ChemBFN 池内的 BO 增益

![ChemBFN 的 GP–EI 与随机选点的逐次比较](bo_vs_random.png)

a、b 显示三个种子的平均历史最高分。c、d 显示每个种子内 GP–EI 减 Random 的最高分差，黑线为三个差值的中位数，正值表示 BO 领先。横轴为对数刻度，从共享的第 10 次初始观测开始。阶梯线保留实际发生分数变化的位置，各任务纵轴范围分别设置。[矢量 PDF](bo_vs_random.pdf) · [绘图数据](bo_random_changes.csv)

### 辅助分析二：两条对照方法的同预算表现

![同预算下逐种子的最高预测分](server_best_scores.png)

三种子平均最高分在 DRD2 上为 GFlowNet 0.6675、ChemBFN + BO 0.4229，在 JNK3 上为 0.3900、0.1433。该图比较完整搜索方法；单独的 BO 贡献由同池 EI 减随机计算，预算 1000 时分别为 +0.0282、+0.0433。三个种子的描述性统计供组内审核。

![生成有效性及池内去重计数](server_generation_quality.png)

## 重算与入口

在仓库根目录执行示例命令。重绘图表使用本目录 CSV、Python、NumPy 和 Matplotlib。BO 图的 12 条曲线由最高分变化点无损重建，并逐一与六个预算档的终点和曲线均值差核对。

```bash
python deliver/B/plot_server.py
python deliver/B/plot_bo_random.py
```

集群运行环境使用 [B_environment.yml](../../configs/B_environment.yml)。GFlowNet 适配源码与 MIT 许可放在 [vendor/GFNOrg](../../molbo/gen/gflownet/vendor/GFNOrg)。ChemBFN 从作者仓库固定版本加载，预训练权重的发布版本和完整 SHA-256 写在 [阳性对照脚本](../../molbo/gen/bfn/positive_control.sh) 及 [比较配置](comparison.json) 中。

```bash
conda env create -p "$PWD/.envs/bys-e3" -f configs/B_environment.yml
git clone https://github.com/Augus1999/bayesian-flow-network-for-chemistry.git .envs/ChemBFN
git -C .envs/ChemBFN checkout --detach 583dc00588cfebf40889974a63fc168ef2c9514a
bash molbo/gen/bfn/positive_control.sh
bash molbo/gen/gflownet/submit_full.sh
```

脚本默认选择本次实验用的 Slurm 分区。离线权重与评分文件可放入 `B_UPLOAD_DIR`，提交时会校验。仅准备 BO 评分环境时，执行 `bash molbo/gen/gflownet/submit_full.sh --preflight-only`。环境修复和两项评分测试会记录在 `env-records/`。归档的 BFN 自训入口为 [train_reference.sbatch](../../molbo/gen/bfn/train_reference.sbatch)，需事先提供结构数据 `data/zinc250k.smi`。

重算固定池比较时，将归档的三个 `seed*/pool.smi` 和对应的 `pool.json` 放在 `B_RUN_DIR` 下，核对 [pool_metadata](pool_metadata) 中的 SHA-256，再运行以下命令。若要生成独立的新池，另设空输出目录并加 `--generate`；不同设备或 PyTorch 版本可能生成不同的分子。

```bash
export B_RUN_DIR="$PWD/runs/B_chembfn_bo"
export ORACLE_DIR="$PWD/oracle"
export GEN_PYTHON="$PWD/.envs/bys-e3/bin/python"
export BO_PYTHON="$PWD/.envs/gfn-tdc041/bin/python"
bash molbo/gen/bfn/run_all.sh
```
