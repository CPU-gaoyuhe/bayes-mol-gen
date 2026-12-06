# ChemBFN + BO

[逐种子最高分](best_by_budget.csv) 取自 [paired.csv](paired.csv) 的 `best_ei` 列，保留源表精度。每个任务、每个种子对应一条搜索轨迹，六个预算取自同一条轨迹的前缀。后续与 VAE + BO 对齐时使用这张表。

作者的 `zinc15_40m.pt` 为每个种子生成 1536 个候选，每个分子使用 100 个采样步。严格解码并去重后，种子 1000、1001、1002 的候选池依次有 1455、1460、1466 个分子。两种选点策略共享前 10 个已评分分子，这 10 次调用计入预算。BO 使用半径 2、2048 位 Morgan 指纹、Tanimoto 核高斯过程与期望改进（EI）。

| 文件 | 用途 |
|---|---|
| [paired.csv](paired.csv)、[summary.csv](summary.csv) | EI 与随机选点在同一池内的逐种子结果及三个种子的汇总。`delta_best` 为 EI 最高分减随机最高分。`auc` 为前 B 次调用的历史最高分算术平均。 |
| [变化点数据](bo_random_changes.csv)、[轨迹图 PDF](bo_vs_random.pdf) | 重建两种策略的历史最高分曲线。图中各预算共享初始观测。 |
| [comparison.json](comparison.json)、[候选池记录](pool_metadata/) | 核对评分器文件指纹、软件版本、采集参数、权重及每个候选池的来源。 |
| [服务器生成检查](chembfn_server.csv) | 作者权重阳性对照为 93/100 个有效分子，自训参考为 2/100。两项均使用 1000 个采样步，单独记录生成有效性。 |

![ChemBFN 池内 EI 与随机选点的历史最高分和配对差值](bo_vs_random.png)

[实验 B 数据入口与复现命令](../README.md)
