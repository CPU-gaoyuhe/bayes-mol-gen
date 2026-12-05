# 实验 A 首批交付 · 2026-12-05

依据组长答复，版本 9ab52d44310137c32c672f1b3c1ef555fd433b99。[原文](../../docs/A-数据需求答复_v1.md)

## WP2 标签清点

三份数据均从 PyTDC 官方元数据指定的 Harvard Dataverse 文件下载，按原始顺序解析 Drug_ID、Drug、Y，以 0 起始的数据行号和 RDKit 2026.09.3 InChIKey 建立对应。直接下载未调用 PyTDC，tdc.__version__ 不适用。保留重复行和原始 Y；单位或阈值未核定时不转换。计数只涉及原始数据质量。[TDC 文件映射](https://github.com/mims-harvard/TDC/blob/main/tdc/metadata.py)

| 端点 | 文件 ID | 原始行 | 不同原始 SMILES | 不同 InChIKey | 同键不同标签组 | 标签 |
|---|---:|---:|---:|---:|---:|---|
| Caco2_Wang | 4259569 | 910 | 906 | 898 | 11 | 渗透率，原值 −7.7600002 至 −3.51；保留源尺度，物理单位和命中阈值待核定 |
| BBB_Martins | 4259566 | 2,039 | 1,975 | 1,971 | 11 | BBB 穿透分类，0/1 各 479/1,560 行 |
| hERG | 4259588 | 655 | 648 | 644 | 3 | 0 非阻断 204 行，1 阻断 451 行；收益方向须按任务指定 |

缺失标签、无法生成 InChIKey 均为 0。原始 SMILES 的唯一数量与公开规模对应。回归同键异值可能是重复测量；保留差异供核对。清点不改变数据行序。

**交付状态。** 三端点的 train / calib / test 数、跨区结构与 scaffold 重叠、test 可评价 N、K=10/25/50/100 四档均待组长划分。本次 checkout 未含三份指定 JSON。只在各端点 test 内评价；5 万 BO 池不参与 WP2。收到划分和校验值后先验哈希，再核索引基准及对应的原始/去重版本、InChIKey、覆盖与排他性。若同键跨区或索引不符，回传具体行号，由组长处理。另需在收益分析前明确命中方向、Caco2 阈值及重复测量的计数单位。

本机 data/tdc/ 保存原始 .tab、逐行映射 *_rows.tsv 和 MANIFEST.sha256。可共享摘要在[标签清点.tsv](标签清点.tsv)，复核入口为[inventory.py](inventory.py)。本机解释器为旧工程 molbo03/.venv/Scripts/python.exe。

## PPO 在线生成比较定义

PPO-latent 使用冻结 VAE 自由解码，以标量 oracle 奖励更新策略。PPO 覆盖 DRD2、JNK3、GSK3β，正式 seeds 1000–1009，按 oracle 调用数取 B=100、500，共 60 个 PPO 预算截点。预跑仅用 0–4。在线表比较 LSBO-EI-online、VP-EI-online、Random-online，DRD2 明确每轮解码 2,000 个候选。答复 §2.3 的对照明确到 DRD2，§2.4 规定 PPO 跑三个 oracle；另两个端点同规格在线对照的覆盖及供数人尚待确认。PPO 不进入池化主表及其 Holm 族。PPO 优化策略的对数概率，可直接使用评分器返回的数值奖励。

**运行前接口差项。** 请组长指定在线 run 的 pool_sha256 填写约定（现行 RunRecord 要求非空）、初始观测、无效/重复/缓存调用的计费和跨方法统一条件。在线实验不能用旧固定池的哈希占位。30–45 GPU·h 为计划上限，若按答复降到 5 seeds 则显式标 reduced，单列描述。12/09 闸门是一个预跑 seed 端到端及在线表 pilot。

**既有资产索引（本机共享工作区相对路径）。** 权重在 molbo03/data/vae/epoch-3.pt，实测 SHA-256 为 40af51e72ff5cfc3c3d9f9df856ca7f2783eefd9c2802dc15809156130488f8b。旧 DRD2 80 条轨迹在 molbo03/runs/drd2/，600 个离线标签在 molbo03/data/restricted/drd2/labels.csv，60 个校准快照在 molbo03/results/wp2/。旧数据仅作 pilot；跨机器实际取件需要共享路径或数据包。
