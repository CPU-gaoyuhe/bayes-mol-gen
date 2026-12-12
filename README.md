# 贝叶斯小分子生成：信念驱动采集准则与"增益边界"

课程研究报告 + 配套代码仓库（5 人小组）。**正文终稿已交付（2026-12-12）**，硬截止 2026-12-22 00:00。

## 一句话

用统一预算协议实测"贝叶斯"在哪些区间**真正**产生增益：提出 VP-EI（方差惩罚 EI），交付一张增益—预算相图，并把 UQ 校准纳入评价。结论是增益有边界、且校准可能反而伤收益——不默认贝叶斯一定更好或一定更差。

## 交付件在哪

| 内容 | 位置 |
|---|---|
| 正文终稿 docx（334 段 / 13 表 / 6 图 / 27 条参考文献） | `deliver/final/`（含 sha256 与「打开前须知」） |
| 正文源文本（可 diff、可回溯每个数字） | `deliver/ch4_ch5_内容包_v1.md` |
| 统计表（主矩阵 / A8 预算扫描 / WP2 / B=1000 描述性） | `deliver/stats/` |
| 图件源（矢量为主） | `deliver/figs/`、`deliver/wp2/fig/`、`deliver/B/**/` |
| 候选池 + 校验清单 | `pools/` |
| 原始 run、扩展实验数据 | GitHub Release [`v1.0-data`](https://github.com/CPU-gaoyuhe/bayes-mol-gen/releases/tag/v1.0-data)（不入 git） |

## 目录

```
molbo/         核心包（contracts.py 为只读契约，组长独占）
configs/       实验配置（yaml，每人只管自己的）
scripts/       入口脚本（run_all / run_matrix / plot_trend / build_pool …）
docs/          方案、分工、交接、预注册修正案、历次裁定 —— 以仓库内版本为准
deliver/       交付产物：统计表、图、内容包、终稿 docx 快照、B 席与 A 席归档
report/        正文图件落位（Word 席写域）
slides/        PPT 交付（PPT 席写域）
pools/         候选池 5 个 parquet + MANIFEST.sha256 —— 体积小，已入库
runs/ runs_incoming/ ckpt/ data/   运行产物与数据 —— **不进 git**，走 Release
```

## 快速开始

```bash
conda create -n molbo python=3.11 -y && conda activate molbo
pip install -r requirements.lock          # 版本锁定，A/B 严格照装
python -m molbo.contracts                 # 契约自检，应打印 OK
sha256sum -c pools/MANIFEST.sha256        # 池校验，5 行全 OK
```

从 `runs/` 重建统计表（不重跑实验）：

```bash
python -m molbo.stats --runs runs --out deliver/stats
```

端到端重跑（会真实跑 200 个正式 run，耗时长）：

```bash
bash scripts/run_all.sh                   # 需 pools/ 齐备与足够算力
```

## 数据策略

- **候选池已入库**：`pools/pool50k_<oracle>.parquet` 五个（drd2 / qed / jnk3 / gsk3b / logp_sa），共 7.4 MiB，每池 50 000 分子。`pools/MANIFEST.sha256` 的 sha256 与 200 个正式 run 的 `manifest.pool_sha256` 逐一相同。
- **池只由组长构建**，其余席只下载校验、不许重建：重建后字节不同即哈希不同 → 配对作废。
- **`runs/`（1207 个 run 目录，51 MB）与 `runs_incoming/` 不入 git**，随 `v1.0-data` Release 两包 `tar.gz` 分发；仓库为 private，下载走 API asset 端点 + token。包内 1207 个目录中 1200 个三件套齐全，7 个只有 `manifest.json`（早期落盘不齐），不参与任何统计。
- **环境号必须分列**：E1 / E2 / E3 各自出结果，不得混成一次运行；附表逐表标注。

## 结论基调（数字均在 `deliver/stats/` 可复算）

- 主矩阵 60 格：Holm 显著 **28** / 不显著 **29** / **不可检验 3**（JNK3 在 B=500 三支末步 best 逐位相同，差值恒零，不写"不显著"）。
- 三条贝叶斯准则彼此**不可区分**：主族 30 格 + A8 预算扫描族 42 格共 **72 格 0 拒绝**。
- 增益**按任务分型**，不是一句"池上限饱和"：触顶型（DRD2 / GSK3β）、500 步窗口型（JNK3）、增益受限型（QED 相对随机差 ≤0.003）。
- **UQ 校准不是万灵药**：主族 10 格中 4 格显著，方向**全部是"校准更差"**；机制是等渗校准把分数压成 21 个互异值（最大同分块 92 行），破坏 top-K 头部排序分辨率。
- **B=1000 是 A6 事后描述性扩展**，不进检验族、不配 p 值：random 未追上 BO，但不得写"显著"。

## 纪律

- `molbo/contracts.py` **冻结**（改动需组长批准）；`molbo/loop.py`、`acq.py`、`stats.py`、`oracle.py`、`_compat.py`、整个 `scripts/` 同属受限区。
- 统计口径唯一权威是 **A7**（`protocol_revision=A7`、`tie_policy=seeded`、`tie_seed=seed`）。`*_legacy_tie_row_order/` 与一切 `superseded: tie_row_order` 结果**禁引**——旧实现在同分时按行序破平，是伪影。
- 三条必须在正文披露：Holm–Bonferroni 为**自加**校正（非课程要求）；`P(Δ>0)` 是配对 bootstrap 的**频率量**，不是后验概率；BFN 的"Bayesian"指**分布参数**后验，不是权重后验。

## 席位

| 席位 | 角色 |
|---|---|
| 1 | 组长：主方法（VP-EI / 池化框架）、统计与相图、汇报人 |
| 2 | Word：体例工程师（目录、图号、GB/T 7714、查重） |
| 3 | PPT：母版、矢量重绘、计时 |
| 4 | 实验 A：PPO-latent 基线、WP2 校准-收益、在线生成确认 |
| 5 | 实验 B：2D BFN 骨干对照、GFlowNet 外部基线 |

## 预注册与事后修正

正文表 5-2 列全 A1–A8 共 8 项修正及其处置。要点：A5 披露外部基线缺席（ChemBFN 已补做描述性对照、GFlowNet 仅归档 B=1000 终点）；A6 补录 B=1000 但**不进检验族**；A7 改破平规则并全量重跑；A8 把 B=20/50/200 事后纳入分析族（数据先于分析存在，独立 Holm，m=15，不与主族合并）。
