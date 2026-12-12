# 交付件：终稿 docx + 答辩 PPT

本目录是**对外交付的唯一入口**。正文稿与答辩 PPT 都放这里，不再散落在仓库根或 `deliver/` 其他子目录。

## 内容

| 文件 | 说明 | 大小 | sha256 |
|---|---|---:|---|
| `贝叶斯小分子生成实验报告_修订_20261210.docx` | 课程研究报告正文终稿：334 段 / 13 表 / 6 图 / 27 条参考文献 | 1378087 B | `a3853e344eeeb26984f9108b2570cac5226cee7633a06f6b3ccd812ffbd3eeb6` |

**PPT 待补**：`slides/` 目前只有 `.gitkeep`，PPT 席首版计划 12/17。交付后放同目录，命名 `贝叶斯小分子生成实验报告_答辩_<日期>.pptx`。
（仓库根下 `ISM3312_医药人工智能研讨课ver1.0.3.pptx` 等是课程**另一份**文献精读作业，与本报告无关，不并入本目录。）

## 打开前须知（三条，都会改到文档）

1. **目录页码是旧值**。正文经历过段落增删（356 → 334 段）、表间距调整与符号表改造（原 20 条「符号　中文　英文」段落已合并为三线表，全文表数 12 → 13）。只对目录右键「更新域 → **只更新页码**」，**不要**选「更新整个目录」——那会覆盖已手工修正的两处标题（1.4 节、1.5 节）。
2. **正文引文是 Word 原生 CITATION 域**（10 个域覆盖 27 条源，ISO 690 数字制，源库 27 条）。正常打开不会变；一旦点「更新引文与书目」，Word 会按样式重排编号并覆盖现有缓存文本。交付前不要在 Word 里点它。
3. **图 5-2 是全库唯一位图源**（`deliver/figs/trend_best_so_far.png`），其余 5 张图均为矢量。图注只有中文，英文图题已于 2026-12-12 从正文移除。

## 数字来源（正文任一数字可回溯）

| 内容 | 文件 |
|---|---|
| 主矩阵 60 格（4 方法 × 5 oracle × 2 关键预算 × 6 方法对） | `deliver/stats/stats_main.csv` |
| 预算扫描族 90 格（A8，B = 20/50/200） | `deliver/stats/stats_sweep.csv` |
| WP2 40 格（校准 UCB 主族 + 对照随机副族） | `deliver/stats/stats_wp2.csv` |
| B = 1000 描述性 200 格（A6，无 p 值） | `deliver/stats/trend_b1000.csv` |
| 在线生成确认 90 run（DRD2，E2） | `deliver/ppo/records_online/records.csv` |
| 图件源 | `deliver/figs/`、`deliver/wp2/fig/` |

再生成：`python -m molbo.stats --runs runs --out deliver/stats`（依赖 `runs/` 与 `pools/`，数据与池的获取见仓根 README 与 `pools/MANIFEST.sha256`）。

## 与 git 的关系

docx 是二进制产物，Word 每次保存都会重写整个包，所以本文档在 git 里**只作快照**：内容以本 README 记录的 sha256 为准，不以 `git diff` 为准。可 diff 的源文本是 `deliver/ch4_ch5_内容包_v1.md`，docx 由它加排版规则生成。
