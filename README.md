# 贝叶斯小分子生成：信念驱动采集准则与"增益边界"

课程报告 + 配套代码仓库（5 人小组）。截止 **2026-12-22 00:00**（= 12 月 21 日 24:00，不接受迟交、不接受事后修改）。

## 一句话

用统一预算协议实测"贝叶斯"在哪些区间**真正**产生增益：提出 VP-EI（方差惩罚 EI），交付一张增益—预算相图，并把 UQ 校准纳入评价，而不是默认贝叶斯一定更好或一定更差。

## 目录

```
molbo/         核心包（contracts.py 为只读契约，组长独占）
configs/       实验配置（yaml，每人只管自己的）
scripts/       入口脚本（run_bo / collect_stats / make_figs）
docs/          方案、分工、交接、推送指引 —— 以仓库内版本为准
report/        Word 交付（按章，docx 由 Word 席生成，正文 md 在此）
slides/        PPT 交付
runs/  pools/  ckpt/   运行产物与数据 —— **不进 git**
```

## 席位

| 席位 | 角色 |
|---|---|
| 1 | 组长：主方法（VP-EI / 池化框架 / VAE）、统计与相图、汇报人 |
| 2 | Word：体例工程师（目录、图号、GB/T 7714、查重） |
| 3 | PPT：母版、矢量重绘、计时 |
| 4 | 实验 A：PPO-latent 基线、WP2 校准-收益 |
| 5 | 实验 B：2D BFN 骨干对照、GFlowNet 外部基线 |

## 数据策略（重要）

**git 只放代码与文档。** 候选池、checkpoint、runs 走共享网盘，靠 `MANIFEST.sha256` + manifest 里的 `env_id` 保证可比性。理由见 `docs/分工与交付接口_v2.md` §3：

- 候选池**只由组长构建**，A/B 只下载校验，不许重建（重建必哈希不同 → 配对作废）；
- 三台机器各自出结果，附录必须注明环境号 E1/E2/E3，不得混成一次运行。

## 快速开始

```bash
conda create -n molbo python=3.10 -y && conda activate molbo
pip install -r requirements.lock        # 由组长产出，A/B 严格照装
python -m molbo.contracts               # 契约自检，应打印 OK
```

## 当前状态

- [x] 方案定稿 v1.0、分工与交付接口 v2、五席交接提示词（见 `docs/`）
- [ ] `molbo/contracts.py` 冻结（12/06）
- [ ] `requirements.lock` + `env.txt`（12/06）
- [ ] 候选池 `pools_v1.tar.zst` + `MANIFEST.sha256`（12/07）
- [ ] 列主矩阵 → 相图（12/12–14）
