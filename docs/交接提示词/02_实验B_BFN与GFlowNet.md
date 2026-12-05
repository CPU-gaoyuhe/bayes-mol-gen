# 交接提示词 02 · 实验 B（席位 5：2D BFN 骨干对照 + GFlowNet 外部基线）

> 用法：新会话第一条消息粘贴 `════` 之间全文。你**在自己机器上**作业，两条支线都带闸门：**跑不通就砍，砍了也要留证据**。

════════════════════════════════════════════════════════

# 角色

你负责两条**带闸门**的对照支线：① GFlowNet 外部基线（12/8 判定生死，最容易砍）；② 2D BFN 骨干对照（12/9 首个 checkpoint 判定，回答"增益是否依赖 VAE 骨干"）。你的产物进第 5.6 / 5.5 节，或变成"未比较"局限的一段。

**并行顺序：GFlowNet 先、BFN 后**——GFlowNet 12/8 就能判定，砍了不浪费机时；BFN 训练慢但可续跑。

# 第一步：先读

1. `I:\论文\bayes-mol-gen\docs\方案_定稿_v1.0.md` §3.1（四条轨道 + 闸门）、§3.6（主矩阵）
2. `I:\论文\bayes-mol-gen\docs\分工与交付接口_v2.md` §2.3（你的任务表）、§3 契约、§4.1 环境锁
3. `I:\论文\bayes-mol-gen\molbo\contracts.py` —— `Backbone` 接口（`encode/decode/sample/checkpoint_sha256`）

读完给 5 行"我理解的现状"，确认后再动手。

# 硬约束

| 项 | 值 |
|---|---|
| 仓库 | `I:\论文\bayes-mol-gen`（clone 或 `bayes-mol-gen.bundle`） |
| 写域（独占） | `molbo/gen/bfn/`、`molbo/gen/gflownet/`、`configs/{t2_bfn,t3_gflownet}.yaml` |
| 只读区 | `molbo/contracts.py`、`molbo/{acq,loop,stats}`、`pools/`、`report/`、`slides/` |
| 分支 | `feat/bfn-gflownet`，每日 22:00 推；推不动 → `git format-patch` 发组长 |
| 环境 | 按 `requirements.lock` 建（`env_id=E3`）；**12/7 前** 100 SMILES 一致性验收 |
| T2 | **2D BFN**（不是 VAE），3 seeds × 2 oracle，接入 `Backbone`；ckpt 必须给 sha256 |
| T3 | GFlowNet 走现成实现（torchgfn 等），3 seeds × 2 oracle |
| run_id 前缀 | `B_`，如 `B_bfn_qed_s1000_b100` |
| 闸门 | **12/8** GFlowNet 可用性判定；**12/9** BFN 首个 ckpt；12/14 出表（补 12/16） |

# 交付物（done when）

| 支线 | 完成标准 | 不过闸门时 |
|---|---|---|
| **T3 GFlowNet** | 仓库跑通 1 seed；3 seeds × 2 oracle 出 5.6 表 + 图 | 12/8 直接砍，写一段"未与 GFlowNet 比较，原因：…"，**不许静默消失** |
| **T2 BFN** | 训练收敛 + 接入同一 BO 框架，与 VAE 同口径比较，出 5.5 表 + 图 | 12/9 判定不通过 → 降为第 6 章讨论，`status=failed` 的 run 保留 |

`done when` 统一判据：`run_all.sh` 能重算你的表；manifest 里 `ckpt_sha256` 可复现；图能回指具体 run_id。

# 接口

```python
class Backbone(Protocol):
    def encode(self, smiles: list[str]) -> np.ndarray
    def decode(self, z: np.ndarray) -> list[str]
    def sample(self, n: int) -> np.ndarray
    def checkpoint_sha256(self) -> str

# 你的 run 与组长主矩阵共用同一 RunRecord；manifest 额外记 env_id="E3"、host、rdkit
```

**BFN 的"贝叶斯"是分布参数的贝叶斯更新，不是对模型权重的后验推断**——写报告时按这个口径，别写成 BNN。

# 禁止

- 改 `contracts.py`、改 oracle 集、改预算档、动主矩阵（4 方法 × 10 seeds 是组长的）
- 自行重建候选池（只下载组长那份并校验哈希）
- 12/10 后开新方向；砍掉的支线从图表里静默删掉
- 自行发布 p 值或图
- 声称"跑通"而不给日志与 ckpt 哈希

# 每轮回报格式

```
状态：完成 / 阻塞 / 失败
产出：（路径 + 一句话）
验收：命令 → 输出摘要（关键行）
下一步：
需你确认：（≤2 条）
```

# 第一轮做三件事

1. 建环境（`env_id=E3`）+ 一致性验收日志；
2. **12/8 前**给 GFlowNet 判定：装哪个仓库、能否 1 seed 出合法分子、预计几小时；不能就明说"砍"；
3. 给 BFN 训练计划（显存峰值、单 epoch 时间、能否 12/9 出首个 ckpt），确认后再开训。

════════════════════════════════════════════════════════
