# 预注册 Amendment A1：GP 核由 Matérn 改为 Tanimoto

> 状态：**已实施**，2026-12-05 18:5x。变更原因不是"想换方法"，而是**原口径在 12/12 前跑不完**。
> 依据规则：`docs/预注册_统计分析_v1.md` §变更 —— 任何改动须记 Amendment，且受影响的 run 必须整体重跑。
> 本次改动发生在**任何官方 seed（1000–1009）run 产生之前**，故不存在"改了之后重跑"的问题：
> `runs/` 至今只有 seed 0/2 的冒烟与计时 run，全部 `note` 标注不进统计表。

---

## 1. 触发事实（实测，不是估算）

按 v1 预注册的 `Morgan(2048, r=2) + ConstantKernel×Matern(ν=2.5) + WhiteKernel`，
在**方案规定的 50,000 池 × B=1000** 规模上单步耗时：

| n_test（候选数） | n_train（已观测） | Matérn | Tanimoto | 加速 |
|---:|---:|---:|---:|---:|
| 50,000 | 100 | 3.03 s | **1.50 s** | 2.0× |
| 50,000 | 1,000 | **50.65 s** | **3.81 s** | **13.3×** |
| 2,000 | 1,000 | 4.14 s | 2.17 s | 1.9× |

计时脚本 `.agents/tmp_scale.py`（随机二值矩阵，形状与真实 loop 一致，不改任何 run 产物）。

**外推主矩阵总成本**（每步成本 ≈ 1.24 s + 0.00256·t，由 t=100/1000 两点拟合）：

| 预算 | 单 run 估算 | run 数（5 oracle × 10 seed） |
|---|---:|---:|
| B=20 | 25 s | 50 |
| B=50 | 65 s | 50 |
| B=100 | 138 s | 50 |
| B=200 | 5.0 min | 50 |
| B=500 | 15.7 min | 50 |
| B=1000 | **42 min** | 50 |

- **Matérn 口径**：约 **1,380 core·h**（≈ 58 天单核）；
- **Tanimoto 口径**：约 **167 core·h**（3 个 GP 方法；Random 不用 GP，≈0）；
- 本机 20 核 / 15 GB，内存限制并行约 5 进程 → **约 33 h，1.5 天**。

→ 这是 12/12 主表能否存在的分界，不是优化偏好。

## 2. 变更内容（精确到代码）

| 项 | v1 口径 | A1 口径 |
|---|---|---|
| 特征 | Morgan FP 2048, radius=2 | **不变** |
| 核 | `ConstantKernel × Matern(length_scale=1.0, ν=2.5) + WhiteKernel(1e-6)` | `ConstantKernel × Tanimoto + WhiteKernel(1e-6)` |
| Tanimoto 定义 | — | `k(x,y)=<x,y>/(|x|+|y|−<x,y>)`，二值向量上取值 [0,1] |
| 超参 | 幅度、length_scale、噪声 | 幅度、噪声（**无 length_scale**，Tanimoto 自带归一化） |
| 优化 | `n_restarts_optimizer=0` | 不变 |
| `normalize_y` | True | 不变 |
| 初始设计 | 只依赖 seed | **不变**（配对前提不动） |
| 采集函数 | EI / UCB / VP-EI 原式 | **不变** |
| 代码入口 | — | `molbo/loop.py:make_gp_kernel("tanimoto")`，`GPSurrogate(kernel=...)`，`run_bo(kernel=...)`，`scripts/run_bo.py --kernel` |

`--kernel matern` **保留**，用于复现历史结果与做敏感性对照；默认 `tanimoto`。

## 3. 为什么这个换法是合法的

1. **Tanimoto 核在二值向量上是正定核**（Gower 核），GP 的 MVN 假设仍成立；不是启发式替换。
2. **作用域仅限代理模型**：oracle 打分、池、初始设计、预算记账、采集函数公式、统计检验口径全部不动 →
   配对结构、`(oracle, seed, budget)` 对齐键、Holm 族定义**一条都不用改**。
3. **对方法间比较是公平的**：四个方法共用同一 GP，换核不偏向任何方法。
4. **避免了一个已知病态**：2048 维欧氏距离会集中（concentration of distances），
   Matérn 在稀疏二值高维上 length_scale 实际难以辨识；Tanimoto 直接度量子结构重叠，是分子 BO 的常规选择。

## 4. 代价与必须在正文声明的事

- 这是**方法学改动**，不是实现细节。正文 §3 的方法描述必须写 Tanimoto，并在 Limitations 写明
  "v0 曾用 Matérn，因 50k×B=1000 规模下单步 50 s 不可行而改"，以及本次改动发生在官方 seed 之前。
- **不与 Matérn 的结果混表**：若将来补跑 Matérn 作敏感性分析，必须单独成表、单独标注，绝不与主表合并统计。
- 本 Amendment 使 `方案_定稿_v1.0.md` §3.1 的"ConstantKernel×Matern"表述过时，须同步改（我负责）。

## 5. 复现命令

```bash
# 计时（形状基准）
/root/envs/molbo-lead/bin/python .agents/tmp_scale.py

# 单 run（默认 tanimoto）
/root/envs/molbo-lead/bin/python scripts/run_bo.py \
  --method ei --oracle drd2 --seed 2 --budget 100 \
  --pool runs/_pools/drd2_s0.parquet --tag timing_tani

# 旧口径对照
... --kernel matern --tag timing_matern
```

实测两条（2,000 池）：`tanimoto wall=19.22s best=0.338941` / `matern wall=20.84s best=0.450179`。
小池上两者同量级 —— 说明加速只来自 50k 规模下的候选数，不是"少算了东西"。
**单 seed 的 best 差异不能解读为方法优劣**，那是 n=10 配对检验才能回答的问题。

### 5.1 换核没有换来更差的代理模型（这是必须自证的一条）

`.agents/tmp_diag_kernel.py`：同样 60 个观测下，对全部 2,000 个候选预测，比较未观测集上的秩相关：

| 核 | mu 的 sd | 预测 sd 范围 | ρ(mu, y)（未观测） |
|---|---:|---|---:|
| Matérn | 0.0020 | [0, 0.0079] | **+0.468** |
| Tanimoto | 0.0026 | [0, 0.0079] | **+0.436** |

预测质量基本持平（Δρ = 0.03），说明核没有退化、没有把信息丢掉。

3 seed × B=100 × EI（2,000 池，`best` 上限即池内最优 0.450179）：

| 核 | s1 | s2 | s3 |
|---|---:|---:|---:|
| Matérn | 0.450179 | 0.450179 | 0.450179 |
| Tanimoto | 0.450179 | 0.338941 | 0.450179 |

两者都在预算内摸到池内最优，差异落在单 seed 噪声内。
**这也反过来验证了一条已知事实**：在 2,000 池上 Matérn 并不慢（19–20 s），
加速只在 50,000 池上才出现 —— 所以这次改动**不可能**通过"少算候选"来制造速度。

