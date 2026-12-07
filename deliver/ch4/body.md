<!-- 由 deliver/ch4_ch5_内容包_v1.md 机械拆分生成；数字与结论的增删一律回内容包改，不在本文件改。正文自二级标题起，章号/图号/表号由 Word 席用域生成。 -->

## 4.1 问题形式化与池化协议

设分子候选池 $\mathcal{X}=\{x_1,\dots,x_N\}$（$N=50\,000$），oracle 为 $f:\mathcal{X}\to\mathbb{R}$，
序贯优化在 $B$ 步内选取 $\{x^{(1)},\dots,x^{(B)}\}$ 使 $\max_{t\le B} f(x^{(t)})$ 尽可能大。
每步观测 $y^{(t)}=f(x^{(t)})$，并以 $\mathcal{D}_t=\{(x^{(i)},y^{(i)})\}_{i\le t}$ 更新代理模型。

**池化（pooled / offline BO）**：候选池一次性生成并**全量预打分**，方法只做「从固定池中序贯挑选」。
这样做的代价是放弃了生成器在环内更新（这是答辩必问，见 §5.6 局限），
收益是把「生成」与「决策」解耦，使配对强度最大化、单次 run 成本降至可忽略，从而能在
4 方法 × 5 oracle × 10 seed × 6 预算的完全交叉上做**配对检验**。

配对五要素（缺一即该 run 配对作废）：同一 oracle 的全部 run 共用同一 `pool_sha256`
（每个 oracle 唯一，5 组 × 40 run）；同 seed 同初始设计（`initial_design` 只依赖 seed）；
同核函数（Tanimoto + Matérn 5/2）；同 oracle 与 RDKit 版本；seed 落在合法区间。
**配对键为 `(oracle, seed, budget)` 的全等断言，不做 inner join**——inner join 会静默丢掉一侧失败 run，
把「方法失效」伪装成「样本量减少」。

## 4.2 三条采集准则

代理模型为 GP，核为 Tanimoto 相似度上的 Matérn 5/2（Amendment A1：原方案的 RBF 核在指纹空间上不适用，
因为 Tanimoto 度量已把分子表示为归一化二值向量，RBF 的欧氏距离假设与之冲突）。

- **EI**：标准改进期望（GP 后验均值 $\mu$、标准差 $\sigma$ 与当前最优 $f^\ast$ 计算），不叠加上下文项。精确形式（最大化口径，`molbo/acq.py:44-50`）：$z=(\mu-f^\ast-\xi)/\sigma$，$\mathrm{EI}=(\mu-f^\ast-\xi)\,\Phi(z)+\sigma\,\varphi(z)$，取 $\max(\cdot,0)$；探索余量 $\xi=0.01$ 固定不调（`molbo/acq.py:19`）。$\sigma=0$ 的候选退化为确定性改进 $\max(\mu-f^\ast-\xi,0)$，**不得**沿用 $\sigma\varphi(0)$ 项（否则 $\sigma=0$ 的候选被虚抬）。
- **UCB**：$\alpha_{\mathrm{UCB}}(x)=\mu(x)+\beta\,\sigma(x)$，**主矩阵 $\beta=2.0$**（`molbo/acq.py:58` 默认值；`scripts/run_matrix.py:203` 的 `--beta` 默认 2.0，`scripts/run_all.sh:43` 的调用未覆盖它，故 200 个正式 run 一律 $\beta=2.0$）。
  > ⚠ 第 5 章主矩阵的 $\beta=2.0$ 与 §4.4（WP2）的 $\beta=1.0$（`configs/A_wp2.yaml:44`）是**两套设定**，不可混同、不可互相引用。
- **VP-EI（本文贡献 C1）**：$\alpha(x)=\mathrm{EI}(x)-\lambda\,\hat\sigma(x)\cdot\operatorname{std}\{\mathrm{EI}(x')\}_{x'\in\mathcal{X}}$，
  其中 $\hat\sigma(x)=\sigma(x)/\operatorname{std}\{\sigma(x')\}_{x'\in\mathcal{X}}$
  是**候选集内归一化**后的不确定度（实现 `molbo/acq.py:87-97`）。

  > 第二个因子 $\operatorname{std}\{\mathrm{EI}\}$ 同样不是装饰：EI 的绝对量级随 oracle 变化（JNK3 ≈1e-3、QED ≈1e-1），若只减单位化的 $\hat\sigma$，$\lambda=0.1$ 时惩罚项比 EI 大两个数量级，argmax 退化为 argmin $\sigma$——实测 $\lambda\in\{0.1,0.5,1.0\}$ 三档**逐位同解**（`docs/决策_VP-EI惩罚尺度_v1.md`；代码注释 `molbo/acq.py:90-93`）。乘上 $\operatorname{std}\{\mathrm{EI}\}$ 后，$\lambda$ 的含义严格变为「惩罚强度占本步 EI 波动的比例」，才可跨 oracle 讨论同一个 $\lambda$。

  > 归一化不是装饰：$\sigma$ 的量纲随 oracle 的后验尺度而变，不归一化则 $\lambda$ 无法跨 oracle 迁移，
  > 「同一个 λ」这句话就没有意义。这一条是 VP-EI 能被公平评测的前提，须在正文显式写出。

  $\lambda=0.1$（`configs/vp_ei_lambda.json`），**在 JNK3 上用预跑 seed 0–4 选定，在其余 4 个 oracle 上测**
  ——调参不泄漏进主表。预跑 seed 与正式 seed 1000–1009 永不重叠。

**VP-EI 的预声明处置（必须照报）**：λ=0.1 在 JNK3 + seed 0–4 + B=500 上选出（0.592 vs EI 0.548，Δ=+0.044），
但正式 n=10 主表中 `ei − vp_ei` 的 10 格全部不显著。按预注册 §7 的预声明分支：**照报、不删列、
不改选更差的 λ**。可写结论：n=5 调参得到的 +0.044 在 n=10 配对检验下不成立；
方差惩罚机制在 500 步预算内未转化为稳定的终点收益（详见 §5.3）。

## 4.3 统计推断协议

| 项 | 口径 | 来源 |
|---|---|---|
| 配对检验 | 双侧 Wilcoxon signed-rank，n=10，`zero_method="wilcox"` | `docs/预注册_统计分析_v1.md` |
| 最小可达 p | $2/2^{10}\approx0.001953$（n=10 的数学下界，**不是精确相等**） | 同上 |
| 区间 | bootstrap 10 000 次，百分位 95% CI | 同上 |
| 主报量 | 配对差值 Δ（中位数）、95% CI、`P(Δ>0)` | 同上 |
| 多重比较 | Holm–Bonferroni；族 = 5 oracle × 2 关键预算 = **m=10**；跨方法对不合并校正（预注册 D4） | 同上 |
| 报告纪律 | 5 个 oracle 全报；`status=failed` 的 run 保留进表；不「跑完看谁显著再定主检验」 | `docs/方案_定稿_v1.0.md` §4.4 |

**为什么必须 n=10（这是修 bug，不是加码）**：n=5 时双侧 Wilcoxon 的最小可达 p 为 $2/2^5=0.0625$，
数学上永远无法得到 p<0.05，此时「做了 Wilcoxon」是装饰性统计。n=10 才使检验有分辨力（0.00195）。

**零差值的处置**：Holm 族内出现「差值恒为 0」的格（JNK3 @ B=500，三支 BO 逐位相同），
代码记 `note="all_zero"` 并令 `p_wilcoxon=None`、`p_holm=NaN`，**不伪造 p 值**。
此类格在表中标注「不可检验（差值恒零）」，其 `p_pos`（CSV 中为 0.0）同样不可解释。

## 4.4 校准—收益评测框架（WP2）

WP2 问的是一个**与 BO 主矩阵独立**的问题：不确定度**校准得好**，是否转化为**决策收益**？
两者若脱钩，「校准优 ≠ 收益大」本身就是增益边界在评估层的第二条证据（方案 §5.3 预声明）。

- 数据：TDC 三端点 BBB_Martins（分类）、hERG（分类）、Caco2_Wang（回归）。
  **各数据集内部做校准与选点，真值不与 5 万分子池求交**（v1.1 修正）。
- 划分：scaffold split，划分文件由组长统一下发（`configs/splits/`，`index_base=0`，禁跨分区 InChIKey 泄漏）。
  **不自行随机划分**——随机划分会让校准集与测试集共享骨架，校准指标虚高。
- UQ：5 成员深度集成；分类端点的校准量为概率校准（等渗回归），回归端点用保形（conformal，$\alpha=0.1$）。
- 四种选点：① `random`；② `mu_top`（纯利用）；③ `ucb`（$\mu+\beta\sigma$，$\beta=1.0$，取自 `configs/A_wp2.yaml:44`；**与第 5 章主矩阵的 $\beta=2.0$ 不同**）；
  ④ `calibrated_ucb`（$\sigma$ 换成校准后的宽度再代入）。

  > `calibrated_ucb` 的排序分是 $\mu+\beta\,\sigma_{\mathrm{cal}}$（`molbo/wp2/selectors.py:95`）。
  > 分类端点上 $\sigma_{\mathrm{cal}}$ 由**等渗校准后的概率** $p$ 经伯努利方差给出，
  > 即 $\sigma_{\mathrm{cal}}=\sqrt{p(1-p)}$（`molbo/wp2/run_pilot.py:204`）。

- 指标：`hit_rate@K`（K ∈ {10, 25, 50, 100}，以**超额命中率** `excess = hit_rate − base_rate` 报告）、
  富集因子 EF、AURC（**风险量，越小越好**；表中为 excess AURC，即相对基线的风险增量）。

  > 精确定义（`molbo/wp2/metrics.py:93-130`）：覆盖率 $c_i=i/n$，风险 $\mathrm{risk}(c_i)=1-\frac{1}{i}\sum_{j\le i}h_{(j)}$，$\mathrm{AURC}=\frac{1}{n}\sum_{i}\mathrm{risk}(c_i)$（对离散覆盖率点取均值，**不是**梯形积分）；$\mathrm{AURC}_{\mathrm{random}}=1-\bar h$（$ar h$ 为基率），$\mathrm{excess}=\mathrm{AURC}-\mathrm{AURC}_{\mathrm{random}}$，**负值表示优于随机**。
- 主族：`calibrated_ucb` vs `ucb`，2 端点 × 4 个 K + 2 个 AURC = **m=10**，Holm 校正。
- 公平性：同池、同 K、同 β；四种选点全部走同一破平规则（Amendment A7，`tie_seed=seed`）。

> **A7 为何是方法学问题而非实现细节**：`np.argsort` 在平局时按行序决定先后。
> 若某端点校准后的分数只有 21 个互异取值、最大同分块 92 行，则 `K=10` 的「top-10」实际是
> **按行序取前 10 行**，与模型打分几乎无关。本文统一用 seed 派生的随机序破平，
> 并把 `tie_policy/tie_seed/protocol_revision` 写进 `config_sha` 与 manifest，
> 使「换过口径的 run」在配置层面即可判别（详见 `docs/预注册_Amendment_A7_平局规则.md`）。

---
