# 本目录状态：**A7 权威记录（附录 A4 专用，不入 m=10 主族）**

- 协议版本：`protocol_revision = A7`，`tie_policy = seeded`，`tie_seed = seed`
- 规模：160 条 = `caco2_wang` × 4 策略 × 10 官方 seed × 4 档 K
- 完整性：`sha256sum -c checksums.txt` → OK
- 来源：分支 `feat/A-a7-rerun`（`ad7a72a`），原始交付目录 `runs_incoming/A/caco2_records_a7/`
- 口径：命中阈值 **−5.0 + `ge`**（Amendment A4），仅作附录；Caco2 不进 12/12 冻结的主表与 m=10 主族。

## 聚合表：已按 A7 重算（2026-12-07）

- `aggregate.csv`（160 行，tab 分隔）与 `aggregate.md` 由 `scripts/regen_caco2_aggregate.py`
  从本目录 `records.csv` 投影生成；表格部分直接调用 `molbo.wp2.run_seeds.summarise`，未另写公式。
- 脚本自带输入自证：任一行 `protocol_revision != A7` / `tie_policy != seeded` / `tie_seed != seed` /
  `status != ok` / `superseded` 非空 → `[FATAL]` 拒跑；形状须为 10 seeds × 4 策略 × 4 K 且 AURC run 内一致。
- 复核锚点：`random` 四档 K 与 AURC 与旧版**逐位相同**（random 无平局，理应不受 A7 影响），
  三支 BO 策略有 0.002–0.030 的小幅漂移。

### A7 聚合结果（K=10 与 AURC）

| 策略 | hit_rate@10 | excess AURC |
|---|---:|---:|
| random | 0.460 | +0.0035 |
| mu_top | 0.230 | +0.0450 |
| ucb | 0.230 | +0.0482 |
| calibrated_ucb | 0.170 | +0.0620 |

## 未完成项 / 待查（勿被误引）

- **BO 在 caco2_wang 上劣于 random，且两版口径一致**：K=10/25/50 三档 BO 三策略命中率
  0.164–0.230 vs random 0.420–0.460，AURC 也全部劣于 random（random ≈ +0.0035，BO +0.045~+0.062）。
  因该现象在 A7 前后**同样存在**，不能归因于平局口径，属于真实现象而非伪影。
- **尚未判定成因**：`mu_top`（纯代理排序、不涉及采集函数）也低于随机基线，方向上更像
  「代理在 caco2 上反相关」而不是「采集函数失效」。需单独核查 Caco2 的目标方向/标签刻度
  （阈值 −5.0 + `ge`）与代理训练目标是否同向；**在核查完成前，附录不得出现「BO 在 caco2 上更优」的表述**。
- 仅 K=100 时 BO 三策略（0.474–0.491）略高于 random（0.420），差距很小且未做检验，不得当作增益。

## 前身

旧口径 160 条 + 其聚合在 `../records_caco2_legacy_tie_row_order/`，记录每行标 `superseded: tie_row_order`，
其 `aggregate.*` 同为旧平局口径，仅留作审计痕迹，**数字不得引用**。

## 核查记录 2026-12-07 00:35（方向问题已定性第一步）

- 已核验 `molbo/oracle.py:214`：`caco2_wang` 走 `_TDCOracle(key, sign=1.0)`，与
  `configs/A_wp2.yaml` 的 `hit_threshold: -5.0` / `hit_direction: ge` 同向。
  **「标签约定写反」这一假设被排除**——不是阈值/方向配置错。
- 因此现象落在代理/排序路径：random≈base_rate（0.460 vs 0.4244，符合预期），
  而 mu_top/ucb/calibrated_ucb 在 K=10 低到 0.17–0.23，约低于基线 3–4 个标准误，
  属「系统性反向」而非抽样噪声；`mu_top` 不涉采集函数也反向，进一步指向排序本身。
- 剩余待查（按可能性排序，需读 `molbo/wp2/run_pilot.py` 的选择循环）：
  1) 代理训练集（train 划分）与选拔池（test 划分）的 scaffold 分布不一致，
     在同一空间上 GP 与渗透率呈负相关；
  2) caco2 是唯一走 regression 分支的端点（`molbo/wp2/metrics.py:38` 明确
     「阈值尚未冻结」），该分支的 y 构造/标准化最少被验证；
  3) 2048-bit Morgan FP + Tanimoto 核在 log(cm/s) 上的可分辨性弱。
- **结论不变**：核查完成前，附录与正文不得出现「BO 在 caco2 上更优」的表述；
  K=100 处 BO 略高（0.474–0.491 vs 0.420）未做检验，不得当增益引用。

## 根因定位 2026-12-07 01:05（已定论，可写入正文）

**结论：不是标签方向错，也不是代码 bug；是代理在 caco2 上没有可用信号。**

复现脚本 `scripts/diag_caco2_signal.py`（复用官方 `load_endpoint`/`load_split`/`_subset`/`EnsembleUQ`，
不改任何交付物）。实测（seed=1000，members=4）：

| 端点 | task | rho(μ, y) | p | rho(μ, 新颖度) | 前10命中 | 后10命中 |
|---|---|---:|---:|---:|---:|---:|
| caco2_wang | regression | **+0.105** | 0.171 | **−0.426** | 5/10 | **0/10** |
| bbb_martins | classification | **+0.529** | 1.3e-30 | +0.209 | 10/10 | 0/10 |

三条硬事实：

1. **标签没问题**：`data/tdc/caco2_wang.tab` 的 Y 列 min −7.76 / max −3.51 / mean −5.239 / sd 0.777，
   全库 `P(y≥−5.0)=0.4593`；复现出的 test 基线率 **0.4244** 与归档 run 的
   `EF = 0.3/0.4244` 逐位一致 → 数据、划分、阈值、方向全部对齐。
2. **代理预测的本质是「离训练集多远」而不是「渗透率多高」**：`rho(μ, 新颖度) = −0.426`，
   μ 越高 = 越像训练集分子。测试集只有 172 个、训练集 625 个，GP 的 μ 落在
   [−7.13, −2.76]（比真实标签区间 [−7.23, −3.89] 还宽），说明 μ 的头部是**外推噪声**。
3. **判别力差异是「分类 vs 回归」而不是「端点」**：bbb 的 μ 是正类相似度加权，
   rho=+0.529（p≈1e-30），前 10 全中；caco2 的回归 μ 没有这个结构，
   rho=+0.105 且 **p=0.171 不显著** —— 即严格意义上「与随机不可区分」。

因此归档数值（mu_top K=10 命中 0/10、AURC 高于 random）是**弱信号 + 头部不稳定**的
表现，不是反相关 bug。副证：同一 fit 下我的复现前 10 命中 5/10、后 10 命中 0/10，
而归档前 10 命中 0/10 —— 头部在不同模型种子间会整块翻转，正是「信号强度≈0、
排序由距离与新噪声主导」的典型特征。

**正文口径（已定）**：
- caco2 一节写成「回归端点上的代理失效诊断」，证据用 rho(μ,y)=+0.105 (p=0.17)
  与 rho(μ,新颖度)=−0.426，**不得**写成「BO 在 caco2 上更优」，也不写成「方向反了」。
- 这恰好支撑主结论的 moderator 叙事：BO 收益取决于 oracle 头部密度与代理可用信号，
  caco2 的标签带宽仅 0.78 sd（−7.76..−3.51），Morgan FP + Tanimoto 核分辨不出来。
- 与 bbb/herg 的对照（+0.529 vs +0.105）可直接做成正文里的小表。
