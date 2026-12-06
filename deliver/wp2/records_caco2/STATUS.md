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
