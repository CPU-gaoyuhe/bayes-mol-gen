# 本目录状态：**A7 权威记录（附录 A4 专用，不入 m=10 主族）**

- 协议版本：`protocol_revision = A7`，`tie_policy = seeded`，`tie_seed = seed`
- 规模：160 条 = `caco2_wang` × 4 策略 × 10 官方 seed × 4 档 K
- 完整性：`sha256sum -c checksums.txt` → OK
- 来源：分支 `feat/A-a7-rerun`（`ad7a72a`），原始交付目录 `runs_incoming/A/caco2_records_a7/`
- 口径：命中阈值 **−5.0 + `ge`**（Amendment A4），仅作附录；Caco2 不进 12/12 冻结的主表与 m=10 主族。

## 未完成项（已知缺口，勿被误引）

- `aggregate.csv` / `aggregate.md` **尚未按 A7 重算**，仍留在 `../records_caco2_legacy_tie_row_order/`，那份聚合基于旧平局口径，**数字不得引用**。
- 本目录当前只保证「记录级」可用；附录聚合表待重算后另起提交。

## 前身

旧口径 160 条 + 其聚合在 `../records_caco2_legacy_tie_row_order/`，记录每行标 `superseded: tie_row_order`。
