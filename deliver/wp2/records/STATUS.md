# 本目录状态：**A7 权威记录（可用于正文）**

- 协议版本：`protocol_revision = A7`，`tie_policy = seeded`，`tie_seed = seed`（320 行逐行自证）
- 规模：320 条 = `bbb_martins` / `herg` × 4 策略（`mu_top` / `ucb` / `calibrated_ucb` / `random`）× 10 官方 seed（1000–1009）× 4 档 K（10/25/50/100）
- 完整性：`sha256sum -c checksums.txt` → `records.csv` / `records.jsonl` 均 OK
- 来源：分支 `feat/A-a7-rerun`（`ad7a72a`），原始交付目录 `runs_incoming/A/wp2_records_a7/`
- 下游：`scripts/stats_wp2.py` 读本目录 `records.csv` 生成 `deliver/stats/stats_wp2.{csv,json}`（主族 m=10）
- 前身：旧平局口径（`tie_seed=None`，行序决定平局）的 320 条在 `../records_legacy_tie_row_order/`，每行标 `superseded: tie_row_order`，**其数字已作废、禁止引用**。

## 为什么换口径（A7）

`bbb_martins` 的等渗校准输出只有 21 个互异取值，最大平局块 92 行；旧实现在平局时按行序取前 K 条，导致 K=10 实际是「永远取前 10 行」，与模型排序无关。A7 把四个选点器统一为 `tie_seed=seed`（按 seed 派生的随机序破平），重跑 320 + 160 条。重跑后 `calibrated_ucb` 相对 `ucb` 的结论方向发生实质变化，见 `docs/A7统计重算与记录归档_20261206.md`。
