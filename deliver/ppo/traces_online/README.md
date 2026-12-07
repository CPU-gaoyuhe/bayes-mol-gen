# 在线确认原始步迹（A-3 · 路线甲）

> 2026-12-07 · 实验 A（urica001）
> 对应《补加清单_20261207》**A-3**：`runs_online/` 原始步迹入库。

## 1. 这是什么

`runs_online/` 在本地工作树里有 **58.39 MB**，但该路径被 `.git/info/exclude` 排除，
**从未进过仓库** —— 组长 12/07 核查时看到 "MISSING" 就是这个原因。

本目录是它的完整入库版本。

## 2. 结构与规模

| 项 | 数量 | 体积 |
|---|---:|---:|
| 顶层目录 | **518** | — |
| 非 ledger 文件（含嵌套） | **3,598** | 4.05 MB |
| 合并后的 ledger 包 | 1 个（含 **514** 个 run 的 ledger） | 7.23 MB（未压缩 65.2 MB） |
| **合计（含本 README）** | **3,600 个文件** | **11.29 MB** |

> **计数口径说明**（组长第六轮 §3 指出差 1 个）：
> 3,598 是**从 `runs_online/` 复制来的非 ledger 文件数**；
> 加上 1 个 `ledger_all.jsonl.gz` 与 1 个本 `README.md`，
> 目录实际是 **3,600 个文件**。此前写 3,599 是漏计了 README 自身。

**注意目录是嵌套的**：除 `A_ctrl_*` 这类平铺 run 目录外，还有集合目录
（如 `A_wp2_formal/bbb_martins/s1000/<run_id>/`），本归档按**原相对路径**完整复制。

逐 run 保留的文件：`manifest.json`（RunRecord 22 字段）、`metrics.json`（含 `rounds`
逐轮步迹）、`trace.jsonl`、`run_config.json`、`rng.json`；聚合目录另有
`summary.tsv` / `aggregate.csv` / `aggregate.md`。

**`ledger.jsonl`（append-only 计费账本，54.34 MB）没有逐 run 落盘**，而是合并成
`ledger_all.jsonl.gz`：每行是原始 ledger 行 + 一个 `run_id` 字段，便于无损拆分。
压缩比 8.0x。

514 个 ledger **全部位于顶层平铺 run 目录下** —— WP2 的离线 K 选择 run 不产生账本
（它们不消耗在线标注预算）。

## 3. 如何还原某个 run 的 ledger

```bash
python - <<'PY'
import gzip, json
rid = "A_ctrl_drd2_ei_s1000_b500"
out = []
with gzip.open("deliver/ppo/traces_online/ledger_all.jsonl.gz", "rt", encoding="utf-8") as fh:
    for line in fh:
        if not line.strip():
            continue
        o = json.loads(line)
        if o.pop("run_id") == rid:
            out.append(json.dumps(o, ensure_ascii=False))
open(f"{rid}.ledger.jsonl", "w", encoding="utf-8").write("\n".join(out) + "\n")
PY
```

还原后与原始 `runs_online/<rid>/ledger.jsonl` **逐行一致**。已抽验 2 个 run：

| run_id | 行数 | 结论 |
|---|---:|---|
| `A_ctrl_drd2_ei_s1000_b500` | 500 | 逐位一致 ✅ |
| `A_ctrl_drd2_random_s1005_b100` | 100 | 逐位一致 ✅ |

**对账**：非 ledger 文件 3,598 个 / 4.05 MB，与 `runs_online/` 逐一相等（无遗漏）。

## 4. 覆盖范围

- 在线对照：`A_ctrl_drd2_{ei,ucb,vp_ei,random}_s{0-4,1000-1009}_b{100,500}`
- PPO 全网格：`A_ppo_lr{...}_e{...}_*`、`A_rand*_*`
- WP2 / Caco2 正式与先导：`A_wp2_formal*`、`A_caco2_*` 等嵌套集合目录
- 另有若干 `_tune_*` / `_sweep_*` / `_archive_*` 调参目录，一并保留

## 5. 重建终态表

```bash
# 在线确认表（90 行 = 60 正式 + 30 先导）
python -m molbo.wp2.export_records --runs deliver/ppo/traces_online \
  --include "A_ctrl_drd2" --out /tmp/records_online_check
```

⚠ **重建后必须补 `pilot` 分层** —— `export_records` 不会自动生成这一列：

```bash
python - <<'PY'
import csv
from pathlib import Path
p = Path("/tmp/records_online_check/records.csv")
rows = list(csv.DictReader(open(p, encoding="utf-8")))
names = list(rows[0].keys())
if "pilot" not in names:
    names.append("pilot")
for r in rows:
    r["pilot"] = "true" if int(r["seed"]) < 1000 else ""
with open(p, "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=names); w.writeheader(); w.writerows(rows)
PY
```

**验收口径**：重建后必须满足 **60 条 `pilot` 为空 + 30 条 `pilot=true`**
（即 5 个先导 seed × 3 策略 × 2 预算 = 30），否则统计时会把先导记录混进正式组。
`records.jsonl` 同样带 `pilot`，两处需一致。

## 6. 无 p 值声明

本目录只提供**数据**。p 值、显著性判定归组长侧（《补加清单》§3 口径纪律），
本席未自行发布任何检验结论。
