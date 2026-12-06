#!/usr/bin/env python
"""从 A7 权威记录重算 ``deliver/wp2/records_caco2`` 的 aggregate.csv / aggregate.md。

背景
----
旧 aggregate.csv / aggregate.md 是用**行序平局**（tie_seed=None）那一版记录聚出来的，
已在 A7 里被判定为伪影并封存（``records_caco2_legacy_tie_row_order/``）。但 caco2_wang
的 A7 run 目录没有落进本工作树（只在 ``runs_incoming/A/caco2_records_a7`` 有导出记录），
所以不能靠重跑 ``molbo.wp2.run_seeds`` 重新 collect，只能从权威记录就地投影。

做法
----
``aggregate.csv`` 的每一行 = 记录里一条 (endpoint, seed, strategy, K)，列名沿用旧文件；
``aggregate.md`` 的表格直接调用 ``molbo.wp2.run_seeds.summarise``——不重写公式，
避免与 run_seeds 的口径分叉。

用法
----
    python scripts/regen_caco2_aggregate.py [--check]

``--check`` 只校验源记录并打印将要写出的内容，不落盘。
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from molbo.wp2.run_seeds import summarise  # noqa: E402

SRC = ROOT / "deliver" / "wp2" / "records_caco2" / "records.csv"
OUT_DIR = ROOT / "deliver" / "wp2" / "records_caco2"

# 旧 aggregate.csv 的列顺序，逐字沿用
COLS = [
    "strategy",
    "K",
    "hit_rate",
    "EF",
    "cost_per_hit",
    "n_hits",
    "excess_aurc",
    "endpoint",
    "seed",
    "label",
]

PROTOCOL_EXPECTED = "A7"
TIE_POLICY_EXPECTED = "seeded"
LABEL = "formal"


def load_rows() -> list[dict]:
    """读权威记录并投影成 aggregate 行，顺带做输入自证。"""
    if not SRC.is_file():
        raise SystemExit(f"[FATAL] 找不到权威记录 {SRC}")

    rows: list[dict] = []
    bad: list[str] = []
    with SRC.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            run_id = r.get("run_id", "?")
            if r.get("status") != "ok":
                bad.append(f"{run_id}: status={r.get('status')}")
                continue
            # ---- 输入自证：拒绝任何非 A7 口径的记录 ----
            if r.get("protocol_revision") != PROTOCOL_EXPECTED:
                bad.append(f"{run_id}: protocol_revision={r.get('protocol_revision')!r}")
                continue
            if r.get("tie_policy") != TIE_POLICY_EXPECTED:
                bad.append(f"{run_id}: tie_policy={r.get('tie_policy')!r}")
                continue
            if str(r.get("tie_seed") or "") != str(r.get("seed") or ""):
                bad.append(f"{run_id}: tie_seed={r.get('tie_seed')!r} != seed={r.get('seed')!r}")
                continue
            if (r.get("superseded") or "").strip():
                bad.append(f"{run_id}: superseded={r.get('superseded')!r}")
                continue
            rows.append(
                {
                    "strategy": r["strategy"],
                    "K": int(r["k"]),
                    "hit_rate": float(r["hit_rate"]),
                    "EF": float(r["enrichment_factor"]),
                    "cost_per_hit": float(r["cost_per_hit"]),
                    "n_hits": int(r["n_hits"]),
                    "excess_aurc": float(r["excess_aurc"]),
                    "endpoint": r["endpoint"],
                    "seed": int(r["seed"]),
                    "label": LABEL,
                }
            )

    if bad:
        print("[FATAL] 权威记录里混入非 A7 口径的行（前 10 条）：", file=sys.stderr)
        for x in bad[:10]:
            print(f"  - {x}", file=sys.stderr)
        if len(bad) > 10:
            print(f"  ... 共 {len(bad)} 条", file=sys.stderr)
        raise SystemExit(2)

    rows.sort(key=lambda r: (r["endpoint"], r["seed"], r["strategy"], r["K"]))
    return rows


def check_shape(rows: list[dict]) -> None:
    """形状自证：期望 10 seeds × 4 strategies × 4 K，单端点。"""
    endpoints = {r["endpoint"] for r in rows}
    seeds = {r["seed"] for r in rows}
    strategies = {r["strategy"] for r in rows}
    ks = {r["K"] for r in rows}
    expected = len(seeds) * len(strategies) * len(ks)
    if len(endpoints) != 1:
        raise SystemExit(f"[FATAL] 端点应唯一，实际 {sorted(endpoints)}")
    if seeds != set(range(1000, 1010)):
        raise SystemExit(f"[FATAL] 正式种子应为 1000–1009，实际 {sorted(seeds)}")
    if strategies != {"random", "mu_top", "ucb", "calibrated_ucb"}:
        raise SystemExit(f"[FATAL] 策略集合异常：{sorted(strategies)}")
    if ks != {10, 25, 50, 100}:
        raise SystemExit(f"[FATAL] K 集合异常：{sorted(ks)}")
    if len(rows) != expected:
        raise SystemExit(f"[FATAL] 行数 {len(rows)} != 期望 {expected}（有重复或缺格）")
    # AURC 是 run 级指标，同一 (endpoint, seed, strategy) 下必须四行一致
    by_run: dict[tuple, set] = {}
    for r in rows:
        by_run.setdefault((r["endpoint"], r["seed"], r["strategy"]), set()).add(r["excess_aurc"])
    dup = {k: v for k, v in by_run.items() if len(v) > 1}
    if dup:
        raise SystemExit(f"[FATAL] AURC 在同一 run 内不一致：{list(dup)[:3]}")
    print(
        f"[OK] 形状自证通过：{len(rows)} 行 = {len(seeds)} seeds ×"
        f" {len(strategies)} 策略 × {len(ks)} 个 K；端点 {endpoints.pop()}；AURC run 内一致"
    )


def render_md(rows: list[dict]) -> str:
    table = summarise(rows)
    n_runs = len({(r["endpoint"], r["seed"], r["strategy"]) for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    endpoints = sorted({r["endpoint"] for r in rows})
    return (
        f"# WP2 汇总（{LABEL}）\n\n"
        f"- 端点：{', '.join(endpoints)}\n"
        f"- seeds：{seeds}\n"
        f"- 成功 run：{n_runs}/{n_runs}\n\n"
        f"{table}\n"
        "> 仅为描述性均值；配对检验由组长单点执行。\n"
        ">\n"
        "> 口径：protocol_revision=A7、tie_policy=seeded（逐 run 平局按该 run 的 seed 决定）。\n"
        "> 本文件由 scripts/regen_caco2_aggregate.py 从权威记录投影生成，"
        "旧版（tie_seed=None）已封存于 ../records_caco2_legacy_tie_row_order/。\n"
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只校验并打印，不写文件")
    args = ap.parse_args(argv)

    rows = load_rows()
    check_shape(rows)

    if args.check:
        print("\n[--check] 未写文件。前 3 行：")
        for r in rows[:3]:
            print("  ", {c: r[c] for c in COLS})
        return 0

    csv_path = OUT_DIR / "aggregate.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    md = render_md(rows)
    (OUT_DIR / "aggregate.md").write_text(md, encoding="utf-8")
    print(f"[OK] 写出 {csv_path}（{len(rows)} 行）与 {OUT_DIR / 'aggregate.md'}")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
