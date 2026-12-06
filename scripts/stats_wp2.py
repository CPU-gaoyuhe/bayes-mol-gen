#!/usr/bin/env python3
"""WP2 正式配对统计（组长交付物）。

口径来源：``molbo/wp2/预注册_WP2_v1.md`` §4/§6 + Amendment A2（组长签字）。

* 主族（Holm，m=10）：``calibrated_ucb`` vs ``ucb``
  - 8 格 = 2 端点 × 4 档 K，指标 ``excess hit rate@K``
  - 2 格 = 2 端点，指标 ``AURC``（与 K 无关，每端点只占 1 格；跨 K 重复值须逐位相同）
* 次族（描述性，不校正）：``mu_top``/``ucb``/``calibrated_ucb`` vs ``random``，
  报 95% 配对 bootstrap CI 与 ``P(Δ>0)``。

配对键 ``(endpoint, seed)``，两侧 seed 集合必须**完全相等**（不做 inner join）。
``P(Δ>0)`` 是 bootstrap 频率，**不是后验概率**。

用法::

    python scripts/stats_wp2.py            # 生成 deliver/stats/stats_wp2.{csv,json}
    python scripts/stats_wp2.py --check    # 只做结构校验，不写文件
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from molbo.stats import OFFICIAL_SEEDS, compare_one, holm_family  # noqa: E402

IN_CSV = ROOT / "deliver" / "wp2" / "records" / "records.csv"
OUT_DIR = ROOT / "deliver" / "stats"
KS = (10, 25, 50, 100)
ENDPOINTS = ("bbb_martins", "herg")
METRICS = ("excess_hit_rate@K", "AURC")
PRIMARY_A, PRIMARY_B = "calibrated_ucb", "ucb"
SECONDARY = (("mu_top", "random"), ("ucb", "random"), ("calibrated_ucb", "random"))
HOLM_ALPHA = 0.05
# 记录里必须自证的协议版本（A7：四个选点器统一 tie_seed=seed）。
PROTOCOL_REVISION_EXPECTED = "A7"
TIE_POLICY_EXPECTED = "seeded"

CSV_COLUMNS = [
    "family", "endpoint", "metric", "k", "method_a", "method_b", "n",
    "mean_a", "mean_b", "delta_mean", "delta_ci_lo", "delta_ci_hi", "p_pos",
    "p_wilcoxon", "p_holm", "reject_holm", "r_rank_biserial", "cliff_delta",
    "n_positive", "n_negative", "note",
]


def _fail(msg: str) -> None:
    raise SystemExit(f"[FATAL] {msg}")


def load_cells() -> dict[tuple[str, str, str, int], dict[int, float]]:
    """``(endpoint, strategy, metric, k) -> {seed: value}``。"""
    if not IN_CSV.exists():
        _fail(f"缺少输入：{IN_CSV}")
    with IN_CSV.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        _fail("records.csv 为空")

    cells: dict[tuple[str, str, str, int], dict[int, float]] = {}
    seen_keys: set[tuple[str, str, int, int]] = set()
    for r in rows:
        if r["status"] != "ok":
            _fail(f"存在非 ok 记录：{r['run_id']} status={r['status']}")
        # A7 之后：旧平局口径（tie_row_order）的记录一律带 superseded 标记，禁止再入统计。
        if r.get("superseded"):
            _fail(f"输入含已作废记录（superseded={r['superseded']}）：{r['run_id']}")
        rev = r.get("protocol_revision")
        if rev is not None and rev != PROTOCOL_REVISION_EXPECTED:
            _fail(f"协议版本不符（期望 {PROTOCOL_REVISION_EXPECTED}，实得 {rev!r}）：{r['run_id']}")
        tp = r.get("tie_policy")
        if tp is not None and tp != TIE_POLICY_EXPECTED:
            _fail(f"平局策略不符（期望 {TIE_POLICY_EXPECTED}，实得 {tp!r}）：{r['run_id']}")
        ts = r.get("tie_seed")
        if ts is not None and ts not in ("", None) and ts != r["seed"]:
            _fail(f"tie_seed 与 seed 不一致：{r['run_id']} tie_seed={ts} seed={r['seed']}")
        ep, st = r["endpoint"], r["strategy"]
        seed, k = int(r["seed"]), int(r["k"])
        if ep not in ENDPOINTS:
            _fail(f"未知端点 {ep}")
        if seed not in OFFICIAL_SEEDS:
            _fail(f"出现非官方 seed：{seed}（官方 {OFFICIAL_SEEDS[0]}-{OFFICIAL_SEEDS[-1]}）")
        if (ep, st, seed, k) in seen_keys:
            _fail(f"重复记录：{(ep, st, seed, k)}")
        seen_keys.add((ep, st, seed, k))

        hit = float(r["hit_rate"])
        base = float(r["base_rate"])
        aurc = float(r["aurc"])
        for v in (hit, base, aurc):
            if not np.isfinite(v):
                _fail(f"非有限值：{r['run_id']}")
        cells.setdefault((ep, st, "excess_hit_rate@K", k), {})[seed] = hit - base
        cells.setdefault((ep, st, "AURC", k), {})[seed] = aurc

    # AURC 与 K 无关：同一 (端点, 策略, seed) 四档 K 必须逐位相同，否则口径已坏。
    for ep in ENDPOINTS:
        for st in {k[1] for k in cells if k[0] == ep}:
            for seed in OFFICIAL_SEEDS:
                got = [cells[(ep, st, "AURC", k)].get(seed) for k in KS]
                if any(g is None for g in got):
                    _fail(f"AURC 缺 seed：{ep}/{st}/s{seed}")
                if max(got) - min(got) != 0.0:
                    _fail(f"AURC 跨 K 不一致：{ep}/{st}/s{seed} -> {got}")
    return cells


def _aligned(cells, ep, metric, k, a, b) -> tuple[np.ndarray, np.ndarray]:
    ka, kb = (ep, a, metric, k), (ep, b, metric, k)
    if ka not in cells or kb not in cells:
        _fail(f"缺单元格：{ka} / {kb}")
    if set(cells[ka]) != set(cells[kb]):
        _fail(f"配对 seed 集合不等：{ka} vs {kb}")
    seeds = sorted(cells[ka])
    missing = [s for s in OFFICIAL_SEEDS if s not in seeds]
    if missing:
        _fail(f"官方 seed 不完整（缺 {missing}）：{ka}")
    x = np.array([cells[ka][s] for s in seeds])
    y = np.array([cells[kb][s] for s in seeds])
    return x, y


def build_rows(cells) -> list[dict]:
    rows: list[dict] = []
    # ── 主族（先收集，后统一 Holm） ──
    fam = []
    for ep in ENDPOINTS:
        for k in KS:
            fam.append(("excess_hit_rate@K", ep, k))
        fam.append(("AURC", ep, 0))
    for metric, ep, k in fam:
        kk = k if metric == "excess_hit_rate@K" else KS[0]
        x, y = _aligned(cells, ep, metric, kk, PRIMARY_A, PRIMARY_B)
        r = compare_one(x, y)
        rows.append({"family": "primary_holm", "endpoint": ep, "metric": metric,
                     "k": k, "method_a": PRIMARY_A, "method_b": PRIMARY_B, **r})
    assert len(rows) == 10, f"主族应为 m=10，实得 {len(rows)}"
    adj = holm_family([r["p_wilcoxon"] for r in rows])
    for r, p_adj in zip(rows, adj):
        r["p_holm"] = p_adj
        r["reject_holm"] = None if p_adj is None else bool(p_adj < HOLM_ALPHA)

    # ── 次族（描述性，不校正） ──
    for a, b in SECONDARY:
        for ep in ENDPOINTS:
            for k in KS:
                x, y = _aligned(cells, ep, "excess_hit_rate@K", k, a, b)
                r = compare_one(x, y)
                rows.append({"family": "secondary_descriptive", "endpoint": ep,
                             "metric": "excess_hit_rate@K", "k": k,
                             "method_a": a, "method_b": b, **r})
            x, y = _aligned(cells, ep, "AURC", KS[0], a, b)
            r = compare_one(x, y)
            rows.append({"family": "secondary_descriptive", "endpoint": ep,
                         "metric": "AURC", "k": 0, "method_a": a, "method_b": b, **r})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只校验不写文件")
    args = ap.parse_args(argv)

    cells = load_cells()
    rows = build_rows(cells)
    prim = [r for r in rows if r["family"] == "primary_holm"]
    sec = [r for r in rows if r["family"] == "secondary_descriptive"]
    n_rej = sum(1 for r in prim if r["reject_holm"])
    print(f"[in ] {IN_CSV.relative_to(ROOT)}  cells={len(cells)}")
    print(f"[out] primary m={len(prim)} reject={n_rej}  secondary={len(sec)}")
    for r in prim:
        print("  {:14s} {:10s} K={:<4d} Δ={:+.4f} CI=[{:+.4f},{:+.4f}] "
              "P(Δ>0)={:.3f} p={} p_holm={} rej={}".format(
                  r["endpoint"], r["metric"], r["k"], r["delta_mean"],
                  r["delta_ci_lo"], r["delta_ci_hi"], r["p_pos"],
                  "None" if r["p_wilcoxon"] is None else f"{r['p_wilcoxon']:.4g}",
                  "None" if r["p_holm"] is None else f"{r['p_holm']:.4g}",
                  r["reject_holm"]))
    if args.check:
        print("[check] PASS 结构校验通过（未写文件）")
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "stats_wp2.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in CSV_COLUMNS})
    meta = {
        "schema": "wp2_stats/v1",
        "source": str(IN_CSV.relative_to(ROOT)).replace("\\", "/"),
        "prereg": "molbo/wp2/预注册_WP2_v1.md（含 Amendment A2）",
        "test": "配对 Wilcoxon 双侧，zero_method=wilcox",
        "effect_sizes": ["r_rank_biserial（配对秩二列）", "cliff_delta（非配对口径，不得混称）"],
        "primary_family": {
            "comparison": f"{PRIMARY_A} vs {PRIMARY_B}",
            "metrics": {"excess_hit_rate@K": f"2 端点 × K∈{list(KS)} = 8 格",
                        "AURC": "2 端点 × 1 格（与 K 无关）= 2 格"},
            "m": len(prim), "method": "Holm–Bonferroni", "alpha": HOLM_ALPHA,
            "reject_count": n_rej,
        },
        "secondary_family": {
            "comparisons": [f"{a} vs {b}" for a, b in SECONDARY],
            "correction": "无（描述性）",
            "m": len(sec),
        },
        "p_pos_definition": "bootstrap 重采样中 mean Δ>0 的频率；非后验概率",
        "excess_hit_rate": "hit_rate − base_rate；base_rate 在同一 (端点,K) 内为常数，故 Δ 与 Δ(hit_rate) 逐位相同",
        "n_boot": 10000, "ci_level": 0.95,
        "rows": [{c: r.get(c) for c in CSV_COLUMNS} for r in rows],
    }
    json_path = OUT_DIR / "stats_wp2.json"
    json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[write] {csv_path.relative_to(ROOT)}  {csv_path.stat().st_size} B")
    print(f"[write] {json_path.relative_to(ROOT)}  {json_path.stat().st_size} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
