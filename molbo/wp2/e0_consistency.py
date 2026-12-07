"""A-2：E0 跨机数值一致性验收，产出 ``deliver/env/e0_consistency.csv``。

三台机器的证据来源
------------------
- **E1**（组长专用 WSL，归档）：``deliver/interop/reference_scores.csv``
- **E3**（目标机，B 席归档）：``deliver/B/environment/scores.csv``
- **E2-now**（本机当前环境，本次重算）：用 ``oracle/*_current.pkl`` 与
  ``make_oracle`` 对同一批 110 条分子重新打分

⚠ **E2-now 不等于历史 E2 的环境身份**：它是"当前机器现在算出来的值"。
历史 E2 的身份记录是 ``molbo/wp2/证据/interop_report_E2.json``（含 rdkit 版本与逐 oracle 差异）。
两者不能互相替代；本脚本在汇总里把这一点写清楚。

输出
----
1. ``deliver/env/e0_consistency.csv`` —— 长表：
   ``machine, env_id, smi_index, smi, oracle, score, is_invalid``
2. ``deliver/env/e0_consistency_summary.json`` —— 每对机器 × 每个 oracle 的
   ``max_abs_diff``、``nan_mask_match``、``n_drift`` 与对 1e-6 容差的判定

用法::

    python -m molbo.wp2.e0_consistency
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "deliver" / "interop" / "sample_110.smiles"
E1_CSV = ROOT / "deliver" / "interop" / "reference_scores.csv"
E3_CSV = ROOT / "deliver" / "B" / "environment" / "scores.csv"
E2_REPORT = ROOT / "molbo" / "wp2" / "证据" / "interop_report_E2.json"
TOL = 1e-6
ORACLES = ("qed", "logp_sa", "drd2", "jnk3", "gsk3b")
STRICT = ("drd2", "jnk3", "gsk3b")


def load_sample() -> list[str]:
    return [ln.rstrip("\n") for ln in SAMPLE.read_text(encoding="utf-8").splitlines()]


def load_archived(path: Path) -> dict[str, np.ndarray]:
    """读归档的逐行分数；``nan`` / 空串都当 NaN。"""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    out = {}
    for name in ORACLES:
        if name not in rows[0]:
            continue
        out[name] = np.array(
            [
                math.nan if str(r[name]).strip().lower() in ("nan", "") else float(r[name])
                for r in rows
            ],
            dtype=float,
        )
    return out


def score_now(sample: list[str], pkl_dir: Path) -> dict[str, np.ndarray]:
    """在当前环境重算五个打分器。"""
    from molbo.oracle import make_oracle
    from molbo.wp2.verify_interop import direct_pkl_scorer

    out = {}
    for name in ORACLES:
        if name in STRICT:
            fn = direct_pkl_scorer(pkl_dir / f"{name}_current.pkl", name)
        else:
            fn = make_oracle(name).score
        out[name] = np.asarray(fn(sample), dtype=float)
    return out


def compare(a: dict, b: dict, label_a: str, label_b: str) -> dict:
    res = {}
    for name in ORACLES:
        if name not in a or name not in b:
            continue
        x, y = a[name], b[name]
        if x.shape != y.shape:
            res[name] = {"status": "shape_mismatch"}
            continue
        mask_ok = bool(np.array_equal(np.isnan(x), np.isnan(y)))
        both = ~np.isnan(x) & ~np.isnan(y)
        diffs = np.abs(x[both] - y[both])
        max_diff = float(diffs.max()) if diffs.size else 0.0
        drift = np.where(~np.isnan(x) & ~np.isnan(y) & (np.abs(x - y) > TOL))[0]
        res[name] = {
            "pair": f"{label_a} vs {label_b}",
            "nan_mask_match": mask_ok,
            "max_abs_diff": max_diff,
            "n_drift_gt_1e-6": int(drift.size),
            "drift_rows": drift[:20].tolist(),
            "within_1e-6": bool(mask_ok and max_diff <= TOL),
            "strict_oracle": name in STRICT,
        }
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E0 跨机一致性验收")
    ap.add_argument("--pkl-dir", type=Path, default=ROOT / "oracle")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "deliver" / "env")
    a = ap.parse_args(argv)

    sample = load_sample()
    n = len(sample)
    e1 = load_archived(E1_CSV)
    e3 = load_archived(E3_CSV)
    e2now = score_now(sample, a.pkl_dir)

    print(f"[in ] 样例 {n} 条（100 合法 + 10 非法）")
    for k in ORACLES:
        print(f"      {k:<8} E1 {'✓' if k in e1 else '✗'}  E3 {'✓' if k in e3 else '✗'}  E2-now ✓")

    a.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for machine, data in (("E1", e1), ("E3", e3), ("E2-now", e2now)):
        for name in ORACLES:
            if name not in data:
                continue
            for i, smi in enumerate(sample):
                rows.append(
                    {
                        "machine": machine,
                        "env_id": machine,
                        "smi_index": i,
                        "smi": smi,
                        "oracle": name,
                        "score": "" if np.isnan(data[name][i]) else repr(float(data[name][i])),
                        "is_invalid": "true" if i >= 100 else "false",
                    }
                )
    out_csv = a.out_dir / "e0_consistency.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[out] {out_csv}  （{len(rows)} 行 = 3 机 × {len(ORACLES)} 打分器 × {n} 分子）")

    summary = {
        "tolerance": TOL,
        "n_sample": n,
        "n_invalid": 10,
        "machines": {
            "E1": "deliver/interop/reference_scores.csv（组长归档）",
            "E3": "deliver/B/environment/scores.csv（B 席归档）",
            "E2-now": "本机当前环境重算（不是历史 E2 的身份记录）",
        },
        "historical_E2_identity": str(E2_REPORT.relative_to(ROOT)),
        "comparisons": {
            "E1 vs E3": compare(e1, e3, "E1", "E3"),
            "E2-now vs E1": compare(e2now, e1, "E2-now", "E1"),
            "E2-now vs E3": compare(e2now, e3, "E2-now", "E3"),
        },
    }
    out_json = a.out_dir / "e0_consistency_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {out_json}")

    print("\n最大绝对差（容差 1e-6）：")
    print(f"  {'对比':<14}{'oracle':<10}{'max_abs_diff':>16}{'掩码一致':>10}{'判定':>8}")
    for pair, res in summary["comparisons"].items():
        for name, e in res.items():
            print(
                f"  {pair:<14}{name:<10}{e['max_abs_diff']:>16.3e}"
                f"{'✓' if e['nan_mask_match'] else '✗':>10}"
                f"{'通过' if e['within_1e-6'] else '不通过':>8}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
