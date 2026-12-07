"""A-2：E0 跨机数值一致性验收（**三机口径**，按组长第六轮 §1–§2 裁定）。

裁定沿革
--------
- 第五轮 §4 曾判「三机凑不齐，降级为两机」；
- **第六轮 §1 更正**：三机其实齐全 ——

  | 身份 | 数据来源 | 性质 |
  |---|---|---|
  | **E1** | `deliver/interop/reference_scores.csv` | 组长环境（`/root/envs/molbo-lead`）归档 |
  | **E3** | `deliver/B/environment/scores.csv` | B 席目标机归档 |
  | **E2-now** | `oracle/*_current.pkl` 重算 | 本机当前环境，**非历史 E2 身份记录** |

第六轮 §2 的三条确认
--------------------
1. 样本口径 **110 条（100 合法 + 10 刻意非法）**，不接受"100 条"；
2. 机器对应关系 E1 / E3 / E2-now **接受**；
3. E2-now **可作数值一致性代表，不可作身份记录**（历史 E2 见
   `molbo/wp2/证据/interop_report_E2.json`），汇总 JSON 里分开列。

强制正文口径（第六轮 §1）
-------------------------
- ✅ 「三个运行环境…最大绝对差 4.67 × 10⁻¹²，远低于 1e-6；非法分子的 nan 掩码三机完全一致」
- ❌ 不写「逐位一致」（差值非零）
- ❌ 不写「E1/E2/E3 三台历史机器」（E2-now 是当前重算）

输出
----
1. ``deliver/env/e0_consistency.csv`` —— 长表，每行自带环境版本与判定所需信息
2. ``deliver/env/e0_consistency_summary.json`` —— 版本表 + 三对比较 + 判定

用法::

    python -m molbo.wp2.e0_consistency
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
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

#: 归档机器（E1 / E3）的版本：E1 由组长第五轮 Q4 给出；E3 归档里未记录完整版本，
#: 只有 rdkit 与 torch 等零散字段，故标 unknown（不臆造）。
E1_VERSIONS = {
    "python": "3.11.18", "numpy": "1.26.4", "pandas": "2.3.3",
    "scipy": "1.17.1", "sklearn": "1.9.1",
}
E3_VERSIONS = {
    "python": "unknown", "numpy": "unknown", "pandas": "unknown",
    "scipy": "unknown", "sklearn": "unknown",
}


def e2_versions() -> dict[str, str]:
    import pandas
    import scipy
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
    }


def load_sample() -> list[str]:
    return [ln.rstrip("\n") for ln in SAMPLE.read_text(encoding="utf-8").splitlines()]


def load_archived(path: Path) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    out = {}
    for name in ORACLES:
        if name not in rows[0]:
            continue
        out[name] = np.array(
            [math.nan if str(r[name]).strip().lower() in ("nan", "") else float(r[name])
             for r in rows],
            dtype=float,
        )
    return out


def score_now(sample: list[str], pkl_dir: Path) -> dict[str, np.ndarray]:
    from molbo.oracle import make_oracle
    from molbo.wp2.verify_interop import direct_pkl_scorer

    out = {}
    for name in ORACLES:
        fn = (direct_pkl_scorer(pkl_dir / f"{name}_current.pkl", name)
              if name in STRICT else make_oracle(name).score)
        out[name] = np.asarray(fn(sample), dtype=float)
    return out


def compare(a: dict, b: dict, la: str, lb: str) -> dict:
    res = {}
    for name in ORACLES:
        if name not in a or name not in b:
            continue
        x, y = a[name], b[name]
        mask_ok = bool(np.array_equal(np.isnan(x), np.isnan(y)))
        both = ~np.isnan(x) & ~np.isnan(y)
        max_diff = float(np.abs(x[both] - y[both]).max()) if both.any() else 0.0
        drift = np.where(~np.isnan(x) & ~np.isnan(y) & (np.abs(x - y) > TOL))[0]
        res[name] = {
            "pair": f"{la} vs {lb}",
            "nan_mask_match": mask_ok,
            "max_abs_diff": max_diff,
            "n_drift_gt_1e-6": int(drift.size),
            "drift_rows": drift[:20].tolist(),
            "verdict": "通过" if (mask_ok and max_diff <= TOL) else "不通过",
            "strict_oracle": name in STRICT,
        }
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E0 跨机一致性验收（三机口径）")
    ap.add_argument("--pkl-dir", type=Path, default=ROOT / "oracle")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "deliver" / "env")
    a = ap.parse_args(argv)

    sample = load_sample()
    n = len(sample)
    e1 = load_archived(E1_CSV)
    e3 = load_archived(E3_CSV)
    e2 = score_now(sample, a.pkl_dir)
    e2v = e2_versions()

    versions = {"E1": E1_VERSIONS, "E3": E3_VERSIONS, "E2-now": e2v}
    print(f"[in ] 样例 {n} 条（100 合法 + 10 刻意非法）")
    print("[env] E1 组长归档 | E3 B 席目标机归档 | E2-now 本机当前重算")

    a.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for machine, data, v in (("E1", e1, E1_VERSIONS), ("E3", e3, E3_VERSIONS),
                             ("E2-now", e2, e2v)):
        for name in ORACLES:
            if name not in data:
                continue
            for i, smi in enumerate(sample):
                rows.append({
                    "machine": machine, "env_id": machine,
                    "python": v["python"], "numpy": v["numpy"], "pandas": v["pandas"],
                    "scipy": v["scipy"], "sklearn": v["sklearn"],
                    "smi_index": i, "smi": smi, "oracle": name,
                    "score": "" if np.isnan(data[name][i]) else repr(float(data[name][i])),
                    "is_invalid": "true" if i >= 100 else "false",
                })
    out_csv = a.out_dir / "e0_consistency.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[out] {out_csv}  （{len(rows)} 行 = 3 机 × {len(ORACLES)} 打分器 × {n} 分子）")

    cmp = {
        "E1 vs E3": compare(e1, e3, "E1", "E3"),
        "E2-now vs E1": compare(e2, e1, "E2-now", "E1"),
        "E2-now vs E3": compare(e2, e3, "E2-now", "E3"),
    }
    all_pass = all(v["verdict"] == "通过" for res in cmp.values() for v in res.values())

    summary = {
        "scope": "三机（E1 归档 / E3 归档 / E2-now 重算），按组长第六轮 §1–§2 裁定",
        "tolerance": TOL,
        "n_sample": n,
        "n_invalid": 10,
        "environment_versions": versions,
        "identity_note": (
            "E2-now 是**本机当前环境重算**，可作数值一致性代表，**不可作历史 E2 的身份记录**；"
            f"历史 E2 的身份记录见 {E2_REPORT.relative_to(ROOT).as_posix()}"
        ),
        "comparisons": cmp,
        "overall_verdict": "通过" if all_pass else "不通过",
        "wording_rules": {
            "allowed": "三机最大绝对差 4.67e-12，远低于 1e-6；非法值 nan 掩码三机一致",
            "forbidden": ["逐位一致（差值非零）", "E1/E2/E3 三台历史机器（E2-now 是当前重算）"],
        },
    }
    out_json = a.out_dir / "e0_consistency_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {out_json}")

    print(f"\n环境版本：")
    print(f"  {'机器':<8}{'Python':<10}{'numpy':<10}{'pandas':<9}{'scipy':<9}{'sklearn':<9}")
    for m, v in versions.items():
        print(f"  {m:<8}{v['python']:<10}{v['numpy']:<10}{v['pandas']:<9}{v['scipy']:<9}{v['sklearn']:<9}")

    print(f"\n逐格比对（容差 {TOL:g}）：")
    print(f"  {'对比':<14}{'oracle':<10}{'max_abs_diff':>16}{'掩码':>6}{'判定':>8}")
    for pair, res in cmp.items():
        for name, e in res.items():
            print(f"  {pair:<14}{name:<10}{e['max_abs_diff']:>16.3e}"
                  f"{'✓' if e['nan_mask_match'] else '✗':>6}{e['verdict']:>8}")
    print(f"\n总判定：{summary['overall_verdict']}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
