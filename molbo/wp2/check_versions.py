"""校验一张 records 表里**不混版本**。

背景
----
预注册 Amendment A7 重跑前后，同一 ``run_id``（如
``A_wp2_calibrated_ucb_bbb_martins_s1000_b10``）会对应**两份不同结果**：

- 旧交付：``tie_policy=row_order``，hit@10 = 0.60
- A7 重跑：``tie_policy=seeded``，  hit@10 = 0.90

``run_id`` 与 ``config_sha256`` 都不足以区分，因此交付表里必须显式记录
``tie_policy`` 与 ``protocol_revision``，并且**同一张表内只允许一个版本**。

本脚本对一张或多张 records.csv 做三条断言：

1. 每张表内 ``(tie_policy, protocol_revision)`` 唯一；
2. 同一个 ``run_id`` 不出现两次（即使版本字段相同，也说明重复导出）；
3. 若给了 ``--expect-version``，表内版本必须与之一致。

用法::

    python -m molbo.wp2.check_versions deliver/wp2/records/records.csv \
        --expect-version row_order:legacy
    python -m molbo.wp2.check_versions runs_incoming/A/wp2_records_a7/records.csv \
        --expect-version seeded:A7
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path


def check(path: Path, expect: str | None) -> list[str]:
    errors: list[str] = []
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if not rows:
        return [f"{path}: 空表"]

    for col in ("tie_policy", "protocol_revision"):
        if col not in rows[0]:
            errors.append(f"{path}: 缺列 {col}（无法区分 A7 前后版本）")
            return errors

    versions = Counter((r["tie_policy"], r["protocol_revision"]) for r in rows)
    if len(versions) != 1:
        errors.append(
            f"{path}: 表内混版本 {dict(versions)} —— 同表必须唯一"
        )
    if expect:
        want = tuple(expect.split(":", 1))
        got = set(versions)
        if got != {want}:
            errors.append(f"{path}: 版本 {got} ≠ 期望 {want}")

    dup = {k: v for k, v in Counter(r["run_id"] for r in rows).items() if v > 1}
    if dup:
        errors.append(f"{path}: run_id 重复 {list(dup)[:5]}（共 {len(dup)} 个）")

    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="校验 records 表不混版本")
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--expect-version", default=None,
                    help="形如 row_order:legacy 或 seeded:A7")
    a = ap.parse_args()

    all_errors: list[str] = []
    for pth in a.paths:
        errs = check(pth, a.expect_version)
        if errs:
            all_errors += errs
        else:
            rows = list(csv.DictReader(open(pth, encoding="utf-8")))
            v = {(r["tie_policy"], r["protocol_revision"]) for r in rows}
            print(f"[ok] {pth}: {len(rows)} 行，版本 {v}")
    if all_errors:
        for e in all_errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
