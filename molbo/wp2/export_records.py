"""把一组 run 的 ``RunRecord`` 汇总成组长可直接读的纯文本表。

为什么要单独导
--------------
``runs_online/`` 被 ``.gitignore`` 挡住，推不上来；``runs/`` 是池化表领地，
写进去会被 ``load_runs()`` 当成池化实验。组长指定的落点是
``deliver/wp2/records/``（答复 §5）。

产出三个文件
------------
- ``records.jsonl``：每行一个 run，manifest 与 metrics 合并的完整记录；
- ``records.csv``：扁平表，只含分析用得到的列，便于 ``pandas.read_csv``；
- ``checksums.txt``：上面两个文件的 sha256，便于校验传输。

用法::

    python -m molbo.wp2.export_records --runs runs_online/A_wp2_formal \
        --out deliver/wp2/records
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# 给组长的扁平表列顺序（先键、后指标、后环境）
CSV_FIELDS = [
    "run_id", "endpoint", "oracle", "seed", "strategy", "k", "budget", "status",
    "hit_rate", "n_hits", "n_evaluable", "precision_at_k", "recall_at_k",
    "enrichment_factor", "cost_per_hit", "zero_hit",
    "aurc", "aurc_random", "excess_aurc", "base_rate", "ef_ceiling", "n_positives",
    "n_conflict_rows", "n_conflict_train", "n_conflict_calib", "n_conflict_test",
    "beta", "alpha", "split", "hit_threshold", "hit_direction",
    "ckpt_sha256", "env_id", "rdkit", "torch", "cuda", "git_commit", "created_at",
]


def _load(run_dir: Path):
    man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    met = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    return man, met


def flatten(man: dict, met: dict) -> dict:
    """manifest + metrics + cell 摊平成一层的字典。"""
    row = {}
    cell = met.get("cell") or {}
    for src in (man, met):
        for k, v in src.items():
            if k in ("cell", "extra", "note"):
                continue
            row[k] = v
    row.update(
        {
            "hit_rate": cell.get("hit_rate"),
            "n_hits": cell.get("n_hits"),
            "n_evaluable": cell.get("n_evaluable"),
            "precision_at_k": cell.get("precision_at_k"),
            "recall_at_k": cell.get("recall_at_k"),
            "enrichment_factor": cell.get("enrichment_factor"),
            "cost_per_hit": cell.get("cost_per_hit"),
            "zero_hit": cell.get("zero_hit"),
        }
    )
    return row


def export(runs_root: Path, out_dir: Path):
    dirs = sorted({p.parent for p in runs_root.rglob("manifest.json")})
    if not dirs:
        raise SystemExit(f"{runs_root} 下没有 manifest.json")
    records = []
    for d in dirs:
        man, met = _load(d)
        records.append(flatten(man, met))

    out_dir.mkdir(parents=True, exist_ok=True)

    jsonl = out_dir / "records.jsonl"
    with jsonl.open("w", encoding="utf-8", newline="\n") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    table = out_dir / "records.csv"
    with table.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k) for k in CSV_FIELDS})

    lines = []
    for p in (jsonl, table):
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{h}  {p.name}")
    (out_dir / "checksums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return records, lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="导出 RunRecord 到 deliver/wp2/records/")
    ap.add_argument("--runs", default=str(ROOT / "runs_online" / "A_wp2_formal"))
    ap.add_argument("--out", default=str(ROOT / "deliver" / "wp2" / "records"))
    a = ap.parse_args(argv)

    records, lines = export(Path(a.runs), Path(a.out))
    eps = sorted({r.get("endpoint") for r in records})
    sts = sorted({r.get("strategy") for r in records})
    print(f"导出 {len(records)} 条")
    print(f"  端点  : {', '.join(map(str, eps))}")
    print(f"  策略  : {', '.join(map(str, sts))}")
    print(f"  种子  : {sorted({r.get('seed') for r in records})}")
    print(f"输出目录: {a.out}")
    for ln in lines:
        print("  " + ln)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
