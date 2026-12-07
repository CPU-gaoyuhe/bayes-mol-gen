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
import re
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
    # 在线 / PPO run 的主指标（WP2 的行这些列留空，反之亦然）——
    # 缺了它们，deliver/ppo/*/records.csv 就只剩环境元数据，等于交付了个壳。
    "best_value", "best_so_far_auc", "charged", "calls_to_threshold",
    # 版本判别：A7 前后 run_id 完全相同、config_sha256 可能相同，只能靠这三列区分。
    "tie_policy", "protocol_revision", "tie_seed",
    # UQ 维度：同一 strategy 在不同 UQ 下是不同的臂（ucb@ensemble vs ucb@distance）
    "uq", "calibration_kind",
    "ckpt_sha256", "env_id", "rdkit", "torch", "cuda", "git_commit", "created_at",
]


def _load(run_dir: Path):
    man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    met = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    return man, met


# A 席的 run_id 有四种形态，字段顺序不同，分开匹配最清楚：
#   A_ppo_<oracle>_s<seed>_b<budget>                  → "ppo"
#   A_rand<σ>_<oracle>_s<seed>_b<budget>              → "rand<σ>"
#   A_ctrl_<oracle>_<method>_s<seed>_b<budget>        → <method>
#   A_wp2_<method>_<endpoint>_s<seed>_b<budget>       → <method>（metrics 里本来就有，一般用不到）
# A_ppo_<oracle>_...（旧）或 A_ppo_lr<lr>_e<ent>_<oracle>_...（实验网格，带配置）
_PPO = re.compile(
    r"^A_ppo_(?:lr(?P<lr>[\d.]+)_e(?P<ent>[\d.]+)_)?"
    r"(?P<oracle>[a-z0-9]+)_s(?P<seed>\d+)_b(?P<budget>\d+)"
)
_RAND = re.compile(r"^A_rand(?P<std>[\d.]*)_(?P<oracle>[a-z0-9]+)_s(?P<seed>\d+)_b(?P<budget>\d+)")
_CTRL = re.compile(
    r"^A_ctrl_(?P<oracle>[a-z0-9]+)_(?P<method>random|ei|ucb|vp_ei)_s(?P<seed>\d+)_b(?P<budget>\d+)"
)


def _method_from_run_id(run_id: str) -> str | None:
    """在线/PPO 的 metrics 里没有 ``strategy``，从 run_id 反推。"""
    rid = run_id or ""
    mp = _PPO.match(rid)
    if mp:
        if mp.group("lr"):
            return f"ppo_lr{mp.group('lr')}_e{mp.group('ent')}"
        return "ppo"
    m = _RAND.match(rid)
    if m:
        return "rand" + (m.group("std") or "")
    m = _CTRL.match(rid)
    if m:
        return m.group("method")
    return None


def flatten(man: dict, met: dict) -> dict:
    """manifest + metrics + cell 摊平成一层的字典。"""
    row = {}
    cell = met.get("cell") or {}
    for src in (man, met):
        for k, v in src.items():
            if k in ("cell", "extra", "note"):
                continue
            row[k] = v
    # extra 里的字段（strategy / task / tie_policy / protocol_revision / tie_seed …）
    # 必须摊平进来：A7 重跑与旧口径的 run_id 完全相同，只有这些字段能区分版本。
    for _k, _v in (man.get("extra") or {}).items():
        row.setdefault(_k, _v)
    if not row.get("strategy"):
        row["strategy"] = _method_from_run_id(str(row.get("run_id") or ""))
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


def export(runs_root: Path, out_dir: Path, include: str | None = None):
    dirs = sorted({p.parent for p in runs_root.rglob("manifest.json")})
    if include:
        dirs = [d for d in dirs if include in d.name]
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
    ap.add_argument("--include", default=None, help="只导出 run 目录名含该子串的")
    a = ap.parse_args(argv)

    records, lines = export(Path(a.runs), Path(a.out), a.include)
    eps = sorted({str(r.get("endpoint") or "ppo:online") for r in records})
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
