#!/usr/bin/env python
"""make_splits —— 三端点 scaffold 划分的唯一生成入口（组长席，12/06 交付）。

设计要点（对应 docs/答复_A问题清单_v1.md §1 与 v1.1 增补）：
1. **不删行**：划分定义在原始表行序上（indices_base=0），行数恒等于源表数据行数。
   同键异值的行照常留在表里，只额外登记进 conflict_rows，由下游不计入指标。
2. **不跨区**：同一 Murcko scaffold 的分子整组进同一分区 → 无结构泄漏。
   无环分子 scaffold 为空串，改用其 InChIKey 单独成组（否则全表并成一个巨组）。
3. **可跨机复核**：输出 JSON 只含索引、计数与三种摘要；A 席用同脚本在自己机器上
   重算并逐层比对摘要（smiles → scaffold → inchikey），不一致能定位到具体层。
   smiles 摘要与 RDKit 版本无关，inchikey/scaffold 摘要与版本有关：前者必须一致，
   后者不一致说明版本漂移，不是划分错误。

用法：
    python scripts/make_splits.py --all
    python scripts/make_splits.py --endpoint bbb_martins
    python scripts/make_splits.py --check configs/splits/bbb_martins.json   # A 席用
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

SCHEMA = "scaffold_split/v1"
INDICES_BASE = 0
SCAFFOLD_SEED = 20261205          # 与池 seed、run seed 0-4/1000-1009 均不相交
RATIOS = {"train": 0.7, "calib": 0.1, "test": 0.2}   # test 必须能容纳 K=100：
# 655×0.2=131、2039×0.2=408，与 A 席文档中"hERG test 131 / BBB test 408"一致；
# 若改用 10% test 则 hERG 仅 66，K∈{50,100} 无法填满。
ENDPOINTS = ("caco2_wang", "bbb_martins", "herg")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "tdc"
OUT_DIR = ROOT / "configs" / "splits"
ROWS_DIR = ROOT / "data" / "splits"


# ---------------------------------------------------------------- io
def read_tab(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    need = {"Drug_ID", "Drug", "Y"}
    if not need.issubset(df.columns):
        raise SystemExit(f"{path.name}: 缺列 {sorted(need - set(df.columns))}")
    return df.reset_index(drop=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- chem
def annotate(smiles: list[str]) -> dict:
    """逐行算 inchikey / scaffold / 分组键。顺序恒等于原始行序。"""
    inchikeys, scaffolds, groups, valid = [], [], [], []
    n_acyclic = n_invalid = 0
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            inchikeys.append("")
            scaffolds.append("")
            groups.append(f"@invalid:{len(groups)}")   # 非法串各自成组
            valid.append(False)
            n_invalid += 1
            continue
        valid.append(True)
        try:
            ik = Chem.MolToInchiKey(mol)
        except Exception:
            ik = ""
        inchikeys.append(ik)
        try:
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        except Exception:
            sc = ""
        scaffolds.append(sc)
        if sc:
            groups.append(f"sc:{sc}")
        else:                                          # 无环 → 以自身身份成组
            groups.append(f"mol:{ik or smi}")
            n_acyclic += 1
    return {
        "inchikey": inchikeys,
        "scaffold": scaffolds,
        "group": groups,
        "valid": valid,
        "n_acyclic": n_acyclic,
        "n_invalid": n_invalid,
    }


def conflict_rows(inchikeys: list[str], ys: list[str]) -> list[int]:
    """同一 InChIKey 对应多个不同 Y → 该键的所有行登记为 conflict。"""
    buckets: dict[str, set[str]] = {}
    for ik, y in zip(inchikeys, ys):
        if not ik:
            continue
        buckets.setdefault(ik, set()).add(y)
    bad = {ik for ik, vals in buckets.items() if len(vals) > 1}
    return [i for i, ik in enumerate(inchikeys) if ik in bad]


# ---------------------------------------------------------------- split
def assign(groups: list[str], n: int, seed: int) -> dict[str, list[int]]:
    """按组分配：组按 (大小降序, 组名) 排序，依次落到「目标缺口最大」的分区。

    完全确定性：无随机数，seed 只进 JSON 供溯源；同一输入在任何机器上同结果
    （前提是同 RDKit 版本给出同 scaffold 串）。
    """
    members: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    order = sorted(members.items(), key=lambda kv: (-len(kv[1]), kv[0]))

    target = {k: v * n for k, v in RATIOS.items()}
    got = {k: 0 for k in RATIOS}
    out: dict[str, list[int]] = {k: [] for k in RATIOS}
    for g, idx in order:
        deficits = {k: target[k] - got[k] for k in RATIOS}
        # 归一化后比较相对缺口，避免 train 因基数大永远优先
        rel = {k: deficits[k] / target[k] for k in RATIOS}
        dest = max(RATIOS, key=lambda k: (rel[k], k))   # tie → 字母序，确定性
        out[dest].extend(idx)
        got[dest] += len(idx)
    for k in out:
        out[k].sort()
    return out


def digest(rows: list[int], cols: dict[str, list[str]]) -> str:
    h = hashlib.sha256()
    for i in rows:
        h.update(f"{i}\t{cols['smiles'][i]}\t{cols['inchikey'][i]}\t{cols['scaffold'][i]}\t{cols['y'][i]}\n".encode())
    return h.hexdigest()


# ---------------------------------------------------------------- main
def build(endpoint: str, data_dir: Path, out_dir: Path, rows_dir: Path) -> dict:
    src = data_dir / f"{endpoint}.tab"
    if not src.exists():
        raise SystemExit(f"缺源文件 {src}")
    df = read_tab(src)
    cols = {
        "smiles": df["Drug"].tolist(),
        "y": df["Y"].tolist(),
        "id": df["Drug_ID"].tolist(),
    }
    ann = annotate(cols["smiles"])
    cols.update(inchikey=ann["inchikey"], scaffold=ann["scaffold"])
    n = len(cols["smiles"])

    parts = assign(ann["group"], n, SCAFFOLD_SEED)
    conf = conflict_rows(ann["inchikey"], cols["y"])
    group_sizes = pd.Series(ann["group"]).value_counts()

    # 硬校验 1：任何 scaffold 组不得跨分区（无结构泄漏）
    seen: dict[str, str] = {}
    for k, idx in parts.items():
        for i in idx:
            g = ann["group"][i]
            if g in seen and seen[g] != k:
                raise SystemExit(f"[FATAL] {endpoint}: 组 {g!r} 跨分区 {seen[g]}↔{k}")
            seen[g] = k
    # 硬校验 2：分区并集 == 全表，无遗漏无重复
    union = sorted(i for idx in parts.values() for i in idx)
    if union != list(range(n)):
        raise SystemExit(f"[FATAL] {endpoint}: 分区并集不等于 0..{n-1}")

    digests = {f"{k}_rows": digest(parts[k], cols) for k in parts}
    digests["smiles_only"] = _digest_simple(parts, cols, ("smiles",))
    digests["scaffold_only"] = _digest_simple(parts, cols, ("scaffold",))
    digests["inchikey_only"] = _digest_simple(parts, cols, ("inchikey",))

    obj = {
        "schema": SCHEMA,
        "endpoint": endpoint,
        "indices_base": INDICES_BASE,
        "dedup": False,
        "group_key": "murcko_scaffold(无环→inchikey)",
        "source": {
            "path": f"data/tdc/{endpoint}.tab",
            "sha256": sha256_file(src),
            "n_data_rows": n,
            "columns": "Drug_ID / Drug / Y",
        },
        "env": {
            "rdkit": rdkit.__version__,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "scaffold_seed": SCAFFOLD_SEED,
        "ratios_target": RATIOS,
        "counts": {
            "train": len(parts["train"]),
            "calib": len(parts["calib"]),
            "test": len(parts["test"]),
            "total": n,
            "n_conflict_rows": len(conf),
            "n_groups": int(len(group_sizes)),
            "n_acyclic_grouped_by_self": ann["n_acyclic"],
            "n_invalid_smiles": ann["n_invalid"],
            "largest_group": int(group_sizes.iloc[0]),
        },
        "digests": digests,
        "partitions": parts,
        "conflict_rows": conf,
        "notes": [
            "行序 = 源表数据行序，indices_base=0，未删任何行（含重复行）",
            "同一 scaffold 组不跨分区；conflict_rows 留在表内但不计入指标",
            "smiles_only 摘要与 RDKit 版本无关，必须逐位一致",
            "scaffold_only / inchikey_only 与 RDKit 版本有关，不一致=版本漂移而非划分错误",
        ],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{endpoint}.json"
    out.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    rows_dir.mkdir(parents=True, exist_ok=True)
    with (rows_dir / f"{endpoint}_rows.tsv").open("w", encoding="utf-8", newline="") as fh:
        fh.write("i\tpartition\tin_conflict\tDrug_ID\tsmiles\tinchikey\tscaffold\tY\n")
        part_of = {i: k for k, idx in parts.items() for i in idx}
        cset = set(conf)
        for i in range(n):
            fh.write(f"{i}\t{part_of[i]}\t{int(i in cset)}\t{cols['id'][i]}\t{cols['smiles'][i]}\t"
                     f"{cols['inchikey'][i]}\t{cols['scaffold'][i]}\t{cols['y'][i]}\n")
    return obj


def _digest_simple(parts: dict[str, list[int]], cols: dict[str, list[str]], keys: tuple[str, ...]) -> str:
    """只对指定列做摘要，用于分层定位跨机差异（smiles / scaffold / inchikey）。"""
    h = hashlib.sha256()
    for k in ("train", "calib", "test"):
        for i in parts[k]:
            h.update((str(i) + "\t" + "\t".join(cols[c][i] for c in keys) + "\n").encode())
    return h.hexdigest()


def do_check(path: Path, data_dir: Path) -> int:
    obj = json.loads(path.read_text(encoding="utf-8"))
    ep = obj["endpoint"]
    src = data_dir / f"{ep}.tab"
    if not src.exists():
        raise SystemExit(f"缺源文件 {src}")
    same_src = sha256_file(src) == obj["source"]["sha256"]
    fresh = build(ep, data_dir, Path("/tmp/_splitchk"), Path("/tmp/_splitchk_rows"))
    print(f"[{ep}] 源 sha256 一致: {same_src}")
    ok_smiles = fresh["digests"]["smiles_only"] == obj["digests"]["smiles_only"]
    ok_scaf = fresh["digests"]["scaffold_only"] == obj["digests"]["scaffold_only"]
    ok_ik = fresh["digests"]["inchikey_only"] == obj["digests"]["inchikey_only"]
    print(f"[{ep}] smiles_only   一致: {ok_smiles}   ← 必须 True")
    print(f"[{ep}] scaffold_only 一致: {ok_scaf}     ← True 则分组一致")
    print(f"[{ep}] inchikey_only 一致: {ok_ik}       ← False 说明 RDKit 版本漂移")
    return 0 if (ok_smiles and ok_scaf and ok_ik and same_src) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", action="append", choices=ENDPOINTS)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--rows-dir", type=Path, default=ROWS_DIR)
    ap.add_argument("--check", type=Path, help="校验既有 JSON 能由本机重算复现")
    a = ap.parse_args(argv)

    if a.check:
        return do_check(a.check, a.data_dir)

    eps = list(ENDPOINTS) if a.all else (a.endpoint or list(ENDPOINTS))
    lines = []
    for ep in eps:
        o = build(ep, a.data_dir, a.out_dir, a.rows_dir)
        c = o["counts"]
        jf = a.out_dir / f"{ep}.json"
        js = sha256_file(jf)
        lines.append(f"{ep}\ttrain={c['train']}\tcalib={c['calib']}\ttest={c['test']}\t"
                     f"conflict={c['n_conflict_rows']}\tgroups={c['n_groups']}\t"
                     f"acyclic={c['n_acyclic_grouped_by_self']}\tinvalid={c['n_invalid_smiles']}\t"
                     f"largest={c['largest_group']}")
        print(f"[built] {ep}  json_sha256={js[:16]}  smiles_digest={o['digests']['smiles_only'][:16]}")
    print("\n".join(lines))

    sums = a.out_dir / "SHA256SUMS"
    sums.write_text("".join(f"{sha256_file(a.out_dir / f'{ep}.json')}  {ep}.json\n" for ep in eps),
                    encoding="utf-8")
    print(f"[sha256sums] {sums}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
