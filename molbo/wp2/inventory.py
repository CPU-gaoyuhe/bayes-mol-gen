"""Inventory the original TDC tab files. Run from any working directory."""
import csv
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, rdBase

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "tdc"


def audit(name):
    path = DATA / f"{name}.tab"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    groups = defaultdict(set)
    counts = Counter()
    labels = []
    with path.open(encoding="utf-8-sig", newline="") as src, (
        DATA / f"{name}_rows.tsv"
    ).open("w", encoding="utf-8", newline="") as dst:
        reader = csv.DictReader(src, delimiter="\t")
        assert reader.fieldnames == ["Drug_ID", "Drug", "Y"]
        writer = csv.writer(dst, delimiter="\t", lineterminator="\n")
        writer.writerow(["row0", "Drug_ID", "SMILES", "Y", "InChIKey"])
        for i, row in enumerate(reader):
            counts["rows"] += 1
            mol = Chem.MolFromSmiles(row["Drug"])
            key = Chem.MolToInchiKey(mol) if mol is not None else ""
            value = float(row["Y"]) if row["Y"].strip() else math.nan
            writer.writerow([i, row["Drug_ID"], row["Drug"], row["Y"], key])
            if not key:
                counts["no_key"] += 1
            if math.isfinite(value):
                labels.append(value)
                if key:
                    groups[key].add(value)
                    counts["usable"] += 1
            else:
                counts["missing_y"] += 1
    if name != "caco2_wang":
        assert set(labels) == {0, 1}
    return (name, counts["rows"], counts["missing_y"], counts["no_key"], len(groups),
            counts["usable"] - len(groups), sum(len(values) > 1 for values in groups.values()),
            min(labels), max(labels), labels.count(0) if name != "caco2_wang" else "",
            labels.count(1) if name != "caco2_wang" else "", digest)


if __name__ == "__main__":
    with rdBase.BlockLogs():
        rows = [audit(name) for name in ("caco2_wang", "bbb_martins", "herg")]
    with (HERE / "标签清点.tsv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow("端点 原始行 缺失标签 无有效键 有标签唯一键 重复额外行 同键异值组 Y最小 Y最大 类0行 类1行 原始SHA256".split())
        writer.writerows(rows)
    (DATA / "MANIFEST.sha256").write_bytes(
        "".join(f"{r[-1]}  {r[0]}.tab\n" for r in rows).encode("ascii"))
