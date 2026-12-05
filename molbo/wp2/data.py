"""TDC 端点数据加载与行号对齐。

数据来源
--------
只读 ``data/tdc/{name}.tab``（PyTDC 官方元数据指向的 Harvard Dataverse 原始文件）。
``inventory.py`` 负责写 ``_rows.tsv`` 与 ``MANIFEST.sha256``；本模块只读不写。

行号约定
--------
``Molecule.row0`` 是 **0 起始的数据行号**，即 tsv 里除表头外的第几条。
组长给的 scaffold 划分若用 1 起始，由 ``splits.validate_split`` 检测并换算，
本模块永远只用 0 起始，避免歧义。

标签
----
``y`` 为 NaN 表示缺标签；``inchikey == ""`` 表示 SMILES 无法解析。
两者任一不满足即该行 **不可评价**（``Molecule.evaluable``）。
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from rdkit import Chem, rdBase

try:  # rdkit >= 2022 推荐入口
    from rdkit.Chem import rdFingerprintGenerator

    _FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
except Exception:  # pragma: no cover - 旧版 rdkit 兜底
    _FPGEN = None

try:
    from rdkit.Chem.Scaffolds import MurckoScaffold
except Exception:  # pragma: no cover
    MurckoScaffold = None

#: 端点定义。``task`` 决定标签语义；命中阈值与方向 **尚未由组长冻结**，
#: 因此不写在这里，由 config 显式传入（见 ``metrics.hit_vector``）。
ENDPOINTS: Dict[str, dict] = {
    "caco2_wang": {"task": "regression", "label": "Caco2 渗透率"},
    "bbb_martins": {"task": "classification", "label": "BBB 穿透", "positive": 1},
    "herg": {"task": "classification", "label": "hERG 阻断", "positive": 1},
}

ACYCLIC = "<ACYCLIC>"  # Murcko 骨架为空时的占位，避免所有无环分子被判成同一骨架


@dataclass(frozen=True)
class Molecule:
    row0: int
    drug_id: str
    smiles: str
    y: float
    inchikey: str
    scaffold: str

    @property
    def valid_structure(self) -> bool:
        return bool(self.inchikey)

    @property
    def has_label(self) -> bool:
        return not math.isnan(self.y)

    @property
    def evaluable(self) -> bool:
        return self.valid_structure and self.has_label


def _scaffold_of(smiles: str) -> str:
    if MurckoScaffold is None:  # pragma: no cover
        return ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        core = MurckoScaffold.GetScaffoldForMol(mol)
        text = Chem.MolToSmiles(core, isomericSmiles=False)
    except Exception:  # pragma: no cover - 极端结构
        return ""
    return text or ACYCLIC


def load_endpoint(
    name: str,
    data_dir: str | Path = "data/tdc",
    *,
    with_scaffold: bool = True,
) -> List[Molecule]:
    """读 ``{name}.tab``，返回按 ``row0`` 升序的 :class:`Molecule` 列表。"""
    if name not in ENDPOINTS:
        raise KeyError(f"未知端点 {name!r}，可选 {sorted(ENDPOINTS)}")
    path = Path(data_dir) / f"{name}.tab"
    if not path.is_file():
        raise FileNotFoundError(f"缺少原始表：{path}（先跑 inventory.py 或从共享网盘取）")

    out: List[Molecule] = []
    with rdBase.BlockLogs(), path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames != ["Drug_ID", "Drug", "Y"]:
            raise ValueError(f"{path.name} 表头异常：{reader.fieldnames}")
        for i, row in enumerate(reader):
            smiles = row["Drug"]
            mol = Chem.MolFromSmiles(smiles)
            key = Chem.MolToInchiKey(mol) if mol is not None else ""
            raw = row["Y"].strip()
            y = float(raw) if raw else math.nan
            out.append(
                Molecule(
                    row0=i,
                    drug_id=row["Drug_ID"],
                    smiles=smiles,
                    y=y,
                    inchikey=key,
                    scaffold=_scaffold_of(smiles) if with_scaffold else "",
                )
            )
    return out


def fingerprint(smiles: Sequence[str], n_bits: int = 2048) -> np.ndarray:
    """Morgan(radius=2) 二进制指纹，返回 ``(n, n_bits) uint8``；无法解析的行全 0。"""
    feats = np.zeros((len(smiles), n_bits), dtype=np.uint8)
    with rdBase.BlockLogs():
        for i, text in enumerate(smiles):
            mol = Chem.MolFromSmiles(text)
            if mol is None:
                continue
            if _FPGEN is not None:
                fp = _FPGEN.GetFingerprintAsNumPy(mol)
                if fp.shape[0] != n_bits:  # pragma: no cover - 尺寸不符时重算
                    fp = _FPGEN.GetFingerprint(mol).ToBitString().encode()
                    fp = np.frombuffer(fp, dtype=np.uint8) - ord("0")
                feats[i, : fp.shape[0]] = fp[:n_bits]
            else:  # pragma: no cover
                from rdkit.Chem import AllChem

                bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=n_bits)
                feats[i] = np.frombuffer(bv.ToBitString().encode(), dtype=np.uint8) - ord("0")
    return feats


def tanimoto_to_train(test_fp: np.ndarray, train_fp: np.ndarray) -> np.ndarray:
    """每个 test 分子到 train 的最大 Tanimoto 相似度，``(n_test,)``。

    用位运算实现，2k×2k 规模下比 sklearn 的 pairwise 快一个量级。
    """
    if train_fp.size == 0:
        return np.zeros(test_fp.shape[0], dtype=float)
    a = test_fp.astype(np.uint8)
    b = train_fp.astype(np.uint8)
    inter = a @ b.T  # uint8 会溢出，下面转 int32
    inter = a.astype(np.int32) @ b.astype(np.int32).T
    pop_a = a.sum(axis=1, dtype=np.int32)[:, None]
    pop_b = b.sum(axis=1, dtype=np.int32)[None, :]
    union = pop_a + pop_b - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = np.where(union > 0, inter / union, 0.0)
    return sim.max(axis=1)
