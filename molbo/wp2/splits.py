"""scaffold 划分的载入与验收。

**硬规则（组长 §2.1）**：划分一律以组长发布的索引为准
（``configs/splits/<endpoint>.json`` 里的 ``i`` 列表），
**永远不要在本机重算 scaffold 划分**。E2 的 RDKit（2026.09.3）与 E1（2023.09.6）
对个别的有机金属骨架会给出不同的 SMILES 串（实测 hERG 655 行中 1 行），
重算会静默产生两套不同数据，而 manifest 里看不出区别。
本模块只做**读取与校验**，``make_pilot_split`` 仅供没有正式划分时自测，
产物必须标 pilot。


这是任务 A 在 12/06 的**验收工具**：组长给的三份 JSON 一到手，
跑 ``python -m molbo.wp2.check_split`` 就能出验收表，不用等别的东西。

划分格式（两种都支持）
--------------------
1. 纯行号::

       {"train": [0, 3, 7, ...], "calib": [...], "test": [...]}

2. 行号 + InChIKey 双保险（组长答复里说的「行号 + InChIKey 双保险」）::

       {"train": [{"idx": 0, "inchikey": "AAAA-BBBB"}, ...], ...}

索引基准
--------
组长可能给 0 起始或 1 起始。本模块**先检测再换算**，检测依据：
``min > 0`` 且 ``max == n_rows`` → 判为 1 起始；否则 0 起始。
有歧义时给出 warning，并在报告里写明最终采用值，便于回传核对。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from .data import ACYCLIC, Molecule

PARTITIONS = ("train", "calib", "test")
DEFAULT_K_GRID = (10, 25, 50, 100, 500, 1000)


@dataclass
class SplitReport:
    endpoint: str
    n_rows: int
    index_base: int
    counts: Dict[str, int] = field(default_factory=dict)
    evaluable: Dict[str, int] = field(default_factory=dict)
    problems: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    k_feasibility: Dict[int, bool] = field(default_factory=dict)
    cross_partition_keys: int = 0
    cross_partition_scaffolds: int = 0
    uncovered: int = 0
    examples: Dict[str, List[str]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict:
        return {
            "endpoint": self.endpoint,
            "ok": self.ok,
            "n_rows": self.n_rows,
            "index_base": self.index_base,
            "counts": self.counts,
            "evaluable": self.evaluable,
            "problems": self.problems,
            "warnings": self.warnings,
            "k_feasibility": {str(k): v for k, v in self.k_feasibility.items()},
            "cross_partition_inchikeys": self.cross_partition_keys,
            "cross_partition_scaffolds": self.cross_partition_scaffolds,
            "uncovered_rows": self.uncovered,
            "examples": self.examples,
        }

    def render(self) -> str:
        lines = [
            f"端点 {self.endpoint}  行数 {self.n_rows}  索引基准 {self.index_base}（0 起）",
            f"结论：{'通过' if self.ok else '不通过'}",
        ]
        for part in PARTITIONS:
            lines.append(
                f"  {part:6s} n={self.counts.get(part, 0):5d}  "
                f"可评价={self.evaluable.get(part, 0):5d}"
            )
        lines.append(f"  未被任何分区覆盖的行：{self.uncovered}")
        lines.append(f"  跨分区重复 InChIKey：{self.cross_partition_keys}")
        lines.append(f"  跨分区重复骨架：{self.cross_partition_scaffolds}")
        feas = "  ".join(f"K={k}:{'可' if v else '不可'}" for k, v in self.k_feasibility.items())
        lines.append(f"  K 可行性（基于 test 可评价数）：{feas}")
        for msg in self.problems:
            lines.append(f"  [问题] {msg}")
        for msg in self.warnings:
            lines.append(f"  [提醒] {msg}")
        return "\n".join(lines)


def _as_index(entry) -> Tuple[int, str]:
    if isinstance(entry, dict):
        idx = entry.get("idx", entry.get("row", entry.get("index")))
        if idx is None:
            raise ValueError(f"划分条目缺少 idx/row/index：{entry!r}")
        return int(idx), str(entry.get("inchikey", ""))
    return int(entry), ""


def load_split(path: str | Path) -> Dict[str, List]:
    """读组长的 ``scaffold_split/v1`` 划分文件。

    支持两种布局（组长 2026-12-05 发布的正式文件用第一种）：

    1. ``{"partitions": {"train": [0, 2, ...], "calib": [...], "test": [...]}, ...}``
       —— ``configs/splits/<endpoint>.json`` 的实际形态，条目是裸 int；
    2. ``{"train": [...], ...}`` —— 早期草案形态，条目可以是
       ``{"idx": .., "inchikey": ..}`` 字典。

    两种都归一化成 ``{train|calib|test: [条目, ...]}``，条目原样保留，
    由 :func:`_as_index` 统一取下标。
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("划分文件顶层必须是对象")
    # 组长正式 schema：分区嵌在 ``partitions`` 下
    src = raw["partitions"] if isinstance(raw.get("partitions"), dict) else raw
    out: Dict[str, List] = {}
    for part in PARTITIONS:
        if part not in src:
            raise KeyError(
                f"划分缺少分区 {part!r}；顶层键 {sorted(raw)}，"
                f"{'partitions 内' if src is not raw else '分区'}键 {sorted(src)}"
            )
        if not isinstance(src[part], list):
            raise ValueError(f"{part} 必须是列表")
        out[part] = src[part]
    return out


def load_conflict_rows(path: str | Path) -> List[int]:
    """读组长划分里登记的"同键异值"行（不计入任何指标）。

    正式 schema 的 ``conflict_rows`` 是**行下标**列表（0 起），
    与 :func:`_as_index` 取到的下标同基准。
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    rows = raw.get("conflict_rows", [])
    base = int(raw.get("indices_base", 0) or 0)
    out: List[int] = []
    for entry in rows:
        idx, _ = _as_index(entry)
        out.append(idx - (1 if base == 1 else 0))
    return out


def detect_index_base(split: Dict[str, List], n_rows: int) -> Tuple[int, List[str]]:
    values = [i for part in PARTITIONS for i, _ in map(_as_index, split[part])]
    notes: List[str] = []
    if not values:
        return 0, ["划分为空，无法判定索引基准，按 0 起处理"]
    lo, hi = min(values), max(values)
    if lo == 0:
        if hi > n_rows - 1:
            notes.append(f"索引最大值 {hi} 超过 n_rows-1={n_rows - 1}，疑似 1 起混用")
        return 0, notes
    if hi == n_rows:
        return 1, [f"判定为 1 起始（min={lo}, max={hi}=n_rows），已换算到 0 起"]
    if lo == 1:
        notes.append(f"min=1 但 max={hi}≠n_rows={n_rows}，按 1 起处理，请与组长核对")
        return 1, notes
    notes.append(f"索引最小 {lo} 既非 0 也非 1，按 0 起处理，请与组长核对")
    return 0, notes


def validate_split(
    split: Dict[str, List],
    molecules: Sequence[Molecule],
    *,
    endpoint: str = "",
    index_base: int | None = None,
    k_grid: Sequence[int] = DEFAULT_K_GRID,
    max_examples: int = 5,
) -> SplitReport:
    """逐项验收划分，返回 :class:`SplitReport`。"""
    n_rows = len(molecules)
    by_row = {m.row0: m for m in molecules}
    detected, notes = detect_index_base(split, n_rows)
    base = detected if index_base is None else int(index_base)
    warnings: List[str] = list(notes)

    report = SplitReport(endpoint=endpoint or "?", n_rows=n_rows, index_base=base)
    report.warnings = warnings

    indices: Dict[str, np.ndarray] = {}
    keyed: Dict[str, List[str]] = {}
    for part in PARTITIONS:
        pairs = [_as_index(e) for e in split[part]]
        raw_idx = np.asarray([p[0] for p in pairs], dtype=np.int64)
        keys = [p[1] for p in pairs]
        idx = raw_idx - (1 if base == 1 else 0)
        report.counts[part] = int(idx.size)

        # 基本形状
        if idx.size == 0:
            report.problems.append(f"{part} 分区为空")
            indices[part] = idx
            keyed[part] = keys
            continue
        if (idx < 0).any():
            report.problems.append(f"{part} 换算后出现负索引（索引基准判断可能错了）")
        if (idx > n_rows - 1).any():
            report.problems.append(
                f"{part} 有 {int((idx > n_rows - 1).sum())} 个索引越界（最大 {idx.max()}，n_rows={n_rows}）"
            )
        uniq = np.unique(idx)
        if uniq.size != idx.size:
            report.problems.append(f"{part} 分区内重复索引 {idx.size - uniq.size} 个")
        missing = [int(i) for i in uniq if i not in by_row]
        if missing:
            report.problems.append(f"{part} 有 {len(missing)} 个索引在原始表中不存在")
        evalable = [
            i for i in uniq if i in by_row and by_row[i].evaluable and 0 <= i < n_rows
        ]
        report.evaluable[part] = len(evalable)
        indices[part] = uniq
        keyed[part] = keys

    # 跨分区重叠
    if all(p in indices for p in PARTITIONS):
        for a, b in (("train", "calib"), ("train", "test"), ("calib", "test")):
            overlap = np.intersect1d(indices[a], indices[b])
            if overlap.size:
                report.problems.append(f"{a} 与 {b} 索引重叠 {overlap.size} 个，例 {overlap[:3].tolist()}")

        covered = np.unique(np.concatenate([indices[p] for p in PARTITIONS]))
        report.uncovered = int(n_rows - covered.size)
        if report.uncovered:
            valid_covered = sum(1 for i in covered if i in by_row)
            report.warnings.append(
                f"有 {report.uncovered} 行未被任何分区覆盖（已覆盖 {valid_covered}/{n_rows}）"
            )

        # 跨分区同结构
        part_keys = {
            p: {by_row[i].inchikey for i in indices[p] if i in by_row and by_row[i].inchikey}
            for p in PARTITIONS
        }
        dup: List[str] = []
        for a, b in (("train", "calib"), ("train", "test"), ("calib", "test")):
            inter = part_keys[a] & part_keys[b]
            report.cross_partition_keys += len(inter)
            dup.extend(sorted(inter)[:max_examples])
        if report.cross_partition_keys:
            report.warnings.append(
                f"跨分区重复结构（同 InChIKey）{report.cross_partition_keys} 个，"
                "配对评价时需报告或按组长规则剔除"
            )
            report.examples["cross_partition_inchikeys"] = dup[:max_examples]

        # 跨分区同骨架（排除无环占位，否则会把所有无环分子误判成同骨架）
        part_scaf = {
            p: {
                by_row[i].scaffold
                for i in indices[p]
                if i in by_row and by_row[i].scaffold and by_row[i].scaffold != ACYCLIC
            }
            for p in PARTITIONS
        }
        scaf_dup: List[str] = []
        for a, b in (("train", "calib"), ("train", "test"), ("calib", "test")):
            inter = part_scaf[a] & part_scaf[b]
            report.cross_partition_scaffolds += len(inter)
            scaf_dup.extend(sorted(inter)[:max_examples])
        if report.cross_partition_scaffolds:
            report.warnings.append(
                f"跨分区重复 Murcko 骨架 {report.cross_partition_scaffolds} 个"
                "（无环分子已排除），说明划分不是严格 scaffold-disjoint"
            )
            report.examples["cross_partition_scaffolds"] = scaf_dup[:max_examples]

    # 入参自带的 InChIKey 与原始表比对
    mismatched = 0
    for part in PARTITIONS:
        for entry in split[part]:
            if not isinstance(entry, dict):
                continue
            idx, key = _as_index(entry)
            row = idx - (1 if base == 1 else 0)
            if key and row in by_row and by_row[row].inchikey and key != by_row[row].inchikey:
                mismatched += 1
    if mismatched:
        report.problems.append(f"{mismatched} 条划分条目的 InChIKey 与原始表不一致")

    # K 可行性：以 test 可评价数为准
    n_test = report.evaluable.get("test", 0)
    report.k_feasibility = {int(k): bool(n_test >= int(k)) for k in k_grid}
    short = [k for k, ok in report.k_feasibility.items() if not ok]
    if short:
        report.warnings.append(
            f"test 可评价数 {n_test}，不足以支撑 K={short}；这些单元格应保留并注明原因"
        )
    return report


def write_report(report: SplitReport, path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def make_pilot_split(
    molecules: Sequence[Molecule],
    *,
    fractions: Tuple[float, float, float] = (0.64, 0.16, 0.20),
    seed: int = 0,
    only_evaluable: bool = True,
) -> Dict[str, List[int]]:
    """**先导用** scaffold 划分。

    这不是正式划分——正式划分只能由组长给。此函数把分子按 Murcko 骨架分组，
    骨架按大小降序，同长度按骨架字符串排序（确定性），然后贪心分配到
    train/calib/test，使各分区尽量贴近目标比例。

    返回**0 起始行号**，与正式划分格式一致，可直接喂给 ``validate_split``。
    """
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("fractions 之和必须为 1")
    rows = [m.row0 for m in molecules if (m.evaluable or not only_evaluable)]
    scaffolds: Dict[str, List[int]] = {}
    for m in molecules:
        if not (m.evaluable or not only_evaluable):
            continue
        scaffolds.setdefault(m.scaffold or ACYCLIC, []).append(m.row0)

    groups = sorted(scaffolds.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    targets = {
        "train": fractions[0] * len(rows),
        "calib": fractions[1] * len(rows),
        "test": fractions[2] * len(rows),
    }
    out: Dict[str, List[int]] = {p: [] for p in PARTITIONS}
    for _, members in groups:
        part = max(PARTITIONS, key=lambda p: targets[p] - len(out[p]))
        out[part].extend(members)
    for part in PARTITIONS:
        out[part].sort()
    return out
