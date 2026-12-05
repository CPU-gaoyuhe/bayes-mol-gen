"""把 Oracle 包一层，做去重、有效性检查、缓存与失败兜底，并调用账本记账。

分类原则（顺序即优先级）
------------------------
1. **无效结构** → ``invalid``，不送 oracle。判断依据是 RDKit 能否解析。
2. **同批次内重复** → ``duplicate``，不送 oracle，分数沿用同批次第一次的结果。
3. **历史已评分过**（跨轮命中缓存）→ ``cached``，不送 oracle，沿用历史分数。
4. **oracle 抛异常** → ``failed``，不中断整批（契约要求）。
5. **oracle 返回 nan** → ``failed``，原因是「oracle 对合法结构返回 nan」。
6. 其余 → ``ok``，**计费**。

与 `contracts.Oracle` 的关系
----------------------------
``contracts.Oracle`` 规定「非法分子返回 nan，不得抛异常」。这里在读契约的基础上
再加一层 RDKit 有效性判定：即使实现没守约，也先把它归到 ``invalid`` 而不是
``failed``，避免把实现缺陷记成"评分失败"污染统计。
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .budget import CACHED, DUPLICATE, FAILED, INVALID, OK, BudgetLedger


def rdkit_key(smiles: str) -> str:
    """标准结构键：优先 InChIKey，解析失败返回空串。"""
    from rdkit import Chem, rdBase

    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ""
        try:
            return Chem.MolToInchiKey(mol)
        except Exception:  # pragma: no cover
            return Chem.MolToSmiles(mol)


class AccountingScorer:
    """Oracle 的记账包装。"""

    def __init__(
        self,
        oracle,
        ledger: BudgetLedger,
        *,
        key_fn: Callable[[str], str] = rdkit_key,
    ) -> None:
        self.oracle = oracle
        self.ledger = ledger
        self.key_fn = key_fn

    # ------------------------------------------------------------------ #
    def score_batch(
        self, smiles: Sequence[str], *, round_idx: int, limit: int | None = None
    ) -> np.ndarray:
        """给一批 SMILES 打分，返回与入参同长的数组；未获得分数的位置为 nan。

        会**就地**推进账本；预算用尽后剩余位置直接返回 nan 而不再记账。

        ``limit`` 是本批次最多允许的**计费次数**（用于 ``per_round_quota``）。
        达到上限后立即停止，后续候选连事件都不登记——它们没有被评价过，
        记账里不该出现。
        """
        n = len(smiles)
        rewards = np.full(n, np.nan, dtype=float)
        if n == 0:
            return rewards
        if limit is not None and limit <= 0:
            return rewards

        charged_here = 0
        keys = [self.key_fn(s) for s in smiles]
        first_seen: Dict[str, int] = {}

        for i, (smi, key) in enumerate(zip(smiles, keys)):
            if self.ledger.exhausted:
                break
            if limit is not None and charged_here >= limit:
                break

            # 1) 无效结构
            if not key:
                self.ledger.record(
                    round_idx=round_idx,
                    smiles=smi,
                    key="",
                    status=INVALID,
                    score=None,
                    note="RDKit 无法解析",
                )
                continue

            # 2) 同批次重复
            if key in first_seen:
                j = first_seen[key]
                rewards[i] = rewards[j]
                self.ledger.record(
                    round_idx=round_idx,
                    smiles=smi,
                    key=key,
                    status=DUPLICATE,
                    score=None if math.isnan(rewards[j]) else float(rewards[j]),
                    note=f"同批次第 {j} 条重复",
                )
                continue
            first_seen[key] = i

            # 3) 跨轮缓存
            if key in self.ledger.scored:
                cached = self.ledger.scored[key]
                rewards[i] = cached
                self.ledger.record(
                    round_idx=round_idx,
                    smiles=smi,
                    key=key,
                    status=CACHED,
                    score=cached,
                    note="命中历史评分缓存",
                )
                continue

            # 4/5) 送 oracle
            try:
                raw = self.oracle.score([smi])
            except Exception as exc:  # 契约要求不抛，但实现可能违约
                self.ledger.record(
                    round_idx=round_idx,
                    smiles=smi,
                    key=key,
                    status=FAILED,
                    score=None,
                    note=f"oracle 抛异常: {type(exc).__name__}: {exc}"[:200],
                )
                continue

            value = float(np.asarray(raw, dtype=float).reshape(-1)[0]) if np.size(raw) else math.nan
            if not math.isfinite(value):
                self.ledger.record(
                    round_idx=round_idx,
                    smiles=smi,
                    key=key,
                    status=FAILED,
                    score=None,
                    note="oracle 对合法结构返回 nan/inf",
                )
                continue

            # 6) 有效且首次
            self.ledger.record(
                round_idx=round_idx,
                smiles=smi,
                key=key,
                status=OK,
                score=value,
                note="",
            )
            rewards[i] = value
            charged_here += 1

        return rewards


class BatchOracle:
    """把逐条调用的 oracle 包成批量调用，减少 Python 循环开销。

    注意：`contracts.Oracle.score` 本来就是批量接口，这个类只用于
    「一次只想评几条」的场景（例如 `AccountingScorer` 已经是逐条判定）。
    """

    def __init__(self, fn: Callable[[List[str]], np.ndarray]) -> None:
        self.fn = fn
        self.name = getattr(fn, "__name__", "batch")

    def score(self, smiles: Sequence[str]) -> np.ndarray:
        return np.asarray(self.fn(list(smiles)), dtype=float)
