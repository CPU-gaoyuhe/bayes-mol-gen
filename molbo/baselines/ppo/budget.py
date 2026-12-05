"""PPO 在线运行的预算记账。

为什么单独一个模块
------------------
组长在 `contracts.py` 里把「预算按 oracle 调用次数计」定死了，但**四类边界事件**
（非法分子、重复、缓存命中、评分失败）怎么计费一直没冻结。这块如果写散在训练循环里，
事后没人能复算；所以拆成独立账本，规则集中、可替换。

可复算性
--------
账本是 **append-only JSONL**：每条事件一行，字段含 ``status`` / ``charged`` /
``budget_used``（该事件之后的累计）。因此任意时刻的状态都能由日志重放得到，
不依赖内存，也不需要额外的 checkpoint：``BudgetLedger.resume(path, budget)``
即可断点恢复。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

#: 事件状态
OK = "ok"
INVALID = "invalid"
DUPLICATE = "duplicate"
CACHED = "cached"
FAILED = "failed"
STATUSES = (OK, INVALID, DUPLICATE, CACHED, FAILED)


@dataclass(frozen=True)
class ChargePolicy:
    """哪些事件占预算。**组长未冻结前用保守口径**，选择写进 run 的 config。

    默认：只有「有效且首次」的评分计费。理由——预算的语义是"花了几次真评价"，
    非法/重复/缓存/失败都没产生新的实验信息，计费会把不同实现的工程差异
    混进方法比较里。
    """

    charge_ok: bool = True
    charge_invalid: bool = False
    charge_duplicate: bool = False
    charge_cached: bool = False
    charge_failed: bool = False

    def charges(self, status: str) -> bool:
        if status not in STATUSES:
            raise ValueError(f"未知状态 {status!r}")
        return {
            OK: self.charge_ok,
            INVALID: self.charge_invalid,
            DUPLICATE: self.charge_duplicate,
            CACHED: self.charge_cached,
            FAILED: self.charge_failed,
        }[status]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Event:
    seq: int
    round: int
    smiles: str
    key: str
    status: str
    score: Optional[float]
    charged: bool
    budget_used: int
    note: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["score"] is not None:
            d["score"] = float(d["score"])
        return d

    @classmethod
    def from_dict(cls, raw: dict) -> "Event":
        return cls(
            seq=int(raw["seq"]),
            round=int(raw["round"]),
            smiles=raw["smiles"],
            key=raw["key"],
            status=raw["status"],
            score=None if raw.get("score") is None else float(raw["score"]),
            charged=bool(raw["charged"]),
            budget_used=int(raw["budget_used"]),
            note=raw.get("note", ""),
        )


class BudgetLedger:
    """append-only 账本。

    - ``used``  已消耗预算
    - ``scored`` 结构键 → 分数（缓存，用于跨轮去重与断点恢复）
    - ``best``  历史最优分数
    """

    def __init__(
        self,
        path: str | Path,
        budget: int,
        policy: ChargePolicy | None = None,
    ) -> None:
        self.path = Path(path)
        self.budget = int(budget)
        if self.budget <= 0:
            raise ValueError("budget 必须为正")
        self.policy = policy or ChargePolicy()
        self.events: List[Event] = []
        self.scored: Dict[str, float] = {}
        self._used = 0
        self._seq = 0
        self._best: Optional[float] = None
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    @classmethod
    def resume(
        cls, path: str | Path, budget: int, policy: ChargePolicy | None = None
    ) -> "BudgetLedger":
        """从已有日志重放状态。日志不存在等价于新建。"""
        ledger = cls(path, budget, policy)
        if ledger.path.is_file():
            ledger.replay()
        return ledger

    def replay(self) -> "BudgetLedger":
        """重放整份日志，重建 ``used`` / ``scored`` / ``best``。

        任何一条事件的 ``charged`` 与 ``budget_used`` 都必须自洽，
        不一致说明日志被手改过——直接报错，不做"尽量修复"。
        """
        self.events.clear()
        self.scored.clear()
        self._used = 0
        self._seq = 0
        self._best = None
        with self.path.open(encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                ev = Event.from_dict(json.loads(line))
                if ev.seq != self._seq:
                    raise ValueError(
                        f"日志第 {line_no} 行 seq={ev.seq} 与期望 {self._seq} 不符"
                    )
                if ev.charged != self.policy.charges(ev.status):
                    raise ValueError(
                        f"日志第 {line_no} 行 charged={ev.charged} 与当前计费策略不符"
                        "（策略换过就必须整批重跑，不能混账）"
                    )
                expected_used = self._used + (1 if ev.charged else 0)
                if ev.budget_used != expected_used:
                    raise ValueError(
                        f"日志第 {line_no} 行 budget_used={ev.budget_used}，"
                        f"重放得 {expected_used}"
                    )
                self._apply(ev)
        return self

    def _apply(self, ev: Event) -> None:
        self.events.append(ev)
        self._seq = ev.seq + 1
        self._used = ev.budget_used
        if ev.status == OK and ev.score is not None:
            self.scored[ev.key] = ev.score
            if self._best is None or ev.score > self._best:
                self._best = ev.score

    # ------------------------------------------------------------------ #
    @property
    def used(self) -> int:
        return self._used

    @property
    def remaining(self) -> int:
        return self.budget - self._used

    @property
    def best(self) -> Optional[float]:
        return self._best

    @property
    def exhausted(self) -> bool:
        return self._used >= self.budget

    def record(
        self,
        *,
        round_idx: int,
        smiles: str,
        key: str,
        status: str,
        score: Optional[float] = None,
        note: str = "",
    ) -> Event:
        """登记一次事件并**立即落盘**（崩溃时不丢已完成的部分）。"""
        charged = self.policy.charges(status)
        if charged and self.remaining <= 0:
            raise RuntimeError(
                f"预算已用尽（{self.used}/{self.budget}），不应再登记计费事件"
            )
        used_after = self._used + (1 if charged else 0)
        ev = Event(
            seq=self._seq,
            round=int(round_idx),
            smiles=smiles,
            key=key,
            status=status,
            score=score,
            charged=charged,
            budget_used=used_after,
            note=note,
        )
        with self.path.open("a", encoding="utf-8", newline="") as fh:
            fh.write(json.dumps(ev.to_dict(), ensure_ascii=False) + "\n")
        self._apply(ev)
        return ev

    # ------------------------------------------------------------------ #
    def tally(self) -> Dict[str, int]:
        """按状态计数，用于 run 的 note 与自检。"""
        out: Dict[str, int] = {s: 0 for s in STATUSES}
        for ev in self.events:
            out[ev.status] += 1
        out["charged"] = sum(1 for ev in self.events if ev.charged)
        out["events"] = len(self.events)
        return out

    def charged_in_round(self, round_idx: int) -> int:
        """某一轮已计费多少。断点恢复时用它算该轮剩余配额。"""
        return sum(1 for ev in self.events if ev.charged and ev.round == int(round_idx))

    def recheck(self) -> None:
        """把内存状态丢弃、从日志重放，用于验收「日志能否逐笔复算」。"""
        snapshot = (self.used, self._best, dict(self.scored), len(self.events))
        self.replay()
        assert snapshot == (self.used, self._best, dict(self.scored), len(self.events)), (
            "重放结果与内存状态不一致"
        )


def read_events(path: str | Path) -> List[Event]:
    """只读地读出一份日志，供外部审计（不改任何状态）。"""
    out: List[Event] = []
    p = Path(path)
    if not p.is_file():
        return out
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(Event.from_dict(json.loads(line)))
    return out
