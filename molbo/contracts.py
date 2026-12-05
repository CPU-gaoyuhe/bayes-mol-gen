"""molbo 契约层 —— 唯一串行依赖，12/06 冻结。

规则
----
1. 本文件**只读**：任何人不得修改；要加字段 → 提 issue → 组长签字 → 当天同步全员。
2. 统一放这里，不要在自己的模块里另立一套 ``score`` / ``encode`` 签名。
3. 跑 ``python -m molbo.contracts`` 自检，必须打印 OK 之后才允许跑正式实验。

冻结内容：Oracle / Acq / Backbone / RunRecord。
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

SEATS = ("lead", "A", "B")
ENV_IDS = ("E1", "E2", "E3")  # E1=组长机 3070Ti / E2=A / E3=B


# --------------------------------------------------------------------------- #
# 三份接口
# --------------------------------------------------------------------------- #
@runtime_checkable
class Oracle(Protocol):
    """打分器。分子优化的一切评测都从这里过。

    约定
    ----
    - ``score`` 返回 ``shape=(n,)`` 的 float 数组，顺序与入参一一对应；
    - **非法分子返回 ``np.nan``，不得抛异常**（抛异常会让整批 run 崩掉，
      并且会静默改变"预算消耗"的记账方式）；
    - 不允许内部缓存跨批次复用（预算按调用次数计，缓存会让台账失真）。
    """

    name: str

    def score(self, smiles: Sequence[str]) -> np.ndarray:  # pragma: no cover - 接口
        ...


@runtime_checkable
class Acq(Protocol):
    """采集函数。

    约定
    ----
    - 输入是**已算好的**代理统计量 ``mu`` / ``sigma`` 与当前最优 ``best``；
    - **不得在内部 refit 代理模型**，也不得访问候选池以外的数据；
    - 返回 ``shape=(n,)``，越大越优先。
    """

    name: str

    def score(self, mu: np.ndarray, sigma: np.ndarray, best: float) -> np.ndarray:  # pragma: no cover
        ...


@runtime_checkable
class Backbone(Protocol):
    """生成骨干（VAE / BFN / ...）。统一"分子 ↔ 隐变量"四个动作。"""

    def encode(self, smiles: Sequence[str]) -> np.ndarray:  # pragma: no cover
        ...

    def decode(self, z: np.ndarray) -> list[str]:  # pragma: no cover
        ...

    def sample(self, n: int, rng: Any = None) -> list[str]:  # pragma: no cover
        ...

    @property
    def checkpoint_sha256(self) -> str:  # pragma: no cover
        """权重指纹，进 manifest；没有它这条 run 无法复现。"""


# --------------------------------------------------------------------------- #
# RunRecord：所有 run 的唯一落盘格式
# --------------------------------------------------------------------------- #
@dataclass
class RunRecord:
    # --- 身份 ---
    run_id: str            # 必带席位前缀：lead_* / A_* / B_*
    seat: str              # lead | A | B
    method: str            # random | ei | ucb | vp_ei | ppo | bfn | gflownet | ...
    oracle: str            # qed | drd2 | jnk3 | ...
    budget: int            # 预算档（oracle 调用上限），不是轮数
    seed: int

    # --- 可复现指纹 ---
    pool_sha256: str       # 候选池哈希：三机必须一致，否则配对作废
    config_sha256: str
    git_commit: str
    ckpt_sha256: str = ""  # 无预训练权重的方法留空

    # --- 环境（三台机器必须留痕）---
    env_id: str = ""       # E1 | E2 | E3
    host: str = ""
    gpu: str = ""
    rdkit: str = ""
    torch: str = ""
    cuda: str = ""

    # --- 运行元信息 ---
    status: str = "ok"     # ok | failed | timeout | oom
    created_at: str = ""   # ISO8601
    metrics_path: str = "" # 相对仓库根的路径
    trace_path: str = ""   # 逐轮轨迹（best-so-far 曲线用）
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    def validate(self) -> None:
        """落盘前自检；不通过的 run 不许进汇总。"""
        errs: list[str] = []

        if not self.run_id:
            errs.append("run_id 为空")
        elif not any(self.run_id.startswith(f"{s}_") for s in SEATS):
            errs.append(f"run_id 必须以 {'/'.join(f'{s}_*' for s in SEATS)} 开头，实际={self.run_id!r}")
        elif not self.run_id.startswith(f"{self.seat}_"):
            errs.append(f"run_id 前缀与 seat 不一致：run_id={self.run_id!r} seat={self.seat!r}")

        if self.seat not in SEATS:
            errs.append(f"seat 非法：{self.seat!r}")
        if not self.method or not self.oracle:
            errs.append("method / oracle 不能为空")
        if int(self.budget) <= 0:
            errs.append(f"budget 必须为正，实际={self.budget!r}")
        if not self.pool_sha256:
            errs.append("pool_sha256 为空 —— 没有池子哈希就无法配对")
        if not self.git_commit:
            errs.append("git_commit 为空 —— 代码版本不可追溯")
        if self.env_id not in ENV_IDS:
            errs.append(f"env_id 必须属于 {ENV_IDS}，实际={self.env_id!r}")
        if self.status != "ok" and not self.note:
            errs.append("非 ok 状态必须写 note 说明原因（如 oom / 超时 / 数值发散）")

        if errs:
            raise ValueError("RunRecord 校验失败：" + "；".join(errs))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def dump(self, path: Any) -> None:
        """写 manifest.json（UTF-8，保留中文、不转义）。"""
        self.validate()
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Any) -> "RunRecord":
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = {k: v for k, v in raw.items() if k not in known}
        kwargs = {k: v for k, v in raw.items() if k in known}
        rec = cls(**kwargs)
        if unknown:  # 旧版多出来的字段不丢，塞进 extra 以便追溯
            rec.extra.update(unknown)
        return rec


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Any) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _selftest() -> int:
    """契约自检：三份接口可运行、RunRecord 能拦典型错误。"""
    ok = RunRecord(
        run_id="lead_t1_bo_ei_qed_b50_s0",
        seat="lead",
        method="ei",
        oracle="qed",
        budget=50,
        seed=0,
        pool_sha256="0" * 64,
        config_sha256="0" * 64,
        git_commit="deadbeef",
        env_id="E1",
        created_at="2026-12-05T22:00:00+08:00",
    )
    ok.validate()

    bad_cases = [
        ("前缀缺失", {**ok.to_dict(), "run_id": "t1_bo_ei_qed_b50_s0"}),
        ("前缀与席位不符", {**ok.to_dict(), "run_id": "B_t1_x"}),
        ("池子哈希为空", {**ok.to_dict(), "pool_sha256": ""}),
        ("env_id 非法", {**ok.to_dict(), "env_id": "E9"}),
        ("失败无 note", {**ok.to_dict(), "status": "oom"}),
    ]
    for label, kw in bad_cases:
        try:
            RunRecord(**kw).validate()
        except ValueError:
            continue
        print(f"[FAIL] 应当被拦下却没拦：{label}")
        return 1

    # 接口形状检查（不依赖具体实现）
    for proto in (Oracle, Acq, Backbone):
        if not getattr(proto, "_is_runtime_protocol", False):
            print(f"[FAIL] {proto.__name__} 不是 runtime_checkable")
            return 1

    print(f"OK  contracts v1  ({len(dataclasses.fields(RunRecord))} 个字段, 拦截 {len(bad_cases)} 类错误)")
    return 0


if __name__ == "__main__":
    sys.exit(_selftest())
