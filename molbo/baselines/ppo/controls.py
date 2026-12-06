"""在线对照的选点器：Random / LSBO-EI / UCB / VP-EI。

组长裁定（`docs/答复_A待确认清单_20261205.md` §3.2）：

> EI / UCB / VP-EI 的选取逻辑**必须** ``from molbo.acq import ...`` 直接调用，不许重写。
> 池化主表用的就是这份代码，两份表口径相同的唯一保证是同一份实现。

因此本模块**不实现**任何采集函数公式，只做三件事：
1. 把候选集交给 ``molbo.loop.GPSurrogate``（**Tanimoto 核**，与 Amendment A1 一致）算 ``mu/sigma``；
2. 调 ``molbo.acq`` 的现成实现给候选打分；
3. 取前 ``k`` 个下标。

λ 一律从 ``configs/vp_ei_lambda.json`` 读（组长产出），**不许自己填**。
文件缺失时给出明确的生成提示，不静默用 0。

**λ 的语义（组长 2026-12-05 `576ce64` 修正后）**：
``α = EI − λ · (σ/std σ) · std(EI)``，即「惩罚强度占本步 EI 波动的比例」，
不是绝对量。修正前写成 ``EI − λ·σ̂``，σ̂ 量级 ~1 而 EI 量级随 oracle 变化
（JNK3≈1e-3、QED≈1e-1），λ=0.1 时惩罚比 EI 大两个数量级，argmax 退化为
argmin σ，三档 λ 逐位同解。本模块因为直接调 ``molbo.acq``，自动继承修正。
λ 必须 > 0：λ=0 时 ``VPEI(0)`` 与 EI 逐位相同，那是 EI 基线不是 VP-EI 变体。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from molbo.acq import make_acq
from molbo.loop import GPSurrogate, morgan_matrix

#: 采集函数方法名 → 需要 λ
ACQ_METHODS = ("ei", "ucb", "vp_ei")
DEFAULT_LAMBDA_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "vp_ei_lambda.json"
)


def load_lambda(path: str | Path | None = None) -> float:
    """读 VP-EI 的 λ。兼容几种常见字段名，读不到就明确报错。"""
    p = Path(path) if path else DEFAULT_LAMBDA_PATH
    if not p.is_file():
        raise FileNotFoundError(
            f"缺少 VP-EI 的 λ 配置：{p}\n"
            "该文件由组长产出（只在 JNK3 + 预跑 seed 0–4 上选，官方 seed 之前完成）。\n"
            "在拿到之前不要跑 VP-EI-online，也不要自己填 λ——"
            "否则线上表与池化表的 VP-EI 不是同一个方法。"
        )
    raw = json.loads(p.read_text(encoding="utf-8"))
    for key in ("lambda", "lam", "lam_vp_ei", "value"):
        if key in raw:
            return float(raw[key])
    if isinstance(raw.get("selected"), dict):
        for key in ("lambda", "lam", "value"):
            if key in raw["selected"]:
                return float(raw["selected"][key])
    raise ValueError(
        f"{p} 里找不到 λ 字段（试过 lambda / lam / value / selected.*），实际键 {sorted(raw)}"
    )


class RandomSelector:
    """Random-online：每轮在候选里均匀抽 ``k`` 个。"""

    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(int(seed))
        self._seen: set = set()

    def observe(self, smiles: Sequence[str], scores: np.ndarray) -> None:
        for smi in smiles:
            if smi:
                self._seen.add(smi)

    def state_dict(self) -> dict:
        """没有它会怎样：``run_config.json`` 的 ``selector`` 变成 null，
        断点恢复时无法校验「上次用的到底是不是 random」，事后也认不出方法。"""
        return {"kind": self.name, "method": "random", "n_seen": len(self._seen)}

    def select(self, candidates: Sequence[str], k: int) -> List[int]:
        # 与 ACQSelector 同一口径：排除已观测 + 批内去重。
        # 否则 Random-online 会反复抽到旧分子，实际预算消耗低于 BO 方法，
        # 对比就不公平（实测 B=500 只吃到 270）。
        keep, batch_seen = [], set()
        for i, smi in enumerate(candidates):
            if not smi or smi in self._seen or smi in batch_seen:
                continue
            batch_seen.add(smi)
            keep.append(i)
        k = int(min(max(k, 0), len(keep)))
        if k == 0:
            return []
        picked = self.rng.permutation(len(keep))[:k]
        return [keep[j] for j in picked.tolist()]


class ACQSelector:
    """LSBO-EI / UCB / VP-EI 的在线版：GP(Tanimoto) → ``molbo.acq`` → 取前 k。"""

    name = "acq"

    def __init__(
        self,
        method: str,
        *,
        beta: float = 2.0,
        lam: Optional[float] = None,
        seed: int = 0,
        kernel: str = "tanimoto",
        lambda_path: str | Path | None = None,
    ) -> None:
        key = method.lower()
        if key not in ACQ_METHODS:
            raise ValueError(f"未知采集函数 {method!r}，可选 {ACQ_METHODS}")
        if key == "vp_ei":
            lam = load_lambda(lambda_path) if lam is None else float(lam)
            # 组长 576ce64：λ 选择域限定 λ>0。VPEI(0) 与 EI 逐位相同（早退），
            # 那不是 VP-EI 变体而是 EI 基线；λ<0 会把惩罚项变成奖励项，方法定义就变了。
            if not (lam > 0):
                raise ValueError(
                    f"VP-EI 的 λ 必须 > 0，收到 {lam}。\n"
                    "λ=0 时 VPEI(0) 与 EI 逐位相同（组长 576ce64），那是 EI 基线不是 VP-EI；"
                    "λ<0 会把惩罚项变成奖励项。要报 EI 基线请用 method='ei'。"
                )
        self.method = key
        self.lam = lam
        self.beta = float(beta)
        self.kernel = kernel
        self.acq = make_acq(key, lam=float(lam or 0.0), beta=self.beta)
        self.gp = GPSurrogate(seed=seed, kernel=kernel)
        self._smiles: List[str] = []
        self._scores: List[float] = []

    # ------------------------------------------------------------------ #
    def observe(self, smiles: Sequence[str], scores: np.ndarray) -> None:
        scores = np.asarray(scores, dtype=float)
        for smi, val in zip(smiles, scores):
            if np.isfinite(val):
                self._smiles.append(smi)
                self._scores.append(float(val))

    @property
    def n_observed(self) -> int:
        return len(self._smiles)

    def select(self, candidates: Sequence[str], k: int) -> List[int]:
        n = len(candidates)
        k = int(min(max(k, 0), n))
        if k == 0:
            return []
        if self.n_observed == 0:
            # 还没有任何观测：GP 无从拟合，按原序取前 k（初始观测由 B0 统一负责）
            return list(range(k))

        # 排序前做两件事，都是为了「各方法实际吃掉的预算一致」：
        # 1) 丢掉已观测过的分子 —— 重复评估不产生信息；
        # 2) 批内去重 —— VAE 对 2000 个随机潜向量会解出大量相同 SMILES，
        #    不去重时 EI 的前十名里常有重复，一轮只计费 1-8 个（实测）。
        seen = set(self._smiles)
        keep, batch_seen = [], set()
        for i, smi in enumerate(candidates):
            if not smi or smi in seen or smi in batch_seen:
                continue
            batch_seen.add(smi)
            keep.append(i)
        if not keep:
            return []
        cand = [candidates[i] for i in keep]

        X_obs = morgan_matrix(self._smiles)
        X_cand = morgan_matrix(cand)
        mu, sd = self.gp.fit_predict(X_obs, np.asarray(self._scores), X_cand)
        best = float(np.max(self._scores))
        values = np.asarray(self.acq.score(mu, sd, best), dtype=float)
        # 稳定排序：同分取低下标，与 WP2 的 rank_indices 口径一致
        order = np.argsort(-values, kind="stable")
        return [keep[j] for j in order[:k].tolist()]

    def state_dict(self) -> dict:
        return {
            "kind": self.name,
            "method": self.method,
            "beta": self.beta,
            "lam": self.lam,
            "kernel": self.kernel,
        }


def make_online_selector(method: str, *, seed: int = 0, beta: float = 2.0,
                          lam: Optional[float] = None,
                          lambda_path: str | Path | None = None):
    """按方法名造选点器。``random`` 走 :class:`RandomSelector`，其余走 :class:`ACQSelector`。"""
    if method.lower() == "random":
        return RandomSelector(seed=seed)
    return ACQSelector(
        method, beta=beta, lam=lam, seed=seed, lambda_path=lambda_path
    )
