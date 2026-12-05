"""molbo.acq —— 采集函数（Random 由闭环直接处理，不在此处）。

契约（`molbo.contracts.Acq`）：
- 输入是**已算好**的代理统计量 ``mu`` / ``sigma`` 与当前最优 ``best``；
- 内部**不得 refit** 代理模型，也不得访问候选池以外的数据；
- 返回 ``shape=(n,)``，越大越优先。

VP-EI（本文主方法，C1）：``α(x) = EI(x) − λ·σ̂(x)``，
``σ̂ = σ / std(σ over candidates)``。**σ 必须归一化**，否则 λ 无法跨 oracle 迁移
（方案 §1 C1）。这里的 std 取"本批候选的总体标准差"，即同一批比较的候选之间
归一化；不跨轮复用，避免历史候选数影响标尺。
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

XI = 0.01  # EI 的探索余量（标准做法，固定不调，避免成为隐藏超参）


def _as_arrays(mu, sigma) -> tuple[np.ndarray, np.ndarray]:
    mu = np.asarray(mu, dtype=np.float64).reshape(-1)
    sigma = np.asarray(sigma, dtype=np.float64).reshape(-1)
    if mu.shape != sigma.shape:
        raise ValueError(f"mu/sigma 形状不一致：{mu.shape} vs {sigma.shape}")
    if not np.all(np.isfinite(mu)):
        raise ValueError("mu 含非有限值")
    if np.any(sigma < 0):
        raise ValueError("sigma 含负值")
    return mu, sigma


class EI:
    """Expected Improvement（最大化口径）。"""

    name = "ei"

    def __init__(self, xi: float = XI):
        self.xi = float(xi)

    def score(self, mu, sigma, best: float) -> np.ndarray:
        mu, sigma = _as_arrays(mu, sigma)
        imp = mu - float(best) - self.xi
        safe = np.where(sigma > 0, sigma, 1.0)
        z = imp / safe
        ei = imp * norm.cdf(z) + safe * norm.pdf(z)
        # sigma=0 时退化为确定性改进，不能沿用上面的 +sigma*phi(0)
        ei = np.where(sigma > 0, ei, np.maximum(imp, 0.0))
        return np.maximum(ei, 0.0)


class UCB:
    """Upper Confidence Bound：``mu + beta·sigma``。"""

    name = "ucb"

    def __init__(self, beta: float = 2.0):
        self.beta = float(beta)

    def score(self, mu, sigma, best: float) -> np.ndarray:
        mu, sigma = _as_arrays(mu, sigma)
        del best  # UCB 不用当前最优
        return mu + self.beta * sigma


class VPEI:
    """Variance-Penalized EI（本文主方法）。

    ``α = EI − λ·σ̂``，``σ̂ = σ / std(σ)``。λ=0 时严格退化为 EI，
    因此主表里 ``vpei(λ=0)`` 必须与 ``ei`` **逐位相同**（单测断言）。
    """

    name = "vp_ei"

    def __init__(self, lam: float = 0.0, xi: float = XI):
        if lam < 0:
            raise ValueError("λ 必须 ≥ 0")
        self.lam = float(lam)
        self._ei = EI(xi=xi)

    def score(self, mu, sigma, best: float) -> np.ndarray:
        mu, sigma = _as_arrays(mu, sigma)
        ei = self._ei.score(mu, sigma, best)
        if self.lam == 0.0:
            return ei
        sd = float(np.std(sigma))
        if not np.isfinite(sd) or sd <= 0:
            return ei
        # 惩罚项按 EI 自身离散度缩放。λ 的含义是"惩罚强度占本步 EI 波动的比例"，
        # 不是绝对量：EI 的量级依赖 oracle（JNK3≈1e-3、QED≈1e-1），若直接减去
        # 单位化的 σ̂（量级 ~1），λ=0.1 时惩罚就比 EI 大两个数量级，argmax 退化为
        # argmin σ —— 实测 λ=0.1/0.5/1.0 三档逐位同解（见 docs/决策_VP-EI惩罚尺度_v1.md）。
        scale = float(np.std(ei))
        if not np.isfinite(scale) or scale <= 0:
            return ei
        return ei - self.lam * (sigma / sd) * scale


#: 方法名 → 构造器。``random`` 不在表内：它不依赖代理统计量，
#: 由 ``molbo.loop`` 直接均匀抽样（否则会变成"用随机效用做 argmax"的假随机）。
ACQ_FACTORY = {
    "ei": lambda lam=0.0, beta=2.0: EI(),
    "ucb": lambda lam=0.0, beta=2.0: UCB(beta=beta),
    "vp_ei": lambda lam=0.0, beta=2.0: VPEI(lam=lam),
}


def make_acq(method: str, lam: float = 0.0, beta: float = 2.0):
    key = method.lower()
    if key not in ACQ_FACTORY:
        raise ValueError(f"未知采集函数 {method!r}；可选 {tuple(ACQ_FACTORY)}")
    return ACQ_FACTORY[key](lam=lam, beta=beta)
