"""WP2 四种选点策略。

统一签名 ``(mu, sigma, k, ...) -> np.ndarray``（返回选中下标，长度 k，按优先级排序）。
组长的契约是 ``Acq.score(mu, sigma, best)``，但 WP2 是**离线标注预算**问题，
没有 ``best``（尚未观测任何标签），因此这里用独立签名，不冒充 ``Acq``。

平局一律交给 :func:`molbo.wp2.metrics.rank_indices`，全组共用一套规则。
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .metrics import rank_indices


def _check_k(n: int, k: int) -> int:
    """K 必须在 (0, n] 内；越界要让调用方看见，不许静默返回短数组。"""
    k = int(k)
    if not 0 < k <= n:
        raise ValueError(f"K={k} 超出候选数 {n}")
    return k


def random_order(n: int, *, seed: int) -> np.ndarray:
    """随机基线用的**排序**（不是子集）。

    返回 ``n`` 的完整排列；前 ``k`` 个就是随机抽中的 ``k`` 个。
    必须用这个函数而不是 ``random_select(...)[:k]``——后者返回的是**已排序**的
    下标集合，直接当前缀用等于「总选行号最小的 k 个」，会把随机基线悄悄变成
    「按行号顺序」，若行号与结构/标签相关就会系统性偏离 50%。
    """
    n = int(n)
    if n <= 0:
        raise ValueError("n 必须为正")
    return np.random.default_rng(seed).permutation(n)


def random_select(
    mu: Sequence[float],
    sigma: Sequence[float],
    k: int,
    *,
    seed: int,
    tie_seed: Optional[int] = None,
) -> np.ndarray:
    """① 随机：不看得分，均匀抽样（无放回）。"""
    n = len(mu)
    k = _check_k(n, k)
    return np.sort(np.random.default_rng(seed).choice(n, size=k, replace=False))


def mu_top(
    mu: Sequence[float],
    sigma: Sequence[float],
    k: int,
    *,
    tie_seed: Optional[int] = None,
) -> np.ndarray:
    """② μ-top：纯利用，只看预测均值。"""
    k = _check_k(len(mu), k)
    return rank_indices(mu, tie_seed=tie_seed)[:k]


def ucb(
    mu: Sequence[float],
    sigma: Sequence[float],
    k: int,
    *,
    beta: float,
    tie_seed: Optional[int] = None,
) -> np.ndarray:
    """③ UCB(μ+βσ)：未校准的不确定性加 bonus。"""
    k = _check_k(len(mu), k)
    score = np.asarray(mu, dtype=float) + beta * np.asarray(sigma, dtype=float)
    return rank_indices(score, tie_seed=tie_seed)[:k]


def calibrated_ucb(
    mu: Sequence[float],
    sigma_cal: Sequence[float],
    k: int,
    *,
    beta: float,
    tie_seed: Optional[int] = None,
) -> np.ndarray:
    """④ 校准后 UCB：σ 换成 conformal 校准后的宽度再代入。

    ``sigma_cal`` 必须由 :class:`molbo.wp2.uq.ConformalCalibrator` 在 **calib 集**上
    拟合后，再作用到 test 上产生；不许用 test 自己校准。
    """
    k = _check_k(len(mu), k)
    score = np.asarray(mu, dtype=float) + beta * np.asarray(sigma_cal, dtype=float)
    return rank_indices(score, tie_seed=tie_seed)[:k]


#: 策略名 → 构造函数，供 pipeline 与 config 对接
SELECTORS = {
    "random": random_select,
    "mu_top": mu_top,
    "ucb": ucb,
    "calibrated_ucb": calibrated_ucb,
}
