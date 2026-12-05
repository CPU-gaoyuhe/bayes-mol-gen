"""WP2 收益指标：命中率、富集因子、每命中成本、风险—覆盖 AUC。

所有指标都是**纯函数**，输入是已经排好序的命中向量，便于逐条手算复核。

平局规则（需要组长冻结，默认取确定性规则）
------------------------------------------
``rank_indices`` 用稳定排序：分数降序，**分数相同按行号升序**。
这意味着同分时总是选低行号——可复现、可手算，不引入随机性。
若组长要求同分随机，改 ``tie_seed`` 走 ``rank_indices(..., tie_seed=...)``。

零命中
------
``cost_per_hit`` 在 0 命中时返回 ``inf``（不返回 NaN、不返回 K），
同时输出 ``n_hits`` 与 ``zero_hit`` 供表格标注。这是 A 席预设口径，
最终以组长冻结为准。
"""

from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np


def hit_vector(
    y: np.ndarray,
    task: str,
    *,
    threshold: float | None = None,
    direction: str = "ge",
    positive: int = 1,
) -> np.ndarray:
    """把标签转成 0/1 命中向量。

    - ``task="classification"``：``y == positive`` 为命中。
    - ``task="regression"``：**必须**给 ``threshold``，否则报错——
      Caco2 的单位与命中阈值尚未核定，不许默默取中位数当阈值。
      ``direction="ge"`` 表示标签越大越好，``"le"`` 反之。
    """
    y = np.asarray(y, dtype=float)
    if task == "classification":
        return (y == positive).astype(np.int8)
    if task == "regression":
        if threshold is None:
            raise ValueError("回归任务必须显式给 threshold（Caco2 阈值尚未冻结）")
        if direction not in ("ge", "le"):
            raise ValueError(f"direction 只能是 ge/le，实际 {direction!r}")
        mask = y >= threshold if direction == "ge" else y <= threshold
        return mask.astype(np.int8)
    raise ValueError(f"未知 task={task!r}")


def rank_indices(scores: Sequence[float], tie_seed: int | None = None) -> np.ndarray:
    """按分数降序给出选择顺序（返回下标）。

    ``tie_seed is None`` 时同分按原顺序（稳定），否则同分内部按该种子随机打乱。
    """
    scores = np.asarray(scores, dtype=float)
    if np.isnan(scores).any():
        raise ValueError("排序分数含 NaN；请在预测阶段处理，不要带进指标")
    idx = np.arange(scores.size)
    if tie_seed is None:
        return idx[np.argsort(-scores, kind="stable")]
    keys = np.random.default_rng(tie_seed).random(scores.size)
    return idx[np.lexsort((keys, -scores))]


def evaluate_at_k(hits: np.ndarray, order: np.ndarray, k: int) -> Dict[str, float]:
    """在给定选择顺序下，取前 ``k`` 个的收益指标。"""
    hits = np.asarray(hits, dtype=np.int8)
    n = hits.size
    if not 0 < k <= n:
        raise ValueError(f"K={k} 超出可评价分子数 {n}")
    chosen = order[:k]
    n_hits = int(hits[chosen].sum())
    base = float(hits.mean()) if n else math.nan
    hit_rate = n_hits / k
    ef = hit_rate / base if base > 0 else math.nan
    return {
        "k": int(k),
        "n_evaluable": int(n),
        "n_hits": n_hits,
        "hit_rate": hit_rate,
        "enrichment_factor": ef,
        "cost_per_hit": (k / n_hits) if n_hits else math.inf,
        "precision_at_k": hit_rate,
        "recall_at_k": (n_hits / int(hits.sum())) if hits.sum() else math.nan,
        "zero_hit": int(n_hits == 0),
    }


def risk_coverage(hits: np.ndarray, order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """风险—覆盖率曲线：覆盖率 c 处的风险 = 前 c 个里的未命中比例。"""
    hits = np.asarray(hits, dtype=np.int8)[order]
    n = hits.size
    coverage = np.arange(1, n + 1) / n
    risk = 1.0 - np.cumsum(hits) / np.arange(1, n + 1)
    return coverage, risk


def aurc(hits: np.ndarray, order: np.ndarray) -> float:
    """风险—覆盖曲线下面积（越小越好）。

    与随机排序比较得到 ``excess_aurc``；负数表示优于随机。
    """
    _, risk = risk_coverage(hits, order)
    return float(np.mean(risk))


def summarize(hits: np.ndarray, order: np.ndarray, ks: Sequence[int]) -> Dict[str, object]:
    """一次给出多个 K 的指标，外加 AURC。"""
    hits = np.asarray(hits, dtype=np.int8)
    n = hits.size
    rows = {}
    for k in ks:
        if k > n:
            rows[int(k)] = {"k": int(k), "skipped": "K 超过可评价分子数", "n_evaluable": int(n)}
            continue
        rows[int(k)] = evaluate_at_k(hits, order, int(k))
    # 随机排序的期望风险—覆盖 AUC = 1 - 基线阳性率（不是基线阳性率本身）。
    # 组长 2026-12-05 修正：原实现把 aurc_random 写成 hits.mean()，
    # 导致读者用 ``aurc - aurc_random`` 手算出的数与 ``excess_aurc`` 对不上。
    base = float(hits.mean()) if n else math.nan
    aurc_random = (1.0 - base) if n else math.nan
    return {
        "at_k": rows,
        "aurc": aurc(hits, order),
        "aurc_random": aurc_random,
        "excess_aurc": aurc(hits, order) - aurc_random,
        "n_positives": int(hits.sum()),
        "n_evaluable": int(n),
        "base_rate": float(hits.mean()) if n else math.nan,
        "ef_ceiling": (1.0 / float(hits.mean())) if hits.mean() > 0 else math.nan,
    }
