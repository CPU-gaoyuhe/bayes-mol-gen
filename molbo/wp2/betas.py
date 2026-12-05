"""UCB 的 β 选择：只在校准集上选、选定后冻结。

组长裁定（`docs/答复_A待确认清单_20261205.md` §2.2）：

- β 只用 **calibration** 选，选定后冻结，manifest 写 ``beta_selected`` 与
  ``beta_selected_on="calib"``，**测试集上不重选**；
- 若三档 β 的 calib AURC 差异 **< 0.005**（噪声级），**取中间值 1.0** 并在正文报告
  "β 不敏感"，**不挑最好的那个**。

这两条都是为了堵住"看测试集调参"这条路。选 β 的目标量固定为 **calib 上的 AURC**
（越小越好），与主报量 AURC 同向。
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .metrics import aurc, rank_indices

#: β 网格（组长确认）
BETA_GRID = (0.5, 1.0, 2.0)
#: 差异小于此值视为噪声，退到中间值
NOISE_THRESHOLD = 0.005
#: 噪声时采用的中性值
NEUTRAL_BETA = 1.0


def _calib_aurc(mu: np.ndarray, sigma: np.ndarray, hits: np.ndarray, beta: float) -> float:
    order = rank_indices(mu + beta * sigma)
    return float(aurc(hits, order))


def select_beta(
    mu_cal: np.ndarray,
    sigma_cal: np.ndarray,
    hits_cal: np.ndarray,
    *,
    grid: Sequence[float] = BETA_GRID,
    threshold: float = NOISE_THRESHOLD,
) -> Dict[str, object]:
    """在校准集上选 β，返回可写入 manifest 的记录。

    返回键：
    - ``beta``            最终采用值
    - ``on``              恒为 ``"calib"``，供 manifest 标注
    - ``insensitive``     True 表示落在噪声区、退到 1.0
    - ``aurc_by_beta``    各档的 calib AURC，供复核
    - ``spread``          max−min
    """
    mu = np.asarray(mu_cal, dtype=float)
    sigma = np.asarray(sigma_cal, dtype=float)
    hits = np.asarray(hits_cal, dtype=np.int8)
    if not (mu.shape == sigma.shape == hits.shape):
        raise ValueError("mu / sigma / hits 形状必须一致")
    if mu.size == 0:
        raise ValueError("校准集为空，无法选 β")

    table = {float(b): _calib_aurc(mu, sigma, hits, float(b)) for b in grid}
    values = np.array(list(table.values()), dtype=float)
    spread = float(values.max() - values.min())
    best = float(min(table, key=table.get))

    if spread < threshold:
        chosen, insensitive = float(NEUTRAL_BETA), True
    else:
        chosen, insensitive = best, False

    return {
        "beta": chosen,
        "on": "calib",
        "insensitive": insensitive,
        "spread": spread,
        "best_on_calib": best,
        "aurc_by_beta": {str(k): v for k, v in table.items()},
    }
