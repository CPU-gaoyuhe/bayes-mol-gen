"""``molbo.wp2`` —— WP2 校准-收益（实验 A 席位 4 的写域）。

模块
----
data        TDC 端点加载、指纹、Tanimoto
splits      scaffold 划分载入与验收（12/06 验收工具）
metrics     命中率 / 富集因子 / 每命中成本 / AURC
selectors   随机、μ-top、UCB、校准后 UCB
uq          深度集成、conformal、距离基线（MC-dropout 与证据法待 torch）
run_pilot   单端点先导流水线，产出 RunRecord
"""

from __future__ import annotations

__all__ = ["data", "splits", "metrics", "selectors", "uq"]
