"""PPO-latent 在线生成基线（A 席）。

拆分
----
budget    预算账本（append-only JSONL，可逐笔复算、可断点恢复）
scoring   Oracle 的记账包装（去重 / 有效性 / 缓存 / 失败兜底）
policy    潜空间策略；随机策略现在可用，PPO 需要 torch
controls  在线对照选点器（Random / LSBO-EI / UCB / VP-EI）
vae_backbone  组长的 VAE → contracts.Backbone 适配器
runner    在线循环，产出 RunRecord

先用 ``RandomLatentPolicy`` + ``OnlineRunner`` 把机制跑通，
torch 到位后只需实现 ``PPOLatentPolicy`` 并接上 ``update``，其余不动。
"""

from __future__ import annotations

from .budget import (
    CACHED,
    DUPLICATE,
    FAILED,
    INVALID,
    OK,
    BudgetLedger,
    ChargePolicy,
    Event,
    read_events,
)
from .controls import (
    ACQSelector,
    RandomSelector,
    load_lambda,
    make_online_selector,
)
from .policy import LatentPolicy, PPOLatentPolicy, RandomLatentPolicy
from .vae_backbone import StubVAE, VAEBackbone, load_backbone
from .runner import OnlineRunner, RoundStats
from .scoring import AccountingScorer, BatchOracle, rdkit_key

__all__ = [
    "OK",
    "INVALID",
    "DUPLICATE",
    "CACHED",
    "FAILED",
    "Event",
    "ChargePolicy",
    "BudgetLedger",
    "read_events",
    "AccountingScorer",
    "BatchOracle",
    "rdkit_key",
    "LatentPolicy",
    "RandomLatentPolicy",
    "PPOLatentPolicy",
    "OnlineRunner",
    "RoundStats",
    "ACQSelector",
    "RandomSelector",
    "make_online_selector",
    "load_lambda",
    "VAEBackbone",
    "StubVAE",
    "load_backbone",
]
