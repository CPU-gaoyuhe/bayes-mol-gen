"""潜空间策略接口。

分两层
------
- **记账与循环**（budget / scoring / runner）不依赖 torch，现在就能跑、能测；
- **策略网络**（本模块的 :class:`PPOLatentPolicy`）需要 torch，本机装好前保持
  显式 NotImplementedError，契约写在 docstring 里。

这样拆分的好处：组长要验收的「预算事件能否逐笔复算」「断点恢复是否一致」
这些属于第一层，不受 GPU 环境影响，12/09 闸门前可以先过。
"""

from __future__ import annotations

from typing import Any, Dict, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class LatentPolicy(Protocol):
    """策略：从潜空间提案，用奖励更新自己。"""

    name: str

    def propose(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """返回 ``(n, latent_dim)`` 的潜向量。"""
        ...

    def update(self, latents: np.ndarray, rewards: np.ndarray) -> Dict[str, float]:
        """用一批 (潜向量, 奖励) 更新策略，返回可记录的诊断量。"""
        ...

    def state_dict(self) -> Dict[str, Any]:  # pragma: no cover - 接口
        ...


class RandomLatentPolicy:
    """**随机策略**，不学习。

    它有两个用途，都不是"凑数"：
    1. 现在没有 torch，用它把记账 / 去重 / 断点恢复整条链路跑通并测试；
    2. 它是 PPO 的**同预算对照**——在线表要报 Random-online 的结果，
       直接就是这条策略跑出来的。

    分布取标准正态（与 VAE 先验一致），``std`` 可调。
    """

    name = "random_latent"

    def __init__(self, latent_dim: int = 56, std: float = 1.0) -> None:
        self.latent_dim = int(latent_dim)
        self.std = float(std)
        self.calls = 0

    def propose(self, n: int, rng: np.random.Generator) -> np.ndarray:
        self.calls += 1
        return rng.normal(scale=self.std, size=(int(n), self.latent_dim))

    def update(self, latents: np.ndarray, rewards: np.ndarray) -> Dict[str, float]:
        return {"updated": 0.0}

    def state_dict(self) -> Dict[str, Any]:
        return {"type": self.name, "latent_dim": self.latent_dim, "std": self.std}


class PPOLatentPolicy:
    """PPO-latent（**待实现**：需要 torch）。

    实现契约
    --------
    - 状态：``z ~ N(mu_theta, sigma_theta^2 I)``，``latent_dim`` 取 VAE 的 latent 维
      （定稿 §2 写 latent 56 主 / 128 备）；
    - ``propose``：前向出 ``mu, log_std``，采样 ``z``；**同时返回 log-prob**，
      现在的签名装不下，实现时改为返回 ``(z, logp)`` 并同步改 runner；
    - ``update``：用 oracle 标量奖励做回报（不要求 oracle 可微）；
      GAE 或简单回报归一化皆可，具体在预注册里写死；
    - 随机种子必须由 config 给，并写进 manifest；
    - 训练超参来自 JNK3 的 5 个预跑 seed，结果只进附录 A。
    """

    name = "ppo_latent"

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "PPO-latent 需要 torch。装好后实现本类，契约见 docstring；"
            "记账/恢复逻辑（budget/scoring/runner）已就绪，不需要改动。"
        )
