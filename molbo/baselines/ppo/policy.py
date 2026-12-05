"""潜空间策略接口。

分两层
------
- **记账与循环**（budget / scoring / runner）不依赖 torch，任何环境都能跑、能测；
- **策略网络**（本模块的 :class:`PPOLatentPolicy`）需要 torch。

这样拆分的好处：组长要验收的「预算事件能否逐笔复算」「断点恢复是否一致」
属于第一层，不受 GPU 环境影响。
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
    1. 把记账 / 去重 / 断点恢复整条链路跑通并测试；
    2. 作为 PPO 的**同预算对照**——在线表要报 Random-online 的结果，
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
    """潜空间 PPO（torch 实现）。

    为什么是「无状态高斯」
    ----------------------
    生成骨干（VAE）是**冻结**的，策略只负责在潜空间给出提案分布，
    因此这是一个**上下文赌博机**而不是序列决策问题：每个候选 ``z`` 是一个独立动作，
    奖励就是 oracle 对该候选的标量打分。此时 PPO 的正确退化形式就是
    「带信赖域的加权最大似然」——即对 ``z ~ N(mu_theta, sigma_theta^2 I)``
    做 clip 约束的策略梯度。没有任何「状态」可以喂进网络，所以这里不放 MLP：
    ``mu`` 与 ``log_sigma`` 本身就是可学习参数（等价于一个常数输入的网络）。

    更新公式
    --------
    1. 行为策略对数概率 ``logp_old`` 在 ``update()`` 里**用当前参数重算**；
       ``propose()`` 与 ``update()`` 之间参数不变，所以这与采样时的一致，
       并且天然不受 runner 重排候选顺序的影响（选点器会重排）。
    2. 优势 ``A = (R - mean(R)) / (std(R) + eps)``，只用有限奖励（nan 为无效/缓存）。
    3. PPO-clip：``L = -min(r·A, clip(r, 1-ε, 1+ε)·A).mean() - c_ent·H``，``r = exp(logp - logp_old)``。
    4. 熵项按高斯解析式 ``H = Σ (0.5·log(2πe) + log_sigma)``。

    与契约的对应
    ------------
    ``propose`` 只返回 ``z``，不返 logp —— 因为 ``update`` 能无歧义地重算，
    这样 runner 的签名不必为某个策略特化。``state_dict`` 只返回 **JSON 可序列化**的
    摘要（runner 会把它写进 ``run_config.json``），权重用 ``save()/load()`` 单独存。

    参数
    ----
    ``latent_dim`` 必须与所用 VAE 的潜维一致（定稿 §2：56 主 / 128 备）。
    ``seed`` 进 manifest；抽样用独立 torch generator，种子由 runner 的 numpy RNG 派生，
    因此断点恢复时序列可复现。
    """

    name = "ppo_latent"

    def __init__(
        self,
        latent_dim: int = 56,
        *,
        lr: float = 3e-4,
        clip: float = 0.2,
        epochs: int = 4,
        minibatch: int = 64,
        entropy_coef: float = 0.01,
        std_init: float = 1.0,
        max_log_std: float = 2.0,
        min_log_std: float = -3.0,
        seed: int = 0,
        device: str | None = None,
        grad_clip: float = 1.0,
    ) -> None:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "PPOLatentPolicy 需要 torch；当前环境没装。"
                "用 bayes-mol-gen/.venv（含 torch 2.9.1+cu128）或组长 lock 环境。"
            ) from exc

        if latent_dim <= 0:
            raise ValueError("latent_dim 必须为正")
        self.torch = torch
        self.latent_dim = int(latent_dim)
        self.lr = float(lr)
        self.clip = float(clip)
        self.epochs = int(epochs)
        self.minibatch = int(minibatch)
        self.entropy_coef = float(entropy_coef)
        self.seed = int(seed)
        self.max_log_std = float(max_log_std)
        self.min_log_std = float(min_log_std)
        self.grad_clip = float(grad_clip)

        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        torch.manual_seed(self.seed)

        self.mu = torch.nn.Parameter(
            torch.zeros(self.latent_dim, dtype=torch.float32, device=self.device)
        )
        self.log_std = torch.nn.Parameter(
            torch.full(
                (self.latent_dim,),
                float(np.log(std_init)),
                dtype=torch.float32,
                device=self.device,
            )
        )
        self.optimizer = torch.optim.Adam([self.mu, self.log_std], lr=self.lr)
        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(self.seed)

        self.updates = 0
        self.last_loss = float("nan")
        self.last_entropy = float("nan")
        self.last_advantage_mean = float("nan")

    # ------------------------------------------------------------------ #
    def _sigma(self):
        return self.torch.exp(self.log_std.clamp(self.min_log_std, self.max_log_std))

    def _log_prob(self, z):
        """对角高斯的对数密度，``z: (n, d)`` → ``(n,)``。"""
        torch = self.torch
        sigma = self._sigma()
        var = sigma * sigma
        return (
            -0.5 * (((z - self.mu) ** 2) / var).sum(dim=1)
            - torch.log(sigma).sum()
            - 0.5 * self.latent_dim * float(np.log(2 * np.pi))
        )

    def _entropy(self) -> float:
        return float(
            (0.5 * float(np.log(2 * np.pi * np.e)) + self.log_std).sum().item()
        )

    # ------------------------------------------------------------------ #
    def propose(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """从当前策略采样 ``n`` 个潜向量。

        抽样用的 torch generator 种子由 runner 的 numpy RNG 派生，
        这样断点恢复后 RNG 状态延续，候选序列可复现。
        """
        torch = self.torch
        self._gen.manual_seed(int(rng.integers(0, 2**31 - 1)))
        with torch.no_grad():
            eps = torch.randn(
                (int(n), self.latent_dim),
                generator=self._gen,
                device=self.device,
                dtype=torch.float32,
            )
            z = self.mu + self._sigma() * eps
        return z.detach().cpu().numpy()

    def update(self, latents: np.ndarray, rewards: np.ndarray) -> Dict[str, float]:
        """用 (z, 奖励) 做若干轮 PPO-clip 更新；nan 奖励视为无效并剔除。"""
        torch = self.torch
        z_np = np.asarray(latents, dtype=np.float32)
        r_np = np.asarray(rewards, dtype=np.float64)
        if z_np.ndim != 2 or z_np.shape[1] != self.latent_dim:
            raise ValueError(f"latents 形状应为 (n,{self.latent_dim})，实际 {z_np.shape}")
        if r_np.shape[0] != z_np.shape[0]:
            raise ValueError("rewards 与 latents 长度不一致")

        mask = np.isfinite(r_np)
        n_valid = int(mask.sum())
        if n_valid == 0:
            return {"updated": 0.0, "n_valid": 0.0, "loss": float("nan")}

        z = torch.as_tensor(z_np[mask], device=self.device)
        adv_np = r_np[mask]
        adv_np = adv_np - adv_np.mean()
        std = float(adv_np.std())
        if std > 1e-12:
            adv_np = adv_np / (std + 1e-8)
        advantages = torch.as_tensor(adv_np, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            logp_old = self._log_prob(z)

        n = z.shape[0]
        bs = max(1, min(self.minibatch, n))
        losses = []
        for _ in range(max(1, self.epochs)):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                logp = self._log_prob(z[idx])
                ratio = torch.exp(logp - logp_old[idx])
                clipped = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip)
                surrogate = torch.min(ratio * advantages[idx], clipped * advantages[idx])
                entropy = (0.5 * float(np.log(2 * np.pi * np.e)) + self.log_std).sum()
                loss = -surrogate.mean() - self.entropy_coef * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [self.mu, self.log_std], self.grad_clip
                    )
                self.optimizer.step()
                with torch.no_grad():
                    self.log_std.clamp_(self.min_log_std, self.max_log_std)
                losses.append(float(loss.detach().cpu()))

        self.updates += 1
        self.last_loss = float(np.mean(losses)) if losses else float("nan")
        self.last_entropy = self._entropy()
        self.last_advantage_mean = float(advantages.mean().item())
        return {
            "updated": float(len(losses)),
            "n_valid": float(n_valid),
            "loss": self.last_loss,
            "entropy": self.last_entropy,
            "adv_mean": self.last_advantage_mean,
        }

    # ------------------------------------------------------------------ #
    def state_dict(self) -> Dict[str, Any]:
        """**JSON 可序列化**的摘要（runner 会写进 run_config.json）。"""
        return {
            "type": self.name,
            "latent_dim": self.latent_dim,
            "lr": self.lr,
            "clip": self.clip,
            "epochs": self.epochs,
            "minibatch": self.minibatch,
            "entropy_coef": self.entropy_coef,
            "seed": self.seed,
            "device": str(self.device),
            "updates": self.updates,
            "n_params": int(self.mu.numel() + self.log_std.numel()),
        }

    def save(self, path) -> None:
        """权重单独落盘（不进 run_config）。"""
        self.torch.save(
            {
                "mu": self.mu.detach().cpu(),
                "log_std": self.log_std.detach().cpu(),
                "state": self.state_dict(),
            },
            path,
        )

    def load(self, path) -> None:
        payload = self.torch.load(path, map_location=self.device, weights_only=True)
        with self.torch.no_grad():
            self.mu.copy_(payload["mu"].to(self.device))
            self.log_std.copy_(payload["log_std"].to(self.device))
        self.updates = int(payload.get("state", {}).get("updates", 0))
