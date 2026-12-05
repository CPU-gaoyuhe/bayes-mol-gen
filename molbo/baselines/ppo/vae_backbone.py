"""把组长的 VAE 接成 ``contracts.Backbone``。

为什么不直接写一个 VAE
----------------------
组长 12/05 答复 §1.2 明确规定：VAE 本体是 **E1 的交付物**（`molbo/gen/vae.py`，
12/06 晚给骨架、12/08 给正式 ckpt），并且

> A 必须 ``from molbo.gen.vae import load_vae``，**不许自己写一份编码器**——
> 池化与在线两张表若用了不同编码器，``ckpt_sha256`` 就失去意义。

所以本模块**只做适配**：把 ``VAE``（``encode`` / ``decode`` / ``latent_dim`` /
``ckpt_sha256``）翻译成 ``contracts.Backbone``（``encode`` / ``decode`` / ``sample`` /
``checkpoint_sha256``）。两者差一个 ``sample``（从先验抽样）和 ``encode`` 的返回值形状。

在正式 VAE 到位前
-----------------
:class:`StubVAE` 提供同接口的替身，用于把整条链路（策略 → 解码 → 记账 → 恢复）
先测通。它**不是**生成模型，产出的分子始终来自一张固定表，只验证机制。

契约对齐
--------
- ``contracts.Backbone.decode`` 返回 ``list[str]``，解不出的位置给 ``''``；
  ``AccountingScorer`` 会把 ``''`` 判成 ``invalid`` 并**记事件但不计费**，
  这正是组长要的「合法率可从日志复算」。
- ``encode`` 只取 VAE 的 ``mu``（``Backbone`` 协议没有 logvar 的位置）。
"""

from __future__ import annotations

from typing import Any, List, Sequence

import numpy as np

PRIOR = "standard_normal"


class VAEBackbone:
    """``molbo.gen.vae.VAE`` → ``contracts.Backbone`` 的适配器。"""

    def __init__(self, vae: Any, *, latent_dim: int | None = None) -> None:
        self.vae = vae
        vae_dim = getattr(vae, "latent_dim", None)
        if vae_dim is None:
            if latent_dim is None:
                raise ValueError(
                    "VAE 没有 latent_dim 属性时必须显式给 latent_dim；"
                    "定稿 §2：GRU VAE latent 56 主 / 128 备。"
                )
            vae_dim = latent_dim
        self.latent_dim = int(vae_dim)
        if latent_dim is not None and int(latent_dim) != self.latent_dim:
            raise ValueError(
                f"latent_dim 不一致：调用方给 {latent_dim}，VAE 报 {self.latent_dim}。"
                "潜维对不上会让策略与骨干的接口静默错位。"
            )

    # ------------------------------------------------------------------ #
    @property
    def checkpoint_sha256(self) -> str:
        """权重指纹，进 manifest；空字符串表示未知（不静默编一个）。"""
        value = getattr(self.vae, "ckpt_sha256", "")
        return str(value or "")

    def encode(self, smiles: Sequence[str]) -> np.ndarray:
        """返回后验均值 ``mu``，``(n, latent_dim) float32``。"""
        out = self.vae.encode(list(smiles))
        if isinstance(out, tuple):
            mu = out[0]
        else:  # 某些实现只返回 mu
            mu = out
        mu = np.asarray(mu, dtype=np.float32)
        if mu.ndim != 2 or mu.shape[1] != self.latent_dim:
            raise ValueError(
                f"VAE.encode 返回形状 {mu.shape}，期望 (n, {self.latent_dim})"
            )
        return mu

    def decode(self, z: np.ndarray) -> List[str]:
        """``(n, latent_dim)`` → ``n`` 条 SMILES；解不出的位置为 ``''``。"""
        z = np.asarray(z, dtype=np.float32)
        if z.ndim != 2:
            raise ValueError(f"z 应为二维，实际 {z.shape}")
        if z.shape[1] != self.latent_dim:
            raise ValueError(f"z 的潜维 {z.shape[1]} 与 VAE 的 {self.latent_dim} 不符")
        out = self.vae.decode(z)
        if len(out) != z.shape[0]:
            raise ValueError(
                f"VAE.decode 返回 {len(out)} 条，与入参 {z.shape[0]} 不符"
            )
        return [s if isinstance(s, str) else "" for s in out]

    def sample(self, n: int, rng: Any = None) -> List[str]:
        """从先验 ``N(0, I)`` 抽样再解码，等价于 ``VAE`` 的原生采样。"""
        rng = rng if rng is not None else np.random.default_rng(0)
        n = int(n)
        z = rng.standard_normal((n, self.latent_dim)).astype(np.float32)
        return self.decode(z)

    def state_dict(self) -> dict:
        return {
            "type": "vae_backbone",
            "prior": PRIOR,
            "latent_dim": self.latent_dim,
            "ckpt_sha256": self.checkpoint_sha256,
        }


def load_backbone(ckpt_path: str, *, latent_dim: int | None = None) -> VAEBackbone:
    """加载组长的 VAE 并包成 ``Backbone``。

    ``molbo.gen.vae`` 尚未交付时给出明确提示，不静默退化到随机骨干。
    """
    try:
        from molbo.gen.vae import load_vae  # 组长的模块，不在本席写域内
    except ImportError as exc:
        raise RuntimeError(
            "找不到 molbo.gen.vae.load_vae —— 该模块由组长交付"
            "（答复 §1.2：12/06 晚给骨架、12/08 给正式 ckpt）。\n"
            "在此之前可用 StubVAE 测通链路，但产出必须标 pilot。"
        ) from exc
    vae = load_vae(str(ckpt_path))
    return VAEBackbone(vae, latent_dim=latent_dim)


class StubVAE:
    """**测试替身**，不是生成模型。

    实现与 :class:`VAEBackbone` 期望完全相同的接口，把潜向量的前两维确定性地映射到
    一张固定 SMILES 表，用于在没有正式 VAE 时跑通「策略 → 解码 → 记账 → 恢复」全链路。
    产出的分子与潜向量没有化学意义上的关系，**不能用于任何结论**。
    """

    def __init__(
        self,
        smiles: Sequence[str],
        *,
        latent_dim: int = 56,
        ckpt_sha256: str = "stub",
    ) -> None:
        if not smiles:
            raise ValueError("StubVAE 需要非空的 SMILES 表")
        self.table = list(smiles)
        self.latent_dim = int(latent_dim)
        self.ckpt_sha256 = str(ckpt_sha256)

    def _index(self, z: np.ndarray) -> np.ndarray:
        key = np.abs(z[:, 0]) * 1_000_003 + np.abs(z[:, 1]) * 97
        return (key.astype(np.int64)) % len(self.table)

    def encode(self, smiles: Sequence[str]):
        n = len(smiles)
        mu = np.zeros((n, self.latent_dim), dtype=np.float32)
        logvar = np.zeros((n, self.latent_dim), dtype=np.float32)
        for i, smi in enumerate(smiles):
            try:
                idx = self.table.index(smi)
            except ValueError:
                idx = 0
            mu[i, 0] = idx / len(self.table)
        return mu, logvar

    def decode(self, z: np.ndarray) -> List[str]:
        z = np.asarray(z, dtype=np.float32)
        idx = self._index(z)
        return [self.table[int(i)] for i in idx]
