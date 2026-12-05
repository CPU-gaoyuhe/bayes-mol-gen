"""SMILES VAE backbone (M2).

Design notes
------------
* Character-level tokenizer; vocab built from the training corpus, sorted for
  determinism, persisted next to the checkpoint so decode is reproducible.
* ChemVAE-style conv encoder / transposed-conv decoder with teacher forcing.
* Loss = masked cross-entropy + beta * KL, beta ramped linearly over the first
  ``warmup`` steps (standard practice to avoid posterior collapse).
* Deterministic given (data, seed): no dropout, no randomness at eval time.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, GO, EOS, UNK = "<pad>", "<go>", "<eos>", "<unk>"
SPECIALS = (PAD, GO, EOS, UNK)


# --------------------------------------------------------------------------- #
# tokenizer
# --------------------------------------------------------------------------- #
class SmilesTokenizer:
    """Character-level tokenizer with a frozen vocab."""

    def __init__(self, chars: Sequence[str] | None = None, pad_len: int = 120):
        if chars is None:
            raise ValueError("vocab characters are required")
        self.chars = list(chars)
        self.itos = list(SPECIALS) + self.chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.pad_len = pad_len
        self.pad_id = self.stoi[PAD]
        self.go_id = self.stoi[GO]
        self.eos_id = self.stoi[EOS]
        self.unk_id = self.stoi[UNK]

    @classmethod
    def build(cls, smiles: Iterable[str], pad_len: int = 120) -> "SmilesTokenizer":
        chars = sorted({ch for s in smiles for ch in s if ch not in SPECIALS})
        # guard against odd unicode; the corpus is ASCII SMILES
        chars = [c for c in chars if ord(c) < 128]
        return cls(chars, pad_len=pad_len)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, s: str) -> list[int]:
        ids = [self.stoi.get(c, self.unk_id) for c in s[: self.pad_len - 2]]
        return [self.go_id] + ids + [self.eos_id]

    def decode(self, ids: Sequence[int]) -> str:
        out = []
        for i in ids:
            if i == self.eos_id:
                break
            if i in (self.go_id, self.pad_id):
                continue
            out.append(self.itos[i] if 0 <= i < len(self.itos) else UNK)
        return "".join(out)

    def to_json(self) -> dict:
        return {"chars": self.chars, "pad_len": self.pad_len}

    @classmethod
    def from_json(cls, d: dict) -> "SmilesTokenizer":
        return cls(d["chars"], pad_len=d["pad_len"])

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "SmilesTokenizer":
        with open(path, encoding="utf-8") as f:
            return cls.from_json(json.load(f))


def collate(smiles: Sequence[str], tok: SmilesTokenizer) -> torch.Tensor:
    """Pad a batch to the tokenizer's fixed width.

    A *fixed* width is required: the conv encoder flattens to ``hidden * 15``, so
    every sample must reach the decoder at the same length (see ``pad_len``).
    """
    width = tok.pad_len
    enc = [tok.encode(s) for s in smiles]
    out = torch.full((len(enc), width), tok.pad_id, dtype=torch.long)
    for i, e in enumerate(enc):
        e = e[:width]
        out[i, : len(e)] = torch.tensor(e, dtype=torch.long)
    return out


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
@dataclass
class VAEConfig:
    vocab_size: int
    latent: int = 56
    emb: int = 64
    hidden: int = 320
    dropout: float = 0.0
    beta: float = 0.1
    warmup_steps: int = 2000


class SmilesVAE(nn.Module):
    def __init__(self, cfg: VAEConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        self.emb = nn.Embedding(cfg.vocab_size, cfg.emb, padding_idx=0)
        self.enc = nn.Sequential(
            nn.Conv1d(cfg.emb, h, 9, stride=2, padding=4),
            nn.ReLU(),
            nn.Conv1d(h, h, 9, stride=2, padding=4),
            nn.ReLU(),
            nn.Conv1d(h, h, 9, stride=2, padding=4),
            nn.ReLU(),
        )
        self.enc_flat = h * 15  # 120 -> ceil(120/8) ~ 15
        self.fc_mu = nn.Linear(self.enc_flat, cfg.latent)
        self.fc_logvar = nn.Linear(self.enc_flat, cfg.latent)
        # AR decoder: z is injected at every step and also initialises the state.
        # A prefix-free (non-AR) decoder memorises the sequence in z and cannot
        # keep ring closures consistent, so its prior samples are ~0.2% valid.
        self.fc_dec_in = nn.Linear(cfg.latent, cfg.emb)
        self.fc_h = nn.Linear(cfg.latent, h)
        self.gru = nn.GRU(cfg.emb, h, batch_first=True)
        self.fc_out = nn.Linear(h, cfg.vocab_size)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.emb(x).transpose(1, 2)
        h = self.enc(h).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparam(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() and logvar.numel() == 0:  # pragma: no cover
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def init_state(self, z: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.fc_h(z)).unsqueeze(0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparam(mu, logvar)
        # position k sees tokens 0..k and predicts token k+1: real teacher forcing
        inp = self.emb(x[:, :-1]) + self.fc_dec_in(z).unsqueeze(1)
        out, _ = self.gru(inp, self.init_state(z))
        return self.fc_out(out), mu, logvar

    @torch.no_grad()
    def sample_tokens(self, n: int, device: torch.device, max_len: int = 120,
                      temperature: float = 1.0, greedy: bool = False,
                      go_id: int = 1, z: torch.Tensor | None = None) -> torch.Tensor:
        """Autoregressively decode; returns tokens of shape ``(n, max_len - 1)``.

        ``z`` defaults to prior noise, i.e. unconditional sampling. Pass an
        explicit ``(n, latent_dim)`` tensor to decode *specific* latents; that is
        the only form with a well-defined meaning downstream, because
        ``decode(z)`` has to be deterministic for a given ``z``.
        """
        self.eval()
        width = max_len - 1
        if z is None:
            z = torch.randn(n, self.cfg.latent, device=device)
        else:
            z = z.to(device=device, dtype=torch.get_default_dtype())
            if z.ndim != 2 or z.shape[1] != self.cfg.latent:
                raise ValueError(
                    f"z 形状须为 (n, {self.cfg.latent})，实际={tuple(z.shape)}"
                )
            n = int(z.shape[0])
        z_in = self.fc_dec_in(z).unsqueeze(1)          # (n, 1, emb)
        state = self.init_state(z)
        cur = torch.full((n,), go_id, dtype=torch.long, device=device)
        rows = []
        for _ in range(width):
            inp = self.emb(cur).unsqueeze(1) + z_in     # (n, 1, emb)
            out, state = self.gru(inp, state)
            logits = self.fc_out(out[:, 0])             # (n, V)
            if greedy:
                cur = logits.argmax(dim=-1)
            else:
                probs = F.softmax(logits / max(temperature, 1e-3), dim=-1)
                cur = torch.multinomial(probs, 1).squeeze(-1)
            rows.append(cur)
        return torch.stack(rows, dim=1)                 # (n, width)


def vae_loss(logits: torch.Tensor, target: torch.Tensor, mu: torch.Tensor,
             logvar: torch.Tensor, beta: float, pad_id: int = 0) -> tuple[torch.Tensor, dict]:
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1),
                         ignore_index=pad_id, reduction="mean")
    kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
    total = ce + beta * kl
    return total, {"ce": ce.detach().item(), "kl": kl.detach().item()}


@torch.no_grad()
def validity_rate(model: SmilesVAE, tok: SmilesTokenizer, n: int, device: torch.device,
                  temperature: float = 0.8, greedy: bool = True) -> float:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    model.eval()
    tokens = model.sample_tokens(n, device, temperature=temperature, greedy=greedy)
    ok = 0
    for row in tokens:
        smi = tok.decode(row.tolist())
        if not smi:
            continue
        m = Chem.MolFromSmiles(smi)
        if m is not None and m.GetNumAtoms() > 0:
            ok += 1
    return ok / n


# --------------------------------------------------------------------------- #
# inference contract
# --------------------------------------------------------------------------- #
# A 席的 molbo/baselines/ppo/vae_backbone.py 只依赖下面这 5 条：
#   load_vae(ckpt_path)  -> VAE
#   VAE.encode(smiles)   -> (mu, logvar)   形状 (n, latent_dim) float32
#   VAE.decode(z)        -> list[str]      长度恒等于 len(z)，解不出给 ''
#   VAE.latent_dim       -> int
#   VAE.ckpt_sha256      -> str            空串 = 未知
# 不要改动这些语义：池化表与在线表若用了不同编码器，ckpt_sha256 就失去意义。


def sha256_of(path: str) -> str:
    """文件的字节级 sha256 —— 写进 RunRecord.ckpt_sha256 的值。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class VAE:
    """A trained VAE exposed through the 5-method inference contract."""

    def __init__(self, model: SmilesVAE, tok: SmilesTokenizer,
                 ckpt_sha256: str, device: str = "cpu"):
        self.model = model
        self.tok = tok
        self._ckpt_sha256 = str(ckpt_sha256 or "")
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @property
    def latent_dim(self) -> int:
        return int(self.model.cfg.latent)

    @property
    def ckpt_sha256(self) -> str:
        return self._ckpt_sha256

    @torch.no_grad()
    def encode(self, smiles: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """SMILES -> (mu, logvar)，两者均为 ``(n, latent_dim) float32``。"""
        seq = [str(s) for s in smiles]
        if not seq:
            empty = np.zeros((0, self.latent_dim), dtype=np.float32)
            return empty, empty.copy()
        x = collate(seq, self.tok).to(self.device)
        mu, logvar = self.model.encode(x)
        return (mu.cpu().numpy().astype(np.float32),
                logvar.cpu().numpy().astype(np.float32))

    @torch.no_grad()
    def decode(self, z: np.ndarray) -> list[str]:
        """Latents -> SMILES；长度恒等于 ``len(z)``，解不出给空串。"""
        arr = np.asarray(z, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.latent_dim:
            raise ValueError(
                f"z 形状须为 (n, {self.latent_dim})，实际={tuple(arr.shape)}"
            )
        if len(arr) == 0:
            return []
        zt = torch.from_numpy(np.ascontiguousarray(arr))
        tokens = self.model.sample_tokens(
            len(zt), self.device, max_len=self.tok.pad_len,
            greedy=True, go_id=self.tok.go_id, z=zt,
        )
        # 逐行解码、长度对齐；解不出的给空串，绝不 drop —— 否则潜向量与分子错位。
        # 空串交给记账层判 invalid：记事件、不计费，合法率才能从日志复算。
        return [self.tok.decode(row.tolist()) for row in tokens]

    @torch.no_grad()
    def sample(self, n: int, rng: np.random.Generator) -> list[str]:
        """无条件采样。``rng`` 故意设为必填。

        默认一个固定种子会让每次调用返回同一批分子（探索静默失效）；默认无种子
        又会毁掉可复现性。两者都不接受，所以调用方必须显式给 rng。
        """
        z = rng.standard_normal((int(n), self.latent_dim)).astype(np.float32)
        return self.decode(z)

    def __repr__(self) -> str:
        return (f"VAE(latent_dim={self.latent_dim}, vocab={len(self.tok)}, "
                f"ckpt_sha256={self._ckpt_sha256[:12]}…)")


def load_vae(ckpt_path: str, device: str = "cpu") -> VAE:
    """加载 ``scripts/train_vae.py`` 产出的 ckpt。"""
    path = os.path.abspath(str(ckpt_path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"VAE ckpt 不存在：{path}")
    # torch>=2.6 的 weights_only 默认 True，会拒绝含 config/tok 的 dict。
    # 这里只加载本仓库 train_vae.py 产出的 ckpt，不接受外部来源文件。
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model", "config", "tok"):
        if key not in ckpt:
            raise ValueError(f"ckpt 缺少字段 {key!r}：{path}")
    cfg = VAEConfig(**ckpt["config"])
    tok = SmilesTokenizer.from_json(ckpt["tok"])
    model = SmilesVAE(cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    return VAE(model, tok, sha256_of(path), device=device)


__all__ = [
    "PAD", "GO", "EOS", "UNK", "SPECIALS",
    "SmilesTokenizer", "collate",
    "VAEConfig", "SmilesVAE", "vae_loss", "validity_rate",
    "VAE", "load_vae", "sha256_of",
]
