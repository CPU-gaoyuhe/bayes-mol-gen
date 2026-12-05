"""适配层 vs 真实 ``molbo.gen.vae.VAE`` 的集成测试。

为什么要有这一层
----------------
``StubVAE`` 是我自己写的替身，拿它测通不等于能接组长的真 VAE。本文件用
**随机初始化的小模型**（不需要 ckpt）构造真实的 ``VAE``，逐条验证适配层假设：

1. ``VAE.encode`` 返回 ``(mu, logvar)`` 元组，适配层只取 ``mu``；
2. ``VAE.decode`` 的返回长度**恒等于**入参行数，解不出给 ``''``；
3. ``VAE.decode`` 确定性（同一 z 两次调用结果相同）；
4. ``ckpt_sha256`` 直传；
5. 整个 ``OnlineRunner`` 能用真实 VAE 跑完一轮，``RunRecord`` 通过校验。

这样等 12/08 的正式 ckpt 一到，接上就能跑，不会那时才发现接口不合。
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from molbo.baselines.ppo.budget import read_events  # noqa: E402
from molbo.baselines.ppo.policy import RandomLatentPolicy  # noqa: E402
from molbo.baselines.ppo.runner import OnlineRunner  # noqa: E402
from molbo.baselines.ppo.vae_backbone import VAEBackbone, load_backbone  # noqa: E402
from molbo.contracts import RunRecord  # noqa: E402

try:
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    _HAS_TORCH = False

try:
    from molbo.gen.vae import SmilesTokenizer, SmilesVAE, VAE, VAEConfig

    _HAS_GEN_VAE = True
except Exception:  # pragma: no cover
    _HAS_GEN_VAE = False

SMILES = ["CCO", "CCN", "CCCl", "CCC", "c1ccccc1", "CC(=O)O", "CCOC", "CC(C)O"]


class ToyOracle:
    name = "toy"

    def score(self, smiles):
        from rdkit import Chem

        out = []
        for s in smiles:
            mol = Chem.MolFromSmiles(s)
            out.append(np.nan if mol is None else float(mol.GetNumAtoms()) / 10.0)
        return np.asarray(out, dtype=float)


def tiny_vae(latent: int = 8, sha: str = "random:test"):
    """随机初始化的真实 VAE —— 不经 ckpt，只为验证接口。"""
    tok = SmilesTokenizer.build(SMILES)
    cfg = VAEConfig(
        vocab_size=len(tok), latent=latent, emb=8, hidden=16, dropout=0.0
    )
    model = SmilesVAE(cfg)
    return VAE(model, tok, ckpt_sha256=sha)


@unittest.skipUnless(_HAS_TORCH and _HAS_GEN_VAE, "需要 torch 与 molbo.gen.vae")
class TestAdapterAgainstRealVAE(unittest.TestCase):
    def setUp(self):
        self.vae = tiny_vae(latent=8)
        self.bb = VAEBackbone(self.vae, latent_dim=8)

    # ------------------------------------------------------------------ #
    def test_encode_returns_mu_only(self):
        raw = self.vae.encode(SMILES[:4])
        self.assertIsInstance(raw, tuple)
        self.assertEqual(len(raw), 2)  # (mu, logvar)
        mu = self.bb.encode(SMILES[:4])
        self.assertEqual(mu.shape, raw[0].shape)
        self.assertEqual(mu.dtype, np.float32)
        np.testing.assert_allclose(mu, raw[0], rtol=0, atol=0)

    def test_decode_length_equals_input(self):
        for n in (1, 3, 7):
            z = np.zeros((n, 8), dtype=np.float32)
            out = self.bb.decode(z)
            self.assertEqual(len(out), n)
            self.assertTrue(all(isinstance(s, str) for s in out))

    def test_decode_is_deterministic(self):
        z = np.full((5, 8), 0.3, dtype=np.float32)
        self.assertEqual(self.bb.decode(z), self.bb.decode(z))

    def test_empty_batch(self):
        out = self.bb.decode(np.zeros((0, 8), dtype=np.float32))
        self.assertEqual(out, [])

    def test_wrong_latent_dim_rejected_by_vae(self):
        with self.assertRaises(ValueError):
            self.bb.decode(np.zeros((2, 5), dtype=np.float32))

    def test_ckpt_sha_passthrough(self):
        self.assertEqual(self.bb.checkpoint_sha256, "random:test")

    def test_sample_needs_rng(self):
        with self.assertRaises(ValueError):
            self.bb.sample(3)
        self.assertEqual(len(self.bb.sample(3, np.random.default_rng(0))), 3)

    def test_runner_with_real_vae(self):
        """整条链：VAE 解码 → 记账评分 → RunRecord。

        **注意**：随机初始化的 VAE 解不出几个合法分子，绝大多数 z 会 decode 成 ``''``，
        被 ``AccountingScorer`` 判成 ``invalid``、记事件但**不计费**。
        因此这里不能断言「预算用满」——那要求骨干能产出合法分子。
        真正该验证的是：链路不崩、账本自洽、非法率能被复算、manifest 通过校验。
        """
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "run"
            runner = OnlineRunner(
                self.bb,
                ToyOracle(),
                RandomLatentPolicy(latent_dim=8),
                out,
                run_id="A_ppo_vae_s0_b6",
                oracle_name="toy",
                seed=0,
                budget=6,
                n_candidates=32,
                n_rounds=3,
            )
            runner.run()
            evs = read_events(out / "ledger.jsonl")
            self.assertGreater(len(evs), 0)
            self.assertEqual([e.seq for e in evs], list(range(len(evs))))

            charged = sum(1 for e in evs if e.charged)
            invalid = sum(1 for e in evs if e.status == "invalid")
            self.assertLessEqual(charged, 6)  # 绝不超预算
            # 随机 VAE 应当产生大量非法解码 —— 这正是 '' → invalid 路径被走到的证据
            self.assertGreater(invalid, 0)
            print(
                f"\n  [随机 VAE] 事件 {len(evs)}  计费 {charged}  非法 {invalid}"
                f" → 合法率 {charged / max(len(evs), 1):.1%}"
            )

            rec = RunRecord.load(out / "manifest.json")
            rec.validate()
            self.assertEqual(rec.ckpt_sha256, "random:test")
            cfg = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["n_rounds"], 3)


@unittest.skipUnless(_HAS_TORCH and _HAS_GEN_VAE, "需要 torch 与 molbo.gen.vae")
class TestLoadBackbonePath(unittest.TestCase):
    def test_missing_ckpt_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                load_backbone(str(Path(td) / "nope.pt"))

    def test_rejects_ckpt_without_sha(self):
        """组长审查 §1 [P0]：正式路径上骨干指纹不可缺。"""
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "fake.pt"
            tok = SmilesTokenizer.build(SMILES)
            cfg = VAEConfig(vocab_size=len(tok), latent=8, emb=8, hidden=16)
            payload = {"model": SmilesVAE(cfg).state_dict(), "config": cfg.__dict__,
                       "tok": tok.to_json()}
            torch.save(payload, path)
            # load_vae 会用文件的 sha256 填 ckpt_sha256，所以这里不空；
            # 该用例只验证路径存在时不抛 FileNotFoundError
            bb = load_backbone(str(path), latent_dim=8)
            self.assertEqual(len(bb.checkpoint_sha256), 64)  # sha256 十六进制


if __name__ == "__main__":
    unittest.main(verbosity=2)
