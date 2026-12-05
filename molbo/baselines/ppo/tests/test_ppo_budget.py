"""PPO 记账层单元测试（不依赖 torch）。

运行::

    python molbo/baselines/ppo/tests/test_ppo_budget.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from molbo.baselines.ppo.budget import (  # noqa: E402
    CACHED,
    DUPLICATE,
    FAILED,
    INVALID,
    OK,
    BudgetLedger,
    ChargePolicy,
    read_events,
)
from molbo.baselines.ppo.controls import (  # noqa: E402
    ACQSelector,
    RandomSelector,
    load_lambda,
)
from molbo.baselines.ppo.policy import PPOLatentPolicy, RandomLatentPolicy  # noqa: E402
from molbo.baselines.ppo.vae_backbone import (  # noqa: E402
    StubVAE,
    VAEBackbone,
    load_backbone,
)
from molbo.baselines.ppo.runner import OnlineRunner  # noqa: E402
from molbo.baselines.ppo.scoring import AccountingScorer  # noqa: E402
from molbo.contracts import RunRecord  # noqa: E402

VALID = [
    "CCO", "CCN", "CCCl", "CCBr", "CCC", "CC(C)O", "CC(C)N", "c1ccccc1",
    "CC(=O)O", "CC(=O)N", "CCOC", "CCCO", "CCCCO", "c1ccncc1", "c1ccc(O)cc1",
    "CC(C)C", "CC(C)(C)O", "C1CCCCC1", "C1CCCC1", "CCS",
]


class ToyOracle:
    name = "toy"

    def __init__(self, fail_on: str | None = None) -> None:
        self.fail_on = fail_on
        self.calls = 0

    def score(self, smiles):
        self.calls += len(smiles)
        out = []
        from rdkit import Chem

        for s in smiles:
            if self.fail_on and s == self.fail_on:
                raise RuntimeError("oracle boom")
            mol = Chem.MolFromSmiles(s)
            out.append(np.nan if mol is None else float(mol.GetNumAtoms()) / 10.0)
        return np.asarray(out, dtype=float)


class FixedBackbone:
    """把潜向量确定性地映射到固定 SMILES 列表，用于跑通循环。"""

    def __init__(self, smiles) -> None:
        self.smiles = list(smiles)

    @property
    def checkpoint_sha256(self) -> str:
        return "f" * 64

    def encode(self, smiles):  # pragma: no cover - 接口
        raise NotImplementedError

    def sample(self, n, rng=None):  # pragma: no cover - 接口
        return [self.smiles[i % len(self.smiles)] for i in range(n)]

    def decode(self, z):
        return [
            self.smiles[int(abs(float(row[0])) * 10000) % len(self.smiles)] for row in z
        ]


class TestChargePolicy(unittest.TestCase):
    def test_default_only_ok_charges(self):
        p = ChargePolicy()
        self.assertTrue(p.charges(OK))
        for s in (INVALID, DUPLICATE, CACHED, FAILED):
            self.assertFalse(p.charges(s), s)

    def test_custom_charges_everything(self):
        p = ChargePolicy(
            charge_invalid=True,
            charge_duplicate=True,
            charge_cached=True,
            charge_failed=True,
        )
        for s in (OK, INVALID, DUPLICATE, CACHED, FAILED):
            self.assertTrue(p.charges(s))

    def test_unknown_status_raises(self):
        with self.assertRaises(ValueError):
            ChargePolicy().charges("weird")


class TestLedger(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "ledger.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def test_record_and_tally(self):
        led = BudgetLedger(self.path, budget=10)
        led.record(round_idx=0, smiles="CCO", key="K1", status=OK, score=0.5)
        led.record(round_idx=0, smiles="bad", key="", status=INVALID)
        self.assertEqual(led.used, 1)
        self.assertEqual(led.best, 0.5)
        t = led.tally()
        self.assertEqual(t["ok"], 1)
        self.assertEqual(t["invalid"], 1)
        self.assertEqual(t["charged"], 1)

    def test_replay_reconstructs_state(self):
        led = BudgetLedger(self.path, budget=10)
        led.record(round_idx=0, smiles="CCO", key="K1", status=OK, score=0.5)
        led.record(round_idx=1, smiles="CCN", key="K2", status=OK, score=0.9)
        led.recheck()  # 内部断言重放一致

        again = BudgetLedger.resume(self.path, budget=10)
        self.assertEqual(again.used, 2)
        self.assertAlmostEqual(again.best, 0.9)
        self.assertEqual(set(again.scored), {"K1", "K2"})

    def test_tampered_log_is_rejected(self):
        led = BudgetLedger(self.path, budget=10)
        led.record(round_idx=0, smiles="CCO", key="K1", status=OK, score=0.5)
        lines = self.path.read_text(encoding="utf-8").splitlines()
        d = json.loads(lines[0])
        d["charged"] = False  # 手改账本
        self.path.write_text(json.dumps(d, ensure_ascii=False) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            BudgetLedger.resume(self.path, budget=10)

    def test_policy_change_breaks_resume(self):
        led = BudgetLedger(self.path, budget=10)
        led.record(round_idx=0, smiles="CCO", key="K1", status=OK, score=0.5)
        with self.assertRaises(ValueError):
            BudgetLedger.resume(
                self.path, budget=10, policy=ChargePolicy(charge_ok=False)
            )

    def test_exhausted_blocks_further_charges(self):
        led = BudgetLedger(self.path, budget=1)
        led.record(round_idx=0, smiles="CCO", key="K1", status=OK, score=0.1)
        self.assertTrue(led.exhausted)
        with self.assertRaises(RuntimeError):
            led.record(round_idx=0, smiles="CCN", key="K2", status=OK, score=0.2)
        # 不计费事件仍可登记
        led.record(round_idx=0, smiles="bad", key="", status=INVALID)
        self.assertEqual(led.used, 1)

    def test_read_events_is_readonly(self):
        led = BudgetLedger(self.path, budget=5)
        led.record(round_idx=0, smiles="CCO", key="K1", status=OK, score=0.3)
        evs = read_events(self.path)
        self.assertEqual(len(evs), 1)
        self.assertEqual(evs[0].status, OK)


class TestAccountingScorer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "ledger.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def test_five_way_classification(self):
        led = BudgetLedger(self.path, budget=50)
        scorer = AccountingScorer(ToyOracle(), led)
        batch = ["CCO", "not_a_smiles", "CCO", "c1ccccc1"]
        rewards = scorer.score_batch(batch, round_idx=0)

        t = led.tally()
        self.assertEqual(t[OK], 2)
        self.assertEqual(t[INVALID], 1)
        self.assertEqual(t[DUPLICATE], 1)
        self.assertEqual(led.used, 2)  # 只有 2 次计费
        self.assertTrue(np.isfinite(rewards[0]))
        self.assertTrue(np.isnan(rewards[1]))
        self.assertAlmostEqual(rewards[2], rewards[0])  # 重复沿用同批分数
        self.assertTrue(np.isfinite(rewards[3]))

    def test_cross_round_cache(self):
        led = BudgetLedger(self.path, budget=50)
        scorer = AccountingScorer(ToyOracle(), led)
        r0 = scorer.score_batch(["CCO"], round_idx=0)
        r1 = scorer.score_batch(["CCO"], round_idx=1)
        self.assertAlmostEqual(r0[0], r1[0])
        self.assertEqual(led.tally()[CACHED], 1)
        self.assertEqual(led.used, 1)

    def test_oracle_exception_is_failed_not_fatal(self):
        led = BudgetLedger(self.path, budget=50)
        scorer = AccountingScorer(ToyOracle(fail_on="CCC"), led)
        rewards = scorer.score_batch(["CCC", "CCO"], round_idx=0)
        self.assertTrue(np.isnan(rewards[0]))
        self.assertTrue(np.isfinite(rewards[1]))
        t = led.tally()
        self.assertEqual(t[FAILED], 1)
        self.assertEqual(t[OK], 1)
        self.assertEqual(led.used, 1)

    def test_budget_is_exact(self):
        led = BudgetLedger(self.path, budget=3)
        scorer = AccountingScorer(ToyOracle(), led)
        rewards = scorer.score_batch(VALID, round_idx=0)
        self.assertEqual(led.used, 3)
        self.assertEqual(int(np.isfinite(rewards).sum()), 3)
        self.assertTrue(np.isnan(rewards[3:]).all())

    def test_oracle_nan_becomes_failed(self):
        class NanOracle:
            name = "nan"

            def score(self, smiles):
                return np.full(len(smiles), np.nan)

        led = BudgetLedger(self.path, budget=5)
        scorer = AccountingScorer(NanOracle(), led)
        rewards = scorer.score_batch(["CCO"], round_idx=0)
        self.assertTrue(np.isnan(rewards[0]))
        self.assertEqual(led.tally()[FAILED], 1)
        self.assertEqual(led.used, 0)


class TestOnlineRunner(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "run"

    def tearDown(self):
        self.tmp.cleanup()

    def _runner(self, budget, run_id="A_ppo_drd2_s0_b5", n_rounds=None, out=None, n_candidates=20):
        return OnlineRunner(
            FixedBackbone(VALID),
            ToyOracle(),
            RandomLatentPolicy(latent_dim=2),
            out or self.dir,
            run_id=run_id,
            oracle_name="toy",
            seed=0,
            budget=budget,
            n_candidates=n_candidates,
            n_rounds=n_rounds,
        )

    def test_end_to_end_and_manifest(self):
        rec = self._runner(5).run()
        self.assertEqual(rec.run_id, "A_ppo_drd2_s0_b5")
        self.assertTrue((self.dir / "ledger.jsonl").is_file())
        self.assertTrue((self.dir / "trace.jsonl").is_file())
        loaded = RunRecord.load(self.dir / "manifest.json")
        loaded.validate()
        metrics = json.loads((self.dir / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["charged"], 5)
        self.assertTrue(np.isfinite(metrics["best_so_far_auc"]))

    def test_quota_per_round(self):
        """budget=10 / n_rounds=5 → 每轮恰好 2 次计费，总量恒等于 budget。"""
        self._runner(10, n_rounds=5).run()
        evs = read_events(self.dir / "ledger.jsonl")
        per_round = {}
        for e in evs:
            if e.charged:
                per_round[e.round] = per_round.get(e.round, 0) + 1
        self.assertEqual(per_round, {r: 2 for r in range(5)})
        self.assertEqual(sum(1 for e in evs if e.charged), 10)

    def test_budget_must_divide_rounds(self):
        """组长 §3.1：budget % n_rounds 必须为 0。"""
        with self.assertRaises(ValueError):
            self._runner(11, n_rounds=3)

    def test_resume_completes_remaining_rounds(self):
        r = self._runner(8, n_rounds=4)
        r.run(max_rounds=2)  # 只跑前两轮
        self.assertEqual(sum(1 for e in read_events(self.dir / "ledger.jsonl") if e.charged), 4)

        self._runner(8, n_rounds=4).run()  # 恢复跑完
        evs = read_events(self.dir / "ledger.jsonl")
        self.assertEqual(sum(1 for e in evs if e.charged), 8)
        self.assertEqual([e.seq for e in evs], list(range(len(evs))))

    def test_budget_never_exceeded(self):
        self._runner(7).run()
        evs = read_events(self.dir / "ledger.jsonl")
        self.assertEqual(sum(1 for e in evs if e.charged), 7)
        self.assertEqual(evs[-1].budget_used, 7)

    def test_resume_with_changed_budget_is_rejected(self):
        self._runner(6, n_rounds=3).run()
        with self.assertRaises(ValueError):
            self._runner(9, n_rounds=3)

    def test_resume_with_changed_rounds_is_rejected(self):
        self._runner(6, n_rounds=3).run()
        with self.assertRaises(ValueError):
            self._runner(6, n_rounds=2)

    def test_rejects_output_under_runs(self):
        """组长 v1 §5：在线 run 禁止写进 runs/。"""
        bad = Path(self.tmp.name) / "runs" / "A_x"
        with self.assertRaises(ValueError):
            self._runner(3, out=bad)

    def test_rejects_non_a_run_id(self):
        with self.assertRaises(ValueError):
            self._runner(3, run_id="lead_ppo_x")

    def test_n_rounds_greater_than_budget(self):
        with self.assertRaises(ValueError):
            self._runner(3, n_rounds=5)


class TestOnlineControls(unittest.TestCase):
    def test_random_selector_returns_k_distinct(self):
        sel = RandomSelector(seed=1)
        idx = sel.select(VALID, 5)
        self.assertEqual(len(idx), 5)
        self.assertEqual(len(set(idx)), 5)
        self.assertTrue(all(0 <= i < len(VALID) for i in idx))

    def test_random_selector_clamps_k(self):
        sel = RandomSelector(seed=0)
        self.assertEqual(len(sel.select(VALID, 999)), len(VALID))
        self.assertEqual(sel.select(VALID, 0), [])

    def test_acq_selector_without_observation_takes_head(self):
        sel = ACQSelector("ei", seed=0)
        self.assertEqual(sel.select(VALID, 3), [0, 1, 2])
        self.assertEqual(sel.n_observed, 0)

    def test_acq_selector_uses_gp_after_observe(self):
        sel = ACQSelector("ucb", beta=1.0, seed=0)
        sel.observe(VALID[:6], np.linspace(0.1, 0.9, 6))
        self.assertEqual(sel.n_observed, 6)
        idx = sel.select(VALID, 4)
        self.assertEqual(len(idx), 4)
        self.assertTrue(all(0 <= i < len(VALID) for i in idx))

    def test_acq_selector_drops_nan_rewards(self):
        sel = ACQSelector("ei", seed=0)
        sel.observe(["CCO", "bad_smiles"], np.array([0.5, np.nan]))
        self.assertEqual(sel.n_observed, 1)

    def test_vpei_requires_lambda_file(self):
        with self.assertRaises(FileNotFoundError):
            ACQSelector("vp_ei", lambda_path="/nonexistent/vp_ei_lambda.json")

    def test_load_lambda_reads_variants(self):
        import json as _json
        import tempfile as _tf

        with _tf.TemporaryDirectory() as td:
            for i, payload in enumerate(
                ({"lambda": 0.3}, {"lam": 0.4}, {"selected": {"value": 0.2}})
            ):
                path = Path(td) / f"lam{i}.json"
                path.write_text(_json.dumps(payload), encoding="utf-8")
                self.assertGreater(load_lambda(path), 0)

    def test_unknown_method_rejected(self):
        with self.assertRaises(ValueError):
            ACQSelector("nope")

    def test_selector_state_dict(self):
        sel = ACQSelector("ei", seed=0)
        st = sel.state_dict()
        self.assertEqual(st["method"], "ei")
        self.assertEqual(st["kernel"], "tanimoto")



try:
    import torch  # noqa: F401

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, "需要 torch")
class TestPPOLatentPolicy(unittest.TestCase):
    def _policy(self, latent_dim=4, seed=0, **kw):
        return PPOLatentPolicy(latent_dim=latent_dim, seed=seed, device="cpu", **kw)

    def test_propose_shape_and_finite(self):
        pol = self._policy()
        z = pol.propose(16, np.random.default_rng(0))
        self.assertEqual(z.shape, (16, 4))
        self.assertTrue(np.isfinite(z).all())

    def test_state_dict_is_json_serializable(self):
        pol = self._policy()
        json.dumps(pol.state_dict())  # 不能抛

    def test_update_moves_mu_toward_high_reward(self):
        """奖励与第 0 维正相关 → 多轮更新后 mu[0] 应显著为正。"""
        pol = self._policy(latent_dim=3, lr=1e-2)
        rng = np.random.default_rng(0)
        for _ in range(25):
            z = pol.propose(64, rng)
            pol.update(z, z[:, 0])
        self.assertGreater(float(pol.mu[0].item()), 0.5)
        self.assertEqual(pol.updates, 25)

    def test_update_ignores_nan_rewards(self):
        pol = self._policy()
        z = pol.propose(8, np.random.default_rng(0))
        r = np.array([1.0, np.nan, 2.0, np.nan, 3.0, np.nan, np.nan, 0.5])
        diag = pol.update(z, r)
        self.assertEqual(diag["n_valid"], 4.0)
        self.assertTrue(np.isfinite(diag["loss"]))

    def test_all_nan_rewards_is_noop(self):
        pol = self._policy()
        mu_before = pol.mu.detach().clone()
        z = pol.propose(6, np.random.default_rng(0))
        diag = pol.update(z, np.full(6, np.nan))
        self.assertEqual(diag["updated"], 0.0)
        self.assertTrue(torch.equal(mu_before, pol.mu.detach()))
        self.assertEqual(pol.updates, 0)

    def test_std_stays_in_bounds(self):
        pol = self._policy(latent_dim=3, lr=1.0, entropy_coef=5.0, epochs=8)
        rng = np.random.default_rng(1)
        for _ in range(10):
            z = pol.propose(32, rng)
            pol.update(z, z[:, 0])
        ls = pol.log_std.detach()
        self.assertTrue(bool((ls >= pol.min_log_std).all()))
        self.assertTrue(bool((ls <= pol.max_log_std).all()))

    def test_same_seed_gives_same_proposals(self):
        a = self._policy(seed=7).propose(8, np.random.default_rng(3))
        b = self._policy(seed=7).propose(8, np.random.default_rng(3))
        np.testing.assert_array_equal(a, b)

    def test_save_load_roundtrip(self):
        import tempfile
        from pathlib import Path as _P

        pol = self._policy()
        z = pol.propose(16, np.random.default_rng(0))
        pol.update(z, z[:, 0])
        with tempfile.TemporaryDirectory() as td:
            path = _P(td) / "ppo.pt"
            pol.save(path)
            fresh = self._policy()
            self.assertFalse(torch.equal(fresh.mu.detach(), pol.mu.detach()))
            fresh.load(path)
            self.assertTrue(torch.allclose(fresh.mu.detach(), pol.mu.detach()))
            self.assertEqual(fresh.updates, pol.updates)

    def test_wrong_latent_dim_rejected(self):
        pol = self._policy(latent_dim=4)
        with self.assertRaises(ValueError):
            pol.update(np.zeros((3, 5), dtype=np.float32), np.ones(3))


@unittest.skipUnless(_HAS_TORCH, "需要 torch")
class TestPPOWithRunner(unittest.TestCase):
    def test_runner_end_to_end_with_ppo(self):
        import tempfile
        from pathlib import Path as _P

        with tempfile.TemporaryDirectory() as td:
            out = _P(td) / "run"
            runner = OnlineRunner(
                FixedBackbone(VALID),
                ToyOracle(),
                PPOLatentPolicy(latent_dim=4, seed=0, device="cpu", epochs=2),
                out,
                run_id="A_ppo_toy_s0_b8",
                oracle_name="toy",
                seed=0,
                budget=8,
                n_candidates=32,
                n_rounds=4,
            )
            rec = runner.run()
            evs = read_events(out / "ledger.jsonl")
            self.assertEqual(sum(1 for e in evs if e.charged), 8)
            self.assertEqual([e.seq for e in evs], list(range(len(evs))))
            RunRecord.load(out / "manifest.json").validate()
            cfg = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["policy"]["type"], "ppo_latent")
            self.assertEqual(cfg["n_rounds"], 4)



class TestSelectorDedup(unittest.TestCase):
    """在线对照的公平性：两个选点器都必须排除已观测 + 批内去重。

    否则同一轮里重复分子只计费一次，各方法实际吃掉的预算不同，对比作废。
    实测：未去重时 B=500 的 random 只吃到 270/500，去重后 498/500。
    """

    def test_random_selector_excludes_observed(self):
        sel = RandomSelector(seed=0)
        sel.observe(["CCO", "CCN"], np.array([0.1, 0.2]))
        picked = sel.select(["CCO", "CCC", "CCN", "CCCl"], 10)
        self.assertEqual([["CCO", "CCC", "CCN", "CCCl"][i] for i in picked], ["CCC", "CCCl"])

    def test_random_selector_dedupes_batch(self):
        sel = RandomSelector(seed=0)
        picked = sel.select(["CCO", "CCO", "CCC", "CCC"], 10)
        self.assertEqual(len(picked), 2)  # 只剩两个不同分子

    def test_acq_selector_dedupes_batch(self):
        sel = ACQSelector("ucb", seed=0)
        sel.observe(["CCO"], np.array([0.1]))
        picked = sel.select(["CCN", "CCN", "CCN", "CCC"], 10)
        got = [["CCN", "CCN", "CCN", "CCC"][i] for i in picked]
        self.assertEqual(sorted(got), ["CCC", "CCN"])

    def test_acq_selector_returns_empty_when_all_seen(self):
        sel = ACQSelector("ucb", seed=0)
        sel.observe(["CCO"], np.array([0.1]))
        self.assertEqual(sel.select(["CCO"], 5), [])


class TestVPEILambdaGuard(unittest.TestCase):
    """组长 576ce64：VP-EI 的 λ 选择域限定 λ>0。"""

    def test_zero_lambda_rejected(self):
        # λ=0 时 VPEI(0) 与 EI 逐位相同 —— 那是 EI 基线，不能标成 VP-EI
        with self.assertRaises(ValueError):
            ACQSelector("vp_ei", lam=0.0)

    def test_negative_lambda_rejected(self):
        # λ<0 会把惩罚项变成奖励项，方法定义就变了
        with self.assertRaises(ValueError):
            ACQSelector("vp_ei", lam=-0.5)

    def test_positive_lambda_ok(self):
        self.assertAlmostEqual(ACQSelector("vp_ei", lam=0.5).lam, 0.5)

    def test_vpei_zero_equals_ei(self):
        """VPEI(0) 与 EI 必须逐位相同（molbo.acq 的早退保证）。"""
        from molbo.acq import EI, VPEI

        rng = np.random.default_rng(0)
        mu = rng.normal(0, 1, 64)
        sd = np.abs(rng.normal(0.3, 0.1, 64))
        np.testing.assert_array_equal(VPEI(0.0).score(mu, sd, 0.5), EI().score(mu, sd, 0.5))

    def test_vpei_penalty_scales_with_ei(self):
        """修正后缩放比应精确等于 λ；修正前会退化成 argmin σ。"""
        from molbo.acq import EI, VPEI

        rng = np.random.default_rng(1)
        mu = -3.0 + rng.normal(0, 0.05, 300)  # 造 EI 量级极小的场景
        sd = np.abs(rng.normal(0.3, 0.1, 300))
        ei = EI().score(mu, sd, 0.0)
        sd_std, ei_std = sd.std(), ei.std()
        for lam in (0.1, 0.5, 1.0):
            got = VPEI(lam).score(mu, sd, 0.0)
            ratio = ((ei - got) / (sd / sd_std * ei_std)).mean()
            self.assertAlmostEqual(ratio, lam, places=9)
            # 不应该塌到 argmin σ
            self.assertNotEqual(int(np.argmax(got)), int(np.argmin(sd)))


class TestVAEBackbone(unittest.TestCase):
    def _bb(self, latent_dim=6):
        return VAEBackbone(StubVAE(VALID, latent_dim=latent_dim), latent_dim=latent_dim)

    def test_encode_shape_and_dtype(self):
        bb = self._bb()
        mu = bb.encode(VALID[:5])
        self.assertEqual(mu.shape, (5, 6))
        self.assertEqual(mu.dtype, np.float32)

    def test_decode_length_and_type(self):
        bb = self._bb()
        z = np.zeros((7, 6), dtype=np.float32)
        out = bb.decode(z)
        self.assertEqual(len(out), 7)
        self.assertTrue(all(isinstance(s, str) for s in out))

    def test_decode_maps_non_str_to_empty(self):
        class Bad:
            latent_dim = 3
            ckpt_sha256 = "x"

            def encode(self, s):
                return np.zeros((len(s), 3), np.float32), np.zeros((len(s), 3), np.float32)

            def decode(self, z):
                return [None] * len(z)

        bb = VAEBackbone(Bad())
        self.assertEqual(bb.decode(np.zeros((2, 3), np.float32)), ["", ""])

    def test_sample_from_prior(self):
        bb = self._bb()
        out = bb.sample(11, rng=np.random.default_rng(0))
        self.assertEqual(len(out), 11)

    def test_latent_dim_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            VAEBackbone(StubVAE(VALID, latent_dim=6), latent_dim=8)

    def test_decode_wrong_dim_rejected(self):
        bb = self._bb()
        with self.assertRaises(ValueError):
            bb.decode(np.zeros((3, 5), dtype=np.float32))

    def test_decode_length_mismatch_rejected(self):
        class Short:
            latent_dim = 3
            ckpt_sha256 = "x"

            def encode(self, s):
                return np.zeros((len(s), 3), np.float32), np.zeros((len(s), 3), np.float32)

            def decode(self, z):
                return ["CCO"]

        bb = VAEBackbone(Short())
        with self.assertRaises(ValueError):
            bb.decode(np.zeros((3, 3), np.float32))

    def test_checkpoint_sha256_passthrough(self):
        vae = StubVAE(VALID, ckpt_sha256="deadbeef")
        self.assertEqual(VAEBackbone(vae).checkpoint_sha256, "deadbeef")

    def test_missing_gen_vae_gives_clear_error(self):
        """组长还没交付 molbo/gen/vae.py，此时必须明确报错而不是静默退化。"""
        try:
            import molbo.gen.vae  # noqa: F401

            self.skipTest("molbo.gen.vae 已存在，跳过")
        except ImportError:
            pass
        with self.assertRaises(RuntimeError) as ctx:
            load_backbone("whatever.pt")
        self.assertIn("molbo.gen.vae", str(ctx.exception))

    def test_stub_is_deterministic(self):
        bb = self._bb()
        z = np.ones((4, 6), dtype=np.float32) * 0.3
        self.assertEqual(bb.decode(z), bb.decode(z))

    def test_runner_with_vae_backbone(self):
        import tempfile
        from pathlib import Path as _P

        with tempfile.TemporaryDirectory() as td:
            out = _P(td) / "run"
            runner = OnlineRunner(
                VAEBackbone(StubVAE(VALID, latent_dim=4)),
                ToyOracle(),
                RandomLatentPolicy(latent_dim=4),
                out,
                run_id="A_ppo_vae_s0_b6",
                oracle_name="toy",
                seed=0,
                budget=6,
                n_candidates=16,
                n_rounds=3,
            )
            runner.run()
            evs = read_events(out / "ledger.jsonl")
            self.assertEqual(sum(1 for e in evs if e.charged), 6)
            man = RunRecord.load(out / "manifest.json")
            man.validate()
            self.assertEqual(man.ckpt_sha256, "stub:unsafe")


    def test_empty_ckpt_sha_is_rejected(self):
        """组长审查 §1 [P0]：空串会让「同编码器」断言退化成恒真。"""

        class NoSha:
            latent_dim = 4
            ckpt_sha256 = ""

            def encode(self, s):
                return np.zeros((len(s), 4), np.float32)

            def decode(self, z):
                return ["CCO"] * len(z)

        with self.assertRaises(RuntimeError):
            VAEBackbone(NoSha())

    def test_empty_ckpt_sha_allowed_when_explicitly_opted_out(self):
        class NoSha:
            latent_dim = 4
            ckpt_sha256 = ""

            def encode(self, s):
                return np.zeros((len(s), 4), np.float32)

            def decode(self, z):
                return ["CCO"] * len(z)

        bb = VAEBackbone(NoSha(), require_ckpt_sha=False)
        self.assertEqual(bb.checkpoint_sha256, "")

    def test_sample_requires_explicit_rng(self):
        """组长审查 §3：默认固定种子会让探索静默失效。"""
        bb = self._bb()
        with self.assertRaises(ValueError):
            bb.sample(5)

    def test_stub_uses_all_latent_dims(self):
        """组长审查 §2：只用前两维会让映射退化，诱导假结论。"""
        bb = self._bb(latent_dim=8)
        z1 = np.zeros((2, 8), dtype=np.float32)
        z2 = z1.copy()
        z2[:, 7] = 0.5
        self.assertNotEqual(bb.decode(z1), bb.decode(z2))

    def test_stub_sha_is_flagged_unsafe(self):
        self.assertEqual(VAEBackbone(StubVAE(VALID)).checkpoint_sha256, "stub:unsafe")

if __name__ == "__main__":
    unittest.main(verbosity=2)
