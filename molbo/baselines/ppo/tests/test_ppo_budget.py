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
from molbo.baselines.ppo.policy import RandomLatentPolicy  # noqa: E402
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
