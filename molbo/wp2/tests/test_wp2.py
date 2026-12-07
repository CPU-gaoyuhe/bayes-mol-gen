"""WP2 单元测试（unittest，无需 pytest）。

运行::

    python -m unittest discover -s molbo/wp2/tests -v
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from molbo.wp2.betas import NOISE_THRESHOLD, select_beta  # noqa: E402
from molbo.wp2.data import Molecule  # noqa: E402
from molbo.wp2.metrics import (  # noqa: E402
    aurc,
    evaluate_at_k,
    hit_vector,
    rank_indices,
    summarize,
)
from molbo.wp2.selectors import (  # noqa: E402
    calibrated_ucb,
    mu_top,
    random_order,
    random_select,
    ucb,
)
from molbo.wp2.splits import (  # noqa: E402
    load_conflict_rows,
    load_split,
    make_pilot_split,
    validate_split,
)
from molbo.wp2.uq import ConformalCalibrator  # noqa: E402


def mol(row0, y=1.0, key="K", scaffold="S"):
    return Molecule(
        row0=row0,
        drug_id=f"d{row0}",
        smiles="C",
        y=y,
        inchikey=key if key else "",
        scaffold=scaffold,
    )


class TestMetrics(unittest.TestCase):
    def test_hit_vector_classification(self):
        y = np.array([0.0, 1.0, 1.0, 0.0])
        np.testing.assert_array_equal(hit_vector(y, "classification"), [0, 1, 1, 0])

    def test_regression_requires_threshold(self):
        with self.assertRaises(ValueError):
            hit_vector(np.array([1.0]), "regression")

    def test_regression_direction(self):
        y = np.array([1.0, 5.0, 9.0])
        np.testing.assert_array_equal(
            hit_vector(y, "regression", threshold=5.0, direction="ge"), [0, 1, 1]
        )
        np.testing.assert_array_equal(
            hit_vector(y, "regression", threshold=5.0, direction="le"), [1, 1, 0]
        )

    def test_rank_ties_are_stable(self):
        order = rank_indices(np.array([0.5, 0.9, 0.5, 0.1]))
        np.testing.assert_array_equal(order, [1, 0, 2, 3])

    def test_evaluate_at_k_hand_computed(self):
        hits = np.array([0, 1, 0, 0])  # 1/4 基线
        order = np.array([1, 0, 2, 3])
        out = evaluate_at_k(hits, order, k=2)
        self.assertEqual(out["n_hits"], 1)
        self.assertAlmostEqual(out["hit_rate"], 0.5)
        self.assertAlmostEqual(out["enrichment_factor"], 2.0)  # 0.5 / 0.25
        self.assertAlmostEqual(out["cost_per_hit"], 2.0)

    def test_zero_hit_cost_is_inf(self):
        hits = np.array([0, 0, 0, 1])
        out = evaluate_at_k(hits, np.array([0, 1, 2, 3]), k=3)
        self.assertEqual(out["n_hits"], 0)
        self.assertTrue(math.isinf(out["cost_per_hit"]))
        self.assertEqual(out["zero_hit"], 1)

    def test_aurc_bounds_and_random_equivalence(self):
        hits = np.zeros(10, dtype=np.int8)
        hits[0] = 1
        best = aurc(hits, np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]))
        worst = aurc(hits, np.array([9, 8, 7, 6, 5, 4, 3, 2, 1, 0]))
        self.assertLess(best, worst)
        self.assertGreaterEqual(best, 0.0)
        self.assertLessEqual(worst, 1.0)

    def test_summarize_skips_infeasible_k(self):
        hits = np.array([1, 0, 0])
        out = summarize(hits, np.arange(3), [2, 100])
        self.assertIn(2, out["at_k"])
        self.assertIn(100, out["at_k"])
        self.assertIn("skipped", out["at_k"][100])
        self.assertAlmostEqual(out["ef_ceiling"], 3.0)


class TestSelectors(unittest.TestCase):
    def setUp(self):
        self.mu = np.array([0.1, 0.9, 0.5])
        self.sigma = np.array([0.0, 0.0, 2.0])

    def test_mu_top_ignores_sigma(self):
        np.testing.assert_array_equal(mu_top(self.mu, self.sigma, 2), [1, 2])

    def test_ucb_uses_sigma(self):
        # 0.5 + 1.0*2.0 = 2.5 最高
        np.testing.assert_array_equal(ucb(self.mu, self.sigma, 2, beta=1.0), [2, 1])

    def test_beta_zero_equals_mu_top(self):
        np.testing.assert_array_equal(ucb(self.mu, self.sigma, 3, beta=0.0), [1, 2, 0])

    def test_calibrated_ucb_reorders(self):
        sigma_cal = np.array([0.0, 0.0, 0.1])  # 校准后不确定性变小
        np.testing.assert_array_equal(
            calibrated_ucb(self.mu, sigma_cal, 2, beta=1.0), [1, 2]
        )

    def test_random_is_reproducible_and_disjoint(self):
        a = random_select(self.mu, self.sigma, 2, seed=7)
        b = random_select(self.mu, self.sigma, 2, seed=7)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(len(set(a.tolist())), 2)

    def test_k_out_of_range(self):
        with self.assertRaises(ValueError):
            mu_top(self.mu, self.sigma, 5)

    def test_random_order_is_full_permutation(self):
        order = random_order(10, seed=3)
        self.assertEqual(sorted(order.tolist()), list(range(10)))

    def test_random_order_prefix_is_not_the_smallest_indices(self):
        """回归测试：random 基线必须用排列前缀，不能用已排序子集。"""
        prefix = random_order(131, seed=0)[:10]
        self.assertNotEqual(sorted(prefix.tolist())[:3], [0, 1, 2])
        self.assertGreater(max(prefix), 20)


class TestSplitValidation(unittest.TestCase):
    def setUp(self):
        self.mols = [mol(i, y=1.0, key=f"K{i}", scaffold=f"S{i}") for i in range(10)]

    def test_valid_split_passes(self):
        split = {"train": [0, 1, 2, 3, 4], "calib": [5, 6], "test": [7, 8, 9]}
        rep = validate_split(split, self.mols, k_grid=[2, 100])
        self.assertTrue(rep.ok, rep.problems)
        self.assertEqual(rep.counts["test"], 3)
        self.assertFalse(rep.k_feasibility[100])
        self.assertTrue(rep.k_feasibility[2])

    def test_overlap_detected(self):
        split = {"train": [0, 1, 2], "calib": [2, 3], "test": [4, 5]}
        rep = validate_split(split, self.mols)
        self.assertFalse(rep.ok)
        self.assertTrue(any("重叠" in p for p in rep.problems))

    def test_out_of_bounds_detected(self):
        split = {"train": [0, 1, 2], "calib": [3], "test": [4, 99]}
        rep = validate_split(split, self.mols, index_base=0)
        self.assertFalse(rep.ok)
        self.assertTrue(any("越界" in p for p in rep.problems))

    def test_duplicate_inside_partition(self):
        split = {"train": [0, 0, 1], "calib": [2], "test": [3]}
        rep = validate_split(split, self.mols)
        self.assertFalse(rep.ok)
        self.assertTrue(any("重复索引" in p for p in rep.problems))

    def test_one_based_detected(self):
        # 1 起始且最大索引 == n_rows
        split = {"train": [1, 2, 3, 4, 5], "calib": [6, 7], "test": [8, 9, 10]}
        rep = validate_split(split, self.mols)
        self.assertEqual(rep.index_base, 1)
        self.assertTrue(rep.ok, rep.problems)
        self.assertEqual(rep.counts["test"], 3)

    def test_cross_partition_inchikey(self):
        mols = [mol(i, key="SAME" if i in (0, 5) else f"K{i}") for i in range(6)]
        split = {"train": [0, 1], "calib": [2], "test": [5, 3]}
        rep = validate_split(split, mols)
        self.assertEqual(rep.cross_partition_keys, 1)
        self.assertTrue(any("重复结构" in w for w in rep.warnings))

    def test_pilot_split_covers_all_rows_once(self):
        split = make_pilot_split(self.mols, seed=0)
        merged = sorted(split["train"] + split["calib"] + split["test"])
        self.assertEqual(merged, list(range(10)))



class TestBetaSelection(unittest.TestCase):
    def test_picks_argmin_when_betas_separate(self):
        """β=0.5/1.0 把非命中排前面，β=2.0 才把命中顶上来。"""
        mu = np.array([0.2, 0.0, 0.0, 0.0])
        sigma = np.array([0.0, 0.15, 0.15, 0.15])
        hits = np.array([0, 1, 1, 1], dtype=np.int8)
        info = select_beta(mu, sigma, hits)
        self.assertEqual(info["beta"], 2.0)
        self.assertFalse(info["insensitive"])
        self.assertEqual(info["on"], "calib")
        self.assertGreater(info["spread"], NOISE_THRESHOLD)

    def test_noise_region_falls_back_to_one(self):
        """三档排序完全相同 → 极差 0 → 取中性值 1.0 并标不敏感。"""
        mu = np.array([0.3, 0.2, 0.1])
        sigma = np.zeros(3)
        hits = np.array([0, 1, 1], dtype=np.int8)
        info = select_beta(mu, sigma, hits)
        self.assertEqual(info["beta"], 1.0)
        self.assertTrue(info["insensitive"])
        self.assertLess(info["spread"], NOISE_THRESHOLD)

    def test_rejects_mismatched_shapes(self):
        with self.assertRaises(ValueError):
            select_beta(np.zeros(3), np.zeros(2), np.zeros(3))

    def test_rejects_empty(self):
        with self.assertRaises(ValueError):
            select_beta(np.zeros(0), np.zeros(0), np.zeros(0))


class TestConformal(unittest.TestCase):
    def test_factor_is_positive_and_monotone(self):
        rng = np.random.default_rng(0)
        mu = rng.normal(size=200)
        sigma = np.full(200, 0.5)
        y = mu + rng.normal(scale=0.5, size=200)
        cal = ConformalCalibrator(alpha=0.1).fit(mu, sigma, y)
        self.assertGreater(cal.factor, 0)
        out = cal.apply(sigma)
        self.assertTrue(np.allclose(out, sigma * cal.factor))

    def test_tighter_alpha_gives_larger_factor(self):
        rng = np.random.default_rng(1)
        mu = rng.normal(size=300)
        sigma = np.full(300, 1.0)
        y = mu + rng.normal(scale=1.0, size=300)
        loose = ConformalCalibrator(alpha=0.2).fit(mu, sigma, y).factor
        tight = ConformalCalibrator(alpha=0.05).fit(mu, sigma, y).factor
        self.assertGreater(tight, loose)

    def test_requires_fit(self):
        with self.assertRaises(RuntimeError):
            ConformalCalibrator().apply(np.zeros(3))



class TestOfficialSplitSchema(unittest.TestCase):
    """组长 schema scaffold_split/v1：分区嵌在 partitions 下，另有 conflict_rows。"""

    def setUp(self):
        import tempfile

        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)

    def _write(self, payload, name: str | None = None):
        import json as _json
        from pathlib import Path as _P

        # 用 setUp 里的临时目录：测试结束自动清理，不在 CWD 留 tmp*.json
        path = _P(self._tmpdir.name) / (name or f"split_{len(list(_P(self._tmpdir.name).iterdir()))}.json")
        path.write_text(_json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def test_nested_partitions_are_read(self):
        path = self._write({
            "schema": "scaffold_split/v1",
            "indices_base": 0,
            "partitions": {"train": [0, 1], "calib": [2], "test": [3]},
            "conflict_rows": [5],
        })
        split = load_split(path)
        self.assertEqual(split["train"], [0, 1])
        self.assertEqual(split["test"], [3])

    def test_flat_partitions_still_work(self):
        path = self._write({"train": [0], "calib": [1], "test": [2]})
        self.assertEqual(load_split(path)["test"], [2])

    def test_conflict_rows_are_read_as_zero_based(self):
        path = self._write({
            "schema": "scaffold_split/v1",
            "indices_base": 0,
            "partitions": {"train": [0], "calib": [1], "test": [2]},
            "conflict_rows": [167, 183],
        })
        self.assertEqual(sorted(load_conflict_rows(path)), [167, 183])

    def test_conflict_rows_one_based_is_converted(self):
        path = self._write({
            "indices_base": 1,
            "partitions": {"train": [1], "calib": [2], "test": [3]},
            "conflict_rows": [10, 20],
        })
        self.assertEqual(sorted(load_conflict_rows(path)), [9, 19])

    def test_conflict_rows_absent_is_empty(self):
        path = self._write({"partitions": {"train": [0], "calib": [1], "test": [2]}})
        self.assertEqual(load_conflict_rows(path), [])

    def test_missing_partition_raises(self):
        path = self._write({"partitions": {"train": [0], "calib": [1]}})
        with self.assertRaises(KeyError):
            load_split(path)


class TestConflictExclusion(unittest.TestCase):
    def test_subset_excludes_conflict_rows(self):
        from molbo.wp2.run_pilot import _subset

        mols = [mol(i, y=1.0, key=f"K{i}") for i in range(5)]
        got = _subset(mols, [0, 1, 2, 3], exclude={1, 3})
        self.assertEqual([m.row0 for m in got], [0, 2])

    def test_subset_drops_unevaluable(self):
        from molbo.wp2.run_pilot import _subset

        mols = [mol(0, key="K0"), mol(1, y=float("nan"), key="K1"), mol(2, key="")]
        self.assertEqual([m.row0 for m in _subset(mols, [0, 1, 2])], [0])


class TestTieBreakRuleA7(unittest.TestCase):
    """预注册 Amendment A7：平局必须由 tie_seed 决定，不得退化成数据集行号。

    背景：isotonic 校准后 bbb test 405 个分子只剩 21 个不同取值、最大同分块 92 个，
    旧实现 tie_seed=None 时按原始行号稳定排序，等于把数据集行序变成决策变量。
    """

    def setUp(self) -> None:
        # 构造一个极端同分场景：10 个候选里 8 个同分，只看前 3
        self.mu = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.1, 0.2])
        self.sigma = np.full(10, 0.01)

    def test_tie_seed_changes_order_within_tie_block(self):
        """不同的 tie_seed 必须给出不同的前 3（否则平局仍由行号决定）。"""
        orders = {
            tuple(mu_top(self.mu, self.sigma, 3, tie_seed=s).tolist())
            for s in range(20)
        }
        self.assertGreater(
            len(orders), 1, "20 个不同 tie_seed 只产生一种同分排序 —— 平局仍由行号决定"
        )

    def test_tie_seed_is_reproducible(self):
        """同一个 tie_seed 必须逐位可复现。"""
        a = mu_top(self.mu, self.sigma, 3, tie_seed=1234)
        b = mu_top(self.mu, self.sigma, 3, tie_seed=1234)
        self.assertTrue(np.array_equal(a, b))

    def test_all_three_selectors_accept_tie_seed(self):
        """三个选点器都要接受该参数（A7 要求统一，不只 calibrated_ucb）。"""
        for fn, kw in (
            (mu_top, {}),
            (ucb, {"beta": 0.5}),
            (calibrated_ucb, {"beta": 0.5}),
        ):
            a = fn(self.mu, self.sigma, 3, tie_seed=7, **kw)
            b = fn(self.mu, self.sigma, 3, tie_seed=7, **kw)
            self.assertTrue(np.array_equal(a, b), f"{fn.__name__} 不可复现")
            self.assertEqual(len(a), 3)

    def test_tie_seed_none_keeps_stable_row_order(self):
        """保留旧语义（tie_seed=None → 行号），供对照与追溯。"""
        order = mu_top(self.mu, self.sigma, 3, tie_seed=None)
        self.assertTrue(np.array_equal(order, np.array([0, 1, 2])))




class TestUQArmPlan(unittest.TestCase):
    """A-1：UQ 维度展开计划（纯函数，不跑模型）。"""

    def setUp(self) -> None:
        from molbo.wp2.run_pilot import plan_uq_arms

        self.plan = plan_uq_arms

    def test_default_matches_a7(self):
        """默认 ensemble+conformal 必须覆盖 A7 的 4 个臂（random/mu_top/ucb/calibrated_ucb）。"""
        plan, _ = self.plan(["ensemble", "conformal"])
        strategies = {s for _, s in plan}
        self.assertEqual(strategies, {"random", "mu_top", "ucb", "calibrated_ucb"})
        # 分类端点的 conformal 是 isotonic 且改 μ，所以 mu_top@conformal 是独立臂
        self.assertIn(("conformal", "mu_top"), plan)

    def test_random_appears_once(self):
        """random 与 UQ 无关，三个 UQ 全开也只能出现一次。"""
        plan, _ = self.plan(["ensemble", "distance", "conformal"])
        self.assertEqual(sum(1 for u, s in plan if s == "random"), 1)

    def test_distance_adds_ucb_arm(self):
        plan, _ = self.plan(["ensemble", "distance", "conformal"])
        self.assertIn(("distance", "ucb"), plan)

    def test_conformal_mu_top_is_independent_arm(self):
        """分类端点的校准改 μ，所以 mu_top@conformal 不等于 mu_top@ensemble。"""
        plan, _ = self.plan(["ensemble", "conformal"])
        self.assertIn(("conformal", "mu_top"), plan)

    def test_conformal_ucb_is_duplicate_of_calibrated_ucb(self):
        """ucb 与 calibrated_ucb 函数体相同，只保留后者。"""
        plan, skipped = self.plan(["conformal"])
        self.assertNotIn(("conformal", "ucb"), plan)
        self.assertIn("conformal/ucb", skipped)

    def test_mu_top_distance_is_excluded_with_reason(self):
        """mu_top@distance 必须被排除，且理由可读（μ 为常数）。"""
        plan, skipped = self.plan(["ensemble", "distance", "conformal"])
        self.assertNotIn(("distance", "mu_top"), plan)
        self.assertIn("distance/mu_top", skipped)
        self.assertIn("常数", skipped["distance/mu_top"])

    def test_conformal_owns_two_arms(self):
        """conformal 只产出 mu_top 与 calibrated_ucb 两臂（ucb 与后者重复）。"""
        plan, _ = self.plan(["conformal"])
        self.assertEqual(
            plan,
            [("na", "random"), ("conformal", "mu_top"), ("conformal", "calibrated_ucb")],
        )

    def test_unknown_uq_rejected(self):
        with self.assertRaises(ValueError):
            self.plan(["nope"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
