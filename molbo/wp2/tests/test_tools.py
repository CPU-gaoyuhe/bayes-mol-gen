"""A 席三个验收/汇总工具的轻量测试。

不做重型集成（acceptance 要真实数据、verify_interop 要 pkl 权重），
只保证：模块可导入、关键纯函数行为正确、CLI 不会一启动就崩。
"""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from molbo.wp2 import acceptance, describe_formal, verify_interop  # noqa: E402

HEADER = ["strategy", "K", "hit_rate", "EF", "cost_per_hit", "n_hits", "excess_aurc",
          "endpoint", "seed", "label"]


def _row(strategy, k, hit, aurc, ep="ep1", seed=1000):
    return {
        "strategy": strategy, "K": k, "hit_rate": hit, "EF": "1.0",
        "cost_per_hit": "1.0", "n_hits": "1", "excess_aurc": aurc,
        "endpoint": ep, "seed": seed, "label": "formal",
    }


def _csv(rows):
    fh = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=HEADER, delimiter="\t")
    w.writeheader()
    w.writerows(rows)
    fh.close()
    return Path(fh.name)


class TestDescribeFormal(unittest.TestCase):
    def test_paired_counts_and_median(self):
        # 3 个 seed：a−b 的差为 +0.3 / +0.1 / −0.1 → 中位 +0.1，胜/负 = 2/1
        rows = []
        for seed, (a, b) in zip((1000, 1001, 1002), ((1.0, 0.7), (0.8, 0.7), (0.6, 0.7))):
            rows.append(_row("calibrated_ucb", 10, a, "0.1", seed=seed))
            rows.append(_row("ucb", 10, b, "0.1", seed=seed))
        path = _csv(rows)
        try:
            diffs = describe_formal.paired(
                describe_formal._load(path), "ep1", "hit", 10, "calibrated_ucb", "ucb"
            )
            self.assertEqual(len(diffs), 3)
            med, lo, hi, w, t, l = describe_formal.describe(diffs, True)
            self.assertAlmostEqual(med, 0.1)
            self.assertEqual((w, t, l), (2, 0, 1))
            text = describe_formal.build(describe_formal._load(path))
            self.assertIn("calibrated_ucb", text)
            self.assertIn("配对 Wilcoxon", text)  # 明确声明不做检验
        finally:
            path.unlink()

    def test_aurc_dedupes_k(self):
        """AURC 与 K 无关：4 个 K 的四行不应被当成 4 个配对样本。"""
        rows = []
        for k in (10, 25, 50, 100):
            rows.append(_row("calibrated_ucb", k, "0.5", "-0.10"))
            rows.append(_row("ucb", k, "0.5", "-0.05"))
        path = _csv(rows)
        try:
            diffs = describe_formal.paired(
                describe_formal._load(path), "ep1", "aurc", None, "calibrated_ucb", "ucb"
            )
            self.assertEqual(len(diffs), 1)
            self.assertAlmostEqual(diffs[0], -0.05)
        finally:
            path.unlink()


class TestAcceptanceModule(unittest.TestCase):
    def test_endpoints_are_the_three_tdc_ones(self):
        self.assertEqual(
            set(acceptance.ENDPOINTS), {"caco2_wang", "bbb_martins", "herg"}
        )

    def test_root_points_at_repo(self):
        self.assertTrue((acceptance.ROOT / "configs" / "splits").is_dir())


class TestInteropModule(unittest.TestCase):
    def test_strict_and_loose_sets(self):
        self.assertEqual(set(verify_interop.STRICT), {"drd2", "jnk3", "gsk3b"})
        self.assertEqual(set(verify_interop.LOOSE), {"qed", "logp_sa"})
        self.assertAlmostEqual(verify_interop.TOL_STRICT, 1e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
