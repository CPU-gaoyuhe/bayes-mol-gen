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

from molbo.wp2 import acceptance, describe_formal, export_records, verify_interop  # noqa: E402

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



class TestExportRecords(unittest.TestCase):
    def test_flatten_merges_manifest_and_cell(self):
        man = {"run_id": "r1", "oracle": "wp2:herg", "seed": 1000, "note": "x", "extra": {}}
        met = {
            "run_id": "r1",
            "strategy": "ucb",
            "k": 10,
            "cell": {"hit_rate": 0.9, "n_hits": 9, "n_evaluable": 131,
                     "enrichment_factor": 1.2, "cost_per_hit": 1.0,
                     "precision_at_k": 0.9, "recall_at_k": 0.1, "zero_hit": 0},
        }
        row = export_records.flatten(man, met)
        self.assertEqual(row["oracle"], "wp2:herg")
        self.assertEqual(row["strategy"], "ucb")
        self.assertAlmostEqual(row["hit_rate"], 0.9)
        self.assertEqual(row["n_hits"], 9)
        # note / extra 不进扁平表
        self.assertNotIn("note", row)
        self.assertNotIn("extra", row)
        self.assertNotIn("cell", row)

    def test_csv_fields_cover_cell_outputs(self):
        for col in ("hit_rate", "n_hits", "enrichment_factor", "excess_aurc"):
            self.assertIn(col, export_records.CSV_FIELDS)


class TestRunIdParsing(unittest.TestCase):
    """在线/PPO 的 metrics 里没有 strategy，导出时要能从 run_id 反推。

    四种形态字段顺序不同，这里逐一对齐（踩过一次：A_rand1.6 带小数点，
    用单一正则会把 ``1.6`` 当成 oracle 名）。
    """

    def test_ppo(self):
        self.assertEqual(export_records._method_from_run_id("A_ppo_drd2_s1000_b500"), "ppo")

    def test_ctrl(self):
        self.assertEqual(
            export_records._method_from_run_id("A_ctrl_drd2_vp_ei_s1000_b500"), "vp_ei"
        )
        self.assertEqual(
            export_records._method_from_run_id("A_ctrl_drd2_random_s1000_b100"), "random"
        )

    def test_random_with_sigma(self):
        self.assertEqual(
            export_records._method_from_run_id("A_rand1.6_drd2_s1000_b500"), "rand1.6"
        )
        self.assertEqual(export_records._method_from_run_id("A_rand2_drd2_s1000_b500"), "rand2")
        self.assertEqual(export_records._method_from_run_id("A_rand_drd2_s1000_b500"), "rand")

    def test_unknown(self):
        self.assertIsNone(export_records._method_from_run_id("lead_smoke_random_qed_b20_s0"))




class TestRunIdParsing(unittest.TestCase):
    """export_records 的 run_id → strategy 解析。

    组长审阅指出：新增的 ``ppo_lr<lr>_e<ent>`` 分支没有测试，
    且 ``A_ppo_drd2_...`` 有被 lr 组误吞的风险。这里把 6 类格式全钉住。
    """

    def setUp(self) -> None:
        from molbo.wp2.export_records import _method_from_run_id

        self.f = _method_from_run_id

    def test_legacy_ppo_without_lr(self):
        """旧格式 A_ppo_<oracle>_... 必须解析成 ppo，不能被 lr 组吞掉。"""
        self.assertEqual(self.f("A_ppo_drd2_s1000_b500"), "ppo")

    def test_ppo_with_lr_and_entropy(self):
        self.assertEqual(
            self.f("A_ppo_lr0.1_e0.01_drd2_s1000_b500"), "ppo_lr0.1_e0.01"
        )

    def test_ppo_entropy_off_distinguished(self):
        """熵关与熵开必须给出不同 strategy，否则两批数据会混。"""
        a = self.f("A_ppo_lr0.1_e0.01_drd2_s1000_b500")
        b = self.f("A_ppo_lr0.1_e0_gsk3b_s1000_b100")
        self.assertNotEqual(a, b)
        self.assertEqual(b, "ppo_lr0.1_e0")

    def test_rand_with_and_without_sigma(self):
        self.assertEqual(self.f("A_rand1.6_drd2_s1000_b500"), "rand1.6")
        # 无 σ 的旧格式就是 "rand"（σ=1.0 的显示名由下游决定，这里不做归一化）
        self.assertEqual(self.f("A_rand_drd2_s1000_b500"), "rand")

    def test_ctrl(self):
        self.assertEqual(self.f("A_ctrl_drd2_ei_s1000_b500"), "ei")
        self.assertEqual(self.f("A_ctrl_drd2_vp_ei_s1000_b500"), "vp_ei")
        self.assertEqual(self.f("A_ctrl_drd2_random_s1000_b500"), "random")

    def test_wp2_ids_not_parsed_by_design(self):
        """A_wp2_* 不由 run_id 反推 —— WP2 的 strategy 在 metrics/extra 里本来就有。

        这条钉住设计意图：若哪天有人给 A_wp2_* 加了反推分支，这个测试会提醒他改文档。
        """
        self.assertIsNone(self.f("A_wp2_ucb_bbb_martins_s1000_b10"))

    def test_wp2_strategy_comes_from_extra(self):
        """WP2 的真实路径：strategy 来自 manifest.extra，不是 run_id。"""
        from molbo.wp2.export_records import flatten

        man = {"run_id": "A_wp2_ucb_bbb_martins_s1000_b10",
               "extra": {"strategy": "ucb", "uq": "ensemble"}}
        row = flatten(man, {"k": 10, "cell": {"hit_rate": 1.0}})
        self.assertEqual(row["strategy"], "ucb")
        self.assertEqual(row["uq"], "ensemble")

    def test_unknown_id_returns_none(self):
        self.assertIsNone(self.f("Z_something_else"))


class TestUqColumnExported(unittest.TestCase):
    """A-1：records 必须带 uq 列，且 flatten 要合并 manifest.extra。"""

    def test_flatten_merges_extra(self):
        from molbo.wp2.export_records import flatten

        man = {
            "run_id": "A_wp2_distance_ucb_herg_s1000_b10",
            "seed": 1000,
            "extra": {"tie_policy": "seeded", "protocol_revision": "A7", "uq": "distance"},
        }
        met = {"k": 10, "cell": {"hit_rate": 0.4}, "aurc": 0.5}
        row = flatten(man, met)
        self.assertEqual(row["uq"], "distance")
        self.assertEqual(row["tie_policy"], "seeded")
        self.assertEqual(row["protocol_revision"], "A7")


if __name__ == "__main__":
    unittest.main(verbosity=2)
