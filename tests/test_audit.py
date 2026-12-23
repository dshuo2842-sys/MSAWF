"""Data-integrity, budget and statistical checks with synthetic inputs only."""

from dataclasses import replace
import unittest

import numpy as np

from msawf.constants import SUPPORT_SEEDS
from msawf.data.defense_audit import PAPER_DEFENSES, defense_mean_sd, validate_replacements
from msawf.data.leakage import LeakageError
from msawf.data.paper_partitions import audit_inputs, five_tab_holdout, validate_five_tab_counts
from msawf.evaluation.budgets import comparison_budgets
from msawf.evaluation.prediction import AggregateRecord
from msawf.evaluation.reporting import aggregate_metric_across_splits, build_method_comparison
from msawf.evaluation.statistics import (
    mean_run_micro_f1,
    paired_comparisons,
    paired_stratified_indices,
)


class PartitionTests(unittest.TestCase):
    def test_duplicate_content_is_independent_of_name_and_padding(self):
        dup = audit_inputs({"query": {"a": [1, -1], "b": [1, -1, 0]}})
        self.assertEqual(dup, {"query": {"b": "a"}})
        with self.assertRaisesRegex(LeakageError, "original overlap"):
            audit_inputs({"pool": {"a": [1, 1, 0]}, "query": {"other": [1, 1]}})
        prefix = [1] * 15000
        with self.assertRaisesRegex(LeakageError, "model input overlap"):
            audit_inputs({"source": {"x": prefix + [1]}, "query": {"y": prefix + [-1]}})

    def test_one_based_holdout_and_exclusion(self):
        groups = [tuple(sorted((i + j) % 100 for j in range(5))) for i in range(100)]
        split = five_tab_holdout(groups[::-1])
        self.assertEqual(len(split.seen), 80)
        self.assertEqual(len(split.unseen), 20)
        self.assertIn(sorted(groups)[3], split.unseen)
        source = list(split.seen) * 100
        support = list(split.seen) * 10
        validate_five_tab_counts(source, support, groups * 13, shot=10, holdout=True)
        with self.assertRaisesRegex(ValueError, "source"):
            validate_five_tab_counts(groups * 100, support, groups * 13, shot=10, holdout=True)

    def test_nested_defense_replacements(self):
        groups = {f"{i}-{j}": str(i) for i in range(100) for j in range(40)}
        test = [f"q{i}" for i in range(1300)]
        settings = {
            k: [(root, int(root.split("-")[1]) < k) for root in groups] for k in (0, 1, 5, 10)
        }
        validate_replacements(groups, test, settings)
        settings[5][1] = settings[5][0]
        with self.assertRaisesRegex(ValueError, "exactly once"):
            validate_replacements(groups, test, settings)
        paired = {key: dict.fromkeys(SUPPORT_SEEDS, value)
                  for key, value in zip(PAPER_DEFENSES, (0.2, 0.4, 0.6))}
        mean, sd = defense_mean_sd(paired)
        self.assertAlmostEqual(mean, 0.4)
        self.assertAlmostEqual(sd, 0)


class AccountingTests(unittest.TestCase):
    def test_all_six_budgets(self):
        for n, views in (
            (1000, (550000, 1100000, 1492512, 2975712, 1496256, 1496256)),
            (4000, (700000, 1400000, 1798784, 3596864, 1799392, 1799392)),
        ):
            budgets = comparison_budgets(10000, n)
            self.assertEqual(tuple(item.views for item in budgets.values()), views)
            self.assertEqual(budgets["MSAWF"], budgets["Fixed-Weight Bridging"])
            self.assertEqual(budgets["FMWF+Aug-U"].target_uses, budgets["MSAWF"].target_uses)
        self.assertEqual(comparison_budgets(8000, 800)["MSAWF"].updates, 9400)
        self.assertEqual(comparison_budgets(8000, 3200)["MSAWF"].updates, 11250)

    def test_paired_inference_and_ties(self):
        values = {str(i): [1.0] * 10 for i in range(5)}
        values["5"] = [0.0] * 10
        stats = paired_comparisons(values, seed=18)
        self.assertEqual(stats["0"]["p"], 2 / 1024)
        self.assertEqual(stats["0"]["p_holm"], 12 / 1024)
        self.assertEqual(stats["0"]["lower_pp"], 1)
        self.assertEqual(stats["5"]["p"], 1)

    def test_fixed_background_and_run_average(self):
        draw = next(paired_stratified_indices(seed=18))
        self.assertEqual([len(x) for x in draw], [300, 300, 300, 300, 800])
        self.assertTrue((draw[-1] >= 1200).all())
        fixed = next(paired_stratified_indices(seed=18, fixed_length=True))
        self.assertEqual([len(x) for x in fixed], [151, 214, 274, 289, 238])
        counts = np.zeros((5, 2, 3))
        counts[0, 0, 0] = 10
        counts[1:, 1, 1] = 1
        self.assertAlmostEqual(mean_run_micro_f1(counts), 0.2)

    def test_method_comparison_and_sample_sd(self):
        a = AggregateRecord(
            "msawf", "v2", "split-0", "c", "d", "m", "clean",
            (("f1", 0.6),), (), 100, "synthetic_smoke",
        )
        b = replace(a, method="FMWF+Aug")
        self.assertEqual(build_method_comparison([a, b]).manifest_digest, "m")
        other = replace(a, split_id="split-1", metric_values=(("f1", 0.8),))
        self.assertAlmostEqual(aggregate_metric_across_splits([a, other], "f1")[1], np.sqrt(0.02))
        with self.assertRaises(ValueError):
            aggregate_metric_across_splits([a, a], "f1")
