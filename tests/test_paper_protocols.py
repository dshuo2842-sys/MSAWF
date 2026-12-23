"""Check the paper's budgets and offline scoring without a model or checkpoint."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import torch

from msawf.constants import L_MAX, OMEGA, SUPPORT_SEEDS
from msawf.evaluation import (
    ClosedWorldEvaluator,
    EarlyDecisionEvaluator,
    EvaluationBatch,
    FixedPrefixEvaluator,
    OpenWorldEvaluator,
    encode_open_world_target,
    multilabel_f1,
    oracle_cardinality_accuracy,
    score_open_world,
)
from msawf.evaluation.metrics import a_at_k
from msawf.runtime import DeterministicBatchLoader, iter_cycled_pairs
from msawf.trainers.common import initialize_modules
from msawf.utils.config import ConfigError, ExperimentConfig


def loader(size, domain, batch_size=64):
    return DeterministicBatchLoader(
        range(size), batch_size=batch_size, base_seed=18, domain=domain, collate_fn=tuple
    )


class BudgetTests(unittest.TestCase):
    def test_canonical_config_and_grid(self):
        for seed in SUPPORT_SEEDS:
            cfg = ExperimentConfig.from_mapping({"training": {"seed": seed}})
            self.assertEqual(cfg.evaluation.multilabel_reduction, "micro")
        ExperimentConfig.from_mapping({"training": {"seed": 123, "paired_significance": True}})
        with self.assertRaises(ConfigError):
            ExperimentConfig.from_mapping({"training": {"seed": 123}})
        for value in (0, 0.1, 0.3, 0.5, 0.7, 1.0):
            ExperimentConfig.from_mapping({"loss": {"lambda_rob": value}})
        with self.assertRaises(ConfigError):
            ExperimentConfig.from_mapping({"evaluation": {"multilabel_reduction": "samples"}})
        with self.assertRaises(ConfigError):
            ExperimentConfig.from_mapping({
                "few_shot": {"sampling_groups": 400, "shot": 10, "support_size": 1000},
            })

    def test_paired_initialization(self):
        def initialize(variant):
            return initialize_modules(
                lambda: (torch.nn.Linear(2, 2), torch.nn.Linear(2, 1)),
                base_seed=18, method_variant=variant, class_schema="closed-world",
                split_id="split-0",
            )
        (a, _), first = initialize("msawf")
        (b, _), second = initialize("control")
        self.assertEqual(first, second)
        torch.testing.assert_close(a.weight, b.weight)

    def test_target_crosses_epoch_boundaries_even_when_longer_than_source(self):
        source, target = loader(5, "source", 3), loader(13, "target", 3)
        actual = [pair.target for e in range(1, 6)
                  for pair in iter_cycled_pairs(source, target, epoch=e)]
        expected = [b for i in range(2) for b in target.iter_epoch(epoch=1, cycle=i)]
        self.assertEqual(actual, expected)
        resumed = iter_cycled_pairs(source, target, epoch=3)
        self.assertEqual([p.target for p in resumed], expected[4:6])

    def test_table_budgets_from_actual_sampler(self):
        source = loader(10000, "source")
        for nt, updates, target_uses, views in (
            (1000, 11790, 196256, 1496256),
            (4000, 14140, 199392, 1799392),
        ):
            target = loader(nt, "target")
            counts = [(len(p.source), len(p.target)) for e in range(1, 21)
                      for p in iter_cycled_pairs(source, target, epoch=e)]
            self.assertEqual(len(counts), 3140)
            self.assertEqual(sum(x for x, _ in counts), 200000)
            self.assertEqual(sum(y for _, y in counts), target_uses)
            self.assertEqual(50 * (len(source) + len(target)) + len(counts), updates)
            self.assertEqual(100 * (10000 + nt) + sum(x + y for x, y in counts), views)


class ScoringTests(unittest.TestCase):
    def test_oracle_ranking_and_thresholding_have_different_inputs(self):
        probs = torch.tensor([[0.45, 0.4, 0.3], [0.4, 0.3, 0.45]])
        targets = torch.tensor([[1, 1, 0], [0, 0, 1]])
        self.assertEqual(oracle_cardinality_accuracy(probs, targets), 1.0)
        self.assertEqual(multilabel_f1(probs, targets), 0.0)

    def test_open_world_monitoring_and_joint_denominators(self):
        background = encode_open_world_target((), contains_unmonitored=True)
        self.assertEqual(background.shape, (100,))
        self.assertFalse(background.any())
        calibration = torch.zeros(200, 100)
        calibration[:4, 0] = torch.tensor([0.99, 0.8, 0.6, 0.6])
        targets = torch.zeros(4, 100)
        targets[:2, :2] = 1
        probs = torch.zeros_like(targets)
        probs[:, :2] = torch.tensor([[0.9, 0.8], [0.6, 0.6], [0.7, 0.1], [0.4, 0.0]])
        options = dict(
            test_ids=("one", "two", "three", "four"),
            calibration_ids=tuple(str(i) for i in range(200)),
            calibration_probabilities=calibration,
            calibration_targets=torch.zeros_like(calibration),
        )
        primary = score_open_world(probs, targets, **options)
        self.assertEqual(primary["a_at_2"], 1.0)
        self.assertEqual(primary["calibration_fpr"], 0.01)
        self.assertEqual(primary["test_fpr"], 0.5)
        self.assertEqual(primary["tpr"], 0.5)
        self.assertEqual(primary["auroc"], 0.75)
        self.assertAlmostEqual(primary["average_precision"], 5 / 6)
        self.assertAlmostEqual(primary["auprc_trapezoid"], 19 / 24)
        extended = score_open_world(probs, targets, extended=True, **options)
        self.assertAlmostEqual(extended["joint_f1"], 4 / 7)
        self.assertNotIn("a_at_2", extended)
        self.assertIsNone(a_at_k(probs[2:], targets[2:], k=2))
        options["test_ids"] = ("0", "two", "three", "four")
        with self.assertRaisesRegex(ValueError, "overlap"):
            score_open_world(probs, targets, **options)

    def test_ties_at_threshold_are_rejected(self):
        calibration = torch.full((200, 100), 0.5)
        labels = torch.zeros(2, 100)
        labels[0, :2] = 1
        result = score_open_world(
            calibration[:2], labels, test_ids=("a", "b"),
            calibration_ids=tuple(str(i) for i in range(200)),
            calibration_targets=torch.zeros_like(calibration),
            calibration_probabilities=calibration,
        )
        self.assertEqual(result["auroc"], 0.5)
        self.assertEqual(result["test_fpr"], 0)
        self.assertEqual(result["calibration_fpr"], 0)


class StubEngine:
    expected_output_dim = 100
    config_digest = "test"

    def __init__(self, name="model"):
        self.checkpoint = SimpleNamespace(
            content_digest=name, method_variant=name, artifact_status="synthetic_smoke"
        )
        self.sizes = []

    def validate_batch(self, batch):
        assert len(batch.traces) == len(batch.trace_ids)

    def infer(self, traces):
        self.sizes.append(len(traces))
        result = torch.zeros(len(traces), 100)
        result[:, :5] = torch.where(traces[:, :1] > 0, 0.85, 0.55)
        return result


def episodes(lengths):
    traces = torch.zeros(len(lengths), L_MAX)
    for i, length in enumerate(lengths):
        traces[i, :length] = 1 if i == 2 else -1
    targets = torch.zeros(len(lengths), 100)
    targets[:, :5] = 1
    ids = tuple(str(i) for i in range(len(lengths)))
    return EvaluationBatch(
        traces, targets, ids, ids, ("query",) * len(ids), "split-0", "pool", "manifest"
    )


class ReplayTests(unittest.TestCase):
    def test_fallback_coverage_and_cap(self):
        engine = StubEngine()
        evaluator = ClosedWorldEvaluator(engine)
        replay = FixedPrefixEvaluator(evaluator).collect(episodes((2999, 6200, 8000, 15000)))
        self.assertEqual(engine.sizes, [3, 3, 2, 1, 1])
        result = EarlyDecisionEvaluator(evaluator).score(replay)
        self.assertEqual([r.decision_kind for r in result.predictions],
                         ["undecided", "fallback", "early", "cap"])
        self.assertEqual([r.prefix_length for r in result.predictions], [0, 5000, 5000, 15000])
        self.assertEqual([r.decision_length for r in result.predictions], [None, 6200, 5000, 15000])
        metrics = result.aggregate.metrics
        self.assertEqual(metrics["coverage"], 75)
        self.assertEqual(metrics["edr"], 25)
        self.assertAlmostEqual(metrics["adl"], 26200 / 3)
        self.assertEqual(metrics["a_at_5"], 1)
        self.assertEqual(metrics["a_at_5_all"], 0.75)
        off = EarlyDecisionEvaluator(evaluator, enabled=False).score(replay)
        self.assertEqual(off.aggregate.metrics["edr"], 0)
        self.assertAlmostEqual(off.aggregate.metrics["adl"], 29200 / 3)
        self.assertEqual(replay.summarize(3000).aggregate.metrics["adl"], 3000)
        self.assertEqual(replay.summarize(3000).aggregate.metrics["at_budget"], 75)
        self.assertEqual(replay.summarize(3000).aggregate.metrics["end_fallback"], 0)
        self.assertEqual(len(engine.sizes), len(OMEGA))

    def test_all_undecided(self):
        evaluator = ClosedWorldEvaluator(StubEngine())
        result = EarlyDecisionEvaluator(evaluator).evaluate(episodes((0, 2999)))
        self.assertEqual(result.aggregate.metrics["no_decision"], 100)
        self.assertEqual(result.aggregate.metrics["a_at_5_all"], 0)
        self.assertNotIn("adl", result.aggregate.metrics)
        self.assertNotIn("a_at_5", result.aggregate.metrics)

    def test_same_realization_for_all_methods_and_budgets(self):
        batch = episodes((2950, 5000))
        first = ClosedWorldEvaluator(StubEngine("a"), run_seed=28)
        second = ClosedWorldEvaluator(StubEngine("b"), run_seed=28)
        x = first._condition_traces(batch, prefix_length=L_MAX, insertion_probability=0.2)
        y = second._condition_traces(
            replace(batch, manifest_digest="another"), prefix_length=3000,
            insertion_probability=0.2,
        )
        torch.testing.assert_close(x[:, :3000], y[:, :3000])
        self.assertEqual(y[:, 3000:].count_nonzero().item(), 0)
        self.assertGreater(x[0].count_nonzero().item(), 3000)

    def test_primary_open_world_uses_only_monitored_rows_for_ranking(self):
        batch = episodes((3200, 3400))
        batch.labels[0].zero_()
        batch.labels[1, 2:] = 0
        result = OpenWorldEvaluator(StubEngine()).evaluate(batch)
        self.assertEqual(len(result.predictions[0].top_k_set), 2)
        self.assertNotIn("a_at_5", result.aggregate.metrics)
        self.assertIn("a_at_2", result.aggregate.metrics)
