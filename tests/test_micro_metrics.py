"""Score regression tests with no dependency on model checkpoints."""

import unittest

import torch

from msawf.evaluation.metrics import (
    a_at_k,
    evaluate_multilabel_metrics,
    multilabel_f1,
    multilabel_precision,
    multilabel_recall,
)


class MicroMetricTests(unittest.TestCase):
    def test_micro_counts_are_pooled_before_division(self) -> None:
        # Unequal label counts and prediction counts distinguish all three averages.
        probabilities = torch.tensor([[0.5, 0.1, 0.1], [0.9, 0.1, 0.8]])
        targets = torch.tensor([[1, 0, 0], [1, 1, 0]])
        scores = evaluate_multilabel_metrics(probabilities, targets, k=2)
        self.assertAlmostEqual(scores.precision, 2 / 3)
        self.assertAlmostEqual(scores.recall, 2 / 3)
        self.assertAlmostEqual(scores.f1, 2 / 3)
        self.assertAlmostEqual(multilabel_precision(probabilities, targets), 2 / 3)
        self.assertAlmostEqual(multilabel_recall(probabilities, targets), 2 / 3)
        self.assertAlmostEqual(multilabel_f1(probabilities, targets), 2 / 3)

    def test_micro_empty_predictions_and_targets(self) -> None:
        zeros = torch.zeros(2, 3)
        ones = torch.ones_like(zeros)
        for predictions, truth in ((zeros, zeros), (zeros, ones), (ones, zeros)):
            metrics = evaluate_multilabel_metrics(predictions, truth, k=1)
            self.assertEqual((metrics.precision, metrics.recall, metrics.f1), (0, 0, 0))

    def test_unmonitored_rows_affect_micro_counts_but_not_ranking_denominator(self) -> None:
        probabilities = torch.tensor([[0.2, 0.8], [0.8, 0.4]])
        targets = torch.tensor([[0, 0], [1, 1]])
        metrics = evaluate_multilabel_metrics(probabilities, targets, k=1)
        self.assertEqual((metrics.precision, metrics.recall, metrics.f1), (0.5, 0.5, 0.5))
        self.assertEqual(metrics.a_at_k, 0.5)
        self.assertEqual(a_at_k(probabilities, targets, k=2), 1.0)

    def test_independent_runs_are_not_pooled(self) -> None:
        probabilities = torch.tensor([[0.5, 0.0], [0.5, 0.5]])
        targets = torch.tensor([[1, 0], [0, 0]])
        self.assertEqual(multilabel_f1(probabilities[:1], targets[:1]), 1.0)
        self.assertEqual(multilabel_f1(probabilities[1:], targets[1:]), 0.0)
        self.assertEqual(multilabel_f1(probabilities, targets, threshold=0.6), 0.0)


if __name__ == "__main__":
    unittest.main()
