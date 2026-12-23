"""Paper-defined multi-label and streaming evaluation metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor


def _validate_probabilities_targets(probabilities: Tensor, targets: Tensor) -> None:
    if probabilities.ndim != 2 or probabilities.shape != targets.shape:
        raise ValueError("probabilities and targets must have the same [N,C] shape")
    if probabilities.shape[0] == 0 or probabilities.shape[1] == 0:
        raise ValueError("evaluation tensors must not be empty")
    if not torch.isfinite(probabilities).all().item():
        raise ValueError("probabilities must be finite")
    if not ((probabilities >= 0) & (probabilities <= 1)).all().item():
        raise ValueError("probabilities must be within [0,1]")
    if not (((targets == 0) | (targets == 1)).all().item()):
        raise ValueError("targets must be binary multi-hot values")


def probabilities_from_logits(logits: Tensor) -> Tensor:
    if logits.ndim != 2 or not torch.isfinite(logits).all().item():
        raise ValueError("logits must be a finite [N,C] tensor")
    return torch.sigmoid(logits)


def _micro_scores(
    probabilities: Tensor, targets: Tensor, threshold: float
) -> tuple[float, float, float]:
    """Pool counts over a complete run, with zero for undefined ratios."""
    _validate_probabilities_targets(probabilities, targets)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be within [0,1]")
    predicted = probabilities >= threshold
    truth = targets == 1
    tp = (predicted & truth).sum().item()
    fp = (predicted & ~truth).sum().item()
    fn = (~predicted & truth).sum().item()
    return (
        tp / (tp + fp) if tp + fp else 0.0,
        tp / (tp + fn) if tp + fn else 0.0,
        2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    )


def multilabel_precision(
    probabilities: Tensor, targets: Tensor, *, threshold: float = 0.5
) -> float:
    return _micro_scores(probabilities, targets, threshold)[0]


def multilabel_recall(
    probabilities: Tensor, targets: Tensor, *, threshold: float = 0.5
) -> float:
    return _micro_scores(probabilities, targets, threshold)[1]


def multilabel_f1(
    probabilities: Tensor, targets: Tensor, *, threshold: float = 0.5
) -> float:
    return _micro_scores(probabilities, targets, threshold)[2]


def top_k_sets(probabilities: Tensor, *, k: int = 5) -> tuple[tuple[int, ...], ...]:
    if probabilities.ndim != 2 or not torch.isfinite(probabilities).all().item():
        raise ValueError("probabilities must be a finite [N,C] tensor")
    if k <= 0 or k > probabilities.shape[1]:
        raise ValueError("k must be between 1 and the class count")
    indices = torch.topk(probabilities, k=k, dim=1).indices.detach().cpu().tolist()
    return tuple(tuple(int(index) for index in row) for row in indices)


def a_at_k(probabilities: Tensor, targets: Tensor, *, k: int = 5) -> float | None:
    """Conditional ranking score. Background-only rows are outside its denominator."""
    _validate_probabilities_targets(probabilities, targets)
    top_sets = top_k_sets(probabilities, k=k)
    scores: list[float] = []
    for row, top_set in zip(targets, top_sets):
        true_set = set(torch.nonzero(row == 1, as_tuple=False).flatten().tolist())
        if true_set:
            scores.append(len(true_set.intersection(top_set)) / len(true_set))
    return sum(scores) / len(scores) if scores else None


def oracle_cardinality_accuracy(probabilities: Tensor, targets: Tensor) -> float | None:
    """Mixed-tab ranking only. Never use the supplied cardinalities for micro scores."""
    _validate_probabilities_targets(probabilities, targets)
    sizes = targets.sum(dim=1).long()
    total = 0.0
    count = 0
    for size in sizes.unique().tolist():
        if size:
            rows = sizes == size
            score = a_at_k(probabilities[rows], targets[rows], k=size)
            assert score is not None
            n = int(rows.sum().item())
            total += n * score
            count += n
    return total / count if count else None


@dataclass(frozen=True)
class MetricValues:
    precision: float
    recall: float
    f1: float
    a_at_k: float | None

    def to_dict(self, *, k: int = 5) -> dict[str, float]:
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            **({f"a_at_{k}": self.a_at_k} if self.a_at_k is not None else {}),
        }


def evaluate_multilabel_metrics(
    probabilities: Tensor,
    targets: Tensor,
    *,
    threshold: float = 0.5,
    k: int = 5,
) -> MetricValues:
    """Score all rows for micro metrics and monitored rows for A@K."""
    top_k_score = a_at_k(probabilities, targets, k=k)
    precision, recall, f1 = _micro_scores(probabilities, targets, threshold)
    return MetricValues(
        precision=precision,
        recall=recall,
        f1=f1,
        a_at_k=top_k_score,
    )


def degradation_rate(clean_f1: float, strong_noise_f1: float) -> float:
    if not all(math.isfinite(value) and value >= 0 for value in (clean_f1, strong_noise_f1)):
        raise ValueError("F1 values must be finite and non-negative")
    return ((clean_f1 - strong_noise_f1) / clean_f1 * 100.0) if clean_f1 > 0 else 0.0


def average_decision_length(decision_lengths: Sequence[int]) -> float:
    if not decision_lengths or any(length <= 0 for length in decision_lengths):
        raise ValueError("decision lengths must be a non-empty positive sequence")
    return sum(decision_lengths) / len(decision_lengths)


def average_observation_ratio(
    decision_lengths: Sequence[int], *, max_length: int = 15_000
) -> float:
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    return average_decision_length(decision_lengths) / max_length * 100.0


def early_decision_rate(decision_kinds: Sequence[str]) -> float:
    """EDR uses all episodes. A short terminal fallback is not an early exit."""
    if not decision_kinds or not set(decision_kinds) <= {"early", "fallback", "cap", "budget", "undecided"}:
        raise ValueError("supply the decision category for every episode")
    return 100.0 * decision_kinds.count("early") / len(decision_kinds)


def split_mean_std(values: Sequence[float], *, correction: int) -> tuple[float, float]:
    """Aggregate splits while forcing the caller to state the std convention."""

    if not values or correction not in (0, 1) or len(values) <= correction:
        raise ValueError("values and correction do not define a valid standard deviation")
    tensor = torch.tensor(tuple(values), dtype=torch.float64)
    return float(tensor.mean().item()), float(tensor.std(correction=correction).item())
