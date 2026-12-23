"""Open-world labels and offline scoring of held-out predictions."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from msawf.constants import CANONICAL_SEED, OPEN_WORLD_CLASSES

from .closed_world import ClosedWorldEvaluator
from .metrics import _micro_scores, _validate_probabilities_targets, a_at_k

if TYPE_CHECKING:
    from .core import PredictionEngine

OPEN_WORLD_PROTOCOL = "msawf-open-world-v3"


def encode_open_world_target(
    monitored_classes: Iterable[int], *, contains_unmonitored: bool
) -> Tensor:
    """Only monitored websites have output columns, including in mixed traces."""
    labels = torch.zeros(OPEN_WORLD_CLASSES, dtype=torch.float32)
    for class_index in monitored_classes:
        if not 0 <= class_index < OPEN_WORLD_CLASSES:
            raise ValueError("monitored class must be in [0,99]")
        labels[class_index] = 1
    if not labels.any().item() and not contains_unmonitored:
        raise ValueError("a trace must contain monitored or unmonitored traffic")
    return labels


class OpenWorldEvaluator(ClosedWorldEvaluator):
    """Primary monitored-only A@2. Detection needs separate calibration scores."""

    protocol_version = OPEN_WORLD_PROTOCOL

    def __init__(self, engine: PredictionEngine, *, run_seed: int = CANONICAL_SEED) -> None:
        super().__init__(engine, run_seed=run_seed, k=2)


def _areas(scores: Tensor, positive: Tensor) -> tuple[float, float, float]:
    """Integrate at distinct scores. Both PR conventions are reported explicitly."""
    order = scores.argsort(descending=True)
    sorted_scores = scores[order]
    ends = torch.ones_like(positive)
    ends[:-1] = sorted_scores[1:] != sorted_scores[:-1]
    hits = positive[order].double()
    tp = hits.cumsum(0)[ends]
    fp = (1 - hits).cumsum(0)[ends]
    recall = torch.cat((tp.new_zeros(1), tp / tp[-1]))
    fpr = torch.cat((fp.new_zeros(1), fp / fp[-1]))
    precision = torch.cat((tp.new_ones(1), tp / (tp + fp)))
    return (
        torch.trapezoid(recall, fpr).item(),
        torch.trapezoid(precision, recall).item(),
        (recall.diff() * precision[1:]).sum().item(),
    )


def score_open_world(
    probabilities: Tensor,
    targets: Tensor,
    *,
    test_ids: Sequence[str],
    calibration_probabilities: Tensor,
    calibration_targets: Tensor,
    calibration_ids: Sequence[str],
    extended: bool = False,
) -> dict[str, float]:
    """Summarize saved per-run scores, with a separate 200-background calibration set.

    IDs must refer to original records. The same calibration set can be reused for
    all extended subgroups. All rates and areas are fractions.
    """
    for probs, labels, ids in (
        (probabilities, targets, test_ids),
        (calibration_probabilities, calibration_targets, calibration_ids),
    ):
        _validate_probabilities_targets(probs, labels)
        if probs.shape[1] != OPEN_WORLD_CLASSES:
            raise ValueError("expected 100 monitored website columns")
        if len(ids) != len(probs) or len(set(ids)) != len(ids) or not all(ids):
            raise ValueError("each row requires a unique original record ID")
    if len(calibration_ids) != 200 or calibration_targets.any().item():
        raise ValueError("calibration requires 200 unmonitored rows")
    if set(test_ids).intersection(calibration_ids):
        raise ValueError("calibration and test records overlap")
    positive = targets.bool().any(dim=1)
    if positive.all() or not positive.any():
        raise ValueError("detection metrics require both monitored and background test rows")
    scores = probabilities.amax(dim=1)
    calibration = calibration_probabilities.amax(dim=1)
    threshold = calibration.topk(3).values[-1].item()
    detected = scores > threshold
    roc, pr, ap = _areas(scores, positive)
    result = {
        "threshold": threshold,
        "calibration_fpr": (calibration > threshold).double().mean().item(),
        "test_fpr": detected[~positive].double().mean().item(),
        "tpr": detected[positive].double().mean().item(),
        "auroc": roc,
        "auprc_trapezoid": pr,
        "average_precision": ap,
    }
    if extended:
        # Rejected rows contribute an empty prediction, retaining their true labels.
        joint = probabilities.masked_fill(~detected[:, None], 0)
        p, r, f1 = _micro_scores(joint, targets, 0.5)
        result.update(joint_precision=p, joint_recall=r, joint_f1=f1)
    else:
        if not (targets[positive].sum(dim=1) == 2).all():
            raise ValueError("primary open-world monitored rows require two websites")
        score = a_at_k(probabilities, targets, k=2)
        assert score is not None
        result["a_at_2"] = score
    return result
