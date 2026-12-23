"""Score early decisions on fixed, offline prefix predictions."""

from __future__ import annotations

from msawf.constants import CONFIDENCE_THRESHOLDS, L_MAX, STABILITY_THRESHOLDS

from .closed_world import ClosedWorldEvaluator
from .prediction import EvaluationBatch, EvaluationResult
from .prefix import FixedPrefixEvaluator, PrefixReplay


class EarlyDecisionEvaluator:
    def __init__(
        self,
        evaluator: ClosedWorldEvaluator,
        *,
        k: int = 5,
        confidence_threshold: float = 0.70,
        stability_threshold: float = 0.70,
        enabled: bool = True,
    ) -> None:
        if evaluator.k != k or k != 5:
            raise ValueError("the streaming comparison is defined for five tabs")
        if confidence_threshold not in CONFIDENCE_THRESHOLDS or stability_threshold not in STABILITY_THRESHOLDS:
            raise ValueError("thresholds outside the reported sensitivity grid")
        self.evaluator = evaluator
        self.thresholds = (confidence_threshold, stability_threshold) if enabled else None

    def score(self, replay: PrefixReplay) -> EvaluationResult:
        if replay.k != 5:
            raise ValueError("the streaming comparison is defined for five tabs")
        return replay.summarize(L_MAX, thresholds=self.thresholds)

    def evaluate(
        self, batch: EvaluationBatch, *, insertion_probability: float = 0.0
    ) -> EvaluationResult:
        replay = FixedPrefixEvaluator(self.evaluator).collect(
            batch, insertion_probability=insertion_probability
        )
        return self.score(replay)
