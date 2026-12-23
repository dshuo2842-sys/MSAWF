"""Offline replay of fixed observation budgets from one set of prefix scores."""

from __future__ import annotations

from dataclasses import dataclass, replace

from msawf.constants import L_MAX, OMEGA

from .closed_world import ClosedWorldEvaluator
from .metrics import average_decision_length, average_observation_ratio, early_decision_rate
from .prediction import AggregateRecord, EvaluationBatch, EvaluationResult, PredictionRecord

PREFIX_PROTOCOL = "msawf-fixed-prefix-v2"


@dataclass(frozen=True)
class FixedPrefixResult:
    by_prefix: tuple[tuple[int, EvaluationResult], ...]
    protocol_version: str = PREFIX_PROTOCOL


@dataclass(frozen=True)
class PrefixReplay:
    """All rows retain the same order. Empty histories denote short episodes."""

    histories: tuple[tuple[PredictionRecord, ...], ...]
    lengths: tuple[int, ...]
    templates: tuple[PredictionRecord, ...]
    k: int
    condition: str

    def summarize(
        self, budget: int, *, thresholds: tuple[float, float] | None = None
    ) -> EvaluationResult:
        if budget not in OMEGA:
            raise ValueError("budget must be a paper observation point")
        if thresholds is not None and not all(0 <= t <= 1 for t in thresholds):
            raise ValueError("confidence and stability must be probabilities")
        version = PREFIX_PROTOCOL if thresholds is None else "msawf-early-decision-v2"
        condition = f"{self.condition}-budget-{budget}"
        if thresholds is not None:
            condition += f"-tau-{thresholds[0]:g}-delta-{thresholds[1]:g}"
        rows: list[PredictionRecord] = []
        kinds: list[str] = []
        lengths: list[int] = []
        scores: list[float] = []
        for history, length, template in zip(self.histories, self.lengths, self.templates):
            observed = min(budget, length)
            eligible = [r for r in history if r.prefix_length <= observed]
            if not eligible:
                kinds.append("undecided")
                rows.append(replace(template, condition=condition, protocol_version=version))
                continue
            selected = eligible[-1]
            if observed == L_MAX:
                kind = "cap"
            elif length > budget:
                kind = "budget"
            else:
                kind = "fallback"
            if thresholds is not None:
                tau, delta = thresholds
                for previous, current in zip(eligible, eligible[1:]):
                    if current.prefix_length >= L_MAX:
                        break
                    left, right = set(previous.top_k_set), set(current.top_k_set)
                    stability = len(left & right) / len(left | right)
                    confidence = sum(current.probabilities[i] for i in right) / self.k
                    if confidence >= tau and stability >= delta:
                        selected = current
                        observed = current.prefix_length
                        kind = "early"
                        break
            lengths.append(observed)
            kinds.append(kind)
            truth = set(selected.true_set)
            if not truth:
                raise ValueError("streaming A@K requires monitored episodes")
            scores.append(len(truth.intersection(selected.top_k_set)) / len(truth))
            rows.append(replace(
                selected, decision_length=observed, decision_kind=kind,
                condition=condition, protocol_version=version,
            ))

        n = len(kinds)
        metrics = {
            "edr": early_decision_rate(kinds),
            "coverage": 100.0 * len(lengths) / n,
            "end_fallback": 100.0 * kinds.count("fallback") / n,
            "at_cap": 100.0 * kinds.count("cap") / n,
            "at_budget": 100.0 * kinds.count("budget") / n,
            "no_decision": 100.0 * kinds.count("undecided") / n,
            f"a_at_{self.k}_all": sum(scores) / n,
        }
        if lengths:
            metrics.update(adl=average_decision_length(lengths), aor=average_observation_ratio(lengths))
            metrics[f"a_at_{self.k}"] = sum(scores) / len(scores)
        first = rows[0]
        aggregate = AggregateRecord(
            method=first.method, protocol_version=version, split_id=first.split_id,
            checkpoint_digest=first.checkpoint_digest, config_digest=first.config_digest,
            manifest_digest=first.manifest_digest, condition=condition,
            metric_values=tuple(sorted(metrics.items())), split_statistics=(),
            sample_count=n, result_status=first.result_status,
        )
        return EvaluationResult(tuple(rows), aggregate)


class FixedPrefixEvaluator:
    def __init__(self, evaluator: ClosedWorldEvaluator) -> None:
        self.evaluator = evaluator

    def collect(self, batch: EvaluationBatch, *, insertion_probability: float = 0.0) -> PrefixReplay:
        """Replay a finite evaluation collection without treating padding as packets."""
        engine = self.evaluator.engine
        engine.validate_batch(batch)
        traces = self.evaluator._condition_traces(
            batch, prefix_length=L_MAX, insertion_probability=insertion_probability
        )
        lengths = tuple(traces.count_nonzero(dim=1).tolist())
        histories: list[list[PredictionRecord]] = [[] for _ in lengths]
        condition = "clean" if not insertion_probability else f"insertion-p{insertion_probability:g}"
        for prefix in OMEGA:
            indices = [i for i, length in enumerate(lengths) if length >= prefix]
            if not indices:
                break
            available = replace(
                batch, traces=traces[indices], labels=batch.labels[indices],
                trace_ids=tuple(batch.trace_ids[i] for i in indices),
                root_provenance_ids=tuple(batch.root_provenance_ids[i] for i in indices),
                roles=tuple(batch.roles[i] for i in indices),
            )
            result = self.evaluator.evaluate(available, prefix_length=prefix)
            for index, row in zip(indices, result.predictions):
                histories[index].append(replace(row, condition=condition))

        templates = tuple(
            PredictionRecord(
                trace_id=trace_id, split_id=batch.split_id,
                checkpoint_digest=engine.checkpoint.content_digest,
                config_digest=engine.config_digest, manifest_digest=batch.manifest_digest,
                condition=condition, prefix_length=0, decision_length=None,
                probabilities=(), predicted_set=(), top_k_set=(),
                true_set=tuple(batch.labels[i].nonzero().flatten().tolist()),
                method=engine.checkpoint.method_variant, protocol_version=PREFIX_PROTOCOL,
                result_status=engine.checkpoint.artifact_status, decision_kind="undecided",
            )
            for i, trace_id in enumerate(batch.trace_ids)
        )
        return PrefixReplay(
            tuple(tuple(h) for h in histories), lengths, templates, self.evaluator.k, condition
        )

    def evaluate(
        self, batch: EvaluationBatch, *, insertion_probability: float = 0.0
    ) -> FixedPrefixResult:
        replay = self.collect(batch, insertion_probability=insertion_probability)
        return FixedPrefixResult(tuple((p, replay.summarize(p)) for p in OMEGA))
