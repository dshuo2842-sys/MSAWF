"""Nested K-shot support sets sampled per predefined group."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from msawf.constants import CLOSED_WORLD_CLASSES, MULTILABEL_KSHOT_PROTOCOL
from msawf.data.manifest import CoverageStatistics, fingerprint_records
from msawf.data.schema import TraceRecord
from msawf.utils.hashing import stable_digest


class KShotProtocolError(ValueError):
    """Raised when candidate records violate the canonical K-shot contract."""


class InfeasibleKShotError(KShotProtocolError):
    """Raised when a sampling group contains fewer than k candidates."""

    def __init__(self, insufficient_groups: Sequence[tuple[str, int]], k: int) -> None:
        self.insufficient_groups = tuple(insufficient_groups)
        details = ", ".join(
            f"group {group}: {available}/{k}"
            for group, available in self.insufficient_groups
        )
        super().__init__(f"K-shot sampling is infeasible ({details})")


@dataclass(frozen=True)
class KShotSelection:
    """Support/query membership and complete selection audit data."""

    split_id: str
    seed: int
    k: int
    support: tuple[TraceRecord, ...]
    query: tuple[TraceRecord, ...]
    statistics: CoverageStatistics

    @property
    def support_trace_ids(self) -> tuple[str, ...]:
        return tuple(record.trace_id for record in self.support)

    @property
    def query_trace_ids(self) -> tuple[str, ...]:
        return tuple(record.trace_id for record in self.query)


def _validate_candidates(
    records: Sequence[TraceRecord],
    monitored_classes: Sequence[int],
    k: int,
    seed: int,
    split_id: str,
    dataset_fingerprint: str,
) -> tuple[tuple[TraceRecord, ...], tuple[int, ...]]:
    canonical_records = tuple(sorted(records, key=lambda record: record.trace_id))
    classes = tuple(monitored_classes)
    if not canonical_records:
        raise KShotProtocolError("target candidate records must not be empty")
    if classes != tuple(sorted(set(classes))) or any(class_id < 0 for class_id in classes):
        raise KShotProtocolError(
            "monitored_classes must be unique, sorted, non-negative indices"
        )
    if not classes:
        raise KShotProtocolError("monitored_classes must not be empty")
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise KShotProtocolError("K must be a positive integer")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**64:
        raise KShotProtocolError("seed must be an unsigned 64-bit integer")
    if not split_id.strip():
        raise KShotProtocolError("split_id must not be empty")
    trace_ids = [record.trace_id for record in canonical_records]
    root_ids = [record.root_provenance_id for record in canonical_records]
    if len(trace_ids) != len(set(trace_ids)):
        raise KShotProtocolError("target candidates contain duplicated trace_id")
    if len(root_ids) != len(set(root_ids)):
        raise KShotProtocolError(
            "target candidates contain duplicated root provenance; canonical "
            "support/query selection requires one record per root"
        )
    maximum_class = max(classes)
    for record in canonical_records:
        if record.labels.numel() <= maximum_class:
            raise KShotProtocolError(
                f"record {record.trace_id} label dimension excludes a monitored class"
            )
    actual_fingerprint = fingerprint_records(canonical_records)
    if actual_fingerprint != dataset_fingerprint:
        raise KShotProtocolError(
            "dataset fingerprint mismatch: "
            f"expected {dataset_fingerprint}, actual {actual_fingerprint}"
        )
    return canonical_records, classes


def _group_candidates(
    records: Sequence[TraceRecord],
    classes: tuple[int, ...],
) -> dict[str, list[TraceRecord]]:
    monitored = set(classes)
    explicit = records[0].sampling_group_id is not None
    groups: dict[str, list[TraceRecord]] = {}
    group_labels: dict[str, tuple[int, ...]] = {}
    for record in records:
        labels = record.active_label_indices
        if not labels or not monitored.issuperset(labels):
            raise KShotProtocolError(
                f"support candidate {record.trace_id} requires a nonempty set of monitored labels"
            )
        if (record.sampling_group_id is not None) != explicit:
            raise KShotProtocolError("sampling_group_id is missing for part of the pool")
        group = record.sampling_group_id
        if group is None:
            # Two FMWF groups share the same unordered pair. Multi-hot labels
            # cannot recover the original group assignments in this setting.
            if len(classes) == CLOSED_WORLD_CLASSES and len(labels) == 2:
                raise KShotProtocolError(
                    "provide original sampling_group_id values for two-tab and mixed FMWF pools"
                )
            group = "labels:" + ",".join(map(str, labels))
        if group_labels.setdefault(group, labels) != labels:
            raise KShotProtocolError(f"inconsistent website labels in group {group!r}")
        groups.setdefault(group, []).append(record)
    return groups


def select_multilabel_kshot(
    records: Sequence[TraceRecord],
    monitored_classes: Sequence[int],
    *,
    k: int,
    seed: int,
    split_id: str,
    dataset_fingerprint: str,
    query_records: Sequence[TraceRecord] = (),
    expected_group_count: int | None = None,
) -> KShotSelection:
    """Take k traces without replacement from each predefined support group.

    Pass the complete support pool for every k. Group IDs must come from the
    original data whenever several groups share a label set. Only a separate,
    fixed query collection can supply evaluation records.
    """
    canonical_records, classes = _validate_candidates(
        records, monitored_classes, k, seed, split_id, dataset_fingerprint
    )
    query = tuple(sorted(query_records, key=lambda record: record.trace_id))
    pool_ids = {record.trace_id for record in canonical_records}
    pool_roots = {record.root_provenance_id for record in canonical_records}
    for record in query:
        if record.trace_id in pool_ids or record.root_provenance_id in pool_roots:
            raise KShotProtocolError("query duplicates another query or overlaps the support pool")
        pool_ids.add(record.trace_id)
        pool_roots.add(record.root_provenance_id)

    groups = _group_candidates(canonical_records, classes)
    if expected_group_count is not None and len(groups) != expected_group_count:
        raise KShotProtocolError(
            f"expected {expected_group_count} sampling groups, found {len(groups)}"
        )
    insufficient = tuple(
        (group, len(items)) for group, items in sorted(groups.items()) if len(items) < k
    )
    if insufficient:
        raise InfeasibleKShotError(insufficient, k)

    selected: list[TraceRecord] = []
    for group, items in sorted(groups.items()):
        # The order depends on the run and group, never on k or the method.
        ordered = sorted(
            items,
            key=lambda r: stable_digest(MULTILABEL_KSHOT_PROTOCOL, seed, group, r.trace_id),
        )
        selected.extend(ordered[:k])

    support = tuple(sorted(selected, key=lambda record: record.trace_id))
    coverage = Counter(label for record in support for label in record.active_label_indices)

    per_class = tuple((class_id, coverage[class_id]) for class_id in classes)
    coverage_values = [count for _, count in per_class]
    statistics = CoverageStatistics(
        support_record_count=len(support),
        query_record_count=len(query),
        per_class_coverage=per_class,
        min_coverage=min(coverage_values),
        max_coverage=max(coverage_values),
        mean_coverage=sum(coverage_values) / len(coverage_values),
        selected_trace_ids=tuple(record.trace_id for record in support),
        selection_order=tuple(record.trace_id for record in selected),
        pruned_trace_ids=(),
    )
    return KShotSelection(
        split_id=split_id,
        seed=seed,
        k=k,
        support=support,
        query=query,
        statistics=statistics,
    )


__all__ = [
    "InfeasibleKShotError",
    "KShotProtocolError",
    "KShotSelection",
    "MULTILABEL_KSHOT_PROTOCOL",
    "select_multilabel_kshot",
]
