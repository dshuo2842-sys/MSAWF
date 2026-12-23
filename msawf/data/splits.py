"""Canonical five-split generation using immutable shared manifests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from msawf.constants import (
    CANONICAL_CONSUMER_METHODS,
    CANONICAL_SEED,
    FIVE_SPLIT_PROTOCOL,
    SUPPORT_SEEDS,
)
from msawf.data.kshot import KShotSelection, select_multilabel_kshot
from msawf.data.leakage import validate_manifest_leakage
from msawf.data.manifest import Manifest, TargetSplitManifestEntry
from msawf.data.schema import TraceRecord


class FiveSplitProtocolError(ValueError):
    """Raised for an invalid five-run sampling configuration."""


@dataclass(frozen=True)
class GeneratedSplit:
    """One deterministic selection and its shared immutable manifest."""

    selection: KShotSelection
    manifest: Manifest

    @property
    def manifest_id(self) -> str:
        return self.manifest.digest

    def manifest_id_for_method(self, method: str) -> str:
        """Return the same canonical manifest ID for every approved method."""

        if method.casefold() not in {name.casefold() for name in self.manifest.consumer_methods}:
            raise FiveSplitProtocolError(f"method is not an approved consumer: {method}")
        return self.manifest.digest


@dataclass(frozen=True)
class FiveSplitCollection:
    """Five seeded runs sharing the same held-out evaluation set."""

    splits: tuple[GeneratedSplit, ...]
    base_seed: int
    dataset_fingerprint: str

    def for_split(self, split_id: str) -> GeneratedSplit:
        for generated in self.splits:
            if generated.selection.split_id == split_id:
                return generated
        raise KeyError(split_id)


def _target_entry(
    record: TraceRecord,
    *,
    split_id: str,
    role: str,
    seed: int,
    dataset_fingerprint: str,
) -> TargetSplitManifestEntry:
    return TargetSplitManifestEntry(
        trace_id=record.trace_id,
        root_provenance_id=str(record.root_provenance_id),
        split_id=split_id,
        role=role,
        labels=record.active_label_indices,
        seed=seed,
        dataset_fingerprint=dataset_fingerprint,
        source_provenance=str(record.source_provenance),
        sampling_group_id=record.sampling_group_id,
    )


def generate_five_splits(
    records: Sequence[TraceRecord],
    monitored_classes: Sequence[int],
    *,
    k: int,
    dataset_fingerprint: str,
    base_seed: int = CANONICAL_SEED,
    query_records: Sequence[TraceRecord] = (),
    expected_group_count: int | None = None,
) -> FiveSplitCollection:
    """Draw independent runs. At full support, all runs use the same pool."""

    if base_seed != CANONICAL_SEED:
        raise FiveSplitProtocolError(
            f"canonical five-split base_seed must be {CANONICAL_SEED}"
        )
    generated_splits: list[GeneratedSplit] = []
    for index, seed in enumerate(SUPPORT_SEEDS):
        split_id = f"split-{index}"
        selection = select_multilabel_kshot(
            records,
            monitored_classes,
            k=k,
            seed=seed,
            split_id=split_id,
            dataset_fingerprint=dataset_fingerprint,
            query_records=query_records,
            expected_group_count=expected_group_count,
        )
        entries = tuple(
            _target_entry(
                record,
                split_id=split_id,
                role=role,
                seed=seed,
                dataset_fingerprint=dataset_fingerprint,
            )
            for role, members in (("support", selection.support), ("query", selection.query))
            for record in members
        )
        manifest = Manifest(
            kind="target-split",
            protocol_version=FIVE_SPLIT_PROTOCOL,
            dataset_fingerprint=dataset_fingerprint,
            entries=entries,
            base_seed=base_seed,
            split_id=split_id,
            seed=seed,
            k=k,
            consumer_methods=CANONICAL_CONSUMER_METHODS,
            statistics=selection.statistics,
        )
        validate_manifest_leakage(manifest)
        generated_splits.append(
            GeneratedSplit(selection=selection, manifest=manifest)
        )

    return FiveSplitCollection(
        splits=tuple(generated_splits),
        base_seed=base_seed,
        dataset_fingerprint=dataset_fingerprint,
    )


__all__ = [
    "FiveSplitCollection",
    "FiveSplitProtocolError",
    "GeneratedSplit",
    "generate_five_splits",
]
