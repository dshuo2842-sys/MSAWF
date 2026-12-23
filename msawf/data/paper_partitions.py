"""Offline audits of supplied collections before sampling or augmentation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256

import torch
from torch import Tensor

from msawf.constants import L_MAX
from msawf.data.leakage import LeakageError
from msawf.data.schema import validate_trace


HOLDOUT_RANKS = frozenset({
    4, 11, 13, 20, 21, 32, 33, 34, 44, 45, 50, 60, 61, 71, 74, 76, 78, 85, 90, 95,
})


def _directions(row: Tensor | Sequence[int]) -> bytes:
    values = validate_trace(row, max_length=len(row), require_fixed_length=False)
    valid = values[:int(values.count_nonzero().item())]
    return valid.to(device="cpu", dtype=torch.int8).numpy().tobytes()


def audit_inputs(
    partitions: Mapping[str, Mapping[str, Tensor | Sequence[int]]],
) -> dict[str, dict[str, str]]:
    """Return duplicate-to-first ID maps. Fail on any cross-partition overlap.

    Supply original directions, including positions beyond L_MAX when available.
    Label, file and record IDs do not enter the digest. A second pass over
    model-visible prefixes catches collisions introduced by truncation.
    """
    duplicates: dict[str, dict[str, str]] = {key: {} for key in partitions}
    for limit in (None, L_MAX):
        index: dict[bytes, list[tuple[str, str, bytes]]] = {}
        for part, records in partitions.items():
            for trace_id, row in records.items():
                seq = _directions(row)[:limit]
                key = sha256(len(seq).to_bytes(8, "big") + seq).digest()
                bucket = index.setdefault(key, [])
                for other, first_id, previous in bucket:
                    if seq != previous:
                        continue
                    if other != part:
                        stage = "original" if limit is None else "model input"
                        raise LeakageError(
                            f"{stage} overlap between {other}/{first_id} and {part}/{trace_id}"
                        )
                    duplicates[part].setdefault(trace_id, first_id)
                    break
                else:
                    bucket.append((part, trace_id, seq))
    return duplicates


@dataclass(frozen=True)
class CombinationSplit:
    seen: frozenset[tuple[int, ...]]
    unseen: frozenset[tuple[int, ...]]


def five_tab_holdout(combinations: Sequence[Sequence[int]]) -> CombinationSplit:
    """Resolve the appendix's one-based ranks over the full list before filtering."""
    ordered = sorted({tuple(sorted(group)) for group in combinations})
    if len(ordered) != 100 or any(len(group) != 5 or len(set(group)) != 5 for group in ordered):
        raise ValueError("expected 100 distinct five-website sets")
    unseen = frozenset(ordered[i - 1] for i in HOLDOUT_RANKS)
    seen = frozenset(ordered) - unseen
    full_labels = {c for group in ordered for c in group}
    if len(full_labels) != 100 or {c for group in seen for c in group} != full_labels:
        raise ValueError("the remaining 80 groups must cover all 100 monitored websites")
    return CombinationSplit(seen, unseen)


def validate_five_tab_counts(
    source: Sequence[Sequence[int]],
    support: Sequence[Sequence[int]],
    query: Sequence[Sequence[int]],
    *,
    shot: int,
    holdout: bool = False,
) -> None:
    """Check label sets and per-combination multiplicities on a supplied split."""
    if type(shot) is not int or shot not in (10, 15, 20, 25, 30, 35, 40):
        raise ValueError("shot must be a reported closed-world budget")
    split = five_tab_holdout(query)
    all_groups = split.seen | split.unseen
    train_groups = split.seen if holdout else all_groups
    for name, rows, groups, count in (
        ("source", source, train_groups, 100),
        ("support", support, train_groups, shot),
        ("query", query, all_groups, 13),
    ):
        actual = Counter(tuple(sorted(group)) for group in rows)
        if count <= 0 or set(actual) != groups or set(actual.values()) != {count}:
            raise ValueError(f"inconsistent {name} combination counts or holdout membership")
