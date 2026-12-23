"""Validate supplied defense metadata and replacement sets. No traffic simulation."""

from collections import Counter
from typing import Mapping, Sequence

import numpy as np

from msawf.constants import SUPPORT_SEEDS

PAPER_DEFENSES = {
    "WTF-PAD": {"configuration": "normal_rcv", "distributions": "supplied"},
    "FRONT": {"configuration": "FT-2", "N_c": 2500, "N_s": 2500,
              "W_min_seconds": 1, "W_max_seconds": 14},
    "Tamaraw": {"out_seconds": 0.04, "in_seconds": 0.012, "L": 50},
}


def validate_replacements(
    groups_by_root: Mapping[str, str],
    evaluation_roots: Sequence[str],
    support_by_k: Mapping[int, Sequence[tuple[str, bool]]],
) -> None:
    """A support row contains the original trace ID and whether its view is defended."""
    counts = Counter(groups_by_root.values())
    if len(counts) != 100 or set(counts.values()) != {40}:
        raise ValueError("expected 40 support roots for each of 100 groups")
    if len(evaluation_roots) != 1300 or len(set(evaluation_roots)) != 1300:
        raise ValueError("expected 1300 distinct query roots")
    if set(groups_by_root).intersection(evaluation_roots):
        raise ValueError("evaluation and support roots overlap")
    if set(support_by_k) != {0, 1, 5, 10}:
        raise ValueError("missing defense conditions")
    previous = set()
    for k, rows in sorted(support_by_k.items()):
        if len(rows) != 4000 or {root for root, _ in rows} != set(groups_by_root):
            raise ValueError("each original support root must occur exactly once")
        if any(type(flag) is not bool for _, flag in rows):
            raise ValueError("defense flags must be boolean")
        defended = {root for root, flag in rows if flag}
        by_group = Counter(groups_by_root[root] for root in defended)
        if not previous.issubset(defended) or any(by_group[g] != k for g in counts):
            raise ValueError("defended replacements must be nested and equal k per group")
        previous = defended


def defense_mean_sd(scores_by_defense: Mapping[str, Mapping[int, float]]) -> tuple[float, float]:
    """Average the three micro-F1 values per seed before computing sample SD."""
    if set(scores_by_defense) != set(PAPER_DEFENSES):
        raise ValueError("all three defense conditions are required")
    if any(set(scores) != set(SUPPORT_SEEDS) for scores in scores_by_defense.values()):
        raise ValueError("expected the five matched seeds for every defense")
    values = np.array([[scores[s] for s in SUPPORT_SEEDS] for scores in scores_by_defense.values()])
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("supply micro-F1 scores in [0,1]")
    run_scores = values.mean(axis=0)
    return float(run_scores.mean()), float(run_scores.std(ddof=1))
