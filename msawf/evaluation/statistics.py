"""Paired analyses for existing run-level scores and saved confusion counts."""

from __future__ import annotations

from itertools import product
from typing import Mapping, Sequence

import numpy as np


def paired_comparisons(
    differences_pp: Mapping[str, Sequence[float]], *, seed: int
) -> dict[str, dict[str, float]]:
    """Six comparisons, ten matched differences each, expressed in percentage points."""
    names = list(differences_pp)
    values = np.asarray([differences_pp[name] for name in names], dtype=float)
    if values.shape != (6, 10) or not np.isfinite(values).all():
        raise ValueError("expected six rows of ten finite, paired differences")
    signs = np.array(list(product((-1, 1), repeat=10)))
    means = values.mean(axis=1)
    observed = np.abs(values.sum(axis=1))
    permuted = np.abs(signs @ values.T)
    tolerance = 1e-12 * np.maximum(1, observed)
    p = (permuted >= observed - tolerance).mean(axis=0)
    order = np.argsort(p)
    corrected = np.empty_like(p)
    corrected[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(6, 0, -1)))
    draws = np.random.default_rng(seed).integers(10, size=(20000, 10))
    lower, upper = np.percentile(values[:, draws].mean(axis=2), (2.5, 97.5), axis=1)
    return {
        name: dict(mean_pp=float(means[i]), lower_pp=float(lower[i]), upper_pp=float(upper[i]),
                   p=float(p[i]), p_holm=float(corrected[i]))
        for i, name in enumerate(names)
    }


def paired_stratified_indices(
    *, seed: int, fixed_length: bool = False, resamples: int = 20000
):
    """Yield shared row indices for the four monitored strata and one background.

    Each draw applies to all methods, all five runs and all observation settings.
    Concatenate all five arrays once for the overall test, or one monitored
    stratum and the last array for each subgroup. Calibration stays fixed.
    """
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    counts = (151, 214, 274, 289, 238) if fixed_length else (300, 300, 300, 300, 800)
    starts = np.cumsum((0,) + counts[:-1])
    rng = np.random.default_rng(seed)
    for _ in range(resamples):
        yield tuple(rng.integers(start, start + n, size=n) for start, n in zip(starts, counts))


def mean_run_micro_f1(counts: np.ndarray) -> float:
    """Pool records within each of five runs, then average the five F1 values."""
    if counts.ndim != 3 or counts.shape[0] != 5 or counts.shape[2] != 3 or not counts.shape[1]:
        raise ValueError("supply [5, records, 3] TP/FP/FN counts")
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("invalid confusion counts")
    tp, fp, fn = counts.sum(axis=1, dtype=float).T
    denom = 2 * tp + fp + fn
    return float(np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0).mean())
