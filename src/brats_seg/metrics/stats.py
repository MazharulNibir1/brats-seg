"""Paired tests of one arm against another. Separate from the per-case metrics."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm's step-down adjustment, returned in the input order."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    steps = (len(p) - np.arange(len(p))) * p[order]
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(steps))
    return adjusted.tolist()


def patient_bootstrap(
    differences: np.ndarray, patients: ArrayLike, resamples: int, seed: int, alpha: float
) -> tuple[float, float]:
    """Percentile interval for the mean difference over cases, resampling whole patients."""
    names, index = np.unique(np.asarray(patients), return_inverse=True)
    sums, counts = np.bincount(index, differences), np.bincount(index)
    draws = np.random.default_rng(seed).integers(len(names), size=(resamples, len(names)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    low, high = np.percentile(means, [50 * alpha, 100 - 50 * alpha])
    return float(low), float(high)


def compare(
    differences: ArrayLike,
    patients: ArrayLike,
    resamples: int,
    seed: int,
    alpha: float,
) -> dict[str, Any]:
    """One paired comparison: per-case differences (arm minus reference), one patient per case.

    Two-sided Wilcoxon signed-rank test; cases with no difference are left out, scipy's default.
    """
    values, owners = np.asarray(differences, float), np.asarray(patients)
    if values.shape != owners.shape:
        raise ValueError("one patient per difference")
    if not np.isfinite(values).all():
        raise ValueError("differences must be finite")
    low, high = patient_bootstrap(values, owners, resamples, seed, alpha)
    # scipy warns and gives p = 1 when every difference is zero.
    test = stats.wilcoxon(values) if values.any() else None
    return {
        "cases": len(values),
        "patients": len(np.unique(owners)),
        "mean_difference": float(values.mean()),
        "ci_low": low,
        "ci_high": high,
        "wilcoxon_statistic": float(test.statistic) if test else 0.0,
        "p_value": float(test.pvalue) if test else 1.0,
    }


def patient_means(values: ArrayLike, patients: ArrayLike) -> tuple[list[float], list[str]]:
    """Average the cases of each patient."""
    names, index = np.unique(np.asarray(patients), return_inverse=True)
    means = np.bincount(index, np.asarray(values, float)) / np.bincount(index)
    return means.tolist(), names.tolist()
