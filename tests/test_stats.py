import itertools

import numpy as np
import pytest

from brats_seg.metrics.stats import compare, holm, patient_bootstrap, patient_means


def test_holm_by_hand() -> None:
    # Sorted: 0.005 x 6, 0.01 x 5, 0.02 x 4, 0.03 x 3, 0.04 x 2 (raised to 0.09), 0.5 x 1.
    p = [0.01, 0.04, 0.03, 0.005, 0.5, 0.02]
    assert holm(p) == pytest.approx([0.05, 0.09, 0.09, 0.03, 0.5, 0.08])
    assert holm([0.3, 0.4]) == pytest.approx([0.6, 0.6])
    assert holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])


def exact_wilcoxon_p(differences: list[float]) -> float:
    """Two-sided p by listing every sign pattern; needs distinct absolute values and no zeros."""
    ranks = np.argsort(np.argsort(np.abs(differences))) + 1
    observed = ranks[np.asarray(differences) > 0].sum()
    centre = ranks.sum() / 2
    totals = [
        sum(r for r, s in zip(ranks, signs, strict=True) if s)
        for signs in itertools.product((0, 1), repeat=len(ranks))
    ]
    extreme = sum(abs(t - centre) >= abs(observed - centre) for t in totals)
    return extreme / len(totals)


@pytest.mark.parametrize(
    "differences",
    [
        [0.1, -0.2, 0.3, 0.05, 0.4, -0.01, 0.07, 0.25],
        [-0.5, -0.4, 0.3, -0.2, -0.15, -0.6, 0.02, -0.33, -0.08, 0.11],
    ],
)
def test_wilcoxon_matches_the_exact_distribution(differences: list[float]) -> None:
    patients = [str(i) for i in range(len(differences))]
    result = compare(differences, patients, resamples=100, seed=0, alpha=0.05)
    assert result["p_value"] == pytest.approx(exact_wilcoxon_p(differences))
    assert result["mean_difference"] == pytest.approx(np.mean(differences))


def test_no_difference_gives_p_one() -> None:
    result = compare([0.0, 0.0, 0.0], ["a", "b", "c"], resamples=100, seed=0, alpha=0.05)
    assert (result["p_value"], result["ci_low"], result["ci_high"]) == (1.0, 0.0, 0.0)


def test_bootstrap_is_reproducible() -> None:
    values = np.random.default_rng(1).normal(0.02, 0.1, 60)
    patients = [str(i // 2) for i in range(60)]
    first = patient_bootstrap(values, patients, 10_000, 0, 0.05)
    assert patient_bootstrap(values, patients, 10_000, 0, 0.05) == first
    assert patient_bootstrap(values, patients, 10_000, 1, 0.05) != first
    assert first[0] < values.mean() < first[1]


def test_bootstrap_resamples_whole_patients() -> None:
    # Each patient has two identical cases, so resampling patients is the same as resampling
    # the patient averages with one case each. Resampling cases would narrow the interval.
    rng = np.random.default_rng(2)
    per_patient = rng.normal(0, 0.1, 40)
    names = [f"p{i:02d}" for i in range(40)]
    grouped = patient_bootstrap(np.repeat(per_patient, 2), np.repeat(names, 2), 2000, 0, 0.05)
    assert grouped == patient_bootstrap(per_patient, names, 2000, 0, 0.05)
    by_case = patient_bootstrap(
        np.repeat(per_patient, 2), [str(i) for i in range(80)], 2000, 0, 0.05
    )
    assert by_case[1] - by_case[0] < 0.8 * (grouped[1] - grouped[0])


def test_patient_means() -> None:
    means, names = patient_means([1.0, 3.0, 5.0], ["b", "a", "b"])
    assert (means, names) == ([3.0, 3.0], ["a", "b"])


def test_compare_refuses_bad_input() -> None:
    with pytest.raises(ValueError, match="finite"):
        compare([0.1, float("nan")], ["a", "b"], 10, 0, 0.05)
    with pytest.raises(ValueError, match="one patient"):
        compare([0.1], ["a", "b"], 10, 0, 0.05)
