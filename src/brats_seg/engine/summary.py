"""Per-case scores to the results JSON, the per-case CSV and the Markdown results table."""

import csv
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from brats_seg.config import FinalConfig
from brats_seg.data.dataset import Case
from brats_seg.data.inspection import REGIONS
from brats_seg.metrics.brats import MISSING_HD95
from brats_seg.metrics.stats import compare, holm, patient_means

SEEN, UNSEEN = "teacher_saw_patient", "other_patients"
FIELDS = ("dice", "hd95")
ONE_SEED = (
    "One seed per arm: the test covers these two trained models only. It cannot show whether "
    "distillation would win again on retraining, because training variation is not measured."
)

type Records = list[dict[str, Any]]


def table(records: Records, key: str, field: str) -> np.ndarray:
    """(case, region) values of one model."""
    return np.array([record["models"][key][field] for record in records], float)


def describe(records: Records, key: str) -> dict[str, Any]:
    dice, hd95 = table(records, key, "dice"), table(records, key, "hd95")
    predicted_empty = table(records, key, "prediction_empty").astype(bool)
    absent = np.array([record["target_empty"] for record in records], bool)
    skipped = np.where(absent, np.nan, dice)
    regions: dict[str, Any] = {
        region: {
            "dice_mean": dice[:, i].mean(),
            "dice_median": np.median(dice[:, i]),
            "dice_skip_empty_mean": np.nanmean(skipped[:, i]),
            "hd95_mean": hd95[:, i].mean(),
            "hd95_median": np.median(hd95[:, i]),
            "absent": int(absent[:, i].sum()),
            "false_alarms": int((absent & ~predicted_empty)[:, i].sum()),
            "misses": int((~absent & predicted_empty)[:, i].sum()),
        }
        for i, region in enumerate(REGIONS)
    }
    regions["mean"] = {
        "dice_mean": dice.mean(),
        "dice_median": np.median(dice.mean(1)),
        "dice_skip_empty_mean": np.nanmean(skipped, 0).mean(),  # as the published 0.8854
        "hd95_mean": hd95.mean(),
        "hd95_median": np.median(hd95.mean(1)),
    }
    # NumPy numbers to plain ones for JSON; counts stay whole.
    return {
        region: {k: np.asarray(v).item() for k, v in values.items()}
        for region, values in regions.items()
    }


def comparisons(
    records: Records, patients: np.ndarray, groups: np.ndarray, seeds: list[int], final: FinalConfig
) -> dict[str, Any]:
    """Distilled minus baseline, each case averaged over seeds first."""
    statistics = final.statistics
    run = partial(
        compare, resamples=statistics.resamples, seed=statistics.seed, alpha=statistics.alpha
    )

    def difference(field: str, chosen: list[int]) -> np.ndarray:
        arms = [
            np.mean([table(records, f"{arm}/{seed}", field) for seed in chosen], 0)
            for arm in ("distill", "baseline")
        ]
        return arms[0] - arms[1]

    primary = difference("dice", seeds).mean(1)
    secondary = {
        f"{region} {field}": run(difference(field, seeds)[:, i], patients)
        for field in FIELDS
        for i, region in enumerate(REGIONS)
    }
    adjusted = holm([result["p_value"] for result in secondary.values()])
    for result, p in zip(secondary.values(), adjusted, strict=True):
        result["p_holm"] = p
    return {
        "primary": run(primary, patients),
        "secondary": secondary,
        "per_patient": run(*patient_means(primary, patients)),
        "groups": {
            group: run(primary[groups == group], patients[groups == group])
            for group in (SEEN, UNSEEN)
        },
        "per_seed": {
            str(seed): run(difference("dice", [seed]).mean(1), patients) for seed in seeds
        },
    }


def worst_cases(records: Records, key: str, count: int) -> list[dict[str, Any]]:
    dice = table(records, key, "dice")
    return [
        {"case": records[i]["case"], "mean_dice": float(dice[i].mean())}
        | {field: records[i]["models"][key][field] for field in FIELDS}
        for i in np.argsort(dice.mean(1), kind="stable")[:count]
    ]


def summarise(
    records: Records,
    cases: list[Case],
    seen: set[str],
    final: FinalConfig,
    parameters: dict[str, int],
    settings: dict[str, Any],
    teacher: dict[str, Any],
) -> dict[str, Any]:
    """`records` and `cases` in the same order. `seen`: patients in the teacher's training folds."""
    patients = np.array([case.patient for case in cases])
    groups = np.where(np.isin(patients, list(seen)), SEEN, UNSEEN)
    keys = list(records[0]["models"])
    seeds = sorted({int(key.split("/")[1]) for key in keys if "/" in key})
    scans = np.unique(patients, return_counts=True)[1]
    return {
        "cases": len(cases),
        "patients": len(scans),
        "patients_with_several_scans": int((scans > 1).sum()),
        "groups": {group: int((groups == group).sum()) for group in (SEEN, UNSEEN)},
        "seeds": seeds,
        "gpus": sorted({record["gpu"] for record in records}),
        "parameters": parameters,
        "teacher_reproduction": teacher,
        "models": {
            key: {"all": describe(records, key)}
            | {
                group: describe(
                    [r for r, g in zip(records, groups, strict=True) if g == group], key
                )
                for group in (SEEN, UNSEEN)
            }
            for key in keys
        },
        "distilled_minus_baseline": comparisons(records, patients, groups, seeds, final),
        "note": ONE_SEED if len(seeds) == 1 else None,
        "worst_cases": {key: worst_cases(records, key, final.report.worst_cases) for key in keys},
        "settings": settings,
        "alpha": final.statistics.alpha,
    }


def write_csv(path: Path, records: Records, cases: list[Case], seen: set[str]) -> None:
    """One row per case, model, seed and region."""
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["case", "patient", "group", "model", "seed", "region", "dice", "hd95"]
            + ["target_empty", "prediction_empty"]
        )
        for record, case in zip(records, cases, strict=True):
            group = SEEN if case.patient in seen else UNSEEN
            for key, scores in record["models"].items():
                model, _, seed = key.partition("/")
                for i, region in enumerate(REGIONS):
                    writer.writerow(
                        [case.name, case.patient, group, model, seed, region]
                        + [scores["dice"][i], scores["hd95"][i]]
                        + [record["target_empty"][i], scores["prediction_empty"][i]]
                    )


def _row(cells: list[Any]) -> str:
    return "| " + " | ".join(map(str, cells)) + " |"


def _comparison(name: str, result: dict[str, Any], holm_p: bool = False) -> str:
    interval = (
        f"{result['mean_difference']:+.4f} [{result['ci_low']:+.4f}, {result['ci_high']:+.4f}]"
    )
    cells = [name, result["cases"], result["patients"], interval, f"{result['p_value']:.3g}"]
    return _row(cells + [f"{result['p_holm']:.3g}" if holm_p else ""])


def markdown(results: dict[str, Any]) -> str:
    """The results table for docs/results.md."""
    models, columns = results["models"], [*REGIONS, "mean"]
    header = _row(["Model", *columns]) + "\n" + _row(["---"] * (len(columns) + 1))

    def metric_table(title: str, cell: Any) -> list[str]:
        rows = [_row([key, *(cell(models[key]["all"][c]) for c in columns)]) for key in models]
        return [f"### {title}", "", header, *rows, ""]

    teacher = results["teacher_reproduction"]
    groups, settings = results["groups"], results["settings"]
    student = settings["student_protocol"]
    alpha = results["alpha"]
    lines = [
        "## Test set",
        "",
        (
            f"{results['cases']} cases of {results['patients']} patients, "
            f"{results['patients_with_several_scans']} of them with several test scans. "
            f"In {groups[SEEN]} cases the teacher trained on another scan of the same patient. "
            f"GPU: {', '.join(results['gpus'])}. Seeds: {', '.join(map(str, results['seeds']))}."
        ),
        "",
        (
            f"Students: brain-box crop, {student['roi']}³ windows, overlap {student['overlap']}, "
            f"{student['blending']} blending, {settings['student_precision']} as in validation. "
            f"Teacher: its original protocol on the whole volume, "
            f"{settings['teacher_precision']}. Threshold {student['threshold']}, no "
            "post-processing. A region absent from the ground truth scores Dice 1 and HD95 0 if "
            f"predicted absent, else 0 and {MISSING_HD95:.2f} mm."
        ),
        "",
        _row(["Model", "Parameters"]) + "\n" + _row(["---", "---"]),
        *(_row([key, f"{count / 1e6:.2f} M"]) for key, count in results["parameters"].items()),
        "",
        *metric_table(
            "Dice, mean (median)", lambda v: f"{v['dice_mean']:.4f} ({v['dice_median']:.4f})"
        ),
        *metric_table(
            "HD95 in mm, median (mean)",
            lambda v: f"{v['hd95_median']:.2f} ({v['hd95_mean']:.2f})",
        ),
        *metric_table(
            "Dice skipping absent regions (MONAI's rule, as the published 0.8854)",
            lambda v: f"{v['dice_skip_empty_mean']:.4f}",
        ),
        (
            f"Teacher, mean Dice under MONAI's rule: {teacher['mean_dice']:.4f} here, "
            f"{teacher['teacher_check_mean_dice']:.4f} in the teacher check "
            f"(largest change in one case and region: {teacher['largest_case_difference']:.4f})."
        ),
        "",
        "### Absent regions",
        "",
        "Absent from the ground truth: "
        + ", ".join(f"{r} {models[next(iter(models))]['all'][r]['absent']}" for r in REGIONS)
        + ".",
        "",
        _row(["Model", *(f"{r} false alarms" for r in REGIONS), *(f"{r} misses" for r in REGIONS)]),
        _row(["---"] * 7),
        *(
            _row(
                [key]
                + [models[key]["all"][r]["false_alarms"] for r in REGIONS]
                + [models[key]["all"][r]["misses"] for r in REGIONS]
            )
            for key in models
        ),
        "",
        "### Mean Dice by patient group",
        "",
        _row(
            [
                "Model",
                f"All {results['cases']}",
                f"{groups[SEEN]} teacher saw the patient",
                f"Other {groups[UNSEEN]}",
            ]
        ),
        _row(["---"] * 4),
        *(
            _row(
                [
                    key,
                    *(f"{models[key][g]['mean']['dice_mean']:.4f}" for g in ("all", SEEN, UNSEEN)),
                ]
            )
            for key in models
        ),
        "",
    ]
    tests = results["distilled_minus_baseline"]
    lines += [
        "### Distilled minus baseline",
        "",
        (
            f"Paired by case, averaged over seeds. Mean difference with a {100 * (1 - alpha):.0f}% "
            "patient-bootstrap interval, then the two-sided Wilcoxon signed-rank p. "
            f"Primary: mean Dice over the three regions, alpha {alpha}. "
            "For HD95 a negative difference favours distillation. The teacher is descriptive only."
        ),
        "",
        _row(["Comparison", "Cases", "Patients", "Difference [interval]", "p", "Holm p"]),
        _row(["---"] * 6),
        _comparison("**Primary: mean Dice**", tests["primary"]),
        *(_comparison(name, result, holm_p=True) for name, result in tests["secondary"].items()),
        _comparison("Check: per-patient means", tests["per_patient"]),
        _comparison("Check: teacher saw the patient", tests["groups"][SEEN]),
        _comparison("Check: other patients", tests["groups"][UNSEEN]),
        *(_comparison(f"Seed {seed}: mean Dice", r) for seed, r in tests["per_seed"].items()),
        "",
    ]
    if results["note"]:
        lines += [results["note"], ""]
    lines += ["### Lowest mean Dice per model", ""]
    lines += [
        f"- {key}: " + ", ".join(f"{case['case']} ({case['mean_dice']:.3f})" for case in cases)
        for key, cases in results["worst_cases"].items()
    ]
    return "\n".join(lines) + "\n"
