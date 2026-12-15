"""The one test-set evaluation: the teacher and every finished student, case by case.

Resumable: each case is scored once, for every model, and written before the next one starts.
"""

import hashlib
import json
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch

from brats_seg.config import FinalConfig, RunConfig, TeacherConfig
from brats_seg.data.dataset import Case, list_cases
from brats_seg.data.loader import prefetch
from brats_seg.data.splits import Split, cases_digest, checked_split
from brats_seg.data.transforms import normalised, region_masks
from brats_seg.engine.checkpoint import BEST, find_resume_point
from brats_seg.engine.evaluation import CASES_AHEAD, TEACHER_CHECK, open_teacher_check
from brats_seg.engine.inference import (
    pick_device,
    predict_in_brain_box,
    predict_logits,
    report_device,
)
from brats_seg.engine.summary import markdown, summarise, write_csv
from brats_seg.engine.trainer import Arm, run_settings
from brats_seg.metrics.brats import MISSING_HD95, average_dice, strict_dice, strict_hd95
from brats_seg.models.registry import build_teacher
from brats_seg.models.student import build_student
from brats_seg.models.teacher import fetch_folds
from brats_seg.utils.efficiency import count_parameters
from brats_seg.utils.jsonlog import JsonLog, lock

ARMS: tuple[Arm, ...] = ("baseline", "distill")
TEACHER = "teacher"

type Segmenter = Callable[[torch.Tensor], torch.Tensor]  # scans to (region, x, y, z) masks


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_students(
    config: RunConfig,
    teacher: TeacherConfig,
    development: dict[str, list[Case]],
    runs: Path,
    device: torch.device,
) -> dict[str, tuple[torch.nn.Module, str]]:
    """The best student of each arm and seed folder in `runs`, with its file's SHA-256.

    Raises unless both arms of every seed finished with today's configs and split.
    """
    seeds = sorted(int(folder.name.removeprefix("seed")) for folder in runs.glob("seed*"))
    if not seeds:
        raise ValueError(f"no finished runs in {runs}")
    students: dict[str, tuple[torch.nn.Module, str]] = {}
    for seed in seeds:
        run = replace(config, training=replace(config.training, seed=seed))
        for arm in ARMS:
            folder = runs / f"seed{seed}" / arm
            settings = run_settings(run, teacher.files, arm, "full", development, device)
            _, step = find_resume_point(folder, settings)
            if step != run.training.steps or not (folder / BEST).exists():
                raise ValueError(f"{folder} is unfinished: step {step} of {run.training.steps}")
            checkpoint = torch.load(folder / BEST, map_location="cpu", weights_only=True)
            if checkpoint["settings"] != settings:
                raise ValueError(f"{folder / BEST} was made with other settings than {folder}")
            student = build_student(config.student.width)
            prefix = "student."
            state = checkpoint["state_dict"]
            student.load_state_dict({name.removeprefix(prefix): state[name] for name in state})
            students[f"{arm}/{seed}"] = (student.eval(), file_sha256(folder / BEST))
    return students


def student_segmenter(student: torch.nn.Module, config: RunConfig) -> Segmenter:
    """The browser protocol, in the precision of validation during training."""
    if config.training.precision != "bf16-mixed":
        raise ValueError(f"precision {config.training.precision} is not supported")

    def window(scans: torch.Tensor) -> torch.Tensor:
        # Validation saw scans cached in fp16 and ran under bf16 autocast.
        with torch.autocast(scans.device.type, torch.bfloat16):
            return student(scans.half().float()).float()

    protocol = config.protocol
    return lambda image: (
        predict_in_brain_box(window, image, protocol).sigmoid() >= protocol.threshold
    )


def teacher_segmenter(model: torch.nn.Module, config: TeacherConfig) -> Segmenter:
    """The teacher's original protocol in fp32, as in the teacher check."""
    protocol = config.protocol
    return lambda image: predict_logits(model, image, protocol).sigmoid() >= protocol.threshold


def score_case(
    segmenters: dict[str, Segmenter], image: torch.Tensor, label: torch.Tensor
) -> dict[str, Any]:
    target = region_masks(label).bool()
    models = {}
    for key, segment in segmenters.items():
        prediction = segment(image).cpu()
        models[key] = {
            "dice": strict_dice(prediction, target).tolist(),
            "hd95": strict_hd95(prediction, target).tolist(),
            "prediction_empty": (~prediction.flatten(1).any(1)).tolist(),
        }
    return {"target_empty": (~target.flatten(1).any(1)).tolist(), "models": models}


def teacher_dice(record: dict[str, Any]) -> list[float]:
    """The teacher's Dice under MONAI's rule, as the teacher check scored it."""
    dice = record["models"][TEACHER]["dice"]
    return [
        torch.nan if empty else d for d, empty in zip(dice, record["target_empty"], strict=True)
    ]


def reproduction(
    records: list[dict[str, Any]], check: dict[str, dict[str, Any]], within: float
) -> dict[str, Any]:
    """Compare the teacher's mean Dice with the teacher check's, over the same cases."""
    now = torch.tensor([teacher_dice(record) for record in records])
    then = torch.tensor(
        [[torch.nan if d is None else d for d in check[r["case"]]["dice"]] for r in records]
    )
    difference = average_dice(now)[-1] - average_dice(then)[-1]
    return {
        "teacher_check_mean_dice": average_dice(then)[-1],
        "mean_dice": average_dice(now)[-1],
        "difference": difference,
        "largest_case_difference": (now - then).abs().nan_to_num().max().item(),
        "passed": abs(difference) <= within,
    }


def run_final(
    config: RunConfig,
    teacher: TeacherConfig,
    final: FinalConfig,
    splits: Path,
    data_root: Path,
    out_root: Path,
    limit: int | None,
) -> bool:
    """Score the test cases that have no result yet, then report. True if complete and valid."""
    device = pick_device()
    report_device(device)
    gpu = torch.cuda.get_device_name() if device.type == "cuda" else device.type
    folder = out_root / "final"
    with (out_root / "train.lock").open("w") as machine:
        lock(machine)  # never beside a training run
        cases = list_cases(data_root, fetch_folds(teacher.files, out_root))
        split = checked_split(cases, config.split, splits)
        by_name = {case.name: case for case in cases}
        test = [by_name[name] for name in split.test]
        development = {
            group: [by_name[n] for n in getattr(split, group)] for group in ("train", "val")
        }
        students = load_students(config, teacher, development, out_root / "runs", device)
        if not (out_root / TEACHER_CHECK).exists():
            raise ValueError(f"no teacher check results in {out_root / TEACHER_CHECK}")
        with closing(open_teacher_check(teacher, data_root, out_root, device)) as check:
            check_scores = check.scores
        if missing := [case.name for case in test if case.name not in check_scores]:
            raise ValueError(f"the teacher check did not score {len(missing)} test cases")
        print(f"students: {', '.join(students)}; {len(test)} test cases; the split file matches")

        settings = final_settings(config, teacher, split, students)
        with closing(JsonLog(folder / "results.jsonl", settings)) as log:
            done = {record["case"] for record in log.records}
            todo = [case for case in test[:limit] if case.name not in done]
            print(f"{len(test[:limit])} to score, {len(test[:limit]) - len(todo)} already done")
            teacher_model = build_teacher(config.distillation.teacher, teacher.files, out_root)
            segmenters = {TEACHER: teacher_segmenter(teacher_model.to(device), teacher)} | {
                key: student_segmenter(model.to(device), config)
                for key, (model, _) in students.items()
            }
            score(segmenters, todo, log, check_scores, gpu, device)
            records = log.records

    by_record = {record["case"]: record for record in records}
    if any(case.name not in by_record for case in test):
        print(f"PARTIAL RUN: {len(by_record)} of {len(test)} cases. Run again without --limit.")
        return False
    records = [by_record[case.name] for case in test]
    teacher_result = reproduction(records, check_scores, final.report.teacher_within)
    if not teacher_result["passed"]:
        print(f"STOP: the teacher no longer matches the teacher check: {teacher_result}")
        return False
    parameters = {TEACHER: count_parameters(teacher_model)} | {
        key: count_parameters(model) for key, (model, _) in students.items()
    }
    seen = {case.patient for case in cases if case.fold != config.split.test_fold}
    results = summarise(records, test, seen, final, parameters, settings, teacher_result)
    (folder / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    write_csv(folder / "per_case.csv", records, test, seen)
    table = markdown(results)
    (folder / "results.md").write_text(table)
    print(table)
    print(f"written: {folder}/results.json, results.md and per_case.csv")
    return True


def final_settings(
    config: RunConfig,
    teacher: TeacherConfig,
    split: Split,
    students: dict[str, tuple[torch.nn.Module, str]],
) -> dict[str, Any]:
    """Everything that shapes a case's scores. Results made with other settings are refused."""
    return {
        "test_cases_sha256": cases_digest({"test": split.test}),
        "teacher": config.distillation.teacher,
        "teacher_sha256": teacher.files.archive_sha256,
        "teacher_protocol": asdict(teacher.protocol),
        "teacher_precision": "fp32",
        "student_protocol": asdict(config.protocol),
        "student_precision": config.training.precision,
        "students_sha256": {key: digest for key, (_, digest) in students.items()},
        "missing_hd95": MISSING_HD95,
    } | {name: version(name) for name in ("torch", "monai", "scipy")}


def score(
    segmenters: dict[str, Segmenter],
    todo: list[Case],
    log: JsonLog,
    check: dict[str, dict[str, Any]],
    gpu: str,
    device: torch.device,
) -> None:
    def load(case: Case) -> tuple[torch.Tensor, torch.Tensor]:
        volumes = normalised()({"image": case.images, "label": case.label})
        return volumes["image"].as_tensor(), volumes["label"].as_tensor()

    start = time.monotonic()
    for done, (case, (image, label)) in enumerate(
        zip(todo, prefetch(load, todo, CASES_AHEAD), strict=True), 1
    ):
        record = {"case": case.name, "gpu": gpu} | score_case(segmenters, image.to(device), label)
        log.write(record)
        log.records.append(record)
        pairs = zip(teacher_dice(record), check[case.name]["dice"], strict=True)
        change = max((abs(now - then) for now, then in pairs if then is not None), default=0.0)
        means = " ".join(
            f"{key} {sum(scores['dice']) / 3:.4f}" for key, scores in record["models"].items()
        )
        seconds = (time.monotonic() - start) / done
        print(
            f"{done}/{len(todo)} {case.name} mean Dice: {means}; "
            f"teacher change since the check {change:.4f}; "
            f"{seconds:.1f} s/case, {seconds * (len(todo) - done) / 60:.0f} min left",
            flush=True,
        )
